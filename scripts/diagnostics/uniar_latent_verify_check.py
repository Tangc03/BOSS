"""Feasibility spike: latent-space self-verify (skip SD3 decode + vision re-encode).

The costly full pipeline is:  generate BSQ codes -> SD3 decode to RGB (9.5s)
-> vision-encoder re-encode -> understanding VQA.

Hypothesis: we can inject the *generated* BSQ features straight into the
understanding forward at image-token positions (mirrors modeling_uniar.py
lines 541-553), skipping decode + re-encode, and still get self-verify scores
that agree with the RGB path. If they agree, we decode only the final picked
image per method instead of all ~110 candidates -> ~45% wall-time saving.

This script runs BOTH paths on the same generated image(s) and reports
Yes/No soft-score correlation and argmax agreement. Read-only w.r.t. results/.

Usage:
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    CUDA_VISIBLE_DEVICES=0 python3 scripts/diagnostics/uniar_latent_verify_check.py \
        --model_path models/UniAR-SFT \
        --chat_template models/UniAR-RL/chat_template.jinja \
        --n_prompts 4
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.paths import PROMPTS_PATH, add_uniar_to_path

add_uniar_to_path()

from transformers import AutoProcessor
from uniar import UniARForConditionalGeneration, UniARVisualDecoder
from inference.visual_inputs import prepare_visual_inputs


def load_chat_template_into(processor, path=None):
    if not getattr(processor, "chat_template", None):
        tpl = path or os.environ.get("BOSS_UNIAR_CHAT_TEMPLATE")
        if tpl and os.path.exists(tpl):
            with open(tpl) as f:
                processor.chat_template = f.read()
        else:
            print("[latent-spike] WARNING: processor has no chat_template; pass "
                  "--chat_template or set BOSS_UNIAR_CHAT_TEMPLATE")


def build_vqa_messages(image, question, expected):
    is_yesno = str(expected).lower() in ("yes", "no")
    q_text = f"{question} Answer with Yes or No." if is_yesno else f"{question} Answer briefly."
    return [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": q_text},
    ]}], is_yesno


def yes_prob_from_logits(logits_last, yes_id, no_id):
    pair = torch.stack([logits_last[yes_id], logits_last[no_id]]).float()
    return torch.softmax(pair, 0)[0].item()


def verify_rgb(model, processor, image, question, expected, device, yes_id, no_id):
    """Path A: decoded RGB -> vision encoder -> logits (existing validated path)."""
    messages, is_yesno = build_vqa_messages(image, question, expected)
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(device)
    inputs.pop("mm_token_type_ids", None)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**inputs)
    return yes_prob_from_logits(out.logits[0, -1, :], yes_id, no_id), is_yesno


def verify_latent(model, processor, image_for_layout, raw_codes_1,
                  question, expected, device, yes_id, no_id):
    """Path B: inject generated BSQ features at image-token positions.

    image_for_layout is only used so the processor emits the right number of
    image placeholder tokens (900 at 960x960); its pixel_values are discarded.
    Resized to exactly ar_h x ar_w so smart-resize yields a 30x30=900 grid
    matching the generation token count.
    raw_codes_1: (T, L, S, D) in {0,1} for ONE generated image.
    """
    layout = image_for_layout.resize((960, 960))
    messages, is_yesno = build_vqa_messages(layout, question, expected)
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(device)
    inputs.pop("mm_token_type_ids", None)

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    image_grid_thw = inputs["image_grid_thw"]

    mask = input_ids == model.config.image_token_id
    n_img_tokens = int(mask.sum().item())

    # Generated BSQ features via the SAME function understanding uses.
    codes = raw_codes_1.unsqueeze(0).to(device)  # (1, T, L, S, D)
    image_embeds, deepstack = model.visual.bsq_indices_to_features(
        codes, spatial_merge_unit=model.visual.spatial_merge_unit, with_merger=True,
    )
    n_feat = image_embeds.shape[0]
    if n_feat != n_img_tokens:
        return None, is_yesno, f"token mismatch: {n_feat} feats vs {n_img_tokens} placeholders"

    inputs_embeds = model.get_input_embeddings()(input_ids)
    image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
    mask_exp = mask.unsqueeze(-1).expand_as(inputs_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(mask_exp, image_embeds)

    position_ids, _ = model.model.get_rope_index(
        input_ids, image_grid_thw, None, attention_mask,
    )
    text_model = model.model.language_model
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            deepstack_visual_embeds=deepstack,
            visual_pos_masks=mask,
        )
        hidden = outputs.last_hidden_state
        logits_last = model.lm_head(hidden[:, -1, :])[0]
    return yes_prob_from_logits(logits_last, yes_id, no_id), is_yesno, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=os.environ.get(
        "BOSS_UNIAR_MODEL", "models/UniAR-SFT"))
    ap.add_argument("--prompts_path", default=str(PROMPTS_PATH))
    ap.add_argument("--chat_template", default=None,
                    help="path to a chat_template.jinja (the SFT processor ships "
                         "without one; the paper borrows the RL template)")
    ap.add_argument("--n_prompts", type=int, default=4)
    ap.add_argument("--ar_h", type=int, default=960)
    ap.add_argument("--ar_w", type=int, default=960)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--cfg", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prompts = []
    with open(args.prompts_path) as f:
        for line in f:
            prompts.append(json.loads(line))
    prompts = prompts[: args.n_prompts]

    device = torch.device("cuda")
    print(f"[latent-spike] loading {args.model_path} ...")
    model = UniARForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model_path, padding_side="left")
    load_chat_template_into(processor, args.chat_template)
    visual_decoder = UniARVisualDecoder.from_pretrained(args.model_path, device=device)
    print("[latent-spike] loaded.")

    def first_id(w):
        return processor.tokenizer.encode(w, add_special_tokens=False)[0]
    yes_id, no_id = first_id("Yes"), first_id("No")

    rgb_scores, lat_scores = [], []
    t_rgb_total, t_lat_total = 0.0, 0.0

    torch.manual_seed(args.seed)
    for pi, item in enumerate(prompts):
        prompt = item["prompt"]
        vqa_list = item["vqa_list"]

        vin = prepare_visual_inputs([prompt], model, processor, args.ar_h, args.ar_w)
        with torch.no_grad():
            out = model.generate_visual(
                prefix_input_ids=vin["prefix_input_ids"],
                attention_mask=vin["attention_mask"],
                pos_ids_image=vin["pos_ids_image"],
                pos_ids_all=vin["pos_ids_all"],
                image_token_num=vin["image_token_num"],
                temperature=args.temperature, cfg=args.cfg,
                show_progress=False, return_raw_codes=True,
            )
        raw_codes = out  # (B=1, T, L, S, D) in {0,1}
        indices = model.visual.bsq.codes_to_indexes(raw_codes.float() * 2 - 1)
        with torch.no_grad():
            images = visual_decoder.decode(
                indices, ar_height=args.ar_h, ar_width=args.ar_w, upsampling_ratio=1.067,
            )
        image = images[0]

        print(f"\n[latent-spike] prompt {pi+1}/{len(prompts)} '{prompt[:44]}' "
              f"(n_vqa={len(vqa_list)}) raw_codes={tuple(raw_codes.shape)}")
        for q, expected in vqa_list:
            t0 = time.time()
            p_rgb, _ = verify_rgb(model, processor, image, q, expected, device, yes_id, no_id)
            t_rgb_total += time.time() - t0

            t0 = time.time()
            p_lat, _, err = verify_latent(
                model, processor, image, raw_codes[0], q, expected, device, yes_id, no_id,
            )
            t_lat_total += time.time() - t0

            if err is not None:
                print(f"    [LATENT ERR] {err}")
                return
            rgb_scores.append(p_rgb)
            lat_scores.append(p_lat)
            print(f"    q='{q[:40]:40}' exp={str(expected):5} "
                  f"rgb_yes={p_rgb:.3f}  lat_yes={p_lat:.3f}  d={abs(p_rgb-p_lat):.3f}")

    # ---- Agreement stats ----
    import statistics as st
    n = len(rgb_scores)
    mae = st.mean(abs(a - b) for a, b in zip(rgb_scores, lat_scores))
    # Pearson
    ma, mb = st.mean(rgb_scores), st.mean(lat_scores)
    cov = sum((a - ma) * (b - mb) for a, b in zip(rgb_scores, lat_scores))
    va = sum((a - ma) ** 2 for a in rgb_scores) ** 0.5
    vb = sum((b - mb) ** 2 for b in lat_scores) ** 0.5
    pearson = cov / (va * vb + 1e-9)
    # Binary agreement at 0.5 threshold
    agree = sum(1 for a, b in zip(rgb_scores, lat_scores) if (a >= 0.5) == (b >= 0.5))

    print("\n" + "=" * 60)
    print(f"LATENT vs RGB self-verify  (n={n} questions)")
    print(f"  MAE(yes_prob)       : {mae:.4f}")
    print(f"  Pearson r           : {pearson:.4f}")
    print(f"  argmax agreement@0.5: {agree}/{n} = {100*agree/n:.1f}%")
    print(f"  time RGB (incl decode is separate): {t_rgb_total/n*1000:.0f} ms/q")
    print(f"  time latent                       : {t_lat_total/n*1000:.0f} ms/q")
    print("\n  VERDICT: latent is usable if Pearson>0.9 AND agreement>90%.")
    print("           If yes -> skip decode for all candidates, decode only final picks.")
    print("=" * 60)


if __name__ == "__main__":
    main()
