"""Smoke test for the UniAR suffix-resume (BOSS Phase-2) implementation.

Verifies :func:`boss.models.uniar.generate_visual_ckpt` against UniAR's own
``generate_visual``:

1. ``t_cut = 0`` (full run, no resume) reproduces ``generate_visual`` bit-for-bit
   under the same manual seed;
2. splitting at ``t_cut = T // 2`` with teacher forcing replays the stored prefix
   exactly and samples a *different* suffix;
3. the split output decodes to a valid image.

Usage:
    python3 scripts/diagnostics/uniar_suffix_check.py \
        --model_path models/UniAR-SFT \
        --chat_template models/UniAR-RL/chat_template.jinja
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.models.uniar import UniARScorer, generate_visual_ckpt
from boss.paths import add_uniar_to_path


def _run_ckpt_full(scorer, vin, temperature, cfg, seed):
    torch.manual_seed(seed)
    out = generate_visual_ckpt(
        scorer.model,
        prefix_input_ids=vin["prefix_input_ids"],
        attention_mask=vin["attention_mask"],
        pos_ids_image=vin["pos_ids_image"],
        pos_ids_all=vin["pos_ids_all"],
        image_token_num=vin["image_token_num"],
        temperature=temperature,
        cfg=cfg,
    )
    return out["raw_codes"]  # (B, T, L, S, D) in {0,1}


def _run_split(scorer, vin, temperature, cfg, t_cut, forced, seed):
    torch.manual_seed(seed)
    state = generate_visual_ckpt(
        scorer.model,
        prefix_input_ids=vin["prefix_input_ids"],
        attention_mask=vin["attention_mask"],
        pos_ids_image=vin["pos_ids_image"],
        pos_ids_all=vin["pos_ids_all"],
        image_token_num=vin["image_token_num"],
        temperature=temperature,
        cfg=cfg,
        stop_at=t_cut,
        forced_tokens=forced,
    )
    out = generate_visual_ckpt(
        scorer.model,
        prefix_input_ids=None, attention_mask=None,
        pos_ids_image=None, pos_ids_all=None,
        image_token_num=vin["image_token_num"],
        temperature=temperature, cfg=cfg,
        start_state=state,
    )
    return out["raw_codes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=os.environ.get(
        "BOSS_UNIAR_MODEL", "models/UniAR-SFT"))
    ap.add_argument("--prompt", default="A red apple sitting on a wooden table.")
    ap.add_argument("--ar_h", type=int, default=960)
    ap.add_argument("--ar_w", type=int, default=960)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--cfg", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chat_template", default=None,
                    help="path to a chat_template.jinja (the SFT processor ships "
                         "without one; the paper borrows the RL template)")
    ap.add_argument("--out_image", default=None,
                    help="where to save the decoded split image "
                         "(default: <output_dir>/uniar_suffix_check.png)")
    args = ap.parse_args()

    add_uniar_to_path()
    scorer = UniARScorer(args.model_path, temperature=args.temperature, cfg=args.cfg,
                         ar_h=args.ar_h, ar_w=args.ar_w,
                         chat_template=args.chat_template)
    vin = scorer._visual_inputs(args.prompt, 1)
    T = vin["image_token_num"]
    print(f"[smoke] image_token_num = {T}")

    print("\n[smoke] === Test 1: ckpt full run vs vanilla generate_visual ===")
    t0 = time.time()
    torch.manual_seed(args.seed)
    raw_vanilla = scorer.model.generate_visual(
        prefix_input_ids=vin["prefix_input_ids"],
        attention_mask=vin["attention_mask"],
        pos_ids_image=vin["pos_ids_image"],
        pos_ids_all=vin["pos_ids_all"],
        image_token_num=vin["image_token_num"],
        temperature=args.temperature, cfg=args.cfg,
        show_progress=False, return_raw_codes=True,
    )
    print(f"  vanilla:   {time.time() - t0:.1f}s, shape={tuple(raw_vanilla.shape)}")

    t0 = time.time()
    raw_ckpt = _run_ckpt_full(scorer, vin, args.temperature, args.cfg, args.seed)
    print(f"  ckpt-full: {time.time() - t0:.1f}s, shape={tuple(raw_ckpt.shape)}")

    match = torch.equal(raw_vanilla.to(raw_ckpt.device), raw_ckpt)
    print(f"  match: {match}")
    if not match:
        diff = (raw_vanilla.to(raw_ckpt.device) != raw_ckpt).any(dim=(-1, -2, -3))
        first = diff.any(0).nonzero()
        print(f"  first diverging step: {first[:5].tolist() if len(first) else 'n/a'}")

    print("\n[smoke] === Test 2: teacher-force first t_cut, then sample suffix ===")
    t_cut = T // 2
    forced_prefix = raw_vanilla[0][:t_cut]  # (t_cut, L, S, D) in {0,1}

    t0 = time.time()
    raw_split = _run_split(scorer, vin, args.temperature, args.cfg,
                           t_cut=t_cut, forced=forced_prefix, seed=args.seed + 1)
    print(f"  split (t_cut={t_cut}): {time.time() - t0:.1f}s, "
          f"shape={tuple(raw_split.shape)}")

    prefix_match = torch.equal(raw_split[0, :t_cut], forced_prefix.to(raw_split.device))
    print(f"  prefix[:{t_cut}] matches forced source: {prefix_match}")
    suffix_differs = not torch.equal(
        raw_split[0, t_cut:], raw_vanilla.to(raw_split.device)[0, t_cut:]
    )
    print(f"  suffix[{t_cut}:] differs from vanilla suffix: {suffix_differs}")

    print("\n[smoke] === Test 3: decode split output ===")
    image = scorer.decode_one(raw_split[0])
    out_path = args.out_image or os.path.join("results", "diagnostics",
                                              "uniar_suffix_check.png")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    image.save(out_path)
    print(f"  decoded image saved to {out_path}")

    print("\n[smoke] All tests done.")


if __name__ == "__main__":
    main()
