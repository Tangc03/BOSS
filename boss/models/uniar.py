"""UniAR backend: AR generation, suffix resume, and latent self-verification.

Two pieces are ported here from the experiment code:

1. :func:`generate_visual_ckpt` -- UniAR's ``generate_visual`` loop with
   *checkpointing* (return the KV-cache state after ``stop_at`` steps and resume
   from it) and *teacher forcing* (replay stored BSQ codes instead of sampling).
   Together they implement a BOSS Phase-2 suffix branch on UniAR: replay the
   first ``t_cut`` codes of a Phase-1 rollout, then sample the remaining tokens.

2. :class:`UniARScorer` -- batch generation plus **latent** self-verification:
   candidates are scored by injecting their BSQ features straight into the
   understanding forward, skipping the SD3 decode and the vision re-encode.
   The paper validates this path against the decode-then-re-encode path
   (Pearson r = 0.98, 100% argmax agreement), so only the finally selected image
   is decoded to RGB.

Requires the UniAR code base (``uniar`` package and ``inference.visual_inputs``);
point ``BOSS_UNIAR_ROOT`` at a checkout of https://github.com/ShareLab-SII/UniAR.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from boss.grading import NUMBER_WORDS
from boss.paths import add_uniar_to_path

UNIAR_AR_H = 960
UNIAR_AR_W = 960
UNIAR_IMAGE_TOKEN_NUM = 900  # (960 / 16 / 2) ** 2
UNIAR_UPSAMPLING_RATIO = 1.067


@torch.no_grad()
def generate_visual_ckpt(
    model,
    prefix_input_ids: Optional[torch.LongTensor],
    attention_mask: Optional[torch.Tensor],
    pos_ids_image: Optional[torch.LongTensor],
    pos_ids_all: Optional[torch.LongTensor],
    image_token_num: int,
    temperature: float,
    cfg: float = 1.0,
    start_state: Optional[dict] = None,
    stop_at: Optional[int] = None,
    forced_tokens: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> dict:
    """Run UniAR's AR visual loop with optional resume and teacher forcing.

    Args:
      model: ``UniARForConditionalGeneration``.
      prefix_input_ids, attention_mask, pos_ids_image, pos_ids_all: as in
        ``generate_visual``.  Ignored when ``start_state`` is provided.
      image_token_num: total AR steps for a full image (900 at 960x960).
      temperature, cfg: as in ``generate_visual``.
      start_state: state dict from a prior call with ``stop_at < image_token_num``;
        resume at ``start_state["next_i"]``.
      stop_at: return the state after step ``stop_at - 1`` (i.e. after generating
        ``stop_at`` tokens).  ``None`` runs to completion.
      forced_tokens: raw BSQ codes of shape ``(T, num_levels, spatial_merge_unit,
        bsq_dim)`` with values in ``{0, 1}``.  Step ``i`` uses
        ``forced_tokens[i]`` instead of multinomial sampling while
        ``i < len(forced_tokens)``; later steps sample.
      generator: ``torch.Generator`` for reproducible sampling.

    Returns:
      Terminal call (``stop_at is None`` or ``stop_at == image_token_num``):
        ``{"indices": <BSQ indices (B, T)>, "raw_codes": <(B, T, L, S, D) in {0,1}>}``.
      Intermediate call: a state dict suitable as ``start_state``.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if not getattr(model.config, "visual_transformer_decoder", False):
        raise NotImplementedError(
            "generate_visual_ckpt requires visual_transformer_decoder=True"
        )

    vision_cfg = model.visual.config
    num_deepstack = len(vision_cfg.deepstack_visual_indexes)
    spatial_merge_unit = model.visual.spatial_merge_unit

    if start_state is None:
        generated = []
        hidden_state_list = []
        past_key_values = None
        inputs_embeds = None
        deepstack_visual_embeds = None
        ori_hidden_state = None
        incremental_attention_mask = attention_mask
        start_i = 0
        use_cfg = cfg > 1.0
        saved_prefix_input_ids = prefix_input_ids
        saved_attention_mask = attention_mask
        saved_pos_ids_image = pos_ids_image
        saved_pos_ids_all = pos_ids_all
    else:
        generated = list(start_state["generated"])
        hidden_state_list = list(start_state["hidden_state_list"])
        past_key_values = start_state["past_key_values"]
        inputs_embeds = start_state["inputs_embeds"]
        deepstack_visual_embeds = start_state["deepstack_visual_embeds"]
        ori_hidden_state = start_state["ori_hidden_state"]
        incremental_attention_mask = start_state["incremental_attention_mask"]
        start_i = start_state["next_i"]
        use_cfg = start_state["use_cfg"]
        saved_prefix_input_ids = start_state["prefix_input_ids"]
        saved_attention_mask = start_state["attention_mask"]
        saved_pos_ids_image = start_state["pos_ids_image"]
        saved_pos_ids_all = start_state["pos_ids_all"]
        prefix_input_ids = saved_prefix_input_ids
        pos_ids_image = saved_pos_ids_image
        pos_ids_all = saved_pos_ids_all

    end_i = image_token_num if stop_at is None else stop_at
    if end_i < start_i:
        raise ValueError(f"stop_at ({end_i}) < start_i ({start_i})")

    for i in range(start_i, end_i):
        if i > 0:
            ones = torch.ones(
                (incremental_attention_mask.shape[0], 1),
                device=incremental_attention_mask.device,
                dtype=incremental_attention_mask.dtype,
            )
            incremental_attention_mask = torch.cat(
                [incremental_attention_mask, ones], dim=1
            )

        if i == 0:
            pos_ids_prefix = pos_ids_all[:, :, : prefix_input_ids.shape[1]]
            hidden_states, past_key_values = model.image_gen_step(
                input_ids=prefix_input_ids,
                attention_mask=incremental_attention_mask,
                position_ids=pos_ids_prefix,
                past_key_values=None,
                use_cache=True,
            )
            ori_hidden_state = hidden_states
        else:
            hidden_states, past_key_values = model.image_gen_step(
                inputs_embeds=inputs_embeds,
                deepstack_visual_embeds=deepstack_visual_embeds,
                attention_mask=incremental_attention_mask,
                position_ids=pos_ids_image[:, :, i - 1: i],
                past_key_values=past_key_values,
                use_cache=True,
            )

        hidden_state_list.append(hidden_states[:, -1, :].unsqueeze(1))

        generated_hidden_states = torch.cat(hidden_state_list, dim=1)
        combined_hidden_states = torch.cat(
            [ori_hidden_state[:, :-1, :], generated_hidden_states], dim=1
        )
        pos_ids_refine = pos_ids_all[..., : combined_hidden_states.shape[1]]
        vistok_logits = model.visual_transformer_pred(
            combined_hidden_states,
            position_ids=pos_ids_refine,
            attention_mask=incremental_attention_mask,
        )

        if use_cfg:
            bs = vistok_logits.shape[0]
            cond_logits = vistok_logits[: bs // 2]
            uncond_logits = vistok_logits[bs // 2:]
            vistok_logits = uncond_logits + cfg * (cond_logits - uncond_logits)
            vistok_logits = torch.cat([vistok_logits, vistok_logits], dim=0)

        num_levels = 1 + num_deepstack
        vistok_shape = (-1, num_levels, spatial_merge_unit, vision_cfg.bsq_dim, 2)
        vistok_logits = vistok_logits.view(vistok_shape)
        vistok_logits = vistok_logits / temperature

        if forced_tokens is not None and i < forced_tokens.shape[0]:
            forced = forced_tokens[i].to(model.device)  # (L, S, D) in {0,1}
            vistok_pred = forced.unsqueeze(0).expand(
                vistok_logits.shape[0], *forced.shape
            ).contiguous().to(torch.int64)
        else:
            probs = vistok_logits.flatten(0, -2).softmax(-1)
            if generator is not None:
                vistok_pred = torch.multinomial(probs, num_samples=1, generator=generator)
            else:
                vistok_pred = torch.multinomial(probs, num_samples=1)
            vistok_pred = vistok_pred.view(vistok_logits.shape[:-1])

        (inputs_embeds_main, deepstack_visual_embeds) = (
            model.visual.bsq_indices_to_features(
                vistok_pred.to(model.device),
                spatial_merge_unit=spatial_merge_unit,
                with_merger=True,
            )
        )
        inputs_embeds = inputs_embeds_main
        generated.append(vistok_pred)

    if end_i < image_token_num:
        return {
            "generated": generated,
            "hidden_state_list": hidden_state_list,
            "past_key_values": past_key_values,
            "inputs_embeds": inputs_embeds,
            "deepstack_visual_embeds": deepstack_visual_embeds,
            "ori_hidden_state": ori_hidden_state,
            "incremental_attention_mask": incremental_attention_mask,
            "next_i": end_i,
            "use_cfg": use_cfg,
            "prefix_input_ids": saved_prefix_input_ids,
            "attention_mask": saved_attention_mask,
            "pos_ids_image": saved_pos_ids_image,
            "pos_ids_all": saved_pos_ids_all,
            "image_token_num": image_token_num,
        }

    # Terminal path: convert generated BSQ codes to indices.
    vistok_all = torch.stack(generated).permute(1, 0, 2, 3, 4)
    raw_all = vistok_all.clone()  # {0,1}
    vistok_all = vistok_all * 2 - 1  # {-1,+1}
    if use_cfg:
        bs = vistok_all.shape[0]
        cond_codes = vistok_all[: bs // 2].to(model.device)
        cond_raw = raw_all[: bs // 2]
    else:
        cond_codes = vistok_all.to(model.device)
        cond_raw = raw_all
    return {
        "indices": model.visual.bsq.codes_to_indexes(cond_codes),
        "raw_codes": cond_raw,
    }


class UniARScorer:
    """UniAR generator + latent self-verifier + RGB decoder.

    Parameters
    ----------
    model_path:
        UniAR checkpoint directory (SFT or RL variant).
    chat_template:
        Optional path to a ``chat_template.jinja``.  The SFT processor ships
        without one; the paper borrows the RL template, which is byte-identical
        to the Qwen3-VL template.
    """

    def __init__(
        self,
        model_path: str,
        temperature: float = 1.0,
        cfg: float = 1.5,
        ar_h: int = UNIAR_AR_H,
        ar_w: int = UNIAR_AR_W,
        chat_template: Optional[str] = None,
    ) -> None:
        add_uniar_to_path()
        from transformers import AutoProcessor
        from uniar import UniARForConditionalGeneration, UniARVisualDecoder
        from inference.visual_inputs import prepare_visual_inputs

        self._prepare_visual_inputs = prepare_visual_inputs
        self.device = torch.device("cuda")
        self.temperature = temperature
        self.cfg = cfg
        self.ar_h, self.ar_w = ar_h, ar_w

        print(f"[uniar] loading {model_path} ...")
        self.model = UniARForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        ).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_path, padding_side="left")
        self._maybe_load_chat_template(chat_template)
        self.decoder = UniARVisualDecoder.from_pretrained(model_path, device=self.device)

        tok = self.processor.tokenizer
        self.yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        self.no_id = tok.encode("No", add_special_tokens=False)[0]
        # First-token id of each number word, for soft count scoring.
        self.num_ids = {w: tok.encode(f" {w}", add_special_tokens=False)[0]
                        for w in NUMBER_WORDS}
        print("[uniar] loaded.")

    def _maybe_load_chat_template(self, chat_template: Optional[str]) -> None:
        if getattr(self.processor, "chat_template", None):
            return
        path = chat_template or os.environ.get("BOSS_UNIAR_CHAT_TEMPLATE")
        if path and os.path.exists(path):
            with open(path) as f:
                self.processor.chat_template = f.read()
            print(f"[uniar] loaded chat template from {path}")
        else:
            print("[uniar] WARNING: processor has no chat_template; pass "
                  "--chat_template or set BOSS_UNIAR_CHAT_TEMPLATE")

    # ------------------------------------------------------------------ generation

    def _visual_inputs(self, prompt: str, batch: int) -> dict:
        return self._prepare_visual_inputs(
            [prompt] * batch, self.model, self.processor, self.ar_h, self.ar_w
        )

    @torch.no_grad()
    def generate(self, prompt: str, batch: int) -> torch.Tensor:
        """Batch-generate ``batch`` full images -> raw codes ``(B, T, L, S, D)`` in {0,1}."""
        vin = self._visual_inputs(prompt, batch)
        return self.model.generate_visual(
            prefix_input_ids=vin["prefix_input_ids"],
            attention_mask=vin["attention_mask"],
            pos_ids_image=vin["pos_ids_image"],
            pos_ids_all=vin["pos_ids_all"],
            image_token_num=vin["image_token_num"],
            temperature=self.temperature, cfg=self.cfg,
            show_progress=False, return_raw_codes=True,
        )

    @torch.no_grad()
    def generate_suffix(self, prompt: str, forced_prefix: torch.Tensor, batch: int) -> torch.Tensor:
        """Teacher-force ``forced_prefix`` ``(t_cut, L, S, D)`` then sample the suffix.

        This is a BOSS Phase-2 branch: ``batch`` independent suffixes are drawn
        from the same prefix.
        """
        vin = self._visual_inputs(prompt, batch)
        state = generate_visual_ckpt(
            self.model,
            prefix_input_ids=vin["prefix_input_ids"],
            attention_mask=vin["attention_mask"],
            pos_ids_image=vin["pos_ids_image"],
            pos_ids_all=vin["pos_ids_all"],
            image_token_num=vin["image_token_num"],
            temperature=self.temperature, cfg=self.cfg,
            stop_at=forced_prefix.shape[0],
            forced_tokens=forced_prefix,
        )
        out = generate_visual_ckpt(
            self.model,
            prefix_input_ids=None, attention_mask=None,
            pos_ids_image=None, pos_ids_all=None,
            image_token_num=vin["image_token_num"],
            temperature=self.temperature, cfg=self.cfg,
            start_state=state,
        )
        return out["raw_codes"]  # (batch, T, L, S, D)

    # -------------------------------------------------------------- verification

    @torch.no_grad()
    def self_verify(self, raw_codes_1: torch.Tensor, vqa_list: Sequence[Tuple[str, str]]):
        """Latent self-verification of one image.

        ``raw_codes_1`` is ``(T, L, S, D)`` in ``{0, 1}`` for a single generated
        image.  All questions of the prompt are batched into one forward pass:
        the image's BSQ features are computed once and injected into every
        question row (identical across rows, so this is exact -- no precision
        change versus a per-question loop).  Left padding aligns variable-length
        question prompts so each row's last position is the answer slot.

        Returns ``(scores, details, agg)`` with the same schema as
        :meth:`boss.models.janus.JanusBackend.score`.
        """
        codes = raw_codes_1.unsqueeze(0).to(self.device)
        image_embeds, deepstack = self.model.visual.bsq_indices_to_features(
            codes, spatial_merge_unit=self.model.visual.spatial_merge_unit, with_merger=True,
        )
        logits_last = self._forward_last_logits_batched(vqa_list, image_embeds, deepstack)

        scores: List[float] = []
        details: List[dict] = []
        number_words = list(NUMBER_WORDS)
        for qi, (question, expected) in enumerate(vqa_list):
            el = str(expected).strip().lower()
            ll = logits_last[qi]
            if el in ("yes", "no"):
                pair = torch.stack([ll[self.yes_id], ll[self.no_id]]).float()
                yes_prob = torch.softmax(pair, 0)[0].item()
                sat = yes_prob if el == "yes" else 1.0 - yes_prob
                answer = "Yes" if yes_prob >= 0.5 else "No"
            else:
                num_logits = torch.stack([ll[self.num_ids[w]] for w in number_words]).float()
                probs = torch.softmax(num_logits, 0)
                widx = number_words.index(el) if el in NUMBER_WORDS else None
                sat = probs[widx].item() if widx is not None else 0.0
                answer = number_words[int(torch.argmax(num_logits))]
            scores.append(sat)
            details.append({
                "question": question, "expected": expected,
                "answer": answer, "sat_prob": sat,
            })
        eps = 1e-6
        agg = float(np.mean([np.log(s + eps) for s in scores]))
        return scores, details, agg

    @torch.no_grad()
    def _forward_last_logits_batched(self, vqa_list, image_embeds, deepstack):
        """One forward over all questions of an image.

        Returns ``(Q, vocab)`` logits at each question's final (answer) position.
        """
        from PIL import Image

        dummy = Image.new("RGB", (self.ar_w, self.ar_h))
        all_messages = []
        for question, expected in vqa_list:
            el = str(expected).strip().lower()
            q_text = (f"{question} Answer with Yes or No." if el in ("yes", "no")
                      else f"{question} Answer briefly.")
            all_messages.append([{"role": "user", "content": [
                {"type": "image", "image": dummy},
                {"type": "text", "text": q_text},
            ]}])
        # padding_side='left' (set at load) -> every row's last token is the answer slot.
        texts = [self.processor.apply_chat_template(
                     m, tokenize=False, add_generation_prompt=True) for m in all_messages]
        inputs = self.processor(
            text=texts, images=[dummy] * len(texts), padding=True, return_tensors="pt",
        ).to(self.device)
        inputs.pop("mm_token_type_ids", None)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        image_grid_thw = inputs["image_grid_thw"]

        num_questions = input_ids.shape[0]
        mask = input_ids == self.model.config.image_token_id  # (Q, L)
        inputs_embeds = self.model.get_input_embeddings()(input_ids)

        # Inject the SAME image features into every row's placeholder block.
        emb = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)  # (900, D)
        emb_rows = emb.unsqueeze(0).expand(num_questions, -1, -1).reshape(-1, emb.shape[-1])
        inputs_embeds = inputs_embeds.masked_scatter(
            mask.unsqueeze(-1).expand_as(inputs_embeds), emb_rows)
        deepstack_rows = [d.unsqueeze(0).expand(num_questions, -1, -1).reshape(-1, d.shape[-1])
                          for d in deepstack]

        position_ids, _ = self.model.model.get_rope_index(
            input_ids, image_grid_thw, None, attention_mask,
        )
        text_model = self.model.model.language_model
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = text_model(
                inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                position_ids=position_ids, use_cache=False,
                deepstack_visual_embeds=deepstack_rows, visual_pos_masks=mask,
            )
            logits_last = self.model.lm_head(outputs.last_hidden_state[:, -1, :])  # (Q, V)
        return logits_last

    # -------------------------------------------------------------------- decode

    @torch.no_grad()
    def decode_one(self, raw_codes_1: torch.Tensor):
        """Decode one image's raw codes ``(T, L, S, D)`` to a PIL image."""
        codes = raw_codes_1.unsqueeze(0).float() * 2 - 1
        indices = self.model.visual.bsq.codes_to_indexes(codes)
        images = self.decoder.decode(
            indices, ar_height=self.ar_h, ar_width=self.ar_w,
            upsampling_ratio=UNIAR_UPSAMPLING_RATIO,
        )
        return images[0]
