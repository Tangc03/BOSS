"""Janus-Pro backend: autoregressive image generation + self-verification.

Janus-Pro is a unified model, so the *same* weights generate the image and
answer the verification questions -- the self-contained generate-then-verify
loop the paper studies.

The generation loop is a faithful port of the reference Janus inference code
with one addition that BOSS needs: :meth:`JanusBackend.generate` accepts
``init_tokens``, a batch of already-generated visual tokens that are prefilled
(teacher-forced) before sampling resumes.  That is what makes a Phase-2 suffix
branch cost only ``T - t_cut`` tokens.

Requires the Janus code base (``janus.models.VLChatProcessor``); point
``BOSS_JANUS_ROOT`` at a checkout of https://github.com/deepseek-ai/Janus.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import PIL.Image

from boss.grading import is_yesno, match_answer
from boss.paths import add_janus_to_path

JANUS_IMAGE_TOKEN_NUM = 576  # 24x24 grid
JANUS_IMG_SIZE = 384
JANUS_PATCH_SIZE = 16


class JanusBackend:
    """Generator + self-verifier for Janus-Pro 7B.

    Parameters
    ----------
    model_path:
        Local directory or HF id of the Janus-Pro checkpoint.
    cfg_weight, temperature:
        Classifier-free-guidance weight and sampling temperature (the paper uses
        5.0 and 1.0).
    """

    def __init__(
        self,
        model_path: str,
        cfg_weight: float = 5.0,
        temperature: float = 1.0,
        image_token_num: int = JANUS_IMAGE_TOKEN_NUM,
        img_size: int = JANUS_IMG_SIZE,
        patch_size: int = JANUS_PATCH_SIZE,
    ) -> None:
        add_janus_to_path()
        from janus.models import VLChatProcessor
        from transformers import AutoModelForCausalLM

        self.cfg_weight = cfg_weight
        self.temperature = temperature
        self.image_token_num = image_token_num
        self.img_size = img_size
        self.patch_size = patch_size

        self.processor = VLChatProcessor.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.model = self.model.to(torch.bfloat16).cuda().eval()

    # ------------------------------------------------------------------ generation

    @torch.inference_mode()
    def _text_prefix_embeds(self, prompt: str, parallel_size: int) -> torch.Tensor:
        """Duplicated text-prompt embeddings (conditional + unconditional for CFG)."""
        conversation = [
            {"role": "User", "content": prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft_format = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation,
            sft_format=self.processor.sft_format,
            system_prompt="",
        )
        full_prompt = sft_format + self.processor.image_start_tag

        input_ids = torch.LongTensor(self.processor.tokenizer.encode(full_prompt))

        tokens = torch.zeros((parallel_size * 2, len(input_ids)), dtype=torch.int).cuda()
        for i in range(parallel_size * 2):
            tokens[i, :] = input_ids
            if i % 2 != 0:
                tokens[i, 1:-1] = self.processor.pad_id

        return self.model.language_model.get_input_embeddings()(tokens)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        batch: int = 1,
        init_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[List[PIL.Image.Image], torch.Tensor]:
        """Sample ``batch`` images for ``prompt``.

        Parameters
        ----------
        init_tokens:
            Optional ``[batch, T_prefix]`` tensor of visual tokens to prefill.
            The remaining ``image_token_num - T_prefix`` tokens are sampled, which
            is exactly a BOSS Phase-2 suffix branch.

        Returns
        -------
        ``(images, tokens)`` where ``tokens`` is ``[batch, image_token_num]``.
        """
        model, processor = self.model, self.processor
        image_token_num = self.image_token_num
        parallel_size = batch

        inputs_embeds = self._text_prefix_embeds(prompt, parallel_size)

        generated_tokens = torch.zeros(
            (parallel_size, image_token_num), dtype=torch.int
        ).cuda()

        past_key_values = None
        start_idx = 0

        if init_tokens is not None:
            t_prefix = init_tokens.shape[1]
            generated_tokens[:, :t_prefix] = init_tokens
            start_idx = t_prefix

            # Step 1: text prompt.
            outputs = model.language_model.model(
                inputs_embeds=inputs_embeds,
                use_cache=True,
                past_key_values=None,
            )
            past_key_values = outputs.past_key_values

            # Step 2: all prefix tokens at once (duplicated for CFG).
            prefix_dup = torch.cat([init_tokens, init_tokens], dim=0)  # [2B, T_prefix]
            img_embeds_flat = model.prepare_gen_img_embeds(prefix_dup.reshape(-1))
            dim = img_embeds_flat.shape[-1]
            prefix_embeds = img_embeds_flat.reshape(parallel_size * 2, t_prefix, dim)

            outputs = model.language_model.model(
                inputs_embeds=prefix_embeds,
                use_cache=True,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values

            # Sample the first token after the prefix.
            logits = model.gen_head(outputs.last_hidden_state[:, -1, :])
            logit_cond = logits[0::2, :]
            logit_uncond = logits[1::2, :]
            logits = logit_uncond + self.cfg_weight * (logit_cond - logit_uncond)
            probs = torch.softmax(logits / self.temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            if start_idx < image_token_num:
                generated_tokens[:, start_idx] = next_token.squeeze(dim=-1)
                next_token_flat = torch.cat(
                    [next_token.unsqueeze(1), next_token.unsqueeze(1)], dim=1
                ).view(-1)
                inputs_embeds = model.prepare_gen_img_embeds(next_token_flat).unsqueeze(dim=1)
                start_idx += 1

        for i in range(start_idx, image_token_num):
            outputs = model.language_model.model(
                inputs_embeds=inputs_embeds,
                use_cache=True,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values

            logits = model.gen_head(outputs.last_hidden_state[:, -1, :])
            logit_cond = logits[0::2, :]
            logit_uncond = logits[1::2, :]
            logits = logit_uncond + self.cfg_weight * (logit_cond - logit_uncond)
            probs = torch.softmax(logits / self.temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated_tokens[:, i] = next_token.squeeze(dim=-1)

            next_token_flat = torch.cat(
                [next_token.unsqueeze(1), next_token.unsqueeze(1)], dim=1
            ).view(-1)
            inputs_embeds = model.prepare_gen_img_embeds(next_token_flat).unsqueeze(dim=1)

        dec = model.gen_vision_model.decode_code(
            generated_tokens.to(dtype=torch.int),
            shape=[parallel_size, 8, self.img_size // self.patch_size,
                   self.img_size // self.patch_size],
        )
        dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
        dec = np.clip((dec + 1) / 2 * 255, 0, 255)
        images = [PIL.Image.fromarray(dec[i].astype(np.uint8)) for i in range(parallel_size)]
        return images, generated_tokens

    # -------------------------------------------------------------- verification

    @torch.inference_mode()
    def vqa(self, image: PIL.Image.Image, question: str, expected: Optional[str] = None) -> dict:
        """Ask one verification question about ``image``.

        Returns the free-form answer plus the Yes/No logits, from which the
        self-verification score of Eq. (1) is derived.
        """
        model, processor = self.model, self.processor
        if is_yesno(expected):
            q_text = f"<image_placeholder>\n{question} Answer with Yes or No."
        else:
            q_text = f"<image_placeholder>\n{question} Answer briefly."

        conversation = [
            {"role": "User", "content": q_text, "images": ["placeholder"]},
            {"role": "Assistant", "content": ""},
        ]
        prepare_inputs = processor(
            conversations=conversation, images=[image], force_batchify=True,
        ).to(model.device)

        inputs_embeds = model.prepare_inputs_embeds(**prepare_inputs)
        outputs = model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            use_cache=True,
        )
        logits = outputs.logits[:, -1, :]

        yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]
        yes_logit = logits[0, yes_id].item()
        no_logit = logits[0, no_id].item()

        gen_outputs = model.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=prepare_inputs.attention_mask,
            pad_token_id=processor.tokenizer.eos_token_id,
            bos_token_id=processor.tokenizer.bos_token_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            max_new_tokens=20,
            do_sample=False,
            use_cache=True,
        )
        answer = processor.tokenizer.decode(
            gen_outputs[0].cpu().tolist(), skip_special_tokens=True
        ).strip()

        return {
            "answer": answer,
            "yes_logit": yes_logit,
            "no_logit": no_logit,
            "yes_prob": torch.softmax(
                torch.tensor([yes_logit, no_logit]), dim=0
            )[0].item(),
        }

    def score(self, image: PIL.Image.Image, vqa_list: Sequence[Tuple[str, str]]):
        """Self-verification score of one image.

        Returns ``(scores, details, agg_score)``:

        * ``scores`` -- per-question satisfaction probability in ``[0, 1]``;
        * ``details`` -- per-question dicts (question, expected, answer,
          yes_prob, sat_prob);
        * ``agg_score`` -- mean log-probability, the *ranking* signal used to
          pick candidates and prefixes.  It is never reported as a quality
          metric.
        """
        scores: List[float] = []
        details: List[dict] = []
        for question, expected in vqa_list:
            r = self.vqa(image, question, expected)
            expected_lower = str(expected).strip().lower()
            if expected_lower == "no":
                sat_prob = 1.0 - r["yes_prob"]
            elif expected_lower == "yes":
                sat_prob = r["yes_prob"]
            else:
                sat_prob = 1.0 if match_answer(r["answer"], expected) else 0.0
            scores.append(sat_prob)
            details.append({
                "question": question,
                "expected": expected,
                "answer": r["answer"],
                "yes_prob": r["yes_prob"],
                "sat_prob": sat_prob,
            })

        eps = 1e-6
        agg_score = float(np.mean([np.log(s + eps) for s in scores]))
        return scores, details, agg_score

    # ------------------------------------------------------------------ helpers

    def satisfaction_rate(self, scores: Sequence[float], threshold: float = 0.5) -> float:
        """Eq. (1): fraction of questions whose satisfaction probability > 0.5."""
        return float(np.mean([s >= threshold for s in scores])) if len(scores) else 0.0
