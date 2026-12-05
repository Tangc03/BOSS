"""UniAR's own understanding mode used as an RGB-path verifier.

This is *not* an external judge: it answers the VQA questions with the same
UniAR checkpoint that generated the image, but through the normal
image-in-context path (decoded RGB -> vision encoder -> LM), instead of the
latent path used during search.  Comparing the two is the validation reported
in the paper (Pearson r = 0.98, 100% argmax agreement).
"""

from __future__ import annotations

import os
from typing import Any, Optional

from boss.judges.base import VLMJudge
from boss.paths import add_uniar_to_path


class UniARSelfJudge(VLMJudge):
    """Greedy VQA with UniAR's understanding mode."""

    answer_key = "uniar_answer"
    name = "uniar-self"

    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 20,
        chat_template: Optional[str] = None,
        dtype: str = "bfloat16",
        device: str = "cuda",
    ) -> None:
        import torch
        from transformers import AutoProcessor

        add_uniar_to_path()
        from uniar import UniARForConditionalGeneration

        self._torch = torch
        self.max_new_tokens = max_new_tokens
        self.device = torch.device(device)
        print(f"[{self.name}] loading {model_path} ...")
        self.processor = AutoProcessor.from_pretrained(model_path)
        self._maybe_load_chat_template(chat_template)
        self.model = UniARForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=getattr(torch, dtype),
            attn_implementation="flash_attention_2",
        ).to(self.device).eval()
        print(f"[{self.name}] loaded.")

    def _maybe_load_chat_template(self, chat_template: Optional[str]) -> None:
        if getattr(self.processor, "chat_template", None):
            return
        path = chat_template or os.environ.get("BOSS_UNIAR_CHAT_TEMPLATE")
        if path and os.path.exists(path):
            with open(path) as f:
                self.processor.chat_template = f.read()
            print(f"[{self.name}] loaded chat template from {path}")
        else:
            print(f"[{self.name}] WARNING: processor has no chat_template; pass "
                  "--chat_template or set BOSS_UNIAR_CHAT_TEMPLATE")

    def ask(self, image: Any, q_text: str) -> str:
        torch = self._torch
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": q_text},
            ],
        }]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.device)
        inputs.pop("mm_token_type_ids", None)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gen = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
            )
        out_ids = gen[0, inputs.input_ids.shape[1]:]
        return self.processor.decode(out_ids, skip_special_tokens=True).strip()
