"""Judge A: Qwen-3.5-9B VL (``AutoModelForImageTextToText``)."""

from __future__ import annotations

from typing import Any, Optional

from boss.judges.base import VLMJudge


class QwenJudge(VLMJudge):
    """Greedy VQA with Qwen-3.5-9B VL.

    ``enable_thinking=False`` keeps the answers short enough for the
    yes/no + count grading rules to apply.
    """

    answer_key = "qwen_answer"
    name = "qwen"

    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 20,
        device_map: str = "cuda",
        dtype: str = "bfloat16",
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.max_new_tokens = max_new_tokens
        print(f"[{self.name}] loading {model_path} ...")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=getattr(torch, dtype),
            device_map=device_map,
            trust_remote_code=True,
        ).eval()
        print(f"[{self.name}] loaded.")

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
            enable_thinking=False,
        ).to(self.model.device)
        with torch.inference_mode():
            gen_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
            )
        output_ids = gen_ids[0, inputs.input_ids.shape[1]:]
        return self.processor.decode(output_ids, skip_special_tokens=True).strip()
