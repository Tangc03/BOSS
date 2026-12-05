"""Judge B: Ovis-U1-3B, an independently developed VLM (Appendix B).

Ported from the experiment code's ``ask_ovis``; the grading rules and the
question strings are shared with judge A through :mod:`boss.grading`, so the two
judges differ *only* in the model that answers.
"""

from __future__ import annotations

from typing import Any

from boss.judges.base import VLMJudge


class OvisJudge(VLMJudge):
    """Greedy VQA with Ovis-U1 (trust_remote_code custom architecture)."""

    answer_key = "judge_answer"
    name = "judge2"

    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 20,
        dtype: str = "bfloat16",
        device: str = "cuda",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        self._torch = torch
        self.max_new_tokens = max_new_tokens
        print(f"[{self.name}] loading {model_path} ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=getattr(torch, dtype), trust_remote_code=True,
        ).eval().to(device)
        self.text_tokenizer = self.model.get_text_tokenizer()
        print(f"[{self.name}] loaded.")

    def ask(self, image: Any, q_text: str) -> str:
        """One VQA round; mirrors Ovis-U1's ``ovis_evaluation/common.py``."""
        torch = self._torch
        prompt = "<image>\n" + q_text
        _, input_ids, pixel_values, grid_thws = self.model.preprocess_inputs(
            prompt,
            [image],
            generation_preface="",
            return_labels=False,
            propagate_exception=False,
            multimodal_type="single_image",
            fix_sample_overall_length_navit=False,
            enable_thinking=False,
        )
        attention_mask = torch.ne(input_ids, self.text_tokenizer.pad_token_id)
        input_ids = input_ids.unsqueeze(0).to(device=self.model.device)
        attention_mask = attention_mask.unsqueeze(0).to(device=self.model.device)
        if pixel_values is not None:
            pixel_values = pixel_values.to(device=self.model.device, dtype=torch.bfloat16)
        if grid_thws is not None:
            grid_thws = grid_thws.to(device=self.model.device)
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                grid_thws=grid_thws,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                top_p=None, top_k=None, temperature=None,
                repetition_penalty=None,
                eos_token_id=self.text_tokenizer.eos_token_id,
                pad_token_id=self.text_tokenizer.pad_token_id,
                use_cache=True,
            )[0]
        # Ovis-U1's generate() returns ONLY the newly generated tokens, so
        # unlike Qwen there is no prompt prefix to strip.
        return self.text_tokenizer.decode(output_ids, skip_special_tokens=True).strip()
