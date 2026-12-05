"""Common interface for the external judges and the RGB self-verifier.

A judge only has to answer one VQA question about one image; everything else
(question rendering, grading, output schema, resume logic) lives in
:mod:`boss.judges.runner` and :mod:`boss.grading` so that *all* judges differ
only in the VLM that answers.

Judges in the paper
-------------------
``QwenJudge``      judge A -- Qwen-3.5-9B VL, used for every number in the paper
``OvisJudge``      judge B -- Ovis-U1-3B, the independent replication (Appendix B)
``UniARSelfJudge`` UniAR's own understanding mode on decoded RGB images, used to
                   validate the latent self-verifier against the RGB path
"""

from __future__ import annotations

from typing import Any


class VLMJudge:
    """Base class: load once, then answer ``ask(image, question)``."""

    #: Key under which the raw answer is stored in each verdict dict.
    answer_key: str = "judge_answer"
    #: Human-readable name used in log lines.
    name: str = "judge"

    def ask(self, image: Any, q_text: str) -> str:
        """Answer one already-rendered question about ``image`` (a PIL image)."""
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - optional hook
        """Free GPU memory (optional)."""
