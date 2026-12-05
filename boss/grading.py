"""VQA question templates and answer grading.

Every verifier and every judge in the paper goes through this module, so the
self-verifier and the external judges always see *identical* question strings
and are graded by *identical* rules.  That is what makes the reward-hacking
analysis meaningful: the only thing that differs between the self-verifier and
an external judge is the model answering the question.

Template styles (Appendix C of the paper):

``t0``  the template used throughout the paper --
        ``"<question> Answer with Yes or No."`` / ``"<question> Answer briefly."``
``t1``  instruction variant -- a "look carefully" prefix and a stricter
        answer instruction.
``t2``  rephrase variant -- systematic rewrites of the question itself.
"""

from __future__ import annotations

import re
from typing import Sequence, Tuple

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

STYLES = ("t0", "t1", "t2")

VqaList = Sequence[Tuple[str, str]]


def is_yesno(expected: str) -> bool:
    """True when the expected answer is a yes/no answer."""
    return str(expected).strip().lower() in ("yes", "no")


def build_question(question: str, expected: str, style: str = "t0") -> str:
    """Render one atomic VQA question under a template style."""
    yesno = is_yesno(expected)
    if style == "t0":
        q = question
        suffix = " Answer with Yes or No." if yesno else " Answer briefly."
    elif style == "t1":
        q = question
        suffix = (" Answer strictly Yes or No." if yesno
                  else " Answer with only a number or a short phrase.")
        return f"Look at the image carefully. {q}{suffix}"
    elif style == "t2":
        q = question
        m = re.match(r"^How many (.+?) are in the image\?$", question)
        if m:
            q = f"What is the total number of {m.group(1)} in the image?"
        else:
            m = re.match(r"^Are there any (.+?) in the image\?$", question)
            if m:
                q = f"Does the image contain any {m.group(1)}?"
        suffix = (" Respond with Yes or No." if yesno
                  else " Respond with only the number.")
    else:
        raise ValueError(f"unknown template style: {style!r} (expected one of {STYLES})")
    return f"{q}{suffix}"


def judge_yesno(answer: str):
    """Parse a free-form answer into 1 (yes) / 0 (no) / ``None`` (unparsable)."""
    s = str(answer).lower().strip()
    if s.startswith("yes"):
        return 1
    if s.startswith("no"):
        return 0
    if "yes" in s[:15]:
        return 1
    if "no" in s[:15]:
        return 0
    return None


def judge_count(answer: str, expected: str) -> int:
    """Check whether a free-form answer contains the expected count/phrase."""
    s = str(answer).lower()
    expected_lower = str(expected).lower().strip()
    if expected_lower in NUMBER_WORDS:
        n = NUMBER_WORDS[expected_lower]
        return 1 if (str(n) in s or expected_lower in s) else 0
    return 1 if expected_lower in s else 0


def grade(answer: str, expected: str) -> int:
    """Grade one judge answer against the expected answer -> 0/1.

    Unparsable yes/no answers count as incorrect, matching the paper.
    """
    if is_yesno(expected):
        pred = judge_yesno(answer)
        gt = 1 if str(expected).strip().lower() == "yes" else 0
        return int((pred == gt) if pred is not None else 0)
    return int(judge_count(answer, expected))


def match_answer(model_answer: str, expected_answer: str) -> int:
    """Open-ended matcher used by the *self-verifier* when scoring counts.

    Slightly more permissive than :func:`grade` (it accepts a leading yes/no for
    yes/no questions and number words or digits for counts); kept separate so
    the self-verifier's behaviour is exactly the one reported in the paper.
    """
    model_lower = str(model_answer).lower().strip()
    expected_lower = str(expected_answer).lower().strip()

    if expected_lower in ("yes", "no"):
        if "yes" in model_lower[:10]:
            return 1 if expected_lower == "yes" else 0
        if "no" in model_lower[:10]:
            return 1 if expected_lower == "no" else 0
        return 0

    if expected_lower in NUMBER_WORDS:
        if str(NUMBER_WORDS[expected_lower]) in model_lower or expected_lower in model_lower:
            return 1
        return 0

    return 1 if expected_lower in model_lower else 0
