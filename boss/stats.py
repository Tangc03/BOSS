"""Statistics used by the paper's analyses.

Standard library only, so every analysis script runs on CPU without a GPU
environment.  All tests are two-sided.

* :func:`paired_t` -- paired comparison of two methods on the same prompts
  (mean difference, t, normal-approximation p, wins/losses, paired Cohen's d).
* :func:`mcnemar` -- per-question discordant-pair test (z, p).
* :func:`pearson` / :func:`spearman` / :func:`cohens_kappa` -- inter-judge
  agreement.
* :func:`binom_pvalue_two_sided` -- exact McNemar p-value for pass/fail data.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple


def mean(xs: Sequence[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def paired_t(base: Dict[int, float], new: Dict[int, float], idxs: Iterable[int]):
    """Paired stats of ``new - base`` over ``idxs``.

    Returns ``(mean_diff, t, p, wins, losses, cohens_d)``.
    """
    idxs = list(idxs)
    diffs = [new[i] - base[i] for i in idxs]
    n = len(diffs)
    if n < 2:
        return (float("nan"),) * 3 + (0, 0, float("nan"))
    m = mean(diffs)
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1))
    t = m / (sd / math.sqrt(n)) if sd > 0 else 0.0
    # Normal approximation of the two-sided p-value (n >= 48 in every reported subset).
    p = math.erfc(abs(t) / math.sqrt(2.0))
    d = m / sd if sd > 0 else 0.0
    w = sum(1 for i in idxs if new[i] > base[i])
    l = sum(1 for i in idxs if new[i] < base[i])
    return m, t, p, w, l, d


def paired_stats(diffs: Sequence[float]) -> Tuple[float, float]:
    """``(mean, t)`` of a list of paired differences."""
    n = len(diffs)
    if n < 2:
        return float("nan"), float("nan")
    m = sum(diffs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1))
    t = m / (sd / math.sqrt(n)) if sd > 0 else 0.0
    return m, t


def mcnemar(b: int, c: int) -> Tuple[float, float]:
    """McNemar test from discordant counts.

    ``b``: baseline correct & new wrong; ``c``: baseline wrong & new correct.
    Returns ``(z, p)``.
    """
    if b + c == 0:
        return 0.0, 1.0
    z = (b - c) / math.sqrt(b + c)
    return z, math.erfc(abs(z) / math.sqrt(2.0))


def binom_pvalue_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p-value for ``k`` successes in ``n`` trials."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(n + 1)]
    obs = pmf[k]
    return float(min(1.0, sum(pi for pi in pmf if pi <= obs + 1e-15)))


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n == 0:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    vy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return cov / (vx * vy) if vx > 0 and vy > 0 else float("nan")


def ranks(xs: Sequence[float]) -> List[float]:
    """Average ranks with tie handling."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    return pearson(ranks(xs), ranks(ys))


def cohens_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Binary Cohen's kappa."""
    n = len(labels_a)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    pa = sum(labels_a) / n
    pb = sum(labels_b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def stars(p: float) -> str:
    """Significance marker used in the generated tables."""
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")
