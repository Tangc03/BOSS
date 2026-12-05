"""Compute accounting in full-generation equivalents (FGE).

Appendix D of the paper.  One FGE is the cost of one complete visual-token
generation.  A BOSS Phase-2 suffix branch starts at ``t_cut`` and only generates
the remaining ``T - t_cut`` tokens, so under full attention it costs
``(T - t_cut) / T`` FGE; we additionally charge ``0.1`` FGE per refined prefix
for re-encoding and re-scoring it.  Both conventions are deliberately
conservative *against* BOSS: prefix KV caches are not reused and suffix branches
are not batched, although both would make BOSS cheaper.

Examples
--------
>>> boss_fge(10, 3, 2, 288, total_tokens=576)   # BOSS-16 (K3M2)
13.3
>>> boss_fge(10, 2, 5, 288, total_tokens=576)   # BOSS-20
15.2
>>> adaptive_fge(0.25, 15.2, 10)                # BOSS-20, tau = -0.05
13.9
"""

from __future__ import annotations

from typing import Optional

#: Extra FGE charged per refined prefix (re-encode + re-score).
PREFIX_OVERHEAD_FGE = 0.1


def bon_fge(n: int) -> float:
    """Best-of-N costs one FGE per candidate."""
    return float(n)


def boss_fge(
    n: int,
    k: int,
    m: int,
    t_cut: int,
    total_tokens: int = 576,
    prefix_overhead: float = PREFIX_OVERHEAD_FGE,
) -> float:
    """FGE of a BOSS run with ``N=n`` Phase-1 samples and ``K=k`` x ``M=m`` suffixes."""
    suffix_fraction = 1.0 - (t_cut / float(total_tokens))
    return n + k * m * suffix_fraction + k * prefix_overhead


def boss_fge_tokens_only(n: int, k: int, m: int, t_cut: int, total_tokens: int = 576) -> float:
    """FGE counting generated tokens only (no prefix overhead)."""
    return boss_fge(n, k, m, t_cut, total_tokens, prefix_overhead=0.0)


def csvd_fge(nominal_generations: float) -> float:
    """CSVD keeps the ``(P*K + 1)`` nominal accounting used in the main paper."""
    return float(nominal_generations)


def adaptive_fge(early_exit_rate: float, refine_fge: float, phase1_fge: float) -> float:
    """Expected FGE of Adaptive BOSS.

    ``early_exit_rate`` is the fraction of prompts routed to Phase 1 only
    (rho in the paper); those prompts cost ``phase1_fge``, the rest
    ``refine_fge``.
    """
    return (1.0 - early_exit_rate) * refine_fge + early_exit_rate * phase1_fge


def relative_to_bon16(fge: float, bon16_fge: float = 16.0) -> float:
    """Percentage difference against the BoN-16 reference budget."""
    return 100.0 * (fge - bon16_fge) / bon16_fge


def _fmt_pct(pct: float) -> str:
    """Signed percentage with one decimal, rounded half-up (matches the paper)."""
    from decimal import ROUND_HALF_UP, Decimal

    d = Decimal(f"{pct:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{d:+.1f}%"


def _table(total_tokens: int = 576) -> str:
    rows = [
        ("BoN-16", "---", 16, bon_fge(16)),
        ("BoN-10", "---", 10, bon_fge(10)),
        ("BOSS-16", "(10,3,2)", 16, boss_fge(10, 3, 2, total_tokens // 2, total_tokens)),
        ("BOSS-16 (alt)", "(10,2,3)", 16, boss_fge(10, 2, 3, total_tokens // 2, total_tokens)),
        ("BOSS-20", "(10,2,5)", 20, boss_fge(10, 2, 5, total_tokens // 2, total_tokens)),
        ("CSVD", "(1,2)", 7.5, csvd_fge(7.5)),
        ("CSVD", "(2,4)", 25.0, csvd_fge(25.0)),
    ]
    lines = [f"{'Method':<16}{'(N,K,M)/(P,K)':<14}{'Nominal':>9}{'FGE':>8}{'vs BoN-16':>12}"]
    lines.append("-" * len(lines[0]))
    for name, cfg, nominal, fge in rows:
        lines.append(f"{name:<16}{cfg:<14}{nominal:>9}{fge:>8.1f}"
                     f"{_fmt_pct(relative_to_bon16(fge)):>12}")
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Print the FGE accounting table (Appendix D).")
    p.add_argument("--total_tokens", type=int, default=576,
                   help="visual tokens per image (576 for Janus-Pro, 900 for UniAR)")
    args = p.parse_args(argv)
    print(_table(args.total_tokens))


if __name__ == "__main__":
    main()
