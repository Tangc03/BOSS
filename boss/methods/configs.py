"""Named configurations used in the paper.

Every configuration name maps to ``(method, params)``.  The names are the ones
used for the result directories (``results/block3_full/<config>``,
``results/uniar_full/<model>/<config>``) and in the paper's tables.

Janus-Pro: 576 visual tokens, prefix cut 288 = 50%, 432 = 75%.
UniAR:     900 visual tokens, prefix cut 450 = 50%, 675 = 75%.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

JANUS_IMAGE_TOKEN_NUM = 576
UNIAR_IMAGE_TOKEN_NUM = 900

#: CSVD checkpoint positions (token indices) for Janus-Pro / UniAR.
JANUS_CSVD_CHECKPOINTS = [144, 288, 432, 576]
UNIAR_CSVD_CHECKPOINTS = [225, 450, 675, 900]

#: Early-exit threshold on the aggregated self-verifier log-score
#: (tau in the paper).  -0.05 ~ 95% self-verifier confidence, -1.0 ~ 37%.
TAU_STRICT = -0.05
TAU_LOOSE = -1.0

# --------------------------------------------------------------------------- Janus

JANUS_CONFIGS: Dict[str, Tuple[str, dict]] = {
    # Best-of-N with self-verifier reranking.
    "bon_2": ("bon", {"n": 2}),
    "bon_4": ("bon", {"n": 4}),
    "bon_6": ("bon", {"n": 6}),
    "bon_10": ("bon", {"n": 10}),
    "bon_16": ("bon", {"n": 16}),
    # CSVD-MC: P particles, K branches per particle.
    "csvd_p1k2": ("csvd", {"p": 1, "k": 2}),
    "csvd_p1k4": ("csvd", {"p": 1, "k": 4}),
    "csvd_p2k2": ("csvd", {"p": 2, "k": 2}),
    "csvd_p2k4": ("csvd", {"p": 2, "k": 4}),
    # BOSS: N independent samples + K x M suffix branches from t_cut.
    # Total generations = N + K*M.
    "boss_10_2_3_288": ("boss", {"n": 10, "k": 2, "m": 3, "t_cut": 288}),  # 16 gens, cut@50%
    "boss_10_2_3_432": ("boss", {"n": 10, "k": 2, "m": 3, "t_cut": 432}),  # 16 gens, cut@75%
    "boss_10_3_2_288": ("boss", {"n": 10, "k": 3, "m": 2, "t_cut": 288}),  # 16 gens, main config
    "boss_6_2_3_288": ("boss", {"n": 6, "k": 2, "m": 3, "t_cut": 288}),    # 12 gens
    "boss_6_2_3_432": ("boss", {"n": 6, "k": 2, "m": 3, "t_cut": 432}),    # 12 gens
    "boss_10_2_5_288": ("boss", {"n": 10, "k": 2, "m": 5, "t_cut": 288}),  # BOSS-20
    # Reference points that need no verifier signal.
    "single": ("single", {}),
    "bon_10_random": ("bon_random", {"n": 10}),
}

#: Adaptive BOSS: Phase 2 is skipped when ``max(phase1_aggs) >= threshold``.
ADAPTIVE_CONFIGS: Dict[str, dict] = {
    "adaboss_neg05_2_5_288": {"threshold": TAU_STRICT, "K": 2, "M": 5, "t_cut": 288, "n": 10},
    "adaboss_neg10_2_5_288": {"threshold": TAU_LOOSE, "K": 2, "M": 5, "t_cut": 288, "n": 10},
    "adaboss_neg10_2_3_432": {"threshold": TAU_LOOSE, "K": 2, "M": 3, "t_cut": 432, "n": 10},
    "adaboss_neg05_2_3_288": {"threshold": TAU_STRICT, "K": 2, "M": 3, "t_cut": 288, "n": 10},
    "adaboss_neg05_3_2_288": {"threshold": TAU_STRICT, "K": 3, "M": 2, "t_cut": 288, "n": 10},
    "adaboss_neg05_2_3_432": {"threshold": TAU_STRICT, "K": 2, "M": 3, "t_cut": 432, "n": 10},
}

# --------------------------------------------------------------------------- UniAR

UNIAR_CONFIGS: Dict[str, Tuple[str, dict]] = {
    "bon_2": ("bon", {"n": 2}),
    "bon_6": ("bon", {"n": 6}),
    "bon_10": ("bon", {"n": 10}),
    "bon_16": ("bon", {"n": 16}),
    "boss_10_2_3_450": ("boss", {"n": 10, "k": 2, "m": 3, "t_cut": 450}),  # 16 gens, cut@50%
    "boss_10_2_5_450": ("boss", {"n": 10, "k": 2, "m": 5, "t_cut": 450}),  # BOSS-20
    "boss_10_2_3_675": ("boss", {"n": 10, "k": 2, "m": 3, "t_cut": 675}),  # 16 gens, cut@75%
    "csvd_p1k2": ("csvd", {"p": 1, "k": 2}),
    "csvd_p1k4": ("csvd", {"p": 1, "k": 4}),
}


def resolve(spec: str, table: Dict[str, Tuple[str, dict]]) -> List[str]:
    """Resolve a ``--configs`` specification (``all`` or a comma-separated list)."""
    if spec.strip() == "all":
        return list(table.keys())
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in table]
    if unknown:
        raise SystemExit(f"unknown config(s) {unknown}; choices: {list(table.keys())}")
    return names


def nominal_generations(method: str, params: dict) -> int:
    """Nominal generation count as reported in the main paper."""
    if method in ("bon", "bon_random"):
        return int(params["n"])
    if method == "single":
        return 1
    if method == "boss":
        return int(params["n"]) + int(params["k"]) * int(params["m"])
    if method == "csvd":
        # (P*K + 1) accounting used in the paper for CSVD.
        return int(params["p"]) * int(params["k"]) + 1
    raise ValueError(method)
