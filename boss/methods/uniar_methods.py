"""Search strategies for the UniAR backend (shared-pool architecture).

Unlike the Janus driver -- where every configuration re-generates its own
samples -- the UniAR driver generates **one** pool of ``pool_size`` full
rollouts per prompt and self-verifies all of them once.  Every configuration is
then derived from that same pool, which is numerically exact reuse:

===========================  ==========================================
``bon_n``                    ``argmax`` over ``pool[:n]``
``boss_n_k_m_tcut``          Phase 1 = ``pool[:n]``; Phase 2 = suffix
                             resume from the ``k`` best prefixes
``csvd_p{k}``                round 1 = ``pool[:k]``; later rounds resume
                             from the surviving prefixes
===========================  ==========================================

Only BOSS Phase 2 and CSVD rounds 2+ spend extra generation.  The returned
dicts use the same schema as :mod:`boss.methods.janus_methods` except that
``"image"`` is replaced by ``"raw_best"`` (BSQ codes of the selected image):
decoding to RGB is deferred until the very end, because the latent
self-verifier never needs pixels.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from boss.methods.configs import UNIAR_CSVD_CHECKPOINTS, UNIAR_IMAGE_TOKEN_NUM

#: Same early-exit rule as the Janus CSVD: stop once the best particle's
#: aggregated self-verifier score reaches log(0.95).
CSVD_EARLY_EXIT_AGG = float(np.log(0.95))


def build_pool(scorer, prompt: str, vqa_list, pool_size: int = 16) -> dict:
    """Generate ``pool_size`` rollouts and latent-self-verify each of them.

    Returns ``{"raw", "aggs", "scores", "details"}`` where ``raw`` is a tensor
    ``(P, T, L, S, D)`` of BSQ codes in ``{0, 1}``.
    """
    raw = scorer.generate(prompt, pool_size)
    aggs: List[float] = []
    scores_l: List[list] = []
    details_l: List[list] = []
    for i in range(pool_size):
        s, d, agg = scorer.self_verify(raw[i], vqa_list)
        aggs.append(agg)
        scores_l.append(s)
        details_l.append(d)
    return {"raw": raw, "aggs": aggs, "scores": scores_l, "details": details_l}


def run_bon(pool: dict, n: int) -> dict:
    """Best-of-``n`` over the first ``n`` pool samples."""
    aggs = pool["aggs"][:n]
    best = int(np.argmax(aggs))
    return {
        "raw_best": pool["raw"][best],
        "scores": pool["scores"][best],
        "details": pool["details"][best],
        "agg_score": aggs[best],
        "n_generations": n,
        "chosen": best,
        "all_aggs": [float(a) for a in aggs],
    }


def run_boss(scorer, prompt: str, vqa_list, pool: dict, n: int, k: int, m: int, t_cut: int) -> dict:
    """BOSS on UniAR: Phase 1 = ``pool[:n]``, Phase 2 = suffix resume.

    Phase 2 teacher-forces the first ``t_cut`` BSQ codes of each of the ``k``
    best Phase-1 rollouts and samples ``m`` fresh suffixes per prefix, so the
    ``k`` branches explore independent basins rather than siblings of one tree.
    """
    raw = pool["raw"]
    aggs = pool["aggs"][:n]
    scores_l = pool["scores"][:n]
    details_l = pool["details"][:n]
    best = int(np.argmax(aggs))
    best_raw, best_agg = raw[best], aggs[best]
    best_scores, best_details = scores_l[best], details_l[best]

    top_k = np.argsort(aggs)[-k:][::-1]
    n_total = n
    for ti in top_k:
        prefix = raw[ti][:t_cut]  # (t_cut, L, S, D)
        raw_p2 = scorer.generate_suffix(prompt, prefix, m)  # (m, T, L, S, D)
        n_total += m
        for j in range(m):
            s, d, agg = scorer.self_verify(raw_p2[j], vqa_list)
            if agg > best_agg:
                best_agg, best_raw, best_scores, best_details = agg, raw_p2[j], s, d

    return {
        "raw_best": best_raw,
        "scores": best_scores,
        "details": best_details,
        "agg_score": best_agg,
        "n_generations": n_total,
        "phase1_best_agg": float(aggs[best]),
        "phase1_aggs": [float(a) for a in aggs],
    }


def run_csvd(
    scorer,
    prompt: str,
    vqa_list,
    pool: dict,
    p: int,
    k: int,
    checkpoints: Optional[Sequence[int]] = None,
) -> dict:
    """CSVD-MC on UniAR: round 1 reuses ``pool[:k]``, later rounds resume.

    ``n_generations`` counts only the rollouts that were actually drawn from
    the pool (round 1) plus every suffix rollout of the later rounds.
    """
    checkpoints = list(checkpoints or UNIAR_CSVD_CHECKPOINTS)
    if checkpoints[-1] != UNIAR_IMAGE_TOKEN_NUM:
        raise ValueError(
            f"last CSVD checkpoint must be {UNIAR_IMAGE_TOKEN_NUM} (full image), "
            f"got {checkpoints[-1]}"
        )

    best_raw, best_agg, best_scores, best_details = None, -1e9, None, None
    n_total = 0

    candidates = []
    for j in range(k):
        agg, s, d, raw_j = (
            pool["aggs"][j], pool["scores"][j], pool["details"][j], pool["raw"][j],
        )
        candidates.append({
            "prefix": raw_j[: checkpoints[0]],
            "raw": raw_j, "agg": agg, "scores": s, "details": d,
        })
        if agg > best_agg:
            best_agg, best_raw, best_scores, best_details = agg, raw_j, s, d
    n_total += k
    candidates.sort(key=lambda x: -x["agg"])
    particles = candidates[:p]

    if particles[0]["agg"] < CSVD_EARLY_EXIT_AGG:
        for t_b in checkpoints[1:]:
            candidates = []
            for particle in particles:
                raw = scorer.generate_suffix(prompt, particle["prefix"], k)
                n_total += k
                for j in range(k):
                    s, d, agg = scorer.self_verify(raw[j], vqa_list)
                    candidates.append({
                        "prefix": raw[j][:t_b], "raw": raw[j], "agg": agg,
                        "scores": s, "details": d,
                    })
                    if agg > best_agg:
                        best_agg, best_raw, best_scores, best_details = agg, raw[j], s, d
            candidates.sort(key=lambda x: -x["agg"])
            particles = candidates[:p]
            if particles[0]["agg"] >= CSVD_EARLY_EXIT_AGG:
                break

    return {
        "raw_best": best_raw,
        "scores": best_scores,
        "details": best_details,
        "agg_score": best_agg,
        "n_generations": n_total,
    }


def dispatch(scorer, method: str, params: dict, prompt: str, vqa_list, pool: dict) -> dict:
    """Run one named method with its parameters against a prepared pool."""
    if method == "bon":
        return run_bon(pool, params["n"])
    if method == "boss":
        return run_boss(scorer, prompt, vqa_list, pool,
                        params["n"], params["k"], params["m"], params["t_cut"])
    if method == "csvd":
        return run_csvd(scorer, prompt, vqa_list, pool, params["p"], params["k"],
                        params.get("checkpoints"))
    raise ValueError(f"unknown method: {method}")
