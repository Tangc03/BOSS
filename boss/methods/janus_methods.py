"""Search strategies for the Janus-Pro backend.

All strategies share one interface: they take a backend that can
``generate(prompt, batch, init_tokens=None)`` and ``score(image, vqa_list)``,
and return a dict with the selected image plus its scores::

    {
      "image": PIL.Image,
      "scores": [...],          # per-question satisfaction probability
      "details": [...],         # per-question self-verifier details
      "agg_score": float,       # ranking signal (mean log-probability)
      "n_generations": int,     # nominal generations spent on this prompt
      ...                       # method-specific bookkeeping
    }

The self-verifier only ever *selects*; it never steers token-by-token
generation.  That is the structural reason BOSS avoids the reward hacking that
CSVD exhibits.
"""

from __future__ import annotations

import zlib
from typing import List, Optional, Sequence, Tuple

import numpy as np

from boss.methods.configs import JANUS_CSVD_CHECKPOINTS, JANUS_IMAGE_TOKEN_NUM

#: CSVD stops early once the best particle's aggregated score reaches this value
#: (log(0.95): every constraint satisfied with >= 95% self-verifier confidence).
CSVD_EARLY_EXIT_AGG = float(np.log(0.95))


def _stable_prompt_hash(prompt: str) -> int:
    """Deterministic prompt hash (``hash()`` is salted per process)."""
    return zlib.crc32(prompt.encode("utf-8")) % 1000


def run_single(backend, prompt: str, vqa_list):
    """One sample, no selection."""
    images, _ = backend.generate(prompt, batch=1)
    scores, details, agg = backend.score(images[0], vqa_list)
    return {
        "image": images[0],
        "scores": scores,
        "details": details,
        "agg_score": agg,
        "n_generations": 1,
    }


def run_bon_random(backend, prompt: str, vqa_list, n: int, seed: int = 42):
    """Best-of-N with a *random* pick -- the floor of any selection signal."""
    images, _ = backend.generate(prompt, batch=n)
    rng = np.random.RandomState(seed + _stable_prompt_hash(prompt))
    chosen = int(rng.randint(n))
    scores, details, agg = backend.score(images[chosen], vqa_list)
    return {
        "image": images[chosen],
        "scores": scores,
        "details": details,
        "agg_score": agg,
        "n_generations": n,
        "chosen": chosen,
    }


def run_bon(backend, prompt: str, vqa_list, n: int):
    """Best-of-N with self-verifier reranking."""
    images, _ = backend.generate(prompt, batch=n)
    aggs, all_scores, all_details = [], [], []
    for img in images:
        s, d, agg = backend.score(img, vqa_list)
        aggs.append(agg)
        all_scores.append(s)
        all_details.append(d)
    chosen = int(np.argmax(aggs))
    return {
        "image": images[chosen],
        "scores": all_scores[chosen],
        "details": all_details[chosen],
        "agg_score": aggs[chosen],
        "n_generations": n,
        "chosen": chosen,
        "all_aggs": [float(a) for a in aggs],
    }


def run_boss(backend, prompt: str, vqa_list, n: int, k: int, m: int, t_cut: int):
    """BOSS: Best-of-N with Suffix Search (Algorithm 1 of the paper).

    Phase 1: ``n`` fully independent generations, each scored by the
    self-verifier -- no prefix is shared, so diversity is preserved.

    Phase 2: the top-``k`` prefixes (first ``t_cut`` tokens of the ``k``
    best Phase-1 samples) each spawn ``m`` new suffixes.  Because the prefixes
    come from *different* Phase-1 samples they are not siblings of one tree, so
    suffix search explores ``k`` independent basins instead of one collapsed
    root.

    Total generations = ``n + k * m``.
    """
    images_p1, tokens_p1 = backend.generate(prompt, batch=n)
    aggs_p1, scores_p1, details_p1 = [], [], []
    for img in images_p1:
        s, d, agg = backend.score(img, vqa_list)
        aggs_p1.append(agg)
        scores_p1.append(s)
        details_p1.append(d)

    best_idx = int(np.argmax(aggs_p1))
    best_image = images_p1[best_idx]
    best_agg = aggs_p1[best_idx]
    best_scores = scores_p1[best_idx]
    best_details = details_p1[best_idx]

    top_k_indices = np.argsort(aggs_p1)[-k:][::-1]  # descending
    n_total = n

    for ti in top_k_indices:
        prefix = tokens_p1[ti:ti + 1, :t_cut]  # [1, t_cut]
        images_p2, _ = backend.generate(
            prompt, batch=m, init_tokens=prefix.expand(m, -1).contiguous(),
        )
        n_total += m
        for img in images_p2:
            s, d, agg = backend.score(img, vqa_list)
            if agg > best_agg:
                best_agg = agg
                best_image = img
                best_scores = s
                best_details = d

    return {
        "image": best_image,
        "scores": best_scores,
        "details": best_details,
        "agg_score": best_agg,
        "n_generations": n_total,
        "phase1_best_agg": float(aggs_p1[best_idx]),
        "phase1_aggs": [float(a) for a in aggs_p1],
    }


def run_adaptive_boss(
    backend, prompt: str, vqa_list, n: int, k: int, m: int, t_cut: int, threshold: float,
):
    """Adaptive BOSS: skip Phase 2 when Phase 1 is already confident.

    The routing signal ``max_i s_i`` (the best Phase-1 self-verifier score) is
    available after Phase 1, so routing costs nothing.  Prompts with
    ``max_i s_i >= threshold`` early-exit with the Phase-1 best (``n``
    generations); the rest run the full BOSS pipeline (``n + k*m``).
    """
    images_p1, tokens_p1 = backend.generate(prompt, batch=n)
    aggs_p1, scores_p1, details_p1 = [], [], []
    for img in images_p1:
        s, d, agg = backend.score(img, vqa_list)
        aggs_p1.append(agg)
        scores_p1.append(s)
        details_p1.append(d)

    best_idx = int(np.argmax(aggs_p1))
    best_image = images_p1[best_idx]
    best_agg = aggs_p1[best_idx]
    best_scores = scores_p1[best_idx]
    best_details = details_p1[best_idx]

    max_p1 = float(max(aggs_p1))
    early_exit = max_p1 >= threshold

    n_total = n
    phase2_run = False

    if not early_exit:
        top_k_indices = np.argsort(aggs_p1)[-k:][::-1]
        for ti in top_k_indices:
            prefix = tokens_p1[ti:ti + 1, :t_cut]
            images_p2, _ = backend.generate(
                prompt, batch=m, init_tokens=prefix.expand(m, -1).contiguous(),
            )
            n_total += m
            for img in images_p2:
                s, d, agg = backend.score(img, vqa_list)
                if agg > best_agg:
                    best_agg = agg
                    best_image = img
                    best_scores = s
                    best_details = d
        phase2_run = True

    return {
        "image": best_image,
        "scores": best_scores,
        "details": best_details,
        "agg_score": best_agg,
        "n_generations": n_total,
        "phase1_best_agg": float(aggs_p1[best_idx]),
        "phase1_aggs": [float(a) for a in aggs_p1],
        "phase1_max": max_p1,
        "phase2_run": phase2_run,
        "early_exit": early_exit,
    }


def run_csvd(
    backend,
    prompt: str,
    vqa_list,
    p: int,
    k: int,
    checkpoints: Optional[Sequence[int]] = None,
    image_token_num: int = JANUS_IMAGE_TOKEN_NUM,
):
    """CSVD-MC: causal self-verifying decoding (the tree-search baseline).

    At every checkpoint the surviving particles are expanded into ``k`` full
    rollouts, each rollout is scored by the self-verifier, and the best ``p``
    prefixes are kept.  Every checkpoint decision is verifier-driven, which is
    exactly the exposure that produces reward hacking and diversity collapse.

    Returns the best image seen across all rounds, so ``n_generations`` counts
    every rollout that was actually drawn.
    """
    checkpoints = list(checkpoints or JANUS_CSVD_CHECKPOINTS)
    if checkpoints[-1] != image_token_num:
        raise ValueError(
            f"last CSVD checkpoint must be {image_token_num} (full image), "
            f"got {checkpoints[-1]}"
        )

    particles = [{"prefix": None}]
    best_image = None
    best_agg = -1e9
    best_scores = None
    best_details = None
    n_total = 0

    for t_b in checkpoints:
        candidates = []
        for particle in particles:
            init_tokens = particle["prefix"]
            images, tokens = backend.generate(
                prompt, batch=k,
                init_tokens=(init_tokens.expand(k, -1).contiguous()
                             if init_tokens is not None else None),
            )
            n_total += k
            for j in range(k):
                _, details, agg = backend.score(images[j], vqa_list)
                candidates.append({
                    "prefix": tokens[j:j + 1, :t_b].clone(),
                    "image": images[j],
                    "agg": agg,
                    "details": details,
                })
                if agg > best_agg:
                    best_agg = agg
                    best_image = images[j]
                    best_details = details
                    best_scores = [d["sat_prob"] for d in details]

        candidates.sort(key=lambda x: -x["agg"])
        particles = candidates[:p]
        if particles[0]["agg"] >= CSVD_EARLY_EXIT_AGG:
            break

    return {
        "image": best_image,
        "scores": best_scores,
        "details": best_details,
        "agg_score": best_agg,
        "n_generations": n_total,
    }


def dispatch(backend, method: str, params: dict, prompt: str, vqa_list, seed: int = 42):
    """Run one named method with its parameters."""
    if method == "single":
        return run_single(backend, prompt, vqa_list)
    if method == "bon_random":
        return run_bon_random(backend, prompt, vqa_list, params["n"], seed=seed)
    if method == "bon":
        return run_bon(backend, prompt, vqa_list, params["n"])
    if method == "boss":
        return run_boss(backend, prompt, vqa_list,
                        params["n"], params["k"], params["m"], params["t_cut"])
    if method == "adaptive_boss":
        return run_adaptive_boss(backend, prompt, vqa_list,
                                 params["n"], params["K"], params["M"],
                                 params["t_cut"], params["threshold"])
    if method == "csvd":
        return run_csvd(backend, prompt, vqa_list, params["p"], params["k"],
                        params.get("checkpoints"))
    raise ValueError(f"unknown method: {method}")
