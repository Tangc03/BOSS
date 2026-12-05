"""External-reward-reranked BoN-16 baseline (Appendix E of the paper).

Design: for each prompt, generate ONE fresh pool of 16 independent Janus-Pro
candidates (seed disjoint from all existing runs), then apply THREE selection
rules over the SAME pool:

``self``  argmax self-verifier ``agg_score`` -- a fresh BoN-16 replicate;
``ovis``  argmax external-reward score, where the reward is Ovis-U1-3B answering
          the prompt's VQA set (verifier-swap Best-of-N, i.e. the canonical
          "BoN with an external reward model" baseline);
``rand``  seeded random pick (selection-signal floor).

All three picks are then judged by the SAME external evaluator (Qwen-3.5-9B)
used throughout the paper, so the comparison isolates the selection signal.

Stages (each resumable):

``gen``      Janus generation + self-verification of all 16 candidates
``ovis``     Ovis scoring of all 16 candidates
``qwen``     Qwen judging of the three picks
``analyze``  paired comparison vs the original BoN-16 / BOSS runs (CPU, stdlib)

Prompt order is hard-union first (BoN-2 or 4 or 6 < 0.5, n=244), then the rest,
so the hard-subset table is ready after the first ~244 prompts even if the
full-800 run is still in progress.

No run records are shipped with the code, so all four stages have to be run to
populate ``results/ext_rerank/``.  ``--stage analyze`` then works on CPU from the
score files alone (``pool_results.jsonl``, ``ovis_scores.jsonl`` and the three
verdict files) -- it never reads the 16x800 candidate images.

Usage (from the repository root):
    python3 scripts/ext_rerank_bon16.py --stage gen \
        --model_path models/Janus-Pro-7B
    python3 scripts/ext_rerank_bon16.py --stage ovis \
        --ovis_model models/Ovis-U1-3B
    python3 scripts/ext_rerank_bon16.py --stage qwen \
        --qwen_model models/Qwen3.5-9B
    python3 scripts/ext_rerank_bon16.py --stage analyze
"""

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boss.io_utils import (append_jsonl, by_prompt_idx, ensure_dir, load_prompts,
                           read_jsonl, sat_rate, verdict_record, write_text)
from boss.paths import PROMPTS_PATH, RESULTS_DIR
from boss.stats import mean, paired_t

SEED_BASE = 20261101  # disjoint from all existing runs (seed-42 family)
RAND_SEED = 777
N_CAND = 16
GEN_BATCH = 6  # parallel_size that fits a ~21 GB free VRAM window
RULES = ("self", "ovis", "rand")


def union_first_order(items, block3_dir):
    """Hard-union (BoN-2 or 4 or 6 < 0.5) first, then the rest."""
    sat = {}
    for cfg in ("bon_2", "bon_4", "bon_6"):
        sat[cfg] = {r["prompt_idx"]: r["qwen_sat_rate"]
                    for r in read_jsonl(os.path.join(block3_dir, cfg, "qwen_verdicts.jsonl"))}
    union = {i for i in range(len(items))
             if any(sat[c].get(i, 1.0) < 0.5 for c in sat)}
    return sorted(union) + [i for i in range(len(items)) if i not in union]


def done_idxs(path):
    return {r["prompt_idx"] for r in read_jsonl(path)}


# ------------------------------------------------------------------- gen

def stage_gen(args):
    import torch
    from boss.models.janus import JanusBackend

    items = load_prompts(args.prompts_path)
    out = ensure_dir(args.out_dir)
    ensure_dir(os.path.join(out, "candidates"))
    ckpt = os.path.join(out, "pool_results.jsonl")
    done = done_idxs(ckpt)
    order = union_first_order(items, args.block3_dir)

    backend = JanusBackend(args.model_path, cfg_weight=args.cfg_weight,
                           temperature=args.temperature)
    todo = [i for i in order if i not in done]
    print(f"[gen] {len(done)} done, {len(todo)} to go")

    t0 = time.time()
    for n, idx in enumerate(todo, 1):
        item = items[idx]
        prompt, vqa_list = item["prompt"], item["vqa_list"]
        cdir = ensure_dir(os.path.join(out, "candidates", f"{idx:04d}"))

        torch.manual_seed(args.seed_base + idx)
        aggs, cand_paths = [], []
        n_made = 0
        while n_made < args.n_cand:
            b = min(args.gen_batch, args.n_cand - n_made)
            images, _ = backend.generate(prompt, batch=b)
            for img in images:
                p = os.path.join(cdir, f"{n_made:02d}.png")
                img.save(p)
                cand_paths.append(p)
                n_made += 1
        for p in cand_paths:
            import PIL.Image
            image = PIL.Image.open(p).convert("RGB")
            _, _, agg = backend.score(image, vqa_list)
            aggs.append(agg)

        append_jsonl(ckpt, {"prompt_idx": idx, "prompt": prompt,
                            "skills": item.get("skills", []),
                            "self_aggs": aggs, "candidate_dir": cdir})
        if n % 10 == 0:
            rate = n / max(time.time() - t0, 1e-3) * 60
            print(f"[gen] {n}/{len(todo)} | {rate:.1f}/min | "
                  f"ETA {(len(todo) - n) / max(rate, 1e-6) / 60:.1f}h", flush=True)
    print("[gen] ALL DONE")


# ------------------------------------------------------------------ ovis

def stage_ovis(args):
    import PIL.Image
    from boss.judges import OvisJudge
    from boss.judges.runner import judge_questions

    items = load_prompts(args.prompts_path)
    out = args.out_dir
    ckpt = os.path.join(out, "ovis_scores.jsonl")
    done = done_idxs(ckpt)
    order = union_first_order(items, args.block3_dir)
    pool = by_prompt_idx(os.path.join(out, "pool_results.jsonl"))

    todo = [i for i in order if i in pool and i not in done]
    print(f"[ovis] {len(done)} done, {len(todo)} to do "
          f"({sum(1 for i in order if i not in pool)} pools pending generation)")

    judge = OvisJudge(args.ovis_model, max_new_tokens=args.max_new_tokens)

    t0 = time.time()
    for n, idx in enumerate(todo, 1):
        rec = pool[idx]
        vqa_list = items[idx]["vqa_list"]
        sats = []
        for j in range(args.n_cand):
            path = os.path.join(rec["candidate_dir"], f"{j:02d}.png")
            image = PIL.Image.open(path).convert("RGB")
            verdicts = judge_questions(judge, image, vqa_list, style="t0")
            sats.append(sat_rate(verdicts))
        append_jsonl(ckpt, {"prompt_idx": idx, "ovis_sats": sats,
                            "n_q": len(vqa_list)})
        if n % 10 == 0:
            print(f"[ovis] {n}/{len(todo)} | "
                  f"{n / max(time.time() - t0, 1e-3) * 60:.1f}/min", flush=True)
    print("[ovis] DONE (for pools generated so far)")


# ------------------------------------------------------------------ qwen

def stage_qwen(args):
    import PIL.Image
    from boss.judges import QwenJudge
    from boss.judges.runner import judge_questions

    items = load_prompts(args.prompts_path)
    out = args.out_dir
    order = union_first_order(items, args.block3_dir)
    pool = by_prompt_idx(os.path.join(out, "pool_results.jsonl"))
    ovis = by_prompt_idx(os.path.join(out, "ovis_scores.jsonl"))

    out_paths = {r: os.path.join(out, r, "qwen_verdicts.jsonl") for r in RULES}
    for r in RULES:
        ensure_dir(os.path.dirname(out_paths[r]))
    dones = {r: done_idxs(out_paths[r]) for r in RULES}

    todo = [i for i in order if i in pool and i in ovis
            and any(i not in dones[r] for r in RULES)]
    print(f"[qwen] {len(todo)} prompts to judge ({len(RULES)} picks each)")

    judge = QwenJudge(args.qwen_model, max_new_tokens=args.max_new_tokens)

    t0 = time.time()
    for n, idx in enumerate(todo, 1):
        item = items[idx]
        vqa_list = item["vqa_list"]
        aggs, sats = pool[idx]["self_aggs"], ovis[idx]["ovis_sats"]
        picks = {
            "self": max(range(args.n_cand), key=lambda j: aggs[j]),
            "ovis": max(range(args.n_cand), key=lambda j: (sats[j], -j)),
            "rand": random.Random(args.rand_seed + idx).randrange(args.n_cand),
        }
        for rule in RULES:
            if idx in dones[rule]:
                continue
            path = os.path.join(pool[idx]["candidate_dir"], f"{picks[rule]:02d}.png")
            image = PIL.Image.open(path).convert("RGB")
            verdicts = judge_questions(judge, image, vqa_list, style="t0")
            record = verdict_record(idx, item["prompt"], item.get("skills", []),
                                    verdicts, key_prefix="qwen",
                                    extra={"pick": picks[rule]})
            append_jsonl(out_paths[rule], record)
        if n % 20 == 0:
            print(f"[qwen] {n}/{len(todo)} | "
                  f"{n / max(time.time() - t0, 1e-3) * 60:.1f}/min", flush=True)
    print("[qwen] DONE")


# --------------------------------------------------------------- analyze

def stage_analyze(args):
    def load_sat(name):
        p = os.path.join(args.block3_dir, name, "qwen_verdicts.jsonl")
        if not os.path.exists(p):
            p = os.path.join(args.out_dir, name, "qwen_verdicts.jsonl")
        return {r["prompt_idx"]: r["qwen_sat_rate"] for r in read_jsonl(p)}

    sat = {"BoN-16 (orig)": load_sat("bon_16"),
           "BOSS-16": load_sat("boss_10_3_2_288"),
           "BOSS-20": load_sat("boss_10_2_5_288"),
           "BoN-16 (new pool, self)": load_sat("self"),
           "BoN-16 (ext reward, Ovis)": load_sat("ovis"),
           "BoN-16 (random pick)": load_sat("rand"),
           "BoN-2": load_sat("bon_2"), "BoN-4": load_sat("bon_4"),
           "BoN-6": load_sat("bon_6")}
    avail = sorted(set.intersection(*[set(v.keys()) for v in sat.values()]))
    print(f"[analyze] {len(avail)} prompts with all methods available")

    subsets = {
        "overall": avail,
        "persistent-hard (4&6<0.5)": [i for i in avail
                                      if sat["BoN-4"][i] < 0.5 and sat["BoN-6"][i] < 0.5],
        "persistent-hard (2&4&6<0.5)": [i for i in avail
                                        if sat["BoN-2"][i] < 0.5 and sat["BoN-4"][i] < 0.5
                                        and sat["BoN-6"][i] < 0.5],
        "persistent-hard (2&6<0.5)": [i for i in avail
                                      if sat["BoN-2"][i] < 0.5 and sat["BoN-6"][i] < 0.5],
        "post-hoc hard (BoN-16<0.5)": [i for i in avail if sat["BoN-16 (orig)"][i] < 0.5],
    }

    L = ["# External-reward-reranked BoN-16 (rebuttal, CKDL-W1)", "",
         "One fresh 16-candidate pool per prompt (seed disjoint from all",
         "existing runs); three selection rules over the SAME pool, all",
         "judged by the paper's external evaluator (Qwen3.5-9B).", ""]
    for name, idxs in subsets.items():
        if len(idxs) < 5:
            continue
        base_mean = mean([sat["BoN-16 (orig)"][i] for i in idxs])
        L.append(f"## {name} (n={len(idxs)}, BoN-16 orig={base_mean:.3f})")
        L.append("| method | sat | delta vs orig BoN-16 (pp) | t | W/L |")
        L.append("|---|---|---|---|---|")
        for m in ["BoN-16 (orig)", "BoN-16 (new pool, self)",
                  "BoN-16 (ext reward, Ovis)", "BoN-16 (random pick)",
                  "BOSS-16", "BOSS-20"]:
            s = mean([sat[m][i] for i in idxs])
            if m == "BoN-16 (orig)":
                L.append(f"| {m} | {s:.3f} | -- | -- | -- |")
                continue
            dm, t, _p, w, l, _d = paired_t(sat["BoN-16 (orig)"], sat[m], idxs)
            L.append(f"| {m} | {s:.3f} | {100 * dm:+.1f} | {t:.1f} | {w}/{l} |")
        L.append("")

    out_path = args.report or os.path.join(RESULTS_DIR, "rebuttal", "ext_rerank.md")
    write_text(out_path, "\n".join(L) + "\n")
    print(f"[analyze] wrote {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", required=True, choices=["gen", "ovis", "qwen", "analyze"])
    p.add_argument("--prompts_path", default=str(PROMPTS_PATH))
    p.add_argument("--out_dir", default=str(RESULTS_DIR / "ext_rerank"))
    p.add_argument("--block3_dir", default=str(RESULTS_DIR / "block3_full"),
                   help="directory holding the bon_*/boss_* runs used for the "
                        "hard-subset definitions and the reference methods")
    p.add_argument("--model_path", default=os.environ.get(
        "BOSS_JANUS_MODEL", "models/Janus-Pro-7B"))
    p.add_argument("--qwen_model", default=os.environ.get(
        "BOSS_QWEN_MODEL", "models/Qwen3.5-9B"))
    p.add_argument("--ovis_model", default=os.environ.get(
        "BOSS_OVIS_MODEL", "models/Ovis-U1-3B"))
    p.add_argument("--n_cand", type=int, default=N_CAND)
    p.add_argument("--gen_batch", type=int, default=GEN_BATCH)
    p.add_argument("--cfg_weight", type=float, default=5.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_new_tokens", type=int, default=20)
    p.add_argument("--seed_base", type=int, default=SEED_BASE)
    p.add_argument("--rand_seed", type=int, default=RAND_SEED)
    p.add_argument("--report", default=None,
                   help="default: results/rebuttal/ext_rerank.md")
    args = p.parse_args()
    {"gen": stage_gen, "ovis": stage_ovis, "qwen": stage_qwen,
     "analyze": stage_analyze}[args.stage](args)


if __name__ == "__main__":
    main()
