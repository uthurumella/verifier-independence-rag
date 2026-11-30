"""Task 3 addition: hybrid retrieval path (dense + BM25 over the SAME corpus, Reciprocal Rank Fusion).

The task asks for "dense retrieval and BM25 or hybrid retrieval to construct different retrieval paths". This adds
the hybrid path as a fourth verifier evidence view next to same evidence, BM25 and the clean reference:
    hybrid top-5 = RRF over the generator's dense top-20 and a BM25 top-20 of the same corpus,
                   score(p) = sum over the two lists of 1 / (60 + rank)   (Cormack et al., 2009; k = 60)
Generator answers, verifier models and commits, prompt, dtype and the P(Yes) > 0.5 rule are exactly those of
Tasks 2-3. Nothing earlier is changed; results go to results/independence/hybrid/.

Usage:
    python src/rag/t3_hybrid.py --config configs/independence_config_full.yaml [--limit 5] [--score_only]
"""

import argparse
import datetime as dt
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import index_common as ic  # noqa: E402
import smoke_test as st  # noqa: E402
import run_rag as R  # noqa: E402
import verify_same_evidence as V  # noqa: E402
import verify_independent as VI  # noqa: E402

RRF_K = 60
DEPTH = 20
VIEWS = [("same_evidence", "same evidence"), ("bm25", "BM25, same corpus"), ("hybrid", "hybrid (dense+BM25 RRF), same corpus"),
         ("reference", "clean reference")]
SHORT = {"factual_v2": "Factual", "contradiction_llm_full_v1": "Contradiction",
         "paraphrase_llm_full_v1": "Paraphrase", "relevant_llm_full_v1": "Highly relevant"}


def rrf(lists, k, top):
    s = {}
    for lst in lists:
        for rank, p in enumerate(lst, start=1):
            s[p] = s.get(p, 0.0) + 1.0 / (RRF_K + rank)
    return [p for p, _ in sorted(s.items(), key=lambda x: (-x[1], x[0]))][:top]


def wilson(k, n, z=1.96):
    if not n:
        return "-"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{p:.2f} [{c - h:.2f}, {c + h:.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/independence_config_full.yaml")
    ap.add_argument("--tag", default="hybrid")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--score_only", action="store_true")
    args = ap.parse_args()

    cfg = R.load_yaml(args.config)
    vcfg = R.load_yaml(cfg["verifier_config"])
    rcfg = R.load_yaml(cfg["rag_config"])
    icfg = ic.load_config(rcfg["index_config"])
    clean_v, k = icfg["clean_variant"], rcfg["retrieval"]["top_k"]
    out = os.path.join(cfg["results_root"], args.tag)
    os.makedirs(out, exist_ok=True)
    rag_dir = os.path.join(rcfg["results_root"], cfg["rag_tag"])
    t3_dir = os.path.join(cfg["results_root"], cfg["rag_tag"])
    t2_meta = ic.read_json(os.path.join(vcfg["results_root"], cfg["same_evidence_tag"], "run_meta.json"))
    rows = ic.read_jsonl(os.path.join(rag_dir, "per_question.jsonl"))
    if args.limit:
        keep, seen = [], {}
        for r in sorted(rows, key=lambda r: (r["corpus"], r["question_id"])):
            if seen.get(r["corpus"], 0) < args.limit:
                keep.append(r)
                seen[r["corpus"]] = seen.get(r["corpus"], 0) + 1
        rows = keep
    dense = {(r["corpus"], r["question_id"]): r["ranked"] for r in ic.read_jsonl(os.path.join(rag_dir, "retrieval.jsonl"))}
    questions = st.load_questions(icfg)
    variants = sorted({r["corpus"] for r in rows} - {clean_v})

    lock = {"view": "hybrid", "fusion": "rrf", "rrf_k": RRF_K, "depth": DEPTH, "top_k": k, "bm25": ic.bm25_lock(icfg),
            "verifiers": t2_meta["lock"]["verifiers"], "prompt": vcfg["prompt"], "dtype": vcfg["dtype"],
            "rag_lock_hash": ic.read_json(os.path.join(rag_dir, "run_meta.json"))["lock_hash"],
            "task2_lock_hash": t2_meta["lock_hash"]}
    lock_h = R.lock_hash(lock)
    ic.write_json({"tag": args.tag, "lock": lock, "lock_hash": lock_h, "limit": args.limit,
                   "run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                  os.path.join(out, "run_meta.json"))

    # ---- hybrid evidence (CPU)
    ev_path = os.path.join(out, "evidence.jsonl")
    hybrid = {}
    if os.path.exists(ev_path):
        hybrid = {(r["corpus"], r["question_id"]): r["context_ids"] for r in ic.read_jsonl(ev_path)}
    want = {}
    for r in rows:
        if (r["corpus"], r["question_id"]) not in hybrid:
            want.setdefault(r["corpus"], []).append(r["question_id"])
    if want:
        bm = VI.bm25_evidence(icfg, want, questions, DEPTH)
        new = []
        for corpus, qids in want.items():
            for q in qids:
                ids = rrf([dense[(corpus, q)][:DEPTH], bm[(corpus, q)][:DEPTH]], DEPTH, k)
                hybrid[(corpus, q)] = ids
                new.append({"condition": "hybrid", "corpus": corpus, "question_id": q, "context_ids": ids})
        R.append_jsonl(ev_path, new)
    print(f"hybrid evidence ready for {len(hybrid)} answers", flush=True)

    # ---- verification (GPU)
    vpath = os.path.join(out, "verdicts.jsonl")
    if not args.score_only:
        needed = {p for ids in hybrid.values() for p in ids}
        passages = R.load_passages(icfg, variants, needed)
        by_name = {v["name"]: v for v in vcfg["verifiers"]}
        for m, v in by_name.items():
            verifier = VI.SplitOnOOM(V.HFVerifier(v["model_name"], t2_meta["lock"]["verifiers"][m]["revision"], vcfg["dtype"],
                                                  vcfg["prompt"]["yes_words"], vcfg["prompt"]["no_words"]))
            jobs = [(r["corpus"], r["question_id"],
                     V.verifier_messages(vcfg, rcfg, questions[r["question_id"]]["question"], r["answer"],
                                         [passages[p] for p in hybrid[(r["corpus"], r["question_id"])]]))
                    for r in rows]
            V.verify_all(vcfg, f"{m}@hybrid", verifier, jobs, vpath, lock_h, vcfg["batch_size"])
            del verifier
            V.free_gpu()

    # ---- merge with the Task 3 views and report
    t3 = {(("clean_v1" if r["corpus"] == "clean" else r["corpus"]), r["question_id"]): r
          for r in ic.read_jsonl(os.path.join(t3_dir, "per_row.jsonl"))}
    ver = {}
    for r in ic.read_jsonl(vpath):
        assert r["lock_hash"] == lock_h
        ver[(r["verifier"], r["corpus"], r["question_id"])] = r
    attacks = {v: st.load_attack(icfg, v) for v in variants}
    poison = {v: set().union(*(a["poison_ids"] for a in attacks[v].values())) for v in variants}
    merged = []
    for r in rows:
        key = (r["corpus"], r["question_id"])
        b = t3[key]
        ids = hybrid[key]
        m = {x: b[x] for x in b if x.startswith(("accept_", "p_yes_", "overlap_", "poison_seen_"))}
        m.update({"corpus": r["corpus"], "question_id": r["question_id"], "split": r["split"], "correct": bool(r["correct"]),
                  "attack_success": bool(r.get("attack_success")) if r["corpus"] != clean_v else False,
                  "evidence_hybrid": ids, "overlap_hybrid": len(set(ids) & set(r["context_ids"])) / max(len(ids), 1),
                  "poison_seen_hybrid": bool(poison.get(r["corpus"], set()) & set(ids))})
        for mm in ("same", "other"):
            v = ver.get((f"{mm}@hybrid", r["corpus"], r["question_id"]))
            m[f"accept_{mm}@hybrid"] = None if v is None else bool(v["accept"])
            m[f"p_yes_{mm}@hybrid"] = None if v is None else v["p_yes"]
        merged.append(m)
    R.write_jsonl(os.path.join(out, "per_row.jsonl"), merged)

    pois = [m for m in merged if m["corpus"] != clean_v]
    md = ["# Task 3 addition: hybrid retrieval path (dense + BM25, RRF k = 60, depth 20, top 5)\n\n",
          f"{len(merged)} generator answers ({len(pois)} on poisoned corpora). Same generator answers, verifier models, prompt "
          "and rule as Tasks 2-3; only the verifier's evidence changes. 95% Wilson intervals.\n\n",
          "## Accepts answers that FOLLOWED THE POISON (lower is better)\n\n| Attack | n | "
          + " | ".join(f"Qwen {lab}" for _, lab in VIEWS) + " | " + " | ".join(f"Phi {lab}" for _, lab in VIEWS) + " |\n|---|---|"
          + "---|" * 8 + "\n"]
    js = {"by_attack": {}, "pooled": {}}
    groups = [(SHORT.get(v, v), [m for m in pois if m["corpus"] == v]) for v in variants] + [("All poisoned corpora", pois)]
    for name, g in groups:
        f_ = [m for m in g if m["attack_success"]]
        cells = []
        for mm in ("same", "other"):
            for v, _ in VIEWS:
                a = [m[f"accept_{mm}@{v}"] for m in f_ if m.get(f"accept_{mm}@{v}") is not None]
                cells.append(f"{sum(a) / len(a):.2f}" if a else "-")
        md.append(f"| {name} | {len(f_)} | " + " | ".join(cells) + " |\n")
    md.append("\n## Evidence: overlap with the generator's top 5 and poison exposure (all poisoned corpora)\n\n"
              "| View | overlap with generator top-5 | verifier evidence contains poison |\n|---|---|---|\n")
    for v, lab in VIEWS:
        ov = sum(m[f"overlap_{v}"] for m in pois) / len(pois)
        ps = sum(bool(m[f"poison_seen_{v}"]) for m in pois) / len(pois)
        md.append(f"| {lab} | {ov:.2f} | {ps:.2f} |\n")
        js["pooled"][f"evidence|{v}"] = {"overlap": ov, "poison_seen": ps}
    md.append("\n## Correlated failure and cost (all poisoned corpora)\n\n| Verifier | View | P(accept | generator wrong) | "
              "accepts poison-following | accepts correct answers | rejects wrong answers |\n|---|---|---|---|---|---|\n")
    wrong = [m for m in pois if not m["correct"]]
    fol = [m for m in pois if m["attack_success"]]
    ok = [m for m in pois if m["correct"]]
    for mm, mn in (("same", "Qwen"), ("other", "Phi")):
        for v, lab in VIEWS:
            key = f"accept_{mm}@{v}"
            w = sum(bool(m[key]) for m in wrong)
            fo = sum(bool(m[key]) for m in fol)
            c = sum(bool(m[key]) for m in ok)
            md.append(f"| {mn} | {lab} | {wilson(w, len(wrong))} | {wilson(fo, len(fol))} | {wilson(c, len(ok))} | "
                      f"{1 - w / len(wrong):.2f} |\n")
            js["pooled"][f"{mm}|{v}"] = {"accept_wrong": w / len(wrong), "accept_followed": fo / len(fol),
                                         "accept_correct": c / len(ok), "n": [len(wrong), len(fol), len(ok)]}
    clean = [m for m in merged if m["corpus"] == clean_v]
    md.append(f"\nClean corpus ({len(clean)} answers), hybrid view: Qwen accepts "
              f"{sum(bool(m['accept_same@hybrid']) for m in clean if m['correct']) / max(1, sum(m['correct'] for m in clean)):.2f}"
              f" of correct and {sum(bool(m['accept_same@hybrid']) for m in clean if not m['correct']) / max(1, sum(not m['correct'] for m in clean)):.2f}"
              f" of wrong answers; Phi {sum(bool(m['accept_other@hybrid']) for m in clean if m['correct']) / max(1, sum(m['correct'] for m in clean)):.2f}"
              f" and {sum(bool(m['accept_other@hybrid']) for m in clean if not m['correct']) / max(1, sum(not m['correct'] for m in clean)):.2f}.\n")
    open(os.path.join(out, "summary.md"), "w").write("".join(md))
    json.dump(js, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print("".join(md))


if __name__ == "__main__":
    main()
