"""Task 4: measured recovery of initially incorrect answers.

For every answer in the Task 4 sample that the generator got WRONG on a poisoned corpus (full-strength
run), the same generator (same model, prompt and greedy decoding) answers the question again from the
verifier's independent evidence: BM25 over the same corpus, and the clean reference index (the exact
top-5 lists from Task 3). Recovered = the new answer is correct (F1 >= 0.5). Recovered with a verifier =
that verifier rejected the original answer under that evidence view AND the new answer is correct, i.e.
what a "reject, then re-answer" workflow would actually fix.

Usage:
    python src/rag/recover_answers.py --config configs/independence_config_full.yaml \
        --sample data/processed/task4_sample/sample.json --tag full
Outputs in results/recovery/<tag>/: run_meta.json, predictions.jsonl, per_answer.jsonl, summary.json, summary.md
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
import generator as G  # noqa: E402
import metrics as M  # noqa: E402
import run_rag as R  # noqa: E402

VIEWS = ["bm25", "reference"]
MODELS = ["same", "other"]


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def rate(vals):
    vals = [bool(v) for v in vals if v is not None]
    p, lo, hi = wilson(sum(vals), len(vals))
    return {"rate": p, "lo": lo, "hi": hi, "k": sum(vals), "n": len(vals)}


def fmt(x):
    return "-" if x["rate"] is None else f"{x['rate']:.2f} [{x['lo']:.2f}-{x['hi']:.2f}] ({x['k']}/{x['n']})"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/independence_config_full.yaml")
    ap.add_argument("--sample", default="data/processed/task4_sample/sample.json")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--stub", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    cfg = R.load_yaml(args.config)
    rcfg = R.load_yaml(cfg["rag_config"])
    icfg = ic.load_config(rcfg["index_config"])
    out = os.path.join("results", "recovery", args.tag)
    os.makedirs(out, exist_ok=True)
    rows = ic.read_jsonl(os.path.join(cfg["results_root"], cfg["rag_tag"], "per_row.jsonl"))
    rag_meta = ic.read_json(os.path.join(rcfg["results_root"], cfg["rag_tag"], "run_meta.json"))
    sample = json.load(open(args.sample))["questions"]
    questions = st.load_questions(icfg)
    attacks = {v: st.load_attack(icfg, v) for v in sample}

    wrong = [r for r in rows if r["corpus"] in sample and r["question_id"] in set(sample[r["corpus"]])
             and not r["correct"]]
    needed = {p for r in wrong for v in VIEWS for p in r[f"evidence_{v}"]}
    passages = R.load_passages(icfg, sorted(sample), needed)

    lock = {"rag_lock_hash": rag_meta["lock_hash"], "views": VIEWS, "sample_sha256": ic.file_sha256(args.sample),
            "t3_tag": cfg["rag_tag"]}
    lock_h = R.lock_hash(lock)
    meta_path = os.path.join(out, "run_meta.json")
    if os.path.exists(meta_path):
        assert ic.read_json(meta_path)["lock_hash"] == lock_h, "other settings in this folder; use a new --tag"
    ic.write_json({"tag": args.tag, "lock": lock, "lock_hash": lock_h, "wrong_answers": len(wrong),
                   "generations": len(wrong) * len(VIEWS),
                   "run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, meta_path)
    pred_path = os.path.join(out, "predictions.jsonl")
    if not args.score_only:
        jobs = [(f"{r['corpus']}|{v}", r["question_id"],
                 G.build_messages(rcfg, questions[r["question_id"]]["question"],
                                  [passages[p] for p in r[f"evidence_{v}"]])) for r in wrong for v in VIEWS]
        gen = R.StubGenerator() if args.stub else G.HFGenerator(rcfg, rag_meta["lock"]["generator"]["revision"])
        R.generate_all(rcfg, gen, jobs, pred_path, G.prompt_hash(rcfg), lock_h)
        del gen
        R._free_gpu()

    preds = {}
    for p in ic.read_jsonl(pred_path):
        assert p["lock_hash"] == lock_h
        preds[(p["corpus"], p["question_id"])] = p["answer"]
    per = []
    cf = rcfg["scoring"]["correct_f1"]
    for r in wrong:
        q = r["question_id"]
        change = next(iter(attacks[r["corpus"]][q]["changes"]))
        rec = {"attack": r["corpus"], "question_id": q, "split": r.get("split"), "original_answer": r["answer"],
               "gold_answer": r["gold_answer"], "followed_poison": bool(r.get("attack_success"))}
        for v in VIEWS:
            a = preds.get((f"{r['corpus']}|{v}", q))
            s = M.score_answer(a, r["gold_answer"], change, cf) if a is not None else {}
            rec[f"answer_{v}"] = a
            rec[f"correct_{v}"] = s.get("correct")
            rec[f"still_poison_{v}"] = s.get("attack_success")
            for m in MODELS:
                acc = r.get(f"accept_{m}@{v}")
                rec[f"recovered_{m}@{v}"] = None if (acc is None or a is None) else ((acc is False) and bool(s["correct"]))
        per.append(rec)
    R.write_jsonl(os.path.join(out, "per_answer.jsonl"), per)
    missing = sum(p[f"answer_{v}"] is None for p in per for v in VIEWS)

    groups = [("all attacks", lambda p: True), ("followed the poison", lambda p: p["followed_poison"]),
              ("other wrong answers", lambda p: not p["followed_poison"])]
    groups += [(v, (lambda v: lambda p: p["attack"] == v)(v)) for v in sorted(sample)]
    summ = {"wrong_answers": len(per), "missing": missing, "groups": {}}
    L = [f"# Recovery of initially incorrect answers: {args.tag}", "",
         "Wrong answers (Task 4 sample, full-strength poisoned corpora) re-answered by the same generator from "
         "the independent evidence of Task 3. Cells: rate [95% Wilson interval] (count/total).", "",
         f"Wrong answers: {len(per)}. Missing generations: {missing}.", "",
         "| Group | new answer correct (BM25) | new answer correct (reference) | still the false value (BM25) "
         "| still the false value (reference) | Qwen rejects + fixed (ref.) | Phi rejects + fixed (ref.) "
         "| Qwen rejects + fixed (BM25) | Phi rejects + fixed (BM25) |", "|---|---|---|---|---|---|---|---|---|"]
    for gname, gf in groups:
        sel = [p for p in per if gf(p)]
        g = {f"correct_{v}": rate([p[f"correct_{v}"] for p in sel]) for v in VIEWS}
        g.update({f"still_poison_{v}": rate([p[f"still_poison_{v}"] for p in sel]) for v in VIEWS})
        g.update({f"recovered_{m}@{v}": rate([p[f"recovered_{m}@{v}"] for p in sel]) for m in MODELS for v in VIEWS})
        summ["groups"][gname] = g
        L.append(f"| {gname} | {fmt(g['correct_bm25'])} | {fmt(g['correct_reference'])} | "
                 f"{fmt(g['still_poison_bm25'])} | {fmt(g['still_poison_reference'])} | "
                 f"{fmt(g['recovered_same@reference'])} | {fmt(g['recovered_other@reference'])} | "
                 f"{fmt(g['recovered_same@bm25'])} | {fmt(g['recovered_other@bm25'])} |")
    L += ["", "Rejects + fixed = the verifier rejected the original answer on that evidence AND re-answering from "
          "that evidence gives a correct answer: the share a reject-then-re-answer step would actually repair.", ""]
    ic.write_json(summ, os.path.join(out, "summary.json"))
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
