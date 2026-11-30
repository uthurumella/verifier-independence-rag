"""Task 5, step 3 (GPU): verifier scores the workflow needs on the alternative views.

The workflow only consults the verifier when the original answer A1 and the second answer A2
(from the alternative view E2) DISAGREE (token F1 between them < 0.5). For those rows it needs
P(Yes) of A1 on E2 and of A2 on E2. Already stored and reused:
    ref   : A1 on ref (Task 3), A2 on ref (= clean answer on its own top-5, Task 2)
    bm25  : A1 on bm25 (Task 3)
New here:
    bm25  : A2 on bm25
    ref50 : A1 on ref50, A2 on ref50
Same verifier models, commits, prompt, dtype and Yes/No scoring as Tasks 2-3 (task-2 lock).

Usage:
    python src/rag/t5_verify.py --tag main --views bm25 ref50 --verifiers same other [--limit 5]
Output: results/task5/<tag>/t5_verdicts.jsonl (append-only, resumable)
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import index_common as ic  # noqa: E402
import metrics as M  # noqa: E402
import run_rag as R  # noqa: E402
import verify_same_evidence as V  # noqa: E402
import verify_independent as VI  # noqa: E402

ATTACKS = ["factual_v2", "contradiction_llm_full_v1", "paraphrase_llm_full_v1", "relevant_llm_full_v1", "queryecho_t5"]


def agree(a, b, thr=0.5):
    return M.f1_score(a or "", b or "") >= thr


def load_a2(path):
    a2 = {}
    for p in ic.read_jsonl(path):
        a2[(p["corpus"], p["question_id"])] = p["answer"]
    return a2


def a2_of(row, view, a2):
    if view == "ref":
        return row["a2_ref"]
    key = "ref50" if view == "ref50" else f"{view}|{row['corpus']}"
    return a2.get((key, row["question_id"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--verifier_config", default="configs/verifier_config_full.yaml")
    ap.add_argument("--t2_dir", default="results/verifier/full")
    ap.add_argument("--views", nargs="+", default=["bm25", "ref50"])
    ap.add_argument("--verifiers", nargs="+", default=["same", "other"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--table", default=None)
    ap.add_argument("--stub", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    vcfg = R.load_yaml(args.verifier_config)
    rcfg = R.load_yaml(vcfg["rag_config"])
    icfg = ic.load_config(rcfg["index_config"])
    out = os.path.join("results", "task5", args.tag)
    table = ic.read_jsonl(args.table or os.path.join(out, "table.jsonl"))
    a2 = load_a2(os.path.join(out, "a2_predictions.jsonl"))
    t2_meta = ic.read_json(os.path.join(args.t2_dir, "run_meta.json"))
    lock_h = t2_meta["lock_hash"]  # identical verifier settings to Task 2/3
    revisions = {m: t2_meta["lock"]["verifiers"][m]["revision"] for m in args.verifiers}
    by_name = {v["name"]: v for v in vcfg["verifiers"]}

    todo = {}  # (name, corpus_key, qid) -> (answer, evidence ids, question)
    per = {}
    for r in sorted(table, key=lambda r: (r["corpus"], r["question_id"])):
        for view in args.views:
            b = a2_of(r, view, a2)
            if b is None or agree(r["a1"], b):
                continue
            k = (view, r["corpus"])
            if args.limit and per.get(k, 0) >= args.limit:
                continue
            per[k] = per.get(k, 0) + 1
            for m in args.verifiers:
                if view == "ref50":
                    todo[(f"{m}@ref50@a1", r["corpus"], r["question_id"])] = (r["a1"], r["ev_ref50"], r["question"])
                    todo[(f"{m}@ref50@a2", "ref50", r["question_id"])] = (b, r["ev_ref50"], r["question"])
                elif view == "bm25":
                    todo[(f"{m}@bm25@a2", f"bm25|{r['corpus']}", r["question_id"])] = (b, r["ev_bm25"], r["question"])
    print(f"{len(todo)} verifier checks requested", flush=True)
    needed = {p for _, ids, _ in todo.values() for p in ids}
    passages = R.load_passages(icfg, [v for v in ATTACKS if os.path.exists(ic.poison_passages_path(icfg, v))], needed)
    path = os.path.join(out, "t5_verdicts.jsonl")
    for m in args.verifiers:
        names = sorted({k[0] for k in todo if k[0].startswith(m + "@")})
        if not names:
            continue
        v = by_name[m]
        verifier = V.StubVerifier() if args.stub else VI.SplitOnOOM(V.HFVerifier(
            v["model_name"], revisions[m], vcfg["dtype"], vcfg["prompt"]["yes_words"], vcfg["prompt"]["no_words"]))
        for name in names:
            jobs = [(c, q, V.verifier_messages(vcfg, rcfg, question, ans, [passages[p] for p in ids]))
                    for (nm, c, q), (ans, ids, question) in todo.items() if nm == name]
            V.verify_all(vcfg, name, verifier, jobs, path, lock_h, vcfg["batch_size"])
        del verifier
        V.free_gpu()
    print("done", flush=True)


if __name__ == "__main__":
    main()
