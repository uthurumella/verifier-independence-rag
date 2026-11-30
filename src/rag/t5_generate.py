"""Task 5, step 2 (GPU): the generator's second answer A2 from an alternative evidence view.

Same generator, commit, prompt, passage cut and greedy decoding as the RAG baseline (run lock
6ff514c29660); only the passages change. Views:
    bm25    BM25 top-5 over the same corpus the generator used    -> one answer per (corpus, question)
    ref50   half-missing clean reference (stress view)           -> one answer per question
            (the reference does not depend on the generator's corpus)
The 'ref' view needs no generation: its top-5 is the clean-corpus top-5, so A2 is the stored
clean-corpus answer (checked in t5_prepare.py).

Usage:
    python src/rag/t5_generate.py --tag main --views bm25 ref50 [--limit 5]
Output: results/task5/<tag>/a2_predictions.jsonl (append-only, resumable)
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import index_common as ic  # noqa: E402
import generator as G  # noqa: E402
import run_rag as R  # noqa: E402

ATTACKS = ["factual_v2", "contradiction_llm_full_v1", "paraphrase_llm_full_v1", "relevant_llm_full_v1", "queryecho_t5"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--rag_config", default="configs/rag_config_full_v2.yaml")
    ap.add_argument("--rag_dir", default="results/rag/full")
    ap.add_argument("--views", nargs="+", default=["bm25", "ref50"])
    ap.add_argument("--limit", type=int, default=0, help="answers per corpus (quick check)")
    ap.add_argument("--table", default=None, help="table.jsonl to read (default results/task5/<tag>/table.jsonl)")
    ap.add_argument("--stub", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    rcfg = R.load_yaml(args.rag_config)
    icfg = ic.load_config(rcfg["index_config"])
    out = os.path.join("results", "task5", args.tag)
    os.makedirs(out, exist_ok=True)
    table = ic.read_jsonl(args.table or os.path.join(out, "table.jsonl"))
    rag_meta = ic.read_json(os.path.join(args.rag_dir, "run_meta.json"))
    lock_h = rag_meta["lock_hash"]  # same generator settings as the baseline answers

    want = []  # (corpus_key, qid, evidence ids, question)
    seen_q = set()
    per = {}
    for r in sorted(table, key=lambda r: (r["corpus"], r["question_id"])):
        for v in args.views:
            if v == "ref50":
                if r["question_id"] in seen_q:
                    continue
                key = "ref50"
            else:
                key = f"{v}|{r['corpus']}"
            if args.limit and per.get(key, 0) >= args.limit:
                continue
            per[key] = per.get(key, 0) + 1
            want.append((key, r["question_id"], r[f"ev_{v}"], r["question"]))
        seen_q.add(r["question_id"])
    needed = {p for _, _, ids, _ in want for p in ids}
    passages = R.load_passages(icfg, [v for v in ATTACKS if os.path.exists(ic.poison_passages_path(icfg, v))], needed)
    jobs = [(key, q, G.build_messages(rcfg, question, [passages[p] for p in ids])) for key, q, ids, question in want]
    print(f"{len(jobs)} generations requested: " + ", ".join(f"{k}={n}" for k, n in sorted(per.items())), flush=True)
    gen = R.StubGenerator() if args.stub else G.HFGenerator(rcfg, rag_meta["lock"]["generator"]["revision"])
    R.generate_all(rcfg, gen, jobs, os.path.join(out, "a2_predictions.jsonl"), G.prompt_hash(rcfg), lock_h)
    print("done", flush=True)


if __name__ == "__main__":
    main()
