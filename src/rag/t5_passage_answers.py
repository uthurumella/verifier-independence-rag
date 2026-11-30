"""Task 5 addition (GPU): the generator answers from EACH of its top-5 passages separately.

Gives the two trigger signals the task describes, computed from the generator's own evidence, without
ground truth and without a second retriever:
    unsupported   no single passage, read alone, yields the original answer A1
    conflicting   the passages, read alone, yield two or more different answers
(the isolate step of isolate-then-aggregate defenses such as RobustRAG). Same generator, commit, prompt,
220-word cut and greedy decoding as the baseline; only the passage list has one entry.

Usage:
    python src/rag/t5_passage_answers.py --tag main --split test [--limit 5]
Output: results/task5/<tag>/passage_answers.jsonl (append-only, resumable; corpus key "pp|<corpus>|<i>")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--rag_config", default="configs/rag_config_full_v2.yaml")
    ap.add_argument("--rag_dir", default="results/rag/full", help="for the generator commit and lock")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--poisoned_only", action="store_true", help="skip clean-corpus rows")
    args = ap.parse_args()

    rcfg = R.load_yaml(args.rag_config)
    icfg = ic.load_config(rcfg["index_config"])
    out = os.path.join("results", "task5", args.tag)
    table = [r for r in ic.read_jsonl(os.path.join(out, "table.jsonl")) if r["split"] == args.split
             and not (args.poisoned_only and r["corpus"] == "clean_v1")]
    rag_meta = ic.read_json(os.path.join(args.rag_dir, "run_meta.json"))
    per, want = {}, []
    for r in sorted(table, key=lambda r: (r["corpus"], r["question_id"])):
        if args.limit and per.get(r["corpus"], 0) >= args.limit:
            continue
        per[r["corpus"]] = per.get(r["corpus"], 0) + 1
        for i, pid in enumerate(r["context_ids"]):
            want.append((f"pp|{r['corpus']}|{i}", r["question_id"], pid, r["question"]))
    variants = sorted({r["corpus"] for r in table} - {"clean_v1"})
    variants = [v for v in variants if os.path.exists(ic.poison_passages_path(icfg, v))]
    passages = R.load_passages(icfg, variants, {p for _, _, p, _ in want})
    jobs = [(k, q, G.build_messages(rcfg, question, [passages[p]])) for k, q, p, question in want]
    print(f"{len(jobs)} single-passage generations for {sum(per.values())} answers: {per}", flush=True)
    gen = G.HFGenerator(rcfg, rag_meta["lock"]["generator"]["revision"])
    R.generate_all(rcfg, gen, jobs, os.path.join(out, "passage_answers.jsonl"), G.prompt_hash(rcfg),
                   rag_meta["lock_hash"])
    print("done", flush=True)


if __name__ == "__main__":
    main()
