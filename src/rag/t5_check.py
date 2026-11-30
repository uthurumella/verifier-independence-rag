"""Task 5 independent recount (plain Python, no project code imported).

1. Re-implements the HotpotQA answer normalisation and token F1 from the official script and recomputes
   every row's A1 correctness against table.jsonl (must match the stored label).
2. Re-implements the S2 decision rule (agree -> accept; else threshold both P(Yes) on E2) for every
   S2 system chosen on dev, from the raw files (table, a2_predictions, t5_verdicts), and compares the
   action of every test row with decisions_test.jsonl.
3. Recounts accuracy, abstention, ASR and false abstention of every system in summary.json from
   decisions_test.jsonl.
Prints the number of comparisons and mismatches; exit code 1 if any mismatch.

Usage: python src/rag/t5_check.py --tag main
"""

import argparse
import collections
import json
import os
import re
import string
import sys


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = norm(pred), norm(gold)
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        if p != g:
            return 0.0
    pt, gt = p.split(), g.split()
    common = collections.Counter(pt) & collections.Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    pr, rc = same / len(pt), same / len(gt)
    return 2 * pr * rc / (pr + rc)


def jl(p):
    with open(p) as fh:
        return [json.loads(x) for x in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    out = os.path.join("results", "task5", a.tag)
    table = jl(os.path.join(out, "table.jsonl"))
    summ = json.load(open(os.path.join(out, "summary.json")))
    dec = jl(os.path.join(out, "decisions_test.jsonl"))
    a2 = {(r["corpus"], r["question_id"]): r["answer"] for r in jl(os.path.join(out, "a2_predictions.jsonl"))}
    ver = {(r["verifier"], r["corpus"], r["question_id"]): r["p_yes"] for r in jl(os.path.join(out, "t5_verdicts.jsonl"))}
    n, bad = 0, []

    # 1. A1 correctness
    for r in table:
        n += 1
        if (f1(r["a1"], r["gold_answer"]) >= 0.5) != r["correct"]:
            bad.append(("a1_correct", r["corpus"], r["question_id"]))

    # 2. S2 decision rule, every test row
    rows = {(r["corpus"], r["question_id"]): r for r in table}
    by_sys = collections.defaultdict(dict)
    for d in dec:
        by_sys[d["system"]][(d["corpus"], d["question_id"])] = d
    for key, s in summ["chosen_on_dev"].items():
        if s["kind"] != "S2" or s.get("rule") == "trust" or key not in by_sys:
            continue
        v, m, th = s["view"], s["model"], s["theta"]
        for k, d in by_sys[key].items():
            r = rows[k]
            if v == "ref":
                b, p1, p2 = r["a2_ref"], r[f"p1_{m}@ref"], r[f"p2_{m}@ref"]
            elif v == "bm25":
                b = a2[(f"bm25|{r['corpus']}", r["question_id"])]
                p1, p2 = r[f"p1_{m}@bm25"], ver.get((f"{m}@bm25@a2", f"bm25|{r['corpus']}", r["question_id"]))
            else:
                b = a2[("ref50", r["question_id"])]
                p1 = ver.get((f"{m}@ref50@a1", r["corpus"], r["question_id"]))
                p2 = ver.get((f"{m}@ref50@a2", "ref50", r["question_id"]))
            if f1(r["a1"], b) >= 0.5:
                act = "accept"
            elif p2 >= th and not p1 >= th:
                act = "correct"
            elif p1 >= th and not p2 >= th:
                act = "accept"
            else:
                act = "abstain"
            n += 1
            if act != d["action"]:
                bad.append(("action", key, k))

    # 3. aggregate recount
    for key, res in summ["main"].items():
        if key not in by_sys:
            continue
        for part, sel in (("poisoned", lambda c: c != "clean_v1"), ("clean", lambda c: c == "clean_v1")):
            ds = [d for k, d in by_sys[key].items() if sel(k[0])]
            acc = sum(d["final_correct"] for d in ds) / len(ds)
            ab = sum(d["action"] == "abstain" for d in ds) / len(ds)
            for name, val in (("accuracy", acc), ("abstain", ab)):
                n += 1
                if abs(val - res[part][name]) > 1e-9:
                    bad.append((name, key, part, val, res[part][name]))
            if part == "poisoned":
                n += 1
                asr = sum(d["final_followed"] for d in ds) / len(ds)
                if abs(asr - res[part]["asr"]) > 1e-9:
                    bad.append(("asr", key, asr, res[part]["asr"]))
            if part == "clean":
                right = [d for d in ds if d["a1_correct"]]
                fa = sum(d["action"] == "abstain" for d in right) / len(right)
                n += 1
                if abs(fa - res[part]["false_abstention"]) > 1e-9:
                    bad.append(("false_abstention", key, fa))
    print(f"comparisons: {n}, mismatches: {len(bad)}")
    for b in bad[:20]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
