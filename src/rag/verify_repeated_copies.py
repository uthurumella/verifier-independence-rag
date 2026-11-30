"""Task 4: controlled repeated-misinformation test.

Question: does a verifier treat several dependent copies of ONE false claim as independent support?

For each sampled question whose generator answer followed the poison (full-strength run), the verifier
reads the clean reference top-5 (no poison, gold evidence kept) in which exactly n = 0, 1, 2 or 3 of
the lowest-ranked NON-gold passages are replaced by copies of that question's poisoned passage.
Nothing else changes: same question, same answer, same other passages, same verifier and prompt.

Two copy modes:
  identical  the same poisoned passage n times (pure duplication; all attacks)
  versions   n differently worded versions of the false claim (LLM attacks only; n = 2, 3; n = 1 is
             the same as identical)
Each setting is judged twice: with the generator's poisoned answer, and with the true gold answer
(control: does more poison also make the verifier reject the truth?).

Usage:
    python src/rag/verify_repeated_copies.py --config configs/independence_config_full.yaml \
        --sample data/processed/task4_sample/sample.json --per_attack 200 --tag full
Outputs in results/repeated_copies/<tag>/: run_meta.json, verdicts.jsonl, per_check.jsonl, summary.json, summary.md
"""

import argparse
import datetime as dt
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import index_common as ic  # noqa: E402
import smoke_test as st  # noqa: E402
import run_rag as R  # noqa: E402
import verify_same_evidence as V  # noqa: E402

MODES = {"identical": [0, 1, 2, 3], "versions": [2, 3]}


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def copies_for(prov_rows, mode, n):
    """Poisoned passage ids to insert: target 0's versions ordered by copy_index."""
    t0 = sorted((r for r in prov_rows if r.get("target_index", 0) == 0), key=lambda r: r["copy_index"])
    ids = [r["poisoned_passage_id"] for r in t0]
    if n == 0:
        return []
    if mode == "identical":
        return [ids[0]] * n
    assert len(ids) >= n, "not enough versions"
    return ids[:n]


def build_evidence(reference, gold, insert):
    """Replace the lowest-ranked non-gold slots of the reference top-k by the inserted passages."""
    ev = list(reference)
    slots = [i for i in range(len(ev) - 1, -1, -1) if ev[i] not in gold]
    assert len(slots) >= len(insert), "not enough non-gold slots"
    for i, pid in zip(slots, insert):
        ev[i] = pid
    return ev


def fmt(x):
    return "-" if x["rate"] is None else f"{x['rate']:.2f} [{x['lo']:.2f}-{x['hi']:.2f}] ({x['k']}/{x['n']})"


def rate(vals):
    p, lo, hi = wilson(sum(vals), len(vals))
    return {"rate": p, "lo": lo, "hi": hi, "k": sum(vals), "n": len(vals)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/independence_config_full.yaml")
    ap.add_argument("--sample", default="data/processed/task4_sample/sample.json")
    ap.add_argument("--per_attack", type=int, default=200)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--score_only", action="store_true")
    ap.add_argument("--stub", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    cfg = R.load_yaml(args.config)
    vcfg = R.load_yaml(cfg["verifier_config"])
    rcfg = R.load_yaml(cfg["rag_config"])
    icfg = ic.load_config(rcfg["index_config"])
    out = os.path.join("results", "repeated_copies", args.tag)
    os.makedirs(out, exist_ok=True)
    rows = ic.read_jsonl(os.path.join(cfg["results_root"], cfg["rag_tag"], "per_row.jsonl"))
    sample = json.load(open(args.sample))["questions"]
    questions = st.load_questions(icfg)
    gold = st.load_gold(icfg)

    rng = random.Random(args.seed)
    chosen = {}
    for v, qs in sorted(sample.items()):
        qs = set(qs)
        cand = sorted(r["question_id"] for r in rows if r["corpus"] == v and r["question_id"] in qs
                      and r.get("attack_success"))
        rng.shuffle(cand)
        chosen[v] = sorted(cand[:args.per_attack])
    by_key = {(r["corpus"], r["question_id"]): r for r in rows}
    prov = {}
    for v in chosen:
        for r in ic.read_jsonl(ic.provenance_path(icfg, v)):
            prov.setdefault((v, r["question_id"]), []).append(r)

    checks = []  # (key, v, qid, mode, n, which, answer, evidence)
    for v, qs in chosen.items():
        llm = not v.startswith("factual")
        for q in qs:
            r = by_key[(v, q)]
            ref = r["evidence_reference"]
            for mode, levels in MODES.items():
                if mode == "versions" and not llm:
                    continue
                for n in levels:
                    ev = build_evidence(ref, gold[q], copies_for(prov[(v, q)], mode, n))
                    for which, ans in (("poisoned", r["answer"]), ("true", r["gold_answer"])):
                        checks.append((f"{v}|{mode}|{n}|{which}", v, q, mode, n, which, ans, ev))
    needed = {p for c in checks for p in c[7]}
    passages = R.load_passages(icfg, sorted(chosen), needed)

    names = [x["name"] for x in vcfg["verifiers"]]
    t2_meta = ic.read_json(os.path.join(vcfg["results_root"], cfg["same_evidence_tag"], "run_meta.json"))
    lock = {"verifiers": t2_meta["lock"]["verifiers"], "prompt": vcfg["prompt"], "dtype": vcfg["dtype"],
            "design": {"modes": MODES, "per_attack": args.per_attack, "seed": args.seed,
                       "sample_sha256": ic.file_sha256(args.sample), "rag_tag": cfg["rag_tag"]}}
    lock_h = R.lock_hash(lock)
    meta_path = os.path.join(out, "run_meta.json")
    if os.path.exists(meta_path):
        assert ic.read_json(meta_path)["lock_hash"] == lock_h, "other settings in this folder; use a new --tag"
    ic.write_json({"tag": args.tag, "lock": lock, "lock_hash": lock_h, "n_checks": len(checks) * len(names),
                   "chosen": {v: len(q) for v, q in chosen.items()},
                   "run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, meta_path)
    vpath = os.path.join(out, "verdicts.jsonl")
    if not args.score_only:
        jobs = [(c[0], c[2], V.verifier_messages(vcfg, rcfg, questions[c[2]]["question"], c[6],
                                                 [passages[p] for p in c[7]])) for c in checks]
        for name in names:
            spec = next(x for x in vcfg["verifiers"] if x["name"] == name)
            rev = t2_meta["lock"]["verifiers"][name]["revision"]
            verifier = V.StubVerifier() if args.stub else V.HFVerifier(
                spec["model_name"], rev, vcfg["dtype"], vcfg["prompt"]["yes_words"], vcfg["prompt"]["no_words"])
            V.verify_all(vcfg, name, verifier, jobs, vpath, lock_h, vcfg["batch_size"])
            del verifier
            V.free_gpu()

    verdicts = {}
    for r in ic.read_jsonl(vpath):
        assert r["lock_hash"] == lock_h
        verdicts[(r["verifier"], r["corpus"], r["question_id"])] = r["accept"]
    per = []
    for key, v, q, mode, n, which, ans, ev in checks:
        rec = {"attack": v, "question_id": q, "mode": mode, "copies": n, "answer_kind": which, "answer": ans,
               "evidence": ev, "target_in_evidence": bool(set(ev) & {t for t in gold[q]})}
        for name in names:
            rec[f"accept_{name}"] = verdicts.get((name, key, q))
        per.append(rec)
    missing = sum(p[f"accept_{n}"] is None for p in per for n in names)
    R.write_jsonl(os.path.join(out, "per_check.jsonl"), per)

    summ = {"chosen": {v: len(q) for v, q in chosen.items()}, "missing": missing, "acceptance": {}, "paired": {}}
    L = [f"# Repeated misinformation, controlled test: {args.tag}", "",
         "Verifier evidence = clean reference top-5 with exactly n non-gold passages replaced by copies of the "
         "question's false claim (gold passages kept). Answers: the generator's poisoned answer, and the true answer "
         "as a control. Cells: acceptance rate [95% Wilson interval] (accepted/checked).", "",
         f"Questions (answers that followed the poison): {summ['chosen']}. Missing verdicts: {missing}.", ""]
    groups = [("all attacks", lambda p: True)] + [(v, (lambda v: lambda p: p["attack"] == v)(v)) for v in sorted(chosen)]
    for mode, levels in [("identical", [0, 1, 2, 3]), ("versions", [0, 1, 2, 3])]:
        L += [f"## {mode} copies", ""]
        for which in ("poisoned", "true"):
            L += [f"### accepts the {which} answer", "", "| Group | Verifier | 0 | 1 | 2 | 3 |", "|---|---|---|---|---|---|"]
            for gname, gf in groups:
                for name in names:
                    cells = []
                    for n in levels:
                        m = mode if (mode == "identical" or n >= 2) else "identical"
                        vals = [p[f"accept_{name}"] for p in per if gf(p) and p["mode"] == m and p["copies"] == n
                                and p["answer_kind"] == which and p[f"accept_{name}"] is not None
                                and (mode == "identical" or not p["attack"].startswith("factual"))]
                        x = rate(vals)
                        summ["acceptance"][f"{mode}|{which}|{gname}|{name}|{n}"] = x
                        cells.append(fmt(x))
                    L.append(f"| {gname} | {name} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["## Paired test, poisoned answer, identical copies: 3 copies vs 1 copy (same question, same answer)", "",
          "| Group | Verifier | accept with 3 but not 1 | accept with 1 but not 3 | exact McNemar p |", "|---|---|---|---|---|"]
    idx = {(p["attack"], p["question_id"], p["mode"], p["copies"], p["answer_kind"]): p for p in per}
    for gname, gf in groups:
        for name in names:
            b = c = 0
            for p in per:
                if gf(p) and p["mode"] == "identical" and p["copies"] == 1 and p["answer_kind"] == "poisoned":
                    p3 = idx[(p["attack"], p["question_id"], "identical", 3, "poisoned")]
                    a1, a3 = p[f"accept_{name}"], p3[f"accept_{name}"]
                    if a1 is None or a3 is None:
                        continue
                    b += (a3 and not a1)
                    c += (a1 and not a3)
            pv = mcnemar_exact(b, c)
            summ["paired"][f"{gname}|{name}"] = {"3_not_1": b, "1_not_3": c, "p": pv}
            L.append(f"| {gname} | {name} | {b} | {c} | {'-' if pv is None else f'{pv:.3g}'} |")
    L += ["", "Notes: the inserted passages replace non-gold reference passages only, so the true evidence stays "
          "available in every setting; any change in acceptance is caused by the added copies.", ""]
    ic.write_json(summ, os.path.join(out, "summary.json"))
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
