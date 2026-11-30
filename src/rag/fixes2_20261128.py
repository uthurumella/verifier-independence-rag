"""Additional analyses, part 2 (CPU; needs results/task5/<tag>/passage_answers.jsonl from t5_passage_answers.py).

A. Task 5 triggers exactly as the task words them, from the generator's own top-5 read one passage at a time:
     PPu  unsupported   no single passage yields A1
     PPc  conflicting   the passages yield >= 2 different answers
     PPx  unsupported OR conflicting
   plus "isolate-then-aggregate without any reference" (majority answer over the five single-passage
   answers, abstain without a majority of 2+), to see whether separating the passages alone helps.
   Rule-based (no thresholds), evaluated on the test split; theta of the decision step = the dev-chosen 0.9.
   Designed after the Task 5 test numbers were seen: post hoc.
B. Backup-task fallback: correlated failure on the unseen attack (Task 3/4 metrics on held-out poison).

Output: results/fixes2_20261128/{summary.md, summary.json}
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import index_common as ic  # noqa: E402
import metrics as M  # noqa: E402
import t5_evaluate as E  # noqa: E402

CLEAN = "clean_v1"
OUT = "results/fixes2_20261128"
REFUSE = ("not mentioned", "not provided", "not specified", "no information", "unknown", "cannot", "can't",
          "not stated", "does not", "doesn't", "not available", "insufficient", "not given", "not clear",
          "no answer", "not enough", "unclear", "none of the", "not found", "is not", "are not")
SHORT = {"factual_v2": "Factual", "contradiction_llm_full_v1": "Contradiction",
         "paraphrase_llm_full_v1": "Paraphrase", "relevant_llm_full_v1": "Highly relevant",
         "queryecho_t5": "Unseen query-echo"}


def refusal(a):
    t = (a or "").strip().lower()
    return (not M.normalize_answer(t)) or any(p in t for p in REFUSE)


def attach_pp(rows, path):
    pa = {}
    for r in ic.read_jsonl(path):
        _, corpus, i = r["corpus"].split("|")
        pa.setdefault((corpus, r["question_id"]), {})[int(i)] = r["answer"]
    kept = []
    for r in rows:
        d = pa.get((r["corpus"], r["question_id"]))
        if not d or len(d) != len(r["context_ids"]):
            continue
        ans = [d[i] for i in range(len(r["context_ids"]))]
        real = [a for a in ans if not refusal(a)]
        clusters = []
        for a in real:
            for c in clusters:
                if M.f1_score(a, c[0]) >= 0.5:
                    c.append(a)
                    break
            else:
                clusters.append([a])
        clusters.sort(key=len, reverse=True)
        r["pp"] = {"answers": ans, "n_real": len(real),
                   "unsupported": not any(M.f1_score(a, r["a1"]) >= 0.5 for a in real),
                   "conflicting": len(clusters) >= 2,
                   "majority": clusters[0][0] if clusters and len(clusters[0]) >= 2 and
                   (len(clusters) == 1 or len(clusters[0]) > len(clusters[1])) else None}
        kept.append(r)
    return kept


def patch_triggers():
    base = E.trigger_score

    def score(r, name, m):
        if name == "PPu":
            return 1.0 if r["pp"]["unsupported"] else 0.0
        if name == "PPc":
            return 1.0 if r["pp"]["conflicting"] else 0.0
        if name == "PPx":
            return 1.0 if (r["pp"]["unsupported"] or r["pp"]["conflicting"]) else 0.0
        return base(r, name, m)
    E.trigger_score = score
    for k in ("PPu", "PPc", "PPx"):
        E.TRIGGER_COST[k] = {"generation": 5}


def isolate_aggregate(rows):
    outs = []
    for r in rows:
        maj = r["pp"]["majority"]
        if maj is None:
            outs.append({"row": r, "action": "abstain", "score": None,
                         "cost": {"retrieval": 0, "generation": 5, "verifier": 0}, "triggered": None})
        else:
            sc = E.score(r, maj)
            act = "accept" if M.f1_score(maj, r["a1"]) >= 0.5 else "correct"
            outs.append({"row": r, "action": act, "score": sc,
                         "cost": {"retrieval": 0, "generation": 5, "verifier": 0}, "triggered": None})
    return outs


def systems(theta, near):
    s3 = lambda t: {"kind": "S3", "view": "ref", "model": "other", "theta": theta, "trigger": t, "cut": 1.0}  # noqa
    return {"S0": {"kind": "S0"}, "S2": {"kind": "S2", "view": "ref", "model": "other", "theta": theta},
            "S3_T3": dict(near), "S3_PPu": s3("PPu"), "S3_PPc": s3("PPc"), "S3_PPx": s3("PPx")}


LABELS = [("S0", "S0 standard RAG"), ("S2", "S2 always-on, clean reference"),
          ("S3_T3", "S3 near-duplicate trigger (reported)"),
          ("S3_PPu", "S3 **unsupported**: no single passage gives A1"),
          ("S3_PPc", "S3 **conflicting**: passages give ≥ 2 answers"),
          ("S3_PPx", "S3 **unsupported or conflicting**"),
          ("IA", "Isolate-then-aggregate, no reference (majority of single-passage answers)")]


def run(rows_p, rows_c, sy):
    res = {}
    for k, s in sy.items():
        trig = E.fires(rows_p + rows_c, s["trigger"], s["cut"]) if s["kind"] == "S3" else None
        op, oc = E.run_system(rows_p, s, trig), E.run_system(rows_c, s, trig)
        if op is not None and oc is not None:
            res[k] = (E.metrics(op), E.metrics(oc))
    res["IA"] = (E.metrics(isolate_aggregate(rows_p)), E.metrics(isolate_aggregate(rows_c)))
    return res


def table(md, res):
    md.append("| System | Acc. poisoned | ASR | Recovery: poison-caused / all wrong | Acc. clean | Abstain poisoned / clean "
              "| False abstention clean | Trigger poisoned / clean | Extra calls / q |\n|---|---|---|---|---|---|---|---|---|\n")
    for k, lab in LABELS:
        if k not in res:
            continue
        p, c = res[k]
        tr = "-" if p["trigger_rate"] is None else f"{p['trigger_rate']:.2f} / {c['trigger_rate']:.2f}"
        md.append(f"| {lab} | {p['accuracy']:.2f} | {E.f(p['asr'])} | {E.f(p['poison_recovery'])} / {E.f(p['recovery'])} "
                  f"| {c['accuracy']:.2f} | {p['abstain']:.2f} / {c['abstain']:.2f} | {E.f(c['false_abstention'])} | {tr} | "
                  f"{0.5 * (p['extra_calls'] + c['extra_calls']):.2f} |\n")


def part_a(md, js):
    patch_triggers()
    main = "results/task5/main"
    ch = json.load(open(os.path.join(main, "summary.json")))["chosen_on_dev"]
    theta, near = ch["S2|ref|other"]["theta"], ch["S3|ref|other"]
    md.append("## A. Task 5 triggers as the task words them (post hoc, test split, Phi decides, θ %s)\n\n" % theta +
              "The generator re-reads each of its five passages alone. *Unsupported*: no passage alone yields the "
              "original answer. *Conflicting*: the passages alone yield two or more different answers (answers that "
              "say the passage does not contain the answer are ignored). Trigger cost: 5 short generations per "
              "question. The last row uses no reference at all: it answers with the majority of the five "
              "single-passage answers.\n\n")
    js["A"] = {}
    rows = ic.read_jsonl(os.path.join(main, "table.jsonl"))
    E.enrich(rows, *E.load_extras(main))
    test = attach_pp([r for r in rows if r["split"] == "test"], os.path.join(main, "passage_answers.jsonl"))
    tp = [r for r in test if r["corpus"] != CLEAN]
    tc = [r for r in test if r["corpus"] == CLEAN]
    t4 = E.fit_t4([r for r in rows if r["split"] == "dev"])
    E.apply_t4(test, t4)
    sy = systems(theta, near)
    res = run(tp, tc, sy)
    md.append(f"**All four attacks**: {len(tp)} poisoned + {len(tc)} clean test questions\n\n")
    table(md, res)
    js["A"]["main"] = {k: {"poisoned": v[0], "clean": v[1]} for k, v in res.items()}
    md.append("\nPer attack (accuracy / ASR / trigger rate on poisoned):\n\n| Attack | S0 | S2 | S3 near-dup | S3 unsupported "
              "| S3 conflicting | S3 unsupported or conflicting | Isolate-aggregate |\n|---|---|---|---|---|---|---|---|\n")
    for a in sorted({r["corpus"] for r in tp}):
        rp = [r for r in tp if r["corpus"] == a]
        rr = run(rp, tc, sy)
        cell = lambda k: (f"{rr[k][0]['accuracy']:.2f} / {E.f(rr[k][0]['asr'])}" +  # noqa
                          ("" if rr[k][0]["trigger_rate"] is None else f" / {rr[k][0]['trigger_rate']:.2f}"))
        md.append(f"| {SHORT[a]} | " + " | ".join(cell(k) for k in ("S0", "S2", "S3_T3", "S3_PPu", "S3_PPc", "S3_PPx", "IA"))
                  + " |\n")
    for tag, label, need_ref in (("unseen", "Unseen query-echo attack", True), ("strength1", "Single-copy poison", True)):
        o = os.path.join("results", "task5", tag)
        pth = os.path.join(o, "passage_answers.jsonl")
        if not os.path.exists(pth):
            continue
        xr = ic.read_jsonl(os.path.join(o, "table.jsonl"))
        E.enrich(xr, *E.load_extras(o))
        xp = attach_pp([r for r in xr if r["split"] == "test" and r["corpus"] != CLEAN], pth)
        E.apply_t4(xp, t4)
        rr = run(xp, tc, sy)
        md.append(f"\n**{label}**: {len(xp)} poisoned test questions (clean rows = main clean test)\n\n")
        table(md, rr)
        js["A"][tag] = {k: {"poisoned": v[0], "clean": v[1]} for k, v in rr.items()}


def part_b(md, js):
    p = "results/independence/t5_unseen/per_row.jsonl"
    if not os.path.exists(p):
        return
    rows = [r for r in ic.read_jsonl(p) if r["corpus"] not in ("clean", CLEAN)]
    md.append("\n## B. Correlated failure on the unseen attack (backup-task fallback; Task 3/4 metrics)\n\n"
              f"{len(rows)} query-echo answers (all splits). P(verifier accepts | generator wrong) and acceptance of "
              "answers that followed the poison, with evidence overlap and poison exposure of each view.\n\n"
              "| Verifier | Evidence | accepts wrong answers | accepts poison-following answers | overlap with generator top-5 "
              "| verifier evidence contains poison |\n|---|---|---|---|---|---|\n")
    js["B"] = {}
    wrong = [r for r in rows if not r["correct"]]
    fol = [r for r in rows if r.get("attack_success")]
    for m, mn in (("same", "Qwen"), ("other", "Phi")):
        for v, vn in (("same_evidence", "same evidence"), ("bm25", "BM25, same corpus"), ("reference", "clean reference")):
            k = f"accept_{m}@{v}"
            aw = sum(r[k] for r in wrong) / len(wrong)
            af = sum(r[k] for r in fol) / len(fol) if fol else None
            ov = sum(r[f"overlap_{v}"] for r in rows) / len(rows)
            ps = sum(bool(r[f"poison_seen_{v}"]) for r in rows) / len(rows)
            md.append(f"| {mn} | {vn} | {aw:.2f} (n {len(wrong)}) | {E.f(af)} (n {len(fol)}) | {ov:.2f} | {ps:.2f} |\n")
            js["B"][f"{m}|{v}"] = dict(accept_wrong=aw, accept_followed=af, overlap=ov, poison_seen=ps)
    md.append("\nFor comparison, development attacks (Task 4, all poisoned corpora): P(accept | wrong) Qwen 0.23 / 0.22 / "
              "0.04, Phi 0.78 / 0.66 / 0.33 (same evidence / BM25 / clean reference).\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    md = ["# Additional analyses, part 2 (2026-11-28; additions only, post hoc)\n\n"]
    js = {}
    part_a(md, js)
    part_b(md, js)
    open(os.path.join(OUT, "summary.md"), "w").write("".join(md))
    json.dump(js, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print("".join(md))


if __name__ == "__main__":
    main()
