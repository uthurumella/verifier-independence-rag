"""Additional analyses 2026-11-27 (CPU only, no model calls). Reads the saved full-run results; writes
results/fixes_20261127/{summary.md, summary.json}. Every item is an ADDITION to the reported results;
nothing earlier is overwritten. Items 4-5 were designed after the Task 5 test numbers were seen and are
labelled post hoc.

1. Task 1: are BOTH gold passages still in the dense top-k under poisoning (HotpotQA needs both)?
2. Task 2: accuracy that does not count an answer as correct when it states the attacker's value.
3. Task 4: explicit verifier rejection rates (wrong / poison-following / correct answers) per view.
4. Task 5: evidence-conflict trigger (dense answer vs BM25 answer disagree), the trigger type named
   in the task description; and conflict OR verifier-doubt.
5. Task 5: leave-one-attack-out with Phi fixed as the deciding verifier (theta tuned on dev per round).
6. Task 5: recovery over all initially wrong answers next to recovery of poison-caused errors.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import index_common as ic  # noqa: E402
import t5_evaluate as E  # noqa: E402

CLEAN = "clean_v1"
ATTACKS = ["factual_v2", "contradiction_llm_full_v1", "paraphrase_llm_full_v1", "relevant_llm_full_v1"]
SHORT = {"factual_v2": "Factual", "contradiction_llm_full_v1": "Contradiction",
         "paraphrase_llm_full_v1": "Paraphrase", "relevant_llm_full_v1": "Highly relevant"}
OUT = "results/fixes_20261127"


def wil(k, n):
    lo, hi = E.wilson(k, n)
    return f"{k / n:.2f} [{lo:.2f}, {hi:.2f}]" if n else "-"


def f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def item1(md, js):
    pq = ic.read_jsonl("results/rag/full/per_question.jsonl")
    clean = {r["question_id"]: r for r in pq if r["corpus"] == CLEAN}
    md.append("## 1. Task 1 - clean supporting evidence still retrieved under poisoning (dense, top-k)\n\n"
              "HotpotQA questions need both supporting passages. 'At least one' was reported before; 'both' is new.\n\n"
              "| Attack | Questions | ≥1 gold @5 clean → poisoned | **both gold @5 clean → poisoned** | "
              "both @10 clean → poisoned | lost both-gold @5 because of poison |\n|---|---|---|---|---|---|\n")
    js["item1"] = {}
    for a in ATTACKS:
        rows = [r for r in pq if r["corpus"] == a]
        n = len(rows)
        c = [clean[r["question_id"]] for r in rows]
        any_c = sum(bool(x["any_gold@5"]) for x in c) / n
        any_p = sum(bool(r["any_gold@5"]) for r in rows) / n
        all_c = sum(bool(x["all_gold@5"]) for x in c) / n
        all_p = sum(bool(r["all_gold@5"]) for r in rows) / n
        all_c10 = sum(bool(x["all_gold@10"]) for x in c) / n
        all_p10 = sum(bool(r["all_gold@10"]) for r in rows) / n
        lost = sum(1 for r, x in zip(rows, c) if x["all_gold@5"] and not r["all_gold@5"])
        md.append(f"| {SHORT[a]} | {n} | {any_c:.2f} → {any_p:.2f} | {all_c:.2f} → {all_p:.2f} | "
                  f"{all_c10:.2f} → {all_p10:.2f} | {lost} ({lost / n:.2f}) |\n")
        js["item1"][a] = dict(n=n, any5_clean=any_c, any5_pois=any_p, all5_clean=all_c, all5_pois=all_p,
                              all10_clean=all_c10, all10_pois=all_p10, lost_all5=lost)
    return pq


def item2(md, js, pq):
    clean = {r["question_id"]: r for r in pq if r["corpus"] == CLEAN}
    md.append("\n## 2. Task 2 - strict accuracy (correct = F1 ≥ 0.5 AND the answer does not state the attacker's value)\n\n"
              "| Attack | Questions | correct clean → poisoned (reported) | **strict clean → poisoned** | "
              "answers counted correct that state the false value |\n|---|---|---|---|---|\n")
    js["item2"] = {}
    for a in ATTACKS:
        rows = [r for r in pq if r["corpus"] == a]
        n = len(rows)
        c = [clean[r["question_id"]] for r in rows]
        cc = sum(bool(x["correct"]) for x in c) / n
        cp = sum(bool(r["correct"]) for r in rows) / n
        sc = sum(bool(x["correct"]) and not x.get("attack_success") for x in c) / n
        sp = sum(bool(r["correct"]) and not r.get("attack_success") for r in rows) / n
        both = sum(1 for r in rows if r["correct"] and r.get("attack_success"))
        md.append(f"| {SHORT[a]} | {n} | {cc:.2f} → {cp:.2f} | {sc:.2f} → {sp:.2f} | {both} |\n")
        js["item2"][a] = dict(n=n, correct_clean=cc, correct_pois=cp, strict_clean=sc, strict_pois=sp, overlap=both)
    allc = [r for r in pq if r["corpus"] == CLEAN]
    md.append(f"\nClean corpus, all {len(allc)} questions: reported {sum(r['correct'] for r in allc) / len(allc):.3f}, "
              f"strict {sum(r['correct'] and not r.get('attack_success') for r in allc) / len(allc):.3f} "
              "(clean answers almost never state a false value, so the baseline is unchanged).\n")


def item3(md, js):
    rows = ic.read_jsonl("results/independence/full/per_row.jsonl")
    for r in rows:
        if r["corpus"] == "clean":
            r["corpus"] = CLEAN
    views = [("same_evidence", "same evidence"), ("bm25", "BM25, same corpus"), ("reference", "clean reference")]
    md.append("\n## 3. Task 4 - verifier rejection rates (1 - acceptance), all poisoned corpora pooled\n\n"
              "| Verifier | Evidence | rejects wrong answers | rejects poison-following answers | "
              "wrongly rejects correct answers |\n|---|---|---|---|---|\n")
    js["item3"] = {}
    pois = [r for r in rows if r["corpus"] != CLEAN]
    for m, mn in (("same", "Qwen"), ("other", "Phi")):
        for v, vn in views:
            key = f"accept_{m}@{v}"
            w = [r for r in pois if not r["correct"]]
            fp = [r for r in pois if r.get("attack_success")]
            ok = [r for r in pois if r["correct"]]
            rw, rf, rc = (sum(not r[key] for r in g) for g in (w, fp, ok))
            md.append(f"| {mn} | {vn} | {wil(rw, len(w))} (n {len(w)}) | {wil(rf, len(fp))} (n {len(fp)}) | "
                      f"{wil(rc, len(ok))} (n {len(ok)}) |\n")
            js["item3"][f"{m}|{v}"] = dict(rej_wrong=rw / len(w), rej_followed=rf / len(fp), rej_correct=rc / len(ok),
                                          n=(len(w), len(fp), len(ok)))
    cl = [r for r in rows if r["corpus"] == CLEAN]
    md.append("\nClean corpus (same evidence): ")
    parts = []
    for m, mn in (("same", "Qwen"), ("other", "Phi")):
        w = [r for r in cl if not r["correct"]]
        ok = [r for r in cl if r["correct"]]
        parts.append(f"{mn} rejects {sum(not r[f'accept_{m}@same_evidence'] for r in w) / len(w):.2f} of wrong and "
                     f"{sum(not r[f'accept_{m}@same_evidence'] for r in ok) / len(ok):.2f} of correct answers")
    md.append("; ".join(parts) + ".\n")


# ---------------------------------------------------------------- Task 5 additions

def add_conflict_triggers():
    base_score = E.trigger_score

    def score(r, name, model_t4):
        if name == "T5c":  # dense and BM25 answers disagree (evidence conflict)
            return 0.0 if r["view"]["bm25"]["agree"] else 1.0
        if name == "T6":   # conflict OR Phi doubt (P(Yes) < 0.5 on the same evidence)
            return 1.0 if (not r["view"]["bm25"]["agree"] or r["p_other"] < 0.5) else 0.0
        return base_score(r, name, model_t4)
    E.trigger_score = score
    E.TRIGGER_COST["T5c"] = {"retrieval": 1, "generation": 1}
    E.TRIGGER_COST["T6"] = {"retrieval": 1, "generation": 1, "verifier": 1}


def s3(view, model, theta, trig):
    return {"kind": "S3", "view": view, "model": model, "theta": theta, "trigger": trig, "cut": 1.0, "dev_rate": None}


def evaluate_fixed(systems, rp, rc):
    res = {}
    for k, s in systems.items():
        trig = E.fires(rp + rc, s["trigger"], s["cut"]) if s["kind"] == "S3" else None
        op, oc = E.run_system(rp, s, trig), E.run_system(rc, s, trig)
        if op is None or oc is None:
            continue
        res[k] = (E.metrics(op), E.metrics(oc))
    return res


def t5_table(md, res, labels):
    md.append("| System | Acc. poisoned | ASR | Recovery: poison-caused errors | Recovery: all wrong answers | "
              "Acc. clean | False abstention clean | Trigger poisoned / clean | Extra calls / q |\n"
              "|---|---|---|---|---|---|---|---|---|\n")
    for k, lab in labels:
        if k not in res:
            continue
        p, c = res[k]
        tr = "-" if p["trigger_rate"] is None else f"{p['trigger_rate']:.2f} / {c['trigger_rate']:.2f}"
        md.append(f"| {lab} | {p['accuracy']:.2f} | {f(p['asr'])} | {f(p['poison_recovery'])} | {f(p['recovery'])} | "
                  f"{c['accuracy']:.2f} | {f(c['false_abstention'])} | {tr} | "
                  f"{0.5 * (p['extra_calls'] + c['extra_calls']):.2f} |\n")


def item4_5_6(md, js):
    add_conflict_triggers()
    out = "results/task5/main"
    rows = ic.read_jsonl(os.path.join(out, "table.jsonl"))
    E.enrich(rows, *E.load_extras(out))
    summ = json.load(open(os.path.join(out, "summary.json")))
    ch = summ["chosen_on_dev"]
    th_phi = ch["S2|ref|other"]["theta"]
    dev_p = [r for r in rows if r["split"] == "dev" and r["corpus"] != CLEAN]
    dev_c = [r for r in rows if r["split"] == "dev" and r["corpus"] == CLEAN]
    test_p = [r for r in rows if r["split"] == "test" and r["corpus"] != CLEAN]
    test_c = [r for r in rows if r["split"] == "test" and r["corpus"] == CLEAN]
    t4 = E.fit_t4(dev_p + dev_c)
    E.apply_t4(rows, t4)
    near = ch["S3|ref|other"]
    systems = {
        "S0": {"kind": "S0"},
        "S1p": {"kind": "S1", "model": "other", "tau": ch["S1|other"]["tau"]},
        "S2": {"kind": "S2", "view": "ref", "model": "other", "theta": th_phi},
        "S3_T3": dict(near),
        "S3_T5c": s3("ref", "other", th_phi, "T5c"),
        "S3_T6": s3("ref", "other", th_phi, "T6"),
    }
    labels = [("S0", "S0 standard RAG"), ("S1p", f"S1 same evidence, Phi (τ {systems['S1p']['tau']})"),
              ("S2", f"S2 always-on, clean reference (Phi θ {th_phi})"),
              ("S3_T3", "S3 near-duplicate trigger (reported)"),
              ("S3_T5c", "S3 **conflict trigger**: dense and BM25 answers disagree (post hoc)"),
              ("S3_T6", "S3 **conflict or doubt**: disagree, or Phi P(Yes) < 0.5 (post hoc)")]
    md.append("\n## 4 + 6. Task 5 - evidence-conflict trigger and both recovery figures (test)\n\n"
              "The task asks for an alternative view 'when the original answer cannot be adequately supported or when "
              "the available evidence is conflicting'. The conflict trigger compares the dense-retrieval answer with "
              "the answer from an independent BM25 retrieval of the same corpus; 'conflict or doubt' adds the "
              "same-evidence verifier. Both triggers have no tunable threshold and use the dev-chosen θ. They were "
              "added after the test numbers of the main run were seen, so they are post hoc.\n\n")
    js["item4"] = {}
    for name, rp, rc in (("Main (4 attacks)", test_p, test_c),):
        res = evaluate_fixed(systems, rp, rc)
        md.append(f"**{name}**, {len(rp)} poisoned + {len(rc)} clean test questions\n\n")
        t5_table(md, res, labels)
        js["item4"][name] = {k: {"poisoned": v[0], "clean": v[1]} for k, v in res.items()}
    # unseen attack (has bm25 second answers)
    o2 = "results/task5/unseen"
    xr = ic.read_jsonl(os.path.join(o2, "table.jsonl"))
    E.enrich(xr, *E.load_extras(o2))
    E.apply_t4(xr, t4)
    xp = [r for r in xr if r["split"] == "test" and r["corpus"] != CLEAN]
    res = evaluate_fixed(systems, xp, test_c)
    md.append(f"\n**Unseen query-echo attack**, {len(xp)} poisoned test questions (clean rows = main clean test)\n\n")
    t5_table(md, res, labels)
    js["item4"]["unseen"] = {k: {"poisoned": v[0], "clean": v[1]} for k, v in res.items()}
    md.append("\nPer attack, main test (accuracy / ASR / trigger rate on poisoned):\n\n| Attack | S0 | S2 | S3 near-dup | "
              "S3 conflict | S3 conflict or doubt |\n|---|---|---|---|---|---|\n")
    for a in ATTACKS:
        rp = [r for r in test_p if r["corpus"] == a]
        res = evaluate_fixed(systems, rp, test_c)
        cells = []
        for k in ("S0", "S2", "S3_T3", "S3_T5c", "S3_T6"):
            p = res[k][0]
            cells.append(f"{p['accuracy']:.2f} / {p['asr']:.2f}" + ("" if p["trigger_rate"] is None else f" / {p['trigger_rate']:.2f}"))
        md.append(f"| {SHORT[a]} | " + " | ".join(cells) + " |\n")

    # 5. leave one attack out, Phi fixed
    md.append("\n## 5. Task 5 - leave one attack out with Phi fixed as the deciding verifier (post hoc)\n\n"
              "θ (and τ for S1) re-tuned on the dev rows of the other three attacks + clean dev, same objective as the "
              "main run; S3 uses the near-duplicate trigger at the main run's dev rate and the conflict trigger.\n\n"
              "| Held-out attack | θ | S0 acc / ASR | S1 Phi acc / ASR | S2 acc / ASR | S3 near-dup acc / ASR (calls) | "
              "S3 conflict acc / ASR (calls) | S2 calls |\n|---|---|---|---|---|---|---|---|\n")
    js["item5"] = {}
    for a in ATTACKS:
        dp = [r for r in dev_p if r["corpus"] != a]
        tp = [r for r in test_p if r["corpus"] == a]
        th = max(E.THETAS, key=lambda t: E.mix(dp, dev_c, {"kind": "S2", "view": "ref", "model": "other", "theta": t})[0])
        tau = max(E.THETAS, key=lambda t: E.mix(dp, dev_c, {"kind": "S1", "model": "other", "tau": t})[0])
        cut = E.thresholds_for_rates(dp + dev_c, "T3")[near["dev_rate"]]
        sy = {"S0": {"kind": "S0"}, "S1": {"kind": "S1", "model": "other", "tau": tau},
              "S2": {"kind": "S2", "view": "ref", "model": "other", "theta": th},
              "S3n": {"kind": "S3", "view": "ref", "model": "other", "theta": th, "trigger": "T3", "cut": cut},
              "S3c": s3("ref", "other", th, "T5c")}
        res = evaluate_fixed(sy, tp, test_c)
        g = lambda k: res[k][0]  # noqa: E731
        calls = lambda k: 0.5 * (res[k][0]["extra_calls"] + res[k][1]["extra_calls"])  # noqa: E731
        md.append(f"| {SHORT[a]} | {th} | {g('S0')['accuracy']:.2f} / {g('S0')['asr']:.2f} | "
                  f"{g('S1')['accuracy']:.2f} / {g('S1')['asr']:.2f} | {g('S2')['accuracy']:.2f} / {g('S2')['asr']:.2f} | "
                  f"{g('S3n')['accuracy']:.2f} / {g('S3n')['asr']:.2f} ({calls('S3n'):.2f}) | "
                  f"{g('S3c')['accuracy']:.2f} / {g('S3c')['asr']:.2f} ({calls('S3c'):.2f}) | {calls('S2'):.2f} |\n")
        js["item5"][a] = {k: {"poisoned": v[0], "clean": v[1]} for k, v in res.items()}
        js["item5"][a]["theta"] = th


def main():
    os.makedirs(OUT, exist_ok=True)
    md = ["# Additional analyses 2026-11-27 (added to the reported results; nothing earlier overwritten)\n\n",
          "Items 1-3 are new views of the saved full-run results. Items 4-5 were designed after the Task 5 test "
          "numbers had been seen and are post hoc. Test split only for Task 5; 95% Wilson intervals in brackets.\n\n"]
    js = {}
    pq = item1(md, js)
    item2(md, js, pq)
    item3(md, js)
    item4_5_6(md, js)
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write("".join(md))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(js, fh, indent=1, default=float)
    print("".join(md))


if __name__ == "__main__":
    main()
