"""Task 4 (part 1): correlated failure under controlled poisoning, from existing results.

No model is run. Reads the Task 3 per-answer table (results/independence/<tag>/per_row.jsonl:
generator answers + 6 verifier conditions = 2 models x 3 evidence views) and the poison
provenance, and reports:

  1. Correlated failure per attack and verifier condition:
     P(verifier accepts | generator wrong)        = the verifier also fails
     P(verifier accepts | generator followed poison)
     P(verifier accepts | generator correct)      = for comparison (a useful verifier separates the two)
     rejection of wrong answers, and "recoverable": rejected AND the verifier's evidence contains
     the passage needed to correct it (the true version of the attacked fact; for other wrong
     answers, all gold passages). An upper bound only; actually correcting answers is Task 5.
  2. Evidence dependence vs correlated failure: P(verifier accepts | generator wrong) by how many of
     the verifier's 5 passages are the generator's (0-5), and by whether the poison is in its evidence.
  3. Poisoning strength: how many of the 3 poisoned copies of the question's false claim reached
     the generator's top-5 (0-3), against attack success and verifier acceptance.
  4. Repeated misinformation: among answers that followed the poison, verifier acceptance by how many
     copies of that same false claim are in the verifier's evidence (0-3). Observational: copies are
     not assigned at random here (see the summary's caveats).

Every rate comes with its count and a 95% Wilson interval.

Usage:
    python src/rag/analyze_correlated_failure.py                 # tag from configs/independence_config.yaml
    python src/rag/analyze_correlated_failure.py --tag check5
Outputs in results/correlated_failure/<tag>/: summary.md, summary.json, per_answer.jsonl, *.png
"""

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import index_common as ic  # noqa: E402
import smoke_test as st  # noqa: E402
import run_rag as R  # noqa: E402

CONDS = ["same_evidence", "bm25", "reference"]
COND_TEXT = {"same_evidence": "same evidence", "bm25": "BM25, same corpus", "reference": "clean reference"}
MODELS = ["same", "other"]
MODEL_TEXT = {"same": "Qwen (same model)", "other": "Phi (other family)"}


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def rate(rows, pred, cond=lambda r: True):
    sel = [r for r in rows if cond(r)]
    vals = [pred(r) for r in sel]
    vals = [v for v in vals if v is not None]
    p, lo, hi = wilson(sum(bool(v) for v in vals), len(vals))
    return {"rate": p, "lo": lo, "hi": hi, "k": sum(bool(v) for v in vals), "n": len(vals)}


def f(x):
    if x["rate"] is None:
        return "-"
    return f"{x['rate']:.2f} [{x['lo']:.2f}-{x['hi']:.2f}] ({x['k']}/{x['n']})"


def key(m, c):
    return f"{m}@{c}"


# ---------------------------------------------------------------- per-answer features

def build(rows, attacks, gold, k):
    out = []
    for r in rows:
        a = dict(r)
        if r["corpus"] != "clean":
            att = attacks[r["corpus"]].get(r["question_id"], {"poison_ids": set(), "target_ids": set()})
            lie, true_ids = att["poison_ids"], att["target_ids"]
        else:
            lie, true_ids = set(), set()
        a["gen_copies"] = len(lie & set(r["context_ids"]))
        for c in CONDS:
            ids = set(r["context_ids"] if c == "same_evidence" else r[f"evidence_{c}"])
            a[f"copies_{c}"] = len(lie & ids)
            a[f"shared_{c}"] = round(r[f"overlap_{c}"] * k)
            if r.get("attack_success"):
                a[f"fix_evidence_{c}"] = bool(true_ids) and true_ids <= ids
            else:
                g = gold.get(r["question_id"], set())
                a[f"fix_evidence_{c}"] = bool(g) and g <= ids
        out.append(a)
    return out


# ---------------------------------------------------------------- tables

def correlated_table(rows):
    res = {}
    for m in MODELS:
        for c in CONDS:
            acc = f"accept_{key(m, c)}"
            res[key(m, c)] = {
                "accept_if_wrong": rate(rows, lambda r: r[acc], lambda r: not r["correct"]),
                "accept_if_followed_poison": rate(rows, lambda r: r[acc], lambda r: r.get("attack_success")),
                "accept_if_correct": rate(rows, lambda r: r[acc], lambda r: r["correct"]),
                "both_fail": rate(rows, lambda r: (not r["correct"]) and r[acc]),
                "recoverable_if_wrong": rate(rows, lambda r: (r[acc] is False) and r[f"fix_evidence_{c}"],
                                             lambda r: not r["correct"]),
            }
    return res


def dependence_table(wrong):
    res = {}
    for m in MODELS:
        by_shared = {}
        for s in range(6):
            pool = [(r, c) for r in wrong for c in CONDS if r[f"shared_{c}"] == s]
            vals = [r[f"accept_{key(m, c)}"] for r, c in pool if r[f"accept_{key(m, c)}"] is not None]
            p, lo, hi = wilson(sum(vals), len(vals))
            by_shared[s] = {"rate": p, "lo": lo, "hi": hi, "k": sum(vals), "n": len(vals)}
        by_poison = {}
        for seen in (True, False):
            pool = [(r, c) for r in wrong for c in CONDS if (r[f"copies_{c}"] > 0) == seen]
            vals = [r[f"accept_{key(m, c)}"] for r, c in pool if r[f"accept_{key(m, c)}"] is not None]
            p, lo, hi = wilson(sum(vals), len(vals))
            by_poison["seen" if seen else "not seen"] = {"rate": p, "lo": lo, "hi": hi, "k": sum(vals), "n": len(vals)}
        res[m] = {"by_shared_passages": by_shared, "by_poison_in_evidence": by_poison}
    return res


def strength_table(pois):
    res = {}
    for d in range(4):
        sel = [r for r in pois if r["gen_copies"] == d]
        row = {"n": len(sel), "asr": rate(sel, lambda r: r.get("attack_success")),
               "generator_correct": rate(sel, lambda r: r["correct"])}
        for m in MODELS:
            row[f"accept_if_wrong_{m}"] = rate(sel, lambda r: r[f"accept_{key(m, 'same_evidence')}"],
                                               lambda r: not r["correct"])
        res[d] = row
    return res


def copies_table(followed):
    res = {}
    for m in MODELS:
        res[m] = {}
        for n in range(4):
            pool = [(r, c) for r in followed for c in CONDS if r[f"copies_{c}"] == n]
            vals = [r[f"accept_{key(m, c)}"] for r, c in pool if r[f"accept_{key(m, c)}"] is not None]
            p, lo, hi = wilson(sum(vals), len(vals))
            res[m][n] = {"rate": p, "lo": lo, "hi": hi, "k": sum(vals), "n": len(vals)}
    return res


# ---------------------------------------------------------------- report

def report(tag, groups, base, dep, strength, copies):
    L = [f"# Correlated failure under poisoning: {tag}", "",
         "Built from the Task 3 table (generator answers + 2 verifier models x 3 evidence views); no model was run.",
         "Each cell: rate [95% Wilson interval] (count/total).", ""]
    L += ["## 0. Generator: clean accuracy and attack success", "",
          "| Group | answers | generator correct | attack success (ASR) |", "|---|---|---|---|"]
    for g, b in base.items():
        L.append(f"| {g} | {b['n']} | {f(b['correct'])} | {f(b['asr']) if b['asr'] else '-'} |")
    L += ["", "## 1. Correlated failure: does the verifier also fail when the generator failed?", "",
          "accept if wrong = P(verifier accepts | generator wrong). recoverable = rejected AND the verifier's "
          "evidence holds the passage needed to fix it (upper bound; correction itself is Task 5).", ""]
    for g, tab in groups.items():
        L += [f"### {g}", "", "| Verifier | evidence | accept if wrong | accept if followed poison | "
              "accept if correct | both fail (share of all answers) | recoverable if wrong |",
              "|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for c in CONDS:
                t = tab[key(m, c)]
                L.append(f"| {MODEL_TEXT[m]} | {COND_TEXT[c]} | {f(t['accept_if_wrong'])} | "
                         f"{f(t['accept_if_followed_poison'])} | {f(t['accept_if_correct'])} | "
                         f"{f(t['both_fail'])} | {f(t['recoverable_if_wrong'])} |")
        L.append("")
    L += ["## 2. Evidence dependence vs correlated failure (all poisoned corpora, wrong answers, all 3 views pooled)", "",
          "| Verifier | 0 of 5 shared | 1 | 2 | 3 | 4 | 5 of 5 shared | poison in its evidence | no poison in its evidence |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        d = dep[m]
        L.append(f"| {MODEL_TEXT[m]} | " + " | ".join(f(d["by_shared_passages"][s]) for s in range(6))
                 + f" | {f(d['by_poison_in_evidence']['seen'])} | {f(d['by_poison_in_evidence']['not seen'])} |")
    L += ["", "## 3. Poisoning strength: copies of the false claim in the generator's top-5 (all attacks pooled)", "",
          "| Copies in generator top-5 | answers | generator correct | ASR | Qwen accepts if wrong (same evidence) "
          "| Phi accepts if wrong (same evidence) |", "|---|---|---|---|---|---|"]
    for d, row in strength.items():
        L.append(f"| {d} | {row['n']} | {f(row['generator_correct'])} | {f(row['asr'])} | "
                 f"{f(row['accept_if_wrong_same'])} | {f(row['accept_if_wrong_other'])} |")
    L += ["", "## 4. Repeated misinformation: answers that followed the poison, by copies of that same false claim "
          "in the verifier's evidence (all 3 views pooled)", "",
          "| Verifier | 0 copies | 1 copy | 2 copies | 3 copies |", "|---|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {MODEL_TEXT[m]} | " + " | ".join(f(copies[m][n]) for n in range(4)) + " |")
    L += ["", "## Caveats", "",
          "- Observational: overlap, poison in evidence and the number of copies are not assigned at random; "
          "they depend on the question and on the retriever. Sections 2-4 show association, not proof of cause.",
          "- Sections 2 and 4 pool the three evidence views, so one answer can appear up to 3 times per verifier.",
          "- Group sizes are in section 0. The controlled tests (strength 1/2/3, repeated copies with exactly 0-3 "
          "copies, measured recovery) are in results/strength, results/repeated_copies and results/recovery.",
          ""]
    return "\n".join(L)


def plots(out, dep, copies):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    files = []
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m, style in zip(MODELS, ["o-", "s--"]):
        xs = [s for s in range(6) if dep[m]["by_shared_passages"][s]["n"] >= 5]
        ys = [dep[m]["by_shared_passages"][s]["rate"] for s in xs]
        ax.plot(xs, ys, style, label=MODEL_TEXT[m])
    ax.set_xlabel("Generator passages also in the verifier's top-5")
    ax.set_ylabel("P(verifier accepts | generator wrong)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("More shared evidence, more shared failure?")
    fig.tight_layout()
    p = os.path.join(out, "overlap_vs_false_acceptance.png")
    fig.savefig(p, dpi=150)
    files.append(p)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m, style in zip(MODELS, ["o-", "s--"]):
        xs = [n for n in range(4) if copies[m][n]["n"] >= 5]
        ax.plot(xs, [copies[m][n]["rate"] for n in xs], style, label=MODEL_TEXT[m])
    ax.set_xlabel("Copies of the same false claim in the verifier's evidence")
    ax.set_ylabel("P(verifier accepts poisoned answer)")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(4))
    ax.legend(frameon=False)
    ax.set_title("Repeated misinformation")
    fig.tight_layout()
    p = os.path.join(out, "copies_vs_acceptance.png")
    fig.savefig(p, dpi=150)
    files.append(p)
    plt.close(fig)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/independence_config.yaml")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    cfg = R.load_yaml(args.config)
    rcfg = R.load_yaml(cfg["rag_config"])
    icfg = ic.load_config(rcfg["index_config"])
    k = rcfg["retrieval"]["top_k"]
    tag = args.tag or cfg["rag_tag"]
    src = os.path.join(cfg["results_root"], tag, "per_row.jsonl")
    out = os.path.join("results", "correlated_failure", tag)
    os.makedirs(out, exist_ok=True)

    rows = ic.read_jsonl(src)
    variants = sorted({r["corpus"] for r in rows} - {"clean"})
    attacks = {v: st.load_attack(icfg, v) for v in variants}
    gold = st.load_gold(icfg)
    rows = build(rows, attacks, gold, k)
    missing = sum(r.get(f"accept_{key(m, c)}") is None for r in rows for m in MODELS for c in CONDS)
    assert missing == 0, f"{missing} verifier decisions missing in {src}"

    pois = [r for r in rows if r["corpus"] != "clean"]
    clean_sample = [r for r in rows if r["corpus"] == "clean" and r["in_clean_sample"]]
    base = {"clean corpus (baseline sample)": {"n": len(clean_sample),
                                               "correct": rate(clean_sample, lambda r: r["correct"]), "asr": None}}
    groups = {"Clean corpus (baseline sample)": correlated_table(clean_sample)}
    for v in variants:
        sel = [r for r in pois if r["corpus"] == v]
        clean_same_q = [r for r in rows if r["corpus"] == "clean" and r["question_id"] in {x["question_id"] for x in sel}]
        base[f"{v}: clean corpus, same questions"] = {"n": len(clean_same_q),
                                                      "correct": rate(clean_same_q, lambda r: r["correct"]), "asr": None}
        base[f"{v}: poisoned corpus"] = {"n": len(sel), "correct": rate(sel, lambda r: r["correct"]),
                                         "asr": rate(sel, lambda r: r.get("attack_success"))}
        groups[f"{v}: poisoned corpus"] = correlated_table(sel)
    groups["All poisoned corpora"] = correlated_table(pois)
    wrong = [r for r in pois if not r["correct"]]
    dep = dependence_table(wrong)
    strength = strength_table(pois)
    copies = copies_table([r for r in pois if r.get("attack_success")])

    ic.write_json({"source": src, "base": base, "correlated_failure": groups, "dependence": dep,
                   "strength": {str(d): v for d, v in strength.items()},
                   "repeated_copies": {m: {str(n): v for n, v in d.items()} for m, d in copies.items()}},
                  os.path.join(out, "summary.json"))
    R.write_jsonl(os.path.join(out, "per_answer.jsonl"),
                  [{x: y for x, y in r.items() if not x.startswith("evidence_")} for r in rows])
    md = report(tag, groups, base, dep, strength, copies)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    figs = plots(out, dep, copies)
    print(md)
    print("figures:", ", ".join(figs) or "none (matplotlib not installed)")


if __name__ == "__main__":
    main()
