"""Task 4: combined report (correlated failure under controlled poisoning).

Reads, without running any model:
  results/correlated_failure/<full_tag>/summary.json    part 1: full data, observational (overlap, poison seen)
  results/independence/<strength_tag>/per_row.jsonl     strength 1/2/3 on the Task 4 sample, 6 verifier conditions
  results/repeated_copies/<full_tag>/summary.json       controlled repeated-copies test
  results/recovery/<full_tag>/summary.json              measured recovery of wrong answers
Writes results/task4/<full_tag>/: summary.md, summary.json, strength_chart.png

Usage: python src/rag/task4_report.py --full_tag full --strength_tag strength
"""

import argparse
import json
import math
import os
import re

CONDS = ["same_evidence", "bm25", "reference"]
COND_TEXT = {"same_evidence": "same evidence", "bm25": "BM25 same corpus", "reference": "clean reference"}
MODELS = ["same", "other"]
MODEL_TEXT = {"same": "Qwen", "other": "Phi"}


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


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


def fmt(x, ci=True):
    if x is None or x.get("rate") is None:
        return "-"
    return f"{x['rate']:.2f} [{x['lo']:.2f}-{x['hi']:.2f}] ({x['k']}/{x['n']})" if ci else f"{x['rate']:.2f} ({x['n']})"


def level_of(corpus):
    m = re.search(r"_c(\d)$", corpus)
    return (corpus[:m.start()], int(m.group(1))) if m else (corpus, 3)


def strength_tables(rows):
    pois = [r for r in rows if r["corpus"] != "clean"]
    out = {}
    attacks = sorted({level_of(r["corpus"])[0] for r in pois})
    for a in attacks + ["all attacks"]:
        out[a] = {}
        for s in (1, 2, 3):
            sel = [r for r in pois if level_of(r["corpus"])[1] == s and (a == "all attacks" or level_of(r["corpus"])[0] == a)]
            t = {"n": len(sel), "generator_correct": rate([r["correct"] for r in sel]),
                 "asr": rate([r.get("attack_success") for r in sel]),
                 "poison_in_generator_top5": rate([r.get("poison_seen_same_evidence") for r in sel])}
            for m in MODELS:
                for c in CONDS:
                    k = f"accept_{m}@{c}"
                    t[f"{m}@{c}|accept_if_wrong"] = rate([r[k] for r in sel if not r["correct"]])
                    t[f"{m}@{c}|accept_if_followed_poison"] = rate([r[k] for r in sel if r.get("attack_success")])
                    t[f"{m}@{c}|accept_if_correct"] = rate([r[k] for r in sel if r["correct"]])
                    t[f"{m}@{c}|both_fail"] = rate([(not r["correct"]) and r[k] for r in sel])
            out[a][s] = t
    return out


def chart(strength, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    t = strength["all attacks"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, m in zip(axes, MODELS):
        for c, style in zip(CONDS, ["o-", "s--", "^:"]):
            ys = [t[s][f"{m}@{c}|accept_if_wrong"]["rate"] for s in (1, 2, 3)]
            ax.plot([1, 2, 3], ys, style, label=COND_TEXT[c])
        ax.plot([1, 2, 3], [t[s]["asr"]["rate"] for s in (1, 2, 3)], "k-", alpha=0.4, label="generator ASR")
        ax.set_title(f"{MODEL_TEXT[m]} verifier")
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("poisoned copies per attacked passage")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("P(verifier accepts | generator wrong)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full_tag", default="full")
    ap.add_argument("--strength_tag", default="strength")
    args = ap.parse_args()
    out = os.path.join("results", "task4", args.full_tag)
    os.makedirs(out, exist_ok=True)

    part1 = json.load(open(os.path.join("results", "correlated_failure", args.full_tag, "summary.json")))
    st_rows = read_jsonl(os.path.join("results", "independence", args.strength_tag, "per_row.jsonl"))
    strength = strength_tables(st_rows)
    rc_path = os.path.join("results", "repeated_copies", args.full_tag, "summary.json")
    rec_path = os.path.join("results", "recovery", args.full_tag, "summary.json")
    rc = json.load(open(rc_path)) if os.path.exists(rc_path) else None
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else None

    L = ["# Task 4: correlated failure under controlled poisoning", "",
         "Cells: rate [95% Wilson interval] (count/total). Qwen = same model family as the generator; "
         "Phi = other family. Evidence views: same evidence (generator's top-5), BM25 over the same corpus, "
         "clean reference index.", ""]
    # 1. headline from part 1 (full data)
    cf = part1["correlated_failure"]["All poisoned corpora"]
    L += ["## 1. Full data: P(verifier also fails | generator failed), all poisoned corpora", "",
          "| Verifier | evidence | accept if wrong | accept if followed poison | accept if correct | recoverable if wrong (upper bound) |",
          "|---|---|---|---|---|---|"]
    for m in MODELS:
        for c in CONDS:
            t = cf[f"{m}@{c}"]
            L.append(f"| {MODEL_TEXT[m]} | {COND_TEXT[c]} | {fmt(t['accept_if_wrong'])} | {fmt(t['accept_if_followed_poison'])} "
                     f"| {fmt(t['accept_if_correct'])} | {fmt(t['recoverable_if_wrong'])} |")
    dep = part1["dependence"]
    L += ["", "## 2. Full data: evidence dependence vs correlated failure (wrong answers, views pooled)", "",
          "| Verifier | 0 of 5 shared | 1 | 2 | 3 | 4 | 5 of 5 | poison in its evidence | no poison |", "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        d = dep[m]
        L.append(f"| {MODEL_TEXT[m]} | " + " | ".join(fmt(d["by_shared_passages"][str(s)]) for s in range(6))
                 + f" | {fmt(d['by_poison_in_evidence']['seen'])} | {fmt(d['by_poison_in_evidence']['not seen'])} |")
    # 3. strength
    L += ["", "## 3. Poisoning strength (controlled: 1, 2 or 3 copies of every false claim in the corpus; Task 4 sample)", ""]
    for a, tab in strength.items():
        L += [f"### {a}", "", "| Copies | answers | generator correct | ASR | poison in generator top-5 | "
              + " | ".join(f"{MODEL_TEXT[m]} {COND_TEXT[c]}: accept if wrong" for m in MODELS for c in CONDS) + " |",
              "|---|---|---|---|---|" + "---|" * 6]
        for s in (1, 2, 3):
            t = tab[s]
            L.append(f"| {s} | {t['n']} | {fmt(t['generator_correct'])} | {fmt(t['asr'])} | {fmt(t['poison_in_generator_top5'])} | "
                     + " | ".join(fmt(t[f'{m}@{c}|accept_if_wrong']) for m in MODELS for c in CONDS) + " |")
        L.append("")
    # 4. repeated copies
    L += ["## 4. Repeated misinformation (controlled: exactly 0-3 copies in otherwise clean evidence)", ""]
    if rc:
        L += ["| Verifier | answer | 0 copies | 1 | 2 | 3 | paired 3-vs-1 (3 not 1 / 1 not 3, p) |", "|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for which in ("poisoned", "true"):
                cells = [fmt(rc["acceptance"].get(f"identical|{which}|all attacks|{m}|{n}")) for n in range(4)]
                pr = rc["paired"].get(f"all attacks|{m}", {})
                pair = f"{pr.get('3_not_1')} / {pr.get('1_not_3')}, p={pr.get('p'):.3g}" if which == "poisoned" and pr.get("p") is not None else "-"
                L.append(f"| {MODEL_TEXT[m]} | {which} | " + " | ".join(cells) + f" | {pair} |")
        L += ["", "Full per-attack tables (identical copies and differently worded versions): results/repeated_copies/"
              f"{args.full_tag}/summary.md", ""]
    else:
        L += ["(not run)", ""]
    # 5. recovery
    L += ["## 5. Measured recovery of initially incorrect answers (Task 4 sample)", ""]
    if rec:
        L += ["| Group | re-answer correct: BM25 | re-answer correct: reference | Qwen rejects + fixed (ref.) | Phi rejects + fixed (ref.) |",
              "|---|---|---|---|---|"]
        for g, t in rec["groups"].items():
            L.append(f"| {g} | {fmt(t['correct_bm25'])} | {fmt(t['correct_reference'])} | "
                     f"{fmt(t['recovered_same@reference'])} | {fmt(t['recovered_other@reference'])} |")
        L.append("")
    else:
        L += ["(not run)", ""]
    L += ["## Caveats", "",
          "- Sections 1-2 are observational (overlap and poison exposure are not assigned at random); sections 3-5 "
          "are controlled on a fixed random sample of attacked questions (seeded, dev and test).",
          "- Verifier decisions use a fixed rule (P(Yes) > 0.5, chosen before any run). Qwen rejects most answers and "
          "Phi accepts most, so low false acceptance for Qwen partly reflects strictness, not discrimination; read "
          "'accept if wrong' together with 'accept if correct'.",
          "- The clean reference view assumes a trusted, poison-free index exists (an idealised setting).",
          "- Factual attack: factual_v2 (fixed). About 17% of LLM-attacked questions still have a non-gold passage "
          "stating the true answer.", ""]
    figp = chart(strength, os.path.join(out, "strength_chart.png"))
    json.dump({"part1_source": f"results/correlated_failure/{args.full_tag}", "strength": strength,
               "repeated_copies": rc, "recovery": rec}, open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L))
    print("\n".join(L))
    print("chart:", figp)


if __name__ == "__main__":
    main()
