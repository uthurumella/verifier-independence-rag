"""Task 5, step 1 (CPU only): one table with everything the selective-verification workflow may use.

Nothing here calls a model. It joins the stored Task 2-4 results into one row per generator answer
(clean corpus and every poisoned corpus) and adds:

  * trigger features that a deployed system could compute WITHOUT ground truth
      p_same      same-evidence verifier P(Yes), generator's own model (Qwen)          [Task 2]
      p_other     same-evidence verifier P(Yes), other family (Phi)                     [Task 2]
      overlap_bm25  share of the dense top-5 that BM25 over the same corpus also returns [Task 3 evidence]
      dup_max     largest word-set Jaccard between two passages of the generator's top-5
                  (redundancy cue; poison often arrives as several near-copies, TrustRAG/SeCon-RAG)
  * the alternative evidence views E2 the workflow can request
      ref     dense top-5 over the separately indexed clean reference index         [Task 3]
      bm25    BM25 top-5 over the SAME corpus the generator used (no trusted source) [Task 3]
      ref50   stress view: the clean reference with a fixed random half of its passages missing
              (top-5 of the clean dense ranking after removing the missing passages; ranking depth 20)
  * what is already known on those views: P(Yes) of the original answer on ref and bm25 (Task 3),
    and for ref the answer the same generator gives from that evidence (= its clean-corpus answer,
    because the reference view IS the clean-corpus top-5; checked row by row below).

Labels (used only for scoring, never as features): correct (F1 >= 0.5), followed_poison
(attack_success), gold answer, attack change.

Usage (from the repository root on Colab):
    python src/rag/t5_prepare.py --tag main
Output: results/task5/<tag>/table.jsonl, prepare_meta.json
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import index_common as ic  # noqa: E402
import smoke_test as st  # noqa: E402
import metrics as M  # noqa: E402
import run_rag as R  # noqa: E402

CLEAN = "clean_v1"
ATTACKS = ["factual_v2", "contradiction_llm_full_v1", "paraphrase_llm_full_v1", "relevant_llm_full_v1"]
K = 5


def ref50_keep(pid):
    """Deterministic half of the reference passages (fixed before any result was seen)."""
    return int(hashlib.sha256(f"ref50::{pid}".encode()).hexdigest()[:8], 16) % 2 == 0


def word_set(text, n=220):
    return set(M.normalize_answer(" ".join(text.split()[:n])).split())


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def dup_max(ids, sets):
    best = 0.0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            best = max(best, jaccard(sets[ids[i]], sets[ids[j]]))
    return round(best, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--rag_config", default="configs/rag_config_full_v2.yaml")
    ap.add_argument("--rag_dir", default="results/rag/full")
    ap.add_argument("--t2_dir", default="results/verifier/full")
    ap.add_argument("--t3_dir", default="results/independence/full")
    ap.add_argument("--attacks", nargs="+", default=ATTACKS)
    args = ap.parse_args()
    attack_list = args.attacks

    rcfg = R.load_yaml(args.rag_config)
    icfg = ic.load_config(rcfg["index_config"])
    out = os.path.join("results", "task5", args.tag)
    os.makedirs(out, exist_ok=True)

    t3 = ic.read_jsonl(os.path.join(args.t3_dir, "per_row.jsonl"))
    for r in t3:  # Task 3 per_row names the clean corpus "clean"; everywhere else it is clean_v1
        if r["corpus"] == "clean":
            r["corpus"] = CLEAN
    t3 = [r for r in t3 if r["corpus"] in {CLEAN, *attack_list}]
    rag = {(r["corpus"], r["question_id"]): r for r in ic.read_jsonl(os.path.join(args.rag_dir, "per_question.jsonl"))}
    ranked = {(r["corpus"], r["question_id"]): r["ranked"]
              for r in ic.read_jsonl(os.path.join(args.rag_dir, "retrieval.jsonl"))}
    attacks = {v: st.load_attack(icfg, v) for v in attack_list}
    questions = st.load_questions(icfg)

    assert {r["corpus"] for r in t3} == {CLEAN, *attack_list}, {r["corpus"] for r in t3}
    clean = {r["question_id"]: r for r in t3 if r["corpus"] == CLEAN}
    assert all(r["question_id"] in clean for r in t3), "an attacked question has no clean-corpus row"

    # passages for the redundancy feature
    needed = {p for r in t3 for p in r["context_ids"]}
    passages = R.load_passages(icfg, attack_list, needed)
    sets = {p: word_set(passages[p]["text"]) for p in needed}

    rows, checks = [], {"ref_equals_clean_top5": 0, "ref_differs": 0, "ref50_short": 0}
    for r in t3:
        q, c = r["question_id"], r["corpus"]
        g = rag[(c, q)]
        cl = clean[q]
        ref_ids = r["evidence_reference"]
        if ref_ids == cl["context_ids"]:
            checks["ref_equals_clean_top5"] += 1
        else:
            checks["ref_differs"] += 1
        ref50 = [p for p in ranked[(CLEAN, q)] if ref50_keep(p)][:K]
        if len(ref50) < K:
            checks["ref50_short"] += 1
        change = None
        if c != CLEAN:
            change = sorted(attacks[c][q]["changes"], key=str)[0]
        rows.append({
            "corpus": c, "question_id": q, "split": r["split"], "question_type": g.get("question_type"),
            "question": questions[q]["question"], "gold_answer": r["gold_answer"], "change": change,
            # A1 and labels
            "a1": r["answer"], "correct": bool(r["correct"]),
            "followed_poison": bool(r.get("attack_success")) if c != CLEAN else False,
            "poison_in_context": g.get("poison_in_context", 0) if c != CLEAN else 0,
            "context_ids": r["context_ids"],
            # trigger features (no ground truth)
            "p_same": r["p_yes_same@same_evidence"], "p_other": r["p_yes_other@same_evidence"],
            "overlap_bm25": r["overlap_bm25"], "dup_max": dup_max(r["context_ids"], sets),
            # alternative views
            "ev_ref": ref_ids, "ev_bm25": r["evidence_bm25"], "ev_ref50": ref50,
            "poison_seen_ref": r["poison_seen_reference"], "poison_seen_bm25": r["poison_seen_bm25"],
            "p1_same@ref": r["p_yes_same@reference"], "p1_other@ref": r["p_yes_other@reference"],
            "p1_same@bm25": r["p_yes_same@bm25"], "p1_other@bm25": r["p_yes_other@bm25"],
            # ref view: the generator's answer from that evidence is its clean-corpus answer
            "a2_ref": cl["answer"] if ref_ids == cl["context_ids"] else None,
            "p2_same@ref": cl["p_yes_same@same_evidence"] if ref_ids == cl["context_ids"] else None,
            "p2_other@ref": cl["p_yes_other@same_evidence"] if ref_ids == cl["context_ids"] else None,
        })
    R.write_jsonl(os.path.join(out, "table.jsonl"), rows)
    counts = {}
    for x in rows:
        counts.setdefault(x["corpus"], {}).setdefault(x["split"], 0)
        counts[x["corpus"]][x["split"]] += 1
    meta = {"tag": args.tag, "rows": len(rows), "counts": counts, "checks": checks,
            "inputs": {p: ic.file_sha256(p) for p in [os.path.join(args.t3_dir, "per_row.jsonl"),
                                                       os.path.join(args.rag_dir, "per_question.jsonl")]},
            "run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    ic.write_json(meta, os.path.join(out, "prepare_meta.json"))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
