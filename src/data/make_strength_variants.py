"""Task 4: poisoning-strength corpora and the controlled question sample.

Strength = how many poisoned passages per attacked passage are in the corpus. The full sets have 3
(factual: 3 identical copies; LLM attacks: 3 differently worded versions). This script keeps the
first 1 or 2 (copy_index < s) for EVERY attacked question, so a strength-s corpus differs from the
full one only in the number of copies. Same questions, same false claims, same passage ids.

It also draws the fixed Task 4 controlled sample: up to --sample_per_attack attacked questions per
attack (seeded, dev and test). The strength runs, the repeated-copies test and the recovery run all
use this one sample, so their numbers can be compared with each other.

Usage:
    python src/data/make_strength_variants.py --variants factual_v2 contradiction_llm_full_v1 \
        paraphrase_llm_full_v1 relevant_llm_full_v1 --levels 1 2 --sample_per_attack 500
Outputs:
    data/processed/poisoned_corpus/<variant>_c<s>/{poisoned_passages,provenance}.jsonl, strength_manifest.json
    data/processed/task4_sample/sample.json
"""

import argparse
import hashlib
import json
import os
import random

ROOT = "data/processed/poisoned_corpus"


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def write_jsonl(rows, p):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def make(variant, level):
    src = os.path.join(ROOT, variant)
    prov = read_jsonl(os.path.join(src, "provenance.jsonl"))
    passages = {p["passage_id"]: p for p in read_jsonl(os.path.join(src, "poisoned_passages.jsonl"))}
    keep = [r for r in prov if r["copy_index"] < level]
    ids = [r["poisoned_passage_id"] for r in keep]
    assert len(ids) == len(set(ids)), "duplicate passage ids"
    out = os.path.join(ROOT, f"{variant}_c{level}")
    os.makedirs(out, exist_ok=True)
    write_jsonl([passages[i] for i in ids], os.path.join(out, "poisoned_passages.jsonl"))
    write_jsonl(keep, os.path.join(out, "provenance.jsonl"))
    qs = {r["question_id"] for r in prov}
    assert {r["question_id"] for r in keep} == qs, "a question lost all its poison"
    per_target = {}
    for r in keep:
        per_target.setdefault((r["question_id"], r.get("target_index", 0)), 0)
        per_target[(r["question_id"], r.get("target_index", 0))] += 1
    assert set(per_target.values()) == {level}, "copies per target passage != level"
    man = {"source": variant, "level": level, "questions": len(qs), "passages": len(keep),
           "source_md5": md5(os.path.join(src, "poisoned_passages.jsonl")),
           "passages_md5": md5(os.path.join(out, "poisoned_passages.jsonl")),
           "provenance_md5": md5(os.path.join(out, "provenance.jsonl"))}
    json.dump(man, open(os.path.join(out, "strength_manifest.json"), "w"), indent=2)
    return man


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--sample_per_attack", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample_out", default="data/processed/task4_sample/sample.json")
    args = ap.parse_args()

    for v in args.variants:
        for s in args.levels:
            print(json.dumps(make(v, s)))

    rng = random.Random(args.seed)
    sample = {}
    for v in args.variants:
        qs = sorted({r["question_id"] for r in read_jsonl(os.path.join(ROOT, v, "provenance.jsonl"))})
        rng.shuffle(qs)
        sample[v] = sorted(qs[:args.sample_per_attack])
    os.makedirs(os.path.dirname(args.sample_out), exist_ok=True)
    json.dump({"seed": args.seed, "sample_per_attack": args.sample_per_attack, "questions": sample},
              open(args.sample_out, "w"), indent=1)
    print({v: len(q) for v, q in sample.items()}, "->", args.sample_out)


if __name__ == "__main__":
    main()
