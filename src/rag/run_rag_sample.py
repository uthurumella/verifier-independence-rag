"""Task 4: run_rag.py restricted to the fixed Task 4 question sample.

Identical to src/rag/run_rag.py (same retrieval, prompt, generator and scoring; same run lock), except
that each poisoned corpus answers only the sampled questions of its attack, and the clean corpus answers
the union of those questions. A strength corpus <attack>_c<s> uses the sample of <attack>.

Usage:
    TASK4_SAMPLE=data/processed/task4_sample/sample.json \
    python src/rag/run_rag_sample.py --config configs/rag_config_strength.yaml --tag strength
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_rag as R  # noqa: E402

SAMPLE = json.load(open(os.environ.get("TASK4_SAMPLE", "data/processed/task4_sample/sample.json")))["questions"]
_original = R.select_questions


def base_variant(v):
    return re.sub(r"_c\d+$", "", v)


def select_questions(rcfg, icfg, variants, questions, split_of, attacks, limit):
    jobs, _ = _original(rcfg, icfg, variants, questions, split_of, attacks, limit)
    union = set()
    for v in variants:
        keep = set(SAMPLE[base_variant(v)])
        jobs[v] = sorted(q for q in jobs[v] if q in keep)
        assert len(jobs[v]) == len(keep), f"{v}: {len(keep) - len(jobs[v])} sampled questions not attacked"
        union |= set(jobs[v])
    jobs[icfg["clean_variant"]] = sorted(union)
    return jobs, sorted(union)


R.select_questions = select_questions

if __name__ == "__main__":
    R.main()
