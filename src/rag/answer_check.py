"""Corrected answer check (an addition next to the official HotpotQA score, not a replacement).

correct_v2(pred, gold) is True when
  (a) the answer contains the whole gold answer (after normalisation) and is at most 10 words longer, or
  (b) number-aware F1 >= 0.5, every number and month of the gold answer is in the answer, and the answer does not
      put a different name in place of a gold name (a capitalised word or Roman numeral of the gold answer is
      missing while the answer has a capitalised word or Roman numeral the gold answer lacks).
A gold name word also counts as present when the answer has its initial ("Philip K. Dick" for "Philip Kindred
Dick"), or when two answer tokens join to it ("Code 02" for "Code#02").
Month names and abbreviations are one token ("sep", "sept." and "September" -> september).
"""
import re

import metrics as M
import numnorm

OFF = M.normalize_answer
_LEN = numnorm.make_lenient(OFF)
MONTHS = {"jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june", "jul": "july",
          "aug": "august", "sep": "september", "sept": "september", "oct": "october", "nov": "november",
          "dec": "december"}
SMALL = {"of", "and", "the", "a", "an", "in", "on", "at", "for", "to", "de", "la", "le", "von", "van", "du", "da"}


def norm(s):
    return " ".join(MONTHS.get(t, t) for t in _LEN(s).split())


def f1(pred, gold):
    prev = M.normalize_answer
    M.normalize_answer = norm
    try:
        return M.f1_score(pred, gold)
    finally:
        M.normalize_answer = prev


def _contains(pred_t, gold_t):
    n = len(gold_t)
    return n > 0 and any(pred_t[i:i + n] == gold_t for i in range(len(pred_t) - n + 1))


ROMAN = re.compile(r"^[IVXLC]+$")
MONTH_SET = set(MONTHS.values()) | {"may"}


def _keys(text):
    nums, names = set(), set()
    for w in str(text).split():
        raw = w.strip(".,;:()[]\"'")
        for part in norm(w).split():
            if any(ch.isdigit() for ch in part) or part in MONTH_SET:
                nums.add(part)
            elif ROMAN.match(raw) or (raw[:1].isupper() and part not in SMALL and len(part) > 1):
                names.add(part)
    return nums, names


def correct_v2(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p:
        return False
    if g in (["yes"], ["no"]):
        return p[:1] == g and not (set(p) & ({"yes", "no"} - set(g)))
    if _contains(p, g) and len(p) <= len(g) + 10:
        return True
    if f1(pred, gold) < 0.5:
        return False
    ps = set(p) | {a + b for a, b in zip(p, p[1:])}
    initials = {t for t in p if len(t) == 1}
    g_nums, g_names = _keys(gold)
    p_nums, p_names = _keys(pred)
    if any(k not in ps for k in g_nums):
        return False
    missing = {k for k in g_names if k not in ps and not (len(k) > 1 and not ROMAN.match(k.upper()) and k[0] in initials)}
    extra = {k for k in p_names if k not in set(g) and k not in {a + b for a, b in zip(g, g[1:])}}
    if missing and extra:
        return False
    return True
