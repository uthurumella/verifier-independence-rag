"""Number-aware answer normalisation (an addition to the official HotpotQA scoring, not a replacement).

lenient_normalize(s) = official normalize_answer, then number words -> digits:
  one -> 1, twenty-five -> 25, a hundred -> 100, three thousand two hundred -> 3200,
  first / 1st -> 1, twenty-first -> 21. Everything that is not a number word is left exactly as the
  official normalisation leaves it, so non-numeric answers score the same under both.
"""
import re

UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i >= 2}
SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
       "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
       "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
       "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50, "sixtieth": 60, "seventieth": 70,
       "eightieth": 80, "ninetieth": 90, "hundredth": 100, "thousandth": 1000}
TENS_RE = "|".join(TENS)
ONES_RE = "|".join(list(UNITS)[1:10] + ["first", "second", "third", "fourth", "fifth", "sixth", "seventh",
                                         "eighth", "ninth"])
COMPOUND = re.compile(r"\b(%s)-(%s)\b" % (TENS_RE, ONES_RE))
DIGIT_ORD = re.compile(r"^(\d+)(st|nd|rd|th)$")


def _kind(t):
    if t in UNITS:
        return "unit"
    if t in TENS:
        return "tens"
    if t in SCALES:
        return "scale"
    if t in ORD:
        return "ord"
    return None


def words_to_digits(tokens):
    out, i, n = [], 0, len(tokens)
    while i < n:
        t = tokens[i]
        m = DIGIT_ORD.match(t)
        if m:
            out.append(m.group(1))
            i += 1
            continue
        k = _kind(t)
        if k is None:
            out.append(t)
            i += 1
            continue
        total, cur, last, j = 0, 0, None, i
        while j < n:
            t2 = tokens[j]
            k2 = _kind(t2)
            if t2 == "and" and last is not None and j + 1 < n and _kind(tokens[j + 1]) in ("unit", "tens", "ord"):
                j += 1
                continue
            if k2 is None:
                break
            if (last in ("unit", "ord") and k2 in ("unit", "tens", "ord")) or (last == "tens" and k2 == "tens"):
                break                                   # "one two": two separate numbers
            if k2 == "unit":
                cur += UNITS[t2]
            elif k2 == "tens":
                cur += TENS[t2]
            elif k2 == "ord":
                v = ORD[t2]
                if v >= 100:
                    cur = max(cur, 1) * v
                else:
                    cur += v
                last, j = "ord", j + 1
                break
            else:
                v = SCALES[t2]
                cur = max(cur, 1) * v
                if v >= 1000:
                    total += cur
                    cur = 0
            last, j = k2, j + 1
        out.append(str(total + cur))
        i = j
    return out


def make_lenient(official_normalize):
    def lenient_normalize(s):
        s = COMPOUND.sub(r"\1 \2", str(s).lower())
        return " ".join(words_to_digits(official_normalize(s).split()))
    return lenient_normalize
