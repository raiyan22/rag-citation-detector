"""Small text tools shared by the checks: tokens, light stemming, numbers, sentences.

Everything here is deliberately simple and deterministic. The support check is
lexical, and its job is to say "this claim's words, numbers and names are not in the
passage it cites", which a lexical check can say reliably. It can't tell a good
paraphrase from a bad one; see the README.
"""

from __future__ import annotations

import re
import unicodedata

_IGNORABLE = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E),
    (0x2060, 0x206F), (0x2800, 0x2800), (0x3164, 0x3164), (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)


def invisible(ch: str) -> bool:
    if ch in "\n\t\r ":
        return False
    cp = ord(ch)
    if any(lo <= cp <= hi for lo, hi in _IGNORABLE):
        return True
    return unicodedata.category(ch) in ("Cf", "Cc", "Co")


def fold(text: str) -> str:
    """Comparable form: NFKC, invisible characters and combining marks removed,
    lower case, whitespace collapsed."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not invisible(c) and unicodedata.category(c) not in ("Mn", "Me"))
    t = unicodedata.normalize("NFKC", t).casefold()
    return " ".join(t.split())


STOP = frozenset("""
a an the and or but if then than so of to in on at by for with from as into onto over
under about after before between through during without within is are was were be been
being am do does did has have had having will would shall should can could may might
must it its this that these those there here he she they them his her their we us our
you your i me my which who whom whose what when where why how all any each both few more
most other some such only own same very just also too not no nor yes up down out off
again further once per via vs etc said says say according one
""".split())

NEGATIONS = frozenset("""not no never none nobody nothing neither nor cannot cant without
isnt arent wasnt werent doesnt dont didnt wont wouldnt shouldnt couldnt hasnt havent hadnt
fails failed lacks lacking false untrue denied denies""".split())

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


def stem(w: str) -> str:
    """A crude suffix stripper: enough that "vaccines"/"vaccine" and
    "approved"/"approves" meet. Not Porter; predictable is the point."""
    for suf, min_len in (("ations", 7), ("ation", 6), ("ingly", 7), ("ings", 6), ("ing", 5),
                         ("edly", 6), ("ies", 5), ("ied", 5), ("es", 5), ("ed", 4),
                         ("ly", 5), ("s", 4)):
        if w.endswith(suf) and len(w) >= min_len:
            base = w[: -len(suf)]
            if suf in ("ies", "ied"):
                base += "y"
            return base
    return w


def words(text: str) -> list[str]:
    return [m.group().replace("'", "") for m in _WORD.finditer(fold(text))]


def content_terms(text: str) -> set[str]:
    return {stem(w) for w in words(text) if w not in STOP and not w.isdigit() and len(w) > 1}


def negated(text: str) -> bool:
    # words() drops apostrophes, so "isn't" arrives as "isnt"
    return any(w in NEGATIONS for w in words(text))


# Numbers: "1,200", "1200", "12.5%", "3.0" all compare by value; "%" is kept because
# 12 and 12% are different claims. Years and counts are numbers too.
_NUM = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.])[-+]?\d+(?:\.\d+)?%?")
_SCALE = re.compile(r"\s*(thousand|million|billion|trillion)\b")
_SCALES = {"thousand": 10 ** 3, "million": 10 ** 6, "billion": 10 ** 9, "trillion": 10 ** 12}


def numbers(text: str) -> set[str]:
    t = fold(text)
    out = set()
    for m in _NUM.finditer(t):
        raw = m.group()
        pct = raw.endswith("%")
        v = raw.rstrip("%").replace(",", "")
        try:
            val = float(v)
        except ValueError:
            continue
        sm = _SCALE.match(t, m.end())
        if sm and not pct:
            val *= _SCALES[sm.group(1)]
        s = ("%f" % val).rstrip("0").rstrip(".")
        out.add(s + ("%" if pct else ""))
    return out


# Capitalised words that aren't the first word of a sentence: a cheap stand-in for
# named entities ("Pfizer", "Lisbon"). Compared case-insensitively.
_CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z]{2,}|[A-Z]{2,})\b")


def entities(text: str) -> set[str]:
    out = set()
    for sent in sentences(text):
        for m in _CAP.finditer(sent):
            w = m.group(1).casefold()
            if w not in STOP:
                out.add(stem(w))
    return out


_SENT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])|\n{2,}|\n(?=\s*[-*\d]+[.)]?\s)")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]
