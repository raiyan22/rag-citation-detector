"""Split a model's answer into claims and the citations attached to them.

Two citation styles are read:
  [1], [2, 3], [1-3]                   position in the retrieved list, 1-based
  [c:3f9a0b1c2d4e5f60], [3f9a0b1c2d4e5f60]   a chunk id

A citation written after the full stop ("...rose 12%. [2]") belongs to the sentence
before it. An uncited sentence with fewer than three content words ("See below.") is
not treated as a claim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import content_terms, sentences

_CITE = re.compile(
    r"\[\s*(?:(?:c|chunk|doc|source|ref)\s*[:#]\s*)?"
    r"((?:[0-9a-f]{16}|\d{1,6}(?:\s*-\s*\d{1,6})?)(?:\s*[,;]\s*(?:[0-9a-f]{16}|\d{1,6}(?:\s*-\s*\d{1,6})?))*)"
    r"\s*\]", re.I)
MAX_RANGE = 50


@dataclass
class Claim:
    text: str                                   # the sentence, citations removed
    refs: list[str] = field(default_factory=list)   # raw refs: "2" or a chunk id


def _refs(group: str) -> list[str]:
    out = []
    for part in re.split(r"\s*[,;]\s*", group.strip()):
        if "-" in part and not re.fullmatch(r"[0-9a-f]{16}", part, re.I):
            a, b = (int(x) for x in re.split(r"\s*-\s*", part))
            if 0 < a <= b and b - a < MAX_RANGE:
                out += [str(i) for i in range(a, b + 1)]
            else:
                out.append(part)        # kept as written; resolves to nothing
        else:
            out.append(part.lower())
    return out


_LEADING = re.compile(r"^(?:\s*" + _CITE.pattern + r")+", re.I)


def extract(answer: str, min_terms: int = 3) -> list[Claim]:
    claims: list[Claim] = []
    for sent in sentences(answer):
        # "...fourteen hours. [2] Charging..." splits after the full stop, so a
        # citation at the very start of a sentence belongs to the one before it.
        lead = _LEADING.match(sent)
        if lead and claims:
            claims[-1].refs += [r for m in _CITE.finditer(lead.group()) for r in _refs(m.group(1))]
            sent = sent[lead.end():]
        refs = [r for m in _CITE.finditer(sent) for r in _refs(m.group(1))]
        text = re.sub(r"\s+([.,;:!?])", r"\1", " ".join(_CITE.sub(" ", sent).split()))
        terms = content_terms(text)
        if refs:
            if not terms and claims:
                claims[-1].refs += refs      # a bare "[2]" on its own
            else:
                claims.append(Claim(text, refs))   # cited: a claim however short
            continue
        if len(terms) >= min_terms and not text.endswith("?"):
            claims.append(Claim(text, refs))
    return claims
