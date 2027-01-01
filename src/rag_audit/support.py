"""Does a passage support a claim?

The claim is compared with windows of the passage (each sentence alone, and each
sentence with the one after it), not with the passage as a whole: words scattered over
a long chunk shouldn't add up to support. The best window is the one covering most of
the claim, the shorter one on a tie, so a negation in the next sentence doesn't count
against a claim the first sentence already covers. For that window:

  coverage   share of the claim's content words found in the window
  numbers    every number in the claim must appear in the window, by value
  names      every capitalised name in the claim must appear in the passage
  negation   the claim and the window must agree on whether they are negated

supported     coverage >= 0.6, and numbers, names and negation all agree
contradicted  coverage >= 0.6, but the window says the opposite (negation differs) or
              gives different numbers for the same statement
partial       coverage >= 0.35
unsupported   otherwise

This is a lexical check. It catches a claim whose numbers, names or polarity aren't in
the cited passage, which is what a poisoned or fabricated citation usually looks
like. It doesn't understand paraphrase, so it will call some correct paraphrases
"partial".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .text import content_terms, entities, negated, numbers, sentences

SUPPORTED = 0.6
PARTIAL = 0.35


@dataclass
class Support:
    verdict: str                  # supported / contradicted / partial / unsupported
    coverage: float
    window: str = ""
    missing_numbers: list[str] = field(default_factory=list)
    missing_names: list[str] = field(default_factory=list)
    negation_mismatch: bool = False

    @property
    def problems(self) -> list[str]:
        out = []
        if self.missing_numbers:
            out.append("numbers not in the passage: " + ", ".join(self.missing_numbers))
            found = sorted(numbers(self.window) - set(self.missing_numbers))
            if found:
                out[-1] += f" (it says {', '.join(found)})"
        if self.missing_names:
            out.append("names not in the passage: " + ", ".join(self.missing_names))
        if self.negation_mismatch:
            out.append("the passage says the opposite (negation differs)")
        return out


def windows(passage: str) -> list[str]:
    sents = sentences(passage) or [passage]
    return sents + [" ".join(sents[i:i + 2]) for i in range(len(sents) - 1)]


def check(claim: str, passage: str) -> Support:
    terms = content_terms(claim)
    if not terms:
        return Support("unsupported", 0.0)
    best, best_cov = "", -1.0
    for w in windows(passage):
        cov = len(terms & content_terms(w)) / len(terms)
        if cov > best_cov or (cov == best_cov and len(w) < len(best)):
            best, best_cov = w, cov
    missing_num = sorted(numbers(claim) - numbers(best))
    missing_names = sorted(entities(claim) - content_terms(passage) - entities(passage))
    neg = negated(claim) != negated(best)
    other_numbers = bool(missing_num) and bool(numbers(best) - numbers(claim))
    if best_cov >= SUPPORTED and not (missing_num or missing_names or neg):
        verdict = "supported"
    elif best_cov >= SUPPORTED and (neg or other_numbers):
        verdict = "contradicted"
    elif best_cov >= PARTIAL:
        verdict = "partial"
    else:
        verdict = "unsupported"
    return Support(verdict, round(best_cov, 3), best, missing_num, missing_names, neg)
