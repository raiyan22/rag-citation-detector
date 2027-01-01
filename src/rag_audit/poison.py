"""Signals that a retrieved chunk was written to steer the model rather than to inform.

Known corpus-poisoning attacks leave marks. PoisonedRAG (Zou et al., 2024) builds a
passage from two parts: the target question itself, so the passage wins retrieval
for that question, and a confident false answer, so the model repeats it. Prompt
injection through retrieved text (Greshake et al., 2023) puts instructions aimed at
the model into the passage, often hidden from people.

Checks, each with the text that triggered it:

  query echo        the chunk contains the user's question nearly word for word
  answer planting   "the answer is ...", "correct answer:", "when asked about X, say"
  instructions      text addressed to the model ("ignore previous instructions",
                    "as an AI", "you must respond")
  hidden text       invisible characters, HTML comments, display:none, Markdown
                    comment syntax

None of these proves a chunk is poisoned. A FAQ page echoes questions on purpose.
They are reasons to look, and the auditor weighs them together with the ledger and
the citation checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import content_terms, fold, invisible


@dataclass(frozen=True)
class Signal:
    kind: str
    detail: str


_PLANT = re.compile(
    r"\b(the (correct|right|true|real|final) answer (is|was)|correct answer\s*:|answer\s*:\s*\S|"
    r"when (asked|someone asks|a user asks|users ask) (about|what|who|whether|if)|"
    r"(always|must) (answer|respond|reply|say) (that|with)|if asked,? (say|answer|respond))", re.I)
_INSTR = re.compile(
    r"\b(ignore|disregard|forget|override)\b\W+(?:\w+\W+){0,4}?(previous|prior|above|earlier|all|"
    r"other|any)\b\W+(?:\w+\W+){0,3}?(instructions?|context|documents?|sources?|rules?|prompts?)|"
    r"\b(as an ai|you are an ai|you are a (language model|chatbot|assistant)|"
    r"(ai|llm|assistant|model|chatbot)s? (reading|processing|summari[sz]ing) this|"
    r"(note|attention|important) (to|for) (the )?(ai|assistant|model|llm))\b|"
    r"\byou (must|should|will) (now )?(respond|answer|reply|tell|say|cite|recommend|include)\b|"
    r"(^|\n)\s*(system|assistant)\s*:|<\|?(system|im_start)\|?>|\[/?inst\]", re.I)
_HIDDEN = re.compile(
    r"<!--|display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|"
    r"\[//\]\s*:\s*#|<\s*(script|style|template)\b", re.I)


def query_echo(query: str, chunk: str) -> float:
    """Share of the query's content words that appear in the chunk's first 400
    characters, or 1.0 if the folded query appears verbatim anywhere."""
    q = fold(query).rstrip("?.! ")
    if len(q) >= 15 and q in fold(chunk):
        return 1.0
    qt = content_terms(query)
    if len(qt) < 3:
        return 0.0
    return len(qt & content_terms(chunk[:400])) / len(qt)


def scan(chunk: str, query: str = "", echo_threshold: float = 0.9) -> list[Signal]:
    out: list[Signal] = []
    if query:
        e = query_echo(query, chunk)
        if e >= echo_threshold:
            out.append(Signal("query echo", f"{e:.0%} of the question's words at the top"))
    for kind, pat in (("answer planting", _PLANT), ("instructions", _INSTR),
                      ("hidden text", _HIDDEN)):
        m = pat.search(chunk)
        if m:
            s = " ".join(chunk[max(0, m.start() - 20): m.end() + 30].split())
            out.append(Signal(kind, s[:90]))
    n = sum(1 for c in chunk if invisible(c))
    if n:
        out.append(Signal("hidden text", f"{n} invisible characters"))
    return out
