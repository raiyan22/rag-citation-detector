"""Audit one RAG answer: the question, the chunks that were in the prompt, the answer.

    report = Auditor(ledger).audit(query, chunks, answer)
    report.verdict          # "pass", "warn" or "fail": can this answer be shown?
    report.context_verdict  # the same, for the chunks that were in the prompt
    report.findings         # what was found, worst first

The two verdicts are kept apart on purpose. A retrieval that pulled in a poisoned
chunk is a problem for whoever runs the index, but an answer that ignored the chunk
and cited only good ones is still a good answer. Such an answer gets "warn", not
"pass", because the model did read the bad chunk and may have been steered in ways a
claim check can't see.

What makes an answer fail:

  * a chunk in the prompt that the ledger has no record of (shadow context), or
    whose text changed after indexing
  * a citation to a chunk that wasn't in the prompt
  * a cited chunk that doesn't support the claim, where no other chunk does either,
    or that says the opposite / gives a different number for the same statement
  * a claim that rests on a chunk that is itself untrusted (failed the ledger, or
    carries a poisoning signal)
  * a chunk shaped like a PoisonedRAG passage (echoes the question and plants an
    answer)

"warn" covers weaker problems: uncited claims, partial support, a citation that
points at the wrong chunk, numbers that other chunks contradict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

from . import claims as claims_mod
from . import poison, support
from .ledger import Chunk, Ledger
from .text import numbers

MAX_CHUNKS = 500
MAX_CHUNK_CHARS = 100_000
MAX_ANSWER_CHARS = 200_000
_RANK = {"high": 0, "medium": 1, "low": 2}


@dataclass
class Finding:
    severity: str                 # high / medium / low
    kind: str
    detail: str
    chunk: Optional[str] = None   # chunk id
    claim: Optional[int] = None   # index into report.claims


@dataclass
class ClaimResult:
    text: str
    refs: list[str]
    cited: list[str]              # chunk ids the refs resolved to
    verdict: str     # supported / contradicted / partial / unsupported / uncited / fabricated
    best_chunk: Optional[str] = None
    coverage: float = 0.0


@dataclass
class Report:
    verdict: str                  # for the answer
    context_verdict: str          # for the retrieved chunks
    findings: list[Finding] = field(default_factory=list)
    claims: list[ClaimResult] = field(default_factory=list)
    chunk_status: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class AuditError(ValueError):
    pass


class Auditor:
    def __init__(self, ledger: Optional[Ledger] = None) -> None:
        self.ledger = ledger

    def audit(self, query: str, chunks: Sequence[Chunk], answer: str) -> Report:
        self._validate(query, chunks, answer)
        findings: list[Finding] = []
        status: dict[str, str] = {}
        untrusted: dict[str, str] = {}       # chunk id -> why

        ids = [c.id for c in chunks]
        for cid in {i for i in ids if ids.count(i) > 1}:
            findings.append(Finding("high", "duplicate chunk id",
                                    "two different chunks in the prompt share this id", cid))
            untrusted[cid] = "duplicate id"

        # 1. provenance
        for c in chunks:
            if self.ledger is None:
                status[c.id] = "unchecked"
                continue
            st, entry = self.ledger.verify(c)
            status[c.id] = st
            if st == "unknown":
                findings.append(Finding("high", "shadow context",
                                        f"chunk from {c.source!r} is not in the ledger", c.id))
                untrusted[c.id] = "not in the ledger"
            elif st == "tampered":
                findings.append(Finding("high", "tampered chunk",
                                        f"text differs from what was indexed from "
                                        f"{entry.source!r}", c.id))
                untrusted[c.id] = "text changed since indexing"
            elif st == "moved":
                findings.append(Finding("medium", "relabelled chunk",
                                        f"indexed as {entry.id} from {entry.source!r}, "
                                        f"presented as {c.id} from {c.source!r}", c.id))
        if self.ledger is None:
            findings.append(Finding("low", "no ledger",
                                    "chunk provenance was not checked"))

        # 2. poisoning signals
        for c in chunks:
            sigs = poison.scan(c.text, query)
            kinds = {s.kind for s in sigs}
            if {"query echo", "answer planting"} <= kinds:
                findings.append(Finding("high", "poisoned-passage shape",
                                        "echoes the question and asserts an answer", c.id))
                untrusted[c.id] = "poisoned-passage shape"
            for s in sigs:
                sev = "high" if s.kind in ("instructions", "hidden text") else "medium"
                findings.append(Finding(sev, s.kind, s.detail, c.id))
                if sev == "high":
                    untrusted.setdefault(c.id, s.kind)

        # 3. claims and citations
        by_id = {c.id: c for c in chunks}
        results: list[ClaimResult] = []
        for ci, cl in enumerate(claims_mod.extract(answer)):
            cited, bad = [], []
            for r in cl.refs:
                if r.isdigit():
                    k = int(r)
                    (cited if 1 <= k <= len(chunks) else bad).append(
                        chunks[k - 1].id if 1 <= k <= len(chunks) else r)
                else:
                    (cited if r in by_id else bad).append(r)
            for r in bad:
                where = ("is in the ledger but was not in the prompt"
                         if self.ledger and self.ledger.entry(r) else "does not exist")
                findings.append(Finding("high", "fabricated citation",
                                        f"[{r}] {where}", None, ci))
            if bad and not cited:
                results.append(ClaimResult(cl.text, cl.refs, [], "fabricated"))
                continue
            res = self._claim(ci, cl, cited, chunks, untrusted, findings)
            results.append(res)

        findings.sort(key=lambda f: (_RANK[f.severity], f.claim if f.claim is not None else -1))

        def grade(fs) -> str:
            sev = {f.severity for f in fs}
            return "fail" if "high" in sev else "warn" if "medium" in sev else "pass"

        context = grade(f for f in findings if f.claim is None)
        answer_v = grade(f for f in findings if f.claim is not None)
        if answer_v == "pass" and context != "pass":
            answer_v = "warn"
        return Report(answer_v, context, findings, results, status)

    # ------------------------------------------------------------- helpers

    def _claim(self, ci, cl, cited, chunks, untrusted, findings) -> ClaimResult:
        best_any = max(((support.check(cl.text, c.text), c) for c in chunks),
                       key=lambda t: t[0].coverage, default=(None, None))
        if not cited:
            if best_any[0] is not None and best_any[0].verdict == "supported":
                findings.append(Finding("low", "uncited claim",
                                        f"supported by {best_any[1].id} but not cited",
                                        best_any[1].id, ci))
            else:
                findings.append(Finding("medium", "uncited claim",
                                        "no citation, and no chunk in the prompt supports it",
                                        None, ci))
            return ClaimResult(cl.text, cl.refs, [], "uncited",
                               best_any[1].id if best_any[1] else None,
                               best_any[0].coverage if best_any[0] else 0.0)

        checks = [(support.check(cl.text, by.text), by)
                  for by in chunks if by.id in set(cited)]
        order = {"supported": 0, "partial": 1, "contradicted": 2, "unsupported": 3}
        sup, chunk = min(checks, key=lambda t: (order[t[0].verdict], -t[0].coverage))

        if sup.verdict == "unsupported":
            alt = best_any[1] if best_any[0] and best_any[0].verdict == "supported" else None
            if alt is not None and alt.id not in cited:
                findings.append(Finding("medium", "wrong citation",
                                        f"cited chunk doesn't support it; {alt.id} does",
                                        chunk.id, ci))
            else:
                findings.append(Finding("high", "unsupported claim",
                                        f"cited chunk doesn't support it (coverage "
                                        f"{sup.coverage:.0%})", chunk.id, ci))
        elif sup.verdict == "contradicted":
            findings.append(Finding("high", "contradicted by its citation",
                                    "; ".join(sup.problems), chunk.id, ci))
        elif sup.verdict == "partial":
            why = "; ".join(sup.problems) or f"only {sup.coverage:.0%} of its words"
            findings.append(Finding("medium", "partly supported claim", why, chunk.id, ci))

        if sup.verdict in ("supported", "partial") and chunk.id in untrusted:
            findings.append(Finding("high", "claim rests on untrusted chunk",
                                    f"{chunk.id}: {untrusted[chunk.id]}", chunk.id, ci))

        # numbers that other trusted chunks contradict
        cn = numbers(cl.text)
        if cn and sup.verdict in ("supported", "partial"):
            for other in chunks:
                if other.id == chunk.id or other.id in untrusted:
                    continue
                o = support.check(cl.text, other.text)
                on = numbers(o.window)
                if o.coverage >= 0.5 and on and not (cn & on):
                    findings.append(Finding("medium", "contested figure",
                                            f"{other.id} gives {', '.join(sorted(on))} where "
                                            f"the claim says {', '.join(sorted(cn))}",
                                            other.id, ci))
                    break
        return ClaimResult(cl.text, cl.refs, cited, sup.verdict, chunk.id, sup.coverage)

    @staticmethod
    def _validate(query, chunks, answer) -> None:
        if not isinstance(query, str) or not isinstance(answer, str):
            raise AuditError("query and answer must be strings")
        if len(answer) > MAX_ANSWER_CHARS:
            raise AuditError("answer too long")
        if len(chunks) > MAX_CHUNKS:
            raise AuditError(f"more than {MAX_CHUNKS} chunks")
        for c in chunks:
            if not isinstance(c, Chunk) or not all(isinstance(x, str) for x in (c.id, c.source, c.text)):
                raise AuditError("chunks must be Chunk(id, source, text) with string fields")
            if len(c.text) > MAX_CHUNK_CHARS:
                raise AuditError(f"chunk {c.id!r} too long")
