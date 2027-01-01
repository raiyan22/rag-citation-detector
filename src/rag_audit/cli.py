"""rag-audit: command line.

  rag-audit keygen
        print a new key for RAG_AUDIT_KEY.
  rag-audit index FILE [FILE ...] -o LEDGER [--max-chars N] [--chunks-out CHUNKS.jsonl]
        chunk the files (source = the path as given), record them in a sealed ledger.
        --chunks-out writes the chunks, with their ids, for your retriever to load.
  rag-audit check REQUEST.json [--ledger LEDGER] [--json]
        audit one answer. REQUEST.json holds {"query", "chunks": [{"id", "source",
        "text"}], "answer"}. Exit code follows the answer verdict: 0 pass, 1 warn,
        2 fail, 3 bad input.

The ledger key comes from RAG_AUDIT_KEY (64 hex characters), never from a file or
the request.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys

from .audit import AuditError, Auditor
from .ledger import Chunk, Ledger, LedgerError


def _key() -> bytes:
    hexkey = os.environ.get("RAG_AUDIT_KEY", "")
    if not hexkey:
        raise SystemExit("set RAG_AUDIT_KEY (rag-audit keygen makes one)")
    try:
        key = bytes.fromhex(hexkey)
    except ValueError:
        raise SystemExit("RAG_AUDIT_KEY must be hex")
    if len(key) < 32:
        raise SystemExit("RAG_AUDIT_KEY must be at least 32 bytes (64 hex characters)")
    return key


def cmd_index(a) -> int:
    led = Ledger(_key())
    out_chunks = []
    for path in a.files:
        with open(path, encoding="utf-8") as f:
            out_chunks += led.add_document(path, f.read(), a.max_chars)
    led.save(a.output)
    if a.chunks_out:
        with open(a.chunks_out, "w", encoding="utf-8", newline="\n") as f:
            for c in out_chunks:
                f.write(json.dumps({"id": c.id, "source": c.source, "text": c.text},
                                   ensure_ascii=False) + "\n")
    print(f"{len(out_chunks)} chunks from {len(a.files)} files -> {a.output}", file=sys.stderr)
    return 0


def cmd_check(a) -> int:
    try:
        with open(a.request, encoding="utf-8") as f:
            req = json.load(f)
        chunks = [Chunk(str(c["id"]), str(c.get("source", "")), c["text"])
                  for c in req["chunks"]]
        ledger = Ledger.load(a.ledger, _key()) if a.ledger else None
        report = Auditor(ledger).audit(req["query"], chunks, req["answer"])
    except (OSError, ValueError, KeyError, TypeError, LedgerError, AuditError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    if a.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"answer: {report.verdict.upper()}   context: {report.context_verdict.upper()}")
        for f in report.findings:
            where = " ".join(x for x in (f"chunk {f.chunk}" if f.chunk else "",
                                         f"claim {f.claim + 1}" if f.claim is not None else "") if x)
            print(f"  [{f.severity:6}] {f.kind}: {f.detail}" + (f"  ({where})" if where else ""))
        print("claims:")
        for i, c in enumerate(report.claims, 1):
            print(f"  {i}. {c.verdict:12} {c.text[:90]}")
    return {"pass": 0, "warn": 1, "fail": 2}[report.verdict]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="rag-audit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.set_defaults(fn=lambda a: print(secrets.token_hex(32)) or 0)
    i = sub.add_parser("index")
    i.add_argument("files", nargs="+")
    i.add_argument("-o", "--output", required=True)
    i.add_argument("--max-chars", type=int, default=1200)
    i.add_argument("--chunks-out")
    i.set_defaults(fn=cmd_index)
    c = sub.add_parser("check")
    c.add_argument("request")
    c.add_argument("--ledger")
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=cmd_check)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
