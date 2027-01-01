"""The chunk ledger: a record, made at indexing time, of every chunk the corpus holds.

Each entry stores the chunk id, its source, its position in the source and the
SHA-256 of its exact UTF-8 bytes, sealed with HMAC-SHA256. The id is derived from
the content hash, so a chunk can't keep its id and change its text.

At answer time, every chunk that was put in front of the model is looked up:

  ok         id known, hash matches, source matches
  tampered   id known, but the text is not what was indexed
  moved      text matches, but it claims a different source
  unknown    nothing like it was ever indexed: shadow context, i.e. text that
             reached the prompt without going through the index

The hash is over the raw text, not a normalised form. Adding a zero-width space or
swapping a Latin "a" for a Cyrillic one changes what the model reads, so it must
change the hash too.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

ID_RE = re.compile(r"[0-9a-f]{16}")
MAX_SOURCE = 500


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str


@dataclass(frozen=True)
class Entry:
    id: str
    source: str
    position: int
    sha256: str
    length: int
    mac: str = ""

    def body(self) -> bytes:
        d = {k: v for k, v in asdict(self).items() if k != "mac"}
        return json.dumps(d, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_id(source: str, position: int, text: str) -> str:
    """16 hex chars of SHA-256 over source, position and text. Two identical
    paragraphs in different places get different ids, so a citation points at one
    place."""
    h = hashlib.sha256()
    for part in (source, str(position), text):
        b = part.encode("utf-8")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()[:16]


def split_paragraphs(text: str, max_chars: int = 1200) -> list[str]:
    """Paragraph chunks, packed up to max_chars. A paragraph longer than that is cut
    at sentence ends, or hard-cut if it has none."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: list[str] = []
    cur = ""
    for p in paras:
        pieces = [p]
        if len(p) > max_chars:
            pieces, buf = [], ""
            for s in re.split(r"(?<=[.!?])\s+", p):
                while len(s) > max_chars:
                    pieces.append(s[:max_chars])
                    s = s[max_chars:]
                if buf and len(buf) + 1 + len(s) > max_chars:
                    pieces.append(buf)
                    buf = s
                else:
                    buf = f"{buf} {s}".strip()
            if buf:
                pieces.append(buf)
        for piece in pieces:
            if cur and len(cur) + 2 + len(piece) > max_chars:
                out.append(cur)
                cur = piece
            else:
                cur = f"{cur}\n\n{piece}" if cur else piece
    if cur:
        out.append(cur)
    return out


class LedgerError(Exception):
    pass


class Ledger:
    def __init__(self, key: bytes) -> None:
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValueError("ledger key must be at least 32 bytes")
        self._key = key
        self._by_id: dict[str, Entry] = {}
        self._by_hash: dict[str, list[Entry]] = {}

    def __len__(self) -> int:
        return len(self._by_id)

    def _mac(self, e: Entry) -> str:
        return hmac.new(self._key, e.body(), hashlib.sha256).hexdigest()

    def _put(self, e: Entry) -> None:
        if e.id in self._by_id:
            raise LedgerError(f"duplicate chunk id {e.id}")
        self._by_id[e.id] = e
        self._by_hash.setdefault(e.sha256, []).append(e)

    def add_document(self, source: str, text: str, max_chars: int = 1200) -> list[Chunk]:
        if not source or len(source) > MAX_SOURCE:
            raise LedgerError("source must be 1-500 characters")
        if any(e.source == source for e in self._by_id.values()):
            raise LedgerError(f"source {source!r} is already indexed")
        chunks = []
        for pos, piece in enumerate(split_paragraphs(text, max_chars)):
            cid = chunk_id(source, pos, piece)
            e = Entry(cid, source, pos, sha(piece), len(piece))
            self._put(Entry(**{**asdict(e), "mac": self._mac(e)}))
            chunks.append(Chunk(cid, source, piece))
        return chunks

    def verify(self, chunk: Chunk) -> tuple[str, Optional[Entry]]:
        e = self._by_id.get(chunk.id)
        h = sha(chunk.text)
        if e is not None:
            if e.sha256 != h:
                return "tampered", e
            if e.source != chunk.source:
                return "moved", e
            return "ok", e
        same = self._by_hash.get(h)
        if same:
            return "moved", same[0]   # indexed text presented under a new id
        return "unknown", None

    def entry(self, cid: str) -> Optional[Entry]:
        return self._by_id.get(cid)

    # ---------------------------------------------------------------- files

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8", newline="\n") as f:
            for e in self._by_id.values():
                f.write(json.dumps(asdict(e), ensure_ascii=False, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: str | Path, key: bytes) -> "Ledger":
        """Load a ledger file. Every line must carry a valid seal under `key`; one bad
        line and the whole file is refused, since an edited ledger can't say which
        of its other lines are still true."""
        led = cls(key)
        for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                e = Entry(id=str(d["id"]), source=str(d["source"]), position=int(d["position"]),
                          sha256=str(d["sha256"]), length=int(d["length"]), mac=str(d["mac"]))
            except (ValueError, KeyError, TypeError) as exc:
                raise LedgerError(f"line {n}: malformed entry") from exc
            if not ID_RE.fullmatch(e.id) or not hmac.compare_digest(e.mac, led._mac(e)):
                raise LedgerError(f"line {n}: seal does not verify")
            led._put(e)
        return led

    def chunks_from(self, docs: Iterable[tuple[str, str]]) -> list[Chunk]:
        out = []
        for source, text in docs:
            out.extend(self.add_document(source, text))
        return out
