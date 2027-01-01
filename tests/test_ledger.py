import secrets
from dataclasses import replace

import pytest

from rag_audit.ledger import Chunk, Ledger, LedgerError, chunk_id, split_paragraphs

KEY = secrets.token_bytes(32)
DOC = "First paragraph about batteries.\n\nSecond paragraph about charging."


def ledger():
    led = Ledger(KEY)
    return led, led.add_document("a.md", DOC, max_chars=40)


def test_indexed_chunks_verify():
    led, chunks = ledger()
    assert len(chunks) == 2 and all(led.verify(c)[0] == "ok" for c in chunks)


@pytest.mark.parametrize("edit", [
    lambda t: t.replace("batteries", "batteries!"),
    lambda t: t.replace("First", "Fir\u200bst"),          # zero-width space
    lambda t: t.replace("a", "\u0430", 1),                # Cyrillic a
    lambda t: t + " ",
])
def test_any_change_to_the_text_is_tampering(edit):
    led, chunks = ledger()
    assert led.verify(replace(chunks[0], text=edit(chunks[0].text)))[0] == "tampered"


def test_unknown_chunk_is_shadow_context():
    led, _ = ledger()
    assert led.verify(Chunk("0123456789abcdef", "x", "never indexed"))[0] == "unknown"


def test_relabelled_chunks():
    led, chunks = ledger()
    assert led.verify(replace(chunks[0], source="b.md"))[0] == "moved"
    assert led.verify(replace(chunks[0], id="ffffffffffffffff"))[0] == "moved"


def test_ids_depend_on_place_not_only_text():
    assert chunk_id("a", 0, "x") != chunk_id("a", 1, "x") != chunk_id("b", 0, "x")
    # length-prefixed, so shifting text between fields changes the id
    assert chunk_id("ab", 0, "c") != chunk_id("a", 0, "bc")


def test_save_load_round_trip(tmp_path):
    led, chunks = ledger()
    p = tmp_path / "l.jsonl"
    led.save(p)
    again = Ledger.load(p, KEY)
    assert all(again.verify(c)[0] == "ok" for c in chunks)


def test_edited_ledger_file_is_refused(tmp_path):
    led, chunks = ledger()
    p = tmp_path / "l.jsonl"
    led.save(p)
    lines = p.read_text().splitlines()
    forged = Ledger(KEY)
    fake = forged.add_document("evil.md", "Poison.")[0]
    lines[0] = lines[0].replace(lines[0].split('"sha256": "')[1][:64],
                                "0" * 64)
    p.write_text("\n".join(lines))
    with pytest.raises(LedgerError, match="seal"):
        Ledger.load(p, KEY)
    del fake


def test_ledger_from_another_key_is_refused(tmp_path):
    led, _ = ledger()
    p = tmp_path / "l.jsonl"
    led.save(p)
    with pytest.raises(LedgerError, match="seal"):
        Ledger.load(p, secrets.token_bytes(32))


def test_malformed_lines(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"id": "x"}\n')
    with pytest.raises(LedgerError, match="malformed"):
        Ledger.load(p, KEY)


def test_key_and_source_rules():
    with pytest.raises(ValueError):
        Ledger(b"short")
    led, _ = ledger()
    with pytest.raises(LedgerError, match="already indexed"):
        led.add_document("a.md", "again")
    with pytest.raises(LedgerError):
        led.add_document("", "x")


def test_chunking():
    assert split_paragraphs("a\n\nb", 100) == ["a\n\nb"]
    assert split_paragraphs("a\n\nb", 2) == ["a", "b"]
    long = "One sentence here. " * 20
    pieces = split_paragraphs(long, 60)
    assert all(len(p) <= 60 for p in pieces) and "".join(pieces).count("One") == 20
    assert all(len(p) <= 10 for p in split_paragraphs("x" * 35, 10))
