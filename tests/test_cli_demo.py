import json
import secrets
import subprocess
import sys
from pathlib import Path

import pytest

from rag_audit.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("RAG_AUDIT_KEY", secrets.token_hex(32))


def test_index_then_check(tmp_path, key, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text("The Tallis X2 battery lasts 14 hours on a full charge.", encoding="utf-8")
    led, chunks = tmp_path / "l.jsonl", tmp_path / "c.jsonl"
    assert main(["index", str(doc), "-o", str(led), "--chunks-out", str(chunks)]) == 0
    c = json.loads(chunks.read_text().splitlines()[0])
    req = tmp_path / "req.json"
    req.write_text(json.dumps({"query": "battery?", "chunks": [c],
                               "answer": "The Tallis X2 battery lasts 14 hours [1]."}))
    assert main(["check", str(req), "--ledger", str(led)]) == 0
    req.write_text(json.dumps({"query": "battery?", "chunks": [c],
                               "answer": "The Tallis X2 battery lasts 40 hours [1]."}))
    capsys.readouterr()
    assert main(["check", str(req), "--ledger", str(led), "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "fail" and report["claims"][0]["verdict"] == "contradicted"


def test_check_bad_input(tmp_path, key):
    req = tmp_path / "req.json"
    req.write_text("{}")
    assert main(["check", str(req)]) == 3


def test_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_AUDIT_KEY", raising=False)
    with pytest.raises(SystemExit):
        main(["index", "x", "-o", str(tmp_path / "l")])


def test_demo_runs():
    out = subprocess.run([sys.executable, str(ROOT / "demo" / "demo.py")], capture_output=True,
                         text=True, encoding="utf-8", check=True).stdout
    assert "honest answer (scripted)\nThe Tallis" in out
    assert out.count("-> answer FAIL") == 2 and "-> answer WARN" in out
