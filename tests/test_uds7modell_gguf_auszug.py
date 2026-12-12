"""GGUF-Auszug: aus einer GGUF mit Bild- und MTP-Teil (Ollama qwen35) eine nur-Text-GGUF in der Benennung von llama.cpp --
Text-Tensoren bitgleich, Herkunft mit SHA-256 je Tensor gegen die Quelle."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import auszug
from uds7modell.fehler import Uds7ModellFehler
from uds7modell.quellen import GgufQuelle


def _quelle(tmp_path: Path) -> Path:
    rng = np.random.default_rng(5)
    ten = {"token_embd.weight": (K.q8_0(rng.standard_normal(4 * 64).astype(np.float32)), 8, (4, 64)),
           "blk.0.ssm_dt": (rng.standard_normal(16).astype(np.float32), 0),
           "blk.0.attn_norm.weight": (rng.standard_normal(64).astype(np.float32), 0),
           "v.blk.0.attn_q.weight": (rng.standard_normal((8, 8)).astype(np.float16), 1),
           "mtp.fc.weight": (rng.standard_normal((2, 8)).astype(np.float32), 0),
           "output_norm.weight": (rng.standard_normal(64).astype(np.float32), 0)}
    md = {"qwen35.block_count": 1, "qwen35.attention.head_count_kv": [0, 2], "qwen35.vision.block_count": 24,
          "qwen35.rope.dimension_sections": [11, 11, 10]}
    return K.gguf_schreiben(tmp_path / "quelle.gguf", ten, arch="qwen35", metadaten=md)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_nur_text_bitgleich_mit_llama_namen_und_herkunft(tmp_path: Path) -> None:
    q = _quelle(tmp_path)
    h = auszug.nur_text(q, tmp_path / "text.gguf")
    alt, neu = GgufQuelle(q, quantisiert=True), GgufQuelle(tmp_path / "text.gguf", quantisiert=True)
    assert sorted(neu.tensoren) == ["blk.0.attn_norm.weight", "blk.0.ssm_dt.bias", "output_norm.weight", "token_embd.weight"]
    for e in h["tensoren"]:
        a, n = bytes(alt.roh(e["quelle"])), bytes(neu.roh(e["ziel"]))
        assert a == n
        assert e["sha256"] == _sha(a)
        assert tuple(neu.tensoren[e["ziel"]].form) == tuple(alt.tensoren[e["quelle"]].form)
    assert {e["quelle"]: e["ziel"] for e in h["tensoren"]}["blk.0.ssm_dt"] == "blk.0.ssm_dt.bias"
    assert sorted(h["weggelassen"]) == ["mtp.fc.weight", "v.blk.0.attn_q.weight"]
    # Schlüssel unverändert (auch die Bildschlüssel; llama.cpp übergeht, was es nicht kennt) bis auf zwei, die llama.cpp anders verlangt:
    # rope.dimension_sections mit 4 Einträgen (Ollama schreibt 3), aufgefüllt mit 0 wie convert_hf_to_gguf; head_count_kv als eine
    # Zahl (Ollama: Liste je Schicht, 0 für DeltaNet-Schichten -- llama.cpp erwartet dann attn_k mit 0 Zeilen)
    anders = ("qwen35.rope.dimension_sections", "qwen35.attention.head_count_kv")
    assert neu.metadaten["qwen35.rope.dimension_sections"] == [11, 11, 10, 0]
    assert neu.metadaten["qwen35.attention.head_count_kv"] == 2
    assert {k: v for k, v in neu.metadaten.items() if k not in anders} == {k: v for k, v in alt.metadaten.items() if k not in anders}
    assert h["schluessel_geaendert"] == [
        {"schluessel": "qwen35.attention.head_count_kv", "vorher": [0, 2], "nachher": 2},
        {"schluessel": "qwen35.rope.dimension_sections", "vorher": [11, 11, 10], "nachher": [11, 11, 10, 0]}]
    assert h["quelle"]["sha256"] == _sha(q.read_bytes()) and h["ziel"]["sha256"] == _sha((tmp_path / "text.gguf").read_bytes())
    json.dumps(h)


def test_ausrichtung_und_versatz_im_ziel(tmp_path: Path) -> None:
    h = auszug.nur_text(_quelle(tmp_path), tmp_path / "text.gguf")
    roh = (tmp_path / "text.gguf").read_bytes()
    assert roh[:4] == b"GGUF" and struct.unpack("<I", roh[4:8])[0] == 3
    assert struct.unpack("<Q", roh[8:16])[0] == len(h["tensoren"])
    assert all(e["versatz_ziel"] % 32 == 0 for e in h["tensoren"])


def test_ziel_vorhanden_oder_namenskonflikt_bricht_ab(tmp_path: Path) -> None:
    q = _quelle(tmp_path)
    (tmp_path / "da.gguf").write_bytes(b"x")
    with pytest.raises(Uds7ModellFehler, match="vorhanden"):
        auszug.nur_text(q, tmp_path / "da.gguf")
    with pytest.raises(Uds7ModellFehler, match="doppelt"):
        auszug.nur_text(q, tmp_path / "zwei.gguf", umbenennen=[(r"^blk\.0\.ssm_dt$", "blk.0.attn_norm.weight")])
    assert not (tmp_path / "zwei.gguf").exists()


def test_quelle_ohne_text_tensoren_bricht_ab(tmp_path: Path) -> None:
    q = K.gguf_schreiben(tmp_path / "bild.gguf", {"v.x": (np.zeros(4, np.float32), 0)}, arch="qwen35")
    with pytest.raises(Uds7ModellFehler, match="keine Tensoren"):
        auszug.nur_text(q, tmp_path / "leer.gguf")


def test_head_count_kv_mit_verschiedenen_werten_bricht_ab(tmp_path: Path) -> None:
    md = {"qwen35.attention.head_count_kv": [0, 2, 4]}
    q = K.gguf_schreiben(tmp_path / "q.gguf", {"blk.0.attn_norm.weight": (np.zeros(4, np.float32), 0)}, arch="qwen35", metadaten=md)
    with pytest.raises(Uds7ModellFehler, match="head_count_kv"):
        auszug.nur_text(q, tmp_path / "z.gguf")
    assert not (tmp_path / "z.gguf").exists()


def test_befehlszeile_schreibt_herkunft(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from uds7modell import cli

    q, ziel = _quelle(tmp_path), tmp_path / "text.gguf"
    assert cli.main(["--json", "gguf-auszug", str(q), str(ziel)]) == 0
    aus = json.loads(capsys.readouterr().out)
    herkunft = tmp_path / "text.herkunft.json"
    voll = json.loads(herkunft.read_text(encoding="utf-8"))
    assert voll["schema"] == auszug.SCHEMA and voll["ziel"]["sha256"] == _sha(ziel.read_bytes())
    assert aus["herkunft"] == str(herkunft) and aus["tensoren"] == 4 and aus["weggelassen"] == 2
    # Ziel vorhanden: Fehler, Rückgabe 2, nichts überschrieben
    vorher = ziel.read_bytes()
    assert cli.main(["gguf-auszug", str(q), str(ziel)]) == 2
    assert "vorhanden" in capsys.readouterr().err and ziel.read_bytes() == vorher
