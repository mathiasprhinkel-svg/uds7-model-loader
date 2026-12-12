"""Logit-Gegenprobe je Gerät. `logits_lauf` schreibt je Gerät Logits und Token,
`logits_vergleichen` urteilt PASS, OFFEN (Token gleich, Logits nicht bitgleich, keine Toleranz gesetzt) oder HALT."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from uds7modell import gegenprobe
from uds7modell.fehler import Uds7ModellFehler


def _lauf(pfad: Path, logits: list[np.ndarray], ids: list[list[int]], *, geraet: str = "cpu", prompt_ids: list[list[int]] | None = None,
          modell_sha: str = "a" * 64) -> Path:
    prompt_ids = prompt_ids or [[1, 2, 3]] * len(logits)
    laeufe = [{"prompt": f"p{i}", "ids_prompt": prompt_ids[i], "ids": ids[i]} for i in range(len(logits))]
    gegenprobe.speichern(pfad, {"schema": gegenprobe.SCHEMA_LAUF, "geraet": geraet, "modell": {"manifest_sha256": modell_sha},
                                "laeufe": laeufe}, {f"uds7_{i}": z for i, z in enumerate(logits)})
    return pfad


def _z(seed: int, k: int = 4, n: int = 50) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((k, n)).astype(np.float32) * 8


def test_bitgleich_ist_pass_ohne_toleranz(tmp_path: Path) -> None:
    a = _lauf(tmp_path / "cpu", [_z(1), _z(2)], [[5, 6, 7, 8], [9, 9, 9, 9]])
    b = _lauf(tmp_path / "vk", [_z(1), _z(2)], [[5, 6, 7, 8], [9, 9, 9, 9]], geraet="vulkan:0")
    v = gegenprobe.logits_vergleichen(a, b)
    assert v["urteil"] == "PASS" and v["schema"] == gegenprobe.SCHEMA_VERGLEICH
    assert all(p["bitgleich"] and p["ids_gleich"] and p["max_abs"] == 0.0 for p in v["prompts"])
    json.dumps(v)


def test_kleine_abweichung_offen_ohne_toleranz_pass_mit(tmp_path: Path) -> None:
    z = _z(3)
    a = _lauf(tmp_path / "cpu", [z], [[1, 2, 3, 4]])
    b = _lauf(tmp_path / "vk", [z + np.float32(0.01)], [[1, 2, 3, 4]], geraet="vulkan:0")
    v = gegenprobe.logits_vergleichen(a, b)
    assert v["urteil"] == "OFFEN" and v["toleranz"] is None
    p = v["prompts"][0]
    assert not p["bitgleich"] and p["argmax_gleich"] and abs(p["max_abs"] - 0.01) < 1e-4
    assert p["rel_max"] == pytest.approx(p["max_abs"] / float(np.abs(z).max()), rel=1e-5)
    assert gegenprobe.logits_vergleichen(a, b, toleranz=1e-2)["urteil"] == "PASS"
    assert gegenprobe.logits_vergleichen(a, b, toleranz=1e-5)["urteil"] == "HALT"


def test_andere_token_oder_argmax_ist_halt_auch_mit_toleranz(tmp_path: Path) -> None:
    z = _z(4)
    a = _lauf(tmp_path / "cpu", [z], [[1, 2, 3, 4]])
    b = _lauf(tmp_path / "vk", [z], [[1, 2, 3, 5]], geraet="vulkan:0")
    v = gegenprobe.logits_vergleichen(a, b, toleranz=1.0)
    assert v["urteil"] == "HALT" and not v["prompts"][0]["ids_gleich"] and v["prompts"][0]["erste_abweichung"] == 3
    z2 = z.copy()
    j = int(z2[1].argmax())
    z2[1, (j + 1) % z2.shape[1]] = z2[1, j] + 1
    c = _lauf(tmp_path / "vk2", [z2], [[1, 2, 3, 4]], geraet="vulkan:0")
    v = gegenprobe.logits_vergleichen(a, c, toleranz=100.0)
    assert v["urteil"] == "HALT" and not v["prompts"][0]["argmax_gleich"]


def test_ungleiche_grundlage_bricht_ab(tmp_path: Path) -> None:
    a = _lauf(tmp_path / "cpu", [_z(5)], [[1, 2, 3, 4]])
    with pytest.raises(Uds7ModellFehler, match="Modell"):
        gegenprobe.logits_vergleichen(a, _lauf(tmp_path / "m", [_z(5)], [[1, 2, 3, 4]], modell_sha="b" * 64))
    with pytest.raises(Uds7ModellFehler, match="Prompt"):
        gegenprobe.logits_vergleichen(a, _lauf(tmp_path / "p", [_z(5)], [[1, 2, 3, 4]], prompt_ids=[[1, 2]]))
    with pytest.raises(Uds7ModellFehler, match="Toleranz"):
        gegenprobe.logits_vergleichen(a, a, toleranz=-1.0)


def test_speichern_ueberschreibt_nichts(tmp_path: Path) -> None:
    a = _lauf(tmp_path / "cpu", [_z(6)], [[1, 2, 3, 4]])
    with pytest.raises(Uds7ModellFehler, match="vorhanden"):
        _lauf(a, [_z(7)], [[1, 2, 3, 4]])


def test_befehlszeile_vergleich_rueckgabe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from uds7modell import cli

    z = _z(8)
    a = _lauf(tmp_path / "cpu", [z], [[1, 2, 3, 4]])
    b = _lauf(tmp_path / "vk", [z + np.float32(0.01)], [[1, 2, 3, 4]], geraet="vulkan:0")
    assert cli.main(["--json", "logits-vergleich", str(a), str(b)]) == 1
    assert json.loads(capsys.readouterr().out)["urteil"] == "OFFEN"
    assert cli.main(["--json", "logits-vergleich", str(a), str(b), "--toleranz", "0.01"]) == 0
    assert json.loads(capsys.readouterr().out)["urteil"] == "PASS"


DICHT, DICHT_GGUF = os.environ.get("UDS7_GGML_TEST_DICHT"), os.environ.get("UDS7_GGML_TEST_DICHT_GGUF")


@pytest.mark.skipif(not (os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA") and DICHT and DICHT_GGUF
                         and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"),
                    reason="Host, llama.cpp-Ordner ohne sichtbare Karte (CUDA_VISIBLE_DEVICES=-1) und ein dichtes Modell mit seiner GGUF "
                           "(UDS7_GGML_TEST_DICHT, UDS7_GGML_TEST_DICHT_GGUF) nötig")
def test_lauf_cpu_aus_uds7_bitgleich_zur_gguf_datei(tmp_path: Path) -> None:
    erg = gegenprobe.logits_lauf(DICHT, tmp_path / "cpu", geraet="cpu", schritte=8, gguf=DICHT_GGUF,
                                 prompts=("The capital of France is",))
    p = erg["laeufe"][0]
    assert erg["gguf"]["laeufe"][0]["logits_bitgleich"] and erg["gguf"]["laeufe"][0]["ids_gleich"]
    assert len(p["ids"]) == 8 and p["token_je_s"] > 0
    v = gegenprobe.logits_vergleichen(tmp_path / "cpu", tmp_path / "cpu")
    assert v["urteil"] == "PASS"
