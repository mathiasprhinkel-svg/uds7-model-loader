"""Fehlende Bibliothek uds7_spec: sichtbare Warnung statt stillem Rückfall, und eine Bauanleitung, die zu ihr führt."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from uds7modell import ggml
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]
GRUND = "Bibliothek uds7_spec nicht gefunden: x/uds7_spec.dll: fehlt"


def _fehlt():
    raise Uds7ModellFehler(GRUND)


def _nie():
    raise AssertionError("darf nicht geladen werden")


def test_fehlende_bibliothek_warnt_auf_stderr(capsys):
    assert ggml.mtp_mit_bibliothek("eigen", "eigen: dicht", _fehlt) == (None, f"aus: {GRUND}")   # Anfang prüft der Tempotor (mtp_befunde)
    aus = capsys.readouterr()
    assert aus.out == "" and aus.err.count("WARNUNG") == 1
    for teil in ("uds7_spec", "langsamer", "nativ_ggml/README.md", "UDS7_GGML_SPEC", "ggml_mtp=aus", GRUND):
        assert teil in aus.err


def test_vorhandene_bibliothek_ohne_warnung(capsys):
    assert ggml.mtp_mit_bibliothek("eigen", "eigen: dicht", lambda: object()) == ("eigen", "eigen: dicht")
    aus = capsys.readouterr()
    assert aus.out == aus.err == ""


@pytest.mark.parametrize("wahl,grund", [(None, "aus: Modell ohne nextn-Schicht"), (None, "vorgegeben"), ("eigen", "vorgegeben"),
                                        ("ordner/mtp", "vorgegeben")])
def test_ohne_automatische_wahl_kein_laden_und_keine_warnung(capsys, wahl, grund):
    assert ggml.mtp_mit_bibliothek(wahl, grund, _nie) == (wahl, grund)
    assert capsys.readouterr().err == ""


def test_ohne_stderr_nichts_auf_stdout(monkeypatch, capsys):
    monkeypatch.setattr(ggml.sys, "stderr", None)   # pythonw: print(file=None) schriebe sonst auf stdout
    assert ggml.mtp_mit_bibliothek("eigen", "eigen: dicht", _fehlt)[0] is None
    assert capsys.readouterr().out == ""


def test_andere_fehler_bleiben_sichtbar():
    def _kaputt():
        raise ValueError("anderer Fehler")

    with pytest.raises(ValueError):
        ggml.mtp_mit_bibliothek("eigen", "eigen: dicht", _kaputt)


def test_laden_nutzt_die_warnung():
    q = Path(ggml.__file__).read_text(encoding="utf-8")
    assert "mtp_mit_bibliothek(mtp_wahl, mtp_grund, lambda: spek_bibliothek(lib, tempo.get(\"ggml_spec\")))" in q


def test_bauanleitung_fuehrt_zu_uds7_spec():
    datei = MODUL / "repo" / "nativ_ggml" / "README.md"
    if not datei.is_file():
        datei = MODUL / "nativ_ggml" / "README.md"   # Lage im veröffentlichten Repository
    t = datei.read_text(encoding="utf-8")
    assert "--target llama llama-common" in t and t.count("-DLLAMA_BUILD_COMMON=ON") == 2 and t.count("-DLLAMA_CPP_BAU=") == 2
    assert "uds7_spec.dll" in t and "libuds7_spec.so" in t and "experimentell, MTP" not in t
    assert re.search(r"cmake --build bau-llama --target llama\s*\n", t) is None
