"""uds7_spec außerhalb von Windows: llama-common wird aus dem Ordner von llama.cpp vorgeladen; die Patchliste nennt jeden beigelegten
Patch mit richtiger Prüfsumme."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from uds7modell import ggml
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]
FUNKTIONEN = ("u7s_fehler", "u7s_neu", "u7s_freigeben", "u7s_erzeugen", "u7s_schritte", "u7s_modus", "u7s_neu_ex", "u7s_lehrer")


@pytest.fixture
def linux(tmp_path, monkeypatch):
    """Host und llama-Ordner als Attrappe; `geladen` hält die Reihenfolge der geladenen Dateien fest."""
    llama, host = tmp_path / "llama", tmp_path / "host"
    llama.mkdir()
    host.mkdir()
    (host / "libuds7_spec.so").write_bytes(b"x")
    geladen: list[Path] = []
    kaputt: set[str] = set()

    def cdll(pfad):
        p = Path(pfad)
        if p.name in kaputt:
            raise OSError(f"{p.name}: nicht ladbar")
        geladen.append(p)
        s = SimpleNamespace(u7s_fassung=lambda: ggml.SPEC_FASSUNG)
        for n in FUNKTIONEN:
            setattr(s, n, SimpleNamespace())
        return s

    def nie(*_):
        raise AssertionError("add_dll_directory gibt es nur unter Windows")

    monkeypatch.delenv("UDS7_GGML_SPEC", raising=False)
    monkeypatch.setattr(ggml, "_HOST", {})
    monkeypatch.setattr(ggml, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(ggml.c, "CDLL", cdll)
    monkeypatch.setattr(ggml.os, "add_dll_directory", nie, raising=False)
    return SimpleNamespace(lib=SimpleNamespace(_llama=str(llama), _pfad=str(host / "libuds7_ggml.so")), llama=llama, host=host,
                           geladen=geladen, kaputt=kaputt)


def test_llama_common_vor_uds7_spec(linux):
    (linux.llama / "libllama-common.so").write_bytes(b"x")
    s = ggml.spek_bibliothek(linux.lib)
    assert linux.geladen == [linux.llama / "libllama-common.so", linux.host / "libuds7_spec.so"]
    assert s._common is not None and s._pfad == str(linux.host / "libuds7_spec.so")


def test_nur_die_datei_mit_fassung(linux):
    (linux.llama / "libllama-common.so.0").write_bytes(b"x")
    ggml.spek_bibliothek(linux.lib)
    assert [p.name for p in linux.geladen] == ["libllama-common.so.0", "libuds7_spec.so"]


def test_ohne_llama_common_wird_uds7_spec_trotzdem_versucht(linux):
    assert ggml.spek_bibliothek(linux.lib)._common is None
    assert [p.name for p in linux.geladen] == ["libuds7_spec.so"]


def test_beide_gruende_in_der_meldung(linux):
    linux.kaputt.add("libuds7_spec.so")
    with pytest.raises(Uds7ModellFehler) as f:
        ggml.spek_bibliothek(linux.lib)
    assert "libllama-common.so: fehlt" in str(f.value) and "libuds7_spec.so: nicht ladbar" in str(f.value)


def test_ohne_uds7_spec_kein_vorladen(linux):
    (linux.llama / "libllama-common.so").write_bytes(b"x")
    (linux.host / "libuds7_spec.so").unlink()
    with pytest.raises(Uds7ModellFehler, match="nicht gefunden"):
        ggml.spek_bibliothek(linux.lib)
    assert linux.geladen == []


def test_patchliste_vollstaendig_mit_pruefsummen():
    """Im Modul liegt die öffentliche Anleitung unter repo/, im Export neben den Quellen."""
    text = next(p for p in (MODUL / "repo/nativ_ggml/README.md", MODUL / "nativ_ggml/README.md") if p.is_file()).read_text(encoding="utf-8")
    liste = dict(re.findall(r"(?m)^\| \d+ \| `patches/([^`]+\.patch)` \| `([0-9a-f]{64})` \|$", text))
    ist = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in (MODUL / "nativ_ggml/patches").glob("*.patch")}
    assert ist and liste == ist
    assert set(re.findall(r"(?m)^git apply -p1 <repo>/nativ_ggml/patches/(\S+)$", text)) == set(ist)
