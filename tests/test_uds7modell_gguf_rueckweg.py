"""Rückweg UDS7 -> GGUF (Erweiterung um Vulkan und CPU 12.12.2026): aus einem konvertierten Modell mit GGUF-Kopf die Quelldatei bytegleich
wieder schreiben -- Kopf aus der Begleitdatei, Tensoren an ihren Versätzen, Füllbytes null, SHA-256 gegen die Quelle im Manifest.
Damit entsteht die GGUF für einen Vergleich am Knoten aus den gelieferten UDS7-Dateien (jede unter der Mesh-Grenze), ohne die
GGUF selbst zu übertragen."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import konverter, nativ, rueckweg
from uds7modell.fehler import Uds7ModellFehler

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native Bibliothek fehlt: {GRUND}")


def _gguf(pfad: Path) -> Path:
    rng = np.random.default_rng(7)
    ten = {"token_embd.weight": (K.q8_0(rng.standard_normal(1152 * 1024).astype(np.float32)), 8, (1152, 1024)),
           "blk.0.attn_norm.weight": (rng.standard_normal(1024).astype(np.float32), 0),
           "blk.0.ssm_dt.bias": (rng.standard_normal(13).astype(np.float32), 0),
           "blk.0.attn_q.weight": (rng.standard_normal((24, 1024)).astype(np.float16), 1),
           "output_norm.weight": (rng.standard_normal(1024).astype(np.float32), 0)}
    return K.gguf_schreiben(pfad, ten, arch="qwen35", lizenz="apache-2.0", metadaten={"qwen35.block_count": 1})


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@mit_bibliothek
def test_gguf_aus_uds7_bytegleich_auch_mit_teilarchiven(tmp_path: Path) -> None:
    q = _gguf(tmp_path / "quelle.gguf")
    m = tmp_path / "modell"
    erg = konverter.konvertieren(q, m, faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
    assert erg["max_datei"]["geteilt"] == ["token_embd.weight"]
    ziel = tmp_path / "zurueck.gguf"
    h = rueckweg.gguf_aus_uds7(m, ziel)
    assert ziel.read_bytes() == q.read_bytes()
    assert h["sha256"] == h["quelle_sha256"] == _sha(q) and h["bytes"] == q.stat().st_size
    assert h["tensoren"] == 5 and h["schema"] == rueckweg.SCHEMA
    assert not ziel.with_name(ziel.name + ".teil").exists()


@mit_bibliothek
def test_ziel_vorhanden_bricht_ab(tmp_path: Path) -> None:
    q = _gguf(tmp_path / "quelle.gguf")
    m = tmp_path / "modell"
    konverter.konvertieren(q, m, faeden=1, quantisiert=True, pruefakte=False)
    ziel = tmp_path / "zurueck.gguf"
    ziel.write_bytes(b"alt")
    with pytest.raises(Uds7ModellFehler, match="vorhanden"):
        rueckweg.gguf_aus_uds7(m, ziel)
    assert ziel.read_bytes() == b"alt"


@mit_bibliothek
def test_ausschnitt_ist_kein_ganzes_modell(tmp_path: Path) -> None:
    q = _gguf(tmp_path / "quelle.gguf")
    m = tmp_path / "teil"
    konverter.konvertieren(q, m, faeden=1, quantisiert=True, pruefakte=False, schichten=[0])
    ziel = tmp_path / "zurueck.gguf"
    with pytest.raises(Uds7ModellFehler, match="Ausschnitt"):
        rueckweg.gguf_aus_uds7(m, ziel)
    assert not ziel.exists() and not ziel.with_name(ziel.name + ".teil").exists()


@mit_bibliothek
def test_abweichende_pruefsumme_veroeffentlicht_nichts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    q = _gguf(tmp_path / "quelle.gguf")
    m = tmp_path / "modell"
    konverter.konvertieren(q, m, faeden=1, quantisiert=True, pruefakte=False)
    monkeypatch.setattr(rueckweg, "_quelle", lambda mf: ("quelle.gguf", q.stat().st_size, "0" * 64))
    ziel = tmp_path / "zurueck.gguf"
    with pytest.raises(Uds7ModellFehler, match="SHA-256"):
        rueckweg.gguf_aus_uds7(m, ziel)
    assert not ziel.exists() and not ziel.with_name(ziel.name + ".teil").exists()


def test_befehlszeile(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from uds7modell import cli

    assert cli.main(["gguf-export", str(tmp_path / "fehlt"), str(tmp_path / "x.gguf")]) == 2
    assert "uds7modell:" in capsys.readouterr().err
