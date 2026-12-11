"""Tests des Quant-Kerns: Experten direkt auf den GGUF-Blöcken rechnen, Bibliothek udisco_karte (UDiSCo ab 1.42.3).

Ohne Karte: native Entpackung bitgleich zu `quanten` (und damit zu ggml), Nachbildung des Kartenkerns gegen float64 und exakt auf
Einheitsvektoren, Ablehnungen. Mit Karte (sonst übersprungen): Karte bitgleich zur Nachbildung, `experten_rechnen` im Probemodell
gleich der float32-Rechnung der GGUF-Werte (belegt gleich, nicht bitgleich: andere Summenfolge), UDS7 gegen GGUF direkt bitgleich,
wiederholbar, Rückfall auf den torch-Weg bei fremdem Typ, falsche Tempo-Werte abgelehnt."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from test_uds7modell_gguf import probe, zufallsbloecke  # noqa: F401  (Fixture des Probemodells)
from uds7modell import bauarten, konverter, lader, nativ, quanten
from uds7modell.fehler import Uds7ModellFehler

torch.set_num_threads(1)
TYPEN = sorted(set(nativ.QUANT_TYPEN) - set(nativ.DICHT_TYPEN.values()))    # Blockformate; die dichten Typen: test_uds7modell_dicht_kern


def _quant_da() -> str | None:
    try:
        nativ.quant_bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _quant_da()
mit_kern = pytest.mark.skipif(GRUND is not None, reason=f"Quant-Kern fehlt: {GRUND}")
mit_karte = pytest.mark.skipif(GRUND is not None or not torch.cuda.is_available() or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                               reason="Quant-Kern oder CUDA-Karte fehlt oder Karte gesperrt (ZENITH_TEST_OHNE_KARTE)")


def _matrix(typ: str, zeilen: int, spalten: int, saat: int) -> np.ndarray:
    _, w, _ = quanten.NACH_NAME[typ]
    return zufallsbloecke(typ, n=zeilen * spalten // w, saat=saat)


def _f64(typ: str, roh: np.ndarray, zeilen: int, spalten: int, x: np.ndarray) -> np.ndarray:
    _, _, bb = quanten.NACH_NAME[typ]
    w = quanten.entpacken_np(typ, roh.reshape(-1, bb)).reshape(zeilen, spalten).astype(np.float64)
    return x.astype(np.float64) @ w.T


# --- ohne Karte -------------------------------------------------------------------------------------------------------------------


@mit_kern
@pytest.mark.parametrize("typ", TYPEN)
def test_native_entpackung_bitgleich_zu_quanten(typ: str) -> None:
    roh = zufallsbloecke(typ)
    _, w, _ = quanten.NACH_NAME[typ]
    a = nativ.quant_entpacken(typ, roh, 64 * w)
    b = quanten.entpacken_np(typ, roh)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


@mit_kern
@pytest.mark.parametrize("typ,zeilen,spalten", [("IQ3_XXS", 64, 2048), ("IQ3_S", 96, 512), ("IQ4_XS", 40, 768), ("Q8_0", 33, 96),
                                                     ("Q6_K", 48, 512)])
def test_nachbildung_gegen_float64_und_exakt_auf_einheitsvektoren(typ: str, zeilen: int, spalten: int) -> None:
    roh = _matrix(typ, zeilen, spalten, saat=zeilen)
    rng = np.random.default_rng(3)
    for q in (1, 3, 8):
        x = rng.standard_normal((q, spalten)).astype(np.float32)
        y = nativ.quant_nachbildung(typ, roh, zeilen, spalten, x)
        ref = _f64(typ, roh, zeilen, spalten, x)
        assert y.shape == (q, zeilen) and float(np.abs(y - ref).max() / np.abs(ref).max()) < 1e-5
    # Einheitsvektoren: jede Summe hat genau einen Summanden ungleich 0 -> die Spalten der Entpackung, exakt gleich (bis aufs
    # Vorzeichen einer Null: -0 + 0 ergibt +0)
    spalten_wahl = rng.choice(spalten, size=8, replace=False)
    e = np.zeros((8, spalten), dtype=np.float32)
    e[np.arange(8), spalten_wahl] = 1.0
    w = quanten.entpacken_np(typ, roh.reshape(-1, quanten.NACH_NAME[typ][2])).reshape(zeilen, spalten)
    y = nativ.quant_nachbildung(typ, roh, zeilen, spalten, e)
    assert np.array_equal(y, w[:, spalten_wahl].T)


@mit_kern
def test_ablehnungen() -> None:
    roh = _matrix("IQ3_S", 4, 256, saat=1)
    with pytest.raises(nativ.NativFehler, match="nicht unterstützt"):
        nativ.quant_nachbildung("Q4_K", roh, 4, 256, np.zeros((1, 256), np.float32))
    with pytest.raises(nativ.NativFehler, match="udisco_quant_nachbildung"):
        nativ.quant_nachbildung("IQ3_S", roh, 4, 255, np.zeros((1, 255), np.float32))   # keine ganzen Blöcke
    with pytest.raises(nativ.NativFehler, match="udisco_quant_nachbildung"):
        nativ.quant_nachbildung("IQ3_S", roh, 4, 256, np.zeros((9, 256), np.float32))   # mehr als acht Zeilen je Eintrag
    with pytest.raises(nativ.NativFehler, match="udisco_quant_entpacken"):
        nativ.quant_entpacken("IQ4_XS", roh, 100)
    lib = nativ.quant_bibliothek()
    assert int(lib.udisco_quant_typ(12, None, None)) == -1                                   # Q4_K kennt der Kern nicht
    assert int(lib.udisco_quant_typ(14, None, None)) == 0                                    # Q6_K seit UDiSCo 1.42.7 (M4 b)


def test_tempo_wert_abgelehnt(tmp_path) -> None:
    with pytest.raises(Uds7ModellFehler, match="experten_rechnen"):
        lader.laden(tmp_path, tempo={"experten_rechnen": "schnell"})


# --- mit Karte --------------------------------------------------------------------------------------------------------------------


@mit_karte
@pytest.mark.parametrize("typ,zeilen,spalten", [("IQ3_XXS", 512, 2048), ("IQ3_S", 2048, 512), ("IQ4_XS", 130, 512), ("Q8_0", 96, 64),
                                                     ("Q6_K", 1000, 2048)])
def test_karte_bitgleich_zur_nachbildung(typ: str, zeilen: int, spalten: int) -> None:
    k = nativ.QuantKarte(0)
    try:
        rng = np.random.default_rng(5)
        qs = [1, 8, 3, 2]
        ws = [_matrix(typ, zeilen, spalten, saat=10 + i) for i in range(len(qs))]
        xs = [rng.standard_normal((q, spalten)).astype(np.float32) for q in qs]
        wk = [torch.from_numpy(w.copy()).cuda(0) for w in ws]
        xk = [torch.from_numpy(x).cuda(0) for x in xs]
        yk = [torch.full((q, zeilen), float("nan"), device="cuda:0") for q in qs]
        k.matvec(torch.cuda.current_stream(0).cuda_stream, typ, zeilen, spalten, [t.data_ptr() for t in wk],
                 [t.data_ptr() for t in xk], [t.data_ptr() for t in yk], qs)
        torch.cuda.synchronize(0)
        for w, x, y in zip(ws, xs, yk, strict=True):
            n = nativ.quant_nachbildung(typ, w, zeilen, spalten, x)
            assert np.array_equal(y.cpu().numpy().view(np.uint32), n.view(np.uint32))
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.matvec(torch.cuda.current_stream(0).cuda_stream, typ, zeilen, spalten, [wk[0].data_ptr()], [xk[0].data_ptr()],
                     [yk[0].data_ptr()], [9])
    finally:
        k.close()


@pytest.fixture(scope="module")
def q8_uds7(probe: dict) -> dict:  # noqa: F811
    ziel = probe["basis"] / "probe-q8-uds7-kern"
    beleg = konverter.konvertieren(probe["gguf"], ziel, faeden=1, quantisiert=True, begleit_aus=probe["hf"])
    assert beleg["urteil"] == "PASS"
    return {**probe, "uds7": ziel}


@mit_karte
def test_experten_rechnen_belegt_gleich_und_bitgleich_zur_gguf(q8_uds7: dict) -> None:
    ids = [5, 77, 200, 3, 41, 9, 120, 64, 7, 18, 250, 33]
    with pytest.raises(Uds7ModellFehler, match="CUDA-Karte"):
        lader.laden(q8_uds7["uds7"], tempo={"experten_rechnen": "kern"})
    g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo={"lese_faeden": 1, "experten_rechnen": "kern"})
    try:
        gw = g.netz.g
        assert g.tempo["quant_kern"]["meldung"].startswith("compute_")
        with torch.no_grad():
            a = g.netz.vorwaerts(ids, alle=True).float().cpu()
            a2 = g.netz.vorwaerts(ids, alle=True).float().cpu()
            assert gw.kern_zaehler["kern"] > 0 and gw.kern_zaehler["torch"] == 0
            kq, gw.quant_karte, gw.entpackt = gw.quant_karte, None, torch.float32
            t32 = g.netz.vorwaerts(ids, alle=True).float().cpu()
            gw.quant_karte, gw.entpackt = kq, torch.float16
            # Rückfall: ein Typ, den der Kern nicht kennt -> torch-Weg derselben Schicht
            alt = gw._experten_typen
            gw._experten_typen = lambda s: (["Q4_K", "Q4_K", "Q4_K"], alt(s)[1])
            x = torch.randn((2, alt(0)[1][0][1]), device="cuda:0")
            j = torch.tensor([[0, 1], [2, 3]], device="cuda:0")
            vor = gw.kern_zaehler["torch"]
            assert gw.experten_rechnen(0, x, j, torch.full((2, 2), 0.5, device="cuda:0")) is None
            assert gw.kern_zaehler["torch"] == vor + 1
            gw._experten_typen = alt
    finally:
        g.close()
    assert torch.equal(a, a2), "Kern nicht wiederholbar"
    rel = float((a - t32).abs().max() / t32.abs().max())
    assert rel < 1e-5 and torch.equal(a.argmax(-1), t32.argmax(-1)), f"Kern weicht von der float32-Rechnung ab: {rel:.2e}"
    q = lader.quell_gewichte(q8_uds7["gguf"], "cuda:0")
    q.quant_karte = nativ.QuantKarte(0)
    try:
        with torch.no_grad():
            b = bauarten.holen(q.quelle.familie).Modell(q, geraet="cuda:0").vorwaerts(ids, alle=True).float().cpu()
    finally:
        q.quant_karte.close()
        q.quelle.close()
    assert torch.equal(a, b), "UDS7 und GGUF direkt mit Kern nicht bitgleich"
