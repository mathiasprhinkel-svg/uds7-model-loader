"""Tests des MoE-Bündels: geroutete Experten und geteilter Experte einer Schicht in zwei Kartenstarts, zq_glu
(h = silu(gate x) * (up x) für bis zu 16 Einträge gemischter Typen) und zq_runter (y = Summe g_e * down_e h_e in fester Folge, g roh
oder sigmoid), Bibliothek udisco_karte ab UDiSCo 1.42.6.

Ohne Karte: silu und sigmoid der eigenen Exponentialfunktion gegen float64 (auch an den Rändern und mit NaN), Nachbildung mit
gemischten Typen gegen float64, Ablehnungen. Mit Karte (sonst übersprungen): Karte bitgleich zur Nachbildung, Ausrichtung geprüft; im
Probemodell `experten_rechnen='buendel'` gleich dem Weg 'kern' (belegt gleich: andere Summenfolge), wiederholbar, Prefill über den
Rückfall, und `logits_vergleich` UDS7 gegen GGUF direkt bitgleich."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from test_uds7modell_gguf import probe, zufallsbloecke  # noqa: F401  (Fixture des Probemodells)
from uds7modell import konverter, lader, nativ, quanten
from uds7modell.fehler import Uds7ModellFehler

torch.set_num_threads(1)


def _buendel_da() -> str | None:
    try:
        lib = nativ.quant_bibliothek()
    except nativ.NativFehler as f:
        return str(f)
    if not hasattr(lib, "udisco_quant_glu_nachbildung"):
        return "Kartenbibliothek vor UDiSCo 1.42.6 (ohne MoE-Bündel)"
    return None


GRUND = _buendel_da()
mit_kern = pytest.mark.skipif(GRUND is not None, reason=f"MoE-Bündel fehlt: {GRUND}")
mit_karte = pytest.mark.skipif(GRUND is not None or not torch.cuda.is_available() or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                               reason="MoE-Bündel oder CUDA-Karte fehlt oder Karte gesperrt (ZENITH_TEST_OHNE_KARTE)")


def _f16(werte: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(werte, dtype=np.float32).astype(np.float16).view(np.uint8)


def _bloecke(typ: str, zeilen: int, spalten: int, saat: int) -> np.ndarray:
    if typ == "F16":
        return _f16(np.random.default_rng(saat).standard_normal((zeilen, spalten)) * 0.05)
    _, w, _ = quanten.NACH_NAME[typ]
    return zufallsbloecke(typ, n=zeilen * spalten // w, saat=saat)


def _f64(typ: str, roh: np.ndarray, zeilen: int, spalten: int) -> np.ndarray:
    if typ == "F16":
        return roh.view(np.float16).astype(np.float64).reshape(zeilen, spalten)
    _, _, bb = quanten.NACH_NAME[typ]
    return quanten.entpacken_np(typ, roh.reshape(-1, bb)).reshape(zeilen, spalten).astype(np.float64)


def _silu64(g: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):          # e^-g für g = -65504: unendlich, silu dann -0
        return g / (1.0 + np.exp(-g))


def _fall(saat: int = 3) -> dict:
    """Acht geroutete Experten (gate/up IQ3_XXS, down IQ3_S) und ein geteilter Experte (F16), Breite 256, Zwischenbreite 256."""
    zw, hx, kk = 256, 256, 8
    rng = np.random.default_rng(saat)
    glu = [("IQ3_XXS", _bloecke("IQ3_XXS", zw, hx, saat * 100 + 2 * e), "IQ3_XXS", _bloecke("IQ3_XXS", zw, hx, saat * 100 + 2 * e + 1))
           for e in range(kk)] + [("F16", _bloecke("F16", zw, hx, saat * 100 + 50), "F16", _bloecke("F16", zw, hx, saat * 100 + 51))]
    runter = [("IQ3_S", _bloecke("IQ3_S", hx, zw, saat * 100 + 60 + e)) for e in range(kk)] + [("F16", _bloecke("F16", hx, zw, saat * 100 + 70))]
    p = rng.random(kk)
    gewicht = list((p / p.sum()).astype(np.float32)) + [np.float32(0.3)]
    return {"zw": zw, "hx": hx, "kk": kk, "x": rng.standard_normal(hx).astype(np.float32), "glu": glu, "runter": runter,
            "gewicht": gewicht, "art": [0] * kk + [1]}


# --- ohne Karte -------------------------------------------------------------------------------------------------------------------


@mit_kern
def test_silu_und_sigmoid_gegen_float64() -> None:
    rng = np.random.default_rng(1)
    v = np.concatenate([rng.uniform(-20, 20, 4088), [0.0, -0.0, 88.5, -88.5, 100.0, -100.0, 65504.0, -65504.0]]).astype(np.float16)
    n, sp = v.size, 8
    gate = np.zeros((n, sp), dtype=np.float32)
    gate[:, 0] = v.astype(np.float32)
    up = np.zeros((n, sp), dtype=np.float32)
    up[:, 0] = 1.0
    x = np.zeros(sp, dtype=np.float32)
    x[0] = 1.0
    h = nativ.quant_glu_nachbildung([("F16", _f16(gate), "F16", _f16(up))], n, sp, x)[0]
    ref = _silu64(v.astype(np.float64))
    fehler = np.abs(h - ref) / np.maximum(np.abs(ref), 1e-30)
    gross = np.abs(ref) > 1e-30
    assert float(fehler[gross].max()) < 1e-6, float(fehler[gross].max())
    assert float(np.abs(h - ref)[~gross].max()) < 1e-30
    assert h[v == 100.0][0] == 100.0 and h[v == 65504.0][0] == 65504.0 and h[v == -65504.0][0] == 0.0
    # NaN bleibt NaN
    gate[0, 0] = np.nan
    assert np.isnan(nativ.quant_glu_nachbildung([("F16", _f16(gate), "F16", _f16(up))], n, sp, x)[0, 0])
    # sigmoid über zq_runter: down = Einheitsspalte, h = Einheitsvektor, ein Eintrag mit art 1
    down = np.zeros((sp, sp), dtype=np.float32)
    down[:, 0] = 1.0
    he = np.zeros((1, sp), dtype=np.float32)
    he[0, 0] = 1.0
    for g in [-100.0, -30.0, -3.5, -0.25, 0.0, 0.25, 3.5, 30.0, 100.0]:
        y = nativ.quant_runter_nachbildung([("F16", _f16(down))], [g], [1], sp, sp, he)
        s64 = 1.0 / (1.0 + np.exp(-np.float64(np.float32(g))))
        assert np.all(np.abs(y - s64) <= 1e-6 * s64 + 1e-37), (g, y[0], s64)
    # art 0: Gewicht roh, Summe in fester Folge (exakt bei darstellbaren Werten)
    y = nativ.quant_runter_nachbildung([("F16", _f16(down)), ("F16", _f16(2 * down))], [0.5, -0.25], [0, 0], sp, sp,
                                       np.concatenate([he, he]))
    assert np.array_equal(y, np.full(sp, 0.0, dtype=np.float32))


@mit_kern
def test_buendel_gemischte_typen_gegen_float64() -> None:
    f = _fall()
    zw, hx, kk = f["zw"], f["hx"], f["kk"]
    h = nativ.quant_glu_nachbildung(f["glu"], zw, hx, f["x"])
    assert h.shape == (kk + 1, zw)
    x64 = f["x"].astype(np.float64)
    for e, (tg, g, tu, u) in enumerate(f["glu"]):
        ref = _silu64(_f64(tg, g, zw, hx) @ x64) * (_f64(tu, u, zw, hx) @ x64)
        assert float(np.abs(h[e] - ref).max() / np.abs(ref).max()) < 1e-5, e
    y = nativ.quant_runter_nachbildung(f["runter"], f["gewicht"], f["art"], hx, zw, h)
    ref = np.zeros(hx)
    for e, (td, d) in enumerate(f["runter"]):
        g = float(f["gewicht"][e])
        g = 1.0 / (1.0 + np.exp(-g)) if f["art"][e] else g
        ref += g * (_f64(td, d, hx, zw) @ h[e].astype(np.float64))
    assert y.shape == (hx,) and float(np.abs(y - ref).max() / np.abs(ref).max()) < 1e-5
    # feste Folge: wiederholbar
    assert np.array_equal(nativ.quant_runter_nachbildung(f["runter"], f["gewicht"], f["art"], hx, zw, h), y)


@mit_kern
def test_buendel_ablehnungen() -> None:
    f = _fall()
    zw, hx = f["zw"], f["hx"]
    with pytest.raises(nativ.NativFehler, match="1..16"):
        nativ.quant_glu_nachbildung([], zw, hx, f["x"])
    with pytest.raises(nativ.NativFehler, match="1..16"):
        nativ.quant_glu_nachbildung(f["glu"] * 2, zw, hx, f["x"])
    with pytest.raises(nativ.NativFehler, match="nachbildung: -1"):
        nativ.quant_glu_nachbildung(f["glu"], zw, 200, f["x"][:200])            # 200 kein Vielfaches der Blockgröße 256
    with pytest.raises(nativ.NativFehler, match="x hat"):
        nativ.quant_glu_nachbildung(f["glu"], zw, hx, f["x"][:8])
    h = np.zeros((len(f["runter"]), zw), dtype=np.float32)
    with pytest.raises(nativ.NativFehler, match="nachbildung: -1"):
        nativ.quant_runter_nachbildung(f["runter"], f["gewicht"], [2] * len(f["runter"]), hx, zw, h)   # Art 2 unbekannt
    with pytest.raises(nativ.NativFehler, match="Gewicht und Art"):
        nativ.quant_runter_nachbildung(f["runter"], f["gewicht"][:3], f["art"], hx, zw, h)


@pytest.fixture(scope="module")
def q8_uds7(probe: dict) -> dict:  # noqa: F811
    ziel = probe["basis"] / "probe-q8-uds7-buendel"
    beleg = konverter.konvertieren(probe["gguf"], ziel, faeden=1, quantisiert=True, begleit_aus=probe["hf"])
    assert beleg["urteil"] == "PASS"
    return {**probe, "uds7": ziel}


@mit_kern
def test_tempo_buendel_braucht_karte(q8_uds7: dict) -> None:
    assert "buendel" in lader.EXPERTEN_RECHNEN
    with pytest.raises(Uds7ModellFehler, match="CUDA-Karte"):
        lader.laden(q8_uds7["uds7"], tempo={"experten_rechnen": "buendel"})


# --- mit Karte --------------------------------------------------------------------------------------------------------------------


@mit_karte
def test_karte_bitgleich_zur_nachbildung() -> None:
    k = nativ.QuantKarte(0)
    try:
        assert k.buendel
        f = _fall(saat=7)
        zw, hx, n = f["zw"], f["hx"], len(f["glu"])
        dev = "cuda:0"
        strom = torch.cuda.current_stream(0).cuda_stream
        gk = [torch.from_numpy(g.copy()).to(dev) for _, g, _, _ in f["glu"]]
        uk = [torch.from_numpy(u.copy()).to(dev) for _, _, _, u in f["glu"]]
        dk = [torch.from_numpy(d.copy()).to(dev) for _, d in f["runter"]]
        xk = torch.from_numpy(f["x"]).to(dev)
        hk = torch.full((n, zw), float("nan"), device=dev)
        k.glu(strom, [a for a, _, _, _ in f["glu"]], [t.data_ptr() for t in gk], [b for _, _, b, _ in f["glu"]],
              [t.data_ptr() for t in uk], zw, hx, xk.data_ptr(), hk.data_ptr())
        gew = torch.tensor(np.array(f["gewicht"], dtype=np.float32), device=dev)
        yk = torch.full((hx,), float("nan"), device=dev)
        k.runter(strom, [a for a, _ in f["runter"]], [t.data_ptr() for t in dk], [gew.data_ptr() + 4 * i for i in range(n)], f["art"],
                 hx, zw, hk.data_ptr(), yk.data_ptr())
        torch.cuda.synchronize(0)
        h = nativ.quant_glu_nachbildung(f["glu"], zw, hx, f["x"])
        assert np.array_equal(hk.cpu().numpy().view(np.uint32), h.view(np.uint32)), "zq_glu nicht bitgleich"
        y = nativ.quant_runter_nachbildung(f["runter"], f["gewicht"], f["art"], hx, zw, h)
        assert np.array_equal(yk.cpu().numpy().view(np.uint32), y.view(np.uint32)), "zq_runter nicht bitgleich"
        # Ausrichtung: x und h zu 16 Bytes, dichte Gewichte zu 16, Gewichte zu 4; 17 Einträge abgelehnt
        tg = [a for a, _, _, _ in f["glu"]]
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.glu(strom, tg, [t.data_ptr() for t in gk], tg, [t.data_ptr() for t in uk], zw, hx, xk.data_ptr() + 4, hk.data_ptr())
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.glu(strom, tg, [t.data_ptr() for t in gk[:-1]] + [gk[-1].data_ptr() + 2], tg, [t.data_ptr() for t in uk], zw, hx,
                  xk.data_ptr(), hk.data_ptr())
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.runter(strom, [a for a, _ in f["runter"]], [t.data_ptr() for t in dk], [gew.data_ptr() + 2] * n, f["art"], hx, zw,
                     hk.data_ptr(), yk.data_ptr())
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.glu(strom, tg * 2, [t.data_ptr() for t in gk] * 2, tg * 2, [t.data_ptr() for t in uk] * 2, zw, hx, xk.data_ptr(),
                  hk.data_ptr())
    finally:
        k.close()


@mit_karte
def test_buendel_im_probemodell(q8_uds7: dict) -> None:
    ids = [5, 77, 200, 3, 41, 9, 120, 64]
    aus = {}
    for name in ("kern", "buendel", "buendel_dicht"):
        tempo = {"lese_faeden": 1, "experten_rechnen": name.split("_")[0]}
        if name.endswith("dicht"):
            tempo["dicht_rechnen"] = "kern"
        g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo=tempo)
        try:
            gw = g.netz.g
            with torch.no_grad():
                a = g.netz.vorwaerts(ids, alle=True).float().cpu()                 # Prefill: Rückfall auf den Weg 'kern'
                z = g.netz.neuer_zustand()
                s = torch.cat([g.netz.vorwaerts([i], z).float().cpu() for i in ids])
                z = g.netz.neuer_zustand()
                s2 = torch.cat([g.netz.vorwaerts([i], z).float().cpu() for i in ids])
            if name == "kern":
                assert gw.kern_zaehler["buendel"] == 0 and gw.kern_zaehler["buendel_rueckfall"] == 0
            else:
                assert gw.kern_zaehler["buendel"] == len(ids) * 2 * g.netz.n, gw.kern_zaehler
                assert gw.kern_zaehler["buendel_rueckfall"] == g.netz.n and gw.kern_zaehler["torch"] == 0
            assert torch.equal(s, s2), f"{name}: nicht wiederholbar"
            aus[name] = (a, s)
        finally:
            g.close()
    a, s = aus["kern"]
    for name in ("buendel", "buendel_dicht"):
        ab, sb = aus[name]
        if name == "buendel":
            assert torch.equal(ab, a), "Prefill im Bündel nicht der Weg 'kern'"
        rel = float((sb - s).abs().max() / s.abs().max())
        assert rel < 1e-5 and torch.equal(sb.argmax(-1), s.argmax(-1)), f"{name} weicht vom Weg 'kern' ab ({rel:.2e})"


@mit_karte
def test_logits_vergleich_mit_buendel(q8_uds7: dict) -> None:
    from uds7modell import benchmark

    ids = [5, 77, 200, 3, 41, 9, 120, 64, 7, 18, 250]
    lg = benchmark.logits_vergleich(q8_uds7["uds7"], q8_uds7["gguf"], ids, geraet="cuda:0", experten_rechnen="buendel", dicht_rechnen="kern")
    assert lg["experten_rechnen"] == "buendel" and lg["bitgleich"] and lg["schrittweise"]["bitgleich"], lg
    for schl in ("gegen_float32", "schrittweise_gegen_float32"):
        assert lg[schl]["rel_max"] < 1e-5 and lg[schl]["argmax_gleich"], (schl, lg[schl])
