"""Tests der Expertentabelle: das MoE-Bündel liest Nummern und Gewichte des Routers selbst von der Karte und die Adressen
der Experten aus einer Tabelle auf der Karte (zq_glu_tab, zq_runter_tab; Bibliothek udisco_karte ab UDiSCo 1.42.8) -- kein Abgleich
mit dem Rechner je Schicht.

Ohne Karte: Nachbildung der Tabelle bitgleich zur Nachbildung des Bündels (gleiche Summenfolge), Fehlerbits (Nummer außerhalb, leerer
Eintrag) mit Eintrag 0 bzw. ausgelassen, Ablehnungen, `ExpertenPager.fest_laden` auf dem Rechner (Sichten gleich den Experten der
Ablage, Tabelle gleich deren Adressen), Tempo-Prüfungen. Mit Karte (sonst übersprungen): Karte bitgleich zur Nachbildung samt
Fehlerwort und Ablehnungen; im Probemodell `experten_tabelle='karte'` bitgleich zum Bündel (alle bzw. eine feste Schicht), Zähler,
herbeigeführter Fehler (leere Tabelle) gemeldet und die Antwort verworfen."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from test_uds7modell_gguf import probe, zufallsbloecke  # noqa: F401  (Fixture des Probemodells)
from uds7modell import ablage, konverter, lader, nativ, quanten
from uds7modell.fehler import Uds7ModellFehler

torch.set_num_threads(1)


def _tabelle_da() -> str | None:
    try:
        lib = nativ.quant_bibliothek()
    except nativ.NativFehler as f:
        return str(f)
    if not hasattr(lib, "udisco_quant_glu_tab_nachbildung"):
        return "Kartenbibliothek vor UDiSCo 1.42.8 (ohne Expertentabelle)"
    return None


GRUND = _tabelle_da()
mit_kern = pytest.mark.skipif(GRUND is not None, reason=f"Expertentabelle fehlt: {GRUND}")
mit_karte = pytest.mark.skipif(GRUND is not None or not torch.cuda.is_available() or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                               reason="Expertentabelle oder CUDA-Karte fehlt oder Karte gesperrt (ZENITH_TEST_OHNE_KARTE)")


def _f16(werte: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(werte, dtype=np.float32).astype(np.float16).view(np.uint8)


def _bloecke(typ: str, zeilen: int, spalten: int, saat: int) -> np.ndarray:
    if typ == "F16":
        return _f16(np.random.default_rng(saat).standard_normal((zeilen, spalten)) * 0.05)
    _, w, _ = quanten.NACH_NAME[typ]
    return zufallsbloecke(typ, n=zeilen * spalten // w, saat=saat)


def _fall(saat: int = 3, experten: int = 12) -> dict:
    """Zwölf Experten (gate/up IQ3_XXS, down IQ3_S, Breite und Zwischenbreite 256), acht Nummern in ungeordneter Folge, geteilter
    Experte F16 mit Tor-Logit."""
    zw, hx = 256, 256
    rng = np.random.default_rng(saat)
    tabelle = [(_bloecke("IQ3_XXS", zw, hx, saat * 1000 + 3 * j), _bloecke("IQ3_XXS", zw, hx, saat * 1000 + 3 * j + 1),
                _bloecke("IQ3_S", hx, zw, saat * 1000 + 3 * j + 2)) for j in range(experten)]
    geteilt = [("F16", _bloecke("F16", zw, hx, saat * 1000 + 900)), ("F16", _bloecke("F16", zw, hx, saat * 1000 + 901)),
               ("F16", _bloecke("F16", hx, zw, saat * 1000 + 902))]
    ids = [9, 2, 11, 0, 5, 7, 3, 10]
    p = rng.random(len(ids))
    return {"zw": zw, "hx": hx, "tabelle": tabelle, "typen": ["IQ3_XXS", "IQ3_XXS", "IQ3_S"], "geteilt": geteilt, "ids": ids,
            "gewichte": list((p / p.sum()).astype(np.float32)), "tor": np.float32(-0.4), "x": rng.standard_normal(hx).astype(np.float32)}


def _buendel(f: dict, ids: list[int], mit_geteilt: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Dasselbe über das Bündel (zq_glu/zq_runter-Nachbildung) mit den Experten in der Folge der Nummern."""
    tg, tu, td = f["typen"]
    glu = [(tg, f["tabelle"][j][0], tu, f["tabelle"][j][1]) for j in ids]
    runter = [(td, f["tabelle"][j][2]) for j in ids]
    gew = [f["gewichte"][f["ids"].index(j)] for j in ids]
    art = [0] * len(ids)
    if mit_geteilt:
        (ag, g), (au, u), (ad, d) = f["geteilt"]
        glu.append((ag, g, au, u))
        runter.append((ad, d))
        gew.append(f["tor"])
        art.append(1)
    h = nativ.quant_glu_nachbildung(glu, f["zw"], f["hx"], f["x"])
    return h, nativ.quant_runter_nachbildung(runter, gew, art, f["hx"], f["zw"], h)


def _gleich(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(np.ascontiguousarray(a, dtype=np.float32).view(np.uint32),
                                                 np.ascontiguousarray(b, dtype=np.float32).view(np.uint32))


# --- ohne Karte -------------------------------------------------------------------------------------------------------------------


@mit_kern
def test_tabelle_bitgleich_zum_buendel() -> None:
    f = _fall()
    zw, hx = f["zw"], f["hx"]
    h, fe = nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], zw, hx, f["x"], geteilt=f["geteilt"])
    hb, yb = _buendel(f, f["ids"])
    assert fe == 0 and _gleich(h, hb), "zq_glu_tab weicht vom Bündel ab"
    y, fe = nativ.quant_runter_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], f["gewichte"], hx, zw, h, geteilt=f["geteilt"],
                                               tor=float(f["tor"]))
    assert fe == 0 and _gleich(y, yb), "zq_runter_tab weicht vom Bündel ab"
    # ohne geteilten Experten: k Einträge, Summe nur über die gerouteten
    h0, _ = nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], zw, hx, f["x"])
    hb0, yb0 = _buendel(f, f["ids"], mit_geteilt=False)
    y0, _ = nativ.quant_runter_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], f["gewichte"], hx, zw, h0)
    assert h0.shape == (len(f["ids"]), zw) and _gleich(h0, hb0) and _gleich(y0, yb0)
    # Folge zählt: dieselben Nummern sortiert ergeben dieselben Einträge, nur umgeordnet
    s = sorted(f["ids"])
    hs, _ = nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], s, zw, hx, f["x"], geteilt=f["geteilt"])
    assert _gleich(hs[:-1], h[[f["ids"].index(j) for j in s]]) and _gleich(hs[-1], h[-1])


@mit_kern
def test_tabelle_fehlerbits() -> None:
    f = _fall(saat=5)
    zw, hx = f["zw"], f["hx"]
    tab = list(f["tabelle"])
    tab[7] = None                                                    # Experte 7 fehlt (leerer Eintrag)
    ids = list(f["ids"])
    ids[2] = 12                                                      # Nummer außerhalb von 0..11
    h, fe = nativ.quant_glu_tab_nachbildung(tab, f["typen"], ids, zw, hx, f["x"], geteilt=f["geteilt"])
    assert fe == 3, fe
    p7 = ids.index(7)
    assert not h[2].any() and not h[p7].any(), "Einträge mit Fehler nicht 0"
    gut = [j for i, j in enumerate(ids) if i not in (2, p7)]
    hb, yb = _buendel(f, gut)
    assert _gleich(np.delete(h, [2, p7], axis=0), hb)
    y, fe = nativ.quant_runter_tab_nachbildung(tab, f["typen"], ids, [f["gewichte"][f["ids"].index(j)] if j in f["ids"] else 1.0
                                                                       for j in ids], hx, zw, h, geteilt=f["geteilt"], tor=float(f["tor"]))
    assert fe == 3 and _gleich(y, yb), "Einträge mit Fehler nicht ausgelassen"
    # einzelne Bits
    _, fe = nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], [-1] + f["ids"][1:], zw, hx, f["x"])
    assert fe == 1
    _, fe = nativ.quant_glu_tab_nachbildung(tab, f["typen"], f["ids"], zw, hx, f["x"])
    assert fe == 2


@mit_kern
def test_tabelle_ablehnungen() -> None:
    f = _fall()
    zw, hx = f["zw"], f["hx"]
    with pytest.raises(nativ.NativFehler, match="1..256"):
        nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], [], zw, hx, f["x"])
    with pytest.raises(nativ.NativFehler, match="1..256"):
        nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], [0] * 257, zw, hx, f["x"])
    with pytest.raises(nativ.NativFehler, match="nachbildung: -1"):           # geroutete Experten dicht: abgelehnt
        nativ.quant_glu_tab_nachbildung([tuple(a for _, a in f["geteilt"])], ["F16", "F16", "F16"], [0], zw, hx, f["x"])
    with pytest.raises(nativ.NativFehler, match="nachbildung: -1"):           # 200 kein Vielfaches der Blockgröße 256
        nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], zw, 200, f["x"][:200])
    with pytest.raises(nativ.NativFehler, match="x hat"):
        nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], zw, hx, f["x"][:8])
    h = np.zeros((len(f["ids"]) + 1, zw), dtype=np.float32)
    with pytest.raises(nativ.NativFehler, match="je einem Gewicht"):
        nativ.quant_runter_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], f["gewichte"][:3], hx, zw, h)


@pytest.fixture(scope="module")
def q8_uds7(probe: dict) -> dict:  # noqa: F811
    ziel = probe["basis"] / "probe-q8-uds7-tabelle"
    beleg = konverter.konvertieren(probe["gguf"], ziel, faeden=1, quantisiert=True, begleit_aus=probe["hf"])
    assert beleg["urteil"] == "PASS"
    return {**probe, "uds7": ziel}


def test_pager_fest_laden_auf_dem_rechner(q8_uds7: dict) -> None:
    m = ablage.Uds7Modell(q8_uds7["uds7"])
    try:
        pager = lader.ExpertenPager(m, lese_faeden=2)
        s = m.schichten_mit_experten()[0]
        abl = m.ablage(s)
        tab = pager.fest_laden(s, "cpu")
        n = int(abl.n)
        assert tuple(tab.shape) == (n, 3) and tab.dtype == torch.int64
        info = pager.fest_info()
        schritt = [(b + 15) // 16 * 16 for b in abl.roh_bytes]
        assert info["schichten"] == [s] and info["experten"] == n and info["bytes"] == n * sum(schritt)
        assert pager.zaehler["experten_gelesen"] == n
        vor = dict(pager.zaehler)
        js = [n - 1, 0, n // 2]
        aus = pager.holen(s, js)
        assert pager.zaehler["anfragen"] == vor["anfragen"] + 3 and pager.zaehler["ram_treffer"] == vor["ram_treffer"] + 3
        assert pager.zaehler["experten_gelesen"] == vor["experten_gelesen"], "fest gelegte Experten erneut gelesen"
        for j in js:
            soll = abl.experte(j)
            for r in range(3):
                v = aus[j][r]
                assert v.is_contiguous() and v.data_ptr() % 16 == 0
                assert np.array_equal(v.numpy(), soll[r].reshape(-1).view(np.uint8)), (j, r)
                assert int(tab[j, r]) == v.data_ptr(), "Tabelle zeigt nicht auf den Experten"
        # andere Schichten gehen weiter über die LRU-Stufen
        s2 = m.schichten_mit_experten()[1]
        pager.holen(s2, [0])
        assert pager.zaehler["experten_gelesen"] == vor["experten_gelesen"] + 1
        pager.close()
        assert pager.fest_info()["schichten"] == []
    finally:
        m.close()


def test_tempo_tabelle_pruefungen(q8_uds7: dict) -> None:
    assert lader.EXPERTEN_TABELLE == ("aus", "karte") and lader.TEMPO_VORGABE["experten_tabelle"] == "aus"
    with pytest.raises(Uds7ModellFehler, match="experten_tabelle 'x'"):
        lader.laden(q8_uds7["uds7"], tempo={"experten_tabelle": "x"})
    with pytest.raises(Uds7ModellFehler, match="braucht experten_rechnen buendel"):
        lader.laden(q8_uds7["uds7"], tempo={"experten_tabelle": "karte", "experten_rechnen": "kern"})
    with pytest.raises(Uds7ModellFehler, match="kartenweg aus"):
        lader.laden(q8_uds7["uds7"], tempo={"experten_tabelle": "karte", "experten_rechnen": "buendel", "kartenweg": "nachbildung"})
    for falsch in (-1, True, 1.5, "2"):
        with pytest.raises(Uds7ModellFehler, match="fest_schichten"):
            lader.laden(q8_uds7["uds7"], tempo={"fest_schichten": falsch})
    with pytest.raises(Uds7ModellFehler, match="CUDA-Karte"):
        lader.laden(q8_uds7["uds7"], tempo={"experten_tabelle": "karte", "experten_rechnen": "buendel"})


# --- mit Karte --------------------------------------------------------------------------------------------------------------------


@mit_karte
def test_karte_bitgleich_zur_nachbildung() -> None:
    k = nativ.QuantKarte(0)
    try:
        assert k.tabelle
        f = _fall(saat=7)
        zw, hx, kk = f["zw"], f["hx"], len(f["ids"])
        dev = "cuda:0"
        strom = torch.cuda.current_stream(0).cuda_stream
        exp = [tuple(torch.from_numpy(a.copy()).to(dev) for a in e) for e in f["tabelle"]]
        tab = torch.tensor([[t.data_ptr() for t in e] for e in exp], dtype=torch.int64, device=dev)
        ger = [torch.from_numpy(a.copy()).to(dev) for _, a in f["geteilt"]]
        ids = torch.tensor(f["ids"], dtype=torch.int64, device=dev)
        gew = torch.tensor(np.array(f["gewichte"], dtype=np.float32), device=dev)
        tor = torch.tensor([f["tor"]], dtype=torch.float32, device=dev)
        fehler = torch.zeros(1, dtype=torch.int32, device=dev)
        xk = torch.from_numpy(f["x"]).to(dev)
        hk = torch.full((kk + 1, zw), float("nan"), device=dev)
        yk = torch.full((hx,), float("nan"), device=dev)
        auftrag = [tab.data_ptr(), ids.data_ptr(), gew.data_ptr(), tor.data_ptr(), fehler.data_ptr(), *(t.data_ptr() for t in ger)]
        typen = [*f["typen"], "F16", "F16", "F16"]
        k.glu_tab(strom, auftrag, typen, len(exp), kk, zw, hx, xk.data_ptr(), hk.data_ptr())
        k.runter_tab(strom, auftrag, typen, len(exp), kk, hx, zw, hk.data_ptr(), yk.data_ptr())
        torch.cuda.synchronize(0)
        h, _ = nativ.quant_glu_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], zw, hx, f["x"], geteilt=f["geteilt"])
        y, _ = nativ.quant_runter_tab_nachbildung(f["tabelle"], f["typen"], f["ids"], f["gewichte"], hx, zw, h, geteilt=f["geteilt"],
                                                  tor=float(f["tor"]))
        assert int(fehler.item()) == 0
        assert _gleich(hk.cpu().numpy(), h), "zq_glu_tab nicht bitgleich"
        assert _gleich(yk.cpu().numpy(), y), "zq_runter_tab nicht bitgleich"
        # Fehlerwort auf der Karte: Nummer außerhalb (Bit 1) und leerer Eintrag (Bit 2), Einträge 0 bzw. ausgelassen
        ids2 = torch.tensor([12] + f["ids"][1:], dtype=torch.int64, device=dev)
        tab2 = tab.clone()
        tab2[f["ids"][1]] = 0
        auftrag2 = [tab2.data_ptr(), ids2.data_ptr(), *auftrag[2:]]
        k.glu_tab(strom, auftrag2, typen, len(exp), kk, zw, hx, xk.data_ptr(), hk.data_ptr())
        k.runter_tab(strom, auftrag2, typen, len(exp), kk, hx, zw, hk.data_ptr(), yk.data_ptr())
        torch.cuda.synchronize(0)
        assert int(fehler.item()) == 3
        tabn = [None if j == f["ids"][1] else e for j, e in enumerate(f["tabelle"])]
        h2, f2 = nativ.quant_glu_tab_nachbildung(tabn, f["typen"], [12] + f["ids"][1:], zw, hx, f["x"], geteilt=f["geteilt"])
        y2, _ = nativ.quant_runter_tab_nachbildung(tabn, f["typen"], [12] + f["ids"][1:], f["gewichte"], hx, zw, h2, geteilt=f["geteilt"],
                                                   tor=float(f["tor"]))
        assert f2 == 3 and _gleich(hk.cpu().numpy(), h2) and _gleich(yk.cpu().numpy(), y2)
        # Ablehnungen: x nicht zu 16 Bytes, dichte geroutete Typen, k 0, Tabelle nicht zu 8 Bytes
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.glu_tab(strom, auftrag, typen, len(exp), kk, zw, hx, xk.data_ptr() + 4, hk.data_ptr())
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.glu_tab(strom, auftrag, ["F16"] * 6, len(exp), kk, zw, hx, xk.data_ptr(), hk.data_ptr())
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.runter_tab(strom, auftrag, typen, len(exp), 0, hx, zw, hk.data_ptr(), yk.data_ptr())
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.glu_tab(strom, [auftrag[0] + 4, *auftrag[1:]], typen, len(exp), kk, zw, hx, xk.data_ptr(), hk.data_ptr())
    finally:
        k.close()


def _schritte(g: lader.GeladenesModell, ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        z = g.netz.neuer_zustand()
        return torch.cat([g.netz.vorwaerts([i], z).float().cpu() for i in ids])


@mit_karte
def test_tabelle_im_probemodell(q8_uds7: dict) -> None:
    ids = [5, 77, 200, 3, 41, 9, 120, 64]
    basis = {"lese_faeden": 1, "experten_rechnen": "buendel", "dicht_rechnen": "kern"}
    g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo=basis)
    try:
        soll = _schritte(g, ids)
        n = g.netz.n
    finally:
        g.close()
    for fest in (None, 1):
        g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo={**basis, "experten_tabelle": "karte", "fest_schichten": fest})
        try:
            gw = g.netz.g
            nf = n if fest is None else 1
            assert len(g.tempo["experten_tabelle"]["schichten"]) == nf and len(gw.tabellen) == nf, g.tempo["experten_tabelle"]
            s1 = _schritte(g, ids)
            s2 = _schritte(g, ids)
            assert torch.equal(s1, soll), f"fest {fest}: nicht bitgleich zum Bündel"
            assert torch.equal(s1, s2), f"fest {fest}: nicht wiederholbar"
            assert gw.kern_zaehler["tabelle"] == len(ids) * 2 * nf, gw.kern_zaehler
            assert gw.kern_zaehler["buendel"] == len(ids) * 2 * (n - nf), gw.kern_zaehler
            assert gw.tabelle_pruefen() == 0
            erg = g.antworten([{"role": "user", "content": "hallo"}], optionen={"num_predict": 3, "seed": 1, "temperature": 0})
            assert erg["fertig_grund"] in ("stop", "length")
            # herbeigeführter Fehler: Tabelle der ersten festen Schicht leeren -- jede Nummer trifft einen leeren Eintrag (Bit 2)
            s0 = min(gw.tabellen)
            gw.tabellen[s0].zero_()
            _schritte(g, ids[:2])
            assert gw.tabelle_pruefen() == 2 and gw.tabelle_pruefen() == 0, "Fehler nicht gemeldet oder nicht zurückgesetzt"
            with pytest.raises(Uds7ModellFehler, match="Expertentabelle meldet Fehler"):
                g.antworten([{"role": "user", "content": "hallo"}], optionen={"num_predict": 2, "seed": 1, "temperature": 0})
        finally:
            g.close()


@mit_karte
def test_logits_vergleich_mit_tabelle(q8_uds7: dict) -> None:
    from uds7modell import benchmark

    ids = [5, 77, 200, 3, 41, 9, 120, 64, 7, 18, 250]
    lg = benchmark.logits_vergleich(q8_uds7["uds7"], q8_uds7["gguf"], ids, geraet="cuda:0", experten_rechnen="buendel", dicht_rechnen="kern",
                                    dicht_als="bloecke", experten_tabelle="karte")
    assert lg["experten_tabelle"] == "karte" and lg["tabelle_schichten"] > 0 and lg["tabelle_fehler"] == 0, lg
    assert lg["bitgleich"] and lg["schrittweise"]["bitgleich"], lg
    for schl in ("gegen_float32", "schrittweise_gegen_float32"):
        assert lg[schl]["rel_max"] < 1e-5 and lg[schl]["argmax_gleich"], (schl, lg[schl])


def test_benchmark_zaehlt_verworfene_antworten(q8_uds7: dict, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Auflage b8 (10.12.2026): eine wegen des Fehlerworts verworfene Antwort steht im Benchmark-JSON mit Anzahl und Bits; sie zählt
    nicht in die Token/s, und die Messung gilt nicht als wiederholbar. Herbeigeführt: die erste Antwort meldet Bit 2."""
    import json
    from pathlib import Path

    from uds7modell import benchmark
    from uds7modell.fehler import TabellenFehler

    echt = lader.GeladenesModell.antworten
    aufrufe = []

    def antworten(self, *a, **k):
        aufrufe.append(1)
        if len(aufrufe) == 1:
            raise TabellenFehler(2, "Expertentabelle meldet Fehler (Bits 2) -- Antwort verworfen (Testfall)")
        return echt(self, *a, **k)

    monkeypatch.setattr(lader.GeladenesModell, "antworten", antworten)
    p = benchmark.messen(q8_uds7["uds7"], aus=tmp_path, prompts=["Hallo", "Wie geht es?"], optionen={"num_predict": 2},
                         tempo={"lese_faeden": 1}, mit_lesezeit=False)
    t = json.loads(Path(p["dateien"]["json"]).read_text(encoding="utf-8"))["tabelle"]
    assert t["verworfen"] == 1 and t["bits_oder"] == 2 and t["verworfene"] == [{"prompt": "Hallo", "wiederholung": 0, "bits": 2}], t
    assert [a["prompt"] for a in p["antworten"]] == ["Wie geht es?"] and p["wiederholbar"] is False
    assert "verworfene Antworten 1 (Bits 2)" in Path(p["dateien"]["markdown"]).read_text(encoding="utf-8")
