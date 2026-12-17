"""Tests des Erzeugungsschritts als CUDA-Graph (/e1): alle Schichten in einer Aufzeichnung, feste Puffer für Faltung,
Deltaregel-Zustand und K/V-Cache, Position auf der Karte, Aufmerksamkeit über die Stellen bis zur Position.

Ohne Karte: Prüfungen der Tempo-Werte; die Einbettung im Arbeitsspeicher (`HostEinbettung`, Tempo einbettung rechner) entpackt
dieselben Zeilen wie das Blockgewicht; der Graph-Schritt lehnt ein Gerät ohne CUDA ab. Mit Karte (sonst übersprungen): Probemodell --
der Graph je Schritt gleich dem Weg `vorwaerts`: mit der Aufmerksamkeit 'laenge' (Vorgabe, Kern mit der Länge pos+1) bitgleich, Logits
und Zustände; mit 'maske' (Fenster mit Maske, andere Summenfolge) innerhalb 1e-5 relativ, argmax gleich; über mehrere Fenster (je
Fenster eine Aufzeichnung), wiederverwendet für eine zweite Folge ohne neue Aufzeichnung; unbekannte Aufmerksamkeit abgelehnt; im
Erzeugen gleiche Antworten wie ohne Graph; Ablehnung, wenn nicht alle Expertenschichten fest liegen; der K/V-Puffer nach Bedarf
(GRAPH_STELLEN, ein größerer Bedarf ersetzt den Schritt); einbettung rechner bitgleich zur Einbettung auf der Karte, auch mit Graph;
der Logits-Vergleich des Benchmarks mit Graph schrittweise bitgleich zur Quelle."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_uds7modell_expertentabelle import mit_karte, q8_uds7  # noqa: F401  (Fixture des Q8-Probemodells als UDS7)
from test_uds7modell_gguf import (
    probe,  # noqa: F401  (Fixture des Probemodells)
    zufallsbloecke,
)
from uds7modell import lader, quanten
from uds7modell.bauarten import qwen35moe
from uds7modell.fehler import BauartFehler, Uds7ModellFehler

torch.set_num_threads(1)

TEMPO = {"lese_faeden": 1, "experten_rechnen": "buendel", "dicht_rechnen": "kern", "dicht_als": "bloecke", "experten_tabelle": "karte",
         "karte_experten": 10 ** 6}


def test_tempo_graph_pruefungen(q8_uds7: dict) -> None:  # noqa: F811
    assert lader.GRAPH == ("aus", "karte") and lader.TEMPO_VORGABE["graph"] == "aus"
    with pytest.raises(Uds7ModellFehler, match="graph 'x'"):
        lader.laden(q8_uds7["uds7"], tempo={"graph": "x"})
    with pytest.raises(Uds7ModellFehler, match="graph karte braucht experten_tabelle karte"):
        lader.laden(q8_uds7["uds7"], tempo={"graph": "karte"})


def test_tempo_einbettung_pruefungen(q8_uds7: dict) -> None:  # noqa: F811
    assert lader.EINBETTUNG == ("karte", "rechner") and lader.TEMPO_VORGABE["einbettung"] == "karte" and lader.GRAPH_STELLEN == 1024
    with pytest.raises(Uds7ModellFehler, match="einbettung 'x'"):
        lader.laden(q8_uds7["uds7"], tempo={"einbettung": "x"})
    with pytest.raises(Uds7ModellFehler, match="einbettung rechner braucht dicht_als bloecke"):
        lader.laden(q8_uds7["uds7"], tempo={"einbettung": "rechner"})


def test_graph_nur_auf_karte() -> None:
    netz = SimpleNamespace(geraet=torch.device("cpu"), rechnen=torch.float32)
    with pytest.raises(BauartFehler, match="nur auf einer CUDA-Karte"):
        qwen35moe.GraphSchritt(netz, 64)
    assert qwen35moe.GraphSchritt.AUFMERKSAMKEIT == "laenge"


@pytest.mark.parametrize("typ", ["Q6_K", "Q8_0"])
def test_host_einbettung_zeilen(typ: str) -> None:
    _, wb, bb = quanten.NACH_NAME[typ]
    zeilen, spalten = 9, 2 * wb
    roh = torch.from_numpy(zufallsbloecke(typ, zeilen * 2, saat=3).reshape(zeilen, 2 * bb))
    w = lader.Blockgewicht(typ, roh, (zeilen, spalten))
    h = lader.HostEinbettung(typ, roh.clone(), (zeilen, spalten), "cpu")
    assert h.to("cuda:0") is h and h.device.type == "cpu" and h.nbytes == w.nbytes
    idx = torch.tensor([8, 0, 3, 3])
    a, b = h.zeilen_entpacken(idx), w.zeilen_entpacken(idx)
    assert a.dtype == torch.float32 and tuple(a.shape) == (4, spalten) and torch.equal(a, b)
    assert torch.equal(h.to(torch.float32), w.to(torch.float32))
    assert np.isfinite(a.numpy()).all()


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


def _gleich(art: str, a: torch.Tensor, b: torch.Tensor, grenze: float) -> bool:
    """'laenge': bitgleich; 'maske': innerhalb `grenze` relativ."""
    return torch.equal(a, b) if art == "laenge" else _rel(a, b) < grenze


@mit_karte
@pytest.mark.parametrize("art", ["laenge", "maske"])
def test_graph_gleich_vorwaerts(q8_uds7: dict, monkeypatch: pytest.MonkeyPatch, art: str) -> None:  # noqa: F811
    monkeypatch.setattr(qwen35moe.GraphSchritt, "FENSTER", 8)       # mehrere Fenster, je eine Aufzeichnung
    monkeypatch.setattr(qwen35moe.GraphSchritt, "AUFMERKSAMKEIT", art)
    prompt = [5, 77, 200, 3]
    folge = [41, 9, 120, 64, 7, 18, 250, 11, 33, 2, 99, 150, 60, 8, 21, 70]
    g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo=TEMPO)
    try:
        netz = g.netz
        assert not getattr(netz, "graph_an", False)
        with torch.no_grad():
            z = netz.neuer_zustand()
            netz.vorwaerts(prompt, z)
            soll = [netz.vorwaerts([t], z).float().cpu() for t in folge]
            for runde in range(2):                                      # zweite Runde: dieselben Aufzeichnungen, neuer Zustand
                z2 = netz.neuer_zustand()
                netz.vorwaerts(prompt, z2)
                gs = netz.graph_schritt(z2, 64)
                ist = [gs(t).float().cpu().clone() for t in folge]
                assert gs.art == art
                for i, (a, b) in enumerate(zip(ist, soll)):
                    assert _gleich(art, a, b, 1e-5), (runde, i, _rel(a, b))
                    assert torch.equal(a.argmax(-1), b.argmax(-1)), (runde, i)
                # Stellen 4..19 liegen in den Fenstern 8, 16 und 24
                assert gs.zaehler["aufzeichnungen"] == 3 and gs.n == len(prompt) + len(folge), gs.zaehler
                assert int(gs.pos.item()) == gs.n
                for s, buf in enumerate(gs.puffer):
                    if "s" in buf:
                        assert _gleich(art, buf["s"].cpu(), z[s]["s"].float().cpu(), 1e-4), s
                        assert _gleich(art, buf["faltung"].cpu(), z[s]["faltung"].cpu(), 1e-4), s
                    else:
                        n = gs.n
                        assert _gleich(art, buf["k"][:, :, :n].cpu(), z[s]["k"].cpu(), 1e-4), s
                        assert _gleich(art, buf["v"][:, :, :n].cpu(), z[s]["v"].cpu(), 1e-4), s
        assert gs.zaehler["schritte"] == 2 * len(folge)
        assert g.netz.g.tabelle_pruefen() == 0
    finally:
        g.close()


@mit_karte
def test_graph_aufmerksamkeit_unbekannt(q8_uds7: dict, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(qwen35moe.GraphSchritt, "AUFMERKSAMKEIT", "x")
    g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo=TEMPO)
    try:
        z = g.netz.neuer_zustand()
        with torch.no_grad():
            g.netz.vorwaerts([5, 77], z)
        with pytest.raises(BauartFehler, match="Aufmerksamkeit 'x'"):
            g.netz.graph_schritt(z, 64)
    finally:
        g.close()


@mit_karte
def test_graph_im_erzeugen(q8_uds7: dict) -> None:  # noqa: F811
    nachricht = [{"role": "user", "content": "hallo"}]
    optionen = {"num_predict": 6, "seed": 1, "temperature": 0}
    texte = {}
    for graph in ("aus", "karte"):
        g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo={**TEMPO, "graph": graph})
        try:
            assert bool(getattr(g.netz, "graph_an", False)) == (graph == "karte")
            texte[graph] = [g.antworten(nachricht, optionen=optionen)["text"] for _ in range(2)]
            if graph == "karte":
                gs = next(iter(g.netz._graphen.values()))
                assert gs.zaehler["aufzeichnungen"] == 1 and gs.zaehler["schritte"] > 0, gs.zaehler
        finally:
            g.close()
    assert texte["karte"] == texte["aus"], texte
    # K/V-Puffer nach Bedarf: kurze Antwort -> GRAPH_STELLEN Stellen; braucht eine Antwort mehr (num_predict), ersetzt ein größerer Schritt
    g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo={**TEMPO, "graph": "karte"})
    try:
        g.antworten(nachricht, optionen=optionen)
        assert [x.ctx for x in g.netz._graphen.values()] == [lader.GRAPH_STELLEN]
        g.antworten(nachricht, optionen={**optionen, "num_predict": lader.GRAPH_STELLEN + 10, "num_ctx": 4 * lader.GRAPH_STELLEN})
        assert [x.ctx for x in g.netz._graphen.values()] == [2 * lader.GRAPH_STELLEN]
        g.antworten(nachricht, optionen=optionen)                      # kleiner Bedarf: der größere Schritt bleibt
        assert [x.ctx for x in g.netz._graphen.values()] == [2 * lader.GRAPH_STELLEN]
    finally:
        g.close()
    with pytest.raises(Uds7ModellFehler, match="alle .* Expertenschichten fest"):
        lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo={**TEMPO, "graph": "karte", "fest_schichten": 1})


@mit_karte
def test_einbettung_rechner_bitgleich(q8_uds7: dict) -> None:  # noqa: F811
    ids = [5, 77, 200, 3, 41, 9, 120, 64]
    nachricht = [{"role": "user", "content": "hallo"}]
    optionen = {"num_predict": 6, "seed": 1, "temperature": 0}
    erg = {}
    for einbettung in ("karte", "rechner"):
        g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo={**TEMPO, "graph": "karte", "einbettung": einbettung})
        try:
            eigener_kopf = g.netz.g.hat("lm_head.weight")
            rb = g.tempo["dicht_bloecke"]["einbettung_rechner_bytes"]
            if einbettung == "rechner" and eigener_kopf:
                assert isinstance(g.netz.emb, lader.HostEinbettung) and g.netz.emb.device.type == "cpu" and rb == g.netz.emb.nbytes > 0
            else:
                assert not isinstance(g.netz.emb, lader.HostEinbettung) and rb == 0, (einbettung, eigener_kopf, rb)
            with torch.no_grad():
                z = g.netz.neuer_zustand()
                schritte = torch.cat([g.netz.vorwaerts([i], z).float().cpu() for i in ids])
                alle = g.netz.vorwaerts(ids, alle=True).float().cpu()
            erg[einbettung] = (schritte, alle, g.antworten(nachricht, optionen=optionen)["text"])
        finally:
            g.close()
    for i in range(3):
        a, b = erg["karte"][i], erg["rechner"][i]
        assert (a == b) if isinstance(a, str) else torch.equal(a, b), i


@mit_karte
def test_logits_vergleich_mit_graph(q8_uds7: dict) -> None:  # noqa: F811
    from uds7modell import benchmark

    ids = [5, 77, 200, 3, 41, 9, 120, 64, 7, 18, 250]
    lg = benchmark.logits_vergleich(q8_uds7["uds7"], q8_uds7["gguf"], ids, geraet="cuda:0", experten_rechnen="buendel", dicht_rechnen="kern",
                                    dicht_als="bloecke", experten_tabelle="karte", graph="karte", karte_experten=10 ** 6,
                                    einbettung="rechner")
    assert lg["einbettung"] == "rechner" and lg["graph"] == "karte" and lg["tabelle_fehler"] == 0 and lg["bitgleich"], lg
    sw = lg["schrittweise"]
    assert sw["bitgleich"] and sw["argmax_gleich"] and sw["max_abs"] == 0, sw
    assert lg["schrittweise_gegen_float32"]["rel_max"] < 1e-5 and lg["schrittweise_gegen_float32"]["argmax_gleich"], lg
