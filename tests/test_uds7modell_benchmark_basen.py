"""Benchmark-Tabelle: Referenzzeile und Vergleichszeilen mitteln Prefill und Erzeugen auf derselben Basis (alle / warm).

Befund 11.12.2026 (qwen4-A/B): die .md-Tabelle mittelte die Referenzzeile über alle Antworten, die Ollama-Zeile nur über die
warmen; der Ollama-Prefill erschien mit 299,8 statt 209,5 Token/s (alle) und lag scheinbar vor dem ggml-Weg.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "referenz"))

from uds7modell import benchmark


def _antworten(kalt: float, warm: float, erzeugen_kalt: float, erzeugen_warm: float) -> list[dict]:
    return [{"prompt": "p", "wiederholung": w, "prefill_token_je_s": kalt if w == 0 else warm,
             "token_je_s": erzeugen_kalt if w == 0 else erzeugen_warm, "tokens_prompt": 4, "tokens_antwort": 8,
             "pager": {"antwort": {"experten_gelesen": 0}, "je_token": {}}} for w in (0, 1)]


def _protokoll() -> dict:
    return {"modell": {"name": "ref", "format": "uds7", "quantisierung": "q"}, "zeit": "t", "geraet": "cuda:0",
            "bibliothek": {"stand": "s"}, "werkzeug": {"version": "v"}, "torch": "x", "optionen": {}, "prompts": ["p"],
            "wiederholungen": 2, "laden": {"s": 1.0}, "datei": {"bytes": 1, "archive": 1, "roh_bytes": 1, "quote": 1, "quelle_bytes": 1},
            "antworten": _antworten(100.0, 300.0, 10.0, 30.0),
            "vergleich": [{"modell": "ollama", "antworten": _antworten(100.0, 300.0, 10.0, 30.0)}]}


def test_tempo_basen_alle_und_warm():
    tb = benchmark.tempo_basen(_antworten(100.0, 300.0, 10.0, 30.0))
    assert tb == {"prefill_alle": 200.0, "prefill_warm": 300.0, "erzeugen_alle": 20.0, "erzeugen_warm": 30.0}


def test_tempo_basen_ohne_wiederholung_warm_gleich_alle():
    a = [x for x in _antworten(100.0, 300.0, 10.0, 30.0) if x["wiederholung"] == 0]
    tb = benchmark.tempo_basen(a)
    assert tb["prefill_warm"] == tb["prefill_alle"] == 100.0


def test_tabelle_gleiche_basis_in_beiden_zeilen():
    md = benchmark.markdown(_protokoll())
    zeilen = [z for z in md.splitlines() if z.startswith(("| ref |", "| ollama |"))]
    assert len(zeilen) == 2
    # identische Rohdaten -> identische Tempo-Zellen in beiden Zeilen (Spalten 5 und 6)
    zellen = [[c.strip() for c in z.split("|")[5:7]] for z in zeilen]
    assert zellen[0] == zellen[1] == ["200.0 / 300.0", "20.0 / 30.0"]


def test_ungleiche_basis_wuerde_auffallen():
    # Gegenprobe: würde eine Zeile nur warm mitteln, unterschieden sich die Zellen bei gleichen Rohdaten
    p = _protokoll()
    p["vergleich"][0]["antworten"] = [a for a in p["vergleich"][0]["antworten"] if a["wiederholung"] == 1]
    md = benchmark.markdown(p)
    ref, oll = (z for z in md.splitlines() if z.startswith(("| ref |", "| ollama |")))
    assert ref.split("|")[5].strip() != oll.split("|")[5].strip()


def test_fehlgeschlagener_warmlauf_bleibt_offen():
    p = _protokoll()
    for reihe in (p, p["vergleich"][0]):
        antworten = reihe["antworten"]
        antworten[1] = {"wiederholung": 1, "fehler": "Timeout"}
        tb = benchmark.tempo_basen(antworten)
        assert tb["erzeugen_alle"] == 10.0 and tb["prefill_alle"] == 100.0
        assert tb["erzeugen_warm"] is None and tb["prefill_warm"] is None
    zeilen = [z for z in benchmark.markdown(p).splitlines() if z.startswith(("| ref |", "| ollama |"))]
    assert len(zeilen) == 2
    for z in zeilen:
        assert all(c.strip().endswith("/ –") for c in z.split("|")[5:7])
