"""Vorwärmen des Expertencaches nach dem Laden (Tempo ggml_moe_vorwaermen, beim Ringpuffer standardmäßig 512, Lader-intern).

Anlass (qwen4 Q4_K_M, Ring mit MTP, Karte 0, 15.12.2026): der erste Durchgang einer Frage traf mit Quote 0,89, der zweite mit 0,98;
der Vorlauf-Prefill füllt den Cache nicht (Zähler klein/gross nach dem Laden 0). Das Vorwärmen geht deshalb über den Schrittweg.
Ohne Karte: Vorgabe und Prüfung des Werts, Ablauf an einem nachgebildeten Modell (erstes Token Prefill, Rest je Schritt, Grenze n_ctx,
Zeit und Zähler im Eintrag), frühe Ablehnung falscher Werte vor dem Öffnen des Hosts, Quellen (Kontext wird vor jeder Antwort geleert).
Vorgaben des Ringwegs (Reihe 4): mit ggml_moe_quelle "ring" Vorwärmen 512 und Cache-Reserve 1024 nur für offene
Werte, gesetzte bleiben, alle anderen Quellen und der Vorgabeweg unverändert, Prüfung im Laden vor dem Host, Herkunft im Ladestand.
Mit Karte (übersprungen ohne Host): gleiche gierige IDs mit und ohne Vorwärmen, Zähler nach dem Vorwärmen gefüllt."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

import pytest
from uds7modell import ggml, lader
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]


def test_vorgabe_aus() -> None:
    assert lader.TEMPO_VORGABE["ggml_moe_vorwaermen"] is None
    for w in (None, False, "aus", "AUS", " nein ", "0", "", 0):
        assert ggml.moe_vorwaermen_token({"ggml_moe_vorwaermen": w}) == 0, w
    assert ggml.moe_vorwaermen_token({}) == 0


def test_vorgabe_zahl() -> None:
    assert ggml.moe_vorwaermen_token({"ggml_moe_vorwaermen": 256}) == 256
    assert ggml.moe_vorwaermen_token({"ggml_moe_vorwaermen": "512"}) == 512
    assert ggml.moe_vorwaermen_token({"ggml_moe_vorwaermen": " 64 "}) == 64


@pytest.mark.parametrize("w", ["viel", "-3", "1.5", -1, True, 1.5, [64], {"n": 1}])
def test_vorgabe_falsch(w: Any) -> None:
    with pytest.raises(Uds7ModellFehler, match="ggml_moe_vorwaermen"):
        ggml.moe_vorwaermen_token({"ggml_moe_vorwaermen": w})


class _Tok:
    def kodieren(self, text: str) -> list[int]:
        return [ord(z) for z in text]


class _NachbildungGm:
    """Nachbildung von GgmlModell für den Ablauf: zeichnet Prefill und Schritte auf, Zähler wachsen je Schritt."""

    def __init__(self, tok: Any = None) -> None:
        self.tok = tok or _Tok()
        self.aufrufe: list[tuple[str, list[int]]] = []
        self.n = 0

    def prefill(self, ids: list[int]) -> int:
        self.aufrufe.append(("prefill", list(ids)))
        self.n += len(ids)
        return len(ids)

    def schritt(self, t: int) -> int:
        self.aufrufe.append(("schritt", [int(t)]))
        self.n += 1
        return 0

    def moe_cache_zaehler(self) -> dict[str, Any]:
        return {"klein": {"treffer": self.n, "fehlgriffe": 2 * self.n, "bytes_geladen": 0, "quote": None}}


def test_ablauf_prefill_dann_schritte() -> None:
    gm = _NachbildungGm()
    e = ggml.moe_vorwaermen(gm, 50, 4096, True)
    erwartet = [ord(z) for z in ggml.MOE_VORWAERM_TEXT][:50]
    assert gm.aufrufe[0] == ("prefill", erwartet[:1])
    assert [a for a, _ in gm.aufrufe[1:]] == ["schritt"] * 49
    assert [ids[0] for _, ids in gm.aufrufe] == erwartet
    assert e["token"] == 50 and e["grund"] == "vorgegeben" and e["s"] >= 0.0
    assert e["text_token"] == len(ggml.MOE_VORWAERM_TEXT)
    assert e["zaehler_vorher"]["klein"]["treffer"] == 0 and e["zaehler_nachher"]["klein"]["treffer"] == 50


def test_ablauf_wiederholt_text_und_haelt_kontextgrenze() -> None:
    lang = len(ggml.MOE_VORWAERM_TEXT)
    gm = _NachbildungGm()
    e = ggml.moe_vorwaermen(gm, lang + 30, 100_000, True)
    assert e["token"] == lang + 30
    assert [ids[0] for _, ids in gm.aufrufe][lang:] == [ord(z) for z in ggml.MOE_VORWAERM_TEXT][:30]
    gm2 = _NachbildungGm()
    e2 = ggml.moe_vorwaermen(gm2, 10_000, 256, True)
    assert e2["token"] == 255 and len(gm2.aufrufe) == 255


@pytest.mark.parametrize(("n", "cache", "grund"), [(0, True, "aus (Vorgabe)"), (64, False, "aus: ohne Expertencache")])
def test_ohne_vorgabe_oder_ohne_cache_nichts(n: int, cache: bool, grund: str) -> None:
    gm = _NachbildungGm()
    assert ggml.moe_vorwaermen(gm, n, 4096, cache) == {"token": 0, "s": 0.0, "grund": grund}
    assert gm.aufrufe == []


def test_leerer_text_nichts() -> None:
    class _Leer:
        def kodieren(self, text: str) -> list[int]:
            return []

    gm = _NachbildungGm(_Leer())
    assert ggml.moe_vorwaermen(gm, 64, 4096, True)["token"] == 0 and gm.aufrufe == []


def test_falscher_wert_vor_dem_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ein falscher Wert hält `ggml.laden`, bevor Host oder Modell geöffnet werden."""
    def kein_host(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Host darf nicht geöffnet werden")

    monkeypatch.setattr(ggml, "host", kein_host)
    with pytest.raises(Uds7ModellFehler, match="ggml_moe_vorwaermen"):
        ggml.laden(MODUL / "gibt-es-nicht", geraet="cpu", tempo={"ggml_moe_vorwaermen": "viel"})


def test_quellen_ablauf_und_kontext_leeren() -> None:
    """Im Laden: Prüfung vor dem Host, Vorwärmen nach dem Vorlauf mit eigenem Ladestand-Eintrag, bei Fehler wird das Modell geschlossen.
    Die nächste Antwort leert den Kontext (u7g_prefill und u7s_erzeugen), das Vorwärmen ändert also keine Antwort."""
    q = inspect.getsource(ggml._laden)
    assert q.index("n_vorwaermen = moe_vorwaermen_token(tempo)") < q.index("lib = host(")
    i = q.index('stand["moe_vorwaermen"] = moe_vorwaermen(gm, n_vorwaermen, n_ctx, bool(cache_mib))')
    assert q.index('stand["vorlauf"] = {"token": 0, "s": 0.0}') < i < q.index("gm.close()")
    host = (MODUL / "nativ_ggml" / "uds7_ggml.cpp").read_text(encoding="utf-8")
    vor = host[host.index("U7G_EXPORT int u7g_prefill("):]
    assert "L.memory_clear(L.get_memory(k->ctx), true);" in vor[:vor.index("U7G_EXPORT int u7g_schritt(")]
    spec = (MODUL / "nativ_ggml" / "uds7_spec.cpp").read_text(encoding="utf-8")
    erz = spec[spec.index("U7S_EXPORT int u7s_erzeugen("):spec.index("U7S_EXPORT int u7s_schritte(")]
    assert "llama_memory_clear(llama_get_memory(s->ctx_tgt), true);" in erz


def test_text_gemischt() -> None:
    t = ggml.MOE_VORWAERM_TEXT
    for s in ("Erkläre", "Write a short summary", "def fibonacci", "17 * 23 = 391", '{"name"', "Bonjour"):
        assert s in t, s


def test_benchmark_ladeteil_getrennt() -> None:
    """Der Benchmark weist das Vorwärmen im Ladeteil getrennt aus; ohne Vorwärmen (aus, ohne Cache, eigener Rechenweg) nichts."""
    from uds7modell import benchmark

    stand = {"moe_vorwaermen": {"token": 256, "s": 4.25, "grund": "vorgegeben"}}
    assert benchmark.ladeteile(30.0, stand) == {"moe_vorwaermen_s": 4.25, "moe_vorwaermen_token": 256, "ohne_moe_vorwaermen_s": 25.75}
    for st in ({"moe_vorwaermen": {"token": 0, "s": 0.0, "grund": "aus (Vorgabe)"}}, {}, None, {"moe_vorwaermen": None}):
        assert benchmark.ladeteile(30.0, st) == {}, st
    p = {"modell": {"name": "ref", "format": "uds7", "quantisierung": "q"}, "zeit": "t", "geraet": "cuda:0",
         "bibliothek": {"stand": "s"}, "werkzeug": {"version": "v"}, "torch": "x", "optionen": {}, "prompts": ["p"],
         "wiederholungen": 1, "laden": {"s": 30.0, "tempo": stand, **benchmark.ladeteile(30.0, stand)},
         "datei": {"bytes": 1, "archive": 1, "roh_bytes": 1, "quote": 1, "quelle_bytes": 1}, "antworten": [], "vergleich": []}
    zeilen = [z for z in benchmark.markdown(p).splitlines() if "Vorwärmen" in z]
    assert zeilen == ["- Laden 30.0 s, davon Vorwärmen des Expertencaches 4.25 s (256 Token), ohne Vorwärmen 25.75 s"]
    p["laden"] = {"s": 30.0, "tempo": {}}
    assert "Vorwärmen" not in benchmark.markdown(p)


#: Vorgaben des Ringwegs (Reihe 4): mit ggml_moe_quelle "ring" Vorwärmen 512 und Cache-Reserve 1024, nur offene
#: Werte; der Vorgabeweg bleibt unverändert.


def test_ring_vorgaben_setzt_offene_werte() -> None:
    assert ggml.RING_VORGABEN == {"ggml_moe_vorwaermen": 512, "ggml_moe_cache_reserve_mib": 1024}
    for ein in ({"ggml_moe_quelle": "ring"}, {"ggml_moe_quelle": "ring", "ggml_moe_vorwaermen": None, "ggml_moe_cache_reserve_mib": None},
                {**lader.TEMPO_VORGABE, "ggml_moe_cache": "frei", "ggml_moe_quelle": "ring"}):
        kopie = dict(ein)
        t, v = ggml.ring_vorgaben(ein)
        assert ein == kopie, "das übergebene Tempo bleibt unberührt"
        assert t["ggml_moe_vorwaermen"] == 512 and t["ggml_moe_cache_reserve_mib"] == 1024
        assert v == {k: {"wert": w, "grund": ggml.RING_VORGABE_GRUND} for k, w in ggml.RING_VORGABEN.items()}
        assert ggml.moe_vorwaermen_token(t) == 512
        assert ggml.moe_cache_vorgabe({**t, "ggml_moe_cache": "frei"}) == (-1, 1024)


@pytest.mark.parametrize(("vw", "reserve", "token"), [("aus", 2048, 0), (0, 0, 0), (256, 4096, 256), ("64", None, 64)])
def test_ring_vorgaben_gesetzte_werte_bleiben(vw: Any, reserve: Any, token: int) -> None:
    t, v = ggml.ring_vorgaben({"ggml_moe_quelle": "ring", "ggml_moe_vorwaermen": vw, "ggml_moe_cache_reserve_mib": reserve})
    assert t["ggml_moe_vorwaermen"] == vw and v["ggml_moe_vorwaermen"] == {"wert": vw, "grund": "vorgegeben"}
    assert ggml.moe_vorwaermen_token(t) == token
    if reserve is None:
        assert t["ggml_moe_cache_reserve_mib"] == 1024 and v["ggml_moe_cache_reserve_mib"]["grund"] == ggml.RING_VORGABE_GRUND
    else:
        assert t["ggml_moe_cache_reserve_mib"] == reserve and v["ggml_moe_cache_reserve_mib"] == {"wert": reserve, "grund": "vorgegeben"}


@pytest.mark.parametrize("quelle", [None, "gepinnt", "abbild", "ring_direkt", "RING", "Ring "])
def test_ring_vorgaben_nur_ringweg(quelle: Any) -> None:
    """Vorgabeweg (ohne Quelle) und alle anderen Quellen: Tempo unverändert (dasselbe Objekt), Vermerk leer, Vorwärmen aus, Reserve
    wie bisher `MOE_CACHE_RESERVE_MIB`."""
    for ein in ({"ggml_moe_quelle": quelle}, {**lader.TEMPO_VORGABE, "ggml_moe_quelle": quelle}):
        t, v = ggml.ring_vorgaben(ein)
        assert t is ein and v == {}
        assert ggml.moe_vorwaermen_token(t) == 0
        assert ggml.moe_cache_vorgabe({**t, "ggml_moe_cache": "frei"}) == (-1, ggml.MOE_CACHE_RESERVE_MIB)
    assert ggml.ring_vorgaben({}) == ({}, {})
    assert lader.TEMPO_VORGABE["ggml_moe_quelle"] is None and lader.TEMPO_VORGABE["ggml_moe_cache_reserve_mib"] is None


class _Halt(Exception):
    pass


@pytest.mark.parametrize(("ein", "erwartet"), [({"ggml_moe_quelle": "ring"}, 512), ({}, None),
                                               ({"ggml_moe_quelle": "gepinnt"}, None),
                                               ({"ggml_moe_quelle": "ring", "ggml_moe_vorwaermen": "aus"}, "aus")])
def test_laden_nimmt_ringvorgaben_vor_dem_host(monkeypatch: pytest.MonkeyPatch, ein: dict[str, Any], erwartet: Any) -> None:
    """`ggml.laden` prüft das Vorwärmen mit dem Tempo nach `ring_vorgaben` und vor dem Öffnen des Hosts."""
    gesehen: list[dict[str, Any]] = []

    def merken(tempo: dict[str, Any]) -> int:
        gesehen.append(dict(tempo))
        raise _Halt

    def kein_host(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Host darf nicht geöffnet werden")

    monkeypatch.setattr(ggml, "moe_vorwaermen_token", merken)
    monkeypatch.setattr(ggml, "host", kein_host)
    with pytest.raises(_Halt):
        ggml.laden(MODUL / "gibt-es-nicht", geraet="cpu", tempo=ein)
    assert gesehen[0].get("ggml_moe_vorwaermen") == erwartet
    assert gesehen[0].get("ggml_moe_cache_reserve_mib") == (1024 if ein.get("ggml_moe_quelle") == "ring" else None)


def test_ring_falscher_wert_haelt_vor_dem_host(monkeypatch: pytest.MonkeyPatch) -> None:
    def kein_host(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Host darf nicht geöffnet werden")

    monkeypatch.setattr(ggml, "host", kein_host)
    with pytest.raises(Uds7ModellFehler, match="ggml_moe_vorwaermen"):
        ggml.laden(MODUL / "gibt-es-nicht", geraet="cpu", tempo={"ggml_moe_quelle": "ring", "ggml_moe_vorwaermen": "viel"})


def test_ladestand_vorgabe_und_herkunft() -> None:
    """Im Ladestand: `vorgabe` bleibt das Tempo des Aufrufers, `ring_vorgaben` nennt die gesetzten Werte und ihre Herkunft."""
    q = inspect.getsource(ggml._laden)
    assert q.index("tempo_ein = tempo") < q.index("tempo, ring_vermerk = ring_vorgaben(tempo)") < q.index(
        "n_vorwaermen = moe_vorwaermen_token(tempo)") < q.index("lib = host(")
    assert 'stand = {"vorgabe": tempo_ein, "ring_vorgaben": ring_vermerk,' in q


HOST_VARS = ("UDS7_GGML_HOST", "UDS7_GGML_LLAMA", "UDS7_GGML_TEST_ROH")
mit_host = pytest.mark.skipif(not all(os.environ.get(v) for v in HOST_VARS) or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                              reason=f"Host-Test braucht {', '.join(HOST_VARS)} und eine Karte")


@mit_host
def test_host_vorwaermen_gleiche_ids_und_zaehler() -> None:
    """Kleiner Cache (1024 MiB): ohne und mit Vorwärmen (64 Token) dieselben gierigen IDs; mit Vorwärmen zeigen die Zähler danach
    Zugriffe auf den Cache und der Ladestand die Zeit. Im Kindprozess (ggml-DLLs nicht im Testprozess)."""
    import subprocess
    import sys

    prog = (
        "import json, sys; from uds7modell import ggml\n"
        "aus = {}\n"
        "for n in (0, 64):\n"
        "    g = ggml.laden(sys.argv[1], geraet='cuda:0', tempo={'ggml_ctx': 256, 'ggml_moe_cache': 1024, 'ggml_moe_vorwaermen': n})\n"
        "    try:\n"
        "        e = g.erzeugen([1, 5, 9, 17, 33], optionen={'num_ctx': 256, 'num_predict': 12, 'temperature': 0})\n"
        "        aus[n] = {'ids': e['ids'], 'vorwaermen': g.tempo['moe_vorwaermen']}\n"
        "    finally:\n"
        "        g.close()\n"
        "print(json.dumps(aus))\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, os.environ["UDS7_GGML_TEST_ROH"]], capture_output=True, text=True,
                       encoding="utf-8", timeout=900, check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["0"]["ids"] == d["64"]["ids"] and len(d["0"]["ids"]) > 0
    assert d["0"]["vorwaermen"]["token"] == 0
    v = d["64"]["vorwaermen"]
    assert v["token"] == 64 and v["s"] > 0
    k = v["zaehler_nachher"]["klein"]
    assert k["treffer"] + k["fehlgriffe"] > v["zaehler_vorher"]["klein"]["treffer"] + v["zaehler_vorher"]["klein"]["fehlgriffe"]
