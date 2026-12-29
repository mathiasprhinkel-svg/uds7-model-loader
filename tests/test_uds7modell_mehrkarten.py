"""Ladeweg der Kartenwahl (ggml.laden) mit nachgebildetem Host: wann gewählt, gemessen, gemerkt und zurückgefallen wird. Ohne Karte."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from uds7modell import ggml
from uds7modell.fehler import IntegrityError, Uds7ModellFehler

EINE = {"art": "eine", "karten": [0], "schichten": [5], "ganz": False, "zeit": 2.0, "grund": "eine"}
ZWEI = {"art": "ganz", "karten": [0, 1], "schichten": [3, 2], "ganz": True, "zeit": 1.0, "grund": "zwei"}
FREI = 15 << 30


class Modell:
    def __init__(self, stand):
        self.tempo, self.zu = stand, False

    def close(self):
        self.zu = True


@pytest.fixture
def welt(monkeypatch, tmp_path):
    w = SimpleNamespace(geladen=[], modelle=[], tempo={"eine": 90.0, "ganz": 150.0}, fehler={}, liste=[ZWEI, EINE], frei=FREI, belegt="", tempo_gemessen=0)
    datei = tmp_path / "host.dll"
    datei.write_bytes(b"host")
    w.lib = SimpleNamespace(_llama=str(tmp_path), _pfad=str(datei), **{s[0]: None for s in ggml.KARTEN_SYMBOLE})

    def laden(ordner, *, geraet, tempo, verteilung=None):
        art = verteilung["art"] if verteilung else "eine"
        w.geladen.append((geraet, art))
        if art in w.fehler:
            raise w.fehler[art]
        w.modelle.append(Modell({"n_ctx": 64, "art": art}))
        return w.modelle[-1]

    def kandidaten(_o, _l, _t, nur):
        ks = [{"nr": i, "frei": w.frei, "gesamt": 16 << 30, "tempo": 400.0, "belegt": w.belegt, "link": {"kennung": f"k{i}"}} for i in (0, 1)]

        def rechnen(messen):
            w.tempo_gemessen += messen
            return w.liste
        return rechnen, ks, "modell", {}

    monkeypatch.setenv("UDS7MODELL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(ggml, "_laden", laden)
    monkeypatch.setattr(ggml, "_karten_kandidaten", kandidaten)
    monkeypatch.setattr(ggml, "_probe", lambda gm: ([w.tempo[gm.tempo["art"]]] * 3, [1, 2, 3]))
    monkeypatch.setattr(ggml, "_treiber", lambda: "1")
    monkeypatch.setattr(ggml, "host", lambda *_a: w.lib)
    monkeypatch.setattr(ggml, "karten", lambda _l: [(w.frei, 16 << 30)] * 2)
    return w


def test_capacity_laesst_grenzen_und_setzt_kontext(welt, monkeypatch):
    welt.liste = [{**ZWEI, "kontext": n, "reserve_bytes": 100} for n in (32768, 8192)]
    laden = ggml._laden
    kontexte = []

    def kontrolle(*args, **kwargs):
        kontexte.append(kwargs["tempo"]["ggml_ctx"])
        return laden(*args, **kwargs)

    monkeypatch.setattr(ggml, "_laden", kontrolle)
    tempo = {"ggml_profil": "capacity", "ggml_ctx": 8192, "ggml_ctx_max": 65536}
    for _ in range(2):
        gm = ggml.laden("m", geraet="cuda", tempo=tempo)
        assert gm.tempo["kartenwahl"]["gewaehlt"]["kontext"] == 32768
        gm.close()
    assert kontexte == [32768, 8192, 32768, 32768]
    assert tempo["ggml_ctx"] == 8192


def test_profil_cli_bis_ladeweg(welt):
    from uds7modell import cli, lader

    tempo = cli._tempo(["rechenweg=ggml", "ggml_profil=efficient", "ggml_min_tps=117.41", "ggml_freihalten=0"])
    gm = lader.laden("m", geraet="cuda", tempo=tempo)
    assert gm.tempo["kartenwahl"]["gewaehlt"]["karten"] == [0, 1]
    assert gm.tempo["kartenwahl"]["min_tps"] == 117.41
    gm.close()
    with pytest.raises(Uds7ModellFehler, match="Kartenprofile"):
        lader.laden("m", geraet="cuda", tempo={**tempo, "rechenweg": "eigen"})


def test_effizient_prueft_merker_erneut_und_wechselt(welt):
    tempo = {"ggml_profil": "efficient", "ggml_min_tps": "80"}
    gm = ggml.laden("m", geraet="cuda", tempo=tempo)
    assert gm.tempo["kartenwahl"]["gewaehlt"]["karten"] == [0]
    gm.close()
    welt.tempo["eine"] = 50
    gm = ggml.laden("m", geraet="cuda", tempo=tempo)
    assert gm.tempo["kartenwahl"]["kontrollproben"] == [150] * 3
    assert gm.tempo["kartenwahl"]["gewaehlt"]["karten"] == [0, 1]
    gm.close()
    assert all(m.zu for m in welt.modelle)
    assert welt.tempo_gemessen == 2


def test_effizient_keine_speicherung_vor_nachmessung(welt, monkeypatch, tmp_path):
    werte = iter([150, 90, 60])
    monkeypatch.setattr(ggml, "_probe", lambda gm: ([next(werte)] * 3, [1, 2]))
    with pytest.raises(Uds7ModellFehler, match="Nachmessen"):
        ggml.laden("m", geraet="cuda", tempo={"ggml_profil": "efficient", "ggml_min_tps": 110})
    assert not list((tmp_path / "cache").glob("kartenwahl-*"))
    assert all(m.zu for m in welt.modelle)


def test_effizient_wunsch_und_harte_grenze(welt):
    welt.liste = [EINE, {**EINE, "karten": [1]}, ZWEI]
    tempo = {"ggml_profil": "efficient", "ggml_min_tps": 80, "ggml_freihalten": 0}
    gm = ggml.laden("m", geraet="cuda", tempo=tempo)
    assert gm.tempo["kartenwahl"]["gewaehlt"]["karten"] == [1]
    gm.close()
    with pytest.raises(Uds7ModellFehler, match="Mindesttempo"):
        ggml.laden("m", geraet="cuda", tempo={**tempo, "ggml_min_tps": 151})
    assert all(m.zu for m in welt.modelle)


@pytest.mark.parametrize("extra", [{"ggml_karten": "0,1"}, {"ggml_moe_quelle": "ring"}, {"ggml_freihalten": 2},
                                  {"ggml_profil": "balanced"}, {"ggml_profil": "unbekannt"}])
def test_profil_konflikt_vor_laden(welt, extra):
    with pytest.raises(Uds7ModellFehler):
        ggml.laden("m", geraet="cuda", tempo={"ggml_profil": "efficient", "ggml_min_tps": 80, **extra})
    assert not welt.geladen


def test_misst_waehlt_und_merkt(welt, capsys):
    gm = ggml.laden("m", geraet="cuda", tempo={})
    text = capsys.readouterr().err
    assert "misst einmalig 2 Einstellungen" in text and "150.0 Token/s" in text and "Gewählt: Karte 0 und 1" in text
    assert gm.tempo["art"] == "ganz" and not gm.zu
    assert [a for _, a in welt.geladen] == ["ganz", "eine", "ganz"] and all(m.zu for m in welt.modelle[:2])
    wahl = gm.tempo["kartenwahl"]
    assert wahl["vollstaendig"] and wahl["dauer_s"] >= 0 and all(k["token_gleich_wie_eine_karte"] for k in wahl["kandidaten"])
    welt.geladen.clear()
    assert welt.tempo_gemessen == 1
    assert ggml.laden("m", geraet="cuda", tempo={}).tempo["kartenwahl"]["woher"] == "gemerkt"
    assert welt.tempo_gemessen == 1            # eine gemerkte Wahl misst das Speichertempo nicht noch einmal
    assert capsys.readouterr().err == ""      # nur beim ersten Start
    assert [a for _, a in welt.geladen] == ["ganz"]
    welt.geladen.clear()
    ggml.laden("m", geraet="cuda", tempo={"ggml_karten": "neu"})
    assert len(welt.geladen) == 3


@pytest.mark.parametrize(("geraet", "tempo"), [("cuda:0", {}), ("cpu", {}), ("cuda", {"ggml_karten": "eine"}), ("cuda", {"ggml_cpu_moe": 3})])
def test_vorgaben_bleiben_beim_bisherigen_weg(welt, geraet, tempo):
    gm = ggml.laden("m", geraet=geraet, tempo=tempo)
    assert welt.geladen == [(geraet, "eine")] and gm.tempo["kartenwahl"]["art"] == "eine"


def test_eine_karte_misst_nichts_und_laedt_genau_einmal(welt, monkeypatch):
    """Rechner mit einer Karte: 'cuda' ohne Nummer lädt wie bisher, ohne Probe, Kandidaten, Kartentempo, nvidia-smi oder Ablage."""
    def nie(*_a, **_k):
        raise AssertionError("bei einer Karte unerwartet aufgerufen")

    monkeypatch.setattr(ggml, "karten", lambda _l: [(FREI, 16 << 30)])
    for n in ("_probe", "_karten_kandidaten", "_treiber", "fremde_rechner", "karte_link"):
        monkeypatch.setattr(ggml, n, nie)
    welt.lib.u7g_karte_tempo = welt.lib.u7g_karten_setzen = nie
    tempo = {"ggml_ctx": 64}
    gm = ggml.laden("m", geraet="cuda", tempo=tempo)
    assert welt.geladen == [("cuda", "eine")] and tempo == {"ggml_ctx": 64}
    assert gm.tempo["kartenwahl"]["grund"] == "nur eine Karte sichtbar"
    assert not Path(os.environ["UDS7MODELL_CACHE"]).exists()


def test_gemerkte_datei_nennt_keine_pfade(welt):
    geheim = "C:/Benutzer/jemand/modell"
    welt.fehler["ganz"] = Uds7ModellFehler(f"{geheim}: voll")
    gm = ggml.laden(geheim, geraet="cuda", tempo={"ggml_kopf": geheim})
    assert geheim in gm.tempo["kartenwahl"]["kandidaten"][0]["verworfen"]      # im Ladestand steht der ganze Grund
    datei, = Path(os.environ["UDS7MODELL_CACHE"]).iterdir()
    text = datei.read_text(encoding="utf-8")
    assert "jemand" not in text and '"verworfen": "Uds7ModellFehler"' in text


def test_neu_verwirft_die_gemerkte_wahl_auch_ohne_neue_messung(welt):
    ggml.laden("m", geraet="cuda", tempo={})
    assert len(list(Path(os.environ["UDS7MODELL_CACHE"]).iterdir())) == 1
    welt.fehler["ganz"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        ggml.laden("m", geraet="cuda", tempo={"ggml_karten": "neu"})
    assert not list(Path(os.environ["UDS7MODELL_CACHE"]).iterdir())


def test_verteilt_bekommt_den_groesseren_teilschritt_nur_wenn_er_passt():
    ks = [{"nr": 0, "gesamt": 16 << 30}, {"nr": 1, "gesamt": 16 << 30}]

    def rechne(grenze):
        def r(t):
            ub = t.get("ggml_ubatch") or 128
            return [{**ZWEI, "schichten": [3, 2] if ub == 128 else [2, 3]}, EINE] if ub <= grenze else [EINE]
        return r

    for grenze, soll in ((1024, 1024), (256, 256), (128, None)):
        liste = ggml.verteilt_teilschritt(rechne(grenze), {}, ks)
        assert (liste[0].get("tempo") or {}).get("ggml_ubatch") == soll and liste[1] is EINE
        assert liste[0]["schichten"] == ([2, 3] if soll else [3, 2])
    assert "tempo" not in ggml.verteilt_teilschritt(rechne(1024), {"ggml_batch": 128}, ks)[0]
    assert "tempo" not in ggml.verteilt_teilschritt(rechne(1024), {}, [ks[0], {"nr": 1, "gesamt": 8 << 30}])[0]
    assert ggml.verteilt_teilschritt(lambda _t: [EINE], {}, ks) == [EINE]


def test_speichertempo_erst_auf_verlangen(monkeypatch):
    """Der echte Vorlauf mit nachgebildetem Modell: fremde Rechner werden immer geprüft (mit Zeit), das Speichertempo nur mit messen."""
    gefragt = []
    lib = SimpleNamespace(u7g_karte_tempo=lambda nr: gefragt.append(nr) or 400.0 - nr)
    gelesen = []
    modell = SimpleNamespace(datei=lambda _n: b"", manifest={"tensoren": {}}, close=lambda: None)
    for n, f in {"karten": lambda _l: [(FREI, 16 << 30)] * 3, "karte_link": lambda _l, nr: {"kennung": f"0000:0{nr}:00.0"},
                 "fremde_rechner": lambda: {"0000:02:00.0": "Prozess 7 rechnet"}, "kopf_laden": lambda *_a: gelesen.append(1) or (b"kopf", {}),
                 "gguf_metadaten": lambda _m: {"general.architecture": "x", "x.block_count": 4}, "nextn_ab": lambda _m: None,
                 "mtp_vorgabe": lambda *_a: (None, ""), "kontext_bedarf": lambda *_a: 0, "swa_ubatch": lambda *_a: None,
                 "_soll": lambda _m: {**{f"blk.{i}.w": {"bytes": 5 << 30} for i in range(4)}, "output.weight": {"bytes": 1 << 30}}}.items():
        monkeypatch.setattr(ggml, n, f)
    monkeypatch.setattr(ggml.A, "Uds7Modell", lambda _o: modell)
    rechnen, ks, _, zeiten = ggml._karten_kandidaten("m", lib, {}, None)
    assert [bool(k["belegt"]) for k in ks] == [False, False, True] and {"fremde_rechner_s", "kartenbus_s", "modellkennung_s"} == set(zeiten)
    assert gelesen == []                       # der Modellkopf wird erst gelesen, wenn gerechnet wird
    assert rechnen(False)[0]["karten"] == [0, 1] and gefragt == []
    assert rechnen(True)[0]["art"] == "ganz" and gefragt == [0, 1] and "speichertempo_s" in zeiten


def test_alter_host_und_belegte_karten_bleiben_bei_einer(welt):
    welt.liste, welt.belegt = [], "Prozess 7 rechnet"
    assert "belegt" in ggml.laden("m", geraet="cuda", tempo={}).tempo["kartenwahl"]["grund"]
    del welt.lib.u7g_karten_setzen
    assert ggml.laden("m", geraet="cuda", tempo={}).tempo["kartenwahl"]["grund"] == "Host ohne Verteilung"
    with pytest.raises(Uds7ModellFehler, match="nicht verteilen"):
        ggml.laden("m", geraet="cuda", tempo={"ggml_karten": "0,1"})


def test_verteilung_scheitert_eine_karte_bleibt(welt):
    welt.fehler["ganz"] = Uds7ModellFehler("Karte voll")
    gm = ggml.laden("m", geraet="cuda", tempo={})
    assert gm.tempo["art"] == "eine" and "Karte voll" in gm.tempo["kartenwahl"]["kandidaten"][0]["verworfen"]


def test_gemerkte_verteilung_scheitert_spaeter_und_faellt_zurueck(welt):
    ggml.laden("m", geraet="cuda", tempo={})
    welt.fehler["ganz"] = Uds7ModellFehler("Treiber")
    gm = ggml.laden("m", geraet="cuda", tempo={})
    assert gm.tempo["art"] == "eine" and "Treiber" in gm.tempo["kartenwahl"]["gescheitert"][0]
    welt.fehler["ganz"] = IntegrityError("defekt")
    with pytest.raises(IntegrityError):
        ggml.laden("m", geraet="cuda", tempo={})


def test_feste_auswahl(welt):
    assert ggml.laden("m", geraet="cuda", tempo={"ggml_karten": "1,0"}).tempo["art"] == "ganz"
    assert len(welt.geladen) == 1
    for falsch in ("0", "0,0", "a,b", [0, -1], 5):
        with pytest.raises(Uds7ModellFehler):
            ggml.laden("m", geraet="cuda", tempo={"ggml_karten": falsch})
    with pytest.raises(Uds7ModellFehler):
        ggml.laden("m", geraet="cuda:0", tempo={"ggml_karten": "0,1"})
    with pytest.raises(Uds7ModellFehler):
        ggml.laden("m", geraet="cuda", tempo={"ggml_karten": "0,1", "ggml_cpu_moe": 2})
