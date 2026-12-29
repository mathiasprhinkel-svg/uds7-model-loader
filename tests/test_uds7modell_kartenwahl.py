"""Kartenwahl des Laders mit nachgebildeten Karten: rechnen, messen, verwerfen, zurückfallen, merken. Lädt kein Modell."""
from __future__ import annotations

import json

import pytest
from uds7modell import kartenwahl as K
from uds7modell.fehler import Uds7ModellFehler

G = 1 << 30
M = 1 << 20


def karte(nr, gb, tempo=None, belegt=""):
    return {"nr": nr, "frei": int(gb * G), "tempo": tempo, "belegt": belegt}


def moe(gb, n=40):
    """n Schichten, 10 % dicht, 90 % Experten, 200 MiB Ausgabe."""
    je = int((gb * G - 200 * M) / n)
    return [je // 10] * n, [je - je // 10] * n, 200 * M


MICRO05 = [karte(0, 15.5, 896), karte(1, 11.5, 912), karte(2, 7.5, 448)]


@pytest.mark.parametrize("paar, frei, erwartet", [(125, 0, {1, 2}), (117, 0, {0}), (125, None, {0})])
def test_freihalten_vor_kartenzahl(paar, frei, erwartet):
    wege = K.kandidaten(MICRO05, *moe(22), reserve=G, profil="efficient", freihalten=frei)

    def messen(k):
        return [{frozenset({0}): 120, frozenset({1, 2}): paar}.get(frozenset(k["karten"]), 70)] * 3

    assert set(K.waehlen(wege, messen, profil="efficient", min_tps=117.41)["gewaehlt"]["karten"]) == erwartet


def test_vier_karten_behalten_paare_ohne_wunschkarte():
    wege = K.kandidaten([*MICRO05, karte(3, 10, 300)], *moe(22), reserve=G, profil="efficient", freihalten=0)
    assert len(wege) <= 7
    assert all(any(set(k["karten"]) == paar for k in wege) for paar in ({1, 2}, {1, 3}, {2, 3}))


def test_kontextstufen_respektieren_grenzen():
    tempo = {"ggml_ctx": 8192, "ggml_ctx_max": 400128}
    assert K.kontextstufen(tempo, 50000) == [50000, 32768, 16384, 8192]
    with pytest.raises(Uds7ModellFehler):
        K.kontextstufen(tempo, 4096)
    with pytest.raises(Uds7ModellFehler):
        K.profilwerte(tempo)
    for wert in (True, 1, 20000.5, 2**31):
        with pytest.raises(Uds7ModellFehler):
            K.kontextstufen({**tempo, "ggml_ctx_max": wert})


def test_kontextwege_kurzprobe_und_rueckfall():
    def rechnen(t):
        return K.kandidaten(MICRO05, *moe(22), reserve=G, profil="capacity")

    wege = K.kontextwege({"ggml_ctx": 4096, "ggml_ctx_max": 500000}, 400128, rechnen)
    assert 1 < len(wege) <= 7
    assert wege[0]["kontext"] == 400128 and wege[-1]["kontext"] == 4096

    def probe(k):
        if k["kontext"] > 131072:
            raise Uds7ModellFehler("Kontext passt nicht")
        return [100] * 3

    assert K.waehlen(wege, probe, profil="capacity")["gewaehlt"]["kontext"] == 131072


def test_profile_auf_drei_karten():
    wege = K.kandidaten(MICRO05, *moe(22), reserve=G, profil="efficient")
    assert len({tuple(sorted(k["karten"])) for k in wege}) == len(wege) == 7
    for k in wege:
        k["wunsch_frei"] = 0 not in k["karten"]

    def messen(k):
        return [{1: 90, 2: 118 if k["wunsch_frei"] else 130, 3: 132}[len(k["karten"])]] * 3

    def wahl(profil, ziel=None):
        return K.waehlen(wege, messen, profil=profil, min_tps=ziel)["gewaehlt"]

    assert set(wahl("efficient", 117.41)["karten"]) == {1, 2}
    assert 0 in wahl("efficient", 119)["karten"]
    assert len(wahl("performance")["karten"]) == 3
    assert len(wahl("balanced")["karten"]) == 2
    assert len(K.waehlen(wege, lambda k: [200 - len(k["karten"])] * 3, profil="capacity")["gewaehlt"]["karten"]) == 3
    with pytest.raises(Uds7ModellFehler, match="Mindesttempo"):
        wahl("efficient", 133)


@pytest.mark.parametrize("ziel", [None, -1, 0, True, "nan", "inf", "abc"])
def test_efficient_ziel_fehler(ziel):
    with pytest.raises(Uds7ModellFehler, match="ggml_min_tps"):
        K.profilwerte({"ggml_profil": "efficient", "ggml_min_tps": ziel})


@pytest.mark.parametrize("werte", [[130, 130], [130, 100, 130], [130, float("nan"), 130], [130, 130, float("inf")]])
def test_efficient_verwirft_schwache_oder_unvollstaendige_proben(werte):
    with pytest.raises(Uds7ModellFehler):
        K.waehlen([{"karten": [0], "grund": "Probe"}], lambda _: werte, profil="efficient", min_tps=117.41)


def pruefe_passt(k, karten, dicht, exps, aus, reserve):
    lasten = [d + e for d, e in zip(dicht, exps, strict=True)] + [aus]
    frei = {x["nr"]: x["frei"] for x in karten}
    assert sum(k["schichten"]) == len(lasten) and all(k["schichten"])
    s = 0
    for nr, n in zip(k["karten"], k["schichten"], strict=True):
        assert sum(lasten[s:s + n]) + reserve <= frei[nr]
        s += n


def test_passt_auf_eine_karte_bleibt_eine_karte_erste_wahl():
    d, e, a = moe(8)
    liste = K.kandidaten(MICRO05, d, e, a, reserve=G)
    assert liste[0]["art"] == "eine" and liste[0]["ganz"] and liste[0]["karten"] == [1]


def test_drei_ungleiche_karten_langsame_nur_wenn_noetig():
    d, e, a = moe(22)
    k = K.kandidaten(MICRO05, d, e, a, reserve=G)[0]
    assert k["art"] == "ganz" and k["karten"] == [1, 0]
    pruefe_passt(k, MICRO05, d, e, a, G)
    d, e, a = moe(30)
    k = K.kandidaten(MICRO05, d, e, a, reserve=G)[0]
    assert k["art"] == "ganz" and k["karten"] == [1, 0, 2]
    pruefe_passt(k, MICRO05, d, e, a, G)


def test_zu_gross_nimmt_den_expertencache_und_nie_mehr_als_die_grenze():
    d, e, a = moe(60)
    liste = K.kandidaten(MICRO05, d, e, a, reserve=G, cache_reserve=G)
    assert [k["art"] for k in liste] == ["eine", "cache"] and len(liste) <= K.HOECHSTENS
    assert 0 < liste[1]["gedeckt"] < 1 and sum(liste[1]["schichten"]) == 41


def test_dichtes_modell_ohne_platz_hat_keine_verteilung():
    assert [k["art"] for k in K.kandidaten(MICRO05, [2 * G] * 40, [0] * 40, G, reserve=G)] == ["eine"]


def test_belegte_karte_bleibt_aussen_vor():
    d, e, a = moe(22)
    karten = [MICRO05[0], karte(1, 11.5, 912, "fremde Rechnung"), MICRO05[2]]
    assert all(1 not in k["karten"] for k in K.kandidaten(karten, d, e, a, reserve=G))
    assert K.kandidaten([karte(0, 16, 1, "Schulung")], d, e, a, reserve=G) == []


def test_unbekanntes_tempo_ordnet_nach_freiem_speicher():
    d, e, a = moe(22)
    karten = [karte(0, 7.5, 448), karte(1, 15.5, None), karte(2, 11.5, 912)]
    assert K.kandidaten(karten, d, e, a, reserve=G)[0]["karten"][0] == 1


def test_schichtlasten_zaehlen_wie_llama():
    g = {"token_embd.weight": 999, "output.weight": 7, "blk.0.ffn_up_exps.weight": 5, "blk.0.attn_q.weight": 3, "blk.1.attn_q.weight": 4,
         "blk.2.nextn.x.weight": 50}
    ohne = K.schichtlasten(g, n_schichten=3, kontext=10, mtp_ab=2, host_eingabe=("token_embd.weight",))
    assert ohne == ([8, 9, 0], [5, 0, 0], 7)
    assert K.schichtlasten(g, n_schichten=3, mtp_ab=2, mtp_geladen=True, host_eingabe=("token_embd.weight",))[0] == [3, 4, 50]


EINE = {"art": "eine", "karten": [0], "schichten": [41], "grund": "eine"}
ZWEI = {"art": "ganz", "karten": [0, 1], "schichten": [21, 20], "grund": "zwei"}


def messer(werte):
    def m(k):
        w = werte[k["art"]]
        if isinstance(w, BaseException):
            raise w
        return w
    return m


def test_schneller_gewinnt_gleichstand_nimmt_weniger_karten():
    assert K.waehlen([ZWEI, EINE], messer({"eine": [90, 91, 92], "ganz": [150, 151, 152]}))["gewaehlt"]["art"] == "ganz"
    w = K.waehlen([ZWEI, EINE], messer({"eine": [90, 91, 92], "ganz": [92, 93, 94]}))
    assert w["gewaehlt"]["art"] == "eine" and "Streuung" in w["grund"] and w["vollstaendig"]


@pytest.mark.parametrize(("eine", "ganz", "art"), [
    ([27.0, 42.8, 42.9], [54.0, 52.5, 54.3], "ganz"),   # gemessen 26.12.2026: eine gestörte Probe bei der einzelnen Karte
    ([42.8, 42.9, 43.0], [54.0, 27.0, 54.3], "ganz"),   # gestörte Probe beim Sieger
    ([54.0, 42.8, 42.9], [44.0, 43.9, 43.8], "eine"),   # Ausreißer nach oben, Vorsprung unter 3 %
    ([53.0, 53.4, 53.2], [54.0, 53.8, 54.3], "eine"),   # wirklich gleich schnell
    ([40.0, 44.0, 48.0], [47.0, 49.0, 43.0], "eine"),   # echte Streuung bleibt Streuung
])
def test_eine_gestoerte_probe_kippt_die_wahl_nicht(eine, ganz, art):
    for reihe in ([ZWEI, EINE], [EINE, ZWEI]):
        assert K.waehlen(reihe, messer({"eine": eine, "ganz": ganz}))["gewaehlt"]["art"] == art


def test_gescheiterter_kandidat_wird_verworfen():
    w = K.waehlen([ZWEI, EINE], messer({"eine": [90], "ganz": MemoryError("Karte voll")}))
    assert w["gewaehlt"]["art"] == "eine" and "Karte voll" in w["kandidaten"][0]["verworfen"]
    with pytest.raises(Uds7ModellFehler, match="kein Kandidat"):
        K.waehlen([ZWEI, EINE], messer({"eine": OSError("a"), "ganz": OSError("b")}))


def test_abbruch_und_zeitgrenze_nehmen_die_gerechnete_wahl():
    w = K.waehlen([ZWEI, EINE], messer({"eine": [90], "ganz": KeyboardInterrupt()}))
    assert w["gewaehlt"]["art"] == "ganz" and not w["vollstaendig"]
    zeit = iter([0.0, 0.0, 700.0, 700.0, 700.0])
    w = K.waehlen([ZWEI, EINE], messer({"eine": [90], "ganz": OSError("voll")}), uhr=lambda: next(zeit))
    assert w["gewaehlt"]["art"] == "eine" and "Zeitgrenze" in w["grund"]      # der gescheiterte wird nie genommen


def test_merken_und_verwerfen(tmp_path):
    w = K.waehlen([ZWEI, EINE], messer({"eine": [90], "ganz": [150]}))
    a = {"modell": "x", "treiber": "600.1", "karten": [["0000:01:00.0", 16 * G]]}
    kennung = K.schluessel(a)
    assert kennung != K.schluessel({**a, "treiber": "600.2"})
    pfad = K.schreiben(kennung, w, {0: 15 * G, 1: 15 * G}, tmp_path)
    gelesen, grund = K.lesen(kennung, {0: 15 * G, 1: 15 * G}, tmp_path)
    assert grund == "gemerkt" and gelesen["gewaehlt"] == w["gewaehlt"]
    assert K.lesen(kennung, {0: 15 * G, 1: 9 * G}, tmp_path)[0] is None
    assert K.lesen(K.schluessel({}), {}, tmp_path) == (None, "noch nicht gemessen")
    d = json.loads(pfad.read_text(encoding="utf-8"))
    pfad.write_text(json.dumps({**d, "kennung": "fremd"}), encoding="utf-8")
    assert K.lesen(kennung, {0: 15 * G, 1: 15 * G}, tmp_path)[0] is None
    pfad.write_text("{", encoding="utf-8")
    assert K.lesen(kennung, {}, tmp_path)[0] is None
    with pytest.raises(Uds7ModellFehler):
        K.schreiben(kennung, {**w, "vollstaendig": False}, {}, tmp_path)


def test_andere_reihenfolge_wenn_die_schnellste_zuerst_nicht_passt():
    """Kleine Schichten vorn, eine große Ausgabeschicht hinten: vorn muss die kleinere, hier langsamere Karte liegen."""
    karten = [{"nr": 0, "frei": 100, "tempo": 400.0, "belegt": ""}, {"nr": 1, "frei": 60, "tempo": 200.0, "belegt": ""}]
    liste = K.kandidaten(karten, [30, 30], [0, 0], 90, reserve=0)
    ganz = next(k for k in liste if k["art"] == "ganz")
    assert ganz["karten"] == [1, 0] and ganz["schichten"] == [2, 1] and "Reihenfolge" in ganz["grund"]
    gleich = K.kandidaten(karten, [30, 30], [0, 0], 50, reserve=0)          # passt mit der schnellsten vorn: bleibt so
    assert next(k for k in gleich if k["art"] == "ganz")["karten"] == [0, 1]


@pytest.mark.parametrize("scheitert", [False, True])
def test_probe_misst_volle_laenge_trotz_antwortende(scheitert):
    """Befund 29.12.2026: ein Antwortende nach drei Schritten ließ die Probe schwanken und den langsameren Weg gewinnen."""
    from types import SimpleNamespace

    from uds7modell import ggml

    class Modell:
        tempo = {"n_ctx": 4096}
        tok = SimpleNamespace(kodieren=lambda _: list(range(50)))
        ende = {7}
        laengen: list[int] = []

        def erzeugen(self, ids, *, optionen):
            if scheitert:
                raise Uds7ModellFehler("Karte weg")
            n = 3 if self.ende else optionen["num_predict"]
            self.laengen.append(n)
            return {"ids": [1] * n, "erzeugen_s": n / 50}

    gm = Modell()
    if scheitert:
        with pytest.raises(Uds7ModellFehler):
            ggml._probe(gm)
    else:
        werte, token = ggml._probe(gm)
        assert len(werte) == ggml.KARTEN_PROBEN and len(token) == ggml.KARTEN_PROBE_TOKEN
        assert set(gm.laengen) == {ggml.KARTEN_PROBE_TOKEN}
    assert gm.ende == {7}                                     # danach gilt das Antwortende wieder
