"""Expertencache-Simulator: Python-Referenz uds7modell.expertencache und native Fassung in der eigenen Bibliothek
uds7_expertencache (nativ_expertencache/, getrennt vom Inferenz-Host). Ohne Karte und ohne llama.cpp; die nativen Tests
laufen, wenn die Bibliothek über UDS7_EXPERTENCACHE_LIB (oder _nativ im Paket) zu finden ist, sonst übersprungen."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np
import pytest
from uds7modell import expertencache as ec
from uds7modell import ggml
from uds7modell.fehler import Uds7ModellFehler

_MODUL = Path(__file__).resolve().parents[1]


def _host():
    try:
        return ec.nativ_bibliothek()
    except Uds7ModellFehler as f:
        pytest.skip(f"Bibliothek uds7_expertencache fehlt: {f}")


def _schritt(ids_je_schicht, n_tokens=1, abschnitt="a", vorhersage=None):
    ids = np.asarray(ids_je_schicht, np.int32)
    return ec.Schritt(ids, n_tokens, abschnitt, vorhersage, np.full(ids.shape, 1.0 / max(1, ids.shape[1]), np.float32))


def _zufallsspur(rng, n_prompt, n_erz, n_schicht=4, n_experte=32, k=4, name="z"):
    t = n_prompt + n_erz
    # Experten mit Häufung (Zipf), damit Treffer und Verdrängung vorkommen
    p = 1.0 / np.arange(1, n_experte + 1) ** 1.1
    p /= p.sum()
    j = np.stack([np.stack([rng.choice(n_experte, k, replace=False, p=p) for _ in range(n_schicht)]) for _ in range(t)]).astype(np.uint8)
    phase = np.array([0] * n_prompt + [1] * n_erz, np.int8)
    v = {}
    for d in (1, 2):
        x = np.full((t, n_schicht, 32), 255, np.uint8)
        for r in range(t):
            for s in range(d - 1, n_schicht):
                rest = [e for e in rng.permutation(n_experte) if e not in j[r, s]]
                x[r, s] = np.array(list(j[r, s][rng.permutation(k)]) + rest[: 32 - k], np.uint8)[:32] if rng.random() < 0.8 else \
                    np.array(rest[:32] + [255] * max(0, 32 - len(rest)), np.uint8)[:32]
        v[d] = x
    return ec.Spur(name, j, np.full(j.shape, 1.0 / k, np.float16), phase, v)


def _zufallsfolge(seed=1, n_experte=32):
    rng = np.random.default_rng(seed)
    spuren = {1: _zufallsspur(rng, 6, 40, n_experte=n_experte), 2: _zufallsspur(rng, 20, 30, n_experte=n_experte),
              3: _zufallsspur(rng, 40, 10, n_experte=n_experte)}
    return ec.folge_spuren(spuren, (1, 2, 3))


# ------------------------------------------------------------------------------------------------------------------ Verfahren
def test_lru_von_hand():
    c = ec.LRU(2, 1, 8)
    folge = [[0], [1], [0], [2], [1]]
    erg = [c.planen(0, x, 1) for x in folge]
    assert [t for t, _ in erg] == [0, 0, 1, 0, 0]
    assert [f for _, f in erg] == [[0], [1], [], [2], [1]]          # [2] verdrängt 1 (zuletzt alt), [1] verdrängt 0


def test_classlru_von_hand_klasse_schuetzt():
    c = ec.ClassLRU(2, 1, 8)
    for _ in range(3):
        c.planen(0, [0], 1)                                           # CRF 1 -> 1,9946 -> 2,9838: Klasse 1
    assert c._klasse(0) == 1 and math.isclose(c.crf[0], 1 + 2 ** (-1 / 128) * (1 + 2 ** (-1 / 128)), rel_tol=1e-6)
    assert c.planen(0, [1], 1) == (0, [1])                            # leerer Platz
    assert c.planen(0, [2], 1) == (0, [2])                            # Opfer: Experte 1 (Klasse 0, Alter 1) vor 0 (Klasse 1, Alter 2/2)
    assert c.enthaelt(0, 0) and not c.enthaelt(0, 1)
    assert c.planen(0, [0], 1)[0] == 1


def test_vorab_mit_wahrer_vorhersage_trifft_alles():
    rng = np.random.default_rng(3)
    j = rng.integers(0, 64, (30, 3, 8)).astype(np.int32)
    folge = []
    for t in range(30):
        ids = j[t]
        v1 = np.full((3, 32), 255, np.uint8)
        for s in range(3):
            v1[s, :8] = j[t, s]
        folge.append(_schritt(ids, 1, "a", {1: v1}))
    r = ec.simulieren(folge, "classlru", 64, vorab=ec.Vorab((1,), 8, "nutzung"), n_experte=64)
    assert r["klein"]["fehlgriffe"] == 0 and r["klein"]["quote"] == 1.0
    assert r["vorab_bilanz"]["genutzt"] == r["klein"]["vorab"] > 0 and r["vorab_bilanz"]["verworfen"] == 0


def test_belady_ist_obergrenze_und_zaehlweise():
    folge = _zufallsfolge(5)
    fehl = {}
    for v in ("classlru", "lru", "zerfall", "kontextgewicht"):
        r = ec.simulieren(folge, v, 40, n_experte=32)
        fehl[v] = r["klein"]["fehlgriffe"] + r["gross"]["fehlgriffe"]
    b = ec.simulieren(folge, "belady", 40)
    assert all(b["klein"]["fehlgriffe"] + b["gross"]["fehlgriffe"] <= x for x in fehl.values())
    # Prompts 6 (klein), 20 (gross), 40 (ohne): Zählweise wie upstream stats_small/stats_large
    assert b["klein"]["schritte"] == 1 + 40 + 30 + 10 and b["gross"]["schritte"] == 1 and b["ohne"]["schritte"] == 1
    assert b["ohne"]["treffer"] == b["ohne"]["fehlgriffe"] == 0


def test_fenster_vorab_und_kalt():
    folge = _zufallsfolge(6)
    for vb in (ec.Vorab((), 4, "nutzung", fenster=8), ec.Vorab((1,), 4, "kalt"), ec.Vorab((1, 2), 2, "nutzung")):
        r = ec.simulieren(folge, "classlru", 40, vorab=vb, n_experte=32)
        bil = r["vorab_bilanz"]
        assert r["klein"]["vorab"] == bil["genutzt"] + bil["verworfen"] + bil["offen"]


# -------------------------------------------------------------------------------------------------------------------- Zeit
def test_zeitlinie_ohne_fehlgriff_ist_t0_und_ein_durchgang_seriell():
    sz = np.zeros((5, 40, 4), np.int32)
    sz[:, :, 0] = 8
    z = ec.zeitlinie(sz, t0_s=0.0278, c_s=0.0002)
    assert math.isclose(z["ms_je_token"], 27.8, abs_tol=1e-6)
    sz[:, 3, 1] = 10                                                   # 10 Fehlgriffe je Token, ein Durchgang: t0 + 10 c
    z = ec.zeitlinie(sz, t0_s=0.0278, c_s=0.0002)
    assert math.isclose(z["ms_je_token"], 27.8 + 2.0, abs_tol=1e-6)
    z2 = ec.zeitlinie(sz, t0_s=0.0278, c_s=0.0002, zwei_durchgaenge=True)
    assert 27.8 <= z2["ms_je_token"] < z["ms_je_token"]


def test_kalibrieren_findet_t0_und_c():
    ja = {f"a{i}": {"schritte": s, "fehlgriffe": f} for i, (s, f) in enumerate(((100, 9000), (120, 8000), (3, 100), (50, 6000)))}
    gem = {a: x["schritte"] * 0.03 + x["fehlgriffe"] * 0.0002 for a, x in ja.items()}
    k = ec.kalibrieren(ja, gem, experte_bytes=6_000_000)
    assert math.isclose(k["t0_ms"], 30.0, abs_tol=1e-3) and math.isclose(k["ms_je_fehlgriff"], 0.2, abs_tol=1e-4)
    assert k["bus_gbs_wirksam"] == 30.0


def test_folge_bf16_1_aufbau():
    rng = np.random.default_rng(2)
    sp = {1: _zufallsspur(rng, 33, 128), 2: _zufallsspur(rng, 26, 128), 3: _zufallsspur(rng, 29, 3)}
    f = ec.folge_bf16_1(sp)
    r = ec.simulieren(f, "lru", 64, n_experte=32)
    assert r["klein"]["schritte"] == 20 + 2 * (113 + 127 + 3) and r["gross"]["schritte"] == 4 and r["ohne"]["schritte"] == 3
    assert ec.folge_aus_text(sp, "1-2")[0].n_tokens == 33 and len(ec.folge_aus_text(sp, "3")) == 4


# ------------------------------------------------------------------------------------------------------------------- negativ
@pytest.mark.parametrize("aufruf", [
    lambda: ec.ClassLRU(0, 1, 8),
    lambda: ec.ClassLRU(2, 1, 8).planen(0, [0, 1, 2], 1),
    lambda: ec.ClassLRU(4, 1, 8).planen(0, [9], 1),
    lambda: ec.LRU(2, 1, 8).planen(0, [0, 1, 2], 1),
    lambda: ec.Vorab((1,), 0),
    lambda: ec.Vorab((0,), 4),
    lambda: ec.Vorab((1,), 4, "warm"),
    lambda: ec.Vorab((1,), 4, fenster=4),
    lambda: ec.Vorab((), 4),
    lambda: ec.verfahren_neu("fifo", 4, 1, 8),
    lambda: ec.simulieren([], "lru", 4),
    lambda: ec.simulieren(_zufallsfolge(1), "belady", 40, vorab=ec.Vorab()),
    lambda: ec.zeitlinie(np.zeros((3, 4)), t0_s=0.02, c_s=0.001),
    lambda: ec.zeitlinie(np.zeros((0, 4, 4)), t0_s=0.02, c_s=0.001),
    lambda: ec.zeit_je_token(1, 0, t0_s=0.0, bus_gbs=1),
    lambda: ec.kalibrieren({"a": {"schritte": 1, "fehlgriffe": 1}}, {"a": 1.0}),
    lambda: ec.spur_laden("gibt-es-nicht.npz"),
    lambda: ec.folge_aus_text({}, "x-y"),
    lambda: ec.folge_aus_text({}, "4"),
])
def test_fehler(aufruf):
    with pytest.raises(Uds7ModellFehler):
        aufruf()


def test_quelle_eigene_bibliothek_getrennt_vom_host():
    ecc = (_MODUL / "nativ_expertencache" / "uds7_expertencache.cpp").read_text(encoding="utf-8")
    cm = (_MODUL / "nativ_expertencache" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "add_library(uds7_expertencache SHARED uds7_expertencache.cpp)" in cm and "LLAMA_CPP" not in cm
    assert f"UDS7_EC_EXPORT int32_t uds7_ec_fassung() {{ return {ec.EC_FASSUNG}; }}" in ecc
    for name in ("uds7_ec_neu", "uds7_ec_frei", "uds7_ec_planen", "uds7_ec_vorab", "uds7_ec_bilanz", "uds7_ec_folge", "uds7_ec_fehler"):
        assert f" {name}(" in ecc
    # der Inferenz-Host bleibt unberührt (Werkzeug als eigenes Modul)
    host = (_MODUL / "nativ_ggml" / "CMakeLists.txt").read_text(encoding="utf-8") + (_MODUL / "nativ_ggml" / "uds7_ggml.cpp").read_text(
        encoding="utf-8")
    assert "expertencache" not in host and "uds7_ec_" not in host and "nativ_bibliothek" not in Path(ggml.__file__).read_text(encoding="utf-8")


def test_bibliothek_fehlt_klar_gemeldet(tmp_path, monkeypatch):
    monkeypatch.setenv(ec.EC_UMGEBUNG, str(tmp_path / "gibt-es-nicht.dll"))
    monkeypatch.setattr(ec, "_NATIV", {})
    with pytest.raises(Uds7ModellFehler, match="uds7_expertencache nicht gefunden"):
        ec.nativ_bibliothek(tmp_path / "auch-nicht.dll")


# --------------------------------------------------------------------------------------------------------------------- nativ
@pytest.mark.parametrize("verf,slots,kw,vb", [
    ("classlru", 40, {}, None), ("classlru", 34, {"halbwertszeit": 16.0}, None), ("lru", 40, {}, None),
    ("classlru", 40, {}, ec.Vorab((1,), 4, "nutzung")), ("classlru", 36, {}, ec.Vorab((1, 2), 8, "kalt")),
    ("lru", 44, {}, ec.Vorab((2,), 4, "nutzung")), ("lru", 36, {}, ec.Vorab((1,), 8, "kalt")),
])
def test_nativ_gleich_python(verf, slots, kw, vb):
    lib = _host()
    for seed in (1, 2):
        folge = _zufallsfolge(seed)
        rp = ec.simulieren(folge, verf, slots, vorab=vb, je_schicht=True, n_experte=32, **kw)
        rn = ec.simulieren(folge, verf, slots, vorab=vb, je_schicht=True, n_experte=32, nativ=lib, **kw)
        assert np.array_equal(rp.pop("schichtzaehler"), rn.pop("schichtzaehler"))
        assert rn.pop("nativ") and rp == rn


def test_nativ_fehler():
    lib = _host()
    assert not lib.uds7_ec_neu(0, 0, 1, 8, 128.0) and b"Pl" in lib.uds7_ec_fehler()
    assert not lib.uds7_ec_neu(0, 4, 1, 8, 0.0) and not lib.uds7_ec_neu(7, 4, 1, 8, 128.0)
    h = lib.uds7_ec_neu(0, 2, 1, 8, 128.0)
    try:
        ids = (ctypes.c_int32 * 3)(0, 1, 2)
        t, f = ctypes.c_int32(), ctypes.c_int32()
        assert lib.uds7_ec_planen(h, 0, ids, 3, 1, ctypes.byref(t), ctypes.byref(f)) == -2      # mehr Experten als Plätze
        ids[0] = 9
        assert lib.uds7_ec_planen(h, 0, ids, 1, 1, ctypes.byref(t), ctypes.byref(f)) == -4      # Experte außerhalb
        assert lib.uds7_ec_planen(h, 1, ids, 1, 1, ctypes.byref(t), ctypes.byref(f)) == -1      # Schicht außerhalb
        ids[0] = 3
        assert lib.uds7_ec_planen(h, 0, ids, 1, 1, ctypes.byref(t), ctypes.byref(f)) == 0 and (t.value, f.value) == (0, 1)
    finally:
        lib.uds7_ec_frei(h)
    folge = _zufallsfolge(1)
    with pytest.raises(Uds7ModellFehler, match="nur in Python"):
        ec.simulieren(folge, "zerfall", 40, nativ=lib, n_experte=32)
    with pytest.raises(Uds7ModellFehler, match="Fenster"):
        ec.simulieren(folge, "classlru", 40, vorab=ec.Vorab((), 4, fenster=4), nativ=lib, n_experte=32)
    with pytest.raises(Uds7ModellFehler, match="mehr Experten"):
        ec.simulieren(folge, "classlru", 3, nativ=lib, n_experte=32)
