"""Expertencache mit CPU-Anteil (upstream llama_moe_cache moe_cache_cpu_share, [EXPERIMENTAL]): die Karte rechnet die Treffer aus ihrem
Cache, die CPU zugleich einen Anteil der Fehlgriffe aus den Host-Experten, statt sie über den Bus hochzuladen. Bis Host-Fassung 19 setzte
der Host den Anteil fest auf 0. Ohne Karte: Vorgabe, Fehlerwege, Reihenfolge im Ladeweg; mit gebautem Host (UDS7_GGML_HOST_TEST):
Setzer und Leser der nativen Fassung."""
from __future__ import annotations

import ctypes as c
import inspect
import math
import os
from pathlib import Path

import pytest
from uds7modell import ggml, lader
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]


def test_vorgabe_aus() -> None:
    for tempo in ({}, {"ggml_moe_cpu_anteil": None}, {"ggml_moe_cpu_anteil": "aus"}, {"ggml_moe_cpu_anteil": False}):
        anteil, grund = ggml.moe_cpu_anteil_vorgabe(tempo, 0)
        assert anteil == 0.0 and grund.startswith("aus")
    assert ggml.moe_cpu_anteil_vorgabe({"ggml_moe_cpu_anteil": 0}, 0)[0] == 0.0       # 0 auch ohne Cache erlaubt
    assert lader.TEMPO_VORGABE["ggml_moe_cpu_anteil"] is None


@pytest.mark.parametrize("wert", [1, 1.0, 0.5, 0.75, 0.001])
def test_vorgabe_mit_cache(wert: float) -> None:
    assert ggml.moe_cpu_anteil_vorgabe({"ggml_moe_cpu_anteil": wert}, -1) == (float(wert), "vorgegeben")
    assert ggml.moe_cpu_anteil_vorgabe({"ggml_moe_cpu_anteil": wert}, 4096) == (float(wert), "vorgegeben")


@pytest.mark.parametrize("wert", [1.5, -0.1, "viel", True, [0.5], float("nan")])
def test_vorgabe_falscher_wert(wert: object) -> None:
    with pytest.raises(Uds7ModellFehler, match="ggml_moe_cpu_anteil"):
        ggml.moe_cpu_anteil_vorgabe({"ggml_moe_cpu_anteil": wert}, -1)


def test_vorgabe_ohne_cache_ist_fehler() -> None:
    """Kein stiller Rückfall: ein Anteil ohne Expertencache würde nichts bewirken."""
    with pytest.raises(Uds7ModellFehler, match="braucht den Expertencache"):
        ggml.moe_cpu_anteil_vorgabe({"ggml_moe_cpu_anteil": 1.0}, 0)


def test_ladeweg_setzt_nur_fuer_den_hauptkontext() -> None:
    """Im Ladeweg: Anteil vor `u7g_kontext_ex` setzen und danach auf 0 zurück (MTP-Kontext und spätere ohne), Fäden wie bei
    Experten im RAM, Ladestand nennt Wert und Grund."""
    q = inspect.getsource(ggml._laden)
    setzen = q.index("lib.u7g_moe_cache_cpu_anteil_setzen(c.c_float(cpu_anteil))")
    kontext = q.index("kontext = int(lib.u7g_kontext_ex(")
    zurueck = q.index("lib.u7g_moe_cache_cpu_anteil_setzen(c.c_float(0.0))")
    assert setzen < kontext < zurueck < q.index("if kontext < 0:")
    assert q.index("cpu_anteil, cpu_anteil_grund = moe_cpu_anteil_vorgabe(tempo, cache_mib)") < q.index("handle = int(lib.u7g_modell_laden_ex(")
    assert "0 if cache_mib and not cpu_anteil else int(cpu_moe)" in q
    assert '"cpu_anteil": {"wert": cpu_anteil, "grund": cpu_anteil_grund}' in q


def test_host_quelle_reicht_den_anteil_durch() -> None:
    q = (MODUL / "nativ_ggml" / "uds7_ggml.cpp").read_text(encoding="utf-8")
    assert "U7G_EXPORT void u7g_moe_cache_cpu_anteil_setzen(float anteil)" in q
    assert "U7G_EXPORT float u7g_moe_cache_cpu_anteil()" in q
    assert "cp.moe_cache_cpu_share = cache_bytes > 0 ? g_moe_cache_cpu_anteil.load() : 0.0f;" in q
    assert "cp.moe_cache_cpu_share = 0.0f;" not in q
    assert "U7G_EXPORT int u7g_fassung() { return 19; }" in q    # keine neue Fassung (Kern-), Abfrage über das Symbol
    assert {n for n, _, _ in ggml.MOE_CPU_ANTEIL_SYMBOLE} == {"u7g_moe_cache_cpu_anteil_setzen", "u7g_moe_cache_cpu_anteil"}


def _host() -> c.CDLL:
    pfad = os.environ.get("UDS7_GGML_HOST_TEST")
    if not pfad or not Path(pfad).is_file():
        pytest.skip("UDS7_GGML_HOST_TEST nennt keinen gebauten Host (uds7_ggml.dll / libuds7_ggml.so)")
    lib = c.CDLL(pfad)
    for name, rueck, args in ggml.MOE_CPU_ANTEIL_SYMBOLE:
        f = getattr(lib, name)
        f.restype, f.argtypes = rueck, args
    return lib


@pytest.mark.parametrize(("ein", "aus"), [(0.5, 0.5), (1.0, 1.0), (0.0, 0.0), (2.0, 1.0), (-0.5, 0.0), (float("nan"), 0.0),
                                          (float("inf"), 1.0), (0.25, 0.25)])
def test_host_setzer_begrenzt(ein: float, aus: float) -> None:
    """Native Fassung: Setzer begrenzt auf [0, 1], NaN gilt als 0; ohne u7g_oeffnen aufrufbar (keine Karte, kein llama)."""
    lib = _host()
    lib.u7g_moe_cache_cpu_anteil_setzen(c.c_float(ein))
    assert math.isclose(lib.u7g_moe_cache_cpu_anteil(), aus, abs_tol=0.0)
    lib.u7g_moe_cache_cpu_anteil_setzen(c.c_float(0.0))
    assert lib.u7g_moe_cache_cpu_anteil() == 0.0
