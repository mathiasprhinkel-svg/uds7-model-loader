"""Weg je Prompt-Länge (Tempo ggml_promptweg, Host-Symbol u7g_promptweg_setzen, llama.cpp-Patch llama_set_moe_bypass): im Cache-Weg
kam der Prefill kurzer Prompts auf 100-130 statt rund 400 Token/s der Vorgabe (22.12.2026). Prompts mit 2 bis n-1 Token rechnen ohne
Expertencache und ohne op_offload, ab n und beim Erzeugen wie bisher; Vorgabe aus. Ohne Karte: Vorgabe, Fehlerwege, Reihenfolge im
Ladeweg, Host- und Patchquelle; mit gebautem Host (UDS7_GGML_HOST_TEST): Setzer und Leser der nativen Fassung."""
from __future__ import annotations

import ctypes as c
import inspect
import os
from pathlib import Path

import pytest
from uds7modell import ggml, lader
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]


def test_vorgabe_aus() -> None:
    assert lader.TEMPO_VORGABE["ggml_promptweg"] is None
    for tempo in ({}, {"ggml_promptweg": None}, {"ggml_promptweg": "aus"}, {"ggml_promptweg": 0}):
        assert ggml.promptweg_vorgabe(tempo, 0) == (0, "Vorgabe: aus")
        assert ggml.promptweg_vorgabe(tempo, 4096) == (0, "Vorgabe: aus")


@pytest.mark.parametrize("wert", [2, 33, 256, 100000])
def test_vorgabe_gesetzt(wert: int) -> None:
    assert ggml.promptweg_vorgabe({"ggml_promptweg": wert}, -1) == (wert, "vorgegeben")


@pytest.mark.parametrize("w", [1, -3, True, 64.0, "64", "an"])
def test_vorgabe_falscher_wert(w: object) -> None:
    with pytest.raises(Uds7ModellFehler, match="ggml_promptweg"):
        ggml.promptweg_vorgabe({"ggml_promptweg": w}, -1)


def test_nur_mit_expertencache() -> None:
    """Ohne Cache gibt es nichts zu umgehen: Fehler statt stiller Wirkungslosigkeit."""
    with pytest.raises(Uds7ModellFehler, match="nur mit Expertencache"):
        ggml.promptweg_vorgabe({"ggml_promptweg": 256}, 0)


def test_ladeweg_setzt_nur_fuer_den_hauptkontext() -> None:
    q = inspect.getsource(ggml._laden)
    setzen = q.index("lib.u7g_promptweg_setzen(promptweg)")
    kontext = q.index("kontext = int(lib.u7g_kontext_ex(")
    zurueck = q.index("lib.u7g_promptweg_setzen(0)")
    assert setzen < kontext < zurueck < q.index("if kontext < 0:")
    assert q.index("promptweg, promptweg_grund = promptweg_vorgabe(tempo, cache_mib)") < setzen
    assert "kennt u7g_promptweg_setzen nicht" in q
    assert '"promptweg": {"wert": promptweg, "grund": promptweg_grund}' in q


def test_host_quelle() -> None:
    q = (MODUL / "nativ_ggml" / "uds7_ggml.cpp").read_text(encoding="utf-8")
    assert "U7G_EXPORT void u7g_promptweg_setzen(int n) { g_promptweg = n > 0 ? n : 0; }" in q
    assert "U7G_EXPORT int u7g_promptweg() { return g_promptweg.load(); }" in q
    assert 'L.sym("llama_set_moe_bypass")' in q
    # entschieden nach der vollen Promptlänge (u7g_prefill_wieder rechnet nur den Rest, der Weg bleibt der des Neurechnens)
    assert "const bool umgehen = k->promptweg > 0 && n_weg > 1 && n_weg < k->promptweg;" in q and "if (n_weg < 0) n_weg = n;" in q
    # immer zurückschalten, auch wenn llama_decode scheitert
    rumpf = q[q.index("static int dekodieren(Kontext * k"):q.index("static int dekodieren_stuecke(Kontext * k, llama_token * ids, int n) {")]
    assert rumpf.index("L.set_moe_bypass(k->ctx, true);") < rumpf.index("const int r = dekodieren_stuecke(k, ids, n);") \
        < rumpf.index("L.set_moe_bypass(k->ctx, false);") < rumpf.index("return r;")
    assert '"Weg je Prompt-Länge nur mit Expertencache"' in q and "llama.cpp ohne llama_set_moe_bypass" in q
    assert "U7G_EXPORT int u7g_fassung() { return 19; }" in q
    assert {n for n, _, _ in ggml.PROMPTWEG_SYMBOLE} == {"u7g_promptweg_setzen", "u7g_promptweg"}


def test_patch_beschrieben() -> None:
    p = MODUL / "nativ_ggml" / "patches" / "llama-b13146-moe-bypass.patch"
    t = p.read_text(encoding="utf-8")
    for teil in ("ggml_backend_sched_set_op_offload", "llama_set_moe_bypass", "moe_bypass ? nullptr : moe_cache.get()",
                 "gf_res_prev_active = nullptr;"):
        assert teil in t
    assert "llama-b13146-moe-bypass.patch" in (p.parent / "README.md").read_text(encoding="utf-8")


def _host() -> c.CDLL:
    pfad = os.environ.get("UDS7_GGML_HOST_TEST")
    if not pfad or not Path(pfad).is_file():
        pytest.skip("UDS7_GGML_HOST_TEST nennt keinen gebauten Host (uds7_ggml.dll / libuds7_ggml.so)")
    lib = c.CDLL(pfad)
    for name, rueck, args in ggml.PROMPTWEG_SYMBOLE:
        f = getattr(lib, name)
        f.restype, f.argtypes = rueck, args
    return lib


@pytest.mark.parametrize(("ein", "aus"), [(256, 256), (2, 2), (0, 0), (-5, 0)])
def test_nativer_setzer(ein: int, aus: int) -> None:
    lib = _host()
    try:
        lib.u7g_promptweg_setzen(ein)
        assert lib.u7g_promptweg() == aus
    finally:
        lib.u7g_promptweg_setzen(0)


def test_mtp_weg_quelle() -> None:
    """Mit MTP rechnet uds7_spec den Prompt selbst (u7s_erzeugen); dort gilt dieselbe Schwelle, llama_set_moe_bypass wird zur
    Laufzeit gesucht (uds7_spec lädt weiter mit ungepatchtem llama.cpp)."""
    q = (MODUL / "nativ_ggml" / "uds7_spec.cpp").read_text(encoding="utf-8")
    assert "U7S_EXPORT int u7s_promptweg_setzen(int64_t h, int n) {" in q
    assert 'GetProcAddress(m, "llama_set_moe_bypass")' in q and 'dlsym(RTLD_DEFAULT, "llama_set_moe_bypass")' in q
    assert "#define NOMINMAX" in q
    rumpf = q[q.index("U7S_EXPORT int u7s_erzeugen("):q.index("const double t_prompt = jetzt() - t0;")]
    assert "n - 1 > 1 && n - 1 < s->promptweg" in rumpf
    assert rumpf.index("if (umgehen) umgehen(s->ctx_tgt, true);") < rumpf.index("llama_process(s->ctx_tgt") < rumpf.index("umgehen(s->ctx_tgt, false);")
    assert "~Zurueck() { if (f) f(c, false); }" in rumpf          # auch bei vorzeitigem return zurückschalten
    assert "U7S_EXPORT int u7s_fassung() { return 2; }" in q
    g = inspect.getsource(ggml)
    assert 'spek.u7s_promptweg_setzen(c.c_int64(spek_handle), promptweg)' in g
    assert "uds7_spec ohne u7s_promptweg_setzen (MTP-Weg)" in g
