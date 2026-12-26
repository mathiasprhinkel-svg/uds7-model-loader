"""Teilschritt des Prefills (Tempo ggml_ubatch, Host-Symbol u7g_ubatch_setzen): bisher n_ubatch = min(n_batch, 512) fest im Host. Mit
Experten im RAM und op_offload trägt ggml-cuda die Experten einer Schicht je Teilschritt über den Bus; das Erzeugen liest weiter aus dem
Expertencache (<= 32 Token je Schritt). Ohne Karte: Vorgabe, Fehlerwege, Reserve, Reihenfolge im Ladeweg; mit gebautem Host
(UDS7_GGML_HOST_TEST): Setzer und Leser der nativen Fassung."""
from __future__ import annotations

import ctypes as c
import inspect
import os
from pathlib import Path

import pytest
from uds7modell import ggml, lader
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]


def test_vorgabe_unveraendert() -> None:
    assert lader.TEMPO_VORGABE["ggml_ubatch"] is None
    assert ggml.ubatch_vorgabe({}) == (0, "Vorgabe: min(ggml_batch, 512)")
    assert ggml.ubatch_vorgabe({"ggml_ubatch": None})[0] == 0


@pytest.mark.parametrize(("tempo", "wert"), [({"ggml_ubatch": 1}, 1), ({"ggml_ubatch": 128}, 128),
                                             ({"ggml_batch": 4096, "ggml_ubatch": 2048}, 2048),
                                             ({"ggml_batch": 4096, "ggml_ubatch": 4096}, 4096)])
def test_vorgabe_gesetzt(tempo: dict, wert: int) -> None:
    assert ggml.ubatch_vorgabe(tempo) == (wert, "vorgegeben")


@pytest.mark.parametrize("tempo", [{"ggml_ubatch": 0}, {"ggml_ubatch": -1}, {"ggml_ubatch": 129}, {"ggml_ubatch": True},
                                   {"ggml_ubatch": 256.0}, {"ggml_ubatch": "512"}, {"ggml_batch": 1024, "ggml_ubatch": 2048}])
def test_vorgabe_falscher_wert(tempo: dict) -> None:
    """Über ggml_batch hinaus (Vorgabe 128) ist ein Fehler, kein stilles Kürzen."""
    with pytest.raises(Uds7ModellFehler, match="ggml_ubatch"):
        ggml.ubatch_vorgabe(tempo)


def test_reserve_waechst_mit_dem_teilschritt() -> None:
    assert ggml.reserve_gb(128) == ggml.reserve_gb(128, None) == ggml.reserve_gb(128, 0)      # bisheriger Wert unverändert
    assert ggml.reserve_gb(4096) == ggml.reserve_gb(4096, 512)
    assert ggml.reserve_gb(4096, 2048) == pytest.approx(ggml.RESERVE_FEST_GB + 2048 * ggml.RESERVE_JE_UBATCH_GB)
    assert ggml.reserve_gb(1024, 4096) == ggml.reserve_gb(1024, 1024)                            # nie über die Teilung


def test_ladeweg_setzt_nur_fuer_den_hauptkontext() -> None:
    q = inspect.getsource(ggml._laden)
    setzen = q.index("lib.u7g_ubatch_setzen(ubatch)")
    kontext = q.index("kontext = int(lib.u7g_kontext_ex(")
    zurueck = q.index("lib.u7g_ubatch_setzen(0)")
    assert setzen < kontext < zurueck < q.index("if kontext < 0:")
    assert q.index("ubatch, ubatch_grund = ubatch_vorgabe(tempo)") < setzen
    assert "kennt u7g_ubatch_setzen nicht" in q                       # gesetzter Wert ohne Symbol: Fehler, kein stiller Rückfall
    assert '"ubatch": {"wert": ubatch or min(int(tempo.get("ggml_batch") or BATCH), 512), "grund": ubatch_grund}' in q
    assert q.count("ubatch_vorgabe(t)[0]") == 1                        # Reserve der Schichtwahl folgt dem Teilschritt


def test_host_quelle() -> None:
    q = (MODUL / "nativ_ggml" / "uds7_ggml.cpp").read_text(encoding="utf-8")
    assert "U7G_EXPORT void u7g_ubatch_setzen(int n) { g_ubatch = n > 0 ? n : 0; }" in q
    assert "U7G_EXPORT int u7g_ubatch() { return g_ubatch.load(); }" in q
    assert "cp.n_ubatch = uint32_t(g_ubatch.load() > 0 ? std::min(g_ubatch.load(), n_batch) : std::min(n_batch, 512));" in q
    assert "U7G_EXPORT int u7g_fassung() { return 19; }" in q
    assert {n for n, _, _ in ggml.UBATCH_SYMBOLE} == {"u7g_ubatch_setzen", "u7g_ubatch"}


def _host() -> c.CDLL:
    pfad = os.environ.get("UDS7_GGML_HOST_TEST")
    if not pfad or not Path(pfad).is_file():
        pytest.skip("UDS7_GGML_HOST_TEST nennt keinen gebauten Host (uds7_ggml.dll / libuds7_ggml.so)")
    lib = c.CDLL(pfad)
    for name, rueck, args in ggml.UBATCH_SYMBOLE:
        f = getattr(lib, name)
        f.restype, f.argtypes = rueck, args
    return lib


@pytest.mark.parametrize(("ein", "aus"), [(2048, 2048), (1, 1), (0, 0), (-5, 0), (512, 512)])
def test_nativer_setzer(ein: int, aus: int) -> None:
    lib = _host()
    try:
        lib.u7g_ubatch_setzen(ein)
        assert lib.u7g_ubatch() == aus
    finally:
        lib.u7g_ubatch_setzen(0)


GIB = 2**30


def test_cache_teilschritt_vorgabe_16gb() -> None:
    """Entscheidung der (abwaegen rentabel): im Cache-Weg auf 16-GB-Karten ub1024, Reserve 2048."""
    tempo, v = ggml.cache_teilschritt_vorgaben({}, -1, 16 * GIB - 400 * 2**20)
    assert v["gesetzt"] and tempo == {"ggml_batch": 1024, "ggml_ubatch": 1024, "ggml_moe_cache_reserve_mib": 2048}
    assert ggml.ubatch_vorgabe(tempo) == (1024, "vorgegeben")
    assert ggml.moe_cache_vorgabe({**tempo, "ggml_moe_cache": "frei"}) == (-1, 2048)


@pytest.mark.parametrize(("tempo", "cache", "gib", "grund"), [
    ({}, 0, 16, "ohne Expertencache"),
    ({"ggml_batch": 128}, -1, 16, "vorgegeben"), ({"ggml_ubatch": 64}, -1, 16, "vorgegeben"),
    ({"ggml_moe_cache_reserve_mib": 1024}, -1, 16, "vorgegeben"),
    ({}, -1, 8, "ungemessen"), ({}, -1, 24, "ungemessen"), ({}, 4096, 0, "ungemessen")])
def test_cache_teilschritt_vorgabe_bleibt(tempo: dict, cache: int, gib: int, grund: str) -> None:
    aus, v = ggml.cache_teilschritt_vorgaben(tempo, cache, gib * GIB)
    assert aus is tempo and not v["gesetzt"] and grund in v["grund"]


def test_cache_teilschritt_im_ladeweg() -> None:
    q = inspect.getsource(ggml._laden)
    a = q.index("cache_mib, cache_reserve = moe_cache_vorgabe(")
    b = q.index("tempo, cache_teilschritt = cache_teilschritt_vorgaben(")
    assert a < b < q.index("ubatch, ubatch_grund = ubatch_vorgabe(tempo)") < q.index("kontext = int(lib.u7g_kontext_ex(")
    assert '"cache_teilschritt": cache_teilschritt' in q
    assert lader.TEMPO_VORGABE["ggml_ubatch"] is None and lader.TEMPO_VORGABE["ggml_batch"] is None


def test_ganz_teilschritt_vorgabe_16gb() -> None:
    """Auftrag der (abwaegen rentabel, Karte 1): ohne Cache und ganz auf der Karte batch/ubatch 1024."""
    tempo, v = ggml.ganz_teilschritt_vorgaben({"ggml_ctx": 12288}, 0, 16 * GIB - 400 * 2**20, lambda: 0)
    assert v["gesetzt"] and tempo == {"ggml_ctx": 12288, "ggml_batch": 1024, "ggml_ubatch": 1024}
    assert ggml.ubatch_vorgabe(tempo) == (1024, "vorgegeben")


def _nie() -> int:
    raise AssertionError("cpu_moe_auto darf hier nicht gerufen werden")


@pytest.mark.parametrize(("tempo", "cache", "gib", "auto", "grund"), [
    ({}, -1, 16, _nie, "Expertencache"), ({}, 4096, 16, _nie, "Expertencache"),
    ({"ggml_batch": 512}, 0, 16, _nie, "vorgegeben"), ({"ggml_ubatch": 256}, 0, 16, _nie, "vorgegeben"),
    ({"ggml_cpu_moe": 0}, 0, 16, _nie, "vorgegeben"), ({"ggml_reserve_gb": 1.5}, 0, 16, _nie, "vorgegeben"),
    ({}, 0, 8, _nie, "ungemessen"), ({}, 0, 24, _nie, "ungemessen"), ({}, 0, 0, _nie, "ungemessen"),
    ({}, 0, 16, lambda: 13, "nicht ganz auf der Karte (cpu_moe 13)")])
def test_ganz_teilschritt_vorgabe_bleibt(tempo: dict, cache: int, gib: int, auto, grund: str) -> None:
    aus, v = ggml.ganz_teilschritt_vorgaben(tempo, cache, gib * GIB, auto)
    assert aus is tempo and not v["gesetzt"] and grund in v["grund"]


def test_ganz_teilschritt_im_ladeweg() -> None:
    q = inspect.getsource(ggml._laden)
    a = q.index("tempo, cache_teilschritt = cache_teilschritt_vorgaben(")
    b = q.index("tempo, ganz_teilschritt = ganz_teilschritt_vorgaben(")
    assert a < b < q.index("ubatch, ubatch_grund = ubatch_vorgabe(tempo)") < q.index("handle = int(lib.u7g_modell_laden_ex(")
    # 23.12.2026: geprüft wird mit der größeren Reserve, sonst legte der Lader danach Experten in den RAM (langsamer, ungenauer)
    assert "lambda: _cpu_moe_auto({**tempo, **GANZ_TEILSCHRITT_VORGABEN})" in q
    assert "lambda: _cpu_moe_auto({**tempo, **GANZ_TEILSCHRITT_KLEIN})" in q
    assert "if ganz_teilschritt[\"gesetzt\"]:\n                cpu_moe = None" in q
    assert '"ganz_teilschritt": ganz_teilschritt' in q
    assert q.index("if cpu_moe is None:\n            cpu_moe = _cpu_moe_auto()") > b


def test_ganz_teilschritt_nur_wenn_er_ganz_passt() -> None:
    """Qwen3.6-35B-A3B UD-Q3_K_S auf Karte 0 (23.12.2026): mit 128 passt alles, mit 1024 lägen 2 Schichten im RAM -> 256."""
    frei, kontext = 15908995072, 149749760 / 1e9
    groessen = {"token_embd.weight": 417177600, "output.weight": 15348206080 - 417177600 - 40 * 322908979}
    groessen |= {f"blk.{s}.ffn_up_exps.weight": 322908979 for s in range(40)}
    klein = ggml.cpu_moe_waehlen(groessen, frei, ggml.reserve_gb(ggml.BATCH) + kontext)
    gross = ggml.cpu_moe_waehlen(groessen, frei, ggml.reserve_gb(1024, 1024) + kontext)
    assert (klein, gross) == (0, 2)
    tempo: dict = {}
    aus, v = ggml.ganz_teilschritt_vorgaben(tempo, 0, 16 * GIB - 400 * 2**20, lambda: gross)
    assert aus is tempo and not v["gesetzt"] and "cpu_moe 2" in v["grund"]
    mittel = ggml.cpu_moe_waehlen(groessen, frei, ggml.reserve_gb(256, 256) + kontext)
    aus, v = ggml.ganz_teilschritt_vorgaben(tempo, 0, 16 * GIB - 400 * 2**20, lambda: gross, lambda: mittel)
    assert mittel == 0 and v["gesetzt"] and aus == {"ggml_batch": 256, "ggml_ubatch": 256} and tempo == {}
    aus, v = ggml.ganz_teilschritt_vorgaben(tempo, 0, 16 * GIB - 400 * 2**20, lambda: gross, lambda: 1)   # auch 256 passt nicht
    assert aus is tempo and not v["gesetzt"]
    aus, _ = ggml.ganz_teilschritt_vorgaben(tempo, 0, 16 * GIB - 400 * 2**20, lambda: 0, _nie)   # 1024 passt: 256 nicht gefragt
    assert aus["ggml_ubatch"] == 1024


def test_dicht_ganz_mit_groesserer_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    """23.12.2026 (Karte 1, 7 dichte Modelle): batch/ubatch 1024 auch für dichte Modelle, aber nur, wenn sie mit der größeren Reserve
    (reserve_gb(1024, 1024) = 1,274 GB statt 0,378) samt Kontext ganz auf die Karte passen."""
    groessen = {"token_embd.weight": 10**9, "output.weight": 10**9, **{f"blk.{s}.ffn_up.weight": 10**9 for s in range(4)}}
    md = {"general.architecture": "x", "x.block_count": 4}
    monkeypatch.setattr(ggml, "_soll", lambda m: {n: {"bytes": b} for n, b in groessen.items()})
    monkeypatch.setattr(ggml, "gguf_metadaten", lambda m: md)
    bedarf = 5 * 10**9   # Ausgabe + 4 Schichten auf der Karte (Eingabe-Einbettung bleibt im RAM)
    gross = int(ggml.reserve_gb(1024, 1024) * 1e9)
    klein = int(ggml.reserve_gb(ggml.BATCH) * 1e9)
    assert gross > klein
    assert ggml.dicht_ganz(object(), None, None, {}, "cuda", bedarf + gross, 0, object()) == 0
    assert ggml.dicht_ganz(object(), None, None, {}, "cuda", bedarf + klein, 0, object()) == 1   # passt nur mit der alten Reserve
    tempo, v = ggml.ganz_teilschritt_vorgaben({}, 0, 16 * GIB - 400 * 2**20,
                                              lambda: ggml.dicht_ganz(object(), None, None, {}, "cuda", bedarf + gross, 0, object()))
    assert v["gesetzt"] and tempo["ggml_ubatch"] == 1024


def test_dicht_ganz_im_ladeweg() -> None:
    q = inspect.getsource(ggml._laden)
    assert "lambda: dicht_ganz(modell, mtp, mtp_info, tempo, art, k[karte][0]" in q
    assert '"Modell ohne Expertentensoren"' not in q
