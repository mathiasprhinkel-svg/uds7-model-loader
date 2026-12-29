"""Schicht-Prefill: Stufen nach Kontext, Automatik und Handwerte. Ohne Modell und Karte."""
import sys
from pathlib import Path

import pytest

for _p in (Path(__file__).resolve().parents[1] / "referenz",):
    sys.path.insert(0, str(_p))
from uds7modell.fehler import Uds7ModellFehler  # noqa: E402
from uds7modell.ggml import SCHICHT_HANDWERTE, schicht_automatik, schichtprofil  # noqa: E402

MD = {"general.architecture": "qwen4exp", "general.file_type": 15, "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}
FREI = 15172 << 20   # Karte 0 (16 GB) laut ggml, 29.12.2026
AN = {"ggml_schicht_ab": 16384}


@pytest.mark.parametrize("ctx,cpu,gruppe", [(32768, 22, 3), (32769, 24, 3), (65536, 24, 3), (65537, 30, 4), (131072, 30, 4)])
def test_stufen(ctx, cpu, gruppe):
    for vorgabe in ({}, AN):
        t, werte = schichtprofil(vorgabe, MD, FREI, ctx)
        assert werte == (2048, 16384, gruppe, 256, 1)
        assert (t["ggml_cpu_moe"], t["ggml_batch"], t["ggml_ubatch"], t["ggml_op_offload"], t["ggml_moe_cache"]) == (cpu, 2048, 2048, 1, "aus")
        assert "ggml_cpu_moe" not in vorgabe


@pytest.mark.parametrize("ctx", [4096, 32767, 131073, 262144])
def test_automatik_nur_im_gemessenen_bereich(ctx):
    assert schichtprofil({}, MD, FREI, ctx) == ({}, None)


def test_automatik_andere_modelle_und_karten():
    for md in ({**MD, "general.architecture": "qwen3moe"}, {**MD, "general.file_type": 32}, {**MD, "qwen4exp.nextn_predict_layers": 0}):
        assert schichtprofil({}, md, FREI, 131072) == ({}, None)
    assert not schicht_automatik({}, MD, 24000 << 20, 131072)           # größere Karte: nicht gemessen
    assert schichtprofil({}, MD, 11000 << 20, 131072) == ({}, None)      # 12-GB-Karte: passt nicht


@pytest.mark.parametrize("name", SCHICHT_HANDWERTE)
def test_handwert_schaltet_automatik_ab(name):
    assert schichtprofil({name: 1}, MD, FREI, 131072)[1] is None


def test_aus():
    t = {"ggml_schicht_ab": 0}
    assert schichtprofil(t, MD, FREI, 131072) == (t, None)


def test_grenze_und_handwerte():
    assert schichtprofil(AN, MD, (14760 + 256) << 20)[1] and not schichtprofil(AN, MD, (14760 + 255) << 20)[1]
    t, werte = schichtprofil({**AN, "ggml_cpu_moe": 31, "ggml_batch": 512, "ggml_mtp_fenster": 8192, "ggml_schicht_gruppe": 2,
                              "ggml_schicht_behalten": False, "ggml_op_offload": 0}, MD, FREI)
    assert werte == (8192, 16384, 2, 256, 0) and (t["ggml_cpu_moe"], t["ggml_ubatch"], t["ggml_op_offload"]) == (31, 512, 0)


@pytest.mark.parametrize("name,wert", [("ggml_mtp_fenster", 0), ("ggml_schicht_reserve", -1), ("ggml_schicht_behalten", "0"),
                                       ("ggml_schicht_gruppe", True), ("ggml_moe_cache", "frei"), ("ggml_ubatch", 4096)])
def test_falsche_werte(name, wert):
    with pytest.raises(Uds7ModellFehler):
        schichtprofil({**AN, name: wert}, MD, FREI)
