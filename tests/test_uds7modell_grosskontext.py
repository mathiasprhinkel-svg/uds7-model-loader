"""Stufe für Kontexte über 131072 auf mehreren Karten. Ohne Modell und Karte."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "referenz"))
from uds7modell.ggml import GROSSKONTEXT_HANDWERTE, grosskontext_kandidat  # noqa: E402

MD = {"general.architecture": "qwen4exp", "general.file_type": 15}
KS = [{"nr": 0, "gesamt": 16 << 30}, {"nr": 1, "gesamt": 16 << 30}]


def rechne(passt=(1024, 512), nrs=(0, 1)):
    def f(t):
        assert t["ggml_kv"] == "q4_0" and t["ggml_mtp"] == "aus" and t["ggml_batch"] == 2048
        return [{"art": "eine", "karten": [0]}] + ([{"art": "ganz", "karten": list(nrs)}] if t["ggml_ubatch"] in passt else [])
    return f


@pytest.mark.parametrize("ctx", [131073, 262144, 393216, 400128])
def test_waehlt_groessten_teilschritt(ctx):
    tempo = {"ggml_ctx": ctx}
    k = grosskontext_kandidat(rechne(), tempo, MD, KS)
    assert k["tempo"] == {"ggml_kv": "q4_0", "ggml_mtp": "aus", "ggml_batch": 2048, "ggml_ubatch": 1024} and tempo == {"ggml_ctx": ctx}
    assert "q4_0" in k["stufe"] and "MTP" in k["stufe"]


def test_kleinerer_teilschritt_und_kein_platz():
    assert grosskontext_kandidat(rechne((512,)), {"ggml_ctx": 393216}, MD, KS)["tempo"]["ggml_ubatch"] == 512
    assert grosskontext_kandidat(rechne(()), {"ggml_ctx": 393216}, MD, KS) is None


@pytest.mark.parametrize("ctx", [None, 4096, 131072, 400129])
def test_ausserhalb_des_bereichs(ctx):
    assert grosskontext_kandidat(rechne(), {"ggml_ctx": ctx}, MD, KS) is None


@pytest.mark.parametrize("name", GROSSKONTEXT_HANDWERTE)
def test_handwert_schaltet_ab(name):
    assert grosskontext_kandidat(rechne(), {"ggml_ctx": 393216, name: 1}, MD, KS) is None


def test_andere_modelle_und_karten():
    for md in ({**MD, "general.architecture": "qwen3moe"}, {**MD, "general.file_type": 12}, {}):
        assert grosskontext_kandidat(rechne(), {"ggml_ctx": 393216}, md, KS) is None
    assert grosskontext_kandidat(rechne(), {"ggml_ctx": 393216}, MD, [KS[0], {"nr": 1, "gesamt": 24 << 30}]) is None
