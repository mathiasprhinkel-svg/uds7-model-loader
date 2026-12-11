r"""ggml_mtp=eigen (11.12.2026, qwen4 aus Ollama): die nextn-/MTP-Schicht liegt im Modell selbst; Schicht = block_count -
nextn_predict_layers der GGUF-Metadaten. Belegt auf der Karte: <lokaler Messordner>
(bitgleich zum Bezug R_W). Positiv: qwen4exp 41 Blöcke, 1 nextn -> Schicht 40. Negativ: ohne nextn oder ohne block_count Fehler.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "referenz"))

from uds7modell import ggml
from uds7modell.fehler import Uds7ModellFehler


def test_qwen4exp_schicht_40():
    md = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}
    assert ggml.mtp_schicht_eigen(md, "qwen4") == 40


@pytest.mark.parametrize("md", [
    {"general.architecture": "qwen35moe", "qwen35moe.block_count": 40},
    {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 0},
    {"general.architecture": "qwen4exp", "qwen4exp.nextn_predict_layers": 1},
    {},
])
def test_ohne_nextn_fehler(md):
    with pytest.raises(Uds7ModellFehler, match="ggml_mtp=eigen"):
        ggml.mtp_schicht_eigen(md, "m")
