"""Bauart `qwen4exp` (Qwen4-35B-A3B aus Ollama, Repository 0.2.2): Registrierung, nur Rechenweg ggml, Zählung aus den Tensorformen
(Experten als ganze Tensoren, PLE-Tabelle, nextn-Schicht), Konvertieren, Prüfen und Rückweg GGUF an einer kleinen Probe.

: 'qwen4 bauart muss mit ins repo'."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import bauarten, konverter, lader, nativ, rueckweg
from uds7modell.bauarten import qwen4exp
from uds7modell.fehler import BauartFehler

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")

#: Probe: 3 Schichten (Schicht 2 = nextn), 8 Experten, top-2, Breite 32, Expertenbreite 16, PLE 3-Gramm mit 2 Köpfen je n-Gramm
D, E, K_TOP, I, N, PLE_ZEILEN, PLE_BREITE = 32, 8, 2, 16, 3, 40, 8
_G = "qwen4exp."


def metadaten(*, nextn: int = 1) -> dict:
    return {_G + "block_count": N, _G + "embedding_length": D, _G + "expert_count": E, _G + "expert_used_count": K_TOP,
            _G + "expert_feed_forward_length": I, _G + "nextn_predict_layers": nextn, _G + "ple.layers": [1],
            _G + "ple.ngram_size": 3, _G + "ple.heads_per_ngram": 2, _G + "embedding_length_per_layer_input": PLE_BREITE}


def tensoren(seed: int = 0) -> dict[str, tuple]:
    rng = np.random.default_rng(seed)

    def f32(*form: int) -> tuple:
        return (rng.standard_normal(form).astype(np.float32), 0)

    ten = {"token_embd.weight": f32(50, D), "output.weight": f32(50, D), "output_norm.weight": f32(D),
           "per_layer_token_embd.weight": f32(PLE_ZEILEN, PLE_BREITE)}
    for s in range(N):
        ten[f"blk.{s}.attn_norm.weight"] = f32(D)
        ten[f"blk.{s}.ffn_gate_inp.weight"] = f32(E, D)
        ten[f"blk.{s}.ffn_gate_exps.weight"] = f32(E, I, D)
        ten[f"blk.{s}.ffn_up_exps.weight"] = f32(E, I, D)
        ten[f"blk.{s}.ffn_down_exps.weight"] = f32(E, D, I)
        ten[f"blk.{s}.ffn_up_shexp.weight"] = f32(I, D)
    ten["blk.1.ple_key.weight"] = f32(D, D)
    ten[f"blk.{N - 1}.nextn.eh_proj.weight"] = f32(D, 2 * D)
    return ten


def _formen(ten: dict[str, tuple]) -> dict[str, tuple[int, ...]]:
    return {n: tuple(t[0].shape) for n, t in ten.items()}


def _p(form: tuple[int, ...]) -> int:
    return math.prod(form)


def test_registriert_nur_rechenweg_ggml() -> None:
    assert bauarten.holen("qwen4exp") is qwen4exp and bauarten.holen("qwen4_moe") is qwen4exp
    assert bauarten.rechenwege(qwen4exp) == ("ggml",) and not hasattr(qwen4exp, "Modell")
    assert bauarten.rechenwege(bauarten.holen("qwen35")) == ("python", "ggml") and bauarten.rechenwege(None) == ()
    with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
        bauarten.python_lader("qwen4exp")
    with pytest.raises(BauartFehler, match="ohne Lader"):
        bauarten.python_lader("qwen3moe")
    assert bauarten.python_lader("qwen35moe") is bauarten.holen("qwen35moe")


def test_zaehlung_aus_den_formen() -> None:
    formen = _formen(tensoren())
    z = qwen4exp.zaehlung(metadaten(), formen)
    gesamt = sum(_p(f) for f in formen.values())
    exp = sum(_p(f) for n, f in formen.items() if "_exps." in n)
    mtp = sum(_p(f) for n, f in formen.items() if n.startswith(f"blk.{N - 1}."))
    exp_mtp = 3 * E * I * D
    ple = PLE_ZEILEN * PLE_BREITE
    assert z["parameter"] == gesamt and z["parameter_experten"] == exp and z["parameter_ple"] == ple
    assert z["parameter_nur_abgelegt"] == mtp and z["parameter_gerechnet"] == gesamt - mtp
    # aktiv: Gerechnetes ohne Experten und PLE-Tabelle + top-2 von 8 Experten je gerechneter Schicht + (3-1)*2 PLE-Zeilen zu je 8
    erwartet = (gesamt - mtp) - (exp - exp_mtp) - ple + (exp - exp_mtp) * K_TOP // E + 4 * PLE_BREITE
    assert z["parameter_aktiv"] == erwartet and "nextn" in z["aktiv_regel"] and "2 von 8" in z["aktiv_regel"]
    # gesamt ohne nextn-Schicht: nur abgelegt 0, aktiv ändert sich nicht (die Schicht zählte nie)
    ohne = {n: f for n, f in formen.items() if not n.startswith(f"blk.{N - 1}.")}
    z2 = qwen4exp.zaehlung(metadaten(nextn=0), ohne)
    assert z2["parameter_nur_abgelegt"] == 0 and z2["parameter_aktiv"] == erwartet


def test_zaehlung_ohne_ple_tabelle_ohne_ple_schluessel() -> None:
    formen = {n: f for n, f in _formen(tensoren()).items() if not n.startswith("per_layer")}
    md = {k: v for k, v in metadaten().items() if ".ple." not in k and "per_layer" not in k}
    z = qwen4exp.zaehlung(md, formen)
    assert z["parameter_ple"] == 0 and "+ 0 PLE-Werte" in z["aktiv_regel"]


@pytest.mark.parametrize("aenderung, muster", [
    ({_G + "expert_used_count": 0}, "expert_used_count"),
    ({_G + "expert_used_count": 9}, "expert_used_count"),
    ({_G + "expert_count": 16}, "Experten statt expert_count"),
    ({_G + "embedding_length_per_layer_input": 4}, "Breite"),
])
def test_zaehlung_widerspruch_abgelehnt(aenderung: dict, muster: str) -> None:
    with pytest.raises(BauartFehler, match=muster):
        qwen4exp.zaehlung({**metadaten(), **aenderung}, _formen(tensoren()))


def test_fehlende_schluessel_und_safetensors_abgelehnt() -> None:
    md = {k: v for k, v in metadaten().items() if not k.endswith("expert_count")}
    with pytest.raises(BauartFehler, match="expert_count fehlt"):
        qwen4exp.zaehlung(md, _formen(tensoren()))
    md = {k: v for k, v in metadaten().items() if not k.endswith("heads_per_ngram")}
    with pytest.raises(BauartFehler, match="heads_per_ngram fehlt"):
        qwen4exp.zaehlung(md, _formen(tensoren()))
    with pytest.raises(BauartFehler, match="nur GGUF"):
        qwen4exp.experten_regel({}, {"model.language_model.embed_tokens.weight": None})
    assert qwen4exp.experten_regel({}, _formen(tensoren())) == {}


@mit_bibliothek
def test_konvertieren_pruefen_rueckweg_und_python_weg_abgelehnt(tmp_path: Path) -> None:
    q = K.gguf_schreiben(tmp_path / "qwen4-probe.gguf", tensoren(), arch="qwen4exp", lizenz="apache-2.0", metadaten=metadaten())
    ziel = tmp_path / "uds7"
    beleg = konverter.konvertieren(q, ziel, faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["familie"] == "qwen4exp"
    assert beleg["rundreise"]["experten_tensoren"] == 0
    with A.Uds7Modell(ziel) as m:
        mf = m.manifest
        assert mf["bauart"]["rechenwege"] == ["ggml"] and mf["bauart"]["lader"] is False and mf["experten"]["regel"] is None
        assert mf["zaehlung"] == qwen4exp.zaehlung(metadaten(), _formen(tensoren()))
        assert not m.schichten_mit_experten()
    r = konverter.rundreise_pruefen(ziel, q)
    assert r["bitgleich"] and r["gegen_quelle"]
    zurueck = tmp_path / "zurueck.gguf"
    h = rueckweg.gguf_aus_uds7(ziel, zurueck)
    assert zurueck.read_bytes() == q.read_bytes() and h["sha256"] == hashlib.sha256(q.read_bytes()).hexdigest()
    with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
        lader.laden(ziel)
    with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
        lader.QuellGewichte(q)
