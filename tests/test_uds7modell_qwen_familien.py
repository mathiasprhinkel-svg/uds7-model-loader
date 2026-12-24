"""Bauarten `qwen3moe` (Qwen3-MoE) und `qwen2` (Qwen2/2.5 dicht): Registrierung, nur Rechenweg ggml, Prüfung der Quelle
(Schichten, Experten, MoE-Kopf in dichter Bauart und umgekehrt), Zählung aus den Tensorformen, Konvertieren, Prüfen und Rückweg GGUF
an kleinen Proben. Die beiden Bauarten ergänzen neben Qwen3.5/3.8 die älteren Qwen-Familien aus Ollama für Lader und Konverter."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import bauarten, konverter, lader, nativ, rueckweg
from uds7modell.bauarten import nur_ggml, qwen2, qwen3moe
from uds7modell.fehler import BauartFehler, Uds7ModellFehler

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")

#: Probe: 2 Schichten, Breite 32, 4 Köpfe zu 8, 2 KV-Köpfe; MoE 4 Experten top-2 Breite 16; dicht Zwischenbreite 48; Vokabel 50
D, N, E, K_TOP, I, F_DICHT, V = 32, 2, 4, 2, 16, 48, 50


def md_moe(**aenderung: object) -> dict:
    g = "qwen3moe."
    md = {g + "block_count": N, g + "embedding_length": D, g + "expert_count": E, g + "expert_used_count": K_TOP,
          g + "expert_feed_forward_length": I, g + "attention.head_count": 4, g + "attention.head_count_kv": 2}
    md.update({g + k: v for k, v in aenderung.items()})
    return md


def md_dicht(**aenderung: object) -> dict:
    g = "qwen2."
    md = {g + "block_count": N, g + "embedding_length": D, g + "feed_forward_length": F_DICHT, g + "attention.head_count": 4,
          g + "attention.head_count_kv": 2}
    md.update({g + k: v for k, v in aenderung.items()})
    return md


def _f32(rng: np.random.Generator, *form: int) -> tuple:
    return (rng.standard_normal(form).astype(np.float32), 0)


def ten_moe(seed: int = 0, *, ohne_output: bool = False) -> dict[str, tuple]:
    rng = np.random.default_rng(seed)
    t = {"token_embd.weight": _f32(rng, V, D), "output_norm.weight": _f32(rng, D)}
    if not ohne_output:
        t["output.weight"] = _f32(rng, V, D)
    for s in range(N):
        b = f"blk.{s}."
        t.update({b + "attn_norm.weight": _f32(rng, D), b + "attn_q.weight": _f32(rng, D, D), b + "attn_k.weight": _f32(rng, 16, D),
                  b + "attn_v.weight": _f32(rng, 16, D), b + "attn_output.weight": _f32(rng, D, D), b + "attn_q_norm.weight": _f32(rng, 8),
                  b + "attn_k_norm.weight": _f32(rng, 8), b + "ffn_norm.weight": _f32(rng, D), b + "ffn_gate_inp.weight": _f32(rng, E, D),
                  b + "ffn_gate_exps.weight": _f32(rng, E, I, D), b + "ffn_up_exps.weight": _f32(rng, E, I, D),
                  b + "ffn_down_exps.weight": _f32(rng, E, D, I)})
    return t


def ten_dicht(seed: int = 0, *, ohne_output: bool = True) -> dict[str, tuple]:
    rng = np.random.default_rng(seed)
    t = {"token_embd.weight": _f32(rng, V, D), "output_norm.weight": _f32(rng, D)}
    if not ohne_output:
        t["output.weight"] = _f32(rng, V, D)
    for s in range(N):
        b = f"blk.{s}."
        t.update({b + "attn_norm.weight": _f32(rng, D), b + "attn_q.weight": _f32(rng, D, D), b + "attn_q.bias": _f32(rng, D),
                  b + "attn_k.weight": _f32(rng, 16, D), b + "attn_k.bias": _f32(rng, 16), b + "attn_v.weight": _f32(rng, 16, D),
                  b + "attn_v.bias": _f32(rng, 16), b + "attn_output.weight": _f32(rng, D, D), b + "ffn_norm.weight": _f32(rng, D),
                  b + "ffn_gate.weight": _f32(rng, F_DICHT, D), b + "ffn_up.weight": _f32(rng, F_DICHT, D),
                  b + "ffn_down.weight": _f32(rng, D, F_DICHT)})
    return t


def _formen(ten: dict[str, tuple]) -> dict[str, tuple[int, ...]]:
    return {n: tuple(t[0].shape) for n, t in ten.items()}


def test_registriert_nur_rechenweg_ggml() -> None:
    assert bauarten.holen("qwen3moe") is qwen3moe and bauarten.holen("qwen3_moe") is qwen3moe and bauarten.holen("qwen2") is qwen2
    for modul, fam in ((qwen3moe, "qwen3moe"), (qwen2, "qwen2")):
        assert bauarten.rechenwege(modul) == ("ggml",) and not hasattr(modul, "Modell") and bauarten.art(modul) == "sprache"
        with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
            bauarten.python_lader(fam)
    # weiter fremde Familien bleiben ohne Lader (qwen3 dicht hat keine Bauart; qwen3vl seit C2 in test_uds7modell_qwen3vl.py)
    for fremd in ("qwen3", "qwen2moe"):
        assert bauarten.holen(fremd) is None
        with pytest.raises(BauartFehler, match="ohne Lader"):
            bauarten.python_lader(fremd)


def test_zaehlung_moe_aus_den_formen() -> None:
    formen = _formen(ten_moe())
    z = qwen3moe.zaehlung(md_moe(), formen)
    gesamt = sum(math.prod(f) for f in formen.values())
    exp = N * 3 * E * I * D
    assert z["parameter"] == gesamt and z["parameter_experten"] == exp and z["parameter_gerechnet"] == gesamt
    assert z["parameter_nur_abgelegt"] == 0
    assert z["parameter_aktiv"] == gesamt - exp + N * 3 * K_TOP * I * D and "2 von 4" in z["aktiv_regel"]


def test_zaehlung_dicht_aus_den_formen() -> None:
    formen = _formen(ten_dicht())
    z = qwen2.zaehlung(md_dicht(), formen)
    gesamt = sum(math.prod(f) for f in formen.values())
    assert z["parameter"] == z["parameter_aktiv"] == z["parameter_gerechnet"] == gesamt and z["parameter_experten"] == 0
    assert z["aktiv_regel"] == "dicht: alle Tensoren"


@pytest.mark.parametrize("aenderung, muster", [
    ({"expert_used_count": 0}, "expert_used_count"),
    ({"expert_used_count": E + 1}, "expert_used_count"),
    ({"expert_count": 8}, "Experten statt expert_count"),
    ({"block_count": N + 1}, "block_count 3, Tensoren belegen 2 Schichten"),
])
def test_moe_widerspruch_abgelehnt(aenderung: dict, muster: str) -> None:
    with pytest.raises(BauartFehler, match=muster):
        qwen3moe.zaehlung(md_moe(**aenderung), _formen(ten_moe()))
    with pytest.raises(BauartFehler, match=muster):
        qwen3moe.experten_regel(md_moe(**aenderung), _formen(ten_moe()))


def test_fehlende_schluessel_und_safetensors_abgelehnt() -> None:
    md = {k: v for k, v in md_moe().items() if not k.endswith("expert_count")}
    with pytest.raises(BauartFehler, match="qwen3moe.expert_count fehlt"):
        qwen3moe.experten_regel(md, _formen(ten_moe()))
    md = {k: v for k, v in md_dicht().items() if not k.endswith("block_count")}
    with pytest.raises(BauartFehler, match="qwen2.block_count fehlt"):
        qwen2.experten_regel(md, _formen(ten_dicht()))
    st = {"model.embed_tokens.weight": (V, D), "model.layers.0.mlp.gate_proj.weight": (F_DICHT, D)}
    for modul in (qwen3moe, qwen2):
        with pytest.raises(BauartFehler, match="nur GGUF"):
            modul.experten_regel({}, st)
    assert qwen3moe.experten_regel(md_moe(), _formen(ten_moe())) == {}
    assert qwen2.experten_regel(md_dicht(), _formen(ten_dicht())) == {}


def test_falscher_kopf_je_bauart_abgelehnt() -> None:
    # MoE-Kopf in dichter Bauart: Experten oder Router in einer qwen2-Quelle
    moe_in_dicht = {**_formen(ten_dicht()), "blk.1.ffn_gate_exps.weight": (E, I, D)}
    with pytest.raises(BauartFehler, match="dichte Bauart, aber Experten-/Routertensoren.*blk.1.ffn_gate_exps"):
        qwen2.experten_regel(md_dicht(), moe_in_dicht)
    with pytest.raises(BauartFehler, match="dichte Bauart"):
        qwen2.zaehlung(md_dicht(), {**_formen(ten_dicht()), "blk.0.ffn_gate_inp.weight": (E, D)})
    # dichter Kopf in MoE-Bauart: die Experten fehlen
    dicht_in_moe = {n: f for n, f in _formen(ten_moe()).items() if "_exps." not in n and "gate_inp" not in n}
    dicht_in_moe.update({f"blk.{s}.ffn_gate.weight": (F_DICHT, D) for s in range(N)})
    with pytest.raises(BauartFehler, match="MoE-Bauart, aber blk.0.ffn_gate_exps.weight fehlt"):
        qwen3moe.experten_regel(md_moe(), dicht_in_moe)
    # nur ein Teil der Expertentensoren (Router fehlt in Schicht 1)
    ohne_router = {n: f for n, f in _formen(ten_moe()).items() if n != "blk.1.ffn_gate_inp.weight"}
    with pytest.raises(BauartFehler, match="blk.1.ffn_gate_inp.weight fehlt"):
        qwen3moe.zaehlung(md_moe(), ohne_router)


def test_nur_ggml_hilfen() -> None:
    assert nur_ggml.schicht("blk.12.attn_q.weight") == 12 and nur_ggml.schicht("token_embd.weight") is None
    assert nur_ggml.ist_experte("blk.0.ffn_down_exps.weight") and not nur_ggml.ist_experte("blk.0.ffn_down.weight")
    assert not nur_ggml.ist_experte("ffn_down_exps.weight")


@mit_bibliothek
@pytest.mark.parametrize("art", ["moe", "dicht"])
def test_konvertieren_pruefen_rueckweg_und_python_weg_abgelehnt(tmp_path: Path, art: str) -> None:
    modul, arch, ten, md = ((qwen3moe, "qwen3moe", ten_moe(), md_moe()) if art == "moe" else
                            (qwen2, "qwen2", ten_dicht(), md_dicht()))
    q = K.gguf_schreiben(tmp_path / f"{arch}-probe.gguf", ten, arch=arch, lizenz="apache-2.0", metadaten=md)
    ziel = tmp_path / "uds7"
    beleg = konverter.konvertieren(q, ziel, faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["familie"] == arch
    assert beleg["rundreise"]["experten_tensoren"] == 0
    with A.Uds7Modell(ziel) as m:
        mf = m.manifest
        assert mf["bauart"]["rechenwege"] == ["ggml"] and mf["bauart"]["lader"] is False and mf["experten"]["regel"] is None
        assert mf["zaehlung"] == modul.zaehlung(md, _formen(ten)) and not m.schichten_mit_experten()
    r = konverter.rundreise_pruefen(ziel, q)
    assert r["bitgleich"] and r["gegen_quelle"]
    zurueck = tmp_path / "zurueck.gguf"
    h = rueckweg.gguf_aus_uds7(ziel, zurueck)
    assert zurueck.read_bytes() == q.read_bytes() and h["sha256"] == hashlib.sha256(q.read_bytes()).hexdigest()
    with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
        lader.laden(ziel, tempo={"rechenweg": "eigen"})


@mit_bibliothek
def test_falsche_bauart_im_kopf_schreibt_nichts(tmp_path: Path) -> None:
    """Eine qwen2-GGUF mit Expertentensoren (MoE-Kopf unter dichter Architektur) wird vor dem Schreiben abgelehnt."""
    ten = {**ten_dicht(), "blk.0.ffn_gate_exps.weight": _f32(np.random.default_rng(1), E, I, D)}
    q = K.gguf_schreiben(tmp_path / "falsch.gguf", ten, arch="qwen2", lizenz="apache-2.0", metadaten=md_dicht())
    ziel = tmp_path / "uds7"
    with pytest.raises((BauartFehler, Uds7ModellFehler), match="dichte Bauart"):
        konverter.konvertieren(q, ziel, faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
    assert not ziel.exists() or not any(ziel.iterdir())
