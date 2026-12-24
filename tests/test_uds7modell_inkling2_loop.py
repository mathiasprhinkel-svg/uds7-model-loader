"""Bauart `inkling2_loop` (Inkling-2-Mini mit Schleifenkern) und die Blocktypen IQ4_NL und NVFP4: Registrierung, nur Rechenweg ggml,
Prüfung der Quelle nach llama.cpp b13146 (Schichten, MoE ohne geteilten Experten, Schleifenkern mit Steuertensoren, kein MTP im
Haupt-GGUF), Zählung gesamt, aktiv je Durchlauf und aktiv effektiv aus den Tensorformen, Konvertieren, Rundreise und Rückweg an
kleinen synthetischen GGUF (es gibt noch keine Gewichte), Vision als eigenes mmproj."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import bauarten, konverter, lader, nativ, quanten, rueckweg
from uds7modell.bauarten import inkling2_loop as L
from uds7modell.bauarten import medien
from uds7modell.fehler import BauartFehler, Uds7ModellFehler

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")

#: Probe: 6 Schichten, Breite 64, Kern [2, 4) bei Blockgröße 2, 3 Durchläufe, rank 4; MoE 8 Experten top-2, Expertenbreite 64 (NVFP4: Zeilen Vielfache von 64)
D, N, E, K_TOP, I, V = 64, 6, 8, 2, 64, 50
START, ENDE, PAESSE, RANG, BLOCK = 2, 4, 3, 4, 2
G = "inkling2_loop."


def md(**aenderung: object) -> dict:
    m = {G + "block_count": N, G + "embedding_length": D, G + "expert_count": E, G + "expert_used_count": K_TOP,
         G + "expert_feed_forward_length": I, G + "attention.head_count": 4, G + "attention.head_count_kv": 2,
         G + "attn_res.block_size": BLOCK, G + "loop.start": START, G + "loop.end": ENDE, G + "loop.count": PAESSE,
         G + "loop.gate_rank": RANG, G + "loop.varying": False}
    for k, v in aenderung.items():
        if v is None:
            m.pop(G + k, None)
        else:
            m[G + k] = v
    return m


def _f32(rng: np.random.Generator, *form: int) -> tuple:
    return (rng.standard_normal(form).astype(np.float32), 0)


def _bloecke(rng: np.random.Generator, typ: str, *form: int) -> tuple:
    """Rohbytes eines Blocktyps (zufällig, nur bitgleich übernommen) mit der Form der Werte."""
    nr, w, bb = quanten.NACH_NAME[typ]
    werte = math.prod(form)
    return (rng.integers(0, 256, werte // w * bb, dtype=np.uint8), nr, form)


def ten(seed: int = 0, *, exp_typ: str | None = None) -> dict[str, tuple]:
    rng = np.random.default_rng(seed)

    def exp(*form: int) -> tuple:
        return _bloecke(rng, exp_typ, *form) if exp_typ else _f32(rng, *form)

    t = {"token_embd.weight": _f32(rng, V, D), "token_embd_norm.weight": _f32(rng, D), "output.weight": _f32(rng, V, D),
         "output_norm.weight": _f32(rng, D), "output_res_query.weight": _f32(rng, D)}
    for s in range(N):
        b = f"blk.{s}."
        t.update({b + "attn_norm.weight": _f32(rng, D), b + "attn_q.weight": _f32(rng, D, D), b + "attn_k.weight": _f32(rng, 32, D),
                  b + "attn_v.weight": _f32(rng, 32, D), b + "attn_output.weight": _f32(rng, D, D),
                  b + "ffn_norm.weight": _f32(rng, D), b + "ffn_gate_inp.weight": _f32(rng, E, D),
                  b + "exp_probs_b.bias": _f32(rng, E),
                  b + "ffn_gate_up_exps.weight": exp(E, 2 * I, D), b + "ffn_down_exps.weight": exp(E, D, I)})
        if exp_typ == "NVFP4":   # Skala je Experte wie conversion/inkling2.py `_write_scales_tensor`
            t[b + "ffn_gate_up_exps.scale"] = _f32(rng, E)
        if START <= s < ENDE:
            t[b + "loop_msg_query.weight"] = _f32(rng, 4, D)
            for c in L.STEUERUNG:
                t.update({b + f"loop_{c}_ctrl_down.weight": _f32(rng, RANG, 2 * D), b + f"loop_{c}_ctrl_gain.weight": _f32(rng, D, RANG),
                          b + f"loop_{c}_ctrl_forget.weight": _f32(rng, D, RANG)})
    return t


def _formen(t: dict[str, tuple]) -> dict[str, tuple[int, ...]]:
    return {n: tuple(e[2]) if len(e) > 2 else tuple(e[0].shape) for n, e in t.items()}


def test_registriert_nur_rechenweg_ggml() -> None:
    assert bauarten.holen("inkling2_loop") is L and bauarten.art(L) == "sprache"
    assert bauarten.rechenwege(L) == ("ggml",) and not hasattr(L, "Modell")
    with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
        bauarten.python_lader("inkling2_loop")
    # das Inkling2 ohne Schleife und der DSpark-Entwurf haben keine Bauart
    for fremd in ("inkling2", "dflash"):
        assert bauarten.holen(fremd) is None


def test_blocktypen_iq4_nl_und_nvfp4_nach_b13146() -> None:
    """ggml-Typ, Werte und Bytes je Block wie gguf-py/gguf/constants.py (GGML_QUANT_SIZES) und ggml-common.h der Fassung b13146."""
    assert quanten.NUR_BLOECKE[20] == ("IQ4_NL", 32, 18) and quanten.NUR_BLOECKE[40] == ("NVFP4", 64, 36)
    for typ in ("IQ4_NL", "NVFP4"):
        assert quanten.ist_quantisiert(typ) and typ not in quanten.ENTPACKBAR
        with pytest.raises(ValueError, match="keine Entpackung"):
            quanten.entpacken_np(typ, np.zeros(quanten.NACH_NAME[typ][2], dtype=np.uint8))
    assert quanten.bytes_fuer("NVFP4", 128) == 72 and quanten.bytes_fuer("IQ4_NL", 64) == 36
    with pytest.raises(ValueError, match="kein Vielfaches von 64"):
        quanten.bytes_fuer("NVFP4", 96)


def test_zaehlung_gesamt_aktiv_und_effektiv() -> None:
    formen = _formen(ten())
    z = L.zaehlung(md(), formen)
    p = {n: math.prod(f) for n, f in formen.items()}
    gesamt = sum(p.values())
    exp_schicht = E * 2 * I * D + E * D * I
    loop_schicht = 4 * D + 4 * (RANG * 2 * D + 2 * D * RANG)
    loop = (ENDE - START) * loop_schicht
    assert z["parameter"] == gesamt and z["parameter_experten"] == N * exp_schicht and z["parameter_schleife"] == loop
    aktiv_exp = exp_schicht * K_TOP // E
    schicht_ohne = sum(v for n, v in p.items() if n.startswith("blk.0.")) - exp_schicht   # Schicht 0 hat keine Schleifentensoren
    aussen = sum(v for n, v in p.items() if not n.startswith("blk."))
    assert z["parameter_aktiv"] == aussen + N * (schicht_ohne + aktiv_exp)
    assert z["parameter_aktiv_effektiv"] == z["parameter_aktiv"] + (PAESSE - 1) * ((ENDE - START) * (schicht_ohne + aktiv_exp) + loop)
    assert z["schleife"] == {"start": START, "ende": ENDE, "durchlaeufe": PAESSE, "gate_rank": RANG, "variabel": False,
                             "cache_plaetze": N + (PAESSE - 1) * (ENDE - START)}
    assert "2 von 8" in z["aktiv_regel"] and "2 weitere Durchläufe" in z["aktiv_effektiv_regel"]
    assert z["parameter_aktiv"] < z["parameter_aktiv_effektiv"] and z["parameter_aktiv"] < gesamt


def test_zaehlung_variable_schleife_ein_durchlauf() -> None:
    z = L.zaehlung(md(**{"loop.count": 1, "loop.varying": True}), _formen(ten()))
    assert z["parameter_aktiv_effektiv"] == z["parameter_aktiv"] and z["schleife"]["variabel"]


@pytest.mark.parametrize("aenderung, muster", [
    ({"block_count": N + 1}, "block_count 7, Tensoren belegen 6 Schichten"),
    ({"block_count": N - 1}, "über der Zahl"),
    ({"loop.start": None}, "inkling2_loop.loop.start fehlt"),
    ({"loop.gate_rank": None}, "inkling2_loop.loop.gate_rank fehlt"),
    ({"attn_res.block_size": None}, "attn_res.block_size fehlt"),
    ({"loop.count": 1}, "1 Durchläufen"),
    ({"loop.start": 0}, "ungültig"),
    ({"loop.start": 1}, "ungültig"),            # kein Vielfaches der Blockgröße
    ({"loop.end": N + 2}, "ungültig"),
    ({"loop.gate_rank": 0}, "ungültig"),
    ({"loop.count": 300}, "Cache-Plätze über der Grenze 512"),
    ({"expert_used_count": 0}, "expert_used_count"),
    ({"expert_count": 16}, "Experten statt expert_count"),
    ({"expert_shared_count": 1}, "keinen geteilten Experten"),
    ({"nextn_predict_layers": 3}, "DSpark"),
    ({"loop.gate_rank": RANG + 1}, "Form"),
])
def test_widerspruch_in_den_metadaten_abgelehnt(aenderung: dict, muster: str) -> None:
    with pytest.raises(BauartFehler, match=muster):
        L.zaehlung(md(**aenderung), _formen(ten()))
    with pytest.raises(BauartFehler, match=muster):
        L.experten_regel(md(**aenderung), _formen(ten()))


@pytest.mark.parametrize("aendern, muster", [
    (lambda f: f.update({"blk.1.ffn_gate_shexp.weight": (I, D)}), "keinen geteilten Experten"),
    (lambda f: f.update({"blk.0.ffn_gate_exps.weight": (E, I, D)}), "nur ffn_gate_up_exps"),
    (lambda f: f.pop("blk.3.ffn_gate_up_exps.weight"), "blk.3.ffn_gate_up_exps.weight fehlt"),
    (lambda f: f.pop("blk.5.ffn_gate_inp.weight"), "blk.5.ffn_gate_inp.weight fehlt"),
    (lambda f: f.pop("blk.2.loop_k_ctrl_gain.weight"), "Schleifentensor blk.2.loop_k_ctrl_gain.weight fehlt"),
    (lambda f: f.pop("blk.3.loop_msg_query.weight"), "loop_msg_query.weight fehlt"),
    (lambda f: f.update({"blk.4.loop_msg_query.weight": (4, D)}), "außerhalb des Kerns"),
    (lambda f: f.update({"blk.2.loop_ffn_ctrl_down.weight": (RANG, D)}), "Form"),
    (lambda f: f.update({"mtp.layers.0.attn_q.weight": (D, D)}), "MTP-Tensor"),
])
def test_falscher_kopf_abgelehnt(aendern, muster: str) -> None:
    formen = _formen(ten())
    aendern(formen)
    with pytest.raises(BauartFehler, match=muster):
        L.zaehlung(md(), formen)


def test_safetensors_abgelehnt() -> None:
    with pytest.raises(BauartFehler, match="nur GGUF"):
        L.experten_regel({}, {"model.embed_tokens.weight": (V, D), "model.layers.0.mlp.experts.w13_weight": (E, 2 * I, D)})
    assert L.experten_regel(md(), _formen(ten())) == {}


def test_vision_als_eigenes_mmproj() -> None:
    """mmproj von Inkling2 (llama.cpp mtmd, projector_type inkling2v): GGUF `clip` mit v.*-Namen ist die Medienbauart clip_vision."""
    namen = {"v.patch_embd.weight", "v.class_embd", "v.position_embd.weight", "v.pre_ln.weight", "v.pre_ln.bias",
             "v.blk.0.attn_q.weight", "mm.1.weight", "mm.2.weight"}
    b = medien.erkennen(namen, {"general.architecture": "clip", "clip.projector_type": "inkling2v"})
    assert b is not None and b.FAMILIE == "clip_vision"


@mit_bibliothek
@pytest.mark.parametrize("exp_typ", [None, "IQ4_NL", "NVFP4"])
def test_konvertieren_rundreise_rueckweg_und_python_weg_abgelehnt(tmp_path: Path, exp_typ: str | None) -> None:
    t, m = ten(exp_typ=exp_typ), md()
    q = K.gguf_schreiben(tmp_path / "inkling2-loop-probe.gguf", t, arch="inkling2_loop", lizenz="apache-2.0", metadaten=m)
    ziel = tmp_path / "uds7"
    beleg = konverter.konvertieren(q, ziel, faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["familie"] == "inkling2_loop"
    with A.Uds7Modell(ziel) as mo:
        mf = mo.manifest
        assert mf["bauart"]["rechenwege"] == ["ggml"] and mf["bauart"]["lader"] is False and mf["experten"]["regel"] is None
        assert mf["zaehlung"] == L.zaehlung(m, _formen(t)) and not mo.schichten_mit_experten()
    r = konverter.rundreise_pruefen(ziel, q)
    assert r["bitgleich"] and r["gegen_quelle"]
    zurueck = tmp_path / "zurueck.gguf"
    h = rueckweg.gguf_aus_uds7(ziel, zurueck)
    assert zurueck.read_bytes() == q.read_bytes() and h["sha256"] == hashlib.sha256(q.read_bytes()).hexdigest()
    with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
        lader.laden(ziel, tempo={"rechenweg": "eigen"})


@mit_bibliothek
@pytest.mark.parametrize("aendern, muster", [
    ({"loop.end": None}, "loop.end fehlt"),
    ({"block_count": N + 1}, "block_count"),
])
def test_falsche_quelle_schreibt_nichts(tmp_path: Path, aendern: dict, muster: str) -> None:
    q = K.gguf_schreiben(tmp_path / "falsch.gguf", ten(), arch="inkling2_loop", lizenz="apache-2.0", metadaten=md(**aendern))
    ziel = tmp_path / "uds7"
    with pytest.raises((BauartFehler, Uds7ModellFehler), match=muster):
        konverter.konvertieren(q, ziel, faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
    assert not ziel.exists() or not any(ziel.iterdir())


@mit_bibliothek
def test_falsche_blockgroesse_abgelehnt(tmp_path: Path) -> None:
    """NVFP4 mit einer Zeilenlänge, die kein Vielfaches von 64 ist (32): die Quelle wird vor dem Schreiben abgelehnt."""
    t = ten()
    rng = np.random.default_rng(9)
    t["blk.0.ffn_down_exps.weight"] = (rng.integers(0, 256, E * D * 32 // 64 * 36, dtype=np.uint8), 40, (E, D, 32))
    q = K.gguf_schreiben(tmp_path / "block.gguf", t, arch="inkling2_loop", lizenz="apache-2.0", metadaten=md())
    with pytest.raises(Uds7ModellFehler, match="kein Vielfaches der Blockgröße von NVFP4"):
        konverter.konvertieren(q, tmp_path / "uds7", faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
