"""BF16 im Rechenweg ggml: Abbildung safetensors -> GGUF,
Kopf aus einer Vorlage, Umformungen (numpy-Referenz gegen eine unabhängige Fassung nach convert_hf_to_gguf und gegen den Host).

Die Prüfungen am echten Modell laufen nur, wenn die Ordner da sind (`UDS7_BF16_MODELL`, `UDS7_BF16_VORLAGE` = ggml-kopf.uds7 einer
GGUF desselben Grundmodells, `UDS7_Q3_MODELL`); der Host nur mit `UDS7_GGML_HOST` und `UDS7_GGML_LLAMA` (Kindprozess ohne Karte)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from uds7modell import ggml_hf
from uds7modell.fehler import Uds7ModellFehler

NK, NVK, DK, DV = 4, 2, 8, 6   # klein, aber nk != nvk und dv != dk (Umordnung sichtbar)


def _bf16(form: list[int], seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    f = r.standard_normal(int(np.prod(form))).astype(np.float32)
    return (f.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)


def _reorder_v_heads(t: np.ndarray, dim: int, nk: int, nvk: int, hd: int) -> np.ndarray:
    """Unabhängige Fassung von _LinearAttentionVReorderBase._reorder_v_heads (llama.cpp b13146 conversion/qwen.py): reshape,
    Achsen dim und dim+1 tauschen, zurück."""
    form = list(t.shape)
    neu = form[:dim] + [nk, nvk, hd] + form[dim + 1:]
    return np.swapaxes(t.reshape(neu), dim, dim + 1).reshape(form)


def _f32(b: np.ndarray) -> np.ndarray:
    return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def _faelle() -> list[tuple[str, list[int], object]]:
    """(Umformung wie im Plan, Form der Quelle nach squeeze, Erwartung aus der unabhängigen Fassung)."""
    qk = 2 * NK * DK
    v = f"{NK}:{NVK}"

    def qkv(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x[:qk], _reorder_v_heads(x[qk:], 0, NK, NVK, DV)], axis=0)

    return [
        (f"zeilen:{qk}:{v}:{DV}", [qk + NK * NVK * DV, 10], lambda b: qkv(b.view(np.uint16).reshape(-1, 10))),
        (f"zeilen:0:{v}:{DV}", [NK * NVK * DV, 10], lambda b: _reorder_v_heads(b.view(np.uint16).reshape(-1, 10), 0, NK, NVK, DV)),
        (f"zeilen:0:{v}:1", [NK * NVK, 10], lambda b: _reorder_v_heads(b.view(np.uint16).reshape(-1, 10), 0, NK, NVK, 1)),
        (f"spalten:{v}:{DV}", [7, NK * NVK * DV], lambda b: _reorder_v_heads(b.view(np.uint16).reshape(7, -1), 1, NK, NVK, DV)),
        (f"f32,zeilen:{qk}:{v}:{DV}", [qk + NK * NVK * DV, 4], lambda b: qkv(_f32(b).reshape(-1, 4))),
        (f"f32,zeilen:0:{v}:1", [NK * NVK], lambda b: _reorder_v_heads(_f32(b)[:, None], 0, NK, NVK, 1)[:, 0]),
        (f"f32,negexp,zeilen:0:{v}:1", [NK * NVK], lambda b: _reorder_v_heads(-np.exp(_f32(b))[:, None], 0, NK, NVK, 1)[:, 0]),
        ("f32,plus1", [32], lambda b: _f32(b) + np.float32(1)),
        ("f32,plus1,plus1", [17], lambda b: (_f32(b) + np.float32(1)) + np.float32(1)),
        (f"f32,plus1,zeilen:0:{v}:1", [NK * NVK, 5],
         lambda b: _reorder_v_heads(_f32(b).reshape(-1, 5) + np.float32(1), 0, NK, NVK, 1)),
        ("f32", [3, 16], lambda b: _f32(b).reshape(3, 16)),
    ]


def test_umformen_gleich_der_unabhaengigen_fassung() -> None:
    for i, (op, form, erwartung) in enumerate(_faelle()):
        q = _bf16(form, i)
        aus = ggml_hf.umformen(op, q, form)
        soll = np.ascontiguousarray(erwartung(q))
        assert aus.tobytes() == soll.reshape(-1).view(np.uint8).tobytes(), op


def test_umformen_ordnet_wirklich_um() -> None:
    q = _bf16([NK * NVK * DV, 3], 7)
    assert ggml_hf.umformen(f"zeilen:0:{NK}:{NVK}:{DV}", q, [NK * NVK * DV, 3]).tobytes() != q.tobytes()


@pytest.mark.parametrize("op", ["plus1", "f32,zeilen:0:4:2", "zeilen:0:4:2:99", "spalten:4:2", "bf16", "negexp,f32"])
def test_umformen_lehnt_ab(op: str) -> None:
    with pytest.raises(Uds7ModellFehler):
        ggml_hf.umformen(op, _bf16([8, 6], 1), [8, 6])


def test_umformen_falsche_groesse() -> None:
    with pytest.raises(Uds7ModellFehler):
        ggml_hf.umformen("f32", _bf16([8], 1), [9])


@pytest.mark.skipif(not (os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA")),
                    reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")
def test_host_umformen_gleich_numpy(tmp_path: Path) -> None:
    """Der Host formt bitgleich zur numpy-Referenz um (negexp: expf gegen numpy höchstens 1 ulp) und lehnt Ungültiges ab."""
    faelle = [(op, form, i) for i, (op, form, _) in enumerate(_faelle())]
    (tmp_path / "faelle.json").write_text(json.dumps(faelle), encoding="utf-8")
    prog = (
        "import json, sys, numpy as np; from uds7modell import ggml, ggml_hf; from uds7modell.fehler import Uds7ModellFehler; "
        "sys.path.insert(0, sys.argv[2]); import test_uds7modell_ggml_hf as T; lib = ggml.host(); aus = []\n"
        "for op, form, i in json.load(open(sys.argv[1], encoding='utf-8')):\n"
        "    q = T._bf16(form, i); a = ggml_hf.umformen(op, q, form); b = ggml_hf.umformen_nativ(lib, op, q, form)\n"
        "    if 'negexp' in op:\n"
        "        d = int(np.max(np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64))))\n"
        "    else:\n"
        "        d = 0 if a.tobytes() == b.tobytes() else -1\n"
        "    aus.append([op, d])\n"
        "abgelehnt = []\n"
        "for op in ['plus1', 'zeilen:0:4:2:99', 'spalten:4:2', 'bf16', 'zeilen:x:1:1:1']:\n"
        "    try:\n"
        "        ggml_hf.umformen_nativ(lib, op, T._bf16([8, 6], 1), [8, 6]); abgelehnt.append([op, False])\n"
        "    except Uds7ModellFehler:\n"
        "        abgelehnt.append([op, True])\n"
        "print(json.dumps([aus, abgelehnt]))\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, str(tmp_path / "faelle.json"), str(Path(__file__).parent)],
                       capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stderr[-2000:]
    aus, abgelehnt = json.loads(r.stdout.strip().splitlines()[-1])
    for op, d in aus:
        assert 0 <= d <= (1 if "negexp" in op else 0), (op, d)
    assert all(a for _, a in abgelehnt), abgelehnt


BF16 = os.environ.get("UDS7_BF16_MODELL")
VORLAGE = os.environ.get("UDS7_BF16_VORLAGE")
Q3 = os.environ.get("UDS7_Q3_MODELL")
echt = pytest.mark.skipif(not (BF16 and VORLAGE and Q3 and Path(BF16).is_dir() and Path(VORLAGE).is_file() and Path(Q3).is_dir()),
                          reason="echtes BF16-Modell, Vorlage oder Q3-Modell nicht gesetzt (UDS7_BF16_MODELL, UDS7_BF16_VORLAGE, UDS7_Q3_MODELL)")


def _vorlage() -> bytes:
    from uds7modell import ablage, ggml

    with ablage.Uds7Modell(Q3) as m:
        return ggml.kopf_laden(m, VORLAGE)[0]


@echt
def test_echter_kopf_und_plan() -> None:
    from uds7modell import ablage, ggml

    with ablage.Uds7Modell(BF16, pruefe_dateien=False) as m:
        kopf, z = ggml_hf.kopf_bauen(m, _vorlage())
        e = ggml_hf.eintraege(m)
        assert z["tensoren"] == len(e) == len(ggml.kopf_tabelle(kopf))
        assert z["arten"]["E"] == 3 * len(m.schichten_mit_experten())
        assert e["blk.0.ssm_a"]["op"].startswith("f32,negexp,zeilen:0:")
        assert e["blk.0.attn_norm.weight"]["op"] == "f32,plus1" and e["blk.0.ssm_norm.weight"]["op"] == "f32"
        assert e["blk.0.ffn_gate_inp.weight"]["dtype"] == "F32" and e["output.weight"]["art"] == "T"
        p = ggml.plan(m)
        assert sum(1 for x in p.splitlines() if x.startswith("U\t")) == z["arten"]["U"]


@echt
def test_echte_vorlage_abweichungen_abgelehnt() -> None:
    from uds7modell import ablage
    from uds7modell.ggml import _kopf_teile

    v = _vorlage()
    # erstes Token des Vokabulars verfälschen (gleiche Länge): Vokabular weicht ab
    i = v.find(b"tokenizer.ggml.tokens")
    assert i > 0
    kaputt = bytearray(v)
    j = i + len(b"tokenizer.ggml.tokens") + 4 + 4 + 8 + 8   # Typ (Feld), Elementtyp, Anzahl, Länge des ersten Tokens
    kaputt[j] = (kaputt[j] + 1) % 128 or 1
    _kopf_teile(bytes(kaputt))
    with ablage.Uds7Modell(BF16, pruefe_dateien=False) as m:
        with pytest.raises(Uds7ModellFehler, match="Vokabular"):
            ggml_hf.kopf_bauen(m, bytes(kaputt))
        k2 = v.replace(b"qwen35moe.block_count", b"qwen35moe.block_cOunt", 1)
        with pytest.raises(Uds7ModellFehler):
            ggml_hf.kopf_bauen(m, k2)


@echt
def test_q3_modell_ist_kein_hf() -> None:
    from uds7modell import ablage

    with ablage.Uds7Modell(Q3, pruefe_dateien=False) as m:
        assert not ggml_hf.ist_hf(m)
        with pytest.raises(Uds7ModellFehler):
            ggml_hf.eintraege(m)


class _GeteiltStub:
    """Kleinstmodell für `ggml_hf.eintraege` ohne Ordner: Manifest mit einem geteilten BF16-Tensor (Repository 0.2, `teile`)."""

    name = "stub"

    def __init__(self, tensoren: list[dict]) -> None:
        self.manifest = {"quelle": {"art": "safetensors"}, "bauart": {"familie": "qwen3_5_moe"}, "tensoren": tensoren}

    def konfiguration(self) -> dict:
        return {"linear_num_key_heads": NK, "linear_num_value_heads": NK * NVK, "linear_key_head_dim": DK, "linear_value_head_dim": DV}

    def schichten_mit_experten(self) -> list[int]:
        return []


def test_geteilte_bf16_tensoren_werden_zeile_s() -> None:
    """Merge kai/bf16-ggml + Teilarchive: ein geteilter BF16-Tensor ohne Umformung wird Zeile S mit seinen Teilen (Host Fassung 16);
    geteilt und umgeformt zugleich wird seit Host Fassung 18 Zeile V (Teile nacheinander, dann nativ umgeformt; vorher abgelehnt)."""
    teile = [{"archiv": "tensoren-001.uds7", "mitglied": "t/lm_head.weight.teil-000", "versatz": 0, "bytes": 1 << 20, "sha256": "a"},
             {"archiv": "tensoren-002.uds7", "mitglied": "t/lm_head.weight.teil-001", "versatz": 1 << 20, "bytes": 1 << 19, "sha256": "b"}]
    kopf = {"name": "lm_head.weight", "dtype": "BF16", "form": [768, 1024], "bytes": 768 * 1024 * 2, "teile": teile}
    norm = {"name": "model.language_model.norm.weight", "dtype": "BF16", "form": [1024], "bytes": 2048, "archiv": "tensoren-000.uds7",
            "mitglied": "t/model.language_model.norm.weight"}
    e = ggml_hf.eintraege(_GeteiltStub([kopf, norm]))
    s = e["output.weight"]
    assert s["art"] == "S" and s["bytes"] == kopf["bytes"] and s["teile"] == [
        {"archiv": t["archiv"], "mitglied": t["mitglied"], "bytes": t["bytes"]} for t in teile]
    assert e["output_norm.weight"]["art"] == "U" and e["output_norm.weight"]["op"] == "f32,plus1"
    v = ggml_hf.eintraege(_GeteiltStub([kopf, {**norm, "teile": teile}]))["output_norm.weight"]
    assert v["art"] == "V" and v["op"] == "f32,plus1" and v["bytes"] == 1024 * 4 and v["bytes_quelle"] == 2048
    assert v["teile"] == [{"archiv": t["archiv"], "mitglied": t["mitglied"], "bytes": t["bytes"]} for t in teile]


class _MtpStub(_GeteiltStub):
    """Wie `_GeteiltStub`, mit num_hidden_layers und ohne abgelegten Kopf (Ordner ohne ggml-kopf.uds7)."""

    def __init__(self, tensoren: list[dict], ordner: Path) -> None:
        super().__init__(tensoren)
        self.ordner = ordner

    def konfiguration(self) -> dict:
        return {**super().konfiguration(), "num_hidden_layers": 40}


def _t(name: str, form: list[int]) -> dict:
    return {"name": name, "dtype": "BF16", "form": form, "bytes": int(np.prod(form)) * 2, "archiv": "tensoren-005.uds7",
            "mitglied": "t/" + name}


def test_mtp_schicht_als_nextn(tmp_path: Path) -> None:
    """MTP-Schicht: die MTP-Tensoren der Quelle werden NextN-Schicht num_hidden_layers + i wie _QwenMtpMixin in
    llama.cpp b13146 (fc -> eh_proj, Normen +1, Experten zusammengelegt als ffn_gate_up_exps); ohne MTP (mtp=False) außen vor.
    Am echten Modell bytegleich gegen convert_hf_to_gguf --mtp belegt (19 von 19 Tensoren)."""
    tensoren = [_t("mtp.fc.weight", [16, 32]), _t("mtp.pre_fc_norm_embedding.weight", [16]), _t("mtp.pre_fc_norm_hidden.weight", [16]),
                _t("mtp.norm.weight", [16]), _t("mtp.layers.0.input_layernorm.weight", [16]),
                _t("mtp.layers.0.self_attn.q_proj.weight", [32, 16]), _t("mtp.layers.0.mlp.gate.weight", [4, 16]),
                _t("mtp.layers.0.mlp.experts.gate_up_proj", [4, 8, 16]), _t("mtp.layers.0.mlp.experts.down_proj", [4, 16, 4]),
                _t("mtp.layers.0.mlp.shared_expert_gate.weight", [1, 16])]
    m = _MtpStub(tensoren, tmp_path)
    assert ggml_hf.mtp_schichten(m) == 1 and ggml_hf.mtp_vorgabe(m)
    e = ggml_hf.eintraege(m)
    assert e["blk.40.nextn.eh_proj.weight"] == {**e["blk.40.nextn.eh_proj.weight"], "art": "T", "dtype": "BF16", "form": [16, 32]}
    for n in ("enorm", "hnorm", "shared_head_norm"):
        assert e[f"blk.40.nextn.{n}.weight"]["op"] == "f32,plus1" and e[f"blk.40.nextn.{n}.weight"]["dtype"] == "F32"
    assert e["blk.40.attn_norm.weight"]["op"] == "f32,plus1" and e["blk.40.attn_q.weight"]["art"] == "T"
    assert e["blk.40.ffn_gate_inp.weight"]["dtype"] == "F32" and e["blk.40.ffn_gate_inp_shexp.weight"]["form"] == [16]
    gu = e["blk.40.ffn_gate_up_exps.weight"]
    assert gu["art"] == "T" and gu["form"] == [4, 8, 16] and e["blk.40.ffn_down_exps.weight"]["form"] == [4, 16, 4]
    ohne = ggml_hf.eintraege(m, mtp=False)
    assert not any(n.startswith("blk.40.") for n in ohne) and len(ohne) == 0
    with pytest.raises(Uds7ModellFehler, match="MTP-Schicht"):
        ggml_hf.eintraege(_MtpStub([_t("mtp.layers.0.unbekannt.weight", [4])], tmp_path), mtp=True)


def test_mtp_abgelegter_kopf_ohne_nextn(tmp_path: Path) -> None:
    """Ein abgelegter Kopf ohne nextn_predict_layers (etwa aus einer Vorlage ohne MTP) bestimmt: Abbildung ohne MTP-Schicht; mit dem
    Schlüssel mit ihr."""
    from uds7modell import nativ
    from uds7modell.ggml import KOPF_ARCHIV, KOPF_BEGLEIT

    tensoren = [_t("mtp.layers.0.input_layernorm.weight", [16])]
    for kv, soll in (([ggml_hf._kv("qwen35moe.block_count", 4, 40)], False),
                     ([ggml_hf._kv("qwen35moe.block_count", 4, 41), ggml_hf._kv("qwen35moe.nextn_predict_layers", 4, 1)], True)):
        kopf = ggml_hf._tabelle_schreiben(3, kv, [], {}, 32)
        nativ.packen({KOPF_BEGLEIT: np.frombuffer(kopf, dtype=np.uint8)}, tmp_path / KOPF_ARCHIV)
        m = _MtpStub(tensoren, tmp_path)
        assert ggml_hf.mtp_schichten(m) == 1 and ggml_hf.mtp_vorgabe(m) is soll
        assert ("blk.40.attn_norm.weight" in ggml_hf.eintraege(m)) is soll
        (tmp_path / KOPF_ARCHIV).unlink()
