"""mmproj aus dem Bildteil eines Ollama-Abbilds qwen3vl (`uds7modell.mmproj`) und der u32-Schlüssel `n_deepstack_layers` im
GGUF-Auszug: Namen wie llama.cpp b13146 mtmd, Conv3D-Teilung (gegen die Indexformel aus Ollama compatmigrate/qwen3vl.go gerechnet),
verbundene qkv (F32 exakt aus F16/Q8_0/Q5_0, Biase bitgleich), Schlüssel aus dem Abbild, Ablehnungen ohne Rest."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import auszug, cli, ggml, mmproj
from uds7modell.fehler import Uds7ModellFehler
from uds7modell.quellen import GgufQuelle

DV, C, P, T, NB, FF, DT, NPOS = 32, 3, 2, 2, 3, 64, 16, 16
DS = [0, 2]
V = "qwen3vl.vision."
QUELLE = "Probe (Test)"


def md(**aenderung: object) -> dict:
    m = {"qwen3vl.block_count": 1, "qwen3vl.embedding_length": DT, "qwen3vl.rope.dimension_sections": [2, 1, 1],
         V + "block_count": NB, V + "embedding_length": DV, V + "attention.head_count": 4,
         V + "attention.layer_norm_epsilon": 1e-6, V + "num_channels": C, V + "patch_size": P, V + "temporal_patch_size": T,
         V + "spatial_merge_size": 2, V + "deepstack_visual_indexes": list(DS), V + "image_mean": [0.5, 0.25, 0.125],
         V + "image_std": [0.5, 0.5, 0.75]}
    m.update(aenderung)
    return {k: v for k, v in m.items() if v is not None}


def q5_0(q: np.ndarray, d: np.ndarray) -> bytes:
    """Q5_0-Blöcke aus Ganzzahlen q (0..31, je 32) und Skalen d (fp16): niedrige 4 Bit in qs (j und j+16 in einem Byte), das 5. Bit
    von q[j] in Bit j von qh, das von q[j+16] in Bit j+16 (Definition wie ggml block_q5_0)."""
    aus = b""
    for qb, db in zip(q.reshape(-1, 32), d, strict=True):
        qs = bytes(int(qb[j] & 15) | (int(qb[j + 16] & 15) << 4) for j in range(16))
        qh = sum(((int(qb[j]) >> 4) & 1) << j for j in range(16)) | sum(((int(qb[j + 16]) >> 4) & 1) << (j + 16) for j in range(16))
        aus += np.float16(db).tobytes() + struct.pack("<I", qh) + qs
    return aus


def bild(rng: np.random.Generator) -> tuple[dict[str, tuple], dict[str, np.ndarray]]:
    """Bildteil wie im Ollama-Abbild; dazu die Werte von v je Schicht als float32 (für den Vergleich)."""
    f16 = lambda *f: (rng.standard_normal(f).astype(np.float16), 1)
    f32 = lambda *f: (rng.standard_normal(f).astype(np.float32), 0)
    t = {"v.patch_embed.weight": f16(DV * C, T, P, P), "v.patch_embed.bias": f32(DV), "v.pos_embed.weight": f16(NPOS, DV),
         "v.merger.norm.weight": f32(DV), "v.merger.norm.bias": f32(DV), "v.merger.linear_fc1.weight": f16(4 * DV, 4 * DV),
         "v.merger.linear_fc1.bias": f32(4 * DV), "v.merger.linear_fc2.weight": f16(DT, 4 * DV), "v.merger.linear_fc2.bias": f32(DT)}
    v_werte = {}
    for s in range(NB):
        b = f"v.blk.{s}."
        t.update({b + "attn_q.weight": f16(DV, DV), b + "attn_k.weight": f16(DV, DV), b + "attn_q.bias": f32(DV),
                  b + "attn_k.bias": f32(DV), b + "attn_v.bias": f32(DV), b + "attn_out.weight": f16(DV, DV),
                  b + "attn_out.bias": f32(DV), b + "norm1.weight": f32(DV), b + "norm1.bias": f32(DV), b + "norm2.weight": f32(DV),
                  b + "norm2.bias": f32(DV), b + "mlp.linear_fc1.weight": f16(FF, DV), b + "mlp.linear_fc1.bias": f32(FF),
                  b + "mlp.linear_fc2.weight": f16(DV, FF), b + "mlp.linear_fc2.bias": f32(DV)})
        nb = DV * DV // 32
        d = (rng.random(nb) * 0.1 + 0.01).astype(np.float16)
        if s == 0:      # Q8_0
            q = rng.integers(-127, 128, (nb, 32)).astype(np.int8)
            roh = np.concatenate([d.view(np.uint8).reshape(-1, 2), q.view(np.uint8)], axis=1).reshape(-1)
            t[b + "attn_v.weight"] = (roh, 8, (DV, DV))
            v_werte[b] = (q.astype(np.float32) * d.astype(np.float32)[:, None]).reshape(DV, DV)
        elif s == 1:    # Q5_0
            q = rng.integers(0, 32, (nb, 32))
            t[b + "attn_v.weight"] = (np.frombuffer(q5_0(q, d), dtype=np.uint8), 6, (DV, DV))
            v_werte[b] = ((q - 16).astype(np.float32) * d.astype(np.float32)[:, None]).reshape(DV, DV)
        else:           # F16
            t[b + "attn_v.weight"] = f16(DV, DV)
            v_werte[b] = t[b + "attn_v.weight"][0].astype(np.float32)
    for i in range(len(DS)):
        b = f"v.deepstack_merger.{i}."
        t.update({b + "norm.weight": f32(4 * DV), b + "norm.bias": f32(4 * DV), b + "linear_fc1.weight": f16(4 * DV, 4 * DV),
                  b + "linear_fc1.bias": f32(4 * DV), b + "linear_fc2.weight": f16(DT, 4 * DV), b + "linear_fc2.bias": f32(DT)})
    return t, v_werte


def probe(tmp_path: Path, *, seed: int = 0, metadaten: dict | None = None, ohne: tuple[str, ...] = ()) -> tuple[Path, dict, dict]:
    rng = np.random.default_rng(seed)
    t, v_werte = bild(rng)
    t.update({"token_embd.weight": (rng.standard_normal((8, DT)).astype(np.float32), 0)})
    for n in ohne:
        t.pop(n)
    pfad = K.gguf_schreiben(tmp_path / "ollama.gguf", t, arch="qwen3vl", lizenz="apache-2.0", metadaten=metadaten or md())
    return pfad, t, v_werte


def lesen(pfad: Path) -> tuple[dict, dict, bytes]:
    kopf = ggml.kopf_aus_gguf(pfad)
    _, kv, _, _ = ggml._kopf_teile(kopf)
    typen = {k: struct.unpack_from("<I", roh, 8 + len(k.encode()))[0] for k, roh, _ in kv}
    return {k: w for k, _, w in kv}, typen, kopf


def daten(pfad: Path, kopf: bytes, name: str) -> tuple[dict, bytes]:
    t = {e["name"]: e for e in ggml.kopf_tabelle(kopf)}[name]
    with open(pfad, "rb") as f:
        f.seek(len(kopf) + t["versatz"])
        return t, f.read(t["bytes"])


def test_namen_wie_mtmd() -> None:
    assert mmproj.name_umformen("v.patch_embed.bias", DS) == "v.patch_embd.bias"
    assert mmproj.name_umformen("v.pos_embed.weight", DS) == "v.position_embd.weight"
    assert mmproj.name_umformen("v.blk.4.norm2.weight", DS) == "v.blk.4.ln2.weight"
    assert mmproj.name_umformen("v.blk.4.mlp.linear_fc1.bias", DS) == "v.blk.4.ffn_up.bias"
    assert mmproj.name_umformen("v.blk.4.mlp.linear_fc2.weight", DS) == "v.blk.4.ffn_down.weight"
    assert mmproj.name_umformen("v.merger.linear_fc1.weight", DS) == "mm.0.weight"
    assert mmproj.name_umformen("v.merger.linear_fc2.bias", DS) == "mm.2.bias"
    assert mmproj.name_umformen("v.merger.norm.weight", DS) == "v.post_ln.weight"
    assert mmproj.name_umformen("v.deepstack_merger.1.linear_fc2.weight", DS) == "v.deepstack.2.fc2.weight"
    with pytest.raises(Uds7ModellFehler, match="deepstack-Platz"):
        mmproj.name_umformen("v.deepstack_merger.2.norm.weight", DS)


def test_mmproj_aus_ollama(tmp_path: Path) -> None:
    q, t, v_werte = probe(tmp_path)
    ziel = tmp_path / "mmproj.gguf"
    h = mmproj.qwen3vl_aus_ollama(q, ziel)
    m, typen, kopf = lesen(ziel)
    namen = {e["name"] for e in ggml.kopf_tabelle(kopf)}
    assert not any(n.startswith("token_embd") for n in namen)
    assert {"v.patch_embd.weight", "v.patch_embd.weight.1", "v.patch_embd.bias", "v.position_embd.weight", "mm.0.weight", "mm.2.bias",
            "v.post_ln.bias", "v.deepstack.0.fc1.weight", "v.deepstack.2.norm.bias"} <= namen
    assert not any(".attn_q." in n or ".attn_k." in n or ".attn_v." in n or "deepstack_merger" in n for n in namen)
    assert len(namen) == len(t) - 1 + 1 - 4 * NB      # ohne token_embd, Conv3D -> 2, je Schicht 6 qkv-Teile -> 2
    # Schlüssel aus dem Abbild, Typen wie gguf-py
    assert m["general.architecture"] == "clip" and m["clip.projector_type"] == "qwen3vl_merger" and m["clip.has_vision_encoder"] is True
    assert m["clip.vision.projection_dim"] == DT and m["clip.vision.image_size"] == 4 * P and m["clip.vision.feed_forward_length"] == FF
    assert m["clip.vision.block_count"] == NB and m["clip.vision.embedding_length"] == DV and m["clip.vision.attention.head_count"] == 4
    assert m["clip.vision.is_deepstack_layers"] == [True, False, True] and m["clip.vision.spatial_merge_size"] == 2
    assert np.allclose(m["clip.vision.image_mean"], [0.5, 0.25, 0.125]) and np.allclose(m["clip.vision.image_std"], [0.5, 0.5, 0.75])
    assert typen["clip.vision.block_count"] == 4 and typen["clip.vision.attention.layer_norm_epsilon"] == 6 and typen["clip.use_gelu"] == 7
    assert h["sprachteil_braucht"] == {"qwen3vl.n_deepstack_layers": len(DS)} and h["nachgelesen"]
    assert h["ziel"]["sha256"] == hashlib.sha256(ziel.read_bytes()).hexdigest()
    # Conv3D: Zielwert [o, c, y, x] des Zeitschritts tt = Quellwert flach an (((o*C + c)*T + tt)*H + y)*W + x
    quelle = t["v.patch_embed.weight"][0].reshape(-1)
    for tt, n in enumerate(("v.patch_embd.weight", "v.patch_embd.weight.1")):
        e, roh = daten(ziel, kopf, n)
        assert e["dtype"] == "F16" and e["form"] == [DV, C, P, P]
        ist = np.frombuffer(roh, dtype="<f2").reshape(DV, C, P, P)
        soll = np.empty_like(ist)
        for o in range(DV):
            for c in range(C):
                for y in range(P):
                    for x in range(P):
                        soll[o, c, y, x] = quelle[(((o * C + c) * T + tt) * P + y) * P + x]
        assert np.array_equal(ist.view(np.uint16), soll.view(np.uint16))
    # qkv: q, k, v untereinander, F32 exakt; Biase bitgleich verbunden
    for s in range(NB):
        b = f"v.blk.{s}."
        e, roh = daten(ziel, kopf, b + "attn_qkv.weight")
        assert e["dtype"] == "F32" and e["form"] == [3 * DV, DV]
        soll = np.concatenate([t[b + "attn_q.weight"][0].astype(np.float32), t[b + "attn_k.weight"][0].astype(np.float32), v_werte[b]])
        assert np.array_equal(np.frombuffer(roh, dtype="<f4").reshape(3 * DV, DV), soll)
        e, roh = daten(ziel, kopf, b + "attn_qkv.bias")
        assert e["dtype"] == "F32" and roh == b"".join(t[b + f"attn_{x}.bias"][0].tobytes() for x in "qkv")
    # alles übrige bitgleich
    for alt, neu in (("v.blk.1.mlp.linear_fc1.weight", "v.blk.1.ffn_up.weight"), ("v.deepstack_merger.1.linear_fc2.bias",
                                                                                    "v.deepstack.2.fc2.bias"), ("v.merger.linear_fc1.weight", "mm.0.weight")):
        e, roh = daten(ziel, kopf, neu)
        assert roh == t[alt][0].tobytes()
    arten = {x["name"]: x["art"] for x in h["tensoren"]}
    assert arten["v.blk.1.attn_qkv.weight"].startswith("verbunden_f32 (aus F16, F16, Q5_0")
    assert arten["mm.2.weight"] == "bitgleich" and arten["v.patch_embd.weight.1"].startswith("umgeordnet")


def test_cli_mmproj(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    q, _, _ = probe(tmp_path)
    assert cli.main(["--json", "mmproj-qwen3vl", str(q), str(tmp_path / "m.gguf")]) == 0
    assert (tmp_path / "m.herkunft.json").exists() and "n_deepstack_layers" in capsys.readouterr().out
    assert cli.main(["mmproj-qwen3vl", str(q), str(tmp_path / "m.gguf")]) == 2


@pytest.mark.parametrize("aenderung, ohne, muster", [
    ({V + "deepstack_visual_indexes": None}, (), "deepstack_visual_indexes fehlt"),
    ({V + "image_mean": None}, (), "image_mean fehlt"),
    ({V + "temporal_patch_size": 3}, (), "nur für 2 Zeitschritte"),
    ({V + "deepstack_visual_indexes": [0]}, (), "deepstack-Platz"),
    ({V + "deepstack_visual_indexes": [0, 5]}, (), "außerhalb von 3 Schichten"),
    ({}, ("v.blk.2.attn_k.weight",), "q, k und v nötig"),
    ({}, ("v.pos_embed.weight",), "position_embd.weight fehlt"),
])
def test_abgelehnt_ohne_rest(tmp_path: Path, aenderung: dict, ohne: tuple, muster: str) -> None:
    q, _, _ = probe(tmp_path, metadaten=md(**aenderung), ohne=ohne)
    ziel = tmp_path / "m.gguf"
    with pytest.raises(Uds7ModellFehler, match=muster):
        mmproj.qwen3vl_aus_ollama(q, ziel)
    assert not ziel.exists() and not ziel.with_name(ziel.name + ".teil").exists()


def test_falsche_architektur_und_ziel_vorhanden(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    t, _ = bild(rng)
    q = K.gguf_schreiben(tmp_path / "a.gguf", t, arch="qwen35", metadaten=md())
    with pytest.raises(Uds7ModellFehler, match="erwartet qwen3vl"):
        mmproj.qwen3vl_aus_ollama(q, tmp_path / "m.gguf")
    q, _, _ = probe(tmp_path)
    (tmp_path / "m.gguf").write_bytes(b"alt")
    with pytest.raises(Uds7ModellFehler, match="nichts überschrieben"):
        mmproj.qwen3vl_aus_ollama(q, tmp_path / "m.gguf")
    assert (tmp_path / "m.gguf").read_bytes() == b"alt"


def test_auszug_n_deepstack_als_u32(tmp_path: Path) -> None:
    """Der Sprachteil braucht qwen3vl.n_deepstack_layers, damit seine Eingabebreite n_embd*(1+n) zum mmproj passt (llama-hparams.cpp
    n_embd_inp, mtmd.cpp Abgleich n_embd_text gegen n_mmproj_embd); Token-Eingaben füllt llama-graph.cpp mit Nullen auf."""
    q, _, _ = probe(tmp_path)
    ziel = tmp_path / "text.gguf"
    h = auszug.nur_text(q, ziel, ergaenzen={"qwen3vl.n_deepstack_layers": len(DS)}, ergaenzen_quelle=QUELLE)
    m, typen, _ = lesen(ziel)
    assert m["qwen3vl.n_deepstack_layers"] == 2 and typen["qwen3vl.n_deepstack_layers"] == 4
    assert {"schluessel": "qwen3vl.n_deepstack_layers", "vorher": None, "nachher": 2, "quelle": QUELLE} in h["schluessel_geaendert"]
    assert not any(n.startswith("v.") for n in GgufQuelle(ziel, quantisiert=True).tensoren)
    for falsch, muster in ((True, "ganze Zahlen"), (-1, "0 .. 2\\^32-1"), (2**32, "0 .. 2\\^32-1")):
        with pytest.raises(Uds7ModellFehler, match=muster):
            auszug.nur_text(q, tmp_path / "x.gguf", ergaenzen={"qwen3vl.n_deepstack_layers": falsch}, ergaenzen_quelle=QUELLE)
    with pytest.raises(Uds7ModellFehler, match="nichts überschrieben"):
        auszug.nur_text(q, tmp_path / "x.gguf", ergaenzen={"qwen3vl.block_count": 3}, ergaenzen_quelle=QUELLE)
    assert not (tmp_path / "x.gguf").exists()


def test_cli_schluessel_u32(tmp_path: Path) -> None:
    q, _, _ = probe(tmp_path)
    assert cli.main(["gguf-auszug", str(q), str(tmp_path / "t.gguf"), "--schluessel-u32", "qwen3vl.n_deepstack_layers=2",
                     "--schluessel-quelle", QUELLE]) == 0
    assert lesen(tmp_path / "t.gguf")[0]["qwen3vl.n_deepstack_layers"] == 2
    assert cli.main(["gguf-auszug", str(q), str(tmp_path / "u.gguf"), "--schluessel-u32", "qwen3vl.n_deepstack_layers=zwei",
                     "--schluessel-quelle", QUELLE]) == 2
