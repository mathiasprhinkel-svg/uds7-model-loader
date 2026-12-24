"""Kompatkorrektur am GGUF-Kopf (23.12.2026, Lead): qwen3.5-0.8b aus Ollama (Kopf im Ollama-Format) scheiterte in llama.cpp b13146 mit der
Meldung 'key qwen35.rope.dimension_sections has wrong array length; expected 4, got 3'. Ollama füllt beim Laden mit einer 0 auf
(github.com/ollama/ollama v0.40.25 llama/compat/llama-ollama-compat.cpp, apply_qwen35_text_fixes Schritt 2; MIT, nur gelesen;
SHA-256 bf0b956f2a4c27a798301f33f87514d7bb2212e2baff3a4e99d0ec22b7b193e8). `ggml.kopf_kompat` tut dasselbe nur im Speicher."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
from uds7modell import ggml
from uds7modell_klein import gguf_schreiben

_T = {"blk.0.attn_q.weight": (np.arange(64, dtype=np.float32).reshape(2, 32), 0), "output.weight": (np.ones(32, dtype=np.float32), 0)}


def _kopf(tmp_path: Path, arch: str, md: dict) -> bytes:
    return ggml.kopf_aus_gguf(gguf_schreiben(tmp_path / f"{arch}-{len(md)}.gguf", _T, arch=arch, metadaten=md))


def _kv(kopf: bytes) -> dict:
    return {k: w for k, _, w in ggml._kopf_teile(kopf)[1]}


def test_qwen35_ollama_kopf_auf_vier_abschnitte(tmp_path: Path) -> None:
    for arch in ("qwen35", "qwen35moe"):
        alt = _kopf(tmp_path, arch, {f"{arch}.rope.dimension_sections": [11, 11, 10], f"{arch}.rope.mrope_interleaved": True,
                                     f"{arch}.block_count": 1})
        neu, was = ggml.kopf_kompat(alt)
        assert was and "[11, 11, 10, 0]" in was[0]
        kv = _kv(neu)
        assert kv[f"{arch}.rope.dimension_sections"] == [11, 11, 10, 0]
        assert {k: v for k, v in kv.items() if k != f"{arch}.rope.dimension_sections"} == \
            {k: v for k, v in _kv(alt).items() if k != f"{arch}.rope.dimension_sections"}
        assert ggml.kopf_tabelle(neu) == ggml.kopf_tabelle(alt)   # Tensortabelle samt Versätzen gleich
        assert len(neu) % 32 == 0 and ggml.kopf_kompat(neu) == (neu, [])   # einmal angewandt, danach nichts mehr


def test_ohne_ollama_kennzeichen_oder_andere_familie_unveraendert(tmp_path: Path) -> None:
    faelle = [("qwen35", {"qwen35.rope.dimension_sections": [11, 11, 10]}),            # llama.cpp-eigener Kopf ohne Kennzeichen
              ("qwen35", {"qwen35.rope.dimension_sections": [11, 11, 10, 0], "qwen35.image_token_id": 5}),   # schon 4
              ("qwen3vl", {"qwen3vl.rope.dimension_sections": [24, 20, 20], "qwen3vl.rope.mrope_interleaved": True}),
              ("llama", {})]
    for arch, md in faelle:
        alt = _kopf(tmp_path, arch, md)
        assert ggml.kopf_kompat(alt) == (alt, [])


def test_qwen35_head_count_kv_feld_auf_maximum(tmp_path: Path) -> None:
    """Schritt 1 von apply_qwen35_text_fixes: Feld je Schicht (0 für SSM-Schichten) -> u32-Maximum; b13146 brach am 23.12.2026 mit
    'GGML_ASSERT(t_meta.ne[dim] >= 1)' ab, nachdem die Abschnitte schon aufgefüllt waren."""
    md = {"qwen35.attention.head_count_kv": [0, 0, 0, 2] * 6, "qwen35.rope.dimension_sections": [11, 11, 10],
          "qwen35.image_token_id": 248056, "qwen35.block_count": 24}
    alt = _kopf(tmp_path, "qwen35", md)
    neu, was = ggml.kopf_kompat(alt)
    kv = _kv(neu)
    assert kv["qwen35.attention.head_count_kv"] == 2 and kv["qwen35.rope.dimension_sections"] == [11, 11, 10, 0]
    assert len(was) == 2 and "Maximum" in was[0]
    roh = {k: r for k, r, _ in ggml._kopf_teile(neu)[1]}["qwen35.attention.head_count_kv"]
    assert roh[-8:-4] == (4).to_bytes(4, "little")   # Typ u32 wie gguf_set_val_u32
    assert ggml.kopf_tabelle(neu) == ggml.kopf_tabelle(alt) and ggml.kopf_kompat(neu) == (neu, [])
    nullen = _kopf(tmp_path, "qwen35", {**md, "qwen35.attention.head_count_kv": [0] * 24})
    assert _kv(ggml.kopf_kompat(nullen)[0])["qwen35.attention.head_count_kv"] == 2   # Rückfall wie collapse_u32_array_to_max(…, 2)


def test_qwen35_tabelle_ssm_dt_und_ohne_bild_mtp(tmp_path: Path) -> None:
    """Schritte 3 und 5: blk.N.ssm_dt -> blk.N.ssm_dt.bias (gleiche Form), v./mm./mtp. nicht ins Textmodell; die Namenskarte gibt
    `plan` die Namen im Kopf (None = weggelassen). Ohne Kennzeichen: nichts."""
    t = {"blk.0.ssm_dt": (np.ones(16, dtype=np.float32), 0), "blk.0.attn_q.weight": (np.ones(32, dtype=np.float32), 0),
         "v.blk.0.attn_q.weight": (np.ones(32, dtype=np.float32), 0), "mtp.fc.weight": (np.ones(32, dtype=np.float32), 0),
         "mm.0.weight": (np.ones(32, dtype=np.float32), 0)}
    md = {"qwen35.image_token_id": 5, "qwen35.block_count": 1}
    alt = ggml.kopf_aus_gguf(gguf_schreiben(tmp_path / "t.gguf", t, arch="qwen35", metadaten=md))
    neu, was, namen = ggml.kopf_kompat_tabelle(alt)
    assert namen == {"blk.0.ssm_dt": "blk.0.ssm_dt.bias", "v.blk.0.attn_q.weight": None, "mtp.fc.weight": None, "mm.0.weight": None}
    tab = {x["name"]: x for x in ggml.kopf_tabelle(neu)}
    assert set(tab) == {"blk.0.ssm_dt.bias", "blk.0.attn_q.weight"} and tab["blk.0.ssm_dt.bias"]["form"] == [16] and was
    assert _kv(neu) == _kv(alt) and len(neu) % 32 == 0
    folge = ggml.kopf_tabelle(neu)   # Versätze lückenlos in Tabellenfolge (gguf_init_from_reader: 'has offset …, expected …')
    assert folge[0]["versatz"] == 0
    assert all(b["versatz"] == a["versatz"] + -(-a["bytes"] // 32) * 32 for a, b in itertools.pairwise(folge))
    ohne = ggml.kopf_aus_gguf(gguf_schreiben(tmp_path / "o.gguf", t, arch="qwen35", metadaten={"qwen35.block_count": 1}))
    assert ggml.kopf_kompat_tabelle(ohne) == (ohne, [], {})


def test_plan_folgt_der_namenskarte_und_rueckweg_ohne_kompat() -> None:
    class M:   # nur was plan braucht
        def __init__(self) -> None:
            self.name, self.ordner = "probe", Path("x")
            self._ggml_namen = {"blk.0.ssm_dt": "blk.0.ssm_dt.bias", "v.a": None}

    soll = {n: {"art": "T", "archiv": "tensoren-000.uds7", "mitglied": f"t/{n}", "bytes": 64}
            for n in ("blk.0.ssm_dt", "v.a", "blk.0.attn_q.weight")}
    alt = ggml._soll
    try:
        ggml._soll = lambda m: soll
        namen = [z.split("\t")[1] for z in ggml.plan(M()).splitlines()]
    finally:
        ggml._soll = alt
    assert namen == ["blk.0.attn_q.weight", "blk.0.ssm_dt.bias"]
    import inspect

    from uds7modell import rueckweg
    assert "kopf_laden(m, kompat=False)" in inspect.getsource(rueckweg)
