"""Bauart `qwen3_5` dicht (GGUF qwen35; qwen3.8:27b, qwen3.5:2b/4b/9b): Registrierung, Rechnung gegen transformers,
GGUF wie llama.cpp (V-Köpfe umgeordnet, Normen 1 + w, nextn-Schicht am Ende, gebundene Einbettung), Konvertieren, Laden, Zählung.

'qwen3.8 und andere qwen versionen muss loader und converter auch annehmen'."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import bauarten, konverter, lader, nativ, quellen
from uds7modell.bauarten import qwen35, qwen35moe
from uds7modell.fehler import BauartFehler

torch.set_num_threads(1)

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")

ZWISCHEN = 32


def konfiguration(schichten: int = 4) -> dict:
    tc = {k: v for k, v in K.text_konfiguration(schichten=schichten).items()
          if k not in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size")}
    return {**tc, "model_type": "qwen3_5_text", "intermediate_size": ZWISCHEN}


def gewichte(tc: dict, *, praefix: str = "model.language_model.", seed: int = 0, mtp: bool = False) -> dict[str, torch.Tensor]:
    """Wie `uds7modell_klein.gewichte`, aber mit dichtem MLP statt Router und Experten; `mtp` legt einen MTP-Teil dazu (nur abgelegt)."""
    moe = {**tc, "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32}
    w = {k: v for k, v in K.gewichte(moe, praefix=praefix, seed=seed).items() if ".mlp." not in k}
    g = torch.Generator().manual_seed(seed + 100)
    d, i = tc["hidden_size"], tc["intermediate_size"]
    for s in range(tc["num_hidden_layers"]):
        p = f"{praefix}layers.{s}.mlp."
        w[p + "gate_proj.weight"] = (torch.randn(i, d, generator=g) * 0.15).to(torch.bfloat16)
        w[p + "up_proj.weight"] = (torch.randn(i, d, generator=g) * 0.15).to(torch.bfloat16)
        w[p + "down_proj.weight"] = (torch.randn(d, i, generator=g) * 0.15).to(torch.bfloat16)
    if mtp:
        w["mtp.fc.weight"] = (torch.randn(d, 2 * d, generator=g) * 0.1).to(torch.bfloat16)
        w["mtp.norm.weight"] = torch.zeros(d, dtype=torch.bfloat16)
    return w


def bauen(ziel: Path, *, praefix: str = "model.language_model.", verschachtelt: bool = True, mtp: bool = True) -> Path:
    ziel.mkdir(parents=True)
    tc = konfiguration()
    K.safetensors_schreiben(ziel / "model.safetensors", gewichte(tc, praefix=praefix, mtp=mtp))
    cfg = {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": tc} if verschachtelt \
        else {**tc, "architectures": ["Qwen3_5ForCausalLM"]}
    (ziel / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (ziel / "tokenizer.json").write_text(K.tokenizer_json(), encoding="utf-8")
    (ziel / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
    (ziel / "chat_template.jinja").write_text(K.VORLAGE, encoding="utf-8")
    (ziel / "README.md").write_text("---\nlicense: apache-2.0\n---\n# Probe dicht\n", encoding="utf-8")
    return ziel


def metadaten(tc: dict, *, nextn: int) -> dict:
    a = "qwen35."
    rp = tc["rope_parameters"]
    return {a + "block_count": tc["num_hidden_layers"] + nextn, a + "nextn_predict_layers": nextn, a + "embedding_length": tc["hidden_size"],
            a + "feed_forward_length": tc["intermediate_size"], a + "attention.head_count": tc["num_attention_heads"],
            a + "attention.head_count_kv": tc["num_key_value_heads"], a + "attention.key_length": tc["head_dim"],
            a + "attention.value_length": tc["head_dim"], a + "ssm.conv_kernel": tc["linear_conv_kernel_dim"],
            a + "ssm.state_size": tc["linear_key_head_dim"], a + "ssm.group_count": tc["linear_num_key_heads"],
            a + "ssm.time_step_rank": tc["linear_num_value_heads"],
            a + "ssm.inner_size": tc["linear_num_value_heads"] * tc["linear_value_head_dim"],
            a + "full_attention_interval": tc["full_attention_interval"],
            a + "rope.dimension_count": int(tc["head_dim"] * rp["partial_rotary_factor"]), a + "rope.freq_base": float(rp["rope_theta"]),
            a + "rope.dimension_sections": [*rp["mrope_section"], 0], a + "attention.layer_norm_rms_epsilon": float(tc["rms_norm_eps"]),
            "tokenizer.ggml.eos_token_id": 258, "tokenizer.ggml.merges": []}


def gguf_schreiben(pfad: Path, tc: dict, w: dict, *, tokens: list[str], nextn: int = 1, gebunden: bool = False,
                   praefix: str = "model.language_model.") -> Path:
    """GGUF `qwen35` wie llama.cpp: Matrizen Q8_0, Rest F32, Normen + 1, ssm_a = -exp(A_log), V-Köpfe von k * wdh + r nach r * nk + k;
    `nextn` Schichten `blk.<n>.*` mit `nextn.*` hinter den gerechneten; `gebunden`: ohne `output.weight`."""
    nk, nv, dk, dv = (tc[x] for x in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
    wdh = nv // nk
    kopf = [(i % nk) * wdh + i // nk for i in range(nv)]

    def f32(x: torch.Tensor) -> tuple:
        return x.float().numpy().astype(np.float32), 0

    def q8(x: torch.Tensor) -> tuple:
        return K.q8_0(x.float().numpy()), 8, tuple(x.shape)

    def v_erste(x: torch.Tensor, block: int) -> torch.Tensor:
        return x.reshape(nv, block, *x.shape[1:])[kopf].reshape(x.shape)

    def v_qkv(x: torch.Tensor) -> torch.Tensor:
        a = 2 * nk * dk
        return torch.cat([x[:a], v_erste(x[a:], dv)])

    ten: dict[str, tuple] = {"token_embd.weight": q8(w[praefix + "embed_tokens.weight"]),
                             "output_norm.weight": f32(w[praefix + "norm.weight"].float() + 1)}
    if not gebunden:
        ten["output.weight"] = q8(w["lm_head.weight"])
    n = tc["num_hidden_layers"]
    for s, art in enumerate(tc["layer_types"]):
        v, b = f"{praefix}layers.{s}.", f"blk.{s}."
        ten[b + "attn_norm.weight"] = f32(w[v + "input_layernorm.weight"].float() + 1)
        ten[b + "post_attention_norm.weight"] = f32(w[v + "post_attention_layernorm.weight"].float() + 1)
        for r in ("gate", "up", "down"):
            ten[b + f"ffn_{r}.weight"] = q8(w[v + f"mlp.{r}_proj.weight"])
        if art == "linear_attention":
            la = v + "linear_attn."
            ten[b + "attn_qkv.weight"] = q8(v_qkv(w[la + "in_proj_qkv.weight"]))
            ten[b + "attn_gate.weight"] = q8(v_erste(w[la + "in_proj_z.weight"], dv))
            ten[b + "ssm_beta.weight"] = f32(v_erste(w[la + "in_proj_b.weight"], 1))
            ten[b + "ssm_alpha.weight"] = f32(v_erste(w[la + "in_proj_a.weight"], 1))
            ten[b + "ssm_conv1d.weight"] = f32(v_qkv(w[la + "conv1d.weight"].squeeze(1)))
            ten[b + "ssm_dt.bias"] = f32(v_erste(w[la + "dt_bias"], 1))
            ten[b + "ssm_a"] = f32(v_erste(-torch.exp(w[la + "A_log"].float()), 1))
            ten[b + "ssm_norm.weight"] = f32(w[la + "norm.weight"])
            o = w[la + "out_proj.weight"]
            ten[b + "ssm_out.weight"] = q8(o.reshape(o.shape[0], nv, dv)[:, kopf].reshape(o.shape))
        else:
            sa = v + "self_attn."
            for h, g in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                ten[b + g + ".weight"] = q8(w[sa + h + ".weight"])
            ten[b + "attn_q_norm.weight"] = f32(w[sa + "q_norm.weight"].float() + 1)
            ten[b + "attn_k_norm.weight"] = f32(w[sa + "k_norm.weight"].float() + 1)
    voll = max(s for s, art in enumerate(tc["layer_types"]) if art == "full_attention")
    for m in range(nextn):   # nextn-Schicht: Aufbau einer Aufmerksamkeitsschicht + nextn.* (nur abgelegt)
        for name, t in list(ten.items()):
            if name.startswith(f"blk.{voll}."):
                ten[f"blk.{n + m}." + name.split(".", 2)[2]] = t
        d = tc["hidden_size"]
        ten[f"blk.{n + m}.nextn.eh_proj.weight"] = q8(torch.ones(d, 2 * d) * 0.01)
        for x in ("enorm", "hnorm", "shared_head_norm"):
            ten[f"blk.{n + m}.nextn.{x}.weight"] = f32(torch.ones(d))
    return K.gguf_schreiben(pfad, ten, arch="qwen35", lizenz="apache-2.0", tokens=tokens, metadaten=metadaten(tc, nextn=nextn))


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> dict:
    basis = tmp_path_factory.mktemp("dicht")
    hf = bauen(basis / "hf")
    tc = konfiguration()
    q = quellen.oeffnen(hf)
    w = {n: torch.from_numpy(np.array(q.bits(n)).view(np.int16)).view(torch.bfloat16) for n in q.tensoren}
    q.close()
    tj = json.loads((hf / "tokenizer.json").read_text(encoding="utf-8"))
    nach_id = {i: s for s, i in tj["model"]["vocab"].items()} | {e["id"]: e["content"] for e in tj["added_tokens"]}
    tokens = [nach_id.get(i, f"[PAD{i}]") for i in range(tc["vocab_size"])]
    return {"basis": basis, "hf": hf, "tc": tc, "w": w, "tokens": tokens,
            "gguf": gguf_schreiben(basis / "dicht-q8.gguf", tc, w, tokens=tokens),
            "gebunden": gguf_schreiben(basis / "dicht-gebunden.gguf", tc, w, tokens=tokens, nextn=0, gebunden=True)}


IDS = [5, 77, 200, 3, 41, 9, 120, 64]


# --- Registrierung und Metadaten ------------------------------------------------------------------------------------------------


def test_registriert_fuer_safetensors_und_gguf() -> None:
    assert bauarten.holen("qwen3_5") is qwen35 and bauarten.holen("qwen35") is qwen35
    assert bauarten.holen("qwen3_5_moe") is qwen35moe and bauarten.holen("qwen35moe") is qwen35moe
    assert {"qwen3_5", "qwen35"} <= set(bauarten.bekannt())
    assert quellen.familie_aus_konfiguration({"model_type": "qwen3_5", "text_config": konfiguration()}) == "qwen3_5"


def test_gguf_konfiguration_ohne_nextn_und_kv_liste() -> None:
    tc = konfiguration()
    md = metadaten(tc, nextn=1)
    k = qwen35.gguf_konfiguration(md, tc["vocab_size"])["text_config"]
    assert k["num_hidden_layers"] == tc["num_hidden_layers"] and len(k["layer_types"]) == tc["num_hidden_layers"]
    assert k["intermediate_size"] == ZWISCHEN and k["layer_types"] == tc["layer_types"]
    # Ollama: head_count_kv als Liste je Schicht (0 = DeltaNet-Schicht)
    md2 = {**md, "qwen35.attention.head_count_kv": [0, 0, 0, tc["num_key_value_heads"]]}
    assert qwen35.gguf_konfiguration(md2, 300)["text_config"]["num_key_value_heads"] == tc["num_key_value_heads"]
    with pytest.raises(BauartFehler, match="uneinheitlich"):
        qwen35.gguf_konfiguration({**md, "qwen35.attention.head_count_kv": [0, 2, 0, 4]}, 300)
    with pytest.raises(BauartFehler, match="feed_forward_length"):
        qwen35.gguf_konfiguration({k: v for k, v in md.items() if not k.endswith("feed_forward_length")}, 300)
    with pytest.raises(BauartFehler, match="unbrauchbar"):
        qwen35.gguf_konfiguration({**md, "qwen35.nextn_predict_layers": 5}, 300)


def test_gerechnet_ohne_mtp_und_experten_abgelehnt() -> None:
    g = ["token_embd.weight", "output.weight", "output_norm.weight", "blk.0.ffn_up.weight", "blk.4.attn_q.weight",
         "blk.4.nextn.eh_proj.weight"]
    assert qwen35.nextn_schichten(g) == {4}
    assert qwen35.gerechnet(g) == g[:4]
    hf = ["model.language_model.layers.0.mlp.up_proj.weight", "lm_head.weight", "mtp.fc.weight", "model.visual.blocks.0.x"]
    assert qwen35.gerechnet(hf) == hf[:2]
    with pytest.raises(BauartFehler, match="Experten"):
        qwen35.experten_regel({}, {"blk.0.ffn_gate_exps.weight": None})
    assert qwen35.experten_regel({}, {"blk.0.ffn_gate.weight": None}) == {}


# --- Rechnung ----------------------------------------------------------------------------------------------------------------------


def test_rechnung_gegen_transformers(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    q = bauen(tmp_path / "flach", praefix="model.", verschachtelt=False, mtp=False)
    tc = konfiguration()
    cfg = Qwen3_5TextConfig(**{k: v for k, v in tc.items() if k != "model_type"})
    cfg._attn_implementation = "eager"
    hf = Qwen3_5ForCausalLM(cfg).eval()
    fehlt = hf.load_state_dict({k: v.float() for k, v in gewichte(tc, praefix="model.").items()}, strict=False)
    assert not fehlt.unexpected_keys and not [k for k in fehlt.missing_keys if "rotary" not in k]
    ids = list(range(3, 83))
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0].float()
    eigen = qwen35.Modell(lader.QuellGewichte(q)).vorwaerts(ids, alle=True)
    assert torch.allclose(eigen, ref, atol=2e-3, rtol=2e-3), float((eigen - ref).abs().max())
    # schrittweise mit Zustand = alles auf einmal
    m = qwen35.Modell(lader.QuellGewichte(q))
    z = m.neuer_zustand()
    m.vorwaerts(ids[:-3], z)
    for i, t in enumerate(ids[-3:]):
        assert torch.allclose(m.vorwaerts([t], z)[0], eigen[len(ids) - 3 + i], atol=1e-4)


def test_gguf_direkt_gegen_bf16_und_falsche_v_reihenfolge(probe: dict) -> None:
    h = lader.QuellGewichte(probe["hf"])
    ref = qwen35.Modell(h).vorwaerts(IDS, alle=True)
    h.quelle.close()
    q = lader.quell_gewichte(probe["gguf"])
    richtig = qwen35.Modell(q).vorwaerts(IDS, alle=True)
    alt = dict(q.abbildung)
    q.abbildung = {k: (g, " ".join(s for s in u.split() if not s.startswith("v_"))) for k, (g, u) in alt.items()}
    falsch = qwen35.Modell(q).vorwaerts(IDS, alle=True)
    q.quelle.close()
    r_richtig, r_falsch = (float((x - ref).norm() / ref.norm()) for x in (richtig, falsch))
    assert r_richtig < 0.05, f"GGUF Q8_0 weicht um {r_richtig:.3f} von BF16 ab"
    assert r_falsch > 3 * r_richtig


def test_gebundene_einbettung_ohne_output(probe: dict) -> None:
    q = lader.quell_gewichte(probe["gebunden"])
    assert "lm_head.weight" not in q.namen
    m = qwen35.Modell(q)
    assert m.kopf is m.emb and m.n == probe["tc"]["num_hidden_layers"]
    y = m.vorwaerts(IDS)
    q.quelle.close()
    assert y.shape == (1, probe["tc"]["vocab_size"]) and torch.isfinite(y).all()


# --- Konvertieren und Laden -------------------------------------------------------------------------------------------------------


@mit_bibliothek
def test_konvertieren_laden_zaehlung_und_bitgleich_zur_gguf(probe: dict) -> None:
    ziel = probe["basis"] / "dicht-uds7"
    beleg = konverter.konvertieren(probe["gguf"], ziel, faeden=1, quantisiert=True, begleit_aus=probe["hf"])
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["familie"] == "qwen35"
    with A.Uds7Modell(ziel) as m:
        mf = m.manifest
        assert mf["bauart"]["familie"] == "qwen35" and mf["bauart"]["lader"] is True and mf["experten"]["regel"] is None
        z = mf["zaehlung"]
        n_mtp = sum(int(np.prod(e["form"])) for e in mf["tensoren"] if e["name"].startswith(f"blk.{probe['tc']['num_hidden_layers']}."))
        assert n_mtp > 0 and z["parameter_nur_abgelegt"] == n_mtp
        assert z["parameter_aktiv"] == z["parameter_gerechnet"] == z["parameter"] - n_mtp and "dicht" in z["aktiv_regel"]
    g = lader.laden(ziel, tempo={"lese_faeden": 1})
    try:
        a = g.netz.vorwaerts(IDS, alle=True)
        antwort = g.antworten([{"role": "user", "content": "Hallo"}], optionen={"num_predict": 3, "temperature": 0})
        assert antwort["tokens_prompt"] > 0 and antwort["tokens_antwort"] >= 1
    finally:
        g.close()
    q = lader.quell_gewichte(probe["gguf"])
    b = qwen35.Modell(q).vorwaerts(IDS, alle=True)
    q.quelle.close()
    assert torch.equal(a, b), "UDS7 und GGUF direkt nicht bitgleich"


@mit_bibliothek
def test_moe_kopf_unter_dichter_bauart_abgelehnt(probe: dict, tmp_path: Path) -> None:
    """Negativprobe: eine GGUF mit Bauart qwen35 im Kopf, aber Expertentensoren, wird nicht still als dicht abgelegt."""
    tc = probe["tc"]
    md = metadaten(tc, nextn=0)
    ten = {"token_embd.weight": (np.zeros((tc["vocab_size"], tc["hidden_size"]), np.float32), 0),
           "blk.0.ffn_gate_exps.weight": (np.zeros((2, 32, 64), np.float32), 0)}
    p = K.gguf_schreiben(tmp_path / "falsch.gguf", ten, arch="qwen35", lizenz="apache-2.0", tokens=probe["tokens"], metadaten=md)
    with pytest.raises(BauartFehler, match="Experten"):
        konverter.konvertieren(p, tmp_path / "z", faeden=1, pruefakte=False)
