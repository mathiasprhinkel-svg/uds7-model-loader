"""Kleines Qwen3.5-MoE-Probemodell für die Tests: zufällige BF16-Werte, Form wie das echte Modell, nur CPU.

Baut einen safetensors-Ordner wie eine Herstellerquelle (zwei Dateien mit Index, config.json, generation_config.json,
Tokenizer, Chat-Vorlage, README mit Lizenzkopf), ohne transformers und ohne Download. Der Tokenizer ist ein Byte-BPE der
Bibliothek `tokenizers` (256 Bytezeichen + drei Sondertoken), damit jeder Text kodierbar ist."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

SONDER = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
#: ChatML wie die Qwen-Vorlagen (Ausgaben als Ausdrücke, weil trim_blocks/lstrip_blocks Zeilenumbrüche an Blöcken entfernen)
VORLAGE = ("{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}"
           "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
           "{%- if enable_thinking is defined and not enable_thinking %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}")


def text_konfiguration(*, schichten: int = 4, experten: int = 8, vokabel: int = 300, moe: int = 24, geteilt: int = 24) -> dict[str, Any]:
    arten = ["full_attention" if (s + 1) % 4 == 0 else "linear_attention" for s in range(schichten)]
    return {"model_type": "qwen3_5_moe_text", "hidden_size": 64, "num_hidden_layers": schichten, "layer_types": arten,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
            "num_experts": experten, "num_experts_per_tok": 2, "moe_intermediate_size": moe, "shared_expert_intermediate_size": geteilt,
            "vocab_size": vokabel, "rms_norm_eps": 1e-6, "tie_word_embeddings": False, "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                                "mrope_section": [2, 1, 1], "mrope_interleaved": True},
            "eos_token_id": 256, "bos_token_id": 256, "full_attention_interval": 4}


def gewichte(tc: dict[str, Any], *, praefix: str = "model.language_model.", seed: int = 0) -> dict[str, torch.Tensor]:
    """Zufällige Gewichte in BF16 mit den Namen und Formen der Bauart."""
    g = torch.Generator().manual_seed(seed)

    def zufall(*form: int, skala: float = 0.08, mitte: float = 0.0) -> torch.Tensor:
        return (torch.randn(*form, generator=g) * skala + mitte).to(torch.bfloat16)

    d, v, e, i = tc["hidden_size"], tc["vocab_size"], tc["num_experts"], tc["moe_intermediate_size"]
    nk, nv, dk, dv, k = (tc[x] for x in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                                           "linear_value_head_dim", "linear_conv_kernel_dim"))
    h, hkv, hd, si = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"], tc["shared_expert_intermediate_size"]
    w: dict[str, torch.Tensor] = {praefix + "embed_tokens.weight": zufall(v, d, skala=0.5), praefix + "norm.weight": zufall(d, skala=0.1),
                                  "lm_head.weight": zufall(v, d, skala=0.1)}
    for s, art in enumerate(tc["layer_types"]):
        p = f"{praefix}layers.{s}."
        if art == "linear_attention":
            kd, vd = nk * dk, nv * dv
            w.update({p + "linear_attn.in_proj_qkv.weight": zufall(2 * kd + vd, d), p + "linear_attn.in_proj_z.weight": zufall(vd, d),
                      p + "linear_attn.in_proj_b.weight": zufall(nv, d), p + "linear_attn.in_proj_a.weight": zufall(nv, d),
                      p + "linear_attn.conv1d.weight": zufall(2 * kd + vd, 1, k, skala=0.3),
                      p + "linear_attn.dt_bias": zufall(nv, skala=0.2),
                      p + "linear_attn.A_log": torch.log(torch.rand(nv, generator=g) * 15 + 1).to(torch.bfloat16),
                      p + "linear_attn.norm.weight": zufall(dv, skala=0.1, mitte=1.0),
                      p + "linear_attn.out_proj.weight": zufall(d, vd)})
        else:
            w.update({p + "self_attn.q_proj.weight": zufall(2 * h * hd, d), p + "self_attn.k_proj.weight": zufall(hkv * hd, d),
                      p + "self_attn.v_proj.weight": zufall(hkv * hd, d), p + "self_attn.o_proj.weight": zufall(d, h * hd),
                      p + "self_attn.q_norm.weight": zufall(hd, skala=0.1), p + "self_attn.k_norm.weight": zufall(hd, skala=0.1)})
        w.update({p + "input_layernorm.weight": zufall(d, skala=0.1), p + "post_attention_layernorm.weight": zufall(d, skala=0.1),
                  p + "mlp.gate.weight": zufall(e, d, skala=0.3), p + "mlp.experts.gate_up_proj": zufall(e, 2 * i, d, skala=0.15),
                  p + "mlp.experts.down_proj": zufall(e, d, i, skala=0.15), p + "mlp.shared_expert.gate_proj.weight": zufall(si, d),
                  p + "mlp.shared_expert.up_proj.weight": zufall(si, d), p + "mlp.shared_expert.down_proj.weight": zufall(d, si),
                  p + "mlp.shared_expert_gate.weight": zufall(1, d)})
    return w


def safetensors_schreiben(pfad: Path, tensoren: dict[str, torch.Tensor]) -> None:
    kopf: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    teile, lage = [], 0
    for n in sorted(tensoren):
        t = tensoren[n].contiguous()
        roh = t.view(torch.int16).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes()
        dtype = {torch.bfloat16: "BF16", torch.float16: "F16", torch.int64: "I64"}.get(t.dtype, "F32")
        kopf[n] = {"dtype": dtype, "shape": list(t.shape), "data_offsets": [lage, lage + len(roh)]}
        teile.append(roh)
        lage += len(roh)
    k = json.dumps(kopf, separators=(",", ":")).encode("utf-8")
    k += b" " * ((-len(k)) % 8)
    pfad.write_bytes(struct.pack("<Q", len(k)) + k + b"".join(teile))


#: Ausdruck des Split der Qwen3.5/3.6-tokenizer.json (llama.cpp: Vortokenisierer qwen35)
QWEN_SPLIT = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|"
              "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")


def tokenizer_json(*, qwen: bool = False) -> str:
    """Byte-BPE ohne Merges; `qwen`: Vortokenisierer wie Qwen (Split mit QWEN_SPLIT, dann ByteLevel ohne eigenen Ausdruck)."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel

    alphabet = ByteLevel.alphabet()
    vokabel = {z: i for i, z in enumerate(sorted(alphabet))}
    tok = Tokenizer(models.BPE(vocab=vokabel, merges=[]))
    if qwen:
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"),
                                                     pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    else:
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(list(SONDER))
    return tok.to_str()


def bauen(ziel: Path | str, *, praefix: str = "model.language_model.", verschachtelt: bool = True, seed: int = 0,
          schichten: int = 4, lizenz: str | None = "apache-2.0", tokenizer: bool = True, vorlage: bool = True, moe: int = 24,
          geteilt: int = 24, konfig: dict[str, Any] | None = None, qwen_tokenizer: bool = False, dicht: int | None = None) -> Path:
    """Probequelle in `ziel` (neu angelegt): zwei safetensors-Dateien mit Index und Begleitdateien. `konfig` überschreibt Werte der
    Textkonfiguration (etwa hidden_size), `qwen_tokenizer` gibt der tokenizer.json den Vortokenisierer von Qwen; `dicht` (Breite des
    MLP): dichte Bauart qwen3_5 statt qwen3_5_moe (`gewichte_dicht`)."""
    ziel = Path(ziel)
    ziel.mkdir(parents=True, exist_ok=False)
    tc = {**text_konfiguration(schichten=schichten, moe=moe, geteilt=geteilt), **(konfig or {})}
    if dicht is not None:
        tc = {**{k: v for k, v in tc.items() if k not in MOE_SCHLUESSEL}, "model_type": "qwen3_5_text", "intermediate_size": dicht}
        w = gewichte_dicht(tc, praefix=praefix, seed=seed)
    else:
        w = gewichte(tc, praefix=praefix, seed=seed)
    namen = sorted(w)
    haelfte = len(namen) // 2
    karte = {}
    for nr, teil in enumerate((namen[:haelfte], namen[haelfte:])):
        datei = f"model-{nr + 1:05d}-of-00002.safetensors"
        safetensors_schreiben(ziel / datei, {n: w[n] for n in teil})
        karte.update({n: datei for n in teil})
    (ziel / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": karte}, indent=1), encoding="utf-8")
    fam, arch = ("qwen3_5", "Qwen3_5") if dicht is not None else ("qwen3_5_moe", "Qwen3_5Moe")
    cfg = {"model_type": fam, "architectures": [f"{arch}ForConditionalGeneration"], "text_config": tc} if verschachtelt \
        else {**tc, "architectures": [f"{arch}ForCausalLM"]}
    (ziel / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    (ziel / "generation_config.json").write_text(json.dumps({"eos_token_id": [258, 256], "temperature": 0.7}), encoding="utf-8")
    if tokenizer:
        (ziel / "tokenizer.json").write_text(tokenizer_json(qwen=qwen_tokenizer), encoding="utf-8")
        (ziel / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}),
                                                    encoding="utf-8")
    if vorlage:
        (ziel / "chat_template.jinja").write_text(VORLAGE, encoding="utf-8")
    if lizenz:
        (ziel / "README.md").write_text(f"---\nlicense: {lizenz}\n---\n# Probemodell\n", encoding="utf-8")
        (ziel / "LICENSE").write_text("Probelizenz der Tests\n", encoding="utf-8")
    return ziel


def _gguf_text(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_wert(w: Any) -> tuple[int, bytes]:
    if isinstance(w, bool):
        return 7, struct.pack("<?", w)
    if isinstance(w, np.uint32):   # GGUF u32 (llama.cpp prüft den Typ bei einigen Schlüsseln, etwa context_length)
        return 4, struct.pack("<I", int(w))
    if isinstance(w, int):
        return 5, struct.pack("<i", w)
    if isinstance(w, float):
        return 6, struct.pack("<f", w)
    if isinstance(w, str):
        return 8, _gguf_text(w)
    if isinstance(w, (list, tuple)):
        typ = 8 if not w or isinstance(w[0], str) else 6 if isinstance(w[0], float) else 5   # leere Liste als Zeichenketten (llama.cpp prüft den Typ)
        return 9, struct.pack("<IQ", typ, len(w)) + b"".join(_gguf_wert(x)[1] for x in w)
    raise TypeError(type(w))


def gguf_schreiben(pfad: Path | str, tensoren: dict[str, tuple], *, arch: str = "llama", lizenz: str | None = None,
                   tokens: tuple[str, ...] | list[str] | None = ("a", "b", "c"), metadaten: dict[str, Any] | None = None) -> Path:
    """Kleine GGUF-Datei (Fassung 3): `tensoren` Name -> (numpy-Feld, ggml-Typ) oder (Rohbytes, ggml-Typ, Form der Werte) für
    Blocktypen; Metadaten Architektur, Tokenliste, Lizenz und `metadaten` (int, float, str, Listen)."""
    kv = [("general.architecture", 8, _gguf_text(arch))] if arch else []
    kv.append(("general.alignment", 4, struct.pack("<I", 32)))
    if tokens is not None:   # None: ohne Tokenizer (Bild-/Audiomodelle wie mmproj)
        kv.append(("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(_gguf_text(x) for x in tokens)))
    if lizenz:
        kv.append(("general.license", 8, _gguf_text(lizenz)))
    for k, w in (metadaten or {}).items():
        kv.append((k, *_gguf_wert(w)))
    kopf = b"GGUF" + struct.pack("<IQQ", 3, len(tensoren), len(kv))
    for k, typ, wert in kv:
        kopf += _gguf_text(k) + struct.pack("<I", typ) + wert
    daten, lage = b"", 0
    for name, eintrag in tensoren.items():
        feld, typ = eintrag[0], eintrag[1]
        form = tuple(eintrag[2]) if len(eintrag) > 2 else feld.shape
        roh = np.ascontiguousarray(feld).tobytes()
        kopf += _gguf_text(name) + struct.pack("<I", len(form)) + b"".join(struct.pack("<Q", x) for x in reversed(form))
        kopf += struct.pack("<IQ", typ, lage)
        roh += bytes((-len(roh)) % 32)
        daten += roh
        lage += len(roh)
    kopf += bytes((-len(kopf)) % 32)
    pfad = Path(pfad)
    pfad.write_bytes(kopf + daten)
    return pfad


def bits(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def q8_0(werte: np.ndarray) -> np.ndarray:
    """Q8_0-Blöcke wie ggml: je 32 Werte d = max|x| / 127 (fp16) und q = round(x / d), Rohbytes (34 je Block)."""
    x = np.asarray(werte, dtype=np.float32).reshape(-1, 32)
    d = (np.abs(x).max(1) / 127).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    q = np.round(np.divide(x, df, out=np.zeros_like(x), where=df > 0)).clip(-127, 127).astype(np.int8)
    return np.concatenate([d.view(np.uint8).reshape(-1, 2), q.view(np.uint8)], axis=1).reshape(-1)


def gguf_metadaten(tc: dict[str, Any]) -> dict[str, Any]:
    """Metadaten `qwen35moe.*` (dicht, ohne `num_experts`: `qwen35.*`) wie llama.cpp sie für die Bauart schreibt."""
    dicht = "num_experts" not in tc
    a = "qwen35." if dicht else "qwen35moe."
    rp = tc["rope_parameters"]
    ffn = {a + "feed_forward_length": tc["intermediate_size"]} if dicht else {
        a + "expert_count": tc["num_experts"], a + "expert_used_count": tc["num_experts_per_tok"],
        a + "expert_feed_forward_length": tc["moe_intermediate_size"],
        a + "expert_shared_feed_forward_length": tc["shared_expert_intermediate_size"]}
    return {a + "block_count": tc["num_hidden_layers"], a + "embedding_length": tc["hidden_size"],
            a + "attention.head_count": tc["num_attention_heads"], a + "attention.head_count_kv": tc["num_key_value_heads"],
            a + "attention.key_length": tc["head_dim"], a + "attention.value_length": tc["head_dim"], **ffn,
            a + "ssm.conv_kernel": tc["linear_conv_kernel_dim"], a + "ssm.state_size": tc["linear_key_head_dim"],
            a + "ssm.group_count": tc["linear_num_key_heads"], a + "ssm.time_step_rank": tc["linear_num_value_heads"],
            a + "ssm.inner_size": tc["linear_num_value_heads"] * tc["linear_value_head_dim"],
            a + "full_attention_interval": tc["full_attention_interval"],
            a + "rope.dimension_count": int(tc["head_dim"] * rp["partial_rotary_factor"]), a + "rope.freq_base": float(rp["rope_theta"]),
            a + "rope.dimension_sections": [*rp["mrope_section"], 0], a + "attention.layer_norm_rms_epsilon": float(tc["rms_norm_eps"]),
            "tokenizer.ggml.eos_token_id": 258}


#: Schlüssel der Textkonfiguration, die nur die MoE-Bauart hat
MOE_SCHLUESSEL = ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size")


def gewichte_dicht(tc: dict[str, Any], *, praefix: str = "model.language_model.", seed: int = 0) -> dict[str, torch.Tensor]:
    """Wie `gewichte`, aber dichte Bauart qwen3_5: je Schicht `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj` (Breite
    `intermediate_size`) statt Router und Experten."""
    moe = {**tc, "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 8, "shared_expert_intermediate_size": 8}
    w = {k: v for k, v in gewichte(moe, praefix=praefix, seed=seed).items() if ".mlp." not in k}
    g = torch.Generator().manual_seed(seed + 100)
    d, i = tc["hidden_size"], tc["intermediate_size"]
    for s in range(tc["num_hidden_layers"]):
        p = f"{praefix}layers.{s}.mlp."
        w[p + "gate_proj.weight"] = (torch.randn(i, d, generator=g) * 0.08).to(torch.bfloat16)
        w[p + "up_proj.weight"] = (torch.randn(i, d, generator=g) * 0.08).to(torch.bfloat16)
        w[p + "down_proj.weight"] = (torch.randn(d, i, generator=g) * 0.08).to(torch.bfloat16)
    return w


def gguf_aus_gewichte(pfad: Path | str, tc: dict[str, Any], w: dict[str, torch.Tensor], *, tokens: list[str],
                      praefix: str = "model.language_model.", lizenz: str = "apache-2.0", bf16: bool = False,
                      metadaten: dict[str, Any] | None = None) -> Path:
    """GGUF `qwen35moe` (dicht, ohne `num_experts` in `tc`: `qwen35` mit ffn_gate/up/down) aus Probegewichten wie der llama.cpp-Konverter: Normen + 1, ssm_a = -exp(A_log), conv1d ohne Mittelachse,
    shared_expert_gate flach, V-Köpfe von k * wdh + r nach r * nk + k, Experten je Rolle getrennt; Matrizen als Q8_0, Rest F32.
    `bf16`: wie `convert_hf_to_gguf --outtype bf16` -- Matrizen (auch ssm_alpha/ssm_beta) als BF16-Bits der Quelle, 1D-Tensoren,
    Normen, ffn_gate_inp(_shexp) und ssm_conv1d als F32. `metadaten` ergänzt bzw. ersetzt Schlüssel."""
    nk, nv, dk, dv = (tc[x] for x in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
    wdh = nv // nk
    gguf_kopf = [(i % nk) * wdh + i // nk for i in range(nv)]          # GGUF-Kopf i <- Kopf der Bauart
    dicht = "num_experts" not in tc

    def f32(x: torch.Tensor) -> tuple[np.ndarray, int]:
        return x.float().numpy().astype(np.float32), 0

    def q8(x: torch.Tensor) -> tuple[np.ndarray, int, tuple[int, ...]]:
        if bf16:
            return bits(x.to(torch.bfloat16)), 30, tuple(x.shape)
        return q8_0(x.float().numpy()), 8, tuple(x.shape)

    def matrix_klein(x: torch.Tensor) -> tuple:
        return q8(x) if bf16 else f32(x)

    def v_erste(x: torch.Tensor, block: int) -> torch.Tensor:
        return x.reshape(nv, block, *x.shape[1:])[gguf_kopf].reshape(x.shape)

    def v_qkv(x: torch.Tensor) -> torch.Tensor:
        a = 2 * nk * dk
        return torch.cat([x[:a], v_erste(x[a:], dv)])

    ten: dict[str, tuple] = {"token_embd.weight": q8(w[praefix + "embed_tokens.weight"]), "output.weight": q8(w["lm_head.weight"]),
                             "output_norm.weight": f32(w[praefix + "norm.weight"].float() + 1)}
    for s, art in enumerate(tc["layer_types"]):
        v, b = f"{praefix}layers.{s}.", f"blk.{s}."
        ten[b + "attn_norm.weight"] = f32(w[v + "input_layernorm.weight"].float() + 1)
        ten[b + "post_attention_norm.weight"] = f32(w[v + "post_attention_layernorm.weight"].float() + 1)
        if dicht:
            for r in ("gate", "up", "down"):
                ten[b + f"ffn_{r}.weight"] = q8(w[v + f"mlp.{r}_proj.weight"])
        else:
            ten[b + "ffn_gate_inp.weight"] = f32(w[v + "mlp.gate.weight"])
            for r in ("gate", "up", "down"):
                ten[b + f"ffn_{r}_shexp.weight"] = q8(w[v + f"mlp.shared_expert.{r}_proj.weight"])
            ten[b + "ffn_gate_inp_shexp.weight"] = f32(w[v + "mlp.shared_expert_gate.weight"].reshape(-1))
        if art == "linear_attention":
            la = v + "linear_attn."
            ten[b + "attn_qkv.weight"] = q8(v_qkv(w[la + "in_proj_qkv.weight"]))
            ten[b + "attn_gate.weight"] = q8(v_erste(w[la + "in_proj_z.weight"], dv))
            ten[b + "ssm_beta.weight"] = matrix_klein(v_erste(w[la + "in_proj_b.weight"], 1))
            ten[b + "ssm_alpha.weight"] = matrix_klein(v_erste(w[la + "in_proj_a.weight"], 1))
            ten[b + "ssm_conv1d.weight"] = f32(v_qkv(w[la + "conv1d.weight"].squeeze(1)))
            ten[b + "ssm_dt.bias"] = f32(v_erste(w[la + "dt_bias"], 1))
            ten[b + "ssm_a"] = f32(v_erste(-torch.exp(w[la + "A_log"].float()), 1))
            ten[b + "ssm_norm.weight"] = f32(w[la + "norm.weight"])
            o = w[la + "out_proj.weight"]
            ten[b + "ssm_out.weight"] = q8(o.reshape(o.shape[0], nv, dv)[:, gguf_kopf].reshape(o.shape))
        else:
            sa = v + "self_attn."
            for h, g in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                ten[b + g + ".weight"] = q8(w[sa + h + ".weight"])
            ten[b + "attn_q_norm.weight"] = f32(w[sa + "q_norm.weight"].float() + 1)
            ten[b + "attn_k_norm.weight"] = f32(w[sa + "k_norm.weight"].float() + 1)
        if not dicht:
            gu, dn, i = w[v + "mlp.experts.gate_up_proj"], w[v + "mlp.experts.down_proj"], tc["moe_intermediate_size"]
            ten[b + "ffn_gate_exps.weight"] = q8(gu[:, :i])
            ten[b + "ffn_up_exps.weight"] = q8(gu[:, i:])
            ten[b + "ffn_down_exps.weight"] = q8(dn)
    return gguf_schreiben(pfad, ten, arch="qwen35" if dicht else "qwen35moe", lizenz=lizenz, tokens=tokens,
                          metadaten={**gguf_metadaten(tc), "tokenizer.ggml.merges": [], **(metadaten or {})})


__all__ = ["MOE_SCHLUESSEL", "SONDER", "VORLAGE", "bauen", "bits", "gewichte", "gewichte_dicht", "gguf_aus_gewichte", "gguf_metadaten", "gguf_schreiben", "q8_0",
           "safetensors_schreiben", "text_konfiguration", "tokenizer_json"]
