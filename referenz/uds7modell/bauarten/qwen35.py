"""Bauart `qwen3_5` (Qwen3.5/3.8 dicht, Sprachteil; GGUF `general.architecture` qwen35).

Damit nehmen Lader und Konverter neben Qwen3.5/3.6-MoE auch die dichten Qwen-Modelle (Qwen3.5, Qwen3.8) an. Gleicher Mischer wie
`qwen3_5_moe` (Gated DeltaNet und Gated Attention nach `layer_types`, Normen 1 + w), aber je Schicht ein dichtes SwiGLU-MLP
(`mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`; GGUF `ffn_gate`, `ffn_up`, `ffn_down`) statt Router und Experten. Keine
Expertenablage, kein Pager: alle Tensoren liegen in den Tensorarchiven.

Gerechnet wird nur der Sprachteil: Bildteil (`model.visual.*`; bei GGUF eine eigene mmproj-Datei) und MTP-Teil (`mtp.*`; bei GGUF
die nextn-Schicht(en) `blk.<s>.*` ab `block_count - nextn_predict_layers`, erkennbar an `blk.<s>.nextn.*`) werden nur abgelegt und
zählen nicht zu `parameter_aktiv` (Kopfprobe qwen3.8:27b am 12.12.2026: `block_count` 65 mit `nextn_predict_layers` 1, also 64
gerechnete Schichten). Ohne `output.weight` (gebundene Einbettung, etwa qwen3.5:2b) rechnet der Kopf mit der Einbettung.

GGUF-Umrechnungen wie `qwen3_5_moe` (Normen als 1 + w, `ssm_a` = -exp(A_log), V-Köpfe des DeltaNet umgeordnet); sie werden von
dort übernommen, nicht nachgebaut."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from uds7modell.bauarten import qwen35moe as _moe
from uds7modell.bauarten.qwen35moe import KOPF_BLOCK, MISCHER_TENSOREN, PRAEFIXE, Aufmerksamkeit, DeltaNet, linear, norm_null, praefix
from uds7modell.bauarten.qwen35moe import gguf_umrechnen_bloecke as _bloecke
from uds7modell.fehler import BauartFehler
from uds7modell.torch_spaet import spaet

#: torch erst beim ersten Gebrauch: der Konverter und der Rechenweg ggml brauchen von dieser Bauart nur Namen, Abbildung und Zählung
torch = spaet(globals(), "torch")
F = spaet(globals(), "F", "torch.nn.functional")

FAMILIE = "qwen3_5"
GGUF_FAMILIE = "qwen35"
#: dichte Bauart: keine Expertenablage; `konverter._zaehlung` zählt dann `parameter_aktiv` = gerechnete Parameter
DICHT = True
_G = GGUF_FAMILIE + "."
#: Schritt der Abbildung: der GGUF-Tensor darf fehlen (gebundene Einbettung ohne `output.weight`)
OPTIONAL = "optional"


def _tc(cfg: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) else cfg


def ist_gguf(namen: Any) -> bool:
    return _moe.ist_gguf(namen)


def nextn_schichten(namen: Sequence[str] | set[str]) -> set[int]:
    """GGUF-Schichten mit nextn-/MTP-Tensoren (`blk.<s>.nextn.*`): die ganze Schicht gehört zum MTP-Teil."""
    aus: set[int] = set()
    for n in namen:
        teile = str(n).split(".")
        if len(teile) > 3 and teile[0] == "blk" and teile[1].isdecimal() and teile[2] == "nextn":
            aus.add(int(teile[1]))
    return aus


def gerechnet(namen: Sequence[str] | set[str]) -> list[str]:
    """Die Tensoren, die `Modell` rechnet. GGUF: `blk.*` ohne die nextn-Schichten, Einbettung, Kopf, Endnorm. safetensors:
    Sprachteil (Präfix) und `lm_head.weight`; `mtp.*` und `model.visual.*` nicht."""
    if ist_gguf(namen):
        mtp = nextn_schichten(namen)
        return [n for n in namen if str(n).startswith(("token_embd.", "output.", "output_norm."))
                or (str(n).startswith("blk.") and int(str(n).split(".")[1]) not in mtp)]
    p = praefix(namen)
    return [n for n in namen if str(n).startswith(p) or n == "lm_head.weight"]


def experten_regel(konfiguration: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Dicht: keine Expertentensoren. Ein MoE-Tensor in der Quelle ist ein Fehler (falsche Bauart im Kopf)."""
    moe = sorted(n for n in tensoren if "_exps." in str(n) or ".mlp.experts." in str(n) or str(n).endswith("ffn_gate_inp.weight"))
    if moe:
        raise BauartFehler(f"{FAMILIE}: dichte Bauart, aber Experten-/Routertensoren in der Quelle ({moe[0]})")
    return {}


# --- GGUF (llama.cpp qwen35) ------------------------------------------------------------------------------------------------------


def _md(md: dict[str, Any], k: str) -> Any:
    if _G + k not in md:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: Metadatum {_G + k} fehlt")
    return md[_G + k]


def _kv_koepfe(wert: Any) -> int:
    """`attention.head_count_kv` als Zahl; Ollama legt eine Liste je Schicht ab (0 = Schicht ohne Aufmerksamkeit)."""
    if isinstance(wert, list):
        werte = {int(x) for x in wert if int(x)}
        if len(werte) != 1:
            raise BauartFehler(f"GGUF {GGUF_FAMILIE}: head_count_kv je Schicht uneinheitlich {sorted(werte)}")
        return werte.pop()
    return int(wert)


def gguf_konfiguration(md: dict[str, Any], vokabel: int) -> dict[str, Any]:
    """text_config aus den GGUF-Metadaten; `num_hidden_layers` = `block_count - nextn_predict_layers` (gerechnete Schichten)."""
    try:
        n = int(_md(md, "block_count")) - int(md.get(_G + "nextn_predict_layers") or 0)
        intervall, hd, rang = int(_md(md, "full_attention_interval")), int(_md(md, "attention.key_length")), int(_md(md, "ssm.time_step_rank"))
        if n < 1:
            raise ValueError(f"{n} gerechnete Schichten")
        tc = {"model_type": "qwen3_5_text", "num_hidden_layers": n, "hidden_size": int(_md(md, "embedding_length")),
              "intermediate_size": int(_md(md, "feed_forward_length")),
              "num_attention_heads": int(_md(md, "attention.head_count")),
              "num_key_value_heads": _kv_koepfe(_md(md, "attention.head_count_kv")),
              "head_dim": hd, "linear_num_key_heads": int(_md(md, "ssm.group_count")), "linear_num_value_heads": rang,
              "linear_key_head_dim": int(_md(md, "ssm.state_size")), "linear_value_head_dim": int(_md(md, "ssm.inner_size")) // rang,
              "linear_conv_kernel_dim": int(_md(md, "ssm.conv_kernel")), "vocab_size": int(vokabel),
              "rms_norm_eps": float(_md(md, "attention.layer_norm_rms_epsilon")),
              "rope_parameters": {"rope_theta": float(_md(md, "rope.freq_base")),
                                  "partial_rotary_factor": int(_md(md, "rope.dimension_count")) / hd,
                                  "mrope_section": [int(x) for x in (md.get(_G + "rope.dimension_sections") or [])][:3]},
              "layer_types": ["full_attention" if (i + 1) % intervall == 0 else "linear_attention" for i in range(n)],
              "bos_token_id": md.get("tokenizer.ggml.bos_token_id"), "eos_token_id": md.get("tokenizer.ggml.eos_token_id")}
    except (TypeError, ValueError, ZeroDivisionError) as f:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: Metadaten unbrauchbar ({f})") from None
    return {"model_type": FAMILIE, "text_config": tc, "quelle": "GGUF-Metadaten"}


def gguf_abbildung(tc: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Name dieser Bauart -> (GGUF-Name, Umrechnung): Mischer, Normen, Einbettung wie `qwen3_5_moe`, dazu das dichte MLP; der Kopf
    `lm_head.weight` ist optional (gebundene Einbettung)."""
    m = {k: v for k, v in _moe.gguf_abbildung(tc).items() if ".mlp." not in k}
    m["lm_head.weight"] = ("output.weight", OPTIONAL)
    p = PRAEFIXE[0]
    for s in range(len(_tc(tc)["layer_types"])):
        for r in ("gate", "up", "down"):
            m[f"{p}layers.{s}.mlp.{r}_proj.weight"] = (f"blk.{s}.ffn_{r}.weight", "")
    return m


def _ohne_optional(umrechnung: str) -> str:
    return " ".join(s for s in umrechnung.split() if s != OPTIONAL)


def gguf_umrechnen(umrechnung: str, w: Any, konfiguration: dict[str, Any]) -> Any:
    return _moe.gguf_umrechnen(_ohne_optional(umrechnung), w, konfiguration)


def gguf_umrechnen_bloecke(umrechnung: str, roh: Any, werte_je_block: int, bytes_je_block: int, konfiguration: dict[str, Any]) -> Any:
    return _bloecke(_ohne_optional(umrechnung), roh, werte_je_block, bytes_je_block, konfiguration)


# --- Netz -------------------------------------------------------------------------------------------------------------------------


class Modell:
    """Das Netz: Gewichte aus einer Quelle mit `konfiguration`, `namen`, `hat(name)`, `tensor(name)` (kein `experten`)."""

    familie = FAMILIE

    def __init__(self, gewichte: Any, *, geraet: Any = "cpu", rechnen: Any = None) -> None:
        self.g = gewichte
        self.geraet = torch.device(geraet)
        self.dicht = getattr(gewichte, "dicht_linear", None)
        self.rechnen = torch.float32 if rechnen is None else rechnen
        tc = _tc(gewichte.konfiguration)
        try:
            self.arten = [str(a) for a in tc["layer_types"]]
            self.n = int(tc["num_hidden_layers"])
            self.vokabel, self.d = int(tc["vocab_size"]), int(tc["hidden_size"])
            self.zwischen = int(tc["intermediate_size"])
            self.eps = float(tc.get("rms_norm_eps", 1e-6))
        except (KeyError, TypeError, ValueError) as f:
            raise BauartFehler(f"{FAMILIE}: config.json unvollständig ({f})") from None
        if len(self.arten) < self.n or set(self.arten[:self.n]) - set(MISCHER_TENSOREN):
            raise BauartFehler(f"{FAMILIE}: layer_types {sorted(set(self.arten))} passt nicht zu {self.n} Schichten")
        self.arten = self.arten[:self.n]
        p = self.praefix = praefix(gewichte.namen)
        self.emb = self._t(p + "embed_tokens.weight")
        self.kopf = self._t("lm_head.weight") if gewichte.hat("lm_head.weight") else self.emb
        self.ln_f = self._t(p + "norm.weight")
        if tuple(self.emb.shape) != (self.vokabel, self.d):
            raise BauartFehler(f"embed_tokens {tuple(self.emb.shape)} passt nicht zu {self.vokabel} x {self.d}")
        self.schichten: list[dict[str, Any]] = []
        for s, art in enumerate(self.arten):
            vor = f"{p}layers.{s}."
            mvor = vor + ("linear_attn." if art == "linear_attention" else "self_attn.")
            t = {n: self._t(mvor + n) for n in MISCHER_TENSOREN[art]}
            mlp = [self._t(vor + f"mlp.{r}_proj.weight") for r in ("gate", "up", "down")]
            if tuple(mlp[0].shape) != (self.zwischen, self.d) or tuple(mlp[2].shape) != (self.d, self.zwischen):
                raise BauartFehler(f"Schicht {s}: MLP {tuple(mlp[0].shape)}/{tuple(mlp[2].shape)} passt nicht zu {self.zwischen} x {self.d}")
            self.schichten.append({"art": art, "mischer": (DeltaNet if art == "linear_attention" else Aufmerksamkeit)(t, tc),
                                   "ln1": self._t(vor + "input_layernorm.weight"),
                                   "ln2": self._t(vor + "post_attention_layernorm.weight"), "mlp": mlp})
        self.dicht_setzen(self.dicht)

    def dicht_setzen(self, dicht: Any) -> None:
        self.dicht = dicht
        for sch in self.schichten:
            sch["mischer"].dicht = dicht

    def _t(self, name: str) -> Any:
        if not self.g.hat(name):
            raise BauartFehler(f"{FAMILIE}: Tensor {name} fehlt im Modell")
        return self.g.tensor(name).to(self.geraet)

    def neuer_zustand(self) -> list[dict[str, Any]]:
        return [{} for _ in range(self.n)]

    def _mlp(self, x: Any, sch: dict[str, Any]) -> Any:
        g, u, d = sch["mlp"]
        return linear(F.silu(linear(x, g, self.dicht)) * linear(x, u, self.dicht), d, self.dicht)

    def vorwaerts(self, ids: Sequence[int], zustand: list[dict[str, Any]] | None = None, *, alle: bool = False) -> Any:
        """Logits (float32) der neuen Stellen `ids` hinter dem Zustand (None: neuer Zustand); `alle` = jede Stelle [t, V], sonst nur
        die letzte [1, V]."""
        if zustand is None:
            zustand = self.neuer_zustand()
        idx = torch.tensor([int(i) for i in ids], dtype=torch.long, device=self.geraet)
        if idx.numel() == 0 or int(idx.min()) < 0 or int(idx.max()) >= self.vokabel:
            raise BauartFehler(f"Token außerhalb 0..{self.vokabel - 1} oder leer")
        with torch.no_grad():
            zeilen = getattr(self.emb, "zeilen_entpacken", None)
            x = (zeilen(idx) if zeilen is not None else F.embedding(idx, self.emb)).to(self.rechnen).unsqueeze(0)
            for s, sch in enumerate(self.schichten):
                x = x + sch["mischer"](norm_null(x, sch["ln1"], self.eps), zustand[s])
                x = x + self._mlp(norm_null(x[0], sch["ln2"], self.eps), sch).unsqueeze(0)
            h = norm_null(x[0] if alle else x[0, -1:], self.ln_f, self.eps)
            y = self.dicht(h, self.kopf) if self.dicht is not None else None
            if y is not None:
                return y.float()
            return torch.cat([F.linear(h, self.kopf[a:a + KOPF_BLOCK].to(h.dtype)).float()
                              for a in range(0, self.vokabel, KOPF_BLOCK)], dim=-1)


__all__ = ["DICHT", "FAMILIE", "GGUF_FAMILIE", "Modell", "experten_regel", "gerechnet", "gguf_abbildung", "gguf_konfiguration",
           "gguf_umrechnen", "gguf_umrechnen_bloecke", "ist_gguf", "nextn_schichten"]
