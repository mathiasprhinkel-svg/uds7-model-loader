"""Bauart `qwen3_5_moe` (Qwen3.5/3.6-MoE, Sprachteil): eigene Vorwärtsrechnung mit Zustand fürs Erzeugen.

Aufbau (config.json, text_config): je Schicht x + Mischer(norm(x)) und x + MoE(norm(x)). Mischer nach `layer_types`:
`linear_attention` = Gated DeltaNet (Tiefenfaltung, gegatete Deltaregel, gegatete RMSNorm), `full_attention` = Gated Attention
(Q mit Tor, Q/K-Norm, partielles RoPE, GQA). Normen der Form (1 + w) ("zero centered"), nur die gegatete Norm des DeltaNet
nutzt w direkt. MoE: Router Softmax über alle Experten, top-k, neu normiert; Experten SwiGLU aus `gate_up_proj` [E, 2I, D]
(gate = erste I Zeilen) und `down_proj` [E, D, I]; geteilter Experte mit Sigmoid-Tor. Bild- und MTP-Teil der Quelle werden
nicht gerechnet. Rechnung in `rechnen` (Vorgabe float32) auf den BF16-Werten. Dichte Schichten über `Modell._lin`: bietet die
Gewichtsquelle `dicht_linear` (Quant-Kern), rechnet der Kern auf den Gewichten, wie sie liegen; sonst torch mit
Umwandlung in die Rechenart. Liegen dichte Gewichte als Blöcke vor (Lader, `dicht_als='bloecke'`), rechnet `dicht_linear`
auf den Blöcken; die Einbettung entpackt dann nur die Zeilen der Token (`zeilen_entpacken`).

GGUF-Fassung (llama.cpp, `general.architecture` qwen35moe, auch quantisiert): dieselbe Rechnung; `gguf_konfiguration` bildet die
text_config aus den Metadaten, `gguf_abbildung` die Namen, `gguf_umrechnen` macht die Umrechnungen des llama.cpp-Konverters
rückgängig -- Normen als 1 + w gespeichert, `ssm_a` = -exp(A_log), Formen von conv1d und shared_expert_gate, und die V-Köpfe des
DeltaNet: llama.cpp legt Kopf r * nk + k ab, was hier Kopf k * (nv / nk) + r ist (für Qwen3.6-35B-A3B gegen die BF16-Quelle
geprüft: Normen und `dt_bias` bitgleich, übrige Tensoren im Rahmen der Quantisierung).

Eigene Fassung des Moduls (keine Abhängigkeit vom ZENITH-Kern); geprüft gegen transformers
`Qwen3_5MoeForCausalLM` (Tests, Toleranz) und gegen die Kernreferenz (`qwen_mischer`, nur im Kern-Test)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from uds7modell.fehler import BauartFehler
from uds7modell.torch_spaet import spaet

#: torch erst beim ersten Gebrauch: der Konverter und der Rechenweg ggml brauchen von dieser Bauart nur Namen, Abbildung und Zählung
torch = spaet(globals(), "torch")
F = spaet(globals(), "F", "torch.nn.functional")

FAMILIE = "qwen3_5_moe"
PRAEFIXE = ("model.language_model.", "model.")
ZERLEGUNG = "gate = gate_up_proj[j, :I], up = gate_up_proj[j, I:], down = down_proj[j]"
MISCHER_TENSOREN = {
    "linear_attention": ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight",
                         "dt_bias", "A_log", "norm.weight", "out_proj.weight"),
    "full_attention": ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight")}
ABSCHNITT = 64
#: Kopf in Zeilenblöcken (Vokabel 248.320: sonst 2 GB float32 je Aufruf)
KOPF_BLOCK = 16384


def gerechnet(namen: Sequence[str] | set[str]) -> list[str]:
    """Die Tensoren, die `Modell` rechnet: Sprachteil (Präfix) und Kopf `lm_head.weight`; Bild- und MTP-Teil nur abgelegt. GGUF: die
    Schichten `blk.*`, Einbettung, Kopf und Endnorm (der Bildteil liegt bei GGUF in einer eigenen Datei)."""
    if ist_gguf(namen):
        return [n for n in namen if str(n).startswith(("blk.", "token_embd.", "output.", "output_norm."))]
    p = praefix(namen)
    return [n for n in namen if str(n).startswith(p) or n == "lm_head.weight"]


def _tc(cfg: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) else cfg


def praefix(namen: Sequence[str] | set[str]) -> str:
    for p in PRAEFIXE:
        if any(str(n).startswith(p + "layers.") for n in namen):
            return p
    raise BauartFehler("keine Sprachschichten (model.language_model.layers.* oder model.layers.*)")


def experten_regel(konfiguration: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Je Schicht die Expertentensoren (Name, Zahl, Breite I, Breite D); `tensoren`: Name -> Eintrag mit `dtype`, `form`. GGUF:
    getrennte Rollen `gate`, `up`, `down` (`blk.<s>.ffn_*_exps.weight`, BF16 oder blockquantisiert)."""
    if ist_gguf(tensoren):
        return _experten_regel_gguf(konfiguration, tensoren)
    tc = _tc(konfiguration)
    try:
        n, e, b, d = (int(tc[k]) for k in ("num_hidden_layers", "num_experts", "moe_intermediate_size", "hidden_size"))
    except (KeyError, TypeError, ValueError) as f:
        raise BauartFehler(f"config.json: qwen3_5_moe unvollständig ({f})") from None
    p = praefix(set(tensoren))
    aus: dict[int, dict[str, Any]] = {}
    for s in range(n):
        gu, dn = f"{p}layers.{s}.mlp.experts.gate_up_proj", f"{p}layers.{s}.mlp.experts.down_proj"
        for name, form in ((gu, (e, 2 * b, d)), (dn, (e, d, b))):
            t = tensoren.get(name)
            if t is None:
                raise BauartFehler(f"Schicht {s}: {name} fehlt")
            if tuple(t.form) != form or t.dtype != "BF16":
                raise BauartFehler(f"{name}: {t.dtype} {tuple(t.form)} statt BF16 {form}")
        aus[s] = {"gate_up": gu, "down": dn, "n": e, "breite": b, "d": d}
    return aus


def zerlegen(gate_up: Any, down: Any, j: int, breite: int) -> tuple[Any, Any, Any]:
    """gate, up, down des Experten j aus den Quelltensoren (Zeilen der ersten Achse)."""
    return gate_up[j, :breite], gate_up[j, breite:], down[j]


# --- GGUF (llama.cpp qwen35moe) ---------------------------------------------------------------------------------------------------

GGUF_FAMILIE = "qwen35moe"
GGUF_ROLLEN = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}
GGUF_ZERLEGUNG = "gate = ffn_gate_exps[j], up = ffn_up_exps[j], down = ffn_down_exps[j] (Blöcke der Zeilen von Experte j)"
_G = GGUF_FAMILIE + "."


def ist_gguf(namen: Any) -> bool:
    return "token_embd.weight" in namen or any(str(n).startswith("blk.") for n in namen)


def _md(md: dict[str, Any], k: str) -> Any:
    if _G + k not in md:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: Metadatum {_G + k} fehlt")
    return md[_G + k]


def _experten_regel_gguf(md: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
    try:
        n, e, b, d = (int(_md(md, k)) for k in ("block_count", "expert_count", "expert_feed_forward_length", "embedding_length"))
    except (TypeError, ValueError) as f:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: Metadaten unvollständig ({f})") from None
    # MTP-Draft (convert_hf_to_gguf --mtp): nur die NextN-Schicht(en) am Ende, die Rumpfschichten fehlen ganz. Eine Schicht ohne
    # jeden blk.<s>.-Tensor wird dann übergangen; eine teilweise vorhandene Schicht bleibt ein Fehler
    nextn = int(md.get(_G + "nextn_predict_layers") or 0)
    belegt = {int(str(t).split(".")[1]) for t in tensoren if str(t).startswith("blk.") and str(t).split(".")[1].isdecimal()}
    aus: dict[int, dict[str, Any]] = {}
    for s in range(n):
        if nextn > 0 and s < n - nextn and s not in belegt:
            continue
        namen = {r: f"blk.{s}.{g}.weight" for r, g in GGUF_ROLLEN.items()}
        for r, name in namen.items():
            t = tensoren.get(name)
            if t is None:
                raise BauartFehler(f"Schicht {s}: {name} fehlt")
            form = (e, d, b) if r == "down" else (e, b, d)
            if tuple(t.form) != form:
                raise BauartFehler(f"{name}: Form {tuple(t.form)} statt {form}")
        aus[s] = {**namen, "n": e, "breite": b, "d": d, "art": "gguf"}
    return aus


def gguf_konfiguration(md: dict[str, Any], vokabel: int) -> dict[str, Any]:
    """text_config dieser Bauart aus den GGUF-Metadaten (`vokabel` aus der Form der Einbettung)."""
    try:
        n, intervall = int(_md(md, "block_count")), int(_md(md, "full_attention_interval"))
        hd, rang = int(_md(md, "attention.key_length")), int(_md(md, "ssm.time_step_rank"))
        tc = {"model_type": "qwen3_5_moe_text", "num_hidden_layers": n, "hidden_size": int(_md(md, "embedding_length")),
              "num_attention_heads": int(_md(md, "attention.head_count")), "num_key_value_heads": int(_md(md, "attention.head_count_kv")),
              "head_dim": hd, "linear_num_key_heads": int(_md(md, "ssm.group_count")), "linear_num_value_heads": rang,
              "linear_key_head_dim": int(_md(md, "ssm.state_size")), "linear_value_head_dim": int(_md(md, "ssm.inner_size")) // rang,
              "linear_conv_kernel_dim": int(_md(md, "ssm.conv_kernel")), "num_experts": int(_md(md, "expert_count")),
              "num_experts_per_tok": int(_md(md, "expert_used_count")),
              "moe_intermediate_size": int(_md(md, "expert_feed_forward_length")),
              "shared_expert_intermediate_size": int(_md(md, "expert_shared_feed_forward_length")), "vocab_size": int(vokabel),
              "rms_norm_eps": float(_md(md, "attention.layer_norm_rms_epsilon")),
              "rope_parameters": {"rope_theta": float(_md(md, "rope.freq_base")),
                                  "partial_rotary_factor": int(_md(md, "rope.dimension_count")) / hd,
                                  "mrope_section": [int(x) for x in (md.get(_G + "rope.dimension_sections") or [])][:3]},
              "layer_types": ["full_attention" if (i + 1) % intervall == 0 else "linear_attention" for i in range(n)],
              "bos_token_id": md.get("tokenizer.ggml.bos_token_id"), "eos_token_id": md.get("tokenizer.ggml.eos_token_id")}
    except (TypeError, ValueError, ZeroDivisionError) as f:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: Metadaten unbrauchbar ({f})") from None
    return {"model_type": "qwen3_5_moe", "text_config": tc, "quelle": "GGUF-Metadaten"}


def gguf_abbildung(tc: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Name dieser Bauart -> (GGUF-Name, Umrechnung) für alle gerechneten Tensoren außer den Experten."""
    tc = _tc(tc)
    p = PRAEFIXE[0]
    m = {p + "embed_tokens.weight": ("token_embd.weight", ""), "lm_head.weight": ("output.weight", ""),
         p + "norm.weight": ("output_norm.weight", "minus_eins")}
    for s, art in enumerate(tc["layer_types"]):
        v, b = f"{p}layers.{s}.", f"blk.{s}."
        m[v + "input_layernorm.weight"] = (b + "attn_norm.weight", "minus_eins")
        m[v + "post_attention_layernorm.weight"] = (b + "post_attention_norm.weight", "minus_eins")
        m[v + "mlp.gate.weight"] = (b + "ffn_gate_inp.weight", "")
        for r in ("gate", "up", "down"):
            m[v + f"mlp.shared_expert.{r}_proj.weight"] = (b + f"ffn_{r}_shexp.weight", "")
        m[v + "mlp.shared_expert_gate.weight"] = (b + "ffn_gate_inp_shexp.weight", "zeile")
        if art == "linear_attention":
            for h, g, u in (("in_proj_qkv.weight", "attn_qkv.weight", "v_qkv"), ("in_proj_z.weight", "attn_gate.weight", "v_zeilen"),
                            ("in_proj_b.weight", "ssm_beta.weight", "v_koepfe"), ("in_proj_a.weight", "ssm_alpha.weight", "v_koepfe"),
                            ("conv1d.weight", "ssm_conv1d.weight", "v_qkv kanal"), ("dt_bias", "ssm_dt.bias", "v_koepfe"),
                            ("A_log", "ssm_a", "v_koepfe log_minus"), ("norm.weight", "ssm_norm.weight", ""),
                            ("out_proj.weight", "ssm_out.weight", "v_spalten")):
                m[v + "linear_attn." + h] = (b + g, u)
        else:
            for h, g, u in (("q_proj.weight", "attn_q.weight", ""), ("k_proj.weight", "attn_k.weight", ""),
                            ("v_proj.weight", "attn_v.weight", ""), ("o_proj.weight", "attn_output.weight", ""),
                            ("q_norm.weight", "attn_q_norm.weight", "minus_eins"), ("k_norm.weight", "attn_k_norm.weight", "minus_eins")):
                m[v + "self_attn." + h] = (b + g, u)
    return m


def _v_reihenfolge(tc: dict[str, Any], geraet: Any) -> Any:
    """Index je V-Kopf dieser Bauart (k * wdh + r) auf den GGUF-Kopf (r * nk + k)."""
    nk, nv = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"])
    wdh = nv // nk
    return torch.tensor([(j % wdh) * nk + j // wdh for j in range(nv)], dtype=torch.long, device=geraet)


def gguf_umrechnen(umrechnung: str, w: Any, konfiguration: dict[str, Any]) -> Any:
    """GGUF-Werte (Form der GGUF-Werte, float) -> Werte und Form dieser Bauart. Schritte (Leerzeichen getrennt, in dieser Folge):
    `minus_eins` (Normen), `zeile` ([D] -> [1, D]), `v_koepfe` (erste Achse = V-Köpfe), `v_zeilen` (erste Achse = V-Köpfe zu dv
    Zeilen), `v_qkv` (V-Teil hinter 2 * nk * dk Zeilen), `v_spalten` (letzte Achse = V-Köpfe zu dv Spalten), `kanal` ([C, K] ->
    [C, 1, K]), `log_minus` (A_log = log(-ssm_a))."""
    tc = _tc(konfiguration)
    for schritt in umrechnung.split():
        if schritt == "minus_eins":
            w = w - 1.0
        elif schritt == "zeile":
            w = w.reshape(1, -1)
        elif schritt == "kanal":
            w = w.unsqueeze(1)
        elif schritt == "log_minus":
            w = torch.log(-w)
        elif schritt in ("v_koepfe", "v_zeilen", "v_qkv", "v_spalten"):
            nv, dv = int(tc["linear_num_value_heads"]), int(tc["linear_value_head_dim"])
            ix = _v_reihenfolge(tc, w.device)
            if schritt == "v_koepfe":
                w = w.reshape(nv, -1)[ix].reshape(w.shape)
            elif schritt == "v_zeilen":
                w = w.reshape(nv, dv, -1)[ix].reshape(w.shape)
            elif schritt == "v_qkv":
                a = 2 * int(tc["linear_num_key_heads"]) * int(tc["linear_key_head_dim"])
                w = torch.cat([w[:a], w[a:].reshape(nv, dv, -1)[ix].reshape(w[a:].shape)])
            else:
                w = w.reshape(w.shape[0], nv, dv)[:, ix].reshape(w.shape)
        else:
            raise BauartFehler(f"GGUF-Umrechnung {schritt!r} unbekannt")
    return w


def gguf_umrechnen_bloecke(umrechnung: str, roh: Any, werte_je_block: int, bytes_je_block: int, konfiguration: dict[str, Any]) -> Any:
    """Wie `gguf_umrechnen`, aber auf den Blöcken einer blockquantisierten Matrix: `roh` uint8 [Zeilen, Zeilenbytes],
    Blöcke je Zeile hintereinander (wie in der GGUF). Nur Umordnungen gehen ohne Entpacken: ganze Zeilen (`v_koepfe`, `v_zeilen`,
    `v_qkv`) und Spaltengruppen zu dv Werten (`v_spalten`, wenn dv ein Vielfaches der Werte je Block ist). Liefert die umgeordneten
    Blöcke (zusammenhängend) oder None, wenn ein Schritt die Werte selbst ändert (`minus_eins`, `log_minus`), die Form ändert
    (`zeile`, `kanal`) oder die Spaltengruppe einen Block teilt -- dann entpackt der Aufrufer wie bisher. Entpackt ergeben die Blöcke
    dieselben Werte wie `gguf_umrechnen` auf den entpackten Werten (Umordnung und Entpacken vertauschen)."""
    tc = _tc(konfiguration)
    if roh.dim() != 2:
        return None
    for schritt in umrechnung.split():
        if schritt not in ("v_koepfe", "v_zeilen", "v_qkv", "v_spalten"):
            return None
        nv, dv = int(tc["linear_num_value_heads"]), int(tc["linear_value_head_dim"])
        ix = _v_reihenfolge(tc, roh.device)
        if schritt == "v_koepfe":
            roh = roh.reshape(nv, -1)[ix].reshape(roh.shape)
        elif schritt == "v_zeilen":
            roh = roh.reshape(nv, dv, -1)[ix].reshape(roh.shape)
        elif schritt == "v_qkv":
            a = 2 * int(tc["linear_num_key_heads"]) * int(tc["linear_key_head_dim"])
            roh = torch.cat([roh[:a], roh[a:].reshape(nv, dv, -1)[ix].reshape(roh[a:].shape)])
        else:
            if dv % int(werte_je_block) or int(roh.shape[1]) != nv * dv // int(werte_je_block) * int(bytes_je_block):
                return None
            roh = roh.reshape(roh.shape[0], nv, -1)[:, ix].reshape(roh.shape)
    return roh.contiguous()


# --- Rechenbausteine -------------------------------------------------------------------------------------------------------------


def linear(x: Any, w: Any, dicht: Any = None) -> Any:
    """x W^T: über `dicht` (Gewichtsquelle `dicht_linear`), wenn es den Fall rechnet, sonst torch mit W in der Art von x."""
    y = dicht(x, w) if dicht is not None else None
    return F.linear(x, w.to(x.dtype)) if y is None else y


def norm_null(x: Any, w: Any, eps: float) -> Any:
    """RMSNorm (1 + w) in float32, Ergebnis im dtype von x."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * (1.0 + w.float())).to(x.dtype)


def _l2(x: Any, eps: float = 1e-6) -> Any:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def deltaregel(q: Any, k: Any, v: Any, g: Any, beta: Any, s: Any | None) -> tuple[Any, Any]:
    """Gegatete Deltaregel in Abschnitten zu ABSCHNITT Stellen, float32. q, k [B, T, H, dk], v [B, T, H, dv], g (log-Abklingen) und
    beta [B, T, H], s [B, H, dk, dv] Zustand davor (None = 0). Liefert (o [B, T, H, dv], s danach). q, k werden L2-normiert, q mit
    1/sqrt(dk) skaliert. Je Abschnitt mit kumuliertem Abklingen G: T = I + strikt_unten((beta k) k^T * L), U = T^-1 (beta v),
    W = T^-1 (beta k e^G), V' = U - W S, O = (q e^G) S + ((q k^T) * L) V', S <- e^{G_C} S + (k e^{G_C - G})^T V'."""
    b, t, h, dk = k.shape
    dv = v.shape[-1]
    q, k, v = (x.transpose(1, 2).float() for x in (q, k, v))
    g, beta = (x.transpose(1, 2).float() for x in (g, beta))
    q = _l2(q) * dk ** -0.5
    k = _l2(k)
    rest = (-t) % ABSCHNITT
    if rest:
        q, k, v = (F.pad(x, (0, 0, 0, rest)) for x in (q, k, v))
        g, beta = (F.pad(x, (0, rest)) for x in (g, beta))
    n = (t + rest) // ABSCHNITT
    kb, vb = k * beta.unsqueeze(-1), v * beta.unsqueeze(-1)
    q, k, kb, vb = (x.reshape(b, h, n, ABSCHNITT, x.shape[-1]) for x in (q, k, kb, vb))
    gk = g.reshape(b, h, n, ABSCHNITT).cumsum(-1)
    oben = torch.ones(ABSCHNITT, ABSCHNITT, dtype=torch.bool, device=q.device).triu(1)
    lmat = (gk.unsqueeze(-1) - gk.unsqueeze(-2)).masked_fill(oben, float("-inf")).exp()
    system = (kb @ k.transpose(-1, -2)) * lmat
    u = torch.linalg.solve_triangular(system, vb, upper=False, unitriangular=True)
    w = torch.linalg.solve_triangular(system, kb * gk.exp().unsqueeze(-1), upper=False, unitriangular=True)
    innen = (q @ k.transpose(-1, -2)) * lmat
    qg = q * gk.exp().unsqueeze(-1)
    kg = k * (gk[..., -1:] - gk).exp().unsqueeze(-1)
    ende = gk[..., -1].exp()[..., None, None]
    s = torch.zeros(b, h, dk, dv, dtype=torch.float32, device=q.device) if s is None else s.float()
    aus = []
    for c in range(n):
        v_neu = u[:, :, c] - w[:, :, c] @ s
        aus.append(qg[:, :, c] @ s + innen[:, :, c] @ v_neu)
        s = s * ende[:, :, c] + kg[:, :, c].transpose(-1, -2) @ v_neu
    o = torch.stack(aus, dim=2).reshape(b, h, n * ABSCHNITT, dv)[:, :, :t]
    return o.transpose(1, 2).contiguous(), s


def deltaregel_schritt(q: Any, k: Any, v: Any, g: Any, beta: Any, s: Any) -> tuple[Any, Any]:
    """Ein Token der Deltaregel: q, k [B, H, dk], v [B, H, dv], g, beta [B, H], s [B, H, dk, dv] (float32)."""
    dk = k.shape[-1]
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    q = _l2(q) * dk ** -0.5
    k = _l2(k)
    s = s * g.exp()[..., None, None]
    gelesen = (s * k.unsqueeze(-1)).sum(-2)
    s = s + k.unsqueeze(-1) * ((v - gelesen) * beta.unsqueeze(-1)).unsqueeze(-2)
    return (s * q.unsqueeze(-1)).sum(-2), s


class DeltaNet:
    """Gated DeltaNet mit Zustand ('faltung' [B, C, K-1], 's' [B, nv, dk, dv])."""

    def __init__(self, t: dict[str, Any], tc: dict[str, Any]) -> None:
        self.t = t
        self.nk, self.nv = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"])
        self.dk, self.dv = int(tc["linear_key_head_dim"]), int(tc["linear_value_head_dim"])
        self.kern = int(tc["linear_conv_kernel_dim"])
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.dicht: Any = None     # dicht_linear der Gewichtsquelle (Modell setzt es)
        if self.nv % self.nk:
            raise BauartFehler("linear_num_value_heads muss Vielfaches von linear_num_key_heads sein")

    def __call__(self, x: Any, zustand: dict[str, Any]) -> Any:
        t, dt = self.t, x.dtype
        b, n, _ = x.shape
        kd, vd = self.nk * self.dk, self.nv * self.dv
        qkv = linear(x, t["in_proj_qkv.weight"], self.dicht)
        z = linear(x, t["in_proj_z.weight"], self.dicht).view(b, n, self.nv, self.dv)
        beta = torch.sigmoid(linear(x, t["in_proj_b.weight"], self.dicht))
        a = linear(x, t["in_proj_a.weight"], self.dicht)
        w_conv = t["conv1d.weight"].to(dt)
        vorher = zustand.get("faltung")
        if vorher is None:
            vorher = qkv.new_zeros(b, qkv.shape[-1], self.kern - 1)
        ein = torch.cat((vorher.to(dt), qkv.transpose(1, 2)), dim=-1)
        zustand["faltung"] = ein[..., ein.shape[-1] - (self.kern - 1):]
        y = F.silu(F.conv1d(ein, w_conv, groups=w_conv.shape[0])).transpose(1, 2)
        q, k, v = torch.split(y, [kd, kd, vd], dim=-1)
        q, k = q.reshape(b, n, self.nk, self.dk), k.reshape(b, n, self.nk, self.dk)
        v = v.reshape(b, n, self.nv, self.dv)
        g = -t["A_log"].float().exp() * F.softplus(a.float() + t["dt_bias"].float())
        wdh = self.nv // self.nk
        if wdh > 1:
            q, k = q.repeat_interleave(wdh, dim=2), k.repeat_interleave(wdh, dim=2)
        s = zustand.get("s")
        if n == 1 and s is not None:
            o1, s = deltaregel_schritt(q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0], s)
            o = o1.unsqueeze(1)
        else:
            o, s = deltaregel(q, k, v, g, beta, s)
        zustand["s"] = s
        o = o.to(dt).float()
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)
        o = t["norm.weight"].float() * o.to(dt).float()
        o = o * F.silu(z.float())
        return linear(o.to(dt).reshape(b, n, vd), t["out_proj.weight"], self.dicht)


class Aufmerksamkeit:
    """Gated Attention mit K/V-Cache ('k', 'v' [B, hkv, n, hd] nach Norm und RoPE; 'n' gesehene Stellen)."""

    def __init__(self, t: dict[str, Any], tc: dict[str, Any]) -> None:
        self.t = t
        self.h, self.hkv, self.hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
        rope = tc.get("rope_parameters") or {}
        faktor = float(rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0)))
        theta = float(rope.get("rope_theta", tc.get("rope_theta", 10000.0)))
        self.rot = int(self.hd * faktor)
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.dicht: Any = None     # dicht_linear der Gewichtsquelle (Modell setzt es)
        if self.rot % 2 or self.h % self.hkv:
            raise BauartFehler("RoPE-Breite ungerade oder Köpfe nicht teilbar")
        self.inv = 1.0 / (theta ** (torch.arange(0, self.rot, 2, dtype=torch.float32) / self.rot))

    def _rope(self, x: Any, cos: Any, sin: Any) -> Any:
        r, rest = x[..., :self.rot], x[..., self.rot:]
        h = self.rot // 2
        return torch.cat((r * cos + torch.cat((-r[..., h:], r[..., :h]), dim=-1) * sin, rest), dim=-1)

    def __call__(self, x: Any, zustand: dict[str, Any]) -> Any:
        t, dt = self.t, x.dtype
        b, n, _ = x.shape
        alt = int(zustand.get("n", 0))
        qg = linear(x, t["q_proj.weight"], self.dicht).view(b, n, self.h, 2 * self.hd)
        q, tor = qg[..., :self.hd], qg[..., self.hd:].reshape(b, n, self.h * self.hd)
        q = norm_null(q, t["q_norm.weight"], self.eps).transpose(1, 2)
        k = norm_null(linear(x, t["k_proj.weight"], self.dicht).view(b, n, self.hkv, self.hd), t["k_norm.weight"], self.eps).transpose(1, 2)
        v = linear(x, t["v_proj.weight"], self.dicht).view(b, n, self.hkv, self.hd).transpose(1, 2)
        pos = torch.arange(alt, alt + n, device=x.device, dtype=torch.float32)
        f = pos[:, None] * self.inv.to(x.device)[None, :]
        emb = torch.cat((f, f), dim=-1)
        cos, sin = emb.cos().to(dt), emb.sin().to(dt)
        q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
        if alt:
            k = torch.cat((zustand["k"], k), dim=2)
            v = torch.cat((zustand["v"], v), dim=2)
        zustand["k"], zustand["v"], zustand["n"] = k, v, alt + n
        wdh = self.h // self.hkv
        k, v = k.repeat_interleave(wdh, dim=1), v.repeat_interleave(wdh, dim=1)
        if n == 1:
            y = F.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5)
        elif alt == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.hd ** -0.5)
        else:
            sicht = torch.ones(n, alt + n, dtype=torch.bool, device=x.device).tril(alt)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=sicht, scale=self.hd ** -0.5)
        y = y.transpose(1, 2).reshape(b, n, self.h * self.hd) * torch.sigmoid(tor)
        return linear(y, t["o_proj.weight"], self.dicht)


class Modell:
    """Das Netz: Gewichte aus einer Quelle mit `konfiguration`, `namen`, `tensor(name)` und `experten(s, js, geraet)`."""

    familie = FAMILIE

    def __init__(self, gewichte: Any, *, geraet: Any = "cpu", rechnen: Any = None) -> None:
        self.g = gewichte
        self.geraet = torch.device(geraet)
        #: dichte Schichten über den Quant-Kern, wenn die Gewichtsquelle ihn anbietet; sonst None (torch)
        self.dicht = getattr(gewichte, "dicht_linear", None)
        self.rechnen = torch.float32 if rechnen is None else rechnen
        tc = _tc(gewichte.konfiguration)
        try:
            self.arten = [str(a) for a in tc["layer_types"]]
            self.n = int(tc["num_hidden_layers"])
            self.n_experten, self.top_k = int(tc["num_experts"]), int(tc["num_experts_per_tok"])
            self.vokabel, self.d = int(tc["vocab_size"]), int(tc["hidden_size"])
            self.eps = float(tc.get("rms_norm_eps", 1e-6))
        except (KeyError, TypeError, ValueError) as f:
            raise BauartFehler(f"qwen3_5_moe: config.json unvollständig ({f})") from None
        if len(self.arten) != self.n or set(self.arten) - set(MISCHER_TENSOREN):
            raise BauartFehler(f"qwen3_5_moe: layer_types {sorted(set(self.arten))} passt nicht zu {self.n} Schichten")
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
            sch = {"art": art, "mischer": (DeltaNet if art == "linear_attention" else Aufmerksamkeit)(t, tc),
                   "ln1": self._t(vor + "input_layernorm.weight"), "ln2": self._t(vor + "post_attention_layernorm.weight"),
                   "router": self._t(vor + "mlp.gate.weight"),
                   "geteilt": [self._t(vor + f"mlp.shared_expert.{r}_proj.weight") for r in ("gate", "up", "down")],
                   "tor": self._t(vor + "mlp.shared_expert_gate.weight")}
            if int(sch["router"].shape[0]) != self.n_experten:
                raise BauartFehler(f"Schicht {s}: Router hat {sch['router'].shape[0]} Zeilen statt {self.n_experten}")
            self.schichten.append(sch)
        self.dicht_setzen(self.dicht)

    def dicht_setzen(self, dicht: Any) -> None:
        """Weg der dichten Schichten setzen (`dicht_linear` einer Gewichtsquelle oder None = torch), für Netz und alle Mischer."""
        self.dicht = dicht
        for sch in self.schichten:
            sch["mischer"].dicht = dicht

    def _t(self, name: str) -> Any:
        if not self.g.hat(name):
            raise BauartFehler(f"qwen3_5_moe: Tensor {name} fehlt im Modell")
        return self.g.tensor(name).to(self.geraet)

    def neuer_zustand(self) -> list[dict[str, Any]]:
        return [{} for _ in range(self.n)]

    def graph_schritt(self, zustand: list[dict[str, Any]], ctx: int) -> GraphSchritt:
        """Erzeugungsschritt als CUDA-Graph (/e1) mit dem Zustand nach dem Prefill und einem K/V-Puffer für `ctx` Stellen.
        Ein vorhandener Schritt mit mindestens `ctx` Stellen wird weiter benutzt (Puffer und Aufzeichnungen gelten über Antworten
        hinweg, `laden` kopiert den neuen Zustand hinein); braucht eine Antwort mehr, ersetzt ein größerer den alten (Speicher frei)."""
        graphen = self.__dict__.setdefault("_graphen", {})
        g = next((x for x in graphen.values() if x.ctx >= int(ctx)), None)
        if g is None:
            graphen.clear()
            torch.cuda.empty_cache()
            g = graphen[int(ctx)] = GraphSchritt(self, int(ctx))
        g.laden(zustand)
        return g

    def _moe(self, x: Any, sch: dict[str, Any], s: int) -> Any:
        dt = x.dtype
        p = torch.softmax(linear(x, sch["router"], self.dicht).float(), -1)
        w, j = p.topk(self.top_k, -1)
        w = (w / w.sum(-1, keepdim=True)).to(dt)
        tor = linear(x, sch["tor"], self.dicht)
        # das ganze MoE der Schicht in zwei Kartenstarts (MoE-Bündel), wenn die Gewichte es anbieten und der Fall passt
        buendel = getattr(self.g, "moe_buendel", None)
        y = buendel(s, x, j, w, sch["geteilt"], tor) if buendel is not None else None
        if y is not None:
            return y.to(dt)
        # Experten direkt auf den Blöcken (Quant-Kern), wenn die Gewichte es anbieten; sonst (None) der torch-Weg
        rechner = getattr(self.g, "experten_rechnen", None)
        aus = rechner(s, x, j, w) if rechner is not None else None
        if aus is None:
            aus = torch.zeros_like(x)
            experten = torch.unique(j).tolist()
            werte = self.g.experten(s, experten, self.geraet)
            for e in experten:
                zeile, platz = (j == e).nonzero(as_tuple=True)
                g, u, d = werte[int(e)]
                xe = x[zeile]
                h = F.silu(F.linear(xe, g.to(dt))) * F.linear(xe, u.to(dt))
                aus.index_add_(0, zeile, F.linear(h, d.to(dt)) * w[zeile, platz].unsqueeze(-1))
        gg, gu, gd = sch["geteilt"]
        ys = linear(F.silu(linear(x, gg, self.dicht)) * linear(x, gu, self.dicht), gd, self.dicht)
        return aus + torch.sigmoid(tor) * ys

    def vorwaerts(self, ids: Sequence[int], zustand: list[dict[str, Any]] | None = None, *, alle: bool = False) -> Any:
        """Logits (float32) der neuen Stellen `ids` hinter dem Zustand (None: neuer Zustand); `alle` = jede Stelle [t, V], sonst nur
        die letzte [1, V]."""
        if zustand is None:
            zustand = self.neuer_zustand()
        roh = [int(i) for i in ids]
        if not roh or min(roh) < 0 or max(roh) >= self.vokabel:
            raise BauartFehler(f"Token außerhalb 0..{self.vokabel - 1} oder leer")
        zeilen = getattr(self.emb, "zeilen_entpacken", None)
        idx = torch.tensor(roh, dtype=torch.long, device=self.emb.device if zeilen is not None else self.geraet)
        with torch.no_grad():
            # Einbettung als Blöcke: nur die Zeilen der Token entpacken (float32 wie get_rows in ggml); im Arbeitsspeicher
            # (HostEinbettung) liefert zeilen_entpacken sie auf der Karte
            x = (zeilen(idx) if zeilen is not None else F.embedding(idx, self.emb)).to(self.rechnen).unsqueeze(0)
            for s, sch in enumerate(self.schichten):
                x = x + sch["mischer"](norm_null(x, sch["ln1"], self.eps), zustand[s])
                x = x + self._moe(norm_null(x[0], sch["ln2"], self.eps), sch, s).unsqueeze(0)
            h = norm_null(x[0] if alle else x[0, -1:], self.ln_f, self.eps)
            y = self.dicht(h, self.kopf) if self.dicht is not None else None
            if y is not None:
                return y.float()
            return torch.cat([F.linear(h, self.kopf[a:a + KOPF_BLOCK].to(h.dtype)).float()
                              for a in range(0, self.vokabel, KOPF_BLOCK)], dim=-1)


class GraphSchritt:
    """Ein Erzeugungsschritt als CUDA-Graph (/e1): alle Schichten in einer Aufzeichnung, ohne Python je Schicht beim
    Abspielen. Feste Puffer statt des Zustands-Dicts: Faltung [1, C, K-1] und Deltaregel-Zustand [1, nv, dk, dv] je DeltaNet-Schicht,
    K/V-Cache [1, hkv, ctx, hd] je Aufmerksamkeitsschicht, die Position als Tensor auf der Karte. Die Aufmerksamkeit liest einen
    Puffer von L Stellen (Vielfache von FENSTER, je L eine Aufzeichnung). DeltaNet, MoE, dichte Schichten und Kopf rechnen dieselben
    Schritte wie der Weg `vorwaerts`. Voraussetzung: kein Abgleich mit dem Rechner im Schritt -- das MoE-Bündel über die
    Expertentabelle für alle Schichten. Die Einbettung der Token-Zeile läuft vor dem Abspielen.

    `AUFMERKSAMKEIT` 'laenge' (Vorgabe, 15.12.2026): der Kern des Wegs `vorwaerts` (mem-efficient attention, den
    scaled_dot_product_attention für eine Stelle in float32 wählt) direkt über `aten._efficient_attention_forward`, die Länge pos+1
    als Tensor auf der Karte (`seqlen_k`) -- er rechnet genau die Stellen bis zur Position, in derselben Folge, und bleibt
    aufzeichenbar. 'maske': scaled_dot_product_attention über alle L Stellen mit Maske bis zur Position (bis 10.12.2026; andere
    Summenfolge, nicht bitgleich, gegen `vorwaerts` innerhalb 1e-5 relativ)."""

    FENSTER = 256
    AUFMERKSAMKEIT = "laenge"

    def __init__(self, netz: Any, ctx: int) -> None:
        self.netz, self.ctx = netz, int(ctx)
        dev, dt = netz.geraet, netz.rechnen
        if dev.type != "cuda":
            raise BauartFehler("Graph nur auf einer CUDA-Karte")
        self.x_ein = torch.zeros(1, 1, netz.d, dtype=dt, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.puffer: list[dict[str, Any]] = []
        for sch in netz.schichten:
            m = sch["mischer"]
            if isinstance(m, DeltaNet):
                kanaele = 2 * m.nk * m.dk + m.nv * m.dv
                self.puffer.append({"faltung": torch.zeros(1, kanaele, m.kern - 1, dtype=dt, device=dev),
                                    "s": torch.zeros(1, m.nv, m.dk, m.dv, dtype=torch.float32, device=dev)})
            else:
                self.puffer.append({"k": torch.zeros(1, m.hkv, self.ctx, m.hd, dtype=dt, device=dev),
                                    "v": torch.zeros(1, m.hkv, self.ctx, m.hd, dtype=dt, device=dev),
                                    "inv": m.inv.to(dev)})
        if self.AUFMERKSAMKEIT not in ("laenge", "maske"):
            raise BauartFehler(f"Graph: Aufmerksamkeit {self.AUFMERKSAMKEIT!r}: laenge oder maske")
        self.art = self.AUFMERKSAMKEIT
        #: Weg 'laenge': gesehene Stellen (pos+1, int32) und die Grenzen der einen Folge für den Kern (cu_seqlens)
        self.seqlen = torch.ones(1, dtype=torch.int32, device=dev)
        self.cu_q = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        self.cu_k: dict[int, Any] = {}
        self.n = 0
        self.graphen: dict[int, Any] = {}
        self.ausgabe: dict[int, Any] = {}
        self.stellen: dict[int, Any] = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.zaehler = {"schritte": 0, "aufzeichnungen": 0}

    def laden(self, zustand: list[dict[str, Any]]) -> None:
        """Zustand nach dem Prefill (Weg `vorwaerts`) in die festen Puffer kopieren."""
        n = None
        for buf, z in zip(self.puffer, zustand):
            if "s" in buf:
                buf["faltung"].copy_(z["faltung"])
                buf["s"].copy_(z["s"])
            else:
                n = int(z["n"])
                if n >= self.ctx:
                    raise BauartFehler(f"Graph: {n} Stellen, Fenster {self.ctx}")
                buf["k"][:, :, :n].copy_(z["k"])
                buf["v"][:, :, :n].copy_(z["v"])
        if n is None:
            raise BauartFehler("Graph: keine Aufmerksamkeitsschicht im Zustand")
        self.n = n
        self.pos.fill_(n)

    def __call__(self, token: int) -> Any:
        """Logits [1, V] (float32) des Tokens an der nächsten Stelle; die Puffer rücken eine Stelle weiter."""
        if self.n + 1 > self.ctx:
            raise BauartFehler(f"Graph: Fenster {self.ctx} voll")
        netz = self.netz
        zeilen = getattr(netz.emb, "zeilen_entpacken", None)
        idx = torch.tensor([int(token)], dtype=torch.long, device=netz.emb.device if zeilen is not None else netz.geraet)
        self.x_ein.copy_((zeilen(idx) if zeilen is not None else F.embedding(idx, netz.emb)).to(netz.rechnen).unsqueeze(0))
        lang = min(self.ctx, (self.n + 1 + self.FENSTER - 1) // self.FENSTER * self.FENSTER)
        g = self.graphen.get(lang)
        if g is None:
            g = self._aufzeichnen(lang)
        g.replay()
        self.n += 1
        self.zaehler["schritte"] += 1
        return self.ausgabe[lang]

    def _aufzeichnen(self, lang: int) -> Any:
        dev = self.netz.geraet
        self.stellen[lang] = torch.arange(lang, device=dev)
        self.cu_k[lang] = torch.tensor([0, lang], dtype=torch.int32, device=dev)
        sicher =[(buf["faltung"].clone(), buf["s"].clone()) if "s" in buf else None for buf in self.puffer]
        pos = self.pos.clone()
        nebenstrom = torch.cuda.Stream(dev)
        nebenstrom.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(nebenstrom), torch.no_grad():
            for _ in range(2):                                  # Aufwärmen (cuBLAS, Zuteiler) mit echten Schritten
                self._koerper(lang)
        torch.cuda.current_stream(dev).wait_stream(nebenstrom)
        for buf, alt in zip(self.puffer, sicher):               # Zustand vor dem Aufwärmen zurück; K/V hinter der Position bleiben
            if alt is not None:                                 # unbelegt (die Maske liest sie nicht, der nächste Schritt schreibt)
                buf["faltung"].copy_(alt[0])
                buf["s"].copy_(alt[1])
        self.pos.copy_(pos)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool), torch.no_grad():
            self.ausgabe[lang] = self._koerper(lang)
        self.graphen[lang] = g
        self.zaehler["aufzeichnungen"] += 1
        return g

    def _koerper(self, lang: int) -> Any:
        netz = self.netz
        x = self.x_ein
        self.seqlen.copy_(self.pos + 1)
        for s, (sch, buf) in enumerate(zip(netz.schichten, self.puffer)):
            h = norm_null(x, sch["ln1"], netz.eps)
            x = x + (self._delta(sch["mischer"], h, buf) if "s" in buf else self._aufm(sch["mischer"], h, buf, lang))
            x = x + netz._moe(norm_null(x[0], sch["ln2"], netz.eps), sch, s).unsqueeze(0)
        self.pos.add_(1)
        h = norm_null(x[0, -1:], netz.ln_f, netz.eps)
        y = netz.dicht(h, netz.kopf) if netz.dicht is not None else None
        if y is not None:
            return y.float()
        return torch.cat([F.linear(h, netz.kopf[a:a + KOPF_BLOCK].to(h.dtype)).float()
                          for a in range(0, netz.vokabel, KOPF_BLOCK)], dim=-1)

    @staticmethod
    def _delta(m: Any, x: Any, buf: dict[str, Any]) -> Any:
        """DeltaNet.__call__ für eine Stelle mit Zustand, Zustand in den festen Puffern (dieselben Schritte)."""
        t, dt = m.t, x.dtype
        kd, vd = m.nk * m.dk, m.nv * m.dv
        qkv = linear(x, t["in_proj_qkv.weight"], m.dicht)
        z = linear(x, t["in_proj_z.weight"], m.dicht).view(1, 1, m.nv, m.dv)
        beta = torch.sigmoid(linear(x, t["in_proj_b.weight"], m.dicht))
        a = linear(x, t["in_proj_a.weight"], m.dicht)
        w_conv = t["conv1d.weight"].to(dt)
        ein = torch.cat((buf["faltung"].to(dt), qkv.transpose(1, 2)), dim=-1)
        buf["faltung"].copy_(ein[..., ein.shape[-1] - (m.kern - 1):])
        y = F.silu(F.conv1d(ein, w_conv, groups=w_conv.shape[0])).transpose(1, 2)
        q, k, v = torch.split(y, [kd, kd, vd], dim=-1)
        q, k = q.reshape(1, 1, m.nk, m.dk), k.reshape(1, 1, m.nk, m.dk)
        v = v.reshape(1, 1, m.nv, m.dv)
        g = -t["A_log"].float().exp() * F.softplus(a.float() + t["dt_bias"].float())
        wdh = m.nv // m.nk
        if wdh > 1:
            q, k = q.repeat_interleave(wdh, dim=2), k.repeat_interleave(wdh, dim=2)
        o1, s = deltaregel_schritt(q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0], buf["s"])
        buf["s"].copy_(s)
        o = o1.unsqueeze(1).to(dt).float()
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + m.eps)
        o = t["norm.weight"].float() * o.to(dt).float()
        o = o * F.silu(z.float())
        return linear(o.to(dt).reshape(1, 1, vd), t["out_proj.weight"], m.dicht)

    def _aufm(self, m: Any, x: Any, buf: dict[str, Any], lang: int) -> Any:
        """Aufmerksamkeit.__call__ für eine Stelle: K/V an der Position in den Cache, dann über die Stellen bis dorthin ('laenge': Kern
        mit der Länge pos+1 aus dem Puffer der Länge lang; 'maske': Fenster der Länge lang mit Maske)."""
        t, dt = m.t, x.dtype
        qg = linear(x, t["q_proj.weight"], m.dicht).view(1, 1, m.h, 2 * m.hd)
        q, tor = qg[..., :m.hd], qg[..., m.hd:].reshape(1, 1, m.h * m.hd)
        q = norm_null(q, t["q_norm.weight"], m.eps).transpose(1, 2)
        k = norm_null(linear(x, t["k_proj.weight"], m.dicht).view(1, 1, m.hkv, m.hd), t["k_norm.weight"], m.eps).transpose(1, 2)
        v = linear(x, t["v_proj.weight"], m.dicht).view(1, 1, m.hkv, m.hd).transpose(1, 2)
        f = self.pos.to(torch.float32)[:, None] * buf["inv"][None, :]
        emb = torch.cat((f, f), dim=-1)
        cos, sin = emb.cos().to(dt), emb.sin().to(dt)
        q, k = m._rope(q, cos, sin), m._rope(k, cos, sin)
        buf["k"].index_copy_(2, self.pos, k)
        buf["v"].index_copy_(2, self.pos, v)
        wdh = m.h // m.hkv
        kk = buf["k"][:, :, :lang].repeat_interleave(wdh, dim=1)
        vv = buf["v"][:, :, :lang].repeat_interleave(wdh, dim=1)
        if self.art == "laenge":
            # Sichten [B, Stellen, Köpfe, hd] wie scaled_dot_product_attention sie dem Kern übergibt; seqlen_k begrenzt auf pos+1
            y = torch.ops.aten._efficient_attention_forward(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), None, self.cu_q,
                                                            self.cu_k[lang], 1, lang, 0.0, 0, False, scale=m.hd ** -0.5,
                                                            seqlen_k=self.seqlen)[0].transpose(1, 2)
        else:
            sicht = self.stellen[lang] <= self.pos
            y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=sicht, scale=m.hd ** -0.5)
        y = y.transpose(1, 2).reshape(1, 1, m.h * m.hd) * torch.sigmoid(tor)
        return linear(y, t["o_proj.weight"], m.dicht)


__all__ = ["FAMILIE", "GGUF_FAMILIE", "Aufmerksamkeit", "BauartFehler", "DeltaNet", "GraphSchritt", "Modell", "deltaregel", "deltaregel_schritt",
           "experten_regel", "gguf_abbildung", "gguf_konfiguration", "gguf_umrechnen", "gguf_umrechnen_bloecke", "ist_gguf", "linear",
           "norm_null", "praefix", "zerlegen"]
