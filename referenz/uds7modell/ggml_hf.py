"""Rechenweg ggml für Modelle aus safetensors ( BF16).

Ein UDS7-Modell aus safetensors (etwa Qwen3.6-35B-A3B BF16) rechnet über denselben Host `uds7_ggml` wie ein Modell aus einer GGUF:
der Host baut aus einem GGUF-Kopf das llama-Modell und schreibt jeden Tensor im Rückruf aus den UDS7-Archiven in die ggml-Puffer, ohne
GGUF-Datei auf der Platte. Für safetensors fehlt der Kopf der Quelle; dieses Modul bildet ihn:

* Namen: safetensors -> GGUF-Namen der Familie (qwen3_5_moe -> qwen35moe, dicht qwen3_5 -> qwen35 mit ffn_gate/up/down), wie `convert_hf_to_gguf.py` von llama.cpp b13146 (MIT,
  extern: `conversion/qwen.py`, Klassen Qwen2MoeModel, Qwen3NextModel, _LinearAttentionVReorderBase, Qwen3_5MoeTextModel, Qwen3_5TextModel; die
  zusammengelegten Tensoren attn_qkv_gate und ssm_beta_alpha des dichten Konverters sind in llama.cpp wahlweise, hier getrennt).
* Typen: wie der Konverter mit `--outtype bf16` (`_tensor_requires_f32`): 1D-Tensoren, `*_norm.weight`, `ffn_gate_inp`,
  `ffn_gate_inp_shexp` und `ssm_conv1d` als F32, alles andere BF16 wie in der Quelle.
* Umformungen (der Host rechnet sie nativ beim Laden, Planzeile `U`): BF16 -> F32, `+1` auf den Normgewichten (außer
  `linear_attn.norm`), `-exp(A_log)`, und die Umordnung der V-Köpfe von gruppiert (je K-Kopf) nach gekachelt (`zeilen`, `spalten`)
  für `in_proj_qkv` (nur der V-Teil), `in_proj_z`, `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d` (V-Teil) und `out_proj`
  (Spalten). Die Experten (gate, up, down je Experte) liegen schon wie in der GGUF (Planzeile `E`), alles übrige unverändert (`T`).
* Schlüssel des Kopfs, zwei Wege: (a) `kopf_erzeugen` ohne Vorlage aus den Begleitdateien des Modells (`config.json`,
  `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `chat_template.jinja`) wie `convert_hf_to_gguf` b13146
  (`get_vocab_base`, `_set_vocab_gpt2`, `SpecialVocab`, `Qwen3NextModel.set_gguf_parameters`); der Vortokenisierer wird über den
  Ausdruck des `Split` in `tokenizer.json` erkannt (Tabelle `VORTOKENISIERER`, wie `llama-vocab.cpp` ihn führt), nicht geraten.
  Damit rechnet ein veröffentlichtes BF16-Modell ohne GGUF desselben Grundmodells über ggml (seit 0.10.3). (b) `kopf_bauen` aus
  dem Kopf einer GGUF desselben Grundmodells (Vorlage, etwa der Q3_K_S-Kopf), `general.file_type` auf MOSTLY_BF16, ohne
  `quantize.*`. Geprüft gegen das BF16-Modell: Familie, die Größen aus `config.json`, das Vokabular Token für Token gegen
  `tokenizer.json`, und die Tensortabelle der Vorlage hat genau dieselben Namen und Formen wie die Abbildung (733 Tensoren).
* Teilarchive: ein geteilter Tensor ohne Umformung wird Planzeile `S` (Host Fassung 16), geteilt und umgeformt Planzeile `V`
  (Host Fassung 18: Teile nacheinander gelesen, dann nativ umgeformt wie `U`).

Python ist Referenz und Steuerung (Plan, Kopf, numpy-Fassung der Umformungen für die Tests); gerechnet und umgeformt wird nativ."""

from __future__ import annotations

import json
import re
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import ablage as A
from uds7modell import nativ
from uds7modell.fehler import Uds7ModellFehler

SCHEMA_KOPF_HF = "uds7modell.ggml-kopf-hf/1"
#: Familie im Manifest (bauart.familie bzw. config.json model_type) -> GGUF-Architektur
FAMILIEN = {"qwen3_5_moe": "qwen35moe", "qwen3_5": "qwen35"}
#: dichte GGUF-Architekturen (je Schicht ein SwiGLU-MLP statt Router und Experten; llama.cpp b13146 src/models/qwen35.cpp)
DICHT = {"qwen35"}
PRAEFIX = "model.language_model."
#: GGUF-Typnummern (ggml_type) und llama_ftype MOSTLY_BF16
TYP_F32, TYP_BF16 = 0, 30
FTYPE_BF16 = 32
#: Tensoren, die der Konverter immer als F32 schreibt (außer 1D und *_norm.weight)
F32_NAMEN = re.compile(r"(^|\.)(ffn_gate_inp|ffn_gate_inp_shexp|ssm_conv1d)\.weight$")
#: Größen der Vorlage, die zur config.json passen müssen (GGUF-Schlüssel ohne Familie -> Schlüssel der config.json)
GROESSEN_GEMEINSAM = {"block_count": "num_hidden_layers", "embedding_length": "hidden_size", "attention.head_count": "num_attention_heads",
                      "attention.head_count_kv": "num_key_value_heads", "attention.key_length": "head_dim",
                      "attention.value_length": "head_dim", "ssm.conv_kernel": "linear_conv_kernel_dim",
                      "ssm.state_size": "linear_key_head_dim", "ssm.group_count": "linear_num_key_heads",
                      "ssm.time_step_rank": "linear_num_value_heads", "full_attention_interval": "full_attention_interval"}
GROESSEN = {**GROESSEN_GEMEINSAM, "expert_count": "num_experts", "expert_used_count": "num_experts_per_tok",
            "expert_feed_forward_length": "moe_intermediate_size", "expert_shared_feed_forward_length": "shared_expert_intermediate_size"}
GROESSEN_DICHT = {**GROESSEN_GEMEINSAM, "feed_forward_length": "intermediate_size"}
#: MTP-/NextN-Schicht: `mtp.*` der Quelle -> Schicht
#: num_hidden_layers + i wie `_QwenMtpMixin` in llama.cpp b13146 conversion/qwen.py (fc -> eh_proj, pre_fc_norm_embedding -> enorm,
#: pre_fc_norm_hidden -> hnorm, norm -> shared_head_norm; die Normen +1 wie jede `*norm.weight` außer linear_attn.norm)
MTP_PRAEFIX = "mtp."
MTP_EINZELN = {"fc.weight": ("nextn.eh_proj.weight", []), "pre_fc_norm_embedding.weight": ("nextn.enorm.weight", ["plus1"]),
               "pre_fc_norm_hidden.weight": ("nextn.hnorm.weight", ["plus1"]), "norm.weight": ("nextn.shared_head_norm.weight", ["plus1"])}
#: Experten der MTP-Schicht liegen in der Quelle zusammengelegt ([n, 2*ff, d] bzw. [n, d, ff]); llama.cpp liest gate und up
#: zusammengelegt als ffn_gate_up_exps (create_tensor_gate_up_exps: erst gate, dann up -- dieselbe Reihenfolge wie gate_up_proj)
MTP_EXPERTEN = {"mlp.experts.gate_up_proj": "ffn_gate_up_exps.weight", "mlp.experts.down_proj": "ffn_down_exps.weight"}


def groessen(fam: str | None) -> dict[str, str]:
    """GGUF-Größenschlüssel (ohne Familie) -> config.json je Architektur."""
    return GROESSEN_DICHT if fam in DICHT else GROESSEN


def familie(m: A.Uds7Modell) -> str | None:
    """GGUF-Architektur eines safetensors-Modells (None: Quelle ist keine safetensors oder Familie unbekannt)."""
    if (m.manifest.get("quelle") or {}).get("art") != "safetensors":
        return None
    f = (m.manifest.get("bauart") or {}).get("familie")
    return FAMILIEN.get(str(f))


def ist_hf(m: A.Uds7Modell) -> bool:
    return familie(m) is not None


def text_konfiguration(m: A.Uds7Modell) -> dict[str, Any]:
    k = m.konfiguration()
    return dict(k.get("text_config") or k)


def _v_teilung(hp: dict[str, Any]) -> tuple[int, int, int, int]:
    nk, nv = int(hp["linear_num_key_heads"]), int(hp["linear_num_value_heads"])
    if nv % nk:
        raise Uds7ModellFehler(f"linear_num_value_heads {nv} kein Vielfaches von linear_num_key_heads {nk}")
    return nk, nv // nk, int(hp["linear_key_head_dim"]), int(hp["linear_value_head_dim"])


def _regeln(hp: dict[str, Any]) -> list[tuple[re.Pattern[str], str, list[str]]]:
    """(Muster des safetensors-Namens ohne Präfix, GGUF-Name mit {s}, Umformungen ohne den Typ)."""
    nk, nvk, dk, dv = _v_teilung(hp)
    qk = 2 * nk * dk   # Zeilen von q und k vor dem V-Teil (in_proj_qkv) bzw. Kanäle (conv1d)
    la, sa, mlp = r"layers\.(\d+)\.linear_attn\.", r"layers\.(\d+)\.self_attn\.", r"layers\.(\d+)\.mlp\."
    v = f"{nk}:{nvk}"
    return [
        (re.compile(r"embed_tokens\.weight"), "token_embd.weight", []),
        (re.compile(r"norm\.weight"), "output_norm.weight", ["plus1"]),
        (re.compile(r"layers\.(\d+)\.input_layernorm\.weight"), "blk.{s}.attn_norm.weight", ["plus1"]),
        (re.compile(r"layers\.(\d+)\.post_attention_layernorm\.weight"), "blk.{s}.post_attention_norm.weight", ["plus1"]),
        (re.compile(la + r"in_proj_qkv\.weight"), "blk.{s}.attn_qkv.weight", [f"zeilen:{qk}:{v}:{dv}"]),
        (re.compile(la + r"in_proj_z\.weight"), "blk.{s}.attn_gate.weight", [f"zeilen:0:{v}:{dv}"]),
        (re.compile(la + r"in_proj_a\.weight"), "blk.{s}.ssm_alpha.weight", [f"zeilen:0:{v}:1"]),
        (re.compile(la + r"in_proj_b\.weight"), "blk.{s}.ssm_beta.weight", [f"zeilen:0:{v}:1"]),
        (re.compile(la + r"A_log"), "blk.{s}.ssm_a", ["negexp", f"zeilen:0:{v}:1"]),
        (re.compile(la + r"dt_bias"), "blk.{s}.ssm_dt.bias", [f"zeilen:0:{v}:1"]),
        (re.compile(la + r"conv1d\.weight"), "blk.{s}.ssm_conv1d.weight", [f"zeilen:{qk}:{v}:{dv}"]),
        (re.compile(la + r"norm\.weight"), "blk.{s}.ssm_norm.weight", []),
        (re.compile(la + r"out_proj\.weight"), "blk.{s}.ssm_out.weight", [f"spalten:{v}:{dv}"]),
        (re.compile(sa + r"q_proj\.weight"), "blk.{s}.attn_q.weight", []),
        (re.compile(sa + r"k_proj\.weight"), "blk.{s}.attn_k.weight", []),
        (re.compile(sa + r"v_proj\.weight"), "blk.{s}.attn_v.weight", []),
        (re.compile(sa + r"o_proj\.weight"), "blk.{s}.attn_output.weight", []),
        (re.compile(sa + r"q_norm\.weight"), "blk.{s}.attn_q_norm.weight", ["plus1"]),
        (re.compile(sa + r"k_norm\.weight"), "blk.{s}.attn_k_norm.weight", ["plus1"]),
        (re.compile(mlp + r"gate\.weight"), "blk.{s}.ffn_gate_inp.weight", []),
        (re.compile(mlp + r"shared_expert\.gate_proj\.weight"), "blk.{s}.ffn_gate_shexp.weight", []),
        (re.compile(mlp + r"shared_expert\.up_proj\.weight"), "blk.{s}.ffn_up_shexp.weight", []),
        (re.compile(mlp + r"shared_expert\.down_proj\.weight"), "blk.{s}.ffn_down_shexp.weight", []),
        (re.compile(mlp + r"shared_expert_gate\.weight"), "blk.{s}.ffn_gate_inp_shexp.weight", []),
        # dichte Familie (qwen3_5): SwiGLU-MLP je Schicht
        (re.compile(mlp + r"gate_proj\.weight"), "blk.{s}.ffn_gate.weight", []),
        (re.compile(mlp + r"up_proj\.weight"), "blk.{s}.ffn_up.weight", []),
        (re.compile(mlp + r"down_proj\.weight"), "blk.{s}.ffn_down.weight", []),
    ]


def _form(gname: str, form: list[int]) -> list[int]:
    """Form wie der Konverter sie schreibt: conv1d ohne die Achse der Größe 1 (squeeze), das Tor des geteilten Experten 1D."""
    if gname.endswith((".ssm_conv1d.weight", ".ffn_gate_inp_shexp.weight")):
        return [x for x in form if x != 1]
    return list(form)


def _typ(gname: str, form: list[int]) -> int:
    if len(form) <= 1 or gname.endswith("_norm.weight") or F32_NAMEN.search(gname):
        return TYP_F32
    return TYP_BF16


def mtp_schichten(m: A.Uds7Modell) -> int:
    """Zahl der MTP-/NextN-Schichten in der Quelle (`mtp.layers.<i>.*`; 0 ohne MTP-Tensoren)."""
    ids = {int(n.split(".")[2]) for n in (e["name"] for e in m.manifest["tensoren"])
           if n.startswith(MTP_PRAEFIX + "layers.") and n.split(".")[2].isdecimal()}
    return max(ids) + 1 if ids else 0


def mtp_vorgabe(m: A.Uds7Modell) -> bool:
    """Ob Abbildung und Kopf die MTP-Schicht tragen: ein abgelegter Kopf (`ggml-kopf.uds7` im Modellordner, etwa aus einer Vorlage
    ohne nextn) bestimmt es über seinen Schlüssel nextn_predict_layers; ohne abgelegten Kopf (Kopf aus den Begleitdateien) ja, wenn
    die Quelle MTP-Tensoren hat. Am Modellobjekt zwischengespeichert (`_ggml_mtp`, `ggml.kopf_laden` setzt es nach dem Kopf)."""
    w = getattr(m, "_ggml_mtp", None)
    if w is not None:
        return bool(w)
    from uds7modell.ggml import KOPF_ARCHIV, KOPF_BEGLEIT, _kopf_teile

    w = mtp_schichten(m) > 0
    pfad = m.ordner / KOPF_ARCHIV if w else None
    if pfad is not None and pfad.is_file():
        with nativ.Archiv(pfad) as a:
            _, kv, _, _ = _kopf_teile(a.lesen(KOPF_BEGLEIT))
        w = any(k.endswith(".nextn_predict_layers") for k, _, _ in kv)
    m._ggml_mtp = w
    return w


def _mtp_name(kurz: str, n_stamm: int, regeln: list[tuple[re.Pattern[str], str, list[str]]]) -> tuple[str, list[str]] | None:
    """GGUF-Name und Umformungen eines `mtp.*`-Tensors (ohne Präfix), None ohne Abbildung."""
    if kurz in MTP_EINZELN:
        g, ops = MTP_EINZELN[kurz]
        return f"blk.{n_stamm}.{g}", list(ops)
    mm = re.fullmatch(r"layers\.(\d+)\.(.+)", kurz)
    if mm is None:
        return None
    s, rest = n_stamm + int(mm.group(1)), mm.group(2)
    if rest in MTP_EXPERTEN:
        return f"blk.{s}.{MTP_EXPERTEN[rest]}", []
    kurz2 = f"layers.{s}.{rest}"
    treffer = next(((r, g, o) for r, g, o in regeln if r.fullmatch(kurz2)), None)
    if treffer is None:
        return None
    r, g, ops = treffer
    return g.format(s=s), list(ops)


def eintraege(m: A.Uds7Modell, mtp: bool | None = None) -> dict[str, dict[str, Any]]:
    """Je GGUF-Tensor: Typ, Form (äußere Achse zuerst), Bytes in ggml, Herkunft und Umformung. `art` T (unverändert aus dem
    Tensorarchiv), U (umgeformt: `op` für den Host), E (Expertenrolle einer Schicht). Bildtensoren der Quelle gehören nicht zum
    Sprachmodell und bleiben außen vor. `mtp` (None: `mtp_vorgabe`): die MTP-Tensoren als NextN-Schicht num_hidden_layers + i
    (12.12.2026; vorher immer außen vor)."""
    if not ist_hf(m):
        raise Uds7ModellFehler(f"{m.name}: kein safetensors-Modell einer bekannten Familie ({', '.join(FAMILIEN)})")
    hp = text_konfiguration(m)
    regeln = _regeln(hp)
    mit_mtp = mtp_vorgabe(m) if mtp is None else bool(mtp)
    aus: dict[str, dict[str, Any]] = {}
    for e in m.manifest["tensoren"]:
        n = e["name"]
        if e["dtype"] != "BF16":
            raise Uds7ModellFehler(f"{n}: dtype {e['dtype']} -- der Weg erwartet BF16-Quellen")
        if n == "lm_head.weight":
            gname, ops = "output.weight", []
        elif n.startswith(PRAEFIX):
            kurz = n[len(PRAEFIX):]
            treffer = next(((r, g, o) for r, g, o in regeln if r.fullmatch(kurz)), None)
            if treffer is None:
                raise Uds7ModellFehler(f"{n}: keine GGUF-Abbildung (Familie {familie(m)})")
            r, g, ops = treffer
            mm = r.fullmatch(kurz)
            gname = g.format(s=mm.group(1)) if mm and mm.groups() else g
        elif n.startswith(MTP_PRAEFIX) and mit_mtp:
            abb = _mtp_name(n[len(MTP_PRAEFIX):], int(hp["num_hidden_layers"]), regeln)
            if abb is None:
                raise Uds7ModellFehler(f"{n}: keine GGUF-Abbildung der MTP-Schicht (Familie {familie(m)})")
            gname, ops = abb
        else:
            continue   # model.visual.*; mtp.* ohne MTP-Schicht im Kopf
        form = _form(gname, [int(x) for x in e["form"]])
        typ = _typ(gname, form)
        werte = int(np.prod(form)) if form else 1
        op = ([] if typ == TYP_BF16 else ["f32"]) + ops
        if gname in aus:
            raise Uds7ModellFehler(f"{n}: GGUF-Name {gname} doppelt")
        if "teile" in e:   # Repository 0.2: in Teilarchiven -- unverändert Planzeile S (Host 16), umgeformt Planzeile V (Host 18)
            teile = [{"archiv": t["archiv"], "mitglied": t["mitglied"], "bytes": int(t["bytes"])} for t in A.teile(e)]
            if op:
                aus[gname] = {"dtype": "F32" if typ == TYP_F32 else "BF16", "typ": typ, "form": form,
                              "bytes": werte * (4 if typ == TYP_F32 else 2), "art": "V", "op": ",".join(op), "quelle": n, "teile": teile,
                              "bytes_quelle": int(e["bytes"])}
            else:
                aus[gname] = {"dtype": "BF16", "typ": typ, "form": form, "bytes": werte * 2, "art": "S", "quelle": n, "teile": teile,
                              "bytes_quelle": int(e["bytes"])}
            continue
        aus[gname] = {"dtype": "F32" if typ == TYP_F32 else "BF16", "typ": typ, "form": form, "bytes": werte * (4 if typ == TYP_F32 else 2),
                      "art": "U" if op else "T", "op": ",".join(op), "quelle": n, "archiv": e["archiv"], "mitglied": e["mitglied"],
                      "bytes_quelle": int(e["bytes"])}
    for s in m.schichten_mit_experten():
        abl = m.ablage(s)
        if abl.roh_bytes is not None or any(d != "BF16" for d in abl.dtypes):
            raise Uds7ModellFehler(f"{m.name}: Schicht {s} nicht BF16 ({'/'.join(abl.dtypes)})")
        for i, r in enumerate(A.ROLLEN):
            gname = f"blk.{s}.ffn_{r}_exps.weight"
            je = abl.bytes_je_rolle[i]
            aus[gname] = {"dtype": "BF16", "typ": TYP_BF16, "form": [abl.n, *abl.formen[i]], "bytes": je * abl.n, "art": "E",
                          "archiv": A.experten_archiv(s), "rolle": r, "n": abl.n, "je": je}
    return aus


# --- Umformungen (numpy-Referenz der nativen Fassung im Host) ----------------------------------------------------------------------

def _bf16_f32(roh: np.ndarray) -> np.ndarray:
    return (roh.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def _v_index(n: int, start: int, nk: int, nvk: int, hd: int) -> np.ndarray:
    """Quellindex je Zielposition: Bereich [start, start + nk*nvk*hd) von (nk, nvk, hd) nach (nvk, nk, hd), der Rest bleibt."""
    if start < 0 or min(nk, nvk, hd) < 1 or start + nk * nvk * hd > n:
        raise Uds7ModellFehler(f"Umordnung {start}+{nk}*{nvk}*{hd} außerhalb von {n}")
    idx = np.arange(n)
    idx[start:start + nk * nvk * hd] = idx[start:start + nk * nvk * hd].reshape(nk, nvk, hd).transpose(1, 0, 2).reshape(-1)
    return idx


def umformen(op: str, quelle: np.ndarray, form: list[int]) -> np.ndarray:
    """numpy-Referenz der Host-Umformung: `quelle` BF16-Rohbytes (uint8) der Form `form` (äußere Achse zuerst); Ergebnis Rohbytes in
    ggml (F32 bei `f32`, sonst BF16). Zeilen = alle Achsen außer der letzten (1D: jedes Element eine Zeile)."""
    zeile = form[-1] if len(form) > 1 else 1
    werte = int(np.prod(form)) if form else 1
    if quelle.nbytes != 2 * werte:
        raise Uds7ModellFehler(f"Umformung {op}: {quelle.nbytes} Bytes für {werte} BF16-Werte")
    x = quelle.view(np.uint16).reshape(-1, zeile)
    f32 = False
    for t in [t for t in op.split(",") if t]:
        teile = t.split(":")
        if t == "f32":
            f32 = True
            x = _bf16_f32(x.reshape(-1)).reshape(x.shape)
        elif t == "plus1":
            if not f32:
                raise Uds7ModellFehler("plus1 nur nach f32")
            x = (x + np.float32(1)).astype(np.float32)
        elif t == "negexp":
            if not f32:
                raise Uds7ModellFehler("negexp nur nach f32")
            x = (-np.exp(x)).astype(np.float32)
        elif teile[0] == "zeilen" and len(teile) == 5:
            x = x[_v_index(x.shape[0], *(int(v) for v in teile[1:]))]
        elif teile[0] == "spalten" and len(teile) == 4:
            x = x[:, _v_index(x.shape[1], 0, *(int(v) for v in teile[1:]))]
        else:
            raise Uds7ModellFehler(f"Umformung {t!r} unbekannt")
    return np.ascontiguousarray(x).reshape(-1).view(np.uint8)


def umformen_nativ(lib: Any, op: str, quelle: np.ndarray, form: list[int]) -> np.ndarray:
    """Dieselbe Umformung über den Host (`u7g_umformen`, Fassung 15): die Funktion, die beim Laden jeden U-Tensor schreibt."""
    import ctypes as c

    zeile = form[-1] if len(form) > 1 else 1
    werte = int(np.prod(form)) if form else 1
    f32 = op.split(",")[0] == "f32"
    q = np.ascontiguousarray(quelle, dtype=np.uint8)
    aus = np.empty(werte * (4 if f32 else 2), dtype=np.uint8)
    r = int(lib.u7g_umformen(op.encode("utf-8"), int(zeile), q.ctypes.data_as(c.c_void_p), q.nbytes, aus.ctypes.data_as(c.c_void_p),
                             aus.nbytes))
    if r != 0:
        raise Uds7ModellFehler(f"u7g_umformen {op!r}: {lib.u7g_fehler().decode('utf-8', 'replace')} ({r})")
    return aus


# --- GGUF-Kopf ----------------------------------------------------------------------------------------------------------------------

def _kv_u32(schluessel: str, wert: int) -> bytes:
    b = schluessel.encode("utf-8")
    return struct.pack("<Q", len(b)) + b + struct.pack("<I", 4) + struct.pack("<I", int(wert))


def _kv(schluessel: str, typ: int, wert: Any) -> bytes:
    """Ein GGUF-Schlüssel mit Wert (Typen wie gguf: 4 u32, 5 i32, 6 f32, 7 bool, 8 Text, 9 Feld mit Elementtyp)."""
    return _gguf_text(schluessel) + struct.pack("<I", typ) + _gguf_wert(typ, wert)


def _gguf_text(t: str) -> bytes:
    b = t.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_wert(typ: int, wert: Any) -> bytes:
    if typ == 4:
        return struct.pack("<I", int(wert))
    if typ == 5:
        return struct.pack("<i", int(wert))
    if typ == 6:
        return struct.pack("<f", float(wert))
    if typ == 7:
        return struct.pack("<?", bool(wert))
    if typ == 8:
        return _gguf_text(str(wert))
    if typ == 9:
        el, werte = wert
        if el == 8:
            return struct.pack("<IQ", el, len(werte)) + b"".join(_gguf_text(w) for w in werte)
        if el == 5:
            return struct.pack("<IQ", el, len(werte)) + np.asarray(werte, dtype="<i4").tobytes()
    raise Uds7ModellFehler(f"GGUF-Typ {typ} nicht vorgesehen")


#: Vortokenisierer von llama.cpp b13146 (`tokenizer.ggml.pre`) nach dem Ausdruck des ersten `Split` in tokenizer.json, so wie
#: `llama-vocab.cpp` ihn als „original regex from tokenizer.json“ zu LLAMA_VOCAB_PRE_TYPE_QWEN35 führt
VORTOKENISIERER = {
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|\\s+": "qwen35",
}
#: llama_token_type: NORMAL 1, UNUSED 5, CONTROL 3, USER_DEFINED 4
TOK_NORMAL, TOK_CONTROL, TOK_BENUTZER, TOK_UNBENUTZT = 1, 3, 4, 5


def _vortokenisierer(tj: dict[str, Any]) -> str:
    pt = tj.get("pre_tokenizer") or {}
    stufen = pt.get("pretokenizers") if pt.get("type") == "Sequence" else [pt]
    split = next((x for x in stufen or [] if x.get("type") == "Split"), None)
    ausdruck = ((split or {}).get("pattern") or {}).get("Regex")
    pre = VORTOKENISIERER.get(str(ausdruck))
    if pre is None:
        raise Uds7ModellFehler(f"tokenizer.json: Vortokenisierer nicht bekannt (Split {str(ausdruck)[:60]!r}) -- bekannt: "
                               f"{', '.join(sorted(set(VORTOKENISIERER.values())))}")
    return pre


def _sieht_besonders_aus(t: str) -> bool:
    """`does_token_look_special` von convert_hf_to_gguf b13146."""
    return (t in ("<pad>", "<mask>", "<2mass>", "[@BOS@]") or (t.startswith("<|") and t.endswith("|>"))
            or (t.startswith("<\uff5c") and t.endswith("\uff5c>")) or (t.startswith("<unused") and t.endswith(">")))


def _token_liste(tj: dict[str, Any], n: int, tc: dict[str, Any] | None = None) -> tuple[list[str], list[int]]:
    """Tokens und Typen wie `get_vocab_base`: fehlende Nummern `[PAD<i>]` (UNUSED), hinzugefügte CONTROL (besonders) oder
    USER_DEFINED, alle übrigen NORMAL. Hinzugefügt sind die `added_tokens` der tokenizer.json und, wie bei AutoTokenizer, die
    `added_tokens_decoder` der tokenizer_config.json (bei Qwen3.6 etwa die Audio-Token 248070..248076)."""
    vok = {int(i): t for t, i in tj["model"]["vocab"].items()}
    hinzu = {int(i): {**a, "id": int(i)} for i, a in ((tc or {}).get("added_tokens_decoder") or {}).items()}
    hinzu.update({int(a["id"]): a for a in tj.get("added_tokens") or []})
    for i, a in hinzu.items():
        vok[i] = a["content"]
    if vok and max(vok) >= n:
        raise Uds7ModellFehler(f"tokenizer.json: Token {max(vok)} jenseits der Einbettung ({n} Zeilen)")
    tokens, typen = [], []
    for i in range(n):
        if i not in vok:
            tokens.append(f"[PAD{i}]")
            typen.append(TOK_UNBENUTZT)
        elif i in hinzu:
            t = vok[i]
            if hinzu[i].get("special") or _sieht_besonders_aus(t):
                typen.append(TOK_CONTROL)
            else:
                t = t.replace("\u2581", " ")
                typen.append(TOK_BENUTZER)
            tokens.append(t)
        else:
            tokens.append(vok[i])
            typen.append(TOK_NORMAL)
    return tokens, typen


def _token_nummer(tj: dict[str, Any], text: Any) -> int | None:
    if isinstance(text, dict):
        text = text.get("content")
    if not isinstance(text, str):
        return None
    for a in tj.get("added_tokens") or []:
        if a["content"] == text:
            return int(a["id"])
    i = tj["model"]["vocab"].get(text)
    return int(i) if i is not None else None


def _json(m: A.Uds7Modell, name: str) -> dict[str, Any]:
    roh = m.datei(name)
    return json.loads(roh.decode("utf-8")) if roh is not None else {}


def _tabelle_schreiben(version: int, kv: list[bytes], namen: list[str], soll: dict[str, dict[str, Any]], ausr: int) -> bytes:
    """GGUF-Kopf: Kennung, Fassung, Zählungen, Schlüssel, Tensortabelle (Versätze aufsteigend, ausgerichtet), Auffüllung."""
    aus = bytearray(b"GGUF" + struct.pack("<I", version) + struct.pack("<Q", len(namen)) + struct.pack("<Q", len(kv)))
    aus += b"".join(kv)
    pos = 0
    for name in namen:
        e = soll[name]
        b = name.encode("utf-8")
        ne = list(reversed(e["form"]))
        aus += (struct.pack("<Q", len(b)) + b + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne)
                + struct.pack("<I", e["typ"]) + struct.pack("<Q", pos))
        pos += (e["bytes"] + ausr - 1) // ausr * ausr
    aus += b"\0" * ((-len(aus)) % ausr)
    return bytes(aus)


def _reihenfolge(namen: Any) -> list[str]:
    """Tensortabelle: Einbettung, Schichten aufsteigend (innerhalb nach Namen), dann Ausgabe -- die Lage ist für den Host ohne Belang
    (er setzt je Name), aber fest und reproduzierbar."""
    def schluessel(n: str) -> tuple[int, int, str]:
        if n.startswith("blk."):
            return (1, int(n.split(".")[1]), n)
        return (0 if n.startswith("token_embd") else 2, 0, n)
    return sorted(namen, key=schluessel)


def _kopf_pruefen(kopf: bytes, soll: dict[str, dict[str, Any]]) -> None:
    from uds7modell.ggml import kopf_tabelle

    pruef = {t["name"]: t for t in kopf_tabelle(kopf)}
    falsch = [n for n, e in soll.items() if n not in pruef or (pruef[n]["dtype"], pruef[n]["form"], pruef[n]["bytes"]) != (
        e["dtype"], e["form"], e["bytes"])]
    if falsch or len(pruef) != len(soll):
        raise Uds7ModellFehler(f"Kopf: Rücklesen weicht ab ({falsch[:3]}, {len(pruef)} gegen {len(soll)} Tensoren)")


def _grundlagen(m: A.Uds7Modell) -> tuple[str, dict[str, Any], float, float, list[int], dict[str, Any]]:
    """Was der Kopf ohne Vorlage braucht: Familie, Größen, RoPE, tokenizer.json (BPE, bekannter Vortokenisierer). Fehlt etwas: Fehler."""
    fam = familie(m)
    if fam is None:
        raise Uds7ModellFehler(f"{m.name}: kein safetensors-Modell einer bekannten Familie ({', '.join(FAMILIEN)})")
    hp = text_konfiguration(m)
    fehlt = sorted({c for c in groessen(fam).values()} - set(hp)) + [c for c in ("max_position_embeddings", "rms_norm_eps",
                                                                            "linear_value_head_dim") if c not in hp]
    if fehlt:
        raise Uds7ModellFehler(f"{m.name}: config.json ohne {fehlt}")
    if int(hp["linear_value_head_dim"]) != int(hp["linear_key_head_dim"]):
        # llama.cpp b13146 (qwen35moe) nimmt die Breite der V-Köpfe aus ssm.state_size (= linear_key_head_dim)
        raise Uds7ModellFehler(f"{m.name}: linear_value_head_dim {hp['linear_value_head_dim']} ungleich linear_key_head_dim "
                               f"{hp['linear_key_head_dim']} -- llama.cpp ({fam}) rechnet nur gleiche Breiten")
    rp = dict(hp.get("rope_parameters") or hp.get("rope_scaling") or {})
    theta = rp.get("rope_theta", hp.get("rope_theta"))
    anteil = rp.get("partial_rotary_factor", hp.get("partial_rotary_factor"))
    abschnitte = list(rp.get("mrope_section") or [])
    if theta is None or anteil is None or not abschnitte or len(abschnitte) > 4:
        raise Uds7ModellFehler(f"{m.name}: config.json ohne rope_theta, partial_rotary_factor oder mrope_section ({rp})")
    roh = m.datei("tokenizer.json")
    if roh is None:
        raise Uds7ModellFehler(f"{m.name}: tokenizer.json fehlt")
    tj = json.loads(roh.decode("utf-8"))
    if (tj.get("model") or {}).get("type") != "BPE":
        raise Uds7ModellFehler(f"{m.name}: tokenizer.json Modell {(tj.get('model') or {}).get('type')} statt BPE")
    _vortokenisierer(tj)
    return fam, hp, float(theta), float(anteil), [int(x) for x in abschnitte], tj


def kopf_moeglich(m: A.Uds7Modell) -> str | None:
    """None, wenn `kopf_erzeugen` für dieses Modell einen Kopf bilden kann, sonst der Grund (für die Wahl des Rechenwegs)."""
    try:
        _grundlagen(m)
        return None
    except Uds7ModellFehler as f:
        return str(f)


def kopf_erzeugen(m: A.Uds7Modell) -> tuple[bytes, dict[str, Any]]:
    """GGUF-Kopf des BF16-Modells ohne Vorlage, nur aus den Begleitdateien des Modells (siehe Modultext, Weg a). Fehlt eine nötige
    Angabe (Größe, Tokenizer, Vortokenisierer), ist das ein Uds7ModellFehler mit Grund -- nichts wird geschätzt."""
    fam, hp, theta, anteil, abschnitte, tj = _grundlagen(m)
    tc, gc = _json(m, "tokenizer_config.json"), _json(m, "generation_config.json")
    soll = eintraege(m)
    n_mtp = mtp_schichten(m) if mtp_vorgabe(m) else 0
    n_emb = soll["token_embd.weight"]["form"][0]
    tokens, typen = _token_liste(tj, n_emb, tc)
    merges = [" ".join(x) if isinstance(x, list) else str(x) for x in tj["model"].get("merges") or []]
    a = fam + "."
    kv = [_kv("general.architecture", 8, fam), _kv("general.type", 8, "model")]
    for k, gk, typ in (("top_k", "top_k", 5), ("top_p", "top_p", 6), ("temp", "temperature", 6)):
        if gc.get(gk) is not None:
            kv.append(_kv(f"general.sampling.{k}", typ, gc[gk]))
    name = (m.manifest.get("quelle") or {}).get("repo") or m.name
    kv.append(_kv("general.name", 8, str(name).rsplit("/", 1)[-1]))
    u32 = [("block_count", int(hp["num_hidden_layers"]) + n_mtp), ("context_length", hp["max_position_embeddings"]),
           ("embedding_length", hp["hidden_size"]), ("attention.head_count", hp["num_attention_heads"]),
           ("attention.head_count_kv", hp["num_key_value_heads"])]
    kv += [_kv(a + k, 4, w) for k, w in u32]
    kv.append(_kv(a + "rope.dimension_sections", 9, (5, [*abschnitte, *[0] * (4 - len(abschnitte))])))
    kv.append(_kv(a + "rope.freq_base", 6, theta))
    kv.append(_kv(a + "attention.layer_norm_rms_epsilon", 6, hp["rms_norm_eps"]))
    if fam in DICHT:
        groesse = [("feed_forward_length", "intermediate_size")]
    else:
        groesse = [("expert_count", "num_experts"), ("expert_used_count", "num_experts_per_tok")]
    groesse += [("attention.key_length", "head_dim"), ("attention.value_length", "head_dim")]
    if fam not in DICHT:
        groesse += [("expert_feed_forward_length", "moe_intermediate_size"),
                    ("expert_shared_feed_forward_length", "shared_expert_intermediate_size")]
    groesse += [("ssm.conv_kernel", "linear_conv_kernel_dim"), ("ssm.state_size", "linear_key_head_dim"),
                ("ssm.group_count", "linear_num_key_heads"), ("ssm.time_step_rank", "linear_num_value_heads")]
    for k, c in groesse:
        kv.append(_kv(a + k, 4, hp[c]))
    kv.append(_kv(a + "ssm.inner_size", 4, int(hp["linear_num_value_heads"]) * int(hp["linear_value_head_dim"])))
    kv.append(_kv(a + "full_attention_interval", 4, hp["full_attention_interval"]))
    kv.append(_kv(a + "rope.dimension_count", 4, int(int(hp["head_dim"]) * float(anteil))))
    if n_mtp:   # wie _QwenMtpMixin.set_gguf_parameters (add_nextn_predict_layers nach den Größen der Familie)
        kv.append(_kv(a + "nextn_predict_layers", 4, n_mtp))
    kv += [_kv("tokenizer.ggml.model", 8, "gpt2"), _kv("tokenizer.ggml.pre", 8, _vortokenisierer(tj)),
           _kv("tokenizer.ggml.tokens", 9, (8, tokens)), _kv("tokenizer.ggml.token_type", 9, (5, typen)),
           _kv("tokenizer.ggml.merges", 9, (8, merges))]
    besondere = {}
    for typ in ("bos", "eos", "pad"):
        i = _token_nummer(tj, tc.get(f"{typ}_token"))
        if i is None and typ == "bos":
            i = hp.get("bos_token_id")
        if i is None and typ == "eos" and isinstance(hp.get("eos_token_id"), int):
            i = hp["eos_token_id"]
        if i is not None:
            besondere[typ] = int(i)
    for typ, k in (("eos", "eos_token_id"), ("pad", "padding_token_id"), ("bos", "bos_token_id")):
        if typ in besondere:
            kv.append(_kv("tokenizer.ggml." + k, 4, besondere[typ]))
    if isinstance(tc.get("add_bos_token"), bool):
        kv.append(_kv("tokenizer.ggml.add_bos_token", 7, tc["add_bos_token"]))
    vorlage = m.datei("chat_template.jinja")
    vorlage_text = vorlage.decode("utf-8") if vorlage is not None else tc.get("chat_template")
    if isinstance(vorlage_text, str):
        kv.append(_kv("tokenizer.chat_template", 8, vorlage_text))
    kv += [_kv("general.quantization_version", 4, 2), _kv("general.file_type", 4, FTYPE_BF16)]
    kopf = _tabelle_schreiben(3, kv, _reihenfolge(soll), soll, 32)
    _kopf_pruefen(kopf, soll)
    arten: dict[str, int] = {}
    for e in soll.values():
        arten[e["art"]] = arten.get(e["art"], 0) + 1
    return kopf, {"tensoren": len(soll), "arten": arten, "tensor_bytes": sum(e["bytes"] for e in soll.values()),
                  "f32": sum(1 for e in soll.values() if e["typ"] == TYP_F32), "schluessel": len(kv), "vokabular": len(tokens),
                  "merges": len(merges), "vortokenisierer": _vortokenisierer(tj), "besondere": besondere, "vorlage_sha256": None,
                  "mtp_schichten": n_mtp}


def _vokabular(m: A.Uds7Modell) -> list[str]:
    roh = m.datei("tokenizer.json")
    if roh is None:
        raise Uds7ModellFehler(f"{m.name}: tokenizer.json fehlt")
    tj = json.loads(roh.decode("utf-8"))
    vok = dict(tj["model"]["vocab"])
    for t in tj.get("added_tokens") or []:
        vok[t["content"]] = int(t["id"])
    n = max(vok.values()) + 1
    aus = [""] * n
    for t, i in vok.items():
        aus[int(i)] = t
    return aus


def kopf_bauen(m: A.Uds7Modell, vorlage: bytes) -> tuple[bytes, dict[str, Any]]:
    """GGUF-Kopf des BF16-Modells aus den Schlüsseln der Vorlage und der Abbildung `eintraege` (siehe Modultext). Jede Abweichung
    (Familie, Größe, Vokabular, Tensorname oder -form) ist ein Uds7ModellFehler."""
    from uds7modell.ggml import _kopf_teile

    fam = familie(m)
    version, kv, tab, ausr = _kopf_teile(vorlage)
    w = {k: v for k, _, v in kv}
    if w.get("general.architecture") != fam:
        raise Uds7ModellFehler(f"Vorlage: Familie {w.get('general.architecture')} statt {fam}")
    hp = text_konfiguration(m)
    n_mtp = int(w.get(f"{fam}.nextn_predict_layers") or 0)
    hp = {**hp, "num_hidden_layers": int(hp["num_hidden_layers"]) + n_mtp}   # block_count der Vorlage zählt die NextN-Schicht mit
    abw = {k: (w.get(f"{fam}.{k}"), hp.get(c)) for k, c in groessen(fam).items() if hp.get(c) is not None and w.get(f"{fam}.{k}") != hp.get(c)}
    if abw:
        raise Uds7ModellFehler(f"Vorlage passt nicht zur config.json: {abw}")
    vok, vok_v = _vokabular(m), list(w.get("tokenizer.ggml.tokens") or [])
    n_emb = next(int(e["form"][0]) for e in m.manifest["tensoren"] if e["name"].endswith("embed_tokens.weight"))
    if vok_v[:len(vok)] != vok or len(vok_v) != n_emb:
        erst = next((i for i, (a, b) in enumerate(zip(vok_v, vok)) if a != b), None)
        raise Uds7ModellFehler(f"Vorlage: Vokabular weicht von tokenizer.json ab ({len(vok_v)} gegen {len(vok)} Token, Einbettung {n_emb} "
                               f"Zeilen, erste Abweichung bei {erst})")
    soll = eintraege(m, mtp=n_mtp > 0)
    alt = {n: list(reversed(ne)) for n, ne, _, _ in tab}
    if set(alt) != set(soll):
        raise Uds7ModellFehler(f"Vorlage: Tensornamen weichen ab (nur Vorlage {sorted(set(alt) - set(soll))[:3]}, "
                               f"nur Abbildung {sorted(set(soll) - set(alt))[:3]})")
    formen = [n for n in soll if alt[n] != soll[n]["form"]]
    if formen:
        raise Uds7ModellFehler(f"Vorlage: Formen weichen ab ({formen[:3]}: {[alt[n] for n in formen[:3]]} gegen "
                               f"{[soll[n]['form'] for n in formen[:3]]})")
    neu_kv = []
    weg = []
    for k, r, _ in kv:
        if k.startswith("quantize."):
            weg.append(k)
            continue
        neu_kv.append(_kv_u32(k, FTYPE_BF16) if k == "general.file_type" else r)

    kopf = _tabelle_schreiben(version, neu_kv, [name for name, _, _, _ in tab], soll, ausr)
    _kopf_pruefen(kopf, soll)
    arten: dict[str, int] = {}
    for e in soll.values():
        arten[e["art"]] = arten.get(e["art"], 0) + 1
    return kopf, {"tensoren": len(soll), "arten": arten, "tensor_bytes": sum(e["bytes"] for e in soll.values()),
                  "f32": sum(1 for e in soll.values() if e["typ"] == TYP_F32), "entfernt": weg, "vokabular": len(vok_v),
                  "vorlage_sha256": A.sha(vorlage)}


def kopf_ablegen(ordner: Path | str, vorlage: bytes | None, ziel: Path | str) -> dict[str, Any]:
    """Kopf bauen (`vorlage` None: `kopf_erzeugen` ohne Vorlage) und als `ggml-kopf.uds7` (Schema ggml-kopf, Quelle = config.json des
    Manifests) nach `ziel` legen, zurücklesen."""
    from uds7modell.ggml import KOPF_BEGLEIT, KOPF_INFO, SCHEMA_KOPF

    t0 = time.perf_counter()
    with A.Uds7Modell(ordner) as m:
        kopf, zahlen = kopf_bauen(m, vorlage) if vorlage is not None else kopf_erzeugen(m)
        d = ((m.manifest.get("quelle") or {}).get("dateien") or {}).get("config.json")
        if not d:
            raise Uds7ModellFehler(f"{m.name}: config.json nicht in den Quelldateien des Manifests")
        info = {"schema": SCHEMA_KOPF, "art": SCHEMA_KOPF_HF, "modell": m.name,
                "quelle": {"datei": "config.json", "bytes": int(d["bytes"]), "sha256": d["sha256"], "sha256_geprueft": True},
                "kopf": {"bytes": len(kopf), "sha256": A.sha(kopf)}, "tabelle": zahlen, "erzeugt": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    ziel = Path(ziel)
    groesse = nativ.packen({KOPF_BEGLEIT: np.frombuffer(kopf, dtype=np.uint8), KOPF_INFO: A.json_bytes(info)}, ziel)
    with nativ.Archiv(ziel) as a:
        if a.lesen(KOPF_BEGLEIT) != kopf or json.loads(a.lesen(KOPF_INFO).decode("utf-8")) != info:
            ziel.unlink(missing_ok=True)
            raise Uds7ModellFehler(f"{ziel.name}: Rücklesen weicht ab -- entfernt")
    return {**info, "archiv": {"name": str(ziel), "bytes": groesse, "sha256": A.datei_sha256(ziel)},
            "dauer_s": round(time.perf_counter() - t0, 3)}


__all__ = ["DICHT", "FAMILIEN", "MTP_EINZELN", "MTP_EXPERTEN", "SCHEMA_KOPF_HF", "VORTOKENISIERER", "eintraege", "familie", "groessen",
           "ist_hf", "kopf_ablegen", "kopf_bauen", "kopf_erzeugen", "kopf_moeglich", "mtp_schichten", "mtp_vorgabe", "umformen"]
