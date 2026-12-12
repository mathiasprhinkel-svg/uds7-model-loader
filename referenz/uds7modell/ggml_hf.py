"""Rechenweg ggml für Modelle aus safetensors ( BF16).

Ein UDS7-Modell aus safetensors (etwa Qwen3.6-35B-A3B BF16) rechnet über denselben Host `uds7_ggml` wie ein Modell aus einer GGUF:
der Host baut aus einem GGUF-Kopf das llama-Modell und schreibt jeden Tensor im Rückruf aus den UDS7-Archiven in die ggml-Puffer, ohne
GGUF-Datei auf der Platte. Für safetensors fehlt der Kopf der Quelle; dieses Modul bildet ihn:

* Namen: safetensors -> GGUF-Namen der Familie (qwen3_5_moe -> qwen35moe), wie `convert_hf_to_gguf.py` von llama.cpp b13146 (MIT,
  extern: `conversion/qwen.py`, Klassen Qwen2MoeModel, Qwen3NextModel, _LinearAttentionVReorderBase, Qwen3_5MoeTextModel).
* Typen: wie der Konverter mit `--outtype bf16` (`_tensor_requires_f32`): 1D-Tensoren, `*_norm.weight`, `ffn_gate_inp`,
  `ffn_gate_inp_shexp` und `ssm_conv1d` als F32, alles andere BF16 wie in der Quelle.
* Umformungen (der Host rechnet sie nativ beim Laden, Planzeile `U`): BF16 -> F32, `+1` auf den Normgewichten (außer
  `linear_attn.norm`), `-exp(A_log)`, und die Umordnung der V-Köpfe von gruppiert (je K-Kopf) nach gekachelt (`zeilen`, `spalten`)
  für `in_proj_qkv` (nur der V-Teil), `in_proj_z`, `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d` (V-Teil) und `out_proj`
  (Spalten). Die Experten (gate, up, down je Experte) liegen schon wie in der GGUF (Planzeile `E`), alles übrige unverändert (`T`).
* Schlüssel des Kopfs: aus dem Kopf einer GGUF desselben Grundmodells (Vorlage, etwa der Q3_K_S-Kopf), `general.file_type` auf
  MOSTLY_BF16, ohne `quantize.*`. Geprüft gegen das BF16-Modell: Familie, die Größen aus `config.json`, das Vokabular Token für Token
  gegen `tokenizer.json`, und die Tensortabelle der Vorlage hat genau dieselben Namen und Formen wie die Abbildung (733 Tensoren).
  Die Schlüssel selbst aus `config.json` und `tokenizer.json` zu erzeugen (ohne Vorlage) ist offen.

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
FAMILIEN = {"qwen3_5_moe": "qwen35moe"}
PRAEFIX = "model.language_model."
#: GGUF-Typnummern (ggml_type) und llama_ftype MOSTLY_BF16
TYP_F32, TYP_BF16 = 0, 30
FTYPE_BF16 = 32
#: Tensoren, die der Konverter immer als F32 schreibt (außer 1D und *_norm.weight)
F32_NAMEN = re.compile(r"(^|\.)(ffn_gate_inp|ffn_gate_inp_shexp|ssm_conv1d)\.weight$")
#: Größen der Vorlage, die zur config.json passen müssen (GGUF-Schlüssel ohne Familie -> Schlüssel der config.json)
GROESSEN = {"block_count": "num_hidden_layers", "embedding_length": "hidden_size", "expert_count": "num_experts",
            "expert_used_count": "num_experts_per_tok", "expert_feed_forward_length": "moe_intermediate_size",
            "expert_shared_feed_forward_length": "shared_expert_intermediate_size", "attention.head_count": "num_attention_heads",
            "attention.head_count_kv": "num_key_value_heads", "attention.key_length": "head_dim", "attention.value_length": "head_dim",
            "ssm.conv_kernel": "linear_conv_kernel_dim", "ssm.state_size": "linear_key_head_dim", "ssm.group_count": "linear_num_key_heads",
            "ssm.time_step_rank": "linear_num_value_heads", "full_attention_interval": "full_attention_interval"}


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


def eintraege(m: A.Uds7Modell) -> dict[str, dict[str, Any]]:
    """Je GGUF-Tensor: Typ, Form (äußere Achse zuerst), Bytes in ggml, Herkunft und Umformung. `art` T (unverändert aus dem
    Tensorarchiv), U (umgeformt: `op` für den Host), E (Expertenrolle einer Schicht). Bild- und MTP-Tensoren der Quelle gehören nicht
    zum Sprachmodell und bleiben außen vor (`uebrig`)."""
    if not ist_hf(m):
        raise Uds7ModellFehler(f"{m.name}: kein safetensors-Modell einer bekannten Familie ({', '.join(FAMILIEN)})")
    hp = text_konfiguration(m)
    regeln = _regeln(hp)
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
        else:
            continue   # model.visual.*, mtp.*: nicht Teil des Sprachmodells
        form = _form(gname, [int(x) for x in e["form"]])
        typ = _typ(gname, form)
        werte = int(np.prod(form)) if form else 1
        op = ([] if typ == TYP_BF16 else ["f32"]) + ops
        if gname in aus:
            raise Uds7ModellFehler(f"{n}: GGUF-Name {gname} doppelt")
        if "teile" in e:   # Repository 0.2: in Teilarchiven -- unverändert als Planzeile S (Host Fassung 16), umgeformt nicht möglich
            if op:
                raise Uds7ModellFehler(f"{n}: in {len(e['teile'])} Teilarchiven und umgeformt ({','.join(op)}) -- der Host formt nur "
                                       f"ungeteilte Quellen um (Planzeile U); mit größerer --max-datei neu konvertieren")
            aus[gname] = {"dtype": "BF16", "typ": typ, "form": form, "bytes": werte * 2, "art": "S", "quelle": n,
                          "teile": [{"archiv": t["archiv"], "mitglied": t["mitglied"], "bytes": int(t["bytes"])} for t in A.teile(e)],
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
    from uds7modell.ggml import _kopf_teile, kopf_tabelle

    fam = familie(m)
    version, kv, tab, ausr = _kopf_teile(vorlage)
    w = {k: v for k, _, v in kv}
    if w.get("general.architecture") != fam:
        raise Uds7ModellFehler(f"Vorlage: Familie {w.get('general.architecture')} statt {fam}")
    hp = text_konfiguration(m)
    abw = {k: (w.get(f"{fam}.{k}"), hp.get(c)) for k, c in GROESSEN.items() if hp.get(c) is not None and w.get(f"{fam}.{k}") != hp.get(c)}
    if abw:
        raise Uds7ModellFehler(f"Vorlage passt nicht zur config.json: {abw}")
    vok, vok_v = _vokabular(m), list(w.get("tokenizer.ggml.tokens") or [])
    n_emb = next(int(e["form"][0]) for e in m.manifest["tensoren"] if e["name"].endswith("embed_tokens.weight"))
    if vok_v[:len(vok)] != vok or len(vok_v) != n_emb:
        erst = next((i for i, (a, b) in enumerate(zip(vok_v, vok)) if a != b), None)
        raise Uds7ModellFehler(f"Vorlage: Vokabular weicht von tokenizer.json ab ({len(vok_v)} gegen {len(vok)} Token, Einbettung {n_emb} "
                               f"Zeilen, erste Abweichung bei {erst})")
    soll = eintraege(m)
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

    def pad(n: int) -> int:
        return (n + ausr - 1) // ausr * ausr

    aus = bytearray(b"GGUF" + struct.pack("<I", version) + struct.pack("<Q", len(tab)) + struct.pack("<Q", len(neu_kv)))
    aus += b"".join(neu_kv)
    pos = 0
    for name, _, _, _ in tab:
        e = soll[name]
        b = name.encode("utf-8")
        ne = list(reversed(e["form"]))
        aus += (struct.pack("<Q", len(b)) + b + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne)
                + struct.pack("<I", e["typ"]) + struct.pack("<Q", pos))
        pos += pad(e["bytes"])
    aus += b"\0" * ((-len(aus)) % ausr)
    kopf = bytes(aus)
    pruef = {t["name"]: t for t in kopf_tabelle(kopf)}
    falsch = [n for n, e in soll.items() if (pruef[n]["dtype"], pruef[n]["form"], pruef[n]["bytes"]) != (e["dtype"], e["form"], e["bytes"])]
    if falsch:
        raise Uds7ModellFehler(f"Kopf: Rücklesen weicht ab ({falsch[:3]})")
    arten: dict[str, int] = {}
    for e in soll.values():
        arten[e["art"]] = arten.get(e["art"], 0) + 1
    return kopf, {"tensoren": len(soll), "arten": arten, "tensor_bytes": sum(e["bytes"] for e in soll.values()),
                  "f32": sum(1 for e in soll.values() if e["typ"] == TYP_F32), "entfernt": weg, "vokabular": len(vok_v),
                  "vorlage_sha256": A.sha(vorlage)}


def kopf_ablegen(ordner: Path | str, vorlage: bytes, ziel: Path | str) -> dict[str, Any]:
    """Kopf bauen und als `ggml-kopf.uds7` (Schema ggml-kopf, Quelle = config.json des Manifests) nach `ziel` legen, zurücklesen."""
    from uds7modell.ggml import KOPF_BEGLEIT, KOPF_INFO, SCHEMA_KOPF

    t0 = time.perf_counter()
    with A.Uds7Modell(ordner) as m:
        kopf, zahlen = kopf_bauen(m, vorlage)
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


__all__ = ["FAMILIEN", "SCHEMA_KOPF_HF", "eintraege", "familie", "ist_hf", "kopf_ablegen", "kopf_bauen", "umformen"]
