"""Bauart `inkling2_loop` (Inkling-2-Mini mit Schleifenkern; GGUF `general.architecture` inkling2_loop, config.json `inkling2_loop`).

Rechnet nur über den Rechenweg ggml (llama.cpp b13146 `src/models/inkling2-loop.cpp`, `src/models/inkling2.cpp`); einen eigenen
Python-Rechenweg gibt es nicht (`RECHENWEGE`, kein `Modell`). Gemeinsames siehe `uds7modell.bauarten.nur_ggml`.

Prüfung der Quelle nach der Referenz, nie geschätzt:

* Nur GGUF; die Tensoren `blk.<s>.*` belegen genau die physischen Schichten 0 .. `block_count` - 1.
* MoE ohne geteilten Experten: je Schicht `ffn_gate_up_exps` (gate und up fusioniert), `ffn_down_exps` und der Router `ffn_gate_inp`,
  erste Achse der Experten = `expert_count`, 0 < `expert_used_count` <= `expert_count`; getrennte `ffn_gate_exps`/`ffn_up_exps`,
  `*_shexp` oder `expert_shared_count` > 0 sind ein Fehler (der Konverter von b13146 lehnt `n_shared_experts` != 0 ab).
* Schleifenkern (`loop.start`, `loop.end`, `loop.count`, `loop.gate_rank`, optional `loop.varying`): 0 < start < end <= Schichten,
  start und end Vielfache von `attn_res.block_size`, mindestens 2 Durchläufe (variable Schleife: 1), gate_rank > 0, Cache-Plätze
  Schichten + (Durchläufe - 1) * (end - start) <= 512 (LLAMA_MAX_LAYERS). Je Kernschicht `loop_msg_query` (4 x Breite) und je q, k,
  v, ffn `*_ctrl_down` (rank x 2*Breite), `*_ctrl_gain` und `*_ctrl_forget` (Breite x rank); außerhalb des Kerns keine Schleifentensoren.
* Kein MTP im Haupt-GGUF: `nextn_predict_layers` > 0 lehnt b13146 für diese Bauart ab, `mtp.*`/`nextn` überspringt der Konverter; der
  Entwurf ist ein eigenes DSpark-GGUF (Bauart DFLASH). Vision ist ein eigenes mmproj (`clip`, projector_type `inkling2v`).

Zählung aus den Tensorformen: gesamt = alle Tensoren (die Kernschichten liegen einmal vor); aktiv je Durchlauf = alles außerhalb der
Experten und Schleifentensoren + k von n Experten je Schicht, ein Gang durch die physischen Schichten; aktiv effektiv = aktiv je
Durchlauf + (Durchläufe - 1) * (aktive Teile der Kernschichten + Schleifentensoren), so oft rechnet der Graph sie
(`inkling2-loop.cpp`: Durchgang 0 ohne Steuertensoren, jeder weitere über den Kern mit ihnen). Bei variabler Schleife ist `loop.count`
die Obergrenze; die Zahl gilt dann für die volle Durchlaufzahl."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from uds7modell.bauarten import nur_ggml as G
from uds7modell.fehler import BauartFehler

FAMILIE = "inkling2_loop"
GGUF_FAMILIE = "inkling2_loop"
RECHENWEGE = G.RECHENWEGE
#: Experten dieser Bauart (gate und up fusioniert) und Router
EXPERTEN = ("ffn_gate_up_exps", "ffn_down_exps")
ROUTER = G.ROUTER
#: in dieser Bauart unzulässig: getrennte gate/up-Experten und jeder geteilte Experte
FREMD = ("ffn_gate_exps", "ffn_up_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp")
#: Steuertensoren je Kernschicht: Nachrichtenabfrage und je q, k, v, ffn down/gain/forget
STEUERUNG = ("q", "k", "v", "ffn")
LOOP_SCHLUESSEL = ("loop.start", "loop.end", "loop.count", "loop.gate_rank")
#: llama-hparams.h LLAMA_MAX_LAYERS (b13146)
MAX_SCHICHTEN = 512


def _expert(name: str) -> bool:
    t = str(name).split(".")
    return len(t) == 4 and G.schicht(name) is not None and t[2] in EXPERTEN and t[3] == "weight"


def _loop(name: str) -> bool:
    return (G.teil(name) or "").startswith("loop_")


def schleife(md: dict[str, Any], n_schichten: int) -> dict[str, Any]:
    """Schleifenkern aus den Metadaten, geprüft wie `llama_model_inkling2_loop::load_arch_hparams`."""
    start, ende, durchlaeufe, rang = (int(G.md(md, GGUF_FAMILIE, k)) for k in LOOP_SCHLUESSEL)
    variabel = bool(md.get(f"{GGUF_FAMILIE}.loop.varying", False))
    block = int(G.md(md, GGUF_FAMILIE, "attn_res.block_size"))
    if block <= 0:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: attn_res.block_size {block}")
    if (durchlaeufe < (1 if variabel else 2) or rang <= 0 or not 0 < start < ende <= n_schichten or start % block or ende % block):
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: Schleifenkern [{start}, {ende}) mit Blockgröße {block}, {durchlaeufe} Durchläufen "
                           f"und gate_rank {rang} bei {n_schichten} Schichten ungültig")
    plaetze = n_schichten + (durchlaeufe - 1) * (ende - start)
    if plaetze > MAX_SCHICHTEN:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: {plaetze} Cache-Plätze über der Grenze {MAX_SCHICHTEN}")
    return {"start": start, "ende": ende, "durchlaeufe": durchlaeufe, "gate_rank": rang, "variabel": variabel, "cache_plaetze": plaetze}


def pruefen(md: dict[str, Any], formen: dict[str, Sequence[int]]) -> tuple[int, tuple[int, int], dict[str, Any]]:
    """(Schichten, (expert_count, expert_used_count), Schleife) nach Prüfung der ganzen Quelle."""
    n = G.schichten_pruefen(md, GGUF_FAMILIE, formen)
    if int(md.get(f"{GGUF_FAMILIE}.nextn_predict_layers", 0) or 0):
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: nextn_predict_layers {md[f'{GGUF_FAMILIE}.nextn_predict_layers']} -- MTP ist hier "
                           "ein eigenes DSpark-GGUF (DFLASH), im Haupt-GGUF lehnt llama.cpp b13146 es ab")
    mtp = sorted(str(x) for x in formen if str(x).startswith(("mtp.", "nextn.")) or ".nextn." in str(x))
    if mtp:
        raise BauartFehler(f"{FAMILIE}: MTP-Tensor im Haupt-GGUF ({mtp[0]}); der Entwurf ist ein eigenes DSpark-GGUF")
    if int(md.get(f"{GGUF_FAMILIE}.expert_shared_count", 0) or 0):
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: expert_shared_count {md[f'{GGUF_FAMILIE}.expert_shared_count']} -- die Bauart hat "
                           "keinen geteilten Experten")
    fremd = sorted(str(x) for x in formen if G.teil(x) in FREMD)
    if fremd:
        raise BauartFehler(f"{FAMILIE}: {fremd[0]} -- die Bauart hat nur ffn_gate_up_exps und ffn_down_exps, keinen geteilten Experten")
    n_exp, k = int(G.md(md, GGUF_FAMILIE, "expert_count")), int(G.md(md, GGUF_FAMILIE, "expert_used_count"))
    if not 0 < k <= n_exp:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: expert_used_count {k} bei expert_count {n_exp}")
    for s in range(n):
        for t in (*EXPERTEN, ROUTER):
            if f"blk.{s}.{t}.weight" not in formen:
                raise BauartFehler(f"{FAMILIE}: blk.{s}.{t}.weight fehlt")
    for name, f in formen.items():
        if _expert(name) and int(f[0]) != n_exp:
            raise BauartFehler(f"{name}: {f[0]} Experten statt expert_count {n_exp}")
    sch = schleife(md, n)
    breite = int(G.md(md, GGUF_FAMILIE, "embedding_length"))
    rang = sch["gate_rank"]
    soll: dict[str, tuple[int, ...]] = {}
    for s in range(sch["start"], sch["ende"]):
        soll[f"blk.{s}.loop_msg_query.weight"] = (len(STEUERUNG), breite)
        for c in STEUERUNG:
            soll[f"blk.{s}.loop_{c}_ctrl_down.weight"] = (rang, 2 * breite)
            soll[f"blk.{s}.loop_{c}_ctrl_gain.weight"] = (breite, rang)
            soll[f"blk.{s}.loop_{c}_ctrl_forget.weight"] = (breite, rang)
    for name, form in soll.items():
        if name not in formen:
            raise BauartFehler(f"{FAMILIE}: Schleifentensor {name} fehlt (Kern [{sch['start']}, {sch['ende']}))")
        if tuple(int(x) for x in formen[name]) != form:
            raise BauartFehler(f"{name}: Form {tuple(formen[name])} statt {form}")
    ueber = sorted(str(x) for x in formen if _loop(x) and x not in soll)
    if ueber:
        raise BauartFehler(f"{FAMILIE}: Schleifentensor außerhalb des Kerns [{sch['start']}, {sch['ende']}) ({ueber[0]})")
    return n, (n_exp, k), sch


def experten_regel(konfiguration: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Keine Expertenablage (Experten als ganze Tensoren, Rechenweg ggml); nur GGUF, die ganze Quelle geprüft."""
    G.nur_gguf(FAMILIE, GGUF_FAMILIE, tensoren)
    pruefen(konfiguration, {n: tuple(getattr(t, "form", t)) for n, t in tensoren.items()})
    return {}


def zaehlung(konfiguration: dict[str, Any], formen: dict[str, Sequence[int]]) -> dict[str, Any]:
    n, (n_exp, k), sch = pruefen(konfiguration, formen)
    p = {name: int(math.prod(f)) for name, f in formen.items()}
    gesamt = sum(p.values())
    exp = sum(v for name, v in p.items() if _expert(name))
    loop = sum(v for name, v in p.items() if _loop(name))

    def aktiv_schicht(s: int) -> int:
        return sum(v * k // n_exp if _expert(name) else v for name, v in p.items()
                   if G.schicht(name) == s and not _loop(name))

    je_schicht = sum(aktiv_schicht(s) for s in range(n))
    aussen = sum(v for name, v in p.items() if G.schicht(name) is None)
    aktiv = aussen + je_schicht
    kern = sum(aktiv_schicht(s) for s in range(sch["start"], sch["ende"]))
    effektiv = aktiv + (sch["durchlaeufe"] - 1) * (kern + loop)
    return {"parameter": gesamt, "parameter_experten": exp, "parameter_gerechnet": gesamt, "parameter_nur_abgelegt": 0,
            "parameter_schleife": loop, "parameter_aktiv": aktiv, "parameter_aktiv_effektiv": effektiv,
            "schleife": sch, "quelle": "Tensorformen der Quelle",
            "aktiv_regel": (f"ein Durchgang durch {n} Schichten: alle Tensoren außer Experten und Schleifentensoren + {k} von {n_exp} "
                            f"Experten je Schicht (expert_used_count)"),
            "aktiv_effektiv_regel": (f"aktiv + {sch['durchlaeufe'] - 1} weitere Durchläufe über den Kern [{sch['start']}, {sch['ende']}) "
                                     f"(aktive Kernteile + Schleifentensoren je Durchlauf, loop.count {sch['durchlaeufe']}"
                                     f"{', variabel: Obergrenze' if sch['variabel'] else ''})")}


__all__ = ["EXPERTEN", "FAMILIE", "FREMD", "GGUF_FAMILIE", "LOOP_SCHLUESSEL", "MAX_SCHICHTEN", "RECHENWEGE", "ROUTER", "STEUERUNG",
           "experten_regel", "pruefen", "schleife", "zaehlung"]
