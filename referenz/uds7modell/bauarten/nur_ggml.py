"""Gemeinsames der Bauarten, die nur über den Rechenweg ggml rechnen: `qwen3moe` (Qwen3-MoE, etwa qwen3:30b-a3b, qwen3-coder:30b-a3b) und `qwen2` (Qwen2/2.5 dicht,
etwa qwen2.5-coder). llama.cpp b13146 kennt beide Architekturen (`src/models/qwen3moe.cpp`, `src/models/qwen2.cpp`); einen eigenen
Python-Rechenweg gibt es dafür nicht (Aufmerksamkeit mit q/k-Norm bzw. Bias und gewöhnlichem RoPE statt der Bausteine von qwen35).

Die Bauart liefert dem Konverter Prüfung und Zählung, nie geschätzt:

* Nur GGUF-Quellen: eine safetensors-Quelle (Herstellerordner) hat noch keine Abbildung auf die GGUF-Namen von llama.cpp.
* Schichten: die Tensoren `blk.<s>.*` müssen genau die Schichten 0 .. `block_count` - 1 belegen.
* Experten bleiben ganze Tensoren in den Tensorarchiven (`experten_regel` leer), so wie der Rechenweg ggml sie liest (wie qwen4exp).
* MoE-Bauart: jede Schicht trägt `ffn_{gate,up,down}_exps` und den Router `ffn_gate_inp`, erste Achse = `expert_count`;
  aktiv je Token = alles außer Experten + `expert_used_count` von `expert_count` Experten je Schicht.
* Dichte Bauart: Experten-, Router- und Shared-Expert-Tensoren sind ein Fehler (MoE-Kopf in dichter Bauart); aktiv = gesamt."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from uds7modell.fehler import BauartFehler

#: Rechenwege dieser Bauarten (der Lader lehnt den Python-Weg mit Grund ab)
RECHENWEGE = ("ggml",)
EXPERTEN = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
ROUTER = "ffn_gate_inp"
#: Kennzeichen eines MoE-Kopfs (Experten, Router, geteilter Experte); in einer dichten Bauart ein Fehler
MOE_TEILE = (*EXPERTEN, ROUTER, "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp")


def ist_gguf(namen: Any) -> bool:
    return "token_embd.weight" in namen or any(str(n).startswith("blk.") for n in namen)


def schicht(name: str) -> int | None:
    t = str(name).split(".")
    return int(t[1]) if len(t) > 2 and t[0] == "blk" and t[1].isdecimal() else None


def teil(name: str) -> str | None:
    """`ffn_gate_exps` für `blk.3.ffn_gate_exps.weight`; None außerhalb der Schichten."""
    t = str(name).split(".")
    return t[2] if schicht(name) is not None else None


def ist_experte(name: str) -> bool:
    t = str(name).split(".")
    return len(t) == 4 and schicht(name) is not None and t[2] in EXPERTEN and t[3] == "weight"


def nur_gguf(familie: str, gguf_familie: str, tensoren: Any) -> None:
    if not ist_gguf(tensoren):
        raise BauartFehler(f"{familie}: nur GGUF-Quellen ({gguf_familie}); safetensors haben noch keine Abbildung auf llama.cpp")


def md(metadaten: dict[str, Any], gguf_familie: str, k: str) -> Any:
    schluessel = f"{gguf_familie}.{k}"
    if schluessel not in metadaten:
        raise BauartFehler(f"GGUF {gguf_familie}: Metadatum {schluessel} fehlt")
    return metadaten[schluessel]


def schichten_pruefen(metadaten: dict[str, Any], gguf_familie: str, namen: Sequence[str] | set[str]) -> int:
    """`block_count` gegen die Schichten der Tensornamen; Rückgabe die Schichtzahl."""
    n = int(md(metadaten, gguf_familie, "block_count"))
    da = {s for x in namen if (s := schicht(x)) is not None}
    if da != set(range(n)):
        fehlt, zuviel = sorted(set(range(n)) - da), sorted(da - set(range(n)))
        raise BauartFehler(f"GGUF {gguf_familie}: block_count {n}, Tensoren belegen {len(da)} Schichten "
                           f"(fehlt {fehlt[:3]}, über der Zahl {zuviel[:3]})")
    return n


def dicht_pruefen(familie: str, namen: Sequence[str] | set[str]) -> None:
    moe = sorted(str(x) for x in namen if teil(x) in MOE_TEILE)
    if moe:
        raise BauartFehler(f"{familie}: dichte Bauart, aber Experten-/Routertensoren in der Quelle ({moe[0]})")


def moe_pruefen(familie: str, gguf_familie: str, metadaten: dict[str, Any], formen: dict[str, Sequence[int]], n_schichten: int
                ) -> tuple[int, int]:
    """(expert_count, expert_used_count) nach Prüfung: 0 < k <= n, je Schicht alle drei Expertentensoren und der Router, erste Achse
    der Expertentensoren = expert_count."""
    n_exp, k = int(md(metadaten, gguf_familie, "expert_count")), int(md(metadaten, gguf_familie, "expert_used_count"))
    if not 0 < k <= n_exp:
        raise BauartFehler(f"GGUF {gguf_familie}: expert_used_count {k} bei expert_count {n_exp}")
    for s in range(n_schichten):
        for t in (*EXPERTEN, ROUTER):
            if f"blk.{s}.{t}.weight" not in formen:
                raise BauartFehler(f"{familie}: MoE-Bauart, aber blk.{s}.{t}.weight fehlt (dichter Kopf in MoE-Bauart?)")
    for n, f in formen.items():
        if ist_experte(n) and int(f[0]) != n_exp:
            raise BauartFehler(f"{n}: {f[0]} Experten statt expert_count {n_exp}")
    return n_exp, k


def zaehlung(formen: dict[str, Sequence[int]], *, moe: tuple[int, int] | None = None) -> dict[str, Any]:
    """Zählung aus den Tensorformen: gesamt = gerechnet (diese Bauarten legen nichts nur ab); aktiv dicht = gesamt, MoE = alles außer
    Experten + k von n Experten je Schicht."""
    p = {n: int(math.prod(f)) for n, f in formen.items()}
    gesamt = sum(p.values())
    exp = sum(v for n, v in p.items() if ist_experte(n))
    aus: dict[str, Any] = {"parameter": gesamt, "parameter_experten": exp, "parameter_gerechnet": gesamt, "parameter_nur_abgelegt": 0,
                           "quelle": "Tensorformen der Quelle"}
    if moe is None:
        aus.update(parameter_aktiv=gesamt, aktiv_regel="dicht: alle Tensoren")
    else:
        n_exp, k = moe
        aus.update(parameter_aktiv=gesamt - exp + exp * k // n_exp,
                   aktiv_regel=f"alle Tensoren außer Experten + {k} von {n_exp} Experten je Schicht (expert_used_count)")
    return aus


__all__ = ["EXPERTEN", "MOE_TEILE", "RECHENWEGE", "ROUTER", "dicht_pruefen", "ist_experte", "ist_gguf", "md", "moe_pruefen",
           "nur_gguf", "schicht", "schichten_pruefen", "teil", "zaehlung"]
