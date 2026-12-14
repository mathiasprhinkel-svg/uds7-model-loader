"""Bauart `qwen3moe` (Qwen3-MoE, etwa qwen3:30b-a3b und qwen3-coder:30b-a3b aus Ollama; GGUF `general.architecture` qwen3moe,
config.json `qwen3_moe`).

Ergänzt neben Qwen3.5/3.6-MoE die älteren Qwen3-MoE-Modelle aus Ollama für Lader und Konverter. Rechnet nur über den Rechenweg ggml
(llama.cpp b13146 `src/models/qwen3moe.cpp`): Aufmerksamkeit mit q/k-Norm, 128 Experten ohne geteilten Experten. Kein eigener
Python-Rechenweg (`RECHENWEGE`, kein `Modell`). Prüfung und Zählung siehe `uds7modell.bauarten.nur_ggml`; Kopfprobe 13.12.2026
(qwen3:30b-a3b): 48 Schichten, expert_count 128, expert_used_count 8, 579 Tensoren, je Schicht `ffn_{gate,up,down}_exps` und
`ffn_gate_inp`."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from uds7modell.bauarten import nur_ggml as G

FAMILIE = "qwen3_moe"
GGUF_FAMILIE = "qwen3moe"
RECHENWEGE = G.RECHENWEGE


def experten_regel(konfiguration: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Keine Expertenablage (Experten als ganze Tensoren, Rechenweg ggml); nur GGUF, Schichten und Experten geprüft."""
    G.nur_gguf(FAMILIE, GGUF_FAMILIE, tensoren)
    formen = {n: tuple(getattr(t, "form", t)) for n, t in tensoren.items()}
    G.moe_pruefen(FAMILIE, GGUF_FAMILIE, konfiguration, formen, G.schichten_pruefen(konfiguration, GGUF_FAMILIE, formen))
    return {}


def zaehlung(konfiguration: dict[str, Any], formen: dict[str, Sequence[int]]) -> dict[str, Any]:
    n = G.schichten_pruefen(konfiguration, GGUF_FAMILIE, formen)
    return G.zaehlung(formen, moe=G.moe_pruefen(FAMILIE, GGUF_FAMILIE, konfiguration, formen, n))


__all__ = ["FAMILIE", "GGUF_FAMILIE", "RECHENWEGE", "experten_regel", "zaehlung"]
