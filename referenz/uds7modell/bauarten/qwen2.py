"""Bauart `qwen2` (Qwen2/Qwen2.5 dicht, etwa qwen2.5-coder:14b/1.5b/0.5b aus Ollama; GGUF `general.architecture` qwen2, config.json
`qwen2`).

Ergänzt neben Qwen3.5/3.8 die älteren dichten Qwen-Modelle aus Ollama für Lader und Konverter. Rechnet nur über den Rechenweg ggml
(llama.cpp b13146 `src/models/qwen2.cpp`): Aufmerksamkeit mit Bias in q/k/v, dichtes SwiGLU-MLP; ohne `output.weight` (gebundene
Einbettung, etwa qwen2.5-coder:0.5b) rechnet llama.cpp den Kopf mit der Einbettung. Kein eigener Python-Rechenweg (`RECHENWEGE`, kein
`Modell`). Prüfung und Zählung siehe `uds7modell.bauarten.nur_ggml`; ein MoE-Kopf (Experten, Router) ist hier ein Fehler."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from uds7modell.bauarten import nur_ggml as G

FAMILIE = "qwen2"
GGUF_FAMILIE = "qwen2"
RECHENWEGE = G.RECHENWEGE
#: dichte Bauart (Kennzeichen wie qwen35; die Zählung liefert `zaehlung` selbst)
DICHT = True


def experten_regel(konfiguration: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Dicht: keine Experten; nur GGUF, Schichten geprüft, Experten-/Routertensoren abgelehnt."""
    G.nur_gguf(FAMILIE, GGUF_FAMILIE, tensoren)
    G.dicht_pruefen(FAMILIE, tensoren)
    G.schichten_pruefen(konfiguration, GGUF_FAMILIE, tensoren)
    return {}


def zaehlung(konfiguration: dict[str, Any], formen: dict[str, Sequence[int]]) -> dict[str, Any]:
    G.dicht_pruefen(FAMILIE, formen)
    G.schichten_pruefen(konfiguration, GGUF_FAMILIE, formen)
    return G.zaehlung(formen)


__all__ = ["DICHT", "FAMILIE", "GGUF_FAMILIE", "RECHENWEGE", "experten_regel", "zaehlung"]
