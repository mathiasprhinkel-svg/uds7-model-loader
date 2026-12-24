"""Bauart `qwen3vl` (Qwen3-VL dicht, Sprachteil; GGUF `general.architecture` qwen3vl, config.json `qwen3_vl`).

Rechnet nur über den Rechenweg ggml (llama.cpp b13146 `src/models/qwen3vl.cpp`): Aufmerksamkeit mit q/k-Norm, dichtes SwiGLU-MLP,
M-RoPE mit den Abschnitten `rope.dimension_sections` (`get_key_or_arr(..., 4, true)`: Pflicht, bis 4 Einträge). Kein eigener
Python-Rechenweg (`RECHENWEGE`, kein `Modell`). Prüfung und Zählung siehe `uds7modell.bauarten.nur_ggml`.

Befund am Ollama-Blob qwen3-vl:8b (22.12.2026, nur der Kopf gelesen): der Schlüssel `qwen3vl.rope.dimension_sections` fehlt, und die
459 Bildtensoren `v.*` liegen im selben Kopf (mit Namen, die nicht die von llama.cpp mtmd sind). Beides prüft die Bauart vor dem
Schreiben: ohne die Abschnitte und mit Bildtensoren im Sprach-Kopf lädt llama.cpp das Modell nicht. Der Weg ist `gguf-auszug`
(nur Text) mit `--schluessel qwen3vl.rope.dimension_sections=...` und einer Quellangabe; der Wert steht in der config.json des
Herstellers (`rope_scaling.mrope_section`) und wird nie geraten. Der Bildteil ist ein eigenes mmproj (`clip`)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from uds7modell.bauarten import nur_ggml as G
from uds7modell.fehler import BauartFehler

FAMILIE = "qwen3_vl"
GGUF_FAMILIE = "qwen3vl"
RECHENWEGE = G.RECHENWEGE
DICHT = True
#: Präfixe des Bild-/Projektorteils; im Sprach-Kopf ein Fehler (llama.cpp verlangt genau die Tensoren der Bauart)
BILD = ("v.", "mm.")
ABSCHNITTE = "rope.dimension_sections"


def abschnitte(md: dict[str, Any]) -> list[int]:
    """M-RoPE-Abschnitte aus den Metadaten: Pflicht, Liste ganzer Zahlen >= 0 mit höchstens 4 Einträgen."""
    schluessel = f"{GGUF_FAMILIE}.{ABSCHNITTE}"
    if schluessel not in md:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: Metadatum {schluessel} fehlt (llama.cpp verlangt es; Ollama schreibt es nicht). Weg: "
                           f"gguf-auszug --schluessel {schluessel}=a,b,c --schluessel-quelle <Herkunft>, Wert aus der config.json des "
                           "Herstellers (rope_scaling.mrope_section)")
    w = md[schluessel]
    werte = list(w) if isinstance(w, (list, tuple)) else [w]
    if not 0 < len(werte) <= 4 or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in werte):
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: {schluessel} = {w!r}, erwartet 1 bis 4 ganze Zahlen >= 0")
    return [int(x) for x in werte]


def pruefen(md: dict[str, Any], namen: Sequence[str] | set[str] | dict[str, Any]) -> int:
    G.dicht_pruefen(FAMILIE, namen)
    bild = sorted(str(n) for n in namen if str(n).startswith(BILD))
    if bild:
        raise BauartFehler(f"{FAMILIE}: {len(bild)} Bildtensoren im Sprach-Kopf ({bild[0]}); erst gguf-auszug (nur Text), der Bildteil "
                           "ist ein eigenes mmproj")
    n = G.schichten_pruefen(md, GGUF_FAMILIE, namen)
    abschnitte(md)
    return n


def experten_regel(konfiguration: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Dicht: keine Experten; nur GGUF, Bildteil, Schichten und M-RoPE-Abschnitte geprüft."""
    G.nur_gguf(FAMILIE, GGUF_FAMILIE, tensoren)
    pruefen(konfiguration, tensoren)
    return {}


def zaehlung(konfiguration: dict[str, Any], formen: dict[str, Sequence[int]]) -> dict[str, Any]:
    pruefen(konfiguration, formen)
    return G.zaehlung(formen)


__all__ = ["ABSCHNITTE", "BILD", "DICHT", "FAMILIE", "GGUF_FAMILIE", "RECHENWEGE", "abschnitte", "experten_regel", "pruefen", "zaehlung"]
