"""Bauart-Register: Familie aus config.json (`model_type` der text_config, ohne `_text`) -> Modul mit `experten_regel`, `Modell`.

Eine Bauart ohne Eintrag lässt sich konvertieren und prüfen (alle Tensoren in den Tensorarchiven, kein Pager), aber nicht rechnen:
der Lader meldet `BauartFehler` mit Grund. Eine Bauart mit `RECHENWEGE = ("ggml")` (qwen4exp; qwen3moe, qwen2, qwen3vl und inkling2_loop mit dem Gemeinsamen in `nur_ggml`) hat kein `Modell`: sie liefert dem
Konverter Ablage und Zählung (`zaehlung(konfiguration, formen)`), gerechnet wird nur über den Rechenweg ggml. Eine neue Bauart braucht ein Modul hier mit `FAMILIE`, `experten_regel(konfiguration,
tensoren) -> {schicht: {...}}` (oder leer) und `Modell(gewichte, geraet=, rechnen=)` mit `neuer_zustand()` und `vorwaerts(ids,
zustand)`.

Bild- und Audiomodelle: je Familie ein Eintrag (`MedienBauart`) mit Prüfung der
Tensornamen und Zählung je Komponente, ohne Rechenweg (`RECHENWEGE` leer); erkannt an `general.architecture` oder den Tensornamen
(`erkennen`), auch ohne config.json und Tokenizer. Der Lader liefert sie als Zustand (`uds7modell.medien`)."""
from __future__ import annotations

from types import ModuleType
from typing import Any

from uds7modell.bauarten import inkling2_loop, medien, qwen2, qwen3moe, qwen3vl, qwen4exp, qwen35, qwen35moe
from uds7modell.fehler import BauartFehler

#: Familie aus config.json bzw. GGUF `general.architecture` -> Modul
BAUARTEN: dict[str, Any] = {qwen35moe.FAMILIE: qwen35moe, qwen35moe.GGUF_FAMILIE: qwen35moe,
                             qwen35.FAMILIE: qwen35, qwen35.GGUF_FAMILIE: qwen35,
                             qwen4exp.FAMILIE: qwen4exp, qwen4exp.GGUF_FAMILIE: qwen4exp,
                             qwen3moe.FAMILIE: qwen3moe, qwen3moe.GGUF_FAMILIE: qwen3moe,
                             qwen2.FAMILIE: qwen2,
                             inkling2_loop.FAMILIE: inkling2_loop,
                             qwen3vl.FAMILIE: qwen3vl, qwen3vl.GGUF_FAMILIE: qwen3vl,
                             **medien.NACH_FAMILIE}



def holen(familie: str | None) -> Any:
    return BAUARTEN.get(familie or "")


def art(modul: Any) -> str | None:
    """`bild` oder `audio` für eine Medienbauart, `sprache` für die übrigen Einträge, None ohne Eintrag."""
    if modul is None:
        return None
    return str(getattr(modul, "ART", "sprache"))


def ist_medien(modul: Any) -> bool:
    return bool(getattr(modul, "MEDIEN", False))


def bekannt() -> list[str]:
    return sorted(BAUARTEN)


def rechenwege(modul: Any) -> tuple[str, ...]:
    """Rechenwege einer Bauart: `RECHENWEGE` des Moduls (etwa qwen4exp: nur ggml), sonst python und ggml; ohne Modul keiner."""
    if modul is None:
        return ()
    return tuple(getattr(modul, "RECHENWEGE", ("python", "ggml")))


def python_lader(familie: str | None) -> ModuleType:
    """Bauart mit eigenem Python-Rechenweg (`Modell`); sonst `BauartFehler` mit Grund."""
    modul = holen(familie)
    if modul is None:
        raise BauartFehler(f"Bauart {familie!r} ohne Lader (bekannt: {', '.join(bekannt())})")
    if ist_medien(modul):
        raise BauartFehler(f"Bauart {familie!r} ist ein {modul.ART}modell ({modul.TITEL}): kein Antwort-Rechenweg; die Tensoren lädt "
                           f"uds7modell.medien.zustand bitgleich; ggml direkt aus UDS7: {modul.rechenweg_text()}")
    if "python" not in rechenwege(modul) or not hasattr(modul, "Modell"):
        raise BauartFehler(f"Bauart {familie!r} rechnet nur über den Rechenweg {', '.join(rechenwege(modul))} "
                           "(tempo rechenweg=ggml); einen eigenen Python-Rechenweg gibt es dafür nicht")
    return modul


__all__ = ["BAUARTEN", "BauartFehler", "art", "bekannt", "holen", "ist_medien", "medien", "python_lader", "rechenwege"]
