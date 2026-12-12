"""Bauart-Register: Familie aus config.json (`model_type` der text_config, ohne `_text`) -> Modul mit `experten_regel`, `Modell`.

Eine Bauart ohne Eintrag lässt sich konvertieren und prüfen (alle Tensoren in den Tensorarchiven, kein Pager), aber nicht rechnen:
der Lader meldet `BauartFehler` mit Grund. Eine Bauart mit `RECHENWEGE = ("ggml")` (qwen4exp) hat kein `Modell`: sie liefert dem
Konverter Ablage und Zählung (`zaehlung(konfiguration, formen)`), gerechnet wird nur über den Rechenweg ggml. Eine neue Bauart braucht ein Modul hier mit `FAMILIE`, `experten_regel(konfiguration,
tensoren) -> {schicht: {...}}` (oder leer) und `Modell(gewichte, geraet=, rechnen=)` mit `neuer_zustand()` und `vorwaerts(ids,
zustand)`."""
from __future__ import annotations

from types import ModuleType

from uds7modell.bauarten import qwen4exp, qwen35, qwen35moe
from uds7modell.fehler import BauartFehler

#: Familie aus config.json bzw. GGUF `general.architecture` -> Modul
BAUARTEN: dict[str, ModuleType] = {qwen35moe.FAMILIE: qwen35moe, qwen35moe.GGUF_FAMILIE: qwen35moe,
                                   qwen35.FAMILIE: qwen35, qwen35.GGUF_FAMILIE: qwen35,
                                   qwen4exp.FAMILIE: qwen4exp, qwen4exp.GGUF_FAMILIE: qwen4exp}



def holen(familie: str | None) -> ModuleType | None:
    return BAUARTEN.get(familie or "")


def bekannt() -> list[str]:
    return sorted(BAUARTEN)


def rechenwege(modul: ModuleType | None) -> tuple[str, ...]:
    """Rechenwege einer Bauart: `RECHENWEGE` des Moduls (etwa qwen4exp: nur ggml), sonst python und ggml; ohne Modul keiner."""
    if modul is None:
        return ()
    return tuple(getattr(modul, "RECHENWEGE", ("python", "ggml")))


def python_lader(familie: str | None) -> ModuleType:
    """Bauart mit eigenem Python-Rechenweg (`Modell`); sonst `BauartFehler` mit Grund."""
    modul = holen(familie)
    if modul is None:
        raise BauartFehler(f"Bauart {familie!r} ohne Lader (bekannt: {', '.join(bekannt())})")
    if "python" not in rechenwege(modul) or not hasattr(modul, "Modell"):
        raise BauartFehler(f"Bauart {familie!r} rechnet nur über den Rechenweg {', '.join(rechenwege(modul))} "
                           "(tempo rechenweg=ggml); einen eigenen Python-Rechenweg gibt es dafür nicht")
    return modul


__all__ = ["BAUARTEN", "BauartFehler", "bekannt", "holen", "python_lader", "rechenwege"]
