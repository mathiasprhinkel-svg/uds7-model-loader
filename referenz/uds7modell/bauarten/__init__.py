"""Bauart-Register: Familie aus config.json (`model_type` der text_config, ohne `_text`) -> Modul mit `experten_regel`, `Modell`.

Eine Bauart ohne Eintrag lässt sich konvertieren und prüfen (alle Tensoren in den Tensorarchiven, kein Pager), aber nicht rechnen:
der Lader meldet `BauartFehler` mit Grund. Eine neue Bauart braucht ein Modul hier mit `FAMILIE`, `experten_regel(konfiguration,
tensoren) -> {schicht: {...}}` (oder leer) und `Modell(gewichte, geraet=, rechnen=)` mit `neuer_zustand()` und `vorwaerts(ids,
zustand)`."""
from __future__ import annotations

from types import ModuleType

from uds7modell.bauarten import qwen35, qwen35moe
from uds7modell.fehler import BauartFehler

#: Familie aus config.json bzw. GGUF `general.architecture` -> Modul
BAUARTEN: dict[str, ModuleType] = {qwen35moe.FAMILIE: qwen35moe, qwen35moe.GGUF_FAMILIE: qwen35moe,
                                   qwen35.FAMILIE: qwen35, qwen35.GGUF_FAMILIE: qwen35}



def holen(familie: str | None) -> ModuleType | None:
    return BAUARTEN.get(familie or "")


def bekannt() -> list[str]:
    return sorted(BAUARTEN)


__all__ = ["BAUARTEN", "BauartFehler", "bekannt", "holen"]
