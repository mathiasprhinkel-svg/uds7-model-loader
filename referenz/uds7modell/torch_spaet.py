"""torch erst beim ersten Gebrauch laden (Linux-Lauf 15.12.2026).

Der Rechenweg ggml (native Engine zuerst) braucht torch nicht: Laden über den Host `uds7_ggml`, Prompt aus der
Chat-Vorlage, Tokenizer der Quelle oder der GGUF-Vokabel, Ziehung bei temperature > 0 mit numpy (`lader.naechstes_np`). Ebenso
Konverter, Prüfen, Kopf und Plan. torch rechnet nur der eigene Python-Rechenweg (`rechenweg=eigen`), die Kartenwege auf torch-Strömen
und einige Gegenproben. In der Vorversion importierten `lader` und die Bauarten `qwen35`/`qwen35moe` torch beim Laden des Moduls; so lief
das Paket ohne torch nicht (WSL2 Ubuntu, 14.12.2026: `bauarten` importiert torch).

Ein Modul bindet `torch = spaet(globals(), "torch")` (bzw. `F = spaet(globals(), "F", "torch.nn.functional")`). Beim ersten
Attributzugriff wird das Modul importiert und der Name im Modul durch das echte Modul ersetzt; danach greift der Code ohne Umweg zu.
Fehlt torch, meldet der Zugriff `TorchFehlt` (ein `Uds7ModellFehler` und `ImportError`) mit dem Weg, der ohne torch läuft.
Vorgabewerte von Parametern dürfen torch nicht anfassen (sie werden beim Import ausgewertet): dort None und im Rumpf auflösen."""
from __future__ import annotations

import importlib
from typing import Any

from uds7modell.fehler import TorchFehlt


class Spaet:
    """Platzhalter für ein Modul, das erst beim ersten Attributzugriff importiert wird."""

    __slots__ = ("_g", "_modul", "_name")

    def __init__(self, g: dict[str, Any], name: str, modul: str) -> None:
        self._g, self._name, self._modul = g, name, modul

    def laden(self) -> Any:
        try:
            m = importlib.import_module(self._modul)
        except ImportError as f:
            raise TorchFehlt(f"{self._modul} fehlt ({f}): der eigene Python-Rechenweg (rechenweg=eigen), die Kartenwege über torch "
                             "und die torch-Gegenproben brauchen torch; der Rechenweg ggml (Host uds7_ggml), Konverter und Prüfen "
                             "laufen ohne (torch über den Zusatz uds7modell[torch])") from f
        if self._g.get(self._name) is self:
            self._g[self._name] = m
        return m

    def __getattr__(self, attr: str) -> Any:
        return getattr(self.laden(), attr)

    def __repr__(self) -> str:
        return f"<{self._modul} (noch nicht geladen)>"


def spaet(g: dict[str, Any], name: str, modul: str | None = None) -> Any:
    """Platzhalter für `modul` (Vorgabe `name`), gebunden an den Namen `name` im Modul mit den globalen Namen `g`."""
    return Spaet(g, name, modul or name)


def wirklich(m: Any) -> Any:
    """Das echte Modul hinter einem Platzhalter (lädt es jetzt; ohne torch `TorchFehlt`), ein echtes Modul unverändert."""
    return m.laden() if isinstance(m, Spaet) else m


def geladen() -> bool:
    """Ob torch in diesem Prozess importiert ist (Prüfung des Wegs ohne torch)."""
    import sys

    return sys.modules.get("torch") is not None


__all__ = ["Spaet", "TorchFehlt", "geladen", "spaet", "wirklich"]
