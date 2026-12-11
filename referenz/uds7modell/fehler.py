"""Fehlerarten des Moduls: jeder Fehler nennt seinen Grund; nichts wird still übergangen."""
from __future__ import annotations


class Uds7ModellFehler(ValueError):
    """Quelle, Ziel, Archiv oder Manifest ungültig -- abgelehnt, nichts überschrieben."""


class BauartFehler(Uds7ModellFehler):
    """Die Bauart hat keinen Lader im Register oder passt nicht zu ihm."""


class QuellFehler(Uds7ModellFehler):
    """Quelle unvollständig, widersprüchlich oder nicht unterstützt."""


class TabellenFehler(Uds7ModellFehler):
    """Die Expertentabelle meldet Fehlerbits (1 Nummer außerhalb, 2 Experte fehlt): die Antwort ist verworfen."""

    def __init__(self, bits: int, text: str) -> None:
        super().__init__(text)
        self.bits = int(bits)


__all__ = ["BauartFehler", "QuellFehler", "TabellenFehler", "Uds7ModellFehler"]
