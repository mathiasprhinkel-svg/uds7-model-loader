"""Fehlerarten des Moduls: jeder Fehler nennt seinen Grund; nichts wird still übergangen."""
from __future__ import annotations


class Uds7ModellFehler(ValueError):
    """Quelle, Ziel, Archiv oder Manifest ungültig -- abgelehnt, nichts überschrieben."""


class BauartFehler(Uds7ModellFehler):
    """Die Bauart hat keinen Lader im Register oder passt nicht zu ihm."""


class QuellFehler(Uds7ModellFehler):
    """Quelle unvollständig, widersprüchlich oder nicht unterstützt."""


class IntegrityError(Uds7ModellFehler):
    """Ein Archiv des Modells ist beschädigt: eine Prüfsumme (Manifest, Chunk oder Mitglied) oder Länge stimmt nicht."""


class TorchFehlt(Uds7ModellFehler, ImportError):
    """torch fehlt, der gewählte Weg braucht es (eigener Python-Rechenweg, Kartenwege über torch, Gegenproben); der Rechenweg ggml,
    Konverter und Prüfen laufen ohne (`uds7modell.torch_spaet`)."""


class TabellenFehler(Uds7ModellFehler):
    """Die Expertentabelle meldet Fehlerbits (1 Nummer außerhalb, 2 Experte fehlt): die Antwort ist verworfen."""

    def __init__(self, bits: int, text: str) -> None:
        super().__init__(text)
        self.bits = int(bits)


__all__ = ["BauartFehler", "IntegrityError", "QuellFehler", "TabellenFehler", "TorchFehlt", "Uds7ModellFehler"]
