"""uds7modell -- Konverter und Lader für Sprachmodelle im UDS7-Format.

Konvertiert ein BF16-Modell (safetensors-Ordner oder GGUF) verlustfrei in UDS7 gchunk mit dem Profil Lesezeit (BXF2) und lädt es
direkt aus den Archiven: Experten je Route über einen Pager mit RAM- und Kartengrenze, Antworten mit der Chat-Vorlage der Quelle.
UDS7 kommt ausschließlich aus der nativen UDiSCo-Bibliothek (Systemanforderung: das UDiSCo-Werkzeug von
https://threadcore.de/udisco/). Einstieg: `python -m uds7modell --help`."""
from __future__ import annotations

__version__ = "0.2.5.dev0"

__all__ = ["__version__"]
