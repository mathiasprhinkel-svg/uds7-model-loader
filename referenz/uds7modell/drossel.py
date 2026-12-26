"""Windows-Energiedrosselung für den eigenen Prozess abschalten.

Windows 11 lässt Prozesse ohne sichtbares Fenster im Energiesparmodus laufen (EcoQoS): niedrigerer CPU-Takt, sparsame Kerne. Ein Lader im
Hintergrund verliert damit Tempo, sobald die CPU mitrechnet (gemessen 26.12.2026, Qwen4-35B mit Ringpuffer: 58 bis 87 Token/s mit,
82 bis 83 ohne Drosselung). `abschalten` setzt nur ein Merkmal des eigenen Prozesses: kein Adminrecht, kein Energieplan, keine
Priorität, nichts Dauerhaftes. Andere Systeme bleiben unberührt."""
from __future__ import annotations

import os
import sys
from typing import Any

from uds7modell.fehler import Uds7ModellFehler

UMGEBUNG = "UDS7MODELL_DROSSELUNG"        # "an" = Windows darf drosseln (Akkubetrieb)
_PROCESS_POWER_THROTTLING = 4             # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
_EXECUTION_SPEED, _TIMER = 0x1, 0x4       # PROCESS_POWER_THROTTLING_EXECUTION_SPEED, _IGNORE_TIMER_RESOLUTION


def _setzen() -> None:
    """SetProcessInformation für den eigenen Prozess; OSError mit Windows-Fehlernummer, wenn Windows ablehnt."""
    import ctypes

    class Zustand(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("maske", ctypes.c_uint32), ("zustand", ctypes.c_uint32)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k.SetProcessInformation.restype = ctypes.c_int
    fehler = 0
    for maske in (_EXECUTION_SPEED | _TIMER, _EXECUTION_SPEED):   # Windows 10 kennt das Timer-Merkmal nicht
        z = Zustand(1, maske, 0)
        if k.SetProcessInformation(k.GetCurrentProcess(), _PROCESS_POWER_THROTTLING, ctypes.byref(z), ctypes.sizeof(z)):
            return
        fehler = ctypes.get_last_error()
    raise OSError(fehler, "SetProcessInformation(ProcessPowerThrottling)")


def abschalten(wahl: Any = None) -> dict[str, Any]:
    """Tempo `drosselung`: None = Vorgabe (abschalten), "aus" = abschalten, "an" = Windows überlassen; ohne Angabe gilt die
    Umgebungsvariable UDS7MODELL_DROSSELUNG. Ergebnis {"wert", "grund"} für den Ladestand; ein Fehlschlag hält das Laden nie an."""
    if wahl is None:
        wahl = os.environ.get(UMGEBUNG) or None
    if wahl not in (None, "an", "aus"):
        raise Uds7ModellFehler(f"drosselung {wahl!r}: 'an' oder 'aus'")
    if sys.platform != "win32":
        return {"wert": None, "grund": "nur Windows"}
    if wahl == "an":
        return {"wert": "an", "grund": "vorgegeben: Windows darf den Prozess drosseln"}
    try:
        _setzen()
    except (OSError, AttributeError) as e:
        return {"wert": None, "grund": f"nicht abschaltbar, Windows entscheidet: {e}"}
    return {"wert": "aus", "grund": "Vorgabe: Energiedrosselung für den eigenen Prozess abgeschaltet" if wahl is None else "vorgegeben"}
