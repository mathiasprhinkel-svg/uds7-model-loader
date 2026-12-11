"""Pfade der Modultests auch dann, wenn pytest aus der ZENITH-Wurzel mit deren Konfiguration läuft (rootdir = Wurzel, etwa mit
`-c pyproject.toml` oder zusammen mit Kerntests): dann gilt `pythonpath` aus der pyproject.toml des Moduls nicht. `referenz` (Paket
uds7modell) und `tests` (uds7modell_klein) kommen vorn in sys.path, wie in tests/uds7modell_einbinden.py des Kerns."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_MODUL = Path(__file__).resolve().parents[1]
for _p in (_MODUL / "referenz", _MODUL / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: ZENITH_TEST_OHNE_KARTE gesetzt (Volllauf, Tests neben Kartenarbeit): der Lauf sieht keine Karte, wie tests/conftest.py des Kerns;
#: vor jedem Import von torch, die Kartentests überspringen dann (Marker mit_karte, KARTE_DA)
if os.environ.get("ZENITH_TEST_OHNE_KARTE"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
