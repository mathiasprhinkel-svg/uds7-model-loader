"""Pfade der Modultests auch dann, wenn pytest aus der ZENITH-Wurzel mit deren Konfiguration läuft (rootdir = Wurzel, etwa mit
`-c pyproject.toml` oder zusammen mit Kerntests): dann gilt `pythonpath` aus der pyproject.toml des Moduls nicht. `referenz` (Paket
uds7modell) und `tests` (uds7modell_klein) kommen vorn in sys.path, wie in tests/uds7modell_einbinden.py des Kerns."""
from __future__ import annotations

import importlib.util
import os
import re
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

#: Ohne torch (etwa Linux ohne torch; Linux-Lauf 15.12.2026) werden Testdateien, die torch oder das Probemodell
#: (`uds7modell_klein`, gebaut mit torch) importieren, nicht gesammelt; der Kopf des Laufs nennt sie mit Grund. Den Weg ohne torch
#: prüft `test_uds7modell_ohne_torch.py`. `find_spec` importiert torch nicht (CUDA_VISIBLE_DEVICES oben bleibt wirksam).
TORCH_DA = importlib.util.find_spec("torch") is not None
_BRAUCHT_TORCH = re.compile(r"^(import torch|from torch|import uds7modell_klein|from uds7modell_klein)\b", re.MULTILINE)
collect_ignore = [] if TORCH_DA else sorted(p.name for p in Path(__file__).parent.glob("test_*.py")
                                            if _BRAUCHT_TORCH.search(p.read_text(encoding="utf-8")))


def pytest_report_header(config: object) -> str | None:
    if TORCH_DA:
        return None
    return (f"uds7modell ohne torch: {len(collect_ignore)} Testdateien nicht gesammelt (brauchen torch oder das Probemodell "
            f"uds7modell_klein): {', '.join(collect_ignore)}")


def pytest_configure(config: object) -> None:
    config.addinivalue_line("markers", "rechenweg_auto: der Test prüft die Vorgabe rechenweg=auto selbst (keine Festlegung auf eigen)")


import pytest


@pytest.fixture(autouse=True)
def _rechenweg_eigen_fuer_bestandstests(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Seit 0.10.3 ist die Vorgabe rechenweg=auto (ggml, sobald Host und llama.cpp gesetzt sind). Die Tests des eigenen Python-
    Rechenwegs rechnen mit Probemodellen, die llama.cpp nicht laden soll (etwa Ganzzahlschlüssel als i32); sie bleiben im Testprozess
    auf `eigen`, auch wenn `UDS7_GGML_HOST`/`UDS7_GGML_LLAMA` für die Host-Tests gesetzt sind. Kindprozesse sind davon nicht betroffen;
    Tests mit dem Marker `rechenweg_auto` prüfen die Vorgabe selbst."""
    if request.node.get_closest_marker("rechenweg_auto") is None:
        from uds7modell import lader

        monkeypatch.setitem(lader.TEMPO_VORGABE, "rechenweg", "eigen")
