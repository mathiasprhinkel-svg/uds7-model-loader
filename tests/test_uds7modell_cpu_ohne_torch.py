"""CPU-Backend ohne torch (23.12.2026): ggml_backend_load_all_from_path lädt ggml-cpu-*.dll mit LoadLibraryW, Windows suchte deren
OpenMP-Abhängigkeit (libiomp5md.dll) nicht im Ordner von llama.cpp. Ohne `import torch` (das eine eigene libiomp5md mitbringt) fehlte
das CPU-Backend, llama_model_init_from_user meldete -4. Der Host lädt die CPU-Backends seines Ordners vorher selbst mit
LOAD_WITH_ALTERED_SEARCH_PATH. Ohne Karte: Quelle (Reihenfolge, kein fester Pfad); mit gebautem Host (UDS7_GGML_HOST,
UDS7_GGML_LLAMA): Kindprozess mit gesperrtem torch und verborgenen Karten findet ein CPU-Gerät."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

MODUL = Path(__file__).resolve().parents[1]
QUELLE = MODUL / "nativ_ggml" / "uds7_ggml.cpp"


def test_vorladen_vor_load_all() -> None:
    q = QUELLE.read_text(encoding="utf-8")
    rumpf = q[q.index("U7G_EXPORT int u7g_oeffnen("):]
    rumpf = rumpf[:rumpf.index("\n}\n")]
    assert rumpf.index("cpu_backends_vorladen(o);") < rumpf.index("L.load_all_from_path(o.c_str());")
    vor = q[q.index("static void cpu_backends_vorladen("):q.index("U7G_EXPORT int u7g_cpu_vorgeladen()")]
    assert 'o + TRENNER + "ggml-cpu*.dll"' in vor and "LOAD_WITH_ALTERED_SEARCH_PATH" in vor
    assert ":\\\\" not in vor and "C:/" not in vor   # kein fest einkompilierter Pfad, nur der Ordner des Aufrufers


def test_lader_braucht_kein_torch_fuer_ggml() -> None:
    # der ggml-Weg importiert torch nicht (torch_spaet); die Gegenprobe des Hosts darf es auch nicht voraussetzen
    from uds7modell import ggml   # das geprüfte Paket, auch installiert ohne Quellordner

    q = Path(ggml.__file__).read_text(encoding="utf-8")
    assert "import torch" not in q


HOST = os.environ.get("UDS7_GGML_HOST")
LLAMA = os.environ.get("UDS7_GGML_LLAMA")


@pytest.mark.skipif(not (HOST and LLAMA and Path(HOST).is_file() and Path(LLAMA).is_dir()),
                    reason="UDS7_GGML_HOST (gebauter Host) und UDS7_GGML_LLAMA (Ordner von llama.cpp) nötig")
def test_cpu_geraet_ohne_torch_im_kindprozess() -> None:
    prog = (
        "import ctypes as c, json, os, sys\n"
        "sys.modules['torch'] = None\n"
        "from uds7modell import ggml\n"
        "lib = ggml.host(sys.argv[1], sys.argv[2])\n"
        "f = getattr(lib, 'u7g_cpu_vorgeladen', None)\n"
        "n = int(f()) if f else None\n"
        "name = 'ggml.dll' if sys.platform == 'win32' else 'libggml.so'\n"
        "b = c.CDLL(os.path.join(sys.argv[2], name))\n"
        "b.ggml_backend_dev_by_type.restype = c.c_void_p; b.ggml_backend_dev_by_type.argtypes = [c.c_int]\n"
        "print(json.dumps({'vorgeladen': n, 'cpu': bool(b.ggml_backend_dev_by_type(0)), 'torch': sys.modules.get('torch') is not None}))\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, HOST, LLAMA], capture_output=True, text=True, encoding="utf-8",
                       timeout=300, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1", "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    erg = json.loads(r.stdout.strip().splitlines()[-1])
    assert erg["torch"] is False and erg["cpu"] is True, erg
    if sys.platform == "win32":
        assert erg["vorgeladen"] is not None and erg["vorgeladen"] >= 1, erg
