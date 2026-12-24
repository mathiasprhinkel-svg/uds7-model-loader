"""Host uds7_ggml: Chunks über einem Stück (Modell::STUECK = 256 MiB) und die Vorabschranke des Rückfallpuffers (23.12.2026).

Anlass: Inkling-2-Mini (UDS7, Expertentensoren als ein roher Chunk von 382 MB) wurde mit „Chunk 0 mit Größe 382205952“ abgelehnt. Seitdem
liest der Host einen solchen Tensor ganz über den Rückfallpuffer -- aber nur, wenn die Chunkgrößen genau die Tensorgröße des Plans ergeben
und durch wirklich gespeicherte Bytes gedeckt sind (uds7::vorab_hoechstens: höchstens 256 x gespeichert, mindestens 16 MiB; 
nach). Geprüft über den Export u7g_uebergross_pruefen mit kleinem Stück: positiv (gedeckt), Tensorgröße falsch, und ein
gefälschtes Archiv mit behaupteten 2 GiB bei 64 KiB gespeicherten Bytes, das ohne Speicherspitze abgelehnt wird (Spitze gemessen wie
tests/test_uds7_leser_vorabschranke.py, `_spitze`). Im Kindprozess (ggml-DLLs nicht im Testprozess)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

uds7 = pytest.importorskip("zenith.udisco.uds7")

mit_host = pytest.mark.skipif(not (os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA")),
                              reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")

NUTZ = 64 << 10           # echte Bytes des Mitglieds
GEFAELSCHT = 2 << 30      # behauptete Rohgröße der Fälschung
STUECK = 4096             # kleines Stück für den Test: der 64-KiB-Chunk liegt darüber
MEHR = 64 << 20           # erlaubter Mehrspeicher der Fälschung gegenüber dem echten Archiv

PROG = (
    "import ctypes, json, sys\n"
    "from uds7modell import ggml\n"
    "lib = ggml.host()\n"
    "f = lib.u7g_uebergross_pruefen\n"
    "f.restype, f.argtypes = ctypes.c_int, [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64]\n"
    "rc = f(sys.argv[1].encode('utf-8'), b'b.bin', int(sys.argv[2]), int(sys.argv[3]))\n"
    "print(json.dumps([rc, lib.u7g_fehler().decode('utf-8', 'replace') if rc < 0 else '']))\n")


def _spitze(befehl: list[str]) -> tuple[int, str, int]:
    """Rückgabewert, Ausgabe und Speicherspitze des Prozesses in Bytes (Windows: zugesagter Speicher, sonst belegter)."""
    with tempfile.TemporaryFile() as aus:
        p = subprocess.Popen(befehl, stdout=aus, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONPATH": os.pathsep.join(x for x in sys.path if x), "CUDA_VISIBLE_DEVICES": "-1"})
        if sys.platform == "win32":
            p.wait(timeout=300)
            z = (ctypes.c_size_t * 10)()
            f = ctypes.windll.psapi.GetProcessMemoryInfo
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            assert f(int(p._handle), z, ctypes.sizeof(z))
            spitze = z[8]  # PeakPagefileUsage
            rc = p.returncode
        else:
            _, status, r = os.wait4(p.pid, 0)
            rc = p.returncode = os.waitstatus_to_exitcode(status)
            spitze = r.ru_maxrss * 1024
        aus.seek(0)
        return rc, aus.read().decode("utf-8", "replace"), spitze


def _pruefen(archiv: Path, soll: int, stueck: int) -> tuple[int, str, int]:
    rc, text, spitze = _spitze([getattr(sys, "_base_executable", sys.executable), "-X", "utf8", "-c", PROG, str(archiv), str(soll), str(stueck)])
    assert rc == 0, text[-3000:]
    ergebnis, grund = json.loads(text.strip().splitlines()[-1])
    return ergebnis, grund, spitze


def _gefaelscht(echt: bytes, roh: bytes, groesse: int) -> bytes:
    """Dasselbe Archiv mit einem Chunk, der `groesse` Rohbytes behauptet, aber nur die echten Bytes speichert; alle Prüfsummen des
    Behälters passend neu -- nur die Angaben lügen (wie _umgebaut in tests/test_uds7_leser_vorabschranke.py)."""
    m, _alt, flags = uds7._parse(echt)
    sha = hashlib.sha256(roh).hexdigest()
    m["chunks"] = [{"offset": 0, "raw_size": groesse, "stored_size": len(roh), "sha256": sha,
                    "recipe": {"codec": "raw", "original_size": groesse, "original_sha256": sha, "transforms": []}}]
    m["files"] = [{"path": "b.bin", "size": groesse, "sha256": sha, "chunks": [0]}]
    m.pop("file_transforms", None)
    kern = {k: m.get(k) for k in ("schema", "version", "chunks", "files", "solid_transform", "solid_order")}
    m["manifest_sha256"] = hashlib.sha256(json.dumps(kern, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    text = json.dumps(m, sort_keys=True, separators=(",", ":")).encode()
    flags &= ~(uds7.FLAG_MANIFEST_DEFLATED | uds7.FLAG_MANIFEST_LZMA)
    kopf = uds7._HEADER.pack(uds7.MAGIC, uds7.FORMAT_VERSION, flags, 0, uds7.HEADER_SIZE + len(roh), len(text), len(roh), bytes(32))[:-32]
    return kopf + hashlib.sha256(kopf).digest() + roh + text


@pytest.fixture(scope="module")
def archive(tmp_path_factory: pytest.TempPathFactory) -> dict:
    t = tmp_path_factory.mktemp("uebergross")
    roh = os.urandom(NUTZ)   # nicht packbar: ein Chunk, gespeichert ungefähr gleich roh
    uds7.pack_files({"b.bin": roh}, t / "echt.uds7", target="model", nativ_lesbar=True, nativ_stufen=True, parallel=False)
    echt = (t / "echt.uds7").read_bytes()
    m = uds7._parse(echt)[0]
    assert len(m["chunks"]) == 1 and m["chunks"][0]["raw_size"] == NUTZ
    (t / "gefaelscht.uds7").write_bytes(_gefaelscht(echt, roh, GEFAELSCHT))
    return {"echt": t / "echt.uds7", "gefaelscht": t / "gefaelscht.uds7"}


@mit_host
def test_gedeckter_chunk_ueber_stueck_zulaessig(archive: dict) -> None:
    assert _pruefen(archive["echt"], NUTZ, STUECK)[:2] == (1, "")       # über dem kleinen Stück, gedeckt: Rückfallpuffer zulässig
    assert _pruefen(archive["echt"], NUTZ, 0)[:2] == (0, "")            # unter Modell::STUECK: bisheriger Chunkweg


@mit_host
def test_tensorgroesse_falsch_abgelehnt(archive: dict) -> None:
    rc, grund, _ = _pruefen(archive["echt"], NUTZ - 1, STUECK)
    assert rc == -1 and "Chunks ergeben" in grund


@mit_host
def test_gefaelschte_groesse_ohne_speicherspitze_abgelehnt(archive: dict) -> None:
    _, _, spitze_echt = _pruefen(archive["echt"], NUTZ, STUECK)
    rc, grund, spitze = _pruefen(archive["gefaelscht"], GEFAELSCHT, STUECK)
    assert rc in (-1, -2), grund
    if rc == -1:
        assert "Vorabschranke" in grund and "kein Puffer angelegt" in grund
    else:
        assert "nicht lesbar" in grund   # die Bibliothek lehnt das Archiv schon beim Öffnen ab: ebenfalls ohne Puffer
    assert spitze - spitze_echt < MEHR, f"Spitze {spitze} gegen {spitze_echt} beim echten Archiv"
