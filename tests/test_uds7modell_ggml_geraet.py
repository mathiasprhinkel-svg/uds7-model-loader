"""Gerätewahl des Rechenwegs ggml: neben
der CUDA-Karte eine Vulkan-Karte (RX 580, ggml-vulkan aus dem llama.cpp-Ordner) und die CPU als Gegenprobe ohne Karte. Der Host
wählt die Karte geräteneutral (n-te GPU in der Reihenfolge von ggml); welche Art es ist, entscheidet der Ordner von llama.cpp --
deshalb prüft Python, dass der Ordner genau das Backend der gewünschten Art mitbringt und die CPU nur ohne sichtbare Karte rechnet."""
from __future__ import annotations

from pathlib import Path

import pytest
from uds7modell import ggml
from uds7modell.fehler import Uds7ModellFehler


@pytest.mark.parametrize(("geraet", "erwartet"), [("cuda", ("cuda", 0)), ("cuda:1", ("cuda", 1)), ("vulkan", ("vulkan", 0)),
                                                   ("vulkan:0", ("vulkan", 0)), ("cpu", ("cpu", None))])
def test_geraet_lesen(geraet: str, erwartet: tuple) -> None:
    assert ggml.geraet_lesen(geraet) == erwartet


@pytest.mark.parametrize("geraet", ["rocm", "vulkan:x", "cuda:-1", "cpu:0", ""])
def test_geraet_lesen_lehnt_ab(geraet: str) -> None:
    with pytest.raises(Uds7ModellFehler, match="Gerät"):
        ggml.geraet_lesen(geraet)


def _ordner(tmp_path: Path, *namen: str) -> Path:
    o = tmp_path / "llama"
    o.mkdir(parents=True)
    for n in ("ggml.dll", "llama.dll", *namen):
        (o / n).write_bytes(b"")
    return o


def test_backend_vulkan_braucht_ggml_vulkan_und_kein_cuda(tmp_path: Path) -> None:
    ggml.backend_pruefen("vulkan", _ordner(tmp_path, "ggml-vulkan.dll"))
    with pytest.raises(Uds7ModellFehler, match="ggml-vulkan"):
        ggml.backend_pruefen("vulkan", _ordner(tmp_path / "a", "ggml-cuda.dll"))
    with pytest.raises(Uds7ModellFehler, match="ggml-cuda"):
        ggml.backend_pruefen("vulkan", _ordner(tmp_path / "b", "ggml-vulkan.dll", "ggml-cuda.dll"))


def test_backend_linux_namen(tmp_path: Path) -> None:
    ggml.backend_pruefen("vulkan", _ordner(tmp_path, "libggml-vulkan.so"))
    ggml.backend_pruefen("cpu", _ordner(tmp_path / "c"))


def test_cpu_nur_ohne_sichtbare_karte() -> None:
    ggml.cpu_pruefen([])
    with pytest.raises(Uds7ModellFehler, match="ohne sichtbare Karte"):
        ggml.cpu_pruefen([(8 << 30, 16 << 30)])
