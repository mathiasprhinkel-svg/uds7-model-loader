"""Fertiges Bibliothekspaket: ein Ordner genügt für Host und llama.cpp; fehlende CUDA-Laufzeit wird genannt."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from uds7modell import ggml


def test_host_im_ordner_von_llama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UDS7_GGML_HOST", raising=False)
    name = ggml.HOST_NAMEN.get(ggml.sys.platform, ggml.HOST_SONST)
    folge = ggml.host_kandidaten("eigen.dll", tmp_path)
    assert folge[0] == Path("eigen.dll") and folge[1] == tmp_path / name
    assert tmp_path / name not in ggml.host_kandidaten("eigen.dll")
    monkeypatch.setenv("UDS7_GGML_HOST", "umgebung.dll")
    assert ggml.host_kandidaten(None, tmp_path)[:2] == [Path("umgebung.dll"), tmp_path / name]


def test_fehlende_cuda_laufzeit_wird_genannt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ggml, "sys", SimpleNamespace(platform="win32"))
    assert ggml.cuda_grund(tmp_path) == ""
    (tmp_path / "ggml-cuda.dll").write_bytes(b"..cublas64_13.dll\0cublasLt64_13.dll\0")
    grund = ggml.cuda_grund(tmp_path)
    assert "cublas64_13.dll" in grund and "cublasLt64_13.dll" in grund and "cudart-llama-bin-win-cuda-13.5-x64.zip" in grund
    (tmp_path / "cublas64_13.dll").touch()
    assert "fehlt: cublasLt64_13.dll." in ggml.cuda_grund(tmp_path)
    (tmp_path / "cublasLt64_13.dll").touch()
    assert "Visual C++ Redistributable" in ggml.cuda_grund(tmp_path)
    monkeypatch.setattr(ggml, "sys", SimpleNamespace(platform="linux"))
    assert ggml.cuda_grund(tmp_path) == ""


def test_warnung_nur_auf_verlangen_und_einmal(capsys: pytest.CaptureFixture[str]) -> None:
    lib = SimpleNamespace(_cuda_grund="cublas fehlt")
    ggml.cuda_warnen(lib)
    ggml.cuda_warnen(lib)
    ggml.cuda_warnen(SimpleNamespace(_cuda_grund=""))
    assert capsys.readouterr().err == "uds7modell: WARNUNG: cublas fehlt\n"


@pytest.mark.parametrize(("geraet", "gewarnt"), [("cpu", False), ("vulkan", False), ("cuda", True), ("cuda:1", True)])
def test_laden_warnt_nur_bei_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, geraet: str, gewarnt: bool) -> None:
    class HaltError(Exception):
        pass

    def halt(_ordner: object) -> None:
        raise HaltError

    aufrufe = []
    monkeypatch.setattr(ggml, "host", lambda *_a: SimpleNamespace(_llama=str(tmp_path)))
    monkeypatch.setattr(ggml, "backend_pruefen", lambda *_a: None)
    monkeypatch.setattr(ggml, "karten", lambda _lib: [])
    monkeypatch.setattr(ggml, "cuda_warnen", aufrufe.append)
    monkeypatch.setattr(ggml.A, "Uds7Modell", halt)
    with pytest.raises(HaltError):
        ggml.laden(tmp_path, geraet=geraet, tempo={})
    assert bool(aufrufe) is gewarnt
