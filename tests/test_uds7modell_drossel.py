"""Energiedrosselung von Windows: abschalten, zulassen, Fehlschlag, andere Systeme."""
from __future__ import annotations

import ctypes
import sys

import pytest
from uds7modell import drossel
from uds7modell.fehler import Uds7ModellFehler


def lesen():
    """Zustand des eigenen Prozesses über GetProcessInformation (unabhängig vom Setzweg): (maske, zustand)"""
    class Z(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("maske", ctypes.c_uint32), ("zustand", ctypes.c_uint32)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.GetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    z = Z(1, 0, 0)
    assert k.GetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(z), ctypes.sizeof(z)), ctypes.get_last_error()
    return z.maske, z.zustand


@pytest.fixture(autouse=True)
def ohne_umgebung(monkeypatch):
    monkeypatch.delenv(drossel.UMGEBUNG, raising=False)


@pytest.mark.skipif(sys.platform != "win32", reason="nur Windows")
def test_vorgabe_schaltet_wirklich_ab():
    assert drossel.abschalten()["wert"] == "aus"
    maske, zustand = lesen()
    assert maske & 1 and not zustand & 1


def test_an_setzt_nichts(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(drossel, "_setzen", lambda: pytest.fail("darf nicht setzen"))
    assert drossel.abschalten("an")["wert"] == "an"
    monkeypatch.setenv(drossel.UMGEBUNG, "an")
    assert drossel.abschalten()["wert"] == "an"


def test_fehlschlag_meldet_und_haelt_nicht_an(monkeypatch):
    def nein():
        raise OSError(5, "abgelehnt")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(drossel, "_setzen", nein)
    e = drossel.abschalten()
    assert e["wert"] is None and "abgelehnt" in e["grund"]


def test_linux_unveraendert(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(drossel, "_setzen", lambda: pytest.fail("darf nicht setzen"))
    assert drossel.abschalten() == {"wert": None, "grund": "nur Windows"}


def test_falscher_wert():
    with pytest.raises(Uds7ModellFehler):
        drossel.abschalten("vielleicht")


def test_tempo_bekannt_und_vor_dem_lesen_gesetzt():
    import inspect

    from uds7modell import ggml, lader

    assert lader.TEMPO_VORGABE["drosselung"] is None
    q = inspect.getsource(ggml._laden)
    assert q.index("drossel.abschalten(") < q.index("A.Uds7Modell(ordner)")
    assert '"drosselung": drosselung' in q
