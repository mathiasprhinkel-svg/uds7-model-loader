"""Anbindung der nativen UDiSCo-Bibliothek (ctypes auf die exportierten Funktionen) -- der einzige Weg zu UDS7 in diesem Modul.

 Das Werkzeug liefert `udisco_uds7.dll` (Windows) bzw. `libudisco_uds7.so` (Linux) ohne C-Header; gebunden
werden deshalb nur diese exportierten Funktionen, mit den Signaturen hier:

* Schreiber `udisco_uds7_pack_write` mit Ziel `gchunk` und Codec `auto-lesezeit`: das gchunk-Profil Lesezeit (Stücke zu 256 KiB,
  je Stück raw, zstd, Gleitkomma-Felder, Betragsmaske oder das bf16-Exponentenfenster BXF2 nach Größe gegen Lesezeit, jeder
  Kandidat bitgleich zurückgelesen),
* chunkweiser Leser auf einem Speicherabbild (`udisco_uds7_chunks_datei_oeffnen`, `_datei`, `_mitglied_lesen`; SHA-256 je Chunk
  und Datei prüft die Bibliothek),
* Kartenweg: `udisco_bxf2_karte_bedarf` / `_sammeln` (Chunks so, wie sie gespeichert sind, in einen Kartenpuffer),
  `udisco_bxf2_karte_nachbildung` (der Kartenkern auf dem Rechner) und `udisco_bxf2_karte_pruefsumme`,
* Prüfakte `udisco_pruefakte_erstellen`.

Mindestfassung (geprüft beim Laden, `fassung_pruefen`): alle Pflichtfunktionen vorhanden, der Schreiber nennt die Rezeptstufe
`exponentenfenster` (Profil Lesezeit, UDS7 ab 1.29.0) und der Leser kann sie lesen. Gemessen mit dem Werkzeug 1.42.1.

Suchweg (keine fest einkompilierten Pfade): ausdrücklicher Pfad, Umgebung `UDISCO_LIB`, dann `ZENITH_UDISCO_DLL`, dann die Orte des
Werkzeug-Setups (Windows `%LOCALAPPDATA%\\udisco\\uds7`, `%ProgramFiles%\\UDiSCo\\uds7`; Linux `~/udisco-uds7`, `~/.local/share/udisco/uds7`,
`/opt/udisco/uds7`), jeder Ordner im PATH, der das Werkzeug `udisco-uds7` enthält, `<paket>/_nativ/`, aufwärts vom Paket je Ordner
`build/` (Entwicklungsbaum) und zuletzt `ctypes.util.find_library`. Ohne Bibliothek: `NativFehler` mit dem Download-Link."""
from __future__ import annotations

import ctypes as c
import ctypes.util
import json
import os
import shutil
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

DOWNLOAD = "https://threadcore.de/udisco/"
NAMEN = {"win32": ("udisco_uds7.dll",), "darwin": ("libudisco_uds7.dylib",)}
NAMEN_SONST = ("libudisco_uds7.so", "udisco_uds7.so")
#: Stückgröße des gchunk-Profils Lesezeit (die Bibliothek wählt sie mit codec_param 0 selbst; hier für die Kartensummen)
STUECK = 256 << 10
CODEC_LESEZEIT = "auto-lesezeit"
#: Dekodierbudget des Lesers (Obergrenze je Chunk, keine Zuteilung)
BUDGET = (1 << 64) - 1
#: Fehlerbits des Kartenkerns (BXF2_F_* im Kern, den die Bibliothek mit udisco_bxf2_karte_quelle ausgibt)
KARTE_FEHLER = {1: "Ziel reicht nicht", 2: "Versatztabelle oder Beschreibung ungültig", 4: "Block kürzer als seine Teile",
                8: "Bits außerhalb der Randkachel", 16: "Blocklänge passt nicht zu den Codes", 32: "Auffüllung nicht Null",
                64: "Code ohne Symbol", 128: "Ausnahme steht in der Symboltabelle", 256: "Dauerwert nicht als Dauerwert kodiert"}
#: UDiSCo 1.43.0: die C-API heißt udisco_*; Bibliotheken bis 1.42.x führen dieselben Funktionen als zenith_*
#: (ganz alte als zenith_udisco_*), 1.43.x beide, 1.44.0 nur udisco_*.
ALTE_PRAEFIXE = ("zenith_", "zenith_udisco_")


class UdiscoBibliothek(c.CDLL):
    """ctypes-Bibliothek, die zuerst udisco_x sucht, dann die alten Namen; die Funktion bleibt unter dem neuen Namen."""

    def __getitem__(self, name_or_ordinal: Any) -> Any:
        try:
            return super().__getitem__(name_or_ordinal)
        except AttributeError:
            if isinstance(name_or_ordinal, str) and name_or_ordinal.startswith("udisco_"):
                for praefix in ALTE_PRAEFIXE:
                    try:
                        return super().__getitem__(praefix + name_or_ordinal[len("udisco_"):])
                    except AttributeError:
                        continue
            raise


class NativFehler(RuntimeError):
    """Native Bibliothek fehlt, ist zu alt, eine Funktion fehlt oder ein Aufruf lehnt ab (Rückgabecode im Text)."""


class Stueck(c.Structure):
    """Ein Stück im Kartenpuffer (160 Byte), wie es die Bibliothek beschreibt."""

    _fields_ = [("anfang", c.c_uint64), ("ziel", c.c_uint64)] + [(n, c.c_uint32) for n in (
        "laenge", "werte", "art", "rolle", "einheit0", "einheiten", "versatz", "nutz", "zeilen", "spalten", "th", "tw", "bh", "bw",
        "blockspalten", "stufen", "dauer", "anzahl", "breiten", "basis")] + [("symbol", c.c_uint8 * 32), ("enthalten", c.c_uint32 * 8)]


if c.sizeof(Stueck) != 160:  # pragma: no cover -- Plattform mit anderer Ausrichtung
    raise ImportError("Stueck muss 160 Byte haben")

_P = c.c_void_p
_U64P = c.POINTER(c.c_uint64)
_SIGNATUREN: dict[str, tuple[Any, list[Any]]] = {
    "udisco_uds7_pack_write": (c.c_int64, [c.c_char_p, c.c_char_p, c.c_int32, _P, _P, _P, _P, c.c_size_t, _P, c.c_size_t]),
    "udisco_uds7_chunks_datei_oeffnen": (c.c_int64, [c.c_char_p, c.c_size_t, c.c_uint64]),
    "udisco_uds7_chunks_datei": (c.c_int64, [c.c_int64, c.c_char_p, c.c_size_t]),
    "udisco_uds7_chunks_anzahl": (c.c_int64, [c.c_int64, c.c_int64]),
    "udisco_uds7_chunks_groesse": (c.c_int64, [c.c_int64, c.c_int64, c.c_int64]),
    "udisco_uds7_chunks_mitglied_lesen": (c.c_int, [c.c_int64, c.c_int64, _P, c.c_size_t, _U64P]),
    # 14.12.2026 (Zweig uds7modell/ladezeit-warm): viele Mitglieder in einem Aufruf, Chunks aller Mitglieder gemeinsam verteilt
    "udisco_uds7_chunks_mitglieder_lesen": (c.c_int, [c.c_uint64, _P, _P, _P, _P, c.c_uint32, _U64P, _U64P]),
    "udisco_uds7_chunks_gespeichert_info": (c.c_int, [c.c_int64, c.c_int64, c.c_int64, _U64P]),
    "udisco_uds7_chunks_lesen": (c.c_int, [c.c_int64, c.c_int64, c.c_int64, _P, c.c_size_t, _U64P]),
    "udisco_uds7_chunks_schliessen": (None, [c.c_int64]),
    "udisco_uds7_lesefaehigkeiten": (c.c_char_p, []),
    "udisco_uds7_schreibfaehigkeiten": (c.c_char_p, []),
    "udisco_bibliothek_stand": (c.c_char_p, []),
    "udisco_bxf2_karte_bedarf": (c.c_int, [c.c_int64, _P, c.c_uint32, _U64P, c.POINTER(c.c_uint32)]),
    "udisco_bxf2_karte_sammeln": (c.c_int, [c.c_int64, _P, _P, _P, c.c_uint32, _P, c.c_uint64, _P, c.c_uint32, c.c_uint32, _P]),
    "udisco_bxf2_karte_pruefsumme": (None, [_P, c.c_uint64, c.POINTER(c.c_uint32)]),
    "udisco_bxf2_karte_nachbildung": (c.c_int, [_P, c.c_uint64, _P, c.c_uint32, _P, _P, _P, c.c_uint32]),
    "udisco_pruefakte_erstellen": (c.c_int64, [c.c_char_p, c.c_size_t, c.c_char_p, c.c_size_t]),
}
PFLICHT = ("udisco_uds7_pack_write", "udisco_uds7_chunks_datei_oeffnen", "udisco_uds7_chunks_datei", "udisco_uds7_chunks_anzahl",
           "udisco_uds7_chunks_groesse", "udisco_uds7_chunks_mitglied_lesen", "udisco_uds7_chunks_schliessen",
           "udisco_uds7_lesefaehigkeiten", "udisco_uds7_schreibfaehigkeiten")
KARTE = ("udisco_bxf2_karte_bedarf", "udisco_bxf2_karte_sammeln", "udisco_bxf2_karte_pruefsumme", "udisco_bxf2_karte_nachbildung")

_SPERRE = threading.Lock()
_LIB: dict[str, Any] = {}


def _werkzeug_orte() -> list[Path]:
    orte: list[Path] = []
    if sys.platform == "win32":
        for var, unter in (("LOCALAPPDATA", ("udisco", "uds7")), ("ProgramFiles", ("UDiSCo", "uds7")),
                           ("ProgramW6432", ("UDiSCo", "uds7"))):
            if os.environ.get(var):
                orte.append(Path(os.environ[var]).joinpath(*unter))
    else:
        heim = Path.home()
        orte += [heim / "udisco-uds7", heim / ".local" / "share" / "udisco" / "uds7", Path("/opt/udisco/uds7")]
    werkzeug = shutil.which("udisco-uds7")
    if werkzeug:
        orte.append(Path(werkzeug).resolve().parent)
    return orte


def kandidaten(pfad: str | os.PathLike[str] | None = None) -> list[Path]:
    """Die Orte, an denen die Bibliothek gesucht wird, in dieser Reihenfolge."""
    namen = NAMEN.get(sys.platform, NAMEN_SONST)
    aus: list[Path] = []
    for wert in (pfad, os.environ.get("UDISCO_LIB"), os.environ.get("ZENITH_UDISCO_DLL")):
        if wert:
            aus.append(Path(wert))
    paket = Path(__file__).resolve().parent
    for ordner in [*_werkzeug_orte(), paket / "_nativ"] + [p / "build" for p in paket.parents]:
        aus += [ordner / n for n in namen]
    gefunden = ctypes.util.find_library("udisco_uds7")
    if gefunden:
        aus.append(Path(gefunden))
    return list(dict.fromkeys(aus))


def _json_text(lib: Any, name: str) -> dict[str, Any]:
    try:
        return json.loads(getattr(lib, name)().decode("utf-8"))
    except (AttributeError, ValueError, UnicodeDecodeError):
        return {}


def fassung_pruefen(lib: Any) -> list[str]:
    """Gründe, warum die Bibliothek für dieses Modul zu alt ist (leer = passt)."""
    gruende = [f"ohne {n}" for n in PFLICHT if not hasattr(lib, n)]
    if not gruende:
        schreiben = _json_text(lib, "udisco_uds7_schreibfaehigkeiten")
        lesen = _json_text(lib, "udisco_uds7_lesefaehigkeiten")
        if "exponentenfenster" not in (schreiben.get("rezept_ops") or []):
            gruende.append("Schreiber ohne Profil Lesezeit (exponentenfenster, UDS7 ab 1.29.0)")
        if "exponentenfenster" not in (lesen.get("rezept_ops") or []) or "chunk" not in (lesen.get("modi") or []):
            gruende.append("Leser ohne chunkweises Lesen mit exponentenfenster")
    return gruende


def bibliothek(pfad: str | os.PathLike[str] | None = None) -> Any:
    """Die geladene Bibliothek (einmal je Pfad), Signaturen gesetzt; NativFehler mit Orten und Download-Link, wenn keine passt."""
    with _SPERRE:
        schluessel = str(pfad or "")
        if schluessel in _LIB:
            return _LIB[schluessel]
        gesucht = []
        for kandidat in kandidaten(pfad):
            if not kandidat.is_file():
                continue
            try:
                lib = UdiscoBibliothek(str(kandidat))
            except OSError as f:
                gesucht.append(f"{kandidat} ({f})")
                continue
            for name, (rueck, argumente) in _SIGNATUREN.items():
                if hasattr(lib, name):
                    f = getattr(lib, name)
                    f.restype, f.argtypes = rueck, argumente
            gruende = fassung_pruefen(lib)
            if gruende:
                gesucht.append(f"{kandidat} (zu alt: {'; '.join(gruende)})")
                continue
            lib._uds7modell_pfad = str(kandidat)
            _LIB[schluessel] = lib
            return lib
        raise NativFehler("Die native UDiSCo-Bibliothek (udisco_uds7) fehlt oder ist zu alt. Systemanforderung: das UDiSCo-Werkzeug "
                          f"von {DOWNLOAD} installieren oder UDISCO_LIB auf die Bibliothek setzen."
                          + (f" Gefunden, aber abgelehnt: {'; '.join(gesucht[:4])}" if gesucht else ""))


def hat(name: str) -> bool:
    try:
        return hasattr(bibliothek(), name)
    except NativFehler:
        return False


def info() -> dict[str, Any]:
    """Pfad, Stand und Fähigkeiten der geladenen Bibliothek."""
    lib = bibliothek()
    stand = lib.udisco_bibliothek_stand().decode("utf-8", "replace") if hasattr(lib, "udisco_bibliothek_stand") else None
    return {"bibliothek": lib._uds7modell_pfad, "stand": stand, "kartenweg": all(hasattr(lib, n) for n in KARTE),
            "pruefakte": hasattr(lib, "udisco_pruefakte_erstellen"),
            "lesen": _json_text(lib, "udisco_uds7_lesefaehigkeiten").get("rezept_ops"),
            "schreiben": _json_text(lib, "udisco_uds7_schreibfaehigkeiten").get("rezept_ops")}


def _zeiger(daten: Any) -> int:
    if isinstance(daten, np.ndarray):
        return int(daten.ctypes.data)
    return c.cast(c.c_char_p(daten), c.c_void_p).value or 0


# --- schreiben ---------------------------------------------------------------------------------------------------------------------


def _inhalt(wert: Any) -> tuple[Any, int, int]:
    """(Halter, Zeiger, Länge) eines Mitglieds: bytes oder ein zusammenhängendes numpy-Feld (etwa ein Speicherabbild der Quelle,
    ohne Kopie)."""
    if isinstance(wert, np.ndarray):
        feld = np.ascontiguousarray(wert)
        return feld, int(feld.ctypes.data) if feld.nbytes else 0, int(feld.nbytes)
    roh = bytes(wert)
    return roh, _zeiger(roh) if roh else 0, len(roh)


def packen(dateien: dict[str, Any], ziel: str | os.PathLike[str], *, codec: str = CODEC_LESEZEIT, stufe: int = 0) -> int:
    """Mitglieder (bytes oder numpy-Felder) als UDS7 gchunk nach `ziel` (über `ziel.tmp`, dann umbenannt); Vorgabe das Profil
    Lesezeit. Rückgabe Archivbytes."""
    lib = bibliothek()
    namen = sorted(dateien)
    if not namen:
        raise NativFehler("packen: keine Mitglieder")
    roh_namen = [n.encode("utf-8") for n in namen]
    inhalte = [_inhalt(dateien[n]) for n in namen]
    k = len(namen)
    pfade = (c.c_char_p * k)(*roh_namen)
    pfad_l = (c.c_size_t * k)(*[len(n) for n in roh_namen])
    daten = (c.c_void_p * k)(*[z for _, z, _ in inhalte])
    daten_l = (c.c_size_t * k)(*[n for _, _, n in inhalte])
    kap = sum(n for _, _, n in inhalte) * 9 // 8 + 4096 * k + (8 << 20)
    for _ in range(4):
        aus = np.empty(kap, dtype=np.uint8)
        n = int(lib.udisco_uds7_pack_write(b"gchunk", codec.encode("ascii"), int(stufe), c.cast(pfade, _P), c.cast(pfad_l, _P),
                                           c.cast(daten, _P), c.cast(daten_l, _P), k, _zeiger(aus), kap))
        if n == -5:
            kap *= 2
            continue
        if n < 0:
            raise NativFehler(f"udisco_uds7_pack_write: {n}")
        ziel = Path(ziel)
        zw = ziel.with_name(ziel.name + ".tmp")
        try:
            with open(zw, "wb") as f:
                f.write(memoryview(aus)[:n])
            zw.replace(ziel)
        except BaseException:
            zw.unlink(missing_ok=True)
            raise
        return n
    raise NativFehler("udisco_uds7_pack_write: Ausgabepuffer reicht nicht")


# --- lesen -------------------------------------------------------------------------------------------------------------------------


class Archiv:
    """Ein UDS7-Archiv, nativ als Speicherabbild geöffnet; je Faden ein eigener Handle (paralleles Lesen ohne Warten).
    `lesen` liefert die Bytes eines Mitglieds, nachdem die Bibliothek SHA-256 je Chunk und Datei geprüft hat."""

    def __init__(self, pfad: str | os.PathLike[str]) -> None:
        self.pfad = Path(pfad)
        if not self.pfad.is_file():
            raise NativFehler(f"{self.pfad} fehlt")
        self._lib = bibliothek()
        self._lokal = threading.local()
        self._alle: list[int] = []
        self._sperre = threading.Lock()
        self._index: dict[str, int] = {}
        self.handle()

    def handle(self) -> int:
        h = getattr(self._lokal, "h", None)
        if h is None:
            roh = str(self.pfad).encode("utf-8")
            h = int(self._lib.udisco_uds7_chunks_datei_oeffnen(roh, len(roh), BUDGET))
            if h <= 0:
                raise NativFehler(f"{self.pfad.name}: nicht lesbar ({h})")
            self._lokal.h = h
            with self._sperre:
                self._alle.append(h)
        return h

    def datei(self, mitglied: str) -> int:
        nr = self._index.get(mitglied)
        if nr is None:
            roh = mitglied.encode("utf-8")
            nr = int(self._lib.udisco_uds7_chunks_datei(self.handle(), roh, len(roh)))
            if nr < 0:
                raise NativFehler(f"{self.pfad.name}: Mitglied {mitglied} {'fehlt' if nr == -4 else f'nicht lesbar ({nr})'}")
            self._index[mitglied] = nr
        return nr

    def hat(self, mitglied: str) -> bool:
        try:
            self.datei(mitglied)
            return True
        except NativFehler:
            return False

    def chunks(self, mitglied: str) -> int:
        n = int(self._lib.udisco_uds7_chunks_anzahl(self.handle(), self.datei(mitglied)))
        if n < 0:
            raise NativFehler(f"{self.pfad.name}: {mitglied} ({n})")
        return n

    def groesse(self, mitglied: str) -> int:
        h, d = self.handle(), self.datei(mitglied)
        return sum(int(self._lib.udisco_uds7_chunks_groesse(h, d, i)) for i in range(self.chunks(mitglied)))

    def gespeichert(self, mitglied: str) -> int:
        """Gespeicherte (gepackte) Bytes des Mitglieds."""
        h, d = self.handle(), self.datei(mitglied)
        felder = (c.c_uint64 * 4)()
        summe = 0
        for i in range(self.chunks(mitglied)):
            if int(self._lib.udisco_uds7_chunks_gespeichert_info(h, d, i, felder)) != 0:
                raise NativFehler(f"{self.pfad.name}: {mitglied} Chunk {i} ohne Auskunft")
            summe += int(felder[1])
        return summe

    def lage(self, mitglied: str) -> list[tuple[int, int, int, int]]:
        """Je Chunk des Mitglieds (Rohbytes, gespeichert, Versatz in der Datei, Art; 0 = roh), wie der ggml-Host sie liest."""
        h, d = self.handle(), self.datei(mitglied)
        felder = (c.c_uint64 * 4)()
        aus = []
        for i in range(self.chunks(mitglied)):
            if int(self._lib.udisco_uds7_chunks_gespeichert_info(h, d, i, felder)) != 0:
                raise NativFehler(f"{self.pfad.name}: {mitglied} Chunk {i} ohne Auskunft")
            aus.append(tuple(int(x) for x in felder))
        return aus

    def arten(self, mitglied: str) -> list[str]:
        """Speicherart je Chunk des Mitglieds, wie die Bibliothek sie meldet: 'roh', 'exponentenfenster' (BXF2) oder 'andere'
        (zstd, Gleitkomma-Felder, Betragsmaske)."""
        h, d = self.handle(), self.datei(mitglied)
        felder = (c.c_uint64 * 4)()
        aus = []
        for i in range(self.chunks(mitglied)):
            if int(self._lib.udisco_uds7_chunks_gespeichert_info(h, d, i, felder)) != 0:
                raise NativFehler(f"{self.pfad.name}: {mitglied} Chunk {i} ohne Auskunft")
            aus.append({0: "roh", 1: "exponentenfenster"}.get(int(felder[3]), "andere"))
        return aus

    def bereich_lesen_in(self, mitglied: str, von: int, ziel: np.ndarray, puffer: np.ndarray | None = None) -> int:
        """[von, von + ziel.nbytes) des Mitglieds nach `ziel`: nur die Chunks, die den Bereich überdecken (je Chunk SHA-256 geprüft),
        über `puffer` (mindestens so groß wie diese Chunks zusammen; None = eigener). Rückgabe: Zahl der gelesenen Chunks. Für die
        Lesezeit je Fehlgriff eines Experten (Konverterurteil der Expertenablage, C2)."""
        lib = self._lib
        if not hasattr(lib, "udisco_uds7_chunks_lesen"):
            raise NativFehler("Bibliothek ohne udisco_uds7_chunks_lesen")
        h, d = self.handle(), self.datei(mitglied)
        n = ziel.nbytes
        pos, c0, start = 0, None, 0
        groessen = []
        for i in range(self.chunks(mitglied)):
            g = int(lib.udisco_uds7_chunks_groesse(h, d, i))
            if pos + g > von and pos < von + n:
                if c0 is None:
                    c0, start = i, pos
                groessen.append(g)
            pos += g
        if c0 is None or start + sum(groessen) < von + n:
            raise NativFehler(f"{self.pfad.name}: {mitglied} Bereich {von}+{n} außerhalb")
        if puffer is None or puffer.nbytes < sum(groessen):
            puffer = np.empty(sum(groessen), dtype=np.uint8)
        aus, z = c.c_uint64(0), 0
        for k, g in enumerate(groessen):
            r = int(lib.udisco_uds7_chunks_lesen(h, d, c0 + k, int(puffer.ctypes.data) + z, puffer.nbytes - z, c.byref(aus)))
            if r != 0 or int(aus.value) != g:
                raise NativFehler(f"{self.pfad.name}: {mitglied} Chunk {c0 + k} nicht lesbar ({r})")
            z += g
        np.copyto(ziel.reshape(-1).view(np.uint8), puffer[von - start:von - start + n])
        return len(groessen)

    def lesen_in(self, mitglied: str, ziel: np.ndarray) -> None:
        """Das Mitglied direkt in `ziel` (zusammenhängend, genau so viele Bytes)."""
        if not ziel.flags["C_CONTIGUOUS"]:
            raise NativFehler("lesen_in: Ziel nicht zusammenhängend")
        n = ziel.nbytes
        geschrieben = c.c_uint64(0)
        r = int(self._lib.udisco_uds7_chunks_mitglied_lesen(self.handle(), self.datei(mitglied), int(ziel.ctypes.data) if n else None,
                                                            n, c.byref(geschrieben)))
        if r != 0:
            grund = {-2: "beschädigt", -5: "größer als erwartet"}.get(r, "nicht lesbar")
            raise NativFehler(f"{self.pfad.name}: {mitglied} {grund} ({r})")
        if int(geschrieben.value) != n:
            raise NativFehler(f"{self.pfad.name}: {mitglied} hat {geschrieben.value} statt {n} Bytes")

    def lesen(self, mitglied: str, groesse: int | None = None) -> bytes:
        n = self.groesse(mitglied) if groesse is None else int(groesse)
        aus = np.empty(n, dtype=np.uint8)
        self.lesen_in(mitglied, aus)
        return aus.tobytes()

    # Kartenweg -----------------------------------------------------------------------------------------------------------------
    def karte_sammeln(self, mitglieder: list[str], rollen: list[int], ziele: list[int], *, faeden: int = 0
                      ) -> tuple[np.ndarray, Any, dict[str, int]]:
        """Alle Chunks der Mitglieder so, wie sie gespeichert sind, in einen Kartenpuffer (Exponentenfenster und rohe Chunks
        unverändert, andere auf dem Rechner dekodiert): (Puffer, Stücktabelle, Zahlen)."""
        lib = self._lib
        if not all(hasattr(lib, n) for n in KARTE):
            raise NativFehler("Bibliothek ohne Kartenweg (udisco_bxf2_karte_*)")
        k = len(mitglieder)
        dateien = (c.c_int64 * k)(*[self.datei(m) for m in mitglieder])
        h = self.handle()
        bytes_, stuecke = c.c_uint64(0), c.c_uint32(0)
        r = int(lib.udisco_bxf2_karte_bedarf(h, dateien, k, c.byref(bytes_), c.byref(stuecke)))
        if r != 0:
            raise NativFehler(f"udisco_bxf2_karte_bedarf: {r}")
        kap = (int(bytes_.value) + 7) // 8 * 8
        puffer = np.zeros(max(16, kap), dtype=np.uint8)
        tabelle = (Stueck * max(1, int(stuecke.value)))()
        zahlen = (c.c_uint64 * 7)()
        r = int(lib.udisco_bxf2_karte_sammeln(h, dateien, (c.c_uint32 * k)(*rollen), (c.c_uint64 * k)(*ziele), k, _zeiger(puffer),
                                              puffer.size, tabelle, int(stuecke.value), int(faeden), zahlen))
        if r != 0:
            raise NativFehler(f"udisco_bxf2_karte_sammeln: {r}")
        felder = ("bytes", "stuecke", "einheiten", "fenster", "roh", "dekodiert", "werte")
        return puffer, tabelle, {f: int(zahlen[i]) for i, f in enumerate(felder)}

    def close(self) -> None:
        with self._sperre:
            for h in self._alle:
                self._lib.udisco_uds7_chunks_schliessen(h)
            self._alle.clear()
        self._lokal = threading.local()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def karte_nachbildung(puffer: np.ndarray, tabelle: Any, anzahl: int, ziele: list[np.ndarray], *, faeden: int = 0) -> np.ndarray:
    """Der Kartenkern auf dem Rechner (dieselbe Quelle wie auf der Karte): alle Stücke in die drei Ziele (uint16, je Rolle);
    Rückgabe je Stück (Fehlerbits, Summe a, Summe b)."""
    lib = bibliothek()
    zeiger = (c.c_void_p * 3)(*[int(z.ctypes.data) for z in ziele])
    werte = (c.c_uint64 * 3)(*[int(z.size) for z in ziele])
    stand = np.zeros((max(1, anzahl), 3), dtype=np.uint32)
    r = int(lib.udisco_bxf2_karte_nachbildung(_zeiger(puffer), puffer.size, tabelle, anzahl, c.cast(zeiger, _P), c.cast(werte, _P),
                                              _zeiger(stand), int(faeden)))
    if r != 0:
        raise NativFehler(f"udisco_bxf2_karte_nachbildung: {r}")
    return stand[:anzahl]


def pruefsummen(roh: bytes | np.ndarray) -> np.ndarray:
    """Die beiden 32-Bit-Summen des Kartenkerns je Stück zu STUECK Bytes über bf16-Werte: [n, 2] uint32."""
    lib = bibliothek()
    werte = np.frombuffer(roh, dtype="<u2") if not isinstance(roh, np.ndarray) else np.ascontiguousarray(roh).view(np.uint16).reshape(-1)
    je = STUECK // 2
    aus = np.zeros((max(1, -(-werte.size // je)) if werte.size else 0, 2), dtype=np.uint32)
    feld = (c.c_uint32 * 2)()
    for i in range(aus.shape[0]):
        teil = np.ascontiguousarray(werte[i * je:(i + 1) * je])
        lib.udisco_bxf2_karte_pruefsumme(_zeiger(teil), teil.size, feld)
        aus[i] = (feld[0], feld[1])
    return aus


def stand_pruefen(stand: np.ndarray, erwartet: np.ndarray, namen: list[str] | None = None) -> None:
    """Fehlerbits und Summen eines Kartenlaufs gegen die erwarteten Summen; NativFehler nennt das erste falsche Stück."""
    s = np.asarray(stand, dtype=np.uint32).reshape(-1, 3)
    e = np.asarray(erwartet, dtype=np.uint32).reshape(-1, 2)
    if s.shape[0] != e.shape[0]:
        raise NativFehler(f"Kartenweg: {s.shape[0]} Stücke, erwartet {e.shape[0]}")
    schlecht = np.flatnonzero((s[:, 0] != 0) | (s[:, 1:] != e).any(axis=1))
    if schlecht.size:
        k = int(schlecht[0])
        name = namen[k] if namen is not None and k < len(namen) else f"Stück {k}"
        bits = int(s[k, 0])
        grund = ", ".join(t for b, t in KARTE_FEHLER.items() if bits & b) if bits else "Prüfsumme der dekodierten Werte falsch"
        raise NativFehler(f"Kartenweg {name}: {grund} ({schlecht.size} von {s.shape[0]} Stücken)")


# --- Kartenstarter (Bibliothek udisco_karte aus dem UDiSCo-Werkzeug) ---------------------------------------------------------------
#: Der CUDA-Start des Kartenkerns liegt in einer eigenen Bibliothek des Werkzeugs (`udisco_uds7` lädt keine Treiber). Sie muss
#: denselben Kern tragen wie die geladene `udisco_uds7` (geprüft über udisco_bxf2_karte_quelle); der Kern wird mit NVRTC (aus torch
#: oder den CUDA-Rädern) zu PTX übersetzt, der Treiber übersetzt es für die vorhandene Karte weiter.
KARTEN_NAMEN = {"win32": "udisco_karte.dll", "darwin": "libudisco_karte.dylib"}
PTX_ARCHITEKTUR = "compute_75"
_KARTE_LIB: dict[str, Any] = {}


def _kern_quelle(lib: Any) -> bytes:
    f = lib.udisco_bxf2_karte_quelle
    f.argtypes, f.restype = [c.c_uint32, c.c_void_p, c.c_uint64], c.c_int64
    n = int(f(0, None, 0))
    puffer = c.create_string_buffer(n + 1)
    f(0, puffer, n + 1)
    return puffer.value


def karten_kandidaten(pfad: str | os.PathLike[str] | None = None) -> list[Path]:
    """Orte der Starterbibliothek: ausdrücklicher Pfad, Umgebung `UDISCO_KARTE_LIB`, `ZENITH_UDISCO_KARTE_DLL`, dann neben der
    geladenen `udisco_uds7` (gleicher Werkzeugbau)."""
    name = KARTEN_NAMEN.get(sys.platform, "libudisco_karte.so")
    aus = [Path(w) for w in (pfad, os.environ.get("UDISCO_KARTE_LIB"), os.environ.get("ZENITH_UDISCO_KARTE_DLL")) if w]
    try:
        aus.append(Path(bibliothek()._uds7modell_pfad).parent / name)
    except NativFehler:
        pass
    return list(dict.fromkeys(aus))


def karten_starter(pfad: str | os.PathLike[str] | None = None) -> Any:
    """Die Starterbibliothek (einmal je Pfad), Signaturen gesetzt, Kern gleich dem der `udisco_uds7`; sonst NativFehler mit Grund."""
    with _SPERRE:
        schluessel = str(pfad or "")
        if schluessel in _KARTE_LIB:
            return _KARTE_LIB[schluessel]
    abgelehnt = []
    for kandidat in karten_kandidaten(pfad):
        if not kandidat.is_file():
            continue
        try:
            lib = UdiscoBibliothek(str(kandidat))
        except OSError as f:
            abgelehnt.append(f"{kandidat} ({f})")
            continue
        fehlt = [n for n in ("udisco_bxf2_cuda_uebersetzen", "udisco_bxf2_cuda_oeffnen", "udisco_bxf2_cuda_start",
                             "udisco_bxf2_cuda_schliessen", "udisco_bxf2_karte_quelle") if not hasattr(lib, n)]
        if fehlt:
            abgelehnt.append(f"{kandidat} (ohne {', '.join(fehlt)})")
            continue
        if _kern_quelle(lib) != _kern_quelle(bibliothek()):
            abgelehnt.append(f"{kandidat} (anderer Kern als {Path(bibliothek()._uds7modell_pfad).name}; beide aus einem Werkzeugbau nehmen)")
            continue
        lib.udisco_bxf2_cuda_uebersetzen.argtypes = [c.c_char_p, c.c_char_p, _P, c.c_uint64, _P, c.c_uint64]
        lib.udisco_bxf2_cuda_uebersetzen.restype = c.c_int64
        lib.udisco_bxf2_cuda_oeffnen.argtypes = [c.c_char_p, c.c_int, c.c_char_p, _P, c.c_uint64]
        lib.udisco_bxf2_cuda_oeffnen.restype = c.c_int64
        lib.udisco_bxf2_cuda_start.argtypes = [c.c_int64, c.c_uint64, c.c_uint64, c.c_uint64, c.c_uint64, _P, c.c_uint32,
                                               c.POINTER(c.c_uint64), c.POINTER(c.c_uint64), c.c_uint64, c.POINTER(c.c_int)]
        lib.udisco_bxf2_cuda_start.restype = c.c_int
        lib.udisco_bxf2_cuda_schliessen.argtypes = [c.c_int64]
        lib.udisco_bxf2_cuda_schliessen.restype = None
        lib._uds7modell_pfad = str(kandidat)
        with _SPERRE:
            _KARTE_LIB[schluessel] = lib
        return lib
    raise NativFehler("Kartenweg cuda: die Starterbibliothek udisco_karte des UDiSCo-Werkzeugs fehlt neben der udisco_uds7 "
                      f"(oder UDISCO_KARTE_LIB setzen; {DOWNLOAD})" + (f" Abgelehnt: {'; '.join(abgelehnt[:3])}" if abgelehnt else ""))


def nvrtc_pfade() -> list[Path]:
    """Vorhandene NVRTC-Bibliotheken: Umgebung `UDISCO_NVRTC`, dann die von torch, dann die der CUDA-Räder (Reihenfolge = Vorrang)."""
    import importlib.util

    windows = sys.platform == "win32"
    aus = [Path(os.environ["UDISCO_NVRTC"]).resolve()] if os.environ.get("UDISCO_NVRTC") else []
    ordner: list[tuple[Path, str]] = []
    t = importlib.util.find_spec("torch")
    if t is not None and t.submodule_search_locations:
        ordner.append((Path(next(iter(t.submodule_search_locations))) / "lib", "nvrtc64_*_0.dll" if windows else "libnvrtc*.so*"))
    n = importlib.util.find_spec("nvidia")
    for o in (n.submodule_search_locations or []) if n is not None else []:
        for unter in ("cu13", "cu12", "cuda_nvrtc", ""):
            for teil in ("bin", "lib"):
                ordner.append((Path(o) / unter / teil, "nvrtc64_*_0.dll" if windows else "libnvrtc.so*"))
    for o, muster in ordner:
        for p in sorted(o.glob(muster), reverse=True):
            if "builtins" not in p.name and p.is_file() and p.resolve() not in aus:
                aus.append(p.resolve())
    return aus


def ptx(nvrtc: str | os.PathLike[str] | None = None, *, architektur: str = PTX_ARCHITEKTUR) -> str:
    """PTX des Kartenkerns, mit NVRTC übersetzt (ohne Karte)."""
    pfade = [Path(nvrtc).resolve()] if nvrtc is not None else nvrtc_pfade()
    if not pfade:
        raise NativFehler("Kartenweg cuda: keine NVRTC-Bibliothek (torch mit CUDA oder nvidia-cuda-nvrtc; UDISCO_NVRTC)")
    lib = karten_starter()
    log, kap = c.create_string_buffer(1 << 14), 1 << 20
    while True:   # -5: PTX größer als der Puffer (der Starter nennt die Größe nicht) -> doppelt so groß neu, höchstens 64 MiB
        puffer = c.create_string_buffer(kap)
        n = int(lib.udisco_bxf2_cuda_uebersetzen(str(pfade[0]).encode("utf-8"), architektur.encode("ascii"), puffer, len(puffer), log,
                                                 len(log)))
        if n != -5 or kap >= 1 << 26:
            break
        kap *= 2
    if n <= 0:
        raise NativFehler(f"NVRTC {pfade[0].name}: übersetzt nicht ({n}) {log.value.decode('utf-8', 'replace')[:1000]}")
    return puffer.value.decode("ascii")


class Cuda:
    """Kartenkern auf einer CUDA-Karte (Zählung wie torch.device('cuda:<nr>')), Start auf einem vorhandenen Strom."""

    def __init__(self, nr: int, *, ptx_text: str | None = None) -> None:
        self._h = -1
        self._l = karten_starter()
        text = ptx_text if ptx_text is not None else ptx()
        log = c.create_string_buffer(8192)
        h = int(self._l.udisco_bxf2_cuda_oeffnen(None, int(nr), text.encode("ascii"), log, len(log)))
        if h <= 0:
            raise NativFehler(f"CUDA-Kern lädt nicht ({h}) {log.value.decode('utf-8', 'replace')[:1000]}")
        self._h = h
        self.nr = int(nr)

    def start(self, strom: int, puffer: int, puffer_bytes: int, stuecke_karte: int, tabelle: Any, anzahl: int, ziele: list[int],
              ziel_werte: list[int], stand: int) -> None:
        """Adressen auf der Karte: Puffer, dahinter die Stücktabelle, drei Ziele (uint16 je Rolle), Stand (3 x uint32 je Stück);
        `tabelle` dieselben Stücke auf dem Rechner (die Bibliothek prüft sie vor dem Start). Wartet nicht."""
        treiber = c.c_int()
        rc = int(self._l.udisco_bxf2_cuda_start(self._h, int(strom), int(puffer), int(puffer_bytes), int(stuecke_karte),
                                                c.cast(tabelle, _P), int(anzahl), (c.c_uint64 * 3)(*ziele),
                                                (c.c_uint64 * 3)(*ziel_werte), int(stand), c.byref(treiber)))
        if rc:
            raise NativFehler(f"CUDA-Start lehnt ab ({rc}, Treiber {treiber.value})")

    def close(self) -> None:
        if self._h > 0:
            self._l.udisco_bxf2_cuda_schliessen(self._h)
            self._h = -1


# --- Quant-Kern: Matrix-Vektor-Produkte direkt auf GGUF-Blöcken und dichten Gewichten (M3) ---------------------------------------------------------

#: ggml-Typnummern der Blockformate, die der Quant-Kern der Bibliothek udisco_karte rechnet (UDiSCo ab 1.42.3; die dichten Typen
#: F16 und BF16 ab 1.42.4)
#: ggml-Nummern; Q6_K rechnet die Kartenbibliothek ab UDiSCo 1.42.7, ältere lehnen ihn ab (`QuantKarte.typ_da`)
QUANT_TYPEN = {"Q8_0": 8, "Q6_K": 14, "IQ3_XXS": 18, "IQ3_S": 21, "IQ4_XS": 23, "F16": 1, "BF16": 30}
#: torch-dtype-Namen der dichten Typen
DICHT_TYPEN = {"float16": "F16", "bfloat16": "BF16"}
#: Eingabezeilen je Eintrag (der Kern hält je Zeile so viele Summen in Registern)
QUANT_Q_MAX = 8
#: höchstens so viele Einträge je MoE-Bündel (zq_glu, zq_runter)
QUANT_BUENDEL_MAX = 16
#: höchstens so viele geroutete Experten je Stelle mit der Expertentabelle (zq_glu_tab, zq_runter_tab)
QUANT_TABELLE_K_MAX = 256
_QUANT_FUNKTIONEN = ("udisco_quant_typ", "udisco_quant_entpacken", "udisco_quant_nachbildung", "udisco_quant_karte_oeffnen",
                     "udisco_quant_karte_matvec", "udisco_quant_karte_schliessen")
_QUANT_LIB: dict[str, Any] = {}


def quant_bibliothek(pfad: str | os.PathLike[str] | None = None) -> Any:
    """Die Kartenbibliothek `udisco_karte` mit dem Quant-Kern (Orte wie `karten_kandidaten`), Signaturen gesetzt; sonst NativFehler
    mit Grund. Der Quant-Kern ist vom BXF2-Kern unabhängig: hier wird kein Gleichstand mit der `udisco_uds7` verlangt."""
    with _SPERRE:
        schluessel = str(pfad or "")
        if schluessel in _QUANT_LIB:
            return _QUANT_LIB[schluessel]
    abgelehnt = []
    for kandidat in karten_kandidaten(pfad):
        if not kandidat.is_file():
            continue
        try:
            lib = UdiscoBibliothek(str(kandidat))
        except OSError as f:
            abgelehnt.append(f"{kandidat} ({f})")
            continue
        fehlt = [n for n in _QUANT_FUNKTIONEN if not hasattr(lib, n)]
        if fehlt:
            abgelehnt.append(f"{kandidat} (ohne {', '.join(fehlt)}; Quant-Kern ab UDiSCo 1.42.3)")
            continue
        u32p = c.POINTER(c.c_uint32)
        lib.udisco_quant_typ.argtypes, lib.udisco_quant_typ.restype = [c.c_uint32, u32p, u32p], c.c_int
        lib.udisco_quant_entpacken.argtypes, lib.udisco_quant_entpacken.restype = [c.c_uint32, _P, c.c_uint64, _P], c.c_int
        lib.udisco_quant_nachbildung.argtypes = [c.c_uint32, _P, c.c_uint32, c.c_uint32, _P, c.c_uint32, _P]
        lib.udisco_quant_nachbildung.restype = c.c_int
        lib.udisco_quant_karte_oeffnen.argtypes = [c.c_char_p, c.c_char_p, c.c_int, _P, c.c_uint64]
        lib.udisco_quant_karte_oeffnen.restype = c.c_int64
        lib.udisco_quant_karte_matvec.argtypes = [c.c_int64, c.c_uint64, c.c_uint32, c.c_uint32, c.c_uint32, c.c_uint32, _U64P, _U64P,
                                                  _U64P, u32p, c.POINTER(c.c_int)]
        lib.udisco_quant_karte_matvec.restype = c.c_int
        lib.udisco_quant_karte_schliessen.argtypes, lib.udisco_quant_karte_schliessen.restype = [c.c_int64], None
        if hasattr(lib, "udisco_quant_karte_matvec_eins"):    # ab UDiSCo 1.42.4
            lib.udisco_quant_karte_matvec_eins.argtypes = [c.c_int64, c.c_uint64, c.c_uint32, c.c_uint32, c.c_uint32, c.c_uint64,
                                                           c.c_uint64, c.c_uint64, c.c_uint32, c.POINTER(c.c_int)]
            lib.udisco_quant_karte_matvec_eins.restype = c.c_int
        if hasattr(lib, "udisco_quant_karte_glu"):            # ab UDiSCo 1.42.6 (MoE-Bündel)
            vp = c.POINTER(c.c_void_p)
            lib.udisco_quant_glu_nachbildung.argtypes = [c.c_uint32, u32p, vp, u32p, vp, c.c_uint32, c.c_uint32, _P, _P]
            lib.udisco_quant_glu_nachbildung.restype = c.c_int
            lib.udisco_quant_runter_nachbildung.argtypes = [c.c_uint32, u32p, vp, _P, u32p, c.c_uint32, c.c_uint32, _P, _P]
            lib.udisco_quant_runter_nachbildung.restype = c.c_int
            lib.udisco_quant_karte_glu.argtypes = [c.c_int64, c.c_uint64, c.c_uint32, u32p, _U64P, u32p, _U64P, c.c_uint32, c.c_uint32,
                                                   c.c_uint64, c.c_uint64, c.POINTER(c.c_int)]
            lib.udisco_quant_karte_glu.restype = c.c_int
            lib.udisco_quant_karte_runter.argtypes = [c.c_int64, c.c_uint64, c.c_uint32, u32p, _U64P, _U64P, u32p, c.c_uint32,
                                                      c.c_uint32, c.c_uint64, c.c_uint64, c.POINTER(c.c_int)]
            lib.udisco_quant_karte_runter.restype = c.c_int
        if hasattr(lib, "udisco_quant_karte_glu_tab"):        # ab UDiSCo 1.42.8 (Expertentabelle)
            for name in ("udisco_quant_glu_tab_nachbildung", "udisco_quant_runter_tab_nachbildung"):
                getattr(lib, name).argtypes = [_U64P, u32p, c.c_uint32, c.c_uint32, c.c_uint32, c.c_uint32, _P, _P]
                getattr(lib, name).restype = c.c_int
            for name in ("udisco_quant_karte_glu_tab", "udisco_quant_karte_runter_tab"):
                getattr(lib, name).argtypes = [c.c_int64, c.c_uint64, _U64P, u32p, c.c_uint32, c.c_uint32, c.c_uint32, c.c_uint32,
                                               c.c_uint64, c.c_uint64, c.POINTER(c.c_int)]
                getattr(lib, name).restype = c.c_int
        lib._uds7modell_pfad = str(kandidat)
        with _SPERRE:
            _QUANT_LIB[schluessel] = lib
        return lib
    raise NativFehler("Quant-Kern: die Kartenbibliothek udisco_karte (UDiSCo ab 1.42.3) fehlt neben der udisco_uds7 "
                      f"(oder UDISCO_KARTE_LIB setzen; {DOWNLOAD})" + (f" Abgelehnt: {'; '.join(abgelehnt[:3])}" if abgelehnt else ""))


def _quant_typ(typ: str) -> tuple[int, int, int]:
    nr = QUANT_TYPEN.get(typ)
    if nr is None:
        raise NativFehler(f"Quant-Kern: Typ {typ!r} nicht unterstützt (bekannt: {', '.join(QUANT_TYPEN)})")
    w, b = c.c_uint32(), c.c_uint32()
    if quant_bibliothek().udisco_quant_typ(nr, c.byref(w), c.byref(b)):
        raise NativFehler(f"Quant-Kern: die Bibliothek kennt Typ {typ} nicht")
    return nr, int(w.value), int(b.value)


def quant_entpacken(typ: str, roh: np.ndarray, werte: int) -> np.ndarray:
    """`werte` Werte aus Rohblöcken entpacken (float32, bitgleich zu dequantize_row_* in ggml), nativ."""
    nr, _, _ = _quant_typ(typ)
    r = np.ascontiguousarray(roh).reshape(-1).view(np.uint8)
    aus = np.empty(int(werte), dtype=np.float32)
    rc = int(quant_bibliothek().udisco_quant_entpacken(nr, r.ctypes.data, int(werte), aus.ctypes.data))
    if rc:
        raise NativFehler(f"udisco_quant_entpacken: {rc} (Typ {typ}, {werte} Werte)")
    return aus


def quant_nachbildung(typ: str, w: np.ndarray, zeilen: int, spalten: int, x: np.ndarray) -> np.ndarray:
    """Der Kartenkern auf dem Rechner: y [q, zeilen] = x [q, spalten] mal Matrix [zeilen, spalten] (Blöcke `w`), q 1..8, in der
    Rechenfolge der Karte (bitgleich zu ihr)."""
    nr, _, _ = _quant_typ(typ)
    xx = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, int(spalten))
    ww = np.ascontiguousarray(w).reshape(-1).view(np.uint8)
    y = np.empty((xx.shape[0], int(zeilen)), dtype=np.float32)
    rc = int(quant_bibliothek().udisco_quant_nachbildung(nr, ww.ctypes.data, int(zeilen), int(spalten), xx.ctypes.data, xx.shape[0],
                                                         y.ctypes.data))
    if rc:
        raise NativFehler(f"udisco_quant_nachbildung: {rc} (Typ {typ}, {zeilen}x{spalten}, q {xx.shape[0]})")
    return y


def _buendel_lib() -> Any:
    lib = quant_bibliothek()
    if not hasattr(lib, "udisco_quant_glu_nachbildung"):
        raise NativFehler("Quant-Kern: die Kartenbibliothek hat kein MoE-Bündel (udisco_quant_*_nachbildung ab UDiSCo 1.42.6)")
    return lib


def quant_glu_nachbildung(eintraege: Sequence[tuple[str, np.ndarray, str, np.ndarray]], zeilen: int, spalten: int,
                          x: np.ndarray) -> np.ndarray:
    """MoE-Bündel zq_glu auf dem Rechner (bitgleich zur Karte): je Eintrag (Typ gate, Blöcke gate, Typ up, Blöcke up)
    h[e] = silu(gate x) * (up x), x float32 [spalten] (eine Eingabezeile); Ergebnis float32 [len(eintraege), zeilen]."""
    lib = _buendel_lib()
    n = len(eintraege)
    if not 1 <= n <= QUANT_BUENDEL_MAX:
        raise NativFehler(f"MoE-Bündel: 1..{QUANT_BUENDEL_MAX} Einträge, nicht {n}")
    gw = [np.ascontiguousarray(g).reshape(-1).view(np.uint8) for _, g, _, _ in eintraege]
    uw = [np.ascontiguousarray(u).reshape(-1).view(np.uint8) for _, _, _, u in eintraege]
    t0 = (c.c_uint32 * n)(*[_quant_typ(a)[0] for a, _, _, _ in eintraege])
    t1 = (c.c_uint32 * n)(*[_quant_typ(b)[0] for _, _, b, _ in eintraege])
    xx = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if xx.size != int(spalten):
        raise NativFehler(f"MoE-Bündel: x hat {xx.size} Werte, erwartet {spalten}")
    h = np.empty((n, int(zeilen)), dtype=np.float32)
    rc = int(lib.udisco_quant_glu_nachbildung(n, t0, (c.c_void_p * n)(*[a.ctypes.data for a in gw]), t1,
                                               (c.c_void_p * n)(*[a.ctypes.data for a in uw]), int(zeilen), int(spalten),
                                               xx.ctypes.data, h.ctypes.data))
    if rc:
        raise NativFehler(f"udisco_quant_glu_nachbildung: {rc} ({n} Einträge, {zeilen}x{spalten})")
    return h


def quant_runter_nachbildung(eintraege: Sequence[tuple[str, np.ndarray]], gewicht: Sequence[float], art: Sequence[int], zeilen: int,
                             spalten: int, h: np.ndarray) -> np.ndarray:
    """MoE-Bündel zq_runter auf dem Rechner (bitgleich zur Karte): y [zeilen] = Summe über e in fester Folge von
    g_e * (down_e h_e), h float32 [len(eintraege), spalten]; g_e = gewicht[e] bei art[e] 0, sigmoid(gewicht[e]) bei art[e] 1."""
    lib = _buendel_lib()
    n = len(eintraege)
    if not 1 <= n <= QUANT_BUENDEL_MAX or len(gewicht) != n or len(art) != n:
        raise NativFehler(f"MoE-Bündel: 1..{QUANT_BUENDEL_MAX} Einträge mit je Gewicht und Art")
    dw = [np.ascontiguousarray(d).reshape(-1).view(np.uint8) for _, d in eintraege]
    hh = np.ascontiguousarray(h, dtype=np.float32).reshape(n, int(spalten))
    g = np.ascontiguousarray(gewicht, dtype=np.float32)
    y = np.empty(int(zeilen), dtype=np.float32)
    rc = int(lib.udisco_quant_runter_nachbildung(n, (c.c_uint32 * n)(*[_quant_typ(a)[0] for a, _ in eintraege]),
                                                  (c.c_void_p * n)(*[a.ctypes.data for a in dw]), g.ctypes.data,
                                                  (c.c_uint32 * n)(*[int(a) for a in art]), int(zeilen), int(spalten), hh.ctypes.data,
                                                  y.ctypes.data))
    if rc:
        raise NativFehler(f"udisco_quant_runter_nachbildung: {rc} ({n} Einträge, {zeilen}x{spalten})")
    return y


def _tabelle_lib() -> Any:
    lib = quant_bibliothek()
    if not hasattr(lib, "udisco_quant_glu_tab_nachbildung"):
        raise NativFehler("Quant-Kern: die Kartenbibliothek hat keine Expertentabelle (udisco_quant_*_tab_nachbildung ab UDiSCo 1.42.8)")
    return lib


def _ausgerichtet(a: np.ndarray, halten: list[np.ndarray]) -> int:
    """Adresse der Bytes von `a`, zu 16 Bytes ausgerichtet (sonst in eine ausgerichtete Kopie); die Felder bleiben in `halten`."""
    b = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    if b.ctypes.data % 16:
        roh = np.empty(b.size + 16, dtype=np.uint8)
        v = (-roh.ctypes.data) % 16
        roh[v:v + b.size] = b
        halten.append(roh)
        b = roh[v:v + b.size]
    halten.append(b)
    return int(b.ctypes.data)


def _tabelle_auftrag(tabelle: Sequence[Sequence[np.ndarray] | None], typen: Sequence[str], ids: Sequence[int], gewichte: Sequence[float],
                     tor: float, geteilt: Sequence[tuple[str, np.ndarray]] | None) -> tuple[Any, Any, np.ndarray, list[np.ndarray]]:
    """Auftrag der Expertentabelle auf dem Rechner: zeiger [8], typen [6], Fehlerwort, gehaltene Felder."""
    halten: list[np.ndarray] = []
    tab = np.zeros((max(1, len(tabelle)), 3), dtype=np.uint64)
    for j, e in enumerate(tabelle):
        if e is not None:
            for r, a in enumerate(e):
                tab[j, r] = _ausgerichtet(a, halten)
    jj = np.ascontiguousarray(ids, dtype=np.int64)
    gg = np.ascontiguousarray(gewichte, dtype=np.float32)
    tt = np.array([tor], dtype=np.float32)
    fehler = np.zeros(1, dtype=np.uint32)
    halten += [tab, jj, gg, tt]
    gw = [_ausgerichtet(a, halten) for _, a in geteilt] if geteilt is not None else [0, 0, 0]
    zeiger = (c.c_uint64 * 8)(tab.ctypes.data, jj.ctypes.data, gg.ctypes.data if gg.size else 0, tt.ctypes.data, fehler.ctypes.data, *gw)
    nr = [_quant_typ(a)[0] for a in typen] + ([_quant_typ(a)[0] for a, _ in geteilt] if geteilt is not None else [0, 0, 0])
    return zeiger, (c.c_uint32 * 6)(*nr), fehler, halten


def quant_glu_tab_nachbildung(tabelle: Sequence[Sequence[np.ndarray] | None], typen: Sequence[str], ids: Sequence[int], zeilen: int,
                              spalten: int, x: np.ndarray, *, geteilt: Sequence[tuple[str, np.ndarray]] | None = None
                              ) -> tuple[np.ndarray, int]:
    """Expertentabelle zq_glu_tab auf dem Rechner (bitgleich zur Karte): tabelle[j] = (gate, up, down) der Experten
    (Blöcke in den Typen `typen`) oder None (fehlt), ids die Nummern des Routers, geteilt ((Typ, gate), (Typ, up), (Typ, down)) oder
    None. Ergebnis h float32 [len(ids) (+1), zeilen] und die Fehlerbits (1 Nummer außerhalb, 2 Experte fehlt; der Eintrag ist dann 0)."""
    lib = _tabelle_lib()
    k = len(ids)
    if not 1 <= k <= QUANT_TABELLE_K_MAX:
        raise NativFehler(f"Expertentabelle: 1..{QUANT_TABELLE_K_MAX} Nummern, nicht {k}")
    zeiger, nr, fehler, halten = _tabelle_auftrag(tabelle, typen, ids, [], 0.0, geteilt)
    xx = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if xx.size != int(spalten):
        raise NativFehler(f"Expertentabelle: x hat {xx.size} Werte, erwartet {spalten}")
    h = np.empty((k + (geteilt is not None), int(zeilen)), dtype=np.float32)
    rc = int(lib.udisco_quant_glu_tab_nachbildung(zeiger, nr, len(tabelle), k, int(zeilen), int(spalten), xx.ctypes.data, h.ctypes.data))
    del halten
    if rc:
        raise NativFehler(f"udisco_quant_glu_tab_nachbildung: {rc} ({k} Nummern, {zeilen}x{spalten})")
    return h, int(fehler[0])


def quant_runter_tab_nachbildung(tabelle: Sequence[Sequence[np.ndarray] | None], typen: Sequence[str], ids: Sequence[int],
                                 gewichte: Sequence[float], zeilen: int, spalten: int, h: np.ndarray, *,
                                 geteilt: Sequence[tuple[str, np.ndarray]] | None = None, tor: float = 0.0) -> tuple[np.ndarray, int]:
    """Expertentabelle zq_runter_tab auf dem Rechner (bitgleich zur Karte): y [zeilen] = Summe in fester Folge von
    gewichte[e] * (down h_e) über die Nummern, dann sigmoid(tor) * (down_geteilt h_geteilt); h float32 [len(ids) (+1), spalten].
    Rückgabe y und die Fehlerbits (ein Eintrag mit Fehler zählt 0)."""
    lib = _tabelle_lib()
    k = len(ids)
    if not 1 <= k <= QUANT_TABELLE_K_MAX or len(gewichte) != k:
        raise NativFehler(f"Expertentabelle: 1..{QUANT_TABELLE_K_MAX} Nummern mit je einem Gewicht")
    zeiger, nr, fehler, halten = _tabelle_auftrag(tabelle, typen, ids, gewichte, tor, geteilt)
    hh = np.ascontiguousarray(h, dtype=np.float32).reshape(k + (geteilt is not None), int(spalten))
    y = np.empty(int(zeilen), dtype=np.float32)
    rc = int(lib.udisco_quant_runter_tab_nachbildung(zeiger, nr, len(tabelle), k, int(zeilen), int(spalten), hh.ctypes.data,
                                                      y.ctypes.data))
    del halten
    if rc:
        raise NativFehler(f"udisco_quant_runter_tab_nachbildung: {rc} ({k} Nummern, {zeilen}x{spalten})")
    return y, int(fehler[0])


class QuantKarte:
    """Quant-Kern auf einer CUDA-Karte (Zählung wie torch.device('cuda:<nr>')): NVRTC übersetzt den Kern für die Rechenfähigkeit der
    Karte, geladen im Primärkontext (derselbe wie torch); Start auf einem vorhandenen Strom."""

    def __init__(self, nr: int, *, nvrtc: str | os.PathLike[str] | None = None) -> None:
        self._h = -1
        self._typen: dict[str, bool] = {}
        self._l = quant_bibliothek()
        pfade = [Path(nvrtc).resolve()] if nvrtc is not None else nvrtc_pfade()
        if not pfade:
            raise NativFehler("Quant-Kern: keine NVRTC-Bibliothek (torch mit CUDA oder nvidia-cuda-nvrtc; UDISCO_NVRTC)")
        log = c.create_string_buffer(16384)
        h = int(self._l.udisco_quant_karte_oeffnen(str(pfade[0]).encode("utf-8"), None, int(nr), log, len(log)))
        if h <= 0:
            raise NativFehler(f"Quant-Kern lädt nicht ({h}) {log.value.decode('utf-8', 'replace')[:1000]}")
        self._h, self.nr, self.meldung = h, int(nr), log.value.decode("utf-8", "replace")
        self._eins = getattr(self._l, "udisco_quant_karte_matvec_eins", None)
        #: rechnet die Bibliothek dichte Gewichte (F16, BF16; UDiSCo ab 1.42.4)? Sonst bleiben dichte Schichten beim torch-Weg
        self.dicht = self._eins is not None and self._l.udisco_quant_typ(QUANT_TYPEN["F16"], None, None) == 0
        #: hat die Bibliothek das MoE-Bündel zq_glu/zq_runter (UDiSCo ab 1.42.6)?
        self.buendel = hasattr(self._l, "udisco_quant_karte_glu")
        #: hat die Bibliothek die Expertentabelle zq_glu_tab/zq_runter_tab (UDiSCo ab 1.42.8)?
        self.tabelle = hasattr(self._l, "udisco_quant_karte_glu_tab")

    def typ_da(self, typ: str) -> bool:
        """Rechnet die geladene Bibliothek diesen GGUF-Typ? (Name aus QUANT_TYPEN; ältere Bibliotheken kennen nicht alle.)"""
        da = self._typen.get(typ)
        if da is None:
            da = self._typen[typ] = typ in QUANT_TYPEN and int(self._l.udisco_quant_typ(QUANT_TYPEN[typ], None, None)) == 0
        return da

    def matvec(self, strom: int, typ: str, zeilen: int, spalten: int, w: Sequence[int], x: Sequence[int], y: Sequence[int],
               q: Sequence[int]) -> None:
        """`len(w)` Matrizen gleichen Typs und gleicher Form [zeilen, spalten]: Adressen auf der Karte w (Blöcke), x (float32
        [q, spalten]), y (float32 [q, zeilen]), q 1..8 je Eintrag. Wartet nicht."""
        n = len(w)
        treiber = c.c_int()
        rc = int(self._l.udisco_quant_karte_matvec(self._h, int(strom), QUANT_TYPEN[typ], int(zeilen), int(spalten), n,
                                                   (c.c_uint64 * n)(*w), (c.c_uint64 * n)(*x), (c.c_uint64 * n)(*y),
                                                   (c.c_uint32 * n)(*q), c.byref(treiber)))
        if rc:
            raise NativFehler(f"Quant-Kern lehnt ab ({rc}, Treiber {treiber.value}; Typ {typ}, {zeilen}x{spalten}, {n} Einträge)")

    def matvec_eins(self, strom: int, typ: str, zeilen: int, spalten: int, w: int, x: int, y: int, q: int) -> None:
        """Ein Eintrag ohne Puffer auf der Karte: y (float32 [q, zeilen]) = Zeilen von w mal x (float32 [q, spalten]),
        q 1..8; x 16-Byte-ausgerichtet, dichte Gewichte ebenso. Wartet nicht. Ohne udisco_quant_karte_matvec_eins: matvec."""
        if self._eins is None:
            self.matvec(strom, typ, zeilen, spalten, [w], [x], [y], [q])
            return
        treiber = c.c_int()
        rc = int(self._eins(self._h, int(strom), QUANT_TYPEN[typ], int(zeilen), int(spalten), int(w), int(x), int(y), int(q),
                            c.byref(treiber)))
        if rc:
            raise NativFehler(f"Quant-Kern lehnt ab ({rc}, Treiber {treiber.value}; Typ {typ}, {zeilen}x{spalten}, q {q})")

    def glu(self, strom: int, t0: Sequence[str], w0: Sequence[int], t1: Sequence[str], w1: Sequence[int], zeilen: int, spalten: int,
            x: int, h: int) -> None:
        """MoE-Bündel zq_glu: h [n, zeilen] = silu(w0[e] x) * (w1[e] x) für n = len(w0) Einträge (1..16) in einem Start;
        Typen je Eintrag (t0 gate, t1 up), Kartenadressen; x float32 [spalten] 16-Byte-ausgerichtet. Wartet nicht."""
        n = len(w0)
        treiber = c.c_int()
        rc = int(self._l.udisco_quant_karte_glu(self._h, int(strom), n, (c.c_uint32 * n)(*[QUANT_TYPEN[a] for a in t0]),
                                                (c.c_uint64 * n)(*w0), (c.c_uint32 * n)(*[QUANT_TYPEN[a] for a in t1]),
                                                (c.c_uint64 * n)(*w1), int(zeilen), int(spalten), int(x), int(h), c.byref(treiber)))
        if rc:
            raise NativFehler(f"MoE-Bündel zq_glu lehnt ab ({rc}, Treiber {treiber.value}; {n} Einträge, {zeilen}x{spalten})")

    def runter(self, strom: int, t0: Sequence[str], w0: Sequence[int], gewicht: Sequence[int], art: Sequence[int], zeilen: int,
               spalten: int, h: int, y: int) -> None:
        """MoE-Bündel zq_runter: y [zeilen] = Summe über e (feste Folge) von g_e * (w0[e] h_e); gewicht[e] ist die
        Kartenadresse eines float32 (art 0 roh, 1 sigmoid), h float32 [n, spalten] 16-Byte-ausgerichtet. Wartet nicht."""
        n = len(w0)
        treiber = c.c_int()
        rc = int(self._l.udisco_quant_karte_runter(self._h, int(strom), n, (c.c_uint32 * n)(*[QUANT_TYPEN[a] for a in t0]),
                                                   (c.c_uint64 * n)(*w0), (c.c_uint64 * n)(*gewicht), (c.c_uint32 * n)(*art),
                                                   int(zeilen), int(spalten), int(h), int(y), c.byref(treiber)))
        if rc:
            raise NativFehler(f"MoE-Bündel zq_runter lehnt ab ({rc}, Treiber {treiber.value}; {n} Einträge, {zeilen}x{spalten})")

    def _tab(self, name: str, strom: int, zeiger: Sequence[int], typen: Sequence[str | None], experten: int, k: int, zeilen: int,
             spalten: int, a: int, b: int) -> None:
        if len(zeiger) != 8 or len(typen) != 6:
            raise NativFehler("Expertentabelle: 8 Adressen und 6 Typen")
        treiber = c.c_int()
        rc = int(getattr(self._l, name)(self._h, int(strom), (c.c_uint64 * 8)(*[int(z) for z in zeiger]),
                                        (c.c_uint32 * 6)(*[QUANT_TYPEN[t] if t is not None else 0 for t in typen]), int(experten), int(k),
                                        int(zeilen), int(spalten), int(a), int(b), c.byref(treiber)))
        if rc:
            raise NativFehler(f"Expertentabelle {name} lehnt ab ({rc}, Treiber {treiber.value}; {k} von {experten} Experten, "
                              f"{zeilen}x{spalten})")

    def glu_tab(self, strom: int, zeiger: Sequence[int], typen: Sequence[str | None], experten: int, k: int, zeilen: int, spalten: int,
                x: int, h: int) -> None:
        """Expertentabelle zq_glu_tab: wie `glu`, die Nummern (int64 [k]) liest der Kern selbst von der Karte und die
        Adressen aus der Tabelle (uint64 [experten, 3]: gate, up, down je Experte). zeiger = Kartenadressen (Tabelle, Nummern, Gewichte,
        Tor, Fehlerwort, geteilt gate, up, down; geteilt 0 = keiner), typen = geroutet gate/up/down (nur Blocktypen), geteilt
        gate/up/down. h [k (+1), zeilen]. Kein Abgleich mit dem Rechner, wartet nicht."""
        self._tab("udisco_quant_karte_glu_tab", strom, zeiger, typen, experten, k, zeilen, spalten, x, h)

    def runter_tab(self, strom: int, zeiger: Sequence[int], typen: Sequence[str | None], experten: int, k: int, zeilen: int,
                   spalten: int, h: int, y: int) -> None:
        """Expertentabelle zq_runter_tab: y [zeilen] = Summe über die Nummern von gewichte[e] * (down h_e), dann
        sigmoid(tor) * (down_geteilt h_geteilt), feste Folge; Auftrag wie `glu_tab`. Wartet nicht."""
        self._tab("udisco_quant_karte_runter_tab", strom, zeiger, typen, experten, k, zeilen, spalten, h, y)

    def close(self) -> None:
        if self._h > 0:
            self._l.udisco_quant_karte_schliessen(self._h)
            self._h = -1


# --- Prüfakte ----------------------------------------------------------------------------------------------------------------------


def pruefakte(archiv: str | os.PathLike[str]) -> dict[str, Any]:
    """Native Prüfakte eines UDS7-Archivs (Rundreise aller Mitglieder) als dict; Urteil in `verdict`."""
    lib = bibliothek()
    if not hasattr(lib, "udisco_pruefakte_erstellen"):
        raise NativFehler("Bibliothek ohne udisco_pruefakte_erstellen")
    roh = str(archiv).encode("utf-8")
    kap = 1 << 20
    for _ in range(6):
        puffer = c.create_string_buffer(kap)
        n = int(lib.udisco_pruefakte_erstellen(roh, len(roh), puffer, kap))
        if n == -5:
            kap *= 4
            continue
        if n < 0:
            raise NativFehler(f"udisco_pruefakte_erstellen: {n}")
        return json.loads(puffer.raw[:n].decode("utf-8"))
    raise NativFehler("udisco_pruefakte_erstellen: Ausgabepuffer reicht nicht")


__all__ = ["DICHT_TYPEN", "DOWNLOAD", "QUANT_BUENDEL_MAX", "QUANT_Q_MAX", "QUANT_TABELLE_K_MAX", "QUANT_TYPEN", "STUECK", "Archiv", "Cuda", "NativFehler", "QuantKarte", "Stueck", "bibliothek",
           "fassung_pruefen", "hat", "info", "kandidaten", "karte_nachbildung", "karten_kandidaten", "karten_starter", "nvrtc_pfade",
           "packen", "pruefakte", "pruefsummen", "ptx", "quant_bibliothek", "quant_entpacken", "quant_glu_nachbildung", "quant_glu_tab_nachbildung", "quant_nachbildung", "quant_runter_nachbildung",
           "quant_runter_tab_nachbildung",
           "stand_pruefen"]
