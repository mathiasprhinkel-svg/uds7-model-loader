"""Ablageformat `uds7modell/2` (liest auch `uds7modell/1`) und sein Leser.

Ein konvertiertes Modell ist ein Ordner (Name mit dem Zusatz `uds7`, etwa `qwen3.6-35b-a3b-bf16-uds7`):

* `modell.uds7` -- Mitglied `modell.json` (Manifest) und die Begleitdateien der Quelle `quelle/<datei>` (config.json, Tokenizer,
  Chat-Vorlage, Lizenztext bzw. die GGUF-Metadaten),
* `tensoren-<nnn>.uds7` -- je Tensor außerhalb der Experten ein Mitglied `t/<tensorname>` mit den Rohbytes der Quelle
  (little endian, unverändert), Archive zu höchstens GRUPPE Rohbytes; ein Tensor über der Teilgröße (aus der Dateigrenze
  `max_datei`, Vorgabe 2 GiB - 64 MiB wegen der Asset-Grenze von GitHub Releases) wird in Byte-Bereiche geteilt, je Teil ein Archiv
  mit dem Mitglied `t/<tensorname>.teil-<kkk>`; das Manifest führt je Teil Archiv, Mitglied, Versatz, Bytes und SHA-256 (Schema 2),
* `pager-schicht-<ii>.uds7` -- je MoE-Schicht ein Mitglied je Experte und Rolle `e<jjjj>.gate|up|down` (BF16-Rohbytes) und
  `index.json` (Formen, SHA-256 je Experte und Rolle, Kartensummen je Stück zu 256 KiB),
* `belege.uds7` -- `konvertierung.json` (Beleg mit Zeiten, Größen, Rundreise) und `pruefakte/<archiv>.json` (native Prüfakten).

Aus einer quantisierten GGUF (Konverter `quantisiert=True`): Tensoren und Experten tragen den GGUF-Blocktyp als dtype (etwa Q8_0,
IQ3_XXS) und ihre Rohblöcke unverändert; der Expertenindex nennt `dtypes` und `bytes` je Rolle und hat keine Kartensummen (der
Kartenkern dekodiert nur BF16). `numpy`/`torch` liefern dann die Rohbytes (uint8), entpackt wird im Lader (`uds7modell.quanten`).

Alle Archive sind UDS7 gchunk mit dem Profil Lesezeit, geschrieben und gelesen über die native Bibliothek (`nativ`): je Stück zu
256 KiB raw, zstd, Gleitkomma-Felder, Betragsmaske oder das bf16-Exponentenfenster BXF2, was nach Größe gegen Lesezeit gewinnt.
Verlustfrei: die Bibliothek prüft SHA-256 je Chunk und Datei, dieser Leser zusätzlich SHA-256 je Tensor bzw. Experte und Rolle
gegen das Manifest."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Self

import numpy as np

from uds7modell import nativ, quanten
from uds7modell.fehler import IntegrityError, Uds7ModellFehler
from uds7modell.quellen import DTYPES

SCHEMA = "uds7modell/2"
#: lesbare Manifest-Schemata: 1 ohne Teile (bis Repository 0.1.0), 2 mit Teilen (`teile` je geteiltem Tensor, `max_datei`)
SCHEMATA_LESBAR = ("uds7modell/1", SCHEMA)
SCHEMA_EXPERTEN = "uds7modell.experten/1"
SCHEMA_BELEG = "uds7modell.konvertierung/1"
FORMAT = "uds7-gchunk-bxf2"
PROFIL = "gchunk lesezeit (nativ auto-lesezeit: 256 KiB, raw/zstd/gleitkomma_felder/betragsmaske/exponentenfenster)"
KERN = "modell.uds7"
MANIFEST = "modell.json"
BELEGE = "belege.uds7"
BELEG = "konvertierung.json"
TENSOR_PRAEFIX = "t/"
DATEI_PRAEFIX = "quelle/"
EXPERTEN_INDEX = "index.json"
ROLLEN = ("gate", "up", "down")
#: höchstens so viele Rohbytes je Tensorarchiv (ein größerer Tensor bekommt ein eigenes Archiv)
GRUPPE = 1 << 30
#: Vorgabe der Dateigrenze je Archiv: 2 GiB minus 64 MiB Reserve (Asset-Grenze von GitHub Releases: unter 2 GiB je Datei)
MAX_DATEI_VORGABE = (2 << 30) - (64 << 20)
#: kleinste erlaubte Dateigrenze (darunter bleibt neben Kopf und Chunktabelle kein sinnvoller Teil)
MAX_DATEI_MIN = 1 << 20
#: Teile enden an Vielfachen der Stückgröße des gchunk-Profils (256 KiB)
TEIL_RASTER = 256 << 10
TEIL_ENDUNG = ".teil-"
#: Ausrichtung roher Teile (Host Fassung 16, P2 über Teilarchive): die Daten jedes roh abgelegten Teils beginnen in seiner Datei an
#: einem Vielfachen von 64 KiB (Abbildungsgranularität unter Windows, Vielfaches der Seitengröße unter Linux); dafür steht ein
#: Füllmitglied (Nullen) im Archiv, dessen Größe der Konverter aus der gemessenen Lage bestimmt. Der Host legt die Teile als Ansichten
#: nacheinander in einen zusammenhängenden Adressbereich; den Rest des letzten Teils hinter der letzten 64-KiB-Grenze kopiert er
AUSRICHTUNG = 64 << 10
FUELL_VOR = "_ausrichtung.vor"
ZUSATZ = "uds7"
#: Ollama-ähnlicher Name, Kleinbuchstaben, optional :Etikett; der Stamm endet auf `-uds7`
NAME_MUSTER = re.compile(r"^[a-z0-9][a-z0-9._-]{0,95}(?::[a-z0-9_][a-z0-9._-]{0,30})?$")
KENNZEICHEN = "externes Modell im UDS7-Format: Werte bitgleich zur Quelle (BF16, verlustfrei gepackt), Herkunft und Lizenz im Manifest"
#: Bild- und Audiomodelle: Werte in den dtypes der Quelle (BF16, F16, F32 …), nicht nur BF16
KENNZEICHEN_MEDIEN = ("externes Bild- oder Audiomodell im UDS7-Format: Werte bitgleich zur Quelle (dtypes der Quelle, verlustfrei "
                      "gepackt), Herkunft und Lizenz im Manifest")
KENNZEICHEN_GGUF = ("externes Modell im UDS7-Format: GGUF-Blöcke bitgleich zur GGUF-Quelle (quantisiert, verlustfrei gepackt, im Lader "
                    "entpackt), Herkunft und Lizenz im Manifest")


def sha(daten: Any) -> str:
    return hashlib.sha256(daten).hexdigest()


def datei_sha256(pfad: Path, block: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(pfad, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def name_mit_zusatz(name: str) -> str:
    """Name mit dem Zusatz `-uds7` am Stamm (vor einem :Etikett); geprüft gegen NAME_MUSTER."""
    stamm, _, etikett = name.strip().lower().partition(":")
    stamm = re.sub(r"[^a-z0-9._-]+", "-", stamm).strip("-.") or "modell"
    if not stamm.endswith("-" + ZUSATZ):
        stamm = f"{stamm[:90]}-{ZUSATZ}"
    voll = f"{stamm}:{etikett}" if etikett else stamm
    if not NAME_MUSTER.match(voll):
        raise Uds7ModellFehler(f"Name {name!r}: a-z, 0-9, . _ -, höchstens 96 Zeichen, optional :Etikett")
    return voll


def max_datei_pruefen(max_datei: int | None) -> int:
    """Dateigrenze je Archiv in Bytes (None = MAX_DATEI_VORGABE); kleiner als MAX_DATEI_MIN oder keine ganze Zahl: Fehler."""
    if max_datei is None:
        return MAX_DATEI_VORGABE
    if isinstance(max_datei, bool) or not isinstance(max_datei, int):
        raise Uds7ModellFehler(f"max_datei {max_datei!r}: ganze Zahl in Bytes")
    if max_datei < MAX_DATEI_MIN:
        raise Uds7ModellFehler(f"max_datei {max_datei} B: kleiner als das Minimum {MAX_DATEI_MIN} B (1 MiB)")
    return int(max_datei)


def teil_rohbytes(max_datei: int) -> int:
    """Rohbytes je Teil bzw. höchstens je Tensorarchiv zur Dateigrenze: Grenze minus Reserve für Kopf, Chunktabelle und SHA-256
    (max(64 KiB, Grenze/128)), abgerundet auf TEIL_RASTER. Ob die Datei die Grenze hält, prüft der Konverter nach dem Schreiben."""
    max_datei = max_datei_pruefen(max_datei)
    reserve = max(64 << 10, max_datei // 128)
    return (max_datei - reserve) // TEIL_RASTER * TEIL_RASTER


def teil_mitglied(name: str, k: int) -> str:
    return f"{TENSOR_PRAEFIX}{name}{TEIL_ENDUNG}{int(k):03d}"


def teile(e: dict[str, Any]) -> list[dict[str, Any]]:
    """Teile eines Manifest-Tensoreintrags: geteilt die Liste `teile`, sonst ein Teil (Archiv, Mitglied, Versatz 0, alle Bytes)."""
    if "teile" in e:
        return list(e["teile"])
    return [{"archiv": e["archiv"], "mitglied": e["mitglied"], "versatz": 0, "bytes": int(e["bytes"]), "sha256": e["sha256"]}]


def teile_pruefen(e: dict[str, Any], archive: dict[str, Any] | None = None) -> None:
    """Aufbau der Teile: mindestens zwei, lückenlos und ohne Überlappung ab Versatz 0, Summe gleich den Bytes des Tensors, je Teil
    Archiv, Mitglied, SHA-256; mit `archive` (Manifest) steht jedes Teilarchiv dort. Abweichung = Uds7ModellFehler."""
    tl = e.get("teile")
    if not isinstance(tl, list) or len(tl) < 2:
        raise Uds7ModellFehler(f"{e.get('name')}: Teile fehlen oder nur einer")
    pos = 0
    for k, t in enumerate(tl):
        if not isinstance(t, dict) or not all(f in t for f in ("archiv", "mitglied", "versatz", "bytes", "sha256")):
            raise Uds7ModellFehler(f"{e['name']}: Teil {k} unvollständig")
        if int(t["versatz"]) != pos or int(t["bytes"]) <= 0:
            raise Uds7ModellFehler(f"{e['name']}: Teil {k} bei Versatz {t['versatz']} statt {pos} (Lücke oder Überlappung)")
        if archive is not None and t["archiv"] not in archive:
            raise Uds7ModellFehler(f"{e['name']}: Teil {k} im Archiv {t['archiv']}, das nicht im Manifest steht")
        pos += int(t["bytes"])
    if pos != int(e["bytes"]):
        raise Uds7ModellFehler(f"{e['name']}: Teile ergeben {pos} statt {e['bytes']} Bytes")


def experten_archiv(schicht: int) -> str:
    return f"pager-schicht-{int(schicht):02d}.uds7"


def experten_mitglied(j: int, rolle: str) -> str:
    return f"e{int(j):04d}.{rolle}"


def json_bytes(wert: Any) -> bytes:
    return json.dumps(wert, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


class ExpertenAblage:
    """Die Experten einer Schicht (`pager-schicht-<ii>.uds7`): `experte(j)` liest gate, up, down als uint16-Felder (nativ, SHA-256
    je Chunk und Datei durch die Bibliothek, je Rolle gegen den Index); der Kartenweg sammelt dieselben Chunks gespeichert."""

    def __init__(self, pfad: Path, erwartet: dict[str, Any] | None = None) -> None:
        self.pfad = Path(pfad)
        self.archiv = nativ.Archiv(self.pfad)
        try:
            self.index = json.loads(self.archiv.lesen(EXPERTEN_INDEX).decode("utf-8"))
        except (ValueError, nativ.NativFehler) as f:
            self.archiv.close()
            raise Uds7ModellFehler(f"{self.pfad.name}: Index nicht lesbar ({f})") from None
        if self.index.get("schema") != SCHEMA_EXPERTEN:
            self.close()
            raise Uds7ModellFehler(f"{self.pfad.name}: Schema {self.index.get('schema')!r} statt {SCHEMA_EXPERTEN}")
        if erwartet is not None:
            for k, v in erwartet.items():
                if self.index.get(k) != v:
                    self.close()
                    raise Uds7ModellFehler(f"{self.pfad.name}: {k} passt nicht zum Manifest")
        self.n = int(self.index["n"])
        self.formen = [tuple(int(x) for x in f) for f in self.index["formen"]]
        self.werte = [int(np.prod(f)) for f in self.formen]
        self.gespeichert_je = self.index.get("gespeichert") or []
        #: GGUF-Blöcke: dtype und Rohbytes je Rolle; BF16: None
        self.dtypes = [str(d) for d in self.index.get("dtypes") or ["BF16"] * len(ROLLEN)]
        self.roh_bytes = [int(b) for b in self.index["bytes"]] if any(quanten.ist_quantisiert(d) for d in self.dtypes) else None

    @property
    def bytes_je_rolle(self) -> list[int]:
        return list(self.roh_bytes) if self.roh_bytes is not None else [2 * w for w in self.werte]

    def experte(self, j: int, ziel: list[np.ndarray] | None = None) -> list[np.ndarray]:
        if not 0 <= int(j) < self.n:
            raise Uds7ModellFehler(f"{self.pfad.name}: Experte {j} außerhalb 0..{self.n - 1}")
        aus = []
        for r, rolle in enumerate(ROLLEN):
            if ziel is not None:
                z = ziel[r]
            elif self.roh_bytes is not None:
                z = np.empty(self.roh_bytes[r], dtype=np.uint8)
            else:
                z = np.empty(self.formen[r], dtype=np.uint16)
            self.archiv.lesen_in(experten_mitglied(j, rolle), z.reshape(-1).view(np.uint8))
            if sha(z.reshape(-1).view(np.uint8)) != self.index["sha256"][int(j)][r]:
                raise Uds7ModellFehler(f"{self.pfad.name}: Experte {j} {rolle} weicht vom Index ab (SHA-256)")
            aus.append(z)
        return aus

    def gespeichert(self, j: int) -> int:
        """Gepackte Bytes der drei Rollen des Experten j (aus dem Index, sonst aus dem Archiv)."""
        if self.gespeichert_je:
            return int(self.gespeichert_je[int(j)])
        return sum(self.archiv.gespeichert(experten_mitglied(j, r)) for r in ROLLEN)

    def kartensummen(self, j: int) -> np.ndarray:
        if "karte" not in self.index:
            raise Uds7ModellFehler(f"{self.pfad.name}: keine Kartensummen ({'/'.join(self.dtypes)}; der Kartenkern dekodiert nur BF16)")
        return np.asarray(self.index["karte"][int(j)], dtype=np.uint32).reshape(-1, 2)

    def close(self) -> None:
        self.archiv.close()


class Uds7Modell:
    """Leser eines konvertierten Modells: Manifest, Begleitdateien, Tensoren (SHA-256 je Tensor), Expertenablagen je Schicht."""

    def __init__(self, ordner: Path | str, *, pruefe_dateien: bool = True) -> None:
        self.ordner = Path(ordner)
        kern = self.ordner / KERN
        if not kern.is_file():
            raise Uds7ModellFehler(f"{self.ordner}: {KERN} fehlt -- kein UDS7-Modell")
        self._kern = nativ.Archiv(kern)
        try:
            self.manifest = json.loads(self._kern.lesen(MANIFEST).decode("utf-8"))
        except (ValueError, nativ.NativFehler) as f:
            self._kern.close()
            raise Uds7ModellFehler(f"{kern}: Manifest nicht lesbar ({f})") from None
        if self.manifest.get("schema") not in SCHEMATA_LESBAR:
            self._kern.close()
            raise Uds7ModellFehler(f"{kern}: Schema {self.manifest.get('schema')!r} statt {' oder '.join(SCHEMATA_LESBAR)}")
        self._tensoren = {e["name"]: e for e in self.manifest["tensoren"]}
        try:
            for e in self.manifest["tensoren"]:
                if "teile" in e:
                    teile_pruefen(e, self.manifest.get("archive") or {})
        except Uds7ModellFehler:
            self._kern.close()
            raise
        self._archive: dict[str, nativ.Archiv] = {}
        self._ablagen: dict[int, ExpertenAblage] = {}
        if pruefe_dateien:
            for name, a in (self.manifest.get("archive") or {}).items():
                p = self.ordner / name
                if not p.is_file() or p.stat().st_size != int(a["bytes"]):
                    self.close()
                    raise (IntegrityError if p.is_file() else Uds7ModellFehler)(   # andere Länge: beschädigt
                        f"{name} fehlt oder hat nicht {a['bytes']} Bytes")

    @property
    def name(self) -> str:
        return str(self.manifest["name"])

    @property
    def namen(self) -> set[str]:
        return set(self._tensoren)

    def hat(self, name: str) -> bool:
        return name in self._tensoren

    def eintrag(self, name: str) -> dict[str, Any]:
        if name not in self._tensoren:
            raise Uds7ModellFehler(f"Tensor {name} nicht im Modell {self.name}")
        return self._tensoren[name]

    def _archiv(self, name: str) -> nativ.Archiv:
        a = self._archive.get(name)
        if a is None:
            a = self._archive[name] = nativ.Archiv(self.ordner / name)
        return a

    def geteilt(self, name: str) -> bool:
        return "teile" in self.eintrag(name)

    def roh_in(self, name: str, aus: np.ndarray) -> None:
        """Rohbytes des Tensors in `aus` (uint8, zusammenhängend, genau `bytes`): ein geteilter Tensor Teil für Teil an seinen Versatz,
        jeder Teil gegen seine SHA-256 im Manifest. Die SHA-256 des ganzen Tensors prüft `numpy`."""
        e = self.eintrag(name)
        if aus.nbytes != int(e["bytes"]):
            raise Uds7ModellFehler(f"{name}: Ziel mit {aus.nbytes} statt {e['bytes']} Bytes")
        if "teile" not in e:
            self._archiv(e["archiv"]).lesen_in(e["mitglied"], aus)
            return
        for k, t in enumerate(e["teile"]):
            ziel = aus[int(t["versatz"]):int(t["versatz"]) + int(t["bytes"])]
            try:
                self._archiv(t["archiv"]).lesen_in(t["mitglied"], ziel)
            except nativ.NativFehler as f:
                raise Uds7ModellFehler(f"{name}: Teil {k} ({t['archiv']}) nicht lesbar ({f})") from None
            if sha(ziel) != t["sha256"]:
                raise Uds7ModellFehler(f"{name}: Teil {k} ({t['archiv']}) beschädigt (SHA-256 weicht vom Manifest ab)")

    def numpy(self, name: str) -> np.ndarray:
        """Tensor als numpy-Feld (BF16 als uint16-Bitmuster, GGUF-Blöcke als Rohbytes uint8), SHA-256 gegen das Manifest geprüft; ein
        geteilter Tensor wird aus seinen Teilen zusammengesetzt (jeder Teil und das Ganze geprüft)."""
        e = self.eintrag(name)
        aus = np.empty(int(e["bytes"]), dtype=np.uint8)
        self.roh_in(name, aus)
        if sha(aus) != e["sha256"]:
            raise Uds7ModellFehler(f"{name}: beschädigt (SHA-256 weicht vom Manifest ab)")
        if quanten.ist_quantisiert(e["dtype"]):
            return aus
        return aus.view(DTYPES[e["dtype"]][0]).reshape(tuple(e["form"]))

    def torch(self, name: str) -> Any:
        """Tensor als torch-Tensor (BF16 als bfloat16), eigener Speicher."""
        import torch

        a = self.numpy(name)
        if self.eintrag(name)["dtype"] == "BF16":
            return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)
        return torch.from_numpy(a)

    def datei(self, name: str) -> bytes | None:
        """Begleitdatei der Quelle (SHA-256 geprüft) oder None."""
        b = (self.manifest.get("begleit") or {}).get(name)
        if b is None:
            return None
        daten = self._kern.lesen(b["mitglied"])
        if sha(daten) != b["sha256"]:
            raise Uds7ModellFehler(f"Begleitdatei {name}: beschädigt (SHA-256)")
        return daten

    def konfiguration(self) -> dict[str, Any]:
        roh = self.datei("config.json")
        if roh is not None:
            return json.loads(roh.decode("utf-8"))
        return dict((self.manifest.get("bauart") or {}).get("konfiguration") or {})

    def schichten_mit_experten(self) -> list[int]:
        return sorted(int(s) for s in ((self.manifest.get("experten") or {}).get("schichten") or {}))

    def ablage(self, s: int) -> ExpertenAblage:
        s = int(s)
        if s not in self._ablagen:
            a = ((self.manifest.get("experten") or {}).get("schichten") or {}).get(str(s))
            if a is None:
                raise Uds7ModellFehler(f"Schicht {s}: keine Expertenablage")
            abl = ExpertenAblage(self.ordner / a["archiv"], erwartet={"schicht": s, "n": a["n"], "formen": a["formen"],
                                                                      "quelltensoren": a["quelltensoren"]})
            self._ablagen[s] = abl
        return self._ablagen[s]

    def bytes_gesamt(self) -> int:
        return int(sum(int(a["bytes"]) for a in (self.manifest.get("archive") or {}).values()) + (self.ordner / KERN).stat().st_size)

    def close(self) -> None:
        for a in self._ablagen.values():
            a.close()
        self._ablagen.clear()
        for a in self._archive.values():
            a.close()
        self._archive.clear()
        self._kern.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def ist_modell(ordner: Path) -> bool:
    return (Path(ordner) / KERN).is_file()


__all__ = ["BELEG", "BELEGE", "FORMAT", "KENNZEICHEN_GGUF", "KERN", "MANIFEST", "MAX_DATEI_MIN", "MAX_DATEI_VORGABE", "ROLLEN", "SCHEMA",
           "SCHEMATA_LESBAR", "ExpertenAblage", "Uds7Modell", "experten_archiv", "experten_mitglied", "ist_modell", "max_datei_pruefen",
           "name_mit_zusatz", "sha", "teil_mitglied", "teil_rohbytes", "teile", "teile_pruefen"]
