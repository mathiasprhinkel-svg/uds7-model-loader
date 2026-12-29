"""Quellen eines Modells, nur lesend: safetensors-Ordner (eigener Leser, Speicherabbild) und GGUF-Datei (eigener Kopfleser).

der Konverter liest die Quelle bitgleich und verändert sie nie. Kein Code aus dem Download wird ausgeführt (kein
`trust_remote_code`, kein Pickle); gelesen werden nur der JSON-Kopf von safetensors bzw. der GGUF-Kopf und die Rohbytes."""
from __future__ import annotations

import io
import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import quanten
from uds7modell.fehler import QuellFehler

#: safetensors-dtype -> (numpy-dtype, Bytes je Wert)
DTYPES = {"BF16": ("<u2", 2), "F16": ("<f2", 2), "F32": ("<f4", 4), "F64": ("<f8", 8), "I64": ("<i8", 8), "I32": ("<i4", 4),
          "I16": ("<i2", 2), "I8": ("i1", 1), "U8": ("u1", 1), "BOOL": ("?", 1)}
#: kleine Dateien einer safetensors-Quelle, die mitgehen (Bauart, Tokenizer, Vorlage, Lizenztext)
BEGLEITDATEIEN = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                  "tokenizer.model", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "chat_template.json",
                  "preprocessor_config.json", "LICENSE", "LICENSE.txt", "README.md")
BEGLEIT_GRENZE = 64 << 20
KOPF_GRENZE = 100 << 20
#: GGUF: ggml-Typ -> dtype, die bitgleich übernommen werden; quantisierte Typen (uds7modell.quanten.TYPEN) nur mit
#: `quantisiert=True`, dann als unveränderte Blöcke (dtype = Typname, etwa IQ3_XXS)
GGUF_TYPEN = {0: "F32", 1: "F16", 30: "BF16", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64"}
GGUF_METADATEN = "gguf_metadaten.json"
#: Rohbytes des GGUF-Kopfs als Begleitdatei (ab uds7modell 0.9.0): der Rechenweg ggml baut daraus das Modell typgetreu
GGUF_KOPF = "gguf_kopf.bin"


def _tokenizer_begleit() -> tuple[str, ...]:
    """Begleitdateien optionaler Tokenizer-Module (Haken): das interne Tokenizer-Modul des Eigenmodells ist nicht
    Teil des öffentlichen Laders; fehlt es, gibt es keine solche Begleitdatei."""
    try:
        from uds7modell import byte_bpe
    except ImportError:
        return ()
    return (byte_bpe.DATEI,)


#: Begleitdateien, die einen Tokenizer bringen, wenn der GGUF-Kopf keinen hat (PlanQuelle); aus den optionalen Tokenizer-Modulen
TOKENIZER_BEGLEIT = _tokenizer_begleit()
#: `__metadata__` einer safetensors-Quelle als erzeugte Begleitdatei
ST_METADATEN = "safetensors_metadaten.json"



@dataclass(frozen=True)
class TensorEintrag:
    name: str
    dtype: str                       # safetensors-Name: BF16, F16, F32, ...
    form: tuple[int, ...]            # C-Reihenfolge (numpy)
    datei: str                       # Dateiname der Quelle
    bytes: int


def _datei_lesen(pfad: Path, grenze: int) -> bytes:
    if pfad.is_symlink() or not pfad.is_file():
        raise QuellFehler(f"{pfad.name}: keine gewöhnliche Datei")
    if pfad.stat().st_size > grenze:
        raise QuellFehler(f"{pfad.name}: größer als {grenze} Bytes")
    return pfad.read_bytes()


def text_konfiguration(cfg: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) else cfg


def _medien_erkennen(namen: Any, metadaten: dict[str, Any] | None) -> Any:
    """Medienbauart an Namen und Metadaten (spät importiert: das Bauart-Register zieht torch nach)."""
    from uds7modell.bauarten import medien

    return medien.erkennen(list(namen), metadaten)


def _sprachbauart(familie: str | None) -> bool:
    """Familie mit Eintrag im Bauart-Register, der keine Medienbauart ist."""
    from uds7modell import bauarten

    modul = bauarten.holen(familie)
    return modul is not None and not bauarten.ist_medien(modul)


def familie_aus_konfiguration(cfg: dict[str, Any]) -> str | None:
    """Bauartfamilie aus config.json: `model_type` der text_config (sonst der Wurzel), ohne Endung `_text`."""
    mt = text_konfiguration(cfg).get("model_type") or cfg.get("model_type")
    if not isinstance(mt, str) or not mt:
        return None
    return mt.removesuffix("_text")


class SafetensorsDatei:
    """Eine safetensors-Datei: JSON-Kopf geprüft (Lage, Größe, keine Überlappung), Werte als Speicherabbild."""

    def __init__(self, pfad: Path | str) -> None:
        self.pfad = Path(pfad)
        groesse = self.pfad.stat().st_size
        with open(self.pfad, "rb") as f:
            kopf = f.read(8)
            if len(kopf) != 8:
                raise QuellFehler(f"{self.pfad.name}: zu kurz")
            n = struct.unpack("<Q", kopf)[0]
            if n > KOPF_GRENZE or 8 + n > groesse:
                raise QuellFehler(f"{self.pfad.name}: Kopf ungültig")
            try:
                meta = json.loads(f.read(n).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as fehler:
                raise QuellFehler(f"{self.pfad.name}: Kopf kein JSON ({fehler})") from None
        if not isinstance(meta, dict):
            raise QuellFehler(f"{self.pfad.name}: Kopf kein Objekt")
        self.daten_ab = 8 + n
        rest = groesse - self.daten_ab
        self.tensoren: dict[str, dict[str, Any]] = {}
        bereiche = []
        md = meta.get("__metadata__")
        #: `__metadata__` des Kopfs (Text -> Text), etwa `modelspec.architecture` bei Bildmodellen; leer ohne
        self.metadaten: dict[str, str] = {str(k): str(v) for k, v in md.items()} if isinstance(md, dict) else {}
        for name, e in meta.items():
            if name == "__metadata__":
                continue
            if not isinstance(e, dict) or e.get("dtype") not in DTYPES:
                raise QuellFehler(f"{self.pfad.name}: {name} mit dtype {e.get('dtype') if isinstance(e, dict) else e!r}")
            form = e.get("shape")
            lage = e.get("data_offsets")
            if (not isinstance(form, list) or not all(type(x) is int and x >= 0 for x in form) or not isinstance(lage, list)
                    or len(lage) != 2 or not all(type(x) is int for x in lage)):
                raise QuellFehler(f"{self.pfad.name}: {name} ohne gültige Form oder Lage")
            a, b = lage
            if not 0 <= a <= b <= rest or b - a != math.prod(form) * DTYPES[e["dtype"]][1]:
                raise QuellFehler(f"{self.pfad.name}: {name} Lage {lage} passt nicht zu Form {form}")
            self.tensoren[name] = {"dtype": e["dtype"], "form": tuple(form), "start": a, "ende": b}
            bereiche.append((a, b, name))
        bereiche.sort()
        for (_, b0, n0), (a1, _, n1) in pairwise(bereiche):
            if a1 < b0:
                raise QuellFehler(f"{self.pfad.name}: {n0} und {n1} überlappen")
        self._abbild: np.memmap | None = None

    def _bytes(self) -> np.ndarray:
        if self._abbild is None:
            self._abbild = np.memmap(self.pfad, dtype=np.uint8, mode="r", offset=self.daten_ab)
        return self._abbild

    def roh(self, name: str) -> np.ndarray:
        e = self.tensoren[name]
        return self._bytes()[e["start"]:e["ende"]]

    def array(self, name: str) -> np.ndarray:
        e = self.tensoren[name]
        return self.roh(name).view(DTYPES[e["dtype"]][0]).reshape(e["form"])

    def close(self) -> None:
        self._abbild = None


class SafetensorsQuelle:
    """Ein safetensors-Ordner (mit `model.safetensors.index.json` oder einzelnen `*.safetensors`) oder eine einzelne safetensors-Datei.

    Sprachmodelle brauchen config.json und einen Tokenizer. Bild- und Audiomodelle kommen oft ohne beides, auch als
    einzelne Datei (ComfyUI-Ablage): ohne config.json, ohne `model_type` oder ohne Tokenizer wird die Familie an den Tensornamen
    erkannt (`bauarten.medien.erkennen`); trifft keine Medienbauart, bleibt es beim Fehler wie bisher. Eine einzelne Datei nimmt keine
    Begleitdateien aus ihrem Ordner mit (dort liegen oft fremde Modelle); ihr `__metadata__` geht als erzeugte Begleitdatei
    `safetensors_metadaten.json` mit (`begleit_erzeugt`, keine Quelldatei, nicht in der Herkunftsprüfung)."""

    art = "safetensors"

    def __init__(self, ordner: Path | str) -> None:
        self.pfad = self.ordner = Path(ordner)
        einzeln = self.pfad.is_file() and self.pfad.suffix.lower() == ".safetensors"
        if einzeln:
            if self.pfad.is_symlink():
                raise QuellFehler(f"Quelle {self.pfad} ist keine gewöhnliche Datei")
            self.ordner = self.pfad.parent
        elif not self.ordner.is_dir():
            raise QuellFehler(f"Quelle {self.ordner} ist kein Ordner")
        self.einzeldatei = einzeln
        self.begleit_erzeugt: set[str] = set()
        index = self.ordner / "model.safetensors.index.json"
        karte: dict[str, str] | None = None
        if einzeln:
            dateien = [self.pfad.name]
        elif index.is_file():
            try:
                karte = json.loads(_datei_lesen(index, 64 << 20).decode("utf-8")).get("weight_map")
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as f:
                raise QuellFehler(f"model.safetensors.index.json ungültig: {f}") from None
            if not isinstance(karte, dict) or not karte or not all(isinstance(v, str) and "/" not in v and "\\" not in v
                                                                   for v in karte.values()):
                raise QuellFehler("model.safetensors.index.json ohne gültige weight_map")
            dateien = sorted(set(karte.values()))
        else:
            dateien = sorted(p.name for p in self.ordner.glob("*.safetensors"))
        if not dateien:
            raise QuellFehler(f"{self.ordner}: keine safetensors-Dateien")
        self._dateien: dict[str, SafetensorsDatei] = {}
        self.tensoren: dict[str, TensorEintrag] = {}
        for d in dateien:
            st = self._dateien[d] = SafetensorsDatei(self.ordner / d)
            for n, e in st.tensoren.items():
                if karte is not None and karte.get(n) != d:
                    raise QuellFehler(f"{d}: Tensor {n} steht im Index unter {karte.get(n)!r}")
                if n in self.tensoren:
                    raise QuellFehler(f"Tensor {n} doppelt ({self.tensoren[n].datei}, {d})")
                self.tensoren[n] = TensorEintrag(n, e["dtype"], e["form"], d, int(e["ende"] - e["start"]))
        if karte is not None and set(karte) != set(self.tensoren):
            raise QuellFehler(f"Index nennt Tensoren, die in keiner Datei stehen: {sorted(set(karte) - set(self.tensoren))[:3]}")
        self.begleit: dict[str, bytes] = {}
        for b in BEGLEITDATEIEN if not einzeln else ():
            p = self.ordner / b
            if p.is_file() and not p.is_symlink():
                self.begleit[b] = _datei_lesen(p, BEGLEIT_GRENZE)
        self.metadaten: dict[str, Any] = {}
        st_md: dict[str, Any] = {}
        for d in dateien:
            for k, v in self._dateien[d].metadaten.items():
                st_md.setdefault(k, v)
        self.konfiguration: dict[str, Any] = {}
        if "config.json" in self.begleit:
            try:
                self.konfiguration = json.loads(self.begleit["config.json"].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as f:
                raise QuellFehler(f"config.json kein JSON: {f}") from None
            if not isinstance(self.konfiguration, dict):
                raise QuellFehler("config.json kein Objekt")
        tokenizer = ("tokenizer.json" in self.begleit or {"vocab.json", "merges.txt"} <= set(self.begleit)
                     or "tokenizer.model" in self.begleit)
        self.familie = familie_aus_konfiguration(self.konfiguration)
        medien = _medien_erkennen(self.tensoren, st_md) if (
            "config.json" not in self.begleit or not tokenizer or not _sprachbauart(self.familie)) else None
        if medien is not None and (self.familie is None or not _sprachbauart(self.familie)):
            self.familie = medien.FAMILIE
            self.metadaten = st_md
            if st_md:
                self.begleit[ST_METADATEN] = json.dumps({"dateien": {d: self._dateien[d].metadaten for d in dateien}},
                                                        ensure_ascii=False, sort_keys=True).encode("utf-8")
                self.begleit_erzeugt.add(ST_METADATEN)
            return
        if "config.json" not in self.begleit:
            raise QuellFehler(f"{self.ordner}: config.json fehlt (Bauart unbekannt)")
        if not tokenizer:
            raise QuellFehler(f"{self.ordner}: Tokenizer fehlt (tokenizer.json, vocab.json + merges.txt oder tokenizer.model)")

    def datei_pfad(self, datei: str) -> Path:
        return self.ordner / datei

    def roh(self, name: str) -> np.ndarray:
        """Rohbytes des Tensors (uint8, Speicherabbild, nur lesen)."""
        e = self.tensoren[name]
        return self._dateien[e.datei].roh(name)

    def array(self, name: str) -> np.ndarray:
        e = self.tensoren[name]
        return self._dateien[e.datei].array(name)

    def bits(self, name: str, index: Sequence[int] | None = None) -> np.ndarray:
        """BF16-Bitmuster (uint16) des Tensors, wahlweise nur die Zeilen `index` der ersten Achse."""
        e = self.tensoren[name]
        if e.dtype != "BF16":
            raise QuellFehler(f"{name}: {e.dtype} statt BF16")
        a = self.array(name)
        return a if index is None else a[[int(i) for i in index]]

    def lizenz_hinweis(self) -> str | None:
        """Lizenz aus dem Kopf der README (`license: …` im YAML-Block), sonst None."""
        text = self.begleit.get("README.md", b"").decode("utf-8", "replace")
        if text.startswith("---"):
            for zeile in text[3:].split("\n---", 1)[0].splitlines():
                k, _, v = zeile.partition(":")
                if k.strip() == "license" and v.strip():
                    return v.strip().strip("'\"")
        return None

    def close(self) -> None:
        for d in self._dateien.values():
            d.close()


# --- GGUF --------------------------------------------------------------------------------------------------------------------------

_GGUF_SKALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Leser:
    def __init__(self, f: Any, groesse: int) -> None:
        self.f, self.groesse = f, groesse

    def lies(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise QuellFehler("GGUF abgeschnitten")
        return b

    def zahl(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.lies(struct.calcsize(fmt)))[0]

    def text(self) -> str:
        n = self.zahl("<Q")
        if n > self.groesse:
            raise QuellFehler("GGUF: Textlänge ungültig")
        return self.lies(n).decode("utf-8", "replace")

    def wert(self, typ: int, tiefe: int = 0) -> Any:
        if typ in _GGUF_SKALAR:
            return self.zahl(_GGUF_SKALAR[typ])
        if typ == 8:
            return self.text()
        if typ == 9 and tiefe < 4:
            unter, n = self.zahl("<I"), self.zahl("<Q")
            if n > self.groesse:
                raise QuellFehler("GGUF: Feldlänge ungültig")
            return [self.wert(unter, tiefe + 1) for _ in range(n)]
        raise QuellFehler(f"GGUF: Werttyp {typ} unbekannt")


class GgufQuelle:
    """Eine GGUF-Datei (Fassung 2 und 3; BF16, F16, F32 und Ganzzahltypen bitgleich); die Metadaten gehen vollständig mit.
    `quantisiert=True` nimmt zusätzlich die Blocktypen aus `uds7modell.quanten.TYPEN` an: `roh()` liefert die Blöcke unverändert,
    `form` ist die Form der Werte (Zeilenlänge ein Vielfaches der Blockgröße), entpackt wird erst im Lader."""

    art = "gguf"

    def __init__(self, pfad: Path | str, *, quantisiert: bool = False, mtp_basis: Path | str | None = None) -> None:
        self.pfad = Path(pfad)
        self.quantisiert = bool(quantisiert)
        if self.pfad.is_symlink() or not self.pfad.is_file():
            raise QuellFehler(f"Quelle {self.pfad} ist keine gewöhnliche Datei")
        self.ordner = self.pfad.parent
        groesse = self.pfad.stat().st_size
        with open(self.pfad, "rb") as f:
            le = _Leser(f, groesse)
            if le.lies(4) != b"GGUF":
                raise QuellFehler(f"{self.pfad.name}: keine GGUF-Datei")
            self.version = le.zahl("<I")
            if self.version not in (2, 3):
                raise QuellFehler(f"{self.pfad.name}: GGUF-Fassung {self.version} nicht unterstützt")
            n_t, n_kv = le.zahl("<Q"), le.zahl("<Q")
            if n_t > groesse or n_kv > groesse:
                raise QuellFehler(f"{self.pfad.name}: Kopf ungültig")
            md: dict[str, Any] = {}
            for _ in range(n_kv):
                k = le.text()
                md[k] = le.wert(le.zahl("<I"))
            infos = []
            for _ in range(n_t):
                name = le.text()
                ne = [le.zahl("<Q") for _ in range(le.zahl("<I"))]
                infos.append((name, ne, le.zahl("<I"), le.zahl("<Q")))
            ausrichtung = int(md.get("general.alignment", 32) or 32)
            ab = (f.tell() + ausrichtung - 1) // ausrichtung * ausrichtung
            f.seek(0)
            kopf = f.read(ab)        # Rohkopf (Schlüssel mit GGUF-Typen, Tensortabelle) für den Rechenweg ggml (uds7modell.ggml)
        self.metadaten = md
        self.tensoren: dict[str, TensorEintrag] = {}
        self._versatz: dict[str, int] = {}
        for name, ne, typ, versatz in infos:
            dtype = GGUF_TYPEN.get(int(typ))
            if dtype is None and self.quantisiert and int(typ) in quanten.BLOECKE:
                dtype = quanten.BLOECKE[int(typ)][0]
            if dtype is None:
                raise QuellFehler(f"{name}: ggml-Typ {typ} ist quantisiert oder unbekannt -- die Quelle muss BF16 (oder F16/F32) sein"
                                  if not self.quantisiert else f"{name}: ggml-Typ {typ} hat keine Entpackung in uds7modell.quanten")
            if dtype in quanten.NACH_NAME:
                if not ne or int(ne[0]) % quanten.NACH_NAME[dtype][1]:
                    raise QuellFehler(f"{name}: Zeilenlänge {ne[:1]} kein Vielfaches der Blockgröße von {dtype}")
                n = quanten.bytes_fuer(dtype, math.prod(int(x) for x in ne))
            else:
                n = math.prod(int(x) for x in ne) * DTYPES[dtype][1]
            if ab + versatz + n > groesse:
                raise QuellFehler(f"{name}: Bereich außerhalb der Datei")
            if name in self.tensoren:
                raise QuellFehler(f"Tensor {name} doppelt")
            self.tensoren[name] = TensorEintrag(name, dtype, tuple(int(x) for x in reversed(ne)), self.pfad.name, n)
            self._versatz[name] = ab + versatz
        arch = md.get("general.architecture")
        self.familie = str(arch) if isinstance(arch, str) and arch else None
        if mtp_basis is not None:
            # Der native Server hängt den Zusatz an den Kopf der Basis an.
            # Keine Token oder Lizenz aus einem fremden Kopf in den Zusatz kopieren.
            from uds7modell.bauarten import qwen4exp
            basis = GgufQuelle(mtp_basis, quantisiert=True)
            try:
                basis_md = basis.metadaten
                if arch != qwen4exp.GGUF_FAMILIE or basis.familie != arch:
                    raise QuellFehler("MTP: nur passende qwen4exp-GGUF-Paare")
                prefix = arch + "."
                n = basis_md.get(prefix + "block_count")
                m = md.get(prefix + "nextn_predict_layers")
                if (type(n) is not int or not 0 < n < 65536 or type(m) is not int or not 0 < m <= 64
                        or basis_md.get(prefix + "nextn_predict_layers", 0) != 0
                        or md.get(prefix + "block_count") != n + m
                        or basis_md.get("general.alignment", 32) != md.get("general.alignment", 32)):
                    raise QuellFehler("MTP: Blockfolge oder Ausrichtung passt nicht")
                for feld in ("embedding_length", "expert_count", "expert_feed_forward_length", "expert_used_count"):
                    wert = basis_md.get(prefix + feld)
                    if type(wert) is not int or wert <= 0 or md.get(prefix + feld) != wert:
                        raise QuellFehler(f"MTP: {feld} passt nicht")
                if "tokenizer.ggml.tokens" in md and md["tokenizer.ggml.tokens"] != basis_md["tokenizer.ggml.tokens"]:
                    raise QuellFehler("MTP: Tokenizer passt nicht")
                namen = set(self.tensoren)
                bloecke = tuple(f"blk.{i}." for i in range(n, n + m))
                if (namen.intersection(basis.tensoren) or qwen4exp.nextn_schichten(basis.tensoren)
                        or qwen4exp.nextn_schichten(namen) != set(range(n, n + m))
                        or not all(name.startswith(bloecke) for name in namen)):
                    raise QuellFehler("MTP: keine eindeutige NextN-Fortsetzung")
            finally:
                basis.close()
        elif not isinstance(md.get("tokenizer.ggml.tokens"), list):
            # Bild-/Audiomodelle (mmproj, Diffusions-GGUF, TTS) haben keinen Tokenizer: erkannt an Architektur oder Tensornamen
            medien = None if _sprachbauart(self.familie) else _medien_erkennen(self.tensoren, md)
            if medien is None:
                raise QuellFehler(f"{self.pfad.name}: Tokenizer fehlt (tokenizer.ggml.tokens)")
            self.familie = medien.FAMILIE
        self.begleit_erzeugt = {GGUF_METADATEN, GGUF_KOPF}
        self.begleit = {GGUF_METADATEN: json.dumps({"version": self.version, "metadaten": md}, ensure_ascii=False).encode("utf-8"),
                        GGUF_KOPF: kopf}
        self.konfiguration = {k: v for k, v in md.items() if not (isinstance(v, list) and len(v) > 64)}
        self._abbild: np.memmap | None = None

    def datei_pfad(self, datei: str) -> Path:
        return self.pfad

    def roh(self, name: str) -> np.ndarray:
        if self._abbild is None:
            self._abbild = np.memmap(self.pfad, dtype=np.uint8, mode="r")
        e = self.tensoren[name]
        return self._abbild[self._versatz[name]:self._versatz[name] + e.bytes]

    def array(self, name: str) -> np.ndarray:
        e = self.tensoren[name]
        if e.dtype in quanten.NACH_NAME:
            raise QuellFehler(f"{name}: {e.dtype}-Blöcke -- roh() bzw. uds7modell.quanten")
        return self.roh(name).view(DTYPES[e.dtype][0]).reshape(e.form)

    def bits(self, name: str, index: Sequence[int] | None = None) -> np.ndarray:
        e = self.tensoren[name]
        if e.dtype != "BF16":
            raise QuellFehler(f"{name}: {e.dtype} statt BF16")
        a = self.array(name)
        return a if index is None else a[[int(i) for i in index]]

    def bloecke(self, name: str) -> np.ndarray:
        """Rohbytes eines quantisierten Tensors je Zeile der ersten Achse: [form[0], Bytes je Eintrag] (Sicht ins Abbild)."""
        e = self.tensoren[name]
        if e.dtype not in quanten.NACH_NAME:
            raise QuellFehler(f"{name}: {e.dtype} ist nicht blockquantisiert")
        return self.roh(name).reshape(int(e.form[0]), -1)

    def lizenz_hinweis(self) -> str | None:
        v = self.metadaten.get("general.license")
        return v if isinstance(v, str) and v else None

    def close(self) -> None:
        self._abbild = None


class PlanQuelle(GgufQuelle):
    """Quelle aus GGUF-Kopf und Host-Plan (Zeilen `T name archiv mitglied bytes`, `E name archiv rolle n bytes`, wie `ggml.plan` sie
    schreibt): ein Modell, das schon als UDS7-Archive mit Plan für den Rechenweg ggml vorliegt (etwa eigene Q-Fassungen
    als Kopfdatei und Plantext), ohne GGUF-Datei auf der Platte. Die Tensoren werden aus den Archiven gelesen (native
    Bibliothek, SHA-256 je Chunk und Datei), ein E-Tensor setzt sich aus den Mitgliedern `e<jjjj>.<rolle>` zusammen (Experte j als j-ter
    Block). Nur lesend. Ein Kopf ohne Tokenizer (`tokenizer.ggml.model` none) ist erlaubt, wenn `begleit` einen Tokenizer bringt
    (`TOKENIZER_BEGLEIT`); `begleit` geht als Begleitdatei mit (`quelle/<name>`). Plan-Zeilen anderer Art (U, S, V): Fehler."""

    art = "gguf"

    def __init__(self, kopf: Path | str, plan: Path | str, *, begleit: dict[str, bytes] | None = None) -> None:
        self.kopf_pfad, self.plan_pfad = Path(kopf), Path(plan)
        for p in (self.kopf_pfad, self.plan_pfad):
            if p.is_symlink() or not p.is_file():
                raise QuellFehler(f"Quelle {p} ist keine gewöhnliche Datei")
        self.pfad = self.plan_pfad
        self.ordner = self.plan_pfad.parent
        self.quantisiert = True
        kopf_roh = self.kopf_pfad.read_bytes()
        if len(kopf_roh) > KOPF_GRENZE:
            raise QuellFehler(f"{self.kopf_pfad.name}: Kopf über {KOPF_GRENZE} B")
        le = _Leser(io.BytesIO(kopf_roh), len(kopf_roh))
        if le.lies(4) != b"GGUF":
            raise QuellFehler(f"{self.kopf_pfad.name}: kein GGUF-Kopf")
        self.version = le.zahl("<I")
        if self.version not in (2, 3):
            raise QuellFehler(f"{self.kopf_pfad.name}: GGUF-Fassung {self.version} nicht unterstützt")
        n_t, n_kv = le.zahl("<Q"), le.zahl("<Q")
        md: dict[str, Any] = {}
        for _ in range(n_kv):
            k = le.text()
            md[k] = le.wert(le.zahl("<I"))
        infos = []
        for _ in range(n_t):
            name = le.text()
            ne = [le.zahl("<Q") for _ in range(le.zahl("<I"))]
            infos.append((name, ne, le.zahl("<I"), le.zahl("<Q")))
        self.metadaten = md
        self._zeilen: dict[str, tuple[str, ...]] = {}
        self._dateien: dict[str, Path] = {}
        for zeile in self.plan_pfad.read_text(encoding="utf-8").splitlines():
            if not zeile.strip():
                continue
            felder = zeile.split("\t")
            if not ((felder[0] == "T" and len(felder) == 5) or (felder[0] == "E" and len(felder) == 6)):
                raise QuellFehler(f"{self.plan_pfad.name}: Zeile {felder[:2]} -- nur T und E (U, S, V nicht als Quelle)")
            name, a = felder[1], Path(felder[2])
            if name in self._zeilen:
                raise QuellFehler(f"Plan: Tensor {name} doppelt")
            datei = f"{a.parent.name}/{a.name}"
            if self._dateien.setdefault(datei, a) != a:
                raise QuellFehler(f"Plan: zwei Archive mit dem Kurznamen {datei}")
            self._zeilen[name] = (*felder, datei)
        self.tensoren: dict[str, TensorEintrag] = {}
        for name, ne, typ, _versatz in infos:
            dtype = GGUF_TYPEN.get(int(typ)) or (quanten.BLOECKE[int(typ)][0] if int(typ) in quanten.BLOECKE else None)
            if dtype is None:
                raise QuellFehler(f"{name}: ggml-Typ {typ} hat keine Entpackung in uds7modell.quanten")
            werte = math.prod(int(x) for x in ne)
            n = quanten.bytes_fuer(dtype, werte) if dtype in quanten.NACH_NAME else werte * DTYPES[dtype][1]
            z = self._zeilen.get(name)
            if z is None:
                raise QuellFehler(f"{name}: steht im Kopf, nicht im Plan")
            plan_bytes = int(z[4]) if z[0] == "T" else int(z[4]) * int(z[5])
            if plan_bytes != n:
                raise QuellFehler(f"{name}: Plan {plan_bytes} B, Kopf {n} B")
            self.tensoren[name] = TensorEintrag(name, dtype, tuple(int(x) for x in reversed(ne)), z[-1], n)
        ueber = sorted(set(self._zeilen) - set(self.tensoren))
        if ueber:
            raise QuellFehler(f"Plan: {len(ueber)} Tensoren nicht im Kopf (etwa {ueber[0]})")
        arch = md.get("general.architecture")
        self.familie = str(arch) if isinstance(arch, str) and arch else None
        zusatz = dict(begleit or {})
        if not isinstance(md.get("tokenizer.ggml.tokens"), list) and not (set(zusatz) & set(TOKENIZER_BEGLEIT)):
            raise QuellFehler(f"{self.kopf_pfad.name}: Tokenizer fehlt (weder tokenizer.ggml.tokens noch eine Begleitdatei "
                              f"{', '.join(TOKENIZER_BEGLEIT)})")
        self.begleit_erzeugt = {GGUF_METADATEN, GGUF_KOPF}
        self.begleit = {GGUF_METADATEN: json.dumps({"version": self.version, "metadaten": md}, ensure_ascii=False).encode("utf-8"),
                        GGUF_KOPF: kopf_roh, **zusatz}
        self.konfiguration = {k: v for k, v in md.items() if not (isinstance(v, list) and len(v) > 64)}
        self._abbild = None

    def datei_pfad(self, datei: str) -> Path:
        return self._dateien[datei]

    def roh(self, name: str) -> np.ndarray:
        """Bytes des Tensors als eigene Kopie. Das Archiv wird je Aufruf geöffnet und gleich geschlossen: der native Leser bildet die
        Datei ab, offen gehaltene Abbilder blieben mit allen gelesenen Seiten im Arbeitssatz (Befund 20.12.2026: 18,8 GB beim Umlegen
        einer 19,7-GB-Fassung, Rundreise liest jeden Tensor ein zweites Mal)."""
        from uds7modell import nativ

        z = self._zeilen[name]
        with nativ.Archiv(self._dateien[z[-1]]) as a:
            return self._roh_aus(a, z, name)

    def _roh_aus(self, a: Any, z: tuple[str, ...], name: str) -> np.ndarray:
        if z[0] == "T":
            aus = np.empty(int(z[4]), dtype=np.uint8)
            a.lesen_in(z[3], aus)
            return aus
        rolle, n, je = z[3], int(z[4]), int(z[5])
        aus = np.empty(n * je, dtype=np.uint8)
        for j in range(n):
            mitglied = f"e{j:04d}.{rolle}"
            if a.groesse(mitglied) != je:
                raise QuellFehler(f"{name}: {mitglied} hat {a.groesse(mitglied)} statt {je} Bytes")
            a.lesen_in(mitglied, aus[j * je:(j + 1) * je])
        return aus

    def close(self) -> None:
        self._abbild = None


def _ist_gguf(p: Path) -> bool:
    if p.suffix.lower() == ".gguf":
        return True
    with open(p, "rb") as f:
        return f.read(4) == b"GGUF"


def oeffnen(pfad: Path | str, *, quantisiert: bool = False) -> SafetensorsQuelle | GgufQuelle:
    """safetensors-Ordner, einzelne safetensors-Datei (Bild-/Audiomodelle) oder GGUF-Datei (Endung .gguf oder Kopf 'GGUF', etwa ein
    Ollama-Blob); `quantisiert` nur für GGUF."""
    p = Path(pfad)
    if p.is_file() and not p.is_symlink() and _ist_gguf(p):
        return GgufQuelle(p, quantisiert=quantisiert)
    if p.is_dir() or (p.is_file() and p.suffix.lower() == ".safetensors"):
        return SafetensorsQuelle(p)
    raise QuellFehler(f"Quelle {p}: weder safetensors-Ordner, safetensors-Datei noch .gguf-Datei")


__all__ = [
    "BEGLEITDATEIEN",
    "DTYPES",
    "ST_METADATEN",
    "TOKENIZER_BEGLEIT",
    "GgufQuelle",
    "PlanQuelle",
    "QuellFehler",
    "SafetensorsDatei",
    "SafetensorsQuelle",
    "TensorEintrag",
    "familie_aus_konfiguration",
    "oeffnen",
    "text_konfiguration",
]
