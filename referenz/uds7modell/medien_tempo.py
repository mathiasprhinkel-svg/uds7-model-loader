"""Tempo, Speicher und Gleichheit der Medien-Rechenwege, je Weg in einem eigenen Prozess.

Ablauf je Modell und Größe:

1. `eingabe_schreiben` (CPU, ohne Karte): die Prüfeingabe aus dem Seed als `.npz` (Bild/Video/Audio-VAE: Latente; CLIP-Text: Token;
   CLIP-Vision: Bildfelder; Whisper: Merkmale aus `medien.whisper_signal` über die eigene numpy-Fassung und die festen Token). So
   rechnen beide Wege dieselbe Eingabe, und der ggml-Prozess lädt kein torch.
2. `messen` je Weg (`ggml` eigener Graph, `torch` diffusers/transformers in float32) in einem eigenen Prozess auf demselben Gerät:
   Laden, ein Aufwärmlauf, dann `wiederholungen` gemessene Läufe (torch mit `torch.cuda.synchronize()`; ggml rechnet synchron),
   Spitzen von VRAM (NVML in einem Faden alle 50 ms: je Prozess, wenn der Treiber es meldet, sonst Belegung der Karte minus Belegung
   vor dem Start) und RAM (Spitzenarbeitssatz des Prozesses). Ausgabe als `.npy`/`.npz` neben dem Beleg.
3. `vergleichen`: Ausgaben gegen die torch-Ausgabe (relativ zum Betragsmaximum, Toleranz der Familie) und Tempoverhältnis.

Wache: `zeitgrenze_s` (ganzer Prozess) und `vram_grenze_mib` (Spitze des eigenen Bedarfs); vor dem Start verlangt sie so viel freien
Speicher auf der Karte. Bei Überschreitung schreibt sie den Beleg mit Grund und beendet den Prozess mit Exitcode 3 (vor dem Start
fehlender Speicher: Exitcode 4). Die Karte ist die physische Nummer für NVML (`nvml_karte`; Vorgabe: einzige Zahl in
`CUDA_VISIBLE_DEVICES`, sonst `geraet`); Befehle setzen `CUDA_DEVICE_ORDER=PCI_BUS_ID`, damit CUDA und NVML dieselbe Reihenfolge
haben."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import ablage as A
from uds7modell.fehler import BauartFehler

WEGE = ("ggml", "torch")
# Karten-Regel: auf der Karte ist der Bezug torch mit TF32 auf derselben Karte, Toleranz rel 5e-3;
# Whisper zusätzlich argmax je Stelle gleich, geprüft an den Logits des festen Schritts. Auf der CPU gelten die Toleranzen der Familie
# (1e-4 Graphen, 1e-3 Whisper) gegen torch float32. ggml-cuda legt Faltungseingaben als F16 ab und rechnet F32-Matrizen mit TF32;
# torch mit TF32 ist dieselbe Genauigkeitsklasse.
KARTEN_TOLERANZ = 5e-3
# Ergänzung: eine Probe, die gegen torch mit TF32 über der Grenze liegt,
# ist auch PASS, wenn sie gegen torch float32 auf der Karte höchstens so weit abweicht wie torch mit TF32 selbst und zugleich höchstens
# KARTEN_TOLERANZ; Grund im Urteil: 'Bezug ungenauer als ggml'. Gilt nicht für den gestörten Graphen; argmax bleibt Pflicht.
BEZUG_UNGENAUER = "Bezug ungenauer als ggml"
SCHEMA = "uds7modell.medien_tempo/1"
MIB = 1 << 20


def _familie(ordner: Path | str) -> str:
    with A.Uds7Modell(ordner) as m:
        return str((m.manifest.get("bauart") or {}).get("familie") or "")


def _jetzt() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# --- Eingabe -------------------------------------------------------------------------------------------------------------------------


def eingabe_schreiben(ordner: Path | str, ziel: Path | str, *, seed: int = 0, groesse: int | None = None, bilder: int = 1) -> dict[str, Any]:
    """Prüfeingabe als `.npz` (Schlüssel `x`; Whisper `mel` und `ids`). Gleich der Eingabe der Gegenproben (`medien_graphen.eingabe`,
    `medien_ggml.referenz_whisper` mit eigenen Merkmalen)."""
    fam = _familie(ordner)
    ziel = Path(ziel)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    if fam == "whisper":
        import torch

        from uds7modell import medien, medien_ggml

        with A.Uds7Modell(ordner) as m:
            k = medien_ggml._konfiguration(m)
            vv = json.loads(m.datei("preprocessor_config.json").decode("utf-8"))
        mel = medien_ggml.log_mel(medien.whisper_signal(seed), vv).astype(np.float32)
        g = torch.Generator().manual_seed(seed)
        n = 4 if groesse is None else int(groesse)
        ids = [int(k["decoder_start_token_id"])] + torch.randint(0, int(k["vocab_size"]), (max(0, n - 1),), generator=g).tolist()
        daten = {"mel": mel, "ids": np.asarray(ids, dtype=np.int32)}
    else:
        from uds7modell import medien_graphen

        if fam not in medien_graphen.GRAPHEN:
            raise BauartFehler(f"Familie {fam!r}: kein eigener Graph (gebaut: whisper, {', '.join(medien_graphen.GRAPHEN)})")
        daten = {"x": medien_graphen.eingabe(fam, ordner, seed=seed, groesse=groesse, bilder=bilder)}
    with open(ziel, "wb") as f:
        np.savez(f, **daten)
    return {"familie": fam, "ziel": str(ziel), "seed": seed, "groesse": groesse, "bilder": bilder,
            "formen": {k: list(v.shape) for k, v in daten.items()},
            "sha256": hashlib.sha256(ziel.read_bytes()).hexdigest()}


# --- Wache und Speicher --------------------------------------------------------------------------------------------------------------


def _ram_spitze_bytes() -> int | None:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        if hasattr(mi, "peak_wset"):
            return int(mi.peak_wset)
    except ImportError:
        pass
    if sys.platform != "win32":
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    return None


def _nvml_karte(geraet: int, nvml_karte: int | None) -> int | None:
    if geraet < 0:
        return None
    if nvml_karte is not None:
        return int(nvml_karte)
    sichtbar = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if sichtbar and "," not in sichtbar and sichtbar.lstrip("-").isdigit() and int(sichtbar) >= 0:
        return int(sichtbar)
    return int(geraet)


class Wache:
    """NVML-Abfrage alle 50 ms (VRAM des Prozesses bzw. Zuwachs der Karte), Zeitgrenze, VRAM-Grenze. `beleg` ist das Wörterbuch, das
    bei einem Abbruch mit Grund geschrieben wird."""

    def __init__(self, karte: int | None, *, zeitgrenze_s: float, vram_grenze_mib: float, beleg: dict[str, Any], ziel: Path) -> None:
        self.karte, self.zeitgrenze_s, self.vram_grenze_mib = karte, float(zeitgrenze_s), float(vram_grenze_mib)
        self.beleg, self.ziel = beleg, ziel
        self.pid = os.getpid()
        self.spitze_prozess_mib: float | None = None
        self.spitze_karte_mib = 0.0
        self.basis_karte_mib = 0.0
        self.art = "keine Karte"
        self._halt = threading.Event()
        self._faden: threading.Thread | None = None
        self._nvml = None
        self._h = None
        self.t0 = time.monotonic()
        if karte is not None:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(int(karte))
            info = pynvml.nvmlDeviceGetMemoryInfo(self._h)
            self.basis_karte_mib = info.used / MIB
            self.frei_mib = info.free / MIB
            self.name = pynvml.nvmlDeviceGetName(self._h)
            self.pci = pynvml.nvmlDeviceGetPciInfo(self._h).busId
            self.name = self.name.decode() if isinstance(self.name, bytes) else str(self.name)
            self.pci = self.pci.decode() if isinstance(self.pci, bytes) else str(self.pci)
            self.art = "Karte minus Belegung vor dem Start"

    def vorher(self) -> dict[str, Any]:
        if self._h is None:
            return {"karte": None}
        return {"karte": self.karte, "name": self.name, "pci": self.pci, "belegt_mib": round(self.basis_karte_mib, 1),
                "frei_mib": round(self.frei_mib, 1)}

    def _probe(self) -> float:
        pynvml = self._nvml
        info = pynvml.nvmlDeviceGetMemoryInfo(self._h)
        karte = info.used / MIB
        self.spitze_karte_mib = max(self.spitze_karte_mib, karte)
        try:
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(self._h):
                if p.pid == self.pid and p.usedGpuMemory is not None:
                    v = p.usedGpuMemory / MIB
                    self.spitze_prozess_mib = max(self.spitze_prozess_mib or 0.0, v)
                    self.art = "je Prozess (NVML)"
        except pynvml.NVMLError:
            pass
        return self.bedarf_mib()

    def bedarf_mib(self) -> float:
        if self.spitze_prozess_mib is not None:
            return self.spitze_prozess_mib
        return max(0.0, self.spitze_karte_mib - self.basis_karte_mib)

    def _abbruch(self, grund: str, code: int) -> None:
        self.beleg["urteil"] = "ABBRUCH"
        self.beleg["grund"] = grund
        self.beleg["vram"] = self.zahlen()
        self.beleg["ram_spitze_mib"] = _mib(_ram_spitze_bytes())
        self.beleg["ende"] = _jetzt()
        _beleg_schreiben(self.ziel, self.beleg)
        sys.stderr.write(f"medien-tempo: {grund}\n")
        sys.stderr.flush()
        os._exit(code)

    def _lauf(self) -> None:
        while not self._halt.wait(0.05):
            if time.monotonic() - self.t0 > self.zeitgrenze_s:
                self._abbruch(f"Zeitgrenze {self.zeitgrenze_s:g} s überschritten", 3)
            if self._h is not None and self._probe() > self.vram_grenze_mib:
                self._abbruch(f"VRAM-Grenze {self.vram_grenze_mib:g} MiB überschritten ({self.bedarf_mib():.0f} MiB, {self.art})", 3)

    def start(self) -> None:
        if self._h is not None and self.frei_mib < self.vram_grenze_mib:
            self._abbruch(f"Karte {self.karte} hat nur {self.frei_mib:.0f} MiB frei, verlangt {self.vram_grenze_mib:g} MiB "
                          f"(belegt {self.basis_karte_mib:.0f} MiB; fremder Lauf?)", 4)
        self._faden = threading.Thread(target=self._lauf, name="medien-tempo-wache", daemon=True)
        self._faden.start()

    def stopp(self) -> None:
        self._halt.set()
        if self._faden:
            self._faden.join()
        if self._h is not None:
            self._probe()

    def zahlen(self) -> dict[str, Any]:
        if self._h is None:
            return {"art": self.art}
        return {"art": self.art, "spitze_mib": round(self.bedarf_mib(), 1),
                "spitze_prozess_mib": None if self.spitze_prozess_mib is None else round(self.spitze_prozess_mib, 1),
                "karte_spitze_mib": round(self.spitze_karte_mib, 1), "karte_vorher_mib": round(self.basis_karte_mib, 1)}


def _mib(b: int | None) -> float | None:
    return None if b is None else round(b / MIB, 1)


def _beleg_schreiben(ziel: Path, beleg: dict[str, Any]) -> None:
    ziel.parent.mkdir(parents=True, exist_ok=True)
    tmp = ziel.with_suffix(ziel.suffix + ".tmp")
    tmp.write_text(json.dumps(beleg, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, ziel)


# --- Wege ----------------------------------------------------------------------------------------------------------------------------


def _auf_geraet(modell: Any, dev: Any) -> Any:
    """Nur belegte Parameter und Puffer verschieben (die Referenzmodelle sind teils auf `meta` gebaut, etwa ohne Kodierer)."""
    import torch

    for mod in modell.modules():
        for n, p in list(mod._parameters.items()):
            if p is not None and not p.is_meta:
                mod._parameters[n] = torch.nn.Parameter(p.detach().to(dev), requires_grad=False)
        for n, b in list(mod._buffers.items()):
            if b is not None and not b.is_meta:
                mod._buffers[n] = b.to(dev)
    return modell


def _torch_modell(fam: str, ordner: Path | str, faeden: int) -> Any:
    from uds7modell import medien, medien_graphen

    with A.Uds7Modell(ordner) as m:
        konfiguration = medien_graphen._konfiguration(m) if fam != "whisper" else None
        if fam == "whisper":
            from uds7modell import medien_ggml

            konfiguration = medien_ggml._konfiguration(m)
    z = medien.zustand(ordner, faeden=faeden)
    if fam == "clip_vision":
        return medien_graphen._cv_referenz_modell(ordner, z).eval()
    if fam == "vae_wan":
        return medien_graphen._wan_referenz_modell(z).eval()
    modell = medien._modell_bauen(fam, z, konfiguration)
    if fam == "whisper":
        modell.load_state_dict({k: v.float() for k, v in z.items()}, strict=False)
    else:
        modell.load_state_dict({k: v.float() for k, v in medien._anpassen(z, modell.state_dict()).items()}, strict=False)
    return modell.float().eval()


class _TorchWeg:
    def __init__(self, fam: str, ordner: Path | str, geraet: int, faeden: int, tf32: bool = False) -> None:
        import torch

        torch.set_num_threads(int(faeden))
        # Ohne tf32: float32 wie die CPU-Referenz. Mit tf32=True der Bezug der Karten-Regel 'torch mit TF32 auf der Karte' (10 Bit
        # Mantisse in Matrixmultiplikation und Faltung, wie die F16-Zwischenstufe in ggml-cuda), siehe KARTEN_TOLERANZ.
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = bool(tf32)
        self.torch, self.fam = torch, fam
        self.dev = torch.device("cpu" if geraet < 0 else f"cuda:{int(geraet)}")
        self.modell = _auf_geraet(_torch_modell(fam, ordner, faeden), self.dev)
        self._sync()
        self.gewichte_bytes = int(sum(p.numel() * p.element_size() for p in self.modell.parameters() if not p.is_meta))

    def _sync(self) -> None:
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize(self.dev)

    def rechnen(self, e: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        torch = self.torch
        with torch.no_grad():
            if self.fam == "whisper":
                kod = self.modell.model.encoder(torch.from_numpy(e["mel"])[None].to(self.dev)).last_hidden_state
                self._sync()
                t = time.perf_counter()
                lg = self.modell(encoder_outputs=(kod,), decoder_input_ids=torch.from_numpy(e["ids"].astype(np.int64))[None].to(self.dev),
                                 use_cache=False).logits
                self._sync()
                self.schritt_s = time.perf_counter() - t
                return {"kodiert": kod[0].float().cpu().numpy(), "logits_fest": lg[0].float().cpu().numpy()}
            x = e["x"]
            if self.fam == "clip_text":
                y = self.modell(input_ids=torch.from_numpy(x.astype(np.int64))[None].to(self.dev)).last_hidden_state[0]
            elif self.fam == "clip_vision":
                gh, gw = int(x.shape[0]), int(x.shape[1])
                y = self.modell(torch.from_numpy(x.reshape(gh * gw, -1)).to(self.dev),
                                grid_thw=torch.tensor([[1, gh, gw]], device=self.dev)).pooler_output
            else:
                y = self.modell.decode(torch.from_numpy(x).to(self.dev)).sample
            self._sync()
            return {"y": y.float().cpu().numpy()}

    def zahlen(self) -> dict[str, Any]:
        aus: dict[str, Any] = {"gewichte_bytes": self.gewichte_bytes, "torch": self.torch.__version__}
        if self.dev.type == "cuda":
            aus["torch_vram_spitze_mib"] = _mib(int(self.torch.cuda.max_memory_allocated(self.dev)))
            aus["torch_vram_reserviert_spitze_mib"] = _mib(int(self.torch.cuda.max_memory_reserved(self.dev)))
            aus["karte_name"] = self.torch.cuda.get_device_name(self.dev)
        return aus

    def close(self) -> None:
        del self.modell


class _GgmlWeg:
    def __init__(self, fam: str, ordner: Path | str, geraet: int, faeden: int, gewichte: str, stoerung: bool, host: str | None,
                 llama: str | None) -> None:
        self.fam = fam
        if fam == "whisper":
            from uds7modell import medien_ggml

            if stoerung:
                raise BauartFehler("whisper: kein gestörter Graph gebaut (Negativfälle in tests/test_uds7modell_medien_ggml.py)")
            self.w = medien_ggml.WhisperGgml(ordner, gewichte=gewichte, faeden=faeden, geraet=geraet, host=host, llama=llama)
        else:
            from uds7modell import medien_graphen

            self.w = medien_graphen.MedienGraph(ordner, gewichte=gewichte, faeden=faeden, geraet=geraet, stoerung=stoerung, host=host,
                                                llama=llama)

    def rechnen(self, e: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.fam == "whisper":
            kod = self.w.kodieren(e["mel"])
            t = time.perf_counter()
            lg = self.w.logits(e["ids"].tolist())
            self.schritt_s = time.perf_counter() - t
            return {"kodiert": kod, "logits_fest": lg}
        return {"y": self.w.rechnen(e["x"])}

    def zahlen(self) -> dict[str, Any]:
        return self.w.zahlen()

    def close(self) -> None:
        self.w.close()


def messen(ordner: Path | str, eingabe: Path | str, ziel: Path | str, *, weg: str, geraet: int = -1, gewichte: str = "f32",
           wiederholungen: int = 5, faeden: int = 8, stoerung: bool = False, host: str | None = None, llama: str | None = None,
           zeitgrenze_s: float = 600.0, vram_grenze_mib: float = 6000.0, nvml_karte: int | None = None,
           tf32: bool = False) -> dict[str, Any]:
    """Ein Weg in diesem Prozess: Laden, Aufwärmlauf, `wiederholungen` Läufe; Beleg `ziel` (JSON) und Ausgabe `ziel`.npz.
    `tf32` nur für torch auf der Karte: Bezug der Karten-Regel (KARTEN_TOLERANZ)."""
    if weg not in WEGE:
        raise ValueError(f"weg {weg!r}: {' oder '.join(WEGE)}")
    if tf32 and (weg != "torch" or geraet < 0):
        raise ValueError("tf32 nur für weg torch auf der Karte")
    ziel = Path(ziel)
    fam = _familie(ordner)
    with np.load(eingabe) as d:
        e = {k: d[k] for k in d.files}
    beleg: dict[str, Any] = {"schema": SCHEMA, "start": _jetzt(), "familie": fam, "ordner": str(ordner), "eingabe": str(eingabe),
                             "eingabe_sha256": hashlib.sha256(Path(eingabe).read_bytes()).hexdigest(),
                             "eingabe_formen": {k: list(v.shape) for k, v in e.items()}, "weg": weg, "geraet": geraet,
                             "gewichte": gewichte if weg == "ggml" else "float32", "stoerung": stoerung, "faeden": faeden, "tf32": tf32,
                             "wiederholungen": wiederholungen, "pid": os.getpid(), "plattform": platform.platform(),
                             "umgebung": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "UDS7_GGML_HOST",
                                                                         "UDS7_GGML_LLAMA")},
                             "grenzen": {"zeit_s": zeitgrenze_s, "vram_mib": vram_grenze_mib}}
    wache = Wache(_nvml_karte(geraet, nvml_karte), zeitgrenze_s=zeitgrenze_s, vram_grenze_mib=vram_grenze_mib, beleg=beleg, ziel=ziel)
    beleg["karte_vorher"] = wache.vorher()
    wache.start()
    ram0 = _ram_spitze_bytes()
    t0 = time.perf_counter()
    w = (_GgmlWeg(fam, ordner, geraet, faeden, gewichte, stoerung, host, llama) if weg == "ggml"
         else _TorchWeg(fam, ordner, geraet, faeden, tf32=tf32))
    laden_s = time.perf_counter() - t0
    ram_geladen = _ram_spitze_bytes()
    t = time.perf_counter()
    aus = w.rechnen(e)
    erster_s = time.perf_counter() - t
    laeufe, schritte = [], []
    for _ in range(int(wiederholungen)):
        t = time.perf_counter()
        aus = w.rechnen(e)
        laeufe.append(time.perf_counter() - t)
        if fam == "whisper":
            schritte.append(w.schritt_s)
    zahlen = w.zahlen()
    w.close()
    wache.stopp()
    npz = ziel.with_suffix(".npz")
    with open(npz, "wb") as f:
        np.savez(f, **aus)
    beleg.update({
        "laden_s": round(laden_s, 4), "erster_lauf_s": round(erster_s, 4),
        "laeufe_s": [round(v, 4) for v in laeufe],
        "median_s": round(statistics.median(laeufe), 4) if laeufe else None, "min_s": round(min(laeufe), 4) if laeufe else None,
        "zahlen": zahlen, "vram": wache.zahlen(),
        "ram_spitze_mib": _mib(_ram_spitze_bytes()), "ram_vor_laden_mib": _mib(ram0), "ram_nach_laden_spitze_mib": _mib(ram_geladen),
        "ausgabe": str(npz), "ausgabe_formen": {k: list(v.shape) for k, v in aus.items()},
        "ausgabe_sha256": {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in aus.items()},
        "urteil": "GEMESSEN", "ende": _jetzt()})
    if fam == "whisper":
        beleg["schritt_fest_median_s"] = round(statistics.median(schritte), 4) if schritte else None
    _beleg_schreiben(ziel, beleg)
    return beleg


# --- Vergleich -----------------------------------------------------------------------------------------------------------------------


def _toleranz(fam: str, gewichte: str) -> float:
    if fam == "whisper":
        from uds7modell import medien_ggml

        return float(medien_ggml.TOLERANZ.get(gewichte, 1e-3))
    from uds7modell import medien_graphen

    return float(medien_graphen.TOLERANZ[fam])


def _abstand(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"form": list(a.shape), "form_bezug": list(b.shape), "rel": float("inf")}
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "mittel_abs": float(d.mean()), "max_bezug": float(np.abs(b).max()),
            "rel": float(d.max() / max(float(np.abs(b).max()), 1e-30))}


def vergleichen(bezug: Path | str, proben: list[Path | str], *, karten_regel: bool = False) -> dict[str, Any]:
    """Jede Probe (Beleg aus `messen`) gegen den Bezug (torch-Beleg): Abstand je Ausgabe, Urteil (gestörter Graph: muss außerhalb der
    Toleranz liegen; Whisper zusätzlich argmax je Stelle des festen Schritts), Tempo- und Speicherverhältnis.
    `karten_regel`: Bezug muss torch mit TF32 sein, Toleranz KARTEN_TOLERANZ; bei Whisper zählt der Abstand der Logits des festen
    Schritts (der Kodierer steht mit Abstand im Beleg). Proben mit TF32 im Vergleich ohne Karten-Regel stehen mit Urteil INFO."""
    b = json.loads(Path(bezug).read_text(encoding="utf-8"))
    if karten_regel and not b.get("tf32"):
        raise BauartFehler(f"{bezug}: die Karten-Regel verlangt den Bezug torch mit TF32 (medien-tempo --tf32)")
    with np.load(b["ausgabe"]) as d:
        ref = {k: d[k] for k in d.files}
    aus: dict[str, Any] = {"schema": SCHEMA + "#vergleich", "zeit": _jetzt(), "bezug": str(bezug), "familie": b["familie"], "proben": [],
                           "regel": "karte" if karten_regel else "familie"}
    gesamt = True
    for p in proben:
        pb = json.loads(Path(p).read_text(encoding="utf-8"))
        if pb["eingabe_sha256"] != b["eingabe_sha256"]:
            raise BauartFehler(f"{p}: andere Eingabe als der Bezug")
        with np.load(pb["ausgabe"]) as d:
            ist = {k: d[k] for k in d.files}
        tol = KARTEN_TOLERANZ if karten_regel else _toleranz(b["familie"], pb.get("gewichte", "f32"))
        ab = {k: _abstand(ist[k], ref[k]) for k in ref}
        rel = ab["logits_fest"]["rel"] if karten_regel and "logits_fest" in ab else max(v["rel"] for v in ab.values())
        eintrag: dict[str, Any] = {"probe": str(p), "weg": pb["weg"], "geraet": pb["geraet"], "gewichte": pb.get("gewichte"),
                                   "stoerung": pb.get("stoerung", False), "abstand": ab, "toleranz_rel": tol}
        if "logits_fest" in ref:
            eintrag["argmax_gleich"] = [bool(int(np.argmax(x)) == int(np.argmax(y))) for x, y in zip(ist["logits_fest"], ref["logits_fest"],
                                                                                                    strict=True)]
        innen = rel <= tol and all(eintrag.get("argmax_gleich", [True]))
        eintrag["urteil"] = ("PASS" if not innen else "FAIL") if eintrag["stoerung"] else ("PASS" if innen else "FAIL")
        if pb.get("tf32"):
            eintrag["urteil"] = "INFO"   # torch mit TF32 als Probe (Zusatzvergleich gegen float32): zur Einordnung, zählt nicht
        if pb.get("median_s") and b.get("median_s"):
            eintrag["tempo_faktor"] = round(b["median_s"] / pb["median_s"], 3)      # > 1: Probe schneller als der Bezug
        for k in ("median_s", "min_s", "laden_s", "ram_spitze_mib"):
            eintrag[k] = pb.get(k)
        eintrag["vram_spitze_mib"] = (pb.get("vram") or {}).get("spitze_mib")
        gesamt = gesamt and eintrag["urteil"] in ("PASS", "INFO")
        aus["proben"].append(eintrag)
    aus["bezug_zahlen"] = {k: b.get(k) for k in ("geraet", "median_s", "min_s", "laden_s", "ram_spitze_mib")}
    aus["bezug_zahlen"]["vram_spitze_mib"] = (b.get("vram") or {}).get("spitze_mib")
    aus["urteil"] = "PASS" if gesamt else "FAIL"
    return aus


def _rel_regel(eintrag: dict[str, Any]) -> float:
    ab = eintrag["abstand"]
    return float(ab["logits_fest"]["rel"]) if "logits_fest" in ab else max(float(v["rel"]) for v in ab.values())


def karten_regel_ergaenzen(v_karte: dict[str, Any], v_float32: dict[str, Any] | None) -> dict[str, Any]:
    """Ergänzung der Karten-Regel auf `v_karte` (Vergleich gegen torch mit TF32) anwenden, mit `v_float32` (Vergleich gegen torch
    float32 auf der Karte, darin torch mit TF32 als Probe): eine nicht gestörte Probe mit FAIL wird PASS, wenn ihr Abstand zu float32
    höchstens so groß ist wie der von torch mit TF32 und höchstens KARTEN_TOLERANZ, argmax gleich. Ändert und liefert `v_karte`."""
    if not v_float32:
        return v_karte
    f32 = {Path(p["probe"]).name: p for p in v_float32["proben"]}
    tf32 = [p for p in v_float32["proben"] if p.get("urteil") == "INFO"]
    if not tf32:
        return v_karte
    rel_bezug = _rel_regel(tf32[0])
    for p in v_karte["proben"]:
        q = f32.get(Path(p["probe"]).name)
        if p["urteil"] != "FAIL" or p.get("stoerung") or q is None or not all(q.get("argmax_gleich", [True])):
            continue
        rel = _rel_regel(q)
        p["ergaenzung"] = {"rel_float32": rel, "rel_tf32_gegen_float32": rel_bezug}
        if rel <= rel_bezug and rel <= KARTEN_TOLERANZ:
            p["urteil"], p["grund"] = "PASS", BEZUG_UNGENAUER
    v_karte["urteil"] = "PASS" if all(p["urteil"] in ("PASS", "INFO") for p in v_karte["proben"]) else "FAIL"
    return v_karte


def reihe_neu_bewerten(reihe_json: Path | str, ziel: Path | str | None = None) -> dict[str, Any]:
    """Eine fertige Reihe aus ihren Belegen nach der geltenden Karten-Regel neu bewerten (ohne neue Messung); schreibt `ziel`
    (Vorgabe: reihe-bewertet.json daneben)."""
    reihe_json = Path(reihe_json)
    r = json.loads(reihe_json.read_text(encoding="utf-8"))
    for e in r["eintraege"]:
        gut = [n for n, v in e["laeufe"].items() if v["rc"] == 0]
        beleg = {n: Path(v["beleg"]) for n, v in e["laeufe"].items()}
        ggml = [beleg[n] for n in gut if n.startswith("ggml-")]
        if "torch-karte" in gut:
            e["vergleich_karte_float32"] = vergleichen(beleg["torch-karte"], ggml + ([beleg["torch-tf32-karte"]]
                                                                                       if "torch-tf32-karte" in gut else []))
        if "torch-tf32-karte" in gut and ggml:
            e["vergleich_karte"] = karten_regel_ergaenzen(vergleichen(beleg["torch-tf32-karte"], ggml, karten_regel=True),
                                                          e.get("vergleich_karte_float32"))
    r["neu_bewertet"] = _jetzt()
    r["urteil"] = ("ABBRUCH" if r.get("abgebrochen") else
                   "PASS" if all(x.get("vergleich_karte", {}).get("urteil") == "PASS" for x in r["eintraege"]) else "FAIL")
    _beleg_schreiben(Path(ziel) if ziel else reihe_json.with_name("reihe-bewertet.json"), r)
    return r


# --- Reihe ---------------------------------------------------------------------------------------------------------------------------


def _jobs(fam: str, cpu_bezug: bool) -> list[tuple[str, list[str], bool]]:
    """(Name, Schalter, auf der Karte) je Messung eines Eintrags; der torch-Lauf auf der Karte ist der Bezug."""
    jobs = [("torch-karte", ["--weg", "torch", "--geraet", "0"], True),
            ("torch-tf32-karte", ["--weg", "torch", "--geraet", "0", "--tf32"], True),
            ("ggml-f32-karte", ["--weg", "ggml", "--geraet", "0", "--gewichte", "f32"], True),
            ("ggml-f16-karte", ["--weg", "ggml", "--geraet", "0", "--gewichte", "f16"], True)]
    if fam != "whisper":
        jobs.append(("ggml-stoerung-karte", ["--weg", "ggml", "--geraet", "0", "--gewichte", "f32", "--stoerung", "--wiederholungen", "1"],
                     True))
    if cpu_bezug:
        jobs.append(("torch-cpu", ["--weg", "torch", "--geraet", "-1", "--wiederholungen", "1"], False))
    return jobs


def reihe(plan: Path | str, ziel: Path | str, *, karte: int, wiederholungen: int = 5, faeden: int = 8, zeitgrenze_s: float = 600.0,
          vram_grenze_mib: float = 10000.0, nur: list[str] | None = None, python: str = sys.executable) -> dict[str, Any]:
    """Messreihe aus `plan` (JSON-Liste: `name`, `ordner`, optional `groesse`, `bilder`, `cpu_bezug`) auf der physischen Karte `karte`:
    je Eintrag die Eingabe (einmal, CPU) und je Messung ein eigener Prozess `medien-tempo` mit `CUDA_VISIBLE_DEVICES=karte`,
    `CUDA_DEVICE_ORDER=PCI_BUS_ID`, Zeit- und VRAM-Wache; danach `vergleichen` gegen den torch-Lauf auf der Karte (und, mit
    `cpu_bezug`, gegen torch auf der CPU). Meldet ein Prozess, dass die Karte nicht frei ist (Exitcode 4), endet die Reihe."""
    import subprocess

    ziel = Path(ziel)
    ziel.mkdir(parents=True, exist_ok=True)
    eintraege = json.loads(Path(plan).read_text(encoding="utf-8"))
    aus: dict[str, Any] = {"schema": SCHEMA + "#reihe", "start": _jetzt(), "plan": str(plan), "karte": karte,
                           "wiederholungen": wiederholungen, "faeden": faeden, "grenzen": {"zeit_s": zeitgrenze_s, "vram_mib": vram_grenze_mib},
                           "eintraege": []}
    umgebung = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONIOENCODING": "utf-8"}
    halt = False
    for e in eintraege:
        if halt or (nur and e["name"] not in nur):
            continue
        fam = _familie(e["ordner"])
        ein = ziel / f"{e['name']}-ein.npz"
        r_e: dict[str, Any] = {"name": e["name"], "familie": fam, "ordner": e["ordner"], "laeufe": {}}
        if not ein.is_file():
            r_e["eingabe"] = eingabe_schreiben(e["ordner"], ein, seed=int(e.get("seed", 0)), groesse=e.get("groesse"),
                                               bilder=int(e.get("bilder", 1)))
        for name, schalter, auf_karte in _jobs(fam, bool(e.get("cpu_bezug"))):
            beleg = ziel / f"{e['name']}-{name}.json"
            env = {**umgebung, "CUDA_VISIBLE_DEVICES": str(karte) if auf_karte else "-1"}
            befehl = [python, "-X", "utf8", "-m", "uds7modell", "--json", "medien-tempo", e["ordner"], str(ein), str(beleg), *schalter,
                      "--faeden", str(faeden), "--zeitgrenze-s", str(zeitgrenze_s), "--vram-grenze-mib", str(vram_grenze_mib),
                      "--nvml-karte", str(karte)]
            if "--wiederholungen" not in schalter:
                befehl += ["--wiederholungen", str(wiederholungen)]
            t0 = time.perf_counter()
            try:
                r = subprocess.run(befehl, capture_output=True, text=True, encoding="utf-8", env=env, timeout=zeitgrenze_s + 120, check=False)
                rc, fehler = r.returncode, r.stderr[-2000:]
            except subprocess.TimeoutExpired:
                rc, fehler = -9, "äußere Zeitgrenze"
            r_e["laeufe"][name] = {"rc": rc, "s": round(time.perf_counter() - t0, 1), "beleg": str(beleg),
                                   "fehler": None if rc == 0 else fehler}
            print(json.dumps({"zeit": _jetzt(), "eintrag": e["name"], "lauf": name, "rc": rc}, ensure_ascii=False), flush=True)
            if rc == 4:
                halt = True
                break
        gut = [n for n, v in r_e["laeufe"].items() if v["rc"] == 0]
        ggml = [ziel / f"{e['name']}-{n}.json" for n in gut if n.startswith("ggml-")]
        if "torch-karte" in gut:                    # Zusatzangabe: gegen torch float32 ohne TF32 (Toleranz der Familie, zählt nicht)
            proben = ggml + ([ziel / f"{e['name']}-torch-tf32-karte.json"] if "torch-tf32-karte" in gut else [])
            if proben:
                r_e["vergleich_karte_float32"] = vergleichen(ziel / f"{e['name']}-torch-karte.json", proben)
        if "torch-tf32-karte" in gut and ggml:      # maßgeblich: Karten-Regel gegen torch mit TF32, mit Ergänzung
            r_e["vergleich_karte"] = karten_regel_ergaenzen(
                vergleichen(ziel / f"{e['name']}-torch-tf32-karte.json", ggml, karten_regel=True), r_e.get("vergleich_karte_float32"))
        if "torch-cpu" in gut:
            proben = [ziel / f"{e['name']}-{n}.json" for n in gut if n not in ("torch-cpu", "ggml-stoerung-karte", "torch-tf32-karte")]
            if proben:
                r_e["vergleich_cpu"] = vergleichen(ziel / f"{e['name']}-torch-cpu.json", proben)
        aus["eintraege"].append(r_e)
        _beleg_schreiben(ziel / "reihe.json", aus)
    aus["ende"] = _jetzt()
    aus["abgebrochen"] = halt
    aus["urteil"] = ("ABBRUCH" if halt else
                     "PASS" if all(x.get("vergleich_karte", {}).get("urteil") == "PASS" for x in aus["eintraege"]) else "FAIL")
    _beleg_schreiben(ziel / "reihe.json", aus)
    return aus


__all__ = ["BEZUG_UNGENAUER", "KARTEN_TOLERANZ", "SCHEMA", "WEGE", "Wache", "eingabe_schreiben", "messen", "reihe", "vergleichen"]
