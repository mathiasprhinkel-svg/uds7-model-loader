"""Mehrachsiger Benchmark eines UDS7-Modells mit Vergleich über eine Ollama-Schnittstelle.

 Gemessen wird, nie geschätzt; was nicht messbar ist (keine Karte gewählt, kein psutil, kein nvidia-smi), steht als None mit
Grund im Protokoll. Achsen (Profil gchunk: Lesezeit und Größe):

* Datei: Archivbytes gesamt, Rohbytes, Quote, Bytes der Quelle;
* Laden: Zeit, RAM-Spitze des Prozesses, VRAM (torch und Kartenprobe);
* Lesezeit: alle Archive über die native Bibliothek (SHA-256 je Chunk), Experten über den Kartenweg (Nachbildung), dieselben Bytes
  aus der Quelle über numpy (Python-Weg; einen Python-UDS7-Leser enthält das Modul nach nicht), je MB/s und Faktor;
* Antworten: Prefill- und Erzeugungs-Token/s je Prompt, Nachladeverkehr des Pagers je Antwort und je Token;
* Abweichung: Logits UDS7 gegen die Quelle direkt (BF16-Ordner oder GGUF, bitgleich erwartet), Antworten der Vergleichsmodelle gegen
  die Antwort des gemessenen uds7-Modells (Token-Übereinstimmung, erste Abweichung, Textähnlichkeit);
* Vergleichsmodelle (etwa Q4_K_M, Q3_K_S) über die Ollama-Schnittstelle: eval_count/eval_duration, prompt_eval_*, load_duration,
  Größe und VRAM aus /api/ps, Format und Quantisierung aus /api/show.

Ergebnis: JSON-Messprotokoll (`uds7modell.benchmark/1`) und Markdown-Tabelle im Ordner `aus`."""
from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Self

import numpy as np

from uds7modell import __version__, nativ
from uds7modell import ablage as A
from uds7modell.fehler import TabellenFehler

SCHEMA = "uds7modell.benchmark/1"
PROMPTS_VORGABE = ("Erkläre in drei Sätzen, was ein Mixture-of-Experts-Sprachmodell ist.",
                   "Write a Python function that returns the n-th Fibonacci number iteratively.",
                   "Was ist 17 * 23? Antworte nur mit der Zahl.")
MIB = 1 << 20
#: Der Lader sampelt ohne Strafen; Ollama-Modelle bringen sie oft in ihren Parametern mit (Qwen3.6: presence_penalty 1.5). Für den
#: Vergleich gehen sie ausdrücklich neutral mit (Befund, 09.12.2026: Q3_K_S lief mit 1.5, der Lader ohne).
NEUTRAL_OLLAMA = {"presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0}
#: leerer Denkblock, den Qwen-Vorlagen bei think aus in den Prompt setzen; erzeugt ihn ein Modell selbst, zählt er nicht als Antwort
LEERER_DENKBLOCK = "<think>\n\n</think>\n\n"


def _jetzt() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ram_spitze() -> dict[str, Any]:
    """Höchster Arbeitsspeicher des eigenen Prozesses. Windows: peak_wset (Arbeitssatz, zählt auch abgebildete Dateiseiten der
    Archive mit) und getrennt peak_pagefile (höchste private Zusage, also eigener Speicher ohne Dateiabbilder); Linux ru_maxrss."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        spitze = getattr(info, "peak_wset", None)
        if spitze is not None:
            privat = getattr(info, "peak_pagefile", None)
            return {"bytes": int(spitze), "privat_spitze_bytes": int(privat) if privat is not None else None,
                    "quelle": "psutil peak_wset (mit Dateiabbildern); privat = peak_pagefile"}
    except ImportError:
        pass
    try:
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"bytes": int(kb) * (1 if sys.platform == "darwin" else 1024), "quelle": "getrusage ru_maxrss"}
    except ImportError:
        return {"bytes": None, "quelle": "weder psutil noch resource"}


def ram_jetzt() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return None


def _ollama_rss() -> dict[str, Any]:
    try:
        import psutil
    except ImportError:
        return {"bytes": None, "quelle": "psutil fehlt"}
    summe, n = 0, 0
    for p in psutil.process_iter(["name", "memory_info"]):
        name = (p.info.get("name") or "").lower()
        if name.startswith("ollama") and p.info.get("memory_info") is not None:
            summe += int(p.info["memory_info"].rss)
            n += 1
    return {"bytes": summe if n else None, "prozesse": n, "quelle": "RSS der Ollama-Prozesse nach der Antwort (psutil)"}


class KartenProbe:
    """Belegter Kartenspeicher einer Karte, alle `takt` Sekunden in einem Faden (NVML über pynvml, sonst nvidia-smi)."""

    def __init__(self, karte: int | None, takt: float = 0.25) -> None:
        self.karte, self.takt = karte, takt
        self.werte: list[int] = []
        self.grund: str | None = None
        self._stopp = threading.Event()
        self._faden: threading.Thread | None = None
        self._nvml: Any = None
        if karte is None:
            self.grund = "keine Karte gewählt (--karte)"
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(int(karte)))
            self.weg = "NVML"
        except Exception:  # noqa: BLE001 -- NVML fehlt oder lehnt ab: nvidia-smi
            self.weg = "nvidia-smi" if shutil.which("nvidia-smi") else None
            if self.weg is None:
                self.grund = "weder NVML noch nvidia-smi"

    def probe(self) -> int | None:
        if self.karte is None or self.grund:
            return None
        if self._nvml is not None:
            nv, h = self._nvml
            return int(nv.nvmlDeviceGetMemoryInfo(h).used)
        try:
            aus = subprocess.run(["nvidia-smi", f"--id={int(self.karte)}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, encoding="utf-8", timeout=10, check=True).stdout
            return int(float(aus.strip().splitlines()[0])) * MIB
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as f:
            self.grund = f"nvidia-smi: {f}"
            return None

    def _lauf(self) -> None:
        while not self._stopp.wait(self.takt):
            w = self.probe()
            if w is not None:
                self.werte.append(w)

    def __enter__(self) -> Self:
        w = self.probe()
        self.vorher = w
        if w is not None:
            self.werte.append(w)
            self._faden = threading.Thread(target=self._lauf, name="uds7modell-kartenprobe", daemon=True)
            self._faden.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stopp.set()
        if self._faden is not None:
            self._faden.join(timeout=15)
        w = self.probe()
        if w is not None:
            self.werte.append(w)

    def ergebnis(self) -> dict[str, Any]:
        if not self.werte:
            return {"karte": self.karte, "spitze_bytes": None, "grund": self.grund}
        return {"karte": self.karte, "weg": self.weg, "vorher_bytes": self.werte[0], "spitze_bytes": max(self.werte),
                "zuwachs_bytes": max(self.werte) - self.werte[0], "proben": len(self.werte)}


# --- Lesezeit ----------------------------------------------------------------------------------------------------------------------


def lesezeit(ordner: Path | str, quelle: Any = None, *, karte_schicht: bool = True, faeden: int = 8) -> dict[str, Any]:
    """Alle Mitglieder aller Archive nativ lesen (dekodiert, SHA-256 je Chunk durch die Bibliothek); die Experten der ersten
    Expertenschicht zusätzlich über den Kartenweg (Nachbildung auf dem Rechner); mit `quelle` dieselben Tensorbytes aus der Quelle
    über numpy (Python-Weg). Nativ liest `faeden` Mitglieder eines Archivs zugleich (der Leser ist je Faden eigenständig; 1 = wie bisher). Dateicache nicht geleert: der Wert gilt für den jeweiligen Cachezustand."""
    ordner = Path(ordner)
    aus: dict[str, Any] = {"hinweis": "Dateicache nicht geleert; Python-UDS7-Leser nicht im Modul, Python-Weg = Quelle über numpy"}
    with A.Uds7Modell(ordner) as m:
        archive = [A.KERN, *(m.manifest.get("archive") or {})]
        groesse = gesamt_s = 0.0
        puffer = np.empty(0, dtype=np.uint8)
        for name in archive:
            with nativ.Archiv(ordner / name) as a:
                mitglieder = [t["mitglied"] for e in m.manifest["tensoren"] for t in A.teile(e) if t["archiv"] == name]
                if name.startswith("pager-schicht-"):
                    abl_n = int(json.loads(a.lesen(A.EXPERTEN_INDEX).decode("utf-8"))["n"])
                    mitglieder = [A.experten_mitglied(j, r) for j in range(abl_n) for r in A.ROLLEN]
                elif name == A.KERN:
                    mitglieder = [A.MANIFEST] + [b["mitglied"] for b in (m.manifest.get("begleit") or {}).values()]
                groessen = [a.groesse(mit) for mit in mitglieder]
                t0 = time.perf_counter()
                if faeden > 1 and len(mitglieder) > 1:
                    lokal = threading.local()

                    def lies(paar: tuple[str, int], a: Any = a, lokal: Any = lokal) -> None:
                        mit, n = paar
                        p = getattr(lokal, "puffer", None)
                        if p is None or p.size < n:
                            p = lokal.puffer = np.empty(n, dtype=np.uint8)
                        a.lesen_in(mit, p[:n])

                    with ThreadPoolExecutor(max_workers=faeden) as pool:
                        list(pool.map(lies, zip(mitglieder, groessen, strict=True)))
                else:
                    for mit, n in zip(mitglieder, groessen, strict=True):
                        if puffer.size < n:
                            puffer = np.empty(n, dtype=np.uint8)
                        a.lesen_in(mit, puffer[:n])
                gesamt_s += time.perf_counter() - t0
                groesse += sum(groessen)
        aus["nativ"] = {"bytes": int(groesse), "s": round(gesamt_s, 4), "mb_je_s": round(groesse / 1e6 / gesamt_s, 1) if gesamt_s else None,
                        "archive": len(archive), "faeden": faeden}
        schichten = m.schichten_mit_experten()
        if karte_schicht and schichten and nativ.info()["kartenweg"] and m.ablage(schichten[0]).roh_bytes is None:
            abl = m.ablage(schichten[0])
            js = list(range(abl.n))
            t0 = time.perf_counter()
            mitglieder, rollen, ziele = [], [], []
            for p, j in enumerate(js):
                for r, rolle in enumerate(A.ROLLEN):
                    mitglieder.append(A.experten_mitglied(j, rolle))
                    rollen.append(r)
                    ziele.append(p * abl.werte[r])
            puf, tab, zahlen = abl.archiv.karte_sammeln(mitglieder, rollen, ziele)
            t1 = time.perf_counter()
            felder = [np.empty(len(js) * w, dtype=np.uint16) for w in abl.werte]
            stand = nativ.karte_nachbildung(puf, tab, zahlen["stuecke"], felder)
            t2 = time.perf_counter()
            nativ.stand_pruefen(stand, np.concatenate([abl.kartensummen(j) for j in js]))
            roh = sum(f.nbytes for f in felder)
            aus["kartenweg_nachbildung"] = {"schicht": schichten[0], "experten": len(js), "bytes": roh, "puffer_bytes": zahlen["bytes"],
                                            "sammeln_s": round(t1 - t0, 4), "dekodieren_s": round(t2 - t1, 4),
                                            "mb_je_s": round(roh / 1e6 / (t2 - t0), 1) if t2 > t0 else None,
                                            "stuecke": zahlen["stuecke"], "fenster": zahlen["fenster"], "roh": zahlen["roh"]}
        if quelle is not None:
            from uds7modell.quellen import oeffnen

            q = quelle if hasattr(quelle, "roh") else oeffnen(quelle, quantisiert=True)
            t_q, b_q = 0.0, 0
            namen = [e["name"] for e in m.manifest["tensoren"]]
            for s in schichten:
                namen += [v["name"] for v in m.ablage(s).index["quelltensoren"].values()]
            for n in namen:
                roh_q = q.roh(n)
                if puffer.size < roh_q.nbytes:
                    puffer = np.empty(roh_q.nbytes, dtype=np.uint8)
                t0 = time.perf_counter()
                np.copyto(puffer[:roh_q.nbytes], roh_q)
                t_q += time.perf_counter() - t0
                b_q += int(roh_q.nbytes)
            aus["quelle_numpy"] = {"bytes": b_q, "s": round(t_q, 4), "mb_je_s": round(b_q / 1e6 / t_q, 1) if t_q else None}
            if aus["nativ"]["mb_je_s"] and aus["quelle_numpy"]["mb_je_s"]:
                aus["faktor_nativ_gegen_quelle"] = round(aus["nativ"]["mb_je_s"] / aus["quelle_numpy"]["mb_je_s"], 3)
    return aus


# --- Ollama ------------------------------------------------------------------------------------------------------------------------


class Ollama:
    """Kleine Ollama-HTTP-Anbindung (urllib): /api/chat, /api/show, /api/ps, /api/tags."""

    def __init__(self, host: str = "127.0.0.1:11434", *, frist: float = 1800.0) -> None:
        self.basis = (host if host.startswith(("http://", "https://")) else f"http://{host}").rstrip("/")
        self.frist = frist

    def _post(self, pfad: str, koerper: dict[str, Any]) -> dict[str, Any]:
        anf = urllib.request.Request(self.basis + pfad, data=json.dumps(koerper).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(anf, timeout=self.frist) as r:
            return json.loads(r.read().decode("utf-8"))

    def _get(self, pfad: str) -> dict[str, Any]:
        with urllib.request.urlopen(self.basis + pfad, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))

    def chat(self, modell: str, nachrichten: list[dict[str, Any]], optionen: dict[str, Any]) -> dict[str, Any]:
        o = {k: v for k, v in optionen.items() if k in ("temperature", "top_p", "top_k", "num_predict", "num_ctx", "seed", "stop",
                                                         *NEUTRAL_OLLAMA)}
        koerper: dict[str, Any] = {"model": modell, "messages": nachrichten, "stream": False, "options": o}
        if optionen.get("think") is not None:
            koerper["think"] = bool(optionen["think"])
        return self._post("/api/chat", koerper)

    def zeigen(self, modell: str) -> dict[str, Any]:
        try:
            return self._post("/api/show", {"model": modell})
        except (urllib.error.URLError, OSError, ValueError) as f:
            return {"fehler": str(f)}

    def laufend(self) -> list[dict[str, Any]]:
        try:
            return list(self._get("/api/ps").get("models") or [])
        except (urllib.error.URLError, OSError, ValueError):
            return []

    def liste(self) -> list[dict[str, Any]]:
        try:
            return list(self._get("/api/tags").get("models") or [])
        except (urllib.error.URLError, OSError, ValueError):
            return []


def ohne_leeren_denkblock(text: str) -> str:
    return text.removeprefix(LEERER_DENKBLOCK)


def abweichung(referenz: str, text: str, tok: Any = None) -> dict[str, Any]:
    """Antwort gegen die Referenzantwort: Textähnlichkeit (difflib), gemeinsamer Anfang, mit Tokenizer Token-Übereinstimmung und
    erste abweichende Stelle. Ein führender leerer Denkblock zählt auf keiner Seite mit (Ollama schneidet ihn ab)."""
    referenz, text = ohne_leeren_denkblock(referenz), ohne_leeren_denkblock(text)
    aus: dict[str, Any] = {"text_aehnlichkeit": round(difflib.SequenceMatcher(None, referenz, text, autojunk=False).ratio(), 4),
                           "gleicher_anfang_zeichen": len(os.path.commonprefix([referenz, text])), "gleich": referenz == text}
    if tok is not None:
        a, b = tok.kodieren(referenz), tok.kodieren(text)
        erste = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
        aus.update({"token_referenz": len(a), "token_antwort": len(b), "erste_abweichung_token": erste if a != b else None,
                    "token_gleich_anteil": round(sum(x == y for x, y in zip(a, b, strict=False)) / max(1, max(len(a), len(b))), 4)})
    return aus


def _ollama_messen(o: Ollama, modell: str, prompts: list[str], optionen: dict[str, Any], referenz: dict[str, str], tok: Any,
                   karte: int | None, wiederholungen: int = 1) -> dict[str, Any]:
    info = o.zeigen(modell)
    details = info.get("details") or {}
    eintrag = next((m for m in o.liste() if m.get("name") == modell or m.get("model") == modell), {})
    antworten = []
    with KartenProbe(karte) as probe:
        for w, p in ((w, p) for w in range(max(1, int(wiederholungen))) for p in prompts):
            t0, beginn = time.perf_counter(), time.time()
            try:
                r = o.chat(modell, [{"role": "user", "content": p}], optionen)
            except (urllib.error.URLError, OSError, ValueError) as f:
                antworten.append({"prompt": p, "wiederholung": w, "fehler": f"{type(f).__name__}: {f}"})
                continue
            wand = time.perf_counter() - t0
            text = (r.get("message") or {}).get("content") or ""
            ec, ed = r.get("eval_count"), r.get("eval_duration")
            pc, pd = r.get("prompt_eval_count"), r.get("prompt_eval_duration")
            antworten.append({"prompt": p, "wiederholung": w, "beginn_unix": round(beginn, 3), "ende_unix": round(time.time(), 3),
                              "text": text, "eval_count": ec, "eval_duration_ns": ed, "prompt_eval_count": pc,
                              "prompt_eval_duration_ns": pd, "load_duration_ns": r.get("load_duration"),
                              "total_duration_ns": r.get("total_duration"), "wand_s": round(wand, 4),
                              "token_je_s": round(ec / (ed / 1e9), 3) if ec and ed else None,
                              "prefill_token_je_s": round(pc / (pd / 1e9), 3) if pc and pd else None,
                              "fertig_grund": r.get("done_reason"),
                              "abweichung": abweichung(referenz[p], text, tok) if p in referenz else None})
    lauf = next((m for m in o.laufend() if m.get("name") == modell or m.get("model") == modell), {})
    return {"modell": modell, "format": details.get("format"), "quantisierung": details.get("quantization_level"),
            "parameter": details.get("parameter_size"), "familie": details.get("family"), "datei_bytes": eintrag.get("size"),
            "ps_size_bytes": lauf.get("size"), "ps_size_vram_bytes": lauf.get("size_vram"), "karte": probe.ergebnis(),
            "ram_ollama": _ollama_rss(), "antworten": antworten, "fehler": info.get("fehler")}


# --- Gesamtmessung -----------------------------------------------------------------------------------------------------------------


def _mittel(werte: list[Any]) -> float | None:
    w = [float(x) for x in werte if isinstance(x, (int, float))]
    return round(sum(w) / len(w), 3) if w else None


def tempo_basen(antworten: list[dict[str, Any]]) -> dict[str, float | None]:
    """Prefill und Erzeugen je Modellzeile auf derselben Basis: alle Antworten und nur die warmen (Wiederholung ab der zweiten; ohne
    Wiederholung alle). Beide Zeilen der Vergleichstabelle rechnen hiermit (bis 11.12.2026 mittelte die Referenzzeile alle, die
    Ollama-Zeile nur die warmen -- ungleiche Basen, Befund qwen4-A/B: Ollama-Prefill 299,8 warm gegen 209,5 über alle)."""
    ant = [a for a in antworten if "fehler" not in a]
    # Nur bei einem Lauf ohne Wiederholung darf der Kaltwert als Ersatz dienen.
    warm = [a for a in ant if a.get("wiederholung", 0) >= 1]
    if not any(a.get("wiederholung", 0) >= 1 for a in antworten):
        warm = ant
    return {"prefill_alle": _mittel([a.get("prefill_token_je_s") for a in ant]), "prefill_warm": _mittel([a.get("prefill_token_je_s") for a in warm]),
            "erzeugen_alle": _mittel([a.get("token_je_s") for a in ant]), "erzeugen_warm": _mittel([a.get("token_je_s") for a in warm])}


def karte_freigeben(geraet: str) -> dict[str, Any]:
    """Nach einem Lauf auf der Karte den Zwischenspeicher von torch freigeben und den freien Kartenspeicher melden: ohne das
    hält dieser Prozess den Speicher des eigenen Modells weiter, und das Vergleichsmodell (Ollama) bekäme weniger Karte, als es
    im eigenen Betrieb hätte (unfairer Vergleich). Auf der CPU nichts."""
    import gc

    import torch

    gc.collect()
    d = torch.device(geraet)
    if d.type != "cuda" or not torch.cuda.is_available():
        return {}
    torch.cuda.synchronize(d)
    torch.cuda.empty_cache()
    frei, gesamt = torch.cuda.mem_get_info(d)
    return {"frei_bytes": int(frei), "gesamt_bytes": int(gesamt), "torch_belegt_bytes": int(torch.cuda.memory_allocated(d)),
            "torch_reserviert_bytes": int(torch.cuda.memory_reserved(d))}


def messen(ordner: Path | str, *, aus: Path | str, quelle: Path | str | None = None, prompts: list[str] | None = None,
           wiederholungen: int = 1, optionen: dict[str, Any] | None = None, geraet: str = "cpu", tempo: dict[str, Any] | None = None,
           ollama: list[str] | None = None, ollama_host: str = "127.0.0.1:11434", karte: int | None = None,
           mit_lesezeit: bool = True) -> dict[str, Any]:
    """Alle Achsen messen, Protokoll als JSON und Markdown nach `aus` schreiben; Rückgabe das Protokoll (mit `dateien`)."""
    import torch

    from uds7modell import lader

    ordner, aus = Path(ordner), Path(aus)
    prompts = list(prompts or PROMPTS_VORGABE)
    optionen = {"temperature": 0.0, "seed": 0, "num_predict": 128, **(optionen or {})}
    proto: dict[str, Any] = {"schema": SCHEMA, "zeit": _jetzt(), "werkzeug": {"modul": "uds7modell", "version": __version__},
                             "bibliothek": nativ.info(), "geraet": geraet, "optionen": optionen, "prompts": prompts,
                             "wiederholungen": wiederholungen, "python": sys.version.split()[0], "torch": torch.__version__}
    with A.Uds7Modell(ordner) as m:
        mf = m.manifest
        proto["modell"] = {"name": mf["name"], "format": mf["format"], "quantisierung": mf.get("quantisierung"),
                           "familie": (mf.get("bauart") or {}).get("familie"), "zaehlung": mf.get("zaehlung"), "lizenz": mf.get("lizenz"),
                           "quelle": {"art": (mf.get("quelle") or {}).get("art")}}
        roh = sum(int(a.get("roh_bytes") or 0) for a in (mf.get("archive") or {}).values())
        quelle_bytes = sum(int(d["bytes"]) for d in ((mf.get("quelle") or {}).get("dateien") or {}).values())
        proto["datei"] = {"bytes": m.bytes_gesamt(), "roh_bytes": roh, "quote": round(m.bytes_gesamt() / roh, 4) if roh else None,
                          "quelle_bytes": quelle_bytes, "archive": len(mf.get("archive") or {}) + 1}
    ram0 = ram_jetzt()
    probe = KartenProbe(karte)
    t0 = time.perf_counter()
    with probe:
        g = lader.laden(ordner, geraet=geraet, tempo=tempo)
        proto["laden"] = {"s": round(time.perf_counter() - t0, 3), "ram_vorher_bytes": ram0, "ram_nachher_bytes": ram_jetzt(),
                          "tempo": g.tempo}
        proto["laden"].update(ladeteile(proto["laden"]["s"], g.tempo))
        try:
            antworten = []
            verworfen: list[dict[str, Any]] = []
            for w in range(max(1, int(wiederholungen))):
                for p in prompts:
                    beginn = time.time()
                    try:
                        erg = g.antworten([{"role": "user", "content": p}], optionen=optionen)
                    except TabellenFehler as f:            # Expertentabelle: verworfen, gezählt, nicht gemessen
                        verworfen.append({"prompt": p, "wiederholung": w, "bits": f.bits})
                        continue
                    antworten.append({"prompt": p, "wiederholung": w, "beginn_unix": round(beginn, 3), "ende_unix": round(time.time(), 3),
                                      **{k: erg[k] for k in (
                        "text", "tokens_prompt", "tokens_antwort", "fertig_grund", "prompt_s", "erzeugen_s", "dauer_s",
                        "prefill_token_je_s", "token_je_s")}, **{k: erg[k] for k in ("tokens_erzeugt", "token_je_s_text") if k in erg}, "pager": {k: erg["pager"][k] for k in ("antwort", "je_token", "prefill",
                                                                                                    "erzeugen")}})
            proto["antworten"] = antworten
            # Auflage b8 10.12.2026: verworfene Antworten mit Bits; gültig ist eine Messung mit der Tabelle nur bei 0 Verwerfungen
            proto["tabelle"] = {"experten_tabelle": str((tempo or {}).get("experten_tabelle", "aus")), "verworfen": len(verworfen),
                                "verworfene": verworfen, "bits_oder": int(np.bitwise_or.reduce([v["bits"] for v in verworfen]))
                                if verworfen else 0}
            proto["pager_gesamt"] = g.pager.info()
            referenz = {a["prompt"]: a["text"] for a in antworten if a["wiederholung"] == 0}
            proto["wiederholbar"] = not verworfen and all(a["text"] == referenz.get(a["prompt"]) for a in antworten)
            if torch.device(geraet).type == "cuda":
                proto["laden"]["torch_vram_spitze_bytes"] = int(torch.cuda.max_memory_allocated(torch.device(geraet)))
            tok = g.tok
        finally:
            g.close()
    del g                                                       # Netz der Bauart (Karte) freigeben, bevor gemessen oder verglichen wird
    proto["laden"]["karte_danach"] = karte_freigeben(geraet)
    proto["laden"]["karte"] = probe.ergebnis()
    proto["laden"]["ram_spitze"] = ram_spitze()
    proto["zusammenfassung"] = {"prefill_token_je_s": _mittel([a["prefill_token_je_s"] for a in antworten]),
                                "token_je_s": _mittel([a["token_je_s"] for a in antworten]),
                                "experten_gelesen_je_token": _mittel([a["pager"]["je_token"].get("experten_gelesen") for a in antworten]),
                                "bytes_gepackt_je_token": _mittel([a["pager"]["je_token"].get("bytes_gepackt") for a in antworten])}
    if mit_lesezeit:
        proto["lesezeit"] = lesezeit(ordner, quelle)
    if quelle is not None:
        proto["logits"] = logits_vergleich(ordner, quelle, tok.kodieren(prompts[0]), geraet=geraet,
                                           experten_rechnen=str((tempo or {}).get("experten_rechnen", "torch")),
                                           dicht_rechnen=str((tempo or {}).get("dicht_rechnen", "torch")),
                                           dicht_als=str((tempo or {}).get("dicht_als", "entpackt")),
                                           experten_tabelle=str((tempo or {}).get("experten_tabelle", "aus")),
                                           graph=str((tempo or {}).get("graph", "aus")), karte_experten=(tempo or {}).get("karte_experten"),
                                           einbettung=str((tempo or {}).get("einbettung", "karte")))
    proto["vergleich"] = []
    if ollama:
        proto["karte_vor_vergleich"] = karte_freigeben(geraet)
        proto["optionen_ollama"] = {**NEUTRAL_OLLAMA, **optionen}
        o = Ollama(ollama_host)
        for name in ollama:
            proto["vergleich"].append(_ollama_messen(o, name, prompts, proto["optionen_ollama"], referenz, tok, karte, wiederholungen))
    aus.mkdir(parents=True, exist_ok=True)
    stamm = f"benchmark-{proto['modell']['name'].replace(':', '_')}-{datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')}"
    pj, pm = aus / f"{stamm}.json", aus / f"{stamm}.md"
    proto["dateien"] = {"json": str(pj), "markdown": str(pm)}
    pj.write_text(json.dumps(proto, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pm.write_text(markdown(proto), encoding="utf-8")
    return proto


def logits_vergleich(ordner: Path | str, quelle: Path | str, ids: list[int], *, geraet: str = "cpu",
                     experten_rechnen: str = "torch", dicht_rechnen: str = "torch", dicht_als: str = "entpackt",
                     experten_tabelle: str = "aus", graph: str = "aus", karte_experten: int | None = None,
                     einbettung: str = "karte") -> dict[str, Any]:
    """Logits jeder Stelle: UDS7-Modell gegen dieselbe Bauart direkt aus der Quelle (BF16-Ordner oder GGUF über deren Abbildung;
    nacheinander, nie beide zugleich), beide mit denselben Wegen für Experten und dichte Schichten -- einmal alle Stellen in einem
    Vorwärtsschritt, einmal `schrittweise` (je Token ein Schritt mit Zustand, der Weg des Erzeugens; nur dort rechnet der dichte Kern,
    höchstens acht Zeilen je Aufruf, und das MoE-Bündel, `experten_rechnen` 'buendel'). Mit einem Kernweg (`experten_rechnen`
    'kern' oder 'buendel', `dicht_rechnen` 'kern') zusätzlich
    `gegen_float32`: dieselbe GGUF direkt mit dem torch-Weg, Experten entpackt float32 (die float32-Werte der GGUF), dichte Schichten in
    float32 auf denselben Gewichten -- belegt gleich, nicht bitgleich (andere Summenfolge). `dicht_als` 'bloecke': dichte
    Gewichte auf beiden Seiten als GGUF-Blöcke; `gegen_float32` rechnet dann mit deren exakten float32-Werten. `experten_tabelle`
    'karte': die UDS7-Seite rechnet die festen Schichten über die Expertentabelle, die Quelle direkt über das Bündel --
    dieselbe Summenfolge, schrittweise bitgleich erwartet; das Fehlerwort der Tabelle steht unter `tabelle_fehler`. `graph` 'karte'
    (/e1, mit `karte_experten` für alle Schichten fest): `schrittweise` rechnet die UDS7-Seite ab der zweiten Stelle über
    den CUDA-Graph (Aufmerksamkeit über ein Fenster mit Maske: belegt gleich, nicht bitgleich). `einbettung` gilt für die UDS7-Seite
    ('rechner' = Einbettung als Blöcke im Arbeitsspeicher, dieselben Werte)."""
    import torch

    from uds7modell import bauarten, lader

    def schritte(netz: Any) -> Any:
        z = netz.neuer_zustand()
        return torch.cat([netz.vorwaerts([i], z).cpu() for i in ids])

    def schritte_graph(netz: Any) -> Any:
        z = netz.neuer_zustand()
        erst = netz.vorwaerts([ids[0]], z).cpu()
        gs = netz.graph_schritt(z, min(lader.NUM_CTX_VORGABE, -(-(len(ids) + 1) // lader.GRAPH_STELLEN) * lader.GRAPH_STELLEN))
        return torch.cat([erst] + [gs(i).float().cpu() for i in ids[1:]])

    g = lader.laden(ordner, geraet=geraet, tempo={"rechenweg": "eigen", "lese_faeden": 2, "experten_rechnen": experten_rechnen,
                                                  "dicht_rechnen": dicht_rechnen, "dicht_als": dicht_als,
                                                  "experten_tabelle": experten_tabelle, "graph": graph,
                                                  "karte_experten": karte_experten, "einbettung": einbettung})
    try:
        with torch.no_grad():
            a = g.netz.vorwaerts(ids, alle=True).cpu()
            a_s = schritte_graph(g.netz) if graph == "karte" else schritte(g.netz)
        pruefen = getattr(g.netz.g, "tabelle_pruefen", None)
        tabelle_fehler = pruefen() if pruefen is not None else 0
        tabelle = g.tempo.get("experten_tabelle")
    finally:
        g.close()
    del g
    karte_freigeben(geraet)
    q = lader.quell_gewichte(quelle, geraet)
    modul = bauarten.python_lader(q.quelle.familie)
    kern_exp = experten_rechnen in ("kern", "buendel")
    kern = kern_exp or dicht_rechnen == "kern"
    karte = nativ.QuantKarte(torch.device(geraet).index or 0) if kern else None
    if kern_exp:
        q.quant_karte = karte
        q.buendel = experten_rechnen == "buendel"
    if dicht_rechnen == "kern":
        q.dicht_linear = lader.DichtRechner(karte)
        if dicht_als == "bloecke":
            q.bloecke_typen = {d for d in nativ.QUANT_TYPEN if d not in ("F16", "BF16") and karte.typ_da(d)}
    try:
        netz = modul.Modell(q, geraet=geraet)
        with torch.no_grad():
            b = netz.vorwaerts(ids, alle=True).cpu()
            b_s = schritte(netz)
            if kern:
                q.quant_karte, q.entpackt, q.buendel = None, torch.float32, False
                if hasattr(netz, "dicht_setzen"):
                    netz.dicht_setzen(None)
                c32 = netz.vorwaerts(ids, alle=True).cpu()
                c32_s = schritte(netz)
    finally:
        if karte is not None:
            karte.close()
        q.quelle.close()
    del netz
    karte_freigeben(geraet)
    aus = {"token": len(ids), "experten_rechnen": experten_rechnen, "dicht_rechnen": dicht_rechnen, "dicht_als": dicht_als,
           "experten_tabelle": experten_tabelle, "tabelle_fehler": tabelle_fehler, "graph": graph, "einbettung": einbettung,
           "tabelle_schichten": len(tabelle["schichten"]) if tabelle else 0,
           "bitgleich": bool(torch.equal(a, b)),
           "max_abs": float((a - b).abs().max()), "argmax_gleich": bool(torch.equal(a.argmax(-1), b.argmax(-1))),
           "schrittweise": {"bitgleich": bool(torch.equal(a_s, b_s)), "max_abs": float((a_s - b_s).abs().max()),
                            "argmax_gleich": bool(torch.equal(a_s.argmax(-1), b_s.argmax(-1)))}}
    if kern:
        for schl, x, c in (("gegen_float32", a, c32), ("schrittweise_gegen_float32", a_s, c32_s)):
            d = (x.float() - c.float()).abs()
            aus[schl] = {"max_abs": float(d.max()), "rel_max": float(d.max() / c.float().abs().max()),
                         "argmax_gleich": bool(torch.equal(x.argmax(-1), c.argmax(-1)))}
    return aus


def _gb(b: Any) -> str:
    return f"{b / 1e9:.2f}" if isinstance(b, (int, float)) else "–"


def _mib(b: Any) -> str:
    return f"{b / MIB:.0f}" if isinstance(b, (int, float)) else "–"


def _z(w: Any) -> str:
    return "–" if w is None else str(w)


def ladeteile(laden_s: float, stand: Any) -> dict[str, Any]:
    """Vorwärmen des Expertencaches im Ladeteil getrennt (Ladestand `moe_vorwaermen` des Rechenwegs ggml): Sekunden des Vorwärmens
    und des Ladens ohne sie; leer, wenn nicht vorgewärmt wurde."""
    vw = stand.get("moe_vorwaermen") if isinstance(stand, dict) else None
    if not isinstance(vw, dict) or not vw.get("token"):
        return {}
    s = float(vw.get("s") or 0.0)
    return {"moe_vorwaermen_s": round(s, 3), "moe_vorwaermen_token": int(vw["token"]), "ohne_moe_vorwaermen_s": round(laden_s - s, 3)}


def markdown(p: dict[str, Any]) -> str:
    """Markdown-Tabellen aus dem Protokoll."""
    m = p["modell"]
    art = "GGUF" if (m.get("quelle") or {}).get("art") == "gguf" else "BF16"
    zeilen = [f"# Benchmark {m['name']}", "",
              (f"- Zeit: {p['zeit']} · Gerät: {p['geraet']} · Bibliothek: {p['bibliothek'].get('stand')} · "
               f"uds7modell {p['werkzeug']['version']} · torch {p['torch']}"),
              (f"- Optionen: `{json.dumps(p['optionen'], ensure_ascii=False)}` · Prompts: {len(p['prompts'])} · "
               f"Wiederholungen: {p['wiederholungen']} · wiederholbar: {p.get('wiederholbar')}"),
              (f"- Ollama-Optionen: `{json.dumps(p.get('optionen_ollama') or {}, ensure_ascii=False)}` · Token/s des Vergleichs aus den "
               "Wiederholungen ab der zweiten (warm) und aus allen, für jede Zeile auf derselben Basis"),
              f"- Lader-Tempo: `{json.dumps(((p.get('laden') or {}).get('tempo') or {}).get('vorgabe') or {}, ensure_ascii=False)}`",
              *([(f"- Laden {_z(p['laden']['s'])} s, davon Vorwärmen des Expertencaches {_z(p['laden']['moe_vorwaermen_s'])} s "
                 f"({p['laden']['moe_vorwaermen_token']} Token), ohne Vorwärmen {_z(p['laden']['ohne_moe_vorwaermen_s'])} s")]
                if (p.get("laden") or {}).get("moe_vorwaermen_s") is not None else []),
              (f"- Expertentabelle: {(p.get('tabelle') or {}).get('experten_tabelle', 'aus')} · verworfene Antworten "
               f"{(p.get('tabelle') or {}).get('verworfen', 0)} (Bits {(p.get('tabelle') or {}).get('bits_oder', 0)})"), "",
              "## Vergleich", "",
              ("| Modell | Format | Größe GB | Laden s | Prefill Token/s (alle / warm) | Erzeugen Token/s (alle / warm) | VRAM-Spitze MiB | "
               f"RAM MiB (Spitze / privat) | Token gleich zur Antwort von {m['name']} | erste Abweichung (Token) |"), "|---|---|---|---|---|---|---|---|---|---|"]
    karte = (p.get("laden") or {}).get("karte") or {}
    tb = tempo_basen(p.get("antworten") or [])
    zeilen.append(f"| {m['name']} | {m['format']} ({m.get('quantisierung')}) | {_gb(p['datei']['bytes'])} | {_z(p['laden']['s'])} | "
                  f"{_z(tb['prefill_alle'])} / {_z(tb['prefill_warm'])} | {_z(tb['erzeugen_alle'])} / {_z(tb['erzeugen_warm'])} | "
                  f"{_mib(karte.get('spitze_bytes'))} | "
                  f"{_mib((p['laden'].get('ram_spitze') or {}).get('bytes'))} / "
                  f"{_mib((p['laden'].get('ram_spitze') or {}).get('privat_spitze_bytes'))} | Referenz | – |")
    for v in p.get("vergleich") or []:
        ant = [a for a in v["antworten"] if "fehler" not in a]
        tv = tempo_basen(v["antworten"])
        last = [a["load_duration_ns"] / 1e9 for a in ant if a.get("load_duration_ns")]
        ab = [a["abweichung"] for a in ant if a.get("abweichung")]
        zeilen.append(f"| {v['modell']} | {_z(v.get('format'))} ({_z(v.get('quantisierung'))}) | {_gb(v.get('datei_bytes'))} | "
                      f"{_z(round(max(last), 3) if last else None)} | {_z(tv['prefill_alle'])} / {_z(tv['prefill_warm'])} | "
                      f"{_z(tv['erzeugen_alle'])} / {_z(tv['erzeugen_warm'])} | "
                      f"{_mib((v.get('karte') or {}).get('spitze_bytes') or v.get('ps_size_vram_bytes'))} | "
                      f"{_mib((v.get('ram_ollama') or {}).get('bytes'))} (RSS) | {_z(_mittel([a.get('token_gleich_anteil') for a in ab]))} | "
                      f"{', '.join(_z(a.get('erste_abweichung_token')) for a in ab) or '–'} |")
    zeilen += ["", "## Nachladeverkehr (Pager)", "",
               ("| Prompt | Token | Experten gelesen | je Token | Bytes gepackt je Token | "
                "Trefferquote Karte | Trefferquote RAM | Dekodieren CPU s | Dekodieren Karte s | Dekodieren MB/s | Pager MB/s |"),
               "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in p.get("antworten") or []:
        if "fehler" in a:
            continue
        pa, jt = a["pager"]["antwort"], a["pager"]["je_token"]
        zeilen.append(f"| {a['prompt'][:40]} | {a['tokens_prompt']}+{a['tokens_antwort']} | {pa['experten_gelesen']} | "
                      f"{_z(jt.get('experten_gelesen'))} | {_z(jt.get('bytes_gepackt'))} | {_z(pa.get('trefferquote_karte'))} | "
                      f"{_z(pa.get('trefferquote_ram'))} | {_z(pa.get('dekodier_s_cpu'))} | {_z(pa.get('dekodier_s_karte'))} | "
                      f"{_z(pa.get('dekodier_mb_je_s'))} | {_z(pa.get('lade_mb_je_s'))} |")
    le = p.get("lesezeit")
    if le:
        zeilen += ["", "## Lesezeit", "", "| Weg | Bytes | s | MB/s |", "|---|---|---|---|"]
        for weg, titel in (("nativ", "UDS7 nativ (alle Archive)"), ("kartenweg_nachbildung", "Kartenweg Nachbildung (eine Schicht)"),
                           ("quelle_numpy", f"Quelle {art} über numpy (Python)")):
            w = le.get(weg)
            if w:
                zeilen.append(f"| {titel} | {w['bytes']} | {w.get('s', round(w.get('sammeln_s', 0) + w.get('dekodieren_s', 0), 4))} | "
                              f"{_z(w.get('mb_je_s'))} |")
        if le.get("faktor_nativ_gegen_quelle") is not None:
            zeilen.append(f"\nFaktor nativ gegen Quelle (numpy): {le['faktor_nativ_gegen_quelle']} · {le['hinweis']}")
    lg = p.get("logits")
    if lg:
        zeilen += ["", f"## Abweichung zur {art}-Quelle", "",
                   (f"Logits über {lg['token']} Stellen (Experten: {lg.get('experten_rechnen', 'torch')}, dichte Schichten: "
                    f"{lg.get('dicht_rechnen', 'torch')}, als {lg.get('dicht_als', 'entpackt')}, Expertentabelle "
                    f"{lg.get('experten_tabelle', 'aus')} mit {lg.get('tabelle_schichten', 0)} Schichten, Graph "
                    f"{lg.get('graph', 'aus')}): bitgleich {lg['bitgleich']}, "
                    f"größte Abweichung {lg['max_abs']}, argmax gleich {lg['argmax_gleich']}.")]
        sw = lg.get("schrittweise")
        if sw:
            zeilen.append(f"Schrittweise (je Token ein Schritt): bitgleich {sw['bitgleich']}, größte Abweichung {sw['max_abs']}, "
                          f"argmax gleich {sw['argmax_gleich']}.")
        for schl, wie in (("gegen_float32", "alle Stellen"), ("schrittweise_gegen_float32", "schrittweise")):
            g32 = lg.get(schl)
            if g32:
                zeilen.append(f"Gegen die float32-Rechnung der GGUF ({wie}; torch-Weg, Experten entpackt float32): größte Abweichung "
                              f"{g32['max_abs']} (relativ {g32['rel_max']:.2e}), argmax gleich {g32['argmax_gleich']} -- belegt "
                              "gleich, andere Summenfolge.")
    zeilen += ["", "## Datei", "",
               (f"UDS7 {p['datei']['bytes']} Bytes in {p['datei']['archive']} Archiven, roh {p['datei']['roh_bytes']} "
                f"(Quote {p['datei']['quote']}), Quelle {p['datei']['quelle_bytes']} Bytes."), ""]
    return "\n".join(zeilen)


__all__ = ["PROMPTS_VORGABE", "SCHEMA", "KartenProbe", "Ollama", "abweichung", "ladeteile", "lesezeit", "logits_vergleich", "markdown",
           "messen", "ram_spitze", "tempo_basen"]
