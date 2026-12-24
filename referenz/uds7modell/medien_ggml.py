"""Eigener Rechenweg ggml für Bild- und Audiomodelle direkt aus UDS7.

Gerechnet wird im Host `uds7_ggml` (ab Fassung 19, `nativ_ggml/uds7_medien.cpp`) mit eigenen Rechengraphen auf dem ggml aus llama.cpp
b13146; die Gewichte liest der Host über die native UDiSCo-Bibliothek direkt aus den Archiven des UDS7-Modells in die ggml-Tensoren
(SHA-256 je Chunk und Mitglied in der Bibliothek, keine Zwischendatei). Python baut nur den Plan (Name, dtype, Form, Archiv, Mitglied)
und steuert.

Erste Familie: Whisper (Hugging-Face-Namen). `WhisperGgml` kodiert Log-Mel-Merkmale und rechnet Dekodiererschritte; `log_mel` ist eine
eigene numpy-Fassung des Merkmalsrechners (gleiche Rechnung wie transformers `WhisperFeatureExtractor`, Abweichung in
`gegenprobe_whisper` gemessen); `gierig` transkribiert gierig (argmax, ohne Unterdrückungsregeln). Gewichte wahlweise `f16` (Matrizen
bleiben F16, halber Speicher) oder `f32` (alles beim Laden nach float32). ggml-cpu b13146 rechnet F16-Gewichte mit float32-
Aktivierungen (`vec_dot_f16_f32`, `vec_dot_type` F32), anders als BF16, wo ggml-cpu die Aktivierungen auf BF16 rundet: der Kodierer
ist mit beiden Arten bitgleich, die Logits weichen nur in der Summenfolge ab (gemessen 13./14.12.2026, `f16_gegen_f32`).

`gegenprobe_whisper` vergleicht mit transformers (`WhisperForConditionalGeneration`, float32, Zustand aus demselben UDS7-Modell; dass
dieser bitgleich zur Quelle ist, belegt `medien.gegenprobe`): Merkmale, Kodiererausgabe, Logits eines festen Dekodiererschritts
(dieselben Token wie `medien.gegenprobe`) und die gierige Tokenfolge auf dem Prüfsignal `medien.whisper_signal`."""
from __future__ import annotations

import ctypes as c
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

from uds7modell import ablage as A
from uds7modell import ggml
from uds7modell.fehler import BauartFehler, Uds7ModellFehler

#: Familien mit eigenem Rechenweg ggml (Fassung des Hosts, ab der er sie rechnet)
FAMILIEN_GGML = {"whisper": 19}
#: Medienfassung des Hosts (`u7g_medien_fassung`), ab der Whisper auf einer Karte rechnet (`u7g_whisper_laden_geraet`)
WHISPER_KARTE_MEDIENFASSUNG = 3
GEWICHTE = ("f16", "f32")
#: Sondertoken der gierigen Transkription (Namen im Tokenizer; Sprache Englisch, Aufgabe Transkription, ohne Zeitmarken)
WHISPER_PRAEFIX = ("<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>")
WHISPER_ENDE = "<|endoftext|>"


def _host_binden(lib: Any) -> Any:
    if getattr(lib, "_whisper_gebunden", False):
        return lib
    if lib.u7g_fassung() < FAMILIEN_GGML["whisper"]:
        raise Uds7ModellFehler(f"Host uds7_ggml Fassung {lib.u7g_fassung()}: eigener Whisper-Rechenweg erst ab Fassung "
                               f"{FAMILIEN_GGML['whisper']}")
    P, I64 = c.c_void_p, c.c_int64
    for name, rueck, args in (("u7g_whisper_laden", I64, [c.c_char_p, c.c_int, c.c_int]),
                              ("u7g_whisper_kodieren", c.c_int, [I64, P, c.c_int, c.c_int, P, I64]),
                              ("u7g_whisper_dekodieren", c.c_int, [I64, P, c.c_int, P, I64, c.c_int]),
                              ("u7g_whisper_zahlen", c.c_int, [I64, P, c.c_int]),
                              ("u7g_whisper_freigeben", None, [I64])):
        f = getattr(lib, name)
        f.restype, f.argtypes = rueck, args
    if hasattr(lib, "u7g_whisper_laden_geraet"):
        lib.u7g_whisper_laden_geraet.restype = I64
        lib.u7g_whisper_laden_geraet.argtypes = [c.c_char_p, c.c_int, c.c_int, c.c_int]
    lib._whisper_gebunden = True
    return lib


def _medienfassung(lib: Any) -> int:
    return int(lib.u7g_medien_fassung()) if hasattr(lib, "u7g_medien_fassung") else 1


def karte_pruefen(lib: Any, geraet: int) -> None:
    """Whisper auf einer Karte (`geraet` >= 0) braucht den Host ab Medienfassung 3 (`u7g_whisper_laden_geraet`)."""
    if int(geraet) >= 0 and (_medienfassung(lib) < WHISPER_KARTE_MEDIENFASSUNG or not hasattr(lib, "u7g_whisper_laden_geraet")):
        raise Uds7ModellFehler(f"Host uds7_ggml Medienfassung {_medienfassung(lib)}: Whisper auf der Karte erst ab Medienfassung "
                               f"{WHISPER_KARTE_MEDIENFASSUNG} (u7g_whisper_laden_geraet)")


def _konfiguration(m: A.Uds7Modell) -> dict[str, Any]:
    roh = m.datei("config.json")
    if not roh:
        raise BauartFehler(f"{m.name}: Whisper-Rechenweg braucht config.json der Quelle (Begleitdatei)")
    return json.loads(roh.decode("utf-8"))


def whisper_plan(m: A.Uds7Modell) -> str:
    """Plan für den Host: Zeile K mit den Kopfzahlen aus config.json, je Tensor eine Zeile W (Name, dtype, Form in ggml-Reihenfolge,
    Bytes, Teile mit Archivpfad, Mitglied und Bytes). Nur Hugging-Face-Namen (model.encoder.*/model.decoder.*), nur F16/F32."""
    fam = (m.manifest.get("bauart") or {}).get("familie")
    if fam != "whisper":
        raise BauartFehler(f"{m.name}: Bauart {fam!r}, eigener Rechenweg ggml gebaut nur für: {', '.join(FAMILIEN_GGML)}")
    zeilen = []
    for e in m.manifest["tensoren"]:
        n = e["name"]
        if not n.startswith(("model.encoder.", "model.decoder.")):
            raise BauartFehler(f"{m.name}: Tensor {n} -- eigener Rechenweg nur mit Hugging-Face-Namen (model.encoder/decoder)")
        if e["dtype"] not in ("F16", "F32"):
            raise BauartFehler(f"{m.name}: {n} dtype {e['dtype']} (Rechenweg ggml: F16 oder F32)")
        teile = A.teile(e)
        felder = ["W", n, e["dtype"], ",".join(str(int(x)) for x in reversed(e["form"])), str(int(e["bytes"])), str(len(teile))]
        for t in teile:
            felder += [str(m.ordner / t["archiv"]), t["mitglied"], str(int(t["bytes"]))]
        zeilen.append("\t".join(felder))
    k = _konfiguration(m)
    if int(k["encoder_attention_heads"]) != int(k["decoder_attention_heads"]):
        raise BauartFehler(f"{m.name}: Kopfzahl Kodierer {k['encoder_attention_heads']} ungleich Dekodierer {k['decoder_attention_heads']}")
    kopf = [str(int(k[s])) for s in ("num_mel_bins", "d_model", "encoder_attention_heads", "encoder_layers", "decoder_layers",
                                    "vocab_size", "max_source_positions", "max_target_positions")]
    return "\n".join(["\t".join(["K", *kopf]), *zeilen]) + "\n"


# --- Merkmale (eigene numpy-Fassung) ------------------------------------------------------------------------------------------------


def _hz_mel(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    log = f >= 1000.0
    mel = np.where(log, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) * 27.0 / np.log(6.4), mel)
    return mel


def _mel_hz(mel: np.ndarray) -> np.ndarray:
    mel = np.asarray(mel, dtype=np.float64)
    return np.where(mel >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (mel - 15.0)), 200.0 * mel / 3.0)


def mel_filter(n_fft: int, n_mels: int, rate: int) -> np.ndarray:
    """Dreiecksfilter (Slaney-Skala und -Normierung, 0 bis rate/2) als [n_fft//2+1, n_mels], wie transformers `mel_filter_bank`."""
    fft = np.linspace(0, rate // 2, n_fft // 2 + 1)
    pts = _mel_hz(np.linspace(_hz_mel(np.array(0.0)), _hz_mel(np.array(rate / 2)), n_mels + 2))
    diff = np.diff(pts)
    schraeg = pts[None, :] - fft[:, None]
    ab = -schraeg[:, :-2] / diff[:-1]
    auf = schraeg[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(ab, auf))
    return fb * (2.0 / (pts[2:n_mels + 2] - pts[:n_mels]))[None, :]


def log_mel(signal: np.ndarray, vorverarbeitung: dict[str, Any]) -> np.ndarray:
    """Log-Mel-Merkmale [n_mels, n_samples / hop] float32: Signal auf 30 s mit Nullen auffüllen, STFT (Hann periodisch, zentriert mit
    Spiegelung), Leistung, Mel-Filter, log10 mit Untergrenze 1e-10, höchstens 8 unter dem Maximum, (x + 4) / 4."""
    n_fft, hop = int(vorverarbeitung["n_fft"]), int(vorverarbeitung["hop_length"])
    n_samples, n_mels, rate = int(vorverarbeitung["n_samples"]), int(vorverarbeitung["feature_size"]), int(vorverarbeitung["sampling_rate"])
    x = np.zeros(n_samples, dtype=np.float32)
    s = np.asarray(signal, dtype=np.float32)[:n_samples]
    x[:s.size] = s
    xp = np.pad(x.astype(np.float64), n_fft // 2, mode="reflect")
    fenster = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    n_rahmen = 1 + (xp.size - n_fft) // hop
    rahmen = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:n_rahmen] * fenster
    leistung = np.abs(np.fft.rfft(rahmen, axis=1)) ** 2                        # [n_rahmen, n_fft/2+1]
    mel = mel_filter(n_fft, n_mels, rate).T @ leistung[:-1].T                    # [n_mels, n_rahmen-1]
    lg = np.log10(np.maximum(mel, 1e-10))
    lg = np.maximum(lg, lg.max() - 8.0)
    return ((lg + 4.0) / 4.0).astype(np.float32)


# --- Tokenizer (nur Sondertoken und Rückübersetzung) -----------------------------------------------------------------------------


def _byte_dekoder() -> dict[str, int]:
    b = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = b[:]
    n = 0
    for x in range(256):
        if x not in b:
            b.append(x)
            cs.append(256 + n)
            n += 1
    return {chr(ch): bb for bb, ch in zip(b, cs, strict=True)}


class WhisperTokenizer:
    """Sondertoken-Nummern und Text aus tokenizer.json (Byte-BPE wie GPT-2); nur Dekodieren."""

    def __init__(self, roh: bytes) -> None:
        tj = json.loads(roh.decode("utf-8"))
        self.id_text: dict[int, str] = {int(v): k for k, v in tj["model"]["vocab"].items()}
        self.sonder: dict[str, int] = {}
        for t in tj.get("added_tokens") or []:
            self.id_text[int(t["id"])] = t["content"]
            self.sonder[t["content"]] = int(t["id"])
        self._bd = _byte_dekoder()

    def id(self, text: str) -> int:
        if text not in self.sonder:
            raise Uds7ModellFehler(f"Sondertoken {text!r} fehlt im Tokenizer")
        return self.sonder[text]

    def text(self, ids: Sequence[int], *, ohne_sonder: bool = True) -> str:
        teile = []
        for i in ids:
            t = self.id_text.get(int(i), "")
            if ohne_sonder and t in self.sonder:
                continue
            teile.append(t)
        return bytes(self._bd.get(ch, ord("?")) for ch in "".join(teile)).decode("utf-8", "replace")


# --- Rechenweg ------------------------------------------------------------------------------------------------------------------------


class WhisperGgml:
    """Whisper aus UDS7 über den Host `uds7_ggml` (Fassung 19). `gewichte`: 'f16' oder 'f32'; `faeden`: CPU-Fäden; `geraet`: -1 CPU,
    sonst die Karte mit dieser Nummer unter den GPU-Geräten von ggml (ggml-cuda im llama-Ordner, Host ab Medienfassung 3)."""

    def __init__(self, ordner: Path | str, *, gewichte: str = "f16", faeden: int = 4, geraet: int = -1, host: str | None = None,
                 llama: str | None = None) -> None:
        if gewichte not in GEWICHTE:
            raise ValueError(f"gewichte {gewichte!r}: {' oder '.join(GEWICHTE)}")
        self.lib = _host_binden(ggml.host(host, llama))
        self.geraet = int(geraet)
        if self.geraet >= 0:
            ggml.cuda_warnen(self.lib)
        karte_pruefen(self.lib, self.geraet)
        with A.Uds7Modell(ordner) as m:
            self.name = m.name
            self.plan = whisper_plan(m)
            self.konfiguration = _konfiguration(m)
            roh_vv, roh_tok = m.datei("preprocessor_config.json"), m.datei("tokenizer.json")
        self.vorverarbeitung = json.loads(roh_vv.decode("utf-8")) if roh_vv else None
        self.tokenizer = WhisperTokenizer(roh_tok) if roh_tok else None
        self.gewichte, self.faeden = gewichte, int(faeden)
        t0 = time.perf_counter()
        f32 = 1 if gewichte == "f32" else 0
        if self.geraet >= 0:
            h = int(self.lib.u7g_whisper_laden_geraet(self.plan.encode("utf-8"), self.faeden, f32, self.geraet))
        else:
            h = int(self.lib.u7g_whisper_laden(self.plan.encode("utf-8"), self.faeden, f32))
        self.laden_s = time.perf_counter() - t0
        if h <= 0:
            raise Uds7ModellFehler(f"Host uds7_ggml: {self.lib.u7g_fehler().decode('utf-8', 'replace')} ({h})")
        self.h = h
        self.d = int(self.konfiguration["d_model"])
        self.n_audio = int(self.konfiguration["max_source_positions"])
        self.n_vocab = int(self.konfiguration["vocab_size"])
        self.n_mels = int(self.konfiguration["num_mel_bins"])

    def zahlen(self) -> dict[str, Any]:
        z = (c.c_double * 8)()
        n = int(self.lib.u7g_whisper_zahlen(self.h, z, 8))
        aus = {"laden_s": round(self.laden_s, 3), "lade_s_host": round(z[0], 3), "lese_s": round(z[1], 3), "bytes_gelesen": int(z[2]),
               "gewichte_bytes": int(z[3]), "faeden": int(z[4]), "gewichte": self.gewichte, "geraet": self.geraet}
        if n >= 8:                                     # Host ab Medienfassung 3
            aus["geraet"], aus["rechenpuffer_bytes"] = int(z[6]), int(z[7])
        return aus

    def _fehler(self, r: int, was: str) -> None:
        if r != 0:
            raise Uds7ModellFehler(f"Host uds7_ggml {was}: {self.lib.u7g_fehler().decode('utf-8', 'replace')} ({r})")

    def merkmale(self, signal: np.ndarray) -> np.ndarray:
        if not self.vorverarbeitung:
            raise BauartFehler(f"{self.name}: preprocessor_config.json fehlt (Begleitdatei)")
        return log_mel(signal, self.vorverarbeitung)

    def kodieren(self, mel: np.ndarray, *, ausgabe: bool = True) -> np.ndarray | None:
        """Merkmale [n_mels, 2 * n_audio] float32 -> Kodiererausgabe [n_audio, d] (rechnet K/V der Kreuzaufmerksamkeit vor)."""
        mel = np.ascontiguousarray(mel, dtype=np.float32)
        if mel.ndim != 2:
            raise ValueError(f"Merkmale: Form {mel.shape}, erwartet [n_mels, Rahmen]")
        aus = np.empty((self.n_audio, self.d), dtype=np.float32) if ausgabe else None
        r = self.lib.u7g_whisper_kodieren(self.h, mel.ctypes.data, mel.shape[0], mel.shape[1],
                                          None if aus is None else aus.ctypes.data, 0 if aus is None else aus.size)
        self._fehler(r, "kodieren")
        return aus

    def logits(self, ids: Sequence[int], *, nur_letzte: bool = False) -> np.ndarray:
        """Logits [n, n_vocab] (bzw. [n_vocab] mit `nur_letzte`) für die ganze Tokenfolge ab Stelle 0."""
        a = np.ascontiguousarray(np.asarray(ids, dtype=np.int32))
        aus = np.empty((1 if nur_letzte else a.size, self.n_vocab), dtype=np.float32)
        r = self.lib.u7g_whisper_dekodieren(self.h, a.ctypes.data, int(a.size), aus.ctypes.data, int(aus.size), 1 if nur_letzte else 0)
        self._fehler(r, "dekodieren")
        return aus[0] if nur_letzte else aus

    def praefix(self) -> list[int]:
        if not self.tokenizer:
            raise BauartFehler(f"{self.name}: tokenizer.json fehlt (Begleitdatei)")
        return [self.tokenizer.id(t) for t in WHISPER_PRAEFIX]

    def gierig(self, mel: np.ndarray, *, max_neu: int = 24) -> dict[str, Any]:
        """Gierige Transkription (argmax je Schritt, ohne Unterdrückungs- und Zeitmarkenregeln) bis Ende-Token oder `max_neu`."""
        t0 = time.perf_counter()
        self.kodieren(mel, ausgabe=False)
        t1 = time.perf_counter()
        ids = self.praefix()
        ende = self.tokenizer.id(WHISPER_ENDE) if self.tokenizer else -1
        neu, luecken = [], []
        for _ in range(int(max_neu)):
            z = self.logits(ids, nur_letzte=True)
            zwei = np.partition(z, -2)[-2:]
            luecken.append(float(zwei[1] - zwei[0]))
            t = int(np.argmax(z))
            neu.append(t)
            ids.append(t)
            if t == ende:
                break
        t2 = time.perf_counter()
        return {"token": neu, "text": self.tokenizer.text(neu) if self.tokenizer else None, "kodieren_s": round(t1 - t0, 3),
                "dekodieren_s": round(t2 - t1, 3), "schritte": len(neu), "kleinste_luecke": round(min(luecken), 5) if luecken else None}

    def close(self) -> None:
        if getattr(self, "h", 0):
            self.lib.u7g_whisper_freigeben(self.h)
            self.h = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# --- Gegenprobe gegen transformers -----------------------------------------------------------------------------------------------


def _abstand(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "mittel_abs": float(d.mean()), "max_ref": float(np.abs(b).max()),
            "rel": float(d.max() / max(np.abs(b).max(), 1e-30))}


def referenz_whisper(ordner: Path | str, *, seed: int = 0, groesse: int = 4, faeden: int = 4, max_neu: int = 24,
                     mel: np.ndarray | None = None) -> dict[str, Any]:
    """transformers `WhisperForConditionalGeneration` (float32, CPU, `faeden` Fäden) aus dem UDS7-Zustand: Merkmale über
    `WhisperFeatureExtractor`, Kodiererausgabe, Logits des festen Dekodiererschritts wie `medien.gegenprobe` und gierige Tokenfolge
    (Vorwärtsrechnung der ganzen Folge je Schritt, ohne Cache). `mel`: statt der eigenen Merkmale diese nehmen."""
    import torch
    from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

    from uds7modell import medien

    torch.set_num_threads(int(faeden))
    with A.Uds7Modell(ordner) as m:
        k = _konfiguration(m)
        vv = json.loads(m.datei("preprocessor_config.json").decode("utf-8"))
        tok = WhisperTokenizer(m.datei("tokenizer.json"))
    z = medien.zustand(ordner, faeden=faeden)
    modell = WhisperForConditionalGeneration(WhisperConfig.from_dict(k))
    modell.load_state_dict({n: v.float() for n, v in z.items()}, strict=False)
    modell = modell.float().eval()
    fx = WhisperFeatureExtractor(**{a: b for a, b in vv.items() if a not in ("feature_extractor_type", "processor_class")})
    merkmale = fx(medien.whisper_signal(seed), sampling_rate=fx.sampling_rate, return_tensors="np")["input_features"][0]
    x = torch.from_numpy(np.ascontiguousarray(merkmale if mel is None else mel, dtype=np.float32))[None]
    g = torch.Generator().manual_seed(seed)
    ids_fest = torch.cat([torch.tensor([[modell.config.decoder_start_token_id]]),
                          torch.randint(0, modell.config.vocab_size, (1, max(0, groesse - 1)), generator=g)], dim=1)
    with torch.no_grad():
        t0 = time.perf_counter()
        kodiert = modell.model.encoder(x).last_hidden_state
        t1 = time.perf_counter()
        logits = modell(encoder_outputs=(kodiert,), decoder_input_ids=ids_fest, use_cache=False).logits
        t2 = time.perf_counter()
        ids = [tok.id(t) for t in WHISPER_PRAEFIX]
        ende = tok.id(WHISPER_ENDE)
        neu, luecken = [], []
        for _ in range(int(max_neu)):
            zz = modell(encoder_outputs=(kodiert,), decoder_input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].numpy()
            zwei = np.partition(zz, -2)[-2:]
            luecken.append(float(zwei[1] - zwei[0]))
            t = int(np.argmax(zz))
            neu.append(t)
            ids.append(t)
            if t == ende:
                break
        t3 = time.perf_counter()
    return {"merkmale": merkmale, "kodiert": kodiert[0].numpy(), "ids_fest": ids_fest[0].tolist(), "logits_fest": logits[0].numpy(),
            "token": neu, "text": tok.text(neu), "kleinste_luecke": round(min(luecken), 5) if luecken else None,
            "kodieren_s": round(t1 - t0, 3), "schritt_fest_s": round(t2 - t1, 3), "dekodieren_s": round(t3 - t2, 3), "faeden": faeden}


def vergleichen(ggml_modell: WhisperGgml, ref: dict[str, Any], *, seed: int = 0, max_neu: int = 24) -> dict[str, Any]:
    """ggml gegen die transformers-Referenz `ref` (aus `referenz_whisper`): Merkmale (eigene numpy-Fassung gegen transformers),
    Kodiererausgabe und Logits mit den Merkmalen von transformers (Rechenweg allein), gierige Tokenfolge mit den eigenen Merkmalen."""
    from uds7modell import medien

    eigen = ggml_modell.merkmale(medien.whisper_signal(seed))
    t0 = time.perf_counter()
    kod = ggml_modell.kodieren(ref["merkmale"])
    t1 = time.perf_counter()
    lg = ggml_modell.logits(ref["ids_fest"])
    t2 = time.perf_counter()
    gier = ggml_modell.gierig(eigen, max_neu=max_neu)
    stellen_gleich = [bool(int(np.argmax(a)) == int(np.argmax(b))) for a, b in zip(lg, ref["logits_fest"], strict=True)]
    return {"gewichte": ggml_modell.gewichte, "faeden": ggml_modell.faeden, "laden": ggml_modell.zahlen(),
            "sha256": {"kodiert": hashlib.sha256(kod.tobytes()).hexdigest(), "logits_fest": hashlib.sha256(lg.tobytes()).hexdigest()},
            "_ausgaben": {"kodiert": kod, "logits_fest": lg},
            "merkmale": _abstand(eigen, ref["merkmale"]), "kodiert": _abstand(kod, ref["kodiert"]),
            "logits_fest": _abstand(lg, ref["logits_fest"]), "logits_fest_argmax_gleich": stellen_gleich,
            "token_ggml": gier["token"], "token_transformers": ref["token"], "token_gleich": gier["token"] == ref["token"],
            "text_ggml": gier["text"], "text_transformers": ref["text"], "kleinste_luecke_ggml": gier["kleinste_luecke"],
            "kleinste_luecke_transformers": ref["kleinste_luecke"],
            "zeit_s": {"ggml": {"kodieren": round(t1 - t0, 3), "schritt_fest": round(t2 - t1, 3), "gierig_kodieren": gier["kodieren_s"],
                                "gierig_dekodieren": gier["dekodieren_s"]},
                       "transformers": {"kodieren": ref["kodieren_s"], "schritt_fest": ref["schritt_fest_s"],
                                        "gierig_dekodieren": ref["dekodieren_s"]}}}


def gegenprobe_whisper(ordner: Path | str, *, gewichte: Sequence[str] = GEWICHTE, seed: int = 0, groesse: int = 4, faeden: int = 4,
                       max_neu: int = 24, geraet: int = -1, host: str | None = None, llama: str | None = None) -> dict[str, Any]:
    """Eigener Rechenweg ggml gegen transformers (siehe `vergleichen`) je Gewichtsart. Urteil je Art: PASS, wenn die gierige
    Tokenfolge gleich ist, der feste Schritt an jeder Stelle dasselbe argmax hat und die Kodiererausgabe innerhalb der Toleranz liegt
    (`TOLERANZ`, relativ zum Betragsmaximum der Referenz)."""
    ref = referenz_whisper(ordner, seed=seed, groesse=groesse, faeden=faeden, max_neu=max_neu)
    aus: dict[str, Any] = {"seed": seed, "groesse": groesse, "faeden": faeden, "max_neu": max_neu, "geraet": geraet, "je_gewichte": {}}
    ausgaben: dict[str, dict[str, np.ndarray]] = {}
    for art in gewichte:
        with WhisperGgml(ordner, gewichte=art, faeden=faeden, geraet=geraet, host=host, llama=llama) as w:
            v = vergleichen(w, ref, seed=seed, max_neu=max_neu)
        ausgaben[art] = v.pop("_ausgaben")
        v["toleranz_kodiert_rel"] = TOLERANZ[art]
        v["urteil"] = "PASS" if (v["token_gleich"] and all(v["logits_fest_argmax_gleich"])
                                 and v["kodiert"]["rel"] <= TOLERANZ[art]) else "FAIL"
        aus["je_gewichte"][art] = v
    if all(a in ausgaben for a in GEWICHTE):
        # F16 gegen F32: der Kodierer rechnet bitgleich (gemessen), die Logits kleiner Tokenzahlen laufen in ggml-cpu über
        # vec_dot_f16_f32 statt vec_dot_f32 (andere Summenfolge)
        aus["f16_gegen_f32"] = {k: {"bitgleich": bool(np.array_equal(ausgaben["f16"][k], ausgaben["f32"][k])),
                                    **_abstand(ausgaben["f16"][k], ausgaben["f32"][k])} for k in ("kodiert", "logits_fest")}
    return aus


#: Toleranz der Kodiererausgabe (und im Test der Logits) relativ zum Betragsmaximum der Referenz, für beide Gewichtsarten gleich
#: (F16 rechnet mit float32-Aktivierungen, siehe oben). Ursache der Abweichung: andere Summenfolge (ggml: SIMD-Blöcke je Zeile; torch: MKL-
#: sgemm) und eigene exp/erf-Näherungen von ggml in Softmax und GELU, über 2 Faltungen und 32 Schichten. Gemessen 13.12.2026 an
#: whisper-large-v3-turbo: 1,61e-4 (Kodierer), 1,91e-5 (Logits); die Grenze 1e-3 lässt Faktor 6 für andere CPUs, Fadenzahlen und
#: Signale. Ein Fehler im Graphen (falsche Achse, fehlender Bias, tanh- statt erf-GELU) liegt um Größenordnungen darüber.
TOLERANZ = {"f32": 1e-3, "f16": 1e-3}

__all__ = ["FAMILIEN_GGML", "GEWICHTE", "TOLERANZ", "WHISPER_KARTE_MEDIENFASSUNG", "WhisperGgml", "WhisperTokenizer", "gegenprobe_whisper",
           "karte_pruefen", "log_mel", "mel_filter", "referenz_whisper", "vergleichen", "whisper_plan"]
