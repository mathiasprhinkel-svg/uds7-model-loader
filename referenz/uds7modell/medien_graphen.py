"""Eigene ggml-Rechengraphen weiterer Bild-, Audio- und Videomodelle direkt aus UDS7 -- kein stable-diffusion.cpp, kein ComfyUI, kein Download.

Gerechnet wird im Host `uds7_ggml` (Medienfassung ab 2, `nativ_ggml/uds7_medien_graphen.cpp`) auf dem ggml aus llama.cpp b13146; die
Gewichte liest der Host über die native UDiSCo-Bibliothek direkt aus den Archiven in die ggml-Tensoren (SHA-256 je Chunk und Mitglied in
der Bibliothek, keine Zwischendatei). Python baut nur den Plan (Familie, Kennzahlen, je Tensor Name, dtype, Form, Archiv, Mitglied) und
steuert. Geladen wird nur, was der Graph braucht (etwa nur der Dekodierer einer VAE).

Familien (`GRAPHEN`): `vae_kl` (diffusers AutoencoderKL.decode: Latente -> Bild), `clip_text` (transformers CLIPTextModel:
last_hidden_state), `oobleck_vae` (diffusers AutoencoderOobleck.decode: Latente -> Audio). Whisper hat seinen eigenen Weg in
`medien_ggml`.

`gegenprobe` rechnet dasselbe Modell aus demselben UDS7-Zustand mit diffusers bzw. transformers (float32, CPU) und vergleicht relativ
zum Betragsmaximum der Referenz (`TOLERANZ`); zusätzlich rechnet sie den absichtlich falschen Graphen der Familie (`stoerung`, je
Familie ein anderer Fehler) und verlangt, dass er außerhalb der Toleranz liegt (Negativfall: die Gegenprobe muss einen falschen Graphen
erkennen). Gemessen werden je Weg Laden, Rechnen und Speicher (nativ: Gewichte und Rechenpuffer aus dem Host; beide Wege: Zuwachs des
Arbeitssatzes des Prozesses über psutil)."""
from __future__ import annotations

import ctypes as c
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

from uds7modell import ablage as A
from uds7modell import ggml
from uds7modell.fehler import BauartFehler, Uds7ModellFehler

#: Familien mit eigenem Graphen dieser Datei -> Medienfassung des Hosts, ab der er sie rechnet
GRAPHEN = {"vae_kl": 2, "clip_text": 2, "oobleck_vae": 2, "vae_wan": 2, "clip_vision": 2}
#: Aufgabe je Familie (so heißt der Aufruf im Host)
AUFGABE = {"vae_kl": "dekodieren", "clip_text": "kodieren", "oobleck_vae": "dekodieren", "vae_wan": "dekodieren",
           "clip_vision": "kodieren"}
#: was der Graph je Familie braucht (Präfixe der Tensornamen); alles andere bleibt im Archiv
TEIL = {"vae_kl": ("decoder.", "post_quant_conv."), "clip_text": ("text_model.embeddings.", "text_model.encoder.",
                                                                   "text_model.final_layer_norm.", "embeddings.", "encoder.",
                                                                   "final_layer_norm."),
        "oobleck_vae": ("decoder.",), "vae_wan": ("decoder.", "conv2."),
        "clip_vision": ("v.", "mm.")}
#: Vorgabe der Eingabegröße der Gegenprobe (Kantenlänge der Latenten, Tokenzahl, Latentlänge), wie `medien.gegenprobe`
GROESSE = {"vae_kl": 16, "clip_text": 16, "oobleck_vae": 32, "vae_wan": 16, "clip_vision": 16}
GEWICHTE = ("f32", "f16")
#: Toleranz relativ zum Betragsmaximum der Referenz je Familie, für f32 und f16 gleich (BF16 rechnet immer float32; F16-Matrizen rechnet
#: ggml-cpu b13146 mit float32-Aktivierungen, `vec_dot_f16_f32`). Ursache der Abweichung: andere Summenfolge (ggml: Kacheln in
#: conv_2d_direct und SIMD-Blöcke je Zeile; torch: oneDNN/MKL), eigene exp-/sin-Näherungen von ggml in SiLU, Softmax, GELU und Snake,
#: Norm in GroupNorm/LayerNorm in anderer Reihenfolge. Gemessen 19.12.2026 an den echten Modellen (CPU, 8 Fäden): vae_kl Z-Image-Turbo
#: 4,1e-6 (16 x 16) und 1,19e-5 (64 x 64), FLUX.2-VAE 8,1e-6; clip_text CLIP-L 3,0e-7 (16 Token) und 5,6e-7 (77); oobleck_vae ACE-Step
#: 7,3e-6 (Länge 32). Die Grenze 1e-4 lässt Faktor 8 über dem größten Messwert (für andere CPUs, Fäden und Eingaben); die absichtlich
#: falschen Graphen (`stoerung`) lagen bei 0,19 bis 3,6e5, also mindestens drei Größenordnungen darüber.
TOLERANZ: dict[str, float] = {"vae_kl": 1e-4, "clip_text": 1e-4, "oobleck_vae": 1e-4, "vae_wan": 1e-4, "clip_vision": 1e-4}


def _host_binden(lib: Any, familie: str) -> Any:
    soll = GRAPHEN[familie]
    hat = int(lib.u7g_medien_fassung()) if hasattr(lib, "u7g_medien_fassung") else 1
    if hat < soll:
        raise Uds7ModellFehler(f"Host uds7_ggml Medienfassung {hat}: eigener Rechenweg {familie} erst ab Medienfassung {soll} "
                               f"(u7g_medien_fassung)")
    if getattr(lib, "_medien_graphen_gebunden", False):
        return lib
    P, I64 = c.c_void_p, c.c_int64
    for name, rueck, args in (("u7g_medien_laden", I64, [c.c_char_p, c.c_int, c.c_int, c.c_int]),
                              ("u7g_medien_rechnen", c.c_int, [I64, c.c_char_p, P, P, P, I64, P]),
                              ("u7g_medien_zahlen", c.c_int, [I64, P, c.c_int]),
                              ("u7g_medien_freigeben", None, [I64])):
        f = getattr(lib, name)
        f.restype, f.argtypes = rueck, args
    lib._medien_graphen_gebunden = True
    return lib


def _familie(m: A.Uds7Modell) -> str:
    fam = (m.manifest.get("bauart") or {}).get("familie")
    if fam not in GRAPHEN:
        raise BauartFehler(f"{m.name}: Bauart {fam!r}, eigener Graph gebaut nur für: {', '.join(GRAPHEN)} (Whisper: medien_ggml)")
    return str(fam)


def _konfiguration(m: A.Uds7Modell) -> dict[str, Any] | None:
    roh = m.datei("config.json")
    return json.loads(roh.decode("utf-8")) if roh else None


def _kennzahlen(fam: str, m: A.Uds7Modell, namen: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Was nicht in den Tensorformen steht: Kopfzahl, eps und Aktivierung (CLIP), Gruppen (VAE); aus config.json, sonst die Regel, die
    auch `medien._clip_text` bzw. diffusers als Vorgabe nimmt."""
    k = _konfiguration(m) or {}
    if fam == "clip_text":
        tok = namen.get("embeddings.token_embedding.weight")
        if tok is None:
            raise BauartFehler(f"{m.name}: embeddings.token_embedding.weight fehlt")
        breite = int(tok["form"][1])
        akt = str(k.get("hidden_act", "quick_gelu"))
        if akt not in ("quick_gelu", "gelu"):
            raise BauartFehler(f"{m.name}: hidden_act {akt!r} (gebaut: quick_gelu, gelu)")
        return {"n_kopf": int(k.get("num_attention_heads", breite // 64)), "eps": float(k.get("layer_norm_eps", 1e-5)),
                "aktivierung": 0 if akt == "quick_gelu" else 1}
    if fam == "vae_kl":
        return {"gruppen": int(k.get("norm_num_groups", 32))}
    if fam == "clip_vision":
        g = (m.manifest.get("bauart") or {}).get("konfiguration") or {}
        if g.get("clip.projector_type") != "qwen3vl_merger" or any(g.get("clip.vision.is_deepstack_layers") or []):
            raise BauartFehler(f"{m.name}: Projektor {g.get('clip.projector_type')!r} (gebaut: qwen3vl_merger ohne deepstack)")
        # rope_theta: Vorgabe von transformers Qwen3_5VisionConfig (axial, 10000); in der GGUF nicht abgelegt
        return {"n_kopf": int(g["clip.vision.attention.head_count"]), "eps": float(g.get("clip.vision.attention.layer_norm_epsilon", 1e-6)),
                "merge": int(g.get("clip.vision.spatial_merge_size", 2)), "rope_theta": 10000.0}
    return {}


def plan(m: A.Uds7Modell, *, stoerung: bool = False, transp_matmul: bool | None = None) -> str:
    """Plan für den Host: Zeile F (Familie), Zeilen P (Kennzahlen; mit `stoerung` zusätzlich `P stoerung 1`; `transp_matmul` True/False
    setzt den Weg der transponierten Faltung bei oobleck_vae, None = Vorgabe des Hosts: Karte Matrixmultiplikation, CPU ggml), je gebrauchtem Tensor eine
    Zeile W (Name, dtype, Form in ggml-Reihenfolge, Bytes, Teile mit Archivpfad, Mitglied und Bytes). CLIP-Namen ohne `text_model.`."""
    fam = _familie(m)
    zeilen: list[str] = []
    namen: dict[str, dict[str, Any]] = {}
    for e in m.manifest["tensoren"]:
        n = e["name"]
        if not n.startswith(TEIL[fam]) or n.endswith("position_ids"):
            continue
        if e["dtype"] not in ("F16", "F32", "BF16"):
            raise BauartFehler(f"{m.name}: {n} dtype {e['dtype']} (eigener Graph: F16, F32 oder BF16)")
        kurz = n.removeprefix("text_model.") if fam == "clip_text" else n
        if kurz in namen:
            raise BauartFehler(f"{m.name}: {kurz} doppelt (mit und ohne text_model.)")
        namen[kurz] = e
        teile = A.teile(e)
        felder = ["W", kurz, e["dtype"], ",".join(str(int(x)) for x in reversed(e["form"])), str(int(e["bytes"])), str(len(teile))]
        for t in teile:
            felder += [str(m.ordner / t["archiv"]), t["mitglied"], str(int(t["bytes"]))]
        zeilen.append("\t".join(felder))
    if not zeilen:
        raise BauartFehler(f"{m.name}: keine Tensoren für den Graphen {fam} (Präfixe {', '.join(TEIL[fam])})")
    kopf = [f"F\t{fam}"] + [f"P\t{k}\t{v}" for k, v in _kennzahlen(fam, m, namen).items()]
    if stoerung:
        kopf.append("P\tstoerung\t1")
    if transp_matmul is not None:
        kopf.append(f"P\ttransp_matmul\t{int(bool(transp_matmul))}")
    return "\n".join([*kopf, *zeilen]) + "\n"


class MedienGraph:
    """Ein Medienmodell aus UDS7 über den eigenen ggml-Graphen. `gewichte`: 'f32' (alles float32) oder 'f16' (F16-Matrizen bleiben F16;
    BF16 wird immer float32); `geraet`: -1 CPU, sonst Kartennummer (CUDA-Variante von ggml im llama-Ordner); `stoerung`: der absichtlich
    falsche Graph der Familie (nur für die Gegenprobe)."""

    def __init__(self, ordner: Path | str, *, gewichte: str = "f32", faeden: int = 4, geraet: int = -1, stoerung: bool = False,
                 host: str | None = None, llama: str | None = None, transp_matmul: bool | None = None) -> None:
        if gewichte not in GEWICHTE:
            raise ValueError(f"gewichte {gewichte!r}: {' oder '.join(GEWICHTE)}")
        with A.Uds7Modell(ordner) as m:
            self.name, self.familie = m.name, _familie(m)
            self.plan = plan(m, stoerung=stoerung, transp_matmul=transp_matmul)
        self.lib = _host_binden(ggml.host(host, llama), self.familie)
        self.gewichte, self.faeden, self.geraet, self.stoerung = gewichte, int(faeden), int(geraet), bool(stoerung)
        if self.geraet >= 0:
            ggml.cuda_warnen(self.lib)
        t0 = time.perf_counter()
        h = int(self.lib.u7g_medien_laden(self.plan.encode("utf-8"), self.faeden, 1 if gewichte == "f32" else 0, self.geraet))
        self.laden_s = time.perf_counter() - t0
        if h <= 0:
            raise Uds7ModellFehler(f"Host uds7_ggml: {self.lib.u7g_fehler().decode('utf-8', 'replace')} ({h})")
        self.h = h

    def _fehler(self, r: int) -> None:
        if r != 0:
            raise Uds7ModellFehler(f"Host uds7_ggml {self.familie}: {self.lib.u7g_fehler().decode('utf-8', 'replace')} ({r})")

    def rechnen(self, eingabe: np.ndarray) -> np.ndarray:
        """Eingabe in numpy-Form (Latente [1, C, h, w], [1, C, L] bzw. Wan [1, C, T, h, w], Token [n]) -> Ausgabe in numpy-Form (float32)."""
        ids = self.familie == "clip_text"
        x = np.ascontiguousarray(eingabe, dtype=np.int32 if ids else np.float32)
        if self.familie == "vae_wan":
            if x.ndim != 5 or x.shape[0] != 1:
                raise ValueError(f"vae_wan: Latente [1, z, T, h, w] erwartet, nicht {list(x.shape)}")
            return self._rechnen(x[0])[None]
        return self._rechnen(x)

    def _rechnen(self, x: np.ndarray) -> np.ndarray:
        if x.ndim > 4 or x.ndim < 1:
            raise ValueError(f"Eingabe: {x.ndim} Achsen (1 bis 4)")
        ne = (c.c_int64 * 4)(*([int(v) for v in reversed(x.shape)] + [1] * (4 - x.ndim)))
        aus_ne = (c.c_int64 * 4)()
        was = AUFGABE[self.familie].encode()
        self._fehler(self.lib.u7g_medien_rechnen(self.h, was, x.ctypes.data, ne, None, 0, aus_ne))
        form = list(aus_ne)
        while len(form) > 1 and form[-1] == 1:
            form.pop()
        aus = np.empty(tuple(reversed(form)), dtype=np.float32)
        self._fehler(self.lib.u7g_medien_rechnen(self.h, was, x.ctypes.data, ne, aus.ctypes.data, aus.size, aus_ne))
        if self.familie in ("clip_text", "vae_wan", "clip_vision"):
            return aus                                   # [n, d], [C, T, H, W] bzw. [n / 4, aus]
        return aus.reshape((1, *aus.shape)) if aus.ndim < x.ndim else aus

    def zahlen(self) -> dict[str, Any]:
        z = (c.c_double * 10)()
        self.lib.u7g_medien_zahlen(self.h, z, 10)
        return {"laden_s": round(self.laden_s, 3), "lade_s_host": round(z[0], 3), "lese_s": round(z[1], 3), "bytes_gelesen": int(z[2]),
                "gewichte_bytes": int(z[3]), "faeden": int(z[4]), "gewichte": self.gewichte, "vorbereiten_s": round(z[6], 3),
                "rechnen_s": round(z[7], 3), "rechenpuffer_bytes": int(z[8]), "geraet": int(z[9])}

    def close(self) -> None:
        if getattr(self, "h", 0):
            self.lib.u7g_medien_freigeben(self.h)
            self.h = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# --- Gegenprobe ----------------------------------------------------------------------------------------------------------------


def _abstand(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"form_ggml": list(a.shape), "form_referenz": list(b.shape), "rel": float("inf")}
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "mittel_abs": float(d.mean()), "max_ref": float(np.abs(b).max()),
            "rel": float(d.max() / max(np.abs(b).max(), 1e-30))}


def _arbeitssatz() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except ImportError:                       # psutil ist keine Abhängigkeit des Moduls
        return -1


def eingabe(familie: str, ordner: Path | str, *, seed: int = 0, groesse: int | None = None, bilder: int = 1) -> np.ndarray:
    """Prüfeingabe aus `seed` wie `medien.gegenprobe` (torch.Generator): Latente randn [1, C, g, g] bzw. [1, C, g], Token randint [g],
    Wan-Latente [1, C, bilder, g, g]."""
    import torch

    g = int(groesse or GROESSE[familie])
    gen = torch.Generator().manual_seed(seed)
    with A.Uds7Modell(ordner) as m:
        formen = {e["name"].removeprefix("text_model."): e["form"] for e in m.manifest["tensoren"]}
    if familie == "vae_kl":
        k = formen.get("post_quant_conv.weight") or formen["decoder.conv_in.weight"]
        return torch.randn(1, int(k[1]), g, g, generator=gen).numpy()
    if familie == "clip_text":
        n_vocab, n_pos = int(formen["embeddings.token_embedding.weight"][0]), int(formen["embeddings.position_embedding.weight"][0])
        return torch.randint(0, n_vocab, (1, min(g, n_pos)), generator=gen)[0].numpy().astype(np.int32)
    if familie == "oobleck_vae":
        return torch.randn(1, int(formen["decoder.conv1.weight_v"][1]), g, generator=gen).numpy()
    if familie == "vae_wan":
        return torch.randn(1, int(formen["decoder.conv1.weight"][1]), int(bilder), g, g, generator=gen).numpy()
    if familie == "clip_vision":                         # Bildfelder [gh, gw, 3 * 2 * p * p] in der Folge des Prozessors
        w = formen["v.patch_embd.weight"]
        return torch.randn(g, g, int(w[1]) * 2 * int(w[2]) * int(w[3]), generator=gen).numpy()
    raise BauartFehler(f"Prüfeingabe für {familie!r} nicht gebaut")


_WAN_RES = {"residual.0.gamma": "norm1.gamma", "residual.2.weight": "conv1.weight", "residual.2.bias": "conv1.bias",
            "residual.3.gamma": "norm2.gamma", "residual.6.weight": "conv2.weight", "residual.6.bias": "conv2.bias",
            "shortcut.weight": "conv_shortcut.weight", "shortcut.bias": "conv_shortcut.bias"}


def wan_diffusers_namen(namen: Sequence[str]) -> dict[str, str]:
    """Originalnamen des Wan-Dekodierers (`decoder.*`, `conv2.*`) -> Namen in diffusers (`AutoencoderKLWan`,
    `AutoencoderKLQwenImage21`): wie `convert_wan_vae_to_diffusers`, aber für jede Blockzahl und auch die Residualfassung
    (`decoder.upsamples.i.upsamples.j` -> `up_blocks.i.resnets.j` bzw. `.upsampler`)."""
    import re

    aus: dict[str, str] = {}
    flach = sorted({int(t.group(1)) for n in namen if (t := re.match(r"decoder\.upsamples\.(\d+)\.(residual|shortcut|resample|time_conv)", n))})
    block, j, lage = 0, 0, {}
    for k in flach:                                      # Wan 2.1: Residualblöcke, nach jedem Hochstufen der nächste Block
        if any(n.startswith(f"decoder.upsamples.{k}.resample.") for n in namen):
            lage[k] = f"decoder.up_blocks.{block}.upsamplers.0"
            block, j = block + 1, 0
        else:
            lage[k] = f"decoder.up_blocks.{block}.resnets.{j}"
            j += 1
    for n in namen:
        if n.startswith("conv2."):
            aus[n] = "post_quant_conv." + n[6:]
        elif n.startswith("decoder.conv1."):
            aus[n] = "decoder.conv_in." + n[14:]
        elif n == "decoder.head.0.gamma":
            aus[n] = "decoder.norm_out.gamma"
        elif n.startswith("decoder.head.2."):
            aus[n] = "decoder.conv_out." + n[15:]
        elif t := re.fullmatch(r"decoder\.middle\.([02])\.(.+)", n):
            aus[n] = f"decoder.mid_block.resnets.{int(t.group(1)) // 2}." + _WAN_RES[t.group(2)]
        elif t := re.fullmatch(r"decoder\.middle\.1\.(.+)", n):
            aus[n] = "decoder.mid_block.attentions.0." + t.group(1)
        elif t := re.fullmatch(r"decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.(.+)", n):
            i, jj, rest = t.groups()
            aus[n] = (f"decoder.up_blocks.{i}.upsampler.{rest}" if rest.startswith(("resample.", "time_conv."))
                      else f"decoder.up_blocks.{i}.resnets.{jj}." + _WAN_RES[rest])
        elif t := re.fullmatch(r"decoder\.upsamples\.(\d+)\.(.+)", n):
            k, rest = int(t.group(1)), t.group(2)
            aus[n] = f"{lage[k]}.{rest}" if rest.startswith(("resample.", "time_conv.")) else f"{lage[k]}." + _WAN_RES[rest]
        else:
            raise BauartFehler(f"Wan-Dekodierer: Name {n} unbekannt")
    return aus


def _wan_referenz_modell(z: dict[str, Any]) -> Any:
    """diffusers-Modell (meta, nur Dekodierer belegt) aus den Formen: Residualfassung mit Zeitkern 1 ->
    `AutoencoderKLQwenImage21` (nur ein Bild), sonst `AutoencoderKLWan`."""
    import torch
    from diffusers import AutoencoderKLWan
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

    dec = {k: v for k, v in z.items() if k.startswith(("decoder.", "conv2."))}
    namen = wan_diffusers_namen(list(dec))
    residual = any(".upsamples.0.upsamples." in n for n in dec)
    basis = int(dec["decoder.head.0.gamma"].shape[0])
    if residual:
        bloecke = sorted({int(n.split(".")[2]) for n in dec if n.startswith("decoder.upsamples.")})
        aus_k = [int(dec[f"decoder.upsamples.{i}.upsamples.0.residual.6.bias"].shape[0]) for i in bloecke]
        n_res = sum(1 for n in dec if n.startswith("decoder.upsamples.0.upsamples.") and n.endswith("residual.0.gamma")) - 1
        zeit = [any(n.startswith(f"decoder.upsamples.{i}.upsamples.") and ".time_conv." in n for n in dec) for i in bloecke[:-1]]
    else:
        ziel = sorted({v.split(".")[2] for v in namen.values() if v.startswith("decoder.up_blocks.")}, key=int)
        bloecke = [int(i) for i in ziel]
        aus_k = [int(z[next(k for k, v in namen.items() if v == f"decoder.up_blocks.{i}.resnets.0.conv2.bias")].shape[0]) for i in bloecke]
        n_res = sum(1 for v in namen.values() if v.startswith("decoder.up_blocks.0.resnets.") and v.endswith("norm1.gamma")) - 1
        zeit = [any(v.startswith(f"decoder.up_blocks.{i}.upsamplers.0.time_conv.") for v in namen.values()) for i in bloecke[:-1]]
    kw = {"base_dim": basis, "decoder_base_dim": basis, "z_dim": int(dec["decoder.conv1.weight"].shape[1]),
          "dim_mult": [k // basis for k in aus_k][::-1], "num_res_blocks": n_res, "temperal_downsample": zeit[::-1],
          "is_residual": residual, "in_channels": int(dec["decoder.head.2.weight"].shape[0]),
          "out_channels": int(dec["decoder.head.2.weight"].shape[0])}
    zeitkern = max(int(v.shape[2]) for v in dec.values() if v.ndim == 5)
    with torch.device("meta"):
        modell = AutoencoderKLQwenImage21(**kw) if (residual and zeitkern == 1) else AutoencoderKLWan(**kw)
    soll = modell.state_dict()
    sd = {namen[k]: v.float().reshape(soll[namen[k]].shape) for k, v in dec.items()}
    fehlt = [k for k in soll if k.startswith(("decoder.", "post_quant_conv.")) and k not in sd]
    if fehlt:
        raise BauartFehler(f"Wan-Dekodierer: {len(fehlt)} Tensoren fehlen für diffusers ({', '.join(fehlt[:4])})")
    modell.load_state_dict(sd, strict=False, assign=True)
    modell.einbilder = isinstance(modell, AutoencoderKLQwenImage21)
    return modell


_CV_NAMEN = {"ln1": "norm1", "ln2": "norm2", "attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1",
             "ffn_down": "mlp.linear_fc2"}


def _cv_referenz_modell(ordner: Path | str, z: dict[str, Any]) -> Any:
    """transformers `Qwen3_5VisionModel` (meta, mit den Gewichten belegt) aus der mmproj-GGUF (Namen von llama.cpp)."""
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel, Qwen3_5VisionRotaryEmbedding

    with A.Uds7Modell(ordner) as m:
        g = (m.manifest.get("bauart") or {}).get("konfiguration") or {}
    w0 = z["v.patch_embd.weight"]
    cfg = Qwen3_5VisionConfig(depth=int(g["clip.vision.block_count"]), hidden_size=int(g["clip.vision.embedding_length"]),
                              intermediate_size=int(g["clip.vision.feed_forward_length"]),
                              num_heads=int(g["clip.vision.attention.head_count"]), in_channels=int(w0.shape[1]),
                              patch_size=int(w0.shape[2]), spatial_merge_size=int(g.get("clip.vision.spatial_merge_size", 2)),
                              temporal_patch_size=2, out_hidden_size=int(z["mm.2.weight"].shape[0]),
                              num_position_embeddings=int(z["v.position_embd.weight"].shape[0]))
    cfg._attn_implementation = "sdpa"
    sd = {"patch_embed.proj.weight": torch.stack([w0, z["v.patch_embd.weight.1"]], dim=2), "patch_embed.proj.bias": z["v.patch_embd.bias"],
          "pos_embed.weight": z["v.position_embd.weight"], "merger.norm.weight": z["v.post_ln.weight"],
          "merger.norm.bias": z["v.post_ln.bias"], "merger.linear_fc1.weight": z["mm.0.weight"], "merger.linear_fc1.bias": z["mm.0.bias"],
          "merger.linear_fc2.weight": z["mm.2.weight"], "merger.linear_fc2.bias": z["mm.2.bias"]}
    for n, v in z.items():
        if n.startswith("v.blk."):
            _, _, i, teil, art = n.split(".")
            sd[f"blocks.{i}.{_CV_NAMEN[teil]}.{art}"] = v
    with torch.device("meta"):
        modell = Qwen3_5VisionModel(cfg)
    soll = set(modell.state_dict())
    if set(sd) != soll:
        raise BauartFehler(f"clip_vision: Namen passen nicht zu transformers ({sorted(soll ^ set(sd))[:4]})")
    modell.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True, assign=True)
    inv, _ = Qwen3_5VisionRotaryEmbedding.compute_axial_rope_parameters(cfg, device="cpu")
    modell.rotary_pos_emb.inv_freq = inv
    modell.rotary_pos_emb.original_inv_freq = inv.clone()
    rest = [n for n, b in modell.named_buffers() if b.is_meta]
    if rest:
        raise BauartFehler(f"clip_vision: Puffer ohne Wert {rest}")
    return modell


def referenz(familie: str, ordner: Path | str, x: np.ndarray, *, faeden: int = 4) -> dict[str, Any]:
    """diffusers bzw. transformers (float32, CPU, `faeden` Fäden) aus dem UDS7-Zustand (`medien.zustand`; Bitgleichheit zur Quelle
    belegt `medien.gegenprobe`): VAE `decode(...).sample`, CLIP `last_hidden_state[0]`."""
    import torch

    from uds7modell import medien

    torch.set_num_threads(int(faeden))
    with A.Uds7Modell(ordner) as m:
        konfiguration = _konfiguration(m)
    a0 = _arbeitssatz()
    t0 = time.perf_counter()
    z = medien.zustand(ordner, faeden=faeden)
    tz = time.perf_counter()
    if familie == "clip_vision":
        modell = _cv_referenz_modell(ordner, z).eval()
    elif familie == "vae_wan":
        modell = _wan_referenz_modell(z).eval()
        if modell.einbilder and x.shape[2] != 1:
            raise BauartFehler("vae_wan mit Zeitkern 1 (Qwen-Image 2.1): diffusers AutoencoderKLQwenImage21 dekodiert nur ein Bild")
    else:
        modell = medien._modell_bauen(familie, z, konfiguration)
        modell.load_state_dict({k: v.float() for k, v in medien._anpassen(z, modell.state_dict()).items()}, strict=False)
        modell = modell.float().eval()
    del z
    t1 = time.perf_counter()
    a1 = _arbeitssatz()
    with torch.no_grad():
        if familie == "clip_text":
            y = modell(input_ids=torch.from_numpy(x.astype(np.int64))[None]).last_hidden_state[0]
        elif familie == "clip_vision":
            gh, gw = int(x.shape[0]), int(x.shape[1])
            y = modell(torch.from_numpy(x.reshape(gh * gw, -1)), grid_thw=torch.tensor([[1, gh, gw]])).pooler_output
        else:
            y = modell.decode(torch.from_numpy(x)).sample
    t2 = time.perf_counter()
    a2 = _arbeitssatz()
    gewichte = sum(p.numel() * p.element_size() for p in modell.parameters() if not p.is_meta)
    del modell
    return {"y": y.numpy(), "laden_s": round(t1 - t0, 3), "laden_zustand_s": round(tz - t0, 3), "rechnen_s": round(t2 - t1, 3), "gewichte_bytes": int(gewichte),
            "arbeitssatz_laden_bytes": a1 - a0 if a0 >= 0 else None, "arbeitssatz_rechnen_bytes": a2 - a1 if a0 >= 0 else None,
            "faeden": faeden}


def _ggml_lauf(ordner: Path | str, x: np.ndarray, *, gewichte: str, faeden: int, geraet: int, stoerung: bool, host: str | None,
               llama: str | None) -> dict[str, Any]:
    a0 = _arbeitssatz()
    with MedienGraph(ordner, gewichte=gewichte, faeden=faeden, geraet=geraet, stoerung=stoerung, host=host, llama=llama) as g:
        a1 = _arbeitssatz()
        t0 = time.perf_counter()
        y = g.rechnen(x)
        t1 = time.perf_counter()
        a2 = _arbeitssatz()
        z = g.zahlen()
    return {"y": y, "rechnen_s": round(t1 - t0, 3), "zahlen": z, "arbeitssatz_laden_bytes": a1 - a0 if a0 >= 0 else None,
            "arbeitssatz_rechnen_bytes": a2 - a1 if a0 >= 0 else None}


def gegenprobe(ordner: Path | str, *, gewichte: Sequence[str] = GEWICHTE, seed: int = 0, groesse: int | None = None, faeden: int = 4,
               geraet: int = -1, host: str | None = None, llama: str | None = None, bilder: int = 1) -> dict[str, Any]:
    """Eigener Graph gegen diffusers/transformers aus demselben UDS7-Zustand, je Gewichtsart, dazu der gestörte Graph (Negativfall).
    Urteil je Art PASS, wenn die Ausgabeform gleich ist und `rel` <= `TOLERANZ[familie]`; Gesamturteil PASS nur, wenn alle Arten
    PASS sind und der gestörte Graph außerhalb der Toleranz liegt (erkannt)."""
    with A.Uds7Modell(ordner) as m:
        fam = _familie(m)
    tol = TOLERANZ[fam]
    x = eingabe(fam, ordner, seed=seed, groesse=groesse, bilder=bilder)
    ref = referenz(fam, ordner, x, faeden=faeden)
    aus: dict[str, Any] = {"familie": fam, "seed": seed, "eingabe_form": list(x.shape), "ausgabe_form": list(ref["y"].shape),
                           "faeden": faeden, "geraet": geraet, "toleranz_rel": tol,
                           "referenz": {k: v for k, v in ref.items() if k != "y"}, "je_gewichte": {}}
    for art in gewichte:
        lauf = _ggml_lauf(ordner, x, gewichte=art, faeden=faeden, geraet=geraet, stoerung=False, host=host, llama=llama)
        v = {"abstand": _abstand(lauf["y"], ref["y"]), **{k: w for k, w in lauf.items() if k != "y"}}
        v["urteil"] = "PASS" if v["abstand"]["rel"] <= tol else "FAIL"
        aus["je_gewichte"][art] = v
    st = _ggml_lauf(ordner, x, gewichte=gewichte[0], faeden=faeden, geraet=geraet, stoerung=True, host=host, llama=llama)
    aus["stoerung"] = {"abstand": _abstand(st["y"], ref["y"]), "gewichte": gewichte[0]}
    aus["stoerung"]["erkannt"] = aus["stoerung"]["abstand"]["rel"] > tol
    aus["urteil"] = "PASS" if (all(v["urteil"] == "PASS" for v in aus["je_gewichte"].values()) and aus["stoerung"]["erkannt"]) else "FAIL"
    return aus


__all__ = ["AUFGABE", "GEWICHTE", "GRAPHEN", "GROESSE", "TOLERANZ", "MedienGraph", "eingabe", "gegenprobe", "plan", "referenz",
           "wan_diffusers_namen"]
