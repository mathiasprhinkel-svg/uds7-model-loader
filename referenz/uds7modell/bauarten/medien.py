"""Bauarten für Bild- und Audiomodelle.

Ein Bild- oder Audiomodell hat keine Sprachbauart (`model_type` in config.json bzw. GGUF `general.architecture` mit Tokenizer); oft ist
es eine einzelne safetensors-Datei ohne config.json und Tokenizer (ComfyUI-Ablage) oder eine GGUF ohne `tokenizer.ggml.tokens`
(mmproj, Diffusions-GGUF). Erkannt wird die Familie an den Tensornamen (Präfixe, die alle vorkommen müssen) und, wo vorhanden, an
`general.architecture`. Gemessen wurde die Erkennung am 13.12.2026 an den Köpfen der lokal vorhandenen Dateien (nur Köpfe gelesen):
VAE (diffusers AutoencoderKL, Wan-artige 3D-VAE), Stable-Diffusion-1.x-Gesamtdatei (LDM), CLIP-Textkodierer, CLIP-Bildkodierer
(mmproj, GGUF `clip`), Qwen-Image-DiT (GGUF `qwen_image21`), BiRefNet, Phonon-TTS (flow_lm + mimi), Oobleck-Audio-VAE (ACE-Step);
Whisper ist mit Hugging-Face-Namen am echten Modell geprüft (whisper-large-v3-turbo, 13.12.2026), whisper.cpp-Namen nur an Probemodellen.

Was eine Medienbauart dem Konverter liefert: Prüfung der Tensornamen (`pruefen`), keine Expertenablage (`experten_regel` leer, alle
Tensoren in den Tensorarchiven) und die Zählung je Komponente aus den Tensorformen (`zaehlung`, nie geschätzt). Einen Antwort-
Rechenweg des Laders hat keine Medienbauart (`RECHENWEGE` leer): der Lader liefert die Tensoren bitgleich als Zustand
(`uds7modell.medien`), das Rechnen macht das Programm des Modells. Einen eigenen Rechengraphen auf ggml direkt aus UDS7 hat bisher
`whisper` (`eigener_weg`, `uds7modell.medien_ggml`, Host ab Fassung 19); was je Familie offen ist, steht in `rechenweg_offen`."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from uds7modell.fehler import BauartFehler

#: Komponente, deren Tensoren nur abgelegt und nicht gerechnet werden (EMA-Kopie, Rauschplan als Puffer)
NUR_ABGELEGT = "nur_abgelegt"


@dataclass(frozen=True)
class MedienBauart:
    """Eine Bild- oder Audiobauart. `merkmale`: Varianten von Präfixlisten; eine Variante trifft, wenn zu jedem ihrer Präfixe ein
    Tensorname damit beginnt. `komponenten`: (Präfix, Komponente) in Prüfreihenfolge, der erste passende Präfix zählt; ohne Treffer
    zählt ein Tensor zur Komponente `rest`."""

    FAMILIE: str
    ART: str                                         # bild | audio
    TITEL: str
    merkmale: tuple[tuple[str, ...], ...]
    GGUF_FAMILIE: str | None = None
    komponenten: tuple[tuple[str, str], ...] = ()
    rechenweg_offen: str = ""
    eigener_weg: str = ""                             # eigener ggml-Rechengraph direkt aus UDS7 (leer: keiner)
    RECHENWEGE: tuple[str, ...] = ()
    MEDIEN: bool = True
    weitere_gguf: tuple[str, ...] = field(default=())

    def trifft(self, namen: Sequence[str] | set[str]) -> bool:
        return any(all(any(str(n).startswith(p) for n in namen) for p in variante) for variante in self.merkmale)

    def experten_regel(self, konfiguration: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
        """Keine Expertenablage: alle Tensoren liegen in den Tensorarchiven; die Namen werden gegen die Merkmale geprüft."""
        self.pruefen(list(tensoren))
        return {}

    def pruefen(self, namen: Sequence[str] | set[str]) -> None:
        if not self.trifft(namen):
            erwartet = " oder ".join("+".join(v) for v in self.merkmale)
            raise BauartFehler(f"Bauart {self.FAMILIE} ({self.TITEL}): Tensornamen passen nicht (erwartet Präfixe {erwartet})")

    def komponente(self, name: str) -> str:
        for praefix, k in self.komponenten:
            if str(name).startswith(praefix):
                return k
        return "rest"

    def zaehlung(self, konfiguration: dict[str, Any], formen: dict[str, Sequence[int]]) -> dict[str, Any]:
        """Parameter je Komponente aus den Tensorformen; gerechnet = alles außer `nur_abgelegt`; dicht, also aktiv = gerechnet."""
        self.pruefen(list(formen))
        je: dict[str, int] = {}
        for n, f in formen.items():
            k = self.komponente(n)
            je[k] = je.get(k, 0) + int(math.prod(int(x) for x in f))
        gesamt = sum(je.values())
        nur = je.get(NUR_ABGELEGT, 0)
        return {"parameter": gesamt, "parameter_experten": 0, "parameter_gerechnet": gesamt - nur, "parameter_nur_abgelegt": nur,
                "parameter_aktiv": gesamt - nur, "komponenten": dict(sorted(je.items())),
                "aktiv_regel": f"dicht ({self.ART}): alle Tensoren außer {NUR_ABGELEGT}", "quelle": "Tensorformen der Quelle"}

    def beschreibung(self) -> dict[str, Any]:
        return {"art": self.ART, "titel": self.TITEL, "merkmale": [list(v) for v in self.merkmale],
                "komponenten": sorted({k for _, k in self.komponenten} | {"rest"}), "rechenweg_ggml": self.rechenweg_text()}

    def rechenweg_text(self) -> str:
        return f"eigener Weg: {self.eigener_weg}; offen: {self.rechenweg_offen}" if self.eigener_weg else f"offen: {self.rechenweg_offen}"


_GGML_FEHLT = "kein Host für diese Familie in nativ_ggml (uds7_ggml lädt nur llama.cpp-Sprachmodelle über llama_model_init_from_user)"

#: Reihenfolge = Erkennungsreihenfolge (spezifischere zuerst)
FAMILIEN: tuple[MedienBauart, ...] = (
    MedienBauart("sd1_ldm", "bild", "Stable Diffusion 1.x Gesamtdatei (LDM: UNet, VAE, CLIP-Text)",
                 (("model.diffusion_model.", "first_stage_model.", "cond_stage_model."),),
                 komponenten=(("model.diffusion_model.", "unet"), ("first_stage_model.", "vae"), ("cond_stage_model.", "text_kodierer"),
                              ("model_ema.", NUR_ABGELEGT), ("alphas_cumprod", NUR_ABGELEGT), ("betas", NUR_ABGELEGT),
                              ("log_one_minus_alphas_cumprod", NUR_ABGELEGT), ("posterior_", NUR_ABGELEGT),
                              ("sqrt_", NUR_ABGELEGT)),
                 rechenweg_offen="stable-diffusion.cpp (ggml) liegt nicht lokal; " + _GGML_FEHLT),
    MedienBauart("vae_kl", "bild", "Bild-VAE (diffusers AutoencoderKL: encoder.down_blocks/decoder.up_blocks)",
                 (("encoder.down_blocks.", "decoder.up_blocks."),),
                 komponenten=(("encoder.", "kodierer"), ("quant_conv.", "kodierer"), ("decoder.", "dekodierer"),
                              ("post_quant_conv.", "dekodierer"), ("bn.", "latent_norm")),
                 rechenweg_offen=_GGML_FEHLT),
    MedienBauart("vae_wan", "bild", "Bild-/Video-VAE mit 3D-Faltungen (Wan-artig: encoder.downsamples/decoder.upsamples)",
                 (("encoder.downsamples.", "decoder.upsamples."),),
                 komponenten=(("encoder.", "kodierer"), ("conv1.", "kodierer"), ("decoder.", "dekodierer"), ("conv2.", "dekodierer")),
                 rechenweg_offen=_GGML_FEHLT),
    MedienBauart("clip_text", "bild", "CLIP-Textkodierer (text_model.*), Bedingung der Bildmodelle",
                 (("text_model.encoder.layers.", "text_model.embeddings."),
                  ("encoder.layers.", "embeddings.token_embedding.", "final_layer_norm.")),
                 komponenten=(("text_model.embeddings.", "einbettung"), ("text_model.encoder.", "schichten"),
                              ("text_model.final_layer_norm.", "schichten"), ("text_projection.", "projektion"),
                              ("embeddings.", "einbettung"), ("encoder.", "schichten"), ("final_layer_norm.", "schichten")),
                 rechenweg_offen=_GGML_FEHLT),
    MedienBauart("clip_vision", "bild", "CLIP/ViT-Bildkodierer mit Projektor (GGUF mmproj, llama.cpp mtmd)",
                 (("v.blk.", "v.patch_embd."),), GGUF_FAMILIE="clip",
                 komponenten=(("v.", "bildkodierer"), ("mm.", "projektor")),
                 rechenweg_offen="llama.cpp mtmd (mtmd.dll b13146 lokal) liest den Projektor nur aus einem Dateipfad "
                                 "(clip_model_loader); direkt aus UDS7 braucht einen Patch wie llama_model_init_from_user"),
    MedienBauart("qwen_image", "bild", "Qwen-Image-DiT (GGUF aus ComfyUI-GGUF, transformer_blocks/img_in)",
                 (("transformer_blocks.", "img_in.", "time_text_embed."),), GGUF_FAMILIE="qwen_image21", weitere_gguf=("qwen_image",),
                 komponenten=(("transformer_blocks.", "bloecke"), ("img_in.", "ein_aus"), ("txt_in.", "ein_aus"),
                              ("txt_norm.", "ein_aus"), ("proj_out.", "ein_aus"), ("norm_out.", "ein_aus"),
                              ("time_text_embed.", "zeit"), ("modulation.", "zeit")),
                 rechenweg_offen="stable-diffusion.cpp/ComfyUI-GGUF liegen nicht als ggml-Host vor; " + _GGML_FEHLT),
    MedienBauart("birefnet", "bild", "BiRefNet-Freisteller (Swin-Rückgrat bb.*, decoder.*)",
                 (("bb.layers.", "decoder.decoder_block1."),),
                 komponenten=(("bb.", "rueckgrat"), ("squeeze_module.", "dekodierer"), ("decoder.", "dekodierer")),
                 rechenweg_offen=_GGML_FEHLT),
    MedienBauart("phonon", "audio", "Phonon-TTS (flow_lm Transformer + mimi Audio-Dekodierer)",
                 (("flow_lm.", "mimi."),),
                 komponenten=(("flow_lm.", "flow_lm"), ("mimi.", "mimi")),
                 rechenweg_offen="ptts rechnet nur in Python/numpy; " + _GGML_FEHLT),
    MedienBauart("oobleck_vae", "audio", "Audio-VAE Oobleck (encoder.block/decoder.block, Snake, weight_g/weight_v)",
                 (("encoder.block.", "decoder.block.", "encoder.snake1."),),
                 komponenten=(("encoder.", "kodierer"), ("decoder.", "dekodierer")),
                 rechenweg_offen=_GGML_FEHLT),
    MedienBauart("whisper", "audio", "Whisper-Spracherkennung (Hugging Face model.encoder/model.decoder; whisper.cpp encoder/decoder)",
                 (("model.encoder.conv1.", "model.decoder.embed_tokens."), ("encoder.conv1.", "decoder.token_embedding.")),
                 GGUF_FAMILIE="whisper",
                 komponenten=(("model.encoder.", "kodierer"), ("encoder.", "kodierer"), ("model.decoder.", "dekodierer"),
                              ("decoder.", "dekodierer"), ("proj_out.", "dekodierer")),
                 eigener_weg="uds7modell.medien_ggml.WhisperGgml (Host uds7_ggml ab Fassung 19, CPU): Kodierer, Dekodierer, gierige "
                             "Folge, nur Hugging-Face-Namen, F16/F32",
                 rechenweg_offen="Zeitmarken, Spracherkennung, Strahlsuche, Karte, KV-Speicher des Dekodierers, Merkmale nativ, "
                                 "whisper.cpp-Namen"),
)

NACH_FAMILIE: dict[str, MedienBauart] = {}
for _b in FAMILIEN:
    for _k in (_b.FAMILIE, _b.GGUF_FAMILIE, *_b.weitere_gguf):
        if _k:
            NACH_FAMILIE[_k] = _b


def erkennen(namen: Sequence[str] | set[str], metadaten: dict[str, Any] | None = None) -> MedienBauart | None:
    """Medienbauart aus GGUF `general.architecture` (wenn eine Familie sie nennt und die Namen passen) oder aus den Tensornamen; die
    erste passende Familie in `FAMILIEN` gewinnt. Ohne Treffer None."""
    arch = (metadaten or {}).get("general.architecture")
    if isinstance(arch, str) and arch in NACH_FAMILIE and NACH_FAMILIE[arch].trifft(namen):
        return NACH_FAMILIE[arch]
    for b in FAMILIEN:
        if b.trifft(namen):
            return b
    return None


__all__ = ["FAMILIEN", "NACH_FAMILIE", "NUR_ABGELEGT", "MedienBauart", "erkennen"]
