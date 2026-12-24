"""Eigene ggml-Graphen der Bild-, Audio- und Videomodelle direkt aus UDS7: Plan (Familie, Kennzahlen, nur die gebrauchten Tensoren), Ablehnungen; mit `UDS7_GGML_HOST`
(Medienfassung 2) und `UDS7_GGML_LLAMA` im Kindprozess ohne Karte kleine Modelle je Familie aus UDS7 über ggml gegen diffusers bzw.
transformers float32 aus demselben Zustand (innerhalb `TOLERANZ`, f32 und f16), der absichtlich falsche Graph muss außerhalb liegen
(Negativfall), und die Fehlerwege des Hosts (fehlender Tensor, falsche Eingabe, Token außerhalb, unbekannte Familie, fehlende Karte,
beschädigtes Archiv)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import konverter, medien_graphen, nativ
from uds7modell.bauarten import medien as MB
from uds7modell.fehler import BauartFehler, Uds7ModellFehler

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")
HOST_DA = bool(os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA"))
mit_host = pytest.mark.skipif(not HOST_DA, reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")

torch.set_num_threads(1)


def _rauschen(modell: torch.nn.Module, seed: int) -> dict[str, torch.Tensor]:
    """Zustand mit Rauschen auf jedem Parameter (Normen nicht 1/0, Biases nicht 0: jeder Tensor wirkt auf die Ausgabe)."""
    g = torch.Generator().manual_seed(seed)
    return {k: (v + 0.05 * torch.randn(v.shape, generator=g)) if v.is_floating_point() else v for k, v in modell.state_dict().items()}


def _vae_kl(ordner: Path) -> Path:
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKL(block_out_channels=(32, 64), down_block_types=("DownEncoderBlock2D",) * 2,
                                  up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, latent_channels=4)
    ordner.mkdir(parents=True)
    K.safetensors_schreiben(ordner / "vae.safetensors", {k: v.to(torch.bfloat16) for k, v in _rauschen(vae, 1).items()})
    return ordner / "vae.safetensors"


def _clip(ordner: Path) -> Path:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.CLIPTextConfig(vocab_size=100, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2,
                                      max_position_embeddings=16)
    m = transformers.CLIPTextModel(cfg)
    ordner.mkdir(parents=True)
    K.safetensors_schreiben(ordner / "clip.safetensors", {k: v.to(torch.float16) for k, v in _rauschen(m, 2).items()
                                                          if not k.endswith("position_ids")})
    return ordner / "clip.safetensors"


def _oobleck(ordner: Path) -> Path:
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    m = diffusers.AutoencoderOobleck(encoder_hidden_size=8, downsampling_ratios=[2, 3], channel_multiples=[1, 2], decoder_channels=8,
                                     decoder_input_channels=4, audio_channels=2)
    ordner.mkdir(parents=True)
    K.safetensors_schreiben(ordner / "model.safetensors", {k: v.to(torch.bfloat16) for k, v in _rauschen(m, 3).items()})
    (ordner / "config.json").write_text(json.dumps(dict(m.config)), encoding="utf-8")
    return ordner


_RES_ZURUECK = {"norm1.gamma": "residual.0.gamma", "conv1.weight": "residual.2.weight", "conv1.bias": "residual.2.bias",
                "norm2.gamma": "residual.3.gamma", "conv2.weight": "residual.6.weight", "conv2.bias": "residual.6.bias",
                "conv_shortcut.weight": "shortcut.weight", "conv_shortcut.bias": "shortcut.bias"}


def _wan_original(sd: dict[str, torch.Tensor], residual: bool) -> dict[str, torch.Tensor]:
    """diffusers-Namen des Wan-VAE -> Originalnamen (wie Wan2.1_VAE.pth bzw. ComfyUI); der Kodierer nur grob (encoder.downsamples.),
    er wird nicht gerechnet, nur die Familie daran erkannt."""
    import re

    aus: dict[str, torch.Tensor] = {}
    bloecke = sorted({int(k.split(".")[2]) for k in sd if k.startswith("decoder.up_blocks.")})
    n_res = {i: len({k.split(".")[4] for k in sd if k.startswith(f"decoder.up_blocks.{i}.resnets.")}) for i in bloecke}
    start, k0 = {}, 0
    for i in bloecke:
        start[i] = k0
        k0 += n_res[i] + (1 if any(k.startswith(f"decoder.up_blocks.{i}.upsampler") for k in sd) else 0)
    for k, v in sd.items():
        n = k
        if k.startswith("post_quant_conv."):
            n = "conv2." + k[16:]
        elif k.startswith("quant_conv."):
            n = "conv1." + k[11:]
        elif k.startswith("encoder."):
            n = k.replace("encoder.down_blocks.", "encoder.downsamples.")
        elif k.startswith("decoder.conv_in."):
            n = "decoder.conv1." + k[16:]
        elif k == "decoder.norm_out.gamma":
            n = "decoder.head.0.gamma"
        elif k.startswith("decoder.conv_out."):
            n = "decoder.head.2." + k[17:]
        elif t := re.fullmatch(r"decoder\.mid_block\.resnets\.(\d)\.(.+)", k):
            n = f"decoder.middle.{2 * int(t.group(1))}." + _RES_ZURUECK[t.group(2)]
        elif t := re.fullmatch(r"decoder\.mid_block\.attentions\.0\.(.+)", k):
            n = "decoder.middle.1." + t.group(1)
        elif t := re.fullmatch(r"decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)", k):
            i, j, r = int(t.group(1)), int(t.group(2)), t.group(3)
            n = (f"decoder.upsamples.{i}.upsamples.{j}." if residual else f"decoder.upsamples.{start[i] + j}.") + _RES_ZURUECK[r]
        elif t := re.fullmatch(r"decoder\.up_blocks\.(\d+)\.upsamplers?(?:\.0)?\.(.+)", k):
            i, r = int(t.group(1)), t.group(2)
            n = (f"decoder.upsamples.{i}.upsamples.{n_res[i]}." if residual else f"decoder.upsamples.{start[i] + n_res[i]}.") + r
        else:
            raise AssertionError(k)
        aus[n] = v
    return aus


def _wan(ordner: Path, art: str = "wan21") -> Path:
    """Kleines Wan-VAE: `wan21` (flach, Zeitkern 3), `wan22` (Residualfassung, Zeitkern 3), `qwen21` (Residualfassung, Zeitkern 1, nur
    ein Bild), Gewichte mit Rauschen, als Originalnamen in eine safetensors-Datei."""
    diffusers = pytest.importorskip("diffusers")
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

    torch.manual_seed(0)
    if art == "wan21":
        m = diffusers.AutoencoderKLWan(base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1, temperal_downsample=[False, True, True])
    elif art == "wan22":
        m = diffusers.AutoencoderKLWan(base_dim=8, decoder_base_dim=8, z_dim=4, dim_mult=[1, 2, 2], num_res_blocks=1,
                                       temperal_downsample=[False, True], is_residual=True)
    else:
        m = AutoencoderKLQwenImage21(base_dim=8, decoder_base_dim=8, z_dim=4, dim_mult=[1, 2, 2], num_res_blocks=1,
                                     temperal_downsample=[False, True], is_residual=True)
    ordner.mkdir(parents=True)
    sd = _wan_original(_rauschen(m, 4), art != "wan21")
    if art == "qwen21":                                  # Originalablage: Faltungen 5D mit Zeitkern 1 (wie die echte Datei)
        sd = {k: (v[:, :, None] if v.ndim == 4 and not k.endswith(("to_qkv.weight", "proj.weight", "resample.1.weight")) else v)
              for k, v in sd.items()}
    K.safetensors_schreiben(ordner / f"{art}_vae.safetensors", {k: v.to(torch.bfloat16) for k, v in sd.items()})
    return ordner / f"{art}_vae.safetensors"


_CV_GGUF = {"patch_embed.proj.bias": "v.patch_embd.bias", "pos_embed.weight": "v.position_embd.weight",
            "merger.norm.weight": "v.post_ln.weight", "merger.norm.bias": "v.post_ln.bias", "merger.linear_fc1.weight": "mm.0.weight",
            "merger.linear_fc1.bias": "mm.0.bias", "merger.linear_fc2.weight": "mm.2.weight", "merger.linear_fc2.bias": "mm.2.bias"}


def _clip_vision(ordner: Path) -> Path:
    """Kleiner Qwen3.5-Bildkodierer als mmproj-GGUF mit den Namen von llama.cpp (Conv3d-Kern in weight und weight.1 geteilt)."""
    pytest.importorskip("transformers")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    torch.manual_seed(0)
    cfg = Qwen3_5VisionConfig(depth=2, hidden_size=32, intermediate_size=48, num_heads=2, in_channels=3, patch_size=2, spatial_merge_size=2,
                              temporal_patch_size=2, out_hidden_size=24, num_position_embeddings=16)
    rueck = {v: k for k, v in medien_graphen._CV_NAMEN.items()}
    ten: dict[str, torch.Tensor] = {}
    for k, v in _rauschen(Qwen3_5VisionModel(cfg), 6).items():
        if k.startswith("blocks."):
            _, i, *teil = k.split(".")
            ten[f"v.blk.{i}.{rueck['.'.join(teil[:-1])]}.{teil[-1]}"] = v
        elif k == "patch_embed.proj.weight":
            ten["v.patch_embd.weight"], ten["v.patch_embd.weight.1"] = v[:, :, 0], v[:, :, 1]
        else:
            ten[_CV_GGUF[k]] = v
    gg = {n: (v.numpy().astype(np.float16), 1) if v.ndim >= 2 and n != "v.position_embd.weight" else (v.numpy().astype(np.float32), 0)
          for n, v in ten.items()}
    meta = {"clip.projector_type": "qwen3vl_merger", "clip.vision.attention.head_count": 2, "clip.vision.attention.layer_norm_epsilon": 1e-6,
            "clip.vision.block_count": 2, "clip.vision.embedding_length": 32, "clip.vision.feed_forward_length": 48,
            "clip.vision.spatial_merge_size": 2, "clip.vision.patch_size": 2, "clip.has_vision_encoder": True}
    ordner.mkdir(parents=True)
    return K.gguf_schreiben(ordner / "mmproj-klein.gguf", gg, arch="clip", lizenz="apache-2.0", tokens=None, metadaten=meta)


QUELLEN = {"vae_kl": _vae_kl, "clip_text": _clip, "oobleck_vae": _oobleck, "vae_wan": _wan, "clip_vision": _clip_vision,
           "wan22": lambda o: _wan(o, "wan22"), "qwen21": lambda o: _wan(o, "qwen21")}


def _uds7(tmp_path: Path, familie: str) -> Path:
    q = QUELLEN[familie](tmp_path / f"quelle-{familie}")
    beleg = konverter.konvertieren(q, tmp_path / familie, lizenz="probe", faeden=2)
    assert beleg["familie"] == ("vae_wan" if familie in ("wan22", "qwen21") else familie) and beleg["urteil"] == "PASS"
    return tmp_path / familie


# --- ohne Host ------------------------------------------------------------------------------------------------------------------


def test_register_familien_mit_eigenem_weg() -> None:
    for fam in medien_graphen.GRAPHEN:
        b = MB.NACH_FAMILIE[fam]
        assert b.eigener_weg.startswith("uds7modell.medien_graphen") and fam in medien_graphen.TOLERANZ
        assert medien_graphen.AUFGABE[fam] in ("dekodieren", "kodieren") and medien_graphen.GROESSE[fam] > 0
        assert 0 < medien_graphen.TOLERANZ[fam] <= 1e-3


@mit_bibliothek
def test_plan_nur_gebrauchte_tensoren_und_kennzahlen(tmp_path: Path) -> None:
    vae = _uds7(tmp_path, "vae_kl")
    with A.Uds7Modell(vae) as m:
        p = medien_graphen.plan(m)
        alle = [e["name"] for e in m.manifest["tensoren"]]
    zeilen = [z.split("\t") for z in p.strip().split("\n")]
    assert zeilen[0] == ["F", "vae_kl"] and ["P", "gruppen", "32"] in zeilen
    w = {z[1]: z for z in zeilen if z[0] == "W"}
    assert set(w) == {n for n in alle if n.startswith(("decoder.", "post_quant_conv."))} and not any(n.startswith("encoder.") for n in w)
    conv = w["decoder.conv_in.weight"]
    assert conv[2] == "BF16" and conv[3] == "3,3,4,64" and Path(conv[6]).is_file()
    with A.Uds7Modell(vae) as m:
        assert medien_graphen.plan(m, stoerung=True).count("P\tstoerung\t1") == 1
    clip = _uds7(tmp_path, "clip_text")
    with A.Uds7Modell(clip) as m:
        zeilen = [z.split("\t") for z in medien_graphen.plan(m).strip().split("\n")]
    assert zeilen[0] == ["F", "clip_text"] and ["P", "n_kopf", "2"] in zeilen and ["P", "aktivierung", "0"] in zeilen
    namen = {z[1] for z in zeilen if z[0] == "W"}
    assert "embeddings.token_embedding.weight" in namen and not any(n.startswith("text_model.") for n in namen)


@mit_bibliothek
def test_plan_lehnt_andere_familie_und_dtype_ab(tmp_path: Path) -> None:
    datei = tmp_path / "Probe_VAE.safetensors"
    K.safetensors_schreiben(datei, {"encoder.down_blocks.0.resnets.0.conv1.weight": torch.zeros(4, 3, 3, 3),
                                    "decoder.up_blocks.0.resnets.0.conv1.weight": torch.zeros(4, 4, 3, 3, dtype=torch.int64)})
    konverter.konvertieren(datei, tmp_path / "i64", lizenz="probe", faeden=2)
    with A.Uds7Modell(tmp_path / "i64") as m, pytest.raises(BauartFehler, match="dtype I64"):
        medien_graphen.plan(m)
    with pytest.raises(BauartFehler, match="nur für"):
        medien_graphen._familie(type("M", (), {"name": "x", "manifest": {"bauart": {"familie": "whisper"}}})())


def test_host_medienfassung_zu_alt() -> None:
    class Alt:
        def u7g_fassung(self) -> int:
            return 19

    with pytest.raises(Uds7ModellFehler, match="erst ab Medienfassung 2"):
        medien_graphen._host_binden(Alt(), "vae_kl")
    with pytest.raises(ValueError, match="gewichte"):
        medien_graphen.MedienGraph("egal", gewichte="bf16")


def test_wan_namen_wie_diffusers_konverter() -> None:
    """Die eigene Namensabbildung Original -> diffusers ergibt für Wan 2.1 dasselbe wie `convert_wan_vae_to_diffusers` (dort fest für
    4 Blöcke mit 2+1 Residualblöcken) und kehrt die Testabbildung diffusers -> Original für alle drei Fassungen um."""
    diffusers = pytest.importorskip("diffusers")
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

    with torch.device("meta"):
        wan21 = diffusers.AutoencoderKLWan(base_dim=8, z_dim=4)
        wan22 = diffusers.AutoencoderKLWan(base_dim=8, decoder_base_dim=8, z_dim=4, dim_mult=[1, 2, 2], num_res_blocks=1,
                                           temperal_downsample=[False, True], is_residual=True)
        qwen21 = AutoencoderKLQwenImage21(base_dim=8, decoder_base_dim=8, z_dim=4, dim_mult=[1, 2, 2], num_res_blocks=1,
                                          temperal_downsample=[False, True], is_residual=True)
    for modell, residual in ((wan21, False), (wan22, True), (qwen21, True)):
        sd = {k: v for k, v in modell.state_dict().items() if k.startswith(("decoder.", "post_quant_conv."))}
        orig = _wan_original(sd, residual)
        abb = medien_graphen.wan_diffusers_namen(list(orig))
        assert sorted(abb.values()) == sorted(sd)
        if not residual:
            amtlich = convert_wan_vae_to_diffusers({k: torch.zeros(1) for k in orig})
            assert {k: abb[k] for k in orig} == {k: n for k, n in zip(orig, amtlich, strict=True)}
    with pytest.raises(BauartFehler, match="unbekannt"):
        medien_graphen.wan_diffusers_namen(["decoder.gibtsnicht.weight"])


# --- mit Host (Kindprozess, keine Karte) ---------------------------------------------------------------------------------------

_KIND = r"""
import json, sys, numpy as np
from uds7modell import medien_graphen as MG, ablage as A
from uds7modell.fehler import Uds7ModellFehler
ordner, fam = sys.argv[1], sys.argv[2]
erg = {'gegenprobe': MG.gegenprobe(ordner, faeden=2, groesse=int(sys.argv[3]))}
for a in erg['gegenprobe']['je_gewichte'].values():
    a.pop('arbeitssatz_laden_bytes'); a.pop('arbeitssatz_rechnen_bytes')
lib = MG._host_binden(MG.ggml.host(), fam)
with A.Uds7Modell(ordner) as m:
    plan = MG.plan(m)
def laden(p, geraet=-1):
    h = lib.u7g_medien_laden(p.encode(), 2, 1, geraet)
    if h <= 0:
        return [int(h), lib.u7g_fehler().decode('utf-8', 'replace')]
    return [int(h), None]
def fehler(f):
    try:
        f(); return None
    except Uds7ModellFehler as e:
        return str(e)
erg['familie_fremd'] = laden(plan.replace('F\t' + fam, 'F\tunet'))
erg['ohne_f'] = laden('\n'.join(z for z in plan.split('\n') if not z.startswith('F\t')))
erg['karte'] = laden(plan, 7)
weg = sys.argv[4]
ohne = laden('\n'.join(z for z in plan.split('\n') if not z.startswith('W\t' + weg + '\t')))
erg['ohne_tensor'] = [weg, ohne[1]]
x = MG.eingabe(fam, ordner, groesse=int(sys.argv[3]))
if ohne[0] > 0:
    g = MG.MedienGraph.__new__(MG.MedienGraph); g.lib, g.h, g.familie = lib, ohne[0], fam
    erg['ohne_tensor'].append(fehler(lambda: g.rechnen(x)))
    lib.u7g_medien_freigeben(ohne[0])
with MG.MedienGraph(ordner, faeden=2) as g:
    falsch = x[..., :3] if fam == 'clip_text' else x[..., :-1] if fam == 'clip_vision' else np.concatenate([x, x], axis=1)
    erg['eingabe_falsch'] = fehler(lambda: g.rechnen(falsch)) if fam != 'clip_text' else None
    if fam == 'clip_text':
        erg['token_aussen'] = fehler(lambda: g.rechnen(np.array([1, 100], dtype=np.int32)))
        erg['zu_lang'] = fehler(lambda: g.rechnen(np.zeros(17, dtype=np.int32)))
    erg['zweimal_gleich'] = bool(np.array_equal(g.rechnen(x), g.rechnen(x)))
print(json.dumps(erg))
"""


#: je Familie ein Tensor, der im Plan fehlen soll, und der Name, den der Graph dann als fehlend meldet
OHNE = {"vae_kl": ("decoder.conv_out.bias", "decoder.conv_out.bias"), "clip_text": ("final_layer_norm.bias", "final_layer_norm.bias"),
        "oobleck_vae": ("decoder.conv2.weight_g", "decoder.conv2.weight"), "vae_wan": ("decoder.head.2.bias", "decoder.head.2.bias"),
        "clip_vision": ("v.post_ln.bias", "v.post_ln.bias")}


def _kind(ordner: Path, familie: str, groesse: int) -> dict:
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", _KIND, str(ordner), familie, str(groesse), OHNE[familie][0]], capture_output=True, text=True,
                       encoding="utf-8", timeout=900, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1", "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@mit_bibliothek
@mit_host
@pytest.mark.parametrize(("familie", "groesse", "form"), [("vae_kl", 6, [1, 3, 12, 12]), ("clip_text", 9, [9, 128]),
                                                         ("oobleck_vae", 5, [1, 2, 28]), ("vae_wan", 3, [1, 3, 1, 24, 24]),
                                                         ("clip_vision", 6, [9, 24])])
def test_graph_gegen_referenz_stoerung_und_fehlerwege(tmp_path: Path, familie: str, groesse: int, form: list[int]) -> None:
    """Kleines Modell je Familie aus UDS7 über den Host (f32 und f16) gegen diffusers/transformers float32 aus demselben Zustand:
    innerhalb `TOLERANZ`; der gestörte Graph liegt außerhalb (Negativfall); Fehlerwege mit Grund."""
    ordner = _uds7(tmp_path, familie)
    erg = _kind(ordner, familie, groesse)
    gp = erg["gegenprobe"]
    assert gp["urteil"] == "PASS" and gp["ausgabe_form"] == form, gp
    tol = medien_graphen.TOLERANZ[familie]
    for art in ("f32", "f16"):
        v = gp["je_gewichte"][art]
        assert v["abstand"]["rel"] <= tol and v["urteil"] == "PASS"
        assert v["zahlen"]["bytes_gelesen"] > 0 and v["zahlen"]["rechenpuffer_bytes"] > 0 and v["zahlen"]["geraet"] == -1
    # Negativfall: der absichtlich falsche Graph weicht um mehr als das Hundertfache der Toleranz ab
    assert gp["stoerung"]["erkannt"] and gp["stoerung"]["abstand"]["rel"] > 100 * tol
    if familie in ("clip_text", "clip_vision"):   # F16-Matrizen bleiben mit f16 F16: halber Speicher der Matrizen
        assert gp["je_gewichte"]["f16"]["zahlen"]["gewichte_bytes"] < gp["je_gewichte"]["f32"]["zahlen"]["gewichte_bytes"]
    assert erg["familie_fremd"][0] < 0 and "Familie unet hat keinen Graphen" in erg["familie_fremd"][1]
    assert erg["ohne_f"][0] < 0 and "ohne Zeile F" in erg["ohne_f"][1]
    assert erg["karte"][0] < 0 and "Karte 7 nicht gefunden" in erg["karte"][1]
    assert erg["ohne_tensor"][1] is None and "fehlen im Plan" in erg["ohne_tensor"][2] and OHNE[familie][1] in erg["ohne_tensor"][2]
    assert erg["zweimal_gleich"]
    if familie == "clip_text":
        assert "Token 100 außerhalb des Vokabulars" in erg["token_aussen"] and "höchstens 16" in erg["zu_lang"]
    else:
        assert "erwartet" in erg["eingabe_falsch"]


_KIND_TRANSP = r"""
import json, sys
import numpy as np
from uds7modell import medien_graphen as MG
ordner = sys.argv[1]
x = MG.eingabe('oobleck_vae', ordner, groesse=5)
erg = {'fassung': int(MG._host_binden(MG.ggml.host(None, None), 'oobleck_vae').u7g_medien_fassung())}
ys = {}
for name, tm, gew in (('vorgabe', None, 'f32'), ('ggml', False, 'f32'), ('matmul', True, 'f32'), ('matmul16', True, 'f16')):
    with MG.MedienGraph(ordner, faeden=2, gewichte=gew, transp_matmul=tm) as g:
        ys[name] = g.rechnen(x)
    erg['plan_' + name] = [z for z in g.plan.splitlines() if z.startswith('P\ttransp_matmul')]
with MG.MedienGraph(ordner, faeden=2, transp_matmul=True, stoerung=True) as g:
    ys['stoerung'] = g.rechnen(x)
ref = np.abs(ys['ggml']).max()
erg['vorgabe_gleich_ggml'] = bool(np.array_equal(ys['vorgabe'], ys['ggml']))
for n in ('matmul', 'matmul16', 'stoerung'):
    erg['rel_' + n] = float(np.abs(ys[n].astype(np.float64) - ys['ggml']).max() / ref)
print(json.dumps(erg))
"""


@mit_bibliothek
@mit_host
def test_oobleck_transponierte_faltung_als_matrixmultiplikation(tmp_path: Path) -> None:
    """Medienfassung 5: die transponierte Faltung als Matrixmultiplikation mit Überlagern (Vorgabe auf der Karte) rechnet dasselbe wie
    ggml_conv_transpose_1d (CPU-Vorgabe, bitgleich zum Weg ohne Übersteuerung); der gestörte Graph bleibt erkannt."""
    ordner = _uds7(tmp_path, "oobleck_vae")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", _KIND_TRANSP, str(ordner)], capture_output=True, text=True, encoding="utf-8",
                       timeout=600, check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1",
                                                      "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    erg = json.loads(r.stdout.strip().splitlines()[-1])
    assert erg["fassung"] >= 5
    assert erg["plan_vorgabe"] == [] and erg["plan_ggml"] == ["P\ttransp_matmul\t0"] and erg["plan_matmul"] == ["P\ttransp_matmul\t1"]
    assert erg["vorgabe_gleich_ggml"]
    assert erg["rel_matmul"] <= 1e-5 and erg["rel_matmul16"] <= 1e-5
    assert erg["rel_stoerung"] > 1e-2


@mit_bibliothek
@mit_host
def test_graph_beschaedigtes_archiv(tmp_path: Path) -> None:
    ordner = _uds7(tmp_path, "vae_kl")
    archiv = min(ordner.glob("tensoren-*.uds7"))
    roh = bytearray(archiv.read_bytes())
    roh[len(roh) // 2] ^= 0xFF
    archiv.write_bytes(bytes(roh))
    prog = ("import sys\nfrom uds7modell import medien_graphen as MG\nfrom uds7modell.fehler import Uds7ModellFehler\n"
            "try:\n    MG.MedienGraph(sys.argv[1], faeden=2)\n    print('GELADEN')\n"
            "except Uds7ModellFehler as e:\n    print('FEHLER', e)\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, str(ordner)], capture_output=True, text=True, encoding="utf-8", timeout=300,
                       check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1",
                                         "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.startswith("FEHLER") and "beschädigt" in r.stdout and "Medien laden" in r.stdout, r.stdout


@mit_bibliothek
@mit_host
def test_cli_gegenprobe_exitcode(tmp_path: Path) -> None:
    """`medien-ggml-gegenprobe` nimmt die Familie aus dem Manifest: PASS mit Exitcode 0, JSON mit Urteil und erkanntem Negativfall."""
    ordner = _uds7(tmp_path, "vae_kl")
    r = subprocess.run([sys.executable, "-X", "utf8", "-m", "uds7modell", "--json", "medien-ggml-gegenprobe", str(ordner), "--groesse", "4",
                        "--faeden", "2", "--gewichte", "f32"], capture_output=True, text=True, encoding="utf-8", timeout=600,
                       check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1",
                                         "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    erg = json.loads(r.stdout)
    assert erg["urteil"] == "PASS" and erg["familie"] == "vae_kl" and erg["stoerung"]["erkannt"] and list(erg["je_gewichte"]) == ["f32"]


_KIND_WAN = r"""
import json, sys, numpy as np
from uds7modell import medien_graphen as MG
from uds7modell.fehler import BauartFehler
ordner, bilder = sys.argv[1], int(sys.argv[2])
erg = {}
try:
    g = MG.gegenprobe(ordner, faeden=2, groesse=4, bilder=bilder)
    erg = {'urteil': g['urteil'], 'aus': g['ausgabe_form'], 'rel': {a: v['abstand']['rel'] for a, v in g['je_gewichte'].items()},
           'stoerung': g['stoerung']['abstand']['rel']}
except BauartFehler as e:
    erg = {'fehler': str(e)}
with MG.MedienGraph(ordner, faeden=2) as mg:
    try:
        mg.rechnen(np.zeros((1, 4, 4, 4), dtype=np.float32))
        erg['vierachsig'] = None
    except ValueError as e:
        erg['vierachsig'] = str(e)
    erg['folge'] = list(mg.rechnen(np.zeros((1, 4, bilder + 1, 2, 2), dtype=np.float32)).shape)
print(json.dumps(erg))
"""


@mit_bibliothek
@mit_host
@pytest.mark.parametrize(("art", "bilder", "form", "folge"), [("vae_wan", 3, [1, 3, 9, 32, 32], [1, 3, 13, 16, 16]),
                                                              ("wan22", 3, [1, 3, 5, 16, 16], [1, 3, 7, 8, 8]),
                                                              ("qwen21", 1, [1, 4, 1, 16, 16], [1, 4, 3, 8, 8]),
                                                              ("qwen21", 3, None, [1, 4, 7, 8, 8])])
def test_wan_bildfolge(tmp_path: Path, art: str, bilder: int, form: list[int] | None, folge: list[int]) -> None:
    """Wan-VAE als Video: kleine Modelle (Wan 2.1 flach, Wan 2.2 Residualfassung, je Zeitkern 3) mit 3 Latentbildern gegen diffusers
    `AutoencoderKLWan` (1 + 4 (T - 1) bzw. 2T - 1 Bilder), Qwen-Image 2.1 (Zeitkern 1) mit einem Bild gegen
    `AutoencoderKLQwenImage21`; dort lehnt die Referenz mehrere Bilder ab, der Graph rechnet sie (Form). Negativfall gestörter Graph."""
    ordner = _uds7(tmp_path, art)
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", _KIND_WAN, str(ordner), str(bilder)], capture_output=True, text=True,
                       encoding="utf-8", timeout=900, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1", "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    erg = json.loads(r.stdout.strip().splitlines()[-1])
    if form is None:
        assert "nur ein Bild" in erg["fehler"]
    else:
        tol = medien_graphen.TOLERANZ["vae_wan"]
        assert erg["urteil"] == "PASS" and erg["aus"] == form and max(erg["rel"].values()) <= tol, erg
        assert erg["stoerung"] > 100 * tol
    assert "Latente [1, z, T, h, w]" in erg["vierachsig"] and erg["folge"] == folge


@mit_bibliothek
def test_clip_vision_lehnt_anderen_projektor_ab(tmp_path: Path) -> None:
    """Nur qwen3vl_merger ohne deepstack ist gebaut: ein anderer Projektor wird mit Grund abgelehnt, nicht still falsch gerechnet."""
    ordner = _uds7(tmp_path, "clip_vision")
    with A.Uds7Modell(ordner) as m:
        zeilen = [z.split("\t") for z in medien_graphen.plan(m).strip().split("\n")]
        assert zeilen[0] == ["F", "clip_vision"] and ["P", "n_kopf", "2"] in zeilen and ["P", "merge", "2"] in zeilen
        assert {"v.patch_embd.weight", "v.patch_embd.weight.1", "mm.2.bias"} <= {z[1] for z in zeilen if z[0] == "W"}
        m.manifest["bauart"]["konfiguration"]["clip.projector_type"] = "gemma3"
        with pytest.raises(BauartFehler, match="gemma3"):
            medien_graphen.plan(m)
        m.manifest["bauart"]["konfiguration"]["clip.projector_type"] = "qwen3vl_merger"
        m.manifest["bauart"]["konfiguration"]["clip.vision.is_deepstack_layers"] = [False, True]
        with pytest.raises(BauartFehler, match="deepstack"):
            medien_graphen.plan(m)
