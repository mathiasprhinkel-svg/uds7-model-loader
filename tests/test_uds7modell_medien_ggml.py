"""Eigener Rechenweg ggml für Medienmodelle direkt aus UDS7: Plan für den Host
(Zeile K und W), eigene numpy-Merkmale gegen transformers, Tokenizer-Sondertoken, Ablehnungen; mit `UDS7_GGML_HOST` (Fassung 19) und
`UDS7_GGML_LLAMA` im Kindprozess ohne Karte zusätzlich Whisper aus UDS7 über ggml gegen transformers float32 (Kodierer, Logits, gierige
Folge, F16 gegen F32) und die Fehlerwege des Hosts (fehlender Tensor, falsche Form, falsche Merkmale, Token außerhalb,
Dekodieren vor Kodieren, beschädigtes Archiv)."""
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
from uds7modell import konverter, medien, medien_ggml, nativ
from uds7modell.fehler import BauartFehler, Uds7ModellFehler

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")
HOST_DA = bool(os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA"))

torch.set_num_threads(1)

#: kleines Whisper (zufällige Gewichte): 16 Mel-Bänder, 50 Audio-Stellen (100 Rahmen), Vokabular 100 mit Sondertoken 95..99
KLEIN = {"vocab_size": 100, "num_mel_bins": 16, "d_model": 64, "encoder_layers": 2, "decoder_layers": 2, "encoder_attention_heads": 4,
         "decoder_attention_heads": 4, "encoder_ffn_dim": 256, "decoder_ffn_dim": 256, "max_source_positions": 50,
         "max_target_positions": 32, "decoder_start_token_id": 96, "pad_token_id": 95, "bos_token_id": 95, "eos_token_id": 95}
SONDER = {"<|endoftext|>": 95, "<|startoftranscript|>": 96, "<|en|>": 97, "<|transcribe|>": 98, "<|notimestamps|>": 99}


def _whisper_quelle(ordner: Path, *, dtype: torch.dtype = torch.float16, seed: int = 0) -> Path:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    cfg = transformers.WhisperConfig(**KLEIN)
    m = transformers.WhisperForConditionalGeneration(cfg)
    ordner.mkdir(parents=True)
    K.safetensors_schreiben(ordner / "model.safetensors", {k: v.to(dtype) for k, v in m.state_dict().items() if k != "proj_out.weight"})
    (ordner / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
    vokabel = {chr(ord("a") + i): i for i in range(26)} | {f"t{i}": i for i in range(26, 95)}
    tok = {"model": {"type": "BPE", "vocab": vokabel, "merges": []},
           "added_tokens": [{"id": i, "content": s, "special": True} for s, i in SONDER.items()]}
    (ordner / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    return ordner


@pytest.fixture
def klein(tmp_path: Path) -> Path:
    quelle = _whisper_quelle(tmp_path / "quelle")
    beleg = konverter.konvertieren(quelle, tmp_path / "uds7", lizenz="probe", faeden=2)
    assert beleg["familie"] == "whisper" and beleg["urteil"] == "PASS"
    return tmp_path / "uds7"


# --- ohne Host ------------------------------------------------------------------------------------------------------------------


@mit_bibliothek
def test_plan_kopf_formen_und_teile(klein: Path) -> None:
    with A.Uds7Modell(klein) as m:
        plan = medien_ggml.whisper_plan(m)
        n_tensoren = len(m.manifest["tensoren"])
        eintrag = m.eintrag("model.encoder.conv1.weight")
    zeilen = [z.split("\t") for z in plan.strip().split("\n")]
    assert zeilen[0] == ["K", "16", "64", "4", "2", "2", "100", "50", "32"]
    w = {z[1]: z for z in zeilen[1:]}
    assert len(w) == n_tensoren and all(z[0] == "W" for z in zeilen[1:])
    conv = w["model.encoder.conv1.weight"]
    assert conv[2] == "F16" and conv[3] == "3,16,64" and int(conv[4]) == 3 * 16 * 64 * 2 == eintrag["bytes"]
    assert int(conv[5]) == len(conv[6:]) // 3 and Path(conv[6]).is_file() and sum(int(x) for x in conv[8::3]) == int(conv[4])
    assert w["model.decoder.embed_tokens.weight"][3] == "64,100" and "proj_out.weight" not in w


@mit_bibliothek
def test_plan_lehnt_andere_bauart_bf16_und_fremde_namen_ab(tmp_path: Path) -> None:
    q = _whisper_quelle(tmp_path / "bf16", dtype=torch.bfloat16)
    konverter.konvertieren(q, tmp_path / "bf16-uds7", lizenz="probe", faeden=2)
    with A.Uds7Modell(tmp_path / "bf16-uds7") as m, pytest.raises(BauartFehler, match="dtype BF16"):
        medien_ggml.whisper_plan(m)
    # whisper.cpp-Namen erkennt die Bauart, der eigene Rechenweg nimmt nur Hugging-Face-Namen
    cpp = tmp_path / "cpp"
    cpp.mkdir()
    K.safetensors_schreiben(cpp / "w.safetensors", {"encoder.conv1.weight": torch.zeros(4, 2, 3, dtype=torch.float16),
                                                     "decoder.token_embedding.weight": torch.zeros(8, 4, dtype=torch.float16)})
    (cpp / "config.json").write_text(json.dumps({k: v for k, v in KLEIN.items()}), encoding="utf-8")
    konverter.konvertieren(cpp / "w.safetensors", tmp_path / "cpp-uds7", lizenz="probe", faeden=2)
    with A.Uds7Modell(tmp_path / "cpp-uds7") as m, pytest.raises(BauartFehler, match="Hugging-Face-Namen"):
        medien_ggml.whisper_plan(m)


@mit_bibliothek
def test_plan_lehnt_nicht_whisper_ab(tmp_path: Path) -> None:
    datei = tmp_path / "Probe_VAE.safetensors"
    K.safetensors_schreiben(datei, {"encoder.down_blocks.0.resnets.0.conv1.weight": torch.zeros(4, 3, 3, 3),
                                    "decoder.up_blocks.0.resnets.0.conv1.weight": torch.zeros(4, 4, 3, 3)})
    konverter.konvertieren(datei, tmp_path / "vae", lizenz="probe", faeden=2)
    with A.Uds7Modell(tmp_path / "vae") as m, pytest.raises(BauartFehler, match="nur für: whisper"):
        medien_ggml.whisper_plan(m)


def test_mel_filter_und_merkmale_gleich_transformers() -> None:
    """Eigene numpy-Merkmale gegen transformers `WhisperFeatureExtractor` (Filterbank auf 1e-12, Merkmale auf 1e-4 -- float64 gegen
    den float32-Weg von transformers) am Prüfsignal und an Stille (Untergrenze 1e-10, Maximum - 8)."""
    transformers = pytest.importorskip("transformers")
    from transformers.audio_utils import mel_filter_bank

    vv = {"feature_size": 80, "sampling_rate": 16000, "hop_length": 160, "chunk_length": 30, "n_fft": 400, "n_samples": 480000,
          "padding_value": 0.0}
    ref_fb = mel_filter_bank(num_frequency_bins=201, num_mel_filters=80, min_frequency=0.0, max_frequency=8000.0,
                             sampling_rate=16000, norm="slaney", mel_scale="slaney")
    assert np.abs(medien_ggml.mel_filter(400, 80, 16000) - ref_fb).max() < 1e-12
    fx = transformers.WhisperFeatureExtractor(**{k: v for k, v in vv.items() if k != "n_samples"})
    for sig in (medien.whisper_signal(0, sekunden=2.0), np.zeros(8000, dtype=np.float32)):
        ref = fx(sig, sampling_rate=16000, return_tensors="np")["input_features"][0]
        eigen = medien_ggml.log_mel(sig, vv)
        assert eigen.shape == ref.shape == (80, 3000) and eigen.dtype == np.float32
        assert np.abs(eigen - ref).max() < 1e-4


def test_tokenizer_sondertoken_und_text(tmp_path: Path) -> None:
    q = _whisper_quelle(tmp_path / "q")
    tok = medien_ggml.WhisperTokenizer((q / "tokenizer.json").read_bytes())
    assert [tok.id(t) for t in medien_ggml.WHISPER_PRAEFIX] == [96, 97, 98, 99] and tok.id(medien_ggml.WHISPER_ENDE) == 95
    assert tok.text([96, 7, 4, 11, 11, 14, 95]) == "hello" and tok.text([7, 95], ohne_sonder=False) == "h<|endoftext|>"
    with pytest.raises(Uds7ModellFehler, match="fehlt"):
        tok.id("<|de|>")


def test_host_fassung_und_gewichte_abgelehnt(monkeypatch: pytest.MonkeyPatch) -> None:
    class Alt:
        def u7g_fassung(self) -> int:
            return 18

    with pytest.raises(Uds7ModellFehler, match="ab Fassung 19"):
        medien_ggml._host_binden(Alt())
    with pytest.raises(ValueError, match="gewichte"):
        medien_ggml.WhisperGgml("egal", gewichte="bf16")


# --- mit Host (Kindprozess, keine Karte) ---------------------------------------------------------------------------------------

_KIND = r"""
import json, sys, numpy as np
from uds7modell import medien_ggml, ablage as A
from uds7modell.fehler import Uds7ModellFehler
ordner, ein, aus = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(ein)
erg = {}
for art in ('f32', 'f16'):
    with medien_ggml.WhisperGgml(ordner, gewichte=art, faeden=2) as w:
        kod = w.kodieren(d['mel'])
        lg = w.logits(d['ids'])
        letzte = w.logits(d['ids'], nur_letzte=True)
        gier = w.gierig(d['mel'], max_neu=6)
        fehler = {}
        for name, f in (('mel', lambda: w.kodieren(d['mel'][:, :-2])), ('token', lambda: w.logits([96, 100])),
                        ('leer', lambda: w.logits([]))):
            try:
                f(); fehler[name] = None
            except Uds7ModellFehler as e:
                fehler[name] = str(e)
        np.savez(aus + '-' + art + '.npz', kod=kod, lg=lg, letzte=letzte)
        erg[art] = {'token': gier['token'], 'fehler': fehler, 'zahlen': w.zahlen()}
lib = medien_ggml._host_binden(medien_ggml.ggml.host())
with A.Uds7Modell(ordner) as m:
    plan = medien_ggml.whisper_plan(m)
zeilen = plan.split('\n')
def laden(p):
    h = lib.u7g_whisper_laden(p.encode(), 2, 0)
    t = lib.u7g_fehler().decode('utf-8', 'replace') if h <= 0 else None
    if h > 0:
        lib.u7g_whisper_freigeben(h)
    return [int(h), t]
erg['ohne_tensor'] = laden('\n'.join(z for z in zeilen if '\tmodel.decoder.layers.1.fc2.bias\t' not in z))
erg['falsche_form'] = laden(plan.replace('\tmodel.encoder.conv1.bias\tF16\t64\t', '\tmodel.encoder.conv1.bias\tF16\t32\t'))
erg['ohne_kopf'] = laden('\n'.join(zeilen[1:]))
h = lib.u7g_whisper_laden(plan.encode(), 2, 0)
ids = np.asarray([96, 1], dtype=np.int32); out = np.empty(200, dtype=np.float32)
r = lib.u7g_whisper_dekodieren(h, ids.ctypes.data, 2, out.ctypes.data, 200, 0)
erg['vor_kodieren'] = [int(r), lib.u7g_fehler().decode('utf-8', 'replace')]
lib.u7g_whisper_freigeben(h)
print(json.dumps(erg))
"""


def _kind(ordner: Path, ein: Path, aus: Path) -> dict:
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", _KIND, str(ordner), str(ein), str(aus)], capture_output=True, text=True,
                       encoding="utf-8", timeout=600, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1", "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@mit_bibliothek
@pytest.mark.skipif(not HOST_DA, reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")
def test_whisper_ggml_gegen_transformers_und_fehlerwege(klein: Path, tmp_path: Path) -> None:
    """Kleines Whisper aus UDS7 über den Host (f32 und f16) gegen transformers float32 aus demselben Zustand: Kodierer und Logits
    relativ innerhalb `TOLERANZ`, argmax je Stelle gleich, F16 gegen F32 höchstens 1e-5 relativ (ggml-cpu b13146 rechnet
    F16-Gewichte mit float32-Aktivierungen), gierige Folge gleich der Folge über die transformers-Logits; Fehlerwege des Hosts mit Grund."""
    transformers = pytest.importorskip("transformers")
    with A.Uds7Modell(klein) as m:
        cfg = json.loads(m.datei("config.json").decode("utf-8"))
        soll_bytes = sum(int(e["bytes"]) for e in m.manifest["tensoren"])
    modell = transformers.WhisperForConditionalGeneration(transformers.WhisperConfig.from_dict(cfg))
    modell.load_state_dict({k: v.float() for k, v in medien.zustand(klein).items()}, strict=False)
    modell = modell.float().eval()
    rng = np.random.default_rng(5)
    mel = rng.standard_normal((16, 100)).astype(np.float32)
    ids = np.asarray([96, 4, 17, 60, 2], dtype=np.int32)
    with torch.no_grad():
        kod = modell.model.encoder(torch.from_numpy(mel)[None]).last_hidden_state
        lg = modell(encoder_outputs=(kod,), decoder_input_ids=torch.from_numpy(ids.astype(np.int64))[None], use_cache=False).logits[0]
        folge = [96, 97, 98, 99]
        for _ in range(6):
            t = int(modell(encoder_outputs=(kod,), decoder_input_ids=torch.tensor([folge]), use_cache=False).logits[0, -1].argmax())
            folge.append(t)
            if t == 95:
                break
    np.savez(tmp_path / "ein.npz", mel=mel, ids=ids)
    erg = _kind(klein, tmp_path / "ein.npz", tmp_path / "aus")
    kod, lg = kod[0].numpy(), lg.numpy()
    a = {art: np.load(tmp_path / f"aus-{art}.npz") for art in ("f32", "f16")}
    for art in ("f32", "f16"):
        assert np.abs(a[art]["kod"] - kod).max() / np.abs(kod).max() <= medien_ggml.TOLERANZ[art]
        assert np.abs(a[art]["lg"] - lg).max() / np.abs(lg).max() <= medien_ggml.TOLERANZ[art]
        assert (a[art]["lg"].argmax(1) == lg.argmax(1)).all()
        # nur die letzte Stelle: ggml-cpu rechnet den Kopf dann als Matrix mal Vektor (andere Summenfolge), Abweichung im letzten Bit
        assert np.abs(a[art]["letzte"] - a[art]["lg"][-1]).max() <= 1e-6 * np.abs(a[art]["lg"][-1]).max()
        assert erg[art]["token"] == folge[4:], (erg[art]["token"], folge)
        z = erg[art]["zahlen"]
        assert z["bytes_gelesen"] == soll_bytes and z["gewichte"] == art
        f = erg[art]["fehler"]
        assert "Merkmale 16 x 98" in f["mel"] and "außerhalb des Vokabulars" in f["token"] and "0 Token" in f["leer"]
    # F16 rechnet mit float32-Aktivierungen: höchstens Unterschiede der Summenfolge (am echten Modell Kodierer bitgleich)
    assert np.abs(a["f16"]["kod"] - a["f32"]["kod"]).max() <= 1e-5 * np.abs(a["f32"]["kod"]).max()
    assert np.abs(a["f16"]["lg"] - a["f32"]["lg"]).max() <= 1e-5 * np.abs(a["f32"]["lg"]).max()
    assert erg["f16"]["zahlen"]["gewichte_bytes"] < erg["f32"]["zahlen"]["gewichte_bytes"]
    assert erg["ohne_tensor"][0] < 0 and "1 Tensoren fehlen (model.decoder.layers.1.fc2.bias)" in erg["ohne_tensor"][1]
    assert erg["falsche_form"][0] < 0 and "passen nicht" in erg["falsche_form"][1]
    assert erg["ohne_kopf"][0] < 0 and "ohne Zeile K" in erg["ohne_kopf"][1]
    assert erg["vor_kodieren"][0] < 0 and "vorher kodieren" in erg["vor_kodieren"][1]


@mit_bibliothek
@pytest.mark.skipif(not HOST_DA, reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")
def test_whisper_ggml_beschaedigtes_archiv(klein: Path) -> None:
    archiv = min(klein.glob("tensoren-*.uds7"))
    roh = bytearray(archiv.read_bytes())
    roh[len(roh) // 2] ^= 0xFF
    archiv.write_bytes(bytes(roh))
    prog = ("import sys\nfrom uds7modell import medien_ggml\nfrom uds7modell.fehler import Uds7ModellFehler\n"
            "try:\n    medien_ggml.WhisperGgml(sys.argv[1], faeden=2)\n    print('GELADEN')\n"
            "except Uds7ModellFehler as e:\n    print('FEHLER', e)\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, str(klein)], capture_output=True, text=True, encoding="utf-8", timeout=300,
                       check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1",
                                         "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.startswith("FEHLER") and "beschädigt" in r.stdout and "Whisper laden" in r.stdout, r.stdout
