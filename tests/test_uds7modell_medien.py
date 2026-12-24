"""Bild- und Audiomodelle: Bauart-Register
der Medienfamilien, Erkennung an Tensornamen und GGUF-Architektur (ohne config.json/Tokenizer), Konvertieren einzelner safetensors-
Dateien und GGUF ohne Tokenizer bitgleich, Zustand modular je Komponente, Zählung je Komponente, Gegenprobe über diffusers/transformers
und Negativfälle (unbekannte Bauart, beschädigtes Archiv, Sprach-Rechenweg abgelehnt)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import bauarten, konverter, medien, medien_graphen, nativ, quanten
from uds7modell.bauarten import medien as MB
from uds7modell.fehler import BauartFehler, QuellFehler, Uds7ModellFehler

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")

torch.set_num_threads(1)


def _vae_zustand(seed: int = 0) -> dict[str, torch.Tensor]:
    """Kleine VAE in der Benennung von diffusers AutoencoderKL (ohne diffusers gebaut), BF16 + ein F32- und ein I64-Tensor."""
    g = torch.Generator().manual_seed(seed)
    z = {}
    for n, form in (("encoder.conv_in.weight", (8, 3, 3, 3)), ("encoder.down_blocks.0.resnets.0.conv1.weight", (8, 8, 3, 3)),
                    ("encoder.conv_out.weight", (8, 8, 3, 3)), ("decoder.conv_in.weight", (8, 4, 3, 3)),
                    ("decoder.up_blocks.0.resnets.0.conv1.weight", (8, 8, 3, 3)), ("decoder.conv_out.weight", (3, 8, 3, 3)),
                    ("quant_conv.weight", (8, 8, 1, 1)), ("post_quant_conv.weight", (4, 4, 1, 1))):
        z[n] = torch.randn(form, generator=g).to(torch.bfloat16)
    z["bn.running_mean"] = torch.randn(4, generator=g)
    z["bn.num_batches_tracked"] = torch.tensor(7, dtype=torch.int64)
    return z


@pytest.fixture()
def vae_datei(tmp_path: Path) -> Path:
    ordner = tmp_path / "comfy" / "vae"
    ordner.mkdir(parents=True)
    p = ordner / "Probe_VAE.safetensors"
    K.safetensors_schreiben(p, _vae_zustand())
    # fremde Dateien im selben Ordner (ComfyUI-Ablage) dürfen nicht mitgehen
    (ordner / "config.json").write_text('{"model_type": "fremd"}', encoding="utf-8")
    K.safetensors_schreiben(ordner / "anderes.safetensors", {"x.weight": torch.zeros(2)})
    return p


# --- Register und Erkennung ------------------------------------------------------------------------------------------------------


def test_register_enthaelt_alle_medienfamilien() -> None:
    for b in MB.FAMILIEN:
        assert bauarten.holen(b.FAMILIE) is b
        if b.GGUF_FAMILIE:
            assert bauarten.holen(b.GGUF_FAMILIE) is b
        assert bauarten.ist_medien(b) and bauarten.art(b) in ("bild", "audio", "video")
        assert bauarten.rechenwege(b) == ()
        assert b.rechenweg_offen and (bool(b.eigener_weg) == (b.FAMILIE in ("whisper", *medien_graphen.GRAPHEN)))
        assert b.beschreibung()["rechenweg_ggml"].startswith("eigener Weg: " if b.eigener_weg else "offen: ")
    assert bauarten.art(bauarten.holen("qwen3_5_moe")) == "sprache"
    assert not bauarten.ist_medien(bauarten.holen("qwen3_5_moe"))
    assert {b.ART for b in MB.FAMILIEN} == {"bild", "audio", "video"}


def test_sprach_rechenweg_fuer_medien_abgelehnt() -> None:
    with pytest.raises(BauartFehler, match="kein Antwort-Rechenweg"):
        bauarten.python_lader("vae_kl")


@pytest.mark.parametrize(("namen", "familie"), [
    (["model.diffusion_model.input_blocks.0.0.weight", "first_stage_model.encoder.conv_in.weight",
      "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight", "model_ema.decay"], "sd1_ldm"),
    (["encoder.down_blocks.0.resnets.0.conv1.weight", "decoder.up_blocks.0.resnets.0.conv1.weight"], "vae_kl"),
    (["encoder.downsamples.0.residual.2.weight", "decoder.upsamples.0.residual.2.weight"], "vae_wan"),
    (["text_model.encoder.layers.0.mlp.fc1.weight", "text_model.embeddings.token_embedding.weight"], "clip_text"),
    (["encoder.layers.0.mlp.fc1.weight", "embeddings.token_embedding.weight", "final_layer_norm.weight"], "clip_text"),
    (["v.blk.0.attn_out.weight", "v.patch_embd.weight", "mm.0.weight"], "clip_vision"),
    (["transformer_blocks.0.attn.to_q.weight", "img_in.weight", "time_text_embed.timestep_embedder.linear_1.weight"], "qwen_image"),
    (["bb.layers.0.blocks.0.attn.qkv.weight", "decoder.decoder_block1.conv_in.weight"], "birefnet"),
    (["flow_lm.transformer.layers.0.self_attn.in_proj.weight", "mimi.decoder.model.0.conv.weight"], "phonon"),
    (["encoder.block.0.res_unit1.conv1.weight_v", "decoder.block.0.conv_t1.weight_v", "encoder.snake1.alpha"], "oobleck_vae"),
    (["model.encoder.conv1.weight", "model.decoder.embed_tokens.weight"], "whisper"),
    (["encoder.conv1.weight", "decoder.token_embedding.weight"], "whisper"),
])
def test_erkennung_an_tensornamen(namen: list[str], familie: str) -> None:
    b = MB.erkennen(namen)
    assert b is not None and b.FAMILIE == familie


def test_erkennung_negativ_und_architektur_muss_zu_namen_passen() -> None:
    assert MB.erkennen(["model.layers.0.self_attn.q_proj.weight", "lm_head.weight"]) is None
    assert MB.erkennen([]) is None
    # Architektur clip, aber Namen eines Whisper: die Architektur allein entscheidet nicht
    assert MB.erkennen(["encoder.conv1.weight", "decoder.token_embedding.weight"], {"general.architecture": "clip"}).FAMILIE == "whisper"
    with pytest.raises(BauartFehler, match="passen nicht"):
        MB.NACH_FAMILIE["vae_kl"].pruefen(["text_model.encoder.layers.0.x"])


def test_zaehlung_je_komponente_mit_nur_abgelegt() -> None:
    b = MB.NACH_FAMILIE["sd1_ldm"]
    formen = {"model.diffusion_model.a.weight": (4, 5), "first_stage_model.encoder.b": (3,), "cond_stage_model.transformer.c": (2, 2),
              "model_ema.diffusion_modela": (4, 5), "alphas_cumprod": (10,), "sonstiges": (1,)}
    z = b.zaehlung({}, formen)
    assert z["komponenten"] == {"unet": 20, "vae": 3, "text_kodierer": 4, MB.NUR_ABGELEGT: 30, "rest": 1}
    assert z["parameter"] == 58 and z["parameter_nur_abgelegt"] == 30 and z["parameter_aktiv"] == 28 == z["parameter_gerechnet"]


# --- Quellen ---------------------------------------------------------------------------------------------------------------------


def test_einzelne_datei_ohne_config_und_tokenizer(vae_datei: Path) -> None:
    from uds7modell.quellen import ST_METADATEN, oeffnen

    q = oeffnen(vae_datei)
    try:
        assert q.familie == "vae_kl" and q.einzeldatei
        assert set(q.tensoren) == set(_vae_zustand())          # die fremde Datei im Ordner geht nicht mit
        assert set(q.begleit) == {ST_METADATEN} and q.begleit_erzeugt == {ST_METADATEN}
        assert json.loads(q.begleit[ST_METADATEN])["dateien"]["Probe_VAE.safetensors"] == {"format": "pt"}
    finally:
        q.close()


def test_unbekannte_einzeldatei_und_gguf_ohne_tokenizer_abgelehnt(tmp_path: Path) -> None:
    from uds7modell.quellen import oeffnen

    p = tmp_path / "fremd.safetensors"
    K.safetensors_schreiben(p, {"irgendwas.weight": torch.zeros(4)})
    with pytest.raises(QuellFehler, match="config.json fehlt"):
        oeffnen(p)
    g = K.gguf_schreiben(tmp_path / "fremd.gguf", {"blk.0.x.weight": (np.zeros(32, np.float32), 0)}, arch="llama", tokens=None)
    with pytest.raises(QuellFehler, match="Tokenizer fehlt"):
        oeffnen(g)


def test_sprachmodell_ordner_bleibt_sprachbauart(tmp_path: Path) -> None:
    from uds7modell.quellen import oeffnen

    q = oeffnen(K.bauen(tmp_path / "llm"))
    try:
        assert q.familie == "qwen3_5_moe" and not getattr(q, "begleit_erzeugt", set())
    finally:
        q.close()


# --- Konvertieren und Laden ------------------------------------------------------------------------------------------------------


@mit_bibliothek
def test_vae_konvertieren_bitgleich_modular_und_beschaedigt(vae_datei: Path, tmp_path: Path) -> None:
    ziel = tmp_path / "out"
    beleg = konverter.konvertieren(vae_datei, ziel, lizenz="probe", faeden=2)
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["rundreise"]["gegen_quelle"]
    assert beleg["name"] == "probe_vae-uds7"
    assert set(beleg["quelle"]["dateien"]) == {"Probe_VAE.safetensors"}    # erzeugte Begleitdatei nicht in der Herkunft
    with A.Uds7Modell(ziel) as m:
        mf = m.manifest
        assert mf["bauart"]["familie"] == "vae_kl" and mf["bauart"]["art"] == "bild" and mf["bauart"]["rechenwege"] == []
        assert mf["bauart"]["medien"]["titel"].startswith("Bild-VAE") and mf["kennzeichen"] == A.KENNZEICHEN_MEDIEN
        assert sorted(mf["dtypes"]) == ["BF16", "F32", "I64"] and mf["quantisierung"] == "gemischt"
    z = mf["zaehlung"]
    q = _vae_zustand()
    assert z["parameter"] == sum(t.numel() for t in q.values())
    assert z["komponenten"]["latent_norm"] == 5 and z["komponenten"]["dekodierer"] == sum(
        q[n].numel() for n in q if n.startswith(("decoder.", "post_quant_conv.")))
    voll = medien.zustand(ziel)
    assert set(voll) == set(q) and all(voll[n].dtype == q[n].dtype and torch.equal(voll[n], q[n]) for n in q)
    nur_dek = medien.zustand(ziel, komponente="dekodierer", praefix="decoder.", ohne_praefix=True)
    assert set(nur_dek) == {"conv_in.weight", "up_blocks.0.resnets.0.conv1.weight", "conv_out.weight"}
    with pytest.raises(Uds7ModellFehler, match="keine Tensoren"):
        medien.zustand(ziel, komponente="gibt_es_nicht")
    info = medien.info(ziel)
    assert info["familie"] == "vae_kl" and info["komponenten"]["kodierer"]["tensoren"] == 4
    # beschädigtes Archiv: ein Byte mitten in den Daten gekippt -> Lesen scheitert (SHA-256 der Bibliothek oder des Manifests)
    archiv = next(p for p in sorted(ziel.glob("tensoren-*.uds7")))
    roh = bytearray(archiv.read_bytes())
    roh[len(roh) // 2] ^= 0xFF
    medien.schliessen_abwarten()                                      # Archive frei, bevor die Datei ersetzt wird
    archiv.write_bytes(bytes(roh))
    with pytest.raises((Uds7ModellFehler, nativ.NativFehler)):
        konverter.rundreise_pruefen(ziel)
    with pytest.raises(Uds7ModellFehler, match="beschädigt"):
        medien.zustand(ziel, dateien_pruefen=True)


@mit_bibliothek
def test_gguf_bildkodierer_ohne_tokenizer(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    ten = {"v.patch_embd.weight": (rng.standard_normal((8, 3, 2, 2)).astype(np.float16), 1),
           "v.blk.0.attn_out.weight": (rng.standard_normal((8, 8)).astype(np.float16), 1),
           "v.blk.0.attn_out.bias": (rng.standard_normal(8).astype(np.float32), 0),
           "mm.0.weight": (rng.standard_normal((16, 8)).astype(np.float16), 1)}
    g = K.gguf_schreiben(tmp_path / "mmproj-probe.gguf", ten, arch="clip", lizenz="apache-2.0", tokens=None)
    beleg = konverter.konvertieren(g, tmp_path / "out", faeden=2)
    assert beleg["urteil"] == "PASS" and beleg["familie"] == "clip_vision"
    z = medien.zustand(tmp_path / "out")
    for n, (feld, _) in ten.items():
        assert np.array_equal(z[n].numpy(), feld)
    assert beleg["zaehlung"]["komponenten"] == {"bildkodierer": 8 * 12 + 64 + 8, "projektor": 128}


@mit_bibliothek
def test_gguf_audio_q8_ohne_architektur_entpacken(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    werte = rng.standard_normal((4, 64)).astype(np.float32)
    bloecke = K.q8_0(werte)
    ten = {"flow_lm.input_linear.weight": (bloecke, 8, (4, 64)), "mimi.decoder.model.0.conv.weight": (werte[:1, :32].copy(), 0)}
    g = K.gguf_schreiben(tmp_path / "phonon-probe.gguf", ten, arch=None, tokens=None)
    with pytest.raises(QuellFehler, match="Q8_0|quantisiert"):
        konverter.konvertieren(g, tmp_path / "ohne", lizenz="probe")
    beleg = konverter.konvertieren(g, tmp_path / "out", lizenz="probe", quantisiert=True, faeden=2)
    assert beleg["urteil"] == "PASS" and beleg["familie"] == "phonon"
    roh = medien.zustand(tmp_path / "out")
    assert roh["flow_lm.input_linear.weight"].dtype == torch.uint8
    ent = medien.zustand(tmp_path / "out", komponente="flow_lm", entpacken=True)
    assert set(ent) == {"flow_lm.input_linear.weight"}
    erwartet = quanten.entpacken_np("Q8_0", np.ascontiguousarray(bloecke).reshape(-1).view(np.uint8)).reshape(4, 64)
    assert np.array_equal(ent["flow_lm.input_linear.weight"].numpy(), erwartet)


@mit_bibliothek
def test_audio_ordner_mit_config_ohne_model_type(tmp_path: Path) -> None:
    ordner = tmp_path / "vae"
    ordner.mkdir()
    g = torch.Generator().manual_seed(3)
    K.safetensors_schreiben(ordner / "diffusion_pytorch_model.safetensors",
                            {"encoder.block.0.res_unit1.conv1.weight_v": torch.randn(4, 4, 7, generator=g).to(torch.bfloat16),
                             "encoder.snake1.alpha": torch.randn(1, 4, 1, generator=g).to(torch.bfloat16),
                             "decoder.block.0.conv_t1.weight_v": torch.randn(8, 4, 4, generator=g).to(torch.bfloat16)})
    (ordner / "config.json").write_text('{"_class_name": "AutoencoderOobleck", "audio_channels": 2}', encoding="utf-8")
    beleg = konverter.konvertieren(ordner, tmp_path / "out", lizenz="probe", faeden=2)
    assert beleg["urteil"] == "PASS" and beleg["familie"] == "oobleck_vae"
    assert "config.json" in beleg["quelle"]["dateien"]                   # echte Begleitdatei in der Herkunftsprüfung
    with A.Uds7Modell(tmp_path / "out") as m:
        assert json.loads(m.datei("config.json"))["_class_name"] == "AutoencoderOobleck"
        assert m.manifest["bauart"]["art"] == "audio"


@mit_bibliothek
def test_medien_zustand_lehnt_sprachmodell_ab(tmp_path: Path) -> None:
    konverter.konvertieren(K.bauen(tmp_path / "llm", schichten=2), tmp_path / "out", faeden=2)
    with pytest.raises(BauartFehler, match="kein Bild- oder Audiomodell"):
        medien.zustand(tmp_path / "out")


# --- Gegenprobe über das Rechenprogramm des Modells ------------------------------------------------------------------------------


@mit_bibliothek
def test_gegenprobe_vae_kl_diffusers(tmp_path: Path) -> None:
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKL(block_out_channels=(32, 32), down_block_types=("DownEncoderBlock2D",) * 2,
                                  up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, latent_channels=4)
    p = tmp_path / "vae.safetensors"
    K.safetensors_schreiben(p, {k: v.to(torch.bfloat16) for k, v in vae.state_dict().items()})
    assert konverter.konvertieren(p, tmp_path / "out", lizenz="probe", faeden=2)["urteil"] == "PASS"
    erg = medien.gegenprobe(tmp_path / "out", p, groesse=4, faeden=1)
    assert erg["urteil"] == "PASS" and erg["ausgabe_bitgleich"] and erg["zustand_bitgleich"] and erg["ausgabe_form"] == [1, 3, 8, 8]


@mit_bibliothek
def test_gegenprobe_clip_text_transformers(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.CLIPTextConfig(vocab_size=100, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                      num_attention_heads=2, max_position_embeddings=16)
    m = transformers.CLIPTextModel(cfg)
    p = tmp_path / "clip.safetensors"
    K.safetensors_schreiben(p, {k: v.to(torch.float16) for k, v in m.state_dict().items() if not k.endswith("position_ids")})
    assert konverter.konvertieren(p, tmp_path / "out", lizenz="probe", faeden=2)["familie"] == "clip_text"
    erg = medien.gegenprobe(tmp_path / "out", p, groesse=8, faeden=1)
    assert erg["urteil"] == "PASS" and erg["ausgabe_form"] == [1, 8, 128]


@mit_bibliothek
def test_gegenprobe_whisper_encoder_und_logits(tmp_path: Path) -> None:
    """Whisper (HF-Ordner mit config.json und preprocessor_config.json, ohne Tokenizer): Encoder-Ausgabe und Logits eines festen
    Decoder-Schritts aus UDS7 bitgleich zur Quelle; proj_out ist an die Token-Einbettung gebunden (nicht in der Datei, nicht fehlend).
    Ohne preprocessor_config.json lehnt die Gegenprobe mit Grund ab."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.WhisperConfig(vocab_size=100, num_mel_bins=80, d_model=64, encoder_layers=1, decoder_layers=1,
                                     encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=128, decoder_ffn_dim=128,
                                     max_source_positions=1500, max_target_positions=32, decoder_start_token_id=1, pad_token_id=0,
                                     bos_token_id=1, eos_token_id=2)
    m = transformers.WhisperForConditionalGeneration(cfg)
    quelle = tmp_path / "whisper"
    quelle.mkdir()
    K.safetensors_schreiben(quelle / "model.safetensors",
                            {k: v.to(torch.float16) for k, v in m.state_dict().items() if k != "proj_out.weight"})
    (quelle / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
    vv = {"feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 80, "sampling_rate": 16000, "hop_length": 160,
          "chunk_length": 30, "n_fft": 400, "padding_value": 0.0, "return_attention_mask": False}
    (quelle / "preprocessor_config.json").write_text(json.dumps(vv), encoding="utf-8")
    sig = medien.whisper_signal(3, sekunden=1.0)
    assert sig.dtype == np.float32 and sig.size == 16000 and float(np.abs(sig).max()) <= 1.0
    assert np.array_equal(sig, medien.whisper_signal(3, sekunden=1.0)) and not np.array_equal(sig, medien.whisper_signal(4, sekunden=1.0))
    assert konverter.konvertieren(quelle, tmp_path / "out", lizenz="probe", faeden=2)["familie"] == "whisper"
    erg = medien.gegenprobe(tmp_path / "out", quelle / "model.safetensors", groesse=3, faeden=1)
    assert erg["urteil"] == "PASS" and erg["max_abs"] == 0.0 and erg["gebunden"] == ["proj_out.weight"]
    assert erg["ausgabe_form"] == [[1, 1500, 64], [1, 3, 100]]
    (quelle / "preprocessor_config.json").unlink()
    assert konverter.konvertieren(quelle, tmp_path / "ohne", lizenz="probe", faeden=2)["familie"] == "whisper"
    with pytest.raises(BauartFehler, match="preprocessor_config"):
        medien.gegenprobe(tmp_path / "ohne", quelle / "model.safetensors", groesse=3, faeden=1)


# --- Befehlszeile ----------------------------------------------------------------------------------------------------------------


@mit_bibliothek
def test_cli_medien_info_und_bauarten(vae_datei: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from uds7modell import cli

    assert cli.main(["--json", "medien-info", "--bauarten"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == {b.FAMILIE for b in MB.FAMILIEN}
    assert cli.main(["medien-info"]) == 2
    capsys.readouterr()
    assert cli.main(["--json", "konvertieren", str(vae_datei), str(tmp_path / "out"), "--lizenz", "probe", "--faeden", "2"]) == 0
    capsys.readouterr()
    assert cli.main(["--json", "medien-info", str(tmp_path / "out")]) == 0
    assert json.loads(capsys.readouterr().out)["familie"] == "vae_kl"


@mit_bibliothek
def test_schneller_leseweg_gleich_python_und_chunk_schaden(vae_datei: Path, tmp_path: Path) -> None:
    """Schneller Weg (je Mitglied parallel in einen Puffer, SHA-256 in der Bibliothek) = Python-Weg (SHA-256 je Tensor);
    ein gekipptes Byte in einem gespeicherten Chunk fällt ohne `dateien_pruefen` auf."""
    ziel = tmp_path / "out"
    assert konverter.konvertieren(vae_datei, ziel, lizenz="probe", faeden=2)["urteil"] == "PASS"
    s, p, s1 = medien.zustand(ziel, faeden=4), medien.zustand(ziel, weg="python"), medien.zustand(ziel, faeden=1)
    assert set(s) == set(p) == set(s1)
    assert all(s[n].dtype == p[n].dtype and s[n].shape == p[n].shape and torch.equal(s[n], p[n]) and torch.equal(s1[n], p[n]) for n in s)
    with pytest.raises(ValueError, match="weg"):
        medien.zustand(ziel, weg="unbekannt")
    with A.Uds7Modell(ziel) as m:
        e = m.eintrag("decoder.conv_out.weight")
        _roh, gespeichert, versatz, _ = m._archiv(e["archiv"]).lage(e["mitglied"])[0]
        datei = m.ordner / e["archiv"]
    m = None
    roh = bytearray(datei.read_bytes())
    roh[versatz + gespeichert // 2] ^= 0xFF
    medien.schliessen_abwarten()                                      # Archive frei, bevor die Datei ersetzt wird
    datei.write_bytes(bytes(roh))
    with pytest.raises(Uds7ModellFehler, match="beschädigt"):
        medien.zustand(ziel, faeden=4)
    assert set(medien.zustand(ziel, praefix="encoder.")) == {n for n in s if n.startswith("encoder.")}   # andere Tensoren lesbar


def _mit_ein_aufruf() -> bool:
    return GRUND is None and nativ.hat("udisco_uds7_chunks_mitglieder_lesen")


@pytest.fixture()
def gross_bf16(tmp_path: Path) -> Path:
    """VAE mit einem BF16-Tensor über mehrere Chunks (Stufe exponentenfenster, mehrere Chunks je Mitglied) und kleinen Tensoren."""
    z = _vae_zustand(3)
    g = torch.Generator().manual_seed(5)
    z["decoder.mid_block.attentions.0.to_q.weight"] = (torch.randn((768, 640), generator=g) * 0.02).to(torch.bfloat16)
    p = tmp_path / "gross" / "Gross_VAE.safetensors"
    p.parent.mkdir(parents=True)
    K.safetensors_schreiben(p, z)
    ziel = tmp_path / "gross-out"
    assert konverter.konvertieren(p, ziel, lizenz="probe", faeden=2)["urteil"] == "PASS"
    return ziel


@pytest.mark.skipif(not _mit_ein_aufruf(), reason="Bibliothek ohne udisco_uds7_chunks_mitglieder_lesen (UDISCO_LIB auf den Bau setzen)")
def test_ein_aufruf_bitgleich_faeden_und_rezepte(gross_bf16: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ein Aufruf für alle Mitglieder (Chunks aller Mitglieder gemeinsam verteilt, direkt dekodiert) = je Mitglied = Python-Weg,
    bei 1, 3 und 8 Fäden; der große Tensor liegt in mehreren Chunks mit der Stufe exponentenfenster (Direktweg geprüft)."""
    n = "decoder.mid_block.attentions.0.to_q.weight"
    with A.Uds7Modell(gross_bf16) as m:
        e = m.eintrag(n)
        ar = m._archiv(e["archiv"])
        assert ar.chunks(e["mitglied"]) > 1
        assert "exponentenfenster" in ar.arten(e["mitglied"])
    p = medien.zustand(gross_bf16, weg="python")
    je = medien.zustand(gross_bf16, faeden=4, ein_aufruf=False)
    for f in (1, 3, 8):
        ein = medien.zustand(gross_bf16, faeden=f, ein_aufruf=True)
        assert set(ein) == set(p) == set(je)
        assert all(ein[k].dtype == p[k].dtype and ein[k].shape == p[k].shape and torch.equal(ein[k], p[k])
                   and torch.equal(je[k], p[k]) for k in p)
    aufrufe = []
    echt = medien._alle_lesen
    monkeypatch.setattr(medien, "_alle_lesen", lambda *a: (aufrufe.append(a[3]), echt(*a)))
    assert torch.equal(medien.zustand(gross_bf16)[n], p[n])                          # Vorgabe: der eine Aufruf ...
    assert aufrufe == [medien.FAEDEN_EIN_AUFRUF]                                     # ... mit allen logischen Kernen
    medien.zustand(gross_bf16, ein_aufruf=False)
    assert len(aufrufe) == 1                                                         # je Mitglied: nicht über den einen Aufruf


@pytest.mark.skipif(not _mit_ein_aufruf(), reason="Bibliothek ohne udisco_uds7_chunks_mitglieder_lesen (UDISCO_LIB auf den Bau setzen)")
def test_ein_aufruf_negativ_kapazitaet_griff_schaden(gross_bf16: Path) -> None:
    """Negativ: zu kleines Ziel (-5, vorab, kein Ziel berührt, Index des Mitglieds), ungültiger Griff/Datei (-1), gekipptes Byte im
    gespeicherten Chunk des großen Tensors (-2, Index des Mitglieds; zustand meldet 'beschädigt' mit dem Mitglied)."""
    lib = nativ.bibliothek()
    u64p = nativ.c.POINTER(nativ.c.c_uint64)
    n = "decoder.mid_block.attentions.0.to_q.weight"
    with A.Uds7Modell(gross_bf16) as m:
        namen_ = medien.namen(m)
        teile = [(m._archiv(m.eintrag(k)["archiv"]), m.eintrag(k)["mitglied"], int(m.eintrag(k)["bytes"])) for k in namen_]
        ziele = [np.full(g + 8, 0xAB, dtype=np.uint8) for _a, _m, g in teile]

        def aufruf(kap: list[int], griffe: list[int] | None = None, dateien: list[int] | None = None) -> tuple[int, int]:
            h = np.array(griffe or [a.handle() for a, _m, _g in teile], dtype=np.int64)
            d = np.array(dateien or [a.datei(mm) for a, mm, _g in teile], dtype=np.int64)
            z = np.array([x.ctypes.data for x in ziele], dtype=np.uint64)
            k = np.array(kap, dtype=np.uint64)
            out = np.zeros(len(teile), dtype=np.uint64)
            nr = nativ.c.c_uint64(0)
            r = int(lib.udisco_uds7_chunks_mitglieder_lesen(len(teile), h.ctypes.data, d.ctypes.data, z.ctypes.data, k.ctypes.data, 2,
                                                             out.ctypes.data_as(u64p), nativ.c.byref(nr)))
            return r, int(nr.value)

        i = namen_.index(n)
        kap = [g for _a, _m, g in teile]
        kap[i] -= 1
        assert aufruf(kap) == (-5, i)
        assert all((x == 0xAB).all() for x in ziele)                      # vorab geprüft: nichts geschrieben
        griffe = [a.handle() for a, _m, _g in teile]
        griffe[1] = 987654321
        assert aufruf([g for _a, _m, g in teile], griffe=griffe) == (-1, 1)
        dateien = [a.datei(mm) for a, mm, _g in teile]
        dateien[2] = 10 ** 6
        assert aufruf([g for _a, _m, g in teile], dateien=dateien) == (-1, 2)
        assert aufruf([g for _a, _m, g in teile]) == (0, len(teile))
        assert int(lib.udisco_uds7_chunks_mitglieder_lesen(0, None, None, None, None, 0, None, None)) == 0
        assert int(lib.udisco_uds7_chunks_mitglieder_lesen(1, None, None, None, None, 0, None, None)) == -1
        e = m.eintrag(n)
        _roh, gespeichert, versatz, _art = m._archiv(e["archiv"]).lage(e["mitglied"])[1]
        datei = m.ordner / e["archiv"]
    roh = bytearray(datei.read_bytes())
    roh[versatz + gespeichert // 2] ^= 0xFF
    medien.schliessen_abwarten()                                      # Archive frei, bevor die Datei ersetzt wird
    datei.write_bytes(bytes(roh))
    with pytest.raises(Uds7ModellFehler, match=re.escape(e['mitglied']) + '.*beschädigt'):
        medien.zustand(gross_bf16, faeden=4, ein_aufruf=True)
    with pytest.raises(Uds7ModellFehler, match="beschädigt"):
        medien.zustand(gross_bf16, faeden=4, ein_aufruf=False)
    assert set(medien.zustand(gross_bf16, praefix="encoder.", ein_aufruf=True)) == {k for k in namen_ if k.startswith("encoder.")}


@mit_bibliothek
def test_ein_aufruf_ohne_bibliotheksfunktion(vae_datei: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bibliothek ohne die neue Funktion: Vorgabe fällt auf je Mitglied zurück (gleiche Tensoren), ein_aufruf=True wird abgelehnt."""
    ziel = tmp_path / "out"
    assert konverter.konvertieren(vae_datei, ziel, lizenz="probe", faeden=2)["urteil"] == "PASS"
    echt = nativ.bibliothek()

    class OhneNeu:
        def __getattr__(self, name: str) -> object:
            if name == "udisco_uds7_chunks_mitglieder_lesen":
                raise AttributeError(name)
            return getattr(echt, name)

    p = medien.zustand(ziel, weg="python")
    monkeypatch.setattr(medien.nativ, "bibliothek", lambda *a, **k: OhneNeu())
    s = medien.zustand(ziel, faeden=2)
    assert set(s) == set(p) and all(torch.equal(s[k], p[k]) for k in p)
    with pytest.raises(Uds7ModellFehler, match="ohne udisco_uds7_chunks_mitglieder_lesen"):
        medien.zustand(ziel, ein_aufruf=True)


def test_schliessen_hintergrund_und_sofort(gross_bf16: Path) -> None:
    """Vorgabe: die Archive werden nach dem Lesen im Hintergrund freigegeben; `schliessen_abwarten` wartet darauf, danach lassen sich
    die Archivdateien ersetzen. 'sofort' gibt sie vor der Rückgabe frei; ein unbekannter Wert wird abgelehnt."""
    n = "decoder.mid_block.attentions.0.to_q.weight"
    p = medien.zustand(gross_bf16, weg="python")
    h = medien.zustand(gross_bf16)
    assert medien.schliessen_abwarten(30) is True
    assert torch.equal(h[n], p[n])                                    # die Tensoren bleiben nach dem Schließen gültig
    s = medien.zustand(gross_bf16, schliessen="sofort")
    assert torch.equal(s[n], p[n]) and medien.schliessen_abwarten(0) is True
    for archiv in sorted(gross_bf16.glob("tensoren-*.uds7")):          # nichts hält die Dateien mehr offen: ersetzen geht
        roh = archiv.read_bytes()
        archiv.write_bytes(roh)
    assert torch.equal(medien.zustand(gross_bf16)[n], p[n])
    with pytest.raises(ValueError, match="schliessen"):
        medien.zustand(gross_bf16, schliessen="spaeter")
    assert medien.schliessen_abwarten(30) is True
