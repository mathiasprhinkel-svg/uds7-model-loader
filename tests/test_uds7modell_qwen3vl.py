"""Bauart `qwen3vl` (Qwen3-VL dicht, Sprachteil, nur Rechenweg ggml) und die Ergänzung fehlender Schlüssel im GGUF-Auszug: Prüfung der
Quelle (M-RoPE-Abschnitte Pflicht, Bildtensoren im Sprach-Kopf, MoE-Kopf, Schichten), Zählung, Auszug mit Pflichtquelle (nie
überschrieben), danach Konvertieren, Rundreise und Rückweg an kleinen synthetischen GGUF wie das Ollama-Abbild qwen3-vl (Schlüssel
`rope.dimension_sections` fehlt, Bildteil `v.*` im selben Kopf)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import auszug, bauarten, konverter, lader, nativ, rueckweg
from uds7modell.bauarten import qwen3vl
from uds7modell.fehler import BauartFehler, Uds7ModellFehler
from uds7modell.quellen import GgufQuelle

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")

D, N, F, V = 32, 2, 48, 50
G = "qwen3vl."
SCHL = G + "rope.dimension_sections"
QUELLE = "Probe: config.json rope_scaling.mrope_section (Test)"


def md(*, abschnitte: list[int] | None = (6, 5, 5), **aenderung: object) -> dict:
    m = {G + "block_count": N, G + "embedding_length": D, G + "feed_forward_length": F, G + "attention.head_count": 4,
         G + "attention.head_count_kv": 2, G + "attention.key_length": 8, G + "vision.block_count": 1}
    if abschnitte is not None:
        m[SCHL] = list(abschnitte)
    m.update({G + k: v for k, v in aenderung.items()})
    return m


def _f32(rng: np.random.Generator, *form: int) -> tuple:
    return (rng.standard_normal(form).astype(np.float32), 0)


def ten(seed: int = 0, *, bild: bool = False) -> dict[str, tuple]:
    rng = np.random.default_rng(seed)
    t = {"token_embd.weight": _f32(rng, V, D), "output_norm.weight": _f32(rng, D), "output.weight": _f32(rng, V, D)}
    for s in range(N):
        b = f"blk.{s}."
        t.update({b + "attn_norm.weight": _f32(rng, D), b + "attn_q.weight": _f32(rng, D, D), b + "attn_k.weight": _f32(rng, 16, D),
                  b + "attn_v.weight": _f32(rng, 16, D), b + "attn_output.weight": _f32(rng, D, D), b + "attn_q_norm.weight": _f32(rng, 8),
                  b + "attn_k_norm.weight": _f32(rng, 8), b + "ffn_norm.weight": _f32(rng, D), b + "ffn_gate.weight": _f32(rng, F, D),
                  b + "ffn_up.weight": _f32(rng, F, D), b + "ffn_down.weight": _f32(rng, D, F)})
    if bild:   # Bildteil wie im Ollama-Abbild (eigene Namen, nicht die von llama.cpp mtmd)
        t.update({"v.patch_embed.weight": _f32(rng, 12, 2, 4, 4), "v.pos_embed.weight": _f32(rng, 16, 12),
                  "v.blk.0.attn_q.weight": _f32(rng, 12, 12), "v.merger.linear_fc2.weight": _f32(rng, D, 48)})
    return t


def _formen(t: dict[str, tuple]) -> dict[str, tuple[int, ...]]:
    return {n: tuple(e[0].shape) for n, e in t.items()}


def test_registriert_nur_rechenweg_ggml() -> None:
    assert bauarten.holen("qwen3vl") is qwen3vl and bauarten.holen("qwen3_vl") is qwen3vl and bauarten.art(qwen3vl) == "sprache"
    assert bauarten.rechenwege(qwen3vl) == ("ggml",) and not hasattr(qwen3vl, "Modell")
    with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
        bauarten.python_lader("qwen3vl")
    assert bauarten.holen("qwen3vlmoe") is None


def test_zaehlung_dicht() -> None:
    formen = _formen(ten())
    z = qwen3vl.zaehlung(md(), formen)
    gesamt = sum(math.prod(f) for f in formen.values())
    assert z["parameter"] == z["parameter_aktiv"] == gesamt and z["parameter_experten"] == 0 and z["aktiv_regel"] == "dicht: alle Tensoren"
    assert qwen3vl.abschnitte(md(abschnitte=[24, 20, 20, 0])) == [24, 20, 20, 0]


@pytest.mark.parametrize("m, t, muster", [
    (md(abschnitte=None), ten(), "rope.dimension_sections fehlt.*gguf-auszug --schluessel"),
    (md(abschnitte=[1, 2, 3, 4, 5]), ten(), "1 bis 4 ganze Zahlen"),
    (md(abschnitte=[6, -1, 5]), ten(), "1 bis 4 ganze Zahlen"),
    (md(abschnitte=[]), ten(), "1 bis 4 ganze Zahlen"),
    (md(), ten(bild=True), "4 Bildtensoren im Sprach-Kopf.*erst gguf-auszug"),
    (md(block_count=N + 1), ten(), "block_count 3, Tensoren belegen 2 Schichten"),
    (md(), {**ten(), "blk.0.ffn_gate_exps.weight": _f32(np.random.default_rng(1), 4, 16, D)}, "dichte Bauart"),
])
def test_quelle_abgelehnt(m: dict, t: dict, muster: str) -> None:
    with pytest.raises(BauartFehler, match=muster):
        qwen3vl.zaehlung(m, _formen(t))
    with pytest.raises(BauartFehler, match=muster):
        qwen3vl.experten_regel(m, _formen(t))


def test_safetensors_abgelehnt() -> None:
    with pytest.raises(BauartFehler, match="nur GGUF"):
        qwen3vl.experten_regel({}, {"model.language_model.embed_tokens.weight": (V, D)})


def _ollama_probe(tmp_path: Path) -> Path:
    """Wie das Ollama-Abbild: ohne rope.dimension_sections, Bildteil im selben Kopf."""
    return K.gguf_schreiben(tmp_path / "ollama.gguf", ten(bild=True), arch="qwen3vl", lizenz="apache-2.0", metadaten=md(abschnitte=None))


def test_auszug_ergaenzt_schluessel_mit_quelle(tmp_path: Path) -> None:
    q, ziel = _ollama_probe(tmp_path), tmp_path / "text.gguf"
    h = auszug.nur_text(q, ziel, ergaenzen={SCHL: [6, 5, 5]}, ergaenzen_quelle=QUELLE)
    g = GgufQuelle(ziel, quantisiert=True)
    assert g.metadaten[SCHL] == [6, 5, 5, 0] and not any(n.startswith("v.") for n in g.tensoren)
    assert {"schluessel": SCHL, "vorher": None, "nachher": [6, 5, 5, 0], "quelle": QUELLE} in h["schluessel_geaendert"]
    assert len(h["weggelassen"]) == 4
    # die Sprach-Tensoren bitgleich
    a, b = GgufQuelle(q, quantisiert=True), g
    for n in b.tensoren:
        assert np.array_equal(np.asarray(a.roh(n)), np.asarray(b.roh(n)))
    assert qwen3vl.zaehlung(dict(g.metadaten), {n: tuple(e.form) for n, e in g.tensoren.items()})["parameter"] > 0


@pytest.mark.parametrize("ergaenzen, quelle, muster", [
    ({SCHL: [6, 5, 5]}, None, "Quellangabe fehlt"),
    ({SCHL: [6, 5, 5]}, "  ", "Quellangabe fehlt"),
    ({G + "block_count": [3]}, QUELLE, "schon in der Quelle -- nichts überschrieben"),
    ({SCHL: [1, 2, 3, 4, 5]}, QUELLE, "höchstens 4"),
    ({SCHL: [6, -5, 5]}, QUELLE, "ganze Zahlen"),
    ({SCHL: []}, QUELLE, "ganze Zahlen"),
    ({SCHL: [6.0, 5, 5]}, QUELLE, "ganze Zahlen"),
])
def test_auszug_ergaenzen_abgelehnt_schreibt_nichts(tmp_path: Path, ergaenzen: dict, quelle: str | None, muster: str) -> None:
    q, ziel = _ollama_probe(tmp_path), tmp_path / "text.gguf"
    with pytest.raises(Uds7ModellFehler, match=muster):
        auszug.nur_text(q, ziel, ergaenzen=ergaenzen, ergaenzen_quelle=quelle)
    assert not ziel.exists() and not ziel.with_name(ziel.name + ".teil").exists()


def test_auszug_vorhandener_schluessel_bleibt(tmp_path: Path) -> None:
    """Steht der Schlüssel schon in der Quelle, überschreibt die Ergänzung ihn nie (auch nicht mit demselben Wert)."""
    q = K.gguf_schreiben(tmp_path / "mit.gguf", ten(bild=True), arch="qwen3vl", metadaten=md(abschnitte=[6, 5, 5]))
    with pytest.raises(Uds7ModellFehler, match="nichts überschrieben"):
        auszug.nur_text(q, tmp_path / "t.gguf", ergaenzen={SCHL: [6, 5, 5]}, ergaenzen_quelle=QUELLE)
    h = auszug.nur_text(q, tmp_path / "t.gguf")
    assert GgufQuelle(tmp_path / "t.gguf", quantisiert=True).metadaten[SCHL] == [6, 5, 5, 0]
    assert all(e.get("quelle") is None for e in h["schluessel_geaendert"])


def test_befehlszeile_schluessel_und_pflichtquelle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from uds7modell import cli

    q, ziel = _ollama_probe(tmp_path), tmp_path / "text.gguf"
    assert cli.main(["gguf-auszug", str(q), str(ziel), "--schluessel", f"{SCHL}=6,5,5"]) == 2
    assert "Quellangabe fehlt" in capsys.readouterr().err and not ziel.exists()
    assert cli.main(["gguf-auszug", str(q), str(ziel), "--schluessel", f"{SCHL}=6,x"]) == 2
    assert "ganze Zahlen" in capsys.readouterr().err and not ziel.exists()
    assert cli.main(["--json", "gguf-auszug", str(q), str(ziel), "--schluessel", f"{SCHL}=6,5,5", "--schluessel-quelle", QUELLE]) == 0
    aus = json.loads(capsys.readouterr().out)
    assert {"schluessel": SCHL, "vorher": None, "nachher": [6, 5, 5, 0], "quelle": QUELLE} in aus["schluessel_geaendert"]
    herkunft = json.loads((tmp_path / "text.herkunft.json").read_text(encoding="utf-8"))
    assert herkunft["quelle"]["sha256"] == hashlib.sha256(q.read_bytes()).hexdigest()


@mit_bibliothek
def test_ollama_abbild_ohne_auszug_schreibt_nichts(tmp_path: Path) -> None:
    ziel = tmp_path / "uds7"
    with pytest.raises((BauartFehler, Uds7ModellFehler), match="Bildtensoren im Sprach-Kopf"):
        konverter.konvertieren(_ollama_probe(tmp_path), ziel, faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
    assert not ziel.exists() or not any(ziel.iterdir())


@mit_bibliothek
def test_auszug_dann_konvertieren_rundreise_rueckweg(tmp_path: Path) -> None:
    text = tmp_path / "text.gguf"
    auszug.nur_text(_ollama_probe(tmp_path), text, ergaenzen={SCHL: [6, 5, 5]}, ergaenzen_quelle=QUELLE)
    ziel = tmp_path / "uds7"
    beleg = konverter.konvertieren(text, ziel, faeden=1, quantisiert=True, pruefakte=False, max_datei=1 << 20)
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["familie"] == "qwen3vl"
    with A.Uds7Modell(ziel) as m:
        assert m.manifest["bauart"]["rechenwege"] == ["ggml"] and m.manifest["bauart"]["lader"] is False
    zurueck = tmp_path / "zurueck.gguf"
    rueckweg.gguf_aus_uds7(ziel, zurueck)
    assert zurueck.read_bytes() == text.read_bytes()
    with pytest.raises(BauartFehler, match="nur über den Rechenweg ggml"):
        lader.laden(ziel, tempo={"rechenweg": "eigen"})
