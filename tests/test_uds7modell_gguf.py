"""Tests der quantisierten GGUF-Quellen: Entpackung der Blocktypen, Konvertierung mit unveränderten Blöcken, Laden mit der
GGUF-Abbildung der Bauart (Normen, V-Köpfe, ssm_a, Formen), Gegenprobe direkt aus der GGUF und gegen die BF16-Fassung.

Nur CPU, kleine Probemodelle aus `uds7modell_klein`; die Gegenprobe gegen ggml läuft nur, wenn die ggml-Bibliothek aus
llama_cpp_python lokal liegt (sonst übersprungen, die festen SHA-256 der Entpackung prüfen trotzdem)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import konverter, lader, nativ, quanten, quellen
from uds7modell.bauarten import qwen35moe
from uds7modell.fehler import QuellFehler, Uds7ModellFehler

torch.set_num_threads(1)


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")

#: SHA-256 der Entpackung (float32, little endian) von 64 Zufallsblöcken je Typ (Saat 7, d gültig); erzeugt am 10.12.2026 und dabei
#: bitgleich zu ggml 0.20.0 (llama_cpp_python 0.3.35, dequantize_row_*) gefunden
ENTPACKT_SHA = {"Q8_0": "5a6e2b5d3ac9579caab18ae67b227f9812d197c90384e06288040a536998dd77",
                "Q6_K": "fd188e82e2630c63af1919d7b9e2555e8f893308733696073112b750a058c422",
                "IQ3_XXS": "033cd3ca2daa8ae7cd1fe0f1d3c952f68e56a941a712f0f8164e9f9c180faa03",
                "IQ3_S": "f848a793ff731934e845de4d15a021d6db84d67df062cfe01dffce04e82cebf4",
                "IQ4_XS": "468cbf6b2dc3d9b0614c4b4a453cb79e50424f4e80929dd4d354c5f6542ce53e",
                # 12.12.2026 (qwen3.8:27b Q4_K_M), ebenfalls bitgleich zu dequantize_row_q4_K derselben Bibliothek
                "Q4_K": "67426f0e31986e9c87e7ce48c1d6053d551ec0bc03ddf78c3e6e5392cf1d9fd8"}
D_LAGE = {"Q8_0": 0, "Q6_K": 208, "IQ3_XXS": 0, "IQ3_S": 0, "IQ4_XS": 0, "Q4_K": 0}
#: zweiter fp16-Wert je Block (Q4_K: dmin hinter d), sonst wären Zufallsbits NaN oder unendlich
DMIN_LAGE = {"Q4_K": 2}


def zufallsbloecke(typ: str, n: int = 64, saat: int = 7) -> np.ndarray:
    _, _, bb = quanten.NACH_NAME[typ]
    rng = np.random.default_rng(saat)
    b = rng.integers(0, 256, size=(n, bb), dtype=np.uint8)
    d = (rng.random(n) * 0.05 + 0.001).astype(np.float16).view(np.uint8).reshape(n, 2)
    b[:, D_LAGE[typ]:D_LAGE[typ] + 2] = d
    if typ in DMIN_LAGE:
        b[:, DMIN_LAGE[typ]:DMIN_LAGE[typ] + 2] = (rng.random(n) * 0.05 + 0.001).astype(np.float16).view(np.uint8).reshape(n, 2)
    return b.reshape(-1)


def _ggml() -> ctypes.CDLL | None:
    try:
        import llama_cpp
    except ImportError:
        return None
    d = Path(llama_cpp.__file__).parent / "lib"
    dll = d / ("ggml-base.dll" if os.name == "nt" else "libggml-base.so")
    if not dll.is_file():
        return None
    if os.name == "nt":
        os.add_dll_directory(str(d))
    return ctypes.CDLL(str(dll))


# --- Entpackung -------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("typ", sorted(quanten.ENTPACKBAR))
def test_entpacken_numpy_torch_bitgleich_und_fest(typ: str) -> None:
    roh = zufallsbloecke(typ)
    _, w, _ = quanten.NACH_NAME[typ]
    y = quanten.entpacken_np(typ, roh)
    assert y.dtype == np.float32 and y.size == 64 * w and np.isfinite(y).all()
    t = quanten.entpacken_torch(typ, torch.from_numpy(roh.copy()), (64 * w,)).numpy()
    assert np.array_equal(t.view(np.uint32), y.view(np.uint32))
    t2 = quanten.entpacken_torch(typ, torch.from_numpy(roh.copy()), (64, w), bloecke_je_teil=5).reshape(-1).numpy()
    assert np.array_equal(t2.view(np.uint32), y.view(np.uint32))
    assert hashlib.sha256(y.astype("<f4").tobytes()).hexdigest() == ENTPACKT_SHA[typ]
    lib = _ggml()
    if lib is not None:
        f = getattr(lib, f"dequantize_row_{typ.lower().replace('_k', '_K')}")
        f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64], None
        g = np.empty(64 * w, dtype=np.float32)
        f(roh.ctypes.data, g.ctypes.data, 64 * w)
        assert np.array_equal(g.view(np.uint32), y.view(np.uint32)), f"{typ}: nicht bitgleich zu ggml"


def test_tabellen_und_groessen() -> None:
    assert quanten.IQ3XXS_GRID.size == 256 and quanten.IQ3S_GRID.size == 512 and quanten.KSIGNS_IQ2XS.size == 128
    assert all(((k >> 7) & 1) == (i.bit_count() & 1) and (k & 127) == i for i, k in enumerate(quanten.KSIGNS_IQ2XS))
    assert quanten.bytes_fuer("IQ3_XXS", 512 * 2048) == 401408 and quanten.bytes_fuer("Q8_0", 64) == 68
    with pytest.raises(ValueError, match="Vielfaches"):
        quanten.bytes_fuer("Q6_K", 100)
    with pytest.raises(ValueError, match="keine Entpackung"):
        quanten.entpacken_np("Q2_K", np.zeros(84, dtype=np.uint8))


def test_q8_0_quantisierer_der_tests_rundweg() -> None:
    x = np.random.default_rng(1).standard_normal(256).astype(np.float32)
    y = quanten.entpacken_np("Q8_0", K.q8_0(x))
    assert np.abs(y - x).max() <= np.abs(x).max() / 127 and np.corrcoef(x, y)[0, 1] > 0.9999


# --- Bauart: Umrechnungen ---------------------------------------------------------------------------------------------------------


def test_v_koepfe_hin_und_zurueck() -> None:
    tc = K.text_konfiguration()
    nk, nv, dv = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_value_head_dim"]
    hf = torch.arange(nv * dv * 3, dtype=torch.float32).reshape(nv * dv, 3)
    gguf_kopf = [(i % nk) * (nv // nk) + i // nk for i in range(nv)]
    gguf = hf.reshape(nv, dv, 3)[gguf_kopf].reshape(nv * dv, 3)
    assert not torch.equal(gguf, hf)
    assert torch.equal(qwen35moe.gguf_umrechnen("v_zeilen", gguf, tc), hf)
    with pytest.raises(qwen35moe.BauartFehler, match="unbekannt"):
        qwen35moe.gguf_umrechnen("v_quer", gguf, tc)


# --- Konvertieren und Laden -------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """BF16-Probequelle (Breiten 32 für Q8_0) und daraus eine Q8_0-GGUF wie llama.cpp sie schreibt."""
    basis = tmp_path_factory.mktemp("gguf")
    hf = K.bauen(basis / "probe-moe", moe=32, geteilt=32)
    tc = json.loads((hf / "config.json").read_text(encoding="utf-8"))["text_config"]
    q = quellen.oeffnen(hf)
    w = {n: torch.from_numpy(np.array(q.bits(n)).view(np.int16)).view(torch.bfloat16) if q.tensoren[n].dtype == "BF16"
         else torch.from_numpy(np.array(q.array(n))) for n in q.tensoren}
    q.close()
    tj = json.loads((hf / "tokenizer.json").read_text(encoding="utf-8"))
    nach_id = {i: s for s, i in tj["model"]["vocab"].items()} | {e["id"]: e["content"] for e in tj["added_tokens"]}
    tokens = [nach_id.get(i, f"[PAD{i}]") for i in range(tc["vocab_size"])]
    gguf = K.gguf_aus_gewichte(basis / "probe-q8.gguf", tc, w, tokens=tokens)
    return {"basis": basis, "hf": hf, "gguf": gguf, "tc": tc}


@mit_bibliothek
def test_gguf_quantisiert_konvertieren_laden_und_gegenproben(probe: dict) -> None:
    ziel = probe["basis"] / "probe-q8-uds7"
    with pytest.raises(QuellFehler, match="quantisiert"):
        konverter.konvertieren(probe["gguf"], probe["basis"] / "abgelehnt", faeden=1)
    beleg = konverter.konvertieren(probe["gguf"], ziel, faeden=1, quantisiert=True, begleit_aus=probe["hf"])
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["familie"] == "qwen35moe"
    with A.Uds7Modell(ziel) as m:
        mf = m.manifest
        assert mf["quantisierung"] == "GGUF-Blöcke Q8_0 (unverändert)" and mf["kennzeichen"] == A.KENNZEICHEN_GGUF
        assert mf["experten"]["regel"] == "gguf_getrennt" and mf["begleit_pruefung"]["merges_gleich"]
        assert mf["begleit_pruefung"]["nur_in_gguf"] == probe["tc"]["vocab_size"] - 259
        abl = m.ablage(0)
        assert abl.dtypes == ["Q8_0"] * 3 and abl.roh_bytes == [quanten.bytes_fuer("Q8_0", 32 * 64)] * 3
        with pytest.raises(Uds7ModellFehler, match="Kartensummen"):
            abl.kartensummen(0)
        assert mf["zaehlung"]["parameter_aktiv"] < mf["zaehlung"]["parameter"]
    assert konverter.rundreise_pruefen(ziel, probe["gguf"])["gegen_quelle"]
    ids = [5, 77, 200, 3, 41, 9]
    g = lader.laden(ziel, tempo={"lese_faeden": 1})
    try:
        a = g.netz.vorwaerts(ids, alle=True)
        assert g.pager.quantisiert and g.pager.experte_bytes == 3 * quanten.bytes_fuer("Q8_0", 32 * 64)
        antwort = g.antworten([{"role": "user", "content": "Hallo"}], optionen={"num_predict": 4})
        assert antwort["tokens_prompt"] > 0
    finally:
        g.close()
    q = lader.quell_gewichte(probe["gguf"])
    b = qwen35moe.Modell(q, geraet="cpu").vorwaerts(ids, alle=True)
    q.quelle.close()
    assert torch.equal(a, b), "UDS7 und GGUF direkt nicht bitgleich"
    h = lader.QuellGewichte(probe["hf"])
    c = qwen35moe.Modell(h, geraet="cpu").vorwaerts(ids, alle=True)
    h.quelle.close()
    rel = float((a - c).norm() / c.norm())
    assert rel < 0.05, f"GGUF-Q8_0 weicht von BF16 um {rel:.3f} ab (Abbildung oder Umrechnung falsch?)"
    assert float((a.argmax(-1) == c.argmax(-1)).float().mean()) >= 0.8


@mit_bibliothek
def test_falsche_v_reihenfolge_faellt_auf(probe: dict, tmp_path: Path) -> None:
    """Negativprobe: ohne Umsortierung der V-Köpfe weicht das Ergebnis deutlich von BF16 ab."""
    q = lader.quell_gewichte(probe["gguf"])
    alt = dict(q.abbildung)
    q.abbildung = {k: (g, " ".join(s for s in u.split() if not s.startswith("v_"))) for k, (g, u) in alt.items()}
    ids = [5, 77, 200, 3, 41, 9]
    falsch = qwen35moe.Modell(q, geraet="cpu").vorwaerts(ids, alle=True)
    q.abbildung = alt
    richtig = qwen35moe.Modell(q, geraet="cpu").vorwaerts(ids, alle=True)
    q.quelle.close()
    h = lader.QuellGewichte(probe["hf"])
    c = qwen35moe.Modell(h, geraet="cpu").vorwaerts(ids, alle=True)
    h.quelle.close()
    assert float((falsch - c).norm() / c.norm()) > 3 * float((richtig - c).norm() / c.norm())


@mit_bibliothek
def test_kartenweg_und_begleitdateien_werden_geprueft(probe: dict, tmp_path: Path) -> None:
    ziel = tmp_path / "q"
    konverter.konvertieren(probe["gguf"], ziel, faeden=1, quantisiert=True, begleit_aus=probe["hf"], pruefakte=False)
    with pytest.raises(Uds7ModellFehler, match="nur BF16"):
        lader.laden(ziel, tempo={"kartenweg": "nachbildung"})
    falsch = tmp_path / "falsch"
    falsch.mkdir()
    tj = json.loads((probe["hf"] / "tokenizer.json").read_text(encoding="utf-8"))
    tj["added_tokens"][0]["content"] = "<|anders|>"
    (falsch / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    with pytest.raises(Uds7ModellFehler, match="Vokabel"):
        konverter.konvertieren(probe["gguf"], tmp_path / "f", faeden=1, quantisiert=True, begleit_aus=falsch, pruefakte=False)
    with pytest.raises(Uds7ModellFehler, match="nur für GGUF"):
        konverter.konvertieren(probe["hf"], tmp_path / "s", faeden=1, begleit_aus=probe["hf"], pruefakte=False)


@pytest.mark.parametrize("typ", sorted(n for n, _, _ in quanten.NUR_BLOECKE.values()))
def test_nur_bloecke_groesse_und_keine_entpackung(typ):
    """Blocktypen nur für den Rechenweg ggml (qwen4 Q4_K_M): Größe bekannt, Entpackung abgelehnt."""
    _, w, bb = quanten.NACH_NAME[typ]
    assert quanten.ist_quantisiert(typ) and typ not in quanten.ENTPACKBAR
    assert quanten.bytes_fuer(typ, 2 * w) == 2 * bb
    with pytest.raises(ValueError, match="keine Entpackung"):
        quanten.entpacken_np(typ, np.zeros(bb, dtype=np.uint8))
