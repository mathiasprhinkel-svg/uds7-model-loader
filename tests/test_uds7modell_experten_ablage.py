"""C2: Konverterregel für Expertentensoren (`*_exps.weight`, GGUF mit Experten als
ganze Tensoren wie qwen4) -- je eigenes Archiv, Urteil gepackt/roh nach Profil gchunk (Größengewinn gegen Leseverlust je Fehlgriff);
roh heißt zusammenhängend im Datei-Abbild, jeder Experte an seiner Grenze. Dazu die Wahl der Quelle der Fehlgriffe im ggml-Weg
(`ggml.moe_quelle`: abbild = Bit 5, gepinnt = Bit 4 als Rückfall C1) und mit Karte der Vergleich beider Wege (gleiche IDs)."""
from __future__ import annotations

import ctypes as c
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import ggml, konverter, nativ, quellen
from uds7modell.fehler import Uds7ModellFehler

torch.set_num_threads(1)


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")
#: Kartentest auf einem echten Modell, das mit der Regel konvertiert ist (Expertentensoren roh): UDS7_GGML_TEST_EXPERTEN_ROH
HOST_VARS = ("UDS7_GGML_HOST", "UDS7_GGML_LLAMA", "UDS7_GGML_TEST_EXPERTEN_ROH")
mit_host = pytest.mark.skipif(not all(os.environ.get(v) for v in HOST_VARS) or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                              reason=f"Host-Test braucht {', '.join(HOST_VARS)} und eine Karte")


def test_gchunk_urteil_wie_rentabilitaet() -> None:
    faelle = [(2.32, 214.4), (2.39, 308.9), (10.0, 5.0), (0.0, 0.0), (1.0, -3.0)]
    for g, lv in faelle:
        u = konverter.gchunk_urteil(g, lv)
        assert u["rand_pp"] == round(g - lv, 3) and u["rentabel"] == (g - lv > 0)
    try:   # Gleichheit mit der Kernregel, wenn der Kern im Pfad liegt (das Modul läuft auch ohne ihn)
        from zenith.udisco import rentabilitaet
    except ImportError:
        return
    for g, lv in faelle:
        k = rentabilitaet.abwaegen(g, None, lv, zeit_gewicht=0.0, lese_gewicht=1.0)
        u = konverter.gchunk_urteil(g, lv)
        assert {x: u[x] for x in k} == k


def test_experten_ablage_urteil() -> None:
    langsam = {"gepackt_s": 6e-4, "roh_s": 2e-4}
    u = konverter.experten_ablage_urteil(1000, 976, langsam, 4)
    assert u["art"] == "roh_zusammenhaengend" and u["gewinn_pct"] == 2.4 and u["leseverlust_pct"] == 200.0
    assert u["experte_bytes"] == 250 and u["experten"] == 4 and not u["urteil"]["rentabel"]
    schnell = {"gepackt_s": 1e-4, "roh_s": 1e-4}
    assert konverter.experten_ablage_urteil(1000, 500, schnell, 4)["art"] == "gepackt"
    assert konverter.ist_expertentensor("blk.3.ffn_down_exps.weight")
    assert not konverter.ist_expertentensor("blk.3.ffn_down_shexp.weight") and not konverter.ist_expertentensor("token_embd.weight")


@mit_bibliothek
def test_bereich_lesen_und_fehlgriff_zeiten(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    roh = rng.integers(0, 16, size=8 * 300_000, dtype=np.uint8)   # 8 Experten zu 300.000 B, über Chunkgrenzen
    pfad = tmp_path / "e.uds7"
    nativ.packen({"t/x": roh}, pfad)
    with nativ.Archiv(pfad) as a:
        ziel = np.empty(300_000, dtype=np.uint8)
        for j in (0, 3, 7):
            n = a.bereich_lesen_in("t/x", j * 300_000, ziel)
            assert n >= 1 and np.array_equal(ziel, roh[j * 300_000:(j + 1) * 300_000])
        with pytest.raises(nativ.NativFehler):
            a.bereich_lesen_in("t/x", 8 * 300_000 - 10, ziel)
    z = konverter.fehlgriff_zeiten(pfad, "t/x", roh, 8, proben=4, wiederholungen=1)
    assert z["proben"] == 4 and z["experte_bytes"] == 300_000 and z["gepackt_s"] > 0 and z["roh_s"] > 0
    assert z["chunks_je_fehlgriff"] >= 1


def _lage(archiv: Path, mitglied: str) -> list[tuple[int, int, int, int]]:
    a = nativ.Archiv(archiv)
    try:
        felder = (c.c_uint64 * 4)()
        aus = []
        for i in range(a.chunks(mitglied)):
            assert int(a._lib.udisco_uds7_chunks_gespeichert_info(a.handle(), a.datei(mitglied), i, felder)) == 0
            aus.append(tuple(int(x) for x in felder))
        return aus
    finally:
        a.close()


@pytest.fixture(scope="module")
def modelle(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Probe-GGUF mit Experten als ganze Tensoren (Bauart ohne Expertenregel, wie qwen4exp), zweimal konvertiert: mit gemessenem
    Urteil (Probe: Zeiten so, dass roh gewinnt) und mit Zeiten, bei denen gepackt gewinnt (Leseverlust −90 %)."""
    if GRUND is not None:
        pytest.skip(GRUND)
    basis = tmp_path_factory.mktemp("experten-ablage")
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
    aus = {}
    for name, zeiten in (("roh", {"gepackt_s": 3e-4, "roh_s": 1e-4}), ("gepackt", {"gepackt_s": 1e-5, "roh_s": 1e-4})):
        mp = pytest.MonkeyPatch()
        mp.setattr(konverter.bauarten, "holen", lambda familie: None)   # keine Expertenregel: Experten als ganze Tensoren
        echt = konverter.fehlgriff_zeiten

        def zeiten_fest(*args, _z=zeiten, _echt=echt, **kw):   # echte Messung (prüft die Bytes), Urteil mit festen Zeiten
            return {**_echt(*args, proben=2, wiederholungen=1), **_z}
        mp.setattr(konverter, "fehlgriff_zeiten", zeiten_fest)
        try:
            erg = konverter.konvertieren(gguf, basis / f"{name}-uds7", faeden=1, quantisiert=True, begleit_aus=hf, pruefakte=False)
        finally:
            mp.undo()
        assert erg["rundreise"]["bitgleich"]
        aus[name] = basis / f"{name}-uds7"
    return aus


@mit_bibliothek
def test_expertentensoren_roh_an_expertengrenzen(modelle: dict) -> None:
    with A.Uds7Modell(modelle["roh"]) as m:
        exps = [e for e in m.manifest["tensoren"] if konverter.ist_expertentensor(e["name"])]
        assert exps
        for e in exps:
            ab = e["ablage"]
            assert ab["art"] == "roh_zusammenhaengend" and ab["urteil"]["entschieden_durch"] == "groesse_lesezeit"
            assert ab["experten"] == e["form"][0] and ab["experte_bytes"] * ab["experten"] == e["bytes"]
            assert sum(1 for x in m.manifest["tensoren"] if x["archiv"] == e["archiv"]) == 1
            teile = _lage(m.ordner / e["archiv"], e["mitglied"])
            assert all(art == 0 and r == g for r, g, _, art in teile)
            pos = teile[0][2]
            for r, _, lage, _ in teile:
                assert lage == pos
                pos += r
            with (m.ordner / e["archiv"]).open("rb") as f:   # Experte j liegt bei Versatz j * Bytes je Experte, bitgleich
                f.seek(teile[0][2])
                daten = f.read(e["bytes"])
            assert hashlib.sha256(daten).hexdigest() == e["sha256"]
        assert ggml.moe_quelle(None, m.manifest["tensoren"], 10**6) == ("gepinnt", [])   # Vorgabe C1 (C2a verworfen)
        assert ggml.moe_quelle("abbild", m.manifest["tensoren"], 10**6) == ("abbild", [])


@mit_bibliothek
def test_expertentensoren_gepackt_wenn_rentabel(modelle: dict) -> None:
    with A.Uds7Modell(modelle["gepackt"]) as m:
        exps = [e for e in m.manifest["tensoren"] if konverter.ist_expertentensor(e["name"])]
        assert exps and all(e["ablage"]["art"] == "gepackt" and "bytes_archiv_roh" not in e["ablage"] for e in exps)
        assert ggml.moe_quelle(None, m.manifest["tensoren"], 10**6)[0] == "gepinnt"
        with pytest.raises(Uds7ModellFehler, match="nicht roh"):
            ggml.moe_quelle("abbild", m.manifest["tensoren"], 10**6)


def test_moe_quelle_wahl() -> None:
    roh = {"art": "roh_zusammenhaengend"}
    t = [{"name": "blk.0.ffn_up_exps.weight", "ablage": roh}, {"name": "blk.1.ffn_up_exps.weight", "ablage": {"art": "gepackt"}},
         {"name": "token_embd.weight", "ablage": roh}, {"name": "blk.1.attn_q.weight"}]
    assert ggml.moe_quelle("abbild", t, 1) == ("abbild", [])                  # nur Schicht 0 im RAM, roh
    assert ggml.moe_quelle(None, t, 1) == ("gepinnt", [])                     # Vorgabe C1, auch wenn roh
    assert ggml.moe_quelle(None, t, 2) == ("gepinnt", ["blk.1.ffn_up_exps.weight"])
    assert ggml.moe_quelle("gepinnt", t, 1) == ("gepinnt", [])                # Rückfall C1 ausdrücklich
    assert ggml.moe_quelle(None, [], 4) == ("gepinnt", [])
    for falsch in ("ram", 1, True):
        with pytest.raises(Uds7ModellFehler, match="ggml_moe_quelle"):
            ggml.moe_quelle(falsch, t, 1)
    with pytest.raises(Uds7ModellFehler, match="keine Expertentensoren"):
        ggml.moe_quelle("abbild", [], 4)
    assert ggml.HOST_FASSUNG == 19
    assert ggml.moe_quelle("ring", t, 1) == ("ring", []) and ggml.moe_quelle("ring_direkt", t, 1) == ("ring_direkt", [])
    with pytest.raises(Uds7ModellFehler, match="ggml_moe_quelle ring: 1"):
        ggml.moe_quelle("ring", t, 2)
    assert ggml.MOE_SCHALTER == {"abbild": 32, "gepinnt": 16, "ring": 64, "ring_direkt": 192}


def test_quellen_host_und_patch() -> None:
    """Host Fassung 12 (Bit 5 u7g_abbild_gepinnt, Bit 6 u7g_ring) und die siebte und achte Patchstelle stehen in den Quellen."""
    nat = Path(__file__).resolve().parents[1] / "nativ_ggml"
    cpp = (nat / "uds7_ggml.cpp").read_text(encoding="utf-8")
    assert "u7g_fassung() { return 19; }" in cpp and "U7G_EXPORT int u7g_leser_zaehler" in cpp and "U7G_EXPORT int u7g_abbild_gepinnt" in cpp and "U7G_EXPORT int u7g_ring" in cpp
    assert "ggml_backend_register_host_buffer" in cpp and "Schalter Bit 4 und Bit 5 schließen sich aus" in cpp
    patch = (nat / "patches" / "llama-b13146-init-from-user-optional.patch").read_text(encoding="utf-8")
    assert "u7g (patch point 7)" in patch and "ggml_backend_buffer_is_host(w->buffer)" in patch
    fill = (nat / "patches" / "ggml-b13146-cache-fill-registriert.patch").read_text(encoding="utf-8")
    assert "ggml_cuda_internal_cache_fill_device" in fill
    readme = (nat / "patches" / "README.md").read_text(encoding="utf-8")
    assert readme.count("siebte Stelle") == 2 and "achte Stelle" in readme
    assert "llama_model_add_user_mapping(struct llama_model" in patch and "if (!m.pin) {" in patch
    assert "LLAMA_MOE_CACHE_READER_BUFFERED" in patch
    assert "llama_moe_cache_get_reader_stats" in patch and "LLAMA_MOE_CACHE_READER_PIECE_KIB" in patch and "neunte Stelle" in readme
    z = ggml.leser_zaehler_lesen([3, 7, 1 << 20, 2_500_000, 0, 9_000_000, 40, 12_000_000, 8, 32, 2 << 20])
    assert z["warten_lesen_ms"] == 2.5 and z["host_suche_ms"] == 12.0 and z["stueck_bytes"] == 2 << 20 and z["faeden"] == 8


@mit_host
@mit_bibliothek
def test_host_abbild_gegen_gepinnt_gleiche_ids() -> None:
    """Cache 1024 MiB: Fehlgriffe aus dem an Ort und Stelle gepinnten Datei-Abbild (Bit 5) und der Rückfall C1 (Bit 4) liefern dieselben
    gierigen IDs (beide mit Suche im Graphen); der Ringweg (Bit 6, Suche des Hosts) liefert dieselben IDs und Zähler wie C1 mit
    LLAMA_MOE_CACHE_IN_GRAPH=0. Suche im Graphen und Suche des Hosts ersetzen bei kleinem Cache anders (Fenster 25/26, 11.12.2026: ab
    Index 10 andere IDs, ring = gepinnt ohne Graphensuche, Zähler gleich). Vorwärmen aus: sonst zählt beim Ringweg dessen Vorgabe
    (512 Token seit 15.12.2026) mit. Im Kindprozess."""
    import subprocess
    import sys

    prog = (
        "import json, os, sys; from uds7modell import ggml\n"
        "aus = []\n"
        "for quelle in ('abbild', 'gepinnt', 'gepinnt_host', 'ring'):\n"
        "    os.environ['LLAMA_MOE_CACHE_IN_GRAPH'] = '0' if quelle == 'gepinnt_host' else '1'\n"
        "    quelle = 'gepinnt' if quelle == 'gepinnt_host' else quelle\n"
        "    t = {'ggml_ctx': 256, 'ggml_moe_cache': 1024, 'ggml_moe_quelle': quelle, 'ggml_moe_vorwaermen': 'aus'}\n"
        "    g = ggml.laden(sys.argv[1], geraet='cuda:0', tempo=t)\n"
        "    try:\n"
        "        e = g.erzeugen([1, 5, 9, 17, 33], optionen={'num_ctx': 256, 'num_predict': 12, 'temperature': 0})\n"
        "        aus.append([e['ids'], g.tempo['moe_cache'], g.moe_cache_zaehler()])\n"
        "    finally:\n"
        "        g.close()\n"
        "print(json.dumps(aus))\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, os.environ["UDS7_GGML_TEST_EXPERTEN_ROH"]], capture_output=True,
                       text=True, encoding="utf-8", timeout=900, check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert r.returncode == 0, r.stderr[-3000:]
    (ids_a, mc_a, z_a), (ids_g, mc_g, z_g), (ids_h, _, z_h), (ids_r, mc_r, z_r) = json.loads(r.stdout.strip().splitlines()[-1])
    assert mc_a["quelle"] == "abbild" and mc_a["experten_abbild"] and mc_a["abbild_gepinnt_tensoren"] > 0
    assert mc_g["quelle"] == "gepinnt" and mc_g["experten_gepinnt"] and mc_g["abbild_gepinnt_bytes"] == 0
    assert z_a["klein"]["fehlgriffe"] > 0 and z_g["klein"]["fehlgriffe"] > 0
    assert mc_r["quelle"] == "ring" and mc_r["ring"] and mc_r["ring_tensoren"] > 0 and mc_r["ring_archive"] > 0
    assert mc_r["abbild_gepinnt_bytes"] == 0 and z_r["klein"]["fehlgriffe"] > 0
    assert z_r["leser"]["aufrufe"] > 0 and z_r["leser"]["stuecke"] > 0 and z_r["leser"]["faeden"] == 8 and z_r["leser"]["host_suchen"] > 0
    assert z_g["leser"]["aufrufe"] == 0 and z_g["leser"]["faeden"] == 0
    assert ids_a == ids_g and len(ids_a) > 0
    assert ids_r == ids_h and z_r["klein"] == z_h["klein"] and len(ids_r) > 0
