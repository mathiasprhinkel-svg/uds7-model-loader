"""Tests des Moduls uds7modell: Konverter, Format, Lader, Pager, Kartenweg-Nachbildung, Befehlszeile, Benchmark.

Nur CPU (CUDA_VISIBLE_DEVICES=-1, ein torch-Faden), kleine Probemodelle aus `uds7modell_klein`, keine Downloads. Die native
UDiSCo-Bibliothek wird wie im Betrieb gesucht (UDISCO_LIB, ZENITH_UDISCO_DLL, Orte des Werkzeugs); fehlt sie, werden die Tests
mit Grund übersprungen -- bis auf den Test der Fehlermeldung selbst."""
from __future__ import annotations

import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import benchmark, cli, konverter, lader, nativ, quellen
from uds7modell.bauarten import qwen35moe
from uds7modell.fehler import BauartFehler, QuellFehler, Uds7ModellFehler

torch.set_num_threads(1)


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")


@pytest.fixture(scope="module")
def quelle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return K.bauen(tmp_path_factory.mktemp("q") / "probe-moe")


@pytest.fixture(scope="module")
def modell(quelle: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    if GRUND is not None:
        pytest.skip(GRUND)
    ziel = tmp_path_factory.mktemp("m") / "probe-moe-uds7"
    beleg = konverter.konvertieren(quelle, ziel, faeden=1)
    return ziel, beleg


# --- Konverter und Format ----------------------------------------------------------------------------------------------------------


@mit_bibliothek
def test_konvertieren_bitgleich_mit_rundreise_pruefakte_und_beleg(modell: tuple[Path, dict], quelle: Path) -> None:
    ziel, beleg = modell
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["rundreise"]["gegen_quelle"]
    assert beleg["name"] == "probe-moe-uds7"
    assert set(beleg["pruefakten"]) == {A.KERN, "tensoren-000.uds7", *(f"pager-schicht-{s:02d}.uds7" for s in range(4))}
    assert all(u.startswith("PASS") for u in beleg["pruefakten"].values())
    assert konverter.beleg_lesen(ziel)["urteil"] == "PASS"
    with A.Uds7Modell(ziel) as m:
        assert m.manifest["quantisierung"] == "BF16" and m.manifest["format"] == A.FORMAT
        assert m.manifest["lizenz"] == "apache-2.0" and m.manifest["teil"] is None
        assert m.schichten_mit_experten() == [0, 1, 2, 3]
        q = quellen.oeffnen(quelle)
        for e in m.manifest["tensoren"]:                       # SHA-256 je Tensor gegen die Quelle
            assert e["sha256"] == A.sha(np.ascontiguousarray(q.roh(e["name"])))
        abl = m.ablage(2)
        gu = q.bits("model.language_model.layers.2.mlp.experts.gate_up_proj")
        dn = q.bits("model.language_model.layers.2.mlp.experts.down_proj")
        g, u, d = abl.experte(5)
        assert np.array_equal(g, gu[5, :24]) and np.array_equal(u, gu[5, 24:]) and np.array_equal(d, dn[5])
        q.close()
        z = m.manifest["zaehlung"]
        assert z["parameter"] == sum(int(np.prod(e.form)) for e in quellen.oeffnen(quelle).tensoren.values())
        assert z["parameter_aktiv"] < z["parameter"] == z["parameter_gerechnet"] and z["parameter_nur_abgelegt"] == 0
    assert konverter.rundreise_pruefen(ziel, quelle)["bitgleich"]


def test_zaehlung_trennt_gerechnete_von_nur_abgelegten_tensoren(quelle: Path) -> None:
    """Bild- und MTP-Tensoren zählen zu `parameter`, nicht zu `parameter_aktiv` (Kopfprobe 09.12.2026 an qwen3.6-35b-a3b)."""
    q = quellen.oeffnen(quelle)
    try:
        regel = qwen35moe.experten_regel(q.konfiguration, q.tensoren)
        exp = {v[r] for v in regel.values() for r in ("gate_up", "down")}
        tensoren = {**q.tensoren, "mtp.fc.weight": quellen.TensorEintrag("mtp.fc.weight", "BF16", (4, 6), "x", 48),
                    "model.visual.patch.weight": quellen.TensorEintrag("model.visual.patch.weight", "BF16", (2, 3), "x", 12)}
        stub = SimpleNamespace(tensoren=tensoren, konfiguration=q.konfiguration)
        rest = [n for n in tensoren if n not in exp]
        z, ohne = konverter._zaehlung(stub, rest, regel, qwen35moe), konverter._zaehlung(stub, rest, regel)
    finally:
        q.close()
    assert z["parameter_nur_abgelegt"] == 30 and z["parameter_gerechnet"] + 30 == z["parameter"] == ohne["parameter"]
    assert ohne["parameter_aktiv"] - z["parameter_aktiv"] == 30 and "Bild- und MTP-Teil nicht" in z["aktiv_regel"]


@mit_bibliothek
def test_profil_lesezeit_waehlt_das_exponentenfenster(tmp_path: Path) -> None:
    werte = (torch.randn(300_000) * 0.02).to(torch.bfloat16)
    ziel = tmp_path / "probe.uds7"
    nativ.packen({"w": K.bits(werte)}, ziel)
    with nativ.Archiv(ziel) as a:
        assert "exponentenfenster" in a.arten("w")
        assert a.gespeichert("w") < werte.numel() * 2
        assert np.array_equal(np.frombuffer(a.lesen("w"), dtype=np.uint16), K.bits(werte))
    assert nativ.pruefakte(ziel)["verdict"] == "PASS"


@mit_bibliothek
def test_beschaedigtes_archiv_wird_erkannt(modell: tuple[Path, dict], tmp_path: Path) -> None:
    kopie = tmp_path / "kaputt-uds7"
    shutil.copytree(modell[0], kopie)
    pfad = kopie / "pager-schicht-01.uds7"
    roh = bytearray(pfad.read_bytes())
    roh[len(roh) // 2] ^= 0x40
    pfad.write_bytes(bytes(roh))
    with pytest.raises(Uds7ModellFehler, match="SHA-256"):
        konverter.rundreise_pruefen(kopie)


@mit_bibliothek
def test_falsche_pruefsumme_der_quelle_bricht_vor_dem_schreiben_ab(quelle: Path, tmp_path: Path) -> None:
    q = tmp_path / "q"
    shutil.copytree(quelle, q)
    dateien = {p.name: {"bytes": p.stat().st_size, "sha256": A.datei_sha256(p)} for p in q.iterdir()}
    dateien["model-00001-of-00002.safetensors"]["sha256"] = "0" * 64
    (tmp_path / "q.pruefsummen.json").write_text(json.dumps({"repo": "probe/moe", "revision": "abc", "lizenz": "apache-2.0",
                                                             "dateien": dateien}), encoding="utf-8")
    with pytest.raises(Uds7ModellFehler, match="SHA-256"):
        konverter.konvertieren(q, tmp_path / "ziel", faeden=1)
    assert not (tmp_path / "ziel").exists()
    with pytest.raises(Uds7ModellFehler, match="widerspricht"):
        konverter.konvertieren(q, tmp_path / "ziel", lizenz="mit", faeden=1)


@mit_bibliothek
def test_pruefsummenliste_richtig_traegt_herkunft_ein(quelle: Path, tmp_path: Path) -> None:
    q = tmp_path / "q"
    shutil.copytree(quelle, q)
    dateien = {p.name: {"bytes": p.stat().st_size, "sha256": A.datei_sha256(p)} for p in q.iterdir()}
    (tmp_path / "q.pruefsummen.json").write_text(json.dumps({"repo": "probe/moe", "revision": "abc", "lizenz": "apache-2.0",
                                                             "dateien": dateien}), encoding="utf-8")
    beleg = konverter.konvertieren(q, tmp_path / "ziel", name="Probe MoE", schichten=[1], pruefakte=False, faeden=1)
    assert beleg["name"] == "probe-moe-uds7" and beleg["quelle"]["geprueft_gegen_liste"]
    assert beleg["quelle"]["repo"] == "probe/moe" and beleg["teil"]["schichten"] == [1]
    with pytest.raises(Uds7ModellFehler, match="Teilkonvertierung"):
        lader.laden(tmp_path / "ziel")


@mit_bibliothek
def test_quelle_ohne_lizenz_oder_tokenizer_und_ziele_werden_abgelehnt(quelle: Path, modell: tuple[Path, dict], tmp_path: Path) -> None:
    ohne_lizenz = K.bauen(tmp_path / "ohne-lizenz", lizenz=None)
    with pytest.raises(Uds7ModellFehler, match="Lizenz"):
        konverter.konvertieren(ohne_lizenz, tmp_path / "z1")
    with pytest.raises(QuellFehler, match="Tokenizer fehlt"):
        quellen.oeffnen(K.bauen(tmp_path / "ohne-tok", tokenizer=False))
    with pytest.raises(Uds7ModellFehler, match="in der Quelle"):
        konverter.konvertieren(quelle, quelle / "unter")
    with pytest.raises(Uds7ModellFehler, match="nicht überschrieben"):
        konverter.konvertieren(quelle, modell[0])


def test_safetensors_kopf_wird_geprueft(tmp_path: Path) -> None:
    pfad = tmp_path / "x.safetensors"
    kopf = json.dumps({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                       "b": {"dtype": "BF16", "shape": [2], "data_offsets": [2, 6]}}).encode()
    pfad.write_bytes(len(kopf).to_bytes(8, "little") + kopf + bytes(6))
    with pytest.raises(QuellFehler, match="überlappen"):
        quellen.SafetensorsDatei(pfad)
    pfad.write_bytes((1 << 40).to_bytes(8, "little") + b"{}")
    with pytest.raises(QuellFehler, match="Kopf ungültig"):
        quellen.SafetensorsDatei(pfad)


@mit_bibliothek
def test_gguf_ohne_lader_konvertierbar_aber_nicht_ladbar_quantisiert_abgelehnt(tmp_path: Path) -> None:
    gguf = K.gguf_schreiben(tmp_path / "klein.gguf", {"token_embd.weight": (K.bits(torch.randn(3, 8).to(torch.bfloat16)), 30),
                                                       "blk.0.ffn_norm.weight": (np.ones(8, dtype=np.float32), 0)}, lizenz="mit")
    beleg = konverter.konvertieren(gguf, tmp_path / "g", faeden=1)
    assert beleg["urteil"] == "PASS" and beleg["familie"] == "llama" and beleg["name"] == "klein-uds7"
    with A.Uds7Modell(tmp_path / "g") as m:
        assert m.manifest["quantisierung"] == "gemischt" and not m.manifest["bauart"]["lader"]
        assert json.loads(m.datei("gguf_metadaten.json"))["metadaten"]["general.license"] == "mit"
    with pytest.raises(BauartFehler, match="keinen Lader"):
        lader.laden(tmp_path / "g")
    quant = K.gguf_schreiben(tmp_path / "q4.gguf", {"w": (np.zeros(32, dtype=np.uint8), 2)}, lizenz="mit")
    with pytest.raises(QuellFehler, match="quantisiert"):
        quellen.oeffnen(quant)


def test_name_bekommt_den_zusatz_uds7() -> None:
    assert A.name_mit_zusatz("Qwen3.6-35B-A3B-BF16") == "qwen3.6-35b-a3b-bf16-uds7"
    assert A.name_mit_zusatz("qwen3.6-35b-a3b-bf16-uds7") == "qwen3.6-35b-a3b-bf16-uds7"
    assert A.name_mit_zusatz("probe:test") == "probe-uds7:test"
    with pytest.raises(Uds7ModellFehler):
        A.name_mit_zusatz("probe:!!")


# --- Bibliothek --------------------------------------------------------------------------------------------------------------------


def test_fehlende_bibliothek_nennt_den_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(nativ, "_LIB", {})
    monkeypatch.setattr(nativ, "kandidaten", lambda pfad=None: [tmp_path / "keine.dll"])
    with pytest.raises(nativ.NativFehler, match="https://threadcore.de/udisco/"):
        nativ.bibliothek()


def test_zu_alte_bibliothek_wird_abgelehnt() -> None:
    def text(wert: dict) -> object:
        return lambda: json.dumps(wert).encode()

    alt = SimpleNamespace(**{n: (lambda: 0) for n in nativ.PFLICHT})
    alt.udisco_uds7_schreibfaehigkeiten = text({"rezept_ops": ["zstd"]})
    alt.udisco_uds7_lesefaehigkeiten = text({"rezept_ops": ["zstd"], "modi": ["solid"]})
    gruende = nativ.fassung_pruefen(alt)
    assert any("1.29.0" in g for g in gruende) and any("chunkweises" in g for g in gruende)
    assert nativ.fassung_pruefen(SimpleNamespace()) == [f"ohne {n}" for n in nativ.PFLICHT]


# --- Rechnung ----------------------------------------------------------------------------------------------------------------------


def test_deltaregel_in_abschnitten_gleich_der_schrittfolge() -> None:
    g = torch.Generator().manual_seed(1)
    b, t, h, dk, dv = 1, 70, 2, 8, 4                           # 70 > ABSCHNITT: zwei Abschnitte, Auffüllung
    q, k = torch.randn(b, t, h, dk, generator=g), torch.randn(b, t, h, dk, generator=g)
    v = torch.randn(b, t, h, dv, generator=g)
    gl, beta = -torch.rand(b, t, h, generator=g), torch.rand(b, t, h, generator=g)
    s0 = torch.randn(b, h, dk, dv, generator=g)
    o, s = qwen35moe.deltaregel(q, k, v, gl, beta, s0)
    sl, aus = s0.clone(), []
    for i in range(t):
        oi, sl = qwen35moe.deltaregel_schritt(q[:, i], k[:, i], v[:, i], gl[:, i], beta[:, i], sl)
        aus.append(oi)
    assert torch.allclose(o, torch.stack(aus, 1), atol=1e-4) and torch.allclose(s, sl, atol=1e-4)


@mit_bibliothek
def test_logits_aus_uds7_bitgleich_zur_quelle_und_schritte_gleich_prefill(modell: tuple[Path, dict], quelle: Path) -> None:
    g = lader.laden(modell[0], tempo={"lese_faeden": 1})
    try:
        ids = g.tok.kodieren("Ein kurzer Satz zur Probe, über 64 Bytes hinaus damit zwei Abschnitte entstehen ...")
        assert len(ids) > 64
        a = g.netz.vorwaerts(ids, alle=True)
        direkt = qwen35moe.Modell(lader.QuellGewichte(quelle))
        assert torch.equal(a, direkt.vorwaerts(ids, alle=True))
        z = g.netz.neuer_zustand()
        g.netz.vorwaerts(ids[:-4], z)
        for i, t in enumerate(ids[-4:]):
            assert torch.allclose(g.netz.vorwaerts([t], z)[0], a[len(ids) - 4 + i], atol=1e-4)
    finally:
        g.close()


def test_rechnung_gegen_transformers(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    q = K.bauen(tmp_path / "flach", praefix="model.", verschachtelt=False)
    tc = K.text_konfiguration()
    cfg = Qwen3_5MoeTextConfig(**{k: v for k, v in tc.items() if k != "model_type"})
    cfg._attn_implementation = "eager"
    hf = Qwen3_5MoeForCausalLM(cfg).eval()
    gew = K.gewichte(tc, praefix="model.")
    fehlt = hf.load_state_dict({k: v.float() for k, v in gew.items()}, strict=False)
    assert not fehlt.unexpected_keys and not [k for k in fehlt.missing_keys if "rotary" not in k]
    ids = list(range(3, 83))
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0].float()
    eigen = qwen35moe.Modell(lader.QuellGewichte(q)).vorwaerts(ids, alle=True)
    assert torch.allclose(eigen, ref, atol=2e-3, rtol=2e-3), float((eigen - ref).abs().max())


# --- Lader, Pager, Chat ------------------------------------------------------------------------------------------------------------


@mit_bibliothek
def test_antworten_mit_vorlage_und_pager_zaehlern(modell: tuple[Path, dict]) -> None:
    g = lader.laden(modell[0], tempo={"lese_faeden": 1, "ram_experten": 6})
    try:
        o = {"temperature": 0, "num_predict": 5, "seed": 3}
        stuecke: list[str] = []
        erg = g.antworten([{"role": "user", "content": "Hallo"}], optionen={**o, "unbekannt": 1}, teilstueck=stuecke.append)
        for f in ("text", "tokens_prompt", "tokens_antwort", "dauer_s", "fertig_grund"):
            assert f in erg
        assert erg["prompt"]["vorlage"] == "quelle/chat_template.jinja" and erg["optionen_ignoriert"] == ["unbekannt"]
        assert "".join(stuecke) == erg["text"] and erg["fertig_grund"] in ("stop", "length")
        p = erg["pager"]
        z = p["antwort"]
        assert z["anfragen"] == z["karte_treffer"] + z["ram_treffer"] + z["experten_gelesen"] > 0
        assert z["bytes_entpackt"] == z["experten_gelesen"] * p["gesamt"]["experte_bytes"]
        assert 0 < z["bytes_gepackt"] and z["karte_geladen"] == 0 and p["gesamt"]["ram_experten"] == 6
        for k, s in (("dekodier_mb_je_s", z["dekodier_s_cpu"] + z["dekodier_s_karte"]), ("lade_mb_je_s", z["lade_sekunden"])):
            assert z[k] == (round(z["bytes_entpackt"] / s / 1e6, 2) if s > 0 else None)   # Zeit mit MB/s
            assert k in p["gesamt"]
        assert z["lade_mb_je_s"] is not None and z["lade_mb_je_s"] > 0
        if erg["tokens_antwort"]:
            assert p["je_token"]["experten_gelesen"] == round(p["erzeugen"]["experten_gelesen"] / erg["tokens_antwort"], 4)
        assert g.antworten([{"role": "user", "content": "Hallo"}], optionen=o)["text"] == erg["text"]   # gierig = wiederholbar
    finally:
        g.close()


@mit_bibliothek
def test_pager_grenzen_lru_und_kartenweg_nachbildung(modell: tuple[Path, dict]) -> None:
    with A.Uds7Modell(modell[0]) as m:
        p = lader.ExpertenPager(m, ram_experten=None, lese_faeden=2)
        p.holen(0, [1, 2, 3])
        p.holen(0, [1, 2, 3])
        assert p.zaehler["experten_gelesen"] == 3 and p.zaehler["ram_treffer"] == 3
        p.close()
        p = lader.ExpertenPager(m, ram_experten=2, lese_faeden=1)
        p.holen(1, [0, 1, 2])
        assert p.zaehler["ram_verdraengt"] == 1 and p.info()["im_ram"] == 2
        p.holen(1, [2])
        assert p.zaehler["ram_treffer"] == 1
        p.close()
        p = lader.ExpertenPager(m, ram_experten=0, lese_faeden=1)
        p.holen(2, [4])
        p.holen(2, [4])
        assert p.zaehler["experten_gelesen"] == 2 and p.zaehler["ram_treffer"] == 0
        p.close()
        cpu = lader.ExpertenPager(m, ram_experten=0, lese_faeden=1).holen(3, [0, 7])
        kp = lader.ExpertenPager(m, ram_experten=0, lese_faeden=1, kartenweg="nachbildung")
        karte = kp.holen(3, [0, 7])
        for j in (0, 7):
            assert all(torch.equal(x, y) for x, y in zip(cpu[j], karte[j], strict=True))
        assert kp.zaehler["dekodier_s_karte"] > 0 and kp.zaehler["bytes_gepackt"] > 0
        kp.close()
        with pytest.raises(Uds7ModellFehler, match="kartenweg 'falsch'"):
            lader.ExpertenPager(m, kartenweg="falsch")
    with pytest.raises(Uds7ModellFehler, match="unbekannt"):
        lader.laden(modell[0], tempo={"ram_gb": 3})
    with pytest.raises(Uds7ModellFehler, match="braucht eine CUDA-Karte"):
        lader.laden(modell[0], geraet="cpu", tempo={"kartenweg": "cuda"})


@mit_bibliothek
def test_kartenfehler_wie_im_kern_und_starter_neben_der_bibliothek(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import re

    defines = {int(w): n for n, w in re.findall(r"#define BXF2_F_(\w+) (\d+)u\b",
                                                nativ._kern_quelle(nativ.bibliothek()).decode("ascii"))}
    assert set(defines) == set(nativ.KARTE_FEHLER) and len(defines) == 9
    neben = Path(nativ.bibliothek()._uds7modell_pfad).parent / nativ.KARTEN_NAMEN.get(os.sys.platform, "libudisco_karte.so")
    monkeypatch.setenv("UDISCO_KARTE_LIB", str(tmp_path / "eigen.dll"))
    assert nativ.karten_kandidaten()[:1] == [tmp_path / "eigen.dll"] and nativ.karten_kandidaten()[-1] == neben
    monkeypatch.setenv("UDISCO_KARTE_LIB", str(tmp_path / "fehlt.dll"))
    nativ._KARTE_LIB.clear()
    if not neben.is_file():
        with pytest.raises(nativ.NativFehler, match="udisco_karte"):
            nativ.karten_starter()


@mit_bibliothek
def test_gepackte_stuecke_zerlegen_und_neu_zusammensetzen_bitgleich(modell: tuple[Path, dict]) -> None:
    import ctypes

    with A.Uds7Modell(modell[0]) as m:
        cpu = lader.ExpertenPager(m, ram_experten=0, lese_faeden=1).holen(2, [0, 5, 7])
        p = lader.ExpertenPager(m, ram_experten=0, lese_faeden=1, kartenweg="nachbildung")
        abl = m.ablage(2)
        puffer, tabelle, zahlen, _ = p._sammeln(abl, [0, 5, 7])
        teile = dict(zip([0, 5, 7], p._zerlegen(abl, [0, 5, 7], puffer, tabelle, zahlen), strict=True))
        for j, (b, z, e) in teile.items():
            f = z.view(lader.STUECK_FELDER).reshape(-1)
            assert f["anfang"][0] == 0 and f["einheit0"][0] == 0 and b.nbytes % 8 == 0 and e == int(f["einheiten"].sum())
            assert len(f) == len(abl.kartensummen(j))
        reihe = [7, 0, 5]                                   # andere Reihenfolge als beim Sammeln: Plätze und Anfänge neu
        lagen, tab, n, anzahl = p._zusammensetzen(abl, [teile[j] for j in reihe])
        gross = np.zeros(n + 16, dtype=np.uint8)
        for v, b in lagen:
            gross[v:v + b.nbytes] = b
        felder = [np.empty((3, *f), dtype=np.uint16) for f in abl.formen]
        stand = nativ.karte_nachbildung(gross, tab.ctypes.data_as(ctypes.c_void_p), anzahl, [f.reshape(-1) for f in felder])
        nativ.stand_pruefen(stand, np.concatenate([abl.kartensummen(j) for j in reihe]), [str(j) for j in reihe for _ in range(3)])
        for q, j in enumerate(reihe):
            for r in range(3):
                assert torch.equal(lader._bf16(felder[r][q]), cpu[j][r])
        # ein Stück am falschen Platz fällt in der Prüfung auf (Ziel außerhalb des Bereichs des Experten)
        z = tab.copy().reshape(anzahl, -1).view(lader.STUECK_FELDER).reshape(-1)
        z["ziel"][0] += np.uint64(abl.werte[int(z["rolle"][0])] * 3)
        with pytest.raises(nativ.NativFehler, match="außerhalb"):
            p._zerlegen(abl, reihe, gross, z.view(np.uint8).reshape(-1),
                        {"stuecke": anzahl, "bytes": n})
        p.close()


#: gesperrt wie in tests/conftest.py des Kerns: ZENITH_TEST_OHNE_KARTE gesetzt (nicht leer)
KARTE_DA = torch.cuda.is_available() and not os.environ.get("ZENITH_TEST_OHNE_KARTE")


@mit_bibliothek
@pytest.mark.skipif(not KARTE_DA, reason="Kartentest: braucht eine CUDA-Karte (CUDA_VISIBLE_DEVICES) und den Starter udisco_karte")
def test_kartenweg_cuda_bitgleich_und_summen_geprueft(modell: tuple[Path, dict]) -> None:
    try:
        nativ.karten_starter()
    except nativ.NativFehler as f:
        pytest.skip(str(f))
    karte = torch.device("cuda:0")
    with A.Uds7Modell(modell[0]) as m:
        cpu = lader.ExpertenPager(m, ram_experten=0, lese_faeden=1).holen(3, [0, 5, 7])
        kp = lader.ExpertenPager(m, karte_experten=2, lese_faeden=1, kartenweg="cuda")
        auf = kp.holen(3, [0, 5, 7], karte)
        for j in (0, 5, 7):
            assert all(x.device.type == "cuda" and torch.equal(x.cpu(), y) for x, y in zip(auf[j], cpu[j], strict=True))
        z = kp.info()
        assert z["experten_gelesen"] == 3 and z["im_ram"] == 0 and z["auf_karte"] == 2 and z["bytes_karte"] > 0
        assert z["dekodier_s_karte"] > 0 and z["dekodier_s_cpu"] == 0
        kp.holen(3, [7], karte)
        assert kp.info()["karte_treffer"] == 1
        kp.close()
        # gepackte RAM-Stufe: Treffer ohne Archiv, gemischte Gruppe (RAM + frisch) bitgleich, Grenze in Bytes
        kp = lader.ExpertenPager(m, karte_experten=0, lese_faeden=1, kartenweg="cuda")
        kp.ram_gepackt_grenze = 10**9
        kp.holen(3, [0, 5], karte)
        vor = kp.info()
        auf = kp.holen(3, [7, 0, 5], karte)
        z = kp.info()
        assert z["ram_treffer"] - vor["ram_treffer"] == 2 and z["experten_gelesen"] - vor["experten_gelesen"] == 1
        assert z["im_ram_gepackt"] == 3 and 0 < z["ram_gepackt_bytes"] <= kp.ram_gepackt_grenze
        for j in (0, 5, 7):
            assert all(torch.equal(x.cpu(), y) for x, y in zip(auf[j], cpu[j], strict=True))
        kp.ram_gepackt_grenze = z["ram_gepackt_bytes"]             # voll: der nächste Experte verdrängt die ältesten
        kp.holen(3, [1], karte)
        z = kp.info()
        assert (3, 1) in kp._ram_gepackt and (3, 0) not in kp._ram_gepackt and z["ram_verdraengt"] >= 1
        assert z["ram_gepackt_bytes"] <= kp.ram_gepackt_grenze
        kp.close()
        abl = m.ablage(3)
        echt = abl.kartensummen
        def verfaelscht(j: int) -> np.ndarray:
            e = echt(j).copy()
            e[0, 1] ^= 1
            return e

        abl.kartensummen = verfaelscht
        kp = lader.ExpertenPager(m, karte_experten=0, lese_faeden=1, kartenweg="cuda")
        with pytest.raises(nativ.NativFehler, match="Prüfsumme der dekodierten Werte falsch"):
            kp.holen(3, [1], karte)
        kp.close()


def test_ram_grenze_nach_kai_vorgabe() -> None:
    t = dict(lader.TEMPO_VORGABE)
    assert lader.ram_grenze(10**9, t, verfuegbar=100 * 10**9) == 24          # min(40 GB, 24 GB, 100-16 GB) / 1 GB
    assert lader.ram_grenze(10**9, t, verfuegbar=20 * 10**9) == 4           # Reserve 16 GB bleibt frei
    assert lader.ram_grenze(0, t) is None


@mit_bibliothek
def test_prompt_vorlage_raw_think_und_rueckfall(modell: tuple[Path, dict]) -> None:
    with A.Uds7Modell(modell[0]) as m:
        text, info = lader.prompt_bauen(m, [{"role": "user", "content": "x"}], {"think": False})
        assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and info["vorlage"] == "quelle/chat_template.jinja"
        assert lader.prompt_bauen(m, [{"role": "user", "content": "roh"}], {"raw": True})[0] == "roh"
        tok = lader.Tokenizer(m)
        assert {258, 256} <= lader.stop_ids(m, tok)
        # HF-Tag {% generation %} (Qwen3.5/3.6): Vorlage gilt, kein Rückfall auf ChatML (Befund)
        echt = lader.chat_vorlage
        vorlage = ("{% for m in messages %}{% if m.role == 'assistant' %}{% generation %}{{ m.content }}"
                   "{% endgeneration %}{% else %}<{{ m.role }}>{{ m.content }}{% endif %}{% endfor %}"
                   "{% if enable_thinking is false %}<think></think>{% endif %}")
        lader.chat_vorlage = lambda _m: (vorlage, "probe")
        try:
            text, info = lader.prompt_bauen(m, [{"role": "user", "content": "x"}, {"role": "assistant", "content": "a"},
                                                {"role": "user", "content": "y"}], {"think": False})
        finally:
            lader.chat_vorlage = echt
        assert text == "<user>xa<user>y<think></think>" and info == {"vorlage": "probe"}
        m.manifest["begleit"].pop("chat_template.jinja")
        text, info = lader.prompt_bauen(m, [{"role": "user", "content": "x"}])
        assert text == "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n" and "ohne Chat-Vorlage" in info["grund"]


# --- Befehlszeile und Benchmark ----------------------------------------------------------------------------------------------------


@mit_bibliothek
def test_befehlszeile(modell: tuple[Path, dict], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--json", "info", str(modell[0])]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["name"] == "probe-moe-uds7" and info["beleg"]["urteil"] == "PASS"
    assert cli.main(["--json", "pruefen", str(modell[0])]) == 0
    assert json.loads(capsys.readouterr().out)["bitgleich"]
    assert cli.main(["--json", "antworten", str(modell[0]), "--prompt", "Hi", "--num-predict", "2", "--tempo", "lese_faeden=1"]) == 0
    assert "pager" in json.loads(capsys.readouterr().out)
    assert cli.main(["info", str(modell[0] / "fehlt")]) == 2


class _OllamaAttrappe(BaseHTTPRequestHandler):
    def _senden(self, wert: dict) -> None:
        roh = json.dumps(wert).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(roh)))
        self.end_headers()
        self.wfile.write(roh)

    erhalten: ClassVar[list] = []

    def do_POST(self) -> None:
        koerper = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/chat":
            _OllamaAttrappe.erhalten.append(koerper)
            self._senden({"model": koerper["model"], "message": {"role": "assistant", "content": "Probe"}, "done": True,
                          "done_reason": "stop", "eval_count": 20, "eval_duration": 400_000_000, "prompt_eval_count": 10,
                          "prompt_eval_duration": 50_000_000, "load_duration": 1_500_000_000, "total_duration": 2_000_000_000})
        else:
            self._senden({"details": {"format": "gguf", "quantization_level": "Q4_K_M", "parameter_size": "35B", "family": "qwen"}})

    def do_GET(self) -> None:
        eintrag = {"name": "attrappe:q4", "model": "attrappe:q4", "size": 21_000_000_000, "size_vram": 15_000_000_000}
        self._senden({"models": [eintrag]})

    def log_message(self, *_: object) -> None:
        return


@mit_bibliothek
def test_benchmark_mehrachsig_mit_ollama_attrappe(modell: tuple[Path, dict], quelle: Path, tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OllamaAttrappe)
    faden = threading.Thread(target=server.serve_forever, daemon=True)
    faden.start()
    try:
        _OllamaAttrappe.erhalten.clear()
        p = benchmark.messen(modell[0], aus=tmp_path, quelle=quelle, prompts=["Hallo"], optionen={"num_predict": 3},
                             tempo={"lese_faeden": 1}, ollama=["attrappe:q4"], ollama_host=f"127.0.0.1:{server.server_port}",
                             wiederholungen=2)
    finally:
        server.shutdown()
    assert Path(p["dateien"]["json"]).is_file() and Path(p["dateien"]["markdown"]).is_file()
    assert json.loads(Path(p["dateien"]["json"]).read_text(encoding="utf-8"))["schema"] == benchmark.SCHEMA
    assert p["logits"]["bitgleich"] and p["wiederholbar"]
    le = p["lesezeit"]
    assert le["nativ"]["bytes"] >= p["datei"]["roh_bytes"] and le["quelle_numpy"]["bytes"] > 0
    assert le["kartenweg_nachbildung"]["experten"] == 8
    v = p["vergleich"][0]
    assert v["quantisierung"] == "Q4_K_M" and v["ps_size_vram_bytes"] == 15_000_000_000
    a = v["antworten"][0]
    assert a["token_je_s"] == 50.0 and a["prefill_token_je_s"] == 200.0 and a["abweichung"]["token_antwort"] > 0
    assert p["laden"]["karte"]["spitze_bytes"] is None and "keine Karte" in p["laden"]["karte"]["grund"]
    # vor dem Vergleich gibt der Prozess den Kartenspeicher frei (fairer Vergleich); auf der CPU gibt es nichts zu melden
    assert p["laden"]["karte_danach"] == {} and p["karte_vor_vergleich"] == {} and benchmark.karte_freigeben("cpu") == {}
    # neutrale Strafen an Ollama, je Wiederholung ein Aufruf, RAM-Spitze getrennt nach privat (Befunde)
    assert len(_OllamaAttrappe.erhalten) == 2 and [a["wiederholung"] for a in v["antworten"]] == [0, 1]
    assert all(k["options"]["presence_penalty"] == 0.0 and k["options"]["repeat_penalty"] == 1.0 for k in _OllamaAttrappe.erhalten)
    assert p["optionen_ollama"]["frequency_penalty"] == 0.0 and le["nativ"]["faeden"] == 8
    if os.name == "nt":
        assert 0 < p["laden"]["ram_spitze"]["privat_spitze_bytes"]
    assert benchmark.abweichung(benchmark.LEERER_DENKBLOCK + "391", "391")["gleich"]
    assert benchmark.LEERER_DENKBLOCK == "<think>" + chr(10) * 2 + "</think>" + chr(10) * 2
    md = Path(p["dateien"]["markdown"]).read_text(encoding="utf-8")
    assert "| attrappe:q4 | gguf (Q4_K_M) | 21.00 |" in md and "## Nachladeverkehr (Pager)" in md and "bitgleich True" in md


def test_pager_mehrere_ziele_und_doppelte_experten(modell, monkeypatch):
    with A.Uds7Modell(modell[0]) as m:
        p = lader.ExpertenPager(m, ram_experten=2, karte_experten=2, lese_faeden=1)
        try:
            cpu = p.holen(0, [1, 1, 1])[1]
            assert p.zaehler["experten_gelesen"] == 1
            echt = KARTE_DA and torch.cuda.device_count() >= 2
            if not echt:
                from types import SimpleNamespace
                monkeypatch.setattr(torch.Tensor, "to", lambda self, ziel, **kw: SimpleNamespace(device=ziel))
                monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
            for nr in (0, 1, 0):
                werte = p.holen(0, [1], f"cuda:{nr}")[1]
                assert all(t.device == torch.device("cuda", nr) for t in werte)
                if echt:
                    assert all(torch.equal(t.cpu(), u) for t, u in zip(werte, cpu, strict=True))
            assert p.holen(0, [1], "cuda")[1][0].device.index == torch.cuda.current_device()
            assert p.zaehler["karte_geladen"] == p.zaehler["karte_treffer"] == 2
        finally:
            p.close()


def test_zu_grosser_experte_verdrangt_keine_kleineren():
    from collections import Counter, OrderedDict
    from uds7modell.lader import ExpertenPager

    p = object.__new__(ExpertenPager)
    p.ram_gepackt_grenze = 8
    p._ram_gepackt = OrderedDict()
    p._ram_gepackt_bytes = 0
    p.zaehler = Counter()

    def laden(j, n):
        p._ram_gepackt_ablegen((0, j), (np.zeros(n, np.uint8), np.zeros(2, np.uint8), 0))

    laden(0, 2)
    laden(1, 2)
    laden(2, 7)
    assert list(p._ram_gepackt) == [(0, 0), (0, 1)]
    assert p._ram_gepackt_bytes == 8 and p.zaehler["ram_verdraengt"] == 0
    laden(0, 7)
    assert list(p._ram_gepackt) == [(0, 1)] and p._ram_gepackt_bytes == 4
    laden(2, 6)
    assert list(p._ram_gepackt) == [(0, 2)]
    assert p._ram_gepackt_bytes == 8 and p.zaehler["ram_verdraengt"] == 1
