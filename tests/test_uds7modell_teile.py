"""Teilarchive: keine Datei eines
konvertierten Modells über `max_datei` (Vorgabe 2 GiB - 64 MiB, Asset-Grenze von GitHub Releases). Ein Tensor über der Teilgröße
liegt in Byte-Bereichen, je Teil ein Archiv; das Manifest (Schema uds7modell/2) führt je Teil Archiv, Mitglied, Versatz, Bytes und
SHA-256 und die SHA-256 des ganzen Tensors. Alte Modelle (Schema 1, ohne Teile) bleiben lesbar.

Nur CPU, kleine synthetische Modelle (GGUF mit F32-Tensoren und das Probemodell aus `uds7modell_klein`), Grenze 1 MiB."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import cli, ggml, konverter, lader, nativ
from uds7modell.fehler import Uds7ModellFehler

torch.set_num_threads(1)

MIB = 1 << 20


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")


def _gguf(ziel: Path) -> tuple[Path, dict[str, np.ndarray]]:
    """GGUF (arch llama, ohne Bauart-Lader): get_rows-Tensor 2 MiB (Zufall, roh), dichter Tensor 3 MiB (gepackt), Expertentensor
    5 Experten zu 300 KiB, kleine Tensoren unter der Teilgröße."""
    rng = np.random.default_rng(11)
    t = {
        "token_embd.weight": rng.integers(0, 1 << 32, size=(512, 1024), dtype=np.uint32).view(np.float32),   # 2 MiB, unpackbar
        "blk.0.ffn_up.weight": np.repeat(np.arange(768, dtype=np.float32), 1024).reshape(768, 1024),   # 3 MiB, gut packbar
        "blk.0.ffn_up_exps.weight": rng.standard_normal((5, 300, 256), dtype=np.float32),       # 5 x 300 KiB
        "blk.0.attn_norm.weight": np.ones(1024, dtype=np.float32),
        "output_norm.weight": rng.standard_normal(1024, dtype=np.float32),
    }
    return K.gguf_schreiben(ziel, {n: (a, 0) for n, a in t.items()}, arch="llama", lizenz="apache-2.0"), t


@pytest.fixture(scope="module")
def geteilt(tmp_path_factory: pytest.TempPathFactory) -> dict:
    if GRUND is not None:
        pytest.skip(GRUND)
    basis = tmp_path_factory.mktemp("teile")
    gguf, werte = _gguf(basis / "probe.gguf")
    ziel = basis / "probe-1mib-uds7"
    beleg = konverter.konvertieren(gguf, ziel, faeden=1, max_datei=MIB)
    return {"basis": basis, "gguf": gguf, "werte": werte, "ziel": ziel, "beleg": beleg}


def test_grenze_unter_minimum_und_falscher_typ_abgelehnt(tmp_path: Path) -> None:
    assert A.max_datei_pruefen(None) == A.MAX_DATEI_VORGABE == (2 << 30) - (64 << 20)
    assert A.max_datei_pruefen(MIB) == MIB
    for falsch in (MIB - 1, 64 << 10, 0, -5, True, 1.5e6):
        with pytest.raises(Uds7ModellFehler):
            A.max_datei_pruefen(falsch)
    assert A.teil_rohbytes(MIB) == 768 << 10 and A.teil_rohbytes(MIB) % A.TEIL_RASTER == 0
    assert A.teil_rohbytes(A.MAX_DATEI_VORGABE) < A.MAX_DATEI_VORGABE
    # der Konverter lehnt vor jedem Schreiben ab
    gguf, _ = _gguf(tmp_path / "q.gguf")
    with pytest.raises(Uds7ModellFehler, match="Minimum"):
        konverter.konvertieren(gguf, tmp_path / "z", max_datei=512 << 10)
    assert not (tmp_path / "z").exists()
    # Befehlszeile: dieselbe Ablehnung, Rückgabe ungleich 0
    assert cli.main(["konvertieren", str(gguf), str(tmp_path / "z2"), "--max-datei", str(4096)]) != 0
    assert not (tmp_path / "z2").exists()


def test_teil_bereiche_an_expertengrenzen() -> None:
    assert konverter.teil_bereiche(10, 4) == [(0, 4), (4, 4), (8, 2)]
    assert konverter.teil_bereiche(5 * 300, 768, einheit=300) == [(0, 600), (600, 600), (1200, 300)]
    with pytest.raises(Uds7ModellFehler, match="Einheit"):
        konverter.teil_bereiche(1000, 100, einheit=300)


@mit_bibliothek
def test_teilung_alle_dateien_unter_der_grenze_und_rundreise(geteilt: dict) -> None:
    beleg, ziel = geteilt["beleg"], geteilt["ziel"]
    assert beleg["urteil"] == "PASS"
    groessen = {p.name: p.stat().st_size for p in ziel.iterdir()}
    assert max(groessen.values()) <= MIB, groessen
    assert beleg["max_datei"]["eingehalten"] and beleg["max_datei"]["grenze"] == MIB
    assert beleg["max_datei"]["geteilt"] == ["blk.0.ffn_up.weight", "blk.0.ffn_up_exps.weight", "token_embd.weight"]
    rund = beleg["rundreise"]
    assert rund["bitgleich"] and rund["gegen_quelle"] and rund["geteilte_tensoren"] == 3 and rund["teile"] == 3 + 4 + 3
    with A.Uds7Modell(ziel) as m:
        assert m.manifest["schema"] == "uds7modell/2" and m.manifest["max_datei"]["teil_rohbytes"] == 768 << 10
        for name, w in geteilt["werte"].items():
            e = m.eintrag(name)
            assert np.array_equal(m.numpy(name).view(np.uint8), w.view(np.uint8)), name
            if name in beleg["max_datei"]["geteilt"]:
                assert "archiv" not in e and len(e["teile"]) >= 2 and e["sha256"] == A.sha(np.ascontiguousarray(w).view(np.uint8))
                assert [t["versatz"] for t in e["teile"]] == list(np.cumsum([0] + [t["bytes"] for t in e["teile"]])[:-1])
                for t in e["teile"]:   # je Teil ein eigenes Archiv mit genau einem Mitglied
                    assert sum(1 for x in m.manifest["tensoren"] for tt in A.teile(x) if tt["archiv"] == t["archiv"]) == 1
            else:
                assert "teile" not in e
        # Expertentensor: jeder Teil ein Vielfaches eines Experten (300 KiB), kein Experte über zwei Archive
        ex = m.eintrag("blk.0.ffn_up_exps.weight")
        eb = 300 * 256 * 4
        assert [t["bytes"] for t in ex["teile"]] == [2 * eb, 2 * eb, eb] and ex["ablage"]["experten"] == 5
        # get_rows-Tensor aus Zufall: roh abgelegt, jeder Teil roh und zusammenhängend
        emb = m.eintrag("token_embd.weight")
        assert emb["ablage"]["art"] == "roh_zusammenhaengend"
        for t in emb["teile"]:
            assert m.manifest["archive"][t["archiv"]]["ablage"] == "roh_zusammenhaengend"
            with nativ.Archiv(ziel / t["archiv"]) as a:
                assert a.arten(t["mitglied"]) == ["roh"] * a.chunks(t["mitglied"])
    # unabhängige Rundreise über die Befehlsweg-Funktion, gegen die Quelle
    again = konverter.rundreise_pruefen(ziel, geteilt["gguf"])
    assert again["bitgleich"] and again["teile"] == rund["teile"]


@mit_bibliothek
def test_beschaedigter_teil_wird_erkannt(geteilt: dict, tmp_path: Path) -> None:
    kopie = tmp_path / "kaputt-uds7"
    shutil.copytree(geteilt["ziel"], kopie)
    with A.Uds7Modell(kopie) as m:
        t = m.eintrag("token_embd.weight")["teile"][1]
    pfad = kopie / t["archiv"]
    roh = bytearray(pfad.read_bytes())
    roh[len(roh) // 2] ^= 0x40
    pfad.write_bytes(bytes(roh))
    with A.Uds7Modell(kopie) as m, pytest.raises(Uds7ModellFehler, match="Teil 1"):
        m.numpy("token_embd.weight")
    with pytest.raises(Uds7ModellFehler, match="SHA-256"):
        konverter.rundreise_pruefen(kopie)


@mit_bibliothek
def test_fehlender_oder_falsch_eingetragener_teil_wird_erkannt(geteilt: dict, tmp_path: Path) -> None:
    kopie = tmp_path / "fehlt-uds7"
    shutil.copytree(geteilt["ziel"], kopie)
    with A.Uds7Modell(kopie) as m:
        t = m.eintrag("token_embd.weight")["teile"][-1]
    (kopie / t["archiv"]).unlink()
    with pytest.raises(Uds7ModellFehler, match="fehlt"):
        A.Uds7Modell(kopie)
    # Teile im Manifest mit Lücke bzw. falscher Summe: schon beim Öffnen abgelehnt
    e = {"name": "x", "bytes": 10, "teile": [{"archiv": "a", "mitglied": "m0", "versatz": 0, "bytes": 4, "sha256": "0"},
                                             {"archiv": "a", "mitglied": "m1", "versatz": 5, "bytes": 5, "sha256": "0"}]}
    with pytest.raises(Uds7ModellFehler, match="Lücke"):
        A.teile_pruefen(e)
    e["teile"][1]["versatz"] = 4
    with pytest.raises(Uds7ModellFehler, match="ergeben 9"):
        A.teile_pruefen(e)
    e["teile"][1]["bytes"] = 6
    A.teile_pruefen(e)
    with pytest.raises(Uds7ModellFehler, match="nicht im Manifest"):
        A.teile_pruefen(e, {"b": {}})


@mit_bibliothek
def test_alter_stand_schema_1_bleibt_lesbar(geteilt: dict, tmp_path: Path) -> None:
    """Ein Modell ohne Teile mit dem Manifest von Schema 1 (wie es Repository 0.1.0 schreibt): gleiche Einträge, kein `max_datei`."""
    ziel = tmp_path / "alt-uds7"
    konverter.konvertieren(geteilt["gguf"], ziel, faeden=1, pruefakte=False)
    with nativ.Archiv(ziel / A.KERN) as a:
        mitglieder = {A.MANIFEST: a.lesen(A.MANIFEST)}
        mf = json.loads(mitglieder[A.MANIFEST].decode("utf-8"))
        for b in mf["begleit"].values():
            mitglieder[b["mitglied"]] = a.lesen(b["mitglied"])
    assert not mf["max_datei"]["geteilt"] and all("teile" not in e for e in mf["tensoren"])
    mf["schema"] = "uds7modell/1"
    del mf["max_datei"]
    mitglieder[A.MANIFEST] = A.json_bytes(mf)
    (ziel / A.KERN).unlink()
    nativ.packen(mitglieder, ziel / A.KERN)
    with A.Uds7Modell(ziel) as m:
        assert m.manifest["schema"] == "uds7modell/1"
        for name, w in geteilt["werte"].items():
            assert np.array_equal(m.numpy(name).view(np.uint8), w.view(np.uint8)) and not m.geteilt(name)
    assert konverter.rundreise_pruefen(ziel, geteilt["gguf"])["teile"] == 0
    # ein unbekanntes Schema bleibt abgelehnt
    mf["schema"] = "uds7modell/9"
    mitglieder[A.MANIFEST] = A.json_bytes(mf)
    (ziel / A.KERN).unlink()
    nativ.packen(mitglieder, ziel / A.KERN)
    with pytest.raises(Uds7ModellFehler, match="Schema"):
        A.Uds7Modell(ziel)


@mit_bibliothek
def test_dateigrenze_ueberschritten_bricht_ab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hält ein Archiv die Grenze nicht (hier: Teilgröße absichtlich über der Grenze), bricht der Konverter vor modell-Rundreise und
    Beleg ab; ebenso eine Expertenablage je Schicht über der Teilgröße (deren Teilung ist offen) schon vor dem Schreiben."""
    gguf, _ = _gguf(tmp_path / "q.gguf")
    monkeypatch.setattr(A, "teil_rohbytes", lambda _m: 4 * MIB)
    with pytest.raises(Uds7ModellFehler, match="Dateigrenze"):
        konverter.konvertieren(gguf, tmp_path / "z", faeden=1, max_datei=MIB, pruefakte=False)
    assert not (tmp_path / "z" / A.BELEGE).exists()
    monkeypatch.undo()
    quelle = K.bauen(tmp_path / "probe-moe")
    monkeypatch.setattr(konverter, "_experten_roh_bytes", lambda *_: 2 * MIB)
    with pytest.raises(Uds7ModellFehler, match="Expertenablage Schicht 0"):
        konverter.konvertieren(quelle, tmp_path / "p", faeden=1, max_datei=MIB)
    assert not (tmp_path / "p").exists()


@mit_bibliothek
def test_lader_setzt_teile_zusammen_logits_gleich(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Probemodell (Qwen3.5-MoE) mit absichtlich kleiner Teilgröße 16 KiB: dichte Tensoren in Teilen; der Lader rechnet daraus
    dieselben Logits wie aus dem ungeteilten Modell. Die Expertenablagen (72 KiB je Schicht) bleiben ungeteilt (Vorprüfung aus)."""
    quelle = K.bauen(tmp_path / "probe-moe")
    ganz = tmp_path / "ganz-uds7"
    konverter.konvertieren(quelle, ganz, faeden=1, pruefakte=False)
    monkeypatch.setattr(A, "teil_rohbytes", lambda _m: 16 << 10)
    monkeypatch.setattr(konverter, "_experten_roh_bytes", lambda *_: 0)
    teile = tmp_path / "teile-uds7"
    b = konverter.konvertieren(quelle, teile, faeden=1, pruefakte=False, max_datei=MIB)
    monkeypatch.undo()
    assert b["urteil"] == "PASS" and b["rundreise"]["geteilte_tensoren"] >= 1, b["max_datei"]
    ids = list(range(1, 40))
    g1, g2 = lader.laden(ganz, tempo={"lese_faeden": 1}), lader.laden(teile, tempo={"lese_faeden": 1})
    try:
        assert torch.equal(g1.netz.vorwaerts(ids, alle=True), g2.netz.vorwaerts(ids, alle=True))
    finally:
        g1.close()
        g2.close()


@mit_bibliothek
def test_ggml_plan_zeile_s_und_alter_host_abgelehnt(geteilt: dict) -> None:
    with A.Uds7Modell(geteilt["ziel"]) as m:
        assert ggml.HOST_FASSUNG_TEILE == 16 and ggml.HOST_FASSUNG >= ggml.HOST_FASSUNG_TEILE   # 17: Schichtteilung (12.12.2026)
        with pytest.raises(Uds7ModellFehler, match="Host-Fassung"):
            ggml.plan(m, 15)                                # Host Fassung 15 (BF16, Zeile U) kennt keine Teile
        zeilen = {z.split("\t")[1]: z.split("\t") for z in ggml.plan(m).splitlines()}
        s = zeilen["token_embd.weight"]
        e = m.eintrag("token_embd.weight")
        assert s[0] == "S" and int(s[2]) == e["bytes"] and int(s[3]) == len(e["teile"]) and len(s) == 4 + 3 * len(e["teile"])
        assert [int(x) for x in s[6::3]] == [t["bytes"] for t in e["teile"]] and s[5::3] == [t["mitglied"] for t in e["teile"]]
        assert zeilen["output_norm.weight"][0] == "T"
        # Experten aus dem Abbild: der Probe-Expertentensor liegt gepackt (Normalverteilung), zählt also als nicht roh
        quelle, nicht_roh = ggml.moe_quelle(None, m.manifest["tensoren"], 1)
        assert quelle == "gepinnt" and nicht_roh == ["blk.0.ffn_up_exps.weight"]
        with pytest.raises(Uds7ModellFehler, match="nicht roh"):
            ggml.moe_quelle("ring", m.manifest["tensoren"], 1)
    # Fassung 16: ein roher geteilter Expertentensor zählt nur mit ausgerichteten Teilen als abbildbar
    ex = {"name": "blk.0.ffn_up_exps.weight", "teile": [{}, {}], "ablage": {"art": ggml.ABLAGE_ROH, "ausgerichtet": True}}
    assert ggml.moe_quelle("abbild", [ex], 1) == ("abbild", [])
    with pytest.raises(Uds7ModellFehler, match="nicht roh"):
        ggml.moe_quelle("abbild", [{**ex, "ablage": {"art": ggml.ABLAGE_ROH, "ausgerichtet": False}}], 1)


@mit_bibliothek
def test_rohe_teile_an_64_kib_ausgerichtet_und_gefuellt(geteilt: dict) -> None:
    """Host Fassung 16 legt rohe Teile als Ansichten nacheinander in einen Adressbereich: jeder Teil beginnt in seiner Datei an einem
    Vielfachen von 64 KiB (Füllmitglied), jeder außer dem letzten ist ein Vielfaches von 64 KiB (den Rest des letzten kopiert der
    Host). Gemessen an der Lage, die der Host liest; Grenze 1 MiB hält."""
    ziel = geteilt["ziel"]
    with A.Uds7Modell(ziel) as m:
        e = m.eintrag("token_embd.weight")
        assert e["ablage"]["art"] == "roh_zusammenhaengend" and e["ablage"]["ausgerichtet"] is True
        for k, tl in enumerate(e["teile"]):
            pfad = ziel / tl["archiv"]
            with nativ.Archiv(pfad) as a:
                lage = a.lage(tl["mitglied"])
            start = lage[0][2]
            assert all(x[3] == 0 and x[0] == x[1] for x in lage)                                    # roh
            assert all(lage[i][2] == lage[i - 1][2] + lage[i - 1][1] for i in range(1, len(lage)))  # zusammenhängend
            assert start % A.AUSRICHTUNG == 0 and tl["datei_versatz"] == start, (k, start)
            if k + 1 < len(e["teile"]):
                assert tl["bytes"] % A.AUSRICHTUNG == 0
            assert start + tl["bytes"] <= pfad.stat().st_size <= MIB, (k, pfad.stat().st_size)
            info = m.manifest["archive"][tl["archiv"]]["ausrichtung"]
            assert info["ausgerichtet"] and info["datei_versatz"] == start
            with pfad.open("rb") as f:   # die Daten stehen roh ab dem Versatz in der Datei
                f.seek(start)
                assert A.sha(np.frombuffer(f.read(tl["bytes"]), dtype=np.uint8)) == tl["sha256"]
        # gepackte Teile bekommen keine Füllung
        for tl in m.eintrag("blk.0.ffn_up.weight")["teile"]:
            assert "ausrichtung" not in m.manifest["archive"][tl["archiv"]]


@mit_bibliothek
def test_ausrichtung_fuellmitglieder_einzeln(tmp_path: Path) -> None:
    daten = np.arange(100_000, dtype=np.uint8)
    groesse, lage = konverter.roh_ausgerichtet_packen(tmp_path / "a.uds7", "t/x.teil-000", daten)
    assert lage["ausgerichtet"] and lage["datei_versatz"] % A.AUSRICHTUNG == 0 and lage["datei_versatz"] > 0 and lage["fuell_vor"] > 0
    assert groesse == (tmp_path / "a.uds7").stat().st_size >= lage["datei_versatz"] + 100_000
    with (tmp_path / "a.uds7").open("rb") as f:   # die Daten stehen roh ab dem Versatz
        f.seek(lage["datei_versatz"])
        assert f.read(100_000) == daten.tobytes()
    with nativ.Archiv(tmp_path / "a.uds7") as a:
        aus = np.empty(100_000, dtype=np.uint8)
        a.lesen_in("t/x.teil-000", aus)
    assert np.array_equal(aus, daten)


@mit_bibliothek
def test_ausrichtung_wenn_fuellung_hinter_die_daten_faellt(tmp_path: Path) -> None:
    """Befund 11.12.2026 (qwen4, Teil 1 des PLE): bei manchen Inhalten legt der Schreiber das Füllmitglied hinter die Daten (gemessen:
    1 MiB Zufall, Füllung 65464 und 1000 B hinter den Daten). Dann variiert die Füllgröße in 64-KiB-Schritten; gelingt es nicht, liegt
    der Teil unausgerichtet roh (`ausgerichtet` False, der Host kopiert) -- kein Abbruch, Daten bitgleich, Grenze eingehalten."""
    daten = np.random.default_rng(3).integers(0, 255, 1 << 20, dtype=np.uint8)
    groesse, lage = konverter.roh_ausgerichtet_packen(tmp_path / "z.uds7", "t/x.teil-001", daten, max_datei=4 << 20)
    assert lage["versuche"] >= 2 and groesse == (tmp_path / "z.uds7").stat().st_size <= 4 << 20
    assert lage["ausgerichtet"] == (lage["datei_versatz"] % A.AUSRICHTUNG == 0)
    with (tmp_path / "z.uds7").open("rb") as f:
        f.seek(lage["datei_versatz"])
        assert f.read(1 << 20) == daten.tobytes()
    # Grenze knapp: keine Füllversuche über die Grenze hinaus
    _, lage2 = konverter.roh_ausgerichtet_packen(tmp_path / "z2.uds7", "t/x.teil-001", daten, max_datei=(1 << 20) + (64 << 10))
    assert lage2["versuche"] == 1 and not lage2["ausgerichtet"] and lage2["datei_versatz"] == 72


def test_teil_bereiche_mit_ausrichtung() -> None:
    k = 64 << 10
    # Experten zu 300 B: Schritt kgV(300, 64 KiB) passt nicht in 768 KiB -> nur Expertengrenzen
    assert konverter.teil_bereiche(5 * 300, 768 << 10, einheit=300, ausrichtung=k) == [(0, 1500)]
    # Experten zu 128 KiB: Teile Vielfache von 64 KiB und 128 KiB
    assert konverter.teil_bereiche(10 * (128 << 10), 768 << 10, einheit=128 << 10, ausrichtung=k) == [
        (0, 768 << 10), (768 << 10, 512 << 10)]
    assert konverter.teil_bereiche(3 << 20, 768 << 10, ausrichtung=k) == [(i * (768 << 10), 768 << 10) for i in range(4)]


def test_host_quelle_kennt_planzeile_s_und_teilansicht() -> None:
    """Host-Plan an der Quelle (gebaut wird Fassung 16 erst nach dem ): Zeile S im Planleser mit Summenprüfung, Kopie
    Teil für Teil, Teilansicht über Platzhalter (Windows) bzw. MAP_FIXED (Linux), Fehler bei Bit 5/6 erst, wenn die Ansicht scheitert."""
    cpp = (Path(__file__).resolve().parents[1] / "nativ_ggml" / "uds7_ggml.cpp").read_text(encoding="utf-8")
    assert "U7G_EXPORT int u7g_fassung() { return 17; }" in cpp
    assert 'f[0] == "S" && f.size() >= 4 && f.size() == 4 + 3 * std::stoull(f[3])' in cpp and "Teile ergeben" in cpp
    assert "static bool geteilt_setzen(" in cpp and "static bool teilbereich_oeffnen(" in cpp
    assert "MEM_RESERVE_PLACEHOLDER" in cpp and "MapViewOfFile3" in cpp and "MEM_PRESERVE_PLACEHOLDER" in cpp
    assert "MAP_FIXED" in cpp and "PROT_NONE" in cpp and "MEM_COMMIT | MEM_REPLACE_PLACEHOLDER" in cpp   # Rest des letzten Teils
    assert 'if (muss) return nicht("Teilansicht nicht möglich (" + grund + ")");' in cpp
    assert "TEIL_AUSRICHTUNG = uint64_t(64) << 10" in cpp and A.AUSRICHTUNG == 64 << 10


def test_python_plan_zeile_s_passt_zum_host_format(geteilt: dict) -> None:
    """Die S-Zeile, die `ggml.plan` schreibt, hat genau das Format, das plan_lesen im Host annimmt: 4 + 3k Felder, Summe = Bytes."""
    with A.Uds7Modell(geteilt["ziel"]) as m:
        for z in ggml.plan(m).splitlines():
            f = z.split("\t")
            if f[0] != "S":
                continue
            k = int(f[3])
            assert k >= 2 and len(f) == 4 + 3 * k and sum(int(x) for x in f[6::3]) == int(f[2])
            assert all(Path(p).is_file() for p in f[4::3])


@pytest.mark.skipif(not all(os.environ.get(v) for v in ("UDS7_GGML_HOST", "UDS7_GGML_LLAMA", "UDS7_GGML_TEST_ROH", "UDS7_GGML_TEST_TEILE"))
                    or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                    reason="Host Fassung 16, llama.cpp-Ordner, dasselbe Modell ungeteilt (UDS7_GGML_TEST_ROH) und geteilt "
                           "(UDS7_GGML_TEST_TEILE) und eine Karte nötig")
@mit_bibliothek
def test_host_geteilt_gleiche_tokens_und_teilansicht() -> None:
    """Am echten Modell (nach dem „ok“): geteilt und ungeteilt geben dieselben gierigen Token; die geteilten get_rows-Tensoren kommen
    als Teilansicht (P2 bleibt), nichts wird Teil für Teil kopiert, was roh und ausgerichtet liegt."""
    import subprocess
    import sys

    prog = ("import json, sys; from uds7modell import ggml\n"
            "g = ggml.laden(sys.argv[1], geraet='cuda:0', tempo={'ggml_ctx': 512})\n"
            "try:\n"
            "    e = g.erzeugen(list(range(1000, 1032)), optionen={'num_ctx': 512, 'num_predict': 8, 'temperature': 0})\n"
            "    print(json.dumps([e['ids'], g.tempo['geladen']]))\n"
            "finally:\n"
            "    g.close()\n")
    aus = []
    for v in ("UDS7_GGML_TEST_ROH", "UDS7_GGML_TEST_TEILE"):
        r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, os.environ[v]], capture_output=True, text=True, encoding="utf-8",
                           timeout=1800, check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        assert r.returncode == 0, r.stderr[-3000:]
        aus.append(json.loads(r.stdout.strip().splitlines()[-1]))
    assert aus[0][0] == aus[1][0]
    geladen = aus[1][1]
    assert geladen["tensoren_teilansicht"] >= 1 and geladen["bytes_datei_abbild"] >= aus[0][1]["bytes_datei_abbild"]
