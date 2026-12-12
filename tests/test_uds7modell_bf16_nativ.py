"""BF16 vollständig nativ: GGUF-Kopf eines safetensors-Modells ohne Vorlage (`ggml_hf.kopf_erzeugen`), Planzeile V (Host Fassung 18: geteilte BF16-Quelle,
nativ umgeformt), Rechenweg-Vorgabe `auto` und der ganze Weg auf der CPU gegen den eigenen Python-Rechenweg.

Der Host-Lauf nur mit `UDS7_GGML_HOST` (Fassung 18) und `UDS7_GGML_LLAMA` (Kindprozess ohne Karte); der Vergleich mit dem Kopf aus
der Vorlage nur mit `UDS7_BF16_MODELL` und `UDS7_BF16_VORLAGE` (ggml-kopf.uds7 einer GGUF desselben Grundmodells)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import ggml, ggml_hf, konverter, lader, nativ
from uds7modell.fehler import Uds7ModellFehler
from uds7modell.ggml import _kopf_teile


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")
#: breit genug, dass in_proj_qkv (1536 x 512), in_proj_z (1024 x 512) und out_proj (512 x 1024) mindestens 1 MiB haben und bei der
#: kleinsten Dateigrenze geteilt werden (Planzeile V), die Expertenablage einer Schicht aber darunter bleibt; llama.cpp (qwen35moe)
#: verlangt gleiche Kopfbreite für K und V im DeltaNet (ssm.state_size = linear_key_head_dim = linear_value_head_dim)
BREIT = {"hidden_size": 512, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_num_value_heads": 8,
         "max_position_embeddings": 4096}
MIB = 1 << 20


@pytest.fixture(scope="module")
def hf(tmp_path_factory: pytest.TempPathFactory) -> dict:
    basis = tmp_path_factory.mktemp("bf16nativ")
    quelle = K.bauen(basis / "q", moe=8, geteilt=16, konfig=BREIT, qwen_tokenizer=True)
    aus = {"basis": basis, "quelle": quelle}
    if GRUND is None:
        konverter.konvertieren(quelle, basis / "m", faeden=1, pruefakte=False, max_datei=MIB)
        aus["modell"] = basis / "m"
    return aus


def _kv(kopf: bytes) -> dict:
    return {k: w for k, _, w in _kopf_teile(kopf)[1]}


@mit_bibliothek
def test_kopf_erzeugen_ohne_vorlage(hf: dict) -> None:
    """Schlüssel aus config.json/tokenizer.json wie llama.cpp sie für qwen35moe braucht, Tabelle gleich der Abbildung, Rücklesen geprüft;
    die Größen gegen die unabhängige Fassung des Testmodells (`uds7modell_klein.gguf_metadaten`)."""
    with A.Uds7Modell(hf["modell"]) as m:
        kopf, z = ggml_hf.kopf_erzeugen(m)
        soll = ggml_hf.eintraege(m)
        tc = ggml_hf.text_konfiguration(m)
    kv = _kv(kopf)
    for k, w in K.gguf_metadaten(tc).items():
        if k.startswith("qwen35moe."):
            assert kv[k] == pytest.approx(w), k
    assert kv["general.architecture"] == "qwen35moe" and kv["general.file_type"] == ggml_hf.FTYPE_BF16
    assert kv["tokenizer.ggml.pre"] == "qwen35" and kv["tokenizer.ggml.model"] == "gpt2"
    assert len(kv["tokenizer.ggml.tokens"]) == tc["vocab_size"] == len(kv["tokenizer.ggml.token_type"])
    nr = {t: i for i, t in enumerate(kv["tokenizer.ggml.tokens"])}
    assert kv["tokenizer.ggml.eos_token_id"] == nr["<|im_end|>"] and kv["tokenizer.ggml.token_type"][nr["<|im_end|>"]] == 3
    assert kv["tokenizer.ggml.tokens"][-1] == f"[PAD{tc['vocab_size'] - 1}]" and kv["tokenizer.ggml.token_type"][-1] == 5
    assert kv["tokenizer.chat_template"] == K.VORLAGE
    tab = {t["name"]: t for t in ggml.kopf_tabelle(kopf)}
    assert set(tab) == set(soll) and z["tensoren"] == len(soll)
    assert all((tab[n]["dtype"], tab[n]["form"], tab[n]["bytes"]) == (e["dtype"], e["form"], e["bytes"]) for n, e in soll.items())
    assert z["arten"].get("V", 0) >= 3   # geteilt und umgeformt: Planzeile V


@mit_bibliothek
def test_kopf_erzeugen_lehnt_ab(hf: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unbekannter Vortokenisierer (Byte-BPE ohne Split), fehlende Größe und V-Köpfe breiter als K-Köpfe (llama.cpp rechnet das nicht):
    Fehler mit Grund, kein geschätzter Kopf; `kopf_moeglich` nennt denselben Grund (Wahl des Rechenwegs)."""
    q = K.bauen(tmp_path / "q", moe=8, geteilt=8, konfig={"max_position_embeddings": 4096, "linear_key_head_dim": 8})
    konverter.konvertieren(q, tmp_path / "m", faeden=1, pruefakte=False)
    with A.Uds7Modell(tmp_path / "m") as m:
        with pytest.raises(Uds7ModellFehler, match="Vortokenisierer"):
            ggml_hf.kopf_erzeugen(m)
        assert "Vortokenisierer" in (ggml_hf.kopf_moeglich(m) or "")
    with A.Uds7Modell(hf["modell"]) as m:
        assert ggml_hf.kopf_moeglich(m) is None
    echt = ggml_hf.text_konfiguration
    for weg, wert, wort in (("rms_norm_eps", None, "rms_norm_eps"), ("linear_value_head_dim", 64, "linear_key_head_dim")):
        monkeypatch.setattr(ggml_hf, "text_konfiguration",
                            lambda m, w=weg, x=wert: {**{k: v for k, v in echt(m).items() if k != w}, **({w: x} if x else {})})
        with A.Uds7Modell(hf["modell"]) as m, pytest.raises(Uds7ModellFehler, match=wort):
            ggml_hf.kopf_erzeugen(m)


@mit_bibliothek
def test_plan_zeile_v_und_alter_host(hf: dict) -> None:
    """Geteilte und umgeformte BF16-Quellen werden Zeile V mit allen Teilen; Host-Fassung 16 kennt V nicht: Fehler statt Plan."""
    with A.Uds7Modell(hf["modell"]) as m:
        soll = ggml_hf.eintraege(m)
        p = ggml.plan(m)
        with pytest.raises(Uds7ModellFehler, match="Host-Fassung 18"):
            ggml.plan(m, host_fassung=17)
    v = {n: e for n, e in soll.items() if e["art"] == "V"}
    assert {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight"} <= set(v)
    for n, e in v.items():
        zeile = next(z for z in p.splitlines() if z.split("\t")[:2] == ["V", n]).split("\t")
        k = int(zeile[4])
        assert zeile[2] == str(e["bytes_quelle"]) and zeile[3] == e["op"] and len(zeile) == 5 + 3 * k and k == len(e["teile"]) >= 2
        assert sum(int(zeile[7 + 3 * i]) for i in range(k)) == e["bytes_quelle"]


@pytest.mark.rechenweg_auto
@mit_bibliothek
def test_rechenweg_auto(hf: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Vorgabe (None, gleich "auto"): ohne llama.cpp oder Host der eigene Weg mit Grund (im Stand), mit beiden ggml für ein
    safetensors-Modell ohne GGUF-Kopf (Kopf aus den Begleitdateien)."""
    monkeypatch.delenv("UDS7_GGML_LLAMA", raising=False)
    monkeypatch.delenv("UDS7_GGML_HOST", raising=False)
    assert lader.TEMPO_VORGABE["rechenweg"] is None and "auto" in lader.RECHENWEGE
    for vorgabe in (None, "auto"):
        weg, grund = lader.rechenweg_waehlen(hf["modell"], {"rechenweg": vorgabe}, "cuda:0")
        assert weg == "eigen" and "llama.cpp" in grund
        (tmp_path / "llama").mkdir(exist_ok=True)
        t = {"rechenweg": vorgabe, "ggml_ordner": str(tmp_path / "llama"), "ggml_host": str(tmp_path / "fehlt.dll")}
        weg, grund = lader.rechenweg_waehlen(hf["modell"], t, "cuda:0")
        assert weg == "eigen" and "Host" in grund
        (tmp_path / "host.dll").write_bytes(b"")
        weg, grund = lader.rechenweg_waehlen(hf["modell"], {**t, "ggml_host": str(tmp_path / "host.dll")}, "cuda:0")
        assert weg == "ggml" and "safetensors" in grund
        # ein ausdrücklich genannter Kopf, der fehlt: kein Kopf aus den Begleitdateien, sondern der eigene Weg mit Grund
        weg, grund = lader.rechenweg_waehlen(hf["modell"], {**t, "ggml_host": str(tmp_path / "host.dll"),
                                                            "ggml_kopf": str(tmp_path / "fehlt.uds7")}, "cuda:0")
        assert weg == "eigen" and "GGUF-Kopf" in grund
    g = lader.laden(hf["modell"])
    try:
        assert g.tempo["rechenweg_wahl"]["weg"] == "eigen" and g.tempo["rechenweg_wahl"]["vorgabe"] == "auto"
    finally:
        g.close()


@mit_bibliothek
def test_cli_ggml_kopf_ohne_quelle(hf: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`ggml-kopf <modell>` ohne --quelle legt für ein safetensors-Modell den erzeugten Kopf ab; kopf_laden nimmt ihn (gleiche Bytes)."""
    from uds7modell import cli

    ziel = tmp_path / "kopf.uds7"
    assert cli.main(["--json", "ggml-kopf", str(hf["modell"]), "--ziel", str(ziel)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["tabelle"]["vortokenisierer"] == "qwen35" and ziel.is_file()
    with A.Uds7Modell(hf["modell"]) as m:
        a, ia = ggml.kopf_laden(m, ziel)
        b, ib = ggml.kopf_laden(m)
    assert a == b and ia["ort"] == "kopf.uds7" and ib["ort"].startswith("erzeugt")


HOST_DA = bool(os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA"))


def _ende_zu_ende(quelle: Path, modell: Path, tmp_path: Path) -> dict:
    """Der ganze BF16-Weg nativ auf der CPU (Kindprozess, keine Karte): Vorgabe auto wählt ggml, Kopf ohne Vorlage, Zeilen U und V im
    Host umgeformt. Bezug 1: dieselben Gewichte als BF16-GGUF-Datei, unabhängig geschrieben (`uds7modell_klein.gguf_aus_gewichte`
    mit bf16, wie convert_hf_to_gguf --outtype bf16) und über denselben Host aus der Datei gerechnet -- Logits bitgleich. Bezug 2: der
    eigene Python-Rechenweg (float32) -- argmax je Schritt gleich; die Logits weichen ab, weil ggml-cpu BF16-Gewichte mit auf BF16
    gerundeten Aktivierungen rechnet (ggml-cpu.c, type_traits_cpu[GGML_TYPE_BF16].vec_dot_type = GGML_TYPE_BF16)."""
    tc = json.loads((quelle / "config.json").read_text(encoding="utf-8"))["text_config"]
    dicht = "num_experts" not in tc
    w = K.gewichte_dicht(tc) if dicht else K.gewichte(tc)
    with A.Uds7Modell(modell) as m:
        kv = _kv(ggml_hf.kopf_erzeugen(m)[0])
    # llama.cpp liest die Größen als u32 (der Probeschreiber legt Ganzzahlen sonst als i32 ab)
    u32 = {k: np.uint32(v) for k, v in K.gguf_metadaten(tc).items() if isinstance(v, int) and not isinstance(v, bool)}
    gguf = K.gguf_aus_gewichte(tmp_path / "bezug-bf16.gguf", tc, w, tokens=kv["tokenizer.ggml.tokens"], bf16=True,
                               metadaten={**u32, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35",
                                          ("qwen35." if dicht else "qwen35moe.") + "context_length":
                                              np.uint32(tc["max_position_embeddings"])})
    del w
    prog = (
        "import json, sys, numpy as np, torch; torch.set_num_threads(1); from uds7modell import lader, gegenprobe\n"
        "g = lader.laden(sys.argv[1], geraet='cpu'); wahl = g.tempo['rechenweg_wahl']\n"
        "ids = g.tok.kodieren('Hallo Welt, 17 * 23 = ?')\n"
        "e = g.erzeugen(ids, optionen={'temperature': 0, 'num_predict': 6, 'num_ctx': 256}, logit_schritte=6)\n"
        "nat = np.asarray(e['logits'], dtype=np.float64); aus = list(e['ids']); g.close()\n"
        "lauf = gegenprobe.logits_lauf(sys.argv[1], sys.argv[3], geraet='cpu', prompts=['Hallo Welt, 17 * 23 = ?', 'Eins zwei drei'],\n"
        "                              schritte=6, gguf=sys.argv[2], n_ctx=256)\n"
        "p = lader.laden(sys.argv[1], geraet='cpu', tempo={'rechenweg': 'eigen'})\n"
        "with torch.no_grad():\n"
        "    ref = p.netz.vorwaerts(list(ids) + aus[:-1], alle=True).double().cpu().numpy()[len(ids) - 1:]\n"
        "p.close()\n"
        "n = min(len(nat), len(ref)); d = np.abs(nat[:n] - ref[:n]).max(axis=1); s = np.abs(ref[:n]).max(axis=1)\n"
        "print(json.dumps({'wahl': wahl, 'schritte': n, 'argmax_gleich': [int(a) == int(b) for a, b in zip(nat[:n].argmax(1), ref[:n].argmax(1))],\n"
        "                  'rel_eigen': (d / s).tolist(), 'aus': aus, 'max_abs': d.tolist(),\n"
        "                  'luecke': [float(r.max() - r[int(a)]) for r, a in zip(ref[:n], nat[:n].argmax(1))],\n"
        "                  'datei': [{k: x[k] for k in ('ids_gleich', 'logits_bitgleich', 'max_abs')} for x in lauf['gguf']['laeufe']]}))\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, str(modell), str(gguf), str(tmp_path / "lauf")],
                       capture_output=True, text=True, encoding="utf-8", timeout=600, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1", "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    erg = json.loads(r.stdout.strip().splitlines()[-1])
    (tmp_path / "ergebnis.json").write_text(json.dumps(erg, indent=1), encoding="utf-8")
    assert erg["wahl"]["weg"] == "ggml" and erg["wahl"]["vorgabe"] == "auto", erg["wahl"]
    assert len(erg["datei"]) == 2 and all(x["ids_gleich"] and x["logits_bitgleich"] for x in erg["datei"]), erg["datei"]
    # argmax gleich dem eigenen Weg; weicht er ab, liegt die Wahl von ggml im eigenen Weg höchstens um die gemessene Abweichung
    # (BF16-Aktivierungen) unter dem Maximum -- ein Gleichstand innerhalb der Rundung, kein Rechenfehler
    assert erg["schritte"] == 6 and sum(erg["argmax_gleich"]) >= 5, erg
    assert all(g or lu <= 2 * d for g, lu, d in zip(erg["argmax_gleich"], erg["luecke"], erg["max_abs"])), erg
    return erg


@pytest.mark.skipif(not HOST_DA, reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")
@mit_bibliothek
def test_host_bf16_ende_zu_ende_cpu(hf: dict, tmp_path: Path) -> None:
    """MoE (qwen3_5_moe -> qwen35moe) mit Teilarchiven (Zeilen U und V)."""
    _ende_zu_ende(hf["quelle"], hf["modell"], tmp_path)


@pytest.fixture(scope="module")
def dicht(tmp_path_factory: pytest.TempPathFactory) -> dict:
    basis = tmp_path_factory.mktemp("bf16dicht")
    quelle = K.bauen(basis / "q", dicht=96, konfig=BREIT, qwen_tokenizer=True)
    aus = {"basis": basis, "quelle": quelle}
    if GRUND is None:
        konverter.konvertieren(quelle, basis / "m", faeden=1, pruefakte=False, max_datei=MIB)
        aus["modell"] = basis / "m"
    return aus


@mit_bibliothek
def test_dicht_kopf_und_plan(dicht: dict) -> None:
    """Dichtes qwen3_5 -> GGUF qwen35: Größen wie `uds7modell_klein.gguf_metadaten` (feed_forward_length, keine Expertenschlüssel),
    ffn_gate/up/down je Schicht unverändert (T), keine Zeile E; Tabelle gleich der Abbildung; Wahl des Rechenwegs möglich."""
    with A.Uds7Modell(dicht["modell"]) as m:
        assert ggml_hf.familie(m) == "qwen35" and ggml_hf.kopf_moeglich(m) is None
        kopf, z = ggml_hf.kopf_erzeugen(m)
        soll = ggml_hf.eintraege(m)
        tc = ggml_hf.text_konfiguration(m)
        p = ggml.plan(m)
    kv = _kv(kopf)
    for k, w in K.gguf_metadaten(tc).items():
        if k.startswith("qwen35."):
            assert kv[k] == pytest.approx(w), k
    assert kv["general.architecture"] == "qwen35" and not any("expert" in k for k in kv)
    assert kv["qwen35.feed_forward_length"] == 96
    for s in range(tc["num_hidden_layers"]):
        for r in ("gate", "up", "down"):
            assert soll[f"blk.{s}.ffn_{r}.weight"]["art"] in ("T", "S") and soll[f"blk.{s}.ffn_{r}.weight"]["typ"] == ggml_hf.TYP_BF16
    assert "E" not in z["arten"] and not any(z.startswith("E\t") for z in p.splitlines())
    tab = {t["name"]: t for t in ggml.kopf_tabelle(kopf)}
    assert set(tab) == set(soll)


@pytest.mark.skipif(not HOST_DA, reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")
@mit_bibliothek
def test_host_bf16_dicht_ende_zu_ende_cpu(dicht: dict, tmp_path: Path) -> None:
    """Dicht (qwen3_5 -> qwen35): derselbe Weg und dieselben Bezüge wie beim MoE."""
    _ende_zu_ende(dicht["quelle"], dicht["modell"], tmp_path)


BF16 = os.environ.get("UDS7_BF16_MODELL")
VORLAGE_KOPF = os.environ.get("UDS7_BF16_VORLAGE")


@pytest.mark.skipif(not (BF16 and VORLAGE_KOPF and Path(BF16).is_dir() and Path(VORLAGE_KOPF).is_file()),
                    reason="echtes BF16-Modell oder Vorlage-Kopf nicht gesetzt (UDS7_BF16_MODELL, UDS7_BF16_VORLAGE)")
def test_echter_kopf_ohne_vorlage_gleich_der_vorlage() -> None:
    """Qwen3.6-35B-A3B BF16: jeder Schlüssel, den llama.cpp liest (Größen, Tokens, Typen, Merges, Vortokenisierer, eos/bos, add_bos),
    bytegleich zum Kopf aus der GGUF-Vorlage, Tabelle gleich. Anders nur: padding_token_id (Vorlage von Unsloth 248055, hier wie
    convert_hf_to_gguf aus tokenizer_config.json 248044), die Chat-Vorlage (Unsloth-Fassung; der Lader baut den Prompt aus
    chat_template.jinja des Modells) und Angaben unter general.* der Vorlage."""
    with nativ.Archiv(VORLAGE_KOPF) as a:
        alt = a.lesen(ggml.KOPF_BEGLEIT)
    with A.Uds7Modell(BF16, pruefe_dateien=False) as m:
        neu, _ = ggml_hf.kopf_erzeugen(m)
    roh_a = {k: r[8 + len(k.encode()):] for k, r, _ in _kopf_teile(alt)[1]}
    roh_n = {k: r[8 + len(k.encode()):] for k, r, _ in _kopf_teile(neu)[1]}
    erlaubt = {"tokenizer.ggml.padding_token_id", "tokenizer.chat_template"}
    for k, r in roh_a.items():
        if k.startswith("general.") and k not in ("general.architecture", "general.file_type", "general.quantization_version"):
            continue
        if k not in erlaubt:
            assert roh_n.get(k) == r, k
    assert set(roh_n) - set(roh_a) == set()
    assert {(n, tuple(ne), t) for n, ne, t, _ in _kopf_teile(alt)[2]} == {(n, tuple(ne), t) for n, ne, t, _ in _kopf_teile(neu)[2]}


def test_faeden_vorgabe_cpu_rechnet_mit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fäden-Vorgabe: sobald die CPU mitrechnet -- Experten im RAM (cpu_moe > 0), Teilung oder Gerät cpu --
    logische Kerne - FAEDEN_ABZUG; rechnet allein die Karte, bleibt die Vorgabe von llama.cpp (0). Vorgegeben bleibt vorgegeben."""
    monkeypatch.setattr(ggml.os, "cpu_count", lambda: 18)
    assert ggml.faeden_vorgabe(None, -1, 33) == 14 and ggml.faeden_vorgabe(None, -1, 0, True) == 14
    assert ggml.faeden_vorgabe(None, -1, 0) == 0 and ggml.faeden_vorgabe(None, -1) == 0
    assert ggml.faeden_vorgabe(9, -1, 33) == 9 and ggml.faeden_vorgabe(None, 5, 0) == 14


def test_moe_cache_vorgabe_nach_kartenbus() -> None:
    """Expertencache ohne Angabe nur ab MOE_CACHE_LINK_GBS; Karte 1 (Gen4 x4) und Karte 0 (Gen5 x8) aus, Gen5 x16 frei; unbekannter
    Bus aus; vorgegeben bleibt (auch "aus")."""
    def link(gen: int, breite: int) -> dict:
        return {"gen": gen, "breite": breite, "gbs": round(ggml.PCIE_LANE_GBS[gen] * breite, 2)}

    w, grund = ggml.moe_cache_auto({}, link(4, 4))
    assert w is None and grund.startswith("aus: Kartenbus 7.88 GB/s")
    assert ggml.moe_cache_auto({}, link(5, 8))[0] is None
    w, grund = ggml.moe_cache_auto({}, link(5, 16))
    assert w == "frei" and "63.01 GB/s" in grund
    assert ggml.moe_cache_auto({}, {"gbs": None, "grund": "x"})[0] is None
    assert ggml.moe_cache_auto({"ggml_moe_cache": "frei"}, link(4, 4)) == ("frei", "vorgegeben")
    assert ggml.moe_cache_vorgabe({"ggml_moe_cache": "aus"})[0] == 0 and ggml.moe_cache_vorgabe({"ggml_moe_cache": "frei"})[0] == -1


def test_karte_link_ohne_kennung() -> None:
    """Liefert der Host keine Kennung (ggml ohne device_id) oder fehlt die Funktion, ist die Bandbreite unbekannt, kein Fehler."""
    class OhneKennung:
        def u7g_karte_kennung(self, karte: int, puffer: object, n: int) -> int:
            return 0

    assert ggml.karte_link(OhneKennung(), 0)["gbs"] is None and ggml.karte_link(object(), 0)["gbs"] is None


@pytest.mark.skipif(not (os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA")) or os.environ.get("CUDA_VISIBLE_DEVICES") == "-1",
                    reason="braucht Host, llama.cpp und eine sichtbare Karte")
def test_karte_link_echt() -> None:
    """Echte Karte: Kennung als PCI-Bus-ID, Generation und Breite aus nvidia-smi, Bandbreite > 0."""
    lib = ggml.host(os.environ["UDS7_GGML_HOST"], os.environ["UDS7_GGML_LLAMA"])
    li = ggml.karte_link(lib, 0)
    assert li["kennung"].count(":") == 2 and li["gbs"] and li["gbs"] > 0, li


def test_op_offload_nach_kartenbus() -> None:
    """Experten ohne Cache im RAM und schmaler oder unbekannter Bus: op_offload aus (Prefill ab 32 Token rechnet die CPU); mit Cache, ohne
    Experten im RAM oder breitem Bus Vorgabe von llama.cpp (-1); vorgegeben bleibt."""
    schmal = {"gbs": 7.88}
    w, grund = ggml.op_offload_auto({}, schmal, 33, 0)
    assert w == 0 and grund.startswith("aus: 33 Schichten")
    assert ggml.op_offload_auto({}, {"gbs": None}, 33, 0)[0] == 0
    assert ggml.op_offload_auto({}, schmal, 33, 1024)[0] == -1
    assert ggml.op_offload_auto({}, schmal, 0, 0)[0] == -1
    assert ggml.op_offload_auto({}, {"gbs": 63.01}, 33, 0)[0] == -1
    assert ggml.op_offload_auto({"ggml_op_offload": True}, schmal, 33, 0) == (1, "vorgegeben")
    assert ggml.op_offload_auto({"ggml_op_offload": False}, {"gbs": 63.01}, 0, 0) == (0, "vorgegeben")


def test_vorlauf_token() -> None:
    """Vorlauf nach dem Laden: ohne Angabe VORLAUF_TOKEN (mindestens 32, damit der Graph der Stapelgröße entsteht), aus mit 'aus' oder 0."""
    assert ggml.vorlauf_token({}) == ggml.VORLAUF_TOKEN >= 32
    assert ggml.vorlauf_token({"ggml_vorlauf": "aus"}) == 0 and ggml.vorlauf_token({"ggml_vorlauf": 0}) == 0
    assert ggml.vorlauf_token({"ggml_vorlauf": 64}) == 64
    assert "ggml_vorlauf" in lader.TEMPO_VORGABE and "ggml_op_offload" in lader.TEMPO_VORGABE


def test_token_rate_wie_ollama() -> None:
    """Erzeugungsrate wie Ollama (eval_count): ein erzeugtes Ende-Token zählt mit, ein Abbruch nach Länge nicht; Text-Token getrennt."""
    r = lader.token_rate(3, 1, 0.15)
    assert r["tokens_erzeugt"] == 4 and r["token_je_s"] == round(4 / 0.15, 3) and r["token_je_s_text"] == 20.0
    r = lader.token_rate(128, 0, 6.4)
    assert r["tokens_erzeugt"] == 128 and r["token_je_s"] == r["token_je_s_text"] == 20.0
    assert lader.token_rate(0, 1, 0.1)["token_je_s"] == 0.0
