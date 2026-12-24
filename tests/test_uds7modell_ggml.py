"""Tests des Rechenwegs ggml: GGUF-Kopf als Begleitdatei bzw. `ggml-kopf.uds7`, Tensortabelle gegen das Manifest,
Plan für den Host, Auswahl der RAM-Expertenschichten, Fehlerwege ohne Host. Nur CPU, kleines Probemodell aus `uds7modell_klein`.

Der Host selbst (nativ, llama.cpp extern) wird nur geprüft, wenn `UDS7_GGML_HOST` und `UDS7_GGML_LLAMA` gesetzt sind: dann ein
Trockenlauf ohne Lesen auf dem Rechner ist hier nicht möglich (das Probemodell hat keine vollständigen llama.cpp-Hyperparameter);
geprüft wird das Öffnen und die Fassung."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import ggml, konverter, lader, nativ, quellen
from uds7modell.fehler import QuellFehler, Uds7ModellFehler

torch.set_num_threads(1)


def test_cuda_vorladen_lokal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ggml, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.chdir(tmp_path)
    vorher = os.environ.get("PATH")
    dll = tmp_path / "ggml-cuda.dll"
    geladen = []
    backend = object()

    def laden(name: str) -> object:
        geladen.append(name)
        return backend

    monkeypatch.setattr(ggml, "c", SimpleNamespace(CDLL=laden))
    assert ggml._cuda_vorladen(Path(".")) is None
    dll.touch()
    assert ggml._cuda_vorladen(Path(".")) is backend
    assert geladen == [str(dll)]
    assert os.environ.get("PATH") == vorher


def test_cuda_vorladen_ohne_laufzeit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ggml-cuda.dll").touch()
    versuche = []

    def fehlt(name: str) -> None:
        versuche.append(name)
        raise OSError("keine CUDA-Laufzeit")

    monkeypatch.setattr(ggml, "c", SimpleNamespace(CDLL=fehlt))
    for system in ("linux", "win32"):
        monkeypatch.setattr(ggml, "sys", SimpleNamespace(platform=system))
        assert ggml._cuda_vorladen(tmp_path) is None
    assert len(versuche) == 1


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Q8_0-GGUF wie in test_uds7modell_gguf und daraus ein UDS7-Modell (Konverter mit Kopf als Begleitdatei)."""
    basis = tmp_path_factory.mktemp("ggml")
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
    aus = {"basis": basis, "hf": hf, "gguf": gguf, "tc": tc, "tokens": tokens}
    if GRUND is None:
        ziel = basis / "probe-q8-uds7"
        konverter.konvertieren(gguf, ziel, faeden=1, quantisiert=True, begleit_aus=hf, pruefakte=False)
        aus["modell"] = ziel
    return aus


def test_kopf_aus_gguf_ist_der_anfang_der_datei_und_tabelle_vollstaendig(probe: dict) -> None:
    kopf = ggml.kopf_aus_gguf(probe["gguf"])
    roh = Path(probe["gguf"]).read_bytes()
    assert roh[:len(kopf)] == kopf and kopf[:4] == b"GGUF"
    tab = ggml.kopf_tabelle(kopf)
    q = quellen.GgufQuelle(probe["gguf"], quantisiert=True)
    assert {t["name"] for t in tab} == set(q.tensoren)
    for t in tab:
        e = q.tensoren[t["name"]]
        assert (t["dtype"], tuple(t["form"]), t["bytes"]) == (e.dtype, e.form, e.bytes)
    # Kopf plus Tensoren (mit Ausrichtung) ergibt die Datei
    assert max(t["versatz"] + t["bytes"] for t in tab) + len(kopf) <= len(roh)
    assert q.begleit[quellen.GGUF_KOPF] == kopf
    q.close()


def test_kopf_tabelle_lehnt_abgeschnittenen_kopf_ab(probe: dict) -> None:
    kopf = ggml.kopf_aus_gguf(probe["gguf"])
    with pytest.raises(QuellFehler):
        ggml.kopf_tabelle(kopf[:len(kopf) // 2])
    with pytest.raises(QuellFehler):
        ggml.kopf_tabelle(b"XXXX" + kopf[4:])


@mit_bibliothek
def test_kopf_als_begleitdatei_und_plan(probe: dict) -> None:
    with A.Uds7Modell(probe["modell"]) as m:
        assert ggml.KOPF_BEGLEIT in m.manifest["begleit"]
        kopf, info = ggml.kopf_laden(m)
        assert kopf == ggml.kopf_aus_gguf(probe["gguf"]) and info["ort"].startswith(A.KERN)
        p = ggml.plan(m)
        zeilen = [z.split("\t") for z in p.strip().split("\n")]
        assert len(zeilen) == info["tensoren"]
        e = [z for z in zeilen if z[0] == "E"]
        assert len(e) == info["experten_tensoren"] == 3 * len(m.schichten_mit_experten())
        for z in e:
            assert Path(z[2]).name.startswith("pager-schicht-") and z[3] in A.ROLLEN and int(z[4]) == probe["tc"]["num_experts"]
        for z in (z for z in zeilen if z[0] == "T"):
            assert Path(z[2]).is_file() and z[3].startswith(A.TENSOR_PRAEFIX)
        # jede Expertenrolle zusammengesetzt = Quelltensor
        q = quellen.GgufQuelle(probe["gguf"], quantisiert=True)
        abl = m.ablage(m.schichten_mit_experten()[0])
        name = abl.index["quelltensoren"]["gate"]["name"]
        zus = np.concatenate([abl.experte(j)[0].reshape(-1).view(np.uint8) for j in range(abl.n)])
        assert np.array_equal(zus, np.asarray(q.roh(name)))
        q.close()


@mit_bibliothek
def test_kopf_ergaenzen_aussen_und_gegenproben(probe: dict, tmp_path: Path) -> None:
    ziel = tmp_path / ggml.KOPF_ARCHIV
    erg = ggml.kopf_ergaenzen(probe["modell"], probe["gguf"], ziel=ziel)
    assert erg["quelle"]["sha256_geprueft"] and erg["tabelle"]["tensoren"] > 0
    with A.Uds7Modell(probe["modell"]) as m:
        m.manifest["begleit"].pop(ggml.KOPF_BEGLEIT)            # wie ein älteres Modell ohne Begleitdatei
        kopf, info = ggml.kopf_laden(m, ziel)
        assert kopf == ggml.kopf_aus_gguf(probe["gguf"]) and info["ort"] == ggml.KOPF_ARCHIV
        with pytest.raises(Uds7ModellFehler, match="kein GGUF-Kopf"):
            ggml.kopf_laden(m, tmp_path / "fehlt.uds7")
        # verfälschte Tabelle (ein Tensortyp) fällt gegen das Manifest auf
        tab = ggml.kopf_tabelle(kopf)
        with pytest.raises(Uds7ModellFehler):
            ggml.tabelle_pruefen(m, kopf.replace(tab[0]["name"].encode("utf-8"), b"x" * len(tab[0]["name"]), 1))
    # andere Quelle (gleiche Größe, anderer Inhalt) wird abgelehnt
    falsch = tmp_path / "falsch.gguf"
    roh = bytearray(Path(probe["gguf"]).read_bytes())
    roh[-1] ^= 0xFF
    falsch.write_bytes(bytes(roh))
    with pytest.raises(Uds7ModellFehler, match="SHA-256"):
        ggml.kopf_ergaenzen(probe["modell"], falsch, ziel=tmp_path / "x.uds7")


def test_cpu_moe_waehlen_rechnet_von_vorn() -> None:
    g = {"rest.weight": 500, **{f"blk.{s}.ffn_up_exps.weight": 100 for s in range(4)}}
    assert ggml.cpu_moe_waehlen(g, 10**9, reserve_gb=0.0) == 0
    assert ggml.cpu_moe_waehlen(g, 700, reserve_gb=0.0) == 2
    assert ggml.cpu_moe_waehlen(g, 0, reserve_gb=0.0) == 4
    # Eingabe-Einbettungen bleiben im RAM und zählen nicht; ohne Expertenablage im Manifest (GGUF-Tensoren) trotzdem gewählt
    assert ggml.cpu_moe_waehlen({**g, "token_embd.weight": 10**12, "per_layer_token_embd.weight": 10**12}, 700, reserve_gb=0.0) == 2


def test_cpu_moe_waehlen_nextn_schicht() -> None:
    g = {"rest.weight": 500, **{f"blk.{s}.ffn_up_exps.weight": 100 for s in range(3)}, "blk.3.attn.weight": 50,
         "blk.3.ffn_up_exps.weight": 100}
    assert ggml.karten_bedarf(g, mtp_ab=3) == (500, {0: 100, 1: 100, 2: 100})   # nicht geladen: übersprungen
    assert ggml.karten_bedarf(g, mtp_ab=3, mtp_geladen=True) == (650, {0: 100, 1: 100, 2: 100})
    assert ggml.karten_bedarf(g, mtp_ab=3, mtp_geladen=True, mtp_ram=True) == (550, {0: 100, 1: 100, 2: 100})
    assert ggml.nextn_ab({"general.architecture": "x", "x.block_count": 41, "x.nextn_predict_layers": 1}) == 40
    assert ggml.nextn_ab({"general.architecture": "x", "x.block_count": 40}) is None


# qwen4 35B-A3B Q4_K_M (11.12.2026): Expertenbytes je Stammschicht (A = 522.190.848, B = 452.984.832), übrige Kartentensoren,
# Eingabe-Einbettungen und nextn-Schicht 40 aus dem Manifest; freier Kartenspeicher vor dem Laden auf der RTX 5060 Ti 16 GB
_QWEN4_EXPS = "AAAAABBABBABBABBABBABBABBABBABBABBAAAAAA"
_QWEN4_REST = 1_640_203_776
_QWEN4_FREI = 15_908_995_072


def _qwen4_probe() -> dict[str, int]:
    g = {"token_embd.weight": 286_064_640, "per_layer_token_embd.weight": 14_080_315_392, "rest.weight": _QWEN4_REST,
         "blk.40.attn.weight": 557_088_000 - 522_190_848, "blk.40.ffn_up_exps.weight": 522_190_848}
    g.update({f"blk.{s}.ffn_up_exps.weight": 522_190_848 if z == "A" else 452_984_832 for s, z in enumerate(_QWEN4_EXPS)})
    return g


def test_cpu_moe_waehlen_qwen4_16_gb() -> None:
    g = _qwen4_probe()
    fest, je = ggml.karten_bedarf(g, mtp_ab=40)
    # Gegenprobe am gemessenen Lauf: cpu_moe 13 ergab CUDA0-Modellpuffer 14.086,24 MiB (Ausrichtung je Tensor ausgenommen)
    assert abs(fest + sum(je[s] for s in range(13, 40)) - 14_086.24 * 2**20) < 2**20
    # cpu_moe 0 (vorher die automatische Wahl): 21,1 GB, mehr als die Karte frei hat
    assert fest + sum(je.values()) > _QWEN4_FREI
    n = ggml.cpu_moe_waehlen(g, _QWEN4_FREI, ggml.reserve_gb(ggml.BATCH), mtp_ab=40)
    assert n == 12
    # passt neben den gemessenen Puffern des Laufs mit Teilung 128 (KV 80 + 20, RS 63,09, Rechenpuffer 232,72 MiB)
    puffer = int((80 + 20 + 63.09 + 232.72) * 2**20)
    assert fest + sum(je[s] for s in range(n, 40)) + puffer <= _QWEN4_FREI
    assert fest + sum(je[s] for s in range(n - 1, 40)) + puffer > _QWEN4_FREI   # eine Schicht weniger passt nicht


@mit_bibliothek
def test_rechenweg_fehlerwege(probe: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(Uds7ModellFehler, match="rechenweg"):
        lader.laden(probe["modell"], tempo={"rechenweg": "unbekannt"})
    # cpu und vulkan sind seit der Erweiterung um Vulkan und CPU (12.12.2026) erlaubt; ein unbekanntes Gerät fällt vor dem Host auf
    with pytest.raises(Uds7ModellFehler, match="Gerät"):
        lader.laden(probe["modell"], geraet="rocm:0", tempo={"rechenweg": "ggml"})
    monkeypatch.delenv("UDS7_GGML_LLAMA", raising=False)
    monkeypatch.setattr(ggml, "_HOST", {})
    with pytest.raises(Uds7ModellFehler, match="Ordner von llama.cpp"):
        lader.laden(probe["modell"], geraet="cuda:0", tempo={"rechenweg": "ggml"})
    monkeypatch.setattr(ggml, "host_kandidaten", lambda pfad=None, ordner=None: [Path(probe["basis"]) / "fehlt.dll"])
    with pytest.raises(Uds7ModellFehler, match="nicht gefunden"):
        lader.laden(probe["modell"], geraet="cuda:0", tempo={"rechenweg": "ggml", "ggml_ordner": str(probe["basis"])})


@mit_bibliothek
def test_rechenweg_geraet_vulkan_und_cpu_vor_dem_laden(probe: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Erweiterung um Vulkan und CPU 12.12.2026: vulkan nur mit ggml-vulkan (ohne ggml-cuda) im Ordner von llama.cpp, cpu nur ohne sichtbare Karte --
    beides fällt auf, bevor ein Tensor gelesen wird (Host als Attrappe mit einer sichtbaren Karte)."""
    ordner = tmp_path / "llama"
    ordner.mkdir()
    (ordner / "ggml-cuda.dll").write_bytes(b"")

    def karten_eine(frei: Any, ges: Any, n: int) -> int:
        frei[0], ges[0] = 8 << 30, 16 << 30
        return 1

    attrappe = SimpleNamespace(_llama=str(ordner), u7g_karten=karten_eine)
    monkeypatch.setattr(ggml, "host", lambda pfad=None, llama_ordner=None: attrappe)
    with pytest.raises(Uds7ModellFehler, match="fehlt ggml-vulkan"):
        lader.laden(probe["modell"], geraet="vulkan:0", tempo={"rechenweg": "ggml"})
    with pytest.raises(Uds7ModellFehler, match="ohne sichtbare Karte"):
        lader.laden(probe["modell"], geraet="cpu", tempo={"rechenweg": "ggml"})


@pytest.mark.skipif(not (os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA")),
                    reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")
@mit_bibliothek
def test_host_oeffnen_und_fassung() -> None:
    # im Kindprozess: die ggml-DLLs des Hosts blieben sonst im Testprozess geladen, und llama_cpp (Test der GGUF-Quelle im selben
    # Arbeiter) bekäme danach eine ggml.dll mit anderen Exporten (WinError 127)
    import subprocess
    import sys

    prog = ("import json; from uds7modell import ggml; lib = ggml.host(); "
            "print(json.dumps([lib.u7g_fassung(), ggml.HOST_FASSUNG, isinstance(ggml.karten(lib), list)]))")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog], capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1"})   # keine Karte ansprechen
    assert r.returncode == 0, r.stderr[-2000:]
    fassung, erwartet, karten_liste = json.loads(r.stdout.strip().splitlines()[-1])
    assert fassung == erwartet and karten_liste


@mit_bibliothek
def test_cli_ggml_kopf(probe: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from uds7modell import cli

    ziel = tmp_path / "kopf" / ggml.KOPF_ARCHIV
    ziel.parent.mkdir()
    assert cli.main(["--json", "ggml-kopf", str(probe["modell"]), "--quelle", str(probe["gguf"]), "--ziel", str(ziel)]) == 0
    erg = json.loads(capsys.readouterr().out)
    assert erg["quelle"]["sha256_geprueft"] and ziel.is_file()
    assert cli.main(["ggml-kopf", str(probe["modell"]), "--quelle", str(tmp_path / "fehlt.gguf"), "--ziel", str(ziel)]) != 0


def test_kv_typ_und_reserve() -> None:
    assert ggml.kv_typ(None) == -1 and ggml.kv_typ("q8_0") == 8 and ggml.kv_typ("F16") == 1
    with pytest.raises(Uds7ModellFehler, match="ggml_kv"):
        ggml.kv_typ("q5_k")
    assert ggml.reserve_gb(256) < ggml.reserve_gb(512) == ggml.reserve_gb(2048) == ggml.RESERVE_GB


def _mtp_gguf(probe: dict, ziel: Path, *, ohne: str | None = None) -> Path:
    """MTP-GGUF wie `convert_hf_to_gguf --mtp` nach dem Filtern auf die NextN-Schicht: die Tensoren der letzten Probeschicht als
    Schicht L (= Schichtzahl des Stamms), block_count L + 1, nextn_predict_layers 1; ohne Einbettung und Kopf. `ohne`: diesen
    Tensor weglassen (Gegenprobe unvollständige Schicht)."""
    tc = probe["tc"]
    n = tc["num_hidden_layers"]
    _, _, tab, _ = ggml._kopf_teile(ggml.kopf_aus_gguf(probe["gguf"]))
    q = quellen.GgufQuelle(probe["gguf"], quantisiert=True)
    ten = {}
    for name, ne, typ, _ in tab:
        if name.startswith(f"blk.{n - 1}."):
            neu = f"blk.{n}." + name.split(".", 2)[2]
            if neu != ohne:
                ten[neu] = (np.array(q.roh(name)), typ, tuple(reversed(ne)))
    q.close()
    md = K.gguf_metadaten(tc) | {"qwen35moe.block_count": n + 1, "qwen35moe.nextn_predict_layers": 1}
    return K.gguf_schreiben(ziel, ten, arch="qwen35moe", lizenz="apache-2.0", tokens=probe["tokens"],
                            metadaten=md)


@mit_bibliothek
def test_mtp_schicht_konvertieren_und_kopf_ergaenzen(probe: dict, tmp_path: Path) -> None:
    n = probe["tc"]["num_hidden_layers"]
    gguf = _mtp_gguf(probe, tmp_path / "mtp.gguf")
    ziel = tmp_path / "mtp-uds7"
    erg = konverter.konvertieren(gguf, ziel, faeden=1, quantisiert=True, begleit_aus=probe["hf"], pruefakte=False)
    assert erg["rundreise"]["bitgleich"] and erg["rundreise"]["experten_tensoren"] == 3
    with A.Uds7Modell(probe["modell"]) as m1, A.Uds7Modell(ziel) as m2:
        assert m2.schichten_mit_experten() == [n]
        k1, i1 = ggml.kopf_laden(m1)
        k2, i2 = ggml.kopf_laden(m2)
        k = ggml.kopf_mit_mtp(k1, k2)
        tab = ggml.kopf_tabelle(k)
        assert len(tab) == i1["tensoren"] + i2["tensoren"]
        _, kv, _, ausr = ggml._kopf_teile(k)
        w = {a: x for a, _, x in kv}
        assert w["qwen35moe.block_count"] == n + 1 and w["qwen35moe.nextn_predict_layers"] == 1
        pos = 0
        for t in tab:   # Versätze fortlaufend, wie gguf_init_from_buffer sie prüft
            assert t["versatz"] == pos
            pos += (t["bytes"] + ausr - 1) // ausr * ausr
        p = ggml.plan(m1) + ggml.plan(m2)
        assert p.count("\n") == len(tab)
        # Gegenproben: Stamm als MTP (Tensoren außerhalb der NextN-Schicht), zweimal ergänzt
        with pytest.raises(Uds7ModellFehler, match="block_count|NextN"):
            ggml.kopf_mit_mtp(k1, k1)
        with pytest.raises(Uds7ModellFehler):
            ggml.kopf_mit_mtp(k, k2)


@mit_bibliothek
def test_mtp_schicht_unvollstaendig_abgelehnt(probe: dict, tmp_path: Path) -> None:
    n = probe["tc"]["num_hidden_layers"]
    gguf = _mtp_gguf(probe, tmp_path / "mtp-teil.gguf", ohne=f"blk.{n}.ffn_up_exps.weight")
    with pytest.raises(Exception, match="ffn_up_exps"):
        konverter.konvertieren(gguf, tmp_path / "mtp-teil-uds7", faeden=1, quantisiert=True, begleit_aus=probe["hf"], pruefakte=False)


@pytest.mark.skipif(not all(os.environ.get(v) for v in ("UDS7_GGML_HOST", "UDS7_GGML_LLAMA", "UDS7_GGML_TEST_ROH"))
                    or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                    reason="Host, llama.cpp-Ordner, ein Modell (UDS7_GGML_TEST_ROH) und eine Karte nötig")
@mit_bibliothek
def test_host_prompt_laenger_als_n_batch() -> None:
    """Befund 11.12.2026: u7g_prefill gab den ganzen Prompt als einen Stapel an llama_decode; länger als n_batch brach er ab
    („n_tokens exceeds n_batch“). Seit Fassung 9 in Stücken von n_batch: ein Prompt von 100 Token mit n_batch 16 läuft durch."""
    import subprocess
    import sys

    prog = ("import json, sys; from uds7modell import ggml\n"
            "g = ggml.laden(sys.argv[1], geraet='cuda:0', tempo={'ggml_ctx': 512, 'ggml_batch': 16})\n"
            "try:\n"
            "    e = g.erzeugen(list(range(1000, 1100)), optionen={'num_ctx': 512, 'num_predict': 4, 'temperature': 0})\n"
            "    print(json.dumps([e['tokens_prompt'], e['ids']]))\n"
            "finally:\n"
            "    g.close()\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, os.environ["UDS7_GGML_TEST_ROH"]], capture_output=True, text=True,
                       encoding="utf-8", timeout=600, check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert r.returncode == 0, r.stderr[-3000:]
    n_prompt, ids = json.loads(r.stdout.strip().splitlines()[-1])
    assert n_prompt == 100 and len(ids) == 4
