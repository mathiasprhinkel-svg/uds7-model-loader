"""Schichtteilung dichter Modelle und Rechenweg-Vorgabe.

Anlass: qwen3.8:27b Q4_K_M brauchte laut Lader rund 15.449 MiB, frei waren 15.172 MiB; der Host setzte n_gpu_layers -1 und lud ohne
Warnung über die Karte hinaus (Windows legte 1,1-1,3 GB in den gemeinsamen Speicher, 3,1 Token/s gegen Ollama 19-20). Die Wahl der
Schichtzahl ist eine reine Funktion (`ggml.gpu_schichten_waehlen`), der Host setzt sie ab Fassung 17 (`u7g_gpu_schichten_setzen`)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from uds7modell import ggml, lader
from uds7modell.fehler import Uds7ModellFehler

#: GGUF-Metadaten von qwen3.8:27b (Ollama-Blob f5f1dd89…, gelesen am 12.12.2026 aus quelle/gguf_metadaten.json), ohne Vokabel
QWEN38_MD: dict[str, Any] = {
    "general.architecture": "qwen35", "qwen35.block_count": 65, "qwen35.nextn_predict_layers": 1, "qwen35.embedding_length": 5120,
    "qwen35.attention.head_count": 24, "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
    "qwen35.attention.value_length": 256, "qwen35.full_attention_interval": 4, "qwen35.ssm.conv_kernel": 4,
    "qwen35.ssm.state_size": 128, "qwen35.ssm.group_count": 16, "qwen35.ssm.inner_size": 6144}


def _gpu(n_schichten: int, g: int) -> list[int]:
    """Schichten auf der Karte nach llama.cpp (llama-model.cpp: i_gpu_start = n_layer + 1 - n_gpu_layers; Index n_layer = Ausgabe)."""
    start = max(n_schichten + 1 - (n_schichten + 1 if g < 0 else g), 0)
    return list(range(start, n_schichten + 1))


def _klein() -> dict[str, int]:
    g = {"token_embd.weight": 10**9, "output.weight": 90, "output_norm.weight": 10, "blk.4.attn_q.weight": 50}
    g.update({f"blk.{s}.ffn_up.weight": 100 for s in range(4)})
    return g


def test_kontext_bedarf_qwen38_gegen_ollama_protokoll() -> None:
    # K/V: 16 Aufmerksamkeitsschichten (64 / 4) × 4096 × 4 × (256 + 256) × 2 B = 256,00 MiB wie 'llama_kv_cache: size = 256.00 MiB'
    kv = 16 * 4096 * 4 * 512 * 2
    assert kv == 256 * 2**20
    rek = 48 * (128 * 6144 * 4 + 3 * (6144 + 2 * 16 * 128) * 4)
    assert ggml.kontext_bedarf(QWEN38_MD, 4096) == kv + rek
    assert ggml.kontext_bedarf(QWEN38_MD, 4096, "q8_0") == int(kv * 34 / 64) + rek
    assert ggml.kontext_bedarf(QWEN38_MD, 4096, n_rs=3) == kv + rek + 3 * 48 * 3 * (6144 + 4096) * 4
    assert ggml.kontext_bedarf({}, 4096) == 0
    with pytest.raises(Uds7ModellFehler, match="ggml_kv"):
        ggml.kontext_bedarf(QWEN38_MD, 4096, "q5_9")


def test_gpu_schichten_passt_ganz() -> None:
    assert ggml.gpu_schichten_waehlen(_klein(), 500, 0, n_schichten=5, mtp_ab=4) == -1   # 100 + 4 × 100, nextn ungeladen
    assert ggml.gpu_schichten_waehlen(_klein(), 499, 0, n_schichten=5, mtp_ab=4) == 5


def test_gpu_schichten_teilt_von_vorn_und_haelt_die_ausgabe_auf_der_karte() -> None:
    for frei, n_cpu in ((450, 1), (250, 3), (100, 4)):
        g = ggml.gpu_schichten_waehlen(_klein(), frei, 0, n_schichten=5, mtp_ab=4)
        assert g == 5 + 1 - n_cpu
        karte = _gpu(5, g)
        assert 5 in karte and min(karte) == n_cpu                            # Ausgabe (Index 5) bleibt, vorn rechnet die CPU
        assert 100 + sum(100 for s in karte if s < 4) <= frei                 # was auf der Karte liegt, passt


def test_gpu_schichten_fehler_wenn_selbst_die_ausgabe_nicht_passt() -> None:
    with pytest.raises(Uds7ModellFehler, match="ohne Blockschicht"):
        ggml.gpu_schichten_waehlen(_klein(), 99, 0, n_schichten=5, mtp_ab=4)
    with pytest.raises(Uds7ModellFehler, match="Reserve"):
        ggml.gpu_schichten_waehlen(_klein(), 150, 60, n_schichten=5, mtp_ab=4)


def test_gpu_schichten_kontext_reserve_mtp_und_experten() -> None:
    # Kontext 40 auf 4 Stammschichten verteilt: 540 > 500 -> Schicht 0 (110) auf die CPU
    assert ggml.gpu_schichten_waehlen(_klein(), 500, 0, n_schichten=5, mtp_ab=4, kontext=40) == 5
    assert ggml.gpu_schichten_waehlen(_klein(), 540, 0, n_schichten=5, mtp_ab=4, kontext=40) == -1
    assert ggml.gpu_schichten_waehlen(_klein(), 520, 20, n_schichten=5, mtp_ab=4) == -1
    # geladene nextn-Schicht zählt mit (550 > 500)
    assert ggml.gpu_schichten_waehlen(_klein(), 500, 0, n_schichten=5, mtp_ab=4, mtp_geladen=True) == 5
    # Experten der ersten cpu_moe Schichten liegen schon im RAM, die übrigen zählen
    g = {**_klein(), "blk.0.ffn_up_exps.weight": 1000, "blk.3.ffn_up_exps.weight": 1000}
    assert ggml.gpu_schichten_waehlen(g, 1500, 0, n_schichten=5, mtp_ab=4, cpu_moe=1) == -1
    assert ggml.gpu_schichten_waehlen(g, 1499, 0, n_schichten=5, mtp_ab=4, cpu_moe=1) == 5


def test_gpu_schichten_vorgabe() -> None:
    assert ggml.gpu_schichten_vorgabe(None) is None
    assert ggml.gpu_schichten_vorgabe(-1) == -1 and ggml.gpu_schichten_vorgabe(52) == 52
    for w in (-2, True, "52", 1.5):
        with pytest.raises(Uds7ModellFehler, match="ggml_gpu_schichten"):
            ggml.gpu_schichten_vorgabe(w)
    assert lader.TEMPO_VORGABE["ggml_gpu_schichten"] is None


def _teilung(monkeypatch: pytest.MonkeyPatch, groessen: dict[str, int], md: dict[str, Any], tempo: dict[str, Any], frei: int, *,
             cpu_moe: int = 0, cache: bool = False, art: str = "cuda") -> tuple[int, int]:
    monkeypatch.setattr(ggml, "_soll", lambda m: {n: {"bytes": b} for n, b in groessen.items()})
    monkeypatch.setattr(ggml, "gguf_metadaten", lambda m: md)
    return ggml._teilung(object(), None, None, tempo, art, frei, cpu_moe, cache, 0)


def test_teilung_dicht_gewaehlt_moe_unberuehrt(monkeypatch: pytest.MonkeyPatch) -> None:
    md = {"general.architecture": "x", "x.block_count": 5, "x.nextn_predict_layers": 1}
    t = {"ggml_reserve_gb": 1e-9}   # 1 Byte Reserve
    assert _teilung(monkeypatch, _klein(), md, t, 600) == (-1, 0)
    assert _teilung(monkeypatch, _klein(), md, t, 301)[0] == 4                # Schichten 0, 1 auf der CPU
    assert _teilung(monkeypatch, _klein(), md, {**t, "ggml_gpu_schichten": -1}, 300)[0] == -1   # vorgegeben
    assert _teilung(monkeypatch, _klein(), md, t, 300, cache=True)[0] == -1    # Expertencache: eigener Weg
    assert _teilung(monkeypatch, _klein(), md, t, 0, art="cpu")[0] == -1
    moe = {**_klein(), "blk.3.ffn_up_exps.weight": 1000}
    assert _teilung(monkeypatch, moe, md, t, 300, cpu_moe=3)[0] == -1           # Experten noch auf der Karte: cpu_moe_waehlen zuerst
    assert _teilung(monkeypatch, moe, md, t, 301, cpu_moe=4)[0] == 4            # alle Experten im RAM: dann ganze Schichten


@pytest.mark.rechenweg_auto
def test_rechenweg_vorgabe_ggml_wenn_host_und_llama_da(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    llama = tmp_path / "llama"
    llama.mkdir()
    host = tmp_path / "uds7_ggml.dll"
    monkeypatch.delenv("UDS7_GGML_LLAMA", raising=False)
    monkeypatch.setattr(ggml, "host_kandidaten", lambda pfad=None, ordner=None: [host])

    class M:
        manifest: ClassVar[dict] = {"begleit": {ggml.KOPF_BEGLEIT: {"mitglied": "x"}}}
        ordner = tmp_path

        def close(self) -> None:
            pass

    monkeypatch.setattr(lader.A, "Uds7Modell", lambda o: M())
    assert lader.rechenweg_waehlen(tmp_path, {"rechenweg": "eigen"}, "cuda:0") == ("eigen", "vorgegeben")
    weg, grund = lader.rechenweg_waehlen(tmp_path, {"rechenweg": None}, "cuda:0")
    assert weg == "eigen" and "llama.cpp fehlt" in grund
    weg, grund = lader.rechenweg_waehlen(tmp_path, {"rechenweg": None, "ggml_ordner": str(llama)}, "cuda:0")
    assert weg == "eigen" and "Host uds7_ggml nicht gefunden" in grund
    host.write_bytes(b"")
    assert lader.rechenweg_waehlen(tmp_path, {"rechenweg": None, "ggml_ordner": str(llama)}, "cuda:0")[0] == "ggml"
    monkeypatch.setenv("UDS7_GGML_LLAMA", str(llama))
    assert lader.rechenweg_waehlen(tmp_path, {"rechenweg": None}, "cuda")[0] == "ggml"
    weg, grund = lader.rechenweg_waehlen(tmp_path, {"rechenweg": None}, "rocm:0")
    assert weg == "eigen" and "Gerät" in grund
    (llama / "ggml-cuda.dll").write_bytes(b"")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(ggml, "host", lambda *args: object())
    monkeypatch.setattr(ggml, "karten", lambda lib: [(8 << 30, 16 << 30)])
    weg, grund = lader.rechenweg_waehlen(tmp_path, {"rechenweg": None}, "cpu")
    assert weg == "eigen" and "ggml-cuda" in grund
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(ggml, "karten", lambda lib: [])
    assert lader.rechenweg_waehlen(tmp_path, {"rechenweg": None}, "cpu")[0] == "ggml"

    def defekt(*args):
        raise OSError("kein Host")

    monkeypatch.setattr(ggml, "host", defekt)
    weg, grund = lader.rechenweg_waehlen(tmp_path, {"rechenweg": None}, "cpu")
    assert weg == "eigen" and "Geräteprüfung" in grund
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert lader.rechenweg_waehlen(tmp_path, {"rechenweg": None}, "cpu")[0] == "ggml"
    M.manifest = {}
    weg, grund = lader.rechenweg_waehlen(tmp_path, {"rechenweg": None}, "cuda:0")
    assert weg == "eigen" and "ohne GGUF-Kopf" in grund
    assert lader.rechenweg_waehlen(tmp_path, {"rechenweg": None, "ggml_kopf": str(tmp_path / "fehlt.uds7")}, "cuda:0")[0] == "eigen"
    (tmp_path / "kopf.uds7").write_bytes(b"")
    assert lader.rechenweg_waehlen(tmp_path, {"rechenweg": None, "ggml_kopf": str(tmp_path / "kopf.uds7")}, "cuda:0")[0] == "ggml"
    assert lader.TEMPO_VORGABE["rechenweg"] is None


def test_faeden_vorgabe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ggml.os, "cpu_count", lambda: 18)
    assert ggml.faeden_vorgabe(None, 62) == 14 and ggml.faeden_vorgabe(None, 0) == 14      # Teilung: 18 - 4 (gemessen bestes)
    assert ggml.faeden_vorgabe(None, -1) == 0                                              # ganz auf der Karte: llama-Vorgabe
    assert ggml.faeden_vorgabe(6, 62) == 6 and ggml.faeden_vorgabe(6, -1) == 6
    monkeypatch.setattr(ggml.os, "cpu_count", lambda: 2)
    assert ggml.faeden_vorgabe(None, 10) == 1


def test_mtp_vorgabe_mit_nextn_auf_karte() -> None:
    """Dicht und (seit 12.12.2026, Gleichstand belegt an Qwen3.6-35B-A3B BF16) MoE: eigen, wenn die nextn-Schicht da ist und eine Karte
    rechnet; aus bleibt ausdrücklich für bitgenaue Läufe."""
    dicht = [f"blk.{s}.ffn_up.weight" for s in range(65)]
    wahl, grund = ggml.mtp_vorgabe(None, QWEN38_MD, dicht, "cuda")
    assert wahl == "eigen" and "dichtes Modell" in grund
    assert ggml.mtp_vorgabe(None, QWEN38_MD, dicht, "cpu")[0] is None
    assert ggml.mtp_vorgabe(None, {**QWEN38_MD, "qwen35.nextn_predict_layers": 0}, dicht, "cuda") == (None, "aus: Modell ohne nextn-Schicht")
    assert ggml.mtp_vorgabe(None, {}, dicht, "cuda")[0] is None
    moe = [*dicht, "blk.3.ffn_up_exps.weight"]
    wahl, grund = ggml.mtp_vorgabe(None, QWEN38_MD, moe, "cuda")
    assert wahl == "eigen" and "MoE" in grund and "Gleichst" in grund and "ggml_mtp=aus" in grund
    assert ggml.mtp_vorgabe(None, QWEN38_MD, moe, "cpu")[0] is None
    assert ggml.mtp_vorgabe("aus", QWEN38_MD, moe, "cuda") == (None, "vorgegeben")       # bitgenau: ausdrücklich aus
    assert ggml.mtp_vorgabe("aus", QWEN38_MD, dicht, "cuda") == (None, "vorgegeben")
    assert ggml.mtp_vorgabe(False, QWEN38_MD, dicht, "cuda") == (None, "vorgegeben")
    assert ggml.mtp_vorgabe("D:/mtp-ordner", QWEN38_MD, dicht, "cuda") == ("D:/mtp-ordner", "vorgegeben")


# --- Datei-Abbild oder Kopie der RAM-Tensoren ----------------------------
#: qwen4:35b-a3b Q4_K_M bei cpu_moe 12 (Manifest des Release-Anhangs): 36 Expertentensoren der Schichten 0-11 mit 5.920.260.096 B und
#: per_layer_token_embd mit 14.080.315.392 B roh abgelegt -- zusammen 20.000.575.488 B, gleich dem gemessenen bytes_datei_abbild
GB = 10**9


def _roh(name: str, b: int, archiv: str = "a.uds7") -> dict[str, Any]:
    return {"name": name, "bytes": b, "archiv": archiv, "ablage": {"art": ggml.ABLAGE_ROH}}


def test_abbild_bytes_ram_experten_und_roh_abgelegte_andere() -> None:
    e = [_roh("blk.0.ffn_up_exps.weight", 5, "t0.uds7"), _roh("blk.1.ffn_up_exps.weight", 7, "t1.uds7"),
         _roh("blk.2.ffn_up_exps.weight", 11, "t2.uds7"), _roh("per_layer_token_embd.weight", 100, "t9.uds7"),
         {"name": "blk.0.ffn_down_exps.weight", "bytes": 1000, "archiv": "t0.uds7", "ablage": {"art": "gepackt"}},
         {"name": "token_embd.weight", "bytes": 3000, "archiv": "t8.uds7"},
         {"name": "blk.0.ffn_gate_exps.weight", "bytes": 2000, "ablage": {"art": ggml.ABLAGE_ROH}, "teile": [{"archiv": "t7.uds7", "bytes": 2000}]},
         {"name": "blk.1.ffn_gate_exps.weight", "bytes": 13, "ablage": {"art": ggml.ABLAGE_ROH, "ausgerichtet": True},
          "teile": [{"archiv": "t1.uds7", "bytes": 6}, {"archiv": "t3.uds7", "bytes": 7}]}]
    b, archive = ggml.abbild_bytes(e, 2)
    assert b == 5 + 7 + 100 + 13 and archive == ["t0.uds7", "t1.uds7", "t3.uds7", "t9.uds7"]
    assert ggml.abbild_bytes(e, 0) == (100, ["t9.uds7"])


@pytest.mark.parametrize(("vorgabe", "abbild_b", "frei", "erwartet", "im_grund"), [
    (False, 20 * GB, 1 * GB, (True, False), "vorgegeben"),                 # ausdrücklich kopieren, auch knapp
    (True, 20 * GB, 100 * GB, (False, False), "vorgegeben"),               # ausdrücklich Abbild, ohne Vorwärmen
    ("vorwaermen", 20 * GB, 100 * GB, (False, True), "vorgegeben"),
    (None, 0, 100 * GB, (False, False), "nichts"),                           # nichts abgebildet (etwa Q3_K_S ganz auf der Karte)
    (None, 20 * GB, 98 * GB, (True, False), "kopieren"),                     # 78 GB Rest >= 16 GB Reserve
    (None, 20 * GB, 36 * GB, (True, False), "kopieren"),                     # genau die Reserve
    (None, 20 * GB, 35 * GB, (False, True), "Vorwärmen"),                    # Reserve unterschritten
    (None, 20 * GB, None, (False, True), "unbekannt"),                       # ohne psutil
])
def test_abbild_waehlen(vorgabe: Any, abbild_b: int, frei: int | None, erwartet: tuple[bool, bool], im_grund: str) -> None:
    kopieren, vorwaermen, grund = ggml.abbild_waehlen(vorgabe, abbild_b, frei, 16 * GB)
    assert (kopieren, vorwaermen) == erwartet and im_grund in grund, grund


def test_abbild_waehlen_lehnt_unbekannte_vorgabe_ab() -> None:
    with pytest.raises(Uds7ModellFehler, match="ggml_abbild"):
        ggml.abbild_waehlen("vielleicht", 1, 1, 0)


def test_abbild_vorwaermen_liest_jede_datei_ganz(tmp_path: Path) -> None:
    for n, b in (("a.uds7", 3 * 2**20 + 5), ("b.uds7", 17)):
        (tmp_path / n).write_bytes(b"x" * b)
    erg = ggml.abbild_vorwaermen([tmp_path / "a.uds7", tmp_path / "b.uds7", tmp_path / "fehlt.uds7"], faeden=2, block=2**20)
    assert erg["bytes"] == 3 * 2**20 + 5 + 17 and erg["dateien"] == 2 and erg["fehlend"] == [str(tmp_path / "fehlt.uds7")]
    assert erg["s"] >= 0


def test_zwei_entwurfslaengen() -> None:
    """qwen35: Grundlänge 4, Höchstlänge 7; eine vorgegebene Länge bleibt fest; eine ältere uds7_spec rechnet weiter."""
    dicht, moe = {"general.architecture": "qwen35"}, {"general.architecture": "qwen35moe"}
    assert ggml.mtp_n_vorgabe(None, dicht)[0] == 7 and ggml.mtp_grund_vorgabe(None, None, dicht) == 4
    assert ggml.mtp_n_vorgabe(3, dicht) == (3, "vorgegeben") and ggml.mtp_grund_vorgabe(None, 3, dicht) == 0
    assert ggml.mtp_grund_vorgabe(None, None, moe) == ggml.mtp_grund_vorgabe(None, None, {}) == 0
    assert ggml.mtp_grund_vorgabe("4", 7, moe) == 4 and ggml.mtp_grund_vorgabe(0, None, dicht) == 0
    for w, n in ((8, None), (4, 3), (-1, 7), (True, 7)):
        with pytest.raises(Uds7ModellFehler, match="ggml_mtp_grund"):
            ggml.mtp_grund_vorgabe(w, n, dicht)
    rufe: list[tuple[int, int]] = []
    neu = SimpleNamespace(u7s_laengen_setzen=lambda h, g: rufe.append((h, g)) or 0)
    assert ggml.mtp_laengen_setzen(neu, 5, 4) == "Grundlänge 4" and rufe == [(5, 4)]
    assert ggml.mtp_laengen_setzen(neu, 5, 0) == "eine feste Länge" and rufe == [(5, 4)]
    assert "Höchstlänge" in ggml.mtp_laengen_setzen(SimpleNamespace(), 5, 4)
    with pytest.raises(Uds7ModellFehler, match="MTP-Längen: zu lang"):
        ggml.mtp_laengen_setzen(SimpleNamespace(u7s_laengen_setzen=lambda h, g: -1, u7s_fehler=lambda: b"zu lang"), 5, 4)


def test_zwei_laengen_nur_ganz_auf_karten() -> None:
    assert ggml.mtp_zwei_nur_ganz(True, 7, "g", 4) == (7, "g", 4)
    n, grund, g = ggml.mtp_zwei_nur_ganz(False, 7, "g", 4)
    assert (n, g) == (ggml.MTP_N, 0) and "nicht alle Schichten" in grund


def test_mtp_n_vorgabe_je_architektur() -> None:
    """Entwurfslänge: vorgegeben bleibt vorgegeben, qwen4exp gemessen n 1 (schneller als n 3 in allen 6 Antworten), sonst n 3."""
    assert ggml.mtp_n_vorgabe(None, {"general.architecture": "qwen4exp"})[0] == 1
    assert ggml.mtp_n_vorgabe(None, {"general.architecture": "qwen35moe"})[0] == ggml.MTP_N == 3
    assert ggml.mtp_n_vorgabe(None, {}) == (3, "Vorgabe n 3 (llama.cpp)")
    assert ggml.mtp_n_vorgabe(2, {"general.architecture": "qwen4exp"}) == (2, "vorgegeben")
    assert ggml.mtp_n_vorgabe("4", {}) == (4, "vorgegeben")
    for falsch in (0, True, -1):
        with pytest.raises(Uds7ModellFehler):
            ggml.mtp_n_vorgabe(falsch, {})


#: inkling-2-mini (Ablage inkling-2-mini-uds7, 23.12.2026): 24 Stammschichten, Schleife [6, 18) dreimal, 8 K/V-Köpfe zu 128
INKLING_MD: dict[str, Any] = {
    "general.architecture": "inkling2_loop", "inkling2_loop.block_count": 24, "inkling2_loop.embedding_length": 2304,
    "inkling2_loop.attention.head_count": [24] * 24, "inkling2_loop.attention.head_count_kv": [8] * 24,
    "inkling2_loop.attention.key_length": 128, "inkling2_loop.attention.value_length": 128,
    "inkling2_loop.loop.start": 6, "inkling2_loop.loop.end": 18, "inkling2_loop.loop.count": 3}
#: Kartentensoren (fest) und Expertenbytes je Schicht aus dem Manifest; frei auf Karte 1 (RTX 5060 Ti 16 GB) vor dem Laden
_INKLING_FEST, _INKLING_FREI = 1_326_010_368, 15_908_995_072
_INKLING_EXPS = [573_308_928] * 20 + [1_082_916_864] * 4   # Schichten 20-23 mit größerer Quantisierung


def test_kontext_bedarf_zaehlt_schleifenplaetze() -> None:
    # llama.cpp b13146 (inkling2-loop.cpp): n_slot = 24 + (3 - 1) × (18 - 6) = 48 Cache-Plätze, alle voll (full-size SWA cache)
    assert ggml.kontext_bedarf(INKLING_MD, 12288) == 48 * 12288 * 8 * (128 + 128) * 2
    ohne = {k: v for k, v in INKLING_MD.items() if ".loop." not in k}
    assert ggml.kontext_bedarf(ohne, 12288) == 24 * 12288 * 8 * 256 * 2
    assert ggml.kontext_bedarf({**INKLING_MD, "inkling2_loop.loop.count": 1}, 12288) == ggml.kontext_bedarf(ohne, 12288)


def test_cpu_moe_inkling_mit_kontext_ohne_ueberlauf() -> None:
    """Gemessen 23.12.2026 auf Karte 1 (num_ctx 12288, ubatch 128): cpu_moe 3 und 5 liefen in den geteilten Speicher (Spitze 16.292 bzw.
    16.288 MiB, 3,2/3,4 Token/s), 6 passte knapp (15.998 MiB, 56,4), 7 sicher (15.450 MiB, 51,9). Ohne Kontext wählte die Vorgabe 3."""
    g = {"rest.weight": _INKLING_FEST, **{f"blk.{s}.ffn_gate_up_exps.weight": b for s, b in enumerate(_INKLING_EXPS)}}
    r = ggml.reserve_gb(ggml.BATCH, 128)
    assert ggml.cpu_moe_waehlen(g, _INKLING_FREI, r) == 3   # alt: läuft über
    n = ggml.cpu_moe_waehlen(g, _INKLING_FREI, r + ggml.kontext_bedarf(INKLING_MD, 12288) / 1e9)
    assert n >= 6 and n == 7


#: gemma4-12b (Ablage gemma4-12b-uds7, 23.12.2026): 48 Schichten, jede 6. voll (1 K/V-Kopf, 512), sonst SWA (8 Köpfe, 256, Fenster 1024)
GEMMA4_MD: dict[str, Any] = {
    "general.architecture": "gemma4", "gemma4.block_count": 48, "gemma4.attention.sliding_window": 1024,
    "gemma4.attention.sliding_window_pattern": [(i % 6) != 5 for i in range(48)],
    "gemma4.attention.head_count_kv": [1 if i % 6 == 5 else 8 for i in range(48)], "gemma4.attention.key_length": 512,
    "gemma4.attention.value_length": 512, "gemma4.attention.key_length_swa": 256, "gemma4.attention.value_length_swa": 256}


def test_kontext_bedarf_swa_voll_und_klein() -> None:
    voll_swa = 40 * 12288 * 8 * 512 * 2
    voll = 8 * 12288 * 1 * 1024 * 2
    assert ggml.kontext_bedarf(GEMMA4_MD, 12288) == voll_swa + voll == 4032 * 2**20
    # klein (llama-kv-cache-iswa.cpp b13146): GGML_PAD(min(n_ctx, n_swa + n_ubatch), 256) Zellen je SWA-Schicht
    assert ggml.kontext_bedarf(GEMMA4_MD, 12288, swa_ubatch=128) == 40 * 1280 * 8 * 512 * 2 + voll == 592 * 2**20
    assert ggml.kontext_bedarf(GEMMA4_MD, 12288, swa_ubatch=1024) == 40 * 2048 * 8 * 512 * 2 + voll
    assert ggml.kontext_bedarf(GEMMA4_MD, 512, swa_ubatch=128) == ggml.kontext_bedarf(GEMMA4_MD, 512)   # Kontext unter dem Fenster
    # Inkling mit Schleife: Plätze 24..47 übernehmen das Muster ihrer physischen Schicht (6..17)
    md = {**INKLING_MD, "inkling2_loop.attention.sliding_window": 1024,
          "inkling2_loop.attention.sliding_window_pattern": [(i % 6) != 5 for i in range(24)]}
    assert ggml.kontext_bedarf(md, 12288) == ggml.kontext_bedarf(INKLING_MD, 12288) == 2304 * 2**20
    n_voll = 4 + 4   # physisch 5, 11, 17, 23 und die Schleifenplätze für 11 und 17 je zweimal
    assert ggml.kontext_bedarf(md, 12288, swa_ubatch=128) == (n_voll * 12288 + (48 - n_voll) * 1280) * 8 * 256 * 2


def test_swa_ubatch_nur_mit_host_symbol() -> None:
    class Alt:
        pass

    class Neu:
        def u7g_swa_full_setzen(self, n: int) -> None: ...

    assert ggml.swa_ubatch(Alt(), {}) is None   # älterer Host: voller SWA-Cache, voll gerechnet
    assert ggml.swa_ubatch(Neu(), {}) == 128 == min(ggml.BATCH, 512)
    assert ggml.swa_ubatch(Neu(), {"ggml_batch": 1024, "ggml_ubatch": 1024}) == 1024
    assert ggml.swa_ubatch(Neu(), {"ggml_swa_full": True}) is None
