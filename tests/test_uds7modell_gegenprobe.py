"""Logit-Gegenprobe je Gerät. `logits_lauf` schreibt je Gerät Logits und Token,
`logits_vergleichen` urteilt PASS, OFFEN (Token gleich, Logits nicht bitgleich, keine Toleranz gesetzt) oder HALT; je Prompt
dazu GLEICHSTAND (Token-Tausch an einer Stelle, an der der Bezug enger führt als die Logit-Abweichung des Schritts)."""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from uds7modell import gegenprobe
from uds7modell.fehler import Uds7ModellFehler


def _lauf(pfad: Path, logits: list[np.ndarray], ids: list[list[int]], *, geraet: str = "cpu", prompt_ids: list[list[int]] | None = None,
          modell_sha: str = "a" * 64) -> Path:
    prompt_ids = prompt_ids or [[1, 2, 3]] * len(logits)
    laeufe = [{"prompt": f"p{i}", "ids_prompt": prompt_ids[i], "ids": ids[i]} for i in range(len(logits))]
    gegenprobe.speichern(pfad, {"schema": gegenprobe.SCHEMA_LAUF, "geraet": geraet, "modell": {"manifest_sha256": modell_sha},
                                "laeufe": laeufe}, {f"uds7_{i}": z for i, z in enumerate(logits)})
    return pfad


def _z(seed: int, k: int = 4, n: int = 50) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((k, n)).astype(np.float32) * 8


def test_bitgleich_ist_pass_ohne_toleranz(tmp_path: Path) -> None:
    a = _lauf(tmp_path / "cpu", [_z(1), _z(2)], [[5, 6, 7, 8], [9, 9, 9, 9]])
    b = _lauf(tmp_path / "vk", [_z(1), _z(2)], [[5, 6, 7, 8], [9, 9, 9, 9]], geraet="vulkan:0")
    v = gegenprobe.logits_vergleichen(a, b)
    assert v["urteil"] == "PASS" and v["schema"] == gegenprobe.SCHEMA_VERGLEICH
    assert all(p["bitgleich"] and p["ids_gleich"] and p["max_abs"] == 0.0 for p in v["prompts"])
    json.dumps(v)


def test_kleine_abweichung_offen_ohne_toleranz_pass_mit(tmp_path: Path) -> None:
    z = _z(3)
    a = _lauf(tmp_path / "cpu", [z], [[1, 2, 3, 4]])
    b = _lauf(tmp_path / "vk", [z + np.float32(0.01)], [[1, 2, 3, 4]], geraet="vulkan:0")
    v = gegenprobe.logits_vergleichen(a, b)
    assert v["urteil"] == "OFFEN" and v["toleranz"] is None
    p = v["prompts"][0]
    assert not p["bitgleich"] and p["argmax_gleich"] and abs(p["max_abs"] - 0.01) < 1e-4
    assert p["rel_max"] == pytest.approx(p["max_abs"] / float(np.abs(z).max()), rel=1e-5)
    assert gegenprobe.logits_vergleichen(a, b, toleranz=1e-2)["urteil"] == "PASS"
    assert gegenprobe.logits_vergleichen(a, b, toleranz=1e-5)["urteil"] == "HALT"


def test_andere_token_oder_argmax_ist_halt_auch_mit_toleranz(tmp_path: Path) -> None:
    z = _z(4)
    a = _lauf(tmp_path / "cpu", [z], [[1, 2, 3, 4]])
    b = _lauf(tmp_path / "vk", [z], [[1, 2, 3, 5]], geraet="vulkan:0")
    v = gegenprobe.logits_vergleichen(a, b, toleranz=1.0)
    assert v["urteil"] == "HALT" and not v["prompts"][0]["ids_gleich"] and v["prompts"][0]["erste_abweichung"] == 3
    z2 = z.copy()
    j = int(z2[1].argmax())
    z2[1, (j + 1) % z2.shape[1]] = z2[1, j] + 1
    c = _lauf(tmp_path / "vk2", [z2], [[1, 2, 3, 4]], geraet="vulkan:0")
    v = gegenprobe.logits_vergleichen(a, c, toleranz=100.0)
    assert v["urteil"] == "HALT" and not v["prompts"][0]["argmax_gleich"]


def test_ungleiche_grundlage_bricht_ab(tmp_path: Path) -> None:
    a = _lauf(tmp_path / "cpu", [_z(5)], [[1, 2, 3, 4]])
    with pytest.raises(Uds7ModellFehler, match="Modell"):
        gegenprobe.logits_vergleichen(a, _lauf(tmp_path / "m", [_z(5)], [[1, 2, 3, 4]], modell_sha="b" * 64))
    with pytest.raises(Uds7ModellFehler, match="Prompt"):
        gegenprobe.logits_vergleichen(a, _lauf(tmp_path / "p", [_z(5)], [[1, 2, 3, 4]], prompt_ids=[[1, 2]]))
    with pytest.raises(Uds7ModellFehler, match="Toleranz"):
        gegenprobe.logits_vergleichen(a, a, toleranz=-1.0)


def test_speichern_ueberschreibt_nichts(tmp_path: Path) -> None:
    a = _lauf(tmp_path / "cpu", [_z(6)], [[1, 2, 3, 4]])
    with pytest.raises(Uds7ModellFehler, match="vorhanden"):
        _lauf(a, [_z(7)], [[1, 2, 3, 4]])


def test_befehlszeile_vergleich_rueckgabe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from uds7modell import cli

    z = _z(8)
    a = _lauf(tmp_path / "cpu", [z], [[1, 2, 3, 4]])
    b = _lauf(tmp_path / "vk", [z + np.float32(0.01)], [[1, 2, 3, 4]], geraet="vulkan:0")
    assert cli.main(["--json", "logits-vergleich", str(a), str(b)]) == 1
    assert json.loads(capsys.readouterr().out)["urteil"] == "OFFEN"
    assert cli.main(["--json", "logits-vergleich", str(a), str(b), "--toleranz", "0.01"]) == 0
    assert json.loads(capsys.readouterr().out)["urteil"] == "PASS"


def _gleichstand_paar(tmp_path: Path, schritt: int, *, abstand: float = 0.02, probe_abstand: float | None = None,
                      tausch: float = 0.012, stoerung: float = 0.05, k: int = 32, n: int = 50, name: str = "g",
                      probe_ids: list[int] | None = None, aendern: Callable[[np.ndarray], np.ndarray] | None = None
                      ) -> tuple[Path, Path]:
    """Bezug und Probe wählen bis `schritt` dieselben Token und tauschen dort die Plätze. Im Bezug liegt Spalte 0 oben, Spalte 1
    `abstand` darunter; mit `probe_abstand` wählt die Probe Spalte 2 (so weit unter Spalte 0), sonst Spalte 1. Die Probe senkt die
    Spalten über ihrem Token um `tausch` und hebt ihn um `tausch`, Spalte 3 weicht im Schritt um `stoerung` ab, alle übrigen Werte
    bis dahin um 0,01; danach rechnet die Probe in anderem Kontext (andere Logits). `aendern` verändert die Probe-Logits danach."""
    a = _z(11, k, n)
    tp = 1 if probe_abstand is None else 2
    a[schritt, 0], a[schritt, 1] = 40.0, 40.0 - abstand
    if probe_abstand is not None:
        a[schritt, 2] = 40.0 - probe_abstand
    b = a.copy()
    b[:schritt + 1] += np.float32(0.01)
    b[schritt, :tp] = a[schritt, :tp] - np.float32(tausch)
    b[schritt, tp] = a[schritt, tp] + np.float32(tausch)
    b[schritt, 3] = a[schritt, 3] + np.float32(stoerung)
    b[schritt + 1:] = _z(12, k - schritt - 1, n)
    ia, ib = [int(v) for v in a.argmax(-1)], [int(v) for v in b.argmax(-1)]
    assert ia[:schritt] == ib[:schritt] and (ia[schritt], ib[schritt]) == (0, tp)
    if aendern is not None:
        b = aendern(b)
    return (_lauf(tmp_path / f"{name}-cpu", [a], [ia]),
            _lauf(tmp_path / f"{name}-vk", [b], [probe_ids if probe_ids is not None else ib], geraet="vulkan:0"))


def test_gleichstand_endet_prompt_dort(tmp_path: Path) -> None:
    a, b = _gleichstand_paar(tmp_path, 20)
    v = gegenprobe.logits_vergleichen(a, b, toleranz=0.01)
    p = v["prompts"][0]
    assert v["schema"] == "uds7modell.logits-vergleich/2" and v["urteil"] == "PASS"
    assert p["urteil"] == "GLEICHSTAND" and not p["ids_gleich"] and p["erste_abweichung"] == 20 and p["argmax_gleich"]
    assert p["verglichen"] == 21 and p["mindestens"] == 16 and p["schritte"] == 32
    g = p["gleichstand"]
    assert g["schritt"] == 20
    assert g["abstand_top1_top2"] == pytest.approx(0.02, abs=1e-5) and g["abstand_top1_probe"] == pytest.approx(0.02, abs=1e-5)
    assert g["max_abs_schritt"] == pytest.approx(0.05, abs=1e-5)
    # nur die Schritte bis zum Gleichstand zählen, nicht der andere Kontext danach
    assert p["max_abs"] == pytest.approx(0.05, abs=1e-5) and p["rel_max"] == pytest.approx(0.05 / 40, rel=1e-3)
    json.dumps(v)
    assert gegenprobe.logits_vergleichen(a, b)["urteil"] == "OFFEN"
    w = gegenprobe.logits_vergleichen(a, b, toleranz=1e-4)
    assert w["urteil"] == "HALT" and w["prompts"][0]["urteil"] == "HALT"


def test_tausch_ohne_gleichstand_bleibt_halt(tmp_path: Path) -> None:
    a, b = _gleichstand_paar(tmp_path, 20, abstand=0.2, tausch=0.12)
    v = gegenprobe.logits_vergleichen(a, b, toleranz=1.0)
    p = v["prompts"][0]
    assert v["urteil"] == "HALT" and p["urteil"] == "HALT" and p["gleichstand"] is None and p["erste_abweichung"] == 20


def test_probetoken_weit_unter_top1_bleibt_halt(tmp_path: Path) -> None:
    """Top1 - Top2 liegt unter max_abs des Schritts, der Bezugswert des gewählten Probetokens aber nicht: kein Gleichstand."""
    a, b = _gleichstand_paar(tmp_path, 20, probe_abstand=0.08, tausch=0.045)
    v = gegenprobe.logits_vergleichen(a, b, toleranz=1.0)
    assert v["urteil"] == "HALT" and v["prompts"][0]["gleichstand"] is None


def test_gleichstand_unter_mindestschritten_offen(tmp_path: Path) -> None:
    a, b = _gleichstand_paar(tmp_path, 14, name="s14")
    v = gegenprobe.logits_vergleichen(a, b, toleranz=1.0)
    p = v["prompts"][0]
    assert v["urteil"] == "OFFEN" and p["urteil"] == "OFFEN" and p["verglichen"] == 15 and p["gleichstand"]["schritt"] == 14
    a, b = _gleichstand_paar(tmp_path, 15, name="s15")
    v = gegenprobe.logits_vergleichen(a, b, toleranz=1.0)
    assert v["urteil"] == "PASS" and v["prompts"][0]["urteil"] == "GLEICHSTAND" and v["prompts"][0]["verglichen"] == 16


def test_gleichstand_mit_anderem_argmax_davor_halt(tmp_path: Path) -> None:
    def verschieben(b: np.ndarray) -> np.ndarray:
        b = b.copy()
        b[5, (int(b[5].argmax()) + 1) % b.shape[1]] = b[5].max() + 1
        return b

    _, ref = _gleichstand_paar(tmp_path, 20, name="ref")
    ids = json.loads(ref.with_suffix(".json").read_text(encoding="utf-8"))["laeufe"][0]["ids"]
    a, b = _gleichstand_paar(tmp_path, 20, name="arg", aendern=verschieben, probe_ids=ids)
    v = gegenprobe.logits_vergleichen(a, b, toleranz=1.0)
    assert v["urteil"] == "HALT" and not v["prompts"][0]["argmax_gleich"]


def test_echtes_paar_cpu_gegen_cuda(tmp_path: Path) -> None:
    """Auszug des echten Paars CPU gegen CUDA am selben Rechner (12.12.2026): Prompt 0 gleich über 32 Schritte, Prompt 1 tauscht
    in Schritt 30 Top-1 und Top-2 (Abstand 0,0614 unter max_abs 0,364 des Schritts)."""
    import gegenprobe_auszug as x

    def logits(hexe: str) -> np.ndarray:
        return np.frombuffer(bytes.fromhex(hexe), dtype="<f4").reshape(-1, x.SPALTEN).copy()

    a = _lauf(tmp_path / "cpu", [logits(h) for h in x.BEZUG], x.BEZUG_IDS)
    b = _lauf(tmp_path / "cuda", [logits(h) for h in x.PROBE], x.PROBE_IDS, geraet="cuda:0")
    v = gegenprobe.logits_vergleichen(a, b, toleranz=0.05)
    assert v["urteil"] == "PASS"
    p0, p1 = v["prompts"]
    e0, e1 = x.ERWARTET
    assert p0["urteil"] == "PASS" and p0["ids_gleich"] and p0["gleichstand"] is None and p0["verglichen"] == 32
    assert p0["max_abs"] == pytest.approx(e0["max_abs"], rel=1e-12) and p0["rel_max"] == pytest.approx(e0["rel_max"], rel=1e-12)
    assert p1["urteil"] == "GLEICHSTAND" and p1["erste_abweichung"] == 30 and p1["verglichen"] == e1["verglichen"] == 31
    assert p1["max_abs"] == pytest.approx(e1["max_abs"], rel=1e-12) and p1["rel_max"] == pytest.approx(e1["rel_max"], rel=1e-12)
    for s in ("abstand_top1_top2", "abstand_top1_probe", "max_abs_schritt"):
        assert p1["gleichstand"][s] == pytest.approx(e1[s], rel=1e-12)
    assert v["rel_max"] == pytest.approx(e0["rel_max"], rel=1e-12)
    assert gegenprobe.logits_vergleichen(a, b, toleranz=0.03)["urteil"] == "HALT"
    assert gegenprobe.logits_vergleichen(a, b)["urteil"] == "OFFEN"


def test_befehlszeile_gleichstand_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from uds7modell import cli

    a, b = _gleichstand_paar(tmp_path, 20)
    assert cli.main(["--json", "logits-vergleich", str(a), str(b), "--toleranz", "0.01"]) == 0
    aus = json.loads(capsys.readouterr().out)
    assert aus["urteil"] == "PASS" and aus["prompts"][0]["urteil"] == "GLEICHSTAND"


DICHT, DICHT_GGUF = os.environ.get("UDS7_GGML_TEST_DICHT"), os.environ.get("UDS7_GGML_TEST_DICHT_GGUF")


@pytest.mark.skipif(not (os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA") and DICHT and DICHT_GGUF
                         and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"),
                    reason="Host, llama.cpp-Ordner ohne sichtbare Karte (CUDA_VISIBLE_DEVICES=-1) und ein dichtes Modell mit seiner GGUF "
                           "(UDS7_GGML_TEST_DICHT, UDS7_GGML_TEST_DICHT_GGUF) nötig")
def test_lauf_cpu_aus_uds7_bitgleich_zur_gguf_datei(tmp_path: Path) -> None:
    erg = gegenprobe.logits_lauf(DICHT, tmp_path / "cpu", geraet="cpu", schritte=8, gguf=DICHT_GGUF,
                                 prompts=("The capital of France is",))
    p = erg["laeufe"][0]
    assert erg["gguf"]["laeufe"][0]["logits_bitgleich"] and erg["gguf"]["laeufe"][0]["ids_gleich"]
    assert len(p["ids"]) == 8 and p["token_je_s"] > 0
    v = gegenprobe.logits_vergleichen(tmp_path / "cpu", tmp_path / "cpu")
    assert v["urteil"] == "PASS"
