"""Rohe Tensoren höchstens ein Stück des Hosts je Chunk: der Schreiber legt ein rohes Mitglied (codec raw) als
EINEN Chunk ab; Inkling-2-Mini (Expertentensoren 382 MB) und Gemma4 (token_embd 825 MB) brachen damit im Host ab (Chunk über
Modell::STUECK = 256 MiB). Der Konverter legt rohe Tensoren über `konverter.ROH_STUECK` deshalb in Teile zu höchstens ROH_STUECK --
ungeteilt (unter der Teilgröße) wie geteilt (über der Teilgröße, Teile über dem Stück). Rundreise bitgleich gegen die Quelle.

Nur CPU, kleine synthetische GGUF; ROH_STUECK im Test auf 256 KiB gesetzt (Grenze 1 MiB wie test_uds7modell_teile)."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import konverter, nativ

KIB, MIB = 1 << 10, 1 << 20


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
pytestmark = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")


def _gguf(ziel: Path) -> tuple[Path, dict[str, np.ndarray]]:
    """get_rows-Tensor 512 KiB Zufall (roh, unter der Teilgröße 768 KiB, über dem Stück), Expertentensor 8 × 96 KiB Zufall (768 KiB,
    roh), get_rows 192 KiB (unter dem Stück, bleibt ein Chunk), ein packbarer dichter Tensor."""
    rng = np.random.default_rng(23)
    t = {
        "token_embd.weight": rng.integers(0, 1 << 32, size=(128, 1024), dtype=np.uint32).view(np.float32),          # 512 KiB
        "blk.0.ffn_up_exps.weight": rng.integers(0, 1 << 32, size=(8, 96, 256), dtype=np.uint32).view(np.float32),  # 8 × 96 KiB
        "per_layer_token_embd.weight": rng.integers(0, 1 << 32, size=(48, 1024), dtype=np.uint32).view(np.float32),  # 192 KiB
        "blk.0.ffn_up.weight": np.repeat(np.arange(64, dtype=np.float32), 1024).reshape(64, 1024),
        "output_norm.weight": np.ones(1024, dtype=np.float32),
    }
    return K.gguf_schreiben(ziel, {n: (a, 0) for n, a in t.items()}, arch="llama", lizenz="apache-2.0"), t


@pytest.fixture(scope="module")
def gebaut(tmp_path_factory: pytest.TempPathFactory) -> dict:
    basis = tmp_path_factory.mktemp("rohstueck")
    gguf, werte = _gguf(basis / "probe.gguf")
    mp = pytest.MonkeyPatch()
    mp.setattr(konverter, "ROH_STUECK", 256 * KIB)
    try:
        beleg = konverter.konvertieren(gguf, basis / "probe-uds7", faeden=1, max_datei=MIB)
    finally:
        mp.undo()
    return {"gguf": gguf, "werte": werte, "ziel": basis / "probe-uds7", "beleg": beleg}


def _roh_mitglieder(m: A.Uds7Modell, ziel: Path) -> list[tuple[str, int, list[str]]]:
    aus = []
    for e in m.manifest["tensoren"]:
        for t in A.teile(e):
            with nativ.Archiv(ziel / t["archiv"]) as a:
                arten = a.arten(t["mitglied"])
                if "roh" in arten:
                    aus.append((e["name"], int(t["bytes"]), arten))
    return aus


def test_kein_roher_chunk_ueber_dem_stueck_und_rundreise(gebaut: dict) -> None:
    beleg, ziel = gebaut["beleg"], gebaut["ziel"]
    assert beleg["urteil"] == "PASS" and beleg["rundreise"]["bitgleich"] and beleg["rundreise"]["gegen_quelle"]
    with A.Uds7Modell(ziel) as m:
        roh = _roh_mitglieder(m, ziel)
        assert roh, "kein roh abgelegter Tensor -- der Test prüft nichts"
        for name, n, arten in roh:
            assert n <= 256 * KIB, (name, n)
            assert arten == ["roh"] and len(arten) == 1   # ein Chunk je Teil, roh
        emb = m.eintrag("token_embd.weight")   # 512 KiB, unter der Teilgröße: nach dem Urteil roh in 2 Teile zu 256 KiB
        assert emb["ablage"]["art"] == "roh_zusammenhaengend" and [t["bytes"] for t in emb["teile"]] == [256 * KIB, 256 * KIB]
        ex = m.eintrag("blk.0.ffn_up_exps.weight")   # 768 KiB = Teilgröße, Teile an Expertengrenzen (96 KiB) ≤ 256 KiB
        assert ex["ablage"]["art"] == "roh_zusammenhaengend"
        assert [t["bytes"] for t in ex["teile"]] == [192 * KIB] * 4 and all(t["bytes"] % (96 * KIB) == 0 for t in ex["teile"])
        klein = m.eintrag("per_layer_token_embd.weight")   # 192 KiB, unter dem Stück: bleibt ein Mitglied
        assert "teile" not in klein and klein["ablage"]["art"] == "roh_zusammenhaengend"
        for name, w in gebaut["werte"].items():
            assert np.array_equal(m.numpy(name).view(np.uint8), np.ascontiguousarray(w).view(np.uint8)), name
    again = konverter.rundreise_pruefen(ziel, gebaut["gguf"])
    assert again["bitgleich"]
    assert sorted(p.name for p in ziel.iterdir() if p.suffix == ".uds7")   # Archive vorhanden, keine Reste
    assert not [p for p in ziel.iterdir() if p.name.endswith(".tmp")]


def test_vorgabe_ist_das_stueck_des_hosts() -> None:
    quelle = (Path(__file__).resolve().parents[1] / "nativ_ggml" / "uds7_ggml.cpp").read_text(encoding="utf-8")
    assert "static constexpr size_t STUECK = size_t(256) << 20;" in quelle
    assert konverter.ROH_STUECK == 256 << 20
