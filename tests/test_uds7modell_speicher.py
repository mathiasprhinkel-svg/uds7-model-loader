"""Speicherbedarf aus der GGUF-Tensortabelle (`uds7modell.speicher`): Summen gegen die Tabelle, der heutige Kartenweg
gegen das, was `lader.GgufGewichte` wirklich erzeugt (jeder abgebildete Tensor, Expertenblöcke), Gruppen, Befehlszeile, Fehlerfälle.
Ohne native Bibliothek und ohne Karte."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from uds7modell import cli, lader, quellen, speicher
from uds7modell.fehler import BauartFehler, QuellFehler


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Q8_0-GGUF der Probebauart (Matrizen Q8_0, Rest F32) wie in test_uds7modell_gguf."""
    basis = tmp_path_factory.mktemp("speicher")
    hf = K.bauen(basis / "probe-moe", moe=32, geteilt=32)
    tc = json.loads((hf / "config.json").read_text(encoding="utf-8"))["text_config"]
    q = quellen.oeffnen(hf)
    w = {n: torch.from_numpy(np.array(q.bits(n)).view(np.int16)).view(torch.bfloat16) if q.tensoren[n].dtype == "BF16"
         else torch.from_numpy(np.array(q.array(n))) for n in q.tensoren}
    q.close()
    tokens = [f"t{i}" for i in range(tc["vocab_size"])]
    gguf = K.gguf_aus_gewichte(basis / "probe-q8.gguf", tc, w, tokens=tokens)
    return {"basis": basis, "gguf": gguf, "tc": tc, "erg": speicher.zaehlen(gguf)}


def test_summen_passen_zur_tensortabelle(probe: dict) -> None:
    erg, q = probe["erg"], quellen.GgufQuelle(probe["gguf"], quantisiert=True)
    try:
        assert erg["schema"] == speicher.SCHEMA and erg["familie"] == "qwen35moe"
        assert erg["gguf"]["tensoren"] == len(q.tensoren) == erg["summe"]["tensoren"]
        assert erg["summe"]["gguf_bytes"] == sum(t.bytes for t in q.tensoren.values())
        # Gruppen und Typen summieren sich zur Summe; dicht + Experten + nicht geladen = alle
        assert sum(g["gguf_bytes"] for g in erg["gruppen"].values()) == erg["summe"]["gguf_bytes"]
        for g in erg["gruppen"].values():
            assert sum(z["gguf_bytes"] for z in g["typen"].values()) == g["gguf_bytes"]
            assert sum(z["karte_heute_bytes"] for z in g["typen"].values()) == g["karte_heute_bytes"]
        assert erg["dicht"]["tensoren"] + erg["geroutete_experten_als_bloecke"]["tensoren"] + len(erg["nicht_geladen"]) == len(q.tensoren)
        assert erg["nicht_geladen"] == []
    finally:
        q.close()


def test_gruppen_der_probe(probe: dict) -> None:
    erg, tc = probe["erg"], probe["tc"]
    n = tc["num_hidden_layers"]
    lin = sum(1 for a in tc["layer_types"] if a == "linear_attention")
    zahl = {g: z["tensoren"] for g, z in erg["gruppen"].items()}
    assert zahl == {"geroutete_experten": 3 * n, "geteilter_experte": 3 * n, "tor_router": 2 * n, "aufmerksamkeit": 4 * (n - lin),
                    "lineare_aufmerksamkeit": 8 * lin, "normen": 2 * n + lin + 2 * (n - lin) + 1, "einbettung": 1, "kopf": 1,
                    "sonstige": 0}
    assert erg["tensoren"]["blk.0.ssm_norm.weight"]["gruppe"] == "normen"
    assert erg["tensoren"]["blk.0.ffn_gate_inp_shexp.weight"]["gruppe"] == "tor_router"
    assert speicher.gruppe_von("blk.3.attn_qkv.weight", {3}) == "lineare_aufmerksamkeit"
    assert speicher.gruppe_von("blk.3.attn_qkv.weight", set()) == "aufmerksamkeit"
    assert speicher.gruppe_von("blk.9.nextn.eh_proj.weight", set()) == "sonstige"


def test_heutiger_kartenweg_wie_der_lader(probe: dict) -> None:
    """Jeder abgebildete Tensor: Bytes von `GgufGewichte.tensor` (dtype und Werte) = `karte_heute_bytes`; Experten: Blöcke je
    Experte aus `_experten_roh` = `bytes_je_experte`, und als Blöcke so groß wie in der GGUF."""
    erg = probe["erg"]
    q = quellen.GgufQuelle(probe["gguf"], quantisiert=True)
    try:
        gg = lader.GgufGewichte(q, geraet="cpu")
        arten = set()
        for name, (g, _) in gg.abbildung.items():
            w = gg.tensor(name)
            z = erg["tensoren"][g]
            assert w.numel() * w.element_size() == z["karte_heute_bytes"], g
            assert str(w.dtype).replace("torch.", "") == z["karte_heute_als"], g
            arten.add(z["karte_heute_als"])
        assert arten == {"float16", "float32"}
        for e in erg["experten_je_schicht"]["schichten"]:
            roh = gg._experten_roh(e["schicht"], [0, e["experten"] - 1], "cpu")
            for j in roh:
                assert sum(t.numel() * t.element_size() for t in roh[j]) == e["bytes_je_experte"]
        ex = erg["geroutete_experten_als_bloecke"]
        assert ex["gguf_bytes"] == ex["karte_heute_bytes"] == sum(e["bytes_je_experte"] * e["experten"]
                                                                   for e in erg["experten_je_schicht"]["schichten"])
        k = erg["konfiguration"]["experten_je_token"]
        assert erg["je_token_gelesen"]["experten_top_k"]["bytes"] == sum(k * e["bytes_je_experte"]
                                                                         for e in erg["experten_je_schicht"]["schichten"])
    finally:
        q.close()


def test_befehlszeile(probe: dict, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    aus = tmp_path / "speicher.json"
    assert cli.main(["--json", "speicher", str(probe["gguf"]), "--aus", str(aus)]) == 0
    kurz = json.loads(capsys.readouterr().out)
    voll = json.loads(aus.read_text(encoding="utf-8"))
    assert kurz["summe"] == voll["summe"] == probe["erg"]["summe"]
    assert set(kurz["gruppen"]) == set(speicher.GRUPPEN) and "tensoren" in voll and "tensoren" not in kurz


def test_keine_gguf_und_fremde_bauart(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    kein = tmp_path / "kein.gguf"
    kein.write_bytes(b"NICHT" * 20)
    with pytest.raises(QuellFehler):
        speicher.zaehlen(kein)
    assert cli.main(["speicher", str(kein)]) == 2
    assert "keine GGUF" in capsys.readouterr().err
    fremd = K.gguf_schreiben(tmp_path / "fremd.gguf", {"token_embd.weight": (np.zeros((4, 32), dtype=np.float32), 0)}, arch="llama")
    with pytest.raises(BauartFehler, match="ohne GGUF-Abbildung"):
        speicher.zaehlen(fremd)
