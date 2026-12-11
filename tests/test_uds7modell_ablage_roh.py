"""P2 Weg (a): get_rows-Tensoren (token_embd, per_layer_token_embd) liegen je in
einem eigenen Archiv, bei Quote > ROH_QUOTE_AB roh und zusammenhängend (ein Datei-Bereich, bytegleich), damit der ggml-Host sie aus
der Datei abbilden kann; das Urteil steht im Manifest. Alte Archive mit gepacktem Tensor laufen über den bisherigen Weg (Kopie)."""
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
from uds7modell import konverter, nativ, quellen

torch.set_num_threads(1)


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")
#: Die Probe-Bauart der Konvertertests lädt llama.cpp nicht (ihre SSM-Formen folgen nicht der llama-Bauart qwen35moe); der Host-Test
#: läuft darum auf einem echten Modellpaar desselben Quellmodells: UDS7_GGML_TEST_ROH (mit der Regel konvertiert, Tensor roh) und
#: UDS7_GGML_TEST_GEPACKT (Archiv vor der Regel, Tensor gepackt).
HOST_VARS = ("UDS7_GGML_HOST", "UDS7_GGML_LLAMA", "UDS7_GGML_TEST_ROH", "UDS7_GGML_TEST_GEPACKT")
mit_host = pytest.mark.skipif(not all(os.environ.get(v) for v in HOST_VARS) or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                              reason=f"Host-Test braucht {', '.join(HOST_VARS)} und eine Karte")


def test_ablage_urteil_regel() -> None:
    u = konverter.ablage_urteil(1000, 999, get_rows=True)
    assert u["art"] == "roh_zusammenhaengend" and u["quote_gepackt"] == 0.999
    assert konverter.ablage_urteil(1000, 990, get_rows=True)["art"] == "gepackt"      # genau 0,99: nicht darüber
    assert konverter.ablage_urteil(1000, 500, get_rows=True)["art"] == "gepackt"
    assert konverter.ablage_urteil(1000, 1000, get_rows=False)["art"] == "gepackt"    # nur Eingangstensoren
    assert set(konverter.GET_ROWS_TENSOREN) == {"token_embd.weight", "per_layer_token_embd.weight"}


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> dict:
    basis = tmp_path_factory.mktemp("ablage-roh")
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
    return {"basis": basis, "hf": hf, "gguf": gguf}


def _lage(archiv: Path, mitglied: str) -> list[tuple[int, int, int, int]]:
    """(Rohbytes, gespeichert, Lage in der Datei, Art) je Chunk, wie der Host sie über uds7_chunks_gespeichert_info liest."""
    a = nativ.Archiv(archiv)
    try:
        felder = (c.c_uint64 * 4)()
        aus = []
        for i in range(a.chunks(mitglied)):
            assert int(a._lib.zenith_uds7_chunks_gespeichert_info(a.handle(), a.datei(mitglied), i, felder)) == 0
            aus.append(tuple(int(x) for x in felder))
        return aus
    finally:
        a.close()


@pytest.fixture(scope="module")
def modelle(probe: dict) -> dict:
    if GRUND is not None:
        pytest.skip(GRUND)
    roh = probe["basis"] / "roh-uds7"
    konverter.konvertieren(probe["gguf"], roh, faeden=1, quantisiert=True, begleit_aus=probe["hf"], pruefakte=False)
    alt = probe["basis"] / "gepackt-uds7"   # wie ein Archiv vor der Regel: Schwelle unerreichbar, der Tensor bleibt gepackt
    mp = pytest.MonkeyPatch()
    mp.setattr(konverter, "ROH_QUOTE_AB", 2.0)
    try:
        erg = konverter.konvertieren(probe["gguf"], alt, faeden=1, quantisiert=True, begleit_aus=probe["hf"], pruefakte=False)
    finally:
        mp.undo()
    assert erg["rundreise"]["bitgleich"]
    return {"roh": roh, "alt": alt}


@mit_bibliothek
def test_get_rows_tensor_roh_zusammenhaengend_und_bytegleich(modelle: dict) -> None:
    with A.Uds7Modell(modelle["roh"]) as m:
        e = m.eintrag("token_embd.weight")
        assert e["ablage"]["art"] == "roh_zusammenhaengend" and e["ablage"]["quote_gepackt"] > konverter.ROH_QUOTE_AB
        assert "ablage" not in m.eintrag("output.weight")        # übrige Tensoren: keine Regel, gepackt wie bisher
        assert sum(1 for x in m.manifest["tensoren"] if x["archiv"] == e["archiv"]) == 1   # eigenes Archiv
        assert m.manifest["archive"][e["archiv"]]["ablage"] == "roh_zusammenhaengend"
        archiv = m.ordner / e["archiv"]
        teile = _lage(archiv, e["mitglied"])
        assert all(art == 0 and r == g for r, g, _, art in teile)
        pos = teile[0][2]
        for r, _, lage, _ in teile:                              # lückenlos hintereinander
            assert lage == pos
            pos += r
        assert pos - teile[0][2] == e["bytes"]
        with archiv.open("rb") as f:                             # der Datei-Bereich ist der Tensor
            f.seek(teile[0][2])
            assert hashlib.sha256(f.read(e["bytes"])).hexdigest() == e["sha256"]


@mit_bibliothek
def test_gepackt_wenn_schwelle_nicht_erreicht(modelle: dict) -> None:
    with A.Uds7Modell(modelle["alt"]) as m:
        e = m.eintrag("token_embd.weight")
        assert e["ablage"]["art"] == "gepackt" and "bytes_archiv_roh" not in e["ablage"]
        assert any(art != 0 for _, _, _, art in _lage(m.ordner / e["archiv"], e["mitglied"]))


@mit_host
@mit_bibliothek
def test_host_abbild_und_rueckfall_gleiche_ids() -> None:
    """Roh abgelegt: Datei-Abbild (bytes_datei_abbild > 0); mit ggml_abbild=False und mit dem alten, gepackten Archiv der bisherige
    Weg (Kopie); alle drei liefern dieselben gierigen IDs. Im Kindprozess (ggml-DLLs nicht im Testprozess)."""
    import subprocess
    import sys

    prog = (
        "import json, sys; from uds7modell import ggml\n"
        "aus = []\n"
        "for ordner, abbild in ((sys.argv[1], None), (sys.argv[1], False), (sys.argv[2], None)):\n"
        "    t = {'ggml_ctx': 256, 'ggml_abbild': abbild}\n"
        "    g = ggml.laden(ordner, geraet='cuda:0', tempo=t)\n"
        "    try:\n"
        "        e = g.erzeugen([1, 5, 9, 17, 33], optionen={'num_ctx': 256, 'num_predict': 12, 'temperature': 0})\n"
        "        aus.append([e['ids'], g.tempo['geladen']['bytes_datei_abbild']])\n"
        "    finally:\n"
        "        g.close()\n"
        "print(json.dumps(aus))\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, os.environ["UDS7_GGML_TEST_ROH"], os.environ["UDS7_GGML_TEST_GEPACKT"]], capture_output=True, text=True,
                       encoding="utf-8", timeout=600, check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert r.returncode == 0, r.stderr[-3000:]
    (ids_abbild, b_abbild), (ids_kopie, b_kopie), (ids_alt, b_alt) = json.loads(r.stdout.strip().splitlines()[-1])
    assert b_abbild > 0 and b_kopie == 0 and b_alt == 0
    assert ids_abbild == ids_kopie == ids_alt and len(ids_abbild) > 0
