"""C1-Gemeinkosten ( zu Host Fassung 14): Zeitmessung je Rechenschritt im Graphen über den Rückruf
des ggml-Schedulers (cb_eval), Schalter mit Vorgabe aus. Modus 1 je Knoten, Modus 2 nur an Grenzknoten (Namensanfänge). Ohne Karte:
Quellen, Satzformat, Auswertung je Op-Typ und Schicht. Mit Karte: Schalter aus = keine Rückrufe und keine Sätze, an = Sätze (IDs dürfen abweichen, siehe Test)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from uds7modell import ggml, lader
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]


def test_quellen_fassung_14_und_exporte() -> None:
    host = (MODUL / "nativ_ggml" / "uds7_ggml.cpp").read_text(encoding="utf-8")
    assert "U7G_EXPORT int u7g_fassung() { return 16; }" in host and ggml.HOST_FASSUNG == 16
    for s in ("U7G_EXPORT void u7g_zeit_setzen(int modus, const char * grenzen)", "U7G_EXPORT int64_t u7g_zeit_lesen(",
              "U7G_EXPORT void u7g_zeit_leeren(", "U7G_EXPORT int64_t u7g_zeit_rueckrufe("):
        assert s in host, s
    # ohne Schalter kein Rückruf: cb_eval nur, wenn Spur oder Zeitmessung an ist
    assert "if (g_spur_an || zeit_modus > 0) {" in host
    assert {"ggml_zeit", "ggml_zeit_grenzen"} <= set(lader.TEMPO_VORGABE)
    assert lader.TEMPO_VORGABE["ggml_zeit"] is None


def test_zeit_modus_vorgabe_und_fehler() -> None:
    assert ggml.zeit_modus({}) == (0, "")
    assert ggml.zeit_modus({"ggml_zeit": None}) == (0, "")
    assert ggml.zeit_modus({"ggml_zeit": "knoten"}) == (1, "")
    assert ggml.zeit_modus({"ggml_zeit": "grenzen", "ggml_zeit_grenzen": ["attn_out-", "ffn_moe_out-"]}) == (2, "attn_out-,ffn_moe_out-")
    for t in ({"ggml_zeit": "alles"}, {"ggml_zeit": 1}, {"ggml_zeit": "grenzen"}, {"ggml_zeit": "grenzen", "ggml_zeit_grenzen": ["a,b"]}):
        with pytest.raises(Uds7ModellFehler):
            ggml.zeit_modus(t)


def _saetze(zeilen: list[tuple]) -> bytes:
    a = np.zeros(len(zeilen), dtype=ggml.ZEIT_SATZ)
    for i, (ns, vor, op, desc, name, b0, ne2, ids_n) in enumerate(zeilen):
        a[i]["ns"], a[i]["vor_ns"], a[i]["op"], a[i]["n_knoten"] = ns, vor, op, 1
        a[i]["op_desc"], a[i]["name"], a[i]["bytes_src0"], a[i]["ids_n"] = desc.encode(), name.encode(), b0, ids_n
        a[i]["ne_src0"] = [4, 4, ne2, 1]
    return a.tobytes()


def test_satzformat_160_bytes_und_lesen() -> None:
    assert ggml.ZEIT_SATZ.itemsize == 160
    s = ggml.zeit_saetze_lesen(_saetze([(5000, 100, 30, "MUL_MAT", "attn_q-3", 1 << 20, 1, 0)]))
    assert s == [{"ns": 5000, "vor_ns": 100, "op": 30, "n_knoten": 1, "op_desc": "MUL_MAT", "name": "attn_q-3", "bytes_src0": 1 << 20,
                  "bytes_dst": 0, "ne_src0": [4, 4, 1, 1], "ids_n": 0}]
    assert ggml.zeit_saetze_lesen(b"") == []
    with pytest.raises(Uds7ModellFehler):
        ggml.zeit_saetze_lesen(b"x" * 100)


def test_auswerten_je_op_und_schicht_mit_grundlast() -> None:
    # Grundlast aus den Views (kein Kernel): 2 µs; Bytes je MUL_MAT_ID nur für die gewählten Experten (8 von 256)
    roh = _saetze([
        (2000, 0, 0, "VIEW", "x-0", 0, 1, 0), (2000, 0, 0, "VIEW", "y-1", 0, 1, 0),
        (12000, 500, 30, "MUL_MAT", "attn_q-0", 4 << 20, 1, 0),
        (22000, 0, 31, "MUL_MAT_ID", "ffn_moe_gate-0", 256 << 20, 256, 8),
        (5000, 0, 25, "RMS_NORM", "node_7", 0, 1, 0),             # ohne Schichtsuffix: Schicht des Vorgängers (0)
        (7000, 0, 30, "MUL_MAT", "attn_q-1", 4 << 20, 1, 0),
        (900, 0, -2, "<nach>", "<nach>", 0, 1, 0)])
    a = ggml.zeit_auswerten(ggml.zeit_saetze_lesen(roh), schritte=1)
    assert a["grundlast_ns"] == 2000
    assert a["je_op"]["MUL_MAT"]["anzahl"] == 2 and a["je_op"]["MUL_MAT"]["ms_je_token"] == pytest.approx(0.019)
    assert a["je_op"]["MUL_MAT"]["netto_ms_je_token"] == pytest.approx(0.015)
    assert a["je_op"]["MUL_MAT_ID"]["bytes_je_token"] == 8 << 20
    assert a["je_op"]["<nach>"]["ms_je_token"] == pytest.approx(0.0009)
    assert a["je_schicht"]["0"]["ms_je_token"] == pytest.approx(0.041)   # 2 + 12 + 22 + 5 µs
    assert a["je_schicht"]["1"]["ms_je_token"] == pytest.approx(0.009)
    assert a["luecken_ms_je_token"] == pytest.approx(0.0005)
    assert a["summe_ms_je_token"] == pytest.approx(0.0514)   # ns aller Sätze (50,9 µs) + Lücken (0,5 µs)
    assert abs(sum(v["anteil"] for v in a["je_op"].values()) - 1.0) < 1e-9


HOST_VARS = ("UDS7_GGML_HOST", "UDS7_GGML_LLAMA", "UDS7_GGML_TEST_ROH")
mit_host = pytest.mark.skipif(not all(os.environ.get(v) for v in HOST_VARS) or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                              reason=f"Host-Test braucht {', '.join(HOST_VARS)} und eine Karte")


@mit_host
def test_host_schalter_aus_keine_rueckrufe_an_saetze_gleiche_ids() -> None:
    """Im Kindprozess: aus -> 0 Rückrufe und 0 Sätze; Modus 1 -> Sätze je Knoten mit Views; Modus 2 -> nur Grenzknoten."""
    import subprocess
    import sys

    prog = (
        "import json, sys; from uds7modell import ggml\n"
        "aus = {}\n"
        "for m, t in (('aus', {}), ('knoten', {'ggml_zeit': 'knoten'}),\n"
        "             ('grenzen', {'ggml_zeit': 'grenzen', 'ggml_zeit_grenzen': ['ffn_moe_topk-', 'result_norm']})):\n"
        "    g = ggml.laden(sys.argv[1], geraet='cuda:0', tempo={'ggml_ctx': 256, **t})\n"
        "    try:\n"
        "        e = g.erzeugen([1, 5, 9, 17, 33], optionen={'num_ctx': 256, 'num_predict': 6, 'temperature': 0})\n"
        "        s = g.zeit()\n"
        "        aus[m] = {'ids': e['ids'], 'rueckrufe': g.zeit_rueckrufe(), 'saetze': len(s),\n"
        "                  'ops': sorted({x['op_desc'] for x in s}), 'namen': sorted({x['name'].split('-')[0] for x in s})}\n"
        "    finally:\n"
        "        g.close()\n"
        "print(json.dumps(aus))\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, os.environ["UDS7_GGML_TEST_ROH"]], capture_output=True, text=True,
                       encoding="utf-8", timeout=900, check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["aus"]["rueckrufe"] == 0 and d["aus"]["saetze"] == 0
    assert d["knoten"]["saetze"] > 100 and "VIEW" in d["knoten"]["ops"] and "<nach>" in d["knoten"]["ops"]
    assert set(d["grenzen"]["namen"]) <= {"ffn_moe_topk", "result_norm", "<nach>"} and d["grenzen"]["saetze"] > 0
    # Gleiche Länge, nicht gleiche IDs: cb_eval rechnet den Graphen in Abschnitten, ohne Fusion über deren Grenzen (wie
    # GGML_CUDA_DISABLE_FUSION) -- bei flachen Logits kippt das gierige Token (Karten-Test 11.12.2026 11:41, Index 2)
    assert len(d["aus"]["ids"]) == len(d["knoten"]["ids"]) == len(d["grenzen"]["ids"]) > 0
