"""Expertencache der Karte im ggml-Weg. Der Host (Fassung 10) legt die Experten aller
Stammschichten gepinnt in den RAM (Schalter Bit 4) und schaltet den vorhandenen Cache von llama.cpp ein (llama_moe_cache, Slots auf der
Karte, Fehlgriffe lädt die Karte im Graphen nach); die sechste u7g-Patchstelle liefert die Zähler je Kontext. Ohne Karte: Vorgaben,
Schichtwahl, Zähler, Quellen. Mit Karte: gleiche IDs mit kaltem und warmem Cache, Zähler stimmig."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from uds7modell import ggml, lader
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]


def test_vorgabe_aus_frei_fest() -> None:
    r = ggml.MOE_CACHE_RESERVE_MIB
    assert ggml.moe_cache_vorgabe({}) == (0, r)
    assert ggml.moe_cache_vorgabe({"ggml_moe_cache": None}) == (0, r)
    assert ggml.moe_cache_vorgabe({"ggml_moe_cache": 0}) == (0, r)
    assert ggml.moe_cache_vorgabe({"ggml_moe_cache": "frei"}) == (-1, r)
    assert ggml.moe_cache_vorgabe({"ggml_moe_cache": -1, "ggml_moe_cache_reserve_mib": 1000}) == (-1, 1000)
    assert ggml.moe_cache_vorgabe({"ggml_moe_cache": 4096, "ggml_moe_cache_reserve_mib": 0}) == (4096, 0)


@pytest.mark.parametrize("tempo", [{"ggml_moe_cache": "viel"}, {"ggml_moe_cache": -5}, {"ggml_moe_cache": True},
                                   {"ggml_moe_cache": 1.5}, {"ggml_moe_cache": 512, "ggml_moe_cache_reserve_mib": -1}])
def test_vorgabe_falsch(tempo: dict) -> None:
    with pytest.raises(Uds7ModellFehler):
        ggml.moe_cache_vorgabe(tempo)


def test_ram_schichten_ohne_mtp() -> None:
    assert ggml.moe_cache_ram_schichten(list(range(41)), 40) == 40     # qwen4exp: nextn blk.40 bleibt auf der Karte
    assert ggml.moe_cache_ram_schichten(list(range(40)), None) == 40
    assert ggml.moe_cache_ram_schichten([3, 1, 2, 0], None) == 4
    with pytest.raises(Uds7ModellFehler):
        ggml.moe_cache_ram_schichten([7], 7)


def test_schichten_aus_namen() -> None:
    namen = ["blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight", "blk.2.ffn_gate_up_exps.weight", "blk.1.attn_q.weight",
             "token_embd.weight", "blk.40.ffn_down_exps.weight", "blk.3.ffn_up_shexp.weight"]
    assert ggml.schichten_mit_exps(namen) == [0, 2, 40]
    assert ggml.moe_cache_ram_schichten(ggml.schichten_mit_exps(namen), 40) == 3
    assert ggml.schichten_mit_exps(["token_embd.weight"]) == []


def test_zaehler_lesen() -> None:
    z = ggml.moe_cache_zaehler_lesen([30, 10, 4096, 0, 0, 0, 512, 10 << 30, 1 << 30])
    assert z["klein"] == {"treffer": 30, "fehlgriffe": 10, "bytes_geladen": 4096, "quote": 0.75}
    assert z["gross"]["quote"] is None
    assert (z["slots"], z["bytes_host_experten"], z["cache_bytes"]) == (512, 10 << 30, 1 << 30)


def test_quellen_stimmen() -> None:
    """Host, Patch und Vorgabe passen zusammen: Fassung 15 (seit der BF16-Umformung), beide Exporte, Schalter Bit 4, sechste Patchstelle."""
    host = (MODUL / "nativ_ggml" / "uds7_ggml.cpp").read_text(encoding="utf-8")
    patch = (MODUL / "nativ_ggml" / "patches" / "llama-b13146-init-from-user-optional.patch").read_text(encoding="utf-8")
    assert "U7G_EXPORT int u7g_fassung() { return 19; }" in host and ggml.HOST_FASSUNG == 19
    for s in ("U7G_EXPORT void u7g_moe_cache_setzen(", "U7G_EXPORT int u7g_moe_cache_zaehler(", "schalter & 16",
              "llama_moe_cache_get_stats", "cp.moe_cache_cpu_share = cache_bytes > 0 ? g_moe_cache_cpu_anteil.load() : 0.0f;"):
        assert s in host, s
    for s in ("+    LLAMA_API bool llama_moe_cache_get_stats(struct llama_context * ctx, uint64_t * out);",
              "+void llama_moe_cache::get_stats(uint64_t * out) {", "+bool llama_context::moe_cache_get_stats(uint64_t * out) {"):
        assert s in patch, s
    patch.encode("ascii")
    assert {"ggml_moe_cache", "ggml_moe_cache_reserve_mib", "ggml_moe_quelle"} <= set(lader.TEMPO_VORGABE)


HOST_VARS = ("UDS7_GGML_HOST", "UDS7_GGML_LLAMA", "UDS7_GGML_TEST_ROH")
mit_host = pytest.mark.skipif(not all(os.environ.get(v) for v in HOST_VARS) or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                              reason=f"Host-Test braucht {', '.join(HOST_VARS)} und eine Karte")


@mit_host
def test_host_cache_kalt_warm_gleiche_ids() -> None:
    """Kleiner Cache (1024 MiB, Fehlgriffe sicher): zweimal derselbe Prompt im selben Kontext -- kalt und warm dieselben gierigen IDs;
    die Zähler zählen Treffer und Fehlgriffe, die geladenen Bytes sind ganze Experten, die Cachegröße ist die vorgegebene.
    Im Kindprozess (ggml-DLLs nicht im Testprozess)."""
    import subprocess
    import sys

    prog = (
        "import json, sys; from uds7modell import ggml\n"
        "t = {'ggml_ctx': 256, 'ggml_moe_cache': 1024}\n"
        "g = ggml.laden(sys.argv[1], geraet='cuda:0', tempo=t)\n"
        "try:\n"
        "    aus = []\n"
        "    for _ in range(2):\n"
        "        e = g.erzeugen([1, 5, 9, 17, 33], optionen={'num_ctx': 256, 'num_predict': 12, 'temperature': 0})\n"
        "        aus.append([e['ids'], g.moe_cache_zaehler()])\n"
        "    print(json.dumps({'laeufe': aus, 'stand': g.tempo['moe_cache'], 'cpu_moe': g.tempo['cpu_moe']}))\n"
        "finally:\n"
        "    g.close()\n")
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", prog, os.environ["UDS7_GGML_TEST_ROH"]], capture_output=True, text=True,
                       encoding="utf-8", timeout=900, check=False, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    (ids_kalt, z_kalt), (ids_warm, z_warm) = d["laeufe"]
    assert ids_kalt == ids_warm and len(ids_kalt) > 0
    assert d["stand"]["experten_gepinnt"] and d["stand"]["vorgabe_mib"] == 1024 and d["cpu_moe"] > 0
    assert z_kalt["cache_bytes"] == 1024 << 20 and z_kalt["slots"] > 0 and z_kalt["bytes_host_experten"] > 0
    k, w = z_kalt["klein"], z_warm["klein"]
    assert k["fehlgriffe"] > 0 and w["treffer"] + w["fehlgriffe"] > k["treffer"] + k["fehlgriffe"]
    assert w["bytes_geladen"] >= k["bytes_geladen"] > 0
