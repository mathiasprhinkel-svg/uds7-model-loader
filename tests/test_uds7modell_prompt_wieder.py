"""Gemeinsamer Prompt-Anfang bleibt im Speicher (Tempo ggml_prompt_wieder, Host-Symbol u7g_prefill_wieder, llama_memory_seq_rm wie
llama-server mit cache_prompt; 23.12.2026). Voller Neurechenweg als Rückfall für rekurrente und hybride Speicher (seq_rm lehnt ab) und
für den kleinen SWA-Cache ohne Fenster vor der Abweichung. Vorgabe aus (opt-in): übernommen wird nur bis zur Teilschrittgrenze und
höchstens bis zum Ende des letzten Prompts, darunter Grund 4 (gemma4 wich mit der Übernahme beliebiger Anfänge auf der Karte um bis zu
8,03 ab, 23.12.2026). Ohne Karte: Vorgabe, Fehlerwege, Quelle des Hosts, MTP-Weg vergisst den
Speicher; mit gebautem Host und Modellen (UDS7_GGML_HOST, UDS7_GGML_LLAMA, UDS7_GGML_TEST_DICHT bzw. UDS7_GGML_TEST_HYBRID) im
Kindprozess auf der CPU ohne torch: übernommene Token, Logits bitgleich zum Weg Prefill n-1 plus Schritt, Rückfall beim Hybridmodell."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from uds7modell import ggml, lader
from uds7modell.fehler import Uds7ModellFehler

MODUL = Path(__file__).resolve().parents[1]
QUELLE = MODUL / "nativ_ggml" / "uds7_ggml.cpp"


class _Host:
    u7g_prefill_wieder = object()


def test_vorgabe() -> None:
    assert "ggml_prompt_wieder" in lader.TEMPO_VORGABE and lader.TEMPO_VORGABE["ggml_prompt_wieder"] is None
    assert ggml.prompt_wieder_vorgabe({}, _Host()) == (False, "Vorgabe: aus")
    assert ggml.prompt_wieder_vorgabe({"ggml_prompt_wieder": None}, _Host()) == (False, "Vorgabe: aus")
    assert ggml.prompt_wieder_vorgabe({"ggml_prompt_wieder": True}, _Host()) == (True, "vorgegeben")
    assert ggml.prompt_wieder_vorgabe({"ggml_prompt_wieder": "an"}, _Host()) == (True, "vorgegeben")
    for aus in (False, 0, "aus"):
        assert ggml.prompt_wieder_vorgabe({"ggml_prompt_wieder": aus}, _Host())[0] is False
    assert ggml.prompt_wieder_vorgabe({"ggml_prompt_wieder": "an"}, object()) == (False, "Host ohne u7g_prefill_wieder")
    assert ggml.WIEDER_GRUENDE[4] == "gemeinsamer Anfang kürzer als ein Teilschritt"
    with pytest.raises(Uds7ModellFehler, match="ggml_prompt_wieder"):
        ggml.prompt_wieder_vorgabe({"ggml_prompt_wieder": "halb"}, _Host())


def test_host_quelle() -> None:
    q = QUELLE.read_text(encoding="utf-8")
    for name, _, _ in ggml.WIEDER_SYMBOLE:
        assert f"U7G_EXPORT {'void' if name.endswith('vergessen') else 'int'} {name}(int64_t kontext" in q, name
    rumpf = q[q.index("U7G_EXPORT int u7g_prefill_wieder("):q.index("U7G_EXPORT int u7g_prefill_wieder_info(")]
    assert "std::min<int>(int(k->ids.size()), n - 1)" in rumpf          # mindestens das letzte Token wird gerechnet
    assert "!L.memory_seq_rm(mem, 0, gemeinsam, -1)" in rumpf           # rekurrent/hybrid: Rückfall
    # SWA-Fenster fehlt: Rückfall; geprüft VOR seq_rm (danach sähe ein leerer SWA-Cache mit pos_min -1 vollständig aus)
    assert "(pos_min < 0 || pos_min > std::max(0, gemeinsam - n_swa))" in rumpf
    assert rumpf.index("L.memory_seq_pos_min(mem, 0)") < rumpf.index("L.memory_seq_rm(mem, 0, gemeinsam, -1)")
    assert "u7g_prefill(kontext, ids, n)" in rumpf                      # voller Neurechenweg
    # nur Token aus denselben Teilschritten wie beim Neurechnen ab 0: Teilschrittgrenze, höchstens bis zum Ende des letzten Prompts
    assert "const int schritt = (k->n_batch % k->n_ubatch == 0) ? k->n_ubatch : k->n_batch;" in rumpf
    assert "std::min(gemeinsam, k->prefill_n)" in rumpf and "gemeinsam = (roh / schritt) * schritt;" in rumpf
    assert "if (gemeinsam == 0) k->wieder_grund = 4;" in rumpf
    assert rumpf.index("gemeinsam = (roh / schritt) * schritt;") < rumpf.index("L.memory_seq_pos_min(mem, 0)")
    assert "dekodieren(k, k->ids.data() + gemeinsam, n - gemeinsam, n)" in rumpf   # Promptweg nach der vollen Länge
    schritt = q[q.index("U7G_EXPORT int u7g_schritt("):q.index("// Zeiger auf die Logits der letzten Stelle")]
    assert "k->ids.push_back(t);" in schritt and "k->ids.clear();" in schritt
    voll = q[q.index("U7G_EXPORT int u7g_prefill(int64_t"):q.index("U7G_EXPORT int u7g_prefill_wieder(")]
    assert "if (r < 0) k->ids.clear();" in voll and "k->prefill_n = n;" in voll
    assert "k->n_ubatch = std::max(int(cp.n_ubatch), 1);" in q


def test_mtp_weg_vergisst_den_speicher() -> None:
    q = inspect.getsource(ggml.GgmlModell.erzeugen_spek)
    assert q.index("u7g_prefill_wieder_vergessen(self.kontext)") < q.index("self.spek.u7s_erzeugen(")


def test_mtp_weg_meldet_prompt_wieder() -> None:
    # Prefill-Option in beiden Wegen (-12-22T06:40): uds7_spec rechnet ganz neu, das Ergebnis sagt es
    q = inspect.getsource(ggml.GgmlModell.erzeugen)
    mtp = q[q.index("sp = self.erzeugen_spek(ids, grenze)"):q.index("rng = None if gierig")]
    assert '"prompt_wieder": {"uebernommen": 0, "neu_gerechnet": len(ids),' in mtp
    assert "MTP_WIEDER_GRUND if" in mtp
    spec = (MODUL / "nativ_ggml" / "uds7_spec.cpp").read_text(encoding="utf-8")
    erz = spec[spec.index("U7S_EXPORT int u7s_erzeugen("):]
    # der Speicher wird geleert, bevor der Prompt in den Stapel kommt: kein Rest des vorigen Laufs bleibt stehen
    assert erz.index("llama_memory_clear(llama_get_memory(s->ctx_tgt), true);") < erz.index("bp.add(prompt[i], i, seq, false);")


def test_prefill_rate_zaehlt_nur_neu_gerechnete() -> None:
    q = inspect.getsource(ggml.GgmlModell.erzeugen)
    assert 'round(self.wieder["neu_gerechnet"] / t_prompt, 3)' in q and '"prompt_wieder": dict(self.wieder)' in q


HOST = os.environ.get("UDS7_GGML_HOST")
LLAMA = os.environ.get("UDS7_GGML_LLAMA")
HOST_DA = bool(HOST and LLAMA and Path(HOST).is_file() and Path(LLAMA).is_dir())

PROG = (
    "import json, sys\n"
    "sys.modules['torch'] = None\n"
    "import numpy as np\n"
    "from uds7modell import lader\n"
    "g = lader.laden(sys.argv[1], geraet='cpu', tempo={'rechenweg': 'ggml', 'ggml_ctx': 1024, 'ggml_host': sys.argv[2],\n"
    "                                                   'ggml_ordner': sys.argv[3], 'ggml_faeden': 4, 'ggml_ubatch': 4,\n"
    "                                                   'ggml_prompt_wieder': 'an'})\n"
    "a = lader.prompt_ids(g.tok, 'Die Hauptstadt von Frankreich ist Paris. Die Hauptstadt von Deutschland ist')\n"
    "b = a[:2] + list(g.tok.kodieren(' Zwei plus zwei ergibt'))   # gemeinsam 2 Token, unter einem Teilschritt\n"
    "def p(ids):\n"
    "    arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int32)); g.lib.u7g_prefill(g.kontext, arr.ctypes.data, len(arr))\n"
    "p(a); bezug = g.logits()\n"
    "p(b); bezug_b = g.logits()\n"
    "g.prefill(a); erst = dict(g.wieder)\n"
    "g.prefill(a); zweit = dict(g.wieder); z = g.logits()\n"
    "g.prefill(b); kurz = dict(g.wieder); zb = g.logits()\n"
    "print(json.dumps({'stand': g.tempo['prompt_wieder'], 'erst': erst, 'zweit': zweit, 'kurz': kurz, 'n': len(a), 'n_b': len(b),\n"
    "                  'gemeinsam_ab': next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))),\n"
    "                  'max_abs': float(np.abs(z - bezug).max()), 'max_abs_b': float(np.abs(zb - bezug_b).max())}))\n"
    "g.close()\n")


def _lauf(modell: str) -> dict:
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", PROG, modell, str(HOST), str(LLAMA)], capture_output=True, text=True,
                       encoding="utf-8", timeout=600, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CUDA_VISIBLE_DEVICES": "-1", "UDS7_GGML_PROTOKOLL": "0"})
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not (HOST_DA and os.environ.get("UDS7_GGML_TEST_DICHT")),
                    reason="UDS7_GGML_HOST, UDS7_GGML_LLAMA und UDS7_GGML_TEST_DICHT (dichtes UDS7-Modell ohne SWA) nötig")
def test_dicht_uebernimmt_den_anfang() -> None:
    e = _lauf(os.environ["UDS7_GGML_TEST_DICHT"])
    assert e["stand"]["wert"] is True, e
    assert e["erst"]["rueckfall"] == ggml.WIEDER_GRUENDE[4], e   # im Speicher stand b (2 Token gemeinsam mit a)
    ueber = ((e["n"] - 1) // 4) * 4   # bis zur Teilschrittgrenze (ubatch 4)
    assert e["zweit"] == {"uebernommen": ueber, "neu_gerechnet": e["n"] - ueber, "rueckfall": None}, e
    assert e["max_abs"] == 0.0, e   # bitgleich zum vollen Neurechnen
    # b teilt mit a nur 2 Token (wie ein BOS-Anfang) und bleibt unter einem Teilschritt: Grund 4, ganz neu, bitgleich
    assert e["gemeinsam_ab"] == 2, e
    assert e["kurz"] == {"uebernommen": 0, "neu_gerechnet": e["n_b"], "rueckfall": ggml.WIEDER_GRUENDE[4]}, e
    assert e["max_abs_b"] == 0.0, e


@pytest.mark.skipif(not (HOST_DA and os.environ.get("UDS7_GGML_TEST_HYBRID")),
                    reason="UDS7_GGML_HOST, UDS7_GGML_LLAMA und UDS7_GGML_TEST_HYBRID (rekurrent-hybrides UDS7-Modell) nötig")
def test_hybrid_rechnet_ganz_neu() -> None:
    e = _lauf(os.environ["UDS7_GGML_TEST_HYBRID"])
    assert e["zweit"]["uebernommen"] == 0 and e["zweit"]["neu_gerechnet"] == e["n"], e
    assert e["zweit"]["rueckfall"] == ggml.WIEDER_GRUENDE[1], e
    assert e["kurz"]["rueckfall"] == ggml.WIEDER_GRUENDE[4], e   # Grenze vor seq_rm geprüft
