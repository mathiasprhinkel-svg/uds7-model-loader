"""Weg ohne torch (Linux-Lauf 15.12.2026): der Rechenweg ggml (native Engine zuerst), Konverter und Prüfen
brauchen torch nicht. In der Vorversion importierten `lader` und die Bauarten qwen35/qwen35moe torch beim Laden des Moduls; in WSL2 Ubuntu
ohne torch lief das Paket deshalb nicht. Geprüft wird in Kindprozessen mit gesperrtem torch (`sys.modules['torch'] = None`), denn im
Testprozess hat ein anderer Test torch meist schon geladen:

- alle Module des Pakets lassen sich importieren, torch bleibt ungeladen; ein Zugriff auf torch meldet `TorchFehlt` mit Grund;
- `GgmlModell.erzeugen` (Host durch eine Attrappe mit fester Logit-Tabelle ersetzt) rechnet gierig und mit Ziehung ohne torch;
- `lader.laden` mit Rückfall auf den eigenen Rechenweg meldet ohne torch den Grund der Wahl (kein ImportError ohne Zusammenhang).

Dazu die Ziehung `lader.naechstes_np` selbst: Verteilung gleich der torch-Rechnung von `lader.naechstes` (wenn torch da ist),
Häufigkeiten, gleicher seed gleiche Folge."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from uds7modell import lader
from uds7modell.fehler import TorchFehlt, Uds7ModellFehler

_REFERENZ = Path(__file__).resolve().parents[1] / "referenz"
TORCH_DA = importlib.util.find_spec("torch") is not None

#: Kopf jedes Kindprozesses: torch sperren, Paket aus referenz/
_KOPF = f"""
import json, sys
sys.modules["torch"] = None
sys.path.insert(0, {str(_REFERENZ)!r})
"""


def _kind(code: str) -> dict:
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", _KOPF + code], capture_output=True, text=True, encoding="utf-8",
                       timeout=120, check=False)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_paket_ohne_torch_importierbar() -> None:
    erg = _kind("""
import importlib, pkgutil
import uds7modell
fehl = {}
namen = sorted(m.name for m in pkgutil.walk_packages(uds7modell.__path__, "uds7modell.") if not m.name.endswith("__main__"))
for n in namen:
    try:
        importlib.import_module(n)
    except Exception as f:
        fehl[n] = f"{type(f).__name__}: {f}"
from uds7modell import bauarten, lader, torch_spaet
from uds7modell.fehler import TorchFehlt, Uds7ModellFehler
geladen = torch_spaet.geladen()
try:
    lader.torch.float32
    zugriff = "kein Fehler"
except TorchFehlt as f:
    zugriff = {"import_error": isinstance(f, ImportError), "modul_fehler": isinstance(f, Uds7ModellFehler), "text": str(f)}
print(json.dumps({"namen": namen, "fehl": fehl, "geladen": geladen, "zugriff": zugriff,
                  "qwen35": bauarten.holen("qwen35").FAMILIE, "qwen35moe": bauarten.holen("qwen35moe").FAMILIE,
                  "danach": torch_spaet.geladen()}))
""")
    assert erg["fehl"] == {}
    assert {"uds7modell.lader", "uds7modell.ggml", "uds7modell.bauarten.qwen35", "uds7modell.bauarten.qwen35moe", "uds7modell.cli",
            "uds7modell.konverter", "uds7modell.gegenprobe", "uds7modell.benchmark", "uds7modell.speicher"} <= set(erg["namen"])
    assert erg["geladen"] is False and erg["danach"] is False
    assert erg["zugriff"]["import_error"] and erg["zugriff"]["modul_fehler"]
    assert "rechenweg=eigen" in erg["zugriff"]["text"] and "ggml" in erg["zugriff"]["text"]
    assert (erg["qwen35"], erg["qwen35moe"]) == ("qwen3_5", "qwen3_5_moe")


def test_ggml_erzeugen_ohne_torch() -> None:
    """Attrappe des Hosts: Logits hängen nur vom letzten Token ab (feste Tabelle 8 x 8, Ende-Token 7). Gierig folgt die Kette dem
    argmax der Zeilen; mit Ziehung (top_k 3) liegt jedes Token unter den drei größten der Zeile davor, gleicher seed gibt dieselbe
    Folge. torch bleibt ungeladen."""
    erg = _kind("""
import threading
import numpy as np
from uds7modell import ggml, torch_spaet

T = np.random.default_rng(5).normal(size=(8, 8)).astype(np.float32)
T[:, 7] = -30.0                                   # Ende-Token nie gierig
T[3, 7] = 30.0                                    # nach Token 3 kommt das Ende

class Tok:
    def dekodieren(self, ids):
        return "".join(chr(97 + int(i)) for i in ids)

class Attrappe(ggml.GgmlModell):
    def __init__(self):
        self.tempo, self.spek_handle, self.spek_an, self.tok, self.ende, self.n_vocab = {"n_ctx": 64}, 0, True, Tok(), {7}, 8
        self._sperre, self.letztes = threading.Lock(), 0
    def logits(self):
        return T[self.letztes].copy()
    def prefill(self, ids):
        self.letztes = int(ids[-1]); return int(np.argmax(T[self.letztes]))
    def schritt(self, t):
        self.letztes = int(t); return int(np.argmax(T[self.letztes]))

m = Attrappe()
gierig = m.erzeugen([0, 1], optionen={"temperature": 0, "num_predict": 12, "num_ctx": 64}, logit_schritte=2)
z1 = m.erzeugen([0, 1], optionen={"temperature": 0.9, "top_k": 3, "seed": 11, "num_predict": 20, "num_ctx": 64})
z2 = m.erzeugen([0, 1], optionen={"temperature": 0.9, "top_k": 3, "seed": 11, "num_predict": 20, "num_ctx": 64})
z3 = m.erzeugen([0, 1], optionen={"temperature": 0.9, "top_k": 3, "seed": 12, "num_predict": 20, "num_ctx": 64})
print(json.dumps({"T": T.tolist(), "gierig": gierig["ids"], "grund": gierig["fertig_grund"], "logits": gierig["logits"].tolist(),
                  "z1": z1["ids"], "z2": z2["ids"], "z3": z3["ids"], "geladen": torch_spaet.geladen()}))
""")
    t = np.asarray(erg["T"], dtype=np.float32)
    kette, letztes = [], 1
    while len(kette) < 12:
        n = int(np.argmax(t[letztes]))
        if n == 7:
            break
        kette.append(n)
        letztes = n
    assert erg["gierig"] == kette
    assert np.array_equal(np.asarray(erg["logits"], dtype=np.float32), t[[1, kette[0]]])
    assert erg["z1"] == erg["z2"]
    for folge in (erg["z1"], erg["z3"]):
        vorher = [1, *folge[:-1]]
        for v, n in zip(vorher, folge, strict=True):
            assert n in set(np.argsort(-t[v])[:3].tolist())
    assert erg["geladen"] is False


def test_laden_rueckfall_eigen_ohne_torch_nennt_grund(tmp_path: Path) -> None:
    erg = _kind(f"""
from uds7modell import lader
from uds7modell.fehler import TorchFehlt
try:
    lader.laden({str(tmp_path)!r}, tempo={{"ggml_ordner": {str(tmp_path / "fehlt")!r}}})
    aus = "geladen"
except TorchFehlt as f:
    aus = str(f)
print(json.dumps({{"aus": aus}}))
""")
    assert "torch fehlt" in erg["aus"] and "Rechenweg eigen" in erg["aus"] and "Ordner von llama.cpp fehlt" in erg["aus"]


def test_naechstes_np_haeufigkeiten_und_seed() -> None:
    z = np.log(np.array([1.0, 2.0, 3.0], dtype=np.float32))
    opt = {"temperature": 1.0, "seed": 3}
    rng = lader.zieher(opt)
    n = np.bincount([lader.naechstes_np(z, opt, rng) for _ in range(30000)], minlength=3) / 30000
    assert np.allclose(n, [1 / 6, 2 / 6, 3 / 6], atol=0.01)
    a = [lader.naechstes_np(z, opt, lader.zieher(opt)) for _ in range(5)]
    r1, r2 = lader.zieher(opt), lader.zieher(opt)
    assert [lader.naechstes_np(z, opt, r1) for _ in range(50)] == [lader.naechstes_np(z, opt, r2) for _ in range(50)]
    assert len(set(a)) == 1                                       # frischer Zieher, gleicher seed: gleiches erstes Token
    gleich = np.array([0.5, 2.0, 2.0, -1.0], dtype=np.float32)
    assert lader.naechstes_np(gleich, {"temperature": 0}, lader.zieher({"seed": 1})) == 1   # erstes Maximum wie torch.argmax
    assert {lader.naechstes_np(gleich, {"temperature": 0.7, "top_k": 1, "seed": s}, lader.zieher({"seed": s})) for s in range(40)} <= {1, 2}
    with pytest.raises(Uds7ModellFehler):
        lader.verteilung_np(z, {"temperature": 0})


@pytest.mark.skipif(not TORCH_DA, reason="Bezug ist die torch-Rechnung von lader.naechstes; torch fehlt")
def test_verteilung_np_gleich_torch() -> None:
    """Verteilung von `verteilung_np` gegen die Schritte von `lader.naechstes` in torch (top_k über topk, Softmax float32, top_p über
    sort/cumsum/scatter): gleicher Träger, Werte innerhalb 1e-6."""
    import torch

    def bezug(logits: np.ndarray, opt: dict) -> np.ndarray:
        z = torch.from_numpy(logits).float() / float(opt["temperature"])
        k = int(opt.get("top_k") or 0)
        if 0 < k < z.numel():
            z = torch.where(z < torch.topk(z, k).values[-1], torch.full_like(z, float("-inf")), z)
        p = torch.softmax(z, -1)
        top_p = float(opt.get("top_p", 1.0) or 1.0)
        if 0 < top_p < 1:
            werte, idx = torch.sort(p, descending=True)
            werte[torch.cumsum(werte, 0) - werte > top_p] = 0
            p = torch.zeros_like(p).scatter_(0, idx, werte)
            p = p / p.sum()
        return p.double().numpy()

    rng = np.random.default_rng(0)
    for _ in range(4):
        logits = (rng.normal(size=500) * 3).astype(np.float32)
        for temp in (0.5, 1.0, 1.7):
            for k in (0, 1, 5, 40):
                for top_p in (1.0, 0.95, 0.5, 0.05):
                    opt = {"temperature": temp, "top_k": k, "top_p": top_p}
                    a, b = lader.verteilung_np(logits, opt), bezug(logits, opt)
                    assert np.array_equal(a > 0, b > 0), opt
                    assert np.allclose(a, b, atol=1e-6, rtol=0), opt


def test_torch_fehlt_ist_modulfehler_und_importfehler() -> None:
    f = TorchFehlt("x")
    assert isinstance(f, Uds7ModellFehler) and isinstance(f, ImportError)


def test_torch_nur_als_zusatz_in_der_pyproject() -> None:
    """Installation ohne torch: torch steht nur im Zusatz `torch`, nicht in den Pflichtabhängigkeiten."""
    import tomllib

    projekt = tomllib.loads((_REFERENZ.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    namen = [a.split(">")[0].split("=")[0].split("<")[0].strip().lower() for a in projekt["dependencies"]]
    assert "torch" not in namen and "numpy" in namen
    assert any(a.startswith("torch") for a in projekt["optional-dependencies"]["torch"])
