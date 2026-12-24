"""Messweg der Medienmodelle für 0.3.1: Whisper über
`u7g_whisper_laden_geraet` (Medienfassung 3) und `medien_tempo` (Eingabe als .npz, ein Weg je Prozess, Vergleich, Wache). Ohne Karte:
die Kartenwege prüfen nur die Ablehnung (keine Karte sichtbar), gemessen wird auf der CPU an kleinen Modellen."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_uds7modell_medien_ggml import _whisper_quelle
from test_uds7modell_medien_graphen import _uds7, mit_bibliothek
from uds7modell import konverter, medien_ggml, medien_tempo
from uds7modell.fehler import BauartFehler, Uds7ModellFehler

HOST_DA = bool(os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA"))
mit_host = pytest.mark.skipif(not HOST_DA, reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")
UMGEBUNG = {"CUDA_VISIBLE_DEVICES": "-1", "UDS7_GGML_PROTOKOLL": "0"}


def _cli(*args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-X", "utf8", "-m", "uds7modell", "--json", *args], capture_output=True, text=True,
                          encoding="utf-8", timeout=timeout, check=False,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), **UMGEBUNG})


def test_whisper_karte_braucht_medienfassung_3() -> None:
    class Alt:
        def u7g_medien_fassung(self) -> int:
            return 2

    class Neu(Alt):
        def u7g_medien_fassung(self) -> int:
            return 3

        def u7g_whisper_laden_geraet(self) -> int:
            return 0

    with pytest.raises(Uds7ModellFehler, match="erst ab Medienfassung 3"):
        medien_ggml.karte_pruefen(Alt(), 0)
    medien_ggml.karte_pruefen(Alt(), -1)           # CPU geht auch mit älterem Host
    medien_ggml.karte_pruefen(Neu(), 0)


def test_messen_lehnt_unbekannten_weg_ab(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="weg"):
        medien_tempo.messen(tmp_path, tmp_path / "x.npz", tmp_path / "b.json", weg="onnx")


def test_tf32_nur_fuer_torch_auf_der_karte(tmp_path: Path) -> None:
    for weg, geraet in (("ggml", 0), ("torch", -1)):
        with pytest.raises(ValueError, match="tf32"):
            medien_tempo.messen(tmp_path, tmp_path / "x.npz", tmp_path / "b.json", weg=weg, geraet=geraet, tf32=True)


def test_vergleich_tf32_klasse_zaehlt_nicht_zum_urteil(tmp_path: Path) -> None:
    """Die Vergleichsklasse torch mit TF32 steht mit Abstand und Urteil INFO im Vergleich; sie macht das Urteil weder PASS noch FAIL."""
    ref = np.linspace(-1.0, 1.0, 64, dtype=np.float32)

    def beleg(name: str, y: np.ndarray, **mehr: object) -> Path:
        npz = tmp_path / f"{name}.npz"
        with open(npz, "wb") as f:
            np.savez(f, y=y)
        b = {"familie": "vae_kl", "eingabe_sha256": "e", "ausgabe": str(npz), "weg": "torch", "geraet": 0, "median_s": 1.0, **mehr}
        (tmp_path / f"{name}.json").write_text(json.dumps(b), encoding="utf-8")
        return tmp_path / f"{name}.json"

    bezug = beleg("bezug", ref)
    tf32 = beleg("tf32", ref + np.float32(1e-2), tf32=True)
    gleich = beleg("gleich", ref.copy(), weg="ggml", gewichte="f32")
    erg = medien_tempo.vergleichen(bezug, [tf32, gleich])
    assert [p["urteil"] for p in erg["proben"]] == ["INFO", "PASS"]
    assert erg["proben"][0]["abstand"]["y"]["rel"] > 1e-3
    assert erg["urteil"] == "PASS"
    falsch = beleg("falsch", ref + np.float32(1e-2), weg="ggml", gewichte="f32")
    assert medien_tempo.vergleichen(bezug, [tf32, falsch])["urteil"] == "FAIL"


def test_karten_regel_gegen_torch_tf32(tmp_path: Path) -> None:
    """Karten-Regel: Bezug torch mit TF32, rel <= 5e-3 PASS, darüber FAIL; gestörter Graph muss darüber liegen; Bezug ohne TF32 wird
    abgelehnt. Whisper: es zählen die Logits (der Kodierer nicht), argmax je Stelle muss gleich sein."""
    ref = np.linspace(-1.0, 1.0, 64, dtype=np.float32)

    def beleg(name: str, fam: str = "vae_kl", **aus: np.ndarray) -> Path:
        npz = tmp_path / f"{name}.npz"
        with open(npz, "wb") as f:
            np.savez(f, **aus)
        b = {"familie": fam, "eingabe_sha256": "e", "ausgabe": str(npz), "weg": "ggml", "geraet": 0, "gewichte": "f32"}
        b.update({"tf32": True, "weg": "torch"} if name.startswith("bezug") else {})
        b.update({"stoerung": True} if name.startswith("stoer") else {})
        (tmp_path / f"{name}.json").write_text(json.dumps(b), encoding="utf-8")
        return tmp_path / f"{name}.json"

    assert medien_tempo.KARTEN_TOLERANZ == 5e-3
    bezug = beleg("bezug", y=ref)
    nah, fern = beleg("nah", y=ref + np.float32(4e-3)), beleg("fern", y=ref + np.float32(6e-3))
    stoer_nah, stoer_fern = beleg("stoer_nah", y=ref + np.float32(4e-3)), beleg("stoer_fern", y=ref + np.float32(0.2))
    erg = medien_tempo.vergleichen(bezug, [nah, fern, stoer_nah, stoer_fern], karten_regel=True)
    assert erg["regel"] == "karte"
    assert [p["urteil"] for p in erg["proben"]] == ["PASS", "FAIL", "FAIL", "PASS"]
    assert all(p["toleranz_rel"] == 5e-3 for p in erg["proben"])
    assert medien_tempo.vergleichen(bezug, [nah])["urteil"] == "FAIL"       # ohne Karten-Regel gilt 1e-4
    ohne_tf32 = beleg("ohne", y=ref)
    with pytest.raises(BauartFehler, match="TF32"):
        medien_tempo.vergleichen(ohne_tf32, [nah], karten_regel=True)

    lg = np.array([[0.0, 1.0, 0.999], [2.0, 0.0, 1.0]], dtype=np.float32)
    kod = np.ones((4, 8), dtype=np.float32)
    wb = beleg("bezug_w", "whisper", kodiert=kod, logits_fest=lg)
    kod_weit = beleg("w_kod", "whisper", kodiert=kod * np.float32(1.5), logits_fest=lg + np.float32(1e-3))
    argmax_anders = beleg("w_arg", "whisper", kodiert=kod, logits_fest=np.array([[0.0, 0.999, 1.0], [2.0, 0.0, 1.0]], dtype=np.float32))   # rel 5e-4, argmax anders
    erg = medien_tempo.vergleichen(wb, [kod_weit, argmax_anders], karten_regel=True)
    assert [p["urteil"] for p in erg["proben"]] == ["PASS", "FAIL"]
    assert erg["proben"][0]["abstand"]["kodiert"]["rel"] > 5e-3 and erg["proben"][1]["argmax_gleich"] == [False, True]


_KIND_WHISPER = r"""
import json, sys
import numpy as np
from uds7modell import medien_ggml
from uds7modell.fehler import Uds7ModellFehler
ordner = sys.argv[1]
d = np.load(sys.argv[2])
erg = {}
lib = medien_ggml._host_binden(medien_ggml.ggml.host())
erg['medienfassung'] = int(lib.u7g_medien_fassung())
aus = {}
for weg in ('alt', 'neu'):
    if weg == 'alt':
        with medien_ggml.WhisperGgml(ordner, gewichte='f32', faeden=2) as w:
            aus[weg] = (w.kodieren(d['mel']), w.logits(d['ids'].tolist()))
            erg['zahlen_alt'] = w.zahlen()
    else:
        with medien_ggml.WhisperGgml(ordner, gewichte='f32', faeden=2, geraet=-1) as w:
            aus[weg] = (w.kodieren(d['mel']), w.logits(d['ids'].tolist()))
erg['alt_gleich_neu'] = all(np.array_equal(a, b) for a, b in zip(aus['alt'], aus['neu']))
try:
    medien_ggml.WhisperGgml(ordner, gewichte='f32', faeden=2, geraet=0)
    erg['karte'] = None
except Uds7ModellFehler as e:
    erg['karte'] = str(e)
print(json.dumps(erg))
"""


@mit_bibliothek
@mit_host
def test_whisper_laden_geraet_cpu_gleich_und_karte_fehlt(tmp_path: Path) -> None:
    """`u7g_whisper_laden_geraet(-1)` rechnet bitgleich zum bisherigen `u7g_whisper_laden`; die Zahlen nennen Gerät und Rechenpuffer;
    ohne sichtbare Karte meldet `geraet=0` den Grund mit Namen statt abzubrechen."""
    quelle = _whisper_quelle(tmp_path / "quelle")
    ordner = tmp_path / "uds7"
    assert konverter.konvertieren(quelle, ordner, lizenz="probe", faeden=2)["urteil"] == "PASS"
    rng = np.random.default_rng(3)
    np.savez(tmp_path / "ein.npz", mel=rng.standard_normal((16, 100)).astype(np.float32), ids=np.asarray([96, 4, 17], dtype=np.int32))
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", _KIND_WHISPER, str(ordner), str(tmp_path / "ein.npz")], capture_output=True,
                       text=True, encoding="utf-8", timeout=600, check=False,
                       env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), **UMGEBUNG})
    assert r.returncode == 0, r.stderr[-3000:]
    erg = json.loads(r.stdout.strip().splitlines()[-1])
    assert erg["medienfassung"] >= 3
    assert erg["alt_gleich_neu"] is True
    assert erg["zahlen_alt"]["geraet"] == -1 and erg["zahlen_alt"]["rechenpuffer_bytes"] > 0
    assert erg["karte"] and "Karte 0 nicht gefunden" in erg["karte"], erg["karte"]


@mit_bibliothek
@mit_host
@pytest.mark.parametrize("familie", ["vae_kl", "whisper"])
def test_medien_tempo_cpu_vergleich_und_negativfaelle(tmp_path: Path, familie: str) -> None:
    """Ganzer Messweg über die CLI auf der CPU: Eingabe, ggml und torch je in einem eigenen Prozess, Vergleich PASS mit Tempofaktor;
    gestörter Graph (vae_kl) wird erkannt; fremde Eingabe wird abgelehnt; die Zeitgrenze bricht mit Exitcode 3 und Beleg ab."""
    if familie == "whisper":
        ordner = tmp_path / "uds7"
        assert konverter.konvertieren(_whisper_quelle(tmp_path / "quelle"), ordner, lizenz="probe", faeden=2)["urteil"] == "PASS"
        groesse = ["--groesse", "3"]
    else:
        ordner = _uds7(tmp_path, familie)
        groesse = ["--groesse", "4"]
    ein = tmp_path / "ein.npz"
    r = _cli("medien-eingabe", str(ordner), str(ein), *groesse)
    if familie == "whisper":
        # das kleine Probemodell hat keine preprocessor_config.json: Merkmale lassen sich nicht bilden (Grund mit Namen)
        assert r.returncode != 0 and "preprocessor_config" in (r.stdout + r.stderr), (r.stdout[-1500:], r.stderr[-1500:])
        rng = np.random.default_rng(7)
        np.savez(ein, mel=rng.standard_normal((16, 100)).astype(np.float32), ids=np.asarray([96, 4, 17], dtype=np.int32))
    else:
        assert r.returncode == 0, r.stderr[-2000:]
        assert json.loads(r.stdout)["formen"]["x"][-1] == 4
    belege = {}
    for name, extra in (("torch", ["--weg", "torch"]), ("ggml", ["--weg", "ggml"]), ("ggml16", ["--weg", "ggml", "--gewichte", "f16"])):
        ziel = tmp_path / f"{name}.json"
        r = _cli("medien-tempo", str(ordner), str(ein), str(ziel), *extra, "--wiederholungen", "2", "--faeden", "2")
        assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-3000:])
        b = json.loads(ziel.read_text(encoding="utf-8"))
        assert b["urteil"] == "GEMESSEN" and len(b["laeufe_s"]) == 2 and b["median_s"] > 0 and Path(b["ausgabe"]).is_file()
        assert b["vram"]["art"] == "keine Karte" and (b["ram_spitze_mib"] or 0) > 0
        belege[name] = ziel
    proben = [belege["ggml"], belege["ggml16"]]
    if familie == "vae_kl":
        ziel = tmp_path / "stoerung.json"
        r = _cli("medien-tempo", str(ordner), str(ein), str(ziel), "--weg", "ggml", "--stoerung", "--wiederholungen", "1", "--faeden", "2")
        assert r.returncode == 0, r.stderr[-3000:]
        proben.append(ziel)
    r = _cli("medien-tempo-vergleich", str(belege["torch"]), *map(str, proben))
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-2000:])
    v = json.loads(r.stdout)
    assert v["urteil"] == "PASS" and all(p["tempo_faktor"] > 0 for p in v["proben"])
    if familie == "vae_kl":
        st = v["proben"][-1]
        assert st["stoerung"] and st["urteil"] == "PASS" and st["abstand"]["y"]["rel"] > st["toleranz_rel"]
    else:
        assert all(all(p["argmax_gleich"]) for p in v["proben"])
    # fremde Eingabe: Vergleich lehnt ab
    fremd = tmp_path / "fremd.json"
    b = json.loads(belege["ggml"].read_text(encoding="utf-8"))
    b["eingabe_sha256"] = "0" * 64
    fremd.write_text(json.dumps(b), encoding="utf-8")
    with pytest.raises(BauartFehler, match="andere Eingabe"):
        medien_tempo.vergleichen(belege["torch"], [fremd])
    # Zeitgrenze: Abbruch mit Exitcode 3, Beleg mit Grund
    ziel = tmp_path / "abbruch.json"
    r = _cli("medien-tempo", str(ordner), str(ein), str(ziel), "--weg", "torch", "--zeitgrenze-s", "0.01", "--faeden", "2")
    assert r.returncode == 3, (r.returncode, r.stderr[-2000:])
    b = json.loads(ziel.read_text(encoding="utf-8"))
    assert b["urteil"] == "ABBRUCH" and "Zeitgrenze" in b["grund"]


def _nvml_da() -> bool:
    try:
        import pynvml
    except ImportError:
        return False
    try:
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetCount() > 0
    except pynvml.NVMLError:                # kein Treiber, keine Karte
        return False


@mit_bibliothek
@pytest.mark.skipif(not _nvml_da(), reason="NVML ohne Karte (nur Lesen der Belegung wird geprüft)")
def test_reihe_endet_wenn_karte_nicht_frei(tmp_path: Path) -> None:
    """Die Reihe verlangt vor jedem Prozess den freien Speicher der Grenze; ist er nicht da (hier eine unerfüllbare Grenze), endet der
    erste Prozess mit Exitcode 4 vor jedem Laden, die Reihe hält an (keine weiteren Läufe) und meldet ABBRUCH, die CLI Exitcode 4.
    Es entsteht kein CUDA-Kontext (nur NVML liest die Belegung)."""
    ordner = _uds7(tmp_path, "vae_kl")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([{"name": "a", "ordner": str(ordner), "groesse": 4}, {"name": "b", "ordner": str(ordner), "groesse": 4}]),
                    encoding="utf-8")
    r = _cli("medien-tempo-reihe", str(plan), str(tmp_path / "ziel"), "--karte", "0", "--vram-grenze-mib", "1e9", "--wiederholungen", "1")
    assert r.returncode == 4, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    erg = json.loads((tmp_path / "ziel" / "reihe.json").read_text(encoding="utf-8"))
    assert erg["urteil"] == "ABBRUCH" and erg["abgebrochen"] and [e["name"] for e in erg["eintraege"]] == ["a"]
    assert list(erg["eintraege"][0]["laeufe"]) == ["torch-karte"] and erg["eintraege"][0]["laeufe"]["torch-karte"]["rc"] == 4
    b = json.loads((tmp_path / "ziel" / "a-torch-karte.json").read_text(encoding="utf-8"))
    assert b["urteil"] == "ABBRUCH" and "frei" in b["grund"] and b["karte_vorher"]["karte"] == 0


def test_karten_regel_ergaenzung_bezug_ungenauer(tmp_path: Path) -> None:
    """Ergänzung: FAIL gegen torch mit TF32 wird PASS ('Bezug ungenauer als ggml'), wenn ggml gegen torch float32 höchstens so weit
    abweicht wie torch mit TF32 und höchstens 5e-3; sonst bleibt FAIL. Der gestörte Graph wird nie hochgestuft. Auch über
    medien-tempo-bewerten aus einer fertigen Reihe."""
    ref = np.linspace(-1.0, 1.0, 64, dtype=np.float32)
    welle = np.where(np.arange(64) % 2 == 0, 1.0, -1.0).astype(np.float32)

    def beleg(name: str, y: np.ndarray, **mehr: object) -> Path:
        npz = tmp_path / f"{name}.npz"
        with open(npz, "wb") as f:
            np.savez(f, y=y)
        b = {"familie": "clip_vision", "eingabe_sha256": "e", "ausgabe": str(npz), "weg": "ggml", "geraet": 0, "gewichte": "f32", **mehr}
        (tmp_path / f"{name}.json").write_text(json.dumps(b), encoding="utf-8")
        return tmp_path / f"{name}.json"

    f32 = beleg("float32", ref, weg="torch")
    tf32 = beleg("tf32", ref + np.float32(4e-3) * welle, weg="torch", tf32=True)        # Bezug 4e-3 neben float32
    nah = beleg("nah", ref - np.float32(3e-3) * welle)        # 7e-3 gegen TF32 (FAIL), 3e-3 gegen float32 (<= 4e-3): PASS
    weit = beleg("weit", ref - np.float32(4.5e-3) * welle)    # 8,5e-3 gegen TF32, 4,5e-3 gegen float32 (> 4e-3): FAIL
    stoer = beleg("stoer", ref - np.float32(3e-3) * welle, stoerung=True)

    def bewerten(proben: list[Path]) -> dict:
        v32 = medien_tempo.vergleichen(f32, [*proben, tf32])
        return medien_tempo.karten_regel_ergaenzen(medien_tempo.vergleichen(tf32, proben, karten_regel=True), v32)

    v = bewerten([nah])
    assert v["urteil"] == "PASS" and v["proben"][0]["grund"] == medien_tempo.BEZUG_UNGENAUER
    assert v["proben"][0]["ergaenzung"]["rel_float32"] <= v["proben"][0]["ergaenzung"]["rel_tf32_gegen_float32"]
    v = bewerten([nah, weit])
    assert [p["urteil"] for p in v["proben"]] == ["PASS", "FAIL"] and v["urteil"] == "FAIL" and "grund" not in v["proben"][1]
    assert bewerten([stoer])["proben"][0]["urteil"] == "PASS"     # gestört: liegt außerhalb, bleibt PASS ohne Hochstufung
    assert "grund" not in bewerten([stoer])["proben"][0]
    # Bezug weiter als die Grenze: auch wenn ggml näher an float32 liegt, höchstens 5e-3
    tf32_weit = beleg("tf32w", ref + np.float32(8e-3) * welle, weg="torch", tf32=True)
    sehr = beleg("sehr", ref - np.float32(6e-3) * welle)
    v = medien_tempo.karten_regel_ergaenzen(medien_tempo.vergleichen(tf32_weit, [sehr], karten_regel=True),
                                            medien_tempo.vergleichen(f32, [sehr, tf32_weit]))
    assert v["urteil"] == "FAIL" and v["proben"][0]["ergaenzung"]["rel_float32"] > 5e-3
    assert medien_tempo.karten_regel_ergaenzen(medien_tempo.vergleichen(tf32, [weit], karten_regel=True), None)["urteil"] == "FAIL"

    # fertige Reihe neu bewerten (CLI)
    laeufe = {"torch-karte": f32, "torch-tf32-karte": tf32, "ggml-f32-karte": nah}
    reihe = {"eintraege": [{"name": "e", "laeufe": {n: {"rc": 0, "beleg": str(b)} for n, b in laeufe.items()}}], "abgebrochen": False}
    (tmp_path / "reihe.json").write_text(json.dumps(reihe), encoding="utf-8")
    r = _cli("medien-tempo-bewerten", str(tmp_path / "reihe.json"))
    assert r.returncode == 0, r.stderr[-2000:]
    neu = json.loads((tmp_path / "reihe-bewertet.json").read_text(encoding="utf-8"))
    assert neu["urteil"] == "PASS" and neu["eintraege"][0]["vergleich_karte"]["proben"][0]["grund"] == medien_tempo.BEZUG_UNGENAUER
