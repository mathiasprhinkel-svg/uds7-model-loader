"""Prüftiefe des verteilten Ladewegs (20.12.2026): der Host liest die Chunks eines Mitglieds auf mehreren Fäden und rechnet die SHA-256
des Mitglieds nebenher. Jeder Fall muss als `IntegrityError` ankommen -- Beschädigung (Manifestsumme passt nicht mehr) und ein falsches,
aber gültig neu gesiegeltes Manifest (Chunks vertauscht, weggelassen, doppelt). Den zweiten Fall sieht die Prüfung je Chunk nicht.

Der Host läuft nur mit `UDS7_GGML_HOST` und `UDS7_GGML_LLAMA` (Modell im RAM, keine Karte), je Fall ein Kindprozess. Mit
`UDS7_LADEWEG_KARTE=1` und einer freien Karte zusätzlich der Kartenweg (Ring bis 256 MiB)."""
from __future__ import annotations

import copy
import hashlib
import json
import lzma
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import ablage as A
from uds7modell import konverter, nativ
from uds7modell.fehler import IntegrityError, Uds7ModellFehler

KOPF = struct.Struct("<8sHHIQQQ")   # Magie, Fassung, Schalter, Manifest roh, Lage, gespeichert, Nutzlast; danach SHA-256 (32)
LZMA_SCHALTER = 4
KERN = ("schema", "version", "chunks", "files", "solid_transform", "solid_order", "solid_codec", "file_transforms")
NAME = "token_embd.weight"          # 4 MiB Zufall, roh: 16 Chunks zu 256 KiB
KARTE = os.environ.get("UDS7_LADEWEG_KARTE") == "1" and not os.environ.get("ZENITH_TEST_OHNE_KARTE")


def _bibliothek_da() -> str | None:
    try:
        nativ.bibliothek()
        return None
    except nativ.NativFehler as f:
        return str(f)


GRUND = _bibliothek_da()
pytestmark = [
    pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}"),
    pytest.mark.skipif(not (os.environ.get("UDS7_GGML_HOST") and os.environ.get("UDS7_GGML_LLAMA")),
                       reason="Host uds7_ggml und llama.cpp-Ordner nicht gesetzt (UDS7_GGML_HOST, UDS7_GGML_LLAMA)")]


@pytest.fixture(scope="module")
def modell(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _modell_bauen(tmp_path_factory.mktemp("ladeweg"), 4096)


@pytest.fixture(scope="module")
def modell_gross(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`output.weight` mit 293 MiB: größer als ein Kartenstück (256 MiB), die Summe entsteht über mehrere Stücke."""
    return _modell_bauen(tmp_path_factory.mktemp("gross"), 300_000)


@pytest.fixture(scope="module")
def modell_roh(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`token_embd.weight` mit 16 MiB als EIN roher Chunk, so liegen Expertentensoren großer Modelle."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(konverter, "ROH_QUOTE_AB", 0.0)
        return _modell_bauen(tmp_path_factory.mktemp("roh"), 16384)


def _modell_bauen(basis: Path, v: int) -> Path:
    """Ein rechenbares llama-Modell: 1 Schicht, Breite 256, v Token, alles F32."""
    rng = np.random.default_rng(20)
    b, ff = 256, 1024

    def z(*form: int) -> tuple[np.ndarray, int]:
        return rng.normal(0, 0.02, form).astype(np.float32), 0

    t = {NAME: z(v, b), "output.weight": z(v, b), "output_norm.weight": (np.ones(b, np.float32), 0),
         "blk.0.attn_norm.weight": (np.ones(b, np.float32), 0), "blk.0.ffn_norm.weight": (np.ones(b, np.float32), 0),
         "blk.0.attn_q.weight": z(b, b), "blk.0.attn_k.weight": z(b, b), "blk.0.attn_v.weight": z(b, b), "blk.0.attn_output.weight": z(b, b),
         "blk.0.ffn_gate.weight": z(ff, b), "blk.0.ffn_up.weight": z(ff, b), "blk.0.ffn_down.weight": z(b, ff)}
    zeichen = [chr(0x100 + i) if i < 4096 else f"t{i}" for i in range(v)]   # mit dem Zeilenumbruch-Token (U+010A), das llama.cpp sucht
    meta = {"llama.context_length": 256, "llama.embedding_length": b, "llama.block_count": 1, "llama.feed_forward_length": ff,
            "llama.attention.head_count": 4, "llama.attention.head_count_kv": 4, "llama.attention.layer_norm_rms_epsilon": 1e-5,
            "llama.rope.dimension_count": 64, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "default",
            "tokenizer.ggml.merges": [f"{zeichen[0]} {zeichen[1]}"], "tokenizer.ggml.token_type": [1] * v}
    meta = {k: np.uint32(w) if isinstance(w, int) else w for k, w in meta.items()}   # llama.cpp verlangt u32
    gguf = K.gguf_schreiben(basis / "probe.gguf", t, arch="llama", lizenz="apache-2.0", tokens=zeichen, metadaten=meta)
    ziel = basis / "probe-uds7"
    konverter.konvertieren(gguf, ziel, faeden=1, pruefakte=False)
    return ziel


def _archiv(ordner: Path, name: str = NAME) -> tuple[Path, str]:
    with A.Uds7Modell(ordner) as m:
        e = m.eintrag(name)
        return ordner / e["archiv"], e["mitglied"]


def _manifest(roh: bytes) -> dict[str, Any]:
    _, _, schalter, _, lage, gespeichert, _ = KOPF.unpack(roh[:KOPF.size])
    text = roh[lage:lage + gespeichert]
    return json.loads(lzma.decompress(text) if schalter & LZMA_SCHALTER else text)


def _groesse_nachtragen(pfad: Path) -> None:
    """Archivgröße im Modellverzeichnis nachziehen: sonst lehnt schon die äußere Größenprüfung ab und die innere bliebe ungeprüft."""
    kern = pfad.parent / A.KERN
    with nativ.Archiv(kern) as a:
        teile = {n: bytes(a.lesen(n)) for n in [f["path"] for f in _manifest(kern.read_bytes())["files"]]}
    m = json.loads(teile["modell.json"])
    m["archive"][pfad.name]["bytes"] = pfad.stat().st_size
    teile["modell.json"] = json.dumps(m, ensure_ascii=False).encode("utf-8")
    kern.unlink()
    nativ.packen(teile, kern)


def _umschreiben(pfad: Path, mitglied: str, aendern: Callable[[dict[str, Any], list[int], list[dict[str, Any]]], None], siegeln: bool) -> None:
    """Manifest des Archivs ändern; `siegeln`: Prüfsumme des Manifests neu rechnen (fehlerhafter Schreiber), sonst stehen lassen."""
    roh = pfad.read_bytes()
    magie, fassung, schalter, _, lage, _, nutz = KOPF.unpack(roh[:KOPF.size])
    m = _manifest(roh)
    vorher = copy.deepcopy(m)
    datei = next(f for f in m["files"] if f["path"] == mitglied)
    aendern(datei, datei["chunks"], m["chunks"])
    assert m != vorher or aendern is _nichts
    if siegeln:
        kern = {k: m.get(k) for k in KERN if k in m or k in KERN[:6]}
        m["manifest_sha256"] = hashlib.sha256(json.dumps(kern, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    j = json.dumps(m, sort_keys=True, separators=(",", ":")).encode()
    g = lzma.compress(j, filters=[{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 1 << 20}])
    kopf = KOPF.pack(magie, fassung, (schalter & ~2) | LZMA_SCHALTER, len(j), lage, len(g), nutz)
    pfad.write_bytes(kopf + hashlib.sha256(kopf).digest() + roh[KOPF.size + 32:lage] + g)
    _groesse_nachtragen(pfad)


def _nichts(datei: dict, c: list[int], alle: list[dict]) -> None:
    return None


def _vertauscht(datei: dict, c: list[int], alle: list[dict]) -> None:
    assert alle[c[2]]["raw_size"] == alle[c[3]]["raw_size"]
    c[2], c[3] = c[3], c[2]


def _fehlt(datei: dict, c: list[int], alle: list[dict]) -> None:
    c.pop(2)


def _fehlt_mit_groesse(datei: dict, c: list[int], alle: list[dict]) -> None:
    datei["size"] -= alle[c.pop(2)]["raw_size"]


def _doppelt(datei: dict, c: list[int], alle: list[dict]) -> None:
    c.insert(2, c[2])


def _doppelt_statt_nachbar(datei: dict, c: list[int], alle: list[dict]) -> None:
    c[3] = c[2]


def _gekuerzt(datei: dict, c: list[int], alle: list[dict]) -> None:
    alle[c[-1]]["raw_size"] -= 4
    datei["size"] -= 4


PROG = """import json, sys
from uds7modell import ggml
from uds7modell.fehler import IntegrityError, Uds7ModellFehler
try:
    g = ggml.laden(sys.argv[1], geraet=sys.argv[2], tempo={"ggml_ctx": 64, **json.loads(sys.argv[3])})
except IntegrityError as f:
    print(json.dumps(["IntegrityError", str(f)]))
except Uds7ModellFehler as f:
    print(json.dumps([type(f).__name__, str(f)]))
else:
    try:
        print(json.dumps(["ids", g.erzeugen([5, 6, 7], optionen={"num_ctx": 64, "num_predict": 4, "temperature": 0})["ids"]]))
    finally:
        g.close()
"""


def _laden(ordner: Path, geraet: str, **tempo: Any) -> list[Any]:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    if geraet == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    r = subprocess.run([sys.executable, "-X", "utf8", "-c", PROG, str(ordner), geraet, json.dumps(tempo)], capture_output=True, text=True, encoding="utf-8",
                       timeout=120, check=False, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


GERAETE = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not KARTE, reason="Kartenweg nur mit UDS7_LADEWEG_KARTE=1 und freier Karte"))]


def test_integrityerror_ist_eigene_art() -> None:
    assert issubclass(IntegrityError, Uds7ModellFehler) and IntegrityError is not Uds7ModellFehler


@pytest.mark.parametrize("geraet", GERAETE)
def test_unveraendert_und_neu_gesiegelt_laden_gleich(modell: Path, tmp_path: Path, geraet: str) -> None:
    # Gegenprobe: das Umschreiben selbst macht kein Archiv kaputt, sonst wären die Fälle unten wertlos
    kopie = tmp_path / "gleich"
    shutil.copytree(modell, kopie)
    _umschreiben(*_archiv(kopie), _nichts, True)
    a, b = _laden(modell, geraet), _laden(kopie, geraet)
    assert a[0] == "ids" and a == b


@pytest.mark.parametrize("geraet", GERAETE)
@pytest.mark.parametrize("siegeln", [False, True], ids=["manifestsumme-alt", "neu-gesiegelt"])
@pytest.mark.parametrize("fall", [_vertauscht, _fehlt, _fehlt_mit_groesse, _doppelt, _doppelt_statt_nachbar, _gekuerzt])
def test_falsches_manifest_wird_abgelehnt(modell: Path, tmp_path: Path, fall: Callable, siegeln: bool, geraet: str) -> None:
    kopie = tmp_path / "falsch"
    shutil.copytree(modell, kopie)
    _umschreiben(*_archiv(kopie), fall, siegeln)
    art, text = _laden(kopie, geraet)
    assert art == "IntegrityError", (art, text)
    if siegeln and fall in (_vertauscht, _doppelt_statt_nachbar):   # gleiche Längen: nur die Summe des Mitglieds sieht es
        assert "beschädigt" in text and Path(_archiv(kopie)[0]).name in text


@pytest.mark.parametrize("geraet", GERAETE)
@pytest.mark.parametrize("wo", ["nutzdaten", "manifest", "dateiende"])
def test_beschaedigte_datei_wird_abgelehnt(modell: Path, tmp_path: Path, wo: str, geraet: str) -> None:
    kopie = tmp_path / "kaputt"
    shutil.copytree(modell, kopie)
    pfad, _ = _archiv(kopie)
    roh = bytearray(pfad.read_bytes())
    lage = KOPF.unpack(roh[:KOPF.size])[4]
    if wo == "dateiende":
        roh = roh[:-9]
    else:
        roh[lage // 2 if wo == "nutzdaten" else (lage + len(roh)) // 2] ^= 1
    pfad.write_bytes(bytes(roh))
    art, text = _laden(kopie, geraet)
    assert art == "IntegrityError", (art, text)


def test_fehlendes_archiv_ist_kein_integritaetsfehler(modell: Path, tmp_path: Path) -> None:
    kopie = tmp_path / "fehlt"
    shutil.copytree(modell, kopie)
    _archiv(kopie)[0].unlink()
    assert _laden(kopie, "cpu")[0] == "Uds7ModellFehler"


@pytest.mark.skipif(not KARTE, reason="Kartenweg nur mit UDS7_LADEWEG_KARTE=1 und freier Karte")
def test_tensor_ueber_ein_kartenstueck(modell_gross: Path, tmp_path: Path) -> None:
    pfad, mitglied = _archiv(modell_gross, "output.weight")
    with nativ.Archiv(pfad) as a:
        assert a.groesse(mitglied) > 256 << 20
    heil = _laden(modell_gross, "cuda:0")
    assert heil[0] == "ids" and heil == _laden(modell_gross, "cpu")
    for nr, fall in enumerate((_vertauscht, _doppelt_statt_nachbar, _fehlt_mit_groesse)):
        kopie = tmp_path / str(nr)
        shutil.copytree(modell_gross, kopie)
        _umschreiben(kopie / pfad.name, mitglied, fall, True)
        art, text = _laden(kopie, "cuda:0")
        assert art == "IntegrityError", (fall.__name__, art, text)
        shutil.rmtree(kopie)


def test_roher_einzelchunk_bleibt_voll_geprueft(modell_roh: Path, tmp_path: Path) -> None:
    pfad, mitglied = _archiv(modell_roh)
    with nativ.Archiv(pfad) as a:
        assert a.chunks(mitglied) == 1 and a.arten(mitglied) == ["roh"] and a.groesse(mitglied) == 16 << 20
    heil = _laden(modell_roh, "cpu", ggml_abbild=False)          # ohne Datei-Abbild: der Host kopiert
    assert heil[0] == "ids" and heil == _laden(modell_roh, "cpu", ggml_abbild=True)
    # die Meldung kommt beim verteilten Kopieren vom Prüfer; eine ältere Bibliothek liest das Mitglied wie bisher am Stück
    neu = hasattr(nativ.bibliothek(), "udisco_uds7_chunks_roh_bereich")
    meldung = "SHA-256 des Mitglieds" if neu else "beschädigt"
    for nr, stelle in enumerate((100, 8 << 20, (16 << 20) + 60)):   # Anfang, Mitte, letztes Stück
        kopie = tmp_path / str(nr)
        shutil.copytree(modell_roh, kopie)
        with (kopie / pfad.name).open("r+b") as f:
            f.seek(stelle)
            b = f.read(1)
            f.seek(stelle)
            f.write(bytes([b[0] ^ 1]))
        art, text = _laden(kopie, "cpu", ggml_abbild=False)
        assert art == "IntegrityError" and meldung in text, (stelle, art, text)


def test_roher_einzelchunk_falsche_summen(modell_roh: Path, tmp_path: Path) -> None:
    def falsch(nur_datei: bool) -> Callable:
        def aendern(datei: dict, c: list[int], alle: list[dict]) -> None:
            datei["sha256"] = "0" * 64
            if not nur_datei:
                alle[c[0]]["sha256"] = "0" * 64
        return aendern

    for nur_datei in (True, False):
        kopie = tmp_path / str(nur_datei)
        shutil.copytree(modell_roh, kopie)
        _umschreiben(*_archiv(kopie), falsch(nur_datei), True)
        art, text = _laden(kopie, "cpu", ggml_abbild=False)
        assert art == "IntegrityError", (nur_datei, art, text)
