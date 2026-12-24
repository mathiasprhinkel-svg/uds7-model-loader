"""Holen wie Ollama (`uds7modell.ollama_holen`) gegen eine nachgestellte Registry (lokaler HTTP-Server mit kleinen Blobs, kein echter
Download): Namen wie Ollama, Freigabe je Modell, Manifestprüfung, SHA-256 je Blob, keine halben Dateien nach Abbruch, leeres Ziel,
Platzprüfung, danach Konvertieren nach UDS7 und Ablage."""
from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import uds7modell_klein as K
from uds7modell import cli, nativ
from uds7modell import ollama_holen as O
from uds7modell.fehler import Uds7ModellFehler

try:
    nativ.bibliothek()
    GRUND = None
except nativ.NativFehler as f:
    GRUND = str(f)
mit_bibliothek = pytest.mark.skipif(GRUND is not None, reason=f"native UDiSCo-Bibliothek fehlt: {GRUND}")

D, N, F, V = 32, 2, 48, 50
G = "qwen3vl."
VIEL = 10**15


def frei_viel(_: Path) -> int:
    return VIEL


def _gguf(tmp_path: Path) -> bytes:
    """Kleines dichtes qwen3vl-Sprachmodell (konvertierbar), wie in test_uds7modell_qwen3vl."""
    rng = np.random.default_rng(0)
    f32 = lambda *f: (rng.standard_normal(f).astype(np.float32), 0)
    t = {"token_embd.weight": f32(V, D), "output_norm.weight": f32(D), "output.weight": f32(V, D)}
    for s in range(N):
        b = f"blk.{s}."
        t.update({b + "attn_norm.weight": f32(D), b + "attn_q.weight": f32(D, D), b + "attn_k.weight": f32(16, D),
                  b + "attn_v.weight": f32(16, D), b + "attn_output.weight": f32(D, D), b + "attn_q_norm.weight": f32(8),
                  b + "attn_k_norm.weight": f32(8), b + "ffn_norm.weight": f32(D), b + "ffn_gate.weight": f32(F, D),
                  b + "ffn_up.weight": f32(F, D), b + "ffn_down.weight": f32(D, F)})
    md = {G + "block_count": N, G + "embedding_length": D, G + "feed_forward_length": F, G + "attention.head_count": 4,
          G + "attention.head_count_kv": 2, G + "attention.key_length": 8, G + "rope.dimension_sections": [6, 5, 5]}
    return K.gguf_schreiben(tmp_path / "m.gguf", t, arch="qwen3vl", lizenz="apache-2.0", metadaten=md).read_bytes()


def _schicht(art: str, daten: bytes) -> dict[str, Any]:
    return {"mediaType": art, "digest": "sha256:" + hashlib.sha256(daten).hexdigest(), "size": len(daten)}


class Registry:
    """Nachgestellte Registry: Pfad -> (Status, Körper, Kopf); zeichnet jede Anfrage auf."""

    def __init__(self) -> None:
        self.wege: dict[str, tuple[int, bytes, dict[str, str]]] = {}
        self.anfragen: list[tuple[str, dict[str, str]]] = []
        reg = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                reg.anfragen.append((self.path, dict(self.headers)))
                status, koerper, kopf = reg.wege.get(self.path, (404, b"{}", {}))
                self.send_response(status)
                for k, v in kopf.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(koerper)))
                self.end_headers()
                self.wfile.write(koerper)

            def log_message(self, *a: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.host = f"127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def modell(self, name: str, schichten: list[tuple[str, bytes]], *, manifest: dict | None = None,
               falsch: dict[str, bytes] | None = None) -> dict[str, Any]:
        ns, _, rest = name.partition("/")
        modell, _, tag = rest.partition(":")
        config = json.dumps({"model_format": "gguf"}).encode()
        mf = manifest or {"schemaVersion": 2, "mediaType": O.MANIFEST, "config": _schicht("application/vnd.docker.container.image.v1+json", config),
                          "layers": [_schicht(a, d) for a, d in schichten]}
        for a, d in [*schichten, ("", config)]:
            dg = "sha256:" + hashlib.sha256(d).hexdigest()
            self.wege[f"/v2/{ns}/{modell}/blobs/{dg}"] = (200, (falsch or {}).get(a, d), {})
        self.wege[f"/v2/{ns}/{modell}/manifests/{tag}"] = (200, json.dumps(mf).encode(), {"Content-Type": O.MANIFEST})
        return mf

    def name(self, kurz: str) -> str:
        return f"http://{self.host}/{kurz}"

    def voll(self, kurz: str) -> str:
        return f"{self.host}/{kurz}"


@pytest.fixture
def reg() -> Any:
    r = Registry()
    yield r
    r.server.shutdown()


def _holen(reg: Registry, kurz: str, ziel: Path, **k: Any) -> dict[str, Any]:
    args = {"freigabe": reg.voll(kurz), "unsicher": True, "untergrenze": 0, "d_freigegeben": True, "frei": frei_viel, **k}
    return O.holen(reg.name(kurz), ziel, **args)


def _leer(ziel: Path) -> bool:
    return not ziel.exists() or not any(ziel.rglob("*"))


@pytest.mark.parametrize("text, soll", [
    ("qwen3", "registry.ollama.ai/library/qwen3:latest"),
    ("qwen3-vl:8b", "registry.ollama.ai/library/qwen3-vl:8b"),
    ("thinkingmachines/inkling-2-mini:q4", "registry.ollama.ai/thinkingmachines/inkling-2-mini:q4"),
    ("127.0.0.1:8080/ns/m_1:t.2", "127.0.0.1:8080/ns/m_1:t.2"),
    ("http://localhost:9/ns/m:t", "localhost:9/ns/m:t"),
])
def test_name_wie_ollama(text: str, soll: str) -> None:
    assert O.voller_name(O.name_zerlegen(text)) == soll


@pytest.mark.parametrize("text", ["", "-x", "ns.x/m", "a/b/c/d", "m:", "ftp://h/n/m", "m:ta/g", "m:" + "t" * 81])
def test_name_ungueltig(text: str) -> None:
    with pytest.raises(Uds7ModellFehler):
        O.name_zerlegen(text)


def test_ohne_freigabe_kein_netz(reg: Registry, tmp_path: Path) -> None:
    reg.modell("ns/m:t", [(O.MODELL, b"GGUF")])
    for freigabe in (None, "", reg.voll("ns/m:anders"), "ns/m:t"):
        with pytest.raises(Uds7ModellFehler, match="keine Freigabe"):
            _holen(reg, "ns/m:t", tmp_path / "roh", freigabe=freigabe)
    with pytest.raises(Uds7ModellFehler, match="nur mit unsicher"):
        _holen(reg, "ns/m:t", tmp_path / "roh", unsicher=False)
    assert reg.anfragen == [] and _leer(tmp_path / "roh")


def test_holen_prueft_jeden_blob(reg: Registry, tmp_path: Path) -> None:
    modell, lizenz, params = _gguf(tmp_path), b"Apache License 2.0 (Probe)", b'{"temperature": 0.6}'
    mf = reg.modell("ns/m:t", [(O.MODELL, modell), (O.ART + "license", lizenz), (O.ART + "params", params)])
    ziel = tmp_path / "roh"
    h = _holen(reg, "ns/m:t", ziel)
    assert reg.anfragen[0][0] == "/v2/ns/m/manifests/t"
    assert O.MANIFEST in reg.anfragen[0][1]["Accept"] and O.MANIFEST_LISTE in reg.anfragen[0][1]["Accept"]
    assert sorted(p for p, _ in reg.anfragen[1:]) == sorted(f"/v2/ns/m/blobs/{s['digest']}" for s in [*mf["layers"], mf["config"]])
    assert Path(h["modell"]).read_bytes() == modell and Path(h["modell"]).name == "sha256-" + hashlib.sha256(modell).hexdigest()
    assert json.loads((ziel / "manifest").read_bytes()) == mf and h["manifest_sha256"] == hashlib.sha256((ziel / "manifest").read_bytes()).hexdigest()
    assert len(h["blobs"]) == 4 and not list(ziel.rglob("*.teil")) and h["name"] == reg.voll("ns/m:t")
    for b in h["blobs"]:
        assert "sha256:" + hashlib.sha256(Path(b["datei"]).read_bytes()).hexdigest() == b["digest"]


@pytest.mark.parametrize("falsch, muster", [
    (b"GGUX", "SHA-256"),
    (b"GGU", "Bytes, angegeben"),
    (b"GGUF+zuviel", "mehr als die angegebenen"),
])
def test_falscher_blob_hinterlaesst_nichts(reg: Registry, tmp_path: Path, falsch: bytes, muster: str) -> None:
    reg.modell("ns/m:t", [(O.ART + "license", b"L"), (O.MODELL, b"GGUF")], falsch={O.MODELL: falsch})
    with pytest.raises(Uds7ModellFehler, match=muster):
        _holen(reg, "ns/m:t", tmp_path / "roh")
    assert not (tmp_path / "roh").exists()
    vorhanden = tmp_path / "eigen"
    vorhanden.mkdir()
    with pytest.raises(Uds7ModellFehler, match=muster):
        _holen(reg, "ns/m:t", vorhanden)
    assert vorhanden.is_dir() and not any(vorhanden.iterdir())


@pytest.mark.parametrize("manifest, muster", [
    ({"schemaVersion": 2, "mediaType": O.MANIFEST_LISTE, "manifests": [{}]}, "Manifestliste"),
    ({"schemaVersion": 1, "mediaType": O.MANIFEST, "config": {}, "layers": []}, "schemaVersion"),
    ({"schemaVersion": 2, "mediaType": O.MANIFEST, "config": _schicht("c", b"c"), "layers": [_schicht(O.TENSOR, b"x"), _schicht(O.MODELL, b"m")]},
     "Tensorschichten"),
    ({"schemaVersion": 2, "mediaType": O.MANIFEST, "config": _schicht("c", b"c"), "layers": [_schicht(O.ART + "x", b"x"), _schicht(O.MODELL, b"m")]},
     "unbekannte Schichtart"),
    ({"schemaVersion": 2, "mediaType": O.MANIFEST, "config": _schicht("c", b"c"), "layers": [_schicht(O.MODELL, b"m"), _schicht(O.MODELL, b"n")]},
     "2 Modellschichten"),
    ({"schemaVersion": 2, "mediaType": O.MANIFEST, "config": _schicht("c", b"c"), "layers": [{"mediaType": O.MODELL, "digest": "sha256:ab", "size": 1}]},
     "Digest"),
    ({"schemaVersion": 2, "mediaType": O.MANIFEST, "config": _schicht("c", b"c"), "layers": [{**_schicht(O.MODELL, b"m"), "size": -1}]},
     "Größe"),
])
def test_manifest_abgelehnt(reg: Registry, tmp_path: Path, manifest: dict, muster: str) -> None:
    reg.modell("ns/m:t", [(O.MODELL, b"m")], manifest=manifest)
    with pytest.raises(Uds7ModellFehler, match=muster):
        _holen(reg, "ns/m:t", tmp_path / "roh")
    assert not (tmp_path / "roh").exists() and len(reg.anfragen) == 1


def test_ziel_nicht_leer_und_http_fehler(reg: Registry, tmp_path: Path) -> None:
    reg.modell("ns/m:t", [(O.MODELL, b"GGUF")])
    (tmp_path / "roh").mkdir()
    (tmp_path / "roh" / "alt").write_bytes(b"alt")
    with pytest.raises(Uds7ModellFehler, match="nicht leer"):
        _holen(reg, "ns/m:t", tmp_path / "roh")
    assert (tmp_path / "roh" / "alt").read_bytes() == b"alt" and reg.anfragen == []
    reg.wege["/v2/ns/m/manifests/t"] = (401, b"{}", {"WWW-Authenticate": "Bearer"})
    with pytest.raises(Uds7ModellFehler, match="HTTP 401.*www-authenticate"):
        _holen(reg, "ns/m:t", tmp_path / "neu")
    with pytest.raises(Uds7ModellFehler, match="HTTP 404"):
        _holen(reg, "ns/fehlt:t", tmp_path / "neu")
    assert not (tmp_path / "neu").exists()


def test_platzpruefung(reg: Registry, tmp_path: Path) -> None:
    modell = b"GGUF" * 1000
    reg.modell("ns/m:t", [(O.MODELL, modell)])
    with pytest.raises(Uds7ModellFehler, match="unter der Untergrenze"):
        _holen(reg, "ns/m:t", tmp_path / "roh", untergrenze=100, frei=lambda p: 4000)
    assert not (tmp_path / "roh").exists() and len(reg.anfragen) == 1
    assert O.platz_pruefen(Path("G:/x/y"), 10, frei=lambda p: 50 * 10**9 + 10)["untergrenze"] == 50 * 10**9
    with pytest.raises(Uds7ModellFehler, match="unter der Untergrenze"):
        O.platz_pruefen(Path("G:/x/y"), 11, frei=lambda p: 50 * 10**9 + 10)
    assert O.platz_pruefen(Path("X:/x"), 0, frei=lambda p: 20 * 10**9)["laufwerk"] == "X"
    with pytest.raises(Uds7ModellFehler, match="nur nach Rückfrage"):
        O.platz_pruefen(Path("D:/x"), 0, frei=frei_viel)
    with pytest.raises(Uds7ModellFehler, match="keine Untergrenze bekannt"):
        O.platz_pruefen(Path("Q:/x"), 0, frei=frei_viel)


def test_keine_herabstufung_bei_weiterleitung() -> None:
    class Anfrage:
        full_url = "https://registry.example/v2/ns/m/blobs/sha256:00"

    with pytest.raises(Uds7ModellFehler, match="Weiterleitung von https auf http abgelehnt"):
        O._OhneHerabstufung().redirect_request(Anfrage(), None, 307, "", {}, "http://cdn.example/x")


def test_weiterleitung_wird_gefolgt(reg: Registry, tmp_path: Path) -> None:
    """Wie die Registry von Ollama: der Blob kommt über eine Weiterleitung (gleiches Schema)."""
    mf = reg.modell("ns/m:t", [(O.MODELL, b"GGUF")])
    pfad = f"/v2/ns/m/blobs/{mf['layers'][0]['digest']}"
    reg.wege["/direkt/x"] = reg.wege[pfad]
    reg.wege[pfad] = (307, b"", {"Location": f"http://{reg.host}/direkt/x"})
    h = _holen(reg, "ns/m:t", tmp_path / "roh")
    assert Path(h["modell"]).read_bytes() == b"GGUF" and "/direkt/x" in [p for p, _ in reg.anfragen]


@mit_bibliothek
def test_holen_und_ablegen_uds7(reg: Registry, tmp_path: Path) -> None:
    from uds7modell import ablage as A
    modell = _gguf(tmp_path)
    reg.modell("ns/klein:t", [(O.MODELL, modell), (O.ART + "license", b"Apache-2.0")])
    roh, uds7 = tmp_path / "roh", tmp_path / "uds7"

    def konv(q: Path, z: Path, **k: Any) -> dict[str, Any]:
        from uds7modell import konverter
        return konverter.konvertieren(q, z, faeden=1, pruefakte=False, max_datei=1 << 20, **k)

    h = O.holen_und_ablegen(reg.name("ns/klein:t"), roh, uds7, freigabe=reg.voll("ns/klein:t"), unsicher=True, untergrenze=0,
                            d_freigegeben=True, frei=frei_viel, konvertieren=konv, rohdaten_entfernen=True)
    assert h["uds7"]["urteil"] == "PASS" and h["uds7"]["rundreise"]["bitgleich"] and h["rohdaten_entfernt"] and not roh.exists()
    with A.Uds7Modell(uds7) as m:
        assert m.manifest["bauart"]["familie"] == "qwen3vl"
    with pytest.raises(Uds7ModellFehler, match="nicht leer"):
        O.holen_und_ablegen(reg.name("ns/klein:t"), tmp_path / "roh2", uds7, freigabe=reg.voll("ns/klein:t"), unsicher=True,
                            untergrenze=0, d_freigegeben=True, frei=frei_viel, konvertieren=konv)
    assert not (tmp_path / "roh2").exists()


def test_cli_ohne_freigabe(tmp_path: Path) -> None:
    assert cli.main(["holen", "ns/m:t", str(tmp_path / "roh")]) == 2
    assert not (tmp_path / "roh").exists()
