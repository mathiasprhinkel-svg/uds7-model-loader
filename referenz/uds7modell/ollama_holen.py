"""Modelle holen wie Ollama (`ollama pull`), dann als UDS7 ablegen: Manifest und Blobs aus einer Registry im Format von Ollama,
SHA-256 je Blob geprüft, danach `konverter.konvertieren` auf die Modellschicht.

Protokoll, belegt am Ollama-Quelltext (github.com/ollama/ollama, MIT, Commit 2b95a20bcbcc7c872174c82fca71490b140d8415, nur gelesen,
abgerufen 2026-12-22T23:35 MEZ; `server/images.go` SHA-256 c4cd5eed…, `server/download.go` 4cca512f…, `manifest/manifest.go`
2aa036f6…, `manifest/layer.go` fedf9d4f…, `types/model/name.go` 5a57960c…):

* Name `[schema://][host/][namespace/]modell[:tag]` mit den Vorgaben https, registry.ollama.ai, library, latest (`name.go`
  ParseNameBare/DefaultName); Zeichen je Teil wie `isValidPart` (erstes Zeichen Buchstabe, Ziffer oder _, dann auch - und _, `.` nicht
  im Namensraum, `:` nur im Host).
* Manifest: `GET <schema>://<host>/v2/<namespace>/<modell>/manifests/<tag>` mit `Accept` auf die Manifestliste und
  `application/vnd.docker.distribution.manifest.v2+json` (`pullModelManifest`); Felder schemaVersion, mediaType, config, layers
  (mediaType, digest, size).
* Blob: `GET <schema>://<host>/v2/<namespace>/<modell>/blobs/<digest>` (`downloadBlob`), Ablage `sha256-<hex>`, Prüfung des Digest.
* Schichtarten (`layer.go`): model, projector, draft, adapter, embed, template, system, params, messages, license, tensor.

Nicht übernommen: Manifestlisten (`application/vnd.ollama.manifest.list.v2+json`, Wahl nach Runner), Tensorschichten (MLX), Teil-
und Wiederaufnahme-Downloads, Anmeldung über `www-authenticate`. Sie sind Fehler mit Klartext, kein stiller Rückfall.

Schranken: ohne Freigabe genau dieses Modells kein Netzzugriff; nur https (http nur mit `unsicher`, etwa der Testserver); kein
Weiterleiten von https nach http; Ziel ist ein leerer eigener Ordner; vorher Platzprüfung; ein Abbruch hinterlässt keine Datei."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from uds7modell.fehler import Uds7ModellFehler

SCHEMA = "uds7modell.ollama-holen/1"
BELEG = {"quelle": "github.com/ollama/ollama", "lizenz": "MIT", "commit": "2b95a20bcbcc7c872174c82fca71490b140d8415",
         "dateien": {"server/images.go": "c4cd5eedc1c3e4ced6ee1b7dfd7154dfb2cc8e1343414fd1edc850b6326019f5",
                     "server/download.go": "4cca512f0167c9ebff1452c350ce6d9eb4af68f02920954380b7f88f65cf18d7",
                     "manifest/manifest.go": "2aa036f61cfffdff2f85fa3e0f29478c314c00c53aced8f9c6cb9103359f1bec",
                     "manifest/layer.go": "fedf9d4f134cd0c0c02c323c6702fe95318500f0f1e24179ac85142c3072559b",
                     "types/model/name.go": "5a57960ce67a46383dc8a0e96df648be7e137ffa6510c39982e74dea793a0cd7"}}
MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
MANIFEST_LISTE = "application/vnd.ollama.manifest.list.v2+json"
ART = "application/vnd.ollama.image."
MODELL, PROJEKTOR, ENTWURF, TENSOR = ART + "model", ART + "projector", ART + "draft", ART + "tensor"
#: Schichtarten, die dieser Weg kennt (Tensorschichten lehnt er ab)
BEKANNT = {ART + x for x in ("model", "projector", "draft", "adapter", "embed", "template", "system", "params", "messages", "license")}
VORGABE = {"schema": "https", "host": "registry.ollama.ai", "namespace": "library", "tag": "latest"}
#: Untergrenze frei NACH dem Holen je Laufwerk
UNTERGRENZE = {"G": 50 * 10**9, "X": 20 * 10**9}
NUR_NACH_RUECKFRAGE = {"D"}
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_STUECK = 8 << 20


def _teil_gueltig(art: str, s: str) -> bool:
    """Zeichenregel je Namensteil wie Ollama `isValidPart`."""
    if not 1 <= len(s) <= (350 if art == "host" else 80):
        return False
    for i, c in enumerate(s):
        wort = c.isascii() and (c.isalnum() or c == "_")
        if i == 0:
            if not wort:
                return False
        elif not (wort or c == "-" or (c == "." and art != "namespace") or (c == ":" and art == "host")):
            return False
    return True


def name_zerlegen(text: str) -> dict[str, str]:
    """Modellname wie Ollama zerlegen und mit den Vorgaben ergänzen; Uds7ModellFehler bei ungültigem Teil."""
    s, n = text.strip(), {}
    if s.rfind(":") > s.rfind("/"):
        s, _, n["tag"] = s.rpartition(":")
    teile = s.split("/")
    if len(teile) > 3 and "://" not in s:
        raise Uds7ModellFehler(f"{text!r}: zu viele Teile")
    if "://" in s:
        n["schema"], _, s = s.partition("://")
        teile = s.split("/")
        if len(teile) != 3:
            raise Uds7ModellFehler(f"{text!r}: mit Schema braucht der Name Host, Namensraum und Modell")
    n["modell"] = teile[-1]
    if len(teile) >= 2:
        n["namespace"] = teile[-2]
    if len(teile) == 3:
        n["host"] = teile[0]
    aus = {**VORGABE, **n}
    for art, k in (("host", "host"), ("namespace", "namespace"), ("model", "modell"), ("tag", "tag")):
        if not _teil_gueltig(art, aus[k]):
            raise Uds7ModellFehler(f"{text!r}: Teil {k} {aus[k]!r} ungültig")
    if aus["schema"] not in ("https", "http"):
        raise Uds7ModellFehler(f"{text!r}: Schema {aus['schema']!r}, erwartet https oder http")
    return aus


def voller_name(n: dict[str, str]) -> str:
    return f"{n['host']}/{n['namespace']}/{n['modell']}:{n['tag']}"


def _url(n: dict[str, str], *teile: str) -> str:
    return f"{n['schema']}://{n['host']}/v2/{n['namespace']}/{n['modell']}/" + "/".join(teile)


class _OhneHerabstufung(urllib.request.HTTPRedirectHandler):
    """Weiterleitungen folgen (Ollama holt Blobs über eine direkte Adresse), aber nie von https auf http."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if req.full_url.startswith("https:") and not newurl.startswith("https:"):
            raise Uds7ModellFehler(f"Weiterleitung von https auf {newurl.split(':', 1)[0]} abgelehnt")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _oeffner() -> Any:
    return urllib.request.build_opener(_OhneHerabstufung())


def _abruf(opener: Any, url: str, kopf: dict[str, str], zeit: float) -> Any:
    try:
        return opener.open(urllib.request.Request(url, headers={"User-Agent": "uds7modell", **kopf}), timeout=zeit)
    except urllib.error.HTTPError as f:
        hinweis = " (Anmeldung über www-authenticate ist nicht vorgesehen)" if f.code == 401 else ""
        raise Uds7ModellFehler(f"{url}: HTTP {f.code}{hinweis}") from f
    except (urllib.error.URLError, OSError) as f:
        raise Uds7ModellFehler(f"{url}: {f}") from f


def manifest_pruefen(daten: bytes) -> dict[str, Any]:
    """Manifest lesen und prüfen: v2-Manifest, Digests sha256, Größen, nur bekannte Schichtarten, genau eine Modellschicht."""
    try:
        mf = json.loads(daten)
    except ValueError as f:
        raise Uds7ModellFehler(f"Manifest kein JSON: {f}") from f
    if not isinstance(mf, dict):
        raise Uds7ModellFehler("Manifest kein Objekt")
    if mf.get("mediaType") == MANIFEST_LISTE or mf.get("manifests"):
        raise Uds7ModellFehler("Manifestliste (Wahl nach Runner) ist nicht vorgesehen")
    if mf.get("schemaVersion") != 2 or mf.get("mediaType") != MANIFEST:
        raise Uds7ModellFehler(f"Manifest schemaVersion {mf.get('schemaVersion')!r}, mediaType {mf.get('mediaType')!r}: erwartet 2, {MANIFEST}")
    schichten = list(mf.get("layers") or [])
    for s in [*schichten, mf.get("config") or {}]:
        if not isinstance(s, dict) or not _DIGEST.match(str(s.get("digest", ""))):
            raise Uds7ModellFehler(f"Schicht {s!r}: Digest sha256:<64 hex> erwartet")
        if not isinstance(s.get("size"), int) or isinstance(s.get("size"), bool) or s["size"] < 0:
            raise Uds7ModellFehler(f"Schicht {s['digest']}: Größe {s.get('size')!r}")
    arten = [s.get("mediaType") for s in schichten]
    if TENSOR in arten:
        raise Uds7ModellFehler("Tensorschichten (safetensors/MLX) sind nicht vorgesehen")
    fremd = sorted({a for a in arten if a not in BEKANNT})
    if fremd:
        raise Uds7ModellFehler(f"unbekannte Schichtart {fremd}")
    if arten.count(MODELL) != 1:
        raise Uds7ModellFehler(f"{arten.count(MODELL)} Modellschichten, erwartet genau eine")
    return mf


def _laufwerk(pfad: Path) -> str:
    return (pfad.resolve().drive[:1] or "").upper()


def platz_pruefen(ordner: Path, bedarf: int, *, untergrenze: int | None = None, d_freigegeben: bool = False,
                  frei: Callable[[Path], int] | None = None) -> dict[str, Any]:
    """Frei nach dem Schreiben >= Untergrenze (G: 50 GB, X: 20 GB, sonst `untergrenze`); D: nur mit `d_freigegeben`."""
    lw = _laufwerk(ordner)
    if lw in NUR_NACH_RUECKFRAGE and not d_freigegeben:
        raise Uds7ModellFehler(f"Laufwerk {lw}: nur nach Rückfrage (d_freigegeben)")
    grenze = untergrenze if untergrenze is not None else UNTERGRENZE.get(lw)
    if grenze is None:
        raise Uds7ModellFehler(f"Laufwerk {lw or '(ohne Buchstabe)'}: keine Untergrenze bekannt, bitte `untergrenze` angeben")
    probe = ordner
    while not probe.exists():
        probe = probe.parent
    f = (frei or (lambda p: shutil.disk_usage(p).free))(probe)
    if f - bedarf < grenze:
        raise Uds7ModellFehler(f"Laufwerk {lw}: frei {f} B, Bedarf {bedarf} B, danach {f - bedarf} B unter der Untergrenze {grenze} B")
    return {"laufwerk": lw, "frei_vorher": int(f), "bedarf": int(bedarf), "untergrenze": int(grenze), "frei_danach_hoechstens": int(f - bedarf)}


def holen(name: str, ziel: Path | str, *, freigabe: str | None, unsicher: bool = False, untergrenze: int | None = None,
          d_freigegeben: bool = False, zeit: float = 60.0, oeffner: Any = None, frei: Callable[[Path], int] | None = None,
          melden: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Manifest und alle Blobs von `name` nach `ziel/blobs/sha256-<hex>` holen, das Manifest unverändert als `ziel/manifest`.
    `freigabe`: der volle Name des Modells (host/namespace/modell:tag), sonst kein Netzzugriff. `ziel` fehlt oder ist leer. Bei
    jedem Fehler werden alle Dateien dieses Laufs entfernt (auch `.teil`) und ein selbst angelegter Ordner wieder gelöscht."""
    n = name_zerlegen(name)
    voll = voller_name(n)
    if freigabe is None or freigabe.strip() != voll:
        raise Uds7ModellFehler(f"keine Freigabe für {voll} (Vorgabe aus; Freigabe je Modell mit dem vollen Namen)")
    if n["schema"] != "https" and not unsicher:
        raise Uds7ModellFehler(f"{voll}: Schema {n['schema']} nur mit unsicher=True (etwa ein lokaler Testserver)")
    ziel = Path(ziel)
    if ziel.exists() and (not ziel.is_dir() or any(ziel.iterdir())):
        raise Uds7ModellFehler(f"{ziel}: Ziel nicht leer -- nichts überschrieben")
    oeffner = oeffner or _oeffner()
    angelegt = not ziel.exists()
    geschrieben: list[Path] = []
    try:
        with _abruf(oeffner, _url(n, "manifests", n["tag"]), {"Accept": f"{MANIFEST_LISTE}, {MANIFEST}"}, zeit) as r:
            roh = r.read((16 << 20) + 1)
        if len(roh) > 16 << 20:
            raise Uds7ModellFehler("Manifest größer als 16 MiB")
        mf = manifest_pruefen(roh)
        schichten = [*mf["layers"], mf["config"]]
        eindeutig = {s["digest"]: s for s in schichten}
        bedarf = sum(s["size"] for s in eindeutig.values()) + len(roh)
        platz = platz_pruefen(ziel, bedarf, untergrenze=untergrenze, d_freigegeben=d_freigegeben, frei=frei)
        blobs = ziel / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        aus = []
        for d, s in eindeutig.items():
            datei = blobs / ("sha256-" + d[7:])
            teil = datei.with_name(datei.name + ".teil")
            geschrieben += [teil, datei]
            h, n_bytes = hashlib.sha256(), 0
            with _abruf(oeffner, _url(n, "blobs", d), {}, zeit) as r, open(teil, "xb") as o:
                while True:
                    b = r.read(_STUECK)
                    if not b:
                        break
                    n_bytes += len(b)
                    if n_bytes > s["size"]:
                        raise Uds7ModellFehler(f"{d}: mehr als die angegebenen {s['size']} Bytes")
                    h.update(b)
                    o.write(b)
            if n_bytes != s["size"]:
                raise Uds7ModellFehler(f"{d}: {n_bytes} Bytes, angegeben {s['size']}")
            if "sha256:" + h.hexdigest() != d:
                raise Uds7ModellFehler(f"{d}: SHA-256 {h.hexdigest()} passt nicht")
            os.replace(teil, datei)
            aus.append({"digest": d, "bytes": n_bytes, "arten": sorted({x.get("mediaType", "") for x in schichten if x["digest"] == d}),
                        "datei": str(datei)})
            if melden:
                melden({"blob": d, "bytes": n_bytes})
        geschrieben.append(ziel / "manifest")
        with open(ziel / "manifest", "xb") as o:
            o.write(roh)
    except BaseException:
        for p in geschrieben:
            p.unlink(missing_ok=True)
        for d in (ziel / "blobs", ziel) if angelegt else (ziel / "blobs",):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        raise
    modell = next(s for s in mf["layers"] if s["mediaType"] == MODELL)
    return {"schema": SCHEMA, "name": voll, "url_manifest": _url(n, "manifests", n["tag"]), "beleg_protokoll": BELEG,
            "manifest_sha256": hashlib.sha256(roh).hexdigest(), "manifest": str(ziel / "manifest"), "platz": platz, "blobs": aus,
            "modell": str(blobs / ("sha256-" + modell["digest"][7:])),
            "projektor": [str(blobs / ("sha256-" + s["digest"][7:])) for s in mf["layers"] if s["mediaType"] == PROJEKTOR],
            "entwurf": [str(blobs / ("sha256-" + s["digest"][7:])) for s in mf["layers"] if s["mediaType"] == ENTWURF]}


def holen_und_ablegen(name: str, roh_ziel: Path | str, uds7_ziel: Path | str, *, freigabe: str | None, rohdaten_entfernen: bool = False,
                      konvertieren: Callable[..., dict[str, Any]] | None = None, frei: Callable[[Path], int] | None = None,
                      untergrenze: int | None = None, d_freigegeben: bool = False, **holen_args: Any) -> dict[str, Any]:
    """`holen`, dann die Modellschicht mit `konverter.konvertieren(..., quantisiert=True)` nach `uds7_ziel` (vorher Platzprüfung mit
    der Größe der Modellschicht). Die Rohdaten entfernt nur `rohdaten_entfernen` und nur bei Urteil PASS mit bitgleicher Rundreise."""
    if konvertieren is None:
        from uds7modell import konverter
        konvertieren = konverter.konvertieren
    uds7_ziel = Path(uds7_ziel)
    if uds7_ziel.exists() and any(uds7_ziel.iterdir()):
        raise Uds7ModellFehler(f"{uds7_ziel}: Ziel nicht leer -- nichts überschrieben")
    h = holen(name, roh_ziel, freigabe=freigabe, frei=frei, untergrenze=untergrenze, d_freigegeben=d_freigegeben, **holen_args)
    modell = Path(h["modell"])
    h["platz_uds7"] = platz_pruefen(uds7_ziel, modell.stat().st_size, untergrenze=untergrenze, d_freigegeben=d_freigegeben, frei=frei)
    beleg = konvertieren(modell, uds7_ziel, quantisiert=True)
    h["uds7"] = {"ziel": str(uds7_ziel), "urteil": beleg.get("urteil"), "rundreise": beleg.get("rundreise"), "name": beleg.get("name")}
    h["rohdaten_entfernt"] = False
    if rohdaten_entfernen and beleg.get("urteil") == "PASS" and (beleg.get("rundreise") or {}).get("bitgleich"):
        shutil.rmtree(roh_ziel)
        h["rohdaten_entfernt"] = True
    return h


__all__ = ["BELEG", "MANIFEST", "MODELL", "SCHEMA", "holen", "holen_und_ablegen", "manifest_pruefen", "name_zerlegen", "platz_pruefen",
           "voller_name"]
