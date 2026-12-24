"""Rückweg UDS7 -> GGUF (Erweiterung um Vulkan und CPU 12.12.2026): ein aus einer GGUF konvertiertes Modell schreibt seine Quelldatei
bytegleich zurück. Kopf aus der Begleitdatei (`ggml.kopf_laden`: Magie bis Beginn des Datenteils, mit Füllbytes), danach jeder
Tensor an seinem Versatz aus der Tensortabelle, dazwischen und am Ende Nullbytes bis zur Größe der Quelle; SHA-256 beim Schreiben
gegen die Quelle im Manifest, erst dann wird die Datei veröffentlicht (`<ziel>.teil` -> `ziel`).

Zweck: die GGUF für einen Vergleich am Knoten aus den gelieferten UDS7-Dateien herstellen (jede unter der Mesh-Grenze), statt
eine GGUF mit Tensoren über der Grenze zu übertragen. Modelle mit Expertenablage (geroutete Experten je Experte abgelegt) und
Ausschnitte (`schichten`) lehnt der Rückweg mit Grund ab."""
from __future__ import annotations

import hashlib
import io
import os
import time
from pathlib import Path
from typing import Any

from uds7modell import ablage as A
from uds7modell import ggml
from uds7modell.fehler import Uds7ModellFehler

SCHEMA = "uds7modell.gguf-rueckweg/1"
_NULL = bytes(1 << 20)


def _quelle(mf: dict[str, Any]) -> tuple[str, int, str]:
    """(Dateiname, Bytes, SHA-256) der einen GGUF-Quelldatei aus dem Manifest."""
    q = mf.get("quelle") or {}
    dateien = q.get("dateien") or {}
    if q.get("art") != "gguf" or len(dateien) != 1:
        raise Uds7ModellFehler(f"Rückweg GGUF: Quelle {q.get('art')!r} mit {len(dateien)} Dateien -- nur eine GGUF-Quelldatei")
    name, d = next(iter(dateien.items()))
    return name, int(d["bytes"]), str(d["sha256"])


def _nullen(f: Any, h: Any, n: int) -> None:
    while n > 0:
        s = _NULL[:min(n, len(_NULL))]
        f.write(s)
        h.update(s)
        n -= len(s)


def gguf_aus_uds7(ordner: Path | str, ziel: Path | str) -> dict[str, Any]:
    """Die GGUF-Quelle des Modells in `ziel` schreiben (vorhanden: Fehler). Rückgabe: Schema, Ziel, Bytes, SHA-256 (gleich der Quelle),
    Tensoren, Füllbytes, Dauer."""
    ziel = Path(ziel)
    teil = ziel.with_name(ziel.name + ".teil")
    if ziel.exists() or teil.exists():
        raise Uds7ModellFehler(f"Rückweg GGUF: {ziel if ziel.exists() else teil} vorhanden")
    t0 = time.perf_counter()
    with A.Uds7Modell(ordner) as m:
        mf = m.manifest
        if mf.get("teil"):
            raise Uds7ModellFehler(f"Rückweg GGUF: {m.name} ist ein Ausschnitt (Schichten {mf['teil']}), kein ganzes Modell")
        if m.schichten_mit_experten():
            raise Uds7ModellFehler(f"Rückweg GGUF: {m.name} hat eine Expertenablage -- für geroutete Experten ist der Rückweg offen")
        name, groesse, sha_soll = _quelle(mf)
        kopf, _ = ggml.kopf_laden(m, kompat=False)   # bytegleich zur Quelle, ohne Kompatkorrekturen für llama.cpp
        tabelle, ab = ggml._kopf_lesen(io.BytesIO(kopf), groesse)
        if ab != len(kopf):
            raise Uds7ModellFehler(f"Rückweg GGUF: Kopf {len(kopf)} B, Datenteil ab {ab}")
        vorhanden = {e["name"] for e in mf["tensoren"]}
        fehlt = [t["name"] for t in tabelle if t["name"] not in vorhanden]
        if fehlt:
            raise Uds7ModellFehler(f"Rückweg GGUF: {len(fehlt)} Tensoren der Tabelle fehlen im Modell: {fehlt[:5]}")
        h = hashlib.sha256()
        fuell = 0
        try:
            with open(teil, "xb") as f:
                f.write(kopf)
                h.update(kopf)
                pos = ab
                for t in sorted(tabelle, key=lambda t: t["versatz"]):
                    soll = ab + int(t["versatz"])
                    if soll < pos:
                        raise Uds7ModellFehler(f"Rückweg GGUF: {t['name']} überlappt den Tensor davor (Versatz {t['versatz']})")
                    _nullen(f, h, soll - pos)
                    fuell += soll - pos
                    daten = memoryview(m.numpy(t["name"]).reshape(-1).view("u1"))
                    f.write(daten)
                    h.update(daten)
                    pos = soll + len(daten)
                if pos > groesse:
                    raise Uds7ModellFehler(f"Rückweg GGUF: {pos} B geschrieben, die Quelle hat {groesse} B")
                _nullen(f, h, groesse - pos)
                fuell += groesse - pos
            if h.hexdigest() != sha_soll:
                raise Uds7ModellFehler(f"Rückweg GGUF: SHA-256 {h.hexdigest()} weicht von der Quelle {name} ({sha_soll}) ab")
            os.replace(teil, ziel)
        except BaseException:
            teil.unlink(missing_ok=True)
            raise
    return {"schema": SCHEMA, "modell": str(Path(ordner)), "ziel": str(ziel), "quelle": name, "bytes": groesse, "sha256": h.hexdigest(),
            "quelle_sha256": sha_soll, "tensoren": len(tabelle), "kopf_bytes": len(kopf), "fuellbytes": fuell,
            "dauer_s": round(time.perf_counter() - t0, 3)}


__all__ = ["SCHEMA", "gguf_aus_uds7"]
