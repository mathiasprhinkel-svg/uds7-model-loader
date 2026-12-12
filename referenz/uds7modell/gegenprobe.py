"""Logit-Gegenprobe je Gerät auf dem Rechenweg ggml (Erweiterung um Vulkan und CPU 12.12.2026).

Vorgabe (12.12.2026): auf einem Knoten vor jeder Tempomessung Vulkan gegen CPU am selben Host, Logits der ersten
32 Schritte mit Toleranz und Token-Gleichheit; Abweichung oder Absturz = Halt. Eine Toleranz gilt erst, wenn sie mit der
gemessenen Spanne CPU gegen CUDA am selben Host freigegeben ist -- ohne Toleranz urteilt `logits_vergleichen` nur PASS
(bitgleich, Token gleich), OFFEN (Token und argmax gleich, Logits nicht bitgleich) oder HALT. Ausnahme von der Token-Gleichheit
ist der Gleichstand: Tauschen Bezug und Probe an einer Stelle Top-1 und einen Token, die im Bezug enger beieinander liegen als
die größte Logit-Abweichung dieses Schritts, endet der Vergleich des Prompts dort (Urteil des Prompts GLEICHSTAND); bei
weniger als `GLEICHSTAND_MINDEST_ANTEIL` verglichenen Schritten bleibt er OFFEN.

`logits_lauf` lädt ein Modell auf einem Gerät (cuda[:N], vulkan[:N], cpu; der Ordner von llama.cpp bestimmt das Backend), rechnet je
Prompt gierig `schritte` Token und legt Logits (float32, je Schritt eine Zeile) und Token als `<aus>.npz` und `<aus>.json` ab;
mit `gguf` rechnet derselbe Host im selben Prozess dasselbe aus der GGUF-Datei (`u7g_modell_laden_datei`) und vergleicht bitgenau."""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import __version__, ggml, lader
from uds7modell import ablage as A
from uds7modell.fehler import Uds7ModellFehler

SCHEMA_LAUF = "uds7modell.logits-lauf/1"
SCHEMA_VERGLEICH = "uds7modell.logits-vergleich/2"
PROMPTS = ("The capital of France is", "Schreibe eine Python-Funktion, die prüft, ob eine Zahl eine Primzahl ist.")
SCHRITTE = 32
N_CTX = 2048
URTEILE = ("PASS", "OFFEN", "HALT")
#: Urteile je Prompt: dazu GLEICHSTAND (Token-Abweichung an einem Gleichstand, der Vergleich des Prompts endet dort)
URTEILE_PROMPT = ("PASS", "GLEICHSTAND", "OFFEN", "HALT")
#: Untergrenze der verglichenen Schritte je Prompt bei Gleichstand, als Anteil der Schritte des Bezugs (16 von 32); darunter OFFEN
GLEICHSTAND_MINDEST_ANTEIL = 0.5


def _pfade(aus: Path | str) -> tuple[Path, Path]:
    aus = Path(aus)
    return aus.with_name(aus.name + ".json"), aus.with_name(aus.name + ".npz")


def speichern(aus: Path | str, daten: dict[str, Any], felder: dict[str, np.ndarray]) -> Path:
    """`<aus>.npz` (Felder) und `<aus>.json` (Daten mit `dateien`) schreiben; vorhanden: Fehler, nichts überschrieben."""
    pj, pn = _pfade(aus)
    for p in (pj, pn):
        if p.exists():
            raise Uds7ModellFehler(f"Gegenprobe: {p} vorhanden")
    with open(pn, "xb") as f:
        np.savez(f, **felder)
    daten = {**daten, "dateien": {"json": str(pj), "npz": str(pn)}}
    with open(pj, "x", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=1, default=str)
    return Path(aus)


def _laden(aus: Path | str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    pj, pn = _pfade(aus)
    daten = json.loads(pj.read_text(encoding="utf-8"))
    if daten.get("schema") != SCHEMA_LAUF:
        raise Uds7ModellFehler(f"Gegenprobe: {pj} hat Schema {daten.get('schema')!r}, erwartet {SCHEMA_LAUF}")
    with np.load(pn) as z:
        felder = {k: z[k] for k in z.files}
    return daten, felder


def _manifest_sha(mf: dict[str, Any]) -> str:
    return A.sha(json.dumps(mf, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))


def _erzeugen(m: Any, prompts: list[str], ids_liste: list[list[int]], optionen: dict[str, Any], schritte: int
              ) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    laeufe, logits = [], []
    for p, ids in zip(prompts, ids_liste, strict=True):
        e = m.erzeugen(ids, optionen=optionen, logit_schritte=schritte)
        laeufe.append({"prompt": p, "ids_prompt": list(ids), "ids": list(e["ids"]), "text": e["text"], "fertig_grund": e["fertig_grund"],
                       **{k: e[k] for k in ("tokens_antwort", "prompt_s", "erzeugen_s", "prefill_token_je_s", "token_je_s")}})
        logits.append(np.asarray(e["logits"], dtype=np.float32))
    return laeufe, logits


def logits_lauf(ordner: Path | str, aus: Path | str, *, geraet: str = "cpu", tempo: dict[str, Any] | None = None,
                prompts: tuple[str, ...] | list[str] = PROMPTS, schritte: int = SCHRITTE, gguf: Path | str | None = None,
                n_ctx: int = N_CTX) -> dict[str, Any]:
    """Siehe Moduldoku. Rückgabe: die geschriebenen Daten (Schema `SCHEMA_LAUF`)."""
    for p in _pfade(aus):
        if p.exists():
            raise Uds7ModellFehler(f"Gegenprobe: {p} vorhanden")
    t = {"rechenweg": "ggml", "ggml_ctx": int(n_ctx), **(tempo or {})}
    if t["rechenweg"] != "ggml":
        raise Uds7ModellFehler(f"Gegenprobe: nur Rechenweg ggml (nicht {t['rechenweg']!r})")
    if int(schritte) < 1:
        raise Uds7ModellFehler(f"Gegenprobe: schritte {schritte} < 1")
    prompts = list(prompts)
    optionen = {"temperature": 0.0, "seed": 0, "num_predict": int(schritte), "num_ctx": int(n_ctx)}
    t0 = time.perf_counter()
    g = lader.laden(ordner, geraet=geraet, tempo=t)
    try:
        laden_s = round(time.perf_counter() - t0, 3)
        mf = g.modell.manifest
        stand = {k: g.tempo.get(k) for k in ("geraet", "n_ctx", "cpu_moe", "karte_frei_vorher", "host")}
        stand["geladen_s"] = (g.tempo.get("geladen") or {}).get("s")
        tok, lib = g.tok, g.lib
        ids_liste = [list(tok.kodieren(p)) for p in prompts]
        laeufe, logits = _erzeugen(g, prompts, ids_liste, optionen, int(schritte))
    finally:
        g.close()
    daten: dict[str, Any] = {"schema": SCHEMA_LAUF, "zeit": datetime.now().astimezone().isoformat(timespec="seconds"),
                             "werkzeug": {"modul": "uds7modell", "version": __version__}, "geraet": geraet, "schritte": int(schritte),
                             "n_ctx": int(n_ctx), "modell": {"name": mf["name"], "ordner": str(Path(ordner)),
                                                             "manifest_sha256": _manifest_sha(mf)},
                             "laden_s": laden_s, "stand": stand, "laeufe": laeufe}
    felder = {f"uds7_{i}": z for i, z in enumerate(logits)}
    if gguf is not None:
        daten["gguf"], gz = _lauf_datei(lib, ordner, Path(gguf), geraet, t, tok, prompts, ids_liste, optionen, int(schritte), logits,
                                        laeufe)
        felder.update({f"gguf_{i}": z for i, z in enumerate(gz)})
    speichern(aus, daten, felder)
    return {**daten, "dateien": {"json": str(_pfade(aus)[0]), "npz": str(_pfade(aus)[1])}}


def _lauf_datei(lib: Any, ordner: Path | str, gguf: Path, geraet: str, t: dict[str, Any], tok: Any, prompts: list[str],
                ids_liste: list[list[int]], optionen: dict[str, Any], schritte: int, logits: list[np.ndarray],
                laeufe: list[dict[str, Any]]) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Dasselbe aus der GGUF-Datei über denselben Host (gleiche Kontextparameter wie `ggml.laden`)."""
    if not gguf.is_file():
        raise Uds7ModellFehler(f"Gegenprobe: GGUF {gguf} fehlt")
    _, nr = ggml.geraet_lesen(geraet)
    t0 = time.perf_counter()
    handle = int(lib.u7g_modell_laden_datei(str(gguf).encode("utf-8"), 0, nr or 0, 1))
    if handle < 0:
        raise Uds7ModellFehler(f"Gegenprobe GGUF laden: {lib.u7g_fehler().decode('utf-8', 'replace')} ({handle})")
    kontext = int(lib.u7g_kontext_ex(handle, int(t["ggml_ctx"]), int(t.get("ggml_batch") or ggml.BATCH), int(t.get("ggml_faeden") or 0),
                                     int(t.get("ggml_flash", -1)), ggml.kv_typ(t.get("ggml_kv")), 0, 0, 0))
    if kontext < 0:
        lib.u7g_modell_freigeben(handle)
        raise Uds7ModellFehler(f"Gegenprobe GGUF Kontext: {lib.u7g_fehler().decode('utf-8', 'replace')} ({kontext})")
    m = ggml.GgmlModell(A.Uds7Modell(ordner), lib, handle, kontext, tok, {"n_ctx": int(t["ggml_ctx"])}, 0.0)
    laden_s = round(time.perf_counter() - t0, 3)
    try:
        dl, dz = _erzeugen(m, prompts, ids_liste, optionen, schritte)
    finally:
        m.close()
    for a, b, za, zb in zip(laeufe, dl, logits, dz, strict=True):
        n = min(len(za), len(zb))
        b["ids_gleich"] = a["ids"] == b["ids"]
        b["logits_bitgleich"] = bool(za.shape == zb.shape and np.array_equal(za, zb))
        b["max_abs"] = float(np.abs(za[:n] - zb[:n]).max()) if n else None
    return {"pfad": str(gguf), "bytes": gguf.stat().st_size, "laden_s": laden_s, "laeufe": dl}, dz


def _gleichstand(a: np.ndarray, b: np.ndarray, schritt: int, token_probe: int) -> dict[str, Any] | None:
    """Gleichstand in `schritt`, dem ersten Schritt mit anderem Token: Bezug und Probe rechnen dort noch aus demselben Kontext. Er
    liegt vor, wenn im Bezug Top-1 und Top-2 und ebenso Top-1 und der Token der Probe enger beieinander liegen als die größte
    Abweichung |Bezug - Probe| dieses Schritts; sonst None."""
    if schritt >= min(len(a), len(b)) or a.shape[-1] < 2 or not 0 <= token_probe < a.shape[-1]:
        return None
    x, y = a[schritt].astype(np.float64), b[schritt].astype(np.float64)
    max_abs = float(np.abs(x - y).max())
    t1, t2 = (int(t) for t in np.argsort(-x, kind="stable")[:2])
    g = {"schritt": schritt, "abstand_top1_top2": float(x[t1] - x[t2]), "abstand_top1_probe": float(x[t1] - x[token_probe]),
         "max_abs_schritt": max_abs}
    return g if g["abstand_top1_top2"] < max_abs and g["abstand_top1_probe"] < max_abs else None


def logits_vergleichen(bezug: Path | str, probe: Path | str, *, toleranz: float | None = None) -> dict[str, Any]:
    """Probe (etwa vulkan) gegen Bezug (etwa cpu): je Prompt Token, argmax je Schritt, bitgleich, max_abs und rel_max (max_abs geteilt
    durch das größte |Logit| des Bezugs), jeweils über die verglichenen Schritte.

    Weicht ein Token ab und liegt dort ein Gleichstand vor (`_gleichstand`), endet der Vergleich des Prompts mit diesem Schritt
    (Urteil des Prompts GLEICHSTAND, `verglichen` = Schritt + 1, argmax davor gleich); bleiben dabei weniger als
    `GLEICHSTAND_MINDEST_ANTEIL` der Schritte des Bezugs, ist der Prompt OFFEN. Jede andere Token- oder argmax-Abweichung ist HALT.
    Gesamturteil: HALT, wenn ein Prompt HALT ist oder `rel_max` über `toleranz` liegt; PASS bei bitgleichen Logits; ohne
    `toleranz` sonst OFFEN; OFFEN auch, wenn ein Prompt OFFEN ist; sonst PASS."""
    if toleranz is not None and not float(toleranz) >= 0:
        raise Uds7ModellFehler(f"Gegenprobe: Toleranz {toleranz} muss >= 0 sein")
    da, za = _laden(bezug)
    db, zb = _laden(probe)
    if da["modell"]["manifest_sha256"] != db["modell"]["manifest_sha256"]:
        raise Uds7ModellFehler("Gegenprobe: Bezug und Probe rechnen verschiedene Modelle (Manifest-SHA-256)")
    la, lb = da["laeufe"], db["laeufe"]
    if len(la) != len(lb) or any(x["ids_prompt"] != y["ids_prompt"] for x, y in zip(la, lb, strict=False)):
        raise Uds7ModellFehler("Gegenprobe: Prompt-Token von Bezug und Probe verschieden")
    aus = []
    for i, (x, y) in enumerate(zip(la, lb, strict=True)):
        a, b = za[f"uds7_{i}"], zb[f"uds7_{i}"]
        n = min(len(a), len(b))
        abw = next((j for j, (s, t) in enumerate(zip(x["ids"], y["ids"], strict=False)) if s != t), None)
        if abw is None and len(x["ids"]) != len(y["ids"]):
            abw = min(len(x["ids"]), len(y["ids"]))
        g = _gleichstand(a, b, abw, int(y["ids"][abw])) if abw is not None and abw < len(y["ids"]) else None
        bis = abw + 1 if g is not None else n
        d = np.abs(a[:bis].astype(np.float64) - b[:bis].astype(np.float64))
        max_abs = float(d.max()) if bis else 0.0
        skala = float(np.abs(a[:bis]).max()) if bis else 0.0
        rel = max_abs / skala if skala else 0.0
        if g is not None:
            argmax_gleich = bool(np.array_equal(a[:abw].argmax(-1), b[:abw].argmax(-1)))
        else:
            argmax_gleich = bool(len(a) == len(b) and np.array_equal(a.argmax(-1), b.argmax(-1)))
        ids_gleich = x["ids"] == y["ids"]
        bitgleich = bool(a.shape == b.shape and np.array_equal(a, b))
        mindestens = math.ceil(GLEICHSTAND_MINDEST_ANTEIL * len(a))
        if not argmax_gleich or (not ids_gleich and g is None) or (toleranz is not None and not bitgleich and rel > float(toleranz)):
            u = "HALT"
        elif g is not None:
            u = "GLEICHSTAND" if bis >= mindestens else "OFFEN"
        elif bitgleich or toleranz is not None:
            u = "PASS"
        else:
            u = "OFFEN"
        aus.append({"prompt": x["prompt"], "urteil": u, "schritte": n, "verglichen": bis, "mindestens": mindestens,
                    "ids_gleich": ids_gleich, "erste_abweichung": abw, "gleichstand": g, "argmax_gleich": argmax_gleich,
                    "bitgleich": bitgleich, "max_abs": max_abs, "rel_max": rel})
    urteile = {p["urteil"] for p in aus}
    if "HALT" in urteile:
        urteil = "HALT"
    elif all(p["bitgleich"] for p in aus):
        urteil = "PASS"
    elif toleranz is None or "OFFEN" in urteile:
        urteil = "OFFEN"
    else:
        urteil = "PASS"
    return {"schema": SCHEMA_VERGLEICH, "bezug": {"pfad": str(bezug), "geraet": da.get("geraet")},
            "probe": {"pfad": str(probe), "geraet": db.get("geraet")}, "toleranz": toleranz,
            "gleichstand_mindest_anteil": GLEICHSTAND_MINDEST_ANTEIL, "urteil": urteil,
            "rel_max": max((p["rel_max"] for p in aus), default=0.0), "max_abs": max((p["max_abs"] for p in aus), default=0.0),
            "prompts": aus}



__all__ = ["GLEICHSTAND_MINDEST_ANTEIL", "N_CTX", "PROMPTS", "SCHEMA_LAUF", "SCHEMA_VERGLEICH", "SCHRITTE", "URTEILE", "URTEILE_PROMPT",
           "logits_lauf", "logits_vergleichen", "speichern"]
