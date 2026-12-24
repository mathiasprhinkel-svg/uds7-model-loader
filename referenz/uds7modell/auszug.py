"""GGUF-Auszug: aus einer GGUF mit Bild- und MTP-Teil im selben Kopf (etwa Ollama `qwen35`, Bildtensoren `v.*`, MTP
`mtp.*`) eine nur-Text-GGUF, die llama.cpp lädt -- ohne Download und ohne Umrechnung.

Die Text-Tensoren bleiben bitgleich (Typ, Form und Bytes der Quelle), nur Namen ändern sich nach `umbenennen` (Vorgabe: Ollama
`blk.N.ssm_dt` -> llama.cpp `blk.N.ssm_dt.bias`); die Schlüssel des Kopfs bleiben bis auf `auffuellen` unverändert (llama.cpp übergeht unbekannte). Die
Versätze werden neu und ausgerichtet vergeben. Ergebnis ist die Herkunft: SHA-256 der Quelle und des Ziels und je Tensor (Name in
Quelle und Ziel, Typ, Form, Bytes, Versätze); nach dem Schreiben wird jeder Tensor im Ziel erneut gelesen und gegen seine Prüfsumme
geprüft. Das Ziel entsteht unter einem Zwischennamen und wird erst danach umbenannt; ein vorhandenes Ziel bleibt unangetastet."""
from __future__ import annotations

import hashlib
import os
import re
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from uds7modell import ggml
from uds7modell.fehler import Uds7ModellFehler

SCHEMA = "uds7modell.gguf-auszug/1"
#: Bildteil (`v.*`, Projektor `mm.*`) und MTP-Schicht der Ollama-Fassung (`mtp.*`; llama.cpp erwartet sie als `blk.<n>.nextn.*`)
WEGLASSEN = ("v.", "mm.", "mtp.")
#: Ollama -> llama.cpp: der dt-Bias des DeltaNet heißt in llama.cpp `blk.N.ssm_dt.bias` (src/models/qwen35.cpp, LLM_TENSOR_SSM_DT "bias")
UMBENENNEN: tuple[tuple[str, str], ...] = ((r"^(blk\.\d+\.ssm_dt)$", r"\1.bias"),)
#: Zahlenlisten, die llama.cpp in fester Länge verlangt: Schlüsselende -> Länge, mit 0 aufgefüllt (rope.dimension_sections: 4 Einträge,
#: llama-model get_key_or_arr(..., 4, true); Ollama schreibt 3, convert_hf_to_gguf hängt eine 0 an)
AUFFUELLEN = {".rope.dimension_sections": 4}
#: Bytes je Wert der GGUF-Ganzzahltypen (u8, i8, u16, i16, u32, i32, u64, i64)
#: Zahlenlisten je Schicht, die llama.cpp als eine Zahl verlangt (Ollama: head_count_kv je Schicht, 0 für die DeltaNet-Schichten;
#: llama.cpp qwen35 rechnet mit der Liste attn_k mit 0 Zeilen): alle Werte außer 0 müssen gleich sein, sonst Uds7ModellFehler
ZU_SKALAR = (".attention.head_count_kv",)
_GANZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 10: 8, 11: 8}
_STUECK = 64 << 20


def _sha_datei(pfad: Path) -> str:
    h = hashlib.sha256()
    with open(pfad, "rb") as f:
        while b := f.read(_STUECK):
            h.update(b)
    return h.hexdigest()


def _eintrag(name: str, ne: Sequence[int], typ: int, versatz: int) -> bytes:
    b = name.encode("utf-8")
    return (struct.pack("<Q", len(b)) + b + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", int(x)) for x in ne)
            + struct.pack("<I", int(typ)) + struct.pack("<Q", int(versatz)))


def _aufgefuellt(k: str, roh: bytes, w: Any, laenge: int) -> bytes:
    """Rohbytes eines Listenschlüssels (Name, Typ 9, Elementtyp, Anzahl, Werte) auf `laenge` Werte mit 0 aufgefüllt."""
    kopf = 8 + len(k.encode("utf-8"))
    typ, elem = struct.unpack_from("<II", roh, kopf)
    if typ != 9 or elem not in _GANZ:
        raise Uds7ModellFehler(f"{k}: Liste ganzer Zahlen erwartet (Typ {typ}, Elementtyp {elem})")
    n = len(w)
    return roh[:kopf + 8] + struct.pack("<Q", laenge) + roh[kopf + 16:] + b"\0" * (_GANZ[elem] * (laenge - n))


def _skalar(k: str, roh: bytes, w: Any) -> tuple[bytes, int]:
    """Rohbytes eines Listenschlüssels als eine Zahl im Elementtyp der Liste: der einzige Wert außer 0."""
    kopf = 8 + len(k.encode("utf-8"))
    typ, elem = struct.unpack_from("<II", roh, kopf)
    werte = sorted({int(x) for x in w} - {0})
    if typ != 9 or elem not in _GANZ or len(werte) != 1:
        raise Uds7ModellFehler(f"{k}: Liste mit genau einem Wert außer 0 erwartet (Typ {typ}, Werte {werte[:4]})")
    return roh[:kopf] + struct.pack("<I", elem) + int(werte[0]).to_bytes(_GANZ[elem], "little", signed=elem in (1, 3, 5, 11)), werte[0]


def _liste_i32(k: str, werte: Sequence[int]) -> bytes:
    """Rohbytes eines neuen Listenschlüssels (Name, Typ 9, Elementtyp int32 wie gguf-py `add_array`, Anzahl, Werte)."""
    b = k.encode("utf-8")
    return struct.pack("<Q", len(b)) + b + struct.pack("<IIQ", 9, 5, len(werte)) + b"".join(struct.pack("<i", int(x)) for x in werte)


def _ergaenzt(kv: list[tuple[str, bytes, Any]], ergaenzen: dict[str, Sequence[int] | int], quelle_text: str | None,
              regeln: dict[str, int]) -> list[dict[str, Any]]:
    """Fehlende Listenschlüssel anhängen (nach `regeln` auf feste Länge mit 0). Ein schon vorhandener Schlüssel wird nie
    überschrieben; er, leere oder negative Werte und eine fehlende Quellangabe sind ein Uds7ModellFehler (nichts geraten; Anlass:
    Ollama qwen3vl ohne `qwen3vl.rope.dimension_sections`, den llama.cpp b13146 verlangt)."""
    if not ergaenzen:
        return []
    if not (quelle_text or "").strip():
        raise Uds7ModellFehler("ergaenzen: Quellangabe fehlt (woher stammt der Wert?) -- nichts geraten")
    da = {k for k, _, _ in kv}
    aus = []
    for k, werte in ergaenzen.items():
        if k in da:
            raise Uds7ModellFehler(f"{k}: Schlüssel schon in der Quelle -- nichts überschrieben")
        if isinstance(werte, int) and not isinstance(werte, bool):
            # Einzelwert als u32 (gguf-py `add_uint32`), etwa qwen3vl.n_deepstack_layers für ein mmproj mit deepstack
            if not 0 <= werte < 2**32:
                raise Uds7ModellFehler(f"{k}: Wert {werte!r}, erwartet 0 .. 2^32-1")
            b = k.encode("utf-8")
            kv.append((k, struct.pack("<Q", len(b)) + b + struct.pack("<II", 4, werte), werte))
            aus.append({"schluessel": k, "vorher": None, "nachher": werte, "quelle": quelle_text.strip()})
            continue
        if (isinstance(werte, (bool, str, bytes)) or not isinstance(werte, Sequence) or not werte
                or any(isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < 2**31 for x in werte)):
            raise Uds7ModellFehler(f"{k}: Werte {werte!r}, erwartet ganze Zahlen 0 .. 2^31-1")
        laenge = next((n for ende, n in regeln.items() if k.endswith(ende)), len(werte))
        if len(werte) > laenge:
            raise Uds7ModellFehler(f"{k}: {len(werte)} Werte, höchstens {laenge}")
        w = [*(int(x) for x in werte), *([0] * (laenge - len(werte)))]
        kv.append((k, _liste_i32(k, w), w))
        aus.append({"schluessel": k, "vorher": None, "nachher": w, "quelle": quelle_text.strip()})
    return aus


def nur_text(quelle: Path | str, ziel: Path | str, *, weglassen: Sequence[str] = WEGLASSEN,
             umbenennen: Sequence[tuple[str, str]] = UMBENENNEN, auffuellen: dict[str, int] | None = None,
             skalar: Sequence[str] = ZU_SKALAR, ergaenzen: dict[str, Sequence[int] | int] | None = None,
             ergaenzen_quelle: str | None = None,
             pruefen: bool = True) -> dict[str, Any]:
    """Nur-Text-GGUF `ziel` aus `quelle` schreiben (Tensoren mit einem Präfix aus `weglassen` entfallen, Namen nach den Mustern in
    `umbenennen`, erstes passendes gilt; Zahlenlisten nach `auffuellen`, Vorgabe `AUFFUELLEN`, mit 0 auf feste Länge, Listen mit
    einem Schlüsselende aus `skalar` als eine Zahl); liefert die
    Herkunft (Schema `SCHEMA`, geänderte Schlüssel mit Wert vorher und nachher). `ergaenzen`: fehlende Listenschlüssel (Name ->
    ganze Zahlen) mit der Pflichtquelle `ergaenzen_quelle` anlegen, in der Herkunft mit `vorher` None und `quelle`. Uds7ModellFehler, wenn
    das Ziel schon da ist, kein Tensor bleibt, ein Name im Ziel doppelt wäre oder ein zu ergänzender Schlüssel schon da ist."""
    quelle, ziel = Path(quelle), Path(ziel)
    if ziel.exists():
        raise Uds7ModellFehler(f"{ziel}: Ziel vorhanden -- nichts überschrieben")
    kopf = ggml.kopf_aus_gguf(quelle)
    version, kv, tab, ausr = ggml._kopf_teile(kopf)
    regeln = AUFFUELLEN if auffuellen is None else auffuellen
    geaendert: list[dict[str, Any]] = []
    for i, (k, roh, w) in enumerate(kv):
        laenge = next((n for ende, n in regeln.items() if k.endswith(ende)), None)
        if isinstance(w, list) and k.endswith(tuple(skalar)):
            r, z = _skalar(k, roh, w)
            kv[i] = (k, r, z)
            geaendert.append({"schluessel": k, "vorher": list(w), "nachher": z})
        elif laenge is not None and isinstance(w, list) and len(w) < laenge:
            neu_w = [*w, *([0] * (laenge - len(w)))]
            kv[i] = (k, _aufgefuellt(k, roh, w, laenge), neu_w)
            geaendert.append({"schluessel": k, "vorher": list(w), "nachher": neu_w})
    geaendert += _ergaenzt(kv, dict(ergaenzen or {}), ergaenzen_quelle, regeln)
    info = {t["name"]: t for t in ggml.kopf_tabelle(kopf)}
    muster = [(re.compile(m), e) for m, e in umbenennen]
    gewaehlt: list[tuple[str, str, list[int], int, int]] = []
    weg: list[str] = []
    for name, ne, typ, versatz in tab:
        if name.startswith(tuple(weglassen)):
            weg.append(name)
            continue
        neu = name
        for m, e in muster:
            if m.search(name):
                neu = m.sub(e, name)
                break
        gewaehlt.append((name, neu, ne, typ, versatz))
    if not gewaehlt:
        raise Uds7ModellFehler(f"{quelle.name}: nach dem Weglassen von {list(weglassen)} bleiben keine Tensoren")
    namen = [g[1] for g in gewaehlt]
    doppelt = sorted({n for n in namen if namen.count(n) > 1})
    if doppelt:
        raise Uds7ModellFehler(f"{quelle.name}: Name im Ziel doppelt: {doppelt[:3]}")

    def pad(n: int) -> int:
        return (n + ausr - 1) // ausr * ausr

    kopf_neu = bytearray(b"GGUF" + struct.pack("<I", version) + struct.pack("<Q", len(gewaehlt)) + struct.pack("<Q", len(kv)))
    kopf_neu += b"".join(r for _, r, _ in kv)
    lage, eintraege = 0, []
    for name, neu, ne, typ, versatz in gewaehlt:
        n = int(info[name]["bytes"])
        kopf_neu += _eintrag(neu, ne, typ, lage)
        eintraege.append({"quelle": name, "ziel": neu, "dtype": info[name]["dtype"], "form": info[name]["form"], "bytes": n,
                          "versatz_quelle": int(versatz), "versatz_ziel": lage})
        lage += pad(n)
    kopf_neu += b"\0" * ((-len(kopf_neu)) % ausr)
    teil = ziel.with_name(ziel.name + ".teil")
    h_ziel = hashlib.sha256()
    try:
        with open(quelle, "rb") as f, open(teil, "xb") as o:
            o.write(kopf_neu)
            h_ziel.update(kopf_neu)
            for e in eintraege:
                f.seek(len(kopf) + e["versatz_quelle"])
                h, rest = hashlib.sha256(), e["bytes"]
                while rest:
                    b = f.read(min(rest, _STUECK))
                    if not b:
                        raise Uds7ModellFehler(f"{quelle.name}: {e['quelle']} abgeschnitten")
                    h.update(b)
                    h_ziel.update(b)
                    o.write(b)
                    rest -= len(b)
                e["sha256"] = h.hexdigest()
                fuell = b"\0" * (pad(e["bytes"]) - e["bytes"])
                o.write(fuell)
                h_ziel.update(fuell)
        if pruefen:
            _nachlesen(teil, len(kopf_neu), eintraege)
        os.replace(teil, ziel)
    except BaseException:
        teil.unlink(missing_ok=True)
        raise
    return {"schema": SCHEMA,
            "quelle": {"pfad": str(quelle), "bytes": quelle.stat().st_size, "sha256": _sha_datei(quelle)},
            "ziel": {"pfad": str(ziel), "bytes": ziel.stat().st_size, "sha256": h_ziel.hexdigest()},
            "weglassen": list(weglassen), "umbenennen": [list(x) for x in umbenennen], "weggelassen": weg,
            "schluessel": "aus der Quelle, bis auf schluessel_geaendert", "schluessel_geaendert": geaendert,
            "nachgelesen": bool(pruefen), "tensoren": eintraege}


def _nachlesen(pfad: Path, ab: int, eintraege: Sequence[dict[str, Any]]) -> None:
    """Jeden Tensor im geschriebenen Ziel erneut lesen und gegen seine Prüfsumme halten; der Kopf muss dieselbe Tabelle tragen."""
    tabelle = {t["name"]: t for t in ggml.kopf_tabelle(ggml.kopf_aus_gguf(pfad))}
    with open(pfad, "rb") as f:
        for e in eintraege:
            t = tabelle.get(e["ziel"])
            if t is None or int(t["versatz"]) != e["versatz_ziel"] or int(t["bytes"]) != e["bytes"]:
                raise Uds7ModellFehler(f"{pfad.name}: Tabelle weicht ab bei {e['ziel']}")
            f.seek(ab + e["versatz_ziel"])
            h, rest = hashlib.sha256(), e["bytes"]
            while rest:
                b = f.read(min(rest, _STUECK))
                h.update(b)
                rest -= len(b)
            if h.hexdigest() != e["sha256"]:
                raise Uds7ModellFehler(f"{pfad.name}: {e['ziel']} nach dem Schreiben anders als in der Quelle")


__all__ = ["AUFFUELLEN", "SCHEMA", "UMBENENNEN", "WEGLASSEN", "ZU_SKALAR", "nur_text"]
