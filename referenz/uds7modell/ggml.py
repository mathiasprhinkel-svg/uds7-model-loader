"""Rechenweg ggml.

Das UDS7-Modell bleibt die Ablage; gerechnet wird über ggml/llama.cpp (MIT, github.com/ggml-org/llama.cpp, extern, nicht im Modul).
Der native Host `uds7_ggml` (C++, `nativ_ggml`) bindet llama/ggml zur Laufzeit aus einem Ordner, baut aus dem
typgetreuen GGUF-Kopf der Quelle das Modell (`llama_model_init_from_user`) und schreibt jeden Tensor im Rückruf direkt aus den
UDS7-Archiven in die ggml-Puffer -- über die native UDiSCo-Bibliothek (SHA-256 je Chunk und Datei), ohne GGUF-Datei auf der Platte.
Expertentensoren setzt er aus den Mitgliedern `e<jjjj>.<rolle>` der Schichtarchive zusammen (Experte j liegt in der GGUF als j-ter
zusammenhängender Block des Tensors).

Der GGUF-Kopf (Schlüssel mit ihren GGUF-Typen und die Tensortabelle) liegt als Begleitdatei `quelle/gguf_kopf.bin` in
`modell.uds7` (Konverter ab uds7modell 0.9.0) oder, für ältere Modelle, in `ggml-kopf.uds7` (`kopf_ergaenzen`: liest den Kopf aus
der Quelle, deren SHA-256 dem Manifest gleichen muss, und prüft die Tensortabelle gegen das Manifest).

Tokenizer, Chat-Vorlage und Ende-Token kommen wie im eigenen Lader aus `uds7modell.lader` (gleiche Prompt-Token); das Erzeugen
(gierig bei temperature 0, sonst top_k/top_p wie `lader.naechstes`) läuft je Token über den Host.

Python ist Referenz und Steuerung; gerechnet wird nativ. Suchweg des Hosts (keine fest einkompilierten Pfade): Tempo `ggml_host`,
Umgebung `UDS7_GGML_HOST`, dann `_nativ/` im Paket; Ordner von llama.cpp: Tempo `ggml_ordner`, dann Umgebung `UDS7_GGML_LLAMA`.

MTP-Spekulation (Tempo `ggml_mtp` = Ordner eines UDS7-Modells nur mit der NextN-Schicht, etwa `blk.40.*` aus
`convert_hf_to_gguf --mtp`): Kopf und Plan des Stamms werden um diese Schicht ergänzt (`kopf_mit_mtp`, block_count + 1,
nextn_predict_layers), der Host lädt beides in EIN llama_model (load_mtp; Einbettung und Kopf geteilt) und die Bibliothek
`uds7_spec` entwirft über den MTP-Block (common_speculative, draft-mtp). Angenommen wird gierig: jedes Token ist das argmax der
Ziel-Logits an seiner Stelle. Nur bei temperature <= 0; sonst rechnet der Weg ohne Spekulation. Suchweg der Bibliothek: Tempo
`ggml_spec`, Umgebung `UDS7_GGML_SPEC`, dann neben dem Host."""
from __future__ import annotations

import ctypes as c
import io
import json
import os
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import ablage as A
from uds7modell import nativ, quanten
from uds7modell.fehler import Uds7ModellFehler
from uds7modell.quellen import GGUF_KOPF, GGUF_TYPEN, QuellFehler, _Leser

SCHEMA_KOPF = "uds7modell.ggml-kopf/1"
KOPF_BEGLEIT = GGUF_KOPF
KOPF_ARCHIV = "ggml-kopf.uds7"
KOPF_INFO = "ggml_kopf.json"
HOST_NAMEN = {"win32": "uds7_ggml.dll", "darwin": "libuds7_ggml.dylib"}
HOST_SONST = "libuds7_ggml.so"
HOST_FASSUNG = 13
SPEC_NAMEN = {"win32": "uds7_spec.dll", "darwin": "libuds7_spec.dylib"}
SPEC_SONST = "libuds7_spec.so"
SPEC_FASSUNG = 2
#: Entwurfslänge der MTP-Spekulation (Tempo ggml_mtp_n), Vorgabe von llama.cpp (common_params_speculative_draft.n_max)
MTP_N = 3
#: Typen des K/V-Caches (Tempo ggml_kv) als ggml_type
KV_TYPEN = {"f16": 1, "q8_0": 8, "q4_0": 2}
#: Teilungsgröße (n_batch; n_ubatch = min(n_batch, 512)) des Rechenwegs: gemessen am 10.12.2026 (Qwen3.6-35B-A3B UD-Q3_K_S, RTX 5060 Ti
#: 16 GB) passt mit 256 das ganze Modell auf die Karte (94 Token/s gegen 84,6 mit 2048 und zwei RAM-Schichten); 128 rechnet bitgleich zu
#: 256, im A/B gegen Ollama 97,3/98,2 statt 96,5 Token/s bei rund 60 MiB weniger VRAM (ab3a/ab3b). Prefill langer Prompts (> 128 Token)
#: braucht doppelt so viele Teilschritte; gemessen nur mit den kurzen Benchmark-Prompts
BATCH = 128
#: Reserve auf der Karte neben den Tensoren: fest plus Rechenpuffer je Token der Teilung (gemessen: Rechenpuffer 505 MiB bei n_ubatch 512)
RESERVE_FEST_GB = 0.25
RESERVE_JE_UBATCH_GB = 0.001
RESERVE_GB = RESERVE_FEST_GB + 512 * RESERVE_JE_UBATCH_GB


def kv_typ(name: str | None) -> int:
    """ggml_type des K/V-Caches für das Tempo ggml_kv (f16, q8_0, q4_0; None = Vorgabe von llama.cpp, F16)."""
    if not name:
        return -1
    if str(name).lower() not in KV_TYPEN:
        raise Uds7ModellFehler(f"Tempo ggml_kv {name!r}: erlaubt sind {', '.join(KV_TYPEN)}")
    return KV_TYPEN[str(name).lower()]


def reserve_gb(batch: int) -> float:
    """Reserve in GB für eine Teilung `batch` (KV-Cache, Zustände, Rechenpuffer), Grundlage der Auswahl `cpu_moe_waehlen`."""
    return RESERVE_FEST_GB + min(int(batch), 512) * RESERVE_JE_UBATCH_GB


# --- GGUF-Kopf ----------------------------------------------------------------------------------------------------------------------


def kopf_aus_gguf(pfad: Path | str) -> bytes:
    """Rohbytes des GGUF-Kopfs (Magie bis Beginn des Datenteils, ausgerichtet): Schlüssel mit Typen und Tensortabelle."""
    pfad = Path(pfad)
    groesse = pfad.stat().st_size
    with open(pfad, "rb") as f:
        tabelle, ab = _kopf_lesen(f, groesse)
        f.seek(0)
        kopf = f.read(ab)
    if len(kopf) != ab or not tabelle:
        raise QuellFehler(f"{pfad.name}: GGUF-Kopf abgeschnitten")
    return kopf


def _kopf_lesen(f: Any, groesse: int) -> tuple[list[dict[str, Any]], int]:
    le = _Leser(f, groesse)
    if le.lies(4) != b"GGUF":
        raise QuellFehler("kein GGUF-Kopf")
    version = le.zahl("<I")
    if version not in (2, 3):
        raise QuellFehler(f"GGUF-Fassung {version} nicht unterstützt")
    n_t, n_kv = le.zahl("<Q"), le.zahl("<Q")
    if n_t > groesse or n_kv > groesse:
        raise QuellFehler("GGUF-Kopf ungültig")
    md: dict[str, Any] = {}
    for _ in range(n_kv):
        k = le.text()
        md[k] = le.wert(le.zahl("<I"))
    tabelle = []
    for _ in range(n_t):
        name = le.text()
        ne = [le.zahl("<Q") for _ in range(le.zahl("<I"))]
        typ, versatz = le.zahl("<I"), le.zahl("<Q")
        tabelle.append({"name": name, "ne": ne, "typ": int(typ), "versatz": int(versatz)})
    ausrichtung = int(md.get("general.alignment", 32) or 32)
    ab = (f.tell() + ausrichtung - 1) // ausrichtung * ausrichtung
    return tabelle, ab


def kopf_tabelle(kopf: bytes) -> list[dict[str, Any]]:
    """Tensortabelle aus den Kopfbytes: Name, dtype (Name wie im Manifest), Form (äußere Achse zuerst), Bytes, Versatz."""
    tabelle, ab = _kopf_lesen(io.BytesIO(kopf), len(kopf))
    if ab != len(kopf):
        raise QuellFehler(f"GGUF-Kopf: {len(kopf)} Bytes, Datenteil beginnt bei {ab}")
    aus = []
    for t in tabelle:
        dtype = GGUF_TYPEN.get(t["typ"]) or (quanten.BLOECKE[t["typ"]][0] if t["typ"] in quanten.BLOECKE else None)
        if dtype is None:
            raise QuellFehler(f"{t['name']}: ggml-Typ {t['typ']} unbekannt")
        werte = int(np.prod(t["ne"])) if t["ne"] else 1
        n = quanten.bytes_fuer(dtype, werte) if dtype in quanten.NACH_NAME else werte * {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "I16": 2,
                                                                                            "I32": 4, "I64": 8, "F64": 8}[dtype]
        aus.append({"name": t["name"], "dtype": dtype, "form": [int(x) for x in reversed(t["ne"])], "bytes": int(n), "versatz": t["versatz"]})
    return aus


def _soll(m: A.Uds7Modell) -> dict[str, dict[str, Any]]:
    """Was das Manifest je GGUF-Tensor erwartet: dtype, Form, Bytes und Herkunft (Tensorarchiv oder Expertenrolle einer Schicht)."""
    soll: dict[str, dict[str, Any]] = {}
    for e in m.manifest["tensoren"]:
        soll[e["name"]] = {"dtype": e["dtype"], "form": list(e["form"]), "bytes": int(e["bytes"]), "art": "T", "archiv": e["archiv"],
                           "mitglied": e["mitglied"]}
    for s in m.schichten_mit_experten():
        abl = m.ablage(s)
        if abl.roh_bytes is None:
            raise Uds7ModellFehler(f"{m.name}: Schicht {s} ohne GGUF-Blöcke -- der Rechenweg ggml braucht ein Modell aus einer GGUF")
        for i, r in enumerate(A.ROLLEN):
            q = abl.index["quelltensoren"][r]
            soll[q["name"]] = {"dtype": q["dtype"], "form": list(q["form"]), "bytes": abl.roh_bytes[i] * abl.n, "art": "E",
                               "archiv": A.experten_archiv(s), "rolle": r, "n": abl.n, "je": abl.roh_bytes[i]}
    return soll


def tabelle_pruefen(m: A.Uds7Modell, kopf: bytes) -> dict[str, Any]:
    """Jeder Tensor der Kopftabelle steht im Manifest (als Tensor oder Expertenrolle) mit gleichem dtype, gleicher Form und gleichen
    Bytes, und jeder Tensor des Manifests steht in der Kopftabelle. Abweichung = Uds7ModellFehler."""
    soll = _soll(m)
    tab = kopf_tabelle(kopf)
    namen = {t["name"] for t in tab}
    fehlt = sorted(set(soll) - namen)
    for t in tab:
        e = soll.get(t["name"])
        if e is None:
            raise Uds7ModellFehler(f"GGUF-Kopf: Tensor {t['name']} nicht im Manifest")
        if (e["dtype"], list(e["form"]), int(e["bytes"])) != (t["dtype"], t["form"], t["bytes"]):
            raise Uds7ModellFehler(f"GGUF-Kopf: {t['name']} {t['dtype']} {t['form']} {t['bytes']} B, Manifest {e['dtype']} {e['form']} "
                                   f"{e['bytes']} B")
    if fehlt:
        raise Uds7ModellFehler(f"GGUF-Kopf: {len(fehlt)} Tensoren des Manifests fehlen (etwa {fehlt[:3]})")
    return {"tensoren": len(tab), "experten_tensoren": sum(1 for t in tab if soll[t["name"]]["art"] == "E"),
            "tensor_bytes": sum(t["bytes"] for t in tab)}


def kopf_ergaenzen(ordner: Path | str, gguf: Path | str, *, sha_pruefen: bool = True, ziel: Path | str | None = None) -> dict[str, Any]:
    """Für ein Modell ohne `quelle/gguf_kopf.bin`: GGUF-Kopf aus der Quelle lesen und als `ggml-kopf.uds7` ablegen. Die Quelle muss
    nach SHA-256 (und Größe) die im Manifest genannte Datei sein; die Tensortabelle wird gegen das Manifest geprüft, das Archiv
    zurückgelesen. Die übrigen Archive bleiben unverändert."""
    ordner, gguf = Path(ordner), Path(gguf)
    t0 = time.perf_counter()
    with A.Uds7Modell(ordner) as m:
        dateien = (m.manifest.get("quelle") or {}).get("dateien") or {}
        if (m.manifest.get("quelle") or {}).get("art") != "gguf" or len(dateien) != 1:
            raise Uds7ModellFehler(f"{m.name}: keine GGUF-Quelle im Manifest")
        (dname, d), = dateien.items()
        if gguf.stat().st_size != int(d["bytes"]):
            raise Uds7ModellFehler(f"{gguf}: {gguf.stat().st_size} Bytes, Manifest {d['bytes']} ({dname})")
        sha_quelle = A.datei_sha256(gguf) if sha_pruefen else None
        if sha_pruefen and sha_quelle != d["sha256"]:
            raise Uds7ModellFehler(f"{gguf}: SHA-256 weicht vom Manifest ab ({dname})")
        kopf = kopf_aus_gguf(gguf)
        zahlen = tabelle_pruefen(m, kopf)
        info = {"schema": SCHEMA_KOPF, "modell": m.name, "quelle": {"datei": dname, "bytes": int(d["bytes"]), "sha256": d["sha256"],
                                                                     "sha256_geprueft": bool(sha_pruefen)},
                "kopf": {"bytes": len(kopf), "sha256": A.sha(kopf)}, "tabelle": zahlen,
                "erzeugt": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    ziel = Path(ziel) if ziel is not None else ordner / KOPF_ARCHIV
    groesse = nativ.packen({KOPF_BEGLEIT: np.frombuffer(kopf, dtype=np.uint8), KOPF_INFO: A.json_bytes(info)}, ziel)
    with nativ.Archiv(ziel) as a:
        if a.lesen(KOPF_BEGLEIT) != kopf or json.loads(a.lesen(KOPF_INFO).decode("utf-8")) != info:
            ziel.unlink(missing_ok=True)
            raise Uds7ModellFehler(f"{ziel.name}: Rücklesen weicht ab -- entfernt")
    return {**info, "archiv": {"name": ziel.name, "bytes": groesse, "sha256": A.datei_sha256(ziel)},
            "dauer_s": round(time.perf_counter() - t0, 3)}


def kopf_laden(m: A.Uds7Modell, pfad: Path | str | None = None) -> tuple[bytes, dict[str, Any]]:
    """GGUF-Kopf des Modells: Begleitdatei `quelle/gguf_kopf.bin` (SHA-256 gegen das Manifest) oder `ggml-kopf.uds7` (SHA-256 gegen
    dessen Info, Quelle gegen das Manifest); die Tensortabelle wird in beiden Fällen gegen das Manifest geprüft."""
    begleit = (m.manifest.get("begleit") or {}).get(KOPF_BEGLEIT)
    if begleit:
        kopf = m._kern.lesen(begleit["mitglied"])
        if A.sha(kopf) != begleit["sha256"]:
            raise Uds7ModellFehler(f"{m.name}: {KOPF_BEGLEIT} weicht vom Manifest ab (SHA-256)")
        herkunft = {"ort": f"{A.KERN}:{begleit['mitglied']}"}
    else:
        pfad = Path(pfad) if pfad is not None else m.ordner / KOPF_ARCHIV
        if not pfad.is_file():
            raise Uds7ModellFehler(f"{m.name}: kein GGUF-Kopf ({KOPF_BEGLEIT} fehlt im Manifest, {KOPF_ARCHIV} fehlt) -- "
                                   "`uds7modell ggml-kopf <modell> --quelle <gguf>` legt ihn aus der Quelle an")
        with nativ.Archiv(pfad) as a:
            kopf = a.lesen(KOPF_BEGLEIT)
            info = json.loads(a.lesen(KOPF_INFO).decode("utf-8"))
        dateien = (m.manifest.get("quelle") or {}).get("dateien") or {}
        if info.get("schema") != SCHEMA_KOPF or A.sha(kopf) != info["kopf"]["sha256"]:
            raise Uds7ModellFehler(f"{pfad.name}: Kopf weicht von seiner Info ab (SHA-256)")
        if info["quelle"]["sha256"] not in {d.get("sha256") for d in dateien.values()}:
            raise Uds7ModellFehler(f"{pfad.name}: gehört zu einer anderen Quelle als das Manifest")
        herkunft = {"ort": pfad.name, "quelle_sha256_geprueft": info["quelle"].get("sha256_geprueft")}
    return kopf, {**herkunft, "bytes": len(kopf), "sha256": A.sha(kopf), **tabelle_pruefen(m, kopf)}


def plan(m: A.Uds7Modell) -> str:
    """Plan für den Host: je GGUF-Tensor eine Zeile (Tabulator) -- `T name archiv mitglied bytes` bzw. `E name archiv rolle n bytes`."""
    zeilen = []
    for name, e in sorted(_soll(m).items()):
        pfad = str(m.ordner / e["archiv"])
        if e["art"] == "T":
            zeilen.append(f"T\t{name}\t{pfad}\t{e['mitglied']}\t{e['bytes']}")
        else:
            zeilen.append(f"E\t{name}\t{pfad}\t{e['rolle']}\t{e['n']}\t{e['je']}")
    return "\n".join(zeilen) + "\n"


def _kopf_teile(kopf: bytes) -> tuple[int, list[tuple[str, bytes, Any]], list[tuple[str, list[int], int, int]], int]:
    """GGUF-Kopf zerlegen: Fassung, Schlüssel (Name, Rohbytes des ganzen Eintrags, Wert), Tensortabelle (Name, ne, Typ, Versatz),
    Ausrichtung."""
    f = io.BytesIO(kopf)
    le = _Leser(f, len(kopf))
    if le.lies(4) != b"GGUF":
        raise QuellFehler("kein GGUF-Kopf")
    version = le.zahl("<I")
    n_t, n_kv = le.zahl("<Q"), le.zahl("<Q")
    kv = []
    for _ in range(n_kv):
        ab = f.tell()
        k = le.text()
        w = le.wert(le.zahl("<I"))
        kv.append((k, kopf[ab:f.tell()], w))
    tab = []
    for _ in range(n_t):
        name = le.text()
        ne = [le.zahl("<Q") for _ in range(le.zahl("<I"))]
        typ, versatz = le.zahl("<I"), le.zahl("<Q")
        tab.append((name, ne, int(typ), int(versatz)))
    ausr = int({k: w for k, _, w in kv}.get("general.alignment", 32) or 32)
    return int(version), kv, tab, ausr


def kopf_mit_mtp(kopf_stamm: bytes, kopf_mtp: bytes) -> bytes:
    """GGUF-Kopf des Stamms um die NextN-/MTP-Schicht(en) eines MTP-Kopfs ergänzen: block_count und nextn_predict_layers aus dem
    MTP-Kopf, übrige Schlüssel unverändert vom Stamm, Tensortabelle des Stamms unverändert und dahinter die MTP-Tensoren mit
    fortlaufenden Versätzen. Geprüft: gleiche Familie, Breite und Expertenzahl, MTP-Tensoren nur aus den Schichten ab block_count
    des Stamms, keine Namensüberschneidung."""
    v1, kv1, tab1, ausr1 = _kopf_teile(kopf_stamm)
    _, kv2, tab2, ausr2 = _kopf_teile(kopf_mtp)
    w1, w2 = {k: w for k, _, w in kv1}, {k: (r, w) for k, r, w in kv2}
    fam = w1.get("general.architecture")
    if fam != w2.get("general.architecture", (None, None))[1] or ausr1 != ausr2:
        raise Uds7ModellFehler(f"MTP-Kopf: Familie/Ausrichtung {w2.get('general.architecture', (None, None))[1]}/{ausr2} statt {fam}/{ausr1}")
    for k in ("embedding_length", "expert_count", "expert_feed_forward_length"):
        if w1.get(f"{fam}.{k}") != w2.get(f"{fam}.{k}", (None, None))[1]:
            raise Uds7ModellFehler(f"MTP-Kopf: {fam}.{k} weicht vom Stamm ab")
    n1 = int(w1[f"{fam}.block_count"])
    nextn = int(w2.get(f"{fam}.nextn_predict_layers", (None, 0))[1] or 0)
    if nextn < 1 or int(w2[f"{fam}.block_count"][1]) != n1 + nextn or f"{fam}.nextn_predict_layers" in w1:
        raise Uds7ModellFehler(f"MTP-Kopf: block_count {w2[f'{fam}.block_count'][1]}, nextn {nextn} passt nicht zum Stamm ({n1} Schichten)")
    erlaubt = tuple(f"blk.{s}." for s in range(n1, n1 + nextn))
    fremd = [t[0] for t in tab2 if not t[0].startswith(erlaubt)]
    if fremd or {t[0] for t in tab1} & {t[0] for t in tab2}:
        raise Uds7ModellFehler(f"MTP-Kopf: Tensoren außerhalb der NextN-Schicht oder doppelt ({fremd[:3]})")
    kv = [w2[f"{fam}.block_count"][0] if k == f"{fam}.block_count" else r for k, r, _ in kv1]
    kv.append(w2[f"{fam}.nextn_predict_layers"][0])

    def pad(n: int) -> int:
        return (n + ausr1 - 1) // ausr1 * ausr1

    bytes1 = {t["name"]: t["bytes"] for t in kopf_tabelle(kopf_stamm)}
    bytes2 = {t["name"]: t["bytes"] for t in kopf_tabelle(kopf_mtp)}
    pos = max(v + pad(bytes1[n]) for n, _, _, v in tab1)
    aus = bytearray(b"GGUF" + struct.pack("<I", v1) + struct.pack("<Q", len(tab1) + len(tab2)) + struct.pack("<Q", len(kv)))
    aus += b"".join(kv)

    def eintrag(name: str, ne: list[int], typ: int, versatz: int) -> bytes:
        b = name.encode("utf-8")
        return (struct.pack("<Q", len(b)) + b + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne)
                + struct.pack("<I", typ) + struct.pack("<Q", versatz))

    for name, ne, typ, versatz in tab1:
        aus += eintrag(name, ne, typ, versatz)
    for name, ne, typ, _ in tab2:
        aus += eintrag(name, ne, typ, pos)
        pos += pad(bytes2[name])
    aus += b"\0" * ((-len(aus)) % ausr1)
    return bytes(aus)


def experten_schichten(m: A.Uds7Modell) -> dict[int, int]:
    """Bytes der Expertentensoren je Schicht (für die Wahl, wie viele Schichten ihre Experten im RAM halten)."""
    return {s: sum(e["bytes"] for e in _soll_schicht(m, s)) for s in m.schichten_mit_experten()}


def _soll_schicht(m: A.Uds7Modell, s: int) -> list[dict[str, Any]]:
    abl = m.ablage(s)
    return [{"bytes": abl.roh_bytes[i] * abl.n} for i in range(len(A.ROLLEN))]


# --- Host -------------------------------------------------------------------------------------------------------------------------


def host_kandidaten(pfad: str | os.PathLike[str] | None = None) -> list[Path]:
    name = HOST_NAMEN.get(sys.platform, HOST_SONST)
    aus = [Path(w) for w in (pfad, os.environ.get("UDS7_GGML_HOST")) if w]
    aus.append(Path(__file__).resolve().parent / "_nativ" / name)
    return list(dict.fromkeys(aus))


_HOST: dict[str, Any] = {}
_HOST_SPERRE = threading.Lock()


def host(pfad: str | os.PathLike[str] | None = None, llama_ordner: str | os.PathLike[str] | None = None) -> Any:
    """Den Host laden und mit llama.cpp (Ordner) und der UDiSCo-Bibliothek öffnen (einmal je Prozess)."""
    with _HOST_SPERRE:
        if "lib" in _HOST:
            return _HOST["lib"]
        ordner = llama_ordner or os.environ.get("UDS7_GGML_LLAMA")
        if not ordner or not Path(ordner).is_dir():
            raise Uds7ModellFehler("Rechenweg ggml: Ordner von llama.cpp fehlt (Tempo ggml_ordner oder Umgebung UDS7_GGML_LLAMA)")
        gruende = []
        for k in host_kandidaten(pfad):
            if not k.is_file():
                gruende.append(f"{k}: fehlt")
                continue
            try:
                lib = c.CDLL(str(k))
            except OSError as f:
                gruende.append(f"{k}: {f}")
                continue
            break
        else:
            raise Uds7ModellFehler("Host uds7_ggml nicht gefunden: " + "; ".join(gruende))
        P, I64, U64P = c.c_void_p, c.c_int64, c.POINTER(c.c_uint64)
        for name, rueck, args in (("u7g_fehler", c.c_char_p, []), ("u7g_fassung", c.c_int, []), ("u7g_protokoll", None, [c.c_int]),
                                  ("u7g_oeffnen", c.c_int, [c.c_char_p, c.c_char_p]),
                                  ("u7g_karten", c.c_int, [U64P, U64P, c.c_int]),
                                  ("u7g_modell_laden", I64, [P, c.c_uint64, c.c_char_p, c.c_int, c.c_int, c.c_int, P]),
                                  ("u7g_modell_laden_datei", I64, [c.c_char_p, c.c_int, c.c_int, c.c_int]),
                                  ("u7g_ladezeiten", c.c_int, [I64, P, c.c_int]),
                                  ("u7g_gesetzt", I64, [I64, c.c_char_p, c.c_uint64]),
                                  ("u7g_modell_freigeben", None, [I64]),
                                  ("u7g_kontext", I64, [I64, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int]),
                                  ("u7g_n_vocab", c.c_int, [I64]), ("u7g_kontext_freigeben", None, [I64]),
                                  ("u7g_prefill", c.c_int, [I64, P, c.c_int]), ("u7g_schritt", c.c_int, [I64, c.c_int32]),
                                  ("u7g_logits", c.POINTER(c.c_float), [I64]),
                                  ("u7g_modell_laden_ex", I64, [P, c.c_uint64, c.c_char_p, c.c_int, c.c_int, c.c_int, P, c.c_int]),
                                  ("u7g_kontext_ex", I64, [I64, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int]),
                                  ("u7g_llama_modell", P, [I64]), ("u7g_llama_kontext", P, [I64]),
                                  ("u7g_spur_setzen", None, [c.c_int]), ("u7g_spur_lesen", I64, [I64, P, I64]),
                                  ("u7g_spur_leeren", None, [I64]), ("u7g_vokabel_laden", I64, [P, c.c_uint64]),
                                  ("u7g_vokabel_modell", P, [I64]), ("u7g_vokabel_freigeben", None, [I64]),
                                  ("u7g_moe_cache_setzen", None, [I64, I64]), ("u7g_moe_cache_zaehler", c.c_int, [I64, U64P]),
                                  ("u7g_abbild_gepinnt", c.c_int, [I64, U64P]), ("u7g_ring", c.c_int, [I64, U64P]),
                                  ("u7g_leser_zaehler", c.c_int, [I64, U64P])):
            f = getattr(lib, name)
            f.restype, f.argtypes = rueck, args
        if lib.u7g_fassung() != HOST_FASSUNG:
            raise Uds7ModellFehler(f"Host {k}: Fassung {lib.u7g_fassung()} statt {HOST_FASSUNG}")
        lib.u7g_protokoll(int(os.environ.get("UDS7_GGML_PROTOKOLL", "1")))
        udisco = nativ.bibliothek()._uds7modell_pfad
        r = lib.u7g_oeffnen(str(Path(ordner)).encode("utf-8"), str(udisco).encode("utf-8"))
        if r != 0:
            raise Uds7ModellFehler(f"Host uds7_ggml: {lib.u7g_fehler().decode('utf-8', 'replace')} ({r})")
        lib._pfad, lib._llama, lib._udisco = str(k), str(ordner), str(udisco)
        _HOST["lib"] = lib
        return lib


def spek_bibliothek(lib: Any, pfad: str | os.PathLike[str] | None = None) -> Any:
    """Die Bibliothek `uds7_spec` (MTP-Spekulation) laden; ihre Abhängigkeiten (llama-common, llama) kommen aus dem Ordner von
    llama.cpp, den der Host schon geöffnet hat (dieselbe llama-Bibliothek im Prozess)."""
    with _HOST_SPERRE:
        if "spek" in _HOST:
            return _HOST["spek"]
        name = SPEC_NAMEN.get(sys.platform, SPEC_SONST)
        kandidaten = [Path(w) for w in (pfad, os.environ.get("UDS7_GGML_SPEC")) if w] + [Path(lib._pfad).parent / name]
        if sys.platform == "win32":
            os.add_dll_directory(lib._llama)
        gruende = []
        for k in dict.fromkeys(kandidaten):
            if not k.is_file():
                gruende.append(f"{k}: fehlt")
                continue
            try:
                s = c.CDLL(str(k))
            except OSError as f:
                gruende.append(f"{k}: {f}")
                continue
            break
        else:
            raise Uds7ModellFehler("Bibliothek uds7_spec nicht gefunden: " + "; ".join(gruende))
        P, I64 = c.c_void_p, c.c_int64
        for fname, rueck, args in (("u7s_fassung", c.c_int, []), ("u7s_fehler", c.c_char_p, []),
                                   ("u7s_neu", I64, [P, P, c.c_int, c.c_int]), ("u7s_freigeben", None, [I64]),
                                   ("u7s_erzeugen", c.c_int, [I64, P, c.c_int, c.c_int, P, c.c_int, P, c.c_int, P]),
                                   ("u7s_schritte", c.c_int, [I64, P, P, c.c_int]),
                                   ("u7s_modus", c.c_int, [I64, c.c_int, c.c_int]),
                                   ("u7s_neu_ex", I64, [P, P, c.c_int, c.c_int, c.c_int]),
                                   ("u7s_lehrer", c.c_int, [I64, P, c.c_int, P, c.c_int, c.c_int, P, c.c_int, P, P, P, P])):
            f = getattr(s, fname)
            f.restype, f.argtypes = rueck, args
        if s.u7s_fassung() != SPEC_FASSUNG:
            raise Uds7ModellFehler(f"uds7_spec {k}: Fassung {s.u7s_fassung()} statt {SPEC_FASSUNG}")
        s._pfad = str(k)
        _HOST["spek"] = s
        return s


def karten(lib: Any) -> list[tuple[int, int]]:
    frei, ges = (c.c_uint64 * 16)(), (c.c_uint64 * 16)()
    n = lib.u7g_karten(frei, ges, 16)
    return [(int(frei[i]), int(ges[i])) for i in range(max(0, n))]


def cpu_moe_waehlen(m: A.Uds7Modell, kopf_bytes_gesamt: int, frei: int, reserve_gb: float = RESERVE_GB) -> int:
    """Wie viele Schichten (von vorn) ihre Experten im RAM halten, damit Modell und Reserve auf die Karte passen (wie --n-cpu-moe)."""
    je = experten_schichten(m)
    bedarf = kopf_bytes_gesamt + int(reserve_gb * 1e9)
    n = 0
    for s in sorted(je):
        if bedarf <= frei:
            break
        bedarf -= je[s]
        n += 1
    return n


class GgufTokenizer:
    """Tokenizer aus der GGUF-Vokabel über llama.cpp (llama_tokenize, llama_token_to_piece) für Modelle ohne `tokenizer.json`
    (etwa eine Ollama-GGUF ohne Herstellerordner, qwen4 am 11.12.2026). Gleiche Schnittstelle wie `lader.Tokenizer`; Sondertoken
    im Text werden erkannt (wie `add_special_tokens=False` mit erkannten Zusatztoken), beim Dekodieren mit ausgegeben."""

    def __init__(self, lib: Any, kopf: bytes, tokens: Sequence[str]) -> None:
        ll = c.CDLL(os.path.join(lib._llama, "llama.dll" if sys.platform == "win32" else "libllama.so"))
        ll.llama_model_get_vocab.restype = c.c_void_p
        ll.llama_model_get_vocab.argtypes = [c.c_void_p]
        ll.llama_tokenize.restype = c.c_int32
        ll.llama_tokenize.argtypes = [c.c_void_p, c.c_char_p, c.c_int32, c.POINTER(c.c_int32), c.c_int32, c.c_bool, c.c_bool]
        ll.llama_token_to_piece.restype = c.c_int32
        ll.llama_token_to_piece.argtypes = [c.c_void_p, c.c_int32, c.c_char_p, c.c_int32, c.c_int32, c.c_bool]
        self._ll, self._lib = ll, lib
        # eigene Vokabel (vocab_only aus dem GGUF-Kopf, Host-Fassung 7): überdauert das gerechnete Modell
        self._handle = int(lib.u7g_vokabel_laden(c.c_char_p(kopf), len(kopf)))
        if self._handle <= 0:
            raise Uds7ModellFehler(f"GGUF-Tokenizer: {lib.u7g_fehler().decode('utf-8', 'replace')} ({self._handle})")
        self._vocab = ll.llama_model_get_vocab(c.c_void_p(lib.u7g_vokabel_modell(self._handle)))
        if not self._vocab:
            raise Uds7ModellFehler("GGUF-Tokenizer: llama_model_get_vocab liefert keine Vokabel")
        self._ids = {t: i for i, t in enumerate(tokens)}
        self._stuecke: dict[int, bytes] = {}

    def kodieren(self, text: str) -> list[int]:
        roh = text.encode("utf-8")
        n = len(roh) + 16
        while True:
            puffer = (c.c_int32 * n)()
            k = int(self._ll.llama_tokenize(self._vocab, roh, len(roh), puffer, n, False, True))
            if k >= 0:
                return list(puffer[:k])
            n = -k

    def _stueck(self, i: int) -> bytes:
        s = self._stuecke.get(i)
        if s is None:
            puffer = c.create_string_buffer(256)
            k = int(self._ll.llama_token_to_piece(self._vocab, int(i), puffer, 256, 0, True))
            if k < 0:
                puffer = c.create_string_buffer(-k)
                k = int(self._ll.llama_token_to_piece(self._vocab, int(i), puffer, -k, 0, True))
            s = self._stuecke[i] = puffer.raw[:k]
        return s

    def dekodieren(self, ids: Sequence[int]) -> str:
        return b"".join(self._stueck(int(i)) for i in ids).decode("utf-8", "replace")

    def id_von(self, token: str) -> int | None:
        return self._ids.get(token)

    def __del__(self) -> None:
        h, self._handle = getattr(self, "_handle", 0), 0
        if h > 0:
            self._lib.u7g_vokabel_freigeben(h)


def gguf_metadaten(modell: A.Uds7Modell) -> dict[str, Any]:
    """Metadaten der GGUF-Quelle (`quelle/gguf_metadaten.json`), leer ohne GGUF-Quelle."""
    roh = modell.datei("gguf_metadaten.json")
    return dict(json.loads(roh.decode("utf-8")).get("metadaten") or {}) if roh is not None else {}


def mtp_schicht_eigen(md: dict[str, Any], name: str = "") -> int:
    """Erste nextn-/MTP-Schicht eines Modells, das sie selbst trägt (ggml_mtp=eigen, etwa qwen4exp aus Ollama):
    block_count - nextn_predict_layers der GGUF-Metadaten; Fehler, wenn das Modell keine nextn-Schicht hat."""
    arch = md.get("general.architecture")
    n_nextn = int(md.get(f"{arch}.nextn_predict_layers") or 0)
    if not arch or n_nextn < 1 or f"{arch}.block_count" not in md:
        raise Uds7ModellFehler(f"{name}: ggml_mtp=eigen, aber {arch}.nextn_predict_layers oder block_count fehlt (keine nextn-Schicht)")
    return int(md[f"{arch}.block_count"]) - n_nextn


class GgmlModell:
    """Ein über ggml gerechnetes UDS7-Modell mit dem Vertrag von `lader.GeladenesModell` (antworten, tok, tempo, pager, close)."""

    def __init__(self, modell: A.Uds7Modell, lib: Any, handle: int, kontext: int, tok: Any, tempo: dict[str, Any], laden_s: float) -> None:
        from uds7modell import lader

        self.modell, self.lib, self.handle, self.kontext, self.tok, self.tempo, self.laden_s = (modell, lib, handle, kontext, tok, tempo,
                                                                                                laden_s)
        self.ende = lader.stop_ids(modell, tok)
        self.n_vocab = int(lib.u7g_n_vocab(kontext))
        self.pager = _OhnePager()
        self.netz = None
        self._sperre = threading.Lock()
        self.spek: Any = None        # Bibliothek uds7_spec (MTP), gesetzt von laden()
        self.spek_handle = 0
        self.spek_an = True          # False: dieselbe geladene Fassung ohne Spekulation rechnen (Gegenprobe im selben Prozess)

    @property
    def name(self) -> str:
        return self.modell.name

    def moe_cache_zaehler(self) -> dict[str, Any] | None:
        """Zähler des Expertencaches seit Anlegen des Kontexts (Treffer, Fehlgriffe, geladene Bytes, Slots), None ohne Cache; mit
        neunter llama-Patchstelle unter "leser" die Zähler des Lesers und der Host-Suche (C2c, `leser_zaehler_lesen`)."""
        werte = (c.c_uint64 * 9)()
        leser = (c.c_uint64 * 11)()
        with self._sperre:
            r = int(self.lib.u7g_moe_cache_zaehler(self.kontext, werte))
            r_leser = int(self.lib.u7g_leser_zaehler(self.kontext, leser)) if r == 0 else -1
        if r == -2:
            raise Uds7ModellFehler("Expertencache: llama ohne sechste u7g-Patchstelle (llama_moe_cache_get_stats)")
        if r != 0:
            return None
        aus = moe_cache_zaehler_lesen(list(werte))
        if r_leser == 0:
            aus["leser"] = leser_zaehler_lesen(list(leser))
        return aus

    def erzeugen_spek(self, ids: Sequence[int], grenze: int) -> dict[str, Any]:
        """Gieriger Lauf mit MTP-Spekulation in der Bibliothek: Ausgabetoken (vor dem ersten Ende-Token), Zeiten, Entwurfszahlen."""
        arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int32))
        ende = np.ascontiguousarray(np.asarray(sorted(self.ende), dtype=np.int32))
        aus = np.zeros(max(1, grenze), dtype=np.int32)
        werte = (c.c_double * 6)()
        n = int(self.spek.u7s_erzeugen(self.spek_handle, arr.ctypes.data, len(arr), int(grenze), ende.ctypes.data, len(ende),
                                       aus.ctypes.data, len(aus), werte))
        if n < 0:
            raise Uds7ModellFehler(f"MTP-Spekulation: {self.spek.u7s_fehler().decode('utf-8', 'replace')} ({n})")
        k = int(werte[4])
        annahme, entwurf = np.zeros(max(1, k), dtype=np.int32), np.zeros(max(1, k), dtype=np.int32)
        self.spek.u7s_schritte(self.spek_handle, annahme.ctypes.data, entwurf.ctypes.data, k)
        return {"ids": [int(t) for t in aus[:n]], "prompt_s": float(werte[0]), "erzeugen_s": float(werte[1]),
                "entworfen": int(werte[2]), "angenommen": int(werte[3]), "pruefschritte": k,
                "annahme_je_schritt": [int(x) for x in annahme[:k]], "entwurf_je_schritt": [int(x) for x in entwurf[:k]]}

    def spur(self, leeren: bool = True) -> list[dict[str, Any]]:
        """Routing-Spur seit dem letzten Leeren (Tempo ggml_spur): je Rechenschritt und Schicht {schicht, ids [n_token, n_used]}."""
        n = int(self.lib.u7g_spur_lesen(self.kontext, None, 0))
        roh = np.zeros(max(1, n), dtype=np.int32)
        self.lib.u7g_spur_lesen(self.kontext, roh.ctypes.data, n)
        if leeren:
            self.lib.u7g_spur_leeren(self.kontext)
        aus, i = [], 0
        while i < n:
            s, nt, nu = (int(x) for x in roh[i:i + 3])
            aus.append({"schicht": s, "ids": roh[i + 3:i + 3 + nt * nu].reshape(nt, nu).copy()})
            i += 3 + nt * nu
        return aus

    def lehrer(self, prompt: Sequence[int], toks: Sequence[int], breite: int, muster: Sequence[int]) -> dict[str, Any]:
        """Lehrerlauf mit fester Stapelbreite (u7s_lehrer): je Stelle argmax, log p(Token) und FNV-1a-64 der Logits."""
        a = np.ascontiguousarray(np.asarray(prompt, dtype=np.int32))
        t = np.ascontiguousarray(np.asarray(toks, dtype=np.int32))
        mu = np.ascontiguousarray(np.asarray(muster, dtype=np.int32))
        arg, lp, hs = np.zeros(len(t), dtype=np.int32), np.zeros(len(t), dtype=np.float64), np.zeros(len(t), dtype=np.uint64)
        werte = (c.c_double * 2)()
        r = int(self.spek.u7s_lehrer(self.spek_handle, a.ctypes.data, len(a), t.ctypes.data, len(t), int(breite), mu.ctypes.data,
                                     len(mu), arg.ctypes.data, lp.ctypes.data, hs.ctypes.data, werte))
        if r < 0:
            raise Uds7ModellFehler(f"MTP-Lehrerlauf: {self.spek.u7s_fehler().decode('utf-8', 'replace')} ({r})")
        return {"argmax": arg, "logp": lp, "hash": hs, "s": float(werte[0]), "schritte": int(werte[1])}

    def modus(self, breite: int, bezug: bool) -> None:
        """Stapelform der Spekulation: breite 0 frei, sonst feste Zeilenzahl; bezug = Bezugslauf R_breite ohne Entwürfe."""
        r = int(self.spek.u7s_modus(self.spek_handle, int(breite), int(bool(bezug))))
        if r < 0:
            raise Uds7ModellFehler(f"MTP-Modus: {self.spek.u7s_fehler().decode('utf-8', 'replace')} ({r})")

    def _fehler(self, was: str, r: int) -> Uds7ModellFehler:
        return Uds7ModellFehler(f"ggml {was}: {self.lib.u7g_fehler().decode('utf-8', 'replace')} ({r})")

    def logits(self) -> np.ndarray:
        """Logits der letzten Stelle als Kopie (float32, n_vocab)."""
        return np.ctypeslib.as_array(self.lib.u7g_logits(self.kontext), shape=(self.n_vocab,)).copy()

    def prefill(self, ids: Sequence[int]) -> int:
        arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int32))
        r = int(self.lib.u7g_prefill(self.kontext, arr.ctypes.data, len(arr)))
        if r < 0:
            raise self._fehler("prefill", r)
        return r

    def schritt(self, t: int) -> int:
        r = int(self.lib.u7g_schritt(self.kontext, int(t)))
        if r < 0:
            raise self._fehler("schritt", r)
        return r

    def erzeugen(self, ids: Sequence[int], *, optionen: dict[str, Any], teilstueck: Callable[[str], None] | None = None,
                 logit_schritte: int = 0) -> dict[str, Any]:
        """Wie `lader.erzeugen`: Prefill einmal, dann je Token ein Schritt; gierig bei temperature <= 0 (argmax im Host), sonst
        Ziehung wie `lader.naechstes` auf den Logits. `logit_schritte`: Logits der ersten k Schritte mitliefern (Gegenprobe)."""
        import torch

        from uds7modell import lader

        num_ctx = int(optionen.get("num_ctx") or lader.NUM_CTX_VORGABE)
        if num_ctx > int(self.tempo["n_ctx"]):
            raise Uds7ModellFehler(f"num_ctx {num_ctx} größer als der Kontext des Hosts ({self.tempo['n_ctx']}; Tempo ggml_ctx)")
        num_predict = int(optionen["num_predict"]) if optionen.get("num_predict") is not None else lader.NUM_PREDICT_VORGABE
        if len(ids) >= num_ctx:
            raise Uds7ModellFehler(f"Prompt hat {len(ids)} Token, num_ctx ist {num_ctx} -- nicht gekürzt")
        grenze = num_ctx - len(ids) if num_predict <= 0 else min(num_predict, num_ctx - len(ids))
        stopps = [s for s in (optionen.get("stop") or []) if isinstance(s, str) and s]
        gierig = float(optionen.get("temperature", 0.8)) <= 0
        if gierig and self.spek_handle and self.spek_an and not logit_schritte:
            t0 = time.perf_counter()
            sp = self.erzeugen_spek(ids, grenze)
            dauer = time.perf_counter() - t0
            aus = sp["ids"]
            text, grund = self.tok.dekodieren(aus), ("length" if len(aus) >= grenze else "stop")
            treffer = [text.find(s) for s in stopps if s in text]
            if treffer:
                text, grund = text[:min(treffer)], "stop"
            if teilstueck is not None and text:
                teilstueck(text)
            erzeugt_s = sp["erzeugen_s"]
            return {"text": text, "ids": aus, "tokens_prompt": len(ids), "tokens_antwort": len(aus), "fertig_grund": grund,
                    "prompt_s": round(sp["prompt_s"], 4), "erzeugen_s": round(erzeugt_s, 4), "dauer_s": round(dauer, 4),
                    "prefill_token_je_s": round((len(ids) - 1) / sp["prompt_s"], 3) if sp["prompt_s"] > 0 else None,
                    "token_je_s": round(len(aus) / erzeugt_s, 3) if aus and erzeugt_s > 0 else 0.0,
                    "mtp": {k: sp[k] for k in ("entworfen", "angenommen", "pruefschritte", "annahme_je_schritt", "entwurf_je_schritt")}
                    | {"annahmequote": round(sp["angenommen"] / sp["entworfen"], 4) if sp["entworfen"] else None,
                       "token_je_pruefschritt": round(len(aus) / sp["pruefschritte"], 4) if sp["pruefschritte"] else None}}
        gen = torch.Generator()
        gen.manual_seed(int(optionen["seed"]) if optionen.get("seed") is not None else int.from_bytes(os.urandom(8), "little") >> 1)
        gesammelt: list[np.ndarray] = []

        def waehlen(argmax: int) -> int:
            if logit_schritte and len(gesammelt) < logit_schritte or not gierig:
                z = self.logits()
                if len(gesammelt) < logit_schritte:
                    gesammelt.append(z)
                if not gierig:
                    return lader.naechstes(torch.from_numpy(z), optionen, gen)
            return argmax

        t0 = time.perf_counter()
        nxt = waehlen(self.prefill(ids))
        t_prompt = time.perf_counter() - t0
        aus: list[int] = []
        text, gemeldet, grund = "", 0, "length"
        while len(aus) < grenze:
            t = nxt
            if t in self.ende:
                grund = "stop"
                break
            aus.append(t)
            text = self.tok.dekodieren(aus)
            treffer = [text.find(s) for s in stopps if s in text]
            if treffer:
                text, grund = text[:min(treffer)], "stop"
                break
            if teilstueck is not None and not text.endswith("�") and len(text) > gemeldet:
                teilstueck(text[gemeldet:])
                gemeldet = len(text)
            if len(aus) >= grenze:
                break
            nxt = waehlen(self.schritt(t))
        if teilstueck is not None and len(text) > gemeldet:
            teilstueck(text[gemeldet:])
        dauer = time.perf_counter() - t0
        erzeugt_s = dauer - t_prompt
        erg = {"text": text, "ids": aus, "tokens_prompt": len(ids), "tokens_antwort": len(aus), "fertig_grund": grund,
               "prompt_s": round(t_prompt, 4), "erzeugen_s": round(erzeugt_s, 4), "dauer_s": round(dauer, 4),
               "prefill_token_je_s": round(len(ids) / t_prompt, 3) if t_prompt > 0 else None,
               "token_je_s": round(len(aus) / erzeugt_s, 3) if aus and erzeugt_s > 0 else 0.0}
        if logit_schritte:
            erg["logits"] = np.stack(gesammelt) if gesammelt else np.zeros((0, self.n_vocab), dtype=np.float32)
        return erg

    def antworten(self, nachrichten: Sequence[dict[str, Any]], *, optionen: dict[str, Any] | None = None,
                  teilstueck: Callable[[str], None] | None = None) -> dict[str, Any]:
        from uds7modell import lader

        optionen = dict(optionen or {})
        unbekannt = sorted(k for k in optionen if k not in lader.OPTIONEN)
        prompt, info = lader.prompt_bauen(self.modell, nachrichten, optionen)
        ids = self.tok.kodieren(prompt)
        with self._sperre:
            erg = self.erzeugen(ids, optionen=optionen, teilstueck=teilstueck)
        erg.pop("ids", None)
        leer = {k: 0 for k in ("experten_gelesen", "karte_geladen", "bytes_gepackt", "bytes_entpackt", "bytes_karte")}
        pager = {"antwort": dict(leer), "prefill": dict(leer), "erzeugen": dict(leer), "je_token": dict(leer), "gesamt": self.pager.info()}
        return {**erg, "modell": self.name, "prompt": info, "optionen_ignoriert": unbekannt, "pager": pager,
                "laden_s": round(self.laden_s, 3)}

    def close(self) -> None:
        if self.spek_handle:
            self.spek.u7s_freigeben(self.spek_handle)
            self.spek_handle = 0
        if self.kontext:
            self.lib.u7g_kontext_freigeben(self.kontext)
            self.kontext = 0
        if self.handle:
            self.lib.u7g_modell_freigeben(self.handle)
            self.handle = 0
        self.modell.close()


class _OhnePager:
    """Der Rechenweg ggml hält alle Tensoren in den ggml-Puffern (Karte bzw. RAM für ausgelagerte Expertenschichten); kein Pager."""

    def info(self) -> dict[str, Any]:
        return {"rechenweg": "ggml", "pager": None}

    def schnappschuss(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        pass


def ram_probe(wann: str) -> dict[str, Any]:
    """RAM des eigenen Prozesses (MiB) für die Phasen des Ladens: Arbeitssatz, privat (Commit), dazu die Spitzen seit Prozessstart
    (Windows: peak_wset, peak_pagefile = Spitze privat). Ohne psutil nur die Phase."""
    try:
        import psutil
    except ImportError:
        return {"wann": wann}
    i = psutil.Process().memory_info()
    mib = lambda b: round(b / 2**20) if b is not None else None
    return {"wann": wann, "wset_mib": mib(i.rss), "privat_mib": mib(getattr(i, "private", None)),
            "wset_spitze_mib": mib(getattr(i, "peak_wset", None)), "privat_spitze_mib": mib(getattr(i, "peak_pagefile", None))}


#: Expertencache der Karte (Host ab Fassung 10, upstream llama_moe_cache): Reserve in MiB für K/V, Rechenpuffer und MTP-Kontext,
#: wenn die Cachegröße dem freien Kartenspeicher folgt (ggml_moe_cache "frei")
MOE_CACHE_RESERVE_MIB = 2048


def moe_cache_vorgabe(tempo: dict[str, Any]) -> tuple[int, int]:
    """(mib, reserve_mib) für `u7g_moe_cache_setzen` aus der Vorgabe: None/0 aus, "frei" (oder -1) nach freiem Kartenspeicher,
    sonst feste Größe in MiB."""
    w = tempo.get("ggml_moe_cache")
    reserve = tempo.get("ggml_moe_cache_reserve_mib")
    reserve = MOE_CACHE_RESERVE_MIB if reserve is None else int(reserve)
    if reserve < 0:
        raise Uds7ModellFehler(f"ggml_moe_cache_reserve_mib {reserve}: nicht negativ")
    if w is None or w is False or w == 0:
        return 0, reserve
    if w == "frei" or w == -1:
        return -1, reserve
    if isinstance(w, bool) or not isinstance(w, int) or w < 0:
        raise Uds7ModellFehler(f"ggml_moe_cache {w!r}: None, \"frei\" oder MiB > 0")
    return int(w), reserve


def schichten_mit_exps(namen: Iterable[str]) -> list[int]:
    """Schichten mit Expertentensoren (blk.<s>.ffn_*_exps) aus den GGUF-Tensornamen -- gleich, ob die Experten im Manifest als
    Tensoren (GGUF-Modelle wie qwen4) oder als Expertenablage je Schicht liegen."""
    return sorted({int(n.split(".")[1]) for n in namen if n.startswith("blk.") and n.endswith("_exps.weight")})


def moe_cache_ram_schichten(schichten: Sequence[int], mtp_schicht: int | None) -> int:
    """n_cpu_moe für den Expertencache: alle Schichten bis zur letzten Stammschicht (ohne MTP-Schicht) halten ihre Experten im
    gepinnten RAM, die Karte rechnet sie aus ihrem Cache (keine Experten auf der CPU)."""
    stamm = [int(s) for s in schichten if mtp_schicht is None or int(s) != int(mtp_schicht)]
    if not stamm:
        raise Uds7ModellFehler("Expertencache: Modell ohne Expertenschichten")
    return max(stamm) + 1


#: Woher die Karte die Fehlgriffe des Expertencaches liest (C2, Host ab Fassung 11): "abbild" = Datei-Abbild des Archivs, an Ort und
#: Stelle gepinnt (Schalter Bit 5; verlangt roh abgelegte Expertentensoren), "gepinnt" = Kopie in den gepinnten Host-Puffer der
#: Karte (C1, Schalter Bit 4). None: "gepinnt" -- C2a (abbild) ist verworfen (Fenster 23, 11.12.2026: Arbeitssatz 20,4 GB > Ollama 9,86 GB,
#: cudaHostRegister sperrt die Seiten resident) und bleibt nur ausdrücklich wählbar, bis ein Weg das RAM-Gate besteht.
#: "ring" / "ring_direkt" (C2b, Host ab Fassung 12, Schalter Bit 6 / Bit 6+7): Abbild der ganzen Archivdatei, nicht gepinnt, als Mapping
#: bei llama angemeldet (Patchstelle 8); der Leser des Expertencaches liest Fehlgriffe in seinen Ring gepinnter Plätze, gepuffert
#: (Dateicache des Systems) oder mit Direct I/O; verlangt roh abgelegte Expertentensoren wie "abbild"
MOE_QUELLEN = ("abbild", "gepinnt", "ring", "ring_direkt")
MOE_SCHALTER = {"abbild": 32, "gepinnt": 16, "ring": 64, "ring_direkt": 64 | 128}
ABLAGE_ROH = "roh_zusammenhaengend"


def moe_quelle(wahl: Any, eintraege: Iterable[dict[str, Any]], ram_schichten: int) -> tuple[str, list[str]]:
    """(Quelle, Expertentensoren der RAM-Schichten, die nicht roh liegen) aus der Vorgabe und den Manifesteinträgen. "abbild" mit
    gepackten Expertentensoren ist ein Fehler (kein stiller Rückfall)."""
    if wahl is not None and wahl not in MOE_QUELLEN:
        raise Uds7ModellFehler(f"ggml_moe_quelle {wahl!r}: None, {' oder '.join(MOE_QUELLEN)}")
    exps = [e for e in eintraege if str(e.get("name", "")).startswith("blk.") and str(e["name"]).endswith("_exps.weight")
            and int(str(e["name"]).split(".")[1]) < int(ram_schichten)]
    gepackt = sorted(str(e["name"]) for e in exps if (e.get("ablage") or {}).get("art") != ABLAGE_ROH)
    if wahl is None:
        return "gepinnt", gepackt
    if wahl != "gepinnt" and (gepackt or not exps):
        raise Uds7ModellFehler(f"ggml_moe_quelle {wahl}: {len(gepackt)} Expertentensoren nicht roh abgelegt"
                               f"{' (' + gepackt[0] + ' …)' if gepackt else ' (keine Expertentensoren)'} -- neu konvertieren")
    return str(wahl), gepackt


def moe_cache_zaehler_lesen(werte: Sequence[int]) -> dict[str, Any]:
    """Die neun Zähler von `u7g_moe_cache_zaehler` als Wörterbuch mit Trefferquote."""
    w = [int(x) for x in werte]

    def teil(t: int, f: int, b: int) -> dict[str, Any]:
        return {"treffer": t, "fehlgriffe": f, "bytes_geladen": b, "quote": round(t / (t + f), 6) if t + f else None}

    return {"klein": teil(w[0], w[1], w[2]), "gross": teil(w[3], w[4], w[5]), "slots": w[6], "bytes_host_experten": w[7],
            "cache_bytes": w[8]}


def leser_zaehler_lesen(werte: Sequence[int]) -> dict[str, Any]:
    """Die elf Zähler von `u7g_leser_zaehler` (C2c): Leser des Expertencaches und Host-Suche, Zeiten in ms."""
    w = [int(x) for x in werte]
    return {"aufrufe": w[0], "stuecke": w[1], "bytes_gelesen": w[2], "warten_lesen_ms": round(w[3] / 1e6, 3),
            "warten_platz_ms": round(w[4] / 1e6, 3), "upload_ms": round(w[5] / 1e6, 3), "host_suchen": w[6],
            "host_suche_ms": round(w[7] / 1e6, 3), "faeden": w[8], "plaetze": w[9], "stueck_bytes": w[10]}


def laden(ordner: Path | str, *, geraet: Any = "cpu", tempo: dict[str, Any]) -> GgmlModell:
    """Modell über den Host laden: Kopf (geprüft), Plan, Tensoren aus UDS7 direkt in die ggml-Puffer, Kontext."""
    from uds7modell import lader

    t0 = time.perf_counter()
    ram_phasen = [ram_probe("vor_laden")]
    geraet = str(geraet)
    if not geraet.startswith("cuda"):
        raise Uds7ModellFehler(f"Rechenweg ggml: Gerät {geraet} -- unterstützt ist eine CUDA-Karte (cuda oder cuda:N)")
    karte = int(geraet.split(":")[1]) if ":" in geraet else 0
    lib = host(tempo.get("ggml_host"), tempo.get("ggml_ordner"))
    modell = A.Uds7Modell(ordner)
    handle = kontext = spek_handle = 0
    mtp = mtp_info = spek = None
    n_mtp = int(tempo.get("ggml_mtp_n") or MTP_N)
    schalter = 0
    try:
        kopf, kopf_info = kopf_laden(modell, tempo.get("ggml_kopf"))
        p = plan(modell)
        soll = set(_soll(modell))
        if str(tempo.get("ggml_mtp") or "") == "eigen":
            # nextn-Schicht im Modell selbst (etwa qwen4exp aus Ollama): kein zweites Modell, nur load_mtp und die Spekulation
            mtp_schicht = mtp_schicht_eigen(gguf_metadaten(modell), modell.name)
            schalter = 1 | ((2 | (mtp_schicht << 8)) if tempo.get("ggml_mtp_ram") else 0)
            mtp_info = {"ordner": "im Modell", "schicht": mtp_schicht, "n_max": n_mtp, "experten_im_ram": bool(tempo.get("ggml_mtp_ram")),
                        "tensor_bytes": 0}   # schon in kopf_info.tensor_bytes enthalten
            spek = spek_bibliothek(lib, tempo.get("ggml_spec"))
        elif tempo.get("ggml_mtp"):
            mtp = A.Uds7Modell(tempo["ggml_mtp"])
            kopf_mtp, mtp_info = kopf_laden(mtp)
            kopf = kopf_mit_mtp(kopf, kopf_mtp)
            p += plan(mtp)
            soll |= set(_soll(mtp))
            mtp_schicht = min(int(n.split(".")[1]) for n in _soll(mtp) if n.startswith("blk."))
            schalter = 1 | ((2 | (mtp_schicht << 8)) if tempo.get("ggml_mtp_ram") else 0)
            mtp_info = {**mtp_info, "ordner": str(mtp.ordner), "schicht": mtp_schicht, "n_max": n_mtp,
                        "experten_im_ram": bool(tempo.get("ggml_mtp_ram")), "kopf_gesamt_bytes": len(kopf), "kopf_gesamt_sha256": A.sha(kopf)}
            spek = spek_bibliothek(lib, tempo.get("ggml_spec"))
        k = karten(lib)
        if karte >= len(k):
            raise Uds7ModellFehler(f"Rechenweg ggml: Karte {karte} nicht vorhanden (ggml sieht {len(k)} GPU)")
        cache_mib, cache_reserve = moe_cache_vorgabe(tempo)
        cpu_moe = tempo.get("ggml_cpu_moe")
        quelle = None
        if cache_mib:   # Fassung 10: Experten aller Stammschichten gepinnt im RAM, die Karte rechnet sie aus ihrem Cache
            if cpu_moe is None:
                cpu_moe = moe_cache_ram_schichten(schichten_mit_exps(soll), mtp_info["schicht"] if mtp_info else None)
            # Fassung 11 (C2): Fehlgriffe direkt aus dem an Ort und Stelle gepinnten Datei-Abbild (Bit 5) oder wie C1 (Bit 4)
            quelle, _ = moe_quelle(tempo.get("ggml_moe_quelle"), modell.manifest["tensoren"], int(cpu_moe))
            schalter |= MOE_SCHALTER[quelle]
        if cpu_moe is None:
            mtp_bytes = int(mtp_info["tensor_bytes"]) if mtp_info and not tempo.get("ggml_mtp_ram") else 0
            cpu_moe = cpu_moe_waehlen(modell, int(kopf_info["tensor_bytes"]) + mtp_bytes, k[karte][0],
                                      float(tempo.get("ggml_reserve_gb") or reserve_gb(int(tempo.get("ggml_batch") or BATCH))))
        if tempo.get("ggml_abbild") is False:   # Fassung 9, Bit 3: roh abgelegte Tensoren trotzdem kopieren (Vergleich)
            schalter |= 8
        zeiten = (c.c_double * 4)()
        t1 = time.perf_counter()
        handle = int(lib.u7g_modell_laden_ex(c.c_char_p(kopf), len(kopf), p.encode("utf-8"), int(cpu_moe), karte,
                                             int(tempo.get("lese_faeden") or 8), zeiten, schalter))
        if mtp is not None:
            mtp.close()
            mtp = None
        if handle < 0:
            raise Uds7ModellFehler(f"ggml laden: {lib.u7g_fehler().decode('utf-8', 'replace')} ({handle})")
        lade_s = time.perf_counter() - t1
        ram_phasen.append(ram_probe("nach_modell"))
        gepinnt = (c.c_uint64 * 3)()
        lib.u7g_abbild_gepinnt(handle, gepinnt)
        ring = (c.c_uint64 * 3)()
        lib.u7g_ring(handle, ring)
        lz = (c.c_double * 9)()
        n_lz = int(lib.u7g_ladezeiten(handle, lz, 9))
        n = int(lib.u7g_gesetzt(handle, None, 0))
        puffer = c.create_string_buffer(n + 1)
        lib.u7g_gesetzt(handle, puffer, n + 1)
        gesetzt = [z for z in puffer.value.decode("utf-8").split("\n") if z]
        n_ctx = int(tempo.get("ggml_ctx") or lader.NUM_CTX_VORGABE)
        n_rs, n_out = (n_mtp, 1 + n_mtp) if spek is not None else (0, 0)
        lib.u7g_spur_setzen(1 if tempo.get("ggml_spur") else 0)
        lib.u7g_moe_cache_setzen(cache_mib, cache_reserve)
        kontext = int(lib.u7g_kontext_ex(handle, n_ctx, int(tempo.get("ggml_batch") or BATCH), int(tempo.get("ggml_faeden") or 0),
                                         int(tempo.get("ggml_flash", -1)), kv_typ(tempo.get("ggml_kv")), n_rs, n_out, n_out))
        ram_phasen.append(ram_probe("nach_kontext"))
        lib.u7g_moe_cache_setzen(0, cache_reserve)   # nur dieser Kontext; der MTP-Kontext und spätere bleiben ohne Cache
        if kontext < 0:
            raise Uds7ModellFehler(f"ggml Kontext: {lib.u7g_fehler().decode('utf-8', 'replace')} ({kontext})")
        if spek is not None:
            spek_handle = int(spek.u7s_neu_ex(lib.u7g_llama_modell(handle), lib.u7g_llama_kontext(kontext), n_mtp,
                                              int(tempo.get("ggml_faeden") or 0), int(tempo.get("ggml_spec_typen") or 1)))
            if spek_handle <= 0:
                raise Uds7ModellFehler(f"MTP-Spekulation: {spek.u7s_fehler().decode('utf-8', 'replace')} ({spek_handle})")
            breite = int(tempo.get("ggml_mtp_breite") or 0)
            if breite or tempo.get("ggml_mtp_bezug"):
                rm = int(spek.u7s_modus(spek_handle, breite, int(bool(tempo.get("ggml_mtp_bezug")))))
                if rm < 0:
                    raise Uds7ModellFehler(f"MTP-Modus: {spek.u7s_fehler().decode('utf-8', 'replace')} ({rm})")
        if modell.datei("tokenizer.json") is None and gguf_metadaten(modell).get("tokenizer.ggml.tokens"):
            tok = GgufTokenizer(lib, kopf, gguf_metadaten(modell)["tokenizer.ggml.tokens"])
        else:
            tok = lader.Tokenizer(modell)
    except BaseException:
        if spek_handle > 0:
            spek.u7s_freigeben(spek_handle)
        if mtp is not None:
            mtp.close()
        if kontext > 0:
            lib.u7g_kontext_freigeben(kontext)
        if handle > 0:
            lib.u7g_modell_freigeben(handle)
        modell.close()
        raise
    stand = {"vorgabe": tempo, "rechenweg": "ggml", "geraet": geraet, "n_ctx": n_ctx, "cpu_moe": int(cpu_moe), "karte_frei_vorher": k[karte][0],
             "kopf": kopf_info, "host": {"bibliothek": lib._pfad, "llama": lib._llama, "udisco": lib._udisco}, "ram_phasen": ram_phasen,
             "geladen": {"tensoren": int(zeiten[3]), "bytes": int(zeiten[2]), "lese_s": round(zeiten[0], 3), "setz_s": round(zeiten[1], 3),
                         "lese_dicht_s": round(lz[0], 3), "lese_experten_s": round(lz[1], 3), "bytes_dicht": int(lz[2]),
                         "bytes_experten": int(lz[3]), "bytes_direkt_host": int(lz[6]) if n_lz >= 8 else None,
                         "bytes_stueckweise_karte": int(lz[7]) if n_lz >= 8 else None,
                         "bytes_datei_abbild": int(lz[8]) if n_lz >= 9 else None, "s": round(lade_s, 3),
                         "gesetzt_namen": len(gesetzt), "nicht_gerechnet": sorted(soll - set(gesetzt))},
             "bibliothek": nativ.info()["bibliothek"], "mtp": mtp_info and {**mtp_info, "spec": spek._pfad},
             "moe_cache": {"vorgabe_mib": cache_mib, "reserve_mib": cache_reserve, "quelle": quelle,
                           "experten_gepinnt": bool(schalter & 16), "experten_abbild": bool(schalter & 32),
                           "abbild_gepinnt_bytes": int(gepinnt[0]), "abbild_gepinnt_tensoren": int(gepinnt[1]),
                           "abbild_gepinnt_adresse": int(gepinnt[2]), "ring": bool(schalter & 64),
                           "ring_direkt": bool(schalter & 128), "ring_bytes": int(ring[0]), "ring_tensoren": int(ring[1]),
                           "ring_archive": int(ring[2])}}
    gm = GgmlModell(modell, lib, handle, kontext, tok, stand, time.perf_counter() - t0)
    gm.spek, gm.spek_handle = spek, spek_handle
    return gm


__all__ = [
    "ABLAGE_ROH",
    "BATCH",
    "KOPF_ARCHIV",
    "KOPF_BEGLEIT",
    "MOE_CACHE_RESERVE_MIB",
    "MOE_QUELLEN",
    "MOE_SCHALTER",
    "RESERVE_GB",
    "SCHEMA_KOPF",
    "GgmlModell",
    "GgufTokenizer",
    "cpu_moe_waehlen",
    "gguf_metadaten",
    "host",
    "kopf_aus_gguf",
    "kopf_ergaenzen",
    "kopf_laden",
    "kopf_tabelle",
    "kv_typ",
    "laden",
    "leser_zaehler_lesen",
    "moe_cache_ram_schichten",
    "moe_cache_vorgabe",
    "moe_cache_zaehler_lesen",
    "moe_quelle",
    "mtp_schicht_eigen",
    "plan",
    "ram_probe",
    "reserve_gb",
    "schichten_mit_exps",
    "tabelle_pruefen",
]
