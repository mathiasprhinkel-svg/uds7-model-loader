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
Umgebung `UDS7_GGML_HOST`, der Ordner von llama.cpp (fertiges Bibliothekspaket), dann `_nativ/` im Paket; Ordner von llama.cpp: Tempo
`ggml_ordner`, dann Umgebung `UDS7_GGML_LLAMA`.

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
import re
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
from uds7modell.fehler import IntegrityError, Uds7ModellFehler
from uds7modell.quellen import GGUF_KOPF, GGUF_TYPEN, QuellFehler, _Leser

SCHEMA_KOPF = "uds7modell.ggml-kopf/1"
KOPF_BEGLEIT = GGUF_KOPF
KOPF_ARCHIV = "ggml-kopf.uds7"
KOPF_INFO = "ggml_kopf.json"
HOST_NAMEN = {"win32": "uds7_ggml.dll", "darwin": "libuds7_ggml.dylib"}
HOST_SONST = "libuds7_ggml.so"
HOST_FASSUNG = 19
#: erste Host-Fassung mit Plan-Zeile S (Tensor aus Teilarchiven, Repository 0.2); bis dahin lehnt `plan` ein geteiltes Modell ab
HOST_FASSUNG_TEILE = 16
#: erste Host-Fassung mit Plan-Zeile V (BF16-Quelle aus Teilarchiven, nativ umgeformt; „alles muss nativ sein
#: auch bei den bf16“)
HOST_FASSUNG_TEILE_UMGEFORMT = 18
SPEC_NAMEN = {"win32": "uds7_spec.dll", "darwin": "libuds7_spec.dylib"}
SPEC_SONST = "libuds7_spec.so"
SPEC_FASSUNG = 2
#: Entwurfslänge der MTP-Spekulation (Tempo ggml_mtp_n), Vorgabe von llama.cpp (common_params_speculative_draft.n_max)
MTP_N = 3
#: Entwurfslänge je GGUF-Architektur, wenn sie von MTP_N abweicht (gemessen, Spekulation an/aus im selben Prozess, 3 Fragen x 2):
#: qwen4exp (Qwen4-35B-A3B Q4_K_M, Karte 0, 12.12.2026) n 1: 91,68 gegen 74,59 Token/s ohne, schneller in allen 6 Antworten; n 3:
#: 82,82 gegen 75,10, aber Frage 1 (Annahme 0,30) und die kurze Antwort langsamer als ohne. qwen35moe (Qwen3.6-35B-A3B BF16, Karte 0)
#: bleibt bei n 3: 27,55 gegen n 2 27,37 und n 1 26,38 (ohne 21,86-22,00).
MTP_N_JE_ARCH = {"qwen4exp": 1}
#: Zwei Entwurfslängen (Grundlänge, Höchstlänge) je GGUF-Architektur: die Höchstlänge gilt erst nach drei vollen Annahmen in Folge
#: (uds7_spec, ZweiLaengen). qwen35 (dichtes Modell, Qwen3.8-27B, zwei RTX 5060 Ti, 26.12.2026, 40 Fragen x 2): 51,55 Token/s gegen
#: 50,71 mit festem n 3, Code und Rechnen 77,02 gegen 63,90, Text 47,87 gegen 48,30; Wortlaut gleich festem n 4 in 40 von 40 Antworten
MTP_ZWEI_JE_ARCH = {"qwen35": (4, 7)}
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
RESERVE_CTX_AB = 131072        # bis hier gilt die gemessene feste Reserve
RESERVE_GB = RESERVE_FEST_GB + 512 * RESERVE_JE_UBATCH_GB


def kv_typ(name: str | None) -> int:
    """ggml_type des K/V-Caches für das Tempo ggml_kv (f16, q8_0, q4_0; None = Vorgabe von llama.cpp, F16)."""
    if not name:
        return -1
    if str(name).lower() not in KV_TYPEN:
        raise Uds7ModellFehler(f"Tempo ggml_kv {name!r}: erlaubt sind {', '.join(KV_TYPEN)}")
    return KV_TYPEN[str(name).lower()]


def reserve_gb(batch: int, ubatch: int | None = None, n_ctx: int | None = None) -> float:
    """Reserve in GB für eine Teilung `batch` (KV-Cache, Zustände, Rechenpuffer), Grundlage der Auswahl `cpu_moe_waehlen`; der
    Rechenpuffer wächst mit dem Teilschritt `ubatch` (Vorgabe min(batch, 512), Tempo ggml_ubatch)."""
    ub = min(int(batch), 512) if not ubatch else min(int(ubatch), int(batch))
    reserve = RESERVE_FEST_GB + ub * RESERVE_JE_UBATCH_GB
    if n_ctx and n_ctx > RESERVE_CTX_AB:
        # Rechenpuffer je Karte, Qwen4-35B-A3B, 29.12.2026: 400128 Kontext 1613 MiB bei ubatch 512, 2387 MiB bei 1024 -- die Maske braucht
        # 4 Byte je Kontextplatz und Teilschritt, der Rest wächst mit dem Kontext (bis 65536 rund 211 MiB, bei 400128 rund 831 MiB)
        reserve = max(reserve, RESERVE_FEST_GB + (211 * 2**20 + n_ctx * (4 * ub + 1625)) / 1e9)
    return reserve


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
    """Was das Manifest je GGUF-Tensor erwartet: dtype, Form, Bytes und Herkunft (Tensorarchiv oder Expertenrolle einer Schicht).
    Modelle aus safetensors: die Abbildung `ggml_hf.eintraege` (Namen, Typen, Umformungen wie convert_hf_to_gguf)."""
    from uds7modell import ggml_hf

    if ggml_hf.ist_hf(m):
        return ggml_hf.eintraege(m)
    soll: dict[str, dict[str, Any]] = {}
    for e in m.manifest["tensoren"]:
        if "teile" in e:   # Repository 0.2: in Teilarchiven (Byte-Bereiche nacheinander), Host-Zeile S
            soll[e["name"]] = {"dtype": e["dtype"], "form": list(e["form"]), "bytes": int(e["bytes"]), "art": "S",
                               "teile": [{"archiv": t["archiv"], "mitglied": t["mitglied"], "bytes": int(t["bytes"])} for t in e["teile"]]}
            continue
        soll[e["name"]] = {"dtype": e["dtype"], "form": list(e["form"]), "bytes": int(e["bytes"]), "art": "T", "archiv": e["archiv"],
                           "mitglied": e["mitglied"]}
    for s in m.schichten_mit_experten():
        abl = m.ablage(s)
        qt = abl.index.get("quelltensoren") or {}
        # GGUF-Quelle: Rollen gate, up, down je als GGUF-Tensor (quantisiert oder BF16; BF16 hat keine Rohbytes, 2 Bytes je Wert --
        # Befund 12.12.2026: der MTP-Kopf aus mtp-nur-blk40-bf16.gguf scheiterte hier mit 'ohne GGUF-Blöcke')
        if not all(r in qt and "dtype" in qt[r] for r in A.ROLLEN):
            raise Uds7ModellFehler(f"{m.name}: Schicht {s} ohne GGUF-Blöcke -- der Rechenweg ggml braucht ein Modell aus einer GGUF")
        je_rolle = abl.bytes_je_rolle
        for i, r in enumerate(A.ROLLEN):
            q = qt[r]
            soll[q["name"]] = {"dtype": q["dtype"], "form": list(q["form"]), "bytes": je_rolle[i] * abl.n, "art": "E",
                               "archiv": A.experten_archiv(s), "rolle": r, "n": abl.n, "je": je_rolle[i]}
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


def kopf_laden(m: A.Uds7Modell, pfad: Path | str | None = None, *, kompat: bool = True) -> tuple[bytes, dict[str, Any]]:
    """GGUF-Kopf des Modells: Begleitdatei `quelle/gguf_kopf.bin` (SHA-256 gegen das Manifest) oder `ggml-kopf.uds7` (SHA-256 gegen
    dessen Info, Quelle gegen das Manifest); ein Modell aus safetensors ohne beides bekommt den Kopf aus seinen Begleitdateien
    (`ggml_hf.kopf_erzeugen`, ohne Vorlage). Die Tensortabelle wird in jedem Fall gegen das Manifest geprüft. `kompat` (Vorgabe):
    danach die Kompatkorrekturen für llama.cpp (`kopf_kompat`, `kopf_kompat_tabelle`, nur im Speicher); False = der abgelegte Kopf
    bytegleich (Rückweg zur Quelle)."""
    from uds7modell import ggml_hf

    begleit = (m.manifest.get("begleit") or {}).get(KOPF_BEGLEIT)
    ablage = Path(pfad) if pfad is not None else m.ordner / KOPF_ARCHIV
    if not begleit and not ablage.is_file() and ggml_hf.ist_hf(m):
        kopf, zahlen = ggml_hf.kopf_erzeugen(m)
        herkunft = {"ort": "erzeugt aus den Begleitdateien (config.json, tokenizer.json, tokenizer_config.json, generation_config.json, "
                           "chat_template.jinja)", "schluessel": zahlen["schluessel"], "vortokenisierer": zahlen["vortokenisierer"]}
    elif begleit:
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
    if ggml_hf.ist_hf(m):   # abgelegter Kopf ohne nextn (etwa aus einer Vorlage): Abbildung ohne MTP-Schicht (12.12.2026)
        m._ggml_mtp = any(k.endswith(".nextn_predict_layers") for k, _, _ in _kopf_teile(kopf)[1])
    zahlen = tabelle_pruefen(m, kopf)   # gegen das Manifest vor jeder Kompatkorrektur (die Ablage bleibt, wie sie ist)
    if not kompat:
        return kopf, {**herkunft, "bytes": len(kopf), "sha256": A.sha(kopf), **zahlen}
    kopf, kompat_kv = kopf_kompat(kopf)
    kopf, kompat_tab, namen = kopf_kompat_tabelle(kopf)
    m._ggml_namen = namen
    if kompat_kv or kompat_tab:
        herkunft["kompat"] = kompat_kv + kompat_tab
    return kopf, {**herkunft, "bytes": len(kopf), "sha256": A.sha(kopf), **zahlen}


def plan(m: A.Uds7Modell, host_fassung: int = HOST_FASSUNG) -> str:
    """Plan für den Host: je GGUF-Tensor eine Zeile (Tabulator) -- `T name archiv mitglied bytes`, `E name archiv rolle n bytes`,
    (Fassung 15) `U name archiv mitglied bytes_quelle umformung` bzw. (Fassung 16) für einen geteilten Tensor `S name bytes k` und
    dahinter k-mal `archiv mitglied bytes` (Teile nacheinander), (Fassung 18) für einen geteilten und umgeformten Tensor
    `V name bytes_quelle umformung k` und dahinter die Teile wie bei S. Ein Modell mit Teilen und ein älterer Host: Uds7ModellFehler
    statt eines Plans, den der Host ablehnt."""
    soll = _soll(m)
    for art, ab in (("S", HOST_FASSUNG_TEILE), ("V", HOST_FASSUNG_TEILE_UMGEFORMT)):
        geteilt = sorted(n for n, e in soll.items() if e["art"] == art)
        if geteilt and int(host_fassung) < ab:
            raise Uds7ModellFehler(f"{m.name}: {len(geteilt)} Tensoren in Teilarchiven{' und umgeformt' if art == 'V' else ''} (etwa "
                                   f"{geteilt[0]}) -- der Rechenweg ggml braucht Host-Fassung {ab}, vorhanden {host_fassung}")
    namen = getattr(m, "_ggml_namen", None) or {}   # Kompatkarte aus kopf_laden (kopf_kompat_tabelle)
    soll = {namen.get(n, n): e for n, e in soll.items() if not (n in namen and namen[n] is None)}
    zeilen = []
    for name, e in sorted(soll.items()):
        if e["art"] == "V":
            felder = ["V", name, str(e["bytes_quelle"]), e["op"], str(len(e["teile"]))]
            for t in e["teile"]:
                felder += [str(m.ordner / t["archiv"]), t["mitglied"], str(t["bytes"])]
            zeilen.append("\t".join(felder))
            continue
        if e["art"] == "S":
            felder = ["S", name, str(e["bytes"]), str(len(e["teile"]))]
            for t in e["teile"]:
                felder += [str(m.ordner / t["archiv"]), t["mitglied"], str(t["bytes"])]
            zeilen.append("\t".join(felder))
            continue
        pfad = str(m.ordner / e["archiv"])
        if e["art"] == "T":
            zeilen.append(f"T\t{name}\t{pfad}\t{e['mitglied']}\t{e['bytes']}")
        elif e["art"] == "U":   # Fassung 15: umgeformt (BF16-Quelle, Umformung nativ im Host)
            zeilen.append(f"U\t{name}\t{pfad}\t{e['mitglied']}\t{e['bytes_quelle']}\t{e['op']}")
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


def _kopf_neu(version: int, kv_roh: list[bytes], tab: list[tuple[str, list[int], int, int]], ausr: int) -> bytes:
    """GGUF-Kopf aus Schlüsseln (Rohbytes je Eintrag) und Tensortabelle zusammensetzen, bis zur Ausrichtung des Datenteils aufgefüllt."""
    aus = bytearray(b"GGUF" + struct.pack("<I", version) + struct.pack("<Q", len(tab)) + struct.pack("<Q", len(kv_roh)))
    aus += b"".join(kv_roh)
    for name, ne, typ, versatz in tab:
        b = name.encode("utf-8")
        aus += (struct.pack("<Q", len(b)) + b + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne)
                + struct.pack("<I", typ) + struct.pack("<Q", versatz))
    aus += b"\0" * ((-len(aus)) % ausr)
    return bytes(aus)


#: Ollama-Kennzeichen eines veröffentlichten qwen35/qwen35moe-Kopfs (Ollama v0.40.25 llama/compat/llama-ollama-compat.cpp,
#: detect_ollama_qwen35 / detect_ollama_qwen35moe; nur gelesen, MIT)
_QWEN35_KENNZEICHEN = ("vision.block_count", "image_token_id", "ssm.v_head_reordered", "rope.mrope_interleaved")


def kopf_kompat(kopf: bytes) -> tuple[bytes, list[str]]:
    """Ollama-Kompatkorrekturen am GGUF-Kopf, die llama.cpp ohne Ollamas Zusatz braucht -- nur im Speicher beim Laden, die Ablage
    bleibt unverändert (23.12.2026, Lead). Für qwen35/qwen35moe im Ollama-Format (Kennzeichen wie detect_ollama_qwen35) wie
    llama-ollama-compat.cpp v0.40.25 apply_qwen35_text_fixes (SHA-256 der gelesenen Datei bf0b956f…):
    Schritt 1 `attention.head_count_kv` als Feld je Schicht (0 für SSM-Schichten) -> eine u32-Zahl, das Maximum (sonst 2; b13146
    brach mit 'GGML_ASSERT(t_meta.ne[dim] >= 1)' ab); Schritt 2 `rope.dimension_sections` mit 3 Einträgen -> 4, hinten 0 (b13146:
    'wrong array length; expected 4, got 3'). Die Tensortabelle bleibt gleich. Rückgabe: Kopf und die Liste der angewandten
    Korrekturen (leer = Kopf unverändert, dieselben Bytes)."""
    version, kv, tab, ausr = _kopf_teile(kopf)
    w = {k: v for k, _, v in kv}
    arch = w.get("general.architecture")
    if arch not in ("qwen35", "qwen35moe") or not any(f"{arch}.{k}" in w for k in _QWEN35_KENNZEICHEN):
        return kopf, []

    def eintrag(schluessel: str, typ: int, wert: bytes) -> bytes:
        b = schluessel.encode("utf-8")
        return struct.pack("<Q", len(b)) + b + struct.pack("<I", typ) + wert

    ersatz: dict[str, bytes] = {}
    was: list[str] = []
    hkv = f"{arch}.attention.head_count_kv"
    if isinstance(w.get(hkv), list):
        m = max((int(x) for x in w[hkv]), default=0) or 2
        ersatz[hkv] = eintrag(hkv, 4, struct.pack("<I", m))
        was.append(f"{hkv} Feld ({len(w[hkv])} Einträge) -> {m} (Maximum, wie Ollama)")
    abschn = f"{arch}.rope.dimension_sections"
    alt = w.get(abschn)
    if isinstance(alt, list) and len(alt) == 3:
        ersatz[abschn] = eintrag(abschn, 9, struct.pack("<I", 5) + struct.pack("<Q", 4) + b"".join(struct.pack("<i", int(x)) for x in [*alt, 0]))
        was.append(f"{abschn} {alt} -> {[*alt, 0]} (wie Ollama)")
    if not ersatz:
        return kopf, []
    return _kopf_neu(version, [ersatz.get(k, r) for k, r, _ in kv], tab, ausr), was


#: Präfixe, die Ollama für qwen35/qwen35moe im Ollama-Format aus dem Textmodell nimmt (apply_qwen35_text_fixes Schritt 5: Bild-/Projektor-
#: Tensoren und nicht übersetzte MTP-Tensoren, add_skip_prefix)
_QWEN35_WEG = ("v.", "mm.", "mtp.")


def kopf_kompat_tabelle(kopf: bytes) -> tuple[bytes, list[str], dict[str, str | None]]:
    """Kompatkorrekturen an der Tensortabelle, nur im Speicher (23.12.2026): für qwen35/qwen35moe im Ollama-Format wie
    llama-ollama-compat.cpp v0.40.25 apply_qwen35_text_fixes Schritt 3 (`blk.N.ssm_dt` -> `blk.N.ssm_dt.bias`, gleiche Form) und
    Schritt 5 (Tensoren mit v., mm., mtp. nicht ins Textmodell; die MTP-Übersetzung aus Schritt 4 fehlt hier, deshalb ohne MTP).
    Rückgabe: Kopf, Korrekturen und die Namenskarte Manifestname -> Name im Kopf (None = weggelassen) für `plan`; ohne Korrektur
    derselbe Kopf, [] und {}."""
    version, kv, tab, ausr = _kopf_teile(kopf)
    w = {k: v for k, _, v in kv}
    arch = w.get("general.architecture")
    if arch not in ("qwen35", "qwen35moe") or not any(f"{arch}.{k}" in w for k in _QWEN35_KENNZEICHEN):
        return kopf, [], {}
    namen: dict[str, str | None] = {}
    neu_tab = []
    groesse = {t["name"]: int(t["bytes"]) for t in kopf_tabelle(kopf)}
    pos = 0   # Versätze neu und lückenlos in Tabellenfolge (gguf_init_from_reader prüft 'expected' Versatz je Tensor)
    for name, ne, typ, _ in tab:
        if name.startswith(_QWEN35_WEG):
            namen[name] = None
            continue
        b = groesse[name]
        if name.endswith(".ssm_dt"):
            namen[name] = name + ".bias"
            name = name + ".bias"
        neu_tab.append((name, ne, typ, pos))
        pos += (b + ausr - 1) // ausr * ausr
    if not namen:
        return kopf, [], {}
    weg = sum(1 for v in namen.values() if v is None)
    was = [f"{len(namen) - weg} Tensoren .ssm_dt -> .ssm_dt.bias, {weg} Tensoren v./mm./mtp. nicht im Textmodell (wie Ollama, ohne MTP)"]
    return _kopf_neu(version, [r for _, r, _ in kv], neu_tab, ausr), was, namen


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
    return [{"bytes": abl.bytes_je_rolle[i] * abl.n} for i in range(len(A.ROLLEN))]


# --- Host -------------------------------------------------------------------------------------------------------------------------


def host_kandidaten(pfad: str | os.PathLike[str] | None = None, ordner: str | os.PathLike[str] | None = None) -> list[Path]:
    """Suchfolge des Hosts; `ordner` = Ordner von llama.cpp (im fertigen Bibliothekspaket liegt der Host daneben)."""
    name = HOST_NAMEN.get(sys.platform, HOST_SONST)
    aus = [Path(w) for w in (pfad, os.environ.get("UDS7_GGML_HOST")) if w]
    if ordner:
        aus.append(Path(ordner).absolute() / name)
    aus.append(Path(__file__).resolve().parent / "_nativ" / name)
    return list(dict.fromkeys(aus))


_HOST: dict[str, Any] = {}
_HOST_SPERRE = threading.Lock()


def _cuda_vorladen(ordner: Path) -> Any:
    """Unter Windows die Abhängigkeiten des Backends im selben Ordner suchen, ohne PATH zu ändern."""
    if sys.platform != "win32":
        return None
    dll = ordner.absolute() / "ggml-cuda.dll"
    if not dll.is_file():
        return None
    try:
        return c.CDLL(str(dll))
    except OSError:
        # Der Host kann weiterhin CPU oder Vulkan nutzen und prüft selbst die verfügbaren Karten.
        return None


#: Die CUDA-Laufzeit liegt dem Bibliothekspaket nicht bei; Bezug ist das offizielle Release derselben llama.cpp-Fassung
CUDA_LAUFZEIT_QUELLE = ("cudart-llama-bin-win-cuda-13.5-x64.zip von https://github.com/ggml-org/llama.cpp/releases/tag/b13146")


def cuda_warnen(lib: Any) -> None:
    """Einmal je Prozess nennen, warum ggml-cuda nicht lädt; nur aufrufen, wenn eine CUDA-Karte verlangt ist (nicht bei cpu, vulkan)."""
    if getattr(lib, "_cuda_grund", "") and not getattr(lib, "_cuda_gewarnt", False) and sys.stderr is not None:
        lib._cuda_gewarnt = True
        print(f"uds7modell: WARNUNG: {lib._cuda_grund}", file=sys.stderr, flush=True)


def cuda_grund(ordner: Path) -> str:
    """Warum `ggml-cuda.dll` nicht lädt (nur Windows, nach gescheitertem `_cuda_vorladen`): die cuBLAS-Dateien, deren Namen in der
    Bibliothek stehen und im Ordner fehlen; leer ohne ggml-cuda.dll."""
    dll = Path(ordner) / "ggml-cuda.dll"
    if sys.platform != "win32" or not dll.is_file():
        return ""
    namen = sorted({n.decode() for n in re.findall(rb"cublas(?:Lt)?64_\d+\.dll", dll.read_bytes())})
    fehlt = [n for n in namen if not (Path(ordner) / n).is_file()]
    if fehlt:
        return (f"ggml-cuda.dll lädt nicht, weil die CUDA-Laufzeit fehlt: {', '.join(fehlt)}. Sie liegt nicht bei; {CUDA_LAUFZEIT_QUELLE} "
                f"nach {ordner} entpacken")
    return ("ggml-cuda.dll lädt nicht, obwohl die CUDA-Laufzeit im Ordner liegt; fehlt das Microsoft Visual C++ Redistributable (x64), "
            "oder passen die Dateien nicht zusammen?")


def host(pfad: str | os.PathLike[str] | None = None, llama_ordner: str | os.PathLike[str] | None = None) -> Any:
    """Den Host laden und mit llama.cpp (Ordner) und der UDiSCo-Bibliothek öffnen (einmal je Prozess)."""
    with _HOST_SPERRE:
        if "lib" in _HOST:
            return _HOST["lib"]
        ordner = llama_ordner or os.environ.get("UDS7_GGML_LLAMA")
        if not ordner or not Path(ordner).is_dir():
            raise Uds7ModellFehler("Rechenweg ggml: Ordner von llama.cpp fehlt (Tempo ggml_ordner oder Umgebung UDS7_GGML_LLAMA)")
        gruende = []
        for k in host_kandidaten(pfad, ordner):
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
                                  ("u7g_leser_zaehler", c.c_int, [I64, U64P]),
                                  ("u7g_zeit_setzen", None, [c.c_int, c.c_char_p]), ("u7g_zeit_lesen", I64, [I64, P, I64]),
                                  ("u7g_zeit_leeren", None, [I64]), ("u7g_zeit_rueckrufe", I64, [I64]),
                                  ("u7g_umformen", c.c_int, [c.c_char_p, I64, P, c.c_uint64, P, c.c_uint64]),
                                  ("u7g_gpu_schichten_setzen", None, [c.c_int]),
                                  ("u7g_karte_kennung", c.c_int, [c.c_int, c.c_char_p, c.c_int]),
                                  ("u7g_op_offload_setzen", None, [c.c_int])):
            f = getattr(lib, name)
            f.restype, f.argtypes = rueck, args
        for name, rueck, args in MOE_CPU_ANTEIL_SYMBOLE + UBATCH_SYMBOLE + PROMPTWEG_SYMBOLE + SWA_SYMBOLE + WIEDER_SYMBOLE + KARTEN_SYMBOLE:   # ohne neue Fassung: optional, Abfrage über das Symbol
            if hasattr(lib, name):
                f = getattr(lib, name)
                f.restype, f.argtypes = rueck, args
        if lib.u7g_fassung() != HOST_FASSUNG:
            raise Uds7ModellFehler(f"Host {k}: Fassung {lib.u7g_fassung()} statt {HOST_FASSUNG}")
        lib.u7g_protokoll(int(os.environ.get("UDS7_GGML_PROTOKOLL", "1")))
        udisco = nativ.bibliothek()._uds7modell_pfad
        lib._cuda_backend = _cuda_vorladen(Path(ordner))
        lib._cuda_grund = cuda_grund(Path(ordner)) if lib._cuda_backend is None else ""
        r = lib.u7g_oeffnen(str(Path(ordner)).encode("utf-8"), str(udisco).encode("utf-8"))
        if r != 0:
            raise Uds7ModellFehler(f"Host uds7_ggml: {lib.u7g_fehler().decode('utf-8', 'replace')} ({r})")
        lib._pfad, lib._llama, lib._udisco = str(k), str(ordner), str(udisco)
        _HOST["lib"] = lib
        return lib


def _spek_vorladen(ordner: str | os.PathLike[str]) -> tuple[Any, str]:
    """`llama-common` aus dem Ordner von llama.cpp laden (Linux, macOS): `uds7_spec` trägt keinen Baupfad, der Lader des Systems fände
    sie sonst nur über LD_LIBRARY_PATH. Einmal geladen, löst er die Abhängigkeit über den Namen in der Bibliothek auf (wie bei llama,
    das der Host schon geöffnet hat). (Bibliothek oder None, Grund)"""
    name = "libllama-common.dylib" if sys.platform == "darwin" else "libllama-common.so"
    kandidaten = [Path(ordner) / name, *sorted(Path(ordner).glob(name + ".*"))]
    gruende = []
    for k in kandidaten:
        if not k.is_file():
            gruende.append(f"{k}: fehlt")
            continue
        try:
            return c.CDLL(str(k)), ""
        except OSError as f:
            gruende.append(f"{k}: {f}")
    return None, "; ".join(gruende)


def spek_bibliothek(lib: Any, pfad: str | os.PathLike[str] | None = None) -> Any:
    """Die Bibliothek `uds7_spec` (MTP-Spekulation) laden; ihre Abhängigkeiten (llama-common, llama) kommen aus dem Ordner von
    llama.cpp, den der Host schon geöffnet hat (dieselbe llama-Bibliothek im Prozess)."""
    with _HOST_SPERRE:
        if "spek" in _HOST:
            return _HOST["spek"]
        name = SPEC_NAMEN.get(sys.platform, SPEC_SONST)
        kandidaten = [Path(w) for w in (pfad, os.environ.get("UDS7_GGML_SPEC")) if w] + [Path(lib._pfad).parent / name]
        gruende, common = [], None
        if sys.platform == "win32":
            os.add_dll_directory(lib._llama)
        elif any(k.is_file() for k in kandidaten):
            common, grund = _spek_vorladen(lib._llama)
            if grund:   # kein Abbruch: ein eigener Bau kann seinen Pfad selbst tragen
                gruende.append(grund)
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
        if hasattr(s, "u7s_promptweg_setzen"):   # ohne neue Fassung: optional (Weg je Prompt-Länge)
            s.u7s_promptweg_setzen.restype, s.u7s_promptweg_setzen.argtypes = c.c_int, [I64, c.c_int]
        if hasattr(s, "u7s_laengen_setzen"):   # ohne neue Fassung: optional (zwei Entwurfslängen)
            s.u7s_laengen_setzen.restype, s.u7s_laengen_setzen.argtypes = c.c_int, [I64, c.c_int]
        if hasattr(s, "u7s_schicht_status"):
            s.u7s_schicht_status.argtypes = [I64]
            s.u7s_schicht_status.restype = c.c_int
        if hasattr(s, "u7s_neu_schicht"):
            s.u7s_neu_schicht.restype = I64
            s.u7s_neu_schicht.argtypes = [P, P] + [c.c_int] * 8
        if s.u7s_fassung() != SPEC_FASSUNG:
            raise Uds7ModellFehler(f"uds7_spec {k}: Fassung {s.u7s_fassung()} statt {SPEC_FASSUNG}")
        s._pfad, s._common = str(k), common
        _HOST["spek"] = s
        return s


def karten(lib: Any) -> list[tuple[int, int]]:
    frei, ges = (c.c_uint64 * 16)(), (c.c_uint64 * 16)()
    n = lib.u7g_karten(frei, ges, 16)
    return [(int(frei[i]), int(ges[i])) for i in range(max(0, n))]


#: Gerätearten des Rechenwegs: die Karte wählt der Host geräteneutral als n-te GPU von ggml,
#: die Art bestimmt das Backend im Ordner von llama.cpp (ggml-cuda bzw. ggml-vulkan); cpu = Gegenprobe ohne sichtbare Karte
GERAETE = ("cuda", "vulkan", "cpu")


def geraet_lesen(geraet: Any) -> tuple[str, int | None]:
    """'cuda', 'cuda:N', 'vulkan', 'vulkan:N' oder 'cpu' -> (Art, Kartenindex; None für cpu); sonst Uds7ModellFehler."""
    g = str(geraet or "")
    art, _, nr = g.partition(":")
    if art not in GERAETE or (art == "cpu" and nr) or (nr and not nr.isdecimal()):
        raise Uds7ModellFehler(f"Rechenweg ggml: Gerät {g!r} -- unterstützt sind cuda[:N], vulkan[:N] und cpu")
    return art, (None if art == "cpu" else int(nr or 0))


def backend_pruefen(art: str, ordner: str | os.PathLike[str]) -> None:
    """Für eine Vulkan-Karte muss der Ordner von llama.cpp ggml-vulkan mitbringen und darf kein ggml-cuda enthalten (sonst wäre die
    n-te GPU je nach Ladefolge eine andere Art); cuda und cpu prüfen hier nichts (cpu: `cpu_pruefen` nach dem Öffnen)."""
    if art != "vulkan":
        return
    namen = {p.name.lower() for p in Path(ordner).iterdir()}

    def da(backend: str) -> bool:
        return f"{backend}.dll" in namen or f"lib{backend}.so" in namen or f"lib{backend}.dylib" in namen

    if not da("ggml-vulkan"):
        raise Uds7ModellFehler(f"Rechenweg ggml: Gerät vulkan, aber im Ordner {ordner} fehlt ggml-vulkan")
    if da("ggml-cuda"):
        raise Uds7ModellFehler(f"Rechenweg ggml: Gerät vulkan, aber der Ordner {ordner} bringt auch ggml-cuda mit -- getrennte Ordner nehmen")


def cpu_pruefen(karten_liste: Sequence[tuple[int, int]]) -> None:
    """Der Host legt alle Schichten auf die erste GPU (n_gpu_layers -1); die CPU rechnet nur, wenn ggml keine Karte sieht."""
    if karten_liste:
        raise Uds7ModellFehler(f"Rechenweg ggml: Gerät cpu nur ohne sichtbare Karte (ggml sieht {len(karten_liste)} GPU) -- etwa "
                               "CUDA_VISIBLE_DEVICES=-1 oder ein Ordner von llama.cpp ohne GPU-Backend")


#: Eingabe-Einbettungen (GET_ROWS): llama.cpp hält sie im RAM, sie zählen nicht zum Kartenbedarf. Gemessen am 11.12.2026 (qwen4 Q4_K_M,
#: cpu_moe 13): CUDA0-Modellpuffer 14.086,24 MiB, nachgerechnet aus den Tensorgrößen ohne diese beiden und ohne nextn-Schicht 14.770.472.448 B
HOST_EINGABE = ("token_embd.weight", "per_layer_token_embd.weight")


# Schicht-Prefill, gemessen 29.12.2026 mit Qwen4-35B-A3B Q4_K_M auf 16 GB: (Kontext bis, cpu_moe, Gruppe, Kartenbedarf in MiB ohne Desktop)
SCHICHT_STUFEN = ((32768, 22, 3, 14700), (65536, 24, 3, 14600), (131072, 30, 4, 14760))
SCHICHT_HANDWERTE = ("ggml_cpu_moe", "ggml_moe_cache", "ggml_moe_quelle", "ggml_moe_cpu_anteil", "ggml_gpu_schichten", "ggml_batch",
                     "ggml_ubatch", "ggml_op_offload", "ggml_kv", "ggml_mtp_n", "ggml_mtp_grund")


def schicht_automatik(tempo: dict[str, Any], md: dict[str, Any], frei: int, n_ctx: int) -> bool:
    """Schicht-Prefill ohne Vorgabe: nur im gemessenen Bereich (Qwen4 40+1 in Q4_K_M, Kontext 32768 bis 131072, Karte mit 16 GB) und nur,
    wenn der Nutzer keinen der Handwerte setzt. ggml_schicht_ab=0 schaltet ab, jede andere Zahl verlangt den Weg."""
    return (tempo.get("ggml_schicht_ab") is None and md.get("general.architecture") == "qwen4exp" and md.get("general.file_type") == 15
            and 32768 <= n_ctx <= 131072 and frei >> 20 <= 16384 and all(tempo.get(k) is None for k in SCHICHT_HANDWERTE))


def schichtprofil(tempo: dict[str, Any], md: dict[str, Any], frei: int, n_ctx: int = 131072):
    """Qwen4 40+1 layout only. Caller supplies free bytes before loading and the context size."""
    def value(key, default, lo, hi):
        x = tempo.get(key)
        x = default if x is None else x
        if type(x) is not int or not lo <= x <= hi:
            raise Uds7ModellFehler(f"{key}: {lo}..{hi}")
        return x

    start = 16384 if schicht_automatik(tempo, md, frei, n_ctx) else value("ggml_schicht_ab", 0, 0, 131072)
    if not start or md.get("general.architecture") != "qwen4exp" or (md.get("qwen4exp.block_count"), md.get("qwen4exp.nextn_predict_layers")) != (41, 1):
        return tempo, None
    if tempo.get("ggml_moe_cache") not in (None, "aus", 0) or tempo.get("ggml_moe_quelle") not in (None, "gepinnt"):
        raise Uds7ModellFehler("Schicht-Prefill braucht gepinnte Experten ohne Cache")
    mib = frei >> 20
    reserve = value("ggml_schicht_reserve", 256, 200, 65536)
    cpu, group, bedarf = next((s[1:] for s in SCHICHT_STUFEN if n_ctx <= s[0]), SCHICHT_STUFEN[-1][1:])
    if mib < bedarf + reserve:
        return tempo, None
    ub = 2048
    cpu = value("ggml_cpu_moe", cpu, 2, 40)
    group = value("ggml_schicht_gruppe", group, 1, min(20, cpu - 1))
    batch = value("ggml_batch", 2048, 1, 8192)
    ub = value("ggml_ubatch", min(ub, batch), 1, batch)
    window = value("ggml_mtp_fenster", 2048, 512, 8192)
    keep = tempo.get("ggml_schicht_behalten")
    if keep is not None and type(keep) is not bool:
        raise Uds7ModellFehler("ggml_schicht_behalten: bool")
    return ({**tempo, "ggml_cpu_moe": cpu, "ggml_batch": batch, "ggml_ubatch": ub, "ggml_moe_cache": "aus",
             "ggml_op_offload": 1 if tempo.get("ggml_op_offload") is None else tempo["ggml_op_offload"]},
            (window, start, group, reserve, int(keep is not False)))


def nextn_ab(md: dict[str, Any]) -> int | None:
    """Erste nextn-/MTP-Schicht laut GGUF-Metadaten (block_count - nextn_predict_layers), None ohne nextn-Schicht."""
    arch = md.get("general.architecture")
    n = int(md.get(f"{arch}.nextn_predict_layers") or 0) if arch else 0
    return int(md[f"{arch}.block_count"]) - n if n > 0 and f"{arch}.block_count" in md else None


def karten_bedarf(groessen: dict[str, int], *, mtp_ab: int | None = None, mtp_geladen: bool = False,
                  mtp_ram: bool = False) -> tuple[int, dict[int, int]]:
    """Kartenbytes aus den Tensorgrößen: (Bytes ohne die Experten der Stammschichten, Expertenbytes je Stammschicht).

    Ohne Kartenbedarf bleiben die Eingabe-Einbettungen (`HOST_EINGABE`) und die Schichten ab `mtp_ab`, wenn die MTP-Schicht nicht
    geladen wird (llama.cpp überspringt sie dann); geladen mit `mtp_ram` liegen ihre Experten im RAM (Schalter Bit 2)."""
    fest, je = 0, {}
    for name, b in groessen.items():
        if name in HOST_EINGABE:
            continue
        s = int(name.split(".")[1]) if name.startswith("blk.") else None
        exps = name.endswith("_exps.weight")
        if s is not None and mtp_ab is not None and s >= mtp_ab:
            if mtp_geladen and not (exps and mtp_ram):
                fest += int(b)
        elif s is not None and exps:
            je[s] = je.get(s, 0) + int(b)
        else:
            fest += int(b)
    return fest, je


def cpu_moe_waehlen(groessen: dict[str, int], frei: int, reserve_gb: float = RESERVE_GB, *, mtp_ab: int | None = None,
                    mtp_geladen: bool = False, mtp_ram: bool = False) -> int:
    """Wie viele Schichten (von vorn) ihre Experten im RAM halten, damit Tensoren und Reserve in den freien Kartenspeicher `frei`
    passen (wie --n-cpu-moe). Gerechnet aus den Tensorgrößen (`karten_bedarf`), kein fester Wert je Modell; passt selbst mit allen
    Experten im RAM nichts, ist die Wahl alle Stammschichten."""
    fest, je = karten_bedarf(groessen, mtp_ab=mtp_ab, mtp_geladen=mtp_geladen, mtp_ram=mtp_ram)
    bedarf = fest + sum(je.values()) + int(reserve_gb * 1e9)
    n = 0
    for s in sorted(je):
        if bedarf <= frei:
            break
        bedarf -= je[s]
        n = s + 1
    return n


#: Bytes je Wert des K/V-Caches (Tempo ggml_kv; None = F16) für `kontext_bedarf`; q8_0/q4_0 als Blockgröße / 32 Werte
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}


def kontext_bedarf(md: dict[str, Any], n_ctx: int, kv: str | None = None, n_rs: int = 0, swa_ubatch: int | None = None) -> int:
    """Kartenbytes des Kontexts aus den GGUF-Metadaten (Auftrag 12.12.2026, dichte Modelle): K/V-Cache der Aufmerksamkeitsschichten
    (n_ctx × head_count_kv × (key_length + value_length) × Bytes je Wert; mit full_attention_interval nur jede n-te Stammschicht)
    und die Zustände rekurrenter Schichten (ssm.*: state_size × inner_size × 4 Byte, Faltung (conv_kernel - 1) × (inner_size +
    2 × group_count × state_size) × 4 Byte je Zustand, `n_rs` zusätzliche Zustände der Spekulation). Gegenprobe qwen3.8:27b (Ollama-
    Protokoll 12.12.2026, 4096 Zellen): K/V 256,00 MiB, gerechnet 256,00 MiB. Ohne die Schlüssel: 0.
    `swa_ubatch` (23.12.2026): kleiner SWA-Cache (swa_full aus, wie llama-server/Ollama) mit diesem Teilschritt -- Schichten mit
    attention.sliding_window_pattern True haben dann min(n_ctx, n_swa + n_ubatch) Zellen, auf 256 aufgerundet (llama-kv-cache-iswa.cpp
    b13146); None = voller SWA-Cache (n_ctx Zellen). Mit Muster je Schicht gerechnet: attention.key_length_swa/value_length_swa für
    SWA-Schichten und head_count_kv je Schicht (Gegenprobe Gemma4-12B, 12288 Zellen: voll 4.032 MiB, klein 592 MiB)."""
    arch = md.get("general.architecture")
    if not arch or f"{arch}.block_count" not in md:
        return 0
    name = str(kv).lower() if kv else "f16"
    if name not in KV_BYTES:
        raise Uds7ModellFehler(f"Tempo ggml_kv {kv!r}: erlaubt sind {', '.join(KV_BYTES)}")

    def g(k: str) -> int:
        w = md.get(f"{arch}.{k}")
        return max(int(x) for x in w) if isinstance(w, list) else int(w or 0)

    stamm = g("block_count") - g("nextn_predict_layers")
    # 23.12.2026 (inkling2_loop): die Schleife über [loop.start, loop.end) belegt je weiteren Durchlauf eigene Cache-Plätze
    # (llama.cpp b13146 src/models/inkling2-loop.cpp: n_slot = n_phys + (n_passes - 1) * (core_end - core_start))
    if g("loop.count") > 1 and g("loop.end") > g("loop.start"):
        stamm += (g("loop.count") - 1) * (g("loop.end") - g("loop.start"))
    intervall = g("full_attention_interval")
    n_attn = stamm // intervall if intervall > 0 else stamm
    kopf_dim = g("attention.key_length") or g("embedding_length") // max(1, g("attention.head_count"))
    wert_dim = g("attention.value_length") or kopf_dim
    aus = int(n_attn * int(n_ctx) * g("attention.head_count_kv") * (kopf_dim + wert_dim) * KV_BYTES[name])
    muster = md.get(f"{arch}.attention.sliding_window_pattern")
    n_swa = g("attention.sliding_window")
    if isinstance(muster, list) and n_swa > 0 and intervall <= 0:
        # je Cache-Platz die physische Schicht (Schleifenplätze wie inkling2-loop.cpp layer_phys); SWA-Schichten mit eigenen Maßen und
        # mit kleinem Cache nur n_swa + n_ubatch Zellen (voll: n_ctx)
        n_phys = g("block_count") - g("nextn_predict_layers")
        start, ende = g("loop.start"), g("loop.end")
        hkv = md.get(f"{arch}.attention.head_count_kv")
        zellen_swa = int(n_ctx) if swa_ubatch is None else min(int(n_ctx), -(-(n_swa + int(swa_ubatch)) // 256) * 256)
        aus = 0
        for il in range(stamm):
            p = il if il < n_phys else start + (il - n_phys) % (ende - start)
            ist_swa = bool(muster[p]) if p < len(muster) else False
            h = int(hkv[p]) if isinstance(hkv, list) else g("attention.head_count_kv")
            dims = (g("attention.key_length_swa") or kopf_dim) + (g("attention.value_length_swa") or wert_dim) if ist_swa else kopf_dim + wert_dim
            aus += int((zellen_swa if ist_swa else int(n_ctx)) * h * dims * KV_BYTES[name])
    if g("ssm.state_size") and g("ssm.inner_size"):
        n_rek = stamm - n_attn
        zustand = g("ssm.state_size") * g("ssm.inner_size") * 4
        faltung = max(0, g("ssm.conv_kernel") - 1) * (g("ssm.inner_size") + 2 * g("ssm.group_count") * g("ssm.state_size")) * 4
        aus += n_rek * (zustand + faltung * (1 + max(0, int(n_rs))))
    return aus


def gpu_schichten_waehlen(groessen: dict[str, int], frei: int, reserve: int, *, n_schichten: int, mtp_ab: int | None = None,
                          mtp_geladen: bool = False, mtp_ram: bool = False, cpu_moe: int = 0, kontext: int = 0) -> int:
    """n_gpu_layers für den Host (Fassung 17, `u7g_gpu_schichten_setzen`): -1, wenn alles in den freien Kartenspeicher `frei` passt,
    sonst so viele Schichten von hinten (Ausgabeschicht zuerst, dann die letzten Blöcke; wie llama.cpp i_gpu_start), dass Tensoren,
    Kontext und `reserve` passen -- die vorderen Schichten rechnet die CPU (Teilung statt Überladen, Auftrag 12.12.2026).

    `n_schichten` = block_count (llama.cpp zählt die nextn-Schicht mit, auch ungeladen); `cpu_moe` = Stammschichten, deren Experten
    schon im RAM liegen (zählen nicht zur Karte); `kontext` = `kontext_bedarf`, gleichmäßig auf die Stammschichten verteilt (K/V und
    Zustände einer CPU-Schicht liegen im RAM). Passt selbst ohne jede Blockschicht nichts (Ausgabe + Reserve > frei): Uds7ModellFehler."""
    schicht: dict[int, int] = {s: 0 for s in range(int(n_schichten))}
    ausgabe = 0                                 # Tensoren außerhalb der Blöcke (output, output_norm …), immer auf der Karte
    for name, b in groessen.items():
        if name in HOST_EINGABE:
            continue
        if not name.startswith("blk."):
            ausgabe += int(b)
            continue
        s = int(name.split(".")[1])
        mtp_schicht = mtp_ab is not None and s >= mtp_ab
        if mtp_schicht and not mtp_geladen:
            continue
        if name.endswith("_exps.weight") and (mtp_ram if mtp_schicht else s < int(cpu_moe)):
            continue
        schicht[s] = schicht.get(s, 0) + int(b)
    stamm = [s for s in schicht if mtp_ab is None or s < mtp_ab]
    for s in stamm:
        schicht[s] += int(kontext) // max(1, len(stamm))
    bedarf = ausgabe + sum(schicht.values()) + int(reserve)
    if bedarf <= frei:
        return -1
    if ausgabe + int(reserve) > frei:
        raise Uds7ModellFehler(f"Rechenweg ggml: selbst ohne Blockschicht passt nichts auf die Karte -- Ausgabe {ausgabe >> 20} MiB + "
                               f"Reserve {int(reserve) >> 20} MiB > frei {int(frei) >> 20} MiB")
    n_cpu = 0
    for s in sorted(schicht):
        if bedarf <= frei:
            break
        bedarf -= schicht[s]
        n_cpu = s + 1
    return int(n_schichten) + 1 - n_cpu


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

    def kodieren(self, text: str, *, sondertoken: bool = False) -> list[int]:
        roh = text.encode("utf-8")
        n = len(roh) + 16
        while True:
            puffer = (c.c_int32 * n)()
            k = int(self._ll.llama_tokenize(self._vocab, roh, len(roh), puffer, n, bool(sondertoken), True))
            if k >= 0:
                return list(puffer[:k])
            n = -k

    def prompt_kodieren(self, text: str) -> list[int]:
        """Ganzer Prompt wie llama-server/Ollama: `add_special` nach der Vokabel (tokenizer.ggml.add_bos_token bzw. Vorgabe des
        Vokabeltyps), also BOS vorn, wenn das Modell es verlangt; beginnt der gerenderte Text schon mit BOS, bleibt es bei einem.
        Ohne BOS rechnet Gemma4 außerhalb seiner Verteilung (23.12.2026: Teacher-Forcing gegen llama.cpp b13146 gab ohne BOS
        Ausgaben wie '..1111' und '----')."""
        ids = self.kodieren(text, sondertoken=True)
        if len(ids) >= 2 and ids[0] == ids[1] and self.kodieren(text)[:1] == ids[:1]:
            del ids[0]
        return ids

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
    """Metadaten der GGUF-Quelle (`quelle/gguf_metadaten.json`); ohne GGUF-Quelle die Schlüssel des geladenen Kopfs (ohne
    tokenizer.*, gesetzt von `laden` nach `kopf_laden`, 12.12.2026: der Kopf aus den Begleitdateien trägt nextn_predict_layers), sonst
    leer."""
    roh = modell.datei("gguf_metadaten.json")
    if roh is not None:
        return dict(json.loads(roh.decode("utf-8")).get("metadaten") or {})
    return dict(getattr(modell, "_kopf_md", None) or {})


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
        self.wieder: dict[str, Any] = {"uebernommen": 0, "neu_gerechnet": 0, "rueckfall": None}   # letzter prefill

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
        if hasattr(self.lib, "u7g_prefill_wieder_vergessen"):   # uds7_spec rechnet denselben llama_context: Speicher gilt danach als unbekannt
            self.lib.u7g_prefill_wieder_vergessen(self.kontext)
        n = int(self.spek.u7s_erzeugen(self.spek_handle, arr.ctypes.data, len(arr), int(grenze), ende.ctypes.data, len(ende),
                                       aus.ctypes.data, len(aus), werte))
        if n < 0:
            raise Uds7ModellFehler(f"MTP-Spekulation: {self.spek.u7s_fehler().decode('utf-8', 'replace')} ({n})")
        if hasattr(self.spek, "u7s_schicht_status"):
            rc = int(self.spek.u7s_schicht_status(self.spek_handle))
            self.tempo["schicht_status"] = {"rc": rc, "weg": "Schicht" if rc == 0 else
                                            "Standard" if rc == 1 else "Rückfall auf Standard"}
        k = int(werte[4])
        annahme, entwurf = np.zeros(max(1, k), dtype=np.int32), np.zeros(max(1, k), dtype=np.int32)
        self.spek.u7s_schritte(self.spek_handle, annahme.ctypes.data, entwurf.ctypes.data, k)
        return {"ids": [int(t) for t in aus[:n]], "prompt_s": float(werte[0]), "erzeugen_s": float(werte[1]),
                "entworfen": int(werte[2]), "angenommen": int(werte[3]), "pruefschritte": k,
                "annahme_je_schritt": [int(x) for x in annahme[:k]], "entwurf_je_schritt": [int(x) for x in entwurf[:k]]}

    def zeit(self, leeren: bool = True) -> list[dict[str, Any]]:
        """Sätze der Zeitmessung seit dem letzten Leeren (Tempo ggml_zeit, Host Fassung 14), siehe `zeit_saetze_lesen`."""
        n = int(self.lib.u7g_zeit_lesen(self.kontext, None, 0))
        roh = np.zeros(max(0, n), dtype=ZEIT_SATZ)
        if n > 0:
            self.lib.u7g_zeit_lesen(self.kontext, roh.ctypes.data, n)
        if leeren:
            self.lib.u7g_zeit_leeren(self.kontext)
        return zeit_saetze_lesen(roh.tobytes())

    def zeit_rueckrufe(self) -> int:
        """Rückrufe des Schedulers nach dem Rechnen seit dem Anlegen des Kontexts (0, solange weder Spur noch Zeitmessung an ist)."""
        return int(self.lib.u7g_zeit_rueckrufe(self.kontext))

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
        """Prompt rechnen; mit Ladestand prompt_wieder an bleibt der gemeinsame Anfang mit dem vorigen Lauf im Speicher (u7g_prefill_wieder),
        `self.wieder` nennt übernommene Token und Grund eines vollen Neurechnens."""
        arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int32))
        if (self.tempo.get("prompt_wieder") or {}).get("wert"):
            r = int(self.lib.u7g_prefill_wieder(self.kontext, arr.ctypes.data, len(arr)))
            info = (c.c_int32 * 3)()
            self.lib.u7g_prefill_wieder_info(self.kontext, info, 3)
            self.wieder = {"uebernommen": int(info[0]), "neu_gerechnet": len(arr) - int(info[0]), "rueckfall": WIEDER_GRUENDE.get(int(info[1]))}
        else:
            r = int(self.lib.u7g_prefill(self.kontext, arr.ctypes.data, len(arr)))
            self.wieder = {"uebernommen": 0, "neu_gerechnet": len(arr), "rueckfall": None}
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
        Ziehung wie `lader.naechstes` auf den Logits, ohne torch (`lader.naechstes_np`, numpy PCG64 mit `seed`). `logit_schritte`:
        Logits der ersten k Schritte mitliefern (Gegenprobe)."""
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
                    # Prefill-Option in beiden Wegen (-12-22T06:40): uds7_spec leert den Speicher und rechnet den
                    # Prompt ganz neu; mit Tempo ggml_prompt_wieder an steht der Grund im Ergebnis statt still zu fehlen
                    "prompt_wieder": {"uebernommen": 0, "neu_gerechnet": len(ids),
                                      "rueckfall": MTP_WIEDER_GRUND if (self.tempo.get("prompt_wieder") or {}).get("wert") else None},
                    **lader.token_rate(len(aus), int(len(sp["ids"]) < grenze), erzeugt_s),
                    "mtp": {k: sp[k] for k in ("entworfen", "angenommen", "pruefschritte", "annahme_je_schritt", "entwurf_je_schritt")}
                    | {"annahmequote": round(sp["angenommen"] / sp["entworfen"], 4) if sp["entworfen"] else None,
                       "token_je_pruefschritt": round(len(aus) / sp["pruefschritte"], 4) if sp["pruefschritte"] else None}}
        rng = None if gierig else lader.zieher(optionen)
        gesammelt: list[np.ndarray] = []

        def waehlen(argmax: int) -> int:
            if logit_schritte and len(gesammelt) < logit_schritte or not gierig:
                z = self.logits()
                if len(gesammelt) < logit_schritte:
                    gesammelt.append(z)
                if not gierig:
                    return lader.naechstes_np(z, optionen, rng)
            return argmax

        self.wieder = {"uebernommen": 0, "neu_gerechnet": len(ids), "rueckfall": None}   # prefill setzt es neu
        t0 = time.perf_counter()
        nxt = waehlen(self.prefill(ids))
        t_prompt = time.perf_counter() - t0
        aus: list[int] = []
        text, gemeldet, grund, ende_erzeugt = "", 0, "length", 0
        while len(aus) < grenze:
            t = nxt
            if t in self.ende:
                grund, ende_erzeugt = "stop", 1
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
               "prefill_token_je_s": round(self.wieder["neu_gerechnet"] / t_prompt, 3) if t_prompt > 0 else None,
               "prompt_wieder": dict(self.wieder),
               **lader.token_rate(len(aus), ende_erzeugt, erzeugt_s)}
        if logit_schritte:
            erg["logits"] = np.stack(gesammelt) if gesammelt else np.zeros((0, self.n_vocab), dtype=np.float32)
        return erg

    def antworten(self, nachrichten: Sequence[dict[str, Any]], *, optionen: dict[str, Any] | None = None,
                  teilstueck: Callable[[str], None] | None = None) -> dict[str, Any]:
        from uds7modell import lader

        optionen = dict(optionen or {})
        unbekannt = sorted(k for k in optionen if k not in lader.OPTIONEN)
        prompt, info = lader.prompt_bauen(self.modell, nachrichten, optionen)
        ids = lader.prompt_ids(self.tok, prompt)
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


def _ram_frei() -> int | None:
    """Verfügbarer Arbeitsspeicher (psutil `available`, mit Dateicache), ohne psutil None."""
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.virtual_memory().available)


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


#: Bandbreite des Kartenbusses je Lane in GB/s nach PCIe-Generation (nach 128b/130b bzw. 8b/10b), für `karte_link`
PCIE_LANE_GBS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}
#: Expertencache ohne Angabe erst ab dieser Busbandbreite (GB/s). Gemessen 12.12.2026, Qwen3.6-35B-A3B BF16, Host 18, 14 Fäden, je
#: dieselbe Sonde (3 Fragen, Temperatur 0): mit Cache Karte 1 (PCIe Gen4 x4, 7,88 GB/s) 9,04 Token/s, Karte 0 (Gen5 x8, 31,5 GB/s)
#: 20,61; ohne Cache (CPU rechnet die Experten) Karte 0 21,72. Zeit je Token mit Cache linear in 1/Bandbreite durch beide Punkte
#: (0,0278 s + 0,654 s*GB/s / Bandbreite) erreicht die Zeit ohne Cache bei 35,8 GB/s -- abgeleitet aus zwei Messpunkten, nicht an
#: einer Karte mit 36-40 GB/s gemessen; Gen5 x16 (63 GB/s) liegt darüber und ist ungemessen (UNVERIFIED)
MOE_CACHE_LINK_GBS = 40.0


def karte_link(lib: Any, karte: int) -> dict[str, Any]:
    """Kartenbus der ggml-Karte `karte`: PCI-Bus-ID aus dem Host (`u7g_karte_kennung`, Fassung 18), Linkgeneration (höchste des
    Links) und aktuelle Breite über nvidia-smi, Bandbreite in GB/s. Ohne Kennung oder nvidia-smi: {"gbs": None, "grund": ...}."""
    import subprocess

    puffer = c.create_string_buffer(64)
    n = int(lib.u7g_karte_kennung(int(karte), puffer, 64)) if hasattr(lib, "u7g_karte_kennung") else 0
    if n <= 0:
        return {"gbs": None, "grund": "Kennung der Karte unbekannt (ggml ohne device_id)"}
    kennung = puffer.value.decode("ascii", "replace")
    try:
        r = subprocess.run(["nvidia-smi", "-i", kennung, "--query-gpu=pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=20, check=False)
        gen, breite, breite_max = (int(x) for x in r.stdout.strip().splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as f:
        return {"kennung": kennung, "gbs": None, "grund": f"nvidia-smi ohne Linkwerte ({type(f).__name__})"}
    return {"kennung": kennung, "gen": gen, "breite": breite, "breite_max": breite_max,
            "gbs": round(PCIE_LANE_GBS.get(gen, 0.0) * breite, 2), "grund": "nvidia-smi"}


def moe_cache_auto(tempo: dict[str, Any], link: dict[str, Any] | None) -> tuple[Any, str]:
    """(Wert für ggml_moe_cache, Grund): vorgegeben bleibt vorgegeben; ohne Angabe "frei", wenn der Kartenbus mindestens
    MOE_CACHE_LINK_GBS schafft, sonst aus (die CPU rechnet die Experten im RAM)."""
    w = tempo.get("ggml_moe_cache")
    if w is not None:
        return w, "vorgegeben"
    if not link or link.get("gbs") is None:
        return None, "aus: Bandbreite des Kartenbusses unbekannt (" + str((link or {}).get("grund")) + ")"
    if link["gbs"] >= MOE_CACHE_LINK_GBS:
        return "frei", f"frei: Kartenbus {link['gbs']} GB/s (PCIe Gen{link['gen']} x{link['breite']}) >= {MOE_CACHE_LINK_GBS}"
    return None, (f"aus: Kartenbus {link['gbs']} GB/s (PCIe Gen{link['gen']} x{link['breite']}) < {MOE_CACHE_LINK_GBS}, die CPU rechnet "
                  "die Experten im RAM schneller (Messung 12.12.2026)")


def op_offload_auto(tempo: dict[str, Any], link: dict[str, Any] | None, cpu_moe: int, cache_mib: int) -> tuple[int, str]:
    """(Wert für u7g_op_offload_setzen, Grund): Tempo ggml_op_offload True/False bleibt; ohne Angabe aus, wenn Experten ohne
    Expertencache im RAM liegen (cpu_moe > 0) und der Kartenbus unter MOE_CACHE_LINK_GBS bleibt (oder unbekannt ist) -- sonst trägt
    ggml-cuda ab 32 Token je Stapel die Experten über den Bus (12.12.2026, BF16, Karte 1: 31 Token 63,7 Token/s, 32 Token 14,0);
    sonst die Vorgabe von llama.cpp (-1)."""
    w = tempo.get("ggml_op_offload")
    if w is not None:
        return (1 if w else 0), "vorgegeben"
    if cache_mib or int(cpu_moe) <= 0:
        return -1, "Vorgabe llama.cpp: keine Experten ohne Cache im RAM"
    gbs = (link or {}).get("gbs")
    if gbs is not None and gbs >= MOE_CACHE_LINK_GBS:
        return -1, f"Vorgabe llama.cpp: Kartenbus {gbs} GB/s >= {MOE_CACHE_LINK_GBS}"
    return 0, (f"aus: {int(cpu_moe)} Schichten mit Experten im RAM, Kartenbus {gbs} GB/s < {MOE_CACHE_LINK_GBS} -- der Prefill rechnet "
               "sie auf der CPU statt sie über den Bus zu tragen")


#: Vorlauf nach dem Laden (Token): ein Prefill mit mindestens 32 Token baut den Graphen der Stapelgröße und berührt die Expertenseiten im
#: RAM; gemessen 12.12.2026, Qwen3.6-35B-A3B BF16, Karte 1: erste Antwort Prefill 19,4 Token/s ohne, 74,7 mit Vorlauf 40 (1,6 s beim Laden)
VORLAUF_TOKEN = 40
VORLAUF_TEXT = "Hallo Welt, wie geht es dir heute? Hello world, how are you today? "


def vorlauf_token(tempo: dict[str, Any]) -> int:
    """Token des Vorlaufs: Tempo ggml_vorlauf ("aus" oder 0 aus, Zahl), ohne Angabe VORLAUF_TOKEN."""
    w = tempo.get("ggml_vorlauf")
    if w is None:
        return VORLAUF_TOKEN
    if isinstance(w, str) and w.strip().lower() in ("aus", "nein", "0", ""):
        return 0
    return max(0, int(w))


#: Vorwärmen des Expertencaches nach dem Laden (Tempo ggml_moe_vorwaermen, beim Ringpuffer standardmäßig 512): Token eines
#: gemischten Texts einzeln über den Schrittweg, denn nur der Decodeweg füllt den Cache -- nach dem Vorlauf-Prefill stehen die Zähler
#: klein/gross auf 0 (qwen4 Q4_K_M, Ring mit MTP, Karte 0, 15.12.2026, Beleg reihe2/b-mtp-diag.json). Anlass: der erste Durchgang
#: einer Frage traf dort mit Quote 0,89 (4.075 Fehlgriffe, 7,23 GiB nachgeladen), der zweite mit 0,98 (800 Fehlgriffe).
MOE_VORWAERM_TEXT = (
    "Erkläre kurz, wie ein Mixture-of-Experts-Modell arbeitet: Ein Router wählt je Token wenige Experten aus, die übrigen bleiben "
    "ungenutzt. Die Rechnung ist dadurch billig, der Speicherbedarf aber hoch. Antworte sachlich, in ganzen Sätzen und auf Deutsch.\n"
    "Write a short summary of the following report in English. The team measured throughput, latency and memory use on two "
    "graphics cards and compared the results with the previous release.\n"
    "```python\ndef fibonacci(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
    "print([fibonacci(i) for i in range(10)])\n```\n"
    "17 * 23 = 391; 2^10 = 1024; sqrt(144) = 12; 3.14159 * 2 = 6.28318; 15 % 4 = 3.\n"
    "- Punkt eins: Daten laden\n- Punkt zwei: prüfen\n- Punkt drei: speichern\n"
    '{"name": "Probe", "werte": [1, 2, 3], "aktiv": true, "zeit": "2026-12-15T19:45:00+01:00"}\n'
    "Bonjour, comment allez-vous · Hola, ¿qué tal? Ciao, come stai?\n")


def moe_vorwaermen_token(tempo: dict[str, Any]) -> int:
    """Token des Vorwärmens: Tempo ggml_moe_vorwaermen (None, False, "aus" oder 0 aus; sonst eine ganze Zahl ab 1), sonst
    Uds7ModellFehler."""
    w = tempo.get("ggml_moe_vorwaermen")
    if w is None or w is False:
        return 0
    if isinstance(w, str):
        s = w.strip().lower()
        if s in ("aus", "nein", "0", ""):
            return 0
        if s.isdecimal():
            return int(s)
    elif isinstance(w, int) and not isinstance(w, bool) and w >= 0:
        return int(w)
    raise Uds7ModellFehler(f"ggml_moe_vorwaermen {w!r}: 'aus' oder eine ganze Zahl ab 1")


def moe_vorwaermen(gm: Any, n: int, n_ctx: int, cache_an: bool) -> dict[str, Any]:
    """Expertencache vorwärmen: höchstens n Token (und n_ctx − 1) aus `MOE_VORWAERM_TEXT` -- das erste als Prefill (leert den Kontext),
    die übrigen je einzeln über `schritt`. Liefert den Ladestand-Eintrag `moe_vorwaermen` mit Token, Zeit (getrennt vom übrigen Laden)
    und den Cachezählern vor und nach dem Vorwärmen. Ohne Vorgabe oder ohne Expertencache geschieht nichts (Grund im Eintrag). Die
    nächste Antwort leert den Kontext wieder (u7g_prefill bzw. u7s_erzeugen), das Vorwärmen ändert also keine Antwort."""
    if n <= 0:
        return {"token": 0, "s": 0.0, "grund": "aus (Vorgabe)"}
    if not cache_an:
        return {"token": 0, "s": 0.0, "grund": "aus: ohne Expertencache"}
    grundlage = [int(t) for t in gm.tok.kodieren(MOE_VORWAERM_TEXT)]
    if not grundlage:
        return {"token": 0, "s": 0.0, "grund": "aus: Vorwärmtext ergibt keine Token"}
    ziel = max(1, min(int(n), int(n_ctx) - 1))
    ids = (grundlage * (1 + ziel // len(grundlage)))[:ziel]
    vorher = gm.moe_cache_zaehler()
    t0 = time.perf_counter()
    gm.prefill(ids[:1])
    for t in ids[1:]:
        gm.schritt(t)
    s = time.perf_counter() - t0
    return {"token": len(ids), "s": round(s, 3), "grund": "vorgegeben", "text_token": len(grundlage),
            "zaehler_vorher": vorher, "zaehler_nachher": gm.moe_cache_zaehler()}


#: CPU-Anteil der Fehlgriffe des Expertencaches (upstream moe_cache_cpu_share, [EXPERIMENTAL]): Setzer und Leser im Host ohne neue
#: Fassungsnummer (Kern-), deshalb optional gebunden; ein älterer Host ohne die Symbole lehnt einen Anteil > 0 ab
MOE_CPU_ANTEIL_SYMBOLE = (("u7g_moe_cache_cpu_anteil_setzen", None, [c.c_float]), ("u7g_moe_cache_cpu_anteil", c.c_float, []))


def moe_cpu_anteil_vorgabe(tempo: dict[str, Any], cache_mib: int) -> tuple[float, str]:
    """(Anteil, Grund) für `u7g_moe_cache_cpu_anteil_setzen` aus Tempo ggml_moe_cpu_anteil: None oder 0 = jeder Fehlgriff wird
    hochgeladen (bisheriger Weg); eine Zahl in (0, 1] = sobald der Cache voll ist, rechnet die CPU diesen Anteil der Fehlgriffe aus
    den Host-Experten, die Karte gleichzeitig die Treffer -- kein Bustransport für diese Fehlgriffe, dafür sucht der Cache auf dem
    Host (eine Synchronisation je Schicht). Ein Anteil ohne Expertencache ist ein Fehler, kein stiller Rückfall. Gemessen 22.12.2026
    (Qwen4 Q4_K_M, Karte 0): Anteil 1,0/0,9 erzeugt langsamer als Anteil 0 -- verworfen beim Erzeugen, bleibt als Schalter, keine
    automatische Wahl."""
    w = tempo.get("ggml_moe_cpu_anteil")
    if w is None or w is False or w == "aus":
        return 0.0, "aus: Fehlgriffe werden hochgeladen"
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not (0.0 <= float(w) <= 1.0):
        raise Uds7ModellFehler(f"ggml_moe_cpu_anteil {w!r}: None, \"aus\" oder eine Zahl von 0 bis 1")
    if float(w) == 0.0:
        return 0.0, "vorgegeben: 0 (Fehlgriffe werden hochgeladen)"
    if not cache_mib:
        raise Uds7ModellFehler(f"ggml_moe_cpu_anteil {w!r}: braucht den Expertencache (ggml_moe_cache \"frei\" oder MiB)")
    return float(w), "vorgegeben"


UBATCH_SYMBOLE = (("u7g_ubatch_setzen", None, [c.c_int]), ("u7g_ubatch", c.c_int, []))


def ubatch_vorgabe(tempo: dict[str, Any]) -> tuple[int, str]:
    """(Wert für u7g_ubatch_setzen, Grund) aus Tempo ggml_ubatch: None = 0 (Vorgabe min(ggml_batch, 512)); sonst eine ganze Zahl
    von 1 bis ggml_batch (Teilschritt des Prefills). Liegen Experten mit op_offload im RAM, trägt ggml-cuda sie je Teilschritt über
    den Bus; ein größerer Teilschritt teilt diese Fracht auf mehr Token, kostet aber Rechenpuffer auf der Karte (Reserve). Gemessen:
    noch nicht (UNVERIFIED), deshalb keine automatische Wahl."""
    w = tempo.get("ggml_ubatch")
    if w is None:
        return 0, "Vorgabe: min(ggml_batch, 512)"
    batch = int(tempo.get("ggml_batch") or BATCH)
    if isinstance(w, bool) or not isinstance(w, int) or not 1 <= w <= batch:
        raise Uds7ModellFehler(f"ggml_ubatch {w!r}: None oder eine ganze Zahl von 1 bis ggml_batch ({batch})")
    return int(w), "vorgegeben"


PROMPTWEG_SYMBOLE = (("u7g_promptweg_setzen", None, [c.c_int]), ("u7g_promptweg", c.c_int, []))
SWA_SYMBOLE = (("u7g_swa_full_setzen", None, [c.c_int]), ("u7g_swa_full", c.c_int, []))
#: Verteilung auf mehrere Karten (24.12.2026, ohne neue Fassung): Liste mit Anteilen, Belegung nach dem Laden, Speichertempo je Karte
KARTEN_SYMBOLE = (("u7g_karten_setzen", c.c_int, [c.c_void_p, c.c_void_p, c.c_int]),
                  ("u7g_karten_belegung", c.c_int, [c.c_int64, c.c_void_p, c.c_void_p, c.c_int]),
                  ("u7g_karte_tempo", c.c_double, [c.c_int]))
#: gemeinsamer Prompt-Anfang (23.12.2026, ohne neue Fassung): u7g_prefill_wieder(kontext, ids, n), u7g_prefill_wieder_info(kontext, aus, 3)
WIEDER_SYMBOLE = (("u7g_prefill_wieder", c.c_int, [c.c_int64, c.c_void_p, c.c_int]),
                  ("u7g_prefill_wieder_info", c.c_int, [c.c_int64, c.c_void_p, c.c_int]),
                  ("u7g_prefill_wieder_vergessen", None, [c.c_int64]))
#: Grund im MTP-Weg: uds7_spec (u7s_erzeugen) leert den Speicher und rechnet den Prompt immer ganz neu
MTP_WIEDER_GRUND = "MTP-Weg (uds7_spec) rechnet den Prompt ganz neu"
#: Gründe des vollen Neurechnens aus u7g_prefill_wieder_info
WIEDER_GRUENDE = {0: None, 1: "Speicher lehnt teilweises Entfernen ab (rekurrent/hybrid)", 2: "SWA-Fenster vor der Abweichung fehlt",
                  3: "llama.cpp ohne llama_memory_seq_rm/seq_pos_min/model_n_swa", 4: "gemeinsamer Anfang kürzer als ein Teilschritt"}


def prompt_wieder_vorgabe(tempo: dict[str, Any], lib: Any) -> tuple[bool, str]:
    """(an, Grund) für Tempo ggml_prompt_wieder: None/False/0/'aus' = aus (Vorgabe), True/1/'an' = an, wenn der Host
    u7g_prefill_wieder kennt. Vorgabe aus (23.12.2026): mit der Wiederverwendung wich gemma4 auf Karte 1 in einer Chatfolge um bis zu
    8,03 ab (43/48), weil die übernommenen Token in anderen Teilschritten entstanden waren; der Host übernimmt seitdem nur bis zur
    Teilschrittgrenze (Grund 4 darunter), die Gleichheit für alle Fälle ist noch nicht belegt."""
    w = tempo.get("ggml_prompt_wieder")
    if w is None:
        return False, "Vorgabe: aus"
    if w in (False, 0, "aus"):
        return False, "Tempo ggml_prompt_wieder aus"
    if w not in (True, 1, "an"):
        raise Uds7ModellFehler(f"ggml_prompt_wieder {w!r}: None, 'an' oder 'aus'")
    if not hasattr(lib, "u7g_prefill_wieder"):
        return False, "Host ohne u7g_prefill_wieder"
    return True, "vorgegeben"


def swa_ubatch(lib: Any, tempo: dict[str, Any]) -> int | None:
    """Teilschritt des kleinen SWA-Caches für `kontext_bedarf` oder None (voller SWA-Cache): Tempo ggml_swa_full True = voll; ohne
    Angabe klein wie llama-server/Ollama (common.h swa_full = false), wenn der Host u7g_swa_full_setzen kennt (23.12.2026: Gemma4-12B
    mit vollem SWA-Cache 11,1 statt 9,0 GB, 43,5 statt 49,8 Token/s gegen Ollama ohne Entwurf); ein älterer Host rechnet voll."""
    if tempo.get("ggml_swa_full") or not hasattr(lib, "u7g_swa_full_setzen"):
        return None
    return ubatch_vorgabe(tempo)[0] or min(int(tempo.get("ggml_batch") or BATCH), 512)


def promptweg_vorgabe(tempo: dict[str, Any], cache_mib: int) -> tuple[int, str]:
    """(Wert für u7g_promptweg_setzen, Grund) aus Tempo ggml_promptweg: None/0/"aus" = 0 (aus, Vorgabe); sonst eine ganze Zahl
    ab 2 -- Prompts mit 2 bis n-1 Token rechnen ohne Expertencache und ohne op_offload (Experten im RAM auf der CPU), ab n und beim
    Erzeugen wie bisher. Nur mit ggml_moe_cache. Anlass 22.12.2026: im Cache-Weg kam der Prefill kurzer Prompts auf 100-130 statt
    rund 400 Token/s der Vorgabe (Qwen4); Tempo des Wegs selbst UNVERIFIED, deshalb keine automatische Wahl."""
    w = tempo.get("ggml_promptweg")
    if w is None or w == "aus" or w == 0:
        return 0, "Vorgabe: aus"
    if isinstance(w, bool) or not isinstance(w, int) or w < 2:
        raise Uds7ModellFehler(f"ggml_promptweg {w!r}: None, 'aus' oder eine ganze Zahl ab 2")
    if not cache_mib:
        raise Uds7ModellFehler(f"ggml_promptweg {w}: nur mit Expertencache (ggml_moe_cache)")
    return int(w), "vorgegeben"


def moe_cache_vorgabe(tempo: dict[str, Any]) -> tuple[int, int]:
    """(mib, reserve_mib) für `u7g_moe_cache_setzen` aus der Vorgabe: None/0/"aus" aus, "frei" (oder -1) nach freiem
    Kartenspeicher, sonst feste Größe in MiB."""
    w = tempo.get("ggml_moe_cache")
    reserve = tempo.get("ggml_moe_cache_reserve_mib")
    reserve = MOE_CACHE_RESERVE_MIB if reserve is None else int(reserve)
    if reserve < 0:
        raise Uds7ModellFehler(f"ggml_moe_cache_reserve_mib {reserve}: nicht negativ")
    if w is None or w is False or w == 0 or w == "aus":
        return 0, reserve
    if w == "frei" or w == -1:
        return -1, reserve
    if isinstance(w, bool) or not isinstance(w, int) or w < 0:
        raise Uds7ModellFehler(f"ggml_moe_cache {w!r}: None, \"frei\" oder MiB > 0")
    return int(w), reserve


#: Vorgaben des Ringwegs (ggml_moe_quelle "ring"): Vorwärmen des Expertencaches mit 512 Token und Cache-Reserve
#: 1024 MiB statt `MOE_CACHE_RESERVE_MIB`, nur wo die Vorgabe den Wert offen lässt (None); ein gesetzter Wert, auch "aus" oder 0, bleibt.
#: Der Vorgabeweg (ohne "ring") bleibt unverändert. Gemessen Reihe 4 (qwen4 Q4_K_M, Ring mit MTP n 1, Karte 0, an 6 Kerne gebunden, je
#: 3 Läufe, Kennzahl A = Summe Token / Summe Erzeugungszeit): mit beiden 81,13 Token/s (Spanne 3,30), Ring ohne beides 65,80 (Spanne
#: 4,93), privat höchstens 19.584 MiB; Gleichstand mit dem Vorgabeweg UNVERIFIED (Bezug 14.12. ungebunden 82,93).
#: Cache-Weg auf 16-GB-Karten (Entscheidung der ): größerer Teilschritt des Prefills als Vorgabe, wenn der Aufrufer
#: weder ggml_batch noch ggml_ubatch noch ggml_moe_cache_reserve_mib setzt. Gemessen 22.12.2026 (Karte 0, RTX 5060 Ti 16 GB, gegen
#: Teilschritt 128): Qwen4 7626 Token Prefill 344 -> 1156-1172, Eigenmodell 11080 Token 680 -> 2528-2535 Token/s, Erzeugen gleich;
#: rentabilitaet.abwaegen (Rundenzeit Prompt + 256 Token): Gewinn lange Runde 63,5 %, Verlust kurze Runde 5,1 % bzw. 0,8 %, rentabel
#: (Beleg beleg-ub1024-rentabilitaet-20261222.kiz). Andere Kartengrößen ungemessen: dort bleibt es bei der bisherigen Vorgabe
CACHE_TEILSCHRITT_VORGABEN: dict[str, int] = {"ggml_batch": 1024, "ggml_ubatch": 1024, "ggml_moe_cache_reserve_mib": 2048}
CACHE_TEILSCHRITT_KARTE_GIB = (15.0, 17.0)   # Gesamtspeicher der Karte, für den die Vorgabe gemessen ist (16-GB-Klasse)


def cache_teilschritt_vorgaben(tempo: dict[str, Any], cache_mib: int, karte_gesamt_bytes: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """(Tempo, Vermerk): im Cache-Weg (cache_mib != 0) auf einer Karte der 16-GB-Klasse die `CACHE_TEILSCHRITT_VORGABEN`, wenn keiner
    der drei Werte vorgegeben ist; sonst das Tempo unverändert und der Grund im Vermerk. Das übergebene Tempo bleibt unberührt."""
    gib = karte_gesamt_bytes / 2**30
    if not cache_mib:
        return tempo, {"gesetzt": False, "grund": "ohne Expertencache"}
    if any(tempo.get(k) is not None for k in CACHE_TEILSCHRITT_VORGABEN):
        return tempo, {"gesetzt": False, "grund": "vorgegeben"}
    if not CACHE_TEILSCHRITT_KARTE_GIB[0] <= gib < CACHE_TEILSCHRITT_KARTE_GIB[1]:
        return tempo, {"gesetzt": False, "grund": f"Karte {gib:.1f} GiB: ungemessen, bisherige Vorgabe"}
    return {**tempo, **CACHE_TEILSCHRITT_VORGABEN}, {"gesetzt": True, "grund": "Cache-Weg 16-GB-Karte (gemessen 22.12.2026)",
                                                     **CACHE_TEILSCHRITT_VORGABEN}


#: Teilschritt ohne Expertencache, wenn das Modell ganz auf der Karte liegt (Auftrag der ): gemessen auf Karte 1
#: (RTX 5060 Ti 16 GB, PCIe Gen4 x4), Qwen3.6-35B-A3B UD-Q3_K_S, Vorgabe cpu_moe 0 / ub 128 gegen batch+ubatch 1024 (der Lader legt dann
#: selbst 1 Schicht Experten in den RAM): 7615 Token Prefill 1663 -> 3263 Token/s, kurz 578 -> 583, Erzeugen 96,5 -> 95,7 bzw.
#: 102,1 -> 102,9; rentabilitaet.abwaegen (Rundenzeit Prompt + 256 Token): Gewinn lange Runde 30,71 %, kurze Runde 0,78 % schneller,
#: rentabel (Beleg beleg-ub1024-ganz-karte-rentabilitaet-20261222.kiz). Nur 16-GB-Klasse und nur, wenn weder batch/ubatch noch
#: cpu_moe noch die Kartenreserve vorgegeben sind. Gegenmessung Karte 0 am 23.12.2026: mit 2 Schichten im RAM langsamer und ungenauer
#: (siehe `laden`), deshalb nur noch, wenn das Modell auch mit 1024 ganz auf der Karte bleibt
GANZ_TEILSCHRITT_VORGABEN: dict[str, int] = {"ggml_batch": 1024, "ggml_ubatch": 1024}
#: Zweite Wahl für MoE-Modelle, wenn 1024 nicht ganz auf die Karte passt, 256 aber schon. Gemessen 23.12.2026, Karte 0, Qwen3.6-35B-A3B
#: UD-Q3_K_S, je zweimal: rund 7630 Token Prefill 1705/1717 -> 2262/2244 Token/s, Erzeugen gleich (98), kurz gleich bei gleichem
#: Kartentakt (rund 86 Token/s bei 1,8 GHz, 99 bei 2,45 GHz), 24 von 24 Aufgaben richtig, VRAM-Spitze +124 MiB
GANZ_TEILSCHRITT_KLEIN: dict[str, int] = {"ggml_batch": 256, "ggml_ubatch": 256}


def ganz_teilschritt_vorgaben(tempo: dict[str, Any], cache_mib: int, karte_gesamt_bytes: int,
                              cpu_moe_auto: Callable[[], int],
                              cpu_moe_klein: Callable[[], int] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """(Tempo, Vermerk): ohne Expertencache (cache_mib == 0) auf einer Karte der 16-GB-Klasse die `GANZ_TEILSCHRITT_VORGABEN`, wenn das
    Modell auch mit diesen Vorgaben ganz auf der Karte liegt (`cpu_moe_auto()` == 0, aufgerufen nur, wenn alles andere passt) und
    weder ggml_batch, ggml_ubatch, ggml_cpu_moe noch ggml_reserve_gb vorgegeben sind; passt es nur mit `GANZ_TEILSCHRITT_KLEIN`
    (`cpu_moe_klein()` == 0), diese; sonst das Tempo unverändert (dasselbe Objekt)."""
    gib = karte_gesamt_bytes / 2**30
    if cache_mib:
        return tempo, {"gesetzt": False, "grund": "Expertencache (eigene Vorgabe cache_teilschritt)"}
    if any(tempo.get(k) is not None for k in ("ggml_batch", "ggml_ubatch", "ggml_cpu_moe", "ggml_reserve_gb")):
        return tempo, {"gesetzt": False, "grund": "vorgegeben"}
    if not CACHE_TEILSCHRITT_KARTE_GIB[0] <= gib < CACHE_TEILSCHRITT_KARTE_GIB[1]:
        return tempo, {"gesetzt": False, "grund": f"Karte {gib:.1f} GiB: ungemessen, bisherige Vorgabe"}
    n = int(cpu_moe_auto())
    if n != 0 and cpu_moe_klein is not None and int(cpu_moe_klein()) == 0:
        return {**tempo, **GANZ_TEILSCHRITT_KLEIN}, {"gesetzt": True, "grund": f"ganz auf der Karte nur mit 256, mit 1024 cpu_moe {n} "
                                                     "(gemessen 23.12.2026)", **GANZ_TEILSCHRITT_KLEIN}
    if n != 0:
        return tempo, {"gesetzt": False, "grund": f"mit batch/ubatch 1024 nicht ganz auf der Karte (cpu_moe {n})"}
    return {**tempo, **GANZ_TEILSCHRITT_VORGABEN}, {"gesetzt": True, "grund": "ganz auf der Karte, 16-GB-Karte (gemessen 22.12.2026)",
                                                    **GANZ_TEILSCHRITT_VORGABEN}


RING_VORGABEN: dict[str, int] = {"ggml_moe_vorwaermen": 512, "ggml_moe_cache_reserve_mib": 1024}
RING_VORGABE_GRUND = "Vorgabe des Ringwegs (Reihe 4, 15.12.2026)"


def ring_vorgaben(tempo: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(Tempo, Vermerk): mit ggml_moe_quelle "ring" die offenen (None) Werte aus `RING_VORGABEN` gesetzt, sonst das Tempo unverändert
    und ein leerer Vermerk. Das übergebene Tempo bleibt unberührt. Vermerk je Wert aus `RING_VORGABEN`: {"wert", "grund"} mit Grund
    `RING_VORGABE_GRUND` (aus der Vorgabe gesetzt) oder "vorgegeben" (vom Aufrufer gesetzt)."""
    if tempo.get("ggml_moe_quelle") != "ring":
        return tempo, {}
    offen = {k: v for k, v in RING_VORGABEN.items() if tempo.get(k) is None}
    vermerk = {k: {"wert": offen[k], "grund": RING_VORGABE_GRUND} if k in offen else {"wert": tempo.get(k), "grund": "vorgegeben"}
               for k in RING_VORGABEN}
    return ({**tempo, **offen} if offen else tempo), vermerk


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
    # geteilt (Teilarchive): ab Host-Fassung 16 als Teilansichten nacheinander abgebildet -- nur wenn jeder Teil an 64 KiB ausgerichtet
    # liegt (`ablage.ausgerichtet` vom Konverter), sonst zählt er wie gepackt
    gepackt = sorted(str(e["name"]) for e in exps if (e.get("ablage") or {}).get("art") != ABLAGE_ROH
                     or ("teile" in e and not (e.get("ablage") or {}).get("ausgerichtet")))
    if wahl is None:
        return "gepinnt", gepackt
    if wahl != "gepinnt" and (gepackt or not exps):
        raise Uds7ModellFehler(f"ggml_moe_quelle {wahl}: {len(gepackt)} Expertentensoren nicht roh abgelegt"
                               f"{' (' + gepackt[0] + ' …)' if gepackt else ' (keine Expertentensoren)'} -- neu konvertieren")
    return str(wahl), gepackt


#: Reserve des Arbeitsspeichers, die nach dem Kopieren der sonst abgebildeten Tensoren frei bleiben muss (Vorgabe `ggml_abbild`).
#: Gemessen 12.12.2026 an qwen4:35b-a3b Q4_K_M (cpu_moe 12, 20,0 GB abgebildet): mit Kopie liegt der Prozess nach dem Laden bei
#: 20,2 GB Arbeitssatz, die Spitze beim Laden 4,4 GB darüber (24,6 GB); 16 GB Reserve decken diese Spitze, das System und einen
#: zweiten Lauf daneben -- derselbe Wert wie `lader.TEMPO_VORGABE['ram_reserve_gb']` für den eigenen Rechenweg.
ABBILD_RESERVE_GB = 16.0
#: Blockgröße und Fäden für das Vorwärmen des Datei-Abbilds
VORWAERM_BLOCK = 16 * 2**20
VORWAERM_FAEDEN = 8


def abbild_bytes(eintraege: Iterable[dict[str, Any]], cpu_moe: int) -> tuple[int, list[str]]:
    """(Bytes, Archive) der Tensoren, die der Host als Datei-Abbild nimmt statt sie zu kopieren: roh abgelegt (`ABLAGE_ROH`, geteilt
    nur an 64 KiB ausgerichtet wie in `moe_quelle`) und im Arbeitsspeicher -- Experten der Schichten unter `cpu_moe` und roh abgelegte
    Nicht-Experten (get_rows-Tabellen wie per_layer_token_embd). qwen4 bei cpu_moe 12: 20.000.575.488 B, gleich bytes_datei_abbild."""
    b, archive = 0, set()
    for e in eintraege:
        name, abl = str(e.get("name", "")), e.get("ablage") or {}
        if abl.get("art") != ABLAGE_ROH or ("teile" in e and not abl.get("ausgerichtet")):
            continue
        if name.endswith("_exps.weight") and not (name.startswith("blk.") and int(name.split(".")[1]) < int(cpu_moe)):
            continue
        b += int(e["bytes"])
        archive.update(str(x["archiv"]) for x in e["teile"]) if "teile" in e else archive.add(str(e["archiv"]))
    return b, sorted(archive)


def abbild_waehlen(vorgabe: Any, abbild_b: int, ram_frei: int | None, reserve_b: int) -> tuple[bool, bool, str]:
    """(kopieren, vorwärmen, Grund) für die Tensoren aus `abbild_bytes`. Vorgabe False = kopieren, True = Abbild, "vorwaermen" =
    Abbild mit Vorwärmen; None = kopieren, wenn danach noch `reserve_b` frei bleibt (schnell ab der ersten Antwort, Laden länger),
    sonst Abbild mit Vorwärmen (die Seiten liegen vor der ersten Antwort im Dateicache). Ohne bekannten freien Speicher: Abbild."""
    gb = lambda x: f"{x / 1e9:.1f} GB"
    if vorgabe is False:
        return True, False, "vorgegeben: kopieren (ggml_abbild=false)"
    if vorgabe is True:
        return False, False, "vorgegeben: Datei-Abbild (ggml_abbild=true)"
    if vorgabe == "vorwaermen":
        return False, True, "vorgegeben: Datei-Abbild mit Vorwärmen (ggml_abbild=vorwaermen)"
    if vorgabe is not None:
        raise Uds7ModellFehler(f"ggml_abbild {vorgabe!r}: None, false, true oder \"vorwaermen\"")
    if abbild_b <= 0:
        return False, False, "nichts abgebildet (keine roh abgelegten Tensoren im Arbeitsspeicher)"
    if ram_frei is None:
        return False, True, f"Datei-Abbild mit Vorwärmen: freier Arbeitsspeicher unbekannt ({gb(abbild_b)} abgebildet)"
    rest = int(ram_frei) - int(abbild_b)
    if rest >= reserve_b:
        return True, False, f"kopieren: frei {gb(ram_frei)}, Kopie {gb(abbild_b)}, Rest {gb(rest)} >= Reserve {gb(reserve_b)}"
    return False, True, (f"Datei-Abbild mit Vorwärmen: frei {gb(ram_frei)}, Kopie {gb(abbild_b)}, Rest {gb(rest)} < Reserve "
                         f"{gb(reserve_b)}")


def abbild_vorwaermen(pfade: Iterable[str | os.PathLike[str]], *, faeden: int = VORWAERM_FAEDEN,
                      block: int = VORWAERM_BLOCK) -> dict[str, Any]:
    """Archive einmal ganz lesen (je Datei ein Faden, Blöcke zu `block` Byte), damit das Datei-Abbild des Hosts beim ersten Rechnen
    aus dem Dateicache des Systems kommt statt von der Platte. Fehlende Dateien werden genannt, nicht gelesen."""
    from concurrent.futures import ThreadPoolExecutor

    pfade = [Path(x) for x in pfade]
    da = [x for x in pfade if x.is_file()]

    def lesen(x: Path) -> int:
        n = 0
        with x.open("rb", buffering=0) as f:
            puffer = bytearray(block)
            while k := f.readinto(puffer):
                n += k
        return n

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, int(faeden))) as ex:
        n = sum(ex.map(lesen, da))
    return {"dateien": len(da), "bytes": n, "s": round(time.perf_counter() - t0, 3), "fehlend": [str(x) for x in pfade if not x.is_file()]}


def moe_cache_zaehler_lesen(werte: Sequence[int]) -> dict[str, Any]:
    """Die neun Zähler von `u7g_moe_cache_zaehler` als Wörterbuch mit Trefferquote."""
    w = [int(x) for x in werte]

    def teil(t: int, f: int, b: int) -> dict[str, Any]:
        return {"treffer": t, "fehlgriffe": f, "bytes_geladen": b, "quote": round(t / (t + f), 6) if t + f else None}

    return {"klein": teil(w[0], w[1], w[2]), "gross": teil(w[3], w[4], w[5]), "slots": w[6], "bytes_host_experten": w[7],
            "cache_bytes": w[8]}


#: Satz der Zeitmessung von Host Fassung 14 (160 Byte, wie struct ZeitSatz in uds7_ggml.cpp)
ZEIT_SATZ = np.dtype([("ns", "<i8"), ("vor_ns", "<i8"), ("op", "<i4"), ("n_knoten", "<i4"), ("typ0", "<i4"), ("frei", "<i4"),
                      ("bytes_src0", "<u8"), ("bytes_dst", "<u8"), ("ne_src0", "<i8", (4,)), ("ids_n", "<i8"), ("name", "S48"),
                      ("op_desc", "S24")])
ZEIT_MODI = {"knoten": 1, "grenzen": 2}
#: Knoten ohne Kernel (ggml-cuda überspringt sie): ihre Abschnittszeit ist die Grundlast je Abschnitt (Nachfragen, Synchronisieren)
ZEIT_OHNE_KERNEL = ("VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE", "NONE")


def zeit_modus(tempo: dict[str, Any]) -> tuple[int, str]:
    """Tempo ggml_zeit (None = aus, 'knoten', 'grenzen') und ggml_zeit_grenzen (Namensanfänge) -> (modus, grenzen für den Host)."""
    w = tempo.get("ggml_zeit")
    if w is None:
        return 0, ""
    if not isinstance(w, str) or w not in ZEIT_MODI:
        raise Uds7ModellFehler(f"ggml_zeit {w!r}: erlaubt None, 'knoten', 'grenzen'")
    if w == "knoten":
        return 1, ""
    g = tempo.get("ggml_zeit_grenzen") or []
    if not g or any((not isinstance(x, str)) or (not x) or "," in x for x in g):
        raise Uds7ModellFehler("ggml_zeit 'grenzen' braucht ggml_zeit_grenzen: Liste nicht leerer Namensanfänge ohne Komma")
    return 2, ",".join(g)


def zeit_saetze_lesen(roh: bytes) -> list[dict[str, Any]]:
    """Rohe Sätze (je 160 Byte) als Liste von Wörterbüchern."""
    if len(roh) % ZEIT_SATZ.itemsize:
        raise Uds7ModellFehler(f"Zeitmessung: {len(roh)} Byte sind kein Vielfaches von {ZEIT_SATZ.itemsize}")
    a = np.frombuffer(roh, dtype=ZEIT_SATZ)
    return [{"ns": int(x["ns"]), "vor_ns": int(x["vor_ns"]), "op": int(x["op"]), "n_knoten": int(x["n_knoten"]),
             "op_desc": x["op_desc"].decode("utf-8", "replace"), "name": x["name"].decode("utf-8", "replace"),
             "bytes_src0": int(x["bytes_src0"]), "bytes_dst": int(x["bytes_dst"]), "ne_src0": [int(v) for v in x["ne_src0"]],
             "ids_n": int(x["ids_n"])} for x in a]


def _zeit_bytes(s: dict[str, Any]) -> int | None:
    """Gelesene Gewichtsbytes, wo bestimmbar: MUL_MAT_ID nur die gewählten Experten, MUL_MAT die Matrix, GET_ROWS die Zeilen."""
    if s["op_desc"] == "MUL_MAT_ID" and s["ne_src0"][2] > 0:
        return s["bytes_src0"] // s["ne_src0"][2] * s["ids_n"]
    if s["op_desc"] == "MUL_MAT":
        return s["bytes_src0"]
    if s["op_desc"] == "GET_ROWS":
        return s["bytes_dst"]
    return None


def zeit_auswerten(saetze: Sequence[dict[str, Any]], *, schritte: int) -> dict[str, Any]:
    """Zeitmessung je Op-Typ und je Schicht, je Rechenschritt (Token): ms, Anteil an der Summe der Abschnitte, netto ohne Grundlast
    (Median der Abschnitte ohne Kernel), Bytes und GB/s, wo bestimmbar. Schicht aus dem Namenssuffix -<n>, sonst die des Vorgängers
    („vorne“ vor der ersten); „<nach>“ (Rest von llama_decode) ohne Schicht. Lücken = Zeit zwischen den Abschnitten."""
    import re
    import statistics

    if schritte <= 0:
        raise Uds7ModellFehler("zeit_auswerten: schritte > 0")
    grund = [s["ns"] for s in saetze if s["op_desc"] in ZEIT_OHNE_KERNEL and s["n_knoten"] == 1]
    g = int(statistics.median(grund)) if grund else 0
    summe_ns = sum(s["ns"] for s in saetze) or 1
    je_op: dict[str, dict[str, Any]] = {}
    je_schicht: dict[str, dict[str, Any]] = {}
    schicht = "vorne"
    for s in saetze:
        d = s["op_desc"]
        e = je_op.setdefault(d, {"anzahl": 0, "ns": 0, "netto_ns": 0, "bytes": 0, "bytes_bekannt": True})
        e["anzahl"] += 1
        e["ns"] += s["ns"]
        e["netto_ns"] += 0 if d in ZEIT_OHNE_KERNEL else (s["ns"] if s["op"] < 0 else max(0, s["ns"] - g))
        b = _zeit_bytes(s)
        if b is None:
            e["bytes_bekannt"] = False
        else:
            e["bytes"] += b
        if s["op"] < 0:
            continue
        m = re.search(r"-(\d+)(?:\s|$)", s["name"])
        if m:
            schicht = m.group(1)
        z = je_schicht.setdefault(schicht, {"anzahl": 0, "ns": 0, "netto_ns": 0})
        z["anzahl"] += 1
        z["ns"] += s["ns"]
        z["netto_ns"] += 0 if d in ZEIT_OHNE_KERNEL else max(0, s["ns"] - g)
    ms = lambda ns: ns / 1e6 / schritte
    aus_op = {}
    for d, e in sorted(je_op.items(), key=lambda kv: -kv[1]["ns"]):
        r = {"anzahl": e["anzahl"], "ms_je_token": round(ms(e["ns"]), 6), "netto_ms_je_token": round(ms(e["netto_ns"]), 6),
             "anteil": e["ns"] / summe_ns}
        if e["bytes_bekannt"] and e["bytes"]:
            r["bytes_je_token"] = e["bytes"] // schritte
            r["gb_je_s_netto"] = round(e["bytes"] / e["netto_ns"], 3) if e["netto_ns"] else None
        aus_op[d] = r
    aus_schicht = {k: {"anzahl": v["anzahl"], "ms_je_token": round(ms(v["ns"]), 6), "netto_ms_je_token": round(ms(v["netto_ns"]), 6)}
                   for k, v in je_schicht.items()}
    luecken = sum(s["vor_ns"] for s in saetze)
    return {"schritte": schritte, "saetze": len(saetze), "grundlast_ns": g, "je_op": aus_op, "je_schicht": aus_schicht,
            "luecken_ms_je_token": round(ms(luecken), 6), "summe_ms_je_token": round(ms(sum(s["ns"] for s in saetze) + luecken), 6)}


def leser_zaehler_lesen(werte: Sequence[int]) -> dict[str, Any]:
    """Die elf Zähler von `u7g_leser_zaehler` (C2c): Leser des Expertencaches und Host-Suche, Zeiten in ms."""
    w = [int(x) for x in werte]
    return {"aufrufe": w[0], "stuecke": w[1], "bytes_gelesen": w[2], "warten_lesen_ms": round(w[3] / 1e6, 3),
            "warten_platz_ms": round(w[4] / 1e6, 3), "upload_ms": round(w[5] / 1e6, 3), "host_suchen": w[6],
            "host_suche_ms": round(w[7] / 1e6, 3), "faeden": w[8], "plaetze": w[9], "stueck_bytes": w[10]}


#: Rechenfäden der CPU, wenn sie Schichten rechnet (Schichtteilung): logische Kerne minus FAEDEN_ABZUG. Gemessen 12.12.2026 an
#: qwen3.8:27b (4 Schichten auf der CPU, 18 logische Kerne, MTP n 3): 4 (llama-Vorgabe) 14,7/24,0, 9 17,6/32,3, 14 18,2/34,7,
#: 18 17,6/34,0 Token/s ohne/mit Spekulation; Token in allen Fällen gleich
FAEDEN_ABZUG = 4


def faeden_vorgabe(w: Any, gpu_schichten: int, cpu_moe: int = 0, cpu: bool = False) -> int:
    """Tempo ggml_faeden: gesetzt = diese Zahl; sonst, sobald die CPU mitrechnet -- Schichtteilung (gpu_schichten >= 0), Experten
    im RAM ohne Expertencache (cpu_moe > 0) oder Gerät cpu --, logische Kerne - FAEDEN_ABZUG (mindestens 1); rechnet allein die
    Karte, 0 (Vorgabe von llama.cpp, wie bis Host-Fassung 16). ohne Angabe nahm llama.cpp 4 Fäden
    (GGML_DEFAULT_N_THREADS), Ollama 9; BF16-MoE auf Karte 1 damit 15,87 statt 20,37 Token/s (9 Fäden)."""
    if w:
        return int(w)
    if int(gpu_schichten) >= 0 or int(cpu_moe) > 0 or cpu:
        return max(1, (os.cpu_count() or 8) - FAEDEN_ABZUG)
    return 0


def mtp_vorgabe(w: Any, md: dict[str, Any], namen: Iterable[str], art: str) -> tuple[Any, str]:
    """(ggml_mtp, Grund): vorgegeben bleibt vorgegeben ("aus"/False = ohne, für bitgenaue Läufe); None = automatisch -- "eigen" für
    ein Modell mit eigener nextn-Schicht auf einer Karte, ohne Karte ohne (kein Gewinn). Dicht: qwen3.8:27b, 12.12.2026, Token aller
    6 Antworten ohne und mit Spekulation gleich bei n_max 3. MoE: Qwen3.6-35B-A3B
    BF16 weicht mit Spekulation nur an Gleichständen ab -- Frage 1 an Stelle 37 Abstand Top-1/Top-2 0,147 im Einzelschritt, der
    Stapelweg (Prüfung der Entwürfe) weicht dort bis 0,511 ab und kippt die Reihenfolge genau zum Token der Spekulation; die beiden
    anderen Fragen tokengleich. Die Abweichung ist also die des Stapelwegs, nicht der Spekulation."""
    if w is not None:
        return (None if w is False or w == "aus" else w), "vorgegeben"
    if art == "cpu":
        return None, "aus: Gerät cpu"
    arch = md.get("general.architecture")
    if not arch or int(md.get(f"{arch}.nextn_predict_layers") or 0) < 1:
        return None, "aus: Modell ohne nextn-Schicht"
    if schichten_mit_exps(namen):
        return "eigen", ("eigen: MoE-Modell mit nextn-Schicht (Abweichung ohne/mit Spekulation nur an Gleichständen, Qwen3.6-35B-A3B "
                         "BF16 12.12.2026; ggml_mtp=aus für bitgenaue Läufe)")
    return "eigen", "eigen: dichtes Modell mit nextn-Schicht (Abweichung ohne/mit Spekulation nur an Gleichständen, qwen3.8:27b 26.12.2026; ggml_mtp=aus für bitgenaue Läufe)"


def mtp_mit_bibliothek(wahl: Any, grund: str, laden: Callable[[], Any]) -> tuple[Any, str]:
    """(ggml_mtp, Grund) nach dem Laden von `uds7_spec`: bei der automatischen Wahl "eigen" ohne nutzbare Bibliothek ohne Spekulation
    weiter, mit Grund im Ladestand und einer Warnung auf stderr (stdout bleibt frei für Antworten und JSON). Vorgegebene Werte
    bleiben unverändert; dort meldet das Laden den Fehler selbst."""
    if wahl != "eigen" or grund == "vorgegeben":
        return wahl, grund
    try:
        laden()
    except Uds7ModellFehler as f:
        if sys.stderr is not None:
            print("uds7modell: WARNUNG: Dieses Modell kann MTP-Spekulation, aber die Bibliothek uds7_spec ist nicht nutzbar. Der Lader "
                  "rechnet ohne sie weiter und ist dann in der Regel deutlich langsamer. Bau: nativ_ggml/README.md, Abschnitt 4; Pfad: "
                  f"neben uds7_ggml oder UDS7_GGML_SPEC; bewusst ohne: --tempo ggml_mtp=aus. Grund: {f}", file=sys.stderr, flush=True)
        return None, f"aus: {f}"
    return wahl, grund


def mtp_n_vorgabe(w: Any, md: dict[str, Any]) -> tuple[int, str]:
    """(Höchste Entwurfslänge, Grund): Tempo ggml_mtp_n vorgegeben, sonst je Architektur (`MTP_ZWEI_JE_ARCH`, `MTP_N_JE_ARCH`,
    gemessen), sonst `MTP_N`."""
    if w is not None:
        if isinstance(w, bool) or int(w) < 1:
            raise Uds7ModellFehler(f"ggml_mtp_n {w!r}: eine Zahl ab 1")
        return int(w), "vorgegeben"
    arch = md.get("general.architecture")
    if arch in MTP_ZWEI_JE_ARCH:
        g, h = MTP_ZWEI_JE_ARCH[arch]
        return h, f"{arch}: n {g}, nach drei vollen Annahmen {h} (gemessen 26.12.2026)"
    if arch in MTP_N_JE_ARCH:
        return MTP_N_JE_ARCH[arch], f"{arch}: n {MTP_N_JE_ARCH[arch]} gemessen schneller als n {MTP_N} (12.12.2026)"
    return MTP_N, f"Vorgabe n {MTP_N} (llama.cpp)"


def mtp_grund_vorgabe(w: Any, n: Any, md: dict[str, Any]) -> int:
    """Grundlänge der Spekulation (Tempo ggml_mtp_grund), 0 = eine feste Länge: vorgegeben 0 bis zur Höchstlänge; ohne Angabe fest, wenn
    ggml_mtp_n vorgegeben ist, sonst je Architektur (`MTP_ZWEI_JE_ARCH`)."""
    if w is None:
        return 0 if n is not None else MTP_ZWEI_JE_ARCH.get(str(md.get("general.architecture")), (0, 0))[0]
    hoechst = mtp_n_vorgabe(n, md)[0]
    if isinstance(w, bool) or not 0 <= int(w) <= hoechst:
        raise Uds7ModellFehler(f"ggml_mtp_grund {w!r}: 0 (eine feste Länge) bis {hoechst} (ggml_mtp_n)")
    return int(w)


def mtp_zwei_nur_ganz(ganz: bool, n: int, grund: str, grundlaenge: int) -> tuple[int, str, int]:
    """(Höchstlänge, Grund, Grundlänge): zwei Längen nur, wenn alle Schichten auf Karten liegen. Rechnet die CPU mit, kostet jedes geprüfte
    Token mehr, und die Zustände der größeren Höchstlänge verdrängen eine weitere Schicht von der Karte (Qwen3.8-27B, eine Karte,
    26.12.2026: 61 statt 62 Schichten, 37,3 statt 40,6 Token/s)."""
    if ganz:
        return n, grund, grundlaenge
    return MTP_N, f"n {MTP_N}: nicht alle Schichten auf der Karte", 0


def mtp_laengen_setzen(spek: Any, handle: int, grund: int) -> str:
    """Zwei Entwurfslängen einschalten; Rückgabe: Hinweis für den Ladestand. Eine ältere uds7_spec kennt sie nicht und rechnet mit der
    Höchstlänge weiter -- gleiche Antworten, anderes Tempo."""
    if not grund:
        return "eine feste Länge"
    if not hasattr(spek, "u7s_laengen_setzen"):
        return "uds7_spec ohne u7s_laengen_setzen: immer die Höchstlänge"
    if int(spek.u7s_laengen_setzen(handle, grund)) < 0:
        raise Uds7ModellFehler(f"MTP-Längen: {spek.u7s_fehler().decode('utf-8', 'replace')}")
    return f"Grundlänge {grund}"


def gpu_schichten_vorgabe(w: Any) -> int | None:
    """Tempo ggml_gpu_schichten: None = aus dem Kartenbedarf wählen (`gpu_schichten_waehlen`), -1 = alle Schichten auf die Karte
    (wie bis Host-Fassung 16, ohne Prüfung), sonst n_gpu_layers >= 0 (llama.cpp-Zählung, Ausgabeschicht mitgezählt)."""
    if w is None:
        return None
    if isinstance(w, bool) or not isinstance(w, int) or w < -1:
        raise Uds7ModellFehler(f"ggml_gpu_schichten {w!r}: None, -1 (alle) oder eine Zahl ab 0")
    return int(w)


def _teilung(modell: A.Uds7Modell, mtp: A.Uds7Modell | None, mtp_info: dict[str, Any] | None, tempo: dict[str, Any], art: str,
             frei: int, cpu_moe: int, mit_cache: bool, n_rs: int, swa_ub: int | None = None) -> tuple[int, int]:
    """(n_gpu_layers, Kontextbytes) für `laden`: Vorgabe aus dem Tempo, sonst gewählt, wenn eine Karte rechnet, kein Expertencache
    an ist und die Experten aller Stammschichten schon im RAM liegen (dichte Modelle: keine Experten) -- bei MoE-Modellen verschiebt
    zuerst `cpu_moe_waehlen` Experten, ganze Schichten erst danach."""
    w = gpu_schichten_vorgabe(tempo.get("ggml_gpu_schichten"))
    md = gguf_metadaten(modell)
    n_ctx = int(tempo.get("ggml_ctx") or 4096)
    kontext = kontext_bedarf(md, n_ctx, tempo.get("ggml_kv"), n_rs, swa_ub)
    if w is not None:
        return w, kontext
    if art == "cpu" or mit_cache:
        return -1, kontext
    groessen = {n: int(e["bytes"]) for n, e in _soll(modell).items()}
    ab = mtp_info["schicht"] if mtp_info else nextn_ab(md)
    if mtp is not None:
        groessen.update({n: int(e["bytes"]) for n, e in _soll(mtp).items() if n.startswith("blk.") and int(n.split(".")[1]) >= ab})
    stamm_exps = [s for s in schichten_mit_exps(groessen) if ab is None or s < ab]
    if stamm_exps and cpu_moe <= max(stamm_exps):
        return -1, kontext
    bloecke = [int(n.split(".")[1]) for n in groessen if n.startswith("blk.")]
    arch = md.get("general.architecture")
    n_schichten = max(int(md.get(f"{arch}.block_count") or 0), max(bloecke, default=-1) + 1)
    if mtp is not None:
        n_schichten = max(n_schichten, int(ab) + 1)
    reserve = int(float(tempo.get("ggml_reserve_gb") or reserve_gb(int(tempo.get("ggml_batch") or BATCH),
                                                                   ubatch_vorgabe(tempo)[0], int(tempo.get("ggml_ctx") or 4096))) * 1e9)
    return gpu_schichten_waehlen(groessen, frei, reserve, n_schichten=n_schichten, mtp_ab=ab, mtp_geladen=mtp_info is not None,
                                 mtp_ram=bool(tempo.get("ggml_mtp_ram")), cpu_moe=cpu_moe, kontext=kontext), kontext


def dicht_ganz(modell: A.Uds7Modell, mtp: A.Uds7Modell | None, mtp_info: dict[str, Any] | None, tempo: dict[str, Any], art: str,
               frei: int, n_rs: int, lib: Any) -> int:
    """Für `ganz_teilschritt_vorgaben` bei Modellen ohne Expertentensoren: 0, wenn das Modell mit den `GANZ_TEILSCHRITT_VORGABEN`
    (größere Reserve) samt Kontext ganz auf der Karte liegt (`_teilung` wählt -1), sonst 1 (bisherige Vorgabe bleibt)."""
    probe = {**tempo, **GANZ_TEILSCHRITT_VORGABEN}
    g, _ = _teilung(modell, mtp, mtp_info, probe, art, frei, 0, False, n_rs, swa_ubatch(lib, probe))
    return 0 if g == -1 else 1


#: Tempowerte, mit denen der Aufrufer selbst über die Karte entscheidet: dann keine automatische Verteilung
KARTEN_HANDWERTE = ("ggml_cpu_moe", "ggml_gpu_schichten", "ggml_moe_cache", "ggml_moe_quelle", "ggml_moe_cpu_anteil")
KARTEN_PROBE_TOKEN = 96
KARTEN_PROBEN = 3
#: Teil des Schlüssels der gemerkten Kartenwahl; bei jeder Änderung an `_probe` erhöhen. 2 = Antwortende gilt nicht (29.12.2026)
KARTEN_PROBE_FASSUNG = 2


def karten_vorgabe(w: Any) -> str | list[int]:
    """Tempo ggml_karten: None/"auto", "neu", "eine" oder mindestens zwei verschiedene Kartennummern (Liste oder "0,1")."""
    if w is None or w in ("auto", "neu", "eine"):
        return w or "auto"
    teile = w.split(",") if isinstance(w, str) else w
    try:
        nrs = [int(x) for x in teile if not isinstance(x, bool)]
    except (TypeError, ValueError):
        nrs = []
    if len(nrs) < 2 or len(set(nrs)) != len(nrs) or min(nrs) < 0:
        raise Uds7ModellFehler(f"Tempo ggml_karten {w!r}: auto, neu, eine oder mindestens zwei Kartennummern wie 0,1")
    return nrs


def fremde_rechner() -> dict[str, str]:
    """PCI-Kennung -> Grund für Karten, auf denen ein anderes Programm rechnet (nvidia-smi pmon, Typ C; Fenster und Spiele mit C+G zählen
    nicht). Ohne nvidia-smi leer."""
    import subprocess

    def smi(*args: str) -> str:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
                              check=False).stdout

    aus: dict[str, str] = {}
    try:
        nr = dict(z.split(", ")[:2] for z in smi("--query-gpu=index,pci.bus_id", "--format=csv,noheader").strip().splitlines())
        for z in smi("pmon", "-c", "1").splitlines():
            f = z.split()
            if len(f) >= 4 and not z.startswith("#") and f[2] == "C" and f[1] != str(os.getpid()) and f[0] in nr:
                aus[nr[f[0]].lower()[-12:]] = f"Prozess {f[1]} ({f[-1]}) rechnet auf dieser Karte"
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    return aus


def _treiber() -> str:
    import subprocess

    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=20, check=False).stdout.split("\n")[0].strip()
    except (OSError, subprocess.SubprocessError):
        return ""


#: Kontext über 131072 auf mehreren 16-GB-Karten, gemessen 29.12.2026 mit Qwen4-35B-A3B Q4_K_M: mit KV in F16 oder mit MTP passt es nicht
GROSSKONTEXT_BIS = 400128
GROSSKONTEXT_VORGABEN = tuple({"ggml_kv": "q4_0", "ggml_mtp": "aus", "ggml_batch": 2048, "ggml_ubatch": ub} for ub in (1024, 512))
GROSSKONTEXT_HANDWERTE = ("ggml_kv", "ggml_mtp", "ggml_mtp_n", "ggml_batch", "ggml_ubatch", "ggml_reserve_gb", "ggml_cpu_moe", "ggml_moe_cache",
                          "ggml_moe_quelle", "ggml_gpu_schichten", "ggml_ctx_max")


def grosskontext_kandidat(rechne: Callable[[dict[str, Any]], list[dict[str, Any]]], tempo: dict[str, Any], md: dict[str, Any],
                          ks: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Der Kandidat für Kontexte über 131072, wenn das Modell damit ganz auf mehrere Karten passt und der Nutzer keinen Handwert setzt."""
    if (md.get("general.architecture") != "qwen4exp" or md.get("general.file_type") != 15
            or not RESERVE_CTX_AB < int(tempo.get("ggml_ctx") or 0) <= GROSSKONTEXT_BIS or any(tempo.get(k) is not None for k in GROSSKONTEXT_HANDWERTE)):
        return None
    gib = {k["nr"]: k["gesamt"] / 2**30 for k in ks}
    for vorgabe in GROSSKONTEXT_VORGABEN:
        k = next((k for k in rechne({**tempo, **vorgabe}) if k["art"] == "ganz"), None)
        if k and all(CACHE_TEILSCHRITT_KARTE_GIB[0] <= gib[n] < CACHE_TEILSCHRITT_KARTE_GIB[1] for n in k["karten"]):
            return {**k, "tempo": dict(vorgabe), "stufe": "Kontext über 131072: K/V in q4_0, ohne MTP"}
    return None


def verteilt_teilschritt(rechne: Callable[[dict[str, Any]], list[dict[str, Any]]], tempo: dict[str, Any],
                         ks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Kandidaten aus `rechne` (Tempo -> Liste); liegt das Modell verteilt ganz auf Karten der 16-GB-Klasse, bekommt dieser Kandidat den
    größten Teilschritt (1024, sonst 256), mit dem es auf gleich vielen Karten ganz bleibt -- dieselbe Vorgabe wie auf einer Karte
    (`ganz_teilschritt_vorgaben`). Sie steht als `tempo` im Kandidaten. Eigene Werte des Aufrufers bleiben."""
    liste = rechne(tempo)
    alt = next((k for k in liste if k["art"] == "ganz"), None)
    if alt is None or any(tempo.get(k) is not None for k in ("ggml_batch", "ggml_ubatch", "ggml_reserve_gb")):
        return liste
    gib = {k["nr"]: k["gesamt"] / 2**30 for k in ks}
    for vorgabe in (GANZ_TEILSCHRITT_VORGABEN, GANZ_TEILSCHRITT_KLEIN):
        neu = next((k for k in rechne({**tempo, **vorgabe}) if k["art"] == "ganz" and len(k["karten"]) == len(alt["karten"])), None)
        if neu and all(CACHE_TEILSCHRITT_KARTE_GIB[0] <= gib[n] < CACHE_TEILSCHRITT_KARTE_GIB[1] for n in neu["karten"]):
            return [{**neu, "tempo": dict(vorgabe)} if k is alt else k for k in liste]
    return liste


def _modell_kennung(ordner: Path | str, kopf: Any = None) -> str:
    """Kennung des Modells für die gemerkte Kartenwahl: Prüfsumme des Manifests und eines beigelegten GGUF-Kopfs, ohne ihn zu lesen."""
    m = A.Uds7Modell(ordner)
    try:
        teile = [json.dumps(m.manifest, sort_keys=True, default=str).encode("utf-8")]
    finally:
        m.close()
    beilage = Path(kopf) if kopf else Path(ordner) / KOPF_ARCHIV
    if beilage.is_file():
        teile.append(beilage.read_bytes())
    return "".join(A.sha(x) for x in teile)


def _karten_kandidaten(ordner: Path | str, lib: Any, tempo: dict[str, Any], nur: list[int] | None,
                       ) -> tuple[Callable[[bool], list[dict[str, Any]]], list[dict[str, Any]], str, dict[str, float]]:
    """(Kandidaten(messen), Karten, Kennung des Modells, Zeiten in s) für die Kartenwahl; `nur` = feste Auswahl des Aufrufers. Das
    Speichertempo der Karten wird erst mit `messen` True bestimmt: eine gemerkte Wahl braucht es nicht."""
    from concurrent.futures import ThreadPoolExecutor

    from uds7modell import kartenwahl

    zeiten: dict[str, float] = {}

    def gestoppt(name: str, f: Callable[..., Any], *a: Any) -> Any:
        t = time.perf_counter()
        try:
            return f(*a)
        finally:
            zeiten[name] = round(zeiten.get(name, 0.0) + time.perf_counter() - t, 3)

    alle = karten(lib)
    if nur and max(nur) >= len(alle):
        raise Uds7ModellFehler(f"Tempo ggml_karten {nur}: ggml sieht {len(alle)} Karten")
    nummern = [nr for nr in range(len(alle)) if not nur or nr in nur]
    # nvidia-smi antwortet langsam: fremde Rechner und Busdaten gleichzeitig fragen
    with ThreadPoolExecutor(len(nummern) + 1) as pool:
        fremd = None if nur else pool.submit(gestoppt, "fremde_rechner_s", fremde_rechner)
        links = gestoppt("kartenbus_s", lambda: list(pool.map(lambda nr: karte_link(lib, nr), nummern)))
        belegt = fremd.result() if fremd else {}
    ks: list[dict[str, Any]] = []
    for nr, link in zip(nummern, links, strict=True):
        kennung = str(link.get("kennung") or "")
        ks.append({"nr": nr, "frei": alle[nr][0], "gesamt": alle[nr][1], "tempo": None,
                   "belegt": belegt.get(kennung.lower()[-12:], "") if kennung else "", "link": link})
    def lasten_lesen() -> Callable[[dict[str, Any]], list[dict[str, Any]]]:
        m = A.Uds7Modell(ordner)
        try:
            kopf, _ = kopf_laden(m, tempo.get("ggml_kopf"))
            if m.datei("gguf_metadaten.json") is None:
                m._kopf_md = {k: v for k, _, v in _kopf_teile(kopf)[1] if not k.startswith("tokenizer.")}
            md = gguf_metadaten(m)
            groessen = {n: int(e["bytes"]) for n, e in _soll(m).items()}
            ab = nextn_ab(md)
            wahl, _ = mtp_vorgabe(tempo.get("ggml_mtp"), md, set(groessen), "cuda")
            if wahl and wahl != "eigen":
                mtp = A.Uds7Modell(wahl)
                try:
                    extra = {n: int(e["bytes"]) for n, e in _soll(mtp).items() if n.startswith("blk.")}
                finally:
                    mtp.close()
                ab = min(int(n.split(".")[1]) for n in extra)
                groessen.update(extra)
            arch = md.get("general.architecture")
            n_schichten = max([int(md.get(f"{arch}.block_count") or 0), *(int(n.split(".")[1]) + 1 for n in groessen if n.startswith("blk."))])
            n_rs = mtp_n_vorgabe(tempo.get("ggml_mtp_n"), md)[0] if wahl else 0
            gesamt_e, benutzt = (int(md.get(f"{arch}.expert_{x}") or 0) for x in ("count", "used_count"))

        finally:
            m.close()

        def rechne(t: dict[str, Any]) -> list[dict[str, Any]]:
            mit = bool(wahl) and t.get("ggml_mtp") not in (False, "aus")
            kontext = kontext_bedarf(md, int(t.get("ggml_ctx") or 4096), t.get("ggml_kv"), n_rs if mit else 0, swa_ubatch(lib, t))
            if t.get("ggml_ctx_max") is not None and kontext <= 0:
                raise Uds7ModellFehler("Capacity: Kontextbedarf aus GGUF-Metadaten nicht bestimmbar")
            dicht, exps, ausgabe = kartenwahl.schichtlasten(groessen, n_schichten=n_schichten, kontext=kontext, mtp_ab=ab, mtp_geladen=mit,
                                                            host_eingabe=HOST_EINGABE)
            reserve = int(float(t.get("ggml_reserve_gb") or reserve_gb(int(t.get("ggml_batch") or BATCH), ubatch_vorgabe(t)[0],
                                                                             int(t.get("ggml_ctx") or 4096))) * 1e9)
            return kartenwahl.kandidaten(ks, dicht, exps, ausgabe, reserve=reserve,
                                         experten_anteil=benutzt / gesamt_e if gesamt_e and benutzt else 1.0,
                                         cache_reserve=int(t.get("ggml_moe_cache_reserve_mib") or MOE_CACHE_RESERVE_MIB) << 20,
                                         alle=bool(nur), profil=kartenwahl.profilwerte(t)[0],
                                         freihalten=int(t["ggml_freihalten"]) if t.get("ggml_freihalten") is not None else None)

        if tempo.get("ggml_ctx_max") is not None:
            grenze = int(md.get(f"{arch}.context_length") or 0)
            return lambda t: kartenwahl.kontextwege(t, grenze, rechne)
        rechne.md = md
        return rechne

    rechner: list[Callable[[dict[str, Any]], list[dict[str, Any]]]] = []      # Kopf und Tensoren erst lesen, wenn gerechnet wird

    def kandidaten(messen: bool) -> list[dict[str, Any]]:
        if not rechner:
            rechner.append(gestoppt("modellkopf_s", lasten_lesen))
        if messen and sum(not k["belegt"] for k in ks) > 1:        # eine einzige freie Karte: nichts zu vergleichen
            for k in ks:
                if not k["belegt"]:
                    v = float(gestoppt("speichertempo_s", lib.u7g_karte_tempo, k["nr"]))
                    k["tempo"] = round(v, 1) if v > 0 else None
        gross = grosskontext_kandidat(rechner[0], tempo, getattr(rechner[0], "md", {}), ks)
        if gross:
            return [gross]
        if kartenwahl.profilwerte(tempo)[0] != "balanced":
            return rechner[0](tempo)
        return verteilt_teilschritt(rechner[0], tempo, ks)

    return kandidaten, ks, gestoppt("modellkennung_s", _modell_kennung, ordner, tempo.get("ggml_kopf")), zeiten


def _probe(gm: GgmlModell) -> tuple[list[float], list[int]]:
    """Token/s aus KARTEN_PROBEN gierigen Antworten auf denselben Text (eine Aufwärmrunde davor) und die Token der letzten. Das
    Antwortende gilt hier nicht, wie im nativen Server: Qwen3.6-35B-A3B BF16 beendete den Text nach drei Rechenschritten, die
    Probe maß dann 5,7 bis 25,2 Token/s und der Lader wählte den langsameren Weg (Messung 29.12.2026)."""
    ids = list(gm.tok.kodieren(MOE_VORWAERM_TEXT))[:max(2, int(gm.tempo["n_ctx"]) - KARTEN_PROBE_TOKEN - 1)]
    werte, aus = [], []
    ende, gm.ende = gm.ende, set()
    try:
        for i in range(KARTEN_PROBEN + 1):
            r = gm.erzeugen(ids, optionen={"temperature": 0, "num_predict": KARTEN_PROBE_TOKEN, "num_ctx": int(gm.tempo["n_ctx"])})
            aus = r["ids"]
            if i:
                werte.append(len(aus) / r["erzeugen_s"] if r["erzeugen_s"] > 0 else 0.0)
    finally:
        gm.ende = ende
    return werte, aus


def laden(ordner: Path | str, *, geraet: Any = "cpu", tempo: dict[str, Any]) -> GgmlModell:
    """Modell laden; ohne Kartennummer ("cuda", "vulkan") wählt der Lader bei mehreren Karten selbst zwischen einer Karte und einer
    Verteilung (Tempo ggml_karten, Modul `kartenwahl`). Mit Nummer, mit einer Karte oder mit eigenen Kartenwerten im Tempo lädt `_laden`
    wie bisher auf eine Karte."""
    from uds7modell import kartenwahl

    art, _ = geraet_lesen(geraet)
    vorgabe = karten_vorgabe(tempo.get("ggml_karten"))
    fest = vorgabe if isinstance(vorgabe, list) else None
    if fest and (art == "cpu" or ":" in str(geraet)):
        raise Uds7ModellFehler(f"Tempo ggml_karten {fest} braucht das Gerät cuda oder vulkan ohne Nummer, nicht {geraet}")
    hand = [k for k in KARTEN_HANDWERTE if tempo.get(k) is not None]
    profil, ziel = kartenwahl.profilwerte(tempo)
    bevorzugt = tempo.get("ggml_freihalten")
    if bevorzugt is not None:
        if profil != "efficient" or not str(bevorzugt).isascii() or not str(bevorzugt).isdigit():
            raise Uds7ModellFehler("ggml_freihalten benötigt Efficient und eine sichtbare Kartennummer")
        bevorzugt = int(bevorzugt)
    if profil != "balanced" and (fest or vorgabe == "eine" or hand or art == "cpu" or ":" in str(geraet)):
        raise Uds7ModellFehler("ggml_profil benötigt automatische Kartenwahl mit cuda oder vulkan ohne Handvorgaben")
    if fest and hand:
        raise Uds7ModellFehler(f"Tempo ggml_karten {fest} geht nicht zusammen mit {', '.join(hand)}")

    def eine(grund: str, nr: int | None = None) -> GgmlModell:
        gm = _laden(ordner, geraet=geraet if nr is None else f"{art}:{nr}", tempo=tempo)
        gm.tempo["kartenwahl"] = {"art": "eine", "grund": grund}
        return gm

    if art == "cpu" or ":" in str(geraet):
        return eine("Gerät vorgegeben")
    if vorgabe == "eine" or hand:
        return eine("vorgegeben: " + (", ".join(hand) or "eine Karte"))
    lib = host(tempo.get("ggml_host"), tempo.get("ggml_ordner"))
    backend_pruefen(art, lib._llama)
    if len(karten(lib)) < 2:
        if profil != "balanced":
            raise Uds7ModellFehler("ggml_profil benötigt mindestens zwei sichtbare Karten")
        return eine("nur eine Karte sichtbar")
    if not all(hasattr(lib, s[0]) for s in KARTEN_SYMBOLE):
        if profil != "balanced":
            raise Uds7ModellFehler("ggml_profil benötigt einen Host mit Kartenverteilung")
        if fest:
            raise Uds7ModellFehler(f"Tempo ggml_karten {fest}: Host {lib._pfad} kann nicht verteilen")
        return eine("Host ohne Verteilung")
    t_wahl = time.perf_counter()
    kandidaten, ks, modell_id, zeiten = _karten_kandidaten(ordner, lib, tempo, fest)
    if bevorzugt is not None and bevorzugt not in {k["nr"] for k in ks}:
        raise Uds7ModellFehler("ggml_freihalten: Kartennummer nicht sichtbar")
    if fest:
        liste = kandidaten(True)
        k = next((k for k in liste if sorted(k["karten"]) == sorted(fest)), None)
        if k is None:
            raise Uds7ModellFehler(f"Tempo ggml_karten {fest}: das Modell passt so nicht auf diese Karten")
        gm = _laden(ordner, geraet=f"{art}:{k['karten'][0]}", tempo=tempo, verteilung=k)
        gm.tempo["kartenwahl"] = {**k, "grund": "vorgegeben", "karten_stand": ks}
        return gm
    if all(k["belegt"] for k in ks):
        if profil != "balanced":
            raise Uds7ModellFehler("Kartenwahl: keine freie Karte")
        return eine("jede Karte ist von anderen Programmen belegt: " + "; ".join(k["belegt"] for k in ks))

    def holen(k: dict[str, Any]) -> GgmlModell:
        einstellung = tempo
        if tempo.get("ggml_ctx_max") is not None:
            if not (int(tempo.get("ggml_ctx") or 4096) <= k.get("kontext", 0) <= tempo["ggml_ctx_max"]):
                raise Uds7ModellFehler("Kartenwahl außerhalb der Kontextgrenzen")
            einstellung = {**tempo, "ggml_ctx": k["kontext"]}
        return _laden(ordner, geraet=f"{art}:{k['karten'][0]}", tempo=einstellung, verteilung=None if k["art"] == "eine" else k)

    kennung = kartenwahl.schluessel({
        "probe": KARTEN_PROBE_FASSUNG, "modell": modell_id, "llama": str(lib._llama), "host": A.sha(Path(lib._pfad).read_bytes()), "treiber": _treiber(), "art": art,
        "karten": [[k["nr"], k["link"].get("kennung"), k["gesamt"], k["link"].get("gbs"), bool(k["belegt"])] for k in ks],
        "tempo": {k: v for k, v in tempo.items() if k != "ggml_karten"
                  and not (k in ("ggml_profil", "ggml_min_tps", "ggml_freihalten", "ggml_ctx_max") and v is None)}})
    frei = {k["nr"]: k["frei"] for k in ks}
    if vorgabe == "neu":
        kartenwahl.vergessen(kennung)
        wahl, woher = None, "neu verlangt"
    else:
        wahl, woher = kartenwahl.lesen(kennung, frei)
    liste = kandidaten(True) if wahl is None else []
    if bevorzugt is not None:
        liste = [{**k, "wunsch_frei": bevorzugt not in k["karten"]} for k in liste]
    if len(liste) == 1 and profil == "balanced":
        gm = holen(liste[0])
        gm.tempo["kartenwahl"] = {**liste[0], "grund": liste[0].get("stufe") or "keine Verteilung möglich: " + liste[0]["grund"], "karten_stand": ks,
                                  "vorlauf_s": zeiten}
        return gm
    zeiten["gesamt_s"] = round(time.perf_counter() - t_wahl, 3)          # bis hier braucht jeder Start mit gemerkter Wahl
    if wahl is None:
        token: dict[str, list[int]] = {}

        def messen(k: dict[str, Any]) -> list[float]:
            gm = holen(k)
            try:
                werte, token[str((k["karten"], k.get("kontext")))] = _probe(gm)
            finally:
                gm.close()
            return werte

        wahl = kartenwahl.waehlen(liste, messen, profil=profil, min_tps=ziel, melden=lambda t: print(t, file=sys.stderr, flush=True))
        bezug = {k.get("kontext"): token.get(str((k["karten"], k.get("kontext")))) for k in reversed(liste) if k["art"] == "eine"}
        for k in wahl["kandidaten"]:
            ist = token.get(str((k["karten"], k.get("kontext"))))
            basis = bezug.get(k.get("kontext"))
            k["token_gleich_wie_eine_karte"] = None if ist is None or basis is None else ist == basis
        if wahl["vollstaendig"] and profil != "efficient":
            try:
                kartenwahl.schreiben(kennung, wahl, frei)
            except OSError as f:
                woher += f"; nicht gemerkt ({type(f).__name__})"
    # der gewählte Weg zuerst; scheitert er jetzt, die übrigen und zuletzt die eine Karte
    offen = [wahl["gewaehlt"]]
    if profil == "efficient":
        # Auch eine gemerkte Wahl muss das Ziel unter der heutigen Last erreichen.
        import math
        k = offen[0]
        if (wahl.get("profil") != profil or wahl.get("min_tps") != ziel or not wahl.get("vollstaendig")
                or not set(k["karten"]).issubset({x["nr"] for x in ks if not x["belegt"]})):
            raise Uds7ModellFehler("Efficient: ungültige Kartenwahl, mit ggml_karten=neu erneut messen")
        try:
            gm = holen(k)
            try:
                proben, _ = _probe(gm)
                if len(proben) < 3 or any(not math.isfinite(x) or x < ziel for x in proben):
                    raise Uds7ModellFehler("Efficient: Mindesttempo beim Nachmessen verfehlt")
                if liste:
                    try:
                        kartenwahl.schreiben(kennung, wahl, frei)
                    except OSError as f:
                        woher += f"; nicht gemerkt ({type(f).__name__})"
                gm.tempo["kartenwahl"] = {**wahl, "kontrollproben": proben, "woher": woher, "karten_stand": ks, "vorlauf_s": zeiten}
                return gm
            except BaseException:
                gm.close()
                raise
        except IntegrityError:
            raise
        except Uds7ModellFehler:
            if liste:
                raise
            return laden(ordner, geraet=geraet, tempo={**tempo, "ggml_karten": "neu"})
    gescheitert: list[str] = []
    for i, k in enumerate(offen):
        try:
            gm = holen(k)
        except IntegrityError:
            raise                                        # beschädigtes Archiv: kein Kartenproblem
        except Uds7ModellFehler as f:
            if profil != "balanced":
                raise
            gescheitert.append(f"Karten {k['karten']}: {f}")
            if not i:
                rest = [x for x in liste or kandidaten(False) if x["karten"] != k["karten"]]
                offen += sorted(rest, key=lambda x: x["art"] == "eine")
            if i + 1 == len(offen):
                raise
            continue
        gm.tempo["kartenwahl"] = {**wahl, "gewaehlt": k, "woher": woher, "gescheitert": gescheitert, "karten_stand": ks,
                                  "vorlauf_s": zeiten}
        return gm
    raise Uds7ModellFehler("Kartenwahl: kein Weg übrig")


def _laden(ordner: Path | str, *, geraet: Any = "cpu", tempo: dict[str, Any], verteilung: dict[str, Any] | None = None) -> GgmlModell:
    """Modell über den Host laden: Kopf (geprüft), Plan, Tensoren aus UDS7 direkt in die ggml-Puffer, Kontext. `geraet`: cuda[:N],
    vulkan[:N] (Ordner von llama.cpp mit ggml-vulkan, ohne ggml-cuda) oder cpu (nur wenn ggml keine Karte sieht), `geraet_lesen`.
    `verteilung` (kartenwahl.kandidaten): Karten und Schichten je Karte; "ganz" ohne Experten im RAM, "cache" mit Expertencache je Karte."""
    from uds7modell import drossel, lader

    t0 = time.perf_counter()
    ram_phasen = [ram_probe("vor_laden")]
    geraet = str(geraet)
    art, nr = geraet_lesen(geraet)
    drosselung = drossel.abschalten(tempo.get("drosselung"))   # vor dem Lesen: auch das Laden rechnet auf der CPU
    tempo_ein = tempo
    if verteilung:
        tempo = {**tempo, **verteilung.get("tempo", {}), "ggml_gpu_schichten": -1, **({"ggml_cpu_moe": 0, "ggml_moe_cache": "aus"} if verteilung["art"] == "ganz" else
                                                    {"ggml_moe_cache": "frei", "ggml_moe_quelle": "gepinnt"})}
    tempo, ring_vermerk = ring_vorgaben(tempo)   # Ringweg: Vorwärmen und Cache-Reserve als Vorgabe (Reihe 4), Ladestand ring_vorgaben
    n_vorwaermen = moe_vorwaermen_token(tempo)   # vor dem Öffnen prüfen: ein falscher Wert lädt nichts
    karte = nr or 0
    lib = host(tempo.get("ggml_host"), tempo.get("ggml_ordner"))
    backend_pruefen(art, lib._llama)
    if art == "cuda":
        cuda_warnen(lib)
    modell = A.Uds7Modell(ordner)
    handle = kontext = spek_handle = 0
    mtp = mtp_info = spek = None
    n_mtp, n_mtp_grund, mtp_laengen = MTP_N, "Vorgabe", ""
    schalter = 0
    try:
        kopf, kopf_info = kopf_laden(modell, tempo.get("ggml_kopf"))
        if modell.datei("gguf_metadaten.json") is None:
            modell._kopf_md = {k: v for k, _, v in _kopf_teile(kopf)[1] if not k.startswith("tokenizer.")}
        p = plan(modell)
        soll = set(_soll(modell))
        mtp_wahl, mtp_grund = mtp_vorgabe(tempo.get("ggml_mtp"), gguf_metadaten(modell), soll, art)
        n_mtp, n_mtp_grund = mtp_n_vorgabe(tempo.get("ggml_mtp_n"), gguf_metadaten(modell))
        mtp_grundlaenge = mtp_grund_vorgabe(tempo.get("ggml_mtp_grund"), tempo.get("ggml_mtp_n"), gguf_metadaten(modell))
        mtp_wahl, mtp_grund = mtp_mit_bibliothek(mtp_wahl, mtp_grund, lambda: spek_bibliothek(lib, tempo.get("ggml_spec")))
        if mtp_wahl == "eigen":
            # nextn-Schicht im Modell selbst (etwa qwen4exp aus Ollama): kein zweites Modell, nur load_mtp und die Spekulation
            mtp_schicht = mtp_schicht_eigen(gguf_metadaten(modell), modell.name)
            schalter = 1 | ((2 | (mtp_schicht << 8)) if tempo.get("ggml_mtp_ram") else 0)
            mtp_info = {"ordner": "im Modell", "schicht": mtp_schicht, "n_max": n_mtp, "experten_im_ram": bool(tempo.get("ggml_mtp_ram")),
                        "tensor_bytes": 0}   # schon in kopf_info.tensor_bytes enthalten
            spek = spek_bibliothek(lib, tempo.get("ggml_spec"))
        elif mtp_wahl:
            mtp = A.Uds7Modell(mtp_wahl)
            kopf_mtp, mtp_info = kopf_laden(mtp)
            kopf = kopf_mit_mtp(kopf, kopf_mtp)
            p += plan(mtp)
            soll |= set(_soll(mtp))
            mtp_schicht = min(int(n.split(".")[1]) for n in _soll(mtp) if n.startswith("blk."))
            schalter = 1 | ((2 | (mtp_schicht << 8)) if tempo.get("ggml_mtp_ram") else 0)
            mtp_info = {**mtp_info, "ordner": str(mtp.ordner), "schicht": mtp_schicht, "n_max": n_mtp,
                        "experten_im_ram": bool(tempo.get("ggml_mtp_ram")), "kopf_gesamt_bytes": len(kopf), "kopf_gesamt_sha256": A.sha(kopf)}
            spek = spek_bibliothek(lib, tempo.get("ggml_spec"))
        if spek is not None and mtp_grundlaenge and tempo.get("ggml_mtp_n") is None and not hasattr(spek, "u7s_laengen_setzen"):
            # ältere uds7_spec: lieber die bisherige feste Länge als immer die Höchstlänge
            n_mtp, n_mtp_grund, mtp_grundlaenge = MTP_N, f"n {MTP_N}: uds7_spec ohne u7s_laengen_setzen", 0
            mtp_info["n_max"] = n_mtp
        k = karten(lib)
        if art == "cpu":
            cpu_pruefen(k)
        elif karte >= len(k):
            grund = getattr(lib, "_cuda_grund", "") if art == "cuda" else ""
            raise Uds7ModellFehler(f"Rechenweg ggml: Karte {karte} nicht vorhanden (ggml sieht {len(k)} GPU)" + (f". {grund}" if grund else ""))
        schicht = None
        schicht_grund = "aus" if tempo.get("ggml_schicht_ab") == 0 else "braucht eine CUDA-Karte und MTP"
        if tempo.get("ggml_schicht_ab") != 0 and (tempo.get("ggml_schicht_ab") or hasattr(spek, "u7s_neu_schicht")) and art == "cuda" and not verteilung and spek is not None:
            if not hasattr(spek, "u7s_neu_schicht"):
                raise Uds7ModellFehler("Schicht-Prefill braucht eine neuere uds7_spec")
            # A separate MTP head changes the combined block count.
            md_plan = gguf_metadaten(modell) if mtp is None else {
                key: val for key, _, val in _kopf_teile(kopf)[1] if not key.startswith("tokenizer.")}
            ctx_plan = int(tempo.get("ggml_ctx") or lader.NUM_CTX_VORGABE)
            war_auto = schicht_automatik(tempo, md_plan, k[karte][0], ctx_plan)
            tempo, schicht = schichtprofil(tempo, md_plan, k[karte][0], ctx_plan)
            schicht_grund = ("Automatik nach Kontextgröße" if schicht and war_auto else "Profil gewählt" if schicht else "Automatik: nicht im gemessenen Bereich"
                              if tempo.get("ggml_schicht_ab") is None and not war_auto else "Qwen4 40+1 erforderlich"
                              if (md_plan.get("general.architecture"), md_plan.get("qwen4exp.block_count"),
                                  md_plan.get("qwen4exp.nextn_predict_layers")) != ("qwen4exp", 41, 1)
                              else "freier Kartenspeicher unter dem Bedarf plus Reserve")
            if schicht:
                schalter |= 16
                if tempo_ein.get("ggml_mtp_n") is None and tempo_ein.get("ggml_mtp_grund") is None:
                    n_mtp, n_mtp_grund, mtp_grundlaenge = 1, "Schicht-Prefill", 0
                    mtp_info["n_max"] = n_mtp
        cpu_moe = tempo.get("ggml_cpu_moe")
        if art == "cpu" and cpu_moe is None:   # ohne Karte liegt ohnehin alles im RAM
            cpu_moe = 0

        def _cpu_moe_auto(t: dict[str, Any] | None = None) -> int:   # aus den Tensorgrößen und dem freien Kartenspeicher
            t = tempo if t is None else t   # eigene Vorgaben zum Prüfen, sonst die geltenden (11.12.2026: vorher 0 ohne Ablage)
            groessen = {n: int(e["bytes"]) for n, e in _soll(modell).items()}
            if mtp is not None:
                groessen.update({n: int(e["bytes"]) for n, e in _soll(mtp).items() if n.startswith("blk.") and int(n.split(".")[1]) >= mtp_schicht})
            ab = mtp_info["schicht"] if mtp_info else nextn_ab(gguf_metadaten(modell))
            # 23.12.2026 (Inkling-2-Mini, Karte 1): ohne den Kontext (K/V-Cache samt Schleifenplätzen, Zustände) in der Reserve wählte
            # die Vorgabe cpu_moe 3, die Karte lief über (Spitze 16292 MiB, 3,2 Token/s); gemessen passt 6 (15998 MiB, 56,4 Token/s).
            # Mit ggml_reserve_gb gilt die Angabe des Aufrufers allein.
            kontext_gb = 0.0 if t.get("ggml_reserve_gb") else kontext_bedarf(
                gguf_metadaten(modell), int(t.get("ggml_ctx") or 4096), t.get("ggml_kv"), n_mtp if spek is not None else 0,
                swa_ubatch(lib, t)) / 1e9
            return cpu_moe_waehlen(groessen, k[karte][0],
                                   float(t.get("ggml_reserve_gb") or reserve_gb(int(t.get("ggml_batch") or BATCH),
                                                                                ubatch_vorgabe(t)[0], int(t.get("ggml_ctx") or 4096)) + kontext_gb),
                                   mtp_ab=ab, mtp_geladen=mtp_info is not None, mtp_ram=bool(t.get("ggml_mtp_ram")))

        if spek is not None and mtp_grundlaenge and tempo.get("ggml_mtp_n") is None and tempo.get("ggml_mtp_grund") is None:
            ganz = art != "cpu" and int(cpu_moe if cpu_moe is not None else _cpu_moe_auto()) == 0 and _teilung(
                modell, mtp, mtp_info, tempo, art, k[karte][0], 0, False, n_mtp, swa_ubatch(lib, tempo))[0] == -1
            n_mtp, n_mtp_grund, mtp_grundlaenge = mtp_zwei_nur_ganz(ganz, n_mtp, n_mtp_grund, mtp_grundlaenge)
            mtp_info["n_max"] = n_mtp
        # Vorgabe des Expertencaches: ohne Angabe nach der Bandbreite des Kartenbusses, und nur, wenn Experten im RAM
        # liegen müssten; Grund im Ladestand (moe_cache.wahl)
        link = karte_link(lib, karte) if art != "cpu" else None
        cache_wert, cache_grund = moe_cache_auto(tempo, link) if art != "cpu" else (tempo.get("ggml_moe_cache"), "Gerät cpu")
        if tempo.get("ggml_moe_cache") is None and cache_wert is not None and schichten_mit_exps(soll):
            if cpu_moe is None:
                cpu_moe = _cpu_moe_auto()
            if int(cpu_moe) == 0:
                cache_wert, cache_grund = None, "aus: alle Experten passen auf die Karte (cpu_moe 0)"
            elif tempo.get("ggml_cpu_moe") is None:
                cpu_moe = None   # mit Cache neu: alle Stammschichten gepinnt im RAM
        elif tempo.get("ggml_moe_cache") is None and cache_wert is not None:
            cache_wert, cache_grund = None, "aus: Modell ohne Expertentensoren"
        cache_mib, cache_reserve = moe_cache_vorgabe({**tempo, "ggml_moe_cache": cache_wert})
        tempo, cache_teilschritt = cache_teilschritt_vorgaben(tempo, cache_mib, k[karte][1] if art != "cpu" and karte < len(k) else 0)
        if cache_teilschritt["gesetzt"]:
            cache_mib, cache_reserve = moe_cache_vorgabe({**tempo, "ggml_moe_cache": cache_wert})
        # 22.12.2026: ohne Cache und ganz auf der Karte batch/ubatch 1024. Seit 23.12.2026 nur, wenn das Modell auch mit der größeren
        # Reserve ganz auf der Karte bleibt, sonst 256, wenn das passt: Qwen3.6-35B-A3B UD-Q3_K_S, Karte 0: 1024 legte 2 Schichten
        # Experten in den RAM, lange Prompts 81/87 statt 98 Token/s beim Erzeugen, 22 statt 24 von 24 Aufgaben richtig
        if art != "cpu" and schichten_mit_exps(soll):
            tempo, ganz_teilschritt = ganz_teilschritt_vorgaben(tempo, cache_mib, k[karte][1] if karte < len(k) else 0,
                                                                lambda: _cpu_moe_auto({**tempo, **GANZ_TEILSCHRITT_VORGABEN}),
                                                                lambda: _cpu_moe_auto({**tempo, **GANZ_TEILSCHRITT_KLEIN}))
            if ganz_teilschritt["gesetzt"]:
                cpu_moe = None
        elif art != "cpu":
            # 23.12.2026 (Karte 1, 7 dichte Modelle, abwaegen rentabel): ganz auf der Karte auch für dichte Modelle batch/ubatch 1024 --
            # Prefill langer Prompts 1,10-2,09 ×, Decode gleich oder schneller, VRAM +172 bis +1.460 MiB; geprüft wird mit der
            # größeren Reserve und dem Kontext (die Schichtteilung muss alle Schichten auf die Karte legen)
            tempo, ganz_teilschritt = ganz_teilschritt_vorgaben(
                tempo, cache_mib, k[karte][1] if karte < len(k) else 0,
                lambda: dicht_ganz(modell, mtp, mtp_info, tempo, art, k[karte][0], n_mtp if spek is not None else 0, lib))
        else:
            ganz_teilschritt = {"gesetzt": False, "grund": "Gerät cpu"}
        if art == "cpu" and cache_mib:
            raise Uds7ModellFehler("Rechenweg ggml: Expertencache (ggml_moe_cache) braucht eine Karte, Gerät cpu")
        cpu_anteil, cpu_anteil_grund = moe_cpu_anteil_vorgabe(tempo, cache_mib)
        ubatch, ubatch_grund = ubatch_vorgabe(tempo)
        promptweg, promptweg_grund = promptweg_vorgabe(tempo, cache_mib)
        if promptweg and not hasattr(lib, "u7g_promptweg_setzen"):
            raise Uds7ModellFehler(f"ggml_promptweg {promptweg}: Host {lib._pfad} kennt u7g_promptweg_setzen nicht")
        if ubatch and not hasattr(lib, "u7g_ubatch_setzen"):
            raise Uds7ModellFehler(f"ggml_ubatch {ubatch}: Host {lib._pfad} kennt u7g_ubatch_setzen nicht")
        if cpu_anteil > 0.0 and not hasattr(lib, "u7g_moe_cache_cpu_anteil_setzen"):
            raise Uds7ModellFehler(f"ggml_moe_cpu_anteil {cpu_anteil}: Host {lib._pfad} ohne u7g_moe_cache_cpu_anteil_setzen")
        quelle = None
        if cache_mib:   # Fassung 10: Experten aller Stammschichten gepinnt im RAM, die Karte rechnet sie aus ihrem Cache
            if cpu_moe is None:
                cpu_moe = moe_cache_ram_schichten(schichten_mit_exps(soll), mtp_info["schicht"] if mtp_info else None)
            # Fassung 11 (C2): Fehlgriffe direkt aus dem an Ort und Stelle gepinnten Datei-Abbild (Bit 5) oder wie C1 (Bit 4)
            quelle, _ = moe_quelle(tempo.get("ggml_moe_quelle"), modell.manifest["tensoren"], int(cpu_moe))
            schalter |= MOE_SCHALTER[quelle]
        if cpu_moe is None:
            cpu_moe = _cpu_moe_auto()
        # Fassung 17 (12.12.2026): Schichtteilung statt Überladen, wenn das Modell trotz cpu_moe nicht auf die Karte passt
        gpu_schichten, kontext_b = _teilung(modell, mtp, mtp_info, tempo, art, k[karte][0] if art != "cpu" else 0, int(cpu_moe),
                                            bool(cache_mib), n_mtp if spek is not None else 0, swa_ubatch(lib, tempo))
        lib.u7g_gpu_schichten_setzen(int(gpu_schichten))
        # Fassung 9, Bit 3: roh abgelegte Tensoren kopieren statt abbilden; Vorgabe (12.12.2026) über `abbild_waehlen`
        abbild_b, abbild_archive = abbild_bytes(modell.manifest["tensoren"], int(cpu_moe)) if art != "cpu" and not cache_mib else (0, [])
        if art == "cpu" or cache_mib:
            kopieren = tempo.get("ggml_abbild") is False
            vorwaermen, abbild_grund = False, ("vorgegeben: kopieren (ggml_abbild=false)" if kopieren else
                                               f"wie bisher: {'Gerät cpu' if art == 'cpu' else 'Expertencache'}")
        else:
            kopieren, vorwaermen, abbild_grund = abbild_waehlen(
                tempo.get("ggml_abbild"), abbild_b, _ram_frei(),
                int(float(tempo.get("ggml_abbild_reserve_gb") or ABBILD_RESERVE_GB) * 1e9))
        if kopieren:
            schalter |= 8
        vorwaerm = abbild_vorwaermen([modell.ordner / a for a in abbild_archive]) if vorwaermen else None
        zeiten = (c.c_double * 4)()
        t1 = time.perf_counter()
        if verteilung:
            nk = len(verteilung["karten"])
            if lib.u7g_karten_setzen((c.c_int * nk)(*verteilung["karten"]), (c.c_float * nk)(*verteilung["schichten"]), nk) != 0:
                raise Uds7ModellFehler(f"ggml verteilen: {lib.u7g_fehler().decode('utf-8', 'replace')}")
        try:
            handle = int(lib.u7g_modell_laden_ex(c.c_char_p(kopf), len(kopf), p.encode("utf-8"), int(cpu_moe), karte,
                                                 int(tempo.get("lese_faeden") or 8), zeiten, schalter))
        finally:
            if verteilung:
                lib.u7g_karten_setzen(None, None, 0)
        if mtp is not None:
            mtp.close()
            mtp = None
        if handle < 0:
            art_fehler = IntegrityError if handle == -7 else Uds7ModellFehler   # -7: Archiv beschädigt
            raise art_fehler(f"ggml laden: {lib.u7g_fehler().decode('utf-8', 'replace')} ({handle})")
        lade_s = time.perf_counter() - t1
        ram_phasen.append(ram_probe("nach_modell"))
        gepinnt = (c.c_uint64 * 3)()
        lib.u7g_abbild_gepinnt(handle, gepinnt)
        ring = (c.c_uint64 * 3)()
        lib.u7g_ring(handle, ring)
        lz = (c.c_double * 12)()
        n_lz = int(lib.u7g_ladezeiten(handle, lz, 12))
        n = int(lib.u7g_gesetzt(handle, None, 0))
        puffer = c.create_string_buffer(n + 1)
        lib.u7g_gesetzt(handle, puffer, n + 1)
        gesetzt = [z for z in puffer.value.decode("utf-8").split("\n") if z]
        n_ctx = int(tempo.get("ggml_ctx") or lader.NUM_CTX_VORGABE)
        # mit CPU-Anteil rechnet die CPU Experten wie ohne Cache: Fäden wie bei Experten im RAM (sonst 4 Fäden aus llama.cpp)
        faeden = faeden_vorgabe(tempo.get("ggml_faeden"), int(gpu_schichten), 0 if cache_mib and not cpu_anteil else int(cpu_moe),
                                art == "cpu")
        n_rs, n_out = (n_mtp, 1 + n_mtp) if spek is not None else (0, 0)
        lib.u7g_spur_setzen(1 if tempo.get("ggml_spur") else 0)
        z_modus, z_grenzen = zeit_modus(tempo)
        lib.u7g_zeit_setzen(z_modus, z_grenzen.encode("utf-8"))
        lib.u7g_moe_cache_setzen(cache_mib, cache_reserve)
        if hasattr(lib, "u7g_moe_cache_cpu_anteil_setzen"):
            lib.u7g_moe_cache_cpu_anteil_setzen(c.c_float(cpu_anteil))
        offload, offload_grund = op_offload_auto(tempo, link, int(cpu_moe), cache_mib)
        lib.u7g_op_offload_setzen(offload)
        if hasattr(lib, "u7g_ubatch_setzen"):
            lib.u7g_ubatch_setzen(ubatch)
        if hasattr(lib, "u7g_promptweg_setzen"):
            lib.u7g_promptweg_setzen(promptweg)
        if hasattr(lib, "u7g_swa_full_setzen"):
            lib.u7g_swa_full_setzen(1 if tempo.get("ggml_swa_full") else 0)
        kontext = int(lib.u7g_kontext_ex(handle, n_ctx, int(tempo.get("ggml_batch") or BATCH), faeden,
                                         int(tempo.get("ggml_flash", -1)), kv_typ(tempo.get("ggml_kv")), n_rs, n_out, n_out))
        ram_phasen.append(ram_probe("nach_kontext"))
        lib.u7g_moe_cache_setzen(0, cache_reserve)   # nur dieser Kontext; der MTP-Kontext und spätere bleiben ohne Cache
        if hasattr(lib, "u7g_moe_cache_cpu_anteil_setzen"):
            lib.u7g_moe_cache_cpu_anteil_setzen(c.c_float(0.0))
        lib.u7g_op_offload_setzen(-1)
        if hasattr(lib, "u7g_ubatch_setzen"):
            lib.u7g_ubatch_setzen(0)
        if hasattr(lib, "u7g_promptweg_setzen"):
            lib.u7g_promptweg_setzen(0)
        if hasattr(lib, "u7g_swa_full_setzen"):
            lib.u7g_swa_full_setzen(-1)
        if kontext < 0:
            raise Uds7ModellFehler(f"ggml Kontext: {lib.u7g_fehler().decode('utf-8', 'replace')} ({kontext})")
        if spek is not None:
            args = (lib.u7g_llama_modell(handle), lib.u7g_llama_kontext(kontext), n_mtp,
                    faeden, int(tempo.get("ggml_spec_typen") or 1))
            spek_handle = int(spek.u7s_neu_schicht(*args, *schicht) if schicht else spek.u7s_neu_ex(*args))
            if spek_handle <= 0:
                raise Uds7ModellFehler(f"MTP-Spekulation: {spek.u7s_fehler().decode('utf-8', 'replace')} ({spek_handle})")
            mtp_laengen = mtp_laengen_setzen(spek, spek_handle, mtp_grundlaenge)
            breite = int(tempo.get("ggml_mtp_breite") or 0)
            if breite or tempo.get("ggml_mtp_bezug"):
                rm = int(spek.u7s_modus(spek_handle, breite, int(bool(tempo.get("ggml_mtp_bezug")))))
                if rm < 0:
                    raise Uds7ModellFehler(f"MTP-Modus: {spek.u7s_fehler().decode('utf-8', 'replace')} ({rm})")
        if (zusatz := lader.zusatz_tokenizer(modell)) is not None:
            tok = zusatz
        elif modell.datei("tokenizer.json") is None and gguf_metadaten(modell).get("tokenizer.ggml.tokens"):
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
    stand = {"vorgabe": tempo_ein, "ring_vorgaben": ring_vermerk, "rechenweg": "ggml", "geraet": geraet, "n_ctx": n_ctx, "cpu_moe": int(cpu_moe),
             "karte_frei_vorher": k[karte][0] if k else None,
             "gpu_schichten": int(gpu_schichten), "kontext_bedarf_bytes": int(kontext_b), "faeden": faeden, "mtp_grund": mtp_grund,
             "mtp_n_grund": n_mtp_grund, "mtp_laengen": mtp_laengen, "drosselung": drosselung,
             "op_offload": {"wert": offload, "grund": offload_grund},
             "ubatch": {"wert": ubatch or min(int(tempo.get("ggml_batch") or BATCH), 512), "grund": ubatch_grund},
             "promptweg": {"wert": promptweg, "grund": promptweg_grund}, "cache_teilschritt": cache_teilschritt,
             "prompt_wieder": dict(zip(("wert", "grund"), prompt_wieder_vorgabe(tempo, lib), strict=True)),
             "swa_full": ("voll (Tempo ggml_swa_full)" if tempo.get("ggml_swa_full") else "klein wie llama-server/Ollama")
             if hasattr(lib, "u7g_swa_full_setzen") else "voll (Host ohne u7g_swa_full_setzen)",
             "ganz_teilschritt": ganz_teilschritt,
             "abbild_grund": abbild_grund, "abbild_bytes_gewaehlt": int(abbild_b), "abbild_vorwaermen": vorwaerm,
             "kopf": kopf_info, "host": {"bibliothek": lib._pfad, "llama": lib._llama, "udisco": lib._udisco}, "ram_phasen": ram_phasen,
             "geladen": {"tensoren": int(zeiten[3]), "bytes": int(zeiten[2]), "lese_s": round(zeiten[0], 3), "setz_s": round(zeiten[1], 3),
                         "lese_dicht_s": round(lz[0], 3), "lese_experten_s": round(lz[1], 3), "bytes_dicht": int(lz[2]),
                         "bytes_experten": int(lz[3]), "bytes_direkt_host": int(lz[6]) if n_lz >= 8 else None,
                         "bytes_stueckweise_karte": int(lz[7]) if n_lz >= 8 else None,
                         "bytes_datei_abbild": int(lz[8]) if n_lz >= 9 else None,
                         "bytes_umgeformt": int(lz[9]) if n_lz >= 10 else None,
                         "bytes_teile_kopiert": int(lz[10]) if n_lz >= 12 else None,
                         "tensoren_teilansicht": int(lz[11]) if n_lz >= 12 else None, "s": round(lade_s, 3),
                         "gesetzt_namen": len(gesetzt), "nicht_gerechnet": sorted(soll - set(gesetzt))},
             "bibliothek": nativ.info()["bibliothek"], "mtp": mtp_info and {**mtp_info, "spec": spek._pfad},
             "schichtprofil": schicht, "schicht_grund": schicht_grund,
             "moe_cache": {"vorgabe_mib": cache_mib, "reserve_mib": cache_reserve, "quelle": quelle,
                           "cpu_anteil": {"wert": cpu_anteil, "grund": cpu_anteil_grund},
                           "wahl": {"wert": cache_wert, "grund": cache_grund, "link": link},
                           "experten_gepinnt": bool(schalter & 16), "experten_abbild": bool(schalter & 32),
                           "abbild_gepinnt_bytes": int(gepinnt[0]), "abbild_gepinnt_tensoren": int(gepinnt[1]),
                           "abbild_gepinnt_adresse": int(gepinnt[2]), "ring": bool(schalter & 64),
                           "ring_direkt": bool(schalter & 128), "ring_bytes": int(ring[0]), "ring_tensoren": int(ring[1]),
                           "ring_archive": int(ring[2])}}
    if hasattr(lib, "u7g_karten_belegung"):
        bk, tk = (c.c_uint64 * 16)(), (c.c_int * 16)()
        nk = int(lib.u7g_karten_belegung(handle, bk, tk, 16))
        stand["karten_belegung"] = [{"karte": i, "bytes": int(bk[i]), "tensoren": int(tk[i])} for i in range(nk)]
    gm = GgmlModell(modell, lib, handle, kontext, tok, stand, time.perf_counter() - t0)
    if spek is not None and spek_handle and promptweg:   # Weg je Prompt-Länge auch im MTP-Weg (Prompt rechnet dort uds7_spec)
        if not hasattr(spek, "u7s_promptweg_setzen"):
            raise Uds7ModellFehler(f"ggml_promptweg {promptweg}: uds7_spec ohne u7s_promptweg_setzen (MTP-Weg)")
        r = int(spek.u7s_promptweg_setzen(c.c_int64(spek_handle), promptweg))
        if r != 0:
            raise Uds7ModellFehler(f"ggml_promptweg {promptweg}: u7s_promptweg_setzen {r} (llama.cpp ohne llama_set_moe_bypass)")
    gm.spek, gm.spek_handle = spek, spek_handle
    n_vor = vorlauf_token(tempo)
    if n_vor:
        ids = list(tok.kodieren(VORLAUF_TEXT * (1 + n_vor // 8)))[:min(n_vor, n_ctx - 1)]
        t_vor = time.perf_counter()
        gm.prefill(ids)
        stand["vorlauf"] = {"token": len(ids), "s": round(time.perf_counter() - t_vor, 3)}
    else:
        stand["vorlauf"] = {"token": 0, "s": 0.0}
    try:
        stand["moe_vorwaermen"] = moe_vorwaermen(gm, n_vorwaermen, n_ctx, bool(cache_mib))
    except BaseException:
        gm.close()
        raise
    return gm


__all__ = [
    "ABBILD_RESERVE_GB",
    "ABLAGE_ROH",
    "BATCH",
    "CACHE_TEILSCHRITT_KARTE_GIB",
    "CACHE_TEILSCHRITT_VORGABEN",
    "FAEDEN_ABZUG",
    "GANZ_TEILSCHRITT_VORGABEN",
    "GERAETE",
    "KARTEN_HANDWERTE",
    "KARTEN_SYMBOLE",
    "KOPF_ARCHIV",
    "KOPF_BEGLEIT",
    "KV_BYTES",
    "MOE_CACHE_RESERVE_MIB",
    "MOE_CPU_ANTEIL_SYMBOLE",
    "MOE_QUELLEN",
    "MOE_SCHALTER",
    "MOE_VORWAERM_TEXT",
    "PROMPTWEG_SYMBOLE",
    "RESERVE_GB",
    "RING_VORGABEN",
    "RING_VORGABE_GRUND",
    "SCHEMA_KOPF",
    "SWA_SYMBOLE",
    "UBATCH_SYMBOLE",
    "GgmlModell",
    "GgufTokenizer",
    "abbild_bytes",
    "abbild_vorwaermen",
    "abbild_waehlen",
    "backend_pruefen",
    "cache_teilschritt_vorgaben",
    "cpu_moe_waehlen",
    "cpu_pruefen",
    "dicht_ganz",
    "faeden_vorgabe",
    "ganz_teilschritt_vorgaben",
    "geraet_lesen",
    "gguf_metadaten",
    "gpu_schichten_vorgabe",
    "gpu_schichten_waehlen",
    "host",
    "karten_bedarf",
    "karten_vorgabe",
    "kontext_bedarf",
    "kopf_aus_gguf",
    "kopf_ergaenzen",
    "kopf_kompat",
    "kopf_kompat_tabelle",
    "kopf_laden",
    "kopf_tabelle",
    "kv_typ",
    "laden",
    "leser_zaehler_lesen",
    "moe_cache_ram_schichten",
    "moe_cache_vorgabe",
    "moe_cache_zaehler_lesen",
    "moe_cpu_anteil_vorgabe",
    "moe_quelle",
    "moe_vorwaermen",
    "moe_vorwaermen_token",
    "mtp_grund_vorgabe",
    "mtp_laengen_setzen",
    "mtp_n_vorgabe",
    "mtp_schicht_eigen",
    "mtp_vorgabe",
    "mtp_zwei_nur_ganz",
    "nextn_ab",
    "op_offload_auto",
    "plan",
    "promptweg_vorgabe",
    "ram_probe",
    "reserve_gb",
    "ring_vorgaben",
    "schichten_mit_exps",
    "swa_ubatch",
    "tabelle_pruefen",
    "ubatch_vorgabe",
    "vorlauf_token",
]
