"""mmproj aus dem Bildteil eines Ollama-Abbilds (Qwen3-VL): die Bildtensoren `v.*` liegen bei Ollama im selben Kopf wie der Sprachteil
und tragen andere Namen und Formen als die mmproj-Datei, die llama.cpp b13146 (`tools/mtmd`) lädt. Ohne Download und ohne Raten.

Belege der Umformung (nur gelesen, nichts übernommen): Ollama `compatmigrate/qwen3vl.go` (MIT, Commit 2b95a20bcbcc7c872174c82fca71490b
140d8415, abgerufen 2026-12-22T23:23 MEZ, SHA-256 795376470e5e77e8…), die Ollama selbst für die Wanderung seiner alten Abbilder auf
llama.cpp nutzt; dazu die Gegenseite in llama.cpp b13146: `conversion/qwen3vl.py` (Namen, Teilung der Conv3D, Schlüssel),
`tools/mtmd/mtmd-impl.h` (Tensor- und Schlüsselnamen), `tools/mtmd/models/qwen3vl.cpp` (verbundene qkv-Gewichte, `attn_qkv`).

Umformung:

* Namen: `v.patch_embed.` -> `v.patch_embd.`, `v.pos_embed.` -> `v.position_embd.`, `.norm1.`/`.norm2.` -> `.ln1.`/`.ln2.`,
  `.mlp.linear_fc1.`/`.mlp.linear_fc2.` -> `.ffn_up.`/`.ffn_down.`, `v.merger.linear_fc1`/`linear_fc2`/`norm` -> `mm.0`/`mm.2`/
  `v.post_ln`, `v.deepstack_merger.<i>.{norm,linear_fc1,linear_fc2}` -> `v.deepstack.<deepstack_visual_indexes[i]>.{norm,fc1,fc2}`.
* Conv3D: Ollama legt `v.patch_embed.weight` als [Ausgang*Kanäle, Zeit 2, 16, 16] ab (äußere Achse zuerst); llama.cpp erwartet je
  Zeitschritt t eine Conv2D `v.patch_embd.weight` (t = 0) und `v.patch_embd.weight.1` (t = 1) mit [Ausgang, Kanäle, 16, 16]. Die Werte
  werden nur umgeordnet (Typ und Bits je Wert bleiben).
* `attn_q`, `attn_k`, `attn_v` je Schicht -> ein `attn_qkv` (Zeilen q, dann k, dann v), Bias ebenso. Im Ollama-Abbild sind q und k F16,
  v aber Q8_0 bzw. Q5_0; ein Tensor hat nur einen Typ. Ollama schreibt F16 (rundet die entpackten v-Werte); hier entsteht F32: F16
  sowie d*q aus Q8_0/Q5_0 (d ein F16, q höchstens 8 Bit) sind in F32 exakt, also verlustfrei. Die Biase sind F32 und bleiben bitgleich.
* Alle übrigen Tensoren bitgleich (Typ, Form, Bytes).
* Schlüssel wie `conversion/qwen3vl.py` (MmprojModel und Qwen3VLVisionModel) sie schreibt, die Werte aus dem Abbild (Ollama
  `qwen3vl.vision.*`) bzw. aus den Tensorformen (feed_forward_length aus `ffn_up`, image_size aus den Positionseinbettungen); fehlt
  etwas, ist es ein Fehler, keine Vorgabe. image_min/max_pixels schreibt die Referenz für Qwen3-VL nicht (mtmd nimmt seine Grenzen).

Zum Sprachteil gehört bei Nutzung mit diesem mmproj `qwen3vl.n_deepstack_layers` = Anzahl der deepstack-Indizes (wie Ollama und
`conversion/qwen3vl.py`); `gguf-auszug --schluessel-u32` legt ihn an."""
from __future__ import annotations

import hashlib
import math
import os
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import ggml, quanten
from uds7modell.fehler import Uds7ModellFehler

SCHEMA = "uds7modell.mmproj/1"
BELEG_OLLAMA = {"datei": "compatmigrate/qwen3vl.go", "lizenz": "MIT", "commit": "2b95a20bcbcc7c872174c82fca71490b140d8415",
                "sha256": "795376470e5e77e89033a0efe9ec295ddddeca6ed7b57c073206867466f7bae8", "abgerufen": "2026-12-22T23:23:33+01:00"}
#: ggml-Typnummern
F32, F16, Q5_0, Q8_0 = 0, 1, 6, 8
_ARCH = "qwen3vl"
_V = _ARCH + ".vision."
#: Namen Ollama -> llama.cpp mtmd (erste Ersetzung je Muster, Reihenfolge wie compatmigrate/qwen3vl.go)
UMBENENNEN = ((".norm1.", ".ln1."), (".norm2.", ".ln2."), (".mlp.linear_fc1.", ".ffn_up."), (".mlp.linear_fc2.", ".ffn_down."))


def _text(t: str) -> bytes:
    b = t.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(k: str, wert: Any) -> bytes:
    """Ein Schlüssel: str -> Text, bool -> bool, int -> u32, float -> f32, Liste aus bool/float/int -> Feld (bool, f32, i32)."""
    if isinstance(wert, str):
        return _text(k) + struct.pack("<I", 8) + _text(wert)
    if isinstance(wert, bool):
        return _text(k) + struct.pack("<I?", 7, wert)
    if isinstance(wert, int):
        return _text(k) + struct.pack("<II", 4, wert)
    if isinstance(wert, float):
        return _text(k) + struct.pack("<If", 6, wert)
    if isinstance(wert, list) and wert:
        if all(isinstance(x, bool) for x in wert):
            return _text(k) + struct.pack("<IIQ", 9, 7, len(wert)) + b"".join(struct.pack("<?", x) for x in wert)
        if all(isinstance(x, float) for x in wert):
            return _text(k) + struct.pack("<IIQ", 9, 6, len(wert)) + np.asarray(wert, dtype="<f4").tobytes()
        if all(isinstance(x, int) and not isinstance(x, bool) for x in wert):
            return _text(k) + struct.pack("<IIQ", 9, 5, len(wert)) + np.asarray(wert, dtype="<i4").tobytes()
    raise Uds7ModellFehler(f"{k}: Wert {wert!r} nicht vorgesehen")


def _q5_0(roh: np.ndarray) -> np.ndarray:
    """Q5_0 -> float32 wie ggml-quants.c `dequantize_row_q5_0` (b13146): je Block d (F16), qh (u32), qs[16]; Wert (q - 16) * d."""
    b = np.ascontiguousarray(roh).reshape(-1, 22)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)                   # [nb, 1]
    qh = b[:, 2:6].copy().view("<u4").astype(np.uint32)                   # [nb, 1]
    qs = b[:, 6:22].astype(np.uint32)                                      # [nb, 16]
    j = np.arange(16, dtype=np.uint32)
    xh0 = ((qh >> j) << 4) & 0x10
    xh1 = (qh >> (j + 12)) & 0x10
    x0 = ((qs & 0x0F) | xh0).astype(np.int32) - 16
    x1 = ((qs >> 4) | xh1).astype(np.int32) - 16
    return (np.concatenate([x0, x1], axis=1).astype(np.float32) * d).reshape(-1)


def _als_f32(typ: int, roh: np.ndarray) -> np.ndarray:
    if typ == F32:
        return np.ascontiguousarray(roh).view("<f4").astype(np.float32).reshape(-1)
    if typ == F16:
        return np.ascontiguousarray(roh).view("<f2").astype(np.float32).reshape(-1)
    if typ == Q8_0:
        return quanten.entpacken_np("Q8_0", roh)
    if typ == Q5_0:
        return _q5_0(roh)
    raise Uds7ModellFehler(f"ggml-Typ {typ} für die verbundenen qkv-Gewichte nicht vorgesehen")


def name_umformen(name: str, deepstack: Sequence[int]) -> str:
    """Ollama-Name eines Bildtensors -> mtmd-Name (b13146); Uds7ModellFehler bei unbekanntem deepstack-Platz."""
    n = name.replace("v.patch_embed.", "v.patch_embd.", 1).replace("v.pos_embed.", "v.position_embd.", 1)
    for a, b in UMBENENNEN:
        n = n.replace(a, b, 1)
    if n.startswith("v.merger."):
        return n.replace("v.merger.linear_fc1", "mm.0", 1).replace("v.merger.linear_fc2", "mm.2", 1).replace("v.merger.norm", "v.post_ln", 1)
    if n.startswith("v.deepstack_merger."):
        teile = n.split(".", 3)
        if len(teile) != 4 or not teile[2].isdecimal() or int(teile[2]) >= len(deepstack):
            raise Uds7ModellFehler(f"{name}: deepstack-Platz außerhalb von {list(deepstack)}")
        rest = teile[3].replace("linear_fc1", "fc1", 1).replace("linear_fc2", "fc2", 1)
        return f"v.deepstack.{int(deepstack[int(teile[2])])}.{rest}"
    return n


def _pflicht(md: dict[str, Any], k: str) -> Any:
    if k not in md:
        raise Uds7ModellFehler(f"Schlüssel {k} fehlt im Abbild -- keine Vorgabe eingesetzt")
    return md[k]


def qwen3vl_aus_ollama(quelle: Path | str, ziel: Path | str, *, pruefen: bool = True) -> dict[str, Any]:
    """mmproj `ziel` aus dem Bildteil des Ollama-Abbilds `quelle` (qwen3vl) schreiben; liefert die Herkunft je Tensor (Quellnamen, Art
    bitgleich/umgeordnet/verbunden_f32, SHA-256). Das Ziel entsteht unter einem Zwischennamen; ein vorhandenes bleibt unangetastet."""
    quelle, ziel = Path(quelle), Path(ziel)
    if ziel.exists():
        raise Uds7ModellFehler(f"{ziel}: Ziel vorhanden -- nichts überschrieben")
    kopf = ggml.kopf_aus_gguf(quelle)
    _, kv, tab, ausr = ggml._kopf_teile(kopf)
    md = {k: w for k, _, w in kv}
    if md.get("general.architecture") != _ARCH:
        raise Uds7ModellFehler(f"{quelle.name}: general.architecture {md.get('general.architecture')!r}, erwartet {_ARCH}")
    info = {t["name"]: t for t in ggml.kopf_tabelle(kopf)}
    lage = {name: (ne, typ, versatz) for name, ne, typ, versatz in tab}
    bild = [n for n in lage if n.startswith(("v.", "mm."))]
    if not bild:
        raise Uds7ModellFehler(f"{quelle.name}: keine Bildtensoren (v.*) im Abbild")
    deepstack = [int(x) for x in _pflicht(md, _V + "deepstack_visual_indexes")]
    kanaele = int(_pflicht(md, _V + "num_channels"))
    bloecke = int(_pflicht(md, _V + "block_count"))
    zeit = int(_pflicht(md, _V + "temporal_patch_size"))
    if zeit != 2:
        raise Uds7ModellFehler(f"temporal_patch_size {zeit}: llama.cpp b13146 teilt die Conv3D nur für 2 Zeitschritte")

    def roh(name: str) -> np.ndarray:
        _, _, versatz = lage[name]
        with open(quelle, "rb") as f:
            f.seek(len(kopf) + versatz)
            b = f.read(int(info[name]["bytes"]))
        if len(b) != int(info[name]["bytes"]):
            raise Uds7ModellFehler(f"{quelle.name}: {name} abgeschnitten")
        return np.frombuffer(b, dtype=np.uint8)

    aus: list[dict[str, Any]] = []      # name, typ, ne (ggml), daten (bytes), quellen, art

    def neu(name: str, typ: int, ne: Sequence[int], daten: bytes, quellen: list[str], art: str) -> None:
        aus.append({"name": name, "typ": int(typ), "ne": [int(x) for x in ne], "daten": daten, "quellen": quellen, "art": art})

    qkv: dict[tuple[str, str], dict[str, str]] = {}
    for name in sorted(bild):
        ne, typ, _ = lage[name]
        ziel_name = name_umformen(name, deepstack)
        teile = ziel_name.split(".")
        if ziel_name.startswith("v.blk.") and len(teile) == 5 and teile[3] in ("attn_q", "attn_k", "attn_v"):
            qkv.setdefault((f"v.blk.{teile[2]}.attn_qkv", teile[4]), {})[teile[3][-1]] = name
            continue
        if ziel_name == "v.patch_embd.weight":
            form = [int(x) for x in info[name]["form"]]          # äußere Achse zuerst: [Ausgang*Kanäle, Zeit, H, W]
            if len(form) != 4 or form[1] != zeit or form[0] % kanaele:
                raise Uds7ModellFehler(f"{name}: Form {form}, erwartet [Ausgang*{kanaele}, {zeit}, H, W]")
            if typ not in (F32, F16):
                raise Uds7ModellFehler(f"{name}: ggml-Typ {typ}, erwartet F32 oder F16")
            breite = 4 if typ == F32 else 2
            werte = roh(name).view(f"<u{breite}").reshape(form[0] // kanaele, kanaele, zeit, form[2], form[3])
            for t, n_t in enumerate(("v.patch_embd.weight", "v.patch_embd.weight.1")):
                teil = np.ascontiguousarray(werte[:, :, t])
                neu(n_t, typ, list(reversed(teil.shape)), teil.tobytes(), [name], f"umgeordnet (Zeitschritt {t}, Werte bitgleich)")
            continue
        neu(ziel_name, typ, ne, roh(name).tobytes(), [name], "bitgleich")
    for (basis, endung), teile in sorted(qkv.items()):
        if set(teile) != {"q", "k", "v"}:
            raise Uds7ModellFehler(f"{basis}.{endung}: q, k und v nötig, da sind {sorted(teile)}")
        namen = [teile[x] for x in "qkv"]
        formen = [[int(x) for x in info[n]["form"]] for n in namen]
        if len({len(f) for f in formen}) != 1 or len({tuple(f[1:]) for f in formen}) != 1:
            raise Uds7ModellFehler(f"{basis}.{endung}: Formen {formen} passen nicht zusammen")
        typen = [lage[n][1] for n in namen]
        if endung == "bias" and set(typen) == {F32}:
            daten = b"".join(roh(n).tobytes() for n in namen)
            neu(f"{basis}.{endung}", F32, [sum(f[0] for f in formen)], daten, namen, "verbunden (bitgleich, F32)")
            continue
        werte = np.concatenate([_als_f32(lage[n][1], roh(n)).reshape(f) for n, f in zip(namen, formen, strict=True)], axis=0)
        neu(f"{basis}.{endung}", F32, list(reversed(werte.shape)), np.ascontiguousarray(werte, dtype="<f4").tobytes(), namen,
            f"verbunden_f32 (aus {', '.join(quellen_typ(t) for t in typen)}, exakt)")

    namen_ziel = [a["name"] for a in aus]
    if len(set(namen_ziel)) != len(namen_ziel):
        raise Uds7ModellFehler("Name im mmproj doppelt")
    breite_v = int(_pflicht(md, _V + "embedding_length"))
    ffn = next((a for a in aus if a["name"] == "v.blk.0.ffn_up.weight"), None)
    pos = next((a for a in aus if a["name"] == "v.position_embd.weight"), None)
    if ffn is None or pos is None:
        raise Uds7ModellFehler("v.blk.0.ffn_up.weight oder v.position_embd.weight fehlt")
    n_pos, patch = int(pos["ne"][1]), int(_pflicht(md, _V + "patch_size"))
    if math.isqrt(n_pos) ** 2 != n_pos:
        raise Uds7ModellFehler(f"Positionseinbettungen {n_pos}: keine Quadratzahl")
    mean, std = _pflicht(md, _V + "image_mean"), _pflicht(md, _V + "image_std")
    schluessel = {
        "general.architecture": "clip",
        "clip.projector_type": "qwen3vl_merger",
        "clip.has_vision_encoder": True,
        "clip.use_gelu": True,
        "clip.vision.projection_dim": int(_pflicht(md, _ARCH + ".embedding_length")),
        "clip.vision.image_size": math.isqrt(n_pos) * patch,
        "clip.vision.patch_size": patch,
        "clip.vision.embedding_length": breite_v,
        "clip.vision.feed_forward_length": int(ffn["ne"][1]),
        "clip.vision.block_count": bloecke,
        "clip.vision.attention.head_count": int(_pflicht(md, _V + "attention.head_count")),
        "clip.vision.attention.layer_norm_epsilon": float(_pflicht(md, _V + "attention.layer_norm_epsilon")),
        "clip.vision.image_mean": [float(x) for x in mean],
        "clip.vision.image_std": [float(x) for x in std],
        "clip.vision.spatial_merge_size": int(_pflicht(md, _V + "spatial_merge_size")),
        "clip.vision.is_deepstack_layers": [i in deepstack for i in range(bloecke)],
    }
    if any(not 0 <= i < bloecke for i in deepstack):
        raise Uds7ModellFehler(f"deepstack_visual_indexes {deepstack} außerhalb von {bloecke} Schichten")
    for a in aus:
        a["bytes"] = len(a["daten"])
        erwartet = quanten.bytes_fuer(quellen_typ(a["typ"]), math.prod(a["ne"])) if quellen_typ(a["typ"]) in quanten.NACH_NAME else \
            math.prod(a["ne"]) * {F32: 4, F16: 2}[a["typ"]]
        if a["bytes"] != erwartet:
            raise Uds7ModellFehler(f"{a['name']}: {a['bytes']} Bytes, Form und Typ verlangen {erwartet}")

    def pad(n: int) -> int:
        return (n + ausr - 1) // ausr * ausr

    kopf_neu = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(aus), len(schluessel) + 1))
    kopf_neu += _kv("general.alignment", ausr)
    kopf_neu += b"".join(_kv(k, w) for k, w in schluessel.items())
    lage_ziel = 0
    for a in aus:
        b = a["name"].encode("utf-8")
        kopf_neu += (struct.pack("<Q", len(b)) + b + struct.pack("<I", len(a["ne"])) + b"".join(struct.pack("<Q", x) for x in a["ne"])
                     + struct.pack("<IQ", a["typ"], lage_ziel))
        a["versatz"] = lage_ziel
        lage_ziel += pad(a["bytes"])
    kopf_neu += b"\0" * ((-len(kopf_neu)) % ausr)
    teil = ziel.with_name(ziel.name + ".teil")
    h_ziel = hashlib.sha256(bytes(kopf_neu))
    try:
        with open(teil, "xb") as o:
            o.write(kopf_neu)
            for a in aus:
                fuell = a["daten"] + b"\0" * (pad(a["bytes"]) - a["bytes"])
                o.write(fuell)
                h_ziel.update(fuell)
                a["sha256"] = hashlib.sha256(a["daten"]).hexdigest()
        if pruefen:
            tabelle = {t["name"]: t for t in ggml.kopf_tabelle(ggml.kopf_aus_gguf(teil))}
            with open(teil, "rb") as f:
                for a in aus:
                    t = tabelle.get(a["name"])
                    if t is None or t["bytes"] != a["bytes"]:
                        raise Uds7ModellFehler(f"{a['name']}: im geschriebenen mmproj nicht wie erwartet")
                    f.seek(len(kopf_neu) + t["versatz"])
                    if hashlib.sha256(f.read(a["bytes"])).hexdigest() != a["sha256"]:
                        raise Uds7ModellFehler(f"{a['name']}: Prüfsumme im geschriebenen mmproj falsch")
        os.replace(teil, ziel)
    except BaseException:
        teil.unlink(missing_ok=True)
        raise
    return {"schema": SCHEMA, "beleg_umformung": BELEG_OLLAMA, "referenz": "llama.cpp b13146 conversion/qwen3vl.py, tools/mtmd",
            "quelle": {"pfad": str(quelle), "bytes": quelle.stat().st_size},
            "ziel": {"pfad": str(ziel), "bytes": ziel.stat().st_size, "sha256": h_ziel.hexdigest()},
            "schluessel": {k: w for k, w in schluessel.items()}, "nachgelesen": bool(pruefen),
            "sprachteil_braucht": {f"{_ARCH}.n_deepstack_layers": len(deepstack)},
            "tensoren": [{k: v for k, v in a.items() if k != "daten"} for a in aus]}


def quellen_typ(typ: int) -> str:
    return {F32: "F32", F16: "F16", Q5_0: "Q5_0", Q8_0: "Q8_0"}.get(int(typ), str(typ))


__all__ = ["BELEG_OLLAMA", "SCHEMA", "UMBENENNEN", "name_umformen", "quellen_typ", "qwen3vl_aus_ollama"]
