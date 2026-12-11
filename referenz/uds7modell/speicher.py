"""Speicherbedarf aus der GGUF-Tensortabelle zählen: gelesen wird nur der Kopf der GGUF (Metadaten und Tensortabelle),
keine Gewichte, keine Karte.

Je Gruppe -- geroutete Experten, geteilter Experte, Tor/Router, Aufmerksamkeit, lineare Aufmerksamkeit (DeltaNet/SSM), Normen,
Einbettung, Kopf, sonstige -- und je GGUF-Typ: Tensoren, Werte und Bytes

- `gguf_bytes`: so groß wie in der GGUF. Das ist der Bedarf des Graphwegs, wenn alle Gewichte als Blöcke auf der Karte liegen.
- `karte_heute_bytes`: so, wie der heutige Lader sie auf die Karte legt (`lader.GgufGewichte`, `bauarten.<familie>.Modell`): dichte
  Tensoren der GGUF-Abbildung blockquantisiert nach float16 entpackt (`entpackt`, 2 Byte je Wert), F32/F16/BF16 als float32 (4 Byte);
  geroutete Experten als Blöcke, so groß wie in der GGUF, wenn alle auf der Karte liegen (heute hält die Kartenstufe des Pagers nur so
  viele, wie nach dem Aufbau des Netzes Platz haben, `lader.karte_grenze`); Tensoren außerhalb der Abbildung lädt er nicht (0).

Dazu je Token gelesene Gewichte (alle dichten Tensoren außer der Einbettung, von der nur eine Zeile, und je Schicht die Top-k-Experten)
und die Expertengröße je Schicht. Nicht in der Tensortabelle und deshalb nicht gezählt: K/V-Cache, DeltaNet-Zustand, Aktivierungen,
Arbeitsspeicher der Kerne."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from uds7modell import __version__, bauarten, quanten, quellen
from uds7modell.ablage import ROLLEN
from uds7modell.fehler import BauartFehler, QuellFehler

SCHEMA = "zenith.uds7modell.speicher/1"
GRUPPEN = ("geroutete_experten", "geteilter_experte", "tor_router", "aufmerksamkeit", "lineare_aufmerksamkeit", "normen",
           "einbettung", "kopf", "sonstige")
REGELN = {
    "gruppen": "Name der GGUF-Tensortabelle: *_norm -> normen; *_exps -> geroutete_experten; ffn_gate_inp* (Router und Tor des "
               "geteilten Experten) -> tor_router; *_shexp -> geteilter_experte; ssm_* und attn_* in Schichten mit linearer "
               "Aufmerksamkeit -> lineare_aufmerksamkeit; übrige attn_* -> aufmerksamkeit; token_embd -> einbettung; output -> kopf; "
               "alles andere -> sonstige",
    "gguf_bytes": "Bytes in der GGUF (Blöcke unverändert) = Graphweg, alles als Blöcke auf der Karte",
    "karte_heute_bytes": "wie lader.GgufGewichte: dicht blockquantisiert -> float16 (2 Byte je Wert), dicht F32/F16/BF16 -> float32 "
                         "(4 Byte je Wert), geroutete Experten als Blöcke (GGUF-Bytes, alle auf der Karte), nicht abgebildet -> 0",
    "je_token": "alle dichten Tensoren außer der Einbettung, von der Einbettung eine Zeile, je Schicht die Top-k-Experten",
    "nicht_gezaehlt": "K/V-Cache, DeltaNet-Zustand, Aktivierungen, Arbeitsspeicher der Kerne (nicht in der Tensortabelle)",
}


def _schicht_und_kurz(name: str) -> tuple[int | None, str]:
    teile = name.split(".")
    if teile[0] == "blk" and len(teile) > 2 and teile[1].isdigit():
        return int(teile[1]), teile[2]
    return None, teile[0]


def gruppe_von(name: str, linear: set[int]) -> str:
    """Gruppe eines GGUF-Tensornamens; `linear`: Schichten mit linearer Aufmerksamkeit."""
    if name == "token_embd.weight":
        return "einbettung"
    if name == "output.weight":
        return "kopf"
    schicht, kurz = _schicht_und_kurz(name)
    if kurz.endswith("_norm"):
        return "normen"
    if kurz.endswith("_exps"):
        return "geroutete_experten"
    if kurz.startswith("ffn_gate_inp"):
        return "tor_router"
    if kurz.endswith("_shexp"):
        return "geteilter_experte"
    if kurz.startswith("ssm_") or (kurz.startswith("attn_") and schicht in linear):
        return "lineare_aufmerksamkeit"
    if kurz.startswith("attn_"):
        return "aufmerksamkeit"
    return "sonstige"


def _werte(form: tuple[int, ...]) -> int:
    n = 1
    for x in form:
        n *= int(x)
    return n


def _leer() -> dict[str, int]:
    return {"tensoren": 0, "werte": 0, "gguf_bytes": 0, "karte_heute_bytes": 0}


def _addieren(ziel: dict[str, Any], z: dict[str, int]) -> None:
    for k in ("tensoren", "werte", "gguf_bytes", "karte_heute_bytes"):
        ziel[k] = int(ziel.get(k, 0)) + int(z[k])


def zaehlen(gguf: Path | str, *, fortschritt: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Speicherbedarf je Gruppe und Typ aus der Tensortabelle der GGUF `gguf` (siehe Moduldoku). Fehler: `QuellFehler` (keine GGUF,
    Typ ohne Entpackung), `BauartFehler` (Bauart ohne GGUF-Abbildung -- dann ist der heutige Weg nicht bestimmbar)."""
    pfad = Path(gguf)
    q = quellen.GgufQuelle(pfad, quantisiert=True)
    try:
        modul = bauarten.holen(q.familie)
        if modul is None or not hasattr(modul, "gguf_abbildung"):
            raise BauartFehler(f"Bauart {q.familie!r} ohne GGUF-Abbildung -- der heutige Kartenweg ist nicht bestimmbar")
        if "token_embd.weight" not in q.tensoren:
            raise QuellFehler(f"{pfad.name}: token_embd.weight fehlt")
        konf = modul.gguf_konfiguration(q.metadaten, q.tensoren["token_embd.weight"].form[0])
        tc = konf["text_config"]
        abbildung = modul.gguf_abbildung(konf)
        dicht = {g for g, _ in abbildung.values()}
        fehlt = sorted(dicht - set(q.tensoren))
        if fehlt:
            raise BauartFehler(f"GGUF-Tensoren fehlen: {fehlt[:5]}")
        regeln = modul.experten_regel(q.metadaten, q.tensoren)
        experten = {r[x]: s for s, r in regeln.items() for x in ROLLEN}
        linear = {i for i, a in enumerate(tc.get("layer_types") or []) if a == "linear_attention"}
        gruppen: dict[str, dict[str, Any]] = {g: {**_leer(), "typen": {}} for g in GRUPPEN}
        je_tensor: dict[str, dict[str, Any]] = {}
        for name, t in q.tensoren.items():
            werte = _werte(t.form)
            if name in experten:
                heute, als = t.bytes, "Blöcke"
            elif name in dicht:
                blk = quanten.ist_quantisiert(t.dtype)
                heute, als = werte * (2 if blk else 4), ("float16" if blk else "float32")
            else:
                heute, als = 0, "nicht geladen"
            g = gruppe_von(name, linear)
            z = {"tensoren": 1, "werte": werte, "gguf_bytes": int(t.bytes), "karte_heute_bytes": int(heute)}
            je_tensor[name] = {"gruppe": g, "typ": t.dtype, "form": list(t.form), **z, "karte_heute_als": als}
            _addieren(gruppen[g], z)
            typ = gruppen[g]["typen"].setdefault(t.dtype, {**_leer(), "karte_heute_als": als})
            _addieren(typ, z)
            if typ["karte_heute_als"] != als:
                typ["karte_heute_als"] = "gemischt"
        if fortschritt:
            fortschritt(f"{len(je_tensor)} Tensoren gezählt")
        summe = _leer()
        for g in GRUPPEN:
            _addieren(summe, gruppen[g])
        dicht_summe, exp_summe = _leer(), _leer()
        for name, z in je_tensor.items():
            if name in experten:
                _addieren(exp_summe, z)
            elif name in dicht:
                _addieren(dicht_summe, z)
        # Experten je Schicht: Bytes eines Experten (gate + up + down) und der Top-k je Token
        k = int(tc["num_experts_per_tok"])
        je_schicht = []
        for s, r in sorted(regeln.items()):
            n = int(r["n"])
            b = 0
            for x in ROLLEN:
                gesamt = int(q.tensoren[r[x]].bytes)
                if gesamt % n:
                    raise QuellFehler(f"{r[x]}: {gesamt} Bytes nicht durch {n} Experten teilbar")
                b += gesamt // n
            je_schicht.append({"schicht": s, "experten": n, "typen": [q.tensoren[r[x]].dtype for x in ROLLEN], "bytes_je_experte": b})
        exp_je_token = sum(k * e["bytes_je_experte"] for e in je_schicht)
        emb = q.tensoren["token_embd.weight"]
        zeile_gguf = int(emb.bytes) // int(emb.form[0])
        zeile_heute = je_tensor["token_embd.weight"]["karte_heute_bytes"] // int(emb.form[0])
        dicht_ohne_emb_gguf = dicht_summe["gguf_bytes"] - int(emb.bytes)
        dicht_ohne_emb_heute = dicht_summe["karte_heute_bytes"] - je_tensor["token_embd.weight"]["karte_heute_bytes"]
        je_token = {
            "dicht_ohne_einbettung": {"gguf_bytes": dicht_ohne_emb_gguf, "karte_heute_bytes": dicht_ohne_emb_heute},
            "einbettung_zeile": {"gguf_bytes": zeile_gguf, "karte_heute_bytes": zeile_heute},
            "experten_top_k": {"k": k, "bytes": exp_je_token},
            "summe": {"gguf_bytes": dicht_ohne_emb_gguf + zeile_gguf + exp_je_token,
                      "karte_heute_bytes": dicht_ohne_emb_heute + zeile_heute + exp_je_token},
        }
        werte_b = [e["bytes_je_experte"] for e in je_schicht]
        return {
            "schema": SCHEMA, "uds7modell": __version__,
            "gguf": {"pfad": str(pfad), "name": pfad.name, "datei_bytes": pfad.stat().st_size, "fassung": q.version,
                     "tensoren": len(q.tensoren)},
            "familie": q.familie,
            "konfiguration": {"schichten": int(tc["num_hidden_layers"]), "lineare_aufmerksamkeit": len(linear),
                              "volle_aufmerksamkeit": int(tc["num_hidden_layers"]) - len(linear), "experten": int(tc["num_experts"]),
                              "experten_je_token": k, "breite": int(tc["hidden_size"]), "vokabel": int(tc["vocab_size"])},
            "regeln": REGELN,
            "gruppen": gruppen,
            "summe": summe,
            "dicht": dicht_summe,
            "geroutete_experten_als_bloecke": exp_summe,
            "nicht_geladen": sorted(n for n, z in je_tensor.items() if z["karte_heute_als"] == "nicht geladen"),
            "experten_je_schicht": {"min_bytes": min(werte_b) if werte_b else 0, "max_bytes": max(werte_b) if werte_b else 0,
                                    "schichten": je_schicht},
            "je_token_gelesen": je_token,
            "tensoren": je_tensor,
        }
    finally:
        q.close()


__all__ = ["GRUPPEN", "REGELN", "SCHEMA", "gruppe_von", "zaehlen"]
