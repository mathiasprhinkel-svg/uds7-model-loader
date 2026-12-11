"""Befehlszeile `python -m uds7modell` (bzw. `uds7modell`).

    uds7modell bibliothek                         native UDiSCo-Bibliothek: Pfad, Stand, Fähigkeiten (oder Download-Hinweis)
    uds7modell konvertieren QUELLE ZIEL [...]     BF16 safetensors-Ordner oder GGUF (mit --quantisiert auch Q8_0/Q6_K/IQ3/IQ4_XS)
                                                  -> UDS7-Modellordner (Name mit -uds7)
    uds7modell info ORDNER                        Manifest: Name, Bauart, Lizenz, Größen, Zählung, Beleg
    uds7modell pruefen ORDNER [--quelle Q]        Rundreise: SHA-256 je Tensor, Experten zusammengesetzt, optional gegen die Quelle
    uds7modell antworten ORDNER --prompt TEXT     eine Antwort (Chat-Vorlage der Quelle), Pager-Zähler mit --json
    uds7modell benchmark ORDNER --aus DIR [...]   mehrachsige Messung (JSON + Markdown), Vergleich über eine Ollama-Schnittstelle
    uds7modell speicher GGUF [--aus DATEI]        Speicherbedarf je Gruppe und Typ aus der Tensortabelle: GGUF-Bytes (Graphweg,
                                                  alles als Blöcke) und wie der heutige Lader sie auf die Karte legt

`--bibliothek PFAD` (vor dem Befehl) setzt die native Bibliothek für diesen Aufruf (sonst UDISCO_LIB, ZENITH_UDISCO_DLL, die Orte
des UDiSCo-Werkzeugs)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from uds7modell import __version__


def _drucken(wert: Any, als_json: bool) -> None:
    if als_json:
        print(json.dumps(wert, ensure_ascii=False, indent=1, default=str))
        return
    if isinstance(wert, dict):
        for k, v in wert.items():
            print(f"{k}: {json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (dict, list)) else v}")
    else:
        print(wert)


def _tempo(paare: list[str] | None) -> dict[str, Any]:
    aus: dict[str, Any] = {}
    for p in paare or []:
        k, gleich, v = p.partition("=")
        if not gleich or not k:
            raise SystemExit(f"--tempo {p!r}: SCHLÜSSEL=WERT")
        try:
            aus[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            aus[k.strip()] = v
    return aus


def _optionen(a: argparse.Namespace) -> dict[str, Any]:
    o: dict[str, Any] = {"temperature": a.temperature, "num_predict": a.num_predict, "num_ctx": a.num_ctx, "seed": a.seed}
    if a.top_k is not None:
        o["top_k"] = a.top_k
    if a.top_p is not None:
        o["top_p"] = a.top_p
    if a.think is not None:
        o["think"] = a.think == "an"
    if getattr(a, "stop", None):
        o["stop"] = a.stop
    return {k: v for k, v in o.items() if v is not None}


def _gen_argumente(p: argparse.ArgumentParser) -> None:
    p.add_argument("--temperature", type=float, default=0.0, help="0 = gierig (Vorgabe)")
    p.add_argument("--top-k", type=int)
    p.add_argument("--top-p", type=float)
    p.add_argument("--num-predict", type=int, default=128)
    p.add_argument("--num-ctx", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--think", choices=("an", "aus"), help="enable_thinking der Chat-Vorlage")
    p.add_argument("--geraet", default="cpu", help="cpu oder cuda:N (Karte)")
    p.add_argument("--tempo", action="append", metavar="SCHLÜSSEL=WERT",
                   help="ram_experten, karte_experten, lese_faeden, kartenweg (aus|nachbildung|cuda), rechnen (float32|bfloat16), "
                        "experten_rechnen (torch|kern: Quant-Kern auf den GGUF-Blöcken, nur CUDA|buendel: wie kern, beim Erzeugen "
                        "geroutete und geteilter Experte einer Schicht in zwei Starts), dicht_rechnen (torch|kern: dichte "
                        "Schichten auf den float16-/bfloat16-Gewichten ohne Umwandlungskopie, nur CUDA), dicht_als (entpackt|bloecke: dichte "
                        "Gewichte bleiben als GGUF-Blöcke auf der Karte, braucht dicht_rechnen kern), experten_tabelle (aus|karte: "
                        "ganze Schichten fest auf der Karte, Bündel über die Expertentabelle ohne Abgleich, braucht experten_rechnen "
                        "buendel), fest_schichten (Obergrenze der festen Schichten), …")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="uds7modell", description="Konverter und Lader für Sprachmodelle im UDS7-Format (BF16 verlustfrei, "
                                "gchunk Lesezeit/BXF2). Systemanforderung: UDiSCo-Werkzeug von https://threadcore.de/udisco/")
    p.add_argument("--version", action="version", version=f"uds7modell {__version__}")
    p.add_argument("--bibliothek", help="Pfad der nativen Bibliothek (udisco_uds7.dll / libudisco_uds7.so)")
    p.add_argument("--json", action="store_true", help="Ausgabe als JSON")
    u = p.add_subparsers(dest="befehl", required=True)
    u.add_parser("bibliothek", help="native Bibliothek prüfen")
    k = u.add_parser("konvertieren", help="BF16-Quelle -> UDS7-Modell")
    k.add_argument("quelle")
    k.add_argument("ziel")
    k.add_argument("--name", help="Modellname (bekommt den Zusatz -uds7)")
    k.add_argument("--lizenz", help="Lizenz, an der Herstellerquelle geprüft (sonst aus Prüfsummenliste, README oder GGUF)")
    k.add_argument("--repo")
    k.add_argument("--revision")
    k.add_argument("--pruefsummen", help="Prüfsummenliste (Vorgabe <quelle>.pruefsummen.json, wenn vorhanden)")
    k.add_argument("--schichten", help="nur diese Schichten, etwa 0,1 (Ausschnitt zur Probe, nicht ladbar)")
    k.add_argument("--ohne-pruefakte", action="store_true")
    k.add_argument("--merker", help="UDS7-Datei für schon gehashte Quelldateien (spart das erneute Lesen)")
    k.add_argument("--faeden", type=int, help="Fäden der nativen Packer (UDISCO_UDS7_FAEDEN)")
    k.add_argument("--quantisiert", action="store_true",
                   help="GGUF mit Blocktypen (Q8_0, Q6_K, IQ3_XXS, IQ3_S, IQ4_XS) unverändert übernehmen, entpackt im Lader")
    k.add_argument("--begleit-aus", help="GGUF: Tokenizer und Vorlage aus diesem Herstellerordner (gegen die GGUF-Metadaten geprüft)")
    i = u.add_parser("info", help="Manifest lesen")
    i.add_argument("ordner")
    r = u.add_parser("pruefen", help="Rundreise prüfen")
    r.add_argument("ordner")
    r.add_argument("--quelle", help="zusätzlich bytegleich gegen die Quelle")
    a = u.add_parser("antworten", help="eine Antwort erzeugen")
    a.add_argument("ordner")
    a.add_argument("--prompt", required=True)
    a.add_argument("--system")
    a.add_argument("--raw", action="store_true", help="Prompt ohne Chat-Vorlage")
    a.add_argument("--stop", action="append")
    _gen_argumente(a)
    b = u.add_parser("benchmark", help="mehrachsige Messung mit Ollama-Vergleich")
    b.add_argument("ordner")
    b.add_argument("--aus", required=True, help="Ordner für das Messprotokoll (JSON + Markdown)")
    b.add_argument("--quelle", help="BF16-Quelle: Logits direkt gegen UDS7 und Lesezeit der Quelle (numpy)")
    b.add_argument("--prompt", action="append", help="Prompt (mehrfach); Vorgabe: drei feste Prompts")
    b.add_argument("--wiederholungen", type=int, default=1)
    b.add_argument("--ollama", action="append", default=[], metavar="MODELL",
                   help="Vergleichsmodell über die Ollama-Schnittstelle, etwa qwen3.6:35b-a3b-q4_K_M (mehrfach)")
    b.add_argument("--ollama-host", default=os.environ.get("OLLAMA_HOST", "127.0.0.1:11434"))
    b.add_argument("--karte", type=int, help="Kartennummer für die VRAM-Probe (nvidia-smi/NVML); ohne: keine Kartenprobe")
    b.add_argument("--ohne-lesezeit", action="store_true", help="Lesezeit aller Archive nicht messen")
    _gen_argumente(b)
    s = u.add_parser("speicher", help="Speicherbedarf aus der GGUF-Tensortabelle zählen (nur der Kopf wird gelesen)")
    s.add_argument("gguf")
    s.add_argument("--aus", help="vollständiges Ergebnis als JSON in diese Datei (mit allen Tensoren)")
    g = u.add_parser("ggml-kopf", help="Rechenweg ggml: GGUF-Kopf eines älteren Modells aus der Quelle als ggml-kopf.uds7 ablegen")
    g.add_argument("modell")
    g.add_argument("--quelle", required=True, help="die GGUF, aus der das Modell konvertiert wurde (SHA-256 gegen das Manifest)")
    g.add_argument("--ziel", help="Ablage außerhalb des Modellordners (Tempo ggml_kopf=<ziel> beim Laden)")
    g.add_argument("--ohne-sha", action="store_true", help="SHA-256 der Quelle nicht prüfen (nur Größe und Tensortabelle)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.bibliothek:
        os.environ["UDISCO_LIB"] = a.bibliothek
    from uds7modell import nativ
    from uds7modell.fehler import Uds7ModellFehler

    try:
        if a.befehl == "bibliothek":
            _drucken(nativ.info(), a.json)
        elif a.befehl == "konvertieren":
            from uds7modell import konverter

            schichten = [int(x) for x in a.schichten.split(",") if x.strip()] if a.schichten else None
            melden = None if a.json else (lambda e: print("  " + json.dumps(e, ensure_ascii=False), flush=True))
            beleg = konverter.konvertieren(a.quelle, a.ziel, name=a.name, lizenz=a.lizenz, repo=a.repo, revision=a.revision,
                                           pruefsummen=a.pruefsummen, schichten=schichten, pruefakte=not a.ohne_pruefakte,
                                           merker=a.merker, faeden=a.faeden, fortschritt=melden, quantisiert=a.quantisiert,
                                           begleit_aus=a.begleit_aus)
            _drucken(beleg if a.json else {k: beleg[k] for k in ("name", "urteil", "bytes", "roh_bytes", "quote", "rundreise",
                                                                  "pruefakten", "zaehlung", "dauer_s", "beleg")}, a.json)
            return 0 if beleg["urteil"] == "PASS" else 1
        elif a.befehl == "info":
            from uds7modell import ablage, konverter

            with ablage.Uds7Modell(a.ordner) as m:
                mf = m.manifest
                aus = {"name": mf["name"], "format": mf["format"], "quantisierung": mf.get("quantisierung"),
                       "familie": (mf.get("bauart") or {}).get("familie"), "lader": (mf.get("bauart") or {}).get("lader"),
                       "lizenz": mf.get("lizenz"), "quelle": {k: (mf.get("quelle") or {}).get(k) for k in ("art", "repo", "revision")},
                       "teil": mf.get("teil"), "bytes": m.bytes_gesamt(), "tensoren": len(mf["tensoren"]),
                       "experten_schichten": len(m.schichten_mit_experten()), "zaehlung": mf.get("zaehlung"),
                       "werkzeug": mf.get("werkzeug")}
            try:
                b = konverter.beleg_lesen(a.ordner)
                aus["beleg"] = {k: b.get(k) for k in ("urteil", "erzeugt", "dauer_s", "quote", "pruefakten")}
            except (OSError, ValueError, nativ.NativFehler) as f:
                aus["beleg"] = f"nicht lesbar: {f}"
            _drucken(aus, a.json)
        elif a.befehl == "pruefen":
            from uds7modell import konverter

            _drucken(konverter.rundreise_pruefen(a.ordner, a.quelle), a.json)
        elif a.befehl == "antworten":
            from uds7modell import lader

            m = lader.laden(a.ordner, geraet=a.geraet, tempo=_tempo(a.tempo))
            try:
                nachrichten = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.prompt}]
                optionen = {**_optionen(a), "raw": bool(a.raw)}
                if a.json:
                    _drucken(m.antworten(nachrichten, optionen=optionen), True)
                else:
                    erg = m.antworten(nachrichten, optionen=optionen, teilstueck=lambda t: print(t, end="", flush=True))
                    print()
                    z = erg["pager"]["antwort"]
                    print(f"[{erg['tokens_prompt']} + {erg['tokens_antwort']} Token, {erg['prefill_token_je_s']} / {erg['token_je_s']} "
                          f"Token/s, Experten gelesen {z['experten_gelesen']}, RAM-Treffer {z['ram_treffer']}, "
                          f"Karten-Treffer {z['karte_treffer']}, Ende {erg['fertig_grund']}]", file=sys.stderr)
            finally:
                m.close()
        elif a.befehl == "benchmark":
            from uds7modell import benchmark

            erg = benchmark.messen(a.ordner, aus=a.aus, quelle=a.quelle, prompts=a.prompt, wiederholungen=a.wiederholungen,
                                   optionen=_optionen(a), geraet=a.geraet, tempo=_tempo(a.tempo), ollama=a.ollama,
                                   ollama_host=a.ollama_host, karte=a.karte, mit_lesezeit=not a.ohne_lesezeit)
            _drucken(erg if a.json else {"json": erg["dateien"]["json"], "markdown": erg["dateien"]["markdown"]}, a.json)
        elif a.befehl == "ggml-kopf":
            from uds7modell import ggml

            _drucken(ggml.kopf_ergaenzen(a.modell, a.quelle, sha_pruefen=not a.ohne_sha, ziel=a.ziel), a.json)
        elif a.befehl == "speicher":
            from pathlib import Path

            from uds7modell import speicher

            erg = speicher.zaehlen(a.gguf)
            if a.aus:
                Path(a.aus).write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
            kurz = {k: erg[k] for k in ("gguf", "familie", "konfiguration", "summe", "dicht", "geroutete_experten_als_bloecke",
                                         "je_token_gelesen")}
            kurz["gruppen"] = {g: {x: z[x] for x in ("tensoren", "gguf_bytes", "karte_heute_bytes")} for g, z in erg["gruppen"].items()}
            if a.aus:
                kurz["aus"] = a.aus
            _drucken(kurz, a.json)
    except (Uds7ModellFehler, nativ.NativFehler, FileNotFoundError) as f:
        print(f"uds7modell: {f}", file=sys.stderr)
        return 2
    return 0


__all__ = ["main", "parser"]
