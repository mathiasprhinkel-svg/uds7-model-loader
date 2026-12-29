"""Befehlszeile `python -m uds7modell` (bzw. `uds7modell`).

    uds7modell bibliothek                         native UDiSCo-Bibliothek: Pfad, Stand, Fähigkeiten (oder Download-Hinweis)
    uds7modell konvertieren QUELLE ZIEL [...]     BF16 safetensors-Ordner oder GGUF (mit --quantisiert auch Q8_0/Q6_K/IQ3/IQ4_XS)
                                                  -> UDS7-Modellordner (Name mit -uds7); --max-datei BYTES: keine Datei
                                                  darüber (Vorgabe 2 GiB - 64 MiB), größere Tensoren in Teilarchiven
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
    p = argparse.ArgumentParser(prog="uds7modell", description="Konverter und Lader für Sprach-, Bild- und Audiomodelle im UDS7-Format (BF16 verlustfrei, "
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
    k.add_argument("--max-datei", type=int, default=None, metavar="BYTES",
                   help="höchstens so viele Bytes je Datei (Vorgabe 2 GiB - 64 MiB = 2080374784, mindestens 1 MiB); "
                        "größere Tensoren werden in Teilarchive geteilt")
    k.add_argument("--begleit-aus", help="GGUF: Tokenizer und Vorlage aus diesem Herstellerordner (gegen die GGUF-Metadaten geprüft)")
    k.add_argument("--mtp-basis", help="Qwen4exp: Zusatz gegen die ursprüngliche Basis-GGUF prüfen und separat konvertieren")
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
    sv = u.add_parser("serve", help="Server mit der Ollama-Schnittstelle (/api/chat, /api/generate, /api/tags, /api/show, /api/ps, "
                                     "/api/version, /v1/chat/completions) über die UDS7-Modelle der Ordner")
    sv.add_argument("ordner", nargs="+", help="Modellordner oder Ordner mit Modellordnern")
    sv.add_argument("--host", default="127.0.0.1", help="Adresse (Vorgabe nur der eigene Rechner)")
    sv.add_argument("--port", type=int, default=11435, help="Port (Vorgabe 11435; 11434 bleibt Ollama)")
    sv.add_argument("--max-geladen", type=int, default=1, help="höchstens so viele Modelle zugleich geladen")
    sv.add_argument("--geraet", default="cpu", help="cpu oder cuda:N (Karte)")
    sv.add_argument("--tempo", action="append", metavar="SCHLÜSSEL=WERT", help="Tempo-Vorgaben wie bei antworten")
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
    g = u.add_parser("ggml-kopf", help="Rechenweg ggml: GGUF-Kopf als ggml-kopf.uds7 ablegen -- aus der GGUF-Quelle (älteres Modell) "
                                       "oder, für ein Modell aus safetensors ohne --quelle, aus seinen Begleitdateien")
    g.add_argument("modell")
    g.add_argument("--quelle", help="die GGUF, aus der das Modell konvertiert wurde (SHA-256 gegen das Manifest); fehlt sie bei einem "
                                    "Modell aus safetensors, entsteht der Kopf aus config.json und tokenizer.json")
    g.add_argument("--ziel", help="Ablage außerhalb des Modellordners (Tempo ggml_kopf=<ziel> beim Laden)")
    g.add_argument("--ohne-sha", action="store_true", help="SHA-256 der Quelle nicht prüfen (nur Größe und Tensortabelle)")
    x = u.add_parser("gguf-auszug", help="nur-Text-GGUF aus einer GGUF mit Bild-/MTP-Teil (Ollama qwen35) in der Benennung von llama.cpp")
    x.add_argument("quelle")
    x.add_argument("ziel")
    x.add_argument("--herkunft", help="Herkunft (SHA-256 je Tensor) als JSON hierhin; Vorgabe <ziel ohne .gguf>.herkunft.json")
    x.add_argument("--schluessel", action="append", default=[], metavar="NAME=a,b,c",
                   help="fehlenden Listenschlüssel anlegen (ganze Zahlen, nie überschrieben), etwa qwen3vl.rope.dimension_sections; "
                        "verlangt --schluessel-quelle")
    x.add_argument("--schluessel-u32", action="append", default=[], metavar="NAME=n",
                   help="fehlenden Einzelschlüssel als u32 anlegen (nie überschrieben), etwa qwen3vl.n_deepstack_layers=3; "
                        "verlangt --schluessel-quelle")
    x.add_argument("--schluessel-quelle", help="Herkunft der Werte aus --schluessel/--schluessel-u32 (etwa URL und SHA-256)")
    ho = u.add_parser("holen", help="Modell wie 'ollama pull' aus einer Registry holen (SHA-256 je Blob), mit --uds7 danach als UDS7 "
                                     "ablegen; ohne --freigabe kein Netzzugriff")
    ho.add_argument("name", help="[schema://][host/][namespace/]modell[:tag], Vorgabe registry.ollama.ai/library/…:latest")
    ho.add_argument("roh_ziel", help="leerer eigener Ordner für Manifest und Blobs")
    ho.add_argument("--freigabe", help="Freigabe genau dieses Modells: der volle Name host/namespace/modell:tag (Vorgabe: keine)")
    ho.add_argument("--uds7", help="danach die Modellschicht als UDS7 in diesen leeren Ordner konvertieren")
    ho.add_argument("--rohdaten-entfernen", action="store_true", help="Blobs nur nach PASS mit bitgleicher Rundreise entfernen")
    ho.add_argument("--unsicher", action="store_true", help="http erlauben (etwa eine lokale Registry)")
    ho.add_argument("--untergrenze", type=int, help="frei nach dem Schreiben mindestens so viele Bytes (G: 50 GB, X: 20 GB vorgegeben)")
    ho.add_argument("--d-freigegeben", action="store_true", help="Laufwerk D: nach Rückfrage freigegeben")
    ho.add_argument("--herkunft", help="Herkunft als JSON hierhin; Vorgabe <roh_ziel>.herkunft.json")
    m = u.add_parser("mmproj-qwen3vl", help="mmproj (llama.cpp mtmd, qwen3vl_merger) aus dem Bildteil eines Ollama-Abbilds qwen3vl")
    m.add_argument("quelle")
    m.add_argument("ziel")
    m.add_argument("--herkunft", help="Herkunft (Umformung und SHA-256 je Tensor) als JSON hierhin; Vorgabe <ziel ohne .gguf>.herkunft.json")
    r = u.add_parser("gguf-export", help="Rückweg: die GGUF-Quelle eines Modells bytegleich aus UDS7 schreiben (SHA-256 gegen das Manifest)")
    r.add_argument("modell")
    r.add_argument("ziel")
    lg = u.add_parser("logits-lauf", help="Rechenweg ggml: Logits und Token der ersten Schritte je Gerät als <aus>.npz/.json")
    lg.add_argument("ordner")
    lg.add_argument("aus", help="Pfad ohne Endung; .json und .npz dürfen nicht vorhanden sein")
    lg.add_argument("--geraet", default="cpu", help="cuda[:N], vulkan[:N] oder cpu (cpu nur ohne sichtbare Karte)")
    lg.add_argument("--schritte", type=int, default=32)
    lg.add_argument("--gguf", help="dieselbe Rechnung aus dieser GGUF-Datei über denselben Host, bitgenau verglichen")
    lg.add_argument("--prompt", action="append", help="mehrfach; Vorgabe: zwei feste Prompts")
    lg.add_argument("--num-ctx", type=int, default=2048)
    lg.add_argument("--tempo", action="append", metavar="SCHLÜSSEL=WERT")
    mi = u.add_parser("medien-info", help="Bild-/Audiomodell: Familie, Art, Komponenten (Tensoren, Bytes), Zählung")
    mi.add_argument("ordner", nargs="?")
    mi.add_argument("--bauarten", action="store_true", help="statt eines Modells die bekannten Bild-/Audiobauarten listen")
    mg = u.add_parser("medien-gegenprobe", help="Bild-/Audiomodell aus Quelle und aus UDS7 rechnen (diffusers/transformers), Ausgabe "
                                                "bitgenau verglichen, Ladezeiten gemessen (Exitcode 0 nur bei PASS)")
    mg.add_argument("ordner")
    mg.add_argument("--quelle", required=True, help="die safetensors-Quelle (Datei oder Ordner)")
    mg.add_argument("--seed", type=int, default=0)
    mg.add_argument("--groesse", type=int, default=16, help="Kantenlänge der Latenten, Tokenzahl bzw. Latentlänge")
    mg.add_argument("--faeden", type=int, default=4)
    mx = u.add_parser("medien-ggml-gegenprobe", help="Bild-/Audiomodell aus UDS7 über den eigenen ggml-Rechenweg gegen transformers/diffusers "
                                                     "float32: Whisper (Host Fassung 19) Kodierer, Logits, gierige Folge; vae_kl, clip_text, "
                                                     "oobleck_vae, vae_wan (Medienfassung 2) Ausgabe und gestörter Graph als Negativfall (Exitcode 0 nur "
                                                     "bei PASS)")
    mx.add_argument("ordner")
    mx.add_argument("--gewichte", action="append", choices=["f16", "f32"], help="mehrfach; Vorgabe beide")
    mx.add_argument("--seed", type=int, default=0)
    mx.add_argument("--groesse", type=int, help="Whisper: Tokenzahl des festen Dekodiererschritts (4); sonst Kantenlänge der Latenten, "
                                                "Tokenzahl bzw. Latentlänge (Vorgabe je Familie)")
    mx.add_argument("--faeden", type=int, default=4)
    mx.add_argument("--bilder", type=int, default=1, help="vae_wan: Zahl der Latentbilder (Video), Vorgabe 1")
    mx.add_argument("--geraet", type=int, default=-1, help="-1 CPU (Vorgabe), sonst Kartennummer (ggml-cuda im llama-Ordner; Whisper ab "
                                                           "Medienfassung 3); die Referenz rechnet auf der CPU")
    mx.add_argument("--max-neu", type=int, default=24, help="höchstens so viele Token gierig")
    mx.add_argument("--host", help="Pfad des Hosts (sonst UDS7_GGML_HOST)")
    mx.add_argument("--llama", help="Ordner von llama.cpp/ggml (sonst UDS7_GGML_LLAMA)")
    me = u.add_parser("medien-eingabe", help="Prüfeingabe eines Bild-/Video-/Audiomodells aus dem Seed als .npz für medien-tempo (CPU)")
    me.add_argument("ordner")
    me.add_argument("ziel", help="Zieldatei .npz")
    me.add_argument("--seed", type=int, default=0)
    me.add_argument("--groesse", type=int, help="wie medien-ggml-gegenprobe (Whisper: Tokenzahl des festen Schritts, Vorgabe 4)")
    me.add_argument("--bilder", type=int, default=1, help="vae_wan: Zahl der Latentbilder")
    mt = u.add_parser("medien-tempo", help="einen Rechenweg (ggml oder torch) eines Bild-/Video-/Audiomodells in diesem Prozess messen: "
                                           "Laden, Aufwärmlauf, n Läufe, VRAM- und RAM-Spitze, Ausgabe .npz; Wache mit Zeit- und "
                                           "VRAM-Grenze (Exitcode 3 Abbruch, 4 Karte nicht frei)")
    mt.add_argument("ordner")
    mt.add_argument("eingabe", help=".npz aus medien-eingabe")
    mt.add_argument("ziel", help="Beleg .json (Ausgabe daneben als .npz)")
    mt.add_argument("--weg", required=True, choices=["ggml", "torch"])
    mt.add_argument("--geraet", type=int, default=-1, help="-1 CPU, sonst Kartennummer (ggml: GPU-Geräte von ggml; torch: cuda:N)")
    mt.add_argument("--gewichte", default="f32", choices=["f16", "f32"], help="nur ggml")
    mt.add_argument("--wiederholungen", type=int, default=5)
    mt.add_argument("--faeden", type=int, default=8)
    mt.add_argument("--stoerung", action="store_true", help="ggml: der absichtlich falsche Graph (Negativfall)")
    mt.add_argument("--tf32", action="store_true", help="torch auf der Karte mit TF32 (Bezug der Karten-Regel)")
    mt.add_argument("--zeitgrenze-s", type=float, default=600.0)
    mt.add_argument("--vram-grenze-mib", type=float, default=6000.0, help="Spitze des eigenen Bedarfs; vorher so viel frei verlangt")
    mt.add_argument("--nvml-karte", type=int, help="physische Kartennummer für NVML (Vorgabe: CUDA_VISIBLE_DEVICES bzw. --geraet)")
    mt.add_argument("--host", help="Pfad des Hosts (sonst UDS7_GGML_HOST)")
    mt.add_argument("--llama", help="Ordner von llama.cpp/ggml (sonst UDS7_GGML_LLAMA)")
    mr = u.add_parser("medien-tempo-reihe", help="Messreihe auf einer Karte aus einem Plan (JSON): je Modell Eingabe, torch und ggml "
                                                 "(f32, f16, gestört) je in einem eigenen Prozess mit Wache, Vergleich; Exitcode 0 nur "
                                                 "bei PASS, 4 wenn die Karte nicht frei ist")
    mr.add_argument("plan", help="JSON-Liste: name, ordner, optional groesse, bilder, seed, cpu_bezug")
    mr.add_argument("ziel", help="Belegordner")
    mr.add_argument("--karte", type=int, required=True, help="physische Kartennummer (PCI-Reihenfolge wie nvidia-smi)")
    mr.add_argument("--wiederholungen", type=int, default=5)
    mr.add_argument("--faeden", type=int, default=8)
    mr.add_argument("--zeitgrenze-s", type=float, default=600.0, help="je Prozess")
    mr.add_argument("--vram-grenze-mib", type=float, default=10000.0, help="je Prozess; vorher so viel frei verlangt")
    mr.add_argument("--nur", action="append", help="nur diese Einträge (Name, mehrfach)")
    mv = u.add_parser("medien-tempo-vergleich", help="Belege aus medien-tempo gegen den torch-Beleg: Abstand, Urteil je Probe (gestörter "
                                                     "Graph muss außerhalb liegen), Tempo- und Speicherzahlen (Exitcode 0 nur bei PASS)")
    mv.add_argument("bezug")
    mv.add_argument("proben", nargs="+")
    mb = u.add_parser("medien-tempo-bewerten", help="fertige Reihe (reihe.json) nach der geltenden Karten-Regel neu bewerten, ohne Messung "
                                                    "(Exitcode 0 nur bei PASS)")
    mb.add_argument("reihe", help="reihe.json aus medien-tempo-reihe")
    mb.add_argument("--ziel", help="Ausgabe (Vorgabe: reihe-bewertet.json daneben)")
    mv.add_argument("--karten-regel", action="store_true", help="Bezug torch mit TF32, Toleranz rel 5e-3 (Whisper: Logits, argmax gleich)")
    lv = u.add_parser("logits-vergleich", help="Probe gegen Bezug aus logits-lauf: PASS, OFFEN oder HALT, je Prompt auch GLEICHSTAND "
                                                       "(Exitcode 0 nur bei PASS)")
    lv.add_argument("bezug")
    lv.add_argument("probe")
    lv.add_argument("--toleranz", type=float, help="höchstes rel_max (max_abs / größtes |Logit| des Bezugs); ohne: nur bitgleich ist PASS")
    ec = u.add_parser("expertencache", help="Expertencache der Karte auf Routing-Spuren simulieren: Verdrängung, Cachegröße, "
                                            "Vorabladen, Zeitlinie gegen die Busbandbreite (ohne Karte)")
    ec.add_argument("spuren", help="Ordner mit spur-NN-*.npz (Format m5-spuren)")
    ec.add_argument("--folge", default="bf16_1", help="bf16_1 (Messung 11.12.2026) oder Spurnummern wie 1-5 oder 6,7,8,9")
    ec.add_argument("--verfahren", default="classlru", choices=("classlru", "lru", "zerfall", "kontextgewicht", "belady"))
    ec.add_argument("--slots", type=int, default=1562, help="Plätze des Caches (Experten)")
    ec.add_argument("--halbwertszeit", type=float, help="Token (classlru, zerfall, kontextgewicht); Vorgabe 128")
    ec.add_argument("--vorab", help="Vorabladen nach Router-Vorhersage der Tiefen, etwa 1 oder 1,2")
    ec.add_argument("--fenster", type=int, default=0, help="Vorabladen der häufigsten Experten der letzten n Schritte (statt --vorab)")
    ec.add_argument("-m", type=int, default=4, help="top-m je Tiefe bzw. Fenster")
    ec.add_argument("--art", default="nutzung", choices=("nutzung", "kalt"))
    ec.add_argument("--nativ", action="store_true", help="native Fassung (Bibliothek uds7_expertencache, classlru/lru)")
    ec.add_argument("--nativ-bibliothek", help="Pfad von uds7_expertencache (sonst UDS7_EXPERTENCACHE_LIB); setzt --nativ")
    ec.add_argument("--t0-ms", type=float, help="Rechenzeit je Token ohne Fehlgriff (Vorgabe Fit 12.12.2026: 27,8)")
    ec.add_argument("--bus-gbs", type=float, help="Busbandbreite Host -> Karte (Vorgabe Karte 0 gepinnt 10.12.2026: 26,642)")
    ec.add_argument("--aus", help="Ergebnis als JSON")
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
                                           mtp_basis=a.mtp_basis,
                                           begleit_aus=a.begleit_aus, max_datei=a.max_datei)
            _drucken(beleg if a.json else {k: beleg[k] for k in ("name", "urteil", "bytes", "roh_bytes", "quote", "rundreise",
                                                                  "pruefakten", "zaehlung", "max_datei", "dauer_s", "beleg")}, a.json)
            return 0 if beleg["urteil"] == "PASS" else 1
        elif a.befehl == "info":
            from uds7modell import ablage, konverter

            with ablage.Uds7Modell(a.ordner) as m:
                mf = m.manifest
                aus = {"name": mf["name"], "format": mf["format"], "quantisierung": mf.get("quantisierung"),
                       "familie": (mf.get("bauart") or {}).get("familie"), "lader": (mf.get("bauart") or {}).get("lader"),
                       "rechenwege": (mf.get("bauart") or {}).get("rechenwege"),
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
        elif a.befehl == "medien-info":
            from uds7modell import bauarten, medien

            if a.bauarten:
                _drucken({b.FAMILIE: b.beschreibung() for b in bauarten.medien.FAMILIEN}, a.json)
            elif not a.ordner:
                print("medien-info: ORDNER oder --bauarten angeben", file=sys.stderr)
                return 2
            else:
                _drucken(medien.info(a.ordner), a.json)
        elif a.befehl == "medien-gegenprobe":
            from uds7modell import medien

            erg = medien.gegenprobe(a.ordner, a.quelle, seed=a.seed, groesse=a.groesse, faeden=a.faeden)
            _drucken(erg, a.json)
            return 0 if erg["urteil"] == "PASS" else 1
        elif a.befehl == "medien-ggml-gegenprobe":
            from uds7modell import ablage, medien_ggml, medien_graphen

            with ablage.Uds7Modell(a.ordner) as m:
                familie = (m.manifest.get("bauart") or {}).get("familie")
            if familie in medien_graphen.GRAPHEN:
                erg = medien_graphen.gegenprobe(a.ordner, gewichte=a.gewichte or medien_graphen.GEWICHTE, seed=a.seed, groesse=a.groesse,
                                                faeden=a.faeden, geraet=a.geraet, host=a.host, llama=a.llama, bilder=a.bilder)
                _drucken(erg, a.json)
                return 0 if erg["urteil"] == "PASS" else 1
            erg = medien_ggml.gegenprobe_whisper(a.ordner, gewichte=a.gewichte or medien_ggml.GEWICHTE, seed=a.seed,
                                                 groesse=4 if a.groesse is None else a.groesse, faeden=a.faeden, max_neu=a.max_neu,
                                                 geraet=a.geraet, host=a.host, llama=a.llama)
            _drucken(erg, a.json)
            return 0 if all(v["urteil"] == "PASS" for v in erg["je_gewichte"].values()) else 1
        elif a.befehl == "medien-eingabe":
            from uds7modell import medien_tempo

            _drucken(medien_tempo.eingabe_schreiben(a.ordner, a.ziel, seed=a.seed, groesse=a.groesse, bilder=a.bilder), a.json)
        elif a.befehl == "medien-tempo":
            from uds7modell import medien_tempo

            erg = medien_tempo.messen(a.ordner, a.eingabe, a.ziel, weg=a.weg, geraet=a.geraet, gewichte=a.gewichte,
                                      wiederholungen=a.wiederholungen, faeden=a.faeden, stoerung=a.stoerung, host=a.host, llama=a.llama,
                                      zeitgrenze_s=a.zeitgrenze_s, vram_grenze_mib=a.vram_grenze_mib, nvml_karte=a.nvml_karte,
                                      tf32=a.tf32)
            _drucken({k: erg[k] for k in ("familie", "weg", "geraet", "gewichte", "laden_s", "median_s", "min_s", "vram", "ram_spitze_mib",
                                          "urteil")}, a.json)
        elif a.befehl == "medien-tempo-reihe":
            from uds7modell import medien_tempo

            erg = medien_tempo.reihe(a.plan, a.ziel, karte=a.karte, wiederholungen=a.wiederholungen, faeden=a.faeden,
                                     zeitgrenze_s=a.zeitgrenze_s, vram_grenze_mib=a.vram_grenze_mib, nur=a.nur)
            _drucken({k: erg[k] for k in ("karte", "urteil", "abgebrochen", "start", "ende")}, a.json)
            return 0 if erg["urteil"] == "PASS" else 4 if erg["abgebrochen"] else 1
        elif a.befehl == "medien-tempo-bewerten":
            from uds7modell import medien_tempo

            erg = medien_tempo.reihe_neu_bewerten(a.reihe, a.ziel)
            _drucken({"urteil": erg["urteil"], "eintraege": {x["name"]: (x.get("vergleich_karte") or {}).get("urteil", "kein Bezug")
                                                            for x in erg["eintraege"]}}, a.json)
            return 0 if erg["urteil"] == "PASS" else 1
        elif a.befehl == "medien-tempo-vergleich":
            from uds7modell import medien_tempo

            erg = medien_tempo.vergleichen(a.bezug, a.proben, karten_regel=a.karten_regel)
            _drucken(erg, a.json)
            return 0 if erg["urteil"] == "PASS" else 1
        elif a.befehl == "pruefen":
            from uds7modell import konverter

            _drucken(konverter.rundreise_pruefen(a.ordner, a.quelle), a.json)
        elif a.befehl == "serve":
            from uds7modell import server

            srv, gruende = server.starten(a.ordner, host=a.host, port=a.port, geraet=a.geraet, tempo=_tempo(a.tempo),
                                          max_geladen=a.max_geladen)
            for ordner, grund in gruende.items():
                print(f"nicht angemeldet: {ordner}: {grund}", file=sys.stderr)
            namen = [m.name for m in srv.register.liste()]
            print(f"uds7modell serve: http://{a.host}:{srv.server_address[1]} -- {len(namen)} Modelle: {', '.join(namen) or 'keine'}",
                  flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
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
                    # Rechenweg ggml: der Pager-Ersatz zählt nur, was er kennt (kein RAM-/Kartentreffer) -- fehlende Zähler als '-'
                    print(f"[{erg['tokens_prompt']} + {erg['tokens_antwort']} Token, {erg.get('prefill_token_je_s')} / {erg.get('token_je_s')} "
                          f"Token/s, Experten gelesen {z.get('experten_gelesen', '-')}, RAM-Treffer {z.get('ram_treffer', '-')}, "
                          f"Karten-Treffer {z.get('karte_treffer', '-')}, Ende {erg['fertig_grund']}]", file=sys.stderr)
            finally:
                m.close()
        elif a.befehl == "benchmark":
            from uds7modell import benchmark

            erg = benchmark.messen(a.ordner, aus=a.aus, quelle=a.quelle, prompts=a.prompt, wiederholungen=a.wiederholungen,
                                   optionen=_optionen(a), geraet=a.geraet, tempo=_tempo(a.tempo), ollama=a.ollama,
                                   ollama_host=a.ollama_host, karte=a.karte, mit_lesezeit=not a.ohne_lesezeit)
            _drucken(erg if a.json else {"json": erg["dateien"]["json"], "markdown": erg["dateien"]["markdown"]}, a.json)
        elif a.befehl == "ggml-kopf":
            from pathlib import Path

            from uds7modell import ggml, ggml_hf

            if a.quelle:
                _drucken(ggml.kopf_ergaenzen(a.modell, a.quelle, sha_pruefen=not a.ohne_sha, ziel=a.ziel), a.json)
            else:
                ziel = Path(a.ziel) if a.ziel else Path(a.modell) / ggml.KOPF_ARCHIV
                _drucken(ggml_hf.kopf_ablegen(a.modell, None, ziel), a.json)
        elif a.befehl == "gguf-auszug":
            from pathlib import Path

            from uds7modell import auszug

            ziel = Path(a.ziel)
            herkunft = Path(a.herkunft) if a.herkunft else ziel.with_name(ziel.stem + ".herkunft.json")
            if herkunft.exists():
                raise Uds7ModellFehler(f"Herkunft {herkunft} vorhanden")
            ergaenzen: dict[str, list[int] | int] = {}
            for s in a.schluessel:
                name, _, werte = s.partition("=")
                try:
                    zahlen = [int(x) for x in werte.split(",") if x.strip()]
                except ValueError as f:
                    raise Uds7ModellFehler(f"--schluessel {s!r}: ganze Zahlen erwartet") from f
                if not name.strip() or not zahlen:
                    raise Uds7ModellFehler(f"--schluessel {s!r}: NAME=a,b,c erwartet")
                ergaenzen[name.strip()] = zahlen
            for s in a.schluessel_u32:
                name, _, wert = s.partition("=")
                try:
                    zahl = int(wert)
                except ValueError as f:
                    raise Uds7ModellFehler(f"--schluessel-u32 {s!r}: ganze Zahl erwartet") from f
                if not name.strip() or name.strip() in ergaenzen:
                    raise Uds7ModellFehler(f"--schluessel-u32 {s!r}: NAME=n erwartet, jeder Name einmal")
                ergaenzen[name.strip()] = zahl
            erg = auszug.nur_text(a.quelle, ziel, ergaenzen=ergaenzen, ergaenzen_quelle=a.schluessel_quelle)
            herkunft.write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
            _drucken({"ziel": erg["ziel"], "herkunft": str(herkunft), "tensoren": len(erg["tensoren"]),
                      "weggelassen": len(erg["weggelassen"]), "schluessel_geaendert": erg["schluessel_geaendert"]}, a.json)
        elif a.befehl == "holen":
            from pathlib import Path

            from uds7modell import ollama_holen

            roh = Path(a.roh_ziel)
            herkunft = Path(a.herkunft) if a.herkunft else roh.with_name(roh.name + ".herkunft.json")
            if herkunft.exists():
                raise Uds7ModellFehler(f"Herkunft {herkunft} vorhanden")
            args = {"freigabe": a.freigabe, "unsicher": a.unsicher, "untergrenze": a.untergrenze, "d_freigegeben": a.d_freigegeben}
            if a.uds7:
                erg = ollama_holen.holen_und_ablegen(a.name, roh, a.uds7, rohdaten_entfernen=a.rohdaten_entfernen, **args)
            else:
                erg = ollama_holen.holen(a.name, roh, **args)
            herkunft.write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
            _drucken({k: erg.get(k) for k in ("name", "manifest_sha256", "modell", "uds7", "rohdaten_entfernt")} | {"herkunft": str(herkunft)},
                     a.json)
            if a.uds7 and (erg.get("uds7") or {}).get("urteil") != "PASS":
                return 1
        elif a.befehl == "mmproj-qwen3vl":
            from pathlib import Path

            from uds7modell import mmproj

            ziel = Path(a.ziel)
            herkunft = Path(a.herkunft) if a.herkunft else ziel.with_name(ziel.stem + ".herkunft.json")
            if herkunft.exists():
                raise Uds7ModellFehler(f"Herkunft {herkunft} vorhanden")
            erg = mmproj.qwen3vl_aus_ollama(a.quelle, ziel)
            herkunft.write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
            _drucken({"ziel": erg["ziel"], "herkunft": str(herkunft), "tensoren": len(erg["tensoren"]),
                      "sprachteil_braucht": erg["sprachteil_braucht"]}, a.json)
        elif a.befehl == "gguf-export":
            from uds7modell import rueckweg

            _drucken(rueckweg.gguf_aus_uds7(a.modell, a.ziel), a.json)
        elif a.befehl == "logits-lauf":
            from uds7modell import gegenprobe

            erg = gegenprobe.logits_lauf(a.ordner, a.aus, geraet=a.geraet, tempo=_tempo(a.tempo), schritte=a.schritte, gguf=a.gguf,
                                         prompts=a.prompt or gegenprobe.PROMPTS, n_ctx=a.num_ctx)
            kurz = {k: erg[k] for k in ("geraet", "laden_s", "dateien")}
            kurz["laeufe"] = [{k: z[k] for k in ("tokens_antwort", "prefill_token_je_s", "token_je_s")} for z in erg["laeufe"]]
            if "gguf" in erg:
                kurz["gguf"] = [{k: z[k] for k in ("ids_gleich", "logits_bitgleich", "max_abs", "token_je_s")} for z in erg["gguf"]["laeufe"]]
            _drucken(kurz, a.json)
        elif a.befehl == "logits-vergleich":
            from uds7modell import gegenprobe

            v = gegenprobe.logits_vergleichen(a.bezug, a.probe, toleranz=a.toleranz)
            _drucken(v, a.json)
            return 0 if v["urteil"] == "PASS" else 1
        elif a.befehl == "expertencache":
            from pathlib import Path

            from uds7modell import expertencache as ecm

            vb = None
            if a.vorab or a.fenster:
                vb = ecm.Vorab(tuple(int(x) for x in a.vorab.split(",")) if a.vorab else (), a.m, a.art, a.fenster)
            kw = {"halbwertszeit": a.halbwertszeit} if a.halbwertszeit is not None else {}
            if a.t0_ms is not None:
                kw["t0_s"] = a.t0_ms / 1e3
            if a.bus_gbs is not None:
                kw["bus_gbs"] = a.bus_gbs
            erg = ecm.bewerten(a.spuren, a.folge, a.verfahren, a.slots, vorab=vb, nativ=(a.nativ_bibliothek or True) if (a.nativ or a.nativ_bibliothek) else None, **kw)
            if a.aus:
                ecm.bericht_schreiben(a.aus, erg)
            kurz = {k: erg.get(k) for k in ("folge", "verfahren", "slots", "vorab", "parameter", "je_token_klein", "vorab_bilanz", "nativ")}
            kurz["klein"] = {k: erg["klein"][k] for k in ("treffer", "fehlgriffe", "quote")}
            kurz["gross"] = {k: erg["gross"][k] for k in ("treffer", "fehlgriffe", "quote")}
            kurz["zeit"] = {k: (v if not isinstance(v, dict) else {x: v[x] for x in ("ms_je_token", "token_je_s") if x in v})
                            for k, v in erg["zeit"].items()}
            if a.aus:
                kurz["aus"] = str(Path(a.aus))
            _drucken(kurz, a.json)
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
