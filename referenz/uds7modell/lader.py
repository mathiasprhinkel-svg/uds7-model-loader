"""Lader für konvertierte UDS7-Modelle: lesen, Bauart aufbauen, Experten über den Pager, antworten.

 Der Lader liest direkt
aus den Archiven (nativ, Speicherabbild; nichts wird auf die Platte entpackt) und hält die Werte bitgleich zur Quelle (BF16).

**Pager** (`ExpertenPager`): Experten je Route aus `pager-schicht-<ii>.uds7`, in zwei Stufen zwischengespeichert --
`karte_experten` (auf dem Rechengerät, nur wenn es eine Karte ist) und `ram_experten` (im RAM), je LRU. Fehlt ein Experte in
beiden, wird er gelesen: auf der CPU dekodiert die Bibliothek beim Lesen (Exponentenfenster, Feldcodierer), oder mit
`kartenweg='cuda'` gehen die Chunks gespeichert (Exponentenfenster unverändert) in einen Kartenpuffer, werden komprimiert auf die
Karte kopiert und dort vom Kartenkern dekodiert (Starter `udisco_karte` des Werkzeugs, PTX mit NVRTC, Start auf dem torch-Strom); `kartenweg='nachbildung'` rechnet denselben Kern auf dem Rechner. In beiden
Fällen prüft der Lader Fehlerbits und die beiden Summen je Stück gegen die beim Schreiben abgelegten, bevor ein Wert benutzt wird.
Auf dem Kartenweg cuda liegen dekodierte Experten nur in der Kartenstufe; die RAM-Stufe hält dort die gesammelten, noch
komprimierten Stücke je Experte (Bytes und Stücktabelle, so wie sie auf die Karte gehen). Ein Treffer dort spart das Sammeln aus dem Archiv (Vorprobe
10.12.2026: 7,3-7,8 ms je Experte gegen 0,2-1,4 ms für Kopie, Kern und Abgleich); ihre Grenze ist der RAM-Betrag, den die
dekodierte Stufe hätte (`ram_experten` × Expertengröße), komprimiert passen rund anderthalbmal so viele Experten hinein.

**Zähler**: `anfragen`, `karte_treffer` (kc_treffer),
`ram_treffer`, `experten_gelesen` (aus der Ablage), `karte_geladen` (kc_geladen, RAM bzw. Lesen -> Karte), `karte_verdraengt`,
`ram_verdraengt` (verdraengt), `bytes_gepackt` (aus dem Archiv gelesene gespeicherte Bytes), `bytes_entpackt`, `bytes_karte` (kc_bytes; auf dem
Kartenweg cuda die komprimiert kopierten Bytes samt Stücktabelle),
`lade_sekunden`, `dekodier_s_cpu`, `dekodier_s_karte`; abgeleitet `trefferquote_karte`, `trefferquote_ram`, `dekodier_mb_je_s`,
`lade_mb_je_s` (entpackte Bytes je Sekunde derselben Messung). `antworten` liefert
sie unter `pager` je Antwort (Prefill und Erzeugen getrennt, je erzeugtem Token) und gesamt.

**Tempo** (`TEMPO_VORGABE`): Schlüssel für RAM-Anteil, Obergrenze,
Reserve und Lesefäden, dazu `karte_abstand_gb` (wie `kartencache_abstand_gb`), `karte_experten`, `ram_experten` (feste Zahl statt
Rechnung), `kartenweg`, `rechnen`, `experten_rechnen` und `dicht_rechnen`. Ändert nie Werte, nur Zeit und Speicher -- außer den
Kernwegen: `experten_rechnen='kern'` rechnet die Experten mit den exakten float32-Werten der GGUF-Blöcke statt mit der
float16-Entpackung des torch-Wegs (Rundung anders, belegt näher an float32); `experten_rechnen='buendel'` rechnet beim
Erzeugen (eine Stelle je Schritt) geroutete Experten und geteilten Experten einer Schicht in zwei Kartenstarts mit float32-Summe in
fester Folge (Prefill wie 'kern'); `dicht_rechnen='kern'` rechnet die dichten Schichten auf den float16-/bfloat16-Gewichten
ohne Umwandlungskopie, mit float32-Summe in eigener Reihenfolge; `dicht_als='bloecke'` lässt blockquantisierte dichte
Gewichte als GGUF-Blöcke auf der Karte (`Blockgewicht`), der Kern rechnet mit deren exakten float32-Werten statt der float16-Entpackung,
die Einbettung entpackt nur die Zeilen der Token; `experten_tabelle='karte'` legt die Experten ganzer Schichten fest
auf die Karte (so viele, wie in die Kartengrenze passen, höchstens `fest_schichten`) und rechnet diese Schichten beim Erzeugen über die
Expertentabelle ohne Abgleich mit dem Rechner, Werte bitgleich zum Bündel.

**Chat**: Prompt aus der Chat-Vorlage der Quelle (Jinja in der unveränderlichen Sandbox), Tokenizer aus `tokenizer.json` der
Quelle (Bibliothek `tokenizers`), Erzeugen mit Zustand je Schicht und den Ollama-Optionen temperature, top_p, top_k,
num_predict, num_ctx, stop, seed, think, raw."""
from __future__ import annotations

import ctypes
import json
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import ablage as A
from uds7modell import bauarten, nativ, quanten
from uds7modell.fehler import BauartFehler, TabellenFehler, TorchFehlt, Uds7ModellFehler
from uds7modell.quellen import DTYPES, oeffnen
from uds7modell.torch_spaet import spaet, wirklich

#: torch erst beim ersten Gebrauch (eigener Rechenweg, Kartenwege); der Rechenweg ggml läuft ohne torch (`torch_spaet`)
torch = spaet(globals(), "torch")

OPTIONEN = ("temperature", "top_p", "top_k", "num_predict", "num_ctx", "stop", "seed", "think", "raw")
NUM_CTX_VORGABE = 4096
NUM_PREDICT_VORGABE = 512
#: Vorgaben (ram_anteil, ram_hoechstens_gb, ram_reserve_gb, lese_faeden;
#: karte_abstand_gb wie kartencache_abstand_gb)
TEMPO_VORGABE: dict[str, Any] = {"ram_anteil": 0.4, "ram_hoechstens_gb": 24.0, "ram_reserve_gb": 16.0, "lese_faeden": 8,
                                 "karte_abstand_gb": 2.5, "karte_experten": None, "ram_experten": None, "kartenweg": "aus",
                                 "rechnen": "float32", "experten_rechnen": "torch", "dicht_rechnen": "torch", "dicht_als": "entpackt",
                                 "experten_tabelle": "aus", "fest_schichten": None, "graph": "aus", "einbettung": "karte",
                                 "rechenweg": None, "ggml_ordner": None, "ggml_host": None, "ggml_kopf": None, "ggml_cpu_moe": None,
                                 "ggml_reserve_gb": None, "ggml_ctx": None, "ggml_batch": None, "ggml_faeden": None, "ggml_flash": -1, "ggml_kv": None,
                                 "ggml_schicht_ab": None, "ggml_schicht_gruppe": None,
                                 "ggml_schicht_reserve": None, "ggml_schicht_behalten": None,
                                 "ggml_mtp_fenster": None,
                                 "ggml_mtp": None, "ggml_mtp_n": None, "ggml_mtp_grund": None, "ggml_mtp_ram": None, "ggml_spec": None,
                                 "ggml_mtp_breite": None, "ggml_mtp_bezug": None,
                                 "ggml_spec_typen": None, "ggml_spur": None, "ggml_zeit": None, "ggml_zeit_grenzen": None,
                                 "ggml_abbild": None, "ggml_abbild_reserve_gb": None,
                                 "ggml_moe_cache": None, "ggml_moe_cache_reserve_mib": None, "ggml_moe_quelle": None,
                                 "ggml_gpu_schichten": None, "ggml_op_offload": None,
                                 "ggml_vorlauf": None, "ggml_moe_vorwaermen": None, "ggml_moe_cpu_anteil": None, "ggml_ubatch": None,
                                 "ggml_promptweg": None, "ggml_prompt_wieder": None, "ggml_karten": None,
                                 "ggml_profil": None, "ggml_min_tps": None, "ggml_freihalten": None,
                                 "ggml_ctx_max": None,
                                 "drosselung": None}
#: drosselung = Windows-Energiedrosselung des eigenen Prozesses (Modul `drossel`, Rechenweg ggml): None/"aus" = abschalten, "an" = Windows
#:   überlassen (Akkubetrieb); auch Umgebungsvariable UDS7MODELL_DROSSELUNG; ein Fehlschlag hält das Laden nie an
#: ggml_karten = Verteilung auf mehrere Karten (Host-Symbol u7g_karten_setzen): None/"auto" = mit Gerät "cuda" oder "vulkan" ohne Nummer wählt
#:   der Lader selbst (kartenwahl: rechnen, kurz messen, merken), mit Nummer ("cuda:0") bleibt es bei genau dieser Karte; "neu" verwirft
#:   die gemerkte Wahl und misst noch einmal, "eine" schaltet die Verteilung ab, eine Liste wie "0,1" verteilt fest auf diese Karten; Grund im Ladestand kartenwahl
#: ggml_mtp = Ordner eines UDS7-Modells nur mit der MTP-/NextN-Schicht (verlustfreie Spekulation, nur temperature 0), ggml_mtp_n =
#: Entwurfslänge (Vorgabe ggml.MTP_N), ggml_mtp_grund = Grundlänge bei zwei Längen (0 = immer ggml_mtp_n), ggml_mtp_ram = Experten der MTP-Schicht im RAM, ggml_spec = Pfad der Bibliothek uds7_spec
#: ggml_mtp_breite = feste Stapelbreite jedes Prüfschritts (1 .. 1 + ggml_mtp_n; ggml rechnet je Breite mit anderen Kernen),
#: ggml_mtp_bezug = Bezugslauf R_breite ohne Entwürfe
#: ggml_spec_typen = Bitmaske der Entwerfer (1 MTP, 2/4/8/16/32 n-gram simple/map-k/map-k4v/mod/cache; n-gram hat Vorrang)
#: ggml_spur = Routing-Spur der MoE-Schichten aufzeichnen (Host ab Fassung 6, cb_eval; langsamer, nur für Spurläufe)
#: ggml_abbild = False: roh abgelegte Eingangstensoren (per_layer_token_embd, token_embd) kopieren statt aus der Datei abbilden
#:   (Host ab Fassung 9, Vorgabe: abbilden, wenn das Mitglied roh und zusammenhängend liegt und llama den u7g-Patch trägt)
#: ggml_moe_cache = Expertencache der Karte (Host ab Fassung 10, upstream llama_moe_cache): None nach dem Kartenbus ("frei" ab
#:   ggml.MOE_CACHE_LINK_GBS und nur, wenn Experten im RAM liegen müssten, sonst aus; Grund im Ladestand moe_cache.wahl), "aus" aus, "frei" Größe nach freiem
#:   Kartenspeicher minus ggml_moe_cache_reserve_mib (Vorgabe ggml.MOE_CACHE_RESERVE_MIB), sonst MiB; die Experten aller
#:   Stammschichten liegen dann gepinnt im RAM, die Karte rechnet sie aus dem Cache und lädt Fehlgriffe nach (keine auf der CPU)
#: ggml_moe_cpu_anteil = Anteil der Fehlgriffe des Expertencaches, den die CPU aus den Host-Experten rechnet statt sie hochzuladen
#:   (upstream moe_cache_cpu_share, Host-Symbol u7g_moe_cache_cpu_anteil_setzen): None/"aus" = 0 (alle hochladen), sonst 0..1; nur mit
#:   ggml_moe_cache, Fäden dann wie bei Experten im RAM; Ladestand moe_cache.cpu_anteil; gemessen 22.12.2026: verworfen beim Erzeugen (Qwen4,
#:   langsamer als Anteil 0), bleibt als Schalter (ggml.moe_cpu_anteil_vorgabe)
#: ggml_ubatch = Teilschritt des Prefills (n_ubatch, Host-Symbol u7g_ubatch_setzen): None = min(ggml_batch, 512), sonst 1..ggml_batch;
#:   mit Experten im RAM und op_offload trägt ein größerer Teilschritt die Experten seltener über den Bus; Rechenpuffer und Reserve
#:   wachsen mit; Ladestand ubatch; im Cache-Weg auf 16-GB-Karten ohne eigene Werte ggml_batch/ggml_ubatch 1024 und Reserve 2048
#:   (ggml.cache_teilschritt_vorgaben, gemessen und mit rentabilitaet.abwaegen geprüft 22.12.2026; Ladestand cache_teilschritt)
#:   ohne Expertencache, wenn das Modell auch mit 1024 ganz auf der Karte bleibt (cpu_moe 0), auf 16-GB-Karten ohne eigene Werte ggml_batch/ggml_ubatch/
#:   ggml_cpu_moe/ggml_reserve_gb ggml_batch/ggml_ubatch 1024 (ggml.ganz_teilschritt_vorgaben, abwaegen rentabel 22.12.2026, Karte 1;
#:   Ladestand ganz_teilschritt); MoE-Modelle, die nur mit 256 ganz passen: 256 (GANZ_TEILSCHRITT_KLEIN, gemessen 23.12.2026, Karte 0)
#: ggml_promptweg = Weg je Prompt-Länge (Host-Symbol u7g_promptweg_setzen, Patch llama_set_moe_bypass): None/"aus" = aus, sonst n >= 2 --
#:   Prompts mit 2 bis n-1 Token ohne Expertencache und op_offload (Experten im RAM auf der CPU); nur mit ggml_moe_cache; Ladestand
#:   promptweg; Tempo UNVERIFIED (ggml.promptweg_vorgabe)
#: ggml_prompt_wieder = gemeinsamen Prompt-Anfang mit dem vorigen Lauf im Speicher lassen (Host-Symbol u7g_prefill_wieder, llama_memory_seq_rm
#:   wie llama-server mit cache_prompt): None/False/0/"aus" = jeder Prompt ganz neu (Vorgabe), "an" = übernehmen, wenn der Host es kann
#:   (opt-in, Gleichheit noch nicht für alle Fälle belegt). Übernommen wird nur bis zur Teilschrittgrenze (darunter Grund 4); rekurrente
#:   und hybride Speicher und ein fehlendes SWA-Fenster rechnen ganz neu (Grund im Ergebnis prompt_wieder); Ladestand prompt_wieder
#: ggml_op_offload = Operationen mit Gewichten im RAM ab 32 Token je Stapel auf der Karte rechnen (llama op_offload, Host Fassung 18): None
#:   aus, wenn Experten ohne Cache im RAM liegen und der Kartenbus unter ggml.MOE_CACHE_LINK_GBS bleibt, sonst Vorgabe von llama.cpp
#: ggml_vorlauf = Token des Vorlaufs nach dem Laden (Prefill, baut den Graphen und berührt die Expertenseiten; Vorgabe
#:   ggml.VORLAUF_TOKEN, "aus" ohne); Zeit im Ladestand vorlauf
#: ggml_moe_vorwaermen = Token, mit denen der Expertencache nach dem Laden über den Schrittweg vorgewärmt wird (ggml.moe_vorwaermen,
#:   gemischter Text ggml.MOE_VORWAERM_TEXT); Vorgabe None = aus, wirkt nur mit Expertencache; Zeit und Cachezähler getrennt im
#:   Ladestand moe_vorwaermen. Mit ggml_moe_quelle "ring" setzt ggml.ring_vorgaben die offenen Werte
#:   ggml_moe_vorwaermen 512 und ggml_moe_cache_reserve_mib 1024 (ggml.RING_VORGABEN, Reihe 4), Herkunft im
#:   Ladestand ring_vorgaben; ein gesetzter Wert (auch "aus") bleibt
#: ggml_moe_quelle = woher die Fehlgriffe kommen (Host ab Fassung 11, C2): "abbild" Datei-Abbild der roh abgelegten Expertentensoren,
#:   an Ort und Stelle gepinnt; "gepinnt" Kopie in den gepinnten Host-Puffer (C1); "ring"/"ring_direkt" Abbild ohne Pinnen, Fehlgriffe über den Ring des upstream-Lesers
#:   (C2b, Fassung 12); None = gepinnt (C2a verworfen: Arbeitssatz, ggml.moe_quelle)
#: None (Vorgabe ab 12.12.2026) = ggml, wenn Host und llama.cpp gefunden werden, sonst eigen mit Grund (`rechenweg_waehlen`);
#: eigen = Bauart des Moduls (Python/torch mit den Kernen der Kartenbibliothek); ggml = nativer Host uds7_ggml über ggml/llama.cpp
#: (MIT, extern), die GGUF-Blöcke kommen aus UDS7 direkt in die ggml-Puffer (nur Modelle mit GGUF-Blöcken)
#: auto = gleich None (Zweig bf16-nativ); der Kopf darf auch aus den Begleitdateien eines safetensors-Modells entstehen
RECHENWEGE = ("auto", "eigen", "ggml")
KARTENWEGE = ("aus", "nachbildung", "cuda")
#: torch = Experten entpackt und mit torch gerechnet (bisheriger Weg); kern = Quant-Kern direkt auf den GGUF-Blöcken;
#: buendel = wie kern, beim Erzeugen (eine Stelle) aber geroutete und geteilter Experte einer Schicht in zwei Starts (
#: UDiSCo ab 1.42.6)
EXPERTEN_RECHNEN = ("torch", "kern", "buendel")
#: torch = dichte Schichten mit torch (Gewichte je Aufruf in die Rechenart umgewandelt); kern = Quant-Kern auf den float16-/
#: bfloat16-Gewichten mit float32-Summe, ohne Umwandlungskopie (UDiSCo ab 1.42.4)
DICHT_RECHNEN = ("torch", "kern")
#: entpackt = blockquantisierte dichte Gewichte beim Laden entpackt (float16, bisheriger Weg); bloecke = sie bleiben als GGUF-Blöcke
#: auf der Karte, der Quant-Kern rechnet auf ihnen, die Einbettung entpackt nur die Zeilen der Token (braucht
#: dicht_rechnen kern und ein Modell mit GGUF-Blöcken). Typen, die die Kartenbibliothek nicht rechnet, bleiben entpackt.
DICHT_ALS = ("entpackt", "bloecke")
#: aus = Experten über den Pager (LRU); karte = die Experten ganzer Schichten liegen fest auf der Karte (je Rolle ein Puffer), das
#: Bündel liest Nummern und Gewichte des Routers selbst von der Karte und die Adressen aus der Expertentabelle -- kein Abgleich mit dem
#: Rechner je Schicht (braucht experten_rechnen buendel und UDiSCo ab 1.42.8). Werte bitgleich zum Bündel.
EXPERTEN_TABELLE = ("aus", "karte")
#: aus = je Token `vorwaerts` (Python je Schicht); karte = der Erzeugungsschritt als CUDA-Graph über alle Schichten (/e1;
#: braucht experten_tabelle karte mit allen Schichten fest und eine Bauart mit `graph_schritt`)
GRAPH = ("aus", "karte")
#: karte = die Einbettung liegt (als Blöcke oder entpackt) auf der Karte; rechner = die Einbettung als Blöcke bleibt im Arbeitsspeicher, je
#: Token wird nur die Zeile entpackt und kopiert (wie llama.cpp; braucht dicht_als bloecke und einen eigenen Kopf lm_head)
EINBETTUNG = ("karte", "rechner")
#: Stellen des K/V-Puffers im Graph-Schritt: Bedarf der Antwort (Prompt + num_predict), aufgerundet auf dieses Vielfache, höchstens num_ctx
GRAPH_STELLEN = 1024
#: dichte Blöcke: höchstens so viele Kernstarts zu QUANT_Q_MAX Zeilen je Aufruf (Prefill darüber: entpacken und torch)
BLOCK_STARTS_MAX = 8
#: Experten je Kartenstart: begrenzt den Zwischenpuffer auf der Karte (Prefill fragt viele Experten einer Schicht zugleich an)
KARTE_GRUPPE = 16
STUECK_BYTES = ctypes.sizeof(nativ.Stueck)
#: die ortsabhängigen Felder eines Stücks (Rest des Stücks beschreibt nur seinen Inhalt)
STUECK_FELDER = np.dtype({"names": ["anfang", "ziel", "rolle", "einheit0", "einheiten"],
                          "formats": ["<u8", "<u8", "<u4", "<u4", "<u4"],
                          "offsets": [nativ.Stueck.anfang.offset, nativ.Stueck.ziel.offset, nativ.Stueck.rolle.offset,
                                      nativ.Stueck.einheit0.offset, nativ.Stueck.einheiten.offset], "itemsize": ctypes.sizeof(nativ.Stueck)})
ZAEHLER = ("anfragen", "karte_treffer", "ram_treffer", "experten_gelesen", "karte_geladen", "karte_verdraengt", "ram_verdraengt",
           "bytes_gepackt", "bytes_entpackt", "bytes_karte", "lade_sekunden", "dekodier_s_cpu", "dekodier_s_karte")


def _bf16(a: np.ndarray) -> Any:
    return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)


# --- Pager -------------------------------------------------------------------------------------------------------------------------


class ExpertenPager:
    """Experten je Schicht aus den Ablagen eines `ablage.Uds7Modell`, zwei LRU-Stufen (Karte, RAM), Lesen parallel."""

    def __init__(self, modell: A.Uds7Modell, *, ram_experten: int | None = None, karte_experten: int | None = 0,
                 lese_faeden: int = 8, kartenweg: str = "aus") -> None:
        if kartenweg not in KARTENWEGE:
            raise Uds7ModellFehler(f"kartenweg {kartenweg!r}: {' oder '.join(KARTENWEGE)}")
        self.modell = modell
        self.ram_experten = None if ram_experten is None else max(0, int(ram_experten))
        self.karte_experten = None if karte_experten is None else max(0, int(karte_experten))
        self.lese_faeden = max(1, int(lese_faeden))
        self.kartenweg = kartenweg
        self._ram: OrderedDict[tuple[int, int], tuple[Any, Any, Any]] = OrderedDict()
        self._karte: OrderedDict[tuple[int, int, Any], tuple[Any, Any, Any]] = OrderedDict()
        #: Kartenweg cuda: gespeicherte Stücke je Experte (Bytes, Stücktabelle als uint8, Einheiten), Grenze in Bytes
        self._ram_gepackt: OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray, int]] = OrderedDict()
        self.ram_gepackt_grenze = 0
        self._ram_gepackt_bytes = 0
        self._gespeichert: dict[tuple[int, int], int] = {}
        #: Expertentabelle: Schicht -> je Rolle ein Puffer [Experten, Schritt] (uint8, Schritt = Bytes der Rolle auf 16
        #: aufgerundet) und die Bytes je Rolle; diese Experten liegen fest, die LRU-Stufen gelten für sie nicht
        self._fest: dict[int, tuple[tuple[Any, Any, Any], tuple[int, int, int]]] = {}
        self._sperre = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._kerne: dict[int, Any] = {}
        self._ptx: str | None = None
        self.zaehler: dict[str, Any] = {k: (0.0 if k.endswith(("_s", "sekunden")) else 0) for k in ZAEHLER}
        s = modell.schichten_mit_experten()
        self.experte_bytes = sum(modell.ablage(s[0]).bytes_je_rolle) if s else 0
        #: GGUF-Blöcke: Experten gehen roh (uint8) durch RAM- und Kartenstufe, entpackt werden sie bei der Rechnung (GgufGewichte)
        self.quantisiert = bool(s) and modell.ablage(s[0]).roh_bytes is not None
        if self.quantisiert and kartenweg != "aus":
            raise Uds7ModellFehler(f"kartenweg {kartenweg!r} dekodiert nur BF16-Experten; GGUF-Blöcke ({'/'.join(modell.ablage(s[0]).dtypes)}) "
                                   "gehen mit kartenweg 'aus' roh auf die Karte und werden dort entpackt")

    def _pool_holen(self) -> ThreadPoolExecutor | None:
        if self.lese_faeden < 2:
            return None
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.lese_faeden, thread_name_prefix="uds7modell-pager")
        return self._pool

    def _gespeichert_von(self, s: int, j: int) -> int:
        k = (s, j)
        if k not in self._gespeichert:
            self._gespeichert[k] = self.modell.ablage(s).gespeichert(j)
        return self._gespeichert[k]

    def _lru(self, cache: OrderedDict, grenze: int | None, k: tuple[Any, ...], w: Any, zaehler: str) -> None:
        if grenze == 0:
            return
        cache[k] = w
        cache.move_to_end(k)
        while grenze is not None and len(cache) > grenze:
            cache.popitem(last=False)
            self.zaehler[zaehler] += 1

    def _lesen(self, s: int, j: int) -> tuple[tuple[Any, Any, Any], float]:
        t0 = time.perf_counter()
        g, u, d = self.modell.ablage(s).experte(j)
        if self.quantisiert:
            return (torch.from_numpy(g), torch.from_numpy(u), torch.from_numpy(d)), time.perf_counter() - t0
        return (_bf16(g), _bf16(u), _bf16(d)), time.perf_counter() - t0

    def _kern(self, geraet: Any) -> Any:
        """Der CUDA-Kartenkern je Karte (PTX einmal je Pager übersetzt)."""
        nr = int(geraet.index) if geraet.index is not None else int(torch.cuda.current_device())
        with self._sperre:
            kern = self._kerne.get(nr)
        if kern is None:
            if self._ptx is None:
                self._ptx = nativ.ptx()
            kern = nativ.Cuda(nr, ptx_text=self._ptx)
            with self._sperre:
                self._kerne[nr] = kern
        return kern

    def _karte_lesen(self, s: int, js: list[int], geraet: Any = None) -> tuple[dict[int, tuple[Any, Any, Any]], int]:
        """Experten über den Kartenkern: mit `geraet` (CUDA) auf der Karte, sonst die Nachbildung auf dem Rechner. Rückgabe die
        Werte und die Zahl der Treffer in der gepackten RAM-Stufe (nicht aus dem Archiv gelesen)."""
        abl = self.modell.ablage(s)
        gruppe = KARTE_GRUPPE if geraet is not None else max(1, len(js))
        aus: dict[int, tuple[Any, Any, Any]] = {}
        treffer = 0
        for i in range(0, len(js), gruppe):
            werte, tr = self._karte_gruppe(s, abl, js[i:i + gruppe], geraet)
            aus.update(werte)
            treffer += tr
        return aus, treffer

    def _sammeln(self, abl: Any, js: list[int]) -> tuple[np.ndarray, Any, dict[str, int], list[str]]:
        mitglieder, rollen, ziele, namen = [], [], [], []
        for p, j in enumerate(js):
            for r, rolle in enumerate(A.ROLLEN):
                mitglieder.append(A.experten_mitglied(j, rolle))
                rollen.append(r)
                ziele.append(p * abl.werte[r])
                namen.append(f"{abl.pfad.name}: Experte {j} {rolle}")
        puffer, tabelle, zahlen = abl.archiv.karte_sammeln(mitglieder, rollen, ziele, faeden=min(2, self.lese_faeden))
        return puffer, tabelle, zahlen, namen

    @staticmethod
    def _zerlegen(abl: Any, js: list[int], puffer: np.ndarray, tabelle: Any, zahlen: dict[str, int]
                  ) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """Gesammelte Gruppe in Stücke je Experte, jeweils so, als wäre der Experte allein gesammelt (Anfang, Ziel und erste
        Einheit ab 0). Prüft, dass die Stücke eines Experten zusammenhängen und in seinen Zielbereich schreiben."""
        anzahl = int(zahlen["stuecke"])
        roh = np.frombuffer(tabelle, dtype=np.uint8, count=anzahl * STUECK_BYTES).reshape(anzahl, STUECK_BYTES)
        st = roh.view(STUECK_FELDER).reshape(-1)
        stuecke_je = [len(abl.kartensummen(j)) for j in js]
        if sum(stuecke_je) != anzahl or np.any(np.diff(st["anfang"].astype(np.int64)) <= 0):
            raise nativ.NativFehler(f"{abl.pfad.name}: Stücktabelle passt nicht zu den Experten {js} ({anzahl} Stücke, erwartet "
                                    f"{sum(stuecke_je)})")
        werte = np.asarray(abl.werte, dtype=np.uint64)
        aus, a = [], 0
        for p, k in enumerate(stuecke_je):
            b = a + k
            teil = st[a:b]
            if np.any(teil["ziel"] // werte[teil["rolle"]] != p):
                raise nativ.NativFehler(f"{abl.pfad.name}: Stücke von Experte {js[p]} schreiben außerhalb seines Zielbereichs")
            anfang = int(teil["anfang"][0])
            ende = int(st["anfang"][b]) if b < anzahl else (int(zahlen["bytes"]) + 7) // 8 * 8
            zeilen = roh[a:b].copy()
            z = zeilen.view(STUECK_FELDER).reshape(-1)
            z["anfang"] -= np.uint64(anfang)
            z["ziel"] -= np.uint64(p) * werte[z["rolle"]]
            z["einheit0"] -= z["einheit0"][0]
            aus.append((puffer[anfang:ende].copy(), zeilen, int(z["einheiten"].sum())))
            a = b
        return aus

    def _ram_gepackt_ablegen(self, k: tuple[int, int], eintrag: tuple[np.ndarray, np.ndarray, int]) -> None:
        if self.ram_gepackt_grenze <= 0:
            return
        alt = self._ram_gepackt.pop(k, None)
        if alt is not None:
            self._ram_gepackt_bytes -= alt[0].nbytes + alt[1].nbytes
        # Ein einzelner zu grosser Experte darf den vorhandenen Cache nicht leeren.
        groesse = eintrag[0].nbytes + eintrag[1].nbytes
        if groesse <= self.ram_gepackt_grenze:
            self._ram_gepackt[k] = eintrag
            self._ram_gepackt_bytes += groesse
        while self._ram_gepackt_bytes > self.ram_gepackt_grenze and self._ram_gepackt:
            _, (b, z, _e) = self._ram_gepackt.popitem(last=False)
            self._ram_gepackt_bytes -= b.nbytes + z.nbytes
            self.zaehler["ram_verdraengt"] += 1

    @staticmethod
    def _zusammensetzen(abl: Any, teile: list[tuple[np.ndarray, np.ndarray, int]]
                        ) -> tuple[list[tuple[int, np.ndarray]], np.ndarray, int, int]:
        """Gruppe aus Stücken je Experte (Platz p in der Reihenfolge von `teile`): Lage der Bytes im Puffer, Stücktabelle (uint8),
        Pufferlänge ohne die 16 Nullbytes am Ende, Zahl der Stücke. Anfang, Ziel und erste Einheit laufen fortlaufend weiter."""
        zeilen, lagen, versatz, einheit = [], [], 0, 0
        werte_r = np.asarray(abl.werte, dtype=np.uint64)
        for p, (b, z, e) in enumerate(teile):
            z = z.copy()
            f = z.view(STUECK_FELDER).reshape(-1)
            f["anfang"] += np.uint64(versatz)
            f["ziel"] += np.uint64(p) * werte_r[f["rolle"]]
            f["einheit0"] += np.uint32(einheit)
            zeilen.append(z)
            lagen.append((versatz, b))
            versatz += b.nbytes
            einheit += e
        tab = np.concatenate(zeilen).reshape(-1)
        return lagen, tab, versatz, len(tab) // STUECK_BYTES

    def _karte_gruppe(self, s: int, abl: Any, js: list[int], geraet: Any) -> tuple[dict[int, tuple[Any, Any, Any]], int]:
        namen_alle = [f"{abl.pfad.name}: Experte {j} {rolle}" for j in js for rolle in A.ROLLEN]
        erwartet = np.concatenate([abl.kartensummen(j) for j in js])
        gepackt_an = geraet is not None and self.ram_gepackt_grenze > 0
        if not gepackt_an:
            puffer, tabelle, zahlen, namen = self._sammeln(abl, js)
            gelesen_bytes, treffer = zahlen["bytes"], 0
        else:
            with self._sperre:
                teile: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
                for j in js:
                    w = self._ram_gepackt.get((s, j))
                    if w is not None:
                        self._ram_gepackt.move_to_end((s, j))
                        teile[j] = w
                treffer = len(teile)
                self.zaehler["ram_treffer"] += treffer
            frisch = [j for j in js if j not in teile]
            gelesen_bytes = 0
            if frisch:
                puffer, tabelle, zahlen, _ = self._sammeln(abl, frisch)
                gelesen_bytes = zahlen["bytes"]
                neu = self._zerlegen(abl, frisch, puffer, tabelle, zahlen)
                with self._sperre:
                    for j, e in zip(frisch, neu, strict=True):
                        teile[j] = e
                        self._ram_gepackt_ablegen((s, j), e)
        t0 = time.perf_counter()
        if geraet is None:
            felder = [np.empty((len(js), *f), dtype=np.uint16) for f in abl.formen]
            stand = nativ.karte_nachbildung(puffer, tabelle, zahlen["stuecke"], [f.reshape(-1) for f in felder],
                                            faeden=min(2, self.lese_faeden))
            nativ.stand_pruefen(stand, erwartet, namen)
            werte = {j: (_bf16(felder[0][p]), _bf16(felder[1][p]), _bf16(felder[2][p])) for p, j in enumerate(js)}
            kopiert = 0
        else:
            if not gepackt_an:
                n, anzahl = (zahlen["bytes"] + 7) // 8 * 8, int(zahlen["stuecke"])
                tab = np.frombuffer(tabelle, dtype=np.uint8, count=anzahl * STUECK_BYTES).copy()
                karte = torch.empty(n + 16 + tab.size, dtype=torch.uint8, device=geraet)
                karte[:n].copy_(torch.from_numpy(puffer[:n]))
            else:
                lagen, tab, n, anzahl = self._zusammensetzen(abl, [teile[j] for j in js])
                karte = torch.empty(n + 16 + tab.size, dtype=torch.uint8, device=geraet)
                for v, b in lagen:
                    karte[v:v + b.nbytes].copy_(torch.from_numpy(b))
            karte[n:n + 16].zero_()
            karte[n + 16:].copy_(torch.from_numpy(tab))
            ziel = [torch.empty((len(js), *f), dtype=torch.bfloat16, device=geraet) for f in abl.formen]
            stand_k = torch.zeros(3 * anzahl, dtype=torch.int32, device=geraet)
            self._kern(geraet).start(torch.cuda.current_stream(geraet).cuda_stream, karte.data_ptr(), n + 16, karte.data_ptr() + n + 16,
                                     tab.ctypes.data_as(ctypes.c_void_p), anzahl, [z.data_ptr() for z in ziel], [z.numel() for z in ziel],
                                     stand_k.data_ptr())
            stand = stand_k.cpu().numpy().view(np.uint32).reshape(-1, 3)     # wartet auf den Strom
            nativ.stand_pruefen(stand, erwartet, namen_alle)
            # je Experte eigener Speicher: die Kartenstufe zählt Experten, ein Gruppenpuffer bliebe sonst mit dem letzten Verweis stehen
            werte = {j: (ziel[0][p].clone(), ziel[1][p].clone(), ziel[2][p].clone()) for p, j in enumerate(js)}
            kopiert = int(karte.numel())
            del karte, ziel, stand_k
        with self._sperre:
            self.zaehler["dekodier_s_karte"] += time.perf_counter() - t0
            self.zaehler["bytes_gepackt"] += gelesen_bytes
            self.zaehler["bytes_karte"] += kopiert
        return werte, treffer

    def fest_laden(self, s: int, geraet: Any) -> Any:
        """Alle Experten der Schicht s fest auf `geraet` (Expertentabelle): je Rolle ein zusammenhängender Puffer
        [Experten, Schritt] (uint8; Schritt = Bytes der Rolle auf 16 aufgerundet, jeder Experte beginnt 16-Byte-ausgerichtet), parallel
        aus der Ablage gelesen (SHA-256 je Rolle wie `experte`). `holen` liefert diese Experten danach als Sichten der Puffer, ohne
        LRU-Stufen. Nur GGUF-Blöcke. Rückgabe die Expertentabelle int64 [Experten, 3]: Adressen von gate, up, down je Experte."""
        if not self.quantisiert:
            raise Uds7ModellFehler("Expertentabelle: nur Experten als GGUF-Blöcke")
        s = int(s)
        ziel = torch.device(geraet)
        abl = self.modell.ablage(s)
        n, roh = int(abl.n), [int(b) for b in abl.roh_bytes]
        schritt = [(b + 15) // 16 * 16 for b in roh]
        wirt = [np.zeros((n, sb), dtype=np.uint8) for sb in schritt]
        t0 = time.perf_counter()

        def lesen(j: int) -> None:
            abl.experte(j, [wirt[r][j, :roh[r]] for r in range(len(roh))])

        pool = self._pool_holen()
        if pool is not None and n > 1:
            list(pool.map(lesen, range(n)))
        else:
            for j in range(n):
                lesen(j)
        puffer = tuple(torch.from_numpy(w).to(ziel) for w in wirt)
        basis = torch.tensor([p.data_ptr() for p in puffer], dtype=torch.int64)
        tabelle = (basis.unsqueeze(0) + torch.arange(n, dtype=torch.int64).unsqueeze(1) * torch.tensor(schritt, dtype=torch.int64)).to(ziel)
        gepackt = sum(self._gespeichert_von(s, j) for j in range(n))
        with self._sperre:
            self._fest[s] = (puffer, (roh[0], roh[1], roh[2]))   # type: ignore[assignment]
            for key in list(self._karte):
                if key[0] == s:
                    del self._karte[key]
            for j in range(n):
                self._ram.pop((s, j), None)
            self.zaehler["experten_gelesen"] += n
            self.zaehler["bytes_gepackt"] += gepackt
            self.zaehler["bytes_entpackt"] += n * self.experte_bytes
            if ziel.type != "cpu":
                self.zaehler["karte_geladen"] += n
                self.zaehler["bytes_karte"] += n * self.experte_bytes
            self.zaehler["lade_sekunden"] += time.perf_counter() - t0
        return tabelle

    def fest_info(self) -> dict[str, Any]:
        """Fest gelegte Schichten der Expertentabelle: Schichten, Experten, Bytes der Puffer (mit Ausrichtung)."""
        with self._sperre:
            return {"schichten": sorted(self._fest), "experten": sum(int(p[0].shape[0]) for p, _ in self._fest.values()),
                    "bytes": sum(int(t.numel()) for p, _ in self._fest.values() for t in p)}

    def holen(self, s: int, js: Sequence[int], geraet: Any = None) -> dict[int, tuple[Any, Any, Any]]:
        """gate, up, down der Experten `js` der Schicht s (bfloat16) auf `geraet`."""
        s = int(s)
        # Pro Aufruf nur einmal je Experte dekodieren und übertragen.
        js = list(dict.fromkeys(int(j) for j in js))
        ziel = torch.device(geraet) if geraet is not None else torch.device("cpu")
        if ziel.type == "cuda" and ziel.index is None:
            ziel = torch.device("cuda", torch.cuda.current_device())
        fest = self._fest.get(s)
        if fest is not None:
            (pg, pu, pd), (bg, bu, bd) = fest
            ort = pg.device
            if ziel == ort:
                with self._sperre:
                    self.zaehler["anfragen"] += len(js)
                    self.zaehler["karte_treffer" if ort.type != "cpu" else "ram_treffer"] += len(js)
                return {j: (pg[j, :bg], pu[j, :bu], pd[j, :bd]) for j in js}
        karte_an = ziel.type != "cpu" and self.karte_experten != 0
        # Nur die unter der Sperre erhaltenen eigenen Treffer zählen.
        treffer_karte: set[int] = set()
        aus: dict[int, tuple[Any, Any, Any]] = {}
        fehlt: list[int] = []
        t0 = time.perf_counter()
        with self._sperre:
            self.zaehler["anfragen"] += len(js)
            for j in js:
                k = (s, j)
                kk = (s, j, ziel)
                if karte_an and kk in self._karte:
                    self._karte.move_to_end(kk)
                    aus[j] = self._karte[kk]
                    treffer_karte.add(j)
                    self.zaehler["karte_treffer"] += 1
                elif k in self._ram:
                    self._ram.move_to_end(k)
                    aus[j] = self._ram[k]
                    self.zaehler["ram_treffer"] += 1
                else:
                    fehlt.append(j)
        auf_karte_dekodiert = self.kartenweg == "cuda" and ziel.type == "cuda"
        neu_auf_karte: set[int] = set()
        if fehlt:
            treffer_gepackt = 0
            if self.kartenweg in ("nachbildung", "cuda"):
                gelesen, treffer_gepackt = self._karte_lesen(s, fehlt, ziel if auf_karte_dekodiert else None)
                dekodiert = 0.0
                if auf_karte_dekodiert:
                    neu_auf_karte = set(gelesen)
            else:
                pool = self._pool_holen()
                paare = list(pool.map(lambda j: self._lesen(s, j), fehlt)) if pool is not None and len(fehlt) > 1 else \
                    [self._lesen(s, j) for j in fehlt]
                gelesen = {j: w for j, (w, _) in zip(fehlt, paare, strict=True)}
                dekodiert = sum(d for _, d in paare)
                gepackt = sum(self._gespeichert_von(s, j) for j in fehlt)
            with self._sperre:
                self.zaehler["experten_gelesen"] += len(fehlt) - treffer_gepackt
                self.zaehler["bytes_entpackt"] += len(fehlt) * self.experte_bytes
                self.zaehler["dekodier_s_cpu"] += dekodiert
                if self.kartenweg == "aus":
                    self.zaehler["bytes_gepackt"] += gepackt
                for j, w in gelesen.items():
                    if j not in neu_auf_karte:
                        self._lru(self._ram, self.ram_experten, (s, j), w, "ram_verdraengt")
                    aus[j] = w
        if ziel.type != "cpu":
            for j in js:
                k = (s, j, ziel)
                if j in treffer_karte:
                    continue
                w = aus[j] if j in neu_auf_karte else tuple(t.to(ziel, non_blocking=True) for t in aus[j])
                with self._sperre:
                    self.zaehler["karte_geladen"] += 1
                    if j not in neu_auf_karte:
                        self.zaehler["bytes_karte"] += self.experte_bytes
                    if karte_an:
                        self._lru(self._karte, self.karte_experten, k, w, "karte_verdraengt")
                aus[j] = w  # type: ignore[assignment]
        with self._sperre:
            self.zaehler["lade_sekunden"] += time.perf_counter() - t0
        return aus

    def schnappschuss(self) -> dict[str, Any]:
        with self._sperre:
            return dict(self.zaehler)

    @staticmethod
    def differenz(nach: dict[str, Any], vor: dict[str, Any]) -> dict[str, Any]:
        return {k: (round(nach[k] - vor[k], 4) if isinstance(nach[k], float) else nach[k] - vor[k]) for k in ZAEHLER}

    @staticmethod
    def quoten(z: dict[str, Any]) -> dict[str, Any]:
        anfragen = int(z.get("anfragen") or 0)
        rest = anfragen - int(z.get("karte_treffer") or 0)
        entpackt = int(z.get("bytes_entpackt") or 0)
        dekodier_s = float(z.get("dekodier_s_cpu") or 0) + float(z.get("dekodier_s_karte") or 0)
        lade_s = float(z.get("lade_sekunden") or 0)
        return {"trefferquote_karte": round(z["karte_treffer"] / anfragen, 4) if anfragen else None,
                "trefferquote_ram": round(z["ram_treffer"] / rest, 4) if rest else None,
                "dekodier_mb_je_s": round(entpackt / dekodier_s / 1e6, 2) if entpackt and dekodier_s > 0 else None,
                "lade_mb_je_s": round(entpackt / lade_s / 1e6, 2) if entpackt and lade_s > 0 else None}

    def info(self) -> dict[str, Any]:
        z = self.schnappschuss()
        z = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in z.items()}
        with self._sperre:
            im_ram, auf_karte = len(self._ram) + len(self._ram_gepackt), len(self._karte)
            gepackt = {"im_ram_gepackt": len(self._ram_gepackt), "ram_gepackt_bytes": self._ram_gepackt_bytes,
                       "ram_gepackt_grenze": self.ram_gepackt_grenze}
        return {**z, **self.quoten(z), "im_ram": im_ram, "auf_karte": auf_karte, **gepackt, "ram_experten": self.ram_experten,
                "karte_experten": self.karte_experten, "lese_faeden": self.lese_faeden, "kartenweg": self.kartenweg,
                "experte_bytes": self.experte_bytes}

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        with self._sperre:
            self._ram.clear()
            self._ram_gepackt.clear()
            self._ram_gepackt_bytes = 0
            self._karte.clear()
            self._fest.clear()
            kerne, self._kerne = list(self._kerne.values()), {}
        for k in kerne:
            k.close()


# --- Gewichtsquellen ---------------------------------------------------------------------------------------------------------------
class Blockgewicht:
    """Eine blockquantisierte dichte Matrix, wie sie in der GGUF liegt: `roh` uint8 [Zeilen, Zeilenbytes] (Blöcke je
    Zeile hintereinander, zusammenhängend), `typ` der GGUF-Typ, `shape` (Zeilen, Spalten) der Werte. Rechnet nicht selbst: der
    `DichtRechner` gibt die Blöcke dem Quant-Kern; `to(dtype)` entpackt (Rückfall, bitgleich zu `quanten.entpacken_torch`),
    `to(geraet)` verschiebt die Blöcke, `zeilen_entpacken(idx)` entpackt nur Zeilen (Einbettung, float32 wie get_rows in ggml)."""

    def __init__(self, typ: str, roh: Any, shape: Sequence[int]) -> None:
        zeilen, spalten = (int(v) for v in shape)
        if roh.dtype != torch.uint8 or roh.dim() != 2 or int(roh.shape[0]) != zeilen \
                or int(roh.shape[1]) != quanten.bytes_fuer(typ, spalten):
            raise Uds7ModellFehler(f"Blockgewicht {typ}: Blöcke {tuple(roh.shape)} passen nicht zu {zeilen} x {spalten}")
        self.typ, self.roh, self.shape = typ, roh.contiguous(), torch.Size((zeilen, spalten))

    @property
    def device(self) -> Any:
        return self.roh.device

    @property
    def nbytes(self) -> int:
        return int(self.roh.numel())

    def dim(self) -> int:
        return 2

    def numel(self) -> int:
        return int(self.shape[0]) * int(self.shape[1])

    def to(self, ziel: Any) -> Any:
        if isinstance(ziel, torch.dtype):
            return quanten.entpacken_torch(self.typ, self.roh, tuple(self.shape), ziel_dtype=ziel)
        return self if torch.device(ziel) == self.roh.device else Blockgewicht(self.typ, self.roh.to(ziel), self.shape)

    def __getitem__(self, teil: Any) -> Blockgewicht:
        if not isinstance(teil, slice) or teil.step not in (None, 1):
            raise Uds7ModellFehler("Blockgewicht: nur zusammenhängende Zeilenbereiche")
        roh = self.roh[teil]
        return Blockgewicht(self.typ, roh, (int(roh.shape[0]), int(self.shape[1])))

    def zeilen_entpacken(self, idx: Any) -> Any:
        """Die Zeilen `idx` (long) entpackt, float32 [len(idx), Spalten]."""
        z = self.roh.index_select(0, idx.to(self.roh.device))
        return quanten.entpacken_torch(self.typ, z, (int(z.shape[0]), int(self.shape[1])), ziel_dtype=torch.float32)

    def __repr__(self) -> str:
        return f"Blockgewicht({self.typ}, {tuple(self.shape)}, {self.roh.device})"


class HostEinbettung(Blockgewicht):
    """Einbettung als Blöcke im Arbeitsspeicher (Tempo einbettung rechner): `to(geraet)` lässt die Blöcke im Speicher,
    `zeilen_entpacken(idx)` entpackt die Zeilen auf dem Rechner (dieselben Schritte wie auf der Karte, `quanten.entpacken_torch`) und
    kopiert sie nach `ziel`. Spart den Kartenspeicher der Tabelle (Qwen3.6 Q6_K: 397 MiB); je Token eine Zeile."""

    def __init__(self, typ: str, roh: Any, shape: Sequence[int], ziel: Any) -> None:
        super().__init__(typ, roh, shape)
        self.ziel = torch.device(ziel)

    def to(self, ziel: Any) -> Any:
        if isinstance(ziel, torch.dtype):
            return super().to(ziel)
        return self

    def zeilen_entpacken(self, idx: Any) -> Any:
        z = self.roh.index_select(0, idx.to(self.roh.device))
        return quanten.entpacken_torch(self.typ, z, (int(z.shape[0]), int(self.shape[1])), ziel_dtype=torch.float32).to(self.ziel)


class DichtRechner:
    """Dichte Schichten auf dem Quant-Kern: y = x W^T mit W in float16 oder bfloat16 (so wie die Gewichte auf der Karte
    liegen) und x in float32, Summe in float32 -- ohne die Umwandlungskopie `W.to(float32)` des torch-Wegs bei jedem Aufruf. Die Werte
    von W sind dieselben (die Umwandlung ist exakt); nur die Reihenfolge der Summe ist eine andere als bei cuBLAS, deshalb nicht
    bitgleich zum torch-Weg, aber die Karte bitgleich zur Nachbildung. Liefert None (der Aufrufer rechnet mit torch), wenn der Fall
    nicht passt: anderer dtype oder anderes Gerät, mehr als QUANT_Q_MAX Eingabezeilen (Prefill: dort lohnt die Kopie), Spalten kein
    Vielfaches von 8, nicht zusammenhängend oder nicht 16-Byte-ausgerichtet. `zaehler` je Weg.

    `Blockgewicht`: der Kern rechnet direkt auf den GGUF-Blöcken mit den float32-Werten von dequantize_row_* (ggml), in
    Starts zu QUANT_Q_MAX Zeilen, höchstens BLOCK_STARTS_MAX Starts; sonst (Prefill, Rechner, Typ der Bibliothek unbekannt) None,
    und der Aufrufer entpackt (`Blockgewicht.to`) und rechnet mit torch. Zähler `bloecke` und `bloecke_rueckfall`."""

    def __init__(self, karte: Any) -> None:
        self.karte = karte
        self.zaehler = {"kern": 0, "torch": 0, "bloecke": 0, "bloecke_rueckfall": 0}

    def _bloecke(self, x: Any, w: Blockgewicht) -> Any:
        k = self.karte
        spalten = int(x.shape[-1])
        q = x.numel() // spalten if spalten else 0
        if (k is None or x.dtype != torch.float32 or x.device.type != "cuda" or (x.device.index or 0) != k.nr or w.device != x.device
                or int(w.shape[1]) != spalten or spalten % 8 or not 1 <= q <= nativ.QUANT_Q_MAX * BLOCK_STARTS_MAX or not k.typ_da(w.typ)):
            self.zaehler["bloecke_rueckfall"] += 1
            return None
        xc = x.reshape(q, spalten).contiguous()
        if xc.data_ptr() % 16:
            self.zaehler["bloecke_rueckfall"] += 1
            return None
        zeilen = int(w.shape[0])
        y = torch.empty((q, zeilen), dtype=torch.float32, device=x.device)
        strom = torch.cuda.current_stream(x.device).cuda_stream
        for a in range(0, q, nativ.QUANT_Q_MAX):      # a ist Vielfaches von 8: x-Teil bleibt 16-Byte-ausgerichtet (spalten % 8 == 0)
            n = min(nativ.QUANT_Q_MAX, q - a)
            k.matvec_eins(strom, w.typ, zeilen, spalten, w.roh.data_ptr(), xc[a].data_ptr(), y[a].data_ptr(), n)
        self.zaehler["bloecke"] += 1
        return y.view(*x.shape[:-1], zeilen)

    def __call__(self, x: Any, w: Any) -> Any:
        if isinstance(w, Blockgewicht):
            return self._bloecke(x, w)
        k = self.karte
        typ = nativ.DICHT_TYPEN.get(str(w.dtype).replace("torch.", ""))
        spalten = int(x.shape[-1])
        q = x.numel() // spalten if spalten else 0
        if (k is None or typ is None or x.dtype != torch.float32 or x.device.type != "cuda" or (x.device.index or 0) != k.nr
                or w.device != x.device or w.dim() != 2 or int(w.shape[1]) != spalten or spalten % 8 or not 1 <= q <= nativ.QUANT_Q_MAX
                or not w.is_contiguous() or w.data_ptr() % 16):
            self.zaehler["torch"] += 1
            return None
        xc = x.reshape(q, spalten).contiguous()
        if xc.data_ptr() % 16:
            self.zaehler["torch"] += 1
            return None
        zeilen = int(w.shape[0])
        y = torch.empty((q, zeilen), dtype=torch.float32, device=x.device)
        # xc und y gehören dem Caching-Allocator von torch: Freigabe und Wiederverwendung sind in der Folge des Stroms geordnet
        k.matvec_eins(torch.cuda.current_stream(x.device).cuda_stream, typ, zeilen, spalten, w.data_ptr(), xc.data_ptr(), y.data_ptr(), q)
        self.zaehler["kern"] += 1
        return y.view(*x.shape[:-1], zeilen)



class Uds7Gewichte:
    """Gewichte eines konvertierten Modells: Tensoren aus den Tensorarchiven, Experten über den Pager."""

    def __init__(self, modell: A.Uds7Modell, pager: ExpertenPager) -> None:
        self.modell, self.pager = modell, pager
        self.konfiguration = modell.konfiguration()
        self.namen = modell.namen

    def hat(self, name: str) -> bool:
        return name in self.namen

    def tensor(self, name: str) -> Any:
        return self.modell.torch(name)

    def experten(self, s: int, js: Sequence[int], geraet: Any = None) -> dict[int, tuple[Any, Any, Any]]:
        return self.pager.holen(s, js, geraet)


class QuellGewichte:
    """Dieselben Gewichte direkt aus der Quelle (Gegenprobe 'direkt geladen'), Experten nach der Regel der Bauart."""

    def __init__(self, quelle: Any) -> None:
        self.quelle = quelle if hasattr(quelle, "roh") else oeffnen(quelle)
        self.konfiguration = self.quelle.konfiguration
        modul = bauarten.python_lader(self.quelle.familie)
        self.modul = modul
        self.regeln = modul.experten_regel(self.konfiguration, self.quelle.tensoren)
        self.namen = set(self.quelle.tensoren) - {v[r] for v in self.regeln.values() for r in ("gate_up", "down")}

    def hat(self, name: str) -> bool:
        return name in self.namen

    def tensor(self, name: str) -> Any:
        e = self.quelle.tensoren[name]
        a = np.array(self.quelle.array(name))
        return _bf16(a) if e.dtype == "BF16" else torch.from_numpy(a.astype(DTYPES[e.dtype][0], copy=False))

    def experten(self, s: int, js: Sequence[int], geraet: Any = None) -> dict[int, tuple[Any, Any, Any]]:
        r = self.regeln[int(s)]
        gu, dn = self.quelle.bits(r["gate_up"]), self.quelle.bits(r["down"])
        aus = {}
        for j in js:
            teile = self.modul.zerlegen(gu, dn, int(j), int(r["breite"]))
            w = tuple(_bf16(np.array(t)) for t in teile)
            aus[int(j)] = tuple(t.to(geraet) for t in w) if geraet is not None else w
        return aus


class GgufGewichte:
    """Gewichte aus einer GGUF-Quelle (auch blockquantisiert): Namen und Werte der Bauart über deren GGUF-Abbildung
    (`gguf_abbildung`, `gguf_umrechnen`). Blöcke werden erst auf dem Zielgerät entpackt (`quanten`, bitgleich zu ggml): F32 bleibt
    float32, blockquantisierte Tensoren werden `entpackt` (Vorgabe float16). Experten einer Schicht werden je Rolle gemeinsam
    entpackt. `quelle`: konvertiertes Modell (`ablage.Uds7Modell`, Experten über den Pager) oder die GGUF selbst (`GgufQuelle`,
    Gegenprobe 'direkt geladen').

    `bloecke_typen` (None = aus): blockquantisierte dichte Matrizen dieser Typen liefert `tensor` als `Blockgewicht`
    (Blöcke unverändert, Umordnungen der Bauart auf Blockebene, `gguf_umrechnen_bloecke`), die Einbettung in jedem Typ mit Entpackung;
    passt die Umrechnung nicht auf Blöcke, wird wie bisher entpackt. `als_bloecke`: Name -> Bytes der so gelieferten Tensoren."""

    def __init__(self, quelle: Any, pager: ExpertenPager | None = None, *, geraet: Any = "cpu", entpackt: Any = None) -> None:
        self.quelle, self.pager = quelle, pager
        self.geraet = torch.device(geraet)
        self.entpackt = torch.float16 if entpackt is None else entpackt
        self.uds7 = hasattr(quelle, "manifest")
        md = (quelle.manifest.get("bauart") or {}).get("konfiguration") if self.uds7 else quelle.konfiguration
        familie = (quelle.manifest.get("bauart") or {}).get("familie") if self.uds7 else quelle.familie
        modul = bauarten.holen(familie)
        if modul is None or not hasattr(modul, "gguf_abbildung"):
            raise BauartFehler(f"Bauart {familie!r} ohne GGUF-Abbildung")
        self.modul, self.metadaten = modul, dict(md or {})
        self.konfiguration = modul.gguf_konfiguration(self.metadaten, self._form("token_embd.weight")[0])
        # Schritt 'optional' (Bauart qwen35): der GGUF-Tensor darf fehlen (gebundene Einbettung ohne output.weight)
        self.abbildung = {n: (g, u) for n, (g, u) in modul.gguf_abbildung(self.konfiguration).items()
                          if self._hat(g) or "optional" not in u.split()}
        fehlt = sorted(g for g, _ in self.abbildung.values() if not self._hat(g))
        if fehlt:
            raise BauartFehler(f"GGUF-Tensoren fehlen: {fehlt[:5]}")
        self.namen = set(self.abbildung)
        self.regeln = None if self.uds7 else modul.experten_regel(self.metadaten, quelle.tensoren)
        #: Quant-Kern (`nativ.QuantKarte`) für `experten_rechnen`; None = Experten über den torch-Weg der Bauart
        self.quant_karte: Any = None
        #: MoE-Bündel: `moe_buendel` rechnet beim Erzeugen geroutete und geteilten Experten in zwei Starts
        self.buendel = False
        #: Aufrufe je Weg (je Schicht und Vorwärtsschritt einer): `experten_rechnen` kern/torch, `moe_buendel` buendel, dessen Rückfall
        #: (Prefill, anderer Typ oder andere Form) buendel_rueckfall -- dann rechnet `experten_rechnen`
        self.kern_zaehler = {"kern": 0, "torch": 0, "buendel": 0, "buendel_rueckfall": 0, "tabelle": 0}
        #: Expertentabelle: Schicht -> Tabelle int64 [Experten, 3] auf der Karte (`ExpertenPager.fest_laden`);
        #: `moe_buendel` rechnet diese Schichten ohne Abgleich mit dem Rechner (Zähler tabelle), Fehlerbits in `tabelle_fehler`
        self.tabellen: dict[int, Any] = {}
        self.tabelle_fehler: Any = None
        self.bloecke_typen: set[str] | None = None
        self.als_bloecke: dict[str, int] = {}
        #: Einbettung als Blöcke im Arbeitsspeicher (`HostEinbettung`, Tempo einbettung rechner); nur mit eigenem Kopf lm_head
        self.einbettung_rechner = False
        self.rechner_bytes = 0

    def _hat(self, g: str) -> bool:
        return self.quelle.hat(g) if self.uds7 else g in self.quelle.tensoren

    def _form(self, g: str) -> tuple[int, ...]:
        return tuple(int(x) for x in (self.quelle.eintrag(g)["form"] if self.uds7 else self.quelle.tensoren[g].form))

    def _dtype(self, g: str) -> str:
        return str(self.quelle.eintrag(g)["dtype"] if self.uds7 else self.quelle.tensoren[g].dtype)

    def _roh(self, g: str) -> Any:
        a = self.quelle.numpy(g) if self.uds7 else np.array(self.quelle.roh(g))
        return torch.from_numpy(np.ascontiguousarray(a).reshape(-1).view(np.uint8))

    def hat(self, name: str) -> bool:
        return name in self.namen

    def _als_bloecke(self, name: str, g: str, umrechnung: str, d: str) -> Blockgewicht | None:
        form = self._form(g)
        einbettung = name.endswith("embed_tokens.weight")
        if (self.bloecke_typen is None or not quanten.ist_quantisiert(d) or len(form) != 2
                or not (einbettung or d in self.bloecke_typen)):
            return None
        _, wb, bb = quanten.NACH_NAME[d]
        rechner = einbettung and self.einbettung_rechner and self.hat("lm_head.weight") and self.geraet.type == "cuda"
        roh = self._roh(g).reshape(int(form[0]), -1)
        if not rechner:
            roh = roh.to(self.geraet)
        umordnen = getattr(self.modul, "gguf_umrechnen_bloecke", None)
        roh = roh.contiguous() if not umrechnung else (umordnen(umrechnung, roh, wb, bb, self.konfiguration) if umordnen else None)
        if roh is None:
            return None
        if rechner:
            w: Blockgewicht = HostEinbettung(d, roh, form, self.geraet)
            self.rechner_bytes += w.nbytes
            return w
        w = Blockgewicht(d, roh, form)
        self.als_bloecke[name] = w.nbytes
        return w

    def tensor(self, name: str) -> Any:
        g, umrechnung = self.abbildung[name]
        d = self._dtype(g)
        b = self._als_bloecke(name, g, umrechnung, d)
        if b is not None:
            return b
        zd = self.entpackt if quanten.ist_quantisiert(d) else torch.float32
        w = quanten.entpacken_torch(d, self._roh(g).to(self.geraet), self._form(g), ziel_dtype=zd)
        return self.modul.gguf_umrechnen(umrechnung, w, self.konfiguration)

    def _experten_typen(self, s: int) -> tuple[list[str], list[tuple[int, ...]]]:
        """GGUF-Typen und Formen (je Experte) von gate, up, down der Schicht s."""
        if self.pager is not None:
            abl = self.quelle.ablage(s)
            return [str(d) for d in abl.dtypes], [tuple(int(v) for v in f) for f in abl.formen]
        r = self.regeln[int(s)]
        namen = [r[x] for x in A.ROLLEN]
        return [str(self.quelle.tensoren[n].dtype) for n in namen], [tuple(int(v) for v in self.quelle.tensoren[n].form[1:]) for n in namen]

    def _experten_roh(self, s: int, js: list[int], ziel: Any) -> dict[int, tuple[Any, Any, Any]]:
        """Rohblöcke (uint8) von gate, up, down je Experte auf `ziel`: über den Pager oder aus der GGUF selbst."""
        if self.pager is not None:
            return self.pager.holen(s, js, ziel)
        r = self.regeln[int(s)]
        felder = [self.quelle.roh(r[x]).reshape(int(r["n"]), -1) for x in A.ROLLEN]
        return {j: tuple(torch.from_numpy(np.array(f[j])).to(ziel) for f in felder) for j in js}  # type: ignore[misc]

    def experten_rechnen(self, s: int, x: Any, j: Any, w: Any) -> Any:
        """Die gerouteten Experten der Schicht s direkt auf ihren GGUF-Blöcken (Quant-Kern auf der Karte): x [T, H] im
        Rechentyp, j [T, k] Experten, w [T, k] Gewichte; Ergebnis wie der torch-Weg der Bauart, sum_k w * down(silu(gate x) * up x).
        None (die Bauart rechnet dann wie bisher, `kern_zaehler['torch']`), wenn kein Quant-Kern geöffnet ist, x nicht auf dessen
        Karte liegt oder ein Typ der Schicht nicht unterstützt wird.

        Die Blöcke werden nicht entpackt: der Kern liest sie so, wie sie auf der Karte liegen (Pager-Kartenstufe), und rechnet
        float32 mit den Werten von dequantize_row_* (ggml). Der torch-Weg entpackt nach `entpackt` (Vorgabe float16) und rundet die
        Gewichte dabei; das Ergebnis ist deshalb nicht bitgleich zum torch-Weg, sondern näher an der float32-Rechnung der GGUF-Werte
        (Beleg in den Tests). Zeilen nach Experte sortiert, je Eintrag bis zu acht; die Summe über k in fester Reihenfolge (ohne
        atomare Addition), damit Läufe wiederholbar bleiben."""
        k = self.quant_karte
        if k is None or x.device.type != "cuda" or (x.device.index or 0) != k.nr:
            self.kern_zaehler["torch"] += 1
            return None
        dtypes, formen = self._experten_typen(s)
        if any(not k.typ_da(d) for d in dtypes) or formen[0] != formen[1] or formen[2] != formen[0][::-1]:
            self.kern_zaehler["torch"] += 1
            return None
        zw, hx = formen[0]                                  # Zwischenbreite, Breite des Netzes
        t, kk = int(j.shape[0]), int(j.shape[1])
        jc = j.reshape(-1).cpu().numpy()                    # ein Abgleich mit dem Rechner (wie torch.unique im torch-Weg)
        folge = np.argsort(jc, kind="stable")
        experten, anzahl = np.unique(jc, return_counts=True)
        roh = self._experten_roh(s, [int(e) for e in experten], x.device)
        geraet, n = x.device, t * kk
        folge_k = torch.from_numpy(folge).to(geraet, non_blocking=True)
        xs = x.float().index_select(0, torch.div(folge_k, kk, rounding_mode="floor")).contiguous()   # [n, hx], nach Experte
        gu = torch.empty((2, n, zw), dtype=torch.float32, device=geraet)
        unten = torch.empty((n, hx), dtype=torch.float32, device=geraet)
        q_max = nativ.QUANT_Q_MAX
        stuecke = [(int(e), r0 + a, min(q_max, int(m) - a)) for e, r0, m in
                   zip(experten.tolist(), np.concatenate(([0], np.cumsum(anzahl)[:-1])).tolist(), anzahl.tolist(), strict=True)
                   for a in range(0, int(m), q_max)]
        strom = torch.cuda.current_stream(geraet).cuda_stream
        px, pg, pu = xs.data_ptr(), gu[0].data_ptr(), gu[1].data_ptr()
        x_ein = [px + r * hx * 4 for _, r, _ in stuecke]
        q = [m for _, _, m in stuecke]
        g_w = [roh[e][0].data_ptr() for e, _, _ in stuecke]
        u_w = [roh[e][1].data_ptr() for e, _, _ in stuecke]
        g_y = [pg + r * zw * 4 for _, r, _ in stuecke]
        u_y = [pu + r * zw * 4 for _, r, _ in stuecke]
        if dtypes[0] == dtypes[1]:                          # gate und up in einem Start
            k.matvec(strom, dtypes[0], zw, hx, g_w + u_w, x_ein + x_ein, g_y + u_y, q + q)
        else:
            k.matvec(strom, dtypes[0], zw, hx, g_w, x_ein, g_y, q)
            k.matvec(strom, dtypes[1], zw, hx, u_w, x_ein, u_y, q)
        h = torch.nn.functional.silu(gu[0]) * gu[1]         # [n, zw] float32
        ph, pd = h.data_ptr(), unten.data_ptr()
        k.matvec(strom, dtypes[2], hx, zw, [roh[e][2].data_ptr() for e, _, _ in stuecke], [ph + r * zw * 4 for _, r, _ in stuecke],
                 [pd + r * hx * 4 for _, r, _ in stuecke], q)
        dt = x.dtype
        beitrag = unten.to(dt) * w.reshape(-1).index_select(0, folge_k).unsqueeze(-1)
        zurueck = torch.empty_like(beitrag)
        zurueck.index_copy_(0, folge_k, beitrag)            # zurück in die Folge (Token, Platz); Ziele eindeutig
        self.kern_zaehler["kern"] += 1
        # roh hält die Blöcke bis hier am Leben; der Strom ordnet Kern und Freigabe (Caching-Allocator von torch)
        del roh
        return zurueck.view(t, kk, hx).sum(1)

    def tabelle_anlegen(self, schichten: Sequence[int]) -> None:
        """Expertentabelle: die Experten dieser Schichten fest auf die Karte (`ExpertenPager.fest_laden`), Fehlerwort
        anlegen."""
        if self.pager is None:
            raise Uds7ModellFehler("Expertentabelle: nur mit Pager (konvertiertes Modell)")
        if self.tabelle_fehler is None:
            self.tabelle_fehler = torch.zeros(1, dtype=torch.int32, device=self.geraet)
        for s in schichten:
            self.tabellen[int(s)] = self.pager.fest_laden(int(s), self.tabelle_fehler.device)

    def tabelle_pruefen(self) -> int:
        """Fehlerbits der Expertentabelle seit der letzten Prüfung (ein Abgleich mit dem Rechner): 0 in Ordnung, Bit 1 Nummer
        außerhalb der Experten, Bit 2 Tabelleneintrag leer; setzt das Wort zurück."""
        if self.tabelle_fehler is None:
            return 0
        f = int(self.tabelle_fehler.item())
        if f:
            self.tabelle_fehler.zero_()
        return f

    def moe_buendel(self, s: int, x: Any, j: Any, w: Any, geteilt: Sequence[Any], tor: Any) -> Any:
        """MoE einer Schicht beim Erzeugen in zwei Kartenstarts: zq_glu rechnet h = silu(gate x) * (up x) für die k
        gerouteten Experten (GGUF-Blöcke, wie sie auf der Karte liegen) und den geteilten Experten (float16/bfloat16, so wie er auf der
        Karte liegt, oder als `Blockgewicht` in seinem GGUF-Typ) zugleich, zq_runter y = Summe w_k * down_k h_k +
        sigmoid(tor) * down_geteilt h_geteilt in dieser festen Folge
        (fmaf, float32). x [1, H] float32, j und w [1, k], geteilt (gate, up, down), tor [1, 1] float32 (Logit des Tors). Ergebnis
        [1, H] float32 -- das ganze MoE der Schicht samt geteiltem Experten.

        None (der Aufrufer rechnet wie bisher; Zähler buendel_rueckfall), wenn das Bündel nicht eingeschaltet ist oder der Fall nicht
        passt: mehr als eine Stelle (Prefill), andere Rechenart als float32, Typ oder Form der Experten anders, mehr als
        QUANT_BUENDEL_MAX - 1 Experten je Stelle, Gewichte nicht zusammenhängend oder dichte Gewichte nicht 16-Byte-ausgerichtet.
        Nicht bitgleich zum Weg 'kern' (dort Summe über k in der Rechenart und geteilter Experte über torch/dichte Schichten), belegt
        gleich in den Tests; Karte bitgleich zur Nachbildung.

        Schichten mit Expertentabelle (`tabelle_anlegen`) gehen über zq_glu_tab/zq_runter_tab: Nummern und Gewichte
        bleiben auf der Karte, kein Abgleich mit dem Rechner, bis QUANT_TABELLE_K_MAX Experten je Stelle; dieselbe Summenfolge, also
        bitgleich zum Bündel. Fehler (Nummer außerhalb, leerer Eintrag) setzen Bits in `tabelle_fehler` (`tabelle_pruefen`)."""
        if not self.buendel:
            return None
        k = self.quant_karte
        t, kk = (int(v) for v in j.shape)
        gg, gu, gd = geteilt
        f32 = torch.float32
        dev = x.device
        tab = self.tabellen.get(int(s)) if k is not None and getattr(k, "tabelle", False) else None
        if tab is not None and (tab.device != dev or j.dtype != torch.int64):
            tab = None
        k_max = nativ.QUANT_TABELLE_K_MAX if tab is not None else nativ.QUANT_BUENDEL_MAX - 1
        passt = (k is not None and getattr(k, "buendel", False) and dev.type == "cuda" and (dev.index or 0) == k.nr and t == 1
                 and kk <= k_max and x.dtype == f32 and w.dtype == f32 and tor.dtype == f32
                 and tor.numel() == 1 and tor.device == dev and tor.is_contiguous())
        if passt:
            dtypes, formen = self._experten_typen(s)
            zw, hx = formen[0]
            dicht = [(m.typ if k.typ_da(m.typ) else None) if isinstance(m, Blockgewicht)
                     else nativ.DICHT_TYPEN.get(str(m.dtype).replace("torch.", "")) for m in (gg, gu, gd)]
            zeiger = [m.roh if isinstance(m, Blockgewicht) else m for m in (gg, gu, gd)]
            passt = (all(k.typ_da(d) for d in dtypes) and formen[1] == formen[0] and formen[2] == formen[0][::-1]
                     and None not in dicht and tuple(gg.shape) == (zw, hx) and tuple(gu.shape) == (zw, hx)
                     and tuple(gd.shape) == (hx, zw) and int(x.shape[-1]) == hx
                     and all(m.device == dev and m.is_contiguous() and (isinstance(b, Blockgewicht) or m.data_ptr() % 16 == 0)
                             for m, b in zip(zeiger, (gg, gu, gd), strict=True)))
        xc = x.reshape(-1) if passt else None
        if xc is None or not xc.is_contiguous() or xc.data_ptr() % 16:
            self.kern_zaehler["buendel_rueckfall"] += 1
            return None
        if tab is not None and all(quanten.ist_quantisiert(d) for d in dtypes):
            # Expertentabelle: Nummern und Gewichte bleiben auf der Karte, die Adressen stehen in der Tabelle
            jc, wc = j.reshape(-1).contiguous(), w.reshape(-1).contiguous()
            h = torch.empty((kk + 1, zw), dtype=f32, device=dev)
            y = torch.empty((1, hx), dtype=f32, device=dev)
            strom = torch.cuda.current_stream(dev).cuda_stream
            auftrag = [tab.data_ptr(), jc.data_ptr(), wc.data_ptr(), tor.data_ptr(), self.tabelle_fehler.data_ptr(),
                       *(z.data_ptr() for z in zeiger)]
            typen = [*dtypes, *dicht]
            n = int(tab.shape[0])
            k.glu_tab(strom, auftrag, typen, n, kk, zw, hx, xc.data_ptr(), h.data_ptr())
            k.runter_tab(strom, auftrag, typen, n, kk, hx, zw, h.data_ptr(), y.data_ptr())
            self.kern_zaehler["tabelle"] += 1
            # jc, wc, h halten Nummern, Gewichte und Zwischenwerte bis hier; der Strom ordnet Kern und Freigabe
            del jc, wc, h
            return y
        if kk + 1 > nativ.QUANT_BUENDEL_MAX:
            self.kern_zaehler["buendel_rueckfall"] += 1
            return None
        jl = [int(e) for e in j.reshape(-1).tolist()]       # ein Abgleich mit dem Rechner: der Pager braucht die Nummern
        roh = self._experten_roh(s, sorted(set(jl)), dev)
        wc = w.reshape(-1).contiguous()
        h = torch.empty((kk + 1, zw), dtype=f32, device=dev)
        y = torch.empty((1, hx), dtype=f32, device=dev)
        strom = torch.cuda.current_stream(dev).cuda_stream
        pg, pu, pd = (z.data_ptr() for z in zeiger)
        k.glu(strom, [dtypes[0]] * kk + [dicht[0]], [roh[e][0].data_ptr() for e in jl] + [pg],
              [dtypes[1]] * kk + [dicht[1]], [roh[e][1].data_ptr() for e in jl] + [pu], zw, hx, xc.data_ptr(), h.data_ptr())
        pw = wc.data_ptr()
        k.runter(strom, [dtypes[2]] * kk + [dicht[2]], [roh[e][2].data_ptr() for e in jl] + [pd],
                 [pw + 4 * i for i in range(kk)] + [tor.data_ptr()], [0] * kk + [1], hx, zw, h.data_ptr(), y.data_ptr())
        self.kern_zaehler["buendel"] += 1
        # roh, wc, h halten Blöcke und Zwischenwerte bis hier; der Strom ordnet Kern und Freigabe (Caching-Allocator von torch)
        del roh
        return y

    def experten(self, s: int, js: Sequence[int], geraet: Any = None) -> dict[int, tuple[Any, Any, Any]]:
        js = [int(j) for j in js]
        ziel = torch.device(geraet) if geraet is not None else self.geraet
        dtypes, formen = self._experten_typen(s)
        roh = self._experten_roh(s, js, ziel)
        teile: dict[int, list[Any]] = {j: [] for j in js}
        for i in range(len(A.ROLLEN)):
            zus = torch.cat([roh[j][i].reshape(-1).view(torch.uint8) for j in js])
            zd = self.entpackt if quanten.ist_quantisiert(dtypes[i]) else torch.float32
            w = quanten.entpacken_torch(dtypes[i], zus, (len(js), *formen[i]), ziel_dtype=zd)
            for k, j in enumerate(js):
                teile[j].append(w[k])
        return {j: (t[0], t[1], t[2]) for j, t in teile.items()}


def quell_gewichte(quelle: Any, geraet: Any = "cpu") -> QuellGewichte | GgufGewichte:
    """Gewichte direkt aus der Quelle (Gegenprobe): GGUF über die GGUF-Abbildung der Bauart, sonst `QuellGewichte`."""
    q = quelle if hasattr(quelle, "roh") else oeffnen(quelle, quantisiert=True)
    if q.art == "gguf":
        return GgufGewichte(q, geraet=geraet)
    return QuellGewichte(q)


# --- Tokenizer und Chat-Vorlage ----------------------------------------------------------------------------------------------------


class Tokenizer:
    """Tokenizer der Quelle aus `tokenizer.json` (Bibliothek `tokenizers`, aus Bytes im Speicher)."""

    def __init__(self, modell: A.Uds7Modell) -> None:
        roh = modell.datei("tokenizer.json")
        if roh is None:
            raise Uds7ModellFehler(f"{modell.name}: tokenizer.json fehlt -- der Lader braucht sie")
        try:
            import tokenizers
        except ImportError:
            raise Uds7ModellFehler("Bibliothek tokenizers fehlt (pip install tokenizers)") from None
        self._t = tokenizers.Tokenizer.from_str(roh.decode("utf-8"))

    def kodieren(self, text: str) -> list[int]:
        return list(self._t.encode(text, add_special_tokens=False).ids)

    def dekodieren(self, ids: Sequence[int]) -> str:
        return str(self._t.decode([int(i) for i in ids], skip_special_tokens=False))

    def id_von(self, token: str) -> int | None:
        i = self._t.token_to_id(token)
        return None if i is None else int(i)


def zusatz_tokenizer(modell: A.Uds7Modell) -> Any | None:
    """Tokenizer eines optionalen internen Tokenizer-Moduls (Haken mit Rückfall): das Modul gehört nicht zum
    öffentlichen Lader; fehlt es oder bringt das Modell seine Begleitdatei nicht mit, None."""
    try:
        from uds7modell import byte_bpe
    except ImportError:
        return None
    return byte_bpe.tokenizer_fuer(modell)


def tokenizer_fuer(modell: A.Uds7Modell) -> Any:
    """Tokenizer des Modells: der eines optionalen Tokenizer-Moduls (`zusatz_tokenizer`), sonst `tokenizer.json` der Quelle."""
    return zusatz_tokenizer(modell) or Tokenizer(modell)


def _json_datei(modell: A.Uds7Modell, name: str) -> dict[str, Any]:
    roh = modell.datei(name)
    if roh is None:
        return {}
    try:
        d = json.loads(roh.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _tokentext(wert: Any) -> str | None:
    if isinstance(wert, str):
        return wert
    if isinstance(wert, dict) and isinstance(wert.get("content"), str):
        return wert["content"]
    return None


def chat_vorlage(modell: A.Uds7Modell) -> tuple[str | None, str]:
    """(Vorlage, Herkunft): chat_template.jinja, chat_template.json oder tokenizer_config.json der Quelle, sonst
    `tokenizer.chat_template` der GGUF-Metadaten (GGUF ohne Herstellerordner)."""
    roh = modell.datei("chat_template.jinja")
    if roh is not None:
        return roh.decode("utf-8"), "quelle/chat_template.jinja"
    for datei in ("chat_template.json", "tokenizer_config.json"):
        ct = _json_datei(modell, datei).get("chat_template")
        if isinstance(ct, str):
            return ct, f"quelle/{datei}"
    ct = _gguf_md(modell).get("tokenizer.chat_template")
    if isinstance(ct, str):
        return ct, "quelle/gguf_metadaten.json:tokenizer.chat_template"
    return None, "keine"


def _gguf_md(modell: A.Uds7Modell) -> dict[str, Any]:
    md = _json_datei(modell, "gguf_metadaten.json").get("metadaten")
    return md if isinstance(md, dict) else {}


def _generation_erweiterung() -> Any:
    """Jinja-Erweiterung für das HF-Tag `{% generation %}…{% endgeneration %}` (transformers markiert damit Antwortteile für
    Masken): der Inhalt wird unverändert ausgegeben. Ohne sie scheitern Vorlagen wie die von Qwen3.5/3.6 mit „unknown tag
    'generation'“, und der Prompt fiele auf ChatML ohne den Denkblock für think aus zurück (Befund, 09.12.2026 23:39)."""
    from jinja2.ext import Extension

    class Generation(Extension):
        tags = frozenset({"generation"})

        def parse(self, parser: Any) -> Any:
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    return Generation


def _chatml(nachrichten: Sequence[dict[str, Any]]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in nachrichten) + "<|im_start|>assistant\n"


def prompt_bauen(modell: A.Uds7Modell, nachrichten: Sequence[dict[str, Any]], optionen: dict[str, Any] | None = None
                 ) -> tuple[str, dict[str, Any]]:
    """Prompttext aus der Chat-Vorlage der Quelle in der unveränderlichen Jinja-Sandbox (die Vorlage ist eine fremde Datei); `think`
    geht als `enable_thinking` hinein, `raw` nimmt die Inhalte unverändert. Ohne Vorlage oder wenn sie scheitert: ChatML, mit
    Grund im Ergebnis."""
    optionen = optionen or {}
    nachrichten = [{"role": str(m.get("role", "user")), "content": m.get("content") if isinstance(m.get("content"), str)
                    else str(m.get("content") or "")} for m in nachrichten]
    if optionen.get("raw"):
        return "".join(m["content"] for m in nachrichten), {"vorlage": "raw"}
    vorlage, herkunft = chat_vorlage(modell)
    info: dict[str, Any] = {"vorlage": herkunft}
    if vorlage is not None:
        try:
            from datetime import datetime

            from jinja2.sandbox import ImmutableSandboxedEnvironment

            def _fehler(text: str) -> None:
                raise ValueError(f"Chat-Vorlage: {text}")

            umgebung = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                     extensions=["jinja2.ext.loopcontrols", _generation_erweiterung()])
            umgebung.globals["raise_exception"] = _fehler
            umgebung.globals["strftime_now"] = lambda f: datetime.now().astimezone().strftime(str(f))
            tk = _json_datei(modell, "tokenizer_config.json")
            werte: dict[str, Any] = {"messages": nachrichten, "add_generation_prompt": True, "tools": None, "documents": None}
            for k in ("bos_token", "eos_token", "pad_token", "unk_token"):
                werte[k] = _tokentext(tk.get(k)) or ""
            if optionen.get("think") is not None:
                werte["enable_thinking"] = bool(optionen["think"])
            return umgebung.from_string(vorlage).render(**werte), info
        except Exception as fehler:  # noqa: BLE001 -- fremde Vorlage: Grund melden, ChatML nehmen
            info.update(vorlage="eingebaut (ChatML)", grund=f"{type(fehler).__name__}: {fehler}"[:300])
    else:
        info.update(vorlage="eingebaut (ChatML)", grund="Quelle ohne Chat-Vorlage")
    return _chatml(nachrichten), info


def prompt_ids(tok: Any, prompt: str) -> list[int]:
    """IDs eines ganzen Chat-Prompts: GGUF-Tokenizer mit BOS nach der Vokabel (`prompt_kodieren`, wie llama-server/Ollama);
    Tokenizer der Quelle (tokenizer.json) ohne Zusatz, dort setzt die Chat-Vorlage `bos_token` selbst."""
    kod = getattr(tok, "prompt_kodieren", None)
    return list(kod(prompt)) if callable(kod) else list(tok.kodieren(prompt))


def stop_ids(modell: A.Uds7Modell, tok: Tokenizer) -> set[int]:
    """Ende-Token: eos_token_id aus generation_config.json und config.json, eos_token der tokenizer_config, <|im_end|>, <|endoftext|>."""
    aus: set[int] = set()
    for d in (_json_datei(modell, "generation_config.json"), modell.konfiguration()):
        for teil in (d, d.get("text_config") if isinstance(d.get("text_config"), dict) else {}):
            e = teil.get("eos_token_id")
            aus.update(i for i in (e if isinstance(e, list) else [e]) if isinstance(i, int))
    e = _gguf_md(modell).get("tokenizer.ggml.eos_token_id")
    if isinstance(e, int):
        aus.add(e)
    aus.update(int(i) for i in getattr(tok, "ENDE", ()))   # Byte-BPE: NUL (gelerntes Ende) und EOS 256
    for t in (_tokentext(_json_datei(modell, "tokenizer_config.json").get("eos_token")), "<|im_end|>", "<|endoftext|>"):
        if t and (i := tok.id_von(t)) is not None:
            aus.add(i)
    return aus


# --- Erzeugen ----------------------------------------------------------------------------------------------------------------------


def naechstes(logits: Any, optionen: dict[str, Any], gen: Any) -> int:
    """Nächstes Token: temperature <= 0 gierig, sonst top_k, top_p und Ziehung mit dem Generator."""
    temp = float(optionen.get("temperature", 0.8))
    z = logits.reshape(-1).float()
    if temp <= 0:
        return int(torch.argmax(z))
    z = z / temp
    k = int(optionen.get("top_k") or 0)
    if 0 < k < z.numel():
        z = torch.where(z < torch.topk(z, k).values[-1], torch.full_like(z, float("-inf")), z)
    p = torch.softmax(z, -1)
    top_p = float(optionen.get("top_p", 1.0) or 1.0)
    if 0 < top_p < 1:
        werte, idx = torch.sort(p, descending=True)
        werte[torch.cumsum(werte, 0) - werte > top_p] = 0
        p = torch.zeros_like(p).scatter_(0, idx, werte)
        p = p / p.sum()
    return int(torch.multinomial(p, 1, generator=gen))


def zieher(optionen: dict[str, Any]) -> np.random.Generator:
    """Zufallsquelle für `naechstes_np`: numpy PCG64 mit `seed` (gleicher seed, gleiche Folge auf jeder Plattform), sonst aus
    os.urandom wie beim torch-Weg."""
    return np.random.default_rng(int(optionen["seed"]) if optionen.get("seed") is not None
                                 else int.from_bytes(os.urandom(8), "little") >> 1)


def verteilung_np(logits: Any, optionen: dict[str, Any]) -> np.ndarray:
    """Verteilung der Ziehung von `naechstes` ohne torch (float64, Summe 1) für temperature > 0: Logits / temperature, top_k
    (Schwelle = k-größter Wert, gleiche Werte bleiben wie bei torch.topk), Softmax, top_p (ein Token bleibt, solange die Masse davor
    top_p nicht übersteigt), neu normiert."""
    temp = float(optionen.get("temperature", 0.8))
    if temp <= 0:
        raise Uds7ModellFehler(f"verteilung_np braucht temperature > 0 (temperature {temp}: gierig)")
    z = np.asarray(logits, dtype=np.float32).reshape(-1).astype(np.float64) / temp
    k = int(optionen.get("top_k") or 0)
    if 0 < k < z.size:
        z = np.where(z < np.partition(z, z.size - k)[z.size - k], -np.inf, z)
    p = np.exp(z - z.max())
    p /= p.sum()
    top_p = float(optionen.get("top_p", 1.0) or 1.0)
    if 0 < top_p < 1:
        idx = np.argsort(-p, kind="stable")
        werte = p[idx]
        werte[np.cumsum(werte) - werte > top_p] = 0
        p = np.zeros_like(p)
        p[idx] = werte
        p /= p.sum()
    return p


def naechstes_np(logits: Any, optionen: dict[str, Any], rng: np.random.Generator) -> int:
    """Wie `naechstes`, ohne torch (Rechenweg ggml, 15.12.2026): temperature <= 0 gierig (erstes Maximum, wie torch.argmax), sonst
    Ziehung aus `verteilung_np` über die Verteilungsfunktion mit `rng` (`zieher`). Die gezogenen Token weichen bei gleichem seed von
    der torch-Ziehung ab (andere Zufallsfolge); die Verteilung ist dieselbe (Test gegen die torch-Rechnung)."""
    if float(optionen.get("temperature", 0.8)) <= 0:
        return int(np.argmax(np.asarray(logits, dtype=np.float32).reshape(-1)))
    summe = np.cumsum(verteilung_np(logits, optionen))
    return int(min(np.searchsorted(summe, rng.random() * summe[-1], side="right"), summe.size - 1))


def erzeugen(netz: Any, tok: Tokenizer, ids: Sequence[int], *, optionen: dict[str, Any], ende: set[int],
             teilstueck: Callable[[str], None] | None = None, nach_prefill: Callable[[], None] | None = None) -> dict[str, Any]:
    """Antwort-Token nach `ids`: Prefill einmal, dann je Token ein Schritt mit Zustand; Ende an Ende-Token oder Stopptext ('stop')
    oder an num_predict/num_ctx ('length')."""
    num_ctx = int(optionen.get("num_ctx") or NUM_CTX_VORGABE)
    num_predict = int(optionen["num_predict"]) if optionen.get("num_predict") is not None else NUM_PREDICT_VORGABE
    if len(ids) >= num_ctx:
        raise Uds7ModellFehler(f"Prompt hat {len(ids)} Token, num_ctx ist {num_ctx} -- nicht gekürzt")
    grenze = num_ctx - len(ids) if num_predict <= 0 else min(num_predict, num_ctx - len(ids))
    stopps = [s for s in (optionen.get("stop") or []) if isinstance(s, str) and s]
    gen = torch.Generator()
    gen.manual_seed(int(optionen["seed"]) if optionen.get("seed") is not None else int.from_bytes(os.urandom(8), "little") >> 1)
    t0 = time.perf_counter()
    zustand = netz.neuer_zustand()
    logits = netz.vorwaerts(ids, zustand)
    # Erzeugungsschritt als CUDA-Graph (/e1), wenn das Netz ihn eingeschaltet hat
    schritt = None
    if getattr(netz, "graph_an", False):
        stellen = min(num_ctx, -(-(len(ids) + grenze + 1) // GRAPH_STELLEN) * GRAPH_STELLEN)
        schritt = netz.graph_schritt(zustand, stellen)
        zustand = None                                  # die Graph-Puffer halten den Zustand; den des Prefill freigeben
    t_prompt = time.perf_counter() - t0
    if nach_prefill is not None:
        nach_prefill()
    aus: list[int] = []
    text, gemeldet, grund = "", 0, "length"
    ende_erzeugt = 0
    while len(aus) < grenze:
        t = naechstes(logits[-1], optionen, gen)
        if t in ende:
            grund, ende_erzeugt = "stop", 1
            break
        aus.append(t)
        text = tok.dekodieren(aus)
        treffer = [text.find(s) for s in stopps if s in text]
        if treffer:
            text, grund = text[:min(treffer)], "stop"
            break
        if teilstueck is not None and not text.endswith("�") and len(text) > gemeldet:
            teilstueck(text[gemeldet:])
            gemeldet = len(text)
        if len(aus) >= grenze:
            break
        logits = schritt(t) if schritt is not None else netz.vorwaerts([t], zustand)
    if teilstueck is not None and len(text) > gemeldet:
        teilstueck(text[gemeldet:])
    dauer = time.perf_counter() - t0
    erzeugt_s = dauer - t_prompt
    return {"text": text, "ids": aus, "tokens_prompt": len(ids), "tokens_antwort": len(aus), "fertig_grund": grund,
            "prompt_s": round(t_prompt, 4), "erzeugen_s": round(erzeugt_s, 4), "dauer_s": round(dauer, 4),
            "prefill_token_je_s": round(len(ids) / t_prompt, 3) if t_prompt > 0 else None, **token_rate(len(aus), ende_erzeugt, erzeugt_s)}


def token_rate(n_text: int, ende_erzeugt: int, erzeugt_s: float) -> dict[str, Any]:
    """Erzeugungsrate wie Ollama und llama.cpp (eval_count, n_decoded): das erzeugte Ende-Token zählt mit (`tokens_erzeugt`); das
    erste Token kommt aus dem Prefill, gerechnet sind also tokens_erzeugt - 1 Schritte. Belegt 12.12.2026 an Ollama 0.40.21: Antwort
    '391' (3 Text-Token) eval_count 4, 107 Text-Token eval_count 108, Abbruch nach Länge 128 eval_count 128. `token_je_s_text`
    zählt nur die Text-Token (bis 12.12.2026 `token_je_s`)."""
    n = n_text + int(ende_erzeugt)
    return {"tokens_erzeugt": n, "token_je_s": round(n / erzeugt_s, 3) if n_text and erzeugt_s > 0 else 0.0,
            "token_je_s_text": round(n_text / erzeugt_s, 3) if n_text and erzeugt_s > 0 else 0.0}


# --- Laden -------------------------------------------------------------------------------------------------------------------------


def ram_grenze(experte_bytes: int, t: dict[str, Any], verfuegbar: int | None = None) -> int | None:
    """Experten im RAM: Anteil des verfügbaren Speichers, höchstens ram_hoechstens_gb, die Reserve bleibt frei."""
    if experte_bytes <= 0:
        return None
    if verfuegbar is None:
        try:
            import psutil

            verfuegbar = int(psutil.virtual_memory().available)
        except ImportError:
            verfuegbar = int(float(t.get("ram_hoechstens_gb") or 0) * 1e9 / max(1e-9, float(t.get("ram_anteil") or 1)))
    budget = float(verfuegbar) * float(t.get("ram_anteil") or 0)
    if t.get("ram_hoechstens_gb"):
        budget = min(budget, float(t["ram_hoechstens_gb"]) * 1e9)
    if t.get("ram_reserve_gb"):
        budget = min(budget, max(0.0, float(verfuegbar) - float(t["ram_reserve_gb"]) * 1e9))
    return max(0, int(budget // experte_bytes))


def karte_grenze(experte_bytes: int, t: dict[str, Any], geraet: Any) -> int:
    """Experten auf der Karte: freier Kartenspeicher nach dem Aufbau des Netzes minus karte_abstand_gb."""
    if experte_bytes <= 0 or torch.device(geraet).type != "cuda":
        return 0
    frei, _ = torch.cuda.mem_get_info(torch.device(geraet))
    return max(0, int((frei - float(t.get("karte_abstand_gb") or 0) * 1e9) // experte_bytes))


class GeladenesModell:
    """Ein geladenes UDS7-Modell: Leser, Pager, Netz der Bauart, Tokenizer; `antworten` nach dem Anbieter-Vertrag (Weg 3)."""

    def __init__(self, modell: A.Uds7Modell, netz: Any, pager: ExpertenPager, tok: Tokenizer, tempo: dict[str, Any],
                 laden_s: float) -> None:
        self.modell, self.netz, self.pager, self.tok, self.tempo, self.laden_s = modell, netz, pager, tok, tempo, laden_s
        self.ende = stop_ids(modell, tok)
        self._sperre = threading.Lock()

    @property
    def name(self) -> str:
        return self.modell.name

    def antworten(self, nachrichten: Sequence[dict[str, Any]], *, optionen: dict[str, Any] | None = None,
                  teilstueck: Callable[[str], None] | None = None) -> dict[str, Any]:
        optionen = dict(optionen or {})
        unbekannt = sorted(k for k in optionen if k not in OPTIONEN)
        prompt, info = prompt_bauen(self.modell, nachrichten, optionen)
        ids = prompt_ids(self.tok, prompt)
        with self._sperre:                          # ein Zustand je Lauf, Läufe nacheinander
            vor = self.pager.schnappschuss()
            mitte: dict[str, Any] = {}
            erg = erzeugen(self.netz, self.tok, ids, optionen=optionen, ende=self.ende, teilstueck=teilstueck,
                           nach_prefill=lambda: mitte.update(self.pager.schnappschuss()))
            nach = self.pager.schnappschuss()
            pruefen = getattr(getattr(self.netz, "g", None), "tabelle_pruefen", None)
            fehler = pruefen() if pruefen is not None else 0     # Expertentabelle: ein Abgleich je Antwort
        if fehler:
            raise TabellenFehler(fehler, f"Expertentabelle meldet Fehler (Bits {fehler}: 1 Nummer außerhalb, 2 Experte fehlt) -- Antwort "
                                 "verworfen")
        erg.pop("ids", None)
        prefill = ExpertenPager.differenz(mitte or nach, vor)
        erzeugt = ExpertenPager.differenz(nach, mitte or nach)
        n = int(erg["tokens_antwort"])
        je_token = {k: round(erzeugt[k] / n, 4) for k in ("experten_gelesen", "karte_geladen", "bytes_gepackt", "bytes_entpackt",
                                                          "bytes_karte")} if n else {}
        pager = {"antwort": {**ExpertenPager.differenz(nach, vor), **ExpertenPager.quoten(ExpertenPager.differenz(nach, vor))},
                 "prefill": prefill, "erzeugen": erzeugt, "je_token": je_token, "gesamt": self.pager.info()}
        return {**erg, "modell": self.name, "prompt": info, "optionen_ignoriert": unbekannt, "pager": pager,
                "laden_s": round(self.laden_s, 3)}

    def close(self) -> None:
        g = getattr(self.netz, "g", None)
        for k in {id(k): k for k in (getattr(g, "quant_karte", None), getattr(getattr(g, "dicht_linear", None), "karte", None))
                  if k is not None}.values():
            k.close()
        self.pager.close()
        self.modell.close()


def rechenweg_waehlen(ordner: Path | str, t: dict[str, Any], geraet: Any) -> tuple[str, str]:
    """(Rechenweg, Grund) für Tempo rechenweg None oder "auto" (Vorgabe ab 12.12.2026): ggml, wenn der Host `uds7_ggml` und der Ordner von llama.cpp gefunden werden, das Gerät für ggml taugt und das
    Modell einen GGUF-Kopf trägt oder bekommt (Begleitdatei, `ggml-kopf.uds7`, Tempo `ggml_kopf` oder safetensors einer bekannten
    Familie, Kopf aus den Begleitdateien über `ggml_hf.kopf_erzeugen`); sonst eigen (Python/torch) als Rückfall mit genanntem Grund.
    Ein vorgegebener Rechenweg bleibt (Grund „vorgegeben“). Scheitert danach das Laden über ggml, ist das ein Fehler, kein stiller
    Rückfall."""
    if t.get("rechenweg") not in (None, "auto"):
        return str(t["rechenweg"]), "vorgegeben"
    from uds7modell import ggml, ggml_hf

    llama = t.get("ggml_ordner") or os.environ.get("UDS7_GGML_LLAMA")
    if not llama or not Path(llama).is_dir():
        return "eigen", "Rückfall eigen: Ordner von llama.cpp fehlt (Tempo ggml_ordner oder Umgebung UDS7_GGML_LLAMA)"
    host = [k for k in ggml.host_kandidaten(t.get("ggml_host"), llama) if k.is_file()]
    if not host:
        return "eigen", "Rückfall eigen: Host uds7_ggml nicht gefunden (Tempo ggml_host, Umgebung UDS7_GGML_HOST, Ordner von llama.cpp, _nativ/ im Paket)"
    try:
        art, _ = ggml.geraet_lesen(str(geraet))
    except Uds7ModellFehler as f:
        return "eigen", f"Rückfall eigen: {f}"
    if art == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        namen = {p.name.lower() for p in Path(llama).iterdir()}
        gpu = [b for b in ("ggml-cuda", "ggml-vulkan") if {f"{b}.dll", f"lib{b}.so"} & namen]
        if gpu:
            # Das CUDA-Plugin liegt auch CPU-Installationen bei. Erst der Host
            # kennt die tatsächlich sichtbaren Geräte. Beim Laden prüft er erneut.
            try:
                sichtbar = ggml.karten(ggml.host(t.get("ggml_host"), llama))
            except (OSError, Uds7ModellFehler) as exc:
                return "eigen", f"Rückfall eigen: Geräteprüfung für {gpu[0]} fehlgeschlagen: {exc}"
            if sichtbar:
                return "eigen", (f"Rückfall eigen: {gpu[0]} meldet {len(sichtbar)} sichtbare Karte(n), "
                                 "ggml benötigt für den CPU-Weg eine Umgebung ohne sichtbare Karte")
    m = A.Uds7Modell(ordner)
    try:
        kopf = bool((m.manifest.get("begleit") or {}).get(ggml.KOPF_BEGLEIT)) or (bool(t.get("ggml_kopf")) and Path(t["ggml_kopf"]).is_file()) or \
            (m.ordner / ggml.KOPF_ARCHIV).is_file()
        hf = None
        if not kopf and not t.get("ggml_kopf") and ggml_hf.ist_hf(m):
            grund = ggml_hf.kopf_moeglich(m)
            if grund is not None:
                return "eigen", "Rückfall eigen: kein GGUF-Kopf ohne Vorlage: " + grund
            hf = str(ggml_hf.familie(m))
    finally:
        m.close()
    if hf is not None:
        return "ggml", f"nativ: Host {host[0]} und llama.cpp {llama} gefunden; safetensors-Modell der Familie {hf}, Kopf aus den Begleitdateien"
    if not kopf:
        return "eigen", f"Rückfall eigen: Modell ohne GGUF-Kopf ({ggml.KOPF_BEGLEIT}, {ggml.KOPF_ARCHIV}; `uds7modell ggml-kopf` legt ihn an)"
    return "ggml", f"nativ: Host {host[0]} und llama.cpp {llama} gefunden"


def laden(ordner: Path | str, *, geraet: Any = "cpu", tempo: dict[str, Any] | None = None) -> Any:
    """Ein UDS7-Modell laden: Manifest und Bauart prüfen (Teilkonvertierung oder Bauart ohne Lader: Fehler mit Grund), Tempo setzen,
    Netz der Bauart aufbauen, dann die Kartengrenze aus dem freien Kartenspeicher, Tokenizer der Quelle."""
    t0 = time.perf_counter()
    unbekannt = sorted(set(tempo or {}) - set(TEMPO_VORGABE))
    if unbekannt:
        raise Uds7ModellFehler(f"Tempo-Schlüssel unbekannt: {unbekannt} (bekannt: {sorted(TEMPO_VORGABE)})")
    t = {**TEMPO_VORGABE, **(tempo or {})}
    if t["experten_rechnen"] not in EXPERTEN_RECHNEN:
        raise Uds7ModellFehler(f"experten_rechnen {t['experten_rechnen']!r}: {' oder '.join(EXPERTEN_RECHNEN)}")
    if t["dicht_rechnen"] not in DICHT_RECHNEN:
        raise Uds7ModellFehler(f"dicht_rechnen {t['dicht_rechnen']!r}: {' oder '.join(DICHT_RECHNEN)}")
    if t["dicht_als"] not in DICHT_ALS:
        raise Uds7ModellFehler(f"dicht_als {t['dicht_als']!r}: {' oder '.join(DICHT_ALS)}")
    if t["experten_tabelle"] not in EXPERTEN_TABELLE:
        raise Uds7ModellFehler(f"experten_tabelle {t['experten_tabelle']!r}: {' oder '.join(EXPERTEN_TABELLE)}")
    if t["experten_tabelle"] == "karte" and (t["experten_rechnen"] != "buendel" or t["kartenweg"] != "aus"):
        raise Uds7ModellFehler("experten_tabelle karte braucht experten_rechnen buendel und kartenweg aus (experten_rechnen "
                               f"{t['experten_rechnen']}, kartenweg {t['kartenweg']})")
    if t["graph"] not in GRAPH:
        raise Uds7ModellFehler(f"graph {t['graph']!r}: {' oder '.join(GRAPH)}")
    if t["einbettung"] not in EINBETTUNG:
        raise Uds7ModellFehler(f"einbettung {t['einbettung']!r}: {' oder '.join(EINBETTUNG)}")
    if t["einbettung"] == "rechner" and t["dicht_als"] != "bloecke":
        raise Uds7ModellFehler("einbettung rechner braucht dicht_als bloecke")
    if t["graph"] == "karte" and t["experten_tabelle"] != "karte":
        raise Uds7ModellFehler("graph karte braucht experten_tabelle karte (kein Abgleich mit dem Rechner im Schritt)")
    fest_max = t["fest_schichten"]
    if fest_max is not None and (isinstance(fest_max, bool) or not isinstance(fest_max, int) or fest_max < 0):
        raise Uds7ModellFehler(f"fest_schichten {fest_max!r}: None oder eine Zahl ab 0")
    if t["rechenweg"] is not None and t["rechenweg"] not in RECHENWEGE:
        raise Uds7ModellFehler(f"rechenweg {t['rechenweg']!r}: {' oder '.join(RECHENWEGE)} (oder None = ggml, wenn vorhanden)")
    vorgabe = "auto" if t["rechenweg"] in (None, "auto") else t["rechenweg"]
    weg, weg_grund = rechenweg_waehlen(ordner, t, geraet)
    t["rechenweg"] = weg
    wahl = {"vorgabe": vorgabe, "weg": weg, "grund": weg_grund}
    if weg != "ggml" and any(t[key] is not None for key in ("ggml_profil", "ggml_min_tps", "ggml_freihalten", "ggml_ctx_max")):
        raise Uds7ModellFehler("Kartenprofile benötigen den Rechenweg ggml")
    if t["rechenweg"] == "ggml":
        from uds7modell import ggml

        g = ggml.laden(ordner, geraet=geraet, tempo=t)
        g.tempo["rechenweg_grund"] = weg_grund
        g.tempo["rechenweg_wahl"] = wahl
        return g
    try:
        wirklich(torch)                             # lädt torch jetzt: der eigene Rechenweg rechnet damit
    except TorchFehlt as f:
        raise TorchFehlt(f"{f}; Rechenweg {weg} ({weg_grund})") from f
    modell = A.Uds7Modell(ordner)
    try:
        teil = modell.manifest.get("teil")
        if teil:
            raise Uds7ModellFehler(f"{modell.name}: Teilkonvertierung (Schichten {teil.get('schichten')}) -- nicht ladbar")
        familie = (modell.manifest.get("bauart") or {}).get("familie")
        modul = bauarten.holen(familie)
        if modul is None:
            raise BauartFehler(f"Bauart {familie!r} ({(modell.manifest.get('quelle') or {}).get('art')}) hat keinen Lader "
                               f"(bekannt: {', '.join(bauarten.bekannt())}); das Modell ist konvertiert und mit `uds7modell pruefen` "
                               "bitgleich prüfbar, rechnen braucht einen Eintrag in uds7modell.bauarten.BAUARTEN")
        modul = bauarten.python_lader(familie)
        geraet = torch.device(geraet)
        if t["kartenweg"] == "cuda" and geraet.type != "cuda":
            raise Uds7ModellFehler(f"kartenweg cuda braucht eine CUDA-Karte als Gerät (geraet {geraet}); auf dem Rechner: nachbildung")
        pager = ExpertenPager(modell, lese_faeden=int(t["lese_faeden"] or 1), kartenweg=str(t["kartenweg"]), karte_experten=0)
        pager.ram_experten = int(t["ram_experten"]) if t["ram_experten"] is not None else ram_grenze(pager.experte_bytes, t)
        rechnen = {"float32": torch.float32, "bfloat16": torch.bfloat16}.get(str(t["rechnen"]))
        if rechnen is None:
            raise Uds7ModellFehler(f"rechnen {t['rechnen']!r}: float32 oder bfloat16")
        gguf = (modell.manifest.get("quelle") or {}).get("art") == "gguf"
        kern_exp = t["experten_rechnen"] in ("kern", "buendel")
        if kern_exp and (not gguf or geraet.type != "cuda"):
            raise Uds7ModellFehler(f"experten_rechnen {t['experten_rechnen']} braucht ein Modell mit GGUF-Blöcken und eine CUDA-Karte als "
                                   f"Gerät (Quelle {(modell.manifest.get('quelle') or {}).get('art')}, Gerät {geraet})")
        if t["dicht_rechnen"] == "kern" and geraet.type != "cuda":
            raise Uds7ModellFehler(f"dicht_rechnen kern braucht eine CUDA-Karte als Gerät (Gerät {geraet})")
        if t["dicht_als"] == "bloecke" and (not gguf or t["dicht_rechnen"] != "kern"):
            raise Uds7ModellFehler("dicht_als bloecke braucht ein Modell mit GGUF-Blöcken und dicht_rechnen kern (Quelle "
                                   f"{(modell.manifest.get('quelle') or {}).get('art')}, dicht_rechnen {t['dicht_rechnen']})")
        karte = None
        if kern_exp or t["dicht_rechnen"] == "kern":
            karte = nativ.QuantKarte(geraet.index if geraet.index is not None else torch.cuda.current_device())
            if t["experten_rechnen"] == "buendel" and not karte.buendel:
                karte.close()
                raise Uds7ModellFehler("experten_rechnen buendel braucht die Kartenbibliothek ab UDiSCo 1.42.6 (MoE-Bündel "
                                       f"udisco_quant_karte_glu/_runter); geladen: {nativ.quant_bibliothek()._uds7modell_pfad}")
            if t["experten_tabelle"] == "karte" and not karte.tabelle:
                karte.close()
                raise Uds7ModellFehler("experten_tabelle karte braucht die Kartenbibliothek ab UDiSCo 1.42.8 (Expertentabelle "
                                       f"udisco_quant_karte_glu_tab/_runter_tab); geladen: {nativ.quant_bibliothek()._uds7modell_pfad}")
            if t["dicht_rechnen"] == "kern" and not karte.dicht:
                karte.close()
                raise Uds7ModellFehler("dicht_rechnen kern braucht die Kartenbibliothek ab UDiSCo 1.42.4 (dichte Typen F16/BF16, "
                                       f"udisco_quant_karte_matvec_eins); geladen: {nativ.quant_bibliothek()._uds7modell_pfad}")
        if gguf:
            gewichte: Any = GgufGewichte(modell, pager, geraet=geraet)
            if t["dicht_als"] == "bloecke":
                gewichte.bloecke_typen = {d for d in nativ.QUANT_TYPEN if d not in ("F16", "BF16") and karte.typ_da(d)}
                gewichte.einbettung_rechner = t["einbettung"] == "rechner"
            if kern_exp:
                gewichte.quant_karte = karte
                gewichte.buendel = t["experten_rechnen"] == "buendel"
        else:
            gewichte = Uds7Gewichte(modell, pager)
        if t["dicht_rechnen"] == "kern":
            gewichte.dicht_linear = DichtRechner(karte)
        netz = modul.Modell(gewichte, geraet=geraet, rechnen=rechnen)
        pager.karte_experten = int(t["karte_experten"]) if t["karte_experten"] is not None else \
            karte_grenze(pager.experte_bytes, t, geraet)
        if t["experten_tabelle"] == "karte":
            # ganze Schichten fest auf die Karte, solange die Kartengrenze reicht; der Rest bleibt dem Pager (LRU) für die übrigen
            fest: list[int] = []
            for s in modell.schichten_mit_experten():
                abl = modell.ablage(s)
                if (fest_max is not None and len(fest) >= fest_max) or int(abl.n) > pager.karte_experten:
                    break
                if all(quanten.ist_quantisiert(d) and karte.typ_da(d) for d in abl.dtypes):
                    fest.append(s)
                    pager.karte_experten -= int(abl.n)
            gewichte.tabelle_anlegen(fest)
            if t["graph"] == "karte":
                alle = list(modell.schichten_mit_experten())
                if fest != alle or not hasattr(netz, "graph_schritt"):
                    raise Uds7ModellFehler(f"graph karte braucht alle {len(alle)} Expertenschichten fest auf der Karte (fest: {len(fest)}; "
                                           "karte_experten = Schichten x Experten) und eine Bauart mit graph_schritt")
                netz.graph_an = True
        if t["kartenweg"] == "cuda":
            # dekodiert wird auf der Karte: die RAM-Stufe hält statt dekodierter Experten deren gespeicherte Stücke, im selben Betrag
            pager.ram_gepackt_grenze = int(pager.ram_experten or 0) * pager.experte_bytes
            pager.ram_experten = 0
            pager._kern(geraet)                             # Starter, NVRTC und Kern jetzt prüfen, nicht erst beim ersten Experten
        tok = tokenizer_fuer(modell)
    except BaseException:
        modell.close()
        raise
    stand = {"vorgabe": t, "rechenweg": "eigen", "rechenweg_grund": weg_grund, "ram_experten": pager.ram_experten,
             "ram_gepackt_grenze": pager.ram_gepackt_grenze,
             "karte_experten": pager.karte_experten,
             "experte_bytes": pager.experte_bytes, "geraet": str(geraet), "bibliothek": nativ.info()["bibliothek"]}
    k = getattr(gewichte, "quant_karte", None) or getattr(getattr(gewichte, "dicht_linear", None), "karte", None)
    if k is not None:
        stand["quant_kern"] = {"bibliothek": nativ.quant_bibliothek()._uds7modell_pfad, "meldung": k.meldung,
                               "experten": t["experten_rechnen"], "dicht": t["dicht_rechnen"], "dicht_als": t["dicht_als"]}
    if t["experten_tabelle"] == "karte":
        stand["experten_tabelle"] = pager.fest_info()
    if getattr(gewichte, "bloecke_typen", None) is not None:
        stand["dicht_bloecke"] = {"typen": sorted(gewichte.bloecke_typen), "tensoren": len(gewichte.als_bloecke),
                                  "bytes": int(sum(gewichte.als_bloecke.values())), "einbettung_rechner_bytes": int(gewichte.rechner_bytes)}
    stand["rechenweg_wahl"] = wahl
    return GeladenesModell(modell, netz, pager, tok, stand, time.perf_counter() - t0)


__all__ = [
    "BLOCK_STARTS_MAX",
    "DICHT_ALS",
    "DICHT_RECHNEN",
    "EINBETTUNG",
    "EXPERTEN_RECHNEN",
    "EXPERTEN_TABELLE",
    "GRAPH",
    "GRAPH_STELLEN",
    "OPTIONEN",
    "RECHENWEGE",
    "TEMPO_VORGABE",
    "ZAEHLER",
    "Blockgewicht",
    "DichtRechner",
    "ExpertenPager",
    "GeladenesModell",
    "GgufGewichte",
    "HostEinbettung",
    "QuellGewichte",
    "Tokenizer",
    "Uds7Gewichte",
    "chat_vorlage",
    "erzeugen",
    "karte_grenze",
    "laden",
    "naechstes",
    "naechstes_np",
    "prompt_bauen",
    "quell_gewichte",
    "ram_grenze",
    "rechenweg_waehlen",
    "stop_ids",
    "token_rate",
    "tokenizer_fuer",
    "zusatz_tokenizer",
    "verteilung_np",
    "zieher",
]
