# Stand und Fassungen

Fassung **0.6.0**, Lizenz Apache-2.0.

Vorher veröffentlicht: **0.5.0** (26.12.2026), **0.4.0** (24.12.2026), **0.3.0** (Release-Kandidat 0.2.5rc1 mit unverändertem Programmcode; eine Fassung 0.2.5 erscheint nicht), **0.2.4**, **0.2.3**, **0.2.2**, **0.2.1**, **0.2.0** und **0.1.0**.

## Prüfstand für 0.6.0

Am 29.12.2026 wurden Wheel und Quellpaket aus diesem Stand gebaut (`setuptools.build_meta`, ohne Download) und das Wheel ohne Netz in
eine frische Umgebung installiert (Python 3.13, Windows 11; `pip install --no-index --no-deps`). `import uds7modell` meldet 0.6.0,
`uds7modell --help` und `uds7modell bibliothek` (UDiSCo-Werkzeug 1.47.2) laufen. Alle Tests liefen mit ausgeblendeten GPUs
(`CUDA_VISIBLE_DEVICES=-1`) gegen das installierte Wheel:

| Prüfung | Ergebnis |
|---|---|
| `pytest tests` ohne Rechenbibliotheken | 740 bestanden, 153 übersprungen, 0 rot |
| `pytest tests` mit den Bibliotheken aus dem Windows-Archiv dieses Releases (`UDS7_GGML_HOST`, `UDS7_GGML_LLAMA`) | 782 bestanden, 111 übersprungen, 0 rot |

**Nativer Server:** Die ausgelieferten Dateien liefen unter Windows und unter Linux in WSL auf einer und zwei RTX 5060 Ti: lange Eingaben,
zwei Anfragen zugleich, Ablehnung zu großer Anfragen (HTTP 413) und bei belegtem Speicher (HTTP 429).

**UNVERIFIED:** Linux ohne WSL, der Python-Lader mit Karte unter Linux, drei oder ungleiche Karten, RTX 20 bis 40, ein Windows-Rechner ohne
Visual Studio, Streaming und mehr als zwei Anfragen im gemeinsamen Kontextspeicher.

## Prüfstand für 0.5.0

Am 26.12.2026 wurden Wheel und Quellpaket aus diesem Stand gebaut (`setuptools.build_meta`, ohne Download) und das Wheel ohne Netz in
eine frische Umgebung installiert (Python 3.13, Windows 11; `pip install --no-index --no-deps`). `import uds7modell` meldet 0.5.0,
`uds7modell --help` und `uds7modell bibliothek` (UDiSCo-Werkzeug 1.46.6) laufen. Alle Tests liefen mit ausgeblendeten GPUs
(`CUDA_VISIBLE_DEVICES=-1`) gegen das installierte Wheel:

| Prüfung | Ergebnis |
|---|---|
| `pytest tests` ohne Rechenbibliotheken | 655 bestanden, 152 übersprungen, 0 rot |
| `pytest tests` mit den Bibliotheken aus dem Windows-Archiv dieses Releases (`UDS7_GGML_HOST`, `UDS7_GGML_LLAMA`) | 697 bestanden, 110 übersprungen, 0 rot |

**Linux (nur CPU):** gebaut am 26.12.2026 auf eigenem Rechner, alle Bibliotheken laden, eine Rechenprobe des Hosts lief mit den CPU-Varianten sandybridge,
sse42 und x64. Die übrigen elf Varianten und das Vorausraten (`uds7_spec`, `llama-common`) sind dort geladen, aber nicht gerechnet: **UNVERIFIED**.

Die Messungen stehen unter [Geschwindigkeit](../README.de.md#geschwindigkeit) und [Zwei Grafikkarten](../README.de.md#zwei-grafikkarten). Nicht geprüft sind
drei oder ungleiche Karten, Karten der Reihen RTX 20 bis 40, ein Windows-Rechner ohne Visual Studio und Linux mit Karte.

## Prüfstand für 0.4.0

Am 24.12.2026 wurden Wheel und Quellpaket aus diesem Stand gebaut (`setuptools.build_meta`, ohne Download) und das Wheel ohne Netz in
eine frische Umgebung installiert (Python 3.13, Windows 11; `pip install --no-index --no-deps`). `import uds7modell` meldet 0.4.0,
`uds7modell --help` und `uds7modell bibliothek` (UDiSCo-Werkzeug 1.46.5) laufen. Alle Tests liefen mit ausgeblendeten GPUs
(`CUDA_VISIBLE_DEVICES=-1`) gegen das installierte Wheel:

| Prüfung | Ergebnis |
|---|---|
| `pytest tests` ohne Rechenbibliotheken | 616 bestanden, 152 übersprungen, 0 rot |
| `pytest tests` mit den Bibliotheken aus dem Windows-Archiv dieses Releases (`UDS7_GGML_HOST`, `UDS7_GGML_LLAMA`) | 658 bestanden, 110 übersprungen, 0 rot |

Übersprungen sind Tests, die eine CUDA-Karte, die Kartenbibliothek `udisco_karte`, `uds7_expertencache` oder ein echtes Modell brauchen,
ohne Bibliotheken auch die Tests des Hosts. Die Messungen auf der Karte stehen unter [Geschwindigkeit](../README.de.md#geschwindigkeit). Nicht geprüft sind
Karten der Reihen RTX 20 bis 40, ein Windows-Rechner ohne Visual Studio, Linux mit Karte und elf der vierzehn CPU-Varianten unter Linux.

## Prüfstand für 0.3.0

Der Programmcode von 0.3.0 ist gegenüber dem Release-Kandidaten 0.2.5rc1 unverändert. Am 20.12.2026 wurden Wheel und Quellpaket
aus diesem Stand gebaut (`setuptools.build_meta`, ohne Download). Das Wheel wurde ohne Netz in eine frische Umgebung installiert
(Python 3.13.15, Windows 11; `pip install --no-index --no-deps`). `import uds7modell` meldet 0.3.0, `uds7modell --help` und
`uds7modell bibliothek` (UDiSCo-Werkzeug 1.43.11) laufen. Mit ausgeblendeten GPUs (`CUDA_VISIBLE_DEVICES=-1`) ergab
`pytest tests -n 4` gegen das installierte Wheel 353 bestandene und 79 übersprungene Tests, 0 rot. Übersprungen wurden die Tests
für die Kartenbibliothek `udisco_karte`, für eine CUDA-Karte und für Host oder Modell, wenn diese nicht gesetzt waren.

### Release-Kandidat 0.2.5rc1

Die native BF16-Umformung wurde am 17.12.2026 mit dem Export vor der Paketumstellung getestet.
Windows mit ausgeblendeten GPUs meldete 367 bestandene und 65 übersprungene Tests.
Unter Ubuntu in WSL ohne PyTorch waren es 167 bestandene und 8 übersprungene Tests.
Die Testauswahl hängt von den installierten Bibliotheken ab. Der [Qwen4-Test auf CUDA](../README.de.md#geschwindigkeit) mit dem installierten Wheel
und dem Host aus dem Quellpaket ergab am 17.12.2026 in drei Läufen 77,99 bis 81,26 Token/s.
Die Ladezeiten lagen zwischen 15,082 und 20,841 Sekunden. Für die Textprüfung dienten drei
Prompts mit je zwei Wiederholungen vom Entwicklungsstand 5282a27 als Referenz.
Der direkte Vergleich mit Ollama ist am 19.12.2026 gemessen (siehe [Geschwindigkeit](../README.de.md#geschwindigkeit)); ein Linux-GPU-Lauf steht aus.

Am 19.12.2026 liefen die Tests dieses Repositorys (Stand 1e823e38) unter Windows mit der nativen Bibliothek des veröffentlichten
UDiSCo-Werkzeugs **1.43.13** und gesperrter Karte: 353 bestanden, 79 übersprungen, 0 rot. Übersprungen sind Tests, die eine CUDA-Karte,
die Kartenbibliothek `udisco_karte` (nicht im Werkzeug 1.43.13), den Host `uds7_ggml`, die Bibliothek
`uds7_expertencache` oder ein echtes Modell brauchen.

## Prüfung der Vorschau 0.2.4

Frischer Export von 0.2.4 (14.12.2026), eigene Python-Umgebung (Python 3.13.15, Windows 11; numpy, torch, tokenizers, jinja2, psutil
und pytest aus einer vorhandenen lokalen Umgebung, ohne Download), nur die native Bibliothek des veröffentlichten UDiSCo-Werkzeugs
**1.43.5**; Karte gesperrt (`CUDA_VISIBLE_DEVICES=-1`, `ZENITH_TEST_OHNE_KARTE=1`):

| Prüfung | Ergebnis |
|---|---|
| `pytest tests -n 4` | 271 bestanden, 66 übersprungen, 0 rot |
| übersprungen, Grund | Kartenbibliothek `udisco_karte` fehlt im Werkzeug 1.43.5 (Quant-Kern, dichter Kern, MoE-Bündel, Expertentabelle, Kartenweg cuda); Karte gesperrt; Host-Tests ohne `UDS7_GGML_HOST`/`UDS7_GGML_LLAMA` bzw. ohne echtes Modell |
| Wheel und sdist | gebaut aus diesem Stand (`setuptools.build_meta`, ohne Download); Wheel ohne Netz in eine frische Umgebung installiert (`pip install --no-index --no-deps`), `import uds7modell` meldet 0.2.4, `uds7modell --help` und `uds7modell bibliothek` (findet 1.43.5) laufen |
| Rechenweg ggml auf der CPU mit dem installierten Wheel | Host `uds7_ggml` Fassung 16 (aus dieser Quelle gebaut), llama.cpp b13146 mit Patchsatz ohne Karten-Backend; Qwen3.5-2B aus UDS7: `logits-lauf --geraet cpu --gguf` – Logits der ersten 32 Schritte zweier Prompts bitgleich zur Rechnung aus der GGUF-Datei (max_abs 0), Token gleich (geprüft am Stand vor der Schichtteilung mit Host Fassung 16; mit Host Fassung 17 und dem installierten Wheel 0.2.2 wiederholt: Qwen3.5-2B Logits der ersten 32 Schritte beider Prompts bitgleich, max_abs 0) |
| `gguf-export` mit dem installierten Wheel | Qwen4-35B-A3B (912 Tensoren, 36.078.191.648 B) aus dem Release-Anhang zurückgeschrieben, SHA-256 gleich der Quelle |
| Qwen4-35B-A3B (Q4_K_M) mit dem installierten Wheel auf der CPU | Release-Anhang `model-qwen4-35b-a3b-q4km-uds7`: `uds7modell info` nennt den Rechenweg `ggml`; `pruefen --quelle` bitgleich; `logits-lauf --geraet cpu --gguf` – Token und argmax der ersten 4 Schritte zweier Prompts gleich der Rechnung aus der GGUF-Datei, Logits nicht bitgleich (größte Abweichung 1,67 bzw. 2,11; llama.cpp packt Q4_K aus der Datei für die CPU um, `CPU_REPACK`); der eigene Python-Rechenweg lehnt das Modell mit Grund ab (geprüft am Stand vor der Schichtteilung mit Host Fassung 16; Konverter, Ablage und `pruefen`/`gguf-export` sind seitdem unverändert, die Rechnung auf der CPU mit Host Fassung 17 ist noch nicht wiederholt) |
| Patchsatz | unverändert gegenüber 0.2.2 (neu ist nur der Host: in 0.2.3 Fassung 18 mit Planzeile `V`, `u7g_karte_kennung`, `u7g_op_offload_setzen`; in 0.2.4 Fassung 19 mit `uds7_medien.cpp` für die Rechengraphen der Medienmodelle); wie seit 0.1.0: alle drei Patches greifen mit `git apply --check` auf das unveränderte Quellarchiv b13146 (SHA-256 siehe [../nativ_ggml/README.md](../nativ_ggml/README.md)) |

## Belegt (Messläufe Dezember 2026, Windows, NVIDIA GeForce RTX 5060 Ti 16 GB)

| Teil | Beleg |
|---|---|
| 0.2.3 mit den Vorgaben (nur Host Fassung 18 und llama.cpp angegeben), A/B gegen Ollama 0.40.21 in beiden Reihenfolgen (erst UDS7, dann Ollama; dann Ollama, danach UDS7), Mittel aller 6 Antworten, Temperatur 0, höchstens 128 Token, Kontext 4096, Ende-Token beidseitig gezählt, eigener `ollama serve` nur auf der Karte | Karte 0 (PCIe 5.0 ×8): Qwen3.6-35B-A3B UD-Q3_K_S (Kopf aus dem Release-Anhang, ohne MTP-Schicht) 101,14 gegen 84,75 Token/s (+19,3 %) und 100,79 gegen 85,78 (+17,5 %), erste Runde 100,58 / 100,08, zweite 101,71 / 101,50; Qwen4-35B-A3B Q4_K_M (MTP n 1, Ollama mit MTP, Experten von 13 Schichten und `per_layer_token_embd` kopiert, 20,5 GB, Laden 58–63 s) 92,63 gegen 52,25 (+77,3 %) und 92,13 gegen 53,27 (+73,0 %), erste Runde 92,22 / 91,21, zweite 93,05 / 93,07; Qwen3.8-27B Q4_K_M (62 Schichten auf der Karte, MTP n 3; Ollama 53 von 66, MTP) 38,59 gegen 21,15 (+82,5 %) und 38,54 gegen 21,15 (+82,2 %); Qwen3.6-35B-A3B BF16 (Gewichtsarchive des Release-Anhangs, Experten von 34 Schichten im Arbeitsspeicher, 14 Fäden, MTP n 3; Ollama mit einer BF16-GGUF derselben Gewichte ohne MTP-Schicht) 27,43 gegen 21,95 (+25,0 %) und 27,53 gegen 22,17 (+24,1 %). Karte 1 (PCIe 4.0 ×4): BF16 27,52 gegen 21,93 (+25,5 %) und 27,08 gegen 21,24 (+27,5 %). Höchstens 57 °C, CPU im Mittel 34–59 % je Abschnitt |
| 0.2.3: BF16 Weg gegen Weg (`ggml_mtp=aus`, Experten von 33 Schichten im Arbeitsspeicher), sonst wie oben | Karte 0: 22,74 gegen 22,50 Token/s (+1,1 %) und 22,07 gegen 21,88 (+0,9 %); Karte 1: 22,64 gegen 21,70 (+4,4 %) und 22,34 gegen 21,51 (+3,9 %). Mit Spekulation weicht Antwort 1 von 3 vom Lauf ohne ab, die anderen beiden sind tokengleich |
| 0.2.3: Release-Anhang `model-qwen3.6-35b-a3b-bf16-uds7` ohne Zusatzschritt | 49 der 53 Dateien des Anhangs (alle außer LICENSE, NOTICE, MANIFEST.json, SHA256SUMS, die der Lader nicht liest) je SHA-256 gleich dem Release; `uds7modell benchmark` mit den Vorgaben (nur Host und llama.cpp angegeben) auf Karte 0: Rechenweg ggml, GGUF-Kopf aus den Begleitdateien erzeugt (752 Tensoren), MTP-Spekulation n 3 (`mtp_grund` eigen), Experten von 34 Schichten im Arbeitsspeicher, 14 Fäden, Laden 62,4 s, 3 Antworten 26,94 Token/s; keine Zusatzdatei |
| Konverter safetensors und GGUF → UDS7, bitgleiche Rundreise, SHA-256 je Tensor, Prüfakte je Archiv | Tests mit Probemodell (CPU) |
| Vollkonvertierung Qwen3.6-35B-A3B BF16 | 49 Archive, 47,73 GB; unabhängige Rundreise bitgleich; Logits über 21 Stellen bitgleich zur Quelle |
| Bauart Qwen3.5-MoE | Logits aus UDS7 bitgleich zur Direktladung, gleich transformers innerhalb 2e-3 (Tests, CPU) |
| Expertenzählung an der echten Quelle Qwen3.6-35B-A3B BF16 | 1045 BF16-Tensoren, 40 MoE-Schichten zu 256 Experten, 35.951.822.704 Parameter, aktiv je Token 3.454.988.928 (nur Köpfe gelesen) |
| Rechenweg ggml, Qwen3.6-35B-A3B UD-Q3_K_S aus UDS7 | alle 733 Tensoren (15.348.206.080 B) aus UDS7, ganzes Modell auf der Karte; Logits über 21 Stellen bitgleich zur Rechnung aus der GGUF-Datei |
| Rechenweg ggml mit Graph-Schlüssel-Patch, A/B gegen Ollama (Q3_K_S), beide Reihenfolgen, Mittel aller 6 Antworten | Teilung 256: 96,51 gegen 88,00 Token/s (109,7 %) und 96,49 gegen 87,94 (109,7 %); Teilung 128: 97,34 gegen 87,82 (110,8 %) und 98,20 gegen 88,35 (111,1 %); lange Antworten 114,2–116,8 % |
| dieselbe Messung, Teilung 128: Speicher und Laden | VRAM-Spitze 15.489/15.491 MiB gegen Ollama 15.374/15.375 MiB; Arbeitssatz-Spitze 2.827–2.831 MiB gegen llama-server 3.038 MiB; Laden 10,5–13,3 s gegen 7,0–7,9 s |
| Graph-Schlüssel-Patch allein | eigener Bau ohne Patch bitgleich zur Release-Fassung von llama.cpp und gleich schnell; mit Patch Logits und Texte bitgleich, Warmup-Neuaufzeichnungen 6 → 1 je Lauf |
| eigener Python-Rechenweg auf den Q3-Blöcken (alle 40 Expertenschichten fest auf der Karte, Kartenbibliothek `udisco_karte`) | 16,91 Token/s gegen Ollama 86,77 (19,5 %); Logits bitgleich zum Bündelweg |
| Qwen4-35B-A3B Q4_K_M mit dem installierten Wheel 0.2.2 (Vorgaben; `ggml_abbild` kopiert Experten von 12 Schichten und `per_layer_token_embd`, 20,0 GB), A/B gegen Ollama 0.40.21 auf Karte 0, beide Reihenfolgen, Mittel aller 6 Antworten | 68,42 gegen 50,29 Token/s (+36,1 %) und 69,06 gegen 50,50 (+36,8 %); erste Runde 68,74 / 69,55, zweite 68,09 / 68,56; Laden 40 s. Nur mit Datei-Abbild bei leerem Dateicache 51,49 / 50,61 gegen 50,12 / 50,29 |
| Qwen3.6-35B-A3B UD-Q3_K_S mit dem installierten Wheel 0.2.2 (Vorgaben, GGUF-Kopf über `ggml_kopf`), A/B gegen Ollama auf Karte 0 | 97,96 gegen 89,36 Token/s (+9,6 %) und 98,34 gegen 89,69 (+9,6 %); erste Runde 97,49 / 96,69, zweite 98,43 / 99,98 |
| Entwicklungsstand vor 0.2.0: Rechenweg ggml, Qwen4-35B-A3B Q4_K_M (Experten von 13 Schichten im Arbeitsspeicher, Teilung 128), A/B gegen Ollama `qwen4:35b-a3b` Q4_K_M, beide Reihenfolgen, Mittel aller 6 Antworten | 69,12 gegen 49,38 Token/s (140,0 %) und 69,81 gegen 49,63 (140,7 %) |
| Teilarchive: Qwen4-35B-A3B Q4_K_M mit der Vorgabegrenze neu konvertiert | 135 Dateien (133 Tensorarchive, Manifest, Belege), 35.979.015.080 B, größte 2.064.385.057 B; Prüfung gegen die Quelle bestanden; Rechenweg ggml geteilt gegen ungeteilt 64,67 gegen 65,35 Token/s, Antworten 6/6 gleich, Teile als Ansicht abgebildet, 0 B kopiert |
| automatische Wahl der Expertenschichten im Arbeitsspeicher | Qwen4-35B-A3B Q4_K_M bei 16 GB: Wahl 12, kein Speichermangel auf der Karte; Q3_K_S: Wahl 0 wie bisher |
| Entwicklungsstand vor 0.2.0: Rechenweg ggml, Qwen3.6-35B-A3B BF16 (safetensors-Quelle, Experten aller 40 Schichten im Arbeitsspeicher) | 19,64 Token/s im Mittel aller 6 Antworten; Laden 55,5 s; Experten 64.424.509.440 B im Arbeitsspeicher; kein Vergleich über Ollama |
| Konvertierung Qwen4-35B-A3B (GGUF Q4_K_M aus Ollama) → UDS7 mit `--quantisiert` | 135 Dateien, 35.978.851.137 B, größte 2.064.385.057 B; Rundreise und `pruefen --quelle` bitgleich; `gguf-export` SHA-256 gleich der Quelle; 56.376.690.560 Parameter, aktiv je Token 3.831.987.328 |
| Qwen3.8-27B Q4_K_M (dicht), Schichtteilung (Entwicklungsstand 0.2.2), A/B gegen Ollama 0.40.21, beide Reihenfolgen, Mittel aller 6 Antworten | Vorgabe gegen Vorgabe (UDS7 62 Schichten auf der Karte, MTP n 3; Ollama 53 von 66 Schichten, MTP): 34,44 gegen 20,78 Token/s (+65,7 %) und 34,55 gegen 20,76 (+66,4 %); Weg gegen Weg (beide ohne Spekulation, 63 Schichten): UDS7 19,17 / 19,14, Ollama 20,73 / 21,01 (Ollama zählt die kurze Antwort mit 4 Token statt 3); mit 0.2.1 ohne Schichtteilung 3,10 / 3,02 gegen 19,11 / 20,69 (Karte überladen) |

## Offen (UNVERIFIED)

- **Datei-Abbild statt Kopie** (weniger als 16 GB Reserve): vorgewärmt, auf einer Karte nicht gemessen.
- **Q3_K_S-Release:** trägt seit 12.12.2026 den GGUF-Kopf `ggml-kopf.uds7`; wer den Anhang vorher geladen hat, legt ihn mit `uds7modell ggml-kopf <modell> --quelle <gguf>` an.

- **Linux:** weder Tests noch Bau von llama.cpp und Host noch Messungen sind unter Linux gelaufen.
- **BF16-Weg:** nativ über den Rechenweg ggml gemessen (siehe oben); der Vorsprung vor Ollama kommt aus der MTP-Spekulation, ohne
  Spekulation liegt UDS7 nur knapp vorn (+1 bis +4 %). Der eigene Python-Rechenweg ist deutlich langsamer.
- **Rechenweg ggml:** weniger VRAM als Ollama bei mindestens gleichem Tempo ist nicht belegt; das Laden dauert länger als bei
  Ollama; Prefill langer Prompts mit Teilung 128 ist nicht gemessen; gemessen nur mit CUDA, die CPU nur mit einem kleinen Modell
  geprüft, Vulkan auf einer Karte nicht ausgeführt.
- **Teilarchive:** die Expertenablage einer Schicht wird nicht geteilt (Ablehnung vor dem Schreiben, wenn sie größer als
  `--max-datei` ist); die Teilansichten unter Linux sind nicht ausgeführt.
- **MTP-Spekulation (`uds7_spec`):** schneller, aber an Gleichständen weichen die Token deterministisch vom Weg ohne Spekulation ab
  (Ursache: gestapelte Numerik von ggml); Vorgabe für Modelle mit MTP-Schicht auf einer Karte, `ggml_mtp=aus` für bitgenaue Läufe.
- **Kartenbibliothek `udisco_karte`:** nicht im veröffentlichten UDiSCo-Werkzeug 1.43.5; die Kartenwege des eigenen Rechenwegs sind
  damit für Außenstehende heute nicht nutzbar.
- **Installation der Abhängigkeiten aus dem Netz:** die Prüfung oben hat numpy, torch, tokenizers, jinja2, psutil und pytest aus
  einer vorhandenen lokalen Umgebung bereitgestellt (ohne Download); `pip install` mit Download der Abhängigkeiten ist nicht geprüft.
- **Qwen3.8-27B auf der CPU:** Logits aus UDS7 und aus der GGUF-Datei nicht bitgleich (Token und argmax gleich): llama.cpp packt die
  Q4_K-Gewichte beim Laden aus der Datei für die CPU um (`CPU_REPACK`), beim Laden aus UDS7 nicht. Qwen3.8-27B auf einer Karte
  ist nicht gemessen.
- **Nativer Tokenizer:** Tokenizer und Vorlage laufen über `tokenizers` und `jinja2` (Python).

## Fassungen

| Fassung | Inhalt |
|---|---|
| 0.4.0 | Fertige Bibliotheken für Windows (CPU und NVIDIA-Karte) und Linux (CPU) als Anhang; größere Schritte beim Einlesen langer Eingaben für MoE-Modelle auf 16-GB-Karten; klare Meldungen bei fehlender `uds7_spec` oder CUDA-Laufzeit; Bild-, Video- und Audiomodelle über eigene ggml-Graphen; neue Messreihe gegen Ollama 0.40.25 |
| 0.3.0 | Release-Kandidat 0.2.5rc1: PyTorch optional (Zusatz `uds7modell[torch]`), Rechenweg ggml ohne PyTorch; Expertencache-Simulator als eigene native Bibliothek; Erzeugungsschritt als CUDA-Graph im eigenen Rechenweg; Ringpuffer für Qwen4 mit Vorwärmen und Cache-Reserve als Vorgabe (privater Speicher etwa halbiert); BF16-Zeilen im Host direkt umgeordnet; Quellpaket mit beiden nativen Projekten |
| 0.2.4 | Vorschau: Geschwindigkeit mit VRAM- und RAM-Spitze je Weg, neu gemessen (BF16 ohne MTP langsamer als Ollama, ausdrücklich genannt); Bauarten Qwen3-MoE und Qwen2 über den Rechenweg ggml; Bild- und Audiomodelle ablegen; Whisper über einen eigenen Rechengraphen (Host Fassung 19) |
| 0.2.3 | Vorschau: BF16 nativ über ggml ohne Vorlage-GGUF (Kopf aus den Begleitdateien, samt MTP-Schicht), Host Fassung 18; MTP-Spekulation auch für MoE (Entwurfslänge je Architektur); Vorgaben Fäden, Expertencache nach Kartenbus, `op_offload`, Vorlauf; Erzeugungsrate zählt das Ende-Token wie Ollama |
| 0.2.2 | Vorschau: Bauart Qwen4 (`qwen4_moe`, GGUF `qwen4exp`) über den Rechenweg ggml, Rechenwege je Bauart im Manifest; Schichtteilung dichter Modelle (Host Fassung 17), Rechenweg ggml, MTP (dichte Modelle) und Fäden als Vorgabe; Geschwindigkeit als Tabelle |
| 0.2.1 | Vorschau: Bauart dichtes Qwen3.5/3.8 (etwa Qwen3.8-27B) im eigenen Python-Rechenweg, Q4_K entpackbar, Zählung aktiver Parameter bei dichten Modellen |
| 0.2.0 | Vorschau: Teilarchive und Dateigrenze `--max-datei`, Format `uds7modell/2`, Host Fassung 16, BF16-Quellen über den Rechenweg ggml, Geräte `vulkan` und `cpu`, automatische Wahl `cpu_moe`, Befehle `gguf-export`, `gguf-auszug`, `logits-lauf`, `logits-vergleich` |
| 0.1.0 | erste Veröffentlichung (Vorschau): Konverter, Format `uds7modell/1`, Lader mit Pager, Bauart Qwen3.5/3.6-MoE, Rechenweg ggml mit Host und Patchsatz für llama.cpp b13146, Befehlszeile, Benchmark |
