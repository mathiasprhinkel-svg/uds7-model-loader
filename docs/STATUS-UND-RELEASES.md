# Stand und Fassungen

Fassung **0.2.1 (Vorschau)**; vorher veröffentlicht **0.2.0 (Vorschau)** und **0.1.0 (Vorschau)**, Lizenz Apache-2.0.

## Prüfung dieses Repository-Stands

Frischer Export, eigene Python-Umgebung (Python 3.13, Windows 11; numpy, torch, tokenizers, jinja2, psutil und pytest aus einer
vorhandenen lokalen Umgebung, ohne Download), nur die native Bibliothek des veröffentlichten UDiSCo-Werkzeugs **1.43.5**; Karte
gesperrt (`CUDA_VISIBLE_DEVICES=-1`):

| Prüfung | Ergebnis |
|---|---|
| `pytest tests` | 176 bestanden, 58 übersprungen, 0 rot |
| übersprungen, Grund | Kartenbibliothek `udisco_karte` fehlt im Werkzeug 1.43.5 (Quant-Kern, dichter Kern, MoE-Bündel, Expertentabelle, Kartenweg cuda); Karte gesperrt; Host-Tests ohne `UDS7_GGML_HOST`/`UDS7_GGML_LLAMA` bzw. ohne echtes Modell |
| Wheel und sdist | gebaut aus diesem Stand; Wheel in eine frische Umgebung installiert, `uds7modell --help` und `uds7modell bibliothek` (findet 1.43.5) laufen |
| Rechenweg ggml auf der CPU mit dem installierten Wheel | Host `uds7_ggml` Fassung 16 (aus dieser Quelle gebaut), llama.cpp b13146 mit Patchsatz ohne Karten-Backend; Qwen3.5-2B aus UDS7: `logits-lauf --geraet cpu --gguf` – Logits der ersten 32 Schritte zweier Prompts bitgleich zur Rechnung aus der GGUF-Datei (max_abs 0), Token gleich |
| `gguf-export` mit dem installierten Wheel | Qwen3.8-27B (866 Tensoren, 16.810.714.464 B) aus UDS7 zurückgeschrieben, SHA-256 gleich der Quelle |
| Qwen3.8-27B (dicht, Q4_K_M) mit dem installierten Wheel auf der CPU | Release-Anhang `model-qwen3.8-27b-q4km-uds7`: `pruefen --quelle` bitgleich; `logits-lauf --geraet cpu --gguf` – Token und argmax der ersten 4 Schritte zweier Prompts gleich der Rechnung aus der GGUF-Datei, Logits nicht bitgleich (größte Abweichung 0,43 bzw. 0,95; llama.cpp packt Q4_K aus der Datei für die CPU um, `CPU_REPACK`); eigener Python-Rechenweg (aus der Quelle `referenz`, 8 Schritte) gegen den Rechenweg ggml: argmax 16 von 16 gleich |
| Patchsatz | unverändert gegenüber 0.1.0: alle drei Patches greifen mit `git apply --check` auf das unveränderte Quellarchiv b13146 (SHA-256 siehe [../nativ_ggml/README.md](../nativ_ggml/README.md)) |

## Belegt (Messläufe Dezember 2026, Windows, NVIDIA GeForce RTX 5060 Ti 16 GB)

| Teil | Beleg |
|---|---|
| Konverter safetensors und GGUF → UDS7, bitgleiche Rundreise, SHA-256 je Tensor, Prüfakte je Archiv | Tests mit Probemodell (CPU) |
| Vollkonvertierung Qwen3.6-35B-A3B BF16 | 49 Archive, 47,73 GB; unabhängige Rundreise bitgleich; Logits über 21 Stellen bitgleich zur Quelle |
| Bauart Qwen3.5-MoE | Logits aus UDS7 bitgleich zur Direktladung, gleich transformers innerhalb 2e-3 (Tests, CPU) |
| Expertenzählung an der echten Quelle Qwen3.6-35B-A3B BF16 | 1045 BF16-Tensoren, 40 MoE-Schichten zu 256 Experten, 35.951.822.704 Parameter, aktiv je Token 3.454.988.928 (nur Köpfe gelesen) |
| Rechenweg ggml, Qwen3.6-35B-A3B UD-Q3_K_S aus UDS7 | alle 733 Tensoren (15.348.206.080 B) aus UDS7, ganzes Modell auf der Karte; Logits über 21 Stellen bitgleich zur Rechnung aus der GGUF-Datei |
| Rechenweg ggml mit Graph-Schlüssel-Patch, A/B gegen Ollama (Q3_K_S), beide Reihenfolgen, Mittel aller 6 Antworten | Teilung 256: 96,51 gegen 88,00 Token/s (109,7 %) und 96,49 gegen 87,94 (109,7 %); Teilung 128: 97,34 gegen 87,82 (110,8 %) und 98,20 gegen 88,35 (111,1 %); lange Antworten 114,2–116,8 % |
| dieselbe Messung, Teilung 128: Speicher und Laden | VRAM-Spitze 15.489/15.491 MiB gegen Ollama 15.374/15.375 MiB; Arbeitssatz-Spitze 2.827–2.831 MiB gegen llama-server 3.038 MiB; Laden 10,5–13,3 s gegen 7,0–7,9 s |
| Graph-Schlüssel-Patch allein | eigener Bau ohne Patch bitgleich zur Release-Fassung von llama.cpp und gleich schnell; mit Patch Logits und Texte bitgleich, Warmup-Neuaufzeichnungen 6 → 1 je Lauf |
| eigener Python-Rechenweg auf den Q3-Blöcken (alle 40 Expertenschichten fest auf der Karte, Kartenbibliothek `udisco_karte`) | 16,91 Token/s gegen Ollama 86,77 (19,5 %); Logits bitgleich zum Bündelweg |
| Entwicklungsstand vor 0.2.0: Rechenweg ggml, Qwen4-35B-A3B Q4_K_M (Experten von 13 Schichten im Arbeitsspeicher, Teilung 128), A/B gegen Ollama `qwen4:35b-a3b` Q4_K_M, beide Reihenfolgen, Mittel aller 6 Antworten | 69,12 gegen 49,38 Token/s (140,0 %) und 69,81 gegen 49,63 (140,7 %) |
| Teilarchive: Qwen4-35B-A3B Q4_K_M mit der Vorgabegrenze neu konvertiert | 135 Dateien (133 Tensorarchive, Manifest, Belege), 35.979.015.080 B, größte 2.064.385.057 B; Prüfung gegen die Quelle bestanden; Rechenweg ggml geteilt gegen ungeteilt 64,67 gegen 65,35 Token/s, Antworten 6/6 gleich, Teile als Ansicht abgebildet, 0 B kopiert |
| automatische Wahl der Expertenschichten im Arbeitsspeicher | Qwen4-35B-A3B Q4_K_M bei 16 GB: Wahl 12, kein Speichermangel auf der Karte; Q3_K_S: Wahl 0 wie bisher |
| Entwicklungsstand vor 0.2.0: Rechenweg ggml, Qwen3.6-35B-A3B BF16 (safetensors-Quelle, Experten aller 40 Schichten im Arbeitsspeicher) | 19,64 Token/s im Mittel aller 6 Antworten; Laden 55,5 s; Experten 64.424.509.440 B im Arbeitsspeicher; kein Vergleich über Ollama |

## Offen (UNVERIFIED)

- **Linux:** weder Tests noch Bau von llama.cpp und Host noch Messungen sind unter Linux gelaufen.
- **BF16-Weg:** eine belastbare Tempomessung am großen BF16-Modell steht aus; der eigene Python-Rechenweg ist deutlich langsamer
  als der Rechenweg ggml.
- **Rechenweg ggml:** weniger VRAM als Ollama bei mindestens gleichem Tempo ist nicht belegt; das Laden dauert länger als bei
  Ollama; Prefill langer Prompts mit Teilung 128 ist nicht gemessen; gemessen nur mit CUDA, die CPU nur mit einem kleinen Modell
  geprüft, Vulkan auf einer Karte nicht ausgeführt.
- **Qwen4- und BF16-Zahlen:** mit dem Entwicklungsstand vor 0.2.0 gemessen, mit dem veröffentlichten Stand 0.2.0 nicht wiederholt.
- **Teilarchive:** die Expertenablage einer Schicht wird nicht geteilt (Ablehnung vor dem Schreiben, wenn sie größer als
  `--max-datei` ist); die Teilansichten unter Linux sind nicht ausgeführt.
- **MTP-Spekulation (`uds7_spec`):** schneller, aber die Token weichen deterministisch vom Weg ohne Spekulation ab (Ursache:
  gestapelte Numerik von ggml) – nicht bestanden, nur experimentell.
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
| 0.2.1 | Vorschau: Bauart dichtes Qwen3.5/3.8 (etwa Qwen3.8-27B) im eigenen Python-Rechenweg, Q4_K entpackbar, Zählung aktiver Parameter bei dichten Modellen |
| 0.2.0 | Vorschau: Teilarchive und Dateigrenze `--max-datei`, Format `uds7modell/2`, Host Fassung 16, BF16-Quellen über den Rechenweg ggml, Geräte `vulkan` und `cpu`, automatische Wahl `cpu_moe`, Befehle `gguf-export`, `gguf-auszug`, `logits-lauf`, `logits-vergleich` |
| 0.1.0 | erste Veröffentlichung (Vorschau): Konverter, Format `uds7modell/1`, Lader mit Pager, Bauart Qwen3.5/3.6-MoE, Rechenweg ggml mit Host und Patchsatz für llama.cpp b13146, Befehlszeile, Benchmark |
