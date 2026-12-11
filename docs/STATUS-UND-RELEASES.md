# Stand und Fassungen

Fassung **0.1.0 (Vorschau)**, Lizenz Apache-2.0.

## Prüfung dieses Repository-Stands

Frischer Klon, eigene Python-Umgebung (Python 3.13, Windows 11), kein Ursprungsprojekt im Suchpfad, nur die native Bibliothek des
veröffentlichten UDiSCo-Werkzeugs **1.42.9**; Karte gesperrt (`CUDA_VISIBLE_DEVICES=-1`):

| Prüfung | Ergebnis |
|---|---|
| `pytest tests` | 99 bestanden, 51 übersprungen, 0 rot |
| übersprungen, Grund | Kartenbibliothek `udisco_karte` fehlt im Werkzeug 1.42.9 (Quant-Kern, dichter Kern, MoE-Bündel, Expertentabelle, Kartenweg cuda); Karte gesperrt; Host-Tests ohne `UDS7_GGML_HOST`/`UDS7_GGML_LLAMA` bzw. ohne echtes Modell |
| Exporte der Bibliothek 1.42.9 | alle Funktionen, die Konverter, Lader und Host `uds7_ggml` aus `udisco_uds7` aufrufen, sind in der Windows-DLL und der Linux-SO vorhanden (dort noch unter den älteren Namen `zenith_*`, die der Lader und der Host ebenfalls suchen) |
| Patchsatz | alle drei Patches greifen mit `git apply --check` auf das unveränderte Quellarchiv b13146 (SHA-256 siehe [../nativ_ggml/README.md](../nativ_ggml/README.md)) und lassen sich nacheinander anwenden |
| Host `uds7_ggml` | unter Windows (MSVC, Ninja) aus diesem Stand gebaut; öffnet eine gepatchte llama.cpp-b13146-Bibliothek und meldet Fassung 13 wie die Python-Seite (Test `test_host_oeffnen_und_fassung`, ohne Karte) |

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

## Offen (UNVERIFIED)

- **Linux:** weder Tests noch Bau von llama.cpp und Host noch Messungen sind unter Linux gelaufen.
- **BF16-Weg:** eine belastbare Tempomessung am großen BF16-Modell steht aus; der eigene Python-Rechenweg ist deutlich langsamer
  als der Rechenweg ggml.
- **Rechenweg ggml:** weniger VRAM als Ollama bei mindestens gleichem Tempo ist nicht belegt; das Laden dauert länger als bei
  Ollama; Prefill langer Prompts mit Teilung 128 ist nicht gemessen; nur CUDA geprüft.
- **MTP-Spekulation (`uds7_spec`):** schneller, aber die Token weichen deterministisch vom Weg ohne Spekulation ab (Ursache:
  gestapelte Numerik von ggml) – nicht bestanden, nur experimentell.
- **Kartenbibliothek `udisco_karte`:** nicht im veröffentlichten UDiSCo-Werkzeug 1.42.9; die Kartenwege des eigenen Rechenwegs sind
  damit für Außenstehende heute nicht nutzbar.
- **Installation der Abhängigkeiten aus dem Netz:** die Prüfung oben hat numpy, torch, tokenizers, jinja2, psutil und pytest aus
  einer vorhandenen lokalen Umgebung bereitgestellt (ohne Download); `pip install` mit Download der Abhängigkeiten ist nicht geprüft.
- **Nativer Tokenizer:** Tokenizer und Vorlage laufen über `tokenizers` und `jinja2` (Python).

## Fassungen

| Fassung | Inhalt |
|---|---|
| 0.1.0 | erste Veröffentlichung (Vorschau): Konverter, Format `uds7modell/1`, Lader mit Pager, Bauart Qwen3.5/3.6-MoE, Rechenweg ggml mit Host und Patchsatz für llama.cpp b13146, Befehlszeile, Benchmark |
