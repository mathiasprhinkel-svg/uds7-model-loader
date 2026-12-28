[English](README.md) · **Deutsch**

[![Geschäftliche Anfrage](https://img.shields.io/badge/Unternehmen-Anfrage_senden-b45309)](https://threadcore.de/kontakt.html)

> **Fachartikel:** [Running Qwen4 from UDS7 on a 16 GB GPU](docs/artikel/running-qwen4-from-uds7-16-gb-gpu.md) · [PDF](https://threadcore.de/udisco/assets/running-qwen4-from-uds7-16-gb-gpu-3b6c3476e0.pdf)  
> Englisch, 26.12.2026, von Mathias P.R. Hinkel: was der Ringpuffer für Expertengewichte an Arbeitsspeicher spart, was er an Tempo kostet
> und wann eine zweite Grafikkarte hilft. Eigene Messungen von ThreadCore.

> **Artikel:** [Can AI model weights be compressed without losing information?](https://buildforpeople.dev/articles/compress-ai-model-weights-without-losing-information)  
> Gastbeitrag auf BuildForPeople (englisch, 24.12.2026) von Mathias P.R. Hinkel, Entwickler von UDiSCo: was verlustfreie Kompression von
> Modellgewichten wirklich spart und wie man eine Kopie Byte für Byte prüft. Die Messwerte sind eigene Messungen von ThreadCore.

![UDS7 Model Loader 0.5.0: Qwen4-35B-A3B Q4_K_M mit Ringpuffer 83,28 Token/s (Median aus 12 Läufen, RTX 5060 Ti), bis zu +78,1 % gegen Ollama (Qwen3.8-27B), rund 2.427 MiB RAM und 15.629 MiB VRAM](docs/titelbild.jpg)

# uds7-model-loader

**Release 0.5.0** · [Vorherige Fassung 0.4.0](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/v0.4.0). Schnittstellen, Ablageformat und Befehle können sich bis 1.0 noch ändern.

## Geschwindigkeit
Messkennung `797a3b03a5f38c03` · UDiSCo 1.46.6

### UDS7 und Ollama 0.40.25 · 26.12.2026 · eine Karte

| Modell | Weg | Token/s | RAM MiB | VRAM MiB |
|---|---|---:|---:|---:|
| **Qwen4-35B-A3B** | UDS7 | 98,42 / 99,89 | 23110 / 23110 | 15899 / 15899 |
| Q4_K_M² | Ollama | 58,09 / 58,31 | 9877 / 9878 | 15454 / 15058 |
| **Qwen4-35B-A3B** | UDS7 | 84,28 / 90,33 | 2426 / 2427 | 15629 / 15629 |
| Q4_K_M² · Ring | Ollama | 58,40 / 58,81 | 9878 / 9878 | 15466 / 15058 |
| **Qwen3.6-35B-A3B** | UDS7 | 107,01 / 106,98 | 2960 / 2962 | 15609 / 15609 |
| UD-Q3_K_S³ | Ollama | 90,83 / 91,17 | 3089 / 3089 | 15402 / 15012 |
| **Qwen3.8-27B** | UDS7 | 40,25 / 40,67 | 3973 / 3972 | 15875 / 15875 |
| Q4_K_M¹ | Ollama | 22,75 / 22,83 | 5406 / 5405 | 15348 / 14950 |
| **Qwen3.6-35B-A3B** | UDS7 | 28,90 / 29,37 | 56796 / 56784 | 15798 / 15805 |
| BF16⁴ | Ollama | 23,40 / 23,27 | 54529 / 54529 | 14769 / 14382 |

**Vorsprung je Reihenfolge** auf der RTX 5060 Ti 16 GB

- Qwen4 Q4_K_M **+69,4 % / +71,3 %**
- Qwen4 Q4_K_M mit Ringpuffer **+44,3 % / +53,6 %**
- Qwen3.6 UD-Q3_K_S **+17,8 % / +17,3 %**
- Qwen3.8 Q4_K_M **+77,0 % / +78,1 %**
- Qwen3.6 BF16 **+23,5 % / +26,2 %**

Die direkten Vergleiche auf Karte 0 (PCIe 5.0 ×8) liefen am 26.12.2026 mit dem Sprachpfad von 0.5.0.
RAM und VRAM sind Spitzenwerte in MiB. Werte für zwei Karten stehen unter [Zwei Grafikkarten](#zwei-grafikkarten).

**BF16 ohne MTP-Spekulation.** Nicht die Vorgabe, aber zum Vergleich gemessen: Qwen3.6-35B-A3B BF16 mit
`--tempo ggml_mtp=aus` (beide ohne Spekulation) erreicht auf Karte 0 am 26.12.2026 in derselben Reihe
24,59 / 24,46 Token/s gegen Ollama 23,19 / 23,26 Token/s, also 106,0 % / 105,2 % von Ollama. Der Vorsprung ohne Spekulation ist klein und hängt von der Messung ab: Mit 0.2.4
lag diese Variante am 14.12.2026 neben anderer Last hinten (98,0 % / 96,6 %). Am 12.12.2026 ohne Fremdlast lag sie mit 0.2.3 knapp
vorn: Karte 0 22,74 / 22,07 gegen 22,50 / 21,88 Token/s.

**Messbedingung.** Windows 11 bremst Programme ohne sichtbares Fenster (EcoQoS). Diese Drosselung war in allen Läufen für beide Seiten
abgeschaltet, für den Lader und für Ollama.

Im direkten Vergleich stehen je Zelle zwei Werte für A/B in beiden Reihenfolgen (erst UDS7, dann Ollama; dann Ollama, danach UDS7), Mittel aller 6 Antworten (3
Fragen, je 2 Wiederholungen) als Summe der erzeugten Token durch Summe der Erzeugungszeit. Zählweise in jeder Zeile wie Ollama: das
erzeugte Ende-Token zählt mit (`eval_count`; seit 0.2.3 auch beim Lader, `tokens_erzeugt`). Bedingungen: gleiche Karte, gleiche
Fragen und Einstellungen (Temperatur 0, höchstens 128 Token je Antwort, Kontext 4096), Vorgaben des Laders (nur Host und llama.cpp
angegeben), Ollama 0.40.25 über einen eigenen `ollama serve` nur auf dieser Karte.
Die Erzeugungszeit des Laders enthält den Rechenschritt für das erste Token der Antwort, bei Ollama zählt er zum Einlesen. Kurze Antworten
fallen beim Lader dadurch schlechter aus; die Tabelle [Mit Einlesen der Frage](#mit-einlesen-der-frage) grenzt beide Seiten gleich ab.
Speicher je Weg und Reihenfolge: VRAM-Spitze = belegter Kartenspeicher insgesamt (mit dem, was vor dem Lauf schon belegt war), beim Lader über Laden und Antworten, bei Ollama während der Antworten; RAM-Spitze = höchster Arbeitssatz des
Lader-Prozesses bzw. des `llama-server` von Ollama (Windows `peak_wset`).
Lader 0.5.0 mit UDiSCo 1.46.6: Host `uds7_ggml` Fassung 19, Bibliothek `uds7_spec` (MTP-Spekulation) und llama.cpp b13146 mit dem
Patchsatz dieses Repositorys. `uds7_spec` und `llama-common` wurden nach dieser Reihe wegen der zwei Entwurfslängen neu gebaut; Kontrollläufe
mit dem endgültigen Bau lagen auf einer Karte in der Streuung (Qwen4 99,00 / 99,53, Qwen3.6 UD-Q3_K_S 105,56 / 106,26, Qwen3.8 40,58, BF16 29,24 Token/s).
Alle 72 Antworten des Laders in dieser Reihe (12 Läufe zu je 6 Antworten) sind wortgleich mit denen von 0.4.0.
Einzelmessungen, keine Zusagen für andere Systeme; weitere Werte unter [Belegte Messwerte](#belegte-messwerte).

¹ Vorgabe gegen Vorgabe: UDS7 und Ollama rechnen beide mit MTP-Spekulation. Weg gegen Weg (beide ohne Spekulation, 63
Schichten, gemessen mit 0.2.2, ohne Ende-Token gezählt) waren beide gleichauf: UDS7 19,17 / 19,14, Ollama 20,73 / 21,01 Token/s. Der
Vorsprung kommt aus der MTP-Vorgabe. Spekulation kann an Gleichständen (Top-1 und Top-2 fast gleich) andere Token wählen als der
Lauf ohne Spekulation; `--tempo ggml_mtp=aus` schaltet sie für bitgenaue Läufe ab.

² Ollama `qwen4:35b-a3b` lief mit MTP, der Lader ebenso. Erstes Paar: Vorgaben des Laders. Zweites Paar (· Ring): mit
`--tempo ggml_moe_cache=frei ggml_moe_quelle=ring` (siehe [Weniger Arbeitsspeicher für Qwen4](#weniger-arbeitsspeicher-für-qwen4));
der Arbeitssatz sinkt von 23110 / 23110 auf 2426 / 2427 MiB, die Geschwindigkeit von 98,42 / 99,89 auf 84,28 / 90,33 Token/s.
Beide Paare stammen aus derselben Reihe am 26.12.2026. Der Ringpuffer streut stärker als die Vorgabe, deshalb nennt das Titelbild alle Läufe
dieses Tages mit 0.5.0 ohne Energiedrosselung: Ringpuffer über 12 Läufe Median 83,28 Token/s (81,82 bis 91,06), überall gleiche Antworten.

³ Das Modell liegt ganz auf der Karte (nichts im Arbeitsspeicher); es trägt keine MTP-Schicht, beide rechnen ohne Spekulation.
Gemessen mit dem GGUF-Kopf `ggml-kopf.uds7`, der seit 12.12.2026 im Release-Anhang liegt (SHA-256 `032726b8…0891d7`, bytegleich);
ohne Kopf rechnet der Lader mit Grund im eigenen Rechenweg.

⁴ Release-Anhang `model-qwen3.6-35b-a3b-bf16-uds7` (BF16 aus safetensors), seit 0.2.3 nativ über den Rechenweg ggml ohne
Vorlage-GGUF: den GGUF-Kopf samt MTP-Schicht bildet der Lader aus den Begleitdateien des Modells; ein Teil der Experten liegt im
Arbeitsspeicher, MTP-Spekulation n 3. Ollama rechnet eine BF16-GGUF derselben Gewichte (aus dem UDS7-Modell geschrieben) ohne
MTP-Schicht, also ohne Spekulation. Der größte Teil des Vorsprungs kommt aus der MTP-Spekulation (Weg gegen Weg siehe oben).
Eine frühere Messung auf Karte 1 (PCIe 4.0 ×4) steht unter [Belegte Messwerte](#belegte-messwerte).

`uds7modell` (Python-Paket und Befehl) legt Sprachmodelle verlustfrei im Format **UDS7** ab und lädt sie direkt aus diesen
Archiven:

- **Konverter:** ein BF16-Modell (safetensors-Ordner oder GGUF) oder eine quantisierte GGUF wird bitgleich in UDS7 gchunk mit dem
  Profil Lesezeit überführt. Je Tensor steht eine SHA-256 im Manifest; nach dem Schreiben liest der Konverter jeden Tensor zurück
  und vergleicht ihn mit der Quelle (Rundreise). Es gibt keine zusätzliche Quantisierung.
- **Teilarchive:** keine Datei eines konvertierten Modells wird größer als `--max-datei` (Vorgabe 2 GiB − 64 MiB, unter der
  Dateigrenze von GitHub Releases). Größere Tensoren liegen in Byte-Bereichen über mehrere Archive verteilt, je Teil mit SHA-256
  (Ablageformat `uds7modell/2`; Modelle im Format `uds7modell/1` bleiben lesbar).
- **Lader mit Pager:** die Experten eines MoE-Modells liegen je Schicht und Experte einzeln ladbar; ein Pager hält sie nach einer
  RAM- und einer Kartengrenze vor. Bauarten des eigenen Python-Rechenwegs: Qwen3.5/3.6-MoE und, seit 0.2.1, dichtes Qwen3.5/3.8
  (etwa Qwen3.8-27B). Seit 0.2.2 ist **Qwen4** (`qwen4exp`, etwa Qwen4-35B-A3B) als Bauart eingetragen: Konverter, Zählung,
  Prüfung und Rückweg wie bei den übrigen, gerechnet nur über den Rechenweg ggml.
- **Rechenweg ggml (schneller Weg):** llama.cpp rechnet direkt auf den Gewichten aus den UDS7-Archiven – ohne GGUF-Datei auf der
  Platte. Dafür gibt es einen kleinen nativen Host (`nativ_ggml/uds7_ggml.cpp`, Fassung 19; dazu `uds7_medien.cpp` für die Medienmodelle) und einen Patchsatz für llama.cpp
  b13146 ([nativ_ggml/README.md](nativ_ggml/README.md)). Geräte `cuda[:N]`, `vulkan[:N]` und `cpu`; wie viele Expertenschichten
  im Arbeitsspeicher bleiben, wählt der Lader aus den Tensorgrößen und dem freien Kartenspeicher. Modelle aus einer BF16-Quelle
  (safetensors) rechnen seit 0.2.3 ebenfalls nativ über diesen Weg, ohne Vorlage-GGUF: den GGUF-Kopf bildet der Lader aus den
  Begleitdateien des Modells (`config.json`, Tokenizer, Chat-Vorlage), samt MTP-Schicht.
- **GGUF-Werkzeuge:** `gguf-export` schreibt die GGUF-Quelle eines konvertierten Modells bytegleich zurück (SHA-256 gegen das
  Manifest), `gguf-auszug` macht aus einer GGUF mit Bild- und MTP-Teil (etwa Qwen3.5 aus Ollama) eine reine Text-GGUF in der
  Benennung von llama.cpp, `logits-lauf` und `logits-vergleich` vergleichen die Logits der ersten Schritte zwischen Geräten oder
  gegen die GGUF-Datei (PASS nur bei Bitgleichheit, ohne freigegebene Toleranz).
- **Benchmark:** mehrachsige Messung (Datei, Laden, Lesezeit, Token/s, Speicher, Abweichung der Logits) mit Vergleich gegen ein
  Modell über die Ollama-Schnittstelle.

Modelle im UDS7-Format tragen den Zusatz `uds7` im Namen, etwa `qwen3.6-35b-a3b-bf16-uds7`.

## Vergleich mit Ollama und llama.cpp

Token/s auf der RTX 5060 Ti 16 GB, je Zelle zwei Läufe in beiden Reihenfolgen, Mittel aller 6 Antworten. Mehr ist besser.

| Modell | Karten | UDS7 0.5.0 | Ollama 0.40.25 | llama.cpp, Automatik | llama.cpp, von Hand | ninfer |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | eine | 98,42 / 99,89 | 58,09 / 58,31 | 70,05 / 70,01 | 78,71 / 78,38 | noch nicht gemessen |
| Qwen3.6-35B-A3B UD-Q3_K_S | eine | 107,01 / 106,98 | 90,83 / 91,17 | 98,00 / 99,42 | 104,00 / 103,92 | noch nicht gemessen |
| Qwen3.8-27B Q4_K_M | eine | 40,25 / 40,67 | 22,75 / 22,83 | 33,48 / 33,34 | 37,65 / 37,48 | noch nicht gemessen |
| Qwen3.6-35B-A3B BF16 | eine | 28,90 / 29,37 | 23,40 / 23,27 | 23,85 / 24,03 | 25,05 / 25,03 | noch nicht gemessen |
| Qwen4-35B-A3B Q4_K_M | zwei | 115,74 / 116,70 | 73,45 / 73,29 | 98,17 / 98,57 | nicht gemessen | noch nicht gemessen |
| Qwen3.6-35B-A3B UD-Q3_K_S | zwei | 106,32 / 107,00 | 98,89 / 99,71 | 98,33 / 99,65 | nicht gemessen | noch nicht gemessen |
| Qwen3.8-27B Q4_K_M | zwei | 51,11 / 52,23 | 50,56 / 51,48 | 51,35 / 51,32 | nicht gemessen | noch nicht gemessen |
| Qwen3.6-35B-A3B BF16 | zwei | 29,26 / 29,49 | 24,95 / 24,94 | 25,18 / 25,42 | nicht gemessen | noch nicht gemessen |

**Auf einer Karte war UDS7 bei allen vier Modellen am schnellsten**, auch gegen von Hand eingestelltes llama.cpp. Am kleinsten ist der Abstand
bei UD-Q3_K_S mit rund 3 %. **Auf zwei Karten** lag UDS7 bei drei Modellen vorn, Qwen3.8 ist gegen llama.cpp ein Gleichstand.

- **UDiSCo-Fassung:** UDS7-Werte gemessen mit UDiSCo 1.46.6 am 26.12.2026; Neumessung mit der aktuellen Fassung folgt.
- **Nicht dieselbe Sitzung:** UDS7 und Ollama wurden am 26.12.2026 gemessen (Werte wie oben), llama.cpp am 28.12.2026 auf demselben Rechner.
- **llama.cpp:** unveränderter `llama-server` b13146 mit derselben GGUF-Datei, denselben Fragen und Einstellungen (Temperatur 0, höchstens
  128 Token, Kontext 4096).
- **Automatik:** llama.cpp verteilt das Modell selbst. Angegeben ist je Modell der schnellere Weg. Qwen4 war ohne MTP schneller (mit MTP
  56,07 / 57,18, zwei Karten 74,73 / 71,70), Qwen3.8 mit MTP und 4 Token (ohne MTP 15,73 / 15,97, zwei Karten 24,82 / 24,81).
- **Von Hand:** bei allen `--fit-target 256`, dazu Qwen4 mit MTP, 1 Token und `-t 14`, UD-Q3_K_S und BF16 mit `-t 14`, Qwen3.8 mit MTP und
  3 Token. Probiert wurden nur wenige Einstellungen; andere können schneller sein. Auf zwei Karten lief nur die Automatik.
- **BF16:** Die GGUF-Datei enthält keinen MTP-Teil, llama.cpp und Ollama rechnen deshalb ohne Spekulation, UDS7 mit. Ohne MTP erreicht UDS7
  24,59 / 24,46 Token/s: etwas mehr als llama.cpp mit Automatik, etwas weniger als von Hand eingestellt.
- **ninfer:** noch nicht gemessen; es läuft nur unter Linux.
- **Qualität:** Die drei Antworten je Modell waren bei UDS7, Ollama und llama.cpp gleichwertig, die Rechenaufgabe überall richtig. Das ist nur
  eine Stichprobe.

## Versionsvergleich

Alle Fassungen seit 0.2.2, Token/s mit den jeweiligen Vorgaben auf Karte 0 (RTX 5060 Ti 16 GB, PCIe 5.0 ×8). Je Zelle zwei
Werte aus den beiden Reihenfolgen gegen Ollama, Mittel aller 6 Antworten. Mehr ist besser.

| Fassung | Gemessen | Qwen4-35B-A3B Q4_K_M | Qwen3.6-35B-A3B Q3_K_S | Qwen3.8-27B Q4_K_M | Qwen3.6-35B-A3B BF16 |
|---|---|---:|---:|---:|---:|
| 0.2.2 | 12.12.2026 | 68,42 / 69,06 | 97,96 / 98,34 | – | – |
| 0.2.3 | 12.12.2026 | 92,63 / 92,13 | 101,14 / 100,79 | 38,59 / 38,54 | 27,43 / 27,53 |
| 0.2.4 | 14.12.2026 | 82,77 / 83,10 | 103,93 / 102,66 | 37,24 / 37,17 | 23,28 / 23,51 |
| 0.3.0 | 19.12.2026 | 96,68 / 98,00 | 106,35 / 104,83 | 40,53 / 40,42 | 27,79 / 28,81 |
| 0.4.0 | 24.12.2026 | 95,27 / 93,29 | 105,93 / 105,13 | 40,55 / 40,61 | 27,90 / 28,36 |
| 0.4.0 | 26.12.2026 | 100,41 / 99,66 | 106,95 / 107,12 | 40,61 / 40,63 | 29,54 / 29,25 |
| 0.5.0 | 26.12.2026 | 98,42 / 99,89 | 107,01 / 106,98 | 40,25 / 40,67 | 28,90 / 29,37 |
| **0.5.0 gegen 0.4.0** | 26.12.2026 | **−0,9 %** | **±0,0 %** | **−0,4 %** | **−0,9 %** |

**Auf einer Karte ist 0.5.0 nicht schneller als 0.4.0.** Beide liefen am 26.12.2026 im Wechsel, die Unterschiede liegen in der Streuung.
Neu schnell ist 0.5.0 mit zwei Karten, siehe [Zwei Grafikkarten](#zwei-grafikkarten).

Die Reihen entstanden an verschiedenen Tagen: 0.2.4 und 0.3.0 liefen neben anderer Last, 0.2.2 zählt das Ende-Token nicht mit.
Kleine Unterschiede sagen deshalb wenig aus. Die Vergleiche gegen Ollama stehen unter [Geschwindigkeit](#geschwindigkeit) und
[Belegte Messwerte](#belegte-messwerte).

## Mit Einlesen der Frage

Token/s über die ganze Wartezeit, also erzeugte Token durch die Zeit für Einlesen und Schreiben. Gleiche Läufe wie in den übrigen Tabellen vom
26.12.2026, kurze Fragen. Diese Abgrenzung ist auf beiden Seiten gleich.

| Modell | Karten | UDS7 Token/s | Ollama Token/s | Vorsprung |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | eine | 88,44 / 89,78 | 49,55 / 49,71 | +78,5 % / +80,6 % |
| Qwen4-35B-A3B Q4_K_M mit Ringpuffer | eine | 65,72 / 69,72 | 49,66 / 49,89 | +32,3 % / +39,7 % |
| Qwen3.6-35B-A3B UD-Q3_K_S | eine | 101,44 / 101,42 | 79,31 / 80,92 | +27,9 % / +25,3 % |
| Qwen3.8-27B Q4_K_M | eine | 38,15 / 38,53 | 20,51 / 20,71 | +86,1 % / +86,0 % |
| Qwen3.6-35B-A3B BF16 | eine | 25,52 / 25,80 | 20,60 / 20,61 | +23,8 % / +25,2 % |
| Qwen3.6-35B-A3B BF16 ohne MTP | eine | 22,11 / 22,00 | 20,38 / 20,65 | +8,5 % / +6,6 % |
| Qwen4-35B-A3B Q4_K_M | zwei | 106,42 / 107,37 | 62,60 / 63,73 | +70,0 % / +68,5 % |
| Qwen3.6-35B-A3B UD-Q3_K_S | zwei | 100,00 / 101,26 | 85,48 / 88,19 | +17,0 % / +14,8 % |
| Qwen3.8-27B Q4_K_M | zwei | 48,62 / 49,91 | 44,62 / 46,24 | +9,0 % / +7,9 % |
| Qwen3.6-35B-A3B BF16 | zwei | 25,82 / 25,88 | 22,07 / 22,25 | +17,0 % / +16,3 % |

Gemessen wurde Ollama hier jeweils direkt nach dem Lader.

## Zwei Grafikkarten

Mit `--geraet cuda` verteilt der Lader ein Modell auf alle sichtbaren Karten. Beim ersten Start misst er kurz die besten Aufteilungen und merkt
sich die Wahl. Gemessen am 26.12.2026 auf zwei RTX 5060 Ti 16 GB (PCIe 5.0 ×8 und PCIe 4.0 ×4), beide Reihenfolgen, Mittel aller 6 Antworten:

| Modell, zwei Karten | UDS7 Token/s | Ollama Token/s | Vorsprung | eine Karte, UDS7 |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | 115,74 / 116,70 | 73,45 / 73,29 | +57,6 % / +59,2 % | 98,42 / 99,89 |
| Qwen3.6-35B-A3B UD-Q3_K_S | 106,32 / 107,00 | 98,89 / 99,71 | +7,5 % / +7,3 % | 107,01 / 106,98 |
| Qwen3.8-27B Q4_K_M | 51,11 / 52,23 | 50,56 / 51,48 | +1,1 % / +1,5 % | 40,25 / 40,67 |
| Qwen3.6-35B-A3B BF16 | 29,26 / 29,49 | 24,95 / 24,94 | +17,3 % / +18,3 % | 28,90 / 29,37 |

Qwen3.8 lief mit dem endgültigen Bau dieser Fassung, die übrigen mit dem Bau vor den zwei Entwurfslängen, die sie nicht nutzen.

Eine zweite Karte lohnt sich, wenn das Modell nicht ganz auf eine passt und kein Teil mehr auf der CPU bleibt: Qwen4 und Qwen3.8.
Qwen3.6 UD-Q3_K_S passt schon auf eine Karte, BF16 passt auch auf zwei nicht. Beide gewinnen fast nichts.

**Qwen3.8 auf zwei Karten liegt nur knapp vor Ollama, und nicht bei jeder Frage.** In der Tabelle oben stehen zwei Schreibfragen und eine
Rechenaufgabe: Beim Code war der Lader gut 22 % schneller, bei der Erklärfrage 5 bis 6 % langsamer. Ein größerer Satz mit 40 Fragen, je zweimal, ergibt:

| Qwen3.8-27B, zwei Karten, Token/s | UDS7 0.5.0 | UDS7 mit festen 3 Token | Ollama 0.40.25 |
|---|---:|---:|---:|
| alle 40 Fragen | 51,33 | 50,71 | 49,61 |
| Text (30) | 47,64 | 48,30 | 46,32 |
| Code und Rechnen (10) | 76,81 | 63,90 | 69,47 |

Der Lader war bei 30 der 40 Fragen schneller, bei 10 langsamer. Liegt Qwen3.8 ganz auf den Karten, rät er je Schritt 4 Token voraus und nach
drei vollen Treffern 7. Das hilft bei Code und kostet bei Text etwas Tempo. Mit `--tempo ggml_mtp_n=3` bleibt es bei 3 Token.

Weitere Messung mit Qwen4-35B-A3B Q4_K_M, je drei Läufe im Wechsel:

| Messgröße | 0.4.0, eine Karte | 0.5.0, zwei Karten | Änderung (Median) |
|---|---:|---:|---:|
| Prompt mit 3.429 Token, s | 4,84 / 4,46 / 4,47 | 1,03 / 1,03 / 1,03 | **4,3× schneller** |
| Laden, s | 13,6 / 13,2 / 13,1 | 14,7 / 14,4 / 14,4 | **9,3 % länger** |

Der allererste Start mit zwei Karten brauchte wegen der Probemessungen einmalig 73,6 s. Drei oder ungleiche Karten und Linux mit mehreren Karten
sind **UNVERIFIED**.

## Weniger Arbeitsspeicher für Qwen4

Der optionale Ringpuffer für MoE-Experten verwendet das Archiv als Speicherabbild.
Mit `ggml_moe_cache=frei` und `ggml_moe_quelle=ring` gelten für das Vorwärmen
512 Token und für die Cache-Reserve 1024 MiB, sofern diese Werte nicht eigens
gesetzt sind. Explizite Werte einschließlich 0 bleiben erhalten.

Am 15.12.2026 lief Qwen4-35B-A3B Q4_K_M unter Windows auf einer RTX 5060 Ti mit
16 GB. Drei Läufe mit diesen Einstellungen ergaben 82,92, 80,84 und 79,62 Token/s
(jeweils erzeugte Token geteilt durch Erzeugungszeit). Der Arbeitssatz erreichte
2.413 bis 2.416 MiB, die private Speicherbelegung bis zu 19.584 MiB. Diese Größen
sind getrennt zu betrachten. Das Laden einschließlich Vorwärmen dauerte 15,4 bis
17,0 Sekunden. Die Messung verwendete sechs gebundene CPU-Kerne, MTP mit einem
Entwurfstoken, Kontext 4096 und sechs Antworten mit bis zu 128 Token je Lauf.

Am 17.12.2026 wurden die Ringvorgaben einmal automatisch und einmal explizit gewählt,
jeweils in drei Läufen: automatisch 76,73–82,88 Token/s, explizit 78,61–82,66 Token/s, der
Release-Kandidat 0.2.5rc1 77,99–81,26 Token/s, Arbeitssatz jeweils 2413–2414 MiB. Am 24.12.2026
lief der Ringpuffer direkt gegen Ollama (siehe [Tabelle](#geschwindigkeit)): 88,25 / 87,26 gegen
56,66 / 55,65 Token/s bei einem Arbeitssatz von 2425 / 2425 MiB gegen 9877 / 9878 MiB,
am 26.12.2026 mit 0.5.0 84,28 / 90,33 gegen 58,40 / 58,81 Token/s.
Ohne Ringpuffer ist der Lader schneller (95,27 / 93,29 Token/s), braucht aber 23107 / 23107 MiB.
Beim Vergleich der Reihe vom 15.12.2026 mit der Vorversion stimmten vier von sechs Texten überein.

## Bild, Video und Audio

Neben Sprachmodellen legt der Konverter Bild-, Video- und Audiomodelle verlustfrei in UDS7 ab. Die Familien stehen in
`bauarten.medien.FAMILIEN`: `sd1_ldm`, `vae_kl`, `vae_wan`, `clip_text`, `clip_vision`, `qwen_image`, `birefnet`, `phonon`,
`oobleck_vae` und `whisper`. `uds7modell medien-info <ordner>` nennt Familie, Art, Komponenten mit Tensoren und Bytes sowie die
Zählung; `uds7modell medien-info --bauarten` listet die Familien.

- **Konvertieren:** am 13.12.2026 wurden 11 Quellen konvertiert, alle bitgleich zurückgelesen, alle Prüfakten bestanden:
  Z-Image-Turbo-VAE und FLUX.2-klein-4B-VAE (`vae_kl`), Qwen-Image-2.1-VAE (`vae_wan`), CLIP-L (`clip_text`), BiRefNet
  (`birefnet`), mmproj-F16 von Qwen3.6 (`clip_vision`), Qwen-Image-2.1 Q8_0 (`qwen_image`), phonon-40m-de als Ordner und als
  Q8-GGUF (`phonon`), ACE-Step-1.5-VAE (`oobleck_vae`) und Whisper large-v3-turbo (`whisper`).
- **Eigener Rechenweg:** sechs Familien rechnen direkt aus UDS7 über den Host `uds7_ggml`, ohne whisper.cpp, stable-diffusion.cpp
  oder ComfyUI. Geladen werden nur die Tensoren der gebrauchten Komponente.

  | Familie | Modell | Weg |
  |---|---|---|
  | `vae_kl` | Z-Image-Turbo-VAE, FLUX.2-klein-VAE | Dekodierer, Latente → Bild |
  | `vae_wan` | Qwen-Image-2.1-VAE | Dekodierer mit kausaler 3D-Faltung, Latente → Bildfolge |
  | `clip_text` | CLIP-L | Textkodierer, Token → letzte Schicht |
  | `clip_vision` | Qwen3.6-mmproj | Bildkodierer mit Projektor, Bildfelder → Merkmale |
  | `oobleck_vae` | ACE-Step-1.5-VAE | Dekodierer, Latente → Audio |
  | `whisper` | Whisper large-v3-turbo | Kodierer, Dekodierer, gierige Folge |

- **Gleichheit auf der CPU** (19.12. und 13.12.2026, gegen diffusers bzw. transformers in float32 aus demselben UDS7-Zustand; „rel“ =
  größter Betragsabstand / größter Betrag der Referenz):
  - Bild-VAE rel 4,1e-6 bis 1,2e-5.
  - Qwen-Image-VAE 3,0e-5 bis 4,3e-5.
  - CLIP-L 5,6e-7.
  - mmproj 6,1e-6.
  - ACE-Step-VAE 7,3e-6.
  - Whisper: Kodierer 1,6e-4, Logits 1,9e-5, gierige Folge gleich.

  Jede Familie hat einen absichtlich falschen Graphen als Negativfall; er liegt jedes Mal weit außerhalb der Toleranz.
- **Karte (CUDA), Messung 20.12.2026 auf einer RTX 5060 Ti 16 GB:** Alle sechs Familien rechnen auf der Karte, jeder Negativfall
  wird erkannt.

  ggml-cuda legt Faltungseingaben als F16 ab und rechnet F32-Matrizen mit TF32. Auf der Karte gilt deshalb eine eigene Regel:
  - Bezug ist torch mit TF32 auf derselben Karte.
  - Die Grenze liegt bei rel ≤ 5e-3.
  - Bei Whisper müssen argmax gleich sein und die Logits rel ≤ 5e-3 erreichen.
  - Eine Probe ist auch dann PASS, wenn beides gilt:
    - Sie weicht gegen torch float32 höchstens so weit ab wie torch mit TF32.
    - Sie weicht gegen torch float32 höchstens um 5e-3 ab.

  In diesem Fall ist der Bezug ungenauer als der eigene Weg.

  Auf der CPU bleibt es bei 1e-4 (Whisper 1e-3) gegen float32. Zeiten sind der Median je Lauf in Sekunden nach einem Aufwärmlauf.
  Der Faktor gibt an, wievielmal so schnell der eigene Weg ist.

  | Modell, Eingabe | rel gegen torch TF32 | Urteil | eigener Weg | torch TF32 | torch float32 | torch CPU | VRAM eigener Weg / torch TF32 |
  |---|---|---|---:|---:|---:|---:|---|
  | Whisper large-v3-turbo, 30 s | Logits 1,0e-3, argmax 4/4 | PASS | 0,196 | 0,154 | 0,235 | 3,90 | 3581 (f16: 2081) / 3855 MiB |
  | Z-Image-Turbo-VAE → 512² | 1,6e-3 | PASS | 0,190 | 0,169 | 0,273 | 3,95 | 1367 / 2569 MiB |
  | Z-Image-Turbo-VAE → 1024² | 3,3e-3 | PASS | 0,802 | 0,731 | 1,137 | – | 4247 / 8415 MiB |
  | FLUX.2-klein-VAE → 512² | 1,7e-3 | PASS | 0,189 | 0,168 | 0,273 | – | 1367 / 2569 MiB |
  | CLIP-L, 77 Token | 3,5e-4 | PASS | 0,0018 | 0,0048 | 0,0055 | 0,0345 | 683 / 695 MiB |
  | Qwen3.6-mmproj, 16×16 Felder | 2,4e-3 | PASS | 0,091 | 0,081 | 0,116 | 1,82 | 2017 / 2075 MiB |
  | Qwen3.6-mmproj, 32×32 Felder | 7,0e-3 | PASS¹ | 0,619 | 0,631 | 0,766 | – | 3073 / 2469 MiB |
  | Qwen-Image-VAE → 512² | 3,4e-3 | PASS | 0,372 | 0,353 | 1,271 | 8,00 | 2405 / 4997 MiB |
  | Qwen-Image-VAE → 1024² | kein Bezug | – | 1,621 | – | – | – | 6008 MiB / torch über 14,5 GB |
  | ACE-Step-1.5-VAE, 256 Latente | 2,5e-3 | PASS | 0,279 | 0,206 | 0,295 | 4,12 | 3259 / 3605 MiB |

  Ergebnis der Messung:
  - **Tempo:** Der eigene Weg ist 1,06- bis 3,4-mal so schnell wie torch in float32 und 15- bis 21-mal so schnell wie torch auf
    der CPU. Gegenüber torch mit TF32 liegt er bei 0,74 bis 0,95. Ausnahme ist CLIP-L mit 2,7.
  - **Speicher:** Der eigene Weg braucht meist weniger VRAM als torch.
  - ¹ **mmproj bei 32×32 Feldern:** Der TF32-Bezug liegt selbst rel 6,2e-3 vom float32-Ergebnis entfernt. Der eigene Weg liegt mit
    4,5e-3 näher daran. Nach der Regel ist eine Probe deshalb auch dann PASS, wenn beides gilt:
    - Sie weicht gegen torch float32 höchstens so weit ab wie torch mit TF32.
    - Sie weicht gegen torch float32 höchstens um 5e-3 ab.
  - **Qwen-Image-VAE bei 1024²:** torch passt nicht in 16 GB.
  - **ACE-Step-VAE:** Die Karte rechnet die transponierte Faltung als Matrixmultiplikation. Das ist 7,3-mal so schnell wie mit
    `conv_transpose_1d` von ggml-cuda (2,029 s).
- **Video:** `vae_wan` dekodiert Bildfolgen. Belegt ist das an kleinen Modellen mit Zeitkern 3 gegen `AutoencoderKLWan`, rel 2,1e-6.
  Ein echtes Wan-Videomodell wurde nicht gemessen.
- **Offen:** Qwen-Image-VAE 1024² nach der Karten-Regel, Linux auf eigener Hardware und die VAE-Kodierer. Ebenfalls
  offen sind Tokenizer und Pooling von CLIP, Bildvorverarbeitung, Zeitmarken und Strahlsuche bei Whisper. `phonon`, `birefnet`,
  `qwen_image` und `sd1_ldm` haben keinen eigenen Rechenweg.

## Systemanforderungen

- **UDiSCo-Werkzeug** von [threadcore.de/udisco](https://threadcore.de/udisco/). Es liefert die native Bibliothek
  `udisco_uds7.dll` (Windows) bzw. `libudisco_uds7.so` (Linux). UDS7 wird ausschließlich über diese Bibliothek gelesen und
  geschrieben; dieses Repository enthält keine UDiSCo-Quellen und keinen eigenen UDS7-Leser.
  **Mindestfassung: UDiSCo-Werkzeug 1.29.0** (UDS7 mit dem Profil Lesezeit und Exponentenfenster). Geprüft mit der
  Fassung **1.46.6** (siehe [docs/STATUS-UND-RELEASES.md](docs/STATUS-UND-RELEASES.md)).
  Gesucht wird die Bibliothek in dieser Reihenfolge: `--bibliothek PFAD` bzw. Umgebung `UDISCO_LIB`, dann die Orte des
  Werkzeug-Setups (Windows `%LOCALAPPDATA%\udisco\uds7`, `%ProgramFiles%\UDiSCo\uds7`; Linux `~/udisco-uds7`,
  `~/.local/share/udisco/uds7`, `/opt/udisco/uds7`) und jeder Ordner im `PATH` mit `udisco-uds7`.
- **Python** ab 3.11, **numpy** ab 1.26, optional **torch** ab 2.4 für den PyTorch-Rechenweg und die darauf aufbauenden Tests (`pip install ".[torch]"`). Der native ggml-Pfad, der Konverter und die Prüfung kommen ohne PyTorch aus.
- Für Antworten: **tokenizers** und **jinja2** (Extra `chat`); für Speicherzahlen im Benchmark **psutil** (Extra `messen`).
- **Rechenweg ggml (optional):** llama.cpp b13146 mit dem Patchsatz dieses Repositorys, der Host `uds7_ggml` und die Bibliothek
  `uds7_spec` für MTP-Spekulation. Alles zusammen gibt es fertig gebaut als Anhang des Releases, je ein Archiv für Windows und Linux
  (Prüfsummen in `SHA256SUMS`): entpacken und `UDS7_GGML_LLAMA` auf den Ordner setzen. Zusätzlich nötig sind
  - **Windows:** das [Microsoft Visual C++ Redistributable (x64)](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist);
    für NVIDIA-Karten außerdem die CUDA-Laufzeit. Sie liegt nicht bei: `cudart-llama-bin-win-cuda-13.5-x64.zip` aus dem
    [llama.cpp-Release b13146](https://github.com/ggml-org/llama.cpp/releases/tag/b13146) in denselben Ordner entpacken.
  - **Linux:** das Systempaket `libgomp1` und **glibc ab 2.38** (Ausgabe von `ldd --version`) mit libstdc++ ab GCC 13.2; auf älteren Systemen selbst bauen.
    Das Archiv heißt `…-linux-x86_64-cpu` und rechnet **nur auf der CPU**, ein Kartenweg ist nicht enthalten.

  Die CUDA-Bibliothek enthält Code für GeForce RTX 20, 30, 40 und 50. **Gemessen ist nur RTX 50**, die übrigen Reihen sind ungetestet.
  Ohne `uds7_spec` warnt der Lader und erreicht die Tempowerte von Qwen4, Qwen3.8 und
  Qwen3.6 BF16 (mit MTP) nicht. Bau in
  [nativ_ggml/README.md](nativ_ggml/README.md) für alle, die selbst bauen. Gemessen unter Windows mit einer NVIDIA-Karte und CUDA; die CPU ist mit einem
  kleinen Modell geprüft (Ordner von llama.cpp ohne Karten-Backend); Vulkan auf einer Karte und Linux sind nicht ausgeführt
  (UNVERIFIED).

Die Kartenwege des eigenen Python-Rechenwegs (`--tempo kartenweg=cuda`, `experten_rechnen`, `dicht_rechnen`, `dicht_als`,
`experten_tabelle`) brauchen zusätzlich die Kartenbibliothek `udisco_karte`. Sie ist im veröffentlichten Werkzeug 1.46.6 **nicht**
enthalten; ohne sie melden diese Wege den Grund und der Rest arbeitet auf der CPU bzw. über den Rechenweg ggml.

## Installation

```text
git clone https://github.com/mathiasprhinkel-svg/uds7-model-loader
cd uds7-model-loader
python -m venv .venv
.venv\Scripts\python -m pip install .[chat,messen]        (Linux: .venv/bin/python -m pip install .[chat,messen])
.venv\Scripts\uds7modell bibliothek                       (prüft, ob die UDiSCo-Bibliothek gefunden wird)
```

## Schnellstart

```text
uds7modell konvertieren <bf16-quelle> <ziel>/qwen3.6-35b-a3b-bf16-uds7
uds7modell pruefen <ziel>/qwen3.6-35b-a3b-bf16-uds7 --quelle <bf16-quelle>
uds7modell antworten <ziel>/qwen3.6-35b-a3b-bf16-uds7 --prompt "Hallo"
uds7modell konvertieren <q3_k_s.gguf> <ziel>/qwen3.6-35b-a3b-q3_k_s-uds7 --quantisiert
uds7modell antworten <ziel>/qwen3.6-35b-a3b-q3_k_s-uds7 --prompt "Hallo" --geraet cuda:0 --tempo rechenweg=ggml
uds7modell gguf-export <ziel>/qwen3.6-35b-a3b-q3_k_s-uds7 <ordner>/qwen3.6-35b-a3b-q3_k_s.gguf
uds7modell logits-lauf <modell> <ordner>/cpu --geraet cpu
uds7modell logits-vergleich <ordner>/cpu <ordner>/vulkan
```

Für den Rechenweg ggml zeigen die Umgebungsvariablen `UDS7_GGML_HOST` (Pfad der gebauten `uds7_ggml.dll`) und `UDS7_GGML_LLAMA`
(Ordner der gebauten llama.cpp-Bibliotheken) auf die Bauergebnisse. `uds7_spec` liegt neben `uds7_ggml`, sonst nennt
`UDS7_GGML_SPEC` den Pfad. Alle Befehle und Optionen: [docs/FUNKTIONEN.md](docs/FUNKTIONEN.md)
und `uds7modell <befehl> --help`.

## Vorkonvertierte Modelle

Bereits nach UDS7 konvertierte Modelle liegen als Vorabversionen (Pre-Release) in diesem Repository. Jede Datei ist kleiner als 2 GiB.
Zu jedem Modell gehören `SHA256SUMS`, `MANIFEST.json` (Herkunft, Zählung, Ergebnis der Konvertierung) sowie `LICENSE` und
`NOTICE` der Basis. Die Gewichte sind verlustfrei übernommen, jeder Tensor ist bitgleich zur Quelle.

| Modell | Basis und Lizenz | Release |
|---|---|---|
| Qwen3.6-35B-A3B, GGUF UD-Q3_K_S (Unsloth), 44 Dateien, 15.162.712.013 B, dazu seit 12.12.2026 der GGUF-Kopf `ggml-kopf.uds7` (4.422.822 B; 49 Assets) | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0 | [model-qwen3.6-35b-a3b-q3ks-uds7](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.6-35b-a3b-q3ks-uds7) |
| Qwen3.6-35B-A3B, BF16, 49 Dateien, 47.727.463.453 B | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0 | [model-qwen3.6-35b-a3b-bf16-uds7](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.6-35b-a3b-bf16-uds7) |
| Qwen4-35B-A3B, GGUF Q4_K_M (Ollama `qwen4:35b-a3b`), 134 Dateien, 35.978.851.101 B, nur Rechenweg ggml | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache-2.0 | [model-qwen4-35b-a3b-q4km-uds7](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen4-35b-a3b-q4km-uds7) |
| Qwen3.8-27B (dicht), GGUF Q4_K_M (Ollama `qwen3.8:27b`), 18 Dateien, 16.539.542.866 B | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache-2.0 | [model-qwen3.8-27b-q4km-uds7](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.8-27b-q4km-uds7) |

Alle Assets eines Releases in einen Ordner laden (etwa `gh release download <tag> -R mathiasprhinkel-svg/uds7-model-loader -D <ordner>`),
mit `uds7modell pruefen <ordner>` prüfen und wie oben unter „Schnellstart“ laden.

## Belegte Messwerte

Alle Zahlen stammen aus Messläufen im Dezember 2026 auf einem Windows-Rechner mit einer NVIDIA GeForce RTX 5060 Ti (16 GB);
Vergleichsmodell über Ollama Qwen3.6-35B-A3B in Q3_K_S, bei Qwen4 `qwen4:35b-a3b` in Q4_K_M, bei Qwen3.8 `qwen3.8:27b` in Q4_K_M,
bei BF16 eine aus dem UDS7-Modell geschriebene BF16-GGUF derselben Gewichte. Es sind Einzelmessungen auf dieser Hardware, keine
Zusagen für andere Systeme. Werte bis 0.2.2 zählen beim Lader das Ende-Token nicht mit (Ollama schon), Werte ab 0.2.3 auf beiden
Seiten.

| Messung | Ergebnis |
|---|---|
| 0.5.0: Rechenweg ggml mit den Vorgaben, A/B gegen Ollama 0.40.25 in beiden Reihenfolgen auf Karte 0 am 26.12.2026, Energiedrosselung auf beiden Seiten aus | Qwen4-35B-A3B Q4_K_M 98,42 / 99,89 gegen 58,09 / 58,31 Token/s; Qwen4-35B-A3B Q4_K_M mit Ringpuffer 84,28 / 90,33 gegen 58,40 / 58,81 Token/s; Qwen3.6-35B-A3B UD-Q3_K_S 107,01 / 106,98 gegen 90,83 / 91,17 Token/s; Qwen3.8-27B Q4_K_M 40,25 / 40,67 gegen 22,75 / 22,83 Token/s; Qwen3.6-35B-A3B BF16 28,90 / 29,37 gegen 23,40 / 23,27 Token/s; Qwen3.6-35B-A3B BF16 ohne MTP 24,59 / 24,46 gegen 23,19 / 23,26 Token/s |
| 0.5.0: dasselbe auf zwei Karten (`--geraet cuda`) | Qwen4-35B-A3B Q4_K_M 115,74 / 116,70 gegen 73,45 / 73,29 Token/s; Qwen3.6-35B-A3B UD-Q3_K_S 106,32 / 107,00 gegen 98,89 / 99,71 Token/s; Qwen3.8-27B Q4_K_M 51,11 / 52,23 gegen 50,56 / 51,48 Token/s; Qwen3.6-35B-A3B BF16 29,26 / 29,49 gegen 24,95 / 24,94 Token/s |
| 0.4.0: Rechenweg ggml mit den Vorgaben (Host Fassung 19 mit `uds7_spec`), A/B gegen Ollama 0.40.25 in beiden Reihenfolgen auf Karte 0 am 24.12.2026, die andere Karte war frei, Ende-Token beidseitig gezählt | Qwen4-35B-A3B Q4_K_M 95,27 gegen 46,47 und 93,29 gegen 56,49 Token/s, mit Ringpuffer 88,25 gegen 56,66 und 87,26 gegen 55,65; Qwen3.6-35B-A3B UD-Q3_K_S 105,93 gegen 88,99 und 105,13 gegen 89,50; Qwen3.8-27B Q4_K_M 40,55 gegen 22,39 und 40,61 gegen 22,49; Qwen3.6-35B-A3B BF16 27,90 gegen 22,74 und 28,36 gegen 22,54 |
| 0.4.0: Qwen3.6-35B-A3B BF16 Weg gegen Weg (`ggml_mtp=aus`), sonst wie oben | 23,59 gegen 22,80 und 23,73 gegen 22,58 Token/s (103,5 % / 105,1 %) |
| 0.3.0: Rechenweg ggml mit den Vorgaben (Host Fassung 19 mit `uds7_spec`), A/B gegen Ollama 0.40.23 in beiden Reihenfolgen auf Karte 0 am 19.12.2026, unter Fremdlast (auf der anderen Karte lief ein eigener Lauf), Ende-Token beidseitig gezählt | Qwen4-35B-A3B Q4_K_M 96,68 gegen 54,30 und 98,00 gegen 54,08 Token/s, mit Ringpuffer 85,92 gegen 44,85 und 86,72 gegen 54,39; Qwen3.6-35B-A3B UD-Q3_K_S 106,35 gegen 90,70 und 104,83 gegen 90,01; Qwen3.8-27B Q4_K_M 40,53 gegen 21,73 und 40,42 gegen 21,87; Qwen3.6-35B-A3B BF16 27,79 gegen 21,93 und 28,81 gegen 22,45 |
| 0.3.0: Qwen3.6-35B-A3B BF16 Weg gegen Weg (`ggml_mtp=aus`), sonst wie oben | 23,51 gegen 22,44 und 23,66 gegen 22,50 Token/s (104,8 % / 105,1 %) |
| 0.2.4: Rechenweg ggml mit den Vorgaben, A/B gegen Ollama 0.40.21 in beiden Reihenfolgen auf Karte 0 am 14.12.2026, unter Fremdlast (ein anderer Lauf belegte 6,58–7,46 von 18 Kernen), Ende-Token beidseitig gezählt | Qwen3.6-35B-A3B UD-Q3_K_S 103,93 gegen 83,87 und 102,66 gegen 84,00 Token/s; Qwen4-35B-A3B Q4_K_M 82,77 gegen 49,20 und 83,10 gegen 49,68; Qwen3.8-27B Q4_K_M 37,24 gegen 19,97 und 37,17 gegen 20,26; Qwen3.6-35B-A3B BF16 23,28 gegen 19,83 und 23,51 gegen 19,66 |
| 0.2.4: Qwen3.6-35B-A3B BF16 Weg gegen Weg (`ggml_mtp=aus`), sonst wie oben | 18,86 gegen 19,25 und 18,95 gegen 19,61 Token/s (98,0 % / 96,6 %, langsamer als Ollama) |
| 0.2.3: Rechenweg ggml mit den Vorgaben, A/B gegen Ollama 0.40.21 in beiden Reihenfolgen auf Karte 0, Mittel aller 6 Antworten, Ende-Token beidseitig gezählt | Qwen3.6-35B-A3B UD-Q3_K_S 101,14 gegen 84,75 und 100,79 gegen 85,78 Token/s; Qwen4-35B-A3B Q4_K_M (MTP n 1) 92,63 gegen 52,25 und 92,13 gegen 53,27; Qwen3.8-27B Q4_K_M (MTP n 3) 38,59 gegen 21,15 und 38,54 gegen 21,15; Qwen3.6-35B-A3B BF16 (MTP n 3) 27,43 gegen 21,95 und 27,53 gegen 22,17 |
| 0.2.3: Qwen3.6-35B-A3B BF16 Weg gegen Weg (`ggml_mtp=aus`), sonst wie oben | Karte 0 22,74 gegen 22,50 und 22,07 gegen 21,88 Token/s; Karte 1 22,64 gegen 21,70 und 22,34 gegen 21,51 |
| 0.2.3: Qwen3.6-35B-A3B BF16 mit den Vorgaben auf Karte 1 (PCIe 4.0 ×4) | 27,52 gegen 21,93 und 27,08 gegen 21,24 Token/s |
| Vollkonvertierung Qwen3.6-35B-A3B BF16 → UDS7 | 49 Archive, 47,73 GB; unabhängige Rundreise bitgleich; Logits über 21 Stellen bitgleich zur Rechnung aus der Quelle |
| Rechenweg ggml, Qwen3.6-35B-A3B UD-Q3_K_S aus UDS7 (llama.cpp b13146 mit Patchsatz, Teilung 128), A/B gegen Ollama in beiden Reihenfolgen, Mittel aller 6 Antworten | 97,34 gegen 87,82 Token/s (110,8 %) und 98,20 gegen 88,35 Token/s (111,1 %) |
| dieselbe Messung: Speicher und Laden | VRAM-Spitze 15.489/15.491 MiB gegen Ollama 15.374/15.375 MiB; Arbeitssatz-Spitze 2.827–2.831 MiB gegen llama-server 3.038 MiB; Laden 10,5–13,3 s gegen 7,0–7,9 s |
| Rechenweg ggml: Genauigkeit | alle 733 Tensoren (15.348.206.080 B) aus UDS7; Logits über 21 Stellen bitgleich zur Rechnung aus der GGUF-Datei (gleiche Platzierung) |
| eigener Python-Rechenweg auf denselben Q3-Blöcken (alle Experten fest auf der Karte) | 16,91 Token/s gegen Ollama 86,77 Token/s (19,5 %) |
| 0.2.2: Rechenweg ggml mit den Vorgaben, Qwen4-35B-A3B Q4_K_M aus dem Release-Anhang, A/B gegen Ollama `qwen4:35b-a3b` Q4_K_M (0.40.21) auf Karte 0, beide Reihenfolgen, Mittel aller 6 Antworten | Experten und `per_layer_token_embd` beim Laden kopiert (Vorgabe `ggml_abbild`): 68,42 gegen 50,29 Token/s (+36,1 %) und 69,06 gegen 50,50 (+36,8 %); nur Datei-Abbild bei leerem Dateicache: 51,49 gegen 50,12 (+2,7 %) und 50,61 gegen 50,29 (+0,6 %) |
| 0.2.2: Rechenweg ggml mit den Vorgaben, Qwen3.6-35B-A3B UD-Q3_K_S (GGUF-Kopf über `ggml_kopf`), A/B gegen Ollama in beiden Reihenfolgen auf Karte 0, Mittel aller 6 Antworten | 97,96 gegen 89,36 Token/s (+9,6 %) und 98,34 gegen 89,69 (+9,6 %) |
| Entwicklungsstand vor 0.2.0: Rechenweg ggml, Qwen4-35B-A3B Q4_K_M aus UDS7 (Experten von 13 Schichten im Arbeitsspeicher, Teilung 128), A/B gegen Ollama `qwen4:35b-a3b` Q4_K_M in beiden Reihenfolgen, Mittel aller 6 Antworten | 69,12 gegen 49,38 Token/s (140,0 %) und 69,81 gegen 49,63 Token/s (140,7 %) |
| Entwicklungsstand vor 0.2.0: Rechenweg ggml, Qwen3.6-35B-A3B BF16 aus UDS7 (safetensors-Quelle, Experten aller 40 Schichten im Arbeitsspeicher), ohne Vergleich über Ollama | 19,64 Token/s im Mittel aller 6 Antworten; Laden 55,5 s; Experten 64.424.509.440 B im Arbeitsspeicher |
| Teilarchive: Qwen4-35B-A3B Q4_K_M mit Vorgabegrenze neu konvertiert | 134 Dateien, größte 2.064.385.057 B; Prüfung gegen die Quelle bestanden; geteilt gegen ungeteilt gleich schnell (64,67 gegen 65,35 Token/s) bei gleichen Antworten, der Host legt die Teile als Ansichten ab statt sie zu kopieren |
| Rechenweg ggml auf der CPU, Qwen3.5-2B (dicht) aus UDS7 | Logits der ersten 32 Schritte zweier Prompts bitgleich zur Rechnung aus der GGUF-Datei über denselben Host, Token gleich; `gguf-export` schreibt die Quelle bytegleich zurück (SHA-256 gleich) |
| Konvertierung Qwen3.8-27B (dicht), GGUF Q4_K_M aus Ollama → UDS7 mit `--quantisiert` | 18 Dateien, 16.539.542.904 B, größte 1.048.292.196 B; Rundreise und `pruefen --quelle` bitgleich; `gguf-export` SHA-256 gleich der Quelle |
| Rechenweg ggml auf der CPU, Qwen3.8-27B aus UDS7 | Token und argmax der ersten 8 Schritte zweier Prompts gleich der Rechnung aus der GGUF-Datei; Logits nicht bitgleich (größte Abweichung 2,5 % des größten Logits), weil llama.cpp aus der Datei die Q4_K-Gewichte für die CPU umpackt (`CPU_REPACK`) |
| Konvertierung Qwen4-35B-A3B, GGUF Q4_K_M aus Ollama → UDS7 mit `--quantisiert` | 135 Dateien, 35.978.851.137 B, größte 2.064.385.057 B; Rundreise und `pruefen --quelle` bitgleich; `gguf-export` SHA-256 gleich der Quelle |
| Rechenweg ggml auf der CPU, Qwen4-35B-A3B aus UDS7 | Token und argmax der ersten 4 Schritte zweier Prompts gleich der Rechnung aus der GGUF-Datei; Logits nicht bitgleich (größte Abweichung 11,8 % des größten Logits), weil llama.cpp aus der Datei die Q4_K-Gewichte für die CPU umpackt (`CPU_REPACK`); zwei Läufe aus UDS7 bitgleich |

## Grenzen dieser Fassung

- **Schnell ist nur der Rechenweg ggml.** Der eigene Python-Rechenweg ist deutlich langsamer. BF16-Modelle rechnen seit 0.2.3
  nativ über den Rechenweg ggml; ihre Experten liegen auf 16 GB großteils im Arbeitsspeicher, der Vorsprung vor Ollama kommt dort
  aus der MTP-Spekulation (ohne Spekulation nur knapp vorn, siehe oben).
- **Linux:** Host aus dem Quellpaket unter Ubuntu in WSL gebaut. Die Tests ohne PyTorch
  ergaben 167 bestandene und 8 übersprungene Fälle. Modellbetrieb mit llama.cpp unter Linux bleibt **UNVERIFIED**.
  Das fertige Linux-Archiv von 0.5.0 rechnet nur auf der CPU: alle Bibliotheken laden, gerechnet wurde mit 3 der 14 CPU-Varianten.
  Das Vorausraten (`uds7_spec`, `llama-common`) und mehrere Karten sind unter Linux nicht gelaufen.
- Der Rechenweg ggml ist mit **CUDA** unter Windows gemessen; die CPU nur mit einem kleinen Modell geprüft; **Vulkan** auf einer Karte
  ist nicht ausgeführt.
- Bauarten des eigenen Python-Rechenwegs nur **Qwen3.5/3.6-MoE** und **dichtes Qwen3.5/3.8**; **Qwen4** (`qwen4exp`) rechnet nur
  über den Rechenweg ggml (ohne Host und llama.cpp nennt der Lader den Grund); Qwen3-MoE (`qwen3moe`) und Qwen2 rechnen
  seit 0.2.4 nur über den Rechenweg ggml (auf der CPU geprüft, auf der Karte nicht gemessen); andere Bauarten lehnt der Lader
  mit Grund ab. Über den Rechenweg ggml geprüft: Qwen3.6-35B-A3B, Qwen3.5-2B, Qwen3.8-27B und
  Qwen4-35B-A3B. Qwen3.5-Modelle aus Ollama (mit Bild- und MTP-Teil) zuerst mit `gguf-auszug` in die Benennung von llama.cpp bringen.
- Qwen3.8-27B (Q4_K) auf der CPU: Logits aus UDS7 und aus der GGUF-Datei nicht bitgleich (Token gleich), weil llama.cpp beim Laden
  aus der Datei die Q4_K-Gewichte für die CPU umpackt, beim Laden aus UDS7 nicht.
- Die Expertenablage einer Schicht wird nicht auf mehrere Dateien geteilt; ist sie größer als `--max-datei`, lehnt der Konverter
  vor dem Schreiben ab.
- Die Kartenbibliothek `udisco_karte` fehlt im veröffentlichten UDiSCo-Werkzeug 1.46.6 (siehe oben).
- Seit 0.2.2 ist der Rechenweg ggml die Vorgabe, wenn Host, llama.cpp und der GGUF-Kopf gefunden werden (sonst der eigene Python-Rechenweg mit Grund); dichte Modelle teilen ihre Schichten auf Karte und Arbeitsspeicher, wenn die Karte nicht reicht. Modelle mit MTP- bzw. nextn-Schicht rechnen auf einer Karte mit Spekulation, dichte seit 0.2.2, MoE seit 0.2.3 (Entwurfslänge 3, Qwen4 1).
- Tensoren im Arbeitsspeicher (Experten, `per_layer_token_embd`) kopiert der Rechenweg ggml beim Laden, wenn danach 16 GB frei
  bleiben (`--tempo ggml_abbild_reserve_gb`); sonst bildet er sie aus der Datei ab und liest sie vorher einmal (`ggml_abbild`:
  `false` kopieren, `true` abbilden, `vorwaermen`). Der Grund steht im Ladestand (`abbild_grund`).
- Der Release-Anhang Qwen3.6-35B-A3B UD-Q3_K_S trägt seit 12.12.2026 den GGUF-Kopf `ggml-kopf.uds7` (49 Assets); wer ihn vorher
  geladen hat, legt ihn mit `uds7modell ggml-kopf <modell> --quelle <gguf>` an (oder `--tempo ggml_kopf=…`), sonst rechnet der Lader
  mit Grund im eigenen Rechenweg.
- **Qwen4-35B-A3B Q4_K_M schreibt auf Deutsch gelegentlich fehlerhafte oder fremdsprachige Wörter**, im Lader und in unverändertem llama.cpp.
  In 24 deutschen Fragen waren es mit MTP mehr als ohne (9 gegen 5), dieser Umfang belegt aber keinen Zusammenhang. Ob das Modell oder die Q4-Fassung die
  Ursache ist, ist offen. Qwen3.8-27B zeigte bei denselben Fragen keine.
- **Energiedrosselung unter Windows 11:** Der Lader schaltet sie für den eigenen Prozess ab. Mit `--tempo drosselung=an` oder
  `UDS7MODELL_DROSSELUNG=an` bleibt sie erhalten, etwa im Akkubetrieb; ein verborgen gestarteter Lader kann dann langsamer sein.
- **Wechselnder Wortlaut:** Bei langen Prompts kann derselbe Aufruf unterschiedlich antworten, auch mit 0.4.0 auf einer Karte; die Ursache ist offen.
- **Qwen3.8-27B auf zwei Karten antwortet zum Teil anders als mit festen 3 Token:** 15 von 40 Antworten hatten einen anderen Wortlaut, bei
  Wiederholung aber immer denselben. Sprachfehler fanden sich darin keine.
- Die MTP-Spekulation im Rechenweg ggml (`uds7_spec`, Vorgabe für Modelle mit MTP- bzw. nextn-Schicht auf einer Karte) ist schneller,
  aber an Gleichständen (Top-1 und Top-2 fast gleich) nicht tokengleich zum Weg ohne Spekulation; `--tempo ggml_mtp=aus` für
  bitgenaue Läufe.

Stand, offene Punkte und Testergebnisse: [docs/STATUS-UND-RELEASES.md](docs/STATUS-UND-RELEASES.md).

## Dokumente

| Thema | Datei |
|---|---|
| Aufbau: Konverter, Format, Lader, Pager, Rechenweg ggml | [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md) |
| Ablageformat `uds7modell/2` (liest `/1`) | [docs/FORMAT.md](docs/FORMAT.md) |
| Befehle, Python-API, Optionen, Zähler | [docs/FUNKTIONEN.md](docs/FUNKTIONEN.md) |
| Installation und Tests unter Windows und Linux | [docs/BAU-UND-PRUEFUNG.md](docs/BAU-UND-PRUEFUNG.md) |
| llama.cpp-Patches, Bau von llama.cpp und Host | [nativ_ggml/README.md](nativ_ggml/README.md) |
| Stand und Fassungen | [docs/STATUS-UND-RELEASES.md](docs/STATUS-UND-RELEASES.md) |
| Änderungen | [CHANGELOG.md](CHANGELOG.md) |
| SDK (Python-Beispiel) | [docs/sdk/README.md](docs/sdk/README.md) |

## Forschung

[H2I – How to Influence Inference](https://github.com/mathiasprhinkel-svg/h2i) ist ein Forschungsprogramm von KAI ZENITH zur Steuerung einer laufenden Inferenz
bei unveränderten Gewichten. Der Lader ist dort als Ort gedacht, an dem solche Eingriffe zur Laufzeit ansetzen können, und
UDS7 als verlustfreie Ablage für Zustände und Steuerungsprofile. Es ist ein Programm aus Fragen und Versuchsaufbauten;
gebaut oder gemessen ist davon in diesem Repository nichts.

## Lizenz

Konverter, Lader, Host und Tests stehen unter der **Apache License 2.0** ([LICENSE](LICENSE)). Die Patches unter
`nativ_ggml/patches/` ändern llama.cpp/ggml und stehen wie llama.cpp unter der **MIT-Lizenz**. Die UDiSCo-Bibliotheken sind nicht
Teil dieses Repositorys; sie kommen mit dem UDiSCo-Werkzeug und stehen unter dessen Lizenz. Hinweise zu Fremdbestandteilen:
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). Für konvertierte Modelle gilt die Lizenz der Quelle; sie steht im Manifest jedes
Modells, der Lizenztext der Quelle liegt im Archiv `modell.uds7` unter `quelle/`.
