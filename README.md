# uds7-model-loader

**Release-Kandidat 0.2.5rc1** · [Letzte veröffentlichte Vorschau 0.2.4](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/v0.2.4). Schnittstellen, Ablageformat und Befehle können sich bis 1.0 noch ändern.

## Geschwindigkeit

### Qwen4 mit Ringpuffer · 17.12.2026

**Qwen4-35B-A3B · Q4_K_M** auf einer RTX 5060 Ti (16 GB) unter Windows.
Die ersten beiden Zeilen zeigen den Entwicklungsstand. Die dritte Zeile zeigt den
Release-Kandidaten mit explizitem Ringpuffer und MTP.

| Ringpuffer | Token/s | RAM MiB | VRAM MiB | Privat MiB |
|---|---:|---:|---:|---:|
| Automatisch | 76,73–82,88 | 2413–2414 | 15528–15577 | 19580–19587 |
| Explizit | 78,61–82,66 | 2413–2414 | 15543–15575 | 19583–19588 |
| 0.2.5rc1 | 77,99–81,26 | 2413–2414 | 15542–15545 | 19583–19586 |

Je drei Läufe mit sechs Antworten auf Karte 0. Die Spannen zeigen Minimum und Maximum.
Bei 0.2.5rc1 lag der Median bei **80,89 Token/s** (520 erzeugte Token je Lauf geteilt durch
die Summe der Erzeugungszeiten). Alle 18 Antworttexte stimmten mit dem Referenzlauf
vom Entwicklungsstand 0.2.5.dev0 (`5282a27`) überein. RAM bezeichnet den Arbeitssatz,
Privat die private Speicherbelegung. VRAM wurde extern abgetastet. [Einstellungen und Speicher](#weniger-arbeitsspeicher-für-qwen4).
Ollama wurde in dieser Reihe nicht mitgemessen.

### Direkter Vergleich mit Ollama 0.40.21

Die folgenden Paare zeigen die damaligen Standardwege. Die Qwen4-Zeile vom 14.12.2026
verwendet noch die vollständige Kopie im RAM. Die Prozentwerte gelten nur für diese A/B-Läufe.

| Modell | Weg | Token/s | RAM MiB | VRAM MiB |
|---|---|---:|---:|---:|
| **Qwen3.6-35B-A3B** | UDS7 | 103,93 / 102,66 | 2947 / 2948 | 15568 / 15568 |
| UD-Q3_K_S³ | Ollama | 83,87 / 84,00 | 3039 / 3039 | 15491 / 15101 |
| **Qwen4-35B-A3B** | UDS7 | 82,77 / 83,10 | 25066 / 25066 | 16019 / 15984 |
| Q4_K_M² | Ollama | 49,20 / 49,68 | 10003 / 10002 | 15736 / 15340 |
| **Qwen3.8-27B** | UDS7 | 37,24 / 37,17 | 3961 / 3961 | 15960 / 15960 |
| Q4_K_M¹ | Ollama | 19,97 / 20,26 | 5569 / 5568 | 15361 / 14963 |
| **Qwen3.6-35B-A3B** | UDS7 | 23,28 / 23,51 | 56778 / 56777 | 15890 / 15890 |
| BF16⁴ | Ollama | 19,83 / 19,66 | 54482 / 54482 | 14861 / 14467 |
| **Qwen3.6-35B-A3B** | UDS7 | 27,52 / 27,08 | 56884 / 56809 | 15272 / 15272 |
| BF16⁴ · GPU 1 | Ollama | 21,93 / 21,24 | 54482 / 54581 | 14243 / 13850 |

**Vorsprung je Reihenfolge** auf der RTX 5060 Ti 16 GB

- Qwen3.6 UD-Q3_K_S **+23,9 % / +22,2 %**
- Qwen4 Q4_K_M **+68,2 % / +67,3 %**
- Qwen3.8 Q4_K_M **+86,5 % / +83,5 %**
- Qwen3.6 BF16 **+17,4 % / +19,6 %** auf Karte 0 und **+25,5 % / +27,5 %** auf Karte 1

Karte 0 (PCIe 5.0 ×8) am 14.12.2026 mit dem Sprachpfad von 0.2.4.
Die letzte Paarung (Karte 1, PCIe 4.0 ×4) stammt vom 12.12.2026 mit 0.2.3.
RAM und VRAM sind Spitzenwerte in MiB.

**Langsamer als Ollama: BF16 ohne MTP-Spekulation.** Nicht die Vorgabe, aber zum Vergleich gemessen: Qwen3.6-35B-A3B BF16 mit
`--tempo ggml_mtp=aus` (Weg gegen Weg, beide ohne Spekulation) erreicht auf Karte 0 am 14.12.2026 unter derselben Fremdlast
18,86 / 18,95 Token/s gegen Ollama 19,25 / 19,61 Token/s, also 98,0 % / 96,6 % von Ollama (VRAM-Spitze 15824 / 15824 gegen
14857 / 14467 MiB, RAM-Spitze 55266 / 55246 gegen 54482 / 54482 MiB). Am 12.12.2026 ohne Fremdlast lag dieselbe Variante knapp
vorn: Karte 0 22,74 / 22,07 gegen 22,50 / 21,88 Token/s (+1,1 % / +0,9 %). Wer bitgenaue Läufe ohne Spekulation braucht, ist bei
BF16 also etwa gleich schnell wie Ollama, nicht schneller.

Im direkten Vergleich stehen je Zelle zwei Werte für A/B in beiden Reihenfolgen (erst UDS7, dann Ollama; dann Ollama, danach UDS7), Mittel aller 6 Antworten (3
Fragen, je 2 Wiederholungen) als Summe der erzeugten Token durch Summe der Erzeugungszeit. Zählweise in jeder Zeile wie Ollama: das
erzeugte Ende-Token zählt mit (`eval_count`; seit 0.2.3 auch beim Lader, `tokens_erzeugt`). Bedingungen: gleiche Karte, gleiche
Fragen und Einstellungen (Temperatur 0, höchstens 128 Token je Antwort, Kontext 4096), Vorgaben des Laders (nur Host und llama.cpp
angegeben), Ollama über einen eigenen `ollama serve` nur auf dieser Karte.
Speicher je Weg und Reihenfolge: VRAM-Spitze = belegter Kartenspeicher insgesamt (mit 879–934 MiB, die vor dem Lauf schon
belegt waren), beim Lader über Laden und Antworten, bei Ollama während der Antworten; RAM-Spitze = höchster Arbeitssatz des
Lader-Prozesses bzw. des `llama-server` von Ollama (Windows `peak_wset`). Der höhere Arbeitssatz des alten Qwen4-Laufs ergibt sich aus der
Kopie der Experten beim Laden (Fußnote ²).
Die Zeilen vom 14.12.2026 sind mit dem Stand vor 0.2.4 gemessen (Host `uds7_ggml` Fassung 18); der Sprach-Rechenweg von 0.2.4 ist
derselbe, Host Fassung 19 bringt nur die Rechengraphen der Medienmodelle dazu.
Einzelmessungen, keine Zusagen für andere Systeme; weitere Werte unter [Belegte Messwerte](#belegte-messwerte).

¹ Vorgabe gegen Vorgabe: UDS7 legt 62 Schichten auf die Karte und rechnet mit MTP-Spekulation (n 3), Ollama legt 53 von 66
Schichten auf die Karte und rechnet ebenfalls mit MTP-Spekulation (Entwurfslänge 4). Weg gegen Weg (beide ohne Spekulation, 63
Schichten, gemessen mit 0.2.2, ohne Ende-Token gezählt) waren beide gleichauf: UDS7 19,17 / 19,14, Ollama 20,73 / 21,01 Token/s. Der
Vorsprung kommt aus der MTP-Vorgabe. Spekulation kann an Gleichständen (Top-1 und Top-2 fast gleich) andere Token wählen als der
Lauf ohne Spekulation; `--tempo ggml_mtp=aus` schaltet sie für bitgenaue Läufe ab.

² Messung vom 14.12.2026 ohne Ringpuffer. Seit 0.2.3 rechnet Qwen4 mit der eigenen MTP-Schicht (Spekulation, Entwurfslänge 1; mit 3 waren einzelne Antworten langsamer als
ohne), Ollama `qwen4:35b-a3b` ebenfalls mit MTP. Experten von 13 Schichten im Arbeitsspeicher (automatisch gewählt); diese Experten
und `per_layer_token_embd` (20,5 GB) kopiert der Lader beim Laden, weil danach mehr als 16 GB frei bleiben (Laden 45,3–67,6 s). Erste
Runde (3 Antworten) 82,17 / 81,50, zweite 83,38 / 84,76 Token/s.

³ Das Modell liegt ganz auf der Karte (nichts im Arbeitsspeicher); es trägt keine MTP-Schicht, beide rechnen ohne Spekulation.
Erste Runde 103,49 / 101,30, zweite 104,39 / 104,06 Token/s. Gemessen mit dem GGUF-Kopf `ggml-kopf.uds7`, der seit 12.12.2026 im
Release-Anhang liegt (SHA-256 `032726b8…0891d7`, bytegleich); ohne Kopf rechnet der Lader mit Grund im eigenen Rechenweg.

⁴ Release-Anhang `model-qwen3.6-35b-a3b-bf16-uds7` (BF16 aus safetensors), seit 0.2.3 nativ über den Rechenweg ggml ohne
Vorlage-GGUF: den GGUF-Kopf samt MTP-Schicht bildet der Lader aus den Begleitdateien des Modells; Experten von 33–34 Schichten im
Arbeitsspeicher, 14 Fäden (logische Kerne − 4), MTP-Spekulation n 3. Ollama rechnet eine BF16-GGUF derselben Gewichte (aus dem
UDS7-Modell geschrieben) ohne MTP-Schicht, also ohne Spekulation. Der Vorsprung kommt aus der MTP-Spekulation. Weg gegen Weg (UDS7
mit `ggml_mtp=aus`) ist UDS7 auf Karte 0 unter der Fremdlast vom 14.12.2026 langsamer: 18,86 / 18,95 gegen 19,25 / 19,61 Token/s
(98,0 % / 96,6 %); am 12.12.2026 ohne Fremdlast lag es knapp vorn, Karte 0 22,74 / 22,07 gegen 22,50 / 21,88 (+1,1 % / +0,9 %),
Karte 1 22,64 / 22,34 gegen 21,70 / 21,51 (+4,4 % / +3,9 %). Mit Spekulation weicht Antwort 1 von 3 vom Lauf ohne ab, die anderen
beiden sind gleich.

Messung 14.12.2026 (Karte 0, PCI 00000000:02:00.0) unter Fremdlast: auf der anderen Karte lief ein eigener Lauf, der 6,58–7,46 von
18 Kernen belegte (System 41,5–49,7 % je Lastprobe vor und nach jedem Lauf); die absoluten Token/s sind darum nicht mit dem 12.12.
vergleichbar, maßgeblich ist das Verhältnis innerhalb derselben Reihe. Höchstens 58 °C. Die Zeile Karte 1 stammt vom 12.12.2026
(Karte 1 war am 14.12. belegt); ihre Speicherwerte sind aus den Rohbelegen jenes Laufs nachgetragen.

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
jeweils in drei Läufen. Die [Tabelle](#geschwindigkeit) zeigt die Spannen. Die 25066 MiB
vom 14.12.2026 betreffen ausschließlich den früher gemessenen Kopierweg. Die Last war
unterschiedlich. Ein direkter Tempovorteil des Ringpuffers gegenüber Ollama ist damit offen.
Beim Vergleich der Reihe vom 15.12.2026 mit der Vorversion stimmten vier von sechs Texten überein.

## Systemanforderungen

- **UDiSCo-Werkzeug** von [threadcore.de/udisco](https://threadcore.de/udisco/). Es liefert die native Bibliothek
  `udisco_uds7.dll` (Windows) bzw. `libudisco_uds7.so` (Linux). UDS7 wird ausschließlich über diese Bibliothek gelesen und
  geschrieben; dieses Repository enthält keine UDiSCo-Quellen und keinen eigenen UDS7-Leser.
  **Mindestfassung: UDiSCo-Werkzeug 1.29.0** (UDS7 mit dem Profil Lesezeit und Exponentenfenster). Geprüft mit der
  veröffentlichten Fassung **1.43.5** (siehe [docs/STATUS-UND-RELEASES.md](docs/STATUS-UND-RELEASES.md)).
  Gesucht wird die Bibliothek in dieser Reihenfolge: `--bibliothek PFAD` bzw. Umgebung `UDISCO_LIB`, dann die Orte des
  Werkzeug-Setups (Windows `%LOCALAPPDATA%\udisco\uds7`, `%ProgramFiles%\UDiSCo\uds7`; Linux `~/udisco-uds7`,
  `~/.local/share/udisco/uds7`, `/opt/udisco/uds7`) und jeder Ordner im `PATH` mit `udisco-uds7`.
- **Python** ab 3.11, **numpy** ab 1.26, optional **torch** ab 2.4 für den PyTorch-Rechenweg und die darauf aufbauenden Tests (`pip install ".[torch]"`). Der native ggml-Pfad, der Konverter und die Prüfung kommen ohne PyTorch aus.
- Für Antworten: **tokenizers** und **jinja2** (Extra `chat`); für Speicherzahlen im Benchmark **psutil** (Extra `messen`).
- **Rechenweg ggml (optional):** llama.cpp b13146 mit dem Patchsatz dieses Repositorys und der Host `uds7_ggml` – Bau in
  [nativ_ggml/README.md](nativ_ggml/README.md). Gemessen unter Windows mit einer NVIDIA-Karte und CUDA; die CPU ist mit einem
  kleinen Modell geprüft (Ordner von llama.cpp ohne Karten-Backend); Vulkan auf einer Karte und Linux sind nicht ausgeführt
  (UNVERIFIED).

Die Kartenwege des eigenen Python-Rechenwegs (`--tempo kartenweg=cuda`, `experten_rechnen`, `dicht_rechnen`, `dicht_als`,
`experten_tabelle`) brauchen zusätzlich die Kartenbibliothek `udisco_karte`. Sie ist im veröffentlichten Werkzeug 1.43.5 **nicht**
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
(Ordner der gebauten llama.cpp-Bibliotheken) auf die Bauergebnisse. Alle Befehle und Optionen: [docs/FUNKTIONEN.md](docs/FUNKTIONEN.md)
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
- Die Kartenbibliothek `udisco_karte` fehlt im veröffentlichten UDiSCo-Werkzeug 1.43.5 (siehe oben).
- Seit 0.2.2 ist der Rechenweg ggml die Vorgabe, wenn Host, llama.cpp und der GGUF-Kopf gefunden werden (sonst der eigene Python-Rechenweg mit Grund); dichte Modelle teilen ihre Schichten auf Karte und Arbeitsspeicher, wenn die Karte nicht reicht. Modelle mit MTP- bzw. nextn-Schicht rechnen auf einer Karte mit Spekulation, dichte seit 0.2.2, MoE seit 0.2.3 (Entwurfslänge 3, Qwen4 1).
- Tensoren im Arbeitsspeicher (Experten, `per_layer_token_embd`) kopiert der Rechenweg ggml beim Laden, wenn danach 16 GB frei
  bleiben (`--tempo ggml_abbild_reserve_gb`); sonst bildet er sie aus der Datei ab und liest sie vorher einmal (`ggml_abbild`:
  `false` kopieren, `true` abbilden, `vorwaermen`). Der Grund steht im Ladestand (`abbild_grund`).
- Der Release-Anhang Qwen3.6-35B-A3B UD-Q3_K_S trägt seit 12.12.2026 den GGUF-Kopf `ggml-kopf.uds7` (49 Assets); wer ihn vorher
  geladen hat, legt ihn mit `uds7modell ggml-kopf <modell> --quelle <gguf>` an (oder `--tempo ggml_kopf=…`), sonst rechnet der Lader
  mit Grund im eigenen Rechenweg.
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

## Lizenz

Konverter, Lader, Host und Tests stehen unter der **Apache License 2.0** ([LICENSE](LICENSE)). Die Patches unter
`nativ_ggml/patches/` ändern llama.cpp/ggml und stehen wie llama.cpp unter der **MIT-Lizenz**. Die UDiSCo-Bibliotheken sind nicht
Teil dieses Repositorys; sie kommen mit dem UDiSCo-Werkzeug und stehen unter dessen Lizenz. Hinweise zu Fremdbestandteilen:
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). Für konvertierte Modelle gilt die Lizenz der Quelle; sie steht im Manifest jedes
Modells, der Lizenztext der Quelle liegt im Archiv `modell.uds7` unter `quelle/`.
