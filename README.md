# uds7-model-loader

**Fassung 0.2.1 – Vorschau.** Schnittstellen, Ablageformat und Befehle können sich bis 1.0 noch ändern.

## Geschwindigkeit

**Schneller als Ollama auf derselben Karte.** Über den Rechenweg ggml läuft Qwen3.6-35B-A3B UD-Q3_K_S aus UDS7 mit Fassung 0.1.0
bei 97,34 gegen 87,82 Token/s (110,8 %) und 98,20 gegen 88,35 Token/s (111,1 %), gerundet **+11 %** (gemessen am 10.12.2026). Mit
dem Entwicklungsstand vor 0.2.0 läuft Qwen4-35B-A3B Q4_K_M aus UDS7 gegen Ollama `qwen4:35b-a3b` Q4_K_M bei 69,12 gegen
49,38 Token/s (140,0 %) und 69,81 gegen 49,63 Token/s (140,7 %), gerundet **+40 %** (gemessen am 11.12.2026; mit dem
veröffentlichten Stand 0.2.0 nicht wiederholt).

Bedingungen: gleiche Karte (NVIDIA GeForce RTX 5060 Ti), gleiche Fragen und Einstellungen (Temperatur 0, höchstens 128 Token je
Antwort, Kontext 4096), beide Reihenfolgen, Mittel aus je 6 Antworten. Einzelmessungen, keine Zusagen für andere Systeme; alle
Werte unter [Belegte Messwerte](#belegte-messwerte).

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
  (etwa Qwen3.8-27B).
- **Rechenweg ggml (schneller Weg):** llama.cpp rechnet direkt auf den Gewichten aus den UDS7-Archiven – ohne GGUF-Datei auf der
  Platte. Dafür gibt es einen kleinen nativen Host (`nativ_ggml/uds7_ggml.cpp`, Fassung 16) und einen Patchsatz für llama.cpp
  b13146 ([nativ_ggml/README.md](nativ_ggml/README.md)). Geräte `cuda[:N]`, `vulkan[:N]` und `cpu`; wie viele Expertenschichten
  im Arbeitsspeicher bleiben, wählt der Lader aus den Tensorgrößen und dem freien Kartenspeicher. Modelle aus einer BF16-Quelle
  (safetensors) rechnen ebenfalls über diesen Weg.
- **GGUF-Werkzeuge:** `gguf-export` schreibt die GGUF-Quelle eines konvertierten Modells bytegleich zurück (SHA-256 gegen das
  Manifest), `gguf-auszug` macht aus einer GGUF mit Bild- und MTP-Teil (etwa Qwen3.5 aus Ollama) eine reine Text-GGUF in der
  Benennung von llama.cpp, `logits-lauf` und `logits-vergleich` vergleichen die Logits der ersten Schritte zwischen Geräten oder
  gegen die GGUF-Datei (PASS nur bei Bitgleichheit, ohne freigegebene Toleranz).
- **Benchmark:** mehrachsige Messung (Datei, Laden, Lesezeit, Token/s, Speicher, Abweichung der Logits) mit Vergleich gegen ein
  Modell über die Ollama-Schnittstelle.

Modelle im UDS7-Format tragen den Zusatz `uds7` im Namen, etwa `qwen3.6-35b-a3b-bf16-uds7`.

## Systemanforderungen

- **UDiSCo-Werkzeug** von [threadcore.de/udisco](https://threadcore.de/udisco/). Es liefert die native Bibliothek
  `udisco_uds7.dll` (Windows) bzw. `libudisco_uds7.so` (Linux). UDS7 wird ausschließlich über diese Bibliothek gelesen und
  geschrieben; dieses Repository enthält keine UDiSCo-Quellen und keinen eigenen UDS7-Leser.
  **Mindestfassung: UDiSCo-Werkzeug 1.29.0** (UDS7 mit dem Profil Lesezeit und Exponentenfenster). Geprüft mit der
  veröffentlichten Fassung **1.43.5** (siehe [docs/STATUS-UND-RELEASES.md](docs/STATUS-UND-RELEASES.md)).
  Gesucht wird die Bibliothek in dieser Reihenfolge: `--bibliothek PFAD` bzw. Umgebung `UDISCO_LIB`, dann die Orte des
  Werkzeug-Setups (Windows `%LOCALAPPDATA%\udisco\uds7`, `%ProgramFiles%\UDiSCo\uds7`; Linux `~/udisco-uds7`,
  `~/.local/share/udisco/uds7`, `/opt/udisco/uds7`) und jeder Ordner im `PATH` mit `udisco-uds7`.
- **Python** ab 3.11, **numpy** ab 1.26, **torch** ab 2.4 (CPU genügt für Konverter, Lader und Tests).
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
| Qwen3.6-35B-A3B, GGUF UD-Q3_K_S (Unsloth), 44 Dateien, 15.162.712.013 B | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0 | [model-qwen3.6-35b-a3b-q3ks-uds7](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.6-35b-a3b-q3ks-uds7) |
| Qwen3.6-35B-A3B, BF16, 49 Dateien, 47.727.463.453 B | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0 | [model-qwen3.6-35b-a3b-bf16-uds7](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.6-35b-a3b-bf16-uds7) |
| Qwen3.8-27B (dicht), GGUF Q4_K_M (Ollama `qwen3.8:27b`), 18 Dateien, 16.539.542.866 B | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache-2.0 | [model-qwen3.8-27b-q4km-uds7](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.8-27b-q4km-uds7) |

Alle Assets eines Releases in einen Ordner laden (etwa `gh release download <tag> -R mathiasprhinkel-svg/uds7-model-loader -D <ordner>`),
mit `uds7modell pruefen <ordner>` prüfen und wie oben unter „Schnellstart“ laden.

## Belegte Messwerte

Alle Zahlen stammen aus Messläufen im Dezember 2026 auf einem Windows-Rechner mit einer NVIDIA GeForce RTX 5060 Ti (16 GB);
Vergleichsmodell über Ollama Qwen3.6-35B-A3B in Q3_K_S, bei Qwen4 `qwen4:35b-a3b` in Q4_K_M. Es sind Einzelmessungen auf dieser
Hardware, keine Zusagen für andere Systeme.

| Messung | Ergebnis |
|---|---|
| Vollkonvertierung Qwen3.6-35B-A3B BF16 → UDS7 | 49 Archive, 47,73 GB; unabhängige Rundreise bitgleich; Logits über 21 Stellen bitgleich zur Rechnung aus der Quelle |
| Rechenweg ggml, Qwen3.6-35B-A3B UD-Q3_K_S aus UDS7 (llama.cpp b13146 mit Patchsatz, Teilung 128), A/B gegen Ollama in beiden Reihenfolgen, Mittel aller 6 Antworten | 97,34 gegen 87,82 Token/s (110,8 %) und 98,20 gegen 88,35 Token/s (111,1 %) |
| dieselbe Messung: Speicher und Laden | VRAM-Spitze 15.489/15.491 MiB gegen Ollama 15.374/15.375 MiB; Arbeitssatz-Spitze 2.827–2.831 MiB gegen llama-server 3.038 MiB; Laden 10,5–13,3 s gegen 7,0–7,9 s |
| Rechenweg ggml: Genauigkeit | alle 733 Tensoren (15.348.206.080 B) aus UDS7; Logits über 21 Stellen bitgleich zur Rechnung aus der GGUF-Datei (gleiche Platzierung) |
| eigener Python-Rechenweg auf denselben Q3-Blöcken (alle Experten fest auf der Karte) | 16,91 Token/s gegen Ollama 86,77 Token/s (19,5 %) |
| Entwicklungsstand vor 0.2.0: Rechenweg ggml, Qwen4-35B-A3B Q4_K_M aus UDS7 (Experten von 13 Schichten im Arbeitsspeicher, Teilung 128), A/B gegen Ollama `qwen4:35b-a3b` Q4_K_M in beiden Reihenfolgen, Mittel aller 6 Antworten | 69,12 gegen 49,38 Token/s (140,0 %) und 69,81 gegen 49,63 Token/s (140,7 %) |
| Entwicklungsstand vor 0.2.0: Rechenweg ggml, Qwen3.6-35B-A3B BF16 aus UDS7 (safetensors-Quelle, Experten aller 40 Schichten im Arbeitsspeicher), ohne Vergleich über Ollama | 19,64 Token/s im Mittel aller 6 Antworten; Laden 55,5 s; Experten 64.424.509.440 B im Arbeitsspeicher |
| Teilarchive: Qwen4-35B-A3B Q4_K_M mit Vorgabegrenze neu konvertiert | 134 Dateien, größte 2.064.385.057 B; Prüfung gegen die Quelle bestanden; geteilt gegen ungeteilt gleich schnell (64,67 gegen 65,35 Token/s) bei gleichen Antworten, der Host legt die Teile als Ansichten ab statt sie zu kopieren |
| Rechenweg ggml auf der CPU, Qwen3.5-2B (dicht) aus UDS7 | Logits der ersten 32 Schritte zweier Prompts bitgleich zur Rechnung aus der GGUF-Datei über denselben Host, Token gleich; `gguf-export` schreibt die Quelle bytegleich zurück (SHA-256 gleich) |
| Konvertierung Qwen3.8-27B (dicht), GGUF Q4_K_M aus Ollama → UDS7 mit `--quantisiert` | 18 Dateien, 16.539.542.904 B, größte 1.048.292.196 B; Rundreise und `pruefen --quelle` bitgleich; `gguf-export` SHA-256 gleich der Quelle |
| Rechenweg ggml auf der CPU, Qwen3.8-27B aus UDS7 | Token und argmax der ersten 8 Schritte zweier Prompts gleich der Rechnung aus der GGUF-Datei; Logits nicht bitgleich (größte Abweichung 2,5 % des größten Logits), weil llama.cpp aus der Datei die Q4_K-Gewichte für die CPU umpackt (`CPU_REPACK`) |

## Grenzen dieser Fassung

- **Schnell ist nur der Rechenweg ggml.** Der eigene Python-Rechenweg ist deutlich langsamer; mit BF16-Gewichten ist auch der
  Rechenweg ggml durch die Experten im Arbeitsspeicher begrenzt (siehe oben).
- **Linux:** der Code ist plattformneutral geschrieben, Tests und Messungen sind aber nur unter Windows gelaufen; Linux ist
  **UNVERIFIED** (auch der Bau von llama.cpp und des Hosts unter Linux).
- Der Rechenweg ggml ist mit **CUDA** unter Windows gemessen; die CPU nur mit einem kleinen Modell geprüft; **Vulkan** auf einer Karte
  ist nicht ausgeführt.
- Bauarten des eigenen Python-Rechenwegs nur **Qwen3.5/3.6-MoE** und **dichtes Qwen3.5/3.8**; andere Bauarten (etwa Qwen3-MoE
  `qwen3moe`, Qwen2) lehnt der Lader mit Grund ab. Über den Rechenweg ggml geprüft: Qwen3.6-35B-A3B, Qwen3.5-2B, Qwen3.8-27B und
  Qwen4-35B-A3B. Qwen3.5-Modelle aus Ollama (mit Bild- und MTP-Teil) zuerst mit `gguf-auszug` in die Benennung von llama.cpp bringen.
- Qwen3.8-27B (Q4_K) auf der CPU: Logits aus UDS7 und aus der GGUF-Datei nicht bitgleich (Token gleich), weil llama.cpp beim Laden
  aus der Datei die Q4_K-Gewichte für die CPU umpackt, beim Laden aus UDS7 nicht.
- Die Expertenablage einer Schicht wird nicht auf mehrere Dateien geteilt; ist sie größer als `--max-datei`, lehnt der Konverter
  vor dem Schreiben ab.
- Die Kartenbibliothek `udisco_karte` fehlt im veröffentlichten UDiSCo-Werkzeug 1.43.5 (siehe oben).
- Die MTP-Spekulation im Rechenweg ggml (`uds7_spec`) ist experimentell: schneller, aber die Token sind nicht bitgleich zum Weg
  ohne Spekulation.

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
