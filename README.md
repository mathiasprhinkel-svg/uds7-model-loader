# uds7-model-loader

**Fassung 0.1.0 – Vorschau.** Schnittstellen, Ablageformat und Befehle können sich bis 1.0 noch ändern.

## Geschwindigkeit

**Schneller als Ollama auf derselben Karte.** Über den Rechenweg ggml läuft Qwen3.6-35B-A3B UD-Q3_K_S aus UDS7 mit Fassung 0.1.0
bei 97,34 gegen 87,82 Token/s (110,8 %) und 98,20 gegen 88,35 Token/s (111,1 %), gerundet **+11 %** (gemessen am 10.12.2026). Mit
der Entwicklungsfassung (kommt mit 0.2) läuft Qwen4-35B-A3B Q4_K_M aus UDS7 gegen Ollama `qwen4:35b-a3b` Q4_K_M bei 69,12 gegen
49,38 Token/s (140,0 %) und 69,81 gegen 49,63 Token/s (140,7 %), gerundet **+40 %** (gemessen am 11.12.2026).

Bedingungen: gleiche Karte (NVIDIA GeForce RTX 5060 Ti), gleiche Fragen und Einstellungen (Temperatur 0, höchstens 128 Token je
Antwort, Kontext 4096), beide Reihenfolgen, Mittel aus je 6 Antworten. Einzelmessungen, keine Zusagen für andere Systeme; alle
Werte unter [Belegte Messwerte](#belegte-messwerte).

`uds7modell` (Python-Paket und Befehl) legt Sprachmodelle verlustfrei im Format **UDS7** ab und lädt sie direkt aus diesen
Archiven:

- **Konverter:** ein BF16-Modell (safetensors-Ordner oder GGUF) oder eine quantisierte GGUF wird bitgleich in UDS7 gchunk mit dem
  Profil Lesezeit überführt. Je Tensor steht eine SHA-256 im Manifest; nach dem Schreiben liest der Konverter jeden Tensor zurück
  und vergleicht ihn mit der Quelle (Rundreise). Es gibt keine zusätzliche Quantisierung.
- **Lader mit Pager:** die Experten eines MoE-Modells liegen je Schicht und Experte einzeln ladbar; ein Pager hält sie nach einer
  RAM- und einer Kartengrenze vor. Bauart heute: Qwen3.5/3.6-MoE.
- **Rechenweg ggml (schneller Weg):** für Modelle aus einer GGUF-Quelle rechnet llama.cpp direkt auf den GGUF-Blöcken aus den
  UDS7-Archiven – ohne GGUF-Datei auf der Platte. Dafür gibt es einen kleinen nativen Host (`nativ_ggml/uds7_ggml.cpp`) und einen
  Patchsatz für llama.cpp b13146 ([nativ_ggml/README.md](nativ_ggml/README.md)).
- **Benchmark:** mehrachsige Messung (Datei, Laden, Lesezeit, Token/s, Speicher, Abweichung der Logits) mit Vergleich gegen ein
  Modell über die Ollama-Schnittstelle.

Modelle im UDS7-Format tragen den Zusatz `uds7` im Namen, etwa `qwen3.6-35b-a3b-bf16-uds7`.

## Systemanforderungen

- **UDiSCo-Werkzeug** von [threadcore.de/udisco](https://threadcore.de/udisco/). Es liefert die native Bibliothek
  `udisco_uds7.dll` (Windows) bzw. `libudisco_uds7.so` (Linux). UDS7 wird ausschließlich über diese Bibliothek gelesen und
  geschrieben; dieses Repository enthält keine UDiSCo-Quellen und keinen eigenen UDS7-Leser.
  **Mindestfassung: UDiSCo-Werkzeug 1.29.0** (UDS7 mit dem Profil Lesezeit und Exponentenfenster). Geprüft mit der
  veröffentlichten Fassung **1.42.9** (siehe [docs/STATUS-UND-RELEASES.md](docs/STATUS-UND-RELEASES.md)).
  Gesucht wird die Bibliothek in dieser Reihenfolge: `--bibliothek PFAD` bzw. Umgebung `UDISCO_LIB`, dann die Orte des
  Werkzeug-Setups (Windows `%LOCALAPPDATA%\udisco\uds7`, `%ProgramFiles%\UDiSCo\uds7`; Linux `~/udisco-uds7`,
  `~/.local/share/udisco/uds7`, `/opt/udisco/uds7`) und jeder Ordner im `PATH` mit `udisco-uds7`.
- **Python** ab 3.11, **numpy** ab 1.26, **torch** ab 2.4 (CPU genügt für Konverter, Lader und Tests).
- Für Antworten: **tokenizers** und **jinja2** (Extra `chat`); für Speicherzahlen im Benchmark **psutil** (Extra `messen`).
- **Rechenweg ggml (optional):** Windows mit einer NVIDIA-Karte und CUDA, llama.cpp b13146 mit dem Patchsatz dieses Repositorys
  und der Host `uds7_ggml` – Bau in [nativ_ggml/README.md](nativ_ggml/README.md). Unter Linux ist dieser Weg nicht ausgeführt
  (UNVERIFIED).

Die Kartenwege des eigenen Python-Rechenwegs (`--tempo kartenweg=cuda`, `experten_rechnen`, `dicht_rechnen`, `dicht_als`,
`experten_tabelle`) brauchen zusätzlich die Kartenbibliothek `udisco_karte`. Sie ist im veröffentlichten Werkzeug 1.42.9 **nicht**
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
| Entwicklungsfassung (kommt mit 0.2): Rechenweg ggml, Qwen4-35B-A3B Q4_K_M aus UDS7 (Experten von 13 Schichten im Arbeitsspeicher, Teilung 128), A/B gegen Ollama `qwen4:35b-a3b` Q4_K_M in beiden Reihenfolgen, Mittel aller 6 Antworten | 69,12 gegen 49,38 Token/s (140,0 %) und 69,81 gegen 49,63 Token/s (140,7 %) |

## Grenzen dieser Fassung

- **Schnell ist nur der Rechenweg ggml**, und der rechnet auf **quantisierten GGUF-Gewichten** (Q-Weg). Der BF16-Weg läuft über
  den eigenen Python-Rechenweg und ist langsam; eine belastbare Tempomessung des BF16-Wegs am großen Modell steht aus.
- **Linux:** der Code ist plattformneutral geschrieben, Tests und Messungen sind aber nur unter Windows gelaufen; Linux ist
  **UNVERIFIED** (auch der Bau von llama.cpp und des Hosts unter Linux).
- Der Rechenweg ggml ist mit **CUDA** unter Windows gemessen; andere Backends sind nicht geprüft.
- Bauart heute nur **Qwen3.5/3.6-MoE**; andere Bauarten lehnt der Lader mit Grund ab.
- Die Kartenbibliothek `udisco_karte` fehlt im veröffentlichten UDiSCo-Werkzeug 1.42.9 (siehe oben).
- Die MTP-Spekulation im Rechenweg ggml (`uds7_spec`) ist experimentell: schneller, aber die Token sind nicht bitgleich zum Weg
  ohne Spekulation.

Stand, offene Punkte und Testergebnisse: [docs/STATUS-UND-RELEASES.md](docs/STATUS-UND-RELEASES.md).

## Dokumente

| Thema | Datei |
|---|---|
| Aufbau: Konverter, Format, Lader, Pager, Rechenweg ggml | [docs/ARCHITEKTUR.md](docs/ARCHITEKTUR.md) |
| Ablageformat `uds7modell/1` | [docs/FORMAT.md](docs/FORMAT.md) |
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
