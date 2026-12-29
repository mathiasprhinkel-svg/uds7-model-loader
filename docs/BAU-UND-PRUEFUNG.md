# Installation und Prüfung

## Quellpaket und Wheel

Im Stamm des Repositorys erzeugt `python -m build` mit installiertem Build-Frontend
das Quellarchiv und daraus das Python-Wheel. Die CMake-Projekte `nativ_ggml` und
`nativ_expertencache` samt Patches liegen im Quellarchiv. Das plattformunabhängige
Wheel enthält Python-Code. Native Bibliotheken werden separat gebaut oder bereitgestellt.

Das Paket ist Python (`referenz/uds7modell`). Die UDS7-Bibliothek kommt fertig aus dem UDiSCo-Werkzeug
([threadcore.de/udisco](https://threadcore.de/udisco/)). Für die Inferenz benötigt der ggml-Rechenweg seinen nativen Host
([../nativ_ggml/README.md](../nativ_ggml/README.md)).

Der Zusatz `torch` in den folgenden Testinstallationen aktiviert auch die Tests mit PyTorch. Für ggml kann er entfallen.

Der optionale Expertencache-Simulator lässt sich separat mit CMake bauen.

```text
cmake -S nativ_expertencache -B build-cache -DCMAKE_BUILD_TYPE=Release
cmake --build build-cache --config Release
```

Für die nativen Vergleichstests muss `UDS7_EXPERTENCACHE_LIB` auf die erzeugte DLL oder SO zeigen.

## Windows

```text
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install ".[pruefen,chat,messen,torch]"
set UDISCO_LIB=%LOCALAPPDATA%\udisco\uds7\udisco_uds7.dll
set CUDA_VISIBLE_DEVICES=-1
.venv\Scripts\python -m pytest tests -q
```

## Linux

Für 0.2.5rc1 sind der Host-Bau und Tests ohne PyTorch unter Ubuntu in WSL belegt. Ein Linux-GPU-Lauf steht aus.

```text
python3 -m venv .venv
.venv/bin/python -m pip install ".[pruefen,chat,messen,torch]"
export UDISCO_LIB=$HOME/udisco-uds7/libudisco_uds7.so
CUDA_VISIBLE_DEVICES=-1 .venv/bin/python -m pytest tests -q
```

`UDISCO_LIB` braucht es nur, wenn die Bibliothek nicht an einem der Orte des Werkzeug-Setups liegt (siehe [../README.md](../README.de.md)).
Ohne Bibliothek werden die Tests, die sie brauchen, mit Grund übersprungen.

## Was die Tests prüfen

Alle Tests laufen auf der CPU mit kleinen Probemodellen aus `tests/uds7modell_klein.py` (zufällige BF16-Werte in der Form von
Qwen3.5-MoE, Byte-BPE-Tokenizer, Chat-Vorlage, README mit Lizenzkopf); es wird nichts heruntergeladen.

| Datei | Inhalt |
|---|---|
| `test_uds7modell_modul.py` | Konvertieren mit Rundreise, SHA-256 je Tensor, Prüfakte; Profil Lesezeit; Logits aus UDS7 bitgleich zur Direktladung; Antworten, Pager, Kartenweg-Nachbildung; Benchmark mit Ollama-Attrappe; Fehlerwege (beschädigtes Archiv, falsche Prüfsumme, Lizenz, fehlende/zu alte Bibliothek u. a.) |
| `test_uds7modell_gguf.py`, `test_uds7modell_gguf_begleit.py` | quantisierte GGUF-Quellen: Entpackung bitgleich zu ggml, Konvertierung mit unveränderten Blöcken, Begleitdateien |
| `test_uds7modell_qwen35_dicht.py` | Bauart dichtes Qwen3.5/3.8: Konfiguration aus dem GGUF-Kopf, Abbildung, gebundene Einbettung, Logits gegen transformers, GGUF gegen BF16, Konvertierung und Zählung, Ablehnung eines MoE-Kopfs |
| `test_uds7modell_qwen4exp.py` | Bauart Qwen4 (nur Rechenweg ggml): Zählung mit Experten und PLE-Tabelle, Negativfälle, Konvertierung mit Rundreise und bytegleichem `gguf-export`, Ablehnung im Python-Weg und für safetensors |
| `test_uds7modell_ggml_teilung.py` | Schichtteilung dichter Modelle (Bedarf von K/V-Cache und Zuständen, Wahl der Schichten, Fehler, wenn nichts passt), Vorgaben Rechenweg, MTP und Fäden |
| `test_uds7modell_quant_kern.py`, `test_uds7modell_dicht_kern.py`, `test_uds7modell_moe_buendel.py`, `test_uds7modell_expertentabelle.py` | Kernwege des eigenen Rechenwegs: Nachbildung auf der CPU; Kartenteile nur mit der Kartenbibliothek `udisco_karte` und einer CUDA-Karte |
| `test_uds7modell_speicher.py` | Speicherzählung aus der GGUF-Tensortabelle |
| `test_uds7modell_ggml.py`, `test_uds7modell_moe_cache.py`, `test_uds7modell_moe_vorwaermen.py`, `test_uds7modell_ablage_roh.py`, `test_uds7modell_experten_ablage.py`, `test_uds7modell_ggml_mtp_eigen.py`, `test_uds7modell_benchmark_basen.py`, `test_uds7modell_zeitmessung.py` | Rechenweg ggml: Kopf, Plan, Tabellenprüfung, Platzierung, Fehlerwege, Zeitmessung und Konverterregeln auf der CPU; Host-Teile nur mit `UDS7_GGML_HOST` und `UDS7_GGML_LLAMA` |
| `test_uds7modell_teile.py` | Teilarchive: Dateigrenze, Teilung an Expertengrenzen, Ausrichtung, Format `uds7modell/2`, Lesen von `uds7modell/1`, beschädigter und fehlender Teil, Plan-Zeile `S` |
| `test_uds7modell_ggml_hf.py` | BF16-Quelle über den Rechenweg ggml: Namen, Typen und Umformungen gegen eine unabhängige Fassung, Ablehnungen |
| `test_uds7modell_ggml_geraet.py` | Gerätewahl `cuda`, `vulkan`, `cpu` und die Prüfung des llama.cpp-Ordners |
| `test_uds7modell_gguf_auszug.py`, `test_uds7modell_gguf_rueckweg.py` | `gguf-auszug` (Text-Tensoren bitgleich, Umbenennungen) und `gguf-export` (bytegleich zur Quelle, SHA-256, Ablehnungen) |
| `test_uds7modell_gegenprobe.py` | `logits-lauf`/`logits-vergleich`: Urteile PASS, OFFEN, HALT und Toleranz, dazu GLEICHSTAND (Tausch von Top-1 und Top-2 innerhalb der Logit-Abweichung, Mindestanteil der Schritte), Auszug eines echten Paars CPU gegen CUDA |

Kartentests werden übersprungen, wenn keine CUDA-Karte sichtbar ist oder `ZENITH_TEST_OHNE_KARTE` gesetzt ist (die Variable sperrt
die Karte für den ganzen Lauf, `tests/conftest.py`).

## Echte Konvertierung und Messung

Die Konvertierung eines großen Modells und der Benchmark auf der Karte sind eigene Läufe, keine Tests:

```text
uds7modell konvertieren <bf16-quelle> <ziel>/<name>-uds7 --faeden 8
uds7modell pruefen <ziel>/<name>-uds7 --quelle <bf16-quelle>
uds7modell benchmark <ziel>/<name>-uds7 --aus <messordner> --quelle <bf16-quelle> --geraet cuda:0 --karte 0 --think aus --wiederholungen 2 --ollama <vergleichsmodell>
```

Liegt neben der Quelle eine Prüfsummenliste `<quelle>.pruefsummen.json`, benutzt der Konverter sie automatisch.
