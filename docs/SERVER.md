# UDS7 ML Server 0.6.0

`uds7ml-server` lädt ein UDS7-Modell und beantwortet Anfragen über eine lokale HTTP-Schnittstelle. Das Programm braucht kein Python und keinen
`llama-server`. Es liegt als fertiges Programm in den Server-Archiven des Releases, sein Quelltext gehört nicht zu diesem Repository.

**Nur für den eigenen Rechner:** Der Server lauscht ausschließlich auf `127.0.0.1` und kennt keine Anmeldung. Bitte nicht über einen Proxy nach
außen freigeben. Nur Modelle aus vertrauenswürdiger Quelle laden.

## Voraussetzungen

- **Modell:** ein Ordner mit `modell.uds7`, den Gewichtsarchiven und dem GGUF-Kopf (im Modell enthalten oder als `ggml-kopf.uds7`).
- **UDiSCo-Bibliothek** ab 1.47.2 aus dem Werkzeug von [threadcore.de/udisco](https://threadcore.de/udisco/). Ihr Pfad steht in `UDISCO_LIB`.
- **NVIDIA-Karte (`--cuda`):** aktueller Treiber und die CUDA-13-Laufzeit (cudart, cuBLAS, cuBLASLt) im Suchpfad. Sie liegt nicht bei. Getestet mit
  CUDA 13.5 auf RTX 5060 Ti 16 GB.
- **Windows:** Windows 11 x64 und das Microsoft Visual C++ Redistributable (x64).
- **Linux:** x86_64, glibc ab 2.38, libstdc++ mit GLIBCXX_3.4.32, `libgomp1` und OpenSSL 3 (`libcrypto.so.3`).

## Start

Windows (PowerShell), im entpackten Ordner:

```text
$env:UDISCO_LIB = "C:\Pfad\udisco_uds7.dll"
.\uds7ml-server.exe --model "C:\Modelle\qwen4-35b-a3b-q4km-uds7" --cuda
```

Linux:

```text
sha256sum -c SHA256SUMS
export UDISCO_LIB=/pfad/libudisco_uds7.so
./uds7ml-server --model /modelle/qwen4-35b-a3b-q4km-uds7 --cuda
```

Beim Start misst der Server kurz die möglichen Kartenaufteilungen und nimmt die passende. Ohne `--cuda` rechnet nur die CPU. Beenden mit Strg+C.

## Anfragen

```text
curl http://127.0.0.1:11435/health
curl http://127.0.0.1:11435/v1/models
curl http://127.0.0.1:11435/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"uds7ml","messages":[{"role":"user","content":"Was ist 2+2?"}],"temperature":0,"max_tokens":64}'
```

Der Modellname ist immer `uds7ml`. Der Server rechnet nur mit `temperature` 0. Der Client sendet jeweils den ganzen Verlauf mit. Mit `"stream": true`
kommt der Text stückweise.

## Wichtige Schalter

| Schalter | Bedeutung |
|---|---|
| `--ctx N` | Kontext in Token |
| `--profile` | `balanced` (weniger Karten bei fast gleichem Tempo), `performance` (schnellste Aufteilung), `efficient` (Mindesttempo mit `--min-tps`), `capacity` (größter Kontext bis `--ctx-max`) |
| `--slots N` | 1 bis 4 gleichzeitige Anfragen |
| `--kv-unified` | die Anfragen teilen sich einen Kontextspeicher und rechnen gemeinsam |
| `--kv f16` oder `q4_0` | Genauigkeit des Kontextspeichers |
| `--mtp embedded` | Vorausraten mit der MTP-Schicht des Modells |
| `--threads N` | CPU-Fäden, sonst wählt der Server selbst |
| `--port N` | Anschluss, Vorgabe 11435 |

Alle Schalter zeigt `uds7ml-server --help`.

## Lange Eingaben

**Eine 16-GB-Karte, Qwen4-35B-A3B Q4_K_M:** Mit `--slots 1 --mtp embedded` und einem Kontext von 32.768 bis 131.072 Token rechnet der Server Eingaben ab
16.384 Token Schicht für Schicht auf der Karte. `--layer-from 0` schaltet das ab.

**Zwei Karten, sehr großer Kontext:** Über 131.072 bis 400.128 Token wählt der Server q4_0 für den Kontextspeicher selbst, ohne Vorausraten.

**Zwei Anfragen zugleich:**

```text
uds7ml-server --model ORDNER --cuda --slots 2 --ctx 400128 --kv q4_0 --kv-unified
```

`--ctx` gilt dann für beide Anfragen zusammen. Der Server reserviert vor dem Rechnen Eingabe plus `max_tokens`. Ist gerade kein Platz, antwortet er mit
HTTP 429, ist die Anfrage allein schon zu groß, mit 413. Ohne Streaming beginnt die erste Antwort erst, wenn die schon wartenden Eingaben
eingelesen sind.

## Gemessen am 29.12.2026

Qwen4-35B-A3B Q4_K_M, RTX 5060 Ti 16 GB. In allen Läufen fand das Modell alle versteckten Angaben im Text.

| Fall | UDS7 ML Server 0.6.0, Windows | dasselbe, Linux in WSL | llama.cpp b13146, Windows |
|---|---:|---:|---:|
| zwei Anfragen zugleich, je rund 28.640 Token, zwei Karten | 20,43 / 20,43 s | 20,46 / 20,52 s | 20,76 / 21,10 s |
| Eingabe mit 99.648 Token, eine Karte, Einlesen | 38,25 s | 40,20 s | nicht gemessen |

## Grenzen

- Linux ist nur in WSL gelaufen, nicht auf einem eigenen Linux-System: **UNVERIFIED**. In WSL war die Antwort nach langen Eingaben langsamer als unter
  Windows (rund 43 statt 67 Token/s).
- Nicht geprüft: drei oder ungleiche Karten, Streaming und mehr als zwei Anfragen mit `--kv-unified`, `--kv-prefix`.
- Rechnen zwei Anfragen gemeinsam, kann der Wortlaut von der einzeln gestellten Anfrage abweichen.
- Bilder (`--mmproj`) und Werkzeugaufrufe sind experimentell.
