# Änderungen

## 0.2.0 – Vorschau

- **Teilarchive:** keine Datei eines konvertierten Modells über `--max-datei` (Vorgabe 2 GiB − 64 MiB = 2.080.374.784 B, unter der
  Dateigrenze von GitHub Releases; mindestens 1 MiB). Größere Tensoren liegen in Byte-Bereichen, je Teil ein Archiv, Experten an
  Expertengrenzen geteilt; nach dem Schreiben wird jede Datei gegen die Grenze gezählt und die Rundreise über alle Teile geprüft.
  Rohe Teile beginnen an einem Vielfachen von 64 KiB in ihrer Datei.
- **Ablageformat `uds7modell/2`:** je geteiltem Tensor die Teile (Archiv, Mitglied, Versatz, Bytes, SHA-256) und die SHA-256 des
  Ganzen, `max_datei` im Manifest. Modelle im Format `uds7modell/1` bleiben lesbar; das UDS7-Format selbst ändert sich nicht.
- Lader, Pager und `pruefen` setzen geteilte Tensoren aus den Teilen zusammen und prüfen sie (SHA-256 je Teil und des Ganzen).
- **Rechenweg ggml, Host `uds7_ggml` Fassung 16** (vorher 13):
  - Fassung 14: Zeitmessung je Rechenschritt (Tempo `ggml_zeit`, Vorgabe aus; ausgeschaltet bleibt der Weg unverändert).
  - Fassung 15: Modelle aus einer BF16-Quelle (safetensors) über den Host; der GGUF-Kopf wird aus einer Vorlage desselben
    Grundmodells gebildet (`ggml_hf`), die nötigen Umformungen (BF16 → F32, Normen, Reihenfolge der V-Köpfe) rechnet der Host.
  - Fassung 16: Tensoren aus Teilarchiven; liegen die Teile roh und ausgerichtet, legt der Host sie als Ansichten nacheinander in
    einen Adressbereich (Windows VirtualAlloc2/MapViewOfFile3, Linux mmap MAP_FIXED – unter Linux nicht ausgeführt), sonst kopiert
    er sie Teil für Teil.
- Rechenweg ggml: Geräte `vulkan[:N]` und `cpu` neben `cuda[:N]`. Die Art bestimmt der Ordner von llama.cpp; `vulkan` verlangt
  `ggml-vulkan`, `cpu` rechnet nur, wenn ggml keine Karte sieht – beides wird vor dem ersten gelesenen Tensor geprüft.
- Rechenweg ggml: die Zahl der Expertenschichten im Arbeitsspeicher (`cpu_moe`) wird aus den Tensorgrößen gegen den freien
  Kartenspeicher gewählt, ohne Eingabe-Einbettungen und ohne nicht geladene MTP-Schicht; vorher ergab die Wahl für Modelle ohne
  Expertenablage je Schicht immer 0.
- Neue Befehle:
  - `gguf-export`: schreibt die GGUF-Quelle eines konvertierten Modells bytegleich aus UDS7 zurück (auch aus Teilarchiven), prüft
    die SHA-256 gegen das Manifest und veröffentlicht die Datei erst danach.
  - `gguf-auszug`: reine Text-GGUF aus einer GGUF mit Bild- und MTP-Teil (etwa Qwen3.5 aus Ollama) in der Benennung von llama.cpp;
    Text-Tensoren bitgleich, Herkunft mit SHA-256 je Tensor.
  - `logits-lauf` und `logits-vergleich`: Logits und Token der ersten Schritte je Gerät (wahlweise zugleich aus der GGUF-Datei über
    denselben Host) und ihr Vergleich mit dem Urteil PASS (bitgleich), OFFEN (Token und argmax gleich) oder HALT; Exitcode 0 nur
    bei PASS, eine Toleranz nur auf ausdrückliche Angabe.
- Tests: neue Testdateien für Teilarchive, Zeitmessung, BF16 über ggml, Gerätewahl, GGUF-Auszug, Rückweg und Logit-Vergleich.
- Paket: Lizenz als SPDX-Ausdruck (PEP 639, setuptools ab 77); Wheel und sdist enthalten `LICENSE` und `THIRD-PARTY-NOTICES.md`
  (MIT-Hinweis für die aus ggml übernommenen Tabellen in `quanten.py`).

## 0.1.0 – Vorschau (erste Veröffentlichung)

- Konverter BF16 (safetensors-Ordner, GGUF) und quantisierte GGUF → UDS7 gchunk mit dem Profil Lesezeit, bitgleiche Rundreise,
  SHA-256 je Tensor, native Prüfakte je Archiv.
- Ablageformat `uds7modell/1` (Manifest, Tensorarchive, Expertenarchive je Schicht, Begleitdateien der Quelle samt Lizenztext).
- Lader mit Pager (RAM- und Kartengrenze), Bauart Qwen3.5/3.6-MoE, Chat-Vorlage und Tokenizer der Quelle.
- Rechenweg ggml: Host `uds7_ggml` (Fassung 13) und Patchsatz für llama.cpp b13146 (Stellen 1–10 und Graph-Schlüssel), Bauanleitung
  für Windows und Linux.
- Befehlszeile `uds7modell` (bibliothek, konvertieren, info, pruefen, antworten, benchmark, speicher, ggml-kopf), Benchmark mit
  Ollama-Vergleich.
- UDS7 ausschließlich über die native Bibliothek des UDiSCo-Werkzeugs (ab 1.29.0; Exportnamen `udisco_*` und die älteren
  `zenith_*` bis 1.42.x werden beide gefunden).

Die Fassung entspricht dem Entwicklungsstand des Moduls im Ursprungsprojekt vom 11.12.2026 (dort als 0.9.0 geführt); die
Nummerierung des Repositorys beginnt neu bei 0.1.0.
