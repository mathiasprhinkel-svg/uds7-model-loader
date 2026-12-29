# Änderungen

## 0.6.0

- **Lange Eingaben viel schneller (Qwen4-35B-A3B Q4_K_M, eine 16-GB-Karte):** Ab 32k Kontext rechnet der Lader lange Eingaben Schicht für Schicht auf
  der Karte. Bei 128k Kontext und rund 130.900 Token Eingabe dauert das Einlesen 51,4 bis 52,3 s statt 1679 s mit 0.5.0. Der Lader wählt die
  Einstellungen bis 128k selbst, `--tempo ggml_schicht_ab=0` schaltet den Weg ab.
- **Preis dafür:** Bei 32k und 64k Kontext antwortet der Lader mit dem neuen Weg auf kurze Fragen langsamer (78,6 bis 80,7 statt 88,2 bis
  93,5 Token/s bei 32k), weil mehr Experten im Arbeitsspeicher liegen.
- **Sehr großer Kontext auf zwei Karten:** Über 128k bis 400.128 Token speichert der Lader K/V in q4_0 und rechnet ohne Vorausraten. Bei 384k
  lag das Einlesen mit 135,3 / 137,4 s nur 0,3 bis 2 % vor von Hand eingestelltem llama.cpp, die Antwort rund 4 % vorn.
- **Nativer Server `uds7ml-server`:** fertiges Programm für Windows und Linux ohne Python, OpenAI-artige Schnittstelle auf 127.0.0.1. Der
  Quelltext gehört nicht zu diesem Repository.
- **Gemeinsamer Kontextspeicher im Server:** Zwei Anfragen teilen sich einen Kontext und rechnen gemeinsam (`--slots 2 --kv-unified`). Zwei
  gleichzeitige Anfragen mit je rund 28.640 Token: 20,3 bis 20,4 s, llama.cpp 20,8 bis 21,1 s. Ohne Streaming beginnt die erste Antwort erst,
  wenn die schon wartenden Eingaben eingelesen sind.
- **Kartenprofile:** `ggml_profil` mit `balanced`, `performance`, `capacity` und `efficient`, dazu `ggml_min_tps` und `ggml_freihalten`.
- **Getrennter MTP-Zusatz für Qwen4:** `uds7modell konvertieren --mtp-basis` prüft den Zusatz gegen die Basis-GGUF.
- **Zuverlässigere Kartenwahl:** Die kurze Tempoprobe bei mehreren Karten rechnet jetzt immer 96 Token je Durchgang. Bisher konnte ein frühes
  Antwortende sie auf wenige Schritte verkürzen, bei Qwen3.6-35B-A3B BF16 fiel die Wahl dadurch auf den langsameren Weg. Der Lader misst
  nach dem Update einmal neu.
- **CPU-Wahl** nach sichtbaren Karten statt nach installierter CUDA-Datei.
- Sechster Patch an llama.cpp (`llama-b13146-schicht.patch`); `nativ_ggml/bau.py` prüft und wendet den ganzen Patchsatz an.
- **Kurze Fragen:** praktisch unverändert. Gegen den letzten Vorabstand lagen drei Modelle zwischen −1,1 und 0 %, alle Antworten wortgleich.
- **UNVERIFIED:** Linux ohne WSL, drei oder ungleiche Karten, Streaming und mehr als zwei Anfragen im gemeinsamen Kontextspeicher, `--kv-prefix`.
  Unter WSL war der Server beim Antworten auf lange Eingaben langsamer als unter Windows (rund 43 statt 67 Token/s).

## 0.5.0

- **Mehrere Grafikkarten:** Mit `--geraet cuda` verteilt der Lader ein Modell auf alle sichtbaren Karten. Er rechnet mögliche Aufteilungen durch,
  misst die besten beim ersten Start kurz nach und merkt sich die Wahl. Mit Kartennummer (`cuda:0`), mit nur einer Karte oder mit eigenen
  Kartenwerten bleibt alles wie in 0.4.0.
- **Zwei Entwurfslängen für Qwen3.8-27B (MTP):** Liegt das Modell ganz auf den Karten, rät der Lader je Schritt 4 Token voraus und nach drei
  vollen Treffern in Folge 7. Gegen feste 3 Token auf zwei RTX 5060 Ti (40 Fragen, je zweimal): Code und Rechnen 76,81 statt 63,90 Token/s,
  Text 47,64 statt 48,30 Token/s, also dort etwas langsamer. Rechnet die CPU mit, bleibt es bei 3 Token wie in 0.4.0.
- **Geänderte Antworten:** 15 der 40 Antworten haben auf zwei Karten einen anderen Wortlaut als mit festen 3 Token, bei gleicher Frage aber
  jedes Mal denselben. `--tempo ggml_mtp_n=3` stellt die frühere Länge ein, `--tempo ggml_mtp=aus` schaltet das Vorausraten ab.
- **Energiedrosselung unter Windows:** Windows 11 bremst Programme ohne sichtbares Fenster. Der Lader schaltet das für den eigenen Prozess ab.
  `--tempo drosselung=an` oder `UDS7MODELL_DROSSELUNG=an` lässt die Drosselung zu, etwa im Akkubetrieb.
- **Kartenwahl:** Eine einzelne gestörte Messung beim ersten Start führt nicht mehr zur falschen Aufteilung.
- Neues Tempo `ggml_mtp_grund`, neue Funktion `u7s_laengen_setzen` in `uds7_spec`, fünfter Patch an llama.cpp
  (`llama-b13146-mtp-entwurfslaenge.patch`).
- Neues Tempo `ggml_karten`, neue Host-Funktionen `u7g_karten_setzen`, `u7g_karten_belegung` und `u7g_karte_tempo`.
- Drei und ungleiche Karten sowie Linux mit mehreren Karten sind UNVERIFIED.

## 0.4.0

- **Geschwindigkeit neu gemessen** am 24.12.2026 auf Karte 0 gegen Ollama 0.40.25, beide Reihenfolgen: Qwen4 Q4_K_M +105,0 % / +65,1 %, Qwen4 mit
  Ringpuffer +55,8 % / +56,8 %, Qwen3.6 UD-Q3_K_S +19,0 % / +17,5 %, Qwen3.8-27B +81,1 % / +80,6 %, Qwen3.6 BF16
  +22,7 % / +25,8 %; BF16 ohne MTP-Spekulation 103,5 % / 105,1 % von Ollama.
- **Schrittgröße für MoE-Modelle ohne Expertencache auf 16-GB-Karten:** 1024, wenn das Modell damit ganz auf der Karte bleibt, sonst
  256, wenn das passt, sonst 128. Qwen3.6-35B-A3B UD-Q3_K_S mit rund 7.630 Token Eingabe auf Karte 0: Einlesen 2262 / 2244 statt
  1705 / 1717 Token/s, Erzeugen gleich schnell.
- **Warnung bei fehlender Bibliothek `uds7_spec`:** Kann ein Modell MTP-Spekulation und fehlt die Bibliothek, meldet der Lader das
  jetzt auf stderr. Bisher stand der Grund nur im Ladestand.
- **Bauanleitung:** `llama-common` und `uds7_spec` gehören zum normalen Bau und sind nicht mehr als experimentell geführt. Der
  vierte Patch (`llama-b13146-moe-bypass.patch`) steht jetzt in der Patchliste.
- **OpenMP unter Windows:** Die Bauanleitung bindet jetzt gegen die LLVM-Laufzeit. Vorher konnte CMake unbemerkt die nicht
  weitergebbare `libomp140.x86_64.dll` von Visual Studio wählen.
- **Ein Ordner genügt:** Der Host `uds7_ggml` wird auch im Ordner von llama.cpp gesucht (`UDS7_GGML_LLAMA`).
- **Fehlende CUDA-Laufzeit:** Der Lader nennt die fehlenden Dateien und ihre Quelle, statt nur keine Karte zu sehen.
- **Linux und macOS:** Der Lader lädt `llama-common` vor `uds7_spec` selbst aus dem Ordner von llama.cpp (UNVERIFIED).
- **Bild, Video und Audio auf dem eigenen Rechenweg:** eigene ggml-Graphen direkt aus UDS7 für `vae_kl`, `vae_wan`, `clip_text`,
  `clip_vision` und `oobleck_vae`, dazu Whisper. Alle rechnen auf der CPU und auf der Karte (CUDA).
- Jede Matrixmultiplikation dieser Graphen akkumuliert in F32, auch auf der Karte.
- Beim Audio-VAE (`oobleck_vae`) rechnet die Karte die transponierte Faltung als Matrixmultiplikation.
- **Genauigkeit auf der Karte:**
  - Der Bezug ist torch mit TF32 auf derselben Karte, und die Grenze liegt bei rel ≤ 5e-3.
  - Bei Whisper müssen argmax gleich sein, und die Logits müssen rel ≤ 5e-3 erreichen.
  - Auf der CPU bleibt es bei 1e-4 (Whisper 1e-3) gegen float32.
- **Messweg `medien-tempo`:** ein Rechenweg je Prozess gegen diffusers bzw. transformers auf demselben Gerät, mit Zeit- und
  VRAM-Wache. Dazu gibt es die Reihe `medien-tempo-reihe` und den Vergleich `medien-tempo-vergleich`.
- README: Abschnitt „Bild, Video und Audio“ mit den Messungen auf CPU und Karte und den offenen Punkten.
- Abhängigkeit `tokenizers` auf `>=0.20,<1.0` begrenzt (Extras `chat` und `pruefen`). Mit der Vorabfassung 1.0.0 fehlt
  `pre_tokenizers.ByteLevel`.

## 0.3.0 – Vorschau

Diese Fassung ist der Release-Kandidat 0.2.5rc1 mit unverändertem Programmcode; eine Fassung 0.2.5 erscheint nicht.

- **PyTorch ist optional:** die Grundinstallation braucht nur NumPy; der Rechenweg ggml läuft ohne PyTorch. Der eigene
  Python-Rechenweg und einige Gegenproben brauchen den Zusatz `uds7modell[torch]`.
- **Expertencache-Simulator:** `uds7modell expertencache` spielt Expertenzugriffe gegen Verdrängungsregeln (ClassLRU wie
  llama.cpp, LRU, Zerfall, Kontextgewicht, Belady als Grenze) mit Vorabladen; native Fassung als eigene Bibliothek
  `nativ_expertencache/` (`uds7_expertencache.dll` / `libuds7_expertencache.so`), getrennt vom Inferenz-Host.
- **Erzeugungsschritt als CUDA-Graph** im eigenen Rechenweg für Qwen3.5/3.6-MoE (`--tempo graph=karte`, nur mit
  `experten_tabelle=karte`); `einbettung=rechner` hält die Einbettung im Arbeitsspeicher und spart Kartenspeicher.
- **Ringpuffer für Qwen4:** mit `ggml_moe_quelle=ring` gelten Vorwärmen 512 und Cache-Reserve 1024 MiB als Vorgabe, wo nichts
  gesetzt ist; der private Speicher sinkt gegenüber 0.2.4 etwa auf die Hälfte.
- Das Quellpaket enthält jetzt beide nativen CMake-Projekte, die Patches für llama.cpp, Testhilfen und die Dokumentation.
- **Geschwindigkeit neu gemessen** am 19.12.2026 auf Karte 0 gegen Ollama 0.40.23, beide Reihenfolgen: Qwen4 Q4_K_M +78,0 % / +81,2 %, Qwen4 mit Ringpuffer +91,6 % / +59,5 % (Arbeitssatz 2414 / 2417 MiB statt 23101 / 23098 MiB), Qwen3.6 UD-Q3_K_S +17,3 % / +16,5 %, Qwen3.8-27B +86,5 % / +84,8 %, Qwen3.6 BF16 +26,7 % / +28,3 %; BF16 ohne MTP-Spekulation 104,8 % / 105,1 % von Ollama. Die Zeile für Karte 1 vom 12.12.2026 steht nur noch unter den belegten Messwerten.
- Der native Host ordnet BF16-Zeilen direkt um und prüft die Eingabegrößen.
- README: neuer Abschnitt „Bild und Audio (Vorschau)“ mit den belegten Ablage- und Whisper-Messungen und den offenen Rechenwegen.
- Der native ggml-Pfad lädt die GPU-Laufzeit unabhängig von einem vorherigen PyTorch-Import.
- Neue Tests prüfen den Ringpuffer, den Expertencache, den Rechengraphen und den Betrieb ohne importiertes PyTorch.

## 0.2.4 – Vorschau

- **Geschwindigkeit mit Speicherbedarf:** die Tabelle im README nennt je Modell und Weg die VRAM-Spitze und die RAM-Spitze
  (Arbeitssatz) von Lader und Ollama, je Reihenfolge ein Wert; neu gemessen am 14.12.2026 auf Karte 0 (Q3_K_S +23,9 % / +22,2 %,
  Qwen4 +68,2 % / +67,3 %, Qwen3.8-27B +86,5 % / +83,5 %, BF16 +17,4 % / +19,6 %). Die Variante BF16 ohne MTP-Spekulation
  (`ggml_mtp=aus`) ist dabei langsamer als Ollama (98,0 % / 96,6 %) und steht ausdrücklich unter der Tabelle.
- **Bauarten Qwen3-MoE und Qwen2** (`qwen3moe`, `qwen2`): konvertieren, `pruefen --quelle` und `gguf-export`; rechnen nur über den
  Rechenweg ggml (auf der CPU geprüft, Token gleich in 9 von 10 Prompts, der zehnte ein Gleichstand). Tempo gegen Ollama auf der
  Karte ist für diese Bauarten nicht gemessen.
- **Bild- und Audiomodelle ablegen:** 10 Familien (etwa VAE, CLIP, Qwen-Image, BiRefNet, Whisper) aus safetensors oder GGUF nach
  UDS7, bitgleiche Rundreise; `medien-info`, `medien-gegenprobe`. Lesen aller Mitglieder in einem Bibliotheksaufruf (warmer Start
  schneller, mit älterer UDiSCo-Bibliothek der bisherige Weg).
- **Whisper über einen eigenen Rechengraphen auf ggml** direkt aus UDS7 (Host `uds7_ggml` Fassung 19, ohne whisper.cpp):
  `medien-ggml-gegenprobe`; gegen transformers float32 argmax und gierige Folge gleich. Der Sprach-Rechenweg ist unverändert.

## 0.2.3 – Vorschau

- **BF16 nativ über ggml:** Modelle aus einer BF16-Quelle (safetensors) rechnen über den Rechenweg ggml ohne Vorlage-GGUF. Den
  GGUF-Kopf bildet der Lader aus `config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` und
  `chat_template.jinja` wie `convert_hf_to_gguf` von llama.cpp b13146 (`uds7modell ggml-kopf <modell>` ohne `--quelle` legt ihn ab).
  Gilt für Qwen3.5/3.6-MoE und dichtes Qwen3.5/3.8.
- **Host `uds7_ggml` Fassung 18:** Planzeile `V` (geteilte BF16-Quelle, Teile nacheinander gelesen und nativ umgeformt),
  `u7g_karte_kennung` (PCI-Bus-ID der Karte) und `u7g_op_offload_setzen`.
- **MTP-Schicht im erzeugten Kopf:** die MTP-Schicht einer BF16-Quelle (`mtp.*`) geht als nextn-Schicht mit; MoE-Modelle mit
  nextn-Schicht rechnen auf einer Karte mit MTP-Spekulation (`ggml_mtp=aus` für bitgenaue Läufe). An Gleichständen (Top-1 und Top-2
  fast gleich) kann die Spekulation andere Token wählen als der Lauf ohne Spekulation. Entwurfslänge n 3, für Qwen4 (`qwen4exp`) n 1
  (gemessen schneller); `--tempo ggml_mtp_n` setzt sie fest. Der Ladestand nennt beides mit Grund (`mtp_grund`, `mtp_n_grund`).
- **Weitere Vorgaben mit Grund im Ladestand:** Fäden logische Kerne − 4, sobald die CPU mitrechnet; Expertencache auf der Karte nur
  bei einem Kartenbus ab 40 GB/s; `op_offload` aus, wenn Experten ohne Cache im Arbeitsspeicher liegen und der Bus schmaler ist;
  Vorlauf von 40 Token beim Laden (`ggml_vorlauf`).
- **Zählung der Erzeugungsrate wie Ollama und llama.cpp:** das erzeugte Ende-Token zählt mit (`tokens_erzeugt`, `token_je_s`);
  `token_je_s_text` behält die bisherige Zählung. Werte älterer Fassungen sind ohne Ende-Token gezählt.
- Behoben: ein Kopf mit unquantisierten Experten (BF16-GGUF) scheiterte mit „Schicht N ohne GGUF-Blöcke“.

## 0.2.2 – Vorschau

- **Bauart Qwen4** (`qwen4_moe`, GGUF `qwen4exp`, etwa Qwen4-35B-A3B): konvertieren, `pruefen --quelle`, `gguf-export` bytegleich und Rechnen über den Rechenweg ggml. Die Zählung kennt Experten und die Per-Layer-Embedding-Tabelle (aktiv je Token nur die nachgeschlagenen Zeilen); die MTP-Schicht wird abgelegt. Der eigene Python-Rechenweg lehnt Qwen4 mit Grund ab, ebenso eine safetensors-Quelle.
- `uds7modell info` und das Manifest nennen die Rechenwege einer Bauart (`bauart.rechenwege`).
- **Schichtteilung dichter Modelle:** Host `uds7_ggml` Fassung 17 (`u7g_gpu_schichten_setzen`); der Lader zählt den Bedarf von K/V-Cache und rekurrenten Zuständen und legt so viele Schichten auf die Karte, wie mit Kontext und Reserve passen (`--tempo ggml_gpu_schichten` setzt die Zahl fest). Vorher lud ein dichtes Modell, das knapp nicht passte, über die Karte hinaus (Qwen3.8-27B auf 16 GB: 3,10 statt 34,44 Token/s).
- **Vorgaben:** Rechenweg ggml, wenn Host, llama.cpp und GGUF-Kopf gefunden werden (sonst der eigene Weg mit Grund); MTP-Spekulation (n 3) für dichte Modelle mit MTP-Schicht (`ggml_mtp=aus` für bitgenaue Läufe; an Gleichständen kann die Spekulation andere Token wählen); bei Schichtteilung logische Kerne − 4 Fäden.
- Geprüft am echten Qwen4-35B-A3B (GGUF Q4_K_M, Ollama): 135 Dateien unter 2 GiB, Rundreise und `pruefen --quelle` bitgleich, `gguf-export` schreibt die Quelle bytegleich zurück (SHA-256 gleich). Rechenweg ggml auf der CPU: Token und argmax aus UDS7 gleich der Rechnung aus der GGUF-Datei, Logits nicht bitgleich (größte Abweichung 11,8 % des größten Logits), weil llama.cpp aus der Datei die Q4_K-Gewichte für die CPU umpackt (`CPU_REPACK`) und aus UDS7 nicht.
- README: Geschwindigkeit als Tabelle je Modell (UDS7 und Ollama, Karte, Datum, Fassung des Laders). Qwen4 +36,1 % / +36,8 %, Qwen3.6 Q3_K_S +9,6 % / +9,6 % mit den Vorgaben von 0.2.2.
- **Vorgabe `ggml_abbild`:** Tensoren im Arbeitsspeicher (Experten, `per_layer_token_embd`) werden beim Laden kopiert, wenn danach 16 GB frei bleiben (`ggml_abbild_reserve_gb`), sonst aus der Datei abgebildet und vorher einmal gelesen; Grund im Ladestand (`abbild_grund`). Vorher war das Abbild die Vorgabe: bei leerem Dateicache las die erste Runde die Experten erst von der Platte (Qwen4 +2,7 % / +0,6 % statt +36 %).
- Tests: neue Testdateien `test_uds7modell_qwen4exp.py` und `test_uds7modell_ggml_teilung.py`.

## 0.2.1 – Vorschau

- **Bauart Qwen3.5 dicht** (`qwen3_5`, GGUF `qwen35`) im eigenen Python-Rechenweg: dichte Modelle der Reihe Qwen3.5/3.8 (etwa
  Qwen3.8-27B) mit Gated DeltaNet und Gated Attention wie die MoE-Bauart, dazu dichtes SwiGLU-MLP. Gebundene Einbettung ohne
  `output.weight` wird angenommen; die MTP-Schicht (`blk.N.nextn.*`) wird abgelegt, aber nicht gerechnet. Ein Kopf mit
  Expertentensoren wird mit Grund abgelehnt (dafür bleibt `qwen3_5_moe`).
- **Q4_K** ist jetzt entpackbar (Python-Rechenweg und `--quantisiert`), bitgleich zur Entpackung von ggml; vorher wurde Q4_K nur
  als Block durchgereicht.
- Zählung: bei dichten Bauarten ist `parameter_aktiv` die Zahl der gerechneten Parameter (ohne Bild- und MTP-Teil).
- Geprüft am echten Qwen3.8-27B (GGUF Q4_K_M, Ollama): Konvertierung mit `--quantisiert` in 18 Dateien unter 2 GiB, Rundreise und
  `pruefen --quelle` bitgleich, `gguf-export` schreibt die Quelle bytegleich zurück (SHA-256 gleich). Rechenweg ggml auf der CPU:
  Token und argmax aus UDS7 gleich der Rechnung aus der GGUF-Datei, Logits nicht bitgleich (Urteil OFFEN): beim Laden aus der Datei
  packt ggml die Q4_K-Gewichte für die CPU um (`CPU_REPACK`, `q4_K_8x8`), beim Laden aus UDS7 nicht – zwei verschiedene
  Rechenkerne auf denselben Bytes.
- **Gleichstandsregel in `logits-vergleich`** (Schema `uds7modell.logits-vergleich/2`): eine Token-Abweichung zählt als Gleichstand,
  wenn im Bezug an dieser Stelle Top-1 und Top-2 sowie Top-1 und der Token der Probe enger beieinander liegen als die größte
  Logit-Abweichung des Schritts; der Vergleich des Prompts endet dort (Prompt-Urteil GLEICHSTAND). Unter der Hälfte der Schritte
  des Bezugs bleibt der Prompt OFFEN, jede andere Abweichung HALT; die Gesamturteile bleiben PASS, OFFEN und HALT. Beleg:
  Qwen3.5-2B, CPU gegen CUDA am selben Rechner, 2 × 32 Schritte – ein Tausch von Top-1 und Top-2 in Schritt 30 war vorher HALT,
  jetzt GLEICHSTAND nach 31 Schritten.
- Tests: neue Testdatei `test_uds7modell_qwen35_dicht.py`; Q4_K in den Entpacktests gegen ggml; Gleichstandsregel in
  `test_uds7modell_gegenprobe.py` mit einem Auszug eines echten Logit-Paars (`tests/gegenprobe_auszug.py`).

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
