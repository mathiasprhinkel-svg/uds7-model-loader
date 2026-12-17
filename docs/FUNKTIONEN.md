# Funktionen

## Befehlszeile `uds7modell` (bzw. `python -m uds7modell`)

| Befehl | Wirkung |
|---|---|
| `bibliothek` | native Bibliothek: Pfad, Stand, Kartenweg, Prüfakte, Lese- und Schreibstufen; ohne Bibliothek die Meldung mit dem Download |
| `konvertieren QUELLE ZIEL` | BF16-Quelle oder GGUF → UDS7-Modell. Optionen: `--name`, `--lizenz`, `--repo`, `--revision`, `--pruefsummen`, `--schichten 0,1` (Ausschnitt, nicht ladbar), `--ohne-pruefakte`, `--merker DATEI.uds7`, `--faeden N`, `--quantisiert` (GGUF-Blöcke unverändert übernehmen; entpackbar für den eigenen Rechenweg Q8_0/Q6_K/Q4_K/IQ3_XXS/IQ3_S/IQ4_XS, übrige K- und Q-Typen nur über ggml), `--begleit-aus ORDNER` (GGUF: Tokenizer und Vorlage aus dem Herstellerordner, gegen die GGUF geprüft), `--max-datei BYTES` (keine Datei des Modells darüber, Vorgabe 2 GiB − 64 MiB = 2080374784, mindestens 1 MiB; größere Tensoren in Teilarchiven). Exitcode 1, wenn das Urteil nicht `PASS` ist |
| `info ORDNER` | Manifest und Beleg in Kurzform, dazu die Rechenwege der Bauart (`eigen`/`ggml`; Qwen4 nur `ggml`, ab 0.10.2; Qwen3-MoE `qwen3moe` und Qwen2/2.5 `qwen2` nur `ggml`, unveröffentlicht) |
| `pruefen ORDNER [--quelle Q]` | Rundreise; mit Quelle zusätzlich bytegleich gegen sie |
| `antworten ORDNER --prompt TEXT` | eine Antwort (Streaming auf stdout, Zahlen auf stderr; `--json` mit allen Zählern). Optionen: `--system`, `--raw`, `--stop`, `--temperature` (Vorgabe 0), `--top-k`, `--top-p`, `--num-predict`, `--num-ctx`, `--seed`, `--think an/aus`, `--geraet cpu/cuda:N`, `--tempo SCHLÜSSEL=WERT` |
| `benchmark ORDNER --aus DIR` | mehrachsige Messung. Optionen: `--quelle`, `--prompt` (mehrfach), `--wiederholungen`, `--ollama MODELL` (mehrfach), `--ollama-host`, `--karte N`, `--ohne-lesezeit` und die Optionen von `antworten` |
| `speicher GGUF [--aus DATEI]` | Speicherbedarf aus der GGUF-Tensortabelle (nur der Kopf wird gelesen): je Gruppe und Typ Tensoren, Werte, GGUF-Bytes (Graphweg, alles als Blöcke) und Bytes, wie der heutige Lader sie auf die Karte legt; je Token gelesene Gewichte; `--aus` schreibt das vollständige JSON mit allen Tensoren |

| `ggml-kopf ORDNER --quelle GGUF [--ziel DATEI] [--ohne-sha]` | Rechenweg ggml: GGUF-Kopf eines Modells ohne `quelle/gguf_kopf.bin` aus der Quelle als `ggml-kopf.uds7` ablegen (Quelle per SHA-256 gegen das Manifest, Tabelle gegen das Manifest geprüft, Rücklesen) |
| `gguf-auszug QUELLE ZIEL [--herkunft DATEI]` | nur-Text-GGUF aus einer GGUF mit Bild- und MTP-Teil (Ollama qwen35) in der Benennung von llama.cpp: `v.*`, `mm.*`, `mtp.*` weggelassen, `blk.N.ssm_dt` → `blk.N.ssm_dt.bias`, `rope.dimension_sections` auf 4 Einträge aufgefüllt, `attention.head_count_kv` (Liste je Schicht) als eine Zahl; Text-Tensoren bitgleich, Rücklesen mit SHA-256 je Tensor; Herkunft als JSON (Vorgabe `<ziel ohne .gguf>.herkunft.json`); vorhandenes Ziel oder vorhandene Herkunft: Exitcode 2 (`auszug.nur_text`) |
| `gguf-export ORDNER ZIEL` | Rückweg: die GGUF-Quelle eines aus GGUF konvertierten Modells bytegleich schreiben (Kopf aus der Begleitdatei, Tensoren an ihren Versätzen, auch aus Teilarchiven, Nullbytes dazwischen); SHA-256 gegen die Quelle im Manifest, vorher nichts veröffentlicht; Expertenablage, Ausschnitt oder vorhandenes Ziel: Exitcode 2 (`rueckweg.gguf_aus_uds7`) |
| `logits-lauf ORDNER AUS [--geraet G] [--schritte N] [--gguf DATEI] [--prompt TEXT]…` | Rechenweg ggml: Logits (float32) und Token der ersten Schritte (Vorgabe 32, gierig, zwei feste Prompts) je Gerät als `AUS.npz`/`AUS.json`; mit `--gguf` dieselbe Rechnung aus der GGUF-Datei über denselben Host, bitgenau verglichen; vorhandene Ausgabe: Exitcode 2 (`gegenprobe.logits_lauf`) |
| `logits-vergleich BEZUG PROBE [--toleranz R]` | Probe gegen Bezug: PASS (bitgleich), OFFEN (Token und argmax gleich, ohne Toleranz) oder HALT (andere Token oder argmax außer an einem Gleichstand, `rel_max` über der Toleranz). Gleichstand: wählt die Probe an einer Stelle einen anderen Token und liegen im Bezug dort Top-1 und Top-2 sowie Top-1 und der Token der Probe enger beieinander als die größte Logit-Abweichung dieses Schritts, endet der Vergleich des Prompts mit diesem Schritt (Prompt-Urteil GLEICHSTAND, Felder `verglichen` und `gleichstand`); unter der Hälfte der Schritte des Bezugs (16 von 32) ist der Prompt OFFEN. Schema `uds7modell.logits-vergleich/2`; Exitcode 0 nur bei PASS; verschiedene Modelle oder Prompt-Token: Exitcode 2 (`gegenprobe.logits_vergleichen`) |
| `medien-info ORDNER` bzw. `medien-info --bauarten` | Bild-/Audiomodell: Familie, Art, Komponenten mit Tensorzahl und Bytes, dtypes, Zählung, Grund für den offenen Rechenweg ggml; `--bauarten` listet die bekannten Bild-/Audiobauarten (`medien.info`) |
| `medien-gegenprobe ORDNER --quelle Q [--seed S] [--groesse N] [--faeden F]` | dasselbe Modell aus der safetensors-Quelle (`safetensors.torch.load_file`) und aus UDS7 im Rechenprogramm des Modells rechnen (VAE: diffusers `AutoencoderKL`/`AutoencoderOobleck` dekodieren; CLIP-Text: transformers `CLIPTextModel`), Ausgabe bitgenau verglichen, Ladezeit beider Wege und Rechenzeit; Exitcode 0 nur bei PASS (`medien.gegenprobe`) |
| `medien-ggml-gegenprobe ORDNER [--gewichte f16\|f32]… [--seed S] [--groesse N] [--faeden F] [--max-neu N] [--host DLL] [--llama ORDNER]` | Whisper aus UDS7 über den eigenen ggml-Rechenweg (Host Fassung 19) gegen transformers float32: Merkmale, Kodierer, Logits eines festen Schritts, gierige Folge, F16 gegen F32; Exitcode 0 nur bei PASS aller Gewichtsarten |

Globale Optionen: `--bibliothek PFAD`, `--json`, `--version`. Exitcode 2 bei einem Fehler mit Grund (Quelle, Format, Bibliothek).

## Python-API (Auszug)

| Aufruf | Rückgabe |
|---|---|
| `konverter.konvertieren(quelle, ziel, *, name, lizenz, repo, revision, pruefsummen, schichten, pruefakte, merker, faeden, fortschritt, quantisiert, begleit_aus, max_datei)` | Beleg (dict), mit `max_datei` (Grenze, größte Datei, eingehalten, geteilte Tensoren) |
| `konverter.begleit_pruefen(quelle, ordner)` | Begleitdateien aus dem Herstellerordner und ihre Prüfung gegen die GGUF-Metadaten |
| `konverter.rundreise_pruefen(ordner, quelle=None)` | Tensoren, Expertentensoren, geteilte Tensoren und Teile, `bitgleich`, Dauer |
| `konverter.teil_bereiche(bytes, teil, einheit=1, ausrichtung=1)`, `konverter.dateien_zaehlen(ordner, max_datei)` | Byte-Bereiche der Teile (Vielfache von Einheit und, wo es passt, Ausrichtung); Dateien gegen die Grenze |
| `konverter.roh_ausgerichtet_packen(pfad, mitglied, daten)`, `nativ.Archiv.lage(mitglied)` | roher Teil an 64 KiB ausgerichtet (Füllmitglied); Lage je Chunk (Rohbytes, gespeichert, Versatz, Art) wie der Host sie liest |
| `ablage.max_datei_pruefen(n)`, `ablage.teil_rohbytes(max_datei)`, `ablage.teile(eintrag)`, `ablage.teile_pruefen(eintrag, archive)` | Grenze prüfen, Teilgröße, Teile eines Tensoreintrags, Aufbau der Teile prüfen |
| `ablage.Uds7Modell(ordner)` | Leser: `manifest`, `numpy(name)`, `roh_in(name, ziel)`, `geteilt(name)`, `torch(name)`, `datei(name)`, `ablage(schicht)` (Schema 1 und 2) |
| `lader.laden(ordner, *, geraet='cpu', tempo=None)` | `GeladenesModell` mit `antworten(nachrichten, *, optionen, teilstueck)`, `pager`, `netz`, `tok`, `close()` |
| `lader.ExpertenPager(modell, *, ram_experten, karte_experten, lese_faeden, kartenweg)` | Pager mit `holen(schicht, experten, geraet)` und `info()` |
| `benchmark.messen(ordner, *, aus, …)` | Messprotokoll (dict) mit den Pfaden der JSON- und Markdown-Datei |
| `nativ.packen`, `nativ.Archiv`, `nativ.pruefakte`, `nativ.info` | Zugang zur nativen Bibliothek |
| `quanten.entpacken_np(dtype, roh)`, `quanten.entpacken_torch(dtype, roh, form, *, ziel_dtype, bloecke_je_teil)` | GGUF-Blöcke entpackt (float32 bzw. `ziel_dtype`), bitgleich zu ggml |
| `lader.GgufGewichte(quelle, pager=None, *, geraet, entpackt=torch.float16)`, `lader.quell_gewichte(quelle, geraet)` | Gewichte aus GGUF-Blöcken (konvertiert oder direkt aus der GGUF) |
| `ggml.laden(ordner, *, geraet, tempo)`, `ggml.kopf_ergaenzen(ordner, gguf, *, ziel)`, `ggml.kopf_laden(m, pfad=None)`, `ggml.plan(m)`, `ggml.tabelle_pruefen(m, kopf)`, `ggml.cpu_moe_waehlen(m, bytes, frei, reserve_gb)`, `ggml.host(pfad, llama_ordner)`, `ggml.geraet_lesen(geraet)`, `ggml.backend_pruefen(art, ordner)`, `ggml.cpu_pruefen(karten)`, `ggml.abbild_bytes(eintraege, cpu_moe)`, `ggml.abbild_waehlen(vorgabe, abbild_b, ram_frei, reserve_b)`, `ggml.abbild_vorwaermen(pfade)` | Rechenweg ggml: `GgmlModell` (Vertrag von `GeladenesModell`), Kopf, Plan, Prüfung, Platzierung, Host, Gerätewahl (cuda[:N], vulkan[:N], cpu), Kopie oder Datei-Abbild der Tensoren im Arbeitsspeicher (Vorgabe `ggml_abbild`, Reserve 16 GB, Grund `abbild_grund`) |
| `auszug.nur_text(quelle, ziel)`, `rueckweg.gguf_aus_uds7(ordner, ziel)`, `gegenprobe.logits_lauf(ordner, aus, *, geraet, gguf)`, `gegenprobe.logits_vergleichen(bezug, probe, *, toleranz)` | nur-Text-GGUF in der Benennung von llama.cpp mit Herkunft je Tensor; Rückweg UDS7 -> GGUF bytegleich (SHA-256 gegen die Quelle); Logit-Gegenprobe je Gerät mit Urteil PASS/OFFEN/HALT, je Prompt auch GLEICHSTAND |
| `medien.zustand(ordner, *, komponente, praefix, ohne_praefix, entpacken, geraet, dateien_pruefen, faeden, weg, vorlesen)`, `medien.namen(...)`, `medien.info(ordner)`, `medien.gegenprobe(ordner, quelle, *, seed, groesse, faeden)` | Bild-/Audiomodelle: Zustand (Name → torch-Tensor; Vorgabe `weg="schnell"`: je Mitglied nativ in einen vorab belegten Puffer, SHA-256 je Chunk und Mitglied in der Bibliothek, `weg="python"` zusätzlich SHA-256 je Tensor; nur eine Komponente oder ein Präfix, der Rest bleibt ungelesen; GGUF-Blöcke roh oder entpackt; `dateien_pruefen` prüft vorher die SHA-256 der berührten Archive), Übersicht, Gegenprobe gegen die Quelle |
| `bauarten.medien.erkennen(namen, metadaten)`, `bauarten.medien.FAMILIEN`, `bauarten.art(modul)`, `bauarten.ist_medien(modul)` | Bild-/Audiobauart an Tensornamen und GGUF-Architektur; Register der Familien; Art einer Bauart |
| `bauarten.qwen3moe`, `bauarten.qwen2` (`experten_regel`, `zaehlung(konfiguration, formen)`), `bauarten.nur_ggml` (`schichten_pruefen`, `moe_pruefen`, `dicht_pruefen`, `zaehlung`) | Bauarten nur Rechenweg ggml: Prüfung der GGUF (Schichten gegen `block_count`, Experten und Router je Schicht, MoE-Kopf in dichter Bauart abgelehnt) und Zählung aus den Tensorformen |
| `medien_ggml.WhisperGgml(ordner, *, gewichte, faeden, host, llama)` mit `.merkmale(signal)`, `.kodieren(mel)`, `.logits(ids, *, nur_letzte)`, `.gierig(mel, *, max_neu)`, `.zahlen()`; `medien_ggml.whisper_plan(m)`, `log_mel(signal, vorverarbeitung)`, `mel_filter(n_fft, n_mels, rate)`, `WhisperTokenizer`, `referenz_whisper(...)`, `vergleichen(...)`, `gegenprobe_whisper(ordner, *, gewichte, seed, groesse, faeden, max_neu, host, llama)` | eigener Rechenweg ggml für Whisper direkt aus UDS7 (Host Fassung 19): Kodiererausgabe [n_audio, d], Logits [n, n_vocab], gierige Folge mit Text und kleinstem Abstand Top-1/Top-2; Gegenprobe mit Abständen, Zeiten, Urteil je Gewichtsart (`TOLERANZ`) |
| `speicher.zaehlen(gguf)`, `speicher.gruppe_von(name, linear)` | Zählung (dict, Schema `zenith.uds7modell.speicher/1`) bzw. Gruppe eines GGUF-Tensornamens |

## Antwort (`GeladenesModell.antworten`)

Felder:
- `text`, `tokens_prompt`, `tokens_antwort`, `dauer_s`, `fertig_grund` (`stop` oder `length`) – Vertrag der Modellschnittstelle;
- `prompt_s`, `erzeugen_s`, `prefill_token_je_s`, `token_je_s`;
- `prompt` (Vorlage und Grund eines Rückfalls), `optionen_ignoriert`, `laden_s`;
- `pager`.

Optionen mit den Ollama-Namen: `temperature` (≤ 0 gierig), `top_p`, `top_k`, `num_predict` (Vorgabe 512, ≤ 0 bis `num_ctx`),
`num_ctx` (Vorgabe 4096; ein längerer Prompt wird abgelehnt, nicht gekürzt), `stop`, `seed`, `think` (`enable_thinking` der
Vorlage), `raw` (Prompt ohne Vorlage).

## Pager-Zähler (`pager`)

Unter `pager` stehen `antwort` (die ganze Antwort mit Trefferquoten), `prefill`, `erzeugen`, `je_token` (Erzeugen geteilt durch
die erzeugten Token: `experten_gelesen`, `karte_geladen`, `bytes_gepackt`, `bytes_entpackt`, `bytes_karte`) und `gesamt` (seit
dem Laden, mit Belegung und Grenzen).

| Zähler | Bedeutung (Kurzname in Klammern) |
|---|---|
| `anfragen` | angefragte Experten (je Schicht und Schritt die Vereinigung der Routen) |
| `karte_treffer` | im Kartenspeicher gefunden (`kc_treffer`) |
| `ram_treffer` | im RAM gefunden (`ram_treffer`) |
| `experten_gelesen` | aus der Ablage gelesen (`experten_gelesen`) |
| `karte_geladen` | zur Karte gebracht (`kc_geladen`) |
| `karte_verdraengt`, `ram_verdraengt` | aus der Stufe verdrängt (`kc_verdraengt`, `verdraengt`) |
| `bytes_gepackt` | gelesene gespeicherte Bytes (beim Kartenweg der Kartenpuffer) |
| `bytes_entpackt` | dekodierte BF16-Bytes |
| `bytes_karte` | zur Karte übertragene Bytes (`kc_bytes`) |
| `lade_sekunden` | Zeit im Pager (`lade_sekunden`) |
| `dekodier_s_cpu`, `dekodier_s_karte` | Dekodierzeit auf der CPU (Bibliothek) bzw. im Kartenkern |
| `trefferquote_karte`, `trefferquote_ram` | Karte: Treffer je Anfrage; RAM: Treffer je Anfrage, die nicht auf der Karte war |
| `dekodier_mb_je_s`, `lade_mb_je_s` | entpackte Bytes je Sekunde Dekodierzeit bzw. Pagerzeit derselben Messung (MB = 10^6 Bytes) |

## Tempo (`tempo`)

| Schlüssel | Vorgabe | Wirkung |
|---|---|---|
| `ram_anteil`, `ram_hoechstens_gb`, `ram_reserve_gb` | 0,4 · 24 · 16 | RAM-Grenze |
| `ram_experten` | gerechnet | feste Zahl Experten im RAM (0 = keine); beim Kartenweg cuda als Betrag für die gepackte RAM-Stufe (Zahl × Expertengröße in Bytes) |
| `karte_experten` | gerechnet | feste Zahl Experten auf der Karte (nur mit Karte) |
| `karte_abstand_gb` | 2,5 | freier Kartenspeicher, der bleibt (wie `kartencache_abstand_gb`) |
| `lese_faeden` | 8 | parallele Lesefäden des Pagers |
| `kartenweg` | `aus` | `cuda`: BXF2-Chunks gespeichert sammeln, komprimiert auf die Karte, dort dekodieren (nur mit CUDA-Gerät); `nachbildung`: derselbe Kern auf dem Rechner |
| `rechnen` | `float32` | `bfloat16` wählbar |
| `experten_rechnen` | `torch` | `kern`: Experten mit dem Quant-Kern der Kartenbibliothek direkt auf den GGUF-Blöcken (Q8_0, IQ3_XXS, IQ3_S, IQ4_XS, ab UDiSCo 1.42.7 auch Q6_K; nur GGUF-Quelle und CUDA-Gerät); andere Blocktypen über torch. `buendel`: wie `kern`, beim Erzeugen aber geroutete und geteilter Experte einer Schicht in zwei Kartenstarts (UDiSCo ab 1.42.6); Prefill wie `kern` |
| `dicht_rechnen` | `torch` | `kern`: dichte Schichten mit dem Quant-Kern direkt auf den float16-/bfloat16-Gewichten ohne Umwandlungskopie (nur CUDA-Gerät, UDiSCo ab 1.42.4); bis 8 Eingabezeilen, Prefill und andere Fälle über torch |
| `dicht_als` | `entpackt` | `bloecke` (nur GGUF-Quelle und `dicht_rechnen=kern`): blockquantisierte dichte Gewichte (Q8_0, Q6_K) bleiben in ihren GGUF-Blöcken auf der Karte statt als float16; der Quant-Kern rechnet bis 64 Eingabezeilen direkt darauf (bis 8 Kernstarts zu 8 Zeilen), im Prefill wird die Schicht für den Schritt entpackt. Die Einbettung entpackt nur die Zeilen der Token (float32 wie ggml get_rows). Typen, die die Bibliothek nicht rechnet (Q6_K vor UDiSCo 1.42.7), bleiben entpackt -- außer der Einbettung |
| `experten_tabelle` | `aus` | `karte` (nur mit `experten_rechnen=buendel` und `kartenweg=aus`, Kartenbibliothek ab UDiSCo 1.42.8): ganze MoE-Schichten liegen fest auf der Karte (je Rolle gate/up/down ein Puffer [Experten, Schritt]); beim Erzeugen liest das Bündel die Nummern und Gewichte des Routers und die Adressen der Experten aus einer Tabelle auf der Karte, ohne Abgleich mit dem Rechner je Schicht. Fest werden Schichten, deren Typen der Kern rechnet, solange die Kartengrenze (`karte_experten`) reicht; die übrigen laufen wie bisher über die LRU. Ein Fehlerwort auf der Karte (Bit 1 Nummer außerhalb, Bit 2 Experte fehlt) wird einmal je Antwort geprüft; ist es gesetzt, ist die Antwort verworfen (`fehler.TabellenFehler`). Gewinn nur mit allen Schichten fest (gemessen M4 c: `karte_experten` = Schichten × Experten, beim Qwen3.6 Q3_K_S 10240) |
| `fest_schichten` | – | Obergrenze der festen Schichten für `experten_tabelle=karte` (ganze Zahl ab 0; ohne Angabe so viele, wie die Kartengrenze fasst) |
| `graph` | `aus` | `karte` (nur Rechenweg eigen, nur mit `experten_tabelle=karte` und allen Expertenschichten fest, also `karte_experten` = Schichten × Experten; Bauart mit `graph_schritt`, heute qwen3_5_moe): der Erzeugungsschritt läuft als CUDA-Graph über alle Schichten (`qwen35moe.GraphSchritt`,/e1) -- feste Puffer für Faltung, Deltaregel-Zustand und K/V (Stellen nach Bedarf der Antwort, Vielfache von `GRAPH_STELLEN` 1024, höchstens `num_ctx`), eine Aufzeichnung je Fensterlänge (Vielfache von 256), Aufmerksamkeit über `aten._efficient_attention_forward` mit der Länge pos+1 auf der Karte. Logits bitgleich zum Weg `vorwaerts`. Auf einer vollen 16-GB-Karte zusammen mit `einbettung=rechner` (sonst Prompt-Phase rund dreimal langsamer, gemessen in STATUS-UND-RELEASES) |
| `einbettung` | `karte` | `rechner` (nur mit `dicht_als=bloecke`, eigenem Kopf `lm_head` und CUDA-Gerät): die Einbettung bleibt als Blöcke im Arbeitsspeicher (`HostEinbettung`), je Token wird nur die Zeile auf dem Rechner entpackt und auf die Karte kopiert; spart den Kartenspeicher der Tabelle (Qwen3.6 Q6_K: 397 MiB). Werte bitgleich (dieselbe Entpackung) |
| `rechenweg` | automatisch | ohne Angabe `ggml`, wenn Host `uds7_ggml`, Ordner von llama.cpp und GGUF-Kopf gefunden werden, sonst `eigen` mit Grund im Ladestand (`rechenweg_grund`, `lader.rechenweg_waehlen`); `ggml`: nativer Host `uds7_ggml` über ggml/llama.cpp (nur Modelle mit GGUF-Blöcken; Gerät `cuda[:N]`, `vulkan[:N]` -- der Ordner von llama.cpp bringt `ggml-vulkan` und kein `ggml-cuda` mit -- oder `cpu`, nur wenn ggml keine Karte sieht); die übrigen Schlüssel der eigenen Bauart gelten dann nicht |
| `ggml_host`, `ggml_ordner` | Umgebung `UDS7_GGML_HOST`, `UDS7_GGML_LLAMA` | Pfad des Hosts bzw. Ordner mit `llama`, `ggml`, `ggml-base` und den Backends |
| `ggml_kopf` | Begleitdatei | Pfad einer `ggml-kopf.uds7` außerhalb des Modellordners |
| `ggml_cpu_moe` | gerechnet | Zahl der Schichten (von vorn), deren Experten im RAM bleiben |
| `ggml_gpu_schichten` | gerechnet | n_gpu_layers des Hosts (ab Fassung 17; llama.cpp-Zählung, Ausgabeschicht mitgezählt, die letzten n liegen auf der Karte): ohne Angabe `-1` (alles), wenn Tensoren, Kontext (`ggml.kontext_bedarf`) und Reserve passen, sonst so viele Schichten von hinten, wie passen (`ggml.gpu_schichten_waehlen`); passt selbst ohne Blockschicht nichts: Fehler. Bei MoE-Modellen erst, wenn alle Experten im RAM liegen und es trotzdem nicht passt |
| `ggml_mtp` | automatisch (`ggml.mtp_vorgabe`) | ohne Angabe `eigen` für Modelle mit eigener nextn-Schicht auf einer Karte, dicht wie MoE (Bibliothek `uds7_spec` vorhanden; ein aus BF16-Begleitdateien erzeugter Kopf trägt die MTP-Schicht), sonst ohne; `aus` schaltet ab (bitgenaue Läufe; mit Spekulation weichen Token an Gleichständen ab), `eigen` oder ein Ordner gilt wie angegeben; Grund im Ladestand `mtp_grund` |
| `ggml_mtp_n` | je Architektur (`ggml.mtp_n_vorgabe`) | Entwurfslänge der Spekulation: `MTP_N_JE_ARCH` (gemessen: `qwen4exp` 1), sonst `MTP_N` 3 wie llama.cpp; eine Zahl ab 1 gilt wie angegeben; Grund im Ladestand `mtp_n_grund` |
| `ggml_moe_cache` | nach dem Kartenbus (`ggml.moe_cache_auto`) | ohne Angabe `frei` erst ab `ggml.MOE_CACHE_LINK_GBS` (40) GB/s (nvidia-smi über `ggml.karte_link`) und nur, wenn Experten im RAM liegen müssten, sonst aus; `aus`, `frei` oder MiB; Grund im Ladestand `moe_cache.wahl` |
| `ggml_op_offload` | nach dem Kartenbus (`ggml.op_offload_auto`) | Operationen mit Gewichten im RAM ab 32 Token je Stapel auf der Karte (llama `op_offload`, Host Fassung 18); ohne Angabe aus, wenn Experten ohne Cache im RAM liegen und der Bus schmaler als `MOE_CACHE_LINK_GBS` ist |
| `ggml_vorlauf` | 40 (`ggml.VORLAUF_TOKEN`) | Prefill nach dem Laden (Graph der Stapelgröße, Expertenseiten); `aus` ohne; Ladestand `vorlauf` |
| `ggml_moe_cache_reserve_mib` | 2048 (`ggml.MOE_CACHE_RESERVE_MIB`); mit `ggml_moe_quelle=ring` 1024 (`ggml.RING_VORGABEN`) | Kartenspeicher in MiB, der bei `ggml_moe_cache=frei` neben dem Cache frei bleibt (K/V, Rechenpuffer, MTP-Kontext); eine Zahl ab 0 gilt wie angegeben; Herkunft der Ringvorgabe im Ladestand `ring_vorgaben` |
| `ggml_moe_vorwaermen` | aus; mit `ggml_moe_quelle=ring` 512 (`ggml.RING_VORGABEN`) | Expertencache nach dem Laden über den Schrittweg vorwärmen (`ggml.moe_vorwaermen`, gemischter Text `ggml.MOE_VORWAERM_TEXT`): Zahl der Token (höchstens Kontext − 1), `aus` ohne; wirkt nur mit Expertencache; Ladestand `moe_vorwaermen` mit Token, Zeit (getrennt vom übrigen Laden) und Cachezählern vor und nach. Die Ringvorgabe (`ggml.ring_vorgaben`) setzt nur offene Werte, ein gesetzter Wert (auch `aus`) bleibt; der Vorgabeweg (ohne Ring) ist unverändert. Gemessen in Reihe 4 (STATUS-UND-RELEASES, Zweig `uds7modell/qwen4-ram`) |
| `ggml_reserve_gb` | `ggml.reserve_gb(batch)` | Kartenreserve neben den Tensoren für die Auswahl |
| `ggml_batch` | 128 | Teilung (n_batch; n_ubatch = min(n_batch, 512)) |
| `ggml_ctx`, `ggml_faeden`, `ggml_flash`, `ggml_kv` | 4096 · logische Kerne − 4, sobald die CPU mitrechnet (Schichtteilung, `ggml_cpu_moe` > 0, CPU), sonst llama.cpp · auto · F16 | Kontext, Rechenfäden, Flash-Attention (-1 auto, 0, 1), Typ des K/V-Caches (`f16`, `q8_0`, `q4_0`) |

Der Rechenweg ggml rechnet mit den Werten der GGUF-Blöcke wie llama.cpp; aus UDS7 geladen sind die Logits bitgleich zur Rechnung aus der GGUF-Datei mit derselben Platzierung. Eine andere Platzierung (Experten im RAM statt auf der Karte, Schichten auf der CPU) ändert die Summenfolge und damit die Logits (qwen3.8:27b, 63 Schichten auf der Karte gegen alle: max_abs bis 1,0, argmax an allen verglichenen Stellen der 3 Prompts und Token aller 6 Antworten gleich). MTP-Spekulation wählt gierig das argmax der Ziel-Logits im Prüfstapel; der Stapel rechnet in anderer Summenfolge als der Einzelschritt. An Gleichständen (Abstand Top-1/Top-2 kleiner als die Abweichung durch Platzierung und Stapel) kann sie daher ein anderes Token wählen als der Lauf ohne Spekulation -- belegt an qwen3.8:27b, Prompt 0, Stelle 28: Abstand 0,055, Logit-Abweichung allein durch die Platzierung (62 gegen 63 Schichten) bis 0,34 (`<lokaler Messordner>`); mit 62 Schichten und n 3 waren alle 6 Antworten gleich, mit 63 Schichten oder n 4 wichen 2 von 6 ab Stelle 28 ab. Für bitgenaue Läufe `--tempo ggml_mtp=aus`.

Tempo ändert nie Werte, nur Zeit und Speicher -- außer `experten_rechnen=kern`: der Kern rechnet mit den exakten float32-Werten der Blöcke, der torch-Weg mit ihrer float16-Entpackung. `dicht_rechnen=kern` rechnet mit denselben Werten wie der torch-Weg, nur in anderer Summenfolge (gegen torch float32 innerhalb 1e-5 relativ). `dicht_als=bloecke` rechnet mit den exakten float32-Werten der Blöcke wie `experten_rechnen=kern`; gegenüber `entpackt` (float16) ändern sich die Werte daher in der Größe der float16-Rundung, gegen die float32-Entpackung sind sie auf dem Rechner bitgleich. `experten_tabelle=karte` rechnet in derselben Summenfolge wie das Bündel und ist bitgleich dazu.

`nativ.QuantKarte(nr)` öffnet den Kern auf Karte `nr` (`.matvec(strom, typ, zeilen, spalten, w, x, y, q)` mit Gerätezeigern, bis zu 8 Eingabezeilen je Eintrag, `.matvec_eins(...)` für einen Eintrag ohne Tabelle, `.dicht` ob die Bibliothek F16/BF16 kann, `.glu(strom, t0, w0, t1, w1, zeilen, spalten, x, h)` und `.runter(strom, t0, w0, gewicht, art, zeilen, spalten, h, y)` für das MoE-Bündel mit bis zu 16 Einträgen, `.buendel` ob die Bibliothek es kann, `.glu_tab(strom, zeiger, typen, experten, k, zeilen, spalten, x, h)` und `.runter_tab(...)` für die Expertentabelle mit bis zu 256 gerouteten Einträgen, `.tabelle` ob die Bibliothek sie kann, `.close()`); `nativ.quant_glu_tab_nachbildung` und `nativ.quant_runter_tab_nachbildung` rechnen die Tabelle auf dem Rechner (bitgleich zur Karte, mit Fehlerbits); `nativ.quant_glu_nachbildung` und `nativ.quant_runter_nachbildung` rechnen das Bündel auf dem Rechner (bitgleich zur Karte); `GgufGewichte.moe_buendel(s, x, j, w, geteilt, tor)` rechnet das MoE einer Schicht oder liefert None für den bisherigen Weg; `GgufGewichte.tabelle_anlegen(schichten)` legt die festen Schichten und das Fehlerwort an, `GgufGewichte.tabelle_pruefen()` liest das Fehlerwort (ein Abgleich) und setzt es zurück; `ExpertenPager.fest_laden(s, geraet)` lädt alle Experten einer Schicht in die Puffer und liefert die Tabelle, `ExpertenPager.fest_info()` Schichten, Experten und Bytes; `lader.DichtRechner(karte)(x, w)` rechnet eine dichte Schicht oder liefert None für den torch-Weg; `nativ.quant_nachbildung(typ, w, zeilen, spalten, x)` rechnet dasselbe auf dem Rechner bitgleich zur Karte, `nativ.quant_entpacken(typ, roh, werte)` entpackt Blöcke in float32.

## Benchmark-Achsen

| Achse | Gemessen |
|---|---|
| Datei | UDS7-Bytes, Rohbytes, Quote, Bytes der Quelle |
| Laden | Zeit, RAM vorher/nachher/Spitze, VRAM (torch-Spitze, Kartenprobe über NVML/nvidia-smi mit `--karte`) |
| Lesezeit | alle Archive nativ (dekodiert), Experten einer Schicht über den Kartenweg (Nachbildung), dieselben Bytes aus der Quelle über numpy, je MB/s und Faktor |
| Antworten | Prefill- und Erzeugungs-Token/s je Prompt, Wiederholbarkeit; mit `experten_tabelle=karte` die verworfenen Antworten (`tabelle`: Anzahl, je Antwort Prompt, Wiederholung und Bits; gültig nur mit 0) |
| Nachladeverkehr | Pager-Zähler je Antwort und je Token |
| Abweichung | Logits UDS7 gegen die BF16-Quelle direkt (bitgleich, größte Abweichung, argmax; mit `experten_tabelle` auch Fehlerwort und Zahl der festen Schichten; `graph`, `karte_experten` und `einbettung` wie im Ladeaufruf, schrittweise dann über den Graph), Antworten der Vergleichsmodelle gegen die BF16-uds7-Antwort (Token-Übereinstimmung, erste Abweichung, Textähnlichkeit) |
| Vergleich (Ollama) | `eval_count`/`eval_duration`, `prompt_eval_*`, `load_duration`, Größe und VRAM aus `/api/ps`, Format und Quantisierung aus `/api/show`, RSS der Ollama-Prozesse |

Ausgabe: `benchmark-<name>-<zeit>.json` (Schema `uds7modell.benchmark/1`) und `.md` im Ordner `--aus`. Der Dateicache wird nicht
geleert; der Wert gilt für den jeweiligen Cachezustand.
