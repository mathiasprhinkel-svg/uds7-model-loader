# Architektur

`uds7modell` ist ein eigenständiges Python-Paket unter `referenz/uds7modell`. Die Grundinstallation benötigt NumPy. PyTorch bleibt optional. Das Paket enthält keine UDiSCo-Quellen. UDS7 wird nur über die native Bibliothek des UDiSCo-Werkzeugs
geschrieben und gelesen (ctypes auf die exportierten Funktionen).

## Bausteine

| Modul | Aufgabe |
|---|---|
| `nativ` | Bibliothek suchen und Mindestfassung prüfen. Schreiber `udisco_uds7_pack_write` (gchunk, Codec `auto-lesezeit`), chunkweiser Leser auf dem Speicherabbild (SHA-256 je Chunk und Datei in der Bibliothek), Kartenweg (`udisco_bxf2_karte_bedarf/_sammeln/_nachbildung/_pruefsumme`), Prüfakte (`udisco_pruefakte_erstellen`) |
| `quellen` | eigener safetensors-Leser (JSON-Kopf geprüft, Werte als Speicherabbild; Ordner oder einzelne Datei) und eigener GGUF-Kopfleser (Fassung 2 und 3); quantisierte GGUF-Typen nur mit `quantisiert`; kein Code aus dem Download wird ausgeführt (kein Pickle: `.pt`/`.pth`/`.ckpt` werden nicht gelesen) |
| `konverter` | Herkunft prüfen (SHA-256 je Datei, optional gegen `<quelle>.pruefsummen.json`), Experten je Schicht und übrige Tensoren packen, Manifest zuletzt, Rundreise gegen die Quelle, Prüfakte je Archiv, Beleg |
| `ablage` | Format `uds7modell/2` (und `/1`) lesen: Manifest, Begleitdateien, Tensoren mit SHA-256-Prüfung, Expertenablage je Schicht |
| `bauarten` | Register Familie → Rechenmodul. `qwen3_5_moe`/`qwen35moe` (Qwen3.5/3.6-MoE, Sprachteil): Gated DeltaNet, Gated Attention, MoE mit geteiltem Experten; `qwen3_5`/`qwen35` (Qwen3.5/3.8 dicht): derselbe Mischer mit dichtem SwiGLU-MLP; eigene Fassung des Moduls |
| `medien` | Bild- und Audiomodelle: Zustand aus UDS7 (modular je Komponente; je Mitglied nativ parallel in einen vorab belegten Puffer, Integrität über die SHA-256 der Bibliothek), Übersicht, Gegenprobe gegen die Quelle über diffusers/transformers |
| `lader` | Laden (Bauart, Tempo, Grenzen), Pager mit zwei LRU-Stufen (Karte, RAM) und Zählern, Tokenizer und Chat-Vorlage der Quelle, Erzeugen mit Zustand, Ollama-Optionen |
| `benchmark` | mehrachsige Messung mit Vergleich über eine Ollama-Schnittstelle, JSON-Protokoll und Markdown |
| `cli` | Befehlszeile `uds7modell` |

## Datenfluss

1. **Konvertieren:** Die Quelle wird nur gelesen. Expertentensoren (`gate_up_proj` [E, 2I, D], `down_proj` [E, D, I]) zerlegt
   die Bauartregel in gate, up und down je Experte. Diese Sichten gehen ohne Kopie aus dem Speicherabbild an den nativen
   Schreiber. Die übrigen Tensoren gehen unverändert in Tensorarchive zu höchstens 1 GiB Rohbytes und höchstens der Teilgröße der Dateigrenze (`--max-datei`); ein größerer Tensor
   liegt in Teilarchiven (Byte-Bereiche, Expertentensoren an Expertengrenzen). Bild- und MTP-Tensoren der
   Quelle werden mitkonvertiert (bitgleich), aber nicht gerechnet.
2. **Prüfen:** Jeder Tensor wird gegen seine SHA-256 und gegen die neu gelesene Quelle geprüft. Die Experten werden wieder zu den
   Quelltensoren zusammengesetzt und gegen deren SHA-256 geprüft. Dazu kommt die native Prüfakte je Archiv und SHA-256 jeder
   Archivdatei.
3. **Laden:** Manifest, Bauart und Tokenizer werden gelesen; die Tensoren außerhalb der Experten liegen auf dem Rechengerät.
   Experten holt der Pager je Route.
4. **Antworten:** Die Chat-Vorlage der Quelle läuft in einer unveränderlichen Jinja-Sandbox (ChatML als Rückfall mit Grund).
   Danach folgen der Prefill und je Token ein Schritt mit Zustand: Faltungsrest und Deltaregel-Zustand je DeltaNet-Schicht, K/V
   je Aufmerksamkeitsschicht.

## Pager

Zwei LRU-Stufen: `karte_experten` (Kartenspeicher, nur wenn das Rechengerät eine Karte ist) und `ram_experten`. Ohne feste
Zahlen rechnet der Lader die Grenzen so:
- RAM: Anteil 0,4 des verfügbaren Speichers, höchstens 24 GB, 16 GB Reserve bleiben frei;
- Karte: der nach dem Aufbau freie Kartenspeicher minus 2,5 GB Abstand.

Fehlt ein Experte in beiden Stufen, wird er gelesen. Auf der CPU dekodiert die Bibliothek beim Lesen. Mit
`kartenweg='cuda'` sammelt die Bibliothek die Chunks gespeichert (Exponentenfenster unverändert) in einen Kartenpuffer; er geht
komprimiert auf die Karte, und der Kartenkern dekodiert ihn dort (Starter `udisco_karte` aus dem Werkzeug, Kern gleich dem der
`udisco_uds7`, PTX mit NVRTC, Start auf dem torch-Strom, je Start höchstens 16 Experten). Dekodierte Experten liegen dann nur
in der Kartenstufe; die RAM-Stufe hält stattdessen die gesammelten, noch komprimierten Stücke je Experte (Bytes und Stücktabelle,
auf Anfang 0 umgerechnet) im selben RAM-Betrag. Eine Gruppe aus RAM-Treffern und frisch gesammelten Experten wird auf der Karte
zusammengesetzt (Anfang, Zielplatz und erste Einheit je Stück fortlaufend); ein RAM-Treffer spart das Sammeln aus dem Archiv. `kartenweg='nachbildung'` rechnet denselben Kern auf dem Rechner. Fehlerbits und die beiden Summen je Stück
werden vor der Nutzung geprüft. Die Zähler stehen in [FUNKTIONEN.md](FUNKTIONEN.md).

## Quant-Kern (`experten_rechnen='kern'`)

Bei einer GGUF-Quelle bleiben die Expertenblöcke in Pager und Kartenstufe roh. `GgufGewichte.experten_rechnen` sortiert die Zeilen
einer Schicht stabil nach Experte, teilt sie in Gruppen zu höchstens 8 und startet den Kern der Kartenbibliothek (`udisco_quant_*`)
einmal für Gate und Up aller Gruppen (gleicher Blocktyp) und einmal für Down; dazwischen SiLU × Up in float32, danach Gewichtung,
Rückordnung mit `index_copy_` und Summe über die k Experten -- deterministisch, ohne atomare Additionen. Der Kern: ein Warp je
Matrixzeile, Spur s nimmt die Achtergruppen s, s+32, …, Akkumulation mit fmaf in fester Folge, danach Schmetterlingssumme über
16, 8, 4, 2, 1; die Nachbildung der Bibliothek rechnet genau diese Folge, Karte und Nachbildung sind bitgleich. NVRTC übersetzt mit
`--fmad=false`, der Rechnerbau mit `/fp:precise` bzw. `-ffp-contract=off`. Blocktypen ohne Kern (etwa Q4_K) rechnen über torch; Q6_K
rechnet der Kern ab UDiSCo 1.42.7 (`zq_acht` Typ 14, Wert = (d · Skala) · (q − 32) wie ggml `dequantize_row_q6_K`).

## Dichter Kern (`dicht_rechnen='kern'`)

Die dichten Gewichte (lineare Aufmerksamkeit, Aufmerksamkeit, Router, geteilter Experte, Kopf) liegen auf der Karte in float16 bzw.
bfloat16. Der torch-Weg wandelt sie bei jedem Aufruf mit `W.to(float32)` um und rechnet dann `F.linear`; diese Kopien waren nach
M1 45 % der Kartenzeit. `DichtRechner` gibt das Produkt stattdessen dem Quant-Kern mit den Typen F16 (1) und BF16 (30): dieselbe
Spurfolge wie bei den Blöcken (Achtergruppen, fmaf, Schmetterlingssumme), Gewichte und Eingabe mit 16-Byte-Ladebefehlen, ein
Kernstart je Produkt ohne Eintragstabelle (`udisco_quant_karte_matvec_eins`). Er gilt nur bis 8 Eingabezeilen (Erzeugen); im
Prefill lohnt die Kopie, dort und bei unpassenden Fällen (dtype, Gerät, Ausrichtung, Spalten kein Vielfaches von 8) liefert er None
und die Bauart rechnet über torch (Funktion `linear` der Bauart).

## Dichte Blöcke (`dicht_als='bloecke'`)

Die GGUF Q3_K_S speichert die dichten Schichten blockquantisiert: geteilter Experte, Aufmerksamkeit und lineare Aufmerksamkeit in
Q8_0, Einbettung und Kopf in Q6_K; nur Router, Normen und kleine Zustandstensoren sind F32. Der Lader legte sie bisher als float16
auf die Karte (dicht 4.949.002.752 statt 2.431.846.912 B, M4 a). Mit `dicht_als=bloecke` liefert `GgufGewichte.tensor` für diese
Tensoren ein `Blockgewicht`: die rohen Blöcke als uint8 [Zeilen, Bytes je Zeile] mit Typ und Form. `DichtRechner` rechnet darauf
mit `udisco_quant_karte_matvec_eins` (bis 8 Zeilen je Start, bis 8 Starts); mehr Zeilen (Prefill) entpackt er für den Schritt
(`to(float32)`, gezählt in `bloecke_rueckfall`). Die Einbettung ist immer ein Blockgewicht (`zeilen_entpacken`: nur die Zeilen der
Token, float32 wie ggml get_rows). Das MoE-Bündel nimmt den geteilten Experten als Q8_0-Blöcke, ohne Ausrichtungsprüfung (die gilt
nur für F16/BF16). Die Umordnungen der V-Köpfe des DeltaNet (`gguf_umrechnen_bloecke` der Bauart) gelten auf Blockebene: Zeilen-
umordnungen direkt, Spaltengruppen nur, wenn die Kopfbreite ein Vielfaches der Werte je Block ist (echtes Modell 128, Probemodell 8:
dort bleibt `out_proj` entpackt). Typen, die die Bibliothek nicht rechnet (`QuantKarte.typ_da`), bleiben entpackt.

## MoE-Bündel (`experten_rechnen='buendel'`)

Nach M3 wartete die Karte auf den Rechner: rund 3550 Kartenaufrufe je Token, und je Schicht rechnete der Weg `kern` auf dem Rechner
Sortierung, Gruppen und Zeigerlisten, schickte je Start eine Eintragstabelle aus dem Auslagerungsspeicher auf die Karte und
verband die Starts mit einzelnen torch-Schritten (silu, Gewichtung, Rückordnung, Summe); der geteilte Experte kostete drei
weitere Starts und das Tor zwei. `GgufGewichte.moe_buendel` rechnet beim Erzeugen (eine Stelle) das ganze MoE einer Schicht in
zwei Starts: `zq_glu` rechnet h = silu(gate x) · (up x) für die k gerouteten Experten und den geteilten Experten zugleich (ein
Block-y je Eintrag, Typen je Eintrag, also GGUF-Blöcke und float16 gemischt), `zq_runter` y = Σ g_e · (down_e h_e) in der Folge
der Router-Plätze und zuletzt der geteilte Experte mit g = sigmoid(Tor-Logit). Der Auftrag (Zeiger und Typen von höchstens 16
Einträgen) geht als Wertparameter des Starts mit, ohne Tabelle auf der Karte; die Router-Gewichte und das Tor-Logit liest der Kern
selbst von der Karte. silu und sigmoid rechnen über `zq_exp` (Cephes-Polynom, ausgeschriebene fmaf), damit Karte und Nachbildung
bitgleich bleiben. Den Abgleich mit dem Rechner gibt es weiter einmal je Schicht: der Pager braucht die Nummern der Experten (für feste Schichten entfällt er mit der Expertentabelle, siehe unten).
Prefill, eine andere Rechenart als float32 oder unpassende Formen und Typen liefern None, dann rechnet `experten_rechnen` wie bei
`kern` und der geteilte Experte über die dichten Schichten.

## Expertentabelle (`experten_tabelle='karte'`)

Das Bündel brauchte je Schicht einen Abgleich: `j.tolist()` holte die Nummern der Experten auf den Rechner, damit der Pager sie
nachladen und der Auftrag ihre Adressen tragen konnte. Mit `experten_tabelle=karte` liegen ganze Schichten fest auf der Karte:
`ExpertenPager.fest_laden` legt je Rolle (gate, up, down) einen zusammenhängenden Puffer [Experten, Schritt] an (Schritt = Bytes je
Experte, auf 16 aufgerundet), liest alle Experten der Schicht parallel und mit SHA-256-Prüfung hinein und liefert die Tabelle
int64 [Experten, 3] mit den Adressen (Basis + j · Schritt). Diese Schichten stehen außerhalb der LRU; `holen` liefert für sie Sichten
in die Puffer. `zq_glu_tab` und `zq_runter_tab` (UDiSCo intern 1.42.8) lesen die Nummern des Routers (int64, aus topk), seine Gewichte
und das Tor-Logit selbst von der Karte und holen die Adressen aus der Tabelle; der geteilte Experte kommt als letzter Eintrag aus dem
Auftrag. Die Summenfolge ist dieselbe wie bei `zq_glu`/`zq_runter`, das Ergebnis also bitgleich zum Bündel. Eine Nummer außerhalb
[0, Experten) setzt Bit 1, ein leerer Tabelleneintrag Bit 2 im Fehlerwort auf der Karte (atomicOr); der Eintrag zählt dann 0. Das
Fehlerwort liest `antworten` einmal je Antwort (`tabelle_pruefen`); ist es gesetzt, wird die Antwort verworfen (`TabellenFehler`).
Fest werden beim Laden Schichten, deren drei Typen der Kern rechnet (nur Blocktypen, kein F16/BF16 bei den gerouteten Experten),
solange die Kartengrenze `karte_experten` reicht (höchstens `fest_schichten`); der Rest der Grenze bleibt der LRU, deren Schichten
rechnen weiter mit Abgleich. Grenzen: höchstens 256 geroutete Einträge, Tabelle und Nummern auf 8 Byte, Gewichte, Tor und
Fehlerwort auf 4 Byte ausgerichtet. Stand in `tempo['experten_tabelle']` (Schichten, Experten, Bytes), Zähler `tabelle` in
`kern_zaehler`. Gemessen (M4 c, Qwen3.6 Q3_K_S): fasst die Kartengrenze nicht alle Schichten, verdrängen die festen Schichten die
LRU der übrigen (34 fest, 11 Experten für 6 Schichten, 48 Experten je Token nachgeladen) und es bleibt ohne Gewinn; erst mit allen
Schichten fest (`karte_experten` = Schichten × Experten) entfällt der Abgleich ganz.

## Speicher auf der Karte (gezählt)

`speicher.zaehlen` zählt aus der Tensortabelle der GGUF, ohne Gewichte zu lesen, was der Graphweg braucht, wenn alle Gewichte als
Blöcke auf der Karte liegen (GGUF-Bytes), und was der heutige Lader auf die Karte legt: dichte Tensoren blockquantisiert entpackt als
float16, F32 als float32 (`GgufGewichte.tensor`), geroutete Experten als Blöcke (`ExpertenPager`, Kartenstufe). Qwen3.6-35B-A3B
UD-Q3_K_S (15.359.196.128 B, 733 Tensoren, 40 Schichten, davon 30
mit linearer Aufmerksamkeit, 256 Experten, 8 je Token), gezählt am 10.12.2026:

| Gruppe | Tensoren | Typen (heute als) | als Blöcke (B) | heute auf der Karte (B) |
|---|---|---|---|---|
| geroutete Experten | 120 | IQ3_S 37 (Blöcke), IQ3_XXS 80 (Blöcke), IQ4_XS 3 (Blöcke) | 12.916.359.168 | 12.916.359.168 |
| geteilter Experte | 120 | Q8_0 120 (float16) | 133.693.440 | 251.658.240 |
| Tor/Router | 80 | F32 80 (float32) | 84.213.760 | 84.213.760 |
| Aufmerksamkeit | 40 | Q8_0 40 (float16) | 289.669.120 | 545.259.520 |
| lineare Aufmerksamkeit (DeltaNet) | 240 | F32 150 (float32), Q8_0 90 (float16) | 1.089.216.000 | 2.032.934.400 |
| Normen | 131 | F32 131 (float32) | 699.392 | 699.392 |
| Einbettung | 1 | Q6_K 1 (float16) | 417.177.600 | 1.017.118.720 |
| Kopf | 1 | Q6_K 1 (float16) | 417.177.600 | 1.017.118.720 |
| **Summe** | 733 | | **15.348.206.080** | **17.865.361.920** |

Ein Experte (gate + up + down) hat je Schicht 1.253.376 bis 1.359.872 B. Je Token gelesen (alle dichten
Tensoren außer der Einbettung, eine Zeile der Einbettung, je Schicht die Top-8-Experten): als Blöcke
2.418.307.216 B, heute 4.335.524.352 B. Die dichten Gewichte belegen heute
4.949.002.752 statt 2.431.846.912 B. K/V-Cache, DeltaNet-Zustand, Aktivierungen und der Arbeitsspeicher
der Kerne stehen nicht in der Tensortabelle und sind nicht gezählt.

## Rechenweg ggml (`rechenweg='ggml'`)

Für Modelle aus einer GGUF-Quelle (Blöcke unverändert in UDS7) kann statt der eigenen Bauart ggml/llama.cpp rechnen. Das UDS7-Modell
bleibt die Ablage; eine GGUF-Datei entsteht nicht, auch nicht als Zwischenschritt.

1. **Kopf:** Die GGUF-Metadaten stehen im Manifest nur als JSON ohne GGUF-Typen. Deshalb legt der Konverter die Rohbytes des
   GGUF-Kopfs (Schlüssel mit Typen und Tensortabelle) als Begleitdatei `quelle/gguf_kopf.bin` ab. Für ältere Modelle legt
   `uds7modell ggml-kopf <modell> --quelle <gguf>` sie als `ggml-kopf.uds7` an (Quelle per SHA-256 gegen das Manifest geprüft,
   Ablage auch außerhalb des Modellordners, Tempo `ggml_kopf`). `ggml.tabelle_pruefen` prüft die Tabelle Tensor für Tensor gegen
   das Manifest (Typ, Form, Bytes, Quelltensor der Expertenablage). Ein Modell aus safetensors (BF16, `qwen3_5_moe` und dicht
   `qwen3_5`) bekommt den Kopf ohne Vorlage aus seinen Begleitdateien (`ggml_hf.kopf_erzeugen`, wie `convert_hf_to_gguf`);
   gespeichert wird er nur auf Wunsch (`ggml-kopf <modell>` ohne `--quelle`).
   Die Vorgabe `rechenweg='auto'` wählt ggml, sobald Host, llama.cpp-Ordner und ein Kopf (Begleitdatei, Ablage oder erzeugbar)
   da sind, sonst den eigenen Weg; die Wahl mit Grund steht in `tempo["rechenweg_wahl"]`.
2. **Plan:** `ggml.plan` nennt je GGUF-Tensor sein Archiv und Mitglied (`T`: Tensorarchiv, `E`: Pager-Archiv der Schicht mit
   Rolle gate/up/down und Expertenzahl; Experte j ist der j-te zusammenhängende Block des Quelltensors; `U`: BF16-Quelle, beim
   Laden nativ umgeformt, ab Host-Fassung 15; `S`: Tensor aus k Teilarchiven nacheinander, ab Host-Fassung 16; `V`: BF16-Quelle
   aus k Teilarchiven, nacheinander gelesen und wie `U` nativ umgeformt, ab Host-Fassung 18). Liegen alle Teile
   eines `S`-Tensors roh und an 64 KiB ausgerichtet, legt der Host sie als Ansichten nacheinander in einen reservierten
   zusammenhängenden Adressbereich (Windows: Platzhalter mit VirtualAlloc2, je Teil MapViewOfFile3; Linux: mmap PROT_NONE, je Teil
   MAP_FIXED) -- der Tensor bleibt ein Datei-Abbild (P2); den Rest des letzten Teils hinter der letzten 64-KiB-Grenze kopiert er in
   privaten Speicher am Ende des Bereichs. Sonst liest er Teil für Teil.
3. **Host `uds7_ggml`** (C++, `nativ_ggml/uds7_ggml.cpp`, Windows-DLL und Linux-SO aus derselben Quelle): bindet llama.cpp, ggml und
   die UDiSCo-Bibliothek zur Laufzeit. `gguf_init_from_buffer` liest den Kopf, `llama_model_init_from_user` legt das Modell an und
   ruft je Tensor den Rückruf; der Host liest das Mitglied über `udisco_uds7` in einen Puffer und setzt es mit
   `ggml_backend_tensor_set` in den ggml-Puffer (Karte bzw. RAM). Expertentensoren liest er mit mehreren Fäden, je Faden ein Leser,
   der über alle Tensoren offen bleibt und höchstens ein Archiv geöffnet hält; ein verdrängtes Archiv schließt ein Hintergrundfaden
   (sonst blieben alle Abbildungen im Arbeitssatz: 16,7 GB statt 2,8 GB Spitze beim Laden). Nie liegt das ganze Modell im RAM, nur der größte Tensor als Puffer.
4. **Platzierung:** alles auf die Karte, solange Tensoren plus Reserve (`ggml.reserve_gb`: 0,25 GB + 1 MB je Token der Teilung)
   in den freien Kartenspeicher passen; sonst bleiben die Experten der ersten Schichten im RAM (`tensor_buft_overrides`, wie
   `--n-cpu-moe`). Gerechnet aus den Tensorgrößen des Manifests (`ggml.karten_bedarf`): die Eingabe-Einbettungen
   (`token_embd`, `per_layer_token_embd`) hält llama.cpp im RAM, eine nicht geladene nextn-Schicht entfällt, mit `ggml_mtp_ram`
   liegen deren Experten im RAM; kein fester Wert je Modell. Teilung `ggml.BATCH` = 128 (bitgleich zu 256, etwas schneller, weniger Rechenpuffer): so passt Qwen3.6-35B-A3B UD-Q3_K_S ganz auf
   eine 16-GB-Karte. Passt ein Modell auch mit allen Experten im RAM nicht (dichte Modelle haben keine), legt der Host ab Fassung 17 nur die letzten Schichten und die Ausgabeschicht auf die Karte (`u7g_gpu_schichten_setzen`, n_gpu_layers wie llama.cpp), die vorderen rechnet die CPU: `ggml.gpu_schichten_waehlen` zählt je Schicht Tensoren plus ihren Anteil am Kontext (`ggml.kontext_bedarf`: K/V-Cache der Aufmerksamkeitsschichten und Zustände rekurrenter Schichten aus den GGUF-Metadaten) und nimmt von vorn so viele weg, bis Rest plus Reserve passen. Die CPU rechnet dann mit logischen Kernen − 4 Fäden (`ggml.faeden_vorgabe`; gemessen an qwen3.8:27b mit 4 CPU-Schichten auf 18 Kernen: 4 Fäden 14,7, 9 Fäden 17,6, 14 Fäden 18,2, 18 Fäden 17,6 Token/s ohne Spekulation -- alle Kerne verlieren gegen Hostfaden, Leser und System).
5. **Vorgaben:** ohne `rechenweg` rechnet ggml, sobald Host, llama.cpp und GGUF-Kopf da sind (`lader.rechenweg_waehlen`), sonst der eigene Weg mit Grund. Dichte Modelle mit eigener nextn-Schicht rechnen mit MTP-Spekulation (n 3, `ggml.mtp_vorgabe`); MoE-Modelle ohne (gierige Spekulation wich dort ab, Messung 10.12.2026). MTP-Spekulation wählt gierig das argmax der Ziel-Logits im Prüfstapel; der Stapel rechnet in anderer Summenfolge als der Einzelschritt. An Gleichständen (Abstand Top-1/Top-2 kleiner als die Abweichung durch Platzierung und Stapel) kann sie daher ein anderes Token wählen als der Lauf ohne Spekulation -- belegt an qwen3.8:27b, Prompt 0, Stelle 28: Abstand 0,055, Logit-Abweichung allein durch die Platzierung (62 gegen 63 Schichten) bis 0,34 (`<lokaler Messordner>`); mit 62 Schichten und n 3 waren alle 6 Antworten gleich, mit 63 Schichten oder n 4 wichen 2 von 6 ab Stelle 28 ab. Für bitgenaue Läufe `--tempo ggml_mtp=aus`.
6. **Erzeugen:** `GgmlModell` hat den Vertrag von `GeladenesModell` (antworten, tok, tempo, pager, close); Tokenizer und Vorlage
   bleiben die des Moduls, Prefill und Schritte rechnet llama.cpp (gierig: argmax im Host; sonst Ziehung wie `lader.naechstes`).

### Verteilung auf mehrere Karten

Mit dem Gerät `cuda` oder `vulkan` ohne Nummer und mindestens zwei Karten wählt `ggml.laden` selbst:

1. **Rechnen** (`kartenwahl.kandidaten`): Schichtgrößen, freier Speicher und gemessenes Speichertempo je Karte ergeben höchstens drei
   Kandidaten: eine Karte, alles auf mehreren Karten, mehrere Karten mit Expertencache. llama.cpp teilt schichtweise, die Karten rechnen
   nacheinander; deshalb wird die schnellste zuerst gefüllt. Karten, auf denen ein anderes Programm rechnet, bleiben außen vor.
2. **Messen** (`kartenwahl.waehlen`): je Kandidat laden, eine Aufwärmrunde und drei Proben, entladen. Mehrere Karten gewinnen nur
   oberhalb der Streuung (2,5 × Median der Abweichungen, mindestens 3 %; eine einzelne gestörte Probe zählt nicht). Ein gescheiterter Kandidat ist mit Grund verworfen. Strg+C oder 600 s beenden die Wahl, dann
   gilt die gerechnete. Dauer, Proben und Vergleich der Token mit einer Karte stehen im Ladestand `kartenwahl`.
3. **Merken**: je Modell, Kartensatz, Treiber, Host und Tempo im Cache-Ordner des Benutzers (`UDS7MODELL_CACHE`). Fremde oder beschädigte
   Dateien und weniger freier Speicher führen zu einer neuen Messung. **Ausnahme von der KIZ-Regel:** die Datei ist JSON, weil sie ein
   kleiner, jederzeit neu erzeugbarer Zwischenspeicher ist und das öffentliche Paket keinen KIZ-Schreiber mitbringt. Sie nennt keine Pfade.

Liegt das Modell verteilt ganz auf Karten der 16-GB-Klasse, gilt der größte Teilschritt, der noch passt (1024, sonst 256;
`ggml.verteilt_teilschritt`), wie bei einer Karte. Gemessen am 26.12.2026 auf zwei RTX 5060 Ti (Gen5 x8 und Gen4 x4), Kontext 4096,
je drei Läufe im Wechsel, eine Karte mit dem Host 0.4.0:

| Qwen4-35B-A3B Q4_K_M | eine Karte | zwei Karten |
|---|---:|---:|
| Erzeugen, Median aus 6 Antworten je Lauf | 97,9 / 101,8 / 102,1 Token/s | 115,4 / 114,9 / 116,3 Token/s |
| Prompt mit 3429 Token | 4,84 / 4,46 / 4,47 s | 1,03 / 1,03 / 1,03 s |
| Laden (verteilt mit gemerkter Wahl) | 13,6 / 13,2 / 13,1 s | 14,7 / 14,4 / 14,4 s |
| Aufgabensatz am 24.12.2026 (24, zeigt nur grobe Schäden) | 21 richtig | 22 richtig |

Am 24.12.2026 lag das Erzeugen bei 97,1 / 96,9 gegen 101,0 / 107,1 Token/s. Das erste Laden mit der Wahl dauerte 73,6 s. Qwen3.6-35B-A3B UD-Q3_K_S passt ganz auf eine Karte: verteilt langsamer (rund 87 statt 100 Token/s),
bei gleichem Teilschritt in 6 von 6 Antworten Token für Token gleich. Qwen4 antwortet verteilt in anderem Wortlaut. Dort unterscheiden
sich auch der Teilschritt und der Ort der Experten (auf einer Karte zum Teil im RAM); was davon den Ausschlag gibt, ist nicht gemessen. Bei
3429 Token Prompt wiederholt sich Qwen4 auch auf einer Karte und mit 0.4.0 nicht Token für Token, ebenso mit `ggml_mtp=aus` und ohne
Expertencache; Ursache offen. Drei Karten, ungleiche
Karten und Linux: UNVERIFIED.

Mit nur einer Karte entfällt all das, der Lader lädt genau einmal wie bisher. Ein gepinntes Datei-Abbild (`ggml_moe_quelle abbild`) gilt
nur für die Karte, die es angemeldet hat, und geht deshalb nicht mit einer Verteilung.

Fremder Quelltext liegt nicht im Modul: llama.cpp (MIT) wird extern gebaut bzw. als Release bezogen; die Patches liegen unter
`nativ_ggml/patches/` (siehe THIRD-PARTY-NOTICES).

## Bild- und Audiomodelle

 Der Konverter nimmt Bild- und Audiomodelle an, die keine Sprachbauart sind: einzelne safetensors-Dateien (ComfyUI-Ablage, ohne config.json und Tokenizer; Begleitdateien des Ordners gehen dann nicht mit, dort liegen fremde Modelle), safetensors-Ordner mit config.json ohne `model_type` (diffusers) und GGUF ohne `tokenizer.ggml.tokens` (mmproj, Diffusions-GGUF, TTS-GGUF). Die Familie erkennt `bauarten.medien.erkennen` an `general.architecture` (wenn eine Familie sie nennt und die Namen passen) oder an Präfixen, die alle vorkommen müssen; ohne Treffer bleibt es beim Fehler „config.json fehlt“ bzw. „Tokenizer fehlt“. Eine Sprachbauart hat immer Vorrang.

| Familie | Art | erkannt an | gemessen an (13.12.2026) |
|---|---|---|---|
| `sd1_ldm` | bild | `model.diffusion_model.` + `first_stage_model.` + `cond_stage_model.` | nur Probe; die lokale `v1-5-pruned.safetensors` ist abgeschnitten (Kopf zeigt hinter das Dateiende), abgelehnt |
| `vae_kl` | bild | `encoder.down_blocks.` + `decoder.up_blocks.` | Z-Image-Turbo-VAE, FLUX.2-klein-VAE |
| `vae_wan` | video | `encoder.downsamples.` + `decoder.upsamples.` | Qwen-Image-2.1-VAE |
| `clip_text` | bild | `text_model.encoder.layers.` + `text_model.embeddings.` (oder ohne `text_model.`) | CLIP-L |
| `clip_vision` | bild | GGUF `clip`, `v.blk.` + `v.patch_embd.` | mmproj-F16 von Qwen3.6-35B-A3B |
| `qwen_image` | bild | GGUF `qwen_image21`, `transformer_blocks.` + `img_in.` + `time_text_embed.` | Qwen-Image-2.1 Q8_0 |
| `birefnet` | bild | `bb.layers.` + `decoder.decoder_block1.` | BiRefNet |
| `phonon` | audio | `flow_lm.` + `mimi.` | phonon-40m-de (safetensors-Ordner und GGUF Q8_0) |
| `oobleck_vae` | audio | `encoder.block.` + `decoder.block.` + `encoder.snake1.` | ACE-Step-1.5-VAE |
| `whisper` | audio | `model.encoder.conv1.` + `model.decoder.embed_tokens.` bzw. `encoder.conv1.` + `decoder.token_embedding.` | echtes Modell (whisper-large-v3-turbo, HF-Namen); whisper.cpp-Namen nur Probe |

Eine Medienbauart (`MedienBauart`) liefert Prüfung der Namen, keine Expertenablage und die Zählung je Komponente; sie hat keinen Antwort-Rechenweg des Laders (`RECHENWEGE` leer, `python_lader` lehnt mit Grund ab); einen eigenen ggml-Graphen nennt `eigener_weg` (`whisper`, `vae_kl`, `clip_text`, `oobleck_vae`, `vae_wan`). `medien.zustand` gibt den Zustand für das Rechenprogramm des Modells (diffusers, transformers, ComfyUI, ptts), wahlweise nur eine Komponente. `medien.gegenprobe` belegt die Gleichheit im Rechenprogramm: VAE dekodieren (diffusers) und CLIP-Text (transformers) aus Quelle und UDS7, Ausgabe bitgenau.

Rechenweg ggml direkt aus UDS7 für Bild- und Audiomodelle: eigene Rechengraphen im Host
`uds7_ggml` ab Fassung 19 (`nativ_ggml/uds7_medien.cpp`), kein whisper.cpp und kein stable-diffusion.cpp. Der Host bindet die
ggml-Funktionen über dieselbe Laufzeitbindung wie den Sprachweg (`u7g_oeffnen`, `uds7_intern.h`), legt die Gewichte in einem
Backend-Puffer der CPU an und liest jedes Mitglied über die UDiSCo-Bibliothek direkt hinein (F16 bleibt F16 oder wird mit
`ggml_fp16_to_fp32_row` nach float32 gewandelt; Normen, Biases, Positionen und Faltungskerne immer float32). Der Plan kommt aus Python
(`medien_ggml.whisper_plan`): Zeile `K` mit den Kopfzahlen aus config.json, je Tensor eine Zeile `W` (Name, dtype, Form in
ggml-Reihenfolge, Bytes, Teile mit Archiv, Mitglied und Bytes). Gebaut für Whisper (`medien_ggml.WhisperGgml`): Kodierer (conv1, conv2
mit Schritt 2, je GELU, Positionen, Pre-LN-Schichten, End-LayerNorm; K/V der Kreuzaufmerksamkeit aller Dekodiererschichten werden
dabei vorgerechnet und bleiben im Gewichtspuffer) und Dekodierer (ganze Folge ab Stelle 0 mit kausaler Maske, Logits über die
gebundene Token-Einbettung). Merkmale rechnet Python (`medien_ggml.log_mel`, numpy, wie `WhisperFeatureExtractor`). Der Graph wird je
Aufruf neu gebaut, Rechenpuffer über `ggml_gallocr`. Mtmd (mmproj) liest weiter nur aus einem Dateipfad; weitere Familien siehe unten, die übrigen sind
offen (Plan in STATUS-UND-RELEASES.md). Nativ fehlt außerdem ein eigener Zustandsleser (C++) für den Python-Zustand; das Lesen selbst
ist nativ (UDiSCo-Bibliothek). Laden schneller als die Quelle: kalt bei 4 von 5 gemessenen Modellen erreicht, warm nicht (Zahlen in
STATUS-UND-RELEASES.md).

Eigene Graphen weiterer Familien (19.12.2026, `nativ_ggml/uds7_medien_graphen.cpp`, Medienfassung 2, Python
`medien_graphen`): `vae_kl` Dekodierer (post_quant_conv, Mittelblock mit Aufmerksamkeit, Hochstufen mit nearest-Upscale, GroupNorm und
SiLU über `conv_2d_direct`), `clip_text` (Token- und Positionseinbettung, Pre-LN-Schichten mit kausaler Maske, quick_gelu oder gelu,
End-LayerNorm) und `oobleck_vae` Dekodierer (Snake mit exp(alpha/beta), transponierte 1D-Faltung, Residualeinheiten mit Dilatation
1/3/9; weight_norm wird beim Laden in einem Vorbereitungsgraphen zu `.weight` zusammengerechnet) und `vae_wan` Dekodierer mit den
Originalnamen (Bilder einer Folge als Stapel der 2D-Faltung; kausale 3D-Faltung als Summe der Zeitabgriffe nach kt - 1 Nullbildern,
gleich der bildweisen Rechnung von diffusers mit feat_cache; RMS-Norm über die Kanäle; zeitliches Hochstufen ab dem zweiten Bild über
time_conv, Abkürzung DupUp3D der Residualfassung; clamp(-1, 1)) sowie `clip_vision` Bildkodierer Qwen3.5/3.6 (mmproj; Feldeinbettung
als zwei Matrizen `weight`/`weight.1` für die beiden Zeitabgriffe, Positionstabelle bilinear mit align_corners, Pre-LN-Blöcke mit
2D-RoPE und GELU-tanh, post_ln, je 2×2 Felder verbunden, Projektor mm.0/GELU/mm.2). Der Plan (`F` Familie, `P` Kennzahlen,
`W` je Tensor) enthält nur die Tensoren des gerechneten Teils; der Rest bleibt im Archiv. Gerät über `geraet` (-1 CPU, sonst Karte),
jeder Knoten wird vor dem Rechnen mit `ggml_backend_supports_op` geprüft. Weitere Familien sind offen (STATUS-UND-RELEASES.md).

## Bauart Qwen3.5-MoE

| Teil | Rechnung |
|---|---|
| Normen | RMSNorm in der Form (1 + w) |
| Gated DeltaNet | Tiefenfaltung mit SiLU; gegatete Deltaregel in Abschnitten zu 64 Stellen (Prefill) bzw. als Schritt (Erzeugen); gegatete RMSNorm mit w direkt |
| Gated Attention | Q mit Tor, Q-/K-Norm, partielles RoPE, GQA, K/V-Cache |
| MoE | Router Softmax → top-k → neu normiert; SwiGLU-Experten; geteilter Experte mit Sigmoid-Tor |

Die Rechnung läuft in float32 auf den BF16-Werten (`rechnen='bfloat16'` wählbar). Geprüft wird sie zweifach: gegen die
transformers-Referenz `Qwen3_5MoeForCausalLM` (Toleranz) und als UDS7- gegen Direktladung aus der Quelle (bitgleich).

## Bauart Qwen3.5 dicht (`qwen3_5`, GGUF `qwen35`)

Gleicher Mischer und dieselben GGUF-Umrechnungen wie Qwen3.5-MoE (aus `qwen35moe` übernommen), je Schicht aber ein dichtes
SwiGLU-MLP (`mlp.gate_proj`/`up_proj`/`down_proj`, GGUF `ffn_gate`/`ffn_up`/`ffn_down`); keine Expertenablage, kein Pager.
Gerechnet werden `block_count - nextn_predict_layers` Schichten: die nextn-Schicht am Ende (`blk.<s>.nextn.*`, bei qwen3.8:27b
`blk.64`) und der MTP-Teil `mtp.*` werden nur abgelegt und zählen nicht zu `parameter_aktiv`. Ohne `output.weight` (gebundene
Einbettung, etwa qwen3.5:2b) rechnet der Kopf mit der Einbettung (Abbildungsschritt `optional`). Die Ollama-Fassungen von qwen3.5
(Bild- und MTP-Teil im selben Blob, `ssm_dt` ohne `.bias`) gehen zuerst durch `gguf-auszug`. Geprüft gegen transformers
`Qwen3_5ForCausalLM` (Toleranz 2e-3), GGUF Q8_0 gegen BF16 mit umgeordneten V-Köpfen (Gegenprobe mit falscher Reihenfolge) und UDS7
gegen Direktladung (bitgleich).

## Bauart Qwen4 (`qwen4_moe`, GGUF `qwen4exp`), nur Rechenweg ggml

Qwen4-35B-A3B (Ollama `qwen4:35b-a3b`) rechnet ausschließlich über den Rechenweg ggml: llama.cpp b13146 bringt die Bauart
(`src/models/qwen4exp.cpp`: Hyper-Connections, Gated DeltaNet, Aufmerksamkeit mit Indexer und Kompression, MoE mit 256 Experten,
PLE-n-Gramm-Einbettung, nextn-Schicht), der Patchsatz macht sie im Nutzermodus ohne Datei ladbar (Stellen 4 und 5). Einen eigenen
Python-Rechenweg gibt es dafür nicht: die Bauart trägt `RECHENWEGE = ("ggml")` und kein `Modell`; `lader.laden` ohne
`rechenweg=ggml`, `QuellGewichte` und der Python-Teil des Benchmarks melden das mit Grund (`bauarten.python_lader`).

Der Eintrag liefert dem Konverter die Ablage und die Zählung. Die Experten bleiben ganze Tensoren in den Tensorarchiven (keine
Expertenablage je Schicht), so wie der Rechenweg ggml sie liest und wie gemessen. Gezählt wird aus den Tensorformen: gesamt,
Experten, PLE-Tabelle (`per_layer_token_embd`), gerechnet ohne die nextn-Schicht (`blk.<s>.nextn.*`, die ganze Schicht nur
abgelegt), aktiv je Token = gerechnete Tensoren außer Experten und PLE-Tabelle + `expert_used_count` Experten je Schicht + die
je Token nachgeschlagenen PLE-Werte (`(ple.ngram_size - 1) * ple.heads_per_ngram` Zeilen der Breite
`embedding_length_per_layer_input`, wie `ple_n_heads` in llama.cpp). Die Einbettung `token_embd` zählt wie bei den übrigen
Bauarten ganz. Den Tokenizer nimmt der Rechenweg ggml aus den GGUF-Metadaten (`GgufTokenizer`), die Chat-Vorlage aus
`quelle/gguf_metadaten.json` -- ein Herstellerordner ist nicht nötig.

## Bauarten Qwen3-MoE (`qwen3_moe`, GGUF `qwen3moe`) und Qwen2/2.5 (`qwen2`), nur Rechenweg ggml

Die älteren Qwen-Familien aus Ollama (qwen3:30b-a3b und qwen3-coder:30b-a3b als `qwen3moe`; qwen2.5-coder:14b/1.5b/0.5b als `qwen2`)
rechnen wie Qwen4 nur über den Rechenweg ggml: llama.cpp b13146 bringt beide Bauarten mit (`src/models/qwen3moe.cpp`: Aufmerksamkeit
mit q/k-Norm, Experten ohne geteilten Experten; `src/models/qwen2.cpp`: Bias in q/k/v, dichtes SwiGLU-MLP, ohne `output.weight` Kopf
aus der Einbettung). Die Bausteine des eigenen Python-Wegs (Gated DeltaNet, Normen 1 + w, M-RoPE von qwen35) passen dazu nicht; die
Bauarten tragen daher `RECHENWEGE = ("ggml")` und kein `Modell` (Ablehnung mit Grund über `bauarten.python_lader`).

Das Gemeinsame steht in `bauarten/nur_ggml.py`: nur GGUF-Quellen (safetensors haben keine Abbildung auf die GGUF-Namen); die
Tensoren `blk.<s>.*` müssen genau die Schichten 0 .. `block_count` − 1 belegen; Experten bleiben ganze Tensoren in den
Tensorarchiven (keine Expertenablage, `experten_regel` leer). Die MoE-Bauart verlangt je Schicht `ffn_{gate,up,down}_exps` und den
Router `ffn_gate_inp` mit `expert_count` Experten in der ersten Achse und 0 < `expert_used_count` ≤ `expert_count`; die dichte
Bauart lehnt Experten-, Router- und Shared-Expert-Tensoren ab (MoE-Kopf in dichter Bauart). Gezählt wird aus den Tensorformen:
dicht aktiv = gesamt, MoE aktiv = alles außer Experten + `expert_used_count` von `expert_count` Experten je Schicht; nichts wird
nur abgelegt. Den Tokenizer nimmt der Rechenweg ggml aus den GGUF-Metadaten (`GgufTokenizer`).

Bauart `qwen3vl` (Qwen3-VL dicht, nur der Sprachteil, `bauarten/qwen3vl.py`, seit 22.12.2026, unveröffentlicht): Rechenweg ggml nach
llama.cpp b13146 `src/models/qwen3vl.cpp`. Der Ollama-Blob qwen3-vl:8b trägt den Bildteil (459 Tensoren `v.*`) im selben Kopf, und
`rope.dimension_sections`, das llama.cpp verlangt (`get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, …, 4, true)`), fehlt in den
Metadaten. Die Bauart prüft beides vor dem Schreiben; der Weg ist `gguf-auszug` (nur Text) mit
`--schluessel qwen3vl.rope.dimension_sections=…` und Pflichtangabe `--schluessel-quelle` (Wert aus der config.json des Herstellers,
`rope_scaling.mrope_section`, nie geraten). Der Bildteil wird ein eigenes mmproj (`mmproj-qwen3vl`, `mmproj.qwen3vl_aus_ollama`).

Bauart `inkling2_loop` (Inkling-2-Mini mit Schleifenkern, `bauarten/inkling2_loop.py`, unveröffentlicht): nur Rechenweg ggml nach
llama.cpp b13146 `src/models/inkling2-loop.cpp`. MoE ohne geteilten Experten (`ffn_gate_up_exps` fusioniert, `ffn_down_exps`,
Router `ffn_gate_inp`); der Schleifenkern (`loop.start`, `loop.end`, `loop.count`, `loop.gate_rank`) wird gegen die Grenzen der
Referenz geprüft, Cache-Plätze höchstens 512; kein MTP im Haupt-GGUF. Dazu die Blocktypen IQ4_NL und NVFP4.

## GGUF-Blöcke

Aus einer quantisierten GGUF bleiben die Blöcke im Archiv unverändert. Der Pager liest die Experten roh (uint8) und hält sie roh
in RAM- und Kartenstufe; `GgufGewichte` entpackt eine Schicht je Rolle gemeinsam auf dem Zielgerät (`quanten.entpacken_torch`,
Vorgabe float16, F32 bleibt float32) und rechnet die Gewichte außerhalb der Experten einmal beim Laden nach der GGUF-Abbildung der
Bauart um. Gerechnet wird wie bei BF16 in `rechnen` (float32). Die Gegenprobe `quell_gewichte` rechnet dieselbe Bauart direkt aus
der GGUF; UDS7 und GGUF direkt ergeben bitgleiche Logits.

## Herkunft

Eigene Fassung. Die Rechnung folgt der veröffentlichten Bauart (transformers `modeling_qwen3_5_moe`, Apache-2.0, nur als
Referenz im Test, kein übernommener Code). Der Zugriff auf UDS7 erfolgt über die Bibliothek des UDiSCo-Werkzeugs.


## Zielgerät des Expertencaches

Der Schlüssel enthält Schicht, Expertennummer und konkretes Zielgerät. Eine unbestimmte CUDA-Angabe wird vor dem Zugriff aufgelöst. Nach dem Fixieren einer Schicht verwirft der Pager ihre bisherigen Karteneinträge auf allen Geräten.
