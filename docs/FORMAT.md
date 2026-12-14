# Ablageformat `uds7modell/2`

Normativ. Ein konvertiertes Modell ist ein Ordner. Sein Name ist der Modellname aus `a-z 0-9 . _ -` mit dem Zusatz `-uds7` am
Stamm, optional `:Etikett`. Alle Archive sind UDS7 gchunk und werden über die native UDiSCo-Bibliothek geschrieben und gelesen.
Schema 2 (Repository ab 0.2.0) ergänzt Teilarchive und die Dateigrenze; ein Modell mit Schema `uds7modell/1` (ohne Teile) bleibt
lesbar, seine Einträge sind dieselben.

| Datei | Inhalt |
|---|---|
| `modell.uds7` | `modell.json` (Manifest) und `quelle/<datei>` (Begleitdateien der Quelle: config.json, generation_config.json, Tokenizer, Chat-Vorlage, Lizenztext, README bzw. `gguf_metadaten.json`) |
| `tensoren-<nnn>.uds7` | je Tensor außerhalb der Experten ein Mitglied `t/<tensorname>`: die Rohbytes der Quelle (little endian, unverändert); höchstens 1 GiB und höchstens die Teilgröße Rohbytes je Archiv; ein Tensor über der Teilgröße liegt in Teilarchiven (siehe „Teilarchive“) |
| `pager-schicht-<ii>.uds7` | je MoE-Schicht: `e<jjjj>.gate`, `e<jjjj>.up`, `e<jjjj>.down` (BF16-Rohbytes, Formen [I, D], [I, D], [D, I]; aus einer quantisierten GGUF die unveränderten Blöcke des Experten) und `index.json` |
| `belege.uds7` | `konvertierung.json` (Beleg) und `pruefakte/<archiv>.json` (native Prüfakten) |

Schreibreihenfolge: Experten, Tensoren, `modell.uds7`, Rundreise, Prüfakten, `belege.uds7`. Ohne `modell.uds7` gilt ein Ordner
nicht als Modell.

## Teilarchive und Dateigrenze

Keine Datei des Modellordners liegt über der Dateigrenze `max_datei` (Konverter `--max-datei BYTES`, Vorgabe 2 GiB − 64 MiB =
2.080.374.784 B wegen der Asset-Grenze von GitHub Releases, mindestens 1 MiB). Die Teilgröße ist die Grenze minus einer Reserve
für Kopf, Chunktabelle und Prüfsummen (max(64 KiB, Grenze/128)), abgerundet auf 256 KiB; bei der Vorgabe 2.064.121.856 B.

- Ein Tensor mit mehr Rohbytes als die Teilgröße wird in Byte-Bereiche geteilt. Jeder Teil ist ein eigenes Archiv
  `tensoren-<nnn>.uds7` mit genau einem Mitglied `t/<tensorname>.teil-<kkk>` (k ab 000). Die Teile liegen lückenlos hintereinander;
  zusammengesetzt ergeben sie die Rohbytes der Quelle.
- Expertentensoren (`*_exps.weight`) werden an Expertengrenzen geteilt: jeder Teil außer dem letzten ist ein Vielfaches der Bytes
  eines Experten.
- Das Ablage-Urteil (gepackt oder roh und zusammenhängend) gilt für den ganzen Tensor; roh heißt dann: jeder Teil roh und
  zusammenhängend in seinem Archiv.
- Die Expertenablage je Schicht (`pager-schicht-<ii>.uds7`) wird nicht geteilt; liegt sie über der Teilgröße, lehnt der Konverter
  vor dem Schreiben ab.
- Nach dem Schreiben zählt der Konverter jede Datei gegen die Grenze; eine Überschreitung bricht ab (Urteil `PASS` nur, wenn
  eingehalten).
- Rohe Teile (Ablage-Urteil roh) beginnen in ihrer Datei an einem Vielfachen von 64 KiB: davor steht ein Füllmitglied
  `_ausrichtung.vor` aus Nullen, dessen Größe der Konverter aus der gemessenen Lage der Chunks bestimmt. Die Reihenfolge der
  Mitglieder bestimmt der Schreiber, abhängig von Inhalt und Größe; liegt die Füllung hinter den Daten, versucht der Konverter
  größere Füllungen derselben Restklasse (Schritte von 64 KiB, höchstens 8, unter der Dateigrenze). Gelingt es nicht, liegt der Teil
  roh ohne Ausrichtung (`ausgerichtet` false; der Host kopiert ihn dann). Wo es in die Teilgröße passt, ist jeder Teil außer dem letzten ein Vielfaches von 64 KiB (bei
  Expertentensoren das kleinste gemeinsame Vielfache mit den Bytes eines Experten). Im Manifest: `teile[k].datei_versatz`,
  `archive[...].ausrichtung` (`datei_versatz`, `fuell_vor`, `ausgerichtet`) und `ablage.ausgerichtet`. Der ggml-Host ab Fassung 16
  bildet solche Teile nacheinander in einen zusammenhängenden Adressbereich ab (P2 bleibt erhalten).

Der Leser prüft beim Öffnen den Aufbau der Teile (mindestens zwei, lückenlos ab Versatz 0, Summe gleich `bytes`, jedes
Teilarchiv im Manifest mit Größe vorhanden), beim Lesen SHA-256 je Teil und des ganzen Tensors. Das UDS7-Format selbst ändert sich
dadurch nicht: die Teilung liegt allein im Manifest.

## Profil

Codec `auto-lesezeit` des nativen Schreibers. Jedes Stück zu 256 KiB wird roh, mit zstd, mit Gleitkomma-Feldern, mit
Betragsmaske oder mit dem bf16-Exponentenfenster BXF2 gespeichert. Gewählt wird nach Größe gegen Lesezeit; jeder Kandidat wird
bitgleich zurückgelesen. Die Bibliothek prüft beim Lesen SHA-256 je Chunk und Datei. Die Prüfsummenliste und der Merker der
Herkunftsprüfung sowie `belege.uds7` sind zstd-gepackt.

## Manifest `modell.json` (Schema `uds7modell/2`)

| Feld | Bedeutung |
|---|---|
| `name`, `format` (`uds7-gchunk-bxf2`), `profil`, `kennzeichen`, `erzeugt` | Kennung |
| `quantisierung` | `BF16`, wenn alle Tensoren BF16 sind, aus einer quantisierten GGUF `GGUF-Blöcke <Typen> (unverändert)`, sonst `gemischt`; `dtypes` nennt die vorkommenden (auch die der Experten) |
| `quelle` | `art` (safetensors/gguf; safetensors auch als einzelne Datei eines Bild-/Audiomodells), `pfad`, `repo`, `revision`, `lizenz`, `pruefsummen` (Liste und ihre SHA-256), `geprueft_gegen_liste`, `dateien` (Bytes und SHA-256 je benutzter Quelldatei) |
| `lizenz` | Lizenz der Quelle (Pflicht) |
| `teil` | `null` oder Ausschnitt `{schichten, vollstaendig: false, grund}` – ein Teil ist nicht ladbar |
| `bauart` | `familie`, `lader` (die Bauart hat einen eigenen Python-Rechenweg), `rechenwege` (ab 0.10.2, etwa `["ggml"]` bei qwen4exp, `["python", "ggml"]` sonst, leer ohne Bauart), bei GGUF `konfiguration` (Metadaten ohne lange Listen); `art` (`sprache`, `bild`, `audio`, `null` ohne Bauart) und bei Bild-/Audiobauarten `medien` (Titel, Merkmale, Komponenten, Grund für den offenen Rechenweg ggml) |
| `begleit` | Begleitdatei → Mitglied, Bytes, SHA-256; bei Bild-/Audiomodellen aus safetensors zusätzlich die erzeugte `safetensors_metadaten.json` (`__metadata__` je Quelldatei, keine Quelldatei, nicht unter `quelle.dateien`) |
| `archive` | Archiv → Bytes, SHA-256 der Datei, Rohbytes, Quote, Lese- und Packzeit |
| `tensoren` | je Tensor `name`, `dtype`, `form`, `bytes`, `sha256` der Rohbytes (des ganzen Tensors), `archiv`, `mitglied`, `quelle` (Datei und ihre SHA-256); geteilt statt `archiv` und `mitglied` die Liste `teile` mit je `archiv`, `mitglied`, `versatz`, `bytes`, `sha256` des Teils; bei get_rows- und Expertentensoren `ablage` (Urteil) |
| `max_datei` | (Schema 2) `grenze` in Bytes, `teil_rohbytes`, `geteilt` (Namen der geteilten Tensoren) |
| `experten` | `regel` (`gate_up_fused` oder bei GGUF `gguf_getrennt`), `zerlegung`, `rollen`, `schichten` → Archiv, Bytes, SHA-256, `n`, `formen`, `quelltensoren` |
| `begleit_pruefung` | nur mit `begleit_aus`: Ordner, SHA-256 je übernommener Datei, Vokabelzahl, `nur_in_gguf` (Token-IDs nur in der GGUF), `merges_gleich`, Vorlage gleich |
| `zaehlung` | aus den Tensorformen gezählt: `parameter` (alle abgelegten Tensoren), `parameter_experten`, `parameter_gerechnet` (Tensoren, die die Bauart rechnet, mit allen Experten), `parameter_nur_abgelegt` (etwa Bild- und MTP-Teil), bei qwen4exp `parameter_ple` (PLE-Tabelle), `parameter_aktiv` (gerechnete übrige + top-k Experten je Schicht) mit `aktiv_regel` |
| `werkzeug` | Modul, Fassung, Stand der Bibliothek |

## Expertenindex `index.json` (Schema `uds7modell.experten/1`)

`schicht`, `n`, `formen`, `rollen` (`gate`, `up`, `down`), `zerlegung` (gate = gate_up_proj[j, :I], up = gate_up_proj[j, I:],
down = down_proj[j]), `quelltensoren` (Name, Datei, Form, SHA-256 der fusionierten Quelltensoren), `sha256` (je Experte und
Rolle) und `karte` (je Experte die beiden 32-Bit-Summen des Kartenkerns je Stück zu 256 KiB, Rollen hintereinander).

Aus einer quantisierten GGUF: `zerlegung` = gate = ffn_gate_exps[j], up = ffn_up_exps[j], down = ffn_down_exps[j], dazu `dtypes`
(Blocktyp je Rolle, etwa IQ3_XXS) und `bytes` (Rohbytes je Experte und Rolle); `formen` nennt die Werte, nicht die Bytes. Ohne
`karte`: der Kartenkern dekodiert nur BF16.

## GGUF-Blöcke

Typen (ggml-Nummer, Werte und Bytes je Block): Q8_0 (8; 32, 34), Q6_K (14; 256, 210), IQ3_XXS (18; 256, 98), IQ3_S (21; 256, 110),
IQ4_XS (23; 256, 136), Q4_K (12; 256, 144); F32 und F16 wie in safetensors. Q2_K, Q3_K, Q5_K, Q4_0, Q4_1, Q5_0 und Q5_1
werden ebenfalls unverändert abgelegt, aber nicht entpackt (nur Rechenweg ggml). Tensoren und Experten tragen den Blocktyp als `dtype` und liegen als die
unveränderten Blöcke der GGUF vor; `bytes` und `sha256` gelten für die Blöcke. Entpackt wird erst im Lader (`uds7modell.quanten`,
bitgleich zu ggml), umgerechnet nach der GGUF-Abbildung der Bauart. Kennzeichen `KENNZEICHEN_GGUF`.

## Bild- und Audiomodelle

Dasselbe Format ohne Änderung: alle Tensoren in den Tensorarchiven (keine Expertenablage), in den dtypes der Quelle (BF16, F16, F32, I64 …; GGUF-Blöcke wie oben). Kennzeichen `KENNZEICHEN_MEDIEN`. `zaehlung` nennt zusätzlich `komponenten` (Parameter je Komponente der Bauart, etwa `kodierer`/`dekodierer` einer VAE, `unet`/`vae`/`text_kodierer` einer Stable-Diffusion-Gesamtdatei); `nur_abgelegt` (EMA-Kopie, Rauschplan) zählt nicht zu `parameter_gerechnet`. Bauarten und Erkennung: [ARCHITEKTUR.md](ARCHITEKTUR.md#bild--und-audiomodelle).

## Beleg `konvertierung.json` (Schema `uds7modell.konvertierung/1`)

Er enthält:
- Name, Ziel, Quelle, Familie, Teil;
- Kernarchiv, Archive, Prüfakten-Urteile mit Zeit, Rundreise (Tensoren, Expertentensoren, bitgleich, gegen Quelle, Dauer);
- Zählung, Bytes, Rohbytes, Quote, Zeit der Herkunftsprüfung und gehashte Bytes;
- Bibliothek, Fäden, Dauer, Urteil (`PASS` nur bei bitgleicher Rundreise und allen Prüfakten `PASS`).

## Prüfsummenliste `<quelle>.pruefsummen.json`

Sie ist optional und liegt neben der Quelle: `repo`, `revision`, `lizenz` und `dateien` (Name → `bytes`, `sha256`). Ist sie
vorhanden, muss jede benutzte Datei darin stehen und passen. Angaben auf der Befehlszeile dürfen ihr nicht widersprechen.
