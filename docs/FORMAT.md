# Ablageformat `uds7modell/1`

Normativ. Ein konvertiertes Modell ist ein Ordner. Sein Name ist der Modellname aus `a-z 0-9 . _ -` mit dem Zusatz `-uds7` am
Stamm, optional `:Etikett`. Alle Archive sind UDS7 gchunk und werden über die native UDiSCo-Bibliothek geschrieben und gelesen.

| Datei | Inhalt |
|---|---|
| `modell.uds7` | `modell.json` (Manifest) und `quelle/<datei>` (Begleitdateien der Quelle: config.json, generation_config.json, Tokenizer, Chat-Vorlage, Lizenztext, README bzw. `gguf_metadaten.json`) |
| `tensoren-<nnn>.uds7` | je Tensor außerhalb der Experten ein Mitglied `t/<tensorname>`: die Rohbytes der Quelle (little endian, unverändert); höchstens 1 GiB Rohbytes je Archiv, ein größerer Tensor bekommt ein eigenes |
| `pager-schicht-<ii>.uds7` | je MoE-Schicht: `e<jjjj>.gate`, `e<jjjj>.up`, `e<jjjj>.down` (BF16-Rohbytes, Formen [I, D], [I, D], [D, I]; aus einer quantisierten GGUF die unveränderten Blöcke des Experten) und `index.json` |
| `belege.uds7` | `konvertierung.json` (Beleg) und `pruefakte/<archiv>.json` (native Prüfakten) |

Schreibreihenfolge: Experten, Tensoren, `modell.uds7`, Rundreise, Prüfakten, `belege.uds7`. Ohne `modell.uds7` gilt ein Ordner
nicht als Modell.

## Profil

Codec `auto-lesezeit` des nativen Schreibers. Jedes Stück zu 256 KiB wird roh, mit zstd, mit Gleitkomma-Feldern, mit
Betragsmaske oder mit dem bf16-Exponentenfenster BXF2 gespeichert. Gewählt wird nach Größe gegen Lesezeit; jeder Kandidat wird
bitgleich zurückgelesen. Die Bibliothek prüft beim Lesen SHA-256 je Chunk und Datei. Die Prüfsummenliste und der Merker der
Herkunftsprüfung sowie `belege.uds7` sind zstd-gepackt.

## Manifest `modell.json` (Schema `uds7modell/1`)

| Feld | Bedeutung |
|---|---|
| `name`, `format` (`uds7-gchunk-bxf2`), `profil`, `kennzeichen`, `erzeugt` | Kennung |
| `quantisierung` | `BF16`, wenn alle Tensoren BF16 sind, aus einer quantisierten GGUF `GGUF-Blöcke <Typen> (unverändert)`, sonst `gemischt`; `dtypes` nennt die vorkommenden (auch die der Experten) |
| `quelle` | `art` (safetensors/gguf), `pfad`, `repo`, `revision`, `lizenz`, `pruefsummen` (Liste und ihre SHA-256), `geprueft_gegen_liste`, `dateien` (Bytes und SHA-256 je benutzter Quelldatei) |
| `lizenz` | Lizenz der Quelle (Pflicht) |
| `teil` | `null` oder Ausschnitt `{schichten, vollstaendig: false, grund}` – ein Teil ist nicht ladbar |
| `bauart` | `familie`, `lader` (Register hat die Familie), bei GGUF `konfiguration` (Metadaten ohne lange Listen) |
| `begleit` | Begleitdatei → Mitglied, Bytes, SHA-256 |
| `archive` | Archiv → Bytes, SHA-256 der Datei, Rohbytes, Quote, Lese- und Packzeit |
| `tensoren` | je Tensor `name`, `dtype`, `form`, `bytes`, `sha256` der Rohbytes, `archiv`, `mitglied`, `quelle` (Datei und ihre SHA-256) |
| `experten` | `regel` (`gate_up_fused` oder bei GGUF `gguf_getrennt`), `zerlegung`, `rollen`, `schichten` → Archiv, Bytes, SHA-256, `n`, `formen`, `quelltensoren` |
| `begleit_pruefung` | nur mit `begleit_aus`: Ordner, SHA-256 je übernommener Datei, Vokabelzahl, `nur_in_gguf` (Token-IDs nur in der GGUF), `merges_gleich`, Vorlage gleich |
| `zaehlung` | aus den Tensorformen gezählt: `parameter` (alle abgelegten Tensoren), `parameter_experten`, `parameter_gerechnet` (Tensoren, die die Bauart rechnet, mit allen Experten), `parameter_nur_abgelegt` (etwa Bild- und MTP-Teil), `parameter_aktiv` (gerechnete übrige + top-k Experten je Schicht) mit `aktiv_regel` |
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
IQ4_XS (23; 256, 136); F32 und F16 wie in safetensors. Tensoren und Experten tragen den Blocktyp als `dtype` und liegen als die
unveränderten Blöcke der GGUF vor; `bytes` und `sha256` gelten für die Blöcke. Entpackt wird erst im Lader (`uds7modell.quanten`,
bitgleich zu ggml), umgerechnet nach der GGUF-Abbildung der Bauart. Kennzeichen `KENNZEICHEN_GGUF`.

## Beleg `konvertierung.json` (Schema `uds7modell.konvertierung/1`)

Er enthält:
- Name, Ziel, Quelle, Familie, Teil;
- Kernarchiv, Archive, Prüfakten-Urteile mit Zeit, Rundreise (Tensoren, Expertentensoren, bitgleich, gegen Quelle, Dauer);
- Zählung, Bytes, Rohbytes, Quote, Zeit der Herkunftsprüfung und gehashte Bytes;
- Bibliothek, Fäden, Dauer, Urteil (`PASS` nur bei bitgleicher Rundreise und allen Prüfakten `PASS`).

## Prüfsummenliste `<quelle>.pruefsummen.json`

Sie ist optional und liegt neben der Quelle: `repo`, `revision`, `lizenz` und `dateien` (Name → `bytes`, `sha256`). Ist sie
vorhanden, muss jede benutzte Datei darin stehen und passen. Angaben auf der Befehlszeile dürfen ihr nicht widersprechen.
