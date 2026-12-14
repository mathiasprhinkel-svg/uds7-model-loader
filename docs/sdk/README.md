# SDK

Stand: offen. API- und CLI-Referenz werden noch nicht aus dem Quelltext erzeugt; bis dahin gilt die Übersicht in
[../FUNKTIONEN.md](../FUNKTIONEN.md) und die Hilfe der Befehlszeile (`uds7modell --help`, `uds7modell <befehl> --help`).

## Beispiel (Python)

```python
from uds7modell import konverter, lader

beleg = konverter.konvertieren("quelle-bf16", "modelle/probe-bf16-uds7")
assert beleg["urteil"] == "PASS"
modell = lader.laden("modelle/probe-bf16-uds7", geraet="cpu", tempo={"ram_experten": 64})
erg = modell.antworten([{"role": "user", "content": "Hallo"}], optionen={"temperature": 0, "num_predict": 32})
print(erg["text"], erg["pager"]["je_token"])
modell.close()
```

Lauffähig belegt ist dieser Weg durch die Tests in `tests/test_uds7modell_modul.py` (Probemodell, CPU).

## Beispiel Bild- und Audiomodelle (ab 0.10.4)

```python
from uds7modell import konverter, medien

beleg = konverter.konvertieren("whisper.safetensors", "modelle/whisper-uds7")
print(medien.info("modelle/whisper-uds7")["familie"])
zustand = medien.zustand("modelle/whisper-uds7")  # Tensoren je Name, Integrität über die Bibliothek
```

Belegt durch `tests/test_uds7modell_medien.py` (kleine Probemodelle je Familie, CPU); Befehlszeile `uds7modell medien-info` und `uds7modell medien-gegenprobe`.
