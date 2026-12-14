"""Lader für Bild- und Audiomodelle im UDS7-Format.

Ein Bild- oder Audiomodell hat im Modul keinen eigenen Antwort-Rechenweg; gerechnet wird im Programm des Modells (diffusers,
transformers, ComfyUI, ptts …). Der Lader liefert dafür den Zustand (Name -> Tensor) direkt aus den UDS7-Archiven: jeder Tensor gegen
seine SHA-256 im Manifest geprüft, in den dtypes der Quelle (BF16 als bfloat16), wahlweise nur eine Komponente (etwa nur die VAE einer
Stable-Diffusion-Gesamtdatei: modular geladen, der Rest bleibt im Archiv). GGUF-Blöcke (Q8_0 …) kommen roh oder mit `entpacken=True`
als float32 (bitgleich zu ggml, `uds7modell.quanten`).

`gegenprobe` rechnet dasselbe Modell einmal mit dem Zustand aus der Quelle (safetensors über `safetensors.torch.load_file`, der
bisherige Weg) und einmal aus UDS7 und vergleicht die Ausgaben bitgenau; gemessen werden Ladezeit beider Wege und Rechenzeit. Gebaut
für die Familien mit einer Klasse in diffusers bzw. transformers: `whisper` (WhisperForConditionalGeneration: Encoder-Ausgabe zu einem
selbst erzeugten Prüfsignal `whisper_signal` und Logits eines festen Decoder-Schritts), `vae_kl` (AutoencoderKL, Dekodieren), `oobleck_vae`
(AutoencoderOobleck, Dekodieren), `clip_text` (CLIPTextModel). Diese Bibliotheken sind keine Abhängigkeit des Moduls; fehlen sie,
meldet `gegenprobe` den Grund."""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import ablage as A
from uds7modell import bauarten, nativ, quanten
from uds7modell.fehler import BauartFehler, Uds7ModellFehler
from uds7modell.quellen import DTYPES

#: Familien mit Gegenprobe über ein fremdes Rechenprogramm (Klasse und Weg)
GEGENPROBE = {"vae_kl": "diffusers AutoencoderKL.decode", "oobleck_vae": "diffusers AutoencoderOobleck.decode",
              "clip_text": "transformers CLIPTextModel",
              "whisper": "transformers WhisperForConditionalGeneration (Encoder-Ausgabe und Logits eines festen Decoder-Schritts)"}
#: Länge des synthetischen Prüfsignals der Whisper-Gegenprobe (Sekunden; der Merkmalsrechner füllt auf 30 s auf)
WHISPER_SIGNAL_S = 5.0


def _bauart(m: A.Uds7Modell) -> Any:
    familie = (m.manifest.get("bauart") or {}).get("familie")
    modul = bauarten.holen(familie)
    if not bauarten.ist_medien(modul):
        raise BauartFehler(f"Bauart {familie!r} ist kein Bild- oder Audiomodell (bekannt: "
                           f"{', '.join(b.FAMILIE for b in bauarten.medien.FAMILIEN)})")
    return modul


def info(ordner: Path | str) -> dict[str, Any]:
    """Familie, Art, Komponenten mit Tensorzahl und Bytes, dtypes und Zählung aus dem Manifest (kein Tensor wird gelesen)."""
    with A.Uds7Modell(ordner) as m:
        b = _bauart(m)
        komp: dict[str, dict[str, int]] = {}
        for e in m.manifest["tensoren"]:
            k = komp.setdefault(b.komponente(e["name"]), {"tensoren": 0, "bytes": 0})
            k["tensoren"] += 1
            k["bytes"] += int(e["bytes"])
        return {"name": m.name, "familie": b.FAMILIE, "art": b.ART, "titel": b.TITEL, "komponenten": dict(sorted(komp.items())),
                "dtypes": m.manifest.get("dtypes"), "zaehlung": m.manifest.get("zaehlung"), "lizenz": m.manifest.get("lizenz"),
                "rechenweg_ggml": b.rechenweg_text()}


def namen(ordner_oder_modell: Any, *, komponente: str | Sequence[str] | None = None, praefix: str | None = None) -> list[str]:
    """Tensornamen in Manifestreihenfolge, wahlweise nur einer oder mehrerer Komponenten bzw. eines Präfixes."""
    if isinstance(ordner_oder_modell, A.Uds7Modell):
        m = ordner_oder_modell
        b = _bauart(m)
        wahl = {komponente} if isinstance(komponente, str) else (set(komponente) if komponente is not None else None)
        aus = [e["name"] for e in m.manifest["tensoren"]
               if (wahl is None or b.komponente(e["name"]) in wahl) and (praefix is None or e["name"].startswith(praefix))]
        if not aus:
            raise Uds7ModellFehler(f"keine Tensoren für Komponente {komponente!r} / Präfix {praefix!r}")
        return aus
    with A.Uds7Modell(ordner_oder_modell) as m:
        return namen(m, komponente=komponente, praefix=praefix)


#: Ausrichtung der Tensoren im gemeinsamen Zielpuffer des schnellen Lesewegs (Bytes)
AUSRICHTUNG = 64
#: Fäden des einen Bibliotheksaufrufs, wenn `zustand` keine Zahl bekommt: alle logischen Kerne (das Laden ist ein kurzer Stoß; gemessen
#: 14.12.2026 warm mit 4/8/12/16 Fäden, mehr Fäden schneller, siehe docs/STATUS-UND-RELEASES.md)
FAEDEN_EIN_AUFRUF = os.cpu_count() or 4
#: Blockgröße des Vorlesens (große, der Reihe nach gelesene Blöcke statt Seitenfehler im Speicherabbild, wichtig bei kaltem Cache)
VORLESEN_BLOCK = 8 << 20


def _vorlesen(bereiche: dict[Path, list[tuple[int, int]]], faeden: int) -> int:
    """Die gespeicherten Bytes der berührten Chunks in großen Blöcken lesen (füllt den Dateicache des Systems, die Daten werden
    verworfen), damit das Dekodieren auf dem Speicherabbild nicht Seite für Seite von der Platte wartet. Rückgabe: gelesene Bytes."""
    auftraege: list[tuple[Path, int, int]] = []
    for pfad, liste in bereiche.items():
        liste.sort()
        von, bis = liste[0]
        zusammen = []
        for a, b in liste[1:]:                       # benachbarte Chunks zu Läufen zusammenfassen
            if a <= bis + VORLESEN_BLOCK:
                bis = max(bis, b)
            else:
                zusammen.append((von, bis))
                von, bis = a, b
        zusammen.append((von, bis))
        for a, b in zusammen:
            for x in range(a, b, VORLESEN_BLOCK):
                auftraege.append((pfad, x, min(VORLESEN_BLOCK, b - x)))

    def eins(auftrag: tuple[Path, int, int]) -> int:
        pfad, x, n = auftrag
        puffer = bytearray(n)
        with open(pfad, "rb", buffering=0) as f:
            f.seek(x)
            return f.readinto(puffer) or 0

    if faeden > 1 and len(auftraege) > 1:
        with ThreadPoolExecutor(max_workers=int(faeden)) as pool:
            return sum(pool.map(eins, auftraege))
    return sum(eins(a) for a in auftraege)


def _torch_dtype(dtype: str) -> Any:
    import torch

    if dtype == "BF16":
        return torch.bfloat16
    if quanten.ist_quantisiert(dtype):
        return torch.uint8
    return torch.from_numpy(np.empty(0, dtype=DTYPES[dtype][0])).dtype


def _schnell_lesen(m: A.Uds7Modell, wahl: list[str], faeden: int, *, vorlesen: bool = False, ein_aufruf: bool | None = None
                   ) -> tuple[np.ndarray, dict[str, tuple[int, int]], dict[str, int]]:
    """Alle gewählten Tensoren in EINEN vorab belegten Puffer: Arbeitsliste je Mitglied (Archiv, Mitglied, Zieladresse), die
    Bibliothek dekodiert jedes Mitglied direkt an seine Stelle (`udisco_uds7_chunks_mitglied_lesen`, prüft dabei SHA-256 je Chunk und
    des Mitglieds) und gibt die GIL frei; `faeden` Fäden mit je eigenem Handle. Keine zweite Prüfsumme in Python. Rückgabe: (Puffer, Name -> (Versatz, Bytes),
    Zahlen)."""
    lage: dict[str, tuple[int, int]] = {}
    pos = 0
    for n in wahl:
        b = int(m.eintrag(n)["bytes"])
        lage[n] = (pos, b)
        pos += -(-b // AUSRICHTUNG) * AUSRICHTUNG
    puffer = np.empty(max(pos, AUSRICHTUNG), dtype=np.uint8)
    basis = int(puffer.ctypes.data)
    lib = nativ.bibliothek()
    arbeit: list[tuple[nativ.Archiv, str, int, int]] = []
    bereiche: dict[Path, list[tuple[int, int]]] = {}
    for n in wahl:
        e = m.eintrag(n)
        v0, b = lage[n]
        for teil in A.teile(e):
            ar = m._archiv(teil["archiv"])
            if vorlesen:
                for _g, gespeichert, versatz, _art in ar.lage(teil["mitglied"]):
                    bereiche.setdefault(ar.pfad, []).append((versatz, versatz + gespeichert))
            # je Mitglied ein Aufruf: die Bibliothek verteilt die Chunks eines Mitglieds selbst auf ihre Fäden (UDISCO_UDS7_FAEDEN);
            # Chunk für Chunk aus Python verteilt war gemessen langsamer (13.12.2026, CLIP-L warm 0,20 gegen 0,13 s). Die Bytezahl
            # prüft die Bibliothek (geschrieben == erwartet), die Integrität die SHA-256 je Chunk und Mitglied.
            arbeit.append((ar, teil["mitglied"], v0 + int(teil["versatz"]), int(teil["bytes"])))

    def eins(auftrag: tuple[nativ.Archiv, str, int, int]) -> None:
        ar, mitglied, z, g = auftrag    # ganzes Mitglied an seine Stelle (SHA-256 je Chunk und des Mitglieds in der Bibliothek)
        aus = nativ.c.c_uint64(0)
        r = int(lib.udisco_uds7_chunks_mitglied_lesen(ar.handle(), ar.datei(mitglied), basis + z, g, nativ.c.byref(aus)))
        if r != 0 or int(aus.value) != g:
            grund = {-2: "beschädigt (SHA-256 in der Bibliothek)", -5: "größer als erwartet"}.get(r, f"nicht lesbar ({r})")
            raise Uds7ModellFehler(f"{ar.pfad.name}: {mitglied} {grund}")

    vorgelesen = _vorlesen(bereiche, faeden) if (vorlesen and bereiche) else 0
    if ein_aufruf is None:
        ein_aufruf = hasattr(lib, "udisco_uds7_chunks_mitglieder_lesen")
    if ein_aufruf:
        if not hasattr(lib, "udisco_uds7_chunks_mitglieder_lesen"):
            raise Uds7ModellFehler("Bibliothek ohne udisco_uds7_chunks_mitglieder_lesen (ein_aufruf=True)")
        _alle_lesen(lib, arbeit, basis, faeden)
    elif faeden > 1 and len(arbeit) > 1:
        with ThreadPoolExecutor(max_workers=int(faeden)) as pool:
            list(pool.map(eins, arbeit))
    else:
        for a in arbeit:
            eins(a)
    return puffer, lage, {"auftraege": len(arbeit), "bytes": sum(a[3] for a in arbeit), "vorgelesen": vorgelesen, "faeden": int(faeden),
                          "ein_aufruf": bool(ein_aufruf)}


def _alle_lesen(lib: Any, arbeit: list[tuple[nativ.Archiv, str, int, int]], basis: int, faeden: int) -> None:
    """Alle Mitglieder in EINEM Aufruf `udisco_uds7_chunks_mitglieder_lesen`: die Bibliothek verteilt die Chunks aller Mitglieder
    gemeinsam auf `faeden` Fäden, dekodiert jeden direkt an seine Stelle (SHA-256 je Chunk) und prüft danach die SHA-256 jeder
    Datei, ebenfalls verteilt. Geprüft wird auch, dass
    jedes Mitglied genau die erwarteten Bytes hat (größer: -5 vorab, kleiner: geschriebene Bytes != erwartet)."""
    n = len(arbeit)
    if n == 0:
        return
    griffe: dict[int, int] = {}                 # ein Griff je Archiv (nicht je Mitglied über den fadenlokalen Speicher)
    handles = np.array([griffe[id(ar)] if id(ar) in griffe else griffe.setdefault(id(ar), ar.handle())
                        for ar, _m, _z, _g in arbeit], dtype=np.int64)
    dateien = np.array([ar.datei(m) for ar, m, _z, _g in arbeit], dtype=np.int64)
    ziele = np.array([basis + z for _a, _m, z, _g in arbeit], dtype=np.uint64)
    kap = np.array([g for _a, _m, _z, g in arbeit], dtype=np.uint64)
    geschrieben = np.zeros(n, dtype=np.uint64)
    nr = nativ.c.c_uint64(n)
    u64p = nativ.c.POINTER(nativ.c.c_uint64)
    r = int(lib.udisco_uds7_chunks_mitglieder_lesen(n, handles.ctypes.data, dateien.ctypes.data, ziele.ctypes.data, kap.ctypes.data,
                                                     max(0, int(faeden)), geschrieben.ctypes.data_as(u64p), nativ.c.byref(nr)))
    if r == 0:
        falsch = np.flatnonzero(geschrieben != kap)
        if not len(falsch):
            return
        i, r = int(falsch[0]), -7
    else:
        i = int(nr.value)
    ar, mitglied = (arbeit[i][0], arbeit[i][1]) if 0 <= i < n else (None, "?")
    grund = {-2: "beschädigt (SHA-256 in der Bibliothek)", -5: "größer als erwartet", -7: "kleiner als erwartet"}.get(r, f"nicht lesbar ({r})")
    raise Uds7ModellFehler(f"{ar.pfad.name if ar else '?'}: {mitglied} {grund}")


def zustand(ordner: Path | str, *, komponente: str | Sequence[str] | None = None, praefix: str | None = None,
            ohne_praefix: bool = False, entpacken: bool = False, geraet: str = "cpu", dateien_pruefen: bool = False,
            faeden: int | None = None, weg: str = "schnell", vorlesen: bool = False,
            ein_aufruf: bool | None = None, schliessen: str = "hintergrund") -> dict[str, Any]:
    """Zustand (Name -> torch-Tensor) aus UDS7, jeder Tensor SHA-256-geprüft. `komponente`/`praefix`: nur diese Tensoren (modular,
    die übrigen bleiben ungelesen). `ohne_praefix`: den Präfix aus den Namen entfernen (etwa `first_stage_model.` -> VAE-Zustand).
    GGUF-Blöcke: roh (uint8) oder mit `entpacken` float32 in der Form der Werte. `dateien_pruefen`: vorher die SHA-256 jeder
    berührten Archivdatei gegen das Manifest (findet auch Schäden außerhalb der gelesenen Chunks, kostet einmal Lesen der Dateien).
    `faeden`: so viele Fäden zugleich (None: im einen Aufruf der Bibliothek `FAEDEN_EIN_AUFRUF`, sonst 4). `weg`: 'schnell'
    (Vorgabe) liest alle Tensoren je Mitglied parallel über die Bibliothek in
    einen vorab belegten Puffer, die Integrität belegt die SHA-256 je Chunk und Mitglied in der Bibliothek (die Tensoren sind Sichten auf den
    Puffer); 'python' liest je Tensor und prüft zusätzlich die SHA-256 des ganzen Tensors gegen das Manifest in Python
    (Referenzweg, doppelte Prüfung). `vorlesen` (nur 'schnell'): die gespeicherten Bytes vorher in großen Blöcken lesen (kalter
    Dateicache: Blöcke statt Seitenfehler). `ein_aufruf` (nur 'schnell'): alle Mitglieder in einem Aufruf der Bibliothek
    (`udisco_uds7_chunks_mitglieder_lesen`, Chunks aller Mitglieder auf `faeden` Fäden der Bibliothek); None = wenn die Bibliothek
    ihn hat, False = je Mitglied ein Aufruf auf `faeden` Python-Fäden (bisheriger Weg). `schliessen` (nur 'schnell'): 'hintergrund'
    (Vorgabe) gibt die Archive nach dem Lesen in einem eigenen Faden frei (`schliessen_abwarten`), 'sofort' vor der Rückgabe."""
    if weg not in ("schnell", "python"):
        raise ValueError(f"weg {weg!r}: 'schnell' oder 'python'")
    import torch

    if schliessen not in ("hintergrund", "sofort"):
        raise ValueError(f"schliessen {schliessen!r}: 'hintergrund' oder 'sofort'")
    aus: dict[str, Any] = {}
    m = A.Uds7Modell(ordner)
    spaeter = False
    try:
        wahl = namen(m, komponente=komponente, praefix=praefix)
        if dateien_pruefen:
            archive = (m.manifest.get("archive") or {})
            for a in sorted({t["archiv"] for n in wahl for t in A.teile(m.eintrag(n))}):
                if A.datei_sha256(m.ordner / a) != archive[a]["sha256"]:
                    raise Uds7ModellFehler(f"{a}: SHA-256 der Datei weicht vom Manifest ab -- beschädigt")
        # Archive vorher öffnen (der Griff-Cache des Lesers ist nicht für Fäden gebaut); mehrere Archive zugleich (das Öffnen liest
        # das Manifest jedes Archivs nativ und gibt die GIL frei), eingetragen wird im Hauptfaden
        fehlend = sorted({t["archiv"] for n in wahl for t in A.teile(m.eintrag(n))} - set(m._archive))
        if len(fehlend) > 1:
            with ThreadPoolExecutor(max_workers=min(len(fehlend), 8)) as pool:
                for a, ar in zip(fehlend, pool.map(lambda a: nativ.Archiv(m.ordner / a), fehlend)):
                    m._archive[a] = ar
        for a in fehlend:
            m._archiv(a)
        if faeden is None:
            ein = weg == "schnell" and ein_aufruf is not False and nativ.hat("udisco_uds7_chunks_mitglieder_lesen")
            faeden = FAEDEN_EIN_AUFRUF if ein else 4
        if weg == "schnell":
            import torch

            puffer, lage, _ = _schnell_lesen(m, wahl, faeden, vorlesen=vorlesen, ein_aufruf=ein_aufruf)
            ganz = torch.from_numpy(puffer)
            for n in wahl:
                e = m.eintrag(n)
                v, b = lage[n]
                roh = ganz[v:v + b]
                if quanten.ist_quantisiert(e["dtype"]):
                    t = (torch.from_numpy(quanten.entpacken_np(e["dtype"], puffer[v:v + b]).reshape(tuple(e["form"]))
                                          .astype(np.float32, copy=False)) if entpacken else roh)
                else:
                    t = roh.view(_torch_dtype(e["dtype"])).reshape(tuple(e["form"]))
                schluessel = n[len(praefix):] if (ohne_praefix and praefix) else n
                aus[schluessel] = t.to(geraet) if geraet != "cpu" else t
            spaeter = schliessen == "hintergrund"      # die Tensoren sind Sichten auf den eigenen Puffer, nicht auf die Archive
            return aus

        def eins(n: str) -> tuple[str, Any]:
            e = m.eintrag(n)
            if quanten.ist_quantisiert(e["dtype"]):
                roh = m.numpy(n)
                t = (torch.from_numpy(quanten.entpacken_np(e["dtype"], roh).reshape(tuple(e["form"])).astype(np.float32, copy=False))
                     if entpacken else torch.from_numpy(roh))
            else:
                t = m.torch(n)
            return (n[len(praefix):] if (ohne_praefix and praefix) else n), t

        if faeden > 1 and len(wahl) > 1:
            with ThreadPoolExecutor(max_workers=int(faeden)) as pool:
                paare = list(pool.map(eins, wahl))
        else:
            paare = [eins(n) for n in wahl]
        for schluessel, t in paare:
            aus[schluessel] = t.to(geraet) if geraet != "cpu" else t
    finally:
        if spaeter:
            _hintergrund_schliessen(m)
        else:
            m.close()
    return aus


#: Fäden, die Archive nach `zustand(..., schliessen='hintergrund')` schließen (siehe `schliessen_abwarten`)
_SCHLIESSER: list[threading.Thread] = []
_SCHLIESSER_SPERRE = threading.Lock()


def _hintergrund_schliessen(m: A.Uds7Modell) -> None:
    """Archive in einem eigenen Faden schließen: das Freigeben der Dateiabbilder kostet nach dem Lesen aller Chunks merklich
    (gemessen 14.12.2026 warm: Whisper large-v3-turbo 0,50-0,56 s mit, 0,31-0,38 s ohne Schließen vor der Rückgabe), der Aufrufer
    braucht die Archive nicht mehr, seine Tensoren liegen im eigenen Puffer. `schliessen_abwarten` wartet darauf (etwa bevor die
    Archivdateien gelöscht oder ersetzt werden); der Faden ist kein Daemon, der Interpreter wartet beim Beenden auf ihn."""
    t = threading.Thread(target=m.close, name="uds7modell-schliessen", daemon=False)
    with _SCHLIESSER_SPERRE:
        _SCHLIESSER[:] = [x for x in _SCHLIESSER if x.is_alive()]
        _SCHLIESSER.append(t)
    t.start()


def schliessen_abwarten(zeit: float | None = None) -> bool:
    """Wartet, bis alle von `zustand` im Hintergrund geschlossenen Archive frei sind; True, wenn keiner mehr läuft."""
    with _SCHLIESSER_SPERRE:
        offen = list(_SCHLIESSER)
    for t in offen:
        t.join(zeit)
    with _SCHLIESSER_SPERRE:
        _SCHLIESSER[:] = [x for x in _SCHLIESSER if x.is_alive()]
        return not _SCHLIESSER


def _quelle_zustand(quelle: Path | str) -> dict[str, Any]:
    """Bisheriger Weg: safetensors-Datei bzw. alle safetensors eines Ordners über `safetensors.torch.load_file`."""
    from safetensors.torch import load_file

    q = Path(quelle)
    dateien = [q] if q.is_file() else sorted(q.glob("*.safetensors"))
    if not dateien:
        raise Uds7ModellFehler(f"{q}: keine safetensors-Datei")
    aus: dict[str, Any] = {}
    for d in dateien:
        aus.update(load_file(str(d)))
    return aus


def _vae_kl(z: dict[str, Any]) -> Any:
    from diffusers import AutoencoderKL

    stufen = sorted({int(k.split(".")[2]) for k in z if k.startswith("encoder.down_blocks.")})
    breiten = [int(z[f"encoder.down_blocks.{i}.resnets.0.conv1.weight"].shape[0]) for i in stufen]
    je = len({k.split(".")[4] for k in z if k.startswith("encoder.down_blocks.0.resnets.")})
    latent = int(z["decoder.conv_in.weight"].shape[1])
    return AutoencoderKL(in_channels=int(z["encoder.conv_in.weight"].shape[1]), out_channels=int(z["decoder.conv_out.weight"].shape[0]),
                         down_block_types=("DownEncoderBlock2D",) * len(stufen), up_block_types=("UpDecoderBlock2D",) * len(stufen),
                         block_out_channels=tuple(breiten), layers_per_block=je, latent_channels=latent,
                         use_quant_conv="quant_conv.weight" in z, use_post_quant_conv="post_quant_conv.weight" in z)


def _clip_text(z: dict[str, Any]) -> Any:
    from transformers import CLIPTextConfig, CLIPTextModel

    z = {k.removeprefix("text_model."): v for k, v in z.items()}
    z = {"text_model." + k: v for k, v in z.items()}

    breite = int(z["text_model.embeddings.token_embedding.weight"].shape[1])
    cfg = CLIPTextConfig(vocab_size=int(z["text_model.embeddings.token_embedding.weight"].shape[0]), hidden_size=breite,
                         intermediate_size=int(z["text_model.encoder.layers.0.mlp.fc1.weight"].shape[0]),
                         num_hidden_layers=len({k.split(".")[3] for k in z if k.startswith("text_model.encoder.layers.")}),
                         num_attention_heads=breite // 64,
                         max_position_embeddings=int(z["text_model.embeddings.position_embedding.weight"].shape[0]))
    return CLIPTextModel(cfg)


def _anpassen(z: dict[str, Any], ziel: Any) -> dict[str, Any]:
    """Schlüssel an das Rechenprogramm angleichen: CLIP-Text mit oder ohne Präfix `text_model.` (transformers 5 ohne)."""
    ziel = set(ziel)
    aus = {}
    for k, v in z.items():
        if k not in ziel and k.startswith("text_model.") and k.removeprefix("text_model.") in ziel:
            k = k.removeprefix("text_model.")
        elif k not in ziel and "text_model." + k in ziel:
            k = "text_model." + k
        aus[k] = v
    return aus


def _modell_bauen(familie: str, z: dict[str, Any], konfiguration: dict[str, Any] | None) -> Any:
    if familie == "vae_kl":
        return _vae_kl(z)
    if familie == "clip_text":
        return _clip_text(z)
    if familie == "oobleck_vae":
        from diffusers import AutoencoderOobleck

        if not konfiguration:
            raise BauartFehler("oobleck_vae: Gegenprobe braucht config.json der Quelle (Begleitdatei)")
        return AutoencoderOobleck.from_config(konfiguration)
    if familie == "whisper":
        from transformers import WhisperConfig, WhisperForConditionalGeneration

        if not konfiguration:
            raise BauartFehler("whisper: Gegenprobe braucht config.json der Quelle (Begleitdatei)")
        return WhisperForConditionalGeneration(WhisperConfig.from_dict(konfiguration))
    raise BauartFehler(f"Gegenprobe für {familie!r} nicht gebaut (gebaut: {', '.join(GEGENPROBE)})")


def whisper_signal(seed: int, sekunden: float = WHISPER_SIGNAL_S, rate: int = 16000) -> np.ndarray:
    """Synthetisches Prüfsignal (selbst erzeugt, keine Aufnahme): Gleitton 200 -> 3000 Hz, zwei feste Töne mit Hüllkurve und
    leises Rauschen aus `seed`, float32 in [-1, 1]."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sekunden * rate), dtype=np.float64) / rate
    gleit = np.sin(2 * np.pi * (200 * t + (3000 - 200) / (2 * sekunden) * t * t))
    huelle = 0.5 * (1 - np.cos(2 * np.pi * np.minimum(t / sekunden, 1.0)))
    x = 0.4 * gleit + 0.2 * huelle * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 1320 * t)) + 0.02 * rng.standard_normal(t.size)
    return (x / max(1.0, float(np.abs(x).max()))).astype(np.float32)


def _rechnen(familie: str, modell: Any, seed: int, groesse: int, vorverarbeitung: dict[str, Any] | None = None) -> Any:
    import torch

    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if familie == "whisper":
            from transformers import WhisperFeatureExtractor

            if not vorverarbeitung:
                raise BauartFehler("whisper: Gegenprobe braucht preprocessor_config.json der Quelle (Begleitdatei)")
            fx = WhisperFeatureExtractor(**{k: v for k, v in vorverarbeitung.items()
                                            if k not in ("feature_extractor_type", "processor_class")})
            merkmale = torch.from_numpy(fx(whisper_signal(seed), sampling_rate=fx.sampling_rate, return_tensors="np")["input_features"])
            kodiert = modell.model.encoder(merkmale.float()).last_hidden_state
            # fester Decoder-Schritt: Startmarke und `groesse` - 1 Marken aus `seed`
            ids = torch.cat([torch.tensor([[modell.config.decoder_start_token_id]]),
                             torch.randint(0, modell.config.vocab_size, (1, max(0, groesse - 1)), generator=g)], dim=1)
            logits = modell(encoder_outputs=(kodiert,), decoder_input_ids=ids).logits
            return kodiert, logits
        if familie == "clip_text":
            n = modell.config.vocab_size
            ids = torch.randint(0, n, (1, min(groesse, modell.config.max_position_embeddings)), generator=g)
            return modell(input_ids=ids).last_hidden_state
        if familie == "vae_kl":
            z = torch.randn(1, modell.config.latent_channels, groesse, groesse, generator=g)
            return modell.decode(z).sample
        z = torch.randn(1, modell.config.decoder_input_channels, groesse, generator=g)
        return modell.decode(z).sample


def gegenprobe(ordner: Path | str, quelle: Path | str, *, seed: int = 0, groesse: int = 16, faeden: int = 4) -> dict[str, Any]:
    """Dasselbe Modell aus der Quelle (bisheriger Weg) und aus UDS7 rechnen, Ausgaben bitgenau vergleichen; Ladezeit beider Wege und
    Rechenzeit gemessen. Rechnet in float32 auf der CPU mit `faeden` Fäden (Eingabe: Zufall mit `seed`, `groesse` = Kantenlänge der
    Latenten bzw. Tokenzahl bzw. Latentlänge). Urteil PASS nur bei bitgleicher Ausgabe und bitgleichem Zustand."""
    import torch

    torch.set_num_threads(int(faeden))
    with A.Uds7Modell(ordner) as m:
        b = _bauart(m)
        roh_cfg = m.datei("config.json")
        roh_vv = m.datei("preprocessor_config.json")
    konfiguration = json.loads(roh_cfg.decode("utf-8")) if roh_cfg else None
    vorverarbeitung = json.loads(roh_vv.decode("utf-8")) if roh_vv else None
    t0 = time.perf_counter()
    zq = _quelle_zustand(quelle)
    t1 = time.perf_counter()
    zq_kopie = {k: v.clone() for k, v in zq.items()}     # materialisiert: jedes Byte der Quelle einmal gelesen
    t1b = time.perf_counter()
    del zq_kopie
    t1c = time.perf_counter()
    zu = zustand(ordner, faeden=faeden)
    t2 = time.perf_counter()
    zustand_gleich = set(zq) == set(zu) and all(zq[k].dtype == zu[k].dtype and torch.equal(zq[k], zu[k]) for k in zq)
    ergebnisse = []
    for weg, z in (("quelle", zq), ("uds7", zu)):
        modell = _modell_bauen(b.FAMILIE, z, konfiguration)
        fehlend, fremd = modell.load_state_dict({k: v.float() for k, v in _anpassen(z, modell.state_dict()).items()}, strict=False)
        modell = modell.float().eval()
        # gebundene Gewichte (etwa Whisper proj_out = Token-Einbettung) stehen nicht in der Datei, teilen aber Speicher mit einem
        # geladenen Tensor: nicht als fehlend werten
        geladen = {p.data_ptr() for n, p in modell.state_dict().items() if n not in fehlend}
        gebunden = {n for n, p in modell.state_dict().items() if n in fehlend and p.data_ptr() in geladen}
        t3 = time.perf_counter()
        y = _rechnen(b.FAMILIE, modell, seed, groesse, vorverarbeitung)
        ergebnisse.append({"weg": weg, "rechnen_s": round(time.perf_counter() - t3, 3), "y": y if isinstance(y, tuple) else (y,),
                           "fehlend": sorted(set(fehlend) - gebunden), "gebunden": sorted(gebunden), "fremd": sorted(fremd)})
        del modell
    ya, yb = ergebnisse[0]["y"], ergebnisse[1]["y"]
    bitgleich = len(ya) == len(yb) and all(bool(torch.equal(a, c)) for a, c in zip(ya, yb, strict=True))
    abstaende = [float((a - c).abs().max()) for a, c in zip(ya, yb, strict=False) if a.shape == c.shape]
    max_abs = max(abstaende) if len(abstaende) == len(ya) else None
    nicht_geladen = [k for k in ergebnisse[1]["fehlend"] if not k.endswith("position_ids")]
    return {"familie": b.FAMILIE, "weg": GEGENPROBE[b.FAMILIE], "seed": seed, "groesse": groesse, "faeden": faeden,
            "laden_quelle_s": round(t1 - t0, 3), "laden_quelle_materialisiert_s": round(t1b - t0, 3), "laden_uds7_s": round(t2 - t1c, 3),
            "faktor_laden_uds7_gegen_quelle_materialisiert": round((t1b - t0) / (t2 - t1c), 3) if t2 > t1c else None,
            "zustand_bitgleich": zustand_gleich, "tensoren": len(zu),
            "ausgabe_form": list(yb[0].shape) if len(yb) == 1 else [list(y.shape) for y in yb],
            "ausgabe_bitgleich": bitgleich, "max_abs": max_abs, "gebunden": ergebnisse[1]["gebunden"],
            "rechnen_s": {e["weg"]: e["rechnen_s"] for e in ergebnisse},
            "nicht_geladen": nicht_geladen, "unbenutzt": ergebnisse[1]["fremd"],
            "urteil": "PASS" if (bitgleich and zustand_gleich and not nicht_geladen) else "FAIL",
            "hinweis": ("Dateicache nicht geleert; load_file bildet die Datei nur ab (laden_quelle_s), materialisiert = jede Seite "
                        "einmal kopiert; UDS7 dekodiert (SHA-256 je Chunk und Mitglied in der Bibliothek); beide Wege nacheinander "
                        "im selben Prozess")}


__all__ = ["GEGENPROBE", "WHISPER_SIGNAL_S", "gegenprobe", "info", "namen", "whisper_signal", "zustand"]
