"""Konverter: BF16-Quelle (safetensors-Ordner oder GGUF) -> UDS7-Modell, bitgleich, mit Rundreise und Prüfakte.

 Also: keine Quantisierung, jeder Tensor bitgleich, je Tensor
SHA-256; die Experten je Schicht einzeln ladbar (Pager).

Ablauf von `konvertieren`: Quelle öffnen (nur lesen), Herkunft prüfen (SHA-256 je gebrauchter Datei, gegen die Prüfsummenliste
`<quelle>.pruefsummen.json`, wenn es sie gibt), Experten je Schicht nach der Regel der Bauart in `pager-schicht-<ii>.uds7`, alle
übrigen Tensoren in `tensoren-<nnn>.uds7`, Manifest und Begleitdateien in `modell.uds7` (zuletzt geschrieben: erst dann ist das
Modell vollständig), Rundreise jedes Tensors gegen die neu gelesene Quelle, native Prüfakte je Archiv, Beleg in `belege.uds7`. Das
Ziel darf nicht in der Quelle liegen; vorhandene Archive werden nie überschrieben.

Quantisierte GGUF (`quantisiert=True`): die Blöcke jedes Tensors gehen unverändert ins UDS7 (verlustfrei gegenüber der GGUF, nicht gegenüber BF16), die Experten je
Experte und Rolle (Zeilen von Experte j der Tensoren `ffn_*_exps`); entpackt wird erst im Lader (`uds7modell.quanten`). Tokenizer
und Chat-Vorlage liegen in der GGUF nur als Metadaten: `begleit_aus` übernimmt sie aus dem Herstellerordner, nachdem Vokabel,
Merges und Sondertoken gegen die GGUF-Metadaten geprüft sind (Ergebnis im Manifest unter `begleit_pruefung`).

Dateigrenze: keine Datei des Modells liegt über
`max_datei` (Vorgabe 2 GiB - 64 MiB, Asset-Grenze von GitHub Releases). Ein Tensor über der Teilgröße (`ablage.teil_rohbytes`) wird
in Byte-Bereiche geteilt, je Teil ein Archiv; Expertentensoren an Expertengrenzen. Das UDS7-Format ändert sich nicht. Nach dem
Schreiben wird jede Datei gegen die Grenze gezählt; eine Expertenablage je Schicht über der Teilgröße wird vorher abgelehnt (ihre
Teilung ist offen)."""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell import __version__, bauarten, nativ, quanten
from uds7modell import ablage as A
from uds7modell.fehler import Uds7ModellFehler
from uds7modell.quellen import PlanQuelle, TensorEintrag, oeffnen, text_konfiguration

SCHEMA_GEPRUEFT = "uds7modell.quelle_geprueft/1"
#: Tensoren, die ggml nur über get_rows liest (Eingangsschicht,
#: LLM_TENSOR_LAYER_INPUT), kommen je in ein eigenes Archiv; liegt ihre Quote gepackt über ROH_QUOTE_AB, werden sie roh und
#: zusammenhängend abgelegt (codec raw, ein Chunk), damit der ggml-Host sie aus der Datei abbilden kann statt sie zu kopieren
#: (Arbeitssatz nur für berührte Zeilen). Das Urteil steht je Tensor im Manifest unter „ablage“.
GET_ROWS_TENSOREN = ("token_embd.weight", "per_layer_token_embd.weight")
ROH_QUOTE_AB = 0.99
#: C2: Expertentensoren (`*_exps.weight`, GGUF mit
#: Experten als ganze Tensoren) kommen je in ein eigenes Archiv. Je Tensor wird gepackt (gchunk lesezeit) und die Lesezeit je
#: Fehlgriff (ein Experte, nur die überdeckenden Chunks, 1 Faden) gegen das Kopieren aus dem Datei-Abbild der Rohbytes gemessen; das
#: Urteil fällt nach rentabilitaet.abwaegen, Profil gchunk (Rand = Größengewinn % − Leseverlust %, Zeitgewicht 0, Lesegewicht 1).
#: Nicht rentabel: roh und zusammenhängend (codec raw) -- jeder Experte liegt dann an seiner Grenze (Versatz j·Bytes je Experte)
#: im Datei-Abbild, die Karte liest Fehlgriffe direkt daraus (Host Fassung 11, Bit 5). Gemessen 11.12.2026 an qwen4 Q4_K (C2.2):
#: gepackt +2,3 % kleiner, +214 % Lesezeit je Fehlgriff.
EXPERTEN_ENDUNG = "_exps.weight"
FEHLGRIFF_PROBEN = 32
FEHLGRIFF_WIEDERHOLUNGEN = 3
GEPRUEFT_MITGLIED = "geprueft.json"


def _jetzt() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def schicht_von(name: str) -> int | None:
    teile = name.split(".")
    for i, t in enumerate(teile[:-1]):
        if t in ("layers", "blk") and teile[i + 1].isdigit():
            return int(teile[i + 1])
    return None


# --- Herkunft ----------------------------------------------------------------------------------------------------------------------


def _liste_lesen(pfad: Path) -> dict[str, Any]:
    if pfad.stat().st_size > 16 << 20:
        raise Uds7ModellFehler(f"Prüfsummenliste {pfad.name} zu groß")
    try:
        liste = json.loads(pfad.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as f:
        raise Uds7ModellFehler(f"Prüfsummenliste {pfad.name} kein JSON: {f}") from None
    dateien = liste.get("dateien") if isinstance(liste, dict) else None
    if not isinstance(dateien, dict) or not dateien:
        raise Uds7ModellFehler(f"Prüfsummenliste {pfad.name} ohne Dateien")
    for n, e in dateien.items():
        if not isinstance(e, dict) or not isinstance(e.get("sha256"), str) or len(e["sha256"]) != 64 or type(e.get("bytes")) is not int:
            raise Uds7ModellFehler(f"Prüfsummenliste: {n} ohne Größe oder SHA-256")
    return liste


def _merker_lesen(pfad: Path | None, quelle: str) -> dict[str, Any]:
    if pfad is None or not pfad.is_file():
        return {}
    try:
        with nativ.Archiv(pfad) as a:
            m = json.loads(a.lesen(GEPRUEFT_MITGLIED).decode("utf-8"))
        return dict(m.get("dateien") or {}) if m.get("quelle") == quelle else {}
    except (ValueError, nativ.NativFehler):
        return {}


def herkunft_pruefen(quelle: Any, dateien: Iterable[str], *, pruefsummen: Path | str | None = None, repo: str | None = None,
                     revision: str | None = None, lizenz: str | None = None, merker: Path | str | None = None) -> dict[str, Any]:
    """SHA-256 und Größe je gebrauchter Quelldatei; mit Prüfsummenliste (Vorgabe `<quelle>.pruefsummen.json` daneben) gegen diese
    (Repo, Revision, Lizenz aus der Liste; widersprechende Angaben = Fehler), sonst gemessen. Lizenz aus Liste, Angabe oder Quelle
    (README-Kopf, GGUF `general.license`) -- ohne Lizenz keine Konvertierung. `merker` (UDS7): gehashte Dateien mit gleicher Größe
    und Änderungszeit werden nicht neu gelesen."""
    t0 = time.perf_counter()
    listen_pfad = Path(pruefsummen) if pruefsummen else quelle.pfad.with_name(quelle.pfad.name + ".pruefsummen.json")
    liste = _liste_lesen(listen_pfad) if listen_pfad.is_file() else None
    if pruefsummen and liste is None:
        raise Uds7ModellFehler(f"Prüfsummenliste fehlt: {listen_pfad}")
    if liste is not None:
        for feld, angabe in (("repo", repo), ("revision", revision), ("lizenz", lizenz)):
            if angabe is not None and liste.get(feld) != angabe:
                raise Uds7ModellFehler(f"Angabe {feld}={angabe!r} widerspricht der Prüfsummenliste ({liste.get(feld)!r})")
        repo, revision, lizenz = liste.get("repo"), liste.get("revision"), liste.get("lizenz")
    lizenz = lizenz or quelle.lizenz_hinweis()
    if not isinstance(lizenz, str) or not lizenz.strip():
        raise Uds7ModellFehler("Lizenz der Quelle unbekannt -- mit --lizenz angeben (an der Herstellerquelle geprüft)")
    merker_pfad = Path(merker) if merker else None
    gemerkt = _merker_lesen(merker_pfad, str(quelle.pfad))
    ergebnis: dict[str, Any] = {}
    gehasht = 0
    for name in sorted(set(dateien)):
        pfad = quelle.datei_pfad(name)
        if pfad.is_symlink() or not pfad.is_file():
            raise Uds7ModellFehler(f"{name}: fehlt oder ist keine gewöhnliche Datei")
        st = pfad.stat()
        soll = liste["dateien"].get(name) if liste is not None else None
        if liste is not None and soll is None:
            raise Uds7ModellFehler(f"{name}: nicht in der Prüfsummenliste")
        if soll is not None and st.st_size != soll["bytes"]:
            raise Uds7ModellFehler(f"{name}: {st.st_size} Bytes statt {soll['bytes']}")
        g = gemerkt.get(name)
        if g and g.get("bytes") == st.st_size and g.get("mtime_ns") == st.st_mtime_ns and (soll is None or g.get("sha256") == soll["sha256"]):
            ist = str(g["sha256"])
        else:
            ist = A.datei_sha256(pfad)
            gehasht += st.st_size
            gemerkt[name] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": ist}
            if merker_pfad is not None:
                merker_pfad.parent.mkdir(parents=True, exist_ok=True)
                nativ.packen({GEPRUEFT_MITGLIED: A.json_bytes({"schema": SCHEMA_GEPRUEFT, "quelle": str(quelle.pfad),
                                                                "dateien": gemerkt})}, merker_pfad, codec="zstd", stufe=3)
        if soll is not None and ist != soll["sha256"]:
            raise Uds7ModellFehler(f"{name}: SHA-256 {ist[:16]}… statt {soll['sha256'][:16]}… -- abgelehnt")
        ergebnis[name] = {"bytes": st.st_size, "sha256": ist}
    return {"repo": repo, "revision": revision, "lizenz": lizenz.strip(), "pruefsummen": str(listen_pfad) if liste else None,
            "liste_sha256": A.datei_sha256(listen_pfad) if liste else None, "geprueft_gegen_liste": liste is not None,
            "dateien": ergebnis, "gehasht_bytes": gehasht, "pruefen_s": round(time.perf_counter() - t0, 3)}


# --- Schreiben ---------------------------------------------------------------------------------------------------------------------


def _zaehlung(quelle: Any, namen: Sequence[str], experten: dict[int, dict[str, Any]], modul: Any = None) -> dict[str, Any]:
    """Parameter aus den Tensorformen gezählt (nie geschätzt): gesamt (alle abgelegten Tensoren), davon Experten; gerechnet
    (Tensoren, die die Bauart rechnet, mit allen Experten) und aktiv je Token (gerechnete übrige + top-k je Schicht). Bild- und
    MTP-Tensoren zählen nur zu `parameter` und `parameter_nur_abgelegt` (Kopfprobe 09.12.2026: sonst aktiv 4,75 statt 3,45 Mrd.)."""
    if modul is not None and hasattr(modul, "zaehlung") and namen:
        # Bauart mit eigener Zählung (qwen4exp: Experten als ganze Tensoren, PLE-Tabelle, nextn-Schicht)
        konf = quelle.konfiguration if quelle.art == "gguf" else text_konfiguration(quelle.konfiguration)
        return dict(modul.zaehlung(konf, {n: quelle.tensoren[n].form for n in namen}))
    rest = sum(math.prod(quelle.tensoren[n].form) for n in namen)
    je = {s: 3 * v["breite"] * v["d"] for s, v in experten.items()}
    exp = sum(je[s] * v["n"] for s, v in experten.items())
    aus: dict[str, Any] = {"parameter": int(rest + exp), "parameter_experten": int(exp), "quelle": "Tensorformen der Quelle"}
    if modul is not None and hasattr(modul, "gerechnet") and namen:
        rechnet = sum(math.prod(quelle.tensoren[n].form) for n in modul.gerechnet(list(namen)))
        aus["parameter_gerechnet"] = int(rechnet + exp)
        aus["parameter_nur_abgelegt"] = int(rest - rechnet)
    else:
        rechnet = rest
    k = text_konfiguration(quelle.konfiguration).get("num_experts_per_tok")
    if k is None and quelle.art == "gguf":
        k = quelle.konfiguration.get(f"{quelle.familie}.expert_used_count")
    if not experten and modul is not None and getattr(modul, "DICHT", False):
        # dichte Bauart (qwen35): aktiv je Token = alles Gerechnete; MTP-Schicht und Bildteil nicht
        aus["parameter_aktiv"] = int(rechnet)
        aus["aktiv_regel"] = "dicht: alle gerechneten Tensoren" + ("; Bild- und MTP-Teil nicht" if rechnet != rest else "")
    if experten and isinstance(k, int):
        aus["parameter_aktiv"] = int(rechnet + sum(je[s] * k for s in experten))
        aus["aktiv_regel"] = (f"gerechnete Tensoren außer Experten + {k} Experten je Schicht (num_experts_per_tok); "
                              "Bild- und MTP-Teil nicht" if rechnet != rest else
                              f"alle Tensoren außer Experten + {k} Experten je Schicht (num_experts_per_tok)")
    return aus


REGEL_ROLLEN = ("gate_up", "gate", "up", "down")


def _experten_schreiben_gguf(quelle: Any, s: int, regel: dict[str, Any], ziel: Path) -> dict[str, Any]:
    """GGUF mit getrennten Rollen: je Experte j die Zeilen von j in den Tensoren `gate`, `up`, `down`, als Rohbytes (Blöcke
    unverändert; BF16 als uint16-Bitmuster). Index mit dtype und Bytes je Rolle."""
    t0 = time.perf_counter()
    b, n, d = int(regel["breite"]), int(regel["n"]), int(regel["d"])
    roh = {r: quelle.roh(regel[r]).reshape(n, -1) for r in A.ROLLEN}
    dtypes = [quelle.tensoren[regel[r]].dtype for r in A.ROLLEN]
    quelltensoren = {r: {"name": regel[r], "datei": quelle.tensoren[regel[r]].datei, "form": list(quelle.tensoren[regel[r]].form),
                         "dtype": quelle.tensoren[regel[r]].dtype, "sha256": A.sha(np.ascontiguousarray(roh[r]).reshape(-1))}
                     for r in A.ROLLEN}
    dateien: dict[str, Any] = {}
    summen = []
    for j in range(n):
        teile = [roh[r][j] for r in A.ROLLEN]
        summen.append([A.sha(t_) for t_ in teile])
        for rolle, t_ in zip(A.ROLLEN, teile, strict=True):
            dateien[A.experten_mitglied(j, rolle)] = t_            # Sicht ins Speicherabbild, keine Kopie
    formen = [[b, d], [b, d], [d, b]]
    index = {"schema": A.SCHEMA_EXPERTEN, "schicht": int(s), "n": n, "formen": formen, "rollen": list(A.ROLLEN), "dtypes": dtypes,
             "bytes": [int(roh[r].shape[1]) for r in A.ROLLEN], "zerlegung": bauarten.qwen35moe.GGUF_ZERLEGUNG,
             "quelltensoren": quelltensoren, "sha256": summen}
    dateien[A.EXPERTEN_INDEX] = A.json_bytes(index)
    t_lesen = time.perf_counter() - t0
    t1 = time.perf_counter()
    pfad = ziel / A.experten_archiv(s)
    groesse = nativ.packen(dateien, pfad)
    t_pack = time.perf_counter() - t1
    roh_bytes = sum(v.nbytes for k, v in dateien.items() if k != A.EXPERTEN_INDEX)
    del dateien, roh
    return {"archiv": pfad.name, "bytes": groesse, "sha256": A.datei_sha256(pfad), "n": n, "formen": formen, "dtypes": dtypes,
            "quelltensoren": quelltensoren, "roh_bytes": roh_bytes, "quote": round(groesse / max(1, roh_bytes), 4),
            "lesen_s": round(t_lesen, 3), "packen_s": round(t_pack, 3)}


def _experten_schreiben(quelle: Any, s: int, regel: dict[str, Any], ziel: Path) -> dict[str, Any]:
    if "gate_up" not in regel:
        return _experten_schreiben_gguf(quelle, s, regel, ziel)
    t0 = time.perf_counter()
    gu, dn = quelle.bits(regel["gate_up"]), quelle.bits(regel["down"])
    b, n = int(regel["breite"]), int(regel["n"])
    quelltensoren = {rolle: {"name": regel[rolle], "datei": quelle.tensoren[regel[rolle]].datei,
                             "form": list(quelle.tensoren[regel[rolle]].form), "sha256": A.sha(np.ascontiguousarray(a).view(np.uint8))}
                     for rolle, a in (("gate_up", gu), ("down", dn))}
    dateien: dict[str, Any] = {}
    summen, karte = [], []
    for j in range(n):
        teile = [np.ascontiguousarray(gu[j, :b]), np.ascontiguousarray(gu[j, b:]), np.ascontiguousarray(dn[j])]
        summen.append([A.sha(t.view(np.uint8)) for t in teile])
        karte.append(np.concatenate([nativ.pruefsummen(t) for t in teile]).reshape(-1).tolist())
        for rolle, t in zip(A.ROLLEN, teile, strict=True):
            dateien[A.experten_mitglied(j, rolle)] = t          # Sicht ins Speicherabbild, keine Kopie
    formen = [[b, int(regel["d"])], [b, int(regel["d"])], [int(regel["d"]), b]]
    index = {"schema": A.SCHEMA_EXPERTEN, "schicht": int(s), "n": n, "formen": formen, "rollen": list(A.ROLLEN),
             "zerlegung": bauarten.qwen35moe.ZERLEGUNG, "quelltensoren": quelltensoren, "sha256": summen, "karte": karte}
    dateien[A.EXPERTEN_INDEX] = A.json_bytes(index)
    t_lesen = time.perf_counter() - t0
    t1 = time.perf_counter()
    pfad = ziel / A.experten_archiv(s)
    groesse = nativ.packen(dateien, pfad)
    t_pack = time.perf_counter() - t1
    roh = sum(v.nbytes for k, v in dateien.items() if k != A.EXPERTEN_INDEX)
    del dateien, gu, dn
    return {"archiv": pfad.name, "bytes": groesse, "sha256": A.datei_sha256(pfad), "n": n, "formen": formen,
            "quelltensoren": quelltensoren, "roh_bytes": roh, "quote": round(groesse / max(1, roh), 4), "lesen_s": round(t_lesen, 3),
            "packen_s": round(t_pack, 3)}


def _gruppen(quelle: Any, namen: Sequence[str], budget: int = A.GRUPPE) -> list[list[str]]:
    gruppen: list[list[str]] = [[]]
    summe = 0
    for n in namen:
        b = quelle.tensoren[n].bytes
        if gruppen[-1] and summe + b > budget:
            gruppen.append([])
            summe = 0
        gruppen[-1].append(n)
        summe += b
    return [g for g in gruppen if g]


def ablage_urteil(bytes_roh: int, bytes_gepackt: int, *, get_rows: bool) -> dict[str, Any]:
    """Urteil der Ablage eines Tensors: roh und zusammenhängend nur für get_rows-Tensoren mit Quote über ROH_QUOTE_AB."""
    quote = round(bytes_gepackt / max(1, bytes_roh), 4)
    roh = bool(get_rows and quote > ROH_QUOTE_AB)
    return {"art": "roh_zusammenhaengend" if roh else "gepackt", "quote_gepackt": quote, "bytes_gepackt": int(bytes_gepackt),
            "regel": f"get_rows-Tensor, roh bei Quote > {ROH_QUOTE_AB}" if get_rows else "übrige Tensoren gepackt"}


def ist_expertentensor(name: str) -> bool:
    return name.startswith("blk.") and name.endswith(EXPERTEN_ENDUNG)


def gchunk_urteil(gewinn_pct: float, leseverlust_pct: float) -> dict[str, Any]:
    """rentabilitaet.abwaegen(G, None, L, zeit_gewicht=0, lese_gewicht=1) -- Profil gchunk; hier nachgebildet, weil das Modul ohne den Kern läuft (Gleichheit im Test)."""
    rand = round(float(gewinn_pct) - float(leseverlust_pct), 3)
    return {"rentabel": rand > 0, "rand_pp": rand, "gleichstand_pp": 0.0, "gleichstand": False, "leseverlust_pct": leseverlust_pct,
            "entschieden_durch": "groesse_lesezeit"}


def fehlgriff_zeiten(archiv: Path, mitglied: str, roh: np.ndarray, n_experten: int, *, proben: int = FEHLGRIFF_PROBEN,
                     wiederholungen: int = FEHLGRIFF_WIEDERHOLUNGEN) -> dict[str, Any]:
    """Sekunden je Fehlgriff (ein Experte), Median über `wiederholungen` Durchläufe mit `proben` Experten (fester Seed, 1 Faden):
    gepackt aus `archiv` (nur die überdeckenden Chunks) und roh als Kopie aus dem Abbild `roh`. Prüft die gelesenen Bytes."""
    flach = roh.reshape(-1).view(np.uint8)
    eb = flach.nbytes // n_experten
    wahl = np.random.default_rng(1175).choice(n_experten, size=min(proben, n_experten), replace=False).tolist()
    ziel = np.empty(eb, dtype=np.uint8)
    chunks = []
    with nativ.Archiv(archiv) as a:
        puffer = np.empty(eb + 2 * (4 << 20), dtype=np.uint8)
        for j in wahl[:2]:
            a.bereich_lesen_in(mitglied, j * eb, ziel, puffer)
            if not np.array_equal(ziel, flach[j * eb:(j + 1) * eb]):
                raise Uds7ModellFehler(f"{mitglied}: Experte {j} gepackt nicht bitgleich")
        gepackt, roh_s = [], []
        for _ in range(wiederholungen):
            t = time.perf_counter()
            for j in wahl:
                chunks.append(a.bereich_lesen_in(mitglied, j * eb, ziel, puffer))
            gepackt.append((time.perf_counter() - t) / len(wahl))
            t = time.perf_counter()
            for j in wahl:
                np.copyto(ziel, flach[j * eb:(j + 1) * eb])
            roh_s.append((time.perf_counter() - t) / len(wahl))
    return {"gepackt_s": sorted(gepackt)[len(gepackt) // 2], "roh_s": sorted(roh_s)[len(roh_s) // 2], "proben": len(wahl),
            "wiederholungen": wiederholungen, "chunks_je_fehlgriff": round(sum(chunks) / max(1, len(chunks)), 3), "experte_bytes": eb}


def experten_ablage_urteil(bytes_roh: int, bytes_gepackt: int, zeiten: dict[str, Any], n_experten: int) -> dict[str, Any]:
    """Urteil der Ablage eines Expertentensors nach Profil gchunk: gepackt nur, wenn der Größengewinn den Leseverlust je Fehlgriff
    übersteigt, sonst roh und zusammenhängend."""
    gewinn = round(100.0 * (1.0 - bytes_gepackt / max(1, bytes_roh)), 3)
    verlust = round(100.0 * (zeiten["gepackt_s"] / max(1e-12, zeiten["roh_s"]) - 1.0), 1)
    u = gchunk_urteil(gewinn, verlust)
    return {"art": "gepackt" if u["rentabel"] else "roh_zusammenhaengend", "quote_gepackt": round(bytes_gepackt / max(1, bytes_roh), 4),
            "bytes_gepackt": int(bytes_gepackt), "experten": int(n_experten), "experte_bytes": int(bytes_roh // max(1, n_experten)),
            "gewinn_pct": gewinn, "leseverlust_pct": verlust, "urteil": u, "fehlgriff": {k: (round(v, 9) if isinstance(v, float) else v)
                                                                                       for k, v in zeiten.items()},
            "regel": "Expertentensor: gchunk-Urteil (rentabilitaet.abwaegen, Zeitgewicht 0, Lesegewicht 1), nicht rentabel = roh"}


def teil_bereiche(bytes_gesamt: int, teil: int, *, einheit: int = 1, ausrichtung: int = 1) -> list[tuple[int, int]]:
    """(Versatz, Bytes) der Teile eines Tensors mit `bytes_gesamt` Rohbytes zu höchstens `teil` Bytes; jeder Teil außer dem letzten
    ist ein Vielfaches von `einheit` (Bytes eines Experten), damit kein Experte über zwei Archive liegt, und wenn das in die
    Teilgröße passt auch von `ausrichtung` (Host-Abbild über Teile); sonst nur von `einheit`."""
    schritt_einheit = int(einheit) * int(ausrichtung) // math.gcd(int(einheit), int(ausrichtung))
    if schritt_einheit > int(teil):
        schritt_einheit = int(einheit)
    schritt = int(teil) // schritt_einheit * schritt_einheit
    if schritt <= 0:
        raise Uds7ModellFehler(f"Teilgröße {teil} B kleiner als eine Einheit von {einheit} B (ein Experte) -- Grenze größer wählen")
    return [(v, min(schritt, int(bytes_gesamt) - v)) for v in range(0, int(bytes_gesamt), schritt)]


#: Versuche der Ausrichtung je Teil (Füllgrößen in 64-KiB-Schritten)
AUSRICHTUNG_VERSUCHE = 8

#: Höchste Rohbytes eines roh (codec raw) abgelegten Mitglieds: das Stück des Hosts (uds7_ggml.cpp Modell::STUECK, 256 MiB). Der
#: Schreiber legt ein rohes Mitglied als einen Chunk ab; darüber las der Host nur über den Rückfallpuffer (23.12.2026: Inkling-2-Mini
#: Expertentensoren 382 MB, Gemma4 token_embd 825 MB). Größere rohe Tensoren gehen in Teile zu höchstens ROH_STUECK.
ROH_STUECK = 256 << 20


def roh_ausgerichtet_packen(pfad: Path, mitglied: str, daten: np.ndarray, ausrichtung: int = A.AUSRICHTUNG,
                            max_datei: int | None = None) -> tuple[int, dict[str, Any]]:
    """Ein roher Teil (codec raw) so, dass seine Daten in der Datei an einem Vielfachen von `ausrichtung` beginnen: Füllmitglied
    FUELL_VOR (Nullen). Die Reihenfolge der Mitglieder bestimmt der Schreiber (gemessen 11.12.2026: abhängig von Inhalt und
    Füllgröße, nicht vom Namen); deshalb wird die Lage gemessen und die Füllgröße in Schritten von `ausrichtung` variiert (dieselbe
    Restklasse), höchstens AUSRICHTUNG_VERSUCHE Mal und nur, solange die Datei unter `max_datei` bleibt. Gelingt es nicht, liegt der
    Teil roh ohne Ausrichtung (`ausgerichtet` False: der Host kopiert ihn). Das UDS7-Format bleibt unverändert.
    Rückgabe: Dateigröße und Lage (Versatz der Daten, Füllbytes, ausgerichtet, Versuche)."""
    g = int(ausrichtung)
    rest = 0          # nötige Füllgröße modulo g (aus der ersten Messung)
    versuche = 0
    for k in range(AUSRICHTUNG_VERSUCHE + 1):
        vor = 0 if k == 0 else rest + (k - 1) * g
        if k and max_datei is not None and int(daten.nbytes) + vor + 2 * g > int(max_datei):
            break
        mitglieder: dict[str, Any] = {}
        if vor:
            mitglieder[A.FUELL_VOR] = np.zeros(vor, dtype=np.uint8)
        mitglieder[mitglied] = daten
        pfad.unlink(missing_ok=True)
        groesse = nativ.packen(mitglieder, pfad, codec="raw")
        versuche += 1
        with nativ.Archiv(pfad) as a:
            lage = a.lage(mitglied)
        start = lage[0][2] if lage else 0
        zusammen = all(x[3] == 0 and x[0] == x[1] for x in lage) and all(
            lage[i][2] == lage[i - 1][2] + lage[i - 1][1] for i in range(1, len(lage)))
        if not zusammen:
            raise Uds7ModellFehler(f"{pfad.name}: {mitglied} liegt nicht roh und zusammenhängend (codec raw)")
        if start % g == 0:
            return groesse, {"datei_versatz": int(start), "fuell_vor": vor, "ausgerichtet": True, "versuche": versuche}
        if k == 0:
            rest = (-start) % g
    # ohne Ausrichtung: ohne Füllmitglied neu schreiben (wie der erste Versuch)
    pfad.unlink(missing_ok=True)
    groesse = nativ.packen({mitglied: daten}, pfad, codec="raw")
    with nativ.Archiv(pfad) as a:
        start = a.lage(mitglied)[0][2]
    return groesse, {"datei_versatz": int(start), "fuell_vor": 0, "ausgerichtet": False, "versuche": versuche}


def _geteilt_schreiben(quelle: Any, n: str, ziel: Path, herkunft: dict[str, Any], teil: int, nr0: int,
                       fortschritt: Callable[[dict[str, Any]], None] | None, max_datei: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ein Tensor über der Teilgröße: je Byte-Bereich ein Archiv `tensoren-<nnn>.uds7` (ab Nummer `nr0`) mit dem Mitglied
    `t/<name>.teil-<kkk>`. Ablage-Urteil wie beim ungeteilten Tensor über die Summe aller Teile (Expertentensor: Fehlgriffe am ersten
    Teil); roh = jeder Teil roh und zusammenhängend in seinem Archiv."""
    e: TensorEintrag = quelle.tensoren[n]
    t0 = time.perf_counter()
    roh = np.ascontiguousarray(quelle.roh(n)).reshape(-1).view(np.uint8)
    if roh.nbytes != e.bytes:
        raise Uds7ModellFehler(f"{n}: {roh.nbytes} statt {e.bytes} Bytes")
    exps = ist_expertentensor(n)
    n_exp = int(e.form[0]) if exps else 0
    if exps and (n_exp <= 0 or e.bytes % n_exp):
        raise Uds7ModellFehler(f"{n}: {e.bytes} Bytes nicht in {n_exp} Experten teilbar")
    bereiche = teil_bereiche(e.bytes, teil, einheit=e.bytes // n_exp if exps else 1, ausrichtung=A.AUSRICHTUNG)
    t_lesen = time.perf_counter() - t0
    teile_: list[dict[str, Any]] = []
    archive: dict[str, Any] = {}
    for k, (von, laenge) in enumerate(bereiche):
        name = f"tensoren-{nr0 + k:03d}.uds7"
        mitglied = A.teil_mitglied(n, k)
        stueck = roh[von:von + laenge]
        t1 = time.perf_counter()
        groesse = nativ.packen({mitglied: stueck}, ziel / name)
        archive[name] = {"bytes": groesse, "tensoren": 1, "roh_bytes": laenge, "packen_s": round(time.perf_counter() - t1, 3),
                         "lesen_s": round(t_lesen / len(bereiche), 3), "teil": {"tensor": n, "nr": k, "von": len(bereiche)}}
        teile_.append({"archiv": name, "mitglied": mitglied, "versatz": von, "bytes": laenge, "sha256": A.sha(stueck)})
    gepackt = sum(int(a["bytes"]) for a in archive.values())
    ablage = None
    if n in GET_ROWS_TENSOREN:
        ablage = ablage_urteil(e.bytes, gepackt, get_rows=True)
    elif exps:
        eb = e.bytes // n_exp
        ablage = experten_ablage_urteil(e.bytes, gepackt, fehlgriff_zeiten(ziel / teile_[0]["archiv"], teile_[0]["mitglied"],
                                                                           roh[:teile_[0]["bytes"]], teile_[0]["bytes"] // eb), n_exp)
    if ablage is not None and ablage["art"] == "roh_zusammenhaengend" and max(t["bytes"] for t in teile_) > ROH_STUECK:
        # roh, aber Teile über dem Stück des Hosts: neu in Teile zu höchstens ROH_STUECK (Urteil neu über diese Teile)
        for tl in teile_:
            (ziel / tl["archiv"]).unlink()
        del roh
        return _geteilt_schreiben(quelle, n, ziel, herkunft, min(int(teil), ROH_STUECK), nr0, fortschritt, max_datei)
    if ablage is not None:
        ablage["packen_gepackt_s"] = round(sum(float(a["packen_s"]) for a in archive.values()), 3)
        if ablage["art"] == "roh_zusammenhaengend":
            t2 = time.perf_counter()
            for tl in teile_:
                (ziel / tl["archiv"]).unlink()
                groesse_roh, lage = roh_ausgerichtet_packen(ziel / tl["archiv"], tl["mitglied"],
                                                            roh[tl["versatz"]:tl["versatz"] + tl["bytes"]], max_datei=max_datei)
                archive[tl["archiv"]]["bytes"] = groesse_roh
                archive[tl["archiv"]]["ablage"] = ablage["art"]
                archive[tl["archiv"]]["ausrichtung"] = lage
                tl["datei_versatz"] = lage["datei_versatz"]
            # Host Fassung 16 bildet die Teile nur dann nacheinander ab, wenn jeder außer dem letzten ein Vielfaches der Ausrichtung ist
            ablage["ausgerichtet"] = all(t["bytes"] % A.AUSRICHTUNG == 0 for t in teile_[:-1]) and all(
                archive[t["archiv"]]["ausrichtung"]["ausgerichtet"] for t in teile_)
            ablage["packen_roh_s"] = round(time.perf_counter() - t2, 3)
            ablage["bytes_archiv_roh"] = int(sum(int(archive[tl["archiv"]]["bytes"]) for tl in teile_))
    for name, a in archive.items():
        a["sha256"] = A.datei_sha256(ziel / name)
        a["quote"] = round(int(a["bytes"]) / max(1, int(a["roh_bytes"])), 4)
        if fortschritt is not None:
            fortschritt({"schritt": "tensoren", "archiv": name, **{k: a[k] for k in ("bytes", "quote", "packen_s")}})
    eintrag = {"name": n, "dtype": e.dtype, "form": list(e.form), "bytes": e.bytes, "sha256": A.sha(roh), "teile": teile_,
               "quelle": {"datei": e.datei, "datei_sha256": herkunft["dateien"][e.datei]["sha256"]}}
    if ablage is not None:
        eintrag["ablage"] = ablage
    del roh
    return eintrag, archive


def _tensoren_schreiben(quelle: Any, namen: Sequence[str], ziel: Path, herkunft: dict[str, Any],
                        fortschritt: Callable[[dict[str, Any]], None] | None,
                        max_datei: int = A.MAX_DATEI_VORGABE) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    eintraege: list[dict[str, Any]] = []
    archive: dict[str, Any] = {}
    teil = A.teil_rohbytes(max_datei)
    geteilt = [n for n in namen if quelle.tensoren[n].bytes > teil]
    einzeln = [n for n in namen if (n in GET_ROWS_TENSOREN or ist_expertentensor(n)) and n not in geteilt]
    gruppen = _gruppen(quelle, [n for n in namen if n not in einzeln and n not in geteilt], min(A.GRUPPE, teil)) + [[n] for n in einzeln]
    nachteilen: list[str] = []
    for nr, gruppe in enumerate(gruppen):
        name = f"tensoren-{nr:03d}.uds7"
        t0 = time.perf_counter()
        dateien: dict[str, Any] = {}
        for n in gruppe:
            e: TensorEintrag = quelle.tensoren[n]
            roh = np.ascontiguousarray(quelle.roh(n))
            if roh.nbytes != e.bytes:
                raise Uds7ModellFehler(f"{n}: {roh.nbytes} statt {e.bytes} Bytes")
            mitglied = A.TENSOR_PRAEFIX + n
            dateien[mitglied] = roh
            eintraege.append({"name": n, "dtype": e.dtype, "form": list(e.form), "bytes": e.bytes, "sha256": A.sha(roh),
                              "archiv": name, "mitglied": mitglied, "quelle": {"datei": e.datei,
                                                                             "datei_sha256": herkunft["dateien"][e.datei]["sha256"]}})
        t_lesen = time.perf_counter() - t0
        t1 = time.perf_counter()
        groesse = nativ.packen(dateien, ziel / name)
        roh_bytes = sum(v.nbytes for v in dateien.values())
        packen_s = time.perf_counter() - t1
        ablage = None
        if len(gruppe) == 1 and (gruppe[0] in GET_ROWS_TENSOREN or ist_expertentensor(gruppe[0])):
            if gruppe[0] in GET_ROWS_TENSOREN:
                ablage = ablage_urteil(roh_bytes, groesse, get_rows=True)
            else:
                n_exp = int(quelle.tensoren[gruppe[0]].form[0])
                if n_exp <= 0 or roh_bytes % n_exp:
                    raise Uds7ModellFehler(f"{gruppe[0]}: {roh_bytes} Bytes nicht in {n_exp} Experten teilbar")
                roh_t = dateien[A.TENSOR_PRAEFIX + gruppe[0]]
                ablage = experten_ablage_urteil(roh_bytes, groesse, fehlgriff_zeiten(ziel / name, A.TENSOR_PRAEFIX + gruppe[0],
                                                                                      roh_t, n_exp), n_exp)
            ablage["packen_gepackt_s"] = round(packen_s, 3)
            if ablage["art"] == "roh_zusammenhaengend" and roh_bytes > ROH_STUECK:
                # roh über dem Stück des Hosts: kein einzelner roher Chunk, sondern Teile zu höchstens ROH_STUECK (unten)
                (ziel / name).unlink()
                eintraege.pop()
                nachteilen.append(gruppe[0])
                del dateien
                continue
            if ablage["art"] == "roh_zusammenhaengend":
                t2 = time.perf_counter()
                (ziel / name).unlink()
                groesse = nativ.packen(dateien, ziel / name, codec="raw")
                ablage["packen_roh_s"] = round(time.perf_counter() - t2, 3)
                ablage["bytes_archiv_roh"] = int(groesse)
            eintraege[-1]["ablage"] = ablage
        archives = {"bytes": groesse, "sha256": A.datei_sha256(ziel / name), "tensoren": len(gruppe), "roh_bytes": roh_bytes,
                    "quote": round(groesse / max(1, roh_bytes), 4), "lesen_s": round(t_lesen, 3),
                    "packen_s": round(time.perf_counter() - t1, 3), **({"ablage": ablage["art"]} if ablage else {})}
        archive[name] = archives
        del dateien
        if fortschritt is not None:
            fortschritt({"schritt": "tensoren", "archiv": name, **{k: archives[k] for k in ("bytes", "quote", "packen_s")}})
    nr = len(gruppen)
    for n, t in [(n, teil) for n in geteilt] + [(n, min(teil, ROH_STUECK)) for n in nachteilen]:
        eintrag, neu = _geteilt_schreiben(quelle, n, ziel, herkunft, t, nr, fortschritt, max_datei)
        eintraege.append(eintrag)
        archive.update(neu)
        nr += len(neu)
    return eintraege, archive


def _experten_roh_bytes(quelle: Any, regel: dict[str, Any]) -> int:
    return int(sum(quelle.tensoren[regel[r]].bytes for r in REGEL_ROLLEN if r in regel))


def dateien_zaehlen(ordner: Path, max_datei: int) -> dict[str, Any]:
    """Jede Datei des Modellordners gegen die Grenze: größte Datei, Zahl der Dateien, alle darüber."""
    groessen = {p.name: p.stat().st_size for p in sorted(Path(ordner).iterdir()) if p.is_file()}
    ueber = sorted(n for n, b in groessen.items() if b > max_datei)
    groesste = max(groessen.items(), key=lambda kv: kv[1]) if groessen else ("", 0)
    return {"grenze": int(max_datei), "dateien": len(groessen), "groesste_datei": groesste[0], "groesste_bytes": int(groesste[1]),
            "ueber_grenze": ueber, "eingehalten": not ueber}


def konvertieren(quelle_pfad: Path | str, ziel: Path | str, *, name: str | None = None, lizenz: str | None = None,
                 repo: str | None = None, revision: str | None = None, pruefsummen: Path | str | None = None,
                 schichten: Sequence[int] | None = None, pruefakte: bool = True, merker: Path | str | None = None,
                 faeden: int | None = None, fortschritt: Callable[[dict[str, Any]], None] | None = None, quantisiert: bool = False,
                 begleit_aus: Path | str | None = None, max_datei: int | None = None,
                 mtp_basis: Path | str | None = None) -> dict[str, Any]:
    """BF16-Quelle -> UDS7-Modell in `ziel` (Ordner; vorhandene Archive: Fehler). `schichten`: nur diese Schichten (Ausschnitt zur
    Probe ohne Einbettung und Kopf; das Manifest trägt `teil`, der Lader lehnt ab). `faeden`: Fäden der nativen Packer
    (Umgebung UDISCO_UDS7_FAEDEN für die Dauer des Aufrufs; None = Vorgabe der Bibliothek). Rückgabe: der Beleg (auch in
    `belege.uds7`). `quantisiert`: GGUF-Blöcke unverändert übernehmen (sonst nur BF16/F16/F32-Quellen); `begleit_aus`: Tokenizer und
    Vorlage einer GGUF-Quelle aus diesem Herstellerordner (gegen die GGUF-Metadaten geprüft). `max_datei`: Grenze je Datei in Bytes
    (None = 2 GiB - 64 MiB, mindestens 1 MiB); größere Tensoren werden in Teilarchive geteilt."""
    max_datei = A.max_datei_pruefen(max_datei)
    vorher = os.environ.get("UDISCO_UDS7_FAEDEN")
    if faeden:
        os.environ["UDISCO_UDS7_FAEDEN"] = str(int(faeden))
    try:
        return _konvertieren(quelle_pfad, ziel, name=name, lizenz=lizenz, repo=repo, revision=revision, pruefsummen=pruefsummen,
                             schichten=schichten, pruefakte=pruefakte, merker=merker, fortschritt=fortschritt, quantisiert=quantisiert,
                             begleit_aus=begleit_aus, max_datei=max_datei, mtp_basis=mtp_basis)
    finally:
        if faeden:
            if vorher is None:
                os.environ.pop("UDISCO_UDS7_FAEDEN", None)
            else:
                os.environ["UDISCO_UDS7_FAEDEN"] = vorher


def _konvertieren(quelle_pfad: Path | str, ziel: Path | str, *, name: str | None, lizenz: str | None, repo: str | None,
                  revision: str | None, pruefsummen: Path | str | None, schichten: Sequence[int] | None, pruefakte: bool,
                  merker: Path | str | None, fortschritt: Callable[[dict[str, Any]], None] | None, quantisiert: bool = False,
                  begleit_aus: Path | str | None = None, max_datei: int = A.MAX_DATEI_VORGABE,
                  mtp_basis: Path | str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    nativ.bibliothek()
    if mtp_basis is not None:
        from uds7modell.quellen import GgufQuelle
        if schichten is not None or begleit_aus is not None:
            raise Uds7ModellFehler("MTP: nur vollständiger Zusatz ohne Begleitersatz")
        quelle = GgufQuelle(quelle_pfad, quantisiert=quantisiert, mtp_basis=mtp_basis)
    else:
        quelle = oeffnen(quelle_pfad, quantisiert=quantisiert)
    try:
        return _aus_quelle(quelle, Path(ziel), t0=t0, name=name, lizenz=lizenz, repo=repo, revision=revision, pruefsummen=pruefsummen,
                           schichten=schichten, pruefakte=pruefakte, merker=merker, fortschritt=fortschritt, begleit_aus=begleit_aus,
                           max_datei=max_datei)
    finally:
        quelle.close()


def aus_plan(kopf: Path | str, plan: Path | str, ziel: Path | str, *, lizenz: str, name: str | None = None,
             begleit: dict[str, bytes] | None = None, schichten: Sequence[int] | None = None, experten_als_tensoren: bool = True,
             pruefakte: bool = True, faeden: int | None = None, fortschritt: Callable[[dict[str, Any]], None] | None = None,
             max_datei: int | None = None) -> dict[str, Any]:
    """UDS7-Modell aus GGUF-Kopf und Host-Plan (`quellen.PlanQuelle`; etwa eine eigene Q-Fassung). Die Tensoren gehen bitgleich über
    (Rundreise gegen die Planquelle); `experten_als_tensoren` (Vorgabe) legt jeden Expertentensor als Ganzes ab, damit der Rechenweg
    ggml ihn als Abbild bzw. Ring nehmen kann. `begleit`: Tokenizer (`quellen.TOKENIZER_BEGLEIT`) und weitere Begleitdateien."""
    max_datei = A.max_datei_pruefen(max_datei)
    vorher = os.environ.get("UDISCO_UDS7_FAEDEN")
    if faeden:
        os.environ["UDISCO_UDS7_FAEDEN"] = str(int(faeden))
    t0 = time.perf_counter()
    nativ.bibliothek()
    quelle = PlanQuelle(kopf, plan, begleit=begleit)
    try:
        return _aus_quelle(quelle, Path(ziel), t0=t0, name=name, lizenz=lizenz, repo=None, revision=None, pruefsummen=None,
                           schichten=schichten, pruefakte=pruefakte, merker=None, fortschritt=fortschritt, max_datei=max_datei,
                           experten_als_tensoren=experten_als_tensoren)
    finally:
        quelle.close()
        if faeden:
            if vorher is None:
                os.environ.pop("UDISCO_UDS7_FAEDEN", None)
            else:
                os.environ["UDISCO_UDS7_FAEDEN"] = vorher


#: Begleitdateien, die `begleit_aus` für eine GGUF-Quelle übernimmt (Tokenizer, Vorlage, Erzeugungsvorgaben, Lizenztext)
BEGLEIT_FUER_GGUF = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "LICENSE")


def begleit_pruefen(quelle: Any, ordner: Path | str) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Begleitdateien aus dem Herstellerordner für eine GGUF-Quelle: Vokabel (Reihenfolge), Merges und Sondertoken von tokenizer.json
    müssen den GGUF-Metadaten gleichen, sonst Fehler; die Chat-Vorlage wird verglichen und das Ergebnis vermerkt."""
    ordner = Path(ordner)
    md = quelle.metadaten
    roh = {n: (ordner / n).read_bytes() for n in BEGLEIT_FUER_GGUF if (ordner / n).is_file() and not (ordner / n).is_symlink()}
    if "tokenizer.json" not in roh:
        raise Uds7ModellFehler(f"{ordner}: tokenizer.json fehlt")
    tj = json.loads(roh["tokenizer.json"].decode("utf-8"))
    tokens = md.get("tokenizer.ggml.tokens") or []
    vokabel = (tj.get("model") or {}).get("vocab") or {}
    zusatz = {int(e["id"]): e["content"] for e in tj.get("added_tokens") or []}
    nach_id = {int(i): s for s, i in vokabel.items()} | zusatz
    fehlt = [i for i in range(len(tokens)) if i in nach_id and nach_id[i] != tokens[i]]
    nur_gguf = [i for i in range(len(tokens)) if i not in nach_id]
    if fehlt or any(i >= len(tokens) for i in nach_id):
        raise Uds7ModellFehler(f"tokenizer.json: Vokabel weicht von der GGUF ab (erste Stelle {(fehlt or [len(tokens)])[0]})")
    merges = [m if isinstance(m, str) else " ".join(m) for m in (tj.get("model") or {}).get("merges") or []]
    if merges != list(md.get("tokenizer.ggml.merges") or []):
        raise Uds7ModellFehler("tokenizer.json: Merges weichen von der GGUF ab")
    vorlage_gguf = md.get("tokenizer.chat_template")
    vorlage = roh.get("chat_template.jinja", b"").decode("utf-8") or None
    pruefung = {"ordner": str(ordner), "dateien": {n: A.sha(b) for n, b in roh.items()}, "vokabel": len(tokens),
                "vokabel_gleich": True, "nur_in_gguf": len(nur_gguf), "nur_in_gguf_beispiel": [tokens[i] for i in nur_gguf[:3]],
                "merges": len(merges), "merges_gleich": True,
                "chat_vorlage_gleich_gguf": vorlage == vorlage_gguf if vorlage is not None else None,
                "regel": "Vokabel in Reihenfolge, Merges und Sondertoken gleich den GGUF-Metadaten; Vorlage verglichen"}
    return roh, pruefung


def _aus_quelle(quelle: Any, ziel: Path, *, t0: float, name: str | None, lizenz: str | None, repo: str | None, revision: str | None,
                pruefsummen: Path | str | None, schichten: Sequence[int] | None, pruefakte: bool, merker: Path | str | None,
                fortschritt: Callable[[dict[str, Any]], None] | None, begleit_aus: Path | str | None = None,
                max_datei: int = A.MAX_DATEI_VORGABE, experten_als_tensoren: bool = False) -> dict[str, Any]:
    max_datei = A.max_datei_pruefen(max_datei)
    teil_bytes = A.teil_rohbytes(max_datei)
    q_res, z_res = quelle.pfad.resolve(), ziel.resolve()
    if z_res == q_res or q_res in z_res.parents:
        raise Uds7ModellFehler(f"Ziel {ziel} liegt in der Quelle -- die Quelle wird nie verändert")
    name = A.name_mit_zusatz(name or (quelle.pfad.stem if quelle.art == "gguf" or getattr(quelle, "einzeldatei", False)
                                      else quelle.pfad.name))
    familie = quelle.familie
    modul = bauarten.holen(familie)
    experten = modul.experten_regel(quelle.konfiguration, quelle.tensoren) if modul is not None else {}
    if experten_als_tensoren:
        # Expertentensoren als ganze Tensoren (blk.<s>.ffn_*_exps.weight je ein Archiv, roh am Stück, wenn es sich nicht lohnt zu
        # packen): für die Quellen Abbild und Ring des Rechenwegs ggml; ohne Expertenablage hat das Modell nur den Rechenweg ggml
        experten = {}
    experten_namen = {v[r] for v in experten.values() for r in REGEL_ROLLEN if r in v}
    teil = None
    if schichten is not None:
        wahl = sorted({int(s) for s in schichten})
        kern_namen = [n for n in sorted(quelle.tensoren) if n not in experten_namen and schicht_von(n) in wahl]
        experten = {s: v for s, v in experten.items() if s in wahl}
        teil = {"schichten": wahl, "vollstaendig": False, "grund": "Ausschnitt zur Probe -- ohne Einbettung, Kopf und übrige Schichten"}
        if not kern_namen and not experten:
            raise Uds7ModellFehler(f"Ausschnitt {wahl}: keine Tensoren dieser Schichten")
    else:
        kern_namen = [n for n in sorted(quelle.tensoren) if n not in experten_namen]
    if ziel.exists() and any(p.suffix == ".uds7" for p in ziel.iterdir()):
        raise Uds7ModellFehler(f"{ziel} enthält schon UDS7-Archive -- nicht überschrieben")
    zu_gross = {s: _experten_roh_bytes(quelle, v) for s, v in experten.items() if _experten_roh_bytes(quelle, v) > teil_bytes}
    if zu_gross:
        s0 = min(zu_gross)
        raise Uds7ModellFehler(f"Expertenablage Schicht {s0}: {zu_gross[s0]} Rohbytes über der Teilgröße {teil_bytes} B "
                               f"(max_datei {max_datei}) -- die Teilung der Schichtablage ist noch nicht gebaut; Grenze größer wählen")
    gebraucht = {quelle.tensoren[n].datei for n in kern_namen} | {quelle.tensoren[v[r]].datei for v in experten.values()
                                                                    for r in REGEL_ROLLEN if r in v}
    if quelle.art == "safetensors":
        gebraucht |= set(quelle.begleit) - set(getattr(quelle, "begleit_erzeugt", ()))
    herkunft = herkunft_pruefen(quelle, gebraucht, pruefsummen=pruefsummen, repo=repo, revision=revision, lizenz=lizenz,
                                merker=merker)
    begleit_quelle = dict(quelle.begleit)
    begleit_pruefung = None
    if begleit_aus is not None:
        if quelle.art != "gguf":
            raise Uds7ModellFehler("begleit_aus nur für GGUF-Quellen (safetensors bringen ihre Begleitdateien mit)")
        zusatz, begleit_pruefung = begleit_pruefen(quelle, begleit_aus)
        begleit_quelle.update(zusatz)
    ziel.mkdir(parents=True, exist_ok=True)
    ablagen: dict[str, Any] = {}
    for s, regel in sorted(experten.items()):
        ablagen[str(s)] = _experten_schreiben(quelle, s, regel, ziel)
        if fortschritt is not None:
            fortschritt({"schritt": "experten", "schicht": s, **{k: ablagen[str(s)][k] for k in ("bytes", "quote", "packen_s")}})
    eintraege, archive = _tensoren_schreiben(quelle, kern_namen, ziel, herkunft, fortschritt, max_datei)
    archive.update({a["archiv"]: {k: a[k] for k in ("bytes", "sha256", "roh_bytes", "quote", "lesen_s", "packen_s")}
                    for a in ablagen.values()})
    begleit: dict[str, Any] = {}
    kern_dateien: dict[str, bytes] = {}
    for b, inhalt in sorted(begleit_quelle.items()):
        kern_dateien[A.DATEI_PRAEFIX + b] = inhalt
        begleit[b] = {"mitglied": A.DATEI_PRAEFIX + b, "bytes": len(inhalt), "sha256": A.sha(inhalt)}
    lib = nativ.info()
    exp_dtypes = {quelle.tensoren[v[r]].dtype for v in experten.values() for r in REGEL_ROLLEN if r in v}
    alle_dtypes = {quelle.tensoren[n].dtype for n in kern_namen} | exp_dtypes
    blockquant = sorted(d for d in alle_dtypes if quanten.ist_quantisiert(d))
    medien = bauarten.ist_medien(modul)
    manifest = {"schema": A.SCHEMA, "name": name, "format": A.FORMAT, "profil": A.PROFIL,
                "kennzeichen": A.KENNZEICHEN_GGUF if blockquant else (A.KENNZEICHEN_MEDIEN if medien else A.KENNZEICHEN),
                "erzeugt": _jetzt(),
                "quantisierung": "BF16" if alle_dtypes <= {"BF16"} else (
                    f"GGUF-Blöcke {', '.join(blockquant)} (unverändert)" if blockquant else "gemischt"),
                "dtypes": sorted(alle_dtypes), "begleit_pruefung": begleit_pruefung,
                "quelle": {"art": quelle.art, "pfad": str(quelle.pfad), **{k: herkunft[k] for k in (
                    "repo", "revision", "lizenz", "pruefsummen", "liste_sha256", "geprueft_gegen_liste", "dateien")}},
                "lizenz": herkunft["lizenz"], "teil": teil,
                "bauart": {"familie": familie, "lader": modul is not None and hasattr(modul, "Modell") and not experten_als_tensoren,
                           "rechenwege": ["ggml"] if experten_als_tensoren else list(bauarten.rechenwege(modul)),
                           "experten_als_tensoren": bool(experten_als_tensoren), "art": bauarten.art(modul),
                           "medien": modul.beschreibung() if medien else None,
                           "konfiguration": quelle.konfiguration if quelle.art == "gguf" else None},
                "begleit": begleit, "archive": archive, "tensoren": eintraege,
                "experten": {"regel": ("gguf_getrennt" if any("gate" in v for v in experten.values()) else "gate_up_fused")
                             if experten else None,
                             "zerlegung": (bauarten.qwen35moe.GGUF_ZERLEGUNG if any("gate" in v for v in experten.values())
                                           else bauarten.qwen35moe.ZERLEGUNG) if experten else None, "rollen": list(A.ROLLEN),
                             "schichten": {s: {k: a[k] for k in ("archiv", "bytes", "sha256", "n", "formen", "quelltensoren")}
                                           for s, a in ablagen.items()}},
                "max_datei": {"grenze": max_datei, "teil_rohbytes": teil_bytes, "geteilt": sorted(e["name"] for e in eintraege if "teile" in e)},
                "zaehlung": _zaehlung(quelle, kern_namen, experten, modul if teil is None else None),
                "werkzeug": {"modul": "uds7modell", "version": __version__, "bibliothek_stand": lib.get("stand")}}
    kern_dateien[A.MANIFEST] = A.json_bytes(manifest)
    t1 = time.perf_counter()
    kern_bytes = nativ.packen(kern_dateien, ziel / A.KERN)
    kern = {"bytes": kern_bytes, "packen_s": round(time.perf_counter() - t1, 3), "manifest_bytes": len(kern_dateien[A.MANIFEST])}
    grenze = dateien_zaehlen(ziel, max_datei)
    if not grenze["eingehalten"]:
        raise Uds7ModellFehler(f"Dateigrenze {max_datei} B überschritten: {', '.join(grenze['ueber_grenze'])} (größte "
                               f"{grenze['groesste_bytes']} B) -- Reserve der Teilgröße reicht nicht")
    rund = rundreise_pruefen(ziel, quelle)
    akten: dict[str, Any] = {}
    urteile: dict[str, str] = {}
    if pruefakte:
        for a in [A.KERN, *archive]:
            t2 = time.perf_counter()
            akte = nativ.pruefakte(ziel / a)
            akten[a] = akte
            urteile[a] = f"{akte.get('verdict')} ({round(time.perf_counter() - t2, 3)} s)"
    beleg = {"schema": A.SCHEMA_BELEG, "name": name, "ziel": str(ziel), "quelle": manifest["quelle"], "familie": familie, "teil": teil,
             "kern": kern, "archive": archive, "pruefakten": urteile, "rundreise": rund, "zaehlung": manifest["zaehlung"],
             "max_datei": {**grenze, "teil_rohbytes": teil_bytes, "geteilt": manifest["max_datei"]["geteilt"]},
             "bytes": kern_bytes + sum(int(a["bytes"]) for a in archive.values()),
             "roh_bytes": sum(int(a["roh_bytes"]) for a in archive.values()),
             "herkunft_pruefen_s": herkunft["pruefen_s"], "gehasht_bytes": herkunft["gehasht_bytes"],
             "bibliothek": lib, "faeden": os.environ.get("UDISCO_UDS7_FAEDEN"), "dauer_s": round(time.perf_counter() - t0, 3),
             "erzeugt": manifest["erzeugt"]}
    beleg["quote"] = round(beleg["bytes"] / max(1, beleg["roh_bytes"]), 4)
    beleg["urteil"] = "PASS" if (rund["bitgleich"] and grenze["eingehalten"]
                                 and all(str(u).startswith("PASS") for u in urteile.values())) else "FAIL"
    belege_bytes = nativ.packen({A.BELEG: A.json_bytes(beleg), **{f"pruefakte/{a}.json": A.json_bytes(v) for a, v in akten.items()}},
                                ziel / A.BELEGE, codec="zstd", stufe=3)
    if belege_bytes > max_datei:
        raise Uds7ModellFehler(f"{A.BELEGE}: {belege_bytes} B über der Dateigrenze {max_datei} B")
    beleg["beleg"] = str(ziel / A.BELEGE)
    return beleg


# --- Rundreise ---------------------------------------------------------------------------------------------------------------------


def rundreise_pruefen(ordner: Path | str, quelle: Any = None) -> dict[str, Any]:
    """Jeder Tensor des Modells gegen seine SHA-256 im Manifest; mit `quelle` (Pfad oder geöffnet) zusätzlich gegen die neu gelesene
    Quelle (bytegleich). Experten je Schicht wieder zu gate_up_proj/down_proj zusammengesetzt, gegen die SHA-256 der Quelltensoren
    und die Quelle; dazu SHA-256 jeder Archivdatei gegen das Manifest. Abweichung = Uds7ModellFehler."""
    if quelle is not None and not hasattr(quelle, "roh"):
        offen = oeffnen(quelle, quantisiert=True)
        try:
            return rundreise_pruefen(ordner, offen)
        finally:
            offen.close()
    t0 = time.perf_counter()
    n_t = n_e = n_g = n_teile = 0
    with A.Uds7Modell(ordner) as m:
        for name, a in (m.manifest.get("archive") or {}).items():
            if A.datei_sha256(m.ordner / name) != a["sha256"]:
                raise Uds7ModellFehler(f"{name}: SHA-256 der Datei weicht vom Manifest ab")
        for e in m.manifest["tensoren"]:
            werte = m.numpy(e["name"])
            if quelle is not None and not np.array_equal(np.ascontiguousarray(quelle.roh(e["name"])), werte.reshape(-1).view(np.uint8)):
                raise Uds7ModellFehler(f"{e['name']}: nicht bitgleich zur Quelle")
            n_t += 1
            if "teile" in e:
                n_g += 1
                n_teile += len(e["teile"])
        for s in m.schichten_mit_experten():
            abl = m.ablage(s)
            tq = abl.index["quelltensoren"]
            if abl.roh_bytes is not None:
                felder = {r: np.empty((abl.n, abl.roh_bytes[i]), dtype=np.uint8) for i, r in enumerate(A.ROLLEN)}
                for j in range(abl.n):
                    for r, w in zip(A.ROLLEN, abl.experte(j), strict=True):
                        felder[r][j] = w.reshape(-1).view(np.uint8)
                for r, arr in felder.items():
                    if A.sha(arr.reshape(-1)) != tq[r]["sha256"]:
                        raise Uds7ModellFehler(f"Schicht {s}, {tq[r]['name']}: zusammengesetzt nicht gleich der Quelle (SHA-256)")
                    if quelle is not None and not np.array_equal(np.ascontiguousarray(quelle.roh(tq[r]["name"])), arr.reshape(-1)):
                        raise Uds7ModellFehler(f"Schicht {s}, {tq[r]['name']}: nicht bitgleich zur Quelle")
                    n_e += 1
                del felder
                continue
            (b, d), n = abl.formen[0], abl.n
            if "gate_up" not in tq:   # GGUF in BF16: getrennte Rollen gate, up, down (blk.<s>.ffn_*_exps.weight)
                felder16 = {"gate": np.empty((n, b, d), dtype=np.uint16), "up": np.empty((n, b, d), dtype=np.uint16),
                            "down": np.empty((n, d, b), dtype=np.uint16)}
                for j in range(n):
                    for r, w in zip(("gate", "up", "down"), abl.experte(j), strict=True):
                        felder16[r][j] = w.reshape(felder16[r].shape[1:]).view(np.uint16)
                for rolle, arr in felder16.items():
                    if list(arr.shape) != list(tq[rolle]["form"]) or A.sha(arr.reshape(-1).view(np.uint8)) != tq[rolle]["sha256"]:
                        raise Uds7ModellFehler(f"Schicht {s}, {tq[rolle]['name']}: zusammengesetzt nicht gleich der Quelle (SHA-256)")
                    if quelle is not None and not np.array_equal(np.ascontiguousarray(quelle.roh(tq[rolle]["name"])),
                                                                 arr.reshape(-1).view(np.uint8)):
                        raise Uds7ModellFehler(f"Schicht {s}, {tq[rolle]['name']}: nicht bitgleich zur Quelle")
                    n_e += 1
                del felder16
                continue
            gu = np.empty((n, 2 * b, d), dtype=np.uint16)
            dn = np.empty((n, d, b), dtype=np.uint16)
            for j in range(n):
                g, u, w = abl.experte(j)
                gu[j, :b], gu[j, b:], dn[j] = g, u, w
            for rolle, arr in (("gate_up", gu), ("down", dn)):
                if list(arr.shape) != list(tq[rolle]["form"]) or A.sha(arr.reshape(-1).view(np.uint8)) != tq[rolle]["sha256"]:
                    raise Uds7ModellFehler(f"Schicht {s}, {tq[rolle]['name']}: zusammengesetzt nicht gleich der Quelle (SHA-256)")
                if quelle is not None and not np.array_equal(np.ascontiguousarray(quelle.bits(tq[rolle]["name"])), arr):
                    raise Uds7ModellFehler(f"Schicht {s}, {tq[rolle]['name']}: nicht bitgleich zur Quelle")
                n_e += 1
            del gu, dn
    return {"tensoren": n_t, "experten_tensoren": n_e, "geteilte_tensoren": n_g, "teile": n_teile, "bitgleich": True,
            "gegen_quelle": quelle is not None,
            "dauer_s": round(time.perf_counter() - t0, 3)}


def beleg_lesen(ordner: Path | str) -> dict[str, Any]:
    with nativ.Archiv(Path(ordner) / A.BELEGE) as a:
        return json.loads(a.lesen(A.BELEG).decode("utf-8"))


__all__ = [
    "BEGLEIT_FUER_GGUF",
    "EXPERTEN_ENDUNG",
    "GET_ROWS_TENSOREN",
    "ROH_QUOTE_AB",
    "ablage_urteil",
    "aus_plan",
    "begleit_pruefen",
    "beleg_lesen",
    "dateien_zaehlen",
    "experten_ablage_urteil",
    "fehlgriff_zeiten",
    "gchunk_urteil",
    "herkunft_pruefen",
    "ist_expertentensor",
    "konvertieren",
    "roh_ausgerichtet_packen",
    "rundreise_pruefen",
    "schicht_von",
    "teil_bereiche",
]
