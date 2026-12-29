"""Verteilung eines Modells auf mehrere Karten: rechnen, kurz messen, merken.

1. `kandidaten` rechnet aus Tensorgrößen, freiem Speicher und Speichertempo je Karte wenige Vorschläge: die beste einzelne Karte, die beste
   Verteilung, bei der alles auf den Karten liegt, und die beste mit Expertencache. Geteilt wird schichtweise, jede Karte rechnet nacheinander:
   die schnellste wird zuerst gefüllt.
2. `waehlen` misst sie über einen Rückruf. Scheitert einer, wird er mit Grund verworfen; nach Abbruch oder Zeitgrenze gilt die gerechnete Wahl.
   Eine Verteilung gewinnt nur, wenn sie über die Streuung hinaus schneller ist als eine Karte.
3. `lesen`/`schreiben` merken das Ergebnis je Modell, Kartensatz, Treiber und Einstellungen; weniger freier Speicher macht es ungültig.

Dieses Modul lädt nichts und braucht keine Karte."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from .fehler import Uds7ModellFehler

SCHEMA = "uds7modell.kartenwahl/3"   # 3: Streuung unempfindlich gegen eine gestörte Probe; ältere Merker werden neu gemessen
FOLGEN_HOECHSTENS = 120         # alle Reihenfolgen von bis zu fünf Karten
#: Jeder Kandidat lädt das Modell neu, deshalb höchstens so viele messen
HOECHSTENS = 3
#: Zeitgrenze der ganzen Wahl (s); danach beginnt kein weiterer Kandidat
FRIST_S = 600.0
#: Mindestvorsprung einer Verteilung vor einer Karte, falls die Streuung der Proben kleiner ist
VORSPRUNG = 0.03


def profilwerte(tempo: dict[str, Any]) -> tuple[str, float | None]:
    name = tempo.get("ggml_profil")
    profil = "balanced" if name is None else str(name).lower()
    if profil not in ("balanced", "efficient", "capacity", "performance"):
        raise Uds7ModellFehler(f"Unbekanntes ggml_profil {profil!r}")
    ziel = tempo.get("ggml_min_tps")
    if tempo.get("ggml_ctx_max") is not None:
        if profil != "capacity":
            raise Uds7ModellFehler("ggml_ctx_max benötigt ggml_profil=capacity")
        kontextstufen(tempo)
    if profil != "efficient":
        if ziel is not None:
            raise Uds7ModellFehler("ggml_min_tps benötigt ggml_profil=efficient")
        return profil, None
    try:
        wert = float(ziel)
    except (ValueError, TypeError, OverflowError):
        wert = 0.0
    if isinstance(ziel, bool) or not math.isfinite(wert) or wert <= 0:
        raise Uds7ModellFehler("Efficient benötigt eine positive, endliche Mindestgeschwindigkeit ggml_min_tps")
    return profil, wert


def kontextstufen(tempo: dict[str, Any], modellgrenze: int | None = None) -> list[int]:
    """Absteigende Probegrößen, ohne die vom Nutzer verlangte Untergrenze zu verkleinern."""
    unten = tempo.get("ggml_ctx")
    unten = 4096 if unten is None else unten
    oben = tempo["ggml_ctx_max"]
    if any(type(x) is not int for x in (unten, oben)) or not 1 <= unten <= oben <= 2**31 - 1:
        raise Uds7ModellFehler("Capacity benötigt ganze Zahlen 1 <= ggml_ctx <= ggml_ctx_max <= 2147483647")
    if modellgrenze is not None:
        if modellgrenze < unten:
            raise Uds7ModellFehler("GGUF-Kontextgrenze fehlt oder liegt unter ggml_ctx")
        oben = min(oben, modellgrenze)
    stufen = [unten]
    while stufen[-1] < oben:
        stufen.append(min(oben, 2 * stufen[-1]))
    return stufen[::-1]


def kontextwege(tempo: dict[str, Any], grenze: int, rechnen: Callable) -> list[dict[str, Any]]:
    """Pro Stufe einen vollständig passenden Weg und ggf. einen Cacheweg, plus Basis als Rückfall."""
    stufen = kontextstufen(tempo, grenze)
    wege = []
    for groesse in stufen:
        if len(wege) >= 6 and groesse != stufen[-1]:
            continue
        kandidaten_liste = rechnen({**tempo, "ggml_ctx": groesse})
        for ganz in (True, False):
            kandidat = next((k for k in kandidaten_liste if k["ganz"] == ganz and
                              (ganz or k["art"] == "cache" or groesse == stufen[-1])), None)
            if kandidat is not None and (len(wege) < 6 or groesse == stufen[-1]):
                wege.append({**kandidat, "kontext": groesse})
            if len(wege) >= 7:
                return wege
    return wege


def schichtlasten(groessen: dict[str, int], *, n_schichten: int, kontext: int = 0, mtp_ab: int | None = None, mtp_geladen: bool = False,
                  host_eingabe: Iterable[str] = ()) -> tuple[list[int], list[int], int]:
    """(dichte Bytes samt Kontext, Expertenbytes) je Schicht und die Bytes der Ausgabeschicht. Eingabe-Einbettungen und eine nicht geladene
    MTP-Schicht zählen nicht; der Kontext verteilt sich auf die Stammschichten."""
    ohne = set(host_eingabe)
    dicht, exps, ausgabe = [0] * n_schichten, [0] * n_schichten, 0
    for name, b in groessen.items():
        if name in ohne:
            continue
        if not name.startswith("blk."):
            ausgabe += int(b)
            continue
        s = int(name.split(".")[1])
        if mtp_ab is not None and s >= mtp_ab and not mtp_geladen:
            continue
        (exps if name.endswith("_exps.weight") else dicht)[s] += int(b)
    stamm = n_schichten if mtp_ab is None else min(mtp_ab, n_schichten)
    for s in range(stamm):
        dicht[s] += -(-int(kontext) // max(1, stamm))
    return dicht, exps, ausgabe


def _fuellen(lasten: Sequence[int], platz: Sequence[int]) -> list[int] | None:
    """Schichten der Reihe nach auf die Karten; `lasten` mit der Ausgabeschicht am Ende. None, wenn nicht alles passt oder eine Karte leer bleibt."""
    zahl, s = [], 0
    for i, p in enumerate(platz):
        rest, n = int(p), 0
        bleiben = len(platz) - i - 1          # jede spätere Karte bekommt mindestens eine Schicht
        while s < len(lasten) - bleiben and lasten[s] <= rest:
            rest -= lasten[s]
            s, n = s + 1, n + 1
        zahl.append(n)
    return zahl if s == len(lasten) and all(zahl) else None


def _folge_und_zahl(lasten: Sequence[int], teil: Sequence[dict[str, Any]], reserve: int) -> tuple[list[dict[str, Any]], list[int]] | None:
    """(Karten in Reihenfolge, Schichten je Karte): zuerst die schnellste vorn; passt das nicht, die übrigen Reihenfolgen (bis
    FOLGEN_HOECHSTENS), weil die Schichten zusammenhängen und eine große Schicht nur auf die größere Karte passt."""
    for folge in itertools.islice(itertools.permutations(teil), FOLGEN_HOECHSTENS):
        zahl = _fuellen(lasten, [int(k["frei"]) - reserve for k in folge])
        if zahl:
            return list(folge), zahl
    return None


def _anteilig(n: int, gewichte: Sequence[float]) -> list[int]:
    """n Schichten nach Gewichten, je Karte mindestens eine (größte Reste)."""
    summe = sum(gewichte)
    roh = [n * g / summe for g in gewichte]
    aus = [max(1, int(x)) for x in roh]
    while sum(aus) < n:
        i = max(range(len(aus)), key=lambda j: roh[j] - aus[j])
        aus[i] += 1
    while sum(aus) > n:
        i = max((j for j in range(len(aus)) if aus[j] > 1), key=lambda j: aus[j] - roh[j])
        aus[i] -= 1
    return aus


def _zeit(dicht: Sequence[float], zahl: Sequence[int], tempo: Sequence[float]) -> float:
    s, t = 0, 0.0
    for n, g in zip(zahl, tempo, strict=True):
        t += sum(dicht[s:s + n]) / g
        s += n
    return t


def kandidaten(karten: Sequence[dict[str, Any]], dicht: Sequence[int], exps: Sequence[int], ausgabe: int, *, reserve: int,
               experten_anteil: float = 1.0, cache_reserve: int = 0, alle: bool = False, profil: str = "balanced",
               freihalten: int | None = None) -> list[dict[str, Any]]:
    """Vorschläge, der gerechnet beste zuerst. `karten`: {nr, frei, tempo (relatives Speichertempo oder None), belegt (Grund oder leer)}.
    Belegte Karten bleiben außen vor. `experten_anteil`: je Token gelesener Teil der Experten. `alle`: nur Verteilungen über sämtliche
    Karten (feste Auswahl des Aufrufers). Die einzelne Karte steht immer dabei, ihre
    Einstellung bestimmt der bisherige Weg des Laders ('eine'). Ohne freie Karte ist die Liste leer."""
    frei = [k for k in karten if not k.get("belegt")]
    if not frei:
        return []
    bekannt = all(k.get("tempo") for k in frei)       # ein fehlender Wert macht den Vergleich der anderen wertlos
    tempo = {k["nr"]: float(k["tempo"]) if bekannt else 1.0 for k in frei}
    alles = [d + e for d, e in zip(dicht, exps, strict=True)] + [ausgabe]
    lesen = [d + e * experten_anteil for d, e in zip(dicht, exps, strict=True)] + [float(ausgabe)]
    folge = sorted(frei, key=lambda k: (-tempo[k["nr"]], -int(k["frei"]), k["nr"]))
    bedarf = sum(alles) + reserve

    def allein(k: dict[str, Any]) -> tuple[bool, float, int]:
        return bedarf > int(k["frei"]), -tempo[k["nr"]], -int(k["frei"])

    beste = min(folge, key=allein)
    ganz_allein = bedarf <= int(beste["frei"])
    eine = {"art": "eine", "karten": [beste["nr"]], "schichten": [len(alles)], "ganz": ganz_allein,
            "zeit": sum(lesen) / tempo[beste["nr"]],
            "grund": "passt ganz auf die Karte" if ganz_allein else "passt nicht ganz, bisheriger Weg des Laders"}
    ganz, cache = [], []
    for n in range(len(folge) if alle else 2, len(folge) + 1):
        for teil in itertools.combinations(folge, n):
            nrs, t = [k["nr"] for k in teil], [tempo[k["nr"]] for k in teil]
            platz = [int(k["frei"]) - reserve for k in teil]
            if min(platz) <= 0:
                continue
            passt = _folge_und_zahl(alles, teil, reserve)
            if passt:
                reihe = [k["nr"] for k in passt[0]]
                ganz.append({"art": "ganz", "karten": reihe, "schichten": passt[1], "ganz": True,
                             "zeit": _zeit(lesen, passt[1], [tempo[x] for x in reihe]),
                             "grund": "alle Schichten auf den Karten, " + ("die schnellste zuerst gefüllt" if reihe == nrs else
                                                                         "nur in dieser Reihenfolge passend")})
            elif any(exps):
                rest = [p - cache_reserve for p in platz]
                if min(rest) <= 0:
                    continue
                zahl = _anteilig(len(alles), rest)
                grenzen = [0, *itertools.accumulate(zahl)]
                feste = [*dicht, ausgabe]
                if any(sum(feste[a:b]) > r for a, b, r in ((x, y, r) for (x, y), r in zip(itertools.pairwise(grenzen), rest, strict=True))):
                    continue
                gedeckt = min(1.0, (sum(rest) - sum(feste)) / sum(exps))
                cache.append({"art": "cache", "karten": nrs, "schichten": zahl, "ganz": False, "zeit": _zeit(lesen, zahl, t),
                              "gedeckt": round(gedeckt, 4),
                              "grund": f"Experten im RAM, {gedeckt:.0%} davon haben Platz im Cache der Karten"})
    if profil != "balanced" and not alle:
        # Bis drei Geräte jede machbare Teilmenge, darüber begrenzte Vorauswahl.
        einzeln = [{**eine, "karten": [k["nr"]], "ganz": not allein(k)[0],
                    "zeit": sum(lesen) / tempo[k["nr"]], "grund": "Einzelkarte"} for k in folge]
        wege = einzeln + ganz + cache
        for weg in wege:
            weg["reserve_bytes"] = sum(int(k["frei"]) - reserve for k in frei if k["nr"] in weg["karten"]) - sum(alles)
            weg["bandbreite_frei"] = bekannt and folge[0]["nr"] not in weg["karten"]
            if freihalten is not None:
                weg["wunsch_frei"] = freihalten not in weg["karten"]

        def rang(k):
            platz = (-int(k["ganz"]), -k.get("gedeckt", 0), -k["reserve_bytes"])
            if profil == "capacity":
                return (*platz, k["zeit"])
            if profil == "efficient":
                return (not k.get("wunsch_frei", True), len(k["karten"]), not k["bandbreite_frei"], *platz, k["zeit"])
            return (-int(k["ganz"]), k["zeit"], -k.get("gedeckt", 0))
        wege.sort(key=rang)
        if len(wege) > 7:
            auswahl = [einzeln[0], max(wege, key=lambda k: len(k["karten"]))]
            if freihalten is not None:
                # Auch ein Paar ohne die Wunschkarte gegen die schnellste Einzelkarte prüfen.
                paare = [k for k in wege if len(k["karten"]) == 2 and k["wunsch_frei"]]
                auswahl.extend(paare[:3])
            for gruppe in (ganz, cache):
                if gruppe:
                    auswahl.append(min(gruppe, key=rang))
            wege = sorted(sorted(wege, key=lambda k: k not in auswahl)[:7], key=rang)
        return wege
    aus = []
    if ganz:
        aus.append(min(ganz, key=lambda k: (k["zeit"], len(k["karten"]))))
    if cache:
        aus.append(min(cache, key=lambda k: (-k["gedeckt"], k["zeit"], len(k["karten"]))))
    # gerechnet gewinnt eine Karte, sobald alles darauf passt (kein Wechsel zwischen Karten), sonst die ganz passende Verteilung
    return ([eine, *aus] if ganz_allein or not ganz else [*aus, eine])[:HOECHSTENS]


def streuung(proben: Sequence[float]) -> float:
    """Streuung der Proben im Verhältnis zum Median: 2,5 x Median der Abweichungen. Bei drei ungestörten Proben etwa so groß wie
    größte minus kleinste, aber eine einzelne gestörte Probe zählt nicht (26.12.2026: 27,0/42,8/42,9 hätte sonst 37 % ergeben und den
    Lader dauerhaft auf eine Karte festgelegt)."""
    mitte = statistics.median(proben)
    return 2.5 * statistics.median(abs(x - mitte) for x in proben) / mitte


def waehlen(liste: Sequence[dict[str, Any]], messen: Callable[[dict[str, Any]], Sequence[float]], *, frist_s: float = FRIST_S,
            abbruch: Callable[[], bool] = lambda: False, melden: Callable[[str], None] = lambda _t: None,
            uhr: Callable[[], float] = time.perf_counter, profil: str = "balanced", min_tps: float | None = None) -> dict[str, Any]:
    """Misst die Kandidaten (`messen` lädt, probt, entlädt und liefert Token/s je Probe) und wählt. Rückgabe: {gewaehlt, grund, dauer_s,
    kandidaten}. `messen` darf jeden Fehler werfen: der Kandidat ist verworfen. Strg+C beendet nur die Wahl."""
    profil, min_tps = profilwerte({"ggml_profil": profil, "ggml_min_tps": min_tps})
    if not liste:
        raise Uds7ModellFehler("Kartenwahl: keine freie Karte")
    t0, gemessen, ende = uhr(), [], ""
    hinweis = "Strg+C überspringt die Messung." if profil == "balanced" else "Strg+C bricht die Wahl ab."
    melden(f"Mehrere Karten gefunden: Der Lader misst einmalig {len(liste)} Einstellungen für {profil}. {hinweis}")
    for i, k in enumerate(liste):
        eintrag = {**k, "token_s": None, "proben": [], "verworfen": ""}
        gemessen.append(eintrag)
        if ende or abbruch() or uhr() - t0 >= frist_s:
            ende = ende or ("abgebrochen" if abbruch() else f"Zeitgrenze {frist_s:.0f} s")
            eintrag["verworfen"] = f"nicht gemessen: {ende}"
            continue
        melden(f"  {i + 1} von {len(liste)}: Karte {' und '.join(map(str, k['karten']))} ({k['grund']})")
        try:
            proben = [float(x) for x in messen(k)]
            if not proben or any(not math.isfinite(x) or x <= 0 for x in proben):
                raise Uds7ModellFehler("Probe ohne Token")
            eintrag["proben"], eintrag["token_s"] = proben, statistics.median(proben)
            melden(f"     {eintrag['token_s']:.1f} Token/s")
        except KeyboardInterrupt:
            ende = "abgebrochen"
            eintrag["verworfen"] = "nicht gemessen: abgebrochen"
        except Exception as f:  # noqa: BLE001 -- jeder Lade- oder Treiberfehler verwirft nur diesen Kandidaten
            eintrag["verworfen"] = f"{type(f).__name__}: {f}"[:400]
    gut = [k for k in gemessen if k["token_s"]]
    dauer = round(uhr() - t0, 3)
    if profil != "balanced" and (ende or not gut):
        raise Uds7ModellFehler(f"Kartenwahl {profil}: {ende or 'keine gültige Messung'}")
    if ende or not gut:
        # die gerechnete Wahl, aber nie ein Kandidat, der beim Laden gescheitert ist
        rest = [k for k in gemessen if not k["verworfen"] or k["verworfen"].startswith("nicht gemessen")]
        if not rest:
            raise Uds7ModellFehler("Kartenwahl: kein Kandidat ließ sich laden -- " + "; ".join(k["verworfen"] for k in gemessen))
        return {"gewaehlt": rest[0], "grund": f"gerechnet, Messung unvollständig ({ende or 'keine Probe'})", "vollstaendig": False,
                "dauer_s": dauer, "kandidaten": gemessen}
    sieger = max(gut, key=lambda k: k["token_s"])
    grund = "am schnellsten gemessen"
    if profil == "efficient":
        passend = [k for k in gut if len(k["proben"]) >= 3 and min(k["proben"]) >= min_tps]
        if not passend:
            raise Uds7ModellFehler(f"Kartenwahl: Mindesttempo {min_tps} Token/s in drei Proben nicht erreicht")
        sieger = min(passend, key=lambda k: (not k.get("wunsch_frei", True), len(k["karten"]),
                                              "wunsch_frei" not in k and not k.get("bandbreite_frei"), -k["token_s"]))
        grund = f"mindestens {min_tps} Token/s in jeder Probe, möglichst wenige Karten"
        if "wunsch_frei" in sieger:
            grund += ", Wunschkarte frei" if sieger["wunsch_frei"] else ", Wunschkarte benötigt"
    elif profil == "capacity":
        sieger = max(gut, key=lambda k: (k.get("kontext", 0), k["ganz"], k.get("gedeckt", 0), k["reserve_bytes"], k["token_s"]))
        grund = "größter erfolgreich geladener Prüfkontext, dann Modellabdeckung und Speicherreserve"
    for k in sorted(gut, key=lambda x: len(x["karten"])) if profil == "balanced" else ():
        if len(k["karten"]) >= len(sieger["karten"]):
            break
        if sieger["token_s"] <= k["token_s"] * (1.0 + max(VORSPRUNG, streuung(k["proben"]), streuung(sieger["proben"]))):
            sieger, grund = k, "gleich schnell innerhalb der Streuung, weniger Karten"
            break
    melden(f"Gewählt: Karte {' und '.join(map(str, sieger['karten']))} ({grund}). Das Modell wird jetzt geladen.")
    return {"gewaehlt": sieger, "grund": grund, "profil": profil, "min_tps": min_tps,
            "vollstaendig": True, "dauer_s": dauer, "kandidaten": gemessen}


# --- Merken -------------------------------------------------------------------------------------------------------------------------


def ablage_ordner() -> Path:
    """Ordner der gemerkten Wahlen: UDS7MODELL_CACHE, sonst der Cache-Ordner des Benutzers."""
    if w := os.environ.get("UDS7MODELL_CACHE"):
        return Path(w)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "uds7modell"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "uds7modell"


def schluessel(angaben: dict[str, Any]) -> str:
    """Kennung aus Modell, Karten (Kennung, Speicher, Bus), Treiber, Fassungen und Tempo; jede Änderung ergibt eine andere."""
    return hashlib.sha256(json.dumps(angaben, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def schreiben(kennung: str, wahl: dict[str, Any], frei: dict[int, int], ordner: Path | None = None) -> Path:
    """Merkt eine vollständig gemessene Wahl (atomar) samt freiem Speicher der gewählten Karten. Von Fehlern bleibt nur die Art: ihr Text
    kann Pfade des Benutzers nennen."""
    if not wahl.get("vollstaendig"):
        raise Uds7ModellFehler("Kartenwahl: nur eine vollständige Messung wird gemerkt")
    ziel = (ordner or ablage_ordner()) / f"kartenwahl-{kennung[:32]}.json"
    ziel.parent.mkdir(parents=True, exist_ok=True)
    wahl = {**wahl, "kandidaten": [{**k, "verworfen": str(k.get("verworfen") or "").partition(":")[0]} for k in wahl["kandidaten"]]}
    d = {"schema": SCHEMA, "kennung": kennung, "zeit": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wahl": wahl,
         "frei": {str(n): int(frei[n]) for n in wahl["gewaehlt"]["karten"]}}
    neben = ziel.with_name(f"{ziel.name}.{os.getpid()}.neu")
    neben.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(neben, ziel)
    return ziel


def vergessen(kennung: str, ordner: Path | None = None) -> None:
    """Verwirft die gemerkte Wahl (Tempo ggml_karten "neu")."""
    ((ordner or ablage_ordner()) / f"kartenwahl-{kennung[:32]}.json").unlink(missing_ok=True)


def lesen(kennung: str, frei: dict[int, int], ordner: Path | None = None, *, spielraum: int = 256 << 20) -> tuple[dict[str, Any] | None, str]:
    """(gemerkte Wahl oder None, Grund). Ungültig bei fremder Kennung, defekter Datei oder wenn auf einer gewählten Karte mehr als
    `spielraum` Bytes weniger frei sind als bei der Messung."""
    pfad = (ordner or ablage_ordner()) / f"kartenwahl-{kennung[:32]}.json"
    try:
        d = json.loads(pfad.read_text(encoding="utf-8"))
        if d["schema"] != SCHEMA or d["kennung"] != kennung:
            return None, "gemerkte Wahl gehört zu anderen Angaben"
        for n, b in d["frei"].items():
            if int(frei.get(int(n), 0)) + spielraum < int(b):
                return None, f"Karte {n} hat weniger freien Speicher als bei der Messung"
        g = d["wahl"]["gewaehlt"]
        if not g["karten"] or len(g["karten"]) != len(g["schichten"]):
            return None, "gemerkte Wahl unvollständig"
    except FileNotFoundError:
        return None, "noch nicht gemessen"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as f:
        return None, f"gemerkte Wahl nicht lesbar ({type(f).__name__})"
    return {**d["wahl"], "gemessen_am": d["zeit"]}, "gemerkt"
