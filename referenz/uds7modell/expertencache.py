"""Expertencache der Karte simulieren und bewerten („BF16 wie Q3“): Verdrängung, Vorabladen nach Kontext, Cachegröße.

Grundlage sind Routing-Spuren (je Zeile und Schicht die gewählten Experten, dazu die Vorhersage des Routers der Schicht s+d aus dem
Residual nach Schicht s, `m5_spuren`-Format: `j` [T, L, k], `w`, `phase` 0 Prompt / 1 Erzeugen, `v1`..`v3` [T, L, 32], 255 = keine).
Gerechnet wird ohne Karte; Ergebnis sind Treffer, Fehlgriffe und Bytes je Token je Verfahren, dazu eine Zeitrechnung gegen die
Busbandbreite.

Verfahren der Verdrängung (`VERFAHREN`):
- ``classlru``: Nachbau von upstream llama.cpp b13146 `moe_cache_lru` (src/llama-moe-cache.cpp): eine LRU-Liste je Häufigkeitsklasse,
  CRF = Nutzungen mit Halbwertszeit (Vorgabe 128 Token, Uhr je Schicht, +n_tokens je Planung), Klasse = floor(log2 CRF) (höchstens 7),
  Opfer: leerer Platz, sonst je Klasse der älteste nicht gewählte Platz mit größtem Alter/2^Klasse; Fehlgriffe in Expertenreihenfolge.
  Abweichung vom Original: die Klasse kommt aus `math.frexp` (exakt), upstream aus `log2f` (rundet knapp unter 2^c auf, siehe
  `device_tables`); die CRF wird in doppelter Genauigkeit gerechnet und als float32 abgelegt.
- ``lru``: reine LRU über alle Schichten.
- ``zerfall``: kleinste zerfallende Nutzungszahl (Halbwertszeit H Token, globale Token-Uhr), bei Gleichstand die ältere.
- ``kontextgewicht``: kleinste zerfallende Summe der Router-Gewichte (Halbwertszeit H).
- ``belady``: kennt die Zukunft (MIN), nicht baubar, nur Obergrenze.

Vorabladen (`Vorab`): am Anfang der Schicht s (das Residual nach s-1 liegt vor) lädt der Cache für die Zielschicht s-1+d die top-m
Experten der Vorhersage der Tiefe d, die nicht im Cache liegen; danach plant er die Schicht s. Art ``nutzung`` zählt das wie eine
Nutzung (CRF +1, ohne die Uhr zu stellen) -- das entspricht einer zweiten Suche im Graphen mit den vorhergesagten IDs; Art ``kalt``
legt sie ohne CRF an das alte Ende der Klasse 0 (erstes Opfer, wenn sie nicht gebraucht werden). Oder `fenster`: die m häufigsten
Experten der Schicht in den letzten Erzeugen-Schritten (nur Python). Gezählt werden geladene, genutzte (Treffer vor der Verdrängung)
und verworfene Vorabladungen.

Native Fassung: eigene kleine Bibliothek `uds7_expertencache` (getrennt vom Inferenz-Host; `nativ_expertencache/`,
`uds7_ec_*`, Fassung `EC_FASSUNG`), optional geladen über `nativ_bibliothek`, für classlru und lru mit Vorabladen
nach Tiefen, Zähler bitgleich mit dieser Referenz (`simulieren(..., nativ=...)`). `zerfall`, `kontextgewicht`, `fenster` (im Raster
vom 15.12.2026 ohne Gewinn) und `belady` (nicht baubar) bleiben Python.

Zählweise wie upstream (`stats_small`/`stats_large`): je Planung zählen die eindeutigen Experten einer Schicht; Rechenschritte bis
8 Token zählen „klein“, 9 bis 32 Token „gross“ (beide füllen den Cache), mehr als 32 Token laufen nicht durch den Cache."""
from __future__ import annotations

import heapq
import json
import math
from array import array
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from uds7modell.fehler import Uds7ModellFehler

SCHEMA = "zenith.uds7modell.expertencache/1"
#: upstream b13146: Planungen bis 8 Token zählen „klein“ (Suche im Graphen), bis 32 Token nutzen den Cache, darüber nicht
MAX_KLEIN = 8
MAX_STAPEL = 32
#: Ein BF16-Experte von Qwen3.6-35B-A3B (gate, up, down je 512 x 2048, 2 Byte): 6.291.456 B; gemessen 12.12.: bytes_geladen/fehlgriffe
EXPERTE_BYTES_QWEN36_BF16 = 3 * 512 * 2048 * 2
VERFAHREN = ("classlru", "lru", "zerfall", "kontextgewicht", "belady")
VORAB_ARTEN = ("nutzung", "kalt")
KEINE = 255


# ---------------------------------------------------------------------------------------------------------------------------- Spuren
@dataclass
class Spur:
    """Eine Anfrage: `j` [T, L, k] gewählte Experten, `w` [T, L, k] Gewichte, `phase` [T], `v` {d: [T, L, 32]} Vorhersagen."""
    name: str
    j: np.ndarray
    w: np.ndarray
    phase: np.ndarray
    v: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def prompt(self) -> np.ndarray:
        return np.nonzero(self.phase == 0)[0]

    @property
    def erzeugen(self) -> np.ndarray:
        return np.nonzero(self.phase == 1)[0]


def spur_laden(pfad: str | Path, name: str | None = None) -> Spur:
    """Eine Spur aus einer `.npz` mit Routingdaten."""
    p = Path(pfad)
    if not p.is_file():
        raise Uds7ModellFehler(f"Spur fehlt: {p}")
    z = np.load(p)
    for f in ("j", "phase"):
        if f not in z.files:
            raise Uds7ModellFehler(f"Spur {p.name}: Feld {f} fehlt")
    j = z["j"].astype(np.int32)
    if j.ndim != 3:
        raise Uds7ModellFehler(f"Spur {p.name}: j hat {j.ndim} Achsen statt 3")
    w = z["w"].astype(np.float32) if "w" in z.files else np.full(j.shape, 1.0 / j.shape[2], np.float32)
    v = {int(k[1:]): z[k] for k in z.files if k.startswith("v") and k[1:].isdigit()}
    return Spur(name or p.stem, j, w, z["phase"].astype(np.int8), v)


def spuren_laden(ordner: str | Path) -> dict[int, Spur]:
    """Alle `spur-NN-*.npz` eines Ordners, Schlüssel NN."""
    o = Path(ordner)
    aus = {int(p.name[5:7]): spur_laden(p, p.stem[8:]) for p in sorted(o.glob("spur-*.npz"))}
    if not aus:
        raise Uds7ModellFehler(f"keine Spuren in {o}")
    return aus


@dataclass
class Schritt:
    """Ein Rechenschritt: `ids` [L, n_tokens*k], `n_tokens`, Abschnitt (für Zähler je Antwort), Vorhersage je Tiefe [L, 32] oder None,
    Gewichte [L, n_tokens*k]."""
    ids: np.ndarray
    n_tokens: int
    abschnitt: str
    vorhersage: dict[int, np.ndarray] | None
    gewichte: np.ndarray


def schritte_einer_spur(s: Spur, abschnitt: str, *, n_erzeugen: int | None = None, prompt: bool = True) -> list[Schritt]:
    """Der Prompt als ein Schritt (wie llama.cpp mit n_ubatch >= Promptlänge), dann je erzeugtem Token ein Schritt (höchstens
    `n_erzeugen`)."""
    aus: list[Schritt] = []
    p = s.prompt
    if prompt and len(p):
        ids = s.j[p].transpose(1, 0, 2).reshape(s.j.shape[1], -1)
        gw = s.w[p].transpose(1, 0, 2).reshape(s.j.shape[1], -1)
        aus.append(Schritt(ids, len(p), abschnitt + ":prompt", None, gw))
    e = s.erzeugen
    if n_erzeugen is not None:
        if n_erzeugen > len(e):
            raise Uds7ModellFehler(f"Spur {s.name}: {n_erzeugen} Erzeugen-Schritte verlangt, {len(e)} vorhanden")
        e = e[:n_erzeugen]
    for t in e:
        aus.append(Schritt(s.j[t], 1, abschnitt, {d: x[t] for d, x in s.v.items()}, s.w[t]))
    return aus


#: Messung 11.12.2026 (Kartenfenster BF16-1, `bf16_kind.py ggml`): Logits-Lauf bench1 mit 21 Token, dann je Wiederholung
#: bench1 113 Token (stop), bench2 128 (length), bench3 3 (stop). Erzeugen-Schritte: stop = Token, length = Token - 1.
BF16_1_FOLGE = (("logits", 1, 20), ("w0-bench1", 1, 113), ("w0-bench2", 2, 127), ("w0-bench3", 3, 3),
                ("w1-bench1", 1, 113), ("w1-bench2", 2, 127), ("w1-bench3", 3, 3))


def folge_bf16_1(spuren: dict[int, Spur]) -> list[Schritt]:
    """Die Folge der Messung BF16-1 (11.12.2026) aus den Spuren bench1..3: Prompts mit mehr als 32 Token laufen nicht durch den
    Cache, die von bench2 (26) und bench3 (29) zählen „gross“."""
    aus: list[Schritt] = []
    for name, nr, n in BF16_1_FOLGE:
        aus += schritte_einer_spur(spuren[nr], name, n_erzeugen=n)
    return aus


def folge_spuren(spuren: dict[int, Spur], nummern: Iterable[int]) -> list[Schritt]:
    """Die Anfragen `nummern` nacheinander, je ganz (Prompt und alle Erzeugen-Zeilen)."""
    aus: list[Schritt] = []
    for nr in nummern:
        aus += schritte_einer_spur(spuren[nr], f"{nr:02d}-{spuren[nr].name}")
    return aus


# ------------------------------------------------------------------------------------------------------------------------ Verfahren
class _Basis:
    """Gemeinsam: Zähler der Vorabladungen je Platz/Schlüssel."""

    def __init__(self, slots: int, n_schicht: int, n_experte: int) -> None:
        if slots <= 0:
            raise Uds7ModellFehler(f"Cache mit {slots} Plätzen")
        self.n_slots, self.n_schicht, self.n_experte = int(slots), int(n_schicht), int(n_experte)
        self.vorab_offen: set[int] = set()   # vorab geladene Schlüssel, noch nicht genutzt
        self.vorab_genutzt = 0
        self.vorab_verworfen = 0

    def _treffer_vorab(self, key: int) -> None:
        if key in self.vorab_offen:
            self.vorab_offen.discard(key)
            self.vorab_genutzt += 1

    def _raus(self, key: int) -> None:
        if key in self.vorab_offen:
            self.vorab_offen.discard(key)
            self.vorab_verworfen += 1


class ClassLRU(_Basis):
    """Nachbau von upstream `moe_cache_lru` (llama.cpp b13146), Slots über alle Schichten einer Gruppe."""
    N_KLASSEN = 8

    def __init__(self, slots: int, n_schicht: int, n_experte: int, halbwertszeit: float = 128.0) -> None:
        super().__init__(slots, n_schicht, n_experte)
        self.hwz = float(halbwertszeit)
        n = self.n_slots
        self.leer = n
        self.slot_map = [array("i", [n]) * n_experte for _ in range(n_schicht)]
        self.key_of = array("i", [-1]) * n
        self.prev = array("i", range(-1, n - 1))
        self.next = array("i", list(range(1, n)) + [-1])
        self.head = [-1] * self.N_KLASSEN
        self.tail = [-1] * self.N_KLASSEN
        self.head[0], self.tail[0] = 0, n - 1
        self.list_of = array("b", [0]) * n
        self.n_filled = 0
        self.crf = array("f", [0.0]) * (n_schicht * n_experte)
        self.last_use = array("q", [-1]) * (n_schicht * n_experte)
        self.clock = [0] * n_schicht
        self.seen = array("I", [0]) * n_experte
        self.seen_gen = 0
        self._zerfall: dict[int, float] = {}

    # -- Listen
    def _move(self, s: int, c: int) -> None:
        von = self.list_of[s]
        if von == c and s == self.tail[von]:
            return
        p, nx = self.prev[s], self.next[s]
        if p >= 0:
            self.next[p] = nx
        else:
            self.head[von] = nx
        if nx >= 0:
            self.prev[nx] = p
        else:
            self.tail[von] = p
        self.prev[s] = self.tail[c]
        self.next[s] = -1
        if self.tail[c] >= 0:
            self.next[self.tail[c]] = s
        else:
            self.head[c] = s
        self.tail[c] = s
        self.list_of[s] = c

    def _move_alt(self, s: int, c: int) -> None:
        """Platz s an das alte Ende (Kopf) der Liste c (Vorabladen „kalt“)."""
        self._move(s, c)
        if self.head[c] == s:
            return
        p = self.prev[s]          # s ist jetzt tail[c]
        self.next[p] = -1
        self.tail[c] = p
        self.prev[s] = -1
        self.next[s] = self.head[c]
        self.prev[self.head[c]] = s
        self.head[c] = s

    def _decay(self, d: int) -> float:
        x = self._zerfall.get(d)
        if x is None:
            x = math.exp2(-d / self.hwz)
            if len(self._zerfall) < 65536:
                self._zerfall[d] = x
        return x

    def _klasse(self, key: int) -> int:
        x = self.crf[key]
        if x < 1.0:
            return 0
        return min(self.N_KLASSEN - 1, math.frexp(x)[1] - 1)

    def _use(self, il: int, key: int) -> None:
        lu = self.last_use[key]
        d = self.clock[il] - lu if lu >= 0 else self.clock[il] + 1
        self.crf[key] = math.fma(self.crf[key], self._decay(d) if lu >= 0 else 0.0, 1.0)
        self.last_use[key] = self.clock[il]

    def _is_selected(self, il: int, key: int) -> bool:
        return key >= 0 and key // self.n_experte == il and self.seen[key % self.n_experte] == self.seen_gen

    def _victim(self, il: int) -> int:
        res, res_score = -1, -1.0
        for c in range(self.N_KLASSEN):
            s = self.head[c]
            while s >= 0 and self._is_selected(il, self.key_of[s]):
                s = self.next[s]
            if s < 0:
                continue
            key = self.key_of[s]
            if key < 0:
                return s
            score = math.ldexp(float(self.clock[key // self.n_experte] - self.last_use[key]), -c)
            if score > res_score:
                res, res_score = s, score
        if res < 0:
            raise Uds7ModellFehler("Expertencache: kein Opfer (alle Plätze gewählt)")
        return res

    def _sehen(self, experten: Iterable[int]) -> list[int]:
        self.seen_gen += 1
        uniq: list[int] = []
        for e in experten:
            e = int(e)
            if not 0 <= e < self.n_experte:
                raise Uds7ModellFehler(f"Experte {e} außerhalb 0..{self.n_experte - 1}")
            if self.seen[e] != self.seen_gen:
                self.seen[e] = self.seen_gen
                uniq.append(e)
        return uniq

    def _einsetzen(self, il: int, e: int) -> int:
        s = self._victim(il)
        alt = self.key_of[s]
        if alt >= 0:
            self.slot_map[alt // self.n_experte][alt % self.n_experte] = self.leer
            self._raus(alt)
        else:
            self.n_filled += 1
        key = il * self.n_experte + e
        self.key_of[s] = key
        self.slot_map[il][e] = s
        return s

    def enthaelt(self, il: int, e: int) -> bool:
        return self.slot_map[il][e] < self.n_slots

    def planen(self, il: int, ids: Sequence[int], n_tokens: int) -> tuple[int, list[int]]:
        uniq = self._sehen(ids)
        if len(uniq) > self.n_slots:
            raise Uds7ModellFehler(f"Schicht {il}: {len(uniq)} Experten, Cache hat {self.n_slots} Plätze")
        sm = self.slot_map[il]
        treffer, fehl = 0, []
        for e in uniq:
            key = il * self.n_experte + e
            self._use(il, key)
            if sm[e] < self.n_slots:
                self._move(sm[e], self._klasse(key))
                self._treffer_vorab(key)
                treffer += 1
            else:
                fehl.append(e)
        fehl.sort()
        for e in fehl:
            s = self._einsetzen(il, e)
            self._move(s, self._klasse(il * self.n_experte + e))
        self.clock[il] += int(n_tokens)
        return treffer, fehl

    def vorab(self, il: int, experten: Sequence[int], art: str = "nutzung") -> list[int]:
        uniq = self._sehen(experten)
        neu = sorted(e for e in uniq if self.slot_map[il][e] >= self.n_slots)
        for e in neu:
            key = il * self.n_experte + e
            s = self._einsetzen(il, e)
            if art == "nutzung":
                self._use(il, key)
                self._move(s, self._klasse(key))
            else:
                self._move_alt(s, 0)
            self.vorab_offen.add(key)
        return neu


class LRU(_Basis):
    """Reine LRU über alle Schichten (Schlüssel Schicht*n_experte+e)."""

    def __init__(self, slots: int, n_schicht: int, n_experte: int) -> None:
        super().__init__(slots, n_schicht, n_experte)
        self.d: OrderedDict[int, None] = OrderedDict()

    def enthaelt(self, il: int, e: int) -> bool:
        return il * self.n_experte + e in self.d

    def _platz(self, geschuetzt: set[int]) -> None:
        while len(self.d) >= self.n_slots:
            for k in self.d:
                if k not in geschuetzt:
                    del self.d[k]
                    self._raus(k)
                    break
            else:
                raise Uds7ModellFehler("Expertencache: kein Opfer (alle Plätze gewählt)")

    def planen(self, il: int, ids: Sequence[int], n_tokens: int) -> tuple[int, list[int]]:
        uniq = list(dict.fromkeys(int(x) for x in ids))
        if len(uniq) > self.n_slots:
            raise Uds7ModellFehler(f"Schicht {il}: {len(uniq)} Experten, Cache hat {self.n_slots} Plätze")
        sel = {il * self.n_experte + e for e in uniq}
        treffer, fehl = 0, []
        for e in uniq:
            k = il * self.n_experte + e
            if k in self.d:
                self.d.move_to_end(k)
                self._treffer_vorab(k)
                treffer += 1
            else:
                fehl.append(e)
        for e in sorted(fehl):
            self._platz(sel)
            self.d[il * self.n_experte + e] = None
        return treffer, fehl

    def vorab(self, il: int, experten: Sequence[int], art: str = "nutzung") -> list[int]:
        uniq = list(dict.fromkeys(int(x) for x in experten))
        sel = {il * self.n_experte + e for e in uniq}
        neu = sorted(e for e in uniq if il * self.n_experte + e not in self.d)
        for e in neu:
            k = il * self.n_experte + e
            self._platz(sel)
            self.d[k] = None
            if art == "kalt":
                self.d.move_to_end(k, last=False)
            self.vorab_offen.add(k)
        return neu


class Bewertet(_Basis):
    """Verdrängt die kleinste zerfallende Bewertung (Halbwertszeit `hwz` Token der globalen Uhr): `zerfall` zählt Nutzungen,
    `kontextgewicht` summiert die Router-Gewichte. Vergleich über den zeitfesten Schlüssel log2(Wert) + t/hwz (Halde mit Fassungen)."""

    def __init__(self, slots: int, n_schicht: int, n_experte: int, halbwertszeit: float = 128.0, gewicht: bool = False) -> None:
        super().__init__(slots, n_schicht, n_experte)
        self.hwz, self.gewicht = float(halbwertszeit), bool(gewicht)
        self.uhr = 0
        self.wert: dict[int, tuple[float, int]] = {}      # Schlüssel -> (Wert, Zeit der letzten Änderung)
        self.drin: dict[int, int] = {}                    # Schlüssel im Cache -> Fassung
        self.halde: list[tuple[float, int, int]] = []

    def enthaelt(self, il: int, e: int) -> bool:
        return il * self.n_experte + e in self.drin

    def _rang(self, k: int) -> float:
        w, t = self.wert[k]
        return math.log2(w) + t / self.hwz if w > 0 else -1e300 + t

    def _nutzen(self, k: int, plus: float) -> None:
        w, t = self.wert.get(k, (0.0, self.uhr))
        self.wert[k] = (w * math.exp2(-(self.uhr - t) / self.hwz) + plus, self.uhr)
        if k in self.drin:
            self.drin[k] += 1
            heapq.heappush(self.halde, (self._rang(k), self.drin[k], k))

    def _platz(self, geschuetzt: set[int]) -> None:
        zurueck = []
        while len(self.drin) >= self.n_slots:
            if not self.halde:
                raise Uds7ModellFehler("Expertencache: kein Opfer (alle Plätze gewählt)")
            r, f, k = heapq.heappop(self.halde)
            if self.drin.get(k) != f:
                continue
            if k in geschuetzt:
                zurueck.append((r, f, k))
                continue
            del self.drin[k]
            self._raus(k)
        for x in zurueck:
            heapq.heappush(self.halde, x)

    def _rein(self, k: int) -> None:
        self.drin[k] = 0
        if k not in self.wert:
            self.wert[k] = (0.0, self.uhr)
        heapq.heappush(self.halde, (self._rang(k), 0, k))

    def planen(self, il: int, ids: Sequence[int], n_tokens: int, gewichte: Sequence[float] | None = None) -> tuple[int, list[int]]:
        plus: dict[int, float] = {}
        for i, x in enumerate(ids):
            e = int(x)
            plus[e] = plus.get(e, 0.0) + (float(gewichte[i]) if self.gewicht and gewichte is not None else 1.0)
        uniq = list(plus)
        if len(uniq) > self.n_slots:
            raise Uds7ModellFehler(f"Schicht {il}: {len(uniq)} Experten, Cache hat {self.n_slots} Plätze")
        sel = {il * self.n_experte + e for e in uniq}
        treffer, fehl = 0, []
        for e in uniq:
            k = il * self.n_experte + e
            if k in self.drin:
                self._treffer_vorab(k)
                treffer += 1
            else:
                fehl.append(e)
        for e in sorted(fehl):
            self._platz(sel)
            self._rein(il * self.n_experte + e)
        for e in uniq:
            self._nutzen(il * self.n_experte + e, plus[e])
        if il == self.n_schicht - 1:
            self.uhr += int(n_tokens)
        return treffer, fehl

    def vorab(self, il: int, experten: Sequence[int], art: str = "nutzung") -> list[int]:
        uniq = list(dict.fromkeys(int(x) for x in experten))
        sel = {il * self.n_experte + e for e in uniq}
        neu = sorted(e for e in uniq if il * self.n_experte + e not in self.drin)
        for e in neu:
            k = il * self.n_experte + e
            self._platz(sel)
            self._rein(k)
            if art == "nutzung":
                self._nutzen(k, 1.0 if not self.gewicht else 1.0 / 8)
            self.vorab_offen.add(k)
        return neu


def verfahren_neu(art: str, slots: int, n_schicht: int, n_experte: int, **kw: Any) -> Any:
    """Ein Verdrängungsverfahren nach Name (ohne `belady`, das läuft über `simulieren_belady`)."""
    if art == "classlru":
        return ClassLRU(slots, n_schicht, n_experte, halbwertszeit=float(kw.get("halbwertszeit", 128.0)))
    if art == "lru":
        return LRU(slots, n_schicht, n_experte)
    if art in ("zerfall", "kontextgewicht"):
        return Bewertet(slots, n_schicht, n_experte, halbwertszeit=float(kw.get("halbwertszeit", 128.0)),
                        gewicht=art == "kontextgewicht")
    raise Uds7ModellFehler(f"Verfahren {art!r}: erlaubt {', '.join(v for v in VERFAHREN if v != 'belady')}")


# ---------------------------------------------------------------------------------------------------------------------- Simulation
@dataclass(frozen=True)
class Vorab:
    """Vorabladen: Tiefe(n) d der Router-Vorhersage (am Anfang der Schicht s liegt das Residual nach s-1 vor, daraus die Vorhersage
    für die Schicht s-1+d), top-m je Tiefe, Art (`nutzung`/`kalt`); oder `fenster` > 0: die m häufigsten Experten der Schicht in den
    letzten `fenster` Erzeugen-Schritten (Kontextfenster, ohne Router)."""
    tiefen: tuple[int, ...] = (1,)
    m: int = 8
    art: str = "nutzung"
    fenster: int = 0

    def __post_init__(self) -> None:
        if any(int(d) < 1 for d in self.tiefen) or (not self.tiefen and int(self.fenster) <= 0):
            raise Uds7ModellFehler(f"Vorab: Tiefen {self.tiefen} (je mindestens 1) oder fenster > 0")
        if self.tiefen and int(self.fenster) > 0:
            raise Uds7ModellFehler("Vorab: entweder Tiefen (Router) oder fenster (Häufigkeit), nicht beides")
        if not 1 <= int(self.m) <= 32:
            raise Uds7ModellFehler(f"Vorab: m {self.m} (1..32)")
        if self.art not in VORAB_ARTEN:
            raise Uds7ModellFehler(f"Vorab: Art {self.art!r} ({' oder '.join(VORAB_ARTEN)})")

    @property
    def name(self) -> str:
        if self.fenster:
            return f"fenster{self.fenster}_m{self.m}_{self.art}"
        return f"d{'+'.join(str(d) for d in self.tiefen)}_m{self.m}_{self.art}"


def _art_des_schritts(n_tokens: int) -> str:
    return "klein" if n_tokens <= MAX_KLEIN else ("gross" if n_tokens <= MAX_STAPEL else "ohne")


def _leer_zaehler() -> dict[str, int]:
    return {"schritte": 0, "token": 0, "treffer": 0, "fehlgriffe": 0, "vorab": 0}


def simulieren(folge: Sequence[Schritt], verfahren: str, slots: int, *, vorab: Vorab | None = None, experte_bytes: int =
               EXPERTE_BYTES_QWEN36_BF16, je_schicht: bool = False, **kw: Any) -> dict[str, Any]:
    """Die Folge durch den Cache: Zähler „klein“ und „gross“ (wie upstream), je Abschnitt, Vorabladungen und Bytes je Token.
    Vorabgeladen wird nur in Schritten „klein“ (Erzeugen): am Anfang der Schicht s (Residual nach s-1 liegt vor) für die Zielschicht
    s-1+d jeder Tiefe d, dann plant der Cache die Schicht s. `je_schicht`: zusätzlich `schichtzaehler` [Schritte klein, L, 4] mit
    (Treffer, Fehlgriffe, Vorabladungen für diese Zielschicht, davon ausgelöst eine Schicht früher oder mehr) für `zeitlinie`."""
    if verfahren == "belady":
        if vorab is not None:
            raise Uds7ModellFehler("belady: ohne Vorabladen (kennt die Zukunft ohnehin)")
        return simulieren_belady(folge, slots, experte_bytes=experte_bytes)
    if not folge:
        raise Uds7ModellFehler("leere Folge")
    nativ = kw.pop("nativ", None)
    if nativ:
        return _simulieren_nativ(folge, verfahren, slots, vorab, experte_bytes, je_schicht, nativ, kw)
    n_schicht = int(folge[0].ids.shape[0])
    n_experte = int(kw.pop("n_experte", 256))
    c = verfahren_neu(verfahren, slots, n_schicht, n_experte, **kw)
    zaehler = {"klein": _leer_zaehler(), "gross": _leer_zaehler(), "ohne": _leer_zaehler()}
    je_abschnitt: dict[str, dict[str, int]] = {}
    schichtzaehler: list[np.ndarray] = []
    fenster: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(n_schicht)]   # Experte -> Zahl im Fenster
    verlauf: list[list[np.ndarray]] = [[] for _ in range(n_schicht)]
    for st in folge:
        art = _art_des_schritts(st.n_tokens)
        z, za = zaehler[art], je_abschnitt.setdefault(st.abschnitt, _leer_zaehler())
        for x in (z, za):
            x["schritte"] += 1
            x["token"] += st.n_tokens
        if art == "ohne":
            continue
        sz = np.zeros((n_schicht, 4), np.int32) if art == "klein" else None
        for il in range(n_schicht):
            if vorab is not None and art == "klein":
                ziele: list[tuple[int, list[int]]] = []
                if vorab.fenster:
                    zz = fenster[il]
                    if zz:
                        ziele.append((il, [e for e, _ in sorted(zz.items(), key=lambda x: (-x[1], x[0]))[:vorab.m]]))
                elif st.vorhersage is not None:
                    for d in vorab.tiefen:
                        ziel = il - 1 + d
                        v = st.vorhersage.get(d)
                        if v is not None and 0 <= ziel < n_schicht:
                            ziele.append((ziel, [int(e) for e in v[ziel, :vorab.m] if int(e) != KEINE]))
                for ziel, kand in ziele:
                    if kand:
                        n_v = len(c.vorab(ziel, kand, vorab.art))
                        z["vorab"] += n_v
                        za["vorab"] += n_v
                        if sz is not None:
                            sz[ziel, 2] += n_v
                            if ziel > il:
                                sz[ziel, 3] += n_v
            ids = st.ids[il].tolist()
            if isinstance(c, Bewertet):
                t, f = c.planen(il, ids, st.n_tokens, st.gewichte[il].tolist())
            else:
                t, f = c.planen(il, ids, st.n_tokens)
            for x in (z, za):
                x["treffer"] += t
                x["fehlgriffe"] += len(f)
            if sz is not None:
                sz[il, 0] += t
                sz[il, 1] += len(f)
            if vorab is not None and vorab.fenster and art == "klein":
                zz, vl = fenster[il], verlauf[il]
                neu = np.unique(st.ids[il])
                vl.append(neu)
                for e in neu.tolist():
                    zz[e] = zz.get(e, 0) + 1
                if len(vl) > vorab.fenster:
                    for e in vl.pop(0).tolist():
                        zz[e] -= 1
                        if zz[e] == 0:
                            del zz[e]
        if sz is not None and je_schicht:
            schichtzaehler.append(sz)
    aus = _ergebnis(verfahren, slots, vorab, zaehler, je_abschnitt, experte_bytes,
                    {"genutzt": c.vorab_genutzt, "verworfen": c.vorab_verworfen, "offen": len(c.vorab_offen)}, kw)
    if je_schicht:
        aus["schichtzaehler"] = np.stack(schichtzaehler) if schichtzaehler else np.zeros((0, n_schicht, 4), np.int32)
    return aus


#: Fassung der Schnittstelle der Bibliothek uds7_expertencache (uds7_ec_fassung)
EC_FASSUNG = 1
EC_NAMEN = {"win32": "uds7_expertencache.dll", "darwin": "libuds7_expertencache.dylib"}
EC_SONST = "libuds7_expertencache.so"
#: Umgebungsvariable mit dem Pfad der Bibliothek
EC_UMGEBUNG = "UDS7_EXPERTENCACHE_LIB"
_NATIV: dict[str, Any] = {}


def nativ_bibliothek(pfad: str | Path | None = None) -> Any:
    """Die Bibliothek `uds7_expertencache` laden (Werkzeug, erst beim Aufruf; ohne llama.cpp und ohne Karte). Kandidaten: `pfad`,
    Umgebung UDS7_EXPERTENCACHE_LIB, `_nativ` im Paket. Ohne Bibliothek bleibt der Python-Weg (`simulieren` ohne `nativ`)."""
    import ctypes as c
    import os
    import sys

    schluessel = str(pfad or "")
    if schluessel in _NATIV:
        return _NATIV[schluessel]
    gruende = []
    kandidaten = [Path(w) for w in (pfad, os.environ.get(EC_UMGEBUNG)) if w]
    kandidaten.append(Path(__file__).resolve().parent / "_nativ" / EC_NAMEN.get(sys.platform, EC_SONST))
    for k in dict.fromkeys(kandidaten):
        if not k.is_file():
            gruende.append(f"{k}: fehlt")
            continue
        try:
            lib = c.CDLL(str(k))
        except OSError as f:
            gruende.append(f"{k}: {f}")
            continue
        if not hasattr(lib, "uds7_ec_fassung"):
            gruende.append(f"{k}: ohne uds7_ec_fassung")
            continue
        lib.uds7_ec_fassung.restype = c.c_int32
        if lib.uds7_ec_fassung() != EC_FASSUNG:
            gruende.append(f"{k}: Fassung {lib.uds7_ec_fassung()} statt {EC_FASSUNG}")
            continue
        break
    else:
        raise Uds7ModellFehler("Expertencache nativ: Bibliothek uds7_expertencache nicht gefunden: " + "; ".join(gruende))
    P, I32, I32P = c.c_void_p, c.c_int32, c.POINTER(c.c_int32)
    for name, rueck, args in (("uds7_ec_fehler", c.c_char_p, []), ("uds7_ec_neu", P, [I32, I32, I32, I32, c.c_double]),
                              ("uds7_ec_frei", None, [P]), ("uds7_ec_planen", I32, [P, I32, I32P, I32, I32, I32P, I32P]),
                              ("uds7_ec_vorab", I32, [P, I32, I32P, I32, I32, I32P]), ("uds7_ec_bilanz", None, [P, c.POINTER(c.c_int64)]),
                              ("uds7_ec_folge", I32, [P, I32, I32, I32P, I32P, P, P, I32P, I32, I32, I32, I32P])):
        f = getattr(lib, name)
        f.restype, f.argtypes = rueck, args
    lib._pfad = str(k)
    _NATIV[schluessel] = lib
    return lib


def _simulieren_nativ(folge: Sequence[Schritt], verfahren: str, slots: int, vorab: Vorab | None, experte_bytes: int, je_schicht: bool,
                      nativ: Any, kw: dict[str, Any]) -> dict[str, Any]:
    """`simulieren` über `uds7_ec_folge` (gleiches Ergebnis wie die Python-Referenz)."""
    import ctypes as c

    lib = nativ_bibliothek() if nativ is True else (nativ_bibliothek(nativ) if isinstance(nativ, (str, Path)) else nativ)
    if verfahren not in ("classlru", "lru"):
        raise Uds7ModellFehler(f"Expertencache nativ: Verfahren {verfahren!r} nur in Python (nativ: classlru, lru)")
    if vorab is not None and vorab.fenster:
        raise Uds7ModellFehler("Expertencache nativ: Vorabladen nach Fenster nur in Python")
    n_experte = int(kw.pop("n_experte", 256))
    unbekannt = set(kw) - ({"halbwertszeit"} if verfahren == "classlru" else set())
    if unbekannt:
        raise Uds7ModellFehler(f"Expertencache nativ: Parameter {sorted(unbekannt)} für {verfahren}")
    n_schicht = int(folge[0].ids.shape[0])
    k = int(folge[0].ids.shape[1] // folge[0].n_tokens)
    n_tokens = np.array([st.n_tokens for st in folge], np.int32)
    for st in folge:
        if st.ids.shape != (n_schicht, st.n_tokens * k):
            raise Uds7ModellFehler(f"Expertencache nativ: Schritt {st.abschnitt} hat ids {st.ids.shape} statt {(n_schicht, st.n_tokens * k)}")
    ids = np.ascontiguousarray(np.concatenate([np.ascontiguousarray(st.ids, np.int32).ravel() for st in folge]), np.int32)
    tiefen = np.array(vorab.tiefen if vorab is not None else (), np.int32)
    vh = hat = None
    if vorab is not None:
        vh = np.full((len(folge), len(tiefen), n_schicht, 32), KEINE, np.uint8)
        hat = np.zeros(len(folge), np.uint8)
        for i, st in enumerate(folge):
            if st.vorhersage is not None:
                hat[i] = 1
                for jd, d in enumerate(vorab.tiefen):
                    v = st.vorhersage.get(int(d))
                    if v is not None:
                        vh[i, jd] = v
    h = lib.uds7_ec_neu(0 if verfahren == "classlru" else 1, int(slots), n_schicht, n_experte, float(kw.get("halbwertszeit", 128.0)))
    if not h:
        raise Uds7ModellFehler(lib.uds7_ec_fehler().decode("utf-8", "replace"))
    try:
        z = np.zeros((len(folge), n_schicht, 4), np.int32)
        I32P = c.POINTER(c.c_int32)
        r = lib.uds7_ec_folge(h, len(folge), k, n_tokens.ctypes.data_as(I32P), ids.ctypes.data_as(I32P),
                             vh.ctypes.data if vh is not None else None, hat.ctypes.data if hat is not None else None,
                             tiefen.ctypes.data_as(I32P) if len(tiefen) else None, len(tiefen), int(vorab.m) if vorab else 0,
                             (1 if vorab.art == "kalt" else 0) if vorab else 0, z.ctypes.data_as(I32P))
        if r != 0:
            raise Uds7ModellFehler(f"Expertencache nativ: {lib.uds7_ec_fehler().decode('utf-8', 'replace')} ({r})")
        bil = (c.c_int64 * 3)()
        lib.uds7_ec_bilanz(h, bil)
    finally:
        lib.uds7_ec_frei(h)
    zaehler = {"klein": _leer_zaehler(), "gross": _leer_zaehler(), "ohne": _leer_zaehler()}
    je_abschnitt: dict[str, dict[str, int]] = {}
    for i, st in enumerate(folge):
        art = _art_des_schritts(st.n_tokens)
        s = z[i].sum(axis=0)
        for x in (zaehler[art], je_abschnitt.setdefault(st.abschnitt, _leer_zaehler())):
            x["schritte"] += 1
            x["token"] += st.n_tokens
            x["treffer"] += int(s[0])
            x["fehlgriffe"] += int(s[1])
            x["vorab"] += int(s[2])
    aus = _ergebnis(verfahren, slots, vorab, zaehler, je_abschnitt, experte_bytes,
                    {"genutzt": int(bil[0]), "verworfen": int(bil[1]), "offen": int(bil[2])}, kw)
    if je_schicht:
        klein = [i for i, st in enumerate(folge) if _art_des_schritts(st.n_tokens) == "klein"]
        aus["schichtzaehler"] = z[klein] if klein else np.zeros((0, n_schicht, 4), np.int32)
    aus["nativ"] = str(getattr(lib, "_pfad", ""))
    return aus


def _ergebnis(verfahren: str, slots: int, vorab: Vorab | None, zaehler: dict[str, dict[str, int]],
              je_abschnitt: dict[str, dict[str, int]], experte_bytes: int, vorab_bilanz: dict[str, int] | None,
              kw: dict[str, Any]) -> dict[str, Any]:
    def quote(z: dict[str, int]) -> float | None:
        n = z["treffer"] + z["fehlgriffe"]
        return round(z["treffer"] / n, 6) if n else None

    k = zaehler["klein"]
    tok = max(1, k["token"])
    aus: dict[str, Any] = {"verfahren": verfahren, "slots": int(slots), "cache_bytes": int(slots) * int(experte_bytes),
                           "parameter": {x: y for x, y in kw.items()}, "vorab": vorab.name if vorab else None,
                           "experte_bytes": int(experte_bytes)}
    for name, z in zaehler.items():
        aus[name] = {**z, "quote": quote(z), "fehlgriff_quote": (round(1 - quote(z), 6) if quote(z) is not None else None),
                     "bytes_fehlgriffe": z["fehlgriffe"] * experte_bytes, "bytes_vorab": z["vorab"] * experte_bytes}
    aus["je_token_klein"] = {"zugriffe": round((k["treffer"] + k["fehlgriffe"]) / tok, 3),
                             "fehlgriffe": round(k["fehlgriffe"] / tok, 3), "vorab": round(k["vorab"] / tok, 3),
                             "bytes_fehlgriffe": round(k["fehlgriffe"] * experte_bytes / tok),
                             "bytes_vorab": round(k["vorab"] * experte_bytes / tok),
                             "bytes_bus": round((k["fehlgriffe"] + k["vorab"]) * experte_bytes / tok)}
    if vorab_bilanz is not None and vorab is not None:
        aus["vorab_bilanz"] = {**vorab_bilanz, "genutzt_anteil": round(vorab_bilanz["genutzt"] / k["vorab"], 6) if k["vorab"] else None}
    aus["je_abschnitt"] = {a: {**z, "quote": quote(z)} for a, z in je_abschnitt.items()}
    return aus


def simulieren_belady(folge: Sequence[Schritt], slots: int, *, experte_bytes: int = EXPERTE_BYTES_QWEN36_BF16) -> dict[str, Any]:
    """MIN (Belady): verdrängt den Experten, der am spätesten wieder gebraucht wird (kennt die Zukunft; Obergrenze, nicht baubar).
    Gleiche Zählweise wie `simulieren`."""
    if not folge:
        raise Uds7ModellFehler("leere Folge")
    n_schicht = int(folge[0].ids.shape[0])
    n_experte = 256
    plaene: list[tuple[int, int, list[int], Schritt]] = []   # (position, schicht, uniq, schritt)
    pos = 0
    for st in folge:
        if _art_des_schritts(st.n_tokens) == "ohne":
            plaene.append((-1, -1, [], st))
            continue
        for il in range(n_schicht):
            plaene.append((pos, il, list(dict.fromkeys(int(x) for x in st.ids[il])), st))
            pos += 1
    unendlich = pos + 1
    naechste: dict[int, list[int]] = {}
    for p, il, uniq, _ in plaene:
        if p < 0:
            continue
        for e in uniq:
            naechste.setdefault(il * n_experte + e, []).append(p)
    zeiger = {k: 0 for k in naechste}
    drin: dict[int, int] = {}
    halde: list[tuple[int, int]] = []
    zaehler = {"klein": _leer_zaehler(), "gross": _leer_zaehler(), "ohne": _leer_zaehler()}
    je_abschnitt: dict[str, dict[str, int]] = {}
    letzter: Schritt | None = None
    for p, il, uniq, st in plaene:
        art = _art_des_schritts(st.n_tokens)
        if st is not letzter:
            letzter = st
            for x in (zaehler[art], je_abschnitt.setdefault(st.abschnitt, _leer_zaehler())):
                x["schritte"] += 1
                x["token"] += st.n_tokens
        if p < 0:
            continue
        z, za = zaehler[art], je_abschnitt[st.abschnitt]
        sel = {il * n_experte + e for e in uniq}
        for k in sel:
            zeiger[k] += 1
        fehl = [k for k in sel if k not in drin]
        t = len(sel) - len(fehl)
        for k in sel - set(fehl):
            nu = naechste[k][zeiger[k]] if zeiger[k] < len(naechste[k]) else unendlich
            drin[k] = nu
            heapq.heappush(halde, (-nu, k))
        for k in fehl:
            while len(drin) >= slots:
                zurueck = []
                while True:
                    nu, kk = heapq.heappop(halde)
                    if drin.get(kk) == -nu and kk not in sel:
                        del drin[kk]
                        break
                    if drin.get(kk) == -nu:
                        zurueck.append((nu, kk))
                for x in zurueck:
                    heapq.heappush(halde, x)
            nu = naechste[k][zeiger[k]] if zeiger[k] < len(naechste[k]) else unendlich
            drin[k] = nu
            heapq.heappush(halde, (-nu, k))
        for x in (z, za):
            x["treffer"] += t
            x["fehlgriffe"] += len(fehl)
    return _ergebnis("belady", slots, None, zaehler, je_abschnitt, experte_bytes, None, {})


# ------------------------------------------------------------------------------------------------------------------- Zeitrechnung
#: Zeit je Token mit Expertencache, gemessen 12.12.2026 (ggml.py `MOE_CACHE_LINK_GBS`): t = 0,0278 s + 0,654 s*GB/s / Linkbandbreite,
#: durch Karte 1 (Gen4 x4, 7,88 GB/s) 9,04 und Karte 0 (Gen5 x8, 31,5 GB/s) 20,61 Token/s
T0_S_GEMESSEN = 0.0278
#: Host->Karte 0 gepinnt, 64 einzelne Experten (m5-bandbreite 10.12.2026): 26,642 GB/s
BUS_GBS_KARTE0_GEPINNT = 26.642


def zeit_je_token(bytes_fehlgriffe: float, bytes_vorab: float, *, t0_s: float, bus_gbs: float, mehrkosten_s: float = 0.0) -> dict[str, Any]:
    """Rechnung (keine Messung) je Token: heute laufen die Kopien der Fehlgriffe nicht neben dem Rechnen (Messung 12.12.: Zeit
    linear in 1/Bandbreite, Gleichung `T0_S_GEMESSEN`), also t = t0 + Fehlgriffe/Bus. Vorabgeladenes läuft neben dem Rechnen, solange der
    Bus es trägt: t = max(t0 + Mehrkosten + Fehlgriffe/Bus, (Fehlgriffe + Vorab)/Bus). `mehrkosten_s` = Zusatzzeit der Vorhersage im
    Graphen (nicht gemessen, als Parameter)."""
    if bus_gbs <= 0 or t0_s <= 0:
        raise Uds7ModellFehler("zeit_je_token: t0 und Bus müssen > 0 sein")
    bus = bus_gbs * 1e9
    t_f = bytes_fehlgriffe / bus
    t_v = bytes_vorab / bus
    t = max(t0_s + mehrkosten_s + t_f, t_f + t_v)
    return {"t0_ms": round(t0_s * 1e3, 3), "bus_fehlgriffe_ms": round(t_f * 1e3, 3), "bus_vorab_ms": round(t_v * 1e3, 3),
            "bus_gesamt_ms": round((t_f + t_v) * 1e3, 3), "ms_je_token": round(t * 1e3, 3), "token_je_s": round(1.0 / t, 2),
            "bus_ausgelastet": bool(t_f + t_v >= t0_s + mehrkosten_s + t_f)}


#: Anteil der Bytes je Schicht vor dem Router (Aufmerksamkeit, halbe Normen) an Schicht + 8 Experten + geteiltem Experten, gezählt
#: aus dem Manifest von qwen3.6-35b-a3b-bf16-uds7 (Mittel über 40 Schichten 0,5268; je Schicht 0,486..0,539) -- als Zeitanteil eine
#: Annahme (Zeit wie Bytes), kein Messwert
ANTEIL_VOR_ROUTER_BYTES = 0.5268
#: lm_head BF16 (1.017.118.720 B) als GEMV auf Karte 0, gemessen 10.12.2026 (m5-bandbreite, gemv_kopf_bf16): 2,429 ms
T_KOPF_S_GEMESSEN = 0.002429


def zeitlinie(schichtzaehler: np.ndarray, *, t0_s: float, c_s: float, anteil_vor: float = ANTEIL_VOR_ROUTER_BYTES,
              t_kopf_s: float = T_KOPF_S_GEMESSEN, zwei_durchgaenge: bool = False) -> dict[str, Any]:
    """Zeitrechnung je Erzeugen-Schritt auf Schichtebene (Rechnung, keine Messung). Je Schicht: Rechenzeit tau = (t0 - t_kopf)/L,
    davon `anteil_vor` vor der Suche (Aufmerksamkeit), der Rest für die Experten. Ein Bus (Kopien nacheinander, c_s je Experte):
    Vorabladungen für Schicht s gehen am Anfang der Schicht s (Tiefe 1) bzw. der Schicht davor (Tiefe >= 2) auf den Bus, die Fehlgriffe
    der Schicht s nach ihrer Suche. Ohne `zwei_durchgaenge` rechnen die Experten der Schicht erst, wenn alle ihre Kopien da sind --
    so verhält sich die Messung vom 12.12. (Zeit = t0 + Fehlgriffe * c, keine Überlappung); mit `zwei_durchgaenge` rechnen die Treffer
    schon während der Kopien der Fehlgriffe (upstream-Absicht, Obergrenze)."""
    sz = np.asarray(schichtzaehler)
    if sz.ndim != 3 or sz.shape[2] != 4:
        raise Uds7ModellFehler(f"zeitlinie: Schichtzähler mit Form {sz.shape} statt [Schritte, L, 4]")
    n_schritt, n_l = int(sz.shape[0]), int(sz.shape[1])
    if n_schritt == 0:
        raise Uds7ModellFehler("zeitlinie: keine Erzeugen-Schritte")
    tau = (t0_s - t_kopf_s) / n_l
    if tau <= 0 or c_s < 0 or not 0.0 <= anteil_vor <= 1.0:
        raise Uds7ModellFehler(f"zeitlinie: tau {tau}, c {c_s}, anteil_vor {anteil_vor}")
    t = bus = 0.0
    bus_belegt = warten = 0.0
    for k in range(n_schritt):
        fertig_vorab = [0.0] * (n_l + 1)
        for s in range(n_l):
            h, f, v, v_frueh = (int(x) for x in sz[k, s])
            start = t
            n_jetzt = v - v_frueh                                  # Tiefe 1: am Anfang dieser Schicht ausgelöst
            if n_jetzt:
                bus = max(bus, start) + n_jetzt * c_s
                fertig_vorab[s] = max(fertig_vorab[s], bus)
                bus_belegt += n_jetzt * c_s
            if s + 1 < n_l and sz[k, s + 1, 3]:                    # Tiefe >= 2 für die nächste Schicht
                n2 = int(sz[k, s + 1, 3])
                bus = max(bus, start) + n2 * c_s
                fertig_vorab[s + 1] = max(fertig_vorab[s + 1], bus)
                bus_belegt += n2 * c_s
            suche = start + anteil_vor * tau
            fertig_f = suche
            if f:
                bus = max(bus, suche) + f * c_s
                fertig_f = bus
                bus_belegt += f * c_s
            n = max(1, h + f)
            rest = (1.0 - anteil_vor) * tau
            bereit = max(suche, fertig_vorab[s])
            if zwei_durchgaenge:
                ende = max(bereit + rest * h / n, fertig_f) + rest * f / n
            else:
                ende = max(bereit, fertig_f) + rest
            warten += ende - (start + tau)
            t = ende
        t += t_kopf_s
    ms = t / n_schritt * 1e3
    return {"schritte": n_schritt, "ms_je_token": round(ms, 3), "token_je_s": round(1e3 / ms, 2),
            "warten_ms_je_token": round(warten / n_schritt * 1e3, 3), "bus_belegt_ms_je_token": round(bus_belegt / n_schritt * 1e3, 3),
            "parameter": {"t0_ms": round(t0_s * 1e3, 3), "c_ms": round(c_s * 1e3, 4), "anteil_vor": anteil_vor,
                          "t_kopf_ms": round(t_kopf_s * 1e3, 3), "zwei_durchgaenge": zwei_durchgaenge}}


def kalibrieren(je_abschnitt: dict[str, dict[str, int]], gemessen_s: dict[str, float], experte_bytes: int =
                EXPERTE_BYTES_QWEN36_BF16) -> dict[str, Any]:
    """Kleinste Quadrate t_abschnitt = Schritte * t0 + Fehlgriffe * c über die gemessenen Erzeugungszeiten je Abschnitt:
    t0 (s je Schritt ohne Fehlgriff) und c (s je Fehlgriff), dazu c als Bandbreite (Bytes je Fehlgriff / c)."""
    namen = [a for a in gemessen_s if a in je_abschnitt and je_abschnitt[a]["schritte"]]
    if len(namen) < 2:
        raise Uds7ModellFehler("kalibrieren: mindestens zwei Abschnitte mit Messzeit")
    a = np.array([[je_abschnitt[n]["schritte"], je_abschnitt[n]["fehlgriffe"]] for n in namen], dtype=np.float64)
    b = np.array([gemessen_s[n] for n in namen], dtype=np.float64)
    (t0, cf), *_ = np.linalg.lstsq(a, b, rcond=None)
    rest = b - a @ np.array([t0, cf])
    return {"abschnitte": namen, "t0_ms": round(float(t0) * 1e3, 3), "ms_je_fehlgriff": round(float(cf) * 1e3, 4),
            "bus_gbs_wirksam": round(experte_bytes / float(cf) / 1e9, 2) if cf > 0 else None,
            "rest_ms": [round(float(x) * 1e3, 2) for x in rest]}


def folge_aus_text(spuren: dict[int, Spur], text: str) -> list[Schritt]:
    """`bf16_1` (Messung 11.12.2026) oder Spurnummern wie `1-5`, `6,7,8,9`."""
    if text == "bf16_1":
        return folge_bf16_1(spuren)
    nummern: list[int] = []
    try:
        for teil in text.split(","):
            a, _, b = teil.strip().partition("-")
            nummern += list(range(int(a), int(b) + 1)) if b else [int(a)]
    except ValueError:
        raise Uds7ModellFehler(f"Folge {text!r}: bf16_1 oder Spurnummern wie 1-5 oder 6,7") from None
    fehlt = [n for n in nummern if n not in spuren]
    if not nummern or fehlt:
        raise Uds7ModellFehler(f"Folge {text!r}: Spuren {fehlt or nummern} fehlen")
    return folge_spuren(spuren, nummern)


def bewerten(spuren: str | Path | dict[int, Spur], folge: str = "bf16_1", verfahren: str = "classlru", slots: int = 1562, *,
             vorab: Vorab | None = None, nativ: Any = None, t0_s: float = T0_S_GEMESSEN, bus_gbs: float = BUS_GBS_KARTE0_GEPINNT,
             **kw: Any) -> dict[str, Any]:
    """Eine Einstellung auf einer Folge: Zähler (`simulieren`) und Zeitlinie je Erzeugen-Schritt mit einem Durchgang (die Kopien vor
    den Experten der Schicht; so verhielt sich die Messung vom 12.12.2026) und mit zwei Durchgängen (Treffer neben den Kopien) als
    Rechnung mit t0 und Busbandbreite (Vorgabe: Fit 12.12.2026 und gepinnte Busmessung Karte 0 10.12.2026)."""
    sp = spuren if isinstance(spuren, dict) else spuren_laden(spuren)
    f = folge_aus_text(sp, folge)
    r = simulieren(f, verfahren, slots, vorab=vorab, je_schicht=verfahren != "belady", nativ=nativ, **kw)
    r["folge"] = folge
    sz = r.pop("schichtzaehler", None)
    c = r["experte_bytes"] / (bus_gbs * 1e9)
    if sz is not None and len(sz):
        r["zeit"] = {"ein": zeitlinie(sz, t0_s=t0_s, c_s=c), "zwei": zeitlinie(sz, t0_s=t0_s, c_s=c, zwei_durchgaenge=True)}
    else:
        jt = r["je_token_klein"]
        r["zeit"] = {"ein": zeit_je_token(jt["bytes_fehlgriffe"], 0, t0_s=t0_s, bus_gbs=bus_gbs)}
    r["zeit"]["bus_gbs"] = bus_gbs
    return r


def bericht_schreiben(pfad: str | Path, daten: dict[str, Any]) -> None:
    """JSON mit Schema (Beleg)."""
    Path(pfad).write_text(json.dumps({"schema": SCHEMA, **daten}, ensure_ascii=False, indent=1), encoding="utf-8")


__all__ = [
    "ANTEIL_VOR_ROUTER_BYTES",
    "BF16_1_FOLGE",
    "BUS_GBS_KARTE0_GEPINNT",
    "EC_FASSUNG",
    "EC_NAMEN",
    "EC_SONST",
    "EC_UMGEBUNG",
    "EXPERTE_BYTES_QWEN36_BF16",
    "LRU",
    "MAX_KLEIN",
    "MAX_STAPEL",
    "SCHEMA",
    "T0_S_GEMESSEN",
    "T_KOPF_S_GEMESSEN",
    "VERFAHREN",
    "VORAB_ARTEN",
    "Bewertet",
    "ClassLRU",
    "Schritt",
    "Spur",
    "Vorab",
    "bericht_schreiben",
    "bewerten",
    "folge_aus_text",
    "folge_bf16_1",
    "folge_spuren",
    "kalibrieren",
    "nativ_bibliothek",
    "schritte_einer_spur",
    "simulieren",
    "simulieren_belady",
    "spur_laden",
    "spuren_laden",
    "verfahren_neu",
    "zeit_je_token",
    "zeitlinie",
]
