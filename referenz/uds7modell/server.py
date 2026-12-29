"""Eigener Server des UDS7-Modell-Laders mit der Ollama-Schnittstelle.

Ollama-Programme sprechen ohne Änderung mit dem Lader: `OLLAMA_HOST=http://127.0.0.1:11435` (Vorgabe-Port 11435; 11434 bleibt Ollama).
Eigene Fassung des Moduls ohne Kern- oder UDiSCo-Quellen; Antwortformat gleich der Modellschnittstelle des Kerns
(`zenith.modelle.ollama_api`, Gleichheitstest im Kern `tests/test_uds7modell_server_gleich.py`), ohne deren Kern-Teile (Anbieter des Kerns,
Werkzeugschleife im Arbeitsordner).

Endpunkte (`ENDPUNKTE`):

- Ollama: `GET /api/tags`, `GET /api/ps`, `GET /api/version`, `POST /api/show`, `POST /api/chat`, `POST /api/generate` -- Strom als
  NDJSON (ein JSON je Zeile, zuletzt `done: true`), Vorgabe `stream: true` wie Ollama; Fehler `{"error": …}`.
- OpenAI wie bei Ollama unter `/v1`: `GET /v1/models`, `GET /v1/models/<name>`, `POST /v1/chat/completions` -- Strom als
  Server-Sent Events (`data: …`, zuletzt `data: [DONE]`), Vorgabe `stream: false`; Fehler `{"error": {message, type, param, code}}`.
- `GET /` und `HEAD /`: Klartext, dass der Lader läuft.

Laden wie Ollama: ein Modell lädt bei der ersten Frage (oder mit leerem Prompt) und bleibt `keep_alive` lang geladen (Vorgabe 5 min;
Zahl in Sekunden, Text wie '10m', '1h', negativ: dauerhaft, 0: sofort entladen); höchstens `max_geladen` Modelle zugleich (Vorgabe 1:
ein neues verdrängt das am längsten unbenutzte). `GET /api/ps` zeigt die geladenen mit Ablaufzeit.

Nicht unterstützt und deshalb mit 400 abgelehnt (nichts stillschweigend übergangen): Bilder, Werkzeuge (`tools`, `tool_calls`),
erzwungene Formate (`format`, `response_format` außer text), mehrere Antworten (`n` > 1).

Nur vom eigenen Rechner, solange an eine Loopback-Adresse gebunden: Host mit Loopback-Namen, fremder Origin abgelehnt (403).
Python-Bau-/Prüfweg; natives Gegenstück offen."""
from __future__ import annotations

import json
import re
import socket
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

#: Vorgabe-Port (Ollama 11434 bleibt Ollama)
PORT = 11435
#: höchstens so viele Bytes Anfragekörper
HOECHSTENS_KOERPER = 1024 * 1024
#: so viel eines abgelehnten Anfragekörpers wird vor der Antwort gelesen und verworfen (darüber: geordnet schließen)
VERWERFEN_HOECHSTENS = 64 * 1024 * 1024
#: Etikett ohne Angabe, wie Ollama
ETIKETT_VORGABE = "latest"
#: Haltezeit eines geladenen Modells ohne keep_alive, wie Ollama
KEEP_ALIVE_VORGABE_S = 300.0
OPENAI_BASIS = "/v1"

ENDPUNKTE: tuple[dict[str, str], ...] = (
    {"methode": "GET", "pfad": "/api/tags", "form": "ollama", "beschreibung": "Modelle (Name, Größe, Format, Parameter)"},
    {"methode": "GET", "pfad": "/api/ps", "form": "ollama", "beschreibung": "geladene Modelle mit Ablaufzeit"},
    {"methode": "GET", "pfad": "/api/version", "form": "ollama", "beschreibung": "Fassung des Laders"},
    {"methode": "POST", "pfad": "/api/show", "form": "ollama", "beschreibung": "Beschreibung eines Modells ({model})"},
    {"methode": "POST", "pfad": "/api/chat", "form": "ollama", "beschreibung": "Antwort auf Nachrichten, NDJSON-Strom oder stream:false"},
    {"methode": "POST", "pfad": "/api/generate", "form": "ollama", "beschreibung": "Antwort auf einen Prompt, NDJSON-Strom oder stream:false"},
    {"methode": "GET", "pfad": "/v1/models", "form": "openai", "beschreibung": "Modellliste im OpenAI-Format"},
    {"methode": "GET", "pfad": "/v1/models/<name>", "form": "openai", "beschreibung": "ein Modell im OpenAI-Format"},
    {"methode": "POST", "pfad": "/v1/chat/completions", "form": "openai", "beschreibung": "Chat-Antwort, SSE-Strom oder stream:false"},
)
_SOFORT_ENTLADEN = (0, 0.0, "0", "0s", "0m", "0h")


class Anbieter(Protocol):
    """Vertrag eines Modells hinter dem Server (gleich dem Anbieter-Vertrag des Kerns)."""

    name: str

    def beschreibung(self) -> dict[str, Any]: ...

    def antworten(self, nachrichten: list[dict[str, Any]], *, optionen: dict[str, Any],
                  teilstueck: Callable[[str], None] | None) -> dict[str, Any]: ...


class Kanal(Protocol):
    def json(self, status: int, wert: dict[str, Any]) -> None: ...

    def kopf(self, status: int, art: str) -> None: ...

    def teil(self, daten: bytes) -> bool: ...


class AnfrageFehler(ValueError):
    """Ungültige oder nicht erfüllbare Anfrage, mit Status und Feldname für die OpenAI-Form."""

    def __init__(self, grund: str, *, feld: str | None = None, status: int = 400, code: str | None = None) -> None:
        super().__init__(grund)
        self.grund, self.feld, self.status, self.code = str(grund), feld, int(status), code


def _version() -> str:
    from uds7modell import __version__

    return str(__version__)


def _jetzt() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


# ---------------------------------------------------------------------------------------------- Modelle aus dem Lader

class Uds7Anbieter:
    """Ein UDS7-Modell (Ordner) hinter dem Server; lädt bei der ersten Antwort über `uds7modell.lader.laden`."""

    def __init__(self, pfad: Path | str, *, geraet: str = "cpu", tempo: dict[str, Any] | None = None) -> None:
        from uds7modell import ablage

        self.pfad = Path(pfad)
        self.geraet, self.tempo = geraet, dict(tempo or {})
        with ablage.Uds7Modell(self.pfad) as m:
            self._manifest = m.manifest
            self._bytes = m.bytes_gesamt()
        if self._manifest.get("teil"):
            raise ValueError(f"{self.pfad.name}: Teilkonvertierung, kein Modell")
        self.name = str(self._manifest["name"])
        self._geladen: Any = None
        self._sperre = threading.Lock()

    @property
    def geladen(self) -> bool:
        return self._geladen is not None

    def beschreibung(self) -> dict[str, Any]:
        mf = self._manifest
        q = mf.get("quelle") or {}
        herkunft = "@".join(str(x) for x in (q.get("repo"), q.get("revision")) if x) or f"{q.get('art')}: {Path(str(q.get('pfad'))).name}"
        z = mf.get("zaehlung") or {}
        return {"groesse_bytes": self._bytes, "familie": (mf.get("bauart") or {}).get("familie") or mf.get("familie"),
                "parameter": z.get("parameter"), "aktive_parameter": z.get("parameter_aktiv"), "format": mf.get("format"),
                "quantisierung": mf.get("quantisierung"), "geaendert": mf.get("erzeugt"), "herkunft": herkunft, "lizenz": mf.get("lizenz")}

    def laden(self) -> Any:
        with self._sperre:
            if self._geladen is None:
                from uds7modell import lader

                self._geladen = lader.laden(self.pfad, geraet=self.geraet, tempo=self.tempo)
            return self._geladen

    def antworten(self, nachrichten: list[dict[str, Any]], *, optionen: dict[str, Any],
                  teilstueck: Callable[[str], None] | None) -> dict[str, Any]:
        from uds7modell import nativ
        from uds7modell.fehler import BauartFehler, Uds7ModellFehler

        try:
            return self.laden().antworten(nachrichten, optionen=optionen, teilstueck=teilstueck)
        except BauartFehler as f:
            raise AnfrageFehler(str(f), status=501) from f
        except (Uds7ModellFehler, nativ.NativFehler) as f:
            raise AnfrageFehler(str(f), status=500) from f
        except MemoryError as f:
            raise AnfrageFehler(f"zu wenig Speicher für {self.name} ({f})", status=503) from f

    def freigeben(self) -> None:
        with self._sperre:
            if self._geladen is not None:
                self._geladen.close()
                self._geladen = None


def entdecken(ordner: Iterable[Path | str], *, geraet: str = "cpu", tempo: dict[str, Any] | None = None
              ) -> tuple[list[Uds7Anbieter], dict[str, str]]:
    """Je vollständigem UDS7-Modell in den Ordnern (der Ordner selbst oder seine Unterordner) ein Anbieter; ein unlesbares Modell
    hält die übrigen nicht auf (Grund je Ordner im zweiten Wert)."""
    from uds7modell import ablage

    aus: list[Uds7Anbieter] = []
    gruende: dict[str, str] = {}
    for basis in map(Path, ordner):
        kandidaten = [basis] if ablage.ist_modell(basis) else sorted(p for p in basis.iterdir() if p.is_dir()) if basis.is_dir() else []
        for p in kandidaten:
            if p.is_symlink() or not ablage.ist_modell(p):
                continue
            try:
                aus.append(Uds7Anbieter(p, geraet=geraet, tempo=tempo))
            except Exception as f:  # noqa: BLE001 -- ein Modell mit Fehler hält die übrigen nicht auf
                gruende[str(p)] = f"{type(f).__name__}: {f}"[:300]
    return aus, gruende


# ---------------------------------------------------------------------------------------------- Register mit Haltezeit

def keep_alive_s(wert: Any) -> float | None:
    """keep_alive wie Ollama in Sekunden: None (fehlt) -> Vorgabe; Zahl = Sekunden; Text '300', '10s', '5m', '1h', '1h30m';
    negativ -> None-Ablauf (dauerhaft, float('inf')). Ungültig: AnfrageFehler."""
    if wert is None:
        return KEEP_ALIVE_VORGABE_S
    if isinstance(wert, bool):
        raise AnfrageFehler("keep_alive ungültig", feld="keep_alive")
    if isinstance(wert, (int, float)):
        return float("inf") if wert < 0 else float(wert)
    if isinstance(wert, str):
        t = wert.strip()
        if re.fullmatch(r"-?\d+(?:\.\d+)?", t):
            return keep_alive_s(float(t))
        if t.startswith("-"):
            return float("inf")
        teile = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", t)
        if teile and "".join(z + e for z, e in teile) == t:
            return sum(float(z) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[e] for z, e in teile)
    raise AnfrageFehler(f"keep_alive ungültig: {wert!r}", feld="keep_alive")


class Register:
    """Modelle des Servers nach Namen; merkt, welche geladen sind und bis wann (Haltezeit), und entlädt sie danach."""

    def __init__(self, anbieter: Iterable[Any] = (), *, max_geladen: int = 1, uhr: Callable[[], float] = time.monotonic) -> None:
        self._modelle: dict[str, Any] = {}
        self._ablauf: dict[str, float] = {}
        self._sperre = threading.RLock()
        self.max_geladen, self.uhr = max(1, int(max_geladen)), uhr
        for a in anbieter:
            self.anmelden(a)

    def anmelden(self, a: Any) -> None:
        for feld in ("beschreibung", "antworten"):
            if not callable(getattr(a, feld, None)):
                raise TypeError(f"Anbieter {a!r} ohne {feld}()")
        if not isinstance(getattr(a, "name", None), str) or not a.name:
            raise TypeError("Anbieter ohne Namen")
        with self._sperre:
            if a.name in self._modelle and self._modelle[a.name] is not a:
                raise ValueError(f"Modellname doppelt: {a.name}")
            self._modelle[a.name] = a

    def liste(self) -> list[Any]:
        with self._sperre:
            return [self._modelle[n] for n in sorted(self._modelle)]

    def holen(self, name: str) -> Any | None:
        """Genau, sonst mit bzw. ohne das Etikett ':latest' (wie Ollama)."""
        with self._sperre:
            if name in self._modelle:
                return self._modelle[name]
            if ":" not in name:
                return self._modelle.get(f"{name}:{ETIKETT_VORGABE}")
            if name.endswith(f":{ETIKETT_VORGABE}"):
                return self._modelle.get(name[: -len(ETIKETT_VORGABE) - 1])
            return None

    def geladene(self) -> list[tuple[Any, float]]:
        with self._sperre:
            return [(self._modelle[n], self._ablauf[n]) for n in sorted(self._ablauf) if n in self._modelle]

    def vor_antwort(self, a: Any) -> None:
        """Vor der Antwort: andere Modelle über `max_geladen` hinaus entladen (das am längsten nicht mehr benutzte zuerst)."""
        with self._sperre:
            andere = sorted((t, n) for n, t in self._ablauf.items() if n != a.name)
            while andere and len(andere) + 1 > self.max_geladen:
                _, n = andere.pop(0)
                self._entladen(n)

    def nach_antwort(self, a: Any, halten_s: float) -> None:
        with self._sperre:
            if halten_s <= 0:
                self._entladen(a.name, anbieter=a)
            else:
                self._ablauf[a.name] = self.uhr() + halten_s

    def entladen(self, a: Any) -> bool:
        with self._sperre:
            return self._entladen(a.name, anbieter=a)

    def _entladen(self, name: str, *, anbieter: Any = None) -> bool:
        a = anbieter or self._modelle.get(name)
        self._ablauf.pop(name, None)
        f = getattr(a, "freigeben", None)
        if not callable(f):
            return False
        f()
        return True

    def aufraeumen(self) -> list[str]:
        """Modelle mit abgelaufener Haltezeit entladen; Rückgabe ihre Namen."""
        with self._sperre:
            jetzt = self.uhr()
            weg = [n for n, t in self._ablauf.items() if t <= jetzt]
            for n in weg:
                self._entladen(n)
            return weg


# ---------------------------------------------------------------------------------------------- Formate (gleich dem Kern)

def koerper_lesen(roh: bytes | None) -> dict[str, Any]:
    if not roh:
        raise AnfrageFehler("Anfragekörper fehlt (JSON-Objekt erwartet)")
    try:
        wert = json.loads(roh.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as fehler:
        raise AnfrageFehler(f"Anfragekörper ist kein gültiges JSON: {fehler}") from None
    if not isinstance(wert, dict):
        raise AnfrageFehler("Anfragekörper muss ein JSON-Objekt sein")
    return wert


def _beschreibung(a: Any) -> dict[str, Any]:
    try:
        b = a.beschreibung()
    except Exception as fehler:  # noqa: BLE001 -- die Liste bleibt stehen, der Grund steht am Eintrag
        return {"fehler": f"{type(fehler).__name__}: {fehler}"[:200]}
    return dict(b) if isinstance(b, dict) else {"fehler": "beschreibung() lieferte kein Objekt"}


def parameter_text(wert: Any) -> str:
    """`parameter` als `parameter_size`: Text unverändert, gezählte Zahl mit einer Nachkommastelle ('33.7B')."""
    if isinstance(wert, bool) or wert is None:
        return ""
    if isinstance(wert, int) and wert > 0:
        for teiler, einheit in ((10**12, "T"), (10**9, "B"), (10**6, "M"), (10**3, "K")):
            if wert >= teiler:
                return f"{wert / teiler:.1f}{einheit}"
    return str(wert)


def _zeit_oder_none(wert: Any) -> str | None:
    if not isinstance(wert, str) or not wert.strip():
        return None
    try:
        datetime.fromisoformat(wert.strip())
    except ValueError:
        return None
    return wert.strip()


def _ganz_oder_none(wert: Any) -> int | None:
    return int(wert) if isinstance(wert, int) and not isinstance(wert, bool) else None


def _details(b: dict[str, Any]) -> dict[str, Any]:
    familie = str(b.get("familie") or "")
    return {"parent_model": "", "format": str(b.get("format") or ""), "family": familie,
            "families": [familie] if familie else None, "parameter_size": parameter_text(b.get("parameter")),
            "quantization_level": str(b.get("quantisierung") or "")}


def _modell_eintrag(a: Any, b: dict[str, Any]) -> dict[str, Any]:
    eintrag = {"name": a.name, "model": a.name, "modified_at": _zeit_oder_none(b.get("geaendert")), "size": _ganz_oder_none(b.get("groesse_bytes")),
               "digest": str(b.get("digest") or ""), "details": _details(b)}
    if b.get("fehler"):
        eintrag["zenith_fehler"] = b["fehler"]
    return eintrag


def tags(reg: Register) -> dict[str, Any]:
    return {"models": [_modell_eintrag(a, _beschreibung(a)) for a in reg.liste()]}


def ps(reg: Register) -> dict[str, Any]:
    """`GET /api/ps`: geladene Modelle; `expires_at` in Ortszeit (dauerhaft: Jahr 2318 wie Ollama mit keep_alive -1)."""
    aus = []
    jetzt_uhr, jetzt = reg.uhr(), datetime.now().astimezone()
    for a, ablauf in reg.geladene():
        b = _beschreibung(a)
        bis = jetzt.replace(year=2318) if ablauf == float("inf") else jetzt + timedelta(seconds=max(0.0, ablauf - jetzt_uhr))
        e = _modell_eintrag(a, b)
        e.pop("modified_at", None)
        aus.append({**e, "expires_at": bis.isoformat(timespec="milliseconds"), "size_vram": _ganz_oder_none(b.get("vram_bytes")) or 0})
    return {"models": aus}


def show(reg: Register, k: dict[str, Any]) -> dict[str, Any]:
    a = _anbieter(reg, k.get("model") or k.get("name"))
    b = _beschreibung(a)
    info: dict[str, Any] = {"general.architecture": str(b.get("familie") or ""), "general.basename": a.name,
                            "zenith.format": str(b.get("format") or ""), "zenith.herkunft": str(b.get("herkunft") or "")}
    if _ganz_oder_none(b.get("parameter")) is not None:
        info["general.parameter_count"] = int(b["parameter"])
    if _ganz_oder_none(b.get("aktive_parameter")) is not None:
        info["zenith.aktive_parameter"] = int(b["aktive_parameter"])
    aus = {"license": str(b.get("lizenz") or ""), "modelfile": f"# ZENITH-Modell {a.name} ({b.get('format') or 'Format offen'})\n",
           "parameters": "", "template": "", "details": _details(b), "model_info": info, "capabilities": ["completion"],
           "modified_at": _zeit_oder_none(b.get("geaendert"))}
    if b.get("fehler"):
        aus["zenith_fehler"] = b["fehler"]
    return aus


def openai_modell(a: Any) -> dict[str, Any]:
    b = _beschreibung(a)
    zeit = _zeit_oder_none(b.get("geaendert"))
    erstellt = int(datetime.fromisoformat(zeit).timestamp()) if zeit else 0
    return {"id": a.name, "object": "model", "created": erstellt, "owned_by": str(b.get("herkunft") or "zenith")}


def _anbieter(reg: Register, name: Any, *, form: str = "ollama") -> Any:
    if not isinstance(name, str) or not name.strip():
        raise AnfrageFehler("model is required (Modellname fehlt)", feld="model")
    a = reg.holen(name.strip())
    if a is None:
        if form == "openai":
            raise AnfrageFehler(f"The model '{name}' does not exist", feld="model", status=404, code="model_not_found")
        raise AnfrageFehler(f"model '{name}' not found", feld="model", status=404)
    return a


def _text_aus_inhalt(inhalt: Any, feld: str) -> str:
    if inhalt is None:
        return ""
    if isinstance(inhalt, str):
        return inhalt
    if isinstance(inhalt, list):
        teile = []
        for t in inhalt:
            if not isinstance(t, dict) or t.get("type") != "text":
                raise AnfrageFehler("nur Textteile werden unterstützt (keine Bilder oder Dateien)", feld=feld)
            teile.append(str(t.get("text") or ""))
        return "".join(teile)
    raise AnfrageFehler("content muss Text sein", feld=feld)


def nachrichten_lesen(roh: Any, *, feld: str = "messages") -> list[dict[str, Any]]:
    if roh is None:
        return []
    if not isinstance(roh, list):
        raise AnfrageFehler(f"{feld} muss eine Liste sein", feld=feld)
    aus = []
    for i, n in enumerate(roh):
        if not isinstance(n, dict):
            raise AnfrageFehler(f"{feld}[{i}] muss ein Objekt sein", feld=feld)
        rolle = n.get("role")
        if rolle not in ("system", "user", "assistant", "tool", "developer"):
            raise AnfrageFehler(f"{feld}[{i}].role ungültig: {rolle!r}", feld=feld)
        if n.get("images"):
            raise AnfrageFehler("Bilder werden nicht verarbeitet (images)", feld=feld)
        if n.get("tool_calls"):
            raise AnfrageFehler("Werkzeuge werden im Lader-Server nicht unterstützt (tool_calls)", feld=feld)
        eintrag = {"role": "system" if rolle == "developer" else rolle, "content": _text_aus_inhalt(n.get("content"), feld)}
        if rolle == "tool" and isinstance(n.get("name") or n.get("tool_name"), str):
            eintrag["name"] = n.get("name") or n.get("tool_name")
        aus.append(eintrag)
    return aus


def _keine_werkzeuge(k: dict[str, Any], *felder: str) -> None:
    for f in felder:
        if k.get(f) not in (None, []):
            raise AnfrageFehler(f"Werkzeuge werden im Lader-Server nicht unterstützt ({f})", feld=f)


def _ergebnis_pruefen(e: Any) -> dict[str, Any]:
    if not isinstance(e, dict) or not isinstance(e.get("text"), str):
        raise TypeError("Anbieter-Antwort ohne Text (Vertrag: text, tokens_prompt, tokens_antwort, dauer_s, fertig_grund)")
    return e


def _ganz(wert: Any) -> int | None:
    return int(wert) if isinstance(wert, int) and not isinstance(wert, bool) and wert >= 0 else None


def _uebernommen(e: dict[str, Any]) -> int | None:
    w = e.get("prompt_wieder")
    if not isinstance(w, dict):
        return None
    alt, neu = _ganz(w.get("uebernommen")), _ganz(w.get("neu_gerechnet"))
    if alt is None or neu is None or alt + neu != _ganz(e.get("tokens_prompt")):
        return None
    return alt


def _grund(e: dict[str, Any]) -> str:
    return "length" if str(e.get("fertig_grund") or "") in ("length", "laenge", "länge") else "stop"


class _Strom:
    """Kopf erst mit dem ersten Teil (vorher kann noch eine Fehlerantwort mit Status gehen); merkt, ob die Gegenseite weg ist."""

    def __init__(self, kanal: Kanal, art: str) -> None:
        self.kanal, self.art = kanal, art
        self.gesendet = False
        self.offen = True
        self.texte: list[str] = []

    def senden(self, daten: bytes) -> None:
        if not self.gesendet:
            self.kanal.kopf(200, self.art)
            self.gesendet = True
        if self.offen:
            self.offen = bool(self.kanal.teil(daten))


def _ndjson(wert: dict[str, Any]) -> bytes:
    return (json.dumps(wert, ensure_ascii=False) + "\n").encode("utf-8")


def _sse(wert: Any) -> bytes:
    return b"data: " + (wert if isinstance(wert, bytes) else json.dumps(wert, ensure_ascii=False).encode("utf-8")) + b"\n\n"


def _optionen(k: dict[str, Any]) -> dict[str, Any]:
    roh = k.get("options")
    if roh is None:
        return {}
    if not isinstance(roh, dict):
        raise AnfrageFehler("options muss ein Objekt sein", feld="options")
    return dict(roh)


def _antwort(reg: Register, a: Any, nachrichten: list[dict[str, Any]], optionen: dict[str, Any], teilstueck: Any,
             halten_s: float) -> dict[str, Any]:
    reg.vor_antwort(a)
    try:
        return _ergebnis_pruefen(a.antworten(nachrichten, optionen=optionen, teilstueck=teilstueck))
    finally:
        reg.nach_antwort(a, halten_s)


def ollama_antworten(reg: Register, k: dict[str, Any], kanal: Kanal, *, generate: bool) -> None:
    """`POST /api/chat` (`generate` False) und `POST /api/generate`."""
    beginn = time.perf_counter()
    a = _anbieter(reg, k.get("model"))
    if k.get("format"):
        raise AnfrageFehler(f"{a.name} unterstützt kein erzwungenes Format (format)", feld="format")
    _keine_werkzeuge(k, "tools")
    if k.get("images"):
        raise AnfrageFehler("Bilder werden nicht verarbeitet (images)", feld="images")
    if generate:
        prompt = k.get("prompt")
        if prompt is not None and not isinstance(prompt, str):
            raise AnfrageFehler("prompt muss Text sein", feld="prompt")
        system = k.get("system")
        nachrichten = ([{"role": "system", "content": str(system)}] if isinstance(system, str) and system else []) + (
            [{"role": "user", "content": prompt}] if prompt else [])
        leer = not prompt
    else:
        nachrichten = nachrichten_lesen(k.get("messages"))
        leer = not nachrichten
    halten = keep_alive_s(k.get("keep_alive"))
    optionen = _optionen(k)
    if k.get("raw") is True:
        optionen["raw"] = True
    strom_an = k.get("stream", True) is not False

    def huelle(**felder: Any) -> dict[str, Any]:
        return {"model": a.name, "created_at": _jetzt(), **felder}

    def inhalt(text: str) -> dict[str, Any]:
        return {"response": text} if generate else {"message": {"role": "assistant", "content": text}}

    if leer:
        # wie Ollama: ein leerer Prompt lädt (keep_alive 0: entlädt) ohne Antwort
        if halten <= 0:
            wert = huelle(**inhalt(""), done=True, done_reason="unload",
                          zenith_hinweis="entladen" if reg.entladen(a) else "nichts zu entladen")
        else:
            laden = getattr(a, "laden", None)
            if callable(laden):
                reg.vor_antwort(a)
                laden()
                reg.nach_antwort(a, halten)
                hinweis = "geladen"
            else:
                hinweis = "kein Vorladen: der Anbieter lädt bei der ersten Frage"
            wert = huelle(**inhalt(""), done=True, done_reason="load", zenith_hinweis=hinweis)
        if strom_an:
            _Strom(kanal, "application/x-ndjson").senden(_ndjson(wert))
        else:
            kanal.json(200, wert)
        return

    s = _Strom(kanal, "application/x-ndjson")

    def teilstueck(text: str) -> None:
        if text:
            s.texte.append(text)
            s.senden(_ndjson(huelle(**inhalt(text), done=False)))

    try:
        e = _antwort(reg, a, nachrichten, optionen, teilstueck if strom_an else None, halten)
    except Exception as fehler:
        if strom_an and s.gesendet:
            s.senden(_ndjson({"error": _fehlertext(fehler)}))
            return
        raise
    ende = {"done": True, "done_reason": _grund(e), "total_duration": int((time.perf_counter() - beginn) * 1e9)}
    if _ganz(e.get("tokens_prompt")) is not None:
        ende["prompt_eval_count"] = _ganz(e.get("tokens_prompt"))
    if (alt := _uebernommen(e)) is not None:
        ende["prompt_cached_count"] = alt
    if _ganz(e.get("tokens_antwort")) is not None:
        ende["eval_count"] = _ganz(e.get("tokens_antwort"))
    if isinstance(e.get("dauer_s"), (int, float)) and not isinstance(e.get("dauer_s"), bool):
        ende["eval_duration"] = int(float(e["dauer_s"]) * 1e9)
    if not strom_an:
        kanal.json(200, huelle(**inhalt(e["text"]), **ende))
        return
    if not s.texte and e["text"]:
        teilstueck(e["text"])   # ein Anbieter ohne Teilstücke: die ganze Antwort als ein Stück
    s.senden(_ndjson(huelle(**inhalt(""), **ende)))


def openai_antworten(reg: Register, k: dict[str, Any], kanal: Kanal) -> None:
    """`POST /v1/chat/completions`."""
    a = _anbieter(reg, k.get("model"), form="openai")
    nachrichten = nachrichten_lesen(k.get("messages"))
    if not nachrichten:
        raise AnfrageFehler("messages darf nicht leer sein", feld="messages")
    if k.get("n") not in (None, 1):
        raise AnfrageFehler("nur n = 1 wird unterstützt", feld="n")
    if k.get("tool_choice") != "none":
        _keine_werkzeuge(k, "tools", "functions")
    form = k.get("response_format")
    if form not in (None, {}) and not (isinstance(form, dict) and form.get("type") in (None, "text")):
        raise AnfrageFehler("nur response_format text wird unterstützt", feld="response_format")
    optionen: dict[str, Any] = {}
    grenze = k.get("max_completion_tokens", k.get("max_tokens"))
    if grenze is not None:
        if _ganz(grenze) is None or grenze == 0:
            raise AnfrageFehler("max_tokens muss eine ganze Zahl > 0 sein", feld="max_tokens")
        optionen["num_predict"] = int(grenze)
    for quelle in ("temperature", "top_p", "seed", "stop"):
        if k.get(quelle) is not None:
            optionen[quelle] = k[quelle]
    strom_an = k.get("stream") is True
    mit_verbrauch = isinstance(k.get("stream_options"), dict) and k["stream_options"].get("include_usage") is True
    kopf = {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "created": int(time.time()), "model": a.name,
            "system_fingerprint": f"uds7modell-{_version()}"}
    s = _Strom(kanal, "text/event-stream; charset=utf-8")

    def stueck(delta: dict[str, Any], grund: str | None) -> bytes:
        return _sse({**kopf, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": grund}]})

    def teilstueck(text: str) -> None:
        if not text:
            return
        if not s.gesendet:
            s.senden(stueck({"role": "assistant", "content": ""}, None))
        s.texte.append(text)
        s.senden(stueck({"content": text}, None))

    try:
        e = _antwort(reg, a, nachrichten, optionen, teilstueck if strom_an else None, KEEP_ALIVE_VORGABE_S)
    except Exception as fehler:
        if strom_an and s.gesendet:
            s.senden(_sse({"error": _openai_fehler(fehler)["error"]}))
            return
        raise
    tp, ta = _ganz(e.get("tokens_prompt")), _ganz(e.get("tokens_antwort"))
    verbrauch = {"prompt_tokens": tp or 0, "completion_tokens": ta or 0, "total_tokens": (tp or 0) + (ta or 0)}
    if (alt := _uebernommen(e)) is not None:
        verbrauch["prompt_tokens_details"] = {"cached_tokens": alt}
    if not strom_an:
        kanal.json(200, {**kopf, "object": "chat.completion",
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": e["text"]}, "logprobs": None,
                                      "finish_reason": _grund(e)}], "usage": verbrauch})
        return
    if not s.texte and e["text"]:
        teilstueck(e["text"])
    elif not s.gesendet:
        s.senden(stueck({"role": "assistant", "content": ""}, None))
    s.senden(stueck({}, _grund(e)))
    if mit_verbrauch:
        s.senden(_sse({**kopf, "object": "chat.completion.chunk", "choices": [], "usage": verbrauch}))
    s.senden(_sse(b"[DONE]"))


# ---------------------------------------------------------------------------------------------- Fehler und Ablauf

def _fehlertext(fehler: BaseException) -> str:
    if isinstance(fehler, AnfrageFehler):
        return fehler.grund
    if isinstance(fehler, ValueError):
        return str(fehler)
    return f"{type(fehler).__name__}: {fehler}"[:500]


def _status(fehler: BaseException) -> int:
    status = getattr(fehler, "status", None)
    if isinstance(status, int) and 400 <= status < 600:
        return status
    return 400 if isinstance(fehler, ValueError) else 500


def _openai_fehler(fehler: BaseException) -> dict[str, Any]:
    status = _status(fehler)
    art = "invalid_request_error" if status in (400, 404) else "service_unavailable" if status == 503 else "server_error"
    return {"error": {"message": _fehlertext(fehler), "type": art, "param": getattr(fehler, "feld", None), "code": getattr(fehler, "code", None)}}


def _ist_openai(pfad: str) -> bool:
    return pfad.startswith(OPENAI_BASIS + "/")


def fehler_antworten(pfad: str, status: int, grund: str, kanal: Kanal) -> None:
    f = AnfrageFehler(grund, status=status)
    kanal.json(status, _openai_fehler(f) if _ist_openai(pfad) else {"error": grund})


def bearbeiten(reg: Register, methode: str, pfad: str, roh: bytes | None, kanal: Kanal) -> None:
    """Eine Anfrage bearbeiten und über `kanal` beantworten (nie eine Ausnahme nach außen)."""
    reg.aufraeumen()
    try:
        if methode == "GET":
            if pfad == "/api/tags":
                return kanal.json(200, tags(reg))
            if pfad == "/api/ps":
                return kanal.json(200, ps(reg))
            if pfad == "/api/version":
                return kanal.json(200, {"version": _version()})
            if pfad == OPENAI_BASIS + "/models":
                return kanal.json(200, {"object": "list", "data": [openai_modell(a) for a in reg.liste()]})
            if pfad.startswith(OPENAI_BASIS + "/models/") and len(pfad) > len(OPENAI_BASIS) + 8:
                return kanal.json(200, openai_modell(_anbieter(reg, pfad[len(OPENAI_BASIS) + 8:], form="openai")))
            raise AnfrageFehler(f"unbekannter Pfad {pfad}", status=404)
        if methode != "POST":
            raise AnfrageFehler(f"Methode {methode} nicht unterstützt", status=405)
        k = koerper_lesen(roh)
        if pfad == "/api/show":
            return kanal.json(200, show(reg, k))
        if pfad in ("/api/chat", "/api/generate"):
            return ollama_antworten(reg, k, kanal, generate=pfad == "/api/generate")
        if pfad == OPENAI_BASIS + "/chat/completions":
            return openai_antworten(reg, k, kanal)
        raise AnfrageFehler(f"unbekannter Pfad {pfad}", status=404)
    except Exception as fehler:  # noqa: BLE001 -- jede Ausnahme wird eine Fehlerantwort im Format der Schnittstelle
        if _ist_openai(pfad):
            return kanal.json(_status(fehler), _openai_fehler(fehler))
        return kanal.json(_status(fehler), {"error": _fehlertext(fehler)})


# ---------------------------------------------------------------------------------------------- HTTP

_LOOPBACK_NAMEN = ("127.0.0.1", "localhost", "::1", "[::1]")


def _host_name(kopf: str) -> str:
    kopf = kopf.strip().lower()
    if kopf.startswith("["):
        return kopf.split("]")[0] + "]"
    return kopf.rsplit(":", 1)[0] if kopf.count(":") == 1 else kopf


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "uds7modell"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:
        if getattr(self.server, "protokoll", False):
            super().log_message(format, *args)

    def _schreiben(self, daten: bytes) -> bool:
        try:
            self.wfile.write(daten)
            self.wfile.flush()
            return True
        except OSError:
            return False

    # Kanal
    def json(self, status: int, wert: dict[str, Any]) -> None:
        daten = json.dumps(wert, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(daten)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self._schreiben(daten)

    def kopf(self, status: int, art: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", art)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self._strom = True

    def teil(self, daten: bytes) -> bool:
        return self._schreiben(f"{len(daten):x}\r\n".encode("ascii") + daten + b"\r\n") if daten else True

    def _tor(self) -> str | None:
        if not getattr(self.server, "nur_lokal", True):
            return None
        if _host_name(self.headers.get("Host") or "") not in _LOOPBACK_NAMEN:
            return "Host nicht erlaubt (nur vom eigenen Rechner)"
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).hostname not in ("127.0.0.1", "localhost", "::1"):
            return "fremder Origin abgelehnt"
        return None

    def _verwerfen(self, laenge: int | None) -> None:
        """Einen nicht bearbeiteten Anfragekörper vor der Antwort lesen und verwerfen: schließt der Server mit ungelesenen Bytes im
        Empfangspuffer, setzt Windows die Verbindung zurück (RST), und die Antwort geht beim Client verloren (WinError 10053,
        Gegenprüfung 22.12.2026). Über VERWERFEN_HOECHSTENS hinaus: Verbindung nach der Antwort geordnet schließen."""
        rest = laenge or 0
        while rest > 0 and rest <= VERWERFEN_HOECHSTENS:
            stueck = self.rfile.read(min(rest, 1 << 16))
            if not stueck:
                break
            rest -= len(stueck)
        if rest > 0 or laenge is None:
            self.close_connection = True
            self._geordnet_schliessen = True

    def finish(self) -> None:
        super().finish()
        if getattr(self, "_geordnet_schliessen", False):
            try:
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(1.0)
                while self.connection.recv(1 << 16):
                    pass
            except OSError:
                pass

    def _ablauf(self, methode: str) -> None:
        self._strom = False
        pfad = urlsplit(self.path).path.rstrip("/") or "/"
        if pfad == "/" and methode in ("GET", "HEAD"):
            daten = b"UDS7 Model Loader is running"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(daten)))
            self.end_headers()
            if methode == "GET":
                self._schreiben(daten)
            return
        laenge_roh = self.headers.get("Content-Length")
        laenge = int(laenge_roh) if laenge_roh is not None and laenge_roh.isdigit() else None
        grund = self._tor()
        if grund:
            self._verwerfen(laenge)
            return fehler_antworten(pfad, 403, grund, self)
        roh = None
        if methode == "POST":
            if laenge is None:
                self._verwerfen(None)
                return fehler_antworten(pfad, 411, "Content-Length fehlt", self)
            if laenge > HOECHSTENS_KOERPER:
                self._verwerfen(laenge)
                return fehler_antworten(pfad, 413, f"Anfragekörper größer als {HOECHSTENS_KOERPER} Bytes", self)
            roh = self.rfile.read(laenge)
        bearbeiten(self.server.register, methode, pfad, roh, self)
        if self._strom:
            self._schreiben(b"0\r\n\r\n")

    def do_GET(self) -> None:
        self._ablauf("GET")

    def do_HEAD(self) -> None:
        self._ablauf("HEAD")

    def do_POST(self) -> None:
        self._ablauf("POST")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, register: Register, host: str = "127.0.0.1", port: int = PORT, *, protokoll: bool = False) -> None:
        super().__init__((host, port), _Handler)
        self.register, self.protokoll = register, protokoll
        self.nur_lokal = host in ("127.0.0.1", "localhost", "::1")
        self._halt = threading.Event()
        self._waechter = threading.Thread(target=self._aufraeumen, name="uds7modell-keep-alive", daemon=True)
        self._waechter.start()

    def _aufraeumen(self) -> None:
        while not self._halt.wait(1.0):
            self.register.aufraeumen()

    def server_close(self) -> None:
        self._halt.set()
        super().server_close()
        for a, _ in self.register.geladene():
            self.register.entladen(a)


def starten(ordner: Iterable[Path | str], *, host: str = "127.0.0.1", port: int = PORT, geraet: str = "cpu",
            tempo: dict[str, Any] | None = None, max_geladen: int = 1, protokoll: bool = True) -> tuple[Server, dict[str, str]]:
    """Server über die Modelle der Ordner (noch nicht laufend: `serve_forever()`); zweiter Wert: Gründe nicht angemeldeter Modelle."""
    anbieter, gruende = entdecken(ordner, geraet=geraet, tempo=tempo)
    return Server(Register(anbieter, max_geladen=max_geladen), host, port, protokoll=protokoll), gruende


__all__ = [
    "ENDPUNKTE",
    "ETIKETT_VORGABE",
    "HOECHSTENS_KOERPER",
    "KEEP_ALIVE_VORGABE_S",
    "OPENAI_BASIS",
    "PORT",
    "VERWERFEN_HOECHSTENS",
    "Anbieter",
    "AnfrageFehler",
    "Kanal",
    "Register",
    "Server",
    "Uds7Anbieter",
    "bearbeiten",
    "entdecken",
    "fehler_antworten",
    "keep_alive_s",
    "koerper_lesen",
    "nachrichten_lesen",
    "ollama_antworten",
    "openai_antworten",
    "openai_modell",
    "parameter_text",
    "ps",
    "show",
    "starten",
    "tags",
]
