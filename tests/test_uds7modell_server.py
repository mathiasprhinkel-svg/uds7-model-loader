"""Server des Laders mit der Ollama-Schnittstelle: Formate über HTTP mit einem
Probe-Anbieter (kein Gewicht, keine Karte), Strom als NDJSON und SSE, Fehlerformen, Tore, Laden und Entladen wie Ollama
(keep_alive, /api/ps, höchstens ein Modell), dazu ein echtes kleines UDS7-Modell über den Lader auf der CPU."""
from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path
from typing import ClassVar

import pytest
from uds7modell import server as S


class Probe:
    """Ein Modell ohne Gewichte: fester Text in zwei Teilstücken, merkt Aufrufe, Laden und Freigaben."""

    def __init__(self, name: str = "probe:1b", text: str = "Hallo Welt", fehler: Exception | None = None) -> None:
        self.name, self.text, self.fehler = name, text, fehler
        self.aufrufe: list[dict] = []
        self.geladen = 0
        self.freigegeben = 0

    def beschreibung(self) -> dict:
        return {"groesse_bytes": 1234, "familie": "test", "parameter": 1_500_000_000, "format": "uds7-gchunk-bxf2",
                "quantisierung": "BF16", "geaendert": "2026-12-09T20:00:00+01:00", "herkunft": "ThreadCore", "lizenz": "Testlizenz"}

    def laden(self) -> None:
        self.geladen += 1

    def antworten(self, nachrichten, *, optionen, teilstueck=None):
        self.aufrufe.append({"nachrichten": nachrichten, "optionen": dict(optionen), "strom": teilstueck is not None})
        if self.fehler is not None:
            raise self.fehler
        if teilstueck is not None:
            teilstueck(self.text[:5])
            teilstueck(self.text[5:])
        return {"text": self.text, "tokens_prompt": 7, "tokens_antwort": 3, "dauer_s": 0.25, "fertig_grund": "stop"}

    def freigeben(self) -> None:
        self.freigegeben += 1


@pytest.fixture
def lauf():
    probe = Probe()
    srv = S.Server(S.Register([probe]), "127.0.0.1", 0)
    faden = threading.Thread(target=srv.serve_forever, daemon=True)
    faden.start()
    try:
        yield srv, probe
    finally:
        srv.shutdown()
        srv.server_close()
        faden.join(timeout=5)


def anfrage(srv, methode: str, pfad: str, koerper=None, *, kopf: dict | None = None, roh: bytes | None = None):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    daten = roh if roh is not None else (None if koerper is None else json.dumps(koerper).encode("utf-8"))
    c.request(methode, pfad, body=daten, headers={"Content-Type": "application/json", **(kopf or {})})
    r = c.getresponse()
    status, art, inhalt = r.status, r.getheader("Content-Type") or "", r.read()
    c.close()
    return status, art, inhalt


def test_lesende_endpunkte(lauf) -> None:
    srv, _ = lauf
    st, _, roh = anfrage(srv, "GET", "/")
    assert st == 200 and roh == b"UDS7 Model Loader is running"
    st, _, roh = anfrage(srv, "GET", "/api/tags")
    m = json.loads(roh)["models"][0]
    assert st == 200 and m["name"] == m["model"] == "probe:1b" and m["size"] == 1234
    assert m["details"] == {"parent_model": "", "format": "uds7-gchunk-bxf2", "family": "test", "families": ["test"],
                            "parameter_size": "1.5B", "quantization_level": "BF16"}
    from uds7modell import __version__
    assert json.loads(anfrage(srv, "GET", "/api/version")[2]) == {"version": __version__}
    show = json.loads(anfrage(srv, "POST", "/api/show", {"model": "probe:1b"})[2])
    assert show["model_info"]["general.parameter_count"] == 1_500_000_000 and show["license"] == "Testlizenz"
    assert json.loads(anfrage(srv, "GET", "/v1/models")[2])["data"][0]["id"] == "probe:1b"
    assert json.loads(anfrage(srv, "GET", "/v1/models/probe:1b")[2])["owned_by"] == "ThreadCore"
    assert json.loads(anfrage(srv, "GET", "/api/ps")[2]) == {"models": []}


def test_chat_als_ndjson_strom_und_ohne_strom(lauf) -> None:
    srv, probe = lauf
    st, art, roh = anfrage(srv, "POST", "/api/chat", {"model": "probe:1b", "messages": [{"role": "user", "content": "Hi"}]})
    zeilen = [json.loads(z) for z in roh.decode("utf-8").splitlines()]
    assert st == 200 and art == "application/x-ndjson"
    assert "".join(z["message"]["content"] for z in zeilen) == "Hallo Welt" 
    assert [z["done"] for z in zeilen] == [False, False, True]
    ende = zeilen[-1]
    assert ende["done_reason"] == "stop" and ende["eval_count"] == 3 and ende["prompt_eval_count"] == 7
    assert ende["eval_duration"] == 250_000_000 and ende["total_duration"] > 0
    st, _, roh = anfrage(srv, "POST", "/api/generate", {"model": "probe:1b", "prompt": "Hi", "system": "kurz", "stream": False})
    w = json.loads(roh)
    assert st == 200 and w["response"] == "Hallo Welt" and w["done"] is True
    assert probe.aufrufe[-1]["nachrichten"] == [{"role": "system", "content": "kurz"}, {"role": "user", "content": "Hi"}]
    assert probe.aufrufe[-1]["strom"] is False


def test_prompt_wieder_beide_protokolle(lauf):
    srv, probe = lauf
    antwort = probe.antworten
    probe.antworten = lambda *a, **k: dict(antwort(*a, **k), prompt_wieder={"uebernommen": 5, "neu_gerechnet": 2})
    for strom in (False, True):
        k = {"model": "probe:1b", "messages": [{"role": "user", "content": "Hi"}], "stream": strom}
        status, _, roh = anfrage(srv, "POST", "/api/chat", k)
        assert status == 200 and json.loads(roh.splitlines()[-1])["prompt_cached_count"] == 5
        k["stream_options"] = {"include_usage": True}
        status, _, roh = anfrage(srv, "POST", "/v1/chat/completions", k)
        assert status == 200
        obj = [json.loads(z[6:]) for z in roh.splitlines() if z.startswith(b"data: {")][-1] if strom else json.loads(roh)
        assert obj["usage"]["prompt_tokens_details"] == {"cached_tokens": 5}
        assert obj["usage"]["total_tokens"] == 10
    for alt in (True, -1, 4, None):
        assert S._uebernommen(dict(tokens_prompt=7, prompt_wieder=dict(uebernommen=alt, neu_gerechnet=2))) is None


def test_openai_sse_und_ohne_strom(lauf) -> None:
    srv, probe = lauf
    k = {"model": "probe:1b", "messages": [{"role": "developer", "content": "kurz"}, {"role": "user", "content": "Hi"}],
         "max_tokens": 5, "stream": True, "stream_options": {"include_usage": True}}
    st, art, roh = anfrage(srv, "POST", "/v1/chat/completions", k)
    teile = [z[6:] for z in roh.decode("utf-8").split("\n\n") if z]
    assert st == 200 and art.startswith("text/event-stream") and teile[-1] == "[DONE]"
    stuecke = [json.loads(t) for t in teile[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in stuecke if c["choices"]) == "Hallo Welt"
    assert stuecke[-1]["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    assert probe.aufrufe[-1]["optionen"] == {"num_predict": 5} and probe.aufrufe[-1]["nachrichten"][0]["role"] == "system"
    w = json.loads(anfrage(srv, "POST", "/v1/chat/completions", {**k, "stream": False})[2])
    assert w["object"] == "chat.completion" and w["choices"][0]["message"]["content"] == "Hallo Welt"
    assert w["choices"][0]["finish_reason"] == "stop" and w["system_fingerprint"].startswith("uds7modell-")


@pytest.mark.parametrize(("pfad", "koerper", "status", "teil"), [
    ("/api/chat", {"model": "fehlt:1b", "messages": []}, 404, "model 'fehlt:1b' not found"),
    ("/api/chat", {"model": "probe:1b", "messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function"}]}, 400, "Werkzeuge"),
    ("/api/chat", {"model": "probe:1b", "messages": [{"role": "user", "content": "x", "images": ["AAAA"]}]}, 400, "Bilder"),
    ("/api/generate", {"model": "probe:1b", "prompt": "x", "format": "json"}, 400, "Format"),
    ("/api/generate", {"model": "probe:1b", "prompt": "x", "keep_alive": "bald"}, 400, "keep_alive"),
    ("/api/show", {}, 400, "model is required"),
])
def test_fehler_ollama_form(lauf, pfad: str, koerper: dict, status: int, teil: str) -> None:
    st, _, roh = anfrage(lauf[0], "POST", pfad, koerper)
    assert st == status and teil in json.loads(roh)["error"]


def test_fehler_openai_form_und_tore(lauf) -> None:
    srv, _ = lauf
    st, _, roh = anfrage(srv, "POST", "/v1/chat/completions", {"model": "fehlt", "messages": [{"role": "user", "content": "x"}]})
    assert st == 404 and json.loads(roh)["error"] == {"message": "The model 'fehlt' does not exist", "type": "invalid_request_error",
                                                       "param": "model", "code": "model_not_found"}
    st, _, roh = anfrage(srv, "POST", "/v1/chat/completions", {"model": "probe:1b", "messages": [{"role": "user", "content": "x"}], "n": 2})
    assert st == 400 and json.loads(roh)["error"]["param"] == "n"
    assert anfrage(srv, "POST", "/api/chat", roh=b"{kaputt")[0] == 400
    assert anfrage(srv, "GET", "/api/unbekannt")[0] == 404
    st, _, roh = anfrage(srv, "GET", "/api/tags", kopf={"Origin": "http://fremd.example"})
    assert st == 403 and "Origin" in json.loads(roh)["error"]
    st, _, _ = anfrage(srv, "GET", "/api/tags", kopf={"Host": "fremd.example:11435"})
    assert st == 403
    st, _, roh = anfrage(srv, "POST", "/api/chat", roh=b"x" * (S.HOECHSTENS_KOERPER + 1))
    assert st == 413


def test_anbieterfehler_mitten_im_strom(lauf) -> None:
    srv, probe = lauf

    def bricht(nachrichten, *, optionen, teilstueck=None):
        teilstueck("Hal")
        raise RuntimeError("Karte weg")

    probe.antworten = bricht
    st, _, roh = anfrage(srv, "POST", "/api/chat", {"model": "probe:1b", "messages": [{"role": "user", "content": "x"}]})
    zeilen = [json.loads(z) for z in roh.decode("utf-8").splitlines()]
    assert st == 200 and zeilen[-1] == {"error": "RuntimeError: Karte weg"}
    probe.fehler, probe.antworten = S.AnfrageFehler("zu wenig Speicher", status=503), Probe.antworten.__get__(probe)
    st, _, roh = anfrage(srv, "POST", "/v1/chat/completions", {"model": "probe:1b", "messages": [{"role": "user", "content": "x"}]})
    assert st == 503 and json.loads(roh)["error"]["type"] == "service_unavailable"


@pytest.mark.parametrize(("wert", "sekunden"), [(None, 300.0), (0, 0.0), ("0", 0.0), (60, 60.0), ("10s", 10.0), ("5m", 300.0),
                                                 ("1h30m", 5400.0), ("250ms", 0.25), (-1, float("inf")), ("-1m", float("inf"))])
def test_keep_alive(wert, sekunden: float) -> None:
    assert S.keep_alive_s(wert) == sekunden


def test_laden_halten_entladen_wie_ollama() -> None:
    uhr = [100.0]
    a, b = Probe("a:1b"), Probe("b:1b")
    reg = S.Register([a, b], uhr=lambda: uhr[0])

    class Kanal:
        def __init__(self) -> None:
            self.werte: list = []

        def json(self, status, wert):
            self.werte.append((status, wert))

        def kopf(self, status, art):
            pass

        def teil(self, daten):
            self.werte.append((200, json.loads(daten)))
            return True

    def frage(name: str, **zusatz) -> list:
        k = Kanal()
        S.bearbeiten(reg, "POST", "/api/generate", json.dumps({"model": name, "prompt": "x", "stream": False, **zusatz}).encode(), k)
        return k.werte

    frage("a:1b", keep_alive="10s")
    assert [m["name"] for m in S.ps(reg)["models"]] == ["a:1b"]
    uhr[0] += 5
    assert S.ps(reg)["models"][0]["size_vram"] == 0
    frage("b:1b")                                   # höchstens ein Modell: a wird für b entladen
    assert a.freigegeben == 1 and [m["name"] for m in S.ps(reg)["models"]] == ["b:1b"]
    uhr[0] += 301
    assert reg.aufraeumen() == ["b:1b"] and b.freigegeben == 1 and S.ps(reg)["models"] == []
    frage("a:1b", keep_alive=0)                     # keep_alive 0: sofort entladen
    assert a.freigegeben == 2 and S.ps(reg)["models"] == []
    frage("a:1b", keep_alive=-1)
    assert S.ps(reg)["models"][0]["expires_at"].startswith("2318-")
    # leerer Prompt: lädt (ohne Antwort), mit keep_alive 0 entlädt er
    k = Kanal()
    S.bearbeiten(reg, "POST", "/api/generate", json.dumps({"model": "b:1b", "stream": False}).encode(), k)
    assert k.werte[0][1]["done_reason"] == "load" and b.geladen == 1 and a.freigegeben == 3
    S.bearbeiten(reg, "POST", "/api/generate", json.dumps({"model": "b:1b", "keep_alive": 0, "stream": False}).encode(), k)
    assert k.werte[1][1]["done_reason"] == "unload" and b.freigegeben == 2 and S.ps(reg)["models"] == []


def test_register_etikett_und_doppelte_namen() -> None:
    a = Probe("modell:latest")
    reg = S.Register([a])
    assert reg.holen("modell") is a and reg.holen("modell:latest") is a and reg.holen("modell:7b") is None
    with pytest.raises(ValueError, match="doppelt"):
        reg.anmelden(Probe("modell:latest"))
    with pytest.raises(TypeError):
        reg.anmelden(object())


def _bibliothek_grund() -> str | None:
    try:
        from uds7modell import nativ

        nativ.bibliothek()
    except Exception as f:  # noqa: BLE001
        return str(f)
    return None


@pytest.mark.skipif(_bibliothek_grund() is not None, reason="native UDiSCo-Bibliothek fehlt")
def test_echtes_kleines_modell_ueber_den_lader(tmp_path: Path) -> None:
    """Ein kleines UDS7-Modell (uds7modell_klein) im Ordner: entdeckt, in /api/tags, und eine Antwort über den Lader (CPU, torch)."""
    pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    import uds7modell_klein as K
    from uds7modell import konverter

    konverter.konvertieren(K.bauen(tmp_path / "q" / "probe-moe"), tmp_path / "modelle" / "probe-moe-uds7", faeden=1)
    (tmp_path / "modelle" / "kein-modell").mkdir()
    anbieter, gruende = S.entdecken([tmp_path / "modelle"])
    assert len(anbieter) == 1 and gruende == {}
    reg = S.Register(anbieter)
    a = anbieter[0]
    assert S.tags(reg)["models"][0]["size"] > 0 and a.geladen is False

    class Kanal:
        wert: ClassVar[dict] = {}

        def json(self, status, wert):
            Kanal.wert = {"status": status, **wert}

        def kopf(self, status, art):
            pass

        def teil(self, daten):
            return True

    S.bearbeiten(reg, "POST", "/api/generate", json.dumps({"model": a.name, "prompt": "Hallo", "stream": False, "raw": True,
                                                           "options": {"num_predict": 3, "temperature": 0}}).encode(), Kanal())
    assert Kanal.wert["status"] == 200, Kanal.wert
    assert isinstance(Kanal.wert["response"], str) and Kanal.wert["eval_count"] >= 1 and a.geladen is True
    assert [m["name"] for m in S.ps(reg)["models"]] == [a.name]
    reg.entladen(a)
    assert a.geladen is False


def test_abgelehnter_koerper_wird_verworfen(lauf) -> None:
    """Gegenprüfung 22.12.2026 (WinError 10053): auf 403 und 413 folgt die Antwort, ohne dass der ungelesene Körper die Verbindung
    zurücksetzt; nach einer 403 mit Körper bleibt dieselbe Verbindung für die nächste Anfrage nutzbar."""
    srv, _ = lauf
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
    c.request("POST", "/api/chat", body=b"x" * 200_000, headers={"Origin": "http://fremd.example"})
    r = c.getresponse()
    assert r.status == 403 and "Origin" in json.loads(r.read())["error"]
    c.request("GET", "/api/tags")
    r = c.getresponse()
    assert r.status == 200 and json.loads(r.read())["models"][0]["name"] == "probe:1b"
    c.close()
    for _ in range(5):
        st, _, roh = anfrage(srv, "POST", "/v1/chat/completions", roh=b"x" * (S.HOECHSTENS_KOERPER + 1))
        assert st == 413 and "größer" in json.loads(roh)["error"]["message"]
    import socket

    with socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=10) as s:
        s.sendall(b"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        antwort = b""
        while chunk := s.recv(65536):
            antwort += chunk
    assert antwort.startswith(b"HTTP/1.1 411") and b"Connection: close" in antwort and b"Content-Length fehlt" in antwort
