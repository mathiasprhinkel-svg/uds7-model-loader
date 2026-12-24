"""BOS am Anfang eines ganzen Chat-Prompts wie llama-server/Ollama (add_special nach der Vokabel): der GGUF-Tokenizer kodierte
Prompts ohne BOS, Gemma4 (tokenizer.ggml.add_bos_token = true) rechnete dadurch außerhalb seiner Verteilung (23.12.2026,
Teacher-Forcing gegen llama.cpp b13146: ohne BOS Ausgaben wie '..1111'). Ohne Karte: Auswahl in `lader.prompt_ids`, kein doppeltes
BOS, Rohweg ohne Zusatz; beide Antwortwege bauen ihre IDs über `prompt_ids`."""
from __future__ import annotations

import inspect

from uds7modell import ggml, lader

BOS = 2


class _Gguf(ggml.GgufTokenizer):
    """Ersatz ohne llama.dll: `kodieren` wie llama_tokenize mit parse_special, `sondertoken` setzt BOS wie add_special."""

    def __init__(self, add_bos: bool) -> None:
        self.add_bos = add_bos

    def kodieren(self, text: str, *, sondertoken: bool = False) -> list[int]:
        ids = [BOS if t == "<bos>" else 100 + len(t) for t in text.split()]
        return ([BOS] if sondertoken and self.add_bos else []) + ids


class _Quelle:
    def kodieren(self, text: str) -> list[int]:
        return [7, 8]


def test_bos_vorn_wenn_vokabel_es_verlangt() -> None:
    assert lader.prompt_ids(_Gguf(True), "a bb") == [BOS, 101, 102]


def test_ohne_add_bos_unveraendert() -> None:
    assert lader.prompt_ids(_Gguf(False), "a bb") == [101, 102]


def test_kein_doppeltes_bos_wenn_vorlage_es_schon_setzt() -> None:
    assert lader.prompt_ids(_Gguf(True), "<bos> a") == [BOS, 101]


def test_zwei_bos_im_text_bleiben_zwei() -> None:
    # nur das von add_special zugefügte BOS fällt weg, nicht ein zweites aus dem Text selbst
    assert lader.prompt_ids(_Gguf(True), "<bos> <bos> a") == [BOS, BOS, 101]


def test_rohes_kodieren_bleibt_ohne_bos() -> None:
    # Gegenproben und Messungen kodieren Text weiter roh (gleiche IDs auf beiden Seiten)
    assert _Gguf(True).kodieren("a bb") == [101, 102]


def test_tokenizer_der_quelle_ohne_zusatz() -> None:
    assert lader.prompt_ids(_Quelle(), "egal") == [7, 8]


def test_beide_antwortwege_nutzen_prompt_ids() -> None:
    for weg in (ggml.GgmlModell.antworten, lader.GeladenesModell.antworten):
        quelle = inspect.getsource(weg)
        assert "prompt_ids(self.tok, prompt)" in quelle and ".kodieren(prompt)" not in quelle
