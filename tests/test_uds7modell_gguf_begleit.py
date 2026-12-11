"""GGUF ohne Herstellerordner (qwen4 aus Ollama, 11.12.2026): Chat-Vorlage und Ende-Token aus `quelle/gguf_metadaten.json`.

Positiv: ohne chat_template.jinja/tokenizer_config.json kommt `tokenizer.chat_template` der GGUF, `stop_ids` enthält
`tokenizer.ggml.eos_token_id`. Negativ: eine vorhandene chat_template.jinja hat Vorrang; ohne GGUF-Metadaten bleibt es bei „keine“.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "referenz"))

from uds7modell import lader


class _Modell:
    def __init__(self, dateien: dict[str, bytes]) -> None:
        self._d = dateien
        self.name = "test"

    def datei(self, name: str) -> bytes | None:
        return self._d.get(name)

    def konfiguration(self) -> dict:
        return {}


class _Tok:
    def id_von(self, token: str) -> int | None:
        return {"<|im_end|>": 7}.get(token)


def _md(**werte) -> bytes:
    return json.dumps({"version": 3, "metadaten": werte}).encode("utf-8")


def test_vorlage_aus_gguf_metadaten():
    m = _Modell({"gguf_metadaten.json": _md(**{"tokenizer.chat_template": "{{ messages[0].content }}"})})
    vorlage, herkunft = lader.chat_vorlage(m)
    assert vorlage == "{{ messages[0].content }}" and herkunft.endswith("tokenizer.chat_template")


def test_jinja_datei_hat_vorrang():
    m = _Modell({"chat_template.jinja": b"A", "gguf_metadaten.json": _md(**{"tokenizer.chat_template": "B"})})
    assert lader.chat_vorlage(m) == ("A", "quelle/chat_template.jinja")


def test_ohne_metadaten_keine_vorlage():
    assert lader.chat_vorlage(_Modell({})) == (None, "keine")


def test_ende_token_aus_gguf():
    m = _Modell({"gguf_metadaten.json": _md(**{"tokenizer.ggml.eos_token_id": 248046})})
    assert lader.stop_ids(m, _Tok()) == {248046, 7}
    assert lader.stop_ids(_Modell({}), _Tok()) == {7}
