"""Bauart `qwen4exp` (Qwen4-35B-A3B; GGUF `general.architecture` qwen4exp, config.json `qwen4_moe`), Repository 0.2.2.

Qwen4 ist seit Repository 0.2.2 als Bauart eingetragen. Qwen4 rechnet nur über den Rechenweg ggml (llama.cpp
b13146, `src/models/qwen4exp.cpp`, mit dem Patchsatz in `nativ_ggml/patches`); einen eigenen Python-Rechenweg gibt es für diese
Bauart nicht (`RECHENWEGE`, kein `Modell`). Der Eintrag liefert dem Konverter, was er braucht:

* Ablage: die Experten bleiben ganze Tensoren in den Tensorarchiven (`experten_regel` leer), so wie der Rechenweg ggml sie liest und
  wie am 11.12.2026 gemessen (69,12/69,81 gegen Ollama 49,38/49,63 Token/s); eine Expertenablage je Schicht wäre ein anderes Format
  ohne Messung.
* Zählung aus den Tensorformen (`zaehlung`), nie geschätzt: gesamt; Experten (`blk.<s>.ffn_{gate,up,down}_exps`); die PLE-Tabelle
  (`per_layer_token_embd`, n-Gramm-Hash-Einbettung); gerechnet = alles außer der nextn-/MTP-Schicht (`blk.<s>.nextn.*`, die ganze
  Schicht); aktiv je Token = gerechnete Tensoren außer Experten und PLE-Tabelle + `expert_used_count` Experten je gerechneter Schicht
  + die je Token nachgeschlagenen PLE-Zeilen: `(ple.ngram_size - 1) * ple.heads_per_ngram` Zeilen der Breite
  `embedding_length_per_layer_input` je PLE-Schicht (wie `ple_n_heads`/`ple_head_dim` in llama.cpp b13146 `qwen4exp.cpp`).
  Die Einbettung `token_embd` zählt wie bei den übrigen Bauarten ganz.

Geprüft wird beim Konvertieren nur, was die Zählung braucht (Familie, Schichtzahl, Expertenzahl, top-k, PLE-Schlüssel); ob llama.cpp
das Modell annimmt, prüft der Rechenweg ggml beim Laden (Trockenlauf gegen den Plan)."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from uds7modell.fehler import BauartFehler

FAMILIE = "qwen4_moe"
GGUF_FAMILIE = "qwen4exp"
#: Rechenwege dieser Bauart (der Lader lehnt den Python-Weg mit Grund ab)
RECHENWEGE = ("ggml",)
_G = GGUF_FAMILIE + "."
EXPERTEN = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
PLE_TABELLE = "per_layer_token_embd.weight"


def ist_gguf(namen: Any) -> bool:
    return "token_embd.weight" in namen or any(str(n).startswith("blk.") for n in namen)


def _schicht(name: str) -> int | None:
    t = str(name).split(".")
    return int(t[1]) if len(t) > 2 and t[0] == "blk" and t[1].isdecimal() else None


def nextn_schichten(namen: Sequence[str] | set[str]) -> set[int]:
    """Schichten mit nextn-/MTP-Tensoren (`blk.<s>.nextn.*`): die ganze Schicht gehört zum MTP-Teil."""
    return {s for n in namen if (s := _schicht(n)) is not None and str(n).split(".")[2] == "nextn"}


def ist_experte(name: str) -> bool:
    t = str(name).split(".")
    return len(t) == 4 and t[0] == "blk" and t[2] in EXPERTEN and t[3] == "weight"


def gerechnet(namen: Sequence[str] | set[str]) -> list[str]:
    """Tensoren, die der Rechenweg ggml ohne MTP rechnet: alles außer den nextn-Schichten."""
    mtp = nextn_schichten(namen)
    return [n for n in namen if _schicht(n) not in mtp]


def experten_regel(konfiguration: dict[str, Any], tensoren: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Keine Expertenablage: die Experten bleiben ganze Tensoren (Rechenweg ggml). Nur GGUF; eine safetensors-Quelle (Hersteller-
    ordner) hat noch keine Abbildung auf die GGUF-Namen und wird abgelehnt."""
    if not ist_gguf(tensoren):
        raise BauartFehler(f"{FAMILIE}: nur GGUF-Quellen ({GGUF_FAMILIE}); safetensors haben noch keine Abbildung auf llama.cpp")
    return {}


def _md(md: dict[str, Any], k: str) -> Any:
    if _G + k not in md:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: Metadatum {_G + k} fehlt")
    return md[_G + k]


def zaehlung(konfiguration: dict[str, Any], formen: dict[str, Sequence[int]]) -> dict[str, Any]:
    """Zählung aus den Tensorformen `formen` (Name -> Form) und den GGUF-Metadaten `konfiguration` (siehe Moduldoku)."""
    namen = list(formen)
    n_exp, k = int(_md(konfiguration, "expert_count")), int(_md(konfiguration, "expert_used_count"))
    if not 0 < k <= n_exp:
        raise BauartFehler(f"GGUF {GGUF_FAMILIE}: expert_used_count {k} bei expert_count {n_exp}")
    p = {n: int(math.prod(formen[n])) for n in namen}
    for n in namen:
        if ist_experte(n) and int(formen[n][0]) != n_exp:
            raise BauartFehler(f"{n}: {formen[n][0]} Experten statt expert_count {n_exp}")
    rechnet = set(gerechnet(namen))
    gesamt = sum(p.values())
    exp = sum(v for n, v in p.items() if ist_experte(n))
    exp_g = sum(v for n, v in p.items() if ist_experte(n) and n in rechnet)
    ple = p.get(PLE_TABELLE, 0)
    ple_zeilen = 0
    if PLE_TABELLE in p:
        schichten = list(_md(konfiguration, "ple.layers") or [])
        je = (int(_md(konfiguration, "ple.ngram_size")) - 1) * int(_md(konfiguration, "ple.heads_per_ngram"))
        breite = int(_md(konfiguration, "embedding_length_per_layer_input"))
        if je <= 0 or breite != int(formen[PLE_TABELLE][-1]):
            raise BauartFehler(f"{PLE_TABELLE}: {je} Köpfe, Breite {breite} gegen Form {list(formen[PLE_TABELLE])}")
        ple_zeilen = len(schichten) * je * breite
    gerech = sum(v for n, v in p.items() if n in rechnet)
    aktiv = gerech - exp_g - (ple if PLE_TABELLE in rechnet else 0) + exp_g * k // n_exp + ple_zeilen
    return {"parameter": gesamt, "parameter_experten": exp, "parameter_ple": ple, "parameter_gerechnet": gerech,
            "parameter_nur_abgelegt": gesamt - gerech, "parameter_aktiv": aktiv,
            "aktiv_regel": (f"gerechnete Tensoren außer Experten und PLE-Tabelle + {k} von {n_exp} Experten je Schicht "
                            f"(expert_used_count) + {ple_zeilen} PLE-Werte je Token (nachgeschlagene Zeilen); nextn-/MTP-Schicht nicht"),
            "quelle": "Tensorformen der Quelle"}
