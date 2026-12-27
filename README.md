**English** · [Deutsch](README.de.md)

# UDS7 Model Loader

**Store large language models losslessly in compressed archives and run them directly from there.** No GGUF file on disk, no extra
quantisation: every tensor is bit-identical to its source.

[![Release](https://img.shields.io/badge/release-0.5.0-2563eb)](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/v0.5.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-0f766e)](LICENSE)
[![Business enquiries](https://img.shields.io/badge/business-contact_us-b45309)](https://threadcore.de/kontakt.html)

![UDS7 Model Loader 0.5.0, measured on one RTX 5060 Ti 16 GB against Ollama](docs/titelbild.jpg)

## How fast is it?

One RTX 5060 Ti (16 GB) under Windows 11, measured on 26 December 2026 against Ollama 0.40.25. Same card, same questions, temperature 0,
up to 128 tokens per answer, context 4096. Each cell shows both run orders (UDS7 first / Ollama first).

| Model | UDS7 tokens/s | Ollama tokens/s | Difference |
|---|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | 98.42 / 99.89 | 58.09 / 58.31 | +69.4 % / +71.3 % |
| Qwen4-35B-A3B Q4_K_M, ring buffer | 84.28 / 90.33 | 58.40 / 58.81 | +44.3 % / +53.6 % |
| Qwen3.6-35B-A3B UD-Q3_K_S | 107.01 / 106.98 | 90.83 / 91.17 | +17.8 % / +17.3 % |
| Qwen3.8-27B Q4_K_M | 40.25 / 40.67 | 22.75 / 22.83 | +77.0 % / +78.1 % |
| Qwen3.6-35B-A3B BF16 | 28.90 / 29.37 | 23.40 / 23.27 | +23.5 % / +26.2 % |

What to know before quoting these numbers:

- **Much of the lead comes from speculative decoding (MTP).** For BF16, Ollama ran without it; with speculation switched off on both
  sides, UDS7 is 5 to 6 % ahead. For Qwen3.8, a path-to-path test of version 0.2.2 without speculation was roughly level, with Ollama slightly
  ahead (19.17 / 19.14 against 20.73 / 21.01 tokens/s).
- **The default Qwen4 setting needs more RAM than Ollama:** 23,110 MiB against about 9,877 MiB. The ring buffer lowers this to about
  2,427 MiB (peak working set) and costs some speed.
- **On two cards the lead is smaller.** Qwen3.8-27B is only 1.1 to 1.5 % ahead there, and slower on some questions.
- A direct comparison with unmodified llama.cpp is not published yet.
- These are our own measurements on one machine, not a promise for other systems.

All tables, memory figures, two-card results and older versions: [German README](README.de.md#geschwindigkeit).

## What works today

| | Status |
|---|---|
| Windows with NVIDIA RTX 50 series (CUDA) | measured |
| Windows with RTX 20, 30 and 40 series | code included, **untested** |
| Two identical cards | measured on Windows |
| Linux, CPU only | libraries load, **running a model is unverified** |
| Linux with CUDA | not included yet |
| Vulkan | not run on a card yet |

Tested models: Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen3.5-2B. Six image, audio and vision model families also run directly from UDS7
([details, German](README.de.md#bild-video-und-audio)).

## Quick start (Windows, NVIDIA)

You need Python 3.11 or newer, Git, and the [GitHub CLI](https://cli.github.com/) (signed in once with `gh auth login`) for the model download.

1. Install the free [UDiSCo tool](https://threadcore.de/udisco/) (1.29.0 or newer). It provides the library that reads UDS7 archives.
2. Install the loader:

   ```text
   git clone https://github.com/mathiasprhinkel-svg/uds7-model-loader
   cd uds7-model-loader
   python -m venv .venv
   .venv\Scripts\python -m pip install .[chat,messen]
   .venv\Scripts\uds7modell bibliothek
   ```

   The last command checks that the UDiSCo library is found.
3. Download `uds7-model-loader-0.5.0-bibliotheken-win-amd64.zip` from the
   [release](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/v0.5.0) and unpack it. Unpack
   `cudart-llama-bin-win-cuda-13.5-x64.zip` from [llama.cpp b13146](https://github.com/ggml-org/llama.cpp/releases/tag/b13146) into the
   same folder. The [Visual C++ Redistributable (x64)](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) is also required.
4. Point the loader to that folder, download a converted model (about 15 GB), check it and ask a question:

   ```text
   set UDS7_GGML_LLAMA=C:\path\to\unpacked\libraries
   gh release download model-qwen3.6-35b-a3b-q3ks-uds7 -R mathiasprhinkel-svg/uds7-model-loader -D qwen3.6-uds7
   .venv\Scripts\uds7modell pruefen qwen3.6-uds7
   .venv\Scripts\uds7modell antworten qwen3.6-uds7 --prompt "Hello" --geraet cuda:0
   ```

   `set` is for the Command Prompt. In PowerShell use `$env:UDS7_GGML_LLAMA="C:\path\to\unpacked\libraries"`.

Command names are German: `konvertieren` converts, `pruefen` verifies, `antworten` answers, `gguf-export` writes the original GGUF back
byte for byte. Every command explains its options with `--help`.

## Converted models

| Model | Size | Download |
|---|---:|---|
| Qwen3.6-35B-A3B UD-Q3_K_S | 15.2 GB | [release](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.6-35b-a3b-q3ks-uds7) |
| Qwen3.8-27B Q4_K_M | 16.5 GB | [release](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.8-27b-q4km-uds7) |
| Qwen4-35B-A3B Q4_K_M | 36.0 GB | [release](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen4-35b-a3b-q4km-uds7) |
| Qwen3.6-35B-A3B BF16 | 47.7 GB | [release](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/model-qwen3.6-35b-a3b-bf16-uds7) |

The base models are licensed under Apache-2.0. Each release includes checksums, a manifest and the licence texts.

To convert your own model from safetensors or GGUF:

```text
uds7modell konvertieren <source> <target>/my-model-uds7
uds7modell pruefen <target>/my-model-uds7 --quelle <source>
```

Add `--quantisiert` to the first command for a quantised GGUF.

## How it works

The converter stores each tensor in UDS7 archives with a SHA-256 checksum, then reads everything back and compares it with the source. At run
time a small native host hands the weights from the archives straight to a patched llama.cpp (b13146). For mixture-of-experts models, the loader
decides which experts live on the card and which stay in RAM.

## Known limits

- Commands, file format and interfaces may still change before version 1.0.
- Speculative decoding can choose different tokens when two candidates are almost tied. `--tempo ggml_mtp=aus` turns it off.
- With long prompts, the same call can give different answers. The cause is still open.
- Qwen4-35B-A3B Q4_K_M occasionally writes wrong or foreign words in German, in this loader and in unmodified llama.cpp.
- The full list is in the [German README](README.de.md#grenzen-dieser-fassung).

## Business enquiries

ThreadCore helps companies run AI on their own hardware, so that data stays in house. That includes training for your requirements and
integration into existing systems.

**[Contact ThreadCore](https://threadcore.de/kontakt.html)** · [Local AI for companies (German)](https://threadcore.de/lokale-ki.html)

## Documentation and articles

- [Running Qwen4 from UDS7 on a 16 GB GPU](docs/artikel/running-qwen4-from-uds7-16-gb-gpu.md)
- [Can AI model weights be compressed without losing information?](https://buildforpeople.dev/articles/compress-ai-model-weights-without-losing-information)
- In German: [architecture](docs/ARCHITEKTUR.md), [file format](docs/FORMAT.md), [commands and Python API](docs/FUNKTIONEN.md),
  [build and tests](docs/BAU-UND-PRUEFUNG.md), [changelog](CHANGELOG.md)

## Licence

Converter, loader, host and tests: [Apache License 2.0](LICENSE). The patches in `nativ_ggml/patches/` are MIT-licensed, like llama.cpp. The
UDiSCo library is not part of this repository and has its own licence. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
