**English** · [Deutsch](README.de.md)

# UDS7 Model Loader

**Store large language models losslessly in compressed archives and run them directly from there.** No GGUF file on disk, no extra
quantisation: every tensor is bit-identical to its source.

[![Release](https://img.shields.io/badge/release-0.6.0-2563eb)](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/v0.6.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-0f766e)](LICENSE)
[![Business enquiries](https://img.shields.io/badge/business-contact_us-b45309)](https://threadcore.de/kontakt.html)

![UDS7 Model Loader 0.6.0, measured on one RTX 5060 Ti 16 GB against Ollama](docs/titelbild-en.jpg)

## How fast is it?

One RTX 5060 Ti (16 GB) under Windows 11, measured on 29 December 2026 against Ollama 0.40.25. Same card, same questions, temperature 0,
up to 128 tokens per answer, context 4096. Each cell shows both run orders (UDS7 first / Ollama first).

| Model | UDS7 tokens/s | Ollama tokens/s | Difference |
|---|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | 95.28 / 98.86 | 55.93 / 57.77 | +70.4 % / +71.1 % |
| Qwen4-35B-A3B Q4_K_M, ring buffer | 82.47 / 82.98 | 57.68 / 57.52 | +43.0 % / +44.3 % |
| Qwen3.6-35B-A3B UD-Q3_K_S | 105.76 / 105.81 | 89.58 / 90.68 | +18.1 % / +16.7 % |
| Qwen3.8-27B Q4_K_M | 40.18 / 40.25 | 22.37 / 22.64 | +79.6 % / +77.8 % |
| Qwen3.6-35B-A3B BF16 | 29.13 / 29.15 | 23.25 / 23.06 | +25.3 % / +26.4 % |

What to know before quoting these numbers:

- **Much of the lead comes from speculative decoding (MTP).** For BF16, Ollama ran without it; with speculation switched off on both
  sides, UDS7 is 4 to 5 % ahead. For Qwen3.8, a path-to-path test of version 0.2.2 without speculation was roughly level, with Ollama slightly
  ahead (19.17 / 19.14 against 20.73 / 21.01 tokens/s).
- **The default Qwen4 setting needs more RAM than Ollama:** 23,144 MiB against about 9,878 MiB. The ring buffer lowers this to about
  2,462 MiB (peak working set) and costs some speed.
- **On two cards the lead is smaller.** Qwen3.8-27B is only 0.4 to 4.1 % ahead there, and slower on some questions.
- **For short questions, 0.6.0 is not faster than 0.5.0**, depending on the model equally fast or up to about 2 % slower. New is the speed on
  [long inputs](#long-inputs).
- The comparison with unmodified llama.cpp is [below](#comparison-with-ollama-and-llamacpp).
- These are our own measurements on one machine, not a promise for other systems.

### Comparison with Ollama and llama.cpp

Tokens/s on the RTX 5060 Ti 16 GB, two runs per cell in both orders, mean of 6 answers each. Higher is better.

| Model | Cards | UDS7 0.6.0 | Ollama 0.40.25 | llama.cpp, automatic | llama.cpp, hand-tuned | ninfer |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B Q4_K_M | one | 95.28 / 98.86 | 55.93 / 57.77 | 70.05 / 70.01 | 78.71 / 78.38 | cannot be measured |
| Qwen3.6-35B-A3B UD-Q3_K_S | one | 105.76 / 105.81 | 89.58 / 90.68 | 98.00 / 99.42 | 104.00 / 103.92 | not yet measured |
| Qwen3.8-27B Q4_K_M | one | 40.18 / 40.25 | 22.37 / 22.64 | 33.48 / 33.34 | 37.65 / 37.48 | cannot be measured |
| Qwen3.6-35B-A3B BF16 | one | 29.13 / 29.15 | 23.25 / 23.06 | 23.85 / 24.03 | 25.05 / 25.03 | not yet measured |
| Qwen4-35B-A3B Q4_K_M | two | 115.68 / 113.03 | 73.45 / 72.43 | 98.17 / 98.57 | not measured | cannot be measured |
| Qwen3.6-35B-A3B UD-Q3_K_S | two | 105.74 / 105.88 | 98.83 / 99.02 | 98.33 / 99.65 | not measured | not yet measured |
| Qwen3.8-27B Q4_K_M | two | 52.44 / 51.49 | 50.37 / 51.27 | 51.35 / 51.32 | not measured | cannot be measured |
| Qwen3.6-35B-A3B BF16 | two | 28.94 / 29.04 | 24.77 / 24.81 | 25.18 / 25.42 | not measured | not yet measured |

**On one card, UDS7 was fastest on all four models**, even against hand-tuned llama.cpp. The gap is smallest for UD-Q3_K_S, about 2 %.
**On two cards**, UDS7 led on three models; Qwen3.8 is a tie with llama.cpp.

- **UDiSCo version:** UDS7 values measured with UDiSCo 1.47.2 on 29 December 2026.
- **Not the same session:** UDS7 and Ollama ran on 29 December 2026, llama.cpp on 28 December 2026 on the same computer.
- **llama.cpp:** unmodified `llama-server` b13146 with the same GGUF file, questions and settings. *Automatic*: llama.cpp places the model
  itself; the faster path per model is shown, with or without MTP. *Hand-tuned*: only a few settings were tried, others may be faster; on two
  cards only the automatic mode was run.
- **BF16:** the GGUF file contains no MTP part, so only UDS7 uses speculation there. Without MTP, UDS7 reaches 24.28 / 24.31 tokens/s,
  slightly less than hand-tuned llama.cpp.
- **ninfer:** runs only on Linux. Qwen4-35B-A3B and Qwen3.8-27B cannot be measured here: ninfer needs the whole model on one card with more
  than 16 GB.
- **Quality:** the three answers per model were of equal quality for UDS7, Ollama and llama.cpp. This is only a sample.

### Long inputs

Qwen4-35B-A3B Q4_K_M on RTX 5060 Ti 16 GB, measured on 29 December 2026. From 32k context, the loader processes long inputs layer by layer on the
card. In every run the model found all three details hidden in the text.

| Context | Cards | UDS7 reading | UDS7 answer, tokens/s | llama.cpp reading | llama.cpp answer, tokens/s |
|---|---|---:|---:|---:|---:|
| 32k | one | 6.96 s | 77 to 81 | – | – |
| 64k | one | 14.22 s | 75 to 79 | – | – |
| 128k | one | 51.4 to 52.3 s | 65.4 to 68.5 | 54.8 s | 61.8 |
| 384k | two | 135.3 / 137.4 s | 20.87 / 20.86 | 137.9 / 138.0 s | 19.98 / 19.98 |

llama.cpp b13146 was hand-tuned; at 128k the best values from all attempts are shown. At 384k the lead is small: 0.3 to 2 % for reading, about 4 %
for the answer. Version 0.5.0 needed 1,679 s to read the input at 128k. At 32k and 64k context, this path makes short questions slower;
`--tempo ggml_schicht_ab=0` switches it off.

All settings: [German README](README.de.md#vergleich-mit-ollama-und-llamacpp).

All tables, memory figures, two-card results and older versions: [German README](README.de.md#geschwindigkeit).

## What works today

| | Status |
|---|---|
| Windows with NVIDIA RTX 50 series (CUDA) | measured |
| Windows with RTX 20, 30 and 40 series | code included, **untested** |
| Two identical cards | measured on Windows; the native server also in WSL |
| Linux, CPU only | libraries load, **running a model is unverified** |
| Linux with CUDA | included; the native server ran in WSL, native Linux and the Python loader are **unverified** |
| Vulkan | not run on a card yet |

Tested models: Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen3.5-2B. Six image, audio and vision model families also run directly from UDS7
([details, German](README.de.md#bild-video-und-audio)).

## Native server

`uds7ml-server` is a ready-to-run program for Windows and Linux without Python. It answers requests through an OpenAI-style interface, only on your
own computer (`127.0.0.1`) and without a login; do not expose it to a network. Two requests can share one context memory; the wording of the
answers can then differ from a single request. Download it from the [release](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/v0.6.0),
instructions (German): [docs/SERVER.md](docs/SERVER.md). The server is distributed as a program only; its source code is not part of this
repository.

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
3. Download `uds7-model-loader-0.6.0-bibliotheken-win-amd64.zip` from the
   [release](https://github.com/mathiasprhinkel-svg/uds7-model-loader/releases/tag/v0.6.0) and unpack it. Unpack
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
- Choosing cards a second time (`ggml_karten=neu`) for Qwen3.6-35B-A3B BF16 in the same Python process can abort with `out of memory`. A fresh
  process did not show this.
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
  [native server](docs/SERVER.md), [build and tests](docs/BAU-UND-PRUEFUNG.md), [changelog](CHANGELOG.md)

## Licence

Converter, loader, host and tests: [Apache License 2.0](LICENSE). The patches in `nativ_ggml/patches/` are MIT-licensed, like llama.cpp. The
UDiSCo library is not part of this repository and has its own licence. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
