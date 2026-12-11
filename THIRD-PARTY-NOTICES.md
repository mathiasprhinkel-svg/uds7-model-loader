# Hinweise zu Fremdbestandteilen

## ggml / llama.cpp (MIT)

1. `referenz/uds7modell/quanten.py` enthält die Rastertabellen `iq3xxs_grid`, `iq3s_grid`, `ksigns_iq2xs` und `kvalues_iq4nl`
   aus ggml und folgt der Rechenfolge von `dequantize_row_q8_0`, `dequantize_row_q6_K`, `dequantize_row_iq3_xxs`,
   `dequantize_row_iq3_s` und `dequantize_row_iq4_xs`, damit die Entpackung bitgleich zu ggml ist. Die Tabellen wurden aus der
   ggml-Bibliothek gelesen, die llama_cpp_python 0.3.35 mitbringt (ggml 0.20.0).
2. `nativ_ggml/patches/*.patch` sind Änderungen an llama.cpp/ggml, Fassung b13146
   ([github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)). Sie stehen wie llama.cpp unter der MIT-Lizenz.
   Was sie ändern, steht in [nativ_ggml/README.md](nativ_ggml/README.md).
3. Der Host `nativ_ggml/uds7_ggml.cpp` wird gegen die Kopfdateien `include/llama.h` und `ggml/include/*.h` von llama.cpp b13146
   übersetzt und lädt die llama.cpp-Bibliotheken zur Laufzeit aus einem Ordner, den der Aufrufer nennt. llama.cpp selbst ist nicht
   Teil dieses Repositorys.

Wer eine mit diesen Patches gebaute llama.cpp weitergibt, legt diesen Lizenztext und einen Hinweis auf die Änderungen bei.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Nicht Teil dieses Repositorys

- **UDiSCo-Bibliotheken** (`udisco_uds7`, `udisco_karte`): kommen mit dem UDiSCo-Werkzeug
  ([threadcore.de/udisco](https://threadcore.de/udisco/)) und stehen unter dessen Lizenz.
- **CUDA-Laufzeit** (cudart, cuBLAS) für den Rechenweg ggml: NVIDIA-Lizenzbedingungen.
- **OpenMP-Laufzeit:** torch bringt unter Windows `libiomp5md.dll` mit; eine LLVM-`libomp` steht unter Apache-2.0 mit
  LLVM-Ausnahme. Keine davon liegt in diesem Repository.
- **transformers** (`Qwen3_5MoeForCausalLM`, Apache-2.0) dient nur in einem Test als Referenz, wenn es installiert ist; es wird
  kein Code daraus übernommen.
