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

## In `llama-common` eingebaut: nlohmann/json, cpp-httplib, subprocess.h

Wer eine gebaute `llama-common` weitergibt, legt auch diese Texte bei. `subprocess.h` (sheredom) ist gemeinfrei.

### nlohmann/json (MIT)

```
MIT License

Copyright (c) 2013-2025 Niels Lohmann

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

### cpp-httplib (MIT)

```
The MIT License (MIT)

Copyright (c) 2017 yhirose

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

## In den Rechenbibliotheken eingebaut: sgemm, YaRN, CUB

Diese Teile stecken in `ggml-cpu-*` (sgemm, YaRN) und `ggml-cuda` (YaRN, CUB).

### llamafile sgemm (MIT)

```
Copyright 2024 Mozilla Foundation

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### YaRN (MIT)

```
Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### CUB aus der NVIDIA CUDA Core Compute Library (BSD-3-Clause)

```
Copyright (c) 2011, Duane Merrill. All rights reserved.
Copyright (c) 2011-2018, NVIDIA CORPORATION. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Nur in den Server-Archiven (`uds7ml-server`): mtmd aus llama.cpp b13146

stb_image, miniaudio and subprocess.h (public domain option), SHA-1 by Steve Reid and SHA-256 by Igor Pavlov (public domain).

xxHash Library
Copyright (c) 2012-2021 Yann Collet
All rights reserved.

BSD 2-Clause License (https://www.opensource.org/licenses/bsd-license.php)

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Vorkonvertierte Modelle: Inkling-2-Mini (Apache-2.0 mit Model Acceptable Use Policy)

Die UDS7-Fassung von `thinkingmachines/Inkling-2-Mini` (Thinking Machines Lab, Inc.; Basis `Inkling-2-Mini-Base`) ist eine
veränderte Fassung der Gewichte und steht unter derselben Lizenz wie das Original: Apache License 2.0
(https://www.apache.org/licenses/LICENSE-2.0). Zusätzlich gilt die Model Acceptable Use Policy von Thinking Machines Lab
(https://thinkingmachines.ai/model-acceptable-use-policy/) ausdrücklich auch für jede veränderte Fassung: Wer das Modell
nutzt oder über ein Produkt anderen zugänglich macht, ist an die dortigen Einschränkungen gebunden und muss Endnutzer nach
deren Abschnitt „Disclosure“ informieren. Lizenztext, Richtlinie im Wortlaut und Prüfsummen: `lizenzen/inkling-2-mini/`.

## Nicht Teil dieses Repositorys

- **UDiSCo-Bibliotheken** (`udisco_uds7`, `udisco_karte`): kommen mit dem UDiSCo-Werkzeug
  ([threadcore.de/udisco](https://threadcore.de/udisco/)) und stehen unter dessen Lizenz.
- **CUDA-Laufzeit** (cudart, cuBLAS) für den Rechenweg ggml: NVIDIA-Lizenzbedingungen.
- **OpenMP-Laufzeit:** torch bringt unter Windows `libiomp5md.dll` mit; eine LLVM-`libomp` steht unter Apache-2.0 mit
  LLVM-Ausnahme. Keine davon liegt in diesem Repository.
- **transformers** (`Qwen3_5MoeForCausalLM`, Apache-2.0) dient nur in einem Test als Referenz, wenn es installiert ist; es wird
  kein Code daraus übernommen.
