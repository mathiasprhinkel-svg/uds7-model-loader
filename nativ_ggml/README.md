# Rechenweg ggml: Host `uds7_ggml` und Patchsatz für llama.cpp b13146

Der Rechenweg ggml (`--tempo rechenweg=ggml`) lässt llama.cpp/ggml direkt auf den GGUF-Blöcken rechnen, die der Konverter
unverändert in den UDS7-Archiven abgelegt hat. Der Host `uds7_ggml` (C++, `uds7_ggml.cpp`) lädt llama.cpp und die
UDiSCo-Bibliothek zur Laufzeit, baut das Modell mit `llama_model_init_from_user` aus dem GGUF-Kopf und schreibt jeden Tensor aus dem
Archiv in den ggml-Puffer. Eine GGUF-Datei entsteht dabei nicht.

Gebraucht werden:

1. llama.cpp **b13146** mit dem Patchsatz aus `patches/` (Quelle selbst holen und bauen, siehe unten),
2. der Host `uds7_ggml` aus diesem Ordner,
3. die UDiSCo-Bibliothek `udisco_uds7` aus dem UDiSCo-Werkzeug ([threadcore.de/udisco](https://threadcore.de/udisco/)).

Belegt ist dieser Weg unter **Windows mit CUDA** (NVIDIA GeForce RTX 5060 Ti, CUDA 13.5); auf der CPU ist er mit einem kleinen
Modell geprüft. Unter Linux ist er mit GCC in WSL gebaut und dort mit CUDA gelaufen, auf einem
eigenen Linux-System nicht (**UNVERIFIED**). Vulkan auf einer Karte ist nicht ausgeführt: **UNVERIFIED**.

## 1. Quelle llama.cpp b13146

| Angabe | Wert |
|---|---|
| Projekt | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), Lizenz MIT |
| Tag | `b13146` (veröffentlicht 10.12.2026) |
| Quellarchiv | `https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13146.tar.gz` |
| SHA-256 des Quellarchivs | `c2caf6f176ce6ae7a5d36437c18c64284bcfb7ffad8c790eaacd310164b25c37` (40.679.965 Byte) |

```text
curl -L -o llama.cpp-b13146-src.tar.gz https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13146.tar.gz
sha256sum llama.cpp-b13146-src.tar.gz          (Windows: certutil -hashfile llama.cpp-b13146-src.tar.gz SHA256)
tar -xzf llama.cpp-b13146-src.tar.gz
```

Alternativ `git clone --branch b13146 --depth 1 https://github.com/ggml-org/llama.cpp`.

## 2. Patchsatz anwenden

Die Patches liegen mit LF-Zeilenenden im Repository (`.gitattributes`). Reihenfolge:

| Nr. | Datei | SHA-256 |
|---|---|---|
| 1 | `patches/llama-b13146-init-from-user-optional.patch` | `d3d989614084d372cff771ca2a54ab6a7325d7bb72a78d02d0e86d28b1224655` |
| 2 | `patches/ggml-b13146-cuda-graph-key-stapel.patch` | `0a7100953b4eb444e17670a6035ddfe8e4626864cd6dc3b28f90c8f1cb7540cc` |
| 3 | `patches/ggml-b13146-cache-fill-registriert.patch` | `251f01bc24dc86fd216af822e5e524fc7de99d9238dd64fea6e751612d7f3cff` |
| 4 | `patches/llama-b13146-moe-bypass.patch` | `2cf251d714502e7aed92771695fb1b22ea033e6512afe40a1549bef0c9404fd6` |
| 5 | `patches/llama-b13146-mtp-entwurfslaenge.patch` | `06b86e22343a5467c857ea050d32d4e32fb505fe7a0fee653be6d4caf37d518e` |
| 6 | `patches/llama-b13146-schicht.patch` | `fac027ea894cf0dd05f94dc7da4c23305ad7226467c7c90920b4fd517039e576` |

```text
cd llama.cpp-b13146
git apply --check -p1 <repo>/nativ_ggml/patches/llama-b13146-init-from-user-optional.patch
git apply -p1 <repo>/nativ_ggml/patches/llama-b13146-init-from-user-optional.patch
git apply -p1 <repo>/nativ_ggml/patches/ggml-b13146-cuda-graph-key-stapel.patch
git apply -p1 <repo>/nativ_ggml/patches/ggml-b13146-cache-fill-registriert.patch
git apply -p1 <repo>/nativ_ggml/patches/llama-b13146-moe-bypass.patch
git apply -p1 <repo>/nativ_ggml/patches/llama-b13146-mtp-entwurfslaenge.patch
git apply -p1 <repo>/nativ_ggml/patches/llama-b13146-schicht.patch
```

(`git apply` arbeitet auch in einem entpackten Ordner ohne Git-Repository; `patch -p1 < datei` geht ebenso.) Alle sechs Patches
greifen in dieser Reihenfolge auf einen unveränderten b13146-Stand; sie berühren 16 Dateien (896 Zeilen hinzu, 45 entfernt).

### Was die Patches ändern (Stellen 1–10)

| Stelle | Patch | Datei(en) | Änderung |
|---|---|---|---|
| 1 | 1 | `src/llama-model-loader.cpp` (`create_tensor`, Zweig ohne Datei) | `llama_model_init_from_user` legt optionale Tensoren, die in den Metadaten des Aufrufers fehlen, nicht mehr als F32 an (bei Qwen3.5/3.6-MoE etwa `ffn_gate_up_exps`, `attn_q/k/v.bias`, `attn_k.k_scale`, `attn_v.v_scale`) |
| 2 | 1 | `src/llama-model-loader.cpp` | übersprungene Tensoren (`TENSOR_SKIP`, etwa eine nextn-Schicht ohne MTP) geben `nullptr` zurück statt eines Asserts und zählen nicht in `n_created`/`size_data` |
| 3 | 1 | `src/llama-model-loader.cpp` | ein zusammengelegtes Gewicht mit `TENSOR_SKIP_IF_VIRTUAL` gilt nur dann als virtuell, wenn die Metadaten es nicht aufzählen |
| 4 | 1 | `src/models/qwen4exp.cpp` (`per_layer_token_embd`) | ohne Datei kommt die Zeilenzahl der PLE-Tabelle aus der Tensortabelle der Metadaten |
| 5 | 1 | `include/llama.h`, `src/llama-model.cpp` | `llama_model_set_user_ptr_cb`: im Nutzermodus stellt der Aufrufer für einzelne Tensoren in Host-Puffertypen eigenen Speicher (etwa ein Datei-Abbild roh abgelegter Tensoren) |
| 6 | 1 | `include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-moe-cache.{h,cpp}` | `llama_moe_cache_get_stats`: Zähler des Expertencaches (Treffer, Fehlgriffe, hochgeladene Bytes) je Kontext abfragen; der Expertencache ist in llama.cpp als [EXPERIMENTAL] markiert |
| 7a | 1 | `src/llama-moe-cache.cpp` (`supports_in_graph`) | Suche und Füllen des Expertencaches im Graphen auch für Host-Gewichte in registriertem fremdem Speicher |
| 7b | 3 | `ggml/src/ggml-cuda/internal-ops.cu` (`cache_fill`) | das Füllen nimmt registrierten Host-Speicher mit Geräteadresse an (`cudaPointerGetAttributes`), nicht nur `cudaMallocHost` |
| 8 | 1 | `include/llama.h`, `src/llama-model.{h,cpp}`, `src/llama-moe-cache.cpp` | `llama_model_add_user_mapping`: der Aufrufer meldet Datei-Abbilder an, aus denen der Leser des Expertencaches Fehlgriffe liest; `LLAMA_MOE_CACHE_READER_BUFFERED=1` liest gepuffert statt mit Direct I/O |
| 9 | 1 | `include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-moe-cache.{h,cpp}` | `llama_moe_cache_get_reader_stats`: Zähler des Lesers; Fäden, Plätze und Stückgröße über `LLAMA_MOE_CACHE_READER_THREADS`, `_SLOTS`, `_PIECE_KIB` (Vorgaben wie upstream 8 / 32 / 2048) |
| 10 | 1 | `src/llama-moe-cache.cpp` (`build_lookup`) | `LLAMA_MOE_CACHE_ONE_PASS=1`: die Experten rechnen in einem Durchgang nach den Kopien der Fehlgriffe; Vorgabe aus (zwei Durchgänge wie upstream) |
| – | 2 | `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_graph_get_key`) | Prefill und Erzeugung teilen sich nicht mehr den Schlüssel des CUDA-Graph-Speichers (Schlüssel nach Stapelgröße 1–8 getrennt, größere teilen einen); vermeidet die Neuaufzeichnung nach jedem Prefill |
| – | 4 | `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`, `include/llama.h`, `src/llama-context.{h,cpp}` | `llama_set_moe_bypass`: kurze Prompts ohne Expertencache und ohne `op_offload` rechnen; wirkt nur mit dem Schalter `ggml_promptweg` (Vorgabe aus), Tempo UNVERIFIED |
| – | 6 | `include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`, `ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp` | Schichtweg für lange Eingaben: die Karte rechnet die Eingabe Schicht für Schicht; Grenzen 393.216 Token und 14 GiB Zwischenablage |

Ohne die Stellen 5–10 läuft der Host weiter; die zugehörigen Schalter melden dann ihren Grund. Ohne Stelle 1 legt llama.cpp für
Qwen3.5/3.6-MoE überzählige Tensoren an und das Laden scheitert.

## 3. llama.cpp bauen

### Windows (belegt)

Benutzt wurden Visual Studio Build Tools (MSVC und clang-cl), CMake, Ninja und CUDA 13.5.0.

**Achtung, OpenMP:** Ohne die Angabe `OpenMP_libomp_LIBRARY` findet CMake oft die `libomp.lib` von Visual Studio. Die Bibliotheken
verlangen dann `libomp140.x86_64.dll`. Microsoft erlaubt deren Weitergabe nicht, und auf Rechnern ohne Visual Studio fehlt sie meist:
`ggml-base.dll` und `llama.dll` laden dort nicht. Deshalb wird gegen den Namen `libiomp5md.dll` gebunden; `nativ_ggml/libiomp5md.def`
nennt die Funktionen, die Datei selbst ist eine umbenannte Kopie der `libomp.dll` von LLVM.

```text
rem <basis> = voller Pfad mit Schrägstrichen; er steht später in den Bibliotheken, also ohne Benutzernamen wählen
rem Eingabeaufforderung x64 von Visual Studio, LLVM vorn im PATH
set PATH=C:\Program Files\LLVM\bin;%PATH%
lib /def:<repo>\nativ_ggml\libiomp5md.def /machine:x64 /out:<basis>/libiomp5md.lib

rem CPU-Teil und llama (clang, alle CPU-Varianten, OpenMP)
cmake -G Ninja -S <basis>/llama.cpp-b13146 -B bau-llama -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_TOOLCHAIN_FILE=<basis>/llama.cpp-b13146/cmake/x64-windows-llvm.cmake ^
      -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=ON -DBUILD_SHARED_LIBS=ON ^
      -DOpenMP_libomp_LIBRARY=<basis>/libiomp5md.lib -DLLAMA_BUILD_COMMON=ON -DLLAMA_OPENSSL=OFF ^
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build bau-llama --target llama llama-common

rem CUDA-Backend (MSVC als Wirtscompiler): RTX 20 = 75, RTX 30 = 86, RTX 40 = 89, RTX 50 = 120a
cmake -G Ninja -S <basis>/llama.cpp-b13146 -B bau-cuda -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
      -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_CPU=OFF -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=OFF ^
      "-DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;89-real;120a-real" -DLLAMA_OPENSSL=OFF ^
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build bau-cuda --target ggml-cuda
```

Alle erzeugten DLLs (`llama.dll`, `llama-common.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu-*.dll`, `ggml-cuda.dll`) kommen in **einen** Ordner,
dazu `libomp.dll` von LLVM unter dem Namen `libiomp5md.dll` und die CUDA-Laufzeit (cudart, cuBLAS) der Fassung, mit der gebaut wurde.
Gemessen ist nur eine RTX 50; der Code für RTX 20, 30 und 40 ist gebaut, aber **ungetestet**. Mit neuerem MSVC verlangt nvcc
`-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`.

**OpenMP im selben Prozess wie torch:** torch bringt unter Windows die Intel-OpenMP-Laufzeit `libiomp5md.dll` mit. Werden die
ggml-Bibliotheken gegen eine andere OpenMP-Laufzeit gelinkt, laufen zwei Laufzeiten im Prozess (OMP Error #15). Mit dem Namen
`libiomp5md` aus dem Bau oben benutzt ggml die bereits geladene Laufzeit. Ohne OpenMP (`-DGGML_OPENMP=OFF`) rechnet ggml auf der Messmaschine langsamer.

### Linux (in WSL gebaut und gelaufen, eigenes Linux UNVERIFIED)

```text
cmake -S llama.cpp-b13146 -B bau-llama -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_CUDA=ON -DLLAMA_BUILD_COMMON=ON
cmake --build bau-llama -j
```

Die `.so`-Dateien (`libllama.so`, `libllama-common.so`, `libggml*.so`) kommen in einen Ordner. `llama-common` lädt der Lader
von dort selbst vor, `LD_LIBRARY_PATH` ist nicht nötig.

## 4. Host `uds7_ggml` und Bibliothek `uds7_spec` bauen

Der Host braucht beim Bau nur die Kopfdateien von llama.cpp b13146 (`include/llama.h`, `ggml/include/*.h`); die Funktionen der
Patchstellen sucht er erst zur Laufzeit in den gebauten Bibliotheken. Er übersetzt keinen fremden Quelltext. Unter Windows (Visual
Studio Build Tools, Ninja) baut er gegen die gepatchte und gegen die unveränderte Quelle.

```text
rem Windows (Developer-Eingabeaufforderung x64 von Visual Studio)
cmake -G Ninja -S nativ_ggml -B bau-ggml -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_QUELLE=<llama.cpp-b13146 mit Patchsatz> ^
      -DLLAMA_CPP_BAU=<voller Pfad von bau-llama>
cmake --build bau-ggml

# Linux
cmake -S nativ_ggml -B bau-ggml -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_QUELLE=<llama.cpp-b13146 mit Patchsatz> \
      -DLLAMA_CPP_BAU=<voller Pfad von bau-llama>
cmake --build bau-ggml -j
```

Ergebnis: `uds7_ggml.dll` und `uds7_spec.dll` (Windows) bzw. `libuds7_ggml.so` und `libuds7_spec.so` (Linux). Die Fassung des Hosts (`u7g_fassung`) muss zur Python-Seite
passen (`uds7modell.ggml.HOST_FASSUNG`); beide kommen aus demselben Repository-Stand.

`uds7_spec` rechnet die MTP-Spekulation und ist gegen `llama-common` aus `bau-llama` gebunden. Beide Dateien gehören in denselben
Ordner. Ohne `LLAMA_CPP_BAU` entsteht nur der Host: Der Lader warnt dann bei Modellen mit MTP-Schicht (Qwen4, Qwen3.8, Qwen3.6 BF16),
rechnet ohne Spekulation weiter und erreicht die im README genannten Tempowerte dieser Modelle nicht.

## 5. Umgebung

| Variable | Bedeutung |
|---|---|
| `UDISCO_LIB` | Pfad der UDiSCo-Bibliothek, wenn sie nicht an einem Ort des Werkzeug-Setups liegt |
| `UDS7_GGML_HOST` | Pfad der gebauten `uds7_ggml.dll` / `libuds7_ggml.so` (oder Tempo `ggml_host=`) |
| `UDS7_GGML_LLAMA` | Ordner mit den gebauten llama.cpp-/ggml-Bibliotheken (oder Tempo `ggml_ordner=`) |
| `UDS7_GGML_SPEC` | Pfad von `uds7_spec` (nur MTP-Spekulation; sonst neben dem Host gesucht) |
| `UDS7_GGML_PROTOKOLL` | `0` schaltet das Protokoll von llama.cpp ab (Vorgabe `1`) |
| `LLAMA_MOE_CACHE_READER_BUFFERED`, `LLAMA_MOE_CACHE_READER_THREADS`, `LLAMA_MOE_CACHE_READER_SLOTS`, `LLAMA_MOE_CACHE_READER_PIECE_KIB`, `LLAMA_MOE_CACHE_ONE_PASS` | Schalter der Stellen 8–10 (siehe oben) |

Aufruf:

```text
set UDS7_GGML_HOST=<bau-ggml>\uds7_ggml.dll
set UDS7_GGML_LLAMA=<Ordner mit llama.dll, ggml*.dll und der CUDA-Laufzeit>
uds7modell antworten <modell-uds7> --prompt "Hallo" --geraet cuda:0 --tempo rechenweg=ggml
```

Die Tests des Hosts (`tests/test_uds7modell_ggml.py` und weitere) laufen nur mit gesetztem `UDS7_GGML_HOST` und `UDS7_GGML_LLAMA`;
ohne sie werden sie mit Grund übersprungen.

### Geräte

`--geraet` wählt `cuda[:N]`, `vulkan[:N]` oder `cpu`. Der Host nimmt die N-te Karte in der Reihenfolge von ggml; welches Backend
das ist, bestimmt der Ordner in `UDS7_GGML_LLAMA`:

| Gerät | Ordner von llama.cpp | Prüfung vor dem Laden |
|---|---|---|
| `cuda[:N]` | Bau mit `-DGGML_CUDA=ON` (oben) | – |
| `vulkan[:N]` | Bau mit `-DGGML_VULKAN=ON`, ohne `ggml-cuda` im Ordner | ohne `ggml-vulkan` oder mit `ggml-cuda` im Ordner: Ablehnung mit Grund |
| `cpu` | Bau ohne Karten-Backend (nur `ggml-cpu*`) | sieht ggml eine Karte, lehnt der Lader ab (sonst lägen die Schichten auf der ersten Karte) |

Auch auf der CPU und mit Vulkan braucht der Nutzermodus die gepatchte `llama.dll` (optionale Tensoren, gebundene Ausgabe); die
Release-Fassung von llama.cpp lehnt manche Modelle sonst beim Anlegen der Tensoren ab. Gegenprobe zwischen zwei Geräten oder gegen
die GGUF-Datei: `uds7modell logits-lauf` und `uds7modell logits-vergleich`.

## Lizenz

Die Patches ändern llama.cpp/ggml und stehen wie llama.cpp unter der MIT-Lizenz (Copyright (c) 2023-2026 The ggml authors; Text in
[../THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md)). Wer eine mit diesen Patches gebaute llama.cpp weitergibt, legt den
MIT-Lizenztext und einen Hinweis auf die Änderungen bei. Der Host `uds7_ggml.cpp` steht unter der Apache License 2.0 dieses
Repositorys.
