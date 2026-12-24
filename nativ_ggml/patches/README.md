# Patches an llama.cpp b13146

| Reihenfolge | Datei | Inhalt |
|---|---|---|
| 1 | `llama-b13146-init-from-user-optional.patch` | Stellen 1–6, 7a und 8–10 (`src/`, `include/llama.h`) |
| 2 | `ggml-b13146-cuda-graph-key-stapel.patch` | Schlüssel des CUDA-Graph-Speichers nach Stapelgröße (`ggml/src/ggml-cuda/ggml-cuda.cu`) |
| 3 | `ggml-b13146-cache-fill-registriert.patch` | Stelle 7b (`ggml/src/ggml-cuda/internal-ops.cu`) |
| 4 | `llama-b13146-moe-bypass.patch` | `llama_set_moe_bypass` für den Schalter `ggml_promptweg` (`ggml/src/ggml-backend.cpp`, `src/llama-context.{h,cpp}`) |

Anwenden im unveränderten Quellordner von llama.cpp b13146 mit `git apply -p1 <patch>` in dieser Reihenfolge. Prüfsummen und Bau:
[../README.md](../README.md). Lizenz: MIT wie llama.cpp.

## Die Stellen

- **1** – erste Stelle (`src/llama-model-loader.cpp`, `create_tensor`, Zweig ohne Datei): `llama_model_init_from_user` legt optionale
  Tensoren, die in den Metadaten des Aufrufers fehlen, nicht mehr als F32 an.
- **2** – zweite Stelle (ebenda): übersprungene Tensoren (`TENSOR_SKIP`) geben `nullptr` statt eines Asserts und zählen nicht in
  `n_created`/`size_data`.
- **3** – dritte Stelle (ebenda): ein zusammengelegtes Gewicht mit `TENSOR_SKIP_IF_VIRTUAL` gilt nur als virtuell, wenn die Metadaten
  es nicht aufzählen.
- **4** – vierte Stelle (`src/models/qwen4exp.cpp`): die Zeilenzahl von `per_layer_token_embd` kommt ohne Datei aus der Tensortabelle.
- **5** – fünfte Stelle (`include/llama.h`, `src/llama-model.cpp`): `llama_model_set_user_ptr_cb` – eigener Speicher des Aufrufers für
  einzelne Tensoren in Host-Puffertypen.
- **6** – sechste Stelle (`include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-moe-cache.{h,cpp}`): `llama_moe_cache_get_stats` –
  Zähler des (in llama.cpp als [EXPERIMENTAL] markierten) Expertencaches je Kontext.
- **7a** – siebte Stelle, Teil a (`src/llama-moe-cache.cpp`, `supports_in_graph`): Suche und Füllen des Expertencaches im Graphen auch
  für Host-Gewichte in registriertem fremdem Speicher.
- **7b** – siebte Stelle, Teil b (`ggml/src/ggml-cuda/internal-ops.cu`, `cache_fill`, dritter Patch): registrierter Host-Speicher mit
  Geräteadresse genügt.
- **8** – achte Stelle (`include/llama.h`, `src/llama-model.{h,cpp}`, `src/llama-moe-cache.cpp`): `llama_model_add_user_mapping` –
  Datei-Abbilder des Aufrufers, aus denen der Leser des Expertencaches Fehlgriffe liest; `LLAMA_MOE_CACHE_READER_BUFFERED=1`.
- **9** – neunte Stelle (`include/llama.h`, `src/llama-context.{h,cpp}`, `src/llama-moe-cache.{h,cpp}`):
  `llama_moe_cache_get_reader_stats` und die Umgebungsvariablen `LLAMA_MOE_CACHE_READER_THREADS`, `_SLOTS`, `_PIECE_KIB`.
- **10** – zehnte Stelle (`src/llama-moe-cache.cpp`, `build_lookup`): `LLAMA_MOE_CACHE_ONE_PASS=1` – ein Durchgang statt zwei.
- **Graph-Schlüssel** (zweiter Patch, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml_cuda_graph_get_key`): Schlüssel des
  CUDA-Graph-Speichers nach Stapelgröße getrennt.
