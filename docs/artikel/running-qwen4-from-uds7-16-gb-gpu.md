# Running Qwen4 from UDS7 on a 16 GB GPU

**Mathias P.R. Hinkel** · ThreadCore, Alzey, Germany · 26 December 2026 · [PDF](https://threadcore.de/udisco/assets/running-qwen4-from-uds7-16-gb-gpu-3b6c3476e0.pdf) · [Web version](https://threadcore.de/udisco/publicity/running-qwen4-from-uds7-16-gb-gpu.html)

![UDS7 Model Loader](../titelbild-en.jpg)

*A change in how the loader fetches expert weights cut its peak Windows working set by 89.5% while retaining 93.1% of its generation speed. What did that save, and where did the rest of the model go?*

## A model has more than one size

Ask how much memory a language model needs and you may get the size of a download, a number from Windows Task Manager or a reading from the graphics card. On a workstation with limited memory, each answers a different purchasing question. None, on its own, tells you whether a second application can run alongside the model.

Consider Qwen4-35B-A3B in Q4_K_M. On 24 December, ThreadCore ran it on an RTX 5060 Ti with 16 GB of video memory. With UDS7 Model Loader 0.4.0 at its defaults, the process reached a peak working set of 23,107 MiB. Switching to an optional ring buffer brought that figure down to 2,425 MiB. The GPU still showed nearly 16,000 MiB in use [1].

The difference matters because this is a mixture-of-experts model. For each token, a router selects a subset of specialized neural networks called experts. The next token may need a different subset. A loader must keep the full collection accessible even when only a fraction of it is doing work at any one moment.

## A question beyond compression

In an earlier article I measured how much disk space lossless compression could save on model weights [4]. Here the question is what happens after download. Can the archive remain useful while the model generates text?

The UDS7 loader uses the archive as a source of weights during inference. Its two Qwen4 configurations let us examine the cost of changing how those weights reach the GPU while keeping the checkpoint, application version and graphics card fixed. The results are developer measurements from one machine. All calculations below use the published figures [1].

## How the archive becomes part of inference

Start with an already quantized GGUF file. A converter can shrink a model by discarding precision, but doing so would change the object under test. UDS7 preserves the quantized blocks it receives. For this checkpoint, “lossless” means recovering the Q4_K_M representation exactly. It cannot restore precision discarded before conversion.

### From source file to tensor directory

The converter writes a directory of UDS7 archives. A manifest records how to locate each tensor and verify its contents. Companion files preserve information such as the tokenizer and chat template. After writing, the converter reads the tensors back and checks them against the source. It can also export the original GGUF for a byte-for-byte comparison [2].

At inference time, a native host exposes the weights to a patched build of llama.cpp. The backend still uses GGUF metadata, but the loader can supply the tensors without first writing a complete temporary GGUF to disk. The numerical work runs through ggml. Direct loading describes how the runtime obtains weights. It makes no claim that the GPU multiplies compressed archive bytes [2, 3].

### What happens on a cache miss?

Imagine that the router selects an expert whose weights are absent from the GPU cache. The runtime needs a source for those weights. In ring mode, the native host maps an eligible archive into its address space and reuses that mapping for tensors in the same file. It leaves the entire mapping unpinned. The expert cache reader can then fetch missing data through a reusable ring buffer [3].

A memory mapping gives the process an address for file contents. The operating system can bring pages into physical memory as needed. Reading an expert that is already cached can therefore cost much less than fetching it from storage. The published runs do not report cache hit rates or physical disk reads, so they cannot tell us how much of the timing difference came from storage.

One distinction is specific to Qwen4. Its expert tensors remain whole in the tensor archives. The separate per-expert files one might expect from a generic description of paging are unnecessary here. The native runtime handles access within those tensors [2].

## The cost of a smaller working set

ThreadCore tested both loader configurations against Ollama 0.40.25 in two orders. In A, UDS7 ran first. In B, Ollama ran first. Each result divides all generated tokens, including end tokens, by total generation time across six answers. The test used three prompts twice, temperature zero, a 4,096-token context and up to 128 new tokens per answer [1].

**Table 1.** Qwen4-35B-A3B Q4_K_M, Windows, RTX 5060 Ti 16 GB, PCIe 5.0 ×8. Each pair follows order A / B. Memory columns report peaks in MiB. Ollama ran separately for each comparison.

| Configuration | Tokens/s | Working set | GPU total |
|---|---:|---:|---:|
| UDS7 default | 95.27 / 93.29 | 23,107 / 23,107 | 16,192 / 16,143 |
| Ollama vs default | 46.47 / 56.49 | 9,958 / 9,878 | 15,754 / 15,366 |
| UDS7 ring | 88.25 / 87.26 | 2,425 / 2,425 | 15,908 / 15,898 |
| Ollama vs ring | 56.66 / 55.65 | 9,877 / 9,878 | 15,745 / 15,327 |

The two default rates average 94.28 tokens/s. The ring rates average 87.755 tokens/s. Giving each order equal weight yields a 6.9% drop in speed and a 20,682 MiB reduction in peak process working set. At those rates, generating 128 tokens would take about 1.36 versus 1.46 seconds, excluding loading and prompt processing. This is an illustration, not a latency measurement.

### Why the largest speedup is misleading

The first Ollama run reached only 46.47 tokens/s. Using it alone would suggest that the default loader more than doubled throughput. The next three Ollama runs reached 55.65–56.66. In the two ring comparisons, UDS7 led by 55.8% and 56.8%. Both systems used multi-token prediction. Those figures compare complete software configurations and cannot isolate a speed advantage of the archive format.

The Windows counter measures peak resident pages for the loader or Ollama’s llama-server process. An earlier ring test reached 19,584 MiB of private committed memory despite a working set near 2,415 MiB [1]. GPU totals include prior usage and cover loading plus generation for UDS7, but only generation for Ollama. A 2,425 MiB working set is insufficient evidence that a machine with 3 GB of RAM can run this model.

## Would a second GPU help?

A separate development test on 26 December points to a different trade-off. ThreadCore alternated three runs of release 0.4.0 on one card with three runs of unreleased 0.5.0 on two cards. The second RTX 5060 Ti used PCIe 4.0 ×4. A 3,429-token prompt took a median of 4.47 seconds on one card and 1.03 seconds on two. Median generation rates moved from 101.8 to 115.4 tokens/s [1].

Loading took longer, rising from 13.2 to 14.4 seconds at the median. Initial placement tuning took 73.6 seconds on first launch. A smaller Qwen3.6 configuration that fit on one card slowed down when split. These results suggest testing prompt-heavy and generation-heavy workloads separately before buying another GPU.

The preview changes both software version and card count. It summarizes each run by the median of six answer rates, unlike Table 1. The long-prompt answers also varied across runs on both setups. That remains unexplained. A byte-exact archive check cannot establish identical generated text.

## What to measure on your workstation

For the release test, use UDiSCo 1.46.5, native host 19 and the project’s patched llama.cpp b13146. Record a default run, then repeat with the following loader options [1].

```text
--tempo ggml_moe_cache=frei ggml_moe_quelle=ring
```

Alternate the order and separate cold starts from warmed runs. Track system-wide available memory, private commit, disk reads and time to first token alongside generation speed. For a workstation shared with other applications, the deciding test is whether those applications stay responsive while the model runs.

## Sources and disclosure

The author develops UDiSCo and the UDS7 Model Loader. This article reanalyzes ThreadCore measurements, not an independent replication. ChatGPT assisted with drafting and arithmetic.

- [1] ThreadCore. UDS7 Model Loader, [README](https://github.com/mathiasprhinkel-svg/uds7-model-loader/blob/14629bbc34341a36838ed5dcbb6e5281fc7644c8/README.md), test 3d3b1d16f2c962db and 0.5.0 preview.
- [2] [docs/ARCHITEKTUR.md](https://github.com/mathiasprhinkel-svg/uds7-model-loader/blob/14629bbc34341a36838ed5dcbb6e5281fc7644c8/docs/ARCHITEKTUR.md) and [docs/FORMAT.md](https://github.com/mathiasprhinkel-svg/uds7-model-loader/blob/14629bbc34341a36838ed5dcbb6e5281fc7644c8/docs/FORMAT.md).
- [3] [nativ_ggml/uds7_ggml.cpp](https://github.com/mathiasprhinkel-svg/uds7-model-loader/blob/14629bbc34341a36838ed5dcbb6e5281fc7644c8/nativ_ggml/uds7_ggml.cpp).
- Repository for [1–3] at revision 14629bbc34341a36838ed5dcbb6e5281fc7644c8: [github.com/mathiasprhinkel-svg/uds7-model-loader](https://github.com/mathiasprhinkel-svg/uds7-model-loader)
- [4] Hinkel MPR. [Compress AI Model Weights Without Losing a Byte](https://buildforpeople.dev/articles/compress-ai-model-weights-without-losing-information). BuildForPeople, 2026.
