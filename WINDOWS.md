# HorizonKV on Windows (pure CPU) — Nanbeige4.3-3B on a 16 GB laptop

This fork ports the HorizonKV tiered KV-cache system (attention sinks + hot ring + int8 L4 cold store + NVMe archive) to **Windows with no GPU**, targeting **Nanbeige4.3-3B** (22 layers x 2 loops = 44 effective KV streams, 48 query / 8 KV heads, head-dim 128, 512K context) on 16 GB laptops.

Everything runs through `horizonkv.torch_gqa`: a pure-PyTorch backend with a `transformers` `Cache` facade, so `model.generate`, `hkv run --backend torch`, and `hkv chat --backend torch` all work with bounded memory. All positional file I/O goes through `horizonkv.xio`, which emulates `pread`/`pwrite`/`flock` on Windows (lock-guarded `lseek` + `read`/`write`, `O_BINARY`, `msvcrt.locking`, `setmaxstdio`).

---

## 1. Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 64-bit | Windows 11 64-bit |
| CPU | AVX2 (Intel Haswell 2013+ / AMD Zen+) | AVX-512 or Zen 4/5 (fast bf16) |
| RAM | 16 GB | 24–32 GB |
| Disk | SATA SSD (L4 store) | NVMe SSD |
| Python | 3.10–3.12 (from [python.org](https://www.python.org/downloads/windows/), 64-bit) | 3.12 |

Check "Manage App Execution Aliases" if `py` is shadowed by the Microsoft Store stub.

## 2. Install

```powershell
git clone https://github.com/KalonixReal/horizonkv_windows_nanbeige
cd horizonkv_windows_nanbeige
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# CPU-only torch (no CUDA payload, ~200 MB download):
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# the port + transformers:
py -m pip install -e ".[windows]"
py -m pip install -e ".[dev]"     # optional: tests
```

Verify:

```powershell
hkv info
# look for:
#   PyTorch/CUDA : OK (2.x, CPU-only)
#   6. PyTorch GQA (Win)  [OK (Llama, Qwen2/3, Mistral, Nanbeige4.3 looped GQA; batch 1)]
```

## 3. Get Nanbeige4.3-3B

The model needs `trust_remote_code=True` (bundled by the CLI automatically).

**ModelScope (fast inside China):**

```powershell
py -m pip install modelscope
modelscope download --model Nanbeige/Nanbeige4.3-3B --local_dir D:\models\nanbeige4.3-3b
```

**Hugging Face (if reachable):**

```powershell
py -m pip install "huggingface_hub[cli]"
hf download Nanbeige/Nanbeige4.3-3B --local-dir D:\models\nanbeige4.3-3b
```

A local directory always works: pass `D:\models\nanbeige4.3-3b` as the model path.

## 3b. GGUF / llama.cpp / abliterated weights — what works with this port

This port runs models through PyTorch + `transformers` and hooks the Python attention modules, so it needs **HF-format weights (safetensors)**.

- **GGUF files: not supported here.** GGUF is llama.cpp's format; llama.cpp is a separate C++ runtime with its own internal KV cache that HorizonKV cannot hook into. (An official `Nanbeige/Nanbeige4.3-3B-GGUF` exists for Ollama / LM Studio / llama.cpp — great for short contexts, but its KV cache still needs tens of GB once you push 512K tokens even with quantized KV. Long context on 16 GB is exactly what this port's NVMe L4 tier is for.)
- **Abliterated (uncensored) models: fully supported.** Abliteration only edits weights — the architecture and attention modules are unchanged — so any Llama-family HF-format build works (e.g. `huihui-ai/Llama-3.2-3B-Instruct-abliterated`, Qwen2.5-3B abliterated builds). Just pass its path to `hkv run` / `hkv chat`.
- **GGUF-only model?** Convert once with transformers (`AutoModelForCausalLM.from_pretrained(repo, gguf_file=...)`), which dequantizes to bf16 — no RAM saving versus the HF build, and it only covers standard Llama-family architectures (not Nanbeige's loop schedule). Prefer the safetensors build when one exists.

## 4. Run

**One-shot generation (exact mode — attention over every cold block):**

```powershell
hkv run D:\models\nanbeige4.3-3b --backend torch --device cpu `
    --prompt "介绍一下你自己" --max-tokens 256 --exact `
    --hot-window 2048 --nvme-dir D:\hkv_l4
```

**Interactive multi-turn chat (incremental KV reuse between turns):**

```powershell
hkv chat D:\models\nanbeige4.3-3b --backend torch --device cpu `
    --system "You are a helpful assistant." --max-tokens 512 `
    --hot-window 2048 --nvme-dir D:\hkv_l4
```

Commands inside chat: `/stats` (tier usage + streams), `/clear` (reset KV), `/quit`.

Default mode is **pruned** (DC-Box selection, Quest/ArkVale-style bounding boxes): each query attends sinks + a bounded selection of cold blocks + the hot ring — much faster for long contexts, tiny quality drift. `--exact` attends every cold block and is numerically identical to full-KV attention over the int8 store.

## 5. Memory budget for the 3B model on 16 GB

| Component | Bytes | Notes |
|---|---|---|
| Weights (bf16) | ~6.2 GB | `--dtype bfloat16` (default). Use `--dtype float32` only on 32 GB machines. |
| KV per token, hot ring (fp32) | 352 KB | 44 streams x (K+V) x 8 heads x 128 dim x 4 B |
| KV per token, L4 cold (int8) | ~90 KB | on disk (RAM if no `--nvme-dir`) |
| Hot ring 2048 tokens | 0.7 GB | `--hot-window 2048` |
| Hot ring 8192 tokens | 2.9 GB | comfortable on 16 GB with bf16 weights |
| Pruned working set | ~0.2 GB | `--top-tokens 512` budget x 44 streams |
| Exact working set | 352 KB x cold tokens | exact mode dequantizes everything it attends |

Rule of thumb on 16 GB: keep weights + hot ring + working set under ~13 GB and push everything older to the NVMe L4 (which needs ~45 GB of free space for a full 512K-token context, ~1.8 GB for 32K).

## 6. Performance tuning (speed)

1. **Threads** — the backend defaults `torch.set_num_threads` to physical cores (half the logical count) and sets `set_flush_denormal(True)`. Override with `--threads N` or `HKV_TORCH_THREADS`. On hybrid CPUs (P/E cores), try `--threads <P-core count>`.
   - *Hybrid P/E-core laptops (12th–14th-gen Intel U/P/H, e.g. the i5-1334U: 2 P + 8 E cores, 12 threads):* decode is memory-bandwidth-bound (thread count barely moves it), but prefill is compute-bound — try `--threads 2` (P-cores only), the default, and `--threads 12`, and keep the best prefill. These chips have AVX2 + AVX-VNNI but no AVX-512, so `--dtype bfloat16` is the right default. Set Windows power mode to **Best performance** and give `--nvme-dir` a Defender exclusion (see Troubleshooting).
2. **dtype** — `bfloat16` weights are fastest on Zen 4/5, Intel 12th-gen+; on older AVX2-only CPUs try `--dtype float32` (2x RAM, sometimes faster without native bf16).
3. **Hot ring** — bigger = fewer L4 reads. 2048–8192 is the sweet spot on 16 GB.
4. **Pruned vs exact** — pruned (default) is dramatically faster beyond ~16K context; `--exact` for evaluation or short contexts.
5. **L4 on disk** — always point `--nvme-dir` at an NVMe volume (not OneDrive-synced!). Windows positional I/O is emulated with per-fd locks, and contiguous block reads are coalesced into single big reads, so NVMe throughput dominates.
6. **Prefill chunk** — `--prefill-chunk 256` (default) bounds activation memory; raise to 512 if RAM allows.
7. **Benchmark without downloading weights** — the bench simulates the exact 3B KV geometry:

```powershell
py scripts\bench_torch_gqa.py --context 2048 8192 16384 --hot-window 2048 --exact
py scripts\bench_torch_gqa.py --context 8192 32768 --hot-window 2048 --prune   # long-context default mode
```

## 7. Troubleshooting

- **`torch_dtype` / `dtype` warnings** — handled automatically; both old and new transformers APIs are supported (>=4.45 tested through 4.57).
- **Slow first run** — Windows Defender scans the freshly-written L4 files. Add an antivirus exclusion for your `--nvme-dir`.
- **Path length limits** — keep the repo close to the drive root (`D:\hkv`) or enable long-path support (`git config --system core.longpaths true` for clones).
- **`ValueError: trust_remote_code`** — always load Nanbeige with the bundled CLI (it passes `trust_remote_code=True` for you).
- **Out of memory** — lower `--hot-window`, use pruned mode, ensure `--dtype bfloat16`, and make sure the L4 is on disk (`--nvme-dir`), not RAM.
- **Multiple chats in one window** — batch size is 1 by design; run separate processes for parallel sessions.

## 8. Running the test suite on Windows

```powershell
py -m pytest tests/test_xio_windows_emu.py tests/test_torch_gqa_parity.py tests/test_torch_gqa_hf_llama.py tests/test_torch_gqa_nanbeige.py -q
```

33 tests pass on CPU; MLX-only suites and the DeepSeek-MLA (upstream `<=4.54` contract) suites are skipped automatically by `tests/conftest.py`. The Nanbeige tests use a bundled tiny 2-layer x 2-loop random model (`tests/nanbeige_tiny/`) — no download needed.

## 9. What this port changed vs upstream HorizonKV

Upstream HorizonKV targets macOS/MLX; `horizonkv/torch_gqa.py` (the pure-torch path this fork completes) had never actually been executed and contained a chain of latent bugs. This fork fixes all of them, adds CPU speed work, and ships tests:

1. `boxmath.quantize_tokens_int8` — stray `del orig_dtype` crashed every spill.
2. `TorchGQAStream._dequant` — 4-D fp16-scale tensor failed to broadcast (now `(hkv, T)`).
3. Prefill tiling transposed queries to `(S, hq, d)` and then tiled *heads* instead of positions.
4. Sink diversion never advanced `_hot_start` — hot ring overlapped sinks and misaligned every L4 block position.
5. Direct-spill path (oversized chunks) also failed to advance `_hot_start`.
6. Ring compaction sliced `[:, spill:]` to the preallocated capacity instead of `_hot_len` — crashed on any spill.
7. `types.MethodType` forward binding collided with `hidden_states` on every keyword-style caller (all modern transformers decoder layers).
8. DC-Box selection einsum reused the letter `h` for both query and KV heads (invalid GQA broadcasting) and mis-indexed `q_norm` margins (4-D `q_norm[:, None, None]`).
9. transformers>=4.55 dropped `num_heads`/`num_key_value_heads`/`rotary_emb` from attention modules and changed the attention return arity — both are now handled dynamically (`_gqa_dims`, `_forward_return_arity`, `position_embeddings` passthrough).

**Speed work in this fork (Windows/CPU):** exact-mode working sets now extend *incrementally* (blocks are immutable — only newly spilled blocks are read, and prefill shares one working set across all query tiles), contiguous block selections are coalesced into single positional reads (order-of-magnitude fewer syscalls on Windows), decode keeps a cached `[sinks | cold]` prefix so each token pays one concat, hot-ring positions come from a rolling `arange` buffer, `generate_hkv` runs under `inference_mode`, and `configure_cpu_threads()` tunes torch threads + denormal flushing. Sliding-window layers (Gemma-style) are now exact with bounded memory (stale tokens are dropped, never spilled, and window-masked out).

**Stream keying for looped models:** Nanbeige4.3's forward passes `cache_layer_idx = loop_idx * n_layers + layer_idx` whenever `use_cache=True` (22x2 = 44 streams on the 3B). If a host model ever omits that kwarg, the wrapper falls back to per-module call counters, which reproduce the same keys.

## 10. Repository layout (port-relevant files)

```
horizonkv/xio.py          cross-platform positional I/O (Windows emulation + ParallelBlockReader)
horizonkv/torch_gqa.py    tiered GQA backend, Cache facade, attach/generate (this fork's core)
horizonkv/boxmath.py      int8 + DC-Box math (bug-fixed)
horizonkv/cli.py          hkv run/chat --backend torch --device cpu
tests/test_xio_windows_emu.py       forced Windows I/O path
tests/test_torch_gqa_parity.py      stream-level parity/causality/disk tests
tests/test_torch_gqa_hf_llama.py    end-to-end tiny Llama (greedy == model.generate)
tests/test_torch_gqa_nanbeige.py    end-to-end tiny looped Nanbeige (44-stream keying analog)
scripts/bench_torch_gqa.py          CPU benchmark with real 3B KV geometry
```
