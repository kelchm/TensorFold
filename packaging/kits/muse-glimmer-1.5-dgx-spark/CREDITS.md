# Credits

This repository is a recipe: scripts, a Dockerfile, and a patch series that run **Muse-Glimmer-1.5-30B-NVFP4** with its **DFlash-2** speculative drafter on a **single NVIDIA DGX Spark (GB10, `sm_121`)** using upstream [TensorFold](https://github.com/ashhart/TensorFold). Its own work is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE)); [`NOTICE`](NOTICE) carries the accompanying notices.

## Model and Weights

- **[Meta (`meta-models`)](https://huggingface.co/meta-models)**: `Muse-Glimmer-1.5-30B`, the official ModelOpt Blackwell `NVFP4` (`MIXED_PRECISION`) checkpoint (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `16.2 GiB`), and the `W4A16_NVFP4` `DFlash-2` assistant drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, `1.7 GiB`).
- **[Blackfrost Research (`Blackfrost-Research`)](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4)**: optional `DERISKED=1` mixed-precision checkpoint (`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4`, `23.6 GiB`: BF16 `embed_tokens`/`lm_head`, static FP8 `self_attn`, NVFP4 `mlp`).

## Engine and GB10 Kernels

- **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart ([ashhart](https://github.com/ashhart))** and the TensorFold contributors (Apache-2.0): the native Zig (`0.17.0`) CUDA dense engine, `lanes` scheduler, `dflash` speculative framework, CUDA graph cache, and OpenAI/Anthropic-compatible server (`7436b454`).
- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: the native `muse_glimmer_nvfp4` CUDA family, `W4A16_NVFP4` DFlash-2 drafter, and GB10 (`sm_121`) optimization + FP8 KV patch ([`zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch`](zig/patches-upstream/0001-muse-glimmer-1.5-nvfp4-dflash2-gb10.patch)) — including lossless 63-node coupled Gumbel-max tree speculation with GPU-resident tree selector, Tensor Core shared-KV tree attention, hardware FP4→FP16 decode (`M=1..64`), `NOBAR_UNR6` TMA NVFP4 prefill GEMMs (`306–354 TF`), BF16 FlashAttention-2 `W8` 0-barrier TMA prefill with `2304`-row wave-aligned chunking, per-32-element dynamic FP8 E4M3 paged KV cache (`13.81 MiB`/page, `4,756` pages / `2.44M` KV tokens), fused QK-norm/RoPE/paged-KV & sigmoid gate (`528`-node decode CUDA graph), and stream-ordered async prompt-cache mempool pre-warming.
- **[xgrammar](https://github.com/mlc-ai/xgrammar)** (`v0.2.8`, Apache-2.0): structured output and required tool-call grammar engine (`libtfgrammar.so`, built in `zig/Dockerfile`).
- **[Zig](https://ziglang.org)** (`0.17.0`, MIT): host/native build toolchain for `tensorfold-native`.

## Recipe Scripts and Benchmark Tools

- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: `start.sh`, `stop.sh`, `scripts/config.sh`, `scripts/prepare.sh`, `scripts/banner.sh`, `scripts/chat_template.jinja`, `scripts/local.sh.example`, and `scripts/bench_suite.py` (following the structure of [DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) and [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold)).

## Hardware and Base Container

- **[NVIDIA](https://www.nvidia.com)**: DGX Spark / GB10 hardware and the `nvcr.io/nvidia/pytorch:26.07-py3` base container (CUDA, cuBLAS; under NVIDIA's container license).
