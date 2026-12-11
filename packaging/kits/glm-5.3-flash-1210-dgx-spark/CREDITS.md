# Credits

This recipe is by [Mia's AI Lab](https://huggingface.co/Mia-AiLab) ([MiaAI-Lab](https://github.com/MiaAI-Lab)). It builds on the
work below. Licence terms and required notices are in [NOTICE.md](NOTICE.md); this repository's own licence is in [LICENSE](LICENSE).

## The engine

**[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and its contributors: the inference engine, native Zig/CUDA
server, EXL3 kernels, speculative verification, and OpenAI-compatible API. This repository does not contain the engine. Its build
fetches TensorFold at commit `81de26f6` (`81de26f649677aa72ae0034d4af6e010cd947038`) and applies the 58 patches in
`patches/engine/` (`0001`–`0058`). TensorFold's own [README](https://github.com/ashhart/TensorFold#readme) and
[third-party notices](https://github.com/ashhart/TensorFold/blob/main/THIRD_PARTY_NOTICES.md) list its contributors and sources.

## Patches and single-Spark (`TP=1`) port

- **Patch `0007`** (`0007-lanes-a-reply-grammar-is-freed-when-its-stream-canno.patch`): adapted from
  [@SvangenStudios](https://github.com/SvangenStudios)'s
  [#31](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/31) in
  [DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold),
  carried with their `From:` attribution.
- **Patches `0001`–`0006`, `0008`–`0058`**: Mia's AI Lab's EXL3 (`mcg` + `mul1`) kernels, FP8 paged KV cache, DFlash2 `TP=1`
  cost tables and coupled sampling, and GB10 (`sm_121`) single-Spark optimizations.

## Work this recipe adapts

- **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** by Z.ai (MIT): `templates/glm-5.3-flash-vision.jinja` is the
  checkpoint's own chat template with its media branch updated for vision/video inputs.
- **[DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold)**:
  `stop.sh`'s open-request warning and `start.sh`'s smoke test follow
  [#24](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/24), and `start.sh`'s log follower closing
  the lock descriptor follows [@tfolkman](https://github.com/tfolkman)'s
  [#22](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/22).
- **Unified-memory accounting (`scripts/memavail.sh`)**: adapted from Mia's AI Lab's earlier DGX Spark TensorFold recipes.

## Formats

- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT): the EXL3 quantization format read by TensorFold's
  `mcg` and `mul1` kernels.

## Models (not in this repository)

- **[Z.ai](https://huggingface.co/zai-org/GLM-5.3-Flash)**: GLM-5.3-Flash, its architecture and base weights (MIT).
- **[Mia's AI Lab](https://huggingface.co/Mia-AiLab)**:
  [GLM-5.3-Flash-EXL3-2.33bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.33bpw) (`CYBER=0`, default) and
  [GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-DERISKED-Cyber-EXL3-2.33bpw) (`CYBER=1`).
- **[Inco AI](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)**: DFlash2 drafter weights, **CC BY-NC-ND 4.0, for research and
  evaluation**. Downloaded by the user, never redistributed here.

## Build and runtime

[NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit) and its container images, [Zig](https://ziglang.org),
[xgrammar](https://github.com/mlc-ai/xgrammar), [libjpeg-turbo](https://libjpeg-turbo.org), and
[libwebp](https://developers.google.com/speed/webp), under their own licences.

## How it was made

Most of Mia's AI Lab's patches were written with AI coding agents under the lab's direction.
