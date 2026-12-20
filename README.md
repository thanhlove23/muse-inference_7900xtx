# muse-inference for AMD RX 7900 XTX (RDNA3 / gfx1100)

**[English](#english) · [한국어](#한국어)**

Independent Linux x86-64 / ROCm 10.x fork of [Meta's `muse-inference`](https://github.com/meta-models/muse-inference) (`v0.1.0rc7`, ExecuTorch `3c0b0e2a`) tuned for running **Muse Glimmer 1.5 30B (native INT4)** on **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB VRAM)** — with 262K context, FP16 Rolling KV, DFlash2 K15 speculative decoding, and custom RDNA3 WMMA HIP kernels enabled out of the box.

---

## English

### Highlights
- **Zero-wrapper serving**: run `muse-inference serve` directly — no shell scripts or environment variables needed.
- **262K context on 24 GiB VRAM**: single-session serving defaults to **262,144 context**, **FP16 Rolling KV** (local attention sliding-window crop + **GPU Mask v2**), **DFlash2 K15** (15 draft tokens / 16-row verification), **automatic lossless F32→BF16 DFlash2 compaction** (saves ~409 MiB VRAM on first `serve`, cached without modifying the HF snapshot), and **2 prefix cache snapshots** (~21.9–22.2 GiB VRAM).
- **Custom RDNA3 (`gfx1100`) HIP kernels (`v3`, default ON)**:
  - **Prefill (`1b`)**: `W4A8-K256` WMMA kernel (+34.1% at 8K prefill on chunk 510; 99.60% top-1 agreement vs W4A16, KLD `0.00154 nat`).
  - **Decode (`W4A16`, M=5–16)**: coalesced `wmma_v2_pipe`, `wmma_v3_coal_n64`, and `wmma_v3_coal_n128` for Q4_K DFlash2 verification (−9.1–9.8% ms/verify, +17% end-to-end tok/s, 33–50× lower FP64 error than quantized baseline).
  - **G2 Flash Attention + MMQ4 + Pair-ALU + Q-Norm** compiled for `gfx1100` with zero register spill/scratch.
- **Per-turn speed logs**: prints `[Muse]` prompt/cached/output tokens, prefill & decode tok/s, and TTFT to `stderr` (`MUSE_LOG_TURNS=0` to silence).

### Quickstart

Requirements: **Linux x86-64**, **Python 3.11+**, **ROCm 10.x** (`gfx1100` rocBLAS/HIP runtime), and Hugging Face access to the gated Muse Glimmer 1.5 checkpoint.

```bash
pip install https://github.com/thanhlove23/muse-inference_7900xtx/releases/download/v0.1.0rc7-rdna3/muse_inference-0.1.0rc7+rocm10.0.rdna3-py3-none-linux_x86_64.whl
muse-inference pull glimmer
muse-inference serve
```

- Default endpoint: `http://127.0.0.1:8080/v1` (change with `--port 8000`, local model with `--model /path/to/model.ptn`, custom draft with `--dflash-draft /path/to/dflash2.ptn`, target-only with `--no-dflash`).
- `muse-inference pull glimmer` defaults to text-only `native-int4` (262K context, ~21.9 GiB VRAM). For multimodal use, run `muse-inference pull glimmer --vision` **once** — it is saved as your default selection, so subsequent `muse-inference serve` runs enable vision automatically (run `muse-inference pull glimmer` once to switch back to text-only offline without re-downloading).
- **CPU vision offload (`MUSE_VISION_DEVICE=cpu`, default)**: runs the 1.7 GiB `vision/vision.ptn` encoder on CPU (**0 MiB GPU VRAM**; `MUSE_VISION_THREADS` defaults to half of logical CPUs), so **full 262K context + FP16 Rolling KV + DFlash2 K15 + Vision** all fit simultaneously on a 24 GiB RX 7900 XTX (`0 ms` impact on text-only turns; ~2–6 s/image on multi-core CPU, cached by prefix cache on reuse). Set `MUSE_VISION_DEVICE=gpu` if you prefer faster per-image encoding (~0.1–0.6 s/image) — auto-context then adjusts context to ~162K on an idle 24 GiB GPU.
- **Automatic VRAM-aware max context**: on single-session ROCm GPU runs (unless `--context` is explicitly passed), `muse-inference serve` reads live AMDGPU free VRAM, keeps a `1,536 MiB` desktop/compositor reserve (`MUSE_VRAM_RESERVE_MIB`), and automatically sizes context up to `262,144` (full `262K` with text-only or CPU vision on an idle 24 GiB RX 7900 XTX, `~162K` with `MUSE_VISION_DEVICE=gpu`, scaling automatically if desktop apps use VRAM or on larger GPUs). With `--concurrency 2+`, single-owner rolling KV defaults off — lower `--context` accordingly.

### Measured Performance (RX 7900 XTX 24 GiB, 262K Context, ABBA)

| Chunk | Workload | Baseline | Optimized (`v3`) | Change |
|---:|---|---:|---:|---:|
| 510 | 8K prefill | 949 tok/s | **1,273 tok/s** | **+34.1%** |
| 510 | Verify latency (`ms/verify`) | — | — | **−9.1% to −9.8%** |
| 510 | JSON decode (DFlash2 K15) | 173 tok/s | **203 tok/s** | **+17.3%** |
| 510 | Korean decode (DFlash2 K15) | 60 tok/s | **70 tok/s** | **+17.1%** |
| 510 | VRAM | — | ~21.9 GiB | **−15 MiB** |
| 1024 | 8K prefill *(experiment)* | — | **1,362 tok/s** | **+43.4%** |
| 1024 | 64K prefill *(experiment)* | — | **1,150 tok/s** | **+34.9%** |
| 1024 | 64K decode *(experiment)* | — | **121.4 tok/s** | — |

### Prefill Mode Comparison (`0` vs `1a` vs `1b`) — Speed, VRAM & Quality

The fork ships both **`1b` (`W4A8-K256`, default)** and **`1a` (`W4A16` via `hipBLASLt`)** prefill paths. Direct 30B model ABBA measurements on RX 7900 XTX 24 GiB (262K context, chunk 510):

| Metric | Baseline (`0`) | `1a` (`hipBLASLt` W4A16) | `1b` (`W4A8-K256`, default) |
|---|---:|---:|---:|
| 8K prefill | 959.6 tok/s | 1,141.8 tok/s (+19.0%) | **1,276.3 tok/s (+33.0%)** |
| Short prompt (~180–200 tok) | 670–751 tok/s | 664–695 tok/s | **887–931 tok/s** |
| Peak VRAM | 22,199 MiB | 23,002 MiB (+803 MiB) | **22,187 MiB (−12 MiB)** |

**Prefill quality comparison** (249 forced-decoding steps across 4 prompts: `ko 8K`, `code 4.4K`, `en 4.3K`, `long32k 33K`):

| Comparison | Top-1 Agreement | Mean KLD | Median KLD |
|---|---:|---:|---:|
| `1a` (W4A16) vs `0` (baseline MMQ) | 247 / 249 (99.20%) | `0.00113 nat` | `5.9e-7 nat` |
| **`1a` (W4A16) vs `1b` (W4A8-K256)** | **248 / 249 (99.60%)** | **`0.00154 nat`** | **`8.6e-7 nat`** |
| **`0` (baseline MMQ) vs `1b` (W4A8-K256)** | **248 / 249 (99.60%)** | **`0.00212 nat`** | **`9.7e-7 nat`** |

To force the W4A16 `hipBLASLt` prefill path (requires ~+815 MiB extra VRAM at 262K for FP16 dequant buffers/workspace; can be combined with `v3` decode):

```bash
MUSE_PREFILL_MODE=1a muse-inference serve
```

### Optional Environment Overrides

| Variable | Default | Options |
|---|---|---|
| `MUSE_PREFILL_MODE` | `1b` (`W4A8-K256`) | `0` / `base` (baseline), `1a` (`hipBLASLt` W4A16, ~+815 MiB VRAM) |
| `MUSE_DECODE_W4A16` | `1` (full `v3`) | `0` (off), `2` (hybrid) |
| `MUSE_VISION_DEVICE` | `cpu` (0 MiB GPU VRAM) | `gpu` (faster image encode, ~2.2 GiB VRAM, auto-context ~162K on 24 GiB) |
| `MUSE_VISION_THREADS` | `hw_threads / 2` | positive integer CPU threads for CPU vision encoder |
| `MUSE_LOCAL_ROLLING_KV` | `1` (`concurrency=1`) | `0` (off; single-session only) |
| `MUSE_AUTO_CONTEXT` | `1` (auto-fit to free VRAM) | `0` (disable; `--context` always overrides) |
| `MUSE_VRAM_RESERVE_MIB` | `1536` (1.5 GiB headroom) | integer MiB reserved for display/desktop |
| `MUSE_COMPACT_DFLASH_BF16` | `1` (auto lossless BF16) | `0` (use raw F32 `dflash2.ptn`) |
| `MUSE_LOG_TURNS` | `1` | `0` (disable `[Muse]` turn logs) |

---

## 한국어

### 주요 특징
- **래퍼 없는 직접 실행**: 별도 셸 스크립트나 환경변수 설정 없이 `muse-inference serve` 한 줄로 모든 RDNA3 최적화가 기본 적용됩니다.
- **24 GiB VRAM에서 262K 컨텍스트 + FP16 KV**: 단일 세션 기본값으로 **262,144 컨텍스트**, **FP16 Rolling KV** (로컬 어텐션 슬라이딩 윈도우 크롭 + **GPU Mask v2**), **DFlash2 K15** (드래프트 15토큰 / 16행 검증), **DFlash2 F32→BF16 무손실 자동 압축** (첫 `serve` 시 1회 변환·캐시하여 VRAM ~409 MiB 절감, 원본 HF 캐시 미변경), **프리픽스 캐시 2슬롯**을 사용합니다 (RX 7900 XTX 기준 약 21.9~22.2 GiB).
- **RDNA3 (`gfx1100`) 전용 HIP 커널 (`v3`, 기본 ON)**:
  - **프리필 (`1b`)**: `W4A8-K256` WMMA 커널 적용 (chunk 510 기준 8K 프리필 **+34.1%**, W4A16 대비 top-1 일치율 99.60%, KLD `0.00154 nat`).
  - **디코드 (`W4A16`, M=5~16)**: DFlash2 검증용 Q4_K 코얼레스드 WMMA 커널(`wmma_v2_pipe`, `wmma_v3_coal_n64`, `wmma_v3_coal_n128`) 적용 (`ms/verify` **−9.1~−9.8%**, 실체감 디코드 **+17%**, FP64 대비 오차 33~50× 감소).
  - **G2 Flash Attention + MMQ4 + Pair-ALU + Q-Norm** 통합 (전 신규 커널 레지스터 스필/스크래치 0).
- **턴별 속도 로그**: `stderr`에 프롬프트/캐시/출력 토큰 수, 프리필·디코드 속도, TTFT를 `[Muse]` 형식으로 출력합니다 (`MUSE_LOG_TURNS=0`으로 비활성화).

### 빠른 시작

요구 환경: **Linux x86-64**, **Python 3.11+**, **ROCm 10.x** (`gfx1100` rocBLAS/HIP 런타임), Hugging Face의 Muse Glimmer 1.5 모델 접근 권한.

```bash
pip install https://github.com/thanhlove23/muse-inference_7900xtx/releases/download/v0.1.0rc7-rdna3/muse_inference-0.1.0rc7+rocm10.0.rdna3-py3-none-linux_x86_64.whl
muse-inference pull glimmer
muse-inference serve
```

- 기본 주소는 `http://127.0.0.1:8080/v1`입니다. 포트 변경은 `--port 8000`, 로컬 모델 경로는 `--model /path/to/model.ptn`, 별도 드래프트 지정은 `--dflash-draft /path/to/dflash2.ptn`, 드래프트 해제는 `--no-dflash`를 사용하세요.
- `muse-inference pull glimmer` 기본값은 텍스트 전용 `native-int4`(262K · 약 21.9 GiB)입니다. 비전이 필요하면 `muse-inference pull glimmer --vision`을 **최초 1회만** 실행해 두면 기본 선택으로 저장되어 이후 `muse-inference serve`부터 자동으로 비전 모드로 뜹니다(다시 텍스트 전용으로 바꿀 때도 `muse-inference pull glimmer`를 한 번만 치면 재다운로드 없이 오프라인으로 바로 전환됩니다).
- **CPU 비전 오프로드 (`MUSE_VISION_DEVICE=cpu`, 기본값)**: 1.7 GiB `vision/vision.ptn` 인코더를 CPU에서 실행해 **GPU VRAM 추가 사용량 0 MiB**로 **262K 컨텍스트 + FP16 Rolling KV + DFlash2 K15 + 비전**을 24 GiB RX 7900 XTX 한 장에 모두 동시에 올립니다(텍스트 전용 턴 속도 영향 `0 ms`, 이미지 포함 턴 멀티코어 CPU 기준 장당 약 2~6초 · 같은 이미지 후속 턴은 프리픽스 캐시 재사용 · 스레드 수는 `MUSE_VISION_THREADS`, 기본 논리 코어 수의 절반). 이미지 인코딩 속도가 최우선이면 `MUSE_VISION_DEVICE=gpu muse-inference serve`로 GPU 실행(장당 약 0.1~0.6초, VRAM ~2.2 GiB 사용 · 자동 컨텍스트 약 162K)을 선택할 수 있습니다.
- **실시간 여유 VRAM 기반 최대 컨텍스트 자동 산정**: 단일 세션 ROCm GPU 실행 시(`--context`를 직접 지정하지 않으면) 실제 AMDGPU 여유 VRAM을 읽어 기본 `1,536 MiB` 데스크톱 여유(`MUSE_VRAM_RESERVE_MIB`)를 남기고 `262,144` 한도 내에서 최대 안전 컨텍스트를 자동 결정합니다(24 GiB RX 7900 XTX 유휴 기준 텍스트 전용 및 CPU 비전 262K, GPU 비전 약 162K 자동 적용 · 데스크톱 VRAM 점유가 크면 자동 축소 · `MUSE_AUTO_CONTEXT=0`으로 해제). `--concurrency 2` 이상에서는 단일 세션 전용 Rolling KV가 자동으로 꺼지므로 `--context`를 줄여 사용하세요.

### 실측 성능 (RX 7900 XTX 24 GiB · 262K 컨텍스트 · ABBA)

- **Chunk 510 (기본, `v3` `1b:1`)**: 8K 프리필 `949 → 1,273 tok/s (+34.1%)`, 검증 지연 `−9.1~−9.8%`, JSON 디코드 `173 → 203 tok/s (+17.3%)`, 한국어 디코드 `60 → 70 tok/s (+17.1%)`, VRAM `−15 MiB`.
- **Chunk 1024 (실험, `v3` `1b:1`)**: 8K 프리필 `1,362 tok/s (+43.4%)`, 64K 프리필 `1,150 tok/s (+34.9%)`, 64K 디코드 `121.4 tok/s`.

### 프리필 모드 비교 (`0` vs `1a` vs `1b`) — 속도 · VRAM · 품질

포크에는 기본값 **`1b` (`W4A8-K256`)** 외에 W4A16 `hipBLASLt` 프리필 경로인 **`1a`** 도 포함되어 있습니다. 실제 30B 모델 RX 7900 XTX 24 GiB ABBA 실측 결과입니다 (262K 컨텍스트 · chunk 510):

| 항목 | 기준 (`0`) | `1a` (`hipBLASLt` W4A16) | `1b` (`W4A8-K256`, 기본) |
|---|---:|---:|---:|
| 8K 프리필 | 959.6 tok/s | 1,141.8 tok/s (+19.0%) | **1,276.3 tok/s (+33.0%)** |
| 짧은 프롬프트 (~180~200 tok) | 670~751 tok/s | 664~695 tok/s | **887~931 tok/s** |
| VRAM 피크 | 22,199 MiB | 23,002 MiB (+803 MiB) | **22,187 MiB (−12 MiB)** |

**품질(KLD · Top-1) 비교** (`ko 8K` · `code 4.4K` · `en 4.3K` · `long32k 33K`, 총 249스텝):

| 비교 | Top-1 일치율 | Mean KLD | Median KLD |
|---|---:|---:|---:|
| `1a` (W4A16) vs `0` (기존 MMQ) | 247 / 249 (99.20%) | `0.00113 nat` | `5.9e-7 nat` |
| **`1a` (W4A16) vs `1b` (W4A8-K256)** | **248 / 249 (99.60%)** | **`0.00154 nat`** | **`8.6e-7 nat`** |
| **`0` (기존 MMQ) vs `1b` (W4A8-K256)** | **248 / 249 (99.60%)** | **`0.00212 nat`** | **`9.7e-7 nat`** |

`1a` (W4A16 `hipBLASLt`) 프리필 모드로 실행하려면 아래처럼 지정하세요 (262K 기준 FP16 역양자화 버퍼·워크스페이스 때문에 VRAM 약 +815 MiB 추가 사용, `v3` 디코드와 함께 사용 가능):

```bash
MUSE_PREFILL_MODE=1a muse-inference serve
```

---

## Building from Source / 소스 빌드

All kernel/runtime patches live under [`patches/`](patches/) and helper scripts under [`scripts/`](scripts/). Use a clean disposable ExecuTorch checkout at commit `3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574` with submodules initialized:

```bash
python scripts/apply_patches.py "$ET" --check
python scripts/apply_patches.py "$ET"
G="$ET/backends/native/third-party/llama.cpp/ggml"

cmake -G "Unix Makefiles" -S packaging/native -B build/native \
  -DEXECUTORCH_SOURCE_DIR="$ET" -DEXECUTORCH_BUILD_PRESET_FILE="$ET/tools/cmake/preset/linux.cmake" \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_GGML=ON \
  -DEXECUTORCH_BUILD_CUDA=OFF -DEXECUTORCH_BUILD_MLX=OFF -DEXECUTORCH_BUILD_XNNPACK=OFF \
  -DEXECUTORCH_BUILD_KERNELS_LLM=ON -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON \
  -DEXECUTORCH_BUILD_PYBIND=OFF -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_FLAGS=--offload-compress \
  -Dlibzip_DIR="$ZIP_CMAKE" -DMUSE_GLIMMER_STB_INCLUDE_DIR="$STB" \
  -DMUSE_GLIMMER_BUILD_BATCHING=ON -DMUSE_GLIMMER_BUILD_BATCHING_TESTS=OFF
cmake --build build/native --target muse_glimmer_batching_worker ggml-hip

B=build/native/executorch/backends/native/runtime/engine/ggml/ggml
python scripts/build_rdna3_hip.py --ggml "$G" --link-dir "$B/src/ggml-hip" \
  --link "$B/src/ggml-hip/CMakeFiles/ggml-hip.dir/link.txt"
python scripts/build_fork_wheel.py --native "$NATIVE" --notices "$NOTICES" \
  --worker build/native/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker
```

Manual lossless BF16 draft conversion (also runs automatically on `muse-inference serve`, pure Python stdlib — no `flatc`/`numpy` required):
```bash
python scripts/convert_draft_bf16.py dflash2.ptn draft-bf16.ptn
```

## License

Derived from Meta Platforms, Inc. and affiliates' **muse-inference**, licensed under [Apache-2.0](LICENSE). ExecuTorch, ggml, and third-party notices remain under their respective licenses (`THIRD_PARTY_NOTICES` in the wheel). Model weights are governed by their own license terms.
