# muse-inference for AMD RX 7900 XTX (RDNA3 / gfx1100)

**[English](#english) · [한국어](#한국어)**

## Main preset · 기본 프리셋

[15-clean-fix2-stock](presets/15-clean-fix2-stock/README.md) uses the original DFlash2 K15 draft, Chunk 510, FP16 KV and a 262,144-token context on `127.0.0.1:8080`. Restoring the sealed launcher requires the matching native runtime. The wheel instructions below describe the base fork.

기본 실행판은 [15-clean-fix2-stock](presets/15-clean-fix2-stock/README.md)입니다. 원본 DFlash2 K15, Chunk 510, 문맥 262,144, 포트 8080, 샘플링 0.7 / 0.8 / 20을 사용합니다. 위 링크에서 실행판 복원 절차와 필요한 파일을 확인할 수 있습니다.

## Base fork · 기반 프로젝트

Independent Linux x86-64 / ROCm 10.x fork of [Meta's `muse-inference`](https://github.com/meta-models/muse-inference) (`v0.1.0rc7`, ExecuTorch `3c0b0e2a`) tuned for running **Muse Glimmer 1.5 30B (native INT4)** on **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB VRAM)** — with 262K context, FP16 Rolling KV, DFlash2 K15 speculative decoding, and custom RDNA3 WMMA HIP kernels enabled out of the box.

---

## GPU tree mask / GPU 트리 마스크

On ROCm, `muse-inference serve` enables GPU mask generation for speculative trees by default (`MUSE_R7_MASK=1`). Set `MUSE_R7_MASK=0` to use CPU masks while keeping tree verification enabled.

ROCm에서 `muse-inference serve`는 기본적으로 추측 디코딩 트리의 마스크를 GPU에서 생성합니다(`MUSE_R7_MASK=1`). `MUSE_R7_MASK=0`으로 설정하면 트리 검증을 유지하면서 마스크를 CPU에서 생성합니다.

## r6 — Lossless prefill / 무손실 프리필

In r6, `1b`-equivalent quality retains W4A8-K256 quantization error. Fusion and Flash Attention can change individual bits. Earlier RX 7900 XTX A/B results are shown below. Each gain was measured separately.

r6의 `1b` 동등 품질에는 W4A8-K256 양자화 오차가 남으며, 연산 융합과 Flash Attention 적용 시 비트 단위 결과는 달라질 수 있습니다. 아래 수치는 RX 7900 XTX에서 각 기능을 따로 비교한 기존 A/B 결과입니다.

| Feature / 기능 | Default and effect / 기본값과 효과 | Disable / 끄기 |
|---|---|---|
| Q+Gate+K+V | `MUSE_PREFILL_FUSE_QGKV=1` · One A8 quantization and one N=8704 grid, no weight copies / 가중치 복사 없이 양자화 1회와 그리드 1개 공유 · short / 단문 +6.7%, 11K +4.1%, 43.8K +3.3% | `MUSE_PREFILL_FUSE_QGKV=0` |
| G2 Flash Attention | `MUSE_FA_MODE=1`, `MUSE_FA_MIN_KV=16384`, `MUSE_FA_MASK_SKIP=0` · Eligible shapes with Q ≥ 510 and KV ≥ 16384 / 조건을 충족하는 M=510 및 1024 포함 | `MUSE_FA_MODE=0` (r5 policy / r5 정책) |

**Optional M=1024 / 선택 사항** — An additional 6.0–7.3% at 11K, 43.8K and 64K, with about 2.2 GiB minimum free VRAM at 262K. Check the stock PTN first, then create a separate file and select it as your model. Only token bounds change. Logit bounds and weights stay intact.

11K·43.8K·64K에서 추가로 6.0–7.3% 빨라졌고, 262K에서 최소 여유 VRAM은 약 2.2 GiB였습니다. 원본 PTN을 확인한 뒤 새 파일을 만들어 모델로 지정하세요. 토큰 수 상한만 바뀌며 로짓 상한과 가중치는 유지됩니다.

```bash
python scripts/retarget_prefill_chunk.py --src model.ptn --chunk 1024 --dry-run
python scripts/retarget_prefill_chunk.py --src model.ptn --dst out.ptn --chunk 1024
```

W4A4 was evaluated and excluded to preserve `1b` quality. / `1b` 품질을 유지하려고 W4A4는 평가 후 제외했습니다. KLD vs `1a` 기준 · `1b` 0.00154 nat, W4A4 Gate G64 0.00267 nat, G128 0.00376 nat.

## r5 — Decode performance / 디코드 성능

The r5 wheel enables `super_c4_d15_t15` by default. Set any switch in the last column before starting `muse-inference serve` to disable that feature independently.

r5 휠은 기본으로 `super_c4_d15_t15`를 사용합니다. 원하는 기능만 끄려면 `MUSE_SPEC_TREE=0 muse-inference serve`처럼 마지막 열의 환경변수를 지정하세요.

| Feature / 기능 | Default / 기본값 | Disable / 끄기 |
|---|---|---|
| GLU fusion / GLU 연산 결합 | `MUSE_FUSE_GLU=2` · `MUSE_FUSE_GLU_PARTS=2` | `MUSE_FUSE_GLU=0` |
| QGKV fusion / QGKV 연산 결합 | `MUSE_FUSE_QGKV=1` · `MUSE_FUSE_QGKV_PARTS=2` | `MUSE_FUSE_QGKV=0` |
| Direct logits / 로짓 직접 접근 | `MUSE_LOGITS_DIRECT=1` | `MUSE_LOGITS_DIRECT=0` |
| GPU top-k / GPU 상위 k개 선택 | `MUSE_GPU_TOPK=1` | `MUSE_GPU_TOPK=0` |
| Speculative tree / 추측 디코딩 트리 | `MUSE_SPEC_TREE=1` · `MUSE_SPEC_TREE_MAX_CHILDREN=4` · `MUSE_SPEC_TREE_MAX_DEPTH=15` · `MUSE_SPEC_TREE_TEMP=1.5` | `MUSE_SPEC_TREE=0` |

**RX 7900 XTX · `r4_ref` → r5 · `prefix_cache_entries=2`**

Short prompts used `--repeat 3`. The sampled run used `T=1.0`, `top_p=0.95`, `top_k=64`.

짧은 프롬프트는 3회 반복했습니다. 샘플링 온도(1.0)와 트리 온도(1.5)는 별도 설정입니다.

| Workload / 작업 | tok/s | Gain / 향상 | ms/verify | tokens/verify |
|---|---:|---:|---:|---:|
| think_c · greedy | 65.98 → **82.64** | +25.2% | 51.73 → 49.17 | 3.413 → 4.063 |
| code · greedy | 53.56 → **74.52** | +39.1% | 51.40 → 49.08 | 2.753 → 3.657 |
| easy JSON · greedy | 152.06 → **193.65** | +27.4% | 52.61 → 48.96 | 8.000 → 9.481 |
| think_c · sampled | 65.85 → **72.53** | +10.1% | 51.83 → 49.71 | — → 3.606 |
| 11,072 tokens | 125.69 → **156.13** | +24.2% | 55.05 → 51.24 | 6.919 → 8.000 |
| 43,802 tokens | 107.03 → **133.59** | +24.8% | 59.80 → 56.36 | 6.400 → 7.529 |

Both long prompts recovered the needle after rolling KV wrap-around (`diff=None`). All five multi-turn cache checks passed, including hits and eviction. VRAM stayed at 22,058.2–22,058.7 MiB.

두 장문 모두 롤링 KV가 순환한 뒤에도 삽입한 정보를 정확히 회수했습니다. 캐시 적중과 교체를 포함한 멀티턴 5회 모두 성공했고 VRAM 사용량은 거의 일정했습니다.

With the tree disabled / 트리를 끈 `fuse_t2` (`diff=None`) · 47.45–48.19 ms/verify (short), 50.20 (11K), 54.68 (43.8K). Sampled `think_c` / 샘플링 속도 63.24 → 72.53 tok/s (+14.7%).
GPU top-k recorded 1,339 hits (671 at k=1, 668 at k=64), 17.31 GB saved and zero errors / GPU top-k 적중 1,339회, 전송량 17.31 GB 절감, 오류 0건.

Runs / 측정 기록 · `super-stress-1797781911689841281`, `super-final-1797781574115154348`

## English

### Highlights

The `v3` figures at M=510 are historical baselines for r6.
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
- **Vision ON by default (smart CPU/GPU placement, up to 8 images/conversation)**: `muse-inference pull glimmer` pulls `native-int4` with `vision/vision.ptn` included, supporting up to **8 images per conversation** (matching CUDA/MLX; earlier images are reused via prefix cache without re-encoding). With default `fp16` KV, `muse-inference serve` defaults to `MUSE_VISION_DEVICE=cpu` (`MUSE_VISION_THREADS` = half of logical CPUs; **0 MiB GPU VRAM**), fitting **full 262K + FP16 Rolling KV + DFlash2 K15 + Vision** on a 24 GiB RX 7900 XTX (`0 ms` impact on text-only turns; ~2–6 s/image on CPU, cached on reuse). With `--native-kv-storage q4_1` (which frees ~2.1 GiB VRAM and keeps Rolling KV on local layers), vision **automatically switches to GPU** (~0.1–0.6 s/image) while still fitting full 262K on 24 GiB (`GGML_CUDA_FA_Q4_1_Q4_1=1` compiled in). Run `muse-inference pull glimmer --no-vision` once to skip vision, or set `MUSE_VISION_DEVICE=gpu`/`cpu` explicitly to override.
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

The `v3` figures at M=510 are historical baselines for r6.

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
| `MUSE_VISION_DEVICE` | `cpu` (`fp16` KV) / `gpu` (`q4_1` KV) | `cpu` (0 MiB GPU VRAM) or `gpu` (~0.1–0.6 s/image, ~2.2 GiB VRAM) |
| `MUSE_VISION_THREADS` | `hw_threads / 2` | positive integer CPU threads for CPU vision encoder |
| `MUSE_LOCAL_ROLLING_KV` | `1` (`concurrency=1`) | `0` (off; single-session only) |
| `MUSE_AUTO_CONTEXT` | `1` (auto-fit to free VRAM) | `0` (disable; `--context` always overrides) |
| `MUSE_VRAM_RESERVE_MIB` | `1536` (1.5 GiB headroom) | integer MiB reserved for display/desktop |
| `MUSE_COMPACT_DFLASH_BF16` | `1` (auto lossless BF16) | `0` (use raw F32 `dflash2.ptn`) |
| `MUSE_LOG_TURNS` | `1` | `0` (disable `[Muse]` turn logs) |

---

## 한국어

### 주요 특징

M=510의 `v3` 수치는 r6 비교용 과거 기준값입니다.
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
- **비전 기본 ON (KV 설정에 따라 CPU/GPU 자동 선택 · 대화당 최대 8장)**: `muse-inference pull glimmer`는 기본적으로 `vision/vision.ptn`까지 함께 받으며, ROCm `.ptn`에서도 **대화당 최대 8장 이미지**(CUDA/MLX와 동일, 이전 턴 이미지는 프리픽스 캐시로 재인코딩 생략)를 지원합니다. 기본 `fp16` KV에서는 `MUSE_VISION_DEVICE=cpu`(`MUSE_VISION_THREADS` 기본 논리 코어 절반, **GPU VRAM 0 MiB**)로 동작해 **262K + FP16 Rolling KV + DFlash2 K15 + 비전**이 24 GiB 한 장에 동시에 올라갑니다(텍스트 전용 턴 `0 ms`, 이미지 장당 약 2~6초 · 재사용 시 프리픽스 캐시 적용). `--native-kv-storage q4_1`로 실행하면 전역 KV 절감(~2.1 GiB, 로컬 층은 Rolling KV 유지) 여유 덕분에 **비전이 자동으로 GPU로 전환**(장당 약 0.1~0.6초)되면서 24 GiB에서 262K를 그대로 유지합니다(`GGML_CUDA_FA_Q4_1_Q4_1=1` 커널 포함). 텍스트 전용만 쓰려면 `muse-inference pull glimmer --no-vision`을 1회 실행하거나, `MUSE_VISION_DEVICE=cpu`/`gpu`로 직접 고정할 수 있습니다.
- **실시간 여유 VRAM 기반 최대 컨텍스트 자동 산정**: 단일 세션 ROCm GPU 실행 시(`--context`를 직접 지정하지 않으면) 실제 AMDGPU 여유 VRAM을 읽어 기본 `1,536 MiB` 데스크톱 여유(`MUSE_VRAM_RESERVE_MIB`)를 남기고 `262,144` 한도 내에서 최대 안전 컨텍스트를 자동 결정합니다(24 GiB RX 7900 XTX 유휴 기준 텍스트 전용 및 CPU 비전 262K, GPU 비전 약 162K 자동 적용 · 데스크톱 VRAM 점유가 크면 자동 축소 · `MUSE_AUTO_CONTEXT=0`으로 해제). `--concurrency 2` 이상에서는 단일 세션 전용 Rolling KV가 자동으로 꺼지므로 `--context`를 줄여 사용하세요.

### 실측 성능 (RX 7900 XTX 24 GiB · 262K 컨텍스트 · ABBA)

- **Chunk 510 (기본, `v3` `1b:1`)**: 8K 프리필 `949 → 1,273 tok/s (+34.1%)`, 검증 지연 `−9.1~−9.8%`, JSON 디코드 `173 → 203 tok/s (+17.3%)`, 한국어 디코드 `60 → 70 tok/s (+17.1%)`, VRAM `−15 MiB`.
- **Chunk 1024 (실험, `v3` `1b:1`)**: 8K 프리필 `1,362 tok/s (+43.4%)`, 64K 프리필 `1,150 tok/s (+34.9%)`, 64K 디코드 `121.4 tok/s`.

### 프리필 모드 비교 (`0` vs `1a` vs `1b`) — 속도 · VRAM · 품질

M=510의 `v3` 수치는 r6 비교용 과거 기준값입니다.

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
