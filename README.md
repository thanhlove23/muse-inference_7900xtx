# muse-inference · r7(nvfp4)

[한국어](#한국어) · [English](#english)

## 한국어

**Radeon RX 7900 XTX**에서 Meta Muse Glimmer 1.5 30B를 실행하는 NVFP4 전용 배포판입니다.
Seven R4 엔진으로 텍스트와 이미지 입력을 처리하고 OpenAI 호환 API를 제공합니다.

- RDNA3 전용 HIP 커널, K-major 가중치 배치, WMMA 연산
- DFlash2 K15 추측 디코딩과 CPU 비전 인코더
- 기본 컨텍스트 262,144토큰 · 전역 13층은 NVFP4 KV, 로컬 39층과 초안 5층은 FP16 KV

### 설치와 실행

Linux x86-64, RX 7900 XTX 24 GB, ROCm 10.x(HIP 및 gfx1100용 rocBLAS), Python 3.11 이상이 필요합니다.
glibc 2.44 이상과 `GLIBCXX_3.4.32`를 지원하는 libstdc++, 디스크 여유 공간 50 GB 이상을 준비하세요.

[GitHub Releases](https://github.com/thanhlove23/muse-inference_7900xtx/releases)에서 **r7(nvfp4)**의 `.whl` 파일을 빈 폴더에 내려받고, 그 폴더에서 가상환경을 활성화한 뒤 실행하세요.

```bash
python -m pip install ./muse_inference-*.whl
muse-inference pull glimmer
muse-inference serve
```

첫 `pull`이 [공식 모델](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch)을 내려받아 자동 변환합니다.
이후에는 `muse-inference serve`만 실행하세요.

- API 주소는 `http://127.0.0.1:8080/v1`, 모델 ID는 `glimmer_1_5`입니다.
- 서버 상태는 `curl http://127.0.0.1:8080/health`로 확인할 수 있습니다.

### 벤치마크

RX 7900 XTX 한 장에서 측정한 Seven R4의 **DFlash2 K15 기본 설정** 결과입니다.
트리 온도는 1.8, 최대 자식 수는 8, 깊이는 15입니다.

- **답변 샘플링** — 네 작업 모두 `temperature=1.0`, `top_p=0.95`, `top_k=64`를 사용했습니다.
- **시드** — 2회 측정한 작업은 각각 `seed=42`와 `seed=43`, 1회 측정한 작업은 `seed=42`를 사용했습니다.

| 작업 | 입력 토큰 | 추론 강도 | 측정 횟수 | 초안 수락률 | 디코드(tok/s) |
|---|---:|---|---:|---:|---:|
| 한국어 단락 작성 | 187 | low | 2 | 14.45% | 78.93 |
| 한국어 보고서 작성 | 190 | medium | 2 | 8.91% | 58.15 |
| 한국어 장문 | 2,048 | xhigh | 1 | 18.57% | 93.01 |
| 영문 코딩 | 2,048 | xhigh | 1 | 35.00% | 153.07 |

디코드 속도는 첫 토큰 이후의 추론 토큰과 답변 토큰을 합산해 계산했습니다. 2회 측정한 행은 두 결과의 평균입니다.
`xhigh` 두 요청은 생성 토큰의 99% 이상이 추론에 쓰인 상태에서 출력 한도에 도달했습니다.

#### 캐시 재사용 없는 프리필 성능

| 작업 | 기존 INT4 (tok/s) | Seven R4 NVFP4 (tok/s) | INT4 대비 |
|---|---:|---:|---:|
| 한국어 장문 · 2,048토큰 | 1,096.3 | **1,192.8** | +8.8% |
| 장문 검색 · 36,011토큰 | 1,295.9 | **1,214.3** | −6.3% |

Seven R4에서 첫 토큰까지 걸린 시간은 한국어 장문 **1.72초**, 장문 검색 **29.66초**였습니다.
유효 프리필 처리량은 입력 토큰 수를 HTTP 요청부터 첫 추론 또는 답변 토큰을 받을 때까지 걸린 시간으로 나눈 값입니다.
RX 7900 XTX 한 장에서 작업별로 같은 프롬프트를 엔진마다 한 번씩 측정했습니다. 이 비교에서 Seven R4의 최대 자식 수는 12였습니다(배포 기본값 8).

- **한국어 장문** — `temperature=1.0`, `top_p=0.95`, `top_k=64`, `reasoning_effort=xhigh`, `seed=42`.
- **장문 검색** — `temperature=0`(greedy), `reasoning_effort=low`, `seed=42`, `max_tokens=128`. `top_p`와 `top_k`는 지정하지 않았습니다. Seven R4 측정 중 GPU 전체 VRAM 사용량은 최대 **약 21.1 GiB**였습니다.

#### 기존 INT4와의 디코드 성능 비교 (`reasoning_effort=low`, `seed=42`)

기존 RDNA3 INT4 벤치마크와 같은 프롬프트, 추론 강도, 시드로 Seven R4(`1.8 / 8 / 15`)를 측정한 결과입니다.

- **Greedy** — 앞 세 행과 장문 검색 두 행은 `temperature=0`으로 실행했습니다. Greedy 요청에서는 `top_p`와 `top_k`를 따로 지정하지 않았습니다.
- **Sampled** — `think_c · sampled`만 `temperature=1.0`, `top_p=0.95`, `top_k=64`를 사용했습니다.
- **출력 한도와 반복 횟수** — 짧은 요청은 `max_tokens=256`으로 INT4는 3회, NVFP4는 1회 측정했습니다. 장문 검색은 `max_tokens=512`로 실행했습니다.

| 작업 | 기존 INT4 (tok/s) | Seven R4 NVFP4 (tok/s) | 향상 | INT4 ms/verify | NVFP4 ms/verify | NVFP4 tok/verify |
|---|---:|---:|---:|---:|---:|---:|
| `think_c` · greedy | 82.64 | **88.76** | +7.4% | 49.17 | **41.04** | 3.657 |
| `code` · greedy | 74.52 | **86.33** | +15.8% | 49.08 | **41.02** | 3.556 |
| `easy JSON` · greedy | 193.65 | **294.44** | +52.0% | 48.96 | **39.37** | 11.636 |
| `think_c` · sampled | 72.53 | **86.25** | +18.9% | 49.71 | **41.06** | 3.556 |
| 11,072 tokens (needle PASS) | 156.13 | **159.40** | +2.1% | 51.24 | **45.67** | 7.320 |
| 43,802 tokens (needle PASS) | 133.59 | **156.89** | +17.4% | 56.36 | **45.29** | 7.158 |

#### Seven R6 (`SWA WMMA` + `DoSA++`) 최신 실측 (`reasoning_effort=low`, `seed=42`)

로컬 롤링 39층·초안 5층 전용 WMMA SWA 커널(`MUSE_SWA_WMMA=1`)과 32K 초과 구간 DoSA++ 희소 전역 어텐션(`MUSE_DOSA_SPARSE=1`, `top_k=256` 페이지)을 추가한 Seven R6(`1.8 / 8 / 15`) 실측입니다.

| 작업 | 기존 INT4 (tok/s) | Seven R6 NVFP4 (tok/s) | 향상 | INT4 ms/verify | R6 ms/verify | R6 tok/verify |
|---|---:|---:|---:|---:|---:|---:|
| `think_c` · greedy | 82.64 | **101.10** | +22.3% | 49.17 | **38.22** | 3.879 |
| `code` · greedy | 74.52 | **94.43** | +26.7% | 49.08 | **38.03** | 3.606 |
| `easy JSON` · greedy | 193.65 | **316.05** | +63.2% | 48.96 | **36.67** | 11.636 |
| `think_c` · sampled | 72.53 | **111.92** | +54.3% | 49.71 | **37.97** | 4.267 |
| 11,072 tokens (needle PASS) | 156.13 | **193.51** | +24.0% | 51.24 | **39.19** | 7.625 |
| 43,802 tokens (needle PASS) | 133.59 | **155.28** | +16.2% | 56.36 | **42.93** | 6.708 |
| 65,536 tokens · DoSA++ (needle PASS) | — | **121.73** | — | — | **44.46** | 5.441 |

순수 cold-cache 프리필(미캐시 기준): **2K 1,256.3 tok/s**(1.61초), **11K 1,317.8 tok/s**(8.38초), **36K 1,247.6 tok/s**(28.84초), **65K(DoSA++) 1,194.5 tok/s**(54.84초, 최저 VRAM 여유 ~3.0 GiB).

### 감사의 글

NVFP4 커널 설계에 참고한 [volta-fp4](https://github.com/DFveloper/volta-fp4)를 공개해 주신 DFveloper님과, DoSA++ 희소 전역 어텐션 및 단일 런치 WMMA SWA 아이디어에 영감을 준 [nefon](https://github.com/catonooka/nefon) 프로젝트에 감사드립니다.
이 프로젝트의 K-major 가중치 배치, 스케일 사전 변환, FP4 고속 복원 기법을 참고해 AMD RDNA3에 맞도록 HIP과 WMMA로 구현했습니다.

[엔진과 모델 변환](docs/seven-r4.md) · [기본 설정](default_config.toml) · [Apache-2.0 라이선스](LICENSE)

Meta의 muse-inference를 기반으로 하며, 모델 가중치에는 Meta의 별도 이용 조건이 적용됩니다.

---

## English

This NVFP4-only release runs Meta Muse Glimmer 1.5 30B on the **Radeon RX 7900 XTX**.
The Seven R4 engine accepts text and images through an OpenAI-compatible API.

- RDNA3 HIP kernels with a K-major weight layout and WMMA operations
- DFlash2 K15 speculative decoding and a CPU vision encoder
- A default context window of 262,144 tokens. The 13 global attention layers use an NVFP4 KV cache. The 39 local attention layers and 5 draft layers use FP16 KV caches.

### Installation and usage

- **Hardware** — Radeon RX 7900 XTX with 24 GB of VRAM and at least 50 GB of free disk space
- **System** — Linux x86-64, glibc 2.44 or later, and libstdc++ with `GLIBCXX_3.4.32` support
- **Runtime** — Python 3.11 or later and ROCm 10.x with HIP and rocBLAS for gfx1100

Download the **r7(nvfp4)** `.whl` file from [GitHub Releases](https://github.com/thanhlove23/muse-inference_7900xtx/releases) into an empty directory.
Open a terminal in that directory, activate a Python virtual environment, and run the following commands.

```bash
python -m pip install ./muse_inference-*.whl
muse-inference pull glimmer
muse-inference serve
```

The first `pull` downloads the [official model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) and converts it automatically.
On subsequent starts, run only `muse-inference serve`.

- **API base URL** — `http://127.0.0.1:8080/v1`
- **Model ID** — `glimmer_1_5`
- **Health check** — `curl http://127.0.0.1:8080/health`

### Benchmarks

These results were measured on a single RX 7900 XTX using Seven R4 with the **default DFlash2 K15 settings**.
The draft tree used a temperature of 1.8, up to 8 children per node, and a depth of 15.

- **Response sampling** — All four tasks used `temperature=1.0`, `top_p=0.95`, and `top_k=64`.
- **Seeds** — Two-run tasks used `seed=42` and `seed=43`. Single-run tasks used `seed=42`.

| Task | Input tokens | Reasoning effort | Runs | Draft acceptance | Decode (tok/s) |
|---|---:|---|---:|---:|---:|
| Korean paragraph writing | 187 | low | 2 | 14.45% | 78.93 |
| Korean report writing | 190 | medium | 2 | 8.91% | 58.15 |
| Long-form Korean writing | 2,048 | xhigh | 1 | 18.57% | 93.01 |
| Coding in English | 2,048 | xhigh | 1 | 35.00% | 153.07 |

Decode speed counts both reasoning and answer tokens generated after the first token. Rows with two runs show the mean.
Both `xhigh` requests reached the output limit, with reasoning accounting for at least 99% of generated tokens.

#### Prefill performance without cache reuse

| Task | INT4 baseline (tok/s) | Seven R4 NVFP4 (tok/s) | vs. INT4 |
|---|---:|---:|---:|
| Long-form Korean · 2,048 tokens | 1,096.3 | **1,192.8** | +8.8% |
| Retrieval · 36,011 tokens | 1,295.9 | **1,214.3** | −6.3% |

Seven R4 delivered the first token in **1.72 seconds** for the Korean prompt and **29.66 seconds** for retrieval.
Effective prefill throughput is the input token count divided by the time from sending the HTTP request to receiving the first reasoning or answer token.
Each engine ran the same prompt once per task on a single RX 7900 XTX. Seven R4 used up to 12 children per node in this comparison. The release default is 8.

- **Long-form Korean** — `temperature=1.0`, `top_p=0.95`, `top_k=64`, `reasoning_effort=xhigh`, `seed=42`.
- **Retrieval** — `temperature=0` (greedy), `reasoning_effort=low`, `seed=42`, `max_tokens=128`. The request omitted `top_p` and `top_k`. Total GPU memory use peaked at **about 21.1 GiB** during the Seven R4 run.

#### Decode performance vs. the previous INT4 release (`reasoning_effort=low`, `seed=42`)

Seven R4 used the same prompts, reasoning effort, and seed as the earlier RDNA3 INT4 benchmark.
The draft tree settings were `1.8 / 8 / 15` (temperature / maximum children per node / depth).
INT4 is included here only as a benchmark baseline.

- **Greedy** — The first three rows and both retrieval tests used `temperature=0`. Greedy requests omitted `top_p` and `top_k`.
- **Sampled** — Only `think_c · sampled` used `temperature=1.0`, `top_p=0.95`, and `top_k=64`.
- **Output limits and runs** — Each short prompt ran three times on INT4 and once on NVFP4 with `max_tokens=256`. Both retrieval tests used `max_tokens=512`.

| Task | INT4 baseline (tok/s) | Seven R4 NVFP4 (tok/s) | Speedup | INT4 ms/verify | NVFP4 ms/verify | NVFP4 tok/verify |
|---|---:|---:|---:|---:|---:|---:|
| `think_c` · greedy | 82.64 | **88.76** | +7.4% | 49.17 | **41.04** | 3.657 |
| `code` · greedy | 74.52 | **86.33** | +15.8% | 49.08 | **41.02** | 3.556 |
| `easy JSON` · greedy | 193.65 | **294.44** | +52.0% | 48.96 | **39.37** | 11.636 |
| `think_c` · sampled | 72.53 | **86.25** | +18.9% | 49.71 | **41.06** | 3.556 |
| 11,072 tokens (needle PASS) | 156.13 | **159.40** | +2.1% | 51.24 | **45.67** | 7.320 |
| 43,802 tokens (needle PASS) | 133.59 | **156.89** | +17.4% | 56.36 | **45.29** | 7.158 |

#### Latest Seven R6 (`SWA WMMA` + `DoSA++`) results (`reasoning_effort=low`, `seed=42`)

Seven R6 (`1.8 / 8 / 15`) adds dedicated RDNA3 WMMA kernels for the 39 local rolling SWA layers and 5 draft layers (`MUSE_SWA_WMMA=1`), plus DoSA++ sparse global attention (`MUSE_DOSA_SPARSE=1`, `top_k=256` pages) above 32K context.

| Task | INT4 baseline (tok/s) | Seven R6 NVFP4 (tok/s) | Speedup | INT4 ms/verify | R6 ms/verify | R6 tok/verify |
|---|---:|---:|---:|---:|---:|---:|
| `think_c` · greedy | 82.64 | **101.10** | +22.3% | 49.17 | **38.22** | 3.879 |
| `code` · greedy | 74.52 | **94.43** | +26.7% | 49.08 | **38.03** | 3.606 |
| `easy JSON` · greedy | 193.65 | **316.05** | +63.2% | 48.96 | **36.67** | 11.636 |
| `think_c` · sampled | 72.53 | **111.92** | +54.3% | 49.71 | **37.97** | 4.267 |
| 11,072 tokens (needle PASS) | 156.13 | **193.51** | +24.0% | 51.24 | **39.19** | 7.625 |
| 43,802 tokens (needle PASS) | 133.59 | **155.28** | +16.2% | 56.36 | **42.93** | 6.708 |
| 65,536 tokens · DoSA++ (needle PASS) | — | **121.73** | — | — | **44.46** | 5.441 |

Cold-cache prefill throughput (uncached): **2K 1,256.3 tok/s** (1.61s), **11K 1,317.8 tok/s** (8.38s), **36K 1,247.6 tok/s** (28.84s), and **65K (DoSA++) 1,194.5 tok/s** (54.84s, ~3.0 GiB minimum free VRAM).

### Acknowledgements

We thank DFveloper for sharing [volta-fp4](https://github.com/DFveloper/volta-fp4), which informed our NVFP4 kernel design, and the [nefon](https://github.com/catonooka/nefon) project for inspiring our DoSA++ sparse global attention and single-launch WMMA SWA design.
We adapted the project's K-major weight layout, scale preprocessing, and fast FP4 decoding techniques for AMD RDNA3 using HIP and WMMA.

[Engine and model conversion (Korean)](docs/seven-r4.md) · [Default configuration](default_config.toml) · [Apache 2.0 license](LICENSE)

This project is based on Meta’s muse-inference. Meta’s separate terms apply to the model weights.
