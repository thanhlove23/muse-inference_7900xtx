# muse-inference · r9.1(nvfp4)

[한국어](#한국어) · [English](#english)

툴 호출에서 유일하게 대응하는 `snake_case` ↔ `camelCase` 키를 정규화하고, 스키마 오류는 에이전트가 스스로 수정하도록 전달합니다(`MUSE_STRICT_TOOL_SCHEMA=1`이면 기존처럼 502로 차단).

<a id="quickstart"></a>
## 설치 및 업그레이드 · Install or upgrade

Linux x86-64 · RX 7900 XTX · ROCm 10.x · Python 3.11+ · Bash

가상환경을 활성화한 뒤 실행하세요. r8·r9 사용자도 같은 명령으로 업그레이드할 수 있습니다.
기존 NVFP4 모델은 검증 후 재사용하고 서버는 새 버전으로 다시 시작하세요.

Activate your virtual environment first. The same commands upgrade r8 or r9 and reuse verified NVFP4 weights.
Restart the server to load the new engine.

```bash
wheel=muse_inference-0.1.0rc11+rocm10.0.rdna3.r9.1.nvfp4-py3-none-linux_x86_64.whl
curl -fL "https://github.com/thanhlove23/muse-inference_7900xtx/releases/download/r9.1-nvfp4/${wheel/+/.}" -o "$wheel"
python -m pip install --upgrade "./$wheel"
muse-inference pull glimmer
muse-inference serve
```

## 한국어

**Radeon RX 7900 XTX**에서 Meta Muse Glimmer 1.5 30B를 실행하는 NVFP4 전용 배포판입니다.
Seven R7 v6(`48f8ffac20`)으로 텍스트와 이미지 입력을 처리하고 OpenAI 호환 API를 제공합니다.

- RDNA3 전용 HIP 커널, K-major 가중치 배치, WMMA 연산
- DFlash2 K15 추측 디코딩과 CPU 비전 인코더
- 기본 컨텍스트 262,144토큰 · 전역 13층은 NVFP4 KV, 로컬 39층과 초안 5층은 FP16 KV

### 설치와 실행

Linux x86-64, RX 7900 XTX 24 GB, ROCm 10.x(HIP 및 gfx1100용 rocBLAS), Python 3.11 이상이 필요합니다.
glibc 2.44 이상과 `GLIBCXX_3.4.32`를 지원하는 libstdc++, 디스크 여유 공간 50 GB 이상을 준비하세요.

[r9.1(nvfp4) 릴리스](https://github.com/thanhlove23/muse-inference_7900xtx/releases/tag/r9.1-nvfp4)에서 휠을 받습니다. 상단 명령은 GitHub에서 바뀐 파일명의 `+`를 복원합니다. 빈 폴더에서 Python 가상환경을 활성화한 뒤 실행하세요.

[설치 및 업그레이드 명령](#quickstart)

첫 `pull`이 [공식 모델](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch)을 내려받아 자동 변환합니다.
이후에는 `muse-inference serve`만 실행하세요.

- API 주소는 `http://127.0.0.1:8080/v1`, 모델 ID는 `glimmer_1_5`입니다.
- 서버 상태는 `curl http://127.0.0.1:8080/health`로 확인할 수 있습니다.

### 벤치마크

#### Seven R7 v6 실측 · `48f8ffac20`

단문에서 R7 기준 대비 검증 시간은 **37.52 → 33.09 ms/verify (-11.81%)**, 처리량은 **97.26 → 110.29 tok/s (+13.40%)**였습니다.
아래 증감률은 v5 대비입니다. 모든 요청은 캐시 재사용 없이 측정했고 11K 디코드 수치는 제공되지 않았습니다.
전 구간에서 SHA-256이 7/7 비트 단위로 일치했습니다. C1/H1 안정화를 포함하며 링버퍼와 수집 훅은 없습니다.

| Input | Tokens | Cached | Prefill (tok/s) | Decode (tok/s) | Min free VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| 11K | 11,072 | 0 | 1,378.30 (+4.28%) | — | 3,060.98 |
| 65K | 65,536 | 0 | 1,232.80 (+4.04%) | 149.20 (+7.34%) | 3,019.01 |
| 131K | 130,752 | 0 | 1,169.80 (+4.32%) | 155.30 (+9.37%) | 3,018.97 |
| 262K | 261,824 | 0 | 1,111.50 (+4.60%) | 151.10 (+15.52%) | 2,996.79 |

#### 이전 실측 · Seven R4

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

<a id="r6-ko"></a>
#### Seven R6 수정판 · `cc00e0ff96`

로컬·초안층에는 SWA WMMA를 사용합니다. 물리 KV 행 수가 32,768을 넘으면 전역층이 토큰과 KV 헤드별로 보이는 페이지의 점수 상한을 계산해 최대 256개(페이지당 128행)를 선택합니다. 뒤쪽 질의가 앞쪽 토큰의 페이지 선택에 영향을 주던 문제를 수정했습니다. 희소 어텐션은 근사 방식이므로 전체 어텐션과 출력이 달라질 수 있습니다.

RX 7900 XTX에서 DFlash2 K15(`1.8 / 8 / 15`), `reasoning_effort=low`, `seed=42`로 각 요청을 한 번씩 실행했습니다. 샘플링 한 건만 `temperature=1.0`, `top_p=0.95`, `top_k=64`이며 나머지는 `temperature=0`입니다.

| 작업 | 입력 토큰 | 캐시 재사용 | 첫 토큰(초) | 디코드(tok/s) | ms/검증 | 토큰/검증 |
|---|---:|---:|---:|---:|---:|---:|
| 65K independent | 65,536 | 0 | 57.75 | **113.91** | 56.02 | 6.429 |
| think_c · greedy | 188 | 0 | 0.30 | **89.62** | 40.07 | 3.606 |
| code · greedy | 181 | 149 | 0.15 | **91.94** | 40.20 | 3.710 |
| easy JSON · greedy | 192 | 149 | 0.17 | **302.82** | 38.28 | 11.636 |
| think_c · sampled | 188 | 149 | 0.17 | **100.50** | 40.27 | 4.063 |
| 11K | 11,072 | 41 | 8.83 | **155.88** | 53.36 | 8.364 |
| 43K | 43,802 | 10,889 | 29.06 | **144.26** | 57.62 | 8.375 |

**65,536토큰 검색**에서 캐시 재사용 없이 첫 토큰까지 57.75초가 걸렸고 유효 프리필은 **1,134.9 tok/s**였습니다. 65K 요청을 먼저 실행한 뒤 짧은 생성, 11K, 43K 순으로 측정했습니다. 세 길이 모두 검색 정답을 확인했습니다.

### 감사의 글

NVFP4 커널 설계에 참고한 [volta-fp4](https://github.com/DFveloper/volta-fp4)를 공개해 주신 DFveloper님과, 페이지 기반 희소 전역 어텐션 및 단일 런치 WMMA SWA 아이디어에 영감을 준 [nefon](https://github.com/catonooka/nefon) 프로젝트에 감사드립니다.
이 프로젝트의 K-major 가중치 배치, 스케일 사전 변환, FP4 고속 복원 기법을 참고해 AMD RDNA3에 맞도록 HIP과 WMMA로 구현했습니다.

[엔진과 모델 변환](docs/seven-r4.md) · [기본 설정](default_config.toml) · [Apache-2.0 라이선스](LICENSE)

Meta의 muse-inference를 기반으로 하며, 모델 가중치에는 Meta의 별도 이용 조건이 적용됩니다.

---

## English

This NVFP4-only release runs Meta Muse Glimmer 1.5 30B on the **Radeon RX 7900 XTX**.
The Seven R7 v6 engine (`48f8ffac20`) accepts text and images through an OpenAI-compatible API.

- RDNA3 HIP kernels with a K-major weight layout and WMMA operations
- DFlash2 K15 speculative decoding and a CPU vision encoder
- A default context window of 262,144 tokens. The 13 global attention layers use an NVFP4 KV cache. The 39 local attention layers and 5 draft layers use FP16 KV caches.

### Installation and usage

- **Hardware** — Radeon RX 7900 XTX with 24 GB of VRAM and at least 50 GB of free disk space
- **System** — Linux x86-64, glibc 2.44 or later, and libstdc++ with `GLIBCXX_3.4.32` support
- **Runtime** — Python 3.11 or later and ROCm 10.x with HIP and rocBLAS for gfx1100

Activate a Python virtual environment in an empty directory. The commands above download the [r9.1(nvfp4) wheel](https://github.com/thanhlove23/muse-inference_7900xtx/releases/tag/r9.1-nvfp4) and restore the `+` in its filename for pip.

[Install or upgrade commands](#quickstart)

The first `pull` downloads the [official model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) and converts it automatically.
On subsequent starts, run only `muse-inference serve`.

- **API base URL** — `http://127.0.0.1:8080/v1`
- **Model ID** — `glimmer_1_5`
- **Health check** — `curl http://127.0.0.1:8080/health`

### Benchmarks

#### Seven R7 v6 measurements · `48f8ffac20`

On short prompts, verification time fell from **37.52 to 33.09 ms/verify (-11.81%)** and throughput rose from **97.26 to 110.29 tok/s (+13.40%)** against the R7 baseline.
The table compares uncached runs with v5. No 11K decode rate was reported.
All seven SHA-256 checks matched bit for bit across the tested lengths. This build includes C1/H1 stabilization and has no ring buffer or collection hooks.

| Input | Tokens | Cached | Prefill (tok/s) | Decode (tok/s) | Min free VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| 11K | 11,072 | 0 | 1,378.30 (+4.28%) | — | 3,060.98 |
| 65K | 65,536 | 0 | 1,232.80 (+4.04%) | 149.20 (+7.34%) | 3,019.01 |
| 131K | 130,752 | 0 | 1,169.80 (+4.32%) | 155.30 (+9.37%) | 3,018.97 |
| 262K | 261,824 | 0 | 1,111.50 (+4.60%) | 151.10 (+15.52%) | 2,996.79 |

#### Historical results · Seven R4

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

<a id="r6-en"></a>
#### Updated Seven R6 · `cc00e0ff96`

Local and draft layers use SWA WMMA. Above 32,768 physical KV rows, global attention ranks visible pages by score bounds per token and KV head, keeping up to 256 pages of 128 rows each. The fix prevents later queries from influencing earlier tokens’ page selection. Sparse attention is approximate and can change outputs relative to full attention.

Each request ran once on an RX 7900 XTX with DFlash2 K15 (`1.8 / 8 / 15`), `reasoning_effort=low` and `seed=42`. The sampled row used `temperature=1.0`, `top_p=0.95` and `top_k=64`. All other requests used `temperature=0`.

| Task | Input tokens | Cached tokens | First token (s) | Decode (tok/s) | ms/verify | Tokens/verify |
|---|---:|---:|---:|---:|---:|---:|
| 65K independent | 65,536 | 0 | 57.75 | **113.91** | 56.02 | 6.429 |
| think_c · greedy | 188 | 0 | 0.30 | **89.62** | 40.07 | 3.606 |
| code · greedy | 181 | 149 | 0.15 | **91.94** | 40.20 | 3.710 |
| easy JSON · greedy | 192 | 149 | 0.17 | **302.82** | 38.28 | 11.636 |
| think_c · sampled | 188 | 149 | 0.17 | **100.50** | 40.27 | 4.063 |
| 11K | 11,072 | 41 | 8.83 | **155.88** | 53.36 | 8.364 |
| 43K | 43,802 | 10,889 | 29.06 | **144.26** | 57.62 | 8.375 |

**65,536-token retrieval** took 57.75 seconds to first token with no prefix reuse, or **1,134.9 tok/s** effective prefill. We ran the 65K requests first, followed by short generation, 11K and 43K. Retrieval passed at all three lengths.

### Acknowledgements

We thank DFveloper for sharing [volta-fp4](https://github.com/DFveloper/volta-fp4), which informed our NVFP4 kernel design, and the [nefon](https://github.com/catonooka/nefon) project for inspiring our page-based sparse global attention and single-launch WMMA SWA design.
We adapted the project's K-major weight layout, scale preprocessing, and fast FP4 decoding techniques for AMD RDNA3 using HIP and WMMA.

[Engine and model conversion (Korean)](docs/seven-r4.md) · [Default configuration](default_config.toml) · [Apache 2.0 license](LICENSE)

This project is based on Meta’s muse-inference. Meta’s separate terms apply to the model weights.
