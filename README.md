# muse-inference · Muse Glimmer 1.5 30B NVFP4 · Radeon RX 7900 XTX

**AMD Radeon RX 7900 XTX 24GB 한 장에 최적화한 로컬 추론 서버입니다.** [Meta 공식 NVFP4 가중치](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch)를 처음 받을 때 RDNA 3에 맞게 재배열합니다. NVIDIA GPU나 CUDA는 필요 없습니다.

**This community fork is optimized for a single AMD Radeon RX 7900 XTX with 24 GB of VRAM.** On first download, it repacks [Meta’s official NVFP4 weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch) for RDNA 3. It runs locally without CUDA or an NVIDIA GPU.

[**r14.3(nvfp4)**](https://github.com/thanhlove23/muse-inference_7900xtx/releases/tag/r14.3-nvfp4) · Linux x86-64 · ROCm 10.x · 256K max · OpenAI 호환 API / OpenAI-compatible API

| 실행 명령 / Command | 설명 / Description |
|---|---|
| `muse-inference serve` | 기본 Dense + 발췌로 긴 컨텍스트에서 정확도를 높였습니다.<br>The default Dense mode uses automatic excerpts to improve long-context accuracy. |
| `muse-inference serve --mode dosa` | DoSA + 발췌로 긴 컨텍스트에서 정확도를 높이고 디코딩 속도까지 높였습니다.<br>DoSA with automatic excerpts improves long-context accuracy and speeds up decoding. |

**긴 문서를 요약하거나 분석할 때는 DoSA를 써 보세요.** 240K 운송 기록을 다룬 두 요청에서 디코딩 속도가 Dense 49.82 tok/s에서 DoSA **80.63 tok/s(+61.8%)**로 올랐습니다.

**Try DoSA for long-document summaries and analysis.** Across two requests on a 240K-token shipping log, DoSA decoded at **80.63 tok/s**, up **61.8%** from 49.82 tok/s with Dense.

**[자동 발췌](docs/seven-r4.md#자동-발췌)**는 두 모드에서 기본으로 켜집니다. 긴 배송표를 한 번 보내고 “서울 배송일은?”에 이어 “부산 배송일은?”이라고 물어보세요. 서버가 표에서 부산 행을 찾아 모델에 다시 보여 줍니다.

**Automatic excerpts** are on in both modes. Send a long shipping schedule once. Ask “When is the Seoul delivery?” and then “When is the Busan delivery?” The server finds the Busan row and shows it to the model again.

**R14.3**에서는 Pi, OpenCode, Hermes, OMP가 다시 보낸 텍스트 파일 읽기 결과도 검색합니다. 예를 들어 Pi에서 `/resume`으로 대화를 열고 “아까 읽은 배송표.txt에서 서울 배송일은?”이라고 물어보세요. “내가 붙여 넣은 표에서”라고 지정하면 사용자 원문에서 찾습니다. 여러 출처에 답이 있고 질문에서 구분할 수 없으면 발췌를 생략합니다.

**R14.3** also searches text reads returned by Pi, OpenCode, Hermes and OMP. After `/resume`, ask “When is the Seoul delivery in the file you read?” or specify “in the table I pasted.” Ambiguous matches across sources are skipped.

“기존.txt의 서울 보관료와 수정.txt의 부산 보관료는 각각 얼마야?”처럼 두세 자료를 비교할 수 있습니다. 한쪽 근거가 빠지면 전체 발췌를 생략합니다.

For comparisons, name two or three sources and the fields to look up. All sides must have evidence.

**한 턴만 쓰는 발췌** · R14.1에서는 주로 사용자가 붙여 넣은 자료를 검색했습니다. R14.3은 파일 읽기 결과와 CSV·JSON 레코드도 검색합니다. 다음 턴에 발췌가 남아 문맥을 오염시키지 않도록 발췌 직전까지의 KV만 재사용합니다. 그 뒤는 앱이 보낸 질문과 답변으로 다시 계산합니다. 대화 기록은 그대로 남습니다.

**One-turn excerpts** · R14.1 searched pasted user documents. R14.3 also searches completed file reads and recognizes CSV and JSON records. Reuse stops before the temporary excerpt. The server recomputes the suffix from the conversation the client sends back. This prevents hidden excerpts from carrying over and preserves the visible history.

질문 앞의 문맥이 8,192~32,768토큰이면 뚜렷한 근거가 있을 때만 발췌합니다. 앱은 현재 요청의 `messages`에 원문과 도구 호출·결과를 포함해야 합니다. 서버가 파일을 다시 열지는 않습니다.

With 8,192–32,768 tokens before the question, only strong matches qualify. Include the original document or the tool call and its result in the current request’s `messages`. The server never reopens the file.

**OpenCode**는 기존 세션을 그대로 이어서 쓰세요. 서버가 이전 답변의 토큰을 재사용할 때도 새 질문 앞에 발췌를 붙입니다.

**OpenCode** users can continue the same session. Excerpts work even when the server reuses the exact tokens of earlier replies.

## 1. 설치 및 업그레이드 / Install or upgrade

RX 7900 XTX용 rocBLAS(`gfx1100`), glibc 2.44 이상, `GLIBCXX_3.4.32`를 지원하는 libstdc++, Python 3.11 이상이 필요합니다. 처음에는 원본과 변환본을 함께 저장할 디스크 공간을 **약 50GB** 확보하세요.

You’ll need rocBLAS for `gfx1100`, glibc 2.44 or later, libstdc++ with `GLIBCXX_3.4.32`, and Python 3.11 or later. Allow **about 50 GB** of free disk space for the original and repacked weights.

처음 설치하면 Bash에서 가상환경을 만드세요. 업그레이드할 때는 서버를 중지하고 기존 가상환경을 활성화하세요.

For a fresh install, create a virtual environment in Bash. To upgrade, stop the server and activate your existing environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

아래 명령으로 체크섬을 확인하고 패키지를 설치한 뒤 모델을 받습니다. 파일명의 `0.1.0rc13`은 기본 패키지 버전입니다. `muse-inference --version`에 `r14.3(nvfp4)`가 표시되는지 확인하세요.

Run the commands below to verify the checksum, install the package and download the model. The filename uses the base version `0.1.0rc13`. Check that `muse-inference --version` shows `r14.3(nvfp4)`.

```bash
base=https://github.com/thanhlove23/muse-inference_7900xtx/releases/download/r14.3-nvfp4
wheel=muse_inference-0.1.0rc13+rocm10.0.rdna3.r14.3.nvfp4-py3-none-linux_x86_64.whl
asset=${wheel/+/.}
curl -fL "$base/$asset" -o "$asset" &&
curl -fL "$base/$asset.sha256" -o "$asset.sha256" &&
sha256sum --check "$asset.sha256" &&
mv -- "$asset" "$wheel" &&
python -m pip install --upgrade "./$wheel" &&
muse-inference --version &&
muse-inference pull glimmer
```

`pull glimmer`는 모델과 초안 파일을 내려받아 변환하고 검증된 파일은 재사용합니다. 텍스트 전용이면 마지막 줄을 `muse-inference pull glimmer --no-vision`으로 바꾸세요. [모델 출처와 저장 경로](docs/seven-r4.md)

`pull glimmer` downloads and converts the model and draft files, reusing verified files. For text only, replace the last line with `muse-inference pull glimmer --no-vision`. [Model sources and storage paths (Korean)](docs/seven-r4.md)

## 2. 서버 실행 / Start the server

새 터미널에서는 먼저 `source .venv/bin/activate`를 실행하세요. 기본 모드는 **Dense**입니다.

In a new terminal, run `source .venv/bin/activate` first. The default mode is **Dense**.

```bash
muse-inference serve
```

긴 문서에 대해 여러 번 질문한다면 **DoSA**를 써 보세요. 두 모드는 같은 모델 파일을 씁니다. 모드를 바꾸려면 Ctrl+C로 서버를 중지하고 원하는 명령으로 다시 시작하세요.

For repeated questions about long documents, try **DoSA**. Both modes share the model files. To switch modes, stop the server with Ctrl+C and restart it with the command you want.

```bash
muse-inference serve --mode dosa
```

**두 모드 모두 `Think in English.` 한 문장만 추가합니다.** 답변 언어나 길이는 지정하지 않습니다. 이 지시를 끄려면 실행 명령 앞에 `MUSE_EN_THINK_PROMPT=0`을 붙이세요. 예를 들어 `MUSE_EN_THINK_PROMPT=0 muse-inference serve --mode dosa`로 실행할 수 있습니다.

**Both modes add only `Think in English.`** This leaves the answer language and length unspecified. To disable the instruction, prefix either command with `MUSE_EN_THINK_PROMPT=0`, for example `MUSE_EN_THINK_PROMPT=0 muse-inference serve --mode dosa`.

서버는 여유 VRAM에 맞춰 입력과 출력을 합친 컨텍스트를 256토큰 단위로 자동 설정합니다. 최대 262,144토큰이며 모델 로드 직후 1,500MiB 이상 남아야 합니다. 부족하면 다른 GPU 앱을 닫고 다시 시작하세요.

The server sizes the context automatically in 256-token steps, up to 262,144 tokens shared between input and output. At least 1,500 MiB of VRAM must remain free after loading. If startup fails for lack of memory, close other GPU apps and restart the server.

[기본 설정 / Defaults](default_config.toml) · [VRAM별 컨텍스트 크기 / Context sizing (Korean)](docs/seven-r4.md#컨텍스트와-vram)

## 3. 첫 응답 확인 / Send a test request

서버를 켜 둔 채 다른 터미널에서 실행하세요. 첫 요청의 `context_length`는 실제 컨텍스트 크기입니다. 두 번째 요청의 답은 `choices[0].message.content`에 있습니다.

Leave the server running and open a second terminal. The first request shows the actual `context_length`. The second asks in Korean for a one-sentence description of Seoul. Read the reply in `choices[0].message.content`.

```bash
curl -fsS http://127.0.0.1:8080/v1/models

curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glimmer_1_5",
    "messages": [{"role": "user", "content": "서울을 한 문장으로 소개해 줘."}],
    "reasoning_effort": "low",
    "max_tokens": 512
  }'
```

채팅 앱에는 아래 API 주소와 모델 ID를 입력하세요.

Use these settings in your chat client.

- API 주소 / Base URL · `http://127.0.0.1:8080/v1`
- 모델 ID / Model ID · `glimmer_1_5`

## 4. 긴 문서 처리 방식 / How the modes read long documents

**Dense**는 전역 13개 층에서 전체 문맥을 읽습니다. 문서 여러 곳의 수치나 코드를 대조할 때 권장합니다.

**Dense** reads the entire available context in all 13 global attention layers. Use it when you need to compare numbers or code across a document.

**DoSA**는 문맥이 32,768토큰을 넘으면 처음 읽을 때 일부 페이지를 건너뜁니다. 캐시를 재사용하는 짧은 후속 질문은 조건을 만족하면 전체 문맥을 읽고, 생성 중에는 R7으로 토큰을 선별합니다. 처음 놓친 정보는 복구되지 않을 수 있고 반복 중단 기능이 긴 코드나 표를 자를 수 있습니다.

**DoSA** skips some pages during prefill above 32,768 tokens. Short follow-ups that qualify for cache reuse can read the full context. During generation, R7 selects individual tokens. DoSA can miss details during prefill that later steps cannot recover, and its repetition guard can cut off long code blocks or tables.

[후속 질문 조건과 주의점 / Follow-up rules and limitations (Korean)](docs/seven-r4.md)

## 5. RX 7900 XTX 24GB 실측 / Benchmarks on one RX 7900 XTX

아래 R14 수치는 최초 배포본에서 측정했습니다. 장문 시험에는 R14.1에서 쓰던 이전 영어 추론 지시를 직접 넣었습니다. 공식 패키지와 비교한 표준 43건에는 이 지시를 넣지 않았습니다. 아래 향상률은 각 표의 실행 모드나 엔진을 비교한 값입니다.

The R14 figures below come from the original release. Long-context requests explicitly included the previous English reasoning instruction used in R14.1. The 43 standard requests used for the official package comparison omitted it. The speedups compare the modes or engines named in each table.

### 240K에서 DoSA를 쓰는 이유 / Why use DoSA at 240K?

240K 운송 기록을 한국어로 요약하고 영어로 분석하는 데 쓴 **디코드 시간은 총 10.28초에서 6.35초로 줄었습니다.** 같은 길이의 원장에서 행을 복사하거나 숫자를 비교할 때는 두 모드 모두 더 빨랐습니다.

For a Korean summary and an English analysis of a 240K-token shipping log, **total decode time fell from 10.28 to 6.35 seconds**. Both modes decoded faster when copying rows or comparing numbers in a ledger of the same length.

| 작업 / Task | Dense (tok/s) | DoSA (tok/s) | 향상률 / Gain |
|---|---:|---:|---:|
| 한국어 요약 / Korean summary | 49.37 | 77.75 | +57.5% |
| 영어 분석 / English analysis | 50.29 | 83.72 | +66.5% |
| **요약·분석 2건 / Both generation tasks** | **49.82** | **80.63** | **+61.8%** |
| 원장 행 복사 25건 / Copy ledger rows (25) | 133.84 | 189.80 | +41.8% |
| 원장 수치 비교 12건 / Compare ledger values (12) | 111.14 | 163.81 | +47.4% |
| **원장 후속 질문 37건 / All ledger follow-ups (37)** | **127.16** | **182.18** | **+43.3%** |

두 모드에 같은 요청을 보냈습니다. 요약·분석은 언어별 1회씩 256토큰까지 생성해 속도만 측정했고, 105문항 정확도 시험에서 제외했습니다. 처리량은 추론을 포함한 총 생성 토큰 수를 총 디코드 시간으로 나눈 값입니다. 프리필 시간은 제외했습니다.

Both modes received the same prompts. For the summary and analysis, we ran each language once per mode. All four runs reached the 256-token cap. We measured speed only and excluded these tasks from the 105-question accuracy test. Throughput is the total number of generated tokens, including reasoning, divided by total decode time. It excludes prefill.

<details>
<summary>요약·분석의 초안 수락률과 검증 시간 / Draft acceptance and verification time</summary>

DoSA 모드에서는 R7이 생성 검증에 사용할 토큰을 선별합니다. 요약·분석 두 건에서 초안 수락률은 비슷했고, 검증 한 번에 든 평균 시간은 약 20ms 줄었습니다.

In DoSA mode, R7 selects which tokens to read when verifying a draft. Across the two tasks, draft acceptance was similar and each verification step took about 20 ms less on average.

| 요약·분석 2건 / Both generation tasks | Dense | DoSA |
|---|---:|---:|
| 초안 토큰 수락률 / Draft acceptance | 11.34% | 12.01% |
| 검증당 생성 토큰 / Tokens generated per step | 2.74 | 2.81 |
| 검증당 디코드 시간 / Decode time per step | 54.95 ms | 34.89 ms |

검증당 시간은 초안 생성 등을 포함한 전체 디코드 시간을 검증 횟수로 나눈 값입니다.

Time per step is total decode time, including draft generation, divided by the number of verification steps.

</details>

### 8K~240K 프리필 / Prefill from 8K to 240K

문서를 처음 읽는 속도는 세 구성 중 **8K·32K·64K에서 R14 Dense**, **128K·240K에서 R14 DoSA**가 가장 빨랐습니다.

Of the three configurations, **R14 Dense** read documents fastest at **8K, 32K and 64K**. **R14 DoSA** led at **128K and 240K**.

| 프리필 (tok/s)<br>Prefill (tok/s) | Pyroclast Q4_K | R14 Dense + 발췌<br>R14 Dense + excerpts | R14 DoSA + 발췌<br>R14 DoSA + excerpts |
|---|---:|---:|---:|
| 8K | 1,337.60 | **1,667.96** | 1,514.85 |
| 32K | 1,227.40 | **1,568.63** | 1,430.13 |
| 64K | 1,091.50 | **1,468.36** | 1,385.15 |
| 128K | 892.30 | 1,271.68 | **1,334.99** |
| 240K | 674.20 | 1,030.98 | **1,267.44** |

한 번에 요청 하나씩, 길이별로 한 번 측정했습니다. 8K에서는 공통 접두부 151토큰, 64K 이상에서는 162토큰을 재사용했습니다. 32K는 입력 전체를 새로 읽었습니다.

We sent one request at a time and measured each length once. The 8K run reused 151 prefix tokens. Runs at 64K and above reused 162. The 32K run read the entire input from scratch.

[Pyroclast 0.6.4](https://github.com/AlienTekOrigin/Pyroclast/tree/7c87ef60536dbb40c87decc69b3fa137e7b7f562)는 [Meta 공식 Q4_K GGUF 본체와 초안](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main), FP16 KV를 사용했습니다. R14 두 모드는 공식 NVFP4 본체와 자동 발췌를 썼습니다. 모델 형식, 초안기, 채팅 템플릿의 차이가 모두 반영된 결과입니다.

[Pyroclast 0.6.4](https://github.com/AlienTekOrigin/Pyroclast/tree/7c87ef60536dbb40c87decc69b3fa137e7b7f562) used [Meta’s official Q4_K GGUF model and draft](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) with FP16 KV. Both R14 modes used the official NVFP4 model with automatic excerpts. The results reflect differences in model format, draft model and chat template across complete systems.

### 240K 정확도 / Accuracy at 240K

**240K 원장 49문항**에서 발췌를 끈 R13 Dense는 32개, Pyroclast는 33개를 맞혔습니다. 발췌를 켠 R13 Dense와 R14 두 모드는 **49개 모두** 맞혔습니다.

On the **240K ledger**, R13 Dense without excerpts answered 32 questions correctly and Pyroclast answered 33. R13 Dense with excerpts and both R14 modes answered **all 49** correctly.

| 구성<br>Configuration | 행 복사<br>Copy row | 수치 판단<br>Compare values | 240K 원장<br>240K ledger | 240K 합계<br>240K total | 전체 시험<br>All tests |
|---|---:|---:|---:|---:|---:|
| R13 순수 Dense<br>R13 Dense, no excerpts | 18/31 | 14/18 | **32/49 (65.31%)** | 37/54 | 88/105 |
| Pyroclast Q4_K | 19/31 | 14/18 | **33/49 (67.35%)** | 38/54 | 89/105 |
| R13 Dense + 발췌<br>R13 Dense + excerpts | 31/31 | 18/18 | **49/49 (100%)** | 54/54 | 105/105 |
| R14 Dense + 발췌<br>R14 Dense + excerpts | 31/31 | 18/18 | **49/49 (100%)** | 54/54 | 105/105 |
| R14 DoSA + 발췌<br>R14 DoSA + excerpts | 31/31 | 18/18 | **49/49 (100%)** | 54/54 | 105/105 |

원장은 지정한 행을 복사하거나 여러 행의 수치를 비교하는 시험입니다. 운송 기록에서는 떨어진 사건을 연결해 최신 수정값을 찾습니다. 다섯 구성 모두 운송 5문항을 맞혔습니다. **240K 합계는 원장 49문항과 운송 5문항을 더한 54문항**입니다. 전체 105문항에는 64K와 128K 과제도 포함됩니다.

Ledger questions ask the model to copy a row or compare numbers across rows. Shipping questions ask it to trace separate events and find the latest correction. All five configurations passed all five shipping questions. **The 240K total covers 49 ledger and 5 shipping questions.** The full 105-question set also includes 64K and 128K tasks.

R13 순수 Dense와 Pyroclast가 함께 맞힌 원장 문항은 26개입니다. R13만 6개, Pyroclast만 7개를 더 맞혔고 둘 다 놓친 문항은 10개입니다. Pyroclast의 미통과 16건 중 15건은 오답, 1건은 출력 한도 초과였습니다.

R13 Dense without excerpts and Pyroclast both passed 26 ledger questions. Only R13 passed 6, only Pyroclast passed 7, and both missed 10. Of Pyroclast’s 16 misses, 15 were wrong answers and one hit the output limit.

온도 0에서 정상 종료한 최종 답이 앞뒤 공백을 빼고 정답과 일치할 때만 통과로 채점했습니다. 이 결과는 합성 문서 시험에 한정됩니다.

At temperature 0, a pass required normal completion and an exact match to the reference after trimming outer whitespace. These scores apply only to this synthetic document test.

### 240K 원장의 첫 답변과 후속 질문 / First answer and follow-ups on the 240K ledger

| 240K 원장<br>240K ledger | Pyroclast Q4_K | R14 Dense + 발췌<br>R14 Dense + excerpts | R14 DoSA + 발췌<br>R14 DoSA + excerpts |
|---|---:|---:|---:|
| 첫 답변 본문<br>First visible answer | 364.95 s | 238.69 s | 192.32 s |
| 후속 디코드 (tok/s)<br>Follow-up decode (tok/s) | 111.66 | 127.16 | 182.18 |
| 후속 응답 완료 (평균)<br>Mean follow-up time | 1.38 s | 1.49 s | 1.23 s |

Pyroclast 대비 R14 DoSA의 240K 프리필 처리량은 **88.0%**, 후속 디코드 처리량은 **63.2%** 높았습니다. 첫 답변 대기 시간은 172.63초(47.3%) 줄었습니다. 후속 요청의 평균 완료 시간은 Pyroclast보다 R14 Dense가 8.1% 길었고 R14 DoSA는 10.8% 짧았습니다.

Compared with Pyroclast at 240K, R14 DoSA delivered **88.0% higher prefill throughput** and **63.2% faster follow-up decoding**. The first answer appeared 172.63 seconds sooner (47.3%). Follow-ups took 8.1% longer on average with R14 Dense and 10.8% less time with R14 DoSA.

첫 답변은 모델 준비 후 별도로 보낸 스트리밍 요청에서 실제 답변 본문이 처음 보일 때까지의 시간입니다. 후속 질문 37건은 같은 원장을 재사용했습니다. 디코드 속도에는 추론 토큰도 포함하며, 완료 시간은 요청부터 응답 끝까지의 평균입니다.

We measured time to the first visible answer text in a separate streaming request after model load. The 37 follow-ups reused the same ledger. Decode throughput includes reasoning tokens. Completion time is the mean from sending a request to receiving the end of the response.

### Meta 공식 ROCm 패키지와 비교 / Comparison with Meta’s official ROCm package

한국어 요청 9건에서 온도 0 디코드 중앙값은 R14 기본 모드가 **111.22 tok/s**로 Meta 공식 패키지의 **3.83배**였습니다. 영어에서는 같은 조건에서 Pyroclast가 133.10 tok/s로 가장 빨랐습니다.

Across nine Korean prompts at temperature 0, the default R14 mode reached a median **111.22 tok/s**, **3.83×** the official package’s decode speed. Pyroclast led in English at 133.10 tok/s under the same conditions.

| 항목 (tok/s)<br>Workload (tok/s) | Meta RC8 | Pyroclast | R14 Dense + 발췌<br>R14 Dense + excerpts | R14 DoSA + 발췌<br>R14 DoSA + excerpts | Dense / RC8 |
|---|---:|---:|---:|---:|---:|
| 한국어 디코드 · 온도 0<br>Korean decode · T = 0 | 29.02 | 108.20 | 111.22 | 111.23 | 3.83× |
| 영어 디코드 · 온도 0<br>English decode · T = 0 | 34.12 | 133.10 | 128.71 | 128.66 | 3.77× |
| 한국어 디코드 · 온도 1<br>Korean decode · T = 1 | 27.88 | 94.10 | 110.76 | 110.64 | 3.97× |
| 영어 디코드 · 온도 1<br>English decode · T = 1 | 31.35 | 130.70 | 122.00 | 122.98 | 3.89× |
| 1K 프리필<br>1K prefill | 905.80 | 1,274.50 | 1,592.52 | 1,457.40 | 1.76× |
| 8K 프리필<br>8K prefill | 856.98 | 1,337.60 | 1,667.96 | 1,514.85 | 1.95× |
| 32K 프리필<br>32K prefill | 메모리 부족<br>Out of memory | 1,227.40 | 1,568.63 | 1,430.13 | — |

[Meta RC8](https://github.com/meta-models/muse-inference/releases/tag/v0.1.0rc8)은 공식 ROCm 패키지와 `native-int4` 본체, 한 번에 7토큰을 제안하는 DFlash-2를 썼습니다. R14는 공식 NVFP4 본체와 DFlash-2 또는 한국어 EAGLE-3 v6를 썼습니다. 초안기와 토큰 집계 방식도 속도에 영향을 줍니다.

[Meta RC8](https://github.com/meta-models/muse-inference/releases/tag/v0.1.0rc8) used the official ROCm package with `native-int4` weights and a DFlash-2 draft proposing seven tokens at a time. R14 paired the official NVFP4 model with DFlash-2 or Korean EAGLE-3 v6. Draft selection and token accounting also affect throughput.

총 43건을 한 번에 한 건씩 보냈습니다. 디코드는 언어·온도별 9건의 중앙값입니다. 프리필은 길이별 한 번씩 측정했고 1K·8K는 각각 149·151토큰을 재사용했습니다. 32K를 처리한 구성은 입력 전체를 새로 읽었습니다. 별도 스트리밍 4건도 포함했습니다.

The 43 requests ran one at a time. Decode results are medians of nine runs per language and temperature. We measured prefill once per length, reusing 149 prefix tokens at 1K and 151 at 8K. Successful 32K runs read the full input from scratch. The set included four separate streaming requests.

### 전체 105문항과 발췌 효과 / All 105 questions and the effect of excerpts

R14 두 모드는 **105/105(100%)**, Pyroclast는 **89/105(84.76%)**였습니다. 정답률 차이 **15.24%p**는 모두 240K 원장 16문항에서 나왔습니다.

Both R14 modes scored **105/105 (100%)**. Pyroclast scored **89/105 (84.76%)**. All **15.24 percentage points** of the gap came from 16 questions on the 240K ledger.

| 문서와 과제<br>Document and task | Meta RC8¹ | Pyroclast | R14 Dense + 발췌<br>R14 Dense + excerpts | R14 DoSA + 발췌<br>R14 DoSA + excerpts |
|---|---:|---:|---:|---:|
| 64K 원장<br>64K ledger | 12/12 | 12/12 | 12/12 | 12/12 |
| 64K 정비<br>64K maintenance | — | 16/16 | 16/16 | 16/16 |
| 128K 원장<br>128K ledger | — | 13/13 | 13/13 | 13/13 |
| 240K 원장<br>240K ledger | — | 33/49 | 49/49 | 49/49 |
| 운송<br>Shipping | — | 15/15 | 15/15 | 15/15 |
| **105문항 전체**<br>**All 105 questions** | 12건만 측정<br>12 tested | **89/105** | **105/105** | **105/105** |

¹ Meta RC8은 KV 공간을 미리 확보한 64K 원장 12문항만 채점했습니다. **네 구성 모두 공통 12문항을 맞혔습니다.** 나머지 93문항은 미측정으로 처리했습니다.

¹ Meta RC8 ran only the 12 questions on the 64K ledger with preallocated KV space. **All four configurations scored 12/12 on this shared subset.** The other 93 questions were untested for RC8.

원장 74문항은 행 복사와 수치 비교, 정비 16문항은 한국어·영어 메모에서 확인 번호 찾기, 운송 15문항은 여러 기록에서 최신 수정값 찾기입니다. R14는 105건 중 91건에 발췌문을 추가했습니다. 두 모드의 최종 답은 105건 모두 같았고 내부 추론까지 일치한 응답은 23건이었습니다.

The suite covers 74 ledger questions on copying rows and comparing numbers, 16 searches for confirmation numbers in Korean and English maintenance notes, and 15 checks for the latest shipping corrections. R14 added excerpts to 91 of 105 requests. Both modes gave identical final answers on all 105, while 23 responses also matched in their reasoning.

**발췌만 바꾼 R13 대조 시험**에서 전체 점수는 **88/105 → 105/105**, 240K 원장은 **32/49 → 49/49**로 올랐습니다. 질문 순서를 바꾼 별도 시험에서는 128K에서도 오답이 나왔습니다. 다른 문서나 일반 추론에서 같은 정확도를 보장하지 않습니다.

**Turning on excerpts alone in R13** raised the full score from **88/105 to 105/105** and the 240K ledger score from **32/49 to 49/49**. A separate run with reordered questions produced errors even at 128K. Results may differ on other documents or general reasoning tasks.

<details>
<summary>64K·128K·240K 원장 처리량과 응답 시간 / Ledger throughput and latency at 64K, 128K and 240K</summary>

| 원장 처리 단계<br>Ledger workload | Meta RC8¹ | Pyroclast | R14 Dense + 발췌<br>R14 Dense + excerpts | R14 DoSA + 발췌<br>R14 DoSA + excerpts |
|---|---:|---:|---:|---:|
| 64K 프리필 (tok/s)<br>64K prefill (tok/s) | 524.70 | 1,091.50 | 1,468.36 | 1,385.15 |
| 64K 후속 디코드 (tok/s)<br>64K follow-up decode (tok/s) | 43.71 | 175.31 | 177.24 | 194.08 |
| 64K 후속 응답 완료 (ms)<br>64K follow-up completion (ms) | 2,703.50 | 858.73 | 839.53 | 816.57 |
| 128K 프리필 (tok/s)<br>128K prefill (tok/s) | — | 892.30 | 1,271.68 | 1,334.99 |
| 128K 후속 디코드 (tok/s)<br>128K follow-up decode (tok/s) | — | 150.04 | 145.80 | 176.89 |
| 128K 후속 응답 완료 (ms)<br>128K follow-up completion (ms) | — | 1,024.15 | 1,068.79 | 936.10 |
| 240K 프리필 (tok/s)<br>240K prefill (tok/s) | — | 674.20 | 1,030.98 | 1,267.44 |
| 240K 후속 디코드 (tok/s)<br>240K follow-up decode (tok/s) | — | 111.66 | 127.16 | 182.18 |
| 240K 후속 응답 완료 (ms)<br>240K follow-up completion (ms) | — | 1,379.70 | 1,491.08 | 1,230.10 |

240K에서 R14 Dense의 프리필 처리량은 Pyroclast보다 52.9% 높았습니다. 프리필은 모델 준비 후 원장 본문을 처음 읽는 속도입니다. 후속 디코드는 같은 원장을 재사용한 64K 11건, 128K 13건, 240K 37건에서 추론을 포함한 생성 토큰 합을 디코드 시간 합으로 나눴습니다. Pyroclast는 첫 생성 토큰을 제외합니다. 완료 시간은 클라이언트가 전체 응답을 받기까지 걸린 평균입니다.

At 240K, R14 Dense prefill throughput exceeded Pyroclast’s by 52.9%. Prefill measures the initial ledger read after model load. For follow-ups, we divided total generated tokens, including reasoning, by total decode time across 11 requests at 64K, 13 at 128K and 37 at 240K. Pyroclast excludes the first generated token. Completion time is the mean client wait for the full response.

</details>

<details>
<summary>첫 텍스트와 실제 답변이 보이기까지 / Time to first text and first visible answer</summary>

| 문서<br>Document | 스트리밍 경과 시간 (초)<br>Streaming time (s) | Pyroclast | R14 Dense + 발췌<br>R14 Dense + excerpts | R14 DoSA + 발췌<br>R14 DoSA + excerpts |
|---|---|---:|---:|---:|
| 64K | 첫 텍스트 (추론 포함)<br>First text incl. reasoning | 59.78 | 44.98 | 47.59 |
| 64K | 첫 답변 본문<br>First visible answer | 60.21 | 45.31 | 47.98 |
| 240K | 첫 텍스트 (추론 포함)<br>First text incl. reasoning | 364.15 | 237.79 | 191.60 |
| 240K | 첫 답변 본문<br>First visible answer | 364.95 | 238.69 | 192.32 |

원장 첫 질문을 길이와 모드별로 새 서버에서 한 번씩 스트리밍했습니다. 서버 시작 시간과 빈 시작 이벤트를 제외하고 첫 텍스트와 실제 답변 본문이 시작된 시점을 각각 기록했습니다.

For each length and mode, we streamed the first ledger question once on a fresh server. We excluded startup time and empty initial events, timing the first text and the first visible answer separately.

</details>

<details>
<summary>Meta RC8이 32K에서 멈췄는데 64K를 측정한 방법 / How RC8 ran at 64K after running out of memory at 32K</summary>

입력과 출력을 합쳐 262,144토큰으로 설정한 RC8은 42건 처리 후 마지막 32K 요청에서 KV를 확장하다 메모리가 부족해졌습니다. 별도로 시도한 64K 입력도 같은 이유로 HTTP 429를 반환했습니다.

With the combined context set to 262,144 tokens, RC8 completed 42 requests, then ran out of memory expanding the KV cache on the last 32K request. A separate 64K attempt returned HTTP 429 for the same reason.

RC8은 전역 13층에 [Q4_1 KV](https://github.com/pytorch/executorch/blob/1ed82c696d58d829bb9761f6a80b3b8a7b063504/examples/models/muse-glimmer/runtime/backend_factory.cpp#L219-L238), 나머지 39층에 FP16을 썼습니다. 같은 패키지와 가중치로 컨텍스트를 66,560토큰으로 바꾸고 테스트 실행기에서 [공식 워커의 사전 할당 옵션](https://github.com/pytorch/executorch/blob/1ed82c696d58d829bb9761f6a80b3b8a7b063504/examples/models/muse-glimmer/runtime/runners/muse_glimmer_batching_worker.cpp#L17-L24) `--offgraph_initial_capacity=66560`을 전달했습니다. 추가 양자화나 RAM 오프로딩 없이 확인한 최대 본문은 **64K(65,536토큰)**였고 첫 토큰까지 125.07초 걸렸습니다. RC8은 128K 이상을 시험하지 않아 이 카드의 절대 한도는 확인하지 않았습니다.

RC8 used [Q4_1 KV](https://github.com/pytorch/executorch/blob/1ed82c696d58d829bb9761f6a80b3b8a7b063504/examples/models/muse-glimmer/runtime/backend_factory.cpp#L219-L238) for 13 global layers and FP16 for the other 39. Keeping the same package and weights, we set the context to 66,560 tokens and passed `--offgraph_initial_capacity=66560` to the [official worker](https://github.com/pytorch/executorch/blob/1ed82c696d58d829bb9761f6a80b3b8a7b063504/examples/models/muse-glimmer/runtime/runners/muse_glimmer_batching_worker.cpp#L17-L24) through our test runner. The longest document we verified without extra quantization or RAM offload was **64K (65,536 tokens)**. The first token took 125.07 seconds. We did not test RC8 at 128K or above, so its absolute limit on this GPU remains unknown.

R14와 Pyroclast는 같은 GPU에서 262,144토큰을 확보하고 최대 240K(245,760토큰) 본문을 처리했습니다. R14의 장문 정확도와 원장 처리량은 시작 여유분이 1,536MiB일 때, 표준 43건과 64K·240K 첫 답변 스트리밍은 현재 설정인 1,500MiB일 때 측정했습니다. 추론 코드와 네이티브 모듈, 실제 컨텍스트 크기는 같았습니다.

R14 and Pyroclast allocated 262,144 tokens on the same GPU and processed documents up to 240K (245,760 tokens). R14 used a 1,536 MiB startup reserve for long-context accuracy and ledger throughput, and the current 1,500 MiB for the 43-request set and first-answer streams at 64K and 240K. Inference code, native modules and allocated context size were identical across the two settings.

</details>

## 한국어 EAGLE-3 v6 초안 모델 / Korean EAGLE-3 v6 draft model

추론과 도구 호출에는 **DFlash-2**를 씁니다. 한국어 답변을 작성할 때는 마지막 사용자 메시지의 한글 비율에 따라 **EAGLE-3 v6**를 선택할 수 있습니다. 답변에 영문이나 기호가 많아지면 DFlash-2로 돌아갈 수 있습니다. 초안 모델이 제안한 토큰은 본체가 검증하며 `muse-inference pull glimmer`가 두 초안 모델을 함께 받습니다.

The server uses **DFlash-2** for reasoning and tool calls. It can switch to **EAGLE-3 v6** for Korean answers based on the proportion of Hangul in the last user message. It can switch back to DFlash-2 as English text or symbols become more frequent. The main model verifies draft tokens. `muse-inference pull glimmer` fetches both drafts.

RX 7900 XTX 한 장에서 v1부터 v6까지 데이터 준비, 학습, 평가, 변환에 약 25시간을 썼습니다. 본 학습 자료는 1,752만 토큰, 중복을 뺀 학습 대상은 약 1,192만 위치입니다. 반복과 단기 A/B 실험을 합쳐 5,591만 위치를 처리했고 학습과 중간 검증에는 약 10시간 58분이 걸렸습니다.

Preparing data, training, evaluating and converting v1 through v6 took about 25 hours on one RX 7900 XTX. The training set contained 17.52 million tokens and about 11.92 million unique target positions. Repeated passes and short A/B runs brought the total to 55.91 million positions. Training and interim validation took about 10 hours and 58 minutes.

## 이전 R10과 다른 엔진의 비교 / Earlier R10 comparisons with other engines

이전 RX 7900 XTX 실험의 43개 요청 결과입니다. 당시 Nefon과 Pyroclast는 40,960토큰으로 설정했습니다. 위의 새 Pyroclast 시험은 262,144토큰으로 실행해 조건이 다릅니다.

These 43 requests came from an earlier RX 7900 XTX benchmark. Nefon and Pyroclast used a 40,960-token context then. The newer Pyroclast tests above used 262,144 tokens.

| 항목 / Workload | r10 NVFP4 | Nefon Q4_K | Pyroclast Q4_K |
|:---|---:|---:|---:|
| 한국어 순수 산문 / Korean prose (temp 0 / temp 1.0) | **98.8 / 101.0** | 59.0 / 56.5 | 64.5 / 58.9 |
| 한국어 / Korean (temp 0) | **99.6** | 94.4 | 108.8 |
| 영문 / English (temp 0) | **108.6** | 116.1 | 138.4 |
| 한국어 / Korean (temp 1.0) | **93.6** | 88.9 | 98.5 |
| 영문 / English (temp 1.0) | **118.2** | 108.9 | 137.5 |
| 8K 프리필 / Prefill | **1,508** | 1,092 | 1,336 |
| 32K 프리필 / Prefill | **1,420** | 984 | 1,228 |

한국어 순수 산문은 온도 0과 1에서 각각 **98.8 / 101.0 tok/s**로 Nefon Q4_K 대비 최대 **1.8배**, Pyroclast Q4_K 대비 최대 **1.7배**였습니다. R10은 공식 NVFP4 모델 자동 변환과 한국어 하이브리드 추측 디코딩을, Nefon과 Pyroclast는 공식 Q4_K와 FP16 KV를 사용했습니다.

R10 reached **98.8 / 101.0 tok/s** on Korean prose at temperatures 0 and 1, up to **1.8×** Nefon Q4_K and **1.7×** Pyroclast Q4_K. R10 used the automatically converted official NVFP4 model and hybrid speculative decoding for Korean. Nefon and Pyroclast used official Q4_K weights and FP16 KV.
