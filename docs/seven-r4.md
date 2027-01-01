# r14.3(nvfp4) · Seven 배포 구성

## 설치 및 업그레이드 · Install or upgrade

Linux x86-64 · glibc 2.44+ · GLIBCXX_3.4.32 · RX 7900 XTX · ROCm 10.x (gfx1100 rocBLAS) · Python 3.11+ · Bash

가상환경을 활성화한 뒤 실행하세요. r8·r9 사용자도 같은 명령으로 업그레이드할 수 있습니다.
기존 NVFP4 모델은 검증 후 재사용하고 서버는 새 버전으로 다시 시작하세요.

Activate your virtual environment first. The same commands upgrade r8 or r9 and reuse verified NVFP4 weights.
Restart the server to load the new engine.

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

설치가 끝나면 `muse-inference serve`로 시작하세요. 장문용 DoSA를 선택하려면 `muse-inference serve --mode dosa`를 실행하세요. [첫 요청 예시](../README.md)

## 배포 구성

기본 배포 대상은 Linux x86-64, ROCm 10.x, gfx1100입니다. Python 패키지에는 사전 빌드한
네이티브 워커, HIP 커널, CPU 백엔드, 토크나이저, 그래프와 변환용 오프셋이 들어 있습니다.
모델 가중치는 포함하지 않습니다. PyPI의 다른 배포판과 구분하려면 설치 후
`muse-inference --version`에서 `r14.3(nvfp4)`를 확인하세요. pip 패키지 버전은 `0.1.0rc13+rocm10.0.rdna3.r14.3.nvfp4`입니다.

설치한 두 모드의 네이티브 파일을 확인할 때는 아래 SHA-256을 사용하세요.

| 모드 | 파일 | SHA-256 |
|---|---|---|
| Dense | `_native/libggml-hip.so` | `5d861708b80e163deb49e84864c944840e4e322a74e96553b2d353944ca2eb91` |
| Dense | `_native/muse_glimmer_batching_worker` | `f3b72af705ca96553d1db9a432ca50a6340d03c66e50f6ff140b33d1d2b2465b` |
| DoSA | `_native_dosa/libggml-hip.so` | `77e5ef109676628c5479143e07edf9b11fc5b1449033b6610972db4f14c50886` |
| DoSA | `_native_dosa/muse_glimmer_batching_worker` | `6f18da226aa024eeff5ca9693be011219c68fbc34da787da9693246434337ca3` |

r14는 R4의 모델 그래프와 변환 형식을 유지하므로 기존 `native-nvfp4-r4` 모델 디렉터리를 재사용합니다.
이전 엔진에서 만든 프리픽스 캐시는 새 네임스페이스로 분리합니다.

## 다운로드와 변환

[Meta 모델의 고정 리비전](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9)에서 다음 파일만 사용합니다.

| 입력 | 처리 | 결과 |
|---|---|---|
| cuda-nvfp4-text/aoti_cuda_blob.ptd | NVFP4 블록 재배열, Q/K 행 순서 변환, 임베딩 BF16 전개 | model.ptn |
| native-int4/dflash2.ptn | 손실 없이 BF16으로 압축 가능한 가중치 변환, 공유 임베딩과 출력 헤드 연결 | dflash2.ptn |
| native-int4/vision/vision.ptn | 원본 유지, CPU 실행 | vision/vision.ptn |

공식 저장소의 `native-int4/` 경로에서는 초안과 비전 보조 파일만 받습니다. 본체는 NVFP4 전용입니다.
`pull glimmer`가 다운로드와 변환을 자동으로 처리하며 `serve`에서는 변환을 반복하지 않습니다.

두 모델 변형 모두 [r14.3 GitHub Release](https://github.com/thanhlove23/muse-inference_7900xtx/releases/tag/r14.3-nvfp4)에서
`eagle3_v6_direct64k.bin`과 `language.bin`을 추가로 받습니다. 미러를 사용할 때는 `MUSE_R14_RELEASE_BASE_URL`에 두 파일이 있는 디렉터리의 URL을 지정하세요.
`--no-vision`은 비전 파일만 제외합니다. 두 보조 파일이 모델 옆에 있으면 `serve`가 EAGLE-3 v6와 W4a 한국어 하이브리드 경로를 활성화합니다.
둘 중 하나라도 없으면 DFlash-2를 사용합니다.

Meta 입력 약 21.66 GB와 변환 결과 약 21.29 GB 외에 두 보조 파일을 저장할 공간이 필요합니다. CUDA 프로그램을 실행하지 않습니다.
원본은 Hugging Face 캐시, 결과는 `${XDG_DATA_HOME:-~/.local/share}/muse-inference/native-nvfp4-r4/`에 둡니다.
각 결과의 SHA-256이 [목록](../models.yaml)과 일치해야 파일을 교체합니다. 실패하면 기존 모델 선택을 유지합니다.
실패 후 다시 실행하면 완료된 파일을 검증해 재사용합니다.
`muse-inference pull glimmer --remove`는 중단된 설치를 포함해 본체, 초안, 비전의 로컬 변환 결과와 두 보조 파일을 삭제합니다.
원본 Hugging Face 캐시와 다른 모델은 유지합니다.

서로 다른 AMD GPU가 여러 개 보이면 `ROCR_VISIBLE_DEVICES`로 gfx1100 GPU만 선택한 뒤 서버를 시작하세요.
시작할 때 Linux DRM에서 VRAM을 읽지 못하거나 모델을 올릴 수 있는 AMD GPU가 여러 장이면 자동 선택을 중단합니다. 이 경우 장치와 여유 메모리를 확인한 뒤 컨텍스트를 직접 지정하세요.

## 실행 설정

모델 ID는 `glimmer_1_5`, 컨텍스트 상한은 262,144토큰, 동시 세션 1개, 프리픽스 캐시 2개입니다.
전역 13층은 NVFP4 KV, 로컬 39층과 DFlash2 초안 5층은 FP16 KV를 사용합니다. 설정의 `fp16`은 기본 저장 형식이며
전역층에는 전용 커널이 적용됩니다. 트리 온도 1.8, 자식 상한 8, 깊이 15입니다.

### 모드 선택

`muse-inference serve`로 시작하면 Dense와 자동 발췌를 사용합니다.
`muse-inference serve --mode dosa`로 장문용 희소 경로를 선택할 수 있습니다. 모드를 바꿀 때 서버를 다시 시작하세요.

- **dense**는 전역 13층이 프리필과 생성 중 보이는 KV를 모두 읽습니다. R7과 편집 KV 패치, 반복 강제 종료 기능은 꺼집니다.
- **dosa**는 전역 문맥이 32,768행을 넘으면 장문 본문에 DoSA 페이지 선택을 적용하고 생성 검증에 R7을 사용합니다.
  단일 텍스트 요청의 새 입력이 2~8,192토큰이면 해당 프리필에서 전역 13층이 인과 마스크가 허용한 KV를 전부 읽습니다.
  긴 본문의 마지막 조각, 이미지, 단일 토큰, 생성 검증에는 이 후속 입력 규칙을 적용하지 않습니다.
  이전 프리필에서 건너뛴 정보는 후속 전체 읽기로 복구되지 않을 수 있습니다.
  편집 KV 패치와 반복 중단 기능이 켜져 있어 같은 길이의 문서 수정이나 반복이 많은 출력에서는 기본 모드를 권장합니다.

두 모드 모두 NVFP4 직접 연산과 자동 발췌를 사용합니다. 모드별 워커와 HIP 라이브러리를 함께 선택하고 KV 식별자를 분리합니다.
Dense로 돌아오려면 서버를 종료한 뒤 옵션 없이 `muse-inference serve`를 실행하세요.

### 영어 추론과 초안 모델

R14.3에서 Dense와 DoSA가 자동으로 추가하는 지시는 `Think in English.` 한 문장입니다. 답변의 언어나 길이를 지정하지 않습니다.
첫 시스템 또는 개발자 메시지에 같은 지시가 있으면 중복 추가하지 않습니다. 이 지시로 실제 추론 언어나 속도가 보장되지는 않습니다.
기존 프롬프트를 그대로 쓰려면 `MUSE_EN_THINK_PROMPT=0 muse-inference serve`로 시작하세요.
DoSA에서도 `MUSE_EN_THINK_PROMPT=0 muse-inference serve --mode dosa`로 끌 수 있습니다. `reasoning_effort` 설정은 그대로 적용됩니다.

한국어 초안 모델은 마지막 사용자 메시지에서 분류 대상 토큰 중 한글 토큰이 15% 이상일 때 최종 답변에 사용할 수 있습니다.
시스템에 넣은 영어 지시는 이 비율에 포함되지 않습니다. 영어 문서와 짧은 한국어 질문을 한 메시지로 보내면 문서도 집계됩니다.
이미지 요청은 한국어 초안 모델을 사용하지 않습니다.

### 자동 발췌

**R14.3**에서 Dense와 DoSA는 현재 요청의 `messages`에 있는 문서를 CPU로 검색합니다.
예를 들어 처음 붙여 넣은 표에는 서울 배송일이 3월 4일이고, 나중에 읽은 파일에는 9월 18일이라고 가정합니다.

| 질문 또는 요청 상태 | 동작 |
|---|---|
| “처음 붙여 넣은 표에서 서울 배송일은?” | 사용자 원문의 3월 4일을 `[원문 발췌]`로 표시합니다. |
| “아까 읽은 배송표.txt에서 서울 배송일은?” | 9월 18일을 경로와 줄 번호가 있는 별도 도구 결과로 인용합니다. |
| “서울 배송일은?”에 두 출처가 모두 일치 | 출처가 불명확해 발췌를 생략합니다. |
| 파일 이름, 요약, 세션 ID만 남아 있는 경우 | 파일을 다시 열거나 색인에서 원문을 복원하지 않습니다. |
| 미완료 호출, 짝이 맞지 않는 결과, 미디어, 강제 도구 호출, 구조화된 응답 요청 | 원래 입력을 유지합니다. |

**Pi에서 대화 재개** · 엔진을 재시작한 뒤에도 `/resume`으로 열어 원문이 포함된 기록을 다시 보내면 검색할 수 있습니다.
Pi·OMP의 `read`, OpenCode의 줄 번호가 있는 `read`, Hermes의 JSON 형식 `read_file`을 지원합니다.
호출 ID와 결과가 일치해야 하며, 시스템 지시나 이전 답변, 명령 출력, 쓰기·편집 결과는 인용하지 않습니다.
읽기 실패 표시나 출처 표식을 위조할 수 있는 내용이 있으면 생략합니다. 확인할 수 있는 내용은 앱이 보낸 범위로 한정됩니다.
같은 경로를 처음부터 다시 읽으면 최신 결과로 바꾸고, 중간부터 읽으면 이전 결과 중 그 위치 앞의 내용만 유지합니다.
경로를 확인할 수 있는 쓰기나 편집 뒤에는 새 읽기가 필요합니다. 외부에서 바뀐 파일은 서버가 감지하지 못합니다.

**검색 기준** · 질문 앞의 문맥이 8,192토큰 미만이면 발췌하지 않습니다.
8,192~32,768토큰에서는 정확한 식별자나 여러 단어가 한 행에 함께 나오는 뚜렷한 근거가 필요합니다.
긴 문서의 일반 텍스트는 기존 CPU 어휘 검색기(BM25·MMR)로 후보를 찾습니다. 원문 프리필이나 KV를 PHOTON으로 압축하지 않습니다. 이름과 `id=42` 같은 식별자는 문서에서 직접 찾고,
주문번호를 물으면 번호의 앞쪽 0까지 대조합니다. 금액이 같거나 공통 항목만 겹치는 다른 지역의 행은 제외합니다.
승인 상태나 소재지 등을 물을 때 담당자나 팀으로 연결된 행이 한 곳으로 확정되면 한 단계만 따라갑니다.
같은 통화나 상태를 쓰는 다른 주문은 연결하지 않습니다. 명확한 정정 행을 우선합니다.
일반 질문에서는 한 문서에서 최대 3개 행 또는 레코드, 각각 48토큰까지 인용합니다.

**비교 질문** · “기존.txt의 서울 보관료와 수정.txt의 부산 보관료는 각각 얼마야?”처럼 출처와 항목을 지정합니다.
두세 자료를 비교할 때는 자료마다 근거를 찾습니다. “처음 붙여 넣은 표와 수정.txt의 서울 보관료를 비교해 줘”처럼
파일과 사용자 자료를 함께 지목해도 파일 내용은 도구 메시지에 남습니다. 사용자 자료는 별도의 번호로 구분합니다.
한쪽 근거가 없거나 파일 이름이 모호하거나 전체가 256토큰 한도를 넘으면 비교 발췌를 통째로 생략합니다.
긴 표를 붙인 메시지 끝에서 파일을 지목하면 도구 결과와 표의 역할을 유지하기 위해 발췌를 생략합니다.
표를 보낸 뒤 다음 메시지에서 파일과의 비교를 요청하면 두 출처를 함께 인용할 수 있습니다.
한 파일 안에서는 “서울과 부산 보관료는 각각 얼마야?”처럼 두 대상이 공유하는 항목을 물을 수 있습니다.

**CSV와 JSON** · CSV 헤더와 여러 줄에 걸친 인용 필드를 보존합니다. 임의의 중간 줄부터 읽은 CSV는 레코드 시작을 확인할 수 없어 생략합니다.
JSON 객체, 객체 배열, 한 줄에 한 객체가 있는 JSONL을 원문 그대로 인용합니다. 잘린 레코드나 너무 긴 레코드는 나눠 붙이지 않습니다.
메시지 전체가 유효한 표나 JSON이면 마지막 행에 물음표가 있어도 자료로 유지합니다.
질문, 요청문, 검색어 모두 사용할 수 있습니다. 예를 들어 “서울 운송코드”만으로도 근거가 충분하면 발췌합니다.

**캐시와 토큰 재생** · 세션과 문서 내용에 따라 토큰 ID, 위치, 길이, 레코드 경계를 재사용합니다. 템플릿마다 최대 32개 항목과 32MiB의 예산을 적용합니다.
발췌는 현재 요청에만 넣습니다. 다음 턴에는 발췌 직전까지의 깨끗한 KV만 재사용합니다. 질문과 답변의 KV에도 발췌의 영향이 남기 때문에 그 뒷부분은 다시 계산합니다. 세션에서 발췌를 쓴 답변의 생성 토큰은 재삽입하지 않습니다. 다음 요청에 클라이언트가 보낸 대화로 해당 턴을 다시 구성하며 이전 일반 답변의 토큰은 유지합니다.
원문 파일과 클라이언트가 다시 보낸 답변은 대화에 남습니다. 답변에 이미 인용된 내용도 다음 대화에 영향을 줄 수 있습니다.
발췌부터 질문과 템플릿 끝까지 256토큰을 넘거나 답변 생성 예산이 부족해지면 원래 입력을 유지합니다.
발췌는 모델 입력 토큰 수에, CPU 검색 시간은 요청 시간에 포함됩니다. 발췌가 정답을 보장하지는 않습니다.
네이티브 어휘 검색은 Nefon의 MIT 라이선스 구현을 사용하며 저작권 고지는 패키지의 `THIRD_PARTY_NOTICES`에 있습니다.

**Automatic excerpts in R14.3** · Both modes search the current request. To resume a conversation, include the original text or a completed, ID-matched file read in `messages`.
Pi and OMP plain-text reads, OpenCode numbered reads and Hermes `read_file` JSON results are supported.
Name the file or specify the pasted table when the sources disagree. File excerpts stay in a separate tool message with the path and line numbers.
A filename, session ID or summary alone cannot restore omitted data. Writes and edits invalidate matching reads. The server cannot observe external changes.
Unfinished calls, mismatched results, media, forced tools and structured responses disable extraction.

Below 8,192 prefix tokens, extraction is off. Through 32,768 tokens, the match must be strong. The server prioritizes rare literal identifiers and follows at most one unambiguous link.
Numeric order IDs must match their key fields, including leading zeros. A shared currency or status does not link orders.
A complete CSV or JSON message stays intact. Requests can be questions, commands, or keywords.
A single-source lookup quotes at most three complete rows or records of up to 48 tokens each, including any CSV header. It preserves multiline CSV fields and JSON object boundaries.
For comparisons, name two or three sources and the fields to compare. Pasted passages keep their labels and file data stays in tool messages.
If a source is ambiguous, a match is missing or the combined evidence exceeds the budget, the whole comparison is skipped.
To compare a long paste with a file, ask in a subsequent message. A file request at the end of the paste skips extraction to preserve message roles.

An index cache scoped by session and content uses a budget of 32 entries and 32 MiB per template. The requested output allowance is preserved.
Excerpts are request-local. KV reuse stops before the temporary excerpt because subsequent keys and values also depend on it. The server recomputes that suffix from the conversation. The CPU lexical ranker does not compress prefill or KV. Named sessions replay augmented turns from the messages supplied by the client. Exact token replay remains available for other turns.
The original material and any answer the client sends back remain part of the conversation.
The query may be a question, an instruction or keywords. Later retrieval omits recognized questions and commands at the end of an earlier pasted document. Valid CSV and JSON records remain intact.
The excerpt, question and remaining template must fit in 256 tokens. Excerpts count toward the prompt length and do not guarantee a correct answer.

일반 접두 캐시와 2,048토큰 슬라이딩 윈도는 유지합니다. Dense에서는 반복 중단 기능이 꺼져 있습니다. 모델이 반복을 계속할 수 있으니 요청에 출력 한도를 지정하세요.
샘플링과 NVFP4 양자화 설정은 유지합니다. 모델의 모든 정답이나 FP16 KV와의 출력 일치를 보장하지 않습니다.

r14는 가중치와 KV의 비트 수를 유지합니다. NVFP4 블록을 읽은 뒤 필요한 타일을 레지스터에서
FP16으로 풀고 FP32로 누적합니다. 같은 키와 마스크를 여러 쿼리가 재사용합니다.
한국어 산문을 처리할 때 EAGLE-3 가중치와 버퍼를 추가로 올립니다.
이때 필요한 공간을 남기기 위해 DFlash2의 Q4_K 행렬을 별도로 복제하지 않습니다.
GPU의 여유 공간과 입력에 따라 속도는 달라집니다.

요청에 지정하지 않으면 샘플링은 temperature 1.0, top_p 0.95, top_k 64입니다.
### 컨텍스트와 VRAM

두 모드 모두 서버를 시작할 때 한 번만 용량을 정합니다. 모델과 초안, 그래프, 임시 버퍼를 포함한 RX 7900 XTX 측정값으로
기본 예산 21,504MiB에 행당 4,096바이트를 더하고, 1,500MiB를 별도로 남깁니다. 행당 예산에는 KV 이외의 비용도 포함됩니다.
토큰 수는 256개 단위로 내리며 기본 자동 범위는 4,096~262,144입니다. 여유 VRAM이 23,020MiB 미만이면 기본 실행을 중단합니다.

| 시작 직전 여유 VRAM | 기본 자동 컨텍스트 |
|---:|---:|
| 23,260MiB | 65,536 |
| 23,516MiB | 131,072 |
| 23,552MiB | 140,288 |
| 23,772MiB | 196,608 |
| 24,027MiB | 261,888 |
| 24,028MiB 이상 | 262,144 |

시작 구간에서는 여유가 1MiB 늘어날 때마다 256토큰씩 더 할당할 수 있습니다. 모델 로드 직후 여유 VRAM이 1,500MiB 미만이거나 확인할 수 없으면 요청을 받기 전에 시작을 중단합니다.

입력과 출력이 이 한도를 공유합니다. 실행 후 `/v1/models`의 `context_length` 또는 시작 로그를 확인하세요.
각 모드와 컨텍스트 크기별로 KV 캐시를 분리합니다. `muse-inference serve --context 32768`처럼 직접 지정하면
자동 계산을 건너뜁니다. 이때도 상한은 262,144입니다. 시작 후 다른 앱이 VRAM을 추가로 쓰면 여유 공간이 부족해질 수 있습니다.

### 스트리밍과 도구 호출

[공식 v0.1.0rc8](https://github.com/meta-models/muse-inference/releases/tag/v0.1.0rc8)에서
[ExecuTorch 서빙 코드](https://github.com/pytorch/executorch/tree/1ed82c696d58d829bb9761f6a80b3b8a7b063504/examples/models/muse-glimmer/serving)의
도구 호출 중단 처리를 선별 적용했습니다. 네이티브 워커와 HIP 커널은 Seven을 유지합니다.
토큰 한도 또는 요청한 중단 문자열로 다음 호출이 불완전하면 앞의 완성된 호출까지 함께 보류하고 잘린 호출을 다음 대화에 재사용하지 않습니다.
스트리밍과 일반 응답에 같은 규칙이 적용됩니다. 워커가 종료 토큰을 ID로 소비할 때 평문 `<|eot|>`와 `<|end_of_text|>`는 보존됩니다.
사용자가 `stop`으로 직접 지정한 문자열은 그대로 적용합니다.

잘린 호출 감지와 인자 스키마 검사는 별개입니다. 이 배포판은 기존 인자 이름 보정과 완화 검사를 유지합니다.
유효하지 않은 인자를 오류로 받으려면 wheel 실행 시 `MUSE_STRICT_TOOL_SCHEMA=1 muse-inference serve`를 사용하세요.
도구를 실행하는 클라이언트에서도 인자와 권한을 확인하세요.

## 패키지 검증

`python3 -m pip wheel --no-deps .`은 `packaging/seven-gfx1100.zip`과 `packaging/seven-dosa-gfx1100.zip`의 해시를 검사하고
워커와 라이브러리를 휠에 넣습니다. Linux 빌드 환경에는 binutils와 ldd가 필요합니다.
엔진 개발자가 검증된 네이티브 실행판을 교체할 때는 patchelf를 설치하고
`python3 packaging/pack_seven.py /path/to/tested/_native --dosa /path/to/tested/_native_dosa`를 실행한 뒤 출력한 SHA-256을
setup.py에 반영합니다. 두 워커와 HIP 라이브러리의 해시, KV 식별자, 배포 검사 항목도 갱신하고 새 휠에서 두 모드의 추론을 검증합니다. 이 도구는 빌드된 바이너리를 재포장합니다.
기존 ExecuTorch 소스 빌드만으로 Seven r14 전용 커널을 생성할 수 없습니다.
