# r14.1(nvfp4) · Seven 배포 구성

## 설치 및 업그레이드 · Install or upgrade

Linux x86-64 · glibc 2.44+ · GLIBCXX_3.4.32 · RX 7900 XTX · ROCm 10.x (gfx1100 rocBLAS) · Python 3.11+ · Bash

가상환경을 활성화한 뒤 실행하세요. r8·r9 사용자도 같은 명령으로 업그레이드할 수 있습니다.
기존 NVFP4 모델은 검증 후 재사용하고 서버는 새 버전으로 다시 시작하세요.

Activate your virtual environment first. The same commands upgrade r8 or r9 and reuse verified NVFP4 weights.
Restart the server to load the new engine.

```bash
base=https://github.com/thanhlove23/muse-inference_7900xtx/releases/download/r14.1-nvfp4
wheel=muse_inference-0.1.0rc13+rocm10.0.rdna3.r14.1.nvfp4-py3-none-linux_x86_64.whl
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
`muse-inference --version`에서 `r14.1(nvfp4)`를 확인하세요. pip 패키지 버전은 `0.1.0rc13+rocm10.0.rdna3.r14.1.nvfp4`입니다.

설치한 두 모드의 네이티브 파일을 확인할 때는 아래 SHA-256을 사용하세요.

| 모드 | 파일 | SHA-256 |
|---|---|---|
| Dense | `_native/libggml-hip.so` | `5d861708b80e163deb49e84864c944840e4e322a74e96553b2d353944ca2eb91` |
| Dense | `_native/muse_glimmer_batching_worker` | `be48d4c224c8263e847aa2d6790b94fa29a5a4004e6ba267acc38ebba316e576` |
| DoSA | `_native_dosa/libggml-hip.so` | `77e5ef109676628c5479143e07edf9b11fc5b1449033b6610972db4f14c50886` |
| DoSA | `_native_dosa/muse_glimmer_batching_worker` | `3ddf18d2dfc7a39cdaddda384d83ad62d29b167b9bc01cb8029ff17b15ac1254` |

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

두 모델 변형 모두 [r14.1 GitHub Release](https://github.com/thanhlove23/muse-inference_7900xtx/releases/tag/r14.1-nvfp4)에서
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

R14.1의 Dense와 DoSA는 채팅 입력을 만들 때 모델에 영어로 간결하게 추론하고 사용자 언어로 답하도록 지시합니다.
첫 시스템 또는 개발자 메시지에 같은 지시가 있으면 중복 추가하지 않습니다. 이 지시로 실제 추론 언어나 속도가 보장되지는 않습니다.
기존 프롬프트를 그대로 쓰려면 `MUSE_EN_THINK_PROMPT=0 muse-inference serve`로 시작하세요.
DoSA에서도 `MUSE_EN_THINK_PROMPT=0 muse-inference serve --mode dosa`로 끌 수 있습니다. `reasoning_effort` 설정은 그대로 적용됩니다.

한국어 초안 모델은 마지막 사용자 메시지에서 분류 대상 토큰 중 한글 토큰이 15% 이상일 때 최종 답변에 사용할 수 있습니다.
시스템에 넣은 영어 지시는 이 비율에 포함되지 않습니다. 영어 문서와 짧은 한국어 질문을 한 메시지로 보내면 문서도 집계됩니다.
이미지 요청은 한국어 초안 모델을 사용하지 않습니다.

### 자동 발췌

**긴 문서를 한 번 보내고 여러 번 물어볼 수 있습니다.** Dense와 DoSA 모두 자동으로 발췌합니다.
예를 들어 긴 배송표를 보내고 “서울 배송일은?”이라고 물은 뒤 “부산 배송일은?”이라고 입력하면, 서버가 표에서 `부산 배송일 3월 6일`을 찾아 새 질문 바로 앞에 붙입니다.

| 채팅 앱이 서버에 보낸 내용 | 발췌 동작 |
|---|---|
| 이전 배송표가 포함된 대화와 새 질문 | 배송표에서 관련 행을 찾습니다. |
| 재부팅 후 저장된 채팅에서 원문을 복원해 보낸 경우 | 빈 캐시에서 다시 찾아 발췌합니다. |
| 재부팅 후 파일 이름이나 요약만 보낸 경우 | 원래 배송표에서 발췌할 수 없습니다. |
| 배송표가 빠지고 새 질문만 남은 대화 | 캐시가 남아 있어도 발췌를 건너뜁니다. |
| 사용 가능한 도구 목록만 포함된 일반 문답 | 도구를 끄지 않아도 발췌합니다. |
| 도구 작업을 마친 뒤 사용자가 이전 표를 다시 질문 | 사용자가 붙여 넣은 원문에서 찾습니다. 도구 결과는 검색 대상에서 뺍니다. |
| 도구의 반환값에만 원문이 있는 경우 | 파일 내용은 발췌하지 않습니다. |
| 미완료 호출, 짝이 맞지 않는 도구 결과, 이미지가 포함된 대화 | 발췌를 건너뜁니다. |

앱이 이전 대화를 함께 보내면 사용자는 질문만 입력하면 됩니다. API로 직접 요청할 때는 `messages`에 원문을 남겨 두세요.
본문과 질문을 한 메시지로 보낼 때는 줄을 바꿔 질문하세요. 짧은 후속 질문에는 가장 최근에 붙여 넣은 긴 사용자 메시지를 검색합니다.
완료된 도구 작업이 있으면 최근 문서에서 일치하는 행을 찾지 못했을 때 이전 문서로 넘어갑니다. 한 번에 한 문서에서만 발췌합니다.
시스템 지시, 모델 답변, 도구 인수와 결과는 발췌하지 않습니다.

**Pi에서 `/resume`을 쓰는 경우** 대화를 열 때 Pi가 저장한 기록을 읽습니다. 엔진을 재시작한 뒤 파일을 읽고 코딩을 마친 다음 “처음 표에서 서울 배송일은?”이라고 질문해도 됩니다.
Muse는 질문을 받은 시점에 대화에 남아 있는 표를 검색합니다. 도구가 다른 날짜를 반환해도 그 결과를 발췌문에 넣지 않습니다.
에이전트가 본문을 요약해 버렸거나 파일을 읽은 도구의 결과에만 본문이 있다면 원래 행을 발췌할 수 없습니다.
Pi, OpenCode, Hermes, OMP에서 대화를 복원하고 파일 읽기를 마친 뒤 보낸 질문을 확인했습니다. 서버는 앱 이름과 관계없이 `content` 문자열과 텍스트 전용 블록 목록을 처리합니다.

CPU가 질문과 단어가 겹치는 원문을 최대 3줄, 줄당 48토큰까지 찾아 이번 질문 바로 앞에 붙입니다.
도구 작업 뒤에는 사용자 문서만 따로 떼어 PHOTON으로 후보를 찾습니다. 분리한 문서와 질문이 32,768토큰 이하면 문서의 각 줄을 직접 대조합니다.
질문 앞의 텍스트가 직전 색인과 완전히 같으면 CPU에 저장해 둔 토큰 ID를 검색하고 글자 위치를 이용해 원문에서 줄을 복사합니다.
그 사이 답변이 추가되는 등 앞부분이 바뀌면 새로 색인을 만듭니다.
GPU의 KV 캐시는 모델의 계산을 재사용하는 데 쓰입니다. 요청에서 빠진 원문은 KV나 이전 색인에서 찾을 수 없습니다.
원문과 클라이언트의 대화 내역은 그대로 유지됩니다. 발췌가 정답을 보장하지는 않습니다.

Both modes search the text in the current request on the CPU. Include the pasted document in `messages` when asking a short follow-up.
After a restart the server can rebuild the index from the original text. A session ID, summary or filename alone cannot restore the original rows.
In Pi, you can use `/resume`, finish a tool-assisted coding task, and then ask about your pasted table. The server accepts strings and lists of plain text blocks.
After completed tool calls, the server searches long user messages from newest to oldest and quotes the first matching document. It excludes tool arguments and results from the search.
If the isolated document and question fit in 32,768 tokens, the CPU checks the lines directly. Unfinished calls, unmatched results and media disable extraction.
An exact prefix match lets the CPU reuse token IDs and character offsets. Neither this index nor the GPU KV cache can recover a document omitted from the request.

검색할 접두부가 32,768토큰 이하이거나 짧은 질문과 일치하는 행이 없으면 발췌를 추가하지 않습니다.
질문부터 채팅 템플릿 끝까지 256토큰 안에 들어야 하고, 발췌를 붙인 뒤에도 같은 제한을 만족해야 합니다.
강제 도구 선택, 멀티미디어, 구조화 응답, 토큰 단위 세션 재생, 긴 질문, 컨텍스트가 부족한 경우에도 원래 입력을 유지합니다.
발췌가 추가되면 모델의 입력 토큰 수에 포함됩니다. CPU 검색 시간은 요청 시간에 포함됩니다.
네이티브 어휘 검색은 Nefon의 MIT 라이선스 구현을 사용하며 저작권 고지는 패키지의 `THIRD_PARTY_NOTICES`에 있습니다.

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
