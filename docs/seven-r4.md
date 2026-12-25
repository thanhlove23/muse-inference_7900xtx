# r9.1(nvfp4) · Seven R7 v6 배포 구성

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

## Seven R7 v6 실측 · Measurements · `48f8ffac20`

단문에서 R7 기준 대비 검증 시간은 **37.52 → 33.09 ms/verify (-11.81%)**, 처리량은 **97.26 → 110.29 tok/s (+13.40%)**였습니다.
아래 증감률은 v5 대비입니다. 모든 요청은 캐시 재사용 없이 측정했고 11K 디코드 수치는 제공되지 않았습니다.
전 구간에서 SHA-256이 7/7 비트 단위로 일치했습니다. C1/H1 안정화를 포함하며 링버퍼와 수집 훅은 없습니다.

On short prompts, verification time fell from **37.52 to 33.09 ms/verify (-11.81%)** and throughput rose from **97.26 to 110.29 tok/s (+13.40%)** against the R7 baseline.
The table compares uncached runs with v5. No 11K decode rate was reported.
All seven SHA-256 checks matched bit for bit across the tested lengths. This build includes C1/H1 stabilization and has no ring buffer or collection hooks.

| Input | Tokens | Cached | Prefill (tok/s) | Decode (tok/s) | Min free VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| 11K | 11,072 | 0 | 1,378.30 (+4.28%) | — | 3,060.98 |
| 65K | 65,536 | 0 | 1,232.80 (+4.04%) | 149.20 (+7.34%) | 3,019.01 |
| 131K | 130,752 | 0 | 1,169.80 (+4.32%) | 155.30 (+9.37%) | 3,018.97 |
| 262K | 261,824 | 0 | 1,111.50 (+4.60%) | 151.10 (+15.52%) | 2,996.79 |

## 배포 구성

기본 배포 대상은 Linux x86-64, ROCm 10.x, gfx1100입니다. Python 패키지에는 사전 빌드한
네이티브 워커, HIP 커널, CPU 백엔드, 토크나이저, 그래프와 변환용 오프셋이 들어 있습니다.
모델 가중치는 포함하지 않습니다. PyPI의 다른 배포판과 구분하려면 설치 후
`muse-inference --version`에서 `r9.1(nvfp4)`를 확인하세요. pip 패키지 버전은 `0.1.0rc11+rocm10.0.rdna3.r9.1.nvfp4`입니다.

`libggml-hip.so` SHA-256은 `48f8ffac20f82f440958c1370bc5a5873b94e3c0e11a074aef8e86c22a927423`입니다.
워커 `muse_glimmer_batching_worker`의 SHA-256은 `b3d3879ee7750c83222a5bb0ba589b9c6099f5deb76ecf3542a45d5de13d8318`입니다.
R7 v6는 R4의 모델 그래프와 변환 형식을 유지하므로 기존 `native-nvfp4-r4` 모델 디렉터리를 재사용합니다.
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

입력 약 21.66 GB와 결과 약 21.29 GB가 필요합니다. CUDA 프로그램을 실행하지 않습니다.
원본은 Hugging Face 캐시, 결과는 `${XDG_DATA_HOME:-~/.local/share}/muse-inference/native-nvfp4-r4/`에 둡니다.
각 결과의 SHA-256이 [목록](../models.yaml)과 일치해야 파일을 교체합니다. 실패하면 기존 모델 선택을 유지합니다.
실패 후 다시 실행하면 완료된 파일을 검증해 재사용합니다.
`muse-inference pull glimmer --remove`는 중단된 설치를 포함해 본체, 초안, 비전의 로컬 변환 결과를 삭제합니다.
원본 Hugging Face 캐시와 다른 모델은 유지합니다.

서로 다른 AMD GPU가 여러 개 보이면 `ROCR_VISIBLE_DEVICES`로 gfx1100 GPU만 선택한 뒤 서버를 시작하세요.
GPU 정보를 읽을 수 없는 환경에서는 서버 시작 시 네이티브 워커가 장치를 확인합니다.

## 실행 설정

모델 ID는 `glimmer_1_5`, 컨텍스트는 262,144, 동시 세션 1개, 프리픽스 캐시 2개입니다.
전역 13층은 NVFP4 KV, 로컬 39층과 DFlash2 초안 5층은 FP16 KV를 사용합니다. 설정의 `fp16`은 기본 저장 형식이며
전역층에는 전용 커널이 적용됩니다. 트리 온도 1.8, 자식 상한 8, 깊이 15입니다.
물리 KV 행 수가 32,768을 넘으면 전역층이 토큰과 KV 헤드별로 최대 256개 페이지를 선택합니다.
페이지당 128행이며 긴 문맥에서는 일부 키를 제외하므로 전체 어텐션과 출력이 달라질 수 있습니다.
요청에 지정하지 않으면 샘플링은 temperature 1.0, top_p 0.95, top_k 64입니다.
기본 컨텍스트를 확보하기 어려우면 다른 GPU 작업을 종료하거나 `serve --context 32768`로 줄이세요.

## 패키지 검증

`python -m pip wheel --no-deps .`은 저장소의 `packaging/seven-gfx1100.zip` 해시를 검사하고
워커와 라이브러리를 휠에 넣습니다. Linux 빌드 환경에는 binutils와 ldd가 필요합니다.
엔진 개발자가 검증된 네이티브 실행판을 교체할 때는 patchelf를 설치하고
`python packaging/pack_seven.py /path/to/tested/_native`를 실행한 뒤 출력한 SHA-256을
setup.py에 반영하고 새 휠에서 실제 추론을 재검증합니다. 이 도구는 빌드된 바이너리를 재포장합니다.
기존 ExecuTorch 소스 빌드만으로 Seven R7 v6 전용 커널을 생성할 수 없습니다.
