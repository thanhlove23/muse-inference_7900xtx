# r7 config.json 사용 안내

**15-clean-fix2-stock**은 원본 DFlash2 K15를 사용합니다. 기본 주소는 `http://127.0.0.1:8080/v1`, 컨텍스트는 **262,144토큰**입니다. 입력과 생성할 토큰을 합쳐 이 한도 안에 들어야 합니다.

## 어떤 파일을 읽나요?

| 위치 | 용도 |
|---|---|
| [릴리스의 config.json](https://github.com/thanhlove23/muse-inference_7900xtx/releases/download/v0.1.0rc7-rdna3-r7-9d24e4e/config.json) | 개인 경로를 제외한 공개 템플릿입니다. 다운로드한 파일을 현재 폴더에 두어도 자동 적용되지 않습니다. |
| wheel의 `muse_inference/stock.json` | 공개 템플릿과 내용이 같습니다. r7 wheel에서 인수 없이 `muse-inference serve`를 실행하면 이 파일을 읽습니다. |
| 저장소의 [config.template.json](https://github.com/thanhlove23/muse-inference_7900xtx/blob/v0.1.0rc7-rdna3-r7-9d24e4e/presets/15-clean-fix2-stock/config.template.json) | wheel을 만들거나 로컬 실행판을 복원할 때 사용합니다. |
| 복원한 실행판의 `config.json` | `muse-after16-plus3`가 읽습니다. 실제 Python과 모델 경로, 파일 정보를 담고 있으므로 그대로 공유하지 마세요. |

일반 CLI의 `--config` 옵션은 TOML 파일을 받습니다. 공개 JSON을 넘기지 마세요. r7 wheel에서 `serve` 뒤에 옵션을 추가하면 일반 CLI 설정을 사용합니다.

## 샘플링 바꾸기

기존 사용 설정 **1.0 / 0.95 / 64**에서 r7 stock 기본값 **0.7 / 0.8 / 20**으로 변경했습니다. 순서는 `temperature / top_p / top_k`입니다. 참고로 r6 서버 코드에서 요청에 온도를 지정하지 않았을 때의 대체값은 `0.0`이었습니다.

| 요청 필드 | environment 키 | r7 기본값 | 의미 |
|---|---|---:|---|
| `temperature` | `MUSE_DEFAULT_TEMPERATURE` | 0.7 | 낮을수록 확률이 높은 토큰을 선호합니다. 0이면 그리디 방식입니다. |
| `top_p` | `MUSE_DEFAULT_TOP_P` | 0.8 | 누적 확률을 기준으로 후보 범위를 정합니다. |
| `top_k` | `MUSE_DEFAULT_TOP_K` | 20 | 확률 순으로 남길 최대 후보 수입니다. |

**한 요청만 바꾸려면** 아래처럼 요청 본문에 값을 넣으세요. 명시한 항목이 우선하며 생략한 항목에만 서버 기본값이 적용됩니다. 아래는 기존 사용 설정으로 요청하는 예입니다.

```json
{
  "model": "glimmer_1_5",
  "messages": [{"role": "user", "content": "오늘 할 일을 세 줄로 정리해 줘."}],
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 64,
  "max_tokens": 256
}
```

**공개 wheel에서 서버를 시작할 때** 기본값을 바꾸려면 다음과 같이 환경 변수를 지정하세요. wheel은 이미 지정된 환경 변수 값을 유지합니다.

```bash
MUSE_DEFAULT_TEMPERATURE=1.0 MUSE_DEFAULT_TOP_P=0.95 MUSE_DEFAULT_TOP_K=64 muse-inference serve
```

**복원한 로컬 실행기**는 설정 파일의 환경 값을 직접 적용합니다. 실행판의 JSON을 수동으로 바꾸면 체크섬 검사가 실패합니다. 기본값을 영구 변경하려면 저장소의 `config.template.json`에서 해당 세 값을 문자열로 바꾸고 [복원 절차](https://github.com/thanhlove23/muse-inference_7900xtx/tree/v0.1.0rc7-rdna3-r7-9d24e4e/presets/15-clean-fix2-stock#실행판-복원)에 따라 새 디렉터리에 복원하세요.

## 실행 설정 읽기

| 최상위 키 | 역할 |
|---|---|
| `preset` | 설정 이름입니다. r7 stock의 내부 이름은 `after16+3-15-clean-fix2-chunk510`입니다. |
| `argv` | 서버 실행 인자를 순서대로 담습니다. 포트와 컨텍스트 등 숫자도 이 배열에서는 문자열입니다. |
| `profile` | 장치와 실행 조건을 요약합니다. 일부 값은 실행기가 `argv`와 대조합니다. 요약만 바꿔서는 실행 옵션이 바뀌지 않습니다. |
| `environment` | 샘플링, GPU 연산, KV 캐시와 로그를 제어하는 환경 변수입니다. 값은 문자열입니다. |
| `assets` | 본체와 드래프트의 경로 및 바이트 크기입니다. 복원 시 장치 번호, inode, 수정 시각을 추가합니다. 모델 전체의 해시 검사는 수행하지 않습니다. |
| `build`, `private_hip_sha256` | 각각 네이티브 워커와 HIP 라이브러리의 SHA-256입니다. |
| `providers` | 로컬 실행기가 검사하는 Python, 동적 로더, ROCm 라이브러리의 경로와 SHA-256입니다. |

복원 도구는 `{python}`에 가상환경 실행 파일, `{python_realpath}`에 심볼릭 링크를 따라간 실제 경로, `{model}`과 `{draft}`에 각 PTN 경로를 채웁니다. 공개 wheel은 설치 환경에서 모델과 드래프트를 찾습니다.

### 자주 확인하는 값

| 항목 | 기본값과 동작 |
|---|---|
| `--host`, `--port` | `127.0.0.1`, `8080`. 로컬 실행기는 8080이 이미 사용 중이면 시작을 거부합니다. |
| `--context`, `profile.context` | 모두 262144입니다. 로컬 실행기는 이 값과 포트 8080을 고정합니다. |
| `--concurrency`, `--prefix-cache-entries` | 동시 요청 1개, 접두사 캐시 2개입니다. `physical_owners=4`는 내부 캐시 관리 수치입니다. |
| `--dflash-n-draft`, `profile.dflash_K` | 한 번에 제안하는 초안 길이 15입니다. 샘플링 후보 수 `top_k=20`과 별개입니다. |
| `--native-kv-storage`, `MUSE_LOCAL_ROLLING_KV` | FP16 KV와 로컬 레이어의 순환 캐시를 사용합니다. |
| `profile.prefill_chunk`, `MUSE_VDIRECT_510` | 프리필 청크는 510입니다. 지원 조건을 충족할 때 VDirect G2를 사용합니다. |
| `MUSE_AUTO_CONTEXT`, `MUSE_VRAM_RESERVE_MIB` | 자동 문맥 축소는 꺼져 있고 VRAM 여유 기준은 1,536MiB입니다. 실제 가용량을 보장하지 않습니다. |
| `GGML_CUDA_DISABLE_GRAPHS`, `MUSE_VISION_DEVICE` | HIP Graph를 끄고 이미지 인코더는 CPU에 둡니다. |

## 실행 전 확인

복원한 디렉터리에서 다음 명령을 실행하면 서버나 GPU를 시작하지 않고 설정과 파일을 검사합니다.

```bash
./muse-after16-plus3 --check
```

출력에서 `262,144 FP16`, `K15`, `127.0.0.1:8080`, `Chunk 510`을 확인하세요. 이 검사는 262K 전체 입력으로 GPU 추론이 성공하는지까지 확인하지 않습니다.
