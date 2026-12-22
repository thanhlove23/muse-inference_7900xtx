# 15-clean-fix2-stock

[config.json 사용 안내](CONFIG.ko.md) · 설정 파일 위치, 샘플링 변경, 실행 옵션과 검사 방법

RX 7900 XTX용 기본 프리셋이다. 원본 Muse Glimmer 1.5 30B INT4와 원본 DFlash2의 BF16 변환본을 사용한다. K15, Chunk 510, FP16 KV, 문맥 262,144, 접두사 캐시 2개, 동시 요청 1개로 설정했다. 기본 샘플링은 temperature 0.7, top_p 0.8, top_k 20이다. RMS 융합, CERT, VDirect G2는 활성화하고 HIP Graph와 1024 전용 경로는 비활성화했다.

## 실행판 복원

이 저장소에는 실행기, Python 변경 파일, 네이티브 변경 소스, 설정 템플릿과 원본 실행판의 SHA-256 목록이 있다. 모델 가중치 및 빌드된 네이티브 런타임은 별도로 필요하다. r7 wheel에 필요한 네이티브 런타임이 들어 있다. 기존 r6 wheel로는 이 버전을 복원할 수 없다.

## r7 wheel

릴리스의 wheel을 설치한 뒤 모델을 준비하고 인수 없이 `muse-inference serve`를 실행하면 호스트 127.0.0.1, 포트 8080, 문맥 262,144 설정이 적용된다. 별도 인수를 전달하면 일반 CLI 설정을 사용한다. 이 wheel은 기존 모델 탐색과 BF16 변환을 사용한다. 아래의 로컬 전용 실행기와 달리 호스트별 GPU 잠금과 공급자 파일 검사는 포함하지 않는다. 이번 고정 컨텍스트 조합은 CPU 검사만 거쳤다.

```bash
python -m pip install --force-reinstall --no-deps ./muse_inference-0.1.0rc7-7rdna3-py3-none-linux_x86_64.whl
muse-inference serve
```

위 명령은 의존성이 설치된 환경 기준이다. 새 환경에서는 `--no-deps`를 생략한다. 소스에서 wheel을 조립하는 명령은 `python3 presets/15-clean-fix2-stock/build_wheel.py --native "$STOCK_NATIVE" --out dist`이다.

저장소 루트에서 아래 환경 변수를 설치 위치에 맞게 지정한다.

- `STOCK_NATIVE`는 기존 15-clean-fix2-stock의 `muse_inference/_native` 디렉터리다.
- `MUSE_PYTHON`은 기존 가상환경의 Python 3.12 실행 파일이다.
- `MODEL_PTN`은 원본 INT4 `model.ptn`, `DRAFT_PTN`은 원본 DFlash2의 `dflash2-35994b791ef8790e.bf16.ptn`이다.
- `DEST`는 아직 존재하지 않는 출력 디렉터리다.

```bash
python3 -B presets/15-clean-fix2-stock/restore.py \
  --native "$STOCK_NATIVE" --python "$MUSE_PYTHON" \
  --model "$MODEL_PTN" --draft "$DRAFT_PTN" --out "$DEST"
"$DEST/muse-after16-plus3" --check
```

복원 도구는 변경 파일을 overlay에서 먼저 찾고 나머지는 저장소 소스와 지정한 네이티브 디렉터리에서 가져온다. 장치별 경로와 파일 메타데이터가 들어가는 config.json을 다시 생성하고, 나머지 파일은 원본 해시와 대조한다. 모델은 파일 크기를 확인하고 설치 당시의 장치, inode, 수정 시각을 고정한다. 모델 내용 전체를 해시하는 검사는 수행하지 않는다.

`--check`는 서버와 GPU를 시작하지 않는다. 서버를 실행하려면 `"$DEST/muse-after16-plus3"`를 사용한다. 주소는 `http://127.0.0.1:8080/v1`이다. 기존 실행 환경의 ROCm 공급자, 단일 카드 PCI 주소, 공용 잠금 경로가 필요하다. Ctrl+C로 종료하고 장치와 잠금 반환을 기다린다.

## CPU 검사

```bash
c++ -std=c++17 -O2 presets/15-clean-fix2-stock/native/test_guard.cpp -o check-guard
./check-guard
```
