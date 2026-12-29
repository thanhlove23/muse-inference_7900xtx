# muse-inference · r10(nvfp4)

Muse Glimmer 1.5 · RX 7900 XTX · Linux x86-64 · ROCm 10.x · Python 3.11+ · Bash

## 한국어 · 설치 및 업그레이드

가상환경에서 아래 명령을 실행하세요. 기존 모델은 검증 후 재사용합니다. [설치 요건](docs/seven-r4.md) · [기본 설정](default_config.toml)

```bash
wheel=muse_inference-0.1.0rc13+rocm10.0.rdna3.r10.nvfp4-py3-none-linux_x86_64.whl
curl -fL "https://github.com/thanhlove23/muse-inference_7900xtx/releases/download/r10-nvfp4/${wheel/+/.}" -o "$wheel"
python3 -m pip install --upgrade "./$wheel"
muse-inference pull glimmer
muse-inference serve
```

## English · Install or upgrade

Run the commands above in an active virtual environment. Verified model files are reused on upgrade.

## RX 7900 XTX · 전체 43개 요청 실측 / All 43 requests · tok/s

| 항목 / Workload | r10 NVFP4 | Nefon Q4_K | Pyroclast Q4_K |
|:---|---:|---:|---:|
| 한국어 순수 산문 / Korean prose (temp 0 / temp 1.0) | **98.8 / 101.0** | 59.0 / 56.5 | 64.5 / 58.9 |
| 한국어 / Korean (temp 0) | **99.6** | 94.4 | 108.8 |
| 영문 / English (temp 0) | **108.6** | 116.1 | 138.4 |
| 한국어 / Korean (temp 1.0) | **93.6** | 88.9 | 98.5 |
| 영문 / English (temp 1.0) | **118.2** | 108.9 | 137.5 |
| 8K 프리필 / Prefill | **1,508** | 1,092 | 1,336 |
| 32K 프리필 / Prefill | **1,420** | 984 | 1,228 |

- **한국어 순수 산문 98.8 / 101.0 tok/s (temp 0 / temp 1.0)** — Nefon Q4_K 대비 **최대 1.8배**, Pyroclast Q4_K 대비 **최대 1.7배** · 프리필 **8K 1,508 / 32K 1,420 tok/s**
- **Korean prose: 98.8 / 101.0 tok/s (temp 0 / temp 1.0)** — up to **1.8×** Nefon Q4_K and **1.7×** Pyroclast Q4_K · Prefill **1,508 (8K) / 1,420 (32K) tok/s**
- `r10`은 NVFP4(공식 모델 자동 변환 + 한국어 하이브리드 추측 디코딩), Nefon·Pyroclast는 공식 Q4_K(F16 KV) 기준입니다.

## 한국어 EAGLE-3 v6 초안 모델 / Korean EAGLE-3 v6 Draft

- **RX 7900 XTX 한 장**으로 v1~v6 누적 **약 25시간** 직접 학습해 포함했습니다(원본 데이터 **1,752만 토큰** · 학습 대상 **1,192만 위치** · 에폭·반복 포함 **5,591만 위치**).
- `muse-inference pull glimmer` 시 공식 모델과 함께 자동 내려받으며, 영문·코드·기술 문서는 DFlash2, 한국어 산문은 EAGLE-3 v6로 자동 전환됩니다.
- Trained in-house on a **single RX 7900 XTX (~25 h total across v1–v6: 17.5M raw tokens, 11.9M unique target positions, 55.9M effective training positions)** and bundled automatically via `muse-inference pull glimmer`, with automatic switching between EAGLE-3 v6 (Korean prose) and DFlash2 (English / code / technical text).
