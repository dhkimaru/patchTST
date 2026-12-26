# 학습 실행 안내 (서버용)

`ald-train` 하나로 **전처리 → 기준선 → 모델 학습·하이퍼파라미터 탐색 → 검증 비교**가 실행된다.
각 단계는 실행 기록(journal)에 남아서 대시보드 2~4페이지에 시간순으로 표시된다.

## 1. 지원하는 과제와 모델

| 과제 (`task`) | 질문 | 기준선 | 평가 |
| --- | --- | --- | --- |
| `forecast` | 이 신호의 10·20·30초 뒤 값은? | 현재값 유지 | 검증 run의 물리 단위 MAE |
| `virtual_sensor` | 이 센서를 (같은 계열째) 달지 않았다면, 나머지 신호로 지금 값을 알 수 있나? | 레시피 평균 | 검증 run의 물리 단위 MAE |
| `thickness` | run 하나의 trace로 두께·균일도를 맞출 수 있나? | 학습 평균 | run 단위 leave-one-out |

| 모델 | 종류 | 메모 |
| --- | --- | --- |
| `persistence`, `template`, `mean` | 기준선 | 과제에 맞는 기준선이 자동으로 들어간다 |
| `ridge` | 선형 | window 요약 특성(마지막·평균·표준편차·최소·최대·최근 변화). 기준선과의 차이를 학습 |
| `lightgbm` | 트리 | 위와 같은 특성. LightGBM이 없으면 sklearn으로 대체 |
| `patchtst` | Transformer | `channel_mode: independent`(원형) / `mixing`(이전 최고 구조) |
| `itransformer` | Transformer | 신호 하나가 토큰 하나. 신호 사이 관계를 직접 학습 (가상 센서에 적합) |
| `dlinear` | 선형 시계열 | 추세/계절 분해 + 선형 |
| `gru` | RNN | 순환 신경망 기준 모델 |
| `pls` | 선형 (두께) | 부분최소제곱 |

## 2. 학습 시간 문제와 조치

이전 프로젝트는 RTX 4090에서 모델 하나에 **2~8시간** 걸렸다
(PatchTST 원형 3.2시간, FA1 2.3~3.6시간, S1 7.7시간). 처리 속도는 초당 약 3,600 window였고, GPU 메모리는 150 MB만 썼다.
GPU가 거의 놀고 있었다는 뜻이다. 원인과 조치는 다음과 같다.

| 원인 (이전 코드) | 조치 (이번 코드) |
| --- | --- |
| window를 CPU에서 한 개씩 잘라 `DataLoader`로 모음 (Python 호출이 window마다 한 번) | 데이터 전체를 GPU에 한 번 올리고, batch는 GPU에서 인덱스 한 번으로 자름 (`training/windows.py`) |
| batch 128 | batch 1024 (채널 독립 PatchTST는 메모리에 맞게 자동 축소) |
| epoch마다 겹치는 window 약 140만 개를 전부 학습 (이웃 window는 1초만 다름) | epoch마다 무작위 20만 개 (`windows_per_epoch`) |
| 매 epoch 검증 전체 평가 | 조기 종료는 고정된 검증 부분집합 5만 개로 판단하고, 전체 검증은 학습 후 한 번 |
| 실험마다 CSV를 다시 읽음 | run을 한 번 정리해 `work/prepared/`에 저장하고 재사용 |
| GPU 1장씩 수동 실행 | 실험 하나의 작업들을 GPU 4장에 자동 분배 (`--gpus 0,1,2,3`) |

GPU 속도는 서버에서 확인해야 한다. 학습 로그와 대시보드에 **초당 window 수, epoch 시간, 최대 GPU 메모리**가 기록된다.
이 세션의 CPU(4코어)로 실제 데이터 smoke를 돌려 동작은 확인했다.

### 이 세션에서 확인한 것 (CPU 4코어, GPU 없음 — 참고용)

- 합성 데이터 테스트 32개 통과 (Python 3.10, PyTorch 2.6.0 — 서버와 같은 버전).
- 실제 74 run으로 `g1_forecast_vg11.yaml --smoke`: 작업 10개 모두 성공.
- VG11 10·20·30초 예측, 학습량을 줄인 실행 (검증 run 11개, 177,575 window):

| 모델 | 검증 MAE (Torr) | 현재값 유지 대비 | ALD 사이클 구간 MAE | 사이클 외 MAE | 학습 시간 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 현재값 유지 | 2.016 | — | 0.364 | 2.704 | — |
| Ridge | 0.875 | +56.6 % | 0.896 | 0.866 | 0.3분 |
| LightGBM | **0.147** | **+92.7 %** | 0.261 | 0.100 | 1.6분 |
| PatchTST 혼합 (12 epoch × 4만 window, 서버 설정의 1/25) | 0.513 | +74.6 % | 0.262 | 0.618 | 6.4분 |
| DLinear | 0.566 | +71.9 % | 0.462 | 0.609 | 1.2분 |

  개선 대부분은 사이클 밖(배기·대기압 복귀) 압력 전환에서 나온다. ALD 사이클 안에서는 LightGBM·PatchTST가
  현재값 유지보다 약 28 % 낫다. 보고할 때 두 구간을 나눠서 보여 준다.
- PatchTST 혼합(48만 파라미터)은 CPU 4코어에서 초당 1,653 window를 처리했다. 이전 GPU 실행(초당 3,620)의 절반 수준이다.
- 가상 센서 (같은 계열 센서를 모두 뺌, 공정 구간, 검증 run 기준):

| 대상 | 레시피 평균 | Ridge | LightGBM | DLinear (L1, 8 epoch × 4만) |
| --- | ---: | ---: | ---: | ---: |
| TempAct_C (C zone 열전대 5개 제외) | 1.911 ℃ | 2.140 (−12 %) | **0.141 (+92.6 %)** | 1.190 (+37.7 %) |
| VG11 (압력계 9개 제외) | 2.097 Torr | 2.689 (−28 %) | 2.080 (+0.8 %) | **1.610 (+23.2 %)** |

  온도는 인접 zone·히터 신호로 거의 그대로 추정된다. 압력계가 하나도 없으면 압력은 레시피 이상으로 맞추기 어렵고,
  시간 패턴을 보는 DLinear만 23 % 나아졌다. iTransformer는 CPU에서 epoch당 4분이라 학습되는 것(검증 손실 감소)만 확인했다.
- 두께 예측 (`g2_thickness.yaml`, 58 run leave-one-out, 41초): LightGBM이 학습 평균 대비 두께 +17 %(0.200 → 0.165 Å),
  U/F +17 %, WtoW +29 %. Ridge·PLS는 평균보다 나쁘다(run 수 대비 특성이 많음).

## 3. 서버에 넣는 방법 (폴더 구조)

원본 데이터는 지금 있는 자리 그대로 두고, `ald-lab` 폴더 하나만 옆에 놓는다.

```
/data1/Agent/
├── patchtst-agent-lab/                 이전 프로젝트 (그대로 둠)
│   └── data/raw/standard_trace/        원본 CSV 74개 → ALD_DATA_ROOT
├── data/<Ex-situ 워크북>.xlsx           Ex-situ 워크북 (위치는 자유) → ALD_EXSITU_XLSX
└── ald-lab/                            ← 새로 넣는 폴더 (zip 압축 해제 또는 git)
    ├── configs/  src/  tests/  docs/  pyproject.toml
    ├── scripts/
    │   ├── setup_server.sh             처음 한 번: 가상환경·설치·GPU 확인·테스트
    │   ├── env.example.sh → env.sh     데이터 경로 (env.sh만 고치면 됨)
    │   ├── run_all.sh                  개요 → 실험들을 차례로 실행
    │   └── dashboard.sh                대시보드 (:8501)
    ├── .venv/                          setup_server.sh가 만듦
    └── work/                           실행하면 생김 (회사 데이터 — 외부 반출 금지)
        ├── cache/  prepared/           정리된 데이터 (재사용)
        ├── data_overview/  journal/    데이터 개요, 실행 기록
        ├── experiments/<실험>/<시각>/  결과 (summary.md 등)
        └── logs/                       실행 로그
```

넣는 방법은 둘 중 하나:

- **zip**: `ald-lab_<버전>.zip`을 `/data1/Agent/`에 올리고 `unzip ald-lab_<버전>.zip` → `/data1/Agent/ald-lab/`
- **git**: `git clone https://github.com/dhkimaru/patchtst-agent.git` 후 `git checkout <작업 브랜치>`
  (이 경우 `ald-lab`은 `patchtst-agent/ald-lab/`에 생긴다. 아래 명령은 그 폴더에서 실행)

## 4. 실행 순서

```bash
cd /data1/Agent/ald-lab

# 1) 처음 한 번: 설치 (PyTorch 2.6.0+cu124, 이전 .venv-gpu와 같은 버전) → GPU 확인 → 테스트
bash scripts/setup_server.sh
#    끝에 "torch 2.6.0+cu124 · CUDA 사용 가능 True · GPU 4장"이 나오면 정상
vi scripts/env.sh          # ALD_DATA_ROOT, ALD_EXSITU_XLSX 경로 확인

# 2) smoke: run 6개·epoch 2로 모든 실험이 끝까지 도는지 확인 (GPU에서 10분 안팎)
bash scripts/run_all.sh --smoke

# 3) 본 실행: SSH가 끊겨도 계속 돈다. 진행은 tail로 확인
nohup bash scripts/run_all.sh > run_all.out 2>&1 &
tail -f run_all.out

# 4) 대시보드 (사내망 http://<서버 IP>:8501, 밖에서는 SSH 터널 — 8장 참고) → 3. 하이퍼파라미터·학습
#    여기서 하이퍼파라미터를 골라 학습을 돌리고 누적 기록을 본다 (8장)
bash scripts/dashboard.sh

# 5) 최종 후보가 정해진 뒤에만: 봉인된 시험 run 평가 (모델 종류별 최고 1개씩)
source .venv/bin/activate && source scripts/env.sh
ald-final-test work/experiments/g1_forecast_vg11/<시각 폴더>

# 6) 모델 패키지와 보고서 (run_all.sh 끝에 자동으로도 만든다) — 7장 참고
bash scripts/export_models.sh
bash scripts/make_report.sh --note "오늘 한 일"
```

특정 실험만: `bash scripts/run_all.sh configs/experiments/g2_thickness.yaml`.
GPU를 일부만 쓰려면 `scripts/env.sh`의 `GPUS=0,1`. 원본 CSV가 바뀌면 `ald-train ... --rebuild-data`.
명령을 직접 쓸 때: `ald-train <계획서> --gpus 0,1,2,3 [--smoke] [--models patchtst,lightgbm] [--targets VG11] [--dry-run]`.

준비된 실험 계획서:

| 파일 | 내용 | 작업 수 |
| --- | --- | --- |
| `g1_forecast_vg11.yaml` | VG11 10·20·30초 예측. 이전 프로젝트와 같은 과제·입력으로 8개 모델 비교, PatchTST 혼합은 4개 조합 탐색, seed 3개 | 29 |
| `g1_forecast_params.yaml` | 중요 파라미터 8개의 10·20·30초 예측 | 48 |
| `g1_virtual_sensor.yaml` | 가상 센서 후보 16개(N2-3은 역할 확인 후 추가). 같은 계열 센서를 모두 뺀 상태에서 추정 | 96 |
| `g3_core_vs_all.yaml` | 같은 가상 센서 과제를 입력 세트(전체/중요도 A·B/A)만 바꿔 비교 | 64 |
| `g2_thickness.yaml` | 두께·U/F·WtoW, leave-one-run-out | 33 |

`run_all.sh`는 위 순서(VG11 예측 → 두께 → 가상 센서 → 중요 파라미터 예측 → 핵심 파라미터 비교)로 실행한다.

## 5. 결과물

```
work/
  prepared/                       정리된 run 배열 (재사용 캐시)
  experiments/<이름>/<시각>/
    summary.md / summary.csv      검증 비교표 (집계값만 — 공유해도 되는 파일)
    test_summary.md               ald-final-test 결과
    results.csv                   작업별 지표
    jobs/<작업>/
      model.pt                    딥러닝 모델 (PyTorch state_dict + 구조 설정)
      ridge.npz / lightgbm.joblib 고전 모델
      job.json                    입력 신호, 정규화 통계, 설정 (재현·추론에 필요)
      history.json, train.log     epoch별 손실, 학습 로그
      metrics_validation.json     세부 지표 + 강점·약점
      predictions_sample.parquet  검증 run 하나의 예측 (대시보드 그림용)
  journal/journal.jsonl           모든 단계의 시간순 기록
  packages/<실험>_<시각>/          모델 패키지 (ald-export-model) + 같은 이름의 .zip
    <대상>__<모델>/                가중치, job.json, README.txt, predict.sh, predict.bat
  reports/ald_report_<날짜_시각>.html   보고서 (ald-report), 최신본은 ald_report_latest.html
```

**저에게 결과를 공유할 때는 `summary.md`(그리고 `test_summary.md`)의 내용만 붙여 주면 된다.** 집계 수치뿐이라
원본 데이터나 샘플 단위 예측이 들어 있지 않다. `work/`는 Git에 올라가지 않는다.

### 모델 파일 형식 (Keras와의 차이)

처음의 `patchTST_v2.py`는 TensorFlow/Keras였다. 대상 컬럼마다 `patchtst_model_v5/<loss>_<window>_patchtst_<컬럼>_main.keras`를,
스케일러는 `scaler_v5/*.pkl`(joblib)로 따로 저장했고, 정규화 범위(VG11 0.7~771.6 등)는 코드에 직접 적혀 있었다.
`patchtst-agent-lab`부터는 PyTorch(`.pt` 체크포인트)를 쓴다.
이번 코드도 PyTorch이고, `model.pt` 하나에 가중치와 모델 구조 설정이 함께 들어 있다.
정규화 통계와 입력 신호 목록은 `job.json`에 있다. 다시 불러오는 방법:

```python
from pathlib import Path
from ald_lab.training.runner import load_predictor

doc, model = load_predictor(Path("work/experiments/g1_forecast_vg11/<시각>/jobs/<작업>"), device="cuda:0")
print(doc["inputs"], doc["scaler"]["mean"][:3])   # 입력 신호와 학습 run 기준 정규화 통계
```

## 6. 매일 보고: HTML 보고서

`bash scripts/make_report.sh`가 `work/` 결과로 **HTML 파일 하나**를 만든다
(`work/reports/ald_report_<날짜_시각>.html`, 같은 내용의 `ald_report_latest.html`). 그림·표·스크립트가 모두 파일 안에 있어서
노트북에 복사하면 인터넷·서버 연결 없이 브라우저로 열린다. 인쇄(PDF로 저장)하면 모든 탭이 차례로 나온다.
화면은 어둡게 열리고 오른쪽 위 "밝게/어둡게" 버튼으로 바꾼다(기본값은 `report/render.py`의 `DEFAULT_THEME`). 인쇄는 항상 밝게 나온다.

| 탭 | 내용 |
| --- | --- |
| 요약 | 끝난 실험 수, 목적별 결과(기준선 대비 개선율, 미래 값 예측은 10·20·30초 열과 시험 run 값), 끝나지 않은 실험, 최근 작업일 기록, 메모(`--note`) |
| In (입력) | 데이터가 줄어든 흐름(run·행·신호·두께 run), 원본 데이터, 제외한 run·컬럼과 이유, 품질 점검 항목별 처리, run 번호별 분할 그림, 전처리 단계(순서도·표), 검증 run 하나를 실제 전처리 함수로 통과시킨 그림(구간 표시, 0.5초→1초 평균), window 규칙, 학습 run 정규화 값, 실험·대상별 입력 수와 뺀 신호 |
| Out (출력) | 실험마다 카드 하나: 출력, 예측 하나를 시간축에 그린 그림(모델이 보는 입력 구간 → 출력), 대상, 기준선, 평가 방법 |
| Function (모델) | 모델 지도(기준선 · 고전 ML · 딥러닝, 이번 사용 여부와 최고로 뽑힌 수), 과제별로 무엇을 학습하나(변화량·보정량·값 직접), 모델 × 실험 선택 표(★ 뽑힌 대상), 묶음별 비교 표와 구조 그림(고전 ML 요약 특징 파이프라인, 두께 run 요약, 딥러닝 공통 틀, PatchTST·독립/혼합, iTransformer, DLinear, GRU). 그림의 숫자는 `models/defaults.py`(`report/archs.py`) |
| Code Flow Chart | 검토용 설계 자료와 코드 지도. ① 단계·명령·결과물 요약 → ② 단계별 상세 설계 6단계(원본 개요 · 학습 데이터 준비 · 입력·정규화·window · 학습 · 평가·선택·시험 run · 활용): 단계마다 이번 데이터의 숫자, 입력→출력 표, 처리 순서와 그 일을 하는 함수(파일:줄), 핵심 코드 발췌, 설계 결정(고른 방법·고르지 않은 방법·이유), 자동 테스트, 검토 포인트 → ③ 단계 사이의 산출물 → ④ 데이터 누설·재현성 점검표(위험·막는 방법·코드·테스트) → ⑤ 명령별 함수 호출 그림(`src/ald_lab/`을 AST로 읽음) → ⑥ 여러 명령이 함께 쓰는 함수 → ⑦ 폴더끼리 부르는 관계, 공통 도우미, 파일별 역할 |
| Hyper Parameter | ① 읽는 법(%·seed·확실/불분명/반복 없음) → ② 결론 표(크게 영향 · 작게 영향 · 차이 확인 안 됨 · 반복 없음 × 이번/이전 실험) → ③ 이번 실험의 설정 변경 효과(실험마다 그림 하나, 기준값 → 바꾼 값, 여러 대상·모델은 평균) → ④ 이전 실험(2026-08): 단계별 흐름, 단계 순서의 막대, 코드 풀이 표(N02·S1→S2 등을 쉬운 말로) → ⑤ 탐색하지 않은 것 → ⑥ 실험별 상세(접힘: 설정, 모델별 탐색 여부, 설정 하나를 바꾼 효과, 시도한 조합 전부, 학습 곡선). 비교의 기준값은 고정이다: 입력 세트는 all, 숫자 설정은 작은 값, 모델 구성은 실험 YAML 순서 |
| 실험 운영 (5개 화면) | 진행 현황 · 결정할 일 · 실험 넣기 · 대기열 · 탐색 결과 · 누적 기록. 파일로 열면 보고서를 만든 시각의 그림과 기록만 보이고, `scripts/lab.sh`로 서버에서 열면 넣기 · 결정 버튼이 켜지고 10초마다 새로 고친다 (8장) |
| 성능표 | 대상별 전체 순위(MAE, 10·20·30초, 개선율, ALD 사이클/그 외, 시간, 속도), 개선율 막대, 강점·약점, 예측 예시 그래프, 시험 run 결과(예측 거리별) |
| 가중치·실행 파일 | 대상별 최고 모델의 가중치 파일(크기·sha256), 패키지 상태, 실행 명령 |
| 추론 시연 | 대상마다 학습한 모델별 최고 설정(버튼: 순위 · 모델 · 검증 MAE, PatchTST로 열림)이 검증 run에서 낸 예측을 ▶ 재생 버튼으로 시간 순서대로 다시 보여 주는 재생기(`report/player.py`): 모델 입력 구간, 그 순간의 예측(+10·20·30초 / 지금 값), 실측이 오면 오차와 누적 MAE. 사이클 10분 확대(1초)와 run 전체, 속도·위치 조절, 예측 거리 선택. 새 CSV는 `ald-predict … --html`로 같은 재생기를 만든다 |
| 특이사항 | 학습 시간을 줄인 방법: 이전 대비 숫자(초당 window, 모델당 시간, GPU 메모리, 동시 사용 배속), window·patch를 GPU에서 자르는 과정(그림·단계 설명·이전/이번 코드), GPU 여러 장에 작업을 나누는 방식(대기열 그림), 진행 기록으로 그린 장치별 실제 타임라인, 모델별 처리 속도 |
| 이전 실험 | 한눈에 보는 흐름(2026-06 처음 Keras 코드 → 2026-07 파이프라인 재구축 → 2026-08 PatchTST 단계 실험 → 이번), VG11 예측 오차의 변화 막대(같은 시험 run), 주제별 이전/이번 비교 카드, 시기별 기록(단계 카드 · 개선율 · 배운 것/한계/못 한 것, 설정·전체 테스트 목록·통계 검정·실행 명령은 접힘) |
| 다음 실험 | 진행 원칙, 우선순위별 로드맵 보드(1 먼저 · 2 다음 · 3 여유 있을 때, 카테고리 색), 카테고리별 카드(한 줄 목표 · 채택 기준 · 대상 · 비용 · 비교할 설정 또는 탐색 공간, 근거·방법·주의는 접힘). 카테고리: 입력·특징, 중요도 A 등급 활용, 하이퍼파라미터 조합 최적화, 과제 정의, 이상 감지, 두께 예측, 신뢰도·검증 방법 |

```bash
bash scripts/make_report.sh                                  # 끝난 실험 전부 (smoke 제외, 실험마다 가장 최근 것)
bash scripts/make_report.sh --note "가상 센서 16개 완료" --note "내일: 시험 run 평가"
bash scripts/make_report.sh --no-examples                    # 예측 예시 그래프(검증 run 시계열)를 빼고 집계 지표만
ald-report --experiments g1_forecast_vg11,g2_thickness       # 일부 실험만
```

노트북으로 가져오기: WinSCP·MobaXterm으로 `work/reports/ald_report_latest.html`을 내려받거나,
대시보드(SSH 터널 `http://localhost:8501`) 첫 화면의 **보고서 내려받기** 버튼을 누른다.
예측 예시 그래프와 추론 시연 탭에는 검증 run 하나의 실측 시계열이 들어 있으니, 회사 밖으로 보낼 때는 `--no-examples`로 만든다
(두 곳 모두 빠지고 집계 지표만 남는다).

이전 실험 탭은 `configs/history/` 안의 YAML 파일(집계 지표만)을 모두 읽어 `order` 순으로 보여 준다. 지금은 2026-08 PatchTST 단계 실험(`patchtst_2026_08.yaml`, 전체 테스트 목록·통계 검정 포함)과 2026-06~07 초기 Keras 작업(`legacy_2026_06.yaml`)이 있고, 맨 위에 이번 결과와의 주제별 비교표가 자동으로 붙는다. 새 단계가 끝나면 같은 형식으로 파일을 추가하면 된다.

Code Flow Chart의 단계별 설명은 `src/ald_lab/report/design.py`에 있다. 설명이 가리키는 함수(`module:qualname`)와 테스트 이름은
테스트(`test_design_notes_point_at_existing_code_and_tests`)가 실제 코드와 대조하므로, 함수 이름을 바꾸거나 지우면 설명도 함께
고쳐야 한다. 줄 번호와 코드 발췌는 보고서를 만들 때 소스에서 읽는다.

다음 실험 탭은 `configs/plan/next_experiments.yaml`(집계 수치와 설명만)을 읽는다. 후보마다 `id`·`title`·`priority`(1~3)·`status`(계획 | 진행 중 | 완료 | 보류)·`question`이 필요하고, 카드에는 `goal`(한 줄 목표)이 보인다. 하이퍼파라미터 후보는 `variants_title: 탐색 공간`으로 범위를 적는다. 실험이 끝나면 `status`와 `result`를 고치면 된다. 이전 실험 탭의 흐름 칸은 history 파일의 `timeline`, 오차 변화 막대는 `runs`에서 `journey: true`인 행을 쓴다.

## 7. 모델 패키지와 새 데이터 예측

`bash scripts/export_models.sh`는 끝난 실험마다 대상별 최고 모델(검증 기준)을 `work/packages/<실험>_<시각>/`로 내보낸다.

```
work/packages/g1_virtual_sensor_<시각>/
  README.txt                    대상별 성능 목록
  TempAct_C__lightgbm/
    lightgbm.joblib (또는 model.pt, ridge.npz, estimator.joblib)   가중치
    template*.parquet           레시피 평균 (가상 센서의 출발점)
    job.json                    입력 목록, 학습 run 정규화 값, window 설정
    README.txt                  Out / In / 모델 / 검증 성능 / 실행 방법
    predict.sh  predict.bat     실행 파일 (서버 / Windows)
    inputs.txt, history.json, train.log, metrics_validation.json, experiment.yaml
g1_virtual_sensor_<시각>.zip
```

```bash
# 서버: CSV 파일 하나 또는 standard_trace_NNN.csv가 있는 폴더
bash work/packages/<…>/TempAct_C__lightgbm/predict.sh /data1/Agent/new_runs/ [출력.csv] [cpu|cuda:0]
ald-predict work/experiments/<실험>/<시각>/jobs/<작업> --csv <CSV> --out pred.csv   # job 폴더에서 바로
ald-predict <패키지>/TempAct_C__lightgbm --csv <CSV 또는 폴더> --html          # + pred_player.html (재생 화면)
ald-export-model work/experiments/<실험>/<시각> --scope per_model                    # 모델 종류별 최고 1개씩
```

- 출력 CSV: `run_id, timestamp(예측 시점), step_name, in_cycle, pred…` (CSV에 실측값이 있으면 `actual…`과 MAE 출력).
  미래 값 예측은 `pred_+10s`처럼 horizon마다 한 열이다.
- `--html`을 붙이면 `<출력 이름>_player.html`도 만든다: 보고서 추론 시연 탭과 같은 재생기(run마다 하나, 파일 하나로 오프라인에서 열림).
  CSV에 대상 신호가 있으면 실측과 오차도 보인다. 두께 모델은 run 하나에 값 하나라 만들지 않는다.
- 가상 센서는 CSV에 그 센서 열이 **없어도** 예측한다 (입력으로 쓴 신호만 있으면 됨).
- 검증 run CSV를 넣으면 검증 때와 같은 오차가 나온다 (같은 window·정규화·레시피 평균을 쓴다).
- 두께 모델은 leave-one-run-out으로 평가만 했으므로, 내보낼 때 학습+검증 run 전체로 다시 맞춰 `estimator.joblib`로 저장한다.
- Windows에서 `predict.bat`을 쓰려면 PC에 Python과 ald-lab(`pip install -e "ald-lab[train]"`)이 있어야 한다.
- 가중치는 회사 데이터로 학습한 결과물이다. 서버·사내 PC에만 두고 Git이나 외부로 보내지 않는다.

**코드를 새 버전으로 바꿀 때**: 학습(`run_all.sh`)이 돌고 있는 동안에는 zip을 덮어쓰지 않는다
(실행 중인 스크립트와 다음 실험이 새 코드를 섞어 읽는다). `grep "^== " run_all.out`의 마지막 줄이 `== 끝`이 된 뒤
`cd /data1/Agent && unzip -o ald-lab_<버전>.zip`. `scripts/env.sh`, `.venv`, `work/`는 zip에 없어서 그대로 남는다.
새 명령(`ald-report` 등)은 스크립트가 처음 실행될 때 자동으로 등록된다.

## 8. 실험실 대시보드 (보고서 HTML + 실험 운영)

`bash scripts/lab.sh`가 보고서와 **같은 HTML 화면**을 서버에서 실시간으로 띄운다 (`ald-lab-server`, 포트는
`LAB_PORT` 또는 `scripts/env.sh`의 `PORT`, 없으면 5273). 실험이 끝날 때마다 화면이 다시 만들어진다. 노트북에서는 SSH 터널로 연다:

```bash
# 서버
cd /data1/Agent/ald-lab && bash scripts/lab.sh          # tmux 안에서 띄워 두면 창을 닫아도 계속 뜬다
# 노트북 (창을 열어 둔 채)
ssh -L 8501:localhost:5273 <계정>@<서버 주소> -p <SSH 포트>
# 브라우저: http://localhost:8501  → 왼쪽 '실험 운영'
```

왼쪽 메뉴는 두 묶음이다 (2026-12-19 화면 개편 v2). **실험 운영**은 실험을 넣고 판단하는 화면, **보고서 (읽기)**는 6장의 보고서다
(요약 · 데이터 (In · Out) · 모델 (구조 · 흐름도 + Hyper Parameter) · 성능 (성능표 · 가중치 · 추론 시연) · 기록 · 계획).
원칙은 둘이다. 진행 · 기록 · 개선 정도는 그래프로만 보이고, 같이 논의하고 채택할 것은 글이 길어도 근거를 다 보인다.
실험 운영 메뉴는 하는 일로 세 칸이다(12-21): 보기(진행 현황) · 할 일(결정할 일 · 실험 넣기 · 대기열) · 찾아보기(탐색 결과 · 누적 기록).
메뉴마다 이름 아래에 그 화면에 있는 것을 한 줄로 적었다.

| 화면 | 하는 일 |
| --- | --- |
| 진행 현황 | 그래프만. 실험 일정(탐색 하나에 한 줄: 탐색 · 상위 5개 확정 · 교차검증 · 재현 확인 구간과 결과(확정 %는 검증 run, 채택 %는 교차검증 평균, 둘 다 기록 대비), 지금 선, 대기열이 비는 시각, 체크한 제안이 들어갈 점선 자리, GPU가 쉰 시간), 가상 센서 0.5초 조합 오차 변화(채택한 설정 대 지금 설정을 저장된 예측으로 실측: 진한 막대 교차검증 5묶음 평균, 옅은 막대 검증 run, 점선은 결정 전 개선까지, 1초 모델은 단독), 미래값 예측 남은 오차(`configs/plan/progress.yaml` + 확정 개선 반영 추정), 교차검증 5묶음 칸(설정 전파 줄 포함), 2단계 P1 대상 × 신호 묶음 칸, 미래값 예측 방식 비교 칸(대상 × 방식, P3 · N2), 탐색별 최고 기록 곡선 |
| 결정할 일 | 글로 자세히. 위에서부터 ① 교차검증이 끝난 탐색의 **채택 판단** 카드와 설정 전파가 끝난 대상의 **전파 판단** 카드(하나씩, 묶음별 지금 · 새 설정 그림과 판정에 쓰는 평균 하나, 바뀌는 설정과 그 뜻, **채택** · **보류** · **다시 확인**) ② 실험 종료 보고(`configs/plan/reports/*.yaml`: 의미 · 결과 그림 · 판단할 때 볼 점 · 다음 실험 제안)와 제안 체크 · 의견 칸 · **제안대로 넣기**(넣을 것이 없으면 **읽었음으로 표시**, 대기열은 두고 **의견만 남기기**). 확인한 보고는 본문이 접히고, 지금 넣을 수 없는 제안은 상태와 함께 한 줄(제목을 누르면 근거). 제안은 가장 최근 보고의 것만 넣을 수 있어, 결정을 기다리던 이전 제안은 새 보고에 다시 담는다 ③ **결정한 탐색 · 전파 대상**(결정마다 한 줄, 교차검증 결과, **보류로 바꾸기** · **채택으로 바꾸기**) ④ 이전 보고. 오른쪽은 판단 대기(지금 결정할 것, 곧 올라올 판단 수와 첫 카드 예상 시각), 결정 기록(`configs/plan/decisions.yaml` + 화면에서 한 결정, 같은 날 같은 결정은 한 줄, 바로 되돌린 것은 빠짐), 남긴 의견(있을 때만) |
| 실험 넣기 · 대기열 | 한 화면에서. 대기열 시간표(끝난 것 · 실행 중 · 대기 · 체크한 제안의 자리), 다음 실험 제안 체크 후 넣기, 대기열(같은 탐색의 요청은 한 줄로 묶임, 앞의 6묶음만 펼치고 나머지는 접힘, **먼저** · **빼기**, 실행 중은 **중지** · 로그, 최근 끝남도 같은 탐색은 한 줄), 직접 고르기(교차검증 · 극한 탐색 · 실험 파일(.md · .yaml) · 직접 설정(고급)) |
| 탐색 결과 | 극한 탐색마다 결과 · 진행 · 최고 기록 곡선 · 보고서 링크, "자세히"에 상위 trial · 교차검증 묶음별 값(묶음마다 가장 크게 갈린 run과 그 run을 뺀 변화) · 실패 이유. 이전 방식 탐색(설정별 효과, 모델 선정 단계별 현황)은 접혀 있다 |
| 누적 기록 | 날짜별 GPU 사용 시간(탐색 · 확정 · 교차검증 · 설정 전파 · 신호 빼기 · 미래값 비교 · 그 밖), 대기열에 들어간 모든 요청(목록에서 지운 것 포함) |

쓰는 규칙:
- **넣기는 한 번 클릭**이다. 넣은 뒤 10초 동안 아래쪽 알림의 **되돌리기**로 없던 일로 할 수 있고, 그 10초 동안 작업자는 그 요청을
  시작하지 않는다. 되돌릴 수 없는 **중지**(실행 중인 요청)만 같은 버튼을 한 번 더 누른다. 빼기 · 먼저 · 결정도 10초 안에 되돌린다.
- **GPU**는 위쪽 막대의 **새 실험 GPU** 칩(0 · 1 · 2 · 3)이 화면에서 넣는 모든 요청에 쓰인다. 서버(`work/lab/settings.json`)에 저장되어
  새로 고쳐도, 다른 브라우저에서도 같다. 위쪽 막대 오른쪽에는 실행 중인 요청의 진행 막대 · 끝 예상 · 대기 건수가 늘 보인다.
- 화면은 10초마다 바뀐 부분만 새로 받는다(`GET /api/ops`). 체크, 펼친 상세, 스크롤, 적던 의견은 그대로 남는다.
  메뉴 옆 숫자는 확인을 기다리는 보고 · 판단(결정할 일)과 넣을 수 있는 제안(실험 넣기)의 수다.
- 결정과 의견은 `work/lab/decisions.jsonl`에 쌓이고 `GET /api/decisions`로 읽는다. 다음 실험 종료 보고와 제안은 이것부터 읽고 만든다.
- **다시 확인 · seed 2개 더**는 같은 5묶음을 seed 45 · 46으로 더 학습한다(요청 10건). 끝나면 seed 5개로 다시 판정한 채택 판단 카드가
  다시 올라온다(이때는 다시 확인 버튼이 없다).
- 결정은 나중에 바꿀 수 있다. 결정할 일 화면의 **결정한 탐색 · 전파 대상**에서 **보류로 바꾸기** · **채택으로 바꾸기**를 누르면 새 결정이
  기록에 남는다(앞 결정도 기록에 남는다). 이미 넣은 전파 · 신호 빼기 요청은 대기열에 그대로 있으니 필요 없으면 대기열에서 뺀다.
- 교차검증 버튼은 상위 5개 확정이 기록보다 나은 탐색에만 있다. 대기열에서 필요 없는 교차검증은 **빼기**로 한꺼번에 뺀다(같은 탐색의 요청 10건이 한 줄).
- **제안대로 넣기**에서 들어가지 못한 것은 보고 카드 아래 **건너뜀 N건**에 탐색 이름과 이유로 남는다(알림에는 앞의 두 개만).
  여러 탐색을 한 번에 넣을 때는 탐색마다 따로 검사해, 넣을 수 없는 탐색만 빠지고 나머지는 들어간다. 12-21까지는 넣기 전 검사가
  `train.warmup_epochs: 0`(warmup 없음)을 잘못된 값으로 보고, 그런 설정이 하나라도 있으면 교차검증 묶음 전체를 넣지 않았다.
- 실험 종료 보고 파일 형식(`configs/plan/reports/<날짜>_<이름>.yaml`): `id`, `date`, `title`, `scope`,
  `sections`(heading · text · bullets · chart `{kind: bars, items: [[이름, 변화 %], …]}`),
  `proposals`(id · title · short · why · `action: {kind: cv_check | studies | experiments | top, …}` · `after: adopt` · status · hours),
  `opinions`(탐색 이름 → 채택 판단 카드에 보일 문장). 형식이 틀린 곳은 화면의 보고서 위에 적힌다.

모델 선정 단계 (`ald_lab/stages.py`, PatchTST 먼저): PatchTST를 먼저 충분히 탐색해 모든 대상에 쓰고, 기준선을 확실히 넘지 못한 대상에만 다른 모델을 쓴다.
1. 탐색: 대시보드 **탐색용**으로 넣은 요청(`<기준 실험>__hp`, 메모가 같으면 한 탐색) 또는 `configs/experiments/p1_patchtst_search_forecast.yaml`, `p1_patchtst_search_vs.yaml`: 대표 대상 3개씩, PatchTST 조합 16개 × 입력 세트(all · A_plus), 짧은 학습(epoch 15 · window 10만). 실험 YAML의 `search: {trials: 16, seed: 0}`이 `grid`에서 조합을 뽑는다 (head 수가 d_model을 못 나누거나 patch 간격이 patch보다 긴 조합은 뺌).
2. 전체 적용: 대상마다 가장 좋은 조합을 1.0으로 둔 상대 MAE를 대상 평균해 순위를 매기고, 상위 k개 조합을 기준 실험(`g1_forecast_params` 8개 · `g1_virtual_sensor` 16개)의 모든 대상에 정식 학습(seed 3개) → `p2_patchtst_all_<과제>`. 탐색 순위는 대시보드 탐색(`__hp`)과 1단계 파일을 모두 합쳐 매긴다.
3. 대안: PatchTST 최고(같은 설정의 seed 평균)가 기준선보다 seed 표준편차의 2배를 넘게 좋으면 **PatchTST 채택**, 아니면(기준선보다 나쁘거나 차이가 seed 흔들림 안) "대안 필요". 그 대상만 iTransformer · DLinear · LightGBM → `p3_fallback_<과제>`. LightGBM과의 차이는 표에 참고로만 나오고 판정에는 쓰지 않는다 (2026-10-29 확정: 이 연구는 PatchTST를 검증하는 것이 요지).

현황 표는 탐색 결과 → 이전 방식 탐색 → 모델 선정 단계별 현황에 있다. 2·3단계는 v2부터 화면 버튼 대신 터미널(`ald-queue stage2`, `stage3`)로 넣는다.
2·3단계 결과는 정식 실험 이름이라 보고서의 성능표 · 추론 시연에도 들어간다. 직접 설정으로 넣은 실험은
`<기준 실험>__hp`로 저장되어 보고서 본문에서는 빠지고, Hyper Parameter ⑦ 누적 기록과 `work/reports/experiment_records.csv`에 들어간다.

동작 방식:
- 화면은 요청을 `work/queue/<요청 id>/`(실험 YAML + `request.json`)에 쓰고 **작업자 프로세스**를 깨우기만 한다.
  작업자(`ald-queue worker`)가 `ald-train`을 요청 하나씩 차례로 돌리므로 GPU를 두 요청이 나눠 쓰지 않는다.
  브라우저나 `lab.sh`를 꺼도 학습은 계속된다. 작업자는 대기열이 비면 스스로 끝나고, 새 코드는 다음에 뜨는 작업자부터 쓴다.
- 터미널에서 `run_all.sh`가 돌고 있으면 경고가 나온다 (GPU를 함께 쓰게 됨).
- 서버는 기본으로 127.0.0.1에서만 받는다 (SSH 터널로 접속). 사내망에 열려면 `ALD_LAB_HOST=0.0.0.0`.
  실행을 막으려면 `scripts/env.sh`에 `export ALD_DASHBOARD_RUN=0`: **보기 전용**으로 버튼 · 의견 칸이 사라지고 실행 요청은 거절되며,
  화면에 서버 경로를 내보이지 않는다. 여러 사람에게 보여 주는 주소는 이렇게 띄운다.
- 새 결과가 반영되면 열린 화면 위에 "새 결과가 반영됐습니다" 막대가 뜬다 (20초마다 확인).
- 파일로 연 보고서(`ald_report_latest.html`)에서는 실험 운영 화면이 만든 시각의 그림과 기록만 보여 주고 실행 기능은 꺼져 있다.
- 화면에서 쓰는 API (POST는 머리글 `X-Requested-With: ald-lab`): `GET /api/ops`(화면 조각 · 메뉴 숫자),
  `GET /api/decisions`(결정 · 의견 · 보고 확인 · 지난 결정), `GET|POST /api/settings {gpus}`, `POST /api/decide {kind: adopt | hold |
  recheck | withdraw | note, target, text}`, `POST /api/note`, `POST /api/proposals/queue {report, ids, memo}`, `POST /api/undo {ids}`,
  `POST /api/queue/front | priorities | remove | restore {ids}`, `POST /api/submit`, `POST /api/submit-file {text}`, `POST /api/cancel {id}`,
  `POST /api/hpo/submit | top | cvcheck | cvcheck_all`.

터미널에서도 같은 대기열과 단계를 쓸 수 있다:

```bash
ald-queue submit configs/experiments/p1_patchtst_search_forecast.yaml --gpus 0,1,2,3 --report   # 1단계
ald-queue first  --task forecast                    # 대상별 PatchTST 최고 · 기준선 대비 · 판정 (LightGBM 참고)
ald-queue stage2 --task forecast --k 3 --report     # 2단계: 상위 3개 조합을 모든 대상에
ald-queue stage3 --task forecast --report           # 3단계: 대안 필요 대상에 다른 모델
ald-queue list                                      # 요청 목록과 진행
ald-queue cancel <요청 id>                          # 대기 취소 / 실행 중이면 멈춤
```

Streamlit 대시보드(`bash scripts/dashboard.sh`)도 그대로 있다. 3페이지에 같은 대기열을 쓰는 실행 화면과 누적 기록 그림이 있다.

## 9. 실험 계획서 직접 쓰기

```yaml
name: my_experiment            # 영문·숫자·_-. 만
task: forecast                 # forecast | virtual_sensor | thickness
targets: [VG11]
data:
  split: split_v2              # configs/splits/<이름>.yaml
  sample_seconds: 1.0          # 0.5(원본) 또는 그 배수 (배수면 평균)
  bin_align: run               # 묶음 시작: run(구간 시작부터 2행씩, 기본) | step(step이 바뀌면 새 묶음, 두 step이 섞이지 않음)
  region: all                  # window 끝 위치: all | process(START~END) | cycle(ALD 사이클) | noncycle(공정 중 사이클 밖)
  inputs: all                  # all | core | core_ab | A_all | A_plus | legacy_primary | [컬럼 목록]
                               # core = 중요도 A 대표 14개, A_all = A 등급 전체 62개,
                               # A_plus = A 전체 + 등급 없는 압력계·APC·RF 매칭 위치 (74개)
  # input_sets: {all: all, core: core}   # 여러 입력 세트를 한 번에 비교 (G3)
  exclude: []                  # 추가로 뺄 컬럼
  exclude_target_family: true  # 가상 센서: 대상과 같은 계열 센서를 모두 뺀다
window:
  context_seconds: 192
  horizons_seconds: [10, 20, 30]   # forecast만
train:                         # 딥러닝 공통 설정
  batch_size: 1024
  max_epochs: 60
  windows_per_epoch: 200000
  patience: 8
  min_epochs: 0                # 이 epoch 전에는 조기 종료하지 않는다
  lr: 0.001
  weight_decay: 0.0001
  lr_schedule: plateau         # plateau(검증이 멈추면 절반, 기본) | cosine(max_epochs에 걸쳐 1 %까지) | constant
  warmup_epochs: 0             # cosine·constant 앞에 학습률을 선형으로 올리는 epoch 수
  loss: mse                    # mse | huber | mae
seeds: [42, 43, 44]
models:
  - ridge
  - name: patchtst
    params: {channel_mode: mixing, patch_seconds: 16, stride_seconds: 8, d_model: 128}
                               # forecast에서 plan: true를 더하면 미래 step 계획값을 head에 넣는다 (3단계 N2, 10장 ⑦)
    grid:                      # 모든 조합을 학습하고 검증 MAE로 고른다
      d_model: [64, 128]
      train.lr: [0.001, 0.0003] # "train."으로 시작하면 이 모델의 학습 설정만 바꾼다
```

## 10. 하이퍼파라미터 극한 탐색 (`ald-hpo`)

여러 설정을 함께 바꾸며 '탐색을 더 해도 검증 성능이 좋아지지 않는 지점(포화)'까지 찾는다. Optuna의 TPE가 다음
설정을 제안하고, Hyperband가 epoch별 검증 MAE로 성적이 낮은 trial을 일찍 끊는다. GPU마다 작업자 하나가 같은 탐색 기록
(`work/hpo/<이름>/study.journal`)에서 trial을 받아 가므로, 멈춘 탐색은 같은 명령으로 이어서 돈다.

```bash
python scripts/hpo_studies.py                          # 1단계 탐색 설정 19개 → configs/hpo/x1_*.yaml
ald-hpo reference --experiment g1_forecast_params      # 지금 설정의 seed 평균 ± 표준편차 (학습 없음) → work/hpo/reference.json
ald-queue submit configs/hpo/x1_vs_nh3_cycle.yaml      # 대기열로 (GPU 전부, 끝나면 보고서까지)
ald-hpo run configs/hpo/x1_vs_nh3_cycle.yaml --gpus 0,1,2,3 --trials 150   # 또는 직접
ald-hpo run configs/hpo/x1_vs_nh3_cycle.yaml --gpus cpu --smoke            # trial 3개 · epoch 2로 끝까지 도는지만
ald-hpo report                                         # 전체 요약표 → work/reports/hpo_overview.txt
ald-hpo pairs                                          # 0.5초 조합 실측 (학습 없음, 서버가 자동으로도 함) → work/hpo/pairs.json
ald-hpo top configs/hpo/x1_vs_nh3_cycle.yaml --k 5 --seeds 42,43,44 --submit   # 상위 5개를 seed 3개로 다시 학습
```

탐색 설정 파일 (`configs/hpo/*.yaml`):

```yaml
name: x1_vs_nh3_cycle
base: g1_virtual_sensor_res05_cycleonly   # 데이터·window·학습 설정을 가져올 실험 (분할의 검증 run으로만 평가)
target: MFCMon_NH3
model: patchtst
objective: mae               # mae | mae_cycle(사이클 안) | mae_other(사이클 밖)
trials: 150                  # 예산: 완료 + 조기 중단 trial 수
train: {min_epochs: 20, patience: 10, loss: mae}   # 기준 실험의 학습 설정 위에 덮어쓴다
pruner: {kind: hyperband, min_resource: 20, reduction_factor: 3}   # hyperband | halving | median | none
sampler: {kind: tpe, multivariate: true, n_startup_trials: 20, constant_liar: true, seed: 0}
fixed: {channel_mode: mixing}                      # 모든 trial에 같은 값
space:                                             # 목록 = 범주, {type: float|int, low, high, log} = 범위
  train.lr: {type: float, low: 3.0e-5, high: 3.0e-3, log: true}
  train.lr_schedule: [plateau, cosine]
  n_layers: {type: int, low: 2, high: 10}
  d_model: [64, 128, 192, 256, 384]
  stride_ratio: [0.25, 0.5, 1.0]                  # stride_seconds = patch_seconds × 비율 (d_ff_mult도 같은 방식)
  window.context_seconds: [32, 64, 128]           # trial마다 window 길이
  data.input_set: [default, A_plus]               # trial마다 입력 묶음 (all, core, core_ab, A_all, A_plus, legacy_primary)
enqueue_from: {experiment: g1_virtual_sensor_res05_cycleonly, metric: mae, min_seeds: 2}   # 첫 trial = 지금 최고 설정
saturation: {window: 50, min_gain_pct: 1.0}       # 최근 50개 완료 trial의 최고 기록 개선이 max(1 %, seed 표준편차)보다 작으면 포화
```

- 첫 trial은 누적 기록에서 `enqueue_from` 실험의 최고 설정(seed 평균)을 그 실험의 학습 설정 그대로 다시 학습한다.
  조기 중단하지 않으며, 보고서의 '지금 설정' 값이 된다. seed가 `min_seeds`보다 적은 기록만 있는 대상은 그 대상만
  seed 1개 기록으로 대신한다(12-21부터 대상별: 다른 대상에 seed 2개 기록이 있어도 이 대상의 기록을 잃지 않음).
- trial은 지표와 학습 기록만 남긴다(가중치·예측 파일 없음). trial 결과는 study 표시(`hpo:<이름>`)가 붙어 보고서 본표와
  최고 기록에서 빠진다. 검증 run 하나로 많은 설정을 고른 값이라 낙관적이기 때문이다. 상위 설정은 `ald-hpo top`으로
  seed 3개 · 교차검증 분할에서 다시 학습해 판정한다(`--split configs/splits/cv1.yaml`).
- 보고(`work/reports/hpo_<이름>.txt`, 대시보드 `/api/report`): 완료 trial 수별 최고 기록과 기대 최고치(그 수만큼만
  돌렸다면 기대되는 최고값, Dodge et al. 2019), 포화 판정, fANOVA 설정 중요도, 상위 trial. seed 표준편차는
  `ald-hpo reference`가 남긴 `work/hpo/reference.json`에서 읽는다.
- 가상 센서 0.5초 조합은 공정 전체 모델을 사이클 밖 MAE로, 사이클 전용 모델을 사이클 안 MAE로 따로 탐색한다.
  조합의 MAE가 두 부분의 행 가중 합이므로 두 탐색이 함께 조합을 최적화한다.
- **0.5초 조합 실측 (12-22, `pairs.py`)**: 학습 없이 저장된 검증 예측(`predictions_val.parquet`)으로 조합 오차를 잰다.
  단위는 검증 run(지금 = 기록 run, 새 = 상위 5개 확정 최고)과 교차검증 5묶음(`_cv<k>_cur` · `_cv<k>_best`)이고, 사이클 전용 · 공정 전체
  모델의 지금 · 새 설정 네 조합을 같은 window에서 잰다(설정마다 window 길이가 달라 run 앞부분이 다르므로, 모든 파일에 있는 window만).
  seed는 window별 오차를 평균한다(예측 평균이 아니라 앙상블이 아님). 판정과 같은 척도로, 묶음별 변화의 평균을 쓴다.
  교차검증을 한 모든 탐색 · 전파 대상은 묶음마다 run별 오차도 남겨, 한 묶음의 결과가 run 하나(예: 이상 run 57) 때문인지 보인다.
  실험실 서버가 켜질 때와 실험이 끝날 때마다 뒤에서 다시 계산하고(바뀐 파일의 단위만), 결과는 `work/hpo/pairs.json`과
  `work/reports/pairs_05s.txt`(서버의 결과 파일 목록). 바로 다시 계산: `ald-hpo pairs` (`--force`면 전부).
  채택 판단 카드의 '저장된 예측으로 본 것'에 이 탐색을 채택했을 때의 조합 변화(상대 모델은 지금 쓰는 설정)와 run 하나가 좌우한 묶음이 나온다.

**대시보드에서 하기** (실험실 서버 `scripts/lab.sh` → 실험 운영, 8장)

쓰는 순서는 넷이다. ① 넣기 ② 지켜보기 ③ 확정 ④ 교차검증과 채택. 채택이나 보류 뒤에는 2단계의
⑤ 설정 전파와 ⑥ 신호 묶음 빼기(P1), 미래값 예측은 ⑦ 방식 비교(2단계 P3 · 3단계 N2)가 이어진다.

- **① 넣기**: 실험 넣기 · 대기열 → 직접 고르기 → **극한 탐색** 탭에서 탐색을 체크하고 넣는다(체크한 순서대로, 체크 옆 숫자).
  실험 종료 보고에 제안이 있으면 **다음 실험 제안**에서 체크한 것만 넣어도 된다. GPU는 위쪽 막대의 '새 실험 GPU'.
  멈추거나 취소한 탐색도 다시 넣으면 이어서 돈다.
- **② 지켜보기**: 진행 현황의 실험 일정과 실험 넣기 · 대기열의 대기열 시간표 · 대기열 목록. 항목마다 trial 또는 작업 수, 시작 예상과
  끝 예상 시각, 계산 근거(같은 기준 실험 탐색의 속도, 같은 설정이 실제로 걸린 시간, 기록의 학습 시간 등)가 붙는다. 길이를 모르는 항목 뒤의 시각은 비워 둔다.
  기록의 학습 시간으로 잡은 예상(교차검증 · 재현 확인 · 상위 5개 확정)에는 최근 끝난 요청 20건이 예상보다 실제로 몇 배 걸렸는지의
  중앙값(1~3배, 끝난 요청이 3건 미만이면 1배)을 곱한다(`launch.estimate_factor`). 데이터 읽기 · 기준선 · 평가 시간이 학습 시간 밖이라
  12-20 교차검증 3건은 예상의 1.2~1.8배 걸렸다. '실험 넣기'의 교차검증 표와 '결정할 일'의 제안 시간도 같은 배수를 쓴다.
  같은 설정이 이미 돈 적이 있으면 그 실제 시간을 쓴다(12-25, `hpo.setting_minutes` · `round_minutes` · `fcx_minutes`). 교차검증 · 설정 전파 ·
  P1 · 미래값 비교는 같은 탐색 · 같은 설정(지금 또는 채택)으로 끝난 요청의 시간을 GPU 한 바퀴(작업 수 ÷ GPU 수, 올림) 단위로 나눠 쓰고,
  새 탐색은 같은 기준 실험(base)으로 끝난 탐색들의 trial당 시간(탐색마다 trial 평균 ÷ 작업자 수, 12-26부터 중앙값이 아닌 평균)의 중앙값을 쓴다. 이렇게 잡은 요청에는 `estimate_wall`이 붙어 그 시간이
  그대로 쓰이고 위 배수 계산에서 빠진다. 12-25에 끝난 대기열은 채택한 설정이 기록 설정보다 느려(APC 미래값은 요청 하나에 20분 대 69분)
  기록 시간으로 잡은 예상보다 약 8시간 늦게 끝났다.
  대기 중인 것은 **먼저**(실행 중인 것 바로 다음으로) · **빼기**, 실행 중인 것은 **중지**(한 번 더 눌러 확인).
- **결과 읽기** (탐색 결과 화면). 결과는 누적 기록의 지금 설정과 비교한다.
  - 기록: 누적 기록에서 지금 설정의 seed 평균(탐색 전 기준). 처음 볼 때 누적 기록에서 자동으로 계산해
    `work/hpo/reference.json`에 저장한다.
  - 탐색 최고: trial 하나(seed 1개) 값이라 흔들림이 크다. 기록 대비 %(음수가 나아진 것)와 '확정 전'이 붙는다.
  - 확정: **③ 상위 5개 확정**으로 상위 5개 설정을 seed 42 · 43 · 44로 다시 학습한 결과 중 가장 좋은 설정의 seed 평균.
    이것이 결론이다. window 길이가 다른 설정은 실험이 따로 만들어진다.
  - 판단 불가 · 편차 N%: 최고 trial의 개선이 seed 편차 2배보다 작아 확정하지 않은 탐색. 개선 작음: 5%보다 작음.
  - 다시 탐색으로 바뀜: 같은 대상 · 기준 · 지표를 다시 탐색(`x1r_` 등)한 첫 탐색. 참고로만 흐리게 보인다.
- 실패한 trial이 있으면 탐색 결과의 "자세히"에서 trial마다 원인, 오류 문구, 메모리와 시간을 정하는 설정을 본다.
  'attention 점수 한 층 X GiB'는 batch × head × patch 수² × 4바이트다(patch 수는 끝에 덧대는 1개 포함).
- **GPU 메모리 부족**: 학습 중 메모리가 모자라면 batch를 2, 4, 8조각으로 나눠 계산하고 기울기를 더해 한 번에 갱신한다.
  실효 batch는 탐색이 고른 값 그대로다(BatchNorm 통계만 조각별). 검증과 예측은 batch를 반으로 줄인다. 대신 느리므로
  탐색 파일의 `train.max_minutes`(기본 120분)를 넘으면 그때까지의 최고 epoch로 끝낸다(학습 상태 TIME_LIMIT).
- 탐색 설정 파일(`configs/hpo/*.yaml`)은 실행을 시작할 때 읽는다. 대기 중에 파일을 고치면 다시 넣지 않아도 반영된다.
- **데이터 조건 (12-14)**: 누적 기록이 있는 탐색(`enqueue_from`)은 기록 run이 실제로 쓴 실험 파일(입력 세트, 구간, 학습 기본값)로
  학습한다. 대시보드에서 입력 세트를 하나 골라 돌린 run은 그 세트를 실험의 기본값으로 넣기 때문에, configs의 기준 파일로 탐색하면
  지금 설정 trial이 기록보다 23~43% 나빴다. 어느 파일로 돌았는지는 보고서의 [데이터 조건]과 `work/hpo/<이름>/data_source.json`.
  누적 기록은 run마다 실제 입력 세트 이름(`inputs`)을 남기고, 기준점은 입력 세트가 다르면 따로 묶는다.
- **③ 자동 확정**: 탐색 파일의 `confirm: {k: 5, seeds: [42, 43, 44], min_gain_pct: 5}`가 있으면, 탐색이 끝났을 때 최고 trial이
  기록보다 max(5%, seed 편차 2배) 넘게 나으면 상위 5개 확정이 다음 차례로 들어간다. 판단은 보고서 [자동 확정]과 `auto_confirm.json`.
- **④ 교차검증 확인**: 지금 설정과 탐색 최고 설정(확정했으면 그 설정)을 교차검증 5묶음(`split_v2_cv1~5`) × seed 3개로 다시 학습한다
  (요청 10건, 기록 run의 데이터 조건, 기록 run이 쓴 입력 세트 하나만). 확정 결과가 기록보다 나은 탐색에만 넣을 수 있다. 직접 고르기 → **교차검증** 탭에서 탐색마다
  **넣기** 또는 **안 넣은 N개 모두 넣기**(가상 센서 먼저), 또는 실험 종료 보고의 제안으로 넣는다. 5묶음이 끝나면 결정할 일에
  **채택 판단** 카드가 올라온다(4묶음 이상에서 낫고 평균도 나으면 채택 권장). **채택** · **보류** · **다시 확인 · seed 2개 더**(seed 45 · 46,
  요청 10건, 끝나면 seed 5개로 다시 판정). 결정은 `work/lab/decisions.jsonl`에 남고 다음 제안에 반영된다.
  터미널: `ald-hpo cvcheck <탐색 파일> --submit`.
- **⑤ 설정 전파** (2단계, 12-21): 채택한 탐색의 설정을 같은 계열의 다른 대상에 써 본다. 이름은 `<탐색>_sp_<대상>`,
  대상마다 요청 10건(그 대상의 지금 설정과 전파할 설정, 교차검증 5묶음 × seed 3개, 그 대상 기록 run의 데이터 조건과 입력 세트).
  판정 규칙은 ④와 같고, 5묶음이 끝나면 결정할 일에 대상마다 **전파 판단** 카드가 올라온다(**채택** · **보류** · **다시 확인**).
  실험 종료 보고의 제안(`action: {kind: spread, pairs: {<탐색>: [대상, …]}}`)으로 넣는다. 탐색을 채택해야 넣을 수 있고
  보류한 탐색은 전파하지 않는다. 진행 현황의 교차검증 칸에 '전파' 줄로, 실험 일정에는 그 탐색의 줄에 보인다.
- **⑥ 2단계 P1 · 신호 묶음 빼기**: 기록의 입력 세트와, 그 세트에서 신호 묶음을 하나씩 뺀 세트를 같은 설정으로 학습한다
  (`<탐색>_p1`, 요청 1건, seed 42 · 43, 검증 run). 설정은 채택한 탐색이면 새 설정, 보류한 탐색이면 지금 설정이다.
  묶음은 컬럼 사전의 group과 role로 나눈 9개다.

  | 묶음 | 컬럼 사전 기준 | 컬럼 수 |
  | --- | --- | --- |
  | 압력계 | group pressure (설정값 제외) | 9 |
  | 온도 실측 | group temperature, role measurement | 30 |
  | 히터 출력 · 온도 제어 | group heater_power, 그리고 group temperature의 role command | 15 |
  | 가스 유량 | group gas_flow (설정값 제외) | 19 |
  | 밸브 | group valve | 35 |
  | RF | group rf (설정값 제외) | 9 |
  | APC | group exhaust_control (설정값 제외) | 1 |
  | 레시피 설정값 | role setpoint 전부 | 23 |
  | 보조 계측 | 그 밖(line heater, gas line 압력, 냉각수, leak check, loading area, 미분류) | 59 |

  미래값 예측은 대상 자신의 과거값을 빼지 않는다. 빼도 입력이 같은 묶음(입력에 없거나, 가상 센서에서 대상과 같은 계열이라
  이미 빠진 묶음. 예: VG11 가상 센서의 압력계)은 건너뛰고 그 칸은 '-'다. 판정은 기록 입력 대비 오차 변화로 한다.
  +max(5%, 기준 세트 seed 편차 2배)보다 크면 '빼면 나빠짐'(필요한 묶음), 그만큼 줄면 '빼면 좋아짐', 그 안이면 '차이 작음'.
  진행 현황의 '2단계 P1' 칸(대상 × 묶음)과 탐색 결과 "자세히"의 P1 표에서 본다. 제안은
  `action: {kind: ablation, studies: [...]}`이고, 탐색의 채택이나 보류가 정해져야 넣을 수 있다.
  설정 전파와 P1 run은 탐색 표시(`hpo_sp:<탐색>`, `hpo_p1:<탐색>`)가 붙어 누적 기록의 본표에 들어가지 않는다.
- **⑦ 미래값 예측 방식 비교** (2단계 P3 · 3단계 N2, 12-22): 미래값 예측 대상마다 같은 설정 · 같은 seed 4개(42~45)로
  1초 기준(`1s`, 지금 방식), 0.5초 원본(`05`), 0.5초 사이클 전용(`05cyc`, window 끝이 사이클 안인 것만 학습),
  미래 step 계획값(`plan`, 모델 params `plan: true`)을 학습한다. 이름은 `fcx_<대상>_<cur|best>[_cv<k>]_<방식>`, 방식 하나에 요청 1건.
  설정은 채택한 탐색이면 새 설정(`best`), 보류했거나 확정 개선이 없으면 지금 설정(`cur`), 탐색하지 않은 대상은 그 대상 기록 run의
  설정이다. 교차검증 중이거나 확정 개선의 결정을 기다리는 대상은 결정한 뒤에 넣을 수 있다.
  - 채점(`pairs.py`, 학습 없음): P3는 0.5초 원본값으로 잰다. 1초 window는 같은 정보로 끝나는 0.5초 window로 옮기는데, 어느 행인지는
    예측 시점마다 0.5초 원본 두 값의 평균이 그 1초 정답과 같아지는 위치(묶음 끝 행에서 0~3행)로 찾는다. 그래서 세 방식이 같은 window,
    같은 예측 시간, 같은 정답이다. 0.5초 사이클 전용은 사이클 안 시점은 사이클 전용 모델, 밖은 0.5초 원본 모델이다.
    N2는 두 방식 모두 1초라 모두에게 있는 1초 window에서 잰다.
  - 1초 값 채점(12-25, `pairs.fcx_bins`, 결과 블록 `bins`, 칸의 열 '0.5초 원본 · 1초 값으로 잼'): 0.5초 모델이 1초 묶음 안 두 행
    (r-1, r)에 낸 예측의 평균을 그 묶음의 1초 정답(두 원본 값의 평균)과 비교하고, 1초 기준은 같은 묶음의 1초 예측을 그대로 쓴다.
    0.5초 원본값 채점에는 1초 묶음이 0.5초 사이의 변동을 담지 못해 생기는 차이가 들어가므로(12-25 검증 run에서 같은 1초 모델의
    오차가 원본값에서 1.1~3.5배), 모델이 더 잘 배웠는지는 이 채점으로 본다. 0.5초 원본 run이 있으면 따로 넣을 것 없이 같이 계산된다.
  - 판정: 1초 기준 대비 seed 평균 오차 변화. 검증 run에서는 ±max(5%, 두 방식 중 큰 seed 편차의 2배) 밖이면 좋아짐 · 나빠짐,
    안이면 차이 작음. 교차검증 5묶음이 모두 있으면 4묶음 이상에서 낫고 평균도 나으면 좋아짐, 1묶음 이하이고 평균이 나쁘면 나빠짐.
  - 미래 step 계획값: 학습 run으로 만든 step 일정(`StepSchedule`)에서 지금 시점과 각 예측 시점 step의 레시피 평균값(1 + 예측 시간 수).
    실제 미래 trace는 쓰지 않는다. 딥러닝은 대상의 RevIN 통계로 정규화해 마지막 행에서 flatten head에 이어 붙이고(`SeriesModel`),
    고전 모델은 같은 값을 특성으로 받는다. 모델 패키지에는 `schedule.json`이 같이 들어간다.
  - 제안: `action: {kind: fcx, variants: [05, 05cyc]}`(P3), `{kind: fcx, variants: [plan]}`(N2), 선택으로 `targets`, `folds`.
    교차검증은 `folds: [1, 2, 3, 4, 5]`로, 묶음마다 1초 기준과 방식을 같은 묶음 분할(`split_v2_cv<k>`)로 학습한다(대상 하나에 방식당 요청 5건 + 1초 기준 5건).
    1초 기준은 두 제안이 같이 쓰므로 함께 넣으면 한 번만 들어가고, 넣기 버튼의 합계와 일정 미리보기도 한 번만 센다.
    예상 시간은 같은 대상 · 설정 · 방식이 실제로 걸린 한 바퀴 시간, 없으면 같은 대상 1초 기준의 시간 × 방식 배수, 그것도 없으면 그 탐색의
    교차검증 시간 × 방식 배수(여기까지는 ②의 배수를 곱하지 않음), 끝으로 기록의 학습 시간(탐색이 없는 대상은 미래값 탐색들의 중앙값)
    × 방식 배수 × ②의 배수. 어느 경우든 seed 4개를 GPU 수로 나눈 횟수를 곱한다. 방식 배수는 12-24 실측으로 0.5초 원본 1.1,
    사이클 전용 0.9, 계획값 1.0(12-22에는 1.5 · 1.2 · 1.05로 잡았다).
  - 결과: 진행 현황의 '미래값 예측 방식 비교' 칸(대상 × 방식, 칸에 마우스를 올리면 오차 값과 사이클 안 · 밖 변화)과
    `work/reports/pairs_05s.txt`의 '미래값 예측 비교'. 실험 일정에는 '미래값 비교 (P3 · N2)' 한 줄로 보인다.
    run에는 탐색 표시(`hpo_fcx:<대상>`)가 붙어 누적 기록의 본표에 들어가지 않는다.
- 보고서 다시 만들기는 요청 하나에 20분, 결과 정리 스크립트는 하나에 30분까지만 기다리고 넘으면 멈춘 뒤 다음 요청으로 간다
  (12-04에 작업자가 보고서를 기다리며 17시간 멈춘 일).
- 보고서 [메모리·시간]: batch를 조각내 학습한 trial 수와 trial 시간 제한에 걸린 trial 수.
- **보고서**(`hpo_<이름>.txt`)는 실행 중에도 링크를 누르면 탐색 기록으로 다시 쓴다. 지금 설정 trial(탐색 첫 trial,
  기록의 설정을 그대로 재현)과 기록의 비교, [지금 설정 trial 비교], [재현 실험], [실패]는 보고서에만 나온다.
- 재현 실험(`<탐색>_refcheck`, 기록 run의 실험 파일 그대로 일반 학습 경로로 기록 seed와 탐색 seed를 다시 학습)은 진단용이라
  화면 버튼이 없다. 이미 넣은 것은 대기열과 실험 일정에 보이고, 다시 넣을 때는 `POST /api/hpo/refcheck {name}`.
- 보기 전용 주소(`ALD_DASHBOARD_RUN=0`)에서는 그림, 표, 보고서 링크만 보인다(버튼 · 의견 칸 없음).
- 터미널: `ald-queue list`(실행 순서대로, 예상 남은 시간), `ald-queue cancel <id>`, `ald-queue next <id>`(먼저 실행).

## 11. 장기 예측 L 트랙 (12-26)

미래값 예측을 1 · 5 · 10 · 30분 뒤로 넓힌다. 순서는 L0 평가 틀 · 기준선, L1 PatchTST 편차 예측 · 여러 해상도 입력,
L2 공정 진행 시간축 · step 시간표 예측, L3 다른 run에서 가져오기 · 사전학습 시계열 모델이다
(계획 파일 `configs/plan/next_experiments.yaml`의 L 카테고리).

- **L0 실험 파일** `configs/experiments/l0_long_baselines.yaml`(study `long_l0`, 작업 56개, seed 1개, 모두 CPU): 8개 대상마다
  현재값 유지, 레시피 평균(실제 step 시각, 참고), 레시피 일정 평균, 편차 유지(계획 일정 `offset_plan`, 실제 일정 `offset_actual` 참고),
  궤적 완성, LightGBM(잎 최소 샘플 20). 화면 제안 `action: {kind: experiments, names: [l0_long_baselines]}`으로 넣고,
  한 번 끝나면 제안 칸이 '끝남'으로 바뀐다. 보고서 제안으로 넣은 실험은 제안의 예상 시간(`hours`)이 대기열 시간표에 그대로 쓰여
  뒤 요청의 시각도 이어서 나온다(끝난 요청으로 예상 시간을 보정하는 계산에는 넣지 않음).
- **편차 유지**(`models/classic.py` `Offset`): 그 시점 step의 레시피 평균에 지금 편차의 일부를 더한다. 편차는 대상 값 - 레시피 평균이고,
  특성은 window 마지막 행의 편차와 window 평균 편차 두 개다. 남기는 비율은 거리마다 학습 run으로 절대 오차가 가장 작게(IRLS) 맞추고,
  그 사이에 step이 바뀌는 시점과 안 바뀌는 시점을 따로 맞춘다(한쪽이 200개 미만이면 합쳐서). `timing: plan`은 학습 run의 보통 step
  길이로 미래 step을 추정하고, `timing: actual`은 trace의 실제 미래 step을 쓴다(참고, 실제로는 미리 알 수 없음).
- **궤적 완성**(`Analog`): 같은 step 안에서 step 안 위치, 편차 두 개, run 시작부터 지난 분이 가까운 학습 window를 KD-tree로 찾고,
  run마다 하나씩 16개의 미래값 중앙값에 지금과 이웃의 편차 차이 중 남는 부분을 더한다. 남기는 비율은 학습 run을 둘로 나눠 서로 맞춘다.
  학습에 없는 step은 레시피 일정 평균. 기억(최대 100만 window)은 `analog.npz`로 저장되어 모델 패키지에도 들어간다.
- 두 기준선 모두 예측 시점 뒤의 값을 읽지 않는다(`timing: plan`, window 끝 뒤의 신호 · 레시피 평균 · step을 바꿔도 예측이 같은지 테스트).
  대상 자신의 과거가 필요해서 가상 센서에는 쓸 수 없다(설정 검사에서 막음).
- **채점**: 모든 거리를 30분 뒤가 run(끊김 구간) 안에 있는 시점에서만 잰다. 거리마다 MAE 외에 `metrics_validation.json`에
  `p90_by_horizon`(절대 오차의 90번째 백분위)과 `by_horizon_step`(그 사이 step이 바뀐 시점 · 안 바뀐 시점의 MAE, 바뀐 비율)이 남는다.
  `results.csv` 열은 그대로다. run 끝 30분이 빠지므로 1분 숫자를 이전 1분 실험과 바로 비교하지 않는다.
- **결과 화면**: 진행 현황의 '장기 예측 L0 · 거리별 오차' 칸. 대상마다 그림 하나(가로 = 거리, 세로 = 레시피 일정 평균을 100으로 둔 오차,
  점선 = 미래 step 시각을 아는 참고, 160 넘는 점은 위쪽 끝의 빈 점, 점에 마우스를 올리면 MAE)와 접힌 표(거리마다 가장 나은 방법,
  step이 바뀐 비율, p90). study 표시가 있어 누적 기록의 본표에는 들어가지 않는다.
- **사이클 · step 평균 채점**은 L2로 미룬다. 미래 사이클의 모든 행을 예측해야 하는데 지금 모델은 정해진 거리만 낸다.

**L1 · PatchTST + 편차 학습 · 다중 해상도** (12-26 코드 준비, 실행 제안은 L0 결과 뒤 종료 보고에서)

- **실험 파일** `configs/experiments/l1_long_patchtst.yaml`(study `long_l1`, 작업 96개, seed 2개): L0과 같은 분할 · 1초 · window 192 ·
  거리라서 채점 시점이 같다. 현재값 유지와 레시피 일정 평균(= 100)을 CPU로 다시 재고, PatchTST(신호 혼합, patch 16초, 층 6, MAE 손실,
  최소 30 epoch) 다섯 가지를 비교한다: 그대로(`patchtst_l1`), RevIN 끔(`_norevin`), 편차 학습(`_dev`), 다중 해상도 + run 요약(`_multi`),
  둘 다(`_both`). 대시보드 폼의 PatchTST 칸에도 같은 세 설정이 있다(미래값 예측일 때만 보임).
- **편차 학습** `residual: schedule`(기법 3): 정답을 레시피 일정 평균(L0의 `schedule`, 학습 run의 레시피 평균과 보통 step 길이,
  지금까지의 step만 씀)과의 차이로 바꾸고 그 표준편차로 나눠 학습한다. 입력 끝에 '지금 편차' 신호(대상 값 - 그 시점의 레시피 평균)
  한 칸을 더하고, 모델의 대상 칸을 그 신호로 둔다. 그래서 RevIN이 편차 기준으로 정규화 · 복원하고 수준은 레시피가 맡는다
  (11월에 RevIN이 window마다 수준을 지워 APC · VG11 먼 거리가 나빴던 문제). 예측 = 레시피 일정 평균 + 모델 출력 × 표준편차.
  패키지에는 `template.parquet`, `schedule.json`, `residual_scale`이 같이 저장되어 `ald-predict`와 시험 run 평가가 같은 식으로 계산한다.
- **다중 해상도** `multires_seconds: "10·60"`(기법 4): window 끝까지의 10초 · 60초 이동 평균을 그 간격으로 192개씩 더 본다
  (같은 192개로 32분 · 3.2시간). run 시작이나 시간 끊김 앞은 읽지 않고 구간의 첫 행에서 멈춘다(가장 이른 값 반복).
  묶음마다 같은 구조의 backbone을 하나씩 따로 두고 표현을 이어 붙여 head에 넣는다. 학습 시간은 묶음 수만큼 늘어난다(약 3배).
  값은 쉼표 없이 `·`로 적는다(폼이 쉼표에서 값을 나눔). `none`은 끔.
- **run 요약** `run_summary: true`: window 마지막 시점의 run 경과 시간, 사이클 진행 시간, 지금 step 경과(분, log), 학습 run 기준으로
  지금 step에 남은 시간(분, log) 네 값을 flatten head에 넣는다(head `auto`이면 flatten).
- 입력 배치는 `[신호 C | 계획값 P | run 요약 S | 10초 묶음 C | 60초 묶음 C]`이고 window는 GPU에서 매번 모은다(`WindowSet.gather`).
  미래 step 계획값(`plan`)과는 같이 쓰지 않고, 가상 센서에는 쓸 수 없다(설정 검사에서 막음).
- **미래를 읽지 않음**: 테스트(`test_long_horizon_patchtst_learns_the_recipe_deviation_with_long_windows`)가 window 끝 뒤의 신호 · step ·
  사이클 표시를 바꿔도 예측이 같은지, 패키지로 다시 예측해도 같은지 확인한다.
- **결과 화면**: 진행 현황의 '장기 예측 L1 · PatchTST 기법별 오차' 칸(대기열에 넣은 뒤부터 보임). 대상마다 그림 하나(레시피 일정 평균 = 100,
  점선 = 거리마다 가장 나은 L0 기준선, 점에 마우스를 올리면 MAE와 그 기준선 이름)와 접힌 표(거리마다 가장 나은 PatchTST와 L0 최선).
- **새 방법 후보**: L0 ~ L3 밖의 아이디어는 계획 파일의 `L+` 항목(먼 미래 예측 새 방법 후보)에 쌓고, 종료 보고마다 결과에 맞는 것을 골라 제안한다.

**구간 예측 · 90% 범위** (12-26 코드 준비, `L+` 후보 중 첫 번째, 다시 학습하지 않음)

- **무엇**: 예측 한 점 대신 '30분 뒤 값이 이 범위 안에 90%로 들어온다'는 범위를 낸다. `ald_lab/intervals.py`가 작업마다 저장된
  검증 예측(`predictions_val.parquet`, 원래 단위)에서 계산한다. 학습도 GPU도 쓰지 않고 대기열에 영향이 없다.
- **방법**: 범위 = 예측 + 검증 오차(실측 - 예측)의 5% ~ 95% 구간(split conformal, 유한 표본 순위 `floor((n+1)·0.05)` ·
  `ceil((n+1)·0.95)`). 사이클 안 · 밖은 오차 크기가 달라서 window 끝의 `in_cycle`로 나눠 따로 맞춘다(한쪽이 200개 미만이면 합침).
- **채점은 run 단위**: 검증 run 하나를 빼고 나머지 run으로 맞춘 범위를 뺀 run에서 잰다(11번). 같은 window로 맞추고 재면 포함률이
  늘 90%로 나와 의미가 없기 때문이다. 거리마다 포함률(window 가중), 가장 낮은 run의 포함률과 그 run(`worst_run_id`), 평균 폭(전체 · 사이클 안 · 밖),
  나누지 않은 범위의 포함률 · 폭이 `intervals_validation.json`에 남는다. 패키지와 새 CSV용 범위는 검증 run 전체로 맞춘다.
- **언제 계산**: 새 작업은 학습 끝에 바로(`train.log`에 가장 먼 거리의 폭 · 포함률 한 줄). 그 전 작업(L0 등)은 대시보드가 화면을
  새로 고칠 때마다 3초씩 이어서 채운다(작업 하나 약 0.2초, 한 번 계산하면 저장된 파일을 읽음). 예측 파일이 바뀌면 다시 계산한다.
- **결과 화면**: 진행 현황의 '장기 예측 · 90% 범위' 칸. L1에 결과가 있으면 L1 PatchTST 기법별, 없으면 L0 기준선별. 대상마다 그림 하나
  (가로 = 거리, 세로 = 레시피 일정 평균의 범위 폭을 100으로 둔 폭, 점에 마우스를 올리면 폭 · 포함률 · 가장 낮은 run)와 접힌 표
  (거리마다 포함률 85% 이상인 것 중 가장 좁은 방법, 사이클 안 · 밖 폭, 가장 낮은 run이 80% 미만이면 그 run 번호).
  포함률이 85% 미만인 곳은 상태 표시에 개수로 나온다. 저장 파일에 형식 번호(`version`)가 있어 형식이 바뀌면 다시 계산한다.
- **패키지 · 새 CSV**: `ald-export-model`이 `intervals_validation.json`을 같이 넣고(없으면 그때 계산), `ald-predict` 출력에
  거리마다 `low_+<h>s` · `high_+<h>s` 열이 붙는다(그 행의 사이클 안 · 밖 범위).
- **한계**: 검증 run 11개의 오차 분포를 그대로 쓰므로, 검증 run에 없던 상태(이상 run 등)에서는 범위가 맞지 않을 수 있다.
  run마다 포함률이 크게 다르면(가장 낮은 run) 범위를 run 상태에 맞춰 넓히는 방법(분위수 손실, 이전 run 상태)이 다음 단계다.

## 12. 지켜야 할 것

- 모델·하이퍼파라미터 선택은 검증 run으로만 한다. `ald-final-test`는 최종 후보가 정해진 뒤 한 번만 쓴다.
- 분할은 run 단위(`split_v2`: 학습 51 / 검증 11 / 시험 11, 071 제외)이고 정규화 통계는 학습 run으로만 계산한다.
- window는 시간 끊김(079의 4초 등)을 넘지 않는다.
- `work/` 아래 파일(정리된 데이터, 모델, 예측)은 회사 데이터이므로 외부로 보내지 않는다. 공유는 `summary.md`만.
