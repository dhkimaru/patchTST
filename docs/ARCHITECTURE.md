# 코드 구조

README의 [전체 구조](../README.md#전체-구조)에서 한 단계 들어가, 파일 단위로 무엇이 무엇을 넘기는지 보여 준다.
구조는 세 수준으로 나눠 그린다.

| 수준 | 무엇을 보나 | 어디에 |
|---|---|---|
| 시스템 | 구성요소 7개와 그 사이에 오가는 것 | README [전체 구조](../README.md#전체-구조) |
| 파일 | 학습 파이프라인, 실험 반복 | 이 문서 |
| 함수 | 명령별 함수 호출 그림 | 보고서의 Code Flow Chart 탭 (`report/codemap.py`가 `src/ald_lab/`을 읽어 자동으로 그림) |

함수 수준은 손으로 그리지 않는다. 코드에서 자동으로 만들어야 코드가 바뀌어도 그림이 틀리지 않는다.
이 문서의 그림은 Mermaid 글이라 여기서 바로 고치면 되고, GitHub이 그려 준다. 점선 테두리는 서버에만 있는 데이터다.

## 1. 학습 파이프라인 — `ald-train` 한 번

```mermaid
flowchart TB
    yaml[/"실험 YAML<br/>configs/experiments/"/]
    raw[("원본 CSV")]
    config["config.py<br/>job 목록으로 펼치기"]

    subgraph runner["runner.py"]
        prepare["prepare.py<br/>run → 배열 (한 번 만들고 캐시)"]
        windows["windows.py<br/>정규화 · window (대상마다)"]
        model["models/deep.py<br/>모델 만들기 (job마다)"]
        trainer["trainer.py<br/>학습 · 조기 종료 (job마다)"]
        evaluate["evaluate.py<br/>검증 run 평가 (job마다)"]
        summ["summarize()<br/>seed 평균 · 대상별 순위"]
    end

    cache[("work/prepared/")]
    out[("work/experiments/")]

    yaml --> config
    config -->|"job 목록, 기준선 먼저"| prepare
    raw -->|"trace"| prepare
    prepare -->|".npy 캐시"| cache
    prepare -->|"Bundle"| windows
    windows -->|"WindowSet (GPU)"| trainer
    model -->|"SeriesModel"| trainer
    trainer -->|"학습된 모델"| evaluate
    evaluate -->|"job 결과"| summ
    evaluate -->|"jobs/: model.pt · 지표"| out
    summ -->|"summary.md · results.csv"| out

    classDef serverOnly stroke-dasharray: 5 4
    class raw,cache,out serverOnly
```

- 실험 YAML 하나가 대상 × 하이퍼파라미터 조합 × 입력 세트 × seed의 job 목록으로 펼쳐진다 (`config.expand_jobs`).
- 기준선 job(현재값 유지 · 레시피 평균)을 먼저 돌리고, 나머지 job은 GPU마다 작업자 프로세스 하나가 나눠 받는다 (`runner.run_experiment`, `runner._run_parallel`).
- 그림은 딥러닝 job의 경로다. Ridge · LightGBM은 `models/classic.py`를 쓰고 `trainer.py`를 거치지 않는다.
  두께(VM) 과제는 이 경로 대신 `training/vm.py`에서 run 단위 leave-one-out으로 돈다.
- 정규화 통계, 레시피 평균, 복사본 판정은 모두 학습 run에서만 계산한다.
- 시험 run은 이 흐름에서 열지 않는다. 후보가 정해진 뒤 `ald-final-test`(`runner.run_final_test`)가 한 번 연다.
- 결과 폴더의 파일 목록은 [`TRAINING.md`](TRAINING.md) 5장에 있다.

## 2. 실험 반복 — 모델 선정 단계

```mermaid
flowchart TB
    dash["실험실 대시보드<br/>server.py · 실험 운영 화면 report/ops.py"]
    board["결정 · 보고 · 설정<br/>board.py"]
    queue["대기열 · 작업자<br/>launch.py"]
    train["ald-train · ald-hpo<br/>학습 · 극한 탐색"]
    ledger["누적 기록<br/>ledger.py"]
    stages["모델 선정 단계<br/>stages.py"]

    dash -->|"요청 YAML (양식 · 계획서 .md/.yaml · 제안)"| queue
    dash <-->|"채택 · 보류 · 의견 · GPU 설정"| board
    queue -->|"요청 하나씩"| train
    train -->|"결과 → work/experiments/ · work/hpo/"| ledger
    ledger -->|"모든 job을 한 표로"| stages
    stages -->|"판정 표"| dash
    board -->|"실험 종료 보고 · 제안 (configs/plan/reports)"| dash
```

PatchTST를 먼저 충분히 탐색해 모든 대상에 쓰고, 기준선을 확실히 넘지 못한 대상에만 다른 모델을 쓰는 순서다.

| 단계 | 하는 일 | 코드 |
|---|---|---|
| 1 탐색 | 대표 대상 3개에서 PatchTST 조합을 학습하고, 대상마다 최고 조합을 1.0으로 둔 상대 MAE의 평균으로 순위를 매긴다 | `stages.search_ranking` |
| 2 전체 적용 | 상위 k개 조합을 그 과제의 모든 대상에 seed 여러 개로 학습한다 → `p2_patchtst_all_<과제>` | `stages.stage2_configs` |
| 3 대안 | PatchTST 최고가 기준선보다 seed 표준편차 2배를 넘게 좋지 않은 대상에만 iTransformer · DLinear · LightGBM을 돌린다 → `p3_fallback_<과제>` | `stages.patchtst_first`, `stages.stage3_config` |

- 대시보드의 탐색 양식과 계획서(.md, `planfile.py`)는 둘 다 같은 요청 YAML로 바뀌어 `work/queue/`에 쌓인다.
  작업자 하나가 요청을 차례로 돌리므로 두 요청이 GPU를 나눠 쓰지 않는다.
- LightGBM과의 차이는 판정 표에 참고로만 나오고 판정에는 쓰지 않는다.
- 2 · 3단계는 터미널에서 `ald-queue stage2 --task forecast`처럼 대기열에 넣는다 ([`TRAINING.md`](TRAINING.md) 8장).
- 실험 운영 화면(`report/ops.py`, 그림은 `report/opscharts.py`)은 탐색 현황(`hpo.studies_status`), 대기열, 결정 기록
  (`work/lab/decisions.jsonl`), 실험 종료 보고(`configs/plan/reports/*.yaml`)를 `board.py`로 읽어 그린다.
  0.5초 조합 오차, 교차검증 묶음별 run 오차, 미래값 예측 방식 비교(2단계 P3 · 3단계 N2, `fcx_*` run)는 `pairs.py`가
  저장된 검증 예측으로 계산해 `work/hpo/pairs.json`에 두고(학습 없음),
  실험실 서버가 켜질 때와 실험이 끝날 때마다 뒤에서 갱신한다(`server.Lab.refresh_pairs`, 두 서버가 겹치면 잠금 파일로 한쪽만).
  넣기는 한 번 클릭과 10초 되돌리기(`launch.undo`, 요청의 `not_before`), 결정은 `POST /api/decide`.
