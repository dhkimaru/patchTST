"""구간 예측: 90% ranges from stored validation predictions (ald_lab.intervals) and the 장기 예측 range card."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ald_lab import board
from ald_lab.intervals import (
    FILE,
    MIN_GROUP,
    conformal_bounds,
    interval_summary,
    job_intervals,
    range_columns,
)


def _frame(scales, n=3000, cycle_share=0.6, seed=0, horizons=("60s", "1800s")):
    """Validation predictions of len(scales) runs: residuals t-distributed with the run's scale, 4x wider outside
    ALD cycles, wider at the far distance."""

    rng = np.random.default_rng(seed)
    parts = []
    for k, scale in enumerate(scales):
        cycle = np.zeros(n, dtype=bool)
        cycle[: int(n * cycle_share)] = True
        frame = {"run_id": f"run{k:02d}", "row": np.arange(n), "in_cycle": cycle}
        for i, h in enumerate(horizons):
            pred = rng.normal(0, 1, n)
            spread = np.where(cycle, 1.0, 4.0) * scale * (1 + i)
            frame[f"true_{h}"] = (pred + spread * rng.standard_t(6, n) * 0.5).astype(np.float32)
            frame[f"pred_{h}"] = pred.astype(np.float32)
        parts.append(pd.DataFrame(frame))
    out = pd.concat(parts, ignore_index=True)
    out["run_id"] = pd.Categorical(out["run_id"])
    return out


def test_conformal_range_holds_on_left_out_runs_and_narrows_inside_cycles():
    """Equal-tailed split-conformal ranks, leave-one-run-out coverage near the level, and the cycle groups giving
    narrower ranges than one pooled range at the same coverage."""

    assert conformal_bounds(np.arange(1, 20)) == (1.0, 19.0)  # ranks floor(20 * 0.05) = 1 and ceil(20 * 0.95) = 19
    assert conformal_bounds(np.arange(1, 1000)) == (50.0, 950.0)
    assert conformal_bounds(np.arange(1, 10)) == (-math.inf, math.inf)  # too few for a finite 90% range
    assert all(math.isnan(v) for v in conformal_bounds(np.array([])))

    doc = interval_summary(_frame([1.0] * 8))
    assert doc["runs"] == 8 and doc["groups"] == "in_cycle" and set(doc["by_horizon"]) == {"60s", "1800s"}
    for h, entry in doc["by_horizon"].items():
        assert 0.87 <= entry["coverage"] <= 0.93, (h, entry["coverage"])
        assert entry["worst_run"] <= entry["coverage"]
        assert entry["width_cycle"] < entry["width_other"]
        assert entry["width"] < entry["plain"]["width"]  # the groups narrow the range ...
        assert 0.87 <= entry["plain"]["coverage"] <= 0.93  # ... at the same coverage
        assert set(entry["bounds"]) == {"all", "cycle", "other"} and entry["windows"] == 8 * 3000
        lo, hi = entry["bounds"]["cycle"]
        assert lo < 0 < hi
    assert doc["by_horizon"]["1800s"]["width"] > doc["by_horizon"]["60s"]["width"]

    assert interval_summary(_frame([1.0])) is None  # one run: nothing to leave out
    few = _frame([1.0] * 4, cycle_share=(MIN_GROUP // 8) / 3000)  # under MIN_GROUP cycle windows in every fit
    entry = interval_summary(few)["by_horizon"]["60s"]
    assert entry["bounds"]["cycle"] == entry["bounds"]["all"]


def test_a_run_unlike_the_others_shows_up_as_low_coverage():
    """Coverage is measured on the run left out, so a run whose errors the others do not cover pulls it below the
    level (and the worst run shows it), which a range fitted and scored on the same windows would hide."""

    entry = interval_summary(_frame([1.0, 1.0, 1.0, 1.0, 8.0]))["by_horizon"]["60s"]
    assert entry["worst_run"] < 0.5 and entry["coverage"] < 0.85
    assert entry["worst_run_id"] == "run04" and entry["worst_run_windows"] == 3000  # which run, on how many windows
    assert board.short_run("standard_trace_055") == "055" and board.short_run("run04") == "04"


def test_job_intervals_caches_next_to_the_predictions(tmp_path, monkeypatch):
    job = tmp_path / "job"
    job.mkdir()
    assert job_intervals(job) is None  # no stored predictions
    _frame([1.0] * 4).to_parquet(job / "predictions_val.parquet", index=False)
    doc = job_intervals(job)
    assert (job / FILE).is_file() and doc["source_mtime_ns"] == (job / "predictions_val.parquet").stat().st_mtime_ns
    assert not list(job.glob(".*.tmp"))

    from ald_lab import intervals

    monkeypatch.setattr(intervals, "interval_summary", lambda *a, **k: pytest.fail("recomputed"))
    assert job_intervals(job) == doc  # read back, not recomputed
    monkeypatch.undo()
    import json

    old = {k: v for k, v in doc.items() if k != "version"}  # a file kept by the first version (no run names)
    (job / FILE).write_text(json.dumps(old), encoding="utf-8")
    assert job_intervals(job)["version"] == intervals.VERSION
    _frame([3.0] * 4, seed=1).to_parquet(job / "predictions_val.parquet", index=False)
    wider = job_intervals(job)  # the predictions changed: computed again
    assert wider["by_horizon"]["60s"]["width"] > 2 * doc["by_horizon"]["60s"]["width"]

    pred = np.array([1.0, 2.0])
    low, high = range_columns(wider, "60s", pred, np.array([True, False]))
    bounds = wider["by_horizon"]["60s"]["bounds"]
    assert low.tolist() == pytest.approx([1.0 + bounds["cycle"][0], 2.0 + bounds["other"][0]])
    assert high.tolist() == pytest.approx([1.0 + bounds["cycle"][1], 2.0 + bounds["other"][1]])
    assert range_columns(wider, "999s", pred, np.array([True, False])) is None


def test_long_range_card_draws_each_method_against_the_recipe_schedule_range(tmp_path, monkeypatch):
    """The 90% range card of 장기 예측: widths indexed to 레시피 일정 평균's range (= 100), the narrowest method whose
    coverage held at each distance (not the reference given the future step times), a flag for low coverage, and the
    L1 variants once L1 has stored predictions. No card before any job has stored predictions."""

    from ald_lab.report import ops

    def runs(base, stamp, scales, seed):
        exp = tmp_path / "experiments" / base / stamp
        rows = []
        for i, (label, run_scales) in enumerate(scales.items()):
            job = f"VG11__{label}"
            (exp / "jobs" / job).mkdir(parents=True)
            _frame(run_scales, n=1500, seed=seed + i).to_parquet(exp / "jobs" / job / "predictions_val.parquet", index=False)
            rows.append({"base": base, "stamp": stamp, "status": "완료", "job_status": "ok", "target": "VG11",
                         "unit": "Torr", "label": label, "mae": 1.0, "mae_60s": 1.0, "mae_1800s": 2.0,
                         "exp_dir": str(exp), "job_id": job})
        return rows

    l0 = runs(board.LONG_EXPERIMENT, "20261227-010000",
              {"schedule": [2.0] * 5, "offset_plan": [1.0] * 5, "template": [0.5] * 5,
               "persistence": [1.0, 1.0, 1.0, 1.0, 8.0]}, seed=10)
    assert board.long_range_rows(pd.DataFrame(l0[:0])) is None
    data = board.long_range_rows(pd.DataFrame(l0))
    vg = data["targets"][0]
    assert vg["methods"]["schedule"]["index"] == {60: pytest.approx(100.0), 1800: pytest.approx(100.0)}
    assert 40 <= vg["methods"]["offset_plan"]["index"][60] <= 60
    assert vg["best"] == {60: "offset_plan", 1800: "offset_plan"}  # not 레시피 평균 with the real step times
    assert data["low"] == 2 and vg["methods"]["persistence"]["coverage"][60] < board.RANGE_LOW_COVERAGE

    card = ops.z_long_range({"ledger": pd.DataFrame(l0)})
    assert "L0 기준선별" in card and "포함률 85% 미만 2곳" in card and card.count('class="o-sm"') == 1
    assert "편차 유지 · 1분 뒤: 90% 범위 폭" in card and "레시피 일정 평균의 범위" in card and "가장 낮은 run" in card
    assert "사이클 안" in card  # the table's inside / outside widths
    assert "가장 낮은 run" in card and "(04)" in card  # the run the persistence range missed most, by name
    assert ops.z_long_range({"ledger": None}) == ""
    assert (ops._g3(1470.4), ops._g3(39.62), ops._g3(0.5134)) == ("1,470", "39.6", "0.513")  # no "1.47e+03"

    # ranges not kept yet are filled a few seconds per screen refresh: past the deadline they wait for the next one
    import time

    from ald_lab.intervals import FILE as KEPT

    for p in tmp_path.rglob(KEPT):
        p.unlink()
    waiting = board.long_range_rows(pd.DataFrame(l0), deadline=time.monotonic() - 1)
    assert waiting["pending"] == 4 and waiting["targets"] == []
    monkeypatch.setattr(ops, "RANGE_BUDGET_SECONDS", -1.0)
    assert "범위를 계산하는 중" in ops.z_long_range({"ledger": pd.DataFrame(l0)})
    board.long_range_rows(pd.DataFrame(l0[:2]))  # two of the four kept
    partial = board.long_range_rows(pd.DataFrame(l0), deadline=time.monotonic() - 1)
    assert partial["pending"] == 2 and set(partial["targets"][0]["methods"]) == {"schedule", "offset_plan"}
    assert "계산 중 2개 남음" in ops.z_long_range({"ledger": pd.DataFrame(l0)})
    monkeypatch.undo()

    l1 = runs(board.LONG_L1_EXPERIMENT, "20261228-010000",
              {"schedule": [2.0] * 5, "patchtst_l1": [1.2] * 5, "patchtst_l1_dev": [0.8] * 5}, seed=20)
    card = ops.z_long_range({"ledger": pd.DataFrame(l0 + l1)})
    assert "L1 PatchTST 기법별" in card and "포함률 맞음" in card and "+ 편차 학습 · 30분 뒤: 90% 범위 폭" in card


def test_a_report_chart_names_what_its_zero_is():
    """Report bars compare with the current setting unless the report says otherwise (L0: 레시피 일정 평균)."""

    from ald_lab.report import ops

    items = [["VG11", -82.4], ["R.PWR", -53.4]]
    assert "0 = 레시피 일정 평균" in ops.report_chart({"kind": "bars", "zero": "레시피 일정 평균", "items": items})
    assert "0 = 지금 설정" in ops.report_chart({"kind": "bars", "items": items})
