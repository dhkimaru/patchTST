"""0.5초 조합 실측 (ald_lab.pairs) on fabricated run folders and prediction files: no training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")  # loading a study file reads the train settings

from ald_lab import pairs
from ald_lab.paths import LabPaths

RUNS = ("standard_trace_010", "standard_trace_057")
ROWS = 200
CYCLE = (50, 150)  # rows inside the ALD cycles, in every run
TARGET = "MFCMon_NH3"


def _frame(err_in: float, err_out: float, *, cycle_only: bool = False, skip: int = 0,
           run57_out: float | None = None) -> pd.DataFrame:
    """A predictions_val table whose window errors are known: ``err_in`` inside the cycles, ``err_out`` outside
    (``run57_out`` for run 57). A cycle-only model keeps the in-cycle windows; ``skip`` drops the first ones of each
    run (a longer window)."""

    run, row, flag, err = [], [], [], []
    for r_id in RUNS:
        for r in range(ROWS):
            inside = CYCLE[0] <= r < CYCLE[1]
            if cycle_only and (not inside or r < CYCLE[0] + skip):
                continue
            out = run57_out if run57_out is not None and r_id.endswith("057") else err_out
            run.append(r_id)
            row.append(r)
            flag.append(inside)
            err.append(err_in if inside else out)
    true = np.linspace(1.0, 3.0, len(row))
    sign = np.where(np.arange(len(row)) % 2, 1.0, -1.0)
    return pd.DataFrame({"run_id": pd.Categorical(run, categories=list(RUNS)), "row": np.asarray(row, np.int32),
                         "in_cycle": np.asarray(flag), "true_0s": true.astype(np.float32),
                         "pred_0s": (true + sign * np.asarray(err)).astype(np.float32)})


def _metrics(frame: pd.DataFrame) -> dict[str, float]:
    err = (frame["pred_0s"].astype(float) - frame["true_0s"].astype(float)).abs()
    inside = frame["in_cycle"].to_numpy(bool)
    return {"mae": float(err.mean()), "mae_cycle": float(err[inside].mean()) if inside.any() else None,
            "mae_other": float(err[~inside].mean()) if (~inside).any() else None}


def _run(root: Path, name: str, stamp: str, jobs: list[tuple[str, int, pd.DataFrame]], *,
         params: dict | None = None) -> Path:
    """One run folder: experiment.yaml, jobs.json and per job its metrics and saved validation predictions."""

    exp_dir = root / name / stamp
    (exp_dir / "jobs").mkdir(parents=True)
    (exp_dir / "experiment.yaml").write_text(yaml.safe_dump(
        {"name": name, "task": "virtual_sensor", "window": {"context_seconds": 64}, "data": {"inputs": "all"},
         "train": {"loss": "mae"}}), encoding="utf-8")
    listed = []
    for i, (label, seed, frame) in enumerate(jobs):
        job_id = f"j{i:02d}"
        listed.append({"job_id": job_id, "target": TARGET, "model": "patchtst", "label": label,
                       "input_set": "default", "seed": seed, "params": params or {"d_model": 64}})
        job_dir = exp_dir / "jobs" / job_id
        job_dir.mkdir()
        (job_dir / "metrics_validation.json").write_text(json.dumps({"result": {"status": "ok", **_metrics(frame)}}))
        frame.to_parquet(job_dir / "predictions_val.parquet", index=False)
    (exp_dir / "jobs.json").write_text(json.dumps(listed))
    return exp_dir


def _studies(tmp_path: Path) -> Path:
    folder = tmp_path / "hpo_files"
    folder.mkdir()
    for kind, base, objective in (("cycle", "vs_res05_cycleonly", "mae"), ("full", "vs_res05", "mae_other")):
        (tmp_path / f"{base}.yaml").write_text(yaml.safe_dump({"name": base, "task": "virtual_sensor"}))
        (folder / f"p{kind[0]}.yaml").write_text(yaml.safe_dump({
            "name": f"p{kind[0]}", "base": str(tmp_path / f"{base}.yaml"), "target": TARGET, "model": "patchtst",
            "objective": objective, "trials": 10, "space": {"d_model": [32, 64]},
            "enqueue_from": {"experiment": f"rec_{kind}", "metric": objective, "min_seeds": 2}}))
    return folder


def _work(tmp_path: Path) -> LabPaths:
    """Records (seeds 42, 43), a top-5 confirmation (r1 best) and five folds for a cycle and a full-process study.
    Cycle model: 0.2 now, 0.1 new (its new window skips 10 in-cycle rows per run). Full-process model outside the
    cycles: 1.0 now, 0.5 new; on fold 5 the current setting fails on run 57 (3.0)."""

    work = tmp_path / "work"
    root = work / "experiments"
    seeds = (42, 43, 44)
    _run(root, "rec_cycle", "20261201-000000", [("patchtst", s, _frame(0.2, 0, cycle_only=True)) for s in (42, 43)])
    _run(root, "rec_full", "20261201-000000", [("patchtst", s, _frame(2.0, 1.0)) for s in (42, 43)])
    _run(root, "pc_top5", "20261210-000000",
         [(label, s, _frame(e, 0, cycle_only=True, skip=10)) for label, e in (("pc_r1", 0.1), ("pc_r2", 0.15))
          for s in seeds], params={"d_model": 32})
    _run(root, "pf_top5", "20261210-000000",
         [(label, s, _frame(2.0, e)) for label, e in (("pf_r1", 0.5), ("pf_r2", 0.7)) for s in seeds],
         params={"d_model": 32})
    for k in pairs.FOLDS:
        stamp = f"2026121{k}-000000"
        _run(root, f"pc_cv{k}_cur", stamp, [("patchtst_cur", s, _frame(0.2, 0, cycle_only=True)) for s in seeds])
        _run(root, f"pc_cv{k}_best", stamp,
             [("patchtst_best", s, _frame(0.1, 0, cycle_only=True, skip=10)) for s in seeds])
        _run(root, f"pf_cv{k}_cur", stamp,
             [("patchtst_cur", s, _frame(2.0, 1.0, run57_out=3.0 if k == 5 else None)) for s in seeds])
        _run(root, f"pf_cv{k}_best", stamp, [("patchtst_best", s, _frame(2.0, 0.5)) for s in seeds])
    return LabPaths(data_root=None, exsitu_xlsx=None, work_root=work)


def test_pair_combinations_are_measured_on_shared_windows(tmp_path):
    folder = _studies(tmp_path)
    paths = _work(tmp_path)
    doc = pairs.refresh(paths, folder=folder)
    entry = doc["pairs"]["pc+pf"]
    assert entry["target"] == TARGET and set(entry["units"]) == set(pairs.UNITS)
    fold = entry["units"]["cv1"]
    # every model on the same windows: the new cycle window lacks 10 in-cycle rows per run
    assert fold["windows"] == 380 and fold["in_dropped"] == 20 and fold["runs"] == 2
    assert fold["in_share"] == pytest.approx(180 / 380)
    assert fold["in"]["cur"] == pytest.approx(0.2, rel=1e-5) and fold["in"]["best"] == pytest.approx(0.1, rel=1e-5)
    assert fold["out"]["cur"] == pytest.approx(1.0, rel=1e-5) and fold["out"]["best"] == pytest.approx(0.5, rel=1e-5)
    assert fold["seeds"] == {"cycle": {"cur": 3, "best": 3}, "full": {"cur": 3, "best": 3}}
    share = 180 / 380
    assert pairs.combo(fold, "cur", "cur") == pytest.approx(share * 0.2 + (1 - share) * 1.0, rel=1e-5)
    assert pairs.combo(fold, "best", "cur") == pytest.approx(share * 0.1 + (1 - share) * 1.0, rel=1e-5)
    assert pairs.combo({"in": {"cur": 1.0}, "out": {}, "in_share": 0.5}, "cur", "cur") is None
    # the validation unit: the record jobs (seeds 42, 43) against the best top-5 label (r1, three seeds)
    val = entry["units"]["validation"]
    assert val["seeds"]["cycle"] == {"cur": 2, "best": 3} and val["out"]["best"] == pytest.approx(0.5, rel=1e-5)
    # five folds: the adoption rule's measure is the mean of the per-fold changes
    both = pairs.pair_change(entry, "best", "best")
    assert both["basis"] == "cv" and both["wins"] == 5 and set(both["folds"]) == {f"cv{k}" for k in pairs.FOLDS}
    cc5 = share * 0.2 + (1 - share) * 2.0  # fold 5: run 57 fails outside the cycles with the current setting
    bb = share * 0.1 + (1 - share) * 0.5
    assert both["folds"]["cv5"] == pytest.approx((bb / cc5 - 1) * 100, rel=1e-4)
    only_cycle = pairs.pair_change(entry, "best", "cur")
    assert only_cycle["change"] == pytest.approx(
        np.mean([(share * 0.1 + (1 - share) * o) / (share * 0.2 + (1 - share) * o) * 100 - 100
                 for o in (1.0, 1.0, 1.0, 1.0, 2.0)]), rel=1e-4)
    # without folds: the validation runs
    no_cv = {"units": {"validation": val}}
    assert pairs.pair_change(no_cv, "best", "best")["basis"] == "validation"
    assert pairs.pair_change({"units": {}}, "best", "best") is None


def test_runs_show_which_run_moves_a_fold_and_refresh_reuses_units(tmp_path):
    folder = _studies(tmp_path)
    paths = _work(tmp_path)
    first = pairs.refresh(paths, folder=folder)
    runs = first["runs"]["pf"]
    assert runs["region"] == "other" and set(runs["folds"]) == {f"cv{k}" for k in pairs.FOLDS}
    assert runs["folds"]["cv5"]["standard_trace_057"] == [pytest.approx(3.0, rel=1e-5), pytest.approx(0.5, rel=1e-5), 100]
    gap = pairs.largest_gap(runs["folds"]["cv5"])
    assert gap["run"] == "standard_trace_057" and pairs.run_number(gap["run"]) == "run 57"
    assert gap["without"] == pytest.approx(-50.0, rel=1e-4)  # the other run alone: 1.0 → 0.5
    assert gap["change"] == pytest.approx((0.5 / 2.0 - 1) * 100, rel=1e-4) and gap["weight"] > 0.8
    assert pairs.largest_gap({"standard_trace_010": [1.0, 0.5, 10]}) is None  # one run: nothing to compare
    assert first["runs"]["pc"]["region"] == "all"
    text = (paths.work_root / "reports" / pairs.TEXT_NAME).read_text(encoding="utf-8")
    assert "[MFCMon_NH3] pc+pf" in text and "run 57" in text
    assert pairs.read_pairs(paths.work_root)["version"] == pairs.VERSION
    # nothing changed: every unit is reused and no file is read again
    again = pairs.refresh(paths, folder=folder)
    assert again["stats"]["computed"] == 0 and again["stats"]["files_read"] == 0
    assert again["pairs"] == first["pairs"] and again["runs"] == first["runs"]
    # a new job file in fold 2 recomputes the units that read that fold only
    _run(paths.work_root / "experiments", "pf_cv2_best", "20261230-000000",
         [("patchtst_best", s, _frame(2.0, 0.25)) for s in (42, 43, 44)])
    third = pairs.refresh(paths, folder=folder)
    assert third["stats"]["computed"] == 2  # the pair and the full study's runs on fold 2
    assert third["pairs"]["pc+pf"]["units"]["cv2"]["out"]["best"] == pytest.approx(0.25, rel=1e-5)
    # another refresh holding the lock: this one steps aside
    lock = paths.work_root / "hpo" / pairs.LOCK_NAME
    lock.write_text("1\n")
    assert pairs.refresh(paths, folder=folder) is None
    lock.unlink()
    assert pairs.refresh(paths, folder=folder, force=True)["stats"]["reused"] == 0


def _views(cycle_decision: str | None, full_decision: str | None) -> list[dict]:
    """The two studies of the fabricated pair as the board sees them (cross-validation done, both recommended)."""

    folds = [{"fold": f"cv{k}", "current": 1.0, "best": 0.5, "change_pct": -50.0} for k in pairs.FOLDS]
    common = {"target": TARGET, "unit": "slm", "record": {"mean": 1.0}, "top": {"mean": 0.5, "label": "r1", "settings": 5, "seeds": 3},
              "cv": {"folds": folds, "verdict": "채택 권장"}, "outcome": {"cls": "good", "text": ""}}
    return [{**common, "name": "pc", "kind": "cycle", "title": "NH3 사이클 전용", "objective": "mae",
             "decision": {"kind": cycle_decision} if cycle_decision else None},
            {**common, "name": "pf", "kind": "full05", "title": "NH3 공정 전체", "objective": "mae_other",
             "decision": {"kind": full_decision} if full_decision else None}]


def test_board_shows_the_measured_pair_with_the_settings_in_use(tmp_path):
    from ald_lab import board
    from ald_lab.report import ops
    from ald_lab.report import opscharts as oc

    folder = _studies(tmp_path)
    paths = _work(tmp_path)
    doc = pairs.refresh(paths, folder=folder)
    entry = doc["pairs"]["pc+pf"]
    # nothing decided: 0 now, the recommended settings as what the decisions would add
    item = board.pair_changes(_views(None, None), None, doc)[0]
    assert item["label"] == "NH3" and item["basis"] == "cv" and item["change"] == pytest.approx(0.0)
    assert item["potential"] == pytest.approx(pairs.pair_change(entry, "best", "best")["change"])
    # the cycle model adopted, the full-process model held: only the cycle side moves, nothing left to add
    item = board.pair_changes(_views("adopt", "hold"), None, doc)[0]
    assert item["change"] == pytest.approx(pairs.pair_change(entry, "best", "cur")["change"]) and item["potential"] is None
    assert "사이클 전용 채택한 설정 · 공정 전체 지금 설정" in item["tip"] and "slm" in item["tip"]
    assert board.side_tags({"decision": {"kind": "hold"}}) == ("cur", "cur")
    # a pair the predictions do not cover says so; before any measurement the estimate is labelled
    other = [{**v, "name": v["name"] + "x"} for v in _views("adopt", None)]
    assert board.pair_changes(other, None, doc)[0]["change"] is None
    svg = oc.change_bars(board.pair_changes(other, None, doc) + board.pair_changes(_views(None, None), None, doc))
    assert "실측 전" in svg and "o-ghost" in svg and "<title>" in svg
    assert "0 = 지금 설정" in svg and "0%</text>" in svg  # no change reads 0%, never +0.0
    # the adoption card of the cycle study: the pair change with the other model as it is in use, run 57 on fold 5
    views = _views(None, "adopt")
    for v in views:
        v["runs"] = doc["runs"][v["name"]]
    state = {"views": views, "spreads": [], "ledger": pd.DataFrame(), "pairs": doc, "reports": []}
    effect = board.pair_effect(views[0], views, doc)
    assert effect["other_tag"] == "best" and effect["basis"] == "cv"
    assert effect["change"] == pytest.approx(pairs.pair_change(entry, "best", "best", base=("cur", "best"))["change"])
    lines = ops.measured_lines(views[1], state)  # the full-process study: fold 5 rests on run 57
    assert lines[0].startswith("0.5초 조합(사이클 안 · 밖 합침)으로는 교차검증 평균") and "사이클 전용 모델은 지금 설정" in lines[0]
    assert any(line.startswith("묶음 5: run 57 하나가 차이의") and "그 run을 빼면 -50.0%" in line for line in lines)
    card = ops.adoption_card(views[1], state, live=True)
    assert "저장된 예측으로 본 것" in card and "바뀌지 않습니다" not in card
    detail = ops._study_detail(views[1])
    assert "가장 크게 갈린 run (지금 → 새, slm)" in detail and "run 57 · " in detail
    chart = ops.z_pairs(state)
    assert "교차검증 5묶음" in chart and "저장된 예측으로 실측" in chart
    assert "확정값으로 계산한 추정" in ops.z_pairs({**state, "pairs": None})
    # the report proposal the server now fulfils on its own
    ctx = board.proposal_context(views, [], [{"kind": "adopt", "target": "pf"}], measured=doc)
    state_ = board.proposal_state({"after": "adopt", "action": {"kind": "pairs"}}, ctx)
    assert not state_["ok"] and state_["status"].startswith("자동 계산됨") and state_["cls"] == "good"
    ctx["pairs"] = None
    assert board.proposal_state({"action": {"kind": "pairs"}}, ctx)["status"] == "서버가 자동 계산 · 아직 결과 없음"


def test_lab_server_refreshes_in_the_background_once_per_change(tmp_path, monkeypatch):
    from ald_lab import server

    folder = _studies(tmp_path)
    paths = _work(tmp_path)
    calls = []
    real = pairs.refresh
    monkeypatch.setattr(pairs, "refresh", lambda p, **kw: calls.append(1) or real(p, folder=folder))
    lab = server.Lab(paths, examples=False)
    lab.refresh_pairs(1.0, wait=True)
    assert calls == [1] and lab._pairs_signature == 1.0 and not lab._pairs_busy
    assert pairs.read_pairs(paths.work_root)["pairs"]["pc+pf"]["units"]
    lab.refresh_pairs(1.0, wait=True)  # nothing ended since: not again
    assert calls == [1]
    monkeypatch.setattr(pairs, "refresh", lambda p, **kw: None)  # the other server holds the lock: try later
    lab.refresh_pairs(2.0, wait=True)
    assert lab._pairs_signature == 1.0


def test_one_second_rows_follow_the_decision():
    from ald_lab import board

    folds = [{"fold": f"cv{k}", "current": 1.0, "best": 0.8, "change_pct": -20.0} for k in pairs.FOLDS]
    study = {"name": "tc", "target": "TempAct_C", "kind": "full1", "record": {"mean": 1.0},
             "top": {"mean": 0.85, "label": "tc_r1"}, "cv": {"folds": folds}, "decision": None}
    waiting = board.pair_changes([study], None, {"pairs": {}})[0]
    assert waiting["label"] == "온도 C (1초)" and waiting["change"] == 0.0 and waiting["potential"] == pytest.approx(-20.0)
    adopted = board.pair_changes([{**study, "decision": {"kind": "adopt"}}], None, {"pairs": {}})[0]
    assert adopted["change"] == pytest.approx(-20.0) and adopted["basis"] == "cv" and adopted["potential"] is None
    unchecked = {**study, "name": "tc_sp_TempAct_U", "target": "TempAct_U", "spread": True, "cv": None, "top": None}
    assert board.pair_changes([unchecked], None, {"pairs": {}}) == []  # a spread shows once its folds are in
    held = {**study, "name": "tc_sp_TempAct_L", "target": "TempAct_L", "spread": True, "decision": {"kind": "hold"}}
    assert [i["label"] for i in board.pair_changes([held], None, {"pairs": {}})] == ["온도 L (1초)"]
    own = {**study, "name": "tl", "target": "TempAct_L", "cv": None, "top": None}  # searched on its own: one row
    rows = board.pair_changes([held, own], None, {"pairs": {}})
    assert len(rows) == 1 and "설정 전파" not in rows[0]["tip"]


def test_half_second_forecasts_are_also_scored_on_the_one_second_bins():
    """0.5초 원본 on the 1 s values (05bin): the raw values alternate 10, 11, so each 1 s bin is 10.5. The 1 s model
    is off by 0.3 on every bin; the 0.5 s model is off by +0.2 on even raw rows and -0.2 on odd ones, so its two
    rows average to the bin exactly. On the raw rows the 1 s model, writing its bin value for the raw row, is off by
    0.2 like the 0.5 s model: the comparison on raw values would call them equal."""

    def raw(r: int) -> float:
        return 10.0 + (r % 2)

    run = 3 << 32
    rows = np.arange(2, 40)  # 0.5 s windows ending with raw row r, forecasting raw row r + 2 (1 s ahead)
    half = pairs.Table(run | rows, np.zeros(len(rows), bool), (1.0,),
                       np.array([[raw(r + 2)] for r in rows]),
                       np.array([[raw(r + 2) + (0.2 if r % 2 == 0 else -0.2)] for r in rows]))
    bins = np.arange(1, 19)  # 1 s windows ending with bin b (raw rows 2b, 2b+1), forecasting bin b + 1
    truth = np.array([[(raw(2 * b + 2) + raw(2 * b + 3)) / 2] for b in bins])
    one = pairs.Table(run | bins, np.zeros(len(bins), bool), (1.0,), truth, truth + 0.3)

    scored = pairs.fcx_bins({42: one}, {42: half})
    assert scored["windows"] == len(bins) and scored["runs"] == 1 and scored["horizons"] == [1.0]
    assert scored["variants"]["1s"]["all"] == [pytest.approx(0.3)]
    assert scored["variants"]["05bin"]["all"] == [pytest.approx(0.0, abs=1e-12)]
    on_raw = pairs.fcx_half({42: one}, {42: half}, {})
    assert on_raw["variants"]["1s"]["all"] == [pytest.approx(0.2)] == on_raw["variants"]["05"]["all"]
    unit = {"bins": {**scored, "variants": {"1s": {"seeds": [42, 43], "all": [0.3, 0.31]},
                                            "05bin": {"seeds": [42, 43], "all": [0.1, 0.11]}}}}
    change = pairs.fcx_unit_change(unit, "05bin")
    assert change["change"] == pytest.approx((0.105 / 0.305 - 1) * 100) and change["seeds"] == 2
