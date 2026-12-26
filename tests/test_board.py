"""운영 보드 (no torch): decisions and their undo, the page-wide GPU setting, whether a proposal can be queued and
how long it takes, study outcomes, the queue's undo window, reordering and taking requests out, schedule lines."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pandas as pd
import pytest

from ald_lab import board, hpo, launch


def test_withdraw_takes_back_only_the_latest_decision(tmp_path):
    board.add_decision(tmp_path, "adopt", "a", text="좋음")
    board.add_decision(tmp_path, "recheck", "a")
    board.add_decision(tmp_path, "withdraw", "a")  # 되돌리기 right after the re-check
    log = board.decision_log(tmp_path)
    assert board.current_decisions(log)["a"]["kind"] == "adopt"  # the adoption made before stays
    board.add_decision(tmp_path, "report", "report:r1", text="메모", requests=3)
    assert board.confirmed_reports(board.decision_log(tmp_path))["r1"]["requests"] == 3
    board.add_decision(tmp_path, "withdraw", "report:r1")
    log = board.decision_log(tmp_path)
    assert "r1" not in board.confirmed_reports(log)
    assert [e["text"] for e in board.notes(log)] == ["좋음"]  # a memo taken back with its report leaves too
    with pytest.raises(ValueError):
        board.add_decision(tmp_path, "note", "x", text=" ")
    with pytest.raises(ValueError):
        board.add_decision(tmp_path, "maybe", "x")
    (tmp_path / "lab" / "decisions.jsonl").open("a", encoding="utf-8").write("{broken\n")
    assert len(board.decision_log(tmp_path)) == len(log)  # a damaged line is skipped


def test_page_wide_gpu_setting(tmp_path):
    assert board.read_settings(tmp_path) == {}
    assert board.write_settings(tmp_path, gpus="0,2")["gpus"] == "0,2"
    assert board.read_settings(tmp_path)["gpus"] == "0,2"
    with pytest.raises(ValueError):
        board.write_settings(tmp_path, gpus="0;rm -rf")


def _row(name, **extra):
    row = {"name": name, "target": "MFCMon_NH3", "task": "virtual_sensor", "base": "g1_vs_cycleonly", "state": "done",
           "objective": "mae", "model": "patchtst", "budget": 150, "finished": 150, "followups": [],
           "record": {"mean": 1.0, "fit_minutes": 6.0, "sd_pct": 3.0}, "top": None, "cv": None}
    row.update(extra)
    return row


def test_proposals_know_whether_and_how_long():
    rows = [_row("gain", top={"mean": 0.8, "label": "gain_r1", "seeds": 3, "settings": 5}),
            _row("fresh", state="new", finished=0, record=None, progress={"per_trial_min": 2.0}),
            _row("untopped"), _row("busy", state="running", finished=12)]
    views = board.study_views(rows, [], {})
    ctx = board.proposal_context(views, [], [])
    state = board.proposal_state({"action": {"kind": "cv_check", "studies": "confirmed"}}, ctx)
    assert state["ok"] and state["names"] == ["gain"] and state["requests"] == 10 and state["minutes"] == 60.0
    assert board.proposal_state({"action": {"kind": "studies", "names": ["fresh", "busy"]}}, ctx)["minutes"] == 300.0
    assert board.proposal_state({"action": {"kind": "studies", "names": ["busy"]}}, ctx)["status"] == "실행 중 12 / 150"
    top = board.proposal_state({"action": {"kind": "top", "names": ["untopped", "gain"]}, "hours": 2}, ctx)
    assert top["names"] == ["untopped"] and top["requests"] == 5 and top["minutes"] == 120.0
    assert board.proposal_state({"after": "adopt", "action": {"kind": "experiments", "names": ["x"]}}, ctx)["status"] == "채택 뒤"
    assert board.proposal_state({"status": "다음 보고에서"}, ctx) == {**board.proposal_state({}, ctx), "status": "다음 보고에서"}
    waiting = [{"id": "q1", "name": "gain_cv1_cur", "status": "queued", "created": "2026-12-19T10:00:00"}]
    ctx = board.proposal_context(views, waiting, [{"kind": "adopt", "target": "gain"}])
    state = board.proposal_state({"action": {"kind": "cv_check", "studies": "confirmed"}}, ctx)
    assert not state["ok"] and state["status"] == "대기열에 있음 · 1개"
    assert board.proposal_state({"after": "adopt", "action": {"kind": "experiments", "names": ["x"]}, "hours": 1},
                                ctx)["ok"]  # after any adoption
    ctx = board.proposal_context(views, [{"id": "q2", "name": "x", "status": "done", "created": "2026-12-19T09:00:00"}], [])
    assert board.proposal_state({"action": {"kind": "experiments", "names": ["x"]}}, ctx)["status"] == "끝남"
    part = board.proposal_state({"action": {"kind": "experiments", "names": ["x", "y"]}, "hours": 2}, ctx)
    assert part["ok"] and part["names"] == ["y"] and part["minutes"] == 60.0  # only the one not run yet
    assert board.hours_text(None) == "시간 모름" and board.hours_text(45) == "약 45분" and board.hours_text(600) == "약 10시간"


def test_estimates_follow_how_long_finished_requests_really_took():
    def done(i, took, estimate=10.0, **extra):
        start = datetime(2026, 12, 20, 13, 0) + timedelta(hours=i)
        return {"id": f"d{i}", "name": f"s_cv{i}_cur", "status": "done", "estimate_minutes": estimate,
                "started": start.isoformat(), "finished": (start + timedelta(minutes=took)).isoformat(), **extra}

    assert launch.estimate_factor([done(0, 15), done(1, 15)]) == 1.0  # too few to tell
    finished = [done(0, 12), done(1, 14), done(2, 16), done(3, 99, smoke=True), done(4, 99, undone=True), done(5, 5)]
    assert launch.estimate_factor(finished) == pytest.approx(1.3)  # median of 1.2 1.4 1.6 0.5; smoke and undone left out
    assert launch.estimate_factor([done(i, 5) for i in range(3)]) == 1.0  # never shorter than the record's training
    assert launch.estimate_factor([done(i, 100) for i in range(3)]) == 3.0  # capped
    views = board.study_views([_row("gain", top={"mean": 0.8, "label": "gain_r1", "seeds": 3, "settings": 5})], [], {})
    ctx = board.proposal_context(views, finished, [])
    assert ctx["factor"] == pytest.approx(1.3)
    assert board.proposal_state({"action": {"kind": "cv_check", "studies": "confirmed"}}, ctx)["minutes"] == pytest.approx(78.0)
    queued = {"id": "q1", "name": "gain_cv1_cur", "status": "queued", "created": "2026-12-20T20:00:00", "estimate_minutes": 10.0}
    plan = hpo.queue_plan([], [*finished, queued], datetime(2026, 12, 20, 21, 0))
    assert plan[0]["end_at"] == "2026-12-20T21:13" and "1.3" in plan[0]["basis"]


def test_a_new_study_is_timed_by_finished_studies_on_the_same_base():
    """12-26: the queue timed the 1 s searches by every virtual-sensor search (about 3 hours each) where the proposal
    card took the 1 s searches' own pace; both now take the pace on the same base experiment first."""

    rows = [_row("fast", base="g1_vs_cycleonly", progress={"per_trial_min": 1.0}),
            _row("slow", base="g1_vs_1s", progress={"per_trial_min": 2.0}),
            _row("slower", base="g1_vs_1s", progress={"per_trial_min": 2.4}),
            _row("new_1s", base="g1_vs_1s", state="new", finished=0, request="q1"),
            _row("new_base", base="g1_vs_other", state="new", finished=10, request="q2")]
    queued = [{"id": "q1", "kind": "hpo", "name": "new_1s", "status": "queued", "created": "2026-12-26T01:00:00"},
              {"id": "q2", "kind": "hpo", "name": "new_base", "status": "queued", "created": "2026-12-26T01:01:00"}]
    plan = hpo.queue_plan(rows, queued, datetime(2026, 12, 26, 2, 0))
    assert plan[0]["basis"] == "같은 기준 실험 탐색의 속도로 계산" and plan[0]["end_at"] == "2026-12-26T07:30"  # 2.2 × 150
    assert plan[1]["basis"] == "같은 과제 탐색의 속도로 계산"  # no finished study on its base: the task's median
    assert plan[1]["end_at"] == "2026-12-26T12:10"  # 07:30 + 2.0 min × 140 trials left
    views = board.study_views(rows, [], {})
    card = board.proposal_state({"action": {"kind": "studies", "names": ["new_1s"]}}, board.proposal_context(views, [], []))
    assert card["minutes"] == pytest.approx(2.2 * 150)  # the proposal card says the same


def test_estimates_take_the_time_the_same_setting_took_before(monkeypatch):
    """A setting that ran before is timed by how long it took a round (each GPU one job), overheads included, and the
    queue takes that as it is; the record's training time and the queue's correction are the fallback (12-24: the
    adopted APC forecast setting took 69 min where its record's training time said 20)."""

    monkeypatch.setenv("GPUS", "0,1,2,3")

    def ran(name, minutes, *, jobs=4, gpus="0,1,2,3", **extra):
        start = datetime(2026, 12, 23, 10, 0)
        return {"id": name, "name": name, "status": "done", "n_jobs": jobs, "gpus": gpus, "started": start.isoformat(),
                "finished": (start + timedelta(minutes=minutes)).isoformat(), **extra}

    requests = [ran("fa_cv1_best", 66), ran("fa_cv2_best", 70), ran("fa_cv3_best", 72), ran("fa_cv1_cur", 20),
                ran("fa_top2", 50), ran("fb_top1", 30), ran("fb_top3", 34), ran("fa_p1", 300, jobs=21),
                ran("fa_cv4_best", 500, smoke=True), ran("fa_cv5_best", 500, undone=True),
                ran("fcx_VG11_best_05", 25), ran("fcx_VG11_best_cv1_1s", 20), ran("fcx_TempAct_U_cur_1s", 18)]
    assert hpo.request_minutes({"status": "running", "started": "2026-12-23T10:00:00"}) is None
    assert hpo.setting_minutes(requests, "fa", "best") == pytest.approx(70.0)  # median of its folds; smoke, undone out
    assert hpo.setting_minutes(requests, "fa", "cur") == pytest.approx(20.0)
    assert hpo.setting_minutes(requests, "fb", "best") == pytest.approx(32.0)  # no folds yet: its top-5 confirmation
    assert hpo.setting_minutes(requests, "fb", "cur") is None
    assert hpo.round_minutes(requests, "fa_p1") == pytest.approx(60.0)  # 20 jobs side by side on 4 GPUs: 5 rounds
    assert hpo.round_minutes([ran("x_cv1_cur", 40, gpus="0,1")], r"x_cv\d+_cur") == pytest.approx(20.0)  # 2 rounds
    # forecast comparisons: the same way before, else its 1 s reference, else the study's folds, times the way's factor
    assert hpo.fcx_minutes(requests, "VG11", "best", "05") == pytest.approx(25.0)
    assert hpo.fcx_minutes(requests, "VG11", "best", "plan") == pytest.approx(20.0 * hpo.FCX_TIME["plan"])
    assert hpo.fcx_minutes(requests, "APCValveMon", "best", "05", "fa") == pytest.approx(70.0 * hpo.FCX_TIME["05"])
    assert hpo.fcx_minutes(requests, "TempAct_L", "cur", "05") is None

    # the proposals: a check takes each side as measured, P1 its earlier run, a comparison its way
    forecast = {"task": "forecast", "base": "g1_forecast_params", "record": {"mean": 1.0, "fit_minutes": 20.0}}
    gain = {"top": {"mean": 0.8, "label": "r1", "seeds": 3, "settings": 5}}
    rows = [_row("fa", target="APCValveMon", **forecast, **gain), _row("fb", **gain)]
    views = board.study_views(rows, [], {})
    ctx = board.proposal_context(views, requests, [{"kind": "adopt", "target": "fa"}])
    assert ctx["factor"] == 1.0  # none of these had an estimate
    check = board.proposal_state({"action": {"kind": "cv_check", "studies": ["fb"]}}, ctx)
    assert check["minutes"] == pytest.approx(5 * 6.0 + 5 * 32.0)  # current: the record's 6 min; new: as confirmed
    p1 = board.proposal_state({"action": {"kind": "ablation", "studies": ["fa"]}}, ctx)
    assert p1["ok"] is False  # it ran (fa_p1)
    cmp = board.proposal_state({"action": {"kind": "fcx", "variants": ["05"], "targets": ["APCValveMon"],
                                           "folds": [1]}}, ctx)
    assert cmp["names"] == ["fcx_APCValveMon_best_cv1_1s", "fcx_APCValveMon_best_cv1_05"]
    assert cmp["minutes"] == pytest.approx(70.0 * (1 + hpo.FCX_TIME["05"]))

    # the queue: a measured estimate as it is, and left out of the correction the record-based ones get
    def estimated(i, took, estimate, **extra):
        return {**ran(f"e{i}_cv1_cur", took), "estimate_minutes": estimate, **extra}

    finished = [estimated(0, 20, 10), estimated(1, 20, 10), estimated(2, 20, 10), estimated(3, 30, 30, estimate_wall=True)]
    assert launch.estimate_factor(finished) == pytest.approx(2.0)
    queued = [{"id": "q1", "name": "fa_cv4_best", "status": "queued", "created": "2026-12-23T20:00:00",
               "estimate_minutes": 70.0, "estimate_wall": True},
              {"id": "q2", "name": "fb_cv1_cur", "status": "queued", "created": "2026-12-23T20:00:01",
               "estimate_minutes": 10.0}]
    plan = hpo.queue_plan([], [*finished, *queued], datetime(2026, 12, 23, 21, 0))
    assert plan[0]["end_at"] == "2026-12-23T22:10" and plan[0]["basis"] == "같은 설정이 실제로 걸린 시간으로 추정"
    assert plan[1]["end_at"] == "2026-12-23T22:30" and "2.0" in plan[1]["basis"]


def test_spread_and_p1_wait_for_each_studys_decision(monkeypatch):
    """설정 전파 goes target by target once the study it takes the setting from is adopted (a held study is not
    spread); P1 goes once its study is adopted or held. What is queued, running or done is not offered again."""

    monkeypatch.setenv("GPUS", "0,1,2,3")
    rows = [_row("tc", target="TempAct_C", base="g1_virtual_sensor", record={"mean": 0.2, "fit_minutes": 10.0}),
            _row("nh3"), _row("v29", target="ValveAct_29")]
    views = board.study_views(rows, [], {})
    requests = [{"id": "q1", "name": "tc_sp_TempAct_L_cv1_cur", "status": "done", "created": "2026-12-21T01:00:00"},
                {"id": "q2", "name": "nh3_p1", "status": "queued", "created": "2026-12-21T01:00:00"}]
    log = [{"kind": "adopt", "target": "tc"}, {"kind": "hold", "target": "nh3"}]
    ctx = board.proposal_context(views, requests, log)
    spread = {"action": {"kind": "spread", "pairs": {"tc": ["TempAct_U", "TempAct_L"], "nh3": ["MFCMon_N2-1"],
                                                       "v29": ["ValveAct_89"]}}}
    state = board.proposal_state(spread, ctx)
    assert state["ok"] and state["names"] == ["tc_sp_TempAct_U"] and state["requests"] == 10
    assert state["minutes"] == pytest.approx(100.0) and "채택을 기다리는 탐색" in state["note"]  # v29 undecided
    p1 = board.proposal_state({"action": {"kind": "ablation", "studies": ["tc", "nh3", "v29"]}}, ctx)
    assert p1["ok"] and p1["names"] == ["tc"] and p1["requests"] == 1 and p1["minutes"] == pytest.approx(50.0)
    none = board.proposal_state({"action": {"kind": "ablation", "studies": ["nh3", "v29"]}}, ctx)
    assert not none["ok"] and none["status"] == "결정 기다림 1개 · 대기열에 있음 1개" and none["cls"] == "run"
    held = board.proposal_state({"action": {"kind": "spread", "pairs": {"nh3": ["MFCMon_N2-1"]}}}, ctx)
    assert not held["ok"] and held["status"] == "보류한 탐색 1개는 하지 않음"
    assert board.ROLES[hpo.request_label({"name": "tc_sp_TempAct_U_cv2_best"})[0]] == "spread"
    assert board.ROLES[hpo.request_label({"name": "nh3_p1"})[0]] == "ablation"


def test_forecast_comparisons_take_the_setting_in_use(monkeypatch):
    """P3 · N2 per target: the adopted setting, the current one when held, without a confirmed gain or without a
    study (seen from another forecast study); a running study or an undecided gain waits. Queued, running or
    finished runs are not offered again; times follow the record's training and the slower 0.5 s runs."""

    monkeypatch.setenv("GPUS", "0,1,2,3")
    forecast = {"task": "forecast", "base": "g1_forecast_params", "record": {"mean": 1.0, "fit_minutes": 40.0}}
    gain = {"top": {"mean": 0.8, "label": "r1", "seeds": 3, "settings": 5}}
    rows = [_row("fa", target="APCValveMon", **forecast, **gain), _row("fv", target="VG11", **forecast, **gain),
            _row("fl", target="MFCMon_L.POS", **forecast, **gain), _row("ft", target="TempAct_C", **forecast),
            _row("fp", target="MFCMon_P.POS", **forecast, state="running", finished=10)]
    views = board.study_views(rows, [], {})
    requests = [{"id": "q1", "name": "fcx_TempAct_C_cur_1s", "status": "done", "created": "2026-12-22T01:00:00"},
                {"id": "q2", "name": "fcx_TempAct_C_cur_05", "status": "running", "created": "2026-12-22T01:00:00"}]
    log = [{"kind": "adopt", "target": "fa"}, {"kind": "hold", "target": "fv"}]
    ctx = board.proposal_context(views, requests, log)
    assert [board.fcx_setting(t, ctx) for t in ("APCValveMon", "VG11", "MFCMon_L.POS", "TempAct_C", "MFCMon_P.POS",
                                                "TempAct_U")] == [
        ("best", "fa"), ("cur", "fv"), (None, "fl"), ("cur", "ft"), (None, "fp"), ("cur", None)]
    action = {"kind": "fcx", "variants": ["05", "05cyc"],
              "targets": ["APCValveMon", "VG11", "MFCMon_L.POS", "TempAct_C", "MFCMon_P.POS", "TempAct_U"]}
    state = board.proposal_state({"action": action}, ctx)
    assert state["ok"] and [i["target"] for i in state["items"]] == ["APCValveMon", "VG11", "TempAct_C", "TempAct_U"]
    items = {i["target"]: i for i in state["items"]}
    assert items["APCValveMon"]["names"] == ["fcx_APCValveMon_best_1s", "fcx_APCValveMon_best_05",
                                             "fcx_APCValveMon_best_05cyc"]
    assert items["TempAct_C"]["names"] == ["fcx_TempAct_C_cur_05cyc"]  # 1s done, 05 running
    assert items["TempAct_U"]["study"] is None and items["TempAct_U"]["source"] == "fa"
    way = hpo.FCX_TIME
    assert state["requests"] == 10 and state["minutes"] == pytest.approx(
        40.0 * (1 + way["05"] + way["05cyc"]) * 3 + 40.0 * way["05cyc"])
    assert "결정을 기다리는 탐색" in state["note"]
    folds = board.proposal_state({"action": {**action, "targets": ["VG11"], "folds": [1, 2]}}, ctx)
    assert folds["names"][:3] == ["fcx_VG11_cur_cv1_1s", "fcx_VG11_cur_cv1_05", "fcx_VG11_cur_cv1_05cyc"]
    none = board.proposal_state({"action": {**action, "targets": ["MFCMon_L.POS", "MFCMon_P.POS"]}}, ctx)
    assert not none["ok"] and none["status"] == "결정 기다림 2개"
    assert board.ROLES[hpo.request_label({"name": "fcx_VG11_cur_plan"})[0]] == "compare"
    rows = board.fcx_rows(None, requests + [{"id": "q3", "name": "fcx_TempAct_C_cur_plan", "status": "failed"}])
    assert rows[0]["title"] == "온도 C" and {k: c["state"] for k, c in rows[0]["cells"].items()} == {
        "05": "run", "05bin": "run", "05cyc": "none", "plan": "fail"}  # 05bin is scored from the 0.5 s runs
    lines = board.schedule(views, [{**q, "started": "2026-12-22T01:00:00"} for q in requests], [],
                           datetime(2026, 12, 22, 2, 0))
    assert lines[-1]["title"] == "미래값 비교 (P3 · N2)" and lines[-1]["note"] == "진행 중 · 1 / 2 끝남"
    assert {s["role"] for s in lines[-1]["spans"]} == {"compare"}
    days = board.daily_hours([{**requests[0], "started": "2026-12-22T00:00:00", "finished": "2026-12-22T01:30:00"}],
                             datetime(2026, 12, 22, 2, 0), days=1)
    assert days[0]["compare"] == pytest.approx(1.5)


def test_spread_targets_read_like_studies():
    folds = [{"fold": f"cv{i}", "current": 1.0, "best": 0.9 if i < 5 else 1.1, "change_pct": -10.0 if i < 5 else 10.0}
             for i in range(1, 6)]
    views = board.study_views([_row("tc", target="TempAct_C", base="g1_virtual_sensor",
                                    top={"mean": 0.8, "label": "tc_r2", "seeds": 3, "settings": 5},
                                    ranked=[{"number": 7, "params": {"d_model": 64}}, {"number": 9, "params": {"d_model": 32}}])],
                              [], {})
    spreads = [{"name": "tc_sp_TempAct_U", "source": "tc", "target": "TempAct_U", "unit": "℃", "objective": "mae",
                "record": {"mean": 0.3}, "record_params": {"d_model": 128}, "cv": {"folds": folds}, "requests": []},
               {"name": "tc_sp_TempAct_L", "source": "tc", "target": "TempAct_L", "cv": None,
                "requests": [{"id": "q", "status": "running", "name": "tc_sp_TempAct_L_cv1_cur"}]}]
    out = board.spread_views(spreads, views, {"tc_sp_TempAct_L": {"kind": "hold"}})
    assert out[0]["title"] == "온도 U 1초 · 온도 C 설정" and out[0]["outcome"]["text"] == "교차검증 4/5 · 채택 권장"
    assert out[0]["top"] == {"label": "tc_r2"} and out[0]["reference_params"] == {"d_model": 128}  # no source number
    assert out[1]["outcome"]["text"] == "보류 · 지금 설정 유지" and out[1]["followups"]
    grid = board.cv_grid(views, [], out)  # studies first (this one is ready for its own check), then unfinished targets
    assert [(r["title"], r["spread"]) for r in grid] == [("온도 C 1초", False), ("온도 L 전파", True), ("온도 U 전파", True)]
    assert grid[1]["cells"][0]["state"] == "run" and grid[2]["adopt"] and grid[2]["done"]
    decided = board.cv_grid(views, [], board.spread_views(spreads, views, {"tc_sp_TempAct_U": {"kind": "adopt"}}))
    row = next(r for r in decided if r["name"] == "tc_sp_TempAct_U")  # the advice turns into the decision made
    assert row["verdict"] == "채택" and row["detail"].startswith("채택함 · 채택 권장") and row["decision"] == "adopt"


def test_p1_groups_cover_every_column_and_skip_what_is_already_out():
    from ald_lab.data.columns import load_column_dictionary

    columns = load_column_dictionary()[0]
    assert {hpo.signal_group(g, r) for g, r in zip(columns["group"], columns["role"])} == set(hpo.SIGNAL_GROUPS)
    base = {"task": "virtual_sensor", "data": {"inputs": "all", "exclude_target_family": True}}
    sets, skipped, removed = hpo.ablation_sets("VG11", "virtual_sensor", base, {"input_set": "default"}, dictionary=columns)
    assert sets["base"] == "all" and "pressure" in skipped and "no_pressure" not in sets  # the gauges are its family
    assert all("VG11" not in cols for key, cols in sets.items() if key != "base") and removed["valve"] > 0
    sets, skipped, _ = hpo.ablation_sets("VG11", "forecast", {"task": "forecast", "data": {"inputs": "all"}},
                                         {"input_set": "default"}, dictionary=columns)
    assert "VG11" in sets["no_pressure"] and "PressAct" not in sets["no_pressure"]  # a forecast keeps its own history
    assert hpo.spread_parts("x1_vs_tempc_sp_MFCMon_L.POS_cv3_best") == {
        "source": "x1_vs_tempc", "target": "MFCMon_L.POS", "fold": 3, "tag": "best", "name": "x1_vs_tempc_sp_MFCMon_L.POS"}
    assert hpo.spread_parts("x1_vs_ppos_cycle_cv1_cur") is None


def test_outcomes_follow_the_evidence():
    record = {"mean": 1.0, "sd_pct": 3.0}
    assert board.outcome(_row("a", top={"mean": 0.7}))["text"] == "확정 -30.0%"
    assert board.outcome(_row("a", top={"mean": 1.01}))["cls"] == "none"
    folds = [{"fold": f"cv{i}", "current": 1.0, "best": 0.9, "change_pct": -10.0 if i < 5 else 2.0} for i in range(1, 6)]
    assert board.outcome(_row("a", top={"mean": 0.7}, cv={"folds": folds}))["text"] == "교차검증 4/5 · 채택 권장"
    assert board.outcome(_row("a", top={"mean": 0.7}), decision={"kind": "adopt"})["text"] == "채택 -30.0%"
    adopted = board.outcome(_row("a", top={"mean": 0.7}, cv={"folds": folds}), decision={"kind": "adopt"})
    assert (adopted["text"], adopted["short"]) == ("채택 · 교차검증 -7.6%", "채택 -7.6%")  # the number it was adopted on
    again = _row("a", top={"mean": 0.7}, followups=[{"kind": "교차검증 확인", "status": "queued"}])
    assert board.outcome(again, decision={"kind": "recheck"})["text"] == "다시 확인 대기"
    auto = _row("a", record=record, top=None, auto={"gain_pct": 4.0, "need_pct": 6.0, "queued": False})
    assert board.outcome(auto)["text"] == "판단 불가 · 편차 3%"
    assert board.outcome(_row("a", state="running", finished=3))["cls"] == "run"


def test_queue_undo_window_reorder_and_take_out(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "ensure_worker", lambda work_root: False)
    doc = {"name": "e1", "task": "forecast", "targets": ["VG11"], "models": ["ridge"]}
    a = launch.submit(tmp_path, doc, gpus="cpu", hold_seconds=10)
    b = launch.submit(tmp_path, {**doc, "name": "e2"}, gpus="cpu")
    c = launch.submit(tmp_path, {**doc, "name": "e3"}, gpus="cpu")
    assert launch.held_seconds(a) > 5 and launch.held_seconds(b) == 0
    held: list[float] = []
    assert launch._next(tmp_path, held).name == b["id"] and 5 < held[0] <= 10  # a waits out its undo window
    previous = launch.move_group_to_front(tmp_path, [c["id"]])
    assert launch._next(tmp_path).name == c["id"]
    assert launch.set_priorities(tmp_path, previous) == 1 and launch._next(tmp_path).name == b["id"]
    assert launch.remove(tmp_path, [b["id"]]) == [b["id"]] and launch._next(tmp_path).name == c["id"]
    assert launch.restore(tmp_path, [b["id"]]) == [b["id"]] and launch._next(tmp_path).name == b["id"]
    out = launch.undo(tmp_path, [a["id"], "20990101-000000-00000"])
    assert out == {"undone": [a["id"]], "late": ["20990101-000000-00000"]}
    assert a["id"] not in [q["id"] for q in launch.list_requests(tmp_path)]
    assert next(q for q in launch.list_requests(tmp_path, include_hidden=True) if q["id"] == a["id"])["undone"]
    with pytest.raises(launch.LaunchError):
        launch.remove(tmp_path, ["../elsewhere"])


def test_schedule_lines_and_idle_time():
    from ald_lab.report import ops

    now = datetime(2026, 12, 19, 23, 0)
    views = board.study_views([_row("s1"), _row("s2", state="queued", finished=0)], [], {})
    requests = [
        {"id": "1", "name": "s1", "kind": "hpo", "status": "done", "started": "2026-12-19T08:00:00",
         "finished": "2026-12-19T14:00:00", "created": "2026-12-19T08:00:00"},
        {"id": "2", "name": "s1_top5", "kind": "experiment", "status": "done", "started": "2026-12-19T14:00:00",
         "finished": "2026-12-19T15:00:00", "created": "2026-12-19T08:00:00"},
        {"id": "3", "name": "s2", "kind": "hpo", "status": "queued", "created": "2026-12-19T09:00:00"},
    ]
    plan = [{"id": "3", "status": "queued", "kind": "극한 탐색", "study": "s2", "start_at": "2026-12-19T23:00:00",
             "end_at": "2026-12-20T05:00:00", "progress": (0, 150)}]
    lines = board.schedule(views, requests, plan, now)
    assert [ln["name"] for ln in lines] == ["s1", "s2"] and [s["role"] for s in lines[0]["spans"]] == ["search", "confirm"]
    hours, gaps = ops.idle_gaps(requests, now - timedelta(hours=16), now)
    assert round(hours, 1) == 8.0 and gaps == [(datetime(2026, 12, 19, 15, 0), now)]  # counted from the first run


def test_adoption_card_lists_the_settings_that_change():
    from ald_lab.report import ops

    view = {"ranked": [{"number": 3, "params": {"d_model": 128}},
                       {"number": 7, "params": {"d_model": 64, "train.lr": 0.001, "patch_seconds": 4, "stride_ratio": 0.5,
                                                "norm": "layer", "train.patience": 9}}],
            "top": {"label": "x_r2"},  # the confirmation's best was the 2nd best trial
            "reference_params": {"d_model": 32, "train.lr": 0.001, "patch_seconds": 4, "stride_seconds": 2, "norm": "batch"}}
    changed, same, number = ops.settings_diff(view)
    assert number == 7 and changed == [("norm", "batch", "layer"), ("d_model", 32, 64)]
    assert ("stride_seconds", 2.0) in same and ("train.lr", 0.001) in same
    assert ops.change_words("norm", "batch", "layer") == "배치 통계 대신 시점마다 정규화"
    assert ops.change_words("d_model", 32, 64) == "표현 폭이 넓어짐" and ops._value("window.context_seconds", 192) == "192초"


def test_a_rechecked_study_comes_back_once_its_check_ends():
    """다시 확인 sends a study away until its seed 45 · 46 requests end; then 채택 or 보류 is asked again, without a
    second 다시 확인."""

    from ald_lab.report import ops

    folds = [{"fold": f"cv{k}", "current": 1.0, "best": 0.9, "change_pct": -10.0} for k in range(1, 6)]
    base = {"name": "s1", "kind": "cycle", "title": "s1", "cv": {"folds": folds}, "followups": []}
    assert ops.adoption_ready({"views": [base]}) == [base]
    assert ops.adoption_ready({"views": [dict(base, decision={"kind": "adopt"})]}) == []
    away = dict(base, decision={"kind": "recheck"}, followups=[{"kind": "교차검증 확인", "status": "queued"}])
    assert ops.adoption_ready({"views": [away]}) == []
    back = dict(base, decision={"kind": "recheck"})
    assert ops.adoption_ready({"views": [back]}) == [back]
    assert ops.rechecked(back) and not ops.rechecked(base)
    assert ops.adoption_ready({"views": [dict(base, folds=None, cv={"folds": folds[:4]})]}) == []  # 4 of 5 folds


def test_charts_merge_touching_blocks_and_keep_top_labels_apart():
    from ald_lab.report import opscharts as oc

    t = datetime(2026, 12, 20, 8, 0)
    blocks = [{"start": t + timedelta(minutes=3 * i), "end": t + timedelta(minutes=3 * i + 3), "cls": "o-cv",
               "state": "queued"} for i in range(10)]  # one study's ten check requests
    blocks.append({"start": t + timedelta(hours=3), "end": t + timedelta(hours=4), "cls": "o-cv", "state": "queued"})
    merged = oc.merge_blocks(blocks)
    assert len(merged) == 2 and merged[0]["end"] == t + timedelta(minutes=30)
    now = datetime(2026, 12, 20, 0, 40)
    row = {"label": "a", "blocks": [{"start": now - timedelta(hours=2), "end": now + timedelta(hours=1), "cls": "o-search",
                                     "state": "running"}]}
    svg = oc.lanes([row], now, now - timedelta(days=6), now + timedelta(days=1), empty_from=now + timedelta(hours=1))
    assert "지금 12-20 00:40 · 01:40부터 대기열 비어 있음" in svg  # close together: one label, not two on top of each other
    svg = oc.lanes([row], now, now - timedelta(days=6), now + timedelta(days=2), empty_from=now + timedelta(hours=25))
    assert "12-21 01:40부터 대기열 비어 있음" in svg  # another day: the date too, not a bare time read as today


def test_notes_stay_off_the_row_labels_and_one_average_per_check():
    """A row's note goes after its blocks, into a gap between them, or is cut with the full text as a tooltip; it
    never runs over the row labels at the left (12-21). The fold chart shows one average, the one the verdict uses."""

    from ald_lab.report import opscharts as oc

    assert oc.note_spot([(200, 300), (800, 900)], [300], [800], 200, 174, 1120) == (306, "start", 488)  # next to the result
    assert oc.note_spot([(200, 300), (700, 1100)], [], [], 200, 174, 1120) == (306, "start", 388)  # a gap, not left of 200
    assert oc.note_spot([(200, 900)], [], [], 400, 174, 1120) == (906, "start", 214)  # the widest place, cut to fit
    assert oc.note_spot([(180, 1100)], [], [], 300, 174, 1120)[:2] == (180, "start")  # no room: over its own bars
    assert oc.fit_text("abc", 11.5, 100) == "abc" and oc.fit_text("가나다", 11.5, 5) == ""
    cut = oc.fit_text("교차검증 4/5 · 채택 권장", 11.5, 60)
    assert cut.endswith("…") and oc.text_width(cut, 11.5) <= 60
    now = datetime(2026, 12, 20, 0, 40)
    t0, t1 = now - timedelta(days=6), now + timedelta(days=1)
    row = {"label": "a", "note": "긴 판단 문구 " * 30, "blocks": [{"start": t0, "end": t1, "cls": "o-search", "state": "done"}]}
    svg = oc.lanes([row], now, t0, t1)
    assert f"<title>{row['note']}</title>" in svg and "…</text>" in svg
    folds = [{"fold": f"cv{i}", "current": 1.0, "best": 0.9, "change_pct": -10.0 if i < 5 else 2.0} for i in range(1, 6)]
    chart = oc.fold_dumbbell(folds, "℃")
    assert "묶음별 변화의 평균 (판정 기준)" in chart and "-7.6%" in chart and "MAE 평균" not in chart


def test_older_searches_and_their_verdicts():
    """A search that ran before the queue kept requests is replaced by a queued re-search, and a finished search
    without an automatic decision gets the same verdict rule (best trial against max(5%, 2 seed SD))."""

    base = {"target": "VG11", "base": "b", "objective": "mae", "model": "patchtst"}
    rows = [{**base, "name": "x1_a", "state": "done", "finished": 150}, {**base, "name": "x1r_a", "state": "running", "finished": 3}]
    reqs = [{"id": "1", "name": "x1r_a", "kind": "hpo", "status": "running", "created": "2026-12-19T23:10:00"}]
    assert board.superseded(rows, reqs) == {"x1_a": "x1r_a"} and board.superseded(rows, []) == {}
    done = {"target": "T", "state": "done"}
    assert board.outcome({**done, "record": {"mean": 1.0, "sd_pct": 27.0}, "best": 0.925})["text"] == "판단 불가 · 편차 27%"
    assert board.outcome({**done, "record": {"mean": 1.0, "sd_pct": 1.0}, "best": 0.97})["text"] == "개선 작음 -3.0%"
    assert board.outcome({**done, "record": {"mean": 1.0, "sd_pct": 1.0}, "best": 0.8})["text"] == "탐색 최고 -20.0% (확정 전)"


def test_report_files_read_without_problems():
    """The experiment-end reports kept in the repository (private copy only) read without problems: every proposal
    names a way the queue knows, ids are unique, and a study the opinions name has the form of a study name."""

    files = sorted(board.REPORTS_DIR.glob("*.yaml")) if board.REPORTS_DIR.is_dir() else []
    if not files:
        pytest.skip("no report files in this copy")
    for path in files:
        report = board.load_report(path)
        assert not report["problems"], (path.name, report["problems"])
        assert report["id"] == path.stem and report["date"] and report["sections"], path.name
        ids = [p["id"] for p in report["proposals"]]
        assert len(ids) == len(set(ids)), path.name
        assert all(p["action"].get("kind") in board.ACTIONS for p in report["proposals"] if p["action"]), path.name
        assert all(name.startswith("x") for name in report["opinions"]), path.name
        lines = [*(x for sec in report["sections"] for x in (*sec["text"], *sec["bullets"])),
                 *(x for items in report["opinions"].values() for x in items)]
        assert all(isinstance(x, str) for x in lines), (path.name, [x for x in lines if not isinstance(x, str)])


def test_long_horizon_card_indexes_every_method_to_the_recipe_schedule(tmp_path):
    """장기 예측 L0: per target each method's error at each distance against 레시피 일정 평균 (= 100), from the newest
    run of the experiment only; the most accurate method per distance leaves out the references that know the future
    step times; the per-job file adds the step-change split and the p90."""

    from ald_lab.report import ops

    exp = tmp_path / "experiments" / board.LONG_EXPERIMENT / "20261227-010000"
    rows = []
    for label, (near, far) in {"schedule": (1.0, 2.0), "analog": (0.5, 3.0), "template": (0.2, 0.4),
                               "persistence": (0.4, 9.0)}.items():
        job = f"VG11__{label}"
        (exp / "jobs" / job).mkdir(parents=True)
        metrics = {"p90_by_horizon": {"60s": 1.5}, "by_horizon_step": {"60s": {"same": 0.1, "changed": 0.9, "changed_share": 0.25}}}
        (exp / "jobs" / job / "metrics_validation.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")
        rows.append({"base": board.LONG_EXPERIMENT, "stamp": exp.name, "status": "완료", "job_status": "ok", "target": "VG11",
                     "unit": "Torr", "label": label, "mae": (near + far) / 2, "mae_60s": near, "mae_1800s": far,
                     "exp_dir": str(exp), "job_id": job})
    rows.append({**rows[0], "stamp": "20261226-000000", "mae_60s": 99.0})  # an older run of the same experiment
    rows.append({**rows[0], "base": "other", "mae_60s": 99.0})
    data = board.long_rows(pd.DataFrame(rows))
    assert data["horizons"] == [60, 1800] and data["stamp"] == exp.name and not data["running"]
    vg = data["targets"][0]
    assert vg["methods"]["schedule"]["index"] == {60: 100.0, 1800: 100.0}
    assert vg["methods"]["analog"]["index"] == {60: pytest.approx(50.0), 1800: pytest.approx(150.0)}
    assert vg["best"] == {60: "persistence", 1800: "schedule"}  # not 레시피 평균 with the real step times
    assert vg["methods"]["analog"]["detail"][60] == {"p90": 1.5, "same": 0.1, "changed": 0.9, "changed_share": 0.25}
    assert vg["methods"]["analog"]["detail"][1800] == {"p90": None}
    assert board.long_rows(pd.DataFrame(rows[-1:])) is None and board.long_rows(None) is None

    card = ops.z_long({"ledger": pd.DataFrame(rows)})
    assert card.count('class="o-sm"') == 1 and "1분 뒤" in card and "30분 뒤" in card
    assert "궤적 완성 · 30분 뒤: MAE 3 Torr (레시피 일정 평균 2의 150%)" in card and "step 바뀜 25%" in card
    assert "o-lmover" in card  # 현재값 유지 at 30 min (450) sits on the top edge, hollow
    assert "제안을 넣으면" in ops.z_long({"ledger": None})
    waiting = ops.z_long({"ledger": None, "requests": [{"name": board.LONG_EXPERIMENT, "status": "queued"}]})
    assert "대기열에 있음" in waiting and "제안을 넣으면" not in waiting


def test_long_horizon_l1_card_puts_each_patchtst_variant_against_the_best_l0_baseline(tmp_path):
    """장기 예측 L1: the PatchTST variants indexed to L1's own 레시피 일정 평균 (= 100), plus the L0 baseline that was
    best at each distance as one dashed line (indexed to the same reference) whose points name the method; the table
    names the most accurate PatchTST variant per distance. No card before L1 is queued."""

    from ald_lab.report import ops

    def runs(base, stamp, values):
        exp = tmp_path / "experiments" / base / stamp
        out = []
        for label, (near, far) in values.items():
            job = f"VG11__{label}"
            (exp / "jobs" / job).mkdir(parents=True)
            out.append({"base": base, "stamp": stamp, "status": "완료", "job_status": "ok", "target": "VG11", "unit": "Torr",
                        "label": label, "mae": (near + far) / 2, "mae_60s": near, "mae_1800s": far, "exp_dir": str(exp),
                        "job_id": job})
        return out

    l0 = runs(board.LONG_EXPERIMENT, "20261227-010000", {"schedule": (1.0, 2.0), "offset_plan": (0.5, 2.4),
                                                         "template": (0.1, 0.2)})
    l1 = runs(board.LONG_L1_EXPERIMENT, "20261228-010000", {"schedule": (1.0, 2.0), "persistence": (0.4, 9.0),
                                                            "patchtst_l1": (0.3, 4.0), "patchtst_l1_dev": (0.35, 1.5),
                                                            "patchtst_l1_norevin": (0.25, 3.0)})
    ledger = pd.DataFrame(l0 + l1)
    data = board.long_l1_rows(ledger)
    vg = data["targets"][0]
    assert data["stamp"] == "20261228-010000" and data["horizons"] == [60, 1800]
    assert vg["methods"]["l0_best"]["names"] == {60: "offset_plan", 1800: "schedule"}  # not the step-time reference
    assert vg["methods"]["l0_best"]["index"] == {60: pytest.approx(50.0), 1800: pytest.approx(100.0)}
    assert vg["methods"]["patchtst_l1_dev"]["index"][1800] == pytest.approx(75.0)
    assert vg["best_patchtst"] == {60: "patchtst_l1_norevin", 1800: "patchtst_l1_dev"}
    assert board.long_l1_rows(pd.DataFrame(l0)) is None

    card = ops.z_long_l1({"ledger": ledger})
    assert card.count('class="o-sm"') == 1 and "PatchTST 기법별" in card
    assert "L0 최선 기준선 (편차 유지) · 1분 뒤: MAE 0.5 Torr (레시피 일정 평균 1의 50%)" in card
    assert "+ 편차 학습 · 30분 뒤: MAE 1.5 Torr (레시피 일정 평균 2의 75%)" in card
    assert "<b>PatchTST · RevIN 끔</b> 25" in card and "L0 최선 레시피 일정 평균 100" in card
    assert ops.z_long_l1({"ledger": pd.DataFrame(l0)}) == "" and ops.z_long_l1({"ledger": None}) == ""
    waiting = ops.z_long_l1({"ledger": None, "requests": [{"name": board.LONG_L1_EXPERIMENT, "status": "running"}]})
    assert "진행 중" in waiting and "PatchTST 기법별" in waiting

