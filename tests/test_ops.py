"""실험 운영 screens on a real study (synthetic data): what the screens show for a confirmed gain and an
experiment-end report, and the API behind their buttons (one click with 되돌리기, reordering, decisions, notes,
the view-only server)."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("optuna")

from ald_lab import board, launch

from .test_hpo import _ledger_reference, _study
from .test_training import lab  # noqa: F401  (fixture)

REPORT = {
    "id": "t1", "date": "2026-12-19", "title": "시험 보고", "scope": "합성 데이터",
    "sections": [{"heading": "의미", "text": ["**굵게** 쓴 결론"]},
                 {"heading": "결과", "chart": {"kind": "bars", "items": [["VG11", -12.5], ["NH3", 3.0]]}},
                 {"heading": "판단할 때 볼 점", "bullets": ["seed 편차"]}],
    "proposals": [
        {"id": "cv", "title": "확정 개선 교차검증", "short": "교차검증", "why": "다른 run에서도 유지되는지",
         "action": {"kind": "cv_check", "studies": "confirmed"}},
        {"id": "pair", "title": "0.5초 조합 다시 계산", "why": "채택한 설정으로", "after": "adopt", "hours": 1,
         "action": {"kind": "experiments", "names": ["synthetic"]}},
    ],
    "opinions": {"opsy": ["검토 의견 한 줄"]},
}


@pytest.fixture
def study_lab(lab, tmp_path, monkeypatch):  # noqa: F811
    """A finished two-trial study whose top-5 confirmation beat its record, an experiment-end report with two
    proposals, and the experiment the second one queues."""

    from ald_lab import hpo

    paths, split_path = lab
    base = _ledger_reference(tmp_path, split_path, paths)
    study = _study(tmp_path, base, name="opsy", trials=2, enqueue=[], pruner={"kind": "none"},
                   enqueue_from={"experiment": "synthetic", "min_seeds": 2}, space={"d_model": [8, 16]})
    hpo.run_study(study, paths, devices=["cpu"])
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: [study])
    monkeypatch.setattr(launch, "ensure_worker", lambda work_root: False)
    monkeypatch.setattr(hpo, "top_results", lambda spec, paths_: {"label": "opsy_r1", "mean": 1e-9, "seeds": 3,
                                                                   "settings": 1})  # a confirmation far below
    reports = tmp_path / "reports_cfg"
    reports.mkdir()
    (reports / "2026-12-19_t1.yaml").write_text(yaml.safe_dump(REPORT, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(board, "REPORTS_DIR", reports)
    folder = tmp_path / "experiments_cfg"
    folder.mkdir()
    (folder / "synthetic.yaml").write_text(base.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(launch, "EXPERIMENTS_DIR", folder)
    return paths


def test_screens_follow_the_study_and_the_report(study_lab, monkeypatch):
    from ald_lab import hpo
    from ald_lab.report import ops

    paths = study_lab
    state = ops.gather(paths)
    assert not state["error"]
    view = state["by_name"]["opsy"]
    assert view["outcome"]["cls"] == "good" and view["outcome"]["text"].startswith("확정")
    page = "".join(ops.sections(state, live=True).values())
    assert "시험 보고" in page and "<b>굵게</b> 쓴 결론" in page and 'data-prop="t1:cv"' in page and "채택 뒤" in page
    assert 'aria-label="실험 일정"' in page and 'data-prop="t1:cv"' in ops.zones(state, live=True)["progress-gantt"]
    assert ops.badges(state) == {"decide": {"n": 1, "hot": True}, "launch": {"n": 1, "hot": True}}
    quiet = "".join(ops.sections(state, live=False).values())
    assert 'data-act="props"' not in quiet and "<textarea" not in quiet  # view-only: nothing to type or confirm
    assert "Claude" not in page + quiet + ops.OPS_JS  # the screens name no assistant (user request 12-21)
    assert "o-repfold" not in page  # a report still to confirm is read in full
    # five folds in: the study waits for 채택 or 보류, with the review opinion and the settings that change
    folds = [{"fold": f"cv{i}", "current": 1.0, "best": 0.9, "change_pct": -10.0} for i in range(1, 6)]
    monkeypatch.setattr(hpo, "cv_results", lambda spec, paths_: {"metric": "mae", "folds": folds, "verdict": "채택 권장"})
    hpo._STATUS_CACHE.clear()
    state = ops.gather(paths)
    adopt = ops.zones(state, live=True)["decide-adopt"]
    assert "채택 판단 · " in adopt and "검토 의견 한 줄" in adopt and 'data-kind="recheck"' in adopt
    assert "채택 권장 · 5 / 5 묶음" in adopt and "지금 설정과 같습니다" in adopt  # the best trial is the record's setting
    assert ops.badges(state)["decide"]["n"] == 2
    # 다시 확인 chosen and its requests ended (none queued here): asked again, without a second 다시 확인
    board.add_decision(paths.work_root, "recheck", "opsy")
    adopt = ops.zones(ops.gather(paths), live=True)["decide-adopt"]
    assert "다시 확인 끝남" in adopt and 'data-kind="adopt"' in adopt and 'data-kind="recheck"' not in adopt
    # 채택: the card leaves, the decision is listed with one button to change it, and the labels carry the check
    board.add_decision(paths.work_root, "adopt", "opsy")
    state = ops.gather(paths)
    zones = ops.zones(state, live=True)
    assert zones["decide-adopt"] == "" and "보류로 바꾸기" in zones["decide-decided"]
    assert 'data-kind="hold"' in zones["decide-decided"] and "5/5 · 평균 -10.0%" in zones["decide-decided"]
    assert state["by_name"]["opsy"]["outcome"]["text"] == "채택 · 교차검증 -10.0%"
    assert "채택함 · 채택 권장" in zones["progress-cv"] and "채택 1건" in zones["decide-history"]
    assert "보류로 바꾸기" not in ops.zones(state, live=False)["decide-decided"]  # view-only: no button
    # the report confirmed: its body folds, a proposal that cannot go in is one line, the adoption opened the other
    board.add_decision(paths.work_root, "report", "report:t1")
    state = ops.gather(paths)
    decide = ops.sections(state, live=True)["ops-decide"]
    assert "o-repfold" in decide and 'data-key="prop-t1:cv"' in decide and 'data-prop="t1:pair"' in decide
    assert ops.badges(state) == {"decide": {"n": 0, "hot": False}, "launch": {"n": 1, "hot": True}}


def test_a_batch_leaves_out_only_the_study_it_cannot_queue(study_lab, tmp_path, monkeypatch):
    """Checks are built and validated study by study: a setting the queue refuses keeps that study out, with its
    name and reason, and the others go in (12-21: one refused setting kept a whole batch of checks out)."""

    from ald_lab import hpo
    from ald_lab.server import Lab

    paths = study_lab
    study = hpo.study_files()[0]
    other = tmp_path / "opsy2.yaml"
    other.write_text(yaml.safe_dump({**yaml.safe_load(study.read_text(encoding="utf-8")), "name": "opsy2"},
                                    allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: [study, other])
    real = hpo.cv_check_docs

    def checks(spec, paths_, **kw):
        if spec.name != "opsy2":
            return real(spec, paths_, **kw)
        docs = real(hpo.load_study(study), paths_, **kw)
        for doc in docs:
            doc["name"] = doc["name"].replace("opsy", "opsy2", 1)
        docs[1]["models"][0]["params"].update(d_model=30, n_heads=4)  # a setting the model cannot build
        return docs

    monkeypatch.setattr(hpo, "cv_check_docs", checks)
    out = Lab(paths, examples=False).cv_queue(["opsy2", "opsy"], "cpu")
    assert out["studies"] == ["opsy"] and len(out["ids"]) == 10
    assert len(out["skipped"]) == 1 and out["skipped"][0].startswith("opsy2: patchtst: d_model 30")


def test_operation_api(study_lab, monkeypatch):
    from ald_lab.report import ops
    from ald_lab.server import Lab, make_handler

    from .test_server import _http

    paths = study_lab
    server = Lab(paths, examples=False)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(server))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        doc = _http(port, "/api/ops")
        assert {"progress-gantt", "decide-props", "launch-queue"} <= set(doc["zones"]) and doc["badges"]["decide"]["n"] == 1
        assert _http(port, "/api/settings", {"gpus": "cpu"})["gpus"] == "cpu" and _http(port, "/api/settings")["gpus"] == "cpu"
        # 제안대로 넣기: the checked proposals, the memo, then 되돌리기
        out = _http(port, "/api/proposals/queue", {"report": "t1", "ids": ["cv", "pair"], "memo": "좋아요", "undo": True})
        assert len(out["ids"]) == 10 and [d["id"] for d in out["done"]] == ["cv"] and "채택 뒤" in out["skipped"][0]
        queued = launch.list_requests(paths.work_root)
        assert len(queued) == 10 and all(q["gpus"] == "cpu" and launch.held_seconds(q) > 0 for q in queued)
        decisions = _http(port, "/api/decisions")
        assert decisions["reports"][0]["confirmed"]["text"] == "좋아요" and decisions["notes"][0]["text"] == "좋아요"
        assert "채택 뒤" in decisions["reports"][0]["confirmed"]["skipped"][0]  # kept, and shown on the card
        acts = ops.zones(ops.gather(paths), live=True)["decide-acts"]
        assert "건너뜀 1건" in acts and "채택 뒤" in acts
        assert sorted(_http(port, "/api/undo", {"ids": out["ids"]})["undone"]) == sorted(out["ids"])
        assert not launch.list_requests(paths.work_root)
        _http(port, "/api/decide", {"kind": "withdraw", "target": "report:t1"})
        assert _http(port, "/api/decisions")["reports"][0]["confirmed"] is None
        assert "error" in _http(port, "/api/proposals/queue", {"report": "t1", "ids": ["nope"]})
        # decisions on a study, notes
        assert _http(port, "/api/decide", {"kind": "adopt", "target": "opsy", "text": "채택 이유"})["entry"]["kind"] == "adopt"
        assert ops.gather(paths)["by_name"]["opsy"]["outcome"]["text"].startswith("채택")
        # an experiment proposal keeps the report's hours, so the queue's timetable goes on past it
        from datetime import datetime

        from ald_lab import hpo

        out = _http(port, "/api/proposals/queue", {"report": "t1", "ids": ["pair"], "undo": True})
        assert [d["id"] for d in out["done"]] == ["pair"], out["skipped"]
        queued = launch.list_requests(paths.work_root)
        assert [(q["estimate_minutes"], q["estimate_note"]) for q in queued] == [(60.0, "보고서 제안의 예상 시간")]
        plan = hpo.queue_plan([], queued, datetime.now())
        assert plan[0]["basis"] == "보고서 제안의 예상 시간" and plan[0]["end_at"]
        assert sorted(_http(port, "/api/undo", {"ids": out["ids"]})["undone"]) == sorted(out["ids"])
        assert "error" in _http(port, "/api/decide", {"kind": "adopt", "target": "nothing"})
        assert "error" in _http(port, "/api/note", {"target": "opsy", "text": ""})
        assert _http(port, "/api/note", {"target": "opsy", "text": "window 길게"})["entry"]["kind"] == "note"
        # one click, reorder, take out and put back
        ids = _http(port, "/api/hpo/cvcheck", {"name": "opsy", "undo": True})["ids"]
        assert len(ids) == 10 and "error" in _http(port, "/api/decide", {"kind": "recheck", "target": "opsy"})
        previous = _http(port, "/api/queue/front", {"ids": ids[5:]})["previous"]
        assert launch.run_order(launch.list_requests(paths.work_root))[0]["id"] == ids[5]
        assert _http(port, "/api/queue/priorities", {"priorities": previous})["changed"] == 5
        assert launch.run_order(launch.list_requests(paths.work_root))[0]["id"] == ids[0]
        assert _http(port, "/api/queue/remove", {"ids": ids[:2]})["ids"] == ids[:2]
        assert launch.run_order(launch.list_requests(paths.work_root))[0]["id"] == ids[2]
        assert _http(port, "/api/queue/restore", {"ids": ids[:2]})["ids"] == ids[:2]
        assert "error" in _http(port, "/api/queue/remove", {"ids": ["../x"]}) and "error" in _http(port, "/api/undo", {})
        # the view-only server shows the same screens without buttons and refuses every change
        monkeypatch.setenv("ALD_DASHBOARD_RUN", "0")
        server.hpo_changed()
        assert "실행이 꺼져" in _http(port, "/api/decide", {"kind": "hold", "target": "opsy"})["error"]
        assert "실행이 꺼져" in _http(port, "/api/settings", {"gpus": "0"})["error"]
        assert _http(port, "/api/decisions")["current"]["opsy"]["kind"] == "adopt" and _http(port, "/api/ops")["zones"]
    finally:
        httpd.shutdown()
        httpd.server_close()



REPORT_2 = {
    "id": "t2", "date": "2026-12-20", "title": "전파 보고", "scope": "합성 데이터",
    "sections": [{"heading": "의미", "text": ["전파와 P1"]}],
    "proposals": [
        {"id": "sp", "title": "설정 전파", "why": "다른 대상에도 맞는지",
         "action": {"kind": "spread", "pairs": {"opsy": ["TempAct_C"]}}},
        {"id": "p1", "title": "신호 묶음 빼기", "why": "어떤 묶음이 필요한지", "action": {"kind": "ablation", "studies": ["opsy"]}},
    ],
}


def test_spread_and_p1_from_the_report_to_the_screens(study_lab, lab, tmp_path, monkeypatch):  # noqa: F811
    from ald_lab import hpo
    from ald_lab.report import ops
    from ald_lab.server import Lab, make_handler
    from ald_lab.training.runner import run_experiment

    from .test_hpo import SMALL
    from .test_server import _http
    from .test_training import _config

    paths = study_lab
    _, split_path = lab
    more = tmp_path / "more"
    more.mkdir()
    run_experiment(_config(more, split_path, targets=["TempAct_C"], seeds=[1, 2], models=[
        {"name": "patchtst", "params": {**SMALL, "d_model": 8, "d_ff": 16, "stride_seconds": 2}}]),
        paths, devices=["cpu"])  # the record of the target the study's setting spreads to
    (board.REPORTS_DIR / "2026-12-20_t2.yaml").write_text(yaml.safe_dump(REPORT_2, allow_unicode=True), encoding="utf-8")
    server = Lab(paths, examples=False)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(server))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        _http(port, "/api/settings", {"gpus": "cpu"})
        props = ops.zones(ops.gather(paths), live=True)["decide-props"]
        assert "채택 기다림 1개" in props and "결정 기다림 1개" in props and "채택을 기다리는 탐색" in props
        refused = _http(port, "/api/proposals/queue", {"report": "t2", "ids": ["sp", "p1"]})["error"]
        assert "채택 기다림" in refused and "결정 기다림" in refused  # both wait for the study's decision
        _http(port, "/api/decide", {"kind": "adopt", "target": "opsy"})
        out = _http(port, "/api/proposals/queue", {"report": "t2", "ids": ["sp", "p1"], "undo": True})
        assert [d["id"] for d in out["done"]] == ["sp", "p1"] and len(out["ids"]) == 11, out["skipped"]
        queued = {q["name"]: q for q in launch.list_requests(paths.work_root)}
        assert sorted(queued)[:2] == ["opsy_p1", "opsy_sp_TempAct_C_cv1_best"] and len(queued) == 11
        assert all(q.get("estimate_minutes") is not None for q in queued.values())  # from the records' training time
        state = ops.gather(paths)
        assert not state["error"] and [s["name"] for s in state["spreads"]] == ["opsy_sp_TempAct_C"]
        zones = ops.zones(state, live=True)
        assert "전파 1개" in zones["progress-cv"] and "대기열에 있음" in zones["progress-p1"]
        assert "온도 C" in zones["launch-queue"] and "신호 빼기" in zones["launch-queue"]
        again = _http(port, "/api/proposals/queue", {"report": "t2", "ids": ["sp", "p1"]})["error"]
        assert again.count("대기열에 있음 1개") == 2  # not offered twice
        assert sorted(_http(port, "/api/undo", {"ids": out["ids"]})["undone"]) == sorted(out["ids"])
        # finished: the target waits for its own 채택 or 보류, and P1 fills the target × group grid
        (paths.work_root / "experiments" / "opsy_sp_TempAct_C_cv1_cur").mkdir()  # a fold that ran leaves its folder
        folds = [{"fold": f"cv{i}", "current": 1.0, "best": 0.9, "change_pct": -10.0} for i in range(1, 6)]
        monkeypatch.setattr(hpo, "cv_results", lambda spec, paths_: {"metric": "mae", "folds": folds, "verdict": ""}
                            if spec.name == "opsy_sp_TempAct_C" else None)
        groups = [{"key": k, "name": w, "removed": 3, "change_pct": c, "state": s, "seeds": 2}
                  for (k, w), (c, s) in zip(hpo.SIGNAL_GROUPS.items(), [(12.0, "need"), (-8.0, "drop")] + [(1.0, "same")] * 7)]
        result = {"metric": "mae", "setting": "best", "base": {"mean": 1.0, "seeds": 2, "sd_pct": 1.0}, "need_pct": 5.0,
                  "groups": groups, "failed": {}, "done": True}
        monkeypatch.setattr(hpo, "ablation_results", lambda spec, paths_: result)
        hpo._STATUS_CACHE.clear()
        zones = ops.zones(ops.gather(paths), live=True)
        assert "전파 판단 · " in zones["decide-adopt"] and 'data-target="opsy_sp_TempAct_C"' in zones["decide-adopt"]
        assert "신호 묶음을 하나씩 뺐을 때 오차 변화" in zones["progress-p1"] and "+12.0%" in zones["progress-p1"]
        assert "빼면 나빠짐: 압력계 +12.0%" in zones["progress-p1"]
        assert _http(port, "/api/decide", {"kind": "hold", "target": "opsy_sp_TempAct_C"})["entry"]["kind"] == "hold"
        assert "전파 판단 · " not in ops.zones(ops.gather(paths), live=True)["decide-adopt"]
        assert "error" in _http(port, "/api/decide", {"kind": "adopt", "target": "nothing_sp_TempAct_C"})
        assert "error" in _http(port, "/api/decide", {"kind": "adopt", "target": "opsy_sp_TempAct_C_cv1_cur"})
    finally:
        httpd.shutdown()
        httpd.server_close()


REPORT_3 = {
    "id": "t3", "date": "2026-12-22", "title": "비교 보고", "scope": "합성 데이터",
    "sections": [{"heading": "의미", "text": ["P3와 N2"]}],
    "proposals": [
        {"id": "p3", "title": "0.5초 비교", "why": "0.5초로 배우면 나은지",
         "action": {"kind": "fcx", "variants": ["05", "05cyc"], "targets": ["VG11", "TempAct_C"]}},
        {"id": "n2", "title": "미래 step 계획값", "why": "계획값을 넣으면 나은지",
         "action": {"kind": "fcx", "variants": ["plan"], "targets": ["VG11", "TempAct_C"]}},
    ],
}


def test_forecast_comparisons_from_the_report_to_the_queue(study_lab, lab, tmp_path, monkeypatch):  # noqa: F811
    """P3 and N2 go target by target with the setting in use: a study's adopted setting once decided (its confirmed
    gain waits for the decision), a target without a study its own record's. Their shared 1 s reference is queued
    once; the queue shows a target's runs as one line and the progress screen gets a target × way grid."""

    from ald_lab import hpo
    from ald_lab.report import ops
    from ald_lab.server import Lab, make_handler
    from ald_lab.training.runner import run_experiment

    from .test_hpo import SMALL
    from .test_server import _http
    from .test_training import _config

    paths = study_lab
    _, split_path = lab
    more = tmp_path / "more"
    more.mkdir()
    run_experiment(_config(more, split_path, targets=["TempAct_C"], seeds=[1, 2], models=[
        {"name": "patchtst", "params": {**SMALL, "d_model": 8, "d_ff": 16, "stride_seconds": 2}}]),
        paths, devices=["cpu"])  # TempAct_C has no study: its record is the setting compared
    (board.REPORTS_DIR / "2026-12-22_t3.yaml").write_text(yaml.safe_dump(REPORT_3, allow_unicode=True), encoding="utf-8")
    record_run = hpo.record_run

    def ten_minutes(*args, **kwargs):  # the synthetic record trains in a second: the estimates would round to 0.0
        row = record_run(*args, **kwargs)
        return {**row, "fit_minutes": 10.0} if row else row

    monkeypatch.setattr(hpo, "record_run", ten_minutes)
    server = Lab(paths, examples=False)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(server))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        _http(port, "/api/settings", {"gpus": "cpu"})
        before = ops.zones(ops.gather(paths), live=True)
        props = before["decide-props"]
        assert "대상 1개: 온도 C (지금 설정)" in props and "결정을 기다리는 탐색" in props  # VG11: gain undecided
        assert "요청 3건" in props and "요청 2건" in props and "1초 기준 1건은 다른 미래값 비교 제안과 같이 씀" in props
        assert "2건 · 요청 4건" in before["decide-acts"]  # checked together, the 1 s reference counts once
        assert "data-shared=" in props
        out = _http(port, "/api/proposals/queue", {"report": "t3", "ids": ["p3", "n2"]})
        assert [d["id"] for d in out["done"]] == ["p3", "n2"] and len(out["ids"]) == 4, out["skipped"]
        queued = {q["name"]: q for q in launch.list_requests(paths.work_root)}
        assert sorted(queued) == ["fcx_TempAct_C_cur_05", "fcx_TempAct_C_cur_05cyc", "fcx_TempAct_C_cur_1s",
                                  "fcx_TempAct_C_cur_plan"]  # the 1 s reference once for both proposals
        minutes = {n: q["estimate_minutes"] for n, q in queued.items()}
        # on cpu the 4 seeds train one after another: 4 rounds of the record's 10 minutes, times the way's factor
        assert minutes["fcx_TempAct_C_cur_1s"] == pytest.approx(40.0)
        assert minutes["fcx_TempAct_C_cur_05"] == pytest.approx(40.0 * hpo.FCX_TIME["05"])
        assert minutes["fcx_TempAct_C_cur_plan"] == pytest.approx(40.0 * hpo.FCX_TIME["plan"])
        assert not any(q.get("estimate_wall") for q in queued.values())  # none of them ran before
        state = ops.gather(paths)
        zones = ops.zones(state, live=True)
        assert "온도 C 미래값 비교 (1초 기준 · 0.5초 원본 · 0.5초 사이클 전용 · 미래 step 계획값) · 4건" in zones["launch-queue"]
        assert "온도 C · 지금 설정" in zones["progress-fcx"] and "대기" in zones["progress-fcx"]
        assert "미래값 비교 (P3 · N2)" in zones["progress-gantt"] and "미래값 비교" in zones["launch-timeline"]
        assert ops.check_title("0.5초 비교", None, "fcx_TempAct_C_cur_cv2_05", state) == "온도 C 미래값 0.5초 원본 · 교차검증 2"
        again = _http(port, "/api/proposals/queue", {"report": "t3", "ids": ["p3"]})["error"]
        assert "결정 기다림 1개 · 대기열에 있음 1개" in again
        # adopted: VG11 goes with the study's best setting
        _http(port, "/api/decide", {"kind": "adopt", "target": "opsy"})
        out = _http(port, "/api/proposals/queue", {"report": "t3", "ids": ["p3"], "undo": True})
        names = sorted(q["name"] for q in launch.list_requests(paths.work_root) if q["id"] in out["ids"])
        assert names == ["fcx_VG11_best_05", "fcx_VG11_best_05cyc", "fcx_VG11_best_1s"], out["skipped"]
        doc = yaml.safe_load(next((paths.work_root / "queue").glob("*/experiment.yaml")).read_text(encoding="utf-8"))
        assert doc["study"].startswith("hpo_fcx:")
    finally:
        httpd.shutdown()
        httpd.server_close()

