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
    "opinions": {"opsy": ["Claude 의견 한 줄"]},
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
    # five folds in: the study waits for 채택 or 보류, with Claude's opinion and the settings that change
    folds = [{"fold": f"cv{i}", "current": 1.0, "best": 0.9, "change_pct": -10.0} for i in range(1, 6)]
    monkeypatch.setattr(hpo, "cv_results", lambda spec, paths_: {"metric": "mae", "folds": folds, "verdict": "채택 권장"})
    hpo._STATUS_CACHE.clear()
    state = ops.gather(paths)
    adopt = ops.zones(state, live=True)["decide-adopt"]
    assert "채택 판단 · " in adopt and "Claude 의견 한 줄" in adopt and 'data-kind="recheck"' in adopt
    assert "채택 권장 · 5 / 5 묶음" in adopt and "지금 설정과 같습니다" in adopt  # the best trial is the record's setting
    assert ops.badges(state)["decide"]["n"] == 2
    # 다시 확인 chosen and its requests ended (none queued here): asked again, without a second 다시 확인
    board.add_decision(paths.work_root, "recheck", "opsy")
    adopt = ops.zones(ops.gather(paths), live=True)["decide-adopt"]
    assert "다시 확인 끝남" in adopt and 'data-kind="adopt"' in adopt and 'data-kind="recheck"' not in adopt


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
        assert sorted(_http(port, "/api/undo", {"ids": out["ids"]})["undone"]) == sorted(out["ids"])
        assert not launch.list_requests(paths.work_root)
        _http(port, "/api/decide", {"kind": "withdraw", "target": "report:t1"})
        assert _http(port, "/api/decisions")["reports"][0]["confirmed"] is None
        assert "error" in _http(port, "/api/proposals/queue", {"report": "t1", "ids": ["nope"]})
        # decisions on a study, notes for Claude
        assert _http(port, "/api/decide", {"kind": "adopt", "target": "opsy", "text": "채택 이유"})["entry"]["kind"] == "adopt"
        assert ops.gather(paths)["by_name"]["opsy"]["outcome"]["text"].startswith("채택")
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

