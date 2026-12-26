"""실험 운영 screens: 진행 현황 (graphs only), 결정할 일 (read and decide), 실험 넣기 · 대기열 (one screen),
탐색 결과 and 누적 기록.

A screen is static text (experiment-end reports, memo boxes, the advanced form) plus *zones*
(``<div data-zone=…>``) the lab server recomputes: :data:`OPS_JS` asks ``GET /api/ops`` every 10 s and swaps the
zones that changed, keeping checkboxes, open folds, scroll positions and memo text. Buttons act on one click and
offer 되돌리기 for 10 s (the worker leaves a new request alone that long); only stopping a running request asks
twice. Opened as a file the page shows the moment it was written, without buttons.

Everything comes from :func:`gather` (studies, queue, decisions, reports) and :mod:`ald_lab.board`; charts from
:mod:`.opscharts`. Aggregates only.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import datetime, timedelta
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from .. import board
from ..pairs import read_pairs
from . import opscharts as oc

SCREENS = (  # (section id, name, what is on it); the sidebar puts a thin line between 현황 · 할 일 · 기록
    ("ops-progress", "진행 현황", "일정 · 개선 그래프"),
    ("ops-decide", "결정할 일", "채택 판단 · 보고서"),
    ("ops-launch", "실험 넣기 · 대기열", "제안 · 직접 넣기 · 대기열"),
    ("ops-search", "탐색 결과", "탐색별 상세"),
    ("ops-records", "누적 기록", "GPU 사용 · 모든 요청"),
)
SCREEN_GROUPS = (("ops-progress",), ("ops-decide", "ops-launch"), ("ops-search", "ops-records"))  # 현황 · 할 일 · 기록
SCREEN_ICONS = {
    "ops-progress": '<path d="M3 11.5 12 4l9 7.5"/><path d="M5.5 10v9.5h13V10"/>',
    "ops-decide": '<rect x="4" y="4" width="16" height="16" rx="3.5"/><path d="M8.2 12.2l2.6 2.6 5-5.6"/>',
    "ops-launch": '<circle cx="12" cy="12" r="8.5"/><path d="M12 8v8M8 12h8"/>',
    "ops-search": '<path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>',
    "ops-records": '<rect x="3.5" y="4.5" width="17" height="4" rx="1"/><path d="M5 8.5v11h14v-11M10 12.5h4"/>',
}
BUTTON_ICONS = {
    "tick": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "up": '<path d="M12 19V6M6.5 11.5 12 6l5.5 5.5"/>',
    "x": '<path d="M7 7l10 10M17 7 7 17"/>',
    "stop": '<rect x="7" y="7" width="10" height="10" rx="1.5"/>',
    "log": '<path d="M5 6h14M5 10h14M5 14h9M5 18h6"/>',
}
ROLE_CLASS = {"search": "o-search", "confirm": "o-confirm", "cv": "o-cv", "refcheck": "o-ref", "spread": "o-spread",
              "ablation": "o-abl", "compare": "o-cmp", "other": "o-other"}
ROLE_WORDS = {"search": "탐색", "confirm": "확정", "cv": "교차검증", "refcheck": "재현 확인", "spread": "설정 전파",
              "ablation": "신호 빼기", "compare": "미래값 비교", "other": "실험"}
ACTION_CLASS = {"cv_check": "o-cv", "studies": "o-search", "top": "o-confirm", "experiments": "o-other",
                "spread": "o-spread", "ablation": "o-abl", "fcx": "o-cmp"}
KIND_SHORT = {"극한 탐색": "탐색", "상위 5개 확정": "확정", "교차검증 확인": "교차검증", "재현 확인": "재현 확인",
              "전파 확인": "전파", "신호 묶음 빼기": "신호 빼기"}
FCX_WORDS = {"1s": "1초 기준", "05": "0.5초 원본", "05cyc": "0.5초 사이클 전용", "plan": "미래 step 계획값"}
# the comparison grid's columns: 0.5초 원본 scored twice, on the raw 0.5 s values and on the 1 s values (the 1 s
# model's own task, where the detail a 1 s bin cannot show does not count)
FCX_COLUMNS = {"05": "0.5초 원본 · 0.5초 값으로 잼", "05bin": "0.5초 원본 · 1초 값으로 잼", "05cyc": "0.5초 사이클 전용",
               "plan": "미래 step 계획값"}
FCX_STATES = {"better": "좋아짐", "worse": "나빠짐", "same": "차이 작음", "run": "진행 중", "wait": "대기", "calc": "계산 중",
              "fail": "실패", "none": "안 넣음"}
OUTCOME_DOT = {"good": "good", "warn": "warn", "run": "run", "bad": "bad"}
MULTIPLE_GROUPS = ((("cycle",), "가상 센서 · 0.5초 사이클 전용", "사이클 안 MAE"),
                   (("full05",), "가상 센서 · 0.5초 공정 전체", "사이클 밖 MAE"),
                   (("full1", "forecast"), "가상 센서 1초 · 미래값 예측", "검증 MAE"))
PARAM_ORDER = ("norm", "patch_seconds", "stride_seconds", "window.context_seconds", "n_layers", "d_model", "n_heads",
               "d_ff", "dropout", "attn_dropout", "head_dropout", "revin", "revin_center", "channel_mode", "residual",
               "multires_seconds", "run_summary", "train.lr", "train.batch_size", "train.weight_decay",
               "train.lr_schedule", "train.warmup_epochs", "train.max_epochs")
PARAM_NAMES = {"norm": "정규화", "patch_seconds": "patch 길이", "stride_seconds": "patch 간격",
               "window.context_seconds": "window", "n_layers": "층 수", "d_model": "d_model", "n_heads": "head 수",
               "d_ff": "d_ff", "dropout": "dropout", "attn_dropout": "attention dropout", "head_dropout": "head dropout",
               "revin": "RevIN", "revin_center": "RevIN 기준", "channel_mode": "신호 처리", "residual": "학습 대상",
               "multires_seconds": "다중 해상도", "run_summary": "run 요약", "train.lr": "학습률",
               "train.batch_size": "batch", "train.weight_decay": "weight decay", "train.lr_schedule": "학습률 일정",
               "train.warmup_epochs": "warmup epoch", "train.max_epochs": "epoch 상한"}
VALUE_WORDS = {"mixing": "섞음", "independent": "신호별", "plateau": "정체 시 낮춤", "cosine": "코사인"}
RESIDUAL_WORDS = {"auto": "값 그대로", "none": "값 그대로", "schedule": "레시피 일정 대비 편차",
                  "template": "레시피 평균 대비 보정"}
RECORD_LIMIT = 300  # requests listed in 누적 기록
RANGE_BUDGET_SECONDS = 3.0  # 구간 예측: time one refresh may spend filling ranges of jobs that predate it (~0.2 s each)
QUEUE_SHOWN = 6  # queue lines shown before the rest is folded
KEEP_WORDS = "결정은 기록에 남고, 나중에 아래 '결정한 탐색' 목록에서 바꿀 수 있습니다."  # (12-21: no button was left to change it)
P1_WORDS = {"need": "빼면 나빠짐", "drop": "빼면 좋아짐", "same": "차이 작음", "wait": "대기", "fail": "실패", "skip": "해당 없음"}


def _e(value: Any) -> str:
    return escape("" if value is None else str(value), quote=True)


def _rich(text: Any) -> str:
    """Escaped text with ``**bold**``."""

    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _e(text))


def st(cls: str, text: Any) -> str:
    """A status pill: a colored dot and its words (the color never stands alone)."""

    return f'<span class="o-st {cls}"><i></i>{_e(text)}</span>'


def icon(name: str) -> str:
    return f'<svg class="o-ic" viewBox="0 0 24 24" aria-hidden="true">{BUTTON_ICONS[name]}</svg>'


def btn(label: str, act: str, *, cls: str = "", data: dict[str, Any] | None = None, title: str = "",
        ic: str | None = None, disabled: bool = False) -> str:
    attrs = "".join(f' data-{k}="{_e(v)}"' for k, v in (data or {}).items())
    tip = f' title="{_e(title)}"' if title else ""
    return (f'<button type="button" class="o-btn o-live {cls}" data-act="{act}"{attrs}{tip}'
            f'{" disabled" if disabled else ""}>{icon(ic) if ic else ""}{_e(label)}</button>')


def _hm(t: datetime | None, now: datetime) -> str:
    if t is None:
        return "-"
    return f"{t:%H:%M}" if t.date() == now.date() else f"{t:%m-%d %H:%M}"


def _day(t: datetime) -> str:
    return f"{t:%m-%d} ({oc.WEEKDAYS[t.weekday()]})"


def _span(a: datetime, b: datetime, now: datetime) -> str:
    """'12-20 18:22~12-21 14:42': the second date too when the span crosses midnight ('18:22~14:42' read as one day)."""

    if a.date() == b.date():
        return f"{_hm(a, now)}~{b:%H:%M}"
    return f"{a:%m-%d %H:%M}~{b:%m-%d %H:%M}"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:+.1f}%"


def _num(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(v):
        return "-"
    return f"{v:.4g}"


def card(head: str, body: str, *, sub: str = "", right: str = "", cls: str = "", ident: str = "") -> str:
    ident = f' id="{ident}"' if ident else ""
    sub = f'<div class="o-csub">{sub}</div>' if sub else ""
    right = f'<div class="o-r">{right}</div>' if right else ""
    return (f'<div class="o-card {cls}"{ident}><div class="o-chead"><div><h3 class="o-h">{head}</h3>{sub}</div>{right}</div>'
            f"{body}</div>")


def legend(items: list[tuple[str, str]]) -> str:
    return '<div class="o-lg">' + "".join(f'<span><i class="{c}"></i>{_e(t)}</span>' for c, t in items) + "</div>"


def zone(name: str, html: str, tag: str = "div", cls: str = "") -> str:
    extra = f' class="{cls}"' if cls else ""
    return f'<{tag} data-zone="{_e(name)}"{extra}>{html}</{tag}>'


# ----------------------------------------------------------------------------- state

def gather(paths: Any, *, ledger: pd.DataFrame | None = None, now: datetime | None = None,
           reports: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Everything the screens show, read once: studies with their outcomes, the queue in run order with expected
    times, every request, decisions and notes, the experiment-end reports and the page settings."""

    from .. import hpo
    from ..launch import list_requests, worker_running

    work_root = Path(paths.work_root)
    now = now or datetime.now()
    error = ""
    try:
        status = hpo.studies_status(paths)
        rows, plan = status["rows"], status["queue"]
    except Exception as exc:  # noqa: BLE001  (optuna missing, a broken study file …): the queue still shows
        error = f"{type(exc).__name__}: {exc}"
        rows, plan = [], hpo.queue_plan([], list_requests(work_root, include_hidden=True), now)
    requests = [q for q in list_requests(work_root, include_hidden=True) if not q.get("undone")]
    log = board.decision_log(work_root)
    decisions = board.current_decisions(log)
    views = board.study_views(rows, requests, decisions)
    try:
        spreads = board.spread_views(hpo.spread_status(paths, requests, ledger=ledger), views, decisions)
    except Exception as exc:  # noqa: BLE001  (설정 전파 is shown when it can be read; the rest still shows)
        spreads, error = [], (error + " · " if error else "") + f"설정 전파: {type(exc).__name__}: {exc}"
    gpus = [g.strip() for g in os.environ.get("GPUS", "0,1,2,3").split(",") if g.strip()]
    measured = read_pairs(work_root)  # 0.5초 조합 실측 and per-run errors (the lab server keeps it current)
    for v in [*views, *spreads]:
        if "name" in v:
            v["runs"] = ((measured or {}).get("runs") or {}).get(v["name"])
    return {"now": now, "work_root": work_root, "error": error, "rows": rows, "plan": plan, "requests": requests,
            "log": log, "views": views, "spreads": spreads, "pairs": measured,
            "by_name": {v["name"]: v for v in [*views, *spreads] if "name" in v},
            "reports": board.load_reports() if reports is None else reports,
            "ctx": board.proposal_context(views, requests, log, measured=measured),
            "settings": board.read_settings(work_root),
            "ledger": ledger if ledger is not None else pd.DataFrame(), "worker": worker_running(work_root),
            "gpus": gpus}


def spread_label(name: str, state: dict[str, Any]) -> str:
    """A 설정 전파 target in words before it has a view: '<target> (<study title> 설정)'."""

    from ..hpo import spread_parts

    view = state["by_name"].get(name)
    if view:
        return view["title"]
    parts = spread_parts(name) or {"source": "", "target": name}
    source = state["by_name"].get(parts["source"]) or {}
    return f"{board.short_target(parts['target'])} ({source.get('title') or parts['source']} 설정)"


def check_title(kind: str, study: str | None, name: str, state: dict[str, Any]) -> str | None:
    """A request of a study in words: '<study title> 탐색', '… 교차검증', '<target> · <study> 설정 전파' …"""

    from ..hpo import fcx_parts, spread_parts

    if kind == "전파 확인":
        parts = spread_parts(name)
        if parts:
            return f"{spread_label(parts['name'], state)} 전파"
    fcx = fcx_parts(name)
    if fcx:
        fold = f" · 교차검증 {fcx['fold']}" if fcx["fold"] else ""
        return f"{board.short_target(fcx['target'])} 미래값 {FCX_WORDS[fcx['variant']]}{fold}"
    view = state["by_name"].get(study or "")
    if view and view.get("title"):
        return f"{view['title']} {KIND_SHORT.get(kind, kind or '')}".strip()
    return None


def item_title(item: dict[str, Any], state: dict[str, Any]) -> str:
    """A queue item in words: '<study title> 탐색', '<study title> 교차검증', else its memo or name."""

    return (check_title(str(item.get("kind") or ""), item.get("study"), str(item.get("name") or ""), state)
            or str(item.get("title") or ""))


def _role(item: dict[str, Any]) -> str:
    return board.ROLES.get(str(item.get("kind")), "other")


def latest_report(state: dict[str, Any]) -> dict[str, Any] | None:
    return state["reports"][0] if state["reports"] else None


def report_confirmed(state: dict[str, Any], report: dict[str, Any] | None) -> dict[str, Any] | None:
    return board.confirmed_reports(state["log"]).get(report["id"]) if report else None


def rechecked(view: dict[str, Any]) -> bool:
    """다시 확인 was chosen for this study (its folds then hold seed 45 · 46 too once those requests end)."""

    return (view.get("decision") or {}).get("kind") == "recheck"


def adoption_ready(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Studies (and 설정 전파 targets) whose cross-validation finished (5 folds) and that wait for 채택 or 보류:
    never decided, or sent to 다시 확인 and back (no check request of theirs left in the queue)."""

    out = []
    for v in [*state["views"], *state.get("spreads", [])]:
        summary = board.cv_summary(v) if v.get("kind") or v.get("spread") else None
        if not summary or summary["done"] < 5 or v.get("replaced_by"):
            continue
        waiting = any(f.get("kind") == "교차검증 확인" for f in v.get("followups") or [])
        if not v.get("decision") or (rechecked(v) and not waiting):
            out.append(v)
    return out


def queue_end(state: dict[str, Any]) -> datetime | None:
    """When the queue runs dry: now when nothing waits or runs, the last expected end otherwise (None: unknown)."""

    plan = state["plan"]
    if not plan:
        return state["now"]
    return board.queue_end(plan)


def ghosts(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The proposals of the latest unconfirmed report that could be queued now, laid one after another from where
    the queue ends: what the schedule would look like if they were queued."""

    report = latest_report(state)
    if not report or report_confirmed(state, report):
        return []
    start = queue_end(state) or state["now"]
    start = max(start, state["now"])
    out = []
    seen: set[str] = set()
    for p in report["proposals"]:
        s = board.proposal_state(p, state["ctx"])
        if not s["ok"]:
            continue
        requests, minutes = picked_totals([s], seen)
        if minutes is None and p.get("hours"):
            minutes = float(p["hours"]) * 60
        length = timedelta(minutes=minutes if minutes is not None else 60)
        end = start + length
        when = f"넣으면 {_day(end)} {end:%H}시쯤 끝" if minutes is not None else "끝 시각 모름"
        out.append({"key": f"{report['id']}:{p['id']}", "short": p["short"], "start": start, "end": end,
                    "cls": ACTION_CLASS.get((p.get("action") or {}).get("kind"), "o-other"), "requests": requests,
                    "minutes": minutes,
                    "note": f"아직 안 넣음 · 요청 {requests}건 · {board.hours_text(minutes)} · {when}"})
        start = end
    return out


def picked_totals(states: list[dict[str, Any]], seen: set[str] | None = None) -> tuple[int, float | None]:
    """Requests and minutes of proposals checked together, a run two of them share (the 1초 기준 of the 미래값 비교
    proposals) counted once. ``seen`` carries the shared runs already counted (None: minutes partly unknown)."""

    seen = set() if seen is None else seen
    requests, minutes, unknown = 0, 0.0, False
    for s in states:
        requests += s["requests"]
        unknown = unknown or s["minutes"] is None
        minutes += s["minutes"] or 0.0
        for name, m in (s.get("shared") or {}).items():
            if name in seen:
                requests -= 1
                minutes -= m or 0.0
            seen.add(name)
    return requests, None if unknown else minutes


def _shared_attr(s: dict[str, Any]) -> str:
    shared = {n: (round(m, 2) if m is not None and math.isfinite(m) else None) for n, m in (s.get("shared") or {}).items()}
    return f' data-shared="{_e(json.dumps(shared, ensure_ascii=False))}"' if shared else ""


# ----------------------------------------------------------------------------- top bar and badges

def gpu_chips(state: dict[str, Any], live: bool) -> str:
    if not live:
        return ""
    chosen = str(state["settings"].get("gpus") or "auto")
    on = set(state["gpus"]) if chosen == "auto" else set(chosen.split(","))
    chips = "".join(f'<button type="button" data-gpu="{_e(g)}" class="{"on" if g in on else ""}" '
                    f'aria-pressed="{"true" if g in on else "false"}">{_e(g)}</button>' for g in state["gpus"])
    return (f'<div class="o-gsel o-live" id="ops-gpus" title="이 화면에서 넣는 모든 실험이 쓰는 GPU (서버에 저장, 다음에 열어도 그대로)">'
            f"<span>새 실험 GPU</span>{chips}</div>")


def running_pill(state: dict[str, Any]) -> str:
    plan, now = state["plan"], state["now"]
    running = [i for i in plan if i["status"] == "running"]
    queued = [i for i in plan if i["status"] == "queued"]
    if not running:
        if queued:
            return f'<span class="o-pill">{st("warn", "작업자 쉬는 중")}<b>대기 {len(queued)}건</b></span>'
        return f'<span class="o-pill">{st("warn", "대기열 비어 있음")}<span>GPU가 쉬는 중</span></span>'
    item = running[0]
    done, total = item.get("progress") or (0, 0)
    share = min(1.0, done / total) if total else 0.0
    end = board._t(item.get("end_at"))
    tail = f"{item.get('unit') or '작업'} {done}/{total}" if total else ""
    if end:
        tail += f" · 끝 {_hm(end, now)}"
    if queued:
        tail += f" · 대기 {len(queued)}건"
    return (f'<span class="o-pill">{st("run", "실행 중")}<b>{_e(item_title(item, state))}</b>'
            f'<span class="o-mb"><i style="width:{100 * share:.1f}%"></i></span><span>{_e(tail)}</span></span>')


def badges(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """결정할 일: an unconfirmed report and the adoption cards; 실험 넣기: the proposals that can be queued now, also
    those a decision opened after the report was confirmed (a spread once its study is adopted)."""

    report = latest_report(state)
    waiting = 0
    ok = 0
    if report:
        waiting += 0 if report_confirmed(state, report) else 1
        ok = sum(1 for p in report["proposals"] if board.proposal_state(p, state["ctx"])["ok"])
    waiting += len(adoption_ready(state))
    idle = not any(i["status"] in ("running", "queued") for i in state["plan"])
    return {"decide": {"n": waiting, "hot": waiting > 0}, "launch": {"n": ok, "hot": bool(ok) and idle}}


# ----------------------------------------------------------------------------- 진행 현황

def gantt_note(line: dict[str, Any], state: dict[str, Any]) -> tuple[str, bool]:
    out = line["outcome"]
    if line.get("note"):  # a line of runs without a study (미래값 비교)
        return line["note"], out["cls"] == "run"
    row = state["by_name"].get(line["name"]) or {}
    if out["cls"] == "run":
        end = board._t(row.get("end_at"))
        tail = f" · {_hm(end, state['now'])} 끝 예상" if end else ""
        return f"진행 중 · trial {row.get('finished', 0)} / {row.get('budget', 0)}{tail}", True
    if out["cls"] == "wait":
        start = board._t(row.get("start_at"))
        return ("대기 · " + (f"{_hm(start, state['now'])} 시작 예상" if start else "시작 시각 모름")), False
    return out["text"], out["cls"] == "good"


def idle_gaps(requests: list[dict[str, Any]], t0: datetime, now: datetime) -> tuple[float, list[tuple[datetime, datetime]]]:
    """Hours between ``t0`` and now when nothing ran, and the gaps longer than 10 minutes."""

    spans = []
    for q in requests:
        begin = board._t(q.get("started"))
        end = board._t(q.get("finished")) or (now if q.get("status") == "running" else None)
        if begin and end and end > t0:
            spans.append((max(begin, t0), min(end, now)))
    spans.sort()
    gaps, cursor = [], None
    for begin, end in spans:
        if cursor is not None and begin - cursor > timedelta(minutes=10):
            gaps.append((cursor, begin))
        cursor = end if cursor is None else max(cursor, end)
    if cursor is not None and now - cursor > timedelta(minutes=10):
        gaps.append((cursor, now))
    return sum((b - a).total_seconds() for a, b in gaps) / 3600, gaps


def z_gantt(state: dict[str, Any]) -> str:
    now = state["now"]
    lines = board.schedule(state["views"], state["requests"], state["plan"], now)
    extra = ghosts(state)
    if not lines and not extra:
        return '<p class="o-empty">아직 대기열에 넣은 탐색이 없습니다. "실험 넣기 · 대기열"에서 넣으면 여기 일정으로 그려집니다.</p>'
    times = [t for ln in lines for s in ln["spans"] for t in (s["start"], s["end"]) if t] + [g["end"] for g in extra]
    t0, t1 = oc.window(times, now, back_days=6, ahead_hours=12)
    rows = []
    for ln in lines:
        blocks = [{"start": s["start"], "end": s["end"], "cls": ROLE_CLASS.get(s["role"], "o-search"), "state": s["state"]}
                  for s in ln["spans"]]
        note, strong = gantt_note(ln, state)
        rows.append({"label": ln["title"], "strong": ln["outcome"]["cls"] == "run", "blocks": blocks, "note": note,
                     "note_cls": "o-b" if strong else "o-t"})
    for g in extra:
        rows.append({"label": g["short"], "prop": g["key"], "note": g["note"], "note_cls": "o-t",
                     "blocks": [{"start": g["start"], "end": g["end"], "cls": g["cls"], "state": "ghost"}]})
    end = queue_end(state)
    svg = oc.lanes(rows, now, t0, t1, empty_from=end if end and end < t1 else None, label="실험 일정")
    in_window = [q for q in state["requests"] if (board._t(q.get("created")) or now) >= t0]
    failed = sum(1 for q in in_window if q.get("status") == "failed")
    idle, gaps = idle_gaps(state["requests"], max(t0, min((s["start"] for ln in lines for s in ln["spans"]), default=t0)), now)
    longest = max(gaps, key=lambda g: g[1] - g[0]) if gaps else None
    rest = (f"GPU가 쉰 시간 {idle:.1f}시간 (가장 긴 때 {_span(longest[0], longest[1], now)})" if longest
            else "GPU가 쉰 시간 없음")
    head = (f'실험 일정 <span class="o-cnt">{t0:%m-%d} ~ {t1 - timedelta(minutes=1):%m-%d} · 요청 {len(in_window)}건 · '
            f"실패 {failed}</span>")
    sub = f"한 줄이 탐색 하나 · 확정 %는 검증 run, 채택 %는 교차검증 평균 (기록 대비) · {rest}"
    compare = any(s["role"] == "compare" for ln in lines for s in ln["spans"]) or any(g["cls"] == "o-cmp" for g in extra)
    right = legend([("o-k-search", "탐색"), ("o-k-confirm", "상위 5개 확정"), ("o-k-cv", "교차검증"),
                    ("o-k-ref", "재현 확인"), ("o-k-spread", "설정 전파"), ("o-k-abl", "신호 빼기")]
                   + ([("o-k-cmp", "미래값 비교")] if compare else [])
                   + [("o-k-dash", "제안 · 아직 안 넣음"), ("o-k-now", "지금"), ("o-k-warn", "대기열 빔")])
    return card(head, svg, sub=sub, right=right)


def z_pairs(state: dict[str, Any]) -> str:
    """The 0.5 s pair per signal and the 1 s models with the settings in use against the current settings, measured
    from the saved predictions (:mod:`ald_lab.pairs`; the estimate from the confirmed values until the first
    measurement), with what the open decisions would add."""

    measured = state.get("pairs")
    items = board.pair_changes([*state["views"], *state.get("spreads", [])], state["ledger"], measured)
    body = (oc.change_bars(items) if items else
            '<p class="o-empty">확정 결과(seed 3개)가 생기면 신호별 조합 오차가 그려집니다.</p>')
    if measured is None:
        sub = "0.5초 조합은 확정값으로 계산한 추정 (검증 run) · 실측은 서버가 저장된 예측으로 곧 계산"
    else:
        when = board._t(measured.get("updated"))
        sub = ("채택한 설정 대 지금 설정 · 사이클 안 · 밖 합침 · 저장된 예측으로 실측"
               f"{f' ({when:%m-%d %H:%M})' if when else ''} · 막대에 마우스를 올리면 오차값")
    bases = {i.get("basis") for i in items if i.get("change") is not None}
    solid = [w for b, w in (("cv", "교차검증 5묶음"), ("est", "확정값 추정")) if b in bases]
    keys = ([("o-k-search", " · ".join(solid))] if solid else []) + \
        ([("o-k-searchl", "검증 run")] if "validation" in bases else []) + \
        ([("o-k-ghost", "결정 전 포함")] if any(i.get("potential") is not None for i in items) else [])
    return card("가상 센서 0.5초 조합 오차 변화", f'<div class="o-fig">{body}</div>{legend(keys) if keys else ""}', sub=sub)


def z_forecast(state: dict[str, Any]) -> str:
    line = board.forecast_line(state["views"])
    if not line:
        return card("미래값 예측 남은 오차", '<p class="o-empty">configs/plan/progress.yaml에 기록이 없습니다.</p>')
    est = line["estimate"]
    sub = f"기준선 = 100, 대상 {line['targets']}개 기하평균 · 낮을수록 좋음 · 검증 run"
    if est:
        sub += f" · 점선은 확정 개선({', '.join(est['gains'])}) 반영 추정"
    return card("미래값 예측 남은 오차", f'<div class="o-fig">{oc.progress_line(line["points"], est)}</div>', sub=sub)


def z_cv(state: dict[str, Any]) -> str:
    rows = board.cv_grid(state["views"], state["requests"], state.get("spreads"))
    if not rows:
        return card("교차검증 확인", '<p class="o-empty">확정 개선이 생기면 5묶음 칸이 생깁니다.</p>')
    spread = sum(1 for r in rows if r.get("spread"))
    cells = [c["state"] for r in rows for c in r["cells"]]
    if "run" in cells:
        chip = st("run", "진행 중")
    elif "wait" in cells:
        chip = st("", "대기열에 있음")
    elif all(r["done"] for r in rows):
        chip = st("good", "모두 끝남")
    else:
        chip = st("warn", "안 넣은 것 있음")
    done = sum(1 for c in cells if c in ("win", "lose"))
    sub = (f"{chip} <span>묶음 {done} / {len(cells)} 끝남 · 4묶음 이상에서 낫고 평균도 나으면 채택 권장"
           + (" · '전파' 줄은 채택한 설정을 다른 대상에 써 본 것" if spread else "") + "</span>")
    body = oc.cv_cells(rows) + legend([("o-k-good", "새 설정이 나음"), ("o-k-none", "지금 설정이 나음"),
                                       ("o-k-search", "진행 중"), ("o-k-cell o-k-dash", "대기"), ("o-k-cell", "안 넣음")])
    count = f"{len(rows) - spread}개" + (f" · 전파 {spread}개" if spread else "")
    return card(f'교차검증 확인 <span class="o-cnt">{count} × 5묶음</span>', body, sub=sub)


def p1_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Studies with a 2단계 P1 run (results, or waiting in the queue): title, groups and a short verdict."""

    rows = []
    for v in state["views"]:
        result = v.get("ablation")
        waiting = [f for f in v.get("followups") or [] if f.get("kind") == "신호 묶음 빼기"]
        if not result and not waiting:
            continue
        setting = {"best": "채택한 설정", "cur": "지금 설정"}.get((result or {}).get("setting"), "")
        rows.append({"name": v["name"], "title": v["title"], "groups": (result or {}).get("groups") or [],
                     "setting": setting, "result": result,
                     "running": any(f.get("status") == "running" for f in waiting), "waiting": bool(waiting)})
    rows.sort(key=lambda r: (board.KIND_WORDS.get((state["by_name"].get(r["name"]) or {}).get("kind"), ""), r["title"]))
    return rows


def z_p1(state: dict[str, Any]) -> str:
    from ..hpo import ablation_text

    rows = p1_rows(state)
    title = '2단계 P1 · 신호 묶음을 하나씩 뺐을 때'
    if not rows:
        return card(title, '<p class="o-empty">대표 대상의 신호 묶음 빼기를 넣으면 대상 × 신호 묶음 칸이 생깁니다 '
                    "(탐색을 채택하거나 보류하면 넣을 수 있음).</p>")
    done = sum(1 for r in rows if (r["result"] or {}).get("done"))
    chip = st("run", "진행 중") if any(r["running"] for r in rows) else (
        st("good", "모두 끝남") if done == len(rows) else st("", "대기열에 있음"))
    lines = []
    for r in rows:
        text = ablation_text(r["result"]) if r["result"] else "대기열에 있음"
        lines.append(f"<li><b>{_e(r['title'])}</b> <span class=\"o-sub\">{_e(r['setting'])}</span> · {_e(text)}</li>")
    body = (f'<div class="o-fig o-wide">{oc.ablation_grid(rows)}</div>'
            + legend([("o-k-need", "빼면 나빠짐 (필요한 묶음)"), ("o-k-drop", "빼면 좋아짐"), ("o-k-cell", "차이 작음"),
                      ("o-k-cell o-k-dash", "대기"), ("o-k-text", "- 입력에 없음 (빼도 같음)")])
            + f'<details class="o-fold" data-key="p1-text"><summary>대상별 요약</summary><ul>{"".join(lines)}</ul></details>')
    sub = (f"{chip} <span>대상 {done} / {len(rows)} 끝남 · 칸 = 그 묶음을 뺐을 때 오차 변화 (기록 입력 대비, seed 2개 평균, "
           "검증 run) · 기준 ±max(5%, seed 편차 2배) 안이면 차이 작음</span>")
    return card(f'{title} <span class="o-cnt">대상 {len(rows)}개 × 묶음 9개</span>', body, sub=sub)


def z_fcx(state: dict[str, Any]) -> str:
    """2단계 P3 · 3단계 N2: per forecast target, each way of forecasting against the 1 s runs of the same setting."""

    rows = board.fcx_rows(state.get("pairs"), state["requests"])
    title = "2단계 P3 · 3단계 N2 · 미래값 예측 방식 비교"
    if not rows:
        return card(title, '<p class="o-empty">미래값 비교 제안을 넣으면 대상 × 방식 칸이 생깁니다 '
                    "(0.5초 원본 · 0.5초 사이클 전용 · 미래 step 계획값, 각각 같은 설정의 1초 실험과 비교).</p>")
    cells = [c["state"] for r in rows for c in r["cells"].values() if c["state"] != "none"]
    chip = (st("run", "진행 중") if "run" in cells else st("", "대기열에 있음") if "wait" in cells
            else st("good", "모두 끝남") if cells and all(c in ("better", "worse", "same") for c in cells)
            else st("", "계산 중") if "calc" in cells else st("", "넣을 것 있음"))
    done = sum(1 for c in cells if c in ("better", "worse", "same"))
    body = (f'<div class="o-fig o-wide">{oc.fcx_grid(rows, FCX_COLUMNS)}</div>'
            + legend([("o-k-drop", "좋아짐"), ("o-k-worse", "나빠짐"), ("o-k-cell", "차이 작음"),
                      ("o-k-cell o-k-dash", "대기 · 진행 중"), ("o-k-text", "- 안 넣음")]))
    sub = (f"{chip} <span>칸 {done} / {len(cells)} 끝남 · 칸 = 같은 설정·seed 4개의 1초 실험 대비 오차 변화 "
           "(검증 run, 교차검증을 넣으면 5묶음 평균) · 0.5초 원본은 두 번 잼: 0.5초 값 (1초 묶음이 못 담는 세부까지 셈) · "
           "1초 값 (0.5초 예측 두 행의 평균, 1초 모델과 같은 과제) · 계획값은 1초 값으로 잼 · "
           "기준 ±max(5%, seed 편차 2배) 안이면 차이 작음 · 칸에 마우스를 올리면 오차값</span>")
    return card(f'{title} <span class="o-cnt">대상 {len(rows)}개</span>', body, sub=sub)


def _g3(value: float) -> str:
    """Three significant digits, without exponent notation from 1000 up (a 90% range of VG11 can pass 1000 Torr)."""

    text = f"{value:.3g}"
    return f"{value:,.0f}" if "e" in text and abs(value) >= 1 else text


def _long_cell(panel: dict[str, Any], h: int) -> str:
    """The table cell of one target and distance: the most accurate method one could run then, its error against
    레시피 일정 평균 (= 100), how often the step changed in between and the p90 error."""

    label = (panel.get("best") or {}).get(h)
    words = {lab: w for lab, w, _, _ in board.LONG_METHODS} | {board.LONG_REFERENCE: "레시피 일정 평균"}
    m = panel["methods"].get(label) if label else None
    if not m or h not in m["mae"]:
        return "<td>-</td>"
    index = m.get("index", {}).get(h)
    detail = (m.get("detail") or {}).get(h) or {}
    extra = []
    if detail.get("changed_share") is not None:
        extra.append(f"step 바뀜 {float(detail['changed_share']) * 100:.0f}%")
    if detail.get("p90") is not None:
        extra.append(f"p90 {_g3(float(detail['p90']))}")
    head = f"<b>{_e(words.get(label, label))}</b> {index:.0f}" if index is not None else f"<b>{_e(words.get(label, label))}</b>"
    return (f'<td>{head} <span class="o-sub">MAE {_g3(m["mae"][h])}</span>'
            + (f'<br><span class="o-sub">{_e(" · ".join(extra))}</span>' if extra else "") + "</td>")


def z_long(state: dict[str, Any]) -> str:
    """장기 예측 L0: per target, each baseline's error at 1 · 5 · 10 · 30 min against 레시피 일정 평균 (= 100)."""

    data = board.long_rows(state.get("ledger"))
    title = "장기 예측 L0 · 거리별 오차"
    if not data or not data["targets"]:
        queued = {q.get("status") for q in state.get("requests") or []
                  if q.get("name") == board.LONG_EXPERIMENT and not q.get("undone")} & {"queued", "running"}
        if queued:
            chip = st("run", "진행 중") if "running" in queued else st("", "대기열에 있음")
            return card(title, '<p class="o-empty">끝난 대상부터 1 · 5 · 10 · 30분 뒤 오차 그림이 생깁니다.</p>', sub=chip)
        return card(title, '<p class="o-empty">장기 예측 L0 제안을 넣으면 대상마다 1 · 5 · 10 · 30분 뒤 오차 그림이 생깁니다 '
                    "('결정할 일' 화면의 장기 예측 제안, CPU만 씀).</p>")
    horizons = data["horizons"]
    panels = []
    for i, panel in enumerate(data["targets"]):
        unit = panel.get("unit") or "단위 미확인"
        svg = oc.distance_lines(panel, horizons, board.LONG_METHODS, reference_words="레시피 일정 평균",
                                axis_labels=i % 4 == 0)
        panels.append(f'<div class="o-sm"><b>{_e(board.short_target(panel["target"]))} '
                      f'<span class="o-sub">{_e(unit)}</span></b>{svg}</div>')
    head = "".join(f"<th>{_e(oc.distance_words(h))} 뒤</th>" for h in horizons)
    rows = "".join(f'<tr><td>{_e(board.short_target(p["target"]))}<br><span class="o-sub">{_e(p.get("unit") or "단위 미확인")}'
                   f'</span></td>{"".join(_long_cell(p, h) for h in horizons)}</tr>' for p in data["targets"])
    table = (f'<details class="o-fold" data-key="long-table"><summary>거리마다 가장 나은 방법 (표, 미래 step 시각을 아는 '
             f'참고는 빼고 · 숫자 = 레시피 일정 평균 대비 · MAE와 p90은 대상 칸의 단위)</summary><table class="o-tab"><thead><tr>'
             f"<th>대상</th>{head}</tr></thead><tbody>{rows}</tbody></table></details>")
    lines = [(f"o-lline {cls}", words + (" (참고)" if peeks else "")) for _, words, cls, peeks in board.LONG_METHODS]
    body = (legend([("o-lline o-lm-sched", "레시피 일정 평균 = 100"), *lines]) + '<div class="o-lgrid">' + "".join(panels)
            + "</div>" + table)
    chip = st("run", "진행 중") if data["running"] else st("good", "끝남")
    sub = (f"{chip} <span>세로 = 레시피 일정 평균을 100으로 둔 오차 (낮을수록 좋음) · 점선 = 미래 step 시각을 아는 참고 · "
           "위쪽 끝 빈 점 = 160 넘음 · 모든 거리를 같은 시점들에서 잼 (30분 뒤가 run 안인 시점, 검증 run) · "
           "점에 마우스를 올리면 MAE</span>")
    return card(f'{title} <span class="o-cnt">대상 {len(data["targets"])}개</span>', body, sub=sub)


def _long_l1_cell(panel: dict[str, Any], h: int) -> str:
    """The L1 table cell of one target and distance: the most accurate PatchTST variant (index against 레시피 일정 평균
    = 100, MAE) and the best L0 baseline at that distance."""

    words = board.LONG_L1_WORDS | {lab: w for lab, w, _, _ in board.LONG_METHODS}
    label = (panel.get("best_patchtst") or {}).get(h)
    m = panel["methods"].get(label) if label else None
    if not m or h not in m["mae"]:
        return "<td>-</td>"
    index = (m.get("index") or {}).get(h)
    out = f"<b>{_e(words.get(label, label))}</b>" + (f" {index:.0f}" if index is not None else "")
    out += f' <span class="o-sub">MAE {m["mae"][h]:.3g}</span>'
    base = panel["methods"].get("l0_best") or {}
    if h in (base.get("index") or {}):
        name = (base.get("names") or {}).get(h)
        out += f'<br><span class="o-sub">L0 최선 {_e(words.get(name, name or ""))} {base["index"][h]:.0f}</span>'
    return f"<td>{out}</td>"


def z_long_l1(state: dict[str, Any]) -> str:
    """장기 예측 L1: per target, the PatchTST variants' error at 1 · 5 · 10 · 30 min against 레시피 일정 평균 (= 100),
    with the best L0 baseline as the bar to clear. No card before L1 is queued."""

    data = board.long_l1_rows(state.get("ledger"))
    title = "장기 예측 L1 · PatchTST 기법별 오차"
    if not data or not data["targets"]:
        queued = {q.get("status") for q in state.get("requests") or []
                  if q.get("name") == board.LONG_L1_EXPERIMENT and not q.get("undone")} & {"queued", "running"}
        if not queued:
            return ""
        chip = st("run", "진행 중") if "running" in queued else st("", "대기열에 있음")
        return card(title, '<p class="o-empty">끝난 대상부터 PatchTST 기법별 1 · 5 · 10 · 30분 뒤 오차 그림이 생깁니다.</p>',
                    sub=chip)
    horizons = data["horizons"]
    words = board.LONG_L1_WORDS | {lab: w for lab, w, _, _ in board.LONG_METHODS}
    panels = []
    for i, panel in enumerate(data["targets"]):
        unit = panel.get("unit") or "단위 미확인"
        svg = oc.distance_lines(panel, horizons, board.LONG_L1_METHODS, reference_words="레시피 일정 평균",
                                axis_labels=i % 4 == 0, names=words)
        panels.append(f'<div class="o-sm"><b>{_e(board.short_target(panel["target"]))} '
                      f'<span class="o-sub">{_e(unit)}</span></b>{svg}</div>')
    head = "".join(f"<th>{_e(oc.distance_words(h))} 뒤</th>" for h in horizons)
    rows = "".join(f'<tr><td>{_e(board.short_target(p["target"]))}<br><span class="o-sub">{_e(p.get("unit") or "단위 미확인")}'
                   f'</span></td>{"".join(_long_l1_cell(p, h) for h in horizons)}</tr>' for p in data["targets"])
    table = (f'<details class="o-fold" data-key="long-l1-table"><summary>거리마다 가장 나은 PatchTST (표, RevIN 끔 포함 · '
             f'숫자 = 레시피 일정 평균 대비 · 아래 줄 = 같은 거리의 L0 최선 기준선)</summary><table class="o-tab"><thead><tr>'
             f"<th>대상</th>{head}</tr></thead><tbody>{rows}</tbody></table></details>")
    lines = [(f"o-lline {cls}", w) for _, w, cls, _ in board.LONG_L1_METHODS]
    body = (legend([("o-lline o-lm-sched", "레시피 일정 평균 = 100"), *lines]) + '<div class="o-lgrid">' + "".join(panels)
            + "</div>" + table)
    chip = st("run", "진행 중") if data["running"] else st("good", "끝남")
    sub = (f"{chip} <span>세로 = 레시피 일정 평균을 100으로 둔 오차 (낮을수록 좋음) · 점선 = 거리마다 가장 나은 L0 기준선 · "
           "위쪽 끝 빈 점 = 160 넘음 · L0과 같은 시점들에서 잼 · seed 평균 · 점에 마우스를 올리면 MAE</span>")
    return card(f'{title} <span class="o-cnt">대상 {len(data["targets"])}개</span>', body, sub=sub)


def _range_cell(panel: dict[str, Any], h: int, words: dict[str, str]) -> str:
    """The range table cell of one target and distance: the narrowest method whose 90% range held, its width (against
    레시피 일정 평균's range = 100), coverage on the runs left out, the width inside and outside ALD cycles, and the
    run left out whose coverage fell below :data:`ald_lab.board.RANGE_LOW_RUN`."""

    label = (panel.get("best") or {}).get(h)
    m = panel["methods"].get(label) if label else None
    if not m or h not in m["mae"]:
        return "<td>-</td>"
    index = (m.get("index") or {}).get(h)
    out = f"<b>{_e(words.get(label, label))}</b>" + (f" {index:.0f}" if index is not None else "")
    out += f' <span class="o-sub">폭 {_g3(m["mae"][h])} · 포함 {m["coverage"][h] * 100:.0f}%</span>'
    parts = [f"{name} {_g3(m[g][h])}" for g, name in (("cycle", "사이클 안"), ("other", "밖")) if m[g].get(h) is not None]
    if (m.get("worst") or {}).get(h) is not None and m["worst"][h] < board.RANGE_LOW_RUN:
        run = (m.get("worst_run") or {}).get(h)
        parts.append(f"run {run} 포함 {m['worst'][h] * 100:.0f}%" if run else f"가장 낮은 run {m['worst'][h] * 100:.0f}%")
    if parts:
        out += f'<br><span class="o-sub">{_e(" · ".join(parts))}</span>'
    return f"<td>{out}</td>"


def z_long_range(state: dict[str, Any]) -> str:
    """구간 예측 (L+ 후보): per target, each method's 90% range width at 1 · 5 · 10 · 30 min against 레시피 일정 평균's
    range (= 100), from the newest of L1 and L0 that has stored predictions. No card before either has one."""

    ledger = state.get("ledger")
    deadline = time.monotonic() + RANGE_BUDGET_SECONDS  # ranges not kept yet are computed a few seconds at a time
    data, l1 = board.long_range_rows(ledger, board.LONG_L1_EXPERIMENT, deadline=deadline), True
    if data is None:
        data, l1 = board.long_range_rows(ledger, deadline=deadline), False
    if not data:
        return ""
    title = f'장기 예측 · 90% 범위 <span class="o-cnt">{"L1 PatchTST 기법별" if l1 else "L0 기준선별"}'
    if not data["targets"]:
        return card(title + "</span>", f'<p class="o-sub">검증 예측 {data["pending"]}개에서 범위를 계산하는 중 '
                    "(화면이 새로 고쳐질 때마다 이어서 계산, 처음 한 번만)</p>", sub=st("run", "계산 중"))
    methods = tuple(m for m in board.LONG_L1_METHODS if m[0] != "l0_best") if l1 else board.LONG_METHODS
    words = board.LONG_L1_WORDS | {lab: w for lab, w, _, _ in board.LONG_METHODS} | {
        board.LONG_REFERENCE: "레시피 일정 평균"}
    horizons = data["horizons"]
    panels = []
    for i, panel in enumerate(data["targets"]):
        unit = panel.get("unit") or "단위 미확인"
        svg = oc.distance_lines(panel, horizons, methods, reference_words="레시피 일정 평균의 범위",
                                axis_labels=i % 4 == 0, value_words="90% 범위 폭")
        panels.append(f'<div class="o-sm"><b>{_e(board.short_target(panel["target"]))} '
                      f'<span class="o-sub">{_e(unit)}</span></b>{svg}</div>')
    head = "".join(f"<th>{_e(oc.distance_words(h))} 뒤</th>" for h in horizons)
    rows = "".join(f'<tr><td>{_e(board.short_target(p["target"]))}<br><span class="o-sub">{_e(p.get("unit") or "단위 미확인")}'
                   f'</span></td>{"".join(_range_cell(p, h, words) for h in horizons)}</tr>' for p in data["targets"])
    table = (f'<details class="o-fold" data-key="long-range-table"><summary>거리마다 가장 좁은 범위 (표, 포함률 85% 이상 · '
             f'미래 step 시각을 아는 참고는 빼고 · 숫자 = 레시피 일정 평균의 범위 대비 · 폭은 대상 칸의 단위)</summary>'
             f'<table class="o-tab"><thead><tr><th>대상</th>{head}</tr></thead><tbody>{rows}</tbody></table></details>')
    lines = [(f"o-lline {cls}", w + (" (참고)" if peeks else "")) for _, w, cls, peeks in methods]
    body = (legend([("o-lline o-lm-sched", "레시피 일정 평균의 범위 = 100"), *lines]) + '<div class="o-lgrid">'
            + "".join(panels) + "</div>" + table)
    chip = (st("warn", f"포함률 85% 미만 {data['low']}곳") if data["low"] else st("good", "포함률 맞음"))
    if data["pending"]:
        chip += " " + st("run", f"계산 중 {data['pending']}개 남음")
    sub = (f"{chip} <span>세로 = 레시피 일정 평균의 90% 범위 폭을 100으로 둔 폭 (낮을수록 좁고 쓸모 있음) · "
           "범위 = 예측 + 검증 오차의 5% ~ 95% 구간, 사이클 안 · 밖을 따로 맞춤 · 검증 run 하나씩 빼고 맞춘 범위를 "
           "뺀 run에서 잼 · 점에 마우스를 올리면 폭과 포함률</span>")
    return card(f'{title} · 대상 {len(data["targets"])}개</span>', body, sub=sub)


def _card_title(view: dict[str, Any], group: tuple[str, ...]) -> str:
    name = board.short_target(view.get("target", ""))
    if view.get("replaced_by"):
        return f"{name} {board.KIND_WORDS.get(view.get('kind'), '')} 첫 탐색"
    if len(group) > 1:
        name += f" {board.KIND_WORDS.get(view.get('kind'), '')}"
    return name + (" (다시)" if view.get("title", "").endswith("(다시)") else "")


def _small(view: dict[str, Any], group: tuple[str, ...], first: bool) -> str:
    out = view["outcome"]
    dim = " dim" if out["cls"] in ("dim", "new") else ""
    em = " em" if out["cls"] == "good" else ""
    record = (view.get("record") or {}).get("mean")
    confirmed = (view.get("top") or {}).get("mean")
    svg = oc.best_curve(view.get("curve") or [], record, confirmed, int(view.get("budget") or 150), axis_labels=first)
    return (f'<div class="o-sm{dim}" title="{_e(view["name"])} · {_e(out["text"])}"><b>{_e(_card_title(view, group))}</b>'
            f'<div class="s{em}"><i class="o-dot {OUTCOME_DOT.get(out["cls"], "")}"></i>{_e(out.get("short") or out["text"])}</div>'
            f"{svg}</div>")


def z_multiples(state: dict[str, Any]) -> str:
    views = [v for v in state["views"] if v.get("kind")]
    if not views:
        return card("탐색별 최고 기록 변화", '<p class="o-empty">탐색 설정이 없습니다.</p>')
    out = ['<div class="o-smgrid">']
    for kinds, caption, metric in MULTIPLE_GROUPS:
        part = [v for v in views if v["kind"] in kinds and not v.get("replaced_by")]
        if not part:
            continue
        part.sort(key=lambda v: (kinds.index(v["kind"]), v["outcome"]["cls"] == "new", v["title"]))
        out.append(f'<div class="o-smcap">{_e(caption)}<span>{_e(metric)}</span></div>')
        out += [_small(v, kinds, i % 7 == 0) for i, v in enumerate(part)]
    old = [v for v in views if v.get("replaced_by")]
    if old:
        out.append('<div class="o-smcap">다시 탐색으로 바뀐 첫 탐색<span>다른 데이터 조건, 참고만</span></div>')
        out += [_small(v, ("old",), i % 7 == 0) for i, v in enumerate(old)]
    out.append("</div>")
    n = len([v for v in views if not v.get("replaced_by")])
    sub = ("세로 = 누적 기록을 100으로 둔 오차 (낮을수록 좋음, 30~140만 그림) · 가로 = 완료 trial 0~150 · "
           "파란 선 = 그때까지의 최고 (seed 1개) · 주황 점 = 확정 (seed 3개)")
    right = legend([("o-k-good o-k-dot", "확정 개선"), ("o-k-warn o-k-dot", "판단 불가"), ("o-k-none o-k-dot", "개선 없음"),
                    ("o-k-search o-k-dot", "진행 중")])
    return card(f'탐색 {n}개: trial이 쌓이며 최고 기록이 내려간 모양', "".join(out), sub=sub, right=right)


def progress_screen(state: dict[str, Any], zones: dict[str, str]) -> str:
    error = (f'<p class="o-empty">탐색 현황을 읽지 못했습니다: {_e(state["error"])}</p>' if state["error"] else "")
    return ('<p class="o-h1sub">실험 일정과 개선 정도 (그래프) · 결정할 것은 "결정할 일" 화면에</p>' + error
            + zone("progress-gantt", zones["progress-gantt"])
            + '<div class="o-row3">' + zone("progress-pairs", zones["progress-pairs"])
            + zone("progress-forecast", zones["progress-forecast"]) + zone("progress-cv", zones["progress-cv"]) + "</div>"
            + zone("progress-p1", zones["progress-p1"]) + zone("progress-fcx", zones["progress-fcx"])
            + zone("progress-long", zones["progress-long"]) + zone("progress-long-l1", zones["progress-long-l1"])
            + zone("progress-long-range", zones["progress-long-range"])
            + zone("progress-multiples", zones["progress-multiples"]))


# ----------------------------------------------------------------------------- 결정할 일

def report_chart(chart: Any) -> str:
    """A chart written into a report (a snapshot: the numbers of the report's day)."""

    if not isinstance(chart, dict):
        return ""
    if chart.get("kind") == "bars":
        items = [{"label": str(i[0]), "change": float(i[1])} for i in chart.get("items") or []
                 if isinstance(i, (list, tuple)) and len(i) == 2]
        zero = str(chart.get("zero") or "지금 설정")  # what the 0 line is (a report may compare with a baseline)
        return (f'<div class="o-fig o-wide">{oc.change_bars(items, width=700, label_w=140, zero=zero)}</div>'
                if items else "")
    return ""


def report_body(report: dict[str, Any]) -> str:
    out = ['<div class="o-prose">']
    for problem in report.get("problems") or []:
        out.append(f'<p class="o-err">{_e(problem)}</p>')
    for sec in report["sections"]:
        if sec["heading"]:
            out.append(f"<h4>{_e(sec['heading'])}</h4>")
        out.append(report_chart(sec.get("chart")))
        out += [f"<p>{_rich(t)}</p>" for t in sec["text"]]
        if sec["bullets"]:
            out.append("<ul>" + "".join(f"<li>{_rich(b)}</li>" for b in sec["bullets"]) + "</ul>")
    out.append("</div>")
    return "".join(out)


def proposal_rows(report: dict[str, Any], state: dict[str, Any], live: bool) -> str:
    """Each proposal with its reason, what it would queue and how long it takes. Those that can be queued now come
    first, open, with a check box; the others (already waiting, done, after an adoption …) are one line each with
    their state, the reason folded under the title."""

    out, later = [], []
    for p in report["proposals"]:
        s = board.proposal_state(p, state["ctx"])
        key = f"{report['id']}:{p['id']}"
        names = [state["by_name"][n]["title"] for n in s["names"] if n in state["by_name"]]
        why = _rich(p["why"])
        kind = (p.get("action") or {}).get("kind")
        if s["ok"] and kind == "spread":
            names = [spread_label(n, state) for n in s["names"]]
        elif s["ok"] and kind == "ablation":
            decided = state["ctx"].get("decided") or {}
            names = [f"{(state['by_name'].get(n) or {}).get('title') or n} "
                     f"({'채택한 설정' if decided.get(n) == 'adopt' else '지금 설정'})" for n in s["names"]]
        elif s["ok"] and kind == "fcx":
            names = [f"{board.short_target(i['target'])} ({'채택한 설정' if i['tag'] == 'best' else '지금 설정'})"
                     for i in s.get("items") or []]
        if s["ok"] and kind in ("cv_check", "top", "studies", "spread", "ablation", "fcx") and names:
            why += f'<div class="o-names">대상 {len(names)}개: {_e(" · ".join(names))}</div>'
        if s.get("note"):
            why += f'<div class="o-names">{_e(s["note"])}</div>'
        if s["ok"] and s.get("shared"):
            why += (f'<div class="o-names">1초 기준 {len(s["shared"])}건은 다른 미래값 비교 제안과 같이 씀 · '
                    "함께 체크하면 한 번만 넣음</div>")
        if s["ok"]:
            meta = f"요청 {s['requests']}건 · {board.hours_text(s['minutes'])}"
            minutes = "" if s["minutes"] is None else f"{s['minutes']:.0f}"
            box = (f'<input type="checkbox" class="o-cb" data-prop="{_e(key)}" data-report="{_e(report["id"])}" '
                   f'data-requests="{s["requests"]}" data-minutes="{minutes}"{_shared_attr(s)}'
                   f'{" checked" if p["checked"] else ""}{"" if live else " disabled"} aria-label="{_e(p["title"])}">')
            cls = " on" if p["checked"] else ""
        else:
            later.append(f'<details class="o-prop off o-pline" data-key="prop-{_e(key)}"><summary>'
                         f'<span class="o-cb off" aria-hidden="true"></span><span class="tt">{_e(p["title"])}</span>'
                         f'<span class="meta">{st(s["cls"] or "", s["status"])}</span></summary>'
                         f'<div class="why">{why}</div></details>')
            continue
        out.append(f'<label class="o-prop{cls}">{box}<span class="tt">{_e(p["title"])}</span>'
                   f'<span class="meta">{meta}</span><span class="why">{why}</span></label>')
    if not out and later:
        out.append('<p class="o-sub o-pnone">지금 넣을 수 있는 제안 없음 · 제목을 누르면 근거</p>')
    return "".join(out + later) or '<p class="o-empty">제안이 없습니다.</p>'


def proposal_actions(report: dict[str, Any], state: dict[str, Any], *, compact: bool = False) -> str:
    states = [board.proposal_state(p, state["ctx"]) for p in report["proposals"]]
    ok = [(p, s) for p, s in zip(report["proposals"], states) if s["ok"]]
    rid = report["id"]
    confirmed = report_confirmed(state, report)
    if ok:
        picked = [(p, s) for p, s in ok if p["checked"]]
        requests, minutes = picked_totals([s for _, s in picked])
        hours = board.hours_text(minutes) if minutes is not None else "시간 일부 모름"
        summary = f"{len(picked)}건 · 요청 {requests}건 · {hours}" if picked else "체크한 제안 없음"
        label = "체크한 제안 넣기" if compact else "제안대로 넣기"
        main = (f'<button type="button" class="o-btn o-live pri" data-act="props" data-report="{_e(rid)}"'
                f'{"" if picked else " disabled"}>{icon("tick")}{label} · <span data-sum="{_e(rid)}">{_e(summary)}</span></button>')
    elif not confirmed:
        main = btn("읽었음으로 표시", "props", cls="pri", data={"report": rid, "confirm": "1"}, ic="tick",
                   title="넣을 제안이 없습니다. 읽고 확인했다는 표시만 남깁니다")
    else:
        main = ""
    note = "" if compact or (confirmed and not ok) else btn("의견만 남기기", "note", data={"target": f"report:{rid}"},
                                                             title="아래 의견 칸의 글을 남깁니다 (대기열은 그대로)")
    tail = ("" if not main else "GPU는 위쪽 '새 실험 GPU'를 따름" if compact else
            "넣은 뒤 10초 안에 되돌리기 · 남긴 의견은 다음 보고와 제안에 반영")
    tail = f'<span class="o-sub o-live">{_e(tail)}</span>' if tail else ""
    # when it was confirmed is on the card's chip, not repeated here
    return (f'<div class="o-acts">{main}{note}{tail}</div>' if main or note else "") + _skipped(confirmed)


def _skipped(entry: dict[str, Any] | None) -> str:
    """What the last 제안대로 넣기 left out and why (the toast fades; 12-21 three proposals went out unexplained)."""

    reasons = [str(r) for r in (entry or {}).get("skipped") or []]
    if not reasons:
        return ""
    items = "".join(f"<li>{_e(r)}</li>" for r in reasons)
    return (f'<details class="o-fold o-skip" data-key="skip-{_e(str((entry or {}).get("time")))}" open>'
            f'<summary><span class="o-err">건너뜀 {len(reasons)}건</span> · 대기열에 들어가지 않은 것과 이유</summary>'
            f"<ul>{items}</ul></details>")


def _confirm_text(entry: dict[str, Any] | None) -> str:
    if not entry:
        return ""
    when = board._t(entry.get("time"))
    n = entry.get("requests")
    return f"{when:%m-%d %H:%M} 확인" + (f" · 요청 {n}건 넣음" if n else "") if when else "확인함"


def report_chip(state: dict[str, Any], report: dict[str, Any]) -> str:
    entry = report_confirmed(state, report)
    return st("good", _confirm_text(entry)) if entry else st("warn", "확인 기다림")


def report_card(report: dict[str, Any], state: dict[str, Any], live: bool) -> str:
    """The latest experiment-end report: open until it is confirmed, then folded to one line (the proposals stay
    listed, those that can still be queued open)."""

    rid = report["id"]
    head = _e(report["title"])
    sub = " · ".join(_e(x) for x in (report["author"], report["date"], report["scope"]) if x)
    confirmed = report_confirmed(state, report)
    text = report_body(report)
    if confirmed:
        parts = sum(1 for sec in report["sections"] if sec["heading"])
        parts_text = f' <span class="o-sub">({parts}개 절)</span>' if parts else ""
        text = (f'<details class="o-fold o-repfold" data-key="rep-body-{_e(rid)}"><summary>보고서 본문 펼치기{parts_text}'
                f"</summary>{text}</details>")
    open_props = any(board.proposal_state(p, state["ctx"])["ok"] for p in report["proposals"])
    memo = (f'<textarea class="o-memo o-live" data-memo="report:{_e(rid)}" rows="2" '
            'placeholder="의견 (선택) · 예: APC 사이클 전용은 이번에 빼고 진행"></textarea>'
            if not confirmed or open_props else "")
    body = (text + '<h4 class="o-ph">다음 실험 제안</h4>'
            + zone("decide-props", proposal_rows(report, state, live))
            + (memo + zone("decide-acts", proposal_actions(report, state)) if live else ""))
    return card(head, body, sub=sub, right=zone("decide-chip", report_chip(state, report), "span"),
                cls="o-report", ident=f"rep-{_e(rid)}")


def old_reports(state: dict[str, Any]) -> str:
    older = state["reports"][1:]
    if not older:
        return ""
    items = []
    for r in older:
        entry = report_confirmed(state, r)
        items.append(f'<details class="o-fold" data-key="rep-{_e(r["id"])}"><summary><b>{_e(r["title"])}</b> '
                     f'<span class="o-sub">{_e(r["date"])} · {_e(_confirm_text(entry) or "확인 기록 없음")}</span></summary>'
                     f'{report_body(r)}<div class="o-sub">제안: {_e(" · ".join(p["title"] for p in r["proposals"]) or "없음")}</div>'
                     "</details>")
    return f'<div class="o-card"><h3 class="o-h">이전 보고 <span class="o-cnt">{len(older)}건</span></h3>{"".join(items)}</div>'


def _norm_params(params: dict[str, Any] | None) -> dict[str, Any]:
    p = dict(params or {})
    if "stride_seconds" not in p and p.get("stride_ratio") is not None and p.get("patch_seconds") is not None:
        p["stride_seconds"] = float(p["patch_seconds"]) * float(p["stride_ratio"])
    p.pop("stride_ratio", None)
    return p


def _value(key: str, value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "켬" if value else "끔"
    if key == "residual":
        return RESIDUAL_WORDS.get(str(value), str(value))
    if key == "multires_seconds":  # 장기 예측 L1: coarse bin lengths, a list or text such as "10·60"
        from ..models.constraints import multires_list

        bins = multires_list(value)
        return " · ".join(f"{b:g}초" for b in bins) if bins else "없음"
    if key.endswith("seconds"):
        return f"{float(value):g}초"
    if key in ("train.lr", "train.weight_decay"):
        return f"{float(value):.3g}"
    if isinstance(value, float):
        return f"{value:g}"
    return VALUE_WORDS.get(str(value), str(value))


def _same(a: Any, b: Any) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-6)
    except (TypeError, ValueError):
        return str(a) == str(b)


def change_words(key: str, old: Any, new: Any) -> str:
    """What a setting change means, in a few words."""

    words = {"norm": {"layer": "배치 통계 대신 시점마다 정규화", "batch": "시점마다 대신 배치 통계로 정규화"},
             "train.lr_schedule": {"plateau": "개선이 멈추면 학습률을 낮춤", "cosine": "학습률을 코사인으로 서서히 낮춤"},
             "revin_center": {"last": "입력을 마지막 값 기준으로 맞춤", "mean": "입력을 평균 기준으로 맞춤"},
             "channel_mode": {"mixing": "신호를 섞어 봄", "independent": "신호마다 따로 봄"},
             "residual": {"schedule": "레시피 일정 평균은 그대로 두고 편차만 학습", "auto": "값을 그대로 학습"}}
    if key in words:
        return words[key].get(str(new), "")
    if key == "revin":
        return "run마다 입력 수준을 맞춤" if new else "입력 수준을 맞추지 않음"
    if key == "train.warmup_epochs":
        return f"처음 {new} epoch는 학습률을 천천히 올림" if new else "warmup 없이 바로 학습"
    try:
        up = float(new) > float(old)
    except (TypeError, ValueError):
        return ""
    pairs = {"patch_seconds": ("더 길게 묶어 봄", "더 잘게 나눠 봄"),
             "stride_seconds": ("조각 간격이 넓어짐 (덜 겹침)", "조각 간격이 좁아짐 (더 겹침)"),
             "window.context_seconds": ("보는 과거가 길어짐", "보는 과거가 짧아짐"),
             "n_layers": ("층이 깊어짐", "층이 얕아짐"), "d_model": ("표현 폭이 넓어짐", "표현 폭이 좁아짐"),
             "d_ff": ("층 안쪽 폭이 넓어짐", "층 안쪽 폭이 좁아짐"), "n_heads": ("head가 많아짐", "head가 적어짐"),
             "train.lr": ("학습률이 높아짐", "학습률이 낮아짐"),
             "train.batch_size": ("한 번에 보는 window가 많아짐", "한 번에 보는 window가 적어짐"),
             "train.max_epochs": ("더 오래 학습할 수 있음", "짧게 학습")}
    if key in pairs:
        return pairs[key][0 if up else 1]
    if key in ("dropout", "attn_dropout", "head_dropout", "train.weight_decay"):
        return "과적합 억제가 강해짐" if up else "과적합 억제가 약해짐"
    return ""


def settings_diff(view: dict[str, Any]) -> tuple[list[tuple[str, Any, Any]], list[tuple[str, Any]], int | None]:
    """(changed settings, settings that stay, trial number) between the current setting (the reference trial) and
    the confirmed best setting (the top-5 label ``…_rN`` is the N-th best trial)."""

    ranked = view.get("ranked") or []
    top = view.get("top") or {}
    match = re.search(r"_r(\d+)$", str(top.get("label") or ""))
    pick = ranked[int(match.group(1)) - 1] if match and 0 < int(match.group(1)) <= len(ranked) else (ranked[0] if ranked else None)
    current = _norm_params(view.get("reference_params"))
    new = _norm_params((pick or {}).get("params"))
    if not current or not new:
        return [], [], (pick or {}).get("number")
    keys = [k for k in PARAM_ORDER if k in current or k in new]
    changed = [(k, current.get(k), new.get(k)) for k in keys if not _same(current.get(k), new.get(k))]
    same = [(k, new.get(k)) for k in keys if _same(current.get(k), new.get(k))]
    return changed, same, (pick or {}).get("number")


def adoption_opinions(view: dict[str, Any], state: dict[str, Any]) -> tuple[list[str], bool]:
    """The review opinion on a study from the newest report that has one, else a summary of the numbers."""

    for report in state["reports"]:
        if report["opinions"].get(view["name"]):
            return [str(x) for x in report["opinions"][view["name"]]], False
    out = []
    summary = board.cv_summary(view)
    folds = [f["change_pct"] for f in (view.get("cv") or {}).get("folds") or [] if f.get("change_pct") is not None]
    if summary:
        out.append(f"새 설정이 5묶음 중 {summary['wins']}묶음에서 낫고, 묶음 평균 {summary['mean']:+.1f}%입니다.")
    if folds:
        out.append(f"묶음별 변화는 {min(folds):+.1f}%에서 {max(folds):+.1f}%입니다.")
    record, top = (view.get("record") or {}).get("mean"), (view.get("top") or {}).get("mean")
    change = board._pct(top, record)
    if change is not None and summary:
        out.append(f"검증 run 확정값(seed 3개)은 {change:+.1f}%, 교차검증 평균은 {summary['mean']:+.1f}%입니다.")
    if measured_lines(view, state):
        pass  # the measured pair change and per-run notes follow the opinions
    elif view.get("kind") == "cycle":
        out.append("공정 전체 모델은 그대로라, 0.5초 조합의 사이클 밖 오차는 바뀌지 않습니다.")
    elif view.get("kind") == "full05":
        out.append("사이클 전용 모델은 그대로라, 0.5초 조합의 사이클 안 오차는 바뀌지 않습니다.")
    return out, True


def measured_lines(view: dict[str, Any], state: dict[str, Any]) -> list[str]:
    """What the saved predictions say about a decision (:mod:`ald_lab.pairs`, kept current by the lab server):
    the 0.5 s pair's change when this setting is adopted, and folds one validation run carries."""

    out = []
    effect = board.pair_effect(view, state["views"], state.get("pairs"))
    if effect:
        where = (f"교차검증 평균 {effect['change']:+.1f}% ({effect['wins']}/5 묶음에서 나음)" if effect["basis"] == "cv"
                 else f"검증 run에서 {effect['change']:+.1f}% (교차검증 전)")
        other = "공정 전체" if view.get("kind") == "cycle" else "사이클 전용"
        out.append(f"0.5초 조합(사이클 안 · 밖 합침)으로는 {where}. {other} 모델은 "
                   f"{'채택한 설정' if effect['other_tag'] == 'best' else '지금 설정'}, 사이클 안 비율 "
                   f"{effect['in_share'] * 100:.0f}%.")
    unit = view.get("unit") or "단위 미확인"
    for note in board.fold_run_notes(view)[:2]:
        out.append(f"묶음 {note['fold'][2:]}: {note['label']} 하나가 차이의 {note['weight'] * 100:.0f}% "
                   f"(오차 지금 {_num(note['cur'])}, 새 {_num(note['best'])} {unit}). 그 run을 빼면 "
                   f"{note['without']:+.1f}% (묶음 전체 {note['change']:+.1f}%).")
    return out


def adoption_card(view: dict[str, Any], state: dict[str, Any], live: bool) -> str:
    summary = board.cv_summary(view) or {"wins": 0, "adopt": False, "mean": 0.0}
    chip = st("good" if summary["adopt"] else "warn",
              f"{'채택 권장' if summary['adopt'] else '보류 권장'} · {summary['wins']} / 5 묶음")
    opinions, auto = adoption_opinions(view, state)
    who = "숫자 요약 (검토 의견은 다음 보고에서)" if auto else "검토 의견"
    folds = (view.get("cv") or {}).get("folds") or []
    unit = view.get("unit") or ""
    metric = {"mae_cycle": "사이클 안 MAE", "mae_other": "사이클 밖 MAE"}.get(view.get("objective"), "MAE")
    if view.get("kind") == "cycle":
        metric = "사이클 안 MAE"
    chart = oc.fold_dumbbell(folds, unit, metric=metric)
    changed, same, number = settings_diff(view)
    if changed:
        rows = "".join(f'<tr><td>{_e(PARAM_NAMES.get(k, k))}</td><td class="num">{_e(_value(k, a))}</td>'
                       f'<td class="num new">{_e(_value(k, b))}</td><td class="t2">{_e(change_words(k, a, b))}</td></tr>'
                       for k, a, b in changed)
        keep = " · ".join(f"{PARAM_NAMES.get(k, k)} {_value(k, v)}" for k, v in same)
        table = (f'<h4>바뀌는 설정 <span class="o-sub">trial {_e(number)} · 같은 것: {_e(keep or "없음")}</span></h4>'
                 '<table class="o-diff"><tr><th>설정</th><th class="num">지금</th><th class="num">새 설정</th>'
                 f"<th>무엇이 달라지나</th></tr>{rows}</table>")
    elif same:
        table = (f'<p class="o-sub">새 설정(trial {_e(number)})의 하이퍼파라미터가 지금 설정과 같습니다. '
                 "차이는 학습 조건(학습량 등)뿐입니다.</p>")
    else:
        table = '<p class="o-sub">설정 비교는 탐색 기록을 읽을 수 있을 때 보입니다.</p>'
    spread = bool(view.get("spread"))
    if spread:
        after = (f"<ol><li>{KEEP_WORDS}</li>"
                 f"<li>이 대상도 {_e(view.get('source_title') or view.get('source'))} 탐색에서 채택한 설정을 씁니다 "
                 "(4단계 조합에서 이 설정으로 묶음).</li>"
                 "<li>보류하면 이 대상은 지금 설정 그대로이고, 따로 탐색할지는 다음 보고에서 제안합니다.</li></ol>")
    else:
        redraw = ("진행 현황의 0.5초 조합 그림이 이 설정으로 다시 그려지고(서버가 자동 계산), "
                  if view.get("kind") in ("cycle", "full05") else "'채택 뒤'로 표시된 제안과 ")
        after = (f"<ol><li>{KEEP_WORDS}</li>"
                 f"<li>{redraw}이 탐색의 설정 전파 · 신호 묶음 빼기를 넣을 수 있게 바뀝니다.</li>"
                 "<li>다음 단계(공정 조건 탐색)는 이 설정에서 시작합니다.</li></ol>")
    name = view["name"]
    memo = (f'<textarea class="o-memo o-live" data-memo="study:{_e(name)}" rows="2" '
            'placeholder="의견 (선택) · 보류나 다시 확인을 고를 때 이유를 적어 두면 다음 제안에 반영"></textarea>')
    again = rechecked(view)
    acts = ('<div class="o-acts">'
            + btn("채택", "decide", cls="pri", data={"kind": "adopt", "target": name}, ic="tick")
            + btn("보류 · 지금 설정 유지", "decide", data={"kind": "hold", "target": name})
            + ("" if again else btn("다시 확인 · seed 2개 더", "decide", data={"kind": "recheck", "target": name},
                                    title="같은 5묶음을 seed 45 · 46으로 더 학습해 seed 5개로 다시 판정합니다 (요청 10건)"))
            + "</div>")
    seen = measured_lines(view, state)
    left = (f'<div class="o-prose"><h4>{who}</h4><ul>' + "".join(f"<li>{_rich(o)}</li>" for o in opinions) + "</ul>"
            + (f'<h4>저장된 예측으로 본 것</h4><ul>{"".join(f"<li>{_e(x)}</li>" for x in seen)}</ul>' if seen else "")
            + "</div>")
    return card(f"{'전파 판단' if spread else '채택 판단'} · {_e(view['title'])}",
                f'<div class="o-split">{left}<div class="o-fig">{chart}</div></div>{table}'
                f'<div class="o-split2"><div class="o-prose"><h4>채택하면 일어나는 일</h4>{after}</div>'
                f'<div>{memo if live else ""}{acts if live else ""}</div></div>',
                sub=(f"{_e(name)} · {'설정 전파 확인' if spread else '교차검증'} 5묶음 끝남"
                     + (" · 다시 확인 끝남 (seed 42~46)" if again else "")
                     + " · 판정 기준: 4묶음 이상에서 낫고 평균도 나으면 채택 권장"),
                right=chip, cls="o-adopt")


def z_adopt(state: dict[str, Any], live: bool) -> str:
    """The adoption (and 전파) cards that wait for a decision, at the top of 결정할 일; nothing when none waits (the
    rail says what comes next)."""

    return "".join(adoption_card(v, state, live) for v in adoption_ready(state))


def z_decided(state: dict[str, Any], live: bool) -> str:
    """The current decision per study and 설정 전파 target, newest first, each with one button that changes it
    (채택 ↔ 보류; the new decision is kept and can be taken back for 10 s like any other)."""

    ready = {v["name"] for v in adoption_ready(state)}
    decided = [v for v in [*state["views"], *state.get("spreads", [])]
               if v.get("decision") and not v.get("replaced_by") and v["name"] not in ready]
    if not decided:
        return ""
    decided.sort(key=lambda v: str(v["decision"].get("time") or ""), reverse=True)
    rows = []
    for v in decided:
        d = v["decision"]
        when = board._t(d.get("time"))
        summary = board.cv_summary(v)
        basis = f"{summary['wins']}/5 · 평균 {summary['mean']:+.1f}%" if summary and summary["done"] >= 5 else "-"
        if d["kind"] == "adopt":
            chip, act = st("good", "채택"), btn("보류로 바꾸기", "decide", cls="sm ghost", data={"kind": "hold", "target": v["name"]},
                                                 title="지금 설정을 그대로 씁니다 (이미 넣은 요청은 대기열에 그대로)")
        elif d["kind"] == "hold":
            chip, act = st("", "보류"), btn("채택으로 바꾸기", "decide", cls="sm ghost", data={"kind": "adopt", "target": v["name"]},
                                             title="새 설정을 씁니다 (전파 · 신호 빼기 제안이 열림)")
        else:
            chip, act = st("run", "다시 확인 중"), ""
        memo = f'<div class="o-sub">{_e(d["text"])}</div>' if d.get("text") else ""
        rows.append(f'<tr><td class="num">{_e(f"{when:%m-%d}" if when else "-")}</td><td>{_e(v["title"])}{memo}</td>'
                    f'<td class="num">{_e(basis)}</td><td>{chip}</td><td class="act">{act if live else ""}</td></tr>')
    kinds = [v["decision"]["kind"] for v in decided]
    count = " · ".join(f"{board.DECISIONS[k]} {kinds.count(k)}" for k in ("adopt", "hold", "recheck") if kinds.count(k))
    return card(f'결정한 탐색 · 전파 대상 <span class="o-cnt">{count}</span>',
                '<div class="o-scroll short" data-scroll="decided"><table class="o-tab"><tr><th class="num">날짜</th>'
                '<th>탐색 · 대상</th><th class="num">교차검증</th><th>결정</th><th></th></tr>' + "".join(rows) + "</table></div>",
                sub="바꾸면 새 결정이 기록에 남음 · 이미 넣은 전파 · 신호 빼기 요청은 대기열에 그대로")


def next_cards(state: dict[str, Any]) -> tuple[int, int, datetime | None]:
    """Studies and 설정 전파 targets whose check requests wait or run: (how many, how many running, when the first
    of them is expected to finish and come up as a card)."""

    from ..hpo import spread_parts

    ends: dict[str, list[datetime | None]] = {}
    running: set[str] = set()
    for i in state["plan"]:
        kind = i.get("kind")
        key = (i.get("study") if kind == "교차검증 확인" else
               (spread_parts(i.get("name")) or {}).get("name") if kind == "전파 확인" else None)
        if not key:
            continue
        ends.setdefault(key, []).append(board._t(i.get("end_at")))
        if i.get("status") == "running":
            running.add(key)
    known = [max(t) for t in ends.values() if t and None not in t]
    return len(ends), len(running), (min(known) if known else None)


def z_wait(state: dict[str, Any]) -> str:
    """What waits for a decision now (adoption cards, an unconfirmed report, proposals a decision opened) and what
    comes next (checks still in the queue)."""

    now = state["now"]
    items, n = [], 0
    ready = adoption_ready(state)
    if ready:
        spread = sum(1 for v in ready if v.get("spread"))
        what = " · ".join(w for w in (f"채택 판단 {len(ready) - spread}건" if len(ready) > spread else "",
                                      f"전파 판단 {spread}건" if spread else "") if w)
        items.append(f'<a class="o-wait on" href="#ops-decide"><b>{what}</b><span class="o-sub">교차검증 5묶음이 끝남 · '
                     f'이 화면 맨 위 카드</span>{st("warn", "결정 기다림")}</a>')
        n += len(ready)
    report = latest_report(state)
    if report:
        ok = sum(1 for p in report["proposals"] if board.proposal_state(p, state["ctx"])["ok"])
        if not report_confirmed(state, report):
            items.append(f'<a class="o-wait on" href="#rep-{_e(report["id"])}"><b>{_e(report["title"])}</b>'
                         f'<span class="o-sub">제안 {len(report["proposals"])}건 · 지금 넣을 수 있는 것 {ok}건</span>'
                         f'{st("warn", "확인 기다림")}</a>')
            n += 1
        elif ok:
            items.append(f'<a class="o-wait on" href="#rep-{_e(report["id"])}"><b>넣을 수 있는 제안 {ok}건</b>'
                         f'<span class="o-sub">{_e(report["title"])}</span>{st("warn", "넣기 기다림")}</a>')
            n += 1
    checks, active, first = next_cards(state)
    if checks:
        when = f" · 첫 카드 {_hm(first, now)} 예상" if first else ""
        items.append(f'<div class="o-wait"><b>곧 올라올 판단 {checks}건</b><span class="o-sub">교차검증이 끝나는 대로 하나씩{when}</span>'
                     f'{st("run" if active else "", "교차검증 중" if active else "대기열에 있음")}</div>')
    if not n:
        items.insert(0, '<p class="o-empty">지금 결정할 것은 없습니다.</p>')
    return card(f'판단 대기 <span class="o-cnt">{n}건</span>', "".join(items))


def z_history(state: dict[str, Any]) -> str:
    """Decisions by day: a report's confirmations as one line (the requests added up), the studies adopted (held,
    sent to 다시 확인) on one day as one line, and the direction decisions of ``configs/plan/decisions.yaml``.
    What was taken back right away (되돌리기) is left out."""

    reports: dict[str, list[dict[str, Any]]] = {}
    days: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for e in board.live_entries(state["log"]):
        when = board._t(e.get("time"))
        target = str(e.get("target") or "")
        if when is None:
            continue
        if e["kind"] == "report" and target.startswith("report:"):
            reports.setdefault(target[7:], []).append({**e, "when": when})
        elif e["kind"] in board.STUDY_DECISIONS:
            days.setdefault((f"{when:%Y-%m-%d}", e["kind"]), []).append({**e, "when": when})
    rows = []
    for rid, entries in reports.items():
        title = next((r["title"] for r in state["reports"] if r["id"] == rid), rid)
        total = sum(int(e.get("requests") or 0) for e in entries)
        extra = (f" · 요청 {total}건" if total else "") + (f" ({len(entries)}번 넣음)" if len(entries) > 1 else "")
        rows.append((max(e["when"] for e in entries), f"{title} 확인{extra}"))
    for (_, kind), entries in days.items():
        names = list(dict.fromkeys((state["by_name"].get(str(e.get("target"))) or {}).get("title") or str(e.get("target"))
                                   for e in entries))
        rows.append((max(e["when"] for e in entries), f"{board.DECISIONS[kind]} {len(names)}건: {', '.join(names)}"))
    for p in board.past_decisions():
        try:
            when = datetime.fromisoformat(p["date"])
        except ValueError:
            continue
        rows.append((when, p["text"]))
    rows.sort(key=lambda r: r[0], reverse=True)
    items = "".join(f"<li><time>{t:%m-%d}</time><span>{_e(text)}</span></li>" for t, text in rows[:20])
    return card("결정 기록", f'<ul class="o-hist">{items}</ul>' if items else '<p class="o-empty">아직 없음</p>',
                sub="방향 결정 · 보고 확인 · 탐색 채택과 보류 (같은 날 같은 결정은 한 줄)")


def z_notes(state: dict[str, Any]) -> str:
    """Notes left on the page (none: no card)."""

    items = []
    for e in board.notes(state["log"])[:12]:
        when = board._t(e.get("time"))
        target = str(e.get("target") or "")
        where = ("보고서" if target.startswith("report:") else
                 (state["by_name"].get(target) or {}).get("title") or target)
        word = board.DECISIONS.get(e["kind"], e["kind"])
        items.append(f'<li><time>{when:%m-%d}</time><span><b>{_e(where)}</b> <span class="o-sub">{_e(word)}</span>'
                     f"<br>{_e(e['text'])}</span></li>" if when else "")
    if not any(items):
        return ""
    return card("남긴 의견", f'<ul class="o-hist">{"".join(items)}</ul>', sub="다음 보고와 제안에 반영됩니다")


def decide_screen(state: dict[str, Any], zones: dict[str, str], live: bool) -> str:
    """Cards that wait for a decision first, then the latest report (folded once confirmed), the decisions made
    (with a button to change each) and older reports; the rail says what waits and what was decided when."""

    report = latest_report(state)
    main = (report_card(report, state, live) if report else
            card("실험 종료 보고", '<p class="o-empty">아직 보고서가 없습니다. 실험이 끝나면 보고서와 다음 실험 제안이 올라옵니다.</p>'))
    rail = zone("decide-wait", zones["decide-wait"]) + zone("decide-history", zones["decide-history"]) + zone(
        "decide-notes", zones["decide-notes"])
    return ('<p class="o-h1sub">채택 판단과 실험 종료 보고 · 버튼은 한 번, 누른 뒤 10초 안에 되돌릴 수 있음</p>'
            f'<div class="o-two"><div>{zone("decide-adopt", zones["decide-adopt"])}{main}'
            f'{zone("decide-decided", zones["decide-decided"])}{old_reports(state)}</div>'
            f"<div>{rail}</div></div>")


# ----------------------------------------------------------------------------- 실험 넣기 · 대기열

def z_timeline(state: dict[str, Any]) -> str:
    now = state["now"]
    plan = state["plan"]
    t0 = (now - timedelta(hours=12)).replace(minute=0, second=0, microsecond=0)
    t0 -= timedelta(hours=t0.hour % 6)
    extra = ghosts(state)
    ends = [board._t(i.get("end_at")) for i in plan] + [g["end"] for g in extra]
    _, t1 = oc.window([t for t in ends if t], now, back_days=1, ahead_hours=12)
    rows = []
    finished = []
    for q in state["requests"]:
        begin, end = board._t(q.get("started")), board._t(q.get("finished"))
        if begin and end and end > t0 and q.get("status") in ("done", "failed", "cancelled"):
            finished.append((begin, end, q))
    if finished:
        blocks = [{"start": b, "end": e, "cls": ROLE_CLASS.get(_request_role(q), "o-other") + " o-past",
                   "state": q.get("status")} for b, e, q in finished]
        titles = list(dict.fromkeys(_short_title(q, state) for _, _, q in sorted(finished, key=lambda x: x[1])))
        note = f"끝남 {len(finished)}건 · " + ", ".join(titles[-3:]) + (f" 외 {len(titles) - 3}건" if len(titles) > 3 else "")
        rows.append({"label": "끝남", "blocks": blocks, "note": note, "note_cls": "o-t"})
    running = [i for i in plan if i["status"] == "running"]
    if running:
        i = running[0]
        done, total = i.get("progress") or (0, 0)
        end = board._t(i.get("end_at"))
        note = f"{item_title(i, state)} · {done} / {total}" + (f" · {_hm(end, now)} 끝 예상" if end else "")
        rows.append({"label": "실행 중", "strong": True, "note": note, "note_cls": "o-b",
                     "blocks": [{"start": board._t(i.get("start_at")) or now, "end": end, "cls": ROLE_CLASS.get(_role(i)),
                                 "state": "running"}]})
    queued = [i for i in plan if i["status"] == "queued"]
    if queued:
        blocks = [{"start": board._t(i.get("start_at")), "end": board._t(i.get("end_at")), "cls": ROLE_CLASS.get(_role(i)),
                   "state": "queued"} for i in queued if board._t(i.get("start_at"))]
        end = board.queue_end(plan)
        note = f"대기 {len(queued)}건" + (f" · {_day(end)} {end:%H:%M} 모두 끝 예상" if end else " · 끝 시각 모름")
        rows.append({"label": "대기", "blocks": blocks, "note": note, "note_cls": "o-t"})
    for g in extra:
        rows.append({"label": f"제안 · {g['short']}", "prop": g["key"], "note": g["note"], "note_cls": "o-t",
                     "blocks": [{"start": g["start"], "end": g["end"], "cls": g["cls"], "state": "ghost"}]})
    if not rows:
        return card("대기열 시간표", '<p class="o-empty">최근에 끝난 요청도, 대기 중인 요청도 없습니다.</p>')
    end = queue_end(state)
    svg = oc.lanes(rows, now, t0, t1, label_w=200, pitch=30, bar=18, ticks="6h",
                   empty_from=end if end and end < t1 else None, label="대기열 시간표")
    compare = any("o-cmp" in str(b.get("cls")) for r in rows for b in r["blocks"])
    right = legend([("o-k-search", "탐색"), ("o-k-confirm", "확정"), ("o-k-cv", "교차검증"), ("o-k-spread", "설정 전파"),
                    ("o-k-abl", "신호 빼기")] + ([("o-k-cmp", "미래값 비교")] if compare else [])
                   + [("o-k-dash", "체크한 제안 (미리 보기)"), ("o-k-now", "지금")])
    return card(f'대기열 시간표 <span class="o-cnt">{t0:%m-%d %H}시 ~ {t1 - timedelta(minutes=1):%m-%d}</span>', svg,
                sub="끝난 것, 지금 도는 것, 기다리는 것, 체크한 제안이 들어갈 자리(점선)를 한 시간 축에 · 넣으면 실선으로 바뀜",
                right=right)


def _request_role(q: dict[str, Any]) -> str:
    from ..hpo import request_label

    return board.ROLES.get(request_label(q)[0], "other")


def _request_title(q: dict[str, Any], state: dict[str, Any]) -> str:
    from ..hpo import request_label

    kind, study = request_label(q)
    return check_title(kind, study, str(q.get("name") or ""), state) or str(q.get("memo") or q.get("name") or q.get("id"))


def _short_title(q: dict[str, Any], state: dict[str, Any]) -> str:
    """A request in a few words for a crowded line: '<target> 전파' for 설정 전파, else :func:`_request_title`."""

    from ..hpo import spread_parts

    parts = spread_parts(q.get("name"))
    if parts and parts["fold"] is not None:
        return f"{board.short_target(parts['target'])} 전파"
    return _request_title(q, state)


def _group_key(item: dict[str, Any]) -> tuple[Any, ...]:
    """Queue items that read as one line: the requests of one study and kind, 설정 전파 per target, 미래값 비교 per
    target and setting."""

    from ..hpo import fcx_parts, spread_parts

    fcx = fcx_parts(item.get("name"))
    if fcx:
        return ("fcx", fcx["target"], fcx["tag"])
    parts = spread_parts(item.get("name")) if item.get("kind") == "전파 확인" else None
    return (item.get("kind"), parts["name"] if parts else item.get("study"))


def _group_title(group: list[dict[str, Any]], state: dict[str, Any]) -> str:
    from ..hpo import fcx_parts

    first = group[0]
    fcx = fcx_parts(first.get("name"))
    if fcx and len(group) > 1:
        ways = dict.fromkeys(FCX_WORDS[(fcx_parts(i.get("name")) or fcx)["variant"]] for i in group)
        return f"{board.short_target(fcx['target'])} 미래값 비교 ({' · '.join(ways)}) · {len(group)}건"
    return item_title(first, state) + (f" · {len(group)}건" if len(group) > 1 else "")


def z_launch_props(state: dict[str, Any], live: bool) -> str:
    report = latest_report(state)
    if not report:
        return card("다음 실험 제안", '<p class="o-empty">제안이 없습니다. 실험이 끝나면 실험 종료 보고와 함께 올라옵니다.</p>')
    return card(f'다음 실험 제안 <span class="o-cnt">{_e(report["title"])}에서</span>',
                proposal_rows(report, state, live) + (proposal_actions(report, state, compact=True) if live else ""),
                sub='체크한 것만 넣음 · 보고서 본문은 "결정할 일"', right=report_chip(state, report))


def z_pick_cv(state: dict[str, Any], live: bool) -> str:
    from ..hpo import confirmed_gain

    ctx = state["ctx"]
    rows = []
    for v in state["views"]:
        if not v.get("kind") or v.get("replaced_by") or not confirmed_gain(v):
            continue
        change = board._pct((v.get("top") or {}).get("mean"), (v.get("record") or {}).get("mean"))
        fit = (v.get("record") or {}).get("fit_minutes")
        minutes = (float(fit) * board.CV_REQUESTS * ctx.get("factor", 1.0)
                   if fit is not None and math.isfinite(float(fit)) else None)
        summary = board.cv_summary(v)
        decision = (v.get("decision") or {}).get("kind")
        if summary and summary["done"] >= 5 and decision in ("adopt", "hold"):
            state_cell = st("good" if decision == "adopt" else "", f"{summary['wins']}/5 · {board.DECISIONS[decision]}")
            act = ""
        elif summary and summary["done"] >= 5 and v["name"] in ctx["cv_active"]:
            state_cell, act = st("run", "다시 확인 중"), ""
        elif summary and summary["done"] >= 5:
            state_cell = st("good" if summary["adopt"] else "warn",
                            f"{summary['wins']}/5 · {'채택 권장' if summary['adopt'] else '보류 권장'} · 결정 기다림")
            act = ""
        elif v["name"] in ctx["cv_active"]:
            state_cell, act = st("run", "대기열에 있음"), ""
        elif summary:
            state_cell, act = st("", f"{summary['done']}/5 끝남"), ""
        else:
            state_cell = '<span class="o-sub">안 넣음</span>'
            act = btn("넣기", "cv", cls="sm", data={"name": v["name"]}) if v["name"] in ctx["cv_candidates"] else ""
        rows.append((v["name"] not in ctx["cv_candidates"], v["title"],
                     (f'<tr><td>{_e(v["title"])}<div class="o-sub">{_e(v["name"])}</div></td><td class="num">{_pct(change)}</td>'
                      f'<td class="num">요청 {board.CV_REQUESTS}건 · {board.hours_text(minutes)}</td><td>{state_cell}</td>'
                      f'<td class="act">{act}</td></tr>')))
    if not rows:
        return '<p class="o-empty">교차검증할 확정 개선이 없습니다 (상위 5개 확정이 기록을 넘은 탐색이 생기면 여기 올라옵니다).</p>'
    rows.sort()
    n = len(ctx["cv_candidates"])
    head = ('<div class="o-acts top"><span class="o-sub">지금 설정과 새 설정을 교차검증 5묶음 × seed 3개로 비교 '
            '(탐색 하나에 요청 10건, 가상 센서 먼저)</span>'
            + (btn(f"안 넣은 {n}개 모두 넣기", "cv-all", cls="sm pri", title=", ".join(ctx["cv_candidates"])) if n else "")
            + "</div>")
    return (head + '<div class="o-scroll" data-scroll="pick-cv"><table class="o-tab"><tr><th>확정 개선</th><th class="num">기록 대비</th>'
            '<th class="num">요청 · 시간</th><th>상태</th><th></th></tr>' + "".join(r[2] for r in rows) + "</table></div>")


def z_pick_hpo(state: dict[str, Any], live: bool) -> str:
    groups = []
    names = {"cycle": "가상 센서 0.5초 사이클 전용", "full05": "가상 센서 0.5초 공정 전체", "full1": "가상 센서 1초",
             "forecast": "미래값 예측"}
    for kind, title in names.items():
        part = sorted((v for v in state["views"] if v.get("kind") == kind), key=lambda v: (bool(v.get("replaced_by")), v["title"]))
        if not part:
            continue
        rows = []
        for v in part:
            state_ = v.get("state")
            acts = []
            if state_ in ("new", "partial", "failed", "cancelled"):
                word = "이어서 넣기" if state_ in ("partial", "cancelled") else "넣기"
                acts.append(btn(word, "study", cls="sm", data={"name": v["name"]},
                                title="대기열 맨 뒤에 넣습니다 (멈춘 탐색은 이어서 합니다)"))
            waiting = any(i.get("kind") == "상위 5개 확정" for i in v.get("followups") or [])
            done = (v.get("counts") or {}).get("complete") or 0
            if state_ == "done" and done and not v.get("top") and not waiting:
                acts.append(btn("상위 5개 확정", "top", cls="sm", data={"name": v["name"]},
                                title="탐색 상위 5개 설정을 seed 42 · 43 · 44로 다시 학습해 결과를 확정합니다"))
            out = v["outcome"]
            rows.append(f'<tr class="{"dim" if v.get("replaced_by") else ""}"><td>{_e(v["title"])}<div class="o-sub">{_e(v["name"])}</div></td>'
                        f'<td>{st(OUTCOME_DOT.get(out["cls"], ""), out["text"])}</td><td class="act">{"".join(acts)}</td></tr>')
        groups.append(f'<tr class="grp"><th colspan="3">{_e(title)} {len(part)}개</th></tr>' + "".join(rows))
    if not groups:
        return '<p class="o-empty">탐색 설정이 없습니다. 서버에서 <code>python scripts/hpo_studies.py</code>로 만드세요.</p>'
    return ('<p class="o-sub">한 탐색은 대상 하나의 PatchTST 설정을 trial 150개로 찾습니다 (GPU 4장, 성적이 낮은 trial은 도중에 끊음). '
            "누른 순서대로 대기열 맨 뒤에 들어갑니다.</p>"
            '<div class="o-scroll" data-scroll="pick-hpo"><table class="o-tab">' + "".join(groups) + "</table></div>")


def file_pane() -> str:
    return ('<p class="o-sub">실험 계획 파일을 올리거나 붙여 넣으면 미리보기에서 작업 수와 문제를 보여 주고, "모두 넣기" 한 번으로 '
            "적힌 순서대로 대기열에 들어갑니다. <b>.md</b>: 차수마다 <code>### 15차: …</code> 제목 아래 <code>| 순서 | 칸 | 입력 |</code> "
            "표 (직접 설정 칸 이름 그대로). <b>.yaml</b>: <code>configs/experiments</code> 형식의 실험 설정 (<code>---</code>로 여러 개).</p>"
            '<div class="o-frow"><input type="file" id="lab-file-input" accept=".md,.markdown,.txt,.yaml,.yml">'
            '<button type="button" class="o-btn" id="lab-file-plan">미리보기</button>'
            '<button type="button" class="o-btn pri" id="lab-file-run" disabled>모두 넣기</button></div>'
            '<textarea id="lab-file-text" class="o-code" rows="7" placeholder="### 15차: …&#10;| 순서 | 칸 | 입력 |&#10;|---|---|---|&#10;'
            '| 1 | 기준 실험 | g1_forecast_params |&#10;…  또는 실험 YAML"></textarea><div id="lab-file-preview"></div>')


def form_pane() -> str:
    return ('<p class="o-sub">칸에 값을 쉼표로 여러 개 넣으면(예: <code>8, 32</code>) 가능한 조합을 모두 만듭니다. '
            '"탐색용"은 대표 대상 · seed 2개 · 짧은 학습, "정식 학습"은 모든 대상 · seed 3개 · 실험 기본 학습량입니다. '
            "GPU는 위쪽 '새 실험 GPU'를 따릅니다.</p>"
            '<div id="lab-form" class="lab-form"><p class="o-sub">서버에서 열면 양식이 나타납니다.</p></div><div id="lab-preview"></div>')


def z_queue(state: dict[str, Any], live: bool) -> str:
    from ..launch import held_seconds, remaining_text

    now, plan = state["now"], state["plan"]
    by_id = {q["id"]: q for q in state["requests"]}
    running = [i for i in plan if i["status"] == "running"]
    queued = [i for i in plan if i["status"] == "queued"]
    out = []
    for i in running:
        q = by_id.get(i["id"]) or {}
        done, total = i.get("progress") or (0, 0)
        share = min(1.0, done / total) if total else 0.0
        end = board._t(i.get("end_at"))
        unit = i.get("unit") or "작업"
        if unit == "trial":
            per = ((state["by_name"].get(i.get("study") or "") or {}).get("progress") or {}).get("per_trial_min")
            pace = f"trial당 {per:.1f}분" if per else ""
        else:
            pace = next((x for x in remaining_text(q).split(" · ") if x.startswith("작업당")), "") if q else ""
        bits = [f"{unit} {done} / {total}" if total else "", pace,
                f"{_hm(end, now)} 끝 예상" if end else "끝 시각 계산 중", f"GPU {q.get('gpus', '')}"]
        stop = btn("중지", "stop", cls="sm ghost", data={"id": i["id"], "arm": "한 번 더 누르면 중지"}, ic="stop",
                   title="되돌릴 수 없어 한 번 더 묻습니다. 극한 탐색은 끝난 trial이 남고, 다시 넣으면 이어서 합니다")
        log = (f'<details class="o-log" data-log="{_e(i["id"])}" data-key="log-{_e(i["id"])}"><summary class="o-btn sm ghost o-live">'
               f'{icon("log")}로그</summary><pre class="o-code">…</pre></details>')
        out.append(f'<div class="o-qi run"><div class="h">{st("run", "실행 중")}<b>{_e(item_title(i, state))}</b></div>'
                   f'<div class="o-pb"><i style="width:{100 * share:.1f}%"></i></div>'
                   f'<div class="w"><span class="o-sub">{_e(" · ".join(b for b in bits if b))}</span>'
                   f'<div class="r">{log if live else ""}{stop}</div></div></div>')
    end = board.queue_end(plan)
    gpus = len(state["gpus"])
    if not running and not queued:
        out.append(f'<div class="o-warnbox"><b>지금 대기열이 비어 있습니다</b> · GPU {gpus}장이 쉬는 중입니다. 왼쪽 제안이나 직접 고르기에서 넣으세요.</div>')
    elif end is not None:
        out.append(f'<div class="o-warnbox"><b>{_hm(end, now)} 이후 대기 없음</b> · 이대로면 그때부터 GPU {gpus}장이 쉽니다. '
                   "왼쪽 제안을 넣으면 이어서 돕니다.</div>")
    groups: list[list[dict[str, Any]]] = []
    for i in queued:
        if groups and _group_key(groups[-1][0]) == _group_key(i) and (i.get("study") or _group_key(i)[0] == "fcx"):
            groups[-1].append(i)
        else:
            groups.append([i])
    lines = []
    for place, g in enumerate(groups):
        first, last = g[0], g[-1]
        start, end_ = board._t(first.get("start_at")), board._t(last.get("end_at"))
        title = _group_title(g, state)
        ids = ",".join(i["id"] for i in g)
        held = max((held_seconds(by_id.get(i["id"]) or {}) for i in g), default=0)
        when = (f"{_hm(start, now)} 시작" if start else "앞 작업 뒤 시작") + (
            f" · {_hm(end_, now)} 끝 예상" if end_ else "")
        if held:
            when += f" · {held:.0f}초 안에 되돌리기 가능"
        label = "다음" if place == 0 else f"{place + 1}번째"
        acts = ((btn("먼저", "front", cls="sm ghost", data={"ids": ids}, ic="up", title="실행 중인 것 바로 다음으로 옮깁니다")
                 if place else "") + btn("빼기", "remove", cls="sm ghost", data={"ids": ids}, ic="x",
                                         title="대기열에서 뺍니다 (10초 안에 되돌리기)"))
        lines.append(f'<div class="o-qi"><div class="h">{st("", label)}<b>{_e(title)}</b></div>'
                     f'<div class="w"><span class="o-sub">{_e(when)}</span><div class="r">{acts}</div></div></div>')
    out += lines[:QUEUE_SHOWN]
    if len(lines) > QUEUE_SHOWN:  # the rest folded: a long queue no longer pushes everything else down
        rest = [i for g in groups[QUEUE_SHOWN:] for i in g]
        last_end = board._t(rest[-1].get("end_at"))
        tail = f" · {_hm(last_end, now)} 모두 끝 예상" if last_end else ""
        out.append(f'<details class="o-fold o-qmore" data-key="queue-more"><summary>나머지 {len(lines) - QUEUE_SHOWN}묶음 · '
                   f"요청 {len(rest)}건{_e(tail)}</summary>{''.join(lines[QUEUE_SHOWN:])}</details>")
    recent = [q for q in state["requests"] if q.get("status") in ("done", "failed", "cancelled") and q.get("finished")
              and not q.get("removed")]
    recent.sort(key=lambda q: str(q.get("finished")), reverse=True)
    finished: list[dict[str, Any]] = []  # a study's requests that ended one after another as one line
    for q in recent:
        title = _request_title(q, state)
        if finished and finished[-1]["title"] == title and finished[-1]["status"] == q["status"]:
            finished[-1]["n"] += 1
            continue
        if len(finished) == 5:
            break
        finished.append({"title": title, "status": q["status"], "time": board._t(q["finished"]), "n": 1})
    if finished:
        words = {"done": "완료", "failed": "실패", "cancelled": "취소"}
        rows = []
        for f in finished:
            count = f" · {f['n']}건" if f["n"] > 1 else ""
            rows.append(f'<div class="o-done"><time>{_e(_hm(f["time"], now))}</time><b>{_e(f["title"] + count)}</b>'
                        f'{st({"done": "good", "failed": "bad"}.get(f["status"], ""), words[f["status"]])}</div>')
        out.append("<h4>최근 끝남</h4>" + "".join(rows) + '<div class="o-sub">전체 목록은 "누적 기록"</div>')
    head = f'대기열 <span class="o-cnt">실행 {len(running)} · 대기 {len(queued)}</span>'
    sub = "같은 탐색의 요청은 한 줄 · 먼저 · 빼기는 10초 안에 되돌리기 가능"
    if queued and not state["worker"] and not running:
        sub += " · 작업자가 멈춰 있어 다음 넣기 때 다시 깨어납니다"
    return card(head, "".join(out), sub=sub)


def launch_screen(state: dict[str, Any], zones: dict[str, str], live: bool) -> str:
    tabs = ('<div class="o-tabs" data-tabs="pick">'
            '<button type="button" data-pick="cv" class="on">교차검증</button>'
            '<button type="button" data-pick="hpo">극한 탐색</button>'
            '<button type="button" data-pick="file" class="o-live">실험 파일 (.md · .yaml)</button>'
            '<button type="button" data-pick="form" class="o-live">직접 설정 (고급)</button></div>')
    panes = (f'<div data-paneset="pick" data-pane="cv">{zone("pick-cv", zones["pick-cv"])}</div>'
             f'<div data-paneset="pick" data-pane="hpo" hidden>{zone("pick-hpo", zones["pick-hpo"])}</div>'
             + (f'<div data-paneset="pick" data-pane="file" hidden>{file_pane()}</div>'
                f'<div data-paneset="pick" data-pane="form" hidden>{form_pane()}</div>' if live else ""))
    pick = card("직접 고르기", tabs + panes, sub='넣는 곳은 여기 하나 · 어느 탭이든 "넣기" 한 번이면 오른쪽 대기열에 바로 들어감')
    return ('<p class="o-h1sub">제안 넣기 · 직접 고르기 · 대기열 순서 · 넣거나 뺀 뒤 10초 안에 되돌릴 수 있음 (중지만 두 번 확인)</p>'
            + zone("launch-timeline", zones["launch-timeline"])
            + f'<div class="o-two wide"><div>{zone("launch-props", zones["launch-props"])}{pick}</div>'
            f'<div>{zone("launch-queue", zones["launch-queue"])}</div></div>')


# ----------------------------------------------------------------------------- 탐색 결과

def _study_detail(v: dict[str, Any]) -> str:
    unit = v.get("unit") or ""
    record = v.get("record") or {}
    parts = []
    if v.get("description"):
        parts.append(f'<p class="o-sub">{_e(v["description"])} · {_e(v.get("label") or "")}</p>')
    facts = []
    if record.get("mean") is not None:
        sd = f" · seed 편차 {record['sd_pct']:.0f}%" if record.get("sd_pct") is not None else ""
        fit = f" · 학습 {record['fit_minutes']:.0f}분" if record.get("fit_minutes") else ""
        facts.append(f"기록 (지금 설정, seed {record.get('seeds', '?')}개 평균) {_num(record['mean'])} {unit}{sd}{fit}")
    if v.get("best") is not None:
        facts.append(f"탐색 최고 (trial {v.get('best_number')}, seed 1개) {_num(v['best'])} {unit} "
                     f"{_pct(board._pct(v['best'], record.get('mean')))}")
    if v.get("top"):
        facts.append(f"상위 {v['top']['settings']}개 확정 최고 (seed {v['top']['seeds']}개) {_num(v['top']['mean'])} {unit} "
                     f"{_pct(board._pct(v['top']['mean'], record.get('mean')))}")
    auto = v.get("auto") or {}
    if auto.get("reason"):
        facts.append(f"자동 확정 판단: {auto['reason']}")
    if v.get("saturation"):
        facts.append(f"포화 판정: {v['saturation']}")
    if facts:
        parts.append("<ul>" + "".join(f"<li>{_e(f)}</li>" for f in facts) + "</ul>")
    ranked = v.get("ranked") or []
    if ranked:
        from ..hpo import brief_settings

        rows = "".join(f'<tr><td class="num">{r["number"]}</td><td class="num">{_num(r["value"])}</td>'
                       f'<td class="num">{_pct(board._pct(r["value"], record.get("mean")))}</td>'
                       f'<td class="t2">{_e(brief_settings(r["params"]))}</td></tr>' for r in ranked)
        parts.append('<h4>상위 trial 5개 (seed 1개 값)</h4><table class="o-tab"><tr><th class="num">trial</th>'
                     f'<th class="num">값 ({_e(unit)})</th><th class="num">기록 대비</th><th>설정</th></tr>{rows}</table>')
    folds = (v.get("cv") or {}).get("folds") or []
    if folds:
        from ..pairs import largest_gap, run_number

        per_run = (v.get("runs") or {}).get("folds") or {}
        rows = []
        for f in folds:
            gap = largest_gap(per_run.get(f["fold"]))
            run = (f'<td>{_e(run_number(gap["run"]))} · {_num(gap["cur"])} → {_num(gap["best"])} '
                   f'<span class="o-sub">· 차이의 {gap["weight"] * 100:.0f}%</span></td><td class="num">{_pct(gap["without"])}</td>'
                   if gap else '<td class="o-sub">-</td><td class="num">-</td>')
            rows.append(f'<tr><td>{_e(f["fold"])}</td><td class="num">{_num(f["current"])}</td><td class="num">{_num(f["best"])}</td>'
                        f'<td class="num">{_pct(f["change_pct"])}</td>{run}</tr>')
        parts.append(f'<h4>교차검증 · {_e(v["cv"].get("verdict"))}</h4><table class="o-tab"><tr><th>묶음</th>'
                     f'<th class="num">지금</th><th class="num">새 설정</th><th class="num">변화</th>'
                     f'<th>가장 크게 갈린 run (지금 → 새, {_e(unit or "단위 미확인")})</th><th class="num">그 run 빼면</th></tr>'
                     f'{"".join(rows)}</table>')
    p1 = v.get("ablation") or {}
    if p1.get("groups"):
        rows = "".join(f'<tr><td>{_e(g["name"])}</td><td class="num">{_e(g.get("removed") or "-")}</td>'
                       f'<td class="num">{_num(g.get("mean")) if g.get("mean") is not None else "-"}</td>'
                       f'<td class="num">{_pct(g.get("change_pct"))}</td><td>{_e(P1_WORDS.get(g["state"], g["state"]))}'
                       f'{(" · " + _e(g["reason"])) if g.get("reason") else ""}</td></tr>' for g in p1["groups"])
        base = p1.get("base") or {}
        parts.append(f'<h4>신호 묶음 빼기 (2단계 P1) · {_e({"best": "채택한 설정", "cur": "지금 설정"}.get(p1.get("setting"), ""))}</h4>'
                     f'<p class="o-sub">기록 입력 그대로 {_num(base.get("mean"))} {_e(unit)} (seed {_e(base.get("seeds", "?"))}개) · '
                     f'기준 ±{p1.get("need_pct", 5):.0f}%</p><table class="o-tab"><tr><th>뺀 묶음</th><th class="num">컬럼</th>'
                     f'<th class="num">값 ({_e(unit)})</th><th class="num">변화</th><th>판정</th></tr>{rows}</table>')
    fails = v.get("failures") or []
    if fails:
        kinds = ", ".join(f"{k} {n}" for k, n in (v.get("failure_kinds") or {}).items())
        parts.append(f"<h4>실패 trial {len(fails)}개</h4><p class='o-sub'>{_e(kinds)}</p>")
    return "".join(parts) or '<p class="o-sub">아직 결과가 없습니다.</p>'


def z_search(state: dict[str, Any], live: bool) -> str:
    views = [v for v in state["views"] if "name" in v]
    if not views:
        return '<p class="o-empty">탐색 설정이 없습니다.</p>'
    order = {"run": 0, "wait": 1, "good": 2, "warn": 3, "none": 4, "new": 5, "dim": 6, "bad": 7}
    views.sort(key=lambda v: (order.get(v["outcome"]["cls"], 9), board.KIND_WORDS.get(v.get("kind"), ""), v["title"]))
    rows = []
    for v in views:
        if "target" not in v:
            rows.append(f'<tr><td colspan="5"><b>{_e(v["name"])}</b> <span class="o-err">{_e(v.get("error"))}</span></td></tr>')
            continue
        out = v["outcome"]
        share = min(1.0, (v.get("finished") or 0) / max(1, int(v.get("budget") or 1)))
        record = (v.get("record") or {}).get("mean")
        curve = oc.best_curve(v.get("curve") or [], record, (v.get("top") or {}).get("mean"), int(v.get("budget") or 150),
                              axis_labels=False, width=120, height=44)
        link = (f'<a href="/api/report?name={_e(v["report"])}" target="_blank" rel="noopener" class="o-live">보고서</a>'
                if v.get("report") else "")
        rows.append(f'<tr class="{"dim" if v.get("replaced_by") else ""}"><td><b>{_e(v["title"])}</b>'
                    f'<div class="o-sub">{_e(v["name"])} · {_e(v.get("label") or "")}</div></td>'
                    f'<td>{st(OUTCOME_DOT.get(out["cls"], ""), out["text"])}</td>'
                    f'<td><div class="o-pb"><i style="width:{100 * share:.1f}%"></i></div>'
                    f'<div class="o-sub">trial {v.get("finished", 0)} / {v.get("budget", 0)}</div></td>'
                    f'<td class="o-mini">{curve}</td><td class="act">{link}</td></tr>'
                    f'<tr class="o-more"><td colspan="5"><details class="o-fold" data-key="sd-{_e(v["name"])}">'
                    f"<summary>자세히</summary>{_study_detail(v)}</details></td></tr>")
    return ('<div class="o-scroll tall" data-scroll="search"><table class="o-tab o-search-t"><tr><th>탐색</th><th>결과</th>'
            '<th>진행</th><th>최고 기록 변화</th><th></th></tr>' + "".join(rows) + "</table></div>")


def search_screen(state: dict[str, Any], zones: dict[str, str], ledger: pd.DataFrame) -> str:
    from .lab import explore_html, first_html

    older = (f'<details class="o-fold" data-key="old-explore"><summary><b>설정별 효과</b> (대시보드 탐색 · 1단계 실험 파일 결과)</summary>'
             f"{explore_html(ledger)}</details>"
             f'<details class="o-fold" data-key="old-first"><summary><b>모델 선정 단계별 현황</b> (PatchTST 먼저: 대상별 판정)</summary>'
             f"{first_html(ledger)}</details>")
    return ('<p class="o-h1sub">극한 탐색별 결과 · "자세히"에 상위 trial · 교차검증 묶음별 값 · 실패 이유</p>'
            + card(f'극한 탐색 <span class="o-cnt">{sum(1 for v in state["views"] if "name" in v)}개 · 목록 안에서 스크롤</span>',
                   zone("search-list", zones["search-list"]),
                   sub="결과는 누적 기록의 지금 설정(seed 평균)과 비교 · 음수가 나아진 것 · 탐색 최고는 seed 1개 값이라 확정(seed 3개)이 결론")
            + card("이전 방식 탐색", older, sub="극한 탐색 전에 쓰던 조합 탐색의 집계 (보고서를 만들 때 계산)"))


# ----------------------------------------------------------------------------- 누적 기록

def z_records(state: dict[str, Any]) -> str:
    from ..hpo import request_label
    from ..launch import STATUS_NAMES

    now = state["now"]
    days = board.daily_hours(state["requests"], now, days=14)
    total = sum(d["search"] + d["confirm"] + d["cv"] + d["spread"] + d["ablation"] + d["compare"] + d["other"]
                for d in days)
    chart = card(f'날짜별 GPU 사용 시간 <span class="o-cnt">지난 14일 {total:.0f}시간 / {14 * 24}시간 ({total / (14 * 24) * 100:.0f}%)</span>',
                 f'<div class="o-fig">{oc.daily_stack(days, width=1128, height=190)}</div>',
                 sub="요청이 실행된 시간 (GPU 묶음 하나 기준, 24시간이 꽉 찬 날)",
                 right=legend([("o-k-search", "탐색"), ("o-k-confirm", "확정"), ("o-k-cv", "교차검증"),
                               ("o-k-spread", "설정 전파"), ("o-k-abl", "신호 빼기")]
                              + ([("o-k-cmp", "미래값 비교")] if any(d["compare"] for d in days) else [])
                              + [("o-k-none", "그 밖")]))
    reqs = sorted(state["requests"], key=lambda q: str(q.get("created") or ""), reverse=True)[:RECORD_LIMIT]
    rows = []
    for q in reqs:
        kind, _ = request_label(q)
        begin, end = board._t(q.get("started")), board._t(q.get("finished"))
        took = ""
        if begin and (end or q.get("status") == "running"):
            hours = ((end or now) - begin).total_seconds() / 3600
            took = f"{hours * 60:.0f}분" if hours < 1.5 else f"{hours:.1f}시간"
        status = q.get("status", "")
        cls = {"done": "good", "failed": "bad", "running": "run"}.get(status, "")
        word = "빠짐" if q.get("removed") else STATUS_NAMES.get(status, status)
        rows.append(f'<tr><td class="num">{_e(_hm(board._t(q.get("created")), now))}</td><td>{_e(kind)}</td>'
                    f'<td>{_e(_request_title(q, state))}<div class="o-sub">{_e(q.get("name"))}</div></td>'
                    f'<td>{st(cls, word)}</td><td class="num">{_e(_hm(begin, now) if begin else "-")}</td>'
                    f'<td class="num">{_e(took or "-")}</td><td class="num">{_e(q.get("gpus") or "")}</td>'
                    f'<td class="o-sub">{_e(q.get("error") or "")}</td></tr>')
    table = card(f'모든 요청 <span class="o-cnt">{len(state["requests"])}건{" · 최근 " + str(RECORD_LIMIT) + "건 표시" if len(state["requests"]) > RECORD_LIMIT else ""}</span>',
                 '<div class="o-scroll tall" data-scroll="records"><table class="o-tab"><tr><th class="num">요청</th><th>종류</th>'
                 '<th>내용</th><th>상태</th><th class="num">시작</th><th class="num">걸린 시간</th><th class="num">GPU</th><th>메모</th></tr>'
                 + "".join(rows) + "</table></div>",
                 sub='대기열에 들어간 모든 요청 (목록에서 지운 것 포함) · 학습 작업별 설정과 점수는 "Hyper Parameter" ⑦ 누적 기록')
    return chart + table


def records_screen(zones: dict[str, str]) -> str:
    return ('<p class="o-h1sub">언제 무엇을 얼마나 돌렸는지 (날짜별 GPU 사용 시간과 모든 요청)</p>'
            + zone("records", zones["records"]))


# ----------------------------------------------------------------------------- page parts

def zones(state: dict[str, Any], *, live: bool) -> dict[str, str]:
    """Every refreshable part of the screens (the lab server sends them at ``GET /api/ops``)."""

    report = latest_report(state)
    out = {
        "top-pill": running_pill(state),
        "progress-gantt": z_gantt(state), "progress-pairs": z_pairs(state), "progress-forecast": z_forecast(state),
        "progress-cv": z_cv(state), "progress-p1": z_p1(state), "progress-fcx": z_fcx(state),
        "progress-long": z_long(state), "progress-long-l1": z_long_l1(state), "progress-long-range": z_long_range(state),
        "progress-multiples": z_multiples(state),
        "decide-props": proposal_rows(report, state, live) if report else "",
        "decide-acts": proposal_actions(report, state) if report and live else "",
        "decide-chip": report_chip(state, report) if report else "",
        "decide-adopt": z_adopt(state, live), "decide-decided": z_decided(state, live), "decide-wait": z_wait(state),
        "decide-history": z_history(state), "decide-notes": z_notes(state),
        "launch-timeline": z_timeline(state), "launch-props": z_launch_props(state, live),
        "pick-cv": z_pick_cv(state, live), "pick-hpo": z_pick_hpo(state, live), "launch-queue": z_queue(state, live),
        "search-list": z_search(state, live), "records": z_records(state),
    }
    return out


def sections(state: dict[str, Any], *, live: bool, ledger: pd.DataFrame | None = None) -> dict[str, str]:
    """The five screens' contents (section id → html)."""

    z = zones(state, live=live)
    ledger = ledger if ledger is not None else state["ledger"]
    return {"ops-progress": progress_screen(state, z), "ops-decide": decide_screen(state, z, live),
            "ops-launch": launch_screen(state, z, live), "ops-search": search_screen(state, z, ledger),
            "ops-records": records_screen(z)}


def topbar_right(state: dict[str, Any], *, live: bool) -> str:
    return gpu_chips(state, live) + zone("top-pill", running_pill(state), "span")


def payload(state: dict[str, Any], *, live: bool) -> dict[str, Any]:
    """What ``GET /api/ops`` returns."""

    return {"zones": zones(state, live=live), "badges": badges(state), "settings": state["settings"],
            "now": state["now"].isoformat(timespec="seconds"), "error": state["error"]}


def empty_state(work_root: Path, error: str = "", now: datetime | None = None) -> dict[str, Any]:
    """A state with nothing in it (no server data): the screens say so instead of failing."""

    now = now or datetime.now()
    return {"now": now, "work_root": Path(work_root), "error": error, "rows": [], "plan": [], "requests": [], "log": [],
            "views": [], "spreads": [], "by_name": {}, "reports": board.load_reports(),
            "ctx": board.proposal_context([], [], []), "settings": {}, "ledger": pd.DataFrame(), "worker": False,
            "gpus": [g.strip() for g in os.environ.get("GPUS", "0,1,2,3").split(",") if g.strip()]}


OPS_CSS = """
.ops{--raised:color-mix(in srgb,var(--surface) 82%,var(--text) 6%)}
.o-h1sub{color:var(--muted);font-size:13px;margin:-6px 0 16px}
.o-card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px;margin:0 0 16px;min-width:0;
  scroll-margin-top:72px}
.o-chead{display:flex;align-items:flex-start;gap:10px;margin-bottom:10px}
.o-chead>div:first-child{min-width:0}
.o-chead .o-r{margin-left:auto;display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:flex-end}
h3.o-h{font-size:15px;margin:0;display:flex;align-items:center;gap:8px;flex-wrap:wrap;line-height:1.35}
.o-cnt{color:var(--muted);font-weight:500;font-size:12.5px}
.o-csub{color:var(--muted);font-size:12px;margin-top:3px;display:flex;flex-wrap:wrap;gap:4px 8px;align-items:center}
.o-sub{color:var(--muted);font-size:12px} .t2{color:var(--text2)} .o-err{color:var(--critical);font-weight:600}
.o-empty{color:var(--muted);font-size:13px;margin:4px 0}
.o-fig{margin-top:6px} .o-fig svg,.ops-chart{width:100%;height:auto;display:block}
.o-row3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.o-row3>div>.o-card{height:calc(100% - 16px)}
.o-two{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:16px;align-items:start}
.o-two.wide{grid-template-columns:minmax(0,1fr) 420px}
.o-split{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:18px;align-items:start}
.o-split2{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);gap:18px;margin-top:4px}
.o-lg{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px;color:var(--text2);align-items:center}
.o-lg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.o-k-search{background:var(--s1)} .o-k-confirm{background:var(--s2)} .o-k-cv{background:var(--s3)} .o-k-ref{background:var(--s4)}
.o-k-spread{background:var(--s5)} .o-k-abl{background:var(--s6)} .o-k-cmp{background:var(--s7)}
.o-lg i.o-k-searchl{background:color-mix(in srgb,var(--s1) 42%,transparent)}
.o-lg i.o-k-ghost{border:1.5px dashed var(--s1);background:transparent}
.o-lg i.o-k-need{background:color-mix(in srgb,var(--s1) 22%,transparent);border:1.2px solid var(--s1)}
.o-lg i.o-k-drop{background:color-mix(in srgb,var(--good) 22%,transparent);border:1.2px solid var(--good)}
.o-lg i.o-k-worse{background:color-mix(in srgb,var(--warning) 22%,transparent);border:1.2px solid var(--warning)}
.o-k-good{background:var(--good)} .o-k-warn{background:var(--warning)} .o-k-none{background:var(--muted)}
.o-lg i.o-k-text{display:none} .o-lg i.o-k-dash{border:1.5px dashed var(--muted);background:transparent} .o-lg i.o-k-cell{border:1.2px solid var(--axis);background:transparent}
.o-lg i.o-k-cell.o-k-dash{border-style:dashed} .o-lg i.o-k-now{width:2px;height:12px;background:var(--text)} .o-lg i.o-k-dot{border-radius:50%}
.o-st{display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:2px 9px;border-radius:999px;white-space:nowrap;
  font-weight:500;color:var(--text);background:color-mix(in srgb,var(--muted) 18%,transparent)}
.o-st i{width:8px;height:8px;border-radius:50%;background:var(--muted);flex:none}
.o-st.good{background:color-mix(in srgb,var(--good) 16%,transparent)} .o-st.good i{background:var(--good)}
.o-st.warn{background:color-mix(in srgb,var(--warning) 16%,transparent)} .o-st.warn i{background:var(--warning)}
.o-st.run{background:color-mix(in srgb,var(--s1) 16%,transparent)} .o-st.run i{background:var(--s1)}
.o-st.bad{background:color-mix(in srgb,var(--critical) 16%,transparent)} .o-st.bad i{background:var(--critical)}
.o-btn{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--axis);background:var(--raised,var(--surface));color:var(--text);
  border-radius:8px;padding:6px 13px;font:inherit;font-size:13px;font-weight:500;white-space:nowrap;cursor:pointer;line-height:1.3}
.o-btn:hover{border-color:var(--text2)} .o-btn:disabled{opacity:.45;cursor:not-allowed}
.o-btn.pri{background:var(--s1);border-color:var(--s1);color:#fff;font-weight:600}
.o-btn.sm{padding:3px 10px;font-size:12px} .o-btn.ghost{background:transparent}
.o-btn.armed{border-color:var(--critical);color:var(--critical);font-weight:600}
.o-ic{width:14px;height:14px;stroke:currentColor;fill:none;stroke-width:2;flex:none}
.o-acts{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:12px} .o-acts.top{margin:0 0 8px}
.o-acts.top .o-btn{margin-left:auto}
.o-prose{font-size:14px;line-height:1.7} .o-prose h4,.o-card h4{font-size:12.5px;color:var(--muted);font-weight:700;letter-spacing:.3px;margin:16px 0 6px}
.o-prose p{margin:0 0 8px} .o-prose ul,.o-prose ol{margin:0 0 8px;padding-left:20px} .o-prose li{margin:3px 0}
h4.o-ph{font-size:12.5px;color:var(--muted);font-weight:700;margin:18px 0 4px}
.o-prop{border:1px solid var(--line);border-radius:10px;padding:11px 14px;margin:8px 0;display:grid;grid-template-columns:26px 1fr auto;
  gap:3px 10px;align-items:start;cursor:pointer}
.o-prop.on{border-color:color-mix(in srgb,var(--s1) 60%,transparent);background:color-mix(in srgb,var(--s1) 7%,transparent)}
.o-prop.off{cursor:default} .o-prop.off .tt,.o-prop.off .why{color:var(--muted)}
.o-cb{width:18px;height:18px;margin:2px 0 0;accent-color:var(--s1)} span.o-cb.off{display:block;border:1.5px dashed var(--axis);border-radius:5px}
details.o-pline{display:block;padding:7px 14px;margin:6px 0;cursor:default}
details.o-pline>summary{display:grid;grid-template-columns:26px 1fr auto 12px;gap:3px 10px;align-items:center;list-style:none;cursor:pointer}
details.o-pline>summary::-webkit-details-marker{display:none}
details.o-pline>summary::after{content:"";width:6px;height:6px;border-right:1.5px solid var(--muted);border-bottom:1.5px solid var(--muted);
  transform:rotate(45deg);margin:-3px 0 0 2px} details.o-pline[open]>summary::after{transform:rotate(225deg);margin:3px 0 0 2px}
details.o-pline .tt{font-size:13.5px;font-weight:500} details.o-pline span.o-cb.off{width:16px;height:16px;margin:0}
details.o-pline .why{margin:6px 0 2px 36px;font-size:13px;line-height:1.6} .o-pnone{margin:8px 0 0}
.o-prop .tt{font-size:14px;font-weight:600} .o-prop .meta{text-align:right;font-size:12.5px;color:var(--text2);white-space:nowrap}
.o-prop .why{grid-column:2/4;font-size:13px;color:var(--text2);line-height:1.6} .o-names{color:var(--muted);font-size:12px;margin-top:3px}
textarea.o-memo{display:block;width:100%;border:1px solid var(--axis);border-radius:9px;padding:9px 12px;color:var(--text);font:inherit;
  font-size:13px;min-height:58px;background:var(--page);margin-top:10px;resize:vertical}
.o-tabs{display:flex;gap:2px;border-bottom:1px solid var(--line);margin:4px 0 10px;flex-wrap:wrap}
.o-tabs button{padding:7px 13px;font:inherit;font-size:13px;color:var(--text2);background:none;border:0;cursor:pointer}
.o-tabs button.on{color:var(--text);font-weight:600;box-shadow:inset 0 -2px 0 var(--s1)}
table.o-tab,table.o-diff{width:100%;border-collapse:collapse;background:transparent}
.o-tab th,.o-diff th{color:var(--muted);font-weight:500;font-size:12px;text-align:left;padding:0 10px 7px;border-bottom:1px solid var(--line);background:transparent}
.o-tab td,.o-diff td{padding:7px 10px;border-bottom:1px solid var(--line);font-size:13px;vertical-align:middle}
.o-tab td.num,.o-tab th.num,.o-diff td.num,.o-diff th.num{text-align:right;font-variant-numeric:tabular-nums}
.o-tab td.act{text-align:right;white-space:nowrap} .o-tab td.act .o-btn+.o-btn{margin-left:6px}
.o-tab tr.grp th{padding-top:12px;color:var(--text2);font-weight:600} .o-tab tr.dim td{opacity:.55}
.o-diff td{font-size:12.5px;padding:6px 10px} .o-diff td:first-child{color:var(--text2)} .o-diff td.new{font-weight:600}
.o-scroll{max-height:440px;overflow:auto;overscroll-behavior:contain} .o-scroll.tall{max-height:640px} .o-scroll.short{max-height:320px}
.o-scroll th{position:sticky;top:0;z-index:1;background:var(--surface)}
.o-search-t tr.o-more td{padding:0 10px 6px;border-bottom:1px solid var(--line)} .o-search-t tr:has(+tr.o-more) td{border-bottom:0}
.o-mini{width:130px} .o-mini svg{width:120px}
details.o-fold{background:transparent;border:0;padding:0;margin:4px 0}
details.o-fold>summary{font-weight:500;color:var(--text2);font-size:12.5px;cursor:pointer}
.o-card details.o-fold+details.o-fold{margin-top:8px}
details.o-skip{margin-top:8px} details.o-skip ul{margin:4px 0 0 18px;padding:0;font-size:12.5px;color:var(--text2)}
details.o-repfold{margin:0 0 4px} details.o-repfold>summary{font-size:13px} details.o-repfold[open]>summary{margin-bottom:6px}
details.o-qmore{margin:2px 0 10px} details.o-qmore>summary{padding:6px 2px} details.o-qmore[open]>summary{margin-bottom:8px}
.o-qi{border:1px solid var(--line);border-radius:10px;padding:11px 12px;margin-bottom:8px}
.o-qi.run{border-color:color-mix(in srgb,var(--s1) 45%,transparent)}
.o-qi .h{display:flex;align-items:center;gap:8px;flex-wrap:wrap} .o-qi .h b{font-size:13px}
.o-qi .w{display:flex;align-items:center;gap:4px 8px;flex-wrap:wrap;margin-top:3px}
.o-qi .w .r{margin-left:auto;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.o-qi .w .r:has(>details.o-log[open]){flex-basis:100%;margin-left:0;justify-content:flex-end}
.o-pb{height:6px;border-radius:999px;background:color-mix(in srgb,var(--s1) 20%,transparent);overflow:hidden;margin:8px 0 5px}
.o-pb i{display:block;height:100%;background:var(--s1)}
.o-warnbox{border:1px dashed color-mix(in srgb,var(--warning) 60%,transparent);background:color-mix(in srgb,var(--warning) 7%,transparent);
  border-radius:10px;padding:10px 12px;font-size:12.5px;color:var(--text2);margin-bottom:8px} .o-warnbox b{color:var(--text)}
.o-done{display:grid;grid-template-columns:76px 1fr auto;gap:8px;padding:6px 2px;border-bottom:1px solid var(--line);font-size:12.5px;align-items:center}
.o-done time{color:var(--muted);font-variant-numeric:tabular-nums} .o-done b{font-weight:500}
details.o-log{display:inline-block;background:none;border:0;padding:0;margin:0}
details.o-log>summary{list-style:none} details.o-log>summary::-webkit-details-marker{display:none}
details.o-log[open]{display:block;flex-basis:100%;order:9} details.o-log pre{max-height:260px;overflow:auto}
pre.o-code,textarea.o-code{font:12px/1.5 ui-monospace,Consolas,monospace;background:var(--page);border:1px solid var(--line);border-radius:8px;
  padding:8px 10px;color:var(--text);white-space:pre-wrap;margin:6px 0;width:100%}
.o-frow{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0}
ul.o-hist{list-style:none;margin:0;padding:0} .o-hist li{display:grid;grid-template-columns:46px 1fr;gap:10px;padding:8px 0;
  border-bottom:1px solid var(--line);font-size:13px;line-height:1.55} .o-hist li:last-child{border-bottom:0}
.o-hist time{color:var(--muted);font-variant-numeric:tabular-nums}
.o-wait{display:flex;flex-direction:column;align-items:flex-start;gap:3px;padding:10px 12px;border-radius:9px;border:1px solid var(--line);
  margin-bottom:8px;color:var(--text);text-decoration:none} .o-wait.on{border-color:color-mix(in srgb,var(--s1) 55%,transparent);box-shadow:inset 3px 0 0 var(--s1)}
.o-wait b{font-size:13px;line-height:1.45} .o-wait .o-st{margin-top:2px}
.o-smgrid{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:10px}
.o-lgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:8px}
.o-lg i.o-lline{width:18px;height:0;border-radius:0;border-top:2px solid var(--muted);background:transparent;vertical-align:3px}
.o-lg i.o-lm-sched{border-top-color:var(--axis)} .o-lg i.o-lm-off{border-top-color:var(--s1)}
.o-lg i.o-lm-ana{border-top-color:var(--s2)} .o-lg i.o-lm-gbm{border-top-color:var(--s3)}
.o-lg i.o-lm-tpl{border-top:2px dashed var(--text2)} .o-lg i.o-lm-ref{border-top-style:dashed}
.o-smcap{grid-column:1/-1;font-size:12px;color:var(--text2);font-weight:600;margin:6px 0 -2px;display:flex;gap:8px;align-items:center}
.o-smcap span{color:var(--muted);font-weight:400}
.o-sm{border:1px solid var(--line);border-radius:9px;padding:8px 8px 4px;min-width:0} .o-sm.dim{opacity:.55}
.o-sm b{display:block;font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.o-sm .s{display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--text2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.o-sm .s.em{color:var(--text);font-weight:600}
i.o-dot{width:7px;height:7px;border-radius:50%;flex:none;background:var(--muted);display:inline-block}
i.o-dot.good{background:var(--good)} i.o-dot.warn{background:var(--warning)} i.o-dot.run{background:var(--s1)} i.o-dot.bad{background:var(--critical)}
.o-gsel{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--text2)}
.o-gsel button{width:26px;height:24px;border-radius:6px;border:1px solid var(--axis);background:transparent;color:var(--text2);font:inherit;
  font-size:12px;font-weight:600;cursor:pointer} .o-gsel button.on{background:var(--s1);border-color:var(--s1);color:#fff}
.o-pill{display:inline-flex;align-items:center;gap:9px;border:1px solid var(--line);border-radius:999px;padding:4px 12px;font-size:12px;
  color:var(--text2);white-space:nowrap;max-width:100%;overflow:hidden}
.o-pill b{color:var(--text);font-weight:600;overflow:hidden;text-overflow:ellipsis} .o-pill .o-st{padding:0 8px}
.o-mb{width:64px;height:5px;border-radius:999px;background:color-mix(in srgb,var(--s1) 22%,transparent);overflow:hidden;flex:none}
.o-mb i{display:block;height:100%;background:var(--s1)}
#o-toast{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:60;display:flex;align-items:center;gap:12px;
  background:var(--text);color:var(--page);border-radius:10px;padding:10px 12px 10px 14px;font-size:13px;box-shadow:0 6px 24px rgba(0,0,0,.35);
  max-width:min(720px,calc(100vw - 32px))} #o-toast[hidden]{display:none}
#o-toast .ok{width:18px;height:18px;border-radius:50%;background:var(--good);color:#fff;display:grid;place-items:center;flex:none;font-size:11px}
#o-toast.err .ok{background:var(--critical)}
#o-toast button{font:inherit;font-weight:700;border:0;background:none;color:var(--s1);cursor:pointer;white-space:nowrap}
.ops-chart text{font-size:12px;fill:var(--text2)}
.ops-chart .o-t{fill:var(--text2);font-size:12px} .ops-chart .o-m{fill:var(--muted);font-size:11px}
.ops-chart .o-b{fill:var(--text);font-size:12px;font-weight:600} .ops-chart .o-in{fill:#fff;font-size:11px;font-weight:600}
.ops-chart .o-s9{font-size:9.5px} .ops-chart .o-s10{font-size:10.5px}
.ops-chart .o-halo{paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}
.ops-chart .o-grid{stroke:var(--grid)} .ops-chart .o-axis{stroke:var(--axis)} .ops-chart .o-ref100{stroke:var(--axis);stroke-width:1.3}
.ops-chart .o-search{fill:var(--s1)} .ops-chart .o-confirm{fill:var(--s2)} .ops-chart .o-cv{fill:var(--s3)}
.ops-chart .o-searchl{fill:color-mix(in srgb,var(--s1) 42%,transparent)}
.ops-chart .o-ref{fill:var(--s4)} .ops-chart .o-other{fill:var(--muted)} .ops-chart .o-past{opacity:.55}
.ops-chart .o-spread{fill:var(--s5)} .ops-chart .o-abl{fill:var(--s6)} .ops-chart .o-cmp{fill:var(--s7)}
.ops-chart .o-worse{fill:color-mix(in srgb,var(--warning) 22%,transparent);stroke:var(--warning);stroke-width:1.2}
.ops-chart .o-need{fill:color-mix(in srgb,var(--s1) 22%,transparent);stroke:var(--s1);stroke-width:1.2}
.ops-chart .o-drop{fill:color-mix(in srgb,var(--good) 22%,transparent);stroke:var(--good);stroke-width:1.2}
.ops-chart .o-plan{stroke-width:1.2;stroke-dasharray:3 2}
.ops-chart .o-search-o{fill:color-mix(in srgb,var(--s1) 16%,transparent);stroke:var(--s1)}
.ops-chart .o-confirm-o{fill:color-mix(in srgb,var(--s2) 16%,transparent);stroke:var(--s2)}
.ops-chart .o-cv-o{fill:color-mix(in srgb,var(--s3) 16%,transparent);stroke:var(--s3)}
.ops-chart .o-ref-o{fill:color-mix(in srgb,var(--s4) 16%,transparent);stroke:var(--s4)}
.ops-chart .o-other-o{fill:color-mix(in srgb,var(--muted) 16%,transparent);stroke:var(--muted)}
.ops-chart .o-spread-o{fill:color-mix(in srgb,var(--s5) 16%,transparent);stroke:var(--s5)}
.ops-chart .o-abl-o{fill:color-mix(in srgb,var(--s6) 16%,transparent);stroke:var(--s6)}
.ops-chart .o-cmp-o{fill:color-mix(in srgb,var(--s7) 16%,transparent);stroke:var(--s7)}
.ops-chart .o-ghost{fill:none;stroke-dasharray:4 3}
.ops-chart .o-faded{opacity:.35} .ops-chart .o-now{stroke:var(--text);stroke-width:1.5} .ops-chart .o-warnfill{fill:var(--warning)}
.ops-chart .o-curve{fill:none;stroke:var(--s1);stroke-width:1.6} .ops-chart .o-dot2{fill:var(--s2);stroke:var(--surface);stroke-width:1.2}
.ops-chart .o-none{fill:var(--muted)} .ops-chart .o-zero{stroke:var(--text2)}
.ops-chart .o-line{fill:none;stroke:var(--s1);stroke-width:2} .ops-chart .o-dash{stroke-dasharray:4 3}
.ops-chart .o-lm{fill:none;stroke:var(--muted);stroke-width:2} .ops-chart .o-lmpt{fill:var(--muted);stroke:var(--surface);stroke-width:1.5}
.ops-chart .o-lm.o-lm-off{stroke:var(--s1)} .ops-chart .o-lmpt.o-lm-off{fill:var(--s1)}
.ops-chart .o-lm.o-lm-ana{stroke:var(--s2)} .ops-chart .o-lmpt.o-lm-ana{fill:var(--s2)}
.ops-chart .o-lm.o-lm-gbm{stroke:var(--s3)} .ops-chart .o-lmpt.o-lm-gbm{fill:var(--s3)}
.ops-chart .o-lm.o-lm-tpl{stroke:var(--text2);stroke-dasharray:4 3} .ops-chart .o-lmpt.o-lm-tpl{fill:var(--text2)}
.ops-chart .o-lm.o-lm-ref{stroke-dasharray:4 3} .ops-chart .o-lmpt.o-lmover{fill:var(--surface);stroke-width:1.6}
.ops-chart .o-lmpt.o-lmover.o-lm-keep{stroke:var(--muted)} .ops-chart .o-lmpt.o-lmover.o-lm-off{stroke:var(--s1)}
.ops-chart .o-lmpt.o-lmover.o-lm-ana{stroke:var(--s2)} .ops-chart .o-lmpt.o-lmover.o-lm-gbm{stroke:var(--s3)}
.ops-chart .o-lmpt.o-lmover.o-lm-tpl{stroke:var(--text2)}
.ops-chart .o-hollow{fill:var(--surface);stroke:var(--s1);stroke-width:1.5} .ops-chart .o-pt{fill:var(--s1);stroke:var(--surface);stroke-width:1.5}
.ops-chart .o-goodfill{fill:var(--good)} .ops-chart .o-nonefill{fill:var(--muted)}
.ops-chart .o-cell{fill:none;stroke:var(--axis);stroke-width:1.2} .ops-chart .o-dashed{stroke-dasharray:3 2}
.ops-chart .o-stem{stroke:var(--axis);stroke-width:2}
.o-sm .ops-chart .o-halo{stroke:var(--surface)}
html.o-offline .o-live{display:none!important}
@media (max-width:1100px){.o-row3{grid-template-columns:1fr} .o-two,.o-two.wide,.o-split,.o-split2{grid-template-columns:1fr}
  .o-smgrid{grid-template-columns:repeat(4,minmax(0,1fr))} .o-lgrid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:640px){.o-smgrid{grid-template-columns:repeat(2,minmax(0,1fr))} .o-card{padding:12px}
  .o-prop{grid-template-columns:24px 1fr} .o-prop .meta{grid-column:2;text-align:left} .o-prop .why{grid-column:2}}
"""

OPS_JS = r"""
(function(){
const R=document.documentElement;
if(!/^https?:$/.test(location.protocol)){R.classList.add('o-offline');return;}
const HDR={'X-Requested-With':'ald-lab'};
const getJ=p=>fetch(p,{headers:HDR}).then(r=>{if(!r.ok)throw new Error(r.status);return r.json();});
const post=(p,b)=>fetch(p,{method:'POST',headers:Object.assign({'Content-Type':'application/json'},HDR),body:JSON.stringify(b||{})})
  .then(r=>r.json()).catch(e=>({error:String(e)}));
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const CHECK={},MEMO={};let HOLD=0,BUSY=false,AGAIN=false,built=null;
function hours(m){if(m<90)return '약 '+Math.max(1,Math.round(m))+'분';return m>=600?'약 '+Math.round(m/60)+'시간':'약 '+(m/60).toFixed(1)+'시간';}
// ---- zones: swap what changed, keep checks, folds, scroll and memo text
function keepMemos(){document.querySelectorAll('textarea[data-memo]').forEach(t=>{MEMO[t.dataset.memo]=t.value;});}
function swap(z){if(Date.now()<HOLD)return;keepMemos();
  document.querySelectorAll('[data-zone]').forEach(el=>{const html=z[el.dataset.zone];if(html==null||el._html===html)return;
    const a=document.activeElement;if(a&&el.contains(a)&&a.matches('textarea,input[type=text]'))return;
    const open=new Set([...el.querySelectorAll('details[data-key][open]')].map(d=>d.dataset.key));
    const sc={};el.querySelectorAll('[data-scroll]').forEach(s=>{sc[s.dataset.scroll]=[s.scrollTop,s.scrollLeft];});
    el.innerHTML=html;el._html=html;
    el.querySelectorAll('details[data-key]').forEach(d=>{if(open.has(d.dataset.key)){d.open=true;if(d.dataset.log)loadLog(d);}});
    el.querySelectorAll('[data-scroll]').forEach(s=>{const v=sc[s.dataset.scroll];if(v){s.scrollTop=v[0];s.scrollLeft=v[1];}});});
  document.querySelectorAll('textarea[data-memo]').forEach(t=>{if(MEMO[t.dataset.memo]&&!t.value)t.value=MEMO[t.dataset.memo];});
  checks();}
function badges(b){Object.entries(b||{}).forEach(([k,v])=>document.querySelectorAll('[data-badge="'+k+'"]').forEach(x=>{
  x.textContent=v.n;x.hidden=!v.n;x.classList.toggle('hot',!!v.hot);}));}
function refresh(){if(BUSY){AGAIN=true;return;}BUSY=true;
  getJ('/api/ops').then(d=>{swap(d.zones||{});badges(d.badges);}).catch(()=>{})
  .finally(()=>{BUSY=false;if(AGAIN){AGAIN=false;setTimeout(refresh,0);}});}
refresh();setInterval(refresh,10000);
// ---- proposals: one check state per proposal across both screens, the schedule preview and the button sum
function props(){const out={};document.querySelectorAll('input[data-prop]').forEach(i=>{const k=i.dataset.prop;if(k in out)return;
  let sh={};try{sh=i.dataset.shared?JSON.parse(i.dataset.shared):{};}catch(e){sh={};}
  out[k]={on:(k in CHECK)?CHECK[k]:i.checked,rep:i.dataset.report,req:+i.dataset.requests||0,min:i.dataset.minutes===''?null:+i.dataset.minutes,sh:sh};});return out;}
function checks(){const s=props();
  document.querySelectorAll('input[data-prop]').forEach(i=>{const v=s[i.dataset.prop];i.checked=v.on;
    const box=i.closest('.o-prop');if(box)box.classList.toggle('on',v.on);});
  document.querySelectorAll('svg [data-prop]').forEach(g=>{const v=s[g.dataset.prop];g.style.display=v&&v.on?'':'none';});
  document.querySelectorAll('[data-sum]').forEach(el=>{let n=0,req=0,min=0,unk=false;const seen={};
    Object.values(s).forEach(v=>{if(v.rep===el.dataset.sum&&v.on){n++;req+=v.req;if(v.min==null)unk=true;else min+=v.min;
      Object.entries(v.sh).forEach(([k,m])=>{if(seen[k]){req--;if(m!=null)min-=m;}seen[k]=1;});}});
    el.textContent=n?n+'건 · 요청 '+req+'건 · '+(unk?'시간 일부 모름':hours(min)):'체크한 제안 없음';
    const b=el.closest('button');if(b)b.disabled=!n;});}
document.addEventListener('change',ev=>{const i=ev.target.closest&&ev.target.closest('input[data-prop]');if(!i)return;
  CHECK[i.dataset.prop]=i.checked;checks();});
// ---- toast with 되돌리기 for 10 s
let TT=null;
function toast(text,undo,bad){const box=document.getElementById('o-toast');if(!box)return;clearInterval(TT);
  box.className=bad?'err':'';box.innerHTML='<span class="ok">'+(bad?'!':'✓')+'</span><span>'+esc(text)+'</span>'
    +(undo?'<button type="button">되돌리기 <b>10</b></button>':'');box.hidden=false;
  let left=undo?10:(bad?8:4);const b=box.querySelector('button');
  TT=setInterval(()=>{left--;if(b)b.querySelector('b').textContent=left;if(left<=0){clearInterval(TT);box.hidden=true;}},1000);
  if(b)b.onclick=()=>{clearInterval(TT);b.disabled=true;undoIt(undo).then(t=>{box.innerHTML='<span class="ok">✓</span><span>'+esc(t)+'</span>';
    setTimeout(()=>{box.hidden=true;},3500);refresh();});};
  refresh();}
window.opsToast=toast;
function undoIt(u){const calls=[];
  if(u.ids&&u.ids.length)calls.push(post('/api/undo',{ids:u.ids}));
  if(u.withdraw)calls.push(post('/api/decide',{kind:'withdraw',target:u.withdraw}));
  if(u.priorities)calls.push(post('/api/queue/priorities',{priorities:u.priorities}));
  if(u.restore)calls.push(post('/api/queue/restore',{ids:u.restore}));
  return Promise.all(calls).then(rs=>{const late=rs.reduce((n,r)=>n+((r&&r.late)||[]).length,0);
    const err=rs.find(r=>r&&r.error);return err?'되돌리지 못했습니다: '+err.error:(late?'되돌렸습니다 (이미 시작한 '+late+'건은 그대로)':'되돌렸습니다');});}
function done(r,text,undo){if(!r||r.error){toast('하지 못했습니다: '+((r&&r.error)||'응답 없음'),null,true);return;}
  toast(text,undo);}
// what a batch left out, with the first reasons (the report card keeps the full list)
function skipText(r,unit){const s=(r&&r.skipped)||[];if(!s.length)return '';
  return ' · 건너뜀 '+s.length+unit+' ('+s.slice(0,2).join(' / ')+(s.length>2?' 외':'')+')';}
// ---- GPU chips (one setting for every new request, kept on the server)
function gpuSet(){return [...document.querySelectorAll('#ops-gpus [data-gpu].on')].map(b=>b.dataset.gpu);}
window.opsGpus=()=>gpuSet().join(',')||'auto';
// ---- two clicks only for what cannot be undone (stopping a running request)
function arm(b,fn){if(b.classList.contains('armed')){b.classList.remove('armed');HOLD=0;fn();return;}
  const html=b.innerHTML;b.classList.add('armed');b.textContent=b.dataset.arm||'한 번 더 누르면 실행';HOLD=Date.now()+5000;
  setTimeout(()=>{if(b.classList.contains('armed')){b.classList.remove('armed');b.innerHTML=html;}},5000);}
function memo(key){const t=document.querySelector('textarea[data-memo="'+key+'"]');return t?t.value.trim():'';}
function clearMemo(key){document.querySelectorAll('textarea[data-memo="'+key+'"]').forEach(t=>{t.value='';});delete MEMO[key];}
const WORD={adopt:'채택했습니다',hold:'보류했습니다 (지금 설정 유지)',recheck:'다시 확인을 넣었습니다'};
document.addEventListener('click',ev=>{
  const g=ev.target.closest&&ev.target.closest('#ops-gpus [data-gpu]');
  if(g){g.classList.toggle('on');const s=gpuSet();if(!s.length){g.classList.add('on');toast('GPU를 하나 이상 고르세요',null,true);return;}
    post('/api/settings',{gpus:s.join(',')}).then(r=>done(r,'새 실험은 GPU '+s.join(' · ')+'에서 돕니다'));return;}
  const tab=ev.target.closest&&ev.target.closest('.o-tabs [data-pick]');
  if(tab){const set=tab.closest('.o-tabs');set.querySelectorAll('[data-pick]').forEach(x=>x.classList.toggle('on',x===tab));
    document.querySelectorAll('[data-paneset="'+set.dataset.tabs+'"]').forEach(p=>{p.hidden=p.dataset.pane!==tab.dataset.pick;});return;}
  const b=ev.target.closest&&ev.target.closest('button[data-act]');if(!b||b.disabled)return;
  const a=b.dataset.act;
  if(a==='props'){const rep=b.dataset.report,s=props();
    const ids=b.dataset.confirm?[]:Object.entries(s).filter(([k,v])=>v.rep===rep&&v.on).map(([k])=>k.slice(rep.length+1));
    b.disabled=true;post('/api/proposals/queue',{report:rep,ids:ids,memo:memo('report:'+rep),undo:true}).then(r=>{b.disabled=false;
      if(r&&!r.error)clearMemo('report:'+rep);
      const n=(r&&r.ids||[]).length,skip=skipText(r,'건');
      done(r,n?'제안 '+r.done.length+'건을 넣었습니다 · 요청 '+n+'건'+skip:'확인했다고 남겼습니다'+skip,{ids:(r&&r.ids)||[],withdraw:'report:'+rep});});}
  else if(a==='note'){const t=memo(b.dataset.target);if(!t){toast('의견 칸에 글을 먼저 적어 주세요',null,true);return;}
    post('/api/note',{target:b.dataset.target,text:t}).then(r=>{if(r&&!r.error)clearMemo(b.dataset.target);done(r,'의견을 남겼습니다. 다음 보고와 제안에 반영됩니다');});}
  else if(a==='decide'){const k=b.dataset.kind,t=b.dataset.target;b.disabled=true;
    post('/api/decide',{kind:k,target:t,text:memo('study:'+t),undo:true}).then(r=>{b.disabled=false;if(r&&!r.error)clearMemo('study:'+t);
      done(r,WORD[k]+((r&&r.ids&&r.ids.length)?' · 요청 '+r.ids.length+'건':''),{ids:(r&&r.ids)||[],withdraw:t});});}
  else if(a==='cv'){b.disabled=true;post('/api/hpo/cvcheck',{name:b.dataset.name,undo:true}).then(r=>done(r,'교차검증 확인을 넣었습니다 · 요청 '+((r&&r.ids)||[]).length+'건',{ids:(r&&r.ids)||[]}));}
  else if(a==='cv-all'){b.disabled=true;post('/api/hpo/cvcheck_all',{undo:true}).then(r=>done(r,'교차검증 확인 '+((r&&r.studies)||[]).length+'개를 넣었습니다 · 요청 '
      +((r&&r.ids)||[]).length+'건'+skipText(r,'개'),{ids:(r&&r.ids)||[]}));}
  else if(a==='study'){b.disabled=true;post('/api/hpo/submit',{names:[b.dataset.name],undo:true,report:false}).then(r=>done(r,b.dataset.name+' 탐색을 넣었습니다',{ids:(r&&r.ids)||[]}));}
  else if(a==='top'){b.disabled=true;post('/api/hpo/top',{name:b.dataset.name,k:5,seeds:'42,43,44',undo:true}).then(r=>done(r,'상위 5개 확정을 넣었습니다 · 요청 '+((r&&r.ids)||[]).length+'건',{ids:(r&&r.ids)||[]}));}
  else if(a==='front'){post('/api/queue/front',{ids:b.dataset.ids.split(',')}).then(r=>done(r,'다음 차례로 옮겼습니다',{priorities:(r&&r.previous)||{}}));}
  else if(a==='remove'){post('/api/queue/remove',{ids:b.dataset.ids.split(',')}).then(r=>done(r,'대기열에서 뺐습니다 · '+((r&&r.ids)||[]).length+'건',{restore:(r&&r.ids)||[]}));}
  else if(a==='stop'){arm(b,()=>{b.disabled=true;post('/api/cancel',{id:b.dataset.id}).then(r=>done(r,'중지했습니다'));});}
});
// ---- logs open on demand
function loadLog(d){fetch('/api/log?id='+encodeURIComponent(d.dataset.log),{headers:HDR}).then(r=>r.text()).then(t=>{
  const p=d.querySelector('pre');if(p)p.textContent=t||'(아직 없음)';}).catch(()=>{});}
document.addEventListener('toggle',ev=>{const d=ev.target;if(d.matches&&d.matches('details[data-log]')&&d.open)loadLog(d);},true);
// ---- a bar when the report was rebuilt (the top bar's crumb is set by the page's show())
function watchBuild(){getJ('/api/status').then(s=>{if(built===null){built=s.built_at;return;}
  if(s.built_at>built&&!document.getElementById('newbar')){const bar=document.createElement('div');bar.id='newbar';bar.className='newbar';
    bar.innerHTML='새 결과가 반영됐습니다 <button type="button">새로고침</button>';bar.querySelector('button').onclick=()=>location.reload();
    (document.querySelector('.content')||document.body).prepend(bar);}}).catch(()=>{});}
watchBuild();setInterval(watchBuild,20000);
})();
"""
