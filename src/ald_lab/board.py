"""운영 보드: what the 실험 운영 screens show and keep.

The report's operation screens (:mod:`ald_lab.report.ops`) read everything through here:

- the page-wide setting for new requests (``work/lab/settings.json``: which GPUs),
- decisions and memos made on the page (``work/lab/decisions.jsonl``): adoptions, holds, re-checks, confirmed
  experiment-end reports and notes; the lab server returns them at ``GET /api/decisions`` so the next report
  starts from them,
- the experiment-end reports with their proposals (``configs/plan/reports/*.yaml``): each proposal knows how to
  queue itself and whether it already is,
- one outcome per study (확정, 판단 불가, 개선 없음, …), each study's schedule from the queue requests, the 0.5 s
  pair estimate per signal, the cross-validation grid and the forecasting progress line.

Aggregates only; nothing here trains or imports torch.
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .paths import PROJECT_ROOT

REPORTS_DIR = PROJECT_ROOT / "configs" / "plan" / "reports"
PAST_DECISIONS = PROJECT_ROOT / "configs" / "plan" / "decisions.yaml"
PROGRESS_FILE = PROJECT_ROOT / "configs" / "plan" / "progress.yaml"
DECISIONS = {"adopt": "채택", "hold": "보류", "recheck": "다시 확인", "report": "보고 확인", "note": "의견",
             "withdraw": "되돌림"}
STUDY_DECISIONS = ("adopt", "hold", "recheck")
ACTIONS = ("cv_check", "studies", "experiments", "top", "spread", "ablation", "pairs", "fcx")
CV_REQUESTS = 10  # one study's check: 5 folds × (current, best); a 설정 전파 target the same
P1_JOBS = 20  # one study's P1: about 10 input sets × 2 seeds (the exact count is known when it is queued)
CV_SEEDS = 3  # a check's request trains seeds 42 · 43 · 44 side by side (hpo.cv_check_docs)
GPU_TEXT = re.compile(r"^(cpu|auto|\d+(,\d+)*)$")
SHORT_NAMES = {"MFCMon_NH3": "NH3", "MFCMon_DCS": "DCS", "ValveAct_29": "밸브 29", "MFCMon_P.POS": "P.POS",
               "MFCMon_L.POS": "L.POS", "APCValveMon": "APC", "VG11": "VG11", "AUXMon_R.PWR": "R.PWR",
               "TempAct_C": "온도 C"}
KIND_WORDS = {"cycle": "사이클 전용", "full05": "공정 전체", "full1": "1초", "forecast": "미래값"}
KIND_GROUPS = (("cycle", "가상 센서 · 0.5초 사이클 전용", "사이클 안 MAE"),
               ("full05", "가상 센서 · 0.5초 공정 전체", "사이클 밖 MAE"),
               ("full1", "가상 센서 · 1초", "검증 MAE"),
               ("forecast", "미래값 예측", "검증 MAE"))
ROLES = {"극한 탐색": "search", "상위 5개 확정": "confirm", "교차검증 확인": "cv", "재현 확인": "refcheck",
         "전파 확인": "spread", "신호 묶음 빼기": "ablation", "0.5초 비교": "compare", "미래 step 계획": "compare",
         "1초 기준": "compare"}
FCX_SHOWN = ("05", "05bin", "05cyc", "plan")  # the ways of a forecast comparison, each against its 1 s reference
FCX_RUN_OF = {"05bin": "05"}  # a way scored from another way's runs (0.5초 원본 on the 1 s values)


# ----------------------------------------------------------------------------- files under work/lab/

def lab_dir(work_root: Path) -> Path:
    return Path(work_root) / "lab"


def _now() -> datetime:
    return datetime.now().astimezone()


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def check_gpus(text: Any) -> str:
    value = str(text or "").replace(" ", "")
    if not GPU_TEXT.match(value):
        raise ValueError(f"GPU 설정을 읽지 못했습니다: {text}")
    return value


def read_settings(work_root: Path) -> dict[str, Any]:
    path = lab_dir(work_root) / "settings.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except ValueError:
        return {}


def write_settings(work_root: Path, **fields: Any) -> dict[str, Any]:
    """Change the page-wide settings (``gpus``: the GPUs every new request uses)."""

    doc = read_settings(work_root)
    if "gpus" in fields:
        doc["gpus"] = check_gpus(fields["gpus"])
    doc["updated"] = _now().isoformat(timespec="seconds")
    _write_json(lab_dir(work_root) / "settings.json", doc)
    return doc


def add_decision(work_root: Path, kind: str, target: str, *, text: str = "", **extra: Any) -> dict[str, Any]:
    """Keep one decision or note made on the page (appended; the latest per study counts)."""

    if kind not in DECISIONS:
        raise ValueError(f"알 수 없는 결정입니다: {kind}")
    text = str(text or "").strip()[:4000]
    if kind == "note" and not text:
        raise ValueError("남길 의견을 적어 주세요")
    entry = {"time": _now().isoformat(timespec="seconds"), "kind": kind, "target": str(target or "")[:160], "text": text}
    entry.update({k: v for k, v in extra.items() if v not in (None, "", [], {})})
    path = lab_dir(work_root) / "decisions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    return entry


def decision_log(work_root: Path) -> list[dict[str, Any]]:
    """Every decision and note, oldest first (a damaged line is skipped)."""

    path = lab_dir(work_root) / "decisions.jsonl"
    out = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                doc = json.loads(line)
            except ValueError:
                continue
            if isinstance(doc, dict) and doc.get("kind") in DECISIONS:
                out.append(doc)
    return out


def live_entries(log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The log without what was taken back: a ``withdraw`` (되돌리기 right after a decision or a confirmed report)
    removes the latest decision or report entry on its target, and the withdraw itself is not listed."""

    gone: set[int] = set()
    stacks: dict[str, list[int]] = {}
    for i, entry in enumerate(log):
        target = str(entry.get("target") or "")
        if entry["kind"] in STUDY_DECISIONS or entry["kind"] == "report":
            stacks.setdefault(target, []).append(i)
        elif entry["kind"] == "withdraw":
            gone.add(i)
            if stacks.get(target):
                gone.add(stacks[target].pop())
    return [e for i, e in enumerate(log) if i not in gone]


def current_decisions(log: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The latest adoption, hold or re-check per study (taken-back ones skipped)."""

    return {e["target"]: e for e in live_entries(log) if e["kind"] in STUDY_DECISIONS}


def confirmed_reports(log: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Experiment-end reports confirmed on the page (제안대로 넣기 or 읽었음): report id → the entry."""

    return {str(e["target"])[len("report:"):]: e for e in live_entries(log)
            if e["kind"] == "report" and str(e.get("target") or "").startswith("report:")}


def notes(log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Notes left on the page and the memos that came with decisions, newest first."""

    return [e for e in reversed(live_entries(log)) if e.get("text")]


def past_decisions(path: Path | None = None) -> list[dict[str, Any]]:
    """Decisions made in conversation before the page could keep them (``configs/plan/decisions.yaml``)."""

    path = path or PAST_DECISIONS
    try:
        items = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else []
    except yaml.YAMLError:
        return []
    return [{"date": str(i.get("date")), "text": str(i.get("text"))} for i in items or [] if isinstance(i, dict)]


# ----------------------------------------------------------------------------- experiment-end reports

def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def load_report(path: Path) -> dict[str, Any]:
    """One experiment-end report. Problems are listed on the report instead of stopping the page."""

    problems: list[str] = []
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return {"id": path.stem, "date": "", "title": path.stem, "sections": [], "proposals": [], "opinions": {},
                "problems": [f"파일을 읽지 못했습니다: {exc}"]}
    if not isinstance(doc, dict):
        doc, problems = {}, ["보고서 형식이 아닙니다"]
    proposals = []
    for i, p in enumerate(_as_list(doc.get("proposals"))):
        if not isinstance(p, dict) or not p.get("title"):
            problems.append(f"제안 {i + 1}: 제목이 없습니다")
            continue
        action = p.get("action") or {}
        if action and action.get("kind") not in ACTIONS:
            problems.append(f"제안 {p['title']}: 알 수 없는 실행 방식 {action.get('kind')}")
            action = {}
        proposals.append({"id": str(p.get("id") or f"p{i + 1}"), "title": str(p["title"]), "why": str(p.get("why") or ""),
                          "short": str(p.get("short") or p["title"]), "action": action, "after": p.get("after"),
                          "hours": p.get("hours"), "status": p.get("status"), "checked": bool(p.get("checked", True))})
    sections = []
    for sec in _as_list(doc.get("sections")):
        if isinstance(sec, dict):
            sections.append({"heading": str(sec.get("heading") or ""), "text": _as_list(sec.get("text")),
                             "bullets": _as_list(sec.get("bullets")), "chart": sec.get("chart")})
    opinions = {str(k): _as_list(v) for k, v in (doc.get("opinions") or {}).items()}
    return {"id": str(doc.get("id") or path.stem), "date": str(doc.get("date") or ""), "title": str(doc.get("title") or path.stem),
            "scope": str(doc.get("scope") or ""), "author": str(doc.get("author") or ""), "sections": sections,
            "proposals": proposals, "opinions": opinions, "problems": problems, "file": path.name}


def load_reports(folder: Path | None = None) -> list[dict[str, Any]]:
    """Every report, newest first (file names start with the date)."""

    folder = folder or REPORTS_DIR
    files = sorted(folder.glob("*.yaml"), reverse=True) if folder.is_dir() else []
    return [load_report(p) for p in files]


# ----------------------------------------------------------------------------- studies: names and outcomes

def short_target(target: str) -> str:
    if target in SHORT_NAMES:
        return SHORT_NAMES[target]
    for prefix, word in (("TempAct_", "온도 "), ("ValveAct_", "밸브 ")):
        if target.startswith(prefix):
            return word + target[len(prefix):]
    for prefix in ("MFCMon_", "AUXMon_"):
        if target.startswith(prefix):
            return target[len(prefix):]
    return target


def study_kind(row: dict[str, Any]) -> str:
    if row.get("task") == "forecast":
        return "forecast"
    base = str(row.get("base") or "")
    if "cycleonly" in base:
        return "cycle"
    return "full05" if "res05" in base else "full1"


def _t(value: Any) -> datetime | None:
    """A naive local time from an ISO string (aware or not) or a datetime."""

    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    return value.astimezone().replace(tzinfo=None) if value.tzinfo else value


def study_requests(requests: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Per study its queue requests (search, confirmation, check, reproduction), skipping ones taken back."""

    from .hpo import request_label

    out: dict[str, list[dict[str, Any]]] = {}
    for q in requests:
        if q.get("undone"):
            continue
        kind, study = request_label(q)
        if study and kind in ROLES:
            out.setdefault(study, []).append({**q, "role": ROLES[kind]})
    return out


def superseded(rows: list[dict[str, Any]], requests: list[dict[str, Any]]) -> dict[str, str]:
    """Studies replaced by a later search of the same target, base and objective (e.g. ``x1r_`` re-searches):
    old name → new name. Only a study that has been queued replaces another; a study that ran without a queue request
    (before the queue kept them, or from the terminal) counts as the earlier one."""

    by_study = study_requests(requests)
    first: dict[str, datetime] = {}
    for name, items in by_study.items():
        times = [t for t in (_t(q.get("created")) for q in items if q["role"] == "search") if t]
        if times:
            first[name] = min(times)
    groups: dict[tuple[str, ...], list[str]] = {}
    for row in rows:
        if "target" in row:
            groups.setdefault((row["target"], str(row.get("base")), str(row.get("objective")), str(row.get("model"))),
                              []).append(row["name"])
    ran = {row["name"] for row in rows if row.get("finished") or row.get("state") in ("done", "partial")}
    out = {}
    for names in groups.values():
        started = sorted((first[n], n) for n in names if n in first)
        if not started:
            continue
        newest = started[-1][1]
        older = [n for _, n in started[:-1]] + [n for n in names if n not in first and n in ran]  # no request: earlier
        out.update({n: newest for n in older})
    return out


def study_title(row: dict[str, Any], replaces: bool = False) -> str:
    return f"{short_target(row.get('target', ''))} {KIND_WORDS[study_kind(row)]}" + (" (다시)" if replaces else "")


def _pct(new: Any, old: Any) -> float | None:
    try:
        new, old = float(new), float(old)
    except (TypeError, ValueError):
        return None
    return (new / old - 1) * 100 if old and math.isfinite(new) and math.isfinite(old) else None


def cv_summary(row: dict[str, Any]) -> dict[str, Any] | None:
    """Folds finished, folds where the new setting wins and the mean change, once all 5 folds are in."""

    folds = [f for f in (row.get("cv") or {}).get("folds") or [] if f.get("change_pct") is not None]
    if not folds:
        return None
    wins = sum(1 for f in folds if f["change_pct"] < 0)
    mean = float(np.mean([f["change_pct"] for f in folds]))
    return {"done": len(folds), "wins": wins, "mean": mean, "adopt": len(folds) >= 5 and wins >= 4 and mean < 0}


def outcome(row: dict[str, Any], *, decision: dict[str, Any] | None = None, replaced_by: str | None = None) -> dict[str, Any]:
    """One label per study for the charts: ``cls`` (good · warn · none · run · wait · new · dim · bad), ``text``
    and, where ``text`` is long, ``short`` for narrow places (the small multiples).

    The order of evidence: a decision made on the page, then cross-validation, then the top-5 confirmation (seed
    mean), then the automatic confirmation decision (the best trial against the record and its seed spread). An
    adopted study shows the cross-validation mean, the number it was adopted on (the validation-run confirmation
    only when there is no check)."""

    if "target" not in row:
        return {"cls": "bad", "text": "설정 파일 오류", "change": None}
    record = (row.get("record") or {}).get("mean")
    change = _pct((row.get("top") or {}).get("mean"), record)
    state = row.get("state")
    if replaced_by:
        return {"cls": "dim", "text": "다시 탐색으로 바뀜", "change": change}
    cv = cv_summary(row)
    if decision and decision.get("kind") == "adopt":
        if cv and cv["done"] >= 5:
            return {"cls": "good", "text": f"채택 · 교차검증 {cv['mean']:+.1f}%", "short": f"채택 {cv['mean']:+.1f}%",
                    "change": cv["mean"]}
        return {"cls": "good", "text": "채택" + (f" {change:+.1f}%" if change is not None else ""), "change": change}
    if decision and decision.get("kind") == "hold":
        return {"cls": "none", "text": "보류 · 지금 설정 유지", "short": "보류", "change": change}
    if decision and decision.get("kind") == "recheck":
        follow = [i for i in row.get("followups") or [] if i.get("kind") == "교차검증 확인"]
        if follow:
            running = any(i.get("status") == "running" for i in follow)
            return {"cls": "run" if running else "wait", "text": "다시 확인 " + ("진행 중" if running else "대기"),
                    "change": change}
    if state == "running":
        return {"cls": "run", "text": f"진행 중 {row.get('finished', 0)} / {row.get('budget', 0)}", "change": None}
    if state == "queued":
        return {"cls": "wait", "text": "대기", "change": None}
    if state == "new":
        return {"cls": "new", "text": "아직 안 넣음", "change": None}
    if cv and cv["done"] >= 5:
        word = "채택 권장" if cv["adopt"] else "보류 권장"
        return {"cls": "good" if cv["adopt"] else "warn", "text": f"교차검증 {cv['wins']}/5 · {word}",
                "short": f"{word} · {cv['wins']}/5", "change": change}
    if change is not None:
        if change < 0:
            return {"cls": "good", "text": f"확정 {change:+.1f}%", "change": change}
        return {"cls": "none", "text": f"개선 없음 {change:+.1f}%", "change": change}
    follow = {i["kind"]: i for i in row.get("followups") or []}
    if "상위 5개 확정" in follow:
        running = follow["상위 5개 확정"]["status"] == "running"
        return {"cls": "run" if running else "wait", "text": "확정 진행 중" if running else "확정 대기", "change": None}
    auto = row.get("auto") or {}
    sd = (row.get("record") or {}).get("sd_pct")
    gain, need = auto.get("gain_pct"), auto.get("need_pct")
    if gain is None and state == "done" and record and row.get("best") is not None:
        # searched before the automatic confirmation existed: the same rule (best trial against max(5%, 2 seed SD))
        gain = (float(record) - float(row["best"])) / float(record) * 100
        need = max(5.0, 2 * float(sd)) if sd is not None else 5.0
    if gain is not None and not auto.get("queued"):
        gain, need = float(gain), float(need or 0)
        if gain <= 0:
            return {"cls": "none", "text": f"개선 없음 {-gain:+.1f}%", "change": -gain}
        if sd is not None and 2 * float(sd) > need - 1e-9 and gain < need:
            return {"cls": "warn", "text": f"판단 불가 · 편차 {float(sd):.0f}%", "change": -gain}
        if gain < need:
            return {"cls": "none", "text": f"개선 작음 {-gain:.1f}%", "change": -gain}
    best = _pct(row.get("best"), record)
    if best is not None:
        return {"cls": "none", "text": f"탐색 최고 {best:+.1f}% (확정 전)", "change": best}
    return {"cls": "none", "text": "결과 없음", "change": None}


def study_views(rows: list[dict[str, Any]], requests: list[dict[str, Any]],
                decisions: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Every study row with its title, kind, outcome and whether a re-search replaced it."""

    replaced = superseded(rows, requests)
    replacing = set(replaced.values())
    out = []
    for row in rows:
        if "target" not in row:
            out.append({**row, "title": row.get("name", ""), "kind": "", "outcome": outcome(row), "replaced_by": None})
            continue
        out.append({**row, "title": study_title(row, row["name"] in replacing), "kind": study_kind(row),
                    "outcome": outcome(row, decision=decisions.get(row["name"]), replaced_by=replaced.get(row["name"])),
                    "replaced_by": replaced.get(row["name"]), "decision": decisions.get(row["name"])})
    return out


def spread_outcome(view: dict[str, Any]) -> dict[str, Any]:
    """One label per 설정 전파 target, like :func:`outcome`: the decision, then its requests, then the folds."""

    decision = (view.get("decision") or {}).get("kind")
    states = {q.get("status") for q in view.get("requests") or []}
    cv = cv_summary(view)
    done = cv["done"] if cv else 0
    if decision == "adopt":
        return {"cls": "good", "text": "채택 · 이 대상도 새 설정", "short": "채택", "change": cv["mean"] if cv else None}
    if decision == "hold":
        return {"cls": "none", "text": "보류 · 지금 설정 유지", "short": "보류", "change": cv["mean"] if cv else None}
    if "running" in states:
        return {"cls": "run", "text": f"진행 중 · {done}/5 묶음 끝남", "change": None}
    if "queued" in states:
        return {"cls": "wait", "text": f"대기 · {done}/5 묶음 끝남", "change": None}
    if cv and done >= 5:
        word = "채택 권장" if cv["adopt"] else "보류 권장"
        return {"cls": "good" if cv["adopt"] else "warn", "text": f"교차검증 {cv['wins']}/5 · {word}",
                "short": f"{word} · {cv['wins']}/5", "change": cv["mean"]}
    if done:
        return {"cls": "none", "text": f"{done}/5 묶음 끝남 · 멈춤", "change": None}
    return {"cls": "none", "text": "결과 없음", "change": None}


def spread_views(spreads: list[dict[str, Any]], views: list[dict[str, Any]],
                 decisions: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Every 설정 전파 target as a view like a study's, for the charts and the adoption cards: the source study's
    setting (the one adopted) tried on another target against that target's own record on the same 5 folds.

    ``reference_params`` is the target's record setting and ``top`` carries only the source's confirmed label, so
    the settings table compares the two settings while no number of the source is set against the target's."""

    by_name = {v["name"]: v for v in views if "name" in v}
    out = []
    for sp in spreads:
        source = by_name.get(sp["source"]) or {}
        kind = source.get("kind") or ""
        target = short_target(sp["target"])
        title = f"{target} {KIND_WORDS.get(kind, '')}".rstrip() + f" · {short_target(source.get('target', ''))} 설정"
        view = {**sp, "title": title, "short": f"{target} 전파", "kind": kind, "spread": True,
                "task": source.get("task"), "source_title": source.get("title") or sp["source"],
                "decision": decisions.get(sp["name"]), "ranked": source.get("ranked"),
                "reference_params": sp.get("record_params"),
                "top": {"label": (source.get("top") or {}).get("label")} if source.get("top") else None,
                "followups": [{"kind": "교차검증 확인", "status": q.get("status")} for q in sp.get("requests") or []
                              if q.get("status") in ("queued", "running")]}
        view["outcome"] = ({"cls": "bad", "text": "읽기 오류", "change": None} if sp.get("error") else spread_outcome(view))
        out.append(view)
    return out


# ----------------------------------------------------------------------------- schedule (Gantt) and queue lines

def schedule(views: list[dict[str, Any]], requests: list[dict[str, Any]], plan: list[dict[str, Any]],
             now: datetime) -> list[dict[str, Any]]:
    """One line per study that was ever queued: its spans (search, top-5 confirmation, cross-validation,
    reproduction) with start, end and state; spans still waiting take their expected times from the queue plan.
    The forecast comparison runs (P3 · N2, no study of their own) share one line. Lines are in the order the
    searches started."""

    planned = {i["id"]: i for i in plan}
    by_study = study_requests(requests)
    lines = []
    for view in views:
        spans = _spans(by_study.get(view.get("name"), []), planned, now)
        if not spans:
            continue
        lines.append({"name": view["name"], "title": view["title"], "outcome": view["outcome"], "spans": spans,
                      "first": min(s["start"] for s in spans), "kind": view.get("kind")})
    compare = _spans([q for q in requests if not q.get("undone") and fcx_parts_of(q)], planned, now, "compare")
    if compare:
        states = [s["state"] for s in compare]
        done = sum(1 for s in states if s == "done")
        text = (f"진행 중 · {done} / {len(states)} 끝남" if "running" in states else
                f"대기 · {done} / {len(states)} 끝남" if "queued" in states else f"{done} / {len(states)} 끝남")
        cls = "run" if "running" in states else ("wait" if "queued" in states else "none")
        lines.append({"name": "", "title": "미래값 비교 (P3 · N2)", "spans": compare, "kind": "forecast",
                      "outcome": {"cls": cls, "text": text, "change": None}, "note": text,
                      "first": min(s["start"] for s in compare)})
    lines.sort(key=lambda x: x["first"])
    return lines


def fcx_parts_of(q: dict[str, Any]) -> dict[str, Any] | None:
    from .hpo import fcx_parts

    return fcx_parts(q.get("name"))


def _spans(items: list[dict[str, Any]], planned: dict[str, dict[str, Any]], now: datetime,
           role: str | None = None) -> list[dict[str, Any]]:
    """The requests' spans: running and waiting ones until their expected end, the others as they ran."""

    spans = []
    for q in items:
        status = q.get("status")
        start, end = _t(q.get("started")), _t(q.get("finished"))
        item = planned.get(q["id"]) or {}
        kind = q.get("role") or role
        if status == "running":
            spans.append({"role": kind, "start": start or now, "end": _t(item.get("end_at")), "state": "running",
                          "id": q["id"]})
        elif status == "queued" and _t(item.get("start_at")):
            spans.append({"role": kind, "start": _t(item.get("start_at")), "end": _t(item.get("end_at")),
                          "state": "queued", "id": q["id"]})
        elif status not in ("running", "queued") and start:
            spans.append({"role": kind, "start": start, "end": end or start, "state": status, "id": q["id"]})
    return spans


def queue_end(plan: list[dict[str, Any]]) -> datetime | None:
    """When the last queued request is expected to end (None when unknown or the queue is empty)."""

    if not plan or not all(i.get("end_at") for i in plan):
        return None
    return _t(plan[-1]["end_at"])


# ----------------------------------------------------------------------------- charts' numbers

def cycle_share(ledger: pd.DataFrame, experiment: str, target: str) -> float | None:
    """The share of validation rows inside the ALD cycles for a 0.5 s full-process record: its MAE is the
    row-weighted mix of the in-cycle and out-of-cycle MAE."""

    if ledger is None or not len(ledger) or not {"mae", "mae_cycle", "mae_other", "base"} <= set(ledger.columns):
        return None
    rows = ledger[(ledger["base"] == experiment) & (ledger["target"] == target)]
    rows = rows[rows["mae"].notna() & rows["mae_cycle"].notna() & rows["mae_other"].notna()]
    if not len(rows):
        return None
    gap = rows["mae_cycle"].astype(float) - rows["mae_other"].astype(float)
    keep = gap.abs() > 1e-12
    if not keep.any():
        return None
    share = (rows["mae"].astype(float)[keep] - rows["mae_other"].astype(float)[keep]) / gap[keep]
    value = float(np.median(share))
    return min(1.0, max(0.0, value)) if math.isfinite(value) else None


def _value(view: dict[str, Any], adopted_only: bool = False) -> tuple[float | None, float | None]:
    """(record, value with the confirmed setting when it is a gain) of a study."""

    record = (view.get("record") or {}).get("mean")
    top = (view.get("top") or {}).get("mean")
    gain = top is not None and record and float(top) < float(record)
    if adopted_only:
        gain = gain and (view.get("decision") or {}).get("kind") == "adopt"
    return (float(record) if record else None), (float(top) if gain else (float(record) if record else None))


def side_tags(view: dict[str, Any]) -> tuple[str, str]:
    """(setting in use, setting once the open decisions go as the evidence says) of one model: ``best`` when its
    setting is adopted; the second is also ``best`` while it is not held and its cross-validation recommends
    adoption or, before all five folds are in, its top-5 confirmation beat the record."""

    from .hpo import confirmed_gain

    kind = (view.get("decision") or {}).get("kind")
    if kind == "adopt":
        return "best", "best"
    if kind == "hold":
        return "cur", "cur"
    summary = cv_summary(view)
    if summary and summary["done"] >= 5:
        return "cur", "best" if summary["adopt"] else "cur"
    return "cur", "best" if confirmed_gain(view) else "cur"


def _tag_words(tag: str) -> str:
    return "채택한 설정" if tag == "best" else "지금 설정"


def _pair_estimate(cycle: dict[str, Any], full: dict[str, Any], ledger: pd.DataFrame | None, *,
                   adopted_only: bool) -> float | None:
    """Before the first measurement: the pair's change estimated from the confirmed values and the in-cycle row
    share of the full-process record (the record's MAE is the row-weighted mix of the two regions)."""

    share = cycle_share(ledger, full.get("experiment") or str(full.get("base")), cycle["target"])
    (rc, nc), (rf, nf) = _value(cycle, adopted_only), _value(full, adopted_only)
    if share is None or None in (rc, nc, rf, nf):
        return None
    before = share * rc + (1 - share) * rf
    after = share * nc + (1 - share) * nf
    return (after / before - 1) * 100 if before else 0.0


def _one_second(v: dict[str, Any]) -> dict[str, Any] | None:
    """A 1 s model on its own (a study or a 설정 전파 target): the adopted cross-validation mean (the validation
    confirmation while the check is not complete), and what an open decision would add."""

    label = f"{short_target(v['target'])} (1초)"
    summary = cv_summary(v)
    used, later = side_tags(v)
    cv_mean = summary["mean"] if summary and summary["done"] >= 5 else None
    if v.get("spread") and cv_mean is None:
        return None  # a 설정 전파 target shows once its five folds are in
    confirmed = _pct((v.get("top") or {}).get("mean"), (v.get("record") or {}).get("mean"))
    if used == "best":
        change, basis = (cv_mean, "cv") if cv_mean is not None else (confirmed, "validation")
    else:
        change, basis = 0.0, "cv" if cv_mean is not None else "validation"
    if change is None:
        return None
    potential = (cv_mean if cv_mean is not None else confirmed) if later == "best" and used != "best" else None
    source = f" · {v.get('source_title')} 설정 전파" if v.get("spread") else ""
    tip = (f"{label}{source} · {'채택한 설정' if used == 'best' else '지금 설정'} · "
           + ("교차검증 5묶음 평균" if basis == "cv" else "검증 run"))
    if potential is not None:
        tip += f" · 결정 전 개선까지 {potential:+.1f}%"
    return {"label": label, "change": change, "basis": basis, "potential": potential, "tip": tip}


def pair_changes(views: list[dict[str, Any]], ledger: pd.DataFrame | None,
                 measured: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The 0.5 s pair per signal (the cycle model inside the cycles, the full-process model outside) with the
    settings in use against both current settings, measured from the saved predictions (``measured`` =
    :func:`ald_lab.pairs.read_pairs`): ``basis`` ``cv`` (mean of the five folds' changes) or ``validation``,
    ``potential`` once the open decisions go as the evidence says (:func:`side_tags`). Without a measurement
    file yet the estimate from the confirmed values (``basis`` ``est``). Then the 1 s models (studies and 설정
    전파 targets, :func:`_one_second`). Each item has a ``tip`` for the chart's hover text."""

    from . import pairs as pm

    live = [v for v in views if v.get("kind") and not v.get("replaced_by")]
    cycle = {v["target"]: v for v in live if v["kind"] == "cycle" and not v.get("spread")}
    full = {v["target"]: v for v in live if v["kind"] == "full05" and not v.get("spread")}
    out = []
    for target in sorted(set(cycle) & set(full)):
        c, f = cycle[target], full[target]
        label = short_target(target)
        if measured is None:
            change = _pair_estimate(c, f, ledger, adopted_only=True)
            later = _pair_estimate(c, f, ledger, adopted_only=False)
            if change is not None:
                out.append({"label": label, "change": change, "basis": "est",
                            "potential": later if later is not None and later < change - 0.05 else None,
                            "tip": f"{label} · 확정값으로 계산한 추정 (검증 run)"})
            continue
        entry = (measured.get("pairs") or {}).get(f"{c['name']}+{f['name']}")
        (uc, pc), (uf, pf) = side_tags(c), side_tags(f)
        now = pm.pair_change(entry, uc, uf)
        if now is None:
            out.append({"label": label, "change": None, "basis": "none", "potential": None,
                        "tip": f"{label} · 저장된 예측이 없어 실측 전"})
            continue
        later = pm.pair_change(entry, pc, pf) if (pc, pf) != (uc, uf) else None
        unit = c.get("unit") or f.get("unit") or "단위 미확인"
        tip = (f"{label} · {'교차검증 5묶음 평균' if now['basis'] == 'cv' else '검증 run (교차검증 전)'} · "
               f"사이클 전용 {_tag_words(uc)} · 공정 전체 {_tag_words(uf)} · 오차 지금 설정 {now['before']:.4g}, "
               f"이 조합 {now['after']:.4g} {unit} · 사이클 안 비율 {now['in_share'] * 100:.0f}%")
        if later:
            tip += f" · 결정 전 개선까지 {later['change']:+.1f}%"
        out.append({"label": label, "change": now["change"], "basis": now["basis"],
                    "potential": later["change"] if later else None, "tip": tip})
    # a 1 s target searched on its own (12-25: 온도 L · U · CL) shows its own study, not the 설정 전파 it replaced
    own = {v["target"] for v in live if v["kind"] == "full1" and not v.get("spread")}
    out += [item for item in (_one_second(v) for v in live if v["kind"] == "full1"
                              and not (v.get("spread") and v["target"] in own)) if item]
    out.sort(key=lambda x: (x["change"] is None, min(x["change"] or 0.0, x["potential"] or 0.0), x["label"]))
    return out


def pair_effect(view: dict[str, Any], views: list[dict[str, Any]],
                measured: dict[str, Any] | None) -> dict[str, Any] | None:
    """For a 0.5 s cycle or full-process study: the measured change of the pair when its setting is adopted, the
    other model kept as it is in use (:func:`ald_lab.pairs.pair_change`, ``other_tag`` says which)."""

    from . import pairs as pm

    kind = view.get("kind")
    if kind not in ("cycle", "full05") or view.get("spread") or not measured:
        return None
    want = "full05" if kind == "cycle" else "cycle"
    other = next((v for v in views if v.get("kind") == want and v.get("target") == view.get("target")
                  and not v.get("replaced_by") and not v.get("spread")), None)
    if other is None:
        return None
    c, f = (view, other) if kind == "cycle" else (other, view)
    entry = (measured.get("pairs") or {}).get(f"{c['name']}+{f['name']}")
    tag = side_tags(other)[0]
    to, base = (("best", tag), ("cur", tag)) if kind == "cycle" else ((tag, "best"), (tag, "cur"))
    change = pm.pair_change(entry, *to, base=base)
    return {**change, "other": other.get("title") or other["name"], "other_tag": tag} if change else None


def fold_run_notes(view: dict[str, Any], *, min_weight: float = 0.5, min_shift: float = 5.0) -> list[dict[str, Any]]:
    """Folds whose result one validation run carries (:func:`ald_lab.pairs.largest_gap` on the per-run errors the
    lab server measured): the run takes at least ``min_weight`` of the fold's difference and leaving it out flips
    the sign or moves the change by ``min_shift`` points."""

    from . import pairs as pm

    out = []
    for unit, table in sorted(((view.get("runs") or {}).get("folds") or {}).items()):
        gap = pm.largest_gap(table)
        if not gap or gap["change"] is None or gap["without"] is None or gap["weight"] < min_weight:
            continue
        if (gap["change"] < 0) != (gap["without"] < 0) or abs(gap["without"] - gap["change"]) >= min_shift:
            out.append({**gap, "fold": unit, "label": pm.run_number(gap["run"])})
    return out


def forecast_line(views: list[dict[str, Any]], path: Path | None = None) -> dict[str, Any] | None:
    """The forecasting progress line (``configs/plan/progress.yaml``: geometric mean of the remaining error of
    the forecast targets, baseline = 100) and where the confirmed forecast gains would take it."""

    path = path or PROGRESS_FILE
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    except yaml.YAMLError:
        return None
    series = (doc or {}).get("forecast_remaining") or {}
    points = [(str(p["label"]), float(p["value"]), str(p.get("note") or "")) for p in series.get("points") or []
              if isinstance(p, dict) and p.get("value") is not None]
    if not points:
        return None
    n = int(series.get("targets") or 8)
    factor, gains = 1.0, []
    for v in views:
        if v.get("kind") == "forecast" and not v.get("replaced_by"):
            record, value = _value(v)
            if record and value and value < record:
                factor *= value / record
                gains.append(short_target(v["target"]))
    estimate = None
    if gains:
        estimate = {"label": "확정 반영 시", "value": points[-1][1] * factor ** (1 / n), "gains": gains}
    return {"points": points, "estimate": estimate, "title": str(series.get("title") or ""), "targets": n}


def cv_grid(views: list[dict[str, Any]], requests: list[dict[str, Any]],
            spreads: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Per study with a cross-validation check (queued, running or done) or ready for one, then per 설정 전파 target
    (:func:`spread_views`): the state of each fold and the verdict, which turns into the decision once one is made
    (채택 · 보류; 다시 확인 while its seed 45 · 46 requests wait or run)."""

    from .hpo import cv_ready

    by_study = study_requests(requests)
    out = []
    for v in [*views, *(spreads or [])]:
        if v.get("replaced_by") or (not v.get("kind") and not v.get("spread")):
            continue
        reqs = (list(v.get("requests") or []) if v.get("spread") else
                [q for q in by_study.get(v["name"], []) if q["role"] == "cv"])
        folds = {f["fold"]: f for f in (v.get("cv") or {}).get("folds") or []}
        if not reqs and not folds and (v.get("spread") or not cv_ready(v)):
            continue
        cells = []
        for k in range(1, 6):
            f = folds.get(f"cv{k}") or {}
            mine = [q for q in reqs if re.search(rf"_cv{k}_(cur|best)$", str(q.get("name")))]
            states = {q.get("status") for q in mine}
            if f.get("change_pct") is not None:
                cells.append({"state": "win" if f["change_pct"] < 0 else "lose", "change": f["change_pct"]})
            elif "running" in states:
                cells.append({"state": "run", "change": None})
            elif "queued" in states:
                cells.append({"state": "wait", "change": None})
            else:
                cells.append({"state": "none", "change": None})
        summary = cv_summary(v)
        decision = (v.get("decision") or {}).get("kind")
        busy = any(q.get("status") in ("queued", "running") for q in reqs)
        detail = ""
        if summary and summary["done"] >= 5:
            advice = "채택 권장" if summary["adopt"] else "보류 권장"
            detail = f"{advice} · 5묶음 중 {summary['wins']}묶음에서 나음 · 평균 {summary['mean']:+.1f}%"
            verdict = {"adopt": "채택", "hold": "보류"}.get(decision or "", advice)
            if decision == "recheck" and busy:
                verdict = "다시 확인 중"
            if decision in ("adopt", "hold"):
                detail = f"{DECISIONS[decision]}함 · {detail}"
        elif any(c["state"] in ("run", "wait", "win", "lose") for c in cells):
            verdict = "진행 중" if any(c["state"] == "run" for c in cells) else (
                f"{sum(c['state'] in ('win', 'lose') for c in cells)}/5 끝남" if any(c["state"] in ("win", "lose") for c in cells)
                else "대기")
        else:
            verdict = "안 넣음"
        out.append({"name": v["name"], "title": v.get("short") or v["title"], "cells": cells, "verdict": verdict,
                    "detail": detail, "adopt": bool(summary and summary["adopt"]), "spread": bool(v.get("spread")),
                    "done": bool(summary and summary["done"] >= 5), "decision": decision})
    out.sort(key=lambda r: (r["spread"], r["done"], not any(c["state"] == "run" for c in r["cells"]), r["title"]))
    return out


def daily_hours(requests: list[dict[str, Any]], now: datetime, days: int = 14) -> list[dict[str, Any]]:
    """GPU-busy hours per day by kind of request (search, confirmation, check, 설정 전파, P1, 미래값 비교, other) over
    the last ``days``."""

    from .hpo import request_label

    start = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    out = [{"day": start + timedelta(days=i), "search": 0.0, "confirm": 0.0, "cv": 0.0, "spread": 0.0, "ablation": 0.0,
            "compare": 0.0, "other": 0.0} for i in range(days)]
    for q in requests:
        begin = _t(q.get("started"))
        end = _t(q.get("finished")) or (now if q.get("status") == "running" else None)
        if not begin or not end or end <= begin:
            continue
        kind = ROLES.get(request_label(q)[0], "other")
        kind = "other" if kind == "refcheck" else kind
        for d in out:
            lo, hi = max(begin, d["day"]), min(end, d["day"] + timedelta(days=1))
            if hi > lo:
                d[kind] += (hi - lo).total_seconds() / 3600
    return out


# ----------------------------------------------------------------------------- 미래값 예측 비교 (P3 · N2)

def forecast_study(target: str, views: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The target's forecast study in use (a re-search replaces the study it repeats), None without one."""

    found = [v for v in views.values() if v.get("kind") == "forecast" and v.get("target") == target
             and not v.get("replaced_by") and not v.get("spread")]
    return max(found, key=lambda v: str(v["name"])) if found else None


def fcx_setting(target: str, ctx: dict[str, Any]) -> tuple[str | None, str | None]:
    """The setting a forecast comparison of ``target`` uses and the study it comes from: ``best`` when the study was
    adopted, ``cur`` when it was held, found no confirmed gain or does not exist (study None); no setting (None)
    while the study runs or its confirmed gain waits for a decision."""

    from .hpo import confirmed_gain

    view = forecast_study(target, ctx["views"])
    if view is None:
        return "cur", None
    decided = ctx["decided"].get(view["name"])
    if decided == "adopt":
        return "best", view["name"]
    if decided == "hold":
        return "cur", view["name"]
    if view.get("state") in ("running", "queued") or confirmed_gain(view):
        return None, view["name"]
    return "cur", view["name"]


def fcx_rows(measured: dict[str, Any] | None, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """2단계 P3 · 3단계 N2 per target and setting: each variant (:data:`FCX_SHOWN`) against its 1 s reference, as
    measured on the saved predictions (:func:`ald_lab.pairs.fcx_change`), else the state of its requests."""

    from .hpo import FCX_REFERENCE, fcx_parts, fcx_targets
    from .pairs import fcx_change
    from .training.selection import unit_of

    found = (measured or {}).get("fcx") or {}
    states: dict[tuple[str, str], dict[str, list[str]]] = {}
    for q in requests:
        parts = fcx_parts(q.get("name"))
        if parts and not q.get("undone"):
            states.setdefault((parts["target"], parts["tag"]), {}).setdefault(parts["variant"], []).append(
                str(q.get("status")))
    order = fcx_targets()
    keys = {(str(e["target"]), str(e["tag"])) for e in found.values()} | set(states)
    rows = []
    for target, tag in sorted(keys, key=lambda k: (order.index(k[0]) if k[0] in order else len(order), k)):
        entry, mine = found.get(f"{target}|{tag}"), states.get((target, tag), {})
        cells = {}
        for variant in FCX_SHOWN:
            change = fcx_change(entry, variant) if entry else None
            run = FCX_RUN_OF.get(variant, variant)
            status = mine.get(run, []) + (mine.get(FCX_REFERENCE, []) if run in mine else [])
            if change:
                parts = {r: (fcx_change(entry, variant, r) or {}).get("change") for r in ("in", "out")}
                cells[variant] = {**change, "state": change["verdict"] or "same", "in_change": parts["in"],
                                  "out_change": parts["out"]}
            elif "running" in status:
                cells[variant] = {"state": "run"}
            elif "queued" in status:
                cells[variant] = {"state": "wait"}
            elif "failed" in status or "cancelled" in status:
                cells[variant] = {"state": "fail"}
            elif status:
                cells[variant] = {"state": "calc"}  # done: the lab server scores it after the queue moves on
            else:
                cells[variant] = {"state": "none"}
        rows.append({"target": target, "tag": tag, "title": short_target(target), "unit": unit_of(target) or "",
                     "setting": "채택한 설정" if tag == "best" else "지금 설정", "cells": cells})
    return rows


# ----------------------------------------------------------------------------- proposals

# ----------------------------------------------------------------------------- 장기 예측 L0

LONG_EXPERIMENT = "l0_long_baselines"
LONG_REFERENCE = "schedule"  # 레시피 일정 평균 = 100 at every distance: the fair recipe yardstick (no future step times)
LONG_METHODS = (  # (job label, words, chart class, knows the future step timing)
    ("persistence", "현재값 유지", "o-lm-keep", False),
    ("offset_plan", "편차 유지", "o-lm-off", False),
    ("analog", "궤적 완성", "o-lm-ana", False),
    ("lightgbm", "LightGBM", "o-lm-gbm", False),
    ("template", "레시피 평균 · 실제 일정", "o-lm-tpl", True),
    ("offset_actual", "편차 유지 · 실제 일정", "o-lm-off o-lm-ref", True),
)
LONG_PEEKS = {label for label, _, _, peeks in LONG_METHODS if peeks}
LONG_ORDER = ("VG11", "APCValveMon", "TempAct_U", "TempAct_C", "TempAct_L", "MFCMon_L.POS", "MFCMon_P.POS", "AUXMon_R.PWR")


def _long_jobs(ledger: pd.DataFrame | None, experiment: str) -> tuple[pd.DataFrame, str, list[int]] | None:
    """The finished jobs of the newest run of a 장기 예측 experiment, its stamp and its distances (seconds)."""

    if ledger is None or not len(ledger) or "base" not in ledger:
        return None
    rows = ledger[(ledger["base"] == experiment) & ledger["mae"].notna()]
    if "job_status" in rows:
        rows = rows[rows["job_status"].fillna("ok") == "ok"]
    if not len(rows):
        return None
    stamp = str(rows["stamp"].max())
    rows = rows[rows["stamp"] == stamp]
    horizons = sorted(int(c[4:-1]) for c in rows.columns if re.fullmatch(r"mae_\d+s", str(c)) and rows[c].notna().any())
    return rows, stamp, horizons


def long_rows(ledger: pd.DataFrame | None, experiment: str = LONG_EXPERIMENT) -> dict[str, Any] | None:
    """장기 예측 L0 from the newest run of ``experiment``: per target each method's MAE at each distance (seeds
    averaged), its change against 레시피 일정 평균 (= 100), and per job the error split by whether the step changed in
    between and the p90 (``metrics_validation.json``). None before the experiment has any result."""

    picked = _long_jobs(ledger, experiment)
    if picked is None:
        return None
    rows, stamp, horizons = picked
    targets = []
    for target in sorted(rows["target"].unique(), key=lambda t: (LONG_ORDER.index(t) if t in LONG_ORDER else 99, t)):
        group = rows[rows["target"] == target]
        unit = str(group["unit"].dropna().iloc[0]) if group["unit"].notna().any() else ""
        methods: dict[str, dict[str, Any]] = {}
        for label, part in group.groupby("label"):
            mae = {h: float(part[f"mae_{h}s"].mean()) for h in horizons if part[f"mae_{h}s"].notna().any()}
            detail: dict[int, dict[str, Any]] = {}
            job = part.iloc[0]
            doc = _read_json(Path(str(job["exp_dir"])) / "jobs" / str(job["job_id"]) / "metrics_validation.json")
            metrics = (doc or {}).get("metrics") or {}
            for h in horizons:
                split = (metrics.get("by_horizon_step") or {}).get(f"{h}s") or {}
                detail[h] = {"p90": (metrics.get("p90_by_horizon") or {}).get(f"{h}s"), **split}
            methods[str(label)] = {"mae": mae, "detail": detail, "seeds": len(part)}
        ref = (methods.get(LONG_REFERENCE) or {}).get("mae") or {}
        for m in methods.values():
            m["index"] = {h: v / ref[h] * 100 for h, v in m["mae"].items() if ref.get(h)}
        best = {}
        for h in horizons:  # the most accurate method one could run then (not those given the future step times)
            fair = [(m["mae"][h], label) for label, m in methods.items() if h in m["mae"] and label not in LONG_PEEKS]
            best[h] = min(fair)[1] if fair else None
        targets.append({"target": target, "unit": unit, "methods": methods, "best": best})
    running = bool((rows.get("status") == "실행 중").any()) if "status" in rows else False
    return {"stamp": stamp, "horizons": horizons, "targets": targets, "running": running,
            "jobs": len(rows)}


LONG_L1_EXPERIMENT = "l1_long_patchtst"
LONG_L1_METHODS = (  # (job label, words, chart class, knows the future step timing): the L1 card's lines
    ("patchtst_l1", "PatchTST 그대로", "o-lm-keep", False),
    ("patchtst_l1_dev", "+ 편차 학습", "o-lm-off", False),
    ("patchtst_l1_multi", "+ 다중 해상도", "o-lm-ana", False),
    ("patchtst_l1_both", "+ 편차 학습 + 다중 해상도", "o-lm-gbm", False),
    ("l0_best", "L0 최선 기준선", "o-lm-tpl", False),
)
LONG_L1_WORDS = {label: words for label, words, _, _ in LONG_L1_METHODS} | {
    "patchtst_l1_norevin": "PatchTST · RevIN 끔", "persistence": "현재값 유지", LONG_REFERENCE: "레시피 일정 평균"}


def long_l1_rows(ledger: pd.DataFrame | None) -> dict[str, Any] | None:
    """장기 예측 L1 (:func:`long_rows` of the L1 experiment) with, per target, the L0 baseline that was best at each
    distance as one more line (``l0_best``, indexed to L1's own 레시피 일정 평균: the same scoring moments) and the most
    accurate PatchTST variant per distance (``best_patchtst``). None before L1 has any result."""

    data = long_rows(ledger, LONG_L1_EXPERIMENT)
    if data is None:
        return None
    l0 = {p["target"]: p for p in (long_rows(ledger) or {}).get("targets", [])}
    for panel in data["targets"]:
        ref = (panel["methods"].get(LONG_REFERENCE) or {}).get("mae") or {}
        base = l0.get(panel["target"])
        if base:
            mae, names = {}, {}
            for h in data["horizons"]:
                label = (base.get("best") or {}).get(h)
                m = base["methods"].get(label) if label else None
                if m and h in m["mae"]:
                    mae[h], names[h] = m["mae"][h], label
            if mae:
                panel["methods"]["l0_best"] = {"mae": mae, "names": names, "detail": {}, "seeds": 1,
                                               "index": {h: v / ref[h] * 100 for h, v in mae.items() if ref.get(h)}}
        best = {}
        for h in data["horizons"]:
            deep = [(m["mae"][h], label) for label, m in panel["methods"].items()
                    if label.startswith("patchtst") and h in m["mae"]]
            best[h] = min(deep)[1] if deep else None
        panel["best_patchtst"] = best
    return data


RANGE_LOW_COVERAGE = 0.85  # a 90% range that held fewer windows than this on the runs left out is flagged
RANGE_LOW_RUN = 0.8  # the range table names the run left out whose coverage fell below this


def short_run(run_id: Any) -> str:
    """``standard_trace_055`` as ``055`` (the trace number), other names as they are."""

    if not run_id:
        return ""
    m = re.search(r"(\d+)$", str(run_id))
    return m.group(1) if m else str(run_id)


def long_range_rows(ledger: pd.DataFrame | None, experiment: str = LONG_EXPERIMENT,
                    deadline: float | None = None) -> dict[str, Any] | None:
    """구간 예측 of a 장기 예측 experiment's newest run: per target each method's 90% range at each distance (seed
    mean of :func:`ald_lab.intervals.job_intervals`, filled in for jobs that predate it), its width against
    레시피 일정 평균's range (= 100), coverage on the runs left out and the narrowest method whose coverage held
    (not those given the future step times). Past ``deadline`` (``time.monotonic()``) only ranges already kept are
    read and the rest are counted as ``pending`` (the screen fills them on its next refreshes). None before the
    experiment has a job with stored predictions."""

    import time

    from .intervals import job_intervals

    picked = _long_jobs(ledger, experiment)
    if picked is None:
        return None
    rows, stamp, horizons = picked
    targets, low, pending = [], 0, 0

    def doc_of(job: pd.Series) -> dict[str, Any] | None:
        nonlocal pending
        folder = Path(str(job["exp_dir"])) / "jobs" / str(job["job_id"])
        doc = job_intervals(folder, compute=deadline is None or time.monotonic() < deadline)
        if doc is None and deadline is not None and time.monotonic() >= deadline and (
                folder / "predictions_val.parquet").is_file():
            pending += 1
        return doc

    for target in sorted(rows["target"].unique(), key=lambda t: (LONG_ORDER.index(t) if t in LONG_ORDER else 99, t)):
        group = rows[rows["target"] == target]
        unit = str(group["unit"].dropna().iloc[0]) if group["unit"].notna().any() else ""
        methods: dict[str, dict[str, Any]] = {}
        for label, part in group.groupby("label"):
            docs = [doc_of(job) for _, job in part.iterrows()]
            docs = [d for d in docs if d]
            if not docs:
                continue
            entry: dict[str, Any] = {"mae": {}, "coverage": {}, "worst": {}, "worst_run": {}, "cycle": {}, "other": {},
                                     "note": {}, "seeds": len(docs)}
            for h in horizons:
                found = [d["by_horizon"].get(f"{h}s") for d in docs]
                found = [f for f in found if f and f.get("width") is not None]
                if not found:
                    continue
                entry["mae"][h] = float(np.mean([f["width"] for f in found]))  # the chart reads "mae": here the width
                entry["coverage"][h] = float(np.mean([f["coverage"] for f in found]))
                low_seed = min(found, key=lambda f: f["worst_run"])
                entry["worst"][h] = float(low_seed["worst_run"])
                entry["worst_run"][h] = short_run(low_seed.get("worst_run_id"))
                for g in ("cycle", "other"):
                    values = [f[f"width_{g}"] for f in found if f.get(f"width_{g}") is not None]
                    entry[g][h] = float(np.mean(values)) if values else None
                run = f" ({entry['worst_run'][h]})" if entry["worst_run"][h] else ""
                entry["note"][h] = (f"포함 {entry['coverage'][h] * 100:.1f}% · 가장 낮은 run {entry['worst'][h] * 100:.0f}%{run}"
                                    + (" · 85% 미만" if entry["coverage"][h] < RANGE_LOW_COVERAGE else ""))
            if entry["mae"]:
                methods[str(label)] = entry
        if not methods:
            continue
        ref = (methods.get(LONG_REFERENCE) or {}).get("mae") or {}
        for m in methods.values():
            m["index"] = {h: v / ref[h] * 100 for h, v in m["mae"].items() if ref.get(h)}
        best = {}
        for h in horizons:
            fair = [(m["mae"][h], label) for label, m in methods.items()
                    if h in m["mae"] and label not in LONG_PEEKS and m["coverage"][h] >= RANGE_LOW_COVERAGE]
            best[h] = min(fair)[1] if fair else None
        low += sum(1 for label, m in methods.items() if label not in LONG_PEEKS
                   for h in m["coverage"] if m["coverage"][h] < RANGE_LOW_COVERAGE)
        targets.append({"target": target, "unit": unit, "methods": methods, "best": best})
    if not targets and not pending:
        return None
    return {"stamp": stamp, "horizons": horizons, "targets": targets, "experiment": experiment, "low": low,
            "pending": pending}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def proposal_context(views: list[dict[str, Any]], requests: list[dict[str, Any]], log: list[dict[str, Any]], *,
                     measured: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a proposal needs to know whether it can be queued now and how long it would take (``measured``: the
    0.5 s pair measurements, for the proposal the lab server fulfils on its own)."""

    from .hpo import _workers, cv_candidates, request_label
    from .launch import estimate_factor

    active: dict[str, str] = {}
    cv_active, finished = set(), set()
    for q in requests:
        if q.get("undone"):
            continue
        kind, study = request_label(q)
        if q.get("status") in ("queued", "running"):
            active[str(q.get("name"))] = q["status"]
            if kind == "교차검증 확인" and study:
                cv_active.add(study)
        elif q.get("status") == "done":
            finished.add(str(q.get("name")))
    paces = [float((v.get("progress") or {}).get("per_trial_min")) for v in views
             if (v.get("progress") or {}).get("per_trial_min")]
    by_base: dict[str, list[float]] = {}  # a new study trains like the finished ones on the same data
    for v in views:
        if (v.get("progress") or {}).get("per_trial_min") and v.get("base"):
            by_base.setdefault(str(v["base"]), []).append(float(v["progress"]["per_trial_min"]))
    return {"views": {v["name"]: v for v in views if "name" in v}, "active": active, "finished": finished,
            "cv_active": cv_active, "cv_candidates": cv_candidates([v for v in views if "target" in v]),
            "adopted": any(e["kind"] == "adopt" for e in log), "pace": float(np.median(paces)) if paces else None,
            "paces": {b: float(np.median(v)) for b, v in by_base.items()},
            "factor": estimate_factor(requests), "workers": _workers("auto"), "requests": requests,
            "decided": {k: e["kind"] for k, e in current_decisions(log).items()}, "pairs": measured}


def _fit(ctx: dict[str, Any], name: str) -> float | None:
    """The record's training minutes of a study (one job), when known."""

    fit = ((ctx["views"].get(name) or {}).get("record") or {}).get("fit_minutes")
    try:
        return float(fit) if fit is not None and math.isfinite(float(fit)) else None
    except (TypeError, ValueError):
        return None


def _rounds(ctx: dict[str, Any], jobs: int) -> int:
    return -(-max(1, int(jobs)) // max(1, int(ctx.get("workers") or 1)))


def _check_minutes(ctx: dict[str, Any], name: str, source: str) -> float | None:
    """One cross-validation check (5 folds × current and new setting, seeds side by side; ``name`` the study, or the
    설정 전파 target with ``source`` its study): each side as long as the same setting took before
    (:func:`ald_lab.hpo.setting_minutes`; a 전파's new setting is its study's), else the record's training time times
    the queue's correction. None when neither is known."""

    from .hpo import setting_minutes

    requests, fit = ctx.get("requests") or [], _fit(ctx, source)
    total = 0.0
    for tag in ("cur", "best"):
        wall = setting_minutes(requests, name, tag)
        if wall is None and tag == "best" and name != source:
            wall = setting_minutes(requests, source, "best")
        if wall is None:
            if fit is None:
                return None
            wall = fit * ctx.get("factor", 1.0)
        total += wall * _rounds(ctx, CV_SEEDS) * (CV_REQUESTS // 2)
    return total


def _waiting_note(names: list[str], ctx: dict[str, Any], word: str) -> str:
    titles = list(dict.fromkeys((ctx["views"].get(n) or {}).get("title") or n for n in names))
    if not titles:
        return ""
    shown = " · ".join(titles[:3]) + (f" 외 {len(titles) - 3}개" if len(titles) > 3 else "")
    return f"{word}을 기다리는 탐색: {shown} (결정하면 넣을 수 있게 바뀜)"


def _gated_state(free: list[str], minutes: list[float | None], requests: int, busy: int, done: int,
                 waiting: list[str], held: int, ctx: dict[str, Any], out: dict[str, Any], word: str) -> dict[str, Any]:
    """The state of a proposal whose items each wait for their study's decision (설정 전파, P1)."""

    note = _waiting_note(waiting, ctx, word)
    if free:
        total = sum(m for m in minutes if m is not None) if None not in minutes else None
        return {**out, "ok": True, "names": free, "requests": requests, "minutes": total, "note": note}
    parts = ([f"대기열에 있음 {busy}개"] if busy else []) + ([f"끝남 {done}개"] if done else []) + (
        [f"보류한 탐색 {held}개는 하지 않음"] if held else [])
    if waiting:
        parts.insert(0, f"{word} 기다림 {len(waiting)}개")
    return {**out, "status": " · ".join(parts) or "넣을 것 없음", "cls": "run" if busy else "", "note": note}


def proposal_state(p: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """Whether a proposal can be queued now (``ok``), what it would queue (``names``, ``requests``, ``minutes``) and
    a short status for the chip."""

    action = p.get("action") or {}
    kind = action.get("kind")
    out: dict[str, Any] = {"ok": False, "names": [], "requests": 0, "minutes": None, "status": "", "cls": ""}
    if p.get("after") == "adopt" and not ctx["adopted"]:
        return {**out, "status": "채택 뒤"}
    hours = p.get("hours")
    if kind == "cv_check":
        target = action.get("studies")
        want = ctx["cv_candidates"] if target in (None, "confirmed") else [str(n) for n in _as_list(target)]
        names = [n for n in want if n not in ctx["cv_active"] and not (ctx["views"].get(n) or {}).get("cv")]
        if names:
            each = [_check_minutes(ctx, n, n) for n in names]
            minutes = sum(m for m in each if m is not None) if None not in each else None
            return {**out, "ok": True, "names": names, "requests": CV_REQUESTS * len(names), "minutes": minutes}
        waiting = [n for n in want if n in ctx["cv_active"]]
        if waiting:
            return {**out, "status": f"대기열에 있음 · {len(waiting)}개", "cls": "run"}
        return {**out, "status": "넣을 것 없음"}
    if kind in ("studies", "top"):
        names = [str(n) for n in _as_list(action.get("names"))]
        free, states = [], []
        for n in names:
            v = ctx["views"].get(n) or {}
            state = v.get("state")
            if kind == "top":
                waiting = any(i.get("kind") == "상위 5개 확정" for i in v.get("followups") or [])
                if state == "done" and not v.get("top") and not waiting:
                    free.append(n)
                else:
                    states.append("확정 있음" if v.get("top") else ("대기 중" if waiting else "탐색 전"))
            elif state in ("new", "partial", "failed", "cancelled"):
                free.append(n)
            else:
                states.append({"running": f"실행 중 {v.get('finished', 0)} / {v.get('budget', 0)}", "queued": "대기 중",
                               "done": "끝남"}.get(str(state), str(state or "설정 없음")))
        if free:
            minutes = None
            if kind == "studies" and ctx["pace"]:
                minutes = 0.0
                for n in free:
                    v = ctx["views"].get(n) or {}
                    pace = (ctx.get("paces") or {}).get(str(v.get("base") or ""), ctx["pace"])
                    minutes += pace * max(0, int(v.get("budget", 0)) - int(v.get("finished", 0)))
            elif hours:
                minutes = float(hours) * 60
            return {**out, "ok": True, "names": free, "requests": len(free) * (5 if kind == "top" else 1), "minutes": minutes}
        cls = "run" if any(s.startswith("실행 중") or s == "대기 중" for s in states) else ""
        return {**out, "status": " · ".join(dict.fromkeys(states)) or "넣을 것 없음", "cls": cls}
    if kind == "spread":  # 설정 전파: a target can go once its study is adopted (a held study is not spread)
        from .hpo import spread_name

        free, minutes, waiting = [], [], []
        busy = done = held = 0
        for source, targets in (action.get("pairs") or {}).items():
            source = str(source)
            decided = ctx["decided"].get(source)
            for target in _as_list(targets):
                name = spread_name(source, str(target))
                started = [n for n in [*ctx["active"], *ctx["finished"]] if n.startswith(f"{name}_cv")]
                if any(n in ctx["active"] for n in started):
                    busy += 1
                elif started:
                    done += 1
                elif decided == "adopt":
                    free.append(name)
                    minutes.append(_check_minutes(ctx, name, source))
                elif decided == "hold":
                    held += 1
                else:
                    waiting.append(source)
        return _gated_state(free, minutes, CV_REQUESTS * len(free), busy, done, waiting, held, ctx, out, "채택")
    if kind == "ablation":  # P1: the adopted setting, or the record's when the study was held
        free, minutes, waiting = [], [], []
        busy = done = 0
        for name in (str(n) for n in _as_list(action.get("studies"))):
            run = f"{name}_p1"
            if run in ctx["active"]:
                busy += 1
            elif run in ctx["finished"] or (ctx["views"].get(name) or {}).get("ablation"):
                done += 1
            elif ctx["decided"].get(name) in ("adopt", "hold"):
                free.append(name)
                minutes.append(_p1_minutes(ctx, name))
            else:
                waiting.append(name)
        return _gated_state(free, minutes, len(free), busy, done, waiting, 0, ctx, out, "결정")
    if kind == "fcx":  # 2단계 P3 · 3단계 N2: per target with the setting in use, each variant and its 1 s reference
        return _fcx_state(action, ctx, out)
    if kind == "pairs":  # 0.5초 조합 실측: the lab server measures it on its own after experiments end
        measured = ctx.get("pairs")
        if not measured or not measured.get("pairs"):
            return {**out, "status": "서버가 자동 계산 · 아직 결과 없음"}
        when = _t(measured.get("updated"))
        return {**out, "status": f"자동 계산됨{f' · {when:%m-%d %H:%M}' if when else ''} · 진행 현황 그림", "cls": "good"}
    if kind == "experiments":
        names = [str(n) for n in _as_list(action.get("names"))]
        busy = [n for n in names if n in ctx["active"]]
        if busy:
            return {**out, "status": "실행 중" if "running" in {ctx["active"][n] for n in busy} else "대기 중", "cls": "run"}
        left = [n for n in names if n not in ctx.get("finished", set())]
        if names and not left:  # every experiment finished once: its results are on the screens, nothing to queue
            return {**out, "status": "끝남", "cls": "good"}
        share = len(left) / len(names) if names else 1.0
        return {**out, "ok": True, "names": left, "requests": len(left),
                "minutes": float(hours) * 60 * share if hours else None}
    return {**out, "status": str(p.get("status") or "참고")}


def _p1_minutes(ctx: dict[str, Any], name: str) -> float | None:
    """2단계 P1 of a study (about :data:`P1_JOBS` jobs side by side, with the adopted setting or the record's when
    held): a round as long as that setting took before (its earlier P1, else its cross-validation runs), else the
    record's training time times the queue's correction."""

    from .hpo import ABLATION_SUFFIX, round_minutes, setting_minutes

    requests = ctx.get("requests") or []
    tag = "best" if ctx["decided"].get(name) == "adopt" else "cur"
    wall = round_minutes(requests, re.escape(f"{name}{ABLATION_SUFFIX}"))
    wall = setting_minutes(requests, name, tag) if wall is None else wall
    if wall is None:
        fit = _fit(ctx, name)
        wall = None if fit is None else fit * ctx.get("factor", 1.0)
    return None if wall is None else wall * _rounds(ctx, P1_JOBS)


def _fcx_state(action: dict[str, Any], ctx: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    """A forecast comparison proposal (``variants``, optional ``targets`` and ``folds``): per target the runs still to
    queue (``items``), a target waiting while its study runs or its confirmed gain is undecided. A target without a
    study takes its own record setting, seen from a forecast study of another target (``source``)."""

    from .hpo import (
        FCX_REFERENCE,
        FCX_SEEDS,
        FCX_TIME,
        fcx_minutes,
        fcx_name,
        fcx_parts,
        fcx_targets,
    )

    variants = [str(v) for v in _as_list(action.get("variants"))]
    folds: list[int | None] = [int(f) for f in _as_list(action.get("folds"))] or [None]
    fits = [f for f in (_fit(ctx, n) for n, v in ctx["views"].items() if v.get("kind") == "forecast") if f is not None]
    typical = float(np.median(fits)) if fits else None
    rounds = _rounds(ctx, len(FCX_SEEDS))
    requests = ctx.get("requests") or []
    items, free, minutes, waiting = [], [], [], []
    busy = done = 0
    for target in [str(t) for t in _as_list(action.get("targets"))] or fcx_targets():
        tag, study = fcx_setting(target, ctx)
        if tag is None:
            waiting.append(str(study))
            continue
        source = None if study else next((n for n, v in sorted(ctx["views"].items()) if v.get("kind") == "forecast"
                                          and v.get("target") != target and not v.get("replaced_by")), None)
        if not study and not source:
            continue
        names = [fcx_name(target, tag, v, f) for f in folds for v in (FCX_REFERENCE, *variants)]
        todo = [n for n in names if n not in ctx["active"] and n not in ctx["finished"]]
        if not todo:
            busy += any(n in ctx["active"] for n in names)
            done += not any(n in ctx["active"] for n in names)
            continue
        fit = _fit(ctx, study) if study else None
        fit = typical if fit is None else fit
        walls: dict[str, float | None] = {}  # one round of each way, as long as it took before (same target, setting)
        for n in todo:
            free.append(n)
            way = (fcx_parts(n) or {}).get("variant") or FCX_REFERENCE
            if way not in walls:
                walls[way] = fcx_minutes(requests, target, tag, way, study)
            if walls[way] is not None:
                minutes.append(walls[way] * rounds)
            else:
                minutes.append(None if fit is None else fit * FCX_TIME.get(way, 1.0) * rounds * ctx.get("factor", 1.0))
        items.append({"target": target, "tag": tag, "study": study, "source": source, "names": todo})
    # the 1 s reference runs are the same for every variant: two proposals checked together queue them once
    shared = {n: m for n, m in zip(free, minutes) if n.endswith(f"_{FCX_REFERENCE}")}
    return {**_gated_state(free, minutes, len(free), busy, done, waiting, 0, ctx, out, "결정"), "items": items,
            "shared": shared}


def hours_text(minutes: float | None) -> str:
    if minutes is None:
        return "시간 모름"
    if minutes < 90:
        return f"약 {max(1, round(minutes))}분"
    return f"약 {minutes / 60:.0f}시간" if minutes >= 600 else f"약 {minutes / 60:.1f}시간"
