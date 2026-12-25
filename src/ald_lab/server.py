"""The lab server: the HTML report, live, with the 실험 운영 screens able to start experiments.

``ald-lab-server`` (``scripts/lab.sh``) serves the same page ``ald-report`` writes, rebuilt in the background
whenever an experiment finishes, plus a small JSON API the screens use: the screens' live parts (``/api/ops``),
plan a request (job count, time estimate, YAML), queue it with a 10 s undo window, reorder or take requests out,
decide on a study (채택 · 보류 · 다시 확인), queue the proposals of an experiment-end report and leave notes
(``/api/decisions`` returns them). Training itself runs in the queue worker (:mod:`ald_lab.launch`), never
in this process. Standard library only.

It listens on 127.0.0.1 by default (reach it through an SSH tunnel); ``ALD_LAB_HOST=0.0.0.0`` opens it to the
network. Requests that change something need the ``X-Requested-With: ald-lab`` header, which a page from another
site cannot send without permission.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

from . import board, launch
from .paths import LabPaths, resolve_paths

REBUILD_CHECK_SECONDS = 15
HPO_PAGE_SECONDS = 5.0  # the 극한 탐색 panel is computed at most once in this many seconds
OPS_SECONDS = 5.0  # the 실험 운영 screens' live parts likewise
RECHECK_SEEDS = (45, 46)  # 다시 확인: two more seeds on the same five folds
REPORT_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.(txt|log)$")  # result files under work/reports/, no folders
REPORT_MAX_BYTES = 8_000_000
TASK_NAMES = {"forecast": "미래값 예측", "virtual_sensor": "가상 센서", "thickness": "두께 예측"}
LOADING = ("<!doctype html><html lang='ko'><meta charset='utf-8'><meta http-equiv='refresh' content='5'>"
           "<body style='font:15px sans-serif;padding:40px;background:#111;color:#eee'>보고서를 만드는 중입니다… "
           "(실험이 많으면 1분 정도 걸립니다. 5초마다 새로 고칩니다)</body></html>")


class Lab:
    """Report cache, cumulative records cache and the API behind the handler."""

    def __init__(self, paths: LabPaths, *, examples: bool = True) -> None:
        self.paths = paths
        self.examples = examples
        self.html: str | None = None
        self.built_at = 0.0
        self.build_error = ""
        self._signature: float | None = None
        self._ledger: tuple[float, Any] | None = None
        self._lock = threading.Lock()
        self._building = False
        self._hpo_lock = threading.Lock()
        self._hpo_page: tuple[float, str] | None = None
        self._ops_lock = threading.Lock()
        self._ops: tuple[float, dict[str, Any]] | None = None
        self._pairs_signature: float | None = None
        self._pairs_busy = False

    # -- report ---------------------------------------------------------------------------------------------
    def signature(self) -> float:
        root = self.paths.work_root
        patterns = [("experiments", "*/*/summary.json"), ("experiments", "*/*/test_summary.csv"),
                    ("packages", "*/package.json"), ("data_overview", "*.json")]
        times = [p.stat().st_mtime for sub, pattern in patterns for p in (root / sub).glob(pattern)]
        config = Path(launch.PROJECT_ROOT) / "configs"
        times += [p.stat().st_mtime for p in [*config.glob("*/*.yaml"), *(config / "plan" / "reports").glob("*.yaml")]]
        return max(times, default=0.0)

    def rebuild(self) -> None:
        with self._lock:
            if self._building:
                return
            self._building = True
        try:
            from .report.collect import collect
            from .report.render import render

            signature = self.signature()
            data = collect(self.paths, examples=self.examples)
            self.html = render(data, examples=self.examples, public=not launch_enabled())
            self.built_at, self._signature, self.build_error = time.time(), signature, ""
        except Exception as exc:  # noqa: BLE001 — keep serving the last good page
            self.build_error = f"{type(exc).__name__}: {exc}"
        finally:
            self._building = False

    def watch(self) -> None:
        while True:
            try:
                signature = self.signature()
                if self._signature is None or signature != self._signature:
                    self.rebuild()
                self.refresh_pairs(signature)
            except OSError as exc:  # a file vanishing mid-scan must not stop the watcher
                print(f"보고서 확인 건너뜀: {exc}", flush=True)
            time.sleep(REBUILD_CHECK_SECONDS)

    def refresh_pairs(self, signature: float, *, wait: bool = False) -> None:
        """Keep the 0.5 s pair measurements (``work/hpo/pairs.json``, :mod:`ald_lab.pairs`) current: once at start
        and after each experiment that ends, in the background; units whose prediction files did not change are
        reused. When the other server is refreshing (lock) this one tries again on the next check."""

        if signature == self._pairs_signature or self._pairs_busy:
            return
        self._pairs_busy = True

        def run() -> None:
            from .pairs import refresh

            try:
                if refresh(self.paths) is not None:
                    self._pairs_signature = signature
                    self._ops = None  # the next screen read shows the new numbers
            except Exception as exc:  # noqa: BLE001  (the screens fall back to the estimate)
                self._pairs_signature = signature  # not again until another experiment ends
                print(f"0.5초 조합 계산 건너뜀: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            finally:
                self._pairs_busy = False

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        if wait:
            thread.join()

    # -- result summaries (work/reports/*.txt, read-only) ----------------------------------------------------
    def report_list(self) -> dict[str, Any]:
        """The result files the summaries wrote, newest first, and the last automatic run (launch.run_result_scripts)."""

        root = self.paths.work_root / "reports"
        files = sorted((p for p in root.glob("*") if REPORT_NAME.match(p.name) and p.is_file()),
                       key=lambda p: p.stat().st_mtime, reverse=True) if root.is_dir() else []
        status = launch.results_status_path(self.paths.work_root)
        return {"files": [{"name": p.name, "bytes": p.stat().st_size,
                           "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))}
                          for p in files],
                "results": json.loads(status.read_text(encoding="utf-8")) if status.is_file() else None}

    def report_text(self, name: str) -> str | None:
        """One result file by name (no folders); the view-only address masks server paths as the page does."""

        path = self.paths.work_root / "reports" / name
        if REPORT_NAME.match(name) and name.startswith("hpo_") and name.endswith(".txt"):
            try:  # a running study's report, written now from its journal (older runs write it only at the end)
                from . import hpo

                hpo.refresh_report(self.paths, name[len("hpo_"):-len(".txt")])
            except Exception as exc:  # noqa: BLE001  (optuna missing, journal being written: serve what is there)
                print(f"hpo report {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if not REPORT_NAME.match(name) or not path.is_file() or path.stat().st_size > REPORT_MAX_BYTES:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        if not launch_enabled():
            for raw, label in ((self.paths.work_root, "<work>"), (launch.PROJECT_ROOT, "<ald-lab>"),
                               (self.paths.data_root, "<data>"), (Path.home(), "<home>")):
                if raw:
                    text = text.replace(str(raw), label)
        return text

    def ledger(self):
        from .ledger import collect_ledger

        root = self.paths.work_root / "experiments"
        stamp = max([p.stat().st_mtime for p in root.glob("*/*/jobs/*")] + [p.stat().st_mtime for p in root.glob("*/*/*.csv")]
                    + [0.0])
        if self._ledger is None or self._ledger[0] != stamp:
            self._ledger = (stamp, collect_ledger(self.paths.work_root))
        return self._ledger[1]

    # -- API ------------------------------------------------------------------------------------------------
    def meta(self) -> dict[str, Any]:
        from .stages import EXPLORE_SEEDS, EXPLORE_TRAIN, FULL_SEEDS, REPRESENTATIVE

        bases = []
        for b in launch.base_configs():
            doc = b["doc"]
            names = [m["name"] if isinstance(m, dict) else m for m in doc.get("models") or []]
            bases.append({
                "name": b["name"], "task": b["task"], "description": b["description"], "targets": list(doc["targets"]),
                "models": names, "input_sets": [s for s in launch.base_input_sets(doc) if s in launch.INPUT_SET_NAMES],
                "window": (doc.get("window") or {}).get("context_seconds") if b["task"] != "thickness" else None,
                "seeds": list(doc.get("seeds") or [42]), "train": dict(doc.get("train") or {}),
                "defaults": {m: launch.base_model_values(doc, m) for m in launch.MODELS_BY_TASK[b["task"]]},
            })
        from .models.cards import model_card

        space = {task: {m: [{"key": p.key, "label": p.label, "kind": p.kind, "default": p.default,
                             "choices": [str(c) for c in p.choices], "help": p.help}
                            for p in launch.param_space(task, m)] for m in models}
                 for task, models in launch.MODELS_BY_TASK.items()}
        names = [b["name"] for b in bases]
        return {
            "bases": bases, "space": space, "models_by_task": {k: list(v) for k, v in launch.MODELS_BY_TASK.items()},
            "model_names": {m: model_card(m)["name"] for ms in launch.MODELS_BY_TASK.values() for m in ms},
            "input_sets": launch.INPUT_SET_NAMES, "task_names": TASK_NAMES,
            "baselines": {"forecast": "현재값 유지", "virtual_sensor": "레시피 평균", "thickness": "학습 평균"},
            "train_fields": [{"key": p.key, "label": p.label, "default": p.default, "choices": [str(c) for c in p.choices]}
                             for p in launch.TRAIN_FIELDS],
            "gpus": meta_gpus(), "gpu_setting": self.gpus({}),
            "default_base": "g1_forecast_params" if "g1_forecast_params" in names else names[0],
            "run_enabled": launch_enabled(),
            "explore": {task: {"targets": list(targets)} for task, targets in REPRESENTATIVE.items()},
            "explore_seeds": list(EXPLORE_SEEDS), "explore_train": dict(EXPLORE_TRAIN), "full_seeds": list(FULL_SEEDS),
        }

    def plan(self, form: dict[str, Any]) -> dict[str, Any]:
        from .ledger import estimate_parts

        docs = launch.docs_from_form(form)
        jobs = [j.to_dict() for doc in docs for j in launch.plan_jobs(doc)]
        if not jobs:
            raise launch.LaunchError("돌릴 작업이 없습니다")
        trained = [j for j in jobs if j["model"] in (form.get("models") or {})]
        devices = gpu_count(self.gpus(form))
        warnings = []
        busy = self.busy_runs()
        if busy:
            warnings.append("터미널에서 실행 중인 실험이 있어 GPU를 함께 사용하게 됩니다: " + ", ".join(busy))
        modes = {str(j["params"].get("channel_mode")) for j in trained if j["model"] == "patchtst"}
        if "independent" in modes:
            warnings.append("신호 처리 independent(신호별 독립)는 대상 신호의 과거만 보고 다른 입력은 쓰지 않습니다. 신호 수 × batch "
                            "크기만큼 한 번에 계산해 GPU 메모리(24 GB)를 넘을 수 있습니다. 비교가 목적이 아니면 mixing만 쓰세요.")
        text, basis = estimate_parts(self.ledger(), jobs, docs[0]["task"], devices)
        return {"jobs": len(jobs), "combos": len({(j["label"], j["input_set"]) for j in trained}),
                "experiments": len(docs), "estimate": text, "estimate_basis": basis,
                "yaml": "\n---\n".join(yaml.safe_dump(d, allow_unicode=True, sort_keys=False) for d in docs),
                "warnings": warnings}

    def busy_runs(self) -> list[str]:
        """Experiments being written to now that the queue did not start (e.g. run_all.sh in a terminal)."""

        queued = {r.get("exp_dir") for r in launch.list_requests(self.paths.work_root) if r.get("status") == "running"}
        now, out = time.time(), []
        for run in (self.paths.work_root / "experiments").glob("*/*"):
            if not run.is_dir() or (run / "summary.json").is_file() or str(run) in queued:
                continue
            if now - max([run.stat().st_mtime] + [p.stat().st_mtime for p in run.glob("jobs/*")]) < 600:
                out.append(f"{run.parent.name}/{run.name}")
        return out

    def submit(self, form: dict[str, Any]) -> dict[str, Any]:
        docs = launch.docs_from_form(form)
        records = launch.submit_docs(self.paths.work_root, docs, gpus=self.gpus(form),
                                     report=bool(form.get("report")), data_root=self.paths.data_root, source="dashboard",
                                     smoke=bool(form.get("smoke")), hold_seconds=self.hold(form))
        return {"ids": [r["id"] for r in records]}

    @staticmethod
    def yaml_docs(text: str) -> list[dict[str, Any]] | None:
        """The experiments of a pasted YAML (``configs/experiments`` format, several separated by ``---``), or None
        when the text is not YAML experiments (a markdown plan)."""

        if text.lstrip().startswith(("#", "|")) and "\n|" in text:
            return None
        try:
            docs = [d for d in yaml.safe_load_all(text) if d is not None]
        except yaml.YAMLError:
            return None
        if not docs or not all(isinstance(d, dict) for d in docs):
            return None
        if not all(("models" in d and "targets" in d) or launch.is_study_doc(d) for d in docs):
            return None
        return docs

    def plan_file(self, form: dict[str, Any]) -> dict[str, Any]:
        """Every request of a markdown plan (:mod:`ald_lab.planfile`) or of experiment YAML, each planned like the
        form."""

        from .planfile import read_plan

        text = str(form.get("text") or "")
        docs = self.yaml_docs(text)
        if docs is not None:
            return self.plan_yaml(docs)
        items = []
        for item in read_plan(text, gpus=self.gpus(form)):
            row = {"title": item["title"], "problems": item["problems"], "ignored": item["ignored"], "ok": False}
            if item["form"] is not None and not item["problems"]:
                f = item["form"]
                row.update(memo=f["memo"], base=f["base"], targets=len(f["targets"]), gpus=f["gpus"])
                try:
                    row.update(self.plan(f), ok=True)
                    row.pop("yaml", None)
                except launch.LaunchError as exc:
                    row["problems"] = [str(exc)]
            items.append(row)
        return {"items": items, "jobs": sum(i.get("jobs", 0) for i in items if i["ok"])}

    def plan_yaml(self, docs: list[dict[str, Any]]) -> dict[str, Any]:
        from .ledger import estimate_parts

        devices = gpu_count(self.gpus({}))
        items = []
        for doc in docs:
            title = str(doc.get("name") or "이름 없음")
            row = {"title": title, "problems": [], "ignored": [], "ok": False, "memo": str(doc.get("description") or ""),
                   "base": "YAML", "targets": len(doc.get("targets") or []), "gpus": ""}
            if launch.is_study_doc(doc):
                row["problems"] = ["극한 탐색 설정은 '극한 탐색' 탭에서 넣습니다 (configs/hpo)"]
            elif not doc.get("name") or not doc.get("task"):
                row["problems"] = ["name과 task가 있어야 합니다"]
            else:
                try:
                    jobs = [j.to_dict() for j in launch.plan_jobs(doc)]
                    text, basis = estimate_parts(self.ledger(), jobs, doc["task"], devices)
                    row.update(ok=True, jobs=len(jobs), estimate=text, estimate_basis=basis, warnings=[])
                except launch.LaunchError as exc:
                    row["problems"] = [str(exc)]
            items.append(row)
        return {"items": items, "jobs": sum(i.get("jobs", 0) for i in items if i["ok"]), "yaml": True}

    def submit_file(self, form: dict[str, Any]) -> dict[str, Any]:
        """Queue every request of a markdown plan or of experiment YAML in the order written — none if any of them
        has a problem."""

        from .planfile import read_plan

        text = str(form.get("text") or "")
        docs = self.yaml_docs(text)
        if docs is not None:
            bad = [i["title"] + ": " + " · ".join(i["problems"]) for i in self.plan_yaml(docs)["items"] if not i["ok"]]
            if bad:
                raise launch.LaunchError("문제가 있는 실험이 있어 대기열에 넣지 않았습니다: " + " / ".join(bad))
            records = launch.submit_docs(self.paths.work_root, docs, gpus=self.gpus(form), report=True,
                                         data_root=self.paths.data_root, source="dashboard", hold_seconds=self.hold(form))
            return {"ids": [r["id"] for r in records], "requests": len(records)}
        items = read_plan(text, gpus=self.gpus(form))
        if not items:
            raise launch.LaunchError("기준 실험 줄이 있는 실험을 찾지 못했습니다")
        bad = [f"{i['title']}: {' · '.join(i['problems'])}" for i in items if i["form"] is None or i["problems"]]
        if bad:
            raise launch.LaunchError("문제가 있는 실험이 있어 대기열에 넣지 않았습니다: " + " / ".join(bad))
        for item in items:  # check all before queueing any
            launch.docs_from_form(item["form"])
        ids = []
        for item in items:
            ids += self.submit({**item["form"], "undo": form.get("undo")})["ids"]
        return {"ids": ids, "requests": len(items)}

    def stage(self, step: int, form: dict[str, Any]) -> dict[str, Any]:
        from .stages import (
            patchtst_first,
            search_ranking,
            stage2_configs,
            stage3_config,
        )

        task = form.get("task")
        if task not in ("forecast", "virtual_sensor"):
            raise launch.LaunchError(f"알 수 없는 과제입니다: {task}")
        seeds = [int(x) for x in str(form.get("seeds") or "42,43").replace(";", ",").split(",") if x.strip()]
        base, records = launch.stage_base(task), self.ledger()
        if step == 2:
            docs = stage2_configs(search_ranking(records, task), base, k=int(form.get("k") or 3), seeds=seeds)
            if not docs:
                raise launch.LaunchError("1단계 탐색 결과가 아직 없습니다")
        else:
            doc = stage3_config(patchtst_first(records, task), base, seeds=seeds)
            if doc is None:
                raise launch.LaunchError("대안이 필요한 대상이 없습니다")
            docs = [doc]
        records = launch.submit_docs(self.paths.work_root, docs, gpus=self.gpus(form),
                                     report=bool(form.get("report", True)), data_root=self.paths.data_root,
                                     source="dashboard", hold_seconds=self.hold(form))
        return {"ids": [r["id"] for r in records]}

    # -- 극한 탐색 (ald-hpo studies) ---------------------------------------------------------------------------
    def hpo_submit(self, form: dict[str, Any]) -> dict[str, Any]:
        records = launch.submit_studies(self.paths.work_root, [str(n) for n in form.get("names") or []],
                                        gpus=self.gpus(form), report=bool(form.get("report", True)),
                                        data_root=self.paths.data_root, source="dashboard", hold_seconds=self.hold(form))
        return {"ids": [r["id"] for r in records]}

    def hpo_reference(self) -> dict[str, Any]:
        """The current settings' seed mean ± SD for every reference experiment the studies name (no training)."""

        from . import hpo

        pairs = []
        for path in hpo.study_files():
            spec = hpo.load_study(path)
            if spec.enqueue_from:
                pair = (str(spec.enqueue_from["experiment"]), str(spec.enqueue_from.get("metric", spec.objective)))
                if pair not in pairs:
                    pairs.append(pair)
        if not pairs:
            raise launch.LaunchError("기준 실험을 가리키는 탐색이 없습니다 (enqueue_from)")
        done = []
        for experiment, metric in pairs:
            code = hpo.main(["reference", "--experiment", experiment, "--metric", metric,
                             "--work-root", str(self.paths.work_root)])
            if code == 0:
                done.append(f"{experiment} ({metric})")
        return {"experiments": done}

    def hpo_top(self, form: dict[str, Any]) -> dict[str, Any]:
        from . import hpo

        name = str(form.get("name") or "")
        files = {p.stem: p for p in hpo.study_files()}
        if name not in files:
            raise launch.LaunchError(f"탐색 설정이 없습니다: {name}")
        seeds = [int(x) for x in str(form.get("seeds") or "42,43,44").replace(";", ",").split(",") if x.strip()]
        gpus = self.gpus(form)
        docs = hpo.top_configs(files[name], self.paths, k=int(form.get("k") or 5), seeds=seeds)
        records = launch.submit_docs(self.paths.work_root, docs, gpus=gpus, report=True,
                                     data_root=self.paths.data_root, source="dashboard", hold_seconds=self.hold(form))
        per_job = hpo.full_trial_minutes(hpo.load_study(files[name]), self.paths)
        for doc, record in zip(docs, records):  # so the queue can show when what follows will start
            if per_job:
                jobs = len(doc["models"]) * len(doc["seeds"])
                launch.update_request(launch.queue_dir(self.paths.work_root) / record["id"],
                                      estimate_minutes=round(per_job * -(-jobs // hpo._workers(gpus)), 2))
        return {"ids": [r["id"] for r in records]}

    def cv_active(self) -> set[str]:
        """Studies whose cross-validation check is waiting or running in the queue."""

        from . import hpo

        out = set()
        for q in launch.list_requests(self.paths.work_root):
            if q.get("status") in ("queued", "running"):
                kind, study = hpo.request_label(q)
                if kind == "교차검증 확인" and study:
                    out.add(study)
        return out

    def cv_queue(self, names: list[str], gpus: str, *, seeds: list[int] | None = None,
                 hold: float = 0) -> dict[str, Any]:
        """Queue the cross-validation checks of the named studies: the current and the best setting on 5 folds each
        (10 requests a study). The record is collected once for all of them, so even eleven studies take seconds.
        A study whose check already waits or runs is skipped (``seeds`` given: a re-check with more seeds is
        allowed); one that cannot build its check is skipped with the reason."""

        from . import hpo

        files = {p.stem: p for p in hpo.study_files()}
        unknown = [n for n in names if n not in files]
        if unknown:
            raise launch.LaunchError("탐색 설정이 없습니다: " + ", ".join(unknown))
        active = self.cv_active()
        ledger, requests = self.ledger(), self.requests_all()
        built, skipped = [], []
        for name in names:
            if name in active:
                skipped.append(f"{name}: 교차검증이 이미 대기열에 있습니다")
                continue
            try:
                spec = hpo.load_study(files[name])
                docs = _planned(hpo.cv_check_docs(spec, self.paths, seeds=seeds, ledger=ledger))
            except ValueError as exc:  # StudyError, LaunchError: this study only
                skipped.append(_named(name, exc))
                continue
            row = hpo.record_run(spec, self.paths, ledger=ledger) or {}
            built.append((name, docs, row, {t: hpo.setting_minutes(requests, name, t) for t in ("cur", "best")}))
        if not built:
            raise launch.LaunchError("넣을 교차검증이 없습니다" + (": " + " / ".join(skipped) if skipped else ""))
        return {"ids": self.submit_checks(built, gpus, hold), "studies": [b[0] for b in built], "skipped": skipped}

    def requests_all(self) -> list[dict[str, Any]]:
        """Every request, the ones taken off the list too (they ran): what the measured run times are read from."""

        return launch.list_requests(self.paths.work_root, include_hidden=True)

    def estimate(self, record: dict[str, Any], *, wall: float | None, fit: Any, rounds: int, factor: float = 1.0) -> None:
        """Write a queued request's expected minutes: ``rounds`` rounds as long as the same setting took before
        (``wall``, marked so the queue takes it as it is), else the record's training time (``fit``, the queue
        corrects it by how long finished requests took against their estimates)."""

        folder = launch.queue_dir(self.paths.work_root) / record["id"]
        if wall is not None:
            launch.update_request(folder, estimate_minutes=round(float(wall) * rounds, 2), estimate_wall=True)
        elif fit is not None and math.isfinite(float(fit)):
            launch.update_request(folder, estimate_minutes=round(float(fit) * factor * rounds, 2))

    def submit_checks(self, built: list[tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, float | None]]],
                      gpus: str, hold: float) -> list[str]:
        """Queue fold experiments (교차검증, 설정 전파), each with its expected time: the seeds train side by side,
        each setting as long as it took before (``built``'s last item, per tag), else about one record training."""

        from . import hpo

        records = launch.submit_docs(self.paths.work_root, [d for b in built for d in b[1]], gpus=gpus,
                                     report=False, data_root=self.paths.data_root, source="dashboard",
                                     hold_seconds=hold)
        place = 0
        for _, docs, row, walls in built:
            for doc in docs:
                record = records[place]
                place += 1
                self.estimate(record, wall=walls.get(str(doc["name"]).rsplit("_", 1)[-1]), fit=row.get("fit_minutes"),
                              rounds=-(-len(doc["seeds"]) // hpo._workers(gpus)))
        return [r["id"] for r in records]

    def active_names(self) -> set[str]:
        return {str(q.get("name")) for q in launch.list_requests(self.paths.work_root, include_hidden=True)
                if q.get("status") in ("queued", "running") and not q.get("undone")}

    def spread_queue(self, names: list[str], gpus: str, *, seeds: list[int] | None = None,
                     hold: float = 0) -> dict[str, Any]:
        """Queue 설정 전파 checks (names ``<study>_sp_<target>``): the study's adopted setting against the target's own
        record on the 5 folds (10 requests a target), the record collected once for all. A target whose check waits
        or runs is skipped, and so is one whose record or study cannot build it (with the reason)."""

        from . import hpo

        files = {p.stem: p for p in hpo.study_files()}
        active = self.active_names()
        ledger, requests = self.ledger(), self.requests_all()
        built, skipped = [], []
        for name in names:
            parts = hpo.spread_parts(name)
            if not parts or parts["fold"] is not None or parts["source"] not in files:
                skipped.append(f"{name}: 설정을 가져올 탐색을 찾지 못했습니다")
                continue
            if any(n.startswith(f"{parts['name']}_cv") for n in active):
                skipped.append(f"{name}: 설정 전파가 이미 대기열에 있습니다")
                continue
            try:
                source = hpo.load_study(files[parts["source"]])
                docs = _planned(hpo.spread_docs(source, parts["target"], self.paths, seeds=seeds, ledger=ledger))
                row = hpo.record_run(hpo.spread_spec(source, parts["target"]), self.paths, ledger=ledger) or {}
            except ValueError as exc:  # StudyError, LaunchError: this target only
                skipped.append(_named(name, exc))
                continue
            walls = {t: hpo.setting_minutes(requests, parts["name"], t) for t in ("cur", "best")}
            if walls["best"] is None:  # the new setting is the study's: as long as it took on the study's own target
                walls["best"] = hpo.setting_minutes(requests, parts["source"], "best")
            built.append((parts["name"], docs, row, walls))
        if not built:
            raise launch.LaunchError("넣을 설정 전파가 없습니다" + (": " + " / ".join(skipped) if skipped else ""))
        return {"ids": self.submit_checks(built, gpus, hold), "names": [b[0] for b in built], "skipped": skipped}

    def ablation_queue(self, names: list[str], gpus: str, *, hold: float = 0) -> dict[str, Any]:
        """Queue 2단계 P1 of the named studies: one request each (the record's input set and the same set without
        each signal group, seeds 42 and 43) with the adopted setting, or the record's when the study was held."""

        from . import hpo

        files = {p.stem: p for p in hpo.study_files()}
        decided = {k: e["kind"] for k, e in board.current_decisions(board.decision_log(self.paths.work_root)).items()}
        active = self.active_names()
        ledger, requests = self.ledger(), self.requests_all()
        docs, rows, walls, skipped = [], [], [], []
        for name in names:
            if name not in files:
                skipped.append(f"탐색 설정이 없습니다: {name}")
                continue
            if f"{name}{hpo.ABLATION_SUFFIX}" in active:
                skipped.append(f"{name}: 신호 묶음 빼기가 이미 대기열에 있습니다")
                continue
            if decided.get(name) not in ("adopt", "hold"):
                skipped.append(f"{name}: 채택이나 보류를 먼저 정해 주세요")
                continue
            try:
                spec = hpo.load_study(files[name])
                docs += _planned([hpo.ablation_doc(spec, self.paths, use_best=decided[name] == "adopt",
                                                         ledger=ledger)])
            except ValueError as exc:  # StudyError, LaunchError: this study only
                skipped.append(_named(name, exc))
                continue
            rows.append(hpo.record_run(spec, self.paths, ledger=ledger) or {})
            # a round as long as the setting took before: its earlier P1, else its cross-validation runs
            wall = hpo.round_minutes(requests, re.escape(f"{name}{hpo.ABLATION_SUFFIX}"))
            walls.append(hpo.setting_minutes(requests, name, "best" if decided[name] == "adopt" else "cur")
                         if wall is None else wall)
        if not docs:
            raise launch.LaunchError("넣을 신호 묶음 빼기가 없습니다" + (": " + " / ".join(skipped) if skipped else ""))
        records = launch.submit_docs(self.paths.work_root, docs, gpus=gpus, report=False, data_root=self.paths.data_root,
                                     source="dashboard", hold_seconds=hold)
        for record, row, wall in zip(records, rows, walls):  # the jobs share the GPUs; the baseline job is short
            self.estimate(record, wall=wall, fit=row.get("fit_minutes"),
                          rounds=-(-max(1, int(record.get("n_jobs") or 1) - 1) // hpo._workers(gpus)))
        return {"ids": [r["id"] for r in records], "studies": [d["name"] for d in docs], "skipped": skipped}

    def fcx_queue(self, items: list[dict[str, Any]], gpus: str, *, hold: float = 0) -> dict[str, Any]:
        """Queue forecast comparison runs (2단계 P3, 3단계 N2; ``items`` from :func:`board.proposal_state`: per target
        the setting, its study or the forecast study it is seen from, and the run names still to queue): the study's
        adopted setting (``best``) or the target's record setting (``cur``). A run already waiting is skipped, so the
        1 s reference two proposals share is queued once."""

        from . import hpo

        files = {p.stem: p for p in hpo.study_files()}
        active = self.active_names()
        ledger, requests = self.ledger(), self.requests_all()
        docs, fits, walls, skipped = [], [], [], []
        for item in items:
            target, tag = str(item["target"]), str(item["tag"])
            wanted: dict[int | None, list[str]] = {}
            for name in item.get("names") or []:
                parts = hpo.fcx_parts(name)
                if parts and parts["target"] == target and parts["tag"] == tag and name not in active:
                    wanted.setdefault(parts["fold"], []).append(parts["variant"])
            if not wanted:
                skipped.append(f"{board.short_target(target)}: 이미 대기열에 있습니다")
                continue
            try:
                if item.get("study"):
                    spec = hpo.load_study(files[str(item["study"])])
                else:  # no study of its own: its record setting, the data conditions of its record run
                    spec = hpo.spread_spec(hpo.load_study(files[str(item.get("source"))]), target)
                built = []
                for fold, variants in wanted.items():
                    built += _planned(hpo.fcx_docs(spec, self.paths, variants=variants, use_best=tag == "best",
                                                   folds=[fold] if fold else None, ledger=ledger))
                row = hpo.record_run(spec, self.paths, ledger=ledger) or {}
            except (KeyError, ValueError) as exc:  # StudyError, LaunchError: this target only
                skipped.append(_named(board.short_target(target), exc))
                continue
            docs += built
            fits += [row.get("fit_minutes")] * len(built)
            measured: dict[str, float | None] = {}  # a round of each way, as long as it took before
            for doc in built:
                way = str((doc.get("fcx") or {}).get("variant"))
                if way not in measured:
                    measured[way] = hpo.fcx_minutes(requests, target, tag, way, item.get("study"))
                walls.append(measured[way])
        if not docs:
            raise launch.LaunchError("넣을 미래값 비교가 없습니다" + (": " + " / ".join(skipped) if skipped else ""))
        records = launch.submit_docs(self.paths.work_root, docs, gpus=gpus, report=False, data_root=self.paths.data_root,
                                     source="dashboard", hold_seconds=hold)
        for record, doc, fit, wall in zip(records, docs, fits, walls):  # the seeds train side by side
            self.estimate(record, wall=wall, fit=fit, rounds=-(-len(doc["seeds"]) // hpo._workers(gpus)),
                          factor=hpo.FCX_TIME.get(str((doc.get("fcx") or {}).get("variant")), 1.0))
        return {"ids": [r["id"] for r in records], "names": [d["name"] for d in docs], "skipped": skipped}

    def hpo_cvcheck(self, form: dict[str, Any]) -> dict[str, Any]:
        """Queue the cross-validation check of one finished study: the current and the best setting on 5 folds."""

        seeds = [int(x) for x in str(form.get("seeds") or "").replace(";", ",").split(",") if x.strip()] or None
        out = self.cv_queue([str(form.get("name") or "")], self.gpus(form), seeds=seeds, hold=self.hold(form))
        if out["skipped"] and not out["ids"]:
            raise launch.LaunchError(out["skipped"][0])
        return out

    def hpo_cvcheck_all(self, form: dict[str, Any]) -> dict[str, Any]:
        """Queue the cross-validation check of every study with a confirmed gain and no check yet, in one go."""

        from . import hpo

        names = hpo.cv_candidates(hpo.studies_status(self.paths)["rows"])
        if not names:
            raise launch.LaunchError("교차검증할 확정 개선이 없습니다 (상위 5개 확정이 기록을 넘은 탐색이 없거나 이미 넣었습니다)")
        return self.cv_queue(names, self.gpus(form), hold=self.hold(form))

    def queue_next(self, form: dict[str, Any]) -> dict[str, Any]:
        return {"priority": launch.move_to_front(self.paths.work_root, str(form.get("id") or ""))}

    def hpo_fragment(self, max_age: float = HPO_PAGE_SECONDS) -> str:
        """The 극한 탐색 panel, computed by one request at a time: pages polling every 10 s (several browsers, or a
        slow moment on the server) share the last result instead of piling up computations."""

        from .report.lab import hpo_html

        with self._hpo_lock:
            if self._hpo_page and time.time() - self._hpo_page[0] < max_age:
                return self._hpo_page[1]
            page = hpo_html(self.paths, live=launch_enabled())
            self._hpo_page = (time.time(), page)
            return page

    def hpo_changed(self) -> None:
        """Forget the cached panels after a button changed the queue, so the next poll shows it."""

        self._hpo_page = None
        self._ops = None

    def hpo_refcheck(self, form: dict[str, Any]) -> dict[str, Any]:
        """Queue the reproduction experiment of a study's current setting (record seeds + the study's seed)."""

        from . import hpo

        name = str(form.get("name") or "")
        files = {p.stem: p for p in hpo.study_files()}
        if name not in files:
            raise launch.LaunchError(f"탐색 설정이 없습니다: {name}")
        spec = hpo.load_study(files[name])
        try:
            doc, record = hpo.refcheck_doc(spec, self.paths)
        except hpo.StudyError as exc:
            raise launch.LaunchError(str(exc)) from exc
        gpus = self.gpus(form)
        records = launch.submit_docs(self.paths.work_root, [doc], gpus=gpus, report=True,
                                     data_root=self.paths.data_root, source="dashboard", hold_seconds=self.hold(form))
        if record.get("fit_minutes"):  # seeds train side by side, one per GPU
            launch.update_request(launch.queue_dir(self.paths.work_root) / records[0]["id"],
                                  estimate_minutes=round(record["fit_minutes"] * -(-len(doc["seeds"]) // hpo._workers(gpus)), 1))
        folder = hpo.study_dir(self.paths, name)
        folder.mkdir(parents=True, exist_ok=True)
        hpo._write_json(folder / "refcheck.json", record)
        return {"ids": [r["id"] for r in records], "seeds": doc["seeds"]}

    def hpo_requeue(self, form: dict[str, Any]) -> dict[str, Any]:
        from . import hpo

        name = str(form.get("name") or "")
        files = {p.stem: p for p in hpo.study_files()}
        if name not in files:
            raise launch.LaunchError(f"탐색 설정이 없습니다: {name}")
        return {"queued": hpo.enqueue_reference(hpo.load_study(files[name]), self.paths)}


    # -- 실험 운영 screens (report/ops.py) ------------------------------------------------------------------------
    def gpus(self, form: dict[str, Any]) -> str:
        """The GPUs a new request uses: the form's, else the page-wide setting (top bar), else auto."""

        value = str(form.get("gpus") or "").strip()
        if value:
            return board.check_gpus(value)
        return str(board.read_settings(self.paths.work_root).get("gpus") or "auto")

    @staticmethod
    def hold(form: dict[str, Any]) -> float:
        """How long a request queued from the page waits so that 되돌리기 can take it back (``undo`` set)."""

        return float(launch.HOLD_SECONDS) if form.get("undo") else 0.0

    def ops(self, max_age: float = OPS_SECONDS) -> dict[str, Any]:
        """The screens' live parts, computed by one request at a time and shared for a few seconds."""

        from .report import ops

        with self._ops_lock:
            if self._ops and time.time() - self._ops[0] < max_age:
                return self._ops[1]
            doc = ops.payload(ops.gather(self.paths, ledger=self.ledger()), live=launch_enabled())
            self._ops = (time.time(), doc)
            return doc

    def decisions(self) -> dict[str, Any]:
        """What was decided and noted on the page, for the next conversation (read-only)."""

        log = board.decision_log(self.paths.work_root)
        confirmed = board.confirmed_reports(log)
        return {"log": log, "current": board.current_decisions(log), "notes": board.notes(log),
                "reports": [{"id": r["id"], "title": r["title"], "confirmed": confirmed.get(r["id"])}
                            for r in board.load_reports()],
                "past": board.past_decisions(), "settings": board.read_settings(self.paths.work_root)}

    def settings(self, form: dict[str, Any]) -> dict[str, Any]:
        return board.write_settings(self.paths.work_root, gpus=form.get("gpus"))

    def decide(self, form: dict[str, Any]) -> dict[str, Any]:
        """채택 · 보류 · 다시 확인 (two more seeds on the same folds) of a study or of a 설정 전파 target
        (``<study>_sp_<target>``), or ``withdraw`` (되돌리기) of the latest decision on a target."""

        from . import hpo

        kind, target = str(form.get("kind") or ""), str(form.get("target") or "")
        if kind == "withdraw":
            return {"entry": board.add_decision(self.paths.work_root, "withdraw", target)}
        if kind not in board.STUDY_DECISIONS:
            raise launch.LaunchError(f"알 수 없는 결정입니다: {kind}")
        studies = {p.stem for p in hpo.study_files()}
        spread = hpo.spread_parts(target) if target not in studies else None
        if target not in studies and not (spread and spread["fold"] is None and spread["source"] in studies):
            raise launch.LaunchError(f"탐색 설정이 없습니다: {target}")
        ids: list[str] = []
        if kind == "recheck":
            queue = self.spread_queue if spread else self.cv_queue
            ids = queue([target], self.gpus(form), seeds=list(RECHECK_SEEDS), hold=self.hold(form))["ids"]
        entry = board.add_decision(self.paths.work_root, kind, target, text=str(form.get("text") or ""),
                                   requests=len(ids) or None, ids=ids)
        return {"ids": ids, "entry": entry}

    def note(self, form: dict[str, Any]) -> dict[str, Any]:
        return {"entry": board.add_decision(self.paths.work_root, "note", str(form.get("target") or ""),
                                            text=str(form.get("text") or ""))}

    def experiment_doc(self, name: str) -> dict[str, Any]:
        path = Path(launch.EXPERIMENTS_DIR) / f"{name}.yaml"
        if not re.match(r"^[A-Za-z0-9_.-]+$", name) or not path.is_file():
            raise launch.LaunchError(f"실험 설정이 없습니다: {name}")
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or launch.is_study_doc(doc):
            raise launch.LaunchError(f"실험 설정이 아닙니다: {name}")
        return doc

    def proposals_queue(self, form: dict[str, Any]) -> dict[str, Any]:
        """Queue the checked proposals of an experiment-end report (``configs/plan/reports/``) and keep the report
        as confirmed, with the memo. Nothing checked: only the confirmation is kept (읽었음)."""

        from . import hpo

        rid = str(form.get("report") or "")
        report = next((r for r in board.load_reports() if r["id"] == rid), None)
        if report is None:
            raise launch.LaunchError(f"보고서가 없습니다: {rid}")
        by_id = {p["id"]: p for p in report["proposals"]}
        wanted = [str(i) for i in form.get("ids") or []]
        unknown = [i for i in wanted if i not in by_id]
        if unknown:
            raise launch.LaunchError("보고서에 없는 제안입니다: " + ", ".join(unknown))
        gpus, hold = self.gpus(form), self.hold(form)
        ids: list[str] = []
        done, skipped = [], []
        if wanted:
            log = board.decision_log(self.paths.work_root)
            requests = [q for q in launch.list_requests(self.paths.work_root, include_hidden=True) if not q.get("undone")]
            views = board.study_views(hpo.studies_status(self.paths)["rows"], requests, board.current_decisions(log))
            ctx = board.proposal_context(views, requests, log)
        for pid in wanted:
            p = by_id[pid]
            state = board.proposal_state(p, ctx)
            if not state["ok"]:
                skipped.append(f"{p['title']}: {state['status'] or '지금 넣을 수 없음'}")
                continue
            kind = p["action"]["kind"]
            try:
                if kind == "cv_check":
                    out = self.cv_queue(state["names"], gpus, hold=hold)
                    new, skipped = out["ids"], skipped + out["skipped"]
                elif kind == "spread":
                    out = self.spread_queue(state["names"], gpus, hold=hold)
                    new, skipped = out["ids"], skipped + out["skipped"]
                elif kind == "ablation":
                    out = self.ablation_queue(state["names"], gpus, hold=hold)
                    new, skipped = out["ids"], skipped + out["skipped"]
                elif kind == "fcx":
                    out = self.fcx_queue(state["items"], gpus, hold=hold)
                    new, skipped = out["ids"], skipped + out["skipped"]
                elif kind == "studies":
                    new = [r["id"] for r in launch.submit_studies(
                        self.paths.work_root, state["names"], gpus=gpus, report=False, data_root=self.paths.data_root,
                        source="dashboard", hold_seconds=hold)]
                elif kind == "top":
                    new = [i for n in state["names"] for i in self.hpo_top(
                        {"name": n, "k": 5, "seeds": "42,43,44", "gpus": gpus, "undo": form.get("undo")})["ids"]]
                else:
                    docs = [self.experiment_doc(n) for n in state["names"]]
                    new = [r["id"] for r in launch.submit_docs(
                        self.paths.work_root, docs, gpus=gpus, report=True, data_root=self.paths.data_root,
                        source="dashboard", hold_seconds=hold)]
                    if state.get("minutes") and new:  # the report's hours: the queue's timetable goes on past it
                        for rid_new in new:
                            launch.update_request(launch.queue_dir(self.paths.work_root) / rid_new,
                                                  estimate_minutes=round(float(state["minutes"]) / len(new), 2),
                                                  estimate_note="보고서 제안의 예상 시간")
            except (launch.LaunchError, hpo.StudyError, ValueError) as exc:
                skipped.append(f"{p['title']}: {exc}")
                continue
            ids += new
            done.append({"id": pid, "title": p["title"], "requests": len(new)})
        if wanted and not done:
            raise launch.LaunchError("넣지 못했습니다: " + " / ".join(skipped))
        entry = board.add_decision(self.paths.work_root, "report", f"report:{rid}", text=str(form.get("memo") or ""),
                                   proposals=[d["id"] for d in done], requests=len(ids) or None, ids=ids,
                                   skipped=skipped)
        return {"ids": ids, "done": done, "skipped": skipped, "entry": entry}

    def ids(self, form: dict[str, Any]) -> list[str]:
        values = form.get("ids") or []
        if not isinstance(values, list) or not values:
            raise launch.LaunchError("요청을 하나 이상 고르세요")
        return [str(v) for v in values]


def _planned(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``docs`` once each passed the queue's own check (:func:`launch.plan_jobs`). Checked per study, a batch queues
    the studies that pass and lists the others with the reason; checked all at once, one bad setting kept the whole
    batch out of the queue (12-21: 14 cross-validation checks refused for one study's warmup of 0 epochs)."""

    for doc in docs:
        launch.plan_jobs(doc)
    return docs


def _named(name: str, exc: Exception) -> str:
    text = str(exc)
    return text if text.startswith(name) else f"{name}: {text}"


def meta_gpus() -> list[str]:
    return [g.strip() for g in os.environ.get("GPUS", "0,1,2,3").split(",") if g.strip()]


def gpu_count(gpus: str) -> int:
    """GPUs a request may use: 'auto' is every GPU of the server, 'cpu' counts as one device."""

    return 1 if gpus == "cpu" else len(meta_gpus()) if gpus == "auto" else len(gpus.split(","))


def launch_enabled() -> bool:
    return os.environ.get("ALD_DASHBOARD_RUN", "1") != "0"


def make_handler(lab: Lab) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ald-lab"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet: one line per request is noise
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, doc: Any, status: int = 200) -> None:
            self._send(status, json.dumps(doc, ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _html(self, text: str) -> None:
            self._send(200, text.encode("utf-8"), "text/html; charset=utf-8")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._html(lab.html or LOADING)
                elif url.path == "/api/meta":
                    self._json(lab.meta())
                elif url.path == "/api/status":
                    from .report.render import _git_commit

                    self._json({"built_at": lab.built_at, "error": lab.build_error, "code": _git_commit(),
                                "worker": launch.worker_running(lab.paths.work_root)})
                elif url.path == "/api/ops":
                    self._json(lab.ops())
                elif url.path in ("/api/decisions", "/api/settings"):
                    doc = lab.decisions()
                    self._json(doc if url.path == "/api/decisions" else doc["settings"])
                elif url.path == "/api/fragment/queue":
                    from .report.lab import queue_html

                    self._html(queue_html(lab.paths.work_root, live=launch_enabled()))
                elif url.path == "/api/fragment/hpo":
                    self._html(lab.hpo_fragment())
                elif url.path == "/api/fragment/explore":
                    from .report.lab import explore_html

                    self._html(explore_html(lab.ledger()))
                elif url.path == "/api/fragment/first":
                    from .report.lab import first_html

                    self._html(first_html(lab.ledger(), live=launch_enabled()))
                elif url.path == "/api/reports":
                    self._json(lab.report_list())
                elif url.path == "/api/report":
                    text = lab.report_text((parse_qs(url.query).get("name") or [""])[0])
                    if text is None:
                        self._send(404, "없는 결과 파일입니다".encode("utf-8"), "text/plain; charset=utf-8")
                    else:
                        self._send(200, text.encode("utf-8"), "text/plain; charset=utf-8")
                elif url.path == "/api/log":
                    request_id = (parse_qs(url.query).get("id") or [""])[0]
                    self._send(200, launch.log_tail(lab.paths.work_root, request_id, 80).encode("utf-8"),
                               "text/plain; charset=utf-8")
                else:
                    self._send(404, b"not found", "text/plain")
            except Exception as exc:  # noqa: BLE001 — report it to the page, keep serving
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def do_POST(self) -> None:
            url = urlparse(self.path)
            if self.headers.get("X-Requested-With") != "ald-lab":
                self._json({"error": "허용되지 않은 요청"}, HTTPStatus.FORBIDDEN)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                form = json.loads(self.rfile.read(length) or b"{}")
                lab.hpo_changed()  # a button may change the queue: the next panel poll computes afresh
                if url.path == "/api/plan":
                    self._json(lab.plan(form))
                    return
                if url.path == "/api/plan-file":
                    self._json(lab.plan_file(form))
                    return
                if not launch_enabled():
                    self._json({"error": "이 서버에서는 실행이 꺼져 있습니다 (ALD_DASHBOARD_RUN=0)"})
                    return
                if url.path == "/api/submit":
                    self._json(lab.submit(form))
                elif url.path in ("/api/stage2", "/api/stage3"):
                    self._json(lab.stage(int(url.path[-1]), form))
                elif url.path == "/api/submit-file":
                    self._json(lab.submit_file(form))
                elif url.path == "/api/cancel":
                    self._json({"status": launch.cancel(lab.paths.work_root, str(form.get("id")))})
                elif url.path == "/api/hide":
                    self._json({"status": launch.hide_request(lab.paths.work_root, str(form.get("id")))})
                elif url.path == "/api/hide-finished":
                    self._json({"hidden": launch.hide_finished(lab.paths.work_root)})
                elif url.path == "/api/hpo/submit":
                    self._json(lab.hpo_submit(form))
                elif url.path == "/api/hpo/reference":
                    self._json(lab.hpo_reference())
                elif url.path == "/api/hpo/top":
                    self._json(lab.hpo_top(form))
                elif url.path == "/api/hpo/requeue":
                    self._json(lab.hpo_requeue(form))
                elif url.path == "/api/hpo/refcheck":
                    self._json(lab.hpo_refcheck(form))
                elif url.path == "/api/hpo/cvcheck":
                    self._json(lab.hpo_cvcheck(form))
                elif url.path == "/api/hpo/cvcheck_all":
                    self._json(lab.hpo_cvcheck_all(form))
                elif url.path == "/api/queue/next":
                    self._json(lab.queue_next(form))
                elif url.path == "/api/settings":
                    self._json(lab.settings(form))
                elif url.path == "/api/decide":
                    self._json(lab.decide(form))
                elif url.path == "/api/note":
                    self._json(lab.note(form))
                elif url.path == "/api/proposals/queue":
                    self._json(lab.proposals_queue(form))
                elif url.path == "/api/undo":
                    self._json(launch.undo(lab.paths.work_root, lab.ids(form)))
                elif url.path == "/api/queue/front":
                    self._json({"previous": launch.move_group_to_front(lab.paths.work_root, lab.ids(form))})
                elif url.path == "/api/queue/priorities":
                    priorities = form.get("priorities") or {}
                    if not isinstance(priorities, dict):
                        raise launch.LaunchError("순서 정보를 읽지 못했습니다")
                    self._json({"changed": launch.set_priorities(lab.paths.work_root, priorities)})
                elif url.path == "/api/queue/remove":
                    self._json({"ids": launch.remove(lab.paths.work_root, lab.ids(form))})
                elif url.path == "/api/queue/restore":
                    self._json({"ids": launch.restore(lab.paths.work_root, lab.ids(form))})
                elif url.path == "/api/rebuild":
                    threading.Thread(target=lab.rebuild, daemon=True).start()
                    self._json({"status": "rebuilding"})
                else:
                    self._send(404, b"not found", "text/plain")
            except (launch.LaunchError, ValueError, KeyError) as exc:
                self._json({"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"})
            finally:
                lab.hpo_changed()  # and once more after it, so no poll in between keeps the old queue

    return Handler


def serve(paths: LabPaths, *, host: str, port: int, examples: bool = True) -> None:
    lab = Lab(paths, examples=examples)
    threading.Thread(target=lab.watch, daemon=True).start()
    server = ThreadingHTTPServer((host, port), make_handler(lab))
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    print(f"실험실 대시보드: http://{shown}:{port}  (결과 폴더 {paths.work_root})", flush=True)
    print(f"  밖에서: ssh -L 8501:localhost:{port} <계정>@<서버> -p <SSH 포트> → 노트북 브라우저 http://localhost:8501",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="보고서(HTML)를 실시간으로 띄우고, 하이퍼파라미터 탐색 탭에서 실험을 실행합니다.")
    parser.add_argument("--port", type=int, default=int(os.environ.get("LAB_PORT") or os.environ.get("PORT") or 5273))
    parser.add_argument("--host", default=os.environ.get("ALD_LAB_HOST", "127.0.0.1"))
    parser.add_argument("--no-examples", action="store_true", help="예측 예시·추론 시연 없이 (집계만)")
    parser.add_argument("--work-root")
    args = parser.parse_args(argv)
    serve(resolve_paths(work_root=args.work_root), host=args.host, port=args.port, examples=not args.no_examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
