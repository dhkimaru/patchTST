"""0.5초 조합 실측: the 0.5 s virtual-sensor pair (the cycle model inside the ALD cycles, the full-process model
outside) scored from the saved validation predictions (``predictions_val.parquet``), without retraining.

Units of comparison, each with the current setting (``cur``) and the searched setting (``best``) of both models:

- ``validation``: the split_v2 validation runs. ``cur`` = the study's record jobs (``enqueue_from``; its
  reproduction run when the record kept no predictions), ``best`` = the best label of its top-5 confirmation.
- ``cv1`` … ``cv5``: the cross-validation folds, ``<study>_cv<k>_cur`` and ``<study>_cv<k>_best``.

Every model of a unit is scored on the same windows: those every full-process file has, the in-cycle ones only when
every cycle file has them too (settings differ in window length, so the first windows of a run differ). Per window
the error is the mean over horizons of ``|pred - true|``; seeds average the window errors (not the predictions: no
ensemble). A pair's error is ``share × in-cycle error + (1 - share) × out-of-cycle error``, so the four combinations
(cycle ``cur``/``best`` × full ``cur``/``best``) follow from four numbers per unit (:func:`combo`).

Every study and 설정 전파 target with cross-validation runs also gets its error per validation run and fold
(current and new setting, over the study's region): whether one fold's result comes from one run (e.g. run 57).

The forecast comparison runs (2단계 P3 and 3단계 N2, ``fcx_<target>_<setting>[_cv<k>]_<variant>``,
:func:`ald_lab.hpo.fcx_docs`) are scored here too, each against its 1 s reference (variant ``1s``, same setting,
seeds and data) on the same windows (:func:`fcx_half`, :func:`fcx_one`):

- 0.5초 원본 and 0.5초 사이클 전용 (P3): on the raw 0.5 s values. A 1 s window that ends with raw row ``r`` and
  forecasts the bin ``h`` seconds ahead is set against the 0.5 s window that ends with the same row ``r`` and
  forecasts raw row ``r + 2h``: both have seen the same rows and look the same time ahead. The raw row that closes
  each 1 s bin is found from the values themselves (the bin's true value is the mean of its two raw rows), so a run
  with a time gap (where the bins restart) is matched too; a window that matches no raw row is left out.
  사이클 전용 is the cycle-only model inside the ALD cycles (window end in a cycle) and the 0.5 s model outside, seed
  by seed.
- 0.5초 원본 on the 1 s values (P3, ``05bin``, :func:`fcx_bins`): the raw rows hold detail no 1 s bin can show, so
  the comparison above also counts what the 1 s grid cannot represent. Here the 0.5 s model forecasts the bin
  instead: the mean of its forecasts from the window ending with ``r`` and the one before it (the bin's two raw
  rows), scored like the 1 s model against the bin's true value. No new runs: the same 0.5 s predictions.
- 미래 step 계획값 (N2): on the 1 s windows both runs have.

Each run's seeds give the spread; a variant differs from the reference when the seed-mean change is beyond
max(5%, twice the larger seed SD), or on the five folds by the adoption rule (four folds or more, and the mean).

Only units whose files changed are recomputed (path, size and modification time of each prediction file). The lab
server refreshes in the background after experiments end (:meth:`ald_lab.server.Lab.watch`); ``ald-hpo pairs``
refreshes at once. Aggregates only (``work/hpo/pairs.json``, ``work/reports/pairs_05s.txt``).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

VERSION = 1
FILE_NAME = "pairs.json"
TEXT_NAME = "pairs_05s.txt"
LOCK_NAME = "pairs.lock"
LOCK_STALE_SECONDS = 3600  # a refresh that died without removing its lock
PREDICTIONS = "predictions_val.parquet"
TAGS = ("cur", "best")
FOLDS = (1, 2, 3, 4, 5)
UNITS = ("validation", *(f"cv{k}" for k in FOLDS))
REGIONS = {"mae": "all", "mae_other": "other", "mae_cycle": "cycle"}  # the windows a study's objective scores
REGION_WORDS = {"all": "전체", "other": "사이클 밖", "cycle": "사이클 안"}
CACHE_FRAMES = 24
FCX_BLOCKS = {"05": "half", "05bin": "bins", "05cyc": "half", "plan": "one"}  # where each is scored against the 1 s runs
# the runs each block reads (the 1 s reference first, then the run that must exist for the block to be scored)
FCX_MEMBERS = (("half", ("1s", "05", "05cyc")), ("bins", ("1s", "05")), ("one", ("1s", "plan")))
FCX_LABELS = {"05": "0.5초 원본", "05bin": "0.5초 원본 (1초 값)", "05cyc": "0.5초 사이클 전용", "plan": "미래 step 계획값"}
FCX_OFFSETS = (0, 1, 2, 3)  # raw rows dropped before a 1 s bin (one per earlier segment of odd length)
FCX_MIN_PCT = 5.0  # a change inside max(5%, 2 seed SD) reads as no difference (the confirmation rule)


# ----------------------------------------------------------------------------- frames

@dataclass
class Frame:
    """One job's validation windows: sorted keys (run code << 32 | row), error (float32) and in-cycle flag."""

    keys: np.ndarray
    err: np.ndarray
    in_cycle: np.ndarray

    @property
    def runs(self) -> np.ndarray:
        return self.keys >> 32


def empty_frame() -> Frame:
    return Frame(np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, bool))


def frame_from(data: pd.DataFrame, code: Callable[[str], int]) -> Frame:
    """A :class:`Frame` from a ``predictions_val`` table (``run_id``, ``row``, ``in_cycle``, ``true_<h>s`` and
    ``pred_<h>s`` per horizon); ``code`` turns a run id into the same integer for every file."""

    preds = [c for c in data.columns if c.startswith("pred_") and f"true_{c[5:]}" in data.columns]
    if not len(data) or not preds or "run_id" not in data or "row" not in data:
        return empty_frame()
    err = np.zeros(len(data))
    for c in preds:
        err += np.abs(data[c].to_numpy(dtype=np.float64) - data[f"true_{c[5:]}"].to_numpy(dtype=np.float64))
    err /= len(preds)
    run = data["run_id"]
    if not isinstance(run.dtype, pd.CategoricalDtype):
        run = run.astype(str).astype("category")
    local = run.cat.codes.to_numpy()
    table = np.array([code(str(c)) for c in run.cat.categories], dtype=np.int64)
    ok = (local >= 0) & np.isfinite(err)
    runs = table[local[ok]] if len(table) else np.zeros(0, np.int64)
    keys, first = np.unique((runs << 32) | data["row"].to_numpy(dtype=np.int64)[ok], return_index=True)
    flags = (data["in_cycle"].to_numpy(dtype=bool)[ok] if "in_cycle" in data
             else np.zeros(int(ok.sum()), dtype=bool))
    return Frame(keys, err[ok][first].astype(np.float32), flags[first])


class FrameCache:
    """Prediction files read once while they stay among the last ``limit`` used, with run ids coded the same in
    every file (a window's key is its run code and row)."""

    def __init__(self, limit: int = CACHE_FRAMES) -> None:
        self.limit = limit
        self.frames: OrderedDict[str, Frame] = OrderedDict()
        self.run_ids: list[str] = []
        self._codes: dict[str, int] = {}
        self.reads = 0

    def code(self, run_id: str) -> int:
        if run_id not in self._codes:
            self._codes[run_id] = len(self.run_ids)
            self.run_ids.append(run_id)
        return self._codes[run_id]

    def get(self, path: Path) -> Frame:
        key = str(path)
        if key in self.frames:
            self.frames.move_to_end(key)
            return self.frames[key]
        frame = frame_from(pd.read_parquet(path), self.code)
        self.reads += 1
        self.frames[key] = frame
        while len(self.frames) > self.limit:
            self.frames.popitem(last=False)
        return frame


def _common(frames: list[Frame]) -> np.ndarray:
    keys = frames[0].keys
    for f in frames[1:]:
        keys = np.intersect1d(keys, f.keys, assume_unique=True)
    return keys


def _mean_at(frames: list[Frame], keys: np.ndarray) -> float:
    """Mean error over ``keys`` (present in every frame), averaged over the frames (seeds)."""

    return float(np.mean([f.err[np.searchsorted(f.keys, keys)].mean(dtype=np.float64) for f in frames]))


# ----------------------------------------------------------------------------- scoring

def pair_unit(cycle: dict[str, list[Frame]], full: dict[str, list[Frame]]) -> dict[str, Any] | None:
    """The pair on one unit: the in-cycle error of the cycle model and the out-of-cycle error of the full-process
    model per setting (``cur``, ``best``; a setting without files is left out), on the windows all files share."""

    fulls = [f for t in TAGS for f in full.get(t) or []]
    cycles = [f for t in TAGS for f in cycle.get(t) or []]
    if not fulls or not cycles:
        return None
    common = _common(fulls)
    if not len(common):
        return None
    inside = fulls[0].in_cycle[np.searchsorted(fulls[0].keys, common)]
    w_all = common[inside]
    w_in = w_all[np.isin(w_all, _common(cycles), assume_unique=True)]
    w_out = common[~inside]
    n = len(w_in) + len(w_out)
    if not len(w_in) or not len(w_out):
        return None
    unit: dict[str, Any] = {"windows": n, "in_share": len(w_in) / n, "in_dropped": len(w_all) - len(w_in),
                            "runs": len(np.unique(common >> 32)), "in": {}, "out": {},
                            "seeds": {"cycle": {}, "full": {}}}
    for tag in TAGS:
        if cycle.get(tag):
            unit["in"][tag] = _mean_at(cycle[tag], w_in)
            unit["seeds"]["cycle"][tag] = len(cycle[tag])
        if full.get(tag):
            unit["out"][tag] = _mean_at(full[tag], w_out)
            unit["seeds"]["full"][tag] = len(full[tag])
    return unit


def _region_mask(frame: Frame, region: str) -> np.ndarray:
    if region == "other":
        return ~frame.in_cycle
    if region == "cycle":
        return frame.in_cycle
    return np.ones(len(frame.keys), dtype=bool)


def run_unit(frames: dict[str, list[Frame]], region: str, run_ids: list[str]) -> dict[str, list[Any]]:
    """Per validation run ``[cur, best, windows]``: each setting's error over the study's region (seed mean, None
    without files) and the run's window count."""

    table: dict[int, list[Any]] = {}
    for i, tag in enumerate(TAGS):
        seeds = []
        for f in frames.get(tag) or []:
            mask = _region_mask(f, region)
            if mask.any():
                codes = f.runs[mask]
                seeds.append((np.bincount(codes, weights=f.err[mask].astype(np.float64)), np.bincount(codes)))
        for code in range(max((len(c) for _, c in seeds), default=0)):
            values = [s[code] / c[code] for s, c in seeds if code < len(c) and c[code] > 0]
            if values:
                row = table.setdefault(code, [None, None, 0])
                row[i] = float(np.mean(values))
                if not row[2]:
                    row[2] = int(next(c[code] for _, c in seeds if code < len(c) and c[code] > 0))
    return {run_ids[c]: v for c, v in sorted(table.items())}


def combo(unit: dict[str, Any] | None, cycle_tag: str, full_tag: str) -> float | None:
    """The pair's error on one unit with these settings (``cur`` or ``best`` per model), None when one is missing."""

    if not unit:
        return None
    inside, outside = (unit.get("in") or {}).get(cycle_tag), (unit.get("out") or {}).get(full_tag)
    if inside is None or outside is None:
        return None
    share = float(unit["in_share"])
    return share * float(inside) + (1 - share) * float(outside)


def pair_change(entry: dict[str, Any] | None, cycle_tag: str, full_tag: str, *,
                base: tuple[str, str] = ("cur", "cur")) -> dict[str, Any] | None:
    """How the pair with these settings compares with the pair of the ``base`` settings (default both current): on
    the five folds when all have both (``basis`` ``cv``: mean of the per-fold % changes, the adoption rule's
    measure), else on the validation runs. ``before`` and ``after`` are the errors in the target unit (fold mean
    on ``cv``)."""

    units = (entry or {}).get("units") or {}
    changes: dict[str, tuple[float, float, float]] = {}
    for name, unit in units.items():
        before, after = combo(unit, *base), combo(unit, cycle_tag, full_tag)
        if before and after is not None:
            changes[name] = ((after / before - 1) * 100, before, after)
    folds = {k: v for k, v in changes.items() if k.startswith("cv")}
    if len(folds) == len(FOLDS):
        values = [v[0] for v in folds.values()]
        share = float(np.mean([units[k]["in_share"] for k in folds]))
        return {"basis": "cv", "change": float(np.mean(values)), "wins": sum(1 for v in values if v < 0),
                "folds": {k: v[0] for k, v in sorted(folds.items())}, "in_share": share,
                "before": float(np.mean([v[1] for v in folds.values()])),
                "after": float(np.mean([v[2] for v in folds.values()]))}
    if "validation" in changes:
        change, before, after = changes["validation"]
        return {"basis": "validation", "change": change, "wins": None, "folds": {},
                "in_share": float(units["validation"]["in_share"]), "before": before, "after": after}
    return None


def largest_gap(runs: dict[str, list[Any]] | None) -> dict[str, Any] | None:
    """The run that moves a fold's result most (its window-weighted share of ``best - cur``) and the fold's change
    without it: whether a fold's verdict comes from one run."""

    rows = [(r, float(c), float(b), int(n)) for r, (c, b, n) in (runs or {}).items()
            if c is not None and b is not None and n]
    if len(rows) < 2:
        return None
    total_n = sum(n for *_, n in rows)
    total_cur = sum(c * n for _, c, _, n in rows)
    diff = sum((b - c) * n for _, c, b, n in rows)
    run, cur, best, n = max(rows, key=lambda x: abs((x[2] - x[1]) * x[3]))
    rest_cur = total_cur - cur * n
    rest_diff = diff - (best - cur) * n
    return {"run": run, "cur": cur, "best": best, "windows": n, "share": n / total_n,
            "change": diff / total_cur * 100 if total_cur else None,
            "without": rest_diff / rest_cur * 100 if rest_cur else None,
            "weight": abs((best - cur) * n) / max(1e-12, sum(abs((b - c) * k) for _, c, b, k in rows))}


def run_number(run_id: str) -> str:
    """``standard_trace_057`` → ``run 57``."""

    tail = str(run_id).rsplit("_", 1)[-1]
    return f"run {int(tail)}" if tail.isdigit() else str(run_id)


# ----------------------------------------------------------------------------- finding the files

def _stamps(root: Path, name: str) -> list[Path]:
    folder = root / name
    return sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []


class Finder:
    """The prediction files of studies' runs, each experiment folder read once per refresh."""

    def __init__(self, paths: Any) -> None:
        self.paths = paths
        self.work_root = Path(paths.work_root)
        self.root = self.work_root / "experiments"
        self._rows: dict[str, list[tuple[Path, list[dict[str, Any]]]]] = {}
        self._ledgers: dict[str, pd.DataFrame] = {}

    def rows(self, name: str) -> list[tuple[Path, list[dict[str, Any]]]]:
        """``(run folder, job rows)`` of one experiment folder, oldest run first."""

        from .ledger import _run_rows

        if name not in self._rows:
            self._rows[name] = [(d, _run_rows(d, None)) for d in _stamps(self.root, name)]
        return self._rows[name]

    def jobs(self, names: list[str], *, model: str, target: str, label: str | None = None) -> list[Path]:
        """The prediction file of each seed's newest finished job of ``model`` on ``target`` in these folders."""

        picked: dict[int, Path] = {}
        runs = sorted(((d, rows) for n in names for d, rows in self.rows(n)), key=lambda x: (x[0].name, str(x[0])))
        for exp_dir, rows in runs:
            for r in rows:
                if (r["model"] != model or r["target"] != target or r.get("job_status", "ok") != "ok"
                        or (label is not None and str(r.get("label")) != label)):
                    continue
                path = exp_dir / "jobs" / str(r["job_id"]) / PREDICTIONS
                if path.is_file():
                    picked[int(r["seed"])] = path
        return [picked[s] for s in sorted(picked)]

    def fcx_jobs(self, name: str, target: str, tag: str) -> dict[int, Path]:
        """Seed → prediction file of the newest finished comparison job (label ``<model>_<tag>``, not the task
        baseline) in one comparison folder (:func:`ald_lab.hpo.fcx_docs`)."""

        picked: dict[int, Path] = {}
        for exp_dir, rows in self.rows(name):
            for r in rows:
                if (r["target"] != target or r.get("job_status", "ok") != "ok"
                        or str(r.get("label")) != f"{r['model']}_{tag}"):
                    continue
                path = exp_dir / "jobs" / str(r["job_id"]) / PREDICTIONS
                if path.is_file():
                    picked[int(r["seed"])] = path
        return dict(sorted(picked.items()))

    def record(self, spec: Any) -> list[Path]:
        """The record's jobs (the group :func:`ald_lab.hpo.reference_rows` picks for the study's target), read
        from the record experiment's own folders only (with and without the dashboard suffix)."""

        from .hpo import reference_rows
        from .launch import HP_SUFFIX

        conf = spec.enqueue_from or {}
        experiment = str(conf.get("experiment") or "")
        if not experiment:
            return []
        if experiment not in self._ledgers:
            self._ledgers[experiment] = pd.DataFrame([r for name in (experiment, experiment + HP_SUFFIX)
                                                      for _, rows in self.rows(name) for r in rows])
        led = self._ledgers[experiment]
        metric = str(conf.get("metric", spec.objective))
        if not len(led) or metric not in led:
            return []
        best = reference_rows(self.work_root, experiment, model=spec.model, metric=metric,
                              min_seeds=int(conf.get("min_seeds", 1)), ledger=led)
        best = best[best["target"] == spec.target] if len(best) else best
        if not len(best):
            return []
        rec = best.iloc[0]
        context = pd.to_numeric(led["context_seconds"], errors="coerce").to_numpy(dtype=float)
        group = led[(led["base"] == experiment) & (led["model"] == spec.model) & (led["job_status"] == "ok")
                    & led[metric].notna() & (led["target"] == spec.target) & (led["settings"] == rec["settings"])
                    & (led["input_set"] == rec["input_set"]) & (led["train"].fillna("") == rec["train"])
                    & (led["inputs"].fillna("") == rec["inputs"])
                    & np.isclose(context, float(rec["context_seconds"]))]
        picked: dict[int, Path] = {}
        for r in group.sort_values("stamp").itertuples():
            path = Path(str(r.exp_dir)) / "jobs" / str(r.job_id) / PREDICTIONS
            if path.is_file():
                picked[int(r.seed)] = path
        return [picked[s] for s in sorted(picked)]

    def top(self, spec: Any) -> list[Path]:
        """The jobs of the best label of the top-5 confirmation (:func:`ald_lab.hpo.top_results`)."""

        from .hpo import top_results

        top = top_results(spec, self.paths)
        if not top:
            return []
        names = sorted(d.name for d in self.root.glob(f"{spec.name}_top*") if d.is_dir())
        return self.jobs(names, model=spec.model, target=spec.target, label=str(top["label"]))

    def unit(self, spec: Any, unit: str, *, name: str | None = None, target: str | None = None
             ) -> dict[str, list[Path]]:
        """``{"cur": [...], "best": [...]}`` prediction files of a study on one unit (empty lists when missing).
        ``name`` and ``target`` give a 설정 전파 target's folders (cross-validation units only)."""

        from .hpo import REFCHECK_SUFFIX

        name, target = name or spec.name, target or spec.target
        if unit == "validation":
            cur = self.record(spec)
            if not cur:  # the record ran before predictions were kept: its reproduction run, same setting and data
                cur = self.jobs([f"{spec.name}{REFCHECK_SUFFIX}"], model=spec.model, target=spec.target)
            return {"cur": cur, "best": self.top(spec)}
        return {tag: self.jobs([f"{name}_{unit}_{tag}"], model=spec.model, target=target) for tag in TAGS}


def studies(folder: Path | None = None) -> list[dict[str, Any]]:
    """Every study file that can be read: its spec, task and kind (:func:`ald_lab.board.study_kind`)."""

    from .board import study_kind
    from .hpo import _base_path, load_study, study_files

    out = []
    for path in study_files(folder):
        try:
            spec = load_study(path)
            doc = yaml.safe_load(_base_path(spec.base).read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001  (a broken study file shows on the search screen, not here)
            print(f"0.5초 조합: {path.name} 건너뜀 ({type(exc).__name__}: {exc})", flush=True)
            continue
        task = str(doc.get("task") or "")
        out.append({"spec": spec, "task": task, "kind": study_kind({"task": task, "base": spec.base})})
    return out


def spread_runs(root: Path, specs: dict[str, Any]) -> list[tuple[str, Any, str]]:
    """``(name, source spec, target)`` of every 설정 전파 target with cross-validation folders."""

    from .hpo import spread_parts

    found = {}
    for folder in root.glob("*_sp_*_cv*_cur") if root.is_dir() else []:
        parts = spread_parts(folder.name)
        if parts and parts["fold"] is not None and parts["source"] in specs:
            found[parts["name"]] = (parts["name"], specs[parts["source"]], parts["target"])
    return [found[k] for k in sorted(found)]


# ----------------------------------------------------------------------------- 미래값 예측 비교 (P3 · N2)

@dataclass
class Table:
    """One job's validation windows with every horizon, sorted by key (run code << 32 | row): in-cycle flag at the
    window end, horizons in seconds and the true and predicted values ``(windows, horizons)``."""

    keys: np.ndarray
    in_cycle: np.ndarray
    seconds: tuple[float, ...]
    true: np.ndarray
    pred: np.ndarray


def table_from(data: pd.DataFrame, code: Callable[[str], int]) -> Table:
    """A :class:`Table` from a ``predictions_val`` table (see :func:`frame_from`)."""

    seconds = []
    for c in data.columns:
        if c.startswith("pred_") and c.endswith("s") and f"true_{c[5:]}" in data.columns:
            try:
                seconds.append((float(c[5:-1]), c[5:]))
            except ValueError:
                continue
    seconds.sort()
    if not len(data) or not seconds or "run_id" not in data or "row" not in data:
        return Table(np.zeros(0, np.int64), np.zeros(0, bool), (), np.zeros((0, 0)), np.zeros((0, 0)))
    true = np.stack([data[f"true_{c}"].to_numpy(dtype=np.float64) for _, c in seconds], axis=1)
    pred = np.stack([data[f"pred_{c}"].to_numpy(dtype=np.float64) for _, c in seconds], axis=1)
    run = data["run_id"]
    if not isinstance(run.dtype, pd.CategoricalDtype):
        run = run.astype(str).astype("category")
    local = run.cat.codes.to_numpy()
    table = np.array([code(str(c)) for c in run.cat.categories], dtype=np.int64)
    ok = (local >= 0) & np.isfinite(true).all(axis=1) & np.isfinite(pred).all(axis=1)
    runs = table[local[ok]] if len(table) else np.zeros(0, np.int64)
    keys, first = np.unique((runs << 32) | data["row"].to_numpy(dtype=np.int64)[ok], return_index=True)
    flags = data["in_cycle"].to_numpy(dtype=bool)[ok] if "in_cycle" in data else np.zeros(int(ok.sum()), dtype=bool)
    return Table(keys, flags[first], tuple(h for h, _ in seconds), true[ok][first], pred[ok][first])


def _at(table: Table, keys: np.ndarray) -> np.ndarray:
    return np.searchsorted(table.keys, keys)


def on_half_rows(one: Table, half: Table, horizons: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """A 1 s run's windows moved onto the 0.5 s rows: ``(keys, predictions)`` for ``horizons`` (seconds both have),
    the key being the 0.5 s window that ends with the same raw row (the second of the 1 s window's last bin). That
    raw row is ``2 × bin + 1 + offset``; the offset (rows dropped before the bin, :data:`FCX_OFFSETS`) is the first
    whose two raw values average to the 1 s true value at every horizon whose raw rows are known (a window matching
    none is left out)."""

    if not len(one.keys) or not len(half.keys) or not horizons:
        return np.zeros(0, np.int64), np.zeros((0, len(horizons)))
    i1 = [one.seconds.index(h) for h in horizons]
    i5 = [half.seconds.index(h) for h in horizons]
    # the raw value of every raw row a 0.5 s window looks at, keyed like a window (run code << 32 | row)
    steps = np.rint(np.asarray(horizons) / 0.5).astype(np.int64)
    raw_keys, first = np.unique((half.keys[:, None] + steps[None, :]).ravel(), return_index=True)
    raw_vals = half.true[:, i5].ravel()[first]

    def raw(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.minimum(np.searchsorted(raw_keys, keys), len(raw_keys) - 1)
        return raw_keys[pos] == keys, raw_vals[pos]

    run, b = one.keys >> 32, one.keys & 0xFFFFFFFF
    want = one.true[:, i1]
    bins = np.rint(np.asarray(horizons)).astype(np.int64)  # 1 s bins ahead
    ends = np.full(len(one.keys), -1, dtype=np.int64)
    for offset in FCX_OFFSETS:
        todo = np.flatnonzero(ends < 0)
        if not len(todo):
            break
        end = 2 * b[todo] + 1 + offset
        second = (run[todo] << 32)[:, None] | (end[:, None] + 2 * bins[None, :])  # the target bin's second raw row
        ok2, v2 = raw(second)
        ok1, v1 = raw(second - 1)
        known = ok1 & ok2  # a run's first window looks at one raw row no 0.5 s window reaches: judged on the others
        agree = np.isclose(want[todo], (v1 + v2) / 2, rtol=1e-4, atol=1e-5) | ~known
        match = agree.all(axis=1) & known.any(axis=1)
        ends[todo[match]] = end[match]
    keep = ends >= 0
    keys, first = np.unique((run[keep] << 32) | ends[keep], return_index=True)
    return keys, one.pred[keep][first][:, i1]


def _seed_values(errors: list[np.ndarray], inside: np.ndarray) -> dict[str, list[float | None]]:
    def mean(e: np.ndarray, mask: np.ndarray | None) -> float | None:
        part = e if mask is None else e[mask]
        return float(part.mean(dtype=np.float64)) if len(part) else None

    return {"all": [mean(e, None) for e in errors], "in": [mean(e, inside) for e in errors],
            "out": [mean(e, ~inside) for e in errors]}


def fcx_half(one: dict[int, Table], half: dict[int, Table], cycle: dict[int, Table]) -> dict[str, Any] | None:
    """P3 on one unit, seed by seed: the 1 s runs (``one``), the 0.5 s runs (``half``) and the 0.5 s cycle-only runs
    (``cycle``, may be empty) scored on the raw 0.5 s values (:func:`on_half_rows`), on the windows all have (the
    cycle-only runs inside the cycles only). Per variant: the error over all windows, inside and outside the cycles
    (by the window end)."""

    if not one or not half:
        return None
    base = half[min(half)]
    tables = [*one.values(), *half.values(), *cycle.values()]
    horizons = [h for h in base.seconds if all(h in t.seconds for t in tables)]
    if not horizons:
        return None

    def cols(t: Table) -> list[int]:
        return [t.seconds.index(h) for h in horizons]

    moved = {s: on_half_rows(t, base, horizons) for s, t in one.items()}
    keys = base.keys
    for t in half.values():
        keys = np.intersect1d(keys, t.keys, assume_unique=True)
    for k, _ in moved.values():
        keys = np.intersect1d(keys, k, assume_unique=True)
    inside = base.in_cycle[_at(base, keys)]
    dropped_in = 0
    if cycle:
        allowed = keys[inside]
        for t in cycle.values():
            allowed = np.intersect1d(allowed, t.keys, assume_unique=True)
        dropped_in = int(inside.sum()) - len(allowed)
        keys = np.union1d(keys[~inside], allowed)
        inside = base.in_cycle[_at(base, keys)]
    if not len(keys):
        return None
    truth = base.true[_at(base, keys)][:, cols(base)]

    def err(pred: np.ndarray) -> np.ndarray:
        return np.abs(pred - truth).mean(axis=1)

    one_err = [err(moved[s][1][np.searchsorted(moved[s][0], keys)]) for s in sorted(one)]
    half_err = {s: err(t.pred[_at(t, keys)][:, cols(t)]) for s, t in half.items()}
    out: dict[str, Any] = {
        "windows": len(keys), "runs": len(np.unique(keys >> 32)), "in_share": float(inside.mean()),
        "in_dropped": dropped_in, "one_dropped": int(max(len(one[s].keys) - len(moved[s][0]) for s in one)),
        "horizons": horizons,
        "variants": {"1s": {"seeds": sorted(one), **_seed_values(one_err, inside)},
                     "05": {"seeds": sorted(half), **_seed_values([half_err[s] for s in sorted(half)], inside)}}}
    paired = [s for s in sorted(cycle) if s in half_err]
    if paired:
        mixed = []
        for s in paired:
            e, t = half_err[s].copy(), cycle[s]
            e[inside] = np.abs(t.pred[_at(t, keys[inside])][:, cols(t)] - truth[inside]).mean(axis=1)
            mixed.append(e)
        out["variants"]["05cyc"] = {"seeds": paired, **_seed_values(mixed, inside)}
    return out


def fcx_bins(one: dict[int, Table], half: dict[int, Table]) -> dict[str, Any] | None:
    """P3 on the 1 s values (``05bin``), seed by seed: the 1 s runs (``one``) against the 0.5 s runs (``half``) on the
    bin they forecast. The 0.5 s forecast of a bin is the mean of the forecasts of the window that ends with the
    bin's raw row ``r`` (as matched by :func:`on_half_rows`) and of the window ending one row earlier: those two
    forecast the target bin's two raw rows, and the earlier window has seen one raw row less than the 1 s window.
    Both are scored against the bin's true value (the mean of its two raw rows), on the windows all runs have; inside
    and outside the cycles by the window end."""

    if not one or not half:
        return None
    base = half[min(half)]
    tables = [*one.values(), *half.values()]
    horizons = [h for h in base.seconds if all(h in t.seconds for t in tables)]
    if not horizons:
        return None
    moved = {s: on_half_rows(t, base, horizons) for s, t in one.items()}
    keys = base.keys
    for t in half.values():
        keys = np.intersect1d(keys, t.keys, assume_unique=True)
        keys = keys[np.isin(keys - 1, t.keys)]  # the window one raw row earlier (a run's first row has none)
    for k, _ in moved.values():
        keys = np.intersect1d(keys, k, assume_unique=True)
    if not len(keys):
        return None

    def cols(t: Table) -> list[int]:
        return [t.seconds.index(h) for h in horizons]

    truth = (base.true[_at(base, keys - 1)][:, cols(base)] + base.true[_at(base, keys)][:, cols(base)]) / 2
    inside = base.in_cycle[_at(base, keys)]

    def err(pred: np.ndarray) -> np.ndarray:
        return np.abs(pred - truth).mean(axis=1)

    one_err = [err(moved[s][1][np.searchsorted(moved[s][0], keys)]) for s in sorted(one)]
    half_err = [err((t.pred[_at(t, keys - 1)][:, cols(t)] + t.pred[_at(t, keys)][:, cols(t)]) / 2)
                for _, t in sorted(half.items())]
    return {"windows": len(keys), "runs": len(np.unique(keys >> 32)), "in_share": float(inside.mean()),
            "horizons": horizons,
            "variants": {"1s": {"seeds": sorted(one), **_seed_values(one_err, inside)},
                         "05bin": {"seeds": sorted(half), **_seed_values(half_err, inside)}}}


def fcx_one(one: dict[int, Frame], other: dict[int, Frame], variant: str = "plan") -> dict[str, Any] | None:
    """N2 on one unit: the 1 s runs and the runs with the recipe plan, on the 1 s windows all have."""

    if not one or not other:
        return None
    frames = [*one.values(), *other.values()]
    keys = _common(frames)
    if not len(keys):
        return None
    first = frames[0]
    inside = first.in_cycle[np.searchsorted(first.keys, keys)]

    def errors(group: dict[int, Frame]) -> list[np.ndarray]:
        return [group[s].err[np.searchsorted(group[s].keys, keys)].astype(np.float64) for s in sorted(group)]

    return {"windows": len(keys), "runs": len(np.unique(keys >> 32)), "in_share": float(inside.mean()),
            "variants": {"1s": {"seeds": sorted(one), **_seed_values(errors(one), inside)},
                         variant: {"seeds": sorted(other), **_seed_values(errors(other), inside)}}}


def _spread(values: list[float]) -> tuple[float, float | None]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1) / mean * 100) if len(arr) > 1 and mean else None
    return mean, sd


def fcx_unit_change(unit: dict[str, Any] | None, variant: str, region: str = "all") -> dict[str, Any] | None:
    """One unit: the variant's seed-mean error against the 1 s reference's, with the noise band
    max(5%, twice the larger seed SD) (None with one seed)."""

    block = (unit or {}).get(FCX_BLOCKS.get(variant, "half")) or {}
    found = block.get("variants") or {}
    ref = [v for v in (found.get("1s") or {}).get(region) or [] if v is not None]
    new = [v for v in (found.get(variant) or {}).get(region) or [] if v is not None]
    if not ref or not new:
        return None
    before, sd_ref = _spread(ref)
    after, sd_new = _spread(new)
    if not before:
        return None
    band = max(FCX_MIN_PCT, 2 * max(sd_ref, sd_new)) if sd_ref is not None and sd_new is not None else None
    return {"before": before, "after": after, "change": (after / before - 1) * 100, "band": band,
            "sd": [sd_ref, sd_new], "seeds": min(len(ref), len(new)), "windows": block.get("windows"),
            "in_share": block.get("in_share")}


def fcx_change(entry: dict[str, Any] | None, variant: str, region: str = "all") -> dict[str, Any] | None:
    """The variant against the 1 s reference: on the five folds when all have it (mean of the per-fold % changes;
    ``better`` with four folds or more and the mean, ``worse`` the other way round), else on the validation runs
    (``better`` / ``worse`` beyond the noise band, ``same`` inside it, None with one seed)."""

    units = (entry or {}).get("units") or {}
    changes = {u: fcx_unit_change(units[u], variant, region) for u in units}
    folds = {k: v for k, v in sorted(changes.items()) if k.startswith("cv") and v}
    if len(folds) == len(FOLDS):
        values = [v["change"] for v in folds.values()]
        mean, wins = float(np.mean(values)), sum(1 for v in values if v < 0)
        verdict = "better" if wins >= 4 and mean < 0 else ("worse" if wins <= 1 and mean > 0 else "same")
        return {"basis": "cv", "change": mean, "wins": wins, "verdict": verdict, "band": None,
                "folds": {k: v["change"] for k, v in folds.items()},
                "before": float(np.mean([v["before"] for v in folds.values()])),
                "after": float(np.mean([v["after"] for v in folds.values()])),
                "seeds": min(v["seeds"] for v in folds.values())}
    unit = changes.get("validation")
    if not unit:
        return None
    band = unit["band"]
    verdict = None if band is None else (
        "better" if unit["change"] < -band else "worse" if unit["change"] > band else "same")
    return {"basis": "validation", "wins": None, "verdict": verdict, "folds": {}, **unit}


def fcx_groups(root: Path) -> dict[str, dict[str, Any]]:
    """Every comparison run folder by ``<target>|<setting>``: ``{"target", "tag", "units": {unit: {variant: name}}}``."""

    from .hpo import fcx_parts

    out: dict[str, dict[str, Any]] = {}
    for folder in sorted(root.glob("fcx_*")) if root.is_dir() else []:
        parts = fcx_parts(folder.name)
        if not parts or not folder.is_dir():
            continue
        key = f"{parts['target']}|{parts['tag']}"
        entry = out.setdefault(key, {"target": parts["target"], "tag": parts["tag"], "units": {}})
        unit = "validation" if parts["fold"] is None else f"cv{parts['fold']}"
        entry["units"].setdefault(unit, {})[parts["variant"]] = folder.name
    return out


# ----------------------------------------------------------------------------- refresh

def _signature(files: list[tuple[str, Path]]) -> str:
    digest = hashlib.sha1(f"v{VERSION}".encode())
    for role, path in sorted(files, key=lambda x: (x[0], str(x[1]))):
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(f"{role}|{path}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:20]


def _tagged(role: str, files: dict[str, list[Path]]) -> list[tuple[str, Path]]:
    return [(f"{role}:{tag}", p) for tag in TAGS for p in files.get(tag) or []]


def _acquire(lock: Path) -> bool:
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE_SECONDS:
                    lock.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            return False
        with os.fdopen(fd, "w") as handle:
            handle.write(f"{os.getpid()}\n")
        return True
    return False


def read_pairs(work_root: Path | str) -> dict[str, Any] | None:
    """``work/hpo/pairs.json`` (None when missing, unreadable or of another version)."""

    path = Path(work_root) / "hpo" / FILE_NAME
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("version") == VERSION else None


def compute(paths: Any, old: dict[str, Any] | None = None, *, folder: Path | None = None) -> dict[str, Any]:
    """Every pair and every cross-validated study's per-run errors, reusing the units of ``old`` whose files did
    not change. ``folder`` is the study folder (default ``configs/hpo``)."""

    old = old or {}
    old_sigs = old.get("signatures") or {}
    finder = Finder(paths)
    cache = FrameCache()
    found = studies(folder)
    specs = {s["spec"].name: s["spec"] for s in found}
    sigs: dict[str, str] = {}
    out_pairs: dict[str, Any] = {}
    out_runs: dict[str, Any] = {}
    stats = {"reused": 0, "computed": 0}

    def frames(files: dict[str, list[Path]]) -> dict[str, list[Frame]]:
        return {tag: [cache.get(p) for p in files.get(tag) or []] for tag in TAGS}

    def per_run(name: str, spec: Any, target: str, unit: str, files: dict[str, list[Path]]) -> None:
        if not any(files.values()):
            return
        region = REGIONS.get(spec.objective, "all")
        entry = out_runs.setdefault(name, {"target": target, "region": region, "folds": {}})
        sig_key = f"runs|{name}|{unit}"
        sig = _signature(_tagged("runs", files))
        before = ((old.get("runs") or {}).get(name) or {}).get("folds", {}).get(unit)
        if old_sigs.get(sig_key) == sig and before:
            entry["folds"][unit] = before
            stats["reused"] += 1
        else:
            entry["folds"][unit] = run_unit(frames(files), region, cache.run_ids)
            stats["computed"] += 1
        sigs[sig_key] = sig

    by_target: dict[str, dict[str, list[Any]]] = {}
    for s in found:
        if s["kind"] in ("cycle", "full05"):
            by_target.setdefault(s["spec"].target, {"cycle": [], "full05": []})[s["kind"]].append(s["spec"])
    done: set[str] = set()
    for target, group in sorted(by_target.items()):
        members = group["cycle"] + group["full05"]
        for unit in UNITS:
            files = {spec.name: finder.unit(spec, unit) for spec in members}
            for c in group["cycle"]:
                for f in group["full05"]:
                    key = f"{c.name}+{f.name}"
                    entry = out_pairs.setdefault(key, {"target": target, "cycle": c.name, "full": f.name,
                                                       "units": {}})
                    if not any(files[c.name].values()) or not any(files[f.name].values()):
                        continue
                    sig_key = f"pair|{key}|{unit}"
                    sig = _signature(_tagged("cycle", files[c.name]) + _tagged("full", files[f.name]))
                    before = ((old.get("pairs") or {}).get(key) or {}).get("units", {}).get(unit)
                    if old_sigs.get(sig_key) == sig and before:
                        entry["units"][unit] = before
                        stats["reused"] += 1
                    else:
                        result = pair_unit(frames(files[c.name]), frames(files[f.name]))
                        stats["computed"] += 1
                        if result is None:
                            continue
                        entry["units"][unit] = result
                    sigs[sig_key] = sig
            if unit != "validation":  # the same files, while they are still in the cache
                for spec in members:
                    per_run(spec.name, spec, spec.target, unit, files[spec.name])
        done.update(spec.name for spec in members)
    others = [(s["spec"].name, s["spec"], s["spec"].target) for s in found] + spread_runs(finder.root, specs)
    for name, spec, target in others:
        if name not in done:
            for k in FOLDS:
                per_run(name, spec, target, f"cv{k}", finder.unit(spec, f"cv{k}", name=name, target=target))
    out_fcx = _fcx(finder, cache, old, sigs, stats)
    return {"version": VERSION, "updated": datetime.now().isoformat(timespec="seconds"),
            "pairs": {k: v for k, v in out_pairs.items() if v["units"]}, "runs": out_runs, "fcx": out_fcx,
            "signatures": sigs, "stats": {**stats, "files_read": cache.reads}}


def _fcx(finder: Finder, cache: FrameCache, old: dict[str, Any], sigs: dict[str, str],
         stats: dict[str, int]) -> dict[str, Any]:
    """Every forecast comparison (:func:`fcx_groups`) scored per unit: ``half`` (P3, on the 0.5 s values) and
    ``bins`` (P3, on the 1 s values) once the 0.5 s runs exist, ``one`` (N2, on the 1 s windows) once the planned
    runs exist; unchanged blocks reused (a block added later is computed on the next refresh)."""

    old_sigs, out = old.get("signatures") or {}, {}

    def tables(files: dict[int, Path]) -> dict[int, Table]:
        cache.reads += len(files)
        return {s: table_from(pd.read_parquet(p), cache.code) for s, p in files.items()}

    for key, group in fcx_groups(finder.root).items():
        entry = out.setdefault(key, {"target": group["target"], "tag": group["tag"], "units": {}})
        for unit, names in sorted(group["units"].items()):
            files = {v: finder.fcx_jobs(n, group["target"], group["tag"]) for v, n in names.items()}
            if not files.get("1s"):
                continue
            result: dict[str, Any] = {}
            loaded: dict[str, dict[int, Table]] = {}  # the 0.5 s blocks read the same prediction files once
            for block, members in FCX_MEMBERS:
                if not files.get(members[1]):
                    continue
                sig_key = f"fcx|{key}|{unit}|{block}"
                sig = _signature([(f"{v}:{s}", p) for v in members for s, p in (files.get(v) or {}).items()])
                before = ((((old.get("fcx") or {}).get(key) or {}).get("units") or {}).get(unit) or {}).get(block)
                if old_sigs.get(sig_key) == sig and before:
                    result[block] = before
                    stats["reused"] += 1
                else:
                    if block == "one":
                        value = fcx_one({s: cache.get(p) for s, p in files["1s"].items()},
                                        {s: cache.get(p) for s, p in files["plan"].items()})
                    else:
                        for v in members:
                            if v not in loaded:
                                loaded[v] = tables(files.get(v) or {})
                        value = (fcx_half(loaded["1s"], loaded["05"], loaded["05cyc"]) if block == "half"
                                 else fcx_bins(loaded["1s"], loaded["05"]))
                    stats["computed"] += 1
                    if value is None:
                        continue
                    result[block] = value
                sigs[sig_key] = sig
            if result:
                entry["units"][unit] = result
    return {k: v for k, v in out.items() if v["units"]}


def refresh(paths: Any, *, force: bool = False, folder: Path | None = None) -> dict[str, Any] | None:
    """Recompute what changed and write ``work/hpo/pairs.json`` and ``work/reports/pairs_05s.txt``. None when
    another process is refreshing (a lock file in ``work/hpo``); ``force`` recomputes every unit."""

    work_root = Path(paths.work_root)
    hpo_dir = work_root / "hpo"
    hpo_dir.mkdir(parents=True, exist_ok=True)
    lock = hpo_dir / LOCK_NAME
    if not _acquire(lock):
        return None
    try:
        doc = compute(paths, None if force else read_pairs(work_root), folder=folder)
        tmp = hpo_dir / f"{FILE_NAME}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, hpo_dir / FILE_NAME)
        reports = work_root / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        (reports / TEXT_NAME).write_text(text(doc), encoding="utf-8")
        return doc
    finally:
        lock.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- text

def _n(value: Any) -> str:
    return "-" if value is None else f"{float(value):.4g}"


def text(doc: dict[str, Any]) -> str:
    """The result file: per pair and unit the four combinations, then per study the run that moves each fold most."""

    out = ["## 0.5초 조합 실측 (저장된 검증 예측, 학습 없음)",
           "사이클 안 window는 사이클 전용 모델, 사이클 밖 window는 공정 전체 모델. 같은 window에서 잼 (seed 평균).",
           "cc = 둘 다 지금 설정 · bc = 사이클 전용만 새 설정 · cb = 공정 전체만 새 설정 · bb = 둘 다 새 설정.",
           "validation = split_v2 검증 run (지금 = 기록, 새 = 상위 5개 확정 최고), cv1~5 = 교차검증 묶음.", ""]
    for key, entry in sorted((doc.get("pairs") or {}).items()):
        out.append(f"[{entry['target']}] {key}")
        out.append(f"{'단위':<11}{'window':>9}{'안 비율':>8}{'cc':>10}{'bc':>10}{'cb':>10}{'bb':>10}")
        for unit in UNITS:
            u = entry["units"].get(unit)
            if not u:
                continue
            cc = combo(u, "cur", "cur")
            cells = []
            for tc, tf in (("cur", "cur"), ("best", "cur"), ("cur", "best"), ("best", "best")):
                v = combo(u, tc, tf)
                cells.append("-" if v is None else (f"{v:.4g}" if (tc, tf) == ("cur", "cur") or not cc
                                                    else f"{(v / cc - 1) * 100:+.1f}%"))
            out.append(f"{unit:<11}{u['windows']:>9,}{u['in_share'] * 100:>7.0f}%" + "".join(f"{c:>10}" for c in cells))
        for tc, tf, word in (("best", "cur", "사이클 전용만"), ("cur", "best", "공정 전체만"), ("best", "best", "둘 다")):
            change = pair_change(entry, tc, tf)
            if change:
                basis = "교차검증 평균" if change["basis"] == "cv" else "검증 run"
                out.append(f"  {word} 새 설정: {basis} {change['change']:+.1f}%")
        out.append("")
    out.append("## 교차검증 묶음별 run 오차 (가장 크게 갈린 run · 그 run을 빼면)")
    for name, entry in sorted((doc.get("runs") or {}).items()):
        lines = []
        for unit, runs in sorted((entry.get("folds") or {}).items()):
            gap = largest_gap(runs)
            if gap:
                without = "-" if gap["without"] is None else f"{gap['without']:+.1f}%"
                lines.append(f"  {unit}: 묶음 {_pct(gap['change'])} · {run_number(gap['run'])} {_n(gap['cur'])} → "
                             f"{_n(gap['best'])} (차이의 {gap['weight'] * 100:.0f}%) · 빼면 {without}")
        if lines:
            out.append(f"{name} ({entry['target']}, {REGION_WORDS.get(entry.get('region'), '')})")
            out += lines
    out += fcx_text(doc.get("fcx") or {})
    stats = doc.get("stats") or {}
    out.append(f"\n갱신 {doc.get('updated')} · 다시 계산 {stats.get('computed', 0)} · 재사용 {stats.get('reused', 0)} · "
               f"읽은 파일 {stats.get('files_read', 0)}")
    return "\n".join(out) + "\n"


def _pct(value: Any) -> str:
    return "-" if value is None else f"{float(value):+.1f}%"


VERDICT_WORDS = {"better": "좋아짐", "worse": "나빠짐", "same": "차이 작음", None: "판단 불가 (seed 1개)"}


def fcx_text(found: dict[str, Any]) -> list[str]:
    """The comparison runs' lines of the result file: per target, setting, unit and variant the two errors."""

    if not found:
        return []
    out = ["", "## 미래값 예측 비교 (2단계 P3 · 3단계 N2): 1초 기준 대비, 같은 window · seed 평균",
           "0.5초 방식은 0.5초 원본 값으로, 미래 step 계획값은 1초 값으로 잼. 기준 = max(5%, seed 편차 2배).",
           "0.5초 원본 (1초 값) = 같은 0.5초 예측을 1초 묶음 값으로 잼 (묶음의 두 행 예측 평균, 1초 모델과 같은 과제)."]
    for _, entry in sorted(found.items()):
        out.append(f"[{entry['target']}] {'채택한 설정' if entry['tag'] == 'best' else '지금 설정'}")
        for unit in UNITS:
            u = entry["units"].get(unit)
            for variant in FCX_BLOCKS:
                c = fcx_unit_change(u, variant) if u else None
                if c:
                    band = "-" if c["band"] is None else f"±{c['band']:.1f}%"
                    out.append(f"  {unit:<11}{FCX_LABELS[variant]:<14}1초 {_n(c['before'])} · 새 {_n(c['after'])} · "
                               f"{c['change']:+.1f}% (기준 {band}, seed {c['seeds']}개, window {c['windows']:,})")
        for variant in FCX_BLOCKS:
            c = fcx_change(entry, variant)
            if c:
                basis = f"교차검증 평균 ({c['wins']}/5 묶음 나음)" if c["basis"] == "cv" else "검증 run"
                out.append(f"  {FCX_LABELS[variant]}: {basis} {c['change']:+.1f}% · {VERDICT_WORDS[c['verdict']]}")
    return out
