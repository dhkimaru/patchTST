"""구간 예측 (먼 미래 예측 새 방법 후보 L+): a range the future value falls in with a stated probability, made from a
job's stored validation predictions (``predictions_val.parquet``), with no retraining.

- **Range** = prediction + [lower, upper] residual quantile at each distance: an equal-tailed split-conformal interval
  (``(1 - level) / 2`` in each tail, with the finite-sample rank ``ceil((n + 1) q)``).
- **Groups**: windows whose last row is inside an ALD cycle and the others get their own quantiles (Mondrian), as
  their errors differ several-fold; a group with fewer than :data:`MIN_GROUP` calibration windows uses the pooled one.
- **Scoring**: coverage and width come from leave-one-run-out: the range fitted on the other validation runs is
  applied to the run left out, so every number is measured on a run the range did not see (windows of one run are not
  exchangeable, runs are). ``worst_run`` is the lowest coverage of a single run (``worst_run_id`` names it).
- **Bounds** for packages and new traces are fitted on every validation run.

:func:`job_intervals` keeps the result next to the predictions (``intervals_validation.json``) and recomputes it
when the predictions file changes; the runner calls it at the end of every job and the lab screens fill in older jobs.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LEVEL = 0.9
MIN_GROUP = 200
FILE = "intervals_validation.json"
GROUPS = ("cycle", "other")
VERSION = 2  # 2: the worst run's name (kept files of an older version are computed again)


def conformal_bounds(residuals: np.ndarray, level: float = LEVEL) -> tuple[float, float]:
    """Lower and upper residual quantiles of an equal-tailed split-conformal range at ``level`` (finite-sample
    ranks; ``-inf`` / ``inf`` when there are too few residuals for a finite rank, NaN when there are none)."""

    r = np.asarray(residuals, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return math.nan, math.nan
    tail = (1.0 - level) / 2.0
    k_lo = math.floor((n + 1) * tail + 1e-9)  # 1-based ranks (the 1e-9 absorbs 1 - 0.9 != 0.1 in floats)
    k_hi = math.ceil((n + 1) * (1.0 - tail) - 1e-9)
    ranks = [k - 1 for k in (k_lo, k_hi) if 1 <= k <= n]
    part = np.partition(r, ranks) if ranks else r
    lo = float(part[k_lo - 1]) if 1 <= k_lo <= n else -math.inf
    hi = float(part[k_hi - 1]) if 1 <= k_hi <= n else math.inf
    return lo, hi


def _fit(r: np.ndarray, cycle: np.ndarray | None, level: float) -> dict[str, tuple[float, float]]:
    """Bounds per group (``all``, ``cycle``, ``other``) from residuals ``r`` (the pooled bounds stand in for a group
    with fewer than :data:`MIN_GROUP` windows)."""

    out = {"all": conformal_bounds(r, level)}
    for name, mask in (("cycle", cycle), ("other", None if cycle is None else ~cycle)):
        out[name] = (conformal_bounds(r[mask], level) if mask is not None and int(mask.sum()) >= MIN_GROUP
                     else out["all"])
    return out


def _finite(value: float) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def interval_summary(frame: pd.DataFrame, level: float = LEVEL) -> dict[str, Any] | None:
    """The ``level`` range of every distance in ``frame`` (``run_id``, ``in_cycle``, ``true_<h>``, ``pred_<h>``
    columns as in ``predictions_val.parquet``): leave-one-run-out coverage (window-weighted), the worst run's
    coverage, the mean width with and without the cycle groups, and the bounds fitted on every run. None with fewer
    than two runs."""

    runs = frame["run_id"].astype(str).to_numpy()
    names = sorted(set(runs))
    if len(names) < 2:
        return None
    cycle = frame["in_cycle"].to_numpy(dtype=bool) if "in_cycle" in frame else None
    out: dict[str, Any] = {"level": level, "groups": "in_cycle" if cycle is not None else None, "runs": len(names),
                           "method": "equal-tailed split conformal, leave-one-run-out", "version": VERSION,
                           "by_horizon": {}}
    for col in [c for c in frame.columns if str(c).startswith("true_")]:
        h = str(col)[len("true_"):]
        if f"pred_{h}" not in frame:
            continue
        r = (frame[col].to_numpy(dtype=np.float64) - frame[f"pred_{h}"].to_numpy(dtype=np.float64))
        ok = np.isfinite(r)
        inside = width = inside_plain = width_plain = 0.0
        width_group = {g: [0.0, 0] for g in GROUPS}
        total, per_run = 0, []
        for name in names:
            test, calib = ok & (runs == name), ok & (runs != name)
            if not test.any() or not calib.any():
                continue
            c_calib = cycle[calib] if cycle is not None else None
            bounds = _fit(r[calib], c_calib, level)
            c_test = cycle[test] if cycle is not None else np.zeros(int(test.sum()), dtype=bool)
            lo = np.where(c_test, bounds["cycle"][0], bounds["other"][0])
            hi = np.where(c_test, bounds["cycle"][1], bounds["other"][1])
            rt = r[test]
            hit = (rt >= lo) & (rt <= hi)
            inside += float(hit.sum())
            width += float((hi - lo).sum())
            for g, mask in (("cycle", c_test), ("other", ~c_test)):
                width_group[g][0] += float((hi - lo)[mask].sum())
                width_group[g][1] += int(mask.sum())
            plo, phi = bounds["all"]
            inside_plain += float(((rt >= plo) & (rt <= phi)).sum())
            width_plain += (phi - plo) * len(rt)
            total += len(rt)
            per_run.append((float(hit.mean()), name, len(rt)))
        if not total:
            continue
        final = _fit(r[ok], cycle[ok] if cycle is not None else None, level)
        worst = min(per_run)
        out["by_horizon"][h] = {
            "coverage": inside / total, "worst_run": worst[0], "worst_run_id": worst[1], "worst_run_windows": worst[2],
            "width": _finite(width / total),
            "width_cycle": _finite(width_group["cycle"][0] / width_group["cycle"][1]) if width_group["cycle"][1] else None,
            "width_other": _finite(width_group["other"][0] / width_group["other"][1]) if width_group["other"][1] else None,
            "share_cycle": float(cycle[ok].mean()) if cycle is not None else None,
            "plain": {"coverage": inside_plain / total, "width": _finite(width_plain / total)},
            "bounds": {g: [_finite(a), _finite(b)] for g, (a, b) in final.items()},
            "windows": int(total),
        }
    return out


def job_intervals(job_dir: Path, level: float = LEVEL, compute: bool = True) -> dict[str, Any] | None:
    """:func:`interval_summary` of a job's ``predictions_val.parquet``, kept in ``intervals_validation.json`` and
    recomputed when the predictions change (``compute=False``: only what is already kept). None without stored
    predictions or with fewer than two validation runs."""

    job_dir = Path(job_dir)
    source = job_dir / "predictions_val.parquet"
    try:
        stamp = source.stat().st_mtime_ns
    except OSError:
        return None
    cache = job_dir / FILE
    try:
        doc = json.loads(cache.read_text(encoding="utf-8"))
        if doc.get("source_mtime_ns") == stamp and doc.get("level") == level and doc.get("version") == VERSION:
            return doc if doc.get("by_horizon") else None
    except (OSError, ValueError):
        pass
    if not compute:
        return None
    try:
        frame = pd.read_parquet(source)
    except Exception:  # noqa: BLE001 (a file being written or unreadable: no range yet)
        return None
    doc = interval_summary(frame, level)
    if doc is None:  # kept too, so a one-run job is not read again on every screen refresh
        doc = {"level": level, "runs": int(frame["run_id"].nunique()) if "run_id" in frame else 0, "version": VERSION,
               "by_horizon": {}}
    doc["source_mtime_ns"] = stamp
    tmp = cache.with_name(f".{FILE}.{os.getpid()}.tmp")
    try:  # two lab servers may fill the same job: each writes its own file and swaps it in
        tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cache)
    except OSError:
        tmp.unlink(missing_ok=True)
    return doc if doc["by_horizon"] else None


def range_columns(doc: dict[str, Any], horizon_label: str, pred: np.ndarray,
                  in_cycle: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Lower and upper ends of the range around predictions ``pred`` at one distance (``"60s"``), with each row's
    cycle group, from bounds fitted on every validation run (:func:`interval_summary`). None when the distance has
    no finite bounds."""

    entry = (doc.get("by_horizon") or {}).get(horizon_label) or {}
    bounds = entry.get("bounds") or {}
    pick = [bounds.get(g) for g in GROUPS]
    if any(b is None or None in b for b in pick):
        return None
    cycle = np.asarray(in_cycle, dtype=bool)
    lo = np.where(cycle, pick[0][0], pick[1][0])
    hi = np.where(cycle, pick[0][1], pick[1][1])
    return pred + lo, pred + hi
