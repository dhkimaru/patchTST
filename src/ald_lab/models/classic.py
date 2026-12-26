"""Baselines and classical models on the same windows as the deep models.

- ``persistence``: the target's last observed value (forecast only).
- ``template``: the recipe template — mean target per (recipe step, position
  in step) over train runs. It knows the recipe, not the equipment state,
  so beating it means a model uses real process information. For a forecast it
  reads the step that is actually running at the target time, i.e. it knows the
  future step timing.
- ``schedule``: the same template, but the step at the target time is projected
  from the current step with the typical step durations and step order of the
  train runs (a recipe plan known in advance), so it does not see future timing.
- ``offset`` (장기 예측 L0, 레시피 + 지금 편차 유지): the recipe mean where the run
  will be, plus the target's current deviation from the recipe mean, its weight
  fitted per horizon on the train windows (``timing: plan`` like ``schedule``,
  ``timing: actual`` like ``template`` as a reference).
- ``analog`` (장기 예측 L0, 궤적 완성): the most similar moments of the train runs
  (same step, near the same position, similar deviation and run time, one per
  run) and the median of what followed them.
- ``ridge`` and ``lightgbm``: regressors on window summary features
  (last, mean, std, min, max, recent change of every input channel). By
  default they learn the *correction* to the task baseline (the change from
  the last value for forecasts, the deviation from the recipe template for
  virtual sensors), which trees cannot extrapolate on their own.

All predict standardized ``(n, H, T)`` arrays like the deep models.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import torch

from ..training.prepare import Bundle
from ..training.windows import WindowSet, evenly_spaced
from . import defaults

FEATURES_PER_CHANNEL = ("last", "mean", "std", "min", "max", "delta")
CLASSIC_MODELS = ("persistence", "template", "schedule", "offset", "analog", "ridge", "lightgbm")
# Models that read the recipe mean at every row (``ws.template``) and the step plan (``ws.recipe``, ``ws.schedule``,
# step key and position): the runner and the final test attach them, and the job folder keeps both.
TEMPLATE_MODELS = ("template", "offset", "analog")
PLAN_MODELS = ("schedule", "offset", "analog")


def window_features(x: torch.Tensor) -> torch.Tensor:
    """``(B, L, C)`` → ``(B, 6C)`` summary features."""

    last = x[:, -1]
    mid = x[:, x.shape[1] // 2]
    return torch.cat(
        [last, x.mean(1), x.std(1, unbiased=False), x.amin(1), x.amax(1), last - mid], dim=1
    )


def feature_matrix(ws: WindowSet, idx: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    parts = []
    with torch.no_grad():
        for _, tidx in ws.iter_batches(idx, batch_size):
            x, _ = ws.gather(tidx)
            parts.append(window_features(x).float().cpu().numpy())
    return np.concatenate(parts)


def target_matrix(ws: WindowSet, idx: np.ndarray) -> np.ndarray:
    rows = torch.as_tensor(ws.target_rows(idx), device=ws.device)
    return ws.y[rows].cpu().numpy()  # (n, H, T)


class RecipeTemplate:
    """Mean of each target per (step_key, step_pos) over train rows, with fallbacks."""

    def __init__(self) -> None:
        self.table: pd.DataFrame | None = None
        self.step_mean: pd.DataFrame | None = None
        self.overall: np.ndarray | None = None

    def fit(self, bundle: Bundle, y: np.ndarray) -> RecipeTemplate:
        frame = pd.DataFrame(y, columns=[f"t{i}" for i in range(y.shape[1])])
        frame["key"], frame["pos"] = np.asarray(bundle.step_key), np.asarray(bundle.step_pos)
        cols = [c for c in frame.columns if c.startswith("t")]
        self.table = frame.groupby(["key", "pos"])[cols].mean()
        self.step_mean = frame.groupby("key")[cols].mean()
        self.overall = frame[cols].mean().to_numpy()
        return self

    def values(self, bundle: Bundle) -> np.ndarray:
        return self.lookup(np.asarray(bundle.step_key), np.asarray(bundle.step_pos))

    def lookup(self, key: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Template values ``(n, T)`` at any (step key, position) pairs, with the same fallbacks."""

        assert self.table is not None and self.step_mean is not None and self.overall is not None
        keys = pd.DataFrame({"key": np.asarray(key, dtype=np.int64), "pos": np.asarray(pos).astype(np.int32)})
        exact = keys.join(self.table, on=["key", "pos"])
        cols = list(self.table.columns)
        out = exact[cols].to_numpy(np.float64)
        missing = np.isnan(out).any(axis=1)
        if missing.any():
            by_step = keys.loc[missing, ["key"]].join(self.step_mean, on="key")[cols].to_numpy(np.float64)
            out[missing] = by_step
        still = np.isnan(out)
        out[still] = np.broadcast_to(self.overall, out.shape)[still]
        return out.astype(np.float32)

    def save(self, directory: Path) -> None:
        assert self.table is not None and self.step_mean is not None and self.overall is not None
        self.table.reset_index().to_parquet(directory / "template.parquet", index=False)
        self.step_mean.reset_index().to_parquet(directory / "template_step.parquet", index=False)
        (directory / "template_overall.json").write_text(json.dumps(self.overall.tolist()))

    @classmethod
    def load(cls, directory: Path) -> RecipeTemplate:
        out = cls()
        out.table = pd.read_parquet(directory / "template.parquet").set_index(["key", "pos"])
        out.step_mean = pd.read_parquet(directory / "template_step.parquet").set_index("key")
        out.overall = np.asarray(json.loads((directory / "template_overall.json").read_text()))
        return out


class ClassicModel:
    name = "classic"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = dict(params or {})
        self.info: dict[str, Any] = {}

    def fit(self, train: WindowSet, val: WindowSet, ctx: dict[str, Any]) -> dict[str, Any]:
        return {}

    def predict(self, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def save(self, directory: Path) -> None:
        (directory / "classic.json").write_text(json.dumps({"name": self.name, "params": self.params,
                                                            "info": self.info}, default=str))

    def load_state(self, directory: Path) -> None:
        doc = json.loads((directory / "classic.json").read_text())
        self.info = doc.get("info", {})
        self.residual = self.info.get("residual", "none")


class Persistence(ClassicModel):
    name = "persistence"

    def predict(self, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
        channels = ctx.get("target_channels")
        if channels is None:
            raise ValueError("persistence needs the target among the inputs (forecast task)")
        last = ws.x[torch.as_tensor(ws.ends_np[idx], device=ws.device)][:, channels].cpu().numpy()
        return np.repeat(last[:, None, :], len(ws.horizons), axis=1)


class Template(ClassicModel):
    name = "template"

    def predict(self, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
        template = getattr(ws, "template", None)
        if template is None:
            raise ValueError("template values were not attached to this window set")
        return template[ws.target_rows(idx)]


class StepSchedule:
    """Typical duration and next step of every recipe step key, from the train runs.

    ``future`` projects (step key, position) forward by a number of samples: the current step lasts its typical
    duration, then the most frequent next step follows with its typical duration, and so on. A step that has
    already run longer than typical ends now; a step never seen ending lasts forever.
    """

    def __init__(self, cap: int) -> None:
        self.cap = int(cap)  # step_pos is capped at this many samples in the bundles
        self.duration: dict[int, int] = {}
        self.next: dict[int, int] = {}
        self.info: dict[str, Any] = {}

    def fit(self, bundle: Bundle) -> StepSchedule:
        key = np.asarray(bundle.step_key, dtype=np.int64)
        seg = np.asarray(bundle.seg_id)
        change = np.r_[True, (key[1:] != key[:-1]) | (seg[1:] != seg[:-1])]
        starts = np.flatnonzero(change)
        lengths = np.diff(np.r_[starts, len(key)])
        rows = []
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            if seg[a] != seg[b] or i == 0 or seg[starts[i - 1]] != seg[a]:
                continue  # first or last step of a segment: its true length or successor is unknown
            rows.append((int(key[a]), int(lengths[i]), int(key[b])))
        frame = pd.DataFrame(rows, columns=["key", "length", "next"])
        if len(frame):
            self.duration = {int(k): int(round(v)) for k, v in frame.groupby("key")["length"].median().items()}
            self.next = {int(k): int(g["next"].mode().iloc[0]) for k, g in frame.groupby("key")}
            spread = frame.groupby("key")["length"].agg(lambda v: float(np.percentile(v, 90) - np.percentile(v, 10)))
            weight = frame.groupby("key")["length"].sum()
            fixed = spread[spread <= 1].index
            self.info = {"steps": len(self.duration), "fixed_duration_steps": int(len(fixed)),
                         "fixed_duration_share": round(float(weight[fixed].sum() / weight.sum()), 4)}
        return self

    def future(self, key: np.ndarray, pos: np.ndarray, ahead: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(key, pos) ``(n, H)`` after ``ahead`` ``(H,)`` samples from each (key, pos) ``(n,)``."""

        key = np.asarray(key, dtype=np.int64)
        pos = np.asarray(pos, dtype=np.int64)
        ahead = np.asarray(ahead, dtype=np.int64)
        span = int(ahead.max()) + 1 if len(ahead) else 1
        known = sorted(k for k in self.duration if k in self.next)
        index = {k: i for i, k in enumerate(known)}
        # after_key[i, t], after_pos[i, t]: where the plan is t samples after step known[i] ends
        after_key = np.empty((len(known), span), dtype=np.int64)
        after_pos = np.empty((len(known), span), dtype=np.int64)
        for i, k in enumerate(known):
            t, cur = 0, self.next.get(k)
            while t < span:
                if cur is None:
                    break
                d = self.duration.get(cur)
                n = span - t if d is None or cur not in self.next else min(max(d, 1), span - t)
                after_key[i, t:t + n] = cur
                after_pos[i, t:t + n] = np.arange(n)
                t += n
                cur = self.next.get(cur) if d is not None else None
            if t < span:  # chain ended on a step never seen ending: it lasts
                last = after_key[i, t - 1] if t else k
                base = after_pos[i, t - 1] + 1 if t else 0
                after_key[i, t:] = last
                after_pos[i, t:] = base + np.arange(span - t)
        row = pd.Series(key).map(index).to_numpy()
        has = ~pd.isna(row)
        d = np.full(len(key), -1, dtype=np.int64)
        d[has] = np.asarray([self.duration[k] for k in key[has]], dtype=np.int64)
        remaining = np.maximum(d - pos, 0)[:, None]
        h = ahead[None, :]
        stay = (~has)[:, None] | (h < remaining)
        out_key = np.broadcast_to(key[:, None], stay.shape).copy()
        out_pos = (pos[:, None] + h).copy()
        moved = ~stay
        if moved.any():
            r = np.broadcast_to(np.where(has, row, 0).astype(np.int64)[:, None], stay.shape)[moved]
            t = (h - remaining)[moved]
            out_key[moved] = after_key[r, t]
            out_pos[moved] = after_pos[r, t]
        return out_key, np.minimum(out_pos, self.cap)

    def stays(self, key: np.ndarray, pos: np.ndarray, ahead: np.ndarray) -> np.ndarray:
        """Whether the plan keeps each (key, pos) ``(n,)`` in its current step ``ahead`` ``(H,)`` samples later
        ``(n, H)``: the same rule as :meth:`future` (a step never seen ending lasts)."""

        key = np.asarray(key, dtype=np.int64)
        pos = np.asarray(pos, dtype=np.int64)
        ahead = np.asarray(ahead, dtype=np.int64)
        known = pd.Series({k: v for k, v in self.duration.items() if k in self.next}, dtype="float64")
        d = pd.Series(key).map(known).to_numpy(dtype=np.float64)
        has = ~np.isnan(d)
        remaining = np.where(has, np.maximum(np.nan_to_num(d, nan=0.0) - pos, 0.0), 0.0)
        return (~has)[:, None] | (ahead[None, :] < remaining[:, None])

    def left(self, key: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Samples the plan leaves in each (key, pos)'s current step ``(n,)``: its typical duration minus the position,
        never below 0; a step never seen ending (it lasts, as in :meth:`future`) counts as ``cap`` samples."""

        key = np.asarray(key, dtype=np.int64)
        pos = np.asarray(pos, dtype=np.float64)
        known = pd.Series({k: v for k, v in self.duration.items() if k in self.next}, dtype="float64")
        d = pd.Series(key).map(known).to_numpy(dtype=np.float64)
        return np.where(np.isnan(d), float(self.cap), np.maximum(np.nan_to_num(d, nan=0.0) - pos, 0.0))

    def save(self, directory: Path) -> None:
        (directory / "schedule.json").write_text(json.dumps(
            {"cap": self.cap, "duration": {str(k): v for k, v in self.duration.items()},
             "next": {str(k): v for k, v in self.next.items()}, "info": self.info}))

    @classmethod
    def load(cls, directory: Path) -> StepSchedule:
        doc = json.loads((directory / "schedule.json").read_text())
        out = cls(doc["cap"])
        out.duration = {int(k): int(v) for k, v in doc["duration"].items()}
        out.next = {int(k): int(v) for k, v in doc["next"].items()}
        out.info = doc.get("info", {})
        return out


def plan_columns(bundle: Bundle, template: RecipeTemplate, schedule: StepSchedule,
                 horizons: tuple[int, ...] | list[int]) -> np.ndarray:
    """The recipe plan at every row of ``bundle`` for the 3단계 N2 forecast inputs, ``(rows, 1 + H)`` in the units
    the template was fitted in (the target's standardized units): the recipe mean at the row's own step and
    position, then at each horizon the recipe mean where the plan puts the run (:meth:`StepSchedule.future`, the
    ``schedule`` baseline's forecast made at that row). Template and plan come from the train runs; a row only
    uses its own step and position, never the trace's future."""

    key, pos = np.asarray(bundle.step_key), np.asarray(bundle.step_pos)
    ahead = np.asarray(list(horizons), dtype=np.int64)
    out = np.empty((len(key), 1 + len(ahead)), dtype=np.float32)
    out[:, 0] = template.lookup(key, pos)[:, 0]
    if len(ahead):
        keys, at = schedule.future(key, pos, ahead)
        out[:, 1:] = template.lookup(keys.reshape(-1), at.reshape(-1))[:, 0].reshape(len(key), len(ahead))
    return out


def schedule_forecast(recipe: RecipeTemplate, plan: StepSchedule, key: np.ndarray, pos: np.ndarray,
                      horizons: tuple[int, ...] | list[int], chunk: int = 200_000) -> np.ndarray:
    """The ``schedule`` baseline's forecast ``(n, H, T)`` made at rows whose step is (key, pos) ``(n,)``: the recipe mean
    where the train runs' step plan puts the run after each horizon. Looked up ``chunk`` rows at a time."""

    key, pos = np.asarray(key), np.asarray(pos)
    ahead = np.asarray(list(horizons), dtype=np.int64)
    parts = []
    for start in range(0, len(key), chunk):
        keys, at = plan.future(key[start : start + chunk], pos[start : start + chunk], ahead)
        values = recipe.lookup(keys.reshape(-1), at.reshape(-1))
        parts.append(values.reshape(len(keys), len(ahead), -1).astype(np.float32))
    width = len(recipe.overall) if recipe.overall is not None else 1
    return np.concatenate(parts) if parts else np.zeros((0, len(ahead), width), dtype=np.float32)


def run_summary_columns(bundle: Bundle, plan: StepSchedule) -> np.ndarray:
    """The 장기 예측 L1 run summary at every row ``(rows, len(RUN_SUMMARY))`` (:data:`defaults.RUN_SUMMARY`): hours since
    the run's first row, hours spent in ALD cycles since then, log(1 + minutes in the current step) and log(1 + minutes
    the train runs' step plan leaves in it). Each row reads its own run up to itself only."""

    n = bundle.n_rows
    rows = np.arange(n, dtype=np.int64)
    run = np.asarray(bundle.run_index)
    first = np.r_[True, run[1:] != run[:-1]] if n else np.zeros(0, dtype=bool)
    start = np.maximum.accumulate(np.where(first, rows, 0)) if n else rows
    sec = float(bundle.sample_seconds)
    cycle = np.asarray(bundle.in_cycle, dtype=np.float64)
    total = np.cumsum(cycle)
    before = (total - cycle)[start]  # cycle rows before the run's first row
    out = np.empty((n, len(defaults.RUN_SUMMARY)), dtype=np.float32)
    out[:, 0] = (rows - start) * sec / 3600.0
    out[:, 1] = (total - before) * sec / 3600.0
    out[:, 2] = np.log1p(np.asarray(bundle.step_pos, dtype=np.float64) * sec / 60.0)
    out[:, 3] = np.log1p(plan.left(np.asarray(bundle.step_key), np.asarray(bundle.step_pos)) * sec / 60.0)
    return out


class Schedule(ClassicModel):
    """Recipe template at the step the recipe plan puts at the target time (no future timing from the trace)."""

    name = "schedule"

    def predict(self, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
        recipe, plan = getattr(ws, "recipe", None), getattr(ws, "schedule", None)
        if recipe is None or plan is None:
            raise ValueError("the recipe template and step schedule were not attached to this window set")
        ends = ws.ends_np[idx]
        return schedule_forecast(recipe, plan, np.asarray(ws.step_key)[ends], np.asarray(ws.step_pos)[ends],
                                 ws.horizons)



# ----------------------------------------------------------------------------- 장기 예측 L0 기준선

def _target_channel(ctx: dict[str, Any], name: str) -> int:
    channels = ctx.get("target_channels")
    if not channels:
        raise ValueError(f"{name} needs the target among the inputs (forecast task)")
    return int(channels[0])


def deviation_features(ws: WindowSet, idx: np.ndarray, channel: int) -> np.ndarray:
    """The target's deviation from the recipe mean in each window ``(n, 2)``: at the last row and averaged over the
    window, in the target's standardized units. Only the window's own rows of the target input are read."""

    template = getattr(ws, "template", None)
    if template is None:
        raise ValueError("template values were not attached to this window set")
    d = ws.x[:, channel].cpu().numpy().astype(np.float64) - np.asarray(template, dtype=np.float64)[:, 0]
    total = np.concatenate([[0.0], np.cumsum(d)])
    ends = ws.ends_np[idx]
    span = int(ws.context)  # windows never cross a segment start, so the sum stays inside the run
    return np.stack([d[ends], (total[ends + 1] - total[ends + 1 - span]) / span], axis=1)


def lad_weights(x: np.ndarray, r: np.ndarray, *, ridge: float = 1e-3, iterations: int = 25) -> np.ndarray:
    """Weights ``w`` of ``r ≈ x @ w`` (no intercept) that minimise the absolute error, by reweighted least squares;
    a small ridge keeps two nearly equal columns from cancelling out."""

    x = np.asarray(x, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    n, p = x.shape
    if n < max(p, 1) * 10:
        return np.zeros(p)
    eye = np.eye(p) * ridge * max(float(np.mean(np.sum(x * x, axis=1))), 1e-12)
    eps = max(1e-6, 1e-3 * float(np.median(np.abs(r))))
    weights = np.ones(n)
    w = np.zeros(p)
    for _ in range(iterations):
        xw = x * weights[:, None]
        total = float(weights.sum())
        w = np.linalg.solve(xw.T @ x / total + eye, xw.T @ r / total)
        weights = 1.0 / np.maximum(np.abs(r - x @ w), eps)
    return w


class Offset(ClassicModel):
    """레시피 + 지금 편차 유지: the recipe mean where the run will be at each horizon, plus the target's current
    deviation from the recipe mean (last row and window mean) with weights fitted per horizon on the train windows
    (least absolute error), separately for "the plan keeps the current step" and "the plan has moved on".

    ``timing: plan`` places the run at the target time with the train runs' step plan (:class:`StepSchedule`, as the
    ``schedule`` baseline); ``timing: actual`` reads the step that really runs then (as ``template``): a reference
    for how much knowing the future step timing is worth, not a forecast one could make."""

    name = "offset"
    DEFAULTS: ClassVar[dict[str, Any]] = dict(defaults.OFFSET)
    MIN_GROUP = 200  # fewer train windows in a group: that group uses the pooled weights

    def _timing(self) -> str:
        timing = str({**self.DEFAULTS, **self.params}["timing"])
        if timing not in ("plan", "actual"):
            raise ValueError(f"offset timing must be plan or actual: {timing!r}")
        return timing

    def base(self, ws: WindowSet, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recipe mean ``(n, H)`` where the run is at each horizon, and whether the plan keeps the step ``(n, H)``."""

        recipe, plan = getattr(ws, "recipe", None), getattr(ws, "schedule", None)
        if recipe is None or plan is None or getattr(ws, "template", None) is None:
            raise ValueError("the recipe template and step schedule were not attached to this window set")
        ends = ws.ends_np[idx]
        key, pos = np.asarray(ws.step_key)[ends], np.asarray(ws.step_pos)[ends]
        ahead = np.asarray(ws.horizons)
        stays = plan.stays(key, pos, ahead)
        if self._timing() == "actual":
            base = np.asarray(ws.template)[ws.target_rows(idx)][..., 0]
        else:
            keys, at = plan.future(key, pos, ahead)
            base = recipe.lookup(keys.reshape(-1), at.reshape(-1))[:, 0].reshape(len(idx), len(ahead))
        return base.astype(np.float64), stays

    def fit(self, train: WindowSet, val: WindowSet, ctx: dict[str, Any]) -> dict[str, Any]:
        p = {**self.DEFAULTS, **self.params}
        channel = _target_channel(ctx, self.name)
        tidx = evenly_spaced(len(train), int(p["max_train_windows"]))
        base, stays = self.base(train, tidx)
        feats = deviation_features(train, tidx, channel)
        y = target_matrix(train, tidx)[..., 0].astype(np.float64)
        n_h = len(train.horizons)
        self.weights = np.zeros((n_h, 2, 2))  # horizon × (plan moved on, plan keeps the step) × (last, window mean)
        counts = np.zeros((n_h, 2), dtype=np.int64)
        for h in range(n_h):
            r = y[:, h] - base[:, h]
            pooled = lad_weights(feats, r)
            for g in (0, 1):
                mask = stays[:, h] == bool(g)
                counts[h, g] = int(mask.sum())
                self.weights[h, g] = lad_weights(feats[mask], r[mask]) if mask.sum() >= self.MIN_GROUP else pooled
        self.info = {"timing": self._timing(), "train_windows": len(tidx), "weights": self.weights.tolist(),
                     "group_windows": counts.tolist(), "residual": "none"}
        return self.info

    def predict(self, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
        channel = _target_channel(ctx, self.name)
        base, stays = self.base(ws, idx)
        feats = deviation_features(ws, idx, channel)
        n_h = len(ws.horizons)
        coef = self.weights[np.arange(n_h)[None, :], stays.astype(np.int64)]  # (n, H, 2)
        pred = base + np.einsum("nhk,nk->nh", coef, feats)
        return pred[..., None].astype(np.float32)

    def load_state(self, directory: Path) -> None:
        super().load_state(directory)
        self.weights = np.asarray(self.info["weights"], dtype=np.float64)


def run_minutes(ws: WindowSet, rows: np.ndarray) -> np.ndarray:
    """Minutes since the first row of each row's run (known while the run goes on)."""

    run = np.asarray(ws.run_index)
    uniq, first = np.unique(run, return_index=True)
    start = np.zeros(int(uniq.max()) + 1, dtype=np.int64)
    start[uniq] = first
    return (rows - start[run[rows]]) * float(ws.sample_seconds) / 60.0


def distinct_runs(nb: np.ndarray, runs: np.ndarray, k: int) -> np.ndarray:
    """Per row of neighbour indices (nearest first), the first ``k`` from different runs; ``-1`` pads the rest."""

    r = runs[nb]
    order = np.argsort(r, axis=1, kind="stable")  # by run; ties keep the distance order
    sorted_runs = np.take_along_axis(r, order, axis=1)
    first_sorted = np.ones_like(sorted_runs, dtype=bool)
    first_sorted[:, 1:] = sorted_runs[:, 1:] != sorted_runs[:, :-1]
    first = np.zeros_like(first_sorted)
    np.put_along_axis(first, order, first_sorted, axis=1)
    rank = np.cumsum(first, axis=1)
    keep = first & (rank <= k)
    out = np.full((len(nb), k), -1, dtype=np.int64)
    rows, cols = np.nonzero(keep)
    out[rows, rank[rows, cols] - 1] = nb[rows, cols]
    return out


class Analog(ClassicModel):
    """궤적 완성: for each moment, the ``k`` most similar moments of the train runs and the median of what followed
    them at each horizon, plus the part of the current deviation those moments do not share.

    Similar = the same recipe step, then near in (position in the step, the deviation from the recipe mean at the
    last row and over the window, minutes since the run started), at most one moment per train run. The futures carry
    the real spread of step timings, which the single plan of ``schedule`` and ``offset`` does not. The weight of the
    remaining deviation is fitted per horizon on train windows matched only to the other half of the train runs
    (a run is never its own neighbour)."""

    name = "analog"
    DEFAULTS: ClassVar[dict[str, Any]] = dict(defaults.ANALOG)

    def _p(self) -> dict[str, Any]:
        return {**self.DEFAULTS, **self.params}

    @staticmethod
    def _need(ws: WindowSet) -> None:
        for attr in ("template", "recipe", "schedule", "step_key", "step_pos", "run_index", "sample_seconds"):
            if getattr(ws, attr, None) is None:
                raise ValueError(f"analog needs {attr} attached to this window set")

    def moments(self, ws: WindowSet, idx: np.ndarray, channel: int) -> dict[str, np.ndarray]:
        self._need(ws)
        ends = ws.ends_np[idx]
        dev = deviation_features(ws, idx, channel)
        return {"key": np.asarray(ws.step_key, dtype=np.int64)[ends],
                "pos": np.asarray(ws.step_pos, dtype=np.float64)[ends] * float(ws.sample_seconds),
                "run": np.asarray(ws.run_index, dtype=np.int64)[ends], "dev": dev,
                "minutes": run_minutes(ws, ends)}

    def _scaled(self, m: dict[str, np.ndarray], key: int) -> np.ndarray:
        """Distance coordinates of moments of one step key: position, deviation (in that step's spread), run time."""

        p = self._p()
        spread = self.spread.get(int(key), self.spread_all)
        return np.column_stack([np.asarray(m["pos"], dtype=np.float64) / float(p["pos_seconds"]),
                                np.asarray(m["dev"], dtype=np.float64) / spread,
                                np.asarray(m["minutes"], dtype=np.float64) / float(p["run_minutes"])])

    def _trees(self, mask: np.ndarray | None = None) -> dict[int, tuple[Any, np.ndarray]]:
        from scipy.spatial import cKDTree

        mem = self.memory
        keep = np.ones(len(mem["key"]), dtype=bool) if mask is None else mask
        out = {}
        for k in np.unique(mem["key"][keep]):
            rows = np.flatnonzero(keep & (mem["key"] == k))
            out[int(k)] = (cKDTree(self._scaled({n: mem[n][rows] for n in ("pos", "dev", "minutes")}, int(k))), rows)
        return out

    def _complete(self, q: dict[str, np.ndarray], trees: dict[int, tuple[Any, np.ndarray]]
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Median future ``(n, H)`` and median last-row deviation ``(n,)`` of each query's matched moments, and
        whether any were found ``(n,)``."""

        p = self._p()
        k = int(p["k"])
        n_h = self.memory["future"].shape[1]
        future = np.full((len(q["key"]), n_h), np.nan)
        dev = np.full(len(q["key"]), np.nan)
        for key in np.unique(q["key"]):
            if int(key) not in trees:
                continue
            tree, rows = trees[int(key)]
            at = np.flatnonzero(q["key"] == key)
            kq = min(4 * k, len(rows))
            for start in range(0, len(at), 20_000):
                part = at[start:start + 20_000]
                x = self._scaled({n: q[n][part] for n in ("pos", "dev", "minutes")}, int(key))
                _, nb = tree.query(x, k=kq, workers=-1)
                nb = rows[np.asarray(nb).reshape(len(part), -1)]
                pick = distinct_runs(nb, self.memory["run"], k)
                valid = pick >= 0
                safe = np.where(valid, pick, 0)
                fut = np.where(valid[..., None], self.memory["future"][safe], np.nan)
                last = np.where(valid, self.memory["dev"][safe, 0], np.nan)
                future[part] = np.nanmedian(fut, axis=1)
                dev[part] = np.nanmedian(last, axis=1)
        return future, dev, ~np.isnan(dev)

    def fit(self, train: WindowSet, val: WindowSet, ctx: dict[str, Any]) -> dict[str, Any]:
        p = self._p()
        channel = _target_channel(ctx, self.name)
        midx = evenly_spaced(len(train), int(p["max_memory"]))
        m = self.moments(train, midx, channel)
        future = target_matrix(train, midx)[..., 0].astype(np.float32)
        self.memory = {"key": m["key"], "pos": m["pos"].astype(np.float32), "run": m["run"],
                       "dev": m["dev"].astype(np.float32), "minutes": m["minutes"].astype(np.float32),
                       "future": future}
        self._set_spread()
        # The weight of the remaining deviation: train windows matched to the other half of the train runs.
        runs = np.unique(m["run"])
        half = np.isin(self.memory["run"], runs[::2])
        fidx = evenly_spaced(len(train), int(p["max_fit_windows"]))
        q = self.moments(train, fidx, channel)
        y = target_matrix(train, fidx)[..., 0].astype(np.float64)
        q_half = np.isin(q["run"], runs[::2])
        fut = np.full(y.shape, np.nan)
        dnb = np.full(len(fidx), np.nan)
        for mine, other in ((q_half, ~half), (~q_half, half)):
            if mine.any() and other.any():
                sub = {n: v[mine] for n, v in q.items()}
                f, d, _ = self._complete(sub, self._trees(other))
                fut[mine], dnb[mine] = f, d
        ok = ~np.isnan(dnb)
        gap = q["dev"][:, 0] - dnb
        self.alpha = np.array([lad_weights(gap[ok, None], y[ok, h] - fut[ok, h])[0] if ok.sum() else 0.0
                               for h in range(y.shape[1])])
        self.info = {"k": int(p["k"]), "memory": len(midx), "memory_runs": len(runs),
                     "alpha": self.alpha.tolist(), "fit_windows": int(ok.sum()), "residual": "none"}
        return self.info

    def _set_spread(self) -> None:
        dev = self.memory["dev"].astype(np.float64)
        self.spread_all = np.maximum(dev.std(axis=0), 1e-6)
        frame = pd.DataFrame(dev, columns=["a", "b"])
        frame["key"] = self.memory["key"]
        by_key = frame.groupby("key")[["a", "b"]].std(ddof=0).fillna(0.0)
        floor = np.maximum(0.1 * self.spread_all, 1e-6)
        self.spread = {int(k): np.maximum(row.to_numpy(), floor) for k, row in by_key.iterrows()}

    def predict(self, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
        channel = _target_channel(ctx, self.name)
        q = self.moments(ws, idx, channel)
        trees = getattr(self, "_all_trees", None)
        if trees is None:
            trees = self._all_trees = self._trees()
        future, dnb, found = self._complete(q, trees)
        pred = future + self.alpha[None, :] * (q["dev"][:, :1] - dnb[:, None])
        if not found.all():  # a step no train run had: the recipe mean where the plan puts the run
            miss = np.flatnonzero(~found)
            pred[miss] = Schedule().predict(ws, idx[miss], ctx)[..., 0]
        self.info["fallback_windows"] = int((~found).sum())
        return pred[..., None].astype(np.float32)

    def save(self, directory: Path) -> None:
        super().save(directory)
        mem = self.memory
        np.savez_compressed(directory / "analog.npz", key=mem["key"].astype(np.int64), pos=mem["pos"],
                            run=mem["run"].astype(np.int32), dev=mem["dev"], minutes=mem["minutes"],
                            future=mem["future"], alpha=self.alpha)

    def load_state(self, directory: Path) -> None:
        super().load_state(directory)
        state = np.load(directory / "analog.npz")
        self.memory = {n: state[n] for n in ("key", "pos", "run", "dev", "minutes", "future")}
        self.alpha = state["alpha"].astype(np.float64)
        self._set_spread()

def residual_mode(params: dict[str, Any], ws: WindowSet, ctx: dict[str, Any]) -> str:
    mode = str(params.get("residual", "auto"))
    if mode != "auto":
        return mode
    if ctx.get("target_channels") is not None:
        return "persistence"
    if getattr(ws, "template", None) is not None:
        return "template"
    return "none"


def base_prediction(mode: str, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray | float:
    if mode == "persistence":
        return Persistence().predict(ws, idx, ctx)
    if mode == "template":
        return Template().predict(ws, idx, ctx)
    return 0.0


def _train_sample(ws: WindowSet, limit: int, seed: int) -> np.ndarray:
    if len(ws) <= limit:
        return np.arange(len(ws))
    return np.sort(np.random.default_rng(seed).choice(len(ws), size=limit, replace=False))


class Ridge(ClassicModel):
    """Closed-form ridge on standardized window features; alpha picked on validation.

    Solves ``(XᵀX/n + αI) w = Xᵀy/n``, so α is on the scale of feature correlations.
    """

    name = "ridge"
    ALPHAS = defaults.RIDGE_ALPHAS

    def fit(self, train: WindowSet, val: WindowSet, ctx: dict[str, Any]) -> dict[str, Any]:
        limit = int(self.params.get("max_train_windows", 300_000))
        tidx = _train_sample(train, limit, ctx.get("seed", 0))
        vidx = evenly_spaced(len(val), int(self.params.get("max_val_windows", 100_000)))
        self.residual = residual_mode(self.params, train, ctx)
        xt = feature_matrix(train, tidx).astype(np.float64)
        yt = (target_matrix(train, tidx) - base_prediction(self.residual, train, tidx, ctx)).reshape(len(tidx), -1)
        yt = yt.astype(np.float64)
        self.mu, self.sd = xt.mean(0), xt.std(0)
        self.sd[self.sd < 1e-8] = 1.0
        xt = (xt - self.mu) / self.sd
        self.y_mu = yt.mean(0)
        gram, rhs = xt.T @ xt / len(xt), xt.T @ (yt - self.y_mu) / len(xt)
        xv = (feature_matrix(val, vidx).astype(np.float64) - self.mu) / self.sd
        yv = (target_matrix(val, vidx) - base_prediction(self.residual, val, vidx, ctx)).reshape(len(vidx), -1)
        alphas = [float(a) for a in self.params.get("alphas", self.ALPHAS)]
        scores = {}
        best = None
        for alpha in alphas:
            w = np.linalg.solve(gram + alpha * np.eye(len(gram)), rhs)
            mse = float(np.mean((xv @ w + self.y_mu - yv) ** 2))
            scores[alpha] = mse
            if best is None or mse < best[0]:
                best = (mse, alpha, w)
        assert best is not None
        self.w, self.alpha = best[2], best[1]
        self.info = {"alpha": self.alpha, "val_mse_by_alpha": scores, "train_windows": len(tidx),
                     "features": int(xt.shape[1]), "residual": self.residual}
        return self.info

    def predict(self, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
        out = []
        for start in range(0, len(idx), 65_536):
            part = idx[start : start + 65_536]
            x = (feature_matrix(ws, part).astype(np.float64) - self.mu) / self.sd
            out.append(x @ self.w + self.y_mu)
        pred = np.concatenate(out).reshape(len(idx), len(ws.horizons), -1)
        return (pred + base_prediction(self.residual, ws, idx, ctx)).astype(np.float32)

    def save(self, directory: Path) -> None:
        super().save(directory)
        np.savez(directory / "ridge.npz", w=self.w, mu=self.mu, sd=self.sd, y_mu=self.y_mu)

    def load_state(self, directory: Path) -> None:
        super().load_state(directory)
        state = np.load(directory / "ridge.npz")
        self.w, self.mu, self.sd, self.y_mu = state["w"], state["mu"], state["sd"], state["y_mu"]


class LightGBM(ClassicModel):
    """Gradient-boosted trees (LightGBM; sklearn HistGradientBoosting if LightGBM is missing)."""

    name = "lightgbm"
    DEFAULTS = dict(defaults.LIGHTGBM)

    def fit(self, train: WindowSet, val: WindowSet, ctx: dict[str, Any]) -> dict[str, Any]:
        p = {**self.DEFAULTS, **self.params}
        tidx = _train_sample(train, int(p["max_train_windows"]), ctx.get("seed", 0))
        vidx = evenly_spaced(len(val), int(p["max_val_windows"]))
        self.residual = residual_mode(self.params, train, ctx)
        xt, xv = feature_matrix(train, tidx), feature_matrix(val, vidx)
        yt = (target_matrix(train, tidx) - base_prediction(self.residual, train, tidx, ctx)).reshape(len(tidx), -1)
        yv = (target_matrix(val, vidx) - base_prediction(self.residual, val, vidx, ctx)).reshape(len(vidx), -1)
        n_jobs = int(ctx.get("n_jobs") or os.cpu_count() or 1)
        self.models: list[Any] = []
        try:
            import lightgbm as lgb
        except ImportError:
            lgb = None
        iterations = []
        for j in range(yt.shape[1]):
            if lgb is not None:
                model = lgb.LGBMRegressor(
                    objective=str(p["objective"]), n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
                    num_leaves=int(p["num_leaves"]), min_child_samples=int(p["min_child_samples"]),
                    subsample=float(p["subsample"]), subsample_freq=int(p["subsample_freq"]),
                    colsample_bytree=float(p["colsample_bytree"]), n_jobs=n_jobs,
                    random_state=int(ctx.get("seed", 0)), verbose=-1,
                )
                model.fit(xt, np.ascontiguousarray(yt[:, j]), eval_set=[(xv, np.ascontiguousarray(yv[:, j]))],
                          callbacks=[lgb.early_stopping(int(p["early_stopping_rounds"]), verbose=False)])
                iterations.append(int(model.best_iteration_ or p["n_estimators"]))
                self.backend = "lightgbm"
            else:
                from sklearn.ensemble import HistGradientBoostingRegressor

                loss = {"l1": "absolute_error", "huber": "squared_error"}.get(str(p["objective"]), "squared_error")
                model = HistGradientBoostingRegressor(
                    loss=loss, max_iter=min(int(p["n_estimators"]), 500), learning_rate=float(p["learning_rate"]),
                    max_leaf_nodes=int(p["num_leaves"]), min_samples_leaf=int(p["min_child_samples"]),
                    early_stopping=True, random_state=int(ctx.get("seed", 0)),
                )
                model.fit(xt, np.ascontiguousarray(yt[:, j]))
                iterations.append(int(model.n_iter_))
                self.backend = "sklearn_hgb"
            self.models.append(model)
        self.info = {"backend": self.backend, "iterations": iterations, "train_windows": len(tidx),
                     "features": int(xt.shape[1]), "residual": self.residual}
        return self.info

    def predict(self, ws: WindowSet, idx: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
        out = []
        for start in range(0, len(idx), 65_536):
            x = feature_matrix(ws, idx[start : start + 65_536])
            out.append(np.stack([m.predict(x) for m in self.models], axis=1))
        pred = np.concatenate(out).reshape(len(idx), len(ws.horizons), -1)
        return (pred + base_prediction(self.residual, ws, idx, ctx)).astype(np.float32)

    def save(self, directory: Path) -> None:
        super().save(directory)
        import joblib

        joblib.dump(self.models, directory / "lightgbm.joblib")

    def load_state(self, directory: Path) -> None:
        super().load_state(directory)
        import joblib

        self.models = joblib.load(directory / "lightgbm.joblib")


CLASSIC_REGISTRY: dict[str, type[ClassicModel]] = {
    "persistence": Persistence,
    "template": Template,
    "schedule": Schedule,
    "offset": Offset,
    "analog": Analog,
    "ridge": Ridge,
    "lightgbm": LightGBM,
}
