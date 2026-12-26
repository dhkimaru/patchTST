"""End-to-end training on synthetic traces (CPU): prepare → baselines → models → summary → final test."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from ald_lab.journal import Journal  # noqa: E402
from ald_lab.models.deep import build_deep_model  # noqa: E402
from ald_lab.paths import resolve_paths  # noqa: E402
from ald_lab.training.config import expand_jobs, load_experiment, resolve_inputs  # noqa: E402
from ald_lab.training.prepare import build_bundle, run_arrays  # noqa: E402
from ald_lab.training.runner import run_experiment, run_final_test  # noqa: E402
from ald_lab.training.windows import WindowSet, window_ends  # noqa: E402
from ald_lab.data.splits import load_split  # noqa: E402
from ald_lab.data.raw import read_trace_csv  # noqa: E402

from .conftest import make_trace  # noqa: E402

RUNS = {"standard_trace_001": "train", "standard_trace_002": "train", "standard_trace_003": "train",
        "standard_trace_004": "validation", "standard_trace_005": "validation", "standard_trace_006": "test"}


@pytest.fixture
def lab(tmp_path: Path):
    data = tmp_path / "traces"
    data.mkdir()
    for i, run_id in enumerate(RUNS, start=1):
        frame = make_trace(f"2025-04-{10 + i} 10:00:00", seed=i, n_cycles=25,
                           gap_after_row=300 if run_id == "standard_trace_002" else None)
        frame.to_csv(data / f"{run_id}.csv", index=False)
    split = {"split_id": "synthetic", "excluded": [],
             **{p: [r for r, q in RUNS.items() if q == p] for p in ("train", "validation", "test")}}
    split_path = tmp_path / "split.yaml"
    split_path.write_text(yaml.safe_dump(split))
    paths = resolve_paths(data_root=data, work_root=tmp_path / "work")
    return paths, split_path


def _config(tmp_path: Path, split_path: Path, **overrides) -> Path:
    doc = {
        "name": "synthetic",
        "task": "forecast",
        "targets": ["VG11"],
        "data": {"split": str(split_path), "sample_seconds": 1.0, "region": "all", "inputs": "all"},
        "window": {"context_seconds": 16, "horizons_seconds": [2, 4]},
        "train": {"batch_size": 64, "max_epochs": 2, "windows_per_epoch": 256, "val_windows": 128, "patience": 2},
        "seeds": [1],
        "models": [
            "ridge",
            {"name": "lightgbm", "params": {"n_estimators": 20}},
            {"name": "patchtst", "params": {"patch_seconds": 4, "stride_seconds": 2, "d_model": 16, "n_heads": 2,
                                            "n_layers": 1, "d_ff": 32}, "grid": {"channel_mode": ["independent", "mixing"]}},
            {"name": "dlinear", "params": {"kernel": 5, "d_rep": 8}},
            {"name": "itransformer", "params": {"d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32}},
            {"name": "gru", "params": {"hidden": 16, "n_layers": 1, "train.lr": 0.003}},
        ],
    }
    for key, value in overrides.items():
        doc[key] = value
    path = tmp_path / f"{doc['name']}.yaml"
    path.write_text(yaml.safe_dump(doc, allow_unicode=True))
    return path


def test_runs_started_in_the_same_second_keep_their_own_folders(tmp_path):
    """Two runs of one experiment within a second used to share a folder, the second overwriting the first's jobs."""

    from ald_lab.training.runner import new_run_dir

    first, second = new_run_dir(tmp_path / "x"), new_run_dir(tmp_path / "x")
    assert first != second and first.is_dir() and second.is_dir() and first.parent == second.parent


def test_block_average_respects_time_breaks(lab):
    paths, _ = lab
    frame = read_trace_csv(paths.data_root / "standard_trace_002.csv")
    arrays = run_arrays(frame, ["VG11", "TempAct_C"], factor=2)
    # The 4 s gap after row 300 splits the run into two segments; no block straddles it.
    assert len(arrays["segment_lengths"]) == 2
    assert arrays["segment_lengths"][0] == 301 // 2
    raw = frame["VG11"].to_numpy()
    assert arrays["values"][0, 0] == pytest.approx(raw[:2].mean(), rel=1e-6)


def test_step_aligned_blocks_never_mix_steps(lab, tmp_path, monkeypatch):
    """bin_align "step" restarts the 1 s blocks at every step change; "run" keeps the original grouping and cache key."""
    import hashlib
    from itertools import pairwise

    from ald_lab.training.config import ConfigError
    from ald_lab.training.prepare import PrepareError, _bundle_key

    paths, split_path = lab
    frame = read_trace_csv(paths.data_root / "standard_trace_001.csv").iloc[1:].reset_index(drop=True)  # odd phase
    cols = ["VG11", "ValveAct_29"]
    by_run = run_arrays(frame, cols, factor=2)
    by_step = run_arrays(frame, cols, factor=2, align="step")
    names = frame["step_name"].to_numpy()
    bounds = np.r_[np.flatnonzero(np.r_[True, names[1:] != names[:-1]]), len(names)]
    starts = [s for a, b in pairwise(bounds) for s in range(a, b, 2)]
    last = np.r_[starts[1:], len(frame)] - 1
    assert np.array_equal(by_step["source_rows"], last) and np.array_equal(by_step["source_starts"], starts)
    assert np.array_equal(by_run["source_starts"], by_run["source_rows"] - 1)
    raw = frame[cols].to_numpy()
    for k in (0, 1, len(starts) // 2, len(starts) - 1):
        assert np.allclose(by_step["values"][k], raw[starts[k] : last[k] + 1].mean(axis=0), atol=1e-5)
    assert all(len(set(names[a : b + 1])) == 1 for a, b in zip(starts, last, strict=True))
    # A valve that follows the step label: never half open in a step-aligned block, half open in run-aligned ones.
    assert set(np.unique(by_step["values"][:, 1])) <= {0.0, 1.0} and 0.5 in set(by_run["values"][:, 1])
    first_of_step = np.r_[True, names[last][1:] != names[last][:-1]]
    assert (by_step["step_pos"][first_of_step] == 0).all()
    assert np.allclose(by_run["values"][0], raw[:2].mean(axis=0))  # original grouping unchanged
    doc = {"v": "b2", "split": "s", "part": "train", "runs": ["a"], "dt": 1.0, "cols": ["VG11"]}
    old = hashlib.sha1(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:12]
    assert _bundle_key("s", "train", ["a"], 1.0, ["VG11"]) == old != _bundle_key("s", "train", ["a"], 1.0, ["VG11"], "step")
    with pytest.raises(PrepareError):
        run_arrays(frame, cols, factor=2, align="cycle")
    config = _config(tmp_path, split_path, task="virtual_sensor", name="stepbin", study="stepbin", targets=["TempAct_C"],
                     models=["template", "ridge"], window={"context_seconds": 4},
                     data={"split": str(split_path), "sample_seconds": 1.0, "bin_align": "step", "region": "process",
                           "inputs": "all"})
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    assert json.loads((exp_dir / results["job_dir"].iloc[-1] / "job.json").read_text())["bin_align"] == "step"
    assert any("_stepbin_" in d.name for d in (paths.work_root / "prepared").iterdir())
    # scripts/raw_scale.py scores both groupings on the same 0.5 s rows; blocks differ only around odd steps and the gap.
    import runpy

    ref = _config(tmp_path, split_path, task="virtual_sensor", name="lc51", study="lc51", targets=["TempAct_C"],
                  models=["template", "ridge"], window={"context_seconds": 4},
                  data={"split": str(split_path), "sample_seconds": 1.0, "region": "process", "inputs": "all"})
    assert (pd.read_csv(run_experiment(ref, paths, devices=["cpu"]) / "results.csv")["status"] == "ok").all()
    # 0.5 s rows and cycle-only partners: three groupings and their region pairs on the same raw rows
    for name, region, extra in (("res_05s", "process", {"sample_seconds": 0.5}), ("region_cycle", "cycle", {}),
                                ("stepbin_cycle", "cycle", {"bin_align": "step"}), ("res05_cycle", "cycle", {"sample_seconds": 0.5})):
        cfg = _config(tmp_path, split_path, task="virtual_sensor", name=name, study=name, targets=["TempAct_C"],
                      models=["template", "ridge"], window={"context_seconds": 4},
                      data={"split": str(split_path), "sample_seconds": 1.0, "region": region, "inputs": "all", **extra})
        assert (pd.read_csv(run_experiment(cfg, paths, devices=["cpu"]) / "results.csv")["status"] == "ok").all()
    os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"] = str(paths.work_root), str(paths.data_root)
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "raw_scale.py"), run_name="__main__")
    finally:
        del os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"]
    text = (paths.work_root / "reports" / "raw_scale.txt").read_text(encoding="utf-8")
    assert "[split_v2]" in text and "step 맞춤 ÷ 기존 1초 − 1 (%)" in text
    assert "0.5초 ÷ step 맞춤 − 1 (%)" in text and "[split_v2 · 사이클만]" in text
    hybrid = text.split("## 구간 전용 조합")[1]
    assert all(f"{name} 조합 %" in hybrid for name in ("기존 1초", "step 맞춤", "0.5초"))
    line = next(x for x in text.splitlines() if x.strip().startswith("TempAct_C") and len(x.split()) == 3)
    assert abs(float(line.split()[1])) < 5
    # CV folds where the 1 s grouping has no cycle-only partner (R.PWR, P.POS): the summary compares the 0.5 s pair with
    # the 1 s full-process model, the final setting of those targets.
    for k in (1, 2):
        for name, region, extra in ((f"cv{k}", "process", {}), (f"res05_cv{k}", "process", {"sample_seconds": 0.5}),
                                    (f"res05_cycle_cv{k}", "cycle", {"sample_seconds": 0.5})):
            cfg = _config(tmp_path, split_path, task="virtual_sensor", name=name, study=name, targets=["TempAct_C"],
                          models=["template", "ridge"], window={"context_seconds": 4},
                          data={"split": str(split_path), "sample_seconds": 1.0, "region": region, "inputs": "all", **extra})
            assert (pd.read_csv(run_experiment(cfg, paths, devices=["cpu"]) / "results.csv")["status"] == "ok").all()
    os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"] = str(paths.work_root), str(paths.data_root)
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "raw_scale.py"), run_name="__main__")
    finally:
        del os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"]
    text = (paths.work_root / "reports" / "raw_scale.txt").read_text(encoding="utf-8")
    assert "[교차검증 1]" in text.split("## 구간 전용 조합")[1]
    summary = text.split("교차검증 묶음 요약")[1]
    assert "0.5초 조합 ÷ 1초 공정 전체 − 1 (%)" in summary and "TempAct_C" in summary
    # scripts/step_choice.py: per recipe step, the recipe mean where the other folds say it beats the pair
    import sys

    os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"] = str(paths.work_root), str(paths.data_root)
    argv0 = sys.argv
    sys.argv = ["step_choice.py", "--model", "ridge", "--folds", "2"]
    from ald_lab.training import evaluate

    monkeypatch.setitem(evaluate.LEVEL_SPLITS, "TempAct_C", (500.0, "℃"))  # the synthetic temperature sits around 500: both ranges get rows
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "step_choice.py"), run_name="__main__")
    finally:
        sys.argv = argv0
        del os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"]
    choice = (paths.work_root / "reports" / "step_choice.txt").read_text(encoding="utf-8")
    line = next(x for x in choice.split("[대상별 요약]")[1].splitlines() if x.strip().startswith("TempAct_C"))
    assert line.split()[1] == "2" and "±" in line  # two folds, change as mean ± SD
    decision = json.loads((paths.work_root / "reports" / "step_choice.json").read_text(encoding="utf-8"))["TempAct_C"]
    assert decision["folds"] == 2 and decision["adopt"] == (decision["change_mean"] < 0 and decision["change_max"] < 0)
    assert "[압력 구간별]" in choice and set(decision["levels"]) == set(evaluate.LEVEL_NAMES)
    assert decision["steps"] == [] and all(len(c) == 2 for c in decision["cells"])  # chosen per (step, range) cell
    assert abs(sum(v["rows_pct"] for v in decision["levels"].values()) - 100) < 0.5
    # scripts/pair_test.py opens the test runs only for the chosen targets and scores the 0.5 s region pair there.
    import sys

    os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"] = str(paths.work_root), str(paths.data_root)
    argv = sys.argv
    sys.argv = ["pair_test.py", "--targets", "TempAct_C", "--model", "ridge", "--gpu", "cpu"]
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "pair_test.py"), run_name="__main__")
    finally:
        sys.argv = argv
        del os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"]
    pair = (paths.work_root / "reports" / "pair_test.txt").read_text(encoding="utf-8")
    assert "[시험 run]" in pair and "[검증 run]" in pair and "시험 조합 %" in pair
    opened = [d for d in (paths.work_root / "experiments").glob("*/*") if (d / "test_summary.csv").is_file()]
    assert {d.parent.name for d in opened} == {"res_05s", "res05_cycle"}
    assert set(pd.read_csv(opened[0] / "test_summary.csv")["target"]) == {"TempAct_C"}
    # scripts/export_pair.py packages the pair; ald-predict --cycle-model combines the two models by region.
    from ald_lab.training.predict import main as predict_main
    from ald_lab.training.predict import predict_pair, predict_traces

    os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"] = str(paths.work_root), str(paths.data_root)
    rule = {"adopt": True, "steps": ["SI-FL1", "END"], "folds": 2, "change_mean": -3.0, "change_sd": 1.0,
            "change_max": -1.0, "rows_share": 20.0, "model": "ridge"}
    (paths.work_root / "reports" / "step_choice.json").write_text(json.dumps({"TempAct_C": rule}), encoding="utf-8")
    sys.argv = ["export_pair.py", "--targets", "TempAct_C", "--model", "ridge", "--no-zip"]
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "export_pair.py"), run_name="__main__")
    finally:
        sys.argv = argv
        del os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"]
    package = next((paths.work_root / "packages").glob("pair_*")) / "TempAct_C"
    assert {"full", "cycle", "predict.sh", "predict.bat", "README.txt"} <= {p.name for p in package.iterdir()}
    assert "--cycle-model" in (package / "predict.sh").read_text(encoding="utf-8")
    for script in ("predict.sh", "predict.bat"):  # the step rule chosen on CV folds travels with the package
        assert "--recipe-steps" in (package / script).read_text(encoding="utf-8")
    assert json.loads((package / "recipe_steps.json").read_text(encoding="utf-8"))["steps"] == ["SI-FL1", "END"]
    assert "레시피 평균" in (package / "README.txt").read_text(encoding="utf-8")
    trace = sorted(paths.data_root.glob("standard_trace_*.csv"))[:1]
    pair = predict_pair(package / "full", package / "cycle", trace)
    ruled = predict_pair(package / "full", package / "cycle", trace, recipe_steps=["SI-FL1", "END"])
    hit = ruled["step_name"].isin(["SI-FL1", "END"])
    assert hit.any() and (~hit).any() and "recipe" in pair
    assert np.allclose(ruled.loc[hit, "pred"], ruled.loc[hit, "recipe"]) and ruled.loc[hit, "model_used"].eq("레시피 평균").all()
    assert np.allclose(ruled.loc[~hit, "pred"], pair.loc[~hit, "pred"]) and np.allclose(ruled["pred_model"], pair["pred"])
    cell = predict_pair(package / "full", package / "cycle", trace, recipe_cells=[("SI-FL1", "공정 압력")])
    inside = cell["step_name"].eq("SI-FL1") & (cell["recipe"] <= 500.0)  # TempAct_C split at 500 in this test
    assert inside.any() and cell.loc[inside, "model_used"].eq("레시피 평균").all()
    assert not cell.loc[~inside, "model_used"].eq("레시피 평균").any()
    full = predict_traces(package / "full", trace)
    cyc = predict_traces(package / "cycle", trace)
    assert len(pair) == len(full) and (pair["model_used"] == "사이클 전용").any() and (pair["model_used"] == "공정 전체").any()
    inside = cyc[cyc["in_cycle"]].set_index("timestamp")["pred"]
    took = pair[pair["model_used"] == "사이클 전용"].set_index("timestamp")["pred"]
    assert np.allclose(took.to_numpy(), inside.loc[took.index].to_numpy())
    assert np.allclose(pair.loc[pair["model_used"] == "공정 전체", "pred"], full.loc[pair["model_used"] == "공정 전체", "pred"])
    assert not pair.loc[~pair["in_cycle"], "model_used"].eq("사이클 전용").any()
    out_csv = tmp_path / "pair_pred.csv"
    assert predict_main([str(package / "full"), "--cycle-model", str(package / "cycle"), "--csv", str(trace[0]),
                         "--out", str(out_csv)]) == 0
    assert "model_used" in pd.read_csv(out_csv).columns
    assert predict_main([str(package / "full"), "--cycle-model", str(package / "cycle"), "--csv", str(trace[0]),
                         "--recipe-steps", str(package / "recipe_steps.json"), "--out", str(out_csv)]) == 0
    assert pd.read_csv(out_csv)["model_used"].eq("레시피 평균").any()
    # scripts/step_rule_test.py scores pair, pair + step rule and the recipe mean on validation and (reused) test runs.
    os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"] = str(paths.work_root), str(paths.data_root)
    sys.argv = ["step_rule_test.py", "--model", "ridge", "--gpu", "cpu"]
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "step_rule_test.py"), run_name="__main__")
    finally:
        sys.argv = argv
        del os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"]
    rule_text = (paths.work_root / "reports" / "step_rule_test.txt").read_text(encoding="utf-8")
    assert "[검증 run]" in rule_text and "[시험 run]" in rule_text and "TempAct_C" in rule_text and "규칙 MAE" in rule_text
    assert "[압력 구간별]" in rule_text and "대기압 근처" in rule_text
    # scripts/vs_anomaly.py: out-of-fold residuals per run from the saved CV predictions, ranked against the recipe mean.
    os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"] = str(paths.work_root), str(paths.data_root)
    sys.argv = ["vs_anomaly.py", "--model", "ridge", "--folds", "2", "--runs", "standard_trace_004", "--min-runs", "2"]
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "vs_anomaly.py"), run_name="__main__")
    finally:
        sys.argv = argv
        del os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"]
    anomaly = (paths.work_root / "reports" / "vs_anomaly.txt").read_text(encoding="utf-8")
    for part in ("[1. 이상 run별 요약]", "[2. 대상별 순위]", "[3. 튄 대상이 많은 run]", "[4. 이상 run에서", "TempAct_C"):
        assert part in anomaly, part
    assert "standard_trace_006" not in anomaly  # test runs are never in CV predictions
    with pytest.raises(ValueError):  # the full-process model is not a cycle-only model
        predict_pair(package / "full", package / "full", trace)
    # scripts/vg11_steps.py splits the pair's error by step and run on validation and (reused) test runs, no training.
    os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"] = str(paths.work_root), str(paths.data_root)
    sys.argv = ["vg11_steps.py", "--target", "TempAct_C", "--model", "ridge", "--gpu", "cpu", "--top", "5"]
    try:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "vg11_steps.py"), run_name="__main__")
    finally:
        sys.argv = argv
        del os.environ["ALD_WORK_ROOT"], os.environ["ALD_DATA_ROOT"]
    steps = (paths.work_root / "reports" / "vg11_steps.txt").read_text(encoding="utf-8")
    for part in ("[구간 요약]", "[검증 run · 사이클 밖 step별]", "[시험 run · 사이클 밖 step별]", "[검증 → 시험, 같은 step]",
                 "[전환 직후 3초 · 사이클 밖]", "[run별 · 사이클 밖]", "순위 상관"):
        assert part in steps, part
    bad = _config(tmp_path, split_path, name="bad_align", data={"split": str(split_path), "bin_align": "cycle"})
    with pytest.raises(ConfigError):
        load_experiment(bad)


def test_windows_never_cross_segments(lab):
    paths, split_path = lab
    split = load_split(split_path)
    bundle = build_bundle(paths, split, "train", sample_seconds=1.0, columns=["VG11", "TempAct_C"])
    ends = window_ends(bundle, context=16, horizons=(4,))
    seg = np.asarray(bundle.seg_id)
    assert (seg[ends - 15] == seg[ends]).all() and (seg[ends + 4] == seg[ends]).all()
    ws = WindowSet(np.asarray(bundle.values), np.asarray(bundle.values[:, :1]), ends, context=16, horizons=(2, 4))
    x, y = ws.gather(torch.arange(5))
    assert x.shape == (5, 16, 2) and y.shape == (5, 2, 1)
    e = ends[3]
    assert torch.allclose(x[3, -1], torch.as_tensor(np.asarray(bundle.values[e])))
    assert float(y[3, 1, 0]) == pytest.approx(float(bundle.values[e + 4, 0]))
    with pytest.raises(Exception):
        build_bundle(paths, split, "test", sample_seconds=1.0, columns=["VG11"])  # sealed


def test_virtual_sensor_drops_target_family(lab, tmp_path):
    paths, split_path = lab
    cfg = load_experiment(_config(tmp_path, split_path, task="virtual_sensor"))
    from ald_lab.data.columns import load_column_dictionary

    dictionary, _ = load_column_dictionary()
    inputs, removed = resolve_inputs(cfg, "VG11", usable=["VG11", "PressAct", "AUXMon_VG11", "TempAct_C"],
                                     dictionary=dictionary)
    assert inputs == ["TempAct_C"]
    assert set(removed["대상과 같은 계열·복사본"]) == {"VG11", "PressAct", "AUXMon_VG11"}
    # persistence is not allowed for virtual sensors; the template baseline is added automatically
    assert [m.name for m in cfg.models][0] == "template"


def test_revin_keeps_level_for_virtual_sensor():
    model = build_deep_model("dlinear", {}, n_channels=2, context=8, n_horizons=1, n_targets=1, target_channels=None)
    assert model.inject and not model.denorm
    shifted = torch.ones(1, 8, 2)
    # Same shape, different level: with statistics injected, the output depends on the level.
    assert not torch.allclose(model(shifted), model(shifted * 5))


def test_forecast_experiment_end_to_end(lab, tmp_path):
    paths, split_path = lab
    config = _config(tmp_path, split_path)
    jobs = expand_jobs(load_experiment(config))
    assert jobs[0].model == "persistence"
    assert sum(j.model == "patchtst" for j in jobs) == 2 and all(j.grid_size == 2 for j in jobs if j.model == "patchtst")
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    assert set(results["model"]) == {"persistence", "ridge", "lightgbm", "patchtst", "dlinear", "itransformer", "gru"}
    summary = json.loads((exp_dir / "summary.json").read_text())
    assert "VG11" in summary["selected"]
    assert summary["grid_choices"][0]["tried"] == 2
    job_dir = exp_dir / results.loc[results["model"] == "patchtst", "job_dir"].iloc[0]
    assert {"model.pt", "job.json", "history.json", "metrics_validation.json"} <= {p.name for p in job_dir.iterdir()}
    stages = [e.stage for e in Journal(paths.journal_dir).entries()]
    assert stages[0] == "preprocess" and stages[-1] == "evaluate" and "hpo" in stages and "train" in stages
    metrics = json.loads((job_dir / "metrics_validation.json").read_text())["metrics"]
    assert set(metrics["by_horizon"]) == {"2s", "4s"} and metrics["by_region"]["cycle"] is not None
    assert set(metrics["by_horizon_region"]) == {"2s", "4s"} and metrics["by_horizon_region"]["2s"]["cycle"] is not None
    assert set(metrics["by_transition"]) == {"first_3s", "later"}
    steps = metrics["by_step"]  # per recipe step name: [mae, windows]
    assert steps and sum(n for _, n in steps.values()) == metrics["n_windows"] * 2
    saved = pd.read_parquet(job_dir / "predictions_val.parquet")
    assert len(saved) == metrics["n_windows"]
    assert {"run_id", "row", "in_cycle", "true_2s", "pred_2s", "true_4s", "pred_4s"} <= set(saved.columns)
    assert abs((saved["pred_2s"] - saved["true_2s"]).abs().mean() - metrics["by_horizon"]["2s"]) < 1e-3 * (1 + metrics["mae"])

    test = run_final_test(exp_dir, paths, device="cpu")
    assert (exp_dir / "test_summary.md").is_file()
    assert set(test["model"]) >= {"persistence", "patchtst"}
    assert Journal(paths.journal_dir).entries()[-1].tags[-1] == "test"


def test_virtual_sensor_experiment(lab, tmp_path):
    paths, split_path = lab
    config = _config(tmp_path, split_path, task="virtual_sensor", name="vs",
                     models=["ridge", {"name": "itransformer", "params": {"d_model": 16, "n_heads": 2, "n_layers": 1}}],
                     data={"split": str(split_path), "sample_seconds": 0.5, "region": "process",
                           "input_sets": {"all": "all", "two": ["TempAct_C", "ValveAct_29"]}})
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    assert set(results["label"]) == {"template", "ridge@all", "ridge@two", "itransformer@all", "itransformer@two"}
    doc = json.loads((exp_dir / results["job_dir"].iloc[-1] / "job.json").read_text())
    assert "VG11" not in doc["inputs"] and "PressAct" not in doc["inputs"]


def test_thickness_experiment(lab, tmp_path):
    paths, split_path = lab
    rng = np.random.default_rng(0)
    paths.overview_dir.mkdir(parents=True, exist_ok=True)
    # 두께 · U/F는 실제와 무관한 임의 값 (공개본)
    pd.DataFrame({"run_id": list(RUNS), "layout": "49pt", "thk_mean": 100.0 + rng.normal(0, 0.3, len(RUNS)),
                  "uf_pct_mean": 0.5 + rng.normal(0, 0.05, len(RUNS))}).to_parquet(
        paths.overview_dir / "exsitu_blocks.parquet")
    config = _config(tmp_path, split_path, task="thickness", name="vm", targets=["thk_mean", "uf_pct_mean"],
                     models=["ridge", {"name": "pls", "grid": {"n_components": [1, 2]}}], vm={"exclude_runs": []})
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    assert set(results["model"]) == {"mean", "ridge", "pls"}
    test = run_final_test(exp_dir, paths, device="cpu")
    assert len(test) >= 2


def test_vm_audit_script(lab, tmp_path, monkeypatch):
    """scripts/vm_audit.py: split-half reliability, time baselines, cycle count, idle time, feature chance level."""
    import runpy
    import sys

    paths, split_path = lab
    rng = np.random.default_rng(3)
    paths.overview_dir.mkdir(parents=True, exist_ok=True)
    blocks, points, catalog = [], [], []
    for i, run_id in enumerate(RUNS, start=1):
        level = 80 + 2.0 * rng.normal()  # a real run-to-run difference far above the point noise
        waps = []
        for wap in range(1, 6):
            vals = level + 0.05 * rng.normal(size=49)
            waps.append(vals)
            points += [{"block_id": f"b{i}", "point": k + 1, "x_mm": 0.0, "y_mm": 0.0, "wap_index": wap,
                        "thickness_a": float(v)} for k, v in enumerate(vals)]
        means = [w.mean() for w in waps]
        blocks.append({"run_id": run_id, "block_id": f"b{i}", "layout": "49pt", "thk_mean": float(np.mean(means)),
                       "uf_pct_mean": float(np.mean([(w.max() - w.min()) / (2 * w.mean()) * 100 for w in waps])),
                       "wtow_pct": float((max(means) - min(means)) / (2 * np.mean(means)) * 100)})
        start = pd.Timestamp(f"2025-04-{10 + i} 10:00:00")
        catalog.append({"run_id": run_id, "run_no": i, "process_start": start, "process_end": start + pd.Timedelta(hours=4),
                        "n_cycles": 25})
    pd.DataFrame(blocks).to_parquet(paths.overview_dir / "exsitu_blocks.parquet")
    pd.DataFrame(points).to_parquet(paths.overview_dir / "exsitu_points.parquet")
    pd.DataFrame(catalog).to_parquet(paths.overview_dir / "runs.parquet")
    config = _config(tmp_path, split_path, task="thickness", name="vm", targets=["thk_mean", "uf_pct_mean"],
                     models=["ridge"], vm={"exclude_runs": []})
    monkeypatch.setenv("ALD_WORK_ROOT", str(paths.work_root))
    monkeypatch.setenv("ALD_DATA_ROOT", str(paths.data_root))
    monkeypatch.setattr(sys, "argv", ["vm_audit.py", "--config", str(config), "--reps", "20"])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "vm_audit.py"), run_name="__main__")
    text = (paths.work_root / "reports" / "vm_audit.txt").read_text(encoding="utf-8")
    for part in ("[1. 대상 요약]", "[2. 측정 신뢰도", "[3. 시간 구조]", "[4. 사이클 수별 두께]", "[5. run 사이 대기 시간]",
                 "[6. run 요약 특성과의 순위 상관]", "우연 수준"):
        assert part in text, part
    assert "standard_trace_006" not in text  # the sealed test run is never read
    line = next(x for x in text.splitlines() if x.strip().startswith("thk_mean") and "같은 WAP" in x)
    assert float(line.split()[-4]) > 0.9  # run levels 2 Å apart, point noise 0.05 Å: halves agree
    # scripts/vm_stage1.py: time-ordered evaluation against EWMA, then leave-one-run-out for reference
    monkeypatch.setattr(sys, "argv", ["vm_stage1.py", "--config", str(config), "--start", "3", "--top", "3", "--seeds", "1"])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "vm_stage1.py"), run_name="__main__")
    stage1 = (paths.work_root / "reports" / "vm_stage1.txt").read_text(encoding="utf-8")
    for part in ("[thk_mean] 평가 run 2개", "EWMA + Ridge", "EWMA + LightGBM", "[gpc]", "[참고 · leave-one-run-out]",
                 "EWMA 대비 판정"):
        assert part in stage1, part
    assert "standard_trace_006" not in stage1


def test_parallel_workers(lab, tmp_path):
    """The per-GPU worker pool (spawned processes), exercised with two CPU workers."""

    paths, split_path = lab
    config = _config(tmp_path, split_path, name="par", models=[
        {"name": "dlinear", "params": {"kernel": 5, "d_rep": 8}},
        {"name": "gru", "params": {"hidden": 8, "n_layers": 1}},
    ], seeds=[1, 2])
    exp_dir = run_experiment(config, paths, devices=["cpu", "cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert len(results) == 5 and (results["status"] == "ok").all(), results.get("error")


def test_revin_last_starts_from_persistence():
    model = build_deep_model("dlinear", {"revin_center": "last"}, n_channels=2, context=8, n_horizons=3, n_targets=1,
                             target_channels=[1])
    torch.nn.init.zeros_(model.head.weight)
    torch.nn.init.zeros_(model.head.bias)
    x = torch.randn(4, 8, 2)
    out = model(x)
    assert torch.allclose(out, x[:, -1:, 1:2].expand(-1, 3, -1), atol=1e-6)


def test_near_copies_found_on_train_rows(lab):
    paths, split_path = lab
    from ald_lab.training.windows import near_copies

    bundle = build_bundle(paths, load_split(split_path), "train", sample_seconds=1.0,
                          columns=["VG11", "PressAct", "AUXMon_VG11", "TempAct_C"])
    pairs = near_copies(bundle, bundle.columns)
    found = {frozenset(p) for p in zip(pairs["column_a"], pairs["column_b"])}
    assert frozenset({"VG11", "PressAct"}) in found and frozenset({"VG11", "AUXMon_VG11"}) in found
    assert not any("TempAct_C" in p for p in found)


def test_seed_reproducible_and_experiment_relocatable(lab, tmp_path):
    """Same seed → same result; a moved experiment folder still opens for the final test."""

    import shutil

    paths, split_path = lab
    config = _config(tmp_path, split_path, name="rep", models=[{"name": "dlinear", "params": {"kernel": 5, "d_rep": 8}}])
    first = pd.read_csv(run_experiment(config, paths, devices=["cpu"]) / "results.csv")
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    second = pd.read_csv(exp_dir / "results.csv")
    mae = lambda r: float(r.loc[r["model"] == "dlinear", "mae"].iloc[0])  # noqa: E731
    assert mae(first) == pytest.approx(mae(second), rel=1e-6)
    moved = tmp_path / "moved"
    shutil.copytree(exp_dir, moved)
    shutil.rmtree(exp_dir)
    test = run_final_test(moved, paths, device="cpu")
    assert set(test["model"]) == {"persistence", "dlinear"}


def test_residual_template_in_forecast(lab, tmp_path):
    paths, split_path = lab
    config = _config(tmp_path, split_path, name="res", models=[{"name": "ridge", "params": {"residual": "template"}}])
    results = pd.read_csv(run_experiment(config, paths, devices=["cpu"]) / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")


def test_recipe_mean_baseline_and_side_study_in_forecast(lab, tmp_path):
    """Longer horizons compare against the recipe mean too; a side study never decides PatchTST adoption."""
    from ald_lab import stages
    from ald_lab.ledger import collect_ledger, main_records

    paths, split_path = lab
    config = _config(tmp_path, split_path, name="long", study="long_horizon",
                     window={"context_seconds": 16, "horizons_seconds": [2, 8]},
                     models=["template", {"name": "patchtst", "params": {"patch_seconds": 4, "stride_seconds": 2,
                                                                         "d_model": 16, "n_heads": 2, "n_layers": 1,
                                                                         "d_ff": 32}}])
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    assert set(results["model"]) == {"persistence", "template", "patchtst"}
    metrics = json.loads((exp_dir / results.loc[results["model"] == "template", "job_dir"].iloc[0]
                          / "metrics_validation.json").read_text())["metrics"]
    assert set(metrics["by_horizon"]) == {"2s", "8s"} and np.isfinite(metrics["mae"])
    ledger = collect_ledger(paths.work_root)
    assert set(ledger["study"]) == {"long_horizon"} and main_records(ledger).empty
    assert ledger.loc[ledger["model"] == "template", ["mae_2s", "mae_8s"]].notna().all(axis=None)
    assert stages.patchtst_first(ledger, "forecast").empty


def test_deep_virtual_sensor_learns_template_correction(lab, tmp_path):
    paths, split_path = lab
    config = _config(tmp_path, split_path, task="virtual_sensor", name="vsdeep",
                     models=[{"name": "dlinear", "params": {"kernel": 5, "d_rep": 8}}])
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    job = exp_dir / results.loc[results["model"] == "dlinear", "job_dir"].iloc[0]
    assert torch.load(job / "model.pt", weights_only=False)["model_config"]["residual"] == "template"
    assert (job / "template.parquet").is_file()
    test = run_final_test(exp_dir, paths, device="cpu")
    assert set(test["model"]) == {"template", "dlinear"}


def test_scaler_and_template_use_train_rows_only(lab, tmp_path):
    """Normalization and the recipe template come from the train partition; validation rows never enter them."""

    from ald_lab.training.runner import DataCache

    paths, split_path = lab
    cfg = load_experiment(_config(tmp_path, split_path, task="virtual_sensor", name="leak", models=["template"],
                                  targets=["TempAct_C"],
                                  data={"split": str(split_path), "sample_seconds": 1.0, "region": "process"}))
    cache = DataCache(cfg, paths, load_split(split_path), "cpu")
    data = cache.target_data("TempAct_C")
    cols = data.scaler.columns
    train = np.asarray(cache.train_bundle.values)[:, cache.train_bundle.column_index(cols)].astype(np.float64)
    val = np.asarray(cache.val_bundle.values)[:, cache.val_bundle.column_index(cols)].astype(np.float64)
    assert np.allclose(data.scaler.mean, train.mean(axis=0)) and np.allclose(data.scaler.std, train.std(axis=0))
    pooled = np.concatenate([train, val]).mean(axis=0)
    assert not np.allclose(data.scaler.mean, pooled)  # validation rows would have moved it

    template = data.attach_template(cache.train_bundle, cache.val_bundle)
    y = data.train.y.cpu().numpy()[:, 0]
    expected = pd.DataFrame({"key": np.asarray(cache.train_bundle.step_key), "pos": np.asarray(cache.train_bundle.step_pos),
                             "y": y}).groupby(["key", "pos"])["y"].mean()
    assert np.allclose(template.table.iloc[:, 0].to_numpy(), expected.to_numpy())


def test_side_study_summary_script(lab, tmp_path, monkeypatch, capsys):
    """scripts/side_studies.py reads the learning-curve, recent-window, cycle-only and per-step results."""
    import runpy

    paths, split_path = lab
    tiny = {"name": "patchtst", "params": {"patch_seconds": 4, "stride_seconds": 2, "d_model": 16, "n_heads": 2,
                                           "n_layers": 1, "d_ff": 32}}
    for study, region, extra, ctx in (("lc51", "process", {}, 16), ("lc20", "process", {}, 16), ("lc20b", "process", {}, 16),
                                      ("recent4", "process", {}, 16), ("recent4_10", "process", {}, 16),
                                      ("region_cycle", "cycle", {}, 16), ("rw20", "process", {"recency_halflife_runs": 2}, 16),
                                      ("early_recent", "process", {}, 16), ("recent4_30", "process", {}, 16),
                                      ("region_cycle_win", "cycle", {}, 8), ("time1", "process", {}, 16),
                                      ("rw10_time1", "process", {"recency_halflife_runs": 2}, 16),
                                      ("stepbin", "process", {}, 16), ("rtype_easy25", "process", {}, 16),
                                      ("stepbin_search", "process", {}, 16), ("res05_cycle", "cycle", {}, 16),
                                      ("res05_cycle_search", "cycle", {}, 8)):
        config = _config(tmp_path, split_path, task="virtual_sensor", name=f"vs_{study}", study=study, seeds=[1, 2],
                         targets=["TempAct_C"], models=["template", tiny], window={"context_seconds": ctx},
                         train={"batch_size": 64, "max_epochs": 2, "windows_per_epoch": 256, "val_windows": 128,
                                "patience": 2, **extra},
                         data={"split": str(split_path), "sample_seconds": 0.5 if study.startswith("res05") else 1.0,
                               "region": region, "inputs": "all", "bin_align": "step" if study.startswith("stepbin") else "run"})
        results = pd.read_csv(run_experiment(config, paths, devices=["cpu"]) / "results.csv")
        assert (results["status"] == "ok").all(), results.get("error")
    monkeypatch.setenv("ALD_WORK_ROOT", str(paths.work_root))
    (paths.work_root / "reports").mkdir(parents=True, exist_ok=True)
    types = {r: {"type": "hard" if r[-1] in "24" else "easy"} for r, part in RUNS.items() if part != "test"}
    (paths.work_root / "reports" / "run_types.json").write_text(json.dumps({"runs": types}), encoding="utf-8")
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "side_studies.py"), run_name="__main__")
    text = (paths.work_root / "reports" / "side_studies.txt").read_text(encoding="utf-8")
    assert "1-15. run 유형별 남은 오차" in text and "TempC" in text
    assert "1-16. 학습 run 구성과 오차" in text and "rtype_easy25" in text
    assert "1-17. step 맞춤 1초 묶음" in text and "기준선 어려움÷쉬움" in text
    assert "1-18. step 맞춤 묶음 · PatchTST 설정 탐색" in text and "patch 4초 · window 16초" in text
    assert "1-19. 0.5초 간격 · 사이클만 (split_v2) · PatchTST 설정 탐색" in text and "patch 4초 · window 8초" in text
    assert "1-4. 학습 run 수 곡선" in text and ("줄어드는 중" in text or "포화" in text or "커짐" in text)
    assert "1-5. 최근 run 20개만으로 학습" in text and "053~067" in text
    assert "1-7. 사이클 구간만 학습" in text and "lc51" in text
    assert "4. 레시피 단계별 남은 오차" in text and "TempAct_C · PatchTST" in text
    assert "1-8. 학습 기간 길이" in text and "1-9. 학습 run 수 곡선 · 두 번째 추첨" in text
    assert "1-11. 최근 run 가중 학습" in text and "반감기 20개" in text
    assert "1-14. 시간순 검증 구간별 최근 run 가중" in text
    assert "1-12. 초기 run(001~011) 포함 효과" in text and "1-13. 사이클만 학습 · window 길이" in text and "window 8초" in text


def test_schedule_baseline_projects_steps_without_future_labels(lab, tmp_path):
    """The recipe-schedule baseline reads the template at the planned step, and survives the final test."""
    from ald_lab.ledger import collect_ledger, main_records
    from ald_lab.models.classic import StepSchedule

    paths, split_path = lab
    split = load_split(split_path)
    bundle = build_bundle(paths, split, "train", sample_seconds=1.0, columns=["VG11", "TempAct_C"])
    plan = StepSchedule(cap=1200).fit(bundle)
    assert plan.duration and set(plan.duration) <= set(plan.next) | set(plan.duration)
    assert 0 <= plan.info["fixed_duration_share"] <= 1
    keys, pos = plan.future(np.asarray(bundle.step_key[:50]), np.asarray(bundle.step_pos[:50]), np.array([0, 3, 30]))
    assert (keys[:, 0] == np.asarray(bundle.step_key[:50])).all() and (pos[:, 0] == np.asarray(bundle.step_pos[:50])).all()

    config = _config(tmp_path, split_path, name="sched", study="long_horizon",
                     window={"context_seconds": 16, "horizons_seconds": [2, 8]}, models=["template", "schedule"])
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    assert set(results["model"]) == {"persistence", "template", "schedule"}
    job_dir = exp_dir / results.loc[results["model"] == "schedule", "job_dir"].iloc[0]
    assert (job_dir / "schedule.json").is_file() and (job_dir / "template.parquet").is_file()
    assert pd.read_parquet(job_dir / "predictions_val.parquet")["pred_8s"].notna().all()
    ledger = collect_ledger(paths.work_root)
    assert main_records(ledger).empty
    test = run_final_test(exp_dir, paths, device="cpu", scope="all")
    assert "schedule" in set(test["model"])


def test_noncycle_region_keeps_process_rows_outside_cycles(lab):
    paths, split_path = lab
    bundle = build_bundle(paths, load_split(split_path), "train", sample_seconds=1.0, columns=["VG11"])
    ends = window_ends(bundle, 1, (1,), "noncycle")  # synthetic runs have only a few START rows outside cycles
    assert len(ends) and np.asarray(bundle.in_process)[ends].all() and not np.asarray(bundle.in_cycle)[ends].any()
    both = set(window_ends(bundle, 1, (1,), "cycle")) | set(ends)
    assert both == set(window_ends(bundle, 1, (1,), "process"))


def test_combine_predictions_script(lab, tmp_path, monkeypatch):
    """scripts/combine_predictions.py pairs region-specialized models, averages models and picks per horizon."""
    import runpy

    paths, split_path = lab
    vs_models = ["template", "ridge", {"name": "lightgbm", "params": {"n_estimators": 10}}]
    for study, region in (("lc51", "process"), ("region_cycle", "cycle"), ("region_noncycle", "noncycle")):
        config = _config(tmp_path, split_path, task="virtual_sensor", name=f"vs_{study}", study=study, targets=["TempAct_C"],
                         models=vs_models if study == "lc51" else ["template", "ridge"], window={"context_seconds": 1},
                         data={"split": str(split_path), "sample_seconds": 1.0, "region": region, "inputs": "all"})
        results = pd.read_csv(run_experiment(config, paths, devices=["cpu"]) / "results.csv")
        assert (results["status"] == "ok").all(), results.get("error")
    config = _config(tmp_path, split_path, name="long", study="long_horizon",
                     window={"context_seconds": 16, "horizons_seconds": [2, 8]},
                     models=["template", "schedule", "ridge", {"name": "lightgbm", "params": {"n_estimators": 10}}])
    assert (pd.read_csv(run_experiment(config, paths, devices=["cpu"]) / "results.csv")["status"] == "ok").all()
    tiny = {"name": "patchtst", "params": {"patch_seconds": 4, "stride_seconds": 2, "d_model": 16, "n_heads": 2,
                                           "n_layers": 1, "d_ff": 32}}
    for study, region, models in (("long_horizon_far", "all", ["schedule", {"name": "lightgbm", "params": {"n_estimators": 10}}]),
                                  ("long_horizon_far_cycle", "cycle", ["schedule", tiny])):
        config = _config(tmp_path, split_path, name=f"far_{region}", study=study, models=models,
                         window={"context_seconds": 16, "horizons_seconds": [2, 8]},
                         data={"split": str(split_path), "sample_seconds": 1.0, "region": region, "inputs": "all"})
        assert (pd.read_csv(run_experiment(config, paths, devices=["cpu"]) / "results.csv")["status"] == "ok").all()
    monkeypatch.setenv("ALD_WORK_ROOT", str(paths.work_root))
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "combine_predictions.py"), run_name="__main__")
    text = (paths.work_root / "reports" / "combine_predictions.txt").read_text(encoding="utf-8")
    assert "1. 가상 센서 · 구간 전용 모델 합치기" in text and "사이클 전용 + 사이클 밖 전용" in text
    assert "2. 가상 센서 · PatchTST와 LightGBM 예측 평균" in text
    assert "3. 미래값 30초~10분 · 예측 거리별 모델 비교와 선택" in text and "레시피 일정 평균" in text
    assert "3-2. 미래값 5~10분 · 사이클은 PatchTST 사이클 전용, 나머지는 LightGBM" in text and "구간별 조합 개선율" in text


def test_recency_weights_favour_recent_runs(lab, tmp_path):
    """Windows of newer training runs are drawn more often; the cached window set stays unweighted."""
    from ald_lab.training.runner import make_window_set
    from ald_lab.training.windows import fit_scaler, with_recency_weights

    paths, split_path = lab
    bundle = build_bundle(paths, load_split(split_path), "train", sample_seconds=1.0, columns=["VG11", "TempAct_C"])
    ws = make_window_set(bundle, ["TempAct_C"], "VG11", fit_scaler(bundle, ["TempAct_C", "VG11"]), context=8,
                         horizons=(0,), region="process", device="cpu")
    weighted = with_recency_weights(ws, bundle, 1.0)
    assert getattr(ws, "window_weights", None) is None and abs(weighted.window_weights.sum() - 1) < 1e-9
    run = np.asarray(bundle.run_index)[ws.ends_np]
    newest, oldest = len(bundle.run_ids) - 1, 0
    ratio = weighted.window_weights[run == newest][0] / weighted.window_weights[run == oldest][0]
    assert abs(ratio - 2 ** (len(bundle.run_ids) - 1)) < 1e-6
    config = _config(tmp_path, split_path, task="virtual_sensor", name="rw", targets=["TempAct_C"],
                     train={"batch_size": 64, "max_epochs": 2, "windows_per_epoch": 256, "val_windows": 128,
                            "patience": 2, "recency_halflife_runs": 1},
                     models=["template", {"name": "dlinear", "params": {"kernel": 5, "d_rep": 8}}],
                     data={"split": str(split_path), "sample_seconds": 1.0, "region": "process", "inputs": "all"})
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    doc = json.loads((exp_dir / results.loc[results["model"] == "dlinear", "job_dir"].iloc[0] / "job.json").read_text())
    assert doc["job"]["model"] == "dlinear"
    entries = Journal(paths.journal_dir).entries()
    assert any(e.config and (e.config.get("train") or {}).get("recency_halflife_runs") == 1 for e in entries)


def test_run_drift_script(lab, monkeypatch):
    """scripts/run_drift.py reads the prepared train and validation bundles and reports change points per signal."""
    import runpy
    import sys

    paths, split_path = lab
    monkeypatch.setenv("ALD_WORK_ROOT", str(paths.work_root))
    monkeypatch.setenv("ALD_DATA_ROOT", str(paths.data_root))
    monkeypatch.setattr(sys, "argv", ["run_drift.py", "--split", str(split_path), "--type-signals", "VG11,ValveAct_29"])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "run_drift.py"), run_name="__main__")
    text = (paths.work_root / "reports" / "run_drift.txt").read_text(encoding="utf-8")
    assert "## 1. 변화점" in text and "VG11" in text and "레시피 평균과의 차이" in text
    assert "006" not in text  # the test run of the synthetic split stays sealed
    assert "## 4. run 유형 (VG11, ValveAct_29의" in text and "## 5. 분할별 학습 run 구성" in text
    types = json.loads((paths.work_root / "reports" / "run_types.json").read_text(encoding="utf-8"))["runs"]
    assert set(types) == {r for r, part in RUNS.items() if part != "test"}
    assert {v["type"] for v in types.values()} <= {"easy", "hard"}


def test_plan_inputs_give_the_forecast_the_recipe_plan(lab, tmp_path):
    """3단계 N2: the recipe plan (now and at each horizon) enters the head only, from train runs, and the final test
    and a package rebuild the same columns from the saved template and step plan."""
    from ald_lab.models.classic import RecipeTemplate, StepSchedule, plan_columns
    from ald_lab.models.deep import plan_width

    paths, split_path = lab
    split = load_split(split_path)
    bundle = build_bundle(paths, split, "train", sample_seconds=1.0, columns=["VG11", "TempAct_C"])
    y = np.asarray(bundle.values[:, :1])
    template = RecipeTemplate().fit(bundle, y)
    plan = StepSchedule(cap=1200).fit(bundle)
    cols = plan_columns(bundle, template, plan, (2, 8))
    assert cols.shape == (bundle.n_rows, 3) and np.isfinite(cols).all()
    assert np.allclose(cols[:, 0], template.values(bundle)[:, 0])  # now: the row's own step and position
    keys, pos = plan.future(np.asarray(bundle.step_key), np.asarray(bundle.step_pos), np.array([8]))
    assert np.allclose(cols[:, 2], template.lookup(keys[:, 0], pos[:, 0])[:, 0])  # the schedule baseline's forecast
    assert plan_width({"plan": True}, 2) == 3 and plan_width({}, 2) == 0

    # the plan skips RevIN and the backbone: changing a plan column before the last row changes nothing
    model = build_deep_model("patchtst", {"patch_len": 4, "stride": 2, "d_model": 8, "n_heads": 2, "n_layers": 1,
                                          "d_ff": 16, "channel_mode": "mixing", "plan": True},
                             n_channels=5, context=16, n_horizons=2, n_targets=1, target_channels=[0]).eval()
    x = torch.randn(3, 16, 5)
    other = x.clone()
    other[:, :-1, 2:] += 5.0
    assert torch.allclose(model(x), model(other), atol=1e-5)
    moved = x.clone()
    moved[:, -1, 3] += 5.0
    assert not torch.allclose(model(x), model(moved))
    with pytest.raises(ValueError, match="flatten head"):
        build_deep_model("dlinear", {"kernel": 5, "d_rep": 8, "plan": True, "head": "channel"}, n_channels=5,
                         context=16, n_horizons=2, n_targets=1, target_channels=[0])

    config = _config(tmp_path, split_path, name="plan", window={"context_seconds": 16, "horizons_seconds": [2, 8]},
                     models=[{"name": "patchtst", "label": "plain", "params": {
                         "patch_seconds": 4, "stride_seconds": 2, "d_model": 16, "n_heads": 2, "n_layers": 1,
                         "d_ff": 32, "channel_mode": "mixing"}},
                             {"name": "patchtst", "label": "planned", "params": {
                                 "patch_seconds": 4, "stride_seconds": 2, "d_model": 16, "n_heads": 2, "n_layers": 1,
                                 "d_ff": 32, "channel_mode": "mixing", "plan": True}}])
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    job = exp_dir / results.loc[results["label"] == "planned", "job_dir"].iloc[0]
    saved = torch.load(job / "model.pt", weights_only=False)["model_config"]
    assert saved["n_channels"] == results.loc[results["label"] == "planned", "n_inputs"].iloc[0] + 3
    assert (job / "schedule.json").is_file() and (job / "template.parquet").is_file()
    # the final test's path (and a package's) rebuilds the plan columns: it reproduces the validation predictions
    from ald_lab.data.columns import load_column_dictionary
    from ald_lab.training.prepare import usable_columns
    from ald_lab.training.runner import load_predictor, predict_job, window_set_for_job

    val = build_bundle(paths, split, "validation", sample_seconds=1.0,
                       columns=usable_columns(load_column_dictionary()[0]))
    doc, model = load_predictor(job, "cpu")
    ws = window_set_for_job(doc, val, "cpu")
    again = predict_job(job, doc, model, ws, val, load_experiment(exp_dir / "experiment.yaml"))
    from ald_lab.training.windows import Scaler

    scaler = Scaler.from_dict(doc["scaler"])
    again = scaler.inverse(again, [scaler.columns.index("VG11")])
    saved_val = pd.read_parquet(job / "predictions_val.parquet")
    assert np.allclose(again[:, 1, 0], saved_val["pred_8s"].to_numpy(), atol=1e-4)
    test = run_final_test(exp_dir, paths, device="cpu", scope="all")
    assert "patchtst" in set(test["model"])

    from ald_lab.training.export import PACKAGE_FILES

    assert "schedule.json" in PACKAGE_FILES and "analog.npz" in PACKAGE_FILES
    with pytest.raises(ValueError, match="forecasts only"):
        from ald_lab.training.runner import job_settings

        job_settings(load_experiment(_config(tmp_path, split_path, name="vsplan", task="virtual_sensor")),
                     {"plan": True}, "patchtst", 4)


def test_long_horizon_baselines_keep_the_deviation_and_complete_the_trajectory(lab, tmp_path):
    """장기 예측 L0: 레시피 + 지금 편차 유지 (offset) and 궤적 완성 (analog) train on the train runs, score the
    step-change split and the p90 per horizon, never read the run's future (plan timing), and survive the final test."""
    from ald_lab.models.classic import CLASSIC_REGISTRY, StepSchedule, distinct_runs
    from ald_lab.training.config import ConfigError
    from ald_lab.training.runner import (
        DataCache,
        load_predictor,
        predict_job,
        window_set_for_job,
    )

    paths, split_path = lab
    split = load_split(split_path)
    bundle = build_bundle(paths, split, "train", sample_seconds=1.0, columns=["VG11", "TempAct_C"])
    plan = StepSchedule(cap=1200).fit(bundle)
    key, pos = np.asarray(bundle.step_key[:300]), np.asarray(bundle.step_pos[:300])
    ahead = np.array([0, 2, 8, 30])
    keys, at = plan.future(key, pos, ahead)
    stays = plan.stays(key, pos, ahead)
    assert stays[:, 0].all() and not stays[:, -1].all()
    assert (keys[stays] == np.broadcast_to(key[:, None], keys.shape)[stays]).all()
    assert (at[stays] == np.minimum(pos[:, None] + ahead[None, :], 1200)[stays]).all()
    # one neighbour per run, nearest first, padded when fewer runs are near
    picked = distinct_runs(np.array([[5, 6, 7, 8]]), np.array([0, 0, 0, 0, 0, 1, 1, 2, 2]), 3)
    assert picked.tolist() == [[5, 7, -1]]

    l0_models = ["template", "schedule", {"name": "offset", "label": "offset_plan", "params": {"timing": "plan"}},
                 {"name": "offset", "label": "offset_actual", "params": {"timing": "actual"}},
                 {"name": "analog", "params": {"k": 2}}]
    config = _config(tmp_path, split_path, name="l0", study="long_l0",
                     window={"context_seconds": 16, "horizons_seconds": [2, 8, 30]}, models=l0_models)
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    assert {"offset_plan", "offset_actual", "analog"} <= set(results["label"])
    job = exp_dir / results.loc[results["label"] == "analog", "job_dir"].iloc[0]
    assert (job / "analog.npz").is_file() and (job / "schedule.json").is_file() and (job / "template.parquet").is_file()
    doc = json.loads((job / "metrics_validation.json").read_text())
    metrics = doc["metrics"]
    assert set(metrics["by_horizon_step"]) == {"2s", "8s", "30s"} and set(metrics["p90_by_horizon"]) == {"2s", "8s", "30s"}
    far = metrics["by_horizon_step"]["30s"]
    assert 0 < far["changed_share"] <= 1 and far["changed"] is not None
    assert far["changed_share"] >= metrics["by_horizon_step"]["2s"]["changed_share"]
    assert len(doc["training"]["alpha"]) == 3 and doc["training"]["memory_runs"] == 3
    offset = json.loads((exp_dir / results.loc[results["label"] == "offset_plan", "job_dir"].iloc[0]
                         / "metrics_validation.json").read_text())["training"]
    assert np.asarray(offset["weights"]).shape == (3, 2, 2) and offset["timing"] == "plan"
    # the progress screen's 장기 예측 card reads these from the run's ledger and per-job files
    from ald_lab import board
    from ald_lab.ledger import collect_ledger

    data = board.long_rows(collect_ledger(paths.work_root), experiment="l0")
    vg = data["targets"][0]
    assert data["horizons"] == [2, 8, 30] and vg["target"] == "VG11" and vg["unit"] == "Torr"
    assert vg["methods"]["schedule"]["index"][30] == pytest.approx(100.0)
    assert vg["methods"]["analog"]["detail"][30]["changed_share"] == pytest.approx(far["changed_share"])
    assert vg["best"][30] in {"schedule", "offset_plan", "analog"}

    # the final test's path (and a package's) reloads the memory and reproduces the validation predictions
    from ald_lab.data.columns import load_column_dictionary
    from ald_lab.training.prepare import usable_columns
    from ald_lab.training.windows import Scaler

    val = build_bundle(paths, split, "validation", sample_seconds=1.0, columns=usable_columns(load_column_dictionary()[0]))
    jdoc, model = load_predictor(job, "cpu")
    ws = window_set_for_job(jdoc, val, "cpu")
    again = predict_job(job, jdoc, model, ws, val, load_experiment(exp_dir / "experiment.yaml"))
    scaler = Scaler.from_dict(jdoc["scaler"])
    again = scaler.inverse(again, [scaler.columns.index("VG11")])
    saved = pd.read_parquet(job / "predictions_val.parquet")
    assert np.allclose(again[:, 2, 0], saved["pred_30s"].to_numpy(), atol=1e-4)
    test = run_final_test(exp_dir, paths, device="cpu", scope="all")
    assert {"offset", "analog"} <= set(test["model"])

    # no future reading: scrambling everything after a window's last row (signals, recipe mean, steps) changes nothing
    cfg = load_experiment(config)
    cache = DataCache(cfg, paths, split, "cpu")
    data = cache.target_data("VG11", "default", cfg)
    data.attach_schedule(cache.train_bundle, cache.val_bundle)
    ctx = {"seed": 0, "n_jobs": 1, "target_channels": data.target_channels}
    fitted = []
    for name, params in (("offset", {"timing": "plan"}), ("analog", {"k": 2})):
        m = CLASSIC_REGISTRY[name](params)
        m.fit(data.train, data.val, ctx)
        fitted.append(m)
    i = np.array([len(data.val) // 2])
    before = [m.predict(data.val, i, ctx) for m in fitted]
    e = int(data.val.ends_np[i[0]])
    ws = data.val
    ws.x[e + 1:] = torch.randn_like(ws.x[e + 1:]) * 5
    ws.y[e + 1:] = torch.randn_like(ws.y[e + 1:]) * 5
    ws.template = np.array(ws.template, copy=True)
    ws.template[e + 1:] = 9.0
    ws.step_key, ws.step_pos = np.array(ws.step_key, copy=True), np.array(ws.step_pos, copy=True)
    ws.step_key[e + 1:], ws.step_pos[e + 1:] = 4242, 7
    for m, b in zip(fitted, before, strict=True):
        assert np.allclose(m.predict(ws, i, ctx), b, atol=1e-5), m.name
    with pytest.raises(ConfigError, match="virtual sensors"):
        load_experiment(_config(tmp_path, split_path, name="vs_offset", task="virtual_sensor", targets=["TempAct_C"],
                                window={"context_seconds": 1}, models=["template", "offset"]))


def test_long_horizon_patchtst_learns_the_recipe_deviation_with_long_windows(lab, tmp_path):
    """장기 예측 L1: PatchTST learns the deviation from the recipe schedule (기법 3) and sees coarse windows of the long
    past plus a run summary (기법 4). Coarse windows never leave the segment, the run summary and the coarse windows
    only change the output through what the window may read, the final test (and a package) rebuild the same inputs,
    and nothing after a window's last row changes its forecast."""
    import dataclasses

    from ald_lab.models.classic import StepSchedule, run_summary_columns
    from ald_lab.models.deep import resolve_params, summary_width
    from ald_lab.models.defaults import RUN_SUMMARY
    from ald_lab.training.runner import (
        job_settings,
        load_predictor,
        predict_job,
        window_set_for_job,
    )
    from ald_lab.training.windows import (
        Scaler,
        segment_starts,
        trailing_means,
        with_long_inputs,
    )

    paths, split_path = lab
    split = load_split(split_path)
    bundle = build_bundle(paths, split, "train", sample_seconds=1.0, columns=["VG11", "TempAct_C"])
    # trailing means: the last `step` rows of the row's own segment
    start = segment_starts(bundle)
    x = torch.as_tensor(np.asarray(bundle.values, dtype=np.float32))
    means = trailing_means(x, torch.as_tensor(start), 5, chunk=1).numpy()
    for row in (0, 3, int(start.max()) + 2, bundle.n_rows - 1):
        lo = max(row - 4, int(start[row]))
        assert np.allclose(means[row], np.asarray(bundle.values[lo : row + 1]).mean(axis=0), atol=1e-4)
    # coarse windows: L block ends (step apart) ending at the window's last row, clamped at the segment start
    ends = window_ends(bundle, 8, (2,))
    ws = WindowSet(np.asarray(bundle.values), np.asarray(bundle.values[:, :1]), ends, context=8, horizons=(2,))
    long = with_long_inputs(ws, bundle, coarse_steps=[3])
    assert long.n_channels == 4 and ws.n_channels == 2 and not ws.coarse  # the cached set keeps its own inputs
    i = int(np.flatnonzero(ends - start[ends] == 7)[0])  # the first window of a segment
    gx, _ = long.gather(torch.as_tensor([i]))
    e, s0 = int(ends[i]), int(start[ends[i]])
    rows = np.maximum(e - 3 * np.arange(7, -1, -1), s0)
    assert np.allclose(gx[0, :, 2:].numpy(), long.coarse[0][0].numpy()[rows])
    assert rows.min() == s0
    # run summary: each run starts at 0 hours and only counts its own rows
    plan = StepSchedule(cap=1200).fit(bundle)
    summary = run_summary_columns(bundle, plan)
    run = np.asarray(bundle.run_index)
    first = np.r_[True, run[1:] != run[:-1]]
    assert summary.shape == (bundle.n_rows, len(RUN_SUMMARY)) and np.isfinite(summary).all()
    assert np.allclose(summary[first, 0], 0.0) and (np.diff(summary[:, 1])[~first[1:]] >= 0).all()
    assert summary_width({"run_summary": True}) == len(RUN_SUMMARY) and summary_width({}) == 0
    assert resolve_params({"multires_seconds": "10,60"}, 0.5)["multires"] == [20, 120]
    assert resolve_params({"multires_seconds": "none"}, 1.0)["multires"] == []

    # the summary is read at the last row only; the coarse windows reach the output
    params = resolve_params({"patch_seconds": 4, "stride_seconds": 2, "d_model": 8, "n_heads": 2, "n_layers": 1,
                             "d_ff": 16, "channel_mode": "mixing", "multires_seconds": [4], "run_summary": True}, 1.0)
    model = build_deep_model("patchtst", params, n_channels=3 + 4 + 3, context=16, n_horizons=2, n_targets=1,
                             target_channels=[0]).eval()
    x = torch.randn(2, 16, 10)
    other = x.clone()
    other[:, :-1, 3:7] += 5.0
    assert torch.allclose(model(x), model(other), atol=1e-5)
    far = x.clone()
    far[:, :, 7:] += torch.randn(2, 16, 3)
    assert not torch.allclose(model(x), model(far))

    base = {"patch_seconds": 4, "stride_seconds": 2, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 32,
            "channel_mode": "mixing"}
    models = ["schedule",
              {"name": "patchtst", "label": "plain", "params": base},
              {"name": "patchtst", "label": "dev", "params": {**base, "residual": "schedule"}},
              {"name": "patchtst", "label": "both", "params": {**base, "residual": "schedule",
                                                                "multires_seconds": [4, 8], "run_summary": True}},
              {"name": "patchtst", "label": "ind", "params": {**base, "channel_mode": "independent",
                                                               "multires_seconds": "4,8"}}]
    config = _config(tmp_path, split_path, name="l1", study="long_l1",
                     window={"context_seconds": 16, "horizons_seconds": [2, 8]}, models=models)
    exp_dir = run_experiment(config, paths, devices=["cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    n_inputs = int(results["n_inputs"].iloc[0])
    job = exp_dir / results.loc[results["label"] == "both", "job_dir"].iloc[0]
    saved = torch.load(job / "model.pt", weights_only=False)["model_config"]
    # the deviation column is the model's target channel; signals (+1) × 3 windows + the run summary
    assert saved["target_channels"] == [n_inputs] and saved["residual"] == "schedule"
    assert saved["n_channels"] == (n_inputs + 1) * 3 + len(RUN_SUMMARY) and saved["residual_scale"] > 0
    assert (job / "schedule.json").is_file() and (job / "template.parquet").is_file()
    ind = torch.load(exp_dir / results.loc[results["label"] == "ind", "job_dir"].iloc[0] / "model.pt",
                     weights_only=False)["model_config"]
    assert ind["n_channels"] == n_inputs * 3 and ind["residual"] == "none"

    # the final test's path (and a package's) rebuilds the inputs: it reproduces the validation predictions
    from ald_lab.data.columns import load_column_dictionary
    from ald_lab.training.prepare import usable_columns

    val = build_bundle(paths, split, "validation", sample_seconds=1.0,
                       columns=usable_columns(load_column_dictionary()[0]))
    doc, model = load_predictor(job, "cpu")
    cfg = load_experiment(exp_dir / "experiment.yaml")
    scaler = Scaler.from_dict(doc["scaler"])
    t = scaler.columns.index("VG11")
    again = scaler.inverse(predict_job(job, doc, model, window_set_for_job(doc, val, "cpu"), val, cfg), [t])
    saved_val = pd.read_parquet(job / "predictions_val.parquet")
    assert np.allclose(again[:, 1, 0], saved_val["pred_8s"].to_numpy(), atol=1e-4)
    test = run_final_test(exp_dir, paths, device="cpu", scope="all")
    assert "patchtst" in set(test["model"])

    # no future reading: scrambling every row after a window's last row (signals, steps, cycle flags) changes nothing
    ws = window_set_for_job(doc, val, "cpu")
    k = len(ws) // 2
    e = int(ws.ends_np[k])
    rng = np.random.default_rng(0)
    values = np.array(val.values, copy=True)
    values[e + 1 :] = rng.normal(size=values[e + 1 :].shape) * 50
    step_key, step_pos = np.array(val.step_key, copy=True), np.array(val.step_pos, copy=True)
    step_key[e + 1 :], step_pos[e + 1 :] = 4242, 7
    in_cycle = np.array(val.in_cycle, copy=True)
    in_cycle[e + 1 :] = ~in_cycle[e + 1 :]
    scrambled = dataclasses.replace(val, values=values, step_key=step_key, step_pos=step_pos, in_cycle=in_cycle)
    after = scaler.inverse(predict_job(job, doc, model, window_set_for_job(doc, scrambled, "cpu"), scrambled, cfg), [t])
    assert np.allclose(after[k], again[k], atol=1e-4)

    # forecasts only, and not together with the 3단계 N2 plan inputs
    with pytest.raises(ValueError, match="forecasts only"):
        job_settings(load_experiment(_config(tmp_path, split_path, name="vs_l1", task="virtual_sensor")),
                     {"multires_seconds": [10]}, "patchtst", 4)
    with pytest.raises(ValueError, match="does not combine"):
        job_settings(cfg, {"plan": True, "residual": "schedule"}, "patchtst", 4)
    with pytest.raises(ValueError, match="residual"):
        job_settings(cfg, {"residual": "recipe"}, "patchtst", 4)
