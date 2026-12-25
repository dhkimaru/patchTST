"""Hyperparameter search (ald_lab.hpo) on synthetic traces, CPU: study → trials → saturation report → follow-ups."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("optuna")

from ald_lab import hpo, launch
from ald_lab.ledger import collect_ledger, main_records
from ald_lab.models.deep import build_deep_model
from ald_lab.training.config import load_experiment
from ald_lab.training.runner import run_experiment
from ald_lab.training.trainer import TrainSettings, _lr_factor, predict, train_model
from ald_lab.training.windows import WindowSet

from .test_training import _config, lab  # noqa: F401  (fixture)

SMALL = {"channel_mode": "mixing", "patch_seconds": 4, "n_heads": 2, "n_layers": 1}


def _study(tmp_path: Path, base: Path, **overrides) -> Path:
    doc = {
        "name": "synthetic_search",
        "base": str(base),
        "target": "VG11",
        "model": "patchtst",
        "objective": "mae",
        "trials": 4,
        "sampler": {"kind": "tpe", "n_startup_trials": 2, "seed": 3},
        "pruner": {"kind": "halving", "min_resource": 1},
        "train": {"max_epochs": 3, "patience": 3},
        "fixed": SMALL,
        "space": {
            "train.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
            "train.lr_schedule": ["plateau", "cosine"],
            "d_model": [8, 16],
            "d_ff_mult": [2, 4],
            "stride_ratio": [0.5, 1.0],
            "window.context_seconds": [12, 16],
        },
        "enqueue": [{"train.lr": 0.003, "train.lr_schedule": "plateau", "d_model": 16, "d_ff_mult": 2,
                     "stride_ratio": 0.5, "window.context_seconds": 16}],
        "saturation": {"window": 2, "min_gain_pct": 1.0},
    }
    doc.update(overrides)
    path = tmp_path / f"{doc['name']}.yaml"
    path.write_text(yaml.safe_dump(doc, allow_unicode=True))
    return path


def test_study_runs_continues_and_reports(lab, tmp_path):  # noqa: F811
    paths, split_path = lab
    base = _config(tmp_path, split_path, models=["ridge"])
    study = _study(tmp_path, base)
    exp_dir = hpo.run_study(study, paths, devices=["cpu"])

    jobs = json.loads((exp_dir / "jobs.json").read_text())
    assert jobs[0]["model"] == "persistence" and len(jobs) == 5  # baseline + 4 trials
    results = pd.read_csv(exp_dir / "results.csv")
    assert (results["status"] == "ok").all(), results.get("error")
    trials = results[results["model"] == "patchtst"]
    assert len(trials) == 4 and trials["improvement_pct"].notna().all()
    assert not any((exp_dir / "jobs" / j / "model.pt").exists() for j in trials["job_id"])  # trials keep no weights
    assert not any((exp_dir / "jobs" / j / "predictions_val.parquet").exists() for j in trials["job_id"])
    first = json.loads((exp_dir / "jobs" / trials["job_id"].iloc[0] / "history.json").read_text())
    assert "val_mae" in first[0]

    summary = json.loads((paths.work_root / "hpo" / "synthetic_search" / "summary.json").read_text())
    counts = summary["counts"]
    assert counts["complete"] + counts["pruned"] == 4 and counts["running"] == 0
    assert summary["saturation"]["verdict"] in ("포화", "개선 중", "판단 보류")
    assert len(summary["expected_best"]) == counts["complete"]
    text = (paths.work_root / "reports" / "hpo_synthetic_search.txt").read_text(encoding="utf-8")
    assert "[포화 판정]" in text and "[포화 곡선]" in text
    assert "synthetic_search" in (paths.work_root / "reports" / "hpo_overview.txt").read_text(encoding="utf-8")
    assert (exp_dir / "hpo_summary.txt").is_file() and (exp_dir / "trials.csv").is_file()

    # The enqueued trial ran first with exactly its settings (derived keys resolved, window from the trial).
    enq = json.loads((exp_dir / "jobs" / trials["job_id"].iloc[0] / "job.json").read_text())
    assert enq["job"]["params"]["d_ff"] == 32 and enq["job"]["params"]["stride_seconds"] == 2.0
    assert enq["context_steps"] == 16

    # Trials stay out of the main records (validation-selected) but are in the ledger with their window length.
    led = collect_ledger(paths.work_root)
    rows = led[led["experiment"] == "synthetic_search"]
    assert len(rows) == 5 and set(rows["study"]) == {"hpo:synthetic_search"}
    assert not len(main_records(rows))
    assert set(rows[rows["model"] == "patchtst"]["context_seconds"].astype(float)) <= {12.0, 16.0}

    # A larger budget continues the same study instead of starting over.
    hpo.run_study(study, paths, devices=["cpu"], trials=6)
    again = json.loads((paths.work_root / "hpo" / "synthetic_search" / "summary.json").read_text())
    assert again["counts"]["complete"] + again["counts"]["pruned"] == 6

    # Follow-up: the best trials as an ordinary experiment with seeds (one document per window length).
    docs = hpo.top_configs(study, paths, k=2, seeds=[1, 2])
    assert sum(len(d["models"]) for d in docs) == 2 and all(d["seeds"] == [1, 2] for d in docs)
    assert all(d["study"] == "hpo_top:synthetic_search" for d in docs)
    for d in docs:
        out = tmp_path / f"{d['name']}.yaml"
        out.write_text(yaml.safe_dump(d, allow_unicode=True))
        cfg = load_experiment(out)
        assert cfg.models[0].name == "persistence" and all(m.params.get("d_ff") for m in cfg.models[1:])


def test_reference_from_the_ledger(lab, tmp_path):  # noqa: F811
    paths, split_path = lab
    base = _config(tmp_path, split_path, seeds=[1, 2],
                   models=[{"name": "patchtst", "params": {**SMALL, "d_model": 8, "d_ff": 16, "stride_seconds": 2}}])
    run_experiment(base, paths, devices=["cpu"])
    rows = hpo.reference_rows(paths.work_root, "synthetic", min_seeds=2)
    assert list(rows["target"]) == ["VG11"] and int(rows.iloc[0]["seeds"]) == 2
    assert rows.iloc[0]["sd"] >= 0 and rows.iloc[0]["params"]["d_model"] == 8
    # The CLI keeps one row per (experiment, model, target): two experiments of the same target do not overwrite.
    for experiment, metric in (("synthetic", "mae"), ("synthetic", "mae_cycle")):
        assert hpo.main(["reference", "--experiment", experiment, "--metric", metric, "--min-seeds", "2",
                         "--work-root", str(paths.work_root), "--data-root", str(paths.data_root)]) == 0
    ref = json.loads((paths.work_root / "hpo" / "reference.json").read_text())
    assert len(ref["rows"]) == 1 and ref["rows"][0]["metric"] == "mae_cycle"  # same key, the later call wins
    assert "VG11" in (paths.work_root / "reports" / "hpo_reference.txt").read_text(encoding="utf-8")
    assert hpo._seed_sd_pct(hpo.load_study(_study(tmp_path, base, name="sd_check", enqueue_from={
        "experiment": "synthetic"})), paths) == pytest.approx(ref["rows"][0]["sd_pct"])

    # enqueue_from turns the reference into the first trial; settings outside the space ride along as extras.
    study = _study(tmp_path, base, name="ref_search", trials=2, enqueue=[],
                   enqueue_from={"experiment": "synthetic", "min_seeds": 2},
                   space={"train.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}, "d_model": [8, 16]})
    exp_dir = hpo.run_study(study, paths, devices=["cpu"])
    summary = json.loads((paths.work_root / "hpo" / "ref_search" / "summary.json").read_text())
    jobs = json.loads((exp_dir / "jobs.json").read_text())
    ref = next(j for j in jobs if j["label"] == "patchtst#ref")
    assert ref["params"]["d_ff"] == 16 and ref["params"]["d_model"] == 8
    assert ref["params"]["train.patience"] == 2 and ref["params"]["train.max_epochs"] == 2  # the run's own training
    if summary["counts"]["complete"] and summary["reference"]:
        assert summary["reference"]["number"] == 0


def test_study_validation(tmp_path, lab):  # noqa: F811
    paths, split_path = lab
    base = _config(tmp_path, split_path)
    with pytest.raises(hpo.StudyError):
        hpo.load_study(_study(tmp_path, base, objective="rmse"))
    with pytest.raises(hpo.StudyError):
        hpo.load_study(_study(tmp_path, base, space={"train.lr_typo": [0.1]}))
    with pytest.raises(hpo.StudyError):
        hpo.load_study(_study(tmp_path, base, enqueue=[{"d_model": 99}]))
    spec = hpo.load_study(_study(tmp_path, base))
    assert spec.space["d_model"] == {"type": "categorical", "choices": [8, 16]}
    assert hpo.is_study_file(spec.path) and not hpo.is_study_file(base)
    params, context = hpo.materialize({"patch_seconds": 8, "stride_ratio": 0.25, "d_model": 64, "d_ff_mult": 3,
                                       "window.context_seconds": 32}, 16)
    assert params == {"patch_seconds": 8, "stride_seconds": 2.0, "d_model": 64, "d_ff": 192} and context == 32
    explicit, _ = hpo.materialize({"d_model": 64, "d_ff_mult": 3, "d_ff": 512, "patch_seconds": 8,
                                   "stride_ratio": 0.5, "stride_seconds": 8}, 16)
    assert explicit["d_ff"] == 512 and explicit["stride_seconds"] == 8  # an explicit value beats a derived one
    with pytest.raises(hpo.StudyError):
        hpo.load_study(_study(tmp_path, base, space={"data.input_set": ["all", "nonsense"]}))
    with pytest.raises(hpo.StudyError):
        hpo.load_study(_study(tmp_path, base, fixed={**SMALL, "d_ff": 32}))  # d_ff_mult in the space contradicts
    assert hpo.trial_problems("patchtst", {"patch_seconds": 40, "attn_dropout": 0.0}, 32)  # patch longer than window
    assert not hpo.trial_problems("patchtst", {"patch_seconds": 8, "attn_dropout": 0.0, "head_dropout": 0.0}, 32)

    # The queue takes a study like an experiment and runs it with ald-hpo.
    doc = yaml.safe_load(spec.path.read_text(encoding="utf-8"))
    record = launch.submit(paths.work_root, doc, gpus="cpu", data_root=paths.data_root)
    assert record["kind"] == "hpo" and record["n_jobs"] == 4 and record["targets"] == ["VG11"]
    assert launch.is_study_doc(doc) and not launch.is_study_doc(yaml.safe_load(base.read_text()))


def test_saturation_and_expected_best():
    assert hpo.expected_best([3.0])[0] == 3.0
    curve = hpo.expected_best([5.0, 4.0, 3.0, 2.0])
    assert curve[0] == pytest.approx(3.5) and curve[-1] < curve[0] and curve == sorted(curve, reverse=True)
    still = hpo.saturation([10, 9, 8, 7, 6, 5], window=2, min_gain_pct=1.0, seed_sd_pct=None)
    assert still["verdict"] == "개선 중" and still["gain_pct"] == pytest.approx(100 * (7 - 5) / 7)
    flat = hpo.saturation([10, 5, 5.01, 5.02, 4.99], window=3, min_gain_pct=1.0, seed_sd_pct=0.5)
    assert flat["verdict"] == "포화" and flat["threshold_pct"] == 1.0
    noisy = hpo.saturation([10, 5, 5.01, 4.9], window=2, min_gain_pct=1.0, seed_sd_pct=3.0)
    assert noisy["verdict"] == "포화" and noisy["threshold_pct"] == 3.0  # a 2 % gain is inside the seed spread
    assert hpo.saturation([3, 2], window=5, min_gain_pct=1.0, seed_sd_pct=None)["verdict"] == "판단 보류"


def _tiny_sets():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3)).astype(np.float32)
    y = x[:, :1] * 0.5
    ends = np.arange(20, 390)
    make = lambda: WindowSet(x, y, ends, context=16, horizons=(2,))
    return make(), make()


class _SmallGpu(torch.nn.Module):
    """Runs out of "GPU memory" above 8 windows, like a 500-patch setting with batch 2048 on a 24 GB card."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(x) > 8:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 34.00 GiB")
        return self.inner(x)


def test_out_of_memory_splits_the_batch_and_keeps_its_meaning():
    import copy

    train, val = _tiny_sets()
    plain = build_deep_model("dlinear", {"kernel": 5, "d_rep": 8}, n_channels=3, context=16, n_horizons=1,
                             n_targets=1, target_channels=[0])
    small = _SmallGpu(copy.deepcopy(plain))
    settings = TrainSettings(batch_size=32, max_epochs=1, windows_per_epoch=32, val_windows=16, eval_batch_size=64,
                             lr=1e-2, lr_schedule="constant", amp=False)
    logs: list[str] = []
    out = train_model(small, train, val, settings, log=logs.append)
    ref = train_model(plain, train, val, settings, log=lambda m: None)
    assert out["status"] == ref["status"] and out["batch_parts"] == 4 and out["eval_batch_size"] == 8
    assert any("4조각" in m for m in logs) and any("검증 batch 64 → 8" in m for m in logs)
    for a, b in zip(small.inner.parameters(), plain.parameters()):  # one step on 4 pieces = one step on the batch
        assert torch.allclose(a, b, atol=1e-6)
    pred = predict(small, val, np.arange(40), batch_size=64, amp=False)
    assert pred.shape == (40, 1, 1) and np.allclose(pred, predict(plain, val, np.arange(40), amp=False), atol=1e-6)

    with pytest.raises(RuntimeError):  # another error is not retried
        train_model(_Broken(), train, val, settings, log=lambda m: None)


class _Broken(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("shape mismatch")


def test_trainer_prunes_waits_and_schedules():
    train, val = _tiny_sets()
    model = build_deep_model("dlinear", {"kernel": 5, "d_rep": 8}, n_channels=3, context=16, n_horizons=1,
                             n_targets=1, target_channels=[0])
    settings = TrainSettings(batch_size=64, max_epochs=5, windows_per_epoch=256, val_windows=128, patience=1,
                             lr=1e-2)
    seen = []
    out = train_model(model, train, val, settings, log=lambda m: None,
                      on_epoch=lambda e, v: seen.append((e, v)) or e >= 2)
    assert out["status"] == "PRUNED" and out["epochs"] == 2 and [e for e, _ in seen] == [1, 2]
    assert out["best_val_mae"] == pytest.approx(min(v for _, v in seen))

    # min_epochs: early stopping (patience 1) cannot end training before epoch 5 even if validation stalls.
    long = TrainSettings(batch_size=64, max_epochs=5, windows_per_epoch=256, val_windows=128, patience=1, lr=1e-7,
                         min_epochs=5)
    out = train_model(build_deep_model("dlinear", {"kernel": 5, "d_rep": 8}, n_channels=3, context=16, n_horizons=1,
                                       n_targets=1, target_channels=[0]), train, val, long, log=lambda m: None)
    assert out["epochs"] == 5

    cosine = TrainSettings(max_epochs=10, lr_schedule="cosine", warmup_epochs=2)
    factor = _lr_factor(cosine)
    assert factor(0) < factor(1) < factor(2) == pytest.approx(1.0) and factor(9) < 0.1
    assert _lr_factor(TrainSettings(lr_schedule="constant"))(5) == 1.0
    with pytest.raises(ValueError):
        TrainSettings.from_dict({"lr_schedule": "onecycle"})


def test_parallel_workers_share_one_study(lab, tmp_path):  # noqa: F811
    """Two worker processes (one per device) ask and tell through the same journal file; the budget holds."""
    paths, split_path = lab
    base = _config(tmp_path, split_path, models=["ridge"])
    study = _study(tmp_path, base, name="parallel_search", trials=4, pruner={"kind": "none"})
    exp_dir = hpo.run_study(study, paths, devices=["cpu", "cpu"])
    results = pd.read_csv(exp_dir / "results.csv")
    trials = results[results["model"] == "patchtst"]
    assert (results["status"] == "ok").all(), results.get("error")
    assert 4 <= len(trials) <= 5 and trials["trial"].is_unique  # at most one extra trial from a race at the end
    summary = json.loads((paths.work_root / "hpo" / "parallel_search" / "summary.json").read_text())
    assert summary["counts"]["complete"] == len(trials) and summary["counts"]["running"] == 0
    assert len(json.loads((exp_dir / "jobs.json").read_text())) == len(trials) + 1


def _ledger_reference(tmp_path, split_path, paths):
    """A finished two-seed PatchTST run that ``enqueue_from`` can point at (patience 2, two epochs, plateau)."""
    base = _config(tmp_path, split_path, seeds=[1, 2],
                   models=[{"name": "patchtst", "params": {**SMALL, "d_model": 8, "d_ff": 16, "stride_seconds": 2}}])
    run_experiment(base, paths, devices=["cpu"])
    return base


def test_current_setting_trial_trains_exactly_as_recorded(lab, tmp_path):  # noqa: F811
    paths, split_path = lab
    base = _ledger_reference(tmp_path, split_path, paths)
    study = _study(tmp_path, base, name="exact_ref", trials=2, enqueue=[], train={"max_epochs": 3, "min_epochs": 3},
                   enqueue_from={"experiment": "synthetic", "min_seeds": 2},
                   space={"train.lr_schedule": ["plateau", "cosine"], "train.weight_decay": [0.0001, 0.01],
                          "norm": ["batch", "layer"], "head_dropout": [0.0, 0.1], "d_model": [8, 16],
                          "stride_ratio": [0.5, 1.0], "window.context_seconds": [12, 16]})
    exp_dir = hpo.run_study(study, paths, devices=["cpu"])
    ref = next(j for j in json.loads((exp_dir / "jobs.json").read_text()) if j["label"] == "patchtst#ref")
    p = ref["params"]
    # keys the record does not name take the run's values or the defaults, never the sampler's
    assert p["train.lr_schedule"] == "plateau" and p["train.weight_decay"] == 0.0001 and p["norm"] == "batch"
    assert p["head_dropout"] == 0.0 and p["stride_seconds"] == 2 and p["d_ff"] == 16
    assert p["train.max_epochs"] == 2 and p["train.patience"] == 2 and p["train.min_epochs"] == 0  # its own training
    job = json.loads((exp_dir / "jobs" / ref["job_id"] / "job.json").read_text())
    assert job["context_steps"] == 16
    summary = json.loads((paths.work_root / "hpo" / "exact_ref" / "summary.json").read_text())
    assert summary["reference"]["version"] == hpo.REF_VERSION and summary["reference"]["number"] == 0
    assert summary["progress"]["finished"] == 2 and summary["progress"]["left"] == 0
    text = (paths.work_root / "reports" / "hpo_exact_ref.txt").read_text(encoding="utf-8")
    assert "{'n'" not in text and "[진행]" in text  # the curve prints numbers, the pace line is there


def test_reference_keeps_runs_that_trained_differently_apart(lab, tmp_path):  # noqa: F811
    """Two runs with the same model settings but another train block are two references: the mean and the
    reproduced training come from the same runs (REF_VERSION 3). A trial far from its recorded mean is flagged."""

    from types import SimpleNamespace

    paths, split_path = lab
    base = _ledger_reference(tmp_path, split_path, paths)  # seeds 1, 2 with max_epochs 2
    model = [{"name": "patchtst", "params": {**SMALL, "d_model": 8, "d_ff": 16, "stride_seconds": 2}}]
    # a dashboard run of the same experiment (base "synthetic") that trained otherwise
    other = _config(tmp_path, split_path, name="synthetic__hp", seeds=[3], models=model,
                    train={"batch_size": 64, "max_epochs": 1, "windows_per_epoch": 128, "val_windows": 128,
                           "patience": 2, "lr_schedule": "cosine"})
    run_experiment(other, paths, devices=["cpu"])
    led = collect_ledger(paths.work_root)
    assert led["train"].nunique() == 2 and led["train"].str.contains("lr_schedule=cosine").any()
    rows = hpo.reference_rows(paths.work_root, "synthetic", min_seeds=2)
    assert int(rows.iloc[0]["seeds"]) == 2 and "max_epochs=2" in rows.iloc[0]["train"]  # not the 3-seed mix
    spec = hpo.load_study(_study(tmp_path, base, name="v3_ref", enqueue_from={"experiment": "synthetic", "min_seeds": 2},
                                 space={"d_model": [8, 16], "train.lr_schedule": ["plateau", "cosine"]}))
    in_space, extra, expected = hpo._reference_trial(spec, paths.work_root, load_experiment(base))
    assert in_space["train.lr_schedule"] == "plateau" and extra["train.max_epochs"] == 2
    assert expected["seeds"] == 2 and expected["mean"] == pytest.approx(float(rows.iloc[0]["mean"]))

    trial = lambda value, attrs: SimpleNamespace(value=value, user_attrs=attrs)
    ok = hpo.reference_check(spec, paths, trial(1.05, {"expected": {"mean": 1.0, "sd": 0.01, "seeds": 3}}))
    assert ok["ok"] and ok["limit_pct"] == hpo.REF_TOLERANCE_PCT and ok["gap_pct"] == pytest.approx(5.0)
    bad = hpo.reference_check(spec, paths, trial(1.425, {"expected": {"mean": 1.0, "sd": 0.064, "seeds": 3}}))
    assert not bad["ok"] and bad["limit_pct"] == pytest.approx(19.2)  # 3 seed SD is wider than 10 %
    assert hpo.reference_check(spec, paths, trial(1.0, {})) is None  # no record: nothing to compare
    hpo.main(["reference", "--experiment", "synthetic", "--min-seeds", "2", "--work-root", str(paths.work_root),
              "--data-root", str(paths.data_root)])  # a trial queued before the expectation was kept uses this table
    old = hpo.reference_check(spec, paths, trial(float(rows.iloc[0]["mean"]) * 2, {}))
    assert old is not None and not old["ok"] and old["gap_pct"] == pytest.approx(100.0)
    assert "train" in (paths.work_root / "reports" / "hpo_reference.txt").read_text(encoding="utf-8")


def test_refcheck_retrains_the_record_through_the_normal_path(lab, tmp_path, monkeypatch):  # noqa: F811
    """'재현 확인': the record run's own experiment file, the record's seeds plus the study's seed, compared seed by
    seed. On CPU the record seeds come back exactly, so the verdict says the record reproduces."""

    from ald_lab.report.lab import hpo_html
    from ald_lab.server import Lab

    paths, split_path = lab
    base = _ledger_reference(tmp_path, split_path, paths)  # seeds 1, 2
    path = _study(tmp_path, base, name="rc", enqueue=[], enqueue_from={"experiment": "synthetic", "min_seeds": 2})
    spec = hpo.load_study(path)
    doc, record = hpo.refcheck_doc(spec, paths)
    assert doc["name"] == "rc_refcheck" and doc["seeds"] == sorted({1, 2, spec.seed}) and doc["study"] == "hpo_ref:rc"
    assert doc["models"][0]["params"]["d_model"] == 8 and doc["train"]["max_epochs"] == 2  # the record's own file
    assert set(record["per_seed"]) == {"1", "2"}

    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: [path])
    monkeypatch.setattr(launch, "ensure_worker", lambda work_root: False)
    server = Lab(paths, examples=False)
    out = server.hpo_refcheck({"name": "rc", "gpus": "cpu"})
    assert out["seeds"] == doc["seeds"] and (paths.work_root / "hpo" / "rc" / "refcheck.json").is_file()
    assert hpo.refcheck_results(spec, paths)["verdict"] == "결과 기다리는 중"

    file = tmp_path / "rc_refcheck.yaml"  # what the queue worker would run
    file.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    run_experiment(file, paths, devices=["cpu"])
    check = hpo.refcheck_results(spec, paths)
    assert check["common"] == [1, 2] and abs(check["gap_pct"]) < 1e-6 and spec.seed in check["rerun"]
    assert check["verdict"].startswith("기록 seed는 재현됨")
    assert not len(main_records(collect_ledger(paths.work_root)).query("experiment == 'rc_refcheck'"))  # side study
    hpo.report_study(spec, paths, importance=False)
    assert "[재현 실험]" in (paths.work_root / "reports" / "hpo_rc.txt").read_text(encoding="utf-8")
    page = hpo_html(paths, live=True)
    assert "data-hpo-refcheck" not in page and "재현 확인: 기록 seed" in page  # the result, no button


def test_result_compares_with_the_record_and_the_queue_reads_in_order(monkeypatch):
    from ald_lab.report.lab import hpo_html

    row = {"name": "x1_demo", "file": "x1_demo.yaml", "description": "", "label": "가상 센서 0.5초 사이클 전용 모델, 사이클 안 MAE",
           "target": "MFCMon_NH3", "model": "patchtst", "objective": "mae", "unit": "slm", "budget": 150,
           "task": "virtual_sensor", "request": "r1", "report": "hpo_x1_demo.txt", "finished": 40, "state": "running",
           "progress": {"per_trial_min": 1.8}, "counts": {"complete": 29, "pruned": 9, "fail": 2},
           "reference": 0.07487, "ref_version": 2, "best": 0.05345, "saturation": "판단 보류", "end_at": None,
           "record": {"mean": 0.05253, "sd": 0.003367, "seeds": 3},
           "ref_check": {"mean": 0.05253, "gap_pct": 42.5, "limit_pct": 19.2, "ok": False},
           "followups": [{"kind": "재현 확인", "status": "queued", "place": 1}], "top": None, "refcheck": None}
    queue = [{"id": "r1", "status": "running", "place": 0, "kind": "극한 탐색", "study": "x1_demo",
              "title": "극한 탐색 x1_demo", "n_jobs": 150, "progress": (41, 151), "start_at": None,
              "end_at": "2026-11-24T05:57", "basis": ""},
             {"id": "r2", "status": "queued", "place": 1, "kind": "재현 확인", "study": "x1_demo",
              "title": "재현 확인 x1_demo", "n_jobs": 4, "progress": None, "start_at": "2026-11-24T05:57",
              "end_at": "2026-11-24T06:10", "basis": "기록의 학습 시간으로 추정"},
             {"id": "r3", "status": "queued", "place": 2, "kind": "극한 탐색", "study": "x1_other",
              "title": "극한 탐색 x1_other", "n_jobs": 150, "progress": None, "start_at": "2026-11-24T06:10",
              "end_at": None, "basis": ""}]
    status = {"rows": [row], "states": {"done": 0, "running": 1, "queued": 0, "partial": 0, "new": 0},
              "finished": 40, "budget": 150, "queue_end": None, "queue": queue}
    monkeypatch.setattr(hpo, "studies_status", lambda paths, folder=None: status)
    page = hpo_html(None, live=True)
    assert "기록 0.05253 slm" in page and "seed 3개 평균" in page and "탐색 최고 0.05345 slm" in page
    assert "+1.8%" in page and "seed 1개 값, 확정 전" in page and "재현 확인: 2번째로 대기" in page
    assert "⚠" not in page and "data-hpo-requeue" not in page  # the current-setting trial lives in the report only
    assert page.index("극한 탐색 x1_demo") < page.index("재현 확인 x1_demo") < page.index("극한 탐색 x1_other")
    assert 'data-q-stop="r1"' in page and 'data-q-next="r3"' in page and 'data-q-next="r2"' not in page
    assert "06:10 시작 예상, 끝 시각 모름" in page or "시작 예상, 끝 시각 모름" in page
    row.update(top={"label": "x1_demo_r1", "mean": 0.049, "seeds": 3, "settings": 5}, followups=[])
    page = hpo_html(None, live=True)
    assert "확정 0.049 slm" in page and "-6.7%" in page and "seed 3개 평균" in page


def test_an_old_style_reference_is_replaced(lab, tmp_path, monkeypatch):  # noqa: F811
    paths, split_path = lab
    base = _ledger_reference(tmp_path, split_path, paths)
    study = _study(tmp_path, base, name="old_ref", trials=3, enqueue=[], pruner={"kind": "none"},
                   enqueue_from={"experiment": "synthetic", "min_seeds": 2},
                   space={"d_model": [8, 16], "norm": ["batch", "layer"]})
    spec = hpo.load_study(study)
    hpo.open_study(spec, paths).enqueue_trial({"d_model": 16, "norm": "layer"},
                                              user_attrs={"role": "reference", "extra_params": {}})  # version 1
    hpo.run_study(study, paths, devices=["cpu"])
    summary = json.loads((paths.work_root / "hpo" / "old_ref" / "summary.json").read_text())
    assert summary["reference"]["version"] == hpo.REF_VERSION and summary["reference"]["number"] == 1
    assert not hpo.enqueue_reference(spec, paths)  # already there: nothing queued twice
    # both current-setting trials side by side: the keys they differ on, and the record they should reproduce
    refs = summary["references"]
    assert [t["version"] for t in refs["trials"]] == [1, hpo.REF_VERSION] and "train.max_epochs" in refs["differ"]
    assert refs["record"] and "d_model=8" in refs["record"]["settings"] and "max_epochs=2" in refs["record"]["train"]
    report = paths.work_root / "reports" / "hpo_old_ref.txt"
    assert "[지금 설정 trial 비교]" in report.read_text(encoding="utf-8")

    # the dashboard link writes a missing report from the study journal (a study run by older code)
    from ald_lab.server import Lab

    report.unlink()
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: [study])
    text = Lab(paths, examples=False).report_text("hpo_old_ref.txt")
    assert text and "[지금 설정 trial 비교]" in text and "trial 1 (3판" in text
    # a run of older code kept no start time: the pace comes from the queue request (start, GPU count)
    monkeypatch.setattr(launch, "list_requests", lambda work_root, include_hidden=False: [
        {"kind": "hpo", "name": "old_ref", "started": "2026-11-24T02:10:00", "gpus": "0,1", "status": "running"}])
    summary_path = paths.work_root / "hpo" / "old_ref" / "summary.json"
    summary_path.write_text(json.dumps({**json.loads(summary_path.read_text()), "run": {}}))  # as older code left it
    report.unlink()
    assert hpo.refresh_report(paths, "old_ref")
    run = json.loads((paths.work_root / "hpo" / "old_ref" / "summary.json").read_text())["run"]
    assert run["workers"] == 2 and run["started"].startswith("2026-11-24") and not run["finished"]


def test_failed_trials_explain_themselves(lab, tmp_path, monkeypatch):  # noqa: F811
    """Why a trial failed: the error kept on the trial (new code), a broken combination, or only the pipeline
    journal (a study started by older code); the dashboard and the text report list each one with its settings."""

    from optuna.trial import TrialState

    from ald_lab.report.lab import hpo_html

    paths, split_path = lab
    base = _config(tmp_path, split_path, models=["ridge"])
    path = _study(tmp_path, base, name="fails", trials=5, enqueue=[])
    spec = hpo.load_study(path)
    study = hpo.open_study(spec, paths)
    settings = {"window.context_seconds": 16, "d_model": 16, "stride_ratio": 0.5}
    for attrs in ({"error": "OutOfMemoryError: CUDA out of memory. Tried to allocate 34.00 GiB"},
                  {"problems": ["patchtst: patch 20초가 window 16초보다 깁니다"]}, {}, {}):
        trial = study.ask()
        for key, value in {**attrs, "actual": {**settings, "patch_seconds": 2, "train.batch_size": 2048}}.items():
            trial.set_user_attr(key, value)
        study.tell(trial, state=TrialState.FAIL)
    journal = Path(paths.journal_dir) / "journal.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    line = {"stage": "train", "status": "failed", "error": "torch.OutOfMemoryError: CUDA out of memory.",
            "config": {"experiment": "fails", "label": "patchtst#t0002"}}
    other = {**line, "config": {"experiment": "fails_other", "label": "patchtst#t0003"}}
    journal.write_text(json.dumps(line, ensure_ascii=False) + "\n" + json.dumps(other) + "\n", encoding="utf-8")

    found = hpo.failures(spec, study.get_trials(deepcopy=False), paths)
    assert [f["kind"] for f in found] == ["GPU 메모리 부족", "설정 조합 불가", "GPU 메모리 부족", "기록 없음"]
    assert "patch 16개" in found[0]["settings"] and "batch 2048" in found[0]["settings"]  # (16 - 2) // 1 + 2 (end pad)
    # the size the GPU reported for two real failures: batch × heads × patches² × 4 bytes
    big = hpo.brief_settings({"window.context_seconds": 256, "patch_seconds": 2, "stride_ratio": 0.5, "n_heads": 16,
                              "train.batch_size": 2048, "stride_seconds": 1})
    assert "patch 256개" in big and "attention 점수 한 층 8.00 GiB" in big
    assert "7.94 GiB" in hpo.brief_settings({"window.context_seconds": 256, "patch_seconds": 2, "stride_seconds": 0.5,
                                             "n_heads": 8, "train.batch_size": 1024})
    assert found[3]["error"] == hpo.FAIL_UNKNOWN  # the other study's journal line is not taken
    assert hpo.fail_kind("검증 mae가 NaN: 학습 발산 (NAN_LOSS)") == "학습 발산 (NaN)"

    with journal.open("a", encoding="utf-8") as handle:  # read incrementally: a later line is still picked up
        handle.write(json.dumps({**line, "config": {"experiment": "fails", "label": "patchtst#t0003"},
                                 "error": "RuntimeError: worker exited"}) + "\n")
    assert hpo.failures(spec, study.get_trials(deepcopy=False), paths)[3]["kind"] == "작업자 중단"

    text = (Path(paths.work_root) / "reports" / "hpo_fails.txt")
    hpo.report_study(spec, paths, importance=False)
    assert "[실패] 4개: GPU 메모리 부족 2" in text.read_text(encoding="utf-8")
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: [path])
    page = hpo_html(paths, live=True)
    assert 'class="tw lab-hpo-scroll"' in page and 'data-key="fail-fails"' in page
    assert "실패 4: GPU 메모리 부족 2, 설정 조합 불가 1, 작업자 중단 1" in page and "trial 0" in page


def test_a_finished_study_is_timed_by_its_mean_trial():
    """12-26: the median trial (÷ workers) left out the long trials (a batch in pieces, up to the trial time limit), so
    a new search on the same base was timed at about half of what searches really took."""

    from datetime import datetime, timedelta
    from types import SimpleNamespace

    from optuna.trial import TrialState

    trials = [SimpleNamespace(state=TrialState.COMPLETE, duration=timedelta(minutes=m), datetime_complete=None)
              for m in (4, 4, 4, 40)] + [SimpleNamespace(state=TrialState.PRUNED, duration=timedelta(minutes=2),
                                                         datetime_complete=None)]
    pace = hpo.progress(trials, 10, workers=4, now=datetime(2026, 12, 26, 2, 0))
    assert pace["per_trial_min"] == pytest.approx((4 + 4 + 4 + 40 + 2) / 5 / 4)  # 2.7, where the median said 1.0
    assert pace["basis"] == "trial 5개 평균 ÷ 작업자 4" and pace["eta_at"] == "2026-12-26T02:13"  # 5 left × 2.7


def test_dashboard_lists_studies_with_progress_and_end_times(lab, tmp_path, monkeypatch):  # noqa: F811
    from ald_lab.report.lab import hpo_html
    from ald_lab.server import Lab

    paths, split_path = lab
    base = _config(tmp_path, split_path, models=["ridge"])
    folder = tmp_path / "hpo_cfg"
    folder.mkdir()
    done = _study(folder, base, name="study_done", trials=2, enqueue=[])
    _study(folder, base, name="study_next", trials=3, enqueue=[])
    _study(folder, base, name="study_new", trials=2, enqueue=[])
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: sorted(folder.glob("*.yaml")))
    monkeypatch.setattr(launch, "ensure_worker", lambda work_root: False)
    hpo.run_study(done, paths, devices=["cpu"])

    server = Lab(paths, examples=False)
    ids = server.hpo_submit({"names": ["study_next"], "gpus": "cpu"})["ids"]
    with pytest.raises(launch.LaunchError):
        server.hpo_submit({"names": ["study_next"], "gpus": "cpu"})  # already waiting
    with pytest.raises(launch.LaunchError):
        server.hpo_submit({"names": ["nope"], "gpus": "cpu"})
    status = hpo.studies_status(paths, folder)
    rows = {r["name"]: r for r in status["rows"]}
    assert rows["study_done"]["state"] == "done" and rows["study_done"]["finished"] == 2
    assert rows["study_next"]["state"] == "queued" and rows["study_next"]["request"] == ids[0]
    assert rows["study_next"]["end_at"] and status["queue_end"]  # from the pace of the finished study
    assert rows["study_next"]["end_basis"].startswith("같은 기준 실험")  # same base experiment: not marked as borrowed
    assert rows["study_next"]["place"] == 0 and status["queue"][0]["title"] == "극한 탐색 study_next"
    assert rows["study_new"]["state"] == "new" and status["states"]["done"] == 1
    doc = yaml.safe_load((paths.work_root / "queue" / ids[0] / "experiment.yaml").read_text(encoding="utf-8"))
    assert launch.is_study_doc(doc) and doc["name"] == "study_next"

    page = hpo_html(paths, live=True)
    assert "study_done" in page and "완료" in page and "대기 1번째" in page and "아직 넣지 않은 탐색 1개" in page
    assert 'data-hpo-submit' in page and 'value="study_new"' in page and "hpo_study_done.txt" in page
    assert 'value="study_next"' not in page  # waiting: no check box, it cannot be queued twice
    assert 'data-q-cancel="' + ids[0] + '"' in page and "data-q-next" not in page  # first in line: nothing to move
    assert 'data-hpo-top="study_done"' in page and "data-arm=" in page and "confirm(" not in page
    for gone in ("data-hpo-reference", "data-hpo-requeue", "data-hpo-refcheck", "⚠"):  # internal tools left the panel
        assert gone not in page
    assert "data-hpo-submit" not in hpo_html(paths, live=False) and "data-q-" not in hpo_html(paths, live=False)

    assert server.hpo_requeue({"name": "study_done"}) == {"queued": False}  # no enqueue_from: nothing to add
    top = server.hpo_top({"name": "study_done", "k": 2, "seeds": "1"})  # the best settings again with seeds
    queued = [yaml.safe_load((paths.work_root / "queue" / i / "experiment.yaml").read_text(encoding="utf-8"))
              for i in top["ids"]]
    assert all(d["study"] == "hpo_top:study_done" and d["seeds"] == [1] for d in queued)
    request = json.loads((paths.work_root / "queue" / top["ids"][0] / "request.json").read_text())
    assert request["estimate_minutes"] is not None  # from the study's full trials: the queue times what follows

    # 먼저 실행: the confirmation moves ahead of the waiting study; the worker takes it first too
    server.queue_next({"id": top["ids"][0]})
    status = hpo.studies_status(paths, folder)
    assert [i["title"] for i in status["queue"]][:2] == ["상위 5개 확정 study_done", "극한 탐색 study_next"]
    assert status["queue"][1]["start_at"] and status["queue"][1]["basis"]  # timed after the confirmation
    assert launch._next(paths.work_root).name == top["ids"][0]
    rows = {r["name"]: r for r in status["rows"]}
    assert {i["kind"] for i in rows["study_done"]["followups"]} == {"상위 5개 확정"}  # one per window length
    page = hpo_html(paths, live=True)
    assert "상위 5개 확정: 1번째로 대기" in page and 'data-hpo-top="study_done"' not in page  # already waiting

    for i, doc in zip(top["ids"], queued):  # what the worker runs; the result then shows as 확정
        file = tmp_path / f"{i}.yaml"
        file.write_text(yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
        run_experiment(file, paths, devices=["cpu"])
        launch.update_request(paths.work_root / "queue" / i, status="done")
    found = hpo.top_results(hpo.load_study(done), paths)
    assert found and found["seeds"] == 1 and found["settings"] == 2
    assert "확정 " in hpo_html(paths, live=True) and "seed 1개 평균" in hpo_html(paths, live=True)


def test_a_waiting_study_runs_its_current_file(lab, tmp_path, monkeypatch):  # noqa: F811
    """A study file edited while its request waits (e.g. a new time limit) is the one that runs."""

    paths, split_path = lab
    base = _config(tmp_path, split_path, models=["ridge"])
    folder = tmp_path / "hpo_cfg2"
    folder.mkdir()
    path = _study(folder, base, name="study_edit", trials=3, enqueue=[])
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: sorted(folder.glob("*.yaml")))
    record = launch.submit(paths.work_root, yaml.safe_load(path.read_text(encoding="utf-8")), gpus="cpu")
    path.write_text(path.read_text(encoding="utf-8").replace("trials: 3", "trials: 7"), encoding="utf-8")

    class Done:  # the training process, finished at once
        returncode, pid = 0, 1

        def __init__(self, cmd, **kwargs):
            self.cmd = cmd

        def poll(self):
            return 0

    monkeypatch.setattr(launch.subprocess, "Popen", Done)
    folder_q = paths.work_root / "queue" / record["id"]
    out = launch.run_request(folder_q, poll=0)
    assert out["status"] == "done" and out["study_file"] == str(path)
    assert yaml.safe_load((folder_q / "experiment.yaml").read_text(encoding="utf-8"))["trials"] == 7


def test_queue_list_shows_the_expected_end():
    from datetime import datetime, timedelta

    started = (datetime.now().astimezone() - timedelta(minutes=30)).isoformat(timespec="seconds")
    text = launch.remaining_text({"status": "running", "progress": (10, 40), "started": started})
    assert "작업당 평균 3.0분" in text and "약 1.5시간" in text and "(끝 " in text
    assert launch.remaining_text({"status": "queued", "progress": None}) == ""


def test_panel_is_computed_once_for_polls_close_together(lab, monkeypatch):  # noqa: F811
    """Browsers poll the panel every 10 s; while one computation runs or is fresh, the others share it."""

    import ald_lab.report.lab as lab_page
    from ald_lab.server import Lab

    paths, _ = lab
    calls = []
    monkeypatch.setattr(lab_page, "hpo_html", lambda p, live=True: calls.append(1) or f"page {len(calls)}")
    server = Lab(paths, examples=False)
    assert server.hpo_fragment() == "page 1" and server.hpo_fragment() == "page 1" and len(calls) == 1
    server.hpo_changed()  # a button changed the queue
    assert server.hpo_fragment() == "page 2"
    assert server.hpo_fragment(max_age=0) == "page 3"  # an old one is computed again


def test_report_leaves_search_runs_out(lab, tmp_path):  # noqa: F811
    """A study's 150 trials drawn as an experiment made the report build take minutes (it grows with the square of
    the trials) and kept the lab server busy; the report lists regular experiments only."""

    from ald_lab.report.collect import find_experiments

    paths, split_path = lab
    base = _config(tmp_path, split_path, models=["ridge"])
    run_experiment(base, paths, devices=["cpu"])
    hpo.run_study(_study(tmp_path, base, name="x1_in_report", trials=2, enqueue=[]), paths, devices=["cpu"])
    finished, running = find_experiments(paths.work_root)
    names = [e.name for e in finished] + [r["name"] for r in running]
    assert "synthetic" in names and "x1_in_report" not in names


def test_search_trains_on_the_records_data_conditions(lab, tmp_path):  # noqa: F811
    """A record run started from the dashboard keeps its chosen input set as the experiment default (input set
    "default" in the record). The study now builds on that run's experiment file: the current-setting trial uses the
    same inputs and reproduces the record exactly (CPU), and the record row names the real input set."""

    paths, split_path = lab
    model = [{"name": "patchtst", "params": {**SMALL, "d_model": 8, "d_ff": 16, "stride_seconds": 2}}]
    base = _config(tmp_path, split_path, seeds=[42], models=model)  # configs base: inputs all
    doc = yaml.safe_load(base.read_text(encoding="utf-8"))
    dash = tmp_path / "dash.yaml"  # what build_config writes for one chosen input set
    dash.write_text(yaml.safe_dump({**doc, "name": "synthetic__hp", "data": {**doc["data"], "inputs": "core"}}))
    run_experiment(dash, paths, devices=["cpu"])
    rows = hpo.reference_rows(paths.work_root, "synthetic", min_seeds=1)
    assert rows.iloc[0]["inputs"] == "core" and rows.iloc[0]["input_set"] == "default"

    study = _study(tmp_path, base, name="rec_inputs", trials=1, enqueue=[], seed=42, pruner={"kind": "none"},
                   enqueue_from={"experiment": "synthetic", "min_seeds": 1},
                   space={"d_model": [8, 16], "norm": ["batch", "layer"]})
    spec = hpo.load_study(study)
    source_doc, source = hpo.study_base_doc(spec, paths)
    assert source.endswith("experiment.yaml") and source_doc["data"]["inputs"] == "core"
    assert hpo.study_experiment(spec, paths=paths).inputs == "core"
    assert hpo.study_experiment(spec).inputs == "all"  # without paths: the configs base, as before
    hpo.run_study(study, paths, devices=["cpu"])
    trial = hpo.open_study(spec, paths).get_trials()[0]
    assert trial.user_attrs.get("role") == "reference"
    assert trial.value == pytest.approx(float(rows.iloc[0]["mean"]), rel=1e-6)  # the record comes back exactly
    data_source = json.loads((paths.work_root / "hpo" / "rec_inputs" / "data_source.json").read_text())
    assert data_source["from_record"] and data_source["inputs"] == "core"
    text = (paths.work_root / "reports" / "hpo_rec_inputs.txt").read_text(encoding="utf-8")
    assert "[데이터 조건] 누적 기록의 지금 설정 run이 쓴 실험 파일 그대로: 입력 core" in text
    tops = hpo.top_configs(spec, paths, k=1, seeds=[1])
    assert tops[0]["data"]["inputs"] == "core"  # the confirmation retrains under the same conditions


def test_queue_does_not_wait_forever_for_reports_or_summaries(tmp_path, monkeypatch):
    """A report build or a result script that does not finish is stopped at its time limit and the worker goes on."""

    import sys

    assert launch._call([sys.executable, "-c", "import time; time.sleep(5)"], minutes=0.01) == "timeout"
    assert launch._call([sys.executable, "-c", "pass"], minutes=1) == 0
    slow, quick = tmp_path / "slow.py", tmp_path / "quick.py"
    slow.write_text("import time\ntime.sleep(5)\n")
    quick.write_text("print('ok')\n")
    monkeypatch.setattr(launch, "RESULT_SCRIPT_TIMEOUT_MINUTES", 0.01)
    status = launch.run_result_scripts(tmp_path / "work", scripts=(str(slow), str(quick)))
    assert [s["returncode"] for s in status["scripts"]] == ["timeout", 0] and status["finished"]


def test_a_study_that_beats_its_record_queues_its_confirmation(lab, tmp_path, monkeypatch):  # noqa: F811
    paths, split_path = lab
    base = _ledger_reference(tmp_path, split_path, paths)
    real = hpo.record_run

    def worse_record(spec, paths_, **kwargs):  # a record far behind what the search finds (synthetic data is easy)
        row = real(spec, paths_, **kwargs)
        return {**row, "mean": row["mean"] * 10, "sd": row["mean"] * 0.01} if row else row

    monkeypatch.setattr(hpo, "record_run", worse_record)
    monkeypatch.setattr(launch, "ensure_worker", lambda work_root: False)
    other = launch.submit(paths.work_root, {"name": "waiting", "task": "forecast", "targets": ["VG11"],
                                            "models": ["ridge"]}, gpus="cpu")  # already in line before the study ends
    study = _study(tmp_path, base, name="beats", trials=3, enqueue=[], pruner={"kind": "none"},
                   enqueue_from={"experiment": "synthetic", "min_seeds": 2},
                   confirm={"k": 2, "seeds": [1], "min_gain_pct": 1.0},
                   space={"train.lr": [0.01], "d_model": [8, 16]})
    hpo.run_study(study, paths, devices=["cpu"])
    decision = json.loads((paths.work_root / "hpo" / "beats" / "auto_confirm.json").read_text())
    assert decision["queued"] and decision["gain_pct"] > decision["need_pct"], decision
    order = [q["name"] for q in launch.run_order(launch.list_requests(paths.work_root))]
    assert order[0].startswith("beats_top2") and order[-1] == "waiting"  # the confirmation runs next
    assert "[자동 확정]" in (paths.work_root / "reports" / "hpo_beats.txt").read_text(encoding="utf-8")
    spec = hpo.load_study(study)
    assert hpo.auto_confirm(spec, paths)["ids"] == decision["ids"]  # run again: nothing queued twice
    assert len(launch.list_requests(paths.work_root)) == len(order) and other["id"]

    (paths.work_root / "hpo" / "beats" / "auto_confirm.json").unlink()
    spec.confirm = {"min_gain_pct": 10_000}
    assert not hpo.auto_confirm(spec, paths)["queued"]  # a gain below the bar is not retrained


def test_cv_check_compares_current_and_best_fold_by_fold(lab, tmp_path, monkeypatch):  # noqa: F811
    from ald_lab.report.lab import hpo_html
    from ald_lab.server import Lab

    paths, split_path = lab
    base = _ledger_reference(tmp_path, split_path, paths)  # current setting, seeds 1 and 2
    study = _study(tmp_path, base, name="cvc", trials=2, enqueue=[], pruner={"kind": "none"},
                   enqueue_from={"experiment": "synthetic", "min_seeds": 2},
                   space={"d_model": [8, 16], "window.context_seconds": [12, 16], "train.warmup_epochs": [0]})
    hpo.run_study(study, paths, devices=["cpu"])
    spec = hpo.load_study(study)
    docs = hpo.cv_check_docs(spec, paths, seeds=[1])
    assert [d["name"] for d in docs][:2] == ["cvc_cv1_cur", "cvc_cv1_best"] and len(docs) == 10
    # a best setting without warmup passes the queue's check (12-21: it was refused as "0보다 커야 합니다")
    assert docs[1]["models"][0]["params"]["train.warmup_epochs"] == 0 and not launch.check_combinations(docs[1])
    assert docs[0]["data"]["split"] == "split_v2_cv1" and docs[0]["study"] == "hpo_cv:cvc"
    assert docs[0]["models"][0]["params"]["d_model"] == 8  # the record's setting
    assert hpo.request_label({"name": "cvc_cv3_best"}) == ("교차검증 확인", "cvc")
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: [study])
    monkeypatch.setattr(launch, "ensure_worker", lambda work_root: False)
    assert 'data-hpo-cv="cvc"' not in hpo_html(paths, live=True)  # no confirmed gain: nothing to check (12-19)
    monkeypatch.setattr(hpo, "top_results", lambda spec, paths_: {"label": "cvc_r1", "mean": 1e-9, "seeds": 3, "settings": 1})
    assert 'data-hpo-cv="cvc"' in hpo_html(paths, live=True)  # a confirmed gain with a record offers the check
    ids = Lab(paths, examples=False).hpo_cvcheck({"name": "cvc", "gpus": "cpu"})["ids"]
    page = hpo_html(paths, live=True)
    assert len(ids) == 10 and "교차검증 확인: 1번째로 대기" in page and 'data-hpo-cv="cvc"' not in page
    for i in ids:  # the queued copies are not run here
        launch.cancel(paths.work_root, i)
    for doc in docs[:2]:  # fold 1 on the synthetic split (the real folds name real runs)
        file = tmp_path / f"{doc['name']}.yaml"
        file.write_text(yaml.safe_dump({**doc, "data": {**doc["data"], "split": str(split_path)}}), encoding="utf-8")
        run_experiment(file, paths, devices=["cpu"])
    found = hpo.cv_results(spec, paths)
    assert found["folds"][0]["fold"] == "cv1" and found["folds"][0]["current"] and found["folds"][0]["best"]
    assert found["verdict"].startswith("1/5")
    hpo.report_study(spec, paths, importance=False)
    assert "[교차검증 확인]" in (paths.work_root / "reports" / "hpo_cvc.txt").read_text(encoding="utf-8")


def test_spread_and_p1_run_and_read_back(lab, tmp_path, monkeypatch):  # noqa: F811
    """설정 전파 tries a study's setting on another target against that target's own record, fold by fold; P1 trains
    the record's input set and the same set without one signal group at a time, under one setting."""

    paths, split_path = lab
    base = _config(tmp_path, split_path, targets=["VG11", "TempAct_C"], seeds=[1, 2],
                   models=[{"name": "patchtst", "params": {**SMALL, "d_model": 8, "d_ff": 16, "stride_seconds": 2}}])
    run_experiment(base, paths, devices=["cpu"])
    study = _study(tmp_path, base, name="spr", trials=2, enqueue=[], pruner={"kind": "none"},
                   enqueue_from={"experiment": "synthetic", "min_seeds": 2},
                   space={"d_model": [8, 16], "window.context_seconds": [12, 16]})
    hpo.run_study(study, paths, devices=["cpu"])
    spec = hpo.load_study(study)
    with pytest.raises(hpo.StudyError):
        hpo.spread_spec(spec, "VG11")  # the study's own target is its cross-validation, not a spread
    docs = hpo.spread_docs(spec, "TempAct_C", paths, seeds=[1])
    assert [d["name"] for d in docs][:2] == ["spr_sp_TempAct_C_cv1_cur", "spr_sp_TempAct_C_cv1_best"] and len(docs) == 10
    assert docs[0]["targets"] == ["TempAct_C"] and docs[0]["study"] == "hpo_sp:spr" and docs[0]["data"]["inputs"] == "all"
    assert docs[0]["models"][0]["params"]["d_model"] == 8 and "spr 설정 전파 1" in docs[1]["description"]
    assert hpo.request_label({"name": "spr_sp_TempAct_C_cv4_best"}) == ("전파 확인", "spr")
    for doc in docs[:2]:  # fold 1 on the synthetic split (the real folds name real runs)
        file = tmp_path / f"{doc['name']}.yaml"
        file.write_text(yaml.safe_dump({**doc, "data": {**doc["data"], "split": str(split_path)}}), encoding="utf-8")
        run_experiment(file, paths, devices=["cpu"])
    found = hpo.spread_results(spec, "TempAct_C", paths)
    assert found["folds"][0]["current"] and found["folds"][0]["best"] and found["verdict"].startswith("1/5")
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: [study])
    ledger = collect_ledger(paths.work_root)
    assert not main_records(ledger)["experiment"].str.contains("_sp_").any()  # checks stay out of the records
    status = hpo.spread_status(paths, [], ledger=ledger)
    assert [(s["source"], s["target"]) for s in status] == [("spr", "TempAct_C")]
    assert status[0]["record"]["mean"] > 0 and status[0]["unit"] == "℃"
    current = status[0]["record_params"]  # named like the study's trials: the card compares them key by key
    assert current["d_model"] == 8 and current["window.context_seconds"] == 16 and current["train.max_epochs"] == 2
    assert set(hpo._actual(hpo.open_study(spec, paths).trials[1])) - set(current) <= {hpo.INPUT_KEY}

    doc = hpo.ablation_doc(spec, paths, use_best=False, seeds=[1])
    sets = doc["data"]["input_sets"]
    assert doc["name"] == "spr_p1" and doc["study"] == "hpo_p1:spr" and doc["ablation"]["setting"] == "cur"
    assert sets["base"] == "all" and "VG11" in sets["no_pressure"] and "PressAct" not in sets["no_pressure"]
    assert "ValveAct_29" not in sets["no_valve"] and doc["ablation"]["removed"]["pressure"] >= 2
    assert hpo.request_label({"name": "spr_p1"}) == ("신호 묶음 빼기", "spr")
    trimmed = {k: sets[k] for k in ("base", "no_pressure", "no_valve")}
    file = tmp_path / "spr_p1.yaml"
    file.write_text(yaml.safe_dump({**doc, "data": {**doc["data"], "split": str(split_path), "input_sets": trimmed}}),
                    encoding="utf-8")
    run_experiment(file, paths, devices=["cpu"])
    result = hpo.ablation_results(spec, paths)
    groups = {g["key"]: g for g in result["groups"]}
    assert result["base"]["seeds"] == 1 and result["need_pct"] == 5.0 and result["done"]
    assert groups["pressure"]["change_pct"] is not None and groups["pressure"]["state"] in ("need", "drop", "same")
    assert groups["gas"]["state"] == "skip" and groups["gas"]["reason"] == "이 실험에 없음"
    assert "(기준: ±5%)" in hpo.ablation_text(result)
    assert not main_records(collect_ledger(paths.work_root))["experiment"].str.endswith("_p1").any()


def test_forecast_comparisons_run_and_are_scored_on_the_same_rows(lab, tmp_path):  # noqa: F811
    """2단계 P3 · 3단계 N2: the 1 s reference, 0.5 s raw, 0.5 s cycle-only and the recipe-plan run of one target, with
    the record's setting, scored against each other on the same windows: the 0.5 s ones on the raw values (a
    validation run with a time gap, where the 1 s bins restart, included), the planned one on the 1 s windows."""

    from ald_lab import board, pairs
    from ald_lab.report import ops
    from ald_lab.report import opscharts as oc

    paths, _ = lab
    split = {"split_id": "fcx", "excluded": [], "test": ["standard_trace_006"],
             "train": ["standard_trace_001", "standard_trace_003", "standard_trace_005"],
             "validation": ["standard_trace_002", "standard_trace_004"]}  # 002 has a 4 s gap after row 300
    split_path = tmp_path / "split_fcx.yaml"
    split_path.write_text(yaml.safe_dump(split))
    base = _config(tmp_path, split_path, seeds=[1, 2],
                   models=[{"name": "patchtst", "params": {**SMALL, "d_model": 8, "d_ff": 16, "stride_seconds": 2}}])
    run_experiment(base, paths, devices=["cpu"])
    spec = hpo.load_study(_study(tmp_path, base, name="fc", trials=1, enqueue=[],
                                 enqueue_from={"experiment": "synthetic", "min_seeds": 2}))
    docs = hpo.fcx_docs(spec, paths, variants=["1s", "05", "05cyc", "plan"], use_best=False, seeds=[1, 2])
    assert [d["name"] for d in docs] == ["fcx_VG11_cur_1s", "fcx_VG11_cur_05", "fcx_VG11_cur_05cyc", "fcx_VG11_cur_plan"]
    assert docs[1]["data"]["sample_seconds"] == 0.5 and docs[2]["data"]["region"] == "cycle"
    assert docs[3]["models"][0]["params"]["plan"] is True and "plan" not in docs[0]["models"][0]["params"]
    assert docs[0]["study"] == "hpo_fcx:VG11" and docs[0]["models"][0]["params"]["d_model"] == 8
    # 교차검증 묶음마다 한 실험 (P3 교차검증): the fold's split, its name and the fold in the run's fcx block
    folded = hpo.fcx_docs(spec, paths, variants=["05"], use_best=False, seeds=[1, 2], folds=[1, 2])
    assert [d["name"] for d in folded] == ["fcx_VG11_cur_cv1_05", "fcx_VG11_cur_cv2_05"]
    assert [d["data"]["split"] for d in folded] == [hpo.CV_SPLITS.format(1), hpo.CV_SPLITS.format(2)]
    assert folded[1]["fcx"] == {"variant": "05", "setting": "cur", "fold": 2} and "교차검증 2" in folded[1]["description"]
    assert hpo.request_label({"name": "fcx_VG11_cur_05"}) == ("0.5초 비교", None)
    assert hpo.request_label({"name": "fcx_VG11_best_cv2_plan"}) == ("미래 step 계획", None)
    assert hpo.fcx_parts("fcx_MFCMon_L.POS_best_cv3_05cyc") == {"target": "MFCMon_L.POS", "tag": "best", "fold": 3,
                                                                "variant": "05cyc"}
    assert hpo.fcx_name("VG11", "best", "05", 2) == "fcx_VG11_best_cv2_05" and hpo.fcx_parts("fcx_VG11_x_05") is None
    with pytest.raises(hpo.StudyError):
        hpo.fcx_docs(spec, paths, variants=["2s"], use_best=False)
    for doc in docs:
        file = tmp_path / f"{doc['name']}.yaml"
        file.write_text(yaml.safe_dump(doc), encoding="utf-8")
        run_experiment(file, paths, devices=["cpu"])
    assert not main_records(collect_ledger(paths.work_root))["experiment"].str.startswith("fcx_").any()

    found = pairs.refresh(paths, folder=tmp_path / "no_studies")["fcx"]["VG11|cur"]
    unit = found["units"]["validation"]
    windows = {}
    for d in docs:
        exp_dir = next((paths.work_root / "experiments" / d["name"]).iterdir())
        jobs = [j for j in json.loads((exp_dir / "jobs.json").read_text()) if j["label"] == "patchtst_cur"]
        windows[d["name"]] = len(pd.read_parquet(exp_dir / "jobs" / jobs[0]["job_id"] / "predictions_val.parquet"))
    half, one, bins = unit["half"], unit["one"], unit["bins"]
    # every 1 s window found the raw row it ends on, the run with the gap too, and the 0.5 s window ending there
    assert half["one_dropped"] == 0 and half["runs"] == 2 and half["windows"] == windows["fcx_VG11_cur_1s"]
    assert windows["fcx_VG11_cur_05"] > 1.9 * windows["fcx_VG11_cur_1s"] and half["in_dropped"] == 0
    assert 0 < half["in_share"] < 1 and set(half["variants"]) == {"1s", "05", "05cyc"}
    assert one["windows"] == windows["fcx_VG11_cur_1s"] == windows["fcx_VG11_cur_plan"]
    for block in (half, one, bins):
        for v in block["variants"].values():
            assert v["seeds"] == [1, 2] and all(x > 0 for x in v["all"])
    # on the 1 s values: the windows whose 0.5 s window one raw row earlier exists too (a run's first row has none)
    assert set(bins["variants"]) == {"1s", "05bin"} and half["windows"] - 4 <= bins["windows"] <= half["windows"]
    # 사이클 전용 differs from 0.5초 원본 inside the cycles only
    assert half["variants"]["05cyc"]["out"] == half["variants"]["05"]["out"]
    assert half["variants"]["05cyc"]["in"] != half["variants"]["05"]["in"]
    change = pairs.fcx_change(found, "05")
    assert change["basis"] == "validation" and change["band"] >= pairs.FCX_MIN_PCT
    assert change["verdict"] in ("better", "worse", "same") and change["seeds"] == 2
    text = (paths.work_root / "reports" / pairs.TEXT_NAME).read_text(encoding="utf-8")
    assert "## 미래값 예측 비교" in text and "[VG11] 지금 설정" in text and "0.5초 사이클 전용" in text
    # the board and the progress screen
    rows = board.fcx_rows({"fcx": {"VG11|cur": found}}, [])
    assert [(r["title"], r["setting"], r["unit"]) for r in rows] == [("VG11", "지금 설정", "Torr")]
    assert {c["state"] for c in rows[0]["cells"].values()} <= {"better", "worse", "same"}
    assert all(c["in_change"] is not None and c["out_change"] is not None for c in rows[0]["cells"].values())
    svg = oc.fcx_grid(rows, ops.FCX_COLUMNS)
    assert "0.5초 원본 · 0.5초 값으로 잼" in svg and "0.5초 원본 · 1초 값으로 잼" in svg and "미래 step 계획값" in svg
    assert "오차 1초" in svg and "Torr" in svg and pairs.fcx_change(found, "05bin")["basis"] == "validation"
    assert "사이클 안" in svg and ", 밖 " in svg  # P3 works inside the cycles, N2 mostly outside: both on hover
    card = ops.z_fcx({"pairs": {"fcx": {"VG11|cur": found}}, "requests": []})
    assert "미래값 예측 방식 비교" in card and "칸 4 / 4 끝남" in card and "모두 끝남" in card
    assert "0.5초 원본 (1초 값)" in text


def test_cv_candidates_are_confirmed_gains_without_a_check(lab, tmp_path, monkeypatch):  # noqa: F811
    from ald_lab.report.lab import hpo_html
    from ald_lab.server import Lab

    rows = [
        {"name": "fc_gain", "task": "forecast", "state": "done", "top": {"mean": 0.9}, "record": {"mean": 1.0}},
        {"name": "vs_gain", "task": "virtual_sensor", "state": "done", "top": {"mean": 0.5}, "record": {"mean": 1.0}},
        {"name": "vs_worse", "task": "virtual_sensor", "state": "done", "top": {"mean": 1.1}, "record": {"mean": 1.0}},
        {"name": "vs_checked", "task": "virtual_sensor", "state": "done", "top": {"mean": 0.5}, "record": {"mean": 1.0},
         "cv": {"folds": []}},
        {"name": "vs_waiting", "task": "virtual_sensor", "state": "done", "top": {"mean": 0.5}, "record": {"mean": 1.0},
         "followups": [{"kind": "교차검증 확인"}]},
        {"name": "vs_no_record", "task": "virtual_sensor", "state": "done", "top": {"mean": 0.5}, "record": None},
    ]
    assert hpo.cv_candidates(rows) == ["vs_gain", "fc_gain"]  # virtual sensors first, forecasting last

    paths, split_path = lab
    base = _ledger_reference(tmp_path, split_path, paths)
    study = _study(tmp_path, base, name="cvall", trials=2, enqueue=[], pruner={"kind": "none"},
                   enqueue_from={"experiment": "synthetic", "min_seeds": 2}, space={"d_model": [8, 16]})
    hpo.run_study(study, paths, devices=["cpu"])
    monkeypatch.setattr(hpo, "study_files", lambda folder_=None: [study])
    monkeypatch.setattr(launch, "ensure_worker", lambda work_root: False)
    monkeypatch.setattr(hpo, "top_results", lambda spec, paths_: {"label": "cvall_r1", "mean": 1e-9, "seeds": 3,
                                                                   "settings": 1})  # a confirmation far below
    page = hpo_html(paths, live=True)
    assert "확정 개선 1개 모두 교차검증 확인" in page and "data-hpo-cv-all" in page
    out = Lab(paths, examples=False).hpo_cvcheck_all({"gpus": "cpu"})
    assert out["studies"] == ["cvall"] and len(out["ids"]) == 10
    page = hpo_html(paths, live=True)
    assert "data-hpo-cv-all" not in page and "교차검증 확인: 1번째로 대기" in page  # queued: not offered twice
    with pytest.raises(launch.LaunchError):
        Lab(paths, examples=False).hpo_cvcheck_all({"gpus": "cpu"})
    for i in out["ids"]:
        launch.cancel(paths.work_root, i)
