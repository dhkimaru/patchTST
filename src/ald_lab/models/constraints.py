"""Settings a model would reject, checked before a job is queued or a search combination is drawn (no torch)."""

from __future__ import annotations

from typing import Any

from . import defaults

RESIDUALS = ("auto", "template", "none", "schedule")


def multires_list(value: Any) -> list[float]:
    """Coarse bin lengths of ``multires_seconds`` (장기 예측 L1): a list, one number, or text such as ``"10,60"``;
    ``none``, ``끔``, empty or 0 mean no coarse series (the dashboard form offers the text forms)."""

    if value is None or value is False:
        return []
    if isinstance(value, str):
        words = [w.strip() for w in value.replace(";", ",").replace("·", ",").split(",")]
        value = [w for w in words if w and w.lower() not in ("none", "끔", "0")]
    elif isinstance(value, (int, float)):
        value = [value] if value else []
    return [float(v) for v in value]


def combo_problems(name: str, params: dict[str, Any], context_seconds: float) -> list[str]:
    """Why ``params`` cannot build model ``name`` for a window of ``context_seconds`` (empty when fine)."""

    problems = []
    if "multires_seconds" in params:
        try:
            coarse = multires_list(params["multires_seconds"])
        except (TypeError, ValueError):
            problems.append(f"{name}: 긴 과거 묶음 길이는 '10,60'처럼 초를 쉼표로 적습니다 ({params['multires_seconds']!r})")
        else:
            if any(s <= 0 for s in coarse):
                problems.append(f"{name}: 긴 과거 묶음 길이는 0보다 커야 합니다 ({params['multires_seconds']!r})")
    if name in ("patchtst", "itransformer"):
        d_model = int(params.get("d_model", defaults.DEEP[name]["d_model"]))
        heads = int(params.get("n_heads", defaults.DEEP[name]["n_heads"]))
        if heads <= 0 or d_model % heads:
            problems.append(f"{name}: d_model {d_model}은 head 수 {heads}로 나누어떨어져야 합니다")
    if name == "patchtst":
        patch = float(params.get("patch_seconds", defaults.DEEP["patchtst"]["patch_len"]))
        stride = float(params.get("stride_seconds", defaults.DEEP["patchtst"]["stride"]))
        if patch > context_seconds:
            problems.append(f"patchtst: patch {patch:g}초가 window {context_seconds:g}초보다 깁니다")
        if stride > patch:
            problems.append(f"patchtst: patch 간격 {stride:g}초가 patch {patch:g}초보다 깁니다")
    if name == "dlinear" and float(params.get("kernel_seconds", defaults.DEEP["dlinear"]["kernel"])) > context_seconds:
        problems.append("dlinear: 이동평균 길이가 window보다 깁니다")
    for key, value in params.items():
        if (isinstance(value, (int, float)) and not isinstance(value, bool) and value <= 0 and not key.endswith("dropout")
                and key != "multires_seconds"):  # 0 there means no coarse series
            problems.append(f"{name}: {key}는 0보다 커야 합니다 ({value})")
    return problems


def job_problems(name: str, params: dict[str, Any], context_seconds: float) -> list[str]:
    """:func:`combo_problems` for a job's params as the runner reads them: ``train.*`` keys set the training (a
    warmup of 0 epochs is fine) and ``residual`` the target scaling, so only the other keys build the model; a
    warmup as long as the training is refused.

    The queue checked every key as a model setting, so a best setting with ``train.warmup_epochs: 0`` was refused
    ("0보다 커야 합니다") and every cross-validation check holding one was left out of the queue (12-21)."""

    model = {k: v for k, v in params.items() if not k.startswith("train.") and k != "residual"}
    problems = combo_problems(name, model, context_seconds)
    if str(params.get("residual", "auto")) not in RESIDUALS:
        problems.append(f"{name}: 학습 대상(residual)은 {', '.join(RESIDUALS)} 중 하나입니다 ({params['residual']!r})")
    epochs, warmup = params.get("train.max_epochs"), params.get("train.warmup_epochs")
    if epochs is not None and warmup is not None and int(warmup) >= int(epochs):
        problems.append("warmup이 최대 epoch보다 깁니다")
    return problems
