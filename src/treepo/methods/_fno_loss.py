"""Coordinate losses shared by the neural-operator training paths.

The public target metric is one point distance per example.  ``sum_l1`` keeps
that distance invariant across the DSPy and neural-operator families:
``sum_j |prediction_j - target_j|``.  The historical coordinate-mean MSE
remains available only as an explicit compatibility mode.
"""

from __future__ import annotations

from typing import Any

SUM_L1 = "sum_l1"
SUM_SQUARED = "sum_squared"
COORDINATE_MEAN_MSE = "coordinate_mean_mse"
TRAINING_LOSSES = frozenset({SUM_L1, SUM_SQUARED, COORDINATE_MEAN_MSE})
#: Losses that sum (rather than average) over coordinates. Comparing a summed
#: and an averaged loss changes the task weighting with K, so matched loss
#: comparisons should hold this reduction fixed.
SUMMED_TRAINING_LOSSES = frozenset({SUM_L1, SUM_SQUARED})


def normalize_training_loss(value: Any) -> str:
    """Return one validated neural-operator coordinate-loss identifier."""

    normalized = str(value or "").strip().lower()
    if normalized not in TRAINING_LOSSES:
        choices = ", ".join(sorted(TRAINING_LOSSES))
        raise ValueError(f"training_loss must be one of {{{choices}}}, got {value!r}")
    return normalized


def per_row_training_loss(
    prediction: Any,
    target: Any,
    *,
    training_loss: str,
    coord_mask: Any | None = None,
) -> Any:
    """Reduce coordinate residuals to one loss per leading row.

    ``coord_mask`` (same shape as ``target``, boolean) marks observed
    coordinates for partially observed vector targets. Unobserved coordinates
    are removed by selection, never by multiplication, so a NaN placeholder in
    ``target`` contributes neither loss nor gradient. ``sum_l1`` sums over the
    observed coordinates; ``coordinate_mean_mse`` averages over them. A row
    with no observed coordinate reduces to zero; callers must drop it.
    """

    mode = normalize_training_loss(training_loss)
    if coord_mask is None:
        residual = prediction - target
        if mode == SUM_L1:
            return residual.abs().sum(dim=-1)
        if mode == SUM_SQUARED:
            return residual.square().sum(dim=-1)
        return residual.square().mean(dim=-1)
    mask = coord_mask.to(dtype=bool) if hasattr(coord_mask, "to") else coord_mask
    safe_target = target.where(mask, prediction.detach())
    residual = (prediction - safe_target).where(mask, prediction.new_zeros(()))
    if mode == SUM_L1:
        return residual.abs().sum(dim=-1)
    if mode == SUM_SQUARED:
        return residual.square().sum(dim=-1)
    count = mask.sum(dim=-1).clamp_min(1).to(dtype=residual.dtype)
    return residual.square().sum(dim=-1) / count


def pointwise_training_loss(residual: Any, *, training_loss: str) -> Any:
    """Elementwise loss of a residual under the configured loss shape."""

    mode = normalize_training_loss(training_loss)
    return residual.abs() if mode == SUM_L1 else residual.square()


def per_row_distribution_loss(
    prediction: Any,
    support: Any,
    probs: Any,
    *,
    training_loss: str,
) -> Any:
    """Expected pointwise loss under per-coordinate target distributions.

    ``prediction`` is ``[..., K]``; ``support`` and ``probs`` are
    ``[..., K, S]`` (padding entries carry probability 0 and a finite support
    value). For each coordinate the loss is ``sum_s probs_s * l(pred - support_s)``,
    i.e. the risk whose minimizer is the l-Bayes act under the target
    distribution, for whichever pointwise loss is configured (Lean L6:
    ``MultiTargetTeacherTransfer.distRisk_teacher_sub_reference_le``). A
    coordinate with zero total mass is unobserved and contributes neither loss
    nor gradient. Coordinates reduce as in :func:`per_row_training_loss`.
    """

    mode = normalize_training_loss(training_loss)
    observed = probs.sum(dim=-1) > 0.0
    residual = prediction.unsqueeze(-1) - support
    expected = (probs * pointwise_training_loss(residual, training_loss=mode)).sum(dim=-1)
    expected = expected.where(observed, expected.new_zeros(()))
    if mode in SUMMED_TRAINING_LOSSES:
        return expected.sum(dim=-1)
    count = observed.sum(dim=-1).clamp_min(1).to(dtype=expected.dtype)
    return expected.sum(dim=-1) / count


def training_loss_definition(training_loss: str) -> str:
    """Return a serialization-friendly mathematical definition."""

    mode = normalize_training_loss(training_loss)
    if mode == SUM_L1:
        return "sum_absolute_coordinate_error"
    if mode == SUM_SQUARED:
        return "sum_squared_coordinate_error"
    return "coordinate_mean_squared_error"


__all__ = [
    "COORDINATE_MEAN_MSE",
    "SUMMED_TRAINING_LOSSES",
    "SUM_L1",
    "SUM_SQUARED",
    "TRAINING_LOSSES",
    "normalize_training_loss",
    "per_row_distribution_loss",
    "per_row_training_loss",
    "pointwise_training_loss",
    "training_loss_definition",
]
