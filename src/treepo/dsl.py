"""Design-based statistical inference (DSL / PPI++) over frozen C-Tree predictions.

Core-light, ``numpy``-only finite-population inference pairing frozen
compression-tree predictions with held-out probability samples of gold labels:

- :func:`difference_estimate_srswor`: generalized difference / DSL mean with
  exact SRSWOR variance, normal & ``t_{n-1}`` CIs, gold-only comparison, and
  residual variance ratio ``s_e^2 / s_Y^2``.
- :func:`subgroup_contrast_srswor`: design-unbiased subgroup contrast under SRSWOR.
- :func:`power_tuned_ppi_srswor`: PPI++ / GREG power-tuned difference mean with
  optional ``[0, 1]`` clipping and finite-population-exact K-fold cross-fitting.
- :func:`allocate_disagreement_strata` & :func:`stratified_difference_estimate`:
  disagreement-stratified sample allocation with ``pi_min`` floor and exact
  stratified SRSWOR difference inference with Satterthwaite ``t``-CI.
- :func:`allocate_group_stratified_sample`: proportional group-stratified SRSWOR
  allocation with per-group minimums for fixed-effect regressions.
- :func:`dsl_ols_regression`: debiased moment-equation OLS for compressed text
  as outcome (Case A), covariate (Case B), or both, with exact Frisch--Waugh--Lovell
  fixed-effect projection (``fe_groups``) and finite-population / superpopulation
  sandwich standard errors.
- :func:`gold_sample_size` (and alias :func:`gold_sample_size_calculator`):
  finite-population SRSWOR gold sample-size and precision calculator.
- :func:`dsl_ppipp_estimate`: unified convenience entry point for PPI++ or
  stratified DSL estimation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np

from treepo._math_stats import norm_ppf, t_ppf


@dataclass(frozen=True)
class DifferenceEstimateResult:
    """Result of the SRSWOR generalized difference / DSL mean calculation."""

    estimate: float
    variance: float
    se: float
    ci_normal: Tuple[float, float]
    ci_t: Tuple[float, float]
    gold_only_estimate: float
    gold_only_variance: float
    gold_only_se: float
    gold_only_ci_normal: Tuple[float, float]
    gold_only_ci_t: Tuple[float, float]
    naive_plugin_estimate: float
    residual_mean: float
    s_e_sq: float
    s_y_sq: float
    variance_ratio: float
    label_savings: float
    ess_multiplier: float
    n: int
    N: int
    fpc: float
    df: int
    alpha: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PowerTunedPPIResult:
    """Result of the SRSWOR PPI++ / GREG power-tuned difference calculation."""

    estimate: float
    variance: float
    se: float
    ci_normal: Tuple[float, float]
    ci_t: Tuple[float, float]
    lambda_hat: float
    lambda_hat_raw: float
    fold_lambdas: Optional[Tuple[float, ...]]
    clipped: bool
    crossfit: bool
    n_folds: int
    gold_only_estimate: float
    gold_only_variance: float
    gold_only_se: float
    plain_dsl_estimate: float
    plain_dsl_variance: float
    plain_dsl_se: float
    naive_plugin_estimate: float
    s_e_tuned_sq: float
    s_y_sq: float
    variance_ratio: float
    label_savings: float
    n: int
    N: int
    fpc: float
    df: int
    alpha: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StratumAllocationResult:
    """Disagreement-stratified sampling design with ``pi_min`` floor."""

    strata_all: np.ndarray
    stratum_ids: Tuple[int, ...]
    stratum_sizes: Dict[int, int]
    allocations: Dict[int, int]
    inclusion_probs: Dict[int, float]
    stratum_disagreement_rms: Dict[int, float]
    cutpoints: Tuple[float, ...]
    n_total: int
    N: int
    n_strata: int
    strategy: str
    pi_min_requested: float
    pi_min_realized: float

    def sample_indices(self, rng: np.random.Generator) -> np.ndarray:
        """Draw a stratified SRSWOR index sample matching ``allocations``."""
        picks: List[np.ndarray] = []
        for h in self.stratum_ids:
            idx_h = np.where(self.strata_all == h)[0]
            n_h = self.allocations[h]
            picks.append(rng.choice(idx_h, size=n_h, replace=False))
        return np.sort(np.concatenate(picks))

    def pi_all(self) -> np.ndarray:
        """Per-unit inclusion probability vector ``pi_i`` of length ``N``."""
        pi = np.empty(self.N, dtype=float)
        for h in self.stratum_ids:
            pi[self.strata_all == h] = self.inclusion_probs[h]
        return pi

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["strata_all"] = self.strata_all.tolist()
        return d


@dataclass(frozen=True)
class StratifiedDifferenceResult:
    """Result of the exact stratified SRSWOR difference calculation."""

    estimate: float
    variance: float
    se: float
    ci_normal: Tuple[float, float]
    ci_t: Tuple[float, float]
    df_satterthwaite: float
    gold_only_estimate: float
    gold_only_variance: float
    gold_only_se: float
    gold_only_ci_normal: Tuple[float, float]
    gold_only_ci_t: Tuple[float, float]
    gold_only_df_satterthwaite: float
    naive_plugin_estimate: float
    variance_ratio: float
    label_savings: float
    per_stratum: List[Dict[str, Any]]
    n: int
    N: int
    n_strata: int
    alpha: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DSLOlsResult:
    """Result of debiased moment-equation DSL OLS regression."""

    coef: np.ndarray
    se: np.ndarray
    cov: np.ndarray
    ci_normal: np.ndarray  # shape (p, 2)
    ci_t: np.ndarray  # shape (p, 2)
    se_finite_pop: np.ndarray
    se_superpop: np.ndarray
    gold_only_coef: np.ndarray
    gold_only_se: np.ndarray
    gold_only_ci_normal: np.ndarray
    gold_only_ci_t: np.ndarray
    naive_plugin_coef: np.ndarray
    naive_plugin_se: np.ndarray
    variance_ratio: np.ndarray
    label_savings: np.ndarray
    feature_names: Tuple[str, ...]
    case: str  # "outcome", "covariate", or "both"
    fpc_applied: bool
    gram_is_pd: bool
    gram_min_eig: float
    fallback_used: bool
    warning_message: Optional[str]
    n: int
    N: int
    p: int
    df: int
    alpha: float
    n_fe_groups: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coef": self.coef.tolist(),
            "se": self.se.tolist(),
            "cov": self.cov.tolist(),
            "ci_normal": self.ci_normal.tolist(),
            "ci_t": self.ci_t.tolist(),
            "se_finite_pop": self.se_finite_pop.tolist(),
            "se_superpop": self.se_superpop.tolist(),
            "gold_only_coef": self.gold_only_coef.tolist(),
            "gold_only_se": self.gold_only_se.tolist(),
            "gold_only_ci_normal": self.gold_only_ci_normal.tolist(),
            "gold_only_ci_t": self.gold_only_ci_t.tolist(),
            "naive_plugin_coef": self.naive_plugin_coef.tolist(),
            "naive_plugin_se": self.naive_plugin_se.tolist(),
            "variance_ratio": self.variance_ratio.tolist(),
            "label_savings": self.label_savings.tolist(),
            "feature_names": list(self.feature_names),
            "case": self.case,
            "fpc_applied": self.fpc_applied,
            "gram_is_pd": self.gram_is_pd,
            "gram_min_eig": self.gram_min_eig,
            "fallback_used": self.fallback_used,
            "warning_message": self.warning_message,
            "n": self.n,
            "N": self.N,
            "p": self.p,
            "df": self.df,
            "alpha": self.alpha,
            "n_fe_groups": self.n_fe_groups,
        }


@dataclass(frozen=True)
class GoldSampleSizeResult:
    """Finite-population SRSWOR gold sample-size and power calculation."""

    n_required: int
    n_required_t: int
    n_infinite_pop: int
    N: int
    S_e_sq: float
    target_se: float
    target_me: float
    realized_se: float
    realized_me_normal: float
    realized_me_t: float
    alpha: float
    S_y_sq: Optional[float]
    n_gold_only: Optional[int]
    labels_saved: Optional[int]
    pct_labels_saved: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _validate_srswor_inputs(
    y_hat_all: Sequence[float],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_hat = np.asarray(y_hat_all, dtype=float)
    y_gold = np.asarray(y_gold_sampled, dtype=float)
    idx = np.asarray(sampled_idx, dtype=int)

    if y_hat.ndim != 1 or y_hat.size < 2:
        raise ValueError("y_hat_all must be a 1D sequence with N >= 2.")
    if not np.all(np.isfinite(y_hat)):
        raise ValueError("y_hat_all must contain only finite values.")
    if y_gold.ndim != 1 or idx.ndim != 1 or y_gold.size != idx.size:
        raise ValueError(
            "y_gold_sampled and sampled_idx must be 1D sequences of equal length."
        )
    if not np.all(np.isfinite(y_gold)):
        raise ValueError("y_gold_sampled must contain only finite values.")
    n = idx.size
    pop_n = y_hat.size
    if n < 2 or n > pop_n:
        raise ValueError(f"Sample size n={n} must satisfy 2 <= n <= N={pop_n}.")
    if np.any(idx < 0) or np.any(idx >= pop_n):
        raise ValueError(f"sampled_idx entries must lie in [0, {pop_n - 1}].")
    if np.unique(idx).size != n:
        raise ValueError("sampled_idx must contain unique indices (SRSWOR).")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
    return y_hat, y_gold, idx


def _ci_pair(est: float, se: float, crit: float) -> Tuple[float, float]:
    half = float(crit * se)
    return (float(est - half), float(est + half))


def difference_estimate_srswor(
    y_hat_all: Sequence[float],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    alpha: float = 0.05,
) -> DifferenceEstimateResult:
    """Generalized difference / DSL mean under SRSWOR."""
    y_hat, y_gold, idx = _validate_srswor_inputs(
        y_hat_all, y_gold_sampled, sampled_idx, alpha
    )
    pop_n = int(y_hat.size)
    n = int(idx.size)
    fpc = 1.0 - (n / float(pop_n))
    df = n - 1

    naive_mean = float(np.mean(y_hat))
    residuals = y_gold - y_hat[idx]
    res_mean = float(np.mean(residuals))
    est = naive_mean + res_mean

    s_e_sq = float(np.var(residuals, ddof=1))
    s_y_sq = float(np.var(y_gold, ddof=1))

    var_dsl = max(0.0, fpc * s_e_sq / float(n))
    se_dsl = math.sqrt(var_dsl)

    gold_est = float(np.mean(y_gold))
    var_gold = max(0.0, fpc * s_y_sq / float(n))
    se_gold = math.sqrt(var_gold)

    z_crit = float(norm_ppf(1.0 - alpha / 2.0))
    t_crit = float(t_ppf(1.0 - alpha / 2.0, df=df))

    if s_y_sq > 0.0:
        var_ratio = s_e_sq / s_y_sq
        label_savings = 1.0 - var_ratio
        ess_mult = (s_y_sq / s_e_sq) if s_e_sq > 0.0 else float("inf")
    else:
        var_ratio = float("nan")
        label_savings = float("nan")
        ess_mult = float("nan")

    return DifferenceEstimateResult(
        estimate=est,
        variance=var_dsl,
        se=se_dsl,
        ci_normal=_ci_pair(est, se_dsl, z_crit),
        ci_t=_ci_pair(est, se_dsl, t_crit),
        gold_only_estimate=gold_est,
        gold_only_variance=var_gold,
        gold_only_se=se_gold,
        gold_only_ci_normal=_ci_pair(gold_est, se_gold, z_crit),
        gold_only_ci_t=_ci_pair(gold_est, se_gold, t_crit),
        naive_plugin_estimate=naive_mean,
        residual_mean=res_mean,
        s_e_sq=s_e_sq,
        s_y_sq=s_y_sq,
        variance_ratio=var_ratio,
        label_savings=label_savings,
        ess_multiplier=ess_mult,
        n=n,
        N=pop_n,
        fpc=fpc,
        df=df,
        alpha=float(alpha),
    )


def subgroup_contrast_srswor(
    y_hat_all: Sequence[float],
    group_a_mask: Sequence[bool],
    group_b_mask: Sequence[bool],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    alpha: float = 0.05,
) -> DifferenceEstimateResult:
    """Design-unbiased subgroup contrast ``mu_A - mu_B`` via linear ``phi_i`` under SRSWOR."""
    y_hat, y_gold, idx = _validate_srswor_inputs(
        y_hat_all, y_gold_sampled, sampled_idx, alpha
    )
    mask_a = np.asarray(group_a_mask, dtype=bool)
    mask_b = np.asarray(group_b_mask, dtype=bool)
    pop_n = y_hat.size
    if mask_a.shape != (pop_n,) or mask_b.shape != (pop_n,):
        raise ValueError("group_a_mask and group_b_mask must match length of y_hat_all.")
    n_a = int(np.sum(mask_a))
    n_b = int(np.sum(mask_b))
    if n_a < 1 or n_b < 1:
        raise ValueError(f"Both subgroups must be non-empty (got N_A={n_a}, N_B={n_b}).")

    weights = pop_n * (mask_a.astype(float) / n_a - mask_b.astype(float) / n_b)
    phi_hat_all = weights * y_hat
    phi_gold_sampled = weights[idx] * y_gold
    return difference_estimate_srswor(
        phi_hat_all, phi_gold_sampled, idx, alpha=alpha
    )


def _estimate_lambda(
    y_gold: np.ndarray, y_hat: np.ndarray, clip_lambda: bool
) -> Tuple[float, float]:
    if y_gold.size < 2:
        return 0.0, 0.0
    var_hat = float(np.var(y_hat, ddof=1))
    if var_hat <= 1e-15:
        return 0.0, 0.0
    cov = float(np.cov(y_gold, y_hat, ddof=1)[0, 1])
    lam_raw = cov / var_hat
    lam = float(np.clip(lam_raw, 0.0, 1.0)) if clip_lambda else float(lam_raw)
    return lam, float(lam_raw)


def power_tuned_ppi_srswor(
    y_hat_all: Sequence[float],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    alpha: float = 0.05,
    clip_lambda: bool = True,
    crossfit: bool = False,
    n_folds: int = 5,
    seed: Optional[int] = 0,
) -> PowerTunedPPIResult:
    """PPI++ / GREG power-tuned difference mean under SRSWOR.

    When ``crossfit=True``, uses K-fold cross-fitting with finite-population-exact
    leave-training-fold-out centering for exact zero finite-sample bias.

    Note on fold-assignment exchangeability: exact finite-population
    unbiasedness requires that the fold partition be symmetric with respect to
    the unordered sampled subset. Pass ``sampled_idx`` in random draw order
    (as returned by ``rng.choice(N, size=n, replace=False)``), vary ``seed``
    across repeated draws, or pass ``seed=None`` to draw a fresh random fold
    permutation whenever ``sampled_idx`` has been sorted.
    """
    y_hat, y_gold, idx = _validate_srswor_inputs(
        y_hat_all, y_gold_sampled, sampled_idx, alpha
    )
    pop_n = int(y_hat.size)
    n = int(idx.size)
    fpc = 1.0 - (n / float(pop_n))
    df = n - 1

    y_hat_s = y_hat[idx]
    mean_yhat_all = float(np.mean(y_hat))
    sum_yhat_all = float(np.sum(y_hat))

    plain = difference_estimate_srswor(y_hat, y_gold, idx, alpha=alpha)

    lam_full, lam_full_raw = _estimate_lambda(y_gold, y_hat_s, clip_lambda=clip_lambda)

    if not crossfit:
        est = float(np.mean(y_gold) + lam_full * (mean_yhat_all - float(np.mean(y_hat_s))))
        pseudo_obs = y_gold + lam_full * (mean_yhat_all - y_hat_s)
        s_e_tuned_sq = float(np.var(pseudo_obs, ddof=1))
        lam_reported = lam_full
        lam_raw_reported = lam_full_raw
        fold_lambdas: Optional[Tuple[float, ...]] = None
        used_folds = 1
    else:
        if n < 4:
            raise ValueError(
                f"crossfit=True requires at least n >= 4 sampled observations (got n={n})."
            )
        k_folds = int(min(max(2, n_folds), n // 2))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, k_folds)

        z_tilde = np.empty(n, dtype=float)
        r_cf = np.empty(n, dtype=float)
        fold_lam_list: List[float] = []
        fold_lam_raw_list: List[float] = []

        for k in range(k_folds):
            val_pos = folds[k]
            train_mask = np.ones(n, dtype=bool)
            train_mask[val_pos] = False
            train_pos = np.where(train_mask)[0]

            lam_k, lam_k_raw = _estimate_lambda(
                y_gold[train_pos], y_hat_s[train_pos], clip_lambda=clip_lambda
            )
            fold_lam_list.append(lam_k)
            fold_lam_raw_list.append(lam_k_raw)

            n_train = int(train_pos.size)
            n_rem = pop_n - n_train
            sum_train_yhat = float(np.sum(y_hat_s[train_pos]))
            mu_rem_yhat = (sum_yhat_all - sum_train_yhat) / float(n_rem)
            scale_k = float(n_rem) / float(pop_n)

            z_tilde[val_pos] = y_gold[val_pos] + lam_k * scale_k * (
                mu_rem_yhat - y_hat_s[val_pos]
            )
            r_cf[val_pos] = y_gold[val_pos] + lam_k * (mean_yhat_all - y_hat_s[val_pos])

        est = float(np.mean(z_tilde))
        s_e_tuned_sq = float(np.var(r_cf, ddof=1))
        lam_reported = float(np.mean(fold_lam_list))
        lam_raw_reported = float(np.mean(fold_lam_raw_list))
        fold_lambdas = tuple(fold_lam_list)
        used_folds = k_folds

    var_ppi = max(0.0, fpc * s_e_tuned_sq / float(n))
    se_ppi = math.sqrt(var_ppi)

    z_crit = float(norm_ppf(1.0 - alpha / 2.0))
    t_crit = float(t_ppf(1.0 - alpha / 2.0, df=df))

    if plain.s_y_sq > 0.0:
        var_ratio = s_e_tuned_sq / plain.s_y_sq
        label_savings = 1.0 - var_ratio
    else:
        var_ratio = float("nan")
        label_savings = float("nan")

    return PowerTunedPPIResult(
        estimate=est,
        variance=var_ppi,
        se=se_ppi,
        ci_normal=_ci_pair(est, se_ppi, z_crit),
        ci_t=_ci_pair(est, se_ppi, t_crit),
        lambda_hat=lam_reported,
        lambda_hat_raw=lam_raw_reported,
        fold_lambdas=fold_lambdas,
        clipped=bool(clip_lambda),
        crossfit=bool(crossfit),
        n_folds=used_folds,
        gold_only_estimate=plain.gold_only_estimate,
        gold_only_variance=plain.gold_only_variance,
        gold_only_se=plain.gold_only_se,
        plain_dsl_estimate=plain.estimate,
        plain_dsl_variance=plain.variance,
        plain_dsl_se=plain.se,
        naive_plugin_estimate=plain.naive_plugin_estimate,
        s_e_tuned_sq=s_e_tuned_sq,
        s_y_sq=plain.s_y_sq,
        variance_ratio=var_ratio,
        label_savings=label_savings,
        n=n,
        N=pop_n,
        fpc=fpc,
        df=df,
        alpha=float(alpha),
    )


def allocate_disagreement_strata(
    disagreement_scores: Sequence[float],
    n_total: int,
    n_strata: int = 2,
    *,
    strategy: str = "neyman_proxy",
    pi_min: float = 0.05,
    quantiles: Optional[Sequence[float]] = None,
    high_stratum_multiplier: float = 2.0,
) -> StratumAllocationResult:
    """Disagreement-stratified sample allocation with safe ``pi_min`` floor."""
    scores = np.asarray(disagreement_scores, dtype=float)
    if scores.ndim != 1 or scores.size < 4:
        raise ValueError("disagreement_scores must be a 1D sequence with N >= 4.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("disagreement_scores must contain only finite values.")
    pop_n = int(scores.size)
    if n_strata < 2:
        raise ValueError(f"n_strata must be >= 2, got {n_strata!r}.")
    if n_total < 2 * n_strata or n_total > pop_n:
        raise ValueError(
            f"n_total={n_total} must satisfy 2 * n_strata ({2 * n_strata}) <= n_total <= N ({pop_n})."
        )
    if not math.isfinite(float(pi_min)) or not (0.0 < pi_min <= 1.0):
        raise ValueError(f"pi_min must lie in (0, 1], got {pi_min!r}.")
    if strategy not in {"proportional", "neyman_proxy", "oversample_high"}:
        raise ValueError(
            f"Unknown strategy {strategy!r}; expected 'proportional', 'neyman_proxy', or 'oversample_high'."
        )

    abs_scores = np.abs(scores)

    if quantiles is None:
        qs = [i / float(n_strata) for i in range(1, n_strata)]
    else:
        qs = sorted(float(q) for q in quantiles)
        if len(qs) != n_strata - 1 or any(q <= 0.0 or q >= 1.0 for q in qs):
            raise ValueError(
                f"quantiles must have length n_strata - 1 = {n_strata - 1} strictly inside (0, 1)."
            )

    order = np.argsort(abs_scores, kind="mergesort")
    strata_all = np.zeros(pop_n, dtype=int)
    cut_positions = [int(round(q * pop_n)) for q in qs]
    for i in range(len(cut_positions)):
        lo_bound = 2 * (i + 1)
        hi_bound = pop_n - 2 * (n_strata - 1 - i)
        cut_positions[i] = int(min(max(cut_positions[i], lo_bound), hi_bound))
    cutpoints: List[float] = []
    prev = 0
    for h, pos in enumerate(cut_positions + [pop_n]):
        strata_all[order[prev:pos]] = h
        if pos < pop_n:
            cutpoints.append(float(abs_scores[order[pos]]))
        prev = pos

    stratum_ids = tuple(range(n_strata))
    stratum_sizes = {h: int(np.sum(strata_all == h)) for h in stratum_ids}

    overall_rms = float(np.sqrt(np.mean(abs_scores ** 2)))
    rms_by_h: Dict[int, float] = {}
    for h in stratum_ids:
        vals_h = abs_scores[strata_all == h]
        rms_by_h[h] = float(np.sqrt(np.mean(vals_h ** 2)))

    raw_weights: Dict[int, float] = {}
    for h in stratum_ids:
        n_h_pop = float(stratum_sizes[h])
        if strategy == "proportional":
            raw_weights[h] = n_h_pop
        elif strategy == "neyman_proxy":
            proxy_sd = max(rms_by_h[h], 0.25 * overall_rms, 1e-6)
            raw_weights[h] = n_h_pop * proxy_sd
        else:
            mult = float(high_stratum_multiplier) if h == n_strata - 1 else 1.0
            raw_weights[h] = n_h_pop * mult

    min_req: Dict[int, int] = {
        h: min(stratum_sizes[h], max(2, int(math.ceil(pi_min * stratum_sizes[h]))))
        for h in stratum_ids
    }
    if sum(min_req.values()) > n_total:
        min_req = {h: min(stratum_sizes[h], 2) for h in stratum_ids}

    alloc: Dict[int, int] = dict(min_req)
    remaining = int(n_total - sum(alloc.values()))

    if remaining > 0:
        active = [h for h in stratum_ids if alloc[h] < stratum_sizes[h]]
        while remaining > 0 and active:
            w_sum = sum(raw_weights[h] for h in active)
            extras = {h: remaining * (raw_weights[h] / w_sum) for h in active}
            capped_any = False
            for h in list(active):
                cap = stratum_sizes[h] - alloc[h]
                if extras[h] >= cap:
                    alloc[h] = stratum_sizes[h]
                    remaining -= cap
                    active.remove(h)
                    capped_any = True
            if capped_any:
                continue
            floors = {h: int(math.floor(extras[h])) for h in active}
            for h in active:
                alloc[h] += floors[h]
                remaining -= floors[h]
            rem_order = sorted(
                active, key=lambda h: (extras[h] - floors[h], raw_weights[h]), reverse=True
            )
            for h in rem_order:
                if remaining <= 0:
                    break
                if alloc[h] < stratum_sizes[h]:
                    alloc[h] += 1
                    remaining -= 1
            break

    inclusion_probs = {h: alloc[h] / float(stratum_sizes[h]) for h in stratum_ids}
    pi_min_realized = float(min(inclusion_probs.values()))

    return StratumAllocationResult(
        strata_all=strata_all,
        stratum_ids=stratum_ids,
        stratum_sizes=stratum_sizes,
        allocations=alloc,
        inclusion_probs=inclusion_probs,
        stratum_disagreement_rms=rms_by_h,
        cutpoints=tuple(cutpoints),
        n_total=int(n_total),
        N=pop_n,
        n_strata=int(n_strata),
        strategy=strategy,
        pi_min_requested=float(pi_min),
        pi_min_realized=pi_min_realized,
    )


def _satterthwaite_df(var_contribs: Sequence[float], dfs: Sequence[int]) -> float:
    total = float(sum(var_contribs))
    if total <= 0.0:
        return float(max(1, sum(dfs)))
    denom = sum((v * v) / float(d) for v, d in zip(var_contribs, dfs) if d > 0 and v > 0.0)
    if denom <= 0.0:
        return float(max(1, sum(dfs)))
    return float(max(1.0, (total * total) / denom))


def stratified_difference_estimate(
    y_hat_all: Sequence[float],
    strata_all: Sequence[Any],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    alpha: float = 0.05,
) -> StratifiedDifferenceResult:
    """Exact stratified SRSWOR difference mean with Satterthwaite ``t``-CI."""
    y_hat, y_gold, idx = _validate_srswor_inputs(
        y_hat_all, y_gold_sampled, sampled_idx, alpha
    )
    strata = np.asarray(strata_all)
    pop_n = int(y_hat.size)
    if strata.shape != (pop_n,):
        raise ValueError("strata_all must be a 1D sequence of length N.")

    unique_strata = list(dict.fromkeys(strata.tolist()))
    if len(unique_strata) < 1:
        raise ValueError("strata_all must contain at least one stratum.")

    idx_to_gold = {int(i): float(y) for i, y in zip(idx, y_gold)}
    sampled_set = set(idx_to_gold.keys())

    est = 0.0
    var_dsl = 0.0
    gold_est = 0.0
    var_gold = 0.0
    v_dsl_list: List[float] = []
    v_gold_list: List[float] = []
    df_list: List[int] = []
    per_stratum: List[Dict[str, Any]] = []

    for h in unique_strata:
        pop_idx_h = np.where(strata == h)[0]
        n_h_pop = int(pop_idx_h.size)
        w_h = n_h_pop / float(pop_n)

        samp_idx_h = [int(i) for i in pop_idx_h if int(i) in sampled_set]
        n_h = len(samp_idx_h)
        if n_h == 0:
            raise ValueError(f"Stratum {h!r} has 0 sampled units (violates positivity).")
        if n_h == 1 and n_h_pop > 1:
            raise ValueError(
                f"Stratum {h!r} has n_h=1 < N_h={n_h_pop}; at least 2 sampled units "
                "per unsampled stratum are required for unbiased variance estimation."
            )

        y_gold_h = np.array([idx_to_gold[i] for i in samp_idx_h], dtype=float)
        y_hat_samp_h = y_hat[samp_idx_h]
        res_h = y_gold_h - y_hat_samp_h

        mean_yhat_h = float(np.mean(y_hat[pop_idx_h]))
        mu_hat_h = mean_yhat_h + float(np.mean(res_h))
        gold_mean_h = float(np.mean(y_gold_h))

        fpc_h = 1.0 - (n_h / float(n_h_pop))
        if n_h >= 2:
            s_e_sq_h = float(np.var(res_h, ddof=1))
            s_y_sq_h = float(np.var(y_gold_h, ddof=1))
        else:
            s_e_sq_h = 0.0
            s_y_sq_h = 0.0

        v_dsl_h = max(0.0, (w_h ** 2) * fpc_h * s_e_sq_h / float(n_h))
        v_gold_h = max(0.0, (w_h ** 2) * fpc_h * s_y_sq_h / float(n_h))

        est += w_h * mu_hat_h
        gold_est += w_h * gold_mean_h
        var_dsl += v_dsl_h
        var_gold += v_gold_h

        if n_h < n_h_pop and n_h >= 2:
            v_dsl_list.append(v_dsl_h)
            v_gold_list.append(v_gold_h)
            df_list.append(n_h - 1)

        per_stratum.append(
            {
                "stratum": h,
                "N_h": n_h_pop,
                "n_h": n_h,
                "W_h": w_h,
                "pi_h": n_h / float(n_h_pop),
                "mu_hat_h": mu_hat_h,
                "gold_mean_h": gold_mean_h,
                "s_e_sq_h": s_e_sq_h,
                "s_y_sq_h": s_y_sq_h,
                "var_contrib_dsl": v_dsl_h,
                "var_contrib_gold": v_gold_h,
            }
        )

    se_dsl = math.sqrt(var_dsl)
    se_gold = math.sqrt(var_gold)
    df_satt_dsl = _satterthwaite_df(v_dsl_list, df_list)
    df_satt_gold = _satterthwaite_df(v_gold_list, df_list)

    z_crit = float(norm_ppf(1.0 - alpha / 2.0))
    t_crit_dsl = float(t_ppf(1.0 - alpha / 2.0, df=df_satt_dsl))
    t_crit_gold = float(t_ppf(1.0 - alpha / 2.0, df=df_satt_gold))

    if var_gold > 0.0:
        var_ratio = var_dsl / var_gold
        label_savings = 1.0 - var_ratio
    else:
        var_ratio = float("nan")
        label_savings = float("nan")

    return StratifiedDifferenceResult(
        estimate=float(est),
        variance=float(var_dsl),
        se=se_dsl,
        ci_normal=_ci_pair(est, se_dsl, z_crit),
        ci_t=_ci_pair(est, se_dsl, t_crit_dsl),
        df_satterthwaite=df_satt_dsl,
        gold_only_estimate=float(gold_est),
        gold_only_variance=float(var_gold),
        gold_only_se=se_gold,
        gold_only_ci_normal=_ci_pair(gold_est, se_gold, z_crit),
        gold_only_ci_t=_ci_pair(gold_est, se_gold, t_crit_gold),
        gold_only_df_satterthwaite=df_satt_gold,
        naive_plugin_estimate=float(np.mean(y_hat)),
        variance_ratio=var_ratio,
        label_savings=label_savings,
        per_stratum=per_stratum,
        n=int(idx.size),
        N=pop_n,
        n_strata=len(unique_strata),
        alpha=float(alpha),
    )


def _as_2d_design(arr: Sequence[Any], name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {a.shape}.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite values.")
    return a


def _ols_fit_hc1(
    x_mat: np.ndarray, y: np.ndarray, fpc_factor: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard OLS fit with HC1 sandwich covariance (optionally scaled by FPC)."""
    n, p = x_mat.shape
    gram = (x_mat.T @ x_mat) / float(n)
    rhs = (x_mat.T @ y) / float(n)
    try:
        coef = np.linalg.solve(gram, rhs)
        gram_inv = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(x_mat, y, rcond=None)[0]
        gram_inv = np.linalg.pinv(gram)
    resid = y - x_mat @ coef
    scores = x_mat * resid[:, None]
    df_scale = float(n) / float(max(1, n - p))
    meat = ((scores.T @ scores) / float(n)) * df_scale
    cov = fpc_factor * (gram_inv @ meat @ gram_inv) / float(n)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return coef, se, cov


def allocate_group_stratified_sample(
    fe_groups: Sequence[Any],
    n_total: int,
    *,
    min_per_group: int = 2,
) -> StratumAllocationResult:
    """Proportional group-stratified SRSWOR allocation with a per-group minimum."""
    grp_arr = np.asarray(fe_groups)
    if grp_arr.ndim != 1 or grp_arr.size < 2:
        raise ValueError("fe_groups must be a 1D sequence of length N >= 2.")
    pop_n = int(grp_arr.size)
    if n_total < 2 or n_total > pop_n:
        raise ValueError(f"n_total={n_total} must satisfy 2 <= n_total <= N={pop_n}.")
    if min_per_group < 1:
        raise ValueError(f"min_per_group must be >= 1, got {min_per_group!r}.")

    uniq_g, g_inv = np.unique(grp_arr, return_inverse=True)
    n_groups = int(uniq_g.size)
    n_g = np.bincount(g_inv)
    stratum_ids = tuple(range(n_groups))
    stratum_sizes = {h: int(n_g[h]) for h in stratum_ids}

    min_req = {h: min(stratum_sizes[h], int(min_per_group)) for h in stratum_ids}
    if sum(min_req.values()) > n_total:
        raise ValueError(
            f"n_total={n_total} is too small to allocate at least min_per_group={min_per_group} "
            f"to all {n_groups} groups (minimum required = {sum(min_req.values())})."
        )

    alloc = dict(min_req)
    remaining = int(n_total - sum(alloc.values()))
    active = [h for h in stratum_ids if alloc[h] < stratum_sizes[h]]
    while remaining > 0 and active:
        w_sum = sum(float(stratum_sizes[h]) for h in active)
        extras = {h: remaining * (stratum_sizes[h] / w_sum) for h in active}
        capped_any = False
        for h in list(active):
            cap = stratum_sizes[h] - alloc[h]
            if extras[h] >= cap:
                alloc[h] = stratum_sizes[h]
                remaining -= cap
                active.remove(h)
                capped_any = True
        if capped_any:
            continue
        floors = {h: int(math.floor(extras[h])) for h in active}
        for h in active:
            alloc[h] += floors[h]
            remaining -= floors[h]
        rem_order = sorted(
            active, key=lambda h: (extras[h] - floors[h], stratum_sizes[h]), reverse=True
        )
        for h in rem_order:
            if remaining <= 0:
                break
            if alloc[h] < stratum_sizes[h]:
                alloc[h] += 1
                remaining -= 1
        break

    inclusion_probs = {h: alloc[h] / float(stratum_sizes[h]) for h in stratum_ids}
    pi_min_real = float(min(inclusion_probs.values()))

    return StratumAllocationResult(
        strata_all=g_inv.astype(int),
        stratum_ids=stratum_ids,
        stratum_sizes=stratum_sizes,
        allocations=alloc,
        inclusion_probs=inclusion_probs,
        stratum_disagreement_rms={h: 0.0 for h in stratum_ids},
        cutpoints=(),
        n_total=int(n_total),
        N=pop_n,
        n_strata=n_groups,
        strategy="group_proportional",
        pi_min_requested=pi_min_real,
        pi_min_realized=pi_min_real,
    )


def _group_demean(arr: np.ndarray, g_inv: np.ndarray, n_g: np.ndarray) -> np.ndarray:
    """Exact within-group demeaning ``(M_D arr)_i = arr_i - mean_{j in g(i)} arr_j``."""
    is_1d = arr.ndim == 1
    a2 = arr[:, None] if is_1d else arr
    sums = np.zeros((n_g.size, a2.shape[1]), dtype=float)
    np.add.at(sums, g_inv, a2)
    means = sums / np.maximum(n_g[:, None], 1.0)
    out = a2 - means[g_inv]
    return out[:, 0] if is_1d else out


def _group_demean_weighted(
    arr: np.ndarray, g_inv_s: np.ndarray, weights: np.ndarray, n_groups: int
) -> np.ndarray:
    """Weighted within-group demeaning on sampled units (used for gold-only FE baseline)."""
    is_1d = arr.ndim == 1
    a2 = arr[:, None] if is_1d else arr
    w_sums = np.zeros(n_groups, dtype=float)
    np.add.at(w_sums, g_inv_s, weights)
    wa_sums = np.zeros((n_groups, a2.shape[1]), dtype=float)
    np.add.at(wa_sums, g_inv_s, a2 * weights[:, None])
    means = np.where(w_sums[:, None] > 0.0, wa_sums / np.maximum(w_sums[:, None], 1e-15), 0.0)
    out = a2 - means[g_inv_s]
    return out[:, 0] if is_1d else out


def _pairwise_inv_pi_matrix(
    pos_g: np.ndarray,
    idx: np.ndarray,
    pi_s: np.ndarray,
    *,
    pop_n: int,
    n: int,
    uniform_pi: bool,
    strata_arr: Optional[np.ndarray],
    stratum_n_pop: Optional[Dict[Any, int]],
    stratum_n: Optional[Dict[Any, int]],
) -> np.ndarray:
    """Build ``m x m`` matrix ``W`` with ``W[a, b] = 1 / pi_{ab}`` for ``a != b``, ``0`` on diagonal."""
    m = pos_g.size
    w_mat = np.zeros((m, m), dtype=float)
    if m < 2:
        return w_mat
    if strata_arr is not None and stratum_n_pop is not None and stratum_n is not None:
        st_g = strata_arr[idx[pos_g]]
        pi_g = pi_s[pos_g]
        for a in range(m):
            sa = st_g[a]
            for b in range(a + 1, m):
                sb = st_g[b]
                if sa == sb:
                    nh_pop = stratum_n_pop[sa]
                    nh = stratum_n[sa]
                    if nh >= 2 and nh_pop >= 2:
                        pi_ab = (nh * (nh - 1.0)) / (nh_pop * (nh_pop - 1.0))
                    else:
                        pi_ab = pi_g[a] * pi_g[b]
                else:
                    pi_ab = pi_g[a] * pi_g[b]
                inv_ab = 1.0 / max(pi_ab, 1e-15)
                w_mat[a, b] = inv_ab
                w_mat[b, a] = inv_ab
    elif uniform_pi:
        pi_ij = (n * (n - 1.0)) / (pop_n * (pop_n - 1.0))
        w_mat.fill(1.0 / max(pi_ij, 1e-15))
        np.fill_diagonal(w_mat, 0.0)
    else:
        pi_g = pi_s[pos_g]
        w_mat = 1.0 / np.maximum(np.outer(pi_g, pi_g), 1e-15)
        np.fill_diagonal(w_mat, 0.0)
    return w_mat


def _dsl_ols_fwl(
    x_hat_raw: np.ndarray,
    y_hat: np.ndarray,
    y_gold: np.ndarray,
    x_gold_raw: np.ndarray,
    idx: np.ndarray,
    pi: np.ndarray,
    uniform_pi: bool,
    fe_groups: Sequence[Any],
    *,
    x_has_error: bool,
    y_has_error: bool,
    case: str,
    names: Tuple[str, ...],
    alpha: float,
    fpc: bool,
    strata_all: Optional[Sequence[Any]],
    non_psd_fallback: str,
) -> DSLOlsResult:
    """Exact Frisch--Waugh--Lovell (FWL) fixed-effect DSL OLS (Case A, Case B, or Both)."""
    pop_n, k = x_hat_raw.shape
    n = int(idx.size)
    if n <= k:
        raise ValueError(f"Gold sample size n={n} must exceed number of slope parameters k={k}.")

    fe_arr = np.asarray(fe_groups)
    if fe_arr.shape != (pop_n,):
        raise ValueError(f"fe_groups must have length N={pop_n}, got shape {fe_arr.shape}.")
    if any(
        (g is None) or (isinstance(g, (float, np.floating)) and math.isnan(float(g)))
        for g in fe_arr.tolist()
    ):
        raise ValueError("fe_groups must not contain missing values.")

    uniq_g, g_inv = np.unique(fe_arr, return_inverse=True)
    g_cnt = int(uniq_g.size)
    n_g = np.bincount(g_inv)
    g_s = g_inv[idx]

    pi_s = pi[idx]
    inv_pi_s = 1.0 / pi_s

    xh_dot = _group_demean(x_hat_raw, g_inv, n_g)
    yh_dot = _group_demean(y_hat, g_inv, n_g)
    xh_dot_s = xh_dot[idx]
    yh_dot_s = yh_dot[idx]

    naive_coef, naive_se_raw, _ = _ols_fit_hc1(xh_dot, yh_dot, fpc_factor=1.0)
    naive_df_corr = math.sqrt(max(1.0, float(pop_n - k)) / max(1.0, float(pop_n - g_cnt - k)))
    naive_se = naive_se_raw * naive_df_corr

    w_gold = np.ones(n, dtype=float) if uniform_pi else (inv_pi_s / np.sum(inv_pi_s) * n)
    xg_fe_s = _group_demean_weighted(x_gold_raw, g_s, w_gold, g_cnt)
    yg_fe_s = _group_demean_weighted(y_gold, g_s, w_gold, g_cnt)
    n_groups_sampled = int(np.unique(g_s).size)
    fpc_scalar = max(0.0, 1.0 - n / float(pop_n)) if (fpc and uniform_pi) else 1.0

    gram_gold_fe = ((xg_fe_s.T * w_gold) @ xg_fe_s) / float(n)
    gram_gold_fe = 0.5 * (gram_gold_fe + gram_gold_fe.T)
    b_gold_fe = ((xg_fe_s.T * w_gold) @ yg_fe_s) / float(n)
    try:
        gold_coef = np.linalg.solve(gram_gold_fe, b_gold_fe)
        gg_inv = np.linalg.inv(gram_gold_fe)
    except np.linalg.LinAlgError:
        gold_coef = np.linalg.lstsq(
            xg_fe_s * np.sqrt(w_gold)[:, None], yg_fe_s * np.sqrt(w_gold), rcond=None
        )[0]
        gg_inv = np.linalg.pinv(gram_gold_fe)
    g_resid = yg_fe_s - xg_fe_s @ gold_coef
    g_df_denom = float(max(1, n - n_groups_sampled - k))
    if uniform_pi:
        g_scores = xg_fe_s * g_resid[:, None]
        g_meat = ((g_scores.T @ g_scores) / g_df_denom) / float(n)
        g_cov = (fpc_scalar if fpc else 1.0) * (gg_inv @ g_meat @ gg_inv)
    else:
        scale_w = np.sqrt(np.maximum(1.0 - pi_s, 0.0)) if fpc else np.ones(n, dtype=float)
        g_scores = xg_fe_s * (g_resid * scale_w * inv_pi_s)[:, None]
        g_meat = (g_scores.T @ g_scores) / float(pop_n * pop_n) * (float(n) / g_df_denom)
        gram_gold_ipw_fe = ((xg_fe_s.T * inv_pi_s) @ xg_fe_s) / float(pop_n)
        gram_gold_ipw_fe_inv = np.linalg.pinv(0.5 * (gram_gold_ipw_fe + gram_gold_ipw_fe.T))
        g_cov = gram_gold_ipw_fe_inv @ g_meat @ gram_gold_ipw_fe_inv
    gold_se = np.sqrt(np.maximum(np.diag(g_cov), 0.0))

    strata_arr: Optional[np.ndarray] = None
    stratum_n_pop: Optional[Dict[Any, int]] = None
    stratum_n: Optional[Dict[Any, int]] = None
    if strata_all is not None:
        strata_arr = np.asarray(strata_all)
        if strata_arr.shape != (pop_n,):
            raise ValueError("strata_all must have length N.")
        sampled_st = strata_arr[idx]
        stratum_n_pop = {}
        stratum_n = {}
        for h in dict.fromkeys(strata_arr.tolist()):
            stratum_n_pop[h] = int(np.sum(strata_arr == h))
            nh = int(np.sum(sampled_st == h))
            if nh == 0:
                raise ValueError(f"Stratum {h!r} has 0 sampled units.")
            stratum_n[h] = nh

    e_s = x_gold_raw - x_hat_raw[idx]
    r_s = y_gold - y_hat[idx]

    gram_hat_fwl = (xh_dot.T @ xh_dot) / float(pop_n)
    b_hat_fwl = (xh_dot.T @ yh_dot) / float(pop_n)

    group_pos_map: Dict[int, np.ndarray] = {}
    group_w_map: Dict[int, np.ndarray] = {}

    if not x_has_error:
        gram_tilde = 0.5 * (gram_hat_fwl + gram_hat_fwl.T)
        b_tilde = b_hat_fwl + ((xh_dot_s * inv_pi_s[:, None]).T @ r_s) / float(pop_n)
    else:
        m_xe = ((xh_dot_s.T * inv_pi_s) @ e_s) / float(pop_n)
        t2_mat = m_xe + m_xe.T
        t3_xx = np.zeros((k, k), dtype=float)
        t3_xy = np.zeros(k, dtype=float)

        for g in range(g_cnt):
            pos_g = np.where(g_s == g)[0]
            if pos_g.size == 0:
                continue
            group_pos_map[g] = pos_g
            ng = float(n_g[g])
            eg = e_s[pos_g]
            inv_pi_g = inv_pi_s[pos_g]
            w_g = _pairwise_inv_pi_matrix(
                pos_g,
                idx,
                pi_s,
                pop_n=pop_n,
                n=n,
                uniform_pi=uniform_pi,
                strata_arr=strata_arr,
                stratum_n_pop=stratum_n_pop,
                stratum_n=stratum_n,
            )
            group_w_map[g] = w_g

            diag_xx = (eg.T * inv_pi_g) @ eg
            off_xx = eg.T @ (w_g @ eg)
            t3_xx += (((ng - 1.0) / ng) * diag_xx - (1.0 / ng) * off_xx) / float(pop_n)

            if y_has_error:
                rg = r_s[pos_g]
                diag_xy = (eg * inv_pi_g[:, None]).T @ rg
                off_xy = eg.T @ (w_g @ rg)
                t3_xy += (((ng - 1.0) / ng) * diag_xy - (1.0 / ng) * off_xy) / float(pop_n)

        gram_tilde = gram_hat_fwl + t2_mat + t3_xx
        gram_tilde = 0.5 * (gram_tilde + gram_tilde.T)

        b_tilde = (
            b_hat_fwl
            + ((e_s * inv_pi_s[:, None]).T @ yh_dot_s) / float(pop_n)
            + (((xh_dot_s * inv_pi_s[:, None]).T @ r_s) / float(pop_n) if y_has_error else 0.0)
            + t3_xy
        )

    eigvals, eigvecs = np.linalg.eigh(gram_tilde)
    gram_min_eig = float(eigvals[0])
    max_abs_eig = float(max(1.0, np.max(np.abs(eigvals))))
    pd_tol = 1e-8 * max_abs_eig
    gram_is_pd = gram_min_eig > pd_tol

    gram_gold_ipw = ((xg_fe_s.T * inv_pi_s) @ xg_fe_s) / float(pop_n)
    gram_gold_ipw = 0.5 * (gram_gold_ipw + gram_gold_ipw.T)
    b_gold_ipw = ((xg_fe_s * inv_pi_s[:, None]).T @ yg_fe_s) / float(pop_n)
    g_gold_min_eig = float(np.linalg.eigvalsh(gram_gold_ipw)[0])

    fallback_used = False
    warning_msg: Optional[str] = None
    tau_used = 1.0

    need_fallback = (not gram_is_pd) or (
        x_has_error and g_gold_min_eig > pd_tol and gram_min_eig < 0.05 * g_gold_min_eig
    )

    if not need_fallback:
        gram_solve = gram_tilde
        coef = np.linalg.solve(gram_solve, b_tilde)
        gram_inv = np.linalg.inv(gram_solve)
    else:
        fallback_used = True
        warning_msg = (
            f"FWL debiased Gram matrix G_tilde is not positive definite or near-singular "
            f"(min_eig={gram_min_eig:.3e}, gold_min_eig={g_gold_min_eig:.3e}); "
            f"applied fallback='{non_psd_fallback}'."
        )
        warnings.warn(warning_msg, RuntimeWarning, stacklevel=2)
        if non_psd_fallback == "gold_ols":
            tau_used = 0.0
            coef = gold_coef.copy()
            gram_inv = np.linalg.pinv(gram_gold_ipw)
        elif non_psd_fallback == "shrink_to_gold":
            target_min_eig = max(pd_tol, 0.25 * max(g_gold_min_eig, pd_tol))
            lo_t, hi_t = 0.0, 1.0
            for _ in range(30):
                mid_t = 0.5 * (lo_t + hi_t)
                gram_mid = (1.0 - mid_t) * gram_gold_ipw + mid_t * gram_tilde
                if float(np.linalg.eigvalsh(gram_mid)[0]) >= target_min_eig:
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            tau_used = lo_t
            gram_solve = (1.0 - tau_used) * gram_gold_ipw + tau_used * gram_tilde
            gram_solve = 0.5 * (gram_solve + gram_solve.T)
            b_solve = (1.0 - tau_used) * b_gold_ipw + tau_used * b_tilde
            try:
                coef = np.linalg.solve(gram_solve, b_solve)
                gram_inv = np.linalg.inv(gram_solve)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(gram_solve, b_solve, rcond=None)[0]
                gram_inv = np.linalg.pinv(gram_solve)
        else:
            g_hat_eigs = np.linalg.eigvalsh(0.5 * (gram_hat_fwl + gram_hat_fwl.T))
            floor = max(pd_tol, 0.05 * float(max(g_hat_eigs[0], pd_tol)))
            clipped_eigs = np.maximum(eigvals, floor)
            gram_solve = (eigvecs * clipped_eigs[None, :]) @ eigvecs.T
            gram_solve = 0.5 * (gram_solve + gram_solve.T)
            coef = np.linalg.solve(gram_solve, b_tilde)
            gram_inv = (eigvecs * (1.0 / clipped_eigs)[None, :]) @ eigvecs.T

    psi_hat_all = xh_dot * (yh_dot - xh_dot @ coef)[:, None]
    if not x_has_error:
        d_s = xh_dot_s * r_s[:, None]
    elif tau_used == 0.0:
        d_s = xg_fe_s * (yg_fe_s - xg_fe_s @ coef)[:, None]
    else:
        e_dot_beta = e_s @ coef
        xh_dot_beta = xh_dot_s @ coef
        d_full = (
            e_s * (yh_dot_s - xh_dot_beta)[:, None]
            + xh_dot_s * (r_s - e_dot_beta)[:, None]
        )
        for g, pos_g in group_pos_map.items():
            ng = float(n_g[g])
            eg = e_s[pos_g]
            eb_g = e_dot_beta[pos_g]
            pi_g = pi_s[pos_g]
            w_g = group_w_map[g]

            s_loo_e = (w_g @ eg) * pi_g[:, None]
            s_loo_eb = s_loo_e @ coef

            t3_xx_inf = (
                ((ng - 1.0) / ng) * (eg * eb_g[:, None])
                - (1.0 / ng) * (eg * s_loo_eb[:, None] + s_loo_e * eb_g[:, None])
            )
            d_full[pos_g] -= t3_xx_inf

            if y_has_error:
                rg = r_s[pos_g]
                s_loo_r = (w_g @ rg) * pi_g
                t3_xy_inf = (
                    ((ng - 1.0) / ng) * (eg * rg[:, None])
                    - (1.0 / ng) * (eg * s_loo_r[:, None] + s_loo_e * rg[:, None])
                )
                d_full[pos_g] += t3_xy_inf

        if tau_used < 1.0:
            psi_gold_fe_s = xg_fe_s * (yg_fe_s - xg_fe_s @ coef)[:, None]
            d_s = (1.0 - tau_used) * psi_gold_fe_s + tau_used * d_full
        else:
            d_s = d_full

    if strata_arr is not None and stratum_n_pop is not None and stratum_n is not None:
        sampled_st = strata_arr[idx]
        meat_fp = np.zeros((k, k), dtype=float)
        for h, nh_pop in stratum_n_pop.items():
            in_h = np.where(sampled_st == h)[0]
            nh = int(in_h.size)
            wh = nh_pop / float(pop_n)
            fpc_h = max(0.0, 1.0 - nh / float(nh_pop))
            if nh >= 2:
                d_h = d_s[in_h]
                d_h_c = d_h - np.mean(d_h, axis=0, keepdims=True)
                s_h = (d_h_c.T @ d_h_c) / float(nh - 1)
                meat_fp += (wh ** 2) * fpc_h * (s_h / float(nh))
    elif uniform_pi:
        fpc_exact = max(0.0, 1.0 - n / float(pop_n))
        d_c = d_s - np.mean(d_s, axis=0, keepdims=True)
        denom_df = float(max(1, n - 1)) if not x_has_error else float(max(1, n - k))
        s_d = (d_c.T @ d_c) / denom_df
        meat_fp = fpc_exact * (s_d / float(n))
    else:
        w_var = np.maximum(1.0 - pi_s, 0.0) * (inv_pi_s ** 2)
        meat_fp = ((d_s.T * w_var) @ d_s) / float(pop_n * pop_n)

    cov_fp = gram_inv @ meat_fp @ gram_inv
    cov_fp = 0.5 * (cov_fp + cov_fp.T)
    se_fp = np.sqrt(np.maximum(np.diag(cov_fp), 0.0))

    psi_tilde = tau_used * psi_hat_all.copy()
    psi_tilde[idx] += d_s * inv_pi_s[:, None]
    meat_super = (psi_tilde.T @ psi_tilde) / float(pop_n * pop_n)
    cov_super = gram_inv @ meat_super @ gram_inv
    cov_super = 0.5 * (cov_super + cov_super.T)
    se_super = np.sqrt(np.maximum(np.diag(cov_super), 0.0))

    cov_active = cov_fp if fpc else cov_super
    se_active = se_fp if fpc else se_super

    df = max(1, n - k)
    z_crit = float(norm_ppf(1.0 - alpha / 2.0))
    t_crit = float(t_ppf(1.0 - alpha / 2.0, df=df))

    ci_normal = np.column_stack([coef - z_crit * se_active, coef + z_crit * se_active])
    ci_t = np.column_stack([coef - t_crit * se_active, coef + t_crit * se_active])
    gold_df = max(1, n - n_groups_sampled - k)
    t_crit_gold = float(t_ppf(1.0 - alpha / 2.0, df=gold_df))
    gold_ci_normal = np.column_stack([gold_coef - z_crit * gold_se, gold_coef + z_crit * gold_se])
    gold_ci_t = np.column_stack([gold_coef - t_crit_gold * gold_se, gold_coef + t_crit_gold * gold_se])

    with np.errstate(divide="ignore", invalid="ignore"):
        var_ratio = np.where(gold_se > 0.0, (se_active ** 2) / (gold_se ** 2), np.nan)
        label_savings = 1.0 - var_ratio

    return DSLOlsResult(
        coef=coef,
        se=se_active,
        cov=cov_active,
        ci_normal=ci_normal,
        ci_t=ci_t,
        se_finite_pop=se_fp,
        se_superpop=se_super,
        gold_only_coef=gold_coef,
        gold_only_se=gold_se,
        gold_only_ci_normal=gold_ci_normal,
        gold_only_ci_t=gold_ci_t,
        naive_plugin_coef=naive_coef,
        naive_plugin_se=naive_se,
        variance_ratio=var_ratio,
        label_savings=label_savings,
        feature_names=names,
        case=case,
        fpc_applied=bool(fpc),
        gram_is_pd=gram_is_pd,
        gram_min_eig=gram_min_eig,
        fallback_used=fallback_used,
        warning_message=warning_msg,
        n=n,
        N=pop_n,
        p=k,
        df=df,
        alpha=float(alpha),
        n_fe_groups=g_cnt,
    )


def dsl_ols_regression(
    X_all: Sequence[Any],
    y_all_hat: Sequence[float],
    y_gold_sampled: Optional[Sequence[float]],
    sampled_idx: Sequence[int],
    X_gold_sampled: Optional[Sequence[Any]] = None,
    pi_all: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
    *,
    add_intercept: bool = True,
    fpc: bool = True,
    strata_all: Optional[Sequence[Any]] = None,
    fe_groups: Optional[Sequence[Any]] = None,
    feature_names: Optional[Sequence[str]] = None,
    non_psd_fallback: str = "shrink_to_gold",
) -> DSLOlsResult:
    """Debiased moment-equation OLS (Egami et al. 2023, 2026) with optional FWL FE."""
    x_hat_raw = _as_2d_design(X_all, "X_all")
    y_hat = np.asarray(y_all_hat, dtype=float)
    idx = np.asarray(sampled_idx, dtype=int)

    pop_n = int(y_hat.size)
    if x_hat_raw.shape[0] != pop_n:
        raise ValueError(
            f"X_all has {x_hat_raw.shape[0]} rows, expected N={pop_n} to match y_all_hat."
        )
    if y_hat.ndim != 1 or not np.all(np.isfinite(y_hat)):
        raise ValueError("y_all_hat must be a 1D sequence of finite values.")
    if idx.ndim != 1 or idx.size < 2 or idx.size > pop_n:
        raise ValueError(f"sampled_idx must be 1D with 2 <= n <= N={pop_n}.")
    if np.any(idx < 0) or np.any(idx >= pop_n) or np.unique(idx).size != idx.size:
        raise ValueError("sampled_idx must contain unique indices in [0, N-1].")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
    if non_psd_fallback not in {"shrink_to_gold", "gold_ols", "eigen_clip"}:
        raise ValueError(
            "non_psd_fallback must be 'shrink_to_gold', 'gold_ols', or 'eigen_clip', "
            f"got {non_psd_fallback!r}."
        )

    n = int(idx.size)
    if y_gold_sampled is None:
        if X_gold_sampled is None:
            raise ValueError(
                "At least one of y_gold_sampled or X_gold_sampled must be provided."
            )
        y_gold = y_hat[idx].copy()
        y_has_error = False
    else:
        y_gold = np.asarray(y_gold_sampled, dtype=float)
        if y_gold.ndim != 1 or y_gold.size != n or not np.all(np.isfinite(y_gold)):
            raise ValueError("y_gold_sampled must be 1D of length n with finite values.")
        y_has_error = bool(np.any(np.abs(y_gold - y_hat[idx]) > 0.0))

    if X_gold_sampled is None:
        x_gold_raw = x_hat_raw[idx].copy()
        x_has_error = False
    else:
        x_gold_raw = _as_2d_design(X_gold_sampled, "X_gold_sampled")
        if x_gold_raw.shape != (n, x_hat_raw.shape[1]):
            raise ValueError(
                f"X_gold_sampled shape {x_gold_raw.shape} does not match "
                f"(n={n}, k={x_hat_raw.shape[1]})."
            )
        x_has_error = True

    if x_has_error and y_has_error:
        case = "both"
    elif x_has_error:
        case = "covariate"
    else:
        case = "outcome"

    k_raw = x_hat_raw.shape[1]

    if pi_all is None:
        pi = np.full(pop_n, n / float(pop_n), dtype=float)
        uniform_pi = True
    else:
        pi = np.asarray(pi_all, dtype=float)
        if pi.shape != (pop_n,) or not np.all(np.isfinite(pi)) or np.any(pi <= 0.0) or np.any(pi > 1.0):
            raise ValueError("pi_all must be a length-N finite array with values in (0, 1].")
        uniform_pi = bool(np.allclose(pi, pi[0]))

    if fe_groups is not None:
        if feature_names is None:
            fe_names = tuple(f"x{j}" for j in range(k_raw))
        else:
            if len(feature_names) != k_raw:
                raise ValueError(
                    f"feature_names length {len(feature_names)} != X columns {k_raw}."
                )
            fe_names = tuple(str(nm) for nm in feature_names)
        return _dsl_ols_fwl(
            x_hat_raw=x_hat_raw,
            y_hat=y_hat,
            y_gold=y_gold,
            x_gold_raw=x_gold_raw,
            idx=idx,
            pi=pi,
            uniform_pi=uniform_pi,
            fe_groups=fe_groups,
            x_has_error=x_has_error,
            y_has_error=y_has_error,
            case=case,
            names=fe_names,
            alpha=alpha,
            fpc=fpc,
            strata_all=strata_all,
            non_psd_fallback=non_psd_fallback,
        )

    if add_intercept:
        x_hat = np.column_stack([np.ones(pop_n, dtype=float), x_hat_raw])
        x_gold = np.column_stack([np.ones(n, dtype=float), x_gold_raw])
        if feature_names is None:
            names = tuple(["intercept"] + [f"x{j}" for j in range(k_raw)])
        else:
            if len(feature_names) != k_raw:
                raise ValueError(
                    f"feature_names length {len(feature_names)} != raw X columns {k_raw}."
                )
            names = tuple(["intercept"] + [str(nm) for nm in feature_names])
    else:
        x_hat = x_hat_raw.copy()
        x_gold = x_gold_raw.copy()
        if feature_names is None:
            names = tuple(f"x{j}" for j in range(k_raw))
        else:
            if len(feature_names) != k_raw:
                raise ValueError(
                    f"feature_names length {len(feature_names)} != X columns {k_raw}."
                )
            names = tuple(str(nm) for nm in feature_names)

    p = int(x_hat.shape[1])
    if n <= p:
        raise ValueError(
            f"Gold sample size n={n} must exceed number of regression parameters p={p}."
        )

    pi_s = pi[idx]
    inv_pi_s = 1.0 / pi_s
    x_hat_s = x_hat[idx]
    y_hat_s = y_hat[idx]

    naive_coef, naive_se, _ = _ols_fit_hc1(x_hat, y_hat, fpc_factor=1.0)
    fpc_scalar = max(0.0, 1.0 - n / float(pop_n)) if (fpc and uniform_pi) else 1.0
    if uniform_pi:
        gold_coef, gold_se, _ = _ols_fit_hc1(
            x_gold, y_gold, fpc_factor=fpc_scalar if fpc else 1.0
        )
    else:
        w = inv_pi_s / np.sum(inv_pi_s) * n
        gw = (x_gold.T * w) @ x_gold / float(n)
        bw = (x_gold.T * w) @ y_gold / float(n)
        try:
            gold_coef = np.linalg.solve(gw, bw)
            gw_inv = np.linalg.inv(gw)
        except np.linalg.LinAlgError:
            gold_coef = np.linalg.lstsq(
                x_gold * np.sqrt(w)[:, None], y_gold * np.sqrt(w), rcond=None
            )[0]
            gw_inv = np.linalg.pinv(gw)
        g_res = y_gold - x_gold @ gold_coef
        if fpc:
            sc = np.sqrt(np.maximum(1.0 - pi_s, 0.0)) * inv_pi_s
            g_scores = x_gold * (g_res * sc)[:, None]
        else:
            g_scores = x_gold * (g_res * inv_pi_s)[:, None]
        g_meat = (g_scores.T @ g_scores) / float(pop_n * pop_n)
        g_cov = gw_inv @ g_meat @ gw_inv
        gold_se = np.sqrt(np.maximum(np.diag(g_cov), 0.0))

    gram_hat = (x_hat.T @ x_hat) / float(pop_n)
    b_hat = (x_hat.T @ y_hat) / float(pop_n)

    if not x_has_error:
        gram_tilde = 0.5 * (gram_hat + gram_hat.T)
        diff_y = (y_gold - y_hat_s) * inv_pi_s
        b_tilde = b_hat + (x_hat_s.T @ diff_y) / float(pop_n)
    else:
        gram_diff = (
            (x_gold.T * inv_pi_s) @ x_gold - (x_hat_s.T * inv_pi_s) @ x_hat_s
        ) / float(pop_n)
        gram_tilde = gram_hat + gram_diff
        gram_tilde = 0.5 * (gram_tilde + gram_tilde.T)

        xy_diff = (x_gold * y_gold[:, None] - x_hat_s * y_hat_s[:, None]) * inv_pi_s[:, None]
        b_tilde = b_hat + np.sum(xy_diff, axis=0) / float(pop_n)

    eigvals, eigvecs = np.linalg.eigh(gram_tilde)
    gram_min_eig = float(eigvals[0])
    max_abs_eig = float(max(1.0, np.max(np.abs(eigvals))))
    pd_tol = 1e-8 * max_abs_eig
    gram_is_pd = gram_min_eig > pd_tol

    fallback_used = False
    warning_msg: Optional[str] = None
    tau_used = 1.0

    gram_gold_ipw = ((x_gold.T * inv_pi_s) @ x_gold) / float(pop_n)
    gram_gold_ipw = 0.5 * (gram_gold_ipw + gram_gold_ipw.T)
    b_gold_ipw = np.sum((x_gold * y_gold[:, None]) * inv_pi_s[:, None], axis=0) / float(pop_n)
    g_gold_min_eig = float(np.linalg.eigvalsh(gram_gold_ipw)[0])

    need_fallback = (not gram_is_pd) or (
        x_has_error and g_gold_min_eig > pd_tol and gram_min_eig < 0.05 * g_gold_min_eig
    )

    if not need_fallback:
        gram_solve = gram_tilde
        coef = np.linalg.solve(gram_solve, b_tilde)
        gram_inv = np.linalg.inv(gram_solve)
    else:
        fallback_used = True
        warning_msg = (
            f"Debiased Gram matrix G_tilde is not positive definite or near-singular "
            f"(min_eig={gram_min_eig:.3e}, gold_min_eig={g_gold_min_eig:.3e}); "
            f"applied fallback='{non_psd_fallback}'."
        )
        warnings.warn(warning_msg, RuntimeWarning, stacklevel=2)
        if non_psd_fallback == "gold_ols":
            tau_used = 0.0
            coef = gold_coef.copy()
            gram_inv = np.linalg.pinv(gram_gold_ipw)
        elif non_psd_fallback == "shrink_to_gold":
            target_min_eig = max(pd_tol, 0.25 * max(g_gold_min_eig, pd_tol))
            lo_t, hi_t = 0.0, 1.0
            for _ in range(30):
                mid_t = 0.5 * (lo_t + hi_t)
                gram_mid = (1.0 - mid_t) * gram_gold_ipw + mid_t * gram_tilde
                if float(np.linalg.eigvalsh(gram_mid)[0]) >= target_min_eig:
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            tau_used = lo_t
            gram_solve = (1.0 - tau_used) * gram_gold_ipw + tau_used * gram_tilde
            gram_solve = 0.5 * (gram_solve + gram_solve.T)
            b_solve = (1.0 - tau_used) * b_gold_ipw + tau_used * b_tilde
            try:
                coef = np.linalg.solve(gram_solve, b_solve)
                gram_inv = np.linalg.inv(gram_solve)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(gram_solve, b_solve, rcond=None)[0]
                gram_inv = np.linalg.pinv(gram_solve)
        else:
            g_hat_eigs = np.linalg.eigvalsh(0.5 * (gram_hat + gram_hat.T))
            floor = max(pd_tol, 0.05 * float(max(g_hat_eigs[0], pd_tol)))
            clipped_eigs = np.maximum(eigvals, floor)
            gram_solve = (eigvecs * clipped_eigs[None, :]) @ eigvecs.T
            gram_solve = 0.5 * (gram_solve + gram_solve.T)
            coef = np.linalg.solve(gram_solve, b_tilde)
            gram_inv = (eigvecs * (1.0 / clipped_eigs)[None, :]) @ eigvecs.T

    psi_hat_all = x_hat * (y_hat - x_hat @ coef)[:, None]
    psi_hat_s = psi_hat_all[idx]
    psi_gold_s = x_gold * (y_gold - x_gold @ coef)[:, None]
    d_s = psi_gold_s - tau_used * psi_hat_s

    if strata_all is not None:
        strata = np.asarray(strata_all)
        if strata.shape != (pop_n,):
            raise ValueError("strata_all must have length N.")
        sampled_strata = strata[idx]
        meat_fp = np.zeros((p, p), dtype=float)
        for h in dict.fromkeys(strata.tolist()):
            n_h_pop = int(np.sum(strata == h))
            in_h = np.where(sampled_strata == h)[0]
            n_h = int(in_h.size)
            if n_h == 0:
                raise ValueError(f"Stratum {h!r} has 0 sampled units.")
            w_h = n_h_pop / float(pop_n)
            fpc_h = max(0.0, 1.0 - n_h / float(n_h_pop))
            if n_h >= 2:
                d_h = d_s[in_h]
                d_h_c = d_h - np.mean(d_h, axis=0, keepdims=True)
                s_h = (d_h_c.T @ d_h_c) / float(n_h - 1)
                meat_fp += (w_h ** 2) * fpc_h * (s_h / float(n_h))
    elif uniform_pi:
        fpc_exact = max(0.0, 1.0 - n / float(pop_n))
        d_c = d_s - np.mean(d_s, axis=0, keepdims=True)
        denom_df = float(n - 1) if not x_has_error else float(max(1, n - p))
        s_d = (d_c.T @ d_c) / denom_df
        meat_fp = fpc_exact * (s_d / float(n))
    else:
        w_var = np.maximum(1.0 - pi_s, 0.0) * (inv_pi_s ** 2)
        meat_fp = ((d_s.T * w_var) @ d_s) / float(pop_n * pop_n)

    cov_fp = gram_inv @ meat_fp @ gram_inv
    cov_fp = 0.5 * (cov_fp + cov_fp.T)
    se_fp = np.sqrt(np.maximum(np.diag(cov_fp), 0.0))

    psi_tilde = tau_used * psi_hat_all.copy()
    psi_tilde[idx] += d_s * inv_pi_s[:, None]
    meat_super = (psi_tilde.T @ psi_tilde) / float(pop_n * pop_n)
    cov_super = gram_inv @ meat_super @ gram_inv
    cov_super = 0.5 * (cov_super + cov_super.T)
    se_super = np.sqrt(np.maximum(np.diag(cov_super), 0.0))

    cov_active = cov_fp if fpc else cov_super
    se_active = se_fp if fpc else se_super

    df = max(1, n - p)
    z_crit = float(norm_ppf(1.0 - alpha / 2.0))
    t_crit = float(t_ppf(1.0 - alpha / 2.0, df=df))

    ci_normal = np.column_stack([coef - z_crit * se_active, coef + z_crit * se_active])
    ci_t = np.column_stack([coef - t_crit * se_active, coef + t_crit * se_active])
    gold_ci_normal = np.column_stack([gold_coef - z_crit * gold_se, gold_coef + z_crit * gold_se])
    gold_ci_t = np.column_stack([gold_coef - t_crit * gold_se, gold_coef + t_crit * gold_se])

    with np.errstate(divide="ignore", invalid="ignore"):
        var_ratio = np.where(gold_se > 0.0, (se_active ** 2) / (gold_se ** 2), np.nan)
        label_savings = 1.0 - var_ratio

    return DSLOlsResult(
        coef=coef,
        se=se_active,
        cov=cov_active,
        ci_normal=ci_normal,
        ci_t=ci_t,
        se_finite_pop=se_fp,
        se_superpop=se_super,
        gold_only_coef=gold_coef,
        gold_only_se=gold_se,
        gold_only_ci_normal=gold_ci_normal,
        gold_only_ci_t=gold_ci_t,
        naive_plugin_coef=naive_coef,
        naive_plugin_se=naive_se,
        variance_ratio=var_ratio,
        label_savings=label_savings,
        feature_names=names,
        case=case,
        fpc_applied=bool(fpc),
        gram_is_pd=gram_is_pd,
        gram_min_eig=gram_min_eig,
        fallback_used=fallback_used,
        warning_message=warning_msg,
        n=n,
        N=pop_n,
        p=p,
        df=df,
        alpha=float(alpha),
    )


def gold_sample_size(
    S_e_sq: float,
    N: int,
    target_se: Optional[float] = None,
    target_me: Optional[float] = None,
    alpha: float = 0.05,
    *,
    S_y_sq: Optional[float] = None,
) -> GoldSampleSizeResult:
    """Finite-population SRSWOR gold sample-size and precision calculator."""
    if S_e_sq < 0.0:
        raise ValueError(f"S_e_sq must be non-negative, got {S_e_sq!r}.")
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)) or N < 2:
        raise ValueError(f"N must be an integer >= 2, got {N!r}.")
    if (target_se is None) == (target_me is None):
        raise ValueError("Specify exactly one of target_se or target_me.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    z_crit = float(norm_ppf(1.0 - alpha / 2.0))
    if target_se is not None:
        if target_se <= 0.0:
            raise ValueError(f"target_se must be positive, got {target_se!r}.")
        t_se = float(target_se)
        t_me = z_crit * t_se
    else:
        assert target_me is not None
        if target_me <= 0.0:
            raise ValueError(f"target_me must be positive, got {target_me!r}.")
        t_me = float(target_me)
        t_se = t_me / z_crit

    pop_n = int(N)

    def _solve_n_normal(var_pop: float) -> Tuple[int, int]:
        if var_pop <= 0.0:
            return 2, 2
        n0 = var_pop / (t_se ** 2)
        n_exact = n0 / (1.0 + n0 / float(pop_n))
        n_req = min(pop_n, max(2, int(math.ceil(n_exact))))
        return n_req, int(math.ceil(n0))

    n_req, n_inf = _solve_n_normal(float(S_e_sq))

    n_req_t = n_req
    if S_e_sq > 0.0:
        while n_req_t < pop_n:
            se_cur = math.sqrt(max(0.0, (1.0 - n_req_t / float(pop_n)) * S_e_sq / float(n_req_t)))
            me_cur = float(t_ppf(1.0 - alpha / 2.0, df=n_req_t - 1)) * se_cur
            if me_cur <= t_me + 1e-12:
                break
            n_req_t += 1

    realized_se = math.sqrt(max(0.0, (1.0 - n_req / float(pop_n)) * S_e_sq / float(n_req)))
    realized_me_norm = z_crit * realized_se
    realized_me_t = float(t_ppf(1.0 - alpha / 2.0, df=max(1, n_req - 1))) * realized_se

    if S_y_sq is not None:
        if S_y_sq < 0.0:
            raise ValueError(f"S_y_sq must be non-negative, got {S_y_sq!r}.")
        n_gold, _ = _solve_n_normal(float(S_y_sq))
        labels_saved: Optional[int] = int(n_gold - n_req)
        pct_saved: Optional[float] = (
            float(100.0 * (n_gold - n_req) / n_gold) if n_gold > 0 else 0.0
        )
    else:
        n_gold = None
        labels_saved = None
        pct_saved = None

    return GoldSampleSizeResult(
        n_required=n_req,
        n_required_t=n_req_t,
        n_infinite_pop=n_inf,
        N=pop_n,
        S_e_sq=float(S_e_sq),
        target_se=t_se,
        target_me=t_me,
        realized_se=realized_se,
        realized_me_normal=realized_me_norm,
        realized_me_t=realized_me_t,
        alpha=float(alpha),
        S_y_sq=float(S_y_sq) if S_y_sq is not None else None,
        n_gold_only=n_gold,
        labels_saved=labels_saved,
        pct_labels_saved=pct_saved,
    )


gold_sample_size_calculator = gold_sample_size


def dsl_ppipp_estimate(
    y_hat_all: Sequence[float],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    *,
    strata_all: Optional[Sequence[Any]] = None,
    alpha: float = 0.05,
    clip_lambda: bool = True,
    crossfit: bool = True,
    n_folds: int = 5,
    seed: Optional[int] = 0,
) -> Union[PowerTunedPPIResult, StratifiedDifferenceResult]:
    """Convenience entry point for design-based PPI++ or stratified DSL inference."""
    if strata_all is not None:
        return stratified_difference_estimate(
            y_hat_all,
            strata_all,
            y_gold_sampled,
            sampled_idx,
            alpha=alpha,
        )
    return power_tuned_ppi_srswor(
        y_hat_all,
        y_gold_sampled,
        sampled_idx,
        alpha=alpha,
        clip_lambda=clip_lambda,
        crossfit=crossfit,
        n_folds=n_folds,
        seed=seed,
    )


__all__ = [
    "DSLOlsResult",
    "DifferenceEstimateResult",
    "GoldSampleSizeResult",
    "PowerTunedPPIResult",
    "StratifiedDifferenceResult",
    "StratumAllocationResult",
    "allocate_disagreement_strata",
    "allocate_group_stratified_sample",
    "difference_estimate_srswor",
    "dsl_ols_regression",
    "dsl_ppipp_estimate",
    "gold_sample_size",
    "gold_sample_size_calculator",
    "power_tuned_ppi_srswor",
    "stratified_difference_estimate",
    "subgroup_contrast_srswor",
]
