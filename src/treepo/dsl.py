"""Design-based statistical inference (DSL / PPI++) over frozen C-Tree predictions.

Core-light, ``numpy``-only finite-population inference pairing frozen
compression-tree predictions with held-out probability samples of gold labels:

- :func:`difference_estimate_srswor`: generalized difference / DSL mean with
  exact SRSWOR variance, normal & ``t_{n-1}`` CIs, gold-only comparison, and
  residual variance ratio ``s_e^2 / s_Y^2``.
- :func:`subgroup_contrast_srswor`: design-unbiased subgroup contrast under SRSWOR.
- :func:`post_stratified_subgroup_contrast`: conditional post-stratified two-domain
  contrast ``mu_A - mu_B`` eliminating random domain-count noise, supporting plain
  DSL, plug-in / K-fold LTFO PPI++, and Welch--Satterthwaite ``t``-intervals.
- :func:`power_tuned_ppi_srswor`: PPI++ / GREG power-tuned difference mean with
  optional ``[0, 1]`` clipping and finite-population-exact K-fold cross-fitting.
- :func:`allocate_disagreement_strata` & :func:`stratified_difference_estimate`:
  disagreement-stratified sample allocation with ``pi_min`` floor and exact
  stratified SRSWOR difference inference with Satterthwaite ``t``-CI.
- :func:`allocate_group_stratified_sample`: proportional group-stratified SRSWOR
  allocation with per-group minimums for fixed-effect regressions.
- :func:`dsl_ols_regression`: debiased moment-equation OLS for compressed text
  as outcome (Case A), covariate (Case B), or both, with optional power tuning
  (``lambda_weight``), exact Frisch--Waugh--Lovell fixed-effect projection
  (``fe_groups``), cluster-robust standard errors (``clusters``), and
  finite-population / superpopulation sandwich standard errors.
- :func:`dsl_iv_2sls`: debiased just-identified and over-identified 2SLS/IV
  moment estimation for compressed outcomes, compressed endogenous regressors,
  or both using exact external instruments ``Z_inst``, with finite-population,
  superpopulation, stratified, and cluster-robust sandwich standard errors.
- :func:`gold_sample_size` (and alias :func:`gold_sample_size_calculator`):
  finite-population SRSWOR gold sample-size and precision calculator with
  optional noisy-gold reliability ceiling (``sigma_gold_sq`` / ``reliability``).
- :func:`dsl_ppipp_estimate`: unified convenience entry point for PPI++ or
  stratified DSL estimation.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
class PostStratifiedContrastResult:
    """Result of conditional post-stratified two-domain contrast ``mu_A - mu_B``."""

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
    plain_dsl_estimate: float
    plain_dsl_variance: float
    plain_dsl_se: float
    plain_dsl_ci_normal: Tuple[float, float]
    plain_dsl_ci_t: Tuple[float, float]
    naive_plugin_estimate: float
    lambda_a: float
    lambda_b: float
    variance_ratio: float
    label_savings: float
    n_a: int
    n_b: int
    N_a: int
    N_b: int
    n: int
    N: int
    power_tuned: bool
    crossfit: bool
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
    power_tuned: bool = False
    crossfit: bool = False
    clipped: bool = True
    lambda_by_stratum: Optional[Dict[Any, float]] = None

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
    n_clusters: int = 0
    lambda_weight: float = 1.0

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
            "n_clusters": self.n_clusters,
            "lambda_weight": self.lambda_weight,
        }


@dataclass(frozen=True)
class DSLIvResult:
    """Result of debiased moment-equation 2SLS/IV estimation."""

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
    n: int
    N: int
    p: int
    n_instruments: int
    overidentified: bool
    df: int
    alpha: float
    n_clusters: int = 0
    lambda_weight: float = 1.0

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
            "n": self.n,
            "N": self.N,
            "p": self.p,
            "n_instruments": self.n_instruments,
            "overidentified": self.overidentified,
            "df": self.df,
            "alpha": self.alpha,
            "n_clusters": self.n_clusters,
            "lambda_weight": self.lambda_weight,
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
    sigma_gold_sq: float = 0.0
    reliability: Optional[float] = None
    max_achievable_savings: Optional[float] = None
    latent_variance_floor: float = 0.0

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


def post_stratified_subgroup_contrast(
    y_hat_all: Sequence[float],
    group_a_mask: Sequence[bool],
    group_b_mask: Sequence[bool],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    *,
    alpha: float = 0.05,
    power_tune: bool = True,
    crossfit: bool = True,
    clip_lambda: Union[bool, Optional[Tuple[float, float]]] = True,
    n_folds: int = 5,
    seed: Optional[int] = 0,
) -> PostStratifiedContrastResult:
    """Conditional post-stratified two-domain contrast ``mu_A - mu_B`` under SRSWOR.

    Conditioning on realized domain sample sizes ``(n_A, n_B)`` with ``n_A, n_B >= 2``,
    ``S ∩ A`` and ``S ∩ B`` are independent SRSWOR draws from disjoint domains ``A``
    and ``B``. Evaluating domain estimators independently inside ``A`` and ``B``
    eliminates random group-count noise from un-normalized Horvitz-Thompson differences.
    When ``crossfit=True`` and ``2 <= n_g < 4``, falls back inside domain ``g`` to the
    exact-unbiased ``lambda_g = 0`` domain sample mean.
    """
    y_hat, y_gold, idx = _validate_srswor_inputs(
        y_hat_all, y_gold_sampled, sampled_idx, alpha
    )
    mask_a = np.asarray(group_a_mask, dtype=bool)
    mask_b = np.asarray(group_b_mask, dtype=bool)
    pop_n = int(y_hat.size)
    if mask_a.shape != (pop_n,) or mask_b.shape != (pop_n,):
        raise ValueError("group_a_mask and group_b_mask must match length of y_hat_all.")
    if bool(np.any(mask_a & mask_b)):
        raise ValueError("group_a_mask and group_b_mask must be disjoint.")

    idx_a_all = np.flatnonzero(mask_a)
    idx_b_all = np.flatnonzero(mask_b)
    pop_a = int(idx_a_all.size)
    pop_b = int(idx_b_all.size)
    if pop_a < 2 or pop_b < 2:
        raise ValueError(
            f"Both subgroup domains require >= 2 population units (got N_A={pop_a}, N_B={pop_b})."
        )

    pos_in_a = {int(g_i): loc for loc, g_i in enumerate(idx_a_all)}
    pos_in_b = {int(g_i): loc for loc, g_i in enumerate(idx_b_all)}
    loc_a_list: List[int] = []
    yg_a_list: List[float] = []
    loc_b_list: List[int] = []
    yg_b_list: List[float] = []
    for s_pos, g_i in enumerate(idx.tolist()):
        gi = int(g_i)
        if gi in pos_in_a:
            loc_a_list.append(pos_in_a[gi])
            yg_a_list.append(float(y_gold[s_pos]))
        elif gi in pos_in_b:
            loc_b_list.append(pos_in_b[gi])
            yg_b_list.append(float(y_gold[s_pos]))

    loc_a = np.asarray(loc_a_list, dtype=int)
    loc_b = np.asarray(loc_b_list, dtype=int)
    yg_a_s = np.asarray(yg_a_list, dtype=float)
    yg_b_s = np.asarray(yg_b_list, dtype=float)
    if loc_a.size < 2 or loc_b.size < 2:
        raise ValueError(
            f"post_stratified_subgroup_contrast requires >= 2 sampled units in each domain "
            f"(got n_A={loc_a.size}, n_B={loc_b.size})."
        )

    yh_a = y_hat[idx_a_all]
    yh_b = y_hat[idx_b_all]
    naive_est = float(np.mean(yh_a) - np.mean(yh_b))

    da = difference_estimate_srswor(yh_a, yg_a_s, loc_a, alpha=alpha)
    db = difference_estimate_srswor(yh_b, yg_b_s, loc_b, alpha=alpha)
    df_a = float(max(1, int(loc_a.size) - 1))
    df_b = float(max(1, int(loc_b.size) - 1))
    z_crit = float(norm_ppf(1.0 - alpha / 2.0))

    def _combine(
        est_1: float, var_1: float, df_1: float, est_2: float, var_2: float, df_2: float
    ) -> Tuple[float, float, float, float, Tuple[float, float], Tuple[float, float]]:
        diff = float(est_1 - est_2)
        v1 = max(0.0, float(var_1))
        v2 = max(0.0, float(var_2))
        v_tot = v1 + v2
        se_tot = math.sqrt(v_tot)
        denom = 0.0
        if v1 > 0.0 and df_1 > 0.0:
            denom += (v1 * v1) / df_1
        if v2 > 0.0 and df_2 > 0.0:
            denom += (v2 * v2) / df_2
        df_sw = (
            max(1.0, (v_tot * v_tot) / denom)
            if (v_tot > 0.0 and denom > 0.0)
            else max(1.0, df_1 + df_2)
        )
        t_crit = float(t_ppf(1.0 - alpha / 2.0, df=df_sw))
        return (
            diff,
            v_tot,
            se_tot,
            df_sw,
            _ci_pair(diff, se_tot, z_crit),
            _ci_pair(diff, se_tot, t_crit),
        )

    g_est, g_var, g_se, g_df, g_cn, g_ct = _combine(
        da.gold_only_estimate, da.gold_only_variance, df_a,
        db.gold_only_estimate, db.gold_only_variance, df_b,
    )
    p_est, p_var, p_se, p_df, p_cn, p_ct = _combine(
        da.estimate, da.variance, df_a,
        db.estimate, db.variance, df_b,
    )

    if not power_tune:
        est, var_est, se_est, df_est, cn, ct = p_est, p_var, p_se, p_df, p_cn, p_ct
        lam_a, lam_b = 1.0, 1.0
    else:
        seed_b = None if seed is None else int(seed) + 7919
        if not crossfit:
            pa = power_tuned_ppi_srswor(
                yh_a, yg_a_s, loc_a, alpha=alpha, clip_lambda=clip_lambda, crossfit=False
            )
            pb = power_tuned_ppi_srswor(
                yh_b, yg_b_s, loc_b, alpha=alpha, clip_lambda=clip_lambda, crossfit=False
            )
            est_a, var_a, lam_a = pa.estimate, pa.variance, pa.lambda_hat
            est_b, var_b, lam_b = pb.estimate, pb.variance, pb.lambda_hat
        else:
            if loc_a.size >= 4:
                ca = power_tuned_ppi_srswor(
                    yh_a,
                    yg_a_s,
                    loc_a,
                    alpha=alpha,
                    clip_lambda=clip_lambda,
                    crossfit=True,
                    n_folds=min(int(n_folds), int(loc_a.size)),
                    seed=seed,
                )
                est_a, var_a, lam_a = ca.estimate, ca.variance, ca.lambda_hat
            else:
                est_a, var_a, lam_a = da.gold_only_estimate, da.gold_only_variance, 0.0
            if loc_b.size >= 4:
                cb = power_tuned_ppi_srswor(
                    yh_b,
                    yg_b_s,
                    loc_b,
                    alpha=alpha,
                    clip_lambda=clip_lambda,
                    crossfit=True,
                    n_folds=min(int(n_folds), int(loc_b.size)),
                    seed=seed_b,
                )
                est_b, var_b, lam_b = cb.estimate, cb.variance, cb.lambda_hat
            else:
                est_b, var_b, lam_b = db.gold_only_estimate, db.gold_only_variance, 0.0
        est, var_est, se_est, df_est, cn, ct = _combine(
            est_a, var_a, df_a, est_b, var_b, df_b
        )

    if g_var > 0.0:
        var_ratio = var_est / g_var
        savings = 1.0 - var_ratio
    else:
        var_ratio = float("nan")
        savings = float("nan")

    return PostStratifiedContrastResult(
        estimate=est,
        variance=var_est,
        se=se_est,
        ci_normal=cn,
        ci_t=ct,
        df_satterthwaite=df_est,
        gold_only_estimate=g_est,
        gold_only_variance=g_var,
        gold_only_se=g_se,
        gold_only_ci_normal=g_cn,
        gold_only_ci_t=g_ct,
        gold_only_df_satterthwaite=g_df,
        plain_dsl_estimate=p_est,
        plain_dsl_variance=p_var,
        plain_dsl_se=p_se,
        plain_dsl_ci_normal=p_cn,
        plain_dsl_ci_t=p_ct,
        naive_plugin_estimate=naive_est,
        lambda_a=float(lam_a),
        lambda_b=float(lam_b),
        variance_ratio=var_ratio,
        label_savings=savings,
        n_a=int(loc_a.size),
        n_b=int(loc_b.size),
        N_a=pop_a,
        N_b=pop_b,
        n=int(idx.size),
        N=pop_n,
        power_tuned=bool(power_tune),
        crossfit=bool(power_tune and crossfit),
        alpha=float(alpha),
    )


def _has_missing_1d(arr: np.ndarray) -> bool:
    """Fast missing-value check on 1D group/cluster arrays."""
    kind = arr.dtype.kind
    if kind in ("i", "u", "U", "S", "b"):
        return False
    if kind == "f":
        return bool(np.any(np.isnan(arr)))
    return any(
        (g is None) or (isinstance(g, (float, np.floating)) and math.isnan(float(g)))
        for g in arr.tolist()
    )


def _factorize_1d(
    arr: np.ndarray, *, preserve_order: bool = False
) -> Tuple[List[Any], np.ndarray]:
    """Map a 1D label array to integer codes ``0..K-1`` in O(N log K) or O(N)."""
    if arr.dtype.kind != "O":
        uniq, inv = np.unique(arr, return_inverse=True)
        if not preserve_order:
            return uniq.tolist(), inv
        first_pos = np.full(uniq.size, arr.size, dtype=int)
        np.minimum.at(first_pos, inv, np.arange(arr.size))
        order = np.argsort(first_pos)
        inv_remap = np.empty_like(order)
        inv_remap[order] = np.arange(order.size)
        return uniq[order].tolist(), inv_remap[inv]
    label_to_code: Dict[Any, int] = {}
    labels: List[Any] = []
    codes = np.empty(arr.size, dtype=int)
    for pos, val in enumerate(arr.tolist()):
        code = label_to_code.get(val)
        if code is None:
            code = len(labels)
            label_to_code[val] = code
            labels.append(val)
        codes[pos] = code
    return labels, codes


def _sum_by_group(mat: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    """Sum rows of 2D ``mat`` by integer group ``codes`` in ``0..n_groups-1``."""
    out = np.zeros((n_groups, mat.shape[1]), dtype=float)
    np.add.at(out, codes, mat)
    return out


def _estimate_lambda(
    y_gold: np.ndarray,
    y_hat: np.ndarray,
    clip_lambda: Union[bool, Optional[Tuple[float, float]]],
) -> Tuple[float, float]:
    n_obs = y_gold.size
    if n_obs < 2:
        return 0.0, 0.0
    dy_h = y_hat - np.mean(y_hat)
    ss_h = float(np.dot(dy_h, dy_h))
    if ss_h <= 1e-15 * (n_obs - 1):
        return 0.0, 0.0
    dy_g = y_gold - np.mean(y_gold)
    lam_raw = float(np.dot(dy_g, dy_h)) / ss_h
    if isinstance(clip_lambda, tuple) and len(clip_lambda) == 2:
        lam = float(min(float(clip_lambda[1]), max(float(clip_lambda[0]), lam_raw)))
    elif clip_lambda:
        lam = float(min(1.0, max(0.0, lam_raw)))
    else:
        lam = float(lam_raw)
    return lam, float(lam_raw)


def power_tuned_ppi_srswor(
    y_hat_all: Sequence[float],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    alpha: float = 0.05,
    clip_lambda: Union[bool, Optional[Tuple[float, float]]] = True,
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
    sum_yhat_all = float(np.sum(y_hat))
    mean_yhat_all = sum_yhat_all / float(pop_n)

    # Inline plain-DSL and gold-only baselines (avoids redundant validation and quantile calls).
    gold_est = float(np.mean(y_gold))
    res_plain = y_gold - y_hat_s
    plain_est = mean_yhat_all + float(np.mean(res_plain))
    s_e_plain_sq = float(np.var(res_plain, ddof=1))
    s_y_sq = float(np.var(y_gold, ddof=1))
    plain_var = max(0.0, fpc * s_e_plain_sq / float(n))
    plain_se = math.sqrt(plain_var)
    gold_var = max(0.0, fpc * s_y_sq / float(n))
    gold_se = math.sqrt(gold_var)

    if not crossfit:
        lam_full, lam_full_raw = _estimate_lambda(y_gold, y_hat_s, clip_lambda=clip_lambda)
        est = float(gold_est + lam_full * (mean_yhat_all - float(np.mean(y_hat_s))))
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

    if s_y_sq > 0.0:
        var_ratio = s_e_tuned_sq / s_y_sq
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
        gold_only_estimate=gold_est,
        gold_only_variance=gold_var,
        gold_only_se=gold_se,
        plain_dsl_estimate=plain_est,
        plain_dsl_variance=plain_var,
        plain_dsl_se=plain_se,
        naive_plugin_estimate=mean_yhat_all,
        s_e_tuned_sq=s_e_tuned_sq,
        s_y_sq=s_y_sq,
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
    *,
    power_tune: bool = False,
    crossfit: bool = True,
    clip_lambda: bool = True,
    n_folds: int = 5,
    seed: Optional[int] = 0,
) -> StratifiedDifferenceResult:
    """Exact stratified SRSWOR difference mean with Satterthwaite ``t``-CI.

    By default (``power_tune=False``), fixes ``lambda_h = 1`` in every stratum
    (plain stratified difference). When ``power_tune=True``, estimates a
    per-stratum power-tuning weight ``lambda_h`` (with finite-population-exact
    leave-training-fold-out centering inside each stratum when ``crossfit=True``
    and ``n_h >= 4``), matching Proposition 4's stratum-specific tuning.

    Note on fold-assignment exchangeability: when ``power_tune=True`` and
    ``crossfit=True``, exact finite-population unbiasedness requires that the
    within-stratum fold partition be symmetric with respect to the unordered
    sampled subset. Inside Monte Carlo loops where ``sampled_idx`` is sorted
    (such as outputs of :meth:`StratumAllocationResult.sample_indices`), pass
    ``seed=None`` or a fresh per-draw ``seed`` rather than reusing a fixed
    integer seed across draws.
    """
    y_hat, y_gold, idx = _validate_srswor_inputs(
        y_hat_all, y_gold_sampled, sampled_idx, alpha
    )
    strata = np.asarray(strata_all)
    pop_n = int(y_hat.size)
    if strata.shape != (pop_n,):
        raise ValueError("strata_all must be a 1D sequence of length N.")

    unique_strata, st_inv = _factorize_1d(strata, preserve_order=True)
    n_st = len(unique_strata)
    if n_st < 1:
        raise ValueError("strata_all must contain at least one stratum.")

    pop_counts = np.bincount(st_inv, minlength=n_st)
    pop_yhat_sums = np.bincount(st_inv, weights=y_hat, minlength=n_st)
    st_s = st_inv[idx]
    samp_counts = np.bincount(st_s, minlength=n_st)

    for h_code, h in enumerate(unique_strata):
        n_h = int(samp_counts[h_code])
        n_h_pop = int(pop_counts[h_code])
        if n_h == 0:
            raise ValueError(f"Stratum {h!r} has 0 sampled units (violates positivity).")
        if n_h == 1 and n_h_pop > 1:
            raise ValueError(
                f"Stratum {h!r} has n_h=1 < N_h={n_h_pop}; at least 2 sampled units "
                "per unsampled stratum are required for unbiased variance estimation."
            )

    y_hat_s = y_hat[idx]
    mean_yhat_arr = pop_yhat_sums / pop_counts
    sum_y_s = np.bincount(st_s, weights=y_gold, minlength=n_st)
    mean_y_s = sum_y_s / samp_counts
    dy_s = y_gold - mean_y_s[st_s]
    ss_y = np.bincount(st_s, weights=dy_s * dy_s, minlength=n_st)
    s_y_sq_arr = np.where(samp_counts >= 2, ss_y / np.maximum(samp_counts - 1, 1), 0.0)

    if not power_tune:
        res_s = y_gold - y_hat_s
        sum_r_s = np.bincount(st_s, weights=res_s, minlength=n_st)
        mean_r_s = sum_r_s / samp_counts
        dr_s = res_s - mean_r_s[st_s]
        ss_r = np.bincount(st_s, weights=dr_s * dr_s, minlength=n_st)
        s_e_sq_arr = np.where(samp_counts >= 2, ss_r / np.maximum(samp_counts - 1, 1), 0.0)
        mu_hat_arr = mean_yhat_arr + mean_r_s
        lam_arr = np.ones(n_st, dtype=float)
        used_crossfit = False
    else:
        mu_hat_arr = np.empty(n_st, dtype=float)
        s_e_sq_arr = np.zeros(n_st, dtype=float)
        lam_arr = np.ones(n_st, dtype=float)
        order_s = np.argsort(st_s, kind="mergesort")
        y_gold_ord = y_gold[order_s]
        y_hat_ord = y_hat_s[order_s]
        offsets = np.cumsum(samp_counts)
        rng = np.random.default_rng(seed) if crossfit else None
        used_crossfit = False

        start = 0
        for h_code in range(n_st):
            end = int(offsets[h_code])
            n_h = end - start
            n_h_pop = int(pop_counts[h_code])
            y_g_h = y_gold_ord[start:end]
            y_h_h = y_hat_ord[start:end]
            mean_yh_h = float(mean_yhat_arr[h_code])
            start = end

            if n_h == n_h_pop:
                mu_hat_arr[h_code] = float(mean_y_s[h_code])
                s_e_sq_arr[h_code] = 0.0
                lam_arr[h_code] = 1.0
            elif (not crossfit) or n_h < 4:
                lam_h, _ = _estimate_lambda(y_g_h, y_h_h, clip_lambda=clip_lambda)
                lam_arr[h_code] = lam_h
                mu_hat_arr[h_code] = float(
                    mean_y_s[h_code] + lam_h * (mean_yh_h - float(np.mean(y_h_h)))
                )
                if n_h >= 2:
                    pseudo_h = y_g_h + lam_h * (mean_yh_h - y_h_h)
                    s_e_sq_arr[h_code] = float(np.var(pseudo_h, ddof=1))
            else:
                assert rng is not None
                used_crossfit = True
                k_folds_h = int(min(max(2, n_folds), n_h // 2))
                perm = rng.permutation(n_h)
                folds = np.array_split(perm, k_folds_h)
                sum_yh_h = float(pop_yhat_sums[h_code])
                z_tilde_h = np.empty(n_h, dtype=float)
                r_cf_h = np.empty(n_h, dtype=float)
                fold_lams_h: List[float] = []

                for k_idx in range(k_folds_h):
                    val_pos = folds[k_idx]
                    train_mask = np.ones(n_h, dtype=bool)
                    train_mask[val_pos] = False
                    train_pos = np.where(train_mask)[0]

                    lam_k, _ = _estimate_lambda(
                        y_g_h[train_pos], y_h_h[train_pos], clip_lambda=clip_lambda
                    )
                    fold_lams_h.append(lam_k)

                    n_train = int(train_pos.size)
                    n_rem = n_h_pop - n_train
                    mu_rem_yh = (sum_yh_h - float(np.sum(y_h_h[train_pos]))) / float(n_rem)
                    scale_k = float(n_rem) / float(n_h_pop)

                    z_tilde_h[val_pos] = y_g_h[val_pos] + lam_k * scale_k * (
                        mu_rem_yh - y_h_h[val_pos]
                    )
                    r_cf_h[val_pos] = y_g_h[val_pos] + lam_k * (mean_yh_h - y_h_h[val_pos])

                mu_hat_arr[h_code] = float(np.mean(z_tilde_h))
                s_e_sq_arr[h_code] = float(np.var(r_cf_h, ddof=1))
                lam_arr[h_code] = float(np.mean(fold_lams_h))

    w_arr = pop_counts / float(pop_n)
    fpc_arr = 1.0 - (samp_counts / pop_counts.astype(float))
    v_dsl_arr = np.maximum(0.0, (w_arr ** 2) * fpc_arr * s_e_sq_arr / samp_counts)
    v_gold_arr = np.maximum(0.0, (w_arr ** 2) * fpc_arr * s_y_sq_arr / samp_counts)

    est = float(np.dot(w_arr, mu_hat_arr))
    gold_est = float(np.dot(w_arr, mean_y_s))
    var_dsl = float(np.sum(v_dsl_arr))
    var_gold = float(np.sum(v_gold_arr))

    v_dsl_list: List[float] = []
    v_gold_list: List[float] = []
    df_list: List[int] = []
    per_stratum: List[Dict[str, Any]] = []
    lam_by_stratum: Dict[Any, float] = {}

    for h_code, h in enumerate(unique_strata):
        n_h_pop = int(pop_counts[h_code])
        n_h = int(samp_counts[h_code])
        v_dsl_h = float(v_dsl_arr[h_code])
        v_gold_h = float(v_gold_arr[h_code])
        lam_h = float(lam_arr[h_code])
        lam_by_stratum[h] = lam_h
        if n_h < n_h_pop and n_h >= 2:
            v_dsl_list.append(v_dsl_h)
            v_gold_list.append(v_gold_h)
            df_list.append(n_h - 1)
        per_stratum.append(
            {
                "stratum": h,
                "N_h": n_h_pop,
                "n_h": n_h,
                "W_h": float(w_arr[h_code]),
                "pi_h": n_h / float(n_h_pop),
                "mu_hat_h": float(mu_hat_arr[h_code]),
                "gold_mean_h": float(mean_y_s[h_code]),
                "s_e_sq_h": float(s_e_sq_arr[h_code]),
                "s_y_sq_h": float(s_y_sq_arr[h_code]),
                "var_contrib_dsl": v_dsl_h,
                "var_contrib_gold": v_gold_h,
                "lambda_h": lam_h,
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
        estimate=est,
        variance=var_dsl,
        se=se_dsl,
        ci_normal=_ci_pair(est, se_dsl, z_crit),
        ci_t=_ci_pair(est, se_dsl, t_crit_dsl),
        df_satterthwaite=df_satt_dsl,
        gold_only_estimate=gold_est,
        gold_only_variance=var_gold,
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
        n_strata=n_st,
        alpha=float(alpha),
        power_tuned=bool(power_tune),
        crossfit=bool(used_crossfit),
        clipped=bool(clip_lambda),
        lambda_by_stratum=lam_by_stratum if power_tune else None,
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
    x_mat: np.ndarray,
    y: np.ndarray,
    fpc_factor: float = 1.0,
    cluster_codes: Optional[np.ndarray] = None,
    n_clusters: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard OLS fit with HC1 or CR1 cluster-robust sandwich covariance."""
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
    if cluster_codes is not None and n_clusters >= 2:
        cl_scores = _sum_by_group(scores, cluster_codes, n_clusters)
        cr1_scale = (float(n_clusters) / float(n_clusters - 1)) * (
            float(n - 1) / float(max(1, n - p))
        )
        meat = ((cl_scores.T @ cl_scores) / float(n)) * cr1_scale
    else:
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


def _pairwise_inv_pi_apply(
    v_mat: np.ndarray,
    g_s: np.ndarray,
    g_cnt: int,
    inv_pi_s: np.ndarray,
    *,
    pop_n: int,
    n: int,
    uniform_pi: bool,
    st_s: Optional[np.ndarray],
    st_pop_counts: Optional[np.ndarray],
    st_samp_counts: Optional[np.ndarray],
) -> np.ndarray:
    """Compute ``U_a = sum_{b in g(a), b != a} (1 / pi_{ab}) V_b`` in O(n * d)."""
    if st_s is not None and st_pop_counts is not None and st_samp_counts is not None:
        n_st = int(st_pop_counts.size)
        v_tilde = v_mat * inv_pi_s[:, None]
        sum_g_vtilde = _sum_by_group(v_tilde, g_s, g_cnt)

        gs_key = g_s * n_st + st_s
        _, gs_inv = np.unique(gs_key, return_inverse=True)
        n_gs = int(gs_inv.max()) + 1 if gs_inv.size > 0 else 0
        sum_gs_v = _sum_by_group(v_mat, gs_inv, n_gs)
        sum_gs_vtilde = _sum_by_group(v_tilde, gs_inv, n_gs)

        bad_pair = (st_samp_counts == 1) & (st_pop_counts > 1)
        if np.any(bad_pair):
            bad_h = int(np.where(bad_pair)[0][0])
            raise ValueError(
                f"Stratum index {bad_h} has n_h=1 < N_h={int(st_pop_counts[bad_h])}; "
                "pairwise positivity (pi_ij > 0) requires at least 2 sampled units per "
                "non-singleton stratum."
            )
        valid_pair = (st_samp_counts >= 2) & (st_pop_counts >= 2)
        pi_ab_st = np.where(
            valid_pair,
            (st_samp_counts * (st_samp_counts - 1.0))
            / np.maximum(st_pop_counts * (st_pop_counts - 1.0), 1.0),
            1.0,
        )
        c_st = np.where(valid_pair, 1.0 / np.maximum(pi_ab_st, 1e-15), 0.0)

        return (
            inv_pi_s[:, None] * (sum_g_vtilde[g_s] - sum_gs_vtilde[gs_inv])
            + c_st[st_s, None] * (sum_gs_v[gs_inv] - v_mat)
        )
    if uniform_pi:
        pi_ij = (n * (n - 1.0)) / (pop_n * (pop_n - 1.0))
        c_u = 1.0 / max(pi_ij, 1e-15)
        sum_g_v = _sum_by_group(v_mat, g_s, g_cnt)
        return c_u * (sum_g_v[g_s] - v_mat)
    v_tilde = v_mat * inv_pi_s[:, None]
    sum_g_vtilde = _sum_by_group(v_tilde, g_s, g_cnt)
    return inv_pi_s[:, None] * (sum_g_vtilde[g_s] - v_tilde)


def _factorize_strata_full(
    strata_all: Optional[Sequence[Any]],
    idx: np.ndarray,
    pop_n: int,
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[List[Any]],
]:
    """Factorize ``strata_all`` once, returning population codes and labels."""
    if strata_all is None:
        return None, None, None, None, None
    strata_arr = np.asarray(strata_all)
    if strata_arr.shape != (pop_n,):
        raise ValueError("strata_all must have length N.")
    labels, st_inv = _factorize_1d(strata_arr, preserve_order=True)
    n_st = len(labels)
    st_pop_counts = np.bincount(st_inv, minlength=n_st)
    st_s = st_inv[idx]
    st_samp_counts = np.bincount(st_s, minlength=n_st)
    if np.any(st_samp_counts == 0):
        zero_idx = int(np.where(st_samp_counts == 0)[0][0])
        raise ValueError(f"Stratum {labels[zero_idx]!r} has 0 sampled units.")
    return st_inv, st_s, st_pop_counts, st_samp_counts, labels


def _factorize_strata_for_ols(
    strata_all: Optional[Sequence[Any]],
    idx: np.ndarray,
    pop_n: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Factorize ``strata_all`` once and validate sampled positivity."""
    _, st_s, st_pop_counts, st_samp_counts, _ = _factorize_strata_full(strata_all, idx, pop_n)
    return st_s, st_pop_counts, st_samp_counts


def _factorize_clusters_for_ols(
    clusters: Optional[Sequence[Any]],
    idx: np.ndarray,
    pop_n: int,
) -> Tuple[Optional[np.ndarray], int, Optional[np.ndarray], int]:
    """Validate and factorize optional ``clusters`` for cluster-robust sandwich SEs."""
    if clusters is None:
        return None, 0, None, 0
    cl_arr = np.asarray(clusters)
    if cl_arr.shape != (pop_n,):
        raise ValueError(f"clusters must have length N={pop_n}, got shape {cl_arr.shape}.")
    if _has_missing_1d(cl_arr):
        raise ValueError("clusters must not contain missing values.")
    uniq_cl, cl_inv = _factorize_1d(cl_arr, preserve_order=False)
    n_clusters_pop = len(uniq_cl)
    cl_s = cl_inv[idx]
    uniq_cl_s, cl_s_compact = np.unique(cl_s, return_inverse=True)
    n_clusters_s = int(uniq_cl_s.size)
    if n_clusters_s < 2:
        raise ValueError(
            f"clusters must contain at least 2 sampled clusters (got {n_clusters_s})."
        )
    return cl_inv, n_clusters_pop, cl_s_compact, n_clusters_s


def _compute_meat_fp(
    d_s: np.ndarray,
    *,
    pop_n: int,
    n: int,
    p: int,
    uniform_pi: bool,
    x_has_error: bool,
    pi_s: np.ndarray,
    inv_pi_s: np.ndarray,
    st_s: Optional[np.ndarray],
    st_pop_counts: Optional[np.ndarray],
    st_samp_counts: Optional[np.ndarray],
    cl_s_compact: Optional[np.ndarray],
    n_clusters_s: int,
) -> np.ndarray:
    """Vectorized finite-population sandwich meat (unclustered or cluster-robust)."""
    if st_s is not None and st_pop_counts is not None and st_samp_counts is not None:
        n_st = int(st_pop_counts.size)
        st_sums = _sum_by_group(d_s, st_s, n_st)
        st_means = st_sums / np.maximum(st_samp_counts[:, None], 1.0)
        d_c = d_s - st_means[st_s]
        w_h = st_pop_counts / float(pop_n)
        fpc_h = np.maximum(
            0.0, 1.0 - st_samp_counts / np.maximum(st_pop_counts.astype(float), 1.0)
        )
        if cl_s_compact is not None:
            sc_key = st_s * n_clusters_s + cl_s_compact
            uniq_sc, sc_inv = np.unique(sc_key, return_inverse=True)
            pair_st = uniq_sc // n_clusters_s
            cl_per_st = np.bincount(pair_st, minlength=n_st)
            active_strata = st_samp_counts >= 2
            if np.all(cl_per_st[active_strata] >= 2):
                d_sc = _sum_by_group(d_c, sc_inv, int(uniq_sc.size))
                scale_st = np.where(
                    active_strata & (cl_per_st >= 2),
                    (w_h ** 2)
                    * fpc_h
                    * (cl_per_st / np.maximum(cl_per_st - 1.0, 1.0))
                    / np.maximum(st_samp_counts.astype(float) ** 2, 1.0),
                    0.0,
                )
                return (d_sc.T * scale_st[pair_st]) @ d_sc
            unit_scale = np.where(
                st_samp_counts[st_s] >= 2,
                (w_h[st_s] * np.sqrt(fpc_h[st_s]))
                / np.maximum(st_samp_counts[st_s].astype(float), 1.0),
                0.0,
            )
            d_cl = _sum_by_group(d_c * unit_scale[:, None], cl_s_compact, n_clusters_s)
            return (float(n_clusters_s) / float(n_clusters_s - 1)) * (d_cl.T @ d_cl)

        w_obs_st = np.where(
            st_samp_counts >= 2,
            (w_h ** 2)
            * fpc_h
            / np.maximum(st_samp_counts * (st_samp_counts - 1.0), 1.0),
            0.0,
        )
        return (d_c.T * w_obs_st[st_s]) @ d_c

    if uniform_pi:
        fpc_exact = max(0.0, 1.0 - n / float(pop_n))
        d_c = d_s - np.mean(d_s, axis=0, keepdims=True)
        if cl_s_compact is not None:
            d_cl = _sum_by_group(d_c, cl_s_compact, n_clusters_s)
            cr1_scale = (float(n_clusters_s) / float(n_clusters_s - 1)) * (
                1.0 if not x_has_error else (float(n - 1) / float(max(1, n - p)))
            )
            return fpc_exact * cr1_scale * (d_cl.T @ d_cl) / float(n * n)
        denom_df = float(max(1, n - 1)) if not x_has_error else float(max(1, n - p))
        return fpc_exact * ((d_c.T @ d_c) / denom_df) / float(n)

    if cl_s_compact is not None:
        w_sqrt = np.sqrt(np.maximum(1.0 - pi_s, 0.0)) * inv_pi_s
        d_cl = _sum_by_group(d_s * w_sqrt[:, None], cl_s_compact, n_clusters_s)
        return (
            (float(n_clusters_s) / float(n_clusters_s - 1))
            * (d_cl.T @ d_cl)
            / float(pop_n * pop_n)
        )
    w_var = np.maximum(1.0 - pi_s, 0.0) * (inv_pi_s ** 2)
    return ((d_s.T * w_var) @ d_s) / float(pop_n * pop_n)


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
    clusters: Optional[Sequence[Any]],
    non_psd_fallback: str,
    lambda_weight: float = 1.0,
) -> DSLOlsResult:
    """Exact Frisch--Waugh--Lovell (FWL) fixed-effect DSL OLS (Case A, Case B, or Both)."""
    pop_n, k = x_hat_raw.shape
    n = int(idx.size)
    lam = float(lambda_weight)
    if n <= k:
        raise ValueError(f"Gold sample size n={n} must exceed number of slope parameters k={k}.")

    fe_arr = np.asarray(fe_groups)
    if fe_arr.shape != (pop_n,):
        raise ValueError(f"fe_groups must have length N={pop_n}, got shape {fe_arr.shape}.")
    if _has_missing_1d(fe_arr):
        raise ValueError("fe_groups must not contain missing values.")

    uniq_g, g_inv = _factorize_1d(fe_arr, preserve_order=False)
    g_cnt = len(uniq_g)
    n_g = np.bincount(g_inv, minlength=g_cnt)
    g_s = g_inv[idx]

    cl_inv, n_clusters_pop, cl_s_compact, n_clusters_s = _factorize_clusters_for_ols(
        clusters, idx, pop_n
    )

    pi_s = pi[idx]
    inv_pi_s = 1.0 / pi_s

    xh_dot = _group_demean(x_hat_raw, g_inv, n_g)
    yh_dot = _group_demean(y_hat, g_inv, n_g)
    xh_dot_s = xh_dot[idx]
    yh_dot_s = yh_dot[idx]

    naive_coef, naive_se_raw, _ = _ols_fit_hc1(
        xh_dot,
        yh_dot,
        fpc_factor=1.0,
        cluster_codes=cl_inv,
        n_clusters=n_clusters_pop,
    )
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
        if cl_s_compact is not None:
            g_cl = _sum_by_group(g_scores, cl_s_compact, n_clusters_s)
            g_cr1 = (float(n_clusters_s) / float(n_clusters_s - 1)) * (
                float(n - 1) / g_df_denom
            )
            g_meat = ((g_cl.T @ g_cl) * g_cr1) / float(n * n)
        else:
            g_meat = ((g_scores.T @ g_scores) / g_df_denom) / float(n)
        g_cov = (fpc_scalar if fpc else 1.0) * (gg_inv @ g_meat @ gg_inv)
    else:
        scale_w = np.sqrt(np.maximum(1.0 - pi_s, 0.0)) if fpc else np.ones(n, dtype=float)
        g_scores = xg_fe_s * (g_resid * scale_w * inv_pi_s)[:, None]
        if cl_s_compact is not None:
            g_cl = _sum_by_group(g_scores, cl_s_compact, n_clusters_s)
            g_meat = (
                (g_cl.T @ g_cl)
                / float(pop_n * pop_n)
                * (float(n_clusters_s) / float(n_clusters_s - 1))
                * (float(n - 1) / g_df_denom)
            )
        else:
            g_meat = (g_scores.T @ g_scores) / float(pop_n * pop_n) * (float(n) / g_df_denom)
        gram_gold_ipw_fe = ((xg_fe_s.T * inv_pi_s) @ xg_fe_s) / float(pop_n)
        gram_gold_ipw_fe_inv = np.linalg.pinv(0.5 * (gram_gold_ipw_fe + gram_gold_ipw_fe.T))
        g_cov = gram_gold_ipw_fe_inv @ g_meat @ gram_gold_ipw_fe_inv
    gold_se = np.sqrt(np.maximum(np.diag(g_cov), 0.0))

    st_inv, st_s, st_pop_counts, st_samp_counts, st_labels = _factorize_strata_full(
        strata_all, idx, pop_n
    )

    strata_refines_fe = False
    strata_matches_fe = False
    if x_has_error and st_s is not None and st_inv is not None:
        assert st_pop_counts is not None and st_samp_counts is not None and st_labels is not None
        bad_singleton = (st_samp_counts == 1) & (st_pop_counts > 1)
        if np.any(bad_singleton):
            bad_h = int(np.where(bad_singleton)[0][0])
            raise ValueError(
                f"Stratum {st_labels[bad_h]!r} has n_h=1 < N_h={int(st_pop_counts[bad_h])}; "
                "pairwise positivity (pi_ij > 0) requires at least 2 sampled units per "
                "non-singleton stratum when X has measurement error."
            )
        n_st = int(st_pop_counts.size)
        g_min_per_st = np.full(n_st, g_cnt, dtype=int)
        g_max_per_st = np.full(n_st, -1, dtype=int)
        np.minimum.at(g_min_per_st, st_inv, g_inv)
        np.maximum.at(g_max_per_st, st_inv, g_inv)
        expected_pi_s = st_samp_counts[st_s] / st_pop_counts[st_s].astype(float)
        strata_refines_fe = bool(
            np.all(g_min_per_st == g_max_per_st)
            and np.allclose(pi_s, expected_pi_s, rtol=1e-9, atol=1e-12)
        )
        strata_matches_fe = bool(strata_refines_fe and n_st == g_cnt)

    e_s = x_gold_raw - x_hat_raw[idx]
    r_s = y_gold - y_hat[idx]

    gram_hat_fwl = (xh_dot.T @ xh_dot) / float(pop_n)
    b_hat_fwl = (xh_dot.T @ yh_dot) / float(pop_n)

    gram_gold_ipw = ((xg_fe_s.T * inv_pi_s) @ xg_fe_s) / float(pop_n)
    gram_gold_ipw = 0.5 * (gram_gold_ipw + gram_gold_ipw.T)
    b_gold_ipw = ((xg_fe_s * inv_pi_s[:, None]).T @ yg_fe_s) / float(pop_n)

    u_e: Optional[np.ndarray] = None
    u_r: Optional[np.ndarray] = None
    e_t: Optional[np.ndarray] = None
    r_t: Optional[np.ndarray] = None
    u_et: Optional[np.ndarray] = None
    u_rt: Optional[np.ndarray] = None
    n_g_s = np.bincount(g_s, minlength=g_cnt)
    ng_s = n_g[g_s].astype(float)

    if not x_has_error:
        gram_dsl1 = 0.5 * (gram_hat_fwl + gram_hat_fwl.T)
        b_dsl1 = b_hat_fwl + ((xh_dot_s * inv_pi_s[:, None]).T @ r_s) / float(pop_n)
        if lam == 1.0:
            gram_tilde = gram_dsl1
            b_tilde = b_dsl1
        else:
            gram_tilde = (1.0 - lam) * gram_gold_ipw + lam * gram_dsl1
            gram_tilde = 0.5 * (gram_tilde + gram_tilde.T)
            b_tilde = (1.0 - lam) * b_gold_ipw + lam * b_dsl1
    elif strata_refines_fe:
        # Original Paper 1 FWL point moments (preserving full-pop xh_dot/yh_dot efficiency),
        # computing the shift-invariant T_3 quadratic correction on within-group-HT-centered
        # residuals e_t, r_t (algebraically identical to raw T_3 under fixed n_g, with zero
        # catastrophic cancellation under large group-level LLM bias mu_c).
        m_xe = ((xh_dot_s.T * inv_pi_s) @ e_s) / float(pop_n)
        t2_mat = m_xe + m_xe.T

        ng_f = np.maximum(n_g.astype(float), 1.0)
        e_bar_g = _sum_by_group(e_s * inv_pi_s[:, None], g_s, g_cnt) / ng_f[:, None]
        e_t = e_s - e_bar_g[g_s]
        if y_has_error:
            r_bar_g = np.bincount(g_s, weights=r_s * inv_pi_s, minlength=g_cnt) / ng_f
            r_t = r_s - r_bar_g[g_s]
        else:
            r_t = np.zeros_like(r_s)

        if strata_matches_fe:
            scale_g = np.where(
                (n_g_s >= 2) & (n_g >= 2),
                (n_g - 1.0) / np.maximum(n_g_s - 1.0, 1.0),
                0.0,
            )
            sc_s = scale_g[g_s]
            t3_xx = ((e_t.T * sc_s) @ e_t) / float(pop_n)
            t3_xy = ((e_t.T * sc_s) @ r_t) / float(pop_n) if y_has_error else np.zeros(k, dtype=float)
        else:
            diag_w = ((ng_s - 1.0) / ng_s) * inv_pi_s
            off_w = 1.0 / ng_s
            v_pack = np.column_stack([e_t, r_t]) if y_has_error else e_t
            u_pack = _pairwise_inv_pi_apply(
                v_pack,
                g_s,
                g_cnt,
                inv_pi_s,
                pop_n=pop_n,
                n=n,
                uniform_pi=False,
                st_s=st_s,
                st_pop_counts=st_pop_counts,
                st_samp_counts=st_samp_counts,
            )
            u_et = u_pack[:, :k]
            u_rt = u_pack[:, k] if y_has_error else None
            t3_xx = ((e_t.T * diag_w) @ e_t - (e_t.T * off_w) @ u_et) / float(pop_n)
            if y_has_error:
                assert u_rt is not None
                t3_xy = ((e_t.T * diag_w) @ r_t - (e_t.T * off_w) @ u_rt) / float(pop_n)
            else:
                t3_xy = np.zeros(k, dtype=float)

        gram_dsl1 = gram_hat_fwl + t2_mat + t3_xx
        gram_dsl1 = 0.5 * (gram_dsl1 + gram_dsl1.T)
        b_dsl1 = (
            b_hat_fwl
            + ((e_s * inv_pi_s[:, None]).T @ yh_dot_s) / float(pop_n)
            + (((xh_dot_s * inv_pi_s[:, None]).T @ r_s) / float(pop_n) if y_has_error else 0.0)
            + t3_xy
        )
        if lam == 1.0:
            gram_tilde = gram_dsl1
            b_tilde = b_dsl1
        else:
            gram_tilde = (1.0 - lam) * gram_gold_ipw + lam * gram_dsl1
            gram_tilde = 0.5 * (gram_tilde + gram_tilde.T)
            b_tilde = (1.0 - lam) * b_gold_ipw + lam * b_dsl1
    else:
        m_xe = ((xh_dot_s.T * inv_pi_s) @ e_s) / float(pop_n)
        t2_mat = m_xe + m_xe.T

        v_pack = np.column_stack([e_s, r_s]) if y_has_error else e_s
        u_pack = _pairwise_inv_pi_apply(
            v_pack,
            g_s,
            g_cnt,
            inv_pi_s,
            pop_n=pop_n,
            n=n,
            uniform_pi=uniform_pi,
            st_s=st_s,
            st_pop_counts=st_pop_counts,
            st_samp_counts=st_samp_counts,
        )
        u_e = u_pack[:, :k]
        u_r = u_pack[:, k] if y_has_error else None

        diag_w = ((ng_s - 1.0) / ng_s) * inv_pi_s
        off_w = 1.0 / ng_s
        t3_xx = ((e_s.T * diag_w) @ e_s - (e_s.T * off_w) @ u_e) / float(pop_n)
        if y_has_error:
            assert u_r is not None
            t3_xy = ((e_s.T * diag_w) @ r_s - (e_s.T * off_w) @ u_r) / float(pop_n)
        else:
            t3_xy = np.zeros(k, dtype=float)

        gram_dsl1 = gram_hat_fwl + t2_mat + t3_xx
        gram_dsl1 = 0.5 * (gram_dsl1 + gram_dsl1.T)
        b_dsl1 = (
            b_hat_fwl
            + ((e_s * inv_pi_s[:, None]).T @ yh_dot_s) / float(pop_n)
            + (((xh_dot_s * inv_pi_s[:, None]).T @ r_s) / float(pop_n) if y_has_error else 0.0)
            + t3_xy
        )
        if lam == 1.0:
            gram_tilde = gram_dsl1
            b_tilde = b_dsl1
        else:
            gram_tilde = (1.0 - lam) * gram_gold_ipw + lam * gram_dsl1
            gram_tilde = 0.5 * (gram_tilde + gram_tilde.T)
            b_tilde = (1.0 - lam) * b_gold_ipw + lam * b_dsl1

    eigvals, eigvecs = np.linalg.eigh(gram_tilde)
    gram_min_eig = float(eigvals[0])
    max_abs_eig = float(max(1.0, np.max(np.abs(eigvals))))
    pd_tol = 1e-8 * max_abs_eig
    gram_is_pd = gram_min_eig > pd_tol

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

    eff_lam = tau_used * lam
    psi_hat_all = xh_dot * (yh_dot - xh_dot @ coef)[:, None]

    if x_has_error and strata_refines_fe:
        assert e_t is not None and r_t is not None
        psi_gold_fe_s = xg_fe_s * (yg_fe_s - xg_fe_s @ coef)[:, None]
        e_dot_beta = e_s @ coef
        xh_dot_beta = xh_dot_s @ coef
        d_lin = (
            e_s * (yh_dot_s - xh_dot_beta)[:, None]
            + xh_dot_s * (r_s - e_dot_beta)[:, None]
        )
        w_t = (r_t - (e_t @ coef)) if y_has_error else -(e_t @ coef)

        if strata_matches_fe:
            q3_s = e_t * w_t[:, None]
            q3_sum_g = _sum_by_group(q3_s, g_s, g_cnt)
            theta3_g = np.where(
                n_g_s[:, None] >= 2,
                q3_sum_g / np.maximum(n_g_s[:, None] - 1.0, 1.0),
                0.0,
            )
            delta3_g = np.where(n_g[:, None] >= 2, (n_g - 1.0)[:, None] * theta3_g, 0.0)

            # Groups with n_g >= 3: exact FP jackknife for shift-invariant T_3 combined with d_lin.
            c_jack_g = np.where(
                n_g_s >= 3,
                ((n_g - 1.0) / np.maximum(n_g.astype(float), 1.0))
                * (n_g_s / np.maximum(n_g_s - 2.0, 1.0)),
                0.0,
            )
            d_dsl1 = d_lin + c_jack_g[g_s, None] * q3_s
            d_s = (
                d_dsl1
                if eff_lam == 1.0
                else (1.0 - eff_lam) * psi_gold_fe_s + eff_lam * d_dsl1
            )
            meat_fp = _compute_meat_fp(
                d_s,
                pop_n=pop_n,
                n=n,
                p=k,
                uniform_pi=False,
                x_has_error=True,
                pi_s=pi_s,
                inv_pi_s=inv_pi_s,
                st_s=st_s,
                st_pop_counts=st_pop_counts,
                st_samp_counts=st_samp_counts,
                cl_s_compact=cl_s_compact,
                n_clusters_s=n_clusters_s,
            )

            # Groups with n_g == 2 and N_g > 2: add shift-invariant group-level T_3 variance
            # (across-group dispersion of theta3_g already estimates Var_SRSWOR(theta3_g);
            # census groups N_g == 2 are excluded by mask2_g, so no extra fpc_g factor).
            mask2_g = (n_g_s == 2) & (n_g > 2)
            if eff_lam != 0.0 and np.any(mask2_g):
                w_tot = float(np.sum(np.maximum(n_g - 1.0, 0.0)))
                theta3_bar = np.sum(delta3_g, axis=0) / max(w_tot, 1.0)
                if cl_s_compact is not None:
                    g_is_2 = mask2_g[g_s]
                    u2_unit = np.zeros((n, k), dtype=float)
                    if np.any(g_is_2):
                        gs2 = g_s[g_is_2]
                        u2_unit[g_is_2] = (
                            0.5
                            * eff_lam
                            * (n_g[gs2] - 1.0)[:, None]
                            * (theta3_g[gs2] - theta3_bar[None, :])
                        )
                    u2_cl = _sum_by_group(u2_unit, cl_s_compact, n_clusters_s)
                    meat_fp = meat_fp + (
                        (float(n_clusters_s) / float(max(1, n_clusters_s - 1)))
                        * (u2_cl.T @ u2_cl)
                        / float(pop_n * pop_n)
                    )
                else:
                    n2_active = int(np.sum(mask2_g))
                    dof2 = (float(n2_active) / float(n2_active - 1)) if n2_active >= 2 else 1.0
                    dt2 = eff_lam * (theta3_g[mask2_g] - theta3_bar[None, :])
                    w2 = ((n_g[mask2_g] - 1.0) ** 2) * dof2
                    meat_fp = meat_fp + ((dt2.T * w2) @ dt2) / float(pop_n * pop_n)
        else:
            # Strict sub-group stratification: shift-invariant Hajek LOO projection of T_3 on (e_t, r_t).
            assert u_et is not None
            u_wt = (u_rt - (u_et @ coef)) if (y_has_error and u_rt is not None) else -(u_et @ coef)
            s_loo_et = u_et * pi_s[:, None]
            s_loo_wt = u_wt * pi_s
            c_diag = ((ng_s - 1.0) / ng_s)[:, None]
            c_off = (1.0 / ng_s)[:, None]
            d_quad = c_diag * (e_t * w_t[:, None]) - c_off * (
                e_t * s_loo_wt[:, None] + s_loo_et * w_t[:, None]
            )
            d_dsl1 = d_lin + d_quad
            d_s = (
                d_dsl1
                if eff_lam == 1.0
                else (1.0 - eff_lam) * psi_gold_fe_s + eff_lam * d_dsl1
            )
            meat_fp = _compute_meat_fp(
                d_s,
                pop_n=pop_n,
                n=n,
                p=k,
                uniform_pi=False,
                x_has_error=True,
                pi_s=pi_s,
                inv_pi_s=inv_pi_s,
                st_s=st_s,
                st_pop_counts=st_pop_counts,
                st_samp_counts=st_samp_counts,
                cl_s_compact=cl_s_compact,
                n_clusters_s=n_clusters_s,
            )
            diag_w_r = ((ng_s - 1.0) / ng_s) * inv_pi_s
            off_w_r = 1.0 / ng_s
            t3_row = (diag_w_r[:, None] * (e_t * w_t[:, None])) - (
                off_w_r[:, None] * (e_t * u_wt[:, None])
            )
            delta3_g = _sum_by_group(t3_row, g_s, g_cnt)

        # Shift-invariant superpopulation variance via Law of Total Variance (or exact cluster score).
        if cl_inv is not None:
            cl_min_g = np.full(g_cnt, n_clusters_pop, dtype=int)
            cl_max_g = np.full(g_cnt, -1, dtype=int)
            np.minimum.at(cl_min_g, g_inv, cl_inv)
            np.maximum.at(cl_max_g, g_inv, cl_inv)
            if bool(np.all(cl_min_g == cl_max_g)):
                m_hat_g = _sum_by_group(psi_hat_all, g_inv, g_cnt)
                d_lin_g = _sum_by_group(d_lin * inv_pi_s[:, None], g_s, g_cnt)
                m_gold_g = _sum_by_group(psi_gold_fe_s * inv_pi_s[:, None], g_s, g_cnt)
                m_g = eff_lam * (m_hat_g + d_lin_g + delta3_g) + (1.0 - eff_lam) * m_gold_g
                m_cl = _sum_by_group(m_g, cl_min_g, n_clusters_pop)
                meat_super = (
                    (float(n_clusters_pop) / float(max(1, n_clusters_pop - 1)))
                    * (m_cl.T @ m_cl)
                    / float(pop_n * pop_n)
                )
            else:
                u_cl_hat = _sum_by_group(psi_hat_all, cl_inv, n_clusters_pop)
                meat_pop_cl = (
                    (float(n_clusters_pop) / float(max(1, n_clusters_pop - 1)))
                    * (u_cl_hat.T @ u_cl_hat)
                    / float(pop_n * pop_n)
                )
                meat_super = meat_fp + meat_pop_cl
        else:
            ng_f = np.maximum(n_g.astype(float), 1.0)
            xg_bar_g = _sum_by_group(x_gold_raw * inv_pi_s[:, None], g_s, g_cnt) / ng_f[:, None]
            yg_bar_g = np.bincount(g_s, weights=y_gold * inv_pi_s, minlength=g_cnt) / ng_f
            xg_t = x_gold_raw - xg_bar_g[g_s]
            ug_t = (y_gold - yg_bar_g[g_s]) - (xg_t @ coef)
            pop_scale_g = np.where(
                n_g_s >= 2, n_g_s / np.maximum(n_g_s - 1.0, 1.0), 0.0
            )
            s_pop = pop_scale_g[g_s, None] * (xg_t * ug_t[:, None])
            meat_pop = (
                ((s_pop.T * inv_pi_s) @ s_pop)
                / float(pop_n * pop_n)
                * (float(pop_n) / float(max(1, pop_n - g_cnt - k)))
            )
            meat_super = meat_fp + meat_pop
    else:
        psi_gold_fe_s = xg_fe_s * (yg_fe_s - xg_fe_s @ coef)[:, None]
        if not x_has_error:
            d_dsl1 = xh_dot_s * r_s[:, None]
            d_s = d_dsl1 if eff_lam == 1.0 else (
                (1.0 - eff_lam) * psi_gold_fe_s + eff_lam * d_dsl1
            )
        elif eff_lam == 0.0:
            d_s = psi_gold_fe_s
        else:
            assert u_e is not None
            e_dot_beta = e_s @ coef
            xh_dot_beta = xh_dot_s @ coef
            d_full = (
                e_s * (yh_dot_s - xh_dot_beta)[:, None]
                + xh_dot_s * (r_s - e_dot_beta)[:, None]
            )
            # Exact vectorized Hajek LOO projection reusing u_e = W E_s and u_r = W r_s.
            s_loo_e = u_e * pi_s[:, None]
            s_loo_eb = s_loo_e @ coef
            c_diag = ((ng_s - 1.0) / ng_s)[:, None]
            c_off = (1.0 / ng_s)[:, None]
            d_full -= c_diag * (e_s * e_dot_beta[:, None]) - c_off * (
                e_s * s_loo_eb[:, None] + s_loo_e * e_dot_beta[:, None]
            )
            if y_has_error:
                assert u_r is not None
                s_loo_r = u_r * pi_s
                d_full += c_diag * (e_s * r_s[:, None]) - c_off * (
                    e_s * s_loo_r[:, None] + s_loo_e * r_s[:, None]
                )

            # Remove the degree-2 U-statistic off-diagonal double-count per group so that
            # sum_{i=1}^N psi_tilde[i](beta_hat) == 0 identically (fixes O(mu_c^4) superpop
            # and unstratified non-uniform HT SE blowup under group-level bias).
            u_w = (u_r - (u_e @ coef)) if y_has_error else -(u_e @ coef)
            off_row = -c_off * (e_s * u_w[:, None])
            t3_off_g = _sum_by_group(off_row, g_s, g_cnt)
            n_hat_g = np.bincount(g_s, weights=inv_pi_s, minlength=g_cnt)
            d_full = d_full - (t3_off_g / np.maximum(n_hat_g[:, None], 1e-12))[g_s]

            if eff_lam != 1.0:
                d_s = (1.0 - eff_lam) * psi_gold_fe_s + eff_lam * d_full
            else:
                d_s = d_full

        meat_fp = _compute_meat_fp(
            d_s,
            pop_n=pop_n,
            n=n,
            p=k,
            uniform_pi=uniform_pi,
            x_has_error=x_has_error or (eff_lam != 1.0),
            pi_s=pi_s,
            inv_pi_s=inv_pi_s,
            st_s=st_s,
            st_pop_counts=st_pop_counts,
            st_samp_counts=st_samp_counts,
            cl_s_compact=cl_s_compact,
            n_clusters_s=n_clusters_s,
        )

        psi_tilde = eff_lam * psi_hat_all.copy()
        psi_tilde[idx] += d_s * inv_pi_s[:, None]
        if cl_inv is not None:
            u_cl = _sum_by_group(psi_tilde, cl_inv, n_clusters_pop)
            meat_super = (
                (float(n_clusters_pop) / float(max(1, n_clusters_pop - 1)))
                * (u_cl.T @ u_cl)
                / float(pop_n * pop_n)
            )
        else:
            meat_super = (psi_tilde.T @ psi_tilde) / float(pop_n * pop_n)

    cov_fp = gram_inv @ meat_fp @ gram_inv
    cov_fp = 0.5 * (cov_fp + cov_fp.T)
    se_fp = np.sqrt(np.maximum(np.diag(cov_fp), 0.0))

    cov_super = gram_inv @ meat_super @ gram_inv
    cov_super = 0.5 * (cov_super + cov_super.T)
    se_super = np.sqrt(np.maximum(np.diag(cov_super), 0.0))

    cov_active = cov_fp if fpc else cov_super
    se_active = se_fp if fpc else se_super

    df = max(1, n_clusters_s - 1) if cl_s_compact is not None else max(1, n - k)
    z_crit = float(norm_ppf(1.0 - alpha / 2.0))
    t_crit = float(t_ppf(1.0 - alpha / 2.0, df=df))

    ci_normal = np.column_stack([coef - z_crit * se_active, coef + z_crit * se_active])
    ci_t = np.column_stack([coef - t_crit * se_active, coef + t_crit * se_active])
    gold_df = (
        max(1, n_clusters_s - 1)
        if cl_s_compact is not None
        else max(1, n - n_groups_sampled - k)
    )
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
        n_clusters=n_clusters_s,
        lambda_weight=lam,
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
    lambda_weight: float = 1.0,
    fpc: bool = True,
    strata_all: Optional[Sequence[Any]] = None,
    fe_groups: Optional[Sequence[Any]] = None,
    clusters: Optional[Sequence[Any]] = None,
    feature_names: Optional[Sequence[str]] = None,
    non_psd_fallback: str = "shrink_to_gold",
) -> DSLOlsResult:
    """Debiased moment-equation OLS (Egami et al. 2023, 2026) with optional power tuning, FWL FE, and clusters."""
    if isinstance(lambda_weight, bool) or not math.isfinite(float(lambda_weight)):
        raise ValueError(f"lambda_weight must be a finite real number, got {lambda_weight!r}.")
    lam = float(lambda_weight)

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
        uniform_pi = bool(np.allclose(pi, float(n) / float(pop_n)))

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
            clusters=clusters,
            non_psd_fallback=non_psd_fallback,
            lambda_weight=lam,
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

    cl_inv, n_clusters_pop, cl_s_compact, n_clusters_s = _factorize_clusters_for_ols(
        clusters, idx, pop_n
    )
    st_s, st_pop_counts, st_samp_counts = _factorize_strata_for_ols(
        strata_all, idx, pop_n
    )

    pi_s = pi[idx]
    inv_pi_s = 1.0 / pi_s
    x_hat_s = x_hat[idx]
    y_hat_s = y_hat[idx]

    naive_coef, naive_se, _ = _ols_fit_hc1(
        x_hat,
        y_hat,
        fpc_factor=1.0,
        cluster_codes=cl_inv,
        n_clusters=n_clusters_pop,
    )
    fpc_scalar = max(0.0, 1.0 - n / float(pop_n)) if (fpc and uniform_pi) else 1.0
    if uniform_pi:
        gold_coef, gold_se, _ = _ols_fit_hc1(
            x_gold,
            y_gold,
            fpc_factor=fpc_scalar if fpc else 1.0,
            cluster_codes=cl_s_compact,
            n_clusters=n_clusters_s,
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
        if cl_s_compact is not None:
            g_cl = _sum_by_group(g_scores, cl_s_compact, n_clusters_s)
            g_meat = (
                (float(n_clusters_s) / float(n_clusters_s - 1))
                * (g_cl.T @ g_cl)
                / float(pop_n * pop_n)
            )
        else:
            g_meat = (g_scores.T @ g_scores) / float(pop_n * pop_n)
        g_cov = gw_inv @ g_meat @ gw_inv
        gold_se = np.sqrt(np.maximum(np.diag(g_cov), 0.0))

    gram_hat = (x_hat.T @ x_hat) / float(pop_n)
    b_hat = (x_hat.T @ y_hat) / float(pop_n)
    gram_gold_ipw = ((x_gold.T * inv_pi_s) @ x_gold) / float(pop_n)
    gram_gold_ipw = 0.5 * (gram_gold_ipw + gram_gold_ipw.T)
    b_gold_ipw = np.sum((x_gold * y_gold[:, None]) * inv_pi_s[:, None], axis=0) / float(pop_n)

    if not x_has_error and lam == 1.0:
        gram_tilde = 0.5 * (gram_hat + gram_hat.T)
        diff_y = (y_gold - y_hat_s) * inv_pi_s
        b_tilde = b_hat + (x_hat_s.T @ diff_y) / float(pop_n)
    else:
        gram_hat_ipw = ((x_hat_s.T * inv_pi_s) @ x_hat_s) / float(pop_n)
        gram_tilde = lam * (gram_hat - gram_hat_ipw) + gram_gold_ipw
        gram_tilde = 0.5 * (gram_tilde + gram_tilde.T)

        b_hat_ipw = np.sum((x_hat_s * y_hat_s[:, None]) * inv_pi_s[:, None], axis=0) / float(pop_n)
        b_tilde = lam * (b_hat - b_hat_ipw) + b_gold_ipw

    eigvals, eigvecs = np.linalg.eigh(gram_tilde)
    gram_min_eig = float(eigvals[0])
    max_abs_eig = float(max(1.0, np.max(np.abs(eigvals))))
    pd_tol = 1e-8 * max_abs_eig
    gram_is_pd = gram_min_eig > pd_tol

    fallback_used = False
    warning_msg: Optional[str] = None
    tau_used = 1.0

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

    eff_lam = tau_used * lam
    psi_hat_all = x_hat * (y_hat - x_hat @ coef)[:, None]
    psi_hat_s = psi_hat_all[idx]
    psi_gold_s = x_gold * (y_gold - x_gold @ coef)[:, None]
    d_s = psi_gold_s - eff_lam * psi_hat_s

    meat_fp = _compute_meat_fp(
        d_s,
        pop_n=pop_n,
        n=n,
        p=p,
        uniform_pi=uniform_pi,
        x_has_error=x_has_error or (eff_lam != 1.0),
        pi_s=pi_s,
        inv_pi_s=inv_pi_s,
        st_s=st_s,
        st_pop_counts=st_pop_counts,
        st_samp_counts=st_samp_counts,
        cl_s_compact=cl_s_compact,
        n_clusters_s=n_clusters_s,
    )

    cov_fp = gram_inv @ meat_fp @ gram_inv
    cov_fp = 0.5 * (cov_fp + cov_fp.T)
    se_fp = np.sqrt(np.maximum(np.diag(cov_fp), 0.0))

    psi_tilde = eff_lam * psi_hat_all.copy()
    psi_tilde[idx] += d_s * inv_pi_s[:, None]
    if cl_inv is not None:
        u_cl = _sum_by_group(psi_tilde, cl_inv, n_clusters_pop)
        meat_super = (
            (float(n_clusters_pop) / float(max(1, n_clusters_pop - 1)))
            * (u_cl.T @ u_cl)
            / float(pop_n * pop_n)
        )
    else:
        meat_super = (psi_tilde.T @ psi_tilde) / float(pop_n * pop_n)
    cov_super = gram_inv @ meat_super @ gram_inv
    cov_super = 0.5 * (cov_super + cov_super.T)
    se_super = np.sqrt(np.maximum(np.diag(cov_super), 0.0))

    cov_active = cov_fp if fpc else cov_super
    se_active = se_fp if fpc else se_super

    df = max(1, n_clusters_s - 1) if cl_s_compact is not None else max(1, n - p)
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
        n_clusters=n_clusters_s,
        lambda_weight=lam,
    )


def _iv_fit_2sls_hc1(
    x_mat: np.ndarray,
    y: np.ndarray,
    z_mat: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    fpc_factor: float = 1.0,
    cluster_codes: Optional[np.ndarray] = None,
    n_clusters: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard (optionally weighted) 2SLS fit with HC1 or CR1 cluster-robust covariance."""
    n, p = x_mat.shape
    if weights is None:
        m_zz = (z_mat.T @ z_mat) / float(n)
        m_zx = (z_mat.T @ x_mat) / float(n)
        m_zy = (z_mat.T @ y) / float(n)
    else:
        w_sum = float(np.sum(weights))
        w_norm = weights * (float(n) / max(w_sum, 1e-15))
        m_zz = ((z_mat.T * w_norm) @ z_mat) / float(n)
        m_zx = ((z_mat.T * w_norm) @ x_mat) / float(n)
        m_zy = ((z_mat.T * w_norm) @ y) / float(n)
    m_zz = 0.5 * (m_zz + m_zz.T)
    try:
        w_mat = np.linalg.inv(m_zz)
    except np.linalg.LinAlgError:
        w_mat = np.linalg.pinv(m_zz)

    b_proj = m_zx.T @ w_mat  # (p, L)
    a_mat = b_proj @ m_zx  # (p, p)
    a_mat = 0.5 * (a_mat + a_mat.T)
    rhs = b_proj @ m_zy
    try:
        coef = np.linalg.solve(a_mat, rhs)
        a_inv = np.linalg.inv(a_mat)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(a_mat, rhs, rcond=None)[0]
        a_inv = np.linalg.pinv(a_mat)

    resid = y - x_mat @ coef
    z_proj = z_mat @ b_proj.T  # (n, p)
    scores = z_proj * resid[:, None]
    if weights is not None:
        w_sum = float(np.sum(weights))
        w_norm = weights * (float(n) / max(w_sum, 1e-15))
        scores = scores * w_norm[:, None]

    if cluster_codes is not None and n_clusters >= 2:
        cl_scores = _sum_by_group(scores, cluster_codes, n_clusters)
        cr1_scale = (float(n_clusters) / float(n_clusters - 1)) * (
            float(n - 1) / float(max(1, n - p))
        )
        meat = ((cl_scores.T @ cl_scores) / float(n)) * cr1_scale
    else:
        df_scale = float(n) / float(max(1, n - p))
        meat = ((scores.T @ scores) / float(n)) * df_scale
    cov = fpc_factor * (a_inv @ meat @ a_inv) / float(n)
    cov = 0.5 * (cov + cov.T)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return coef, se, cov


def dsl_iv_2sls(
    X_all: Sequence[Any],
    y_all_hat: Sequence[float],
    Z_inst: Sequence[Any],
    y_gold_sampled: Optional[Sequence[float]],
    sampled_idx: Sequence[int],
    X_gold_sampled: Optional[Sequence[Any]] = None,
    pi_all: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
    *,
    add_intercept: bool = True,
    lambda_weight: float = 1.0,
    fpc: bool = True,
    strata_all: Optional[Sequence[Any]] = None,
    clusters: Optional[Sequence[Any]] = None,
    feature_names: Optional[Sequence[str]] = None,
) -> DSLIvResult:
    """Debiased 2SLS/IV moment estimation with exact external instruments ``Z_inst``.

    Supports compressed outcomes (``y_gold_sampled``), compressed endogenous or
    exogenous regressors (``X_gold_sampled``), or both, for both just-identified
    (``L == p``) and over-identified (``L > p``) instrument matrices. Because
    ``Z_inst`` is exact on all ``N`` documents, both ``M_ZX`` and ``M_Zy`` are
    linear in the compressed variables (zero quadratic bias and guaranteed PSD
    2SLS Gram ``M_ZX^T (Z^T Z / N)^{-1} M_ZX``).
    """
    if isinstance(lambda_weight, bool) or not math.isfinite(float(lambda_weight)):
        raise ValueError(f"lambda_weight must be a finite real number, got {lambda_weight!r}.")
    lam = float(lambda_weight)

    x_hat_raw = _as_2d_design(X_all, "X_all")
    z_raw = _as_2d_design(Z_inst, "Z_inst")
    y_hat = np.asarray(y_all_hat, dtype=float)
    idx = np.asarray(sampled_idx, dtype=int)

    pop_n = int(y_hat.size)
    if x_hat_raw.shape[0] != pop_n:
        raise ValueError(
            f"X_all has {x_hat_raw.shape[0]} rows, expected N={pop_n} to match y_all_hat."
        )
    if z_raw.shape[0] != pop_n:
        raise ValueError(
            f"Z_inst has {z_raw.shape[0]} rows, expected N={pop_n} to match y_all_hat."
        )
    if y_hat.ndim != 1 or not np.all(np.isfinite(y_hat)):
        raise ValueError("y_all_hat must be a 1D sequence of finite values.")
    if idx.ndim != 1 or idx.size < 2 or idx.size > pop_n:
        raise ValueError(f"sampled_idx must be 1D with 2 <= n <= N={pop_n}.")
    if np.any(idx < 0) or np.any(idx >= pop_n) or np.unique(idx).size != idx.size:
        raise ValueError("sampled_idx must contain unique indices in [0, N-1].")
    if not math.isfinite(float(alpha)) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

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
    if add_intercept:
        x_hat = np.column_stack([np.ones(pop_n, dtype=float), x_hat_raw])
        x_gold = np.column_stack([np.ones(n, dtype=float), x_gold_raw])
        z_mat = np.column_stack([np.ones(pop_n, dtype=float), z_raw])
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
        z_mat = z_raw.copy()
        if feature_names is None:
            names = tuple(f"x{j}" for j in range(k_raw))
        else:
            if len(feature_names) != k_raw:
                raise ValueError(
                    f"feature_names length {len(feature_names)} != X columns {k_raw}."
                )
            names = tuple(str(nm) for nm in feature_names)

    p = int(x_hat.shape[1])
    n_inst = int(z_mat.shape[1])
    if n_inst < p:
        raise ValueError(
            f"Under-identified 2SLS system: number of instruments L={n_inst} < parameters p={p}."
        )
    if n <= p:
        raise ValueError(
            f"Gold sample size n={n} must exceed number of regression parameters p={p}."
        )

    if pi_all is None:
        pi = np.full(pop_n, n / float(pop_n), dtype=float)
        uniform_pi = True
    else:
        pi = np.asarray(pi_all, dtype=float)
        if pi.shape != (pop_n,) or not np.all(np.isfinite(pi)) or np.any(pi <= 0.0) or np.any(pi > 1.0):
            raise ValueError("pi_all must be a length-N finite array with values in (0, 1].")
        uniform_pi = bool(np.allclose(pi, float(n) / float(pop_n)))

    cl_inv, n_clusters_pop, cl_s_compact, n_clusters_s = _factorize_clusters_for_ols(
        clusters, idx, pop_n
    )
    st_s, st_pop_counts, st_samp_counts = _factorize_strata_for_ols(
        strata_all, idx, pop_n
    )

    pi_s = pi[idx]
    inv_pi_s = 1.0 / pi_s
    x_hat_s = x_hat[idx]
    y_hat_s = y_hat[idx]
    z_s = z_mat[idx]

    naive_coef, naive_se, _ = _iv_fit_2sls_hc1(
        x_hat,
        y_hat,
        z_mat,
        fpc_factor=1.0,
        cluster_codes=cl_inv,
        n_clusters=n_clusters_pop,
    )
    fpc_scalar = max(0.0, 1.0 - n / float(pop_n)) if (fpc and uniform_pi) else 1.0
    if uniform_pi:
        gold_coef, gold_se, _ = _iv_fit_2sls_hc1(
            x_gold,
            y_gold,
            z_s,
            fpc_factor=fpc_scalar if fpc else 1.0,
            cluster_codes=cl_s_compact,
            n_clusters=n_clusters_s,
        )
    else:
        gold_coef, gold_se, _ = _iv_fit_2sls_hc1(
            x_gold,
            y_gold,
            z_s,
            weights=inv_pi_s,
            fpc_factor=1.0,
            cluster_codes=cl_s_compact,
            n_clusters=n_clusters_s,
        )

    m_zz = (z_mat.T @ z_mat) / float(pop_n)
    m_zz = 0.5 * (m_zz + m_zz.T)
    try:
        w_mat = np.linalg.inv(m_zz)
    except np.linalg.LinAlgError:
        w_mat = np.linalg.pinv(m_zz)

    m_zx_hat = (z_mat.T @ x_hat) / float(pop_n)
    m_zy_hat = (z_mat.T @ y_hat) / float(pop_n)
    m_zx_gold = ((z_s.T * inv_pi_s) @ x_gold) / float(pop_n)
    m_zy_gold = ((z_s.T * inv_pi_s) @ y_gold) / float(pop_n)
    m_zx_hat_s = ((z_s.T * inv_pi_s) @ x_hat_s) / float(pop_n)
    m_zy_hat_s = ((z_s.T * inv_pi_s) @ y_hat_s) / float(pop_n)

    if not x_has_error and lam == 1.0:
        m_zx_tilde = m_zx_hat
    else:
        m_zx_tilde = lam * (m_zx_hat - m_zx_hat_s) + m_zx_gold

    if not y_has_error and lam == 1.0:
        m_zy_tilde = m_zy_hat
    else:
        m_zy_tilde = lam * (m_zy_hat - m_zy_hat_s) + m_zy_gold

    b_proj = m_zx_tilde.T @ w_mat  # (p, L)
    a_mat = b_proj @ m_zx_tilde  # (p, p)
    a_mat = 0.5 * (a_mat + a_mat.T)
    rhs = b_proj @ m_zy_tilde
    try:
        coef = np.linalg.solve(a_mat, rhs)
        a_inv = np.linalg.inv(a_mat)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(a_mat, rhs, rcond=None)[0]
        a_inv = np.linalg.pinv(a_mat)

    z_proj_all = z_mat @ b_proj.T  # (N, p)
    z_proj_s = z_proj_all[idx]
    psi_hat_all = z_proj_all * (y_hat - x_hat @ coef)[:, None]
    psi_hat_s = psi_hat_all[idx]
    psi_gold_s = z_proj_s * (y_gold - x_gold @ coef)[:, None]
    d_s = psi_gold_s - lam * psi_hat_s

    meat_fp = _compute_meat_fp(
        d_s,
        pop_n=pop_n,
        n=n,
        p=p,
        uniform_pi=uniform_pi,
        x_has_error=True,
        pi_s=pi_s,
        inv_pi_s=inv_pi_s,
        st_s=st_s,
        st_pop_counts=st_pop_counts,
        st_samp_counts=st_samp_counts,
        cl_s_compact=cl_s_compact,
        n_clusters_s=n_clusters_s,
    )
    cov_fp = a_inv @ meat_fp @ a_inv
    cov_fp = 0.5 * (cov_fp + cov_fp.T)
    se_fp = np.sqrt(np.maximum(np.diag(cov_fp), 0.0))

    psi_tilde = lam * psi_hat_all.copy()
    psi_tilde[idx] += d_s * inv_pi_s[:, None]
    if cl_inv is not None:
        u_cl = _sum_by_group(psi_tilde, cl_inv, n_clusters_pop)
        meat_super = (
            (float(n_clusters_pop) / float(max(1, n_clusters_pop - 1)))
            * (u_cl.T @ u_cl)
            / float(pop_n * pop_n)
        )
    else:
        meat_super = (psi_tilde.T @ psi_tilde) / float(pop_n * pop_n)
    cov_super = a_inv @ meat_super @ a_inv
    cov_super = 0.5 * (cov_super + cov_super.T)
    se_super = np.sqrt(np.maximum(np.diag(cov_super), 0.0))

    cov_active = cov_fp if fpc else cov_super
    se_active = se_fp if fpc else se_super

    df = max(1, n_clusters_s - 1) if cl_s_compact is not None else max(1, n - p)
    z_crit = float(norm_ppf(1.0 - alpha / 2.0))
    t_crit = float(t_ppf(1.0 - alpha / 2.0, df=df))

    ci_normal = np.column_stack([coef - z_crit * se_active, coef + z_crit * se_active])
    ci_t = np.column_stack([coef - t_crit * se_active, coef + t_crit * se_active])
    gold_ci_normal = np.column_stack([gold_coef - z_crit * gold_se, gold_coef + z_crit * gold_se])
    gold_ci_t = np.column_stack([gold_coef - t_crit * gold_se, gold_coef + t_crit * gold_se])

    with np.errstate(divide="ignore", invalid="ignore"):
        var_ratio = np.where(gold_se > 0.0, (se_active ** 2) / (gold_se ** 2), np.nan)
        label_savings = 1.0 - var_ratio

    return DSLIvResult(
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
        n=n,
        N=pop_n,
        p=p,
        n_instruments=n_inst,
        overidentified=bool(n_inst > p),
        df=df,
        alpha=float(alpha),
        n_clusters=n_clusters_s,
        lambda_weight=lam,
    )


def gold_sample_size(
    S_e_sq: float,
    N: int,
    target_se: Optional[float] = None,
    target_me: Optional[float] = None,
    alpha: float = 0.05,
    *,
    S_y_sq: Optional[float] = None,
    sigma_gold_sq: float = 0.0,
    reliability: Optional[float] = None,
) -> GoldSampleSizeResult:
    """Finite-population SRSWOR gold sample-size and precision calculator.

    Optional ``sigma_gold_sq`` (average per-unit gold-label measurement variance
    ``sigma_gold^2 >= 0``) or ``reliability`` (``rho_rel in (0, 1]``) reports
    the maximum achievable label savings ``max_achievable_savings = rho_rel``
    and the irreducible latent-truth variance floor
    ``latent_variance_floor = sigma_gold_sq / N``.
    """
    if S_e_sq < 0.0:
        raise ValueError(f"S_e_sq must be non-negative, got {S_e_sq!r}.")
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)) or N < 2:
        raise ValueError(f"N must be an integer >= 2, got {N!r}.")
    if (target_se is None) == (target_me is None):
        raise ValueError("Specify exactly one of target_se or target_me.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")
    if isinstance(sigma_gold_sq, bool) or not math.isfinite(float(sigma_gold_sq)) or float(sigma_gold_sq) < 0.0:
        raise ValueError(f"sigma_gold_sq must be finite and >= 0, got {sigma_gold_sq!r}.")
    if reliability is not None:
        if (
            isinstance(reliability, bool)
            or not math.isfinite(float(reliability))
            or not (0.0 < float(reliability) <= 1.0)
        ):
            raise ValueError(f"reliability must lie in (0, 1], got {reliability!r}.")
        if float(sigma_gold_sq) > 0.0:
            raise ValueError("Specify at most one of sigma_gold_sq (> 0) or reliability.")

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

    if reliability is not None:
        rho_rel: Optional[float] = float(reliability)
        eff_sigma_gold_sq = (
            float((1.0 - rho_rel) * float(S_y_sq)) if S_y_sq is not None else 0.0
        )
    else:
        eff_sigma_gold_sq = float(sigma_gold_sq)
        if S_y_sq is not None and float(S_y_sq) > 0.0:
            rho_rel = float(max(0.0, 1.0 - eff_sigma_gold_sq / float(S_y_sq)))
        elif eff_sigma_gold_sq == 0.0:
            rho_rel = 1.0
        else:
            rho_rel = None

    latent_floor = float(eff_sigma_gold_sq / float(pop_n))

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
        sigma_gold_sq=eff_sigma_gold_sq,
        reliability=rho_rel,
        max_achievable_savings=rho_rel,
        latent_variance_floor=latent_floor,
    )


gold_sample_size_calculator = gold_sample_size


def dsl_ppipp_estimate(
    y_hat_all: Sequence[float],
    y_gold_sampled: Sequence[float],
    sampled_idx: Sequence[int],
    *,
    strata_all: Optional[Sequence[Any]] = None,
    alpha: float = 0.05,
    power_tune: bool = False,
    clip_lambda: bool = True,
    crossfit: bool = True,
    n_folds: int = 5,
    seed: Optional[int] = 0,
) -> Union[PowerTunedPPIResult, StratifiedDifferenceResult]:
    """Convenience entry point for design-based PPI++ or stratified DSL inference.

    When ``crossfit=True`` inside Monte Carlo loops where ``sampled_idx`` is
    sorted, pass ``seed=None`` or a fresh per-draw ``seed`` to preserve exact
    fold-assignment exchangeability.
    """
    if strata_all is not None:
        return stratified_difference_estimate(
            y_hat_all,
            strata_all,
            y_gold_sampled,
            sampled_idx,
            alpha=alpha,
            power_tune=power_tune,
            crossfit=crossfit,
            clip_lambda=clip_lambda,
            n_folds=n_folds,
            seed=seed,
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
    "DSLIvResult",
    "DSLOlsResult",
    "DifferenceEstimateResult",
    "GoldSampleSizeResult",
    "PostStratifiedContrastResult",
    "PowerTunedPPIResult",
    "StratifiedDifferenceResult",
    "StratumAllocationResult",
    "allocate_disagreement_strata",
    "allocate_group_stratified_sample",
    "difference_estimate_srswor",
    "dsl_iv_2sls",
    "dsl_ols_regression",
    "dsl_ppipp_estimate",
    "gold_sample_size",
    "gold_sample_size_calculator",
    "post_stratified_subgroup_contrast",
    "power_tuned_ppi_srswor",
    "stratified_difference_estimate",
    "subgroup_contrast_srswor",
]
