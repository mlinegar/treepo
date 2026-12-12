"""Unit tests for core-light ``treepo._math_stats``, ``treepo.audit``, and ``treepo.dsl``."""

from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from treepo._math_stats import (
    beta_ppf,
    norm_cdf,
    norm_ppf,
    regularized_incomplete_beta,
    t_cdf,
    t_ppf,
)
from treepo.audit import (
    CallNode,
    clopper_pearson_upper,
    compute_first_exit_indicators,
    cross_tree_disagreement_bound,
    detection_ucl,
    empirical_bernstein_ucl,
    hoeffding_ucl,
    ht_document_failure_total,
    sample_tree_call_audit,
    wsr_betting_ucl,
    zero_failure_minimax_floor,
)
from treepo.dsl import (
    allocate_disagreement_strata,
    allocate_group_stratified_sample,
    difference_estimate_srswor,
    dsl_ols_regression,
    dsl_ppipp_estimate,
    gold_sample_size,
    power_tuned_ppi_srswor,
    stratified_difference_estimate,
    subgroup_contrast_srswor,
)


def test_audit_and_dsl_imports_keep_heavy_modules_lazy() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = """
import json
import sys
import treepo.audit
import treepo.dsl
heavy = ["datasets", "dspy", "openai", "pandas", "peft", "scipy", "sentence_transformers", "sklearn", "torch", "transformers", "trl", "vllm"]
print(json.dumps({name: name in sys.modules for name in heavy}, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    loaded = json.loads(proc.stdout)
    assert all(not flag for flag in loaded.values()), loaded


def test_math_stats_round_trip_and_optional_scipy_parity() -> None:
    assert norm_ppf(0.5) == 0.0
    assert norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-12)
    assert norm_ppf(0.025) == pytest.approx(-1.959963984540054, abs=1e-12)
    assert norm_cdf(norm_ppf(0.999)) == pytest.approx(0.999, abs=1e-12)

    for nu in (0.5, 1.0, 2.0, 5.5, 24.0, 49.0, 1000.0, 1e6):
        for q in (0.01, 0.025, 0.1, 0.5, 0.9, 0.975, 0.99):
            val = t_ppf(q, nu)
            assert t_cdf(val, nu) == pytest.approx(q, abs=1e-10)

    for n in (1, 10, 29, 379):
        for x in (1, min(5, n - 1)):
            if 0 < x < n:
                p = beta_ppf(0.95, x + 1, n - x)
                assert regularized_incomplete_beta(p, x + 1, n - x) == pytest.approx(0.95, abs=1e-11)

    try:
        from scipy import stats as sp_stats
    except ImportError:
        return

    for q in (0.01, 0.025, 0.95, 0.975, 0.995):
        assert norm_ppf(q) == pytest.approx(float(sp_stats.norm.ppf(q)), abs=1e-10)
    for nu in (1.0, 2.0, 7.3, 24.0, 49.0, 234.0):
        # Exact Cauchy quantile cot(pi/40) is accurate to ~1e-15 while scipy's
        # Cephes stdtri at df=1 differs by ~2.6e-10 (~2e-11 relative).
        assert t_ppf(0.975, nu) == pytest.approx(
            float(sp_stats.t.ppf(0.975, df=nu)), rel=1e-10, abs=1e-10
        )
    for x, n in ((1, 10), (5, 29), (3, 379)):
        assert beta_ppf(0.95, x + 1, n - x) == pytest.approx(
            float(sp_stats.beta.ppf(0.95, x + 1, n - x)), abs=1e-10
        )


def test_first_exit_pathwise_identity_and_repaired_tree() -> None:
    # Leaf 0 fails, leaf 1 succeeds, root merge accidentally repairs back to sufficient.
    nodes = [
        CallNode("leaf_0", sufficient=False),
        CallNode("leaf_1", sufficient=True),
        CallNode("root", sufficient=True, children=("leaf_0", "leaf_1"), is_root=True),
    ]
    res = compute_first_exit_indicators(nodes)
    assert res.pathwise_identity_holds is True
    assert res.root_sufficient is True
    assert res.repaired_after_failure is True
    assert res.f_leaf == 1
    assert res.f_merge == 0
    assert res.f_total == 1
    assert res.eligible_indicators["root"] == 0
    assert res.v_indicators["leaf_0"] == 1
    assert res.v_indicators["root"] == 0

    # Both leaves sufficient, root merge fails -> merge first-exit = 1
    nodes2 = [
        CallNode("leaf_0", sufficient=True),
        CallNode("leaf_1", sufficient=True),
        CallNode("root", sufficient=False, children=("leaf_0", "leaf_1"), is_root=True),
    ]
    res2 = compute_first_exit_indicators(nodes2)
    assert res2.root_insufficient == 1
    assert res2.f_leaf == 0
    assert res2.f_merge == 1
    assert res2.f_total == 1
    assert res2.pathwise_identity_holds is True


def test_ht_document_failure_total_and_uncovered_bias() -> None:
    v = [1, 0, 1, 0]
    sampled = [True, True, False, False]
    rho = [0.5, 0.5, 0.0, 0.5]
    res = ht_document_failure_total(v, sampled, rho)
    assert res.f_hat == pytest.approx(2.0)
    assert res.n_uncovered == 1
    assert res.uncovered_indices == (2,)
    assert res.prop1_bias == pytest.approx(-1.0)
    assert res.true_total == pytest.approx(2.0)


def test_audit_ucls_and_disagreement_bound() -> None:
    assert clopper_pearson_upper(0, 29, alpha=0.05) == pytest.approx(1.0 - 0.05 ** (1.0 / 29.0))
    assert clopper_pearson_upper(0, 29, alpha=0.05) < 0.10
    assert clopper_pearson_upper(0, 28, alpha=0.05) >= 0.10
    assert detection_ucl(0, 379, rho_min=10.0 / 127.0, alpha=0.05) < 0.10
    assert zero_failure_minimax_floor(64.0, 1916, alpha=0.05) < 0.10

    zeros = np.zeros(200)
    h = hoeffding_ucl(zeros, kappa=10.0, alpha=0.05)
    eb = empirical_bernstein_ucl(zeros, upper_bound=10.0, alpha=0.05)
    wsr = wsr_betting_ucl(zeros, upper_bound=10.0, alpha=0.05)
    assert 0.0 < wsr < eb < h

    wsr_fp = wsr_betting_ucl(np.zeros(20), upper_bound=1.0, alpha=0.05, population_size=20)
    assert wsr_fp == 0.0

    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([1.0, 3.5, 3.0, 4.0, 7.0])
    diag = cross_tree_disagreement_bound(a, b, eps=0.5, n_boot=500, seed=7)
    # |a - b| = [0, 1.5, 0, 0, 2.0]; > 2*0.5=1.0 on 2/5 -> rate=0.4, lb=0.2
    assert diag.disagreement_rate == pytest.approx(0.4)
    assert diag.lower_bound == pytest.approx(0.2)
    assert diag.ci_low <= diag.lower_bound <= diag.ci_high


def test_sample_tree_call_audit_logs_exact_propensities(tmp_path: Path) -> None:
    rows = []
    for doc_idx in range(3):
        for node_idx in range(7):
            rows.append(
                {
                    "doc_id": f"doc_{doc_idx}",
                    "tree_id": f"doc_{doc_idx}",
                    "node_id": f"node_{node_idx}",
                    "call_kind": "leaf" if node_idx < 4 else "merge",
                    "is_root": node_idx == 6,
                }
            )
    sample = sample_tree_call_audit(rows, n_calls=3, seed=42)
    assert sample.n_docs == 3
    assert sample.n_total_calls == 21
    assert sample.n_sampled_calls == 9
    assert sample.rho_min == pytest.approx(3.0 / 7.0)
    assert all(r["inclusion_prob"] == pytest.approx(3.0 / 7.0) for r in sample.rows)

    jsonl_path = tmp_path / "call_audit.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    from_file = sample_tree_call_audit(jsonl_path, n_calls=3, seed=42)
    assert [r["node_id"] for r in from_file.sampled_rows] == [
        r["node_id"] for r in sample.sampled_rows
    ]


def test_dsl_srswor_and_crossfit_ppi_exact_zero_finite_pop_bias() -> None:
    # Small-N exhaustive SRSWOR enumeration: verify exact zero finite-pop bias
    # for both plain difference and K-fold cross-fit PPI++. Enumerating ordered
    # SRSWOR draws ensures every training fold is itself an exact SRSWOR from U.
    y_true = np.array([1.2, 2.5, 1.8, 4.1, 3.3, 5.0])
    y_hat = np.array([1.0, 2.2, 2.4, 3.8, 3.5, 4.6])
    true_mean = float(np.mean(y_true))
    pop_n = len(y_true)
    n = 4

    dsl_ests = []
    ppi_cf_ests = []
    for perm in itertools.permutations(range(pop_n), n):
        idx = list(perm)
        d_res = difference_estimate_srswor(y_hat, y_true[idx], idx)
        p_res = power_tuned_ppi_srswor(
            y_hat, y_true[idx], idx, crossfit=True, n_folds=2, seed=0
        )
        dsl_ests.append(d_res.estimate)
        ppi_cf_ests.append(p_res.estimate)

    assert float(np.mean(dsl_ests)) == pytest.approx(true_mean, abs=1e-12)
    assert float(np.mean(ppi_cf_ests)) == pytest.approx(true_mean, abs=1e-12)


def test_dsl_subgroup_stratified_and_ols_workflows() -> None:
    rng = np.random.default_rng(123)
    pop_n = 120
    x_true = rng.normal(size=(pop_n, 2))
    groups = np.repeat(np.arange(6), 20)
    fe_effects = np.linspace(-1.0, 1.0, 6)[groups]
    y_true = 1.5 + 2.0 * x_true[:, 0] - 0.8 * x_true[:, 1] + fe_effects + rng.normal(scale=0.3, size=pop_n)
    y_hat = y_true + 0.4 + rng.normal(scale=0.25, size=pop_n)
    x_hat = x_true + rng.normal(scale=0.2, size=x_true.shape)

    disagree = np.abs(y_hat - y_true) + 0.1
    alloc = allocate_disagreement_strata(disagree, n_total=36, n_strata=3, pi_min=0.1)
    assert sum(alloc.allocations.values()) == 36
    assert alloc.pi_min_realized >= 0.1 - 1e-12
    idx = alloc.sample_indices(rng)
    assert idx.size == 36

    strat = stratified_difference_estimate(y_hat, alloc.strata_all, y_true[idx], idx)
    assert strat.df_satterthwaite >= 1.0
    assert strat.ci_t[0] < strat.estimate < strat.ci_t[1]

    # Convenience wrapper routes stratified and unstratified cleanly
    wrapped_strat = dsl_ppipp_estimate(
        y_hat, y_true[idx], idx, strata_all=alloc.strata_all
    )
    assert wrapped_strat.estimate == pytest.approx(strat.estimate)

    srswor_idx = np.sort(rng.choice(pop_n, size=40, replace=False))
    sub = subgroup_contrast_srswor(
        y_hat, groups < 3, groups >= 3, y_true[srswor_idx], srswor_idx
    )
    assert math.isfinite(sub.estimate) and sub.se > 0.0

    # Case A outcome OLS
    res_a = dsl_ols_regression(
        x_true, y_hat, y_true[srswor_idx], srswor_idx, feature_names=("x0", "x1")
    )
    assert res_a.case == "outcome"
    assert res_a.feature_names == ("intercept", "x0", "x1")
    assert res_a.coef.shape == (3,)

    # Case B covariate OLS with FWL fixed effects & group-stratified sample
    g_alloc = allocate_group_stratified_sample(groups, n_total=48, min_per_group=4)
    g_idx = g_alloc.sample_indices(rng)
    res_b_fe = dsl_ols_regression(
        x_hat,
        y_true,
        y_gold_sampled=None,
        sampled_idx=g_idx,
        X_gold_sampled=x_true[g_idx],
        pi_all=g_alloc.pi_all(),
        strata_all=g_alloc.strata_all,
        fe_groups=groups,
        feature_names=("x0", "x1"),
    )
    assert res_b_fe.case == "covariate"
    assert res_b_fe.n_fe_groups == 6
    assert res_b_fe.coef.shape == (2,)
    assert np.all(np.isfinite(res_b_fe.se))

    # Gold sample-size calculator
    ss = gold_sample_size(S_e_sq=0.25, N=235, target_se=0.05, S_y_sq=1.0)
    assert 2 <= ss.n_required <= ss.n_required_t <= 235
    assert ss.labels_saved is not None and ss.labels_saved > 0


def test_def09_def10_def11_def13_def14_adversarial_qc_regressions() -> None:
    # DEF-10: lower-tail norm_ppf and t_ppf avoid (1 - q) cancellation down to 1e-100
    for q in (5e-9, 1e-12, 1e-16, 1e-20, 1e-100):
        z = norm_ppf(q)
        assert math.isfinite(z) and z < 0.0
    assert norm_ppf(1e-20) == pytest.approx(-9.262340089798409, abs=1e-12)
    assert t_ppf(1e-12, 7.0) < -50.0 and math.isfinite(t_ppf(1e-12, 7.0))
    try:
        from scipy import stats as sp_stats
    except ImportError:
        sp_stats = None
    if sp_stats is not None:
        for q in (5e-9, 1e-16, 1e-20):
            assert norm_ppf(q) == pytest.approx(float(sp_stats.norm.ppf(q)), abs=1e-12)
        for q in (1e-8, 1e-12):
            assert t_ppf(q, 7.0) == pytest.approx(
                float(sp_stats.t.ppf(q, df=7.0)), rel=1e-10, abs=1e-10
            )

    # DEF-11: WSR betting finite-population deterministic ceiling cap
    assert wsr_betting_ucl([0.0, 0.0, 0.0, 0.0], upper_bound=1.0, population_size=5) <= 0.2 + 1e-12
    assert wsr_betting_ucl([1.0, 0.0], upper_bound=1.0, population_size=3) <= (2.0 / 3.0) + 1e-12
    assert wsr_betting_ucl([0.0, 1.0], upper_bound=1.0, population_size=3) <= (2.0 / 3.0) + 1e-12

    # DEF-09: power_tuned_ppi_srswor accepts seed=None and is unbiased on sorted idx with varying seeds
    rng = np.random.default_rng(123)
    y_true = np.linspace(0.0, 10.0, 8) ** 2
    y_hat = y_true + np.array([-1.0, 2.0, -0.5, 1.5, -2.0, 0.5, 1.0, -1.5])
    # Smoke check seed=None on sorted idx
    res_none = power_tuned_ppi_srswor(
        y_hat, y_true[[0, 2, 4, 6]], [0, 2, 4, 6], crossfit=True, n_folds=2, seed=None
    )
    assert math.isfinite(res_none.estimate)
    # Repeated sorted draws with per-draw seed have unbiased mean
    ests = []
    for rep in range(400):
        idx = np.sort(rng.choice(8, size=4, replace=False))
        r = power_tuned_ppi_srswor(y_hat, y_true[idx], idx, crossfit=True, n_folds=2, seed=rep)
        ests.append(r.estimate)
    assert abs(float(np.mean(ests)) - float(np.mean(y_true))) < 0.8

    # DEF-13: non-finite (+/-inf / NaN) inputs rejected loudly across audit & dsl
    with pytest.raises(ValueError):
        hoeffding_ucl([0.0, 1.0], kappa=float("inf"))
    with pytest.raises(ValueError):
        hoeffding_ucl([0.0, float("inf")], kappa=2.0)
    with pytest.raises(ValueError):
        empirical_bernstein_ucl([0.0, 1.0], upper_bound=float("inf"))
    with pytest.raises(ValueError):
        wsr_betting_ucl([0.0, 1.0], upper_bound=float("inf"))
    with pytest.raises(ValueError):
        zero_failure_minimax_floor(float("inf"), n=10)
    with pytest.raises(ValueError):
        cross_tree_disagreement_bound([0.0, float("inf")], [0.0, 1.0], eps=0.5)
    with pytest.raises(ValueError):
        ht_document_failure_total([0.0, float("inf")], [True, True], [1.0, 1.0])
    with pytest.raises(ValueError):
        difference_estimate_srswor([0.0, 1.0, float("inf"), 2.0], [0.0, 1.0], [0, 1])
    with pytest.raises(ValueError):
        allocate_disagreement_strata([0.1, float("inf"), 0.2, 0.3], n_total=4, n_strata=2)
    with pytest.raises(ValueError):
        dsl_ols_regression(
            np.array([[1.0], [2.0], [float("inf")], [4.0]]),
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0],
            [0, 1],
        )

    # DEF-14: compute_first_exit_indicators rejects duplicate child edges
    with pytest.raises(ValueError, match="duplicate child"):
        compute_first_exit_indicators(
            [
                CallNode("l0", sufficient=True),
                CallNode("r", sufficient=True, children=("l0", "l0"), is_root=True),
            ]
        )


def test_math_stats_high_precision_across_tails_and_df() -> None:
    # Exact symmetry across dyadic tails (where 1.0 - tail is exact in float64)
    for tail in (1e-100, 1e-50, 1e-20, 1e-12, 1e-6, 1e-3, 0.02425, 0.25, 0.499999):
        z_lo = norm_ppf(tail)
        assert z_lo < 0.0 and math.isfinite(z_lo)
    for k in (2, 4, 8, 16, 32, 48):
        tail = 2.0 ** (-k)
        assert norm_ppf(tail) == pytest.approx(-norm_ppf(1.0 - tail), rel=1e-14, abs=1e-14)

    # Roundtrip consistency for Student-t across df in [1, 1e6]
    for df in (1.0, 1.5, 2.0, 3.0, 10.0, 99.0, 500.0, 1e4, 1e5, 1e6):
        for q in (1e-12, 1e-6, 0.025, 0.49999, 0.5, 0.50001, 0.975, 1.0 - 1e-6):
            t_val = t_ppf(q, df)
            assert math.isfinite(t_val)
            if q == 0.5:
                assert t_val == 0.0
            else:
                cdf_val = t_cdf(t_val, df)
                assert cdf_val == pytest.approx(q, rel=1e-10, abs=1e-12)

    # Large-n small-x Clopper--Pearson precision (no lgamma cancellation):
    # x=1, n=1_000_001 -> Beta(2, 1_000_000) quantile at 0.95
    p_hi = clopper_pearson_upper(1, 1_000_001, alpha=0.05)
    assert p_hi == pytest.approx(4.74385089440848e-06, rel=1e-11)


def test_fwl_algebraic_pairwise_matches_naive_double_sum() -> None:
    from treepo.dsl import _factorize_strata_for_ols, _pairwise_inv_pi_apply

    rng = np.random.default_rng(2026)
    pop_n, n, g_cnt, k = 240, 80, 6, 3
    fe = rng.integers(0, g_cnt, size=pop_n)
    e_s = rng.normal(size=(n, k))
    r_s = rng.normal(size=n)
    v_pack = np.column_stack([e_s, r_s])

    def naive_apply(
        v_mat: np.ndarray,
        idx_arr: np.ndarray,
        g_s_arr: np.ndarray,
        pi_s_arr: np.ndarray,
        uniform_pi: bool,
        strata_arr: np.ndarray | None,
    ) -> np.ndarray:
        out = np.zeros_like(v_mat)
        if strata_arr is not None:
            st_pop = {h: int(np.sum(strata_arr == h)) for h in set(strata_arr.tolist())}
            st_samp = {h: int(np.sum(strata_arr[idx_arr] == h)) for h in st_pop}
        for a in range(idx_arr.size):
            for b in range(idx_arr.size):
                if a == b or g_s_arr[a] != g_s_arr[b]:
                    continue
                if strata_arr is not None:
                    sa, sb = strata_arr[idx_arr[a]], strata_arr[idx_arr[b]]
                    if sa == sb and st_samp[sa] >= 2 and st_pop[sa] >= 2:
                        pi_ab = (st_samp[sa] * (st_samp[sa] - 1.0)) / (
                            st_pop[sa] * (st_pop[sa] - 1.0)
                        )
                    else:
                        pi_ab = pi_s_arr[a] * pi_s_arr[b]
                elif uniform_pi:
                    pi_ab = (idx_arr.size * (idx_arr.size - 1.0)) / (pop_n * (pop_n - 1.0))
                else:
                    pi_ab = pi_s_arr[a] * pi_s_arr[b]
                out[a] += (1.0 / max(pi_ab, 1e-15)) * v_mat[b]
        return out

    idx = np.sort(rng.choice(pop_n, size=n, replace=False))

    # 1. Uniform SRSWOR
    pi_u = np.full(pop_n, n / float(pop_n))
    u_fast = _pairwise_inv_pi_apply(
        v_pack, fe[idx], g_cnt, 1.0 / pi_u[idx],
        pop_n=pop_n, n=n, uniform_pi=True,
        st_s=None, st_pop_counts=None, st_samp_counts=None,
    )
    u_ref = naive_apply(v_pack, idx, fe[idx], pi_u[idx], True, None)
    assert np.max(np.abs(u_fast - u_ref)) < 1e-12

    # 2. General non-uniform pi without strata
    pi_nu = rng.uniform(0.15, 0.85, size=pop_n)
    u_fast = _pairwise_inv_pi_apply(
        v_pack, fe[idx], g_cnt, 1.0 / pi_nu[idx],
        pop_n=pop_n, n=n, uniform_pi=False,
        st_s=None, st_pop_counts=None, st_samp_counts=None,
    )
    u_ref = naive_apply(v_pack, idx, fe[idx], pi_nu[idx], False, None)
    assert np.max(np.abs(u_fast - u_ref)) < 1e-12

    # 3. Cross-cutting strata including a singleton stratum
    strata_cc = rng.integers(0, 4, size=pop_n)
    strata_cc[0] = 99
    idx_cc = np.sort(np.concatenate([[0], rng.choice(np.arange(1, pop_n), size=n - 1, replace=False)]))
    st_s, st_pop, st_samp = _factorize_strata_for_ols(strata_cc, idx_cc, pop_n)
    pi_cc = np.empty(pop_n, dtype=float)
    for h in np.unique(strata_cc):
        pi_cc[strata_cc == h] = np.sum(strata_cc[idx_cc] == h) / float(np.sum(strata_cc == h))
    u_fast = _pairwise_inv_pi_apply(
        v_pack, fe[idx_cc], g_cnt, 1.0 / pi_cc[idx_cc],
        pop_n=pop_n, n=n, uniform_pi=False,
        st_s=st_s, st_pop_counts=st_pop, st_samp_counts=st_samp,
    )
    u_ref = naive_apply(v_pack, idx_cc, fe[idx_cc], pi_cc[idx_cc], False, strata_cc)
    assert np.max(np.abs(u_fast - u_ref)) < 1e-12


def test_dsl_ols_cluster_robust_se_coverage_and_validation() -> None:
    rng = np.random.default_rng(77)
    n_clusters_pop = 60
    cluster_size = 8
    pop_n = n_clusters_pop * cluster_size
    clusters = np.repeat(np.arange(n_clusters_pop), cluster_size)

    # Singleton clusters match unclustered finite-pop SEs exactly
    x_s = rng.normal(size=(120, 2))
    y_s = 1.0 + 1.5 * x_s[:, 0] - 0.5 * x_s[:, 1] + rng.normal(scale=0.5, size=120)
    yh_s = y_s + rng.normal(scale=0.3, size=120)
    idx_s = np.sort(rng.choice(120, size=40, replace=False))
    r_uncl = dsl_ols_regression(x_s, yh_s, y_s[idx_s], idx_s)
    r_sing = dsl_ols_regression(x_s, yh_s, y_s[idx_s], idx_s, clusters=np.arange(120))
    assert np.allclose(r_uncl.se_finite_pop, r_sing.se_finite_pop, atol=1e-12, rtol=1e-12)
    assert r_sing.n_clusters == 40
    assert r_sing.df == 39

    # Validation checks
    with pytest.raises(ValueError, match="length N"):
        dsl_ols_regression(x_s, yh_s, y_s[idx_s], idx_s, clusters=np.arange(10))
    with pytest.raises(ValueError, match="at least 2 sampled clusters"):
        dsl_ols_regression(x_s, yh_s, y_s[idx_s], idx_s, clusters=np.zeros(120, dtype=int))

    # Nominal ~95% coverage under strong intra-cluster correlation (superpop + cluster sampling)
    beta_true = 2.0
    covered_cl = 0
    covered_uncl = 0
    n_reps = 250
    for rep in range(n_reps):
        rr = np.random.default_rng(5000 + rep)
        x_cl = rr.normal(size=n_clusters_pop)[clusters] + 0.5 * rr.normal(size=pop_n)
        u_cl = rr.normal(scale=2.0, size=n_clusters_pop)[clusters]
        y_cl = 1.0 + beta_true * x_cl + u_cl + rr.normal(scale=0.5, size=pop_n)
        e_cl = rr.normal(scale=1.0, size=n_clusters_pop)[clusters] + rr.normal(scale=0.3, size=pop_n)
        yh_cl = y_cl + e_cl
        sampled_cls = rr.choice(n_clusters_pop, size=20, replace=False)
        s_idx = np.concatenate(
            [np.arange(c * cluster_size, (c + 1) * cluster_size) for c in sampled_cls]
        )
        res_cl = dsl_ols_regression(x_cl, yh_cl, y_cl[s_idx], s_idx, fpc=False, clusters=clusters)
        res_un = dsl_ols_regression(x_cl, yh_cl, y_cl[s_idx], s_idx, fpc=False)
        assert res_cl.n_clusters == 20
        assert res_cl.df == 19
        if res_cl.ci_t[1, 0] <= beta_true <= res_cl.ci_t[1, 1]:
            covered_cl += 1
        if res_un.ci_t[1, 0] <= beta_true <= res_un.ci_t[1, 1]:
            covered_uncl += 1

    cov_cl = covered_cl / float(n_reps)
    cov_un = covered_uncl / float(n_reps)
    assert 0.90 <= cov_cl <= 0.99, f"Expected nominal ~95% clustered coverage, got {cov_cl:.3f}"
    assert cov_cl > cov_un + 0.25

    # Also verify FWL fixed effects + clusters runs cleanly and respects df = n_clusters - 1
    fe = np.tile(np.arange(4), pop_n // 4)
    res_fe_cl = dsl_ols_regression(
        x_cl[:, None], yh_cl, y_cl[s_idx], s_idx, fpc=True, fe_groups=fe, clusters=clusters
    )
    assert res_fe_cl.n_clusters == 20
    assert res_fe_cl.df == 19
    assert np.all(np.isfinite(res_fe_cl.se)) and np.all(res_fe_cl.se > 0.0)


def test_stratified_power_tuning_dominates_plain_dsl_on_noisy_strata() -> None:
    rng = np.random.default_rng(314)
    pop_n = 600
    strata = np.array([0] * 300 + [1] * 300)
    y_true = rng.normal(10.0, 2.0, size=pop_n)
    y_hat = np.empty(pop_n, dtype=float)
    # Stratum 0: accurate proxy (optimal lambda ~ 1)
    y_hat[:300] = y_true[:300] + rng.normal(0.0, 0.2, size=300)
    # Stratum 1: pure noise proxy (optimal lambda ~ 0; plain lambda=1 inflates variance)
    y_hat[300:] = rng.normal(10.0, 5.0, size=300)
    true_mean = float(np.mean(y_true))

    plain_ests: list[float] = []
    tuned_ests: list[float] = []
    last_tuned = None
    last_plain = None
    for rep in range(200):
        rr = np.random.default_rng(7000 + rep)
        i0 = rr.choice(np.arange(0, 300), size=40, replace=False)
        i1 = rr.choice(np.arange(300, 600), size=40, replace=False)
        s_idx = np.concatenate([i0, i1])
        p = stratified_difference_estimate(y_hat, strata, y_true[s_idx], s_idx)
        t = stratified_difference_estimate(
            y_hat, strata, y_true[s_idx], s_idx, power_tune=True, crossfit=True, seed=rep
        )
        plain_ests.append(p.estimate)
        tuned_ests.append(t.estimate)
        last_plain = p
        last_tuned = t

    assert last_plain is not None and last_tuned is not None
    assert last_plain.power_tuned is False and last_plain.lambda_by_stratum is None
    assert last_tuned.power_tuned is True and last_tuned.crossfit is True
    assert last_tuned.lambda_by_stratum is not None
    assert last_tuned.lambda_by_stratum[0] > 0.8
    assert last_tuned.lambda_by_stratum[1] < 0.25

    var_plain = float(np.var(plain_ests, ddof=1))
    var_tuned = float(np.var(tuned_ests, ddof=1))
    assert var_tuned < 0.35 * var_plain
    assert abs(float(np.mean(tuned_ests)) - true_mean) < 0.08

    # Verify dsl_ppipp_estimate forwards power_tune / crossfit / clip_lambda cleanly
    wrapped_plain = dsl_ppipp_estimate(y_hat, y_true[s_idx], s_idx, strata_all=strata)
    assert wrapped_plain.estimate == pytest.approx(last_plain.estimate)
    wrapped_tuned = dsl_ppipp_estimate(
        y_hat, y_true[s_idx], s_idx, strata_all=strata, power_tune=True, crossfit=True, seed=199
    )
    assert wrapped_tuned.estimate == pytest.approx(last_tuned.estimate)
    assert wrapped_tuned.power_tuned is True


def test_fused_local_law_audit_and_fast_node_audit_exact_parity() -> None:
    from treepo.local_law import (
        LawKind,
        LocalLawAuditRow,
        audit_local_laws,
        compute_influence_weighted_overlap,
        local_law_objective_summary,
    )
    from treepo.sampling import apply_node_audit, sample_node_audit
    from treepo.tree import build_balanced_tree_record, local_law_rows_from_tree_records

    trees = [
        build_balanced_tree_record(
            f"t_{i}",
            [
                {"node_id": f"l_{j}", "text": f"x {j}", "metadata": {"proxy_loss": 0.1 * (j + 1), "oracle_loss": 0.12 * (j + 1)}}
                for j in range(8)
            ],
            merge_metadata_fn=lambda l, r, lv, pos: {"proxy_loss": 0.05 * lv, "oracle_loss": 0.07 * lv},
            metadata={"idx": i},
        )
        for i in range(4)
    ]
    rows = local_law_rows_from_tree_records(trees)
    assert len(rows) == 4 * 15
    design = sample_node_audit(len(rows), policy="fraction", fraction=0.25, seed=7)
    audited = apply_node_audit(rows, design)
    assert len(audited) == len(rows)
    assert all(r.metadata["audit_policy"] == "fraction" for r in audited)

    # Also test a row where effective_propensity != propensity across both objective modes
    extra = (
        LocalLawAuditRow(
            row_id="custom:c2",
            law_kind=LawKind.C2_IDEMPOTENCE,
            proxy_loss=0.2,
            oracle_loss=0.5,
            observed=True,
            propensity=0.2,
            effective_propensity=0.4,
            node_weight=2.0,
            depth=2,
        ),
    )
    mixed = audited + extra
    for mode in ("corrected_local_law", "sampled_ipw"):
        fused = audit_local_laws(mixed, objective_mode=mode, gamma_depth=0.85)
        ref_obj = local_law_objective_summary(mixed, objective_mode=mode, gamma_depth=0.85).to_dict()
        ref_ov = compute_influence_weighted_overlap(mixed).to_dict()
        for k, v in ref_obj.items():
            if isinstance(v, float):
                assert fused["local_law_objective"][k] == pytest.approx(v, rel=1e-12, abs=1e-12)
            else:
                assert fused["local_law_objective"][k] == v
        for k, v in ref_ov.items():
            if isinstance(v, float):
                assert fused["influence_weighted_overlap"][k] == pytest.approx(v, rel=1e-12, abs=1e-12)
            else:
                assert fused["influence_weighted_overlap"][k] == v
