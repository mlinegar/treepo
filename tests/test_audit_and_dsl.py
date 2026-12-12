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
