#!/usr/bin/env python3
"""Tutorial 04: Design-Based Statistical Inference from Compressed Documents (Audit 2).

Demonstrates ``treepo.dsl`` on a realistic 240-document, 12-country, 48-party
synthetic comparative-politics corpus (5 election manifestos per party) with:

- Systematic LLM compression bias and heteroskedastic error tracked by
  cross-tree disagreement on the primary Economic Left--Right dimension.
- One noisy policy dimension (Decentralization) showing how cross-fit PPI++
  protects precision via learned ``lambda_hat in [0, 1]`` when plain DSL
  (``lambda = 1``) would inflate variance.
- Country fixed effects and party-level clustering in a downstream Case B OLS
  regression where compressed policy scales enter as covariates.

Compares side-by-side:
1. Naive plug-in vs. Gold-only SRSWOR vs. Plain DSL vs. Cross-fit PPI++
   (``power_tuned_ppi_srswor``) vs. Disagreement-Stratified DSL
   (``allocate_disagreement_strata`` + ``stratified_difference_estimate`` with
   and without ``power_tune=True``) + ``subgroup_contrast_srswor``.
2. Noisy Decentralization dimension: Plain DSL vs. Gold-only vs. Cross-fit PPI++.
3. Downstream Case B OLS with exact Frisch--Waugh--Lovell (FWL) country fixed
   effects and party-clustered sandwich SEs (``dsl_ols_regression``).
4. Finite-population gold budget planning via ``gold_sample_size``.

Run:
    uv run python examples/tutorials/04_design_based_inference_dsl.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _offline_mock import write_json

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


def simulate_political_corpus(seed: int = 42) -> dict[str, Any]:
    """Generate a 240-doc, 12-country, 48-party synthetic comparative corpus."""

    rng = np.random.default_rng(seed)
    n_countries = 12
    parties_per_country = 4
    elections_per_party = 5
    pop_n = n_countries * parties_per_country * elections_per_party  # 240

    country_ids = np.repeat(np.arange(n_countries), parties_per_country * elections_per_party)
    party_ids = np.repeat(np.arange(n_countries * parties_per_country), elections_per_party)
    northern_mask = country_ids < 6

    # Country and party latent baselines
    country_econ_fe = rng.normal(0.0, 0.9, size=n_countries)
    party_econ_base = rng.normal(0.0, 1.4, size=n_countries * parties_per_country)
    party_decent_base = rng.normal(0.0, 1.0, size=n_countries * parties_per_country)

    # Dimension 1: Economic Left-Right (scale roughly [-5, 5])
    econ_gold = (
        0.4 * northern_mask.astype(float)
        + country_econ_fe[country_ids]
        + party_econ_base[party_ids]
        + rng.normal(0.0, 0.55, size=pop_n)
    )
    # Heteroskedastic document complexity (e.g., long coalition manifestos)
    complexity = rng.choice([0.25, 1.35], size=pop_n, p=[0.65, 0.35])
    # Frozen fine & coarse C-Tree predictions carry a systematic +0.75 compression bias
    # plus complexity-scaled noise; cross-tree disagreement tracks complexity cleanly.
    econ_err_fine = 0.75 + rng.normal(0.0, 0.35 * complexity, size=pop_n)
    econ_hat_fine = econ_gold + econ_err_fine
    econ_hat_coarse = econ_gold + 0.75 + rng.normal(0.0, 0.65 * complexity, size=pop_n)
    disagreement = np.abs(econ_hat_fine - econ_hat_coarse)

    # Dimension 2: Decentralization (noisy proxy where plain DSL can underperform gold-only)
    decent_gold = party_decent_base[party_ids] + rng.normal(0.0, 0.7, size=pop_n)
    decent_hat = 0.35 * decent_gold + 0.6 + rng.normal(0.0, 1.65, size=pop_n)

    # Downstream outcome: electoral vote share (%) depending on true economic stance
    # and a secondary environmental stance, plus country FEs and party-clustered shocks.
    env_gold = rng.normal(0.0, 1.1, size=pop_n)
    env_hat = env_gold - 0.35 + rng.normal(0.0, 0.35, size=pop_n)
    # Add realistic compression variance on econ_hat_ols so Naive OLS visibly attenuates
    econ_hat_ols = econ_gold + 0.75 + rng.normal(0.0, 0.85, size=pop_n)

    country_vote_fe = rng.normal(18.0, 4.5, size=n_countries)
    party_vote_shock = rng.normal(0.0, 1.4, size=n_countries * parties_per_country)
    true_beta_econ = 2.40
    true_beta_env = -1.35
    vote_share = (
        country_vote_fe[country_ids]
        + true_beta_econ * econ_gold
        + true_beta_env * env_gold
        + party_vote_shock[party_ids]
        + rng.normal(0.0, 1.2, size=pop_n)
    )

    # Exact finite-population within-country OLS target slopes on true (gold) covariates
    x_true = np.column_stack([econ_gold, env_gold])
    x_hat = np.column_stack([econ_hat_ols, env_hat])
    x_dm = x_true.copy()
    y_dm = vote_share.copy()
    for c in range(n_countries):
        mask = country_ids == c
        x_dm[mask] -= x_true[mask].mean(axis=0)
        y_dm[mask] -= vote_share[mask].mean()
    finite_pop_beta_fe = np.linalg.solve(x_dm.T @ x_dm, x_dm.T @ y_dm)

    return {
        "N": pop_n,
        "country_ids": country_ids,
        "party_ids": party_ids,
        "northern_mask": northern_mask,
        "econ_gold": econ_gold,
        "econ_hat_fine": econ_hat_fine,
        "econ_hat_coarse": econ_hat_coarse,
        "disagreement": disagreement,
        "decent_gold": decent_gold,
        "decent_hat": decent_hat,
        "vote_share": vote_share,
        "x_true": x_true,
        "x_hat": x_hat,
        "finite_pop_beta_fe": finite_pop_beta_fe,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tutorials/04_design_based_inference_dsl"),
        help="Directory for tutorial summary JSON.",
    )
    parser.add_argument(
        "--n-gold",
        type=int,
        default=60,
        help="Gold-labeled document budget n (out of N=240).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for corpus simulation and probability sampling.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = simulate_political_corpus(seed=args.seed)
    pop_n = int(data["N"])
    n_gold = int(args.n_gold)
    econ_gold = data["econ_gold"]
    econ_hat = data["econ_hat_fine"]
    disagreement = data["disagreement"]
    decent_gold = data["decent_gold"]
    decent_hat = data["decent_hat"]
    country_ids = data["country_ids"]
    party_ids = data["party_ids"]
    northern_mask = data["northern_mask"]
    true_econ_mean = float(np.mean(econ_gold))
    true_decent_mean = float(np.mean(decent_gold))

    rng = np.random.default_rng(args.seed + 100)

    print("=" * 80)
    print("Tutorial 04: Design-Based Statistical Inference from Compressed Documents")
    print("=" * 80)
    print(
        f"Corpus: N={pop_n} documents | 12 countries | 48 parties | "
        f"gold sample budget n={n_gold} ({100.0 * n_gold / pop_n:.1f}%)"
    )

    # -----------------------------------------------------------------------
    # Part A: Mean Inference on Biased Economic Scale (N=240, n=60)
    # -----------------------------------------------------------------------
    # 1. SRSWOR gold sample (pass unsorted draw order for exchangeable cross-fit folds)
    srs_idx = rng.choice(pop_n, size=n_gold, replace=False)
    dsl_srs = difference_estimate_srswor(econ_hat, econ_gold[srs_idx], srs_idx)
    ppi_srs = power_tuned_ppi_srswor(
        econ_hat, econ_gold[srs_idx], srs_idx, crossfit=True, n_folds=5, seed=args.seed
    )

    # 2. Disagreement-stratified gold sample (never mix into SRSWOR PPI++!)
    strata_alloc = allocate_disagreement_strata(
        disagreement, n_total=n_gold, n_strata=2, strategy="neyman_proxy", pi_min=0.05
    )
    strat_idx = strata_alloc.sample_indices(rng)
    strat_plain = stratified_difference_estimate(
        econ_hat, strata_alloc.strata_all, econ_gold[strat_idx], strat_idx, power_tune=False
    )
    strat_tuned = dsl_ppipp_estimate(
        econ_hat,
        econ_gold[strat_idx],
        strat_idx,
        strata_all=strata_alloc.strata_all,
        power_tune=True,
        crossfit=True,
        seed=args.seed,
    )

    # 3. Subgroup contrast (Northern vs. Southern countries) under SRSWOR
    true_contrast = float(np.mean(econ_gold[northern_mask]) - np.mean(econ_gold[~northern_mask]))
    sub_res = subgroup_contrast_srswor(
        econ_hat, northern_mask, ~northern_mask, econ_gold[srs_idx], srs_idx
    )

    mean_rows = [
        (
            "Naive plug-in (all N, 0 gold)",
            dsl_srs.naive_plugin_estimate,
            float("nan"),
            None,
            dsl_srs.naive_plugin_estimate - true_econ_mean,
            False,
        ),
        (
            "Gold-only SRSWOR",
            dsl_srs.gold_only_estimate,
            dsl_srs.gold_only_se,
            dsl_srs.gold_only_ci_t,
            dsl_srs.gold_only_estimate - true_econ_mean,
            dsl_srs.gold_only_ci_t[0] <= true_econ_mean <= dsl_srs.gold_only_ci_t[1],
        ),
        (
            "Plain DSL (SRSWOR)",
            dsl_srs.estimate,
            dsl_srs.se,
            dsl_srs.ci_t,
            dsl_srs.estimate - true_econ_mean,
            dsl_srs.ci_t[0] <= true_econ_mean <= dsl_srs.ci_t[1],
        ),
        (
            f"Cross-fit PPI++ (lam={ppi_srs.lambda_hat:.2f})",
            ppi_srs.estimate,
            ppi_srs.se,
            ppi_srs.ci_t,
            ppi_srs.estimate - true_econ_mean,
            ppi_srs.ci_t[0] <= true_econ_mean <= ppi_srs.ci_t[1],
        ),
        (
            "Disagreement-Stratified DSL",
            strat_plain.estimate,
            strat_plain.se,
            strat_plain.ci_t,
            strat_plain.estimate - true_econ_mean,
            strat_plain.ci_t[0] <= true_econ_mean <= strat_plain.ci_t[1],
        ),
        (
            "Stratified Power-Tuned DSL",
            strat_tuned.estimate,
            strat_tuned.se,
            strat_tuned.ci_t,
            strat_tuned.estimate - true_econ_mean,
            strat_tuned.ci_t[0] <= true_econ_mean <= strat_tuned.ci_t[1],
        ),
    ]

    print(f"\n[Part A] Finite-Population Mean Inference — Economic Scale (true mu = {true_econ_mean:+.4f}):")
    hdr = f"{'Procedure':<31} {'Estimate':>9} {'SE':>7} {'95% t-CI':>21} {'Error':>8} {'Covers':>7}"
    print(hdr)
    print("-" * len(hdr))
    for label, est, se, ci, err, cov in mean_rows:
        se_s = f"{se:7.4f}" if np.isfinite(se) else "    n/a"
        ci_s = f"[{ci[0]:+7.4f}, {ci[1]:+7.4f}]" if ci is not None else "                  n/a"
        cov_s = "YES" if cov else ("NO" if ci is not None else "biased")
        print(f"{label:<31} {est:+9.4f} {se_s} {ci_s:>21} {err:+8.4f} {cov_s:>7}")

    print(
        f"\n  Disagreement strata allocation (Neyman proxy, pi_min={strata_alloc.pi_min_realized:.3f}): "
        f"sizes={strata_alloc.stratum_sizes}, n_h={strata_alloc.allocations}"
    )
    print(
        f"  Label savings vs. gold-only: Plain DSL={100.0 * dsl_srs.label_savings:.1f}%, "
        f"Stratified Power-Tuned={100.0 * strat_tuned.label_savings:.1f}% "
        f"(lambda_by_stratum={ {k: round(v, 3) for k, v in (strat_tuned.lambda_by_stratum or {}).items()} })"
    )
    print(
        f"  Subgroup contrast (North - South): true={true_contrast:+.4f}, "
        f"DSL={sub_res.estimate:+.4f} +/- {sub_res.se:.4f} "
        f"(95% t-CI=[{sub_res.ci_t[0]:+.4f}, {sub_res.ci_t[1]:+.4f}])"
    )

    # -----------------------------------------------------------------------
    # Part B: Noisy Dimension Showcase (Decentralization)
    # -----------------------------------------------------------------------
    decent_ppi = power_tuned_ppi_srswor(
        decent_hat, decent_gold[srs_idx], srs_idx, crossfit=True, n_folds=5, seed=args.seed
    )
    print(f"\n[Part B] Noisy Dimension Protection — Decentralization (true mu = {true_decent_mean:+.4f}):")
    print(
        f"  Gold-only SRSWOR SE:     {decent_ppi.gold_only_se:.4f} "
        f"(est={decent_ppi.gold_only_estimate:+.4f})"
    )
    print(
        f"  Plain DSL (lambda=1) SE: {decent_ppi.plain_dsl_se:.4f} "
        f"(est={decent_ppi.plain_dsl_estimate:+.4f})  <- inflated by noisy proxy!"
    )
    print(
        f"  Cross-fit PPI++ SE:      {decent_ppi.se:.4f} "
        f"(est={decent_ppi.estimate:+.4f}, learned lambda_hat={decent_ppi.lambda_hat:.3f})"
    )

    # -----------------------------------------------------------------------
    # Part C: Downstream Case B OLS with FWL Country FE & Party Clustering
    # -----------------------------------------------------------------------
    # Group-stratified design guarantees >= 4 gold documents in every one of the 12 countries.
    fe_alloc = allocate_group_stratified_sample(country_ids, n_total=n_gold, min_per_group=4)
    fe_idx = fe_alloc.sample_indices(rng)
    ols_res = dsl_ols_regression(
        X_all=data["x_hat"],
        y_all_hat=data["vote_share"],
        y_gold_sampled=None,
        sampled_idx=fe_idx,
        X_gold_sampled=data["x_true"][fe_idx],
        pi_all=fe_alloc.pi_all(),
        strata_all=fe_alloc.strata_all,
        fe_groups=country_ids,
        clusters=party_ids,
        feature_names=("econ_lr", "env_policy"),
    )
    true_slopes = data["finite_pop_beta_fe"]
    print(
        f"\n[Part C] Downstream Case B OLS (vote_share ~ econ_lr + env_policy | "
        f"{ols_res.n_fe_groups} Country FEs, {ols_res.n_clusters} Party Clusters):"
    )
    ohdr = (
        f"{'Regressor':<18} {'True Pop':>9} {'Naive OLS':>10} {'Gold OLS':>10} "
        f"{'DSL FE':>10} {'SE(FP)':>8} {'SE(SP)':>8} {'95% t-CI':>19}"
    )
    print(ohdr)
    print("-" * len(ohdr))
    for j, name in enumerate(ols_res.feature_names):
        lo, hi = ols_res.ci_t[j]
        print(
            f"{name:<18} {true_slopes[j]:+9.3f} {ols_res.naive_plugin_coef[j]:+10.3f} "
            f"{ols_res.gold_only_coef[j]:+10.3f} {ols_res.coef[j]:+10.3f} "
            f"{ols_res.se_finite_pop[j]:8.3f} {ols_res.se_superpop[j]:8.3f} "
            f"[{lo:+7.3f}, {hi:+7.3f}]"
        )

    # -----------------------------------------------------------------------
    # Part D: Finite-Population Gold Sample-Size Calculator
    # -----------------------------------------------------------------------
    plan = gold_sample_size(
        S_e_sq=dsl_srs.s_e_sq,
        N=pop_n,
        target_me=0.20,
        alpha=0.05,
        S_y_sq=dsl_srs.s_y_sq,
    )
    print(
        f"\n[Part D] Gold Sample-Size Planning (N={plan.N}, target 95% half-width +/-{plan.target_me:.2f}):"
    )
    print(
        f"  Required gold docs (DSL):       n_normal={plan.n_required}, n_t={plan.n_required_t} "
        f"(vs. gold-only n={plan.n_gold_only})"
    )
    print(
        f"  Gold labels saved by C-Tree:    {plan.labels_saved} docs ({plan.pct_labels_saved:.1f}% reduction)"
    )

    summary_path = args.output_dir / "tutorial_04_summary.json"
    summary = {
        "status": "success",
        "corpus": {"N": pop_n, "n_countries": 12, "n_parties": 48, "n_gold": n_gold},
        "economic_mean": {
            "true_pop_mean": true_econ_mean,
            "naive_plugin": dsl_srs.naive_plugin_estimate,
            "gold_only_srswor": {
                "estimate": dsl_srs.gold_only_estimate,
                "se": dsl_srs.gold_only_se,
                "ci_t": list(dsl_srs.gold_only_ci_t),
            },
            "plain_dsl_srswor": dsl_srs.to_dict(),
            "crossfit_ppi_srswor": ppi_srs.to_dict(),
            "stratified_plain_dsl": strat_plain.to_dict(),
            "stratified_power_tuned_dsl": strat_tuned.to_dict(),
            "subgroup_contrast_north_minus_south": {
                "true_contrast": true_contrast,
                **sub_res.to_dict(),
            },
        },
        "decentralization_noisy_dim": {
            "true_pop_mean": true_decent_mean,
            **decent_ppi.to_dict(),
        },
        "case_b_country_fe_clustered_ols": {
            "true_finite_pop_beta": [float(v) for v in true_slopes],
            **ols_res.to_dict(),
        },
        "gold_sample_size_plan": plan.to_dict(),
    }
    write_json(summary_path, summary)
    print(
        f"\nstatus=success naive_err={dsl_srs.naive_plugin_estimate - true_econ_mean:+.3f} "
        f"strat_se={strat_tuned.se:.4f} ols_fe_groups={ols_res.n_fe_groups} "
        f"ols_clusters={ols_res.n_clusters} labels_saved={plan.labels_saved} "
        f"output={summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
