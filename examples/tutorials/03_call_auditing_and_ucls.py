#!/usr/bin/env python3
"""Tutorial 03: Local-Law Call Auditing (Audit 1) & Finite-Sample UCLs.

Demonstrates the complete core-light Audit 1 statistical toolkit in
``treepo.audit`` (NumPy + Python stdlib only, zero SciPy dependency):

1. Exact pathwise first-exit failure accounting via
   ``compute_first_exit_indicators`` across four canonical tree outcomes
   (clean tree, leaf C1 failure with ineligible downstream merges, eligible
   merge C3 failure, and accidental repair after failure), verifying exact
   Theorem 2 on every tree:
       ``1{Z not~_eps X} <= 1{F_T >= 1} <= F_T``.
2. Per-document call sampling (``sample_tree_call_audit``) and exact
   Horvitz--Thompson failure totals (``ht_document_failure_total``), including
   Proposition 1's uncovered-call bias when top merges have ``rho = 0``.
3. Side-by-side comparison of all finite-sample 95% upper confidence limits
   (``clopper_pearson_upper``, ``detection_ucl``, ``zero_failure_minimax_floor``,
   ``wsr_betting_ucl``, ``empirical_bernstein_ucl``, ``hoeffding_ucl``),
   reproducing the practical Paper 1 cost boundary:
       29 vs. 379 vs. 1,916 vs. 2,621 documents to certify risk < 0.10.

Run:
    uv run python examples/tutorials/03_call_auditing_and_ucls.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _offline_mock import write_json

from treepo.audit import (
    CallNode,
    clopper_pearson_upper,
    compute_first_exit_indicators,
    detection_ucl,
    empirical_bernstein_ucl,
    hoeffding_ucl,
    ht_document_failure_total,
    sample_tree_call_audit,
    wsr_betting_ucl,
    zero_failure_minimax_floor,
)


def make_balanced_4leaf_tree(sufficiency: dict[str, bool]) -> list[CallNode]:
    """Construct a 4-leaf balanced C-Tree (7 calls: 4 leaves + 2 merges + 1 root)."""

    return [
        CallNode("leaf_0", sufficient=sufficiency["leaf_0"]),
        CallNode("leaf_1", sufficient=sufficiency["leaf_1"]),
        CallNode("leaf_2", sufficient=sufficiency["leaf_2"]),
        CallNode("leaf_3", sufficient=sufficiency["leaf_3"]),
        CallNode("merge_01", sufficient=sufficiency["merge_01"], children=("leaf_0", "leaf_1")),
        CallNode("merge_23", sufficient=sufficiency["merge_23"], children=("leaf_2", "leaf_3")),
        CallNode(
            "root",
            sufficient=sufficiency["root"],
            children=("merge_01", "merge_23"),
            is_root=True,
        ),
    ]


def min_n_for_target(bound_fn, *, target: float = 0.10, lo: int = 1, hi: int = 1_000_000) -> int:
    """Find the smallest integer sample size ``n`` achieving ``bound_fn(n) < target``."""

    left, right = lo, hi
    while left < right:
        mid = (left + right) // 2
        if bound_fn(mid) < target:
            right = mid
        else:
            left = mid + 1
    return left


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tutorials/03_call_auditing_and_ucls"),
        help="Directory for tutorial summary JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Tutorial 03: Local-Law Call Auditing (Audit 1) & Finite-Sample UCLs")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # Part A: Exact pathwise first-exit indicators across 4 tree scenarios
    # -----------------------------------------------------------------------
    scenarios: dict[str, dict[str, bool]] = {
        "clean_tree": {
            "leaf_0": True,
            "leaf_1": True,
            "leaf_2": True,
            "leaf_3": True,
            "merge_01": True,
            "merge_23": True,
            "root": True,
        },
        "leaf_c1_failure": {
            # leaf_0 fails -> merge_01 and root become ineligible (E_u=0, V_u=0)
            "leaf_0": False,
            "leaf_1": True,
            "leaf_2": True,
            "leaf_3": True,
            "merge_01": False,
            "merge_23": True,
            "root": False,
        },
        "eligible_merge_c3_failure": {
            # All 4 leaves sufficient -> merge_01 is eligible (E=1) and fails (V=1);
            # root is then ineligible (E=0, V=0).
            "leaf_0": True,
            "leaf_1": True,
            "leaf_2": True,
            "leaf_3": True,
            "merge_01": False,
            "merge_23": True,
            "root": False,
        },
        "accidental_repair": {
            # leaf_0 fails, merge_01 fails (ineligible), yet the root state happens to
            # satisfy task/contextual sufficiency Z ~_eps X (repaired_after_failure=True).
            # Note: CallNode.sufficient represents contextual task sufficiency (backed by
            # a faithful witness or separating probes), not merely scalar readout agreement.
            "leaf_0": False,
            "leaf_1": True,
            "leaf_2": True,
            "leaf_3": True,
            "merge_01": False,
            "merge_23": True,
            "root": True,
        },
    }

    print("\n[Part A] Exact Pathwise First-Exit Accounting (Theorem 2):")
    print("  Identity checked on every tree: 1{Z not~_eps X} <= 1{F_T >= 1} <= F_T\n")
    hdr = (
        f"{'Scenario':<27} {'RootBad':>7} {'F_T':>4} {'F_leaf':>6} "
        f"{'F_merge':>7} {'EligM':>5} {'Repaired':>9} {'Thm2':>5}"
    )
    print(hdr)
    print("-" * len(hdr))

    first_exit_summaries: dict[str, Any] = {}
    for name, suff in scenarios.items():
        nodes = make_balanced_4leaf_tree(suff)
        fe = compute_first_exit_indicators(nodes, verify_identity=True)
        assert fe.pathwise_identity_holds is True
        first_exit_summaries[name] = fe.to_dict()
        print(
            f"{name:<27} {fe.root_insufficient:>7} {fe.f_total:>4} {fe.f_leaf:>6} "
            f"{fe.f_merge:>7} {fe.n_eligible_merges:>5} {str(fe.repaired_after_failure):>9} "
            f"{'OK':>5}"
        )

    # Show node-level trace for eligible_merge_c3_failure so E_u vs V_u is transparent
    merge_fe = first_exit_summaries["eligible_merge_c3_failure"]
    print("\n  Node-level breakdown for 'eligible_merge_c3_failure':")
    for nid in ("leaf_0", "leaf_1", "leaf_2", "leaf_3", "merge_01", "merge_23", "root"):
        print(
            f"    {nid:<10} type={merge_fe['node_types'][nid]:<6} "
            f"h={merge_fe['node_heights'][nid]}  "
            f"eligible E_u={merge_fe['eligible_indicators'][nid]}  "
            f"first-exit V_u={merge_fe['v_indicators'][nid]}"
        )

    # -----------------------------------------------------------------------
    # Part B: Horvitz-Thompson totals, call sampling & Proposition 1 bias
    # -----------------------------------------------------------------------
    # Build a 7-call tree where only the root merge fails (V_root = 1)
    root_fail_nodes = make_balanced_4leaf_tree(
        {
            "leaf_0": True,
            "leaf_1": True,
            "leaf_2": True,
            "leaf_3": True,
            "merge_01": True,
            "merge_23": True,
            "root": False,
        }
    )
    fe_root = compute_first_exit_indicators(root_fail_nodes)
    call_ids = [n.node_id for n in root_fail_nodes]
    v_vec = [fe_root.v_indicators[nid] for nid in call_ids]

    # Sample m=3 calls per doc across 400 independent draws via sample_tree_call_audit
    synthetic_rows = [
        {
            "doc_id": f"doc_{d}",
            "tree_id": f"doc_{d}",
            "node_id": nid,
            "call_kind": "leaf" if nid.startswith("leaf") else "merge",
            "is_root": nid == "root",
            "v_indicator": fe_root.v_indicators[nid],
        }
        for d in range(400)
        for nid in call_ids
    ]
    audit_sample = sample_tree_call_audit(synthetic_rows, n_calls=3, seed=7)
    ht_totals = []
    for doc_rows in audit_sample.by_doc.values():
        res_ht = ht_document_failure_total(
            [r["v_indicator"] for r in doc_rows],
            [r["sampled"] for r in doc_rows],
            [r["inclusion_prob"] for r in doc_rows],
        )
        assert res_ht.prop1_bias == 0.0
        ht_totals.append(res_ht.f_hat)
    mc_mean_ht = float(np.mean(ht_totals))

    # Now contrast with a flawed leaf-only audit (rho = 0 on internal/root merges!)
    flawed_rho = [0.75, 0.75, 0.75, 0.75, 0.0, 0.0, 0.0]
    flawed_sampled = [True, True, True, False, False, False, False]
    flawed_ht = ht_document_failure_total(v_vec, flawed_sampled, flawed_rho)
    assert flawed_ht.n_uncovered == 3
    assert flawed_ht.prop1_bias == -1.0

    print("\n[Part B] Horvitz-Thompson Call-Audit Totals & Proposition 1 Bias:")
    print(
        f"  Full-support uniform design (m=3/7, rho_min={audit_sample.rho_min:.4f}): "
        f"true F_T = {fe_root.f_total}, Monte Carlo E[F_hat] (400 docs) = {mc_mean_ht:.3f}, "
        f"Prop. 1 bias = 0.0"
    )
    print(
        f"  Flawed leaf-only design (rho=0 on top merges): "
        f"F_hat = {flawed_ht.f_hat:.2f}, uncovered calls = {flawed_ht.n_uncovered}, "
        f"exact Prop. 1 bias = {flawed_ht.prop1_bias:+.2f} (misses root merge failure completely!)"
    )

    # -----------------------------------------------------------------------
    # Part C: Finite-sample 95% UCLs & Paper 1 Cost Boundary (L=64, K=127, m=10)
    # -----------------------------------------------------------------------
    alpha = 0.05
    target_risk = 0.10
    n_leaves = 64
    k_calls = 2 * n_leaves - 1  # 127 total calls in a 64-leaf balanced C-Tree
    m_audit = 10
    rho_min = m_audit / float(k_calls)  # 10 / 127
    f_max = float(n_leaves)  # F_T <= L = 64 first-exit failures per tree

    n_cp = min_n_for_target(lambda n: clopper_pearson_upper(0, n, alpha), target=target_risk)
    n_det = min_n_for_target(lambda n: detection_ucl(0, n, rho_min, alpha), target=target_risk)
    n_minimax = min_n_for_target(
        lambda n: zero_failure_minimax_floor(f_max, n, alpha), target=target_risk
    )
    n_wsr = min_n_for_target(
        lambda n: wsr_betting_ucl(np.zeros(n), f_max, alpha), target=target_risk, hi=20_000
    )
    n_eb = min_n_for_target(
        lambda n: empirical_bernstein_ucl(np.zeros(n), f_max, alpha), target=target_risk, hi=50_000
    )
    # Analytical Hoeffding inversion: f_max * sqrt(log(1/alpha) / (2n)) < target_risk
    n_hoeffding = int(math.ceil((f_max / target_risk) ** 2 * math.log(1.0 / alpha) / 2.0))

    assert n_cp == 29
    assert n_det == 379
    assert n_minimax == 1916
    assert n_wsr == 2621

    # Also illustrate finite-population WSR tightening at n=200 out of N=250
    wsr_inf = wsr_betting_ucl(np.zeros(200), upper_bound=1.0, alpha=alpha)
    wsr_fp = wsr_betting_ucl(np.zeros(200), upper_bound=1.0, alpha=alpha, population_size=250)

    ucl_rows = [
        {
            "method": "Clopper-Pearson (direct root, rho=1)",
            "bound_target": "Pr(Z not~_eps X)",
            "n_for_10pct": n_cp,
            "ucl_at_n29": round(clopper_pearson_upper(0, 29, alpha), 4),
            "ucl_at_n379": round(clopper_pearson_upper(0, 379, alpha), 4),
            "ucl_at_n2621": round(clopper_pearson_upper(0, 2621, alpha), 4),
        },
        {
            "method": "Detection UCL (m=10/127, rho=10/127)",
            "bound_target": "Pr(F_T >= 1)",
            "n_for_10pct": n_det,
            "ucl_at_n29": round(detection_ucl(0, 29, rho_min, alpha), 4),
            "ucl_at_n379": round(detection_ucl(0, 379, rho_min, alpha), 4),
            "ucl_at_n2621": round(detection_ucl(0, 2621, rho_min, alpha), 4),
        },
        {
            "method": "Zero-Failure Minimax Floor (F_max=64)",
            "bound_target": "Lower floor on E[F_T] UCL",
            "n_for_10pct": n_minimax,
            "ucl_at_n29": round(zero_failure_minimax_floor(f_max, 29, alpha), 4),
            "ucl_at_n379": round(zero_failure_minimax_floor(f_max, 379, alpha), 4),
            "ucl_at_n2621": round(zero_failure_minimax_floor(f_max, 2621, alpha), 4),
        },
        {
            "method": "WSR Betting UCL (B=64)",
            "bound_target": "E[F_T] in [0, 64]",
            "n_for_10pct": n_wsr,
            "ucl_at_n29": round(wsr_betting_ucl(np.zeros(29), f_max, alpha), 4),
            "ucl_at_n379": round(wsr_betting_ucl(np.zeros(379), f_max, alpha), 4),
            "ucl_at_n2621": round(wsr_betting_ucl(np.zeros(2621), f_max, alpha), 4),
        },
        {
            "method": "Empirical Bernstein UCL (B=64)",
            "bound_target": "E[F_T] in [0, 64]",
            "n_for_10pct": n_eb,
            "ucl_at_n29": round(empirical_bernstein_ucl(np.zeros(29), f_max, alpha), 4),
            "ucl_at_n379": round(empirical_bernstein_ucl(np.zeros(379), f_max, alpha), 4),
            "ucl_at_n2621": round(empirical_bernstein_ucl(np.zeros(2621), f_max, alpha), 4),
        },
        {
            "method": "Hoeffding UCL (kappa=64)",
            "bound_target": "E[F_T] in [0, 64]",
            "n_for_10pct": n_hoeffding,
            "ucl_at_n29": round(hoeffding_ucl(np.zeros(29), f_max, alpha), 4),
            "ucl_at_n379": round(hoeffding_ucl(np.zeros(379), f_max, alpha), 4),
            "ucl_at_n2621": round(hoeffding_ucl(np.zeros(2621), f_max, alpha), 4),
        },
    ]

    print(
        f"\n[Part C] Practical Audit Cost Boundary (L={n_leaves}, K={k_calls} calls, "
        f"m={m_audit} audited/doc, alpha={alpha}, x=0 failures):"
    )
    print(
        "  Note: Rows 3-6 (B=64) bound fully-observed per-document F_T in [0, 64] BEFORE\n"
        f"  sub-tree HT 1/rho_min inflation (m=10/127 would inflate upper range to "
        f"kappa = 64 / (10/127) = {f_max / rho_min:.1f})."
    )
    uhdr = f"{'Finite-Sample 95% UCL':<39} {'n for <0.10':>11} {'n=29':>8} {'n=379':>8} {'n=2621':>8}"
    print(uhdr)
    print("-" * len(uhdr))
    for row in ucl_rows:
        print(
            f"{row['method']:<39} {row['n_for_10pct']:>11,} "
            f"{row['ucl_at_n29']:>8.4f} {row['ucl_at_n379']:>8.4f} {row['ucl_at_n2621']:>8.4f}"
        )
    print(
        f"\n  Finite-population WSR tightening (x=0, n=200, B=1): "
        f"infinite-pop={wsr_inf:.4f} vs. without-replacement N=250 -> {wsr_fp:.4f}"
    )

    summary_path = args.output_dir / "tutorial_03_summary.json"
    summary = {
        "status": "success",
        "first_exit_scenarios": first_exit_summaries,
        "horvitz_thompson": {
            "full_support_rho_min": audit_sample.rho_min,
            "full_support_mc_mean_f_hat": mc_mean_ht,
            "true_f_total": fe_root.f_total,
            "flawed_leaf_only": flawed_ht.to_dict(),
        },
        "cost_boundary_L64_K127_m10": {
            "alpha": alpha,
            "target_risk": target_risk,
            "rho_min": rho_min,
            "f_max": f_max,
            "n_clopper_pearson": n_cp,
            "n_detection_ucl": n_det,
            "n_minimax_floor": n_minimax,
            "n_wsr_betting": n_wsr,
            "n_empirical_bernstein": n_eb,
            "n_hoeffding": n_hoeffding,
            "table": ucl_rows,
            "wsr_finite_pop_demo": {"n": 200, "N": 250, "infinite_pop": wsr_inf, "finite_pop": wsr_fp},
        },
    }
    write_json(summary_path, summary)
    print(
        f"\nstatus=success cost_boundary={n_cp}/{n_det}/{n_minimax}/{n_wsr} "
        f"prop1_bias={flawed_ht.prop1_bias:.1f} output={summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
