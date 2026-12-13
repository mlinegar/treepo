#!/usr/bin/env python3
"""Tutorial 05: One Summary, Many Scales — Shared Multi-Dimension C-Trees & End-to-End Paper 1 Workflow.

Combines every stage of the Paper 1 workflow into one complete, runnable
application over a 16-document multi-dimension policy corpus:

1. **Chunking**: Partition documents losslessly at two leaf sizes (fine vs.
   coarse) via ``chunk_batch_to_tree_records``.
2. **ONE Shared 4-Dimension C-Tree**: Execute ``treepo.fit(..., family="llm")``
   with ``oracle_targets`` across 4 dimensions (``economic``, ``environment``,
   ``eu_integration``, ``decentralization``), ``root_target_partial=True``
   (missing gold labels on subsets of dimensions), and
   ``f_readout_mode="per_target_section"``. Quantifies exact LLM call & token
   amortization compared to building 4 separate per-dimension trees, and
   verifies persisted ``tree_traces/`` + ``audit_records/`` (including every
   root merge).
3. **Cross-Tree Diagnostic**: Transfer the frozen multi-dimension model across
   both leaf granularities via ``treepo.predict(...)`` and compute Corollary 1
   disagreement bounds (``cross_tree_disagreement_bound``) for all 4 scales.
4. **Audit 1 (Call Auditing)**: Draw a logged-propensity call sample across
   all trees via ``sample_tree_call_audit`` (covering leaves, internal merges,
   and root merges) and compute ``detection_ucl``.
5. **Audit 2 (Design-Based Inference)**: Allocate a disagreement-stratified
   gold sample (``allocate_disagreement_strata``) and estimate the corpus mean
   with ``stratified_difference_estimate(..., power_tune=True)``, plus export
   an interactive HTML visualization of the shared tree.

Run offline (default, < 3s, zero GPU/API keys):
    uv run python examples/tutorials/05_multi_dimension_amortized_filing.py

Run against a live vLLM / SGLang / OpenAI-compatible server:
    uv run python examples/tutorials/05_multi_dimension_amortized_filing.py \
        --api-base http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _offline_mock import (
    add_llm_endpoint_args,
    approx_tokens,
    ok_completion,
    open_llm_endpoint,
    write_json,
)

import treepo
from treepo.audit import (
    cross_tree_disagreement_bound,
    detection_ucl,
    sample_tree_call_audit,
)
from treepo.chunking import chunk_batch_to_tree_records
from treepo.dsl import allocate_disagreement_strata, stratified_difference_estimate
from treepo.methods.llm import RolePromptPolicy, prompted_ctree_g_artifact
from treepo.viz import write_tree_visualization_html

DIMENSIONS = ("economic", "environment", "eu_integration", "decentralization")
SECTION_HEADERS = tuple(d.upper() for d in DIMENSIONS)
SECTION_TARGET_MAP = dict(zip(DIMENSIONS, SECTION_HEADERS))
PER_TARGET_PROMPT_TEMPLATES = {
    "economic": (
        "SCORE_SECTION [{dimension}]: Score the filing's economic policy position on a "
        "1.0 to 9.0 scale (1.0 = strong state intervention and redistribution, "
        "9.0 = strong free-market openness). Return ONLY one numeric score in [1.0, 9.0].\n\n"
        "{text}\n\nScore:"
    ),
    "environment": (
        "SCORE_SECTION [{dimension}]: Score the filing's environmental commitment on a "
        "1.0 to 9.0 scale (1.0 = economic growth over regulation, "
        "9.0 = strong decarbonization and conservation). Return ONLY one numeric score in [1.0, 9.0].\n\n"
        "{text}\n\nScore:"
    ),
    "eu_integration": (
        "SCORE_SECTION [{dimension}]: Score the filing's European integration stance on a "
        "1.0 to 9.0 scale (1.0 = strongly euroskeptical, "
        "9.0 = strongly pro-European coordination). Return ONLY one numeric score in [1.0, 9.0].\n\n"
        "{text}\n\nScore:"
    ),
    "decentralization": (
        "SCORE_SECTION [{dimension}]: Score the filing's decentralization stance on a "
        "1.0 to 9.0 scale (1.0 = centralized national authority, "
        "9.0 = strong subnational and municipal autonomy). Return ONLY one numeric score in [1.0, 9.0].\n\n"
        "{text}\n\nScore:"
    ),
}
_TAG_RE = re.compile(r"(ECONOMIC|ENVIRONMENT|EU_INTEGRATION|DECENTRALIZATION)=([+-]?\d+(?:\.\d+)?)")


def _safe_float(value: Any) -> float:
    """Convert a readout entry to float, mapping None or unparseable values to NaN."""

    if value is None:
        return float("nan")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def build_multi_dimension_corpus(n_docs: int = 16) -> dict[str, Any]:
    """Create 16 multi-chapter policy filings scored on 4 scales with partial gold targets."""

    rng = np.random.default_rng(2026)
    doc_ids: list[str] = []
    texts: list[str] = []
    full_gold_targets: list[dict[str, float]] = []
    partial_gold_targets: list[dict[str, float | None]] = []

    for i in range(n_docs):
        doc_id = f"filing_{i:02d}"
        # True latent positions in [1.0, 9.0] across the 4 scales
        econ = round(float(np.clip(5.0 + rng.normal(0.0, 1.8), 1.2, 8.8)), 2)
        env = round(float(np.clip(5.0 + rng.normal(0.0, 1.6), 1.2, 8.8)), 2)
        eu = round(float(np.clip(5.2 + rng.normal(0.0, 1.5), 1.2, 8.8)), 2)
        decent = round(float(np.clip(4.8 + rng.normal(0.0, 1.4), 1.2, 8.8)), 2)

        # Complexity tier varies across filings so cross-tree disagreement is
        # heteroskedastic (higher on complex coalition filings -> informative strata).
        drift_tier = 1 if (i % 3 == 0) else 0
        drift_marker = "COMPLEX_FILING" if drift_tier else "STANDARD_FILING"
        sec1 = (
            f"# Chapter 1: Economic Policy & Fiscal Strategy (Filing {i:02d}, {drift_marker})\n\n"
            f"Budgetary priorities place market openness at ECONOMIC={econ:.2f} with "
            "structured multi-year tax schedules, export financing for small manufacturers, "
            "and independent fiscal council oversight across national ministries. Regional "
            "chambers and labor councils coordinate wage-indexation benchmarks annually.\n\n"
        )
        sec2 = (
            f"# Chapter 2: Environmental & Climate Commitments (Filing {i:02d})\n\n"
            f"Decarbonization statutes target ENVIRONMENT={env:.2f} through grid-scale "
            "storage, industrial heat electrification, and watershed restoration incentives. "
            "Permitting milestones are audited quarterly with transparent emissions ledgers "
            "covering transport, buildings, and power generation.\n\n"
        )
        sec3 = (
            f"# Chapter 3: European Coordination & Single Market (Filing {i:02d})\n\n"
            f"Cross-border regulatory alignment registers EU_INTEGRATION={eu:.2f} across "
            "customs interoperability, research grants, and mutual recognition of technical "
            "qualifications. Parliamentary oversight committees review treaty directives "
            "prior to transposition into domestic law.\n\n"
        )
        sec4 = (
            f"# Chapter 4: Subnational & Municipal Autonomy (Filing {i:02d})\n\n"
            f"Intergovernmental revenue sharing stands at DECENTRALIZATION={decent:.2f}, "
            "granting provinces and municipalities statutory authority over school facilities, "
            "regional transit timetables, and digital public registries with clear equalization "
            "formulas.\n"
        )

        gold_full = {
            "economic": econ,
            "environment": env,
            "eu_integration": eu,
            "decentralization": decent,
        }
        # Simulate realistic partial gold coverage (root_target_partial=True):
        # every 4th document omits eu_integration; every 5th omits decentralization.
        gold_partial: dict[str, float | None] = dict(gold_full)
        if i % 4 == 1:
            gold_partial["eu_integration"] = None
        if i % 5 == 2:
            gold_partial["decentralization"] = None

        doc_ids.append(doc_id)
        texts.append(sec1 + sec2 + sec3 + sec4)
        full_gold_targets.append(gold_full)
        partial_gold_targets.append(gold_partial)

    return {
        "doc_ids": doc_ids,
        "texts": texts,
        "full_gold": full_gold_targets,
        "partial_gold": partial_gold_targets,
    }


def make_multidim_responder() -> tuple[Any, dict[str, int]]:
    """Create a thread-safe offline responder tracking exact ``g`` and ``f`` calls."""

    lock = threading.Lock()
    counts = {"g_leaf": 0, "g_merge": 0, "f_readout": 0}

    def responder(payload: dict[str, Any], _call_idx: int) -> tuple[int, dict[str, Any]]:
        messages = list(payload.get("messages") or ())
        sys_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        p_toks = approx_tokens(sys_text + "\n" + user_text)

        # 1. Per-target section readout f call
        if "SCORE_SECTION" in user_text:
            with lock:
                counts["f_readout"] += 1
            found = _TAG_RE.findall(user_text)
            depth_match = re.search(r"HOPS=(\d+)", user_text)
            hops = int(depth_match.group(1)) if depth_match else 0
            is_complex = "COMPLEX=1" in user_text
            if found:
                vals = [float(v) for _, v in found]
                # Systematic compression bias (+0.40) + heteroskedastic depth drift
                # (small on standard filings, larger on complex filings).
                per_hop = 0.22 if is_complex else 0.03
                score = float(np.clip(np.mean(vals) + 0.40 + per_hop * hops, 1.0, 9.0))
            else:
                score = 5.0
            return ok_completion(f"{score:.3f}", prompt_tokens=p_toks, completion_tokens=4)

        # 2. Merge g call: preserve all 4 structured section headers in one shared summary
        is_merge = "PART A" in user_text and "PART B" in user_text
        with lock:
            if is_merge:
                counts["g_merge"] += 1
            else:
                counts["g_leaf"] += 1

        by_header: dict[str, list[float]] = {h: [] for h in SECTION_HEADERS}
        for hdr, val in _TAG_RE.findall(user_text):
            by_header[hdr].append(float(val))

        prior_hops = [int(m) for m in re.findall(r"HOPS=(\d+)", user_text)]
        next_hops = (max(prior_hops) + 1) if is_merge else 0
        is_complex = ("COMPLEX_FILING" in user_text) or ("COMPLEX=1" in user_text)
        cflag = "COMPLEX=1" if is_complex else "COMPLEX=0"
        lines = []
        for hdr in SECTION_HEADERS:
            if by_header[hdr]:
                avg_val = float(np.mean(by_header[hdr]))
                lines.append(f"{hdr}: {hdr}={avg_val:.2f} HOPS={next_hops} {cflag}")
            else:
                lines.append(f"{hdr}: no explicit stance in excerpt HOPS={next_hops} {cflag}")
        return ok_completion("\n".join(lines), prompt_tokens=p_toks)

    return responder, counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tutorials/05_multi_dimension_amortized_filing"),
        help="Directory for shared C-Tree artifacts, HTML view, and summary JSON.",
    )
    add_llm_endpoint_args(parser, default_model="mock-ctree-multi-7b", default_concurrency=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    corpus = build_multi_dimension_corpus(n_docs=16)
    doc_ids = corpus["doc_ids"]
    texts = corpus["texts"]
    full_gold = corpus["full_gold"]
    partial_gold = corpus["partial_gold"]
    n_docs = len(doc_ids)

    # -----------------------------------------------------------------------
    # Step 1: Partition all 16 documents at 2 leaf sizes via chunk_batch_to_tree_records
    # -----------------------------------------------------------------------
    trees_fine = chunk_batch_to_tree_records(
        doc_ids,
        texts,
        algorithm="balanced_dp",
        target_size=450,
        splits=["eval"] * n_docs,
        metadatas=[{"target_vector": partial_gold[i]} for i in range(n_docs)],
    )
    trees_coarse = chunk_batch_to_tree_records(
        doc_ids,
        texts,
        algorithm="balanced_dp",
        target_size=900,
        splits=["eval"] * n_docs,
        metadatas=[{"target_vector": partial_gold[i]} for i in range(n_docs)],
    )

    oracle_targets = [
        {"target_name": dim, "oracle_id": f"policy_panel:{dim}"} for dim in DIMENSIONS
    ]
    policy = RolePromptPolicy(
        custom_instruction=(
            "Output structured sections headed ECONOMIC:, ENVIRONMENT:, "
            "EU_INTEGRATION:, and DECENTRALIZATION: preserving all stances."
        ),
        section_headers=SECTION_HEADERS,
        section_target_map=SECTION_TARGET_MAP,
    )

    print("=" * 80)
    print("Tutorial 05: Shared Multi-Dimension C-Trees & End-to-End Paper 1 Workflow")
    print("=" * 80)
    print(
        f"Corpus: {n_docs} filings x {len(DIMENSIONS)} dimensions | "
        f"fine leaves/doc: {min(len(t.leaves()) for t in trees_fine)}-{max(len(t.leaves()) for t in trees_fine)}, "
        f"coarse leaves/doc: {min(len(t.leaves()) for t in trees_coarse)}-{max(len(t.leaves()) for t in trees_coarse)}"
    )

    responder, call_counts = make_multidim_responder()
    with open_llm_endpoint(args, responder=responder) as (api_base, model, api_key, is_offline, _srv):
        mode_label = "offline localhost OpenAI mock" if is_offline else f"live endpoint ({api_base})"
        print(f"Serving backend: {mode_label} | model={model}")

        # -------------------------------------------------------------------
        # Step 2: Fit ONE shared 4-dimension C-Tree (with partial gold targets)
        # -------------------------------------------------------------------
        fit_dir = args.output_dir / "fit_shared_4dim"
        fit_res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "f_mode": "frozen",
                "oracle_targets": oracle_targets,
                "train_data": trees_fine[:4],
                "eval_data": trees_fine[:4],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(role_prompt_policy=policy),
                },
                "backend_config": {
                    "api_base": api_base,
                    "api_key": api_key,
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 180,
                    "max_concurrency": args.max_concurrency,
                    "f_readout_mode": "per_target_section",
                    "section_headers": SECTION_HEADERS,
                    "section_target_map": SECTION_TARGET_MAP,
                    "per_target_prompt_templates": PER_TARGET_PROMPT_TEMPLATES,
                    "root_target_partial": True,
                    "truncation_policy": "skip_overflow",
                    "prompt_template": (
                        "SCORE_SECTION [{dimension}]: Return ONLY one numeric score in [1.0, 9.0].\n\n"
                        "{text}\n\nScore:"
                    ),
                    "min_score": 1.0,
                    "max_score": 9.0,
                    "audit_laws": False,
                    "output_dir": str(fit_dir),
                },
                "axis": {"max_iterations": 0, "representation": "ctree_recursive"},
            }
        )
        assert fit_res.status == "success"

        # Reset counters so Step 3 measures exact corpus-wide amortization cleanly
        call_counts["g_leaf"] = 0
        call_counts["g_merge"] = 0
        call_counts["f_readout"] = 0

        # -------------------------------------------------------------------
        # Step 3: Transfer frozen shared C-Tree across 2 leaf sizes via predict
        # -------------------------------------------------------------------
        fine_dir = args.output_dir / "predict_fine"
        coarse_dir = args.output_dir / "predict_coarse"
        preds_fine = treepo.predict(
            trees_fine,
            fit_res,
            output_dir=fine_dir,
            axis={"representation": "ctree_recursive"},
        )
        fine_g_calls = call_counts["g_leaf"] + call_counts["g_merge"]
        fine_f_calls = call_counts["f_readout"]
        fine_total_calls = fine_g_calls + fine_f_calls

        preds_coarse = treepo.predict(
            trees_coarse,
            fit_res,
            output_dir=coarse_dir,
            axis={"representation": "ctree_recursive"},
        )

        # Verify persisted tree_traces/ and audit_records/ (including root merges!)
        trace_files = [Path(p) for p in (preds_fine.artifacts.get("tree_traces") or ())]
        audit_files = [Path(p) for p in (preds_fine.artifacts.get("call_audit_records") or ())]
        assert trace_files and all(p.is_file() for p in trace_files)
        assert audit_files and all(p.is_file() for p in audit_files)

        persisted_audit_rows = [
            json.loads(line)
            for line in audit_files[-1].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        n_root_merges_logged = sum(
            1 for r in persisted_audit_rows if r.get("is_root") and r.get("call_kind") == "merge"
        )
        assert n_root_merges_logged == n_docs, (
            f"Expected {n_docs} root merge audit rows, got {n_root_merges_logged}"
        )

        # Amortization math: building 4 separate per-dimension trees would run g 4x!
        n_tree_calls_fine = sum(2 * len(t.leaves()) - 1 for t in trees_fine)
        shared_total_expected = n_tree_calls_fine + len(DIMENSIONS) * n_docs
        separate_total_expected = len(DIMENSIONS) * n_tree_calls_fine + len(DIMENSIONS) * n_docs
        call_reduction_pct = 100.0 * (1.0 - shared_total_expected / float(separate_total_expected))

        fine_telem = dict(preds_fine.artifacts.get("llm_telemetry") or {})
        shared_tokens = int(fine_telem.get("total_tokens", 0))
        approx_separate_tokens = int(
            round(shared_tokens * (separate_total_expected / float(shared_total_expected)))
        )

        print("\n[Step 2] Shared 4-Dimension C-Tree Amortization & Trace Persistence:")
        print(f"  Dimensions scored per doc:    {len(DIMENSIONS)} ({', '.join(DIMENSIONS)})")
        print(
            f"  Shared tree calls (fine):     {n_tree_calls_fine} g-calls + "
            f"{len(DIMENSIONS) * n_docs} section f-calls = {shared_total_expected} calls"
        )
        print(
            f"  Separate 4-tree baseline:     {len(DIMENSIONS) * n_tree_calls_fine} g-calls + "
            f"{len(DIMENSIONS) * n_docs} f-calls = {separate_total_expected} calls"
        )
        print(
            f"  Call amortization savings:    {call_reduction_pct:.1f}% fewer LLM calls "
            f"(logged tokens={shared_tokens:,} vs. ~{approx_separate_tokens:,} separate)"
        )
        if is_offline:
            assert fine_g_calls == n_tree_calls_fine
            assert fine_f_calls == len(DIMENSIONS) * n_docs
            assert fine_total_calls == shared_total_expected
        print(
            f"  Persisted trace files:        {len(trace_files)} tree_traces/, "
            f"{len(audit_files)} audit_records/ ({len(persisted_audit_rows)} call rows, "
            f"{n_root_merges_logged}/{n_docs} root merges verified)"
        )

        # Cross-tree disagreement diagnostics across all 4 dimensions
        print("\n[Step 3] Corollary 1 Cross-Tree Disagreement Across All 4 Dimensions:")
        dhdr = f"{'Dimension':<18} {'Mean|a-b|':>10} {'Disagree%':>10} {'L_hat(0.10)':>12} {'95% Boot CI':>19}"
        print(dhdr)
        print("-" * len(dhdr))
        diag_by_dim: dict[str, Any] = {}
        fine_by_dim: dict[str, np.ndarray] = {}
        coarse_by_dim: dict[str, np.ndarray] = {}
        for dim in DIMENSIONS:
            a = np.array(
                [_safe_float(row.get(dim) if isinstance(row, dict) else None) for row in preds_fine.scores],
                dtype=float,
            )
            b = np.array(
                [_safe_float(row.get(dim) if isinstance(row, dict) else None) for row in preds_coarse.scores],
                dtype=float,
            )
            fine_by_dim[dim] = a
            coarse_by_dim[dim] = b
            valid = np.isfinite(a) & np.isfinite(b)
            if not np.any(valid):
                diag_by_dim[dim] = {"n_obs": 0, "skipped_nonfinite": int(a.size)}
                print(f"{dim:<18} {'n/a':>10} {'n/a':>10} {'n/a':>12} {'[no finite pairs]':>19}")
                continue
            diag = cross_tree_disagreement_bound(a[valid], b[valid], eps=0.10, n_boot=1000, seed=0)
            diag_by_dim[dim] = diag.to_dict()
            print(
                f"{dim:<18} {diag.mean_abs_diff:>10.4f} {100.0 * diag.disagreement_rate:>9.1f}% "
                f"{diag.lower_bound:>12.4f} [{diag.ci_low:7.4f}, {diag.ci_high:7.4f}]"
            )

        # -------------------------------------------------------------------
        # Step 4: Audit 1 — Call-level sampling with logged propensities
        # -------------------------------------------------------------------
        call_audit = sample_tree_call_audit(preds_fine, n_calls=3, seed=0)
        assert call_audit.n_docs == n_docs
        assert call_audit.rho_min is not None and call_audit.rho_min > 0.0
        assert any(r.get("is_root") for r in call_audit.rows)
        # Illustrative 95% detection UCL if 0 failures are found on the audited calls
        det_ucl_zero = detection_ucl(x=0, n=call_audit.n_docs, rho_min=call_audit.rho_min, alpha=0.05)

        print("\n[Step 4] Audit 1 — Call-Level Audit Sample (sample_tree_call_audit):")
        print(
            f"  Sampled {call_audit.n_sampled_calls} of {call_audit.n_total_calls} total calls "
            f"across {call_audit.n_docs} docs (rho_min={call_audit.rho_min:.4f}, "
            f"root merges eligible: YES)"
        )
        print(
            f"  Zero-failure 95% detection UCL on this 16-doc pilot: delta^+_det = {det_ucl_zero:.4f}"
        )

        # -------------------------------------------------------------------
        # Step 5: Audit 2 — Disagreement-stratified design-based inference
        # -------------------------------------------------------------------
        primary_dim = "economic"
        valid_econ = np.isfinite(fine_by_dim[primary_dim]) & np.isfinite(coarse_by_dim[primary_dim])
        y_hat_econ = fine_by_dim[primary_dim][valid_econ]
        y_gold_econ = np.array(
            [full_gold[i][primary_dim] for i in range(n_docs) if valid_econ[i]], dtype=float
        )
        disagree_econ = np.abs(
            fine_by_dim[primary_dim][valid_econ] - coarse_by_dim[primary_dim][valid_econ]
        )
        true_mean_econ = float(np.mean(y_gold_econ))

        n_strat = min(8, max(4, y_hat_econ.size // 2))
        alloc = allocate_disagreement_strata(
            disagree_econ, n_total=n_strat, n_strata=2, strategy="neyman_proxy", pi_min=0.10
        )
        strat_idx = alloc.sample_indices(np.random.default_rng(7))
        strat_res = stratified_difference_estimate(
            y_hat_econ,
            alloc.strata_all,
            y_gold_econ[strat_idx],
            strat_idx,
            power_tune=True,
            crossfit=True,
            seed=7,
        )

        print(f"\n[Step 5] Audit 2 — Disagreement-Stratified DSL Inference ({primary_dim}, n=8/{n_docs}):")
        print(f"  True corpus mean:               {true_mean_econ:.4f}")
        print(
            f"  Naive plug-in (biased):         {strat_res.naive_plugin_estimate:.4f} "
            f"(error={strat_res.naive_plugin_estimate - true_mean_econ:+.4f})"
        )
        print(
            f"  Gold-only stratified:           {strat_res.gold_only_estimate:.4f} "
            f"+/- {strat_res.gold_only_se:.4f}"
        )
        print(
            f"  Stratified Power-Tuned DSL:     {strat_res.estimate:.4f} "
            f"+/- {strat_res.se:.4f}  95% t-CI=[{strat_res.ci_t[0]:.4f}, {strat_res.ci_t[1]:.4f}]"
        )

        # Export interactive HTML view of the first shared multi-dim C-Tree
        html_path = args.output_dir / "shared_multidim_ctree.html"
        write_tree_visualization_html(
            [trees_fine[0]],
            html_path,
            title="Tutorial 05: Shared 4-Dimension Policy Filing C-Tree",
        )

    summary_path = args.output_dir / "tutorial_05_summary.json"
    summary = {
        "status": "success",
        "offline_mock": is_offline,
        "model": model,
        "dimensions": list(DIMENSIONS),
        "n_docs": n_docs,
        "amortization": {
            "shared_g_calls": n_tree_calls_fine,
            "shared_f_calls": len(DIMENSIONS) * n_docs,
            "shared_total_calls": shared_total_expected,
            "separate_total_calls": separate_total_expected,
            "call_reduction_pct": round(call_reduction_pct, 2),
            "shared_total_tokens": shared_tokens,
            "approx_separate_tokens": approx_separate_tokens,
        },
        "trace_persistence": {
            "tree_trace_files": [str(p) for p in trace_files],
            "call_audit_files": [str(p) for p in audit_files],
            "n_persisted_call_rows": len(persisted_audit_rows),
            "n_root_merges_logged": n_root_merges_logged,
        },
        "corollary_1_by_dimension": diag_by_dim,
        "audit_1_call_sample": {
            "n_docs": call_audit.n_docs,
            "n_total_calls": call_audit.n_total_calls,
            "n_sampled_calls": call_audit.n_sampled_calls,
            "rho_min": call_audit.rho_min,
            "detection_ucl_zero_failures": det_ucl_zero,
        },
        "audit_2_stratified_dsl": {
            "dimension": primary_dim,
            "true_mean": true_mean_econ,
            "stratum_allocations": alloc.allocations,
            **strat_res.to_dict(),
        },
        "files": {
            "html": str(html_path),
            "summary": str(summary_path),
        },
    }
    write_json(summary_path, summary)
    print(
        f"\nstatus=success call_savings={call_reduction_pct:.1f}% "
        f"root_merges={n_root_merges_logged}/{n_docs} "
        f"rho_min={call_audit.rho_min:.4f} dsl_est={strat_res.estimate:.3f} "
        f"output={summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
