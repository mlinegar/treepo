#!/usr/bin/env python3
"""Tutorial 02: Pure-LLM Compression Trees, Anti-Abstention & Leaf-Size Diagnostics.

Demonstrates the Paper 1 pure-LLM C-Tree execution path through ``treepo.fit``,
``treepo.predict``, and ``treepo.audit.cross_tree_disagreement_bound``:

1. Role-explicit ``RolePromptPolicy`` (distinguishing ``LEAF`` excerpts from
   ``MERGE`` summaries under a single shared ``g`` operator).
2. Lossless ``no_mention_sentinel="[NO_RELEVANT_MENTION]"`` merge bypasses
   (zero LLM tokens spent when a child section has no relevant evidence).
3. Runtime ``META_REFUSAL_RE`` anti-abstention guard: in offline mode, our local
   mock injects one realistic LLM refusal on the first active merge call so you
   can see ``meta_refusal_retries`` recover automatically.
4. Fail-closed ``truncation_policy="skip_overflow"`` on an oversized document
   (zero silent truncation and zero wasted HTTP requests).
5. Frozen summarizer transfer across two leaf sizes via ``treepo.predict(...)``
   and Corollary 1's label-free cross-tree disagreement lower bound with
   document-cluster bootstrap CIs.

Run offline (default, < 3s, zero GPU/API keys):
    uv run python examples/tutorials/02_pure_llm_ctree_and_diagnostics.py

Run against a live vLLM / SGLang / OpenAI-compatible server:
    uv run python examples/tutorials/02_pure_llm_ctree_and_diagnostics.py \
        --api-base http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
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
from treepo.audit import cross_tree_disagreement_bound
from treepo.chunking import chunk_batch_to_tree_records
from treepo.methods.llm import (
    META_REFUSAL_RE,
    NO_MENTION_SENTINEL,
    RolePromptPolicy,
    prompted_ctree_g_artifact,
)
from treepo.tree import TreeNode, TreeRecord

_CUE_RE = re.compile(r"(PRO_MARKET|PRO_WELFARE)\[(\d+)\]")


def build_policy_corpus() -> tuple[list[str], list[str], list[str], list[float]]:
    """Build 12 realistic multi-section policy documents clustered across 4 parties."""

    parties = ("Civic_Union", "Labor_Alliance", "Green_Renewal", "Free_Enterprise")
    # Baseline economic stance per party in [-1, 1] (negative = welfare, positive = market)
    party_bias = {
        "Civic_Union": 0.25,
        "Labor_Alliance": -0.60,
        "Green_Renewal": -0.25,
        "Free_Enterprise": 0.70,
    }
    doc_ids: list[str] = []
    party_ids: list[str] = []
    docs: list[str] = []
    gold_scores: list[float] = []

    for idx in range(12):
        party = parties[idx % len(parties)]
        election_year = 2018 + 4 * (idx // len(parties))
        doc_id = f"{party}_{election_year}"
        stance = party_bias[party] + 0.12 * ((idx % 3) - 1)
        stance = max(-0.9, min(0.9, stance))

        market_pts = max(1, int(round(5.0 * (1.0 + stance))))
        welfare_pts = max(1, int(round(5.0 * (1.0 - stance))))
        # Vary sparsity across parties so party-cluster bootstrap CIs are non-degenerate
        # while still triggering lossless no_mention_sentinel bypasses in the 4-doc pilot.
        sparse = (idx in {0, 2, 4, 6, 9})

        sec1 = (
            f"# Chapter 1: Economic Platform ({party}, {election_year})\n\n"
            f"We advance clear fiscal priorities backed by PRO_MARKET[{market_pts}] regulatory "
            "simplification for export startups alongside PRO_WELFARE"
            f"[{welfare_pts}] investments in vocational clinics and public rail corridors. "
            "Small firms benefit from predictable multi-year depreciation rules, transparent "
            "municipal tenders, and open credit registries across regional chambers.\n\n"
        )
        sec2 = (
            "# Chapter 2: Administrative Bylaws and Conference Schedule\n\n"
            "PROCEDURAL_BOILERPLATE: Delegate registration opens at 08:30 in Hall B. "
            "Credentials committees verify quorum rosters under Standing Order 17, "
            "circulate archival minutes, and assign simultaneous translation booths for "
            "all parliamentary working groups. No fiscal or economic proposals appear in "
            "this procedural annex; see Appendix D for room maps and accessibility contacts.\n\n"
        )
        sec3 = (
            "# Chapter 3: Social Insurance and Enterprise Growth\n\n"
            + (
                "PROCEDURAL_BOILERPLATE: Regional committee nominations follow alphabetical "
                "rotation schedules approved during the spring plenary. Ballots are archived "
                "by the clerk's office with standardized timestamp certificates and public "
                "observer logs.\n\n"
                if sparse
                else (
                    f"Our budget balances PRO_MARKET[{max(1, market_pts - 1)}] private capital "
                    f"formation with PRO_WELFARE[{max(1, welfare_pts + 1)}] childcare expansion "
                    "and portable pension accounts. Independent fiscal monitors publish annual "
                    "incidence tables showing net household gains across income quintiles.\n\n"
                )
            )
        )
        sec4 = (
            "# Chapter 4: Trade, Innovation, and Regional Cohesion\n\n"
            + (
                "PROCEDURAL_BOILERPLATE: Inter-municipal liaison officers convene quarterly "
                "to maintain mailing lists, website archives, and bilingual formatting rules "
                "for conference proceedings.\n"
                if sparse
                else (
                    f"Cross-border logistics pacts emphasize PRO_MARKET[{market_pts + 1}] "
                    f"customs automation paired with PRO_WELFARE[{max(1, welfare_pts)}] "
                    "retraining stipends for displaced industrial workers.\n"
                )
            )
        )

        text = sec1 + sec2 + sec3 + sec4
        doc_ids.append(doc_id)
        party_ids.append(party)
        docs.append(text)
        gold_scores.append(round(stance, 3))

    return doc_ids, party_ids, docs, gold_scores


def make_offline_responder(*, inject_one_refusal: bool = True):
    """Create a deterministic OpenAI-compatible mock responder for Tutorial 02."""

    lock = threading.Lock()
    state = {"refusal_injected": False, "merge_depth_counter": 0}

    def responder(payload: dict[str, Any], _call_idx: int) -> tuple[int, dict[str, Any]]:
        messages = list(payload.get("messages") or ())
        sys_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        p_toks = approx_tokens(sys_text + "\n" + user_text)

        # 1. Readout f call: score the final root summary in [-1, 1]
        if "SCORE_POLICY:" in user_text:
            cues = _CUE_RE.findall(user_text)
            m_sum = sum(int(v) for k, v in cues if k == "PRO_MARKET")
            w_sum = sum(int(v) for k, v in cues if k == "PRO_WELFARE")
            merge_hops = user_text.count("[MERGED]")
            if m_sum + w_sum == 0:
                score = 0.0
            else:
                raw = (m_sum - w_sum) / float(m_sum + w_sum)
                # Slight depth-dependent compression drift so fine (2 merge hops) vs.
                # coarse (1 merge hop) trees show realistic disagreement on dense docs,
                # while sparse sentinel-bypassed docs stay exactly invariant.
                drift = 0.13 * merge_hops if m_sum >= w_sum else -0.13 * merge_hops
                score = max(-1.0, min(1.0, raw + drift))
            return ok_completion(f"{score:.3f}", prompt_tokens=p_toks, completion_tokens=4)

        # 2. Merge g call
        if "PART A" in user_text and "PART B" in user_text:
            with lock:
                should_refuse = (
                    inject_one_refusal and not state["refusal_injected"] and len(messages) == 2
                )
                if should_refuse:
                    state["refusal_injected"] = True
            if should_refuse:
                # Realistic meta-refusal caught automatically by META_REFUSAL_RE
                return ok_completion(
                    "It appears you provided two previous AI analyses rather than the "
                    "original manifesto; please paste the original text.",
                    prompt_tokens=p_toks,
                )
            cues = _CUE_RE.findall(user_text)
            if not cues:
                return ok_completion(NO_MENTION_SENTINEL, prompt_tokens=p_toks)
            m_sum = sum(int(v) for k, v in cues if k == "PRO_MARKET")
            w_sum = sum(int(v) for k, v in cues if k == "PRO_WELFARE")
            hops = user_text.count("[MERGED]") + 1
            hop_markers = " ".join("[MERGED]" for _ in range(hops))
            brief = (
                f"{hop_markers} Unified policy brief preserving PRO_MARKET[{m_sum}] and "
                f"PRO_WELFARE[{w_sum}] evidence across combined sections."
            )
            return ok_completion(brief, prompt_tokens=p_toks)

        # 3. Leaf g call
        cues = _CUE_RE.findall(user_text)
        if not cues or ("PROCEDURAL_BOILERPLATE" in user_text and not cues):
            return ok_completion(NO_MENTION_SENTINEL, prompt_tokens=p_toks)
        m_sum = sum(int(v) for k, v in cues if k == "PRO_MARKET")
        w_sum = sum(int(v) for k, v in cues if k == "PRO_WELFARE")
        leaf_brief = (
            f"Excerpt policy summary: PRO_MARKET[{m_sum}] and PRO_WELFARE[{w_sum}] "
            "substantive cues."
        )
        return ok_completion(leaf_brief, prompt_tokens=p_toks)

    return responder


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tutorials/02_pure_llm_ctree_and_diagnostics"),
        help="Directory for fit/predict artifacts and tutorial summary JSON.",
    )
    add_llm_endpoint_args(parser, default_model="mock-ctree-7b", default_concurrency=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    doc_ids, party_ids, docs, gold_scores = build_policy_corpus()
    # Build two label-free leaf partitions: fine (~4 leaves) vs. coarse (~2 leaves)
    trees_fine = chunk_batch_to_tree_records(
        doc_ids,
        docs,
        algorithm="balanced_dp",
        target_size=360,
        root_labels=gold_scores,
        splits=["eval"] * len(docs),
    )
    trees_coarse = chunk_batch_to_tree_records(
        doc_ids,
        docs,
        algorithm="balanced_dp",
        target_size=750,
        root_labels=gold_scores,
        splits=["eval"] * len(docs),
    )

    policy = RolePromptPolicy(
        dimension="economic_left_right",
        custom_instruction=(
            "Preserve all market-regulation and social-welfare stance evidence verbatim "
            "with directional cues; drop procedural conference text."
        ),
    )

    print("=" * 78)
    print("Tutorial 02: Pure-LLM C-Trees, Anti-Abstention & Leaf-Size Diagnostics")
    print("=" * 78)
    print(
        f"Corpus: {len(docs)} policy manifestos across {len(set(party_ids))} parties | "
        f"fine leaves/doc: {min(len(t.leaves()) for t in trees_fine)}-{max(len(t.leaves()) for t in trees_fine)}, "
        f"coarse leaves/doc: {min(len(t.leaves()) for t in trees_coarse)}-{max(len(t.leaves()) for t in trees_coarse)}"
    )

    responder = make_offline_responder(inject_one_refusal=True)
    with open_llm_endpoint(args, responder=responder) as (api_base, model, api_key, is_offline, srv):
        mode_label = "offline localhost OpenAI mock" if is_offline else f"live endpoint ({api_base})"
        print(f"Serving backend: {mode_label} | model={model}")

        # -------------------------------------------------------------------
        # Step 1: Fit/run pure-LLM C-Tree with RolePromptPolicy, sentinel
        #         merge bypass, and META_REFUSAL_RE anti-abstention guard
        # -------------------------------------------------------------------
        fit_res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "f_mode": "frozen",
                "train_data": trees_fine[:4],
                "eval_data": trees_fine[:4],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(
                        role_prompt_policy=policy,
                        no_mention_sentinel=NO_MENTION_SENTINEL,
                    ),
                },
                "backend_config": {
                    "api_base": api_base,
                    "api_key": api_key,
                    "model": model,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "max_concurrency": args.max_concurrency,
                    "no_mention_sentinel": NO_MENTION_SENTINEL,
                    "enable_meta_refusal_guard": True,
                    "truncation_policy": "skip_overflow",
                    "prompt_template": (
                        "SCORE_POLICY: Return ONLY one number in [-1.0, 1.0] "
                        "(-1 = strong welfare, +1 = strong market).\n\n{text}\n\nScore:"
                    ),
                    "min_score": -1.0,
                    "max_score": 1.0,
                    "audit_laws": False,
                    "output_dir": str(args.output_dir / "fit_fine_pilot"),
                },
                "axis": {"max_iterations": 0, "representation": "ctree_recursive"},
            }
        )
        assert fit_res.status == "success"
        pilot_telem = dict(fit_res.artifacts.get("llm_telemetry") or {})
        pilot_bypasses = int(pilot_telem.get("bypass_calls", 0))
        pilot_refusal_retries = int(pilot_telem.get("meta_refusal_retries", 0))
        if is_offline:
            assert pilot_refusal_retries >= 1, "Expected offline meta-refusal recovery"
            assert pilot_bypasses >= 1, "Expected lossless no_mention_sentinel merge bypasses"

        print("\n[Step 1] Pure-LLM C-Tree Execution (RolePromptPolicy + Guards):")
        print(f"  no_mention_sentinel:        {NO_MENTION_SENTINEL}")
        print(f"  Lossless merge bypasses:    {pilot_bypasses} (0 tokens spent on empty merges)")
        print(
            f"  META_REFUSAL_RE retries:    {pilot_refusal_retries} "
            f"(pattern compiled: {META_REFUSAL_RE.pattern[:48]}...)"
        )
        print(f"  Pilot total tokens logged:  {pilot_telem.get('total_tokens', 0)}")

        # -------------------------------------------------------------------
        # Step 2: Fail-closed truncation_policy="skip_overflow" demonstration
        # -------------------------------------------------------------------
        calls_before_ov = len(srv.chat_requests) if srv is not None else 0
        oversized_text = ("Long parliamentary budgetary annex clause. " * 400).strip()
        overflow_tree = TreeRecord(
            tree_id="oversized_annex_doc",
            text=oversized_text,
            root_label=0.0,
            nodes=(TreeNode(node_id="root", unit_type="root", text=oversized_text),),
            metadata={"split": "eval"},
        )
        ov_res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "identity",
                "train_data": [overflow_tree],
                "eval_data": [overflow_tree],
                "backend_config": {
                    "api_base": api_base,
                    "api_key": api_key,
                    "model": model,
                    "max_context_tokens": 300,
                    "truncation_policy": "skip_overflow",
                    "prompt_template": "SCORE_POLICY:\n{text}\n\nScore:",
                    "audit_laws": False,
                    "output_dir": str(args.output_dir / "overflow_guard"),
                },
                "axis": {"max_iterations": 0, "representation": "full_doc_direct", "leaf_count": 1},
            }
        )
        ov_telem = dict(ov_res.artifacts.get("llm_telemetry") or {})
        calls_during_ov = (len(srv.chat_requests) - calls_before_ov) if srv is not None else None
        assert int(ov_telem.get("overflow_count", 0)) == 1
        assert np.isnan(ov_res.scores[0])
        if is_offline:
            assert calls_during_ov == 0, "skip_overflow must not send truncated HTTP calls"

        print("\n[Step 2] Fail-Closed Overflow Protection (truncation_policy='skip_overflow'):")
        print(
            f"  Oversized doc ({len(oversized_text):,} chars > max_context_tokens=300): "
            f"overflow_count={ov_telem.get('overflow_count')} | "
            f"score={ov_res.scores[0]} | HTTP calls sent={calls_during_ov}"
        )

        # -------------------------------------------------------------------
        # Step 3: Frozen transfer across 2 leaf sizes + Corollary 1 diagnostic
        # -------------------------------------------------------------------
        preds_fine = treepo.predict(
            trees_fine,
            fit_res,
            output_dir=args.output_dir / "predict_fine",
            axis={"representation": "ctree_recursive"},
        )
        preds_coarse = treepo.predict(
            trees_coarse,
            fit_res,
            output_dir=args.output_dir / "predict_coarse",
            axis={"representation": "ctree_recursive"},
        )

        scores_fine = np.asarray(preds_fine.scores, dtype=float)
        scores_coarse = np.asarray(preds_coarse.scores, dtype=float)
        abs_diff = np.abs(scores_fine - scores_coarse)
        eps = 0.05
        diag = cross_tree_disagreement_bound(
            scores_fine,
            scores_coarse,
            eps=eps,
            doc_clusters=party_ids,
            n_boot=1000,
            seed=0,
        )

        print("\n[Step 3] Label-Free Cross-Tree Disagreement Diagnostic (Corollary 1):")
        print(f"  Tolerance eps = {diag.eps:.3f} (disagreement threshold 2*eps = {diag.threshold:.3f})")
        print(
            f"  Disagreement rate:     {diag.disagreement_rate:.3f} "
            f"({diag.n_disagreements}/{diag.n_obs} docs)"
        )
        print(
            f"  Mean |fine - coarse|:  {diag.mean_abs_diff:.4f}  "
            f"(max = {diag.max_abs_diff:.4f})"
        )
        print(
            f"  Corollary 1 lower bound L_hat(eps) = {diag.lower_bound:.4f}  "
            f"95% party-cluster bootstrap CI = [{diag.ci_low:.4f}, {diag.ci_high:.4f}] "
            f"(clusters={diag.n_clusters})"
        )

        fine_telem = dict(preds_fine.artifacts.get("llm_telemetry") or {})
        coarse_telem = dict(preds_coarse.artifacts.get("llm_telemetry") or {})

    summary_path = args.output_dir / "tutorial_02_summary.json"
    summary = {
        "status": "success",
        "offline_mock": is_offline,
        "model": model,
        "n_docs": len(docs),
        "pilot_guards": {
            "no_mention_sentinel": NO_MENTION_SENTINEL,
            "bypass_calls": pilot_bypasses,
            "meta_refusal_retries": pilot_refusal_retries,
            "overflow_count": int(ov_telem.get("overflow_count", 0)),
            "overflow_score_is_nan": bool(np.isnan(ov_res.scores[0])),
        },
        "transfer": {
            "fine_scores": [round(float(x), 4) for x in scores_fine],
            "coarse_scores": [round(float(x), 4) for x in scores_coarse],
            "mean_abs_diff": float(np.mean(abs_diff)),
            "fine_total_tokens": int(fine_telem.get("total_tokens", 0)),
            "coarse_total_tokens": int(coarse_telem.get("total_tokens", 0)),
            "fine_bypass_calls": int(fine_telem.get("bypass_calls", 0)),
        },
        "corollary_1_diagnostic": diag.to_dict(),
    }
    write_json(summary_path, summary)
    print(
        f"\nstatus=success bypasses={pilot_bypasses} refusal_retries={pilot_refusal_retries} "
        f"overflow={ov_telem.get('overflow_count')} L_hat={diag.lower_bound:.4f} "
        f"output={summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
