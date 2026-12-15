"""Comprehensive Paper 1 pure-LLM, DSPy local-law, and FNO regression test suite.

Covers QC Matrix Categories A, B, C (root-merge inclusion, _infer_law_kind,
resummary_ops, by_law_kind), D (fresh-subprocess import laziness), and Tier 2
FNO merge-mask / stage-2 snapshot-role fixes using stdlib ThreadingHTTPServer.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import treepo
from treepo.llm.json_records import TokenUsage
from treepo.methods._fno_config import NeuralOperatorFamilyConfig
from treepo.methods._fno_targets import _tree_node_targets
from treepo.methods._llm_tree import (
    extract_section,
    is_all_sections_no_mention,
    is_meta_refusal,
)
from treepo.methods.llm import (
    NO_MENTION_SENTINEL,
    RolePromptPolicy,
    chunk_and_average_no_merge_g_artifact,
    exact_additive_merge_g_artifact,
    prompted_ctree_g_artifact,
)
from treepo.tree import TreeNode, TreeRecord, build_balanced_tree_record


class _MockOpenAIServer:
    """Thread-safe local OpenAI-compatible HTTP server on an ephemeral port."""

    def __init__(self, responder, *, model_id: str = "mock-model") -> None:
        self.responder = responder
        self.model_id = str(model_id)
        self.lock = threading.Lock()
        self.model_requests = 0
        self.chat_requests: list[dict[str, Any]] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def do_GET(self) -> None:  # noqa: N802
                if self.path.endswith("/models"):
                    with outer.lock:
                        outer.model_requests += 1
                    body = json.dumps({"data": [{"id": outer.model_id}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw) if raw else {}
                with outer.lock:
                    call_idx = len(outer.chat_requests)
                    outer.chat_requests.append(payload)
                status, response_body = outer.responder(payload, call_idx)
                body = json.dumps(response_body).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def _ok_completion(
    content: str,
    *,
    prompt_tokens: int = 12,
    completion_tokens: int = 5,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    model: str = "mock-model",
) -> tuple[int, dict[str, Any]]:
    return (
        200,
        {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
    )


def _make_balanced_trees(
    n_docs: int,
    n_leaves: int,
    *,
    split: str = "test",
    prefix: str = "doc",
    with_internal_labels: bool = True,
) -> list[TreeRecord]:
    trees: list[TreeRecord] = []
    for i in range(n_docs):
        leaves = [
            TreeNode(
                node_id=f"leaf_{j}",
                unit_type="leaf",
                text=f"{prefix}_{i} chunk_{j} evidence alpha_{i}_{j} score_hint={0.1 * ((i + j) % 9 + 1):.1f}",
                level=0,
                position=j,
                label=float(0.1 * ((i + j) % 9 + 1)),
            )
            for j in range(n_leaves)
        ]
        rec = build_balanced_tree_record(
            tree_id=f"{prefix}_{i}",
            doc_id=f"{prefix}_{i}",
            leaves=leaves,
            root_label=float(0.1 * (i % 9 + 1)),
            metadata={"split": split, "doc_id": f"{prefix}_{i}"},
        )
        if with_internal_labels:
            relabeled = []
            for node in rec.nodes:
                if node.label is None:
                    relabeled.append(
                        TreeNode(
                            node_id=node.node_id,
                            unit_type=node.unit_type,
                            text=node.text,
                            level=node.level,
                            position=node.position,
                            label=float(0.1 * ((i + node.position) % 9 + 1)),
                            parent_id=node.parent_id,
                            left_child_id=node.left_child_id,
                            right_child_id=node.right_child_id,
                            metadata=dict(node.metadata or {}),
                        )
                    )
                else:
                    relabeled.append(node)
            rec = TreeRecord(
                tree_id=rec.tree_id,
                doc_id=rec.doc_id,
                text=rec.text,
                root_label=rec.root_label,
                nodes=tuple(relabeled),
                metadata=dict(rec.metadata or {}),
            )
        trees.append(rec)
    return trees


def _strip_latency(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_latency(v) for k, v in obj.items() if k != "latency_ms"}
    if isinstance(obj, list):
        return [_strip_latency(v) for v in obj]
    return obj


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Category A: Meta-refusal, Sentinel Bypass, Truncation Policies,
# Concurrency Parity, and Partial Checkpoint/Resume
# ---------------------------------------------------------------------------


def test_meta_refusal_recovery_and_persistent_refusal_recorded(tmp_path: Path) -> None:
    mode = {"persistent": False}
    first_refusal = {"done": False}
    refusal_text = (
        "It appears you provided two previous AI analyses rather than the original "
        "manifesto; please paste the manifesto."
    )

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        sys_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        user_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        if "SCORE_DOC" in user_txt:
            return _ok_completion("0.62", prompt_tokens=10, completion_tokens=3)
        if "merging" in sys_txt.lower() or "PART A" in user_txt:
            if mode["persistent"]:
                return _ok_completion(refusal_text, prompt_tokens=20, completion_tokens=14)
            if not first_refusal["done"] and len(msgs) == 2:
                first_refusal["done"] = True
                return _ok_completion(refusal_text, prompt_tokens=20, completion_tokens=14)
            return _ok_completion("Recovered cohesive merge summary.", prompt_tokens=25, completion_tokens=7)
        return _ok_completion("Substantive leaf summary.", prompt_tokens=14, completion_tokens=5)

    tree = build_balanced_tree_record(
        tree_id="refusal_doc",
        leaves=["left content", "right content"],
        root_label=0.62,
        metadata={"split": "test"},
    )
    with _MockOpenAIServer(responder) as srv:
        # Case A: Recover on corrective turn
        res_ok = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tree],
                "eval_data": [tree],
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_refusal_retries": 2,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "recovered"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert res_ok.artifacts["llm_telemetry"]["meta_refusal_retries"] == 1
        assert res_ok.artifacts["llm_telemetry"]["meta_refusal_detected_count"] == 0
        assert float(res_ok.scores[0]) == pytest.approx(0.62)

        # Case B: Persistent refusal (retries exhausted) -> fail-visible in traces & audit rows
        mode["persistent"] = True
        res_bad = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tree],
                "eval_data": [tree],
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_refusal_retries": 2,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "persistent"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert res_bad.artifacts["llm_telemetry"]["meta_refusal_retries"] == 2
        assert res_bad.artifacts["llm_telemetry"]["meta_refusal_detected_count"] == 1

        trace_rows = _read_jsonl(res_bad.artifacts["tree_traces"][0])
        merge_nodes = [n for n in trace_rows[0]["nodes"] if n["call_kind"] == "merge"]
        assert len(merge_nodes) == 1
        assert merge_nodes[0]["meta_refusal_detected"] is True
        assert merge_nodes[0]["meta_refusal_retries"] == 2

        audit_rows = _read_jsonl(res_bad.artifacts["call_audit_records"][0])
        root_audit = [r for r in audit_rows if r["is_root"]]
        assert len(root_audit) == 1
        assert root_audit[0]["meta_refusal_detected"] is True


def test_lossless_sentinel_bypass_zero_merge_calls_and_exact_root_text(tmp_path: Path) -> None:
    merge_http_calls = {"n": 0}
    scorer_inputs: list[str] = []
    exact_leaf_1 = "EXACT_LEAF_1_EVIDENCE: Strong market liberalization stance."

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        sys_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        user_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        if "SCORE_DOC" in user_txt:
            scorer_inputs.append(user_txt)
            return _ok_completion("0.77", prompt_tokens=11, completion_tokens=3)
        if "merging" in sys_txt.lower() or "PART A" in user_txt:
            merge_http_calls["n"] += 1
            return _ok_completion("SHOULD_NOT_BE_CALLED")
        if "ACTIVE_LEAF_1" in user_txt:
            return _ok_completion(exact_leaf_1, prompt_tokens=15, completion_tokens=8)
        return _ok_completion(NO_MENTION_SENTINEL, prompt_tokens=9, completion_tokens=3)

    tree = build_balanced_tree_record(
        tree_id="sparse_4leaf",
        leaves=["empty 0", "ACTIVE_LEAF_1 text", "empty 2", "empty 3"],
        root_label=0.77,
        metadata={"split": "test"},
    )
    with _MockOpenAIServer(responder) as srv:
        res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tree],
                "eval_data": [tree],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(no_mention_sentinel=NO_MENTION_SENTINEL)
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "no_mention_sentinel": NO_MENTION_SENTINEL,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "sentinel"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 4},
            }
        )
        assert res.status == "success"
        # All 3 binary merges bypass losslessly -> ZERO merge HTTP calls!
        assert merge_http_calls["n"] == 0
        assert len(scorer_inputs) == 1
        assert exact_leaf_1 in scorer_inputs[0]
        assert float(res.scores[0]) == pytest.approx(0.77)

        traces = _read_jsonl(res.artifacts["tree_traces"][0])
        assert traces[0]["root_summary"] == exact_leaf_1
        merge_nodes = [n for n in traces[0]["nodes"] if n["call_kind"] == "merge"]
        assert len(merge_nodes) == 3
        for mnode in merge_nodes:
            assert mnode["bypass"] in {
                "left_no_mention_carry_right",
                "right_no_mention_carry_left",
                "both_no_mention",
            }
            assert mnode["total_tokens"] == 0


def test_truncation_policies_skip_overflow_error_and_explicit_prefix(tmp_path: Path) -> None:
    def responder(payload: dict[str, Any], _idx: int):
        return _ok_completion("0.55", prompt_tokens=50, completion_tokens=3)

    big_text = ("policy manifesto sentence " * 400).strip()
    big_tree = TreeRecord(
        tree_id="huge_doc",
        doc_id="huge_doc",
        text=big_text,
        root_label=0.55,
        nodes=(TreeNode(node_id="root", unit_type="root", text=big_text),),
        metadata={"split": "test"},
    )

    with _MockOpenAIServer(responder) as srv:
        # 1. skip_overflow -> 0 HTTP calls, status == context_overflow, results.json overflow_count == 1
        res_skip = treepo.fit(
            {
                "family": "llm",
                "g_mode": "identity",
                "train_data": [big_tree],
                "eval_data": [big_tree],
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_context_tokens": 320,
                    "prompt_overhead_tokens": 64,
                    "truncation_policy": "skip_overflow",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "skip_ov"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 1},
            }
        )
        assert len(srv.chat_requests) == 0
        assert np.isnan(res_skip.scores[0])
        traces = _read_jsonl(res_skip.artifacts["tree_traces"][0])
        assert traces[0]["status"] == "context_overflow"
        results_json = json.loads(Path(res_skip.artifacts["results_json"]).read_text(encoding="utf-8"))
        assert results_json["cost"]["marginal_inference"]["overflow_count"] == 1
        assert results_json["cost"]["marginal_inference"]["llm_telemetry"]["overflow_count"] == 1

        # 2. error -> raises loudly with 0 HTTP calls
        with pytest.raises(ValueError, match="max_context_tokens"):
            treepo.fit(
                {
                    "family": "llm",
                    "g_mode": "identity",
                    "train_data": [big_tree],
                    "eval_data": [big_tree],
                    "backend_config": {
                        "api_base": srv.base_url,
                        "model": "mock-model",
                        "max_context_tokens": 320,
                        "prompt_overhead_tokens": 64,
                        "truncation_policy": "error",
                        "audit_laws": False,
                        "output_dir": str(tmp_path / "err_ov"),
                    },
                    "axis": {"max_iterations": 0, "leaf_count": 1},
                }
            )
        assert len(srv.chat_requests) == 0

        # 3. explicit_prefix -> makes HTTP call and records truncated=True + chars_dropped > 0
        res_pref = treepo.fit(
            {
                "family": "llm",
                "g_mode": "identity",
                "train_data": [big_tree],
                "eval_data": [big_tree],
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_context_tokens": 320,
                    "prompt_overhead_tokens": 64,
                    "truncation_policy": "explicit_prefix",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "prefix_ov"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 1},
            }
        )
        assert len(srv.chat_requests) == 1
        assert float(res_pref.scores[0]) == pytest.approx(0.55)
        assert res_pref.artifacts["llm_telemetry"]["truncated_count"] == 1
        pref_traces = _read_jsonl(res_pref.artifacts["tree_traces"][0])
        assert pref_traces[0]["truncated"] is True
        assert int(pref_traces[0]["chars_dropped"]) > 0


def test_deterministic_concurrency_parity_10_docs_5_leaves_with_jitter(tmp_path: Path) -> None:
    def responder(payload: dict[str, Any], idx: int):
        # Deterministic per-request jitter in [1ms, 10ms] to shuffle worker completion order
        rng = random.Random(idx * 7919 + len(json.dumps(payload)))
        time.sleep(0.001 + rng.random() * 0.009)
        msgs = payload.get("messages") or []
        user_txt = str(msgs[-1].get("content", ""))
        if "SCORE_DOC" in user_txt:
            val = 0.1 + 0.001 * (sum(ord(c) for c in user_txt) % 800)
            return _ok_completion(f"{val:.4f}", prompt_tokens=15, completion_tokens=4)
        digest = sum((k + 1) * ord(ch) for k, ch in enumerate(user_txt)) % 100000
        return _ok_completion(f"state_{digest}", prompt_tokens=18, completion_tokens=6)

    trees = _make_balanced_trees(10, 5, split="test")
    with _MockOpenAIServer(responder) as srv:
        base_cfg = {
            "family": "llm",
            "g_mode": "fixed",
            "train_data": trees,
            "eval_data": trees,
            "initial_artifacts": {"g": prompted_ctree_g_artifact()},
            "axis": {"max_iterations": 0, "leaf_count": 5},
        }
        res_seq = treepo.fit(
            {
                **base_cfg,
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 1,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "seq_10x5"),
                },
            }
        )
        res_par = treepo.fit(
            {
                **base_cfg,
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 8,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "par_10x5"),
                },
            }
        )

    assert np.array_equal(res_seq.scores, res_par.scores)
    seq_traces = _strip_latency(_read_jsonl(res_seq.artifacts["tree_traces"][0]))
    par_traces = _strip_latency(_read_jsonl(res_par.artifacts["tree_traces"][0]))
    assert seq_traces == par_traces

    seq_audit = _strip_latency(_read_jsonl(res_seq.artifacts["call_audit_records"][0]))
    par_audit = _strip_latency(_read_jsonl(res_par.artifacts["call_audit_records"][0]))
    assert seq_audit == par_audit

    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "total_calls"):
        assert res_seq.artifacts["llm_telemetry"][key] == res_par.artifacts["llm_telemetry"][key]


def test_partial_checkpoint_resume_4_of_10_docs(tmp_path: Path) -> None:
    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_txt = str(msgs[-1].get("content", ""))
        if "SCORE_DOC" in user_txt:
            val = 0.2 + 0.001 * (sum(ord(c) for c in user_txt) % 700)
            return _ok_completion(f"{val:.4f}", prompt_tokens=14, completion_tokens=4)
        digest = sum((k + 1) * ord(ch) for k, ch in enumerate(user_txt)) % 100000
        return _ok_completion(f"sum_{digest}", prompt_tokens=16, completion_tokens=5)

    trees = _make_balanced_trees(10, 3, split="test")
    # 3 leaves -> 5 g calls + 1 f call = 6 HTTP calls per doc
    calls_per_doc = 6
    ckpt_path = tmp_path / "partial_ckpt.jsonl"

    with _MockOpenAIServer(responder) as srv:
        # Run 1: Unbroken reference on all 10 docs (no checkpoint)
        ref_res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees,
                "eval_data": trees,
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 4,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "ref_10"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 3},
            }
        )
        assert len(srv.chat_requests) == 10 * calls_per_doc

        # Run 2: First 4 docs populate checkpoint
        before_part1 = len(srv.chat_requests)
        treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees[:4],
                "eval_data": trees[:4],
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 4,
                    "trace_checkpoint_path": str(ckpt_path),
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "part_4"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 3},
            }
        )
        assert len(srv.chat_requests) - before_part1 == 4 * calls_per_doc
        assert len(_read_jsonl(ckpt_path)) == 4

        # Run 3: All 10 docs resume from checkpoint -> ONLY the remaining 6 docs hit server!
        before_resume = len(srv.chat_requests)
        resumed = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees,
                "eval_data": trees,
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 4,
                    "trace_checkpoint_path": str(ckpt_path),
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "resumed_10"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 3},
            }
        )
        assert len(srv.chat_requests) - before_resume == 6 * calls_per_doc
        assert np.array_equal(resumed.scores, ref_res.scores)
        assert _strip_latency(_read_jsonl(resumed.artifacts["tree_traces"][0])) == _strip_latency(
            _read_jsonl(ref_res.artifacts["tree_traces"][0])
        )


# ---------------------------------------------------------------------------
# Category B: Native DSPy 3 without dspy.configure, Zero-Shot, Label-Only g,
# gold_fraction Leakage Audit, Partial 6-Dim Benoit, and All 8 Arms
# ---------------------------------------------------------------------------


def test_native_dspy3_fresh_subprocess_no_global_configure_extra_body_and_reload(
    tmp_path: Path,
) -> None:
    pytest.importorskip("dspy")

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        sys_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        if "prediction_json" in sys_txt:
            content = "[[ ## prediction_json ## ]]\n0.45\n\n[[ ## completed ## ]]"
        else:
            content = "[[ ## state ## ]]\nConcise analytical summary.\n\n[[ ## completed ## ]]"
        return _ok_completion(content, prompt_tokens=18, completion_tokens=6)

    fit_dir = tmp_path / "native_fit"
    pred_dir = tmp_path / "native_pred"

    with _MockOpenAIServer(responder) as srv:
        fit_script = f"""
import json
from pathlib import Path
import dspy
import treepo
from treepo.tree import TreeNode, build_balanced_tree_record

assert dspy.settings.lm is None
trees = []
for i in range(4):
    leaves = [
        TreeNode(node_id=f"leaf_{{j}}", unit_type="leaf", text=f"doc {{i}} chunk {{j}}", level=0, position=j, label=0.45)
        for j in range(2)
    ]
    trees.append(build_balanced_tree_record(tree_id=f"doc_{{i}}", doc_id=f"doc_{{i}}", leaves=leaves, root_label=0.45, metadata={{"split": "train"}}))

fit_res = treepo.fit({{
    "family": "dspy",
    "f_mode": "frozen",
    "local_law_weight": 1.0,
    "train_data": trees,
    "eval_data": trees[:2],
    "seed": 0,
    "backend_config": {{
        "lm_config": {{
            "model": "openai/mock-model",
            "api_base": {srv.base_url!r},
            "api_key": "EMPTY",
            "seed": 0,
            "cache": False,
            "extra_body": {{"chat_template_kwargs": {{"enable_thinking": False}}}},
        }},
        "max_completion_tokens": 128,
        "max_concurrency": 2,
        "audit_laws": False,
        "optimizer_kwargs": {{"max_bootstrapped_demos": 1, "max_labeled_demos": 1}},
        "output_dir": {str(fit_dir)!r},
    }},
    "axis": {{"max_iterations": 2, "leaf_count": 2}},
}})
assert dspy.settings.lm is None
assert fit_res.status == "success"
assert fit_res.summary["g_contract"]["learned_this_run"] is True
assert fit_res.summary["f_update_count"] == 0
assert len(fit_res.scores) == 2
assert abs(float(fit_res.scores[0]) - 0.45) < 1e-6
artifacts_path = Path({str(fit_dir)!r}) / "saved_artifacts.json"
artifacts_path.write_text(
    json.dumps({{"f": fit_res.artifacts["f"], "g": fit_res.artifacts["g"]}}),
    encoding="utf-8",
)
print(json.dumps({{"artifacts_path": str(artifacts_path)}}))
"""
        proc_fit = subprocess.run(
            [sys.executable, "-c", fit_script],
            check=False,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert proc_fit.returncode == 0, f"STDOUT:\n{proc_fit.stdout}\nSTDERR:\n{proc_fit.stderr}"
        artifacts_path = json.loads(proc_fit.stdout.strip().splitlines()[-1])["artifacts_path"]

        # Second completely fresh Python process: reload saved JSON artifacts and run treepo.predict()
        reload_script = f"""
import json
from pathlib import Path
import dspy
import treepo
from treepo.tree import TreeNode, build_balanced_tree_record

assert dspy.settings.lm is None
saved_artifacts = json.loads(Path({artifacts_path!r}).read_text(encoding="utf-8"))
eval_trees = [
    build_balanced_tree_record(
        tree_id="eval_0",
        doc_id="eval_0",
        leaves=[
            TreeNode(node_id="leaf_0", unit_type="leaf", text="fresh eval a", level=0, position=0, label=0.45),
            TreeNode(node_id="leaf_1", unit_type="leaf", text="fresh eval b", level=0, position=1, label=0.45),
        ],
        root_label=0.45,
        metadata={{"split": "test"}},
    )
]
pred = treepo.predict(
    eval_trees,
    saved_artifacts,
    output_dir={str(pred_dir)!r},
    backend_config={{"audit_laws": False}},
)
assert dspy.settings.lm is None
assert pred.status == "success"
assert abs(float(pred.scores[0]) - 0.45) < 1e-6
"""
        proc_reload = subprocess.run(
            [sys.executable, "-c", reload_script],
            check=False,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert (
            proc_reload.returncode == 0
        ), f"STDOUT:\n{proc_reload.stdout}\nSTDERR:\n{proc_reload.stderr}"

        # Wire verification: every DSPy HTTP POST carried chat_template_kwargs & seed=0
        assert len(srv.chat_requests) >= 5
        for wire in srv.chat_requests:
            assert wire.get("chat_template_kwargs") == {"enable_thinking": False}
            assert wire.get("seed") == 0


def test_dspy_zeroshot_optimizer_none_frozen_f_and_label_only_g_metric(tmp_path: Path) -> None:
    class _StubProg:
        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.calls: list[dict[str, Any]] = []

        def __call__(self, **kwargs: Any):
            self.calls.append(dict(kwargs))
            if self.kind == "f":
                return "0.65"
            return {"state": f"reduced:{len(str(kwargs.get('prompt', '')))}"}

        def save(self, path: str, save_program: bool = False) -> None:
            del save_program
            Path(path).write_text(json.dumps({"kind": self.kind}), encoding="utf-8")

    def _loader(*, path: Path, **_kwargs: Any):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return _StubProg(str(data["kind"]))

    trees = _make_balanced_trees(4, 3, split="train", with_internal_labels=True)

    # 1. BUG-04: Zero-shot C-Tree (optimizer="none" with supplied f_program & g_program)
    f_zs = _StubProg("f")
    g_zs = _StubProg("g")
    zs_res = treepo.fit(
        {
            "family": "dspy",
            "g_mode": "fixed",
            "train_data": trees[:1],
            "eval_data": trees[:2],
            "initial_artifacts": {"g": prompted_ctree_g_artifact()},
            "backend_config": {
                "optimizer": "none",
                "f_program": f_zs,
                "g_program": g_zs,
                "audit_laws": False,
                "output_dir": str(tmp_path / "dspy_zeroshot"),
            },
            "axis": {"max_iterations": 0, "leaf_count": 3},
        }
    )
    assert zs_res.status == "success"
    assert np.allclose(zs_res.scores, [0.65, 0.65])
    # 2 trees * (3 leaves + 2 binary merges) = 10 g calls, 2 f calls
    assert len(g_zs.calls) == 10
    assert len(f_zs.calls) == 2

    # 2. BUG-09 + f_mode="frozen" + BUG-06: Label-only g training with custom pluggable g_metric
    metric_calls: list[dict[str, Any]] = []

    def custom_g_metric(gold: Any, pred: Any, candidate_state: str, target: Any) -> float:
        metric_calls.append(
            {
                "source": str(getattr(gold, "g_target_source", "")),
                "state": str(getattr(gold, "state", "")),
                "identity_g_target": bool(getattr(gold, "identity_g_target", True)),
                "candidate_state": candidate_state,
                "target": target,
            }
        )
        return 0.9 if candidate_state else 0.0

    class _RecorderCompiler:
        def __init__(self) -> None:
            self.kinds: list[str] = []
            self.trainsets: list[list[Any]] = []

        def compile(self, *, program, metric, trainset, valset, kind, **_kwargs: Any):
            del valset
            self.kinds.append(str(kind))
            self.trainsets.append(list(trainset))
            for ex in trainset[:2]:
                metric(ex, {"state": "candidate_summary"})
            return program

    compiler = _RecorderCompiler()
    res_frozen = treepo.fit(
        {
            "family": "dspy",
            "g_mode": "learned",
            "f_mode": "frozen",
            "local_law_weight": 1.0,
            "train_data": trees,
            "eval_data": trees[:2],
            "backend_config": {
                "optimizer": "bootstrap",
                "validation_fraction": 0.0,
                "allow_identity_g_targets": False,
                "require_g_reference_state": False,
                "f_program": _StubProg("f"),
                "g_program": _StubProg("g"),
                "g_metric": custom_g_metric,
                "compiler": compiler,
                "program_loader": _loader,
                "audit_laws": False,
                "output_dir": str(tmp_path / "dspy_label_only_g"),
            },
            "axis": {"max_iterations": 2, "leaf_count": 3},
        }
    )
    assert res_frozen.status == "success"
    assert compiler.kinds == ["g"]
    assert res_frozen.summary["f_update_count"] == 0
    assert res_frozen.summary["g_update_count"] == 1
    assert res_frozen.summary["g_contract"]["learned_this_run"] is True
    assert len(metric_calls) >= 2
    for mc in metric_calls:
        assert mc["source"] == "label_only_metric"
        assert mc["state"] == ""
        assert mc["identity_g_target"] is False

    results_json = json.loads(Path(res_frozen.artifacts["results_json"]).read_text(encoding="utf-8"))
    assert results_json["cost"]["label_cost"]["n_leaf_rows"] >= 1
    assert results_json["cost"]["label_cost"]["n_merge_rows"] >= 1
    assert results_json["cost"]["label_cost"]["gold_node_labels_consumed"] >= 2
    assert results_json["cost"]["one_time_compute"]["n_train_trees"] >= 1


def test_gold_fraction_zero_leakage_dspy_and_fno_plus_fno_stage2_role_reuse(
    tmp_path: Path,
) -> None:
    # 1. DSPy gold_fraction via top-level spec: zero excluded leaves OR merges in trainset/valset
    class _StubProg:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def __call__(self, **kwargs: Any):
            return "0.5" if self.kind == "f" else {"state": "summary"}

        def save(self, path: str, save_program: bool = False) -> None:
            del save_program
            Path(path).write_text(json.dumps({"kind": self.kind}), encoding="utf-8")

    def _loader(*, path: Path, **_kwargs: Any):
        return _StubProg(str(json.loads(Path(path).read_text(encoding="utf-8"))["kind"]))

    captured_rows: list[Any] = []

    class _AuditCompiler:
        def compile(self, *, program, metric, trainset, valset, kind, **_kwargs: Any):
            del metric
            if kind == "g":
                captured_rows.extend(list(trainset))
                captured_rows.extend(list(valset))
            return program

    trees = _make_balanced_trees(4, 4, split="train", with_internal_labels=True)
    res_gf = treepo.fit(
        {
            "family": "dspy",
            "g_mode": "learned",
            "f_mode": "frozen",
            "local_law_weight": 1.0,
            "local_label_mix": "gold_fraction",
            "gold_fraction_p": 0.5,
            "supervision_level": "node",
            "seed": 7,
            "train_data": trees,
            "eval_data": trees[:1],
            "backend_config": {
                "optimizer": "bootstrap",
                "validation_fraction": 0.25,
                "allow_identity_g_targets": False,
                "require_g_reference_state": False,
                "f_program": _StubProg("f"),
                "g_program": _StubProg("g"),
                "compiler": _AuditCompiler(),
                "program_loader": _loader,
                "audit_laws": False,
                "output_dir": str(tmp_path / "dspy_gold_frac"),
            },
            "axis": {"max_iterations": 2, "leaf_count": 4},
        }
    )
    selected_units = set(
        res_gf.summary["grid_axes"]["local_label_mix"]["selected_node_units"]
    )
    # 4 docs * 4 leaves * 0.5 = 8 selected units
    assert len(selected_units) == 8
    assert len(captured_rows) > 0
    for row in captured_rows:
        unit_key = f"{getattr(row, 'tree_id')}::{getattr(row, 'node_id')}"
        assert unit_key in selected_units, f"Leaked excluded node {unit_key!r} into DSPy compile!"

    # 2. Tier-2 FNO merge leak fix: _tree_node_targets excludes unselected merges under gold_fraction
    fno_cfg = NeuralOperatorFamilyConfig(
        operator_kind="conv1d",
        embedding_dim=8,
        hidden_channels=4,
        n_layers=1,
        head_hidden_dim=8,
        epochs_per_iteration=1,
        batch_size=2,
        device="cpu",
        supervised_node_units=tuple(sorted(selected_units)),
    )
    allowed_set = frozenset(selected_units)
    for t_idx, rec in enumerate(trees):
        _targets, observed = _tree_node_targets(
            rec,
            fno_cfg,
            width=1,
            index=t_idx,
            allowed_units=allowed_set,
        )
        # Leaf positions are 0..3; merge positions are 4..6. Since selected_units
        # contains only leaf units, ZERO merge positions may leak through!
        assert not any(observed[4:])

    # 3. Tier-2 FNO stage-2 role-aware warmstart: loads f readout from f['weights_path'] and g from g['weights_path']
    torch = pytest.importorskip("torch")
    stage1 = treepo.fit(
        {
            "family": "neural_operator",
            "train_data": trees,
            "eval_data": trees[:2],
            "seed": 3,
            "backend_config": {
                "operator_kind": "conv1d",
                "embedding_dim": 8,
                "hidden_channels": 4,
                "n_layers": 1,
                "head_hidden_dim": 8,
                "epochs_per_iteration": 1,
                "batch_size": 4,
                "learning_rate": 0.01,
                "device": "cpu",
                "output_dir": str(tmp_path / "fno_stage1"),
            },
            "axis": {"max_iterations": 2, "leaf_count": 4},
        }
    )
    stage2_f_dir = tmp_path / "fno_stage2"
    stage2 = treepo.fit(
        {
            "family": "neural_operator",
            "g_mode": "learned",
            "train_data": trees,
            "eval_data": trees[:2],
            "initial_artifacts": {
                "f": stage1.artifacts["f"],
                "g": stage1.artifacts["g"],
            },
            "seed": 5,
            "backend_config": {
                "operator_kind": "conv1d",
                "embedding_dim": 8,
                "hidden_channels": 4,
                "n_layers": 1,
                "head_hidden_dim": 8,
                "epochs_per_iteration": 2,
                "batch_size": 4,
                "learning_rate": 0.05,
                "device": "cpu",
                "output_dir": str(stage2_f_dir),
            },
            "axis": {"max_iterations": 1, "leaf_count": 4},
        }
    )
    assert stage2.status == "success"
    assert stage2.artifacts["f"]["weights_path"] != stage2.artifacts["g"]["weights_path"]
    # Evaluate stage2 via treepo.predict (reloading distinct f & g weight files!)
    pred_stage2 = treepo.predict(
        trees[:2],
        stage2,
        output_dir=tmp_path / "fno_stage2_pred",
    )
    assert pred_stage2.status == "success"
    assert np.allclose(pred_stage2.scores, stage2.scores, atol=1e-5)
    del torch


def test_partial_6dim_benoit_shared_tree_results_json_contract(tmp_path: Path) -> None:
    dims = ("economic", "social", "immigration", "eu", "environment", "decentralization")
    headers = tuple(d.upper() for d in dims)
    section_map = dict(zip(dims, headers))
    counts = {"g": 0, "f": 0}

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_txt = str(msgs[-1].get("content", ""))
        if "SCORE_DIM" in user_txt:
            counts["f"] += 1
            return _ok_completion("4.2", prompt_tokens=9, completion_tokens=2)
        counts["g"] += 1
        return _ok_completion(
            "\n".join(f"{h}: detailed stance on {h.lower()}" for h in headers),
            prompt_tokens=20,
            completion_tokens=16,
        )

    trees = []
    for i in range(2):
        tvec: dict[str, float | None] = {d: 4.0 + 0.1 * j for j, d in enumerate(dims)}
        if i == 1:
            tvec["immigration"] = None
            tvec["eu"] = None
        trees.append(
            build_balanced_tree_record(
                tree_id=f"benoit_{i}",
                doc_id=f"benoit_{i}",
                leaves=[f"doc {i} leaf 0", f"doc {i} leaf 1"],
                metadata={"split": "test", "target_vector": tvec},
            )
        )

    with _MockOpenAIServer(responder) as srv:
        res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "oracle_targets": [
                    {"target_name": d, "oracle_id": f"benoit:{d}"} for d in dims
                ],
                "train_data": trees,
                "eval_data": trees,
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "f_readout_mode": "per_target_section",
                    "section_headers": headers,
                    "section_target_map": section_map,
                    "root_target_partial": True,
                    "prompt_template": "SCORE_DIM:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "benoit_6dim"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )

    assert res.status == "success"
    # Single shared tree per doc: 2 docs * (2 leaves + 1 merge) = 6 g calls, 2 * 6 = 12 f calls
    assert counts["g"] == 6
    assert counts["f"] == 12
    # Partial doc NOT dropped
    assert len(res.scores) == 2

    results_json = json.loads(Path(res.artifacts["results_json"]).read_text(encoding="utf-8"))
    assert results_json["metrics"]["pooled_across_dimensions"] is False
    per_dim = results_json["metrics"]["splits"]["test"]["per_dimension"]
    assert set(per_dim.keys()) == set(dims)
    # immigration & eu were missing on doc 1 -> n=1 observed on those dims, n=2 on the other 4!
    assert per_dim["economic"]["n"] == 2
    assert per_dim["immigration"]["n"] == 1
    assert per_dim["eu"]["n"] == 1

    pred_rows = _read_jsonl(res.artifacts["prediction_records"][0])
    assert len(pred_rows) == 2
    for row in pred_rows:
        assert row["prediction_scalar"] is None
        assert set(row["prediction_by_target"].keys()) == set(dims)


def test_all_8_paper1_arms_and_corollary1_transfer_via_dict_artifact_source(
    tmp_path: Path,
) -> None:
    dims = ("economic", "social", "immigration", "eu", "environment", "decentralization")
    headers = tuple(d.upper() for d in dims)

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        sys_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        user_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        if "n_right" in sys_txt:
            # Distinct counts per chunk so additive merge is non-trivial!
            if "chunk_0" in user_txt:
                return _ok_completion(json.dumps({"n_right": 4, "n_left": 1, "n_total_coded": 5}))
            if "chunk_1" in user_txt:
                return _ok_completion(json.dumps({"n_right": 2, "n_left": 3, "n_total_coded": 5}))
            return _ok_completion(json.dumps({"n_right": 3, "n_left": 1, "n_total_coded": 10}))
        if "SCORE_DIM" in user_txt:
            return _ok_completion("3.5", prompt_tokens=8, completion_tokens=2)
        if "SCORE_DOC" in user_txt:
            return _ok_completion("0.48", prompt_tokens=10, completion_tokens=3)
        if "SHARED_6DIM" in sys_txt or "SHARED_6DIM" in user_txt:
            return _ok_completion(
                "\n".join(f"{h}: stance on {h.lower()}" for h in headers),
                prompt_tokens=16,
                completion_tokens=12,
            )
        return _ok_completion("Analytical summary text.", prompt_tokens=14, completion_tokens=5)

    trees_1 = _make_balanced_trees(2, 1, split="test")
    trees_3 = _make_balanced_trees(2, 3, split="test")
    trees_2 = _make_balanced_trees(2, 2, split="test")

    with _MockOpenAIServer(responder) as srv:
        common = {
            "api_base": srv.base_url,
            "model": "mock-model",
            "prompt_template": "SCORE_DOC:\n{text}",
            "audit_laws": False,
        }

        # Arm 1: Full-doc direct (g_mode="identity", skip_overflow)
        arm1 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "identity",
                "train_data": trees_1,
                "eval_data": trees_1,
                "backend_config": {
                    **common,
                    "max_context_tokens": 4096,
                    "truncation_policy": "skip_overflow",
                    "output_dir": str(tmp_path / "arm1"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 1},
            }
        )
        assert arm1.status == "success" and np.allclose(arm1.scores, [0.48, 0.48])

        # Arm 2: Truncated direct (explicit_prefix)
        arm2 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "identity",
                "train_data": trees_1,
                "eval_data": trees_1,
                "backend_config": {
                    **common,
                    "max_context_tokens": 200,
                    "prompt_overhead_tokens": 32,
                    "truncation_policy": "explicit_prefix",
                    "output_dir": str(tmp_path / "arm2"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 1},
            }
        )
        assert arm2.status == "success" and np.allclose(arm2.scores, [0.48, 0.48])

        # Arm 3: Flat summarize-then-score (1-leaf C-Tree)
        arm3 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees_1,
                "eval_data": trees_1,
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {**common, "output_dir": str(tmp_path / "arm3")},
                "axis": {"max_iterations": 0, "leaf_count": 1},
            }
        )
        assert arm3.status == "success" and np.allclose(arm3.scores, [0.48, 0.48])

        # Arm 4: Chunk-and-average no-merge ablation
        arm4 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees_3,
                "eval_data": trees_3,
                "initial_artifacts": {"g": chunk_and_average_no_merge_g_artifact()},
                "backend_config": {**common, "output_dir": str(tmp_path / "arm4")},
                "axis": {"max_iterations": 0, "leaf_count": 3},
            }
        )
        assert arm4.status == "success" and np.allclose(arm4.scores, [0.48, 0.48])

        # Arm 5: Leaf-score + exact additive (Delta, M) merge -> exact zero C3 error!
        # Leaf 0: (4-1=3, 5); Leaf 1: (2-3=-1, 5); Leaf 2: (3-1=2, 10)
        # Exact total: Delta = 3 - 1 + 2 = 4, M = 5 + 5 + 10 = 20 -> 100 * 4 / 20 = 20.0
        arm5 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees_3,
                "eval_data": trees_3,
                "initial_artifacts": {"g": exact_additive_merge_g_artifact(scale=100.0)},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "arm5"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 3},
            }
        )
        assert arm5.status == "success" and np.allclose(arm5.scores, [20.0, 20.0])

        # Arm 6: Zero-shot C-Tree + BUG-02 dict-embedded artifact_source transfer + treepo.predict
        arm6 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "f_mode": "frozen",
                "train_data": trees_3,
                "eval_data": trees_3,
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {**common, "output_dir": str(tmp_path / "arm6")},
                "axis": {"max_iterations": 0, "leaf_count": 3},
            }
        )
        assert arm6.status == "success" and np.allclose(arm6.scores, [0.48, 0.48])

        # BUG-02: artifact_source embedded inside config dict works!
        transfer_dict = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "artifact_source": arm6,
                "eval_data": trees_2,
                "backend_config": {**common, "output_dir": str(tmp_path / "arm6_dict_transfer")},
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert transfer_dict.status == "success" and np.allclose(transfer_dict.scores, [0.48, 0.48])
        # Corollary 1 transfer via treepo.predict()
        transfer_pred = treepo.predict(
            trees_2,
            arm6,
            output_dir=tmp_path / "arm6_predict_transfer",
            axis={"leaf_count": 2},
        )
        assert transfer_pred.status == "success" and np.allclose(transfer_pred.scores, [0.48, 0.48])

        # Arm 7: Local-law compiled DSPy C-Tree (stub compiler for fast multi-arm smoke)
        class _StubP:
            def __init__(self, kind: str) -> None:
                self.kind = kind

            def __call__(self, **kw: Any):
                return "0.48" if self.kind == "f" else {"state": "compiled summary"}

            def save(self, path: str, save_program: bool = False) -> None:
                del save_program
                Path(path).write_text(json.dumps({"kind": self.kind}), encoding="utf-8")

        class _NoopCompiler:
            def compile(self, *, program, **_kw: Any):
                return program

        trees_3_train = _make_balanced_trees(2, 3, split="train", prefix="tr")
        arm7 = treepo.fit(
            {
                "family": "dspy",
                "g_mode": "learned",
                "f_mode": "frozen",
                "local_law_weight": 1.0,
                "train_data": trees_3_train,
                "eval_data": trees_3,
                "backend_config": {
                    "optimizer": "bootstrap",
                    "validation_fraction": 0.0,
                    "allow_identity_g_targets": False,
                    "require_g_reference_state": False,
                    "f_program": _StubP("f"),
                    "g_program": _StubP("g"),
                    "compiler": _NoopCompiler(),
                    "program_loader": lambda *, path, **_: _StubP(
                        json.loads(Path(path).read_text(encoding="utf-8"))["kind"]
                    ),
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "arm7"),
                },
                "axis": {"max_iterations": 2, "leaf_count": 3},
            }
        )
        assert arm7.status == "success" and np.allclose(arm7.scores, [0.48, 0.48])

        # Arm 8: Shared 6-dim Benoit C-Tree
        benoit_trees = [
            build_balanced_tree_record(
                tree_id="b0",
                doc_id="b0",
                leaves=["SHARED_6DIM leaf 0", "SHARED_6DIM leaf 1"],
                metadata={"split": "test", "target_vector": {d: 3.5 for d in dims}},
            )
        ]
        arm8 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "oracle_targets": [{"target_name": d, "oracle_id": f"b:{d}"} for d in dims],
                "train_data": benoit_trees,
                "eval_data": benoit_trees,
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "f_readout_mode": "per_target_section",
                    "section_headers": headers,
                    "section_target_map": dict(zip(dims, headers)),
                    "root_target_partial": True,
                    "prompt_template": "SCORE_DIM:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "arm8"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert arm8.status == "success"
        assert arm8.scores[0] == {d: 3.5 for d in dims}


# ---------------------------------------------------------------------------
# Category C: Root-Merge Inclusion, _infer_law_kind, resummary_ops, by_law_kind
# ---------------------------------------------------------------------------


def test_root_merge_inclusion_call_audit_recompression_ops_and_by_law_kind(
    tmp_path: Path,
) -> None:
    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_txt = str(msgs[-1].get("content", ""))
        if "SCORE_DOC" in user_txt:
            return _ok_completion("0.5", prompt_tokens=10, completion_tokens=3)
        return _ok_completion("Summary state.", prompt_tokens=14, completion_tokens=4)

    with _MockOpenAIServer(responder) as srv:
        for n_leaves in (1, 2, 3, 5, 8):
            tree = _make_balanced_trees(1, n_leaves, split="test", prefix=f"l{n_leaves}")[0]
            assert len(tree.nodes) == 2 * n_leaves - 1
            res = treepo.fit(
                {
                    "family": "llm",
                    "g_mode": "fixed",
                    "train_data": [tree],
                    "eval_data": [tree],
                    "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                    "backend_config": {
                        "api_base": srv.base_url,
                        "model": "mock-model",
                        "prompt_template": "SCORE_DOC:\n{text}",
                        "audit_laws": False,
                        "output_dir": str(tmp_path / f"l_{n_leaves}"),
                    },
                    "axis": {"max_iterations": 0, "leaf_count": n_leaves},
                }
            )
            rows = _read_jsonl(res.artifacts["call_audit_records"][0])
            assert len(rows) == 2 * n_leaves - 1
            root_rows = [r for r in rows if r["is_root"]]
            assert len(root_rows) == 1
            if n_leaves == 1:
                assert root_rows[0]["law_kind"] == "leaf_preservation"
                assert root_rows[0]["call_kind"] == "leaf"
            else:
                assert root_rows[0]["law_kind"] == "merge_preservation"
                assert root_rows[0]["call_kind"] == "merge"

        # recompression_rounds=1 adds 1 C2 row per doc + sets resummary_ops == {"count": N, "population": "observed"}
        # AND audit_laws=True preserves by_law_kind in evidence & results.json (BUG-11)!
        trees_c2 = _make_balanced_trees(2, 3, split="test", prefix="c2")
        res_c2 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees_c2,
                "eval_data": trees_c2,
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(recompression_rounds=1)
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "recompression_rounds": 1,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": True,
                    "output_dir": str(tmp_path / "recompress_c2"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 3},
            }
        )
        rows_c2 = _read_jsonl(res_c2.artifacts["call_audit_records"][0])
        # 2 docs * (5 tree calls + 1 C2 recompress call) = 12 rows
        assert len(rows_c2) == 12
        c2_rows = [r for r in rows_c2 if r["law_kind"] == "on_range_idempotence"]
        assert len(c2_rows) == 2

        results_c2 = json.loads(Path(res_c2.artifacts["results_json"]).read_text(encoding="utf-8"))
        assert results_c2["cost"]["resummary_ops"] == {"count": 2, "population": "observed"}
        # BUG-11: by_law_kind preserved through evidence -> results.json
        assert res_c2.artifacts["evidence"]["local_laws"]["by_law_kind"]
        assert results_c2["local_laws"]["by_law_kind"]


# ---------------------------------------------------------------------------
# Adversarial QC Regression Tests (DEF-01 through DEF-08, DEF-15, DEF-16)
# ---------------------------------------------------------------------------


def test_def01_recompression_single_root_and_first_exit_compatibility(tmp_path: Path) -> None:
    from treepo.audit import compute_first_exit_indicators

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_txt = str(msgs[-1].get("content", ""))
        if "SCORE_DOC" in user_txt:
            return _ok_completion("0.5", prompt_tokens=10, completion_tokens=3)
        if "ALL_EMPTY_SENTINEL" in user_txt:
            return _ok_completion(NO_MENTION_SENTINEL, prompt_tokens=8, completion_tokens=3)
        return _ok_completion("Substantive summary.", prompt_tokens=14, completion_tokens=5)

    tree = _make_balanced_trees(1, 3, split="test", prefix="def01")[0]
    with _MockOpenAIServer(responder) as srv:
        for conc in (1, 4):
            res = treepo.fit(
                {
                    "family": "llm",
                    "g_mode": "fixed",
                    "train_data": [tree],
                    "eval_data": [tree],
                    "initial_artifacts": {"g": prompted_ctree_g_artifact(recompression_rounds=2)},
                    "backend_config": {
                        "api_base": srv.base_url,
                        "model": "mock-model",
                        "recompression_rounds": 2,
                        "max_concurrency": conc,
                        "prompt_template": "SCORE_DOC:\n{text}",
                        "audit_laws": False,
                        "output_dir": str(tmp_path / f"def01_c{conc}"),
                    },
                    "axis": {"max_iterations": 0, "leaf_count": 3},
                }
            )
            traces = _read_jsonl(res.artifacts["tree_traces"][0])
            assert traces[0]["root_node_id"].endswith("__recompress_2")

            audit_rows = _read_jsonl(res.artifacts["call_audit_records"][0])
            roots = [r for r in audit_rows if r["is_root"]]
            assert len(roots) == 1
            assert roots[0]["node_id"].endswith("__recompress_2")
            assert roots[0]["depth"] == 0
            # Strictly higher height than pre-recompression merge root
            pre_merge = [r for r in audit_rows if r["node_id"] == "root"][0]
            assert pre_merge["is_root"] is False
            assert pre_merge["depth"] == 2
            assert roots[0]["height"] == pre_merge["height"] + 2

            # Directly consumable by treepo.audit.compute_first_exit_indicators!
            for row in audit_rows:
                row["sufficient"] = True
            fe = compute_first_exit_indicators(audit_rows)
            assert fe.root_id == roots[0]["node_id"]
            assert fe.f_total == 0

        # DEF-16: sentinel root bypasses C2 recompress with 0 extra LLM calls
        calls_before = len(srv.chat_requests)
        sentinel_tree = build_balanced_tree_record(
            tree_id="sent_recomp",
            leaves=["ALL_EMPTY_SENTINEL 0", "ALL_EMPTY_SENTINEL 1"],
            root_label=0.0,
            metadata={"split": "test"},
        )
        res_sent = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [sentinel_tree],
                "eval_data": [sentinel_tree],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(
                        no_mention_sentinel=NO_MENTION_SENTINEL,
                        recompression_rounds=1,
                    )
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "no_mention_sentinel": NO_MENTION_SENTINEL,
                    "recompression_rounds": 1,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "def16_sent"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        # Only 2 leaf calls hit HTTP; merge bypassed AND C2 recompress bypassed AND scalar readout bypassed!
        assert len(srv.chat_requests) - calls_before == 2
        sent_traces = _read_jsonl(res_sent.artifacts["tree_traces"][0])
        recomp_nodes = [n for n in sent_traces[0]["nodes"] if n["call_kind"] == "recompress"]
        assert len(recomp_nodes) == 1
        assert recomp_nodes[0]["bypass"] == "sentinel_recompress_bypass"
        assert recomp_nodes[0]["total_tokens"] == 0


def test_def02_checkpoint_invalidated_on_prompt_and_policy_change(tmp_path: Path) -> None:
    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        full = " ".join(str(m.get("content", "")) for m in msgs)
        if "V2_PROMPT" in full:
            return _ok_completion("99.0", prompt_tokens=10, completion_tokens=3)
        if "V1_PROMPT" in full:
            return _ok_completion("42.0", prompt_tokens=10, completion_tokens=3)
        if "V2_LEAF" in full:
            return _ok_completion("Summary v2.", prompt_tokens=12, completion_tokens=4)
        return _ok_completion("Summary v1.", prompt_tokens=12, completion_tokens=4)

    tree = _make_balanced_trees(1, 2, split="test", prefix="ckpt_inv")[0]
    ckpt_path = tmp_path / "shared_ckpt.jsonl"

    with _MockOpenAIServer(responder) as srv:
        r1 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tree],
                "eval_data": [tree],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(
                        role_prompt_policy={"custom_instruction": "V1_LEAF"}
                    )
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "prompt_template": "V1_PROMPT\n{text}",
                    "trace_checkpoint_path": str(ckpt_path),
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "v1"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert float(r1.scores[0]) == pytest.approx(42.0)
        calls_after_v1 = len(srv.chat_requests)
        assert calls_after_v1 == 4

        # Changing prompt_template V1 -> V2 MUST invalidate checkpoint and hit server!
        r2 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tree],
                "eval_data": [tree],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(
                        role_prompt_policy={"custom_instruction": "V1_LEAF"}
                    )
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "prompt_template": "V2_PROMPT\n{text}",
                    "trace_checkpoint_path": str(ckpt_path),
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "v2"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert float(r2.scores[0]) == pytest.approx(99.0)
        assert len(srv.chat_requests) == calls_after_v1 + 4

        # Changing role_prompt_policy custom_instruction MUST also invalidate checkpoint!
        calls_before_v3 = len(srv.chat_requests)
        treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tree],
                "eval_data": [tree],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(
                        role_prompt_policy={"custom_instruction": "V2_LEAF"}
                    )
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "prompt_template": "V2_PROMPT\n{text}",
                    "trace_checkpoint_path": str(ckpt_path),
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "v3"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert len(srv.chat_requests) == calls_before_v3 + 4


def test_def03_identity_full_doc_direct_single_http_call_under_default_audit_laws(
    tmp_path: Path,
) -> None:
    def responder(_payload: dict[str, Any], _idx: int):
        return _ok_completion("0.75", prompt_tokens=20, completion_tokens=4)

    tree = _make_balanced_trees(1, 1, split="test", prefix="direct1")[0]
    with _MockOpenAIServer(responder) as srv:
        res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "identity",
                "train_data": [tree],
                "eval_data": [tree],
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "output_dir": str(tmp_path / "direct_default_audit"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 1},
            }
        )
        # Default audit_laws=True MUST make strictly 1 HTTP call (never 4x!),
        # emit NO bogus C3_MERGE row on singleton L=1, and preserve _last_eval_traces!
        assert len(srv.chat_requests) == 1
        assert float(res.scores[0]) == pytest.approx(0.75)
        by_kind = res.artifacts["evidence"]["local_laws"]["by_law_kind"]
        assert "merge_preservation" not in by_kind
        assert "leaf_preservation" in by_kind
        assert res.artifacts["llm_telemetry"]["total_calls"] == 1


def test_def04_extract_section_markdown_variants_and_def15_preamble_guard() -> None:
    from treepo.methods._llm_tree import (
        extract_section,
        is_all_sections_no_mention,
        is_no_mention,
        try_sentinel_merge_bypass,
    )

    headers = ("Economic", "Social", "Immigration", "EU", "Environment", "Decentralization")

    # Colon outside bold: **Header**:
    bold_outside = (
        "**Economic**: [NO_RELEVANT_MENTION]\n"
        "**EU**: Deepen EU integration.\n"
        "**Social**: [NO_RELEVANT_MENTION]"
    )
    econ = extract_section(bold_outside, "Economic", headers)
    eu = extract_section(bold_outside, "EU", headers)
    social = extract_section(bold_outside, "Social", headers)
    assert econ == NO_MENTION_SENTINEL and is_no_mention(econ, NO_MENTION_SENTINEL)
    assert eu == "Deepen EU integration."
    assert social == NO_MENTION_SENTINEL

    # Colon inside bold: **Header:**
    bold_inside = "**Economic:** Cut corporate taxes.\n**EU:** [NO_RELEVANT_MENTION]"
    assert extract_section(bold_inside, "Economic", headers) == "Cut corporate taxes."
    assert extract_section(bold_inside, "EU", headers) == NO_MENTION_SENTINEL

    # Markdown headings without colons: ## Header
    md_headings = (
        "## Economic\nExpand free markets.\n"
        "### EU:\n[NO_RELEVANT_MENTION]\n"
        "## Social\nProtect civil liberties."
    )
    assert extract_section(md_headings, "Economic", headers) == "Expand free markets."
    assert extract_section(md_headings, "EU", headers) == NO_MENTION_SENTINEL
    assert extract_section(md_headings, "Social", headers) == "Protect civil liberties."

    # All-sentinel markdown **Header**: triggers lossless bypass preserving active sibling
    all_empty_bold = "\n".join(f"**{h}**: {NO_MENTION_SENTINEL}" for h in headers)
    assert is_all_sections_no_mention(all_empty_bold, headers, NO_MENTION_SENTINEL) is True
    bypassed = try_sentinel_merge_bypass(
        all_empty_bold, bold_outside, sentinel=NO_MENTION_SENTINEL, section_headers=headers
    )
    assert bypassed == (bold_outside, "left_no_mention_carry_right")

    # DEF-15: Substantive unlabeled preamble before a sentinel header is NOT all-sentinel!
    with_preamble = f"Strong pro-EU reform platform!\n**Economic**: {NO_MENTION_SENTINEL}"
    assert is_all_sections_no_mention(with_preamble, headers, NO_MENTION_SENTINEL) is False


def test_def05_exact_additive_merge_parse_error_fail_closed_and_scale_audit(
    tmp_path: Path,
) -> None:
    def responder(payload: dict[str, Any], _idx: int):
        user_txt = str((payload.get("messages") or [])[-1].get("content", ""))
        if "BAD_LEAF" in user_txt:
            return _ok_completion("NOT VALID JSON!!!", prompt_tokens=10, completion_tokens=5)
        if "SCALE_ONE_A" in user_txt:
            return _ok_completion(json.dumps({"n_right": 3, "n_left": 1, "n_total_coded": 4}))
        return _ok_completion(json.dumps({"n_right": 4, "n_left": 0, "n_total_coded": 4}))

    with _MockOpenAIServer(responder) as srv:
        # (a) Unparseable leaf MUST fail-close doc to status="leaf_parse_error", prediction=None
        bad_tree = build_balanced_tree_record(
            tree_id="bad_dm",
            leaves=["GOOD_LEAF", "BAD_LEAF"],
            root_label=50.0,
            metadata={"split": "test"},
        )
        res_bad = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [bad_tree],
                "eval_data": [bad_tree],
                "initial_artifacts": {"g": exact_additive_merge_g_artifact(scale=100.0)},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "def05_bad"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert np.isnan(res_bad.scores[0])
        traces = _read_jsonl(res_bad.artifacts["tree_traces"][0])
        assert traces[0]["status"] == "leaf_parse_error"
        assert traces[0]["prediction"] is None

        # (b) scale=1.0 -> call_audit.jsonl reports prediction=0.5, error=0.0 (NOT 50.0!)
        scale1_tree = build_balanced_tree_record(
            tree_id="scale1_dm",
            leaves=["SCALE_ONE_A", "SCALE_ONE_A"],
            root_label=0.5,
            metadata={"split": "test"},
        )
        res_s1 = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [scale1_tree],
                "eval_data": [scale1_tree],
                "initial_artifacts": {"g": exact_additive_merge_g_artifact(scale=1.0)},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "audit_laws": True,
                    "output_dir": str(tmp_path / "def05_scale1"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert float(res_s1.scores[0]) == pytest.approx(0.5)
        audit_rows = _read_jsonl(res_s1.artifacts["call_audit_records"][0])
        root_row = [r for r in audit_rows if r["is_root"]][0]
        assert root_row["prediction"] == pytest.approx(0.5)
        assert root_row["error"] == pytest.approx(0.0)


def test_def06_chunk_and_average_and_readout_skip_overflow_no_crash(tmp_path: Path) -> None:
    def responder(payload: dict[str, Any], _idx: int):
        user_txt = str((payload.get("messages") or [])[-1].get("content", ""))
        if "MAKE_HUGE_SUMMARY" in user_txt:
            return _ok_completion("huge summary token " * 400, prompt_tokens=15, completion_tokens=50)
        return _ok_completion("0.5", prompt_tokens=10, completion_tokens=3)

    with _MockOpenAIServer(responder) as srv:
        # 1. chunk_and_average_no_merge with oversized leaves under skip_overflow -> 0 HTTP calls, no crash!
        big_leaves = build_balanced_tree_record(
            tree_id="ov_avg",
            leaves=["word " * 500, "word " * 500],
            root_label=0.5,
            metadata={"split": "test"},
        )
        res_avg = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [big_leaves],
                "eval_data": [big_leaves],
                "initial_artifacts": {"g": chunk_and_average_no_merge_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_context_tokens": 50,
                    "prompt_overhead_tokens": 16,
                    "truncation_policy": "skip_overflow",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "def06_avg"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert len(srv.chat_requests) == 0
        assert np.isnan(res_avg.scores[0])
        assert res_avg.artifacts["llm_telemetry"]["overflow_count"] == 1
        rj = json.loads(Path(res_avg.artifacts["results_json"]).read_text(encoding="utf-8"))
        assert rj["cost"]["marginal_inference"]["overflow_count"] == 1

        # 2. Oversized root summary hitting _score_state_with_f under skip_overflow -> no crash!
        tiny_leaf_tree = build_balanced_tree_record(
            tree_id="ov_readout",
            leaves=["MAKE_HUGE_SUMMARY"],
            root_label=0.5,
            metadata={"split": "test"},
        )
        res_ro = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tiny_leaf_tree],
                "eval_data": [tiny_leaf_tree],
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_context_tokens": 200,
                    "prompt_overhead_tokens": 32,
                    "max_completion_tokens": 32,
                    "truncation_policy": "skip_overflow",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "def06_ro"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 1},
            }
        )
        # 1 leaf call succeeded, then readout preflight skipped overflow with 0 f-calls!
        assert len(srv.chat_requests) == 1
        assert np.isnan(res_ro.scores[0])
        assert res_ro.artifacts["llm_telemetry"]["overflow_count"] == 1


def test_def07_dspy_empty_leaf_never_leaks_full_doc(tmp_path: Path) -> None:
    seen_prompts: list[str] = []

    class _SpyG:
        def __call__(self, *, prompt: str, **_kw: Any):
            seen_prompts.append(str(prompt))
            return {"state": f"g_out({len(prompt)})"}

    class _SpyF:
        def __call__(self, *, state: str, **_kw: Any):
            return "0.5"

    secret_full_doc = "ENTIRE_SECRET_FULL_DOCUMENT_TEXT_DO_NOT_LEAK"
    tree = build_balanced_tree_record(
        tree_id="empty_leaves_doc",
        leaves=["Substantive 0", "", "   ", "Substantive 3"],
        text=secret_full_doc,
        root_label=0.5,
        metadata={"split": "test"},
    )

    # Without sentinel: empty leaves pass "" (NEVER secret_full_doc)
    res_no_sent = treepo.fit(
        {
            "family": "dspy",
            "g_mode": "fixed",
            "train_data": [tree],
            "eval_data": [tree],
            "initial_artifacts": {"g": prompted_ctree_g_artifact()},
            "backend_config": {
                "optimizer": "none",
                "f_program": _SpyF(),
                "g_program": _SpyG(),
                "audit_laws": False,
                "output_dir": str(tmp_path / "def07_nosent"),
            },
            "axis": {"max_iterations": 0, "leaf_count": 4},
        }
    )
    assert res_no_sent.status == "success"
    assert all(secret_full_doc not in p for p in seen_prompts)

    # With sentinel: empty leaves bypass directly as NO_MENTION_SENTINEL (0 calls for empty leaves!)
    seen_prompts.clear()
    res_sent = treepo.fit(
        {
            "family": "dspy",
            "g_mode": "fixed",
            "train_data": [tree],
            "eval_data": [tree],
            "initial_artifacts": {
                "g": prompted_ctree_g_artifact(no_mention_sentinel=NO_MENTION_SENTINEL)
            },
            "backend_config": {
                "optimizer": "none",
                "no_mention_sentinel": NO_MENTION_SENTINEL,
                "f_program": _SpyF(),
                "g_program": _SpyG(),
                "audit_laws": False,
                "output_dir": str(tmp_path / "def07_sent"),
            },
            "axis": {"max_iterations": 0, "leaf_count": 4},
        }
    )
    assert res_sent.status == "success"
    assert all(secret_full_doc not in p for p in seen_prompts)
    # Only 2 active leaves + 1 final active-active merge hit g_program (3 calls total!)
    assert len(seen_prompts) == 3


def test_def08_native_dspy_captures_real_tokens_and_retries_meta_refusal(tmp_path: Path) -> None:
    dspy = pytest.importorskip("dspy")
    mode = {"persistent": False}
    refusal_fired = {"done": False}
    refusal_msg = (
        "It appears you provided two previous AI analyses rather than the original "
        "manifesto; please paste the manifesto."
    )

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        sys_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        user_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        if "prediction_json" in sys_txt:
            return _ok_completion(
                "[[ ## prediction_json ## ]]\n0.6\n\n[[ ## completed ## ]]",
                prompt_tokens=15,
                completion_tokens=4,
                cached_tokens=2,
            )
        if "TREEPO_G_CALL=merge" in user_txt:
            if mode["persistent"]:
                return _ok_completion(
                    f"[[ ## state ## ]]\n{refusal_msg}\n\n[[ ## completed ## ]]",
                    prompt_tokens=20,
                    completion_tokens=12,
                )
            if not refusal_fired["done"] and "CORRECTION:" not in user_txt:
                refusal_fired["done"] = True
                return _ok_completion(
                    f"[[ ## state ## ]]\n{refusal_msg}\n\n[[ ## completed ## ]]",
                    prompt_tokens=20,
                    completion_tokens=12,
                )
            return _ok_completion(
                "[[ ## state ## ]]\nRecovered unified summary.\n\n[[ ## completed ## ]]",
                prompt_tokens=24,
                completion_tokens=7,
            )
        return _ok_completion(
            "[[ ## state ## ]]\nLeaf summary.\n\n[[ ## completed ## ]]",
            prompt_tokens=21,
            completion_tokens=7,
            cached_tokens=4,
        )

    tree = build_balanced_tree_record(
        tree_id="dspy_tok_ref",
        leaves=["left span", "right span"],
        root_label=0.6,
        metadata={"split": "test"},
    )
    with _MockOpenAIServer(responder) as srv:
        # Case A: Real token telemetry + successful refusal retry recovery
        res_ok = treepo.fit(
            {
                "family": "dspy",
                "g_mode": "fixed",
                "train_data": [tree],
                "eval_data": [tree],
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "optimizer": "none",
                    "f_program": dspy.Predict("state -> prediction_json"),
                    "g_program": dspy.Predict("prompt -> state"),
                    "lm_config": {
                        "model": "openai/mock-model",
                        "api_base": srv.base_url,
                        "api_key": "EMPTY",
                        "cache": False,
                    },
                    "max_refusal_retries": 2,
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "def08_ok"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        tel = res_ok.artifacts["llm_telemetry"]
        # 2 leaves (21/7 each) + 2 merge attempts (20/12 + 24/7) + 1 f readout (15/4) = 101 prompt, 37 completion
        assert tel["prompt_tokens"] == 101
        assert tel["completion_tokens"] == 37
        assert tel["total_tokens"] == 138
        assert tel["cached_input_tokens"] >= 10
        assert tel["meta_refusal_retries"] == 1
        assert tel["meta_refusal_detected_count"] == 0
        assert float(res_ok.scores[0]) == pytest.approx(0.6)

        # Case B: Persistent refusal exhausts retries and fails-closed (status="meta_refusal", pred=None)
        mode["persistent"] = True
        res_fail = treepo.fit(
            {
                "family": "dspy",
                "g_mode": "fixed",
                "train_data": [tree],
                "eval_data": [tree],
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "optimizer": "none",
                    "f_program": dspy.Predict("state -> prediction_json"),
                    "g_program": dspy.Predict("prompt -> state"),
                    "lm_config": {
                        "model": "openai/mock-model",
                        "api_base": srv.base_url,
                        "api_key": "EMPTY",
                        "cache": False,
                    },
                    "max_refusal_retries": 2,
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "def08_fail"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )
        assert res_fail.artifacts["llm_telemetry"]["meta_refusal_retries"] == 2
        assert res_fail.artifacts["llm_telemetry"]["meta_refusal_detected_count"] == 1
        assert np.isnan(res_fail.scores[0])
        traces_fail = _read_jsonl(res_fail.artifacts["tree_traces"][0])
        assert traces_fail[0]["status"] == "meta_refusal"
        assert traces_fail[0]["prediction"] is None


# ---------------------------------------------------------------------------
# Category D: Fresh-Subprocess Import Laziness
# ---------------------------------------------------------------------------


def test_import_laziness_fresh_subprocess() -> None:
    heavy = [
        "scipy",
        "dspy",
        "openai",
        "torch",
        "datasets",
        "pandas",
        "sklearn",
        "transformers",
        "vllm",
        "trl",
        "peft",
    ]
    script = f"""
import json, sys
import treepo
import treepo.audit
import treepo.dsl
import treepo.llm
import treepo.methods
import treepo.methods.llm
import treepo.methods.dspy
loaded = {{m: (m in sys.modules) for m in {heavy!r}}}
print(json.dumps(loaded))
assert not any(loaded.values()), f"Heavy imports leaked: {{loaded}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_section_sentinel_and_dag_concurrency_parity(tmp_path: Path) -> None:
    from treepo.llm.json_records import TokenUsage
    from treepo.methods._llm_tree import (
        CallExecutionOutcome,
        build_call_audit_records,
        execute_llm_trees,
        is_all_sections_no_mention,
    )

    sentinel = "[NO_RELEVANT_MENTION]"
    headers = ("Economic", "Social", "Foreign")

    # Markdown headers followed immediately by next header (no blank line)
    assert is_all_sections_no_mention(
        "## Economic\n[NO_RELEVANT_MENTION]\n## Social\n[NO_RELEVANT_MENTION]",
        headers,
        sentinel,
    )
    assert is_all_sections_no_mention(
        "## Economic\nSocial: [NO_RELEVANT_MENTION]",
        headers,
        sentinel,
    )
    # Duplicate header where second occurrence has real content must return False
    assert not is_all_sections_no_mention(
        "Economic: [NO_RELEVANT_MENTION]\nEconomic: Cut corporate taxes.",
        headers,
        sentinel,
    )
    # Inline prose without header should return False
    assert not is_all_sections_no_mention(
        "The Economic: policy here is [NO_RELEVANT_MENTION]",
        headers,
        sentinel,
    )

    # Bit-for-bit parity between max_concurrency=1 and max_concurrency=16 with recompression + checkpoint
    trees = [
        build_balanced_tree_record(f"doc_{i}", [f"leaf {i}:{j}" for j in range(9)], root_label=float(i))
        for i in range(12)
    ]

    def leaf_fn(i: int, node: Any, _tree: Any) -> CallExecutionOutcome:
        return CallExecutionOutcome(
            text=f"L({i},{node.node_id})",
            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        )

    def merge_fn(i: int, node: Any, left: str, right: str, _tree: Any) -> CallExecutionOutcome:
        return CallExecutionOutcome(
            text=f"M({left}+{right})",
            usage=TokenUsage(input_tokens=20, output_tokens=8, total_tokens=28),
        )

    def recomp_fn(i: int, _node: Any, text: str, r_idx: int, _tree: Any) -> CallExecutionOutcome:
        return CallExecutionOutcome(
            text=f"R{r_idx}({text})",
            usage=TokenUsage(input_tokens=12, output_tokens=6, total_tokens=18),
        )

    def readout_fn(i: int, _tree: Any, summary: str, _nodes: Any):
        return float(len(summary)), [{"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}], "ok", None

    seq = execute_llm_trees(
        trees,
        leaf_fn=leaf_fn,
        merge_fn=merge_fn,
        recompress_fn=recomp_fn,
        readout_fn=readout_fn,
        max_concurrency=1,
        recompression_rounds=2,
        trace_checkpoint_path=tmp_path / "seq.jsonl",
    )
    par = execute_llm_trees(
        trees,
        leaf_fn=leaf_fn,
        merge_fn=merge_fn,
        recompress_fn=recomp_fn,
        readout_fn=readout_fn,
        max_concurrency=16,
        max_in_flight_docs=8,
        recompression_rounds=2,
        trace_checkpoint_path=tmp_path / "par.jsonl",
    )
    assert [t.to_dict() for t in seq] == [t.to_dict() for t in par]
    assert build_call_audit_records(seq, trees, sufficiency_eps=5.0) == build_call_audit_records(
        par, trees, sufficiency_eps=5.0
    )


# ---------------------------------------------------------------------------
# Stage 2 Referee Regressions: M1 (DSPy rubric + RolePromptPolicy), M3 (seed
# train tree states + context-window safety), S3 (meta-refusal regex, section
# aliases, missing-header vs sentinel telemetry)
# ---------------------------------------------------------------------------


def _with_node_labels(rec: TreeRecord, default_label: float = 10.0) -> TreeRecord:
    from dataclasses import replace

    relabeled = tuple(
        replace(n, label=float(default_label)) if n.label is None else n
        for n in rec.nodes
    )
    return replace(rec, nodes=relabeled)


def test_stage2_m1_dspy_frozen_f_rubric_and_g_role_prompt_policy(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from treepo.llm.openai_compatible import ChatCompletionResult
    from treepo.methods.dspy import DSPyFamily, DSPyFamilyConfig

    f_calls: list[dict[str, Any]] = []
    g_calls: list[dict[str, Any]] = []
    created_signatures: list[dict[str, Any]] = []

    class _FakeSig:
        def __init__(self, fields: Any, *, instructions: str = "") -> None:
            self.fields = fields
            self.instructions = instructions
            created_signatures.append({"fields": fields, "instructions": instructions})

    class _FakePredict:
        def __init__(self, sig: Any, *, instructions: str | None = None) -> None:
            self.signature = sig
            self.instructions = (
                instructions
                if instructions is not None
                else getattr(sig, "instructions", "")
            )
            self.kind = "f" if "prediction_json" in getattr(sig, "fields", {}) else "g"

        def __call__(self, **kwargs: Any) -> Any:
            if self.kind == "f":
                f_calls.append({"instructions": self.instructions, "kwargs": dict(kwargs)})
                return SimpleNamespace(prediction_json="25.0")
            g_calls.append({"instructions": self.instructions, "kwargs": dict(kwargs)})
            return SimpleNamespace(state="Compact RILE summary.")

        def save(self, path: str, save_program: bool = False) -> None:
            del save_program
            Path(path).write_text(
                json.dumps({"kind": self.kind, "instructions": self.instructions}),
                encoding="utf-8",
            )

        def load(self, path: str) -> None:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            self.instructions = str(payload["instructions"])

    fake_dspy = SimpleNamespace(
        Signature=_FakeSig,
        InputField=lambda **kw: dict(kw),
        OutputField=lambda **kw: dict(kw),
        Predict=_FakePredict,
        Module=_FakePredict,
    )

    class _CaptureCompiler:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def compile(self, *, program, metric, trainset, valset, kind, **_kwargs: Any):
            del valset
            self.calls.append(
                {
                    "kind": str(kind),
                    "program": program,
                    "trainset": list(trainset),
                }
            )
            for row in trainset[:2]:
                metric(row, SimpleNamespace(state="Compact RILE summary."))
            return program

    policy = RolePromptPolicy(
        leaf_system="LEAF_POLICY_SYS: Extract directional RILE evidence from excerpt.",
        leaf_user_template=(
            "LEAF_POLICY_USER ({chunk_number}/{total_chunks}):\n"
            "{sentinel_rule}{custom_instruction_block}{text}"
        ),
        merge_system="MERGE_POLICY_SYS: Merge two RILE analytical summaries.",
        merge_user_template=(
            "MERGE_POLICY_USER:\n{sentinel_merge_rules}"
            "{custom_instruction_block}LEFT={left_summary}\nRIGHT={right_summary}"
        ),
        custom_instruction="Preserve economic and social balance.",
    )
    trees = [
        _with_node_labels(
            build_balanced_tree_record(
                tree_id=f"m1_{i}",
                doc_id=f"m1_{i}",
                leaves=[f"Manifesto {i} chunk A", f"Manifesto {i} chunk B"],
                root_label=25.0,
                metadata={"split": "train" if i < 2 else "test"},
            ),
            default_label=25.0,
        )
        for i in range(3)
    ]

    compiler = _CaptureCompiler()
    family = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            validation_fraction=0.0,
            system_prompt="You are a political scientist coding RILE on [-100, +100].",
            prompt_template=(
                "Rate this summary on the RILE scale from -100 to +100.\n"
                "Return ONLY a single number.\n\nSummary:\n{text}"
            ),
            min_score=-100.0,
            max_score=100.0,
            role_prompt_policy=policy,
            no_mention_sentinel=NO_MENTION_SENTINEL,
            allow_identity_g_targets=False,
            require_g_reference_state=False,
            audit_laws=False,
        ),
        compiler=compiler,
        dspy_module=fake_dspy,
    )

    frozen_f = family.initial_frozen_f_artifact(output_dir=tmp_path / "m1")
    f_instr = family._dspy_signature_instructions("f")
    g_instr = family._dspy_signature_instructions("g")

    assert "RILE on [-100, +100]" in f_instr
    assert "Return ONLY a single number." in f_instr
    assert "[-100, 100]" in f_instr
    assert "Declared target/oracle catalog: []" not in f_instr
    assert frozen_f["signature_contract"]["instructions_source"] == "derived_from_prompt_config"

    assert "LEAF_POLICY_SYS" in g_instr
    assert "MERGE_POLICY_SYS" in g_instr
    assert "Preserve economic and social balance." in g_instr
    assert NO_MENTION_SENTINEL in g_instr
    assert "Declared target/oracle catalog: []" not in g_instr
    assert (
        family._dspy_signature_contract("g")["instructions_source"]
        == "derived_from_role_prompt_policy"
    )

    outcome = family.train_g(
        g_init=None,
        f=frozen_f,
        traces=trees[:2],
        output_dir=tmp_path / "m1_g",
        iteration=1,
    )
    assert outcome.update_performed is True
    assert len(compiler.calls) == 1
    g_trainset = compiler.calls[0]["trainset"]
    leaf_rows = [r for r in g_trainset if getattr(r, "role", "") == "leaf"]
    merge_rows = [r for r in g_trainset if getattr(r, "role", "") == "merge"]
    assert leaf_rows and merge_rows
    assert all("LEAF_POLICY_SYS" in str(r.prompt) and "LEAF_POLICY_USER" in str(r.prompt) for r in leaf_rows)
    assert all("MERGE_POLICY_SYS" in str(r.prompt) and "MERGE_POLICY_USER" in str(r.prompt) for r in merge_rows)
    assert all(NO_MENTION_SENTINEL in str(r.prompt) for r in leaf_rows + merge_rows)

    # Judge f received the derived RILE rubric during compile metric evaluation
    assert f_calls
    assert all("RILE on [-100, +100]" in c["instructions"] for c in f_calls)

    # Evaluation inference also sends RolePromptPolicy prompts to g and rubric to f
    g_calls.clear()
    f_calls.clear()
    preds = family.score_roots_with_f(f=frozen_f, g=outcome.artifact, trees=trees[2:])
    assert preds == [25.0]
    assert len(g_calls) == 3  # 2 leaves + 1 merge
    assert any("LEAF_POLICY_USER" in c["kwargs"]["prompt"] for c in g_calls)
    assert any("MERGE_POLICY_USER" in c["kwargs"]["prompt"] for c in g_calls)
    assert all("LEAF_POLICY_SYS" in c["instructions"] for c in g_calls)
    assert len(f_calls) == 1
    assert "RILE on [-100, +100]" in f_calls[0]["instructions"]

    # Explicit f_signature_instructions takes precedence over derived rubric
    explicit_family = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            f_signature_instructions="EXPLICIT_TASK_F_RUBRIC",
            system_prompt="Ignored when f_signature_instructions is set.",
        ),
        dspy_module=fake_dspy,
    )
    assert explicit_family._dspy_signature_instructions("f") == "EXPLICIT_TASK_F_RUBRIC"
    assert (
        explicit_family._dspy_signature_contract("f")["instructions_source"]
        == "configured_task_owned"
    )

    # Chat-client-backed frozen f (no dspy_module / no lm_config) sends exact system_prompt + template
    recorded_chat: list[list[dict[str, str]]] = []

    class _MockChatClient:
        def complete_chat_result(self, messages, **_kw: Any) -> ChatCompletionResult:
            recorded_chat.append([dict(m) for m in messages])
            return ChatCompletionResult(
                text="-12.5",
                usage=TokenUsage(input_tokens=10, output_tokens=3, total_tokens=13),
                latency_ms=1.0,
            )

    chat_family = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            system_prompt="CHAT_FROZEN_RILE_SYSTEM",
            prompt_template="CHAT_FROZEN_RILE_USER:\n{text}",
        ),
        chat_client=_MockChatClient(),
        g_program=lambda *, prompt: {"state": "summary from g"},
    )
    chat_preds = chat_family.score_roots_with_f(f=None, g=None, trees=trees[2:])
    assert chat_preds == [-12.5]
    assert len(recorded_chat) == 1
    assert recorded_chat[0][0]["content"] == "CHAT_FROZEN_RILE_SYSTEM"
    assert "CHAT_FROZEN_RILE_USER:\nsummary from g" == recorded_chat[0][1]["content"]


def test_stage2_m3_seed_train_tree_states_and_context_window_safety(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from treepo.methods.dspy import DSPyFamily, DSPyFamilyConfig

    g_seed_prompts: list[str] = []

    class _SeedStubG:
        def __call__(self, *, prompt: str) -> Any:
            g_seed_prompts.append(str(prompt))
            if "[TREEPO_G_CALL=leaf]" in prompt:
                if "NO_CONTENT_LEAF" in prompt:
                    return SimpleNamespace(state=NO_MENTION_SENTINEL)
                return SimpleNamespace(state="COMPACT_LEAF_STATE")
            return SimpleNamespace(state="COMPACT_MERGE_STATE")

        def save(self, path: str, save_program: bool = False) -> None:
            del save_program
            Path(path).write_text('{"kind": "g"}', encoding="utf-8")

    class _CaptureCompiler:
        def __init__(self) -> None:
            self.trainsets: list[list[Any]] = []

        def compile(self, *, program, metric, trainset, valset, **_kwargs: Any):
            del metric, valset
            self.trainsets.append(list(trainset))
            return program

    def _loader(*, path: Path, **_kw: Any) -> Any:
        del path
        return _SeedStubG()

    # Build 2 trees with large raw leaf text (40 words each -> 160 words concatenated at root!)
    # and empty node.state. With lm_context_window_tokens=110 (word-count proxy), raw descendant
    # concatenation at merge nodes would overflow, whereas seeded compact summaries easily fit!
    big_chunk_a = "RAW_LEAF_PAYLOAD_A " + " ".join(f"tokA{k}" for k in range(35))
    big_chunk_b = "RAW_LEAF_PAYLOAD_B " + " ".join(f"tokB{k}" for k in range(35))
    big_chunk_c = "RAW_LEAF_PAYLOAD_C " + " ".join(f"tokC{k}" for k in range(35))
    big_chunk_d = "RAW_LEAF_PAYLOAD_D " + " ".join(f"tokD{k}" for k in range(35))

    tree_full = _with_node_labels(
        build_balanced_tree_record(
            tree_id="seed_0",
            doc_id="seed_0",
            leaves=[big_chunk_a, big_chunk_b, big_chunk_c, big_chunk_d],
            root_label=10.0,
            metadata={"split": "train"},
        ),
        default_label=10.0,
    )
    tree_with_sentinel = _with_node_labels(
        build_balanced_tree_record(
            tree_id="seed_1",
            doc_id="seed_1",
            leaves=["NO_CONTENT_LEAF", "substantive short policy text"],
            root_label=20.0,
            metadata={"split": "train"},
        ),
        default_label=20.0,
    )

    compiler = _CaptureCompiler()
    family = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            validation_fraction=0.0,
            seed_train_tree_states=True,
            lm_context_window_tokens=110,
            no_mention_sentinel=NO_MENTION_SENTINEL,
            allow_identity_g_targets=False,
            require_g_reference_state=False,
            audit_laws=False,
        ),
        g_program=_SeedStubG(),
        f_program=lambda *, state: 10.0,
        compiler=compiler,
        program_loader=_loader,
        token_count_fn=lambda text: len(str(text).split()),
    )

    outcome = family.train_g(
        g_init=None,
        f=None,
        traces=[tree_full, tree_with_sentinel],
        output_dir=tmp_path / "m3_seed",
        iteration=1,
    )
    assert outcome.update_performed is True
    assert outcome.artifact["seed_train_tree_states"] is True
    assert outcome.artifact["seed_train_tree_states_executed"] is True
    assert outcome.artifact["seeded_node_state_count"] > 0
    assert outcome.artifact["skipped_over_budget_row_count"] == 0

    g_rows = compiler.trainsets[0]
    merge_rows = [r for r in g_rows if getattr(r, "role", "") == "merge"]
    assert merge_rows
    for row in merge_rows:
        prompt_str = str(row.prompt)
        # Merge prompts received compact seeded child summaries, NEVER raw leaf payloads
        assert "RAW_LEAF_PAYLOAD_" not in prompt_str
        assert ("COMPACT_LEAF_STATE" in prompt_str) or ("COMPACT_MERGE_STATE" in prompt_str)
        assert bool(getattr(row, "used_generated_children", False)) is True

    # Sentinel bypass during seeding: tree_with_sentinel had 1 sentinel leaf + 1 substantive leaf,
    # so its merge node bypassed g_program with 0 merge calls for that pair!
    merge_seed_calls = [p for p in g_seed_prompts if "[TREEPO_G_CALL=merge]" in p]
    # tree_full has 3 merges (2 inner + 1 root); tree_with_sentinel has 0 merge calls (bypassed!)
    assert len(merge_seed_calls) == 3

    # Context-window overflow safety: one deliberately oversized leaf row is skipped with warning
    huge_leaf = "HUGE_OVERFLOW " + " ".join(f"w{k}" for k in range(250))
    tree_overflow = _with_node_labels(
        build_balanced_tree_record(
            tree_id="seed_ovf",
            doc_id="seed_ovf",
            leaves=[huge_leaf, "small valid leaf text"],
            root_label=12.0,
            metadata={"split": "train"},
        ),
        default_label=12.0,
    )
    compiler2 = _CaptureCompiler()
    family2 = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            validation_fraction=0.0,
            seed_train_tree_states=True,
            truncation_policy="skip_overflow",
            lm_context_window_tokens=110,
            allow_identity_g_targets=False,
            require_g_reference_state=False,
            audit_laws=False,
        ),
        g_program=_SeedStubG(),
        f_program=lambda *, state: 12.0,
        compiler=compiler2,
        program_loader=_loader,
        token_count_fn=lambda text: len(str(text).split()),
    )
    with pytest.warns(RuntimeWarning, match=r"(?i)over-budget"):
        outcome2 = family2.train_g(
            g_init=None,
            f=None,
            traces=[tree_overflow],
            output_dir=tmp_path / "m3_ovf",
            iteration=1,
        )
    assert outcome2.artifact["skipped_over_budget_row_count"] >= 1
    assert all("HUGE_OVERFLOW" not in str(r.prompt) for r in compiler2.trainsets[0])


def test_stage2_s3_meta_refusal_regex_precision_and_recall() -> None:
    # Genuine political prose MUST NOT trigger meta-refusal false positives
    benign_political_prose = [
        "Public services already provided by local municipalities will be expanded.",
        "Healthcare benefits already provided to pensioners remain protected under our plan.",
        "It appears there are strong views across rural and urban constituencies.",
        "It appears there are regional differences on taxation and decentralization.",
        "The coalition supports education programs already provided in public schools.",
    ]
    for sample in benign_political_prose:
        assert not is_meta_refusal(sample), f"False positive meta-refusal on: {sample!r}"

    # Real LLM refusals MUST STILL be detected
    real_refusals = [
        "Please provide the text of the manifesto so I can summarize it.",
        "Please paste the actual document to proceed.",
        "I cannot summarize without the document.",
        "I am unable to analyze without the source manifesto.",
        "You have already provided a summary rather than the original manifesto.",
        "You already provided two previous AI analyses instead of the text.",
        "It appears there is no text included in your message.",
        "It appears you provided completed analyses instead of raw text.",
    ]
    for sample in real_refusals:
        assert is_meta_refusal(sample), f"Missed real meta-refusal: {sample!r}"


def test_stage2_s3_per_target_section_missing_header_aliases_and_sentinel_telemetry(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from treepo.methods.dspy import DSPyFamily, DSPyFamilyConfig

    # 1. Alias matching in extract_section and is_all_sections_no_mention
    headers = ("ECONOMIC", "SOCIAL", "EU", "DECENTRALIZATION")
    aliased_summary = (
        "ECONOMIC: Lower corporate taxes and deregulate markets.\n"
        "DECENTRALISATION: Transfer fiscal powers to regional assemblies.\n"
        "EUROPEAN UNION: [NO_RELEVANT_MENTION]"
    )
    assert "Lower corporate taxes" in extract_section(aliased_summary, "ECONOMIC", headers)
    assert "Transfer fiscal powers" in extract_section(aliased_summary, "DECENTRALIZATION", headers)
    assert extract_section(aliased_summary, "EU", headers) == NO_MENTION_SENTINEL
    assert extract_section(aliased_summary, "SOCIAL", headers) == ""

    all_sent_aliased = (
        "ECONOMIC: [NO_RELEVANT_MENTION]\n"
        "SOCIAL: [NO_RELEVANT_MENTION]\n"
        "EUROPEAN UNION: [NO_RELEVANT_MENTION]\n"
        "DECENTRALISATION: [NO_RELEVANT_MENTION]"
    )
    assert is_all_sections_no_mention(all_sent_aliased, headers, NO_MENTION_SENTINEL)

    # 2. End-to-end PromptedLLMFamily: distinguish section_header_missing vs section_no_mention
    #    and verify leaf_sentinel_count + root_sentinel_bypass_count in telemetry
    dims = ("economic", "social", "eu", "decentralization")
    section_map = dict(zip(dims, headers))

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_txt = str(msgs[-1].get("content", ""))
        if "SCORE_DIM:" in user_txt:
            if "Transfer fiscal powers" in user_txt:
                return _ok_completion("16.0", prompt_tokens=8, completion_tokens=2)
            return _ok_completion("12.0", prompt_tokens=8, completion_tokens=2)
        if "SUBSTANTIVE_ALIASED_LEAF" in user_txt:
            return _ok_completion(aliased_summary, prompt_tokens=20, completion_tokens=18)
        return _ok_completion(NO_MENTION_SENTINEL, prompt_tokens=12, completion_tokens=4)

    doc_partial = build_balanced_tree_record(
        tree_id="s3_doc0",
        doc_id="s3_doc0",
        leaves=["EMPTY_TOPIC_LEAF", "SUBSTANTIVE_ALIASED_LEAF"],
        metadata={
            "split": "test",
            "target_vector": {
                "economic": 12.0,
                "social": 10.0,
                "eu": None,
                "decentralization": 16.0,
            },
        },
    )
    doc_all_sentinel = build_balanced_tree_record(
        tree_id="s3_doc1",
        doc_id="s3_doc1",
        leaves=["EMPTY_TOPIC_LEAF_A", "EMPTY_TOPIC_LEAF_B"],
        metadata={
            "split": "test",
            "target_vector": {
                "economic": None,
                "social": None,
                "eu": None,
                "decentralization": None,
            },
        },
    )

    with _MockOpenAIServer(responder) as srv:
        res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "oracle_targets": [{"target_name": d, "oracle_id": f"benoit:{d}"} for d in dims],
                "train_data": [doc_partial],
                "eval_data": [doc_partial, doc_all_sentinel],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(no_mention_sentinel=NO_MENTION_SENTINEL)
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "f_readout_mode": "per_target_section",
                    "section_headers": headers,
                    "section_target_map": section_map,
                    "no_mention_sentinel": NO_MENTION_SENTINEL,
                    "root_target_partial": True,
                    "prompt_template": "SCORE_DIM:\n{text}",
                    "audit_laws": False,
                    "output_dir": str(tmp_path / "s3_per_target"),
                },
                "axis": {"max_iterations": 0, "leaf_count": 2},
            }
        )

    assert res.status == "success"
    assert res.scores[0] == {
        "economic": 12.0,
        "social": None,
        "eu": None,
        "decentralization": 16.0,
    }
    assert res.scores[1] is None

    results_json = json.loads(Path(res.artifacts["results_json"]).read_text(encoding="utf-8"))
    telem = res.artifacts["llm_telemetry"]
    assert telem == results_json["cost"]["marginal_inference"]["llm_telemetry"]
    assert telem["leaf_sentinel_count"] == 3  # 1 on doc0 + 2 on doc1
    assert telem["root_sentinel_bypass_count"] == 1  # doc1 only
    assert telem["section_no_mention_count"] == 5  # eu on doc0 + all 4 on doc1
    assert telem["section_header_missing_count"] == 1  # social on doc0 (NOT section_no_mention!)

    trace_rows = _read_jsonl(res.artifacts["tree_traces"][0])
    doc0_readouts = {r["target"]: r for r in trace_rows[0]["readout_calls"]}
    assert doc0_readouts["social"]["bypass"] == "section_header_missing"
    assert doc0_readouts["eu"]["bypass"] == "section_no_mention"
    assert "bypass" not in doc0_readouts["decentralization"]
    assert "bypass" not in doc0_readouts["economic"]

    # 3. Verify DSPyFamily per_target_section also parses prediction_json & logs section_header_missing
    dspy_family = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            target_names=dims,
            target_oracle_ids=tuple(f"benoit:{d}" for d in dims),
            f_readout_mode="per_target_section",
            section_headers=headers,
            section_target_map=section_map,
            no_mention_sentinel=NO_MENTION_SENTINEL,
            root_target_partial=True,
            per_target_prompt_templates={"decentralization": "DECENT_RUBRIC: {text}"},
        ),
        f_program=lambda *, state: SimpleNamespace(
            prediction_json="17.5" if "DECENT_RUBRIC" in state else "11.0"
        ),
        g_program=lambda *, prompt: SimpleNamespace(
            state=aliased_summary if "SUBSTANTIVE_ALIASED_LEAF" in prompt else NO_MENTION_SENTINEL
        ),
    )
    dspy_preds = dspy_family.score_roots_with_f(f=None, g=None, trees=[doc_partial])
    assert dspy_preds == [
        {
            "economic": 11.0,
            "social": None,
            "eu": None,
            "decentralization": 17.5,
        }
    ]
    dspy_telem = dspy_family.last_eval_telemetry()
    assert dspy_telem["leaf_sentinel_count"] == 1
    assert dspy_telem["section_no_mention_count"] == 1
    assert dspy_telem["section_header_missing_count"] == 1


def test_stage2_iter00_zero_shot_g_prevents_raw_doc_overflow(tmp_path: Path) -> None:
    """At iter_00 under g_mode='learned', DSPy evaluates via uncompiled zero-shot g.

    Long multi-leaf documents whose raw concatenated text exceeds
    ``lm_context_window_tokens`` (e.g. 32,768 tokens) must be compressed bottom-up
    by zero-shot ``g`` rather than passed raw into ``f_program`` as identity text.
    """
    from types import SimpleNamespace

    f_states_seen: list[str] = []
    g_prompts_seen: list[str] = []

    class _FakeSig:
        def __init__(self, fields: Any, *, instructions: str = "") -> None:
            self.fields = fields
            self.instructions = instructions

    class _FakePredict:
        def __init__(self, sig: Any, *, instructions: str | None = None) -> None:
            self.signature = sig
            self.instructions = (
                instructions
                if instructions is not None
                else getattr(sig, "instructions", "")
            )
            self.kind = "f" if "prediction_json" in getattr(sig, "fields", {}) else "g"

        def __call__(self, **kwargs: Any) -> Any:
            if self.kind == "f":
                state = str(kwargs.get("state") or "")
                f_states_seen.append(state)
                return SimpleNamespace(prediction_json="15.0")
            prompt = str(kwargs.get("prompt") or "")
            g_prompts_seen.append(prompt)
            return SimpleNamespace(state="Compact bounded C-Tree summary.")

        def save(self, path: str, save_program: bool = False) -> None:
            del save_program
            Path(path).write_text(
                json.dumps({"kind": self.kind, "instructions": self.instructions}),
                encoding="utf-8",
            )

        def load(self, path: str) -> None:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            self.instructions = str(payload["instructions"])

    fake_dspy = SimpleNamespace(
        Signature=_FakeSig,
        InputField=lambda **kw: dict(kw),
        OutputField=lambda **kw: dict(kw),
        Predict=_FakePredict,
        Module=_FakePredict,
    )

    class _NoopCompiler:
        def __init__(self) -> None:
            self.kinds: list[str] = []

        def compile(self, *, program, kind, **_kwargs: Any):
            self.kinds.append(str(kind))
            return program

    # 8 leaves x 6,000 bytes each = 48,000+ UTF-8 bytes raw doc > 32,768-token window,
    # while every single leaf (~6K bytes) fits cleanly inside the 29,952-token available budget!
    leaves = [f"LEAF_{idx}_BODY " + ("policy " * 850) for idx in range(8)]
    long_train = _with_node_labels(
        build_balanced_tree_record(
            tree_id="long_train_0",
            doc_id="long_train_0",
            leaves=leaves,
            root_label=15.0,
            metadata={"split": "train"},
        ),
        default_label=15.0,
    )
    long_eval = _with_node_labels(
        build_balanced_tree_record(
            tree_id="long_eval_0",
            doc_id="long_eval_0",
            leaves=leaves,
            root_label=15.0,
            metadata={"split": "test"},
        ),
        default_label=15.0,
    )
    assert len(long_eval.text.encode("utf-8")) > 32768

    compiler = _NoopCompiler()
    res = treepo.fit(
        {
            "family": "dspy",
            "f_mode": "frozen",
            "g_mode": "learned",
            "local_law_weight": 1.0,
            "train_data": [long_train],
            "eval_data": [long_eval],
            "backend_config": {
                "optimizer": "bootstrap",
                "validation_fraction": 0.0,
                "seed_train_tree_states": True,
                "lm_context_window_tokens": 32768,
                "max_completion_tokens": 768,
                "prompt_template_overhead_tokens": 2048,
                "system_prompt": "Score manifesto RILE on [-100, 100].",
                "prompt_template": "Rate RILE:\n{text}",
                "role_prompt_policy": RolePromptPolicy(),
                "allow_identity_g_targets": False,
                "require_g_reference_state": False,
                "compiler": compiler,
                "dspy_module": fake_dspy,
                "audit_laws": False,
                "output_dir": str(tmp_path / "dspy_iter00_long"),
            },
            "axis": {"max_iterations": 2, "leaf_count": 8},
        }
    )

    assert res.status == "success"
    assert compiler.kinds == ["g"]
    assert np.allclose(res.scores, [15.0])
    # Both iter_00 (zero-shot g) and iter_02 (compiled g) passed compact summaries into f,
    # NEVER the raw >32K-token full document!
    assert len(f_states_seen) >= 2
    assert all(len(s.encode("utf-8")) < 512 for s in f_states_seen)
    assert all("LEAF_0_BODY" not in s for s in f_states_seen)
    assert len(g_prompts_seen) >= 15

    # Also verify truncation_policy="skip_overflow" handles an individually huge leaf cleanly at eval
    from treepo.methods.dspy import DSPyFamily, DSPyFamilyConfig

    ovf_leaf = "OVERSIZE_LEAF " + ("token " * 500)
    ovf_tree = build_balanced_tree_record(
        tree_id="ovf_eval",
        doc_id="ovf_eval",
        leaves=[ovf_leaf, "short leaf"],
        root_label=10.0,
        metadata={"split": "test"},
    )
    ovf_family = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            lm_context_window_tokens=200,
            truncation_policy="skip_overflow",
            audit_laws=False,
        ),
        dspy_module=fake_dspy,
        token_count_fn=lambda text: len(str(text).split()),
    )
    ovf_f = ovf_family.initial_frozen_f_artifact(output_dir=tmp_path / "ovf_f")
    preds = ovf_family.score_roots_with_f(f=ovf_f, g=None, trees=[ovf_tree])
    assert preds == [None]
    assert ovf_family.last_eval_telemetry()["overflow_count"] == 1


def test_stage2_label_only_g_max_labeled_demos_zero_and_no_g_instruction_duplication(
    tmp_path: Path,
) -> None:
    """Label-only g trainsets auto-set max_labeled_demos=0; explicit g instructions do not duplicate policy."""
    from types import SimpleNamespace

    from treepo.methods.dspy import DSPyFamily, DSPyFamilyConfig

    optimizer_init_kwargs: list[tuple[str, dict[str, Any]]] = []

    class _FakeExample:
        def __init__(self, **values: Any) -> None:
            self._values = dict(values)
            for k, v in values.items():
                setattr(self, k, v)

        def with_inputs(self, *_names: str) -> "_FakeExample":
            return self

    class _FakeSig:
        def __init__(self, fields: Any, *, instructions: str = "") -> None:
            self.fields = fields
            self.instructions = instructions

    class _FakePredict:
        def __init__(self, sig: Any, *, instructions: str | None = None) -> None:
            self.signature = sig
            self.instructions = (
                instructions
                if instructions is not None
                else getattr(sig, "instructions", "")
            )
            self.kind = "f" if "prediction_json" in getattr(sig, "fields", {}) else "g"

        def __call__(self, **_kwargs: Any) -> Any:
            if self.kind == "f":
                return SimpleNamespace(prediction_json="10.0")
            return SimpleNamespace(state="Compact state.")

        def save(self, path: str, save_program: bool = False) -> None:
            del save_program
            Path(path).write_text('{"kind": "prog"}', encoding="utf-8")

        def load(self, path: str) -> None:
            del path

    def _make_fake_opt(opt_name: str):
        class _FakeOpt:
            def __init__(self, metric: Any, **kwargs: Any) -> None:
                del metric
                optimizer_init_kwargs.append((opt_name, dict(kwargs)))

            def compile(self, program: Any, *, trainset: Any, valset: Any = None) -> Any:
                del trainset, valset
                return program

        return _FakeOpt

    fake_dspy = SimpleNamespace(
        Signature=_FakeSig,
        InputField=lambda **kw: dict(kw),
        OutputField=lambda **kw: dict(kw),
        Predict=_FakePredict,
        Module=_FakePredict,
        Example=_FakeExample,
        BootstrapFewShot=_make_fake_opt("BootstrapFewShot"),
        BootstrapFewShotWithRandomSearch=_make_fake_opt("BootstrapFewShotWithRandomSearch"),
        MIPROv2=_make_fake_opt("MIPROv2"),
    )

    trees = [
        _with_node_labels(
            build_balanced_tree_record(
                tree_id=f"ld_{i}",
                doc_id=f"ld_{i}",
                leaves=[f"doc {i} leaf A", f"doc {i} leaf B"],
                root_label=10.0,
                metadata={"split": "train"},
            ),
            default_label=10.0,
        )
        for i in range(2)
    ]

    # 1a. Label-only g trainset (state="") -> max_labeled_demos=0 auto-applied for bootstrap_random_search
    for opt_name, expected_cls in (
        ("bootstrap_random_search", "BootstrapFewShotWithRandomSearch"),
        ("bootstrap", "BootstrapFewShot"),
        ("mipro", "MIPROv2"),
    ):
        optimizer_init_kwargs.clear()
        fam = DSPyFamily(
            config=DSPyFamilyConfig(
                optimizer=opt_name,
                validation_fraction=0.0,
                allow_identity_g_targets=False,
                require_g_reference_state=False,
                audit_laws=False,
            ),
            dspy_module=fake_dspy,
        )
        frozen_f = fam.initial_frozen_f_artifact(output_dir=tmp_path / f"f_{opt_name}")
        fam.train_g(
            g_init=None,
            f=frozen_f,
            traces=trees,
            output_dir=tmp_path / f"g_{opt_name}",
            iteration=2,
        )
        assert len(optimizer_init_kwargs) == 1
        assert optimizer_init_kwargs[0][0] == expected_cls
        assert optimizer_init_kwargs[0][1].get("max_labeled_demos") == 0

    # 1b. Explicit user override in optimizer_kwargs is respected
    optimizer_init_kwargs.clear()
    fam_override = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap_random_search",
            optimizer_kwargs={"max_labeled_demos": 3},
            validation_fraction=0.0,
            allow_identity_g_targets=False,
            require_g_reference_state=False,
            audit_laws=False,
        ),
        dspy_module=fake_dspy,
    )
    fam_override.train_g(
        g_init=None,
        f=fam_override.initial_frozen_f_artifact(output_dir=tmp_path / "f_ov"),
        traces=trees,
        output_dir=tmp_path / "g_ov",
        iteration=2,
    )
    assert optimizer_init_kwargs[0][1].get("max_labeled_demos") == 3

    # 1c. Non-empty reference states do NOT force max_labeled_demos=0
    optimizer_init_kwargs.clear()
    fam_ref = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap_random_search",
            validation_fraction=0.0,
            allow_identity_g_targets=True,
            require_g_reference_state=False,
            audit_laws=False,
        ),
        dspy_module=fake_dspy,
    )
    fam_ref.train_g(
        g_init=None,
        f=fam_ref.initial_frozen_f_artifact(output_dir=tmp_path / "f_ref"),
        traces=trees,
        output_dir=tmp_path / "g_ref",
        iteration=2,
    )
    assert "max_labeled_demos" not in optimizer_init_kwargs[0][1]

    # 2. Explicit g_signature_instructions + role_prompt_policy MUST NOT duplicate policy text
    policy = RolePromptPolicy(
        leaf_system="UNIQUE_LEAF_SYSTEM_GUIDANCE_TOKEN",
        merge_system="UNIQUE_MERGE_SYSTEM_GUIDANCE_TOKEN",
    )
    explicit_g_instr = (
        "Custom shared-g header.\n"
        f"Leaf: {policy.leaf_system}\n"
        f"Merge: {policy.merge_system}"
    )
    fam_explicit = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            g_signature_instructions=explicit_g_instr,
            role_prompt_policy=policy,
            no_mention_sentinel=NO_MENTION_SENTINEL,
        ),
        dspy_module=fake_dspy,
    )
    rendered_explicit = fam_explicit._dspy_signature_instructions("g")
    assert rendered_explicit == explicit_g_instr
    assert rendered_explicit.count("UNIQUE_LEAF_SYSTEM_GUIDANCE_TOKEN") == 1
    assert rendered_explicit.count("UNIQUE_MERGE_SYSTEM_GUIDANCE_TOKEN") == 1
    assert (
        fam_explicit._dspy_signature_contract("g")["instructions_source"]
        == "configured_task_owned"
    )

    # Without explicit g_signature_instructions, policy is still derived cleanly once
    fam_derived = DSPyFamily(
        config=DSPyFamilyConfig(
            optimizer="bootstrap",
            g_signature_instructions=None,
            role_prompt_policy=policy,
            no_mention_sentinel=NO_MENTION_SENTINEL,
        ),
        dspy_module=fake_dspy,
    )
    rendered_derived = fam_derived._dspy_signature_instructions("g")
    assert rendered_derived.count("UNIQUE_LEAF_SYSTEM_GUIDANCE_TOKEN") == 1
    assert rendered_derived.count("UNIQUE_MERGE_SYSTEM_GUIDANCE_TOKEN") == 1
    assert (
        fam_derived._dspy_signature_contract("g")["instructions_source"]
        == "derived_from_role_prompt_policy"
    )


def test_http400_context_overflow_guard_role_demo_filtering_and_dspy_round_robin() -> None:
    from types import SimpleNamespace

    from treepo.methods._llm_tree import is_context_overflow_exception
    from treepo.methods.dspy import DSPyFamilyConfig, build_dspy_family
    from treepo.methods.llm import PromptedLLMFamily, PromptedLLMFamilyConfig

    # 1. Runtime HTTP 400 context-length error under skip_overflow -> clean context_overflow trace
    class FakeOverflowHTTPError(RuntimeError):
        def __init__(self) -> None:
            super().__init__("400 Client Error: Bad Request")
            self.response = SimpleNamespace(
                status_code=400,
                text='{"error":{"message":"This model\'s maximum context length is 160000 tokens. However, you requested 175243 tokens."}}',
            )

    assert is_context_overflow_exception(FakeOverflowHTTPError())
    assert not is_context_overflow_exception(RuntimeError("generic 500 internal error"))

    def raising_client(*, messages: Any, **_kwargs: Any) -> str:
        del messages
        raise FakeOverflowHTTPError()

    fam_llm = PromptedLLMFamily(
        config=PromptedLLMFamilyConfig(
            model="test-gemma4",
            truncation_policy="skip_overflow",
            max_context_tokens=160000,
        ),
        predict_fn=raising_client,
    )
    preds = fam_llm.score_roots_with_f(f=None, g=None, trees=["borderline long doc"])
    assert preds == [None]
    traces = fam_llm.last_eval_traces()
    assert len(traces) == 1
    assert traces[0]["status"] == "context_overflow"

    # 2. Role-matched demo filtering in DSPy shared-g
    class CloneableFakePredict:
        def __init__(self) -> None:
            self.demos: list[dict[str, str]] = [
                {"prompt": "[TREEPO_G_CALL=merge]\nPART A + PART B", "state": "MERGED_DEMO"},
                {"prompt": "[TREEPO_G_CALL=leaf]\nRAW CHUNK", "state": "LEAF_DEMO"},
            ]

        def deepcopy(self) -> "CloneableFakePredict":
            clone = CloneableFakePredict()
            clone.demos = list(self.demos)
            return clone

        def __call__(self, *, prompt: str) -> SimpleNamespace:
            return SimpleNamespace(state=f"n_demos={len(self.demos)}:{prompt.splitlines()[0]}")

    seen_lm_kwargs: list[dict[str, Any]] = []
    fake_dspy = SimpleNamespace(
        LM=lambda **kw: (seen_lm_kwargs.append(dict(kw)) or SimpleNamespace(**kw)),
    )
    fam_dspy = build_dspy_family(
        {
            "optimizer": "none",
            "model": "gemma-4-31b",
            "api_bases": ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"),
            "dspy_module": fake_dspy,
        }
    )
    prog = CloneableFakePredict()
    leaf_view = fam_dspy._dspy_role_matched_g_program(prog, "[TREEPO_G_CALL=leaf]\nhello")
    merge_view = fam_dspy._dspy_role_matched_g_program(prog, "[TREEPO_G_CALL=merge]\nhello")
    recomp_view = fam_dspy._dspy_role_matched_g_program(prog, "[TREEPO_G_CALL=recompression]\nhello")
    assert len(leaf_view.demos) == 1 and "leaf" in leaf_view.demos[0]["prompt"]
    assert len(merge_view.demos) == 1 and "merge" in merge_view.demos[0]["prompt"]
    assert len(recomp_view.demos) == 0
    assert len(prog.demos) == 2  # persisted program itself untouched

    # 3. Multi-endpoint round-robin across api_bases
    lm0 = fam_dspy._dspy_lm(fake_dspy, round_robin=True)
    lm1 = fam_dspy._dspy_lm(fake_dspy, round_robin=True)
    assert lm0.api_base != lm1.api_base
    assert {lm0.api_base, lm1.api_base} == {
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8001/v1",
    }

    # 4. Lightweight zero-DSPy quantile-stratified exemplar selection in PromptedLLMFamily
    many_traces = [
        SimpleNamespace(
            tree_id=f"doc_{idx:02d}",
            root_label=float(idx * 10 - 90),
            text=f"Manifesto {idx} " + ("x" * 2500),
            metadata={"doc_id": f"doc_{idx:02d}", "oracle_target": float(idx * 10 - 90)},
        )
        for idx in range(20)
    ]
    fam_q = PromptedLLMFamily(
        config=PromptedLLMFamilyConfig(
            model="test-gemma4",
            max_supervised_examples=4,
            max_supervised_example_chars=300,
        )
    )
    f_art = fam_q.train_f(
        f_init=None,
        g=None,
        traces=many_traces,
        output_dir=Path("/tmp"),
        iteration=1,
    )
    ex_lines = f_art["supervised_examples"].splitlines()
    assert len(ex_lines) == 4
    assert "doc_00" in ex_lines[0] and "doc_19" in ex_lines[-1]
    assert all(len(line) < 400 for line in ex_lines)


def test_train_f_ctree_summary_exemplars_checkpoint_digest_and_render_prompt_overflow(
    tmp_path: Path,
) -> None:
    from treepo.chunking import chunk_batch_to_tree_records
    from treepo.methods.contracts import normalize_f_mode
    from treepo.methods.llm import (
        PromptedLLMFamily,
        PromptedLLMFamilyConfig,
        prompted_ctree_g_artifact,
    )

    assert normalize_f_mode("learned") == "trained"
    assert normalize_f_mode("trained") == "trained"
    assert normalize_f_mode("frozen") == "frozen"

    docs = [f"Section A {i}. " * 40 + "\n\n" + f"Section B {i}. " * 40 for i in range(6)]
    ids = [f"tr_{i}" for i in range(6)]
    labels = [float(i + 1) for i in range(6)]
    train_recs = chunk_batch_to_tree_records(ids, docs, target_size=350, max_size=350, root_labels=labels)

    seen_prompts: list[str] = []

    def mock_chat(*, messages: Any, **_kw: Any) -> str:
        user_msg = str(messages[-1]["content"])
        seen_prompts.append(user_msg)
        if "SCORE_HERE:" in user_msg:
            anchors_block = user_msg.split("SCORE_HERE:", 1)[0]
            return "5.5" if "target=" in anchors_block else "2.0"
        return f"CTREE_SUMMARY({len(user_msg)})"

    ckpt_path = tmp_path / "resume_ckpt.jsonl"
    fam = PromptedLLMFamily(
        config=PromptedLLMFamilyConfig(
            model="test-gemma4",
            prompt_template="ANCHORS:\n{supervised_examples}\nSCORE_HERE:\n{text}",
            max_supervised_examples=2,
            max_supervised_example_chars=400,
            trace_checkpoint_path=str(ckpt_path),
            truncation_policy="skip_overflow",
            max_context_tokens=2000,
            max_tokens=16,
            max_completion_tokens=256,
        ),
        predict_fn=mock_chat,
    )
    g_art = prompted_ctree_g_artifact()

    # Uncalibrated run writes checkpoint with f=None -> score 2.0
    uncal_scores = fam.score_roots_with_f(f=None, g=g_art, trees=train_recs[:1])
    assert uncal_scores == [2.0]

    # train_f summarizes ONLY the 2 quantile-selected trees into C-Tree root summaries
    f_art = fam.train_f(f_init=None, g=g_art, traces=train_recs, output_dir=tmp_path, iteration=1)
    assert "CTREE_SUMMARY" in f_art["supervised_examples"]
    assert f_art["train_f_token_usage"]["n_summarized_exemplars"] == 2

    # Calibrated run MUST NOT hit the uncalibrated checkpoint digest -> score 5.5!
    cal_scores = fam.score_roots_with_f(f=f_art, g=g_art, trees=train_recs[:1])
    assert cal_scores == [5.5]


def test_post_stratified_subgroup_contrast_eliminates_count_noise_and_small_domain_fallback() -> None:
    import math
    from treepo.dsl import post_stratified_subgroup_contrast, subgroup_contrast_srswor

    rng = np.random.default_rng(42)
    N = 200
    groups = np.zeros(N, dtype=int)
    groups[:50] = 1   # domain A (N_A = 50)
    groups[50:110] = 2  # domain B (N_B = 60)
    mask_a = groups == 1
    mask_b = groups == 2

    # Positive 1..7 outcome levels where un-normalized HT count noise is huge
    y_true = np.where(mask_a, 5.5, np.where(mask_b, 2.8, 4.0)) + rng.normal(0.0, 0.25, size=N)
    y_hat = y_true + 0.35 + rng.normal(0.0, 0.15, size=N)
    truth = float(np.mean(y_true[mask_a]) - np.mean(y_true[mask_b]))

    # 1. Small-domain fallback when 2 <= n_A < 4 under crossfit=True
    idx_small = np.array([0, 1, 2, 50, 51, 52, 53, 54, 120, 121], dtype=int)
    res_small = post_stratified_subgroup_contrast(
        y_hat, mask_a, mask_b, y_true[idx_small], idx_small, power_tune=True, crossfit=True
    )
    assert res_small.n_a == 3 and res_small.n_b == 5
    assert res_small.lambda_a == 0.0
    assert math.isfinite(res_small.estimate) and res_small.se > 0.0

    # 2. Monte Carlo precision check: post-stratified gold-only & LTFO PPI++ beat un-normalized HT
    ht_gold_errs = []
    ps_gold_errs = []
    ps_ppi_errs = []
    covered_t = 0
    n_draws = 120
    for r in range(n_draws):
        idx = rng.choice(N, size=50, replace=False)
        while np.sum(mask_a[idx]) < 2 or np.sum(mask_b[idx]) < 2:
            idx = rng.choice(N, size=50, replace=False)
        ht = subgroup_contrast_srswor(y_hat, mask_a, mask_b, y_true[idx], idx)
        ps = post_stratified_subgroup_contrast(
            y_hat, mask_a, mask_b, y_true[idx], idx, power_tune=True, crossfit=True, seed=r
        )
        ht_gold_errs.append((ht.gold_only_estimate - truth) ** 2)
        ps_gold_errs.append((ps.gold_only_estimate - truth) ** 2)
        ps_ppi_errs.append((ps.estimate - truth) ** 2)
        if ps.ci_t[0] <= truth <= ps.ci_t[1]:
            covered_t += 1

    assert math.sqrt(np.mean(ps_gold_errs)) < 0.25 * math.sqrt(np.mean(ht_gold_errs))
    assert np.mean(ps_ppi_errs) < np.mean(ps_gold_errs)
    assert 0.88 <= (covered_t / n_draws) <= 1.0


