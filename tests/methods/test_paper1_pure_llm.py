"""Comprehensive Paper 1 pure-LLM, DSPy local-law, and FNO regression test suite.

Covers QC Matrix Categories A, B, C (root-merge inclusion, _infer_law_kind,
resummary_ops, by_law_kind), D (fresh-subprocess import laziness), and Tier 2
FNO merge-mask / stage-2 snapshot-role fixes using stdlib ThreadingHTTPServer.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

import treepo
from treepo.methods._fno_config import NeuralOperatorFamilyConfig
from treepo.methods._fno_targets import _tree_node_targets
from treepo.methods.llm import (
    NO_MENTION_SENTINEL,
    chunk_and_average_no_merge_g_artifact,
    exact_additive_merge_g_artifact,
    prompted_ctree_g_artifact,
)
from treepo.tree import TreeNode, TreeRecord, _infer_law_kind, build_balanced_tree_record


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
