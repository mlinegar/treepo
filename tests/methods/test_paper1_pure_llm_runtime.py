"""End-to-end pure-LLM, mock OpenAI HTTP, DSPy local-law, and Figure 3 tests."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pytest

import treepo
from treepo.audit import cross_tree_disagreement_bound, sample_tree_call_audit
from treepo.dsl import (
    allocate_disagreement_strata,
    power_tuned_ppi_srswor,
    stratified_difference_estimate,
)
from treepo.llm import OpenAICompatibleChatClient
from treepo.methods.llm import (
    NO_MENTION_SENTINEL,
    chunk_and_average_no_merge_g_artifact,
    exact_additive_merge_g_artifact,
    prompted_ctree_g_artifact,
)
from treepo.tasks.manifesto.trees import make_manifesto_replication_trees, manifesto_tree_records
from treepo.tree import TreeNode, TreeRecord, _infer_law_kind, build_balanced_tree_record


class _MockOpenAIServer:
    """Thread-safe local OpenAI-compatible HTTP server for deterministic tests."""

    def __init__(self, responder) -> None:
        self.responder = responder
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
                    body = json.dumps({"data": [{"id": "mock-model"}]}).encode("utf-8")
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


def _ok_completion(content: str, *, prompt_tokens: int = 10, completion_tokens: int = 5) -> tuple[int, dict[str, Any]]:
    return (
        200,
        {
            "id": "chatcmpl-mock",
            "model": "mock-model",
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
                "prompt_tokens_details": {"cached_tokens": 2},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        },
    )


def _make_text_trees(n_docs: int, n_leaves: int, *, split: str = "test") -> list[TreeRecord]:
    out: list[TreeRecord] = []
    for i in range(n_docs):
        leaves = [
            TreeNode(
                node_id=f"leaf_{j}",
                unit_type="leaf",
                text=f"doc {i} chunk {j} policy content score={0.1 * ((i + j) % 9 + 1):.1f}",
                level=0,
                position=j,
                label=float(0.1 * ((i + j) % 9 + 1)),
            )
            for j in range(n_leaves)
        ]
        out.append(
            build_balanced_tree_record(
                tree_id=f"doc_{i}",
                doc_id=f"doc_{i}",
                leaves=leaves,
                root_label=float(0.1 * (i % 9 + 1)),
                metadata={"split": split, "doc_id": f"doc_{i}"},
            )
        )
    return out


def test_build_balanced_tree_record_and_infer_law_kind() -> None:
    for n_leaves in (1, 2, 3, 5, 8):
        leaves = [f"leaf text {i}" for i in range(n_leaves)]
        rec = build_balanced_tree_record(tree_id=f"t{n_leaves}", leaves=leaves, root_label=0.5)
        assert len(rec.nodes) == 2 * n_leaves - 1
        root = rec.root()
        assert root is not None
        if n_leaves == 1:
            assert _infer_law_kind(root, rec) == "leaf_preservation"
        else:
            assert _infer_law_kind(root, rec) == "merge_preservation"
        for node in rec.nodes:
            if not node.has_children():
                assert _infer_law_kind(node, rec) == "leaf_preservation"
            else:
                assert _infer_law_kind(node, rec) == "merge_preservation"

    # Manifesto trees with L >= 3 pass binary topology construction cleanly
    rep_trees = make_manifesto_replication_trees(leaf_unit_count=1)[:2]
    records = manifesto_tree_records(rep_trees, binary_topology=True)
    assert len(records) == len(rep_trees)
    for rep, rec in zip(rep_trees, records):
        assert len(rec.nodes) == 2 * len(rep.leaves) - 1


def test_openai_client_multiport_retry_extra_body_and_usage() -> None:
    attempts = {"count": 0}

    def responder_flaky(payload: dict[str, Any], _idx: int):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return 429, {"error": "rate_limited"}
        if attempts["count"] == 2:
            return 503, {"error": "busy"}
        return _ok_completion("0.65", prompt_tokens=17, completion_tokens=4)

    def responder_healthy(payload: dict[str, Any], _idx: int):
        return _ok_completion("0.75", prompt_tokens=23, completion_tokens=6)

    with _MockOpenAIServer(responder_flaky) as srv_flaky, _MockOpenAIServer(responder_healthy) as srv_b:
        # 1. Single-port bounded retry on transient 429 + 503 -> succeeds on attempt 3
        retry_client = OpenAICompatibleChatClient(
            api_base=srv_flaky.base_url,
            model="mock-model",
            default_extra_body={
                "seed": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            max_retries=3,
            retry_backoff_seconds=0.01,
        )
        r_retry = retry_client.complete_chat_result([{"role": "user", "content": "hello"}])
        assert r_retry.text == "0.65"
        assert r_retry.usage.input_tokens == 17
        assert r_retry.usage.output_tokens == 4
        assert r_retry.usage.cached_input_tokens == 2
        assert retry_client.usage_summary()["retries"] == 2

        # 2. Multi-port round-robin across two healthy endpoints + peak token tracking
        rr_client = OpenAICompatibleChatClient(
            api_bases=[srv_flaky.base_url, srv_b.base_url],
            model="mock-model",
            default_extra_body={
                "seed": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            max_retries=2,
            retry_backoff_seconds=0.01,
        )
        r1 = rr_client.complete_chat_result([{"role": "user", "content": "first"}])
        r2 = rr_client.complete_chat_result([{"role": "user", "content": "second"}])
        assert {r1.text, r2.text} == {"0.65", "0.75"}
        summary = rr_client.usage_summary()
        assert summary["calls"] == 2
        assert summary["peak_prompt_tokens"] == 23
        assert len(srv_flaky.chat_requests) >= 4 and len(srv_b.chat_requests) >= 1
        for req in (*srv_flaky.chat_requests, *srv_b.chat_requests):
            assert req["seed"] == 0
            assert req["chat_template_kwargs"] == {"enable_thinking": False}


def test_llm_sentinel_bypass_refusal_retry_and_overflow(tmp_path: Path) -> None:
    refusal_fired = {"done": False}
    merge_calls = {"count": 0}

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_text = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        sys_text = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        if "Return a single score" in user_text or "numeric score" in user_text.lower():
            return _ok_completion("0.42", prompt_tokens=12, completion_tokens=3)
        if "merging" in sys_text.lower() or "merge" in sys_text.lower() or "PART A" in user_text:
            merge_calls["count"] += 1
            if not refusal_fired["done"] and len(msgs) == 2:
                refusal_fired["done"] = True
                return _ok_completion(
                    "It appears you provided two previous AI analyses rather than the original manifesto; please paste the original text.",
                    prompt_tokens=20,
                    completion_tokens=15,
                )
            return _ok_completion("Merged analytical brief.", prompt_tokens=22, completion_tokens=8)
        if "ACTIVE_CHUNK" in user_text:
            return _ok_completion("Active policy stance on economy.", prompt_tokens=15, completion_tokens=6)
        return _ok_completion(NO_MENTION_SENTINEL, prompt_tokens=10, completion_tokens=3)

    # 1. Sentinel bypass: 4 leaves, only leaf_1 is active -> 0 merge HTTP calls!
    tree_sparse = build_balanced_tree_record(
        tree_id="sparse_doc",
        leaves=["empty 0", "ACTIVE_CHUNK policy", "empty 2", "empty 3"],
        root_label=0.42,
        metadata={"split": "test"},
    )
    with _MockOpenAIServer(responder) as srv:
        res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tree_sparse],
                "eval_data": [tree_sparse],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(no_mention_sentinel=NO_MENTION_SENTINEL),
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "no_mention_sentinel": NO_MENTION_SENTINEL,
                    "prompt_template": "Return a single score:\n{text}",
                    "output_dir": str(tmp_path / "sentinel"),
                },
                "axis": {"max_iterations": 0, "representation": "ctree_recursive", "leaf_count": 4},
            }
        )
        assert res.status == "success"
        assert merge_calls["count"] == 0
        assert float(res.scores[0]) == pytest.approx(0.42)

        # 2. Meta-refusal recovery on active-active merge
        tree_dense = build_balanced_tree_record(
            tree_id="dense_doc",
            leaves=["ACTIVE_CHUNK left", "ACTIVE_CHUNK right"],
            root_label=0.42,
            metadata={"split": "test"},
        )
        res_ref = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": [tree_dense],
                "eval_data": [tree_dense],
                "initial_artifacts": {
                    "g": prompted_ctree_g_artifact(),
                },
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "prompt_template": "Return a single score:\n{text}",
                    "output_dir": str(tmp_path / "refusal"),
                },
                "axis": {"max_iterations": 0, "representation": "ctree_recursive", "leaf_count": 2},
            }
        )
        assert res_ref.artifacts["llm_telemetry"]["meta_refusal_retries"] == 1
        assert float(res_ref.scores[0]) == pytest.approx(0.42)

        # 3. Context overflow fail-closed (0 HTTP calls for overflowed doc)
        before_calls = len(srv.chat_requests)
        big_tree = TreeRecord(
            tree_id="overflow_doc",
            text="word " * 5000,
            root_label=0.5,
            nodes=(TreeNode(node_id="root", unit_type="root", text="word " * 5000),),
            metadata={"split": "test"},
        )
        res_ov = treepo.fit(
            {
                "family": "llm",
                "g_mode": "identity",
                "train_data": [big_tree],
                "eval_data": [big_tree],
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_context_tokens": 500,
                    "truncation_policy": "skip_overflow",
                    "output_dir": str(tmp_path / "overflow"),
                },
                "axis": {"max_iterations": 0, "representation": "full_doc_direct", "leaf_count": 1},
            }
        )
        assert len(srv.chat_requests) == before_calls
        assert res_ov.artifacts["llm_telemetry"]["overflow_count"] == 1
        assert np.isnan(res_ov.scores[0])


def test_llm_concurrency_parity_checkpoint_and_exact_additive_merge(tmp_path: Path) -> None:
    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_text = str(msgs[-1].get("content", ""))
        time.sleep(0.002)
        if "n_right" in str(msgs[0].get("content", "")):
            return _ok_completion(json.dumps({"n_right": 3, "n_left": 1, "n_total_coded": 4}))
        if "SCORE_NOW" in user_text:
            val = 0.5 + 0.01 * (len(user_text) % 10)
            return _ok_completion(f"{val:.4f}", prompt_tokens=14, completion_tokens=4)
        return _ok_completion(f"sum({len(user_text)})", prompt_tokens=18, completion_tokens=5)

    trees = _make_text_trees(6, 5)
    with _MockOpenAIServer(responder) as srv:
        common_cfg = {
            "family": "llm",
            "g_mode": "fixed",
            "train_data": trees,
            "eval_data": trees,
            "initial_artifacts": {"g": prompted_ctree_g_artifact()},
            "axis": {"max_iterations": 0, "representation": "ctree_recursive", "leaf_count": 5},
        }
        seq_res = treepo.fit(
            {
                **common_cfg,
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 1,
                    "prompt_template": "SCORE_NOW:\n{text}",
                    "output_dir": str(tmp_path / "seq"),
                },
            }
        )
        ckpt_path = tmp_path / "conc_ckpt.jsonl"
        conc_res = treepo.fit(
            {
                **common_cfg,
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 6,
                    "trace_checkpoint_path": str(ckpt_path),
                    "prompt_template": "SCORE_NOW:\n{text}",
                    "output_dir": str(tmp_path / "conc"),
                },
            }
        )
        assert np.allclose(seq_res.scores, conc_res.scores)
        assert seq_res.artifacts["llm_telemetry"]["total_tokens"] == (
            conc_res.artifacts["llm_telemetry"]["total_tokens"]
        )

        # Resume from checkpoint makes 0 new HTTP requests!
        calls_before = len(srv.chat_requests)
        resumed = treepo.fit(
            {
                **common_cfg,
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 4,
                    "trace_checkpoint_path": str(ckpt_path),
                    "prompt_template": "SCORE_NOW:\n{text}",
                    "output_dir": str(tmp_path / "resumed"),
                },
            }
        )
        assert len(srv.chat_requests) == calls_before
        assert np.allclose(resumed.scores, conc_res.scores)

        # Exact additive (Delta, M) merge arm: 5 leaves * (3 - 1) / 4 -> +50.0 exactly
        exact_res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees[:2],
                "eval_data": trees[:2],
                "initial_artifacts": {"g": exact_additive_merge_g_artifact(scale=100.0)},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "output_dir": str(tmp_path / "exact_merge"),
                },
                "axis": {"max_iterations": 0, "representation": "ctree_recursive", "leaf_count": 5},
            }
        )
        assert np.allclose(exact_res.scores, [50.0, 50.0])

        # Chunk-and-average no-merge ablation
        avg_res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "train_data": trees[:2],
                "eval_data": trees[:2],
                "initial_artifacts": {"g": chunk_and_average_no_merge_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "prompt_template": "SCORE_NOW:\n{text}",
                    "output_dir": str(tmp_path / "chunk_avg"),
                },
                "axis": {"max_iterations": 0, "representation": "ctree_recursive", "leaf_count": 5},
            }
        )
        assert avg_res.status == "success"
        assert np.all(np.isfinite(avg_res.scores))


def test_figure3_end_to_end_workflow_with_predict_audit_and_dsl(tmp_path: Path) -> None:
    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_text = str(msgs[-1].get("content", ""))
        if "SCORE_DOC" in user_text:
            base = 0.2 + 0.05 * (sum(ord(ch) for ch in user_text) % 10)
            return _ok_completion(f"{base:.3f}", prompt_tokens=15, completion_tokens=4)
        # Retain trailing doc-identifying excerpt so leaf/merge states vary across docs & granularities
        snippet = user_text[-60:].replace("\n", " ")
        return _ok_completion(f"brief:{snippet}", prompt_tokens=20, completion_tokens=6)

    trees_4k = _make_text_trees(20, 4)
    trees_16k = _make_text_trees(20, 2)
    gold_all = np.array([float(t.root_label) for t in trees_4k])

    with _MockOpenAIServer(responder) as srv:
        fit_res = treepo.fit(
            {
                "family": "llm",
                "g_mode": "fixed",
                "f_mode": "frozen",
                "train_data": trees_4k[:4],
                "eval_data": trees_4k[:4],
                "initial_artifacts": {"g": prompted_ctree_g_artifact()},
                "backend_config": {
                    "api_base": srv.base_url,
                    "model": "mock-model",
                    "max_concurrency": 4,
                    "prompt_template": "SCORE_DOC:\n{text}",
                    "output_dir": str(tmp_path / "fig3_fit"),
                },
                "axis": {"max_iterations": 0, "representation": "ctree_recursive", "leaf_count": 4},
            }
        )

        preds_4k = treepo.predict(
            trees_4k,
            fit_res,
            output_dir=tmp_path / "fig3_4k",
            axis={"representation": "ctree_recursive", "leaf_count": 4},
        )
        preds_16k = treepo.predict(
            trees_16k,
            fit_res,
            output_dir=tmp_path / "fig3_16k",
            axis={"representation": "ctree_recursive", "leaf_count": 2},
        )
        assert preds_4k.scores.shape == (20,)
        assert preds_16k.scores.shape == (20,)

        diag = cross_tree_disagreement_bound(preds_4k.scores, preds_16k.scores, eps=0.05, n_boot=200)
        assert 0.0 <= diag.lower_bound <= 0.5

        call_audit = sample_tree_call_audit(preds_4k, n_calls=3, seed=0)
        assert call_audit.n_docs == 20
        assert call_audit.n_total_calls == 20 * 7
        assert call_audit.n_sampled_calls == 20 * 3
        assert call_audit.rho_min == pytest.approx(3.0 / 7.0)
        assert any(r["is_root"] for r in call_audit.rows)

        rng = np.random.default_rng(0)
        strata = allocate_disagreement_strata(
            np.abs(preds_4k.scores - preds_16k.scores), n_total=10, n_strata=2
        )
        strat_idx = strata.sample_indices(rng)
        gold_strat = gold_all[strat_idx]
        strat_res = stratified_difference_estimate(
            preds_4k.scores, strata.strata_all, gold_strat, strat_idx
        )
        # SRSWOR PPI++ uses an independent SRSWOR draw (never an unequal-prob stratified draw).
        srswor_idx = rng.choice(len(gold_all), size=10, replace=False)
        gold_srswor = gold_all[srswor_idx]
        ppi_res = power_tuned_ppi_srswor(
            preds_4k.scores, gold_srswor, srswor_idx, crossfit=True, n_folds=2, seed=0
        )
        assert math.isfinite(strat_res.estimate) and strat_res.se >= 0.0
        assert math.isfinite(ppi_res.estimate) and ppi_res.se >= 0.0


def test_dspy_local_law_frozen_f_gold_fraction_and_label_only_g(tmp_path: Path) -> None:
    from treepo.methods.dspy import build_dspy_family

    class _StubProgram:
        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.calls: list[dict[str, Any]] = []

        def __call__(self, **kwargs: Any):
            self.calls.append(dict(kwargs))
            if self.kind == "f":
                return "0.5"
            return {"state": f"summary:{str(kwargs.get('prompt', ''))[:24]}"}

        def save(self, path: str, save_program: bool = False) -> None:
            del save_program
            Path(path).write_text(json.dumps({"kind": self.kind}), encoding="utf-8")

    class _RecordingCompiler:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def compile(self, *, program, metric, trainset, valset, kind, **_kwargs):
            score = float(metric(trainset[0], {"state": "candidate-summary"})) if kind == "g" else 1.0
            self.calls.append(
                {
                    "kind": str(kind),
                    "trainset": list(trainset),
                    "valset": list(valset),
                    "score": score,
                }
            )
            return program

    def _loader(*, path: Path, **_kwargs):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return _StubProgram(str(payload["kind"]))

    # Label-only trees (no target_summary / reference_state strings anywhere!)
    trees = _make_text_trees(3, 4, split="train")
    allowed = {f"doc_0::leaf_0", f"doc_0::root", f"doc_1::leaf_1"}

    compiler = _RecordingCompiler()
    res = treepo.fit(
        {
            "family": "dspy",
            "g_mode": "learned",
            "f_mode": "frozen",
            "local_law_weight": 1.0,
            "train_data": trees,
            "eval_data": trees[:1],
            "backend_config": {
                "optimizer": "bootstrap",
                "validation_fraction": 0.0,
                "allow_identity_g_targets": False,
                "require_g_reference_state": False,
                "supervised_node_units": tuple(sorted(allowed)),
                "f_program": _StubProgram("f"),
                "g_program": _StubProgram("g"),
                "compiler": compiler,
                "program_loader": _loader,
                "audit_laws": False,
                "output_dir": str(tmp_path / "dspy_frozen_f"),
            },
            "axis": {"max_iterations": 2, "representation": "ctree_recursive", "leaf_count": 4},
        }
    )
    assert res.status == "success"
    # f_mode="frozen" skips train_f (only g is compiled!)
    assert [c["kind"] for c in compiler.calls] == ["g"]
    g_trainset = compiler.calls[0]["trainset"]
    # Strictly only the allowed nodes appear in g_trainset (zero gold_fraction leak)
    assert len(g_trainset) == len(allowed)
    for row in g_trainset:
        assert str(getattr(row, "g_target_source", "")) == "label_only_metric"

    results_json = json.loads(Path(res.artifacts["results_json"]).read_text(encoding="utf-8"))
    assert results_json["cost"]["label_cost"]["n_leaf_rows"] >= 1
    assert results_json["cost"]["label_cost"]["n_merge_rows"] >= 1


def test_llm_shared_six_dim_per_target_section_with_partial_targets(tmp_path: Path) -> None:
    dims = ("economic", "social", "immigration", "eu", "environment", "decentralization")
    headers = tuple(d.upper() for d in dims)
    section_map = dict(zip(dims, headers))
    tree_calls = {"g": 0, "f": 0}

    def responder(payload: dict[str, Any], _idx: int):
        msgs = payload.get("messages") or []
        user_text = str(msgs[-1].get("content", ""))
        if "SCORE_DIM" in user_text:
            tree_calls["f"] += 1
            return _ok_completion("4.5", prompt_tokens=8, completion_tokens=2)
        tree_calls["g"] += 1
        summary = "\n".join(f"{h}: clear stance on {h.lower()}" for h in headers)
        return _ok_completion(summary, prompt_tokens=20, completion_tokens=18)

    trees = []
    for i in range(2):
        # Partial targets: omit immigration & eu on doc 1
        target_map: dict[str, float | None] = {d: 4.0 + 0.1 * j for j, d in enumerate(dims)}
        if i == 1:
            target_map["immigration"] = None
            target_map["eu"] = None
        trees.append(
            build_balanced_tree_record(
                tree_id=f"benoit_{i}",
                leaves=[f"doc {i} part 0", f"doc {i} part 1"],
                metadata={"split": "test", "target_vector": target_map},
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
                    "output_dir": str(tmp_path / "shared_6dim"),
                },
                "axis": {"max_iterations": 0, "representation": "ctree_recursive", "leaf_count": 2},
            }
        )
        assert res.status == "success"
        # 2 docs * (2 leaves + 1 merge) = 6 g calls total (ONE shared tree per doc!),
        # plus 2 docs * 6 per-section f calls = 12 f calls.
        assert tree_calls["g"] == 6
        assert tree_calls["f"] == 12
        assert len(res.scores) == 2
        assert all(isinstance(row, dict) and set(row) == set(dims) for row in res.scores)

