"""Provider-neutral pure-LLM family for :mod:`treepo.methods`.

Executes identity (``g(X)=X``) and fixed pure-LLM C-Tree operators
(``prompted_ctree_g``, ``exact_additive_merge_g``, explicit
``chunk_and_average_no_merge`` ablation) over :mod:`treepo.methods._llm_tree`
with role-explicit prompts, lossless sentinel merge bypass, runtime
meta-refusal recovery, explicit truncation/overflow checks, single-pool
concurrent DAG execution, and real ``TokenUsage`` accounting.
"""

from __future__ import annotations

import inspect
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from treepo.llm.json_records import TokenUsage
from treepo.llm.openai_compatible import (
    ChatCompletionResult,
    ChatMessage,
    render_chat_payload,
)
from treepo.local_law import LawKind, LocalLawAuditRow
from treepo.methods._family_config import coerce_family_config
from treepo.methods._llm_tree import (
    FIXED_OPERATOR_CHUNK_AND_AVERAGE,
    FIXED_OPERATOR_EXACT_ADDITIVE_MERGE,
    FIXED_OPERATOR_PROMPTED_CTREE,
    META_REFUSAL_RE,
    NO_MENTION_SENTINEL,
    CallExecutionOutcome,
    NodeCallTrace,
    RolePromptPolicy,
    TreeExecutionTrace,
    _plan_tree_execution,
    aggregate_llm_telemetry,
    build_call_audit_records,
    chunk_and_average_no_merge_g_artifact,
    combine_delta_mass,
    count_tokens,
    exact_additive_merge_g_artifact,
    execute_llm_trees,
    extract_section,
    fixed_llm_operator_name,
    has_any_section_header,
    invoke_chat_with_refusal_guard,
    is_context_overflow_exception,
    is_no_mention,
    normalize_truncation_policy,
    parse_delta_mass_json,
    prepare_bounded_text,
    prompted_ctree_g_artifact,
    readout_delta_mass_rile,
    summary_length_stats,
    tree_config_digest,
)
from treepo.state import state_to_dict

PredictFn = Callable[..., Any]


@dataclass(frozen=True)
class PromptedLLMFamilyConfig:
    model: str = "llm"
    api_base: str | None = None
    api_key: str = "EMPTY"
    timeout_seconds: float = 120.0
    verify_model: bool = True
    system_prompt: str = "You estimate the tree root statistic from the supplied document."
    prompt_template: str = "Return only one numeric score for this document.\n\n{text}\n\nScore:"
    temperature: float = 0.0
    max_tokens: int = 16
    max_prompt_chars: int = 4000
    score_regex: str = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    default_prediction: Any = None
    min_score: float | None = None
    max_score: float | None = None
    # Proxy-law auditing is on by default. Model-backed C1 leaf-readout and
    # realized C3 composed-vs-direct checks cost one model call per row. Set
    # audit_laws=False to omit them.
    audit_laws: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Serving & concurrency options (append-only for positional compatibility)
    api_bases: tuple[str, ...] = ()
    default_extra_body: Mapping[str, Any] = field(default_factory=dict)
    max_retries: int = 3
    retry_backoff_seconds: float = 0.5
    max_concurrency: int = 1
    max_in_flight_docs: int = 16
    # Pure-LLM C-Tree execution controls
    recompression_rounds: int = 0
    no_mention_sentinel: str | None = None
    meta_refusal_pattern: str | None = None
    enable_meta_refusal_guard: bool = True
    max_refusal_retries: int = 2
    truncation_policy: str | None = None
    max_context_tokens: int | None = None
    max_completion_tokens: int | None = None
    prompt_overhead_tokens: int = 256
    max_input_chars: int | None = None
    # Joint named-vector & shared-tree readout schema
    target_names: tuple[str, ...] = ()
    target_oracle_ids: tuple[str, ...] = ()
    target_dim: int | None = None
    target_key: str | None = None
    target_vector_key: str | None = None
    node_target_key: str | None = None
    node_target_exclusive: bool = False
    target_min: float | None = None
    target_max: float | None = None
    root_target_partial: bool = False
    node_target_partial: bool = False
    f_readout_mode: str = "joint_json"
    section_headers: tuple[str, ...] = ()
    section_target_map: Mapping[str, str] = field(default_factory=dict)
    per_target_system_prompts: Mapping[str, str] = field(default_factory=dict)
    per_target_prompt_templates: Mapping[str, str] = field(default_factory=dict)
    role_prompt_policy: Mapping[str, Any] | RolePromptPolicy | None = None
    trace_checkpoint_path: str | None = None
    compress_traces: bool = False
    # Lightweight zero-DSPy small-data exemplar calibration defaults
    max_supervised_examples: int | None = 8
    max_supervised_example_chars: int | None = 1600
    summarize_supervised_examples: bool = True
    # Objective / local-law weights (configured by configure_objective)
    root_weight: float = 1.0
    leaf_weight: float = 1.0
    merge_weight: float = 1.0
    recompression_weight: float | None = None
    gamma_depth: float = 1.0
    supervised_node_units: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.api_bases:
            object.__setattr__(self, "api_bases", tuple(str(b) for b in self.api_bases if str(b)))
        if self.target_names:
            object.__setattr__(self, "target_names", tuple(str(n).strip() for n in self.target_names))
        if self.target_oracle_ids:
            object.__setattr__(
                self,
                "target_oracle_ids",
                tuple(str(o).strip() for o in self.target_oracle_ids),
            )
        if self.section_headers:
            object.__setattr__(
                self,
                "section_headers",
                tuple(str(h).strip() for h in self.section_headers if str(h).strip()),
            )
        if self.supervised_node_units is not None:
            object.__setattr__(
                self,
                "supervised_node_units",
                tuple(str(u) for u in self.supervised_node_units),
            )
        readout_mode = str(self.f_readout_mode or "joint_json").strip().lower()
        if readout_mode not in {"joint_json", "per_target_section"}:
            raise ValueError(
                "f_readout_mode must be 'joint_json' or 'per_target_section', "
                f"got {self.f_readout_mode!r}"
            )
        object.__setattr__(self, "f_readout_mode", readout_mode)
        if self.truncation_policy is not None:
            object.__setattr__(
                self,
                "truncation_policy",
                normalize_truncation_policy(self.truncation_policy),
            )


class PromptedLLMFamily:
    """Pure-LLM family runtime for identity and fixed C-Tree execution.

    Supports all non-learned pure-LLM arms: full-doc direct, explicit-prefix
    truncated direct, flat summarize-then-score, explicit chunk-and-average
    no-merge ablation, leaf-score + exact additive merge, zero-shot C-Tree
    (per-dim), and shared multi-dimension C-Trees (``K > 1``,
    ``root_target_partial=True``, ``f_readout_mode='per_target_section'``).
    """

    name = "llm"

    def __init__(
        self,
        config: PromptedLLMFamilyConfig | None = None,
        *,
        predict_fn: PredictFn | None = None,
        chat_client: Any = None,
        token_count_fn: Callable[[str], int] | None = None,
    ) -> None:
        self.config = config or PromptedLLMFamilyConfig()
        self.predict_fn = predict_fn
        self._chat_client = chat_client
        self._token_count_fn = token_count_fn
        self._last_f: Mapping[str, Any] | None = None
        self._last_g: Mapping[str, Any] | None = None
        self._objective: Any | None = None
        self._last_eval_traces: list[TreeExecutionTrace] = []
        self._last_eval_tree_ids: tuple[str, ...] = ()
        self._last_eval_call_audit_records: list[dict[str, Any]] = []
        self._last_eval_telemetry: dict[str, Any] = {}

    def configure_objective(self, objective: Any | None) -> None:
        """Adopt a resolved ``ObjectiveSpec`` for local-law weighting & auditing."""

        self._objective = objective
        if objective is None:
            return
        local_weight = float(getattr(objective, "local_law_weight", 0.0) or 0.0)
        gamma = float(getattr(objective, "gamma_depth", 1.0))
        if local_weight > 0.0:
            components = dict(getattr(objective, "local_law_component_weights", {}) or {})
            self.config = replace(
                self.config,
                root_weight=float(getattr(objective, "root_share", 1.0)),
                leaf_weight=float(components.get("leaf_preservation", 0.0)),
                merge_weight=float(components.get("merge_preservation", 0.0)),
                recompression_weight=float(components.get("on_range_idempotence", 0.0)),
                gamma_depth=gamma,
            )
        else:
            self.config = replace(self.config, gamma_depth=gamma)

    def initial_frozen_f_artifact(self, *, output_dir: Path | None = None) -> Mapping[str, Any]:
        """Materialize a stable frozen ``f`` artifact when ``f_mode='frozen'``."""

        del output_dir
        artifact = self._artifact(kind="f", iteration=0, traces=())
        frozen = dict(artifact)
        frozen["f_mode"] = "frozen"
        self._last_f = frozen
        return frozen

    def train_f(
        self,
        *,
        f_init: Any,
        g: Any,
        traces: Sequence[Any],
        output_dir: Path,
        iteration: int,
    ) -> Mapping[str, Any]:
        del f_init, output_dir
        selected = _select_quantile_traces(
            traces, max_examples=self.config.max_supervised_examples
        )
        exemplar_traces: Sequence[Any] = selected
        train_f_usage: dict[str, int] | None = None
        if (
            selected
            and bool(self.config.summarize_supervised_examples)
            and fixed_llm_operator_name(g) == FIXED_OPERATOR_PROMPTED_CTREE
            and (self._chat_client is not None or self.predict_fn is not None)
        ):
            exec_traces = self._execute_eval_trees(
                selected, f=None, g=g, skip_readout=True
            )
            summarized: list[Any] = []
            ptok = 0
            ctok = 0
            ttok = 0
            for orig, ex in zip(selected, exec_traces):
                ptok += int(ex.doc_prompt_tokens)
                ctok += int(ex.doc_completion_tokens)
                ttok += int(ex.doc_total_tokens)
                root_sum = str(ex.root_summary or "").strip()
                if root_sum:
                    summarized.append(
                        _SummarizedExemplarView(orig, summary_text=root_sum)
                    )
                else:
                    summarized.append(orig)
            exemplar_traces = summarized
            train_f_usage = {
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "total_tokens": ttok,
                "n_summarized_exemplars": len(exec_traces),
            }
        artifact = dict(
            self._artifact(
                kind="f",
                iteration=iteration,
                traces=exemplar_traces,
                g=g,
                n_train_total=len(list(traces or ())),
            )
        )
        if train_f_usage is not None:
            artifact["train_f_token_usage"] = train_f_usage
        self._last_f = artifact
        return artifact

    def train_g(
        self,
        *,
        g_init: Any,
        f: Any,
        traces: Sequence[Any],
        output_dir: Path,
        iteration: int,
    ) -> Any:
        del g_init, f, output_dir
        artifact = self._artifact(kind="g", iteration=iteration, traces=traces)
        self._last_g = artifact
        from treepo.methods.runtime import GTrainOutcome

        return GTrainOutcome(
            artifact=artifact,
            update_performed=False,
            reason="prompted_llm_artifact_only_no_g_program_update",
        )

    def last_eval_traces(self) -> list[dict[str, Any]]:
        return [trace.to_dict() for trace in self._last_eval_traces]

    def last_eval_call_audit_records(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self._last_eval_call_audit_records]

    def last_eval_telemetry(self) -> dict[str, Any]:
        return dict(self._last_eval_telemetry)

    def _effective_truncation_policy(self) -> str:
        if self.config.truncation_policy is not None:
            return normalize_truncation_policy(self.config.truncation_policy)
        if self.config.max_context_tokens is not None or self.config.max_input_chars is not None:
            return "error"
        return "explicit_prefix"

    def _effective_max_completion_tokens(self) -> int:
        if self.config.max_completion_tokens is not None:
            return int(self.config.max_completion_tokens)
        return int(self.config.max_tokens)

    def _invoke_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> ChatCompletionResult:
        temp = self.config.temperature if temperature is None else float(temperature)
        mtok = self._effective_max_completion_tokens() if max_tokens is None else int(max_tokens)

        if self._chat_client is not None and hasattr(self._chat_client, "complete_chat_result"):
            return self._chat_client.complete_chat_result(
                messages,
                temperature=temp,
                max_tokens=mtok,
                extra_body=extra_body,
            )

        if self._chat_client is not None and hasattr(self._chat_client, "complete_chat"):
            started = time.perf_counter()
            text = self._chat_client.complete_chat(
                messages,
                temperature=temp,
                max_tokens=mtok,
                extra_body=extra_body,
            )
            return ChatCompletionResult(
                text=str(text or ""),
                usage=TokenUsage(),
                model=str(self.config.model),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        if self.predict_fn is None:
            return ChatCompletionResult(
                text="" if self.config.default_prediction is None else str(self.config.default_prediction),
                usage=TokenUsage(),
                model=str(self.config.model),
            )

        started = time.perf_counter()
        user_prompt = ""
        for msg in reversed(messages):
            if str(msg.get("role", "")) == "user":
                user_prompt = str(msg.get("content", ""))
                break
        available = {
            "prompt": user_prompt,
            "tree": _TextOnlyTree(user_prompt),
            "messages": [dict(m) for m in messages],
            "config": self.config,
        }
        kwargs = _select_kwargs(self.predict_fn, available)
        raw = self.predict_fn(**kwargs)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if isinstance(raw, ChatCompletionResult):
            return raw
        return ChatCompletionResult(
            text=str(raw if raw is not None else ""),
            usage=TokenUsage(),
            model=str(self.config.model),
            latency_ms=latency_ms,
        )

    def _on_refusal_retry(self, count: int) -> None:
        if self._chat_client is not None and hasattr(self._chat_client, "record_meta_refusal_retry"):
            self._chat_client.record_meta_refusal_retry(count)

    def _uses_tree_execution_engine(self, g: Any) -> bool:
        op = fixed_llm_operator_name(g)
        if op is not None:
            return True
        if self._chat_client is not None:
            return True
        if self.config.max_context_tokens is not None or self.config.max_input_chars is not None:
            return True
        if self.config.truncation_policy is not None:
            return True
        if int(self.config.max_concurrency) > 1:
            return True
        if int(self.config.recompression_rounds) > 0:
            return True
        if self.config.trace_checkpoint_path is not None:
            return True
        if self.config.target_names:
            return True
        return False

    def score_roots_with_f(
        self,
        *,
        f: Any,
        g: Any,
        trees: Sequence[Any],
    ) -> list[Any | None]:
        tree_list = list(trees or ())
        if not tree_list:
            self._last_eval_traces = []
            self._last_eval_tree_ids = ()
            self._last_eval_call_audit_records = []
            self._last_eval_telemetry = {}
            return []

        if self._uses_tree_execution_engine(g):
            traces = self._execute_eval_trees(tree_list, f=f, g=g)
            self._record_eval_traces(traces, tree_list, g=g)
            return [trace.prediction for trace in traces]

        # Minimal legacy path (no chat client, no fixed operator, no overflow/concurrency config)
        out: list[Any | None] = []
        for tree in tree_list:
            prompt = self.render_prompt(tree, f=f, g=g)
            if self.predict_fn is None:
                raw = self.config.default_prediction
            else:
                raw = self._call_predict_fn(prompt=prompt, tree=tree, f=f, g=g)
            out.append(self._parse_prediction(raw))
        return out

    def _record_eval_traces(
        self,
        traces: Sequence[TreeExecutionTrace],
        trees: Sequence[Any],
        *,
        g: Any = None,
    ) -> None:
        _, count_method = count_tokens("x", self._token_count_fn)
        sentinel = self._resolve_sentinel(g)
        policy = self._resolve_role_prompt_policy(g)
        section_headers = tuple(policy.section_headers or self.config.section_headers or ())
        self._last_eval_traces = list(traces)
        self._last_eval_tree_ids = tuple(trace.tree_id for trace in traces)
        self._last_eval_call_audit_records = build_call_audit_records(traces, trees)
        self._last_eval_telemetry = aggregate_llm_telemetry(
            traces,
            count_method=count_method,
            no_mention_sentinel=sentinel,
            section_headers=section_headers,
        )

    def _resolve_role_prompt_policy(self, g: Any) -> RolePromptPolicy:
        raw_policy = None
        if isinstance(g, Mapping) and g.get("role_prompt_policy") is not None:
            raw_policy = g.get("role_prompt_policy")
        elif self.config.role_prompt_policy is not None:
            raw_policy = self.config.role_prompt_policy
        policy = RolePromptPolicy.from_value(raw_policy)
        if self.config.section_headers and not policy.section_headers:
            policy = replace(policy, section_headers=tuple(self.config.section_headers))
        if self.config.section_target_map and not policy.section_target_map:
            policy = replace(policy, section_target_map=dict(self.config.section_target_map))
        return policy

    def _resolve_sentinel(self, g: Any) -> str | None:
        if isinstance(g, Mapping) and g.get("no_mention_sentinel") is not None:
            return str(g.get("no_mention_sentinel"))
        return self.config.no_mention_sentinel

    def _resolve_recompression_rounds(self, g: Any) -> int:
        if isinstance(g, Mapping) and g.get("recompression_rounds") is not None:
            return max(0, int(g.get("recompression_rounds") or 0))
        return max(0, int(self.config.recompression_rounds or 0))

    def _execute_eval_trees(
        self,
        trees: Sequence[Any],
        *,
        f: Any,
        g: Any,
        skip_readout: bool = False,
    ) -> list[TreeExecutionTrace]:
        op = fixed_llm_operator_name(g)
        if op == FIXED_OPERATOR_CHUNK_AND_AVERAGE:
            return self._execute_chunk_and_average(trees, f=f, g=g)
        if op == FIXED_OPERATOR_EXACT_ADDITIVE_MERGE:
            return self._execute_exact_additive_merge(trees, f=f, g=g)

        policy = self._resolve_role_prompt_policy(g)
        sentinel = self._resolve_sentinel(g)
        recomp_rounds = self._resolve_recompression_rounds(g)
        is_identity = _is_identity_g(g) or op is None
        trunc_policy = self._effective_truncation_policy()
        max_ctx = self.config.max_context_tokens
        max_comp = self._effective_max_completion_tokens()
        overhead = int(self.config.prompt_overhead_tokens)
        max_in_chars = self.config.max_input_chars
        section_headers = tuple(policy.section_headers or self.config.section_headers or ())
        cfg_digest = tree_config_digest(
            {
                "family": self.name,
                "model": self.config.model,
                "operator": op or "identity",
                "recompression_rounds": recomp_rounds,
                "sentinel": sentinel,
                "target_names": list(self.config.target_names),
                "target_oracle_ids": list(self.config.target_oracle_ids),
                "f_readout_mode": self.config.f_readout_mode,
                "section_headers": list(section_headers),
                "section_target_map": dict(policy.section_target_map or self.config.section_target_map or {}),
                "system_prompt": str(self.config.system_prompt),
                "prompt_template": str(self.config.prompt_template),
                "per_target_system_prompts": dict(self.config.per_target_system_prompts or {}),
                "per_target_prompt_templates": dict(self.config.per_target_prompt_templates or {}),
                "f_supervised_examples": _artifact_examples(f),
                "f_per_target_examples": _artifact_per_target_examples(f),
                "g_supervised_examples": _artifact_examples(g),
                "role_prompt_policy": asdict(policy),
                "temperature": float(self.config.temperature),
                "max_tokens": int(self.config.max_tokens),
                "max_completion_tokens": max_comp,
                "default_extra_body": dict(self.config.default_extra_body or {}),
                "truncation_policy": trunc_policy,
                "max_context_tokens": max_ctx,
                "prompt_overhead_tokens": overhead,
                "max_input_chars": max_in_chars,
                "root_target_partial": bool(self.config.root_target_partial),
                "min_score": self.config.min_score,
                "max_score": self.config.max_score,
                "target_min": self.config.target_min,
                "target_max": self.config.target_max,
                "score_regex": str(self.config.score_regex),
                "enable_meta_refusal_guard": bool(self.config.enable_meta_refusal_guard),
                "meta_refusal_pattern": self.config.meta_refusal_pattern,
                "max_refusal_retries": int(self.config.max_refusal_retries),
            }
        )

        def preflight_doc(
            _idx: int,
            _tree: Any,
            plan: list[Any],
        ) -> tuple[list[Any], bool, int, bool]:
            # Check raw leaf inputs before making any HTTP calls.
            updated = list(plan)
            any_truncated = False
            dropped_total = 0
            for pos, node in enumerate(updated):
                if node.call_kind != "leaf":
                    continue
                prepared, trunc, dropped, overflow = prepare_bounded_text(
                    node.text,
                    truncation_policy=trunc_policy,
                    max_context_tokens=max_ctx,
                    max_completion_tokens=max_comp,
                    prompt_overhead_tokens=overhead,
                    max_input_chars=max_in_chars,
                    token_count_fn=self._token_count_fn,
                )
                if overflow:
                    return updated, any_truncated, dropped_total, True
                if trunc:
                    any_truncated = True
                    dropped_total += dropped
                    updated[pos] = replace(node, text=prepared)
            return updated, any_truncated, dropped_total, False

        def leaf_fn(_idx: int, node: Any, _tree: Any) -> CallExecutionOutcome:
            if is_identity:
                return CallExecutionOutcome(text=str(node.text or ""), bypass="identity")
            if node.total_chunks == 1 and node.is_root:
                messages = policy.render_flat_summary_messages(node.text, sentinel=sentinel)
            else:
                messages = policy.render_leaf_messages(
                    node.text,
                    chunk_index=node.chunk_index,
                    total_chunks=node.total_chunks,
                    sentinel=sentinel,
                )
            try:
                return invoke_chat_with_refusal_guard(
                    messages,
                    chat_call=lambda msgs: self._invoke_chat(msgs, max_tokens=max_comp),
                    refusal_pattern=self.config.meta_refusal_pattern,
                    enable_refusal_guard=bool(self.config.enable_meta_refusal_guard),
                    max_refusal_retries=int(self.config.max_refusal_retries),
                    correction_prompt=policy.refusal_correction_prompt,
                    on_refusal_retry=self._on_refusal_retry,
                )
            except Exception as exc:
                if trunc_policy == "skip_overflow" and is_context_overflow_exception(exc):
                    return CallExecutionOutcome(
                        text="",
                        status="context_overflow",
                        error=str(exc),
                    )
                raise

        def merge_fn(_idx: int, _node: Any, left: str, right: str, _tree: Any) -> CallExecutionOutcome:
            if is_identity:
                parts = [p for p in (left, right) if str(p or "").strip()]
                return CallExecutionOutcome(text="\n".join(parts), bypass="identity_concat")
            if not left.strip() or not right.strip():
                if trunc_policy == "skip_overflow":
                    return CallExecutionOutcome(
                        text="",
                        status="context_overflow",
                        error="child_context_overflow_or_empty_state",
                    )
            messages = policy.render_merge_messages(left, right, sentinel=sentinel)
            try:
                return invoke_chat_with_refusal_guard(
                    messages,
                    chat_call=lambda msgs: self._invoke_chat(msgs, max_tokens=max_comp),
                    refusal_pattern=self.config.meta_refusal_pattern,
                    enable_refusal_guard=bool(self.config.enable_meta_refusal_guard),
                    max_refusal_retries=int(self.config.max_refusal_retries),
                    correction_prompt=policy.refusal_correction_prompt,
                    on_refusal_retry=self._on_refusal_retry,
                )
            except Exception as exc:
                if trunc_policy == "skip_overflow" and is_context_overflow_exception(exc):
                    return CallExecutionOutcome(
                        text="",
                        status="context_overflow",
                        error=str(exc),
                    )
                raise

        def recompress_fn(
            _idx: int,
            _node: Any,
            summary: str,
            _round_idx: int,
            _tree: Any,
        ) -> CallExecutionOutcome:
            if not summary.strip() and trunc_policy == "skip_overflow":
                return CallExecutionOutcome(
                    text="",
                    status="context_overflow",
                    error="child_context_overflow_or_empty_state",
                )
            messages = policy.render_recompress_messages(summary, sentinel=sentinel)
            try:
                return invoke_chat_with_refusal_guard(
                    messages,
                    chat_call=lambda msgs: self._invoke_chat(msgs, max_tokens=max_comp),
                    refusal_pattern=self.config.meta_refusal_pattern,
                    enable_refusal_guard=bool(self.config.enable_meta_refusal_guard),
                    max_refusal_retries=int(self.config.max_refusal_retries),
                    correction_prompt=policy.refusal_correction_prompt,
                    on_refusal_retry=self._on_refusal_retry,
                )
            except Exception as exc:
                if trunc_policy == "skip_overflow" and is_context_overflow_exception(exc):
                    return CallExecutionOutcome(
                        text="",
                        status="context_overflow",
                        error=str(exc),
                    )
                raise

        def readout_fn(
            _idx: int,
            tree: Any,
            root_state: str,
            _nodes: Sequence[NodeCallTrace],
        ) -> tuple[Any, list[dict[str, Any]], str, str | None]:
            if any(n.status == "context_overflow" for n in _nodes):
                err = next((n.error for n in _nodes if n.error), "context_window_exceeded")
                return None, [], "context_overflow", err
            if skip_readout:
                return None, [], "ok", None
            return self._score_state_with_f(
                root_state,
                tree=tree,
                f=f,
                g=g,
                policy=policy,
                sentinel=sentinel,
            )

        return execute_llm_trees(
            trees,
            leaf_fn=leaf_fn,
            merge_fn=merge_fn,
            recompress_fn=recompress_fn if recomp_rounds > 0 else None,
            readout_fn=readout_fn,
            max_concurrency=int(self.config.max_concurrency),
            max_in_flight_docs=int(self.config.max_in_flight_docs),
            recompression_rounds=recomp_rounds,
            no_mention_sentinel=sentinel if not is_identity else None,
            section_headers=section_headers,
            token_count_fn=self._token_count_fn,
            trace_checkpoint_path=None if skip_readout else self.config.trace_checkpoint_path,
            config_digest=cfg_digest,
            preflight_doc_fn=preflight_doc,
        )

    def _execute_exact_additive_merge(
        self,
        trees: Sequence[Any],
        *,
        f: Any,
        g: Mapping[str, Any],
    ) -> list[TreeExecutionTrace]:
        """Leaf LLM count extraction + deterministic exact (Delta, M) merge (zero C3 error)."""

        del f
        leaf_sys = str(
            g.get("leaf_system_prompt")
            or 'Return ONLY valid JSON with keys: {"n_right": int, "n_left": int, "n_total_coded": int}.'
        )
        leaf_tmpl = str(
            g.get("leaf_user_template")
            or "Excerpt {chunk_number} of {total_chunks}.\n\n{text}"
        )
        scale = float(g.get("scale", 100.0))
        max_comp = self._effective_max_completion_tokens()
        trunc_policy = self._effective_truncation_policy()
        max_ctx = self.config.max_context_tokens
        overhead = int(self.config.prompt_overhead_tokens)
        max_in_chars = self.config.max_input_chars
        cfg_digest = tree_config_digest(
            {
                "family": self.name,
                "model": self.config.model,
                "operator": FIXED_OPERATOR_EXACT_ADDITIVE_MERGE,
                "scale": scale,
                "leaf_system_prompt": leaf_sys,
                "leaf_user_template": leaf_tmpl,
                "temperature": float(self.config.temperature),
                "max_completion_tokens": max_comp,
                "default_extra_body": dict(self.config.default_extra_body or {}),
                "truncation_policy": trunc_policy,
                "max_context_tokens": max_ctx,
                "prompt_overhead_tokens": overhead,
                "max_input_chars": max_in_chars,
                "target_names": list(self.config.target_names),
                "min_score": self.config.min_score,
                "max_score": self.config.max_score,
            }
        )

        def preflight_doc(
            _idx: int,
            _tree: Any,
            plan: list[Any],
        ) -> tuple[list[Any], bool, int, bool]:
            updated = list(plan)
            any_truncated = False
            dropped_total = 0
            for pos, node in enumerate(updated):
                if node.call_kind != "leaf":
                    continue
                prepared, trunc, dropped, overflow = prepare_bounded_text(
                    node.text,
                    truncation_policy=trunc_policy,
                    max_context_tokens=max_ctx,
                    max_completion_tokens=max_comp,
                    prompt_overhead_tokens=overhead,
                    max_input_chars=max_in_chars,
                    token_count_fn=self._token_count_fn,
                )
                if overflow:
                    return updated, any_truncated, dropped_total, True
                if trunc:
                    any_truncated = True
                    dropped_total += dropped
                    updated[pos] = replace(node, text=prepared)
            return updated, any_truncated, dropped_total, False

        def leaf_fn(_idx: int, node: Any, _tree: Any) -> CallExecutionOutcome:
            messages = [
                {"role": "system", "content": leaf_sys},
                {
                    "role": "user",
                    "content": leaf_tmpl.format(
                        chunk_index=node.chunk_index,
                        chunk_number=node.chunk_index + 1,
                        total_chunks=node.total_chunks,
                        text=node.text,
                    ),
                },
            ]
            try:
                res = self._invoke_chat(messages, max_tokens=max_comp)
            except Exception as exc:
                if trunc_policy == "skip_overflow" and is_context_overflow_exception(exc):
                    return CallExecutionOutcome(
                        text="",
                        status="context_overflow",
                        error=str(exc),
                    )
                raise
            parsed = parse_delta_mass_json(res.text)
            if parsed is None:
                return CallExecutionOutcome(
                    text="",
                    usage=res.usage,
                    latency_ms=res.latency_ms,
                    status="parse_error",
                    error=f"unparseable_delta_mass_json: {res.text[:120]!r}",
                )
            mass = float(parsed["mass"])
            delta = float(parsed["delta"])
            canonical = json.dumps(
                {
                    "delta": delta,
                    "mass": mass,
                    "n_right": float(parsed["n_right"]),
                    "n_left": float(parsed["n_left"]),
                    "rile": (scale * delta / mass) if mass > 0.0 else 0.0,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            return CallExecutionOutcome(
                text=canonical,
                usage=res.usage,
                latency_ms=res.latency_ms,
                status="ok",
            )

        def merge_fn(_idx: int, _node: Any, left: str, right: str, _tree: Any) -> CallExecutionOutcome:
            merged = combine_delta_mass(left, right, scale=scale)
            return CallExecutionOutcome(
                text=merged,
                usage=TokenUsage(),
                bypass="exact_additive_merge",
                status="ok" if merged else "parse_error",
                error=None if merged else "empty_additive_merge_state",
            )

        def readout_fn(
            _idx: int,
            _tree: Any,
            root_state: str,
            nodes: Sequence[NodeCallTrace],
        ) -> tuple[Any, list[dict[str, Any]], str, str | None]:
            failed_node = next((n for n in nodes if str(n.status) != "ok"), None)
            if failed_node is not None:
                return (
                    None,
                    [],
                    "leaf_parse_error" if failed_node.call_kind == "leaf" else str(failed_node.status),
                    failed_node.error or f"node_failed:{failed_node.node_id}",
                )
            score = readout_delta_mass_rile(root_state, scale=scale)
            if score is None:
                return None, [], "parse_error", "unparseable_root_delta_mass"
            clamped = self._clamp(score)
            names = self._target_names()
            if len(names) == 1:
                return {names[0]: clamped}, [{"bypass": "exact_additive_readout"}], "ok", None
            return clamped, [{"bypass": "exact_additive_readout"}], "ok", None

        return execute_llm_trees(
            trees,
            leaf_fn=leaf_fn,
            merge_fn=merge_fn,
            recompress_fn=None,
            readout_fn=readout_fn,
            max_concurrency=int(self.config.max_concurrency),
            max_in_flight_docs=int(self.config.max_in_flight_docs),
            recompression_rounds=0,
            no_mention_sentinel=None,
            token_count_fn=self._token_count_fn,
            trace_checkpoint_path=self.config.trace_checkpoint_path,
            config_digest=cfg_digest,
            preflight_doc_fn=preflight_doc,
        )

    def _execute_chunk_and_average(
        self,
        trees: Sequence[Any],
        *,
        f: Any,
        g: Any,
    ) -> list[TreeExecutionTrace]:
        """Explicit no-merge ablation: score every leaf independently and average."""

        policy = self._resolve_role_prompt_policy(g)
        sentinel = self._resolve_sentinel(g)
        trunc_policy = self._effective_truncation_policy()
        max_ctx = self.config.max_context_tokens
        max_comp = self._effective_max_completion_tokens()
        overhead = int(self.config.prompt_overhead_tokens)
        max_in_chars = self.config.max_input_chars
        _, count_method = count_tokens("x", self._token_count_fn)
        workers = max(1, int(self.config.max_concurrency))

        planned_docs = [_plan_tree_execution(tree, idx) for idx, tree in enumerate(trees)]
        overflow_docs: set[int] = set()
        doc_trunc_info: dict[int, tuple[bool, int]] = {}
        leaf_jobs: list[tuple[int, int, Any, Any]] = []
        for doc_idx, (_tid, _did, _split, plan) in enumerate(planned_docs):
            leaves = [n for n in plan if n.call_kind == "leaf"]
            prepared_leaves: list[Any] = []
            any_truncated = False
            dropped_total = 0
            doc_overflow = False
            for node in leaves:
                if (
                    self.config.truncation_policy is not None
                    or max_ctx is not None
                    or max_in_chars is not None
                ):
                    prepared_txt, trunc, dropped, overflow = prepare_bounded_text(
                        node.text,
                        truncation_policy=trunc_policy,
                        max_context_tokens=max_ctx,
                        max_completion_tokens=max_comp,
                        prompt_overhead_tokens=overhead,
                        max_input_chars=max_in_chars,
                        token_count_fn=self._token_count_fn,
                    )
                    if overflow:
                        doc_overflow = True
                        break
                    if trunc:
                        any_truncated = True
                        dropped_total += dropped
                        node = replace(node, text=prepared_txt)
                prepared_leaves.append(node)
            doc_trunc_info[doc_idx] = (any_truncated, dropped_total)
            if doc_overflow:
                overflow_docs.add(doc_idx)
                continue
            for leaf_pos, node in enumerate(prepared_leaves):
                leaf_jobs.append((doc_idx, leaf_pos, node, trees[doc_idx]))

        def score_one_leaf(job: tuple[int, int, Any, Any]) -> tuple[int, int, Any, NodeCallTrace]:
            doc_idx, leaf_pos, node, tree = job
            pred, r_calls, status, err = self._score_state_with_f(
                node.text,
                tree=tree,
                f=f,
                g=g,
                policy=policy,
                sentinel=sentinel,
            )
            ptok = sum(int(c.get("prompt_tokens") or 0) for c in r_calls)
            ctok = sum(int(c.get("completion_tokens") or 0) for c in r_calls)
            ttok = sum(int(c.get("total_tokens") or 0) for c in r_calls)
            cached = sum(int(c.get("cached_input_tokens") or 0) for c in r_calls)
            reason = sum(int(c.get("reasoning_tokens") or 0) for c in r_calls)
            lat = sum(float(c.get("latency_ms") or 0.0) for c in r_calls)
            text_repr = json.dumps(pred, sort_keys=True) if pred is not None else ""
            tok_len, _ = count_tokens(text_repr, self._token_count_fn)
            ntrace = NodeCallTrace(
                node_id=node.node_id,
                height=0,
                depth=0,
                call_kind="leaf_readout",
                is_root=(node.total_chunks == 1),
                child_ids=(),
                char_start=node.char_start,
                char_end=node.char_end,
                text_summary=text_repr,
                summary_char_len=len(text_repr),
                summary_token_len=tok_len,
                prompt_tokens=ptok,
                completion_tokens=ctok,
                total_tokens=ttok,
                cached_input_tokens=cached,
                reasoning_tokens=reason,
                bypass=None,
                latency_ms=lat,
                status=status,
                error=err,
            )
            return doc_idx, leaf_pos, pred, ntrace

        if workers <= 1:
            scored = [score_one_leaf(job) for job in leaf_jobs]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                scored = list(pool.map(score_one_leaf, leaf_jobs))

        by_doc: dict[int, list[tuple[int, Any, NodeCallTrace]]] = {}
        for doc_idx, leaf_pos, pred, ntrace in scored:
            by_doc.setdefault(doc_idx, []).append((leaf_pos, pred, ntrace))

        traces: list[TreeExecutionTrace] = []
        names = self._target_names()
        for doc_idx, (tree_id, doc_id, split, plan) in enumerate(planned_docs):
            doc_truncated, doc_chars_dropped = doc_trunc_info.get(doc_idx, (False, 0))
            if doc_idx in overflow_docs:
                n_leaves_doc = sum(1 for n in plan if n.call_kind == "leaf")
                traces.append(
                    TreeExecutionTrace(
                        tree_id=tree_id,
                        doc_id=doc_id,
                        split=split,
                        leaf_count=n_leaves_doc,
                        merge_count=0,
                        recompression_count=0,
                        root_node_id="chunk_and_average_root",
                        root_summary="",
                        pre_recompression_root_summary="",
                        prediction=None,
                        status="context_overflow",
                        error="input exceeds max_context_tokens",
                        truncated=doc_truncated,
                        chars_dropped=doc_chars_dropped,
                        nodes=(),
                        readout_calls=(),
                    )
                )
                continue
            entries = sorted(by_doc.get(doc_idx, ()), key=lambda row: row[0])
            node_traces = tuple(row[2] for row in entries)
            if any(n.status == "context_overflow" for n in node_traces):
                traces.append(
                    TreeExecutionTrace(
                        tree_id=tree_id,
                        doc_id=doc_id,
                        split=split,
                        leaf_count=len(node_traces),
                        merge_count=0,
                        recompression_count=0,
                        root_node_id="chunk_and_average_root",
                        root_summary="",
                        pre_recompression_root_summary="",
                        prediction=None,
                        status="context_overflow",
                        error="input exceeds max_context_tokens",
                        doc_prompt_tokens=sum(n.prompt_tokens for n in node_traces),
                        doc_completion_tokens=sum(n.completion_tokens for n in node_traces),
                        doc_total_tokens=sum(n.total_tokens for n in node_traces),
                        doc_peak_prompt_tokens=max([0] + [n.prompt_tokens for n in node_traces]),
                        doc_cached_input_tokens=sum(n.cached_input_tokens for n in node_traces),
                        doc_reasoning_tokens=sum(n.reasoning_tokens for n in node_traces),
                        truncated=doc_truncated,
                        chars_dropped=doc_chars_dropped,
                        nodes=node_traces,
                        readout_calls=(),
                    )
                )
                continue
            leaf_preds = [row[1] for row in entries if row[1] is not None]
            if not leaf_preds:
                agg_pred: Any = None
            elif names:
                agg_map: dict[str, float | None] = {}
                for name in names:
                    vals = [
                        float(p[name])
                        for p in leaf_preds
                        if isinstance(p, Mapping) and p.get(name) is not None
                    ]
                    agg_map[name] = (sum(vals) / len(vals)) if vals else None
                agg_pred = agg_map if any(v is not None for v in agg_map.values()) else None
            else:
                vals = [float(p) for p in leaf_preds if isinstance(p, (int, float))]
                agg_pred = self._clamp(sum(vals) / len(vals)) if vals else None
            doc_prompt = sum(n.prompt_tokens for n in node_traces)
            doc_completion = sum(n.completion_tokens for n in node_traces)
            doc_total = sum(n.total_tokens for n in node_traces)
            peak_prompt = max([0] + [n.prompt_tokens for n in node_traces])
            traces.append(
                TreeExecutionTrace(
                    tree_id=tree_id,
                    doc_id=doc_id,
                    split=split,
                    leaf_count=len(node_traces),
                    merge_count=0,
                    recompression_count=0,
                    root_node_id="chunk_and_average_root",
                    root_summary="",
                    pre_recompression_root_summary="",
                    prediction=agg_pred,
                    status="ok" if agg_pred is not None else "abstain",
                    doc_prompt_tokens=doc_prompt,
                    doc_completion_tokens=doc_completion,
                    doc_total_tokens=doc_total,
                    doc_peak_prompt_tokens=peak_prompt,
                    doc_cached_input_tokens=sum(n.cached_input_tokens for n in node_traces),
                    doc_reasoning_tokens=sum(n.reasoning_tokens for n in node_traces),
                    summary_length_tokens=summary_length_stats(
                        [n.summary_token_len for n in node_traces],
                        count_method=count_method,
                    ),
                    truncated=doc_truncated,
                    chars_dropped=doc_chars_dropped,
                    nodes=node_traces,
                    readout_calls=(),
                )
            )
        return traces

    def _score_state_with_f(
        self,
        state_text: str,
        *,
        tree: Any,
        f: Any,
        g: Any,
        policy: RolePromptPolicy,
        sentinel: str | None,
    ) -> tuple[Any, list[dict[str, Any]], str, str | None]:
        names = self._target_names()
        if self.predict_fn is None and self._chat_client is None:
            parsed = self._parse_prediction(self.config.default_prediction)
            return parsed, [], "ok" if parsed is not None else "abstain", None

        if names and self.config.f_readout_mode == "per_target_section":
            return self._score_per_target_sections(
                state_text,
                tree=tree,
                f=f,
                g=g,
                policy=policy,
                sentinel=sentinel,
            )

        if not names and sentinel and is_no_mention(state_text, sentinel):
            return (
                None,
                [
                    {
                        "target": "scalar",
                        "bypass": "root_no_mention",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "cached_input_tokens": 0,
                        "reasoning_tokens": 0,
                        "latency_ms": 0.0,
                        "raw_text": str(state_text),
                    }
                ],
                "abstain",
                None,
            )

        prepared_state = state_text
        if (
            self.config.truncation_policy is not None
            or self.config.max_context_tokens is not None
            or self.config.max_input_chars is not None
        ):
            prepared_state, _trunc, _dropped, overflow = prepare_bounded_text(
                state_text,
                truncation_policy=self._effective_truncation_policy(),
                max_context_tokens=self.config.max_context_tokens,
                max_completion_tokens=int(self.config.max_tokens),
                prompt_overhead_tokens=int(self.config.prompt_overhead_tokens),
                max_input_chars=self.config.max_input_chars,
                token_count_fn=self._token_count_fn,
            )
            if overflow:
                return None, [], "context_overflow", "input exceeds max_context_tokens"

        proxy = _TextOnlyTree(prepared_state, metadata=getattr(tree, "metadata", None))
        try:
            prompt = self.render_prompt(proxy, f=f, g=g, allow_legacy_slice=False)
        except ValueError as exc:
            if (
                self._effective_truncation_policy() == "skip_overflow"
                and "max_context_tokens" in str(exc)
            ):
                return None, [], "context_overflow", str(exc)
            raise
        messages = [
            {"role": "system", "content": str(self.config.system_prompt)},
            {"role": "user", "content": prompt},
        ]
        try:
            res = self._invoke_chat(messages, max_tokens=int(self.config.max_tokens))
        except Exception as exc:
            if (
                self._effective_truncation_policy() == "skip_overflow"
                and is_context_overflow_exception(exc)
            ):
                return None, [], "context_overflow", str(exc)
            raise
        parsed = self._parse_prediction(res.text)
        call_meta = {
            "target": "joint" if names else "scalar",
            "prompt_tokens": int(res.usage.input_tokens),
            "completion_tokens": int(res.usage.output_tokens),
            "total_tokens": int(res.usage.total_tokens or 0),
            "cached_input_tokens": int(res.usage.cached_input_tokens),
            "reasoning_tokens": int(res.usage.reasoning_tokens),
            "latency_ms": float(res.latency_ms),
            "raw_text": str(res.text or ""),
        }
        status = "ok" if parsed is not None else "parse_error"
        err = None if parsed is not None else "unparseable_f_prediction"
        return parsed, [call_meta], status, err

    def _score_per_target_sections(
        self,
        state_text: str,
        *,
        tree: Any,
        f: Any,
        g: Any,
        policy: RolePromptPolicy,
        sentinel: str | None,
    ) -> tuple[Any, list[dict[str, Any]], str, str | None]:
        """Run K targeted scalar scoring calls on extracted sections of ONE shared root state."""

        f_examples = _artifact_examples(f)
        f_per_target = _artifact_per_target_examples(f)
        g_examples = _artifact_examples(g)
        sup_examples = "\n".join(x for x in (f_examples, g_examples) if x).strip()
        names = self._target_names()
        all_headers = tuple(
            policy.section_headers
            or self.config.section_headers
            or tuple(
                self.config.section_target_map.get(n, n.upper()) for n in names
            )
        )
        section_map = dict(policy.section_target_map or self.config.section_target_map or {})
        out: dict[str, float | None] = {}
        call_records: list[dict[str, Any]] = []
        any_header_present = has_any_section_header(state_text, all_headers)

        for target_name in names:
            header = section_map.get(target_name, target_name.upper())
            extracted = extract_section(state_text, header, all_headers)
            header_missing_fallback = False
            if not extracted:
                if (
                    sentinel
                    and is_no_mention(state_text, sentinel)
                    and self.config.root_target_partial
                ):
                    out[target_name] = None
                    call_records.append(
                        {
                            "target": target_name,
                            "section_header": header,
                            "bypass": "section_no_mention",
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "cached_input_tokens": 0,
                            "reasoning_tokens": 0,
                            "latency_ms": 0.0,
                        }
                    )
                    continue
                if self.config.root_target_partial and (
                    sentinel is not None or any_header_present
                ):
                    out[target_name] = None
                    call_records.append(
                        {
                            "target": target_name,
                            "section_header": header,
                            "bypass": "section_header_missing",
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "cached_input_tokens": 0,
                            "reasoning_tokens": 0,
                            "latency_ms": 0.0,
                        }
                    )
                    continue
                section_text = str(state_text)
                header_missing_fallback = True
            else:
                section_text = extracted
                if (
                    sentinel
                    and is_no_mention(section_text, sentinel)
                    and self.config.root_target_partial
                ):
                    out[target_name] = None
                    call_records.append(
                        {
                            "target": target_name,
                            "section_header": header,
                            "bypass": "section_no_mention",
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "cached_input_tokens": 0,
                            "reasoning_tokens": 0,
                            "latency_ms": 0.0,
                        }
                    )
                    continue
            if (
                self.config.truncation_policy is not None
                or self.config.max_context_tokens is not None
                or self.config.max_input_chars is not None
            ):
                section_text, _trunc, _dropped, overflow = prepare_bounded_text(
                    section_text,
                    truncation_policy=self._effective_truncation_policy(),
                    max_context_tokens=self.config.max_context_tokens,
                    max_completion_tokens=int(self.config.max_tokens),
                    prompt_overhead_tokens=int(self.config.prompt_overhead_tokens),
                    max_input_chars=self.config.max_input_chars,
                    token_count_fn=self._token_count_fn,
                )
                if overflow:
                    return None, call_records, "context_overflow", "input exceeds max_context_tokens"
            sys_prompt = str(
                self.config.per_target_system_prompts.get(target_name) or self.config.system_prompt
            )
            tmpl = str(
                self.config.per_target_prompt_templates.get(target_name)
                or self.config.prompt_template
            )
            target_f_examples = f_per_target.get(target_name, f_examples)
            target_sup_examples = "\n".join(
                x for x in (target_f_examples, g_examples) if x
            ).strip()
            user_prompt = tmpl.format(
                text=section_text,
                target_name=target_name,
                dimension=target_name,
                supervised_examples=target_sup_examples,
                f_supervised_examples=target_f_examples,
                g_supervised_examples=g_examples,
                metadata_json=json.dumps(
                    dict(getattr(tree, "metadata", None) or {}),
                    sort_keys=True,
                    default=str,
                ),
            )
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                res = self._invoke_chat(messages, max_tokens=int(self.config.max_tokens))
            except Exception as exc:
                if (
                    self._effective_truncation_policy() == "skip_overflow"
                    and is_context_overflow_exception(exc)
                ):
                    return None, call_records, "context_overflow", str(exc)
                raise
            val = self._parse_scalar_prediction(res.text)
            if val is not None:
                if self.config.target_min is not None and val < float(self.config.target_min):
                    val = None
                elif self.config.target_max is not None and val > float(self.config.target_max):
                    val = None
            out[target_name] = val
            rec_entry: dict[str, Any] = {
                "target": target_name,
                "section_header": header,
                "prompt_tokens": int(res.usage.input_tokens),
                "completion_tokens": int(res.usage.output_tokens),
                "total_tokens": int(res.usage.total_tokens or 0),
                "cached_input_tokens": int(res.usage.cached_input_tokens),
                "reasoning_tokens": int(res.usage.reasoning_tokens),
                "latency_ms": float(res.latency_ms),
                "raw_text": str(res.text or ""),
            }
            if header_missing_fallback:
                rec_entry["section_header_missing"] = True
            call_records.append(rec_entry)

        if self.config.root_target_partial:
            valid = any(v is not None for v in out.values())
            return (out if valid else None), call_records, ("ok" if valid else "abstain"), None
        if any(v is None for v in out.values()):
            return None, call_records, "parse_error", "missing_target_coordinate"
        return {k: float(v) for k, v in out.items() if v is not None}, call_records, "ok", None

    def validate_artifact(self, *, kind: str, artifact: Any) -> None:
        if artifact is None:
            return
        if not isinstance(artifact, Mapping):
            raise TypeError(f"llm {kind} artifact must be a mapping")

    def as_statistic(self, *, f: Any = None, g: Any = None) -> Any:
        if (
            self.predict_fn is None
            and self._chat_client is None
            and self.config.default_prediction is None
        ):
            return None
        return _PromptedTextStatistic(family=self, f=f, g=g)

    def render_prompt(
        self,
        tree: Any,
        *,
        f: Any = None,
        g: Any = None,
        allow_legacy_slice: bool = True,
    ) -> str:
        variables = _prompt_variables(
            tree,
            f=f if f is not None else self._last_f,
            g=g if g is not None else self._last_g,
        )
        text = str(variables.get("text", ""))
        if self.config.truncation_policy is not None or self.config.max_input_chars is not None:
            limit_chars = self.config.max_input_chars
            prepared, _trunc, _dropped, overflow = prepare_bounded_text(
                text,
                truncation_policy=self._effective_truncation_policy(),
                max_context_tokens=self.config.max_context_tokens,
                max_completion_tokens=int(self.config.max_tokens),
                prompt_overhead_tokens=int(self.config.prompt_overhead_tokens),
                max_input_chars=limit_chars,
                token_count_fn=self._token_count_fn,
            )
            if overflow:
                raise ValueError("input exceeds max_context_tokens")
            variables["text"] = prepared
        elif allow_legacy_slice and len(text) > int(self.config.max_prompt_chars):
            variables["text"] = text[: int(self.config.max_prompt_chars)]
        prompt = str(self.config.prompt_template).format(**variables)
        names = self._target_names()
        if names and self.config.f_readout_mode == "joint_json":
            properties: dict[str, Any] = {}
            for name in names:
                field_schema: dict[str, Any] = {"type": "number"}
                if self.config.target_min is not None:
                    field_schema["minimum"] = float(self.config.target_min)
                if self.config.target_max is not None:
                    field_schema["maximum"] = float(self.config.target_max)
                properties[name] = field_schema
            schema = {
                "type": "object",
                "properties": properties,
                "required": list(names),
                "additionalProperties": False,
            }
            prompt = (
                f"{prompt}\n\nReturn exactly one JSON object matching this schema; "
                "do not omit, rename, or add coordinates:\n"
                f"{json.dumps(schema, separators=(',', ':'))}"
            )
        return prompt

    def render_chat_payload(self, tree: Any, *, f: Any = None, g: Any = None) -> Mapping[str, Any]:
        return render_chat_payload(
            model=str(self.config.model),
            messages=(
                {"role": "system", "content": str(self.config.system_prompt)},
                {"role": "user", "content": self.render_prompt(tree, f=f, g=g)},
            ),
            temperature=float(self.config.temperature),
            max_tokens=int(self.config.max_tokens),
        )

    def _artifact(
        self,
        *,
        kind: str,
        iteration: int,
        traces: Sequence[Any],
        g: Any = None,
        n_train_total: int | None = None,
    ) -> Mapping[str, Any]:
        examples = _render_supervised_examples(
            traces,
            max_examples=self.config.max_supervised_examples,
            max_example_chars=self.config.max_supervised_example_chars,
        )
        per_target_examples: dict[str, str] = {}
        names = self._target_names()
        if kind == "f" and names and traces:
            policy = self._resolve_role_prompt_policy(g)
            all_headers = tuple(
                policy.section_headers
                or self.config.section_headers
                or tuple(self.config.section_target_map.get(n, n.upper()) for n in names)
            )
            section_map = dict(policy.section_target_map or self.config.section_target_map or {})
            sentinel = self._resolve_sentinel(g)
            for tname in names:
                per_target_examples[tname] = _render_per_target_supervised_examples(
                    traces,
                    target_name=tname,
                    section_header=section_map.get(tname, tname.upper()),
                    all_headers=all_headers,
                    sentinel=sentinel,
                    max_examples=self.config.max_supervised_examples,
                    max_example_chars=self.config.max_supervised_example_chars,
                )
        config_payload = asdict(self.config)
        if config_payload.get("api_key"):
            config_payload["api_key"] = "<redacted>"
        artifact: dict[str, Any] = {
            "kind": f"treepo_llm_{kind}",
            "trained": str(kind),
            "iteration": int(iteration),
            "n_train": int(len(traces) if n_train_total is None else n_train_total),
            "model": str(self.config.model),
            "has_predict_fn": self.predict_fn is not None or self._chat_client is not None,
            "supervised_examples": examples,
            "config": config_payload,
        }
        if per_target_examples:
            artifact["per_target_supervised_examples"] = per_target_examples
        if self._objective is not None:
            artifact["objective_executed"] = True
            artifact["objective"] = (
                self._objective.to_dict()
                if hasattr(self._objective, "to_dict")
                else dict(self._objective)
            )
        return artifact

    def _call_predict_fn(self, *, prompt: str, tree: Any, f: Any = None, g: Any = None) -> Any:
        assert self.predict_fn is not None
        payload = self.render_chat_payload(tree, f=f, g=g)
        available = {
            "prompt": prompt,
            "tree": tree,
            "messages": payload["messages"],
            "config": self.config,
        }
        kwargs = _select_kwargs(self.predict_fn, available)
        return self.predict_fn(**kwargs)

    def _target_names(self) -> tuple[str, ...]:
        return tuple(str(name) for name in (self.config.target_names or ()))

    def _parse_prediction(self, value: Any) -> Any | None:
        names = self._target_names()
        if not names:
            return self._parse_scalar_prediction(value)
        return self._parse_named_vector_value(
            value,
            names,
            allow_partial=bool(self.config.root_target_partial),
        )

    def _parse_scalar_prediction(self, value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, Mapping):
            for key in ("score", "prediction", "value", "text", "content"):
                if key in value:
                    parsed = self._parse_scalar_prediction(value[key])
                    if parsed is not None:
                        return parsed
            return None
        try:
            num = float(value)
            if not math.isfinite(num):
                return None
            return self._clamp(num)
        except (TypeError, ValueError):
            pass
        match = re.search(str(self.config.score_regex), str(value))
        if match is None:
            return None
        try:
            num = float(match.group(0))
            if not math.isfinite(num):
                return None
            return self._clamp(num)
        except ValueError:
            return None

    def _parse_named_vector_value(
        self,
        value: Any,
        names: Sequence[str],
        *,
        allow_partial: bool = False,
    ) -> dict[str, float | None] | None:
        declared = tuple(str(n) for n in names)
        if value is None:
            return None
        if isinstance(value, Mapping):
            by_name = {str(k): v for k, v in value.items()}
            if len(by_name) != len(value):
                return None
            if set(by_name) == set(declared):
                out: dict[str, float | None] = {}
                for name in declared:
                    raw = by_name[name]
                    if raw is None and allow_partial:
                        out[name] = None
                        continue
                    num = self._bounded_vector_number(raw)
                    if num is None:
                        return None
                    out[name] = num
                return out if any(v is not None for v in out.values()) else None
            if allow_partial and set(by_name) and set(by_name) < set(declared):
                out = {}
                for name in declared:
                    raw = by_name.get(name)
                    if raw is None:
                        out[name] = None
                        continue
                    num = self._bounded_vector_number(raw)
                    if num is None:
                        return None
                    out[name] = num
                return out if any(v is not None for v in out.values()) else None
            for key in (
                "prediction_by_target",
                "prediction_json",
                "vector_json",
                "scores_json",
                "scores",
                "values",
                "output",
                "text",
                "content",
            ):
                if key in by_name:
                    parsed = self._parse_named_vector_value(
                        by_name[key], declared, allow_partial=allow_partial
                    )
                    if parsed is not None:
                        return parsed
            return None
        if isinstance(value, (str, bytes)):
            text = value.decode("utf-8", errors="ignore") if isinstance(value, bytes) else value
            stripped = text.strip()
            try:
                decoded = json.loads(stripped)
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
            if isinstance(decoded, Mapping):
                return self._parse_named_vector_value(
                    decoded, declared, allow_partial=allow_partial
                )
        return None

    def _bounded_vector_number(self, value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        if self.config.target_min is not None and number < float(self.config.target_min):
            return None
        if self.config.target_max is not None and number > float(self.config.target_max):
            return None
        return number

    def _clamp(self, value: float | None) -> float | None:
        if value is None:
            return None
        out = float(value)
        if self.config.min_score is not None:
            out = max(out, float(self.config.min_score))
        if self.config.max_score is not None:
            out = min(out, float(self.config.max_score))
        return out


class _PromptedTextStatistic:
    """ComposableStatistic surface for prompt-backed and DSPy text families.

    Uses the canonical ``balanced`` merge schedule. When realized execution
    traces are available from the family (for fixed or learned ``g``), emits
    C1/C2/C3 rows directly from realized node states without duplicating live
    LLM calls. For direct scalar predictors without a non-identity ``g``,
    preserves the gold-leaf C1 and balanced composed-vs-direct C3 readout
    proxies without emitting fake C2 rows.
    """

    def __init__(self, *, family: "PromptedLLMFamily", f: Any = None, g: Any = None) -> None:
        self.family = family
        self._f = f
        self._g = g
        from treepo.statistic import StatisticInfo

        self.info = StatisticInfo(
            name=str(family.name),
            state_kind="prompted_text",
            exact=False,
            supports_local_laws=True,
            metadata={
                "model": str(family.config.model),
                "has_predict_fn": (
                    family.predict_fn is not None or family._chat_client is not None
                ),
                "schedule": "balanced",
            },
        )

    def encode_leaf(self, leaf: Any) -> str:
        return _tree_text(leaf)

    def merge(self, left: Any, right: Any) -> str:
        parts = [str(part) for part in (left, right) if str(part or "").strip()]
        return "\n".join(parts)

    def readout(self, state: Any, query: Any = None) -> Any:
        del query
        proxy = _TextOnlyTree(str(state or ""))
        predictions = self.family.score_roots_with_f(f=self._f, g=None, trees=[proxy])
        return predictions[0] if predictions else None

    def predict_tree(self, tree: Any) -> Any:
        predictions = self.family.score_roots_with_f(f=self._f, g=self._g, trees=[tree])
        return predictions[0] if predictions else None

    def local_law_rows(
        self,
        units: Sequence[Any],
        *,
        query: Any = None,
        oracle: Any = None,
    ) -> Sequence[LocalLawAuditRow]:
        del query, oracle
        if not bool(self.family.config.audit_laws):
            return ()

        from treepo.schedule import fold, merge_depths
        from treepo.tree import tree_leaves, tree_row_id

        unit_list = list(units or ())
        if not unit_list:
            return ()

        unit_ids = tuple(tree_row_id(tree, idx, fallback_prefix="tree") for idx, tree in enumerate(unit_list))
        base_metadata = {"statistic": self.info.name, "state_kind": self.info.state_kind}

        # Reuse realized traces whenever the family just evaluated these exact
        # trees (including g_mode="identity" full_doc_direct / truncated_direct,
        # so audit_laws=True never fires 4x live HTTP calls or fabricates C3 on L=1).
        cached_traces = getattr(self.family, "_last_eval_traces", None) or []
        cached_ids = getattr(self.family, "_last_eval_tree_ids", ())
        if cached_traces and tuple(cached_ids) == unit_ids:
            return self._rows_from_realized_traces(cached_traces, unit_list, base_metadata)

        # For named vectors without realized traces, emit rows from explicit
        # node targets/states only if available (never fabricate scalar averages).
        if self.family._target_names():
            return ()

        saved_traces = list(getattr(self.family, "_last_eval_traces", None) or [])
        saved_ids = tuple(getattr(self.family, "_last_eval_tree_ids", ()) or ())
        saved_audits = list(getattr(self.family, "_last_eval_call_audit_records", None) or [])
        saved_telemetry = dict(getattr(self.family, "_last_eval_telemetry", None) or {})
        rows: list[LocalLawAuditRow] = []
        try:
            for idx, tree in enumerate(unit_list):
                tree_id = unit_ids[idx]
                leaves = list(tree_leaves(tree) or ())
                texts = [self.encode_leaf(leaf) for leaf in leaves]
                state = fold(texts, self.merge, schedule="balanced") if texts else ""
                depths = merge_depths(len(leaves), schedule="balanced") if leaves else []
                for leaf_idx, leaf in enumerate(leaves):
                    score = getattr(leaf, "score", None)
                    if score is None:
                        score = getattr(leaf, "label", None)
                    if score is None or isinstance(score, (Mapping, bool)):
                        continue
                    try:
                        gold_val = float(score)
                    except (TypeError, ValueError):
                        continue
                    leaf_predictions = self.family.score_roots_with_f(
                        f=self._f, g=None, trees=[leaf]
                    )
                    prediction = leaf_predictions[0] if leaf_predictions else None
                    if prediction is None or isinstance(prediction, Mapping):
                        continue
                    loss = float((float(prediction) - gold_val) ** 2)
                    rows.append(
                        LocalLawAuditRow(
                            row_id=f"{tree_id}:leaf:{leaf_idx}",
                            law_kind=LawKind.C1_LEAF,
                            proxy_loss=loss,
                            oracle_loss=loss,
                            observed=True,
                            propensity=1.0,
                            depth=int(depths[leaf_idx]) if leaf_idx < len(depths) else 0,
                            metadata={
                                **base_metadata,
                                "check": "gold_leaf_readout",
                                "law_facet": "c1_readout_proxy",
                                "evidence_kind": "readout_proxy",
                                "semantic_scope": "realized_call",
                                "universal_relational_law": False,
                            },
                        )
                    )
                if len(leaves) >= 2:
                    composed = self.readout(state) if str(state).strip() else None
                    direct = self.predict_tree(tree)
                    if (
                        composed is not None
                        and direct is not None
                        and not isinstance(composed, Mapping)
                        and not isinstance(direct, Mapping)
                    ):
                        loss = float((float(composed) - float(direct)) ** 2)
                        rows.append(
                            LocalLawAuditRow(
                                row_id=f"{tree_id}:composition",
                                law_kind=LawKind.C3_MERGE,
                                proxy_loss=loss,
                                oracle_loss=loss,
                                observed=True,
                                propensity=1.0,
                                metadata={
                                    **base_metadata,
                                    "check": "composed_vs_direct_readout",
                                    "law_facet": "c3_realized_readout_proxy",
                                    "evidence_kind": "readout_proxy",
                                    "semantic_scope": "realized_call",
                                    "universal_relational_law": False,
                                },
                            )
                        )
        finally:
            self.family._last_eval_traces = saved_traces
            self.family._last_eval_tree_ids = saved_ids
            self.family._last_eval_call_audit_records = saved_audits
            self.family._last_eval_telemetry = saved_telemetry
        return tuple(rows)

    def _rows_from_realized_traces(
        self,
        traces: Sequence[TreeExecutionTrace],
        trees: Sequence[Any],
        base_metadata: Mapping[str, Any],
    ) -> tuple[LocalLawAuditRow, ...]:
        from treepo.tree import TreeRecord

        rows: list[LocalLawAuditRow] = []
        target_names = self.family._target_names()
        for trace, raw_tree in zip(traces, trees):
            record = raw_tree if isinstance(raw_tree, TreeRecord) else None
            node_lookup = {str(n.node_id): n for n in record.nodes} if record is not None else {}
            for node in trace.nodes:
                if node.call_kind in {"leaf", "flat_summary", "leaf_readout"}:
                    law_kind = LawKind.C1_LEAF
                elif node.call_kind == "recompress":
                    law_kind = LawKind.C2_IDEMPOTENCE
                else:
                    law_kind = LawKind.C3_MERGE

                # Exact additive merge carries exact (Delta, M) predictions at every node.
                pred_val: Any = trace.prediction if node.is_root else None
                if pred_val is None and (
                    node.bypass == "exact_additive_merge"
                    or (node.text_summary.startswith("{") and '"rile"' in node.text_summary)
                ):
                    dm = parse_delta_mass_json(node.text_summary)
                    if dm is not None:
                        if dm.get("rile") is not None:
                            pred_val = float(dm["rile"])
                        elif dm["mass"] > 0.0:
                            pred_val = 100.0 * dm["delta"] / dm["mass"]

                src = node_lookup.get(node.node_id)
                gold_val: Any = None
                if src is not None:
                    gold_val = src.label
                    if gold_val is None and isinstance(src.metadata, Mapping):
                        gold_val = src.metadata.get("score", src.metadata.get("true_rile"))
                if gold_val is None and node.is_root and record is not None:
                    gold_val = record.root_label

                loss: float | None = None
                if node.bypass == "exact_additive_merge":
                    # Additive merge is exact by construction (zero C3 error).
                    loss = 0.0
                elif pred_val is not None and gold_val is not None:
                    try:
                        if target_names and isinstance(pred_val, Mapping) and isinstance(gold_val, Mapping):
                            obs = [
                                abs(float(pred_val[n]) - float(gold_val[n]))
                                for n in target_names
                                if pred_val.get(n) is not None and gold_val.get(n) is not None
                            ]
                            if obs:
                                loss = float(sum(obs))
                        elif not isinstance(pred_val, (Mapping, bool)) and not isinstance(gold_val, (Mapping, bool)):
                            loss = float(abs(float(pred_val) - float(gold_val)))
                    except (TypeError, ValueError):
                        loss = None

                if loss is None:
                    continue
                rows.append(
                    LocalLawAuditRow(
                        row_id=f"{trace.tree_id}:{node.node_id}:{law_kind.value}",
                        law_kind=law_kind,
                        proxy_loss=loss,
                        oracle_loss=loss,
                        observed=True,
                        propensity=1.0,
                        depth=int(node.depth),
                        metadata={
                            **base_metadata,
                            "tree_id": trace.tree_id,
                            "node_id": node.node_id,
                            "is_root": node.is_root,
                            "call_kind": node.call_kind,
                            "bypass": node.bypass,
                            "evidence_kind": (
                                "exact_additive_merge"
                                if node.bypass == "exact_additive_merge"
                                else "readout_proxy"
                            ),
                            "semantic_scope": "realized_call",
                            "universal_relational_law": False,
                        },
                    )
                )
        return tuple(rows)


def export_tree_states(
    family: PromptedLLMFamily,
    trees: Sequence[Any],
    *,
    f: Any = None,
    g: Any = None,
) -> list[dict[str, Any]]:
    """Run ``family`` over ``trees`` and return serialized ``TreeExecutionTrace`` dicts."""

    family.score_roots_with_f(f=f, g=g, trees=trees)
    return family.last_eval_traces()


class _TextOnlyTree:
    """Present composed text as a tree-like value for prompt rendering."""

    def __init__(self, text: str, *, metadata: Mapping[str, Any] | None = None) -> None:
        self.text = str(text)
        self.metadata: dict[str, Any] = dict(metadata or {}) if isinstance(metadata, Mapping) else {}


def _is_identity_g(artifact: Any) -> bool:
    if not isinstance(artifact, Mapping):
        return False
    return (
        str(artifact.get("kind") or "") == "treepo_identity_g"
        or str(artifact.get("g_mode") or "").lower() == "identity"
        or str(artifact.get("operator") or "").lower() == "identity"
    )


def _select_kwargs(predict_fn: PredictFn, available: Mapping[str, Any]) -> dict[str, Any]:
    try:
        params = inspect.signature(predict_fn).parameters
    except (TypeError, ValueError):
        return {"prompt": available["prompt"]}
    accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return dict(available)
    named = {
        name
        for name, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    selected = {name: value for name, value in available.items() if name in named}
    return selected or {"prompt": available["prompt"]}


def build_llm_family(backend_config: Mapping[str, Any]) -> PromptedLLMFamily:
    # Preserve the canonical singleton lift for K=1 on family="llm": when
    # treepo.fit injects a width-1 target catalog and the caller did not ask
    # for per_target_section readout, keep scalar config identical so scalar
    # outputs and artifacts are invariant under singleton lifting, while K>1
    # shared multi-dimension trees (e.g. 6-dim Benoit) consume target_names natively.
    effective_backend = dict(backend_config or {})
    raw_names = effective_backend.get("target_names")
    readout_mode = str(effective_backend.get("f_readout_mode") or "joint_json").strip().lower()
    if (
        raw_names is not None
        and len(tuple(raw_names)) == 1
        and readout_mode != "per_target_section"
        and not isinstance(effective_backend.get("llm_config"), Mapping)
    ):
        for key in ("target_names", "target_oracle_ids", "target_dim"):
            effective_backend.pop(key, None)
    config = coerce_family_config(
        PromptedLLMFamilyConfig,
        effective_backend,
        nested_key="llm_config",
        aliases={"base_url": "api_base"},
    )
    predict_fn, chat_client = resolve_prompted_client_and_predict_fn(
        config,
        backend_config,
        family_name="llm",
    )
    return PromptedLLMFamily(
        config=config,
        predict_fn=predict_fn,
        chat_client=chat_client,
        token_count_fn=backend_config.get("token_count_fn"),
    )


def resolve_prompted_client_and_predict_fn(
    config: PromptedLLMFamilyConfig,
    backend_config: Mapping[str, Any],
    *,
    family_name: str,
) -> tuple[PredictFn | None, Any | None]:
    """Resolve both a callable ``predict_fn`` and optional ``chat_client``."""

    predict_fn = backend_config.get("predict_fn")
    if predict_fn is not None and not callable(predict_fn):
        raise TypeError(f"{family_name} predict_fn must be callable")
    chat_client = backend_config.get("chat_client")
    if predict_fn is None and chat_client is not None:
        predict_fn = _chat_client_predict_fn(chat_client)
    if predict_fn is None and (config.api_base or config.api_bases):
        from treepo.llm import build_chat_client

        client = build_chat_client(
            api_base=config.api_base,
            api_bases=config.api_bases or None,
            model=config.model,
            api_key=config.api_key,
            timeout_seconds=config.timeout_seconds,
            session=backend_config.get("session"),
            verify_model=config.verify_model,
            default_temperature=config.temperature,
            default_max_tokens=config.max_tokens,
            default_extra_body=config.default_extra_body or None,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
        )
        chat_client = client
        predict_fn = client.predict_text
    return predict_fn, chat_client


def resolve_prompted_predict_fn(
    config: PromptedLLMFamilyConfig,
    backend_config: Mapping[str, Any],
    *,
    family_name: str,
) -> PredictFn | None:
    """Resolve a prompt family's predictor the same way for every route."""

    predict_fn, _client = resolve_prompted_client_and_predict_fn(
        config,
        backend_config,
        family_name=family_name,
    )
    return predict_fn


def _chat_client_predict_fn(chat_client: Any) -> PredictFn:
    if callable(chat_client):
        return chat_client
    method = getattr(chat_client, "predict_text", None)
    if callable(method):
        return method
    method = getattr(chat_client, "complete_chat", None)
    if callable(method):

        def predict_from_complete_chat(*, messages, config=None, **kwargs):
            del kwargs
            return method(
                messages,
                temperature=getattr(config, "temperature", None),
                max_tokens=getattr(config, "max_tokens", None),
            )

        return predict_from_complete_chat
    raise TypeError(
        "backend_config['chat_client'] must be callable or expose predict_text()/complete_chat()"
    )


def _prompt_variables(tree: Any, *, f: Any = None, g: Any = None) -> dict[str, Any]:
    meta = getattr(tree, "metadata", None)
    metadata = dict(meta) if isinstance(meta, Mapping) else {}
    text = _tree_text(tree)
    f_examples = _artifact_examples(f)
    g_examples = _artifact_examples(g)
    supervised_examples = "\n".join(item for item in (f_examples, g_examples) if item).strip()
    return {
        "text": text,
        "supervised_examples": supervised_examples,
        "f_supervised_examples": f_examples,
        "g_supervised_examples": g_examples,
        "metadata_json": json.dumps(metadata, sort_keys=True, default=str),
    }


def _artifact_examples(artifact: Any) -> str:
    if isinstance(artifact, Mapping):
        return str(artifact.get("supervised_examples") or "")
    return ""


def _artifact_per_target_examples(artifact: Any) -> dict[str, str]:
    if isinstance(artifact, Mapping):
        raw = artifact.get("per_target_supervised_examples")
        if isinstance(raw, Mapping):
            return {str(k): str(v or "") for k, v in raw.items()}
    return {}


class _SummarizedExemplarView:
    """Thin view replacing raw ``text`` with a C-Tree root summary while keeping labels/metadata."""

    def __init__(self, orig: Any, *, summary_text: str) -> None:
        self._orig = orig
        self.text = str(summary_text)
        self.tree_id = getattr(orig, "tree_id", None)
        self.doc_id = getattr(orig, "doc_id", None)
        self.root_label = getattr(orig, "root_label", None)
        meta = dict(getattr(orig, "metadata", None) or {})
        meta.pop("text", None)
        meta.pop("document", None)
        meta.pop("content", None)
        meta["summary"] = str(summary_text)
        self.metadata = meta


def _extract_trace_label(trace: Any, *, target_name: str | None = None) -> Any:
    metadata = dict(getattr(trace, "metadata", None) or {})
    if target_name is not None:
        tvec = metadata.get("target_vector")
        if isinstance(tvec, Mapping) and tvec.get(target_name) is not None:
            return tvec.get(target_name)
        rl = getattr(trace, "root_label", None)
        if isinstance(rl, Mapping) and rl.get(target_name) is not None:
            return rl.get(target_name)
    label = metadata.get("oracle_target", metadata.get("teacher_score_native"))
    if label is None:
        label = getattr(trace, "root_label", None)
    if label is None and isinstance(metadata.get("target_vector"), Mapping):
        label = metadata.get("target_vector")
    return label


def _select_quantile_traces(
    traces: Sequence[Any],
    *,
    max_examples: int | None,
) -> list[Any]:
    items = list(traces or ())
    if max_examples is None or int(max_examples) <= 0 or len(items) <= int(max_examples):
        return items
    k = int(max_examples)

    def _sort_key(pair: tuple[int, Any]) -> tuple[int, float, str]:
        idx, trace = pair
        metadata = dict(getattr(trace, "metadata", None) or {})
        label = _extract_trace_label(trace)
        uid = str(
            metadata.get("preference_unit_id")
            or metadata.get("doc_id")
            or metadata.get("tree_id")
            or getattr(trace, "tree_id", None)
            or idx
        )
        if isinstance(label, (int, float)) and not isinstance(label, bool) and math.isfinite(float(label)):
            return (0, float(label), uid)
        if isinstance(label, Mapping):
            nums = [
                float(v)
                for v in label.values()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            ]
            if nums:
                return (0, sum(nums) / len(nums), uid)
        return (1, 0.0, uid)

    ordered = [pair[1] for pair in sorted(enumerate(items), key=_sort_key)]
    if k == 1:
        return [ordered[len(ordered) // 2]]
    m = len(ordered)
    chosen_indices: list[int] = []
    seen: set[int] = set()
    for pos in range(k):
        cand = int(round(pos * (m - 1) / (k - 1)))
        if cand not in seen:
            seen.add(cand)
            chosen_indices.append(cand)
    return [ordered[i] for i in chosen_indices]


def _render_supervised_examples(
    traces: Sequence[Any],
    *,
    max_examples: int | None = None,
    max_example_chars: int | None = None,
) -> str:
    selected = _select_quantile_traces(traces, max_examples=max_examples)
    rendered: list[str] = []
    char_cap = (
        int(max_example_chars)
        if max_example_chars is not None and int(max_example_chars) > 0
        else None
    )
    for idx, trace in enumerate(selected):
        metadata = dict(getattr(trace, "metadata", None) or {})
        label = _extract_trace_label(trace)
        label_text = "unknown" if label is None else _compact_json(label)
        unit_id = (
            metadata.get("preference_unit_id")
            or metadata.get("doc_id")
            or metadata.get("tree_id")
            or getattr(trace, "tree_id", None)
            or idx
        )
        unit_type = metadata.get("preference_unit_type") or "unit"
        text = str(_tree_text(trace) or "")
        if char_cap is not None and len(text) > char_cap:
            text = text[:char_cap].rstrip() + " ..."
        rendered.append(f"- {unit_type}:{unit_id}, target={label_text}, text={text}")
    return "\n".join(rendered)


def _render_per_target_supervised_examples(
    traces: Sequence[Any],
    *,
    target_name: str,
    section_header: str,
    all_headers: Sequence[str],
    sentinel: str | None,
    max_examples: int | None = None,
    max_example_chars: int | None = None,
) -> str:
    eligible: list[tuple[float, str, Any, str]] = []
    for idx, trace in enumerate(traces or ()):
        raw_lbl = _extract_trace_label(trace, target_name=target_name)
        if not (isinstance(raw_lbl, (int, float)) and not isinstance(raw_lbl, bool) and math.isfinite(float(raw_lbl))):
            continue
        full_txt = str(_tree_text(trace) or "")
        sec_txt = extract_section(full_txt, section_header, all_headers) if all_headers else ""
        use_txt = sec_txt if sec_txt else full_txt
        if not use_txt.strip() or (sentinel and is_no_mention(use_txt, sentinel)):
            continue
        metadata = dict(getattr(trace, "metadata", None) or {})
        uid = str(
            metadata.get("preference_unit_id")
            or metadata.get("doc_id")
            or metadata.get("tree_id")
            or getattr(trace, "tree_id", None)
            or idx
        )
        eligible.append((float(raw_lbl), uid, trace, use_txt))
    eligible.sort(key=lambda row: (row[0], row[1]))
    if max_examples is not None and int(max_examples) > 0 and len(eligible) > int(max_examples):
        k = int(max_examples)
        if k == 1:
            eligible = [eligible[len(eligible) // 2]]
        else:
            m = len(eligible)
            chosen: list[int] = []
            seen: set[int] = set()
            for pos in range(k):
                cand = int(round(pos * (m - 1) / (k - 1)))
                if cand not in seen:
                    seen.add(cand)
                    chosen.append(cand)
            eligible = [eligible[i] for i in chosen]
    char_cap = (
        int(max_example_chars)
        if max_example_chars is not None and int(max_example_chars) > 0
        else None
    )
    rendered: list[str] = []
    for val, uid, trace, txt in eligible:
        metadata = dict(getattr(trace, "metadata", None) or {})
        unit_type = metadata.get("preference_unit_type") or "unit"
        out_txt = txt[:char_cap].rstrip() + " ..." if (char_cap is not None and len(txt) > char_cap) else txt
        rendered.append(f"- {unit_type}:{uid}, target={_compact_json(val)}, text={out_txt}")
    return "\n".join(rendered)


def _compact_json(value: Any) -> str:
    value = state_to_dict(value)
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return str(value)


def _tree_text(tree: Any) -> str:
    meta = getattr(tree, "metadata", None)
    if isinstance(meta, Mapping):
        for key in ("text", "document", "content", "summary"):
            value = meta.get(key)
            if value is not None:
                return str(value)
    for attr in ("text", "document", "content", "summary"):
        value = getattr(tree, attr, None)
        if value is not None:
            return str(value)
    tokens = getattr(tree, "tokens", None)
    if tokens is not None:
        return " ".join(str(token) for token in list(tokens))
    leaves = getattr(tree, "leaves", None)
    if leaves:
        parts: list[str] = []
        for leaf in leaves:
            leaf_tokens = getattr(leaf, "tokens", None)
            if leaf_tokens is not None:
                parts.extend(str(token) for token in list(leaf_tokens))
        if parts:
            return " ".join(parts)
    return str(tree)


__all__ = [
    "FIXED_OPERATOR_CHUNK_AND_AVERAGE",
    "FIXED_OPERATOR_EXACT_ADDITIVE_MERGE",
    "FIXED_OPERATOR_PROMPTED_CTREE",
    "META_REFUSAL_RE",
    "NO_MENTION_SENTINEL",
    "PredictFn",
    "PromptedLLMFamily",
    "PromptedLLMFamilyConfig",
    "RolePromptPolicy",
    "build_llm_family",
    "chunk_and_average_no_merge_g_artifact",
    "exact_additive_merge_g_artifact",
    "export_tree_states",
    "prompted_ctree_g_artifact",
    "resolve_prompted_client_and_predict_fn",
    "resolve_prompted_predict_fn",
]
