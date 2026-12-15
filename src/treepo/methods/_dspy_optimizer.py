"""Optimizer-backed DSPy learning for the package DSPy family.

This module stays DSPy-import-free until a native compile or reload is
requested.  One g program receives explicitly tagged leaf and merge calls;
``reduce_g`` is only repeated application of that same program.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import math
import re
import threading
import time
import warnings
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from treepo.forest import oracle_vector_l1
from treepo.llm.json_records import TokenUsage
from treepo.methods._dspy_records import (
    BinaryTopology,
    binary_topology,
    f_training_records,
    g_training_records,
    has_explicit_node_reference,
    leaf_prompt,
    merge_prompt,
    split_examples,
)
from treepo.methods._llm_tree import (
    CallExecutionOutcome,
    NodeCallTrace,
    RolePromptPolicy,
    execute_llm_trees,
    extract_section,
    has_any_section_header,
    is_context_overflow_exception,
    is_meta_refusal,
    is_no_mention,
    tree_config_digest,
    try_sentinel_merge_bypass,
)
from treepo.tree import TreeRecord


class DSPyOptimizerMixin:
    """Shared implementation mixed into :class:`treepo.methods.dspy.DSPyFamily`."""

    def _init_dspy_optimizer_runtime(
        self,
        *,
        f_program: Any = None,
        g_program: Any = None,
        compiler: Any = None,
        program_loader: Any = None,
        program_saver: Any = None,
        dspy_module: Any = None,
        token_count_fn: Any = None,
        g_metric: Any = None,
    ) -> None:
        if token_count_fn is not None and not callable(token_count_fn):
            raise TypeError("DSPy token_count_fn must be callable")
        if g_metric is not None and not callable(g_metric):
            raise TypeError("DSPy g_metric must be callable")
        self._dspy_f_program = f_program
        self._dspy_g_program = g_program
        self._dspy_compiler = compiler
        self._dspy_program_loader = program_loader
        self._dspy_program_saver = program_saver
        self._dspy_module = dspy_module
        self._dspy_token_count_fn = token_count_fn
        self._dspy_g_metric = g_metric
        self._dspy_program_cache: dict[str, Any] = {}
        self._dspy_role_program_cache: dict[tuple[int, int, str], Any] = {}
        self._dspy_role_cache_lock = threading.Lock()
        self._dspy_default_program_ids: set[int] = set()
        self._dspy_lm_lock = threading.Lock()
        self._dspy_cached_lm: Any = None
        self._dspy_cached_lm_key: str | None = None
        self._dspy_cached_lms_by_key: dict[str, Any] = {}
        self._dspy_rr_counter = itertools.count()

    def _dspy_lm_configured(self) -> bool:
        lm_config = dict(self.dspy_config.lm_config or {})
        return bool(
            lm_config.get("lm") is not None
            or lm_config.get("current_lm") is not None
            or lm_config.get("use_current_dspy_lm") is True
            or str(lm_config.get("model") or "").strip()
        )

    def _dspy_invoke_with_usage(self, program: Any, call_fn: Any) -> tuple[Any, TokenUsage]:
        """Run ``call_fn()`` inside ``_dspy_lm_context(program)`` and capture real TokenUsage."""

        needs_dspy = self._dspy_module is not None or (
            program is not None and (type(program).__module__ or "").startswith("dspy")
        )
        if not needs_dspy:
            lm_config = dict(self.dspy_config.lm_config or {})
            needs_dspy = bool(
                lm_config.get("lm") is not None or lm_config.get("current_lm") is not None
            )
        dspy_mod = None
        lm = None
        if needs_dspy:
            try:
                dspy_mod = self._require_dspy()
                lm = self._dspy_lm(dspy_mod, round_robin=True)
            except ImportError:
                dspy_mod = None
                lm = None
        lm_ctx = (
            dspy_mod.context(lm=lm)
            if (dspy_mod is not None and lm is not None and hasattr(dspy_mod, "context"))
            else nullcontext()
        )
        with lm_ctx:
            if dspy_mod is not None and hasattr(dspy_mod, "track_usage"):
                with dspy_mod.track_usage() as tracker:
                    result = call_fn()
                    usage = _token_usage_from_dspy_tracker(tracker.get_total_tokens())
                return result, usage
            hist_before = len(getattr(lm, "history", ()) or ()) if lm is not None else 0
            result = call_fn()
            usage = TokenUsage()
            if lm is not None:
                history = getattr(lm, "history", None)
                if isinstance(history, list) and len(history) > hist_before:
                    usage = _token_usage_from_dspy_history(history[hist_before:])
            return result, usage

    def _dspy_lm_context(self, *programs: Any) -> Any:
        """Enter thread-safe ``dspy.context(lm=...)`` when running native DSPy modules."""

        needs_dspy = self._dspy_module is not None or any(
            p is not None and (type(p).__module__ or "").startswith("dspy")
            for p in programs
        )
        if not needs_dspy:
            lm_config = dict(self.dspy_config.lm_config or {})
            needs_dspy = bool(
                lm_config.get("lm") is not None or lm_config.get("current_lm") is not None
            )
        if not needs_dspy:
            return nullcontext()
        try:
            dspy_mod = self._require_dspy()
        except ImportError:
            return nullcontext()
        lm = self._dspy_lm(dspy_mod)
        if lm is not None and hasattr(dspy_mod, "context"):
            return dspy_mod.context(lm=lm)
        return nullcontext()

    def _train_dspy_f(
        self,
        *,
        f_init: Any,
        g: Any,
        traces: Sequence[Any],
        output_dir: Path,
        iteration: int,
    ) -> Mapping[str, Any]:
        rows = self._dspy_f_examples(traces, g=g)
        if not rows:
            raise ValueError(
                "DSPy train_f requires at least one observed root target; "
                "set optimizer='none' only for explicit inference/offline compatibility"
            )
        rows, skipped_over_budget = self._dspy_filter_or_check_training_budgets(
            kind="f", rows=rows
        )
        trainset, valset, split = self._dspy_split_examples(rows)
        program = self._dspy_resolve_program(
            f_init,
            kind="f",
            fallback=self._dspy_f_program,
            create=True,
        )
        metric = self._dspy_f_metric
        compiled, compile_usage = self._dspy_compile_with_usage(
            kind="f",
            program=program,
            metric=metric,
            trainset=trainset,
            valset=valset,
        )
        self._dspy_propagate_default_program_provenance(program, compiled)
        program_path, program_persistence = self._dspy_save_program(
            compiled,
            output_dir=Path(output_dir),
            kind="f",
            iteration=iteration,
        )
        self._dspy_f_program = compiled
        artifact = dict(
            self._dspy_learned_artifact(
                kind="f",
                iteration=iteration,
                rows=rows,
                split=split,
                program_path=program_path,
                program_persistence=program_persistence,
            )
        )
        source_order = (
            "identity_raw_text",
            "preference_prompt",
            "reference_state",
            "current_g_generated",
        )
        train_source_counts = {
            source: sum(
                str(getattr(row, "f_state_source", "unknown")) == source for row in trainset
            )
            for source in source_order
        }
        val_source_counts = {
            source: sum(str(getattr(row, "f_state_source", "unknown")) == source for row in valset)
            for source in source_order
        }
        artifact.update(
            {
                "f_record_source_requested": str(self.dspy_config.f_record_source),
                "f_state_sources": [
                    source for source in source_order if train_source_counts[source]
                ],
                "f_state_source_training_counts": train_source_counts,
                "f_state_source_validation_counts": val_source_counts,
                "f_training_row_count_scope": "optimizer_compile_trainset_only",
                "f_current_g_generation_executed": bool(train_source_counts["current_g_generated"]),
                "skipped_over_budget_row_count": int(skipped_over_budget),
                "compile_token_usage": {
                    "prompt_tokens": int(compile_usage.input_tokens),
                    "completion_tokens": int(compile_usage.output_tokens),
                    "total_tokens": int(compile_usage.total_tokens or 0),
                },
            }
        )
        if self._objective is not None:
            artifact["objective_executed"] = True
            artifact["objective"] = (
                self._objective.to_dict()
                if hasattr(self._objective, "to_dict")
                else dict(self._objective)
            )
        self._last_f = artifact
        return artifact

    def _train_dspy_g(
        self,
        *,
        g_init: Any,
        f: Any,
        traces: Sequence[Any],
        output_dir: Path,
        iteration: int,
    ) -> Any:
        from treepo.methods.runtime import GTrainOutcome

        scheduled_rate = self._dspy_scheduled_sampling_rate(iteration=iteration)
        current_g_program = None
        generated_states_by_trace: dict[int, Mapping[str, str]] = {}
        if scheduled_rate > 0.0:
            current_g_program = self._dspy_resolve_program(
                g_init,
                kind="g",
                fallback=self._dspy_g_program,
                create=False,
            )
            if current_g_program is not None:
                with self._dspy_lm_context(current_g_program):
                    for trace_index, trace in enumerate(traces):
                        record = TreeRecord.from_value(trace)
                        if not record.nodes:
                            continue
                        topology = binary_topology(record)
                        generated_states_by_trace[trace_index] = self._dspy_tree_states(
                            current_g_program,
                            record,
                            topology=topology,
                            g_artifact=g_init,
                        )
        applied_scheduled_rate = scheduled_rate if current_g_program is not None else 0.0
        seed_train_states = bool(self.dspy_config.seed_train_tree_states)
        seed_states_executed = False
        seeded_node_state_count = 0
        if seed_train_states:
            seed_g_program = current_g_program
            if seed_g_program is None:
                try:
                    seed_g_program = self._dspy_resolve_program(
                        g_init,
                        kind="g",
                        fallback=self._dspy_g_program,
                        create=True,
                    )
                except ImportError:
                    if self._chat_client is not None or self.predict_fn is not None:
                        seed_g_program = self._wrap_chat_as_g_program()
                    else:
                        raise
            if seed_g_program is not None:
                allow_seed_skip = self.dspy_config.truncation_policy != "error"
                with self._dspy_lm_context(seed_g_program):
                    for trace_index, trace in enumerate(traces):
                        if trace_index in generated_states_by_trace:
                            continue
                        record = TreeRecord.from_value(trace)
                        if not record.nodes:
                            continue
                        topology = binary_topology(record)
                        has_unseeded_child = any(
                            not has_explicit_node_reference(child)
                            for node in record.nodes
                            for child in topology.children(node)
                        )
                        if not has_unseeded_child:
                            continue
                        seeded = self._dspy_tree_states(
                            seed_g_program,
                            record,
                            topology=topology,
                            g_artifact=g_init,
                            allow_skip_overflow=allow_seed_skip,
                        )
                        if seeded:
                            generated_states_by_trace[trace_index] = seeded
                            seed_states_executed = True
                            seeded_node_state_count += len(seeded)
        rows = self._dspy_g_examples(
            traces,
            generated_states_by_trace=generated_states_by_trace,
            scheduled_sampling_rate=applied_scheduled_rate,
        )
        if not rows:
            raise ValueError(
                "DSPy train_g requires at least one observed node target; "
                "set optimizer='none' only for explicit inference/offline compatibility"
            )
        rows, skipped_over_budget = self._dspy_filter_or_check_training_budgets(
            kind="g", rows=rows
        )
        trainset, valset, split = self._dspy_split_examples(rows)
        f_program = self._dspy_resolve_program(
            f,
            kind="f",
            fallback=self._dspy_f_program,
            create=False,
        )
        if f_program is None and self._dspy_g_metric is None:
            if self._dspy_lm_configured() or self._dspy_module is not None:
                f_program = self._dspy_new_program("f")
                self._dspy_f_program = f_program
            elif self.predict_fn is not None or self._chat_client is not None:
                f_program = self._wrap_predict_fn_as_f_program()
        if f_program is None and self._dspy_g_metric is None:
            raise ValueError("DSPy train_g requires the current compiled f program as its judge")
        g_program = current_g_program
        if g_program is None:
            g_program = self._dspy_resolve_program(
                g_init,
                kind="g",
                fallback=self._dspy_g_program,
                create=True,
            )

        if self._dspy_g_metric is not None:
            custom_g_metric = self._dspy_g_metric

            def metric(gold: Any, pred: Any, *args: Any, **kwargs: Any) -> Any:
                with self._dspy_lm_context(f_program):
                    try:
                        params = inspect.signature(custom_g_metric).parameters
                    except (TypeError, ValueError):
                        return custom_g_metric(gold, pred, *args, **kwargs)
                    extra_names = {"f_program", "family", "target", "candidate_state"}
                    if any(name in params for name in extra_names):
                        candidate_state = _prediction_state(pred)
                        try:
                            decoded_target = self._dspy_decode_target(
                                getattr(gold, "target_json", None)
                            )
                        except (TypeError, ValueError):
                            decoded_target = None
                        available = {
                            "gold": gold,
                            "pred": pred,
                            "f_program": f_program,
                            "family": self,
                            "target": decoded_target,
                            "candidate_state": candidate_state,
                            **kwargs,
                        }
                        if args:
                            available.setdefault("trace", args[0])
                        return _invoke_supported(custom_g_metric, available)
                    return custom_g_metric(gold, pred, *args, **kwargs)
        else:

            def metric(gold: Any, pred: Any, *args: Any, **kwargs: Any) -> float:
                del args, kwargs
                candidate_state = _prediction_state(pred)
                if not candidate_state.strip():
                    return 0.0
                try:
                    if (
                        self._dspy_target_names()
                        and self.config.f_readout_mode == "per_target_section"
                    ):
                        prediction, _calls, status, _err = self._score_dspy_per_target_sections(
                            f_program,
                            candidate_state,
                            trace=None,
                            policy=self._resolve_role_prompt_policy(g_init),
                            sentinel=self._resolve_sentinel(g_init),
                        )
                        if prediction is None or status != "ok":
                            return 0.0
                    else:
                        prediction = self._dspy_apply_f(f_program, candidate_state)
                    target = self._dspy_decode_target(getattr(gold, "target_json", None))
                    distance = self._dspy_target_distance(prediction, target)
                except (TypeError, ValueError):
                    return 0.0
                weight = _finite_positive(getattr(gold, "effective_weight", 1.0), default=1.0)
                return self._dspy_weighted_reward(distance=distance, weight=weight)

        compiled, compile_usage = self._dspy_compile_with_usage(
            kind="g",
            program=g_program,
            metric=metric,
            trainset=trainset,
            valset=valset,
        )
        self._dspy_propagate_default_program_provenance(g_program, compiled)
        program_path, program_persistence = self._dspy_save_program(
            compiled,
            output_dir=Path(output_dir),
            kind="g",
            iteration=iteration,
        )
        self._dspy_g_program = compiled
        artifact = dict(
            self._dspy_learned_artifact(
                kind="g",
                iteration=iteration,
                rows=rows,
                split=split,
                program_path=program_path,
                program_persistence=program_persistence,
            )
        )
        leaf_count = sum(str(getattr(row, "role", "")) == "leaf" for row in trainset)
        recompression_count = sum(
            str(getattr(row, "role", "")) == "recompression" for row in trainset
        )
        merge_count = sum(str(getattr(row, "role", "")) == "merge" for row in trainset)
        leaf_val_count = sum(str(getattr(row, "role", "")) == "leaf" for row in valset)
        recompression_val_count = sum(
            str(getattr(row, "role", "")) == "recompression" for row in valset
        )
        merge_val_count = sum(str(getattr(row, "role", "")) == "merge" for row in valset)
        identity_target_count = sum(
            bool(getattr(row, "identity_g_target", False)) for row in trainset
        )
        target_sources = sorted(
            {str(getattr(row, "g_target_source", "unknown")) for row in trainset}
        )
        scheduled_parent_count = sum(
            str(getattr(row, "role", "")) in {"recompression", "merge"} for row in rows
        )
        scheduled_used_count = sum(
            bool(getattr(row, "used_generated_children", False)) for row in rows
        )
        scheduled_sampling = {
            "configured_rate_cap": float(self.dspy_config.g_scheduled_sampling_rate),
            "configured_rate_start": float(self.dspy_config.g_scheduled_sampling_rate_start),
            "configured_ramp_per_iter": float(self.dspy_config.g_scheduled_sampling_ramp_per_iter),
            "effective_rate": float(applied_scheduled_rate),
            "selection_seed": int(self.dspy_config.split_seed),
            "selection_method": "sha256_64_per_tree_child",
            "current_g_generation_executed": bool(generated_states_by_trace),
            "generated_node_state_count": int(
                sum(len(states) for states in generated_states_by_trace.values())
            ),
            "parent_row_count": int(scheduled_parent_count),
            "used_generated_children_row_count": int(scheduled_used_count),
        }
        artifact.update(
            {
                "g_training_call_roles": [
                    role
                    for role, count in (
                        ("leaf", leaf_count),
                        ("recompression", recompression_count),
                        ("merge", merge_count),
                    )
                    if count
                ],
                "leaf_domain_training_row_count": int(leaf_count),
                "recompression_training_row_count": int(recompression_count),
                "merge_domain_training_row_count": int(merge_count),
                "leaf_domain_validation_row_count": int(leaf_val_count),
                "recompression_validation_row_count": int(recompression_val_count),
                "merge_domain_validation_row_count": int(merge_val_count),
                "g_training_row_count_scope": "optimizer_compile_trainset_only",
                "identity_g_target_row_count": int(identity_target_count),
                "g_target_sources": target_sources,
                "g_target_source": (target_sources[0] if len(target_sources) == 1 else "mixed"),
                "scheduled_sampling_rate": float(applied_scheduled_rate),
                "scheduled_sampling_parent_row_count": int(scheduled_parent_count),
                "scheduled_sampling_used_generated_children_row_count": int(scheduled_used_count),
                "g_scheduled_sampling": scheduled_sampling,
                "seed_train_tree_states": bool(seed_train_states),
                "seed_train_tree_states_executed": bool(seed_states_executed),
                "seeded_node_state_count": int(seeded_node_state_count),
                "skipped_over_budget_row_count": int(skipped_over_budget),
                "compile_token_usage": {
                    "prompt_tokens": int(compile_usage.input_tokens),
                    "completion_tokens": int(compile_usage.output_tokens),
                    "total_tokens": int(compile_usage.total_tokens or 0),
                },
                "g_training_role_evidence_source": "dspy_compiler_mixed_examples",
                "same_g_across_node_roles": True,
                "reduce_g_is_derived": True,
                "compile_status": "success",
                "update_performed": True,
                # Compiling over both call domains is optimizer support, not a
                # faithful witness of universal state-level C3 closure.
                "universal_c3_established": False,
            }
        )
        if self._objective is not None:
            artifact["objective_executed"] = True
            artifact["objective"] = (
                self._objective.to_dict()
                if hasattr(self._objective, "to_dict")
                else dict(self._objective)
            )
        self._last_g = artifact
        return GTrainOutcome(
            artifact=artifact,
            update_performed=True,
            reason="dspy_optimizer_compile_saved_nonempty_trainset",
        )

    def _dspy_active_role_policy(self, g: Any = None) -> RolePromptPolicy | None:
        raw_policy = None
        if isinstance(g, Mapping) and g.get("role_prompt_policy") is not None:
            raw_policy = g.get("role_prompt_policy")
        elif self.dspy_config.role_prompt_policy is not None:
            raw_policy = self.dspy_config.role_prompt_policy
        if raw_policy is None:
            return None
        policy = RolePromptPolicy.from_value(raw_policy)
        if self.config.section_headers and not policy.section_headers:
            policy = replace(policy, section_headers=tuple(self.config.section_headers))
        if self.config.section_target_map and not policy.section_target_map:
            policy = replace(policy, section_target_map=dict(self.config.section_target_map))
        return policy

    def _wrap_predict_fn_as_f_program(self) -> Any:
        def _predict_f_state(
            *, state: str, tree: Any = None, target_name: str | None = None
        ) -> Any:
            from treepo.methods.llm import _TextOnlyTree

            proxy = _TextOnlyTree(
                state,
                metadata=getattr(tree, "metadata", None) if tree is not None else None,
            )
            sys_prompt = str(
                (self.config.per_target_system_prompts or {}).get(str(target_name or ""))
                or self.config.system_prompt
            )
            if target_name and (self.config.per_target_prompt_templates or {}).get(target_name):
                tmpl = str(self.config.per_target_prompt_templates[target_name])
                prompt = tmpl.format(
                    text=state,
                    target_name=target_name,
                    dimension=target_name,
                    supervised_examples="",
                    f_supervised_examples="",
                    g_supervised_examples="",
                    metadata_json=json.dumps(
                        dict(getattr(tree, "metadata", None) or {}),
                        sort_keys=True,
                        default=str,
                    ),
                )
            else:
                prompt = self.render_prompt(proxy, allow_legacy_slice=False)
            if self._chat_client is not None:
                res = self._invoke_chat(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=int(self.config.max_tokens),
                )
                return res.text
            return self._call_predict_fn(prompt=prompt, tree=proxy)

        return _predict_f_state

    def _wrap_chat_as_g_program(self) -> Any:
        instructions = self._dspy_signature_instructions("g")

        def _predict_g_state(*, prompt: str) -> str:
            if self._chat_client is not None:
                res = self._invoke_chat(
                    [
                        {"role": "system", "content": instructions},
                        {"role": "user", "content": str(prompt)},
                    ],
                    max_tokens=int(self._effective_max_completion_tokens()),
                )
                return str(res.text or "").strip()
            if self.predict_fn is not None:
                return str(self._call_predict_fn(prompt=str(prompt), tree=None) or "").strip()
            raise RuntimeError("No chat_client or predict_fn available for zero-shot g seeding")

        return _predict_g_state

    def _score_roots_with_dspy(
        self,
        *,
        f: Any,
        g: Any,
        trees: Sequence[Any],
    ) -> list[Any | None] | None:
        f_program = self._dspy_resolve_program(
            f,
            kind="f",
            fallback=self._dspy_f_program,
            create=False,
        )
        is_identity_g = _is_identity_g_artifact(g)
        g_program = self._dspy_resolve_program(
            g,
            kind="g",
            fallback=self._dspy_g_program,
            create=False,
        )
        if (
            g_program is None
            and not is_identity_g
            and g is None
            and self.dspy_config.optimizer != "none"
            and (
                bool(self.dspy_config.seed_train_tree_states)
                or self._dspy_budget_enabled()
                or self.dspy_config.role_prompt_policy is not None
            )
            and (
                self._dspy_lm_configured()
                or self._dspy_module is not None
                or self._chat_client is not None
            )
        ):
            # At iter_00 (before train_g runs) under g_mode="learned", use the
            # uncompiled zero-shot g program rather than bypassing with raw
            # full-document identity text (which can overflow lm_context_window_tokens
            # and does not measure the zero-shot C-Tree baseline).
            try:
                g_program = self._dspy_new_program("g")
            except ImportError:
                if self._chat_client is not None:
                    g_program = self._wrap_chat_as_g_program()
        if f_program is None:
            if g_program is not None and (
                self.predict_fn is not None or self._chat_client is not None
            ):
                f_program = self._wrap_predict_fn_as_f_program()
            else:
                return None

        tree_list = list(trees or ())
        if not tree_list:
            self._record_eval_traces([], [], g=g)
            return []

        sentinel = self._resolve_sentinel(g)
        recomp_rounds = self._resolve_recompression_rounds(g)
        active_policy = self._dspy_active_role_policy(g)
        policy = active_policy or self._resolve_role_prompt_policy(g)
        section_headers = tuple(policy.section_headers or self.config.section_headers or ())
        refusal_pattern = self.config.meta_refusal_pattern
        enable_refusal = bool(self.config.enable_meta_refusal_guard)
        max_refusal_retries = max(0, int(self.config.max_refusal_retries))
        redacted_lm = {
            k: v
            for k, v in dict(self.dspy_config.lm_config or {}).items()
            if k not in {"api_key", "lm", "current_lm"}
        }
        cfg_digest = tree_config_digest(
            {
                "family": self.name,
                "model": self.config.model,
                "f_sha": f.get("program_sha256") if isinstance(f, Mapping) else None,
                "g_sha": g.get("program_sha256") if isinstance(g, Mapping) else None,
                "f_program_state_digest": _program_state_digest(f_program),
                "g_program_state_digest": _program_state_digest(g_program),
                "f_signature_instructions": self._dspy_signature_instructions("f"),
                "g_signature_instructions": self._dspy_signature_instructions("g"),
                "system_prompt": str(self.config.system_prompt),
                "prompt_template": str(self.config.prompt_template),
                "per_target_system_prompts": dict(self.config.per_target_system_prompts or {}),
                "per_target_prompt_templates": dict(self.config.per_target_prompt_templates or {}),
                "role_prompt_policy": asdict(policy),
                "lm_config": redacted_lm,
                "default_extra_body": dict(self.config.default_extra_body or {}),
                "temperature": float(self.config.temperature),
                "max_tokens": int(self.config.max_tokens),
                "max_completion_tokens": self.dspy_config.max_completion_tokens,
                "recompression_rounds": recomp_rounds,
                "sentinel": sentinel,
                "target_names": list(self._dspy_target_names()),
                "target_oracle_ids": list(self.dspy_config.target_oracle_ids),
                "f_readout_mode": self.config.f_readout_mode,
                "section_headers": list(section_headers),
                "root_target_partial": bool(self.dspy_config.root_target_partial),
                "min_score": self.config.min_score,
                "max_score": self.config.max_score,
                "target_min": self.dspy_config.target_min,
                "target_max": self.dspy_config.target_max,
                "enable_meta_refusal_guard": enable_refusal,
                "meta_refusal_pattern": refusal_pattern,
                "max_refusal_retries": max_refusal_retries,
            }
        )

        skip_eval_overflow = self.dspy_config.truncation_policy == "skip_overflow"

        def _run_g_prompt(prompt: str, *, label: str) -> CallExecutionOutcome:
            if self._dspy_budget_enabled() and skip_eval_overflow:
                tok = self._dspy_count_tokens(prompt)
                avail = self._dspy_available_input_tokens()
                if tok > avail:
                    return CallExecutionOutcome(
                        text="",
                        status="context_overflow",
                        error=(
                            f"input exceeds lm_context_window_tokens for {label} "
                            f"({tok} > {avail})"
                        ),
                    )
            else:
                self._dspy_assert_input_budget(label=label, fields={"prompt": prompt})
            started = time.perf_counter()
            total_usage = TokenUsage()
            retries = 0
            current_prompt = prompt
            last_state = ""
            try:
                for attempt in range(max_refusal_retries + 1):
                    target_g = self._dspy_role_matched_g_program(g_program, current_prompt)
                    raw, call_usage = self._dspy_invoke_with_usage(
                        target_g, lambda p=current_prompt, prog=target_g: _invoke_program(prog, prompt=p)
                    )
                    total_usage = _sum_token_usage(total_usage, call_usage)
                    state = _prediction_state(raw)
                    last_state = state
                    if not state:
                        return CallExecutionOutcome(
                            text="",
                            usage=total_usage,
                            latency_ms=(time.perf_counter() - started) * 1000.0,
                            meta_refusal_retries=retries,
                            status="g_error",
                            error=f"empty_g_state:{label}",
                        )
                    refused = enable_refusal and is_meta_refusal(state, refusal_pattern)
                    if not refused:
                        return CallExecutionOutcome(
                            text=state,
                            usage=total_usage,
                            latency_ms=(time.perf_counter() - started) * 1000.0,
                            meta_refusal_detected=False,
                            meta_refusal_retries=retries,
                            status="ok",
                            error=None,
                        )
                    if attempt < max_refusal_retries:
                        retries += 1
                        self._on_refusal_retry(1)
                        current_prompt = f"{prompt}\n\n{policy.refusal_correction_prompt}"
                        if self._dspy_budget_enabled() and skip_eval_overflow:
                            tok = self._dspy_count_tokens(current_prompt)
                            avail = self._dspy_available_input_tokens()
                            if tok > avail:
                                return CallExecutionOutcome(
                                    text=last_state,
                                    usage=total_usage,
                                    latency_ms=(time.perf_counter() - started) * 1000.0,
                                    meta_refusal_detected=True,
                                    meta_refusal_retries=retries,
                                    status="context_overflow",
                                    error=(
                                        f"refusal correction exceeds lm_context_window_tokens "
                                        f"({tok} > {avail})"
                                    ),
                                )
                        else:
                            self._dspy_assert_input_budget(
                                label=f"{label} (refusal correction)",
                                fields={"prompt": current_prompt},
                            )
                return CallExecutionOutcome(
                    text=last_state,
                    usage=total_usage,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    meta_refusal_detected=True,
                    meta_refusal_retries=retries,
                    status="meta_refusal",
                    error="meta_refusal_detected",
                )
            except (TypeError, ValueError) as exc:
                return CallExecutionOutcome(
                    text="",
                    usage=total_usage,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    meta_refusal_retries=retries,
                    status="g_error",
                    error=str(exc),
                )
            except Exception as exc:
                if skip_eval_overflow and is_context_overflow_exception(exc):
                    return CallExecutionOutcome(
                        text="",
                        usage=total_usage,
                        latency_ms=(time.perf_counter() - started) * 1000.0,
                        meta_refusal_retries=retries,
                        status="context_overflow",
                        error=str(exc),
                    )
                raise

        def leaf_fn(_idx: int, node: Any, trace: Any) -> CallExecutionOutcome:
            is_singleton_doc = bool(node.total_chunks == 1 and node.is_root)
            raw_text = str(node.text or "")
            if not raw_text and is_singleton_doc:
                raw_text = _trace_text(trace)
            if g_program is None:
                return CallExecutionOutcome(text=raw_text, bypass="identity")
            if not raw_text.strip() and not is_singleton_doc:
                if sentinel:
                    return CallExecutionOutcome(text=str(sentinel), bypass="empty_leaf_sentinel")
                raw_text = ""
            return _run_g_prompt(
                leaf_prompt(
                    raw_text,
                    role_prompt_policy=active_policy,
                    sentinel=sentinel,
                    chunk_index=int(node.chunk_index),
                    total_chunks=max(1, int(node.total_chunks)),
                ),
                label=f"g program input for node {node.node_id}",
            )

        def merge_fn(_idx: int, node: Any, left: str, right: str, _trace: Any) -> CallExecutionOutcome:
            if g_program is None:
                parts = [p for p in (left, right) if str(p or "").strip()]
                return CallExecutionOutcome(text="\n".join(parts), bypass="identity_concat")
            if not left.strip() or not right.strip():
                return CallExecutionOutcome(
                    text="",
                    status="g_error",
                    error=f"missing_child_state_for_merge:{node.node_id}",
                )
            return _run_g_prompt(
                merge_prompt(
                    left,
                    right,
                    role_prompt_policy=active_policy,
                    sentinel=sentinel,
                ),
                label=f"g program input for node {node.node_id}",
            )

        def recompress_fn(
            _idx: int,
            node: Any,
            summary: str,
            _round_idx: int,
            _trace: Any,
        ) -> CallExecutionOutcome:
            if g_program is None:
                return CallExecutionOutcome(text=summary, bypass="identity")
            if not summary.strip():
                return CallExecutionOutcome(
                    text="",
                    status="g_error",
                    error=f"empty_state_for_recompression:{node.node_id}",
                )
            return _run_g_prompt(
                merge_prompt(
                    summary,
                    None,
                    role_prompt_policy=active_policy,
                    sentinel=sentinel,
                ),
                label=f"g program input for node {node.node_id}",
            )

        def readout_fn(
            _idx: int,
            trace: Any,
            root_state: str,
            nodes: Sequence[NodeCallTrace],
        ) -> tuple[Any, list[dict[str, Any]], str, str | None]:
            if g_program is None:
                effective_state = _trace_text(trace) or root_state
            else:
                effective_state = root_state
            if any(n.status == "context_overflow" for n in nodes):
                err = next((n.error for n in nodes if n.error), "input exceeds lm_context_window_tokens")
                return None, [], "context_overflow", err
            if any(n.status == "g_error" for n in nodes) or not effective_state.strip():
                err = next((n.error for n in nodes if n.error), "empty_root_state")
                return None, [], "g_error", err
            if any(n.status == "meta_refusal" for n in nodes):
                return None, [], "meta_refusal", "meta_refusal_detected"
            if self._dspy_budget_enabled() and skip_eval_overflow:
                tok = self._dspy_count_tokens(effective_state)
                avail = self._dspy_available_input_tokens()
                if tok > avail:
                    return (
                        None,
                        [],
                        "context_overflow",
                        f"f program input exceeds lm_context_window_tokens ({tok} > {avail})",
                    )
            names = self._dspy_target_names()
            if names and self.config.f_readout_mode == "per_target_section":
                return self._score_dspy_per_target_sections(
                    f_program,
                    effective_state,
                    trace=trace,
                    policy=policy,
                    sentinel=sentinel,
                )
            if not names and sentinel and is_no_mention(effective_state, sentinel):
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
                        }
                    ],
                    "abstain",
                    None,
                )
            started = time.perf_counter()
            try:
                pred, f_usage = self._dspy_invoke_with_usage(
                    f_program, lambda: self._dspy_apply_f(f_program, effective_state, tree=trace)
                )
                latency_ms = (time.perf_counter() - started) * 1000.0
                return (
                    pred,
                    [
                        {
                            "target": "joint" if names else "scalar",
                            "prompt_tokens": int(f_usage.input_tokens),
                            "completion_tokens": int(f_usage.output_tokens),
                            "total_tokens": int(f_usage.total_tokens or 0),
                            "cached_input_tokens": int(f_usage.cached_input_tokens),
                            "reasoning_tokens": int(f_usage.reasoning_tokens),
                            "latency_ms": latency_ms,
                        }
                    ],
                    "ok",
                    None,
                )
            except (TypeError, ValueError) as exc:
                return (
                    None,
                    [
                        {
                            "target": "joint" if names else "scalar",
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "cached_input_tokens": 0,
                            "reasoning_tokens": 0,
                            "latency_ms": (time.perf_counter() - started) * 1000.0,
                            "error": str(exc),
                        }
                    ],
                    "parse_error",
                    str(exc),
                )
            except Exception as exc:
                if skip_eval_overflow and is_context_overflow_exception(exc):
                    return (
                        None,
                        [],
                        "context_overflow",
                        str(exc),
                    )
                raise

        traces = execute_llm_trees(
            tree_list,
            leaf_fn=leaf_fn,
            merge_fn=merge_fn,
            recompress_fn=recompress_fn if (recomp_rounds > 0 or g_program is not None) else None,
            readout_fn=readout_fn,
            max_concurrency=int(self.config.max_concurrency),
            max_in_flight_docs=int(self.config.max_in_flight_docs),
            recompression_rounds=recomp_rounds,
            no_mention_sentinel=sentinel if g_program is not None else None,
            section_headers=section_headers,
            token_count_fn=self._dspy_token_count_fn,
            trace_checkpoint_path=self.config.trace_checkpoint_path,
            config_digest=cfg_digest,
        )
        self._record_eval_traces(traces, tree_list, g=g)
        return [trace.prediction for trace in traces]

    def _score_dspy_per_target_sections(
        self,
        f_program: Any,
        root_state: str,
        *,
        trace: Any,
        policy: Any,
        sentinel: str | None,
    ) -> tuple[Any, list[dict[str, Any]], str, str | None]:
        names = self._dspy_target_names()
        all_headers = tuple(
            policy.section_headers
            or self.config.section_headers
            or tuple(self.config.section_target_map.get(n, n.upper()) for n in names)
        )
        section_map = dict(policy.section_target_map or self.config.section_target_map or {})
        out: dict[str, float | None] = {}
        call_records: list[dict[str, Any]] = []
        any_header_present = has_any_section_header(root_state, all_headers)
        accepts_target_name = _accepts_explicit_param(f_program, "target_name")
        accepts_tree = _accepts_explicit_param(f_program, "tree")
        for target_name in names:
            header = section_map.get(target_name, target_name.upper())
            extracted = extract_section(root_state, header, all_headers)
            header_missing_fallback = False
            if not extracted:
                if (
                    sentinel
                    and is_no_mention(root_state, sentinel)
                    and self.dspy_config.root_target_partial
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
                if self.dspy_config.root_target_partial and (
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
                section_text = str(root_state)
                header_missing_fallback = True
            else:
                section_text = extracted
                if (
                    sentinel
                    and is_no_mention(section_text, sentinel)
                    and self.dspy_config.root_target_partial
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
            call_kwargs: dict[str, Any] = {"state": section_text}
            if accepts_target_name:
                call_kwargs["target_name"] = target_name
            else:
                per_sys = str(
                    (self.config.per_target_system_prompts or {}).get(target_name) or ""
                ).strip()
                per_tmpl = str(
                    (self.config.per_target_prompt_templates or {}).get(target_name) or ""
                ).strip()
                if per_sys or per_tmpl:
                    rendered = (
                        per_tmpl.format(
                            text=section_text,
                            target_name=target_name,
                            dimension=target_name,
                            supervised_examples="",
                            f_supervised_examples="",
                            g_supervised_examples="",
                            metadata_json=json.dumps(
                                dict(getattr(trace, "metadata", None) or {}),
                                sort_keys=True,
                                default=str,
                            ),
                        )
                        if per_tmpl
                        else section_text
                    )
                    call_kwargs["state"] = f"{per_sys}\n\n{rendered}" if per_sys else rendered
                elif len(names) > 1:
                    call_kwargs["state"] = f"Target dimension: {target_name}\n\n{section_text}"
            if accepts_tree:
                call_kwargs["tree"] = trace
            started = time.perf_counter()
            try:
                raw, sec_usage = self._dspy_invoke_with_usage(
                    f_program,
                    lambda kw=call_kwargs: _invoke_program(f_program, **kw),
                )
            except Exception as exc:
                if (
                    self.dspy_config.truncation_policy == "skip_overflow"
                    and is_context_overflow_exception(exc)
                ):
                    return None, call_records, "context_overflow", str(exc)
                raise
            raw_scalar = (
                raw["prediction_json"]
                if isinstance(raw, Mapping) and "prediction_json" in raw
                else getattr(raw, "prediction_json", raw)
            )
            val = self._parse_scalar_prediction(raw_scalar)
            if val is None and isinstance(raw, Mapping) and target_name in raw:
                val = self._vector_number(raw[target_name])
            if val is not None:
                if self.config.target_min is not None and val < float(self.config.target_min):
                    val = None
                elif self.config.target_max is not None and val > float(self.config.target_max):
                    val = None
            out[target_name] = val
            rec_entry: dict[str, Any] = {
                "target": target_name,
                "section_header": header,
                "prompt_tokens": int(sec_usage.input_tokens),
                "completion_tokens": int(sec_usage.output_tokens),
                "total_tokens": int(sec_usage.total_tokens or 0),
                "cached_input_tokens": int(sec_usage.cached_input_tokens),
                "reasoning_tokens": int(sec_usage.reasoning_tokens),
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
            if header_missing_fallback:
                rec_entry["section_header_missing"] = True
            call_records.append(rec_entry)
        if self.dspy_config.root_target_partial:
            valid = any(v is not None for v in out.values())
            return (out if valid else None), call_records, ("ok" if valid else "abstain"), None
        if any(v is None for v in out.values()):
            return None, call_records, "parse_error", "missing_target_coordinate"
        return {k: float(v) for k, v in out.items() if v is not None}, call_records, "ok", None

    def _validate_dspy_artifact(self, *, kind: str, artifact: Any) -> bool:
        if not isinstance(artifact, Mapping) or not artifact.get("program_path"):
            return False
        trained = str(artifact.get("trained") or kind)
        if trained != str(kind):
            raise ValueError(f"DSPy artifact trained={trained!r} cannot be used as {kind!r}")
        self._dspy_validate_artifact_contract(artifact, kind=kind)
        path = Path(str(artifact["program_path"]))
        if not path.exists():
            raise RuntimeError(f"DSPy {kind} program artifact does not exist: {path}")
        expected_digest = artifact.get("program_sha256")
        if expected_digest is not None and str(expected_digest) != _path_sha256(path):
            raise RuntimeError(f"DSPy {kind} program artifact digest mismatch: {path}")
        self._dspy_resolve_program(artifact, kind=kind, fallback=None, create=False)
        return True

    def _dspy_f_examples(self, traces: Sequence[Any], *, g: Any) -> list[Any]:
        return self._dspy_f_record_examples(traces, g=g)

    def _dspy_g_examples(
        self,
        traces: Sequence[Any],
        *,
        generated_states_by_trace: Mapping[int, Mapping[str, str]] | None = None,
        scheduled_sampling_rate: float = 0.0,
    ) -> list[Any]:
        records = g_training_records(
            traces,
            config=self.dspy_config,
            parse_target=self._parse_target,
            generated_states_by_trace=generated_states_by_trace,
            scheduled_sampling_rate=scheduled_sampling_rate,
            scheduled_sampling_seed=int(self.dspy_config.split_seed),
        )
        return [self._dspy_record_example(row) for row in records]

    def _dspy_scheduled_sampling_rate(self, *, iteration: int) -> float:
        cap = float(self.dspy_config.g_scheduled_sampling_rate)
        if cap <= 0.0:
            return 0.0
        start = float(self.dspy_config.g_scheduled_sampling_rate_start)
        ramp = float(self.dspy_config.g_scheduled_sampling_ramp_per_iter)
        if start <= 0.0 and ramp <= 0.0:
            return cap
        rate = start + max(0, int(iteration)) * ramp
        return float(min(cap, max(0.0, rate)))

    def _dspy_budget_enabled(self) -> bool:
        return self.dspy_config.lm_context_window_tokens is not None

    def _dspy_effective_completion_budget(self) -> int:
        if self.dspy_config.max_completion_tokens is not None:
            return int(self.dspy_config.max_completion_tokens)
        lm_max = (self.dspy_config.lm_config or {}).get("max_tokens")
        if lm_max is not None:
            return max(0, int(lm_max))
        return 0

    def _dspy_effective_overhead_budget(self) -> int:
        if self.dspy_config.prompt_template_overhead_tokens is not None:
            return int(self.dspy_config.prompt_template_overhead_tokens)
        return 0

    def _dspy_available_input_tokens(self) -> int:
        if not self._dspy_budget_enabled():
            raise RuntimeError("DSPy no-truncation budget is not configured")
        context = int(self.dspy_config.lm_context_window_tokens)
        completion = self._dspy_effective_completion_budget()
        overhead = self._dspy_effective_overhead_budget()
        available = context - completion - overhead
        if available <= 0:
            raise RuntimeError(
                "DSPy available input budget is non-positive: "
                f"lm_context_window_tokens={context} - "
                f"completion_budget={completion} - "
                f"prompt_template_overhead_tokens={overhead} = {available}"
            )
        return available

    def _dspy_count_tokens(self, text: Any) -> int:
        rendered = str(text or "")
        counter = self._dspy_token_count_fn
        if counter is None:
            # Portable conservative proxy for ordinary byte-backed subword
            # tokenizers. It intentionally counts bytes rather than using the
            # common chars/4 estimate. Exact model-tokenizer parity requires
            # an injected token_count_fn and is disclosed separately below.
            return len(rendered.encode("utf-8"))
        count = counter(rendered)
        if isinstance(count, bool):
            raise TypeError("DSPy token_count_fn must return a non-negative integer")
        try:
            parsed = int(count)
        except (TypeError, ValueError) as exc:
            raise TypeError("DSPy token_count_fn must return a non-negative integer") from exc
        if parsed < 0 or isinstance(count, float) and not float(count).is_integer():
            raise ValueError("DSPy token_count_fn must return a non-negative integer")
        return parsed

    def _dspy_assert_input_budget(
        self,
        *,
        label: str,
        fields: Mapping[str, Any],
    ) -> None:
        if not self._dspy_budget_enabled():
            return
        counts = {str(name): self._dspy_count_tokens(value) for name, value in fields.items()}
        total = int(sum(counts.values()))
        available = self._dspy_available_input_tokens()
        if total > available:
            raise RuntimeError(
                f"DSPy no-truncation budget failed for {label}: actual "
                f"input/demo-output tokens={total}, available input "
                f"budget={available} (lm_context_window_tokens="
                f"{self.dspy_config.lm_context_window_tokens} - "
                f"max_completion_tokens={self._dspy_effective_completion_budget()} - "
                "prompt_template_overhead_tokens="
                f"{self._dspy_effective_overhead_budget()}); "
                f"field_counts={counts}"
            )

    def _dspy_row_budget_fields(self, *, kind: str, row: Any) -> dict[str, Any]:
        values = row.toDict() if callable(getattr(row, "toDict", None)) else dict(row)
        if kind == "f":
            return {
                "state": values.get("state", ""),
                "prediction_json_demo_output": values.get("prediction_json", ""),
            }
        if kind == "g":
            return {
                "prompt": values.get("prompt", ""),
                "state_demo_output": values.get("state", ""),
            }
        raise ValueError(f"unknown DSPy budget kind: {kind!r}")

    def _dspy_check_training_budgets(
        self,
        *,
        kind: str,
        rows: Sequence[Any],
    ) -> None:
        if not self._dspy_budget_enabled():
            return
        for index, row in enumerate(rows):
            fields = self._dspy_row_budget_fields(kind=kind, row=row)
            self._dspy_assert_input_budget(
                label=f"{kind} training record {index}",
                fields=fields,
            )

    def _dspy_filter_or_check_training_budgets(
        self,
        *,
        kind: str,
        rows: Sequence[Any],
    ) -> tuple[list[Any], int]:
        if not self._dspy_budget_enabled():
            return list(rows), 0
        skip_overflow = self.dspy_config.truncation_policy == "skip_overflow" or (
            bool(self.dspy_config.seed_train_tree_states)
            and self.dspy_config.truncation_policy != "error"
        )
        if not skip_overflow:
            self._dspy_check_training_budgets(kind=kind, rows=rows)
            return list(rows), 0
        available = self._dspy_available_input_tokens()
        kept: list[Any] = []
        skipped = 0
        for row in rows:
            fields = self._dspy_row_budget_fields(kind=kind, row=row)
            total = sum(self._dspy_count_tokens(value) for value in fields.values())
            if total > available:
                skipped += 1
            else:
                kept.append(row)
        if skipped > 0:
            warnings.warn(
                f"DSPy train_{kind} skipped {skipped} over-budget training row(s) "
                f"exceeding available input budget of {available} tokens "
                f"(lm_context_window_tokens={self.dspy_config.lm_context_window_tokens}).",
                RuntimeWarning,
                stacklevel=3,
            )
        if not kept:
            raise ValueError(
                f"DSPy train_{kind} skipped all {skipped} training row(s) because "
                f"every row exceeded available input budget of {available} tokens"
            )
        return kept, skipped

    def _dspy_budget_artifact(self) -> Mapping[str, Any]:
        if not self._dspy_budget_enabled():
            return {"enabled": False}
        return {
            "enabled": True,
            "leaf_size_tokens": (
                None
                if self.dspy_config.leaf_size_tokens is None
                else int(self.dspy_config.leaf_size_tokens)
            ),
            "lm_context_window_tokens": int(self.dspy_config.lm_context_window_tokens),
            "max_completion_tokens": (
                None
                if self.dspy_config.max_completion_tokens is None
                else int(self.dspy_config.max_completion_tokens)
            ),
            "prompt_template_overhead_tokens": (
                None
                if self.dspy_config.prompt_template_overhead_tokens is None
                else int(self.dspy_config.prompt_template_overhead_tokens)
            ),
            "available_input_tokens": self._dspy_available_input_tokens(),
            "truncation_policy": self.dspy_config.truncation_policy,
            "coverage": "per_training_record_and_direct_program_input",
            "compiled_demo_stack_verified": False,
            "absolute_prompt_fit_guarantee": False,
            "overhead_reservation_semantics": (
                "prompt_template_overhead_tokens must conservatively cover "
                "signature rendering and any optimizer-selected demo stack; "
                "treepo cannot inspect every provider/compiler-rendered prompt"
            ),
            "token_count_method": (
                "injected_exact_counter"
                if self._dspy_token_count_fn is not None
                else "conservative_utf8_byte_count_proxy"
            ),
        }

    def _dspy_target_distance(self, prediction: Any, target: Any) -> float:
        names = self._dspy_target_names()
        allow_partial = bool(
            getattr(self.dspy_config, "root_target_partial", False)
            or getattr(self.dspy_config, "node_target_partial", False)
        )
        if (
            allow_partial
            and names
            and isinstance(target, Mapping)
            and any(target.get(name) is None for name in names)
        ):
            if not isinstance(prediction, Mapping):
                raise ValueError("named-vector prediction must be a mapping")
            observed = [name for name in names if target.get(name) is not None]
            if not observed:
                raise ValueError("target has no observed coordinates")
            total = 0.0
            for name in observed:
                pred_val = prediction.get(name)
                if pred_val is None:
                    raise ValueError(f"prediction missing observed target coordinate {name!r}")
                total += abs(float(pred_val) - float(target[name]))
            return float(total)
        return oracle_vector_l1(
            prediction,
            target,
            target_names=names,
        )

    def _dspy_f_metric(self, gold: Any, pred: Any, *args: Any, **kwargs: Any) -> float:
        del args, kwargs
        try:
            prediction = self._parse_prediction(pred)
            target = self._dspy_decode_target(getattr(gold, "target_json", None))
            distance = self._dspy_target_distance(prediction, target)
        except (TypeError, ValueError):
            return 0.0
        weight = _finite_positive(getattr(gold, "effective_weight", 1.0), default=1.0)
        return self._dspy_weighted_reward(distance=distance, weight=weight)

    def _dspy_apply_f(self, program: Any, state: str, *, tree: Any = None) -> Any:
        self._dspy_assert_input_budget(
            label="f program input",
            fields={"state": state},
        )
        call_values: dict[str, Any] = {"state": state}
        if _accepts_explicit_param(program, "prompt"):
            from treepo.methods.llm import _TextOnlyTree

            proxy = _TextOnlyTree(
                state,
                metadata=getattr(tree, "metadata", None) if tree is not None else None,
            )
            call_values["prompt"] = self.render_prompt(proxy)
        if tree is not None and _accepts_explicit_param(program, "tree"):
            call_values["tree"] = tree
        with self._dspy_lm_context(program):
            raw = _invoke_program(program, **call_values)
        prediction = self._parse_prediction(raw)
        if prediction is None:
            raise ValueError("current DSPy f program returned no valid prediction")
        return prediction

    def _dspy_tree_states(
        self,
        g_program: Any,
        record: TreeRecord,
        *,
        topology: BinaryTopology,
        g_artifact: Any = None,
        allow_skip_overflow: bool = False,
    ) -> dict[str, str]:
        cache: dict[str, str] = {}
        active_policy = self._dspy_active_role_policy(g_artifact)
        policy = active_policy or self._resolve_role_prompt_policy(g_artifact)
        sentinel = self._resolve_sentinel(g_artifact)
        section_headers = tuple(policy.section_headers or self.config.section_headers or ())
        refusal_pattern = self.config.meta_refusal_pattern
        enable_refusal = bool(self.config.enable_meta_refusal_guard)
        max_refusal_retries = max(0, int(self.config.max_refusal_retries))
        leaf_nodes = sorted(
            (n for n in record.nodes if not topology.children(n)),
            key=lambda n: (0 if n.position is None else int(n.position), str(n.node_id)),
        )
        leaf_positions = {str(n.node_id): idx for idx, n in enumerate(leaf_nodes)}
        total_leaves = max(1, len(leaf_nodes))

        def _invoke_g(prompt: str, *, label: str) -> str:
            if self._dspy_budget_enabled():
                if allow_skip_overflow:
                    tok = self._dspy_count_tokens(prompt)
                    avail = self._dspy_available_input_tokens()
                    if tok > avail:
                        warnings.warn(
                            f"DSPy seeding skipped over-budget node ({label}): "
                            f"prompt tokens={tok} > available={avail}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        return ""
                else:
                    self._dspy_assert_input_budget(label=label, fields={"prompt": prompt})
            current_prompt = prompt
            last_state = ""
            for attempt in range(max_refusal_retries + 1):
                with self._dspy_lm_context(g_program):
                    target_g = self._dspy_role_matched_g_program(g_program, current_prompt)
                    state = _prediction_state(_invoke_program(target_g, prompt=current_prompt))
                last_state = state
                if not state:
                    return ""
                if not (enable_refusal and is_meta_refusal(state, refusal_pattern)):
                    return state
                if attempt < max_refusal_retries:
                    self._on_refusal_retry(1)
                    current_prompt = f"{prompt}\n\n{policy.refusal_correction_prompt}"
                    if self._dspy_budget_enabled() and not allow_skip_overflow:
                        self._dspy_assert_input_budget(
                            label=f"{label} (refusal correction)",
                            fields={"prompt": current_prompt},
                        )
            return last_state

        def reduce_node(node: Any) -> str:
            node_id = str(node.node_id)
            if node_id in cache:
                return cache[node_id]
            children = topology.children(node)
            if not children:
                raw_text = str(node.text or "")
                is_singleton_root = len(record.nodes) == 1
                if not raw_text.strip() and not is_singleton_root and sentinel:
                    cache[node_id] = str(sentinel)
                    return cache[node_id]
                prompt = leaf_prompt(
                    raw_text,
                    role_prompt_policy=active_policy,
                    sentinel=sentinel,
                    chunk_index=leaf_positions.get(node_id, 0),
                    total_chunks=total_leaves,
                )
                state = _invoke_g(prompt, label=f"g program input for node {node_id}")
            else:
                child_states = [reduce_node(child) for child in children]
                if any(not s for s in child_states):
                    if allow_skip_overflow:
                        cache[node_id] = ""
                        return ""
                    raise ValueError(
                        f"DSPy g returned an empty child state for node {node_id!r}"
                    )
                if len(child_states) == 2 and sentinel:
                    bypassed = try_sentinel_merge_bypass(
                        child_states[0],
                        child_states[1],
                        sentinel=sentinel,
                        section_headers=section_headers,
                    )
                    if bypassed is not None:
                        cache[node_id] = bypassed[0]
                        return bypassed[0]
                prompt = merge_prompt(
                    child_states[0],
                    child_states[1] if len(child_states) > 1 else None,
                    role_prompt_policy=active_policy,
                    sentinel=sentinel,
                )
                state = _invoke_g(prompt, label=f"g program input for node {node_id}")
            if not state:
                if allow_skip_overflow:
                    cache[node_id] = ""
                    return ""
                raise ValueError(f"DSPy g returned an empty state for node {node_id!r}")
            cache[node_id] = state
            return state

        with self._dspy_lm_context(g_program):
            reduce_node(topology.root)
        return {k: v for k, v in cache.items() if v} if allow_skip_overflow else cache

    def _dspy_reduce_tree(self, g_program: Any, trace: Any) -> str:
        record = TreeRecord.from_value(trace)
        active_policy = self._dspy_active_role_policy()
        sentinel = self._resolve_sentinel(None)
        if not record.nodes:
            prompt = leaf_prompt(
                _trace_text(trace),
                role_prompt_policy=active_policy,
                sentinel=sentinel,
            )
            self._dspy_assert_input_budget(
                label="g program input for node-less trace",
                fields={"prompt": prompt},
            )
            with self._dspy_lm_context(g_program):
                return _prediction_state(_invoke_program(g_program, prompt=prompt))
        topology = binary_topology(record)
        states = self._dspy_tree_states(g_program, record, topology=topology)
        return states[str(topology.root.node_id)]

    def _dspy_decode_target(self, value: Any) -> Any:
        if not isinstance(value, (str, bytes)):
            parsed = self._parse_target(value)
        else:
            parsed = self._parse_target(value.decode() if isinstance(value, bytes) else value)
        if parsed is None:
            raise ValueError("DSPy optimizer example has an invalid target_json")
        return parsed

    def _dspy_target_names(self) -> tuple[str, ...]:
        return tuple(str(name) for name in (self.dspy_config.target_names or ()))

    def _dspy_weighted_reward(self, *, distance: float, weight: float) -> float:
        if not math.isfinite(float(distance)) or float(distance) < 0.0:
            return 0.0
        return float(weight) / (1.0 + float(distance))

    def _dspy_f_record_examples(self, traces: Sequence[Any], *, g: Any) -> list[Any]:
        source = str(self.dspy_config.f_record_source)
        allow_identity_g_input = _is_identity_g_artifact(g)
        g_program = None
        if source == "generated_when_available":
            g_program = self._dspy_resolve_program(
                g,
                kind="g",
                fallback=self._dspy_g_program,
                create=False,
            )
        if source not in {"gold_state", "generated_when_available"}:
            raise ValueError(f"unknown DSPy f_record_source: {source!r}")
        reducer = None
        if g_program is not None:

            def use_generated(record: TreeRecord, topology: BinaryTopology) -> Mapping[str, str]:
                return self._dspy_tree_states(
                    g_program,
                    record,
                    topology=topology,
                )

            reducer = use_generated
        records = f_training_records(
            traces,
            config=self.dspy_config,
            parse_target=self._parse_target,
            reduce_states=reducer,
            allow_identity_g_input=allow_identity_g_input,
        )
        return [self._dspy_record_example(row) for row in records]

    def _dspy_record_example(self, row: Mapping[str, Any]) -> Any:
        values = dict(row)
        return self._dspy_example(inputs=values.pop("inputs"), **values)

    def _dspy_example(self, *, inputs: Sequence[str], **values: Any) -> Any:
        from treepo.methods.dspy import _DSPyTrainingExample

        return _DSPyTrainingExample(**values).with_inputs(*inputs)

    def _dspy_split_examples(
        self,
        rows: Sequence[Any],
    ) -> tuple[list[Any], list[Any], Mapping[str, Any]]:
        return split_examples(
            rows,
            validation_fraction=float(self.dspy_config.validation_fraction),
            seed=int(self.dspy_config.split_seed),
        )

    def _dspy_role_matched_g_program(self, g_program: Any, prompt: str) -> Any:
        """Return a thread-safe role-filtered view of ``g_program`` so leaf calls never receive merge-only demos."""

        if g_program is None:
            return None
        demos = getattr(g_program, "demos", None)
        if not isinstance(demos, list) or not demos:
            return g_program
        call_role = _extract_treepo_g_call_role(prompt)
        if call_role is None:
            return g_program
        demo_roles = [
            _extract_treepo_g_call_role(
                d.get("prompt", "") if isinstance(d, Mapping) else getattr(d, "prompt", "")
            )
            for d in demos
        ]
        # Only filter when demos carry explicit [TREEPO_G_CALL=...] tags and mismatch exists.
        if not any(r is not None and r != call_role for r in demo_roles):
            return g_program
        deepcopy_fn = getattr(g_program, "deepcopy", None)
        if not callable(deepcopy_fn):
            return g_program
        cache_key = (id(g_program), len(demos), call_role)
        with self._dspy_role_cache_lock:
            cached = self._dspy_role_program_cache.get(cache_key)
            if cached is not None:
                return cached
            filtered = [
                d for d, r in zip(demos, demo_roles) if r is None or r == call_role
            ]
            cloned = deepcopy_fn()
            cloned.demos = list(filtered)
            self._dspy_role_program_cache[cache_key] = cloned
            return cloned

    def _dspy_compile_with_usage(
        self,
        *,
        kind: str,
        program: Any,
        metric: Any,
        trainset: Sequence[Any],
        valset: Sequence[Any],
    ) -> tuple[Any, TokenUsage]:
        if self._dspy_compiler is not None:
            return (
                self._dspy_compile(
                    kind=kind,
                    program=program,
                    metric=metric,
                    trainset=trainset,
                    valset=valset,
                ),
                TokenUsage(),
            )
        dspy_mod = self._require_dspy()
        if hasattr(dspy_mod, "track_usage"):
            with dspy_mod.track_usage() as tracker:
                compiled = self._dspy_compile(
                    kind=kind,
                    program=program,
                    metric=metric,
                    trainset=trainset,
                    valset=valset,
                )
                usage = _token_usage_from_dspy_tracker(tracker.get_total_tokens())
            return compiled, usage
        return (
            self._dspy_compile(
                kind=kind,
                program=program,
                metric=metric,
                trainset=trainset,
                valset=valset,
            ),
            TokenUsage(),
        )

    def _dspy_compile(
        self,
        *,
        kind: str,
        program: Any,
        metric: Any,
        trainset: Sequence[Any],
        valset: Sequence[Any],
    ) -> Any:
        if not trainset:
            raise ValueError("DSPy optimizer compile requires a non-empty trainset")
        if self._dspy_compiler is not None:
            compile_fn = getattr(self._dspy_compiler, "compile", self._dspy_compiler)
            if not callable(compile_fn):
                raise TypeError("dspy compiler must be callable or expose compile()")
            compiled = _invoke_supported(
                compile_fn,
                {
                    "program": program,
                    "student": program,
                    "metric": metric,
                    "trainset": list(trainset),
                    "valset": list(valset),
                    "kind": str(kind),
                    "family": self,
                    "config": self.dspy_config,
                },
            )
            if compiled is None:
                raise RuntimeError("injected DSPy compiler returned None")
            return compiled

        dspy = self._require_dspy()
        native_train = [_native_example(dspy, row) for row in trainset]
        native_val = [_native_example(dspy, row) for row in valset]
        label_only_g_trainset = str(kind) == "g" and not any(
            str(
                (row.get("state", "") if isinstance(row, Mapping) else getattr(row, "state", ""))
                or ""
            ).strip()
            for row in trainset
        )
        lm = self._dspy_lm(dspy)
        context = (
            dspy.context(lm=lm) if lm is not None and hasattr(dspy, "context") else nullcontext()
        )
        with context:
            optimizer = self._dspy_native_optimizer(
                dspy,
                metric,
                lm=lm,
                label_only_g_trainset=label_only_g_trainset,
            )
            try:
                compile_parameters = inspect.signature(optimizer.compile).parameters
            except (TypeError, ValueError):
                compile_parameters = {"valset": None}
            compile_kwargs: dict[str, Any] = {"trainset": native_train}
            if "valset" in compile_parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in compile_parameters.values()
                if parameter is not None
            ):
                compile_kwargs["valset"] = native_val
            compiled = optimizer.compile(program, **compile_kwargs)
        if compiled is None:
            raise RuntimeError("DSPy optimizer returned None")
        return compiled

    def _dspy_native_optimizer(
        self,
        dspy: Any,
        metric: Any,
        *,
        lm: Any = None,
        label_only_g_trainset: bool = False,
    ) -> Any:
        name = str(self.dspy_config.optimizer)
        kwargs = dict(self.dspy_config.optimizer_kwargs or {})
        if label_only_g_trainset and name in {"bootstrap", "bootstrap_random_search", "mipro"}:
            # Label-only g rows carry state="" (supervision comes from the judge
            # metric, not gold reference summaries). Defaulting max_labeled_demos=0
            # prevents DSPy from injecting empty-state (prompt -> "") demos that
            # bloat prompt tokens and poison compiled programs.
            kwargs.setdefault("max_labeled_demos", 0)
        if name == "bootstrap":
            cls = getattr(dspy, "BootstrapFewShot")
            return cls(metric=metric, **kwargs)
        if name == "bootstrap_random_search":
            cls = getattr(dspy, "BootstrapFewShotWithRandomSearch")
            return cls(metric=metric, **kwargs)
        if name == "mipro":
            cls = getattr(dspy, "MIPROv2")
            kwargs.setdefault("auto", str(self.dspy_config.optimizer_budget))
            return cls(metric=metric, **kwargs)
        if name == "gepa":
            cls = getattr(dspy, "GEPA")
            kwargs.setdefault("auto", str(self.dspy_config.optimizer_budget))
            if lm is not None:
                kwargs.setdefault("reflection_lm", lm)
            return cls(metric=metric, **kwargs)
        raise ValueError(f"unsupported DSPy optimizer: {name!r}")

    def _dspy_lm(self, dspy: Any, *, round_robin: bool = False) -> Any:
        lm_config = dict(self.dspy_config.lm_config or {})
        explicit_lm = lm_config.get("lm", lm_config.get("current_lm"))
        if explicit_lm is not None:
            return explicit_lm
        if lm_config.get("use_current_dspy_lm") is True:
            return getattr(getattr(dspy, "settings", None), "lm", None)
        model = str(lm_config.get("model") or "").strip()
        if not model or not hasattr(dspy, "LM"):
            return None
        default_max_tokens = self.dspy_config.max_completion_tokens or 4096
        extra_body: dict[str, Any] = {}
        if isinstance(self.config.default_extra_body, Mapping):
            extra_body.update(dict(self.config.default_extra_body))
        if isinstance(lm_config.get("default_extra_body"), Mapping):
            extra_body.update(dict(lm_config["default_extra_body"]))
        if isinstance(lm_config.get("extra_body"), Mapping):
            extra_body.update(dict(lm_config["extra_body"]))
        timeout_val = lm_config.get("timeout", lm_config.get("timeout_seconds"))
        raw_bases = lm_config.get("api_bases") or getattr(self.config, "api_bases", None) or ()
        bases = tuple(str(u).strip() for u in raw_bases if str(u).strip())
        api_base = lm_config.get("api_base") or lm_config.get("base_url")
        if round_robin and len(bases) > 1:
            rr_idx = next(self._dspy_rr_counter) % len(bases)
            api_base = bases[rr_idx]
        elif not api_base and bases:
            api_base = bases[0]
        api_key = lm_config.get("api_key")
        if api_base and not api_key:
            api_key = "EMPTY"
        resolved_model = model
        if api_base and not resolved_model.startswith(
            (
                "openai/",
                "hosted_vllm/",
                "anthropic/",
                "gemini/",
                "vertex_ai/",
                "azure/",
                "bedrock/",
                "ollama/",
                "openrouter/",
                "together_ai/",
                "groq/",
                "mistral/",
                "deepseek/",
                "cohere/",
                "fireworks_ai/",
                "huggingface/",
                "sagemaker/",
            )
        ):
            resolved_model = f"openai/{resolved_model}"
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "api_base": api_base,
            "api_key": api_key,
            "temperature": lm_config.get("temperature", 0.0),
            "max_tokens": lm_config.get("max_tokens", default_max_tokens),
            "top_p": lm_config.get("top_p"),
            "seed": lm_config.get("seed"),
            "cache": lm_config.get("cache"),
            "timeout": timeout_val,
            "num_retries": lm_config.get("num_retries"),
            "extra_body": extra_body if extra_body else None,
        }
        filtered = {key: value for key, value in kwargs.items() if value is not None}
        cache_key = json.dumps(filtered, sort_keys=True, default=str)
        with self._dspy_lm_lock:
            cached = self._dspy_cached_lms_by_key.get(cache_key)
            if cached is not None:
                return cached
            if self._dspy_cached_lm is not None and self._dspy_cached_lm_key == cache_key:
                self._dspy_cached_lms_by_key[cache_key] = self._dspy_cached_lm
                return self._dspy_cached_lm
            lm = _invoke_supported(dspy.LM, filtered)
            self._dspy_cached_lms_by_key[cache_key] = lm
            self._dspy_cached_lm = lm
            self._dspy_cached_lm_key = cache_key
            return lm

    def _dspy_resolve_program(
        self,
        artifact: Any,
        *,
        kind: str,
        fallback: Any,
        create: bool,
    ) -> Any:
        if kind == "g" and _is_identity_g_artifact(artifact):
            return None
        if artifact is not None and not isinstance(artifact, Mapping):
            return artifact
        path_text = None
        if isinstance(artifact, Mapping):
            path_text = artifact.get("program_path")
        if path_text:
            self._dspy_validate_artifact_contract(artifact, kind=kind)
            path = Path(str(path_text))
            cache_key = str(path.resolve())
            if cache_key in self._dspy_program_cache:
                return self._dspy_program_cache[cache_key]
            if not path.exists():
                raise RuntimeError(f"DSPy {kind} program artifact does not exist: {path}")
            expected_digest = artifact.get("program_sha256")
            if expected_digest is not None and str(expected_digest) != _path_sha256(path):
                raise RuntimeError(f"DSPy {kind} program artifact digest mismatch: {path}")
            reconstruction = artifact.get("program_reconstruction")
            if reconstruction is None:
                warnings.warn(
                    "Loading a legacy DSPy artifact without program_reconstruction; "
                    "assuming the historical state-only default Predict contract. "
                    "Re-save custom programs with a program_loader.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                reconstruction = (
                    "program_loader_v1"
                    if self._dspy_program_loader is not None
                    else "treepo_default_predict_v1"
                )
            reconstruction = str(reconstruction)
            if reconstruction == "program_loader_v1":
                if self._dspy_program_loader is None:
                    raise RuntimeError(
                        f"DSPy {kind} artifact requires program_loader for fresh-process "
                        f"reconstruction: {path}"
                    )
                loaded = _invoke_supported(
                    self._dspy_program_loader,
                    {"path": path, "kind": kind, "family": self},
                )
            elif reconstruction == "treepo_default_predict_v1":
                dspy = self._require_dspy()
                loaded = self._dspy_new_program(kind, dspy=dspy)
                expected_class = artifact.get("program_class")
                if expected_class is not None and str(expected_class) != _qualified_class_name(
                    loaded
                ):
                    raise RuntimeError(
                        f"DSPy {kind} state artifact expects class {expected_class!r}, "
                        f"not {_qualified_class_name(loaded)!r}"
                    )
                loaded.load(str(path))
            elif reconstruction == "dspy_load_v1":
                if not self.dspy_config.allow_pickle_program_load:
                    raise RuntimeError(
                        f"DSPy {kind} artifact requires pickle loading; set "
                        "allow_pickle_program_load=True only for trusted artifacts"
                    )
                dspy = self._require_dspy()
                load = getattr(dspy, "load", None)
                if not callable(load):
                    raise RuntimeError("installed DSPy does not expose dspy.load()")
                loaded = _invoke_supported(
                    load,
                    {
                        "path": str(path),
                        # DSPy >=3.2 requires this explicit argument; DSPy 3.0.4
                        # does not accept it, and _invoke_supported filters it.
                        "allow_pickle": True,
                    },
                )
            else:
                raise RuntimeError(
                    f"unknown DSPy program_reconstruction={reconstruction!r} "
                    f"for {kind} artifact {path}"
                )
            if loaded is None:
                raise RuntimeError(f"DSPy {kind} loader returned None for {path}")
            expected_class = artifact.get("program_class")
            if expected_class is not None and str(expected_class) != _qualified_class_name(loaded):
                raise RuntimeError(
                    f"DSPy {kind} artifact class mismatch: expected "
                    f"{expected_class!r}, loaded {_qualified_class_name(loaded)!r}"
                )
            self._dspy_program_cache[cache_key] = loaded
            return loaded
        if fallback is not None:
            return fallback
        if not create:
            return None
        return self._dspy_new_program(kind)

    def _dspy_new_program(self, kind: str, *, dspy: Any = None) -> Any:
        module = dspy if dspy is not None else self._require_dspy()
        program = self._dspy_build_default_program(module, kind=kind)
        self._dspy_default_program_ids.add(id(program))
        return program

    def _dspy_build_default_program(self, module: Any, *, kind: str) -> Any:
        signature_factory = getattr(module, "Signature", None)
        input_field = getattr(module, "InputField", None)
        output_field = getattr(module, "OutputField", None)
        has_native_signature = all(
            callable(value) for value in (signature_factory, input_field, output_field)
        )
        if not has_native_signature:

            def ignored_field(**_kwargs: Any) -> None:
                return None

            input_field = ignored_field
            output_field = ignored_field
        if kind == "f":
            specification = "state -> prediction_json"
            instructions = self._dspy_signature_instructions("f")
            names = self._dspy_target_names()
            if names and self.dspy_config.f_readout_mode != "per_target_section":
                pred_desc = (
                    "Exactly one JSON object containing every declared named "
                    "target coordinate and no extra coordinates."
                )
            else:
                pred_desc = "A single finite numeric score matching the declared task rubric."
            field_values = {
                "state": input_field(
                    desc="One task state produced by identity g or the shared g program."
                ),
                "prediction_json": output_field(desc=pred_desc),
            }
        elif kind == "g":
            specification = "prompt -> state"
            instructions = self._dspy_signature_instructions("g")
            field_values = {
                "prompt": input_field(
                    desc="A role-tagged leaf, unary recompression, or binary merge call."
                ),
                "state": output_field(
                    desc="One task state consumable by the same shared g and by f."
                ),
            }
        else:
            raise ValueError(f"unknown DSPy program kind: {kind!r}")
        if has_native_signature:
            try:
                signature = signature_factory(
                    field_values,
                    instructions=str(instructions),
                )
            except TypeError:
                signature = signature_factory(
                    specification,
                    instructions=str(instructions),
                )
            return module.Predict(signature)
        # Compatibility with minimal downstream DSPy shims. Native DSPy uses
        # the Signature path above.
        try:
            return module.Predict(specification, instructions=str(instructions))
        except TypeError:
            return module.Predict(specification)

    def _dspy_has_custom_f_prompt_config(self) -> bool:
        from treepo.methods.dspy import (
            _DEFAULT_DSPY_PROMPT_TEMPLATE,
            _DEFAULT_DSPY_SYSTEM_PROMPT,
        )

        return bool(
            str(self.dspy_config.system_prompt) != _DEFAULT_DSPY_SYSTEM_PROMPT
            or str(self.dspy_config.prompt_template) != _DEFAULT_DSPY_PROMPT_TEMPLATE
            or bool(self.dspy_config.per_target_system_prompts)
            or bool(self.dspy_config.per_target_prompt_templates)
        )

    def _dspy_derived_f_signature_instructions(self) -> str:
        from treepo.methods.dspy import (
            _DEFAULT_DSPY_PROMPT_TEMPLATE,
            _DEFAULT_DSPY_SYSTEM_PROMPT,
        )

        parts: list[str] = []
        sys_prompt = str(self.dspy_config.system_prompt or "").strip()
        if sys_prompt and sys_prompt != _DEFAULT_DSPY_SYSTEM_PROMPT:
            parts.append(sys_prompt)
        tmpl = str(self.dspy_config.prompt_template or "").strip()
        if tmpl and tmpl != _DEFAULT_DSPY_PROMPT_TEMPLATE:
            rubric = _render_template_as_rubric(tmpl)
            if rubric:
                parts.append(f"Task scoring instructions:\n{rubric}")
        per_sys = dict(self.dspy_config.per_target_system_prompts or {})
        per_tmpl = dict(self.dspy_config.per_target_prompt_templates or {})
        if per_sys or per_tmpl:
            target_order = list(self._dspy_target_names())
            for key in (*per_sys.keys(), *per_tmpl.keys()):
                if str(key) not in target_order:
                    target_order.append(str(key))
            per_lines: list[str] = []
            for tname in target_order:
                t_parts: list[str] = []
                if per_sys.get(tname):
                    t_parts.append(str(per_sys[tname]).strip())
                if per_tmpl.get(tname):
                    t_rubric = _render_template_as_rubric(str(per_tmpl[tname]))
                    if t_rubric:
                        t_parts.append(t_rubric)
                if t_parts:
                    per_lines.append(f"- {tname}: {' '.join(t_parts)}")
            if per_lines:
                parts.append("Per-target scoring rubrics:\n" + "\n".join(per_lines))

        names = self._dspy_target_names()
        oracle_ids = tuple(str(value) for value in self.dspy_config.target_oracle_ids)
        lo = (
            self.dspy_config.target_min
            if self.dspy_config.target_min is not None
            else self.dspy_config.min_score
        )
        hi = (
            self.dspy_config.target_max
            if self.dspy_config.target_max is not None
            else self.dspy_config.max_score
        )
        range_note = (
            f" Valid score range: [{lo:g}, {hi:g}]."
            if (lo is not None and hi is not None)
            else ""
        )
        if names and self.dspy_config.f_readout_mode != "per_target_section":
            catalog = [
                {"target_name": name, "oracle_id": oracle_id}
                for name, oracle_id in zip(names, oracle_ids)
            ]
            rendered_catalog = json.dumps(catalog, separators=(",", ":"))
            parts.append(
                "Output format: emit the declared joint target vector as a strict "
                "JSON object in `prediction_json` containing every target_name "
                "exactly once in declared order and no extra keys."
                f"{range_note} Declared target/oracle catalog: {rendered_catalog}."
            )
        else:
            parts.append(
                "Output format: emit only a single finite numeric score in "
                f"`prediction_json` without extra prose.{range_note}"
            )
        return "\n\n".join(parts)

    def _dspy_signature_instructions(self, kind: str) -> str:
        if kind not in {"f", "g"}:
            raise ValueError(f"unknown DSPy program kind: {kind!r}")
        configured = getattr(
            self.dspy_config,
            f"{kind}_signature_instructions",
            None,
        )
        if kind == "f":
            if configured:
                return str(configured)
            if self._dspy_has_custom_f_prompt_config():
                return self._dspy_derived_f_signature_instructions()
            return self._dspy_default_signature_instructions("f")
        if configured:
            return str(configured)
        base = self._dspy_default_signature_instructions("g")
        active_policy = self._dspy_active_role_policy()
        if active_policy is not None:
            policy_block = _format_role_policy_instructions(
                active_policy,
                sentinel=self.dspy_config.no_mention_sentinel,
            )
            return f"{base}\n\n{policy_block}"
        return base

    def _dspy_default_signature_instructions(self, kind: str) -> str:
        names = self._dspy_target_names()
        oracle_ids = tuple(str(value) for value in self.dspy_config.target_oracle_ids)
        catalog = [
            {"target_name": name, "oracle_id": oracle_id}
            for name, oracle_id in zip(names, oracle_ids)
        ]
        rendered_catalog = json.dumps(catalog, separators=(",", ":"))
        if kind == "f":
            if names and self.dspy_config.f_readout_mode != "per_target_section":
                return (
                    "Read one task state and emit the single declared joint target "
                    "vector as a strict JSON object. Include every target_name exactly "
                    "once in declared order, add no coordinates, and never return a "
                    "scalar or positional array, including when K=1. The optimizer "
                    "uses unnormalized sum-L1 over coordinates. Declared target/oracle "
                    f"catalog: {rendered_catalog}."
                )
            lo = (
                self.dspy_config.target_min
                if self.dspy_config.target_min is not None
                else self.dspy_config.min_score
            )
            hi = (
                self.dspy_config.target_max
                if self.dspy_config.target_max is not None
                else self.dspy_config.max_score
            )
            range_note = (
                f" Valid score range: [{lo:g}, {hi:g}]."
                if (lo is not None and hi is not None)
                else ""
            )
            return (
                "Read one task state and emit a single finite numeric prediction in "
                "`prediction_json`. Return only the numeric value without extra prose."
                f"{range_note} The optimizer uses L1 error against the observed target."
            )
        if kind == "g":
            if names:
                return (
                    "Implement one shared task-state operator g for every tagged call "
                    "role: leaf reduction, unary recompression, and binary merge. "
                    "Preserve the information needed by the same joint readout f for "
                    "all declared targets; do not create role-specific g programs. "
                    "Unary recompression is the C2 domain and binary merge is the C3 "
                    "training domain. Declared target/oracle catalog: "
                    f"{rendered_catalog}."
                )
            return (
                "Implement one shared task-state operator g for every tagged call "
                "role: leaf reduction, unary recompression, and binary merge. "
                "Preserve the information needed by the readout f to predict the "
                "target accurately; do not create role-specific g programs. "
                "Unary recompression is the C2 domain and binary merge is the C3 "
                "training domain."
            )
        raise ValueError(f"unknown DSPy program kind: {kind!r}")

    def _dspy_signature_contract(self, kind: str) -> Mapping[str, Any]:
        instructions = self._dspy_signature_instructions(kind)
        if kind == "f":
            specification = "state -> prediction_json"
            if self.dspy_config.f_signature_instructions:
                instructions_source = "configured_task_owned"
            elif self._dspy_has_custom_f_prompt_config():
                instructions_source = "derived_from_prompt_config"
            else:
                instructions_source = "task_neutral_default"
        elif kind == "g":
            specification = "prompt -> state"
            if self.dspy_config.g_signature_instructions:
                instructions_source = "configured_task_owned"
            elif self._dspy_active_role_policy() is not None:
                instructions_source = "derived_from_role_prompt_policy"
            else:
                instructions_source = "task_neutral_default"
        else:
            raise ValueError(f"unknown DSPy program kind: {kind!r}")
        return {
            "version": "treepo.dspy.signature_contract.v1",
            "kind": str(kind),
            "specification": specification,
            "target_names": list(self._dspy_target_names()),
            "target_oracle_ids": [str(value) for value in self.dspy_config.target_oracle_ids],
            "instructions_source": instructions_source,
            "instructions_sha256": hashlib.sha256(instructions.encode("utf-8")).hexdigest(),
        }

    def _dspy_validate_artifact_contract(
        self,
        artifact: Mapping[str, Any],
        *,
        kind: str,
    ) -> None:
        expected_names = self._dspy_target_names()
        if artifact.get("target_names") is not None:
            observed_names = tuple(str(value) for value in artifact["target_names"])
            if observed_names != expected_names:
                raise ValueError(
                    f"DSPy {kind} artifact target_names={observed_names!r} do not "
                    f"match current target_names={expected_names!r}"
                )
        expected_oracles = tuple(str(value) for value in self.dspy_config.target_oracle_ids)
        if artifact.get("target_oracle_ids") is not None:
            observed_oracles = tuple(str(value) for value in artifact["target_oracle_ids"])
            if observed_oracles != expected_oracles:
                raise ValueError(
                    f"DSPy {kind} artifact target_oracle_ids={observed_oracles!r} "
                    f"do not match current target_oracle_ids={expected_oracles!r}"
                )
        contract = artifact.get("signature_contract")
        if contract is None:
            return
        if not isinstance(contract, Mapping):
            raise TypeError("DSPy artifact signature_contract must be a mapping")
        if str(contract.get("kind") or "") != str(kind):
            raise ValueError(
                f"DSPy artifact signature_contract kind={contract.get('kind')!r} "
                f"cannot be used as {kind!r}"
            )
        reconstruction = str(artifact.get("program_reconstruction") or "")
        if reconstruction != "treepo_default_predict_v1":
            return
        expected_contract = self._dspy_signature_contract(kind)
        for field in (
            "version",
            "specification",
            "target_names",
            "target_oracle_ids",
            "instructions_sha256",
        ):
            if contract.get(field) != expected_contract[field]:
                raise ValueError(
                    f"DSPy {kind} artifact signature_contract.{field} is "
                    "incompatible with the current family configuration"
                )

    def _dspy_propagate_default_program_provenance(
        self,
        source: Any,
        compiled: Any,
    ) -> None:
        if id(source) in self._dspy_default_program_ids and type(compiled) is type(source):
            self._dspy_default_program_ids.add(id(compiled))

    def _dspy_save_program(
        self,
        program: Any,
        *,
        output_dir: Path,
        kind: str,
        iteration: int,
    ) -> tuple[Path, Mapping[str, Any]]:
        output_dir.mkdir(parents=True, exist_ok=True)
        program_class = _qualified_class_name(program)
        if self._dspy_program_saver is not None and self._dspy_program_loader is None:
            raise ValueError(
                "program_saver requires program_loader so fresh-process DSPy "
                "artifacts cannot fall back to a bare Predict"
            )

        if self._dspy_program_loader is not None:
            path = output_dir / f"{kind}_dspy_iter_{int(iteration):02d}.json"
            persistence = {
                "program_format": "custom_program",
                "program_reconstruction": "program_loader_v1",
                "program_class": program_class,
                "program_requires_pickle": False,
            }
        else:
            dspy = self._require_dspy()
            predict_type = getattr(dspy, "Predict", None)
            if (
                isinstance(predict_type, type)
                and type(program) is predict_type
                and id(program) in self._dspy_default_program_ids
            ):
                path = output_dir / f"{kind}_dspy_iter_{int(iteration):02d}.json"
                persistence = {
                    "program_format": "dspy_json_state",
                    "program_reconstruction": "treepo_default_predict_v1",
                    "program_class": program_class,
                    "program_requires_pickle": False,
                }
            else:
                module_type = getattr(dspy, "Module", None)
                if not isinstance(module_type, type) or not isinstance(program, module_type):
                    raise TypeError(
                        "injected non-DSPy programs require program_loader and either "
                        "program_saver or a compatible save() method"
                    )
                elif not self.dspy_config.allow_pickle_program_load:
                    raise ValueError(
                        "custom DSPy Module persistence requires "
                        "allow_pickle_program_load=True for trusted artifacts, or "
                        "explicit program_loader/program_saver callbacks"
                    )
                else:
                    path = output_dir / f"{kind}_dspy_iter_{int(iteration):02d}"
                    persistence = {
                        "program_format": "dspy_whole_program_pickle",
                        "program_reconstruction": "dspy_load_v1",
                        "program_class": program_class,
                        "program_requires_pickle": True,
                    }

        if self._dspy_program_saver is not None:
            _invoke_supported(
                self._dspy_program_saver,
                {"program": program, "path": path, "kind": kind, "family": self},
            )
        else:
            save = getattr(program, "save", None)
            if not callable(save):
                raise TypeError("compiled DSPy program must expose save() or use program_saver")
            if persistence["program_reconstruction"] == "dspy_load_v1":
                save(str(path), save_program=True)
            else:
                try:
                    save(str(path), save_program=False)
                except TypeError:
                    save(str(path))
        if not path.exists():
            raise RuntimeError(
                f"DSPy {kind} compile succeeded but save produced no artifact: {path}"
            )
        self._dspy_program_cache[str(path.resolve())] = program
        return path, persistence

    def _dspy_learned_artifact(
        self,
        *,
        kind: str,
        iteration: int,
        rows: Sequence[Any],
        split: Mapping[str, Any],
        program_path: Path,
        program_persistence: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        weights = [float(getattr(row, "effective_weight", 1.0)) for row in rows]
        propensities = [float(getattr(row, "propensity", 1.0)) for row in rows]
        persistence = dict(
            program_persistence
            or {
                "program_format": "dspy_json_state",
                "program_reconstruction": "treepo_default_predict_v1",
                "program_class": None,
                "program_requires_pickle": False,
            }
        )
        return {
            "kind": f"treepo_dspy_{kind}",
            "trained": str(kind),
            "iteration": int(iteration),
            "n_examples": int(len(rows)),
            "n_train": int(split.get("train_count", len(rows))),
            "n_validation": int(split.get("validation_count", 0)),
            "optimizer": str(self.dspy_config.optimizer),
            "optimizer_budget": str(self.dspy_config.optimizer_budget),
            "compile_executed": True,
            "compile_status": "success",
            "program_path": str(program_path),
            **persistence,
            "program_sha256": _path_sha256(program_path),
            "target_names": list(self._dspy_target_names()),
            "target_oracle_ids": [str(value) for value in self.dspy_config.target_oracle_ids],
            "signature_contract": dict(self._dspy_signature_contract(kind)),
            "output_contract": (
                "strict_named_json" if self._dspy_target_names() else "scalar_numeric"
            ),
            "oracle_metric": "sum_l1",
            "no_truncation_budget": dict(self._dspy_budget_artifact()),
            "split": dict(split),
            "weighting": {
                "estimator": (
                    "inverse_propensity_weighted_optimizer_reward"
                    if self.dspy_config.importance_weight_cap is None
                    else "explicitly_capped_inverse_propensity_optimizer_reward"
                ),
                "estimator_claim": "no_horvitz_thompson_or_hajek_claim",
                "min_propensity": float(self.dspy_config.min_propensity),
                "propensity_floor_policy": ("fail_closed_below_min_no_propensity_clipping"),
                "importance_weight_cap": self.dspy_config.importance_weight_cap,
                "importance_weight_policy": (
                    "uncapped"
                    if self.dspy_config.importance_weight_cap is None
                    else "explicit_user_cap"
                ),
                "effective_weight_sum": float(sum(weights)),
                "effective_weight_max": float(max(weights)) if weights else 0.0,
                "propensity_min": float(min(propensities)) if propensities else None,
                "weight_sources": sorted(
                    {str(getattr(row, "weight_source", "unknown")) for row in rows}
                ),
            },
            "dspy_config": _redacted_config(self.dspy_config),
        }

    def _require_dspy(self) -> Any:
        if self._dspy_module is not None:
            return self._dspy_module
        try:
            import dspy
        except ImportError as exc:
            raise ImportError(
                "optimizer-backed DSPy learning requires the 'dspy' extra; "
                "install treepo[dspy] or set optimizer='none' for inference-only use"
            ) from exc
        self._dspy_module = dspy
        return dspy


def _render_template_as_rubric(template: str) -> str:
    """Render a PromptedLLM-style template into signature rubric instructions."""

    rendered = str(template or "")
    for placeholder, replacement in (
        ("{text}", "<state>"),
        ("{supervised_examples}", ""),
        ("{f_supervised_examples}", ""),
        ("{g_supervised_examples}", ""),
        ("{metadata_json}", "{}"),
        ("{target_name}", "<target>"),
        ("{dimension}", "<target>"),
    ):
        rendered = rendered.replace(placeholder, replacement)
    lines = [line.rstrip() for line in rendered.splitlines()]
    cleaned = "\n".join(lines).strip()
    return cleaned


def _format_role_policy_instructions(
    policy: RolePromptPolicy,
    *,
    sentinel: str | None = None,
) -> str:
    """Format RolePromptPolicy directives for DSPy ``g`` signature instructions."""

    parts: list[str] = [
        f"Leaf summarization guidance: {policy.leaf_system}",
        f"Binary merge guidance: {policy.merge_system}",
        f"Unary recompression guidance: {policy.recompress_system}",
    ]
    if policy.dimension:
        parts.append(f"Target dimension: {policy.dimension}.")
    if policy.custom_instruction:
        parts.append(f"Additional task guidance: {policy.custom_instruction}")
    if policy.section_headers:
        headers_str = ", ".join(str(h) for h in policy.section_headers)
        parts.append(f"Required section headers: {headers_str}.")
    sent = str(sentinel or "").strip()
    if sent:
        parts.append(
            f"No-mention sentinel rule: if a leaf or both merged children contain no "
            f"relevant evidence, output ONLY `{sent}`; when merging one `{sent}` with "
            "substantive evidence, keep all substantive evidence and drop any absence "
            "disclaimer."
        )
    return "\n".join(parts)


_TREEPO_G_CALL_ROLE_RE = re.compile(r"^\s*\[TREEPO_G_CALL=(leaf|merge|recompression)\]", re.I)


def _extract_treepo_g_call_role(prompt: Any) -> str | None:
    match = _TREEPO_G_CALL_ROLE_RE.match(str(prompt or ""))
    if match is None:
        return None
    return str(match.group(1)).lower()


def _is_identity_g_artifact(artifact: Any) -> bool:
    if not isinstance(artifact, Mapping):
        return False
    return (
        str(artifact.get("kind") or "") == "treepo_identity_g"
        or str(artifact.get("g_mode") or "").lower() == "identity"
        or str(artifact.get("operator") or "").lower() == "identity"
    )


def _invoke_program(program: Any, **values: Any) -> Any:
    if callable(program):
        fn = program
    else:
        fn = getattr(program, "forward", None) or getattr(program, "predict", None)
    if not callable(fn):
        raise TypeError("DSPy program must be callable or expose forward()/predict()")
    return _invoke_supported(fn, values)


def _invoke_supported(fn: Any, values: Mapping[str, Any]) -> Any:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**dict(values))
    parameters = signature.parameters
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return fn(**dict(values))
    kwargs = {
        name: value
        for name, value in values.items()
        if name in parameters
        and parameters[name].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return fn(**kwargs)


def _native_example(dspy: Any, row: Any) -> Any:
    values = row.toDict()
    example = dspy.Example(**values)
    input_names = tuple(getattr(row, "_input_names", ()))
    return example.with_inputs(*input_names)


def _prediction_state(value: Any) -> str:
    if isinstance(value, Mapping):
        for key in ("state", "completion", "summary", "output", "text", "content"):
            if key in value:
                return _prediction_state(value[key])
        return ""
    for attr in ("state", "completion", "summary", "output", "text", "content"):
        if hasattr(value, attr):
            nested = getattr(value, attr)
            if nested is not value:
                parsed = _prediction_state(nested)
                if parsed:
                    return parsed
    return str(value or "").strip()


def _accepts_explicit_param(program: Any, name: str) -> bool:
    fn = program if callable(program) else (
        getattr(program, "forward", None) or getattr(program, "predict", None)
    )
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params and params[name].kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        metadata = value.get("metadata")
    else:
        metadata = getattr(value, "metadata", None)
    return dict(metadata or {}) if isinstance(metadata, Mapping) else {}


def _trace_text(trace: Any) -> str:
    if isinstance(trace, Mapping):
        value = trace.get("text", trace.get("content", trace.get("document_text", "")))
    else:
        value = getattr(
            trace,
            "text",
            getattr(trace, "content", getattr(trace, "document_text", "")),
        )
    if value:
        return str(value)
    return str(_metadata(trace).get("text") or "")


def _path_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = (
        [path]
        if path.is_file()
        else sorted(
            (item for item in path.rglob("*") if item.is_file()),
            key=lambda item: item.relative_to(path).as_posix(),
        )
    )
    for item in files:
        relative = item.name if path.is_file() else item.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _qualified_class_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _finite_positive(value: Any, *, default: float) -> float:
    number = _finite_number(value)
    if number is None or number <= 0.0:
        return float(default)
    return float(number)


def _redacted_config(config: Any) -> dict[str, Any]:
    from dataclasses import fields

    payload = {item.name: getattr(config, item.name) for item in fields(config)}
    lm = dict(payload.get("lm_config") or {})
    if lm.get("api_key"):
        lm["api_key"] = "<redacted>"
    for key in ("lm", "current_lm"):
        if lm.get(key) is not None:
            lm[key] = f"<{type(lm[key]).__name__}>"
    payload["lm_config"] = lm
    return payload


def _program_state_digest(program: Any) -> str | None:
    if program is None:
        return None
    dump_state = getattr(program, "dump_state", None)
    if callable(dump_state):
        try:
            return tree_config_digest({"state": dump_state()})
        except Exception:
            pass
    return f"{type(program).__module__}.{type(program).__qualname__}"


def _extract_detail_int(details: Any, key: str) -> int:
    if details is None:
        return 0
    if isinstance(details, Mapping):
        val = details.get(key)
    else:
        val = getattr(details, key, None)
    try:
        return max(0, int(val or 0))
    except (TypeError, ValueError):
        return 0


def _token_usage_from_usage_row(row: Any) -> TokenUsage:
    if not isinstance(row, Mapping):
        return TokenUsage()
    prompt_t = max(0, int(row.get("prompt_tokens") or row.get("input_tokens") or 0))
    comp_t = max(0, int(row.get("completion_tokens") or row.get("output_tokens") or 0))
    raw_total = row.get("total_tokens")
    total_t = max(0, int(raw_total)) if raw_total is not None else (prompt_t + comp_t)
    cached_t = _extract_detail_int(row.get("prompt_tokens_details"), "cached_tokens")
    cache_write_t = _extract_detail_int(row.get("prompt_tokens_details"), "cache_write_tokens")
    reason_t = _extract_detail_int(row.get("completion_tokens_details"), "reasoning_tokens")
    return TokenUsage(
        input_tokens=prompt_t,
        output_tokens=comp_t,
        total_tokens=total_t,
        cached_input_tokens=cached_t,
        cache_write_input_tokens=cache_write_t,
        reasoning_tokens=reason_t,
    )


def _sum_token_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
    in_t = int(left.input_tokens) + int(right.input_tokens)
    out_t = int(left.output_tokens) + int(right.output_tokens)
    tot_t = int(left.total_tokens or 0) + int(right.total_tokens or 0)
    return TokenUsage(
        input_tokens=in_t,
        output_tokens=out_t,
        total_tokens=tot_t if tot_t > 0 else (in_t + out_t),
        cached_input_tokens=int(left.cached_input_tokens) + int(right.cached_input_tokens),
        cache_write_input_tokens=(
            int(left.cache_write_input_tokens) + int(right.cache_write_input_tokens)
        ),
        reasoning_tokens=int(left.reasoning_tokens) + int(right.reasoning_tokens),
    )


def _token_usage_from_dspy_tracker(totals: Any) -> TokenUsage:
    acc = TokenUsage()
    if not isinstance(totals, Mapping):
        return acc
    for row in totals.values():
        acc = _sum_token_usage(acc, _token_usage_from_usage_row(row))
    return acc


def _token_usage_from_dspy_history(entries: Sequence[Any]) -> TokenUsage:
    acc = TokenUsage()
    for entry in entries:
        if isinstance(entry, Mapping):
            acc = _sum_token_usage(acc, _token_usage_from_usage_row(entry.get("usage")))
    return acc


__all__ = ["DSPyOptimizerMixin"]
