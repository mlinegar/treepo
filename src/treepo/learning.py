"""Public ``fit`` entrypoint for treepo learning runs.

Normalizes a mapping config and routes it through the methods learning
backend, returning a normalized ``FitResult``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from treepo.methods.contracts import FitResult

_NON_SPEC_KEYS = {"output_dir", "metadata", "train_data", "eval_data", "artifact_source"}

# Training-only supervision / checkpoint keys that must never leak from a
# fitted artifact's serialized config into evaluation-only ``treepo.predict()``
# (where ``train_data`` is empty and ``merge_weight > 0`` or
# ``root_observed_doc_ids`` would violate training-topology gates).
_PREDICT_IGNORED_BACKEND_KEYS = frozenset(
    {
        "output_dir",
        "objective",
        "supervised_node_units",
        "root_observed_doc_ids",
        "root_weight",
        "leaf_weight",
        "merge_weight",
        "recompression_weight",
        "local_law_weight",
        "trace_checkpoint_path",
    }
)


def fit(
    config: Mapping[str, Any] | None = None,
    *,
    output_dir: str | Path | None = None,
    train_data: Any = None,
    eval_data: Any = None,
    artifact_source: Any = None,
    **kwargs: Any,
) -> FitResult:
    """Run one methods learning spec through the public package wrapper.

    ``artifact_source`` constructs an evaluation-only view: exact source ``f``
    plus either exact source ``g`` or the canonical identity ``g``.
    """

    if config is None:
        payload: dict[str, Any] = {}
    elif isinstance(config, Mapping):
        payload = dict(config)
    else:
        raise TypeError(f"fit config must be a mapping, got {type(config).__name__}")
    overrides = {"output_dir": output_dir, "train_data": train_data, "eval_data": eval_data}
    payload.update({k: v for k, v in overrides.items() if v is not None})
    configured_artifact_source = payload.get("artifact_source")
    if artifact_source is not None and configured_artifact_source is not None:
        raise ValueError(
            "artifact_source must be supplied either in the fit config or as a keyword, not both"
        )
    resolved_artifact_source = (
        artifact_source if artifact_source is not None else configured_artifact_source
    )
    payload.update({k: v for k, v in kwargs.items() if v is not None})

    spec = payload.get("spec")
    if spec is None:
        spec = {k: v for k, v in payload.items() if k not in _NON_SPEC_KEYS}
    spec = dict(spec or {})
    if payload.get("train_data") is not None:
        spec["train_data"] = payload["train_data"]
    if payload.get("eval_data") is not None:
        spec["eval_data"] = payload["eval_data"]
    backend_config = dict(spec.get("backend_config") or {})
    backend_config.setdefault("output_dir", str(payload.get("output_dir") or "outputs/treepo_fit"))
    spec["backend_config"] = backend_config
    if resolved_artifact_source is not None:
        from treepo.methods.artifact_alignment import align_model_artifacts

        spec = align_model_artifacts(spec, resolved_artifact_source)

    from treepo.methods.contracts import CTreePOLearningSpec
    from treepo.methods.learning import fit as methods_fit

    return methods_fit(CTreePOLearningSpec.from_mapping(spec))


def _infer_predict_defaults(artifact_source: Any) -> dict[str, Any]:
    """Recover non-secret inference defaults from a FitResult or artifact dict."""

    defaults: dict[str, Any] = {}
    summary = getattr(artifact_source, "summary", None)
    summary_map = dict(summary) if isinstance(summary, Mapping) else {}
    artifacts = getattr(artifact_source, "artifacts", artifact_source)
    artifacts_map = dict(artifacts) if isinstance(artifacts, Mapping) else {}

    family = str(summary_map.get("family") or "").strip()
    f_art = artifacts_map.get("f") if isinstance(artifacts_map.get("f"), Mapping) else {}
    g_art = artifacts_map.get("g") if isinstance(artifacts_map.get("g"), Mapping) else {}
    if not family:
        f_kind = str(f_art.get("kind") or "").lower()
        if "dspy" in f_kind:
            family = "dspy"
        elif "llm" in f_kind:
            family = "llm"
        elif "fno" in f_kind or "neural_operator" in f_kind:
            family = "fno"
    if family:
        defaults["family"] = family

    g_mode = str(summary_map.get("g_mode") or g_art.get("g_mode") or "").strip()
    if g_mode:
        defaults["g_mode"] = g_mode

    target_schema = summary_map.get("target_schema")
    if target_schema:
        defaults["oracle_targets"] = list(target_schema)

    inferred_backend: dict[str, Any] = {}
    # Recover safe serialized config from f/g artifacts first.
    for key in ("dspy_config", "config"):
        raw_cfg = f_art.get(key)
        if isinstance(raw_cfg, Mapping):
            for cfg_k, cfg_v in raw_cfg.items():
                if cfg_k in _PREDICT_IGNORED_BACKEND_KEYS:
                    continue
                if cfg_k == "api_key" and str(cfg_v) == "<redacted>":
                    continue
                if cfg_k == "lm_config" and isinstance(cfg_v, Mapping):
                    clean_lm = {
                        lk: lv
                        for lk, lv in cfg_v.items()
                        if not (lk == "api_key" and str(lv) == "<redacted>")
                        and not (
                            lk in ("lm", "current_lm")
                            and isinstance(lv, str)
                            and lv.startswith("<")
                            and lv.endswith(">")
                        )
                    }
                    inferred_backend["lm_config"] = clean_lm
                    continue
                inferred_backend.setdefault(cfg_k, cfg_v)
    if isinstance(f_art.get("lm_config"), Mapping) and "lm_config" not in inferred_backend:
        inferred_backend["lm_config"] = {
            lk: lv
            for lk, lv in f_art["lm_config"].items()
            if not (lk == "api_key" and str(lv) == "<redacted>")
            and not (
                lk in ("lm", "current_lm")
                and isinstance(lv, str)
                and lv.startswith("<")
                and lv.endswith(">")
            )
        }
    # In-memory FitResult may retain non-serialized runtime defaults (such as
    # injected predict_fn / chat_client / program_loader / live api_key) without
    # adding them to FitResult's serialized JSON fields.
    runtime_defaults = getattr(artifact_source, "_runtime_backend_defaults", None)
    if isinstance(runtime_defaults, Mapping):
        for rk, rv in runtime_defaults.items():
            if rk in _PREDICT_IGNORED_BACKEND_KEYS:
                continue
            inferred_backend[rk] = rv

    if inferred_backend:
        defaults["backend_config"] = inferred_backend
    source_out = summary_map.get("output_dir")
    if source_out:
        defaults["source_output_dir"] = str(source_out)
    return defaults


def predict(
    eval_data: Any,
    artifact_source: Any,
    *,
    output_dir: str | Path | None = None,
    axis: Mapping[str, Any] | None = None,
    backend_config: Mapping[str, Any] | None = None,
    family: str | None = None,
    g_mode: str | None = None,
    oracle_targets: Any = None,
    **kwargs: Any,
) -> FitResult:
    """Evaluate a frozen ``artifact_source`` on ``eval_data`` without refitting.

    Thin public wrapper around :func:`treepo.fit` with ``axis.max_iterations=0``
    and :func:`treepo.align_model_artifacts`. Infers ``family``, ``g_mode``,
    ``oracle_targets``, and non-secret inference config from ``artifact_source``
    when not explicitly overridden.
    """

    inferred = _infer_predict_defaults(artifact_source)
    resolved_axis = dict(axis or {})
    if resolved_axis.get("max_iterations") is not None and int(resolved_axis["max_iterations"]) != 0:
        raise ValueError("treepo.predict requires axis.max_iterations=0")
    resolved_axis["max_iterations"] = 0

    merged_backend = dict(inferred.get("backend_config") or {})
    if backend_config:
        for key, value in dict(backend_config).items():
            if (
                key == "lm_config"
                and isinstance(value, Mapping)
                and isinstance(merged_backend.get("lm_config"), Mapping)
            ):
                lm_merged = dict(merged_backend["lm_config"])
                lm_merged.update(dict(value))
                merged_backend["lm_config"] = lm_merged
            else:
                merged_backend[key] = value

    resolved_output = output_dir
    if resolved_output is None and merged_backend.get("output_dir") is None:
        source_out = inferred.get("source_output_dir")
        if source_out:
            resolved_output = Path(source_out) / "predict"
        else:
            resolved_output = "outputs/treepo_predict"

    payload: dict[str, Any] = {
        "family": family if family is not None else inferred.get("family", ""),
        "axis": resolved_axis,
        "backend_config": merged_backend,
    }
    resolved_g_mode = g_mode if g_mode is not None else inferred.get("g_mode")
    if resolved_g_mode is not None:
        payload["g_mode"] = resolved_g_mode
    resolved_targets = (
        oracle_targets if oracle_targets is not None else inferred.get("oracle_targets")
    )
    if resolved_targets is not None:
        payload["oracle_targets"] = resolved_targets
    payload.update({k: v for k, v in kwargs.items() if v is not None})

    return fit(
        payload,
        output_dir=resolved_output,
        eval_data=eval_data,
        artifact_source=artifact_source,
    )


__all__ = ["FitResult", "fit", "predict"]
