"""Scalar and vector target extraction for neural-operator families.

Data-prep: read the supervision target(s) off each training tree, following the
config's ``target_key`` / ``target_vector_key`` preferences with sensible
fallbacks. ``_target_rows`` also enforces a uniform target width
across the batch. ``_node_supervision_targets`` reads optional per-node targets
(leaf and merge labels) aligned to the model's canonical trace order via leaf
spans, so labeled bundles supervise every node the balanced schedule produces.
No torch here — this is pure metadata shaping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from treepo.methods._coerce import safe_float as _safe_float
from treepo.methods._fno_config import NeuralOperatorFamilyConfig
from treepo.methods._grid_axes import tree_doc_id, tree_node_units
from treepo.schedule import fold_with_trace
from treepo.tree import TreeRecord, tree_leaves, tree_root_target


def _target_rows(
    traces: Sequence[Any],
    config: NeuralOperatorFamilyConfig,
) -> tuple[list[Any], list[list[float]], list[bool]]:
    """Return training trees, root targets, and the observed-root mask.

    With no explicit mask this preserves the historical behavior: trees with
    no root target are dropped.  With ``root_observed_doc_ids`` present, every
    training tree remains available to local supervision.  Unobserved root
    targets are never read; their zero placeholders are masked from every loss
    and exist only to keep one dense tensor aligned with the tree batch.
    """

    allowed_roots = _allowed_root_set(config)
    rows: list[tuple[Any, list[float] | None, bool]] = []
    observed_width: int | None = None
    for index, tree in enumerate(traces):
        observed = allowed_roots is None or tree_doc_id(tree, index) in allowed_roots
        target = _target_vector(tree, config) if observed else None
        if allowed_roots is None and target is None:
            continue
        if observed and target is None:
            raise ValueError(
                "root_observed_doc_ids selected a training tree whose root target is missing: "
                f"{tree_doc_id(tree, index)!r}"
            )
        if target is not None:
            if observed_width is None:
                observed_width = len(target)
            elif len(target) != observed_width:
                raise ValueError("all observed root target vectors must have the same length")
        rows.append((tree, target, bool(observed)))
    if not rows:
        raise ValueError(
            "neural-operator families need training trees with scalar or vector "
            "target metadata ('teacher_score_native', backend_config['target_key'], "
            "or backend_config['target_vector_key'])."
        )
    width = int(observed_width or int(config.target_dim or 1))
    if width <= 0:
        raise ValueError("target vectors must be non-empty")
    targets: list[list[float]] = []
    observed_rows: list[bool] = []
    for _tree, target, observed in rows:
        if target is not None and len(target) != width:
            raise ValueError("all target vectors must have the same length")
        targets.append(list(target) if target is not None else [0.0] * width)
        observed_rows.append(bool(observed))
    return [tree for tree, _target, _observed in rows], targets, observed_rows


def _target_vector(tree: Any, config: NeuralOperatorFamilyConfig) -> list[float] | None:
    target_names = tuple(config.target_names or ())
    partial_root = bool(getattr(config, "root_target_partial", False))
    if config.target_vector_key:
        values = _vector_by_key(
            tree, config.target_vector_key, target_names=target_names, partial=partial_root
        )
        if values is None:
            return None
        if config.target_dim is not None and len(values) != int(config.target_dim):
            raise ValueError(
                f"target_vector_key={config.target_vector_key!r} produced {len(values)} values; "
                f"expected target_dim={int(config.target_dim)}"
            )
        return values
    if target_names:
        # Singleton named targets are a conservative lift of the established
        # scalar path: consume the identical scalar target (including the
        # target_key/teacher/expert priority order) and only add its name.
        if len(target_names) == 1:
            score = _target_score(tree, config.target_key)
            if score is not None:
                return [float(score)]
        values = _root_vector_by_name(tree, target_names, partial=partial_root)
        if values is None:
            return None
        return values
    if config.target_dim and int(config.target_dim) > 1:
        values = _vector_by_key(tree, "topic_proportions")
        if values is not None and len(values) == int(config.target_dim):
            return values
    score = _target_score(tree, config.target_key)
    return None if score is None else [float(score)]


def _vector_by_key(
    tree: Any,
    key: str | None,
    *,
    target_names: Sequence[str] = (),
    partial: bool = False,
) -> list[float] | None:
    if not key:
        return None
    meta = getattr(tree, "metadata", None)
    meta = meta if isinstance(meta, Mapping) else {}
    value = meta.get(key) if key in meta else getattr(tree, str(key), None)
    if value is None or isinstance(value, (str, bytes)):
        return None
    if isinstance(value, Mapping):
        if not target_names:
            return None
        if partial:
            return _partial_mapping_vector(value, target_names, width=len(target_names))
        return _mapping_vector(value, target_names, source=f"target_vector_key={key!r}")
    scalar = _safe_float(value)
    if len(target_names) == 1 and scalar is not None:
        return [float(scalar)]
    try:
        out = [_safe_float(item) for item in value]
    except TypeError:
        return None
    if not out or any(item is None for item in out):
        return None
    return [float(item) for item in out]  # type: ignore[arg-type]


def _root_vector_by_name(
    tree: Any, target_names: Sequence[str], *, partial: bool = False
) -> list[float] | None:
    if isinstance(tree, Mapping):
        value = tree.get("root_label", tree.get("document_score"))
    else:
        value = getattr(tree, "root_label", None)
        if value is None:
            value = getattr(tree, "document_score", None)
    if value is None:
        return None
    if isinstance(value, Mapping):
        if partial:
            return _partial_mapping_vector(value, target_names, width=len(target_names))
        return _mapping_vector(value, target_names, source="root_label")
    if isinstance(value, (str, bytes)):
        return None
    scalar = _safe_float(value)
    if len(target_names) == 1 and scalar is not None:
        return [float(scalar)]
    try:
        vector = [_safe_float(item) for item in value]
    except TypeError:
        return None
    if len(vector) != len(target_names) or any(item is None for item in vector):
        raise ValueError(
            "named vector root_label must be a finite sequence aligned to "
            f"target_names={tuple(target_names)!r}"
        )
    return [float(item) for item in vector]  # type: ignore[arg-type]


def _mapping_vector(
    value: Mapping[Any, Any],
    target_names: Sequence[str],
    *,
    source: str,
) -> list[float]:
    by_name = {str(key): item for key, item in value.items()}
    if len(by_name) != len(value):
        raise ValueError(f"{source} contains keys that collide after string coercion")
    declared = tuple(str(name) for name in target_names)
    missing = sorted(set(declared).difference(by_name))
    extra = sorted(set(by_name).difference(declared))
    if missing or extra:
        raise ValueError(
            f"{source} must exactly cover declared target_names; "
            f"missing={missing!r}, extra={extra!r}"
        )
    out = [_safe_float(by_name[name]) for name in declared]
    if any(item is None for item in out):
        raise ValueError(f"{source} contains a non-finite or non-numeric coordinate")
    return [float(item) for item in out]  # type: ignore[arg-type]


def _partial_mapping_vector(
    value: Mapping[Any, Any],
    target_names: Sequence[str],
    *,
    width: int,
    distribution: bool = False,
) -> list[Any] | None:
    """Named target with unobserved coordinates encoded as NaN.

    A missing key or a ``None`` value is unobserved. Undeclared keys and
    explicit non-finite numbers are errors, so NaN in the returned vector
    always means "not observed", never a corrupted label. Returns ``None``
    when no coordinate is observed (the node is then unobserved).

    With ``distribution=True`` every observed coordinate becomes a
    :class:`TargetDistribution`; a plain number is a point mass and a mapping
    ``{"support": [...], "probs": [...]}`` is a full teacher distribution.
    """

    by_name = {str(key): item for key, item in value.items()}
    if len(by_name) != len(value):
        raise ValueError("node target contains keys that collide after string coercion")
    declared = tuple(str(name) for name in target_names)
    extra = sorted(set(by_name).difference(declared))
    if extra:
        raise ValueError(f"partial node target has undeclared coordinates {extra!r}")
    if len(declared) != int(width):
        raise ValueError(
            f"node target width {len(declared)} does not match model width {int(width)}"
        )
    out: list[Any] = []
    for name in declared:
        raw = by_name.get(name)
        if raw is None:
            out.append(math.nan)
            continue
        if distribution:
            out.append(_target_distribution(raw, name=name))
            continue
        if isinstance(raw, Mapping):
            raise ValueError(
                f"coordinate {name!r} carries a distribution; set node_target_distribution=True"
            )
        number = _safe_float(raw)
        if number is None or not math.isfinite(number):
            raise ValueError(
                f"partial node target coordinate {name!r} must be finite or None, got {raw!r}"
            )
        out.append(float(number))
    observed = any(
        isinstance(item, TargetDistribution) or math.isfinite(item) for item in out
    )
    return out if observed else None


@dataclass(frozen=True)
class TargetDistribution:
    """One coordinate's target distribution over a finite numeric support."""

    support: tuple[float, ...]
    probs: tuple[float, ...]


def _target_distribution(raw: Any, *, name: str) -> TargetDistribution:
    if not isinstance(raw, Mapping):
        number = _safe_float(raw)
        if number is None or not math.isfinite(number):
            raise ValueError(
                f"target coordinate {name!r} must be finite, None, or a distribution; got {raw!r}"
            )
        return TargetDistribution(support=(float(number),), probs=(1.0,))
    extra = sorted(set(map(str, raw)).difference({"support", "probs"}))
    if extra:
        raise ValueError(f"distribution for {name!r} has unexpected keys {extra!r}")
    support = [_safe_float(item) for item in (raw.get("support") or ())]
    probs = [_safe_float(item) for item in (raw.get("probs") or ())]
    if not support or len(support) != len(probs):
        raise ValueError(f"distribution for {name!r} needs equal-length non-empty support/probs")
    if any(item is None or not math.isfinite(item) for item in support + probs):
        raise ValueError(f"distribution for {name!r} has non-finite support or probs")
    if any(item < 0.0 for item in probs):  # type: ignore[operator]
        raise ValueError(f"distribution for {name!r} has negative probabilities")
    total = float(sum(probs))  # type: ignore[arg-type]
    if abs(total - 1.0) > 1.0e-6:
        raise ValueError(
            f"distribution for {name!r} must sum to 1 (got {total!r}); keep abstention "
            "mass out of the stance distribution and record it as a separate target"
        )
    return TargetDistribution(
        support=tuple(float(item) for item in support),  # type: ignore[arg-type]
        probs=tuple(float(item) for item in probs),  # type: ignore[arg-type]
    )


def _target_score(tree: Any, target_key: str | None) -> float | None:
    return tree_root_target(tree, target_key=target_key)


def _node_supervision_targets(
    trees: Sequence[Any],
    config: NeuralOperatorFamilyConfig,
    *,
    width: int,
    include_leaves: bool = True,
    include_merges: bool = True,
) -> list[tuple[list[list[float]], list[bool]]] | None:
    """Per-tree ``(targets, observed)`` node supervision in canonical trace order.

    Each tree contributes ``2L - 1`` rows following :mod:`treepo.schedule`
    (leaves ``0..L-1`` in encoder order, merges in merge order, root last).
    Leaf targets are read off the leaf objects; merge targets come from a
    tree's stored internal nodes, matched to trace positions by the contiguous
    leaf span they cover. Nodes without a consumable target are unobserved.
    The root row is always unobserved here — the root term supervises it.
    Returns ``None`` when no tree carries any observed node target.
    """

    allowed_units = _allowed_unit_set(config)
    out: list[tuple[list[list[float]], list[bool]]] = []
    any_observed = False
    for index, tree in enumerate(trees):
        rows, observed = _tree_node_targets(
            tree,
            config,
            width=int(width),
            index=index,
            allowed_units=allowed_units,
            include_leaves=bool(include_leaves),
            include_merges=bool(include_merges),
        )
        out.append((rows, observed))
        any_observed = any_observed or any(observed)
    return out if any_observed else None


def _tree_node_targets(
    tree: Any,
    config: NeuralOperatorFamilyConfig,
    *,
    width: int,
    index: int,
    allowed_units: frozenset[str] | None,
    include_leaves: bool = True,
    include_merges: bool = True,
) -> tuple[list[list[float]], list[bool]]:
    leaves = tuple(tree_leaves(tree) or ())
    leaf_count = max(1, len(leaves))
    n_nodes = 2 * leaf_count - 1
    targets = [[0.0] * int(width) for _ in range(n_nodes)]
    observed = [False] * n_nodes
    root_position = n_nodes - 1

    unit_ids = (
        tree_node_units(tree, index) if include_leaves and allowed_units is not None else None
    )
    for leaf_idx, leaf in enumerate(leaves):
        if not include_leaves:
            break
        # In a singleton tree the root is also the leaf. Root loss supervises
        # f; this row remains the distinct C1/leaf-g supervision channel.
        # Keeping both is intentional rather than duplicate bookkeeping.
        if unit_ids is not None and (
            leaf_idx >= len(unit_ids) or unit_ids[leaf_idx] not in allowed_units
        ):
            continue
        value = _node_target_value(leaf, config, width=width)
        if value is not None:
            targets[leaf_idx] = value
            observed[leaf_idx] = True

    if include_merges:
        for position, value in _merge_targets_by_position(
            tree,
            config,
            width=width,
            leaves=leaves,
            leaf_count=leaf_count,
            index=index,
            allowed_units=allowed_units,
        ):
            if position != root_position:
                targets[position] = value
                observed[position] = True
    return targets, observed


def _merge_targets_by_position(
    tree: Any,
    config: NeuralOperatorFamilyConfig,
    *,
    width: int,
    leaves: tuple[Any, ...],
    leaf_count: int,
    index: int = 0,
    allowed_units: frozenset[str] | None = None,
) -> list[tuple[int, list[float]]]:
    """Match stored internal nodes to trace positions by contiguous leaf span."""

    if leaf_count < 2:
        return []
    has_nodes = bool(getattr(tree, "nodes", None)) or (
        isinstance(tree, Mapping) and tree.get("nodes")
    )
    if not has_nodes:
        return []
    record = tree if isinstance(tree, TreeRecord) else TreeRecord.from_value(tree)
    record_leaves = record.leaves()
    if len(record_leaves) != len(leaves):
        return []
    leaf_index = {str(node.node_id): idx for idx, node in enumerate(record_leaves)}
    by_id = {str(node.node_id): node for node in record.nodes}

    span_cache: dict[str, tuple[int, int] | None] = {}

    def span_of(node_id: str) -> tuple[int, int] | None:
        if node_id in span_cache:
            return span_cache[node_id]
        span_cache[node_id] = None  # cycle guard
        if node_id in leaf_index:
            idx = leaf_index[node_id]
            span_cache[node_id] = (idx, idx)
            return span_cache[node_id]
        node = by_id.get(node_id)
        if node is None or not node.has_children():
            return None
        child_spans = [
            span_of(str(child))
            for child in (node.left_child_id, node.right_child_id)
            if child is not None
        ]
        if not child_spans or any(span is None for span in child_spans):
            return None
        lo = min(span[0] for span in child_spans)  # type: ignore[index]
        hi = max(span[1] for span in child_spans)  # type: ignore[index]
        covered = sum(span[1] - span[0] + 1 for span in child_spans)  # type: ignore[index]
        if covered != hi - lo + 1:
            return None  # children overlap or leave gaps: not a contiguous span
        span_cache[node_id] = (lo, hi)
        return span_cache[node_id]

    trace_spans = fold_with_trace(
        [(idx, idx) for idx in range(leaf_count)],
        lambda left, right: (left[0], right[1]),
        schedule="balanced",
    )
    position_of_span = {
        span: position for position, span in enumerate(trace_spans) if position >= leaf_count
    }

    from treepo.methods._grid_axes import tree_doc_id

    doc_id = tree_doc_id(tree, index)
    out: list[tuple[int, list[float]]] = []
    for node in record.nodes:
        if not node.has_children():
            continue
        if allowed_units is not None:
            nid = str(node.node_id)
            unit_keys = {f"{doc_id}::{nid}", f"{record.tree_id}::{nid}", record.unit_id(nid)}
            meta_uid = (node.metadata or {}).get("unit_id")
            if meta_uid is not None and str(meta_uid).strip():
                unit_keys.add(str(meta_uid).strip())
            if unit_keys.isdisjoint(allowed_units):
                continue
        span = span_of(str(node.node_id))
        if span is None:
            continue
        position = position_of_span.get(span)
        if position is None:
            continue
        value = _node_target_value(node, config, width=width)
        if value is not None:
            out.append((position, value))
    return out


def _node_target_value(
    node: Any,
    config: NeuralOperatorFamilyConfig,
    *,
    width: int,
) -> list[float] | None:
    meta = getattr(node, "metadata", None)
    meta = meta if isinstance(meta, Mapping) else {}
    exclusive = bool(getattr(config, "node_target_exclusive", False))
    if exclusive and not config.node_target_key:
        raise ValueError(
            "node_target_exclusive=True requires node_target_key to name the "
            "single metadata key node targets are read from"
        )
    candidates: list[Any] = []
    if config.node_target_key:
        candidates.append(meta.get(str(config.node_target_key)))
        if isinstance(node, Mapping):
            candidates.append(node.get(str(config.node_target_key)))
    if not exclusive:
        candidates.append(getattr(node, "label", None))
        if isinstance(node, Mapping):
            candidates.extend([node.get("label"), node.get("score")])
        candidates.extend([meta.get("score"), meta.get("oracle_score")])
    partial = bool(getattr(config, "node_target_partial", False))
    for candidate in candidates:
        value = _coerce_node_target(
            candidate,
            width=width,
            target_names=tuple(config.target_names or ()),
            partial=partial,
            distribution=bool(getattr(config, "node_target_distribution", False)),
        )
        if value is not None:
            return value
        if partial and isinstance(candidate, Mapping) and candidate:
            # An explicit named mapping whose coordinates are all missing is a
            # declared *unobserved* node (e.g. a teacher abstention). It must
            # never fall through to a later candidate such as the gold
            # ``label``/``score`` fallbacks.
            return None
    return None


def _coerce_node_target(
    value: Any,
    *,
    width: int,
    target_names: Sequence[str] = (),
    partial: bool = False,
    distribution: bool = False,
) -> list[Any] | None:
    if value is None or isinstance(value, (str, bytes, bool)):
        return None
    if isinstance(value, Mapping):
        if not target_names:
            return None
        if partial:
            return _partial_mapping_vector(
                value, target_names, width=width, distribution=distribution
            )
        vector = _mapping_vector(value, target_names, source="node target")
        if len(vector) != int(width):
            raise ValueError(
                f"node target width {len(vector)} does not match model width {int(width)}"
            )
        return vector
    scalar = _safe_float(value)
    if scalar is not None:
        return [scalar] if int(width) == 1 else None
    try:
        vector = [_safe_float(item) for item in value]
    except TypeError:
        return None
    if len(vector) != int(width) or any(item is None for item in vector):
        return None
    return [float(item) for item in vector]  # type: ignore[arg-type]


def _leaf_rollup_weights(
    trees: Sequence[Any],
    config: NeuralOperatorFamilyConfig,
    *,
    max_leaves: int,
) -> list[list[float]]:
    """Per-tree normalized leaf rollup weights, padded to ``max_leaves``.

    With ``rollup_weight_key`` unset every leaf weighs equally (exact for
    single-qsentence leaves). With a key set, every leaf must carry a
    non-negative weight under that key in its metadata — additive rollups are
    only exact when the weights are the true unit counts, so a missing weight
    is an error, not a silent 1.0.
    """

    key = config.rollup_weight_key
    out: list[list[float]] = []
    for index, tree in enumerate(trees):
        leaves = tuple(tree_leaves(tree) or ())
        if not key:
            raw = [1.0] * max(1, len(leaves))
        else:
            raw = []
            for leaf_idx, leaf in enumerate(leaves):
                value = _leaf_metadata_value(leaf, str(key))
                weight = _safe_float(value)
                if weight is None or weight < 0.0:
                    raise ValueError(
                        f"rollup_weight_key={key!r} is missing or invalid on leaf "
                        f"{leaf_idx} of tree {index} (got {value!r}); additive "
                        "rollups need a non-negative weight on every leaf"
                    )
                raw.append(weight)
            if not raw:
                raw = [1.0]
        total = float(sum(raw))
        if total <= 0.0:
            raise ValueError(
                f"tree {index} has zero total rollup weight; at least one leaf "
                "must carry positive weight"
            )
        normalized = [value / total for value in raw]
        padded = normalized[: int(max_leaves)]
        padded.extend([0.0] * (int(max_leaves) - len(padded)))
        out.append(padded)
    return out


def _leaf_metadata_value(leaf: Any, key: str) -> Any:
    meta = getattr(leaf, "metadata", None)
    if isinstance(meta, Mapping) and key in meta:
        return meta.get(key)
    if isinstance(leaf, Mapping):
        inner = leaf.get("metadata")
        if isinstance(inner, Mapping) and key in inner:
            return inner.get(key)
        return leaf.get(key)
    return getattr(leaf, key, None)


def _allowed_unit_set(config: NeuralOperatorFamilyConfig) -> frozenset[str] | None:
    units = getattr(config, "supervised_node_units", None)
    if units is None:
        return None
    return frozenset(str(unit) for unit in units)


def _allowed_root_set(config: NeuralOperatorFamilyConfig) -> frozenset[str] | None:
    units = getattr(config, "root_observed_doc_ids", None)
    if units is None:
        return None
    return frozenset(str(unit) for unit in units)


__all__ = [
    "TargetDistribution",
    "_leaf_rollup_weights",
    "_node_supervision_targets",
    "_node_target_value",
    "_target_rows",
    "_target_score",
    "_target_vector",
    "_vector_by_key",
]
