"""First-class grid axes for ``treepo.fit``: doc-gold-n, local-label-mix, seed.

Phase 3 of ``docs/treepo_fit_grid_upgrade_plan_2026_07_10.md`` promotes three
supervision-grid knobs that ThinkingTrees expresses across three separate
scripts today into validated spec fields with pinned, deterministic selection
and persisted provenance:

* ``doc_gold_n`` — how many documents contribute gold document-level labels.
  Selection is drawn from a single per-seed permutation and taken as a prefix,
  so cells at increasing ``n`` are nested (``n=25 ⊂ n=50 ⊂ n=100``) and every
  cell at the same ``(seed, n)`` trains on the identical subset. The selected
  ids are persisted so the split is pinned, never resampled.
* ``local_label_mix`` — one enum (``none`` / ``llm_distilled`` /
  ``gold_fraction``) unifying node-level supervision. ``gold_fraction`` keeps
  gold node labels on a deterministic ``p``-fraction of nodes (pinned like the
  document split); ``llm_distilled`` routes to a cached-teacher predictor.
* ``seed`` — one seed per ``fit()`` call; the grid expander crosses a
  ``seeds`` list into one fully specified cell per combination.

The per-node loss machinery that consumes ``gold_fraction`` / ``llm_distilled``
node labels lands in Phases 1-2; this module establishes the validated axis
surface, the pinned selection, and the provenance now.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Mapping, Sequence

LOCAL_LABEL_MIXES: tuple[str, ...] = ("none", "llm_distilled", "gold_fraction", "pre_attached")
DEFAULT_LOCAL_LABEL_MIX = "none"

# backend_config keys that can carry the cached-teacher node predictor used by
# the ``llm_distilled`` mix.
NODE_PREDICTOR_KEYS: tuple[str, ...] = ("node_oracle_predictor", "predict_fn")


@dataclass(frozen=True)
class GridAxes:
    """Validated view of the three first-class grid axes for one ``fit`` cell."""

    doc_gold_n: int | None = None
    root_observed_doc_ids: tuple[str, ...] | None = None
    local_label_mix: str = DEFAULT_LOCAL_LABEL_MIX
    gold_fraction_p: float = 1.0
    distilled_labels_path: str | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.doc_gold_n is not None and int(self.doc_gold_n) < 0:
            raise ValueError(
                f"doc_gold_n must be a non-negative int or None, got {self.doc_gold_n!r}"
            )
        if self.root_observed_doc_ids is not None:
            values = tuple(str(value) for value in self.root_observed_doc_ids)
            if len(values) != len(set(values)):
                raise ValueError("root_observed_doc_ids must not contain duplicates")
        if self.local_label_mix not in LOCAL_LABEL_MIXES:
            raise ValueError(
                f"local_label_mix must be one of {LOCAL_LABEL_MIXES}, got {self.local_label_mix!r}"
            )
        p = float(self.gold_fraction_p)
        if p < 0.0 or p > 1.0:
            raise ValueError(f"gold_fraction_p must be in [0, 1], got {self.gold_fraction_p!r}")

    @classmethod
    def from_spec(cls, spec: Any) -> "GridAxes":
        doc_gold_n = getattr(spec, "doc_gold_n", None)
        root_observed_doc_ids = getattr(spec, "root_observed_doc_ids", None)
        return cls(
            doc_gold_n=None if doc_gold_n is None else int(doc_gold_n),
            root_observed_doc_ids=(
                None
                if root_observed_doc_ids is None
                else tuple(str(value) for value in root_observed_doc_ids)
            ),
            local_label_mix=str(getattr(spec, "local_label_mix", None) or DEFAULT_LOCAL_LABEL_MIX),
            gold_fraction_p=float(
                getattr(spec, "gold_fraction_p", 1.0)
                if getattr(spec, "gold_fraction_p", None) is not None
                else 1.0
            ),
            distilled_labels_path=(
                None
                if getattr(spec, "distilled_labels_path", None) is None
                else str(spec.distilled_labels_path)
            ),
            seed=int(getattr(spec, "seed", 0) or 0),
        )


def tree_doc_id(tree: Any, index: int) -> str:
    """Stable document id for an arbitrary train trace/tree."""
    for attr in ("doc_id", "tree_id", "id"):
        value = getattr(tree, attr, None)
        if value is not None:
            return str(value)
    if isinstance(tree, Mapping):
        for key in ("doc_id", "tree_id", "id"):
            if tree.get(key) is not None:
                return str(tree[key])
    return f"index_{int(index)}"


def tree_node_units(tree: Any, index: int) -> list[str]:
    """Stable per-node unit ids (``doc_id::node``) for one tree's leaves."""
    from treepo.tree import tree_leaves

    doc_id = tree_doc_id(tree, index)
    leaves = tree_leaves(tree)
    if leaves is None and isinstance(tree, Mapping):
        leaves = tree.get("leaves")
    units: list[str] = []
    for leaf_idx, leaf in enumerate(list(leaves or ())):
        node_id = (
            getattr(leaf, "qid", None)
            or getattr(leaf, "node_id", None)
            or getattr(leaf, "id", None)
        )
        if node_id is None and isinstance(leaf, Mapping):
            node_id = leaf.get("qid") or leaf.get("node_id") or leaf.get("id")
        if node_id is None:
            node_id = f"leaf_{leaf_idx}"
        units.append(f"{doc_id}::{node_id}")
    return units


def select_gold_docs(
    traces: Sequence[Any],
    *,
    doc_gold_n: int | None,
    seed: int,
    root_observed_doc_ids: Sequence[str] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Pin a nested prefix of documents whose gold labels are used.

    A single permutation is drawn per ``seed`` and taken as a prefix, so
    ``doc_gold_n=25 ⊂ 50 ⊂ 100`` for a fixed seed. ``doc_gold_n=None`` keeps the
    full population (today's default). Returns the selected traces and a
    provenance record carrying the pinned selected doc ids.
    """
    population = list(traces or ())
    doc_ids = [tree_doc_id(tree, idx) for idx, tree in enumerate(population)]
    n_total = len(population)

    if root_observed_doc_ids is not None:
        requested = [str(value) for value in root_observed_doc_ids]
        if len(requested) != len(set(requested)):
            raise ValueError("root_observed_doc_ids must not contain duplicates")
        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError(
                "explicit root_observed_doc_ids need unique document ids in the training pool"
            )
        missing = sorted(set(requested).difference(doc_ids))
        if missing:
            raise ValueError(
                f"root_observed_doc_ids contains ids absent from the training pool: {missing[:5]!r}"
            )
        if doc_gold_n is not None and int(doc_gold_n) != len(requested):
            raise ValueError(
                "doc_gold_n must equal len(root_observed_doc_ids) when both are supplied "
                f"(got {doc_gold_n!r} and {len(requested)})"
            )
        requested_set = set(requested)
        selected = [tree for tree, doc_id in zip(population, doc_ids) if doc_id in requested_set]
        selected_ids = list(requested)
        prefix_nested = False
        selection_source = "explicit_root_observed_doc_ids"
    elif doc_gold_n is None or int(doc_gold_n) >= n_total:
        selected = list(population)
        selected_ids = list(doc_ids)
        prefix_nested = False
        selection_source = "all_documents"
    else:
        k = max(0, int(doc_gold_n))
        order = list(range(n_total))
        random.Random(int(seed)).shuffle(order)
        prefix = order[:k]
        selected = [population[i] for i in prefix]
        selected_ids = [doc_ids[i] for i in prefix]
        prefix_nested = True
        selection_source = "seeded_prefix"

    provenance = {
        "doc_gold_n": None if doc_gold_n is None else int(doc_gold_n),
        "seed": int(seed),
        "population_size": n_total,
        "selected_count": len(selected_ids),
        "selected_doc_ids": selected_ids,
        "nested_prefix": prefix_nested,
        "selection_source": selection_source,
    }
    return selected, provenance


def _resolve_node_predictor(backend_config: Mapping[str, Any]) -> Callable[..., Any] | None:
    for key in NODE_PREDICTOR_KEYS:
        candidate = backend_config.get(key)
        if callable(candidate):
            return candidate
    return None


def resolve_label_mix(
    traces: Sequence[Any],
    *,
    axes: GridAxes,
    backend_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the node-label mix and pin its selection/source.

    * ``none`` — root-only supervision; no node labels.
    * ``gold_fraction`` — keep gold node labels on a deterministic ``p``-fraction
      of nodes (pinned per seed like the document split).
    * ``llm_distilled`` — resolve a cached-teacher node source; error with a
      clear message when none is configured. Loading and attaching the labels
      happens in ``treepo.methods._distilled`` once the source is pinned here.
    """
    mix = axes.local_label_mix
    provenance: dict[str, Any] = {"mix": mix, "seed": int(axes.seed)}

    if mix == "none":
        provenance["node_labels"] = "root_only"
        return provenance

    if mix == "gold_fraction":
        units: list[str] = []
        for idx, tree in enumerate(list(traces or ())):
            units.extend(tree_node_units(tree, idx))
        n_nodes = len(units)
        p = float(axes.gold_fraction_p)
        explicit_units = backend_config.get("supervised_node_units")
        if explicit_units is not None:
            selected_units = [str(value) for value in explicit_units]
            if len(selected_units) != len(set(selected_units)):
                raise ValueError("backend supervised_node_units must not contain duplicates")
            missing = sorted(set(selected_units).difference(units))
            if missing:
                raise ValueError(
                    "backend supervised_node_units contains ids absent from the "
                    f"training pool: {missing[:5]!r}"
                )
            declared_population = int(
                backend_config.get("supervised_node_population_size", n_nodes)
            )
            if declared_population < len(selected_units):
                raise ValueError(
                    "supervised_node_population_size cannot be smaller than the "
                    "explicit supervised_node_units mask"
                )
            provenance.update(
                {
                    "gold_fraction_p": p,
                    "population_node_count": declared_population,
                    "loaded_leaf_unit_count": n_nodes,
                    "selected_node_count": len(selected_units),
                    "selected_node_units": selected_units,
                    "selection_source": "backend_supervised_node_units",
                    "selection_probability": (
                        len(selected_units) / declared_population
                        if declared_population > 0
                        else 0.0
                    ),
                    "population_id": backend_config.get("supervised_node_population_id"),
                    "state_source": "f_states",
                }
            )
            return provenance
        if p >= 1.0:
            k = n_nodes
        elif p <= 0.0:
            k = 0
        else:
            k = max(1, int(round(p * n_nodes)))
        order = list(range(n_nodes))
        random.Random(int(axes.seed)).shuffle(order)
        chosen = sorted(order[:k])
        provenance.update(
            {
                "gold_fraction_p": p,
                "population_node_count": n_nodes,
                "selected_node_count": len(chosen),
                "selected_node_units": [units[i] for i in chosen],
                "selection_source": "seeded_prefix",
                "selection_probability": (len(chosen) / n_nodes if n_nodes else 0.0),
                "state_source": "f_states",  # gold-leak guard (project memory)
            }
        )
        return provenance

    if mix == "pre_attached":
        # Provider-neutral contract: the caller attached node targets to the
        # training trees' metadata under ``node_target_key`` and declares their
        # provenance. fit consumes that key exclusively (no gold fallback) and
        # the canonical label cost reports the declared source.
        key = backend_config.get("node_target_key")
        if not key:
            raise ValueError("local_label_mix='pre_attached' requires backend_config['node_target_key']")
        if backend_config.get("node_target_exclusive") is not True:
            raise ValueError(
                "local_label_mix='pre_attached' requires node_target_exclusive=True "
                "(pre-attached targets must never fall back to gold node labels)"
            )
        declared = backend_config.get("node_label_provenance")
        if not isinstance(declared, Mapping) or not str(declared.get("source") or "").strip():
            raise ValueError(
                "local_label_mix='pre_attached' requires backend_config['node_label_provenance'] "
                "with a non-empty 'source' (e.g. 'teacher', 'mixed')"
            )
        provenance.update(
            {
                "labels_source": "pre_attached",
                "node_target_key": str(key),
                "declared_source": str(declared["source"]),
                "declared_provenance": _jsonable(declared),
            }
        )
        return provenance

    # mix == "llm_distilled"
    predictor = _resolve_node_predictor(backend_config)
    labels_path = axes.distilled_labels_path
    if predictor is None and not labels_path:
        raise ValueError(
            "local_label_mix='llm_distilled' needs a cached-teacher node source: "
            "set spec.distilled_labels_path to a teacher_node_rows.jsonl path, or "
            "provide a callable in backend_config['node_oracle_predictor'] "
            "(or backend_config['predict_fn']); fit() attaches the labels via "
            "treepo.distilled and trains on them with no LLM client."
        )
    if labels_path:
        provenance.update(
            {"labels_source": "cached_jsonl", "distilled_labels_path": str(labels_path)}
        )
    else:
        provenance.update(
            {
                "labels_source": "node_oracle_predictor",
                "predictor": getattr(predictor, "__name__", type(predictor).__name__),
            }
        )
    return provenance


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def apply_grid_axes(
    traces: Sequence[Any],
    *,
    axes: GridAxes,
    backend_config: Mapping[str, Any],
) -> tuple[list[Any], dict[str, Any]]:
    """Apply the doc-gold and label-mix axes; return traces + full provenance."""
    population = list(traces or ())
    selected, doc_provenance = select_gold_docs(
        population,
        doc_gold_n=axes.doc_gold_n,
        seed=axes.seed,
        root_observed_doc_ids=axes.root_observed_doc_ids,
    )
    masked_full_pool = axes.root_observed_doc_ids is not None
    training_traces = population if masked_full_pool else selected
    doc_provenance.update(
        {
            "observation_mode": (
                "masked_full_training_pool" if masked_full_pool else "training_subset"
            ),
            "training_pool_count": len(training_traces),
        }
    )
    label_provenance = resolve_label_mix(training_traces, axes=axes, backend_config=backend_config)
    provenance = {
        "seed": int(axes.seed),
        "doc_gold": doc_provenance,
        "local_label_mix": label_provenance,
    }
    return training_traces, provenance


def expand_grid_cells(
    *,
    seeds: Sequence[int] = (0,),
    doc_gold_ns: Sequence[int | None] = (None,),
    local_label_mixes: Sequence[str] = (DEFAULT_LOCAL_LABEL_MIX,),
    leaf_unit_counts: Sequence[int] = (1,),
    gold_fraction_p: float = 1.0,
    base: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Cartesian expansion of the grid axes into fully specified cells.

    One cell per ``(seed, doc_gold_n, local_label_mix, leaf_unit_count)``
    combination. Every mix name is validated up front so a bad axis fails at
    expansion time rather than mid-run. ``gold_fraction_p`` is attached only to
    ``gold_fraction`` cells.
    """
    mixes = tuple(str(m) for m in (local_label_mixes or (DEFAULT_LOCAL_LABEL_MIX,)))
    for mix in mixes:
        if mix not in LOCAL_LABEL_MIXES:
            raise ValueError(f"local_label_mix must be one of {LOCAL_LABEL_MIXES}, got {mix!r}")
    base_cell = dict(base or {})
    cells: list[dict[str, Any]] = []
    for seed, doc_gold_n, mix, leaf_count in product(
        tuple(seeds or (0,)),
        tuple(doc_gold_ns or (None,)),
        mixes,
        tuple(leaf_unit_counts or (1,)),
    ):
        cell = dict(base_cell)
        cell.update(
            {
                "seed": int(seed),
                "doc_gold_n": None if doc_gold_n is None else int(doc_gold_n),
                "local_label_mix": str(mix),
                "leaf_unit_count": max(1, int(leaf_count or 1)),
            }
        )
        if mix == "gold_fraction":
            cell["gold_fraction_p"] = float(gold_fraction_p)
        cells.append(cell)
    return tuple(cells)


__all__ = [
    "DEFAULT_LOCAL_LABEL_MIX",
    "GridAxes",
    "LOCAL_LABEL_MIXES",
    "NODE_PREDICTOR_KEYS",
    "apply_grid_axes",
    "expand_grid_cells",
    "resolve_label_mix",
    "select_gold_docs",
    "tree_doc_id",
    "tree_node_units",
]
