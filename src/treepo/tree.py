"""Minimal labeled tree records for treepo examples and adapters.

``TreeRecord`` is the package-owned tree artifact shape. It is intentionally
small: it stores stable topology, optional labels/states, and JSONable metadata
without imposing a training runtime.
"""

from __future__ import annotations

from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import asdict, dataclass, field, is_dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from treepo.common import jsonable
from treepo.state import TaskState, make_unit_id, state_from_value, state_to_dict


@dataclass(frozen=True)
class TreeNode:
    """One labeled unit in a composable tree."""

    node_id: str
    unit_type: str = "node"
    text: str = ""
    level: int | None = None
    position: int | None = None
    parent_id: str | None = None
    left_child_id: str | None = None
    right_child_id: str | None = None
    label: Any = None
    state: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_value(cls, value: Any) -> "TreeNode":
        if isinstance(value, TreeNode):
            return value
        if isinstance(value, MappingABC):
            row = dict(value)
            return cls(
                node_id=str(row.get("node_id") or row.get("id") or ""),
                unit_type=str(row.get("unit_type") or row.get("kind") or "node"),
                text=str(row.get("text") or row.get("content") or ""),
                level=_optional_int(row.get("level")),
                position=_optional_int(row.get("position")),
                parent_id=_optional_str(row.get("parent_id")),
                left_child_id=_optional_str(row.get("left_child_id")),
                right_child_id=_optional_str(row.get("right_child_id")),
                label=_maybe_json(row.get("label_json", row.get("label", row.get("score")))),
                state=state_from_value(_maybe_json(row.get("state_json", row.get("state")))),
                metadata=dict(_maybe_json(row.get("metadata_json", row.get("metadata") or {})) or {}),
            )
        return cls(
            node_id=str(getattr(value, "node_id", getattr(value, "id", ""))),
            unit_type=str(getattr(value, "unit_type", getattr(value, "kind", "node"))),
            text=str(getattr(value, "text", getattr(value, "content", "")) or ""),
            level=_optional_int(getattr(value, "level", None)),
            position=_optional_int(getattr(value, "position", None)),
            parent_id=_optional_str(getattr(value, "parent_id", None)),
            left_child_id=_optional_str(getattr(value, "left_child_id", None)),
            right_child_id=_optional_str(getattr(value, "right_child_id", None)),
            label=getattr(value, "label", getattr(value, "score", None)),
            state=state_from_value(getattr(value, "state", None)),
            metadata=dict(getattr(value, "metadata", None) or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": str(self.node_id),
            "unit_type": str(self.unit_type),
            "text": str(self.text or ""),
            "level": self.level,
            "position": self.position,
            "parent_id": self.parent_id,
            "left_child_id": self.left_child_id,
            "right_child_id": self.right_child_id,
            "label": jsonable(self.label),
            "state": state_to_dict(self.state),
            "metadata": {str(k): jsonable(v) for k, v in dict(self.metadata or {}).items()},
        }

    def has_children(self) -> bool:
        return bool(self.left_child_id or self.right_child_id)

    def supervised_value(self) -> Any:
        if self.state is not None:
            return self.state
        return self.label


@dataclass(frozen=True)
class TreeRecord:
    """A small JSONable labeled tree artifact."""

    tree_id: str
    doc_id: str | None = None
    text: str = ""
    root_label: Any = None
    nodes: Sequence[TreeNode | Mapping[str, Any] | Any] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized = tuple(TreeNode.from_value(node) for node in (self.nodes or ()))
        object.__setattr__(self, "nodes", normalized)
        if self.doc_id is None:
            object.__setattr__(self, "doc_id", str(self.tree_id))

    @classmethod
    def from_value(cls, value: Any) -> "TreeRecord":
        if isinstance(value, TreeRecord):
            return value
        if isinstance(value, MappingABC):
            row = dict(value)
            nodes = _normalize_nodes(row.get("nodes", ()), levels=row.get("levels"))
            return cls(
                tree_id=str(row.get("tree_id") or row.get("doc_id") or row.get("id") or "tree"),
                doc_id=_optional_str(row.get("doc_id")),
                text=str(row.get("text") or row.get("document_text") or ""),
                root_label=_maybe_json(row.get("root_label_json", row.get("root_label", row.get("document_score")))),
                nodes=nodes,
                metadata=dict(_maybe_json(row.get("metadata_json", row.get("metadata") or {})) or {}),
            )
        meta = dict(getattr(value, "metadata", None) or {})
        raw_nodes = _normalize_nodes(getattr(value, "nodes", ()), levels=getattr(value, "levels", None))
        return cls(
            tree_id=str(
                getattr(value, "tree_id", None)
                or getattr(value, "doc_id", None)
                or meta.get("tree_id")
                or meta.get("doc_id")
                or "tree"
            ),
            doc_id=_optional_str(getattr(value, "doc_id", meta.get("doc_id", None))),
            text=str(getattr(value, "text", getattr(value, "document_text", "")) or ""),
            root_label=getattr(value, "root_label", getattr(value, "document_score", meta.get("root_label", None))),
            nodes=raw_nodes,
            metadata=meta,
        )

    @classmethod
    def load(cls, path: Path | str) -> "TreeRecord":
        return cls.from_value(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": str(self.tree_id),
            "doc_id": self.doc_id,
            "text": str(self.text or ""),
            "root_label": jsonable(self.root_label),
            "nodes": [node.to_dict() for node in self.nodes],
            "levels": self.levels(),
            "metadata": {str(k): jsonable(v) for k, v in dict(self.metadata or {}).items()},
        }

    def get_node(self, node_id: Any) -> TreeNode | None:
        needle = str(node_id)
        for node in self.nodes:
            if str(node.node_id) == needle:
                return node
        return None

    def levels(self) -> list[list[str]]:
        buckets: dict[int, list[tuple[int, int, str]]] = {}
        for idx, node in enumerate(self.nodes):
            level = 0 if node.level is None else int(node.level)
            position = idx if node.position is None else int(node.position)
            buckets.setdefault(level, []).append((position, idx, str(node.node_id)))
        return [[node_id for _, _, node_id in sorted(rows)] for _, rows in sorted(buckets.items())]

    def root(self) -> TreeNode | None:
        roots = [node for node in self.nodes if str(node.unit_type) == "root"]
        if roots:
            return roots[-1]
        child_ids = {
            child
            for node in self.nodes
            for child in (_optional_str(node.left_child_id), _optional_str(node.right_child_id))
            if child is not None
        }
        candidates = [
            node
            for node in self.nodes
            if str(node.node_id) not in child_ids and node.parent_id is None
        ]
        if not candidates:
            candidates = [node for node in self.nodes if str(node.node_id) not in child_ids]
        if candidates:
            return sorted(candidates, key=lambda node: (-1 if node.level is None else int(node.level), node.position or 0))[-1]
        return None

    def leaves(self) -> tuple[TreeNode, ...]:
        # A node is internal if it points at children or if any node names it
        # as parent; parent_id edges carry topology even when a wide node has
        # more children than the two child-id slots.
        parent_ids = {
            str(node.parent_id) for node in self.nodes if node.parent_id is not None
        }
        return tuple(
            node
            for node in self.nodes
            if not node.has_children() and str(node.node_id) not in parent_ids
        )

    def unit_id(self, node_id: Any) -> str:
        return make_unit_id(self.tree_id, node_id)


def _normalize_nodes(value: Any, *, levels: Any = None) -> tuple[TreeNode, ...]:
    raw_nodes = value
    if isinstance(raw_nodes, MappingABC):
        by_id = {str(key): TreeNode.from_value(node) for key, node in raw_nodes.items()}
    elif isinstance(raw_nodes, SequenceABC) and not isinstance(raw_nodes, (str, bytes)):
        converted = [TreeNode.from_value(node) for node in raw_nodes]
        by_id = {str(node.node_id): node for node in converted}
    else:
        by_id = {}
    ordered: list[TreeNode] = []
    seen: set[str] = set()
    if isinstance(levels, SequenceABC) and not isinstance(levels, (str, bytes)):
        for level_idx, level_ids in enumerate(levels):
            if not isinstance(level_ids, SequenceABC) or isinstance(level_ids, (str, bytes)):
                continue
            for position, raw_id in enumerate(level_ids):
                node_id = str(raw_id)
                node = by_id.get(node_id)
                if node is None:
                    continue
                ordered.append(_with_tree_position(node, level=level_idx, position=position))
                seen.add(node_id)
    for node in by_id.values():
        if str(node.node_id) not in seen:
            ordered.append(node)
    return tuple(ordered)


def _with_tree_position(node: TreeNode, *, level: int, position: int) -> TreeNode:
    return TreeNode(
        node_id=node.node_id,
        unit_type=node.unit_type,
        text=node.text,
        level=node.level if node.level is not None else int(level),
        position=node.position if node.position is not None else int(position),
        parent_id=node.parent_id,
        left_child_id=node.left_child_id,
        right_child_id=node.right_child_id,
        label=node.label,
        state=node.state,
        metadata=node.metadata,
    )


def load_tree_records(path: Path | str) -> list[TreeRecord]:
    """Load tree records from a JSON file, JSONL file, or directory of both."""

    root = Path(path)
    if root.is_dir():
        out: list[TreeRecord] = []
        for child in sorted(root.glob("*.json")):
            out.append(TreeRecord.load(child))
        for child in sorted(root.glob("*.jsonl")):
            out.extend(load_tree_records(child))
        return out
    if root.suffix.lower() == ".jsonl":
        records: list[TreeRecord] = []
        with root.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    records.append(TreeRecord.from_value(json.loads(text)))
        return records
    return [TreeRecord.load(root)]


def write_tree_records_jsonl(path: Path | str, trees: Sequence[Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for tree in trees:
            handle.write(json.dumps(TreeRecord.from_value(tree).to_dict(), sort_keys=True) + "\n")
    return out


def iter_tree_units(tree: Any, *, order: str = "levels") -> tuple[TreeNode, ...]:
    """Return nodes from a tree in a stable order.

    Inputs are normalized through ``TreeRecord``, so any tree-like value
    works. ``order="levels"`` walks level by level from the leaves;
    ``order="root_first"`` puts the root ahead of the remaining nodes.
    """

    record = TreeRecord.from_value(tree)
    if order == "root_first":
        root = record.root()
        return tuple(
            ([] if root is None else [root])
            + [node for node in record.nodes if root is None or node.node_id != root.node_id]
        )
    if order == "levels":
        by_id = {str(node.node_id): node for node in record.nodes}
        return tuple(
            by_id[node_id]
            for level in record.levels()
            for node_id in level
            if node_id in by_id
        )
    raise ValueError("order must be 'levels' or 'root_first'")


def validate_tree_record(tree: Any) -> tuple[str, ...]:
    """Return structural validation errors for a ``TreeRecord``.

    The function is intentionally non-throwing so examples can include validation
    summaries in artifacts while still deciding how strict to be.
    """

    record = TreeRecord.from_value(tree)
    errors: list[str] = []
    if not str(record.tree_id or ""):
        errors.append("tree_id is required")
    node_ids = [str(node.node_id) for node in record.nodes]
    if any(not node_id for node_id in node_ids):
        errors.append("all nodes require node_id")
    seen: set[str] = set()
    for node_id in node_ids:
        if node_id in seen:
            errors.append(f"duplicate node_id: {node_id}")
        seen.add(node_id)
    node_set = set(node_ids)
    by_id = {str(node.node_id): node for node in record.nodes}
    for node in record.nodes:
        node_id = str(node.node_id)
        if node.parent_id is not None and str(node.parent_id) not in node_set:
            errors.append(f"node {node_id} parent_id does not exist: {node.parent_id}")
        for child_key, child_id in (("left_child_id", node.left_child_id), ("right_child_id", node.right_child_id)):
            if child_id is not None and str(child_id) not in node_set:
                errors.append(f"node {node_id} {child_key} does not exist: {child_id}")
            child = by_id.get(str(child_id)) if child_id is not None else None
            if child is not None and child.parent_id is not None and str(child.parent_id) != node_id:
                errors.append(f"node {child.node_id} parent_id disagrees with parent {node_id}")
    if record.nodes and record.root() is None:
        errors.append("tree has nodes but no root candidate")
    return tuple(errors)


def tree_summary(tree: Any) -> dict[str, Any]:
    """Return a compact JSONable topology and supervision summary."""

    record = TreeRecord.from_value(tree)
    leaves = record.leaves()
    root = record.root()
    return {
        "tree_id": str(record.tree_id),
        "doc_id": record.doc_id,
        "n_nodes": len(record.nodes),
        "n_leaves": len(leaves),
        "n_internal": len(record.nodes) - len(leaves),
        "root_node_id": None if root is None else str(root.node_id),
        "levels": record.levels(),
        "has_root_label": record.root_label is not None,
        "n_labeled_nodes": sum(1 for node in record.nodes if node.label is not None),
        "n_state_nodes": sum(1 for node in record.nodes if node.state is not None),
        "validation_errors": list(validate_tree_record(record)),
    }


def local_law_rows_from_tree_records(
    trees: Sequence[Any],
    *,
    default_observed: bool | None = None,
    default_propensity: float = 1.0,
    default_node_weight: float = 1.0,
) -> tuple[Any, ...]:
    """Build local-law rows from explicit node-level loss annotations.

    Nodes opt in by placing ``proxy_loss`` or ``local_law_proxy_loss`` in their
    metadata. Optional metadata keys include ``oracle_loss``, ``observed``,
    ``propensity``, ``node_weight``, ``law_kind``, and ``row_id``. This helper
    standardizes row identity and tree metadata; losses come only from explicit
    node metadata.
    """

    from treepo.local_law import LawKind, LocalLawAuditRow

    rows: list[LocalLawAuditRow] = []
    for tree_idx, raw_tree in enumerate(trees):
        record = TreeRecord.from_value(raw_tree)
        # TreeRecord levels count up from the leaves (leaf level 0, root
        # highest); the local-law depth convention puts the root at depth 0
        # with weight gamma^depth. Convert here so gamma discounts deep nodes.
        max_level = max(
            (int(node.level) for node in record.nodes if node.level is not None),
            default=0,
        )
        # Pre-index unique child sets once per tree in O(N) rather than scanning
        # record.nodes for every node in _infer_law_kind (O(N^2)).
        children_by_node: dict[str, set[str]] = {}
        for tree_node in record.nodes:
            nid = str(tree_node.node_id)
            cset = children_by_node.setdefault(nid, set())
            if tree_node.left_child_id is not None:
                cset.add(str(tree_node.left_child_id))
            if tree_node.right_child_id is not None:
                cset.add(str(tree_node.right_child_id))
            if tree_node.parent_id is not None:
                children_by_node.setdefault(str(tree_node.parent_id), set()).add(nid)
        tree_meta_json = jsonable(record.metadata)
        tree_id_str = str(record.tree_id)
        for node in iter_tree_units(record, order="levels"):
            node_meta = node.metadata if isinstance(node.metadata, MappingABC) else {}
            proxy_loss = _first_present(node_meta, "proxy_loss", "local_law_proxy_loss")
            if proxy_loss is None:
                continue
            oracle_loss = _first_present(node_meta, "oracle_loss", "local_law_oracle_loss")
            observed_raw = _first_present(node_meta, "observed", "local_law_observed")
            observed = _bool_value(
                observed_raw,
                default=(oracle_loss is not None if default_observed is None else bool(default_observed)),
            )
            if observed and oracle_loss is None:
                raise ValueError(f"observed local-law node {record.tree_id}:{node.node_id} requires oracle_loss")
            law_kind = _first_present(node_meta, "law_kind", "local_law_kind")
            if law_kind is None:
                n_children = len(children_by_node.get(str(node.node_id), ()))
                if n_children == 0:
                    law_kind = "leaf_preservation"
                elif n_children == 1:
                    law_kind = "on_range_idempotence"
                else:
                    law_kind = "merge_preservation"
            law = LawKind.from_value(law_kind)
            node_id_str = str(node.node_id)
            row_id = str(
                _first_present(node_meta, "row_id", "local_law_row_id")
                or f"{tree_id_str}:{node_id_str}:{law.value}"
            )
            propensity = _float_or_default(
                _first_present(node_meta, "propensity", "local_law_propensity"),
                default_propensity,
            )
            node_weight = _float_or_default(
                _first_present(node_meta, "node_weight", "local_law_node_weight"),
                default_node_weight,
            )
            rows.append(
                LocalLawAuditRow(
                    row_id=row_id,
                    law_kind=law,
                    proxy_loss=float(proxy_loss),
                    oracle_loss=None if oracle_loss is None else float(oracle_loss),
                    observed=observed,
                    propensity=float(propensity),
                    node_weight=float(node_weight),
                    depth=0 if node.level is None else max_level - int(node.level),
                    metadata={
                        "tree_index": tree_idx,
                        "tree_id": tree_id_str,
                        "doc_id": record.doc_id,
                        "node_id": node_id_str,
                        "unit_id": record.unit_id(node.node_id),
                        "unit_type": str(node.unit_type),
                        "level": node.level,
                        "position": node.position,
                        "parent_id": node.parent_id,
                        "left_child_id": node.left_child_id,
                        "right_child_id": node.right_child_id,
                        "tree_metadata": dict(tree_meta_json) if isinstance(tree_meta_json, dict) else tree_meta_json,
                        "node_metadata": jsonable(node_meta),
                    },
                )
            )
    return tuple(rows)


def _first_present(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _bool_value(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "observed"}
    return bool(value)


def _float_or_default(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    return float(value)


def _infer_law_kind(node: TreeNode, tree: TreeRecord) -> str:
    node_id = str(node.node_id)
    child_ids: list[str] = []
    for child_id in (node.left_child_id, node.right_child_id):
        if child_id is not None:
            cid = str(child_id)
            if cid not in child_ids:
                child_ids.append(cid)
    for candidate in tree.nodes:
        if candidate.parent_id is not None and str(candidate.parent_id) == node_id:
            cid = str(candidate.node_id)
            if cid not in child_ids:
                child_ids.append(cid)
    if not child_ids:
        return "leaf_preservation"
    if len(child_ids) == 1:
        return "on_range_idempotence"
    return "merge_preservation"


def build_balanced_tree_record(
    tree_id: str,
    leaves: Sequence[TreeNode | Mapping[str, Any] | str],
    *,
    doc_id: str | None = None,
    text: str | None = None,
    root_label: Any = None,
    metadata: Mapping[str, Any] | None = None,
    merge_metadata_fn: Callable[[TreeNode, TreeNode, int, int], Mapping[str, Any]] | None = None,
    merge_label_fn: Callable[[TreeNode, TreeNode, int, int], Any] | None = None,
    merge_state_fn: Callable[[TreeNode, TreeNode, int, int], Any] | None = None,
    root_node_id: str = "root",
    join_text: str = "\n",
) -> TreeRecord:
    """Build a canonical balanced binary ``TreeRecord`` with ``2L - 1`` nodes.

    Uses :func:`treepo.schedule.merge_order` with ``schedule="balanced"`` so
    odd leaves carry directly upward into their parent merge without fake unary
    odd-carry nodes. For ``L == 1``, returns a single root-leaf node.
    """

    from treepo.schedule import merge_order

    raw_leaves = list(leaves or ())
    if not raw_leaves:
        raise ValueError("build_balanced_tree_record requires at least one leaf")

    # Collect normalized leaf fields once so each leaf TreeNode is constructed
    # a single time after parent_by_index is known.
    leaf_specs: list[tuple[str, str, str, Any, Any, dict[str, Any]]] = []
    used_ids: set[str] = set()
    for idx, item in enumerate(raw_leaves):
        if isinstance(item, str):
            node_id = f"leaf_{idx}"
            unit_type = "leaf"
            leaf_text = item
            leaf_label: Any = None
            leaf_state: Any = None
            leaf_meta: dict[str, Any] = {}
        elif isinstance(item, TreeNode):
            node_id = str(item.node_id or "").strip() or f"leaf_{idx}"
            unit_type = str(item.unit_type or "leaf")
            leaf_text = str(item.text or "")
            leaf_label = item.label
            leaf_state = item.state
            leaf_meta = dict(item.metadata or {})
        elif isinstance(item, MappingABC):
            row = dict(item)
            row.setdefault("node_id", f"leaf_{idx}")
            row.setdefault("unit_type", "leaf")
            base = TreeNode.from_value(row)
            node_id = str(base.node_id or "").strip() or f"leaf_{idx}"
            unit_type = str(base.unit_type or "leaf")
            leaf_text = str(base.text or "")
            leaf_label = base.label
            leaf_state = base.state
            leaf_meta = dict(base.metadata or {})
        else:
            base = TreeNode.from_value(item)
            node_id = str(base.node_id or "").strip() or f"leaf_{idx}"
            unit_type = str(base.unit_type or "leaf")
            leaf_text = str(base.text or "")
            leaf_label = base.label
            leaf_state = base.state
            leaf_meta = dict(base.metadata or {})
        if node_id in used_ids:
            raise ValueError(f"duplicate leaf node_id in build_balanced_tree_record: {node_id!r}")
        used_ids.add(node_id)
        leaf_specs.append((node_id, unit_type, leaf_text, leaf_label, leaf_state, leaf_meta))

    full_text = (
        str(text)
        if text is not None
        else str(join_text).join(spec[2] for spec in leaf_specs)
    )
    resolved_doc_id = str(tree_id) if doc_id is None else str(doc_id)
    record_meta = dict(metadata or {})

    if len(leaf_specs) == 1:
        node_id, _, leaf_text, leaf_label, leaf_state, leaf_meta = leaf_specs[0]
        resolved_root_label = root_label if root_label is not None else leaf_label
        singleton_root = TreeNode(
            node_id=node_id,
            unit_type="root",
            text=leaf_text if leaf_text else full_text,
            level=0,
            position=0,
            parent_id=None,
            left_child_id=None,
            right_child_id=None,
            label=leaf_label if leaf_label is not None else resolved_root_label,
            state=leaf_state,
            metadata=leaf_meta,
        )
        return TreeRecord(
            tree_id=str(tree_id),
            doc_id=resolved_doc_id,
            text=full_text,
            root_label=resolved_root_label,
            nodes=(singleton_root,),
            metadata=record_meta,
        )

    n_leaves = len(leaf_specs)
    pairs = merge_order(n_leaves, schedule="balanced")
    total_nodes = n_leaves + len(pairs)
    node_levels: list[int] = [0] * total_nodes
    level_counts: dict[int, int] = {0: n_leaves}
    node_ids: list[str] = [spec[0] for spec in leaf_specs]
    parent_by_index: list[str | None] = [None] * total_nodes
    children_by_merge: list[tuple[int, int]] = []

    for merge_idx, (left_idx, right_idx) in enumerate(pairs):
        node_idx = n_leaves + merge_idx
        level = max(node_levels[left_idx], node_levels[right_idx]) + 1
        node_levels[node_idx] = level
        pos = level_counts.get(level, 0)
        level_counts[level] = pos + 1
        is_root = merge_idx == len(pairs) - 1
        candidate_id = str(root_node_id) if is_root else f"merge_{level}_{pos}"
        if candidate_id in used_ids:
            candidate_id = f"{candidate_id}_{merge_idx}"
        used_ids.add(candidate_id)
        node_ids.append(candidate_id)
        parent_by_index[left_idx] = candidate_id
        parent_by_index[right_idx] = candidate_id
        children_by_merge.append((left_idx, right_idx))

    built_nodes: list[TreeNode] = [
        TreeNode(
            node_id=node_id,
            unit_type=unit_type,
            text=leaf_text,
            level=0,
            position=idx,
            parent_id=parent_by_index[idx],
            left_child_id=None,
            right_child_id=None,
            label=leaf_label,
            state=leaf_state,
            metadata=leaf_meta,
        )
        for idx, (node_id, unit_type, leaf_text, leaf_label, leaf_state, leaf_meta) in enumerate(leaf_specs)
    ]

    pos_counters: dict[int, int] = {}
    for merge_idx, (left_idx, right_idx) in enumerate(children_by_merge):
        node_idx = n_leaves + merge_idx
        left_node = built_nodes[left_idx]
        right_node = built_nodes[right_idx]
        level = node_levels[node_idx]
        pos = pos_counters.get(level, 0)
        pos_counters[level] = pos + 1
        is_root = merge_idx == len(children_by_merge) - 1
        node_meta: dict[str, Any] = {}
        left_start = left_node.metadata.get("char_start")
        right_end = right_node.metadata.get("char_end")
        if left_start is not None:
            node_meta["char_start"] = left_start
        if right_end is not None:
            node_meta["char_end"] = right_end
        if merge_metadata_fn is not None:
            node_meta.update(dict(merge_metadata_fn(left_node, right_node, level, pos) or {}))
        label = (
            merge_label_fn(left_node, right_node, level, pos)
            if merge_label_fn is not None
            else None
        )
        if is_root and root_label is not None:
            label = root_label
        state = (
            merge_state_fn(left_node, right_node, level, pos)
            if merge_state_fn is not None
            else None
        )
        node_text = full_text if is_root else str(join_text).join(
            part for part in (left_node.text, right_node.text) if part
        )
        built_nodes.append(
            TreeNode(
                node_id=node_ids[node_idx],
                unit_type="root" if is_root else "merge",
                text=node_text,
                level=level,
                position=pos,
                parent_id=parent_by_index[node_idx],
                left_child_id=left_node.node_id,
                right_child_id=right_node.node_id,
                label=label,
                state=state,
                metadata=node_meta,
            )
        )

    return TreeRecord(
        tree_id=str(tree_id),
        doc_id=resolved_doc_id,
        text=full_text,
        root_label=root_label if root_label is not None else built_nodes[-1].label,
        nodes=tuple(built_nodes),
        metadata=record_meta,
    )


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped[0] in ("[", "{", '"'):
            try:
                return json.loads(stripped)
            except Exception:
                return value
    return value


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def tree_leaves(tree: Any) -> tuple[Any, ...] | None:
    """Return the leaf sequence of any tree-like value.

    The single leaf-extraction convention for every family: a ``leaves``
    attribute holding a sequence (fixture trees), a callable ``leaves()``
    method (``TreeRecord``), or a ``get_leaves()`` method. Leaf order is the
    composition order the family merges in. Returns ``None`` when the value
    exposes no leaves.
    """

    leaves = getattr(tree, "leaves", None)
    if callable(leaves):
        leaves = leaves()
    if leaves is None and callable(getattr(tree, "get_leaves", None)):
        leaves = tree.get_leaves()
    if leaves is None:
        return None
    out = tuple(leaves)
    return out if out else None


def tree_root_target(tree: Any, *, target_key: str | None = None) -> float | None:
    """Return the scalar root supervision target of any tree-like value.

    The single root-target convention for training families: an explicit
    ``target_key`` in metadata first, then the teacher/expert metadata keys,
    then the tree-level ``document_score`` / ``root_label`` fields that bundle
    trees (:mod:`treepo.bundles`) and ``TreeRecord`` carry.
    """

    meta = getattr(tree, "metadata", None)
    meta = meta if isinstance(meta, MappingABC) else {}
    keys = [target_key] if target_key else []
    keys.extend(["teacher_score_native", "expert_score_for_objective"])
    for key in keys:
        if not key:
            continue
        score = _finite_float_or_none(meta.get(key))
        if score is not None:
            return score
    for attr in ("document_score", "root_label"):
        score = _finite_float_or_none(getattr(tree, attr, None))
        if score is not None:
            return score
    for key in ("document_score", "root_label"):
        score = _finite_float_or_none(meta.get(key))
        if score is not None:
            return score
    return None


def _finite_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, (str, bytes, bool, MappingABC)):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


_TREE_ID_KEYS = ("tree_id", "doc_id", "unit_id")


def tree_row_id(tree: Any, index: int, *, fallback_prefix: str | None = "tree") -> str:
    """Return the canonical row identifier for a tree-like value.

    The single id-resolution convention for audit rows, prediction rows, and
    exports: attributes ``tree_id``/``doc_id``/``unit_id`` first, then the
    same keys in ``metadata``. Anonymous trees fall back to
    ``{fallback_prefix}_{index}`` (or bare ``str(index)`` when
    ``fallback_prefix`` is ``None``).
    """

    for key in _TREE_ID_KEYS:
        value = getattr(tree, key, None)
        if value is not None and not callable(value):
            return str(value)
    metadata = getattr(tree, "metadata", None)
    if isinstance(metadata, MappingABC):
        for key in _TREE_ID_KEYS:
            if metadata.get(key) is not None:
                return str(metadata[key])
    if fallback_prefix is None:
        return str(int(index))
    return f"{fallback_prefix}_{int(index)}"


__all__ = [
    "TreeNode",
    "TreeRecord",
    "build_balanced_tree_record",
    "iter_tree_units",
    "load_tree_records",
    "local_law_rows_from_tree_records",
    "tree_leaves",
    "tree_root_target",
    "tree_row_id",
    "tree_summary",
    "validate_tree_record",
    "write_tree_records_jsonl",
]
