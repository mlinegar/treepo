"""Partially observed vector node targets (``node_target_partial``).

Multi-dimensional node teachers leave some coordinates unobserved (content
absent, teacher abstained, coordinate never asked). An unobserved coordinate
must contribute neither loss nor gradient and must never be read as zero or as
a neutral score. These tests pin that contract at the loss, the target
extraction, the label attacher, and ``fit()``.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from treepo import fit
from treepo.distilled import NODE_MASK_REASONS, attach_predictor_labels
from treepo.methods._fno_config import NeuralOperatorFamilyConfig
from treepo.methods._fno_loss import COORDINATE_MEAN_MSE, SUM_L1, per_row_training_loss
from treepo.methods._fno_targets import _node_supervision_targets, _partial_mapping_vector
from treepo.tree import TreeNode, TreeRecord

NAMES = ("presence_econ", "position_econ", "presence_social")


# ------------------------------- loss ---------------------------------- #


def _pred_target_mask(sentinel: float) -> tuple[object, object, object]:
    pred = torch.tensor([[0.2, 0.5, -0.1], [1.0, -2.0, 0.3]], requires_grad=True)
    mask = torch.tensor([[True, False, True], [False, True, True]])
    target = torch.tensor([[0.0, sentinel, 0.4], [sentinel, 1.0, 0.0]])
    return pred, target, mask


@pytest.mark.parametrize("training_loss", [SUM_L1, COORDINATE_MEAN_MSE])
@pytest.mark.parametrize("sentinel", [math.nan, 1.0e6, -1.0e6])
def test_masked_coordinates_contribute_no_loss_or_gradient(
    training_loss: str, sentinel: float
) -> None:
    pred, target, mask = _pred_target_mask(sentinel)
    loss = per_row_training_loss(pred, target, training_loss=training_loss, coord_mask=mask)
    assert torch.isfinite(loss).all()

    # Reference: the same rows with the masked coordinates physically dropped.
    expected = []
    for row in range(pred.shape[0]):
        keep = mask[row]
        residual = pred[row][keep] - target[row][keep]
        if training_loss == SUM_L1:
            expected.append(residual.abs().sum())
        else:
            expected.append(residual.square().mean())
    assert torch.allclose(loss, torch.stack(expected))

    loss.sum().backward()
    assert pred.grad is not None
    assert torch.all(pred.grad[~mask] == 0.0)
    assert torch.all(pred.grad[mask] != 0.0)


@pytest.mark.parametrize("training_loss", [SUM_L1, COORDINATE_MEAN_MSE])
def test_no_mask_path_is_unchanged(training_loss: str) -> None:
    pred = torch.tensor([[0.2, 0.5], [1.0, -2.0]])
    target = torch.tensor([[0.0, 1.0], [0.5, 1.0]])
    residual = pred - target
    legacy = (
        residual.abs().sum(dim=-1)
        if training_loss == SUM_L1
        else residual.square().mean(dim=-1)
    )
    assert torch.equal(per_row_training_loss(pred, target, training_loss=training_loss), legacy)
    full_mask = torch.ones_like(target, dtype=torch.bool)
    assert torch.allclose(
        per_row_training_loss(pred, target, training_loss=training_loss, coord_mask=full_mask),
        legacy,
    )


# --------------------------- target extraction ------------------------- #


def test_partial_mapping_encodes_missing_as_nan_and_rejects_bad_values() -> None:
    vector = _partial_mapping_vector(
        {"presence_econ": 1.0, "position_econ": None}, NAMES, width=3
    )
    assert vector is not None
    assert vector[0] == 1.0 and math.isnan(vector[1]) and math.isnan(vector[2])
    assert _partial_mapping_vector({"position_econ": None}, NAMES, width=3) is None
    with pytest.raises(ValueError, match="undeclared"):
        _partial_mapping_vector({"presence_econ": 1.0, "other": 0.0}, NAMES, width=3)
    with pytest.raises(ValueError, match="finite or None"):
        _partial_mapping_vector({"presence_econ": math.nan}, NAMES, width=3)


def _vector_tree(doc_id: str, *, offset: float = 0.0) -> TreeRecord:
    def label(i: int) -> dict[str, float | None]:
        # Every other node does not address the economy: position unobserved.
        addressed = i % 2 == 0
        return {
            "presence_econ": 1.0 if addressed else 0.0,
            "position_econ": (0.3 + offset + 0.05 * i) if addressed else None,
            "presence_social": 0.5,
        }

    leaves = [
        TreeNode(
            node_id=f"{doc_id}_l{i}",
            unit_type="leaf",
            text=f"{doc_id} unit {i} alpha beta gamma delta",
            level=0,
            position=i,
            label=label(i),
        )
        for i in range(4)
    ]
    merges = [
        TreeNode(
            node_id=f"{doc_id}_m{j}",
            unit_type="merge",
            level=1,
            position=j,
            left_child_id=f"{doc_id}_l{2 * j}",
            right_child_id=f"{doc_id}_l{2 * j + 1}",
            label=label(4 + j),
        )
        for j in range(2)
    ]
    root_vector = {"presence_econ": 1.0, "position_econ": 0.4 + offset, "presence_social": 0.5}
    root = TreeNode(
        node_id=f"{doc_id}_root",
        unit_type="root",
        level=2,
        position=0,
        left_child_id=f"{doc_id}_m0",
        right_child_id=f"{doc_id}_m1",
        label=root_vector,
    )
    return TreeRecord(
        tree_id=doc_id,
        doc_id=doc_id,
        root_label=root_vector,
        nodes=(*leaves, *merges, root),
        metadata={"split": "train"},
    )


def _vector_config(**extra: object) -> NeuralOperatorFamilyConfig:
    return NeuralOperatorFamilyConfig(
        target_names=NAMES,
        target_oracle_ids=tuple(f"fixture:{name}" for name in NAMES),
        target_dim=len(NAMES),
        **extra,
    )


def test_strict_default_still_rejects_partial_node_mappings() -> None:
    with pytest.raises(ValueError, match="non-finite|exactly cover"):
        _node_supervision_targets([_vector_tree("d0")], _vector_config(), width=3)


def test_partial_node_targets_mark_unobserved_coordinates() -> None:
    rows = _node_supervision_targets(
        [_vector_tree("d0")], _vector_config(node_target_partial=True), width=3
    )
    assert rows is not None
    targets, observed = rows[0]
    assert observed == [True, True, True, True, True, True, False]  # root row via root term
    assert math.isnan(targets[1][1]) and math.isnan(targets[3][1])  # odd leaves
    assert targets[0][1] == pytest.approx(0.3)
    assert all(math.isfinite(row[0]) and math.isfinite(row[2]) for row in targets[:6])


# ------------------------------ attacher -------------------------------- #


def _attach_tree() -> TreeRecord:
    tree = _vector_tree("attach")
    for node in tree.nodes:
        node.metadata.clear() if isinstance(node.metadata, dict) else None
    return tree


def test_vector_predictor_writes_values_and_reasons() -> None:
    def teacher(text: str) -> dict[str, object]:
        addressed = "unit 0" in text or "unit 2" in text
        return {
            "values": {
                "presence_econ": 1.0 if addressed else 0.0,
                "position_econ": 0.4 if addressed else None,
                "presence_social": None,
            },
            "mask_reasons": {
                **({} if addressed else {"position_econ": "not_applicable"}),
                "presence_social": "not_queried",
            },
        }

    tree = _attach_tree()
    report = attach_predictor_labels([tree], teacher, node_key="jev")
    vector = report["vector"]
    assert report["n_nodes_attached"] == 4  # only leaves carry text
    assert vector["n_observed_by_target"] == {
        "position_econ": 2,
        "presence_econ": 4,
        "presence_social": 0,
    }
    assert vector["mask_reason_counts"] == {"not_applicable": 2, "not_queried": 4}
    leaf1 = next(node for node in tree.nodes if node.node_id == "attach_l1")
    assert leaf1.metadata["jev"]["position_econ"] is None
    assert leaf1.metadata["jev_mask_reasons"]["position_econ"] == "not_applicable"
    assert set(NODE_MASK_REASONS) == {"not_applicable", "teacher_abstain_or_invalid", "not_queried"}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"values": {"a": None}}, "need a mask reason"),
        ({"values": {"a": 1.0}, "mask_reasons": {"a": "not_applicable"}}, "observed coordinate"),
        ({"values": {"a": None}, "mask_reasons": {"a": "centrist"}}, "unknown mask reason"),
        ({"values": {"a": math.nan}}, "finite or None"),
        ({"values": {"a": None}, "mask_reasons": {"b": "not_queried"}}, "undeclared"),
    ],
)
def test_vector_predictor_rejects_ambiguous_missingness(
    payload: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        attach_predictor_labels([_attach_tree()], lambda _text: payload, node_key="jev")


def test_vector_predictor_refuses_mixed_scalar_and_vector() -> None:
    calls = iter([0.5, {"values": {"a": 0.1}}, 0.5, 0.5])
    with pytest.raises(ValueError, match="mixed scalar and vector"):
        attach_predictor_labels([_attach_tree()], lambda _text: next(calls), node_key="jev")


# ------------------------------- fit() ---------------------------------- #


def test_fit_trains_with_partial_vector_node_targets(tmp_path: Path) -> None:
    trees = [_vector_tree(f"doc_{i:02d}", offset=0.02 * i) for i in range(6)]
    backend = {
        "operator_kind": "conv1d",
        "embedding_dim": 8,
        "hidden_channels": 4,
        "n_layers": 1,
        "head_hidden_dim": 8,
        "epochs_per_iteration": 1,
        "batch_size": 4,
        "learning_rate": 0.01,
        "device": "cpu",
        "seed": 3,
        "output_dir": str(tmp_path),
        "target_names": NAMES,
        "target_oracle_ids": tuple(f"fixture:{name}" for name in NAMES),
        "target_dim": len(NAMES),
        "node_target_partial": True,
        # Declared fixed scales: the presence coordinates are constant at the
        # roots, so root-fitted normalization would be degenerate (refused).
        "normalize_targets": False,
    }
    result = fit(
        {
            "family": "neural_operator",
            "train_data": trees,
            "eval_data": trees,
            "axis": {"axis_kind": "leaf_count", "axis_value": 4},
            "backend_config": backend,
            "supervision_level": "mix",
        }
    )
    assert result.status == "success"
    payload = result.artifacts["g"]["node_supervision"]
    assert payload["n_leaf_rows"] == 24 and payload["n_merge_rows"] == 12
    assert payload["node_target_partial"] is True
    assert payload["partial_coordinate_reduction"] == "sum_observed"
    assert float(result.artifacts["g"]["loss"]) < 10.0
    # Per tree: position observed on leaves 0, 2 and merge 0 only.
    assert payload["n_observed_by_target"] == {
        "presence_econ": 36,
        "position_econ": 18,
        "presence_social": 36,
    }


def test_all_missing_partial_mapping_never_falls_back_to_gold_score() -> None:
    # Regression (T2 study): an abstained node {name: None, ...} under a
    # non-exclusive config used to fall back to metadata["score"] (gold).
    tree = _vector_tree("abst")
    leaf = tree.nodes[0]
    leaf.metadata["teacher"] = {name: None for name in NAMES}
    leaf.metadata["score"] = 0.123  # gold fallback that must not be consumed
    config = _vector_config(node_target_partial=True, node_target_key="teacher")
    rows = _node_supervision_targets([tree], config, width=3)
    assert rows is not None
    _targets, observed = rows[0]
    assert observed[0] is False
