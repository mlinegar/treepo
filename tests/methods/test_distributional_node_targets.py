"""Distributional node targets, partial roots, provenance, and matched losses.

Node targets may be a teacher's full answer distribution. The node loss is the
expected configured pointwise loss under it, so its minimizer is that loss's
Bayes act under the teacher (Lean L6, ``MultiTargetTeacherTransfer``). These
tests pin the numerics, the masking, every node/root loss path, and the
attacher's provenance contract.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from treepo import fit
from treepo.distilled import NODE_LABEL_SOURCES, attach_predictor_labels
from treepo.methods._fno_config import NeuralOperatorFamilyConfig
from treepo.methods._fno_loss import (
    COORDINATE_MEAN_MSE,
    SUM_L1,
    SUM_SQUARED,
    per_row_distribution_loss,
    per_row_training_loss,
)
from treepo.methods._fno_targets import TargetDistribution, _node_supervision_targets
from treepo.tree import TreeNode, TreeRecord

NAMES = ("presence_econ", "position_econ")
LOSSES = [SUM_L1, SUM_SQUARED, COORDINATE_MEAN_MSE]


# ------------------------------ loss numerics ---------------------------- #


@pytest.mark.parametrize("training_loss", LOSSES)
def test_point_mass_distribution_equals_point_loss(training_loss: str) -> None:
    pred = torch.tensor([[0.2, -0.4], [1.0, 0.5]])
    target = torch.tensor([[0.0, 0.3], [0.7, -1.0]])
    support = target.unsqueeze(-1)
    probs = torch.ones_like(support)
    assert torch.allclose(
        per_row_distribution_loss(pred, support, probs, training_loss=training_loss),
        per_row_training_loss(pred, target, training_loss=training_loss),
    )


@pytest.mark.parametrize(
    ("training_loss", "bayes_act"),
    [(SUM_L1, -1.0), (SUM_SQUARED, 0.0), (COORDINATE_MEAN_MSE, 0.0)],
)
def test_minimizer_is_the_loss_bayes_act_under_the_teacher(
    training_loss: str, bayes_act: float
) -> None:
    # Teacher distribution: -1 w.p. 2/3, +2 w.p. 1/3 (mean 0, median -1). The
    # expected-loss minimizer is the median under L1 and the mean under squared
    # loss: whatever the loss, it is that loss's Bayes act, no symmetry needed.
    support = torch.tensor([[[-1.0, 2.0]]])
    probs = torch.tensor([[[2.0 / 3.0, 1.0 / 3.0]]])
    grid = torch.linspace(-2.0, 2.5, 901)
    losses = torch.stack(
        [
            per_row_distribution_loss(
                torch.tensor([[float(c)]]), support, probs, training_loss=training_loss
            )[0]
            for c in grid
        ]
    )
    assert float(grid[int(torch.argmin(losses))]) == pytest.approx(bayes_act, abs=0.01)


@pytest.mark.parametrize("training_loss", LOSSES)
def test_zero_mass_coordinate_contributes_no_loss_or_gradient(training_loss: str) -> None:
    pred = torch.tensor([[0.3, 5.0]], requires_grad=True)
    support = torch.tensor([[[0.0, 1.0], [0.0, 0.0]]])
    probs = torch.tensor([[[0.25, 0.75], [0.0, 0.0]]])
    loss = per_row_distribution_loss(pred, support, probs, training_loss=training_loss)
    expected_first = 0.25 * _pointwise(0.3, training_loss) + 0.75 * _pointwise(-0.7, training_loss)
    assert float(loss[0].detach()) == pytest.approx(expected_first, rel=1e-6)
    loss.sum().backward()
    assert pred.grad is not None and float(pred.grad[0, 1]) == 0.0 and float(pred.grad[0, 0]) != 0.0


def _pointwise(residual: float, training_loss: str) -> float:
    return abs(residual) if training_loss == SUM_L1 else residual * residual


def test_sum_squared_sums_and_mean_mse_averages() -> None:
    pred = torch.tensor([[1.0, 2.0]])
    target = torch.zeros(1, 2)
    assert float(per_row_training_loss(pred, target, training_loss=SUM_SQUARED)[0]) == 5.0
    assert float(per_row_training_loss(pred, target, training_loss=COORDINATE_MEAN_MSE)[0]) == 2.5


# ------------------------------ config/targets --------------------------- #


def test_config_rejects_unsafe_combinations() -> None:
    with pytest.raises(ValueError, match="requires node_target_partial"):
        NeuralOperatorFamilyConfig(node_target_distribution=True)
    with pytest.raises(ValueError, match="normalize_targets=False"):
        NeuralOperatorFamilyConfig(root_target_partial=True)


def _config(**extra: object) -> NeuralOperatorFamilyConfig:
    return NeuralOperatorFamilyConfig(
        target_names=NAMES,
        target_oracle_ids=tuple(f"fixture:{name}" for name in NAMES),
        target_dim=len(NAMES),
        **extra,
    )


def _dist(p_right: float) -> dict[str, list[float]]:
    return {"support": [0.0, 0.5, 1.0], "probs": [1.0 - p_right - 0.1, 0.1, p_right]}


def _tree(doc_id: str, *, offset: float = 0.0, partial_root: bool = False) -> TreeRecord:
    def label(i: int) -> dict[str, object]:
        addressed = i % 2 == 0
        return {
            "presence_econ": 1.0 if addressed else 0.0,
            "position_econ": _dist(0.3 + 0.05 * i + offset) if addressed else None,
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
    root_vector: dict[str, object] = {
        "presence_econ": 1.0,
        "position_econ": None if partial_root else 0.4 + offset,
    }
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


def test_distribution_cells_parse_and_validate() -> None:
    rows = _node_supervision_targets(
        [_tree("d0")],
        _config(node_target_partial=True, node_target_distribution=True),
        width=2,
    )
    assert rows is not None
    targets, observed = rows[0]
    assert observed[:6] == [True] * 6
    assert targets[0][0] == TargetDistribution(support=(1.0,), probs=(1.0,))
    assert isinstance(targets[0][1], TargetDistribution)
    assert math.isnan(targets[1][1])

    bad = _tree("bad")
    bad.nodes[0].label["position_econ"] = {"support": [0.0, 1.0], "probs": [0.5, 0.6]}  # type: ignore[index]
    with pytest.raises(ValueError, match="must sum to 1"):
        _node_supervision_targets(
            [bad], _config(node_target_partial=True, node_target_distribution=True), width=2
        )
    with pytest.raises(ValueError, match="node_target_distribution=True"):
        _node_supervision_targets([_tree("d1")], _config(node_target_partial=True), width=2)


# --------------------------------- fit() ---------------------------------- #


def _backend(tmp_path: Path, **extra: object) -> dict[str, object]:
    return {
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
        "node_target_distribution": True,
        # Declared fixed scales: every target is already on [0, 1].
        "normalize_targets": False,
        **extra,
    }


def _run(tmp_path: Path, trees: list[TreeRecord], **backend_extra: object):
    return fit(
        {
            "family": "neural_operator",
            "train_data": trees,
            "eval_data": trees,
            "axis": {"axis_kind": "leaf_count", "axis_value": 4},
            "backend_config": _backend(tmp_path, **backend_extra),
            "supervision_level": "mix",
        }
    )


@pytest.mark.parametrize("training_loss", LOSSES)
def test_fit_with_distributional_node_targets(tmp_path: Path, training_loss: str) -> None:
    trees = [_tree(f"doc_{i:02d}", offset=0.02 * i) for i in range(6)]
    result = _run(tmp_path, trees, training_loss=training_loss)
    assert result.status == "success"
    payload = result.artifacts["g"]["node_supervision"]
    assert payload["n_observed_by_target"] == {"presence_econ": 36, "position_econ": 18}


def test_per_tree_loss_path_masks_partial_targets(tmp_path: Path) -> None:
    # Regression: the per-tree mixture path reads node targets separately from
    # the pooled path; both must mask unobserved coordinates.
    trees = [_tree(f"doc_{i:02d}", offset=0.02 * i) for i in range(6)]
    for distribution in (True, False):
        extra: dict[str, object] = {"per_tree_loss_lambda": 0.5}
        if not distribution:
            extra["node_target_distribution"] = False
            for tree in trees:
                for node in tree.nodes:
                    value = node.label.get("position_econ") if isinstance(node.label, dict) else None
                    if isinstance(value, dict):
                        node.label["position_econ"] = 0.5  # type: ignore[index]
        result = _run(tmp_path / str(distribution), trees, **extra)
        assert result.status == "success"
        assert math.isfinite(float(result.artifacts["g"]["loss"]))
        assert float(result.artifacts["g"]["loss"]) < 10.0


def test_fit_with_partial_roots_under_fixed_scales(tmp_path: Path) -> None:
    trees = [_tree(f"doc_{i:02d}", offset=0.02 * i, partial_root=(i % 2 == 0)) for i in range(6)]
    result = _run(tmp_path, trees, root_target_partial=True, normalize_targets=False)
    assert result.status == "success"
    assert math.isfinite(float(result.artifacts["g"]["loss"]))
    assert float(result.artifacts["g"]["loss"]) < 10.0
    # Evaluation scores each coordinate only on roots where it is observed.
    assert result.metrics["position_econ_n"] == 3.0
    assert result.metrics["presence_econ_n"] == 6.0
    assert math.isfinite(float(result.metrics["joint_f_l1"]))


def test_degenerate_root_normalization_is_refused(tmp_path: Path) -> None:
    # presence_econ is 1.0 at every root, so its root-fitted scale hits the
    # floor; node residuals would be inflated ~1e6. Must fail loudly.
    trees = [_tree(f"doc_{i:02d}", offset=0.02 * i) for i in range(6)]
    with pytest.raises(ValueError, match="normalization is degenerate"):
        _run(tmp_path, trees, normalize_targets=True)


# ------------------------------- attacher --------------------------------- #


def test_attacher_records_provenance_and_distributions() -> None:
    tree = _tree("attach")

    def teacher(text: str) -> dict[str, object]:
        addressed = "unit 0" in text or "unit 2" in text
        return {
            "values": {
                "presence_econ": 1.0 if addressed else 0.0,
                "position_econ": _dist(0.4) if addressed else None,
            },
            "mask_reasons": {} if addressed else {"position_econ": "not_applicable"},
            "sources": {
                "presence_econ": "human",
                "position_econ": "calibrated_teacher" if addressed else "missing",
            },
        }

    report = attach_predictor_labels([tree], teacher, node_key="jev")
    counts = report["vector"]["source_counts"]
    assert counts["presence_econ"] == {"human": 4}
    assert counts["position_econ"] == {"calibrated_teacher": 2, "missing": 2}
    leaf0 = next(node for node in tree.nodes if node.node_id == "attach_l0")
    assert leaf0.metadata["jev"]["position_econ"]["probs"][2] == pytest.approx(0.4)
    assert leaf0.metadata["jev_sources"]["position_econ"] == "calibrated_teacher"
    assert NODE_LABEL_SOURCES == {
        "human",
        "annotation_derived",
        "raw_teacher",
        "calibrated_teacher",
        "missing",
    }


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ({"a": "missing"}, "exactly for None"),
        ({"a": "gold"}, "unknown label source"),
        ({}, "exactly the coordinates"),
    ],
)
def test_attacher_rejects_bad_provenance(sources: dict[str, str], message: str) -> None:
    payload = {"values": {"a": 0.2}, "sources": sources}
    with pytest.raises(ValueError, match=message):
        attach_predictor_labels([_tree("x")], lambda _text: payload, node_key="jev")


def test_attacher_rejects_invalid_distribution() -> None:
    payload = {"values": {"a": {"support": [0.0, 1.0], "probs": [0.2, 0.2]}}}
    with pytest.raises(ValueError, match="must sum to 1"):
        attach_predictor_labels([_tree("y")], lambda _text: payload, node_key="jev")


# ----------------- expectation over support vs loss of the mean ------------ #


def test_expected_l1_differs_from_l1_of_mean_and_gradient_matches_enumeration() -> None:
    # Teacher distribution on {0, 1} with p(1) = 0.6; prediction 0.3.
    support = torch.tensor([[[0.0, 1.0]]])
    probs = torch.tensor([[[0.4, 0.6]]])
    pred = torch.tensor([[0.3]], requires_grad=True)
    expected = per_row_distribution_loss(pred, support, probs, training_loss=SUM_L1)
    # Enumeration reference: sum_y J(y) * |pred - y|.
    reference = 0.4 * abs(0.3 - 0.0) + 0.6 * abs(0.3 - 1.0)
    assert float(expected.detach()[0]) == pytest.approx(reference)
    # Loss of the mean is a different objective: |0.3 - 0.6| = 0.3 != 0.54.
    assert abs(0.3 - 0.6) != pytest.approx(reference)
    expected.sum().backward()
    # d/dpred sum_y J(y)|pred - y| = 0.4 * (+1) + 0.6 * (-1) = -0.2.
    assert float(pred.grad[0, 0]) == pytest.approx(-0.2)
    # Bernoulli(0.6): squared-loss Bayes act 0.6, absolute-loss Bayes act 1.
    grid = torch.linspace(0.0, 1.0, 101)
    for loss_name, act in ((SUM_SQUARED, 0.6), (SUM_L1, 1.0)):
        losses = torch.stack(
            [
                per_row_distribution_loss(
                    torch.tensor([[float(c)]]), support, probs, training_loss=loss_name
                )[0]
                for c in grid
            ]
        )
        assert float(grid[int(torch.argmin(losses))]) == pytest.approx(act, abs=0.011)


# ------------------------- attacher regressions ----------------------------- #


def _leaf(tree: TreeRecord, index: int) -> TreeNode:
    return next(node for node in tree.nodes if node.node_id.endswith(f"_l{index}"))


def test_top_level_none_is_abstention_not_scalar() -> None:
    for order in ("none_first", "vector_first"):
        tree = _tree(f"abst_{order}")
        calls = iter(
            [None, {"values": {"a": 0.5}}, {"values": {"a": 0.4}}, {"values": {"a": 0.3}}]
            if order == "none_first"
            else [{"values": {"a": 0.5}}, None, {"values": {"a": 0.4}}, {"values": {"a": 0.3}}]
        )
        report = attach_predictor_labels([tree], lambda _t: next(calls), node_key="jev")
        assert report["vector"]["n_nodes_abstained"] == 1
        abstained = _leaf(tree, 0 if order == "none_first" else 1)
        assert abstained.metadata["jev"] == {"a": None}
        assert abstained.metadata["jev_mask_reasons"] == {"a": "teacher_abstain_or_invalid"}
        assert abstained.metadata["jev_sources"] == {"a": "missing"}


def test_reattach_never_leaves_stale_observations() -> None:
    tree = _tree("stale")
    attach_predictor_labels(
        [tree], lambda _t: {"values": {"x": 0.8}, "sources": {"x": "calibrated_teacher"}},
        node_key="jev",
    )
    assert _leaf(tree, 0).metadata["jev"] == {"x": 0.8}

    def second(text: str) -> dict[str, object]:
        if "unit 0" in text:
            return {"values": {"x": None}, "mask_reasons": {"x": "not_queried"}}
        return {"values": {"x": 0.2}}

    report = attach_predictor_labels([tree], second, node_key="jev")
    leaf0 = _leaf(tree, 0)
    assert leaf0.metadata["jev"] == {"x": None}
    assert leaf0.metadata["jev_mask_reasons"] == {"x": "not_queried"}
    assert "jev_sources" not in leaf0.metadata  # obsolete provenance cleared
    assert report["vector"]["n_nodes_all_missing"] == 1
    # A coordinate that becomes observed drops its obsolete reason.
    attach_predictor_labels([tree], lambda _t: {"values": {"x": 0.1}}, node_key="jev")
    assert _leaf(tree, 0).metadata["jev"] == {"x": 0.1}
    assert "jev_mask_reasons" not in _leaf(tree, 0).metadata


def test_attacher_rejects_key_collisions() -> None:
    payload = {"values": {1: 0.2, "1": 0.3}}
    with pytest.raises(ValueError, match="collide"):
        attach_predictor_labels([_tree("coll")], lambda _t: payload, node_key="jev")


def test_unified_fit_with_vector_distribution_predictor(tmp_path: Path) -> None:
    """Callback wiring through fit(local_label_mix='llm_distilled')."""

    trees = [_tree(f"doc_{i:02d}", offset=0.02 * i) for i in range(6)]

    def teacher(text: str) -> dict[str, object] | None:
        if "unit 3" in text:
            return None  # whole-node abstention
        addressed = "unit 0" in text or "unit 2" in text
        return {
            "values": {
                "presence_econ": {"support": [0.0, 1.0], "probs": [0.1, 0.9]}
                if addressed
                else {"support": [0.0, 1.0], "probs": [0.8, 0.2]},
                "position_econ": _dist(0.5) if addressed else None,
            },
            "mask_reasons": {} if addressed else {"position_econ": "not_applicable"},
            "sources": {
                "presence_econ": "raw_teacher",
                "position_econ": "raw_teacher" if addressed else "missing",
            },
        }

    backend = _backend(tmp_path)
    backend["node_oracle_predictor"] = teacher
    result = fit(
        {
            "family": "neural_operator",
            "train_data": trees,
            "eval_data": trees,
            "axis": {"axis_kind": "leaf_count", "axis_value": 4},
            "backend_config": backend,
            "supervision_level": "node",
            "local_label_mix": "llm_distilled",
        }
    )
    assert result.status == "success"
    mix = result.summary["grid_axes"]["local_label_mix"]
    assert mix["labels_source"] == "node_oracle_predictor"
    assert mix["n_nodes_attached"] == 18  # 3 labelled leaves x 6 trees
    assert mix["vector"]["n_nodes_abstained"] == 6
    payload = result.artifacts["g"]["node_supervision"]
    # Distilled-exclusive: only teacher labels are consumed (leaves 0,1,2).
    assert payload["n_observed_by_target"] == {"presence_econ": 18, "position_econ": 12}
    assert payload["n_merge_rows"] == 0


# ------------------------ pre_attached label mix ---------------------------- #


def _pre_attached_trees() -> list[TreeRecord]:
    from dataclasses import replace as _replace

    trees = []
    for i in range(6):
        tree = _tree(f"pre_{i:02d}", offset=0.02 * i)
        nodes = []
        for node in tree.nodes:
            meta = dict(node.metadata or {})
            meta["teacher_vec"] = dict(node.label) if isinstance(node.label, dict) else None
            # Gold labels on the node would be consumed if the key were not
            # exclusive; poison them so a fallback is detectable.
            nodes.append(_replace(node, metadata=meta, label={"presence_econ": 99.0, "position_econ": 99.0}))
        trees.append(_replace(tree, nodes=tuple(nodes)))
    return trees


def _pre_attached_config(tmp_path: Path, **extra: object) -> dict[str, object]:
    backend = _backend(tmp_path, node_target_key="teacher_vec", node_target_exclusive=True,
                       node_label_provenance={"source": "teacher", "unit_counts": {"raw_teacher": 24}},
                       training_loss=SUM_SQUARED)
    backend.update(extra)
    trees = _pre_attached_trees()
    return {
        "family": "neural_operator",
        "train_data": trees,
        "eval_data": trees,
        "axis": {"axis_kind": "leaf_count", "axis_value": 4},
        "backend_config": backend,
        "supervision_level": "node",
        "local_label_mix": "pre_attached",
    }


def test_pre_attached_mix_reports_declared_source_in_canonical_label_cost(tmp_path: Path) -> None:
    import json as _json

    result = fit(_pre_attached_config(tmp_path))
    assert result.status == "success"
    mix = result.summary["grid_axes"]["local_label_mix"]
    assert mix["mix"] == "pre_attached" and mix["declared_source"] == "teacher"
    payload = result.artifacts["g"]["node_supervision"]
    assert payload["partial_coordinate_reduction"] == "sum_observed"  # sum_squared sums
    results = _json.loads(Path(result.summary["results_path"]).read_text())
    cost = results["cost"]["label_cost"]
    assert cost["node_label_source"] == "teacher"
    assert cost["gold_node_labels_consumed"] == 0
    assert cost["pre_attached_node_labels_consumed"] == payload["n_leaf_rows"] + payload["n_merge_rows"] > 0
    assert cost["pre_attached_provenance"]["unit_counts"] == {"raw_teacher": 24}
    assert float(result.artifacts["g"]["loss"]) < 10.0  # poisoned gold labels (99) never consumed


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"node_target_exclusive": False}, "node_target_exclusive=True"),
        ({"node_label_provenance": {}}, "node_label_provenance"),
        ({"node_target_key": None}, "node_target_key"),
    ],
)
def test_pre_attached_mix_requires_explicit_exclusive_contract(tmp_path: Path, extra, message) -> None:
    with pytest.raises(ValueError, match=message):
        fit(_pre_attached_config(tmp_path, **extra))


def test_cmp_code_convention_official_v4_default() -> None:
    from treepo.tasks.manifesto.components import normalize_cmp_code

    assert normalize_cmp_code("605.2") == "000"
    assert normalize_cmp_code("202.2") == "000" and normalize_cmp_code("703_2") == "000"
    assert normalize_cmp_code("6052") == "605"  # CEE four-digit code folds into its parent
    assert normalize_cmp_code("605.1") == "605" and normalize_cmp_code(605) == "605"
    assert normalize_cmp_code("605.2", convention="legacy_truncate") == "605"
