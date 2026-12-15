from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_treepo_import_keeps_heavy_optional_modules_lazy() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = """
import json
import sys
import treepo
public = sorted(treepo.__all__)
heavy = ["datasets", "dspy", "openai", "pandas", "peft", "scipy", "sentence_transformers", "sklearn", "torch", "transformers", "trl", "vllm"]
print(json.dumps({
    "heavy": {name: name in sys.modules for name in heavy},
    "public": public,
    "has_run": hasattr(treepo, "run"),
    "has_list_methods": hasattr(treepo, "list_methods"),
}, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert json.loads(proc.stdout) == {
        "heavy": {
            "datasets": False,
            "dspy": False,
            "openai": False,
            "pandas": False,
            "peft": False,
            "scipy": False,
            "sentence_transformers": False,
            "sklearn": False,
            "torch": False,
            "transformers": False,
            "trl": False,
            "vllm": False,
        },
        "public": [
            "Candidate",
            "ComposableStatistic",
            "G_MODES",
            "G_MODE_FIXED",
            "G_MODE_IDENTITY",
            "G_MODE_LEARNED",
            "OracleTargetSpec",
            "PreferenceDataset",
            "PreferenceRecord",
            "TaskState",
            "TreeNode",
            "TreeRecord",
            "__version__",
            "align_model_artifacts",
            "chunk_document",
            "chunk_to_tree_record",
            "chunking",
            "family_statistic",
            "fit",
            "l1_oracle_metric_schema",
            "normalize_g_mode",
            "oracle_vector_l1",
            "predict",
            "state_from_value",
            "state_to_dict",
            "write_tree_visualization_html",
        ],
        "has_run": False,
        "has_list_methods": False,
    }


def test_treepo_methods_import_keeps_optional_modules_lazy() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = """
import json
import sys
import treepo.methods
from treepo.methods import GTrainOutcome, fit
from treepo.methods.runtime import GTrainOutcome as RuntimeGTrainOutcome
heavy = ["datasets", "dspy", "openai", "pandas", "peft", "scipy", "sentence_transformers", "sklearn", "torch", "transformers", "trl", "vllm"]
print(json.dumps({
    "heavy": {name: name in sys.modules for name in heavy},
    "fit_module": fit.__module__,
    "g_outcome_module": GTrainOutcome.__module__,
    "g_outcome_facade_identity": GTrainOutcome is RuntimeGTrainOutcome,
    "methods_exports_run": hasattr(treepo.methods, "run"),
    "methods_exports_list_methods": hasattr(treepo.methods, "list_methods"),
}, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert payload == {
        "heavy": {
            "datasets": False,
            "dspy": False,
            "openai": False,
            "pandas": False,
            "peft": False,
            "scipy": False,
            "sentence_transformers": False,
            "sklearn": False,
            "torch": False,
            "transformers": False,
            "trl": False,
            "vllm": False,
        },
        "fit_module": "treepo.methods.learning",
        "g_outcome_module": "treepo.methods._runtime_loop",
        "g_outcome_facade_identity": True,
        "methods_exports_run": False,
        "methods_exports_list_methods": False,
    }


def test_public_method_adapter_imports_keep_optional_modules_lazy() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = """
import json
import sys
import treepo.methods.dspy
import treepo.methods.fno
import treepo.methods.llm
import treepo.methods.lda
heavy = ["datasets", "dspy", "openai", "pandas", "peft", "scipy", "sentence_transformers", "sklearn", "torch", "transformers", "trl", "vllm"]
print(json.dumps({
    "heavy": {name: name in sys.modules for name in heavy},
}, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert json.loads(proc.stdout) == {
        "heavy": {
            "datasets": False,
            "dspy": False,
            "openai": False,
            "pandas": False,
            "peft": False,
            "scipy": False,
            "sentence_transformers": False,
            "sklearn": False,
            "torch": False,
            "transformers": False,
            "trl": False,
            "vllm": False,
        }
    }


def test_public_defaults_helpers_keep_optional_modules_lazy() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = """
import json
import sys
from treepo.methods import load_dataclass
import treepo.methods.canonical_defaults as cd
heavy = ["datasets", "dspy", "openai", "pandas", "peft", "scipy", "sentence_transformers", "sklearn", "torch", "transformers", "trl", "vllm"]
print(json.dumps({
    "heavy": {name: name in sys.modules for name in heavy},
    "load_dataclass_module": load_dataclass.__module__,
}, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert json.loads(proc.stdout) == {
        "heavy": {
            "datasets": False,
            "dspy": False,
            "openai": False,
            "pandas": False,
            "peft": False,
            "scipy": False,
            "sentence_transformers": False,
            "sklearn": False,
            "torch": False,
            "transformers": False,
            "trl": False,
            "vllm": False,
        },
        "load_dataclass_module": "treepo.methods.canonical_defaults",
    }


def test_llm_openai_compatible_example_stays_import_light() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = """
import json
import sys
from treepo.llm import OpenAICompatibleChatClient, render_chat_payload
heavy = ["datasets", "dspy", "openai", "pandas", "peft", "scipy", "sentence_transformers", "sklearn", "torch", "transformers", "trl", "vllm"]
client = OpenAICompatibleChatClient(
    api_base="http://localhost:8000/v1",
    model="served-chat-model",
    verify_model=False,
)
payload = render_chat_payload(
    model="served-chat-model",
    messages=[
        {"role": "system", "content": "Return a compact answer."},
        {"role": "user", "content": "Summarize the local-law result."},
    ],
    temperature=0.0,
    max_tokens=64,
)
print(json.dumps({
    "heavy": {name: name in sys.modules for name in heavy},
    "client_model": client.resolve_model(),
    "payload": payload,
}, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert payload["client_model"] == "served-chat-model"
    assert payload["payload"]["model"] == "served-chat-model"
    assert payload["payload"]["messages"][1]["content"] == "Summarize the local-law result."
    assert payload["payload"]["max_tokens"] == 64
    assert payload["heavy"] == {
        "datasets": False,
        "dspy": False,
        "openai": False,
        "pandas": False,
        "peft": False,
        "scipy": False,
        "sentence_transformers": False,
        "sklearn": False,
        "torch": False,
        "transformers": False,
        "trl": False,
        "vllm": False,
    }


def test_top_level_exposes_fit_and_preference_dataset_only() -> None:
    import treepo

    assert callable(treepo.fit)
    assert treepo.ComposableStatistic.__name__ == "ComposableStatistic"
    assert treepo.TaskState.__name__ == "TaskState"
    assert treepo.TreeNode.__name__ == "TreeNode"
    assert treepo.TreeRecord.__name__ == "TreeRecord"
    assert callable(treepo.family_statistic)
    assert callable(treepo.state_from_value)
    assert callable(treepo.state_to_dict)
    assert treepo.PreferenceDataset.__name__ == "PreferenceDataset"
    assert treepo.PreferenceRecord.__name__ == "PreferenceRecord"
    assert treepo.Candidate.__name__ == "Candidate"
    assert not hasattr(treepo, "run")
    assert not hasattr(treepo, "list_methods")
    assert not hasattr(treepo, "NormalizedOutput")


def test_benchmarks_are_not_top_level_exports() -> None:
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("treepo.runtime")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("treepo.sketches")


def test_public_treepo_llm_ctree_exports_and_py_typed() -> None:
    pkg_root = Path(__file__).resolve().parents[1]
    assert (pkg_root / "src" / "treepo" / "py.typed").is_file()
    license_txt = (pkg_root / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_txt

    src_root = pkg_root / "src"
    code = """
import json
import sys
from treepo.llm import (
    NO_MENTION_SENTINEL,
    RolePromptPolicy,
    chunk_and_average_no_merge_g_artifact,
    exact_additive_merge_g_artifact,
    prompted_ctree_g_artifact,
)
heavy = ["datasets", "dspy", "openai", "pandas", "peft", "scipy", "sentence_transformers", "sklearn", "torch", "transformers", "trl", "vllm"]
g = prompted_ctree_g_artifact(no_mention_sentinel=NO_MENTION_SENTINEL)
g_exact = exact_additive_merge_g_artifact()
g_avg = chunk_and_average_no_merge_g_artifact()
pol = RolePromptPolicy()
print(json.dumps({
    "heavy": {name: name in sys.modules for name in heavy},
    "sentinel": NO_MENTION_SENTINEL,
    "g_op": g["operator"],
    "exact_op": g_exact["operator"],
    "avg_op": g_avg["operator"],
    "has_leaf": bool(pol.leaf_system),
}, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert all(not v for v in payload["heavy"].values())
    assert payload["sentinel"] == "[NO_RELEVANT_MENTION]"
    assert payload["g_op"] == "prompted_ctree_g"
    assert payload["exact_op"] == "exact_additive_merge_g"
    assert payload["avg_op"] == "chunk_and_average_no_merge"
    assert payload["has_leaf"] is True

    # Also verify reverse import order (`_llm_tree` imported before `treepo.llm`) has zero circular import
    rev = subprocess.run(
        [
            sys.executable,
            "-c",
            "from treepo.methods._llm_tree import prompted_ctree_g_artifact as g1; "
            "from treepo.llm import prompted_ctree_g_artifact as g2; "
            "assert g1 is g2",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert rev.returncode == 0


def test_core_numpy_only_chunking_audit_and_dsl_smoke() -> None:
    import numpy as np

    from treepo.audit import clopper_pearson_upper, cross_tree_disagreement_bound, wsr_betting_ucl
    from treepo.chunking import chunk_batch_to_tree_records
    from treepo.dsl import post_stratified_subgroup_contrast, power_tuned_ppi_srswor

    recs = chunk_batch_to_tree_records(
        ["doc_1", "doc_2"],
        ["Paragraph one. " * 40, "Paragraph two. " * 40],
        target_size=200,
        max_size=250,
    )
    assert len(recs) == 2 and all(len(r.nodes) >= 3 for r in recs)
    assert 0.0 < clopper_pearson_upper(0, 29, alpha=0.05) < 0.10
    assert wsr_betting_ucl(np.zeros(30), upper_bound=1.0, alpha=0.05) < 0.15
    dis = cross_tree_disagreement_bound(np.array([2.0, 4.0]), np.array([2.0, 6.0]), eps=0.5)
    assert dis.lower_bound >= 0.0

    y_hat = np.linspace(1.0, 7.0, 40)
    y_true = y_hat + 0.1
    idx = np.arange(0, 40, 2)
    ppi = power_tuned_ppi_srswor(y_hat, y_true[idx], idx, crossfit=True, seed=0)
    assert abs(ppi.estimate - float(np.mean(y_true))) < 0.25

    mask_a = np.arange(40) < 16
    mask_b = (np.arange(40) >= 16) & (np.arange(40) < 32)
    ps = post_stratified_subgroup_contrast(y_hat, mask_a, mask_b, y_true[idx], idx, seed=0)
    assert abs(ps.estimate - float(np.mean(y_true[mask_a]) - np.mean(y_true[mask_b]))) < 0.25


