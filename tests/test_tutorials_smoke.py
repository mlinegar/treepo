"""End-to-end smoke tests for the runnable tutorials suite and CITATION.cff."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
TUTORIALS_DIR = REPO_ROOT / "examples" / "tutorials"


def _run_tutorial(script_name: str, output_dir: Path, *extra: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(TUTORIALS_DIR / script_name), "--output-dir", str(output_dir), *extra],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"{script_name} exited {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr}"
    )
    assert "status=success" in proc.stdout, proc.stdout
    return proc.stdout


def test_tutorial_01_chunking_and_ctrees(tmp_path: Path) -> None:
    _run_tutorial("01_chunking_and_ctrees.py", tmp_path)
    payload = json.loads((tmp_path / "tutorial_01_summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "success"
    rows = payload["algorithm_comparison"]
    assert {row["algorithm"] for row in rows} == {
        "balanced_dp",
        "greedy_hierarchy",
        "structure_aligned",
        "lexical_cohesion",
    }
    assert all(row["lossless"] is True for row in rows)
    assert payload["atomic_spans"]["interior_violations"] == 0
    assert payload["tree"]["exact_2l_minus_1"] is True
    assert payload["tree"]["root_reconstructs_doc"] is True

    html_path = Path(payload["files"]["html"])
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "<html" in html_text.lower()
    assert "manifesto_2026_coalition" in html_text


def test_tutorial_02_pure_llm_ctree_and_diagnostics(tmp_path: Path) -> None:
    _run_tutorial("02_pure_llm_ctree_and_diagnostics.py", tmp_path)
    payload = json.loads((tmp_path / "tutorial_02_summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "success"
    assert payload["offline_mock"] is True
    guards = payload["pilot_guards"]
    assert guards["bypass_calls"] >= 1
    assert guards["meta_refusal_retries"] >= 1
    assert guards["overflow_count"] == 1
    assert guards["overflow_score_is_nan"] is True

    diag = payload["corollary_1_diagnostic"]
    assert 0.0 < diag["lower_bound"] <= 0.5
    assert diag["ci_low"] < diag["ci_high"]
    assert diag["n_clusters"] == 4


def test_tutorial_03_call_auditing_and_ucls(tmp_path: Path) -> None:
    _run_tutorial("03_call_auditing_and_ucls.py", tmp_path)
    payload = json.loads((tmp_path / "tutorial_03_summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "success"

    scenarios = payload["first_exit_scenarios"]
    assert set(scenarios) == {
        "clean_tree",
        "leaf_c1_failure",
        "eligible_merge_c3_failure",
        "accidental_repair",
    }
    assert all(item["pathwise_identity_holds"] is True for item in scenarios.values())
    assert scenarios["accidental_repair"]["repaired_after_failure"] is True
    assert scenarios["eligible_merge_c3_failure"]["f_merge"] == 1
    assert scenarios["leaf_c1_failure"]["f_leaf"] == 1

    ht = payload["horvitz_thompson"]
    assert ht["flawed_leaf_only"]["prop1_bias"] == pytest.approx(-1.0)
    assert ht["flawed_leaf_only"]["n_uncovered"] == 3

    cb = payload["cost_boundary_L64_K127_m10"]
    assert cb["n_clopper_pearson"] == 29
    assert cb["n_detection_ucl"] == 379
    assert cb["n_minimax_floor"] == 1916
    assert cb["n_wsr_betting"] == 2621
    assert cb["wsr_finite_pop_demo"]["finite_pop"] < cb["wsr_finite_pop_demo"]["infinite_pop"]


def test_tutorial_04_design_based_inference_dsl(tmp_path: Path) -> None:
    _run_tutorial("04_design_based_inference_dsl.py", tmp_path)
    payload = json.loads((tmp_path / "tutorial_04_summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "success"

    econ = payload["economic_mean"]
    true_mu = econ["true_pop_mean"]
    assert abs(econ["naive_plugin"] - true_mu) > 0.4
    assert econ["stratified_power_tuned_dsl"]["se"] < econ["plain_dsl_srswor"]["se"]
    assert econ["plain_dsl_srswor"]["se"] < econ["gold_only_srswor"]["se"]

    decent = payload["decentralization_noisy_dim"]
    assert decent["se"] < decent["plain_dsl_se"]
    assert 0.0 <= decent["lambda_hat"] < 0.5

    ols = payload["case_b_country_fe_clustered_ols"]
    assert ols["case"] == "covariate"
    assert ols["n_fe_groups"] == 12
    assert ols["n_clusters"] > 10
    assert len(ols["coef"]) == 2

    plan = payload["gold_sample_size_plan"]
    assert plan["n_required"] <= plan["n_required_t"] < plan["n_gold_only"]
    assert plan["labels_saved"] > 0


def test_tutorial_05_multi_dimension_amortized_filing(tmp_path: Path) -> None:
    _run_tutorial("05_multi_dimension_amortized_filing.py", tmp_path)
    payload = json.loads((tmp_path / "tutorial_05_summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "success"
    assert payload["offline_mock"] is True
    assert payload["amortization"]["call_reduction_pct"] > 50.0

    tp = payload["trace_persistence"]
    assert tp["n_root_merges_logged"] == 16
    assert tp["tree_trace_files"] and all(Path(p).is_file() for p in tp["tree_trace_files"])
    assert tp["call_audit_files"] and all(Path(p).is_file() for p in tp["call_audit_files"])

    diag = payload["corollary_1_by_dimension"]
    assert set(diag) == {"economic", "environment", "eu_integration", "decentralization"}
    assert all(0.0 < row["lower_bound"] <= 0.5 for row in diag.values())

    assert payload["audit_1_call_sample"]["n_docs"] == 16
    assert payload["audit_1_call_sample"]["rho_min"] > 0.0
    assert payload["audit_2_stratified_dsl"]["se"] > 0.0

    html_path = Path(payload["files"]["html"])
    assert html_path.is_file()
    assert "<html" in html_path.read_text(encoding="utf-8").lower()


def test_citation_cff_is_valid_yaml_and_matches_package_version() -> None:
    cff_path = REPO_ROOT / "CITATION.cff"
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert cff_path.is_file()
    data = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    pkg_version = str(pyproject["project"]["version"])
    assert isinstance(data, dict)
    assert str(data["cff-version"]) == "1.2.0"
    assert str(data["version"]) == pkg_version
    assert str(data["preferred-citation"]["version"]) == pkg_version
    assert data["authors"]
    assert "treepo" in str(data["repository-code"])
