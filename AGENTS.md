# AGENTS.md - treepo Agent Quick Start

This checkout is the standalone `treepo` package. For detailed guidance, read `docs/llm_guide.md` after this file.

## Working Rules

- Check `git status --short` before editing; preserve unrelated user changes.
- Use `rg` for search and inspect nearby tests before changing behavior.
- Keep the package boundary small. Large application workflows, model-serving orchestration, publication grids, and private datasets belong downstream.
- Preserve the public learning/inference surface: `treepo.fit(...)`, `treepo.predict(...)`, and `treepo.align_model_artifacts(...)`.
- Use existing public records before creating new shapes: `TaskState`, `TreeRecord`, `PreferenceDataset`, `LocalLawAuditRow`, `ObjectiveSpec`, and `FitResult`.
- Keep top-level `import treepo` light. Heavy optional stacks must remain behind extras and lazy imports.
- Keep examples small, provider-neutral, and runnable without model servers unless explicitly documented as downstream-owned.

## Common Commands

```bash
uv sync
uv run pytest -q
uv run pytest -q tests/test_package_layers.py tests/test_release_gates.py tests/test_unified_contracts.py
uv run treepo-bench check release --json
uv run python -m treepo.release
```

## Package Map

- `src/treepo/learning.py`: package-level `treepo.fit(...)`, `treepo.predict(...)`, and `treepo.align_model_artifacts(...)`.
- `src/treepo/chunking.py`: core-light structure-aware lossless chunking and `TreeRecord` bridging (`docs/chunking.md`).
- `src/treepo/audit.py`, `src/treepo/dsl.py`, and `src/treepo/_math_stats.py`: core-light Audit 1 call-level auditing and Audit 2 design-based DSL / PPI++ inference (`docs/audit_and_dsl.md`).
- `src/treepo/methods/`: fit contracts, 8-family registry, alternating runtime, built-in families, and shared pure-LLM C-Tree engine (`methods/_llm_tree.py`).
- `src/treepo/local_law.py`: canonical C1/C2/C3 row arithmetic and audit summaries.
- `src/treepo/state.py`, `src/treepo/tree.py`, and `src/treepo/schedule.py`: JSONable state, tree artifact boundaries, and canonical binary merge schedules.
- `src/treepo/bundles.py`: task-agnostic labeled-tree bundle loader (`register_bundle_reader`, `official_v4` CMP gate, `leaf_rollup_report`).
- `src/treepo/finetune.py`: trainer-neutral export views from `PreferenceDataset`.
- `src/treepo/bench/`: `treepo-bench` runs and release checks.
- `examples/`: small package-native examples.
- `inventory.yaml`: release-checked package boundary inventory.

## Before Handoff

Run the focused tests for touched areas. If you cannot run a relevant check, say so with the exact reason. Do not hide existing dirty-worktree or broader-suite failures.
