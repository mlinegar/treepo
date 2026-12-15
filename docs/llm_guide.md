# LLM Guide For treepo

Last audited: 2026-12-12.

This guide is for LLM/code agents working in the standalone `treepo` package. It is the operational companion to `README.md`, `docs/architecture.md`, `docs/boundary.md`, and `docs/training_defaults.md`.

## Start Here

1. Read `AGENTS.md`, then this file.
2. Check `git status --short` before editing. The worktree may already contain user changes.
3. Use `rg` for source search and inspect nearby tests before changing behavior.
4. Keep the package boundary small: `treepo` is a public package; the paper workspace, model-serving launchers, and publication grids live in downstream repos.
5. Prefer public contracts already in `src/treepo/` over adding new ad hoc data shapes.

## Core Rule

`treepo` owns stable C-TreePO interfaces: JSONable task states, labeled tree records, preference records, local-law rows, evidence artifacts, a small `treepo.fit(...)` learning surface, and small runnable examples.

Downstream workspaces own large datasets, model-serving fleets, concrete DSPy programs, trainer applications, long publication campaigns, and domain-specific orchestration. Those systems adapt to `treepo` contracts and register through the public APIs.

## Repo Map

| Path | Role |
| --- | --- |
| `src/treepo/__init__.py` | Lazy public exports (26 symbols). Keep top-level import light. |
| `src/treepo/learning.py` | Package-level `treepo.fit(...)`, `treepo.predict(...)`, and `treepo.align_model_artifacts(...)`. |
| `src/treepo/chunking.py` | Core-light structure-aware lossless chunking (`balanced_dp`, `greedy_hierarchy`, `structure_aligned`, `lexical_cohesion`) and `TreeRecord` bridging (`docs/chunking.md`). |
| `src/treepo/audit.py` | Core-light Audit 1 call-level first-exit accounting, HT totals, finite-sample UCLs, cross-tree disagreement lower bound, and `sample_tree_call_audit` (`docs/audit_and_dsl.md`). |
| `src/treepo/dsl.py` | Core-light Audit 2 SRSWOR/stratified DSL, cross-fit PPI++, FWL/clustered OLS, and gold sample-size calculator (`docs/audit_and_dsl.md`). |
| `src/treepo/_math_stats.py` | Pure-Python exact Normal, Beta, and Student-t quantiles (zero SciPy dependency). |
| `src/treepo/methods/contracts.py` | Stable fit and family contracts (`CTreePOLearningSpec`, `FitResult.scores`, `f_mode`). |
| `src/treepo/methods/learning.py` | Single internal fit loop over a `FamilyRuntime`. |
| `src/treepo/methods/families.py` | Built-in 8-family registry and extension boundary. |
| `src/treepo/methods/runtime.py` | Alternating f/g runtime and split metrics. |
| `src/treepo/methods/_llm_tree.py` | Shared stdlib-only pure-LLM C-Tree execution core imported by `methods/llm.py` and `methods/_dspy_optimizer.py`. |
| `src/treepo/local_law.py` | Canonical C1/C2/C3 row arithmetic and audit summaries. |
| `src/treepo/state.py` | `TaskState` and JSON conversion helpers. |
| `src/treepo/tree.py` | Minimal `TreeNode` / `TreeRecord` artifact shape and `build_balanced_tree_record`. |
| `src/treepo/schedule.py` | Canonical binary merge schedule (`merge_order`, `merge_children`, `merge_depths`, `fold`). |
| `src/treepo/bundles.py` | Task-agnostic labeled-tree bundle loader, `register_bundle_reader`, `official_v4` CMP gate, and `leaf_rollup_report`. |
| `src/treepo/statistic.py` | Public composable statistic protocol. |
| `src/treepo/evidence.py` | Unified evidence artifact builder. |
| `src/treepo/viz.py` | Standalone expandable-tree HTML visualization (`write_tree_visualization_html`). |
| `src/treepo/finetune.py` | Trainer-neutral embedding and LLM fine-tuning views. |
| `src/treepo/bench/` | `treepo-bench` runner, benchmark config IO, checks. |
| `src/treepo/llm/` | Optional client-side LLM and embedding helpers (`OpenAICompatibleChatClient`, `ChatCompletionResult`, `TokenUsage`); the deploying package owns server orchestration. |
| `src/treepo/training/` | Torch tensor layer over `treepo.local_law` training rows. |
| `src/treepo/tasks/manifesto/` | Small Manifesto/RILE fixture/state helpers. |
| `examples/` | Small runnable examples only. |
| `inventory.yaml` | Package boundary inventory checked by release gates. |

## Public Data Shapes

Use these before inventing a new structure:

- `TaskState`: JSONable state produced by `g` and read by `f`.
- `TreeNode` / `TreeRecord`: package-owned tree artifact representation.
- `Candidate`, `PreferenceRecord`, `PreferenceDataset`: the unit-level supervision and preference boundary.
- `LocalLawAuditRow`: theorem-facing C1/C2/C3 row with observed mask, propensity, node weight, depth, and optional oracle loss.
- `ObjectiveSpec`: objective metadata for manifests and evidence.
- `FitResult`: uniform package result with metrics, artifacts, history, summary, and manifest path.
- `OracleTargetSpec`: one coordinate name and oracle provenance record inside
  the ordered joint vector learned by a Semantic Forest. It does not own a
  separate learner, dataset, objective, state kind, or artifact.

## How Fit Works

The public call is:

```python
import treepo

result = treepo.fit(
    {
        "family": "neural_operator",
        "train_data": train_trees,
        "eval_data": eval_trees,
        "preference_data": preferences,
        "backend_config": {"operator_kind": "fno"},
        "axis": {"max_iterations": 2},
    }
)
```

The path is:

1. `treepo.fit(...)` (`src/treepo/learning.py`) merges keyword overrides into the mapping, defaults `backend_config["output_dir"]` to `outputs/treepo_fit`, and constructs `treepo.methods.contracts.CTreePOLearningSpec.from_mapping(spec)` (`treepo.predict(...)` wraps `fit(...)` + `align_model_artifacts(...)` with `max_iterations=0` and strips training-only supervision keys).
2. `treepo.methods.families.resolve_family(...)` builds a `FamilyRuntime`, unless `backend_config["family_runtime"]` injects one for tests or downstream adapters.
3. `treepo.methods._grid_axes.apply_grid_axes(...)` pins the `doc_gold_n` document subset and resolves the `local_label_mix` node-label source (`none` | `gold_fraction` | `llm_distilled` | `pre_attached`) before training (see `docs/training_defaults.md` for the axis surface and defaults).
4. `treepo.methods.runtime.run_alternating_family(...)` executes the declared
   fit ladder and evaluates splits (respecting `f_mode="frozen"` to skip odd
   `train_f` updates when compiling `g` against a frozen reader). A direct
   singleton fits `f`. Every nonidentity C-Tree trains at most one shared `g`;
   `reduce_g` merely applies that same artifact recursively. The result calls
   `g` learned only after a realized update and calls composition supported
   only when the run exercised internal calls.
5. `treepo.methods._fit_result.build_result(...)` writes manifests, `results.json`, prediction rows, `tree_traces/`, `audit_records/`, `llm_telemetry`, preference exports, statistics, evidence, and the persisted `grid_axes` provenance (pinned selected doc ids / node units, mix, seed), and exposes `FitResult.scores`.

If `oracle_targets` is present, its ordered records define the names and
oracle provenance of one dense joint target vector. Steps 2--5 still run once:
the fit uses shared train/evaluation trees, one state space, one declared `g`,
and one joint vector readout `f`. The operator is learned only when the cell
executes a `g` update. Topology is recorded independently:
`full_doc` is singleton geometry and `ctree` includes that base case.
`g_mode="identity"` declares a no-op state mechanism;
`g_mode="fixed"` declares a concrete frozen mechanism; and learned mode
without an update is `trainable_not_updated_this_run`. The forest is the
resulting population
of document C-Trees/views, not a loop of independent target fits. See
`docs/semantic_forests.md`.

Topology, `g_mode`, and target width are separate axes:

- every binary C-Tree has `L >= 1` and `M = L - 1`;
- `full_doc_direct` is singleton `f(reduce_g(T))=f(X)` with one canonical
  identity call `g(X)=X`;
- `ctree_base_summary` is singleton `f(reduce_g(T))=f(g(X))`: it calls the shared `g` once
  and has no realized internal-call or C3 population;
- `ctree_recursive` has `L >= 2` and recursively calls that same `g`;
- `reduce_g(Leaf(b)) = g(b)` and
  `reduce_g(Node(T_L,T_R)) = g(reduce_g(T_L) concat reduce_g(T_R))`; it has no
  separately learned parameters, artifact, or training step;
- `g_mode` never supplies the topology, and a singleton `g` update is not
  evidence of learned composition;
- fixed identity and deterministic analytic mechanisms are controls, not
  learned `g`, and their artifacts/reports must say so; and
- `K=1`, `K=3`, and `K=57` use the same `treepo.fit(...)` API, exact ordered
  named-vector transport, and document-mean sum-L1 evaluation. Width one is
  scalarized only for compatibility reporting.

## Family Boundary

A family runtime must implement:

- `train_f(...)`
- `train_g(...)`
- `score_roots_with_f(...)`
- `validate_artifact(...)`

These methods define an interface, not a claim that both sides were learned.
In particular, not calling `train_g(...)` is interpreted through the declared
`g_mode`: a no-op mechanism for identity, an explicitly supplied operator for
fixed execution, or `trainable_not_updated_this_run` for a shortened learned
ladder. That status does not infer leaf or internal-call count. An injected
analytic `g` or rollup must be one fixed artifact and must not be labeled as
trained in this run.

The runtime distinguishes a `train_g(...)` call from a realized update.
Families whose artifacts do not make that distinction observable should
return `treepo.methods.GTrainOutcome`; its `update_performed` flag is
authoritative. A direct legacy artifact return is treated conservatively, so
an equal/no-op artifact does not become evidence of learned composition.

The provider-neutral language families have distinct capabilities. `llm`
executes direct scoring (`g_mode="identity"`) and fixed pure-LLM C-Tree
operators (`prompted_ctree_g_artifact`, `exact_additive_merge_g_artifact`,
`chunk_and_average_no_merge_g_artifact` on `treepo.llm`) via `methods/_llm_tree.py` with
`RolePromptPolicy`, lossless `no_mention_sentinel` merge bypass,
`META_REFUSAL_RE` guard, explicit `truncation_policy`, multi-target `K>1`
(`root_target_partial`, `f_readout_mode="per_target_section"`), quantile
C-Tree summary calibration (`f_mode="trained"`), and DAG
concurrency; it does not optimize `g`, and an artifact-only `train_g(...)`
call is not an update. `dspy` is optimizer-backed: it learns joint `f` (or
holds `f_mode="frozen"`) and compiles one shared `g` program from role-tagged
leaf/merge examples with optional `local_law_weight > 0` and label-only `g`
support (`require_g_reference_state=False`). `dspy_program` remains the legacy
`f_program` alias; an explicit `g_program` override still denotes the sole
program used throughout the fold. A learned claim requires
`GTrainOutcome(update_performed=True)` and the corresponding realized role
support.

Eight built-in family names are registered: `oracle`, `learnable_constant`,
`classical_sketch`, `sklearn_lda`, `neural_operator`, `fno`, `llm`, and `dspy`.
Register application workflows from the owning downstream package; `treepo`
keeps its family registry small and branch-free.

When adding a built-in family, it should be dependency-light, generally useful, small enough for package tests, and registered in `treepo.methods.families`. Put family-specific knobs in `backend_config`; keep the public fit shape stable.

## Local-Law Boundary

`treepo.local_law` is canonical for scalar C1/C2/C3-targeted row arithmetic:
IPW, propensity clipping, depth weighting, and corrected local-law losses all
live here, and examples and families route through it. A row may be a semantic
witness, separating probe, or scalar readout proxy; the arithmetic does not
upgrade the latter into universal task sufficiency. Build `LocalLawAuditRow`
values and call:

- `corrected_local_law_loss(...)`
- `local_law_objective_summary(...)`
- `audit_local_laws(...)`
- `compute_influence_weighted_overlap(...)`
- `triangle_local_law_residual_from_audit(...)`
- `build_triangle_local_law_error_certificate(...)`

Training code may wrap these operations in tensors, but evidence rows and
reports should round-trip through the dataclasses here.

For error estimation, the audited objective is a point estimate for the
declared row population, not automatically a semantic or root-error radius.
Use `triangle_local_law_residual_from_audit(...)` to package an
`audit_local_laws` payload, or raw rows, together with a caller-supplied
finite-sample/transport bound in the leaf-up channel of a
`TwoChannelResidual`; use
`build_triangle_local_law_error_certificate(...)` when a run also has
document-level root controls, overidentification residuals, common-mechanism
root-error envelopes, or external conditional-average envelopes. The explicit
`allow_point_estimate_proxy_radius=True` compatibility path is descriptive and
is labeled non-semantic in metadata. Propensities
remain sampling probabilities. Structural identification weights, including
additive qsentence/CMP weights, belong in `node_weight` and metadata.

## Preference And Fine-Tuning Boundary

`PreferenceDataset` is the storage boundary. Pairwise DPO, reward-model, GRPO, SFT, embedding pair/triplet, and ranked-row files are all projections of the same dataset.

Use:

- `PreferenceDataset.from_value(...)` to accept records, tables, paths, or compatible objects.
- `PreferenceDataset.to_records(...)` for `general`, `supervised`, `dpo`, `reward`, and `grpo` views.
- `treepo.finetune` for trainer-neutral embedding and LLM export views.

Examples export rows that downstream trainers consume; TRL, sentence-transformers, and serving stacks run downstream against the exported files.

## LLM And Server Boundary

`treepo.llm` provides client-side request/response helpers and optional embedding/chat clients. The deploying package owns server startup, GPU placement, vLLM/SGLang lifecycle, Transformers pipeline construction, large model downloads, and provider credentials.

For structured-output benchmarks, use the provider-neutral
`JSONRequestRecord`, `JSONResultRecord`, and `TokenUsage` artifacts in
`treepo.llm`. The Manifesto task also exposes a strict full-document mass
schema and deterministic RILE readout; see
`docs/full_document_llm_contract.md`. `TokenUsage` retains cache reads and
cache writes as separate canonical counters without assuming that provider
categories form a disjoint partition. Provider transports, batch submission,
private documents, prompt/DSPy campaigns, and locked-split orchestration stay
downstream.

Install `treepo[llm]` for OpenAI-compatible client helpers and
`treepo[dspy]` for optimizer-backed DSPy compilation. `OpenAICompatibleChatClient`
provides `api_bases` round-robin across multi-port vLLM/SGLang fleets,
thread-local `requests.Session` connection pooling (`pool_size`), locked
`/v1/models` resolution, bounded retries/backoff, `default_extra_body` (e.g.,
`{"chat_template_kwargs": {"enable_thinking": False}}`), and structured
`ChatCompletionResult` + `TokenUsage` + `usage_summary()`. Both `llm` and
`dspy` share `methods/_llm_tree.py` (`RolePromptPolicy`, `META_REFUSAL_RE`,
`no_mention_sentinel`, explicit `truncation_policy`, and `execute_llm_trees`
DAG concurrency). DSPy execution uses thread-safe `dspy.context(lm=lm)`
locally rather than mutating global `dspy.configure`. Use `predict_fn` for
direct local `llm` runtimes such as Hugging Face Transformers pipelines or
custom Python callables. DSPy and model-serving libraries load only when code
imports or runs them.

## Examples Policy

Examples must be small, runnable, and package-native. They should use `treepo.fit(...)`, `PreferenceDataset`, `TreeRecord`, `TaskState`, local-law rows, and evidence artifacts. Publication grids live in downstream workspaces.

Good examples:

- `examples/bench/*.yaml` for `treepo-bench` runs.
- `examples/methods/*.toml` plus a small `run_*.py` wrapper.
- `examples/methods/run_llm_backends.py` for OpenAI-compatible, Transformers-style callable, and DSPy-style backend adapter shapes.
- Manifesto examples that use packaged fixtures and export trainer-neutral records.

Large real-data preparation, LLM scoring campaigns, and long runs belong in downstream workspaces.

## Dependency Hygiene

Top-level `import treepo` must stay light. Release checks reject heavy optional imports in core-light modules. Keep imports lazy for optional stacks such as `datasets`, DSPy, OpenAI, vLLM, torch, pandas, transformers, sentence-transformers, TRL, and PEFT.

Other release-hygiene rules:

- Keep generated artifacts, caches, logs, and local outputs out of the git tree.
- Use repo-relative paths in tracked docs/configs.
- Document environment setup through the `uv` workflow.
- Keep `inventory.yaml` aligned when adding or moving package areas.

## Change Patterns

| Task | Preferred move |
| --- | --- |
| Add a new small built-in family | Implement a `FamilyRuntime`, register it in `methods/families.py`, add focused tests and a tiny example if useful. |
| Add a large application family | Keep it outside `treepo`; register a factory from the downstream package. |
| Add task labels or structured summaries | Use `TaskState`, `TreeRecord`, and `PreferenceDataset`. |
| Add local-law supervision | Emit `LocalLawAuditRow`; summarize through `treepo.local_law`. |
| Add trainer data exports | Project `PreferenceDataset` through `treepo.finetune` or `PreferenceDataset.to_records(...)`. |
| Add a benchmark | Prefer `treepo.bench.tasks`; validate config keys and write JSON/CSV. |
| Add docs | Link from `README.md` if user-facing; use repo-relative paths and `uv` commands. |
| Add optional dependencies | Put them behind extras and lazy imports; update release tests if the public boundary changes. |

## Tests To Run

Use focused tests first, then broaden based on risk.

Common focused checks:

```bash
uv run pytest -q tests/test_package_layers.py tests/test_release_gates.py tests/test_unified_contracts.py
uv run pytest -q tests/test_chunking.py tests/test_audit_and_dsl.py tests/test_openai_compatible_serving.py
uv run pytest -q tests/methods/test_paper1_pure_llm.py tests/methods/test_paper1_pure_llm_runtime.py
uv run pytest -q tests/methods/test_family_surface.py tests/methods/test_examples_smoke.py
uv run pytest -q tests/bench/test_markov_runner.py tests/sketches/test_broad_classical_sketches.py
```

Release boundary checks:

```bash
uv lock --check
uv run treepo-bench check release --json
uv run python -m treepo.release
uv build --wheel --sdist --out-dir /tmp/treepo_release_artifacts
```

Full test pass:

```bash
uv run pytest -q
```

## Review Checklist

Before handing work back:

- `git diff` only includes intentional files.
- Public imports remain lazy.
- `treepo.fit(...)` call shape is unchanged unless the user explicitly asked for a breaking change.
- New data uses existing package records rather than bespoke dicts.
- Optional/heavy dependencies are behind extras and local imports.
- Examples stay small, self-contained, and runnable from packaged fixtures.
- Release checks that cover the touched area have run, or failures are reported clearly.

## Existing Docs

- `README.md`: user-facing overview and quick start.
- `docs/tutorials.md`: progressive runnable tutorials (`examples/tutorials/`).
- `docs/architecture.md`: layer and experiment-contract overview.
- `docs/boundary.md`: package inclusion/exclusion policy and extras.
- `docs/chunking.md`: structure-aware lossless chunking and `TreeRecord` bridging (`treepo.chunking`).
- `docs/audit_and_dsl.md`: Audit 1 first-exit auditing (`treepo.audit`) and Audit 2 DSL / PPI++ inference (`treepo.dsl`).
- `docs/training_defaults.md`: fit defaults, built-in families, and extension boundary.
- `docs/methods_module_layout.md`: internal `treepo.methods` decomposition convention.
- `docs/evidence.md`: the per-run evidence artifact shape and semantics.
