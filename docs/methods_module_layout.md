# `treepo.methods` Module Layout

This is the reference for how the internal `treepo.methods` package is organized
and the convention every cleanup pass follows. Read it before splitting or
merging modules under `src/treepo/methods/`.

The guiding idea: **isolate the messy data work, keep the entry point lean.**
`treepo.fit(...)` and the family runtimes should read top-to-bottom as an
orchestration vignette; the awkward per-row parsing, encoding, and projection
logic lives in focused, clearly-named siblings that the lean surface calls into.

## The convention

Every large module in `treepo.methods` is decomposed the same way:

1. **Keep the public import path stable.** Consumers import from a small set of
   stable surfaces (`treepo.fit`, `treepo.methods.fno`,
   `treepo.methods.preference`, `treepo.methods.runtime`, etc.). Those paths
   never move.
2. **Split implementation by responsibility**, along the *data-prep vs.
   model-logic seam*:
   - **Data-prep** (the messy half): row parsing, scalar/JSON coercion, leaf
     extraction, embedding, target extraction, projection to export shapes.
   - **Model logic / machinery** (the lean half): the family runtime, torch
     models, config coercion, dependency discovery, the data model.
3. **Facades import from responsibility modules directly.** A public facade
   (`preference.py`, `fno.py`, `runtime.py`) imports the real symbols from its
   responsibility modules and re-exports them via `__all__`. Add an
   intermediate hub module only when an existing internal import surface
   genuinely needs preserving; currently every facade imports directly.
4. **Keep the dependency graph acyclic.** Responsibility modules import
   downward (leaf → model → ops); the facade imports from all of them and is
   imported by none of them internally. Break the rare back-edge with a
   deferred (function-local) import.
5. **Preserve laziness.** Keep torch/neuralop imports inside functions and
   methods so `import treepo` and `import treepo.methods` stay light.

### Anti-pattern: re-export stubs over a surviving monolith

A file that is only `from _core import (...)` plus `__all__`, while the
implementation stays in a 40KB+ `_core.py`, adds indirection and makes the tree
*look* decomposed while the work still lives in one monolith. When a `_core`
module holds most of the defs, finish the decomposition: move the real code
into responsibility files and keep `_core` as the lean runtime that calls into
them.

## Stable public surfaces

These import paths are contracts. Changing them is a breaking change.

- `treepo.fit(...)` / `treepo.predict(...)` / `treepo.align_model_artifacts(...)` (`treepo.learning`, `treepo.methods.learning`)
- `treepo.chunking.*` (`chunk_document`, `chunk_documents_batch`, `chunk_to_tree_record`, `chunk_batch_to_tree_records`)
- `treepo.audit.*` & `treepo.dsl.*` (core-light Audit 1 & Audit 2 statistical inference surfaces)
- `treepo.schedule.*` & `treepo.bundles.*`
- `treepo.methods.runtime.{IterationRecord, SplitMetrics, evaluate_splits, run_alternating_family}`
- `treepo.methods.preference.*`
- `treepo.methods.llm.*` (fixed C-Tree artifacts, `RolePromptPolicy`, `NO_MENTION_SENTINEL`, `META_REFUSAL_RE`)
- `treepo.methods.fno.*`
- `treepo.methods.dspy.*`
- `treepo.methods.fixtures.*`
- `treepo.tasks.manifesto.*`
- Family names (8 built-in families in `families.py`, including `"neural_operator"` and `"sklearn_lda"`), config keys, artifact keys, metric keys, manifest paths, and preference export row shapes.

## The central fit and predict path

Top-level `src/treepo/learning.py` exposes `fit`, `predict`, and
`align_model_artifacts`; inside `src/treepo/methods/`, orchestration is split
by responsibility:

- `learning.py` — internal `fit(spec)` orchestrator (~390 lines): normalizes
  inputs, resolves family/supervision/grid axes, runs the ladder, and builds
  the `FitResult`.
- `artifact_alignment.py` — `align_model_artifacts(...)` evaluation-only view
  constructor and digest validator.
- `_fit_inputs.py` — family/runtime resolution, sequence coercion, objective
  resolution.
- `_family_config.py` — shared backend-config validation and extraction helpers.
- `_grid_axes.py` — `doc_gold_n`, `root_observed_doc_ids`, `local_label_mix`
  (`none` | `gold_fraction` | `llm_distilled` | `pre_attached`), and
  `expand_grid_cells`.
- `_supervision.py` — `supervision_level` presets and root/leaf/merge weight
  resolution.
- `_topology_contract.py` — binary C-Tree topology, leaf-count, and merge-count
  contract checks.
- `_distilled.py` — cached teacher node-label attachment backing
  `local_label_mix="llm_distilled"`.
- `_preference_traces.py` — `PreferenceDataset` → f/g training trace conversion.
- `_fit_result.py` — `FitResult` assembly, final-metric flattening, split-metric
  payloads, prediction JSONL writing, plus `write_tree_traces` and
  `write_call_audit_records`.
- `_results.py` — canonical per-cell `results.json` writer (`write_results_json`).
- `_run_manifest.py` — methods manifest writing and JSON default handling.
- `_coerce.py` — scalar/vector coercion helpers shared across methods modules.
- `families.py` — the 8-family built-in registry (`oracle`,
  `learnable_constant`, `classical_sketch`, `sklearn_lda`, `neural_operator`,
  `fno`, `llm`, `dspy`); downstream packages register additional runtimes here.
- `tradeoff.py` — the `TradeoffCurve` record: metric values across one
  ordered axis (canonically error vs `leaf_unit_count`), built from grid
  rows, written as JSON+CSV, rendered by `treepo.viz`.

## Alternating runtime

- `runtime.py` — the public facade for the runtime surface.
- `_runtime_types.py` — runtime dataclasses (`IterationRecord`, `SplitMetrics`).
- `_runtime_evaluation.py` — split evaluation, prediction rows, scalar/vector
  metric math.
- `_runtime_loop.py` — the alternating f/g orchestration loop, the
  train-f/train-g stage schedule, and statistic / local-law payload extraction.

## Neural-operator / FNO stack

`_neural_operator_core.py` is the **lean family runtime**: it holds
`NeuralOperatorFamily`, `FNOFamily`, and the two `build_*_family` functions,
and delegates the messy work to the responsibility modules below. `fno.py` is
the public facade over it; the `"neural_operator"` family name resolves to the
same runtime through `families.py`.

Dependency order (top imports downward):

```
_fno_loss          joint named-vector endpoint loss policy                     (bottom)
   ▲
_fno_config        constants, Config dataclasses, coercion, clamp/safe_float   (machinery)
   ▲
_fno_neuralop      torch/neuralop discovery, constructor kwargs, validation    (machinery)
   ▲
_fno_models        _UnifiedGTreeModel + one shared leaf/merge g                 (model logic)
_fno_encoding      leaf text/token extraction, embedding, numeric features     (DATA-PREP)
_numeric_features  bit-hashing encoder for numeric-token leaf sequences        (DATA-PREP, used by _fno_encoding)
_fno_targets       scalar/vector target extraction                             (DATA-PREP)
_fno_transition    numeric transition-state targets/loss/rows                  (DATA-PREP)
_fno_law_state     metadata/numeric local-law state tracking                   (DATA-PREP)
_fno_statistic     _NeuralOperatorStatistic adapter                            (adapter)
   ▲
_neural_operator_core   lean family runtime + build_* factories                (lean top)
   ▲
fno.py             public facade
```

`_fno_statistic` takes the family as an argument rather than importing the
family class, so it stays below the runtime with no cycle.

## Pure-LLM and DSPy stacks

Both `llm.py` and `_dspy_optimizer.py` share one stdlib-only C-Tree execution
engine:

- `_llm_tree.py` — shared pure-LLM C-Tree execution core imported by both
  `llm.py` and `_dspy_optimizer.py`: role-explicit `RolePromptPolicy`, fixed
  operator artifacts (`prompted_ctree_g_artifact`,
  `exact_additive_merge_g_artifact`, `chunk_and_average_no_merge_g_artifact`),
  lossless `no_mention_sentinel` merge bypass, `META_REFUSAL_RE` guard +
  corrective retry, explicit `truncation_policy`, single-pool DAG concurrency
  (`execute_llm_trees` using `queue.SimpleQueue` + `add_done_callback`),
  `TreeExecutionTrace`, `CallAuditRecord`, `build_call_audit_records`, and
  `aggregate_llm_telemetry`.
- `llm.py` — provider-neutral `PromptedLLMFamily` executing direct scoring
  (`g_mode="identity"`) and fixed pure-LLM C-Trees (`g_mode="fixed"`),
  multi-target `K>1` (`root_target_partial`, `f_readout_mode="per_target_section"`),
  and `_PromptedTextStatistic`.

The optimizer-backed DSPy family is split at the same orchestration/data seam:

- `dspy.py` is the stable public family surface. It owns configuration,
  `f_mode="frozen"`, `configure_objective` (`local_law_weight` integration),
  prediction parsing, and the lean runtime methods that delegate record
  construction and optimization.
- `_dspy_records.py` owns DSPy training data: node/`TaskState` extraction,
  topology-aware leaf/unary-recompression/binary-merge records, role weights,
  `supervised_node_units` (`gold_fraction`) filtering, and group-disjoint
  train/validation splitting.
- `_dspy_optimizer.py` owns compiler integration, thread-safe `dspy.context(lm=lm)`
  execution, warm starts, program persistence/reload, and recursive reduction
  through the one shared `g` via `_llm_tree.py`.

This split keeps provider/compiler machinery and row construction out of the
public parser/config surface without introducing a second learning API.
`_dspy_records.py` also owns the strict binary-topology validation used by
preference export, and canonical propensity resolution lives below both DSPy
and preference ingestion in `treepo.sampling`. Training artifacts record
whether an `f` compile used raw identity input, a reference state, a preference
prompt, or a state generated by the current `g`. Persistence validates the
ordered target/oracle catalog plus signature instructions before warm start;
state-only JSON is the safe default, while whole-program pickle loading is an
explicit trusted-artifact opt-in.

### DSPy source ledger

The recovered standalone source anchor is
`af1dfef6c4d3e670cd47fcf8d231a21a4615a652`; its mirrored pre-PolMeth
ThinkingTrees anchor is `a7dbb96123cc56a372e4527689104351e832e9d2`. The
current task-neutral adaptation preserves optimizer-backed alternating
`f`/current-`g` and current-`f`/shared-`g` semantics; it does not restore the
deleted `_research` dependencies wholesale. The latest qsentence refinements
remain in the ThinkingTrees source.

In particular, shared-`g` compiler learning, scheduled sampling, persistence,
and the alternating `f -> g -> f` path are recovered behavior, not a second
implementation invented for the vector API. The adaptation removes
scalar/positional special cases: K=1 is a one-coordinate named vector and uses
the same record, compiler, persistence, and inference path as K>1. Task-owned
signature prose supplies RILE meaning without forking the learner. Any future
change should be compared against the two anchors above before adding a
parallel training path.

## Preference stack

The public facade `preference.py` imports directly from the responsibility
modules. Split by responsibility:

```
_preference_normalize   row parsing, scalar/JSON coercion, field constants     (DATA-PREP, leaf)
   ▲
_preference_views       supervised/DPO/reward/GRPO projections                 (DATA-PREP)
   ▲
_preference_dataset     Candidate / PreferenceRecord / PreferenceDataset        (data model)
   ▲
_preference_io          dataset IO, export, adapter-view fan-out, previews      (ops)
_preference_tree        TreeRecord-derived units                                (ops)
   ▲
preference.py           public facade
```

The rare back-edge between layers is resolved with a function-local import,
keeping the model/ops layers acyclic.

## Other modules

The remaining files under `src/treepo/methods/` are single-responsibility
already: `contracts.py` (fit and family contracts, including `FitResult.scores`
and `f_mode`), `canonical_defaults.py` (the generic `load_dataclass` TOML
loader), `grid.py` (reproducible method-grid enumeration and JSON/CSV output),
`oracles.py` (built-in oracle scorers), `learnable.py` (the
`learnable_constant` family), `sketch.py` (the `classical_sketch` family), and
`lda.py` (the `sklearn_lda` family and LDA fixture baseline helpers). The
pure-LLM and DSPy stacks are described above.

Core-light top-level companion modules sitting outside `src/treepo/methods/`
(strictly Python stdlib + NumPy): `chunking.py` (structure-aware lossless
chunking and `TreeRecord` bridging), `audit.py` (Audit 1 first-exit accounting,
finite-sample UCLs, `sample_tree_call_audit`, `cross_tree_disagreement_bound`),
`dsl.py` (Audit 2 SRSWOR/stratified DSL, cross-fit PPI++, FWL/clustered OLS),
and `_math_stats.py` (pure-Python exact Normal, Beta, and Student-t quantiles).

## Already-decomposed task/fixture modules

These follow the same pattern and are good templates for the seam:

- `fixtures/` — `hll.py`, `lda.py`, `markov.py` per DGP, `common.py` for shared
  helpers, `__init__.py` as the facade.
- `tasks/manifesto/` — `documents.py`, `sampling.py`, `trees.py`,
  `preferences.py`, `exports.py`, `prompts.py`, `state.py`, `rile.py`;
  `__init__.py` is the facade.

## Adding to the package

- **New helper in an existing stack** → put it in the responsibility module that
  matches its role (data-prep vs. machinery) and add it to that module's
  `__all__`; add it to the facade's re-export list only when the public surface
  needs it.
- **New family** → implement the `FamilyRuntime` protocol
  (`contracts.py`), add a `build_*` factory, and register it in `families.py`.
  Application-heavy families register from downstream packages.
- **Legacy code** → archive by renaming with an `OLD_` prefix and a header
  note, and keep `OLD_*` modules import-free; delete verified-dead code
  outright (git history preserves it).

## Checks

Run the focused suite for the surface you touched plus the release gates:

```bash
uv run pytest tests/methods -q
uv run pytest -q            # full suite + release gates
```

Verify laziness is intact:

```bash
uv run python -c "import sys, treepo; assert 'torch' not in sys.modules and 'neuralop' not in sys.modules"
```
