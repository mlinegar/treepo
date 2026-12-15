# Changelog

## Unreleased — on `main` since the v0.2.0 tag

The package version reads 0.2.0 ahead of the next tagged cut. Additions since
the v0.2.0 tag combine supervision-grid support, core-light chunking, Audit 1 &
Audit 2 statistical inference, pure-LLM C-Trees, and MIT release packaging:

- **Core-light structure-aware chunking (`treepo.chunking`):** added
  `chunk_document`, `chunk_documents_batch`, `chunk_to_tree_record`,
  `chunk_batch_to_tree_records`, `ChunkingConfig`, `BoundaryLevel`,
  `StructuralIndex`, and `TokenOffsetIndex`, supporting four deterministic
  label-free algorithms (`balanced_dp` Knuth--Plass default, `greedy_hierarchy`,
  `structure_aligned`, `lexical_cohesion`), exact char-for-char lossless
  reconstruction when `overlap == 0`, `atomic_spans`, and single-pass duck-typed
  Hugging Face Rust / `tiktoken` offset indexing with zero heavy top-level
  imports ([`docs/chunking.md`](docs/chunking.md)).
- **Core-light Audit 1 & Audit 2 statistical inference (`treepo.audit`,
  `treepo.dsl`, `treepo._math_stats`):**
  - `treepo.audit`: exact pathwise first-exit indicators
    (`compute_first_exit_indicators`), Horvitz--Thompson call-audit totals with
    uncovered-call bias diagnostics (`ht_document_failure_total`),
    `sample_tree_call_audit`, finite-sample UCLs (`clopper_pearson_upper`,
    `detection_ucl`, `hoeffding_ucl`, `empirical_bernstein_ucl`,
    `wsr_betting_ucl` with optional finite-population `population_size`,
    `zero_failure_minimax_floor`), and `cross_tree_disagreement_bound`.
  - `treepo.dsl`: `difference_estimate_srswor`, `subgroup_contrast_srswor`,
    `post_stratified_subgroup_contrast` (conditional post-stratified two-domain
    contrast eliminating random group-count noise with Welch--Satterthwaite
    $t$-df), `power_tuned_ppi_srswor` (with finite-population-exact
    leave-training-fold-out cross-fit centering), `allocate_disagreement_strata`,
    `stratified_difference_estimate` (with optional per-stratum `power_tune`,
    `crossfit`, and `clip_lambda`), `allocate_group_stratified_sample`,
    `dsl_ols_regression` (Case A/B/Both, exact FWL fixed-effect $U$-statistic
    via `fe_groups`, `non_psd_fallback="shrink_to_gold"`, and cluster-robust
    sandwich SEs via `clusters=`), `dsl_iv_2sls`, `gold_sample_size`, and
    `dsl_ppipp_estimate` ([`docs/audit_and_dsl.md`](docs/audit_and_dsl.md)).
  - `treepo._math_stats`: zero-SciPy exact Normal, Beta, and Student-t quantiles
    accelerated with Acklam + Halley, AS109 + Halley, Cornish--Fisher warm
    starts, and bounded `@lru_cache`.
- **Pure-LLM C-Tree engine, zero-DSPy quantile few-shot calibration, & DSPy local-law compilation:**
  - Publicly re-exported `RolePromptPolicy`, `prompted_ctree_g_artifact`,
    `exact_additive_merge_g_artifact`, `chunk_and_average_no_merge_g_artifact`,
    and `NO_MENTION_SENTINEL` on `treepo.llm` (backed by the shared
    `treepo.methods._llm_tree` engine with lossless `no_mention_sentinel` merge
    bypass, `META_REFUSAL_RE` guard with bounded corrective retry, explicit
    `truncation_policy`, `tree_traces/`, `audit_records/`, `llm_telemetry`,
    explicit C2 `recompression_rounds`, and deadlock-free DAG concurrency).
  - Added zero-DSPy quantile-stratified C-Tree summary calibration on
    `family="llm"` (`f_mode="trained"` / `"learned"`), compressing $k$
    quantile-selected training documents through $g$ (`skip_readout=True`) to
    produce in-distribution C-Tree root-summary exemplars (plus per-target
    section exemplars on shared `K>1` trees) and hashing exemplars into
    resume checkpoint digests.
  - Added `treepo.predict(...)` and `FitResult.scores` for zero-update frozen
    inference; added `f_mode="frozen"`, `local_law_weight` objective forwarding,
    `root_target_partial` / `node_target_partial`, label-only `g` training,
    thread-safe `dspy.context(lm=lm)`, and multi-port `api_bases` +
    `default_extra_body` + `ChatCompletionResult` on `OpenAICompatibleChatClient`.
- **Supervision grids, Semantic Forests, and bundle contracts:**
  - Supervision-grid axes as spec fields: `doc_gold_n` (nested, pinned
    per-seed document subsets), `local_label_mix` (`none` / `gold_fraction` /
    `llm_distilled` / `pre_attached`), and `seed`, plus a grid-cell expander
    (`treepo.methods._grid_axes`).
  - Labeled-bundle loader (`treepo.bundles.load_labeled_tree_bundle`,
    `register_bundle_reader`, `record_from_tree_row`, `leaf_rollup_report`,
    and the `official_v4` CMP code-convention refusal gate;
    [`docs/bundle_contract.md`](docs/bundle_contract.md)).
  - Per-node supervision through `fit()`, distillation lane (`treepo.distilled`),
    per-cell `results.json` ([`docs/results_schema.md`](docs/results_schema.md)),
    `treepo.align_model_artifacts(...)`, and FNO micro-batch / eval chunking.
- **Packaging, tutorials, and licensing:**
  - Added `examples/quickstart.py` and five runnable tutorials under
    `examples/tutorials/` ([`docs/tutorials.md`](docs/tutorials.md)),
    `CITATION.cff`, PEP 561 `py.typed`, `treepo[tokenizers]` and `treepo[dspy]`
    extras, isolated slim-wheel CI checks, OIDC Trusted Publishing workflow
    (`.github/workflows/publish.yml`), and switched the package license to MIT.

## v0.2.0 — unified `fit()` surface

Added:

- Executed objectives: `fit()` resolves the `ObjectiveSpec` once and hands it
  to the family through `configure_objective`. The neural-operator families
  train on the convex root + local-law objective; a family that cannot execute
  a law-bearing objective raises instead of recording it as provenance only.
- `treepo.schedule`: one canonical definition of merge order, children,
  depths, and folds, shared by every family.
- Warmstart: neural-operator artifacts save their weights (`weights_path`),
  and passing them back through `initial_artifacts` resumes the trained model.
- Local-law audit rows from every built-in family, with law auditing on by
  default for the `llm` and `dspy` routes. Law kinds accept the paper, Lean
  numbering, and Lean channel spellings from one alias table.
- `sklearn_lda` family.
- `treepo.identification`: additive root-sensitivity and information weights
  for partially observed trees.
- Two-channel error certificates
  (`treepo.certificate.build_two_channel_error_certificate`,
  `treepo.local_law.triangle_local_law_residual_from_audit`) with
  common-mechanism and conditional-average envelope adapters; see
  [`docs/evidence.md`](docs/evidence.md).
- LLM client: `OpenAICompatibleChatClient` and `build_chat_client`. The `llm`
  family calls OpenAI-compatible `/v1` servers (vLLM, SGLang, hosted APIs)
  directly or uses an injected `predict_fn`; `dspy` takes the same server
  settings. Example: `examples/methods/run_llm_backends.py`.
- [`docs/preference_data.md`](docs/preference_data.md) documents the
  `PreferenceDataset` boundary.

Changed:

- The core install is numpy-only. `torch`/`neuraloperator`,
  `scikit-learn`/`scipy`, and `datasets` move to the `torch`, `lda`, and `hf`
  extras (all included in `all`); a missing extra fails at first use and names
  the extra.
- `fit()` trains by default (one `f` pass and one `g` pass); pass
  `axis={"max_iterations": 0}` for an evaluation-only run.
- Without an `output_dir`, `treepo.methods.learning.fit()` now writes to
  `outputs/treepo_fit`, matching `treepo.fit()`, instead of a temporary
  directory.

## v0.1.1 — first release

Shipped public surface:

- `treepo.fit()` and `treepo.methods.learning.fit()` as the single learning
  entrypoint over the built-in family runtimes.
- Seven built-in families: deterministic oracles, learnable constants,
  classical sketches, FNO, generic neural operators, provider-neutral LLM
  callables, and provider-neutral DSPy programs. Downstream packages register
  additional runtimes with `treepo.methods.families.register_family(...)`.
- Unit-level `PreferenceDataset` records, JSONable task states, tree records
  with validation and summaries, fine-tuning export views, and executable
  `ComposableStatistic` hooks — including per-node `f` readouts
  (`node_readouts`) over the merge trace.
- Local-law training objectives (`treepo.training.local_law`) with the
  root-at-depth-0 `gamma^depth` convention, local-law audit rows, uniform
  node-audit designs (`treepo.sampling.sample_node_audit` /
  `apply_node_audit`), objective metadata, and component-radius certificates
  (`treepo.certificate`).
- The tree visualization (`treepo.viz.write_tree_visualization_html`): one
  self-contained HTML file per run with sampled-node markers, gold and
  prediction labels, text and `g`-state summaries, per-node readouts,
  local-law losses on the synthesized merge tree, and audit, certificate,
  and tradeoff panels.
- The `TradeoffCurve` record (`treepo.methods.tradeoff`): the named
  error-vs-`leaf_unit_count` artifact, built from grid rows, written as
  JSON+CSV, rendered by the visualization.
- Fixture record converters (`markov_tree_records`, `lda_tree_records`,
  `hll_tree_records`) with exact per-leaf gold labels and one shared
  `tree_id` convention across DGPs.
- The `treepo-bench` CLI: `run` for single experiments with JSON/CSV output,
  `check {inventory,hygiene,release}` for package gates.
- Extras: `bench` (YAML config IO), `sketches` (datasketches adapters), `llm`
  (the requests-based OpenAI-compatible client layer), and `all`.
- Source-tree examples under `examples/bench` and `examples/methods`,
  including five reference visualization views.

Scope notes:

- `treepo.certificate` is a component-radius ledger; callers supply Lipschitz
  readout and measurement-error terms in their radii where a bound needs them.
- Large application workflows (full LDA recovery campaigns, Manifesto/RILE
  training) run in downstream packages that register their families here.
- The wheel ships the `treepo` package; examples live in the source checkout.

See [`README.md`](README.md) for the layout and
[`docs/training_defaults.md`](docs/training_defaults.md) for canonical defaults.
