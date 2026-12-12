# Per-cell `results.json` (results_version 0.1)

Every `fit()` run writes `results.json` to its `output_dir`, next to the run
manifest. It is the one artifact a grid cell contributes to cross-cell
comparison tooling (the ThinkingTrees W-ledger scripts). Writer:
`treepo.methods._results.write_results_json`.

For a Semantic Forest, `results.json` still describes one fit cell. Its
forest block records `definition="single_shared_g_joint_vector_f_star"`,
`target_order`, the ordered target/oracle records, the shared schema digest,
and oracle provenance. Native vector FNO `f`/`g` artifacts separately declare
their current training loss and target schema; width-one scalar-family
artifacts retain their native scalar representation behind the package's
vector boundary adapter. Predictions and metrics belong to one joint vector
readout and one declared `g`; there are no target child fits or
target-owned artifacts. `cell.g_mode` records configured policy;
`g_contract` records realized operator, fit status, warm-start presence, and
separate call/update counts. The mechanism is called learned in this run only
when `g_contract.learned_this_run=true`; a verified learned warm start is
reported separately as `learned_shared_reused`. `model_artifact_contract`
records the universal equation `f(reduce_g(T))`, artifact digests, source and
scope IDs, exact-`f` reuse, and either exact source-`g` reuse or canonical
identity `g`. Aligned cells are evaluation-only and require
`axis.max_iterations=0`.

Every binary C-Tree has
`L >= 1` leaves and `M = L - 1` merge applications. `full_doc` is full-span
singleton geometry, not a synonym for identity; `ctree` is the recursive
grammar and includes that singleton. The declared representation path
(`g_contract.declared_representation` and `cell.axis.representation`)
distinguishes:

- `full_doc_direct`: `f(reduce_g(T)) = f(X)` with one materialized canonical
  identity call `g(X)=X`;
- `ctree_base_summary`: `f(reduce_g(T)) = f(g(X))`, with one nonidentity `g`
  call and no internal call; and
- `ctree_recursive`: `f(reduce_g(T))` with `L >= 2` and `M >= 1`, where every
  leaf and internal node invokes the same `g` artifact.

`reduce_g` is derived recursion, not a second operator or learner:
`reduce_g(Leaf(b)) = g(b)` and
`reduce_g(Node(T_L,T_R)) = g(reduce_g(T_L) concat reduce_g(T_R))`.
Call-count fields may separate leaf and internal support, but all updates and
parameters belong to the one recorded `g` artifact.

`g_mode` records identity, fixed, or learned policy. Identity is valid only on
the direct singleton path; recursive composition requires fixed or learned
`g`. A learned operator records `operator=learned_shared` only after an
executed update, `operator=learned_shared_reused` for a verified initial
artifact evaluated without an update, and otherwise
`operator=trainable_not_updated_this_run`. A summarized-singleton update
changes the shared `g` from leaf-call support only; it is not learned
composition. A deterministic
operator declares `g_mode=fixed` and a concrete fixed artifact. Neither an
unused `g` slot nor a skipped training stage may be reported as learned.
Representation, derived execution path, leaf count, merge-application count,
configured mode, and realized outcome remain visible when cells are compared.

The generic provider-neutral `llm` family executes fixed pure-LLM C-Tree
artifacts (`prompted_ctree_g`, `exact_additive_merge_g`,
`chunk_and_average_no_merge`) and direct identity scoring, and does not
optimize `g`; its fixed artifacts must never be reported as learned. The
optimizer-backed `dspy` family can compile one shared leaf/merge `g`, but a
learned claim still requires its explicit realized update and role-support
fields.

The learned Semantic-Forest grid defaults to `max_iterations=3` (`f -> g ->
f`). For DSPy it also records
`f_record_source="generated_when_available"`: the initial `f` may use
references before a learned `g` exists, and the final `f` consumes current-`g`
states. `f_record_source="gold_state"` denotes the explicit reference-state
ablation. These fields distinguish a final readout refit from a run that stops
immediately after updating `g`.

The oracle/evaluation point distance is the sum L1 distance at every width:
`sum_j |prediction_j-target_j|`. `K=1`, `K=3`, and `K=57` use the same API,
exact named-vector row contract, and reduction. At width one this is the same
absolute-error calculation, not a special scalar path. The dense
neural-operator/FNO family trains root, node-readout, and vector-state rows
with that same unnormalized sum-L1 reduction by default. Artifacts record the
loss name/definition; `coordinate_mean_mse` is an explicit legacy opt-in.
Per-dimension metrics remain named and unpooled diagnostics. Neither pooled
L1 alone is evidence that arbitrary cross-target dependencies were preserved.
A future dependence-sensitive joint loss or probe must receive
its own name/version and result block rather than being inferred from a pooled
coordinate metric.

For a one-target catalog, the results schema preserves the legacy scalar
readout and metric fields by unwrapping the sole coordinate. It also emits
named-vector mappings, target/oracle provenance, catalog digest, and per-target
mirror metrics. Legacy fields—including `teacher_vector`—remain unchanged; the
named target is carried separately in `target_by_name`. Thus `m = 1` is
computationally conservative after forgetting the additive schema, but its
`results.json` is not promised to be byte-identical to a legacy scalar file.
For `m > 1`, `prediction_scalar` is null and there is no implicit
first-coordinate, mean, or other scalar projection; any scalar summary must
name a separate estimand.

## Blocks

- **`cell`** — what was run: `family`, `g_mode`, `g_contract`, `schedule`,
  `model_artifact_contract`, `seed`, `axis` (including `representation`, leaf
  count, merge-application count), `supervision` (named level + resolved
  weights), `grid_axes` (doc_gold selection, label mix + attach report),
  `objective`, `n_iterations`, and `final_stage_label`. `g_mode` uses
  `identity|fixed|learned`; `g_contract.operator`, `fit_status`,
  `learned_this_run`, `initial_g_artifact_present`, and
  `train_g_call_count`/`g_update_count` describe attempts and realized updates
  separately.
- **`oracle_metric`** — declared point metric metadata (`metric="l1"`,
  `point_distance="sum_absolute_coordinate_error"`).
- **`g_contract`** — top-level mirror of the realized `g` operator contract
  (`declared_representation`, `operator`, `fit_status`, `learned_this_run`,
  `train_g_call_count`, `g_update_count`, `initial_g_artifact_present`).
- **`model_artifact_contract`** — the package-wide model identity block. A
  reuse cell records `mode="reuse"`, the recursive source pair digest,
  `f_alignment="exact_source_artifact"`, and either
  `g_alignment="exact_source_artifact"` or
  `g_alignment="canonical_identity"`. The same block is mirrored under
  `cell` and in `FitResult.summary`/`FitResult.artifacts`.
- **`metrics`** — `pooled_across_dimensions: false` always;
  `splits.<split>` carries:
  - `external` / `internal`: `n`, `pearson_r`, `mae_native`, and
    `normalized_abs_error` = mean |ŷ−y| / (b−a) — the W1 `R_j` — with
    `scale_bounds` and `scale_bounds_source` recorded (`observed_gold_range`
    until a task supplies native bounds);
  - `joint`: the `l1` point metric, mean sum-absolute-coordinate distance,
    and the number of prediction/target vectors entering that mean (when
    `root_target_partial=True`, `joint` L1 is computed over mutually observed
    coordinates only);
  - `per_dimension`: unpooled per-dimension metrics (pooling across
    dimensions inflates Pearson and is banned);
  - `sim`: `theta_first_regime_accuracy`, `theta_last_regime_accuracy`,
    `contextual_mae` — the standing pairing, null when the cell has no sim
    channel but always present.
- **`local_laws`** — the evidence artifact's per-law summary
  (`summary`, `by_law_kind`, `source`).
- **`cost`** — reported separately across distinct components, never blended:
  - `label_cost`: gold doc labels consumed (pinned doc_gold count), node
    label source, gold vs distilled node-label counts,
    `pre_attached_node_labels_consumed` and `pre_attached_provenance` (when
    `local_label_mix="pre_attached"`), plus leaf/merge/recompression training
    row counts (including DSPy artifact-fallback counts
    `leaf_domain_training_row_count`, `merge_domain_training_row_count`,
    `recompression_training_row_count`);
  - `one_time_compute`: fit wall seconds, train tree count, iterations,
    `configured_max_iterations`, `f_update_count`, and `g_update_count`;
  - `marginal_inference`: eval prediction count plus, for pure-LLM and DSPy
    runs, `llm_telemetry` (prompt/completion/total/cached/reasoning tokens,
    peak prompt tokens, meta-refusal retries, abstention/error counts, summary
    length token stats), `overflow_count`, and `truncated_count`;
  - `resummary_ops`: `{count, population}` — `"empty_by_construction"` when
    `recompression_rounds == 0`, or `"observed"` with the realized C2
    recompression count when `recompression_rounds > 0`, so an empty
    deployed-C2 stratum stays visible instead of reading as a pass. The same
    rule applies to every zero-merge singleton C-Tree, whether its state path
    is direct, fixed, or learned. A nonidentity singleton `g` call has a
    realized C1 population, but its C3 population is structurally empty. A
    singleton `g` update therefore changes the shared operator from leaf-call
    support only; it is not a learned-composition result.
- **`audit_rows`** — pointers to persisted per-call Audit 1 records and full
  per-document execution traces emitted by pure-LLM/DSPy tree runs:
  - `files`: `audit_records/iter_*_call_audit.jsonl` (one row per executed
    leaf, binary merge including root merge, and optional C2 resummary call);
  - `tree_trace_files`: `tree_traces/iter_*_tree_traces.jsonl[.gz]` (complete
    `TreeExecutionTrace` JSONL records consumable by
    `treepo.audit.sample_tree_call_audit`).
- **`paired_rows`** — pointers to the per-document
  `prediction_records/iter_*_post_eval.jsonl` files plus the field mapping
  (`key=tree_id`, `prediction=prediction_scalar`, `gold=expert_score`,
  `teacher=teacher_score`, `split=split`) that paired-Δ / bootstrap tooling
  ingests for legacy scalar fits. Named-vector fits additionally expose
  `named_vector_fields`, mapping the same row key/split to `target_order`,
  `prediction_by_target`, `target_by_name`, and `oracle_ids_by_target`. A
  singleton named vector also fills `prediction_scalar` with its sole
  coordinate so the legacy paired metrics remain available. With multiple
  targets, `prediction_scalar` is deliberately null and is never treated as
  coordinate zero or a coordinate average.
