# treepo

`treepo` is a Python package for learning and auditing composable tree
operators for C-TreePO.

It is for tasks where a judgment depends on information spread across a long
document: split the document, compose local summaries, and check whether the
root preserves the task-relevant value. The C-TreePO paper gives local-law
propagation guarantees and sampled-node audits with design-based confidence
envelopes for the realized tree.

It provides a small public API for fitting tree-operator families, recording
tree and preference artifacts, and checking local laws over composable states.

## Setup

Add `treepo` to a `uv` project:

```bash
uv add "treepo @ git+https://github.com/mlinegar/treepo"
```

Add optional OpenAI-compatible client helpers or optimizer-backed DSPy with:

```bash
uv add "treepo[llm] @ git+https://github.com/mlinegar/treepo"
uv add "treepo[dspy] @ git+https://github.com/mlinegar/treepo"
```

From a source checkout:

```bash
uv sync
uv run pytest -q
uv run treepo-bench run markov \
  --config examples/bench/markov.yaml \
  --json-out outputs/markov.json \
  --csv-out outputs/markov.csv
```

The core install is slim (numpy only). Heavy stacks are extras: `treepo[torch]`
for the neural-operator families (`fno`, `neural_operator`), `treepo[lda]` for
the sklearn LDA family, `treepo[hf]` for Hugging Face dataset export,
`treepo[sketches]` for sketch backends, `treepo[llm]` for LLM clients,
`treepo[tokenizers]` for fast Rust token-offset chunking (`TokenOffsetIndex`),
`treepo[dspy]` for optimizer-backed prompt programs, `treepo[bench]` for
benchmark config IO, and `treepo[all]` for everything.
Missing extras fail lazily at first use with the extra named in the error.

## Usage

Use the Python API with any registered family:

```python
import treepo

result = treepo.fit({
    "family": "oracle",
    "train_data": train_trees,
    "eval_data": eval_trees,
})
```

For prompted-LLM runs, install `treepo[llm]`. `family="llm"` calls
OpenAI-compatible `/v1` servers directly (including vLLM, SGLang, hosted
OpenAI-compatible APIs, and multi-port `api_bases` round-robin pools), or any
direct Python callable via `predict_fn` (such as Transformers pipelines).
Beyond direct scoring (`g_mode="identity"`), `family="llm"` executes full fixed
pure-LLM C-Trees (`g_mode="fixed"` with `prompted_ctree_g_artifact`,
`exact_additive_merge_g_artifact`, or `chunk_and_average_no_merge_g_artifact`
from `treepo.llm`), including multi-target `K>1` shared trees
(`root_target_partial=True`, `f_readout_mode="per_target_section"`),
`RolePromptPolicy`, lossless `no_mention_sentinel` merge bypass, runtime
`META_REFUSAL_RE` guard, explicit `truncation_policy`, deadlock-free DAG
concurrency (`max_concurrency`), and zero-DSPy quantile-stratified C-Tree
summary readout calibration (`f_mode="trained"`). It does not optimize `g`.
DSPy runs (`family="dspy"`, `treepo[dspy]`) use the same serving stack to
compile the joint readout `f` (or hold `f_mode="frozen"`) and one shared `g`
with optional `local_law_weight > 0`.

One common local setup is:

```bash
MODEL=Qwen/Qwen2.5-7B-Instruct  # replace with your HF model id or local path
SERVED_MODEL_NAME="$MODEL"      # or a short alias; must match lm_config["model"]
HOST=0.0.0.0
PORT=8000
TENSOR_PARALLEL=1
MAX_MODEL_LEN=32768
GPU_MEMORY_UTILIZATION=0.85
API_KEY=EMPTY

CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --tensor-parallel-size "$TENSOR_PARALLEL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --api-key "$API_KEY"

curl -H "Authorization: Bearer $API_KEY" \
  "http://localhost:${PORT}/v1/models"
```

Add any model-specific vLLM flags to the `vllm serve` command; `treepo` only
requires an OpenAI-compatible `/v1` endpoint and a model name that appears in
`/v1/models`. If your vLLM environment ships CUDA libraries outside the system
path, activate that environment before launch; the source checkout also includes
`scripts/start_vllm.sh`, which sets up common bundled CUDA runtimes.

```python
lm_config = {
    # Must match the model id returned by /v1/models, or the alias passed to
    # vLLM with --served-model-name. Use api_bases=[...] for multi-port pools.
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "api_base": "http://localhost:8000/v1",
    "api_key": "EMPTY",
    "max_tokens": 400,
    "temperature": 0.0,
    "default_extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "seed": 0},
}

# Fixed pure-LLM C-Tree execution (zero-shot prompted g, zero silent truncation)
from treepo.methods.llm import prompted_ctree_g_artifact

result = treepo.fit({
    "family": "llm",
    "g_mode": "fixed",
    "train_data": train_trees,
    "eval_data": eval_trees,
    "initial_artifacts": {"g": prompted_ctree_g_artifact(no_mention_sentinel="[NO_RELEVANT_MENTION]")},
    "backend_config": {
        **lm_config,
        "max_concurrency": 32,
        "truncation_policy": "skip_overflow",
        "prompt_template": "Return only one numeric score.\n\n{text}\n\nScore:",
    },
})
```

For direct local inference with Transformers or another runtime, pass a
callable instead of `api_base`:

```python
def predict_fn(*, prompt, **kwargs):
    output = pipeline(prompt, max_new_tokens=16)
    return output[0]["generated_text"]

result = treepo.fit({
    "family": "llm",
    "train_data": train_trees,
    "eval_data": eval_trees,
    "backend_config": {"predict_fn": predict_fn},
})
```

For DSPy prompt compilation, provide a non-disabled optimizer plus `lm_config`.
The family constructs default vector `f`/`g` programs from the declared target
schema (or accepts explicit `f_program` and `g_program` adapters; `dspy_program`
remains a compatibility alias for `f_program`), supports `f_mode="frozen"`,
`local_law_weight > 0`, `root_target_partial=True`, and label-only `g` training
(`require_g_reference_state=False` with custom `g_metric`).

### Pure-LLM C-Tree, Cross-Tree Audit, and Design-Based Inference (Paper 1 Workflow)

```python
import numpy as np
import treepo
from treepo.audit import cross_tree_disagreement_bound, sample_tree_call_audit
from treepo.chunking import chunk_batch_to_tree_records
from treepo.dsl import (
    allocate_disagreement_strata,
    power_tuned_ppi_srswor,
    stratified_difference_estimate,
)

# 1. Partition documents losslessly (Knuth--Plass balanced DP) and compile shared g
train_trees_8k = chunk_batch_to_tree_records(train_ids, train_texts, target_size=8000, root_labels=train_y)
val_trees_8k = chunk_batch_to_tree_records(val_ids, val_texts, target_size=8000, root_labels=val_y)

fit_res = treepo.fit({
    "family": "dspy",
    "g_mode": "learned",
    "f_mode": "frozen",
    "train_data": train_trees_8k,
    "eval_data": val_trees_8k,
    "local_law_weight": 1.0,
    "seed": 0,
    "backend_config": {
        "optimizer": "bootstrap_random_search",
        "lm_config": lm_config,
        "max_completion_tokens": 400,
        "max_concurrency": 32,
        "no_mention_sentinel": "[NO_RELEVANT_MENTION]",
    },
})

# 2. Label-free diagnostic: score frozen C-Tree across two leaf sizes via treepo.predict
corpus_4k = chunk_batch_to_tree_records(doc_ids, docs, target_size=4000)
corpus_16k = chunk_batch_to_tree_records(doc_ids, docs, target_size=16000)
preds_4k = treepo.predict(corpus_4k, fit_res)
preds_16k = treepo.predict(corpus_16k, fit_res)

disagreement = np.abs(preds_4k.scores - preds_16k.scores)
lb = cross_tree_disagreement_bound(preds_4k.scores, preds_16k.scores, eps=0.5)

# 3. Audit 1 (calls): sample internal C1/C3 calls with logged propensities
call_audit = sample_tree_call_audit(preds_4k, n_calls=10, seed=0)

# 4. Audit 2 (documents): stratified design (or SRSWOR cross-fit PPI++)
strata = allocate_disagreement_strata(disagreement, n_total=50, n_strata=2, pi_min=0.05)
strat_idx = strata.sample_indices(np.random.default_rng(0))
strat_res = stratified_difference_estimate(
    preds_4k.scores, strata.strata_all, gold_labels[strat_idx], strat_idx, power_tune=True
)
# Under SRSWOR (never mix stratified indices into SRSWOR PPI++):
srs_idx = np.random.default_rng(0).choice(len(docs), size=50, replace=False)
ppi_res = power_tuned_ppi_srswor(preds_4k.scores, gold_labels[srs_idx], srs_idx, crossfit=True, seed=None)
```

The one compiled `g` receives both role-tagged leaf and merge examples and is
reused at every call in `reduce_g`. Generic `family="llm"` executes fixed
pure-LLM C-Trees and direct scoring without optimizing `g`.

## Examples & Tutorials

For a progressive, zero-setup walkthrough of structure-aware chunking, pure-LLM
C-Trees, Audit 1 call auditing, Audit 2 design-based inference, and shared
multi-dimension trees, run the tutorial suite in `examples/tutorials/` (each
script finishes in under 3 seconds offline and accepts `--api-base` for live
vLLM / SGLang serving):

```bash
uv run python examples/tutorials/01_chunking_and_ctrees.py
uv run python examples/tutorials/02_pure_llm_ctree_and_diagnostics.py
uv run python examples/tutorials/03_call_auditing_and_ucls.py
uv run python examples/tutorials/04_design_based_inference_dsl.py
uv run python examples/tutorials/05_multi_dimension_amortized_filing.py
```

See [`docs/tutorials.md`](docs/tutorials.md) for walkthroughs and expected
outputs.

For method-level adapter fixtures, start with the LLM families. `family="llm"`
can call an OpenAI-compatible endpoint directly from `api_base`, or accept an
injected `predict_fn`. `family="dspy"` is the optimizer-backed prompt-program
route for one joint vector ``f`` and one shared ``g``. These local examples exercise the
backend adapter shapes and the preference/optimizer views used by those routes:

```bash
uv run python examples/methods/run_llm_backends.py \
  --output-dir outputs/llm_backends_example
```

```bash
uv run python examples/methods/run_preference_optimizer_views.py \
  --output-dir outputs/preference_optimizer_views_example
```

The package's Semantic-Forest example is organized as two isomorphic family
grids. DSPy and FNO each run the same nine cells:
`K={1,3,57} x {full_doc_direct,ctree_base_summary,ctree_recursive}`
(18 cells total). Learned DSPy execution is the default and requires a JSON or
TOML backend config containing ``optimizer`` and ``lm_config`` (or injected
program adapters for programmatic calls):

Recursive learned source cells default to `--max-iterations 3`, the alternating
`f -> g -> f` sequence. Aligned singleton views execute iteration zero: they
perform no training updates but still execute their declared `g`. The learned DSPy grid
also defaults `f_record_source="generated_when_available"`: the first `f`
pass may use reference states because no learned `g` exists yet, while the
final `f` pass consumes states produced by the current shared `g`. Set
`f_record_source="gold_state"` explicitly in the DSPy backend config for the
reference-state ablation.

```bash
uv run python examples/methods/run_manifesto_semantic_forest_grid.py \
  --family both \
  --dspy-execution learned \
  --dspy-config path/to/dspy_backend.toml \
  --output-dir outputs/manifesto_semantic_forest_grid
```

For a fully local interface smoke, request the deterministic fixture explicitly:

```bash
uv run python examples/methods/run_manifesto_semantic_forest_grid.py \
  --family both \
  --dspy-execution offline_fixture \
  --output-dir outputs/manifesto_semantic_forest_grid_offline
```

Only ``offline_fixture`` substitutes the deterministic oracle program and fixed
analytic ``g``; it runs no DSPy optimizer and must never be reported as the
learned DSPy grid. Both modes use synthetic records, so neither command alone
is publication or Polmeth evidence.

A recursive binary C-Tree has `L >= 1` leaves and exactly `M = L - 1` merge
applications. Identity `g` is restricted to the direct no-composition path;
a binary fold requires an explicit fixed or learned state operator. Model
family and target width remain independent axes. A single document-sized leaf
is already a valid C-Tree and has no merges. The package distinguishes three
derived execution paths:

- `full_doc_direct`: `f(reduce_g(T))` on one leaf with the package-owned
  identity equation `g(X)=X`;
- `ctree_base_summary`: `f(reduce_g(T)) = f(g(X))`, with one call to a
  nonidentity `g` and no internal call; and
- `ctree_recursive`: `f(reduce_g(T))` on `L >= 2` leaves, where the same `g`
  is called at leaves and internal nodes.

There is only one `g` artifact and one set of learned parameters. Formally,
`reduce_g(Leaf(b)) = g(b)` and
`reduce_g(Node(T_L,T_R)) = g(reduce_g(T_L) concat reduce_g(T_R))`.
`reduce_g` is this induced fold, not another operator, learner, artifact, or
optimization stage.

Thus `full_doc` names full-span singleton geometry, not `g_mode`, and `ctree`
is the umbrella grammar rather than shorthand for `L >= 2`. A comparison grid
may use `ctree` as a short label for its deliberately multi-leaf arm, but that
is a cell definition rather than the definition of a C-Tree. In the packaged
Semantic-Forest grid, `ctree_recursive` fits one `(f, g)` pair for each
family/target width and `ctree_base_summary` evaluates those exact artifacts
at zero iterations. `full_doc_direct` also executes at zero iterations with
the exact source `f` and the package's canonical identity `g`. It is a
different `g` policy over the same fitted `f`, not an independently fitted
model. `treepo.align_model_artifacts(...)`, or the `artifact_source=` argument
to `treepo.fit(...)`, constructs these evaluation-only views and validates
exact artifact reuse in the emitted `model_artifact_contract`.

A fixed nonidentity operator must be declared `g_mode="fixed"`; a trainable
operator is called learned only when `g_contract.learned_this_run` is true, or
learned-reused when a verified initial artifact is evaluated without an update.
On a summarized singleton, an update changes the same shared `g` using
leaf-call support only; it supplies no internal-call or C3 evidence for
composition.
`train_g_call_count` records attempted calls separately from `g_update_count`;
downstream families can return `treepo.methods.GTrainOutcome` when artifact
equality cannot disclose whether an update actually occurred.

The provider-neutral language families have distinct semantics. `family="llm"`
executes direct scoring and fixed pure-LLM C-Tree operators
(`prompted_ctree_g`, `exact_additive_merge_g`, `chunk_and_average_no_merge`)
but does not optimize `g`. `family="dspy"` is optimizer-backed: it learns
vector `f` (or holds `f_mode="frozen"`) and, when `g_mode="learned"` reaches a
g-step, compiles one shared `g` over the available leaf/merge call domains. The
result calls it learned only when the realized contract reports an update.
`offline_fixture` is a fixed analytic control and is never learned-g evidence.

`K={1,3,57}` all use the same `treepo.fit(...)` API, exact named target-vector
contract, and mean document-level sum-L1 metric; `K=1` is not a scalar-only
execution branch.
The FNO/neural-operator families train root, node-readout, and vector-state
rows with that same unnormalized `sum_l1` reduction by default. Set
`backend_config["training_loss"]="coordinate_mean_mse"` only to reproduce the
legacy coordinate-mean MSE surrogate.

For numeric fixtures, start with the Markov benchmark:

```bash
uv run treepo-bench run markov \
  --config examples/bench/markov.yaml \
  --json-out outputs/markov.json \
  --csv-out outputs/markov.csv
```

More source-tree examples cover Manifesto/RILE, HyperLogLog sketches,
local-law certificates, visualization, and neural operators (`fno`, `tfno`,
`uno`, `conv1d`). See [`examples/`](examples/).

## Package Map

- Methods, inference, and objectives: `treepo.fit(...)`, `treepo.predict(...)`
  (with `FitResult.scores`), `treepo.align_model_artifacts(...)`,
  `treepo.methods` (8 built-in families: `oracle`, `learnable_constant`,
  `classical_sketch`, `sklearn_lda`, `neural_operator`, `fno`, `llm`, `dspy`),
  and `treepo.objective.ObjectiveSpec`.
- Structure-aware chunking & trees: `treepo.chunking` (`chunk_document`,
  `chunk_to_tree_record`, `chunk_batch_to_tree_records`), `TreeRecord`,
  `TreeNode`, `TaskState`, `treepo.tree.build_balanced_tree_record`,
  `treepo.tree.load_tree_records`, `treepo.tree.write_tree_records_jsonl`,
  `treepo.schedule`, and `treepo.bundles`.
- Call-level auditing & design-based inference: `treepo.audit` (Audit 1
  first-exit accounting, finite-sample UCLs, cross-tree disagreement lower
  bound, `sample_tree_call_audit`) and `treepo.dsl` (Audit 2 SRSWOR difference,
  cross-fit PPI++, disagreement-stratified estimation with optional per-stratum
  power tuning, DSL OLS with exact FWL fixed effects and cluster-robust SEs,
  gold sample-size calculator).
- Labels, preferences, and online annotation outputs: store them as
  `PreferenceDataset` records with candidate scores, ranks, propensities, and
  metadata.
- Local laws, evidence, and visualization: `treepo.local_law`,
  `treepo.sampling`, `treepo.evidence`, `treepo.certificate`, and `treepo.viz`.
- Trainer exports: `treepo.finetune` and `treepo.methods.preference` for
  supervised, DPO, reward-model, and GRPO views.
- New implementations: register a family with
  `treepo.methods.families.register_family(...)` or provide an LLM/DSPy
  callable through `backend_config`.

For details, see [`docs/tutorials.md`](docs/tutorials.md),
[`docs/architecture.md`](docs/architecture.md),
[`docs/chunking.md`](docs/chunking.md),
[`docs/audit_and_dsl.md`](docs/audit_and_dsl.md),
[`docs/tree_and_sampling.md`](docs/tree_and_sampling.md),
[`docs/preference_data.md`](docs/preference_data.md),
[`docs/semantic_forests.md`](docs/semantic_forests.md),
[`docs/full_document_llm_contract.md`](docs/full_document_llm_contract.md), and
[`examples/`](examples/).

License: see [`LICENSE`](LICENSE).
