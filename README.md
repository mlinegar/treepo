# treepo

**Auditable tree summarization for long documents.** `treepo` is the Python
package behind **C-TreePO** (Compression-Tree Preference Optimization), from
the paper *What Makes a Good Summary? Learning Sufficient Representations at
Scale* (Mitchell Linegar; [paper](https://mlinegar.github.io/research.html)).

## The idea

Some judgments depend on evidence spread across a document too long for one
model call. A party manifesto's left-right position is one example. C-TreePO
splits the document into leaves, summarizes each leaf, merges summaries
pairwise up a binary tree, and judges the root. A summary is *good* when it is
sufficient: the judge gives the same answer from the summary as from the text
it replaces. The paper reduces this to three local laws, each of which can be
checked at a single node:

| Law | Checked at | Holds when | Name in `treepo` |
|---|---|---|---|
| C1 leaf sufficiency | each leaf | judging the leaf's summary gives the same answer as judging the leaf | `leaf_preservation` |
| C2 idempotence | each summary | summarizing a summary again does not change its judgment | `on_range_idempotence` |
| C3 merge consistency | each merge | judging the merged summary gives the same answer as judging its two children | `merge_preservation` |

Because each law is local, you can audit the pipeline without labeling every
node. A trusted judge (a person or a stronger model) labels a random sample of
nodes with known inclusion probabilities. Design-based supervised learning
then combines a cheap proxy check on every node with those sampled labels to
give unbiased estimates of each law's violation rate across the whole tree.
The paper shows how guarantees on the local laws carry up to the root, and
gives design-based confidence envelopes for the realized tree.

`treepo` provides:

- **One learning & inference entry point.** `treepo.fit(...)` and
  `treepo.predict(...)` train and evaluate a summarizer `g` and a judge `f`
  across exact oracles, classical sketches, neural operators, prompted LLMs
  (including zero-DSPy quantile-stratified C-Tree summary calibration), and
  DSPy programs.
- **Structure-aware lossless chunking.** `treepo.chunking` partitions long
  texts along structural boundaries via banded Knuth--Plass dynamic programming
  (`balanced_dp`) with optional `atomic_spans` and single-pass Rust tokenizer
  offsets.
- **Call-level & document-level audits.** `treepo.audit` (pathwise first-exit
  risk accounting, Horvitz--Thompson call totals, finite-sample UCLs, and
  cross-tree disagreement bounds), `treepo.dsl` (SRSWOR difference, LTFO
  cross-fitted PPI++, post-stratified domain contrasts, disagreement-stratified
  allocation, and FWL fixed-effects moment-equation OLS/IV), and
  `treepo.local_law` / `treepo.sampling`.
- **Data contracts & tree visualization.** `TreeRecord`, `TaskState`, and
  `PreferenceDataset` export to SFT, DPO, reward-model, and GRPO trainer
  formats, and `treepo.viz` renders self-contained interactive HTML trees.

## Install

You need Python 3.10 or later. The core package depends only on numpy. The
project uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mlinegar/treepo
cd treepo
uv run --no-dev python examples/quickstart.py   # core install into .venv, then run the quickstart
```

`uv sync` installs the full development environment, which includes every
extra and pytest. To depend on `treepo` from another uv project:

```bash
uv add "treepo @ git+https://github.com/mlinegar/treepo"
uv add "treepo[llm] @ git+https://github.com/mlinegar/treepo"   # with an extra
```

| Extra | Adds |
|---|---|
| `llm` | HTTP client for OpenAI-compatible `/v1` servers (`api_base`, multi-port `api_bases`) |
| `tokenizers` | Hugging Face Rust `tokenizers` for fast exact token-offset chunking (`TokenOffsetIndex`) |
| `dspy` | optimizer-backed DSPy prompt compilation (`family="dspy"`) |
| `torch` | neural-operator families (`neural_operator`, `fno`) |
| `lda` | scikit-learn LDA baseline (`sklearn_lda`) used by the LDA examples |
| `sketches` | DataSketches backends for `classical_sketch` |
| `hf` | Hugging Face `datasets` export of preference data |
| `bench` | YAML configs for the `treepo-bench` CLI |
| `all` | everything above |

If an extra is missing, `treepo` raises an error that names it the first time
the extra is needed.

## Quickstart: audit a lossy summarizer

This example runs offline in about a second. It needs no model, API key, or
GPU. Each toy document has eight leaves of eight words. The judge scores net
sentiment, and the summarizer keeps at most four sentiment words. A cheap
proxy check flags every node where the summarizer had to drop words. Trusted
labels go to a random 20% of the node checks.

```python
import random

from treepo.local_law import LocalLawAuditRow, audit_local_laws
from treepo.sampling import apply_node_audit, sample_node_audit
from treepo.schedule import fold_with_trace, merge_children

SENTIMENT = {"good": 1, "great": 1, "win": 1, "bad": -1, "poor": -1, "loss": -1}
BUDGET = 4  # the summarizer keeps at most this many sentiment words


def judge(text):  # f*: the trusted judge (here: net sentiment)
    return sum(SENTIMENT.get(word, 0) for word in text.split())


def summarize(text):  # g: keep sentiment words, up to the budget
    return " ".join([w for w in text.split() if w in SENTIMENT][:BUDGET])


def merge(left, right):  # pairwise merge: re-summarize the two child summaries
    return summarize(left + " " + right)


def proxy(text):  # cheap check: 1.0 if g had to drop anything
    return float(sum(w in SENTIMENT for w in text.split()) > BUDGET)


rng = random.Random(0)
vocab = list(SENTIMENT) + "the a report said vote party plan today".split()
docs = [[" ".join(rng.choices(vocab, k=8)) for _ in range(8)] for _ in range(100)]

rows = []
for d, leaves in enumerate(docs):
    nodes = fold_with_trace([summarize(t) for t in leaves], merge)  # 8 leaves, 7 merges
    children = merge_children(len(leaves))
    for i, summary in enumerate(nodes):
        if i < len(leaves):  # C1: compare with the raw leaf text
            law, source = "c1", leaves[i]
        else:  # C3: compare with the two child summaries
            law, source = "c3", " ".join(nodes[c] for c in children[i])
        rows.append(LocalLawAuditRow(
            row_id=f"{d}:{i}:{law}", law_kind=law, proxy_loss=proxy(source),
            oracle_loss=float(judge(summary) != judge(source)), observed=True))
        rows.append(LocalLawAuditRow(  # C2 on every node
            row_id=f"{d}:{i}:c2", law_kind="c2", proxy_loss=0.0,
            oracle_loss=float(judge(summarize(summary)) != judge(summary)), observed=True))

truth = audit_local_laws(rows)  # toy only: every check has a trusted label
design = sample_node_audit(len(rows), policy="fraction", fraction=0.2, seed=0)
audit = audit_local_laws(apply_node_audit(rows, design))  # trusted labels on 20%

print(f"{'law':22} {'true':>6} {'proxy':>6} {'audit':>6}  labeled")
for law, result in audit["by_law_kind"].items():
    stats = result["local_law_objective"]
    true_rate = truth["by_law_kind"][law]["local_law_objective"]["objective"]
    proxy_rate = sum(r.proxy_loss for r in rows if r.law_kind == law) / stats["row_count"]
    print(f"{law:22} {true_rate:6.3f} {proxy_rate:6.3f} {stats['objective']:6.3f}  "
          f"{stats['observed_count']}/{stats['row_count']}")
```

```text
law                      true  proxy  audit  labeled
leaf_preservation       0.190  0.205  0.193  162/800
merge_preservation      0.671  0.929  0.671  132/700
on_range_idempotence    0.000  0.000  0.000  306/1500
```

The columns are:

- `true`: the violation rate computed from a trusted label on every check.
  Only a toy example can afford this.
- `proxy`: the rate from the cheap check alone.
- `audit`: `treepo`'s design-based estimate, which uses trusted labels on the
  20% sample.

The audit shows where this summarizer breaks. Leaf summaries are usually
sufficient, and summarizing a summary again changes nothing. But two-thirds of
merges change the sentiment score, because the four-word budget binds more
often as summaries move up the tree. The proxy alone overstates merge failures
(0.93), because dropping words does not always change the net score. The
sampled labels correct that bias.

The same code is in [`examples/quickstart.py`](examples/quickstart.py). In a
real pipeline, `summarize` and `merge` are LLM calls, `judge` is the scoring
model or a human, and the audit rows have the same shape.

## Fitting `f` and `g` with `treepo.fit`

Every family uses the same call shape. The example below runs with the core
install. It uses the exact oracle on synthetic Markov-changepoint documents as
a reference point:

```python
import treepo
from treepo.methods.fixtures import make_markov_changepoint_trees

trees = make_markov_changepoint_trees(n_trees=8, seed=0)  # synthetic docs with exact labels
result = treepo.fit({
    "family": "oracle",
    "eval_data": trees,
    "backend_config": {"oracle_name": "markov_changepoint_count"},
})
print(result.status, result.metrics["test_internal_f_mae"])  # success 0.0
print(result.summary["statistic_local_law"]["row_count"])     # 88 local-law checks
```

`fit` writes `results.json`, `evidence.json`, and prediction rows under
`outputs/treepo_fit`. Set `backend_config["output_dir"]` to write them
somewhere else. `result.artifacts` lists the files. To learn or execute `g` and
`f` on other backends, change the family:

| `family` | What it fits | Needs |
|---|---|---|
| `oracle` | exact reference statistics (`markov_changepoint_count`, `hll_exact`) | core |
| `learnable_constant` | one-parameter inverse-probability-weighted baseline | core |
| `classical_sketch` | HyperLogLog and other sketches as composable statistics | `sketches` |
| `neural_operator`, `fno` | learned leaf encoder, merge, and readout (FNO, TFNO, UNO, Conv1D) | `torch` |
| `sklearn_lda` | scikit-learn LDA baseline on topic-proportion trees | `lda` |
| `llm` | prompted direct or fixed pure-LLM C-Tree execution (with optional `f_mode="trained"` quantile C-Tree summary exemplars) | core (`llm` for `api_base`) |
| `dspy` | optimizer-backed DSPy joint `f` and shared `g` compilation | `dspy` (or injected callable) |

For example, this command trains an FNO summarizer and judge on the Markov
fixture, with root and leaf supervision:

```bash
uv run python examples/methods/run_fno_markov.py --output-dir outputs/fno_markov
```

Downstream packages can add families with
`treepo.methods.families.register_family(name, factory)`.

## Pure-LLM C-Trees, Cross-Tree Audits, and Design-Based Inference

`family="llm"` points at any OpenAI-compatible `/v1` server (vLLM, SGLang, or a
hosted API) via `api_base` / `api_bases`, or accepts any Python callable as
`predict_fn`. Beyond direct scoring (`g_mode="identity"`), `family="llm"` runs
full role-explicit pure-LLM C-Trees (`g_mode="fixed"` with
`prompted_ctree_g_artifact`, `exact_additive_merge_g_artifact`, or
`chunk_and_average_no_merge_g_artifact` from `treepo.llm`), with lossless
`no_mention_sentinel` merge bypass, runtime `META_REFUSAL_RE` retries, explicit
`truncation_policy`, and optional zero-DSPy quantile-stratified C-Tree summary
exemplar calibration (`f_mode="trained"`):

```python
import numpy as np
import treepo
from treepo.audit import cross_tree_disagreement_bound, sample_tree_call_audit
from treepo.chunking import chunk_batch_to_tree_records
from treepo.dsl import allocate_disagreement_strata, stratified_difference_estimate
from treepo.llm import prompted_ctree_g_artifact

# 1. Partition documents losslessly (Knuth-Plass balanced DP) and freeze pure-LLM C-Tree
corpus_8k = chunk_batch_to_tree_records(doc_ids, docs, target_size=8000, max_size=8000)
g_art = prompted_ctree_g_artifact(no_mention_sentinel="[NO_RELEVANT_MENTION]")
fit_res = treepo.fit({
    "family": "llm",
    "g_mode": "fixed",
    "f_mode": "frozen",  # or f_mode="trained" for k=6 quantile C-Tree summary exemplars
    "train_data": corpus_8k[:4],
    "eval_data": corpus_8k[:4],
    "initial_artifacts": {"g": g_art},
    "backend_config": {
        "model": "nvidia/Gemma-4-31B-IT-NVFP4",
        "api_base": "http://localhost:8000/v1",
        "max_completion_tokens": 768,
        "max_concurrency": 32,
        "truncation_policy": "error",
    },
    "axis": {"max_iterations": 0, "representation": "ctree_recursive"},
})

# 2. Label-free diagnostic: score frozen C-Tree across two leaf sizes
ax = {"representation": "ctree_recursive"}
corpus_4k = chunk_batch_to_tree_records(doc_ids, docs, target_size=4000, max_size=4000)
corpus_16k = chunk_batch_to_tree_records(doc_ids, docs, target_size=16000, max_size=16000)
preds_4k, preds_16k = treepo.predict(corpus_4k, fit_res, axis=ax), treepo.predict(corpus_16k, fit_res, axis=ax)
disagree = np.abs(preds_4k.scores - preds_16k.scores)
lb = cross_tree_disagreement_bound(preds_4k.scores, preds_16k.scores, eps=0.5)

# 3. Audit 1 (calls) & Audit 2 (disagreement-stratified power-tuned PPI++)
call_audit = sample_tree_call_audit(preds_4k, n_calls=10, seed=0)
strata = allocate_disagreement_strata(disagree, n_total=50, n_strata=2, pi_min=0.05)
s_idx = strata.sample_indices(np.random.default_rng(0))
res = stratified_difference_estimate(
    preds_4k.scores, strata.strata_all, gold_y[s_idx], s_idx, power_tune=True, crossfit=True
)
```

[`examples/methods/run_llm_backends.py`](examples/methods/run_llm_backends.py)
runs the OpenAI-compatible, Transformers-style, and DSPy-style backends
against local mock servers without a GPU, and
[`examples/methods/run_manifesto_end_to_end.py`](examples/methods/run_manifesto_end_to_end.py)
walks through sampled CMP-coded quasi-sentences, `treepo.fit(...)`,
`evidence.json`, and DPO/reward-model/GRPO exports offline.

## Tutorials and examples

For a progressive, zero-setup walkthrough (each finishing in under 3 seconds
offline and accepting `--api-base` for live vLLM / SGLang servers), run
`examples/tutorials/`:

```bash
uv run python examples/tutorials/01_chunking_and_ctrees.py
uv run python examples/tutorials/02_pure_llm_ctree_and_diagnostics.py
uv run python examples/tutorials/03_call_auditing_and_ucls.py
uv run python examples/tutorials/04_design_based_inference_dsl.py
uv run python examples/tutorials/05_multi_dimension_amortized_filing.py
```

| Command | Shows | Needs |
|---|---|---|
| `uv run --no-dev python examples/quickstart.py` | offline C1/C2/C3 node audit on a budget-limited toy summarizer | core |
| `uv run python examples/methods/run_local_law_certificate.py --output-dir outputs/cert` | sampled C1/C2/C3 rows, an audit summary, `evidence.json`, and a certificate ledger | core |
| `uv run python examples/methods/run_tree_visualization.py` | five standalone HTML tree views in `outputs/tree_visualization/` | `torch` |
| `uv run python examples/methods/run_finetune_views.py --output-dir outputs/finetune` | one `PreferenceDataset` exported as embedding, SFT, DPO, reward, and GRPO rows | core |
| `uv run treepo-bench run markov --config examples/bench/markov.yaml --json-out outputs/markov.json --csv-out outputs/markov.csv` | the benchmark CLI | `bench` |

[`docs/tutorials.md`](docs/tutorials.md) and [`examples/README.md`](examples/README.md)
document the full set, including HyperLogLog sketches, LDA, and Semantic-Forest
grids.

## Package map

| Module | Contents |
|---|---|
| `treepo.fit`, `treepo.predict` | unified learning and zero-update frozen inference entry points (`src/treepo/learning.py`, `treepo.methods`) |
| `treepo.chunking` | lossless structure-aware partitioning (`balanced_dp`, `atomic_spans`, `TokenOffsetIndex`, `chunk_batch_to_tree_records`) |
| `treepo.llm` | OpenAI-compatible chat/embedding clients, `RolePromptPolicy`, and pure-LLM C-Tree `g`-artifact builders |
| `treepo.audit` | Audit 1 first-exit accounting, Horvitz--Thompson call totals, finite-sample UCLs, and `cross_tree_disagreement_bound` |
| `treepo.dsl` | Audit 2 SRSWOR difference, LTFO PPI++, `post_stratified_subgroup_contrast`, disagreement stratification, and FWL moment-equation OLS/IV |
| `treepo.local_law`, `treepo.sampling` | C1/C2/C3 audit rows, node-audit designs, and corrected local-law objectives |
| `treepo.schedule`, `treepo.tree`, `treepo.state` | canonical pairwise merge schedule, `TreeRecord`, `TreeNode`, `TaskState` |
| `treepo.methods.preference`, `treepo.finetune` | `PreferenceDataset` and SFT/DPO/reward/GRPO trainer exports |
| `treepo.evidence`, `treepo.certificate`, `treepo.viz` | run evidence, two-channel error-certificate ledgers, and interactive HTML tree visualization |

For more detail, see [`docs/tutorials.md`](docs/tutorials.md),
[`docs/architecture.md`](docs/architecture.md),
[`docs/chunking.md`](docs/chunking.md),
[`docs/audit_and_dsl.md`](docs/audit_and_dsl.md),
[`docs/tree_and_sampling.md`](docs/tree_and_sampling.md),
[`docs/preference_data.md`](docs/preference_data.md),
[`docs/semantic_forests.md`](docs/semantic_forests.md), and
[`docs/evidence.md`](docs/evidence.md).

## Development

```bash
uv sync                                   # dev environment with every extra
uv run pytest -q                          # three tests skip unless local datasets are configured
uv run treepo-bench check release --json  # packaging and docs hygiene gates
```

## Paper and author

- Paper: Mitchell Linegar, *What Makes a Good Summary? Learning Sufficient
  Representations at Scale*. Available at
  [mlinegar.github.io/research.html](https://mlinegar.github.io/research.html).
- Author: Mitchell Linegar, <https://mlinegar.github.io>

License: MIT. See [`LICENSE`](LICENSE).
