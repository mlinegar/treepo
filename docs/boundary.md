# Boundary

`treepo` is the Python package for C-TreePO.

## Included

- Base install: slim core requiring only `numpy>=1.24` (plus `tomli>=1.2` on
  Python `< 3.11`). Heavy ML, serving, and dataset stacks live behind optional
  extras and load lazily at first use.
- Public modules: `treepo` (`fit`, `predict`, `align_model_artifacts`,
  `chunk_document`, `chunk_to_tree_record`), `treepo.methods`,
  `treepo.local_law`, `treepo.audit`, `treepo.dsl`, `treepo.chunking`,
  `treepo._math_stats`, `treepo.state`, `treepo.tree`, `treepo.schedule`,
  `treepo.bundles`, `treepo.statistic`, `treepo.forest`, `treepo.objective`,
  `treepo.sampling`, `treepo.evidence`, `treepo.certificate`,
  `treepo.identification`, `treepo.artifacts`, `treepo.finetune`,
  `treepo.viz`, `treepo.bench`, `treepo.llm`, `treepo.training`,
  `treepo.distilled`, `treepo.release`, and small task fixtures.
- Generic f/g supervision, structure-aware lossless document chunking,
  JSONable task states, minimal labeled tree records, canonical balanced binary
  tree schedules, unit-level preference datasets, local-law row arithmetic,
  call-level first-exit auditing, design-based DSL / PPI++ finite-population
  inference, standalone HTML tree visualization, and projection exports for
  downstream DPO, reward-model, or GRPO trainers.
- Source examples: `examples/bench` and `examples/methods`.

## Extras

Defined in `pyproject.toml`:

- `torch`: `torch>=2.0.0` and `neuraloperator>=2.0.0` for the built-in
  `neural_operator` and `fno` families plus `treepo.training`.
- `lda`: `scikit-learn>=1.4` and `scipy>=1.10` for the built-in `sklearn_lda`
  family.
- `hf`: `datasets>=2.14.0` for Hugging Face `DatasetDict` preference exports.
- `bench`: `pyyaml>=6.0` for YAML benchmark config IO.
- `sketches`: `datasketches>=5.2.0` for datasketches-backed sketch adapters.
- `llm`: `requests>=2.31.0` for the OpenAI-compatible client layer
  (`OpenAICompatibleChatClient`, `OpenAICompatibleEmbeddingClient`). Direct
  local runtimes such as Transformers remain caller-owned and enter through
  `predict_fn`.
- `dspy`: `dspy>=3.0.4,<4` for optimizer-backed prompt-program compilation.
- `all`: all optional package stacks above.

`uv sync --no-dev` installs the slim base package. `uv sync` installs
contributor dependencies too. Use `uv sync --extra NAME` to install optional
stacks locally.

## Extensions

Trainer applications, manifesto-training campaigns, deployment, and large
simulation code register with the public `treepo` contracts from their own
packages. The prompted-LLM family (`family="llm"`) executes direct scoring and
fixed pure-LLM C-Trees (`prompted_ctree_g`, `exact_additive_merge_g`,
`chunk_and_average_no_merge`) without optimizing `g`; DSPy (`family="dspy"`) is
the provider-neutral optimizer-backed joint-`f`/shared-`g` family (including
`f_mode="frozen"` and `local_law_weight > 0`). OpenAI-compatible endpoints use
`api_base` / `api_bases`, while downstream code supplies direct local programs
or callables. Preference data export is included; policy optimization engines
consume those records downstream.

Additional family runtimes register with
`treepo.methods.families.register_family(...)`. Markov has a built-in
changepoint fixture/oracle task benchmark. LDA and Manifesto/RILE have small
native fixtures for method examples; full-scale workflows register from
downstream packages.

## Checks

Run:

```bash
uv lock --check
uv run treepo-bench check release --json
uv run pytest -q
uv run python -m treepo.release
uv build --wheel --sdist --out-dir /tmp/treepo_release_artifacts
```
