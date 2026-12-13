# Tutorials & Worked Applications

`treepo` ships a progressive, runnable tutorial suite under
[`examples/tutorials/`](../examples/tutorials/). Every tutorial is self-contained,
heavily commented, runs out of the box in **under 3 seconds** with zero GPU or
API credentials, and writes structured JSON (and, where applicable, interactive
HTML) outputs.

LLM-backed tutorials (`02` and `05`) use a tiny localhost OpenAI-compatible mock
server (`examples/tutorials/_offline_mock.py`) by default and accept
`--api-base` / `--model` flags to switch seamlessly to a live vLLM, SGLang, or
hosted OpenAI-compatible `/v1` server without editing a line of code.

---

## Learning Path at a Glance

| # | Script | Modules Covered | Runtime (Offline) | When to Start Here |
|---|---|---|---:|---|
| 01 | `examples/tutorials/01_chunking_and_ctrees.py` | `treepo.chunking`, `treepo.viz` | ~0.1s | Partitioning long documents losslessly into balanced binary `2L - 1` C-Trees and visualizing them in HTML. |
| 02 | `examples/tutorials/02_pure_llm_ctree_and_diagnostics.py` | `treepo.fit`, `treepo.predict`, `treepo.methods.llm`, `treepo.audit` | ~0.9s | Running pure-LLM C-Trees with `RolePromptPolicy`, lossless `no_mention_sentinel` bypasses, `META_REFUSAL_RE` recovery, fail-closed overflow protection, and label-free Corollary 1 leaf-size diagnostics. |
| 03 | `examples/tutorials/03_call_auditing_and_ucls.py` | `treepo.audit` | ~0.1s | Auditing internal C1/C3 calls (Audit 1): first-exit accounting, Horvitz--Thompson call totals, Proposition 1 uncovered-call bias, and finite-sample 95% UCLs (29 vs. 379 vs. 1,916 vs. 2,621 cost boundary). |
| 04 | `examples/tutorials/04_design_based_inference_dsl.py` | `treepo.dsl` | ~0.1s | Design-based statistical inference from compressed corpora (Audit 2): DSL, cross-fit PPI++, disagreement-stratified estimation, Case B FWL fixed-effects + clustered OLS, and gold sample-size planning. |
| 05 | `examples/tutorials/05_multi_dimension_amortized_filing.py` | All of the above (`chunking`, `fit`, `predict`, `audit`, `dsl`, `viz`) | ~1.1s | Scoring many policy scales from ONE shared C-Tree (`root_target_partial=True`, `f_readout_mode="per_target_section"`) and running the full 5-step Paper 1 workflow end to end. |

Verify the entire tutorial suite in one command:

```bash
uv run pytest -q tests/test_tutorials_smoke.py
```

---

## Tutorial 01: Fast Structure-Aware Document Partitioning & Canonical C-Trees

**Script:** [`examples/tutorials/01_chunking_and_ctrees.py`](../examples/tutorials/01_chunking_and_ctrees.py)  
**Reference:** [`docs/chunking.md`](chunking.md), [`docs/visualization.md`](visualization.md)

```bash
uv run python examples/tutorials/01_chunking_and_ctrees.py \
  --output-dir outputs/tutorials/01_chunking_and_ctrees
```

What this tutorial demonstrates on a synthetic multi-chapter policy manifesto
containing Markdown headings, explicit page breaks, abbreviations (`U.S.`,
`Art. 4`, `Dr. Müller`), and multilingual UTF-8 accents:

1. **Four label-free algorithms side by side**: `balanced_dp` (Knuth--Plass DP),
   `greedy_hierarchy`, `structure_aligned`, and `lexical_cohesion`. Every
   algorithm satisfies exact char-for-char reconstruction
   `"".join(c.text for c in chunks) == doc`, while `balanced_dp` sharply reduces
   leaf-length CV and eliminates trailing orphan shards.
2. **Indivisible `atomic_spans`**: protects paragraph/quasi-sentence spans from
   interior cuts and records contiguous `atomic_span_range` tuples per leaf.
3. **Canonical `2L - 1` balanced binary `TreeRecord`**: assembled via
   `chunk_to_tree_record`, with rolled-up character spans and section headings.
4. **Interactive HTML export**: writes `policy_manifesto_ctree.html` via
   `treepo.viz.write_tree_visualization_html` (open directly in any browser with
   no server or external JavaScript).

---

## Tutorial 02: Pure-LLM Compression Trees, Anti-Abstention & Leaf-Size Diagnostics

**Script:** [`examples/tutorials/02_pure_llm_ctree_and_diagnostics.py`](../examples/tutorials/02_pure_llm_ctree_and_diagnostics.py)  
**Reference:** [`docs/llm_guide.md`](llm_guide.md), [`docs/audit_and_dsl.md`](audit_and_dsl.md)

Offline (built-in localhost mock server, < 1s):

```bash
uv run python examples/tutorials/02_pure_llm_ctree_and_diagnostics.py \
  --output-dir outputs/tutorials/02_pure_llm_ctree_and_diagnostics
```

Live vLLM / SGLang / OpenAI-compatible endpoint:

```bash
uv run python examples/tutorials/02_pure_llm_ctree_and_diagnostics.py \
  --api-base http://localhost:8000/v1 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --max-concurrency 16 \
  --output-dir outputs/tutorials/02_pure_llm_ctree_live
```

What this tutorial demonstrates:

1. **Role-explicit `RolePromptPolicy`**: frames `LEAF` excerpts and `MERGE`
   summaries distinctly while keeping a single shared `g` operator contract.
2. **Lossless `no_mention_sentinel="[NO_RELEVANT_MENTION]"` merge bypass**:
   procedural/boilerplate leaves bypass unnecessary merge calls with 0 LLM
   tokens (`llm_telemetry["bypass_calls"]`).
3. **Runtime `META_REFUSAL_RE` recovery**: offline mode injects a realistic
   meta-refusal on the first active merge so you observe
   `llm_telemetry["meta_refusal_retries"] == 1` recovering cleanly.
4. **Fail-closed `truncation_policy="skip_overflow"`**: oversized inputs return
   `NaN` with `overflow_count == 1` and zero silently truncated HTTP calls.
5. **Label-free Corollary 1 diagnostic**: transfers the frozen C-Tree across
   fine and coarse leaf partitions with `treepo.predict(...)` and computes
   `treepo.audit.cross_tree_disagreement_bound(..., doc_clusters=party_ids)`
   with paired party-cluster bootstrap CIs.

---

## Tutorial 03: Local-Law Call Auditing (Audit 1) & Finite-Sample UCLs

**Script:** [`examples/tutorials/03_call_auditing_and_ucls.py`](../examples/tutorials/03_call_auditing_and_ucls.py)  
**Reference:** [`docs/audit_and_dsl.md`](audit_and_dsl.md)

```bash
uv run python examples/tutorials/03_call_auditing_and_ucls.py \
  --output-dir outputs/tutorials/03_call_auditing_and_ucls
```

Core-light (`numpy` + Python stdlib only). Demonstrates:

1. **Pathwise first-exit accounting (`compute_first_exit_indicators`)**: contrasts
   clean trees, leaf C1 failures (making downstream merges ineligible), eligible
   merge C3 failures, and accidental repair after failure, asserting Theorem 2
   ($\mathbf{1}\{Z \not\sim_\varepsilon X\} \le \mathbf{1}\{F_T \ge 1\} \le F_T$)
   on every tree.
2. **Horvitz--Thompson call totals & Proposition 1 bias**: pairs
   `sample_tree_call_audit` with `ht_document_failure_total`, showing unbiased
   recovery under full-support call designs ($\rho_{\min} > 0$) versus exact
   negative bias (`prop1_bias = -1.0`) when top merges have $\rho = 0$.
3. **Practical Paper 1 audit cost boundary ($L = 64, K = 127, m = 10, \alpha = 0.05, x = 0$)**:
   prints a side-by-side table of `clopper_pearson_upper`, `detection_ucl`,
   `zero_failure_minimax_floor`, `wsr_betting_ucl`, `empirical_bernstein_ucl`,
   and `hoeffding_ucl`, reproducing the exact sample sizes to certify risk
   $< 0.10$: **29** (direct root) vs. **379** (detection UCL) vs. **1,916**
   (minimax floor on $[0, 64]$) vs. **2,621** (WSR betting UCL).

---

## Tutorial 04: Design-Based Statistical Inference from Compressed Documents (Audit 2)

**Script:** [`examples/tutorials/04_design_based_inference_dsl.py`](../examples/tutorials/04_design_based_inference_dsl.py)  
**Reference:** [`docs/audit_and_dsl.md`](audit_and_dsl.md)

```bash
uv run python examples/tutorials/04_design_based_inference_dsl.py \
  --output-dir outputs/tutorials/04_design_based_inference_dsl
```

Core-light (`numpy` + Python stdlib only). Simulates a 240-document,
12-country, 48-party comparative-politics corpus with systematic LLM compression
bias, heteroskedastic cross-tree disagreement, one noisy policy dimension
(decentralization), country fixed effects, and within-party clustering:

1. **Finite-population mean inference**: compares Naive plug-in (strongly
   biased) vs. Gold-only SRSWOR vs. Plain DSL (`difference_estimate_srswor`) vs.
   Cross-fit PPI++ (`power_tuned_ppi_srswor(..., crossfit=True)`) vs.
   Disagreement-Stratified DSL (`allocate_disagreement_strata` +
   `stratified_difference_estimate(..., power_tune=True)`) and SRSWOR subgroup
   contrasts (`subgroup_contrast_srswor`).
2. **Noisy-dimension protection**: shows plain DSL inflating variance on a weak
   proxy while cross-fit PPI++ shrinks $\widehat{\lambda} \in [0, 1]$ to nearly
   match gold-only precision (`0.1163` vs. `0.1133`, slashing plain DSL's
   `0.2197` SE nearly in half).
3. **Downstream Case B Country-FE Party-Clustered OLS**: runs
   `dsl_ols_regression(..., fe_groups=country_ids, clusters=party_ids)` with a
   group-stratified design (`allocate_group_stratified_sample`), correcting
   naive attenuation bias while reporting both finite-population and
   superpopulation cluster-robust sandwich SEs.
4. **Gold sample-size planning**: computes exact finite-population normal and
   $t$-calibrated gold budgets and label savings via `gold_sample_size`.

---

## Tutorial 05: Shared Multi-Dimension C-Trees & End-to-End Paper 1 Workflow

**Script:** [`examples/tutorials/05_multi_dimension_amortized_filing.py`](../examples/tutorials/05_multi_dimension_amortized_filing.py)  
**Reference:** [`docs/semantic_forests.md`](semantic_forests.md), [`docs/audit_and_dsl.md`](audit_and_dsl.md)

Offline (default, ~1s):

```bash
uv run python examples/tutorials/05_multi_dimension_amortized_filing.py \
  --output-dir outputs/tutorials/05_multi_dimension_amortized_filing
```

Live vLLM / SGLang / OpenAI-compatible endpoint:

```bash
uv run python examples/tutorials/05_multi_dimension_amortized_filing.py \
  --api-base http://localhost:8000/v1 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --max-concurrency 16 \
  --output-dir outputs/tutorials/05_multi_dimension_live
```

Connects all five stages of the Paper 1 measurement pipeline in one script:

1. **`chunk_batch_to_tree_records`**: partitions 16 multi-chapter policy filings
   at fine and coarse leaf sizes with partial gold target vectors.
2. **Shared 4-dimension C-Tree (`treepo.fit`)**: runs ONE shared tree per
   document across 4 dimensions (`economic`, `environment`, `eu_integration`,
   `decentralization`) with `root_target_partial=True` and
   `f_readout_mode="per_target_section"`, cutting LLM calls by **65.6%**
   relative to 4 separate trees while persisting complete `tree_traces/` and
   `audit_records/` (including every root merge).
3. **Cross-tree transfer (`treepo.predict`)**: scores both leaf granularities
   and reports Corollary 1 disagreement bounds across all 4 dimensions.
4. **Audit 1 (`sample_tree_call_audit` + `detection_ucl`)**: draws a
   logged-propensity call audit sample covering leaves and merges up to the root.
5. **Audit 2 (`allocate_disagreement_strata` + `stratified_difference_estimate`)**:
   debiases corpus mean inference with per-stratum power tuning and writes an
   interactive HTML view (`shared_multidim_ctree.html`).
