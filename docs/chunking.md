# Document Chunking and Leaf Partitioning (`treepo.chunking`)

`treepo.chunking` provides deterministic, label-free, structure-aware document
partitioning and canonical balanced binary `TreeRecord` construction for
C-Trees.

It is a **core-light** module importing only the Python standard library and
NumPy at top level (`treepo` base install). Optional tokenizer acceleration
(Hugging Face fast Rust `tokenizers` / `PreTrainedTokenizerFast` and
`tiktoken`) is duck-typed directly on caller-provided tokenizer objects with
single-pass offset indexing and zero inner-loop tokenization.

## Public API

Top-level lazy exports on `treepo`:

- `treepo.chunking` (module)
- `treepo.chunk_document`
- `treepo.chunk_to_tree_record`

Full exports in `treepo.chunking`:

| Symbol | Purpose |
|---|---|
| `ChunkingConfig` | Frozen configuration dataclass for algorithm, target/min/max sizes, unit, overlap, headings, and weights. |
| `TextChunk` | Frozen partitioned span carrying `text`, `start_char`, `end_char`, `chunk_index`, `char_len`, `size`, `unit`, `token_count`, `boundary_level`, `section_heading`, `atomic_span_range`, and `metadata`. |
| `BoundaryLevel` | `IntEnum` structural priority hierarchy (11 tiers from `CHAPTER = 0` down to `HARD = 8`, `ATOMIC = 9`, `EOF = 10`). |
| `StructuralIndex` | Tier-1 coarse boundary and heading index returned by `index_structural_boundaries(text)`. |
| `TokenOffsetIndex` | Single-pass sorted token start/end char-offset index with vectorized `prefix_counts(char_positions)` via `np.searchsorted`. |
| `VALID_ALGORITHMS` | `{"balanced_dp", "greedy_hierarchy", "structure_aligned", "lexical_cohesion"}`. |
| `VALID_UNITS` | `{"chars", "approx_tokens", "tokens"}`. |
| `chunk_document(...)` | Partition one string into `list[TextChunk]`. |
| `chunk_documents_batch(...)` | Partition a sequence of strings; in `unit="tokens"` mode exploits Rust Rayon `encode_batch` when supported by the tokenizer. |
| `chunk_to_tree_record(...)` | Partition one document and assemble a canonical balanced binary `TreeRecord` with `2L - 1` nodes. |
| `chunk_batch_to_tree_records(...)` | Batch-partition documents into canonical balanced binary `TreeRecord` objects (using `encode_batch` in token mode). |
| `build_token_offset_index(...)` / `build_token_offset_indices_batch(...)` | Precompute reusable `TokenOffsetIndex` instances for single or batched documents. |
| `index_structural_boundaries(text)` | Extract headings and Tier-1 structural split boundaries without running partitioning. |

## Algorithms

All four algorithms are deterministic and **label-free**: partitioning never
consults gold labels, downstream predictions, or model readouts.

| Algorithm (`algorithm=`) | Behavior | When to use |
|---|---|---|
| `"balanced_dp"` *(default)* | Knuth--Plass dynamic programming minimizing quadratic size deviation from `target_size` plus non-negative `BoundaryLevel` split penalties across the full document. | Default for C-Tree leaf ladders: eliminates jagged trailing shards while strongly preferring chapter/section/paragraph/sentence boundaries. |
| `"greedy_hierarchy"` | Fast single-pass greedy cut selecting the highest-priority structural boundary within `[min_size, max_size]`. | Lowest CPU latency when global chunk-length balance is not needed. |
| `"structure_aligned"` | Keeps heading-delimited sections intact up to `max_size`, recursively splitting oversized sections and optionally merging undersized adjacent sections (`merge_small_sections=True`). | Structured reports, manifestos, or legal/policy documents with clear section headers. |
| `"lexical_cohesion"` | Augments boundary costs with local hashed-n-gram cosine similarity (`cohesion_weight`, `cohesion_buckets`, `cohesion_window`) so cuts prefer topic shifts. | Long flat prose lacking explicit section headings. |

### `BoundaryLevel` Priority Hierarchy

Candidate split offsets are ranked from cleanest to hardest fallback:

```text
CHAPTER (0) < SECTION (1) < PAGE (2) < PARAGRAPH (3) < LINE (4)
  < SENTENCE (5) < CLAUSE (6) < WORD (7) < HARD (8)
```

`ATOMIC (9)` marks caller-supplied indivisible spans (`atomic_spans`), and
`EOF (10)` marks the end of the document. All DP boundary penalties are
non-negative (`>= 0.0`), so `balanced_dp` never creates gratuitous tiny chunks.

## Lossless Reconstruction Invariant (`overlap == 0`)

Whenever `overlap == 0` (the default), every algorithm satisfies exact
character-for-character reconstruction:

```python
chunks = treepo.chunk_document(text, target_size=8000)
assert "".join(c.text for c in chunks) == text
```

This invariant holds across ASCII, multilingual UTF-8 (CJK, Cyrillic, Arabic,
accented European scripts), CRLF line endings, leading/trailing whitespace,
empty strings, and unbreakable blobs (via `hard_split_fallback=True`).

When `overlap > 0`, chunks extend backward by up to `overlap` units and record
`core_start_char`, `core_end_char`, and `overlap_units` in `chunk.metadata` so
the non-overlapping core partition remains recoverable.

## Units and Single-Pass Token Indexing

`ChunkingConfig.unit` supports three size metrics:

- `"chars"` *(default)*: exact Python character lengths (`target_size=8000`,
  default `max_size = round(1.25 * target_size)`, `min_size = round(0.25 * target_size)`).
- `"approx_tokens"`: fast pure-Python/NumPy token count approximation with zero
  tokenizer dependencies.
- `"tokens"`: exact token counts using a caller-supplied `tokenizer` or
  precomputed `token_index` (`TokenOffsetIndex`).

In `"tokens"` mode, `build_token_offset_index` / `build_token_offset_indices_batch`
duck-type fast tokenizers without importing `tokenizers`, `transformers`, or
`tiktoken` at module load time:

- Hugging Face fast Rust tokenizers (`PreTrainedTokenizerFast` / `tokenizers.Tokenizer`):
  uses single-pass `offset_mapping` (and `encode_batch` in batch calls) to
  construct `tok_starts` / `tok_ends` `int32` arrays once per document.
- `tiktoken` encodings: decodes token byte offsets in a single pass.
- Any custom callable fallback (`strict_token_limit=True` verifies final chunk
  token counts against `max_size`).

All DP span queries then run in $O(\log T)$ via `np.searchsorted`, with zero
inner-loop tokenization.

## Atomic Spans

Pass `atomic_spans=[(start_0, end_0), ...]` (e.g., quasi-sentences in Manifesto
RILE corpora or pre-segmented clauses) to strictly forbid interior splits inside
atomic units; even if a single atomic span exceeds `max_size`, it stays intact
so exact unit-level attribution is never broken.
Each resulting `TextChunk` records `atomic_span_range=(first_idx, last_idx_exclusive)`.

## Canonical `TreeRecord` Bridge

`chunk_to_tree_record` and `chunk_batch_to_tree_records` connect partitioned
leaves directly to `treepo.tree.build_balanced_tree_record`:

- Produces a canonical balanced binary tree with `2L - 1` nodes (following
  `treepo.schedule.merge_order(..., schedule="balanced")`), with zero fake unary
  odd-carry nodes.
- Uses `join_text=""` when `overlap == 0` so internal node texts reconstruct
  their exact covered spans losslessly (and `"\n"` when `overlap > 0`).
- Stamps per-leaf `char_start`, `char_end`, `char_len`, `chunk_index`, `size`,
  `unit`, `token_count`, `boundary_level`, `section_heading`, and
  `atomic_span_range` onto leaf metadata, rolls up `char_start`, `char_end`,
  `char_len`, `token_count`, and `atomic_span_range` onto merge nodes, and
  records `record.metadata["chunking"]` provenance.

```python
from treepo.chunking import ChunkingConfig, chunk_batch_to_tree_records

cfg_4k = ChunkingConfig(algorithm="balanced_dp", target_size=4000, unit="chars")
cfg_16k = ChunkingConfig(algorithm="balanced_dp", target_size=16000, unit="chars")

trees_4k = chunk_batch_to_tree_records(
    doc_ids, docs, config=cfg_4k, root_labels=gold_labels, splits=splits
)
trees_16k = chunk_batch_to_tree_records(
    doc_ids, docs, config=cfg_16k, root_labels=gold_labels, splits=splits
)
```

Passing `trees_4k` and `trees_16k` to `treepo.predict(...)` enables label-free
cross-tree disagreement diagnostics (`treepo.audit.cross_tree_disagreement_bound`)
and disagreement-stratified Audit 2 inference (`treepo.dsl`). See
[`docs/audit_and_dsl.md`](audit_and_dsl.md) and
[`docs/tree_and_sampling.md`](tree_and_sampling.md).
