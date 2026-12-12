from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import treepo
from treepo.chunking import (
    BoundaryLevel,
    ChunkingConfig,
    TextChunk,
    TokenOffsetIndex,
    build_token_offset_index,
    build_token_offset_indices_batch,
    chunk_batch_to_tree_records,
    chunk_document,
    chunk_documents_batch,
    chunk_to_tree_record,
    index_structural_boundaries,
)
from treepo.methods._topology_contract import resolve_topology_contract
from treepo.tree import TreeRecord, validate_tree_record


# ---------------------------------------------------------------------------
# Helpers & lightweight mock tokenizers
# ---------------------------------------------------------------------------


def _assert_lossless_partition(text: str, chunks: list[TextChunk]) -> None:
    if text == "":
        assert chunks == []
        return
    assert len(chunks) >= 1
    assert "".join(c.text for c in chunks) == text
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)
    for i, c in enumerate(chunks):
        assert c.chunk_index == i
        assert c.char_len == len(c.text) == (c.end_char - c.start_char)
        assert c.text == text[c.start_char : c.end_char]
        if i > 0:
            assert c.start_char == chunks[i - 1].end_char
        if c.end_char > 0 and c.end_char < len(text):
            # Never split inside a CRLF pair.
            assert not (text[c.end_char - 1] == "\r" and text[c.end_char] == "\n")


class _MockEncoding:
    def __init__(self, ids: list[int], offsets: list[tuple[int, int]]) -> None:
        self.ids = ids
        self.offsets = offsets


class _MockRustTokenizer:
    """Fast duck-typed HF Rust tokenizer (whitespace + punctuation tokens)."""

    def __init__(self, *, boundary_penalty_extra: bool = False) -> None:
        self.boundary_penalty_extra = boundary_penalty_extra
        self.batch_calls = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> _MockEncoding:
        del add_special_tokens
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i].isspace():
                j = i + 1
                while j < n and text[j].isspace():
                    j += 1
                # Attach whitespace to next token or emit standalone if at end/newline.
                if self.boundary_penalty_extra and i == 0:
                    ids.append(999)
                    offsets.append((i, j))
                i = j
                continue
            j = i + 1
            while j < n and not text[j].isspace() and (j - i) < 5:
                j += 1
            ids.append(len(ids) + 1)
            offsets.append((i, j))
            i = j
        # Optionally simulate +1 extra token when a slice starts mid-word or ends on space.
        if self.boundary_penalty_extra and text and text[-1] == " ":
            ids.append(998)
            offsets.append((n - 1, n))
        return _MockEncoding(ids=ids, offsets=offsets)

    def encode_batch(
        self, texts: list[str], add_special_tokens: bool = False
    ) -> list[_MockEncoding]:
        self.batch_calls += 1
        return [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]


class _MockWrappedFastTokenizer:
    """Duck-typed PreTrainedTokenizerFast wrapper around a Rust backend."""

    def __init__(self) -> None:
        self.backend_tokenizer = _MockRustTokenizer()


class _MockSimpleEncodeTokenizer:
    """Minimal tokenizer exposing only .encode(text) -> list[int]."""

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        # 1 token per 3 characters (ceiling).
        return list(range((len(text) + 2) // 3))


# ---------------------------------------------------------------------------
# 1. Exact lossless C-Tree partition invariant across edge cases & scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "algorithm",
    ["balanced_dp", "greedy_hierarchy", "structure_aligned", "lexical_cohesion"],
)
def test_lossless_partition_edge_cases_and_multilingual(algorithm: str) -> None:
    samples = [
        "",
        "   ",
        "\n\n  \r\n  ",
        "   leading spaces and trailing spaces   \r\n\r\n",
        # CRLF multi-paragraph prose
        "\r\n\r\n".join(
            f"Paragraph {i}. First sentence here! Second sentence follows? Yes indeed."
            for i in range(25)
        ),
        # Multilingual: CJK + Cyrillic + Arabic + Swedish + German + Emoji
        (
            "第一章 政策概要\n\n"
            "これは日本語のテスト文書です。次の文も続きます！質問もありますか？\n\n"
            "Мы стремимся к устойчивому развитию. Это важное направление политики!\n\n"
            "هذه فقرة باللغة العربية، وتتضمن عدة جمل. هل يعمل التقسيم بشكل صحيح؟ نعم!\n\n"
            "Miljöpartiet går till val på grön omställning 🌍🎉 och hållbara jobb.\n\n"
            "Die Wirtschaftspolitik konzentriert sich auf z.B. Innovation, bzw. Bildung."
        )
        * 6,
        # Huge unbreakable blob (zero whitespace)
        "A" * 5000 + "0123456789abcdef" * 1500,
    ]
    for txt in samples:
        chunks = chunk_document(
            txt,
            algorithm=algorithm,
            target_size=400,
            max_size=500,
            unit="chars",
            overlap=0,
        )
        _assert_lossless_partition(txt, chunks)
        for c in chunks:
            assert c.size <= 500


def test_hard_split_fallback_disabled_keeps_unbreakable_blob() -> None:
    blob = "X" * 1200
    chunks = chunk_document(
        blob,
        algorithm="balanced_dp",
        target_size=300,
        max_size=400,
        hard_split_fallback=False,
    )
    _assert_lossless_partition(blob, chunks)
    assert len(chunks) == 1
    assert chunks[0].text == blob


def test_hard_split_never_breaks_crlf() -> None:
    # Construct string where hard cuts land right on \r\n positions.
    unit = "A" * 49 + "\r\n"
    text = unit * 20
    # Strip spaces so only LINE/HARD exists; force tiny max_size to trigger HARD cuts.
    chunks = chunk_document(text, algorithm="balanced_dp", target_size=25, max_size=25)
    _assert_lossless_partition(text, chunks)
    for c in chunks:
        assert c.size <= 25


# ---------------------------------------------------------------------------
# 2. Tier-1 structural boundary index & section heading tracking
# ---------------------------------------------------------------------------


def test_structural_index_detects_hierarchy_and_headings() -> None:
    doc = (
        "# Chapter One: Economy\n"
        "Opening overview paragraph.\n\n"
        "### 1.1 Fiscal Rules\n"
        "Details about budgets and taxes.\n\n"
        "--- PAGE 2 ---\n"
        "CHAPTER II: Environment\n"
        "Climate targets and energy transition.\n\n"
        "FOREIGN POLICY\n"
        "International cooperation text.\n\n"
        "---\n"
        "<h2>HTML Chapter</h2>\n"
        "<h3>HTML Section</h3>\n"
        "Closing paragraph.\fAfter form feed."
    )
    idx = index_structural_boundaries(doc)
    levels_by_pos = {int(p): BoundaryLevel(int(l)) for p, l in zip(idx.positions, idx.levels)}

    # Opening heading tracked at char 0.
    assert idx.heading_at(0) == "Chapter One: Economy"
    assert idx.heading_at(10) == "Chapter One: Economy"

    # Markdown ### heading detected as SECTION.
    sec_pos = doc.index("### 1.1 Fiscal Rules")
    assert levels_by_pos[sec_pos] == BoundaryLevel.SECTION
    assert idx.heading_at(sec_pos + 5) == "1.1 Fiscal Rules"

    # Page marker detected as PAGE.
    page_pos = doc.index("--- PAGE 2 ---")
    assert levels_by_pos[page_pos] == BoundaryLevel.PAGE

    # CHAPTER II detected as CHAPTER.
    chap2_pos = doc.index("CHAPTER II: Environment")
    assert levels_by_pos[chap2_pos] == BoundaryLevel.CHAPTER
    assert idx.heading_at(chap2_pos) == "CHAPTER II: Environment"

    # Short ALL-CAPS line detected as SECTION.
    caps_pos = doc.index("FOREIGN POLICY")
    assert levels_by_pos[caps_pos] == BoundaryLevel.SECTION
    assert idx.heading_at(caps_pos + 2) == "FOREIGN POLICY"

    # HTML h2 -> CHAPTER, h3 -> SECTION.
    h2_pos = doc.index("<h2>HTML Chapter</h2>")
    h3_pos = doc.index("<h3>HTML Section</h3>")
    assert levels_by_pos[h2_pos] == BoundaryLevel.CHAPTER
    assert levels_by_pos[h3_pos] == BoundaryLevel.SECTION
    assert idx.heading_at(h2_pos) == "HTML Chapter"
    assert idx.heading_at(h3_pos) == "HTML Section"

    # Form feed detected as PAGE.
    ff_pos = doc.index("\f") + 1
    assert levels_by_pos[ff_pos] == BoundaryLevel.PAGE


# ---------------------------------------------------------------------------
# 3. Abbreviation-aware sentence boundary detection
# ---------------------------------------------------------------------------


def test_abbreviation_aware_sentence_splitter_avoids_false_splits() -> None:
    # Single paragraph with dense abbreviations + real sentence endings.
    s1 = (
        "Dr. A. Smith met Prof. J. K. Jones at St. Mary's Inc. in the U.S. "
        "and U.K. regarding Art. 4 Sec. 2 No. 12 vs. e.g. 3.14 percent, etc. "
        "See Fig. 1 and Tab. 2 for details."
    )
    s2 = (
        "Mrs. Brown and Mr. Miller from Ltd. Co. reviewed E.U. policy, i.e. "
        "regional subsidies of 2.71 billion euros."
    )
    text = f"{s1} {s2} {s1} {s2}"

    # Pick target/max so a cut falls cleanly between full sentences (~240 chars)
    # rather than inside "Dr.", "U.S.", "e.g.", "3.14", etc.
    chunks = chunk_document(
        text,
        algorithm="balanced_dp",
        target_size=len(s1) + 10,
        max_size=len(s1) + 40,
    )
    _assert_lossless_partition(text, chunks)
    assert len(chunks) >= 2
    for c in chunks[:-1]:
        stripped = c.text.rstrip()
        assert not stripped.endswith(
            ("Dr.", "Prof.", "Mr.", "Mrs.", "St.", "U.S.", "U.K.", "E.U.", "Art.", "Sec.", "No.", "Fig.", "Tab.", "e.g.", "i.e.", "etc.", "vs.", "Inc.", "Ltd.", "A.", "J.", "K.")
        ), f"False abbreviation split at end of chunk: {stripped[-30:]!r}"
        assert c.boundary_level == BoundaryLevel.SENTENCE


# ---------------------------------------------------------------------------
# 4. Knuth-Plass balanced_dp vs greedy_hierarchy (zero orphan tail + lower CV)
# ---------------------------------------------------------------------------


def test_balanced_dp_eliminates_orphan_tail_and_reduces_cv_vs_greedy() -> None:
    # Construct a 2.1x target document made of 21 equal 100-char paragraphs (= 2100 chars).
    para = ("Policy statement about balanced regional growth and sustainable investment. " + "x" * 22 + "\n\n")
    assert len(para) == 100
    text = para * 21  # 2100 chars = 2.1 * 1000

    # Strict max_size == target_size == 1000:
    # Greedy takes 1000 + 1000 + 100 (10% orphan tail!); DP takes ~700 + 700 + 700!
    dp_strict = chunk_document(text, algorithm="balanced_dp", target_size=1000, max_size=1000)
    greedy_strict = chunk_document(text, algorithm="greedy_hierarchy", target_size=1000, max_size=1000)

    _assert_lossless_partition(text, dp_strict)
    _assert_lossless_partition(text, greedy_strict)
    assert len(dp_strict) == 3
    assert len(greedy_strict) == 3

    dp_sizes = np.array([c.size for c in dp_strict], dtype=float)
    greedy_sizes = np.array([c.size for c in greedy_strict], dtype=float)
    dp_cv = float(dp_sizes.std() / dp_sizes.mean())
    greedy_cv = float(greedy_sizes.std() / greedy_sizes.mean())

    assert dp_sizes.min() >= 600  # ~700 each, zero orphan!
    assert greedy_sizes.min() <= 200  # greedy leaves tiny tail
    assert dp_cv < greedy_cv * 0.25

    # Default max_size (1.25 * target = 1250): DP splits 2.1x into 2 balanced chunks (~1000 + 1100).
    dp_flex = chunk_document(text, algorithm="balanced_dp", target_size=1000)
    _assert_lossless_partition(text, dp_flex)
    assert len(dp_flex) == 2
    assert all(900 <= c.size <= 1200 for c in dp_flex)


# ---------------------------------------------------------------------------
# 5. structure_aligned chapter/section preservation & small-section merging
# ---------------------------------------------------------------------------


def test_structure_aligned_preserves_headings_and_chapter_boundaries() -> None:
    ch1_s1 = "# Chapter 1: Economy\n### Section 1.1\n" + ("Tax reform discussion. " * 15) + "\n\n"
    ch1_s2 = "### Section 1.2\n" + ("Trade policy details. " * 15) + "\n\n"
    ch2_s1 = "# Chapter 2: Education\n### Section 2.1\n" + ("University funding plan. " * 55) + "\n\n"
    doc = ch1_s1 + ch1_s2 + ch2_s1

    # merge_small_sections=True: Ch1 Sec1.1 + Sec1.2 (~750 chars) merge inside Ch1,
    # NEVER crossing into Chapter 2; oversized Ch2 splits cleanly keeping heading!
    chunks_merged = chunk_document(
        doc,
        algorithm="structure_aligned",
        target_size=900,
        max_size=1000,
        merge_small_sections=True,
    )
    _assert_lossless_partition(doc, chunks_merged)
    # First chunk covers all of Chapter 1 and stops right at Chapter 2.
    assert chunks_merged[0].text == ch1_s1 + ch1_s2
    assert chunks_merged[0].boundary_level == BoundaryLevel.CHAPTER
    assert chunks_merged[0].section_heading == "Chapter 1: Economy"
    # Remaining chunks cover Chapter 2 and retain its heading!
    assert len(chunks_merged) >= 3
    assert chunks_merged[1].text.startswith("# Chapter 2: Education")
    for ch2_chunk in chunks_merged[1:]:
        assert ch2_chunk.section_heading in {"Chapter 2: Education", "Section 2.1"}

    # merge_small_sections=False: Sec 1.1 and Sec 1.2 stay separate.
    chunks_unmerged = chunk_document(
        doc,
        algorithm="structure_aligned",
        target_size=900,
        max_size=1000,
        merge_small_sections=False,
    )
    _assert_lossless_partition(doc, chunks_unmerged)
    assert chunks_unmerged[0].text == ch1_s1
    assert chunks_unmerged[1].text == ch1_s2
    assert chunks_unmerged[1].section_heading == "Section 1.2"


# ---------------------------------------------------------------------------
# 6. lexical_cohesion detects clean 2-topic shift with ZERO headings
# ---------------------------------------------------------------------------


def test_lexical_cohesion_detects_unheaded_two_topic_shift() -> None:
    topic_a_paras = [
        (
            f"Quantum entanglement and superconducting qubits enable fault tolerant photonics "
            f"circuit compilation in iteration {i}. Spin coherence tomography Hamiltonian spectroscopy."
        )
        for i in range(4)
    ]
    topic_b_paras = [
        (
            f"Sourdough fermentation requires wild yeast lactobacilli hydration ratios and "
            f"stone hearth oven steam crust during batch {i}. Rye flour levain autolyse proofing baskets."
        )
        for i in range(6)
    ]
    all_paras = topic_a_paras + topic_b_paras
    doc = "\n\n".join(all_paras)
    topic_shift_char = len("\n\n".join(topic_a_paras)) + 2

    # 4 paras (~676 chars) vs 6 paras (~1006 chars), total ~1682 chars.
    # Pure size-balanced DP would cut near 50/50 (~840 chars, mid-Topic B),
    # whereas lexical_cohesion snaps cleanly to the topic shift at paragraph 4!
    chunks_coh = chunk_document(
        doc,
        algorithm="lexical_cohesion",
        target_size=850,
        max_size=1200,
        cohesion_weight=1.0,
        cohesion_window=2,
    )
    _assert_lossless_partition(doc, chunks_coh)
    assert len(chunks_coh) == 2
    assert chunks_coh[0].end_char == topic_shift_char

    # Determinism check (CRC32 hashing -> identical across repeated runs).
    chunks_coh_2 = chunk_document(
        doc,
        algorithm="lexical_cohesion",
        target_size=850,
        max_size=1200,
        cohesion_weight=1.0,
        cohesion_window=2,
    )
    assert [(c.start_char, c.end_char) for c in chunks_coh] == [
        (c.start_char, c.end_char) for c in chunks_coh_2
    ]


# ---------------------------------------------------------------------------
# 7. atomic_spans: zero mid-span splits + structural intersection + range
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "algorithm",
    ["balanced_dp", "greedy_hierarchy", "structure_aligned", "lexical_cohesion"],
)
def test_atomic_spans_zero_mid_cuts_and_exact_ranges(algorithm: str) -> None:
    units = [
        "We support lower taxes for working families,",
        "stronger incentives for green manufacturing,",
        "and modern vocational schools.",
        "Healthcare must remain universal and accessible.",
        "Hospitals need modern digital equipment,",
        "faster emergency response times,",
        "and fair wages for nurses.",
        "Foreign policy should prioritize peaceful trade.",
        "Regional infrastructure requires rail investment,",
        "reliable broadband networks,",
        "and clean public transit.",
    ] * 4
    # Join with blank line every 7 units (paragraph break) and space otherwise.
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for idx, u in enumerate(units):
        if idx > 0:
            sep = "\n\n" if idx % 7 == 0 else " "
            parts.append(sep)
            cursor += len(sep)
        s = cursor
        parts.append(u)
        cursor += len(u)
        spans.append((s, cursor))
    doc = "".join(parts)

    chunks = chunk_document(
        doc,
        algorithm=algorithm,
        target_size=350,
        max_size=450,
        atomic_spans=spans,
    )
    _assert_lossless_partition(doc, chunks)

    # Zero mid-span cuts: every atomic span lies completely inside exactly one chunk!
    covered: list[int] = []
    for c in chunks:
        assert c.atomic_span_range is not None
        lo, hi = c.atomic_span_range
        for s_idx in range(lo, hi):
            s_start, s_end = spans[s_idx]
            assert s_start >= c.start_char and s_end <= c.end_char
            covered.append(s_idx)
    assert covered == list(range(len(spans)))


def test_atomic_spans_prefers_paragraph_over_mid_sentence_break() -> None:
    # Span 0..1 form paragraph 1 (~200 chars), then "\n\n", then span 2..4 form paragraph 2.
    u0 = "First clause of opening paragraph with plenty of policy substance, " + "a" * 35 + ","
    u1 = "closing clause of opening paragraph wrapping up the thought. " + "b" * 35 + "."
    u2 = "First clause of second paragraph introducing a brand new agenda, " + "c" * 35 + ","
    u3 = "second clause of second paragraph continuing the same sentence, " + "d" * 35 + ","
    u4 = "final clause concluding the second paragraph cleanly. " + "e" * 35 + "."

    doc = f"{u0} {u1}\n\n{u2} {u3} {u4}"
    spans: list[tuple[int, int]] = []
    pos = 0
    for idx, u in enumerate((u0, u1, u2, u3, u4)):
        found = doc.index(u, pos)
        spans.append((found, found + len(u)))
        pos = found + len(u)

    chunks = chunk_document(
        doc,
        algorithm="balanced_dp",
        target_size=260,
        max_size=360,
        atomic_spans=spans,
    )
    _assert_lossless_partition(doc, chunks)
    assert len(chunks) == 2
    assert chunks[0].atomic_span_range == (0, 2)
    assert chunks[1].atomic_span_range == (2, 5)
    assert chunks[0].boundary_level == BoundaryLevel.PARAGRAPH


def test_atomic_spans_oversized_single_span_stays_intact() -> None:
    doc = "short one. " + ("oversized_span_" * 50) + " short two."
    s1 = (0, 10)
    s2 = (11, 11 + len("oversized_span_" * 50))
    s3 = (s2[1] + 1, len(doc))
    chunks = chunk_document(doc, target_size=100, max_size=150, atomic_spans=[s1, s2, s3])
    _assert_lossless_partition(doc, chunks)
    # Middle atomic span (750 chars > max_size 150) must NOT be split!
    assert any(c.start_char <= s2[0] and c.end_char >= s2[1] for c in chunks)


# ---------------------------------------------------------------------------
# 8. Overlap > 0 sliding-window mode
# ---------------------------------------------------------------------------


def test_overlap_mode_respects_budget_and_records_core_metadata() -> None:
    doc = "\n\n".join(f"Paragraph {i}: " + ("policy discussion text " * 8) for i in range(15))
    chunks = chunk_document(
        doc,
        algorithm="balanced_dp",
        target_size=400,
        max_size=500,
        overlap=80,
    )
    assert len(chunks) >= 3
    for i, c in enumerate(chunks):
        assert c.size <= 500
        assert "core_start_char" in c.metadata and "core_end_char" in c.metadata
        if i > 0:
            # Overlaps strictly with preceding chunk.
            assert c.start_char < chunks[i - 1].end_char
            assert c.metadata["overlap_units"] > 0


# ---------------------------------------------------------------------------
# 9. TokenOffsetIndex & strict token-limit verification (mock, tiktoken, HF Rust)
# ---------------------------------------------------------------------------


def test_mock_rust_and_wrapped_and_simple_tokenizers_strict_limit() -> None:
    doc = "\n\n".join(
        f"Section {i}. Policy proposal with multiple words, punctuation, and numbers {i * 3.14:.2f}."
        for i in range(40)
    )

    # 1. Mock Rust tokenizer with boundary_penalty_extra (+1 token on trailing space!)
    mock_tok = _MockRustTokenizer(boundary_penalty_extra=True)
    chunks = chunk_document(
        doc,
        algorithm="balanced_dp",
        unit="tokens",
        target_size=35,
        max_size=40,
        tokenizer=mock_tok,
        strict_token_limit=True,
    )
    _assert_lossless_partition(doc, chunks)
    assert len(chunks) >= 5
    for c in chunks:
        exact = len(mock_tok.encode(c.text).ids)
        assert exact <= 40
        assert c.token_count is not None

    # 2. Wrapped PreTrainedTokenizerFast duck-type + batch encode_batch path
    wrapped = _MockWrappedFastTokenizer()
    batch_chunks = chunk_documents_batch(
        [doc, doc[:600]],
        unit="tokens",
        target_size=35,
        max_size=40,
        tokenizer=wrapped,
    )
    # 1 initial encode_batch for the documents (+ optional batch verification of near-limit chunks)
    assert wrapped.backend_tokenizer.batch_calls >= 1
    assert len(batch_chunks) == 2
    _assert_lossless_partition(doc, batch_chunks[0])
    _assert_lossless_partition(doc[:600], batch_chunks[1])

    wrapped_fast = _MockWrappedFastTokenizer()
    _ = chunk_documents_batch(
        [doc, doc[:600]],
        unit="tokens",
        target_size=35,
        max_size=40,
        tokenizer=wrapped_fast,
        strict_token_limit=False,
    )
    assert wrapped_fast.backend_tokenizer.batch_calls == 1

    # 3. Minimal .encode()-only tokenizer
    simple_tok = _MockSimpleEncodeTokenizer()
    simple_chunks = chunk_document(
        doc,
        unit="tokens",
        target_size=35,
        max_size=40,
        tokenizer=simple_tok,
        strict_token_limit=True,
    )
    _assert_lossless_partition(doc, simple_chunks)
    for c in simple_chunks:
        assert len(simple_tok.encode(c.text)) <= 40


def test_approx_tokens_multilingual_unit() -> None:
    doc = ("Miljöpartiet 🌍 日本語テスト " + "economic reform debate. ") * 60
    chunks = chunk_document(doc, unit="approx_tokens", target_size=60, max_size=80)
    _assert_lossless_partition(doc, chunks)
    assert len(chunks) >= 3
    for c in chunks:
        assert c.unit == "approx_tokens"
        assert c.token_count == c.size
        assert c.size <= 80


def test_tiktoken_single_pass_offsets_and_strict_limit() -> None:
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("cl100k_base")
    doc = (
        "# Chapter 1: Multilingual Policy\n\n"
        + (
            "Miljöpartiet de Gröna går till val 🌍 café 日本語テスト. "
            "Economic growth, healthcare, and education budgets require careful analysis.\n"
        )
        * 45
    )
    tok_idx = build_token_offset_index(doc, enc)
    assert tok_idx.backend_kind == "tiktoken"
    assert tok_idx.total_tokens == len(enc.encode(doc, disallowed_special=()))

    for algo in ("balanced_dp", "greedy_hierarchy", "structure_aligned", "lexical_cohesion"):
        chunks = chunk_document(
            doc,
            algorithm=algo,
            unit="tokens",
            target_size=90,
            max_size=100,
            tokenizer=enc,
            strict_token_limit=True,
        )
        _assert_lossless_partition(doc, chunks)
        for c in chunks:
            exact = len(enc.encode(c.text, disallowed_special=()))
            assert exact <= 100, f"{algo}: exact={exact} > 100 on chunk {c.chunk_index}"


def test_hf_rust_tokenizers_in_memory_bpe_strict_limit() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    doc = (
        "CHAPTER 1: Overview\n\n"
        + ("The party supports renewable energy, public transit, and fair wages. " * 40)
        + "\n\nCHAPTER 2: Budget\n\n"
        + ("Balanced fiscal discipline funds schools, hospitals, and infrastructure. " * 40)
    )
    vocab = {"[UNK]": 0}
    for word in set(doc.split()):
        if word not in vocab:
            vocab[word] = len(vocab)
    tok = tokenizers.Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()

    indices = build_token_offset_indices_batch([doc, doc[:400]], tok)
    assert len(indices) == 2
    assert indices[0].backend_kind == "hf_rust"
    assert indices[0].total_tokens == len(tok.encode(doc, add_special_tokens=False).ids)

    chunks = chunk_document(
        doc,
        algorithm="balanced_dp",
        unit="tokens",
        target_size=70,
        max_size=80,
        tokenizer=tok,
        strict_token_limit=True,
    )
    _assert_lossless_partition(doc, chunks)
    for c in chunks:
        exact = len(tok.encode(c.text, add_special_tokens=False).ids)
        assert exact <= 80


# ---------------------------------------------------------------------------
# 10. Direct treepo TreeRecord bridge + topology contract + treepo.fit()
# ---------------------------------------------------------------------------


def test_chunk_to_tree_record_topology_and_treepo_fit(tmp_path: Path) -> None:
    doc1 = "\n\n".join(f"Paragraph {i}. Policy text for manifesto document one." for i in range(18))
    doc2 = "\n\n".join(f"Paragraph {i}. Policy text for manifesto document two." for i in range(18))
    short_doc = "Single leaf document."

    tok = _MockRustTokenizer()
    t1, t2 = chunk_batch_to_tree_records(
        ["doc_1", "doc_2"],
        [doc1, doc2],
        unit="tokens",
        target_size=45,
        max_size=60,
        tokenizer=tok,
        root_labels=[0.25, -0.5],
        splits=["train", "eval"],
        metadatas=[{"country": "SE"}, {"country": "DE"}],
    )
    t_single = chunk_to_tree_record("doc_short", short_doc, target_size=500, root_label=0.1)
    t_empty = chunk_to_tree_record("doc_empty", "", target_size=500, root_label=0.0)

    for rec in (t1, t2, t_single, t_empty):
        assert isinstance(rec, TreeRecord)
        assert validate_tree_record(rec) == ()

    # Exact lossless internal node reconstruction + metadata propagation.
    for rec, raw in ((t1, doc1), (t2, doc2)):
        leaves = rec.leaves()
        assert len(leaves) >= 3
        assert len(rec.nodes) == 2 * len(leaves) - 1
        assert "".join(leaf.text for leaf in leaves) == raw
        assert rec.metadata["leaf_count"] == len(leaves)
        assert rec.metadata["chunking"]["algorithm"] == "balanced_dp"
        root = rec.root()
        assert root is not None
        assert root.text == raw
        assert root.metadata["char_start"] == 0
        assert root.metadata["char_end"] == len(raw)
        assert root.metadata["token_count"] == sum(
            int(leaf.metadata["token_count"]) for leaf in leaves
        )

    # Validate against treepo.methods._topology_contract!
    contract_rec = resolve_topology_contract(
        [t1],
        [t2],
        axis={"representation": "ctree_recursive"},
    )
    assert contract_rec.topology_kind == "recursive"
    assert contract_rec.composition_present is True

    contract_single = resolve_topology_contract(
        [t_single],
        [t_empty],
        axis={"representation": "full_doc"},
    )
    assert contract_single.topology_kind == "singleton"
    assert contract_single.singleton is True

    # End-to-end treepo.fit() with a lightweight FamilyRuntime over chunked TreeRecords.
    class _ChunkedTreeFamily:
        name = "chunked_tree_test"

        def train_f(self, *, f_init, g, traces, output_dir, iteration):
            del f_init, g, traces, output_dir
            return {"kind": "f", "iteration": iteration}

        def train_g(self, *, g_init, f, traces, output_dir, iteration):
            del g_init, f, traces, output_dir
            return {"kind": "g", "iteration": iteration}

        def score_roots_with_f(self, *, f, g, trees):
            del f, g
            return [float(t.root_label or 0.0) for t in trees]

        def validate_artifact(self, *, kind, artifact):
            assert artifact is None or artifact["kind"] == kind

    fit_res = treepo.fit(
        {
            "family": "chunked_tree_test",
            "train_data": [t1],
            "eval_data": [t2],
            "backend_config": {
                "family_runtime": _ChunkedTreeFamily(),
                "output_dir": str(tmp_path / "fit_out"),
            },
            "axis": {"max_iterations": 1, "representation": "ctree_recursive"},
        }
    )
    assert fit_res.status == "success"
    assert list(fit_res.scores) == [-0.5]
    assert fit_res.summary["g_contract"]["topology_kind"] == "recursive"
    assert fit_res.summary["g_contract"]["composition_present"] is True


# ---------------------------------------------------------------------------
# 11. Import laziness & config validation
# ---------------------------------------------------------------------------


def test_chunking_import_loads_zero_heavy_modules() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    code = """
import json
import sys
import treepo
import treepo.chunking
from treepo import chunk_document, chunk_to_tree_record, chunking

heavy = [
    "datasets", "dspy", "openai", "pandas", "peft", "scipy",
    "sentence_transformers", "sklearn", "tiktoken", "tokenizers",
    "torch", "transformers", "trl", "vllm",
]
chunks = chunk_document("Hello world.\\n\\nSecond paragraph.", target_size=100)
print(json.dumps({
    "heavy": {name: name in sys.modules for name in heavy},
    "n_chunks": len(chunks),
    "module_same": chunking is treepo.chunking,
    "fn_module": chunk_document.__module__,
    "tree_fn_module": chunk_to_tree_record.__module__,
}, sort_keys=True))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    payload = json.loads(proc.stdout)
    assert payload["n_chunks"] == 1
    assert payload["module_same"] is True
    assert payload["fn_module"] == "treepo.chunking"
    assert payload["tree_fn_module"] == "treepo.chunking"
    assert all(loaded is False for loaded in payload["heavy"].values()), payload["heavy"]


def test_config_and_input_validation() -> None:
    with pytest.raises(ValueError, match="algorithm"):
        ChunkingConfig(algorithm="unknown_algo")
    with pytest.raises(ValueError, match="unit"):
        ChunkingConfig(unit="bytes")
    with pytest.raises(ValueError, match="overlap"):
        ChunkingConfig(target_size=100, max_size=100, overlap=100)
    with pytest.raises(ValueError, match="tokenizer is required"):
        chunk_document("hello", unit="tokens", target_size=10)
    with pytest.raises(ValueError, match="out of bounds"):
        chunk_document("hello", atomic_spans=[(0, 10)])
    with pytest.raises(ValueError, match="overlapping"):
        chunk_document("hello world", atomic_spans=[(0, 6), (4, 11)])


def test_chunk_wrappers_reject_unknown_kwargs() -> None:
    """DEF-20: batch and tree-record wrappers must reject misspelled chunk kwargs."""
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        chunk_documents_batch(["hello world"], target_chars=50)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        chunk_documents_batch([], target_chars=50)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        chunk_to_tree_record("t0", "hello world", target_chars=50)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        chunk_batch_to_tree_records(["t0"], ["hello world"], target_chars=50)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        chunk_batch_to_tree_records([], [], target_chars=50)
