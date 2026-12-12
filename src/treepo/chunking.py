"""High-speed, structure-aware document chunking and C-Tree leaf partitioning.

Core-light module importing only the Python standard library and NumPy at top
level. Optional tokenizer integrations (HuggingFace fast Rust ``tokenizers`` /
``PreTrainedTokenizerFast`` and ``tiktoken``) are duck-typed directly on passed
tokenizer objects with single-pass offset indexing and zero inner-loop
tokenization.

Whenever ``overlap == 0`` (the default), ``"".join(c.text for c in chunks) == text``
holds char-for-char for every string (ASCII, multilingual CJK/Cyrillic/Arabic/
European, CRLF, leading/trailing whitespace, empty strings, and unbreakable
blobs).
"""

from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum
import math
import re
from typing import Any, Callable, Mapping, Sequence
import zlib

import numpy as np


# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------


class BoundaryLevel(IntEnum):
    """Structural priority hierarchy for candidate split boundaries."""

    CHAPTER = 0
    SECTION = 1
    PAGE = 2
    PARAGRAPH = 3
    LINE = 4
    SENTENCE = 5
    CLAUSE = 6
    WORD = 7
    HARD = 8
    ATOMIC = 9
    EOF = 10


VALID_ALGORITHMS = frozenset(
    {"balanced_dp", "greedy_hierarchy", "structure_aligned", "lexical_cohesion"}
)
VALID_UNITS = frozenset({"chars", "approx_tokens", "tokens"})

# Base boundary penalties used by Knuth-Plass balanced DP (all >= 0 so DP never
# creates gratuitous tiny chunks to chase negative rewards).
_BASE_BOUNDARY_PENALTIES: dict[int, float] = {
    int(BoundaryLevel.CHAPTER): 0.00,
    int(BoundaryLevel.SECTION): 0.02,
    int(BoundaryLevel.PAGE): 0.04,
    int(BoundaryLevel.PARAGRAPH): 0.06,
    int(BoundaryLevel.LINE): 0.12,
    int(BoundaryLevel.SENTENCE): 0.18,
    int(BoundaryLevel.ATOMIC): 0.24,
    int(BoundaryLevel.CLAUSE): 0.38,
    int(BoundaryLevel.WORD): 0.65,
    int(BoundaryLevel.HARD): 2.00,
    int(BoundaryLevel.EOF): 0.00,
}

# Small bonus (penalty reduction) when a LINE break also terminates a sentence.
_SENTENCE_END_LINE_BONUS = 0.03


@dataclass(frozen=True)
class TextChunk:
    """One partitioned span of a document."""

    text: str
    start_char: int
    end_char: int
    chunk_index: int
    char_len: int
    size: int
    unit: str
    token_count: int | None = None
    boundary_level: BoundaryLevel = BoundaryLevel.EOF
    section_heading: str | None = None
    atomic_span_range: tuple[int, int] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for structure-aware document partitioning."""

    algorithm: str = "balanced_dp"
    target_size: int = 8000
    max_size: int | None = None
    min_size: int | None = None
    unit: str = "chars"
    overlap: int = 0
    respect_headings: bool = True
    merge_small_sections: bool = True
    balance_weight: float = 1.0
    boundary_weight: float = 1.0
    cohesion_weight: float = 0.5
    cohesion_buckets: int = 256
    cohesion_window: int = 2
    hard_split_fallback: bool = True
    strict_token_limit: bool = True

    def __post_init__(self) -> None:
        algo = str(self.algorithm).strip().lower()
        if algo not in VALID_ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {sorted(VALID_ALGORITHMS)}; got {self.algorithm!r}"
            )
        object.__setattr__(self, "algorithm", algo)

        unit = str(self.unit).strip().lower()
        if unit not in VALID_UNITS:
            raise ValueError(
                f"unit must be one of {sorted(VALID_UNITS)}; got {self.unit!r}"
            )
        object.__setattr__(self, "unit", unit)

        if int(self.target_size) < 1:
            raise ValueError(f"target_size must be >= 1; got {self.target_size}")
        object.__setattr__(self, "target_size", int(self.target_size))

        if self.max_size is not None:
            if int(self.max_size) < 1:
                raise ValueError(f"max_size must be >= 1; got {self.max_size}")
            object.__setattr__(self, "max_size", int(self.max_size))

        if self.min_size is not None:
            if int(self.min_size) < 0:
                raise ValueError(f"min_size must be >= 0; got {self.min_size}")
            object.__setattr__(self, "min_size", int(self.min_size))

        if int(self.overlap) < 0:
            raise ValueError(f"overlap must be >= 0; got {self.overlap}")
        object.__setattr__(self, "overlap", int(self.overlap))

        resolved_max = self.resolved_max_size()
        if self.overlap >= resolved_max:
            raise ValueError(
                f"overlap ({self.overlap}) must be strictly less than max_size ({resolved_max})"
            )

        if int(self.cohesion_buckets) < 8:
            raise ValueError(f"cohesion_buckets must be >= 8; got {self.cohesion_buckets}")
        object.__setattr__(self, "cohesion_buckets", int(self.cohesion_buckets))

        if int(self.cohesion_window) < 1:
            raise ValueError(f"cohesion_window must be >= 1; got {self.cohesion_window}")
        object.__setattr__(self, "cohesion_window", int(self.cohesion_window))

    def resolved_max_size(self) -> int:
        if self.max_size is not None:
            return int(self.max_size)
        return max(int(self.target_size), int(round(int(self.target_size) * 1.25)))

    def resolved_target_size(self) -> int:
        return min(int(self.target_size), self.resolved_max_size())

    def resolved_min_size(self) -> int:
        target = self.resolved_target_size()
        if self.min_size is not None:
            return min(int(self.min_size), target)
        return max(1, int(round(target * 0.25)))


@dataclass(frozen=True)
class StructuralIndex:
    """Tier-1 coarse structural boundary and heading index for one document."""

    text_len: int
    positions: np.ndarray  # int32 strictly sorted offsets in (0, text_len)
    levels: np.ndarray  # int8 BoundaryLevel values matching positions
    heading_positions: tuple[int, ...]
    heading_texts: tuple[str, ...]
    heading_levels: tuple[int, ...]

    def heading_at(self, char_pos: int) -> str | None:
        """Return the nearest preceding chapter/section heading at ``char_pos``."""
        if not self.heading_positions:
            return None
        idx = bisect.bisect_right(self.heading_positions, int(char_pos)) - 1
        if idx < 0:
            return None
        return self.heading_texts[idx]


@dataclass(frozen=True)
class TokenOffsetIndex:
    """Single-pass sorted token start/end char-offset index for one document."""

    text_len: int
    tok_starts: np.ndarray  # int32 sorted token start char offsets
    tok_ends: np.ndarray  # int32 sorted token end char offsets
    total_tokens: int
    backend_kind: str = "custom"
    _count_fn: Callable[[str], int] | None = field(default=None, repr=False, compare=False)
    _batch_count_fn: Callable[[Sequence[str]], list[int]] | None = field(
        default=None, repr=False, compare=False
    )

    def prefix_counts(self, char_positions: np.ndarray | Sequence[int]) -> np.ndarray:
        """Map sorted char offsets to cumulative token counts in one vectorized call."""
        arr = np.asarray(char_positions, dtype=np.int32)
        if self.total_tokens == 0:
            return np.zeros(arr.shape, dtype=np.int32)
        return np.searchsorted(self.tok_ends, arr, side="right").astype(np.int32, copy=False)

    def count_prefix(self, char_pos: int) -> int:
        if self.total_tokens == 0 or char_pos <= 0:
            return 0
        if char_pos >= self.text_len:
            return self.total_tokens
        return int(np.searchsorted(self.tok_ends, int(char_pos), side="right"))

    def overlapping_count(self, start_char: int, end_char: int) -> int:
        """Count full-document tokens overlapping ``[start_char, end_char)``."""
        if self.total_tokens == 0 or end_char <= start_char:
            return 0
        right = int(np.searchsorted(self.tok_starts, int(end_char), side="left"))
        left = int(np.searchsorted(self.tok_ends, int(start_char), side="right"))
        return max(0, right - left)

    def overlapping_counts_batch(
        self, starts: Sequence[int], ends: Sequence[int]
    ) -> np.ndarray:
        """Vectorized overlapping-token count for all spans in one call."""
        if self.total_tokens == 0 or not starts:
            return np.zeros(len(starts), dtype=np.int32)
        s_arr = np.asarray(starts, dtype=np.int32)
        e_arr = np.asarray(ends, dtype=np.int32)
        right = np.searchsorted(self.tok_starts, e_arr, side="left")
        left = np.searchsorted(self.tok_ends, s_arr, side="right")
        return np.maximum(0, right - left).astype(np.int32, copy=False)

    def exact_count(self, slice_text: str) -> int:
        """Return exact standalone token count when a backend counter is bound."""
        if not slice_text:
            return 0
        if self._count_fn is not None:
            return int(self._count_fn(slice_text))
        return max(1, (len(slice_text.encode("utf-8", errors="replace")) + 3) // 4)

    def exact_counts_batch(self, slice_texts: Sequence[str]) -> list[int]:
        """Batch exact standalone token counts, using HF Rust Rayon when available."""
        if not slice_texts:
            return []
        if self._batch_count_fn is not None and len(slice_texts) >= 2:
            return self._batch_count_fn(slice_texts)
        return [self.exact_count(s) for s in slice_texts]

    def char_for_token_offset(self, start_char: int, delta_tokens: int) -> int:
        """Return the furthest char offset <= ``delta_tokens`` tokens after ``start_char``."""
        if self.total_tokens == 0:
            return self.text_len
        base_tok = self.count_prefix(start_char)
        target_tok = base_tok + max(1, int(delta_tokens))
        if target_tok >= self.total_tokens:
            return self.text_len
        return max(start_char + 1, int(self.tok_ends[target_tok - 1]))


# ---------------------------------------------------------------------------
# Compiled Tier-1 & Tier-2 regular expressions (anchored for C memchr speed)
# ---------------------------------------------------------------------------

# Tier 1: anchored on '\n' so Python's C sre engine fast-skips via memchr('\n')
# at ~500+ MB/s instead of testing MULTILINE '^' at every byte.
_TIER1_AFTER_NL_RE = re.compile(
    r"\n(?:"
    r"(?P<para>[ \t]*\r?\n(?:[ \t]*\r?\n)*)"
    r"|(?P<page_hdr>[ \t]*(?:---+[ \t]*PAGE[ \t]+\d+[ \t]*---+|\[\s*Page[ \t]+\d+\s*\])[ \t]*(?=\r?\n|$))"
    r"|(?P<hrule>[ \t]*(?:---+|\*\*\*+|===+)[ \t]*(?=\r?\n|$))"
    r"|(?P<chap>[ \t]{0,3}#{1,2}[ \t]+\S[^\r\n]*|"
    r"[ \t]*(?:CHAPTER|PART|BOOK|TITLE|Chapter|Part|Book|Title)[ \t]+(?:[IVXLCDM]+|\d+)(?:[ \t.:—–-][^\r\n]*)?(?=\r?\n|$))"
    r"|(?P<sec>[ \t]{0,3}#{3,6}[ \t]+\S[^\r\n]*|"
    r"[ \t]*(?:SECTION|ARTICLE|APPENDIX|Section|Article|Appendix)[ \t]+(?:[IVXLCDM]+|\d+|[A-Z])(?:[ \t.:—–-][^\r\n]*)?(?=\r?\n|$)|"
    r"[ \t]*(?:\d+(?:\.\d+)+|[IVXLCDM]+\.)[ \t]+[^\r\n]{2,100}(?=\r?\n|$)|"
    r"[ \t]*\d+\.[ \t]+[A-ZÀ-ÖØ-ÞА-ЯЁ][^\r\n]{2,80}(?=\r?\n|$)|"
    r"[ \t]*[A-ZÀ-ÖØ-ÞА-ЯЁ][A-ZÀ-ÖØ-ÞА-ЯЁ0-9 &'’\-–—:,()]{3,79}(?=\r?\n|$))"
    r")"
)

# Line-start heading probe run ONLY at offset 0 and immediately after blank lines.
_HEADING_AT_POS_RE = re.compile(
    r"(?P<page_hdr>[ \t]*(?:---+[ \t]*PAGE[ \t]+\d+[ \t]*---+|\[\s*Page[ \t]+\d+\s*\])[ \t]*(?=\r?\n|$))"
    r"|(?P<chap>[ \t]{0,3}#{1,2}[ \t]+\S[^\r\n]*|"
    r"[ \t]*(?:CHAPTER|PART|BOOK|TITLE|Chapter|Part|Book|Title)[ \t]+(?:[IVXLCDM]+|\d+)(?:[ \t.:—–-][^\r\n]*)?(?=\r?\n|$))"
    r"|(?P<sec>[ \t]{0,3}#{3,6}[ \t]+\S[^\r\n]*|"
    r"[ \t]*(?:SECTION|ARTICLE|APPENDIX|Section|Article|Appendix)[ \t]+(?:[IVXLCDM]+|\d+|[A-Z])(?:[ \t.:—–-][^\r\n]*)?(?=\r?\n|$)|"
    r"[ \t]*(?:\d+(?:\.\d+)+|[IVXLCDM]+\.)[ \t]+[^\r\n]{2,100}(?=\r?\n|$)|"
    r"[ \t]*\d+\.[ \t]+[A-ZÀ-ÖØ-ÞА-ЯЁ][^\r\n]{2,80}(?=\r?\n|$)|"
    r"[ \t]*[A-ZÀ-ÖØ-ÞА-ЯЁ][A-ZÀ-ÖØ-ÞА-ЯЁ0-9 &'’\-–—:,()]{3,79}(?=\r?\n|$))"
)

_HTML_HEADING_RE = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1>|<h([1-6])\b[^>]*>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_MD_HASH_STRIP_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+")
_SINGLE_NUM_HEADING_RE = re.compile(r"^\d+\.[ \t]+")

# Tier-2 regexes
_SENTENCE_END_RE = re.compile(
    r"(?:[.?!؟।]+[\"'’”\)\]]*(?:[ \t]+|$)|[。！？]+[\"'’”\)\]]*[ \t]*)"
)
_CLAUSE_END_RE = re.compile(
    r"(?:[;:][ \t]+|[ \t]+(?:—|--|–)[ \t]+|,[ \t]+|[；：，、؛،][ \t]*)"
)
_WHITESPACE_RE = re.compile(r"[ \t]+")
_DOTTED_ACRONYM_RE = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]?$")

# Word token extractor for pure-NumPy lexical cohesion (filters 1-2 char words).
_COHESION_WORD_RE = re.compile(
    r"[A-Za-z0-9\u00c0-\u024f\u0400-\u04ff]{3,}|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"
)

_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "rev",
        "hon",
        "pres",
        "gov",
        "sen",
        "rep",
        "gen",
        "col",
        "lt",
        "sgt",
        "capt",
        "art",
        "sec",
        "no",
        "nos",
        "vol",
        "ch",
        "pp",
        "p",
        "fig",
        "tab",
        "eq",
        "inc",
        "ltd",
        "corp",
        "co",
        "vs",
        "etc",
        "eg",
        "ie",
        "al",
        "approx",
        "dept",
        "est",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "u.s",
        "u.k",
        "e.u",
        "e.g",
        "i.e",
        "a.m",
        "p.m",
        "ph.d",
        "m.d",
        "b.a",
        "m.a",
        "s.a",
        "nr",
        "bzw",
        "usw",
        "ca",
        "z.b",
        "d.h",
        "bl.a",
        "t.ex",
        "m.fl",
        "dvs",
        "osv",
    }
)

_SENTENCE_END_CHARS = frozenset(".?!。！？؟।")
_CLOSING_PUNCT = frozenset("\"'’”)]")


# ---------------------------------------------------------------------------
# Tier-1 Structural Boundary Index
# ---------------------------------------------------------------------------


def _clean_heading_text(raw: str) -> str:
    cleaned = _HTML_TAG_STRIP_RE.sub("", raw)
    cleaned = _MD_HASH_STRIP_RE.sub("", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > 120:
        cleaned = cleaned[:117] + "..."
    return cleaned


def _is_valid_section_match(raw: str) -> bool:
    stripped = raw.strip()
    if not stripped:
        return False
    first = stripped[0]
    if first == "#":
        return True
    upper = stripped.upper()
    if upper.startswith(("SECTION ", "ARTICLE ", "APPENDIX ")):
        return True
    if first.isdigit():
        if stripped[-1] in ",;":
            return False
        if _SINGLE_NUM_HEADING_RE.match(stripped) and stripped[-1] in ".?!":
            return False
        return not stripped.islower() or any(ch.isalpha() for ch in stripped)
    # Short ALL-CAPS or Roman-numeral heading: fast C-level checks avoid per-char loop.
    if len(stripped) < 3:
        return False
    if "." in stripped[:6] and first in "IVXLCDM":
        return stripped[-1] not in ",;" and any(ch.isalpha() for ch in stripped[2:])
    if not stripped.isupper():
        return False
    # Require >= 3 alphabetic chars (fast reject for "1999 - 2003" or "I, II").
    alpha = 0
    for ch in stripped:
        if ch.isalpha():
            alpha += 1
            if alpha >= 3:
                return True
    return False


def index_structural_boundaries(text: str) -> StructuralIndex:
    """Run Tier-1 coarse structural scan once at C-regex speed.

    Detects ``CHAPTER``, ``SECTION``, ``PAGE``, and ``PARAGRAPH`` boundaries and
    tracks section heading offsets for O(log H) lookup via
    :meth:`StructuralIndex.heading_at`.
    """
    n = len(text)
    if n == 0:
        return StructuralIndex(
            text_len=0,
            positions=np.empty(0, dtype=np.int32),
            levels=np.empty(0, dtype=np.int8),
            heading_positions=(),
            heading_texts=(),
            heading_levels=(),
        )

    best_level_by_pos: dict[int, int] = {}
    headings_by_pos: dict[int, tuple[int, str]] = {}

    def _record_boundary(pos: int, level: int) -> None:
        if 0 < pos < n:
            prev = best_level_by_pos.get(pos)
            if prev is None or level < prev:
                best_level_by_pos[pos] = level

    def _record_heading(pos: int, level: int, raw: str) -> None:
        cleaned = _clean_heading_text(raw)
        if not cleaned:
            return
        prev = headings_by_pos.get(pos)
        if prev is None or level < prev[0]:
            headings_by_pos[pos] = (level, cleaned)

    # 1. Check offset 0 for an opening chapter/section/page header.
    m0 = _HEADING_AT_POS_RE.match(text, 0)
    if m0 is not None:
        kind0 = m0.lastgroup
        if kind0 == "chap":
            _record_heading(0, int(BoundaryLevel.CHAPTER), m0.group(0))
        elif kind0 == "sec" and _is_valid_section_match(m0.group(0)):
            _record_heading(0, int(BoundaryLevel.SECTION), m0.group(0))

    # 2. Fast memchr('\n')-anchored Tier-1 scan.
    if "\n" in text:
        for m in _TIER1_AFTER_NL_RE.finditer(text):
            kind = m.lastgroup
            if kind == "para":
                end_pos = m.end()
                if end_pos < n:
                    _record_boundary(end_pos, int(BoundaryLevel.PARAGRAPH))
                    # Check if a heading immediately follows the blank line(s).
                    hm = _HEADING_AT_POS_RE.match(text, end_pos)
                    if hm is not None:
                        hk = hm.lastgroup
                        if hk == "chap":
                            _record_boundary(end_pos, int(BoundaryLevel.CHAPTER))
                            _record_heading(end_pos, int(BoundaryLevel.CHAPTER), hm.group(0))
                        elif hk == "sec" and _is_valid_section_match(hm.group(0)):
                            _record_boundary(end_pos, int(BoundaryLevel.SECTION))
                            _record_heading(end_pos, int(BoundaryLevel.SECTION), hm.group(0))
                        elif hk == "page_hdr":
                            _record_boundary(end_pos, int(BoundaryLevel.PAGE))
            elif kind == "chap":
                line_start = m.start() + 1
                _record_boundary(line_start, int(BoundaryLevel.CHAPTER))
                _record_heading(line_start, int(BoundaryLevel.CHAPTER), text[line_start : m.end()])
            elif kind == "sec":
                line_start = m.start() + 1
                raw_sec = text[line_start : m.end()]
                if _is_valid_section_match(raw_sec):
                    _record_boundary(line_start, int(BoundaryLevel.SECTION))
                    _record_heading(line_start, int(BoundaryLevel.SECTION), raw_sec)
            elif kind == "page_hdr":
                line_start = m.start() + 1
                _record_boundary(line_start, int(BoundaryLevel.PAGE))
            elif kind == "hrule":
                end_pos = m.end()
                if end_pos < n and text[end_pos] == "\r":
                    end_pos += 1
                if end_pos < n and text[end_pos] == "\n":
                    end_pos += 1
                _record_boundary(end_pos, int(BoundaryLevel.PAGE))

    # 3. Form-feed page breaks (zero-cost guard when absent).
    if "\f" in text:
        pos = text.find("\f")
        while pos != -1:
            end_pos = pos + 1
            if end_pos < n and text[end_pos] == "\r":
                end_pos += 1
            if end_pos < n and text[end_pos] == "\n":
                end_pos += 1
            _record_boundary(end_pos, int(BoundaryLevel.PAGE))
            pos = text.find("\f", pos + 1)

    # 4. HTML <h1>..<h6> headings (zero-cost guard when absent).
    if "<h" in text or "<H" in text:
        for hm in _HTML_HEADING_RE.finditer(text):
            h_level_str = hm.group(1) or hm.group(3) or "3"
            h_num = int(h_level_str)
            b_lvl = int(BoundaryLevel.CHAPTER) if h_num <= 2 else int(BoundaryLevel.SECTION)
            start_pos = hm.start()
            _record_boundary(start_pos, b_lvl)
            inner = hm.group(2) if hm.group(2) is not None else hm.group(0)
            _record_heading(start_pos, b_lvl, inner)

    if best_level_by_pos:
        sorted_items = sorted(best_level_by_pos.items())
        positions = np.fromiter(
            (pos for pos, _ in sorted_items), dtype=np.int32, count=len(sorted_items)
        )
        levels = np.fromiter(
            (lvl for _, lvl in sorted_items), dtype=np.int8, count=len(sorted_items)
        )
    else:
        positions = np.empty(0, dtype=np.int32)
        levels = np.empty(0, dtype=np.int8)

    if headings_by_pos:
        sorted_h = sorted(headings_by_pos.items())
        h_pos = tuple(pos for pos, _ in sorted_h)
        h_lvls = tuple(lvl for _, (lvl, _) in sorted_h)
        h_txts = tuple(txt for _, (_, txt) in sorted_h)
    else:
        h_pos = ()
        h_lvls = ()
        h_txts = ()

    return StructuralIndex(
        text_len=n,
        positions=positions,
        levels=levels,
        heading_positions=h_pos,
        heading_texts=h_txts,
        heading_levels=h_lvls,
    )


# ---------------------------------------------------------------------------
# Single-Pass Token Offset Providers (zero heavy imports; pure duck-typing)
# ---------------------------------------------------------------------------


def _unwrap_hf_backend(tokenizer: Any) -> Any | None:
    """Return a fast HF Rust ``tokenizers.Tokenizer`` backend if present."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and callable(getattr(backend, "encode", None)):
        return backend
    if (
        callable(getattr(tokenizer, "encode", None))
        and callable(getattr(tokenizer, "encode_batch", None))
        and not hasattr(tokenizer, "decode_tokens_bytes")
        and not hasattr(tokenizer, "backend_tokenizer")
    ):
        return tokenizer
    return None


def _is_tiktoken_encoding(tokenizer: Any) -> bool:
    return callable(getattr(tokenizer, "decode_tokens_bytes", None)) and callable(
        getattr(tokenizer, "encode", None)
    )


def _index_from_hf_encoding(
    text_len: int,
    encoding: Any,
    count_fn: Callable[[str], int],
    backend_kind: str,
    batch_count_fn: Callable[[Sequence[str]], list[int]] | None = None,
) -> TokenOffsetIndex:
    offsets = encoding.offsets
    n_tok = len(offsets)
    if n_tok == 0:
        empty = np.empty(0, dtype=np.int32)
        return TokenOffsetIndex(
            text_len=text_len,
            tok_starts=empty,
            tok_ends=empty,
            total_tokens=0,
            backend_kind=backend_kind,
            _count_fn=count_fn,
            _batch_count_fn=batch_count_fn,
        )
    arr = np.asarray(offsets, dtype=np.int32)
    starts = np.ascontiguousarray(arr[:, 0])
    ends = np.ascontiguousarray(arr[:, 1])
    # Guard against any rare non-monotonic normalizer artifacts.
    if n_tok > 1:
        np.maximum.accumulate(starts, out=starts)
        np.maximum.accumulate(ends, out=ends)
    return TokenOffsetIndex(
        text_len=text_len,
        tok_starts=starts,
        tok_ends=ends,
        total_tokens=n_tok,
        backend_kind=backend_kind,
        _count_fn=count_fn,
        _batch_count_fn=batch_count_fn,
    )


def _index_from_tiktoken(text: str, tokenizer: Any) -> TokenOffsetIndex:
    n = len(text)

    def _count_fn(s: str) -> int:
        return len(tokenizer.encode(s, disallowed_special=()))

    if n == 0:
        empty = np.empty(0, dtype=np.int32)
        return TokenOffsetIndex(
            text_len=0,
            tok_starts=empty,
            tok_ends=empty,
            total_tokens=0,
            backend_kind="tiktoken",
            _count_fn=_count_fn,
        )

    token_ids = tokenizer.encode(text, disallowed_special=())
    n_tok = len(token_ids)
    if n_tok == 0:
        empty = np.empty(0, dtype=np.int32)
        return TokenOffsetIndex(
            text_len=n,
            tok_starts=empty,
            tok_ends=empty,
            total_tokens=0,
            backend_kind="tiktoken",
            _count_fn=_count_fn,
        )

    tok_bytes = tokenizer.decode_tokens_bytes(token_ids)
    byte_lens = np.fromiter((len(b) for b in tok_bytes), dtype=np.int32, count=n_tok)
    byte_ends = np.cumsum(byte_lens, dtype=np.int32)
    byte_starts = byte_ends - byte_lens

    if text.isascii():
        starts = np.clip(byte_starts, 0, n)
        ends = np.clip(byte_ends, 0, n)
    else:
        raw = np.frombuffer(text.encode("utf-8", errors="replace"), dtype=np.uint8)
        n_bytes = len(raw)
        if n_bytes == 0:
            starts = np.zeros(n_tok, dtype=np.int32)
            ends = np.zeros(n_tok, dtype=np.int32)
        else:
            is_lead = (raw & 0xC0) != 0x80
            byte_to_char_end = np.cumsum(is_lead, dtype=np.int32)
            byte_to_char_start = np.empty(n_bytes + 1, dtype=np.int32)
            byte_to_char_start[0] = 0
            byte_to_char_start[1:] = byte_to_char_end
            starts = byte_to_char_start[np.clip(byte_starts, 0, n_bytes)]
            ends = byte_to_char_end[np.clip(byte_ends - 1, 0, n_bytes - 1)]
            ends = np.where(byte_ends > 0, ends, 0).astype(np.int32, copy=False)

    return TokenOffsetIndex(
        text_len=n,
        tok_starts=starts,
        tok_ends=ends,
        total_tokens=n_tok,
        backend_kind="tiktoken",
        _count_fn=_count_fn,
    )


def build_token_offset_index(text: str, tokenizer: Any) -> TokenOffsetIndex:
    """Build a single-pass :class:`TokenOffsetIndex` for ``text``.

    Supports:
    - HuggingFace Rust ``tokenizers.Tokenizer`` and ``PreTrainedTokenizerFast``
      (unwraps ``.backend_tokenizer`` for zero-overhead Rust encoding).
    - ``tiktoken.Encoding`` (UTF-8 byte-to-char cumulative mapping in NumPy).
    - HF callable fast tokenizers supporting ``return_offsets_mapping=True``.
    - Custom/mock tokenizers exposing ``.encode(text)`` or callable ``fn(text)``.
    """
    if isinstance(tokenizer, TokenOffsetIndex):
        return tokenizer

    n = len(text)
    if tokenizer is None:
        raise ValueError("tokenizer is required when unit='tokens'")

    # 1. HuggingFace Rust tokenizers.Tokenizer or PreTrainedTokenizerFast
    hf_backend = _unwrap_hf_backend(tokenizer)
    if hf_backend is not None:
        def _hf_count(s: str) -> int:
            return len(hf_backend.encode(s, add_special_tokens=False).ids)

        hf_batch_fn: Callable[[Sequence[str]], list[int]] | None = None
        if callable(getattr(hf_backend, "encode_batch", None)):
            def _hf_batch_count(ss: Sequence[str]) -> list[int]:
                return [
                    len(e.ids)
                    for e in hf_backend.encode_batch(list(ss), add_special_tokens=False)
                ]

            hf_batch_fn = _hf_batch_count

        if n == 0:
            empty = np.empty(0, dtype=np.int32)
            return TokenOffsetIndex(
                text_len=0,
                tok_starts=empty,
                tok_ends=empty,
                total_tokens=0,
                backend_kind="hf_rust",
                _count_fn=_hf_count,
                _batch_count_fn=hf_batch_fn,
            )
        enc = hf_backend.encode(text, add_special_tokens=False)
        return _index_from_hf_encoding(n, enc, _hf_count, "hf_rust", hf_batch_fn)

    # 2. tiktoken.Encoding
    if _is_tiktoken_encoding(tokenizer):
        return _index_from_tiktoken(text, tokenizer)

    # 3. Direct HF callable supporting return_offsets_mapping=True
    if callable(tokenizer):
        try:
            out = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            if isinstance(out, Mapping) and "offset_mapping" in out:
                raw_offsets = list(out["offset_mapping"])

                def _call_count(s: str) -> int:
                    res = tokenizer(s, add_special_tokens=False)
                    if isinstance(res, Mapping) and "input_ids" in res:
                        return len(res["input_ids"])
                    return len(res)

                if not raw_offsets:
                    empty = np.empty(0, dtype=np.int32)
                    return TokenOffsetIndex(
                        text_len=n,
                        tok_starts=empty,
                        tok_ends=empty,
                        total_tokens=0,
                        backend_kind="hf_callable",
                        _count_fn=_call_count,
                    )
                arr = np.asarray(raw_offsets, dtype=np.int32)
                starts = np.ascontiguousarray(arr[:, 0])
                ends = np.ascontiguousarray(arr[:, 1])
                return TokenOffsetIndex(
                    text_len=n,
                    tok_starts=starts,
                    tok_ends=ends,
                    total_tokens=len(raw_offsets),
                    backend_kind="hf_callable",
                    _count_fn=_call_count,
                )
        except TypeError:
            pass

    # 4. Duck-typed custom / mock tokenizer with .encode() or callable
    if callable(getattr(tokenizer, "encode", None)):
        def _custom_encode(s: str) -> Any:
            try:
                return tokenizer.encode(s, add_special_tokens=False)
            except TypeError:
                return tokenizer.encode(s)

        enc_out = _custom_encode(text)
        if hasattr(enc_out, "offsets"):
            def _enc_count(s: str) -> int:
                r = _custom_encode(s)
                return len(r.ids) if hasattr(r, "ids") else len(r.offsets)

            return _index_from_hf_encoding(n, enc_out, _enc_count, "custom_offsets")

        def _seq_count(s: str) -> int:
            r = _custom_encode(s)
            return int(r) if isinstance(r, int) else len(r)

        total = int(enc_out) if isinstance(enc_out, int) else len(enc_out)
    elif callable(tokenizer):
        def _seq_count(s: str) -> int:
            r = tokenizer(s)
            return int(r) if isinstance(r, int) else len(r)

        total = _seq_count(text)
    else:
        raise TypeError(
            f"Unsupported tokenizer object of type {type(tokenizer).__name__}; "
            "expected HF tokenizers/PreTrainedTokenizerFast, tiktoken.Encoding, "
            "or a callable/object exposing .encode(text)."
        )

    if total <= 0 or n == 0:
        empty = np.empty(0, dtype=np.int32)
        return TokenOffsetIndex(
            text_len=n,
            tok_starts=empty,
            tok_ends=empty,
            total_tokens=0,
            backend_kind="custom_count",
            _count_fn=_seq_count,
        )

    # Distribute token ends proportionally across characters (strict verification
    # guarantees exact standalone token limits via _seq_count).
    edges = np.linspace(0, n, total + 1, dtype=np.float64)
    starts = np.floor(edges[:-1]).astype(np.int32)
    ends = np.ceil(edges[1:]).astype(np.int32)
    ends[-1] = n
    return TokenOffsetIndex(
        text_len=n,
        tok_starts=starts,
        tok_ends=ends,
        total_tokens=total,
        backend_kind="custom_count",
        _count_fn=_seq_count,
    )


def build_token_offset_indices_batch(
    texts: Sequence[str],
    tokenizer: Any,
) -> list[TokenOffsetIndex]:
    """Batch-build :class:`TokenOffsetIndex` objects, exploiting HF Rust Rayon ``encode_batch``."""
    text_list = list(texts)
    if not text_list:
        return []

    hf_backend = _unwrap_hf_backend(tokenizer)
    if hf_backend is not None and callable(getattr(hf_backend, "encode_batch", None)):
        def _hf_count(s: str) -> int:
            return len(hf_backend.encode(s, add_special_tokens=False).ids)

        def _hf_batch_count(ss: Sequence[str]) -> list[int]:
            return [
                len(e.ids)
                for e in hf_backend.encode_batch(list(ss), add_special_tokens=False)
            ]

        encodings = hf_backend.encode_batch(text_list, add_special_tokens=False)
        return [
            _index_from_hf_encoding(len(txt), enc, _hf_count, "hf_rust", _hf_batch_count)
            for txt, enc in zip(text_list, encodings)
        ]

    return [build_token_offset_index(txt, tokenizer) for txt in text_list]


# ---------------------------------------------------------------------------
# Unified Size Metric Abstraction (chars / approx_tokens / tokens)
# ---------------------------------------------------------------------------


class _SizeMetric:
    """Fast cumulative size oracle mapping char offsets -> unit counts."""

    __slots__ = (
        "text",
        "text_len",
        "unit",
        "token_index",
        "total_size",
        "chars_per_unit",
        "_utf8_prefix",
    )

    def __init__(
        self,
        text: str,
        unit: str,
        token_index: TokenOffsetIndex | None = None,
    ) -> None:
        self.text = text
        self.text_len = len(text)
        self.unit = unit
        self.token_index = token_index
        self._utf8_prefix: np.ndarray | None = None

        if unit == "chars":
            self.total_size = self.text_len
            self.chars_per_unit = 1.0
        elif unit == "approx_tokens":
            if self.text_len == 0:
                self.total_size = 0
                self.chars_per_unit = 4.0
            elif text.isascii():
                self.total_size = max(1, (self.text_len + 3) // 4)
                self.chars_per_unit = 4.0
            else:
                # Multilingual UTF-8 byte-based prefix sum:
                # ASCII=1B (~4 chars/tok), European/Cyrillic/Arabic=2B (~2 chars/tok),
                # CJK=3B (~1.33 chars/tok). Runs in pure C/NumPy at >2 GB/s!
                raw = np.frombuffer(text.encode("utf-8", errors="replace"), dtype=np.uint8)
                is_lead = (raw & 0xC0) != 0x80
                lead_positions = np.flatnonzero(is_lead).astype(np.int32)
                if len(lead_positions) == self.text_len:
                    prefix = np.empty(self.text_len + 1, dtype=np.int32)
                    prefix[:-1] = lead_positions
                    prefix[-1] = len(raw)
                    self._utf8_prefix = prefix
                    total_bytes = int(len(raw))
                else:
                    total_bytes = len(raw)
                self.total_size = max(1, (total_bytes + 3) // 4)
                self.chars_per_unit = max(1.0, self.text_len / max(1, self.total_size))
        elif unit == "tokens":
            if token_index is None:
                raise ValueError("token_index is required when unit='tokens'")
            self.total_size = int(token_index.total_tokens)
            self.chars_per_unit = (
                max(1.0, self.text_len / max(1, self.total_size))
                if self.text_len > 0
                else 4.0
            )
        else:
            raise ValueError(f"Unknown unit: {unit!r}")

    def cumulative_at(self, positions: np.ndarray | Sequence[int]) -> np.ndarray:
        """Return int32 cumulative size at each sorted char offset."""
        arr = np.asarray(positions, dtype=np.int32)
        if self.unit == "chars":
            return arr
        if self.unit == "approx_tokens":
            if self._utf8_prefix is not None:
                return ((self._utf8_prefix[arr] + 3) // 4).astype(np.int32, copy=False)
            return ((arr + 3) // 4).astype(np.int32, copy=False)
        assert self.token_index is not None
        return self.token_index.prefix_counts(arr)

    def prefix(self, char_pos: int) -> int:
        if char_pos <= 0:
            return 0
        if char_pos >= self.text_len:
            return self.total_size
        if self.unit == "chars":
            return int(char_pos)
        if self.unit == "approx_tokens":
            if self._utf8_prefix is not None:
                return int((int(self._utf8_prefix[char_pos]) + 3) // 4)
            return int((char_pos + 3) // 4)
        assert self.token_index is not None
        return self.token_index.count_prefix(char_pos)

    def span_size(self, start_char: int, end_char: int) -> int:
        if end_char <= start_char:
            return 0
        if self.unit == "chars":
            return int(end_char - start_char)
        if self.unit == "approx_tokens":
            if self._utf8_prefix is not None:
                n_bytes = int(self._utf8_prefix[end_char] - self._utf8_prefix[start_char])
                return max(1, (n_bytes + 3) // 4)
            return max(1, (end_char - start_char + 3) // 4)
        assert self.token_index is not None
        return max(
            0,
            self.token_index.count_prefix(end_char) - self.token_index.count_prefix(start_char),
        )

    def char_budget(self, unit_count: int) -> int:
        return max(1, int(round(unit_count * self.chars_per_unit)))

    def advance_char_for_units(self, start_char: int, max_units: int, limit_char: int) -> int:
        """Find largest char offset in ``(start_char, limit_char]`` with size <= ``max_units``."""
        if self.unit == "chars":
            return min(limit_char, start_char + max(1, int(max_units)))
        if self.unit == "tokens" and self.token_index is not None:
            cand = self.token_index.char_for_token_offset(start_char, max_units)
            return min(limit_char, max(start_char + 1, cand))
        if self._utf8_prefix is not None:
            target_bytes = int(self._utf8_prefix[start_char]) + max(1, int(max_units)) * 4
            idx = int(np.searchsorted(self._utf8_prefix, target_bytes, side="right")) - 1
            return min(limit_char, max(start_char + 1, idx))
        return min(limit_char, start_char + max(1, int(max_units)) * 4)

    def retreat_char_for_units(self, end_char: int, overlap_units: int, floor_char: int) -> int:
        """Find smallest char offset in ``[floor_char, end_char)`` within ``overlap_units``."""
        if overlap_units <= 0 or end_char <= floor_char:
            return end_char
        if self.unit == "chars":
            return max(floor_char, end_char - int(overlap_units))
        if self.unit == "tokens" and self.token_index is not None:
            end_tok = self.token_index.count_prefix(end_char)
            target_tok = max(0, end_tok - int(overlap_units))
            if target_tok == 0:
                return floor_char
            cand = int(self.token_index.tok_starts[min(target_tok, self.token_index.total_tokens - 1)])
            return max(floor_char, min(end_char, cand))
        if self._utf8_prefix is not None:
            target_bytes = max(0, int(self._utf8_prefix[end_char]) - int(overlap_units) * 4)
            idx = int(np.searchsorted(self._utf8_prefix, target_bytes, side="left"))
            return max(floor_char, min(end_char, idx))
        return max(floor_char, end_char - int(overlap_units) * 4)


# ---------------------------------------------------------------------------
# Tier-2 Lazy Local Refinement (abbreviation-aware multilingual + stride-probed)
# ---------------------------------------------------------------------------


def _is_sentence_boundary(text: str, match: re.Match[str], span_start: int) -> bool:
    """Return True if ``match`` is a true sentence end rather than an abbreviation."""
    m_start = match.start()
    if text[m_start] != ".":
        return True

    n = len(text)
    if m_start + 1 < n and text[m_start + 1] == ".":
        m_end = match.end()
        if m_end < n and text[m_end].islower():
            return False
        return True

    # C-speed backward space search instead of per-char Python isalnum loop.
    look_lo = m_start - 16 if m_start - 16 > span_start else span_start
    sp = text.rfind(" ", look_lo, m_start)
    if sp == -1:
        sp = text.rfind("\n", look_lo, m_start)
    token = text[sp + 1 : m_start] if sp != -1 else text[look_lo:m_start]
    if not token:
        return True
    # Strip any leading quotes/parens/brackets cleanly.
    if not token[0].isalnum():
        token = token.lstrip("\"'([{\u201c\u2018-\u2013\u2014\t")
        if not token:
            return True

    if len(token) == 1:
        return not token.isupper()

    low = token.lower()
    if low in _ABBREVIATIONS:
        return False

    if "." in token and _DOTTED_ACRONYM_RE.match(token + "."):
        return False

    if token.isdigit():
        m_end = match.end()
        if m_end < n and text[m_end].isdigit():
            return False

    return True


def _ends_with_sentence_punct(text: str, pos_before_nl: int, floor_pos: int) -> bool:
    """O(1) check whether a line ending at ``pos_before_nl`` closes a sentence."""
    i = pos_before_nl - 1
    if i < floor_pos:
        return False
    ch = text[i]
    if ch in _SENTENCE_END_CHARS:
        return True
    while i >= floor_pos and text[i] in " \t\r\"'’”)]":
        i -= 1
    return i >= floor_pos and text[i] in _SENTENCE_END_CHARS


def _refine_span_lines(
    text: str,
    start: int,
    end: int,
    stride_chars: int,
) -> list[tuple[int, int, float]]:
    """Return ``(pos, BoundaryLevel.LINE, bonus)`` candidates inside ``(start, end)``."""
    first_nl = text.find("\n", start, end)
    if first_nl == -1:
        return []

    out: list[tuple[int, int, float]] = []
    span_len = end - start

    # Moderate spans: collect every newline directly via C str.find.
    if stride_chars <= 1 or span_len <= stride_chars * 14:
        pos = first_nl
        while pos != -1:
            cut = pos + 1
            if cut < end:
                bonus = (
                    _SENTENCE_END_LINE_BONUS
                    if _ends_with_sentence_punct(text, pos, start)
                    else 0.0
                )
                out.append((cut, int(BoundaryLevel.LINE), bonus))
            pos = text.find("\n", pos + 1, end)
        return out

    # Huge spans (e.g. 1.5 MB single-newline manifestos): stride-probed str.find
    # touches only a tight band around each stride grid point (>1,500 MB/s),
    # preferring sentence-ending newlines inside each local window.
    step = max(64, int(stride_chars))
    half = min(160, max(40, step // 3))
    prev_cut = start
    g = start + step
    while g < end:
        win_lo = g - half if g - half > prev_cut + 1 else prev_cut + 1
        win_hi = g + half if g + half < end else end
        nl = text.find("\n", win_lo, win_hi)
        if nl != -1:
            best_cut = nl + 1
            best_bonus = (
                _SENTENCE_END_LINE_BONUS
                if _ends_with_sentence_punct(text, nl, prev_cut)
                else 0.0
            )
            if best_bonus == 0.0:
                # Inspect up to 2 nearby newlines to prefer a sentence-ending line break.
                nl2 = text.find("\n", nl + 1, win_hi)
                if nl2 != -1 and nl2 + 1 < end:
                    if _ends_with_sentence_punct(text, nl2, prev_cut):
                        best_cut = nl2 + 1
                        best_bonus = _SENTENCE_END_LINE_BONUS
                    else:
                        nl3 = text.find("\n", nl2 + 1, win_hi)
                        if nl3 != -1 and nl3 + 1 < end and _ends_with_sentence_punct(text, nl3, prev_cut):
                            best_cut = nl3 + 1
                            best_bonus = _SENTENCE_END_LINE_BONUS
            if best_cut < end:
                out.append((best_cut, int(BoundaryLevel.LINE), best_bonus))
                prev_cut = best_cut
                g = g + step if g + step > prev_cut + half else prev_cut + step
                continue
        # No newline in tight window; jump directly to the next newline in C.
        nl = text.find("\n", win_hi, end)
        if nl == -1:
            break
        cut = nl + 1
        if cut < end:
            bonus = (
                _SENTENCE_END_LINE_BONUS
                if _ends_with_sentence_punct(text, nl, prev_cut)
                else 0.0
            )
            out.append((cut, int(BoundaryLevel.LINE), bonus))
            prev_cut = cut
            g = cut + step
        else:
            break
    return out


def _refine_span_sentences(
    text: str,
    start: int,
    end: int,
    stride_chars: int,
) -> list[tuple[int, int, float]]:
    """Return abbreviation-aware ``(pos, BoundaryLevel.SENTENCE, 0.0)`` candidates."""
    out: list[tuple[int, int, float]] = []
    span_len = end - start

    if stride_chars <= 1 or span_len <= stride_chars * 14:
        for m in _SENTENCE_END_RE.finditer(text, start, end):
            cut = m.end()
            if start < cut < end and _is_sentence_boundary(text, m, start):
                out.append((cut, int(BoundaryLevel.SENTENCE), 0.0))
        return out

    # Tight-band stride probing: only regex-scan ~240 chars around each grid
    # point (stopping at the FIRST valid sentence end!), widening only if none
    # exists in the narrow probe window (>350 MB/s on 285 MB space-joined prose!).
    step = max(64, int(stride_chars))
    back = min(80, step // 4)
    fwd = min(200, step // 2)
    prev_cut = start
    g = start + step
    sent_search = _SENTENCE_END_RE.search
    while g < end:
        win_lo = g - back if g - back > prev_cut + 1 else prev_cut + 1
        win_hi = g + fwd if g + fwd < end else end
        found = -1
        cur = win_lo
        while cur < win_hi:
            m = sent_search(text, cur, win_hi)
            if m is None:
                break
            cut = m.end()
            if prev_cut < cut < end and _is_sentence_boundary(text, m, start):
                found = cut
                break
            cur = cut if cut > cur else cur + 1
        if found == -1 and win_hi < end:
            # Widen forward up to 4*step to find the next sentence boundary.
            wide_hi = g + step * 4 if g + step * 4 < end else end
            cur = win_hi
            while cur < wide_hi:
                m = sent_search(text, cur, wide_hi)
                if m is None:
                    break
                cut = m.end()
                if prev_cut < cut < end and _is_sentence_boundary(text, m, start):
                    found = cut
                    break
                cur = cut if cut > cur else cur + 1
        if found != -1:
            out.append((found, int(BoundaryLevel.SENTENCE), 0.0))
            prev_cut = found
            nxt_g = g + step
            g = nxt_g if nxt_g > prev_cut + back else prev_cut + step
        else:
            g += step * 4
    return out


def _refine_span_clauses(
    text: str,
    start: int,
    end: int,
    stride_chars: int,
) -> list[tuple[int, int, float]]:
    out: list[tuple[int, int, float]] = []
    span_len = end - start
    if stride_chars <= 1 or span_len <= stride_chars * 48:
        for m in _CLAUSE_END_RE.finditer(text, start, end):
            cut = m.end()
            if start < cut < end:
                out.append((cut, int(BoundaryLevel.CLAUSE), 0.0))
        return out

    step = max(64, int(stride_chars))
    half = min(256, max(48, step // 2))
    prev_cut = start
    g = start + step
    while g < end:
        win_lo = max(prev_cut + 1, g - half)
        win_hi = min(end, g + half)
        m = _CLAUSE_END_RE.search(text, win_lo, win_hi)
        if m is not None:
            cut = m.end()
            if prev_cut < cut < end:
                out.append((cut, int(BoundaryLevel.CLAUSE), 0.0))
                prev_cut = cut
                g = max(g + step, prev_cut + step // 2)
                continue
        g += step
    return out


def _refine_span_words(
    text: str,
    start: int,
    end: int,
    stride_chars: int,
) -> list[tuple[int, int, float]]:
    out: list[tuple[int, int, float]] = []
    step = max(32, int(stride_chars))
    prev_cut = start
    g = start + step
    while g < end:
        lo = max(prev_cut + 1, g - step // 2)
        hi = min(end, g + step // 2)
        sp = text.rfind(" ", lo, hi)
        if sp == -1:
            sp = text.rfind("\t", lo, hi)
        if sp != -1:
            cut = sp + 1
            while cut < end and text[cut] in " \t":
                cut += 1
            if prev_cut < cut < end:
                out.append((cut, int(BoundaryLevel.WORD), 0.0))
                prev_cut = cut
                g = max(g + step, prev_cut + step // 2)
                continue
        else:
            # Try scanning forward to the next space inside [hi, min(end, g + step*2))
            m = _WHITESPACE_RE.search(text, hi, min(end, g + step * 2))
            if m is not None and prev_cut < m.end() < end:
                out.append((m.end(), int(BoundaryLevel.WORD), 0.0))
                prev_cut = m.end()
                g = max(g + step, prev_cut + step // 2)
                continue
        g += step
    return out


def _safe_hard_cut(text: str, cut: int, start: int, end: int) -> int:
    """Avoid splitting inside a ``\\r\\n`` pair during hard fallback cuts."""
    if cut <= start:
        return min(end, start + 1)
    if cut >= end:
        return end
    if text[cut - 1] == "\r" and text[cut] == "\n":
        if cut - 1 > start:
            return cut - 1
        if cut + 1 < end:
            return cut + 1
    return cut


def _refine_span_hard(
    text: str,
    start: int,
    end: int,
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
) -> list[tuple[int, int, float]]:
    out: list[tuple[int, int, float]] = []
    # Choose evenly spaced hard cuts so unbreakable blobs also split cleanly
    # without creating a tiny orphan tail.
    span_units = metric.span_size(start, end)
    n_parts = max(2, int(math.ceil(span_units / max(1, max_size))))
    part_units = max(1, int(math.ceil(span_units / n_parts)))
    part_units = min(part_units, max_size)
    pos = start
    while pos < end and metric.span_size(pos, end) > max_size:
        nxt = metric.advance_char_for_units(pos, part_units, end)
        nxt = _safe_hard_cut(text, nxt, pos, end)
        if nxt <= pos:
            nxt = min(end, pos + 1)
        if nxt < end:
            out.append((nxt, int(BoundaryLevel.HARD), 0.0))
        pos = nxt
    return out


def _insert_candidates(
    candidates: dict[int, tuple[int, float]],
    new_items: Sequence[tuple[int, int, float]],
) -> None:
    for pos, lvl, bonus in new_items:
        existing = candidates.get(pos)
        if existing is None or lvl < existing[0] or (lvl == existing[0] and bonus > existing[1]):
            candidates[pos] = (lvl, bonus)


def _oversized_gaps(
    sorted_positions: list[int],
    metric: _SizeMetric,
    max_size: int,
) -> list[tuple[int, int]]:
    cum = metric.cumulative_at(sorted_positions)
    gaps: list[tuple[int, int]] = []
    for i in range(len(sorted_positions) - 1):
        if int(cum[i + 1] - cum[i]) > max_size:
            gaps.append((sorted_positions[i], sorted_positions[i + 1]))
    return gaps


def _build_candidates_for_span(
    text: str,
    span_start: int,
    span_end: int,
    struct_idx: StructuralIndex,
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
    *,
    hard_split_fallback: bool = True,
    force_min_density: bool = False,
) -> tuple[list[int], list[int], list[float]]:
    """Build two-tier sorted candidate boundaries for ``[span_start, span_end)``.

    Tier-1 boundaries inside ``(span_start, span_end)`` are inherited directly
    from ``struct_idx``. Tier-2 refinement runs lazily ONLY on individual sub-spans
    whose size exceeds ``max_size`` (or ``target_size`` when ``force_min_density``
    is set for lexical cohesion).
    """
    candidates: dict[int, tuple[int, float]] = {}

    # Seed from Tier-1 structural index slice inside (span_start, span_end).
    if len(struct_idx.positions) > 0:
        lo = int(np.searchsorted(struct_idx.positions, span_start, side="right"))
        hi = int(np.searchsorted(struct_idx.positions, span_end, side="left"))
        if hi > lo:
            sub_pos = struct_idx.positions[lo:hi].tolist()
            sub_lvl = struct_idx.levels[lo:hi].tolist()
            for p, lvl in zip(sub_pos, sub_lvl):
                candidates[int(p)] = (int(lvl), 0.0)

    target_chars = metric.char_budget(target_size)
    stride_chars = max(32, target_chars // 10)
    gap_limit = max(1, min(max_size, target_size // 3)) if force_min_density else max_size

    def _current_positions() -> list[int]:
        if not candidates:
            return [span_start, span_end]
        pts = sorted(candidates.keys())
        return [span_start, *pts, span_end]

    # Hierarchical Tier-2 refinement: LINE -> SENTENCE -> CLAUSE -> WORD -> HARD
    for refiner in (
        _refine_span_lines,
        _refine_span_sentences,
        _refine_span_clauses,
        _refine_span_words,
    ):
        pts = _current_positions()
        gaps = _oversized_gaps(pts, metric, gap_limit)
        if not gaps:
            break
        added = False
        for g_start, g_end in gaps:
            found = refiner(text, g_start, g_end, stride_chars)
            if found:
                _insert_candidates(candidates, found)
                added = True
        if not added and refiner is _refine_span_lines:
            continue

    # Final HARD fallback only on truly unbreakable spans > max_size.
    if hard_split_fallback:
        pts = _current_positions()
        gaps = _oversized_gaps(pts, metric, max_size)
        for g_start, g_end in gaps:
            found = _refine_span_hard(text, g_start, g_end, metric, target_size, max_size)
            if found:
                _insert_candidates(candidates, found)

    # Assemble sorted arrays including endpoints.
    sorted_inner = sorted(candidates.keys())
    positions = [span_start, *sorted_inner, span_end]
    levels = [int(BoundaryLevel.EOF)]
    bonuses = [0.0]
    for p in sorted_inner:
        lvl, bonus = candidates[p]
        levels.append(lvl)
        bonuses.append(bonus)
    levels.append(int(BoundaryLevel.EOF))
    bonuses.append(0.0)

    # Thin over-dense same-level interior candidates when B >> 16 * n_chunks
    # (never touches small/medium docs, never drops CHAPTER/SECTION/PAGE, and
    # preserves exact feasibility <= max_size!).
    if not force_min_density:
        positions, levels, bonuses = _thin_dense_candidates(
            positions, levels, bonuses, metric, target_size, max_size
        )

    return positions, levels, bonuses


def _thin_dense_candidates(
    positions: list[int],
    levels: list[int],
    bonuses: list[float],
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
) -> tuple[list[int], list[int], list[float]]:
    """Keep best structural candidate per ``target_size / 16`` quantum on dense docs."""
    m = len(positions) - 1
    if m <= 256:
        return positions, levels, bonuses

    cum = metric.cumulative_at(positions)
    total_units = int(cum[-1] - cum[0])
    est_chunks = max(1.0, total_units / max(1, target_size))
    if m <= int(est_chunks * 12):
        return positions, levels, bonuses

    quantum = max(1, target_size // 10)
    keep_pos = [positions[0]]
    keep_lvl = [levels[0]]
    keep_bon = [bonuses[0]]

    last_kept_s = int(cum[0])
    best_idx = -1
    best_key = (999, 0.0, 0)

    for i in range(1, m):
        si = int(cum[i])
        lvl = levels[i]
        # Always preserve major structural landmarks (CHAPTER, SECTION, PAGE).
        if lvl <= int(BoundaryLevel.PAGE):
            if best_idx != -1:
                keep_pos.append(positions[best_idx])
                keep_lvl.append(levels[best_idx])
                keep_bon.append(bonuses[best_idx])
                best_idx = -1
                best_key = (999, 0.0, 0)
            keep_pos.append(positions[i])
            keep_lvl.append(lvl)
            keep_bon.append(bonuses[i])
            last_kept_s = si
            continue

        # Flush current quantum bucket if advancing past quantum or approaching max_size.
        if best_idx != -1 and (
            si - last_kept_s >= quantum or int(cum[i + 1]) - last_kept_s > max_size
        ):
            keep_pos.append(positions[best_idx])
            keep_lvl.append(levels[best_idx])
            keep_bon.append(bonuses[best_idx])
            last_kept_s = int(cum[best_idx])
            best_idx = -1
            best_key = (999, 0.0, 0)

        key = (lvl, -bonuses[i], abs((si - last_kept_s) - quantum))
        if best_idx == -1 or key < best_key:
            best_idx = i
            best_key = key

    if best_idx != -1:
        keep_pos.append(positions[best_idx])
        keep_lvl.append(levels[best_idx])
        keep_bon.append(bonuses[best_idx])

    keep_pos.append(positions[-1])
    keep_lvl.append(levels[-1])
    keep_bon.append(bonuses[-1])
    return keep_pos, keep_lvl, keep_bon


# ---------------------------------------------------------------------------
# Atomic Span Candidate Builder (zero mid-span splits!)
# ---------------------------------------------------------------------------


def _normalize_atomic_spans(
    text_len: int,
    atomic_spans: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for raw_s, raw_e in atomic_spans:
        s = int(raw_s)
        e = int(raw_e)
        if s < 0 or e < s or e > text_len:
            raise ValueError(
                f"atomic span ({s}, {e}) out of bounds for text of length {text_len}"
            )
        spans.append((s, e))
    # Verify non-decreasing / non-overlapping order (sort if slightly unsorted,
    # reject genuine overlaps).
    for i in range(1, len(spans)):
        if spans[i][0] < spans[i - 1][1]:
            if spans[i][0] < spans[i - 1][0]:
                spans.sort()
                break
            raise ValueError(
                f"overlapping atomic spans: {spans[i - 1]} and {spans[i]}"
            )
    for i in range(1, len(spans)):
        if spans[i][0] < spans[i - 1][1]:
            raise ValueError(f"overlapping atomic spans: {spans[i - 1]} and {spans[i]}")
    return spans


def _build_atomic_candidates(
    text: str,
    spans: list[tuple[int, int]],
    struct_idx: StructuralIndex,
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
    *,
    allow_thinning: bool = True,
) -> tuple[list[int], list[int], list[float]]:
    """Build candidate split offsets strictly from atomic-span boundaries.

    Intersects inter-span gaps ``[e_k, s_{k+1}]`` with Tier-1 structural
    boundaries (and newline / sentence-punctuation checks) so headings and
    paragraph breaks between atomic spans keep priority over mid-sentence cuts.
    """
    n = len(text)
    if not spans:
        return [0, n], [int(BoundaryLevel.EOF), int(BoundaryLevel.EOF)], [0.0, 0.0]

    s_pos = struct_idx.positions
    s_lvl = struct_idx.levels
    n_struct = len(s_pos)
    si = 0

    positions: list[int] = [0]
    levels: list[int] = [int(BoundaryLevel.EOF)]
    bonuses: list[float] = [0.0]

    # Optional leading preamble before first span.
    if spans[0][0] > 0:
        first_s = spans[0][0]
        lvl = int(BoundaryLevel.ATOMIC)
        while si < n_struct and int(s_pos[si]) < first_s:
            si += 1
        if si < n_struct and int(s_pos[si]) == first_s:
            lvl = int(s_lvl[si])
        positions.append(first_s)
        levels.append(lvl)
        bonuses.append(0.0)

    # Inter-span boundaries: split at s_{k+1} so chunk k+1 starts cleanly on
    # span k+1 with zero leading separator space and exact lossless coverage.
    for k in range(len(spans) - 1):
        ek = spans[k][1]
        sk1 = spans[k + 1][0]
        if sk1 <= positions[-1] or sk1 >= n:
            continue

        lvl = int(BoundaryLevel.ATOMIC)
        bonus = 0.0

        # Advance structural pointer into [ek, sk1].
        while si < n_struct and int(s_pos[si]) < ek:
            si += 1
        j = si
        while j < n_struct and int(s_pos[j]) <= sk1:
            cand_lvl = int(s_lvl[j])
            if cand_lvl < lvl:
                lvl = cand_lvl
            j += 1

        if lvl == int(BoundaryLevel.ATOMIC):
            if sk1 > ek and "\n" in text[ek:sk1]:
                lvl = int(BoundaryLevel.LINE)
                if _ends_with_sentence_punct(text, ek, spans[k][0]):
                    bonus = _SENTENCE_END_LINE_BONUS
            elif ek > spans[k][0] and _ends_with_sentence_punct(text, ek, spans[k][0]):
                lvl = int(BoundaryLevel.SENTENCE)

        positions.append(sk1)
        levels.append(lvl)
        bonuses.append(bonus)

    positions.append(n)
    levels.append(int(BoundaryLevel.EOF))
    bonuses.append(0.0)

    if allow_thinning:
        positions, levels, bonuses = _thin_dense_candidates(
            positions, levels, bonuses, metric, target_size, max_size
        )

    return positions, levels, bonuses


# ---------------------------------------------------------------------------
# Algorithm 1: Knuth-Plass Optimal Dynamic Programming (balanced_dp)
# ---------------------------------------------------------------------------


def _solve_balanced_dp(
    positions: list[int],
    levels: list[int],
    bonuses: list[float],
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
    min_size: int,
    config: ChunkingConfig,
    extra_penalties: Sequence[float] | None = None,
) -> list[tuple[int, int, BoundaryLevel]]:
    m = len(positions) - 1
    if m <= 0:
        return []
    if m == 1:
        return [(positions[0], positions[1], BoundaryLevel.EOF)]

    cum = metric.cumulative_at(positions).tolist()
    base_s = cum[0]
    total_units = cum[m] - base_s
    if total_units <= max_size:
        return [(positions[0], positions[m], BoundaryLevel.EOF)]

    respect_headings = bool(config.respect_headings)
    alpha = float(config.balance_weight)
    beta = float(config.boundary_weight)
    T = float(max(1, target_size))
    U = float(max(1, max_size))
    M_min = float(max(1, min_size))
    inv_T = 1.0 / T
    inv_min = 1.0 / M_min

    # Precompute per-boundary penalty list once.
    pen_lookup = _BASE_BOUNDARY_PENALTIES
    para_pen = pen_lookup[int(BoundaryLevel.PARAGRAPH)]
    penalties = [0.0] * (m + 1)
    for i in range(1, m):
        lvl = levels[i]
        p = pen_lookup.get(lvl, 0.25)
        if not respect_headings and lvl <= int(BoundaryLevel.SECTION):
            p = para_pen
        p = max(0.0, p - bonuses[i])
        if extra_penalties is not None:
            p += float(extra_penalties[i])
        penalties[i] = beta * p
    penalties[m] = 0.0

    inf = math.inf
    dp = [inf] * (m + 1)
    prev = [0] * (m + 1)
    dp[0] = 0.0

    # Pre-normalize cumulative sizes by 1/T so the hot DP loop avoids division/scaling,
    # and track hi_min so the common seg >= M_min branch runs branch-free!
    s_norm = [float(x) * inv_T for x in cum]
    lo = 0
    hi_min = 0
    for i in range(1, m + 1):
        si = cum[i]
        while lo < i - 1 and (si - cum[lo]) > U:
            lo += 1
        while hi_min < i and (si - cum[hi_min]) >= M_min:
            hi_min += 1

        best_cost = inf
        best_j = i - 1
        s_i_minus_1 = s_norm[i] - 1.0

        # Branch-free interior loop for normal-sized segments (seg >= M_min).
        split_j = hi_min if hi_min > lo else lo
        for j in range(lo, split_j):
            diff = s_i_minus_1 - s_norm[j]
            c = dp[j] + alpha * (diff * diff)
            if c < best_cost:
                best_cost = c
                best_j = j

        # Undersize / orphan-tail loop only for short trailing predecessors (seg < M_min).
        is_last = i == m
        for j in range(split_j, i):
            seg = float(si - cum[j])
            diff = s_i_minus_1 - s_norm[j]
            c = dp[j] + alpha * (diff * diff)
            if seg < M_min and (j > 0 or not is_last):
                under = (M_min - seg) * inv_min
                c += alpha * (1.5 * under * under + 0.35 * under)
            if c < best_cost:
                best_cost = c
                best_j = j

        dp[i] = best_cost + penalties[i]
        prev[i] = best_j

    # Backtrack optimal cut indices.
    cuts: list[int] = []
    cur = m
    while cur > 0:
        cuts.append(cur)
        nxt = prev[cur]
        if nxt >= cur:
            nxt = cur - 1
        cur = nxt
    cuts.reverse()

    out: list[tuple[int, int, BoundaryLevel]] = []
    start_idx = 0
    for end_idx in cuts:
        lvl_code = levels[end_idx] if end_idx < m else int(BoundaryLevel.EOF)
        out.append((positions[start_idx], positions[end_idx], BoundaryLevel(lvl_code)))
        start_idx = end_idx
    return out


# ---------------------------------------------------------------------------
# Algorithm 2: Priority-Snapping Binary Search (greedy_hierarchy)
# ---------------------------------------------------------------------------


def _find_local_window_boundary(
    text: str,
    start: int,
    end: int,
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
    min_size: int,
    hard_split_fallback: bool,
) -> tuple[int, BoundaryLevel]:
    """On-demand Tier-2 probe inside ``[start + min, start + max]`` for greedy mode."""
    lo_char = metric.advance_char_for_units(start, min_size, end)
    hi_char = metric.advance_char_for_units(start, max_size, end)
    tgt_char = metric.advance_char_for_units(start, target_size, hi_char)
    if hi_char <= start:
        hi_char = min(end, start + 1)
    if lo_char >= hi_char:
        lo_char = start + 1

    # 1. LINE ('\n') closest to tgt_char inside [lo_char, hi_char)
    # Prefer sentence-ending newlines when available near target!
    nl_right = text.find("\n", max(lo_char, tgt_char - 1), hi_char)
    nl_left = text.rfind("\n", lo_char, min(hi_char, tgt_char + 1))
    line_cands: list[tuple[int, int, float]] = []
    for nl in (nl_left, nl_right):
        if nl != -1 and start < nl + 1 <= hi_char:
            bonus = (
                _SENTENCE_END_LINE_BONUS
                if _ends_with_sentence_punct(text, nl, start)
                else 0.0
            )
            line_cands.append((nl + 1, int(BoundaryLevel.LINE), bonus))
    if line_cands:
        # Also check 2 neighbors near tgt_char for a sentence-ending newline.
        if nl_left != -1 and line_cands[0][2] == 0.0:
            probe_lo = max(lo_char, nl_left - 512)
            probe_hi = min(hi_char, (nl_right if nl_right != -1 else tgt_char) + 512)
            p = text.find("\n", probe_lo, probe_hi)
            checked = 0
            while p != -1 and checked < 12:
                if start < p + 1 <= hi_char and _ends_with_sentence_punct(text, p, start):
                    line_cands.append((p + 1, int(BoundaryLevel.LINE), _SENTENCE_END_LINE_BONUS))
                p = text.find("\n", p + 1, probe_hi)
                checked += 1
        best_cut, _, _ = min(
            line_cands, key=lambda item: (-item[2], abs(item[0] - tgt_char))
        )
        return best_cut, BoundaryLevel.LINE

    # 2. SENTENCE inside [lo_char, hi_char] (probe narrow band near target first!)
    band = min(1024, max(256, (hi_char - lo_char) // 3))
    for scan_lo, scan_hi in (
        (max(lo_char, tgt_char - band), min(hi_char, tgt_char + band)),
        (lo_char, hi_char),
    ):
        best_sent = -1
        best_dist = end + 1
        for m in _SENTENCE_END_RE.finditer(text, scan_lo, scan_hi):
            cut = m.end()
            if start < cut <= hi_char and _is_sentence_boundary(text, m, start):
                dist = abs(cut - tgt_char)
                if dist < best_dist:
                    best_sent = cut
                    best_dist = dist
        if best_sent != -1:
            return best_sent, BoundaryLevel.SENTENCE

    # 3. CLAUSE inside [lo_char, hi_char]
    best_clause = -1
    best_dist = end + 1
    for m in _CLAUSE_END_RE.finditer(text, lo_char, hi_char):
        cut = m.end()
        if start < cut <= hi_char:
            dist = abs(cut - tgt_char)
            if dist < best_dist:
                best_clause = cut
                best_dist = dist
    if best_clause != -1:
        return best_clause, BoundaryLevel.CLAUSE

    # 4. WORD inside [lo_char, hi_char]
    sp_l = text.rfind(" ", lo_char, min(hi_char, tgt_char + 1))
    sp_r = text.find(" ", max(lo_char, tgt_char), hi_char)
    word_cands: list[int] = []
    for sp in (sp_l, sp_r):
        if sp != -1:
            cut = sp + 1
            while cut < hi_char and text[cut] in " \t":
                cut += 1
            if start < cut <= hi_char:
                word_cands.append(cut)
    if word_cands:
        best_word = min(word_cands, key=lambda c: abs(c - tgt_char))
        return best_word, BoundaryLevel.WORD

    # 5. HARD fallback
    if hard_split_fallback:
        return _safe_hard_cut(text, hi_char, start, end), BoundaryLevel.HARD
    return end, BoundaryLevel.EOF


def _solve_greedy_hierarchy(
    text: str,
    struct_idx: StructuralIndex,
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
    min_size: int,
    config: ChunkingConfig,
    atomic_candidates: tuple[list[int], list[int], list[float]] | None = None,
) -> list[tuple[int, int, BoundaryLevel]]:
    n = len(text)
    if n == 0:
        return []
    if metric.total_size <= max_size:
        return [(0, n, BoundaryLevel.EOF)]

    respect_headings = bool(config.respect_headings)

    if atomic_candidates is not None:
        positions, levels, _ = atomic_candidates
        cum = metric.cumulative_at(positions).tolist()
        m = len(positions) - 1
        out: list[tuple[int, int, BoundaryLevel]] = []
        idx = 0
        while idx < m:
            s0 = cum[idx]
            if cum[m] - s0 <= max_size:
                out.append((positions[idx], positions[m], BoundaryLevel.EOF))
                break
            hi_idx = bisect.bisect_right(cum, s0 + max_size, idx + 1, m + 1) - 1
            if hi_idx <= idx:
                # Single atomic span exceeds max_size: keep it intact!
                hi_idx = idx + 1
                lvl = BoundaryLevel(levels[hi_idx]) if hi_idx < m else BoundaryLevel.EOF
                out.append((positions[idx], positions[hi_idx], lvl))
                idx = hi_idx
                continue
            lo_idx = bisect.bisect_left(cum, s0 + min_size, idx + 1, hi_idx + 1)
            if lo_idx > hi_idx:
                lo_idx = idx + 1
            best_k = hi_idx
            best_key = (999, 10**12)
            for k in range(lo_idx, hi_idx + 1):
                lvl_code = levels[k]
                eff_lvl = (
                    int(BoundaryLevel.PARAGRAPH)
                    if (not respect_headings and lvl_code <= int(BoundaryLevel.SECTION))
                    else lvl_code
                )
                key = (eff_lvl, abs((cum[k] - s0) - target_size))
                if key < best_key:
                    best_key = key
                    best_k = k
            lvl = BoundaryLevel(levels[best_k]) if best_k < m else BoundaryLevel.EOF
            out.append((positions[idx], positions[best_k], lvl))
            idx = best_k
        return out

    # Non-atomic fast path: binary search Tier-1 boundaries first; probe Tier-2
    # on demand ONLY inside windows lacking a Tier-1 boundary!
    t1_pos = struct_idx.positions.tolist()
    t1_lvl = struct_idx.levels.tolist()
    t1_cum = metric.cumulative_at(struct_idx.positions).tolist() if t1_pos else []
    n_t1 = len(t1_pos)

    out = []
    pos = 0
    while pos < n:
        s0 = metric.prefix(pos)
        if metric.total_size - s0 <= max_size:
            out.append((pos, n, BoundaryLevel.EOF))
            break

        # Search Tier-1 boundaries inside [s0 + min_size, s0 + max_size].
        chosen_pos = -1
        chosen_lvl = BoundaryLevel.EOF
        if n_t1 > 0:
            lo_i = bisect.bisect_left(t1_cum, s0 + min_size)
            hi_i = bisect.bisect_right(t1_cum, s0 + max_size)
            best_key = (999, 10**12)
            for i in range(lo_i, hi_i):
                p_i = t1_pos[i]
                if p_i <= pos:
                    continue
                lvl_code = t1_lvl[i]
                eff_lvl = (
                    int(BoundaryLevel.PARAGRAPH)
                    if (not respect_headings and lvl_code <= int(BoundaryLevel.SECTION))
                    else lvl_code
                )
                key = (eff_lvl, abs((t1_cum[i] - s0) - target_size))
                if key < best_key:
                    best_key = key
                    chosen_pos = p_i
                    chosen_lvl = BoundaryLevel(lvl_code)

        if chosen_pos == -1:
            chosen_pos, chosen_lvl = _find_local_window_boundary(
                text,
                pos,
                n,
                metric,
                target_size,
                max_size,
                min_size,
                config.hard_split_fallback,
            )

        if chosen_pos <= pos:
            chosen_pos = min(n, pos + 1)
            chosen_lvl = BoundaryLevel.HARD

        if chosen_pos >= n:
            out.append((pos, n, BoundaryLevel.EOF))
            break
        out.append((pos, chosen_pos, chosen_lvl))
        pos = chosen_pos
    return out


# ---------------------------------------------------------------------------
# Algorithm 3: Chapter/Section-First (structure_aligned)
# ---------------------------------------------------------------------------


def _solve_structure_aligned(
    text: str,
    struct_idx: StructuralIndex,
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
    min_size: int,
    config: ChunkingConfig,
    atomic_spans: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int, BoundaryLevel]]:
    n = len(text)
    if n == 0:
        return []

    # Collect major structural split points {CHAPTER, SECTION, PAGE}.
    major_pts: list[tuple[int, int]] = []
    if len(struct_idx.positions) > 0:
        for p, lvl in zip(struct_idx.positions.tolist(), struct_idx.levels.tolist()):
            if int(lvl) <= int(BoundaryLevel.PAGE):
                major_pts.append((int(p), int(lvl)))

    # If atomic_spans are supplied, snap/filter major splits strictly to atomic boundaries.
    if atomic_spans is not None:
        a_pos, a_lvl, a_bon = _build_atomic_candidates(
            text, atomic_spans, struct_idx, metric, target_size, max_size, allow_thinning=False
        )
        major_pts = [
            (a_pos[i], a_lvl[i])
            for i in range(1, len(a_pos) - 1)
            if a_lvl[i] <= int(BoundaryLevel.PAGE)
        ]
        if not major_pts:
            # No major boundaries align with atomic spans -> balanced_dp over atomic spans.
            t_pos, t_lvl, t_bon = _thin_dense_candidates(
                a_pos, a_lvl, a_bon, metric, target_size, max_size
            )
            return _solve_balanced_dp(
                t_pos, t_lvl, t_bon, metric, target_size, max_size, min_size, config
            )

    if not major_pts:
        positions, levels, bonuses = _build_candidates_for_span(
            text,
            0,
            n,
            struct_idx,
            metric,
            target_size,
            max_size,
            hard_split_fallback=config.hard_split_fallback,
        )
        return _solve_balanced_dp(
            positions, levels, bonuses, metric, target_size, max_size, min_size, config
        )

    # Build raw sections: (start, end, start_level, end_level).
    sections: list[tuple[int, int, int, int]] = []
    prev_p = 0
    prev_start_lvl = int(BoundaryLevel.CHAPTER)
    for p, lvl in major_pts:
        if p > prev_p:
            sections.append((prev_p, p, prev_start_lvl, lvl))
            prev_p = p
            prev_start_lvl = lvl
    if prev_p < n:
        sections.append((prev_p, n, prev_start_lvl, int(BoundaryLevel.EOF)))

    # Never strand a bare heading line (e.g. "# Chapter 1\n" immediately followed
    # by "### Section 1.1\nBody...") as a bodyless stub chunk.
    if len(sections) > 1:
        attached: list[tuple[int, int, int, int]] = []
        i = 0
        while i < len(sections):
            sec_s, sec_e, sec_slvl, sec_elvl = sections[i]
            if (
                i + 1 < len(sections)
                and sec_slvl <= int(BoundaryLevel.SECTION)
                and sections[i + 1][2] > sec_slvl
                and "\n" not in text[sec_s:sec_e].strip()
            ):
                nxt_s, nxt_e, _, nxt_elvl = sections[i + 1]
                attached.append((sec_s, nxt_e, sec_slvl, nxt_elvl))
                i += 2
            else:
                attached.append(sections[i])
                i += 1
        sections = attached

    # Coalesce consecutive small sections within the same chapter when enabled.
    if config.merge_small_sections and len(sections) > 1:
        merged: list[tuple[int, int, int, int]] = [sections[0]]
        for sec in sections[1:]:
            cur_s, cur_e, cur_slvl, cur_elvl = merged[-1]
            nxt_s, nxt_e, nxt_slvl, nxt_elvl = sec
            # Never merge across a CHAPTER boundary when respect_headings=True.
            if config.respect_headings and nxt_slvl == int(BoundaryLevel.CHAPTER):
                merged.append(sec)
                continue
            combined_size = metric.span_size(cur_s, nxt_e)
            cur_size = metric.span_size(cur_s, cur_e)
            nxt_size = metric.span_size(nxt_s, nxt_e)
            if combined_size <= target_size or (
                combined_size <= max_size and (cur_size < min_size or nxt_size < min_size)
            ):
                merged[-1] = (cur_s, nxt_e, cur_slvl, nxt_elvl)
            else:
                merged.append(sec)
        sections = merged

    # Emit sections directly when <= max_size, or split oversized ones via balanced_dp.
    out: list[tuple[int, int, BoundaryLevel]] = []
    for sec_s, sec_e, _, sec_elvl in sections:
        if metric.span_size(sec_s, sec_e) <= max_size:
            out.append((sec_s, sec_e, BoundaryLevel(sec_elvl)))
        elif atomic_spans is not None:
            sub_spans = [sp for sp in atomic_spans if sp[0] >= sec_s and sp[1] <= sec_e]
            if not sub_spans:
                out.append((sec_s, sec_e, BoundaryLevel(sec_elvl)))
            else:
                # Build local atomic candidates restricted to [sec_s, sec_e].
                sub_pos = [sec_s]
                sub_lvl = [int(BoundaryLevel.EOF)]
                sub_bon = [0.0]
                for k in range(len(sub_spans) - 1):
                    ek = sub_spans[k][1]
                    sk1 = sub_spans[k + 1][0]
                    if sec_s < sk1 < sec_e and sk1 > sub_pos[-1]:
                        lvl_c = int(BoundaryLevel.ATOMIC)
                        bon_c = 0.0
                        if sk1 > ek and "\n" in text[ek:sk1]:
                            lvl_c = int(BoundaryLevel.LINE)
                            if _ends_with_sentence_punct(text, ek, sub_spans[k][0]):
                                bon_c = _SENTENCE_END_LINE_BONUS
                        elif ek > sub_spans[k][0] and _ends_with_sentence_punct(
                            text, ek, sub_spans[k][0]
                        ):
                            lvl_c = int(BoundaryLevel.SENTENCE)
                        sub_pos.append(sk1)
                        sub_lvl.append(lvl_c)
                        sub_bon.append(bon_c)
                sub_pos.append(sec_e)
                sub_lvl.append(sec_elvl)
                sub_bon.append(0.0)
                sub_pos, sub_lvl, sub_bon = _thin_dense_candidates(
                    sub_pos, sub_lvl, sub_bon, metric, target_size, max_size
                )
                sub_chunks = _solve_balanced_dp(
                    sub_pos, sub_lvl, sub_bon, metric, target_size, max_size, min_size, config
                )
                if sub_chunks:
                    last_s, last_e, _ = sub_chunks[-1]
                    sub_chunks[-1] = (last_s, last_e, BoundaryLevel(sec_elvl))
                out.extend(sub_chunks)
        else:
            sub_pos, sub_lvl, sub_bon = _build_candidates_for_span(
                text,
                sec_s,
                sec_e,
                struct_idx,
                metric,
                target_size,
                max_size,
                hard_split_fallback=config.hard_split_fallback,
            )
            sub_chunks = _solve_balanced_dp(
                sub_pos, sub_lvl, sub_bon, metric, target_size, max_size, min_size, config
            )
            if sub_chunks:
                last_s, last_e, _ = sub_chunks[-1]
                sub_chunks[-1] = (last_s, last_e, BoundaryLevel(sec_elvl))
            out.extend(sub_chunks)

    return out


# ---------------------------------------------------------------------------
# Algorithm 4: Pure-NumPy Hearst TextTiling + DP (lexical_cohesion)
# ---------------------------------------------------------------------------


def _compute_cohesion_penalties(
    text: str,
    positions: list[int],
    *,
    buckets: int,
    window: int,
    cohesion_weight: float,
) -> list[float]:
    """Compute Hearst (1997) TextTiling depth scores as DP boundary penalties.

    Uses deterministic ``zlib.crc32`` feature hashing into ``buckets`` columns
    and TF-IDF weighted sliding-window cosine similarity across ``window`` blocks.
    Returns a per-boundary non-negative penalty aligned with ``positions``:
    strong topic-shift valleys receive penalty ``0.0``, while high-cohesion
    mid-topic boundaries receive up to ``0.45 * cohesion_weight``.
    """
    n_blocks = len(positions) - 1
    penalties = [0.0] * (n_blocks + 1)
    if n_blocks < 3 or cohesion_weight <= 0.0:
        return penalties

    d = int(buckets)
    x = np.zeros((n_blocks, d), dtype=np.float32)
    hash_cache: dict[str, int] = {}
    word_findall = _COHESION_WORD_RE.findall
    crc32 = zlib.crc32

    for k in range(n_blocks):
        seg = text[positions[k] : positions[k + 1]]
        if not seg:
            continue
        # For very wide blocks, sampling the opening & closing edges captures
        # adjacent-boundary topic shifts without scanning redundant interior words.
        if len(seg) > 1600:
            seg = seg[:800] + " " + seg[-800:]
        counts = Counter(word_findall(seg.lower()))
        row = x[k]
        for tok, cnt in counts.items():
            b = hash_cache.get(tok)
            if b is None:
                b = crc32(tok.encode("utf-8")) % d
                hash_cache[tok] = b
            row[b] += float(cnt)

    # Sublinear TF + smooth IDF across blocks (zero-stopword multilingual weighting).
    np.log1p(x, out=x)
    df = np.count_nonzero(x > 0.0, axis=0).astype(np.float32)
    idf = np.log((float(n_blocks) + 1.0) / (df + 1.0)) + 1.0
    x *= idf

    # Vectorized sliding-window cosine similarities for every interior gap g = 1..n_blocks-1.
    prefix = np.zeros((n_blocks + 1, d), dtype=np.float32)
    np.cumsum(x, axis=0, out=prefix[1:])

    g_idx = np.arange(1, n_blocks, dtype=np.int32)
    w = int(window)
    left_idx = np.maximum(0, g_idx - w)
    right_idx = np.minimum(n_blocks, g_idx + w)

    left_vecs = prefix[g_idx] - prefix[left_idx]
    right_vecs = prefix[right_idx] - prefix[g_idx]

    dots = np.sum(left_vecs * right_vecs, axis=1)
    norms = np.linalg.norm(left_vecs, axis=1) * np.linalg.norm(right_vecs, axis=1)
    sim = np.where(norms > 1e-12, dots / np.maximum(norms, 1e-12), 0.0)

    # Hearst depth score at each gap: (left_peak - sim[g]) + (right_peak - sim[g]).
    n_gaps = len(sim)
    depth = np.zeros(n_gaps, dtype=np.float32)
    for g in range(n_gaps):
        s_g = float(sim[g])
        lp = s_g
        l = g
        while l > 0 and float(sim[l - 1]) >= lp:
            l -= 1
            lp = float(sim[l])
        rp = s_g
        r = g
        while r < n_gaps - 1 and float(sim[r + 1]) >= rp:
            r += 1
            rp = float(sim[r])
        depth[g] = (lp - s_g) + (rp - s_g)

    max_depth = float(depth.max()) if n_gaps > 0 else 0.0
    if max_depth <= 1e-4:
        return penalties

    # Smoothly scale strength when depth signal is real, avoiding distortion on flat text.
    strength = min(1.0, max_depth / 0.25)
    norm_depth = np.clip(depth / max(0.15, max_depth), 0.0, 1.0)
    scale = float(cohesion_weight) * 0.45 * strength

    for g in range(n_gaps):
        penalties[g + 1] = float(scale * (1.0 - float(norm_depth[g])))
    return penalties


def _solve_lexical_cohesion(
    text: str,
    struct_idx: StructuralIndex,
    metric: _SizeMetric,
    target_size: int,
    max_size: int,
    min_size: int,
    config: ChunkingConfig,
    atomic_candidates: tuple[list[int], list[int], list[float]] | None = None,
) -> list[tuple[int, int, BoundaryLevel]]:
    n = len(text)
    if n == 0:
        return []
    if metric.total_size <= max_size:
        return [(0, n, BoundaryLevel.EOF)]

    if atomic_candidates is not None:
        positions, levels, bonuses = atomic_candidates
    else:
        positions, levels, bonuses = _build_candidates_for_span(
            text,
            0,
            n,
            struct_idx,
            metric,
            target_size,
            max_size,
            hard_split_fallback=config.hard_split_fallback,
            force_min_density=True,
        )
        # Keep block granularity compact (~12-18 blocks per target_size) so BOW
        # windows hold meaningful word counts and hashing stays fast.
        positions, levels, bonuses = _thin_dense_candidates(
            positions, levels, bonuses, metric, target_size, max_size
        )

    cohesion_penalties = _compute_cohesion_penalties(
        text,
        positions,
        buckets=config.cohesion_buckets,
        window=config.cohesion_window,
        cohesion_weight=config.cohesion_weight,
    )
    return _solve_balanced_dp(
        positions,
        levels,
        bonuses,
        metric,
        target_size,
        max_size,
        min_size,
        config,
        extra_penalties=cohesion_penalties,
    )


# ---------------------------------------------------------------------------
# Strict Token-Limit Verification & Repair (zero inner-loop tokenization)
# ---------------------------------------------------------------------------


def _trim_chunk_to_strict_tokens(
    text: str,
    start: int,
    end: int,
    max_tokens: int,
    tok_index: TokenOffsetIndex,
    struct_idx: StructuralIndex,
    hard_split_fallback: bool,
) -> tuple[int, BoundaryLevel, int]:
    """Shrink ``end`` cleanly so ``tok_index.exact_count(text[start:new_end]) <= max_tokens``."""
    # Try stepping back through nearby whitespace / newline / sentence boundaries first.
    lo_char = start + 1
    hi_char = end - 1

    # Binary search for the exact maximum char offset <= max_tokens.
    best_ok = lo_char
    best_count = tok_index.exact_count(text[start:best_ok])
    if best_count > max_tokens:
        # Even a single char exceeds max_tokens (impossible for max_tokens >= 1 unless
        # tokenizer emits multiple tokens for 1 char); keep 1 char to guarantee progress.
        return best_ok, BoundaryLevel.HARD, best_count

    lo = lo_char
    hi = hi_char
    while lo <= hi:
        mid = (lo + hi) // 2
        cnt = tok_index.exact_count(text[start:mid])
        if cnt <= max_tokens:
            best_ok = mid
            best_count = cnt
            lo = mid + 1
        else:
            hi = mid - 1

    # Snap best_ok backward slightly to the nearest clean boundary (within 256 chars)
    # so we don't slice mid-word when trimming 1-2 BPE boundary tokens!
    snap_floor = max(start + 1, best_ok - 256)
    # 1. Tier-1 structural boundary in [snap_floor, best_ok]
    if len(struct_idx.positions) > 0:
        idx = int(np.searchsorted(struct_idx.positions, best_ok, side="right")) - 1
        if idx >= 0 and int(struct_idx.positions[idx]) >= snap_floor:
            cand = int(struct_idx.positions[idx])
            cnt = tok_index.exact_count(text[start:cand])
            if cnt <= max_tokens:
                return cand, BoundaryLevel(int(struct_idx.levels[idx])), cnt

    # 2. Newline in [snap_floor, best_ok)
    nl = text.rfind("\n", snap_floor, best_ok)
    if nl != -1 and nl + 1 > start:
        cand = nl + 1
        cnt = tok_index.exact_count(text[start:cand])
        if cnt <= max_tokens:
            return cand, BoundaryLevel.LINE, cnt

    # 3. Sentence end in [snap_floor, best_ok]
    last_sent = -1
    for m in _SENTENCE_END_RE.finditer(text, snap_floor, best_ok):
        if m.end() <= best_ok and _is_sentence_boundary(text, m, start):
            last_sent = m.end()
    if last_sent > start:
        cnt = tok_index.exact_count(text[start:last_sent])
        if cnt <= max_tokens:
            return last_sent, BoundaryLevel.SENTENCE, cnt

    # 4. Whitespace word break in [snap_floor, best_ok)
    sp = text.rfind(" ", snap_floor, best_ok)
    if sp != -1 and sp + 1 > start:
        cand = sp + 1
        cnt = tok_index.exact_count(text[start:cand])
        if cnt <= max_tokens:
            return cand, BoundaryLevel.WORD, cnt

    if hard_split_fallback:
        safe = _safe_hard_cut(text, best_ok, start, end)
        if safe != best_ok:
            cnt = tok_index.exact_count(text[start:safe])
            if cnt <= max_tokens:
                return safe, BoundaryLevel.HARD, cnt
        return best_ok, BoundaryLevel.HARD, best_count

    return end, BoundaryLevel.EOF, tok_index.exact_count(text[start:end])


def _enforce_strict_token_limit(
    text: str,
    raw_spans: list[tuple[int, int, BoundaryLevel]],
    max_tokens: int,
    tok_index: TokenOffsetIndex,
    struct_idx: StructuralIndex,
    hard_split_fallback: bool,
) -> list[tuple[int, int, BoundaryLevel, int | None]]:
    """Verify near-limit chunks in batch against the exact tokenizer and repair ±1 BPE overshoots."""
    if tok_index._count_fn is None or not raw_spans:
        return [(s, e, lvl, None) for s, e, lvl in raw_spans]

    n = len(text)
    # overlapping_count already counts partial boundary tokens; standalone BPE
    # re-encoding can only exceed it by ~1-3 tokens at the two endpoints.
    check_threshold = 0 if max_tokens <= 32 else max(0, max_tokens - 4)

    # Fast vectorized pre-check: ONE np.searchsorted pair for ALL chunks of the doc!
    raw_starts = [s for s, _, _ in raw_spans]
    raw_ends = [e for _, e, _ in raw_spans]
    overlap_ests = tok_index.overlapping_counts_batch(raw_starts, raw_ends)
    is_custom_count = tok_index.backend_kind == "custom_count"

    suspect_indices = [
        i
        for i, est in enumerate(overlap_ests.tolist())
        if is_custom_count or est >= check_threshold
    ]
    if not suspect_indices:
        return [(s, e, lvl, None) for s, e, lvl in raw_spans]

    # Batch-verify all suspect chunks in ONE Rust Rayon encode_batch call!
    suspect_texts = [text[raw_spans[i][0] : raw_spans[i][1]] for i in suspect_indices]
    suspect_counts = tok_index.exact_counts_batch(suspect_texts)
    verified_map: dict[int, int] = dict(zip(suspect_indices, suspect_counts))

    # Fast path: if every suspect chunk already passed <= max_tokens, return immediately!
    if all(cnt <= max_tokens for cnt in suspect_counts):
        return [
            (s, e, lvl, verified_map.get(i))
            for i, (s, e, lvl) in enumerate(raw_spans)
        ]

    # Rare repair path: only chunks that actually overshot max_tokens (typically <1%)
    # are trimmed cleanly and cascaded forward.
    out: list[tuple[int, int, BoundaryLevel, int | None]] = []
    planned_ends = [(e, lvl) for _, e, lvl in raw_spans]
    pos = raw_spans[0][0]
    p_idx = 0

    while pos < n:
        while p_idx < len(planned_ends) and planned_ends[p_idx][0] <= pos:
            p_idx += 1
        if p_idx < len(planned_ends):
            target_end, target_lvl = planned_ends[p_idx]
            unchanged_span = pos == raw_spans[p_idx][0] and target_end == raw_spans[p_idx][1]
        else:
            target_end, target_lvl = n, BoundaryLevel.EOF
            unchanged_span = False

        if unchanged_span and p_idx in verified_map:
            exact = verified_map[p_idx]
            if exact <= max_tokens:
                out.append((pos, target_end, target_lvl, exact))
                pos = target_end
                p_idx += 1
                continue
        elif unchanged_span and not is_custom_count and int(overlap_ests[p_idx]) < check_threshold:
            out.append((pos, target_end, target_lvl, None))
            pos = target_end
            p_idx += 1
            continue
        else:
            est_overlap = tok_index.overlapping_count(pos, target_end)
            if not is_custom_count and est_overlap < check_threshold:
                out.append((pos, target_end, target_lvl, None))
                pos = target_end
                p_idx += 1
                continue
            exact = tok_index.exact_count(text[pos:target_end])
            if exact <= max_tokens:
                out.append((pos, target_end, target_lvl, exact))
                pos = target_end
                p_idx += 1
                continue

        trimmed_end, trimmed_lvl, trimmed_cnt = _trim_chunk_to_strict_tokens(
            text,
            pos,
            target_end,
            max_tokens,
            tok_index,
            struct_idx,
            hard_split_fallback,
        )
        if trimmed_end >= target_end:
            out.append((pos, target_end, target_lvl, exact))
            pos = target_end
            p_idx += 1
        else:
            out.append((pos, trimmed_end, trimmed_lvl, trimmed_cnt))
            pos = trimmed_end
    return out


# ---------------------------------------------------------------------------
# Overlap Extension + TextChunk Assembly
# ---------------------------------------------------------------------------


def _atomic_range_for_chunk(
    span_starts: list[int],
    span_ends: list[int],
    chunk_start: int,
    chunk_end: int,
) -> tuple[int, int] | None:
    if not span_starts:
        return None
    lo = bisect.bisect_left(span_starts, chunk_start)
    hi = bisect.bisect_right(span_ends, chunk_end)
    if hi < lo:
        return (lo, lo)
    return (lo, hi)


def _resolve_config(
    config: ChunkingConfig | None,
    *,
    target_size: int | None,
    max_size: int | None,
    min_size: int | None,
    algorithm: str | None,
    unit: str | None,
    overlap: int | None,
    respect_headings: bool | None,
    merge_small_sections: bool | None,
    balance_weight: float | None,
    boundary_weight: float | None,
    cohesion_weight: float | None,
    cohesion_buckets: int | None,
    cohesion_window: int | None,
    hard_split_fallback: bool | None,
    strict_token_limit: bool | None,
) -> ChunkingConfig:
    base = config if config is not None else ChunkingConfig()
    resolved_max = max_size if max_size is not None else base.max_size
    if target_size is not None:
        resolved_target = int(target_size)
    elif max_size is not None and config is None:
        resolved_target = int(max_size)
    else:
        resolved_target = base.target_size

    return ChunkingConfig(
        algorithm=algorithm if algorithm is not None else base.algorithm,
        target_size=resolved_target,
        max_size=resolved_max,
        min_size=min_size if min_size is not None else base.min_size,
        unit=unit if unit is not None else base.unit,
        overlap=overlap if overlap is not None else base.overlap,
        respect_headings=(
            respect_headings if respect_headings is not None else base.respect_headings
        ),
        merge_small_sections=(
            merge_small_sections
            if merge_small_sections is not None
            else base.merge_small_sections
        ),
        balance_weight=(
            balance_weight if balance_weight is not None else base.balance_weight
        ),
        boundary_weight=(
            boundary_weight if boundary_weight is not None else base.boundary_weight
        ),
        cohesion_weight=(
            cohesion_weight if cohesion_weight is not None else base.cohesion_weight
        ),
        cohesion_buckets=(
            cohesion_buckets if cohesion_buckets is not None else base.cohesion_buckets
        ),
        cohesion_window=(
            cohesion_window if cohesion_window is not None else base.cohesion_window
        ),
        hard_split_fallback=(
            hard_split_fallback
            if hard_split_fallback is not None
            else base.hard_split_fallback
        ),
        strict_token_limit=(
            strict_token_limit
            if strict_token_limit is not None
            else base.strict_token_limit
        ),
    )


def _chunk_document_impl(
    text: str,
    cfg: ChunkingConfig,
    *,
    tokenizer: Any = None,
    token_index: TokenOffsetIndex | None = None,
    atomic_spans: Sequence[tuple[int, int]] | None = None,
) -> list[TextChunk]:
    n = len(text)
    if n == 0:
        return []

    tok_idx: TokenOffsetIndex | None = token_index
    if cfg.unit == "tokens" and tok_idx is None:
        tok_idx = build_token_offset_index(text, tokenizer)

    metric = _SizeMetric(text, cfg.unit, tok_idx)
    struct_idx = index_structural_boundaries(text)

    max_size = cfg.resolved_max_size()
    target_size = cfg.resolved_target_size()
    min_size = cfg.resolved_min_size()
    overlap = cfg.overlap

    norm_atomic: list[tuple[int, int]] | None = None
    atomic_starts: list[int] = []
    atomic_ends: list[int] = []
    if atomic_spans is not None:
        norm_atomic = _normalize_atomic_spans(n, atomic_spans)
        atomic_starts = [s for s, _ in norm_atomic]
        atomic_ends = [e for _, e in norm_atomic]

    # Single-chunk fast path (skipped only when structure_aligned disables section merging).
    allow_fast_single = not (
        cfg.algorithm == "structure_aligned" and not cfg.merge_small_sections
    )
    if allow_fast_single and metric.total_size <= max_size:
        tok_cnt: int | None
        if cfg.unit == "tokens" and tok_idx is not None:
            tok_cnt = tok_idx.total_tokens
            size_val = tok_cnt
        elif cfg.unit == "approx_tokens":
            tok_cnt = metric.total_size
            size_val = metric.total_size
        else:
            tok_cnt = None
            size_val = n
        return [
            TextChunk(
                text=text,
                start_char=0,
                end_char=n,
                chunk_index=0,
                char_len=n,
                size=size_val,
                unit=cfg.unit,
                token_count=tok_cnt,
                boundary_level=BoundaryLevel.EOF,
                section_heading=struct_idx.heading_at(0),
                atomic_span_range=(0, len(norm_atomic)) if norm_atomic is not None else None,
                metadata={},
            )
        ]

    # For overlap > 0, partition non-overlapping cores with effective budget (max - overlap)
    # so prepending left overlap stays within max_size.
    core_max = max(1, max_size - overlap) if overlap > 0 else max_size
    core_target = min(core_max, max(1, target_size - overlap)) if overlap > 0 else target_size
    core_min = min(min_size, core_target)

    # Precompute atomic candidate list when atomic_spans are supplied.
    atomic_cands: tuple[list[int], list[int], list[float]] | None = None
    if norm_atomic is not None and cfg.algorithm != "structure_aligned":
        atomic_cands = _build_atomic_candidates(
            text,
            norm_atomic,
            struct_idx,
            metric,
            core_target,
            core_max,
            allow_thinning=(cfg.algorithm != "greedy_hierarchy"),
        )

    if cfg.algorithm == "balanced_dp":
        if atomic_cands is not None:
            positions, levels, bonuses = atomic_cands
        else:
            positions, levels, bonuses = _build_candidates_for_span(
                text,
                0,
                n,
                struct_idx,
                metric,
                core_target,
                core_max,
                hard_split_fallback=cfg.hard_split_fallback,
            )
        raw_spans = _solve_balanced_dp(
            positions, levels, bonuses, metric, core_target, core_max, core_min, cfg
        )
    elif cfg.algorithm == "greedy_hierarchy":
        raw_spans = _solve_greedy_hierarchy(
            text,
            struct_idx,
            metric,
            core_target,
            core_max,
            core_min,
            cfg,
            atomic_candidates=atomic_cands,
        )
    elif cfg.algorithm == "structure_aligned":
        raw_spans = _solve_structure_aligned(
            text,
            struct_idx,
            metric,
            core_target,
            core_max,
            core_min,
            cfg,
            atomic_spans=norm_atomic,
        )
    elif cfg.algorithm == "lexical_cohesion":
        raw_spans = _solve_lexical_cohesion(
            text,
            struct_idx,
            metric,
            core_target,
            core_max,
            core_min,
            cfg,
            atomic_candidates=atomic_cands,
        )
    else:  # pragma: no cover - validated in ChunkingConfig
        raise ValueError(f"Unknown algorithm: {cfg.algorithm!r}")

    # Enforce strict exact token limit for overlap == 0 non-atomic token mode.
    if (
        cfg.unit == "tokens"
        and cfg.strict_token_limit
        and tok_idx is not None
        and norm_atomic is None
        and overlap == 0
    ):
        verified = _enforce_strict_token_limit(
            text,
            raw_spans,
            max_size,
            tok_idx,
            struct_idx,
            cfg.hard_split_fallback,
        )
    else:
        verified = [(s, e, lvl, None) for s, e, lvl in raw_spans]

    # Precompute cumulative sizes for all chunk endpoints in ONE vectorized call
    # (avoids 2*N_chunks scalar np.searchsorted dispatches in token mode!).
    pre_tok_sizes: list[int] | None = None
    if cfg.unit == "tokens" and overlap == 0 and verified:
        all_edges = [verified[0][0], *(e for _, e, _, _ in verified)]
        edge_cum = metric.cumulative_at(all_edges).tolist()
        pre_tok_sizes = [max(0, edge_cum[i + 1] - edge_cum[i]) for i in range(len(verified))]

    # Materialize TextChunk objects (applying optional overlap > 0 cleanly).
    chunks: list[TextChunk] = []
    for idx, (core_s, core_e, b_lvl, exact_tok) in enumerate(verified):
        start_c = core_s
        end_c = core_e
        meta: dict[str, Any] = {}

        if overlap > 0 and idx > 0:
            ext_start = metric.retreat_char_for_units(core_s, overlap, 0)
            if norm_atomic is not None and atomic_starts:
                # Snap left overlap start forward to the first atomic span start >= ext_start.
                a_i = bisect.bisect_left(atomic_starts, ext_start)
                ext_start = atomic_starts[a_i] if a_i < len(atomic_starts) else core_s
                ext_start = min(ext_start, core_s)
            else:
                # Snap forward slightly to whitespace/newline to avoid mid-word prefix.
                if ext_start > 0 and ext_start < core_s and not text[ext_start - 1].isspace():
                    ws = text.find(" ", ext_start, core_s)
                    nl = text.find("\n", ext_start, core_s)
                    cands = [p + 1 for p in (ws, nl) if p != -1 and p + 1 <= core_s]
                    if cands:
                        ext_start = min(cands)
                ext_start = _safe_hard_cut(text, ext_start, 0, core_s)

            # Enforce strict token limit on overlapped chunk when requested.
            if (
                cfg.unit == "tokens"
                and cfg.strict_token_limit
                and tok_idx is not None
                and tok_idx._count_fn is not None
            ):
                if tok_idx.exact_count(text[ext_start:end_c]) > max_size:
                    lo_e, hi_e = ext_start, core_s
                    best_e = core_s
                    while lo_e <= hi_e:
                        mid = (lo_e + hi_e) // 2
                        if tok_idx.exact_count(text[mid:end_c]) <= max_size:
                            best_e = mid
                            hi_e = mid - 1
                        else:
                            lo_e = mid + 1
                    ext_start = _safe_hard_cut(text, best_e, 0, core_s)
                exact_tok = tok_idx.exact_count(text[ext_start:end_c])

            start_c = ext_start
            meta["core_start_char"] = core_s
            meta["core_end_char"] = core_e
            meta["overlap_units"] = metric.span_size(start_c, core_s)
        elif overlap > 0:
            meta["core_start_char"] = core_s
            meta["core_end_char"] = core_e
            meta["overlap_units"] = 0

        chunk_text = text[start_c:end_c]
        c_len = end_c - start_c
        if cfg.unit == "tokens" and tok_idx is not None:
            if exact_tok is not None:
                t_cnt = exact_tok
            elif pre_tok_sizes is not None:
                t_cnt = pre_tok_sizes[idx]
            else:
                t_cnt = metric.span_size(start_c, end_c)
            size_val = int(t_cnt)
            tok_out: int | None = int(t_cnt)
        elif cfg.unit == "approx_tokens":
            size_val = metric.span_size(start_c, end_c)
            tok_out = size_val
        else:
            size_val = c_len
            tok_out = None

        a_range = (
            _atomic_range_for_chunk(atomic_starts, atomic_ends, start_c, end_c)
            if norm_atomic is not None
            else None
        )
        chunks.append(
            TextChunk(
                text=chunk_text,
                start_char=start_c,
                end_char=end_c,
                chunk_index=idx,
                char_len=c_len,
                size=size_val,
                unit=cfg.unit,
                token_count=tok_out,
                boundary_level=b_lvl,
                section_heading=struct_idx.heading_at(start_c),
                atomic_span_range=a_range,
                metadata=meta,
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Public API: chunk_document, batch chunking, and TreeRecord bridge
# ---------------------------------------------------------------------------


def chunk_document(
    text: str,
    config: ChunkingConfig | None = None,
    *,
    target_size: int | None = None,
    max_size: int | None = None,
    min_size: int | None = None,
    algorithm: str | None = None,
    unit: str | None = None,
    overlap: int | None = None,
    respect_headings: bool | None = None,
    merge_small_sections: bool | None = None,
    balance_weight: float | None = None,
    boundary_weight: float | None = None,
    cohesion_weight: float | None = None,
    cohesion_buckets: int | None = None,
    cohesion_window: int | None = None,
    hard_split_fallback: bool | None = None,
    strict_token_limit: bool | None = None,
    tokenizer: Any = None,
    token_index: TokenOffsetIndex | None = None,
    atomic_spans: Sequence[tuple[int, int]] | None = None,
) -> list[TextChunk]:
    """Partition ``text`` into structure-aware :class:`TextChunk` leaves.

    When ``overlap == 0`` (the default), ``"".join(c.text for c in chunks) == text``
    holds exactly char-for-char.
    """
    cfg = _resolve_config(
        config,
        target_size=target_size,
        max_size=max_size,
        min_size=min_size,
        algorithm=algorithm,
        unit=unit,
        overlap=overlap,
        respect_headings=respect_headings,
        merge_small_sections=merge_small_sections,
        balance_weight=balance_weight,
        boundary_weight=boundary_weight,
        cohesion_weight=cohesion_weight,
        cohesion_buckets=cohesion_buckets,
        cohesion_window=cohesion_window,
        hard_split_fallback=hard_split_fallback,
        strict_token_limit=strict_token_limit,
    )
    return _chunk_document_impl(
        text,
        cfg,
        tokenizer=tokenizer,
        token_index=token_index,
        atomic_spans=atomic_spans,
    )


def chunk_documents_batch(
    texts: Sequence[str],
    config: ChunkingConfig | None = None,
    *,
    tokenizer: Any = None,
    atomic_spans_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
    **chunk_kwargs: Any,
) -> list[list[TextChunk]]:
    """Chunk a batch of documents, exploiting HF Rust Rayon ``encode_batch`` in token mode."""
    text_list = list(texts)
    if not text_list:
        return []

    if atomic_spans_list is not None and len(atomic_spans_list) != len(text_list):
        raise ValueError(
            f"atomic_spans_list length ({len(atomic_spans_list)}) must match texts ({len(text_list)})"
        )

    cfg = _resolve_config(
        config,
        target_size=chunk_kwargs.get("target_size"),
        max_size=chunk_kwargs.get("max_size"),
        min_size=chunk_kwargs.get("min_size"),
        algorithm=chunk_kwargs.get("algorithm"),
        unit=chunk_kwargs.get("unit"),
        overlap=chunk_kwargs.get("overlap"),
        respect_headings=chunk_kwargs.get("respect_headings"),
        merge_small_sections=chunk_kwargs.get("merge_small_sections"),
        balance_weight=chunk_kwargs.get("balance_weight"),
        boundary_weight=chunk_kwargs.get("boundary_weight"),
        cohesion_weight=chunk_kwargs.get("cohesion_weight"),
        cohesion_buckets=chunk_kwargs.get("cohesion_buckets"),
        cohesion_window=chunk_kwargs.get("cohesion_window"),
        hard_split_fallback=chunk_kwargs.get("hard_split_fallback"),
        strict_token_limit=chunk_kwargs.get("strict_token_limit"),
    )

    token_indices: list[TokenOffsetIndex | None]
    if cfg.unit == "tokens" and tokenizer is not None:
        token_indices = list(build_token_offset_indices_batch(text_list, tokenizer))
    else:
        token_indices = [None] * len(text_list)

    out: list[list[TextChunk]] = []
    for i, txt in enumerate(text_list):
        spans_i = None if atomic_spans_list is None else atomic_spans_list[i]
        out.append(
            _chunk_document_impl(
                txt,
                cfg,
                tokenizer=tokenizer,
                token_index=token_indices[i],
                atomic_spans=spans_i,
            )
        )
    return out


def _merge_chunk_node_metadata(
    left_node: Any,
    right_node: Any,
    _level: int,
    _pos: int,
) -> dict[str, Any]:
    l_meta = dict(left_node.metadata or {})
    r_meta = dict(right_node.metadata or {})
    merged: dict[str, Any] = {}
    c_start = l_meta.get("char_start")
    c_end = r_meta.get("char_end")
    if c_start is not None and c_end is not None:
        merged["char_len"] = int(c_end) - int(c_start)
    l_tok = l_meta.get("token_count")
    r_tok = r_meta.get("token_count")
    if l_tok is not None and r_tok is not None:
        merged["token_count"] = int(l_tok) + int(r_tok)
    l_range = l_meta.get("atomic_span_range")
    r_range = r_meta.get("atomic_span_range")
    if l_range is not None and r_range is not None:
        merged["atomic_span_range"] = [int(l_range[0]), int(r_range[1])]
    if l_meta.get("section_heading") is not None:
        merged["section_heading"] = l_meta["section_heading"]
    return merged


def chunk_to_tree_record(
    tree_id: str,
    text: str,
    *,
    config: ChunkingConfig | None = None,
    tokenizer: Any = None,
    token_index: TokenOffsetIndex | None = None,
    atomic_spans: Sequence[tuple[int, int]] | None = None,
    root_label: Any = None,
    split: str | None = None,
    doc_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    **chunk_kwargs: Any,
) -> Any:
    """Chunk ``text`` and build a canonical balanced binary :class:`treepo.TreeRecord`."""
    from treepo.tree import TreeNode, build_balanced_tree_record

    cfg = _resolve_config(
        config,
        target_size=chunk_kwargs.get("target_size"),
        max_size=chunk_kwargs.get("max_size"),
        min_size=chunk_kwargs.get("min_size"),
        algorithm=chunk_kwargs.get("algorithm"),
        unit=chunk_kwargs.get("unit"),
        overlap=chunk_kwargs.get("overlap"),
        respect_headings=chunk_kwargs.get("respect_headings"),
        merge_small_sections=chunk_kwargs.get("merge_small_sections"),
        balance_weight=chunk_kwargs.get("balance_weight"),
        boundary_weight=chunk_kwargs.get("boundary_weight"),
        cohesion_weight=chunk_kwargs.get("cohesion_weight"),
        cohesion_buckets=chunk_kwargs.get("cohesion_buckets"),
        cohesion_window=chunk_kwargs.get("cohesion_window"),
        hard_split_fallback=chunk_kwargs.get("hard_split_fallback"),
        strict_token_limit=chunk_kwargs.get("strict_token_limit"),
    )
    chunks = _chunk_document_impl(
        text,
        cfg,
        tokenizer=tokenizer,
        token_index=token_index,
        atomic_spans=atomic_spans,
    )

    if not chunks:
        leaf_nodes = [
            TreeNode(
                node_id="leaf_0",
                unit_type="leaf",
                text="",
                level=0,
                position=0,
                metadata={
                    "char_start": 0,
                    "char_end": 0,
                    "char_len": 0,
                    "chunk_index": 0,
                    "size": 0,
                    "unit": cfg.unit,
                    "token_count": 0 if cfg.unit != "chars" else None,
                    "boundary_level": BoundaryLevel.EOF.name,
                    "boundary_level_code": int(BoundaryLevel.EOF),
                    "section_heading": None,
                    "atomic_span_range": None,
                },
            )
        ]
    else:
        leaf_nodes = [
            TreeNode(
                node_id=f"leaf_{c.chunk_index}",
                unit_type="leaf",
                text=c.text,
                level=0,
                position=c.chunk_index,
                metadata={
                    "char_start": c.start_char,
                    "char_end": c.end_char,
                    "char_len": c.char_len,
                    "chunk_index": c.chunk_index,
                    "size": c.size,
                    "unit": c.unit,
                    "token_count": c.token_count,
                    "boundary_level": c.boundary_level.name,
                    "boundary_level_code": int(c.boundary_level),
                    "section_heading": c.section_heading,
                    "atomic_span_range": (
                        list(c.atomic_span_range) if c.atomic_span_range is not None else None
                    ),
                    **dict(c.metadata),
                },
            )
            for c in chunks
        ]

    record_meta = dict(metadata or {})
    if split is not None:
        record_meta["split"] = str(split)
    record_meta["leaf_count"] = len(leaf_nodes)
    record_meta["chunking"] = {
        "algorithm": cfg.algorithm,
        "target_size": cfg.resolved_target_size(),
        "max_size": cfg.resolved_max_size(),
        "min_size": cfg.resolved_min_size(),
        "unit": cfg.unit,
        "overlap": cfg.overlap,
        "n_chunks": len(chunks),
        "total_chars": len(text),
        "total_tokens": (
            sum(c.token_count for c in chunks if c.token_count is not None)
            if chunks and all(c.token_count is not None for c in chunks)
            else None
        ),
    }

    return build_balanced_tree_record(
        tree_id=str(tree_id),
        leaves=leaf_nodes,
        doc_id=doc_id,
        text=text,
        root_label=root_label,
        metadata=record_meta,
        merge_metadata_fn=_merge_chunk_node_metadata,
        join_text="" if cfg.overlap == 0 else "\n",
    )


def chunk_batch_to_tree_records(
    tree_ids: Sequence[str],
    texts: Sequence[str],
    *,
    config: ChunkingConfig | None = None,
    tokenizer: Any = None,
    atomic_spans_list: Sequence[Sequence[tuple[int, int]] | None] | None = None,
    root_labels: Sequence[Any] | None = None,
    splits: Sequence[str | None] | None = None,
    doc_ids: Sequence[str | None] | None = None,
    metadatas: Sequence[Mapping[str, Any] | None] | None = None,
    **chunk_kwargs: Any,
) -> list[Any]:
    """Batch-chunk documents into canonical balanced binary :class:`treepo.TreeRecord` objects."""
    id_list = list(tree_ids)
    text_list = list(texts)
    if len(id_list) != len(text_list):
        raise ValueError(
            f"tree_ids length ({len(id_list)}) must match texts length ({len(text_list)})"
        )
    if not text_list:
        return []

    cfg = _resolve_config(
        config,
        target_size=chunk_kwargs.get("target_size"),
        max_size=chunk_kwargs.get("max_size"),
        min_size=chunk_kwargs.get("min_size"),
        algorithm=chunk_kwargs.get("algorithm"),
        unit=chunk_kwargs.get("unit"),
        overlap=chunk_kwargs.get("overlap"),
        respect_headings=chunk_kwargs.get("respect_headings"),
        merge_small_sections=chunk_kwargs.get("merge_small_sections"),
        balance_weight=chunk_kwargs.get("balance_weight"),
        boundary_weight=chunk_kwargs.get("boundary_weight"),
        cohesion_weight=chunk_kwargs.get("cohesion_weight"),
        cohesion_buckets=chunk_kwargs.get("cohesion_buckets"),
        cohesion_window=chunk_kwargs.get("cohesion_window"),
        hard_split_fallback=chunk_kwargs.get("hard_split_fallback"),
        strict_token_limit=chunk_kwargs.get("strict_token_limit"),
    )

    token_indices: list[TokenOffsetIndex | None]
    if cfg.unit == "tokens" and tokenizer is not None:
        token_indices = list(build_token_offset_indices_batch(text_list, tokenizer))
    else:
        token_indices = [None] * len(text_list)

    records = []
    for i, (tid, txt) in enumerate(zip(id_list, text_list)):
        records.append(
            chunk_to_tree_record(
                tree_id=tid,
                text=txt,
                config=cfg,
                tokenizer=tokenizer,
                token_index=token_indices[i],
                atomic_spans=None if atomic_spans_list is None else atomic_spans_list[i],
                root_label=None if root_labels is None else root_labels[i],
                split=None if splits is None else splits[i],
                doc_id=None if doc_ids is None else doc_ids[i],
                metadata=None if metadatas is None else metadatas[i],
            )
        )
    return records


__all__ = [
    "BoundaryLevel",
    "ChunkingConfig",
    "StructuralIndex",
    "TextChunk",
    "TokenOffsetIndex",
    "VALID_ALGORITHMS",
    "VALID_UNITS",
    "build_token_offset_index",
    "build_token_offset_indices_batch",
    "chunk_batch_to_tree_records",
    "chunk_document",
    "chunk_documents_batch",
    "chunk_to_tree_record",
    "index_structural_boundaries",
]
