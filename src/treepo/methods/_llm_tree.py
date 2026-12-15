"""Shared pure-LLM C-Tree execution engine for :mod:`treepo.methods`.

Used by both ``PromptedLLMFamily`` (``family="llm"``) and ``DSPyFamily``
(``family="dspy"``). Stays strictly stdlib-only and import-light: provider
clients are passed in by the caller.

Key guarantees:
- Role-explicit prompts for ``leaf``, ``merge``, ``recompress`` (explicit C2
  only, never odd-carry), and ``flat_summary`` calls.
- Lossless ``no_mention_sentinel`` merge bypass (0 tokens, explicit ``bypass``).
- Runtime meta-refusal detection with bounded corrective retry and fail-visible
  per-node telemetry.
- Explicit ``truncation_policy`` (``error`` | ``skip_overflow`` |
  ``explicit_prefix``) with zero silent truncation.
- Single-pool deadlock-free DAG concurrent execution across documents with
  bit-for-bit deterministic output order and optional atomic JSONL resume.
- Complete per-node traces and per-call audit records (every leaf, every
  internal merge including the root merge, and every optional C2 call).
"""

from __future__ import annotations

import json
import math
import queue
import re
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from treepo.common import jsonable, stable_digest
from treepo.llm.json_records import TokenUsage
from treepo.llm.openai_compatible import ChatCompletionResult, ChatMessage
from treepo.schedule import merge_depths, merge_order
from treepo.tree import TreeNode, TreeRecord, tree_leaves, tree_row_id

NO_MENTION_SENTINEL = "[NO_RELEVANT_MENTION]"

DEFAULT_META_REFUSAL_PATTERN = (
    r"\bit appears there (?:is|are) no (?:text|document|manifesto|excerpt|content)\b|"
    r"\bit appears you (?:have )?(?:provided|pasted|sent|submitted|shared)\b|"
    r"\bprevious ai\b|"
    r"\bcompleted analys|"
    r"\byou (?:have )?already provided\b|"
    r"\brather than the (?:original|actual|source) (?:manifesto|text|document)\b|"
    r"\bplease (?:paste|provide|upload|share) (?:the )?(?:actual |original |source )?"
    r"(?:text|manifesto|document)\b|"
    r"\bi (?:cannot|can't|am unable to) (?:summarize|analyze|analyse|process|score|merge) "
    r"without (?:the )?(?:actual |original |source )?(?:text|manifesto|document|excerpt)\b|"
    r"\brecursive error\b|"
    r"\bloop in the communication\b|"
    r"\bcritique and validation\b|"
    r"\bnot (?:yet )?(?:pasted|provided) the\b|"
    r"\btwo (?:separate |previous )?analyses\b"
)
META_REFUSAL_RE = re.compile(DEFAULT_META_REFUSAL_PATTERN, re.I)

TRUNCATION_POLICIES = ("error", "skip_overflow", "explicit_prefix")

FIXED_OPERATOR_PROMPTED_CTREE = "prompted_ctree_g"
FIXED_OPERATOR_EXACT_ADDITIVE_MERGE = "exact_additive_merge_g"
FIXED_OPERATOR_CHUNK_AND_AVERAGE = "chunk_and_average_no_merge"
FIXED_LLM_OPERATORS = frozenset(
    {
        FIXED_OPERATOR_PROMPTED_CTREE,
        FIXED_OPERATOR_EXACT_ADDITIVE_MERGE,
        FIXED_OPERATOR_CHUNK_AND_AVERAGE,
    }
)

_JSON_OBJECT_RE = re.compile(r"\{.*?\}", re.S)


@dataclass(frozen=True)
class RolePromptPolicy:
    """Role-explicit prompt framing for pure-LLM C-Tree state reduction.

    Preserves the single-``g`` contract: input packing distinguishes raw leaf
    excerpts from concatenated child summaries or explicit C2 recompression
    without creating a second learned operator.
    """

    leaf_system: str = (
        "You are an expert analyst extracting task-relevant evidence from ONE excerpt of a "
        "larger document. Preserve concrete positions, directional stances, intensity, and "
        "volume cues strictly from the excerpt without inventing claims."
    )
    leaf_user_template: str = (
        "Below is EXCERPT {chunk_number} of {total_chunks} from a document.\n"
        "Summarize concisely everything THIS EXCERPT reveals for the target measurement.\n"
        "{sentinel_rule}"
        "{custom_instruction_block}"
        "--- EXCERPT {chunk_number}/{total_chunks} ---\n{text}"
    )
    merge_system: str = (
        "You are an expert analyst merging TWO analytical summaries from adjacent sections "
        "of the SAME document into one unified summary. You are explicitly given prior "
        "analytical summaries (NOT raw source text); do NOT ask for the raw source text, "
        "do NOT mention language detection, and do NOT write meta-commentary or critique "
        "the summaries."
    )
    merge_user_template: str = (
        "Combine PART A and PART B below into ONE cohesive analytical summary covering both "
        "sections while preserving directional balance, concrete evidence, and relative weight.\n"
        "{sentinel_merge_rules}"
        "{custom_instruction_block}"
        "=== PART A (Earlier Section Summary) ===\n{left_summary}\n\n"
        "=== PART B (Later Section Summary) ===\n{right_summary}"
    )
    recompress_system: str = (
        "You are an expert analyst tightening an existing analytical summary into a "
        "self-contained brief. You are explicitly given an analytical summary (NOT raw "
        "source text); do NOT ask for the original source text and do NOT write "
        "meta-commentary."
    )
    recompress_user_template: str = (
        "Tighten the analytical summary below while preserving all key evidence, directional "
        "balance, and relative emphasis. Return only the tightened summary.\n"
        "{sentinel_rule}"
        "{custom_instruction_block}"
        "=== SUMMARY TO TIGHTEN ===\n{summary}"
    )
    flat_summary_system: str = (
        "You are an expert analyst summarizing a complete document to preserve all evidence "
        "needed for downstream scoring. Write strictly from the supplied document."
    )
    flat_summary_user_template: str = (
        "Summarize the document below concisely, preserving all concrete positions, "
        "directional cues, and relative emphasis.\n"
        "{sentinel_rule}"
        "{custom_instruction_block}"
        "=== DOCUMENT ===\n{text}"
    )
    refusal_correction_prompt: str = (
        "CORRECTION: You are intentionally being given analytical summaries (or an excerpt) "
        "to synthesize, NOT a raw document. Do NOT ask for the original text and do NOT write "
        "meta-commentary. Output ONLY the requested unified analytical summary (or the exact "
        "sentinel if no relevant content is present)."
    )
    custom_instruction: str | None = None
    dimension: str | None = None
    section_headers: tuple[str, ...] = ()
    section_target_map: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_value(cls, value: Any) -> "RolePromptPolicy":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            allowed = {f.name for f in cls.__dataclass_fields__.values()}
            kwargs = {str(k): v for k, v in value.items() if str(k) in allowed}
            if "section_headers" in kwargs and kwargs["section_headers"] is not None:
                kwargs["section_headers"] = tuple(str(h) for h in kwargs["section_headers"])
            if "section_target_map" in kwargs and kwargs["section_target_map"] is not None:
                kwargs["section_target_map"] = {
                    str(k): str(v) for k, v in dict(kwargs["section_target_map"]).items()
                }
            return cls(**kwargs)
        raise TypeError(f"role_prompt_policy must be a RolePromptPolicy or mapping, got {type(value).__name__}")

    def _common_vars(self, *, sentinel: str | None) -> dict[str, str]:
        sent = str(sentinel or "").strip()
        if sent:
            sentinel_rule = (
                f"If there is no relevant content, output ONLY `{sent}` and nothing else.\n"
            )
            sentinel_merge_rules = (
                "CRITICAL MERGE RULES:\n"
                f"1. If ONE part is `{sent}` and the other has substantive evidence, keep all "
                "substantive evidence and drop any absence disclaimer.\n"
                f"2. Output `{sent}` ONLY if BOTH parts have no relevant content.\n"
            )
        else:
            sentinel_rule = ""
            sentinel_merge_rules = ""
        custom = str(self.custom_instruction or "").strip()
        custom_block = f"Additional guidance:\n{custom}\n\n" if custom else ""
        return {
            "sentinel": sent,
            "sentinel_rule": sentinel_rule,
            "sentinel_merge_rules": sentinel_merge_rules,
            "custom_instruction": custom,
            "custom_instruction_block": custom_block,
            "dimension": str(self.dimension or ""),
        }

    def render_leaf_messages(
        self,
        chunk_text: str,
        *,
        chunk_index: int,
        total_chunks: int,
        sentinel: str | None = None,
    ) -> list[dict[str, str]]:
        variables = {
            **self._common_vars(sentinel=sentinel),
            "text": str(chunk_text),
            "chunk_index": int(chunk_index),
            "chunk_number": int(chunk_index) + 1,
            "total_chunks": max(1, int(total_chunks)),
        }
        return [
            {"role": "system", "content": self.leaf_system.format(**variables)},
            {"role": "user", "content": self.leaf_user_template.format(**variables)},
        ]

    def render_merge_messages(
        self,
        left_summary: str,
        right_summary: str,
        *,
        sentinel: str | None = None,
    ) -> list[dict[str, str]]:
        variables = {
            **self._common_vars(sentinel=sentinel),
            "left_summary": str(left_summary),
            "right_summary": str(right_summary),
        }
        return [
            {"role": "system", "content": self.merge_system.format(**variables)},
            {"role": "user", "content": self.merge_user_template.format(**variables)},
        ]

    def render_recompress_messages(
        self,
        summary: str,
        *,
        sentinel: str | None = None,
    ) -> list[dict[str, str]]:
        variables = {
            **self._common_vars(sentinel=sentinel),
            "summary": str(summary),
        }
        return [
            {"role": "system", "content": self.recompress_system.format(**variables)},
            {"role": "user", "content": self.recompress_user_template.format(**variables)},
        ]

    def render_flat_summary_messages(
        self,
        text: str,
        *,
        sentinel: str | None = None,
    ) -> list[dict[str, str]]:
        variables = {
            **self._common_vars(sentinel=sentinel),
            "text": str(text),
        }
        return [
            {"role": "system", "content": self.flat_summary_system.format(**variables)},
            {"role": "user", "content": self.flat_summary_user_template.format(**variables)},
        ]


# ---------------------------------------------------------------------------
# Fixed pure-LLM g operator artifacts (satisfy _runtime_loop g_mode='fixed')
# ---------------------------------------------------------------------------


def prompted_ctree_g_artifact(
    *,
    name: str = FIXED_OPERATOR_PROMPTED_CTREE,
    role_prompt_policy: RolePromptPolicy | Mapping[str, Any] | None = None,
    no_mention_sentinel: str | None = None,
    recompression_rounds: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a validated ``g_mode='fixed'`` artifact for a prompted C-Tree operator."""

    policy_dict = (
        asdict(RolePromptPolicy.from_value(role_prompt_policy))
        if role_prompt_policy is not None
        else None
    )
    return {
        "kind": "treepo_llm_fixed_g",
        "g_mode": "fixed",
        "operator": str(name or FIXED_OPERATOR_PROMPTED_CTREE),
        "trainable": False,
        "train_g_enabled": False,
        "same_g_across_node_roles": True,
        "reduce_g_is_derived": True,
        "recompression_rounds": max(0, int(recompression_rounds)),
        "no_mention_sentinel": no_mention_sentinel,
        "role_prompt_policy": policy_dict,
        "metadata": dict(metadata or {}),
    }


def exact_additive_merge_g_artifact(
    *,
    leaf_system_prompt: str | None = None,
    leaf_user_template: str | None = None,
    scale: float = 100.0,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a ``g_mode='fixed'`` artifact for leaf count extraction + exact additive merge.

    At each leaf, the LLM extracts additive counts ``(n_right, n_left, n_total_coded)``
    (or ``(delta, mass)``). Every binary merge adds ``(Delta_L + Delta_R, M_L + M_R)``
    deterministically with 0 LLM tokens and exact zero C3 error. Root readout is
    ``scale * Delta / M``.
    """

    default_system = (
        "You are an expert coder estimating additive left/right statement counts for one "
        "document excerpt. Return ONLY valid JSON with keys: "
        '{"n_right": int, "n_left": int, "n_total_coded": int}.'
    )
    default_user = (
        "Excerpt {chunk_number} of {total_chunks}. Estimate the count of right-leaning "
        "statements (n_right), left-leaning statements (n_left), and total coded statements "
        "(n_total_coded >= n_right + n_left). Return ONLY JSON:\n\n{text}"
    )
    return {
        "kind": "treepo_llm_fixed_g",
        "g_mode": "fixed",
        "operator": FIXED_OPERATOR_EXACT_ADDITIVE_MERGE,
        "trainable": False,
        "train_g_enabled": False,
        "same_g_across_node_roles": True,
        "reduce_g_is_derived": True,
        "leaf_system_prompt": str(leaf_system_prompt or default_system),
        "leaf_user_template": str(leaf_user_template or default_user),
        "scale": float(scale),
        "merge_semantics": "exact_additive_delta_mass",
        "metadata": dict(metadata or {}),
    }


def chunk_and_average_no_merge_g_artifact(
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an explicit no-merge ablation artifact (chunk-and-average baseline).

    Explicitly labeled as a no-merge ablation per ``docs/tree_and_sampling.md``:
    each leaf is scored independently by ``f`` and the document score is the
    unweighted mean across scored leaves, with zero binary merge calls.
    """

    return {
        "kind": "treepo_llm_fixed_g",
        "g_mode": "fixed",
        "operator": FIXED_OPERATOR_CHUNK_AND_AVERAGE,
        "trainable": False,
        "train_g_enabled": False,
        "same_g_across_node_roles": True,
        "reduce_g_is_derived": True,
        "no_merge_ablation": True,
        "merge_semantics": "no_merge_unweighted_leaf_average",
        "metadata": dict(metadata or {}),
    }


def fixed_llm_operator_name(g_artifact: Any) -> str | None:
    if not isinstance(g_artifact, Mapping):
        return None
    if str(g_artifact.get("g_mode") or "").strip().lower() != "fixed":
        return None
    op = str(g_artifact.get("operator") or "").strip()
    return op or None


# ---------------------------------------------------------------------------
# Sentinel, section extraction, meta-refusal, and truncation utilities
# ---------------------------------------------------------------------------


def is_no_mention(text: str, sentinel: str | None) -> bool:
    if not sentinel:
        return False
    target = str(sentinel).strip().lower()
    if not target:
        return False
    cleaned = str(text or "").strip().strip("`\"' ").rstrip(".").strip().lower()
    return cleaned == target


def _section_header_group_regex(header_pattern: str) -> str:
    """Match a markdown/plain section header without matching plain inline prose."""

    return (
        rf"(?:[-*][ \t]+)?"
        rf"(?:#+[ \t]+(?:\*\*)?(?:{header_pattern})(?:\*\*)?[ \t]*:?[ \t]*(?:\n|$|[ \t]+)"
        rf"|(?:\*\*)(?:{header_pattern}):?(?:\*\*)[ \t]*:?[ \t]*"
        rf"|(?:{header_pattern})[ \t]*:[ \t]*)"
    )


_PREAMBLE_RULE_RE = re.compile(r"[-=*_\s]+")

_SECTION_HEADER_ALIASES: Mapping[str, tuple[str, ...]] = {
    "DECENTRALIZATION": ("DECENTRALISATION",),
    "DECENTRALISATION": ("DECENTRALIZATION",),
    "EU": ("EUROPEAN UNION", "EU INTEGRATION", "EUROPEAN INTEGRATION", "EUROPE"),
    "EUROPEAN UNION": ("EU",),
    "IMMIGRATION": ("MIGRATION",),
    "ENVIRONMENT": ("ENVIRONMENTALISM", "CLIMATE"),
    "ECONOMIC": ("ECONOMY", "ECONOMIC POLICY"),
    "SOCIAL": ("SOCIAL POLICY", "SOCIAL LIBERALISM"),
    "TAXES_SPENDING": ("TAXES AND SPENDING", "TAXES & SPENDING", "TAXES/SPENDING"),
}


@lru_cache(maxsize=256)
def _section_header_variants(header: str) -> tuple[str, ...]:
    """Return canonical spelling/alias variants for a section header (longest first)."""

    base = str(header or "").strip()
    if not base:
        return ()
    upper = base.upper()
    candidates: list[str] = [base]
    if "_" in base:
        candidates.append(base.replace("_", " "))
    if "IZATION" in upper:
        candidates.append(re.sub(r"ization", "isation", base, flags=re.I))
    if "ISATION" in upper:
        candidates.append(re.sub(r"isation", "ization", base, flags=re.I))
    for alias in _SECTION_HEADER_ALIASES.get(upper, ()):
        candidates.append(alias)
    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        cleaned = str(item).strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return tuple(sorted(unique, key=len, reverse=True))


@lru_cache(maxsize=256)
def _compiled_extract_section_re(
    target_variants: tuple[str, ...], ordered_headers: tuple[str, ...]
) -> re.Pattern[str]:
    target_pattern = "|".join(re.escape(h) for h in target_variants)
    other_pattern = "|".join(re.escape(h) for h in ordered_headers)
    open_hdr = _section_header_group_regex(target_pattern)
    next_hdr = _section_header_group_regex(other_pattern)
    return re.compile(
        rf"(?:^|\n)[ \t]*{open_hdr}(.*?)(?=(?:\n[ \t]*{next_hdr})|\Z)",
        re.I | re.S,
    )


@lru_cache(maxsize=256)
def _compiled_any_section_re(ordered_headers: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(
        rf"(?:\A|(?<=\n))[ \t]*{_section_header_group_regex('|'.join(re.escape(h) for h in ordered_headers))}",
        re.I,
    )


def extract_section(text: str, header: str, all_headers: Sequence[str]) -> str:
    """Extract a named section from a multi-section summary.

    Supports ``Header:``, ``**Header:**``, ``**Header**:``, ``## Header``,
    ``### Header:``, bulleted variants, and common spelling/alias variants
    (e.g., ``DECENTRALISATION`` for ``DECENTRALIZATION`` and
    ``EUROPEAN UNION`` for ``EU``) without cross-section leakage.
    """

    body = str(text or "")
    if not body.strip() or not header:
        return body.strip()
    headers = [str(h).strip() for h in all_headers if str(h).strip()]
    target = str(header).strip()
    if target not in headers:
        headers.append(target)
    target_variants = _section_header_variants(target)
    expanded: list[str] = []
    seen_lower: set[str] = set()
    for h in headers:
        for variant in _section_header_variants(h):
            key = variant.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                expanded.append(variant)
    # Longest headers first so prefix headers cannot steal longer matches.
    ordered_headers = tuple(sorted(expanded, key=len, reverse=True))
    pattern = _compiled_extract_section_re(target_variants, ordered_headers)
    match = pattern.search(body)
    if match is None:
        return ""
    return match.group(1).strip()


def has_any_section_header(text: str, all_headers: Sequence[str]) -> bool:
    """Return True when ``text`` contains at least one declared section header (or alias)."""

    body = str(text or "")
    if not body.strip():
        return False
    headers = [str(h).strip() for h in all_headers if str(h).strip()]
    if not headers:
        return False
    expanded: list[str] = []
    seen_lower: set[str] = set()
    for h in headers:
        for variant in _section_header_variants(h):
            key = variant.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                expanded.append(variant)
    if not expanded:
        return False
    ordered_headers = tuple(sorted(expanded, key=len, reverse=True))
    return _compiled_any_section_re(ordered_headers).search(body) is not None


def is_all_sections_no_mention(
    text: str,
    section_headers: Sequence[str],
    sentinel: str | None,
) -> bool:
    if not sentinel:
        return False
    if is_no_mention(text, sentinel):
        return True
    headers = [str(h).strip() for h in section_headers if str(h).strip()]
    if not headers:
        return False
    body = str(text or "")
    expanded: list[str] = []
    seen_lower: set[str] = set()
    for h in headers:
        for variant in _section_header_variants(h):
            key = variant.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                expanded.append(variant)
    ordered_headers = tuple(sorted(expanded, key=len, reverse=True))
    any_hdr_pat = _compiled_any_section_re(ordered_headers)
    matches = list(any_hdr_pat.finditer(body))
    if not matches:
        return False
    preamble = body[: matches[0].start()].strip()
    if preamble and not is_no_mention(preamble, sentinel) and not _PREAMBLE_RULE_RE.fullmatch(preamble):
        return False
    found_any = False
    n_matches = len(matches)
    body_len = len(body)
    for idx, match in enumerate(matches):
        end_pos = matches[idx + 1].start() if idx + 1 < n_matches else body_len
        section = body[match.end() : end_pos].strip()
        if not section:
            continue
        found_any = True
        if not is_no_mention(section, sentinel):
            return False
    return found_any


def try_sentinel_merge_bypass(
    left: str,
    right: str,
    *,
    sentinel: str | None,
    section_headers: Sequence[str] = (),
) -> tuple[str, str] | None:
    """Return ``(merged_text, bypass_reason)`` when a merge bypasses the LLM losslessly."""

    if not sentinel:
        return None
    headers = tuple(str(h).strip() for h in (section_headers or ()) if str(h).strip())
    if headers:
        left_empty = is_all_sections_no_mention(left, headers, sentinel)
        right_empty = is_all_sections_no_mention(right, headers, sentinel)
    else:
        left_empty = is_no_mention(left, sentinel)
        right_empty = is_no_mention(right, sentinel)

    if left_empty and right_empty:
        if headers and not is_no_mention(left, sentinel):
            return "\n".join(f"{h}: {sentinel}" for h in headers), "both_no_mention"
        return str(sentinel), "both_no_mention"
    if left_empty and not right_empty:
        return str(right), "left_no_mention_carry_right"
    if right_empty and not left_empty:
        return str(left), "right_no_mention_carry_left"
    return None


def compile_meta_refusal_pattern(pattern: str | re.Pattern[str] | None) -> re.Pattern[str] | None:
    if pattern is None:
        return META_REFUSAL_RE
    if isinstance(pattern, re.Pattern):
        return pattern
    text = str(pattern).strip()
    return re.compile(text, re.I) if text else None


def is_meta_refusal(
    text: str,
    pattern: re.Pattern[str] | str | None = META_REFUSAL_RE,
) -> bool:
    compiled = compile_meta_refusal_pattern(pattern)
    if compiled is None:
        return False
    return bool(compiled.search(str(text or "")))


_CONTEXT_OVERFLOW_ERROR_RE = re.compile(
    r"(?:maximum\s+context\s+length"
    r"|context[_\s-]*length[_\s-]*exceeded"
    r"|context\s+window"
    r"|max_model_len"
    r"|max_position_embeddings"
    r"|prompt\s+is\s+too\s+long"
    r"|too\s+many\s+tokens"
    r"|reduce\s+the\s+length\s+of\s+the\s+messages"
    r"|input\s+(?:length|tokens).*exceed)",
    re.I | re.S,
)


def is_context_overflow_exception(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates an upstream LLM context-window overflow."""

    cls_name = type(exc).__name__
    if cls_name in {"ContextWindowExceededError", "ContextOverflowError"}:
        return True
    parts: list[str] = [str(exc or "")]
    response = getattr(exc, "response", None)
    status_code = getattr(exc, "status_code", getattr(response, "status_code", None))
    if response is not None:
        try:
            resp_text = getattr(response, "text", None)
            if resp_text:
                parts.append(str(resp_text))
        except Exception:
            pass
    combined = "\n".join(p for p in parts if p)
    if status_code is not None and int(status_code) not in {400, 413, 422}:
        return False
    return bool(_CONTEXT_OVERFLOW_ERROR_RE.search(combined))



def count_tokens(
    text: str,
    token_count_fn: Callable[[str], int] | None = None,
) -> tuple[int, str]:
    """Return ``(token_count, method_label)`` for ``text``."""

    rendered = str(text or "")
    if token_count_fn is not None:
        return max(0, int(token_count_fn(rendered))), "exact_tokenizer"
    if not rendered:
        return 0, "char_div_3_6_estimate"
    return max(1, int(math.ceil(len(rendered) / 3.6))), "char_div_3_6_estimate"


def normalize_truncation_policy(policy: str | None) -> str:
    resolved = str(policy or "error").strip().lower()
    if resolved not in TRUNCATION_POLICIES:
        raise ValueError(
            f"truncation_policy must be one of {TRUNCATION_POLICIES!r}, got {policy!r}"
        )
    return resolved


def prepare_bounded_text(
    text: str,
    *,
    truncation_policy: str = "error",
    max_context_tokens: int | None = None,
    max_completion_tokens: int = 0,
    prompt_overhead_tokens: int = 256,
    max_input_chars: int | None = None,
    token_count_fn: Callable[[str], int] | None = None,
) -> tuple[str, bool, int, bool]:
    """Apply explicit truncation/context checks without silent slicing.

    Returns ``(prepared_text, truncated, chars_dropped, overflow)``.
    """

    policy = normalize_truncation_policy(truncation_policy)
    current = str(text or "")
    truncated = False
    chars_dropped = 0

    if max_input_chars is not None and int(max_input_chars) > 0 and len(current) > int(max_input_chars):
        limit = int(max_input_chars)
        if policy == "explicit_prefix":
            chars_dropped = len(current) - limit
            current = current[:limit]
            truncated = True
        elif policy == "skip_overflow":
            return current, False, 0, True
        else:
            raise ValueError(
                f"input length ({len(current)} chars) exceeds max_input_chars={limit} "
                "under truncation_policy='error'"
            )

    if max_context_tokens is not None:
        ctx = int(max_context_tokens)
        overhead = max(0, int(prompt_overhead_tokens))
        completion = max(0, int(max_completion_tokens))
        available = ctx - overhead - completion
        tok_count, _method = count_tokens(current, token_count_fn)
        if available <= 0 or tok_count > available:
            if policy == "skip_overflow":
                return current, truncated, chars_dropped, True
            if policy == "error":
                raise ValueError(
                    f"input ({tok_count} tokens + overhead {overhead} + completion {completion}) "
                    f"exceeds max_context_tokens={ctx} under truncation_policy='error'"
                )
            # explicit_prefix: shrink deterministically to fit available token budget
            if available <= 0:
                chars_dropped += len(current)
                return "", True, chars_dropped, False
            target_chars = max(1, int(available * 3.2))
            if target_chars < len(current):
                chars_dropped += len(current) - target_chars
                current = current[:target_chars]
                truncated = True
            while current and count_tokens(current, token_count_fn)[0] > available:
                new_len = max(0, int(len(current) * 0.85) - 1)
                chars_dropped += len(current) - new_len
                current = current[:new_len]
                truncated = True

    return current, truncated, chars_dropped, False


# ---------------------------------------------------------------------------
# Exact additive (Delta, M) merge helpers (Paper 1 RILE zero-C3 arm)
# ---------------------------------------------------------------------------


def parse_delta_mass_json(text: str) -> dict[str, float] | None:
    """Parse additive leaf counts ``(n_right, n_left, n_total_coded)`` or ``(delta, mass)``."""

    raw = str(text or "").strip()
    if not raw:
        return None
    candidates = [raw]
    match = _JSON_OBJECT_RE.search(raw)
    if match is not None and match.group(0) != raw:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except Exception:
            continue
        if not isinstance(obj, Mapping):
            continue
        if "delta" in obj and "mass" in obj:
            try:
                delta = float(obj["delta"])
                mass = max(0.0, float(obj["mass"]))
                n_right = float(obj.get("n_right", max(0.0, delta)))
                n_left = float(obj.get("n_left", max(0.0, -delta)))
                out: dict[str, float] = {
                    "delta": delta,
                    "mass": mass,
                    "n_right": n_right,
                    "n_left": n_left,
                }
                if obj.get("rile") is not None:
                    out["rile"] = float(obj["rile"])
                return out
            except (TypeError, ValueError):
                continue
        if "n_right" in obj and "n_left" in obj:
            try:
                n_right = max(0.0, float(obj["n_right"]))
                n_left = max(0.0, float(obj["n_left"]))
                raw_mass = obj.get("n_total_coded", obj.get("mass", n_right + n_left))
                mass = max(n_right + n_left, float(raw_mass))
                out = {
                    "delta": n_right - n_left,
                    "mass": mass,
                    "n_right": n_right,
                    "n_left": n_left,
                }
                if obj.get("rile") is not None:
                    out["rile"] = float(obj["rile"])
                return out
            except (TypeError, ValueError):
                continue
    return None


def combine_delta_mass(left_json: str, right_json: str, *, scale: float = 100.0) -> str:
    """Exact additive merge of two ``(delta, mass)`` JSON states (zero C3 error).

    Fails closed (returns ``""``) if either child state failed to parse, so an
    unparseable leaf is never silently coerced into zero counts.
    """

    left = parse_delta_mass_json(left_json)
    right = parse_delta_mass_json(right_json)
    if left is None or right is None:
        return ""
    delta = float(left["delta"]) + float(right["delta"])
    mass = float(left["mass"]) + float(right["mass"])
    n_right = float(left["n_right"]) + float(right["n_right"])
    n_left = float(left["n_left"]) + float(right["n_left"])
    payload: dict[str, Any] = {
        "delta": delta,
        "mass": mass,
        "n_right": n_right,
        "n_left": n_left,
        "rile": (float(scale) * delta / mass) if mass > 0.0 else 0.0,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def readout_delta_mass_rile(state_json: str, *, scale: float = 100.0) -> float | None:
    parsed = parse_delta_mass_json(state_json)
    if parsed is None:
        return None
    mass = float(parsed["mass"])
    if mass <= 0.0:
        return 0.0
    return float(scale) * float(parsed["delta"]) / mass


# ---------------------------------------------------------------------------
# Trace and per-call audit records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeCallTrace:
    """Realized trace for a single executed node call in a C-Tree."""

    node_id: str
    height: int
    depth: int
    call_kind: str
    is_root: bool
    child_ids: tuple[str, ...] = ()
    char_start: int | None = None
    char_end: int | None = None
    text_summary: str = ""
    summary_char_len: int = 0
    summary_token_len: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    bypass: str | None = None
    meta_refusal_detected: bool = False
    meta_refusal_retries: int = 0
    latency_ms: float = 0.0
    status: str = "ok"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": str(self.node_id),
            "height": int(self.height),
            "depth": int(self.depth),
            "call_kind": str(self.call_kind),
            "is_root": bool(self.is_root),
            "child_ids": [str(c) for c in self.child_ids],
            "char_start": self.char_start,
            "char_end": self.char_end,
            "text_summary": str(self.text_summary),
            "summary_char_len": int(self.summary_char_len),
            "summary_token_len": int(self.summary_token_len),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "total_tokens": int(self.total_tokens),
            "cached_input_tokens": int(self.cached_input_tokens),
            "reasoning_tokens": int(self.reasoning_tokens),
            "bypass": self.bypass,
            "meta_refusal_detected": bool(self.meta_refusal_detected),
            "meta_refusal_retries": int(self.meta_refusal_retries),
            "latency_ms": float(self.latency_ms),
            "status": str(self.status),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "NodeCallTrace":
        return cls(
            node_id=str(row.get("node_id") or ""),
            height=int(row.get("height") or 0),
            depth=int(row.get("depth") or 0),
            call_kind=str(row.get("call_kind") or "leaf"),
            is_root=bool(row.get("is_root", False)),
            child_ids=tuple(str(c) for c in (row.get("child_ids") or ())),
            char_start=row.get("char_start"),
            char_end=row.get("char_end"),
            text_summary=str(row.get("text_summary") or ""),
            summary_char_len=int(row.get("summary_char_len") or 0),
            summary_token_len=int(row.get("summary_token_len") or 0),
            prompt_tokens=int(row.get("prompt_tokens") or 0),
            completion_tokens=int(row.get("completion_tokens") or 0),
            total_tokens=int(row.get("total_tokens") or 0),
            cached_input_tokens=int(row.get("cached_input_tokens") or 0),
            reasoning_tokens=int(row.get("reasoning_tokens") or 0),
            bypass=row.get("bypass"),
            meta_refusal_detected=bool(row.get("meta_refusal_detected", False)),
            meta_refusal_retries=int(row.get("meta_refusal_retries") or 0),
            latency_ms=float(row.get("latency_ms") or 0.0),
            status=str(row.get("status") or "ok"),
            error=row.get("error"),
        )


@dataclass(frozen=True)
class TreeExecutionTrace:
    """Complete execution trace for one document through ``f(reduce_g(T))``."""

    tree_id: str
    doc_id: str
    split: str
    leaf_count: int
    merge_count: int
    recompression_count: int
    root_node_id: str
    root_summary: str
    pre_recompression_root_summary: str
    prediction: Any
    status: str = "ok"
    error: str | None = None
    doc_prompt_tokens: int = 0
    doc_completion_tokens: int = 0
    doc_total_tokens: int = 0
    doc_peak_prompt_tokens: int = 0
    doc_cached_input_tokens: int = 0
    doc_reasoning_tokens: int = 0
    summary_length_tokens: Mapping[str, Any] = field(default_factory=dict)
    truncated: bool = False
    chars_dropped: int = 0
    meta_refusal_retries: int = 0
    nodes: tuple[NodeCallTrace, ...] = ()
    readout_calls: tuple[Mapping[str, Any], ...] = ()
    config_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_id": str(self.tree_id),
            "doc_id": str(self.doc_id),
            "split": str(self.split),
            "leaf_count": int(self.leaf_count),
            "merge_count": int(self.merge_count),
            "recompression_count": int(self.recompression_count),
            "root_node_id": str(self.root_node_id),
            "root_summary": str(self.root_summary),
            "pre_recompression_root_summary": str(self.pre_recompression_root_summary),
            "prediction": jsonable(self.prediction),
            "status": str(self.status),
            "error": self.error,
            "doc_prompt_tokens": int(self.doc_prompt_tokens),
            "doc_completion_tokens": int(self.doc_completion_tokens),
            "doc_total_tokens": int(self.doc_total_tokens),
            "doc_peak_prompt_tokens": int(self.doc_peak_prompt_tokens),
            "doc_cached_input_tokens": int(self.doc_cached_input_tokens),
            "doc_reasoning_tokens": int(self.doc_reasoning_tokens),
            "summary_length_tokens": dict(self.summary_length_tokens or {}),
            "truncated": bool(self.truncated),
            "chars_dropped": int(self.chars_dropped),
            "meta_refusal_retries": int(self.meta_refusal_retries),
            "nodes": [node.to_dict() for node in self.nodes],
            "readout_calls": [dict(call) for call in self.readout_calls],
            "config_digest": str(self.config_digest),
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "TreeExecutionTrace":
        return cls(
            tree_id=str(row.get("tree_id") or ""),
            doc_id=str(row.get("doc_id") or row.get("tree_id") or ""),
            split=str(row.get("split") or "unknown"),
            leaf_count=int(row.get("leaf_count") or 0),
            merge_count=int(row.get("merge_count") or 0),
            recompression_count=int(row.get("recompression_count") or 0),
            root_node_id=str(row.get("root_node_id") or "root"),
            root_summary=str(row.get("root_summary") or ""),
            pre_recompression_root_summary=str(row.get("pre_recompression_root_summary") or ""),
            prediction=row.get("prediction"),
            status=str(row.get("status") or "ok"),
            error=row.get("error"),
            doc_prompt_tokens=int(row.get("doc_prompt_tokens") or 0),
            doc_completion_tokens=int(row.get("doc_completion_tokens") or 0),
            doc_total_tokens=int(row.get("doc_total_tokens") or 0),
            doc_peak_prompt_tokens=int(row.get("doc_peak_prompt_tokens") or 0),
            doc_cached_input_tokens=int(row.get("doc_cached_input_tokens") or 0),
            doc_reasoning_tokens=int(row.get("doc_reasoning_tokens") or 0),
            summary_length_tokens=dict(row.get("summary_length_tokens") or {}),
            truncated=bool(row.get("truncated", False)),
            chars_dropped=int(row.get("chars_dropped") or 0),
            meta_refusal_retries=int(row.get("meta_refusal_retries") or 0),
            nodes=tuple(NodeCallTrace.from_dict(n) for n in (row.get("nodes") or ())),
            readout_calls=tuple(dict(c) for c in (row.get("readout_calls") or ())),
            config_digest=str(row.get("config_digest") or ""),
        )


@dataclass(frozen=True)
class CallAuditRecord:
    """Per-call audit row for Audit 1 (covering every leaf, merge incl. root, and C2)."""

    doc_id: str
    tree_id: str
    node_id: str
    height: int
    depth: int
    call_kind: str
    is_root: bool
    child_ids: tuple[str, ...]
    text_summary: str
    summary_token_len: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    bypass: str | None = None
    meta_refusal_detected: bool = False
    prediction: Any = None
    oracle_target: Any = None
    error: float | None = None
    sufficient: bool | None = None
    child_sufficient_flags: tuple[bool | None, ...] = ()
    eligible: bool | None = None
    first_exit_v: int | None = None
    sampled: bool = False
    inclusion_prob: float | None = None
    evidence_kind: str = "realized_call_trace"

    def to_dict(self) -> dict[str, Any]:
        kind_str = str(self.call_kind)
        if kind_str == "merge":
            law_kind = "merge_preservation"
        elif kind_str == "recompress":
            law_kind = "on_range_idempotence"
        else:
            law_kind = "leaf_preservation"
        return {
            "doc_id": str(self.doc_id),
            "tree_id": str(self.tree_id),
            "node_id": str(self.node_id),
            "height": int(self.height),
            "depth": int(self.depth),
            "call_kind": kind_str,
            "law_kind": law_kind,
            "is_root": bool(self.is_root),
            "child_ids": [str(c) for c in self.child_ids],
            "text_summary": str(self.text_summary),
            "summary_token_len": int(self.summary_token_len),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "total_tokens": int(self.total_tokens),
            "bypass": self.bypass,
            "meta_refusal_detected": bool(self.meta_refusal_detected),
            "prediction": jsonable(self.prediction),
            "oracle_target": jsonable(self.oracle_target),
            "error": None if self.error is None else float(self.error),
            "sufficient": self.sufficient,
            "child_sufficient_flags": list(self.child_sufficient_flags),
            "eligible": self.eligible,
            "first_exit_v": self.first_exit_v,
            "sampled": bool(self.sampled),
            "inclusion_prob": None if self.inclusion_prob is None else float(self.inclusion_prob),
            "evidence_kind": str(self.evidence_kind),
        }


def summary_length_stats(
    token_lengths: Sequence[int],
    *,
    count_method: str = "char_div_3_6_estimate",
) -> dict[str, Any]:
    values = sorted(int(v) for v in token_lengths if int(v) >= 0)
    if not values:
        return {
            "count": 0,
            "min": 0,
            "mean": 0.0,
            "p95": 0.0,
            "max": 0,
            "count_method": str(count_method),
        }
    n = len(values)
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "count": n,
        "min": int(values[0]),
        "mean": float(sum(values) / n),
        "p95": float(values[p95_idx]),
        "max": int(values[-1]),
        "count_method": str(count_method),
    }


def aggregate_llm_telemetry(
    traces: Sequence[TreeExecutionTrace],
    *,
    count_method: str = "char_div_3_6_estimate",
    no_mention_sentinel: str | None = None,
    section_headers: Sequence[str] = (),
) -> dict[str, Any]:
    """Aggregate token, refusal, overflow, sentinel, abstention, and summary-length telemetry."""

    eff_sentinel = str(no_mention_sentinel or NO_MENTION_SENTINEL).strip() or NO_MENTION_SENTINEL
    eff_headers = tuple(str(h).strip() for h in (section_headers or ()) if str(h).strip())

    total_calls = 0
    leaf_calls = 0
    merge_calls = 0
    recompression_calls = 0
    readout_calls = 0
    bypass_calls = 0
    leaf_sentinel_count = 0
    root_sentinel_bypass_count = 0
    section_no_mention_count = 0
    section_header_missing_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cached_input_tokens = 0
    reasoning_tokens = 0
    peak_prompt_tokens = 0
    peak_total_tokens = 0
    meta_refusal_retries = 0
    meta_refusal_detected_count = 0
    overflow_count = 0
    truncated_count = 0
    abstention_count = 0
    error_count = 0
    summary_lengths: list[int] = []

    for trace in traces:
        if trace.status == "context_overflow":
            overflow_count += 1
        elif trace.status not in {"ok", "bypass"}:
            error_count += 1
        if trace.truncated:
            truncated_count += 1
        if trace.prediction is None:
            abstention_count += 1
        prompt_tokens += int(trace.doc_prompt_tokens)
        completion_tokens += int(trace.doc_completion_tokens)
        total_tokens += int(trace.doc_total_tokens)
        cached_input_tokens += int(trace.doc_cached_input_tokens)
        reasoning_tokens += int(trace.doc_reasoning_tokens)
        peak_prompt_tokens = max(peak_prompt_tokens, int(trace.doc_peak_prompt_tokens))
        meta_refusal_retries += int(trace.meta_refusal_retries)

        root_node_sentinel_bypass = False
        for node in trace.nodes:
            peak_total_tokens = max(peak_total_tokens, int(node.total_tokens))
            if node.summary_token_len > 0 or node.text_summary:
                summary_lengths.append(int(node.summary_token_len))
            if node.meta_refusal_detected:
                meta_refusal_detected_count += 1
            if node.bypass:
                bypass_calls += 1
            else:
                total_calls += 1
            if node.call_kind in {"leaf", "flat_summary", "leaf_readout"}:
                leaf_calls += 1
                is_leaf_sent = (
                    node.bypass == "empty_leaf_sentinel"
                    or is_no_mention(node.text_summary, eff_sentinel)
                    or (
                        bool(eff_headers)
                        and is_all_sections_no_mention(node.text_summary, eff_headers, eff_sentinel)
                    )
                )
                if is_leaf_sent:
                    leaf_sentinel_count += 1
            elif node.call_kind == "merge":
                merge_calls += 1
            elif node.call_kind == "recompress" and not node.bypass:
                recompression_calls += 1
            if node.is_root and node.bypass in {
                "both_no_mention",
                "empty_leaf_sentinel",
                "sentinel_recompress_bypass",
            }:
                root_node_sentinel_bypass = True

        doc_readout_bypasses: list[str | None] = []
        for rc in trace.readout_calls:
            readout_calls += 1
            rc_bypass = rc.get("bypass")
            doc_readout_bypasses.append(str(rc_bypass) if rc_bypass else None)
            if rc_bypass == "section_no_mention":
                section_no_mention_count += 1
            elif rc_bypass == "section_header_missing" or rc.get("section_header_missing"):
                section_header_missing_count += 1
            if not rc_bypass:
                total_calls += 1
            peak_total_tokens = max(peak_total_tokens, int(rc.get("total_tokens") or 0))
            peak_prompt_tokens = max(peak_prompt_tokens, int(rc.get("prompt_tokens") or 0))

        if (
            root_node_sentinel_bypass
            or "root_no_mention" in doc_readout_bypasses
            or (
                bool(doc_readout_bypasses)
                and all(b == "section_no_mention" for b in doc_readout_bypasses)
            )
        ):
            root_sentinel_bypass_count += 1

    return {
        "n_docs": len(traces),
        "total_calls": int(total_calls),
        "leaf_calls": int(leaf_calls),
        "merge_calls": int(merge_calls),
        "recompression_calls": int(recompression_calls),
        "readout_calls": int(readout_calls),
        "bypass_calls": int(bypass_calls),
        "leaf_sentinel_count": int(leaf_sentinel_count),
        "root_sentinel_bypass_count": int(root_sentinel_bypass_count),
        "section_no_mention_count": int(section_no_mention_count),
        "section_header_missing_count": int(section_header_missing_count),
        "resummary_ops": int(recompression_calls),
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "total_tokens": int(total_tokens),
        "cached_input_tokens": int(cached_input_tokens),
        "reasoning_tokens": int(reasoning_tokens),
        "peak_prompt_tokens": int(peak_prompt_tokens),
        "peak_total_tokens": int(peak_total_tokens),
        "meta_refusal_retries": int(meta_refusal_retries),
        "meta_refusal_detected_count": int(meta_refusal_detected_count),
        "overflow_count": int(overflow_count),
        "truncated_count": int(truncated_count),
        "abstention_count": int(abstention_count),
        "error_count": int(error_count),
        "summary_length_tokens": summary_length_stats(summary_lengths, count_method=count_method),
    }


def build_call_audit_records(
    traces: Sequence[TreeExecutionTrace],
    trees: Sequence[Any] = (),
    *,
    sufficiency_eps: float | None = None,
) -> list[dict[str, Any]]:
    """Build per-call audit records for every executed leaf, merge (incl. root), and C2 call."""

    tree_map: dict[str, TreeRecord] = {}
    for idx, raw_tree in enumerate(trees or ()):
        try:
            rec = raw_tree if isinstance(raw_tree, TreeRecord) else TreeRecord.from_value(raw_tree)
            tree_map[str(rec.tree_id)] = rec
            if rec.doc_id is not None:
                tree_map[str(rec.doc_id)] = rec
            tree_map[tree_row_id(raw_tree, idx, fallback_prefix="tree")] = rec
        except Exception:
            continue

    records: list[dict[str, Any]] = []
    for trace in traces:
        rec = tree_map.get(trace.tree_id) or tree_map.get(trace.doc_id)
        node_lookup = {str(n.node_id): n for n in rec.nodes} if rec is not None else {}
        suff_by_id: dict[str, bool | None] = {}
        for node in trace.nodes:
            src = node_lookup.get(node.node_id)
            oracle_target: Any = None
            if src is not None:
                oracle_target = src.label
                if oracle_target is None and isinstance(src.metadata, Mapping):
                    oracle_target = src.metadata.get("score", src.metadata.get("true_rile"))
            if oracle_target is None and node.is_root and rec is not None:
                oracle_target = rec.root_label

            node_pred: Any = trace.prediction if node.is_root else None
            if node_pred is None and (
                node.bypass == "exact_additive_merge"
                or (node.text_summary.startswith("{") and '"rile"' in node.text_summary)
            ):
                parsed_dm = parse_delta_mass_json(node.text_summary)
                if parsed_dm is not None:
                    if parsed_dm.get("rile") is not None:
                        node_pred = float(parsed_dm["rile"])
                    elif parsed_dm["mass"] > 0.0:
                        node_pred = 100.0 * parsed_dm["delta"] / parsed_dm["mass"]

            error_val: float | None = None
            if (
                node_pred is not None
                and oracle_target is not None
                and isinstance(node_pred, (int, float))
                and not isinstance(node_pred, bool)
                and isinstance(oracle_target, (int, float))
                and not isinstance(oracle_target, bool)
            ):
                error_val = abs(float(node_pred) - float(oracle_target))

            sufficient: bool | None = None
            if sufficiency_eps is not None and error_val is not None:
                sufficient = bool(error_val <= float(sufficiency_eps))
            suff_by_id[node.node_id] = sufficient

            child_flags = tuple(suff_by_id.get(cid) for cid in node.child_ids)
            eligible: bool | None = None
            first_exit_v: int | None = None
            if sufficient is not None:
                if not node.child_ids:
                    eligible = True
                    first_exit_v = 0 if sufficient else 1
                elif all(flag is not None for flag in child_flags):
                    eligible = all(bool(flag) for flag in child_flags)
                    first_exit_v = 1 if (eligible and not sufficient) else 0

            kind_str = str(node.call_kind)
            if kind_str == "merge":
                law_kind = "merge_preservation"
            elif kind_str == "recompress":
                law_kind = "on_range_idempotence"
            else:
                law_kind = "leaf_preservation"

            records.append(
                {
                    "doc_id": str(trace.doc_id),
                    "tree_id": str(trace.tree_id),
                    "node_id": str(node.node_id),
                    "height": int(node.height),
                    "depth": int(node.depth),
                    "call_kind": kind_str,
                    "law_kind": law_kind,
                    "is_root": bool(node.is_root),
                    "child_ids": [str(c) for c in node.child_ids],
                    "text_summary": str(node.text_summary),
                    "summary_token_len": int(node.summary_token_len),
                    "prompt_tokens": int(node.prompt_tokens),
                    "completion_tokens": int(node.completion_tokens),
                    "total_tokens": int(node.total_tokens),
                    "bypass": node.bypass,
                    "meta_refusal_detected": bool(node.meta_refusal_detected),
                    "prediction": jsonable(node_pred),
                    "oracle_target": jsonable(oracle_target),
                    "error": None if error_val is None else float(error_val),
                    "sufficient": sufficient,
                    "child_sufficient_flags": list(child_flags),
                    "eligible": eligible,
                    "first_exit_v": first_exit_v,
                    "sampled": False,
                    "inclusion_prob": None,
                    "evidence_kind": (
                        "exact_additive_merge"
                        if node.bypass == "exact_additive_merge"
                        else "realized_call_trace"
                    ),
                }
            )
    return records


# ---------------------------------------------------------------------------
# Guarded LLM call wrapper (meta-refusal detection + bounded corrective retry)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CallExecutionOutcome:
    """Output of one single leaf/merge/recompress/readout execution."""

    text: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    bypass: str | None = None
    meta_refusal_detected: bool = False
    meta_refusal_retries: int = 0
    status: str = "ok"
    error: str | None = None


def invoke_chat_with_refusal_guard(
    messages: Sequence[ChatMessage],
    *,
    chat_call: Callable[[Sequence[ChatMessage]], ChatCompletionResult],
    refusal_pattern: re.Pattern[str] | str | None = META_REFUSAL_RE,
    enable_refusal_guard: bool = True,
    max_refusal_retries: int = 2,
    correction_prompt: str = RolePromptPolicy.refusal_correction_prompt,
    on_refusal_retry: Callable[[int], None] | None = None,
) -> CallExecutionOutcome:
    """Invoke a chat endpoint with runtime meta-refusal detection and bounded retry."""

    compiled = compile_meta_refusal_pattern(refusal_pattern) if enable_refusal_guard else None
    current_messages: list[dict[str, str]] = [dict(m) for m in messages]
    max_attempts = 1 + max(0, int(max_refusal_retries)) if compiled is not None else 1

    total_in = 0
    total_out = 0
    total_tok = 0
    total_cached = 0
    total_cache_write = 0
    total_reasoning = 0
    total_latency = 0.0
    retries_used = 0
    refusal_detected = False
    final_text = ""

    for attempt in range(1, max_attempts + 1):
        res = chat_call(current_messages)
        final_text = str(res.text or "").strip()
        usage = res.usage
        total_in += int(usage.input_tokens)
        total_out += int(usage.output_tokens)
        total_tok += int(usage.total_tokens or 0)
        total_cached += int(usage.cached_input_tokens)
        total_cache_write += int(usage.cache_write_input_tokens)
        total_reasoning += int(usage.reasoning_tokens)
        total_latency += float(res.latency_ms)

        if compiled is None or not compiled.search(final_text):
            refusal_detected = False
            break
        refusal_detected = True
        if attempt >= max_attempts:
            break
        retries_used += 1
        if on_refusal_retry is not None:
            on_refusal_retry(1)
        current_messages = [
            *current_messages,
            {"role": "assistant", "content": final_text},
            {"role": "user", "content": str(correction_prompt)},
        ]

    combined_usage = TokenUsage(
        input_tokens=total_in,
        cached_input_tokens=total_cached,
        cache_write_input_tokens=total_cache_write,
        output_tokens=total_out,
        reasoning_tokens=total_reasoning,
        total_tokens=total_tok,
    )
    return CallExecutionOutcome(
        text=final_text,
        usage=combined_usage,
        latency_ms=total_latency,
        bypass=None,
        meta_refusal_detected=refusal_detected,
        meta_refusal_retries=retries_used,
        status="meta_refusal" if refusal_detected else "ok",
        error="meta_refusal_persisted_after_retries" if refusal_detected else None,
    )


# ---------------------------------------------------------------------------
# Canonical plan extraction + deadlock-free single-pool DAG executor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PlannedNode:
    trace_index: int
    node_id: str
    call_kind: str  # "leaf" | "merge" | "recompress"
    height: int
    depth: int
    is_root: bool
    child_indices: tuple[int, ...]
    text: str
    char_start: int | None
    char_end: int | None
    chunk_index: int = 0
    total_chunks: int = 1


def _plan_tree_execution(tree: Any, tree_idx: int) -> tuple[str, str, str, list[_PlannedNode]]:
    """Build canonical execution plan (leaves then merges in bottom-up order)."""

    meta = getattr(tree, "metadata", None)
    meta_map = dict(meta) if isinstance(meta, Mapping) else {}
    tree_id = tree_row_id(tree, tree_idx, fallback_prefix="tree")
    doc_id = str(getattr(tree, "doc_id", None) or meta_map.get("doc_id") or tree_id)
    split = str(meta_map.get("split") or "unknown").lower()

    raw_nodes = tree.get("nodes") if isinstance(tree, Mapping) else getattr(tree, "nodes", None)
    if raw_nodes:
        record = tree if isinstance(tree, TreeRecord) else TreeRecord.from_value(tree)
        has_edges = any(n.has_children() or n.parent_id is not None for n in record.nodes)
        if has_edges:
            try:
                from treepo.methods._dspy_records import binary_topology

                topology = binary_topology(record)
                return tree_id, doc_id, split, _plan_from_binary_topology(record, topology)
            except ValueError:
                pass
        leaves = list(record.leaves())
        if leaves:
            return tree_id, doc_id, split, _plan_from_leaves(leaves, fallback_text=record.text)

    leaves_seq = tree_leaves(tree)
    if leaves_seq:
        return tree_id, doc_id, split, _plan_from_leaves(list(leaves_seq), fallback_text=_raw_text(tree))

    full_text = _raw_text(tree)
    return (
        tree_id,
        doc_id,
        split,
        [
            _PlannedNode(
                trace_index=0,
                node_id="root",
                call_kind="leaf",
                height=0,
                depth=0,
                is_root=True,
                child_indices=(),
                text=full_text,
                char_start=meta_map.get("char_start"),
                char_end=meta_map.get("char_end"),
                chunk_index=0,
                total_chunks=1,
            )
        ],
    )


def _plan_from_binary_topology(record: TreeRecord, topology: Any) -> list[_PlannedNode]:
    """Extract canonical post-order plan from an explicit BinaryTopology."""

    order: list[TreeNode] = []
    seen: set[str] = set()
    depths_by_id: dict[str, int] = {}
    heights_by_id: dict[str, int] = {}

    def walk(node: TreeNode, depth: int) -> int:
        nid = str(node.node_id)
        depths_by_id[nid] = depth
        children = topology.children(node)
        if not children:
            h = 0
        else:
            h = max(walk(child, depth + 1) for child in children) + 1
        heights_by_id[nid] = h
        if nid not in seen:
            seen.add(nid)
            order.append(node)
        return h

    walk(topology.root, 0)
    # Order leaves first (in position order) then internal nodes bottom-up.
    leaves = [n for n in order if not topology.children(n)]
    leaves.sort(key=lambda n: (0 if n.position is None else int(n.position), str(n.node_id)))
    internals = [n for n in order if topology.children(n)]
    ordered = leaves + internals

    idx_by_id = {str(n.node_id): i for i, n in enumerate(ordered)}
    root_id = str(topology.root.node_id)
    total_leaves = max(1, len(leaves))
    leaf_pos = {str(n.node_id): i for i, n in enumerate(leaves)}

    planned: list[_PlannedNode] = []
    for idx, node in enumerate(ordered):
        nid = str(node.node_id)
        children = topology.children(node)
        child_indices = tuple(idx_by_id[str(c.node_id)] for c in children)
        if not children:
            call_kind = "leaf"
        elif len(children) == 1:
            call_kind = "recompress"
        else:
            call_kind = "merge"
        nmeta = dict(node.metadata or {})
        planned.append(
            _PlannedNode(
                trace_index=idx,
                node_id=nid,
                call_kind=call_kind,
                height=heights_by_id[nid],
                depth=depths_by_id[nid],
                is_root=(nid == root_id),
                child_indices=child_indices,
                text=str(node.text or ""),
                char_start=nmeta.get("char_start"),
                char_end=nmeta.get("char_end"),
                chunk_index=leaf_pos.get(nid, 0),
                total_chunks=total_leaves,
            )
        )
    return planned


def _plan_from_leaves(leaves: Sequence[Any], *, fallback_text: str) -> list[_PlannedNode]:
    """Construct canonical balanced binary plan directly from ordered leaves."""

    n_leaves = len(leaves)
    if n_leaves == 1:
        leaf = leaves[0]
        lmeta = dict(getattr(leaf, "metadata", None) or {}) if not isinstance(leaf, Mapping) else dict(leaf.get("metadata") or {})
        nid = str(getattr(leaf, "node_id", None) or getattr(leaf, "qid", None) or (leaf.get("node_id") if isinstance(leaf, Mapping) else None) or "root")
        ltext = _raw_text(leaf) or str(fallback_text or "")
        return [
            _PlannedNode(
                trace_index=0,
                node_id=nid,
                call_kind="leaf",
                height=0,
                depth=0,
                is_root=True,
                child_indices=(),
                text=ltext,
                char_start=lmeta.get("char_start"),
                char_end=lmeta.get("char_end"),
                chunk_index=0,
                total_chunks=1,
            )
        ]

    pairs = merge_order(n_leaves, schedule="balanced")
    depths = merge_depths(n_leaves, schedule="balanced")
    total_nodes = n_leaves + len(pairs)
    heights = [0] * total_nodes
    starts: list[int | None] = [None] * total_nodes
    ends: list[int | None] = [None] * total_nodes

    planned: list[_PlannedNode] = []
    for idx, leaf in enumerate(leaves):
        lmeta = dict(getattr(leaf, "metadata", None) or {}) if not isinstance(leaf, Mapping) else dict(leaf.get("metadata") or {})
        nid = str(
            getattr(leaf, "node_id", None)
            or getattr(leaf, "qid", None)
            or (leaf.get("node_id") if isinstance(leaf, Mapping) else None)
            or f"leaf_{idx}"
        )
        starts[idx] = lmeta.get("char_start")
        ends[idx] = lmeta.get("char_end")
        planned.append(
            _PlannedNode(
                trace_index=idx,
                node_id=nid,
                call_kind="leaf",
                height=0,
                depth=int(depths[idx]),
                is_root=False,
                child_indices=(),
                text=_raw_text(leaf),
                char_start=starts[idx],
                char_end=ends[idx],
                chunk_index=idx,
                total_chunks=n_leaves,
            )
        )

    level_counts: dict[int, int] = {}
    for merge_idx, (left_idx, right_idx) in enumerate(pairs):
        node_idx = n_leaves + merge_idx
        h = max(heights[left_idx], heights[right_idx]) + 1
        heights[node_idx] = h
        pos = level_counts.get(h, 0)
        level_counts[h] = pos + 1
        is_root = merge_idx == len(pairs) - 1
        nid = "root" if is_root else f"merge_{h}_{pos}"
        starts[node_idx] = starts[left_idx]
        ends[node_idx] = ends[right_idx]
        planned.append(
            _PlannedNode(
                trace_index=node_idx,
                node_id=nid,
                call_kind="merge",
                height=h,
                depth=int(depths[node_idx]),
                is_root=is_root,
                child_indices=(left_idx, right_idx),
                text="",
                char_start=starts[node_idx],
                char_end=ends[node_idx],
                chunk_index=0,
                total_chunks=n_leaves,
            )
        )
    return planned


def _raw_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        for key in ("text", "document", "content", "summary"):
            if obj.get(key) is not None:
                return str(obj[key])
        meta = obj.get("metadata")
        if isinstance(meta, Mapping):
            for key in ("text", "document", "content", "summary"):
                if meta.get(key) is not None:
                    return str(meta[key])
        return ""
    meta = getattr(obj, "metadata", None)
    if isinstance(meta, Mapping):
        for key in ("text", "document", "content", "summary"):
            if meta.get(key) is not None:
                return str(meta[key])
    for attr in ("text", "document", "content", "summary"):
        value = getattr(obj, attr, None)
        if value is not None:
            return str(value)
    return ""


def _load_checkpoint(
    path: Path,
    *,
    config_digest: str,
) -> dict[str, TreeExecutionTrace]:
    if not path.is_file():
        return {}
    loaded: dict[str, TreeExecutionTrace] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except Exception:
            continue
        if not isinstance(row, Mapping):
            continue
        if config_digest and str(row.get("config_digest") or "") != str(config_digest):
            continue
        trace = TreeExecutionTrace.from_dict(row)
        loaded[trace.tree_id] = trace
    return loaded


def _append_checkpoint(path: Path, trace: TreeExecutionTrace, lock: threading.Lock) -> None:
    line = json.dumps(trace.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()


class _DocExecutionState:
    def __init__(
        self,
        *,
        tree_idx: int,
        tree: Any,
        tree_id: str,
        doc_id: str,
        split: str,
        plan: list[_PlannedNode],
        recompression_rounds: int,
    ) -> None:
        self.tree_idx = tree_idx
        self.tree = tree
        self.tree_id = tree_id
        self.doc_id = doc_id
        self.split = split
        self.plan = plan
        self.recompression_rounds = max(0, int(recompression_rounds))
        self.node_traces: list[NodeCallTrace | None] = [None] * len(plan)
        self.recompress_traces: list[NodeCallTrace] = []
        self.parent_of: dict[int, int] = {}
        self.remaining_children: dict[int, int] = {}
        for node in plan:
            self.remaining_children[node.trace_index] = len(node.child_indices)
            for child_idx in node.child_indices:
                self.parent_of[child_idx] = node.trace_index
        self.root_index = next(
            (n.trace_index for n in reversed(plan) if n.is_root),
            len(plan) - 1,
        )
        self.pre_recompression_root_summary: str = ""
        self.current_root_summary: str = ""
        self.completed_recompression_rounds: int = 0
        self.truncated: bool = False
        self.chars_dropped: int = 0
        self.failed_status: str | None = None
        self.failed_error: str | None = None
        self.assembled_nodes: tuple[tuple[NodeCallTrace, ...], str] | None = None


def execute_llm_trees(
    trees: Sequence[Any],
    *,
    leaf_fn: Callable[[int, _PlannedNode, Any], CallExecutionOutcome],
    merge_fn: Callable[[int, _PlannedNode, str, str, Any], CallExecutionOutcome],
    recompress_fn: Callable[[int, _PlannedNode, str, int, Any], CallExecutionOutcome] | None,
    readout_fn: Callable[[int, Any, str, Sequence[NodeCallTrace]], tuple[Any, list[dict[str, Any]], str, str | None]],
    max_concurrency: int = 1,
    max_in_flight_docs: int = 16,
    recompression_rounds: int = 0,
    no_mention_sentinel: str | None = None,
    section_headers: Sequence[str] = (),
    token_count_fn: Callable[[str], int] | None = None,
    trace_checkpoint_path: str | Path | None = None,
    config_digest: str = "",
    preflight_doc_fn: Callable[[int, Any, list[_PlannedNode]], tuple[list[_PlannedNode], bool, int, bool]] | None = None,
) -> list[TreeExecutionTrace]:
    """Execute C-Tree reductions + readouts across documents on a single worker pool.

    Guarantees deadlock-free concurrent scheduling and bit-for-bit deterministic
    trace/node ordering identical to ``max_concurrency=1``.
    """

    tree_list = list(trees or ())
    n_docs = len(tree_list)
    if n_docs == 0:
        return []

    checkpoint_path = Path(trace_checkpoint_path) if trace_checkpoint_path else None
    checkpoint_lock = threading.Lock()
    resumed = (
        _load_checkpoint(checkpoint_path, config_digest=config_digest)
        if checkpoint_path is not None
        else {}
    )
    results: list[TreeExecutionTrace | None] = [None] * n_docs
    pending_indices: list[int] = []
    plans: dict[int, tuple[str, str, str, list[_PlannedNode]]] = {}

    for idx, tree in enumerate(tree_list):
        tree_id, doc_id, split, plan = _plan_tree_execution(tree, idx)
        if tree_id in resumed:
            results[idx] = resumed[tree_id]
        else:
            plans[idx] = (tree_id, doc_id, split, plan)
            pending_indices.append(idx)

    if not pending_indices:
        return [r for r in results if r is not None]

    _, count_method = count_tokens("x", token_count_fn)
    workers = max(1, int(max_concurrency))
    doc_window = max(1, int(max_in_flight_docs))

    def _make_node_trace(
        node: _PlannedNode,
        outcome: CallExecutionOutcome,
        *,
        override_node_id: str | None = None,
        override_call_kind: str | None = None,
        override_child_ids: tuple[str, ...] | None = None,
        override_height: int | None = None,
        override_depth: int | None = None,
        override_is_root: bool | None = None,
        plan_nodes: Sequence[_PlannedNode],
    ) -> NodeCallTrace:
        text = str(outcome.text or "")
        tok_len, _ = count_tokens(text, token_count_fn)
        child_ids = (
            override_child_ids
            if override_child_ids is not None
            else tuple(plan_nodes[c].node_id for c in node.child_indices)
        )
        return NodeCallTrace(
            node_id=override_node_id or node.node_id,
            height=node.height if override_height is None else int(override_height),
            depth=node.depth if override_depth is None else int(override_depth),
            call_kind=override_call_kind or node.call_kind,
            is_root=node.is_root if override_is_root is None else bool(override_is_root),
            child_ids=child_ids,
            char_start=node.char_start,
            char_end=node.char_end,
            text_summary=text,
            summary_char_len=len(text),
            summary_token_len=tok_len,
            prompt_tokens=int(outcome.usage.input_tokens),
            completion_tokens=int(outcome.usage.output_tokens),
            total_tokens=int(outcome.usage.total_tokens or 0),
            cached_input_tokens=int(outcome.usage.cached_input_tokens),
            reasoning_tokens=int(outcome.usage.reasoning_tokens),
            bypass=outcome.bypass,
            meta_refusal_detected=bool(outcome.meta_refusal_detected),
            meta_refusal_retries=int(outcome.meta_refusal_retries),
            latency_ms=float(outcome.latency_ms),
            status=str(outcome.status),
            error=outcome.error,
        )

    def _assemble_ordered_nodes(state: _DocExecutionState) -> tuple[tuple[NodeCallTrace, ...], str]:
        base_nodes = [n for n in state.node_traces if n is not None]
        recomp_nodes = list(state.recompress_traces)
        n_recomp = len(recomp_nodes)
        if n_recomp == 0:
            root_id = state.plan[state.root_index].node_id
            return tuple(base_nodes), root_id
        # Shift prior tree depths down by n_recomp and clear is_root on every
        # pre-final node so strictly ONE node (the final recompress node) is root.
        shifted_base = [
            replace(n, depth=int(n.depth) + n_recomp, is_root=False)
            for n in base_nodes
        ]
        root_height = int(state.plan[state.root_index].height)
        shifted_recomp = [
            replace(
                r_node,
                height=root_height + r_idx + 1,
                depth=n_recomp - 1 - r_idx,
                is_root=(r_idx == n_recomp - 1),
            )
            for r_idx, r_node in enumerate(recomp_nodes)
        ]
        ordered = tuple(shifted_base + shifted_recomp)
        return ordered, ordered[-1].node_id

    def _is_sentinel_summary(text: str) -> bool:
        if not no_mention_sentinel:
            return False
        if section_headers:
            return is_all_sections_no_mention(text, section_headers, no_mention_sentinel)
        return is_no_mention(text, no_mention_sentinel)

    checkpoint_fh: Any = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_fh = checkpoint_path.open("a", encoding="utf-8")

    def _finalize_doc(
        state: _DocExecutionState,
        *,
        prediction: Any,
        readout_calls: Sequence[Mapping[str, Any]],
        status: str,
        error: str | None,
        assembled: tuple[tuple[NodeCallTrace, ...], str] | None = None,
    ) -> TreeExecutionTrace:
        if assembled is not None:
            nodes_ordered, resolved_root_node_id = assembled
        elif state.assembled_nodes is not None:
            nodes_ordered, resolved_root_node_id = state.assembled_nodes
        else:
            nodes_ordered, resolved_root_node_id = _assemble_ordered_nodes(state)
        leaf_count = sum(1 for n in state.plan if n.call_kind == "leaf")
        merge_count = sum(1 for n in state.plan if n.call_kind == "merge")
        recomp_count = sum(
            1 for n in nodes_ordered if n.call_kind == "recompress" and not n.bypass
        )
        doc_prompt = sum(n.prompt_tokens for n in nodes_ordered) + sum(
            int(c.get("prompt_tokens") or 0) for c in readout_calls
        )
        doc_completion = sum(n.completion_tokens for n in nodes_ordered) + sum(
            int(c.get("completion_tokens") or 0) for c in readout_calls
        )
        doc_total = sum(n.total_tokens for n in nodes_ordered) + sum(
            int(c.get("total_tokens") or 0) for c in readout_calls
        )
        doc_cached = sum(n.cached_input_tokens for n in nodes_ordered) + sum(
            int(c.get("cached_input_tokens") or 0) for c in readout_calls
        )
        doc_reasoning = sum(n.reasoning_tokens for n in nodes_ordered) + sum(
            int(c.get("reasoning_tokens") or 0) for c in readout_calls
        )
        peak_prompt = max(
            [0]
            + [n.prompt_tokens for n in nodes_ordered]
            + [int(c.get("prompt_tokens") or 0) for c in readout_calls]
        )
        refusal_retries = sum(n.meta_refusal_retries for n in nodes_ordered) + sum(
            int(c.get("meta_refusal_retries") or 0) for c in readout_calls
        )
        lengths = [n.summary_token_len for n in nodes_ordered if n.summary_token_len > 0 or n.text_summary]
        trace = TreeExecutionTrace(
            tree_id=state.tree_id,
            doc_id=state.doc_id,
            split=state.split,
            leaf_count=leaf_count,
            merge_count=merge_count,
            recompression_count=recomp_count,
            root_node_id=resolved_root_node_id,
            root_summary=state.current_root_summary,
            pre_recompression_root_summary=state.pre_recompression_root_summary,
            prediction=prediction,
            status=status,
            error=error,
            doc_prompt_tokens=doc_prompt,
            doc_completion_tokens=doc_completion,
            doc_total_tokens=doc_total,
            doc_peak_prompt_tokens=peak_prompt,
            doc_cached_input_tokens=doc_cached,
            doc_reasoning_tokens=doc_reasoning,
            summary_length_tokens=summary_length_stats(lengths, count_method=count_method),
            truncated=state.truncated,
            chars_dropped=state.chars_dropped,
            meta_refusal_retries=refusal_retries,
            nodes=nodes_ordered,
            readout_calls=tuple(dict(c) for c in readout_calls),
            config_digest=config_digest,
        )
        results[state.tree_idx] = trace
        if checkpoint_fh is not None:
            line = json.dumps(trace.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
            with checkpoint_lock:
                checkpoint_fh.write(line)
                checkpoint_fh.flush()
        return trace

    def _try_bypass_parent(state: _DocExecutionState, parent_idx: int) -> NodeCallTrace | None:
        parent = state.plan[parent_idx]
        if parent.call_kind != "merge" or len(parent.child_indices) != 2:
            return None
        left_trace = state.node_traces[parent.child_indices[0]]
        right_trace = state.node_traces[parent.child_indices[1]]
        assert left_trace is not None and right_trace is not None
        bypass = try_sentinel_merge_bypass(
            left_trace.text_summary,
            right_trace.text_summary,
            sentinel=no_mention_sentinel,
            section_headers=section_headers,
        )
        if bypass is None:
            return None
        merged_text, reason = bypass
        outcome = CallExecutionOutcome(text=merged_text, bypass=reason, status="ok")
        return _make_node_trace(parent, outcome, plan_nodes=state.plan)

    def _init_doc_state(idx: int) -> _DocExecutionState | None:
        tree_id, doc_id, split, plan = plans[idx]
        tree = tree_list[idx]
        truncated = False
        chars_dropped = 0
        if preflight_doc_fn is not None:
            plan, truncated, chars_dropped, overflow = preflight_doc_fn(idx, tree, plan)
            if overflow:
                state = _DocExecutionState(
                    tree_idx=idx,
                    tree=tree,
                    tree_id=tree_id,
                    doc_id=doc_id,
                    split=split,
                    plan=plan,
                    recompression_rounds=recompression_rounds,
                )
                state.truncated = truncated
                state.chars_dropped = chars_dropped
                _finalize_doc(
                    state,
                    prediction=None,
                    readout_calls=(),
                    status="context_overflow",
                    error="context_window_exceeded",
                )
                return None
        state = _DocExecutionState(
            tree_idx=idx,
            tree=tree,
            tree_id=tree_id,
            doc_id=doc_id,
            split=split,
            plan=plan,
            recompression_rounds=recompression_rounds,
        )
        state.truncated = truncated
        state.chars_dropped = chars_dropped
        return state

    try:
        # Sequential path (max_concurrency == 1): zero threading overhead
        if workers <= 1:
            for idx in pending_indices:
                state = _init_doc_state(idx)
                if state is None:
                    continue
                for node in state.plan:
                    if node.call_kind == "leaf":
                        outcome = leaf_fn(idx, node, state.tree)
                        state.node_traces[node.trace_index] = _make_node_trace(
                            node, outcome, plan_nodes=state.plan
                        )
                    elif node.call_kind == "recompress" and len(node.child_indices) == 1:
                        child_t = state.node_traces[node.child_indices[0]]
                        assert child_t is not None
                        if recompress_fn is not None:
                            outcome = recompress_fn(idx, node, child_t.text_summary, 0, state.tree)
                        else:
                            outcome = CallExecutionOutcome(text=child_t.text_summary, bypass="unary_carry")
                        state.node_traces[node.trace_index] = _make_node_trace(
                            node, outcome, plan_nodes=state.plan
                        )
                    else:
                        bypassed = _try_bypass_parent(state, node.trace_index)
                        if bypassed is not None:
                            state.node_traces[node.trace_index] = bypassed
                        else:
                            left_t = state.node_traces[node.child_indices[0]]
                            right_t = state.node_traces[node.child_indices[1]]
                            assert left_t is not None and right_t is not None
                            outcome = merge_fn(
                                idx, node, left_t.text_summary, right_t.text_summary, state.tree
                            )
                            state.node_traces[node.trace_index] = _make_node_trace(
                                node, outcome, plan_nodes=state.plan
                            )
                root_trace = state.node_traces[state.root_index]
                assert root_trace is not None
                state.pre_recompression_root_summary = root_trace.text_summary
                state.current_root_summary = root_trace.text_summary
                root_node = state.plan[state.root_index]
                for r_idx in range(state.recompression_rounds):
                    if recompress_fn is None:
                        break
                    prev_id = (
                        root_node.node_id
                        if r_idx == 0
                        else f"{root_node.node_id}__recompress_{r_idx}"
                    )
                    if _is_sentinel_summary(state.current_root_summary):
                        r_outcome = CallExecutionOutcome(
                            text=state.current_root_summary,
                            bypass="sentinel_recompress_bypass",
                        )
                    else:
                        r_outcome = recompress_fn(
                            idx, root_node, state.current_root_summary, r_idx, state.tree
                        )
                    r_trace = _make_node_trace(
                        root_node,
                        r_outcome,
                        override_node_id=f"{root_node.node_id}__recompress_{r_idx + 1}",
                        override_call_kind="recompress",
                        override_child_ids=(prev_id,),
                        override_height=root_node.height + r_idx + 1,
                        override_depth=state.recompression_rounds - 1 - r_idx,
                        override_is_root=(r_idx == state.recompression_rounds - 1),
                        plan_nodes=state.plan,
                    )
                    state.recompress_traces.append(r_trace)
                    state.current_root_summary = r_trace.text_summary
                assembled = _assemble_ordered_nodes(state)
                pred, r_calls, status, err = readout_fn(
                    idx, state.tree, state.current_root_summary, assembled[0]
                )
                _finalize_doc(
                    state,
                    prediction=pred,
                    readout_calls=r_calls,
                    status=status,
                    error=err,
                    assembled=assembled,
                )
            return [r for r in results if r is not None]

        # Single-pool deadlock-free DAG concurrent path with O(1) completion dispatch.
        pending_queue: deque[int] = deque(pending_indices)
        active_docs: dict[int, _DocExecutionState] = {}
        completed_q: queue.SimpleQueue[tuple[Future[Any], tuple[str, int, int]]] = (
            queue.SimpleQueue()
        )
        in_flight_count = 0

        with ThreadPoolExecutor(max_workers=workers) as executor:

            def _submit(meta: tuple[str, int, int], fn: Callable[..., Any], *args: Any) -> None:
                nonlocal in_flight_count
                in_flight_count += 1
                fut = executor.submit(fn, *args)
                fut.add_done_callback(lambda f, m=meta: completed_q.put((f, m)))

            def submit_readout(state: _DocExecutionState) -> None:
                assembled = _assemble_ordered_nodes(state)
                state.assembled_nodes = assembled
                _submit(
                    ("readout", state.tree_idx, -1),
                    readout_fn,
                    state.tree_idx,
                    state.tree,
                    state.current_root_summary,
                    assembled[0],
                )

            def submit_recompress_or_readout(state: _DocExecutionState) -> None:
                while (
                    recompress_fn is not None
                    and state.completed_recompression_rounds < state.recompression_rounds
                ):
                    r_idx = state.completed_recompression_rounds
                    root_node = state.plan[state.root_index]
                    if _is_sentinel_summary(state.current_root_summary):
                        prev_id = (
                            root_node.node_id
                            if r_idx == 0
                            else f"{root_node.node_id}__recompress_{r_idx}"
                        )
                        r_outcome = CallExecutionOutcome(
                            text=state.current_root_summary,
                            bypass="sentinel_recompress_bypass",
                        )
                        r_trace = _make_node_trace(
                            root_node,
                            r_outcome,
                            override_node_id=f"{root_node.node_id}__recompress_{r_idx + 1}",
                            override_call_kind="recompress",
                            override_child_ids=(prev_id,),
                            override_height=root_node.height + r_idx + 1,
                            override_depth=state.recompression_rounds - 1 - r_idx,
                            override_is_root=(r_idx == state.recompression_rounds - 1),
                            plan_nodes=state.plan,
                        )
                        state.recompress_traces.append(r_trace)
                        state.current_root_summary = r_trace.text_summary
                        state.completed_recompression_rounds += 1
                        continue
                    _submit(
                        ("recompress", state.tree_idx, r_idx),
                        recompress_fn,
                        state.tree_idx,
                        root_node,
                        state.current_root_summary,
                        r_idx,
                        state.tree,
                    )
                    return
                submit_readout(state)

            def on_node_completed(state: _DocExecutionState, node_idx: int) -> None:
                cursor = node_idx
                while True:
                    if cursor == state.root_index:
                        root_t = state.node_traces[state.root_index]
                        assert root_t is not None
                        state.pre_recompression_root_summary = root_t.text_summary
                        state.current_root_summary = root_t.text_summary
                        submit_recompress_or_readout(state)
                        return
                    parent_idx = state.parent_of.get(cursor)
                    if parent_idx is None:
                        return
                    state.remaining_children[parent_idx] -= 1
                    if state.remaining_children[parent_idx] > 0:
                        return
                    parent = state.plan[parent_idx]
                    if parent.call_kind == "recompress" and len(parent.child_indices) == 1:
                        child_t = state.node_traces[parent.child_indices[0]]
                        assert child_t is not None
                        if recompress_fn is None:
                            outcome = CallExecutionOutcome(
                                text=child_t.text_summary, bypass="unary_carry"
                            )
                            state.node_traces[parent_idx] = _make_node_trace(
                                parent, outcome, plan_nodes=state.plan
                            )
                            cursor = parent_idx
                            continue
                        _submit(
                            ("node", state.tree_idx, parent_idx),
                            recompress_fn,
                            state.tree_idx,
                            parent,
                            child_t.text_summary,
                            0,
                            state.tree,
                        )
                        return

                    bypassed = _try_bypass_parent(state, parent_idx)
                    if bypassed is not None:
                        state.node_traces[parent_idx] = bypassed
                        cursor = parent_idx
                        continue
                    left_t = state.node_traces[parent.child_indices[0]]
                    right_t = state.node_traces[parent.child_indices[1]]
                    assert left_t is not None and right_t is not None
                    _submit(
                        ("node", state.tree_idx, parent_idx),
                        merge_fn,
                        state.tree_idx,
                        parent,
                        left_t.text_summary,
                        right_t.text_summary,
                        state.tree,
                    )
                    return

            def admit_docs() -> None:
                while pending_queue and len(active_docs) < doc_window:
                    idx = pending_queue.popleft()
                    state = _init_doc_state(idx)
                    if state is None:
                        continue
                    active_docs[idx] = state
                    for node in state.plan:
                        if node.call_kind == "leaf":
                            _submit(
                                ("node", idx, node.trace_index),
                                leaf_fn,
                                idx,
                                node,
                                state.tree,
                            )

            admit_docs()
            while in_flight_count > 0:
                fut, (task_kind, doc_idx, payload_idx) = completed_q.get()
                in_flight_count -= 1
                state = active_docs[doc_idx]
                if task_kind == "node":
                    outcome = fut.result()
                    node = state.plan[payload_idx]
                    state.node_traces[payload_idx] = _make_node_trace(
                        node, outcome, plan_nodes=state.plan
                    )
                    on_node_completed(state, payload_idx)
                elif task_kind == "recompress":
                    r_outcome = fut.result()
                    root_node = state.plan[state.root_index]
                    prev_id = (
                        root_node.node_id
                        if payload_idx == 0
                        else f"{root_node.node_id}__recompress_{payload_idx}"
                    )
                    r_trace = _make_node_trace(
                        root_node,
                        r_outcome,
                        override_node_id=f"{root_node.node_id}__recompress_{payload_idx + 1}",
                        override_call_kind="recompress",
                        override_child_ids=(prev_id,),
                        override_height=root_node.height + payload_idx + 1,
                        override_depth=state.recompression_rounds - 1 - payload_idx,
                        override_is_root=(payload_idx == state.recompression_rounds - 1),
                        plan_nodes=state.plan,
                    )
                    state.recompress_traces.append(r_trace)
                    state.current_root_summary = r_trace.text_summary
                    state.completed_recompression_rounds += 1
                    submit_recompress_or_readout(state)
                elif task_kind == "readout":
                    pred, r_calls, status, err = fut.result()
                    _finalize_doc(
                        state,
                        prediction=pred,
                        readout_calls=r_calls,
                        status=status,
                        error=err,
                    )
                    active_docs.pop(doc_idx, None)
                    admit_docs()
    finally:
        if checkpoint_fh is not None:
            checkpoint_fh.close()

    return [r for r in results if r is not None]


def tree_config_digest(payload: Mapping[str, Any]) -> str:
    return stable_digest(jsonable(dict(payload)))


__all__ = [
    "CallAuditRecord",
    "CallExecutionOutcome",
    "DEFAULT_META_REFUSAL_PATTERN",
    "FIXED_LLM_OPERATORS",
    "FIXED_OPERATOR_CHUNK_AND_AVERAGE",
    "FIXED_OPERATOR_EXACT_ADDITIVE_MERGE",
    "FIXED_OPERATOR_PROMPTED_CTREE",
    "META_REFUSAL_RE",
    "NO_MENTION_SENTINEL",
    "NodeCallTrace",
    "RolePromptPolicy",
    "TRUNCATION_POLICIES",
    "TreeExecutionTrace",
    "aggregate_llm_telemetry",
    "build_call_audit_records",
    "chunk_and_average_no_merge_g_artifact",
    "combine_delta_mass",
    "compile_meta_refusal_pattern",
    "count_tokens",
    "exact_additive_merge_g_artifact",
    "execute_llm_trees",
    "extract_section",
    "fixed_llm_operator_name",
    "has_any_section_header",
    "invoke_chat_with_refusal_guard",
    "is_all_sections_no_mention",
    "is_context_overflow_exception",
    "is_meta_refusal",
    "is_no_mention",
    "normalize_truncation_policy",
    "parse_delta_mass_json",
    "prepare_bounded_text",
    "prompted_ctree_g_artifact",
    "readout_delta_mass_rile",
    "summary_length_stats",
    "tree_config_digest",
    "try_sentinel_merge_bypass",
]
