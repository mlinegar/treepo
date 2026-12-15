"""LLM client and pure-LLM C-Tree utilities.

This package is import-light. Concrete providers and pure-LLM C-Tree operator
artifact builders are imported lazily so both ``from treepo.llm import ...``
and ``from treepo.methods._llm_tree import ...`` work in any import order.
"""

from __future__ import annotations

from treepo.llm.embedding import (
    DiskCachedEmbeddingClient,
    EmbeddingClient,
    HashingEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
    build_embedding_client,
)
from treepo.llm.json_records import (
    JSONRequestRecord,
    JSONResultRecord,
    TokenUsage,
    parse_json_object,
    validate_json_object,
)
from treepo.llm.openai_compatible import (
    ChatCompletionResult,
    ChatMessage,
    OpenAICompatibleChatClient,
    build_chat_client,
    render_chat_payload,
)

_LAZY_EXPORTS = {
    "NO_MENTION_SENTINEL": ("treepo.methods._llm_tree", "NO_MENTION_SENTINEL"),
    "RolePromptPolicy": ("treepo.methods._llm_tree", "RolePromptPolicy"),
    "chunk_and_average_no_merge_g_artifact": (
        "treepo.methods._llm_tree",
        "chunk_and_average_no_merge_g_artifact",
    ),
    "exact_additive_merge_g_artifact": (
        "treepo.methods._llm_tree",
        "exact_additive_merge_g_artifact",
    ),
    "prompted_ctree_g_artifact": (
        "treepo.methods._llm_tree",
        "prompted_ctree_g_artifact",
    ),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr_name = _LAZY_EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = [
    "ChatCompletionResult",
    "ChatMessage",
    "DiskCachedEmbeddingClient",
    "EmbeddingClient",
    "HashingEmbeddingClient",
    "JSONRequestRecord",
    "JSONResultRecord",
    "NO_MENTION_SENTINEL",
    "OpenAICompatibleChatClient",
    "OpenAICompatibleEmbeddingClient",
    "RolePromptPolicy",
    "TokenUsage",
    "build_chat_client",
    "build_embedding_client",
    "chunk_and_average_no_merge_g_artifact",
    "exact_additive_merge_g_artifact",
    "parse_json_object",
    "prompted_ctree_g_artifact",
    "render_chat_payload",
    "validate_json_object",
]
