"""Custom exceptions for VKR RAG System.

Each exception carries a ``user_message`` shown in the Streamlit UI.
Technical details are logged separately; the user sees only the clean message.
"""


class VKRError(Exception):
    """Base exception for all VKR project errors.

    Args:
        user_message: Human-readable message (Russian) for the UI.
        detail: Optional technical detail for logging.
    """

    def __init__(self, user_message: str, detail: str = "") -> None:
        self.user_message = user_message
        self.detail = detail
        super().__init__(user_message if not detail else f"{user_message} ({detail})")


# -- Config / environment -------------------------------------------------

class ConfigError(VKRError):
    """Missing or invalid configuration (API keys, env vars)."""


# -- LLM ------------------------------------------------------------------

class LLMError(VKRError):
    """Any failure during LLM generation."""


class LLMRateLimitError(LLMError):
    """Rate limit exhausted on the LLM provider."""


class LLMTimeoutError(LLMError):
    """LLM request timed out or network unreachable."""


# -- Embeddings ------------------------------------------------------------

class EmbeddingError(VKRError):
    """Embedding model load or encode failure."""


# -- Vector store ----------------------------------------------------------

class VectorStoreError(VKRError):
    """ChromaDB operation failure."""


# -- BM25 / indexing -------------------------------------------------------

class IndexNotReadyError(VKRError):
    """BM25 index not built or Mystem unavailable."""


# -- Corpus ----------------------------------------------------------------

class CorpusError(VKRError):
    """Corpus file missing, malformed, or unreadable."""


# -- Pipeline --------------------------------------------------------------

class PipelineError(VKRError):
    """Wraps unexpected errors inside a RAG pipeline."""
