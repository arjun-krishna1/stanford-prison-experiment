"""Typed errors shared by every provider adapter (re-exported from spe.llm)."""

from __future__ import annotations

from typing import Any

SETUP_DOC = "docs/SETUP.md"


class MissingKeyError(RuntimeError):
    def __init__(self, env_name: str = "SPE_ANTHROPIC_API_KEY", hint: str | None = None) -> None:
        msg = hint or (
            f"{env_name} is not set. Add the experiment's API key as the environment variable "
            f"{env_name} (not ANTHROPIC_API_KEY) and start a new session; see {SETUP_DOC}."
        )
        super().__init__(msg)
        self.env_name = env_name


class LLMError(RuntimeError):
    """Base for API failures surfaced by call(). `.cause` is the SDK exception."""

    def __init__(self, message: str, cause: BaseException | None = None):
        super().__init__(message)
        self.cause = cause
        self.request_id = getattr(cause, "request_id", None)


class AuthError(LLMError):
    """401/403: the key is invalid, revoked, or not allowed to do this."""


class InsufficientCreditError(LLMError):
    """402 billing error, no credit, or the workspace/organization spend limit was reached."""


class ModelNotFoundError(LLMError):
    """404 (or the provider's equivalent): model id unknown or not available to this account."""


class RateLimitedError(LLMError):
    """429 that persisted through the SDK's retries."""


class NetworkError(LLMError):
    """No HTTP response (connection failure or timeout)."""


class APIRequestError(LLMError):
    """Any other non-2xx response (400 invalid request, 5xx after retries, ...)."""


class ModelMismatchError(LLMError):
    """The response came from a different model (or, for pinned routers, provider) than requested.

    Raised AFTER the call has been written to the ledger (it was billed). `.result` holds the
    full CallResult so the caller can inspect or record it; it must not be used as the turn of
    the requested model.
    """

    def __init__(self, message: str, result: Any = None):
        super().__init__(message)
        self.result = result
        self.request_id = getattr(result, "request_id", None)
