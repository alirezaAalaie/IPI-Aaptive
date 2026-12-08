"""
Dedicated credential resolution for the IPI Artifact Store.

The artifact store intentionally uses its own token environment variable / Kaggle
Secret (``IPI_STORE_HF_TOKEN``) and **never** falls back to ``HF_TOKEN``:

  - ``HF_TOKEN`` is scoped to downloading gated upstream base models (e.g. Llama).
  - ``IPI_STORE_HF_TOKEN`` is scoped strictly to reading/writing the private
    research artifact dataset repository on HuggingFace Hub.

Separating these credentials prevents accidental cross-account writes or leaking
model-download tokens into artifact storage operations.
"""
from __future__ import annotations

import os

STORE_TOKEN_ENV_VAR = "IPI_STORE_HF_TOKEN"

__all__ = [
    "STORE_TOKEN_ENV_VAR",
    "StoreAuthError",
    "resolve_store_token",
]


class StoreAuthError(RuntimeError):
    """Raised when the dedicated artifact store credential cannot be resolved."""


def resolve_store_token(
    token: str | None = None,
    *,
    env_var: str = STORE_TOKEN_ENV_VAR,
) -> str:
    """Resolve the HuggingFace token dedicated to the private artifact store.

    Lookup order:
      1. Explicit ``token`` argument (if non-empty after stripping).
      2. Environment variable ``os.environ[env_var]`` (default: ``IPI_STORE_HF_TOKEN``).
      3. Kaggle Secrets ``UserSecretsClient().get_secret(env_var)`` (when running on Kaggle).

    This function **never** falls back to ``HF_TOKEN``.

    Raises:
        StoreAuthError: If no non-empty token is found in any of the three locations.
    """
    if token is not None:
        cleaned = str(token).strip()
        if cleaned:
            return cleaned

    env_val = os.environ.get(env_var)
    if env_val is not None:
        cleaned = env_val.strip()
        if cleaned:
            return cleaned

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        secret = UserSecretsClient().get_secret(env_var)
        if secret is not None:
            cleaned = str(secret).strip()
            if cleaned:
                return cleaned
    except Exception:
        pass

    raise StoreAuthError(
        f"Artifact store token not found. Provide `token=...`, set environment variable "
        f"{env_var!r}, or add {env_var!r} to Kaggle Secrets. "
        f"Note: `HF_TOKEN` is intentionally NEVER used as a fallback because it is "
        f"reserved for downloading gated base models."
    )
