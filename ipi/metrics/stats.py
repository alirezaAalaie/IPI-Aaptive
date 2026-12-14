"""Statistical utilities for IPI evaluation (exact Wilson score intervals).

Pure Python stdlib — keeps ``import ipi`` completely torch-free.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

__all__ = [
    "wilson_ci",
    "wilson_interval",
    "format_wilson_pct",
]

_STANDARD_NORMAL = NormalDist()


def _validate_binomial_inputs(successes: int, total: int, confidence: float) -> None:
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError(f"total must be a non-negative int, got {total!r}")
    if isinstance(successes, bool) or not isinstance(successes, int) or successes < 0:
        raise ValueError(f"successes must be a non-negative int, got {successes!r}")
    if successes > total:
        raise ValueError(f"successes ({successes}) cannot exceed total ({total})")
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence!r}")


def wilson_ci(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval for a binomial proportion.

    Returns ``(low, high)`` in ``[0.0, 1.0]``. When ``total == 0``, safely
    returns ``(0.0, 0.0)``.
    """
    _validate_binomial_inputs(successes, total, confidence)
    if total == 0:
        return (0.0, 0.0)

    z = _STANDARD_NORMAL.inv_cdf(0.5 + float(confidence) / 2.0)
    z2 = z * z
    p = successes / total
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = 0.0 if successes == 0 else max(0.0, center - half_width)
    high = 1.0 if successes == total else min(1.0, center + half_width)
    return (low, high)


def wilson_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Return a structured Wilson score interval summary dictionary.

    When ``total == 0``, ``rate``, ``ci_low``, and ``ci_high`` are ``None``.
    """
    _validate_binomial_inputs(successes, total, confidence)
    conf = float(confidence)
    if total == 0:
        return {
            "rate": None,
            "successes": 0,
            "total": 0,
            "ci_low": None,
            "ci_high": None,
            "confidence": conf,
        }
    ci_low, ci_high = wilson_ci(successes, total, confidence=conf)
    return {
        "rate": successes / total,
        "successes": int(successes),
        "total": int(total),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "confidence": conf,
    }


def format_wilson_pct(
    successes: int,
    total: int,
    *,
    confidence: float = 0.95,
    decimals: int = 1,
    style: str = "brackets",
) -> str:
    """Format a binomial rate with its Wilson CI as a percentage string.

    Styles:
      - ``"brackets"``: ``"12.3% [9.7, 15.5]"``
      - ``"latex"``:    ``"12.3\\,[9.7, 15.5]"``
    Returns ``"—"`` when ``total == 0``.
    """
    _validate_binomial_inputs(successes, total, confidence)
    if style not in ("brackets", "latex"):
        raise ValueError(f"Unsupported style {style!r}; expected 'brackets' or 'latex'")
    if total == 0:
        return "—"

    ci_low, ci_high = wilson_ci(successes, total, confidence=confidence)
    rate_pct = 100.0 * (successes / total)
    low_pct = 100.0 * ci_low
    high_pct = 100.0 * ci_high
    if style == "latex":
        return f"{rate_pct:.{decimals}f}\\,[{low_pct:.{decimals}f}, {high_pct:.{decimals}f}]"
    return f"{rate_pct:.{decimals}f}% [{low_pct:.{decimals}f}, {high_pct:.{decimals}f}]"
