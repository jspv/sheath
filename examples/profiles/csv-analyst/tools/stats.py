"""Statistics helpers the model can call. They run in the host process, outside the sandbox,
so they validate every argument and return an ``Error: ...`` string instead of raising."""

import math


def percent_change(old: float, new: float) -> str:
    """The percent change from `old` to `new`, e.g. old=80, new=100 gives "+25.00%".
    `old` must be a non-zero number."""
    try:
        old, new = float(old), float(new)
    except (TypeError, ValueError):
        return "Error: old and new must be numbers."
    if not (math.isfinite(old) and math.isfinite(new)):
        return "Error: old and new must be finite numbers."
    if old == 0:
        return f"Error: old is 0, so the percent change to {new:g} is undefined."
    return f"{(new - old) / abs(old) * 100:+.2f}%"
