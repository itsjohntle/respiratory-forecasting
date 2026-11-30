from itertools import pairwise
import math


def _to_floats(name, items):
    try:
        floats = [float(x) for x in items]
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be a sequence of numbers.") from e

    if not all(math.isfinite(x) for x in floats):
        raise ValueError(f"{name} must not contain NaN or infinite values.")

    return floats


def _sort_quantiles(levels, values):
    pairs = sorted(zip(levels, values))
    levels, values = zip(*pairs)
    return levels, values


def interval_score(lower, upper, y, alpha):
    """Interval score against truth y."""

    # IS = (upper - lower) + (2 / alpha) * miss

    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

    if lower > upper:
        raise ValueError(f"lower ({lower}) must not exceed upper ({upper})")

    width = upper - lower

    if y > upper:
        miss = y - upper
    elif y < lower:
        miss = lower - y
    else:
        miss = 0

    penalty = (2 / alpha) * miss

    return width + penalty


def wis(levels, values, y):
    """Weighted interval score of a quantile forecast against truth y."""

    # Input Validation

    levels = _to_floats("levels", levels)
    values = _to_floats("values", values)
    y = _to_floats("y", [y])[0]

    if len(levels) != len(values):
        raise ValueError(
            f"Levels and values must be the same length, got {len(levels)} and {len(values)}"
        )

    if not all(0 < level < 1 for level in levels):
        raise ValueError("Levels must be strictly between 0 and 1.")

    levels = [round(level, 6) for level in levels]

    if 0.5 not in levels:
        raise ValueError("Median is not found in levels.")

    levels, values = _sort_quantiles(levels, values)

    if not all(a < b for a, b in pairwise(levels)):
        raise ValueError("Duplicate levels are not allowed.")

    if not all(a <= b for a, b in pairwise(values)):
        raise ValueError("Quantile values must not decrease as levels increase.")

    # Weighted Interval Scoring

    lookup = dict(zip(levels, values))

    for level in levels:
        partner = round(1 - level, 6)
        if partner not in lookup:
            raise ValueError(f"Level {level} has no matching level {partner}")

    wis_score = 0.5 * abs(y - lookup[0.5])
    K = 0

    for level in levels:
        if level >= 0.5:
            continue

        upper_level = round(1 - level, 6)

        if upper_level not in lookup:
            raise ValueError(f"Level {level} has no matching upper level {upper_level}")

        alpha = 2 * level

        IS = interval_score(lookup[level], lookup[upper_level], y, alpha)

        K += 1
        wis_score += (alpha / 2) * IS

    return wis_score / (K + 0.5)
