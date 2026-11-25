from itertools import pairwise


def _sort_quantiles(levels, values):
    pairs = list(zip(levels, values))

    pairs = sorted(pairs)

    levels, values = zip(*pairs)

    return levels, values

def interval_score(lower, upper, y, alpha):
    """Interval score against truth y."""

    # IS = (upper - lower) + (2 / alpha) * miss
    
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

    if len(levels) != len(values):
        raise ValueError(
            f"Levels and values must be the same length, got {len(levels)} and {len(values)}"
        )

    if 0.5 not in levels:
        raise ValueError("Median is not found in levels.")

    levels, values = _sort_quantiles(levels, values)

    if not all(a < b for a, b in pairwise(levels)):
        raise ValueError("Duplicate levels are not allowed.")

    if not all(a <= b for a, b in pairwise(values)):
        raise ValueError("Quantile values must not decrease as levels increase.")
