"""Equal-width interpolation nodes for one bounded tanh preactivation."""

from operator import index


def tanh_grid(lower, upper, segments):
    """Return segments + 1 knots, preserving both interval endpoints exactly."""
    if isinstance(segments, bool):
        raise ValueError("segments must be a positive integer")
    try:
        segments = index(segments)
    except TypeError as exc:
        raise ValueError("segments must be a positive integer") from exc
    if segments < 1:
        raise ValueError("segments must be a positive integer")
    step = (upper - lower) / segments
    return [lower + j * step for j in range(segments)] + [upper]
