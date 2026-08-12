"""Stateless conservative angular pooling for the v9 hardware scan."""

import math


def conservative_angular_min_pool(ranges, radius_bins=1, wraparound=True):
    """Expand each finite positive return without making any obstacle farther.

    The operation uses only the current scan.  For a radius of one it computes
    ``output[i] = min(input[i - 1], input[i], input[i + 1])`` over valid
    positive ranges.  Invalid zero/negative samples are retained rather than
    replaced so this filter never weakens a conservative input observation.
    """

    if isinstance(radius_bins, bool):
        raise ValueError("angular pool radius must be an integer")
    try:
        radius = int(radius_bins)
    except (TypeError, ValueError):
        raise ValueError("angular pool radius must be an integer")
    if radius != radius_bins or radius < 0:
        raise ValueError("angular pool radius must be a non-negative integer")

    source = [float(value) for value in ranges]
    count = len(source)
    if count == 0 or radius == 0:
        return list(source), 0

    output = list(source)
    changed_indices = set()
    for source_index, source_range in enumerate(source):
        if not math.isfinite(source_range) or source_range <= 0.0:
            continue
        for offset in range(-radius, radius + 1):
            destination = source_index + offset
            if wraparound:
                destination %= count
            elif destination < 0 or destination >= count:
                continue
            previous = output[destination]
            if math.isfinite(previous) and previous <= source_range:
                continue
            # Preserve zero and negative observations: treating them as invalid
            # and increasing their value could hide a conservative stop cue.
            if math.isfinite(previous) and previous <= 0.0:
                continue
            output[destination] = source_range
            if output[destination] != source[destination]:
                changed_indices.add(destination)

    return output, len(changed_indices)
