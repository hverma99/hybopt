import math
import random

import pytest

from hybopt.tanh_grid import tanh_grid


@pytest.mark.parametrize("segments", [0, -1, 1.5, True])
def test_invalid_piece_count(segments):
    with pytest.raises(ValueError, match="positive integer"):
        tanh_grid(-1, 1, segments)


@pytest.mark.parametrize("segments", [1, 4, 8, 16])
def test_chord_accuracy_and_refinement(segments):
    rng = random.Random(524)
    for _ in range(50):
        lower, upper = sorted(rng.uniform(-8, 8) for _ in range(2))
        knots = tanh_grid(lower, upper, segments)
        finer = tanh_grid(lower, upper, 2 * segments)
        assert knots == pytest.approx(finer[::2])
        assert (knots[0], knots[-1]) == (lower, upper)
        for a, b in zip(knots, knots[1:]):
            assert b > a
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                value = math.tanh(a + fraction * (b - a))
                chord = (1 - fraction) * math.tanh(a) + fraction * math.tanh(b)
                bound = (b - a) ** 2 / (6 * math.sqrt(3))
                assert abs(value - chord) <= bound + 1e-14
                if a >= 0:
                    assert chord <= value + 1e-14
                if b <= 0:
                    assert chord >= value - 1e-14
