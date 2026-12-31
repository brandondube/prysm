"""Unit tests for utility functions."""
import pytest

import numpy as np

from prysm import util


def test_rms_ignores_nonfinite_samples():
    assert util.rms(np.array([-3, 4, np.nan, np.inf])) == pytest.approx(np.sqrt(12.5))


def test_ecdf_binary_distribution():
    x, y = util.ecdf([1, 0, 1, 0])
    np.testing.assert_array_equal(x, [0, 0, 1, 1])
    np.testing.assert_array_equal(y, [0.25, 0.5, 0.75, 1])


def test_sort_xy():
    x = np.linspace(10, 0, 10)
    y = np.linspace(1, 10, 10)
    xx, yy = util.sort_xy(x, y)
    assert xx == tuple(reversed(x))
    assert yy == tuple(reversed(y))


def test_Sa_gives_correct_value():
    ary = np.array([1, 2, 3, 4, 5])
    assert util.Sa(ary) == 1.2
