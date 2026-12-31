"""Tests for image-chain degradation models."""

from prysm import degradations
from prysm.conf import config

import numpy as np
import pytest


def test_smear_ft_separates_horizontal_and_vertical_extents():
    fx = np.array([0, 0.25, 0.5])
    fy = np.array([[0], [0.125], [0.25]])
    sx = np.array([1, 2/np.pi, 0])
    sy = sx[:, None]
    for width, height, expected in [(2, 0, sx), (0, 4, sy), (2, 4, sx*sy)]:
        out = degradations.smear_ft(fx, fy, width, height)
        np.testing.assert_allclose(out, expected, atol=1e-15)
        assert out.dtype == config.precision


def test_smear_ft_requires_nonzero_extent():
    with pytest.raises(ValueError, match='one of width or height must be nonzero'):
        degradations.smear_ft(np.asarray([0]), np.asarray([0]), 0, 0)


def test_jitter_ft_zero_scale_is_unity():
    fr = np.asarray([0, 0.25, 0.5, 1])
    out = degradations.jitter_ft(fr, scale=0)
    np.testing.assert_allclose(out, np.ones_like(fr))
