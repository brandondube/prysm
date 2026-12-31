"""Tests to verify proper bayer functionality."""
import pytest

import numpy as np

from prysm import bayer

TEST_CFAs = ['rggb', 'bggr']


N = 100


@pytest.mark.parametrize('cfa', TEST_CFAs)
def test_decomposite_recomposite_inverse(cfa):
    data = np.random.rand(N, N)
    fwd = bayer.decomposite_bayer(data, cfa)
    rev = bayer.recomposite_bayer(*fwd, cfa=cfa)
    assert (data == rev).all()


@pytest.mark.parametrize('cfa, tile', [
    ('rggb', [[1, 2], [2, 3]]),
    ('bggr', [[3, 2], [2, 1]]),
])
def test_uniform_color_mosaic_and_demosaic(cfa, tile):
    plane = np.ones((10, 10))
    raw = bayer.composite_bayer(plane, 2*plane, 2*plane, 3*plane, cfa=cfa)
    np.testing.assert_array_equal(raw, np.tile(tile, (5, 5)))
    rgb = bayer.demosaic_malvar(raw, cfa)
    # The 5x5 filters touch the boundary in the outer two rows and columns.
    np.testing.assert_array_equal(rgb[2:-2, 2:-2], np.tile([1, 2, 3], (6, 6, 1)))


def test_wb_prescale_applies_cfa_order_in_place():
    mosaic = np.ones((4, 4), dtype=float)

    bayer.wb_prescale(mosaic, 2, 3, 5, 7, cfa='rggb')

    np.testing.assert_array_equal(mosaic[bayer.top_left], 2)
    np.testing.assert_array_equal(mosaic[bayer.top_right], 3)
    np.testing.assert_array_equal(mosaic[bayer.bottom_left], 5)
    np.testing.assert_array_equal(mosaic[bayer.bottom_right], 7)


def test_wb_prescale_safe_desaturates_all_channels_by_largest_ratio():
    mosaic = np.ones((2, 2), dtype=float)
    mosaic[bayer.top_left] = 12

    bayer.wb_prescale(mosaic, 2, 4, 6, 8, cfa='rggb', safe=True, saturation=6)

    np.testing.assert_allclose(mosaic[bayer.top_left], 6)
    np.testing.assert_allclose(mosaic[bayer.top_right], 1)
    np.testing.assert_allclose(mosaic[bayer.bottom_left], 1.5)
    np.testing.assert_allclose(mosaic[bayer.bottom_right], 2)


def test_wb_postscale_safe_includes_blue_and_gain():
    rgb = np.ones((2, 2, 3), dtype=float)
    rgb[..., 2] = 100

    bayer.wb_postscale(rgb, 2, 3, 5, safe=True, saturation=10)

    assert rgb.max() <= 10


def test_demosaic_malvar_promotes_unsigned_input_before_filtering():
    raw = np.arange(64, dtype=np.uint16).reshape(8, 8)

    actual = bayer.demosaic_malvar(raw)
    expected = bayer.demosaic_malvar(raw.astype(float))

    assert actual.dtype.kind == 'f'
    np.testing.assert_allclose(actual, expected)


def test_decomposite_cfa_is_case_insensitive():
    raw = np.arange(16).reshape(4, 4)
    lower = bayer.decomposite_bayer(raw, 'rggb')
    upper = bayer.decomposite_bayer(raw, 'RGGB')
    for a, b in zip(lower, upper):
        np.testing.assert_array_equal(a, b)


def test_wb_postscale_applies_rgb_gains_in_place():
    rgb = np.ones((2, 2, 3), dtype=float)

    bayer.wb_postscale(rgb, 2, 3, 5)

    np.testing.assert_array_equal(rgb[..., 0], 2)
    np.testing.assert_array_equal(rgb[..., 1], 3)
    np.testing.assert_array_equal(rgb[..., 2], 5)
