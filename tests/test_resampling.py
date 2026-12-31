"""Tests for image resampling and adjoints."""
import numpy as np
import pytest

from prysm import resampling
from prysm.fttools import fftrange


@pytest.mark.parametrize('grid', [False, True])
def test_cubic_warp_nonuniform_descending_axes(grid):
    x = np.array([8., 5., 3., 0., -1.])
    y = np.array([-4., -1., 0., 2., 6.])
    data = 2*y[:, None] + 1j*x
    if grid:
        x, y = np.meshgrid(x, y)
    xx, yy = np.array([0.25, 4.75]), np.array([[-0.5], [1.5]])
    op = resampling.CubicWarp.from_coordinates(x, y, xx, yy)
    np.testing.assert_allclose(op(data), 2*yy + 1j*xx)


def test_cubic_warp_physical_bounds_and_adjoint():
    x = [3, 1, -2]
    y = [0, 2]
    op = resampling.CubicWarp.from_coordinates(
        x, y, [3, -2, 1.5, 3.01, -2.01, 1, 1, np.nan], [0, 2, 1, 0, 1, -0.1, 2.1, 1])
    data = np.arange(6.).reshape(2, 3)
    out = op(data)
    np.testing.assert_array_equal(out[:2], [0, 5])
    assert np.isfinite(out[2])
    assert np.isnan(out[3:]).all()
    grad = np.arange(8.)
    grad[3:] = np.nan
    np.testing.assert_allclose(np.vdot(out[:3], grad[:3]), np.vdot(data, op.adjoint(grad)))


@pytest.mark.parametrize('axis', [[1, 1], [1, 3, 2]])
def test_cubic_warp_requires_monotone_axes(axis):
    with pytest.raises(ValueError, match='monotone'):
        resampling.CubicWarp.from_coordinates(axis, [0], 1, 0)


@pytest.mark.parametrize('zoom', [0, -1, (1, 0.01), (1,), (1, 2, 3)])
@pytest.mark.parametrize('factory', [resampling.CubicWarp.from_transform,
                                     resampling.FourierResampler])
def test_invalid_zoom(factory, zoom):
    with pytest.raises(ValueError, match='zoom'):
        factory((5, 6), zoom)


def test_cubic_warp_combines_shift_homography_and_zoom():
    img = np.arange(9*12, dtype=float).reshape(9, 12)
    transform = np.array([[1., 0.25, 0.], [0., 1., 0.], [0., 0., 1.]])
    op = resampling.CubicWarp.from_transform(img.shape, (1.5, 0.7), transform,
                                             shift=(0.3, -0.2))
    y, x = np.indices((13, 8))
    y = (y-6)/1.5 + 4
    x = (x-4)/0.7 + 6
    expected = resampling.CubicWarp(x - 0.25*y - 0.3, y + 0.2, img.shape)(img)
    np.testing.assert_allclose(op(img), expected, atol=1e-12)


def test_warp_identity_coordinates_returns_input():
    z = np.arange(16, dtype=float).reshape(4, 4)
    yy, xx = np.indices(z.shape)

    out = resampling.CubicWarp(xx, yy, z.shape)(z)

    np.testing.assert_allclose(out, z, atol=1e-14)


def test_warp_catmull_rom_midpoints():
    # At a half pixel the four weights are (-1, 9, 9, -1)/16.
    img = np.array([[1., 3., 5., 11.]])
    x = np.array([[-0.1, 0.5, 1.5, 2.5, 3.1]])
    out = resampling.CubicWarp(x, 0, img.shape)(img)
    np.testing.assert_allclose(out, [[0, 28/16, 60/16, 136/16, 0]])


def test_warp_reproduces_quadratic_interior():
    y, x = np.indices((7, 8))
    img = x**2 - 3*x*y + 2*y**2
    xx, yy = np.meshgrid([1.25, 4.7, 5.2], [1.6, 3.5])
    out = resampling.CubicWarp(xx, yy, img.shape)(img)
    np.testing.assert_allclose(out, xx**2 - 3*xx*yy + 2*yy**2, atol=1e-13)


@pytest.mark.parametrize('shape', [(8, 11), (2, 3), (1, 7)])
def test_warp_adjoint_at_edges_and_outside(shape):
    rng = np.random.default_rng(123)
    img = rng.normal(size=shape) + 1j*rng.normal(size=shape)
    ny, nx = shape
    x, y = np.meshgrid([-0.1, 0, 0.25, nx-1.2, nx-1, nx],
                       [-1, 0, 0.4, ny-1.3, ny-1, ny-0.9])
    grad = rng.normal(size=x.shape) + 1j*rng.normal(size=x.shape)

    op = resampling.CubicWarp(x, y, shape)
    out = op(img)
    back = op.adjoint(grad)
    np.testing.assert_allclose(np.vdot(out, grad), np.vdot(img, back),
                               rtol=1e-12, atol=1e-12)


def test_cubic_warp_all_samples_outside():
    xx = np.full((3, 4), -1.)
    op = resampling.CubicWarp(xx, xx, (5, 6), dtype=np.float32)
    assert op.matrix.dtype == np.float32
    assert op.matrix.nnz == 0
    np.testing.assert_array_equal(op(np.ones((5, 6))), np.zeros((3, 4)))
    np.testing.assert_array_equal(op.adjoint(np.ones((3, 4))), np.zeros((5, 6)))


def test_fourier_resampler_integer_strides_match_direct_fourier_sum():
    rng = np.random.default_rng(123)
    f = rng.normal(size=(21, 26)) + 1j*rng.normal(size=(21, 26))
    op = resampling.FourierResampler(f.shape, (1/3, 0.5))
    assert op.mdft is None
    spectrum = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(f)))
    x, y = fftrange(26), fftrange(21)
    ex = np.exp(2j*np.pi*np.outer(fftrange(13)*2, x)/26)
    ey = np.exp(2j*np.pi*np.outer(fftrange(7)*3, y)/21)
    expected = ey @ spectrum @ ex.T / f.size
    np.testing.assert_allclose(op(f), expected, atol=1e-12)


def test_fourier_resampler_reuses_forward_and_adjoint_bases():
    op = resampling.FourierResampler((9, 12), 1.3)
    field = np.eye(9, 12)
    out = op(field)
    grad = op.adjoint(out)
    mdft, conjugate = op.mdft, op.mdft._ExC
    np.testing.assert_allclose(op.adjoint(op(2*field)), 2*grad, atol=1e-12)
    assert op.mdft is mdft
    assert op.mdft._ExC is conjugate
