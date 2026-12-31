"""Tests for deformable mirror rendering."""
import numpy as np
import pytest

from prysm import mathops
from prysm.coordinates import make_rotation_matrix
from prysm.resampling import CubicWarp
from prysm.x.dm import DM


@pytest.mark.parametrize('zoom, rot, nout', [
    (1, (0, 0, 0), (20, 24)),
    (0.5, (0, 0, 0), (13, 15)),
    (2, (0, 0, 0), (37, 45)),
    (1.3, (0, 0, 0), (26, 31)),
    (1, (17, 0, 0), (20, 24)),
    (1, (0, 25, 0), (20, 24)),
    (0.5, (11, 21, -9), (10, 12)),
    (0.73, (11, 21, -9), (17, 14)),
])
@pytest.mark.parametrize('wfe', [False, True])
def test_render_adjoint_matches_transposed_poke_matrix(zoom, rot, nout, wfe):
    y, x = np.mgrid[-10:10, -12:12]
    ifn = np.fft.ifftshift(np.exp(-(x*x + y*y)/(2*1.3**2)))
    dm = DM(ifn, nout, Nact=(4, 2), sep=4, shift=(0.3, -0.4),
            rot=rot, upsample=zoom)
    pokes = []
    for command in np.eye(dm.actuators.size):
        dm.update(command.reshape(dm.actuators.shape))
        surface = dm.render(wfe=wfe)
        assert surface.shape == nout
        pokes.append(surface.ravel())

    grad = np.random.default_rng(123).normal(size=nout)
    expected = np.asarray(pokes) @ grad.ravel()
    grad.flags.writeable = False
    back = dm.render_adjoint(grad, wfe=wfe)
    np.testing.assert_allclose(back, expected.reshape(dm.actuators.shape),
                               rtol=1e-12, atol=1e-12)


def test_fused_cubic_samples_input_after_inverse_rotation_and_shift():
    rng = np.random.default_rng(53)
    ifn = rng.normal(size=(21, 26))
    rot = (17, -6, 21)
    shift = (0.25, -0.7)
    zoom = (0.73, 1.1)
    shape = (15, 28)
    native = DM(ifn, ifn.shape, Nact=4, sep=3)
    native.update(rng.normal(size=(4, 4)))
    dm = DM(ifn, shape, Nact=4, sep=3, rot=rot, shift=shift,
            upsample=zoom)
    dm.update(native.actuators)
    y, x = np.indices(shape)
    x = (x - 14)/zoom[1] + 13
    y = (y - 7)/zoom[0] + 10
    R = make_rotation_matrix(rot)[:2, :2]
    xx, yy = np.linalg.solve(R, np.stack([x-12.5, y-10]).reshape(2, -1))
    xx = xx.reshape(shape) + 12.5 - shift[0]
    yy = yy.reshape(shape) + 10 - shift[1]
    expected = CubicWarp(xx, yy, ifn.shape)(native.render(wfe=False))
    np.testing.assert_allclose(dm.render(wfe=False), expected, atol=1e-11)


def test_dm_shift_drops_samples_outside_grid():
    ifn = np.zeros((16, 16))
    ifn[0, 0] = 1
    dm = DM(ifn, 16, Nact=2, sep=4, shift=(7, 0))
    dm.update(np.ones((2, 2)))
    expected = np.zeros_like(ifn)
    expected[[6, 10], 13] = 1
    np.testing.assert_allclose(dm.render(wfe=False), expected, atol=1e-14)


def test_dm_cupy_matches_numpy():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('no CUDA device')
    rng = np.random.default_rng(52)
    ifn = rng.normal(size=(20, 24))
    commands = rng.normal(size=(4, 4))
    grad = rng.normal(size=(15, 19))

    def evaluate(xp):
        dm = DM(xp.asarray(ifn), grad.shape, Nact=4, sep=3, shift=(0.2, -0.3),
                rot=(17, 3, 5), upsample=0.73)
        dm.update(xp.asarray(commands))
        return dm.render(), dm.render_adjoint(xp.asarray(grad))

    expected = evaluate(np)
    try:
        mathops.set_backend_to_cupy()
        actual = evaluate(cp)
    finally:
        mathops.set_backend_to_defaults()
    for x, y in zip(actual, expected):
        np.testing.assert_allclose(x.get(), y, atol=1e-10)
