"""Tests for special segmented system handling."""
import numpy as np
import pytest

from prysm import coordinates, geometry, polynomials, segmented
from prysm.conf import config


def test_hex_coordinate_arithmetic_and_wrapped_direction():
    h1 = segmented.Hex(1, -1, 0)
    h2 = segmented.Hex(0, 1, -1)

    assert segmented.add_hex(h1, h2) == segmented.Hex(1, 0, -1)
    assert segmented.sub_hex(h1, h2) == segmented.Hex(1, -2, 1)
    assert segmented.mul_hex(h1, h2) == segmented.Hex(0, -1, 0)
    assert segmented.hex_dir(7) == segmented.hex_dir(1)


def test_composite_hexagonal_aperture_opd_is_limited_to_segments():
    x, y = coordinates.make_xy_grid(96, diameter=2)
    csa = segmented.CompositeHexagonalAperture(x, y, rings=1, segment_diameter=0.6, segment_separation=0.05)
    nms = [polynomials.noll_to_nm(j) for j in [1, 2]]

    grids, bases = csa.prepare_opd_bases(polynomials.zernike_nm_seq, nms)
    coefs = np.ones((len(csa.segment_ids), len(nms)))
    opd = csa.compose_opd(coefs)

    assert len(grids) == len(bases) == len(csa.segment_ids)
    assert np.count_nonzero(opd) > 0
    np.testing.assert_array_equal(opd != 0, csa.amp != 0)


def test_composite_keystone_aperture_center_and_segment_coefficients_contribute():
    x, y = coordinates.make_xy_grid(96, diameter=8)
    csa = segmented.CompositeKeystoneAperture(
        x, y,
        center_circle_diameter=2.4,
        rings=1,
        segments_per_ring=[6],
        ring_radius=0.9,
        radial_gap=.007,
    )
    center_nms = [polynomials.noll_to_nm(1)]
    segment_mns = [polynomials.xy_j_to_mn(2)]

    csa.prepare_opd_bases(
        polynomials.zernike_nm_seq,
        center_nms,
        polynomials.xy_seq,
        segment_mns,
        rotate_xyaxes=True,
        segment_basis_kwargs=dict(cartesian_grid=False),
    )
    opd = csa.compose_opd([1], np.ones((len(csa.segment_windows), len(segment_mns))))

    assert opd.shape == x.shape
    assert np.count_nonzero(opd[csa.center_window] * csa.center_mask) > 0
    assert np.count_nonzero(opd) > np.count_nonzero(opd[csa.center_window] * csa.center_mask)


def test_composite_keystone_supports_xy_basis_on_center():
    x, y = coordinates.make_xy_grid(96, diameter=8)
    csa = segmented.CompositeKeystoneAperture(
        x, y, center_circle_diameter=2.4, rings=1,
        segments_per_ring=[6], ring_radius=0.9, radial_gap=.007,
    )
    orders = [polynomials.xy_j_to_mn(2)]

    grids, bases = csa.prepare_opd_bases(
        polynomials.xy_seq, orders,
        polynomials.xy_seq, orders,
        rotate_xyaxes=True,
        center_basis_kwargs=dict(cartesian_grid=False),
        segment_basis_kwargs=dict(cartesian_grid=False),
    )

    assert grids[0][0].shape == csa.center_xx.shape
    assert grids[0][1].shape == csa.center_yy.shape
    assert bases[0].shape[0] == 1


def _strut(x, y, sdf=True):
    d = geometry.spider_sdf(2, .045, x, y, rotation=17)
    return d if sdf else geometry.rasterize(d)


def _check_obscured_aperture(amp, windows, masks, base, x, y, sdf):
    dx = x[0, 1] - x[0, 0]
    if sdf:
        blocked = _strut(x, y)
        expected = geometry.antialias(geometry.subtract(base, blocked), dx)
        # Exercise pixels in both edge ramps.
        assert np.any((abs(base) < dx/2) & (abs(blocked) < dx/2))
    else:
        expected = geometry.antialias(base, dx) * ~_strut(x, y, sdf=False)
    assert np.any((amp > 0) & (amp < 1))
    np.testing.assert_allclose(amp, expected, atol=1e-12)

    # The local OPD masks must cover the same pupil.
    combined = np.zeros_like(amp)
    for win, mask in zip(windows, masks):
        assert mask.dtype == amp.dtype
        combined[win] = np.maximum(combined[win], mask)
    np.testing.assert_array_equal(combined, amp)


@pytest.mark.parametrize('sdf', [True, False])
@pytest.mark.parametrize('angle', [0, 90])
def test_hexagonal_obscuration_matches_full_grid(sdf, angle):
    x, y = coordinates.make_xy_grid((105, 104), dx=.02)
    aperture = segmented.CompositeHexagonalAperture(
        x, y, 1, .411, .003, segment_angle=angle, exclude=(3,),
        obscuration=_strut, sdf=sdf)
    assert aperture.segment_ids == [0, 1, 2, 4, 5, 6]
    base = geometry.union(*(
        geometry.regular_polygon_sdf(6, aperture.vtov/2, x, y, center=c, rotation=angle)
        for c in aperture.all_centers))
    _check_obscured_aperture(aperture.amp, aperture.windows, aperture.local_masks,
                             base, x, y, sdf)


@pytest.mark.parametrize('sdf', [True, False])
def test_keystone_obscuration_matches_full_grid(sdf):
    x, y = coordinates.make_xy_grid((105, 104), dx=.02)
    aperture = segmented.CompositeKeystoneAperture(
        x, y, .73, 1, .41, 5, .007, azimuthal_gap=.012, rotation_per_ring=210,
        obscuration=_strut, sdf=sdf)
    r = np.hypot(x, y)
    ring = geometry.annulus_sdf(.372, .782, r)
    gaps = geometry.spider_sdf(5, .012, x, y, rotation=30)
    base = geometry.union(geometry.circle_sdf(.365, r), geometry.subtract(ring, gaps))
    windows = [aperture.center_window, *aperture.segment_windows]
    masks = [aperture.center_mask, *aperture.segment_masks]
    _check_obscured_aperture(aperture.amp, windows, masks, base, x, y, sdf)


def test_float_obscuration_preserves_fractional_coverage():
    x, y = coordinates.make_xy_grid(64, diameter=2)
    blocked = np.clip(.5 - x/.1, 0, 1)

    def obscuration(x, y, sdf=True):
        assert not sdf
        return blocked

    args = x, y, 1, .5, .01
    base = segmented.CompositeHexagonalAperture(*args)
    aperture = segmented.CompositeHexagonalAperture(*args, obscuration=obscuration, sdf=False)
    np.testing.assert_allclose(aperture.amp, base.amp * (1 - blocked))
    for win, mask, original in zip(aperture.windows, aperture.local_masks, base.local_masks):
        np.testing.assert_allclose(mask, original * (1 - blocked[win]))


def test_segment_helpers_return_signed_distances_before_rendering():
    x, y = coordinates.make_xy_grid(64, dx=.025)
    *_, hex_sdf = segmented._composite_hexagonal_aperture(1, .4, .02, x, y, exclude=())
    keystone = segmented._composite_keystone_aperture(x, y, .4, 1, .4, 6, None, .02, .02)
    for d in (hex_sdf, keystone['sdf']):
        assert d[32, 32] == pytest.approx(-.2)
        assert d[0, 0] > 0


def test_obscuration_called_once_on_full_grid_at_default_sdf_setting(monkeypatch):
    monkeypatch.setattr(config, 'precision', 32)
    x, y = coordinates.make_xy_grid(64, diameter=2)
    calls = []

    def obscuration(xx, yy, *, sdf):
        calls.append((xx is x, yy is y, sdf))
        return (abs(xx) - .05).astype(np.float64)

    aperture = segmented.CompositeHexagonalAperture(x, y, 1, .5, .01, obscuration=obscuration)
    assert calls == [(True, True, True)]
    assert aperture.amp.dtype == np.float32
    assert all(mask.dtype == np.float32 for mask in aperture.local_masks)
