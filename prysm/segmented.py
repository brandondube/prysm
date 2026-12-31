"""Tools for working with segmented systems."""
import math
import inspect
import numbers
from collections import namedtuple

# truenp: hex centers are computed on the host.
import numpy as truenp

from .conf import config
from .mathops import np
from .geometry import (
    regular_polygon_sdf, circle_sdf, annulus_sdf, spider_sdf,
    union, intersect, subtract, antialias,
)
from .coordinates import cart_to_polar, polar_to_cart
from .polynomials import sum_of_2d_modes

FLAT_TO_FLAT_TO_VERTEX_TO_VERTEX = 1.1547005383792515  # 2/sqrt(3)
VERTEX_TO_VERTEX_TO_FLAT_TO_FLAT = 1 / FLAT_TO_FLAT_TO_VERTEX_TO_VERTEX


Hex = namedtuple('Hex', ['q', 'r', 's'])


def add_hex(h1, h2):
    """Add two hex coordinates together."""
    q = h1.q + h2.q
    r = h1.r + h2.r
    s = h1.s + h2.s
    return Hex(q, r, s)


def sub_hex(h1, h2):
    """Subtract two hex coordinates."""
    q = h1.q - h2.q
    r = h1.r - h2.r
    s = h1.s - h2.s
    return Hex(q, r, s)


def mul_hex(h1, h2):
    """Multiply two hex coordinates."""
    q = h1.q * h2.q
    r = h1.r * h2.r
    s = h1.s * h2.s
    return Hex(q, r, s)


# as given
hex_dirs = [
    Hex(1, 0, -1), Hex(1, -1, 0), Hex(0, -1, 1),
    Hex(-1, 0, 1), Hex(-1, 1, 0), Hex(0, 1, -1)
]


def hex_dir(i):
    """Hex direction associated with a given integer, wrapped at 6."""
    return hex_dirs[i % 6]  # wrap dirs at 6 (there are only 6)


def hex_neighbor(h, direction):
    """Neighboring hex in a given direction."""
    return add_hex(h, hex_dir(direction))


def hex_to_xy(h, radius, rot=90):
    """Convert hexagon coordinate to (x,y), if all hexagons have a given radius and rotation."""  # NOQA - length
    if rot == 90:
        x = 3/2 * h.q
        y = VERTEX_TO_VERTEX_TO_FLAT_TO_FLAT * h.q + truenp.sqrt(3) * h.r
    else:
        x = truenp.sqrt(3) * h.q + VERTEX_TO_VERTEX_TO_FLAT_TO_FLAT * h.r
        y = 3/2 * h.r
    return x*radius, y*radius


def scale_hex(h, k):
    """Scale a hex coordinate by some constant factor."""
    return Hex(h.q * k, h.r * k, h.s * k)


def hex_ring(radius):
    """Compute all hex coordinates in a given ring."""
    start = Hex(-radius, radius, 0)
    tile = start
    results = []
    # there are 6*r hexes per ring (the i)
    # the j ensures that we reset the direction we travel every time we reach a
    # 'corner' of the ring.
    for i in range(6):
        for j in range(radius):
            results.append(tile)
            tile = hex_neighbor(tile, i)

    # rotate one so that the first element is 'north'
    for _ in range(radius):
        results.append(results.pop(0))  # roll < radius > elements so that the first element is "north"  # NOQA - length

    return results


def _local_window(cy, cx, center, dx, samples_per_seg, x, y):
    if isinstance(samples_per_seg, int):
        samples_per_seg = (samples_per_seg, samples_per_seg)

    offset_x = cx + int(center[0]/dx) - samples_per_seg[0]
    offset_y = cy + int(center[1]/dx) - samples_per_seg[1]

    upper_x = offset_x + (2*samples_per_seg[0])
    upper_y = offset_y + (2*samples_per_seg[1])

    # clamp the offsets
    if offset_x < 0:
        offset_x = 0
    if offset_x > x.shape[1]:
        offset_x = x.shape[1]
    if offset_y < 0:
        offset_y = 0
    if offset_y > y.shape[0]:
        offset_y = y.shape[0]
    if upper_x < 0:
        upper_x = 0
    if upper_x > x.shape[1]:
        upper_x = x.shape[1]
    if upper_y < 0:
        upper_y = 0
    if upper_y > y.shape[0]:
        upper_y = y.shape[0]

    return slice(offset_y, upper_y), slice(offset_x, upper_x)


def _render_aperture(x, y, aperture_sdf, windows, segment_sdfs, obscuration, sdf):
    """Render the pupil and OPD masks with the same obscuration."""
    dx = x[0, 1] - x[0, 0]
    obscuration_sdf = transmission = None
    if obscuration is not None:
        blocked = np.asarray(obscuration(x, y, sdf=sdf), dtype=config.precision)
        if sdf:
            obscuration_sdf = blocked
        else:
            transmission = 1 - blocked

    def render(d, win):
        if obscuration_sdf is not None:
            d = subtract(d, obscuration_sdf[win])
        mask = antialias(d, dx)
        if transmission is not None:
            mask *= transmission[win]
        return mask

    amp = render(aperture_sdf, ...)
    masks = [render(d, win) for d, win in zip(segment_sdfs, windows)]
    return amp, masks


class CompositeHexagonalAperture:
    """An aperture composed of several hexagonal segments."""

    def __init__(self, x, y, rings, segment_diameter, segment_separation,
                 segment_angle=90, exclude=(), *, obscuration=None, sdf=True):
        """Create a new CompositeHexagonalAperture.

        Parameters
        ----------
        x : ndarray
            array of x sample positions, of shape (m, n)
        y : ndarray
            array of y sample positions, of shape (m, n)
        rings : int
            number of rings in the structure
        segment_diameter : float
            flat-to-flat diameter of each segment, same units as x
        segment_separation : float
            edge-to-nearest-edge distance between segments, same units as x
        segment_angle : float, optional, {0, 90}
            rotation angle of each segment
        exclude : sequence of int
            which segment numbers to exclude.
            defaults to all segments included.
            The 0th segment is the center of the array.
            Other segments begin from the "up" orientation and count clockwise.
        obscuration : callable, optional
            obscuration(x, y, sdf=True) returns signed distance, negative
            inside the obscuration. With sdf=False, return a boolean or
            floating-point raster, 1 where blocked and 0 where clear.
        sdf : bool, optional
            subtract the obscuration before antialiasing. If False,
            multiply the antialiased aperture by 1 minus the raster.

        """
        (
            self.vtov,
            self.all_centers,
            self.windows,
            self.local_coords,
            local_sdfs,
            self.segment_ids,
            aperture_sdf,
        ) = _composite_hexagonal_aperture(rings, segment_diameter, segment_separation,
                                          x, y, segment_angle, exclude)
        self.amp, self.local_masks = _render_aperture(
            x, y, aperture_sdf, self.windows, local_sdfs, obscuration, sdf)

        self.x = x
        self.y = y
        self.segment_diameter = segment_diameter
        self.segment_separation = segment_separation
        self.segment_angle = segment_angle
        self.exclude = exclude

    def prepare_opd_bases(self, basis_func, orders, basis_func_kwargs=None, normalization_radius=None):  # NOQA - length
        """Prepare the polynomial bases for per-segment phase errors.

        Parameters
        ----------
        basis_func : callable
            called with orders and either r/t or x/y keyword grids.
        orders : iterable
            polynomial orders or indices.
        basis_func_kwargs : dict, optional
            extra keyword arguments for basis_func.
        normalization_radius : float or 2-tuple, optional
            normalization radius.  Defaults to half the segment
            vertex-to-vertex diameter.

        """
        if normalization_radius is None:
            normalization_radius = self.vtov/2

        if not isinstance(normalization_radius, (tuple, list)):
            normalization_radius = (normalization_radius, normalization_radius)

        if basis_func_kwargs is None:
            basis_func_kwargs = {}

        # first thing to do, does basis_func take radial kwargs?
        sig = inspect.signature(basis_func)
        params = sig.parameters
        gridcache = {}
        polycache = {}
        grids = []
        bases = []
        if 'r' in params and 't' in params:
            nr = normalization_radius[0]
            # there is high duplicity in most cases, e.g.
            # a JWST-esque aperture painted on a 6.5m diameter
            # array has 5 unique local grids, which with 18 segments
            # means removing over 66% of the work and memory usage
            # here we have three collections,
            # gridcache is the unique grids
            # grids is the grid for each segment, which may contain many
            # duplicate elements but simplifies access for downstream routines,
            # and polynomials which is the polynomial base for each segment,
            # with the same duplicate note as the grids
            for x, y in self.local_coords:
                corner = float(x[0, 0])  # for Cupy support
                key = (corner, *x.shape)
                if key not in gridcache:
                    r, t = cart_to_polar(x, y)
                    r /= nr
                    basis = list(basis_func(orders, r=r, t=t, **basis_func_kwargs))  # NOQA - length
                    basis = np.asarray(basis)
                    gridcache[key] = r, t
                    polycache[key] = basis
                else:
                    r, t = gridcache[key]
                    basis = polycache[key]

                grids.append((r, t))
                bases.append(basis)
        else:
            # assume x, y are the kwargs
            for x, y in self.local_coords:
                corner = float(x[0, 0])  # for Cupy support
                key = (corner, *x.shape)
                if key not in gridcache:
                    xx = x / normalization_radius[0]
                    yy = y / normalization_radius[1]
                    basis = list(basis_func(orders, x=xx, y=yy, **basis_func_kwargs))  # NOQA - length
                    basis = np.asarray(basis)
                    gridcache[key] = xx, yy
                    polycache[key] = basis
                else:
                    xx, yy = gridcache[key]
                    basis = polycache[key]

                grids.append((xx, yy))
                bases.append(basis)

        self.opd_bases = bases
        self.opd_grids = grids
        return grids, bases

    def compose_opd(self, coefs, out=None):
        """Compose per-segment optical path error.

        Parameters
        ----------
        coefs : iterable
            coefficients for each present segment.  Array shape is
            (len(self.segment_ids), len(orders)).
        out : ndarray
            array to insert OPD into, allocated if None

        Returns
        -------
        ndarray
            OPD map of real datatype

        """
        if out is None:
            out = np.zeros_like(self.x)
        for win, mask, base, c in zip(self.windows, self.local_masks, self.opd_bases, coefs):  # NOQA - length
            tile = sum_of_2d_modes(base, c)
            tile *= mask
            out[win] += tile

        return out


def _composite_hexagonal_aperture(rings, segment_diameter, segment_separation, x, y, segment_angle=90, exclude=(0,)):    # NOQA - length
    """Return hexagon geometry and signed distances, +inf outside the windows."""
    if segment_angle not in {0, 90}:
        raise ValueError('can only synthesize composite apertures with hexagons along a cartesian axis')

    segment_vtov = segment_diameter * FLAT_TO_FLAT_TO_VERTEX_TO_VERTEX
    rseg = segment_vtov / 2
    pitch = (segment_diameter + segment_separation) * FLAT_TO_FLAT_TO_VERTEX_TO_VERTEX / 2
    dx = x[0, 1] - x[0, 0]
    # Include the antialias ramp and allow for rounding the window origin.
    samples_per_seg = math.ceil(rseg / dx) + 2
    cx = x.shape[1] // 2
    cy = y.shape[0] // 2

    aperture_sdf = np.full(x.shape, np.inf, dtype=config.precision)
    local_sdfs = []
    local_coords = []
    segment_ids = []
    all_centers = []
    windows = []
    hexes = [Hex(0, 0, 0)]
    for i in range(1, rings+1):
        hexes.extend(hex_ring(i))

    exclude = set(exclude)
    for segment_id, h in enumerate(hexes):
        if segment_id in exclude:
            continue

        center = hex_to_xy(h, pitch, rot=segment_angle)
        win = _local_window(cy, cx, center, dx, samples_per_seg, x, y)
        xx, yy = x[win], y[win]
        d = regular_polygon_sdf(6, rseg, xx, yy, center=center, rotation=segment_angle)
        d = np.asarray(d, dtype=config.precision)
        aperture_sdf[win] = union(aperture_sdf[win], d)
        local_sdfs.append(d)
        local_coords.append((xx-center[0], yy-center[1]))
        segment_ids.append(segment_id)
        all_centers.append(center)
        windows.append(win)

    return segment_vtov, all_centers, windows, local_coords, local_sdfs, segment_ids, aperture_sdf


class CompositeKeystoneAperture:
    """Composite apertures with keystone shaped segments."""
    def __init__(self, x, y, center_circle_diameter,
                 rings, ring_radius, segments_per_ring, radial_gap, azimuthal_gap=None,    # NOQA - length
                 rotation_per_ring=None, *, obscuration=None, sdf=True):
        """Create a new CompositeKeystoneAperture.

        Parameters
        ----------
        x : ndarray
            array of x sample positions, of shape (m, n)
        y : ndarray
            array of y sample positions, of shape (m, n)
        center_circle_diameter : float
            diameter of the circular supersegment at the center of the aperture
        rings : int
            number of rings in the aperture
        ring_radius : float or Iterable
            the radius of each ring, i.e. (OD-ID).  Can be an iterable for
            variable radius of each ring
        segments_per_ring : int or Iterable
            number of segments in a given ring.  Can be an iterable for variable
            segment count in each ring
        radial_gap : float or Iterable
            gap between each ring radially in the aperture
        azimuthal_gap : float or Iterable, optional
            gap between segments in each ring, if None same as radial_gap
        rotation_per_ring : float or Iterable, optional
            rotation of each ring.  None staggers rings to avoid aligned gaps.
        obscuration : callable, optional
            obscuration(x, y, sdf=True) returns signed distance, negative
            inside the obscuration. With sdf=False, return a boolean or
            floating-point raster, 1 where blocked and 0 where clear.
        sdf : bool, optional
            subtract the obscuration before antialiasing. If False,
            multiply the antialiased aperture by 1 minus the raster.

        """
        if azimuthal_gap is None:
            azimuthal_gap = radial_gap

        pak = _composite_keystone_aperture(
            x, y, center_circle_diameter, rings, ring_radius, segments_per_ring,
            rotation_per_ring, radial_gap, azimuthal_gap)

        cs = pak['center_segment']
        ks = pak['keystones']
        self.center_xx = cs['x']
        self.center_yy = cs['y']
        self.center_rr = cs['r']
        self.center_tt = cs['t']
        self.center_window = cs['window']

        self.segment_centers = ks['centers']
        self.segment_corners = ks['corners']
        self.segment_ids_ods = ks['ids_ods']
        self.segment_windows = ks['windows']
        self.segment_grids = ks['local_xy']
        self.segment_rotations = ks['rotations']
        self.segment_ledges = ks['left_edges']
        self.segment_redges = ks['right_edges']
        self.segment_radial_diameters = ks['radial_diameters']
        self.segment_ids = ks['ids']

        self.amp, masks = _render_aperture(
            x, y, pak['sdf'], [self.center_window, *self.segment_windows],
            [cs['sdf'], *ks['sdfs']], obscuration, sdf)
        self.center_mask, *self.segment_masks = masks

        self.x = x
        self.y = y
        self.center_circle_diameter = center_circle_diameter
        self.radial_gap = radial_gap
        self.azimuthal_gap = azimuthal_gap
        self.rings = rings
        self.ring_radius = ring_radius
        self.segments_per_ring = segments_per_ring
        self.rotation_per_ring = rotation_per_ring

    def prepare_opd_bases(self, center_basis, center_orders,
                          segment_basis, segment_orders,
                          center_basis_kwargs=None, segment_basis_kwargs=None,
                          rotate_xyaxes=False):
        """Prepare the polynomial bases for per-segment phase errors.

        Parameters
        ----------
        center_basis, segment_basis : callable
            called with orders and either r/t or x/y keyword grids.
        center_orders, segment_orders : iterable
            polynomial orders or indices.
        center_basis_kwargs, segment_basis_kwargs : dict, optional
            extra keyword arguments for each basis function.
        rotate_xyaxes : bool, optional
            rotate segment x/y bases into the local radial frame.

        """
        if center_basis_kwargs is None:
            center_basis_kwargs = {}

        if segment_basis_kwargs is None:
            segment_basis_kwargs = {}

        bases = []
        grids = []

        # take care of the center first
        sig = inspect.signature(center_basis)
        params = sig.parameters
        if 'r' in params and 't' in params:
            nr = self.center_circle_diameter/2
            rr = self.center_rr / nr
            tt = self.center_tt
            basis = list(center_basis(center_orders, r=rr, t=tt, **center_basis_kwargs))  # NOQA - length
            basis = np.asarray(basis)
            grids.append((rr, tt))
            bases.append(basis)
        else:
            nr = self.center_circle_diameter/2
            xx = self.center_xx / nr
            yy = self.center_yy / nr
            basis = list(center_basis(center_orders, x=xx, y=yy, **center_basis_kwargs))  # NOQA - length
            basis = np.asarray(basis)
            grids.append((xx, yy))
            bases.append(basis)

        # now do each segment
        sig = inspect.signature(segment_basis)
        params = sig.parameters
        if 'r' in params and 't' in params:
            # some grids may end up being identical to others, so we don't
            # do the work twice
            for x, y in self.segment_grids:
                xext = float(x[0, -1] - x[0, 0])
                yext = float(y[-1, 0] - y[0, 0])
                nr = min(xext, yext) / 2  # /2; diameter -> radius
                r, t = cart_to_polar(x, y)
                r /= nr
                basis = list(segment_basis(segment_orders, r=r, t=t, **segment_basis_kwargs))  # NOQA - length
                basis = np.asarray(basis)
                grids.append((r, t))
                bases.append(basis)
        else:
            # assume x, y are the kwargs
            for i, (x, y) in enumerate(self.segment_grids):
                if rotate_xyaxes:
                    t_offset = self.segment_rotations[i]

                    r, t = cart_to_polar(x, y)
                    t -= t_offset
                    x, y = polar_to_cart(r, t)


                    # corners have smaller r and OD has larger r, use min corner
                    # for new x normalization
                    xc, yc = self.segment_centers[i]
                    xcorner, ycorner = self.segment_corners[i]
                    xcenter, ycenter = self.segment_ids_ods[i]

                    # get the x normalization
                    xcenter = xcenter - xc
                    ycenter = ycenter - yc
                    xcorner = xcorner - xc
                    ycorner = ycorner - yc

                    rcenter, tcenter = cart_to_polar(xcenter, ycenter, vec_to_grid=False)
                    tcenter -= t_offset
                    xcenter, ycenter = polar_to_cart(rcenter, tcenter)
                    xmax = xcenter.max()

                    rcorner, tcorner = cart_to_polar(xcorner, ycorner, vec_to_grid=False)  # NOQA - length
                    tcorner -= t_offset
                    xcorner, ycorner = polar_to_cart(rcorner, tcorner)

                    xmin = xcorner.min()
                    ymin = ycorner.min()
                    ymax = ycorner.max()

                    xnorm = (xmax-xmin)/2  # + (xmin - xcorner.min())
                    ynorm = (ymax-ymin)/2

                    xx = x / xnorm
                    yy = y / ynorm

                    basis = segment_basis(segment_orders, x=xx, y=yy, **segment_basis_kwargs)  # NOQA - length
                    basis = np.asarray(basis)
                else:
                    raise ValueError('must rotate xy axes')

                basis = segment_basis(segment_orders, x=xx, y=yy, **segment_basis_kwargs)  # NOQA - length
                basis = np.asarray(basis)

                grids.append((xx, yy))
                bases.append(basis)

        self.opd_bases = bases
        self.opd_grids = grids
        return grids, bases

    def compose_opd(self, center_coefs, segment_coefs, out=None):
        """Compose center and segment optical path error.

        Parameters
        ----------
        center_coefs : iterable
            coefficients for the center segment basis.
        segment_coefs : iterable
            coefficients for each keystone segment basis.
        out : ndarray
            array to insert OPD into, allocated if None

        Returns
        -------
        ndarray
            OPD map of real datatype

        """
        # add center mask to returns in class constructor
        # the center basis expansion is done
        # now just need to add segment expansions

        if out is None:
            out = np.zeros_like(self.x)
        center_coefs = np.asarray(center_coefs, dtype=self.opd_bases[0].dtype)
        tile = sum_of_2d_modes(self.opd_bases[0], center_coefs)
        out[self.center_window] += (tile*self.center_mask)

        for win, mask, base, c in zip(self.segment_windows, self.segment_masks, self.opd_bases[1:], segment_coefs):
            c = np.asarray(c, dtype=base.dtype)
            tile = sum_of_2d_modes(base, c)
            tile *= mask
            out[win] += tile

        return out


def _composite_keystone_aperture(x, y, center_circle_diameter,
                                 rings, ring_radius, segments_per_ring,
                                 rotation_per_ring, radial_gap, azimuthal_gap):
    """Return keystone geometry and signed distances, +inf outside the windows."""
    # one of the things this function returns are the "edges" of a segment
    #
    # consider the ASCII art,
    #
    #              ___-------___
    #         __---      |      ---__
    #     _--            |           --_
    #    \               |              \
    #      \             |             /
    #        \           |           /
    #          \*        |        */
    #            \       |       /
    #              \     |     /
    #                \   |   /
    #                  \ | /

    # the edges are the two positions indicated by asterisks;
    # they are the radial midpoints (od+id)/2, at the azimuthal extrema of the
    # segment
    #
    # the function also returns the center, which is the radial and azimuthal
    # midpoint of the segment
    if isinstance(rotation_per_ring, numbers.Number) or rotation_per_ring is None:  # NOQA - length
        rotation_per_ring = [rotation_per_ring] * rings

    if isinstance(ring_radius, numbers.Number):
        ring_radius = [ring_radius] * rings

    if isinstance(segments_per_ring, numbers.Number):
        segments_per_ring = [segments_per_ring] * rings

    if isinstance(radial_gap, numbers.Number):
        radial_gap = [radial_gap] * rings

    if isinstance(azimuthal_gap, numbers.Number):
        azimuthal_gap = [azimuthal_gap] * rings

    center_radius = center_circle_diameter / 2

    local_sdfs = []
    local_coords = []
    segment_ids = []
    all_centers = []
    windows = []
    center_angles = []
    left_edges = []
    right_edges = []
    radial_diameters = []
    aperture_sdf = np.full(x.shape, np.inf, dtype=config.precision)
    corners = []
    idods = []

    dx = x[0, 1] - x[0, 0]
    ccx = x.shape[1] // 2
    ccy = y.shape[0] // 2

    center_diameter_samples = math.ceil(center_circle_diameter / dx)
    win = _local_window(ccy, ccx, (0, 0), dx, center_diameter_samples, x, y)
    center_xx = x[win]
    center_yy = y[win]
    center_rr, center_tt = cart_to_polar(center_xx, center_yy)
    center_sdf = np.asarray(circle_sdf(center_radius, center_rr), dtype=config.precision)
    aperture_sdf[win] = center_sdf
    outer_radius = center_radius

    segment_id = 0
    iterable = (segments_per_ring, ring_radius, radial_gap, azimuthal_gap, rotation_per_ring)

    for nsegments, local_radius, gap, az_gap, rotation in zip(*iterable):
        inner_radius = outer_radius + gap
        outer_radius = inner_radius + local_radius

        arc_per_seg = 360 / nsegments
        arc_rad = np.radians(arc_per_seg)

        if rotation is None:
            rotation = arc_per_seg

        segment_angles = np.arange(nsegments, dtype=config.precision) * arc_per_seg + rotation  # NOQA
        segment_angles = np.radians(segment_angles) - np.pi

        for angle in segment_angles:
            # find the four corners; c = corner
            # because keystones are Problematic (TM), the "upper" vertex
            # may be outside the usual corners
            lo = angle
            hi = angle+arc_rad
            mid = lo + arc_rad / 2
            center_angles.append(mid)

            # egg: a pie has five corners
            c1 = (inner_radius, lo)
            c2 = (inner_radius, hi)
            c3 = (outer_radius, lo)
            c4 = (outer_radius, hi)
            c5 = (outer_radius, mid)
            arr = np.array([c1, c2, c3, c4, c5])
            rr = arr[:, 0]
            tt = arr[:, 1]
            xx, yy = polar_to_cart(rr, tt)
            # Arc extrema may lie between the corners and the midpoint.
            quarter = np.pi / 2
            axes = np.arange(math.ceil(lo / quarter), math.floor(hi / quarter) + 1)
            ax, ay = polar_to_cart(outer_radius, axes * quarter)
            xs = np.concatenate((xx, ax))
            ys = np.concatenate((yy, ay))
            minx, maxx = xs.min(), xs.max()
            miny, maxy = ys.min(), ys.max()
            samples = [math.ceil(v / (2*dx)) + 2 for v in (maxx-minx, maxy-miny)]
            center = ((minx+maxx)/2, (miny+maxy)/2)
            window = _local_window(ccy, ccx, center, dx, samples, x, y)
            xxx, yyy = x[window], y[window]
            d = annulus_sdf(inner_radius, outer_radius, np.hypot(xxx, yyy))
            if nsegments == 1:
                gap_sdf = spider_sdf(1, az_gap, xxx, yyy, rotation=lo, rotation_is_rad=True)
                d = subtract(d, gap_sdf)
            else:
                # Offset each radial edge inward by half the gap.
                half_gap = az_gap / 2
                left = xxx * np.sin(lo) - yyy * np.cos(lo)
                right = yyy * np.cos(hi) - xxx * np.sin(hi)
                d = intersect(d, left + half_gap, right + half_gap)
            d = np.asarray(d, dtype=config.precision)
            aperture_sdf[window] = union(aperture_sdf[window], d)

            # now compute the edges and center coordinate of the segment
            # for OPD expansions later
            mid_r = (inner_radius+outer_radius)/2
            mid_t = mid
            center = polar_to_cart(mid_r, mid_t)
            ledge = polar_to_cart(mid_r, lo)
            redge = polar_to_cart(mid_r, hi)
            cid = polar_to_cart(inner_radius, mid)
            cod = polar_to_cart(outer_radius, mid)
            xxc = [cid[0], cod[0]]
            yyc = [cid[1], cod[1]]

            segment_ids.append(segment_id)
            local_sdfs.append(d)
            local_coords.append((xxx-center[0], yyy-center[1]))
            all_centers.append(center)
            windows.append(window)
            left_edges.append(ledge)
            right_edges.append(redge)
            radial_diameters.append(outer_radius-inner_radius)
            idods.append((xxc, yyc))
            corners.append((xx, yy))
            segment_id += 1

    return {
        'center_segment': {
            'x': center_xx,
            'y': center_yy,
            'r': center_rr,
            't': center_tt,
            'sdf': center_sdf,
            'window': win,
        },
        'keystones': {
            'centers': all_centers,
            'corners': corners,
            'ids_ods': idods,
            'windows': windows,
            'local_xy': local_coords,
            'sdfs': local_sdfs,
            'rotations': center_angles,
            'left_edges': left_edges,
            'right_edges': right_edges,
            'radial_diameters': radial_diameters,
            'ids': segment_ids,
        },
        'sdf': aperture_sdf,
    }
