"""Deformable Mirrors."""
import copy

from prysm.mathops import np, fft, is_odd
from prysm.fttools import crop_center, pad2d
from prysm.resampling import CubicWarp
from prysm.convolution import apply_transfer_functions
from prysm.coordinates import (
    make_rotation_matrix,
    drop_z_3d_transformation,
    make_homomorphic_translation_matrix,
    promote_3d_transformation_to_homography,
)


def prepare_actuator_lattice(shape, Nact, sep, dtype):
    # Prepare a lattice of actuators.
    #
    # Usage guide:
    # returns a dict of
    # {
    #     mask, shape (Nacty, Nactx)
    #     actuators, shape (Nacty, Nactx)  -- row-major (y, x), matches poke_arr
    #     poke_arr, shape shape
    #     ixx, shape (truthy part of mask)
    #     iyy, shape (truthy part of mask)
    # }
    #
    # assign poke_arr[iyy, ixx] = actuators[mask] in the next step
    cy, cx = [s//2 for s in shape]
    Nactx, Nacty = Nact
    skip_samples_x, skip_samples_y = sep
    actuators = np.zeros((Nacty, Nactx), dtype=dtype)
    # python trick; floor division (//) rounds to negative inf, not zero
    # because FFT grid alignment biases things to the left, if Nact is odd
    # we want more on the negative side;
    # this will make that so
    offx = 0
    offy = 0
    if not is_odd(Nactx):
        offx = skip_samples_x // 2
    if not is_odd(Nacty):
        offy = skip_samples_y // 2

    neg_extreme_x = cx + -Nactx//2 * skip_samples_x + offx
    neg_extreme_y = cy + -Nacty//2 * skip_samples_y + offy
    pos_extreme_x = cx + Nactx//2 * skip_samples_x + offx
    pos_extreme_y = cy + Nacty//2 * skip_samples_y + offy

    ix = slice(neg_extreme_x, pos_extreme_x, skip_samples_x)
    iy = slice(neg_extreme_y, pos_extreme_y, skip_samples_y)
    ixx = ix
    iyy = iy

    poke_arr = np.zeros(shape, dtype=dtype)
    return {
        'actuators': actuators,
        'poke_arr': poke_arr,
        'ixx': ixx,
        'iyy': iyy,
    }


def _projection_matrix(shape, rot):
    R = make_rotation_matrix(rot)
    oy, ox = [(s-1)/2 for s in shape]
    Tin = make_homomorphic_translation_matrix(-ox, -oy)
    Tout = make_homomorphic_translation_matrix(ox, oy)
    R = np.asarray(promote_3d_transformation_to_homography(R))
    return drop_z_3d_transformation(Tout@(R@Tin))


def _resize_center(array, shape):
    """Crop or zero-pad each axis. Swapping the shapes gives the adjoint."""
    common = tuple(min(i, o) for i, o in zip(array.shape, shape))
    if common != array.shape:
        array = crop_center(array, common)
    if common != shape:
        array = pad2d(array, out_shape=shape)
    return array


class DM:
    """A DM whose actuators fill a rectangular region on a perfect grid, and have the same influence function."""
    def __init__(self, ifn, Nout, Nact=50, sep=10, shift=(0, 0), rot=(0, 0, 0),
                 upsample=1, project_centering='fft'):
        """Create a new DM model.

        The actuator lattice is FFT centered and convolved with the influence
        function. A cached Catmull-Rom interpolation applies translation,
        rotation and zoom together. Samples outside the input grid are zero.
        Create a new DM to change the sampling or geometry.

        Parameters
        ----------
        ifn : ndarray
            shared influence function with its origin at [0, 0]. Apply
            ifftshift to an influence function centered at shape // 2.
        Nout : int or tuple of int, length 2
            number of samples in the output array; see notes for details
        Nact : int or tuple of int, length 2
            (X, Y) actuator counts.  The corresponding `self.actuators` array
            has shape `(Nact_y, Nact_x)` (row-major, matching image (y, x)
            indexing), so user code should index it as `actuators[y, x]`.
        sep : int or tuple of int, length 2
            (X, Y) actuator separation, samples of influence function
        shift : tuple of float, length 2
            (X, Y) shift of the actuator grid to (x, y), units of x influence
            function sampling.  E.g., influence function on 0.1 mm grid, shift=1
            = 0.1 mm shift.  Positive numbers describe (rightward, downward)
            shifts in image coordinates (origin lower left).
        rot : tuple of int, length <= 3
            (Z, Y, X) rotations; see coordinates.make_rotation_matrix
        upsample : float or pair of floats
            output sampling factor in (y, x) order
        project_centering : str, {'fft', 'interpixel'}
            how to deal with centering when projecting the surface into the beam normal
            fft = the N/2 th sample, rounded to the right, defines the origin.
            interpixel = the N/2 th sample, without rounding, defines the origin

        Notes
        -----
        If ifn is 500x500 and upsample=0.5, then the nominal output array is
        250x250.  If this is supposed to line up with a pupil embedded in a
        512x512 array, then the user would have to call pad2d after, which is
        slightly worse than one stop shop.

        The Nout parameter allows the user to specify Nout=512, and the DM's
        render method will internally do the zero-pad or crop necessary to
        achieve the desired array size.

        """
        if isinstance(Nout, int):
            Nout = (Nout, Nout)
        if isinstance(Nact, int):
            Nact = (Nact, Nact)
        if isinstance(sep, int):
            sep = (sep, sep)

        # stash inputs and some computed values on self
        self.ifn = ifn
        self.Ifn = fft.fft2(ifn)
        self.Nout = Nout
        self.Nact = Nact
        self.sep = sep
        self.shift = shift
        # obliquity is the z-component of the rotated surface normal,
        # i.e. R @ [0, 0, 1] -> R[:, 2]; in-plane (Z) rotations leave it at 1.
        self.obliquity = float(make_rotation_matrix(rot)[2, 2])
        self.rot = rot
        self.needs_rot = any(abs(angle) > 1e-8 for angle in rot)
        self.upsample = upsample

        zoom = (upsample, upsample) if np.isscalar(upsample) else tuple(upsample)
        self._projection = None
        self.Nintermediate = ifn.shape
        if self.needs_rot or any(shift) or zoom != (1, 1):
            transform = _projection_matrix(ifn.shape, rot) if self.needs_rot else None
            self._projection = CubicWarp.from_transform(
                ifn.shape, zoom, transform, shift, dtype=self.Ifn.real.dtype,
            )
            self.Nintermediate = self._projection.output_shape

        # prepare the poke array and supplimentary integer arrays needed to
        # copy it into the working array
        out = prepare_actuator_lattice(ifn.shape, Nact, sep, dtype=ifn.dtype)
        self.actuators = out['actuators']
        self.actuators_work = np.zeros_like(self.actuators)
        self.poke_arr = out['poke_arr']
        self.ixx = out['ixx']
        self.iyy = out['iyy']

        self.tf = [self.Ifn]
        self._tf_adjoint = [self.Ifn.conj()]

    def copy(self):
        """Make a (deep) copy of this DM."""
        return copy.deepcopy(self)

    def update(self, actuators):
        # semantics for update:
        # the mask is non-none, then actuators is a 1D vector of the same size
        # as the nonzero elements of the mask
        #
        # or mask is None, and actuators is 2D
        self.actuators[:] = actuators[:]
        return

    def render(self, wfe=True):
        """Render the DM's surface figure or wavefront error.

        Parameters
        ----------
        wfe : bool, optional
            if True, converts the "native" surface figure error into
            reflected wavefront error, by multiplying by 2 times the obliquity.
            obliquity is the cosine of the rotation vector.

        Returns
        -------
        ndarray
            surface figure error or wfe, projected into the beam normal
            by self.rot

        """
        # optimization (or not):
        # actuators is small, say 40x40
        # while poke_arr is ~= 10x the resolution (400x400)
        #
        # it is most optimal to set the values of poke_arr based on the mask
        # however, for such small arrays it makes little difference and the
        # code appears much less expressive
        # what is here is ~99.1% of the speed with better legibility

        # potential "bug" - it is assumed the content of actuators_work
        # where the actuators are masked off is zero, or whatever the desired
        # sticking value is.  If the expected behavior for masked actuators
        # changes over the life of this instance, the user may be surprised
        # OTOH, it may be a "feature" that stuck actuators, etc, may be
        # adjusted in this way rather elegantly
        self.poke_arr[self.iyy, self.ixx] = self.actuators

        # self.dx is unused inside apply tf, but :shrug:
        sfe = apply_transfer_functions(self.poke_arr, None, self.tf, shift=False)
        warped = self._projection(sfe) if self._projection is not None else sfe
        if wfe:
            warped *= (2*self.obliquity)

        return _resize_center(warped, self.Nout)

    def render_adjoint(self, protograd, wfe=True):
        """Apply the adjoint of render().

        Parameters
        ----------
        protograd : ndarray
            "prototype gradient"
            the array holding the work-in-progress towards the gradient.
            For example, in a problem fitting actuator commands to a surface,
            you might have:

            render() returns a 512x512 array, for 48x48 actuators.
            y contains a 512x512 array of target surface heights

            The euclidean distance between the two as a cost function:
            cost = np.sum(abs(render() - y)**2)

            Then the first step in computing the gradient is
            diff = 2 * (render() - y)

            and you would call
            dm.render_adjoint(diff)
        wfe : bool, optional
            if True, the return is scaled as for a wavefront error instead
            of surface figure error

        Returns
        -------
        ndarray
            analytic gradient, shape Nact x Nact

        Notes
        -----
        Not compatible with complex valued protograd

        """
        protograd = _resize_center(protograd, self.Nintermediate)

        if wfe:
            protograd = protograd * (2*self.obliquity)

        if self._projection is not None:
            protograd = self._projection.adjoint(protograd)

        in_actuator_space = apply_transfer_functions(protograd, None, self._tf_adjoint, shift=False)
        return in_actuator_space[self.iyy, self.ixx]
