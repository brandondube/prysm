"""Image resampling and its adjoints."""
from .conf import config
from .fttools import MDFT, fftrange
from .mathops import np, fft, sparse


def _resample_grid(shape, zoom):
    if np.isscalar(zoom):
        zoom = (zoom, zoom)
    elif not isinstance(zoom, tuple):
        zoom = tuple(float(z) for z in zoom)
    if len(zoom) != 2 or any(z <= 0 for z in zoom):
        raise ValueError('zoom must contain two positive values')

    m, n = shape
    M = int(m*zoom[0])
    N = int(n*zoom[1])
    if M < 1 or N < 1:
        raise ValueError('zoom produces an empty output')
    return (M, N), zoom


def _pixel_coordinates(axis, points):
    """Map a monotone physical axis to fractional pixel indices."""
    if axis.ndim != 1 or axis.size == 0:
        raise ValueError("expected a nonempty 1D coordinate axis")
    pixels = np.arange(axis.size, dtype=config.precision)
    if axis.size == 1:
        return np.where(points == axis[0], 0., -1.)
    if axis[0] > axis[-1]:
        axis, pixels = axis[::-1], pixels[::-1]
    if not np.all(axis[1:] > axis[:-1]):
        raise ValueError("coordinate axes must be strictly monotone")
    return np.interp(points, axis, pixels, left=-1, right=-1)


def _cubic_spline_stencil(coord, size, axis):
    """Catmull-Rom weights with zero slope at the endpoints."""
    if size == 1:
        return [(np.zeros_like(coord, dtype=int), np.ones_like(coord))]

    i = np.minimum(np.floor(coord).astype(int), size-2)
    t = coord - i
    u = 1 - t
    left = np.maximum(i-1, 0)
    right = np.minimum(i+2, size-1)
    # Scale centered slopes by the physical width of the current interval.
    a = b = 0.5
    if axis is not None:
        # Differences on descending unsigned axes must be signed.
        axis = axis.astype(float, copy=False)
        h = axis[i+1] - axis[i]
        a = h / (axis[i+1] - axis[left])
        b = h / (axis[right] - axis[i])
    p = t*u*u*a*(i > 0)
    q = t*t*u*b*(i < size-2)
    return [(left, -p), (i, u*u*(1+2*t) + q),
            (i+1, t*t*(1+2*u) + p), (right, -q)]


class CubicWarp:
    """Cache a Catmull-Rom warp and its transpose for a fixed grid.

    Parameters
    ----------
    xnew, ynew : array_like
        broadcastable column and row indices in the input image.
        Samples outside the image are zero. Use from_coordinates for
        physical axes and NaN outside the grid.
    input_shape : tuple of int
        shape of the original image
    dtype : dtype, optional
        real weight precision, defaults to config.precision

    """
    def __init__(self, xnew, ynew, input_shape, dtype=None, *, _axes=None):
        """Build one sparse row per output sample."""
        if dtype is None:
            dtype = config.precision
        xnew, ynew = np.broadcast_arrays(np.asarray(xnew), np.asarray(ynew))
        self.input_shape = tuple(input_shape)
        self.output_shape = xnew.shape
        ny, nx = input_shape
        valid = (xnew >= 0) & (xnew <= nx-1) & (ynew >= 0) & (ynew <= ny-1)
        x, y = (None, None) if _axes is None else _axes
        xs = _cubic_spline_stencil(xnew[valid], nx, x)
        ys = _cubic_spline_stencil(ynew[valid], ny, y)
        width = len(xs) * len(ys)
        terms = ((iy, ix, wy*wx) for iy, wy in ys for ix, wx in xs)
        indptr = np.empty(valid.size + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(valid.ravel(), dtype=np.int32, out=indptr[1:])
        count = int(indptr[-1])
        # Keep invalid rows empty so they contribute nothing in the adjoint.
        self._outside = ~valid if _axes is not None and count < valid.size else None
        indptr *= width
        cols = np.empty((count, width), dtype=np.int32)
        data = np.empty((count, width), dtype=dtype)
        for j, (iy, ix, weight) in enumerate(terms):
            cols[:, j] = iy*nx + ix
            data[:, j] = weight

        self.matrix = sparse.csr_matrix((data.ravel(), cols.ravel(), indptr),
                                        shape=(valid.size, ny*nx))
        # Endpoint stencils can hit the same column twice.
        self.matrix.sum_duplicates()
        self.matrix.eliminate_zeros()

    @classmethod
    def from_coordinates(cls, x, y, xnew, ynew, *, dtype=None):
        """Sample a rectilinear grid in physical coordinates.

        Parameters
        ----------
        x, y : ndarray
            strictly monotone column and row axes or their meshgrid
        xnew, ynew : array_like
            broadcastable physical coordinates of the output samples.
            Points outside either axis return NaN and are ignored by the
            adjoint. Both endpoints are included.
        dtype : dtype, optional
            real weight precision, defaults to config.precision

        Returns
        -------
        CubicWarp
            reusable interpolation operator

        """
        x, y = np.asarray(x), np.asarray(y)
        if x.ndim == 2:
            x = x[0, :]
        if y.ndim == 2:
            y = y[:, 0]
        ix = _pixel_coordinates(x, np.asarray(xnew))
        iy = _pixel_coordinates(y, np.asarray(ynew))
        return cls(ix, iy, (y.size, x.size), dtype, _axes=(x, y))

    @classmethod
    def from_transform(cls, input_shape, zoom=1, transform=None, shift=(0, 0), dtype=None):
        """Combine a shift, homography and zoom in one interpolation.

        Parameters
        ----------
        input_shape : tuple of int
            shape of the original image
        zoom : float or pair of floats
            FFT-centered sampling factors in (y, x) order
        transform : ndarray, optional
            forward 3x3 homography in pixel coordinates
        shift : pair of floats
            (x, y) translation in input pixels before the homography
        dtype : dtype, optional
            real weight precision, defaults to config.precision

        Returns
        -------
        CubicWarp
            operator with one row per output sample

        """
        shape, zoom = _resample_grid(input_shape, zoom)
        y, x = [fftrange(m, dtype=config.precision)/z + n//2
                for m, z, n in zip(shape, zoom, input_shape)]
        x, y = np.meshgrid(x, y)
        if transform is not None:
            from .coordinates import apply_homography
            x, y = apply_homography(np.linalg.inv(transform), x, y)
        x -= shift[0]
        y -= shift[1]
        return cls(x, y, input_shape, dtype=dtype)

    def __call__(self, img):
        """Sample img on the output grid."""
        if img.shape != self.input_shape:
            raise ValueError(f'expected image shape {self.input_shape}, got {img.shape}')
        out = (self.matrix @ img.ravel()).reshape(self.output_shape)
        if self._outside is not None:
            out[self._outside] = np.nan
        return out

    def adjoint(self, grad):
        """Accumulate output gradients on the original grid."""
        return (self.matrix.T @ np.asarray(grad).ravel()).reshape(self.input_shape)


class FourierResampler:
    """Fourier interpolation with reusable MDFT bases.

    Parameters
    ----------
    input_shape : tuple of int
        shape of the original field
    zoom : float or pair of floats
        zoom factor along each axis, in (y, x) order

    """
    def __init__(self, input_shape, zoom):
        """Build the inverse transform on the requested grid."""
        self.input_shape = input_shape
        self.output_shape, zoom = _resample_grid(input_shape, zoom)
        self.mdft = None
        self._slices = None
        if zoom == (1, 1):
            return
        # Integer strides select native samples of the Fourier series.
        strides = tuple(1/z for z in zoom)
        if all(step.is_integer() for step in strides):
            strides = tuple(int(step) for step in strides)
            starts = [n//2 - (m//2)*s for n, m, s in
                      zip(input_shape, self.output_shape, strides)]
            self._slices = tuple(slice(i, i+m*s, s) for i, m, s in
                                 zip(starts, self.output_shape, strides))
            return

        m, n = input_shape
        M, N = self.output_shape
        # Spacing depends on zoom even when M and N round down.
        x = fftrange(n, dtype=config.precision)
        y = fftrange(m, dtype=config.precision)
        fx = fftrange(N, dtype=config.precision) * (1.0/zoom[1]/n)
        fy = fftrange(M, dtype=config.precision) * (1.0/zoom[0]/m)
        self.mdft = MDFT(x, y, fx, fy, sign=+1)

    def __call__(self, f):
        """Resample a real or complex field."""
        if self._slices is not None:
            return f[self._slices].copy()
        if self.mdft is None:
            return f
        F = fft.fftshift(fft.fft2(fft.ifftshift(f)))
        out = self.mdft(F)
        out *= 1 / f.size
        return out if np.iscomplexobj(f) else out.real

    def adjoint(self, grad):
        """Return the gradient on the original grid."""
        if self._slices is not None:
            out = np.zeros(self.input_shape, dtype=grad.dtype)
            out[self._slices] = grad
            return out
        if self.mdft is None:
            return grad
        Fbar = self.mdft.adjoint(grad)
        # ifft2 includes the forward 1/(m*n) normalization.
        out = fft.fftshift(fft.ifft2(fft.ifftshift(Fbar)))
        return out if np.iscomplexobj(grad) else out.real
