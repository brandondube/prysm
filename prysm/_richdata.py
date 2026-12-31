"""Basic class holding data, used to recycle code."""
import copy
from numbers import Number
from collections.abc import Iterable

from .mathops import np
from .coordinates import cart_to_polar, make_xy_grid, uniform_cart_to_polar, polar_to_cart
from .resampling import CubicWarp
from .plotting import share_fig_ax


class RichData:
    """Abstract base class holding some data properties."""
    _default_twosided = True

    def __init__(self, data, dx, wavelength):
        """Initialize a new RichData instance.

        Parameters
        ----------
        data : ndarray
            2D array containing the z data
        dx : float
            inter-sample spacing, mm
        wavelength : float
            wavelength of light, um

        Returns
        -------
        RichData
            the instance

        """
        self.dx = dx
        self.wavelength = wavelength
        self._x, self._y, self._r, self._t = None, None, None, None
        self._data = None
        self.data = data

    @property
    def data(self):
        """Sampled data."""
        return self._data

    @data.setter
    def data(self, data):
        old_shape = None if self._data is None else self._data.shape
        self._data = data
        if old_shape is not None and old_shape != data.shape:
            self._x = self._y = self._r = self._t = None

    @property
    def shape(self):
        """Proxy to phase or data shape."""
        return self.data.shape

    @property
    def size(self):
        """Proxy to phase or data size."""
        return self.data.size

    def _make_xy(self):
        """Fill missing coordinates without overwriting a custom axis."""
        existing = self._x if self._x is not None else self._y
        grid = existing is None or existing.ndim == 2
        x, y = make_xy_grid(self.shape, dx=self.dx, grid=grid)
        if self._x is None:
            self._x = x
        if self._y is None:
            self._y = y

    @property
    def x(self):
        """X coordinates."""
        if self._x is None:
            self._make_xy()

        return self._x

    @x.setter
    def x(self, x):
        """Set a new value for the X array."""
        self._x = x
        self._r = self._t = None

    @property
    def y(self):
        """Y coordinates."""
        if self._y is None:
            self._make_xy()

        return self._y

    @y.setter
    def y(self, y):
        """Set a new value for the Y array."""
        self._y = y
        self._r = self._t = None

    @property
    def r(self):
        """R coordinate axis, 2D."""
        if self._r is None:
            self._r, self._t = cart_to_polar(self.x, self.y)

        return self._r

    @r.setter
    def r(self, r):
        self._r = r

    @property
    def t(self):
        """T coordinate axis, 2D."""
        if self._t is None:
            self._r, self._t = cart_to_polar(self.x, self.y)

        return self._t

    @t.setter
    def t(self, t):
        self._t = t

    @property
    def support_x(self):
        """Width of the domain in X."""
        return float(self.shape[1] * self.dx)

    @property
    def support_y(self):
        """Width of the domain in Y."""
        return float(self.shape[0] * self.dx)

    @property
    def support(self):
        """Width of the domain."""
        return max((self.support_x, self.support_y))

    def copy(self):
        """Return a (deep) copy of this instance."""
        return copy.deepcopy(self)

    def slices(self, twosided=None):
        """Create a Slices instance from this instance.

        Parameters
        ----------
        twosided : bool, optional
            if None, copied from self._default_twosided

        Returns
        -------
        Slices
            a Slices object

        """
        if twosided is None:
            twosided = self._default_twosided

        x, y = self.x, self.y
        if x.ndim == 2:
            x = x[0, :]
        if y.ndim == 2:
            y = y[:, 0]

        return Slices(data=self.data, x=x, y=y, twosided=twosided)

    def exact_polar(self, rho, phi=None):
        """Sample the cubic spline at broadcastable polar coordinates.

        Parameters
        ----------
        rho : array_like
            radial coordinate(s) to sample
        phi : array_like, optional
            azimuthal angle(s) in radians, default zero

        Returns
        -------
        ndarray
            interpolated values, with NaN outside either axis

        """
        rho = 0 if rho is None else np.asarray(rho)
        phi = 0 if phi is None else np.asarray(phi)
        return self.exact_xy(*polar_to_cart(rho, phi))

    def exact_xy(self, x, y=None):
        """Sample the cubic spline at broadcastable Cartesian coordinates.

        Parameters
        ----------
        x : array_like
            X coordinate(s) to retrieve
        y : array_like, optional
            Y coordinate(s) to retrieve, default zero

        Returns
        -------
        ndarray
            interpolated values, with NaN outside either axis

        """
        x = 0 if x is None else x
        y = 0 if y is None else y
        return CubicWarp.from_coordinates(self.x, self.y, x, y)(self.data)

    def exact_x(self, x):
        """Return data at an exact x coordinate along the y=0 axis.

        Parameters
        ----------
        x : number or ndarray
            x coordinate(s) to return

        Returns
        -------
        ndarray
            interpolated values, with NaN outside either axis

        """
        return self.exact_xy(x, 0)

    def exact_y(self, y):
        """Return data at an exact y coordinate along the x=0 axis.

        Parameters
        ----------
        y : number or ndarray
            y coordinate(s) to return

        Returns
        -------
        ndarray
            interpolated values, with NaN outside either axis

        """
        return self.exact_xy(0, y)

    def plot2d(self, xlim=None, ylim=None, clim=None, cmap=None,
               log=False, power=1, interpolation=None,
               show_colorbar=True, colorbar_label=None, extend='both',
               axis_labels=(None, None), zorder=3,
               fig=None, ax=None):
        """Plot data in 2D.

        Parameters
        ----------
        xlim : float or iterable, optional
            x axis limits.  If not iterable, symmetric version of the single value
        ylim : float or iterable, optional
            y axis limits.  If None and xlim is not None, copied from xlim.
            If not iterable, symmetric version of the single value.
        clim : iterable, optional
            clim passed directly to matplotlib.
            If None, looked up on self._default_clim.
        cmap : str, optional
            colormap to use, passed directly to matplotlib if not None.
            If None, looks up the default cmap for self._data_type on config
        log : bool, optional
            if True, plot on a log color scale
        power : float, optional
            if not 1, plot on a power stretched color scale
        interpolation : str, optional
            interpolation method to use, passed directly to matplotlib
        show_colorbar : bool, optional
            if True, draws the colorbar
        colorbar_label : str, optional
            label for the colorbar
        extend : str
            which colorbar limit to extend, see
            https://matplotlib.org/stable/tutorials/colors/colorbar_only.html
        axis_labels : iterable of str,
            (x, y) axis labels.  If None, not drawn
        zorder : int, optional
            Matplotlib stacking order
        fig : matplotlib.figure.Figure
            Figure containing the plot
        ax : matplotlib.axes.Axis
            Axis containing the plot

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the plot
        ax : matplotlib.axes.Axis
            Axis containing the plot

        """
        data = self.data
        x, y = self.x, self.y

        # CuPy support
        if hasattr(data, 'get'):
            data = data.get()
            x = x.get()
            y = y.get()

        from matplotlib.colors import PowerNorm, LogNorm
        fig, ax = share_fig_ax(fig, ax)

        # sanitize some inputs
        if cmap is None:
            cmap = 'inferno'

        if interpolation is None:
            interpolation = 'lanczos'

        if xlim is not None and not isinstance(xlim, Iterable):
            xlim = (-xlim, xlim)

        if ylim is None and xlim is not None:
            ylim = xlim
        elif ylim is not None and not isinstance(ylim, Iterable):
            ylim = (-ylim, ylim)

        if clim is not None and not isinstance(clim, Iterable):
            clim = (-clim, clim)

        norm = None
        if log:
            norm = LogNorm()
        elif power != 1:
            norm = PowerNorm(power)

        im = ax.imshow(data,
                       extent=[x.min(), x.max(), y.max(), y.min()],
                       cmap=cmap,
                       clim=clim,
                       norm=norm,
                       zorder=zorder,
                       interpolation=interpolation)

        if show_colorbar:
            fig.colorbar(im, label=colorbar_label, ax=ax, fraction=0.046, extend=extend)

        xlab, ylab = axis_labels
        ax.set(xlabel=xlab, xlim=xlim, ylabel=ylab, ylim=ylim)

        return fig, ax


class Slices:
    """Slices of data."""
    def __init__(self, data, x, y, twosided=True):
        """Create a new Slices instance.

        Parameters
        ----------
        data : ndarray
            2D array of data
        x : ndarray
            1D array of x points
        y : ndarray
            1D array of y points
        twosided : bool, optional
            if True, plot slices from (-ext, ext), else from (0,ext)

        """
        self._source = data
        self._source_polar = None
        self._r = None
        self._p = None
        self._x = x
        self._y = y
        self.center_y, self.center_x = np.argmin(abs(y)), np.argmin(abs(x))
        self.twosided = twosided

    def check_polar_calculated(self):
        """Ensure that the polar representation of the source data has been calculated."""
        if self._source_polar is None:
            rho, phi, polar = uniform_cart_to_polar(self._x, self._y, self._source)
            self._r, self._p = rho, phi
            self._source_polar = polar

    @property
    def x(self):
        """Slice through the Y=0 axis of the data, i.e. along the X axis.

        Returns
        -------
        x : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        if self.twosided:
            return self._x, self._source[self.center_y, :]
        else:
            return self._x[self.center_x:], self._source[self.center_y, self.center_x:]

    @property
    def y(self):
        """Slice through the X=0 axis of the data, i.e., along the Y axis.

        Returns
        -------
        y : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        if self.twosided:
            return self._y, self._source[:, self.center_x]
        else:
            return self._y[self.center_y:], self._source[self.center_y:, self.center_x]

    @property
    def azavg(self):
        """Azimuthal average of the data.

        Returns
        -------
        rho : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        self.check_polar_calculated()
        return self._r, np.nanmean(self._source_polar, axis=0)

    @property
    def azmedian(self):
        """Azimuthal median of the data.

        Returns
        -------
        rho : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        self.check_polar_calculated()
        return self._r, np.nanmedian(self._source_polar, axis=0)

    @property
    def azmin(self):
        """Azimuthal minimum of the data.

        Returns
        -------
        rho : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        self.check_polar_calculated()
        return self._r, np.nanmin(self._source_polar, axis=0)

    @property
    def azmax(self):
        """Azimuthal maximum of the data.

        Returns
        -------
        rho : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        self.check_polar_calculated()
        return self._r, np.nanmax(self._source_polar, axis=0)

    @property
    def azpv(self):
        """Azimuthal PV of the data.

        Returns
        -------
        rho : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        r, mx = self.azmax
        r, mn = self.azmin
        return r, mx - mn

    @property
    def azvar(self):
        """Azimuthal variance of the data.

        Returns
        -------
        rho : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        self.check_polar_calculated()
        return self._r, np.nanvar(self._source_polar, axis=0)

    @property
    def azstd(self):
        """Azimuthal standard deviation of the data.

        Returns
        -------
        rho : ndarray
            coordinates
        slice : ndarray
            values of the data array at these coordinates

        """
        self.check_polar_calculated()
        return self._r, np.nanstd(self._source_polar, axis=0)

    def plot(self, slices, lw=None, alpha=None, zorder=None, invert_x=False,
             xlim=(None, None), xscale='linear',
             ylim=(None, None), yscale='linear',
             show_legend=True, axis_labels=(None, None),
             fig=None, ax=None):
        """Plot slice(s).

        Parameters
        ----------
        slices : str or Iterable
            if a string, plots a single slice.  Else, plots several slices.
        lw : float or Iterable, optional
            line width to use for the slice(s).
            If a single value, used for all slice(s).
            If iterable, used pairwise with the slices
        alpha : float or Iterable, optional
            alpha (transparency) to use for the slice(s).
            If a single value, used for all slice(s).
            If iterable, used pairwise with the slices
        zorder : int or Iterable, optional
            zorder (stack height) to use for the slice(s).
            If a single value, used for all slice(s).
            If iterable, used pairwise with the slices
        invert_x : bool, optional
            if True, flip x (i.e., Freq => Period or vice-versa)
        xlim : tuple, optional
            x axis limits
        xscale : str, {'linear', 'log'}, optional
            scale used for the x axis
        ylim : tuple, optional
            y axis limits
        yscale : str, {'linear', 'log'}, optional
            scale used for the y axis
        show_legend : bool, optional
            if True, show the legend
        axis_labels : iterable of str,
            (x, y) axis labels.  If None, not drawn
        fig : matplotlib.figure.Figure
            Figure containing the plot
        ax : matplotlib.axes.Axis
            Axis containing the plot

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the plot
        ax : matplotlib.axes.Axis
            Axis containing the plot

        """
        def safely_invert_x(x, v):
            # these values are unsafe for fp32.  Maybe a bit pressimistic, but that's life
            zeros = abs(x) < 1e-9
            x, v = x.copy(), v.copy()
            x[zeros] = np.nan
            v[zeros] = np.nan
            x = 1 / x
            return x, v

        # error check everything
        if alpha is None:
            alpha = 1

        if lw is None:
            lw = 2

        if zorder is None:
            zorder = 3

        if isinstance(slices, str):
            slices = [slices]

        if isinstance(alpha, Number):
            alpha = [alpha] * len(slices)

        if isinstance(lw, Number):
            lw = [lw] * len(slices)

        if isinstance(zorder, int):
            zorder = [zorder] * len(slices)

        if not hasattr(xlim, '__iter__') and self.twosided:
            xlim = (-xlim, xlim)

        fig, ax = share_fig_ax(fig, ax)

        for slice_, alpha, lw, zorder in zip(slices, alpha, lw, zorder):
            u, v = getattr(self, slice_)
            if invert_x:
                u, v = safely_invert_x(u, v)

            ax.plot(u, v, label=slice_, lw=lw, alpha=alpha, zorder=zorder)

        if show_legend:
            ax.legend(title='Slice')

        xlabel, ylabel = axis_labels

        ax.set(xscale=xscale, xlim=xlim, xlabel=xlabel,
               yscale=yscale, ylim=ylim, ylabel=ylabel)
        if invert_x:
            ax.invert_xaxis()

        return fig, ax
