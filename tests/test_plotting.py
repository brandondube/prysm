"""Unit tests for plotting functions."""
import matplotlib as mpl

mpl.use('Agg')

from matplotlib import pyplot as plt  # NOQA

from prysm import plotting  # NOQA


def test_share_fig_ax_reuses_existing_axes():
    fig, ax = plt.subplots()
    assert plotting.share_fig_ax(fig, ax) == (fig, ax)
    assert plotting.share_fig_ax(fig) == (fig, ax)
    plt.close(fig)


def test_share_fig_ax_creates_requested_shared_axes():
    fig, axes = plotting.share_fig_ax(numax=3, sharex=True, sharey=True)

    assert len(axes) == 3
    assert axes[1].get_shared_x_axes().joined(axes[0], axes[1])
    assert axes[2].get_shared_y_axes().joined(axes[0], axes[2])
    plt.close(fig)
