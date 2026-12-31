"""Tests for refractive index computations."""

import pytest

from prysm import refractive

WVL = .587725
C7980_ND = 1.458461


def test_cauchy_includes_higher_order_dispersion():
    assert refractive.cauchy(0.5, 1.5, 0.01, 0.001) == pytest.approx(1.556)


def test_sellmeier_accuracy_C7980():
    # from corning datasheet
    As = [
        0.68374049400,
        0.42032361300,
        0.58502748000,
    ]
    Bs = [
        0.00460352869,
        0.01339688560,
        64.49327320000
    ]
    estimated = refractive.sellmeier(WVL, As, Bs)
    assert estimated == pytest.approx(C7980_ND, abs=0.001)
