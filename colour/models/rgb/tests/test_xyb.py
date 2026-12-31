"""Define the unit tests for the :mod:`colour.models.rgb.xyb` module."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

from itertools import product

import numpy as np

from colour.algebra import spow_enable
from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb import XYB_to_XYZ, XYZ_to_XYB
from colour.utilities import (
    as_ndarray,
    domain_range_scale,
    ignore_numpy_errors,
    xp_as_array,
    xp_assert_close,
    xp_reshape,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestXYZ_to_XYB",
    "TestXYB_to_XYZ",
]


class TestXYZ_to_XYB:
    """
    Define :func:`colour.models.rgb.xyb.XYZ_to_XYB` definition unit tests
    methods.
    """

    def test_XYZ_to_XYB(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.xyb.XYZ_to_XYB` definition."""

        xp_assert_close(
            XYZ_to_XYB(xp_as_array([0.20654008, 0.12197225, 0.05136952], xp=xp)),
            [0.01776702, 0.37252982, 0.36786461],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            XYZ_to_XYB(xp_as_array([0.14222010, 0.23042768, 0.10495772], xp=xp)),
            [-0.00782536, 0.44771983, 0.33432432],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            # *CIE Standard Illuminant D Series* *D65*.
            XYZ_to_XYB(xp_as_array([0.95045593, 1.00000000, 1.08905775], xp=xp)),
            [0.00000000, 0.84530856, 0.84530856],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # *sRGB* red, green and blue primaries.
        xp_assert_close(
            XYZ_to_XYB(
                xp_as_array(
                    [
                        [0.41239080, 0.21263901, 0.01933082],
                        [0.35758434, 0.71516868, 0.11919478],
                        [0.18048079, 0.07219232, 0.95053215],
                    ],
                    xp=xp,
                )
            ),
            [
                [0.02810008, 0.48818820, 0.47165898],
                [-0.01538612, 0.71478137, 0.43707676],
                [0.00000000, 0.27812820, 0.66613986],
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_spow_XYZ_to_XYB(self) -> None:
        """
        Test :func:`colour.models.rgb.xyb.XYZ_to_XYB` definition independence
        from the signed power setting.
        """

        XYZ = np.array([-0.20654008, -0.12197225, -0.05136952])
        XYB = XYZ_to_XYB(XYZ)
        assert np.all(np.isfinite(XYB))

        with spow_enable(False):
            xp_assert_close(XYZ_to_XYB(XYZ), XYB, atol=TOLERANCE_ABSOLUTE_TESTS)
            xp_assert_close(XYB_to_XYZ(XYB), XYZ, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_n_dimensional_XYZ_to_XYB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.xyb.XYZ_to_XYB` definition
        n-dimensional support.
        """

        XYZ = xp_as_array([0.20654008, 0.12197225, 0.05136952], xp=xp)
        XYB = as_ndarray(XYZ_to_XYB(XYZ))

        XYZ = xp.tile(XYZ, (6, 1))
        XYB = xp.tile(xp_as_array(XYB, xp=xp), (6, 1))
        xp_assert_close(XYZ_to_XYB(XYZ), XYB, atol=TOLERANCE_ABSOLUTE_TESTS)

        XYZ = xp_reshape(XYZ, (2, 3, 3), xp=xp)
        XYB = xp_reshape(XYB, (2, 3, 3), xp=xp)
        xp_assert_close(XYZ_to_XYB(XYZ), XYB, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_XYZ_to_XYB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.xyb.XYZ_to_XYB` definition domain and
        range scale support.
        """

        XYZ = xp_as_array([0.20654008, 0.12197225, 0.05136952], xp=xp)
        XYB = as_ndarray(XYZ_to_XYB(XYZ))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    XYZ_to_XYB(XYZ * factor),
                    XYB * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_XYZ_to_XYB(self) -> None:
        """
        Test :func:`colour.models.rgb.xyb.XYZ_to_XYB` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        XYZ_to_XYB(cases)


class TestXYB_to_XYZ:
    """
    Define :func:`colour.models.rgb.xyb.XYB_to_XYZ` definition unit tests
    methods.
    """

    def test_XYB_to_XYZ(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.xyb.XYB_to_XYZ` definition."""

        xp_assert_close(
            XYB_to_XYZ(xp_as_array([0.01776702, 0.37252982, 0.36786461], xp=xp)),
            [0.20654006, 0.12197225, 0.05136954],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            XYB_to_XYZ(xp_as_array([-0.00782536, 0.44771983, 0.33432432], xp=xp)),
            [0.14222008, 0.23042769, 0.10495775],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            XYB_to_XYZ(xp_as_array([0.00000000, 0.84530856, 0.84530856], xp=xp)),
            [0.95045592, 0.99999999, 1.08905774],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_XYB_to_XYZ(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.xyb.XYB_to_XYZ` definition
        n-dimensional support.
        """

        XYB = xp_as_array([0.01776702, 0.37252982, 0.36786461], xp=xp)
        XYZ = as_ndarray(XYB_to_XYZ(XYB))

        XYB = xp.tile(XYB, (6, 1))
        XYZ = xp.tile(xp_as_array(XYZ, xp=xp), (6, 1))
        xp_assert_close(XYB_to_XYZ(XYB), XYZ, atol=TOLERANCE_ABSOLUTE_TESTS)

        XYB = xp_reshape(XYB, (2, 3, 3), xp=xp)
        XYZ = xp_reshape(XYZ, (2, 3, 3), xp=xp)
        xp_assert_close(XYB_to_XYZ(XYB), XYZ, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_XYB_to_XYZ(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.xyb.XYB_to_XYZ` definition domain and
        range scale support.
        """

        XYB = xp_as_array([0.01776702, 0.37252982, 0.36786461], xp=xp)
        XYZ = as_ndarray(XYB_to_XYZ(XYB))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    XYB_to_XYZ(XYB * factor),
                    XYZ * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_XYB_to_XYZ(self) -> None:
        """
        Test :func:`colour.models.rgb.xyb.XYB_to_XYZ` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        XYB_to_XYZ(cases)
