"""Define the unit tests for the :mod:`colour.models.rgb.orgb` module."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

from itertools import product

import numpy as np

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb import RGB_to_oRGB, oRGB_to_RGB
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
    "TestRGB_to_oRGB",
    "TestoRGB_to_RGB",
]


class TestRGB_to_oRGB:
    """
    Define :func:`colour.models.rgb.orgb.RGB_to_oRGB` definition unit tests
    methods.
    """

    def test_RGB_to_oRGB(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.orgb.RGB_to_oRGB` definition."""

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([0.45620519, 0.03081071, 0.04091952], xp=xp)),
            [0.15915606, -0.00656202, 0.42037055],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([0.2, 0.6, 0.3], xp=xp)),
            [0.4462, -0.06522818, -0.35459589],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            RGB_to_oRGB(xp_as_array([0.8, 0.5, 0.2], xp=xp)),
            [0.5555, 0.36742777, 0.36741377],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_RGB_to_oRGB_primaries(self, xp: ModuleType) -> None:
        """
        Test that the *oRGB* primaries lie on the expected opponent axes.
        """

        for RGB, oRGB in (
            ([1, 0, 0], [0.299, 0, 1]),
            ([0, 1, 0], [0.587, 0, -1]),
            ([0, 0, 1], [0.114, -1, 0]),
            ([1, 1, 0], [0.886, 1, 0]),
            ([1, 1, 1], [1, 0, 0]),
            ([0, 0, 0], [0, 0, 0]),
        ):
            xp_assert_close(
                RGB_to_oRGB(xp_as_array(RGB, xp=xp)),
                oRGB,
                atol=max(TOLERANCE_ABSOLUTE_TESTS, 0.0001),
            )

    def test_n_dimensional_RGB_to_oRGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.orgb.RGB_to_oRGB` definition
        n-dimensional support.
        """

        RGB = xp_as_array([0.45620519, 0.03081071, 0.04091952], xp=xp)
        oRGB = as_ndarray(RGB_to_oRGB(RGB))

        RGB = xp.tile(RGB, (6, 1))
        oRGB = xp.tile(xp_as_array(oRGB, xp=xp), (6, 1))
        xp_assert_close(RGB_to_oRGB(RGB), oRGB, atol=TOLERANCE_ABSOLUTE_TESTS)

        RGB = xp_reshape(RGB, (2, 3, 3), xp=xp)
        oRGB = xp_reshape(oRGB, (2, 3, 3), xp=xp)
        xp_assert_close(RGB_to_oRGB(RGB), oRGB, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_RGB_to_oRGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.orgb.RGB_to_oRGB` definition domain and
        range scale support.
        """

        RGB = xp_as_array([0.45620519, 0.03081071, 0.04091952], xp=xp)
        oRGB = as_ndarray(RGB_to_oRGB(RGB))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    RGB_to_oRGB(RGB * factor),
                    oRGB * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_RGB_to_oRGB(self) -> None:
        """
        Test :func:`colour.models.rgb.orgb.RGB_to_oRGB` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        RGB_to_oRGB(cases)


class TestoRGB_to_RGB:
    """
    Define :func:`colour.models.rgb.orgb.oRGB_to_RGB` definition unit tests
    methods.
    """

    def test_oRGB_to_RGB(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.orgb.oRGB_to_RGB` definition."""

        xp_assert_close(
            oRGB_to_RGB(xp_as_array([0.15915606, -0.00656202, 0.42037055], xp=xp)),
            [0.45620519, 0.03081071, 0.04091952],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oRGB_to_RGB(xp_as_array([0.4462, -0.06522818, -0.35459589], xp=xp)),
            [0.2, 0.6, 0.3],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oRGB_to_RGB(xp_as_array([0.5555, 0.36742777, 0.36741377], xp=xp)),
            [0.8, 0.5, 0.2],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_oRGB_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.orgb.oRGB_to_RGB` definition
        n-dimensional support.
        """

        oRGB = xp_as_array([0.15915606, -0.00656202, 0.42037055], xp=xp)
        RGB = as_ndarray(oRGB_to_RGB(oRGB))

        oRGB = xp.tile(oRGB, (6, 1))
        RGB = xp.tile(xp_as_array(RGB, xp=xp), (6, 1))
        xp_assert_close(oRGB_to_RGB(oRGB), RGB, atol=TOLERANCE_ABSOLUTE_TESTS)

        oRGB = xp_reshape(oRGB, (2, 3, 3), xp=xp)
        RGB = xp_reshape(RGB, (2, 3, 3), xp=xp)
        xp_assert_close(oRGB_to_RGB(oRGB), RGB, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_oRGB_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.orgb.oRGB_to_RGB` definition domain and
        range scale support.
        """

        oRGB = xp_as_array([0.15915606, -0.00656202, 0.42037055], xp=xp)
        RGB = as_ndarray(oRGB_to_RGB(oRGB))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    oRGB_to_RGB(oRGB * factor),
                    RGB * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_oRGB_to_RGB(self) -> None:
        """
        Test :func:`colour.models.rgb.orgb.oRGB_to_RGB` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        oRGB_to_RGB(cases)
