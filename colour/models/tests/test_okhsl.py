"""Define the unit tests for the :mod:`colour.models.okhsl` module."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

from itertools import product

import numpy as np

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models import Okhsl_to_Oklab, Okhsv_to_Oklab, Oklab_to_Okhsl, Oklab_to_Okhsv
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
    "TestOklab_to_Okhsl",
    "TestOkhsl_to_Oklab",
    "TestOklab_to_Okhsv",
    "TestOkhsv_to_Oklab",
]


class TestOklab_to_Okhsl:
    """
    Define :func:`colour.models.okhsl.Oklab_to_Okhsl` definition unit tests
    methods.
    """

    def test_Oklab_to_Okhsl(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.okhsl.Oklab_to_Okhsl` definition."""

        xp_assert_close(
            Oklab_to_Okhsl(xp_as_array([0.51634019, 0.15469500, 0.06289579], xp=xp)),
            [0.06146012, 0.83084546, 0.43980783],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            Oklab_to_Okhsl(xp_as_array([0.59910746, -0.11139207, 0.07508465], xp=xp)),
            [0.40560491, 0.85273838, 0.53482721],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            Oklab_to_Okhsl(xp_as_array([0.40000000, 0.02000000, -0.20000000], xp=xp)),
            [0.76586276, 0.92031273, 0.30797211],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_achromatic_Oklab_to_Okhsl(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Oklab_to_Okhsl` definition black and
        white support.
        """

        xp_assert_close(
            Oklab_to_Okhsl(xp_as_array([0.0, 0.0, 0.0], xp=xp)),
            [0.0, 0.0, 0.0],
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-6),
        )

        xp_assert_close(
            Oklab_to_Okhsl(xp_as_array([1.0, 0.0, 0.0], xp=xp)),
            [0.0, 0.0, 1.0],
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-6),
        )

    def test_n_dimensional_Oklab_to_Okhsl(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Oklab_to_Okhsl` definition
        n-dimensional support.
        """

        Lab = xp_as_array([0.51634019, 0.15469500, 0.06289579], xp=xp)
        HSL = as_ndarray(Oklab_to_Okhsl(Lab))

        Lab = xp.tile(Lab, (6, 1))
        HSL = xp.tile(xp_as_array(HSL, xp=xp), (6, 1))
        xp_assert_close(Oklab_to_Okhsl(Lab), HSL, atol=TOLERANCE_ABSOLUTE_TESTS)

        Lab = xp_reshape(Lab, (2, 3, 3), xp=xp)
        HSL = xp_reshape(HSL, (2, 3, 3), xp=xp)
        xp_assert_close(Oklab_to_Okhsl(Lab), HSL, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_Oklab_to_Okhsl(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Oklab_to_Okhsl` definition domain and
        range scale support.
        """

        Lab = xp_as_array([0.51634019, 0.15469500, 0.06289579], xp=xp)
        HSL = as_ndarray(Oklab_to_Okhsl(Lab))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    Oklab_to_Okhsl(Lab * factor),
                    HSL * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_Oklab_to_Okhsl(self) -> None:
        """
        Test :func:`colour.models.okhsl.Oklab_to_Okhsl` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        Oklab_to_Okhsl(cases)


class TestOkhsl_to_Oklab:
    """
    Define :func:`colour.models.okhsl.Okhsl_to_Oklab` definition unit tests
    methods.
    """

    def test_Okhsl_to_Oklab(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.okhsl.Okhsl_to_Oklab` definition."""

        xp_assert_close(
            Okhsl_to_Oklab(xp_as_array([0.06146012, 0.83084546, 0.43980783], xp=xp)),
            [0.51634019, 0.15469500, 0.06289579],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            Okhsl_to_Oklab(xp_as_array([0.40560491, 0.85273838, 0.53482721], xp=xp)),
            [0.59910746, -0.11139207, 0.07508465],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            Okhsl_to_Oklab(xp_as_array([0.76586276, 0.92031273, 0.30797211], xp=xp)),
            [0.40000000, 0.02000000, -0.20000000],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_achromatic_Okhsl_to_Oklab(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Okhsl_to_Oklab` definition black and
        white support.
        """

        xp_assert_close(
            Okhsl_to_Oklab(xp_as_array([0.6, 0.7, 0.0], xp=xp)),
            [0.0, 0.0, 0.0],
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-6),
        )

        xp_assert_close(
            Okhsl_to_Oklab(xp_as_array([0.6, 0.0, 1.0], xp=xp)),
            [1.0, 0.0, 0.0],
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-6),
        )

    def test_n_dimensional_Okhsl_to_Oklab(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Okhsl_to_Oklab` definition
        n-dimensional support.
        """

        HSL = xp_as_array([0.06146012, 0.83084546, 0.43980783], xp=xp)
        Lab = as_ndarray(Okhsl_to_Oklab(HSL))

        HSL = xp.tile(HSL, (6, 1))
        Lab = xp.tile(xp_as_array(Lab, xp=xp), (6, 1))
        xp_assert_close(Okhsl_to_Oklab(HSL), Lab, atol=TOLERANCE_ABSOLUTE_TESTS)

        HSL = xp_reshape(HSL, (2, 3, 3), xp=xp)
        Lab = xp_reshape(Lab, (2, 3, 3), xp=xp)
        xp_assert_close(Okhsl_to_Oklab(HSL), Lab, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_Okhsl_to_Oklab(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Okhsl_to_Oklab` definition domain and
        range scale support.
        """

        HSL = xp_as_array([0.06146012, 0.83084546, 0.43980783], xp=xp)
        Lab = as_ndarray(Okhsl_to_Oklab(HSL))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    Okhsl_to_Oklab(HSL * factor),
                    Lab * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_Okhsl_to_Oklab(self) -> None:
        """
        Test :func:`colour.models.okhsl.Okhsl_to_Oklab` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        Okhsl_to_Oklab(cases)


class TestOklab_to_Okhsv:
    """
    Define :func:`colour.models.okhsl.Oklab_to_Okhsv` definition unit tests
    methods.
    """

    def test_Oklab_to_Okhsv(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.okhsl.Oklab_to_Okhsv` definition."""

        xp_assert_close(
            Oklab_to_Okhsv(xp_as_array([0.51634019, 0.15469500, 0.06289579], xp=xp)),
            [0.06146012, 0.84950111, 0.71686519],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            Oklab_to_Okhsv(xp_as_array([0.59910746, -0.11139207, 0.07508465], xp=xp)),
            [0.40560491, 0.67737091, 0.60972315],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            Oklab_to_Okhsv(xp_as_array([0.40000000, 0.02000000, -0.20000000], xp=xp)),
            [0.76586276, 0.90572154, 0.68871427],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_achromatic_Oklab_to_Okhsv(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Oklab_to_Okhsv` definition black and
        white support.
        """

        xp_assert_close(
            Oklab_to_Okhsv(xp_as_array([0.0, 0.0, 0.0], xp=xp)),
            [0.0, 0.0, 0.0],
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-6),
        )

        xp_assert_close(
            Oklab_to_Okhsv(xp_as_array([1.0, 0.0, 0.0], xp=xp)),
            [0.0, 0.0, 1.0],
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-6),
        )

    def test_n_dimensional_Oklab_to_Okhsv(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Oklab_to_Okhsv` definition
        n-dimensional support.
        """

        Lab = xp_as_array([0.51634019, 0.15469500, 0.06289579], xp=xp)
        HSV = as_ndarray(Oklab_to_Okhsv(Lab))

        Lab = xp.tile(Lab, (6, 1))
        HSV = xp.tile(xp_as_array(HSV, xp=xp), (6, 1))
        xp_assert_close(Oklab_to_Okhsv(Lab), HSV, atol=TOLERANCE_ABSOLUTE_TESTS)

        Lab = xp_reshape(Lab, (2, 3, 3), xp=xp)
        HSV = xp_reshape(HSV, (2, 3, 3), xp=xp)
        xp_assert_close(Oklab_to_Okhsv(Lab), HSV, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_Oklab_to_Okhsv(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Oklab_to_Okhsv` definition domain and
        range scale support.
        """

        Lab = xp_as_array([0.51634019, 0.15469500, 0.06289579], xp=xp)
        HSV = as_ndarray(Oklab_to_Okhsv(Lab))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    Oklab_to_Okhsv(Lab * factor),
                    HSV * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_Oklab_to_Okhsv(self) -> None:
        """
        Test :func:`colour.models.okhsl.Oklab_to_Okhsv` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        Oklab_to_Okhsv(cases)


class TestOkhsv_to_Oklab:
    """
    Define :func:`colour.models.okhsl.Okhsv_to_Oklab` definition unit tests
    methods.
    """

    def test_Okhsv_to_Oklab(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.okhsl.Okhsv_to_Oklab` definition."""

        xp_assert_close(
            Okhsv_to_Oklab(xp_as_array([0.06146012, 0.84950111, 0.71686519], xp=xp)),
            [0.51634019, 0.15469500, 0.06289579],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            Okhsv_to_Oklab(xp_as_array([0.40560491, 0.67737091, 0.60972315], xp=xp)),
            [0.59910746, -0.11139207, 0.07508465],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            Okhsv_to_Oklab(xp_as_array([0.76586276, 0.90572154, 0.68871427], xp=xp)),
            [0.40000000, 0.02000000, -0.20000000],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_achromatic_Okhsv_to_Oklab(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Okhsv_to_Oklab` definition black and
        white support.
        """

        xp_assert_close(
            Okhsv_to_Oklab(xp_as_array([0.6, 0.7, 0.0], xp=xp)),
            [0.0, 0.0, 0.0],
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-6),
        )

        xp_assert_close(
            Okhsv_to_Oklab(xp_as_array([0.6, 0.0, 1.0], xp=xp)),
            [1.0, 0.0, 0.0],
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-6),
        )

    def test_n_dimensional_Okhsv_to_Oklab(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Okhsv_to_Oklab` definition
        n-dimensional support.
        """

        HSV = xp_as_array([0.06146012, 0.84950111, 0.71686519], xp=xp)
        Lab = as_ndarray(Okhsv_to_Oklab(HSV))

        HSV = xp.tile(HSV, (6, 1))
        Lab = xp.tile(xp_as_array(Lab, xp=xp), (6, 1))
        xp_assert_close(Okhsv_to_Oklab(HSV), Lab, atol=TOLERANCE_ABSOLUTE_TESTS)

        HSV = xp_reshape(HSV, (2, 3, 3), xp=xp)
        Lab = xp_reshape(Lab, (2, 3, 3), xp=xp)
        xp_assert_close(Okhsv_to_Oklab(HSV), Lab, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_Okhsv_to_Oklab(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.okhsl.Okhsv_to_Oklab` definition domain and
        range scale support.
        """

        HSV = xp_as_array([0.06146012, 0.84950111, 0.71686519], xp=xp)
        Lab = as_ndarray(Okhsv_to_Oklab(HSV))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    Okhsv_to_Oklab(HSV * factor),
                    Lab * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_Okhsv_to_Oklab(self) -> None:
        """
        Test :func:`colour.models.okhsl.Okhsv_to_Oklab` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        Okhsv_to_Oklab(cases)
