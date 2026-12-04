"""
Define the unit tests for the :mod:`colour.difference.delta_e` module.

References
----------
-   :cite:`Sharma2005b` : Sharma, G., Wu, W., & Dalal, E. N. (2005). The
    CIEDE2000 color-difference formula: Implementation notes, supplementary
    test data, and mathematical observations. Color Research & Application,
    30(1), 21-30. doi:10.1002/col.20070
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import Callable, ModuleType

from itertools import product

import numpy as np
import pytest

from colour.algebra import euclidean_distance
from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.difference import (
    delta_E_CIE1976,
    delta_E_CIE1994,
    delta_E_CIE2000,
    delta_E_CMC,
    delta_E_HyAB,
    delta_E_HyCH,
    delta_E_ITP,
)
from colour.difference.delta_e import intermediate_attributes_CIE2000
from colour.utilities import (
    as_ndarray,
    caching_enable,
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
    "TestDelta_E_CIE1976",
    "TestDelta_E_CIE1994",
    "TestDelta_E_CIE2000",
    "TestDelta_E_CMC",
    "TestDelta_E_ITP",
    "TestDelta_E_HyAB",
    "TestDelta_E_HyCH",
]


class TestDelta_E_CIE1976:
    """
    Define :func:`colour.difference.delta_e.delta_E_CIE1976` definition unit
    tests methods.

    Notes
    -----
    -   :func:`colour.difference.delta_e.delta_E_CIE1976` definition is a
        wrapper around :func:`colour.algebra.geometry.euclidean_distance`
        definition, thus unit tests are not entirely implemented.
    """

    def test_delta_E_CIE1976(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_CIE1976` definition."""

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)

        additional_data = delta_E_CIE1976(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp_reshape(xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1)), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1)), (2, 3, 3), xp=xp)

        xp_assert_close(
            delta_E_CIE1976(Lab_1, Lab_2),
            as_ndarray(euclidean_distance(Lab_1, Lab_2)),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        tmp = delta_E_CIE1976(Lab_1, Lab_2, additional_data=True)
        xp_assert_close(
            xp.stack([*tmp.values]),
            xp.stack(
                [
                    xp.full((2, 3), float(as_ndarray(val)))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_CIE1976(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1976` definition
        n-dimensional arrays support.
        """

    def test_domain_range_scale_delta_E_CIE1976(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1976` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CIE1976(Lab_1 * factor, Lab_2 * factor),
                    as_ndarray(euclidean_distance(Lab_1, Lab_2)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_CIE1976(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1976` definition nan
        support.
        """

    def test_delta_E_CIE1976_gradients(
        self, xp: ModuleType, autodiff: Callable
    ) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_CIE1976,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)


class TestDelta_E_CIE1994:
    """
    Define :func:`colour.difference.delta_e.delta_E_CIE1994` definition unit
    tests methods.
    """

    def test_delta_E_CIE1994(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_CIE1994` definition."""

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            1.671119130541200,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
            ),
            83.779225500887094,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
            ),
            10.053931954553839,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing textiles boolean
        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
                textiles=True,
            ),
            88.335553057506502,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
                textiles=True,
            ),
            10.612657890048272,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 8.32281957, -73.58297716], xp=xp),
                textiles=True,
            ),
            60.368687261063329,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        # The tiny hue diagnostic subtracts nearly equal squared differences.
        components = as_ndarray(
            xp.stack(
                list(
                    delta_E_CIE1994(
                        xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                        xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
                        additional_data=True,
                    ).values
                )
            )
        )
        xp_assert_close(
            components[:3],
            [1.6711191305411999, -1.6672370199999946, -0.11383155366801864],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        hue_tolerance = 0.002 if components.dtype.itemsize == 4 else 0
        xp_assert_close(
            components[3],
            0.0014983296827213444,
            atol=max(TOLERANCE_ABSOLUTE_TESTS, hue_tolerance),
        )

    def test_n_dimensional_delta_E_CIE1994(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1994` definition
        n-dimensional arrays support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = as_ndarray(delta_E_CIE1994(Lab_1, Lab_2))
        additional_data = delta_E_CIE1994(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_CIE1994(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp.stack(list(delta_E_CIE1994(Lab_1, Lab_2, additional_data=True).values)),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_CIE1994(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp.stack(list(delta_E_CIE1994(Lab_1, Lab_2, additional_data=True).values)),
            xp.stack(
                [
                    xp.full((2, 3), float(as_ndarray(val)))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_CIE1994(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1994` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CIE1994(Lab_1, Lab_2)
        additional_data = delta_E_CIE1994(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CIE1994(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_CIE1994(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_CIE1994(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1994` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_CIE1994(cases, cases)
        delta_E_CIE1994(cases, cases, additional_data=True)

    def test_delta_E_CIE1994_gradients(
        self, xp: ModuleType, autodiff: Callable
    ) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_CIE1994,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)

        for additional_data in (False, True):

            def distance(
                first: typing.Any,
                second: typing.Any,
                additional_data: bool = additional_data,
            ) -> typing.Any:
                if additional_data:
                    return delta_E_CIE1994(first, second, additional_data=True).dE
                return delta_E_CIE1994(first, second)

            with caching_enable(False):
                _value, gradients, inputs = autodiff(
                    distance,
                    [[50.0, 0.0, 0.0], [48.0, -0.1, 12.0]],
                    [[60.0, 0.0, 0.0], [50.6, -0.11, 14.8]],
                )
                for gradient in gradients:
                    xp_assert_close(
                        gradient[0, 1:],
                        [0.0, 0.0],
                        atol=TOLERANCE_ABSOLUTE_TESTS,
                    )
                if xp.__name__.startswith("jax"):
                    jax = pytest.importorskip("jax")
                    forward = jax.jacfwd(distance, argnums=(0, 1))(*inputs)
                    reverse = jax.jacrev(distance, argnums=(0, 1))(*inputs)
                    for actual, expected in zip(forward, reverse, strict=True):
                        xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)

        with caching_enable(False):
            _value, gradients, inputs = autodiff(
                delta_E_CIE1994, [50.0, 10.0, 20.0], [60.0, 10.0, 20.0]
            )
            if xp.__name__.startswith("jax"):
                jax = pytest.importorskip("jax")
                forward = jax.jacfwd(delta_E_CIE1994, argnums=(0, 1))(*inputs)
                reverse = jax.jacrev(delta_E_CIE1994, argnums=(0, 1))(*inputs)
                for actual, expected, gradient in zip(
                    forward, reverse, gradients, strict=True
                ):
                    xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
                    xp_assert_close(actual, gradient, atol=TOLERANCE_ABSOLUTE_TESTS)


class TestIntermediateAttributes_CIE2000:
    """
    Define :func:`colour.difference.delta_e.intermediate_attributes_CIE2000`
    definition unit tests methods.
    """

    def test_intermediate_attributes_CIE2000(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.intermediate_attributes_CIE2000`
        definition.
        """

        xp_assert_close(
            intermediate_attributes_CIE2000(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            xp_as_array(
                [
                    1.00010211,
                    19.07826821,
                    4.72266955,
                    1.66723702,
                    2.16616092,
                    0.01050306,
                    -0.00000000,
                ],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )


class TestDelta_E_CIE2000:
    """
    Define :func:`colour.difference.delta_e.delta_E_CIE2000` definition unit
    tests methods.
    """

    def test_delta_E_CIE2000(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition."""

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            1.670930327213592,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
            ),
            94.03564903,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
            ),
            14.87906419,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing textiles boolean
        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([50.00000000, 426.67945353, 72.39590835], xp=xp),
                textiles=True,
            ),
            95.79205352,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([50.00000000, 74.05216981, 276.45318193], xp=xp),
                textiles=True,
            ),
            23.55420943,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([50.00000000, 8.32281957, -73.58297716], xp=xp),
                textiles=True,
            ),
            70.63213819,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        xp_assert_close(
            xp.stack(
                list(
                    delta_E_CIE2000(
                        xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                        xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
                        additional_data=True,
                    ).values
                )
            ),
            [
                1.6709303272135918,
                1.6670667983081124,
                0.11354075196350125,
                0.0022239659222892624,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_CIE2000(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition
        n-dimensional arrays support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CIE2000(Lab_1, Lab_2)
        additional_data = delta_E_CIE2000(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_CIE2000(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_CIE2000(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_CIE2000(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_CIE2000(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_CIE2000(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CIE2000(Lab_1, Lab_2)
        additional_data = delta_E_CIE2000(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CIE2000(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_CIE2000(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_CIE2000(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_CIE2000(cases, cases)
        delta_E_CIE2000(cases, cases, additional_data=True)

    def test_delta_E_CIE2000_Sharma2004(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition
        using Sharma (2004) dataset.

        References
        ----------
        :cite:`Sharma2005b`
        """

        # NOTE: The 14th test case is excluded as "Numpy" 1.24.0 introduced
        # numerical differences between "Linux" and "macOS / Windows" with the
        # "np.arctan2" definition :
        #
        #             |               Ubuntu |      macOS / Windows |
        # C_1_ab      |    2.490000200803205 |    2.490000200803205 |
        # C_2_ab      |    2.490000200803205 |    2.490000200803205 |
        # C_bar_ab    |    2.490000200803205 |    2.490000200803205 |
        # C_bar_ab_7  |  593.465770158617033 |  593.465770158617033 |
        # G           |    0.499844088629080 |    0.499844088629080 |
        # a_p_1       |   -0.001499844088629 |   -0.001499844088629 |
        # a_p_2       |    0.001499844088629 |    0.001499844088629 |
        # C_p_1       |    2.490000451713271 |    2.490000451713271 |
        # C_p_2       |    2.490000451713271 |    2.490000451713271 |
        # h_p_1       |   90.034511938077543 |   90.034511938077557 | <--
        # h_p_2       |  270.034511938077571 |  270.034511938077571 |
        # delta_L_p   |    0.000000000000000 |    0.000000000000000 |
        # delta_C_p   |    0.000000000000000 |    0.000000000000000 |
        # h_p_2_s_1   |  180.000000000000028 |  180.000000000000000 | <--
        # C_p_1_m_2   |    6.200102249532291 |    6.200102249532291 |
        # delta_h_p   | -179.999999999999972 |  180.000000000000000 | <--
        # delta_H_p   |   -4.980000903426540 |    4.980000903426541 | <--
        # L_bar_p     |   50.000000000000000 |   50.000000000000000 |
        # C_bar_p     |    2.490000451713271 |    2.490000451713271 |
        # a_h_p_1_s_2 |  180.000000000000028 |  180.000000000000000 | <--
        # h_p_1_a_2   |  360.069023876155143 |  360.069023876155143 |
        # h_bar_p     |    0.034511938077571 |  180.034511938077571 |
        # T           |    1.319683185432364 |    0.977862082189372 | <--
        # delta_theta |    0.000000000000000 |    0.000016235458767 | <--
        # C_bar_p_7   |  593.466188771459770 |  593.466188771459770 |
        # R_C         |    0.000623645703630 |    0.000623645703630 |
        # L_bar_p_2   |    0.000000000000000 |    0.000000000000000 |
        # S_L         |    1.000000000000000 |    1.000000000000000 |
        # S_C         |    1.112050020327097 |    1.112050020327097 |
        # S_H         |    1.049290175917675 |    1.036523155395472 | <--
        # R_T         |   -0.000000000000000 |   -0.000000000353435 | <--
        # d_E         |    4.746066453039259 |    4.804524508211768 | <--

        Lab_1 = xp_as_array(
            [
                [50.0000, 2.6772, -79.7751],
                [50.0000, 3.1571, -77.2803],
                [50.0000, 2.8361, -74.0200],
                [50.0000, -1.3802, -84.2814],
                [50.0000, -1.1848, -84.8006],
                [50.0000, -0.9009, -85.5211],
                [50.0000, 0.0000, 0.0000],
                [50.0000, -1.0000, 2.0000],
                [50.0000, 2.4900, -0.0010],
                [50.0000, 2.4900, -0.0010],
                [50.0000, 2.4900, -0.0010],
                [50.0000, 2.4900, -0.0010],
                [50.0000, -0.0010, 2.4900],
                # [50.0000, -0.0010, 2.4900],
                [50.0000, -0.0010, 2.4900],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [60.2574, -34.0099, 36.2677],
                [63.0109, -31.0961, -5.8663],
                [61.2901, 3.7196, -5.3901],
                [35.0831, -44.1164, 3.7933],
                [22.7233, 20.0904, -46.6940],
                [36.4612, 47.8580, 18.3852],
                [90.8027, -2.0831, 1.4410],
                [90.9257, -0.5406, -0.9208],
                [6.7747, -0.2908, -2.4247],
                [2.0776, 0.0795, -1.1350],
            ],
            xp=xp,
        )

        Lab_2 = xp_as_array(
            [
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, -1.0000, 2.0000],
                [50.0000, 0.0000, 0.0000],
                [50.0000, -2.4900, 0.0009],
                [50.0000, -2.4900, 0.0010],
                [50.0000, -2.4900, 0.0011],
                [50.0000, -2.4900, 0.0012],
                [50.0000, 0.0009, -2.4900],
                # [50.0000, 0.0010, -2.4900],
                [50.0000, 0.0011, -2.4900],
                [50.0000, 0.0000, -2.5000],
                [73.0000, 25.0000, -18.0000],
                [61.0000, -5.0000, 29.0000],
                [56.0000, -27.0000, -3.0000],
                [58.0000, 24.0000, 15.0000],
                [50.0000, 3.1736, 0.5854],
                [50.0000, 3.2972, 0.0000],
                [50.0000, 1.8634, 0.5757],
                [50.0000, 3.2592, 0.3350],
                [60.4626, -34.1751, 39.4387],
                [62.8187, -29.7946, -4.0864],
                [61.4292, 2.2480, -4.9620],
                [35.0232, -40.0716, 1.5901],
                [23.0331, 14.9730, -42.5619],
                [36.2715, 50.5065, 21.2231],
                [91.1528, -1.6435, 0.0447],
                [88.6381, -0.8985, -0.7239],
                [5.8714, -0.0985, -2.2286],
                [0.9033, -0.0636, -0.5514],
            ],
            xp=xp,
        )

        d_E = np.array(
            [
                2.0425,
                2.8615,
                3.4412,
                1.0000,
                1.0000,
                1.0000,
                2.3669,
                2.3669,
                7.1792,
                7.1792,
                7.2195,
                7.2195,
                4.8045,
                # 4.8045,
                4.7461,
                4.3065,
                27.1492,
                22.8977,
                31.9030,
                19.4535,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.2644,
                1.2630,
                1.8731,
                1.8645,
                2.0373,
                1.4146,
                1.4441,
                1.5381,
                0.6377,
                0.9082,
            ]
        )

        xp_assert_close(
            delta_E_CIE2000(Lab_1, Lab_2),
            d_E,
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 0.0001),
        )

    def test_delta_E_CIE2000_gradients(
        self, xp: ModuleType, autodiff: Callable
    ) -> None:
        """Test gradient propagation to both colour inputs."""

        # Deep-copying intermediate tensors used to detach the graph.
        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_CIE2000,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)

        for additional_data in (False, True):

            def distance(
                first: typing.Any,
                second: typing.Any,
                additional_data: bool = additional_data,
            ) -> typing.Any:
                if additional_data:
                    return delta_E_CIE2000(first, second, additional_data=True).dE
                return delta_E_CIE2000(first, second)

            with caching_enable(False):
                _value, gradients, inputs = autodiff(
                    distance,
                    [[50.0, 0.0, 0.0], [48.0, -0.1, 12.0]],
                    [[60.0, 0.0, 0.0], [50.6, -0.11, 14.8]],
                )
                for gradient in gradients:
                    xp_assert_close(
                        gradient[0, 1:],
                        [0.0, 0.0],
                        atol=TOLERANCE_ABSOLUTE_TESTS,
                    )
                if xp.__name__.startswith("jax"):
                    jax = pytest.importorskip("jax")
                    forward = jax.jacfwd(distance, argnums=(0, 1))(*inputs)
                    reverse = jax.jacrev(distance, argnums=(0, 1))(*inputs)
                    for actual, expected in zip(forward, reverse, strict=True):
                        xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)


class TestDelta_E_CMC:
    """
    Define :func:`colour.difference.delta_e.delta_E_CMC` definition unit tests
    methods.
    """

    def test_delta_E_CMC(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_CMC` definition."""

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            0.899699975683419,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
            ),
            172.70477129,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
            ),
            20.59732717,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing l float
        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
                l=1,
            ),
            172.70477129,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
                l=1,
            ),
            20.59732717,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 8.32281957, -73.58297716], xp=xp),
                l=1,
            ),
            121.71841479,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        # The tiny hue diagnostic subtracts nearly equal squared differences.
        components = as_ndarray(
            xp.stack(
                list(
                    delta_E_CMC(
                        xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                        xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
                        additional_data=True,
                    ).values
                )
            )
        )
        xp_assert_close(
            components[:3],
            [0.8996999756834185, -0.7743459246308059, -0.4580766751407644],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        hue_tolerance = 0.005 if components.dtype.itemsize == 4 else 0
        xp_assert_close(
            components[3],
            0.003767617866617381,
            atol=max(TOLERANCE_ABSOLUTE_TESTS, hue_tolerance),
        )

    def test_n_dimensional_delta_E_CMC(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CMC` definition
        n-dimensional arrays support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CMC(Lab_1, Lab_2)
        additional_data = delta_E_CMC(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_CMC(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_CMC(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_CMC(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_CMC(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_CMC(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CMC` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CMC(Lab_1, Lab_2)
        additional_data = delta_E_CMC(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CMC(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_CMC(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_CMC(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CMC` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_CMC(cases, cases)
        delta_E_CMC(cases, cases, additional_data=True)

    def test_delta_E_CMC_gradients(self, xp: ModuleType, autodiff: Callable) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_CMC,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)

        for additional_data in (False, True):

            def distance(
                first: typing.Any,
                second: typing.Any,
                additional_data: bool = additional_data,
            ) -> typing.Any:
                if additional_data:
                    return delta_E_CMC(first, second, additional_data=True).dE
                return delta_E_CMC(first, second)

            with caching_enable(False):
                _value, gradients, inputs = autodiff(
                    distance,
                    [[50.0, 0.0, 0.0], [48.0, -0.1, 12.0]],
                    [[60.0, 0.0, 0.0], [50.6, -0.11, 14.8]],
                )
                for gradient in gradients:
                    xp_assert_close(
                        gradient[0, 1:],
                        [0.0, 0.0],
                        atol=TOLERANCE_ABSOLUTE_TESTS,
                    )
                if xp.__name__.startswith("jax"):
                    jax = pytest.importorskip("jax")
                    forward = jax.jacfwd(distance, argnums=(0, 1))(*inputs)
                    reverse = jax.jacrev(distance, argnums=(0, 1))(*inputs)
                    for actual, expected in zip(forward, reverse, strict=True):
                        xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)

        with caching_enable(False):
            _value, gradients, inputs = autodiff(
                delta_E_CMC, [50.0, 10.0, 20.0], [60.0, 10.0, 20.0]
            )
            if xp.__name__.startswith("jax"):
                jax = pytest.importorskip("jax")
                forward = jax.jacfwd(delta_E_CMC, argnums=(0, 1))(*inputs)
                reverse = jax.jacrev(delta_E_CMC, argnums=(0, 1))(*inputs)
                for actual, expected, gradient in zip(
                    forward, reverse, gradients, strict=True
                ):
                    xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
                    xp_assert_close(actual, gradient, atol=TOLERANCE_ABSOLUTE_TESTS)


class TestDelta_E_ITP:
    """
    Define :func:`colour.difference.delta_e.delta_E_ITP` definition unit tests
    methods.
    """

    def test_delta_E_ITP(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_ITP` definition."""

        xp_assert_close(
            delta_E_ITP(
                # RGB: (110, 82, 69), Dark Skin
                xp_as_array([0.4885468072, -0.04739350675, 0.07475401302], xp=xp),
                xp_as_array([0.4899203231, -0.04567508203, 0.07361341775], xp=xp),
            ),
            1.426572247,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (110, 82, 69), 100% White
                xp_as_array([0.7538438727, 0, -6.25e-16], xp=xp),
                xp_as_array([0.7538912244, 0.001930922514, -0.0003599955951], xp=xp),
            ),
            0.7426668055,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (0, 0, 0), 100% Black
                xp_as_array([0.1596179061, 0, -1.21e-16], xp=xp),
                xp_as_array([0.1603575152, 0.02881444889, -0.009908665843], xp=xp),
            ),
            12.60096264,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (255, 0, 0), 100% Red
                xp_as_array([0.5965650331, -0.2083210482, 0.3699729716], xp=xp),
                xp_as_array([0.596263079, -0.1629742033, 0.3617767026], xp=xp),
            ),
            17.36012552,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (0, 255, 0), 100% Green
                xp_as_array([0.7055787513, -0.4063731514, -0.07278767382], xp=xp),
                xp_as_array([0.7046946082, -0.3771037586, -0.07141626753], xp=xp),
            ),
            10.60227327,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (255, 0, 0), 100% Blue
                xp_as_array([0.5180652611, 0.2932420978, -0.1873112695], xp=xp),
                xp_as_array([0.5167090868, 0.298191609, -0.1824609953], xp=xp),
            ),
            4.040270489,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (0, 255, 255), 100% Cyan
                xp_as_array([0.7223275939, -0.01290632441, -0.1139004748], xp=xp),
                xp_as_array([0.7215329274, -0.007863821961, -0.1106683944], xp=xp),
            ),
            3.00633812,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (255, 0, 255), 100% Magenta
                xp_as_array([0.6401125212, 0.280225698, 0.1665590804], xp=xp),
                xp_as_array([0.640473651, 0.2819981563, 0.1654050172], xp=xp),
            ),
            1.07944277,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (255, 255, 0), 100% Yellow
                xp_as_array([0.7413041405, -0.3638807621, 0.04959414794], xp=xp),
                xp_as_array([0.7412815181, -0.3299076141, 0.04545287368], xp=xp),
            ),
            12.5885645,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            xp.stack(
                list(
                    delta_E_ITP(
                        # RGB: (255, 255, 0), 100% Yellow
                        xp_as_array(
                            [0.7413041405, -0.3638807621, 0.04959414794], xp=xp
                        ),
                        xp_as_array(
                            [0.7412815181, -0.3299076141, 0.04545287368], xp=xp
                        ),
                        additional_data=True,
                    ).values
                )
            ),
            [
                12.58856451296948,
                -2.262240000006077e-05,
                0.016986573999999977,
                -0.004141274260000001,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_ITP(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_ITP` definition
        n-dimensional arrays support.
        """

        ICtCp_1 = xp_as_array([0.4885468072, -0.04739350675, 0.07475401302], xp=xp)
        ICtCp_2 = xp_as_array([0.4899203231, -0.04567508203, 0.07361341775], xp=xp)
        delta_E = delta_E_ITP(ICtCp_1, ICtCp_2)
        additional_data = delta_E_ITP(ICtCp_1, ICtCp_2, additional_data=True)

        ICtCp_1 = xp.tile(xp_as_array(ICtCp_1, xp=xp), (6, 1))
        ICtCp_2 = xp.tile(xp_as_array(ICtCp_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_ITP(ICtCp_1, ICtCp_2), delta_E, atol=TOLERANCE_ABSOLUTE_TESTS
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_ITP(ICtCp_1, ICtCp_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        ICtCp_1 = xp_reshape(xp_as_array(ICtCp_1, xp=xp), (2, 3, 3), xp=xp)
        ICtCp_2 = xp_reshape(xp_as_array(ICtCp_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_ITP(ICtCp_1, ICtCp_2), delta_E, atol=TOLERANCE_ABSOLUTE_TESTS
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_ITP(ICtCp_1, ICtCp_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_ITP(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_ITP` definition domain
        and range scale support.
        """

        ICtCp_1 = xp_as_array([0.4885468072, -0.04739350675, 0.07475401302], xp=xp)
        ICtCp_2 = xp_as_array([0.4899203231, -0.04567508203, 0.07361341775], xp=xp)
        delta_E = delta_E_ITP(ICtCp_1, ICtCp_2)
        additional_data = delta_E_ITP(ICtCp_1, ICtCp_2, additional_data=True)

        d_r = (("reference", 1), ("1", 1), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_ITP(ICtCp_1 * factor, ICtCp_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp_as_array(
                        delta_E_ITP(
                            ICtCp_1 * factor, ICtCp_2 * factor, additional_data=True
                        ).values,
                        xp=xp,
                    ),
                    xp_as_array(additional_data.values, xp=xp),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_ITP(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_ITP` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_ITP(cases, cases)
        delta_E_ITP(cases, cases, additional_data=True)

    def test_delta_E_ITP_gradients(self, xp: ModuleType, autodiff: Callable) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_ITP,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)


class TestDelta_E_HyAB:
    """
    Define :func:`colour.difference.delta_e.delta_E_HyAB` definition unit
    tests methods.
    """

    def test_delta_E_HyAB(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_HyAB` definition."""

        xp_assert_close(
            delta_E_HyAB(
                xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp),
            ),
            151.021548177635900,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_HyAB(
                xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                xp_as_array([28.52234779, 19.46628874, 472.06042624], xp=xp),
            ),
            338.862022462305200,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_HyAB(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            3.833423402021121,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        xp_assert_close(
            xp.stack(
                list(
                    delta_E_HyAB(
                        xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                        xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp),
                        additional_data=True,
                    ).values
                )
            ),
            [151.0215481776359, -13.206761730000004, 91.09023537, -103.41897497],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_HyAB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyAB` definition
        n-dimensional arrays support.
        """

        Lab_1 = (np.array([39.91531343, 51.16658481, 146.12933781]),)
        Lab_2 = (np.array([53.12207516, -39.92365056, 249.54831278]),)
        delta_E = delta_E_HyAB(Lab_1, Lab_2)
        additional_data = delta_E_HyAB(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_HyAB(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_HyAB(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_HyAB(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_HyAB(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_HyAB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyAB` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp)
        Lab_2 = xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp)
        delta_E = delta_E_HyAB(Lab_1, Lab_2)
        additional_data = delta_E_HyAB(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_HyAB(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_HyAB(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_HyAB(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyAB` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_HyAB(cases, cases)
        delta_E_HyAB(cases, cases, additional_data=True)

    def test_delta_E_HyAB_gradients(self, xp: ModuleType, autodiff: Callable) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_HyAB,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)


class TestDelta_E_HyCH:
    """
    Define :func:`colour.difference.delta_e.delta_E_HyCH` definition unit
    tests methods.
    """

    def test_delta_E_HyCH(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_HyCH` definition."""

        xp_assert_close(
            delta_E_HyCH(
                xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp),
            ),
            48.664279419760369,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_HyCH(
                xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                xp_as_array([28.52234779, 19.46628874, 472.06042624], xp=xp),
            ),
            39.260928157999118,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_HyCH(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            1.7806293290163562,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        xp_assert_close(
            xp.stack(
                list(
                    delta_E_HyCH(
                        xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                        xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp),
                        additional_data=True,
                    ).values
                )
            ),
            [
                48.66427941976037,
                12.796297245237563,
                9.62582118396321,
                34.5522171764165,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_HyCH(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyCH` definition
        n-dimensional arrays support.
        """

        Lab_1 = (np.array([39.91531343, 51.16658481, 146.12933781]),)
        Lab_2 = (np.array([53.12207516, -39.92365056, 249.54831278]),)
        delta_E = delta_E_HyCH(Lab_1, Lab_2)
        additional_data = delta_E_HyCH(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_HyCH(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_HyCH(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_HyCH(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_HyCH(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_HyCH(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyCH` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp)
        Lab_2 = xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp)
        delta_E = delta_E_HyCH(Lab_1, Lab_2)
        additional_data = delta_E_HyCH(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_HyCH(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_HyCH(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_HyCH(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyCH` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_HyCH(cases, cases)
        delta_E_HyCH(cases, cases, additional_data=True)

    def test_delta_E_HyCH_gradients(self, xp: ModuleType, autodiff: Callable) -> None:
        """Test gradient propagation to both colour inputs."""

        # Deep-copying intermediate tensors used to detach the graph.
        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_HyCH,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)
