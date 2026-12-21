"""Define the unit tests for the :mod:`colour.difference.cam02_ucs` module."""

from __future__ import annotations

import typing
from contextlib import nullcontext

if typing.TYPE_CHECKING:
    import pytest

    from colour.hints import ModuleType

from itertools import product

import numpy as np

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.difference import delta_E_CAM02LCD, delta_E_CAM02SCD, delta_E_CAM02UCS
from colour.difference.cam02_ucs import delta_E_Luo2006
from colour.models.cam02_ucs import COEFFICIENTS_UCS_LUO2006
from colour.utilities import (
    array_namespace,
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
    "TestDelta_E_Luo2006",
]


class TestDelta_E_Luo2006:
    """
    Define :func:`colour.difference.cam02_ucs.delta_E_Luo2006` definition unit
    tests methods.
    """

    def test_delta_E_Luo2006(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.cam02_ucs.delta_E_Luo2006` definition."""

        xp_assert_close(
            delta_E_Luo2006(
                xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp),
                xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp),
                COEFFICIENTS_UCS_LUO2006["CAM02-LCD"],
            ),
            14.055546437777583,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            xp.stack(
                list(
                    delta_E_Luo2006(
                        xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp),
                        xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp),
                        COEFFICIENTS_UCS_LUO2006["CAM02-LCD"],
                        additional_data=True,
                    ).values
                )
            ),
            [
                14.055546437777583,
                0.1309140259740277,
                3.8848968900000003,
                13.50736182,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_Luo2006(
                xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp),
                xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp),
                COEFFICIENTS_UCS_LUO2006["CAM02-LCD"],
            ),
            as_ndarray(
                delta_E_CAM02LCD(
                    xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp),
                    xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp),
                )
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_Luo2006(
                xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp),
                xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp),
                COEFFICIENTS_UCS_LUO2006["CAM02-SCD"],
            ),
            as_ndarray(
                delta_E_CAM02SCD(
                    xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp),
                    xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp),
                )
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_Luo2006(
                xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp),
                xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp),
                COEFFICIENTS_UCS_LUO2006["CAM02-UCS"],
            ),
            as_ndarray(
                delta_E_CAM02UCS(
                    xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp),
                    xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp),
                )
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_delta_E_CAM02LCD(
        self, xp: ModuleType, request: pytest.FixtureRequest
    ) -> None:
        """Test mixed-namespace operands and gradients through each input."""

        host_1 = np.array([[40.0, 10.0, 20.0], [50.0, 12.0, 22.0]])
        host_2 = np.array([[42.0, 11.0, 19.0], [51.0, 13.0, 23.0]])
        expected = delta_E_CAM02LCD(host_1, host_2)
        for index in (0, 1):
            native = xp_as_array((host_1, host_2)[index], xp=xp)
            arguments = [host_1, host_2]
            arguments[index] = native
            with xp.device("cpu") if xp.__name__ == "torch" else nullcontext():
                actual = delta_E_CAM02LCD(*arguments)
                assert array_namespace(actual) is array_namespace(native)
                assert getattr(actual, "device", None) == getattr(
                    native, "device", None
                )
                xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
                if xp.__name__ != "numpy":
                    autodiff = request.getfixturevalue("autodiff")
                    autodiff(
                        lambda value, index=index: delta_E_CAM02LCD(
                            value if index == 0 else host_1,
                            value if index == 1 else host_2,
                        ),
                        native,
                    )

    def test_delta_E_CAM02SCD(
        self, xp: ModuleType, request: pytest.FixtureRequest
    ) -> None:
        """Test mixed-namespace operands and gradients through each input."""

        host_1 = np.array([[40.0, 10.0, 20.0], [50.0, 12.0, 22.0]])
        host_2 = np.array([[42.0, 11.0, 19.0], [51.0, 13.0, 23.0]])
        expected = delta_E_CAM02SCD(host_1, host_2)
        for index in (0, 1):
            native = xp_as_array((host_1, host_2)[index], xp=xp)
            arguments = [host_1, host_2]
            arguments[index] = native
            with xp.device("cpu") if xp.__name__ == "torch" else nullcontext():
                actual = delta_E_CAM02SCD(*arguments)
                assert array_namespace(actual) is array_namespace(native)
                assert getattr(actual, "device", None) == getattr(
                    native, "device", None
                )
                xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
                if xp.__name__ != "numpy":
                    autodiff = request.getfixturevalue("autodiff")
                    autodiff(
                        lambda value, index=index: delta_E_CAM02SCD(
                            value if index == 0 else host_1,
                            value if index == 1 else host_2,
                        ),
                        native,
                    )

    def test_delta_E_CAM02UCS(
        self, xp: ModuleType, request: pytest.FixtureRequest
    ) -> None:
        """Test mixed-namespace operands and gradients through each input."""

        host_1 = np.array([[40.0, 10.0, 20.0], [50.0, 12.0, 22.0]])
        host_2 = np.array([[42.0, 11.0, 19.0], [51.0, 13.0, 23.0]])
        expected = delta_E_CAM02UCS(host_1, host_2)
        for index in (0, 1):
            native = xp_as_array((host_1, host_2)[index], xp=xp)
            arguments = [host_1, host_2]
            arguments[index] = native
            with xp.device("cpu") if xp.__name__ == "torch" else nullcontext():
                actual = delta_E_CAM02UCS(*arguments)
                assert array_namespace(actual) is array_namespace(native)
                assert getattr(actual, "device", None) == getattr(
                    native, "device", None
                )
                xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
                if xp.__name__ != "numpy":
                    autodiff = request.getfixturevalue("autodiff")
                    autodiff(
                        lambda value, index=index: delta_E_CAM02UCS(
                            value if index == 0 else host_1,
                            value if index == 1 else host_2,
                        ),
                        native,
                    )

    def test_n_dimensional_delta_E_Luo2006(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.cam02_ucs.delta_E_Luo2006` definition
        n-dimensional arrays support.
        """

        Jpapbp_1 = xp_as_array([54.90433134, -0.08450395, -0.06854831], xp=xp)
        Jpapbp_2 = xp_as_array([54.80352754, -3.96940084, -13.57591013], xp=xp)
        delta_E_p = delta_E_Luo2006(
            Jpapbp_1, Jpapbp_2, COEFFICIENTS_UCS_LUO2006["CAM02-LCD"]
        )
        additional_data = delta_E_Luo2006(
            Jpapbp_1,
            Jpapbp_2,
            COEFFICIENTS_UCS_LUO2006["CAM02-LCD"],
            additional_data=True,
        )

        Jpapbp_1 = xp.tile(xp_as_array(Jpapbp_1, xp=xp), (6, 1))
        Jpapbp_2 = xp.tile(xp_as_array(Jpapbp_2, xp=xp), (6, 1))
        delta_E_p = xp.tile(xp_as_array(delta_E_p, xp=xp), (6,))
        xp_assert_close(
            delta_E_Luo2006(Jpapbp_1, Jpapbp_2, COEFFICIENTS_UCS_LUO2006["CAM02-LCD"]),
            delta_E_p,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp.stack(
                list(
                    delta_E_Luo2006(
                        Jpapbp_1,
                        Jpapbp_2,
                        COEFFICIENTS_UCS_LUO2006["CAM02-LCD"],
                        additional_data=True,
                    ).values
                )
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Jpapbp_1 = xp_reshape(xp_as_array(Jpapbp_1, xp=xp), (2, 3, 3), xp=xp)
        Jpapbp_2 = xp_reshape(xp_as_array(Jpapbp_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E_p = xp_reshape(xp_as_array(delta_E_p, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_Luo2006(Jpapbp_1, Jpapbp_2, COEFFICIENTS_UCS_LUO2006["CAM02-LCD"]),
            delta_E_p,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp.stack(
                list(
                    delta_E_Luo2006(
                        Jpapbp_1,
                        Jpapbp_2,
                        COEFFICIENTS_UCS_LUO2006["CAM02-LCD"],
                        additional_data=True,
                    ).values
                )
            ),
            xp.stack(
                [
                    xp.full((2, 3), float(as_ndarray(val)))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_Luo2006(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.cam02_ucs.delta_E_Luo2006` definition
        domain and range scale support.
        """

        Jpapbp_1 = xp_as_array([50, 10, 20], xp=xp)
        Jpapbp_2 = xp_as_array([60, 20, 25], xp=xp)
        delta_E = delta_E_CAM02UCS(Jpapbp_1, Jpapbp_2)
        additional_data = delta_E_CAM02UCS(Jpapbp_1, Jpapbp_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CAM02UCS(Jpapbp_1 * factor, Jpapbp_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_CAM02UCS(
                                Jpapbp_1 * factor,
                                Jpapbp_2 * factor,
                                additional_data=True,
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_Luo2006(self) -> None:
        """
        Test :func:`colour.difference.cam02_ucs.delta_E_Luo2006`
        definition nan support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_Luo2006(cases, cases, COEFFICIENTS_UCS_LUO2006["CAM02-LCD"])
        delta_E_Luo2006(
            cases,
            cases,
            COEFFICIENTS_UCS_LUO2006["CAM02-LCD"],
            additional_data=True,
        )
