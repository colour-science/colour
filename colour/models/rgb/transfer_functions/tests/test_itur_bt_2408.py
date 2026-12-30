"""
Define the unit tests for the :mod:`colour.models.rgb.transfer_functions.\
itur_bt_2408` module.
"""

from __future__ import annotations

import typing

import numpy as np
import pytest

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb.transfer_functions import (
    eetf_BT2408,
    eetf_inverse_BT2408,
    eotf_inverse_ST2084,
    eotf_ST2084,
)
from colour.utilities import (
    as_ndarray,
    domain_range_scale,
    ignore_numpy_errors,
    xp_as_array,
    xp_assert_close,
    xp_reshape,
)

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestEetf_BT2408",
    "TestEetf_inverse_BT2408",
]


class TestEetf_BT2408:
    """
    Define :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_BT2408` definition unit tests methods.
    """

    def test_eetf_BT2408(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_BT2408` definition.
        """

        # Reference values computed separately with 40 digits of precision.
        xp_assert_close(
            eetf_BT2408(xp_as_array([0.5, 0.75, 1.0], xp=xp)),
            [0.5, 0.71424270, 0.75182710],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            eetf_BT2408(xp_as_array([0.1, 0.7, 0.9], xp=xp), 0.005, 4000, 0.05, 600),
            [0.12075501, 0.66750514, 0.69638460],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_end_points_eetf_BT2408(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_BT2408` definition end points.
        """

        E_p = eotf_inverse_ST2084([0.005, 4000])

        np.testing.assert_allclose(
            eotf_ST2084(eetf_BT2408(E_p, 0.005, 4000, 0.005, 600)),
            [0.005, 600],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        np.testing.assert_allclose(
            eotf_ST2084(eetf_BT2408(E_p, 0.005, 4000, 0.05, 600))[0],
            0.05,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_outside_mastering_range_eetf_BT2408(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_BT2408` definition with a signal outside the mastering display range,
        which must not be clipped.
        """

        PQ_B, PQ_W = eotf_inverse_ST2084([0.005, 4000])
        E_4 = eetf_BT2408(
            [PQ_B - 0.01, PQ_B, PQ_W, PQ_W + 0.01], 0.005, 4000, 0.005, 600
        )

        np.testing.assert_allclose(E_4[0], PQ_B - 0.01, atol=TOLERANCE_ABSOLUTE_TESTS)
        assert E_4[3] > E_4[2]

    def test_no_compression_eetf_BT2408(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_BT2408` definition when the peak luminance of the target display is not
        lower than that of the mastering display.
        """

        E_p = eotf_inverse_ST2084([0, 0.1, 100, 1000])

        for L_max in (1000, 4000):
            np.testing.assert_allclose(
                eetf_BT2408(E_p, 0, 1000, 0, L_max),
                E_p,
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )

    def test_n_dimensional_eetf_BT2408(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_BT2408` definition n-dimensional arrays support.
        """

        E_p = 0.75
        E_4 = as_ndarray(eetf_BT2408(xp_as_array(E_p, xp=xp)))

        E_p = xp.tile(xp_as_array(E_p, xp=xp), (6,))
        E_4 = xp.tile(xp_as_array(E_4, xp=xp), (6,))
        xp_assert_close(eetf_BT2408(E_p), E_4, atol=TOLERANCE_ABSOLUTE_TESTS)

        E_p = xp_reshape(xp_as_array(E_p, xp=xp), (2, 3), xp=xp)
        E_4 = xp_reshape(xp_as_array(E_4, xp=xp), (2, 3), xp=xp)
        xp_assert_close(eetf_BT2408(E_p), E_4, atol=TOLERANCE_ABSOLUTE_TESTS)

        E_p = xp_reshape(xp_as_array(E_p, xp=xp), (2, 3, 1), xp=xp)
        E_4 = xp_reshape(xp_as_array(E_4, xp=xp), (2, 3, 1), xp=xp)
        xp_assert_close(eetf_BT2408(E_p), E_4, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_domain_range_scale_eetf_BT2408(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_BT2408` definition domain and range scale support.
        """

        E_p = 0.75
        E_4 = as_ndarray(eetf_BT2408(xp_as_array(E_p, xp=xp)))

        for scale in ("reference", "1", "100"):
            with domain_range_scale(scale):
                xp_assert_close(
                    eetf_BT2408(xp_as_array(E_p, xp=xp)),
                    E_4,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_eetf_BT2408(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_BT2408` definition nan support.
        """

        eetf_BT2408(np.array([-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]))


class TestEetf_inverse_BT2408:
    """
    Define :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_inverse_BT2408` definition unit tests methods.
    """

    def test_eetf_inverse_BT2408(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_inverse_BT2408` definition.
        """

        # Reference values computed separately with 40 digits of precision.
        xp_assert_close(
            eetf_inverse_BT2408(xp_as_array([0.5, 0.71424270], xp=xp)),
            [0.5, 0.75],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            eetf_inverse_BT2408(
                xp_as_array([0.12075501, 0.66750514], xp=xp), 0.005, 4000, 0.05, 600
            ),
            [0.1, 0.7],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    @pytest.mark.parametrize(
        "luminances",
        [
            (0, 10000, 0, 1000),
            (0, 10000, 0.05, 1000),
            (0.005, 4000, 0.05, 600),
            (0.005, 4000, 0.001, 600),
            # No compression.
            (0, 1000, 1, 4000),
            # Negative knee start.
            (0, 10000, 0.01, 5),
        ],
    )
    def test_round_trip_eetf_inverse_BT2408(
        self, luminances: tuple[float, float, float, float]
    ) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_inverse_BT2408` definition round trip, especially around the knee and
        near peak white.
        """

        PQ_B, PQ_W, PQ_max = eotf_inverse_ST2084(
            [luminances[0], luminances[1], luminances[3]]
        )
        KS = 1.5 * (PQ_max - PQ_B) / (PQ_W - PQ_B) - 0.5

        E_1 = np.concatenate(
            [
                np.linspace(0, 0.999, 1000),
                np.clip(KS + np.array([-1e-3, -1e-6, 0, 1e-6, 1e-3]), 0, 0.999),
            ]
        )
        E_p = E_1 * (PQ_W - PQ_B) + PQ_B
        np.testing.assert_allclose(
            eetf_inverse_BT2408(eetf_BT2408(E_p, *luminances), *luminances),
            E_p,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # The function is almost flat near peak white, rounding is amplified.
        E_p = (1 - np.array([1e-3, 1e-4, 1e-5, 1e-6, 0])) * (PQ_W - PQ_B) + PQ_B
        np.testing.assert_allclose(
            eetf_inverse_BT2408(eetf_BT2408(E_p, *luminances), *luminances),
            E_p,
            atol=2e-5,
        )

    def test_raise_exception_eetf_inverse_BT2408(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_inverse_BT2408` definition raised exception.
        """

        E_p = np.linspace(0, 1, 1000)

        assert np.all(np.diff(eetf_BT2408(E_p, L_min=5)) > 0)
        eetf_inverse_BT2408(0.5, L_min=5)

        assert np.any(np.diff(eetf_BT2408(E_p, L_min=10)) < 0)
        with pytest.raises(ValueError, match="not one-to-one"):
            eetf_inverse_BT2408(0.5, L_min=10)

    def test_n_dimensional_eetf_inverse_BT2408(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_inverse_BT2408` definition n-dimensional arrays support.
        """

        luminances = (0.005, 4000, 0.05, 600)

        E_4 = 0.65
        E_p = as_ndarray(eetf_inverse_BT2408(xp_as_array(E_4, xp=xp), *luminances))

        for shape in ((6,), (2, 3), (2, 3, 1)):
            xp_assert_close(
                eetf_inverse_BT2408(
                    xp_as_array(np.full(shape, E_4), xp=xp), *luminances
                ),
                np.full(shape, E_p),
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )

    def test_domain_range_scale_eetf_inverse_BT2408(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_inverse_BT2408` definition domain and range scale support.
        """

        E_4 = 0.65
        E_p = as_ndarray(eetf_inverse_BT2408(xp_as_array(E_4, xp=xp)))

        for scale in ("reference", "1", "100"):
            with domain_range_scale(scale):
                xp_assert_close(
                    eetf_inverse_BT2408(xp_as_array(E_4, xp=xp)),
                    E_p,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_eetf_inverse_BT2408(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.itur_bt_2408.\
eetf_inverse_BT2408` definition nan support.
        """

        cases = np.array([-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan])
        eetf_inverse_BT2408(cases)
        eetf_inverse_BT2408(cases, L_min=0.05)
