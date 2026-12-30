"""
Define the unit tests for the :mod:`colour.models.rgb.transfer_functions.\
itur_bt_2408` module.
"""

from __future__ import annotations

import typing

import numpy as np

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb.transfer_functions import (
    eetf_BT2408,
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
eetf_BT2408` definition end points and clipping.
        """

        E_p = eotf_inverse_ST2084([0, 0.005, 4000, 10000])

        np.testing.assert_allclose(
            eotf_ST2084(eetf_BT2408(E_p, 0.005, 4000, 0.005, 600)),
            [0.005, 0.005, 600, 600],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        np.testing.assert_allclose(
            eotf_ST2084(eetf_BT2408(E_p, 0.005, 4000, 0.05, 600))[:2],
            [0.05, 0.05],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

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
