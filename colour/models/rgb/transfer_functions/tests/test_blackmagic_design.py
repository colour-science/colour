"""
Define the unit tests for the :mod:`colour.models.rgb.transfer_functions.\
blackmagic_design` module.
"""

from __future__ import annotations

import typing

import numpy as np

from colour import oetf, oetf_inverse
from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb.transfer_functions import (
    oetf_BlackmagicFilm,
    oetf_BlackmagicFilmGeneration5,
    oetf_inverse_BlackmagicFilm,
    oetf_inverse_BlackmagicFilmGeneration5,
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
    "TestOetf_BlackmagicFilm",
    "TestOetf_inverse_BlackmagicFilm",
    "TestOetf_BlackmagicFilmGeneration5",
    "TestOetf_inverse_BlackmagicFilmGeneration5",
]


class TestOetf_BlackmagicFilm:
    """Define :func:`oetf_BlackmagicFilm` definition unit tests methods."""

    def test_oetf_BlackmagicFilm(self, xp: ModuleType) -> None:
        """Test the fitted encodings against the legacy linearisation LUTs."""

        # Reference samples from both sides of the transition near black and
        # from the midtones and highlights.
        codes = xp_as_array(np.array([0, 205, 389, 396, 2048, 4095]) / 4095, xp=xp)
        data = {
            "Blackmagic Film Generation 1": (
                -0.0071215555,
                0.0029524933,
                0.0126890553,
                0.0131054510,
                0.3645945948,
                5.7661304310,
            ),
            "Blackmagic 4K Film": (
                -0.0101560429,
                0.0042105477,
                0.0180127148,
                0.0185802500,
                0.3057108633,
                2.0150830060,
            ),
            "Blackmagic 4.6K Film Generation 1": (
                -0.0128462102,
                -0.0040439536,
                0.0038566085,
                0.0041572199,
                0.3356569536,
                8.5552144109,
            ),
            "Blackmagic 4.6K Film Generation 3": (
                -0.0156415,
                -0.0049238,
                0.0046960,
                0.0050621,
                0.4086978,
                10.4167128,
            ),
            "Blackmagic Pocket 4K Film Generation 4": (
                -0.0168990,
                -0.0053196,
                0.0051067,
                0.0055051,
                0.3917015,
                7.9798188,
            ),
            "Blackmagic Pocket 6K Film Generation 4": (
                -0.0154639,
                -0.0048679,
                0.0046427,
                0.0050347,
                0.4134092,
                10.9692011,
            ),
        }

        for method, samples in data.items():
            linear = xp_as_array(samples, xp=xp)

            xp_assert_close(oetf_BlackmagicFilm(linear, method), codes, atol=0.1 / 1023)
            xp_assert_close(oetf(linear, method), codes, atol=0.1 / 1023)


class TestOetf_inverse_BlackmagicFilm:
    """Define :func:`oetf_inverse_BlackmagicFilm` definition unit tests methods."""

    def test_oetf_inverse_BlackmagicFilm(self, xp: ModuleType) -> None:
        """Test the distinct 4.6K Film interpretations and analytic inverses."""

        xp_assert_close(
            oetf_inverse(
                xp_as_array(0.4106563075, xp=xp), "Blackmagic 4.6K Film Generation 1"
            ),
            0.18,
            atol=1e-6,
        )
        xp_assert_close(
            oetf_inverse(
                xp_as_array(0.3835617142, xp=xp), "Blackmagic 4.6K Film Generation 3"
            ),
            0.18,
            atol=1e-6,
        )

        # Include values outside the nominal encoded range and cover scale 100.
        linear = xp_as_array([[-0.05, 0.0, 0.005], [0.18, 1.0, 12.0]], xp=xp) * 100
        with domain_range_scale("100"):
            for method in (
                "Blackmagic Film Generation 1",
                "Blackmagic 4K Film",
                "Blackmagic 4.6K Film Generation 1",
                "Blackmagic 4.6K Film Generation 3",
                "Blackmagic Pocket 4K Film Generation 4",
                "Blackmagic Pocket 6K Film Generation 4",
            ):
                encoded = oetf_BlackmagicFilm(linear, method)
                xp_assert_close(
                    oetf_inverse_BlackmagicFilm(encoded, method),
                    linear,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )


class TestOetf_BlackmagicFilmGeneration5:
    """
    Define :func:`colour.models.rgb.transfer_functions.blackmagic_design.\
oetf_BlackmagicFilmGeneration5` definition unit tests methods.
    """

    def test_oetf_BlackmagicFilmGeneration5(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_BlackmagicFilmGeneration5` definition.
        """

        xp_assert_close(
            oetf_BlackmagicFilmGeneration5(xp_as_array(0.0, xp=xp)),
            0.092465753424658,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oetf_BlackmagicFilmGeneration5(xp_as_array(0.18, xp=xp)),
            0.383561643835617,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oetf_BlackmagicFilmGeneration5(xp_as_array(1.0, xp=xp)),
            0.530489624957305,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oetf_BlackmagicFilmGeneration5(xp_as_array(100.0, xp=xp)),
            0.930339851899973,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oetf_BlackmagicFilmGeneration5(xp_as_array(222.86, xp=xp)),
            0.999999631713769,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_oetf_BlackmagicFilmGeneration5(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_BlackmagicFilmGeneration5` definition n-dimensional
        arrays support.
        """

        L = 0.18
        V = as_ndarray(oetf_BlackmagicFilmGeneration5(xp_as_array(L, xp=xp)))

        L = xp.tile(xp_as_array(L, xp=xp), (6,))
        V = xp.tile(xp_as_array(V, xp=xp), (6,))
        xp_assert_close(
            oetf_BlackmagicFilmGeneration5(L),
            V,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        L = xp_reshape(xp_as_array(L, xp=xp), (2, 3), xp=xp)
        V = xp_reshape(xp_as_array(V, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            oetf_BlackmagicFilmGeneration5(L),
            V,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        L = xp_reshape(xp_as_array(L, xp=xp), (2, 3, 1), xp=xp)
        V = xp_reshape(xp_as_array(V, xp=xp), (2, 3, 1), xp=xp)
        xp_assert_close(
            oetf_BlackmagicFilmGeneration5(L),
            V,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_oetf_BlackmagicFilmGeneration5(
        self, xp: ModuleType
    ) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_BlackmagicFilmGeneration5` definition domain and range
        scale support.
        """

        L = 0.18
        V = as_ndarray(oetf_BlackmagicFilmGeneration5(xp_as_array(L, xp=xp)))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    oetf_BlackmagicFilmGeneration5(xp_as_array(L * factor, xp=xp)),
                    V * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_oetf_BlackmagicFilmGeneration5(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_BlackmagicFilmGeneration5` definition nan support.
        """

        oetf_BlackmagicFilmGeneration5(
            np.array([-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan])
        )


class TestOetf_inverse_BlackmagicFilmGeneration5:
    """
    Define :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_inverse_BlackmagicFilmGeneration5` definition unit tests
    methods.
    """

    def test_oetf_inverse_BlackmagicFilmGeneration5(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_inverse_BlackmagicFilmGeneration5` definition.
        """

        xp_assert_close(
            oetf_inverse_BlackmagicFilmGeneration5(
                xp_as_array(0.092465753424658, xp=xp)
            ),
            0.0,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oetf_inverse_BlackmagicFilmGeneration5(
                xp_as_array(0.383561643835617, xp=xp)
            ),
            0.18,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oetf_inverse_BlackmagicFilmGeneration5(
                xp_as_array(0.530489624957305, xp=xp)
            ),
            1.0,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oetf_inverse_BlackmagicFilmGeneration5(
                xp_as_array(0.930339851899973, xp=xp)
            ),
            100.0,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            oetf_inverse_BlackmagicFilmGeneration5(
                xp_as_array(0.999999631713769, xp=xp)
            ),
            222.86,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_oetf_inverse_BlackmagicFilmGeneration5(
        self, xp: ModuleType
    ) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_inverse_BlackmagicFilmGeneration5` definition
        n-dimensional arrays support.
        """

        V = 0.383561643835617
        L = as_ndarray(oetf_inverse_BlackmagicFilmGeneration5(xp_as_array(V, xp=xp)))

        V = xp.tile(xp_as_array(V, xp=xp), (6,))
        L = xp.tile(xp_as_array(L, xp=xp), (6,))
        xp_assert_close(
            oetf_inverse_BlackmagicFilmGeneration5(V),
            L,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        V = xp_reshape(xp_as_array(V, xp=xp), (2, 3), xp=xp)
        L = xp_reshape(xp_as_array(L, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            oetf_inverse_BlackmagicFilmGeneration5(V),
            L,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        V = xp_reshape(xp_as_array(V, xp=xp), (2, 3, 1), xp=xp)
        L = xp_reshape(xp_as_array(L, xp=xp), (2, 3, 1), xp=xp)
        xp_assert_close(
            oetf_inverse_BlackmagicFilmGeneration5(V),
            L,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_oetf_inverse_BlackmagicFilmGeneration5(
        self, xp: ModuleType
    ) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_inverse_BlackmagicFilmGeneration5` definition domain and
        range scale support.
        """

        V = 0.383561643835617
        L = as_ndarray(oetf_inverse_BlackmagicFilmGeneration5(xp_as_array(V, xp=xp)))

        d_r = (("reference", 1), ("1", 1), ("100", 100))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    oetf_inverse_BlackmagicFilmGeneration5(
                        xp_as_array(V * factor, xp=xp)
                    ),
                    L * factor,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_oetf_inverse_BlackmagicFilmGeneration5(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.\
blackmagic_design.oetf_inverse_BlackmagicFilmGeneration5` definition nan
        support.
        """

        oetf_inverse_BlackmagicFilmGeneration5(
            np.array([-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan])
        )
