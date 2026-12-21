"""Define the unit tests for the :mod:`colour.colorimetry.illuminants` module."""

from __future__ import annotations

import typing
from contextlib import nullcontext

import numpy as np

from colour.algebra import LinearInterpolator
from colour.colorimetry import (
    SDS_BASIS_FUNCTIONS_CIE_ILLUMINANT_D_SERIES,
    SDS_ILLUMINANTS,
    CIE_illuminant_D_series,
    MultiSpectralDistributions,
    SpectralDistribution,
    SpectralShape,
    daylight_locus_function,
    msds_CIE_illuminant_D_series,
    reshape_sd,
    sd_CIE_illuminant_D_series,
    sd_CIE_standard_illuminant_A,
)
from colour.constants import TOLERANCE_ABSOLUTE_TESTS

if typing.TYPE_CHECKING:
    import pytest

    from colour.hints import ModuleType, NDArrayFloat

from colour.temperature import CCT_to_xy_CIE_D
from colour.utilities import (
    array_namespace,
    as_ndarray,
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
    "DATA_A",
    "TestSdCIEStandardIlluminantA",
    "TestSdCIEIlluminantDSeries",
    "TestMsdsCIEIlluminantDSeries",
    "TestDaylightLocusFunction",
]

DATA_A: NDArrayFloat = np.array(
    [
        6.14461778,
        6.94719899,
        7.82134941,
        8.76980228,
        9.79509961,
        10.89957616,
        12.08534536,
        13.35428726,
        14.70803845,
        16.14798414,
        17.67525215,
        19.29070890,
        20.99495729,
        22.78833636,
        24.67092269,
        26.64253337,
        28.70273044,
        30.85082676,
        33.08589297,
        35.40676571,
        37.81205669,
        40.30016269,
        42.86927625,
        45.51739693,
        48.24234315,
        51.04176432,
        53.91315329,
        56.85385894,
        59.86109896,
        62.93197247,
        66.06347275,
        69.25249966,
        72.49587199,
        75.79033948,
        79.13259455,
        82.51928367,
        85.94701837,
        89.41238582,
        92.91195891,
        96.44230599,
        100.00000000,
        103.58162718,
        107.18379528,
        110.80314124,
        114.43633837,
        118.08010305,
        121.73120094,
        125.38645263,
        129.04273891,
        132.69700551,
        136.34626740,
        139.98761262,
        143.61820577,
        147.23529096,
        150.83619449,
        154.41832708,
        157.97918574,
        161.51635535,
        165.02750987,
        168.51041325,
        171.96292009,
        175.38297597,
        178.76861756,
        182.11797252,
        185.42925911,
        188.70078570,
        191.93094995,
        195.11823798,
        198.26122323,
        201.35856531,
        204.40900861,
        207.41138086,
        210.36459156,
        213.26763031,
        216.11956508,
        218.91954039,
        221.66677545,
        224.36056217,
        227.00026327,
        229.58531022,
        232.11520118,
        234.58949900,
        237.00782911,
        239.36987744,
        241.67538835,
        243.92416253,
        246.11605493,
        248.25097273,
        250.32887325,
        252.34976196,
        254.31369047,
        256.22075454,
        258.07109218,
        259.86488167,
        261.60233977,
    ]
)


class TestSdCIEStandardIlluminantA:
    """
    Define :func:`colour.colorimetry.illuminants.\
sd_CIE_standard_illuminant_A` definition unit tests methods.
    """

    def test_sd_CIE_standard_illuminant_A(self) -> None:
        """
        Test :func:`colour.colorimetry.illuminants.\
sd_CIE_standard_illuminant_A` definition.
        """

        xp_assert_close(
            sd_CIE_standard_illuminant_A(SpectralShape(360, 830, 5)).values,
            DATA_A,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )


class TestCIEIlluminantDSeries:
    """
    Define :func:`colour.colorimetry.illuminants.CIE_illuminant_D_series`
    definition unit tests methods.
    """

    def test_CIE_illuminant_D_series(self) -> None:
        """
        Test :func:`colour.colorimetry.illuminants.CIE_illuminant_D_series`
        definition.
        """

        CCTs = np.array([5000.0, 6500.0, 7500.0]) * 1.4388 / 1.4380
        xy_batch = CCT_to_xy_CIE_D(CCTs)

        xp_assert_close(
            CIE_illuminant_D_series(xy_batch),
            msds_CIE_illuminant_D_series(xy_batch).values,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        for shape in (SpectralShape(380, 780, 5), SpectralShape(280, 850, 10)):
            xp_assert_close(
                CIE_illuminant_D_series(xy_batch, shape=shape),
                msds_CIE_illuminant_D_series(xy_batch, shape=shape).values,
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )

        shape = SpectralShape(400, 700, 1)
        natural = CIE_illuminant_D_series(xy_batch)
        wavelengths = SDS_BASIS_FUNCTIONS_CIE_ILLUMINANT_D_SERIES["S0"].wavelengths
        expected = np.stack(
            [np.interp(shape.wavelengths, wavelengths, column) for column in natural.T],
            axis=-1,
        )
        xp_assert_close(
            CIE_illuminant_D_series(xy_batch, shape=shape),
            expected,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )


class TestSdCIEIlluminantDSeries:
    """
    Define :func:`colour.colorimetry.illuminants.sd_CIE_illuminant_D_series`
    definition unit tests methods.
    """

    def test_sd_CIE_illuminant_D_series(
        self, xp: ModuleType, request: pytest.FixtureRequest
    ) -> None:
        """
        Test :func:`colour.colorimetry.illuminants.\
sd_CIE_illuminant_D_series` definition.
        """

        for name, CCT, tolerance in (
            ("D50", 5000, 0.001),
            ("D55", 5500, 0.001),
            ("D65", 6500, 0.001),
            ("D75", 7500, 0.001),
        ):
            CCT *= 1.4388 / 1.4380  # noqa: PLW2901
            xy = CCT_to_xy_CIE_D(CCT)
            sd_r = SDS_ILLUMINANTS[name]
            sd_t = sd_CIE_illuminant_D_series(xy)
            assert isinstance(sd_t, SpectralDistribution)

            xp_assert_close(
                sd_r.values,
                sd_t[sd_r.wavelengths],
                atol=tolerance,
            )

        xy = xp_as_array([0.3127, 0.3290], xp=xp)
        for shape in (
            SpectralShape(400, 700, 1),
            SpectralShape(400, 700, 5),
            SpectralShape(280, 850, 1),
        ):
            basis = [
                reshape_sd(
                    SDS_BASIS_FUNCTIONS_CIE_ILLUMINANT_D_SERIES[name], shape
                ).values
                for name in ("S0", "S1", "S2")
            ]
            expected = basis[0] - 0.290 * basis[1] - 0.667 * basis[2]
            with xp.device("cpu") if xp.__name__ == "torch" else nullcontext():
                sd = sd_CIE_illuminant_D_series(xy, shape=shape)
            xp_assert_close(sd.values, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
            if shape == SpectralShape(400, 700, 1):
                xp_assert_close(
                    sd.values[28], 87.10776608, atol=TOLERANCE_ABSOLUTE_TESTS
                )
            assert array_namespace(sd.values) is array_namespace(xy)
            assert getattr(sd.values, "device", None) == getattr(xy, "device", None)
            assert sd.shape == shape
            assert sd.interpolator is LinearInterpolator

        if xp.__name__ != "numpy":
            autodiff = request.getfixturevalue("autodiff")
            shape = SpectralShape(400, 700, 1)

            def illuminant_values(xy: NDArrayFloat) -> NDArrayFloat:
                """Evaluate smooth chromaticity dependence with a CPU default."""

                with xp.device("cpu") if xp.__name__ == "torch" else nullcontext():
                    return sd_CIE_illuminant_D_series(
                        xy, M1_M2_rounding=False, shape=shape
                    ).values

            autodiff(illuminant_values, [0.3127, 0.3290])


class TestMsdsCIEIlluminantDSeries:
    """
    Define :func:`colour.colorimetry.illuminants.\
msds_CIE_illuminant_D_series` definition unit tests methods.
    """

    def test_msds_CIE_illuminant_D_series(
        self, xp: ModuleType, request: pytest.FixtureRequest
    ) -> None:
        """
        Test :func:`colour.colorimetry.illuminants.\
msds_CIE_illuminant_D_series` definition.
        """

        CCTs = np.array([5000.0, 6500.0, 7500.0]) * 1.4388 / 1.4380
        xy_batch = CCT_to_xy_CIE_D(CCTs)
        msds = msds_CIE_illuminant_D_series(xy_batch)
        assert isinstance(msds, MultiSpectralDistributions)
        assert msds.values.shape[1] == xy_batch.shape[0]
        for i in range(xy_batch.shape[0]):
            xp_assert_close(
                msds.values[:, i],
                sd_CIE_illuminant_D_series(xy_batch[i]).values,
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )

        native = xp_as_array(xy_batch, xp=xp)
        shape = SpectralShape(400, 700, 10)
        with xp.device("cpu") if xp.__name__ == "torch" else nullcontext():
            result = msds_CIE_illuminant_D_series(native, shape=shape)
        assert result.labels == msds.labels
        assert array_namespace(result.values) is array_namespace(native)
        assert getattr(result.values, "device", None) == getattr(native, "device", None)
        xp_assert_close(
            result.values,
            CIE_illuminant_D_series(xy_batch, shape=shape),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        if xp.__name__ != "numpy":
            autodiff = request.getfixturevalue("autodiff")
            autodiff(
                lambda values: (
                    msds_CIE_illuminant_D_series(
                        values, M1_M2_rounding=False, shape=shape
                    ).values
                ),
                xy_batch,
            )


class TestDaylightLocusFunction:
    """
    Define :func:`colour.colorimetry.illuminants.daylight_locus_function`
    definition unit tests methods.
    """

    def test_daylight_locus_function(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.colorimetry.illuminants.daylight_locus_function`
        definition.
        """

        xp_assert_close(
            daylight_locus_function(xp_as_array(0.31270, xp=xp)),
            0.329105129999999,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            daylight_locus_function(xp_as_array(0.34570, xp=xp)),
            0.358633529999999,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            daylight_locus_function(xp_as_array(0.44758, xp=xp)),
            0.408571030799999,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_daylight_locus_function(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.colorimetry.illuminants.daylight_locus_function`
        definition n-dimensional support.
        """

        x_D = xp_as_array([0.31270], xp=xp)
        y_D = as_ndarray(daylight_locus_function(x_D))

        x_D = xp.tile(xp_as_array(x_D, xp=xp), (6, 1))
        y_D = xp.tile(xp_as_array(y_D, xp=xp), (6, 1))
        xp_assert_close(
            daylight_locus_function(x_D), y_D, atol=TOLERANCE_ABSOLUTE_TESTS
        )

        x_D = xp_reshape(xp_as_array(x_D, xp=xp), (2, 3, 1), xp=xp)
        y_D = xp_reshape(xp_as_array(y_D, xp=xp), (2, 3, 1), xp=xp)
        xp_assert_close(
            daylight_locus_function(x_D), y_D, atol=TOLERANCE_ABSOLUTE_TESTS
        )

    @ignore_numpy_errors
    def test_nan_daylight_locus_function(self) -> None:
        """
        Test :func:`colour.colorimetry.illuminants.daylight_locus_function`
        definition nan support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        daylight_locus_function(cases)
