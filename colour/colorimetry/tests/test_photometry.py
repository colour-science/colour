"""Define the unit tests for the :mod:`colour.colorimetry.photometry` module."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import Callable, ModuleType

import numpy as np

from colour.colorimetry import (
    SDS_ILLUMINANTS,
    SDS_LIGHT_SOURCES,
    SpectralDistribution,
    luminous_efficacy,
    luminous_efficiency,
    luminous_flux,
    sd_ones,
    sd_zeros,
)
from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.utilities import xp_assert_close

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestLuminousFlux",
    "TestLuminousEfficiency",
    "TestLuminousEfficacy",
]


class TestLuminousFlux:
    """
    Define :func:`colour.colorimetry.photometry.luminous_flux` definition unit
    tests methods.
    """

    def test_luminous_flux(self) -> None:
        """Test :func:`colour.colorimetry.photometry.luminous_flux` definition."""

        xp_assert_close(
            float(luminous_flux(SDS_ILLUMINANTS["FL2"].copy().normalise())),
            28588.73612977,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            float(luminous_flux(SDS_LIGHT_SOURCES["Neodimium Incandescent"])),
            23807.65552737,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            float(luminous_flux(SDS_LIGHT_SOURCES["F32T8/TL841 (Triphosphor)"])),
            13090.06759053,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_luminous_flux_non_uniform(self) -> None:
        """Test interpolation and zero extrapolation at measured wavelengths."""

        wavelengths = np.array([400, 475, 500, 550, 675, 700, 800])
        sd = SpectralDistribution(np.ones(wavelengths.size), wavelengths)
        lef = SpectralDistribution(
            [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], np.arange(450, 701, 50)
        )
        extrapolator_kwargs = lef.extrapolator_kwargs.copy()

        expected = np.trapezoid([0, 0.25, 0.3, 0.4, 0.65, 0.7, 0], x=wavelengths)
        xp_assert_close(
            luminous_flux(sd, lef, K_m=1), expected, atol=TOLERANCE_ABSOLUTE_TESTS
        )
        assert lef.extrapolator_kwargs == extrapolator_kwargs

    def test_luminous_flux_gradients(self, xp: ModuleType, autodiff: Callable) -> None:
        """Test that a finite gradient reaches the spectral values."""

        wavelengths = np.arange(360.0, 831.0, 1.0)

        # ``sd.wavelengths`` remains a NumPy axis while ``sd.values`` is a
        # backend tensor, the exact mixed-namespace case.
        _result, (gradient,), _inputs = autodiff(
            lambda values: luminous_flux(SpectralDistribution(values, wavelengths)),
            np.linspace(0.1, 1.0, wavelengths.size),
        )

        assert xp.isfinite(gradient).all()
        assert xp.any(gradient != 0)

        result, (gradient,), inputs = autodiff(
            lambda values: luminous_flux(
                sd_ones(SpectralDistribution(values, wavelengths).shape),
                SpectralDistribution(values, wavelengths),
            ),
            np.linspace(0.1, 1.0, wavelengths.size),
        )
        assert xp.isfinite(gradient).all()
        assert xp.any(gradient != 0)
        assert getattr(result, "device", None) == getattr(inputs[0], "device", None)


class TestLuminousEfficiency:
    """
    Define :func:`colour.colorimetry.photometry.luminous_efficiency`
    definition unit tests methods.
    """

    def test_luminous_efficiency(self) -> None:
        """
        Test :func:`colour.colorimetry.photometry.luminous_efficiency`
        definition.
        """

        xp_assert_close(
            float(luminous_efficiency(SDS_ILLUMINANTS["FL2"].copy().normalise())),
            0.49317624,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            float(luminous_efficiency(SDS_LIGHT_SOURCES["Neodimium Incandescent"])),
            0.19943936,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            float(luminous_efficiency(SDS_LIGHT_SOURCES["F32T8/TL841 (Triphosphor)"])),
            0.51080919,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_luminous_efficiency_non_uniform(self) -> None:
        """Test photopic weighting on a non-uniform wavelength grid."""

        wavelengths = np.array([450, 470, 490, 500, 530, 560, 620])
        sd = SpectralDistribution([1, 2, 1, 1, 5, 2, 4], wavelengths)
        weights = np.array([0.038, 0.09098, 0.20802, 0.323, 0.862, 0.995, 0.381])
        expected = np.trapezoid(sd.values * weights, x=wavelengths) / np.trapezoid(
            sd.values, x=wavelengths
        )
        xp_assert_close(
            luminous_efficiency(sd), expected, atol=TOLERANCE_ABSOLUTE_TESTS
        )
        xp_assert_close(
            luminous_efficacy(sd), 683 * expected, atol=TOLERANCE_ABSOLUTE_TESTS
        )

    def test_luminous_efficiency_gradients(
        self, xp: ModuleType, autodiff: Callable
    ) -> None:
        """Test that a finite gradient reaches the spectral values."""

        wavelengths = np.arange(360.0, 831.0, 1.0)

        # ``sd.wavelengths`` remains a NumPy axis while ``sd.values`` is a
        # backend tensor, the exact mixed-namespace case.
        _result, (gradient,), _inputs = autodiff(
            lambda values: luminous_efficiency(
                SpectralDistribution(values, wavelengths)
            ),
            np.linspace(0.1, 1.0, wavelengths.size),
        )

        assert xp.isfinite(gradient).all()
        assert xp.any(gradient != 0)

        result, (gradient,), inputs = autodiff(
            lambda values: luminous_efficiency(
                sd_ones(SpectralDistribution(values, wavelengths).shape),
                SpectralDistribution(values, wavelengths),
            ),
            np.linspace(0.1, 1.0, wavelengths.size),
        )
        assert xp.isfinite(gradient).all()
        assert xp.any(gradient != 0)
        assert getattr(result, "device", None) == getattr(inputs[0], "device", None)


class TestLuminousEfficacy:
    """
    Define :func:`colour.colorimetry.photometry.luminous_efficacy`
    definition unit tests methods.
    """

    def test_luminous_efficacy(self) -> None:
        """
        Test :func:`colour.colorimetry.photometry.luminous_efficacy`
        definition.
        """

        xp_assert_close(
            float(luminous_efficacy(SDS_ILLUMINANTS["FL2"].copy().normalise())),
            336.83937176,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            float(luminous_efficacy(SDS_LIGHT_SOURCES["Neodimium Incandescent"])),
            136.21708032,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            float(luminous_efficacy(SDS_LIGHT_SOURCES["F32T8/TL841 (Triphosphor)"])),
            348.88267549,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        sd = sd_zeros()
        sd[555] = 1
        xp_assert_close(
            float(luminous_efficacy(sd)), 683.00000000, atol=TOLERANCE_ABSOLUTE_TESTS
        )

    def test_luminous_efficacy_gradients(
        self, xp: ModuleType, autodiff: Callable
    ) -> None:
        """Test that a finite gradient reaches the spectral values."""

        wavelengths = np.arange(360.0, 831.0, 1.0)

        # ``sd.wavelengths`` remains a NumPy axis while ``sd.values`` is a
        # backend tensor, the exact mixed-namespace case.
        _result, (gradient,), _inputs = autodiff(
            lambda values: luminous_efficacy(SpectralDistribution(values, wavelengths)),
            np.linspace(0.1, 1.0, wavelengths.size),
        )

        assert xp.isfinite(gradient).all()
        assert xp.any(gradient != 0)

        result, (gradient,), inputs = autodiff(
            lambda values: luminous_efficacy(
                sd_ones(SpectralDistribution(values, wavelengths).shape),
                SpectralDistribution(values, wavelengths),
            ),
            np.linspace(0.1, 1.0, wavelengths.size),
        )
        assert xp.isfinite(gradient).all()
        assert xp.any(gradient != 0)
        assert getattr(result, "device", None) == getattr(inputs[0], "device", None)
