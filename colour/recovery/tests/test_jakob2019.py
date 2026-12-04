"""Define the unit tests for the :mod:`colour.recovery.jakob2019` module."""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import typing

import numpy as np
import pytest

from colour.characterisation import SDS_COLOURCHECKERS
from colour.colorimetry import (
    SpectralShape,
    handle_spectral_arguments,
    reshape_msds,
    reshape_sd,
    sd_to_XYZ,
)
from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.difference import JND_CIE1976, delta_E_CIE1976

if typing.TYPE_CHECKING:
    from colour.hints import Type, ModuleType

from colour.models import RGB_COLOURSPACE_sRGB, RGB_to_XYZ, XYZ_to_Lab, XYZ_to_xy
from colour.recovery import XYZ_to_sd
from colour.recovery.jakob2019 import (
    SPECTRAL_SHAPE_JAKOB2019,
    LUT3D_Jakob2019,
    XYZ_to_sd_Jakob2019,
    dimensionalise_coefficients,
    error_function,
    sd_Jakob2019,
)
from colour.utilities import (
    ColourUsageWarning,
    as_ndarray,
    domain_range_scale,
    full,
    is_numpy_namespace,
    ones,
    xp_as_array,
    xp_assert_close,
    zeros,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestErrorFunction",
    "TestXYZ_to_sd_Jakob2019",
    "TestLUT3D_Jakob2019",
]


class TestErrorFunction:
    """
    Define :func:`colour.recovery.jakob2019.error_function` definition unit
    tests methods.
    """

    def setup_method(self) -> None:
        """Initialise the common tests attributes."""

        self._shape = SPECTRAL_SHAPE_JAKOB2019
        self._cmfs, self._sd_D65 = handle_spectral_arguments(shape_default=self._shape)
        self._XYZ_D65 = sd_to_XYZ(self._sd_D65)
        self._xy_D65 = XYZ_to_xy(self._XYZ_D65)

        self._Lab_e = np.array([72, -20, 61])

    def test_intermediates(self, xp: ModuleType) -> None:
        """
        Test intermediate results of
        :func:`colour.recovery.jakob2019.error_function` with
        :func:`colour.sd_to_XYZ`, :func:`colour.XYZ_to_Lab` and checks if the
        error is computed correctly by comparing it with
        :func:`colour.difference.delta_E_CIE1976`.
        """

        # Quoted names refer to colours from ColorChecker N Ohta (using D65).
        coefficient_list = [
            np.array([0, 0, 0]),  # 50% gray
            np.array([0, 0, -1e9]),  # Pure black
            np.array([0, 0, +1e9]),  # Pure white
            np.array([1e9, -1e9, 2.1e8]),  # A pathological example
            np.array([2.2667394, -7.6313081, 1.03185]),  # 'blue'
            np.array([-31.377077, 26.810094, -6.1139927]),  # 'green'
            np.array([25.064246, -16.072039, 0.10431365]),  # 'red'
            np.array([-19.325667, 22.242319, -5.8144924]),  # 'yellow'
            np.array([21.909902, -17.227963, 2.142351]),  # 'magenta'
            np.array([-15.864009, 8.6735071, -1.4012552]),  # 'cyan'
        ]

        for coefficients in coefficient_list:
            error, _derror, R, XYZ, Lab = error_function(
                coefficients,
                self._Lab_e,
                self._cmfs,
                self._sd_D65,
                additional_data=True,
            )

            sd = sd_Jakob2019(
                dimensionalise_coefficients(coefficients, self._shape),
                self._shape,
            )

            sd_XYZ = sd_to_XYZ(sd, self._cmfs, self._sd_D65) / 100
            sd_Lab = as_ndarray(XYZ_to_Lab(XYZ, self._xy_D65))
            error_reference = delta_E_CIE1976(self._Lab_e, Lab)

            xp_assert_close(sd.values, R, atol=TOLERANCE_ABSOLUTE_TESTS)
            xp_assert_close(XYZ, sd_XYZ, atol=TOLERANCE_ABSOLUTE_TESTS)

            assert abs(error_reference - error) < JND_CIE1976 / 100
            assert delta_E_CIE1976(Lab, sd_Lab) < JND_CIE1976 / 100

        coefficients = np.array([0.1, 0.2, 0.3])
        target = np.array([50.0, 0.0, 0.0])
        expected = error_function(coefficients, target, self._cmfs, self._sd_D65)
        for i in range(2):
            host = [coefficients, target]
            native = xp_as_array(host[i], xp=xp)
            host[i] = native
            with (
                contextlib.nullcontext() if xp.__name__ != "torch" else xp.device("cpu")
            ):
                result = error_function(host[0], host[1], self._cmfs, self._sd_D65)
            for actual, reference in zip(result, expected, strict=True):
                xp_assert_close(actual, reference, atol=TOLERANCE_ABSOLUTE_TESTS)
                assert getattr(actual, "device", None) == getattr(
                    native, "device", None
                )

    def test_derivatives(self) -> None:
        """
        Test the gradients computed using closed-form expressions of the
        derivatives with finite difference approximations.
        """

        samples = np.linspace(-10, 10, 1000)
        ds = samples[1] - samples[0]

        # Vary one coefficient at a time, keeping the others fixed to 1.
        for coefficient_i in range(3):
            errors = np.empty_like(samples)
            derrors = np.empty_like(samples)

            for i, sample in enumerate(samples):
                coefficients = ones(3)
                coefficients[coefficient_i] = sample

                error, derror = error_function(  # pyright: ignore
                    coefficients, self._Lab_e, self._cmfs, self._sd_D65
                )

                errors[i] = error
                derrors[i] = derror[coefficient_i]

            staggered_derrors = (derrors[:-1] + derrors[1:]) / 2
            approximate_derrors = np.diff(errors) / ds

            # The approximated derivatives aren't too accurate, so tolerances
            # have to be rather loose.
            xp_assert_close(
                staggered_derrors,
                approximate_derrors,
                atol=max(TOLERANCE_ABSOLUTE_TESTS, 0.005),
            )


class TestXYZ_to_sd_Jakob2019:
    """
    Define :func:`colour.recovery.jakob2019.XYZ_to_sd_Jakob2019` definition
    unit tests methods.
    """

    def setup_method(self) -> None:
        """Initialise the common tests attributes."""

        self._shape = SPECTRAL_SHAPE_JAKOB2019
        self._cmfs, self._sd_D65 = handle_spectral_arguments(shape_default=self._shape)

    def test_XYZ_to_sd_Jakob2019(self) -> None:
        """Test :func:`colour.recovery.jakob2019.XYZ_to_sd_Jakob2019` definition."""

        # Tests the round-trip with values of a colour checker.
        for name, sd in SDS_COLOURCHECKERS["ColorChecker N Ohta"].items():
            XYZ = sd_to_XYZ(sd, self._cmfs, self._sd_D65) / 100

            _recovered_sd, error = XYZ_to_sd_Jakob2019(
                XYZ, self._cmfs, self._sd_D65, additional_data=True
            )

            if error > JND_CIE1976 / 100:  # pragma: no cover
                pytest.fail(f"Delta E for '{name}' is {error}!")

    @pytest.mark.mps_tolerance_absolute(1e-2)
    def test_domain_range_scale_XYZ_to_sd_Jakob2019(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.recovery.jakob2019.XYZ_to_sd_Jakob2019` definition
        domain and range scale support.
        """

        XYZ_i = xp_as_array([0.20654008, 0.12197225, 0.05136952], xp=xp)
        XYZ_o = sd_to_XYZ(
            XYZ_to_sd_Jakob2019(XYZ_i, self._cmfs, self._sd_D65, additional_data=False),
            self._cmfs,
            self._sd_D65,
        )

        d_r = (("reference", 1, 1), ("1", 1, 0.01), ("100", 100, 1))
        for scale, factor_a, factor_b in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    sd_to_XYZ(
                        XYZ_to_sd_Jakob2019(
                            XYZ_i * xp_as_array(factor_a, xp=xp),
                            self._cmfs,
                            self._sd_D65,
                            additional_data=False,
                        ),
                        self._cmfs,
                        self._sd_D65,
                    ),
                    XYZ_o * factor_b,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

        if not is_numpy_namespace(xp):
            shape = SpectralShape(360, 780, 10)
            cmfs = reshape_msds(self._cmfs, shape)
            illuminant = reshape_sd(self._sd_D65, shape)
            with pytest.warns(
                ColourUsageWarning,
                match='method="Gaussian" or method="Mallett 2019"',
            ):
                XYZ_to_sd(XYZ_i, "Jakob 2019", cmfs=cmfs, illuminant=illuminant)


class TestLUT3D_Jakob2019:
    """
    Define :class:`colour.recovery.jakob2019.LUT3D_Jakob2019` definition unit
    tests methods.
    """

    @classmethod
    def generate_LUT(cls: Type[TestLUT3D_Jakob2019]) -> LUT3D_Jakob2019:
        """
        Generate the *LUT* used for the unit tests.

        Notes
        -----
        -   This method is used to define the slow common tests attributes once
            rather than using the typical :meth:`unittest.TestCase.setUp` that
            is invoked once per-test.
        """

        if not hasattr(cls, "_LUT"):
            cls._shape = SPECTRAL_SHAPE_JAKOB2019
            cls._cmfs, cls._sd_D65 = handle_spectral_arguments(shape_default=cls._shape)
            cls._XYZ_D65 = sd_to_XYZ(cls._sd_D65)
            cls._xy_D65 = XYZ_to_xy(cls._XYZ_D65)

            cls._RGB_colourspace = RGB_COLOURSPACE_sRGB

            cls._LUT = LUT3D_Jakob2019()
            cls._LUT.generate(cls._RGB_colourspace, cls._cmfs, cls._sd_D65, 5)

        return cls._LUT

    def test_required_attributes(self) -> None:
        """Test the presence of required attributes."""

        required_attributes = (
            "size",
            "lightness_scale",
            "coefficients",
            "interpolator",
        )

        for attribute in required_attributes:
            assert attribute in dir(LUT3D_Jakob2019)

    def test_required_methods(self) -> None:
        """Test the presence of required methods."""

        required_methods = (
            "__init__",
            "generate",
            "RGB_to_coefficients",
            "RGB_to_sd",
            "read",
            "write",
        )

        for method in required_methods:
            assert method in dir(LUT3D_Jakob2019)

    def test_size(self) -> None:
        """Test :attr:`colour.recovery.jakob2019.LUT3D_Jakob2019.size` property."""

        assert TestLUT3D_Jakob2019.generate_LUT().size == 5

    def test_lightness_scale(self) -> None:
        """
        Test :attr:`colour.recovery.jakob2019.LUT3D_Jakob2019.lightness_scale`
        property.
        """

        xp_assert_close(
            TestLUT3D_Jakob2019.generate_LUT().lightness_scale,
            [0.00000000, 0.06561279, 0.50000000, 0.93438721, 1.00000000],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_coefficients(self) -> None:
        """
        Test :attr:`colour.recovery.jakob2019.LUT3D_Jakob2019.coefficients`
        property.
        """

        assert TestLUT3D_Jakob2019.generate_LUT().coefficients.shape == (3, 5, 5, 5, 3)

    def test_interpolator(self) -> None:
        """
        Test :attr:`colour.recovery.jakob2019.LUT3D_Jakob2019.interpolator`
        property.
        """

        from scipy.interpolate import RegularGridInterpolator  # noqa: PLC0415

        interpolator = TestLUT3D_Jakob2019.generate_LUT().interpolator
        assert isinstance(interpolator, RegularGridInterpolator)

    def test_LUT3D_Jakob2019(self) -> None:
        """
        Test the entirety of the
        :class:`colour.recovery.jakob2019.LUT3D_Jakob2019`class.
        """

        LUT = TestLUT3D_Jakob2019.generate_LUT()

        temporary_directory = tempfile.mkdtemp()
        path = os.path.join(temporary_directory, "Test_Jakob2019.coeff")

        try:
            LUT.write(path)
            LUT_t = LUT3D_Jakob2019().read(path)

            xp_assert_close(
                LUT.lightness_scale,
                LUT_t.lightness_scale,
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )
            xp_assert_close(
                LUT.coefficients,
                LUT_t.coefficients,
                atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-06),
            )
        finally:
            shutil.rmtree(temporary_directory)

        for RGB in [
            np.array([1, 0, 0]),
            np.array([0, 1, 0]),
            np.array([0, 0, 1]),
            zeros(3),
            full(3, 0.5),
            ones(3),
        ]:
            XYZ = as_ndarray(RGB_to_XYZ(RGB, self._RGB_colourspace, self._xy_D65))
            Lab = as_ndarray(XYZ_to_Lab(XYZ, self._xy_D65))

            recovered_sd = LUT.RGB_to_sd(RGB)
            recovered_XYZ = sd_to_XYZ(recovered_sd, self._cmfs, self._sd_D65) / 100
            recovered_Lab = as_ndarray(XYZ_to_Lab(recovered_XYZ, self._xy_D65))

            error = delta_E_CIE1976(Lab, recovered_Lab)

            if error > 2 * JND_CIE1976 / 100:  # pragma: no cover
                pytest.fail(
                    f"Delta E for RGB={RGB} in colourspace "
                    f"{self._RGB_colourspace.name} is {error}!"
                )

    def test_raise_exception_RGB_to_coefficients(self) -> None:
        """
        Test :func:`colour.recovery.jakob2019.LUT3D_Jakob2019.\
RGB_to_coefficients` method raised exception.
        """

        LUT = LUT3D_Jakob2019()

        with pytest.raises(RuntimeError):
            LUT.RGB_to_coefficients(np.array([1, 2, 3, 4]))

    def test_RGB_to_coefficients_out_of_range(self) -> None:
        """
        Test :func:`colour.recovery.jakob2019.LUT3D_Jakob2019.\
RGB_to_coefficients` *NaN* fill for out-of-range *RGB* queries (negative
        and wide-gamut values), matching
        :class:`scipy.interpolate.RegularGridInterpolator` with
        ``bounds_error=False`` and ``fill_value=np.nan``.
        """

        LUT = TestLUT3D_Jakob2019.generate_LUT()

        out_of_range_RGB = np.array(
            [
                [-0.1, 0.4, 0.5],  # negative dominant-channel candidate
                [1.5, 0.2, 0.3],  # wide-gamut > 1 lightness
                [0.4, -0.2, 0.6],  # negative non-dominant chroma
            ]
        )
        coefficients = LUT.RGB_to_coefficients(out_of_range_RGB)

        assert np.all(np.isnan(coefficients))

        in_range_RGB = np.array([0.45623196, 0.03080455, 0.04093343])

        assert not np.any(np.isnan(LUT.RGB_to_coefficients(in_range_RGB)))

    def test_raise_exception_read(self) -> None:
        """
        Test :func:`colour.recovery.jakob2019.LUT3D_Jakob2019.read` method
        raised exception.
        """

        LUT = LUT3D_Jakob2019()
        with pytest.raises(ValueError):
            LUT.read(__file__)
