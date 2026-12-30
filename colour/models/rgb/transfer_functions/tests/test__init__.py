"""
Define the unit tests for the
:mod:`colour.models.rgb.transfer_functions.common` module.
"""

from __future__ import annotations

import math
import typing
from functools import partial

import numpy as np
import pytest

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb import transfer_functions as transfer
from colour.models.rgb.transfer_functions import (
    CCTF_DECODINGS,
    CCTF_ENCODINGS,
    EETF_INVERSES,
    EETFS,
    EOTF_INVERSES,
    EOTFS,
    LOG_DECODINGS,
    LOG_ENCODINGS,
    OETF_INVERSES,
    OETFS,
    OOTF_INVERSES,
    OOTFS,
    cctf_decoding,
    cctf_encoding,
    eetf,
    eetf_inverse,
)
from colour.utilities import ColourUsageWarning, xp_as_array, xp_assert_close

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Development"

__all__ = [
    "TestCctfEncoding",
    "TestCctfDecoding",
    "TestTransferFunctionBranches",
    "TestTransferFunctions",
]


class TestCctfEncoding:
    """
    Define :func:`colour.models.rgb.transfer_functions.cctf_encoding`
    definition unit tests methods.
    """

    def test_raise_exception_cctf_encoding(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.aces.\
log_encoding_ACESproxy` definition raised exception.
        """

        with pytest.warns(ColourUsageWarning):
            cctf_encoding(0.18, function="ITU-R BT.2100 HLG")
        with pytest.warns(ColourUsageWarning):
            cctf_encoding(0.18, function="ITU-R BT.2100 PQ")


class TestTransferFunctionBranches:
    """Test individual transfer functions at safeguarded branches."""

    def test_log_encoding_ACEScc_nan(self, xp: ModuleType) -> None:
        """Test that the safeguarded branches propagate ``NaN``."""

        result = transfer.log_encoding_ACEScc(xp_as_array([float("nan")], xp=xp))
        assert bool(xp.all(xp.isnan(result)))

    def test_log_encoding_ACEScct_nan(self, xp: ModuleType) -> None:
        """Test that the safeguarded branches propagate ``NaN``."""

        result = transfer.log_encoding_ACEScct(xp_as_array([float("nan")], xp=xp))
        assert bool(xp.all(xp.isnan(result)))

    def test_log_encoding_NLog_nan(self, xp: ModuleType) -> None:
        """Test that the safeguarded branches propagate ``NaN``."""

        result = transfer.log_encoding_NLog(xp_as_array([float("nan")], xp=xp))
        assert bool(xp.all(xp.isnan(result)))

    def test_exponent_function_basic_nan(self, xp: ModuleType) -> None:
        """Test that the safeguarded branches propagate ``NaN``."""

        result = transfer.exponent_function_basic(
            xp_as_array([float("nan")], xp=xp), exponent=2.2, style="basicMirrorFwd"
        )
        assert bool(xp.all(xp.isnan(result)))
        result = transfer.exponent_function_basic(
            xp_as_array([float("nan")], xp=xp), exponent=2.2, style="basicMirrorRev"
        )
        assert bool(xp.all(xp.isnan(result)))

    def test_log_encoding_ARRILogC3_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            transfer.log_encoding_ARRILogC3, [-0.052272 / 5.555556]
        )
        xp_assert_close(gradient, [5.367655], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_ARRILogC4_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            transfer.log_encoding_ARRILogC4, [-64 / ((2**18 - 16) / 117.45)]
        )
        xp_assert_close(gradient, [8.803033210331753], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_oetf_BlackmagicFilmGeneration5_gradients(
        self, autodiff: typing.Callable
    ) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            transfer.oetf_BlackmagicFilmGeneration5, [-0.005494072432257808]
        )
        xp_assert_close(gradient, [8.283605932402494], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_oetf_DaVinciIntermediate_gradients(
        self, autodiff: typing.Callable
    ) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            transfer.oetf_DaVinciIntermediate, [-0.0075]
        )
        xp_assert_close(gradient, [10.44426855], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_DJIDLog_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            transfer.log_encoding_DJIDLog, [-0.0108 / 0.9892]
        )
        xp_assert_close(gradient, [6.025], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_FLog_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            transfer.log_encoding_FLog, [-0.009468 / 0.555556]
        )
        xp_assert_close(gradient, [8.735631], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_LLog_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            transfer.log_encoding_LLog, [-0.008846153846153846]
        )
        xp_assert_close(gradient, [8], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_VLog_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(transfer.log_encoding_VLog, [-0.00873])
        xp_assert_close(gradient, [5.6], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_SLog_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            partial(transfer.log_encoding_SLog, in_reflection=False), [-0.037584]
        )
        xp_assert_close(gradient, [5 * 876 / 1023], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_FilmLightTLog_gradients(
        self, autodiff: typing.Callable
    ) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            transfer.log_encoding_FilmLightTLog, [-0.0057048244042473785]
        )
        xp_assert_close(gradient, [16.1843764896659], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_Log3G10_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at the branch boundary."""

        _result, (gradient,), _inputs = autodiff(
            partial(transfer.log_encoding_Log3G10, method="v2"), [-0.01]
        )
        xp_assert_close(
            gradient,
            [0.224282 * 155.975327 / math.log(10)],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_log_encoding_CanonLog_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at both branch boundaries for each version."""

        coefficient = 10.1596
        for method, slope, scale in (
            ("v1", 0.529136, 876 / 1023),
            ("v1.2", 0.45310179, 1),
        ):
            for sign in (-1, 1):
                _result, (gradient,), _inputs = autodiff(
                    partial(
                        transfer.log_encoding_CanonLog,
                        method=method,
                        in_reflection=False,
                    ),
                    [sign / coefficient],
                )
                expected = slope * coefficient / (2 * math.log(10)) * scale
                xp_assert_close(gradient, [expected], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_CanonLog2_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at both branch boundaries for each version."""

        coefficient = 87.09937546
        for method, slope, scale in (
            ("v1", 0.281863093, 876 / 1023),
            ("v1.2", 0.24136077, 1),
        ):
            for sign in (-1, 1):
                _result, (gradient,), _inputs = autodiff(
                    partial(
                        transfer.log_encoding_CanonLog2,
                        method=method,
                        in_reflection=False,
                    ),
                    [sign / coefficient],
                )
                expected = slope * coefficient / (2 * math.log(10)) * scale
                xp_assert_close(gradient, [expected], atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_log_encoding_CanonLog3_gradients(self, autodiff: typing.Callable) -> None:
        """Test the gradient at both branch boundaries for each version."""

        coefficient = 14.98325
        for method, slope, scale in (
            ("v1", 0.42889912, 876 / 1023),
            ("v1.2", 0.36726845, 1),
        ):
            for sign in (-1, 1):
                _result, (gradient,), _inputs = autodiff(
                    partial(
                        transfer.log_encoding_CanonLog3,
                        method=method,
                        in_reflection=False,
                    ),
                    [sign / coefficient],
                )
                expected = slope * coefficient / (2 * math.log(10)) * scale
                xp_assert_close(gradient, [expected], atol=TOLERANCE_ABSOLUTE_TESTS)


class TestCctfDecoding:
    """
    Define :func:`colour.models.rgb.transfer_functions.cctf_decoding`
    definition unit tests methods.
    """

    def test_raise_exception_cctf_decoding(self) -> None:
        """
        Test :func:`colour.models.rgb.transfer_functions.aces.\
log_encoding_ACESproxy` definition raised exception.
        """

        with pytest.warns(ColourUsageWarning):
            cctf_decoding(0.18, function="ITU-R BT.2100 HLG")
        with pytest.warns(ColourUsageWarning):
            cctf_decoding(0.18, function="ITU-R BT.2100 PQ")


class TestTransferFunctions:
    """Define the transfer functions unit tests methods."""

    def test_electrical_electrical_transfer_functions(self) -> None:
        """Test the electrical-electrical transfer functions reciprocity."""

        assert sorted(EETFS) == sorted(EETF_INVERSES)

        samples = np.linspace(0, 0.99, 1000)

        for name in EETFS:
            samples_e = eetf(samples, function=name, L_min=0.05, L_max=600)
            samples_d = eetf_inverse(samples_e, function=name, L_min=0.05, L_max=600)

            xp_assert_close(samples_d, samples, atol=TOLERANCE_ABSOLUTE_TESTS)

    def test_transfer_functions(self) -> None:
        """Test the transfer functions reciprocity."""

        ignored_transfer_functions = (
            "ACESproxy",
            "DICOM GSDF",
            "Filmic Pro 6",
        )

        tolerance = {"D-Log": 0.1, "F-Log": 5e-4, "L-Log": 5e-4, "N-Log": 5e-3}

        reciprocal_mappings = [
            (LOG_ENCODINGS, LOG_DECODINGS),
            (OETFS, OETF_INVERSES),
            (EOTFS, EOTF_INVERSES),
            (CCTF_ENCODINGS, CCTF_DECODINGS),
            (OOTFS, OOTF_INVERSES),
        ]

        samples = np.hstack(
            [np.linspace(0, 1, int(1e5)), np.linspace(0, 65504, 65504 * 10)]
        )

        for encoding_mapping, _decoding_mapping in reciprocal_mappings:
            for name in encoding_mapping:
                if name in ignored_transfer_functions:
                    continue

                samples_r = np.copy(samples)

                if name == "ITU-T H.273 Log":
                    samples_r = np.clip(samples_r, 0.1, np.inf)

                if name == "ITU-T H.273 Log Sqrt":
                    samples_r = np.clip(samples_r, np.sqrt(10) / 1000, np.inf)

                samples_e = CCTF_ENCODINGS[name](samples_r)
                samples_d = CCTF_DECODINGS[name](samples_e)

                xp_assert_close(
                    samples_r,
                    samples_d,
                    atol=tolerance.get(name, TOLERANCE_ABSOLUTE_TESTS),
                )
