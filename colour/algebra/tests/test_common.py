"""Define the unit tests for the :mod:`colour.algebra.common` module."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

import contextlib
import warnings
from itertools import product

import numpy as np
import pytest

from colour.algebra import (
    eigen_decomposition,
    euclidean_distance,
    get_sdiv_mode,
    is_identity,
    is_spow_enabled,
    linear_conversion,
    linstep_function,
    manhattan_distance,
    normalise_maximum,
    normalise_vector,
    sdiv,
    sdiv_mode,
    set_sdiv_mode,
    set_spow_enabled,
    smoothstep_function,
    spow,
    spow_enable,
    vecmul,
)
from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.utilities import (
    ColourRuntimeWarning,
    array_api_enable,
    as_ndarray,
    ignore_numpy_errors,
    is_numpy_namespace,
    xp_as_array,
    xp_assert_close,
    xp_assert_equal,
    xp_create_diagonal,
    xp_linspace,
    xp_reshape,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestGetSdivMode",
    "TestSetSdivMode",
    "TestSdivMode",
    "TestSdiv",
    "TestIsSpowEnabled",
    "TestSetSpowEnabled",
    "TestSpowEnable",
    "TestSpow",
    "TestSmoothstepFunction",
    "TestNormaliseVector",
    "TestNormaliseMaximum",
    "TestVectorDot",
    "TestEuclideanDistance",
    "TestManhattanDistance",
    "TestLinearConversion",
    "TestLinstepFunction",
    "TestIsIdentity",
    "TestEigenDecomposition",
]


class TestGetSdivMode:
    """
    Define :func:`colour.algebra.common.get_sdiv_mode` definition unit tests
    methods.
    """

    def test_get_sdiv_mode(self) -> None:
        """Test :func:`colour.algebra.common.get_sdiv_mode` definition."""

        with sdiv_mode("Numpy"):
            assert get_sdiv_mode() == "numpy"

        with sdiv_mode("Ignore"):
            assert get_sdiv_mode() == "ignore"

        with sdiv_mode("Warning"):
            assert get_sdiv_mode() == "warning"

        with sdiv_mode("Raise"):
            assert get_sdiv_mode() == "raise"

        with sdiv_mode("Ignore Zero Conversion"):
            assert get_sdiv_mode() == "ignore zero conversion"

        with sdiv_mode("Warning Zero Conversion"):
            assert get_sdiv_mode() == "warning zero conversion"

        with sdiv_mode("Ignore Limit Conversion"):
            assert get_sdiv_mode() == "ignore limit conversion"

        with sdiv_mode("Warning Limit Conversion"):
            assert get_sdiv_mode() == "warning limit conversion"


class TestSetSdivMode:
    """
    Define :func:`colour.algebra.common.set_sdiv_mode` definition unit tests
    methods.
    """

    def test_set_sdiv_mode(self) -> None:
        """Test :func:`colour.algebra.common.set_sdiv_mode` definition."""

        with sdiv_mode(get_sdiv_mode()):
            set_sdiv_mode("Numpy")
            assert get_sdiv_mode() == "numpy"

            set_sdiv_mode("Ignore")
            assert get_sdiv_mode() == "ignore"

            set_sdiv_mode("Warning")
            assert get_sdiv_mode() == "warning"

            set_sdiv_mode("Raise")
            assert get_sdiv_mode() == "raise"

            set_sdiv_mode("Ignore Zero Conversion")
            assert get_sdiv_mode() == "ignore zero conversion"

            set_sdiv_mode("Warning Zero Conversion")
            assert get_sdiv_mode() == "warning zero conversion"

            set_sdiv_mode("Ignore Limit Conversion")
            assert get_sdiv_mode() == "ignore limit conversion"

            set_sdiv_mode("Warning Limit Conversion")
            assert get_sdiv_mode() == "warning limit conversion"


class TestSdivMode:
    """
    Define :func:`colour.algebra.common.sdiv_mode` definition unit
    tests methods.
    """

    def test_sdiv_mode(self) -> None:
        """Test :func:`colour.algebra.common.sdiv_mode` definition."""

        with sdiv_mode("Raise"):
            assert get_sdiv_mode() == "raise"

        with sdiv_mode("Ignore Zero Conversion"):
            assert get_sdiv_mode() == "ignore zero conversion"

        @sdiv_mode("Raise")
        def fn_a() -> None:
            """:func:`sdiv_mode` unit tests :func:`fn_a` definition."""

            assert get_sdiv_mode() == "raise"

        fn_a()

        @sdiv_mode("Ignore Zero Conversion")
        def fn_b() -> None:
            """:func:`sdiv_mode` unit tests :func:`fn_b` definition."""

            assert get_sdiv_mode() == "ignore zero conversion"

        fn_b()


class TestSdiv:
    """
    Define :func:`colour.algebra.common.sdiv` definition unit
    tests methods.
    """

    @pytest.mark.mps_xfail("MPS float32 overflow")
    def test_sdiv(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.sdiv` definition."""

        a = xp_as_array([0, 1, 2], xp=xp)
        b = xp_as_array([2, 1, 0], xp=xp)

        native = xp_as_array([1.0], xp=xp)
        maximum = np.finfo(as_ndarray(native).dtype).max
        warning_type = (
            RuntimeWarning if is_numpy_namespace(xp) else ColourRuntimeWarning
        )
        for numerator_value, denominator_value, warns in (
            (1.0, 0.0, True),
            (0.0, 0.0, True),
            (np.inf, np.inf, True),
            (maximum, 0.5, True),
            (np.inf, 0.0, False),
            (np.nan, 0.0, False),
            (2.0, np.inf, False),
            (2.0, 1.0, False),
        ):
            numerator = xp_as_array(
                numerator_value, dtype=native.dtype, xp=xp, like=native
            )
            denominator = xp_as_array(
                denominator_value, dtype=native.dtype, xp=xp, like=native
            )
            with np.errstate(all="ignore"):
                quotient = as_ndarray(numerator) / as_ndarray(denominator)
            for mode, expected in (
                ("Warning", quotient),
                (
                    "Warning Zero Conversion",
                    np.nan_to_num(quotient, nan=0, posinf=0, neginf=0),
                ),
                ("Warning Limit Conversion", np.nan_to_num(quotient)),
            ):
                with sdiv_mode(mode), warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = sdiv(numerator, denominator)
                assert bool(caught) == warns
                assert all(
                    issubclass(warning.category, warning_type) for warning in caught
                )
                xp_assert_equal(result, expected)
                assert getattr(result, "device", None) == getattr(
                    native, "device", None
                )

        if is_numpy_namespace(xp):
            with sdiv_mode("Numpy"), pytest.warns(RuntimeWarning):
                sdiv(a, b)

        with sdiv_mode("Ignore"):
            xp_assert_equal(as_ndarray(sdiv(a, b)), [0, 1, np.inf])

        if is_numpy_namespace(xp):
            with sdiv_mode("Warning"):
                with pytest.warns(RuntimeWarning):
                    sdiv(a, b)
                xp_assert_equal(as_ndarray(sdiv(a, b)), [0, 1, np.inf])

        if is_numpy_namespace(xp):
            with sdiv_mode("Raise"), pytest.raises(FloatingPointError):
                sdiv(a, b)

        with sdiv_mode("Ignore Zero Conversion"):
            xp_assert_equal(as_ndarray(sdiv(a, b)), [0, 1, 0])

        if is_numpy_namespace(xp):
            with sdiv_mode("Warning Zero Conversion"):
                with pytest.warns(RuntimeWarning):
                    sdiv(a, b)
                xp_assert_equal(as_ndarray(sdiv(a, b)), [0, 1, 0])

        with sdiv_mode("Ignore Limit Conversion"):
            xp_assert_equal(as_ndarray(sdiv(a, b)), np.nan_to_num([0, 1, np.inf]))

        if is_numpy_namespace(xp):
            with sdiv_mode("Warning Limit Conversion"):
                with pytest.warns(RuntimeWarning):
                    sdiv(a, b)
                xp_assert_equal(as_ndarray(sdiv(a, b)), np.nan_to_num([0, 1, np.inf]))

        with sdiv_mode("Replace With Epsilon"):
            xp_assert_close(
                sdiv(a, b),
                xp_as_array([0, 1, float(2 / np.finfo(np.double).eps)], xp=xp),
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )

        if is_numpy_namespace(xp):
            with sdiv_mode("Warning Replace With Epsilon"):
                with pytest.warns(ColourRuntimeWarning):
                    sdiv(a, b)
                xp_assert_close(
                    sdiv(a, b),
                    xp_as_array([0, 1, float(2 / np.finfo(np.double).eps)], xp=xp),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    def test_sdiv_autodiff(self, xp: ModuleType, autodiff: typing.Callable) -> None:
        """Test finite gradients at converted zero divisions."""

        with sdiv_mode("Ignore Zero Conversion"):
            autodiff(
                sdiv, xp_as_array([0.0, 1.0], xp=xp), xp_as_array([0.0, 1.0], xp=xp)
            )

        with sdiv_mode("Raise"):
            for numerator, denominator in (
                (float("inf"), float("inf")),
                (1.0, 0.0),
                (0.0, 0.0),
            ):
                with pytest.raises(FloatingPointError):
                    sdiv(xp_as_array(numerator, xp=xp), xp_as_array(denominator, xp=xp))
            xp_assert_close(
                sdiv(xp_as_array(2.0, xp=xp), xp_as_array(float("inf"), xp=xp)), 0
            )
            xp_assert_equal(
                sdiv(xp_as_array(float("nan"), xp=xp), xp_as_array(1.0, xp=xp)), np.nan
            )
            xp_assert_equal(
                sdiv(xp_as_array(float("inf"), xp=xp), xp_as_array(0.0, xp=xp)), np.inf
            )
            xp_assert_equal(
                sdiv(xp_as_array(float("nan"), xp=xp), xp_as_array(0.0, xp=xp)), np.nan
            )


class TestIsSpowEnabled:
    """
    Define :func:`colour.algebra.common.is_spow_enabled` definition unit
    tests methods.
    """

    def test_is_spow_enabled(self) -> None:
        """Test :func:`colour.algebra.common.is_spow_enabled` definition."""

        with spow_enable(True):
            assert is_spow_enabled()

        with spow_enable(False):
            assert not is_spow_enabled()


class TestSetSpowEnabled:
    """
    Define :func:`colour.algebra.common.set_spow_enabled` definition unit
    tests methods.
    """

    def test_set_spow_enabled(self) -> None:
        """Test :func:`colour.algebra.common.set_spow_enabled` definition."""

        with spow_enable(is_spow_enabled()):
            set_spow_enabled(True)
            assert is_spow_enabled()

        with spow_enable(is_spow_enabled()):
            set_spow_enabled(False)
            assert not is_spow_enabled()


class TestSpowEnable:
    """
    Define :func:`colour.algebra.common.spow_enable` definition unit
    tests methods.
    """

    def test_spow_enable(self) -> None:
        """Test :func:`colour.algebra.common.spow_enable` definition."""

        with spow_enable(True):
            assert is_spow_enabled()

        with spow_enable(False):
            assert not is_spow_enabled()

        @spow_enable(True)
        def fn_a() -> None:
            """:func:`spow_enable` unit tests :func:`fn_a` definition."""

            assert is_spow_enabled()

        fn_a()

        @spow_enable(False)
        def fn_b() -> None:
            """:func:`spow_enable` unit tests :func:`fn_b` definition."""

            assert not is_spow_enabled()

        fn_b()


class TestSpow:
    """
    Define :func:`colour.algebra.common.spow` definition unit
    tests methods.
    """

    def test_spow(self, xp: ModuleType, request: pytest.FixtureRequest) -> None:
        """Test :func:`colour.algebra.common.spow` definition."""

        assert spow(2, 2) == 4.0

        assert spow(-2, 2) == -4.0

        xp_assert_close(
            spow(
                xp_as_array([2, -2, -2, 0], xp=xp), xp_as_array([2, 2, 0.15, 0], xp=xp)
            ),
            [4.00000000, -4.00000000, -1.10956947, 0.00000000],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        with spow_enable(True):
            xp_assert_close(spow(-2, 0.15), -1.10956947, atol=TOLERANCE_ABSOLUTE_TESTS)

        with spow_enable(False):
            xp_assert_equal(spow(-2, 0.15), np.nan)

        if not is_numpy_namespace(xp):
            autodiff = request.getfixturevalue("autodiff")
            _result, gradients, _inputs = autodiff(
                spow, np.array([0.0, 2.0]), np.ones(2)
            )
            xp_assert_close(gradients[0], [1.0, 1.0], atol=TOLERANCE_ABSOLUTE_TESTS)
            xp_assert_close(
                gradients[1], [0.0, 2.0 * np.log(2.0)], atol=TOLERANCE_ABSOLUTE_TESTS
            )


class TestNormaliseVector:
    """
    Define :func:`colour.algebra.common.normalise_vector` definition unit
    tests methods.
    """

    def test_normalise_vector(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.normalise_vector` definition."""

        xp_assert_close(
            normalise_vector(xp_as_array([0.20654008, 0.12197225, 0.05136952], xp=xp)),
            [0.84197033, 0.49722560, 0.20941026],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            normalise_vector(xp_as_array([0.14222010, 0.23042768, 0.10495772], xp=xp)),
            [0.48971705, 0.79344877, 0.36140872],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            normalise_vector(xp_as_array([0.07818780, 0.06157201, 0.28099326], xp=xp)),
            [0.26229003, 0.20655044, 0.94262445],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        for magnitude in (1e20, 1e-24):
            vector = xp_as_array([magnitude, magnitude], xp=xp)
            xp_assert_close(
                normalise_vector(vector),
                [2**-0.5, 2**-0.5],
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )


class TestNormaliseMaximum:
    """
    Define :func:`colour.algebra.common.normalise_maximum` definition unit
    tests methods.
    """

    def test_normalise_maximum(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.normalise_maximum` definition."""

        xp_assert_close(
            normalise_maximum(xp_as_array([0.20654008, 0.12197225, 0.05136952], xp=xp)),
            [1.00000000, 0.59055003, 0.24871454],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            normalise_maximum(
                xp_as_array(
                    [
                        [0.20654008, 0.12197225, 0.05136952],
                        [0.14222010, 0.23042768, 0.10495772],
                        [0.07818780, 0.06157201, 0.28099326],
                    ],
                    xp=xp,
                )
            ),
            [
                [0.73503571, 0.43407536, 0.18281406],
                [0.50613349, 0.82004700, 0.37352398],
                [0.27825507, 0.21912273, 1.00000000],
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            normalise_maximum(
                xp_as_array(
                    [
                        [0.20654008, 0.12197225, 0.05136952],
                        [0.14222010, 0.23042768, 0.10495772],
                        [0.07818780, 0.06157201, 0.28099326],
                    ],
                    xp=xp,
                ),
                axis=-1,
            ),
            [
                [1.00000000, 0.59055003, 0.24871454],
                [0.61720059, 1.00000000, 0.45549094],
                [0.27825507, 0.21912273, 1.00000000],
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            normalise_maximum(
                xp_as_array([0.20654008, 0.12197225, 0.05136952], xp=xp), factor=10
            ),
            [10.00000000, 5.90550028, 2.48714535],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            normalise_maximum(
                xp_as_array([-0.11518475, -0.10080000, 0.05089373], xp=xp)
            ),
            [0.00000000, 0.00000000, 1.00000000],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            normalise_maximum(
                xp_as_array([-0.20654008, -0.12197225, 0.05136952], xp=xp), clip=False
            ),
            [-4.02067374, -2.37440899, 1.00000000],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # A non-final reduction axis must broadcast against its original axis.
        xp_assert_close(
            normalise_maximum(
                xp_as_array([[1, 10], [2, 30]], xp=xp), axis=0, clip=False
            ),
            [[0.5, 1 / 3], [1, 1]],
        )


class TestVectorDot:
    """
    Define :func:`colour.algebra.common.vecmul` definition unit tests
    methods.
    """

    def test_vecmul(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.vecmul` definition."""

        m = np.array(
            [
                [0.7328, 0.4296, -0.1624],
                [-0.7036, 1.6975, 0.0061],
                [0.0030, 0.0136, 0.9834],
            ]
        )
        m = xp_reshape(xp.tile(xp_as_array(m, xp=xp), (6, 1)), (6, 3, 3), xp=xp)

        v = np.array([0.20654008, 0.12197225, 0.05136952])
        v = xp.tile(xp_as_array(v, xp=xp), (6, 1))

        xp_assert_close(
            vecmul(m, v),
            [
                [0.19540944, 0.06203965, 0.05279523],
                [0.19540944, 0.06203965, 0.05279523],
                [0.19540944, 0.06203965, 0.05279523],
                [0.19540944, 0.06203965, 0.05279523],
                [0.19540944, 0.06203965, 0.05279523],
                [0.19540944, 0.06203965, 0.05279523],
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        with array_api_enable(True):
            xp_assert_close(
                vecmul(m, v),
                [
                    [0.19540944, 0.06203965, 0.05279523],
                    [0.19540944, 0.06203965, 0.05279523],
                    [0.19540944, 0.06203965, 0.05279523],
                    [0.19540944, 0.06203965, 0.05279523],
                    [0.19540944, 0.06203965, 0.05279523],
                    [0.19540944, 0.06203965, 0.05279523],
                ],
                atol=TOLERANCE_ABSOLUTE_TESTS,
            )

        if xp.__name__ == "jax.numpy":
            jax = pytest.importorskip("jax")
            for device in jax.devices():
                reference = jax.device_put(
                    xp.asarray([1.0, 2.0], dtype=np.float64), device
                )
                result = vecmul(np.eye(2), reference)
                xp_assert_equal(result, [1.0, 2.0])
                assert result.dtype == reference.dtype
                assert result.device == device

                matrix = xp_as_array(np.eye(2), xp=xp, like=reference)

                def objective(
                    values: typing.Any, matrix: typing.Any = matrix
                ) -> typing.Any:
                    return xp.sum(vecmul(matrix, values**2))

                primal = objective(reference)
                xp_assert_equal(primal, 5.0)
                assert primal.device == device
                for differentiate in (jax.jacfwd, jax.jacrev):
                    gradient = differentiate(objective)(reference)
                    xp_assert_equal(gradient, [2.0, 4.0])
                    assert gradient.dtype == reference.dtype
                    assert gradient.device == device


class TestEuclideanDistance:
    """
    Define :func:`colour.algebra.common.euclidean_distance` definition unit
    tests methods.
    """

    def test_euclidean_distance(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.euclidean_distance` definition."""

        xp_assert_close(
            euclidean_distance(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
            ),
            451.71330197,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            euclidean_distance(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
            ),
            52.64986116,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            euclidean_distance(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 8.32281957, -73.58297716], xp=xp),
            ),
            346.06489172,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        for magnitude in (1e20, 1e-24):
            point = xp_as_array([magnitude, magnitude], xp=xp)
            distance = euclidean_distance(point, xp.zeros_like(point))
            xp_assert_close(distance / magnitude, 2**0.5, atol=TOLERANCE_ABSOLUTE_TESTS)

        empty = xp_as_array(np.empty((2, 0)), xp=xp)
        xp_assert_close(euclidean_distance(empty, empty), [0, 0])

        if xp.__name__ == "jax.numpy":
            jax = pytest.importorskip("jax")
            for device in jax.devices():
                reference = jax.device_put(
                    xp.asarray([1.0, 2.0], dtype=np.float64), device
                )
                result = euclidean_distance(np.array([2.0, 4.0]), reference)
                xp_assert_close(result, np.sqrt(5.0))
                assert result.dtype == reference.dtype
                assert result.device == device

                points = xp_as_array([2.0, 4.0], xp=xp, like=reference)

                def objective(
                    values: typing.Any, points: typing.Any = points
                ) -> typing.Any:
                    return euclidean_distance(points, values**2)

                primal = objective(reference)
                xp_assert_equal(primal, 1.0)
                assert primal.device == device
                for differentiate in (jax.jacfwd, jax.jacrev):
                    gradient = differentiate(objective)(reference)
                    xp_assert_equal(gradient, [-2.0, 0.0])
                    assert gradient.dtype == reference.dtype
                    assert gradient.device == device

    def test_n_dimensional_euclidean_distance(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.algebra.common.euclidean_distance` definition
        n-dimensional arrays support.
        """

        a = xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp)
        b = xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp)
        distance = as_ndarray(euclidean_distance(a, b))

        a = xp.tile(xp_as_array(a, xp=xp), (6, 1))
        b = xp.tile(xp_as_array(b, xp=xp), (6, 1))
        distance = xp.tile(xp_as_array(distance, xp=xp), (6,))
        xp_assert_close(
            euclidean_distance(a, b),
            distance,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        a = xp_reshape(xp_as_array(a, xp=xp), (2, 3, 3), xp=xp)
        b = xp_reshape(xp_as_array(b, xp=xp), (2, 3, 3), xp=xp)
        distance = xp_reshape(xp_as_array(distance, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            euclidean_distance(a, b),
            distance,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    @ignore_numpy_errors
    def test_nan_euclidean_distance(self) -> None:
        """
        Test :func:`colour.algebra.common.euclidean_distance` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        euclidean_distance(cases, cases)


class TestManhattanDistance:
    """
    Define :func:`colour.algebra.common.manhattan_distance` definition unit
    tests methods.
    """

    def test_manhattan_distance(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.manhattan_distance` definition."""

        xp_assert_close(
            manhattan_distance(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
            ),
            604.93963510999993,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            manhattan_distance(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
            ),
            56.705054670000052,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            manhattan_distance(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 8.32281957, -73.58297716], xp=xp),
            ),
            359.06045465999995,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_manhattan_distance(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.algebra.common.manhattan_distance` definition
        n-dimensional arrays support.
        """

        a = xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp)
        b = xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp)
        distance = as_ndarray(manhattan_distance(a, b))

        a = xp.tile(xp_as_array(a, xp=xp), (6, 1))
        b = xp.tile(xp_as_array(b, xp=xp), (6, 1))
        distance = xp.tile(xp_as_array(distance, xp=xp), (6,))
        xp_assert_close(
            manhattan_distance(a, b),
            distance,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        a = xp_reshape(xp_as_array(a, xp=xp), (2, 3, 3), xp=xp)
        b = xp_reshape(xp_as_array(b, xp=xp), (2, 3, 3), xp=xp)
        distance = xp_reshape(xp_as_array(distance, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            manhattan_distance(a, b),
            distance,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    @ignore_numpy_errors
    def test_nan_manhattan_distance(self) -> None:
        """
        Test :func:`colour.algebra.common.manhattan_distance` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        manhattan_distance(cases, cases)


class TestLinearConversion:
    """
    Define :func:`colour.algebra.common.linear_conversion` definition unit
    tests methods.
    """

    def test_linear_conversion(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.linear_conversion` definition."""

        xp_assert_close(
            linear_conversion(
                xp_linspace(0, 1, num=10, xp=xp),  # pyright: ignore
                xp_as_array([0, 1], xp=xp),
                xp_as_array([1, np.pi], xp=xp),
            ),
            [
                1.00000000,
                1.23795474,
                1.47590948,
                1.71386422,
                1.95181896,
                2.18977370,
                2.42772844,
                2.66568318,
                2.90363791,
                3.14159265,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        host = [np.array([0.2, 0.5]), np.array([0.0, 1.0]), np.array([0.0, 100.0])]
        native = [xp_as_array(value, xp=xp) for value in host]
        expected = linear_conversion(*native)
        for i in range(len(host)):
            mixed = list(host)
            mixed[i] = native[i]
            with (
                contextlib.nullcontext() if xp.__name__ != "torch" else xp.device("cpu")
            ):
                result = linear_conversion(*mixed)
            xp_assert_close(result, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
            assert getattr(result, "device", None) == getattr(native[i], "device", None)


class TestLinstepFunction:
    """
    Define :func:`colour.algebra.common.linstep_function` definition unit
    tests methods.
    """

    def test_linstep_function(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.linstep_function` definition."""

        xp_assert_close(
            linstep_function(
                xp_linspace(0, 1, num=10, xp=xp),  # pyright: ignore
                xp_linspace(0, 1, num=10, xp=xp),  # pyright: ignore
                xp_linspace(0, 2, num=10, xp=xp),  # pyright: ignore
            ),
            [
                0.00000000,
                0.12345679,
                0.27160494,
                0.44444444,
                0.64197531,
                0.86419753,
                1.11111111,
                1.38271605,
                1.67901235,
                2.00000000,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            linstep_function(
                xp_linspace(0, 2, num=10, xp=xp),  # pyright: ignore
                xp_linspace(0.25, 0.5, num=10, xp=xp),  # pyright: ignore
                xp_linspace(0.5, 0.75, num=10, xp=xp),  # pyright: ignore
                clip=True,
            ),
            [
                0.25000000,
                0.33333333,
                0.41666667,
                0.50000000,
                0.58333333,
                0.63888889,
                0.66666667,
                0.69444444,
                0.72222222,
                0.75000000,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )


class TestSmoothstepFunction:
    """
    Define :func:`colour.algebra.common.smoothstep_function` definition unit
    tests methods.
    """

    def test_smoothstep_function(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.smoothstep_function` definition."""

        assert smoothstep_function(0.5) == 0.5
        assert smoothstep_function(0.25) == 0.15625
        assert smoothstep_function(0.75) == 0.84375

        x = xp_linspace(-2, 2, num=5, xp=xp)
        xp_assert_close(
            smoothstep_function(x),  # pyright: ignore
            [28.00000, 5.00000, 0.00000, 1.00000, -4.00000],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            smoothstep_function(x, -2, 2, clip=True),  # pyright: ignore
            [0.00000, 0.15625, 0.50000, 0.84375, 1.00000],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )


class TestIsIdentity:
    """
    Define :func:`colour.algebra.common.is_identity` definition unit tests
    methods.
    """

    def test_is_identity(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.is_identity` definition."""

        assert is_identity(
            xp_reshape(xp_as_array([1, 0, 0, 0, 1, 0, 0, 0, 1], xp=xp), (3, 3), xp=xp)
        )

        assert not is_identity(
            xp_reshape(xp_as_array([1, 2, 0, 0, 1, 0, 0, 0, 1], xp=xp), (3, 3), xp=xp)
        )

        assert is_identity(xp_reshape(xp_as_array([1, 0, 0, 1], xp=xp), (2, 2), xp=xp))

        assert not is_identity(
            xp_reshape(xp_as_array([1, 2, 0, 1], xp=xp), (2, 2), xp=xp)
        )


class TestEigenDecomposition:
    """
    Define :func:`colour.algebra.common.eigen_decomposition` definition unit
    tests methods.
    """

    def test_eigen_decomposition(self, xp: ModuleType) -> None:
        """Test :func:`colour.algebra.common.eigen_decomposition` definition."""

        a = xp_create_diagonal(xp_as_array([1, 2, 3], xp=xp), xp=xp)

        w, v = eigen_decomposition(a)
        xp_assert_equal(as_ndarray(w), [3.0, 2.0, 1.0])
        xp_assert_equal(
            as_ndarray(v),
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        )

        w, v = eigen_decomposition(a, 1)
        xp_assert_equal(as_ndarray(w), [3.0])
        xp_assert_equal(as_ndarray(v), [[0.0], [0.0], [1.0]])

        w, v = eigen_decomposition(a, descending_order=False)
        xp_assert_equal(as_ndarray(w), [1.0, 2.0, 3.0])
        xp_assert_equal(
            as_ndarray(v),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )

        w, v = eigen_decomposition(a, covariance_matrix=True)
        xp_assert_equal(as_ndarray(w), [9.0, 4.0, 1.0])
        xp_assert_equal(
            as_ndarray(v),
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        )

        w, v = eigen_decomposition(a, descending_order=False, covariance_matrix=True)
        xp_assert_equal(as_ndarray(w), [1.0, 4.0, 9.0])
        xp_assert_equal(
            as_ndarray(v),
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )

        # Compare batched eigenpairs with the same matrices evaluated separately.
        a = xp_as_array([[[[3, 1], [1, 2]]], [[[5, 2], [2, 4]]]], xp=xp)
        for covariance_matrix in (False, True):
            for descending_order in (False, True):
                for count in (None, 1):
                    w, v = eigen_decomposition(
                        a, count, descending_order, covariance_matrix
                    )
                    for index in range(a.shape[0]):
                        expected_w, expected_v = eigen_decomposition(
                            a[index, 0, ...], count, descending_order, covariance_matrix
                        )
                        xp_assert_close(w[index, 0, ...], expected_w)
                        # Eigenvector signs can differ between eigensolver calls.
                        xp_assert_close(
                            xp.abs(xp.sum(v[index, 0, ...] * expected_v, axis=0)),
                            xp.ones_like(expected_w),
                        )
