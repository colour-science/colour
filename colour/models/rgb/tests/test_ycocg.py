"""Define the unit tests for the :mod:`colour.models.rgb.ycocg` module."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import ModuleType

from itertools import product

import numpy as np
import pytest

from colour.constants import DTYPE_FLOAT_DEFAULT, TOLERANCE_ABSOLUTE_TESTS
from colour.models.rgb import (
    RGB_to_YCgCo_R,
    RGB_to_YCoCg,
    YCgCo_R_to_RGB,
    YCoCg_to_RGB,
)
from colour.models.rgb.ycocg import offset_YCgCo_R
from colour.utilities import (
    as_ndarray,
    ignore_numpy_errors,
    set_default_float_dtype,
    xp_as_array,
    xp_assert_close,
    xp_assert_equal,
    xp_reshape,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Development"

__all__ = [
    "TestRGB_to_YCoCg",
    "TestYCoCg_to_RGB",
    "TestOffset_YCgCo_R",
    "TestRGB_to_YCgCo_R",
    "TestYCgCo_R_to_RGB",
]


class TestRGB_to_YCoCg:
    """
    Define :func:`colour.models.rgb.ycocg.RGB_to_YCoCg` definition unit tests
    methods.
    """

    def test_RGB_to_YCoCg(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.ycocg.RGB_to_YCoCg` definition."""

        xp_assert_equal(
            RGB_to_YCoCg(xp_as_array([0.75, 0.75, 0.0], xp=xp)),
            [0.5625, 0.375, 0.1875],
        )

        xp_assert_equal(
            RGB_to_YCoCg(xp_as_array([0.25, 0.5, 0.75], xp=xp)),
            [0.5, -0.25, 0.0],
        )

        xp_assert_equal(
            RGB_to_YCoCg(xp_as_array([0.0, 0.75, 0.75], xp=xp)),
            [0.5625, -0.375, 0.1875],
        )

    def test_n_dimensional_RGB_to_YCoCg(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.RGB_to_YCoCg` definition
        n-dimensional arrays support.
        """

        RGB = xp_as_array([0.75, 0.75, 0.0], xp=xp)
        YCoCg = as_ndarray(RGB_to_YCoCg(RGB))

        RGB = xp.tile(xp_as_array(RGB, xp=xp), (4,))
        RGB = xp_reshape(xp_as_array(RGB, xp=xp), (4, 3), xp=xp)
        YCoCg = xp.tile(xp_as_array(YCoCg, xp=xp), (4,))
        YCoCg = xp_reshape(xp_as_array(YCoCg, xp=xp), (4, 3), xp=xp)
        xp_assert_close(RGB_to_YCoCg(RGB), YCoCg, atol=TOLERANCE_ABSOLUTE_TESTS)

        RGB = xp.tile(xp_as_array(RGB, xp=xp), (4,))
        RGB = xp_reshape(xp_as_array(RGB, xp=xp), (4, 4, 3), xp=xp)
        YCoCg = xp.tile(xp_as_array(YCoCg, xp=xp), (4,))
        YCoCg = xp_reshape(xp_as_array(YCoCg, xp=xp), (4, 4, 3), xp=xp)
        xp_assert_close(RGB_to_YCoCg(RGB), YCoCg, atol=TOLERANCE_ABSOLUTE_TESTS)

        RGB = xp.tile(xp_as_array(RGB, xp=xp), (4,))
        RGB = xp_reshape(xp_as_array(RGB, xp=xp), (4, 4, 4, 3), xp=xp)
        YCoCg = xp.tile(xp_as_array(YCoCg, xp=xp), (4,))
        YCoCg = xp_reshape(xp_as_array(YCoCg, xp=xp), (4, 4, 4, 3), xp=xp)
        xp_assert_close(RGB_to_YCoCg(RGB), YCoCg, atol=TOLERANCE_ABSOLUTE_TESTS)

    @ignore_numpy_errors
    def test_nan_RGB_to_YCoCg(self) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.RGB_to_YCoCg` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        RGB_to_YCoCg(cases)


class TestYCoCg_to_RGB:
    """
    Define :func:`colour.models.rgb.ycocg.YCoCg_to_RGB` definition unit tests
    methods.
    """

    def test_YCoCg_to_RGB(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.ycocg.YCoCg_to_RGB` definition."""

        xp_assert_equal(
            YCoCg_to_RGB(xp_as_array([0.5625, 0.375, 0.1875], xp=xp)),
            [0.75, 0.75, 0.0],
        )

        xp_assert_equal(
            YCoCg_to_RGB(xp_as_array([0.5, -0.25, 0.0], xp=xp)),
            [0.25, 0.5, 0.75],
        )

        xp_assert_equal(
            YCoCg_to_RGB(xp_as_array([0.5625, -0.375, 0.1875], xp=xp)),
            [0.0, 0.75, 0.75],
        )

    def test_n_dimensional_YCoCg_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.YCoCg_to_RGB` definition
        n-dimensional arrays support.
        """

        YCoCg = xp_as_array([0.5625, 0.375, 0.1875], xp=xp)
        RGB = as_ndarray(YCoCg_to_RGB(YCoCg))

        RGB = xp.tile(xp_as_array(RGB, xp=xp), (4,))
        RGB = xp_reshape(xp_as_array(RGB, xp=xp), (4, 3), xp=xp)
        YCoCg = xp.tile(xp_as_array(YCoCg, xp=xp), (4,))
        YCoCg = xp_reshape(xp_as_array(YCoCg, xp=xp), (4, 3), xp=xp)
        xp_assert_close(YCoCg_to_RGB(YCoCg), RGB, atol=TOLERANCE_ABSOLUTE_TESTS)

        RGB = xp.tile(xp_as_array(RGB, xp=xp), (4,))
        RGB = xp_reshape(xp_as_array(RGB, xp=xp), (4, 4, 3), xp=xp)
        YCoCg = xp.tile(xp_as_array(YCoCg, xp=xp), (4,))
        YCoCg = xp_reshape(xp_as_array(YCoCg, xp=xp), (4, 4, 3), xp=xp)
        xp_assert_close(YCoCg_to_RGB(YCoCg), RGB, atol=TOLERANCE_ABSOLUTE_TESTS)

        RGB = xp.tile(xp_as_array(RGB, xp=xp), (4,))
        RGB = xp_reshape(xp_as_array(RGB, xp=xp), (4, 4, 4, 3), xp=xp)
        YCoCg = xp.tile(xp_as_array(YCoCg, xp=xp), (4,))
        YCoCg = xp_reshape(xp_as_array(YCoCg, xp=xp), (4, 4, 4, 3), xp=xp)
        xp_assert_close(YCoCg_to_RGB(YCoCg), RGB, atol=TOLERANCE_ABSOLUTE_TESTS)

    @ignore_numpy_errors
    def test_nan_YCoCg_to_RGB(self) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.YCoCg_to_RGB` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        YCoCg_to_RGB(cases)


class TestOffset_YCgCo_R:
    """
    Define :func:`colour.models.rgb.ycocg.offset_YCgCo_R` definition unit tests
    methods.
    """

    def test_offset_YCgCo_R(self) -> None:
        """Test :func:`colour.models.rgb.ycocg.offset_YCgCo_R` definition."""

        assert offset_YCgCo_R() == 256
        assert offset_YCgCo_R(8, "YCgCo-Re") == 512
        assert offset_YCgCo_R(8, "YCgCo-Ro") == 256
        assert offset_YCgCo_R(12, "YCgCo-Re") == 8192

    def test_raise_exception_offset_YCgCo_R(self) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.offset_YCgCo_R` definition raised
        exception.
        """

        pytest.raises(ValueError, offset_YCgCo_R, 8, "Undefined")


class TestRGB_to_YCgCo_R:
    """
    Define :func:`colour.models.rgb.ycocg.RGB_to_YCgCo_R` definition unit tests
    methods.
    """

    def test_RGB_to_YCgCo_R(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.ycocg.RGB_to_YCgCo_R` definition."""

        RGB = xp_as_array(
            [
                [0, 0, 0],
                [255, 255, 255],
                [255, 128, 0],
                [0, 255, 0],
                [255, 0, 255],
                [13, 200, 77],
            ],
            xp=xp,
        )

        xp_assert_equal(
            RGB_to_YCgCo_R(RGB, bits=8, method="YCgCo-R"),
            [
                [0, 256, 256],
                [255, 256, 256],
                [127, 257, 511],
                [127, 511, 256],
                [127, 1, 256],
                [122, 411, 192],
            ],
        )

        xp_assert_equal(
            RGB_to_YCgCo_R(RGB, bits=8, method="YCgCo-Re"),
            [
                [0, 512, 512],
                [255, 512, 512],
                [127, 513, 767],
                [127, 767, 512],
                [127, 257, 512],
                [122, 667, 448],
            ],
        )

        xp_assert_equal(
            RGB_to_YCgCo_R(RGB, bits=8, method="YCgCo-Ro"),
            [
                [0, 256, 256],
                [255, 256, 256],
                [127, 257, 511],
                [127, 511, 256],
                [127, 1, 256],
                [122, 411, 192],
            ],
        )

    def test_n_dimensional_RGB_to_YCgCo_R(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.RGB_to_YCgCo_R` definition n-dimensional
        support.
        """

        RGB = xp_as_array([255, 128, 0], xp=xp)
        YCgCo = xp_as_array(as_ndarray(RGB_to_YCgCo_R(RGB)), xp=xp)

        RGB = xp.tile(RGB, (6, 1))
        YCgCo = xp.tile(YCgCo, (6, 1))
        xp_assert_equal(RGB_to_YCgCo_R(RGB), YCgCo)

        RGB = xp_reshape(RGB, (2, 3, 3), xp=xp)
        YCgCo = xp_reshape(YCgCo, (2, 3, 3), xp=xp)
        xp_assert_equal(RGB_to_YCgCo_R(RGB), YCgCo)

    def test_raise_exception_RGB_to_YCgCo_R(self) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.RGB_to_YCgCo_R` definition raised
        exception.
        """

        pytest.raises(ValueError, RGB_to_YCgCo_R, [0, 0, 0], 8, "Undefined")


class TestYCgCo_R_to_RGB:
    """
    Define :func:`colour.models.rgb.ycocg.YCgCo_R_to_RGB` definition unit tests
    methods.
    """

    def test_YCgCo_R_to_RGB(self, xp: ModuleType) -> None:
        """Test :func:`colour.models.rgb.ycocg.YCgCo_R_to_RGB` definition."""

        xp_assert_equal(
            YCgCo_R_to_RGB(
                xp_as_array(
                    [
                        [0, 256, 256],
                        [255, 256, 256],
                        [127, 257, 511],
                        [127, 511, 256],
                        [127, 1, 256],
                        [122, 411, 192],
                    ],
                    xp=xp,
                ),
                bits=8,
                method="YCgCo-R",
            ),
            [
                [0, 0, 0],
                [255, 255, 255],
                [255, 128, 0],
                [0, 255, 0],
                [255, 0, 255],
                [13, 200, 77],
            ],
        )

        xp_assert_equal(
            YCgCo_R_to_RGB(
                xp_as_array(
                    [
                        [0, 512, 512],
                        [255, 512, 512],
                        [127, 513, 767],
                        [127, 767, 512],
                        [127, 257, 512],
                        [122, 667, 448],
                    ],
                    xp=xp,
                ),
                bits=8,
                method="YCgCo-Re",
            ),
            [
                [0, 0, 0],
                [255, 255, 255],
                [255, 128, 0],
                [0, 255, 0],
                [255, 0, 255],
                [13, 200, 77],
            ],
        )

        xp_assert_equal(
            YCgCo_R_to_RGB(
                xp_as_array(
                    [
                        [0, 256, 256],
                        [255, 256, 256],
                        [127, 257, 511],
                        [127, 511, 256],
                        [127, 1, 256],
                        [122, 411, 192],
                    ],
                    xp=xp,
                ),
                bits=8,
                method="YCgCo-Ro",
            ),
            [
                [0, 0, 0],
                [255, 255, 255],
                [255, 128, 0],
                [0, 255, 0],
                [255, 0, 255],
                [13, 200, 77],
            ],
        )

    def test_lossless_YCgCo_R_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.YCgCo_R_to_RGB` definition lossless
        reconstruction.
        """

        # The code values must not go through the default float dtype.
        default_dtype = DTYPE_FLOAT_DEFAULT
        for dtype in (np.float16, default_dtype):
            try:
                set_default_float_dtype(dtype)

                for bits in (8, 10, 12, 16):
                    samples = np.linspace(0, 2**bits - 1, 17).astype(int)
                    RGB = np.array([[1, 0, 0], *product(samples, repeat=3)])
                    for method, bits_C in (
                        ("YCgCo-R", bits + 1),
                        ("YCgCo-Re", bits + 2),
                        ("YCgCo-Ro", bits + 1),
                    ):
                        YCgCo = RGB_to_YCgCo_R(xp_as_array(RGB, xp=xp), bits, method)
                        xp_assert_equal(YCgCo_R_to_RGB(YCgCo, bits, method), RGB)

                        YCgCo = as_ndarray(YCgCo)
                        assert np.min(YCgCo) >= 0
                        assert np.max(YCgCo[..., 0]) < 2**bits
                        assert np.max(YCgCo) < 2**bits_C
            finally:
                set_default_float_dtype(default_dtype)

    def test_clip_YCgCo_R_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.YCgCo_R_to_RGB` definition clipping of
        the code values that no *R'G'B'* colour produces.
        """

        xp_assert_equal(
            YCgCo_R_to_RGB(xp_as_array([[255, 511, 511], [0, 0, 0]], xp=xp)),
            [[255, 255, 1], [0, 0, 255]],
        )

    def test_n_dimensional_YCgCo_R_to_RGB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.YCgCo_R_to_RGB` definition n-dimensional
        support.
        """

        YCgCo = xp_as_array([127, 257, 511], xp=xp)
        RGB = xp_as_array(as_ndarray(YCgCo_R_to_RGB(YCgCo)), xp=xp)

        YCgCo = xp.tile(YCgCo, (6, 1))
        RGB = xp.tile(RGB, (6, 1))
        xp_assert_equal(YCgCo_R_to_RGB(YCgCo), RGB)

        YCgCo = xp_reshape(YCgCo, (2, 3, 3), xp=xp)
        RGB = xp_reshape(RGB, (2, 3, 3), xp=xp)
        xp_assert_equal(YCgCo_R_to_RGB(YCgCo), RGB)

    def test_raise_exception_YCgCo_R_to_RGB(self) -> None:
        """
        Test :func:`colour.models.rgb.ycocg.YCgCo_R_to_RGB` definition raised
        exception.
        """

        pytest.raises(ValueError, YCgCo_R_to_RGB, [0, 0, 0], 8, "Undefined")
