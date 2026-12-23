"""Define the unit tests for the :mod:`colour.io.luts.iridas_cube` module."""

from __future__ import annotations

import os
import shutil
import tempfile

from colour.constants import TOLERANCE_ABSOLUTE_TESTS
from colour.hints import cast
from colour.io import LUT1D, LUTSequence, read_LUT_IridasCube, write_LUT_IridasCube
from colour.utilities import xp_assert_close, xp_assert_equal

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "ROOT_LUTS",
    "TestReadLUTIridasCube",
    "TestWriteLUTIridasCube",
]

ROOT_LUTS: str = os.path.join(os.path.dirname(__file__), "resources", "iridas_cube")


class TestReadLUTIridasCube:
    """
    Define :func:`colour.io.luts.iridas_cube.read_LUT_IridasCube` definition
    unit tests methods.
    """

    def test_read_LUT_IridasCube(self) -> None:
        """
        Test :func:`colour.io.luts.iridas_cube.read_LUT_IridasCube`
        definition.
        """

        LUT_1 = read_LUT_IridasCube(
            os.path.join(ROOT_LUTS, "ACES_Proxy_10_to_ACES.cube")
        )

        xp_assert_close(
            LUT_1.table,
            [
                [4.88300000e-04, 4.88300000e-04, 4.88300000e-04],
                [7.71400000e-04, 7.71400000e-04, 7.71400000e-04],
                [1.21900000e-03, 1.21900000e-03, 1.21900000e-03],
                [1.92600000e-03, 1.92600000e-03, 1.92600000e-03],
                [3.04400000e-03, 3.04400000e-03, 3.04400000e-03],
                [4.80900000e-03, 4.80900000e-03, 4.80900000e-03],
                [7.59900000e-03, 7.59900000e-03, 7.59900000e-03],
                [1.20100000e-02, 1.20100000e-02, 1.20100000e-02],
                [1.89700000e-02, 1.89700000e-02, 1.89700000e-02],
                [2.99800000e-02, 2.99800000e-02, 2.99800000e-02],
                [4.73700000e-02, 4.73700000e-02, 4.73700000e-02],
                [7.48400000e-02, 7.48400000e-02, 7.48400000e-02],
                [1.18300000e-01, 1.18300000e-01, 1.18300000e-01],
                [1.86900000e-01, 1.86900000e-01, 1.86900000e-01],
                [2.95200000e-01, 2.95200000e-01, 2.95200000e-01],
                [4.66500000e-01, 4.66500000e-01, 4.66500000e-01],
                [7.37100000e-01, 7.37100000e-01, 7.37100000e-01],
                [1.16500000e00, 1.16500000e00, 1.16500000e00],
                [1.84000000e00, 1.84000000e00, 1.84000000e00],
                [2.90800000e00, 2.90800000e00, 2.90800000e00],
                [4.59500000e00, 4.59500000e00, 4.59500000e00],
                [7.26000000e00, 7.26000000e00, 7.26000000e00],
                [1.14700000e01, 1.14700000e01, 1.14700000e01],
                [1.81300000e01, 1.81300000e01, 1.81300000e01],
                [2.86400000e01, 2.86400000e01, 2.86400000e01],
                [4.52500000e01, 4.52500000e01, 4.52500000e01],
                [7.15100000e01, 7.15100000e01, 7.15100000e01],
                [1.13000000e02, 1.13000000e02, 1.13000000e02],
                [1.78500000e02, 1.78500000e02, 1.78500000e02],
                [2.82100000e02, 2.82100000e02, 2.82100000e02],
                [4.45700000e02, 4.45700000e02, 4.45700000e02],
                [7.04300000e02, 7.04300000e02, 7.04300000e02],
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        assert LUT_1.name == "ACES Proxy 10 to ACES"
        assert LUT_1.dimensions == 2
        xp_assert_equal(LUT_1.domain, [[0, 0, 0], [1, 1, 1]])
        assert LUT_1.size == 32
        assert LUT_1.comments == []

        LUT_2 = read_LUT_IridasCube(os.path.join(ROOT_LUTS, "Demo.cube"))
        assert LUT_2.comments == ["Comments can go anywhere"]
        xp_assert_equal(LUT_2.domain, [[0, 0, 0], [1, 2, 3]])

        LUT_3 = read_LUT_IridasCube(
            os.path.join(ROOT_LUTS, "Three_Dimensional_Table.cube")
        )
        assert LUT_3.dimensions == 3
        assert LUT_3.size == 2


class TestWriteLUTIridasCube:
    """
    Define :func:`colour.io.luts.iridas_cube.write_LUT_IridasCube` definition
    unit tests methods.
    """

    def setup_method(self) -> None:
        """Initialise the common tests attributes."""

        self._temporary_directory = tempfile.mkdtemp()

    def teardown_method(self) -> None:
        """After tests actions."""

        shutil.rmtree(self._temporary_directory)

    def test_write_LUT_IridasCube(self) -> None:
        """
        Test :func:`colour.io.luts.iridas_cube.write_LUT_IridasCube`
        definition.
        """

        LUT_1_r = read_LUT_IridasCube(
            os.path.join(ROOT_LUTS, "ACES_Proxy_10_to_ACES.cube")
        )
        write_LUT_IridasCube(
            LUT_1_r,
            os.path.join(self._temporary_directory, "ACES_Proxy_10_to_ACES.cube"),
        )
        LUT_1_t = read_LUT_IridasCube(
            os.path.join(self._temporary_directory, "ACES_Proxy_10_to_ACES.cube")
        )
        assert LUT_1_r == LUT_1_t

        write_LUT_IridasCube(
            LUTSequence(LUT_1_r),
            os.path.join(self._temporary_directory, "ACES_Proxy_10_to_ACES.cube"),
        )
        assert LUT_1_r == LUT_1_t

        LUT_2_r = read_LUT_IridasCube(os.path.join(ROOT_LUTS, "Demo.cube"))
        write_LUT_IridasCube(
            LUT_2_r, os.path.join(self._temporary_directory, "Demo.cube")
        )
        LUT_2_t = read_LUT_IridasCube(
            os.path.join(self._temporary_directory, "Demo.cube")
        )
        assert LUT_2_r == LUT_2_t
        assert LUT_2_r.comments == LUT_2_t.comments

        LUT_3_r = read_LUT_IridasCube(
            os.path.join(ROOT_LUTS, "Three_Dimensional_Table.cube")
        )
        write_LUT_IridasCube(
            LUT_3_r,
            os.path.join(self._temporary_directory, "Three_Dimensional_Table.cube"),
        )
        LUT_3_t = read_LUT_IridasCube(
            os.path.join(self._temporary_directory, "Three_Dimensional_Table.cube")
        )
        assert LUT_3_r == LUT_3_t

        LUT_4_r = read_LUT_IridasCube(
            os.path.join(ROOT_LUTS, "ACES_Proxy_10_to_ACES.cube")
        )
        write_LUT_IridasCube(
            cast("LUT1D", LUT_4_r.convert(LUT1D, force_conversion=True)),
            os.path.join(self._temporary_directory, "ACES_Proxy_10_to_ACES.cube"),
        )
        LUT_4_t = read_LUT_IridasCube(
            os.path.join(self._temporary_directory, "ACES_Proxy_10_to_ACES.cube")
        )
        assert LUT_4_r == LUT_4_t

    def test_write_lut1d_sequence(self) -> None:
        """Test that a sequence starting with a 1D LUT exports its first LUT."""
        first = LUT1D([0.0, 0.25, 1.0], name="Curve")
        second = LUT1D([1.0, 0.0], name="Invert")
        sequence = LUTSequence(first, second)
        direct_path = os.path.join(self._temporary_directory, "direct.cube")
        sequence_path = os.path.join(self._temporary_directory, "sequence.cube")

        write_LUT_IridasCube(first, direct_path)
        write_LUT_IridasCube(sequence, sequence_path)

        assert read_LUT_IridasCube(sequence_path) == read_LUT_IridasCube(direct_path)
        assert sequence[0] is first
        assert sequence[1] is second
