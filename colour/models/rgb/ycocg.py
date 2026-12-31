"""
YCoCg Colour Encoding
=====================

Define the *YCoCg* and reversible *YCgCo-R* colour encodings related
transformations:

-   :func:`colour.RGB_to_YCoCg`
-   :func:`colour.YCoCg_to_RGB`
-   :attr:`colour.models.YCGCO_R_METHODS`
-   :func:`colour.RGB_to_YCgCo_R`
-   :func:`colour.YCgCo_R_to_RGB`

References
----------
-   :cite:`InternationalTelecommunicationUnion2024` : International
    Telecommunication Union. (2024). Recommendation ITU-T H.273 (V4) -
    Coding-independent code points for video signal type identification.
    https://www.itu.int/rec/T-REC-H.273-202407-I/en
-   :cite:`Malvar2003` : Malvar, H., & Sullivan, G. (2003). YCoCg-R: A Color
    Space with RGB Reversibility and Low Dynamic Range.
    https://www.microsoft.com/en-us/research/wp-content/uploads/2016/06/\
Malvar_Sullivan_YCoCg-R_JVT-I014r3-2.pdf
"""

from __future__ import annotations

import typing

import numpy as np

from colour.algebra import vecmul

if typing.TYPE_CHECKING:
    from colour.hints import ArrayLike, Literal, NDArrayFloat, NDArrayInt

from colour.utilities import (
    array_namespace,
    tsplit,
    tstack,
    validate_method,
)
from colour.utilities.documentation import DocstringTuple, is_documentation_building

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Development"

__all__ = [
    "MATRIX_RGB_TO_YCOCG",
    "MATRIX_YCOCG_TO_RGB",
    "RGB_to_YCoCg",
    "YCoCg_to_RGB",
    "YCGCO_R_METHODS",
    "offset_YCgCo_R",
    "RGB_to_YCgCo_R",
    "YCgCo_R_to_RGB",
]

MATRIX_RGB_TO_YCOCG: NDArrayFloat = np.array(
    [
        [1 / 4, 1 / 2, 1 / 4],
        [1 / 2, 0, -1 / 2],
        [-1 / 4, 1 / 2, -1 / 4],
    ]
)
"""*R'G'B'* colourspace to *YCoCg* colour encoding matrix."""

MATRIX_YCOCG_TO_RGB: NDArrayFloat = np.array(
    [
        [1, 1, -1],
        [1, 0, 1],
        [1, -1, -1],
    ]
)
"""*YCoCg* colour encoding to *R'G'B'* colourspace matrix."""


def RGB_to_YCoCg(RGB: ArrayLike) -> NDArrayFloat:
    """
    Convert an array of *R'G'B'* values to the corresponding *YCoCg* colour
    encoding values array.

    Parameters
    ----------
    RGB
        Input *R'G'B'* array.

    Returns
    -------
    :class:`numpy.ndarray`
        *YCoCg* colour encoding array.

    References
    ----------
    :cite:`Malvar2003`

    Examples
    --------
    >>> RGB_to_YCoCg(np.array([1.0, 1.0, 1.0]))
    array([1., 0., 0.])
    >>> RGB_to_YCoCg(np.array([0.75, 0.5, 0.5]))
    array([ 0.5625,  0.125 , -0.0625])
    """

    return vecmul(MATRIX_RGB_TO_YCOCG, RGB)


def YCoCg_to_RGB(YCoCg: ArrayLike) -> NDArrayFloat:
    """
    Convert an array of *YCoCg* colour encoding values to the corresponding
    *R'G'B'* values array.

    Parameters
    ----------
    YCoCg
        *YCoCg* colour encoding array.

    Returns
    -------
    :class:`numpy.ndarray`
        Output *R'G'B'* array.

    References
    ----------
    :cite:`Malvar2003`

    Examples
    --------
    >>> YCoCg_to_RGB(np.array([1.0, 0.0, 0.0]))
    array([1., 1., 1.])
    >>> YCoCg_to_RGB(np.array([0.5625, 0.125, -0.0625]))
    array([0.75, 0.5 , 0.5 ])
    """

    return vecmul(MATRIX_YCOCG_TO_RGB, YCoCg)


YCGCO_R_METHODS: tuple = ("YCgCo-R", "YCgCo-Re", "YCgCo-Ro")
if is_documentation_building():  # pragma: no cover
    YCGCO_R_METHODS = DocstringTuple(YCGCO_R_METHODS)
    YCGCO_R_METHODS.__doc__ = """
Supported reversible *YCgCo-R* colour encoding variants.

References
----------
:cite:`InternationalTelecommunicationUnion2024`
"""


def offset_YCgCo_R(
    bits: int = 8,
    method: Literal["YCgCo-R", "YCgCo-Re", "YCgCo-Ro"] | str = "YCgCo-R",
) -> int:
    """
    Compute the *YCgCo-R* colour encoding :math:`C_g` and :math:`C_o` offset
    for the specified *R'G'B'* bit-depth and variant.

    Parameters
    ----------
    bits
        *R'G'B'* integer code values bit-depth.
    method
        *YCgCo-R* variant, see :func:`colour.RGB_to_YCgCo_R` definition.

    Returns
    -------
    :class:`int`
        *YCgCo-R* colour encoding :math:`C_g` and :math:`C_o` offset.

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2024`

    Examples
    --------
    >>> offset_YCgCo_R()
    256
    >>> offset_YCgCo_R(bits=8, method="YCgCo-Re")
    512
    """

    method = validate_method(method, YCGCO_R_METHODS)

    return 1 << (bits + (1 if method == "ycgco-re" else 0))


def RGB_to_YCgCo_R(
    RGB: ArrayLike,
    bits: int = 8,
    method: Literal["YCgCo-R", "YCgCo-Re", "YCgCo-Ro"] | str = "YCgCo-R",
) -> NDArrayInt:
    """
    Convert an array of *R'G'B'* integer code values to the corresponding
    reversible *YCgCo-R* colour encoding integer code values array.

    Parameters
    ----------
    RGB
        Input *R'G'B'* integer code values array.
    bits
        *R'G'B'* integer code values bit-depth.
    method
        *YCgCo-R* variant, it defines the bit-depth of the output:

        -   *YCgCo-R*: :math:`Y` uses ``bits`` bits while :math:`C_g` and
            :math:`C_o` use ``bits + 1`` bits.
        -   *YCgCo-Re*: All the components use ``bits + 2`` bits, i.e., an even
            number of bits is added.
        -   *YCgCo-Ro*: All the components use ``bits + 1`` bits, i.e., an odd
            number of bits is added.

    Returns
    -------
    :class:`numpy.ndarray`
        *YCgCo-R* colour encoding integer code values array, ordered as
        :math:`Y`, :math:`C_g` and :math:`C_o`.

    Notes
    -----
    -   The conversion is lossless: :func:`colour.YCgCo_R_to_RGB` definition
        returns the exact input *R'G'B'* integer code values.
    -   The components are ordered as per
        :cite:`InternationalTelecommunicationUnion2024`, unlike those of
        :func:`colour.RGB_to_YCoCg` definition.
    -   :math:`C_g` and :math:`C_o` are offset by half of their code value
        range. *YCgCo-R* and *YCgCo-Ro* thus produce the same code values and
        only differ by the bit-depth that :math:`Y` is stored with.

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2024`, :cite:`Malvar2003`

    Examples
    --------
    >>> RGB_to_YCgCo_R(np.array([255, 128, 0]))
    array([127, 257, 511])
    >>> RGB_to_YCgCo_R(np.array([255, 128, 0]), method="YCgCo-Re")
    array([127, 513, 767])
    """

    offset = offset_YCgCo_R(bits, method)

    R, G, B = tsplit(RGB, dtype=np.int64)

    C_o = R - B
    t = B + (C_o >> 1)
    C_g = G - t
    Y = t + (C_g >> 1)

    return tstack([Y, C_g + offset, C_o + offset], dtype=np.int64)


def YCgCo_R_to_RGB(
    YCgCo: ArrayLike,
    bits: int = 8,
    method: Literal["YCgCo-R", "YCgCo-Re", "YCgCo-Ro"] | str = "YCgCo-R",
) -> NDArrayInt:
    """
    Convert an array of reversible *YCgCo-R* colour encoding integer code
    values to the corresponding *R'G'B'* integer code values array.

    Parameters
    ----------
    YCgCo
        *YCgCo-R* colour encoding integer code values array, ordered as
        :math:`Y`, :math:`C_g` and :math:`C_o`.
    bits
        *R'G'B'* integer code values bit-depth.
    method
        *YCgCo-R* variant, see :func:`colour.RGB_to_YCgCo_R` definition.

    Returns
    -------
    :class:`numpy.ndarray`
        Output *R'G'B'* integer code values array, clipped to range
        [0, 2**bits - 1].

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2024`, :cite:`Malvar2003`

    Examples
    --------
    >>> YCgCo_R_to_RGB(np.array([127, 257, 511]))
    array([255, 128,   0])
    >>> YCgCo_R_to_RGB(np.array([127, 513, 767]), method="YCgCo-Re")
    array([255, 128,   0])
    """

    offset = offset_YCgCo_R(bits, method)

    Y, C_g, C_o = tsplit(YCgCo, dtype=np.int64)

    C_g = C_g - offset
    C_o = C_o - offset

    xp = array_namespace(Y)

    maximum = 2**bits - 1

    t = Y - (C_g >> 1)
    G = xp.clip(t + C_g, 0, maximum)
    B = xp.clip(t - (C_o >> 1), 0, maximum)
    R = xp.clip(B + C_o, 0, maximum)

    return tstack([R, G, B], dtype=np.int64)
