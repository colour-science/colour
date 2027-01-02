"""
oRGB Colourspace - Bratkova et al. (2009)
=========================================

Define the *oRGB* colourspace transformations:

-   :func:`colour.RGB_to_oRGB`
-   :func:`colour.oRGB_to_RGB`

References
----------
-   :cite:`Bratkova2009` : Bratkova, M., Boulos, S., & Shirley, P. (2009).
    oRGB: A Practical Opponent Color Space for Computer Graphics. IEEE
    Computer Graphics and Applications, 29(1), 42-55.
    doi:10.1109/MCG.2009.13
"""

from __future__ import annotations

import numpy as np

from colour.algebra import vecmul
from colour.hints import (  # noqa: TC001
    Domain1,
    NDArrayFloat,
    Range1,
)
from colour.utilities import (
    array_namespace,
    from_range_1,
    to_domain_1,
    tsplit,
    tstack,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "MATRIX_ORGB_RGB_TO_LCC",
    "MATRIX_ORGB_LCC_TO_RGB",
    "RGB_to_oRGB",
    "oRGB_to_RGB",
]

MATRIX_ORGB_RGB_TO_LCC: NDArrayFloat = np.array(
    [
        [0.2990, 0.5870, 0.1140],
        [0.5000, 0.5000, -1.0000],
        [0.8660, -0.8660, 0.0000],
    ]
)
"""
*R'G'B'* colourspace to *L'C'C'* intermediate colourspace matrix.
"""

MATRIX_ORGB_LCC_TO_RGB: NDArrayFloat = np.linalg.inv(MATRIX_ORGB_RGB_TO_LCC)
"""
*L'C'C'* intermediate colourspace to *R'G'B'* colourspace matrix.
"""


def RGB_to_oRGB(RGB: Domain1) -> Range1:
    """
    Convert from *R'G'B'* colourspace to *oRGB* colourspace.

    Parameters
    ----------
    RGB
        *R'G'B'* colourspace array, i.e., gamma-encoded RGB values such as
        *sRGB*.

    Returns
    -------
    :class:`numpy.ndarray`
        *oRGB* colourspace array with :math:`L'` luma, :math:`C'_{yb}`
        yellow-blue and :math:`C'_{rg}` red-green components.

    Notes
    -----
    +------------+-----------------------+-----------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``RGB``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    +------------+-----------------------+-----------------+
    | **Range**  | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``oRGB``   | 1                     | 1               |
    +------------+-----------------------+-----------------+

    -   The *oRGB* transform operates on non-linear *R'G'B'* values, not on
        linear *RGB* values.
    -   :math:`C'_{yb}` and :math:`C'_{rg}` are in domain [-1, 1] for
        in-gamut colours.

    References
    ----------
    :cite:`Bratkova2009`

    Examples
    --------
    >>> RGB = np.array([0.45620519, 0.03081071, 0.04091952])
    >>> RGB_to_oRGB(RGB)  # doctest: +ELLIPSIS
    array([ 0.1591560..., -0.0065620...,  0.4203705...])
    """

    RGB = to_domain_1(RGB)

    xp = array_namespace(RGB)

    L, C_1, C_2 = tsplit(vecmul(MATRIX_ORGB_RGB_TO_LCC, RGB))

    theta = xp.atan2(C_2, C_1)
    theta_abs = xp.abs(theta)
    theta_o_abs = xp.where(
        theta_abs < np.pi / 3,
        3 / 2 * theta_abs,
        np.pi / 2 + 3 / 4 * (theta_abs - np.pi / 3),
    )
    theta_o = xp.where(theta < 0, -theta_o_abs, theta_o_abs)

    delta = theta_o - theta
    cos_delta = xp.cos(delta)
    sin_delta = xp.sin(delta)

    C_yb = cos_delta * C_1 - sin_delta * C_2
    C_rg = sin_delta * C_1 + cos_delta * C_2

    return from_range_1(tstack([L, C_yb, C_rg]))


def oRGB_to_RGB(oRGB: Domain1) -> Range1:
    """
    Convert from *oRGB* colourspace to *R'G'B'* colourspace.

    Parameters
    ----------
    oRGB
        *oRGB* colourspace array with :math:`L'` luma, :math:`C'_{yb}`
        yellow-blue and :math:`C'_{rg}` red-green components.

    Returns
    -------
    :class:`numpy.ndarray`
        *R'G'B'* colourspace array, i.e., gamma-encoded RGB values such as
        *sRGB*.

    Notes
    -----
    +------------+-----------------------+-----------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``oRGB``   | 1                     | 1               |
    +------------+-----------------------+-----------------+

    +------------+-----------------------+-----------------+
    | **Range**  | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``RGB``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    -   The *oRGB* transform operates on non-linear *R'G'B'* values, not on
        linear *RGB* values.

    References
    ----------
    :cite:`Bratkova2009`

    Examples
    --------
    >>> oRGB = np.array([0.15915606, -0.00656202, 0.42037055])
    >>> oRGB_to_RGB(oRGB)  # doctest: +ELLIPSIS
    array([0.4562051..., 0.0308107..., 0.0409195...])
    """

    oRGB = to_domain_1(oRGB)

    xp = array_namespace(oRGB)

    L, C_yb, C_rg = tsplit(oRGB)

    theta_o = xp.atan2(C_rg, C_yb)
    theta_o_abs = xp.abs(theta_o)
    theta_abs = xp.where(
        theta_o_abs < np.pi / 2,
        2 / 3 * theta_o_abs,
        np.pi / 3 + 4 / 3 * (theta_o_abs - np.pi / 2),
    )
    theta = xp.where(theta_o < 0, -theta_abs, theta_abs)

    delta = theta - theta_o
    cos_delta = xp.cos(delta)
    sin_delta = xp.sin(delta)

    C_1 = cos_delta * C_yb - sin_delta * C_rg
    C_2 = sin_delta * C_yb + cos_delta * C_rg

    RGB = vecmul(MATRIX_ORGB_LCC_TO_RGB, tstack([L, C_1, C_2]))

    return from_range_1(RGB)
