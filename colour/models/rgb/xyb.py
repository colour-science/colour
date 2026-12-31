"""
XYB Colourspace
===============

Define the *XYB* colourspace transformations as used by *JPEG XL*:

-   :func:`colour.XYZ_to_XYB`
-   :func:`colour.XYB_to_XYZ`

References
----------
-   :cite:`Alakuijala2019` : Alakuijala, J., van Asseldonk, R., Boukortt, S.,
    Szabadka, Z., Bruse, M., Comsa, I.-M., Firsching, M., Fischbacher, T.,
    Kliuchnikov, E., Gomez, S., Obryk, R., Potempa, K., Rhatushnyak, A.,
    Sneyers, J., Vandervenne, L., Versari, L., & Wassenberg, J.
    (2019). JPEG XL next-generation image compression architecture and coding
    tools. Applications of Digital Image Processing XLII.
    doi:10.1117/12.2529237
-   :cite:`JPEGXLProjectAuthors2025` : JPEG XL Project Authors. (2025).
    opsin_params.h. Retrieved December 31, 2026, from
    https://github.com/libjxl/libjxl/blob/main/lib/jxl/cms/opsin_params.h
"""

from __future__ import annotations

import numpy as np

from colour.hints import (  # noqa: TC001
    Domain1,
    NDArrayFloat,
    Range1,
)
from colour.models.common import Iab_to_XYZ, XYZ_to_Iab
from colour.models.rgb.datasets import RGB_COLOURSPACE_sRGB
from colour.models.rgb.derivation import normalised_primary_matrix
from colour.utilities import array_namespace

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "BIAS_OPSIN_ABSORBANCE_XYB",
    "MATRIX_RGB_TO_LMS_XYB",
    "MATRIX_XYZ_TO_LMS_XYB",
    "MATRIX_LMS_TO_XYZ_XYB",
    "MATRIX_LMS_P_TO_XYB",
    "MATRIX_XYB_TO_LMS_P",
    "XYZ_to_XYB",
    "XYB_to_XYZ",
]

BIAS_OPSIN_ABSORBANCE_XYB: float = 0.0037930732552754493
"""*XYB* colourspace opsin absorbance bias."""

MATRIX_RGB_TO_LMS_XYB: NDArrayFloat = np.array(
    [
        [0.30, 0.622, 0.078],
        [0.23, 0.692, 0.078],
        [0.24342268924547819, 0.20476744424496821, 0.5518098665095536],
    ]
)
"""
Linear *sRGB* colourspace to *XYB* colourspace cone responses matrix, i.e., the
*JPEG XL* opsin absorbance matrix.
"""

MATRIX_XYZ_TO_LMS_XYB: NDArrayFloat = np.matmul(
    MATRIX_RGB_TO_LMS_XYB,
    np.linalg.inv(
        normalised_primary_matrix(
            RGB_COLOURSPACE_sRGB.primaries, RGB_COLOURSPACE_sRGB.whitepoint
        )
    ),
)
"""
*CIE XYZ* tristimulus values to *XYB* colourspace cone responses matrix.

Notes
-----
-   The matrix is computed from the *sRGB* colourspace primaries and whitepoint
    because the rounded matrices of *IEC 61966-2-1:1999* tint the achromatic
    colours, i.e., :math:`X` is not exactly 0 and :math:`B` is not equal to
    :math:`Y`.
"""

MATRIX_LMS_TO_XYZ_XYB: NDArrayFloat = np.linalg.inv(MATRIX_XYZ_TO_LMS_XYB)
"""*XYB* colourspace cone responses to *CIE XYZ* tristimulus values matrix."""

MATRIX_LMS_P_TO_XYB: NDArrayFloat = np.array(
    [
        [0.5, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 1.0],
    ]
)
"""Non-linear cone responses to *XYB* colourspace matrix."""

MATRIX_XYB_TO_LMS_P: NDArrayFloat = np.array(
    [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
)
"""*XYB* colourspace to non-linear cone responses matrix."""

_BIAS_CUBE_ROOT: float = BIAS_OPSIN_ABSORBANCE_XYB ** (1 / 3)


def _lms_to_lms_p(LMS: NDArrayFloat) -> NDArrayFloat:
    """
    Apply the *JPEG XL* biased cube root to the specified cone responses, the
    real cube root is used irrespective of the signed power setting.
    """

    xp = array_namespace(LMS)

    LMS_b = LMS + BIAS_OPSIN_ABSORBANCE_XYB

    return xp.sign(LMS_b) * xp.abs(LMS_b) ** (1 / 3) - _BIAS_CUBE_ROOT


def XYZ_to_XYB(XYZ: Domain1) -> Range1:
    """
    Convert from *CIE XYZ* tristimulus values to *XYB* colourspace.

    Parameters
    ----------
    XYZ
        *CIE XYZ* tristimulus values.

    Returns
    -------
    :class:`numpy.ndarray`
        *XYB* colourspace array.

    Notes
    -----
    +------------+-----------------------+-----------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``XYZ``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    +------------+-----------------------+-----------------+
    | **Range**  | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``XYB``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    -   Input *CIE XYZ* tristimulus values must be adapted to
        *CIE Standard Illuminant D Series* *D65*.
    -   The *JPEG XL* variant is implemented, it differs from that of
        *Butteraugli*. The :math:`B` component is returned as is, i.e., it is
        equal to :math:`Y` for achromatic colours. *JPEG XL* stores
        :math:`B - Y` instead, which is a codestream encoding step and is thus
        not applied here.

    References
    ----------
    :cite:`Alakuijala2019`, :cite:`JPEGXLProjectAuthors2025`

    Examples
    --------
    >>> XYZ = np.array([0.20654008, 0.12197225, 0.05136952])
    >>> XYZ_to_XYB(XYZ)  # doctest: +ELLIPSIS
    array([0.0177670..., 0.3725298..., 0.3678646...])
    """

    return XYZ_to_Iab(
        XYZ,
        _lms_to_lms_p,
        MATRIX_XYZ_TO_LMS_XYB,
        MATRIX_LMS_P_TO_XYB,
    )


def XYB_to_XYZ(XYB: Domain1) -> Range1:
    """
    Convert from *XYB* colourspace to *CIE XYZ* tristimulus values.

    Parameters
    ----------
    XYB
        *XYB* colourspace array.

    Returns
    -------
    :class:`numpy.ndarray`
        *CIE XYZ* tristimulus values.

    Notes
    -----
    +------------+-----------------------+-----------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``XYB``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    +------------+-----------------------+-----------------+
    | **Range**  | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``XYZ``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    References
    ----------
    :cite:`Alakuijala2019`, :cite:`JPEGXLProjectAuthors2025`

    Examples
    --------
    >>> XYB = np.array([0.01776702, 0.37252982, 0.36786461])
    >>> XYB_to_XYZ(XYB)  # doctest: +ELLIPSIS
    array([0.2065400..., 0.1219722..., 0.0513695...])
    """

    return Iab_to_XYZ(
        XYB,
        lambda LMS_p: (LMS_p + _BIAS_CUBE_ROOT) ** 3 - BIAS_OPSIN_ABSORBANCE_XYB,
        MATRIX_XYB_TO_LMS_P,
        MATRIX_LMS_TO_XYZ_XYB,
    )
