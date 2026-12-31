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

from colour.algebra import spow
from colour.hints import (  # noqa: TC001
    Domain1,
    NDArrayFloat,
    Range1,
)
from colour.models.common import Iab_to_XYZ, XYZ_to_Iab
from colour.models.rgb.datasets import RGB_COLOURSPACE_sRGB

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
    MATRIX_RGB_TO_LMS_XYB, RGB_COLOURSPACE_sRGB.matrix_XYZ_to_RGB
)
"""*CIE XYZ* tristimulus values to *XYB* colourspace cone responses matrix."""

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
        *Butteraugli*. *JPEG XL* codes the :math:`B` component relatively to
        :math:`Y` as part of the chroma from luma prediction, i.e.,
        :math:`B - Y` is 0 for achromatic colours. The prediction is not part
        of the colourspace and is thus not applied here.

    References
    ----------
    :cite:`Alakuijala2019`, :cite:`JPEGXLProjectAuthors2025`

    Examples
    --------
    >>> XYZ = np.array([0.20654008, 0.12197225, 0.05136952])
    >>> XYZ_to_XYB(XYZ)  # doctest: +ELLIPSIS
    array([0.0177613..., 0.3725518..., 0.3678694...])
    """

    return XYZ_to_Iab(
        XYZ,
        lambda LMS: spow(LMS + BIAS_OPSIN_ABSORBANCE_XYB, 1 / 3) - _BIAS_CUBE_ROOT,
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
    >>> XYB = np.array([0.01776132, 0.37255189, 0.36786943])
    >>> XYB_to_XYZ(XYB)  # doctest: +ELLIPSIS
    array([0.2065400..., 0.1219722..., 0.0513695...])
    """

    return Iab_to_XYZ(
        XYB,
        lambda LMS_p: spow(LMS_p + _BIAS_CUBE_ROOT, 3) - BIAS_OPSIN_ABSORBANCE_XYB,
        MATRIX_XYB_TO_LMS_P,
        MATRIX_LMS_TO_XYZ_XYB,
    )
