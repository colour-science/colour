"""
Okhsl and Okhsv Colourspaces
============================

Define the *Okhsl* and *Okhsv* colourspaces transformations:

-   :func:`colour.Oklab_to_Okhsl`
-   :func:`colour.Okhsl_to_Oklab`
-   :func:`colour.Oklab_to_Okhsv`
-   :func:`colour.Okhsv_to_Oklab`

References
----------
-   :cite:`Ottosson2021` : Ottosson, B. (2021). Okhsv and Okhsl - Two new color
    spaces for color picking. Retrieved December 31, 2026, from
    https://bottosson.github.io/posts/colorpicker/
"""

from __future__ import annotations

import typing

import numpy as np

from colour.algebra import sdiv, sdiv_mode, spow, vecmul

if typing.TYPE_CHECKING:
    from colour.hints import Tuple

from colour.hints import (  # noqa: TC001
    Domain1,
    NDArrayFloat,
    Range1,
)
from colour.models.oklab import MATRIX_2_LAB_TO_LMS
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
    "MATRIX_OKLAB_LMS_TO_sRGB",
    "Oklab_to_Okhsl",
    "Okhsl_to_Oklab",
    "Oklab_to_Okhsv",
    "Okhsv_to_Oklab",
]

MATRIX_OKLAB_LMS_TO_sRGB: NDArrayFloat = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ]
)
"""
*Oklab* colourspace normalised cone responses to linear *sRGB* colourspace
matrix.
"""

_K_1: float = 0.206
_K_2: float = 0.03
_K_3: float = (1 + _K_1) / (1 + _K_2)

_S_0: float = 0.5
"""Saturation of the *Okhsv* colourspace triangle at the origin."""

_MIDDLE: float = 0.8
"""*Okhsl* colourspace saturation at which the middle chroma is reached."""


def _toe(x: NDArrayFloat) -> NDArrayFloat:
    """Return the *Oklab* lightness :math:`L` as the :math:`L_r` estimate."""

    xp = array_namespace(x)

    y = _K_3 * x - _K_1

    return 0.5 * (y + xp.sqrt(y * y + 4 * _K_2 * _K_3 * x))


def _toe_inverse(x: NDArrayFloat) -> NDArrayFloat:
    """Return the :math:`L_r` lightness estimate as *Oklab* lightness."""

    return (x * x + _K_1 * x) / (_K_3 * (x + _K_2))


def _hue_components(
    a: NDArrayFloat, b: NDArrayFloat
) -> Tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat]:
    """
    Return the chroma, the normalised :math:`a` and :math:`b` components and
    the hue in range [0, 1]. Achromatic colours are given a hue of 0.
    """

    xp = array_namespace(a)

    achromatic = (a == 0) & (b == 0)
    a = xp.where(achromatic, 1.0, a)

    C = xp.sqrt(a * a + b * b)
    H = 0.5 + 0.5 * xp.atan2(-b, -a) / np.pi

    return (
        xp.where(achromatic, 0.0, C),
        a / C,
        b / C,
        xp.where(achromatic, 0.0, H),
    )


def _cone_response_slopes(a: NDArrayFloat, b: NDArrayFloat) -> NDArrayFloat:
    """
    Return the derivatives of the non-linear cone responses with respect to
    chroma.
    """

    xp = array_namespace(a)

    return vecmul(MATRIX_2_LAB_TO_LMS, tstack([xp.zeros_like(a), a, b]))


def _Oklab_to_linear_sRGB(
    L: NDArrayFloat, a: NDArrayFloat, b: NDArrayFloat
) -> NDArrayFloat:
    """Convert from *Oklab* colourspace to linear *sRGB* colourspace."""

    return vecmul(
        MATRIX_OKLAB_LMS_TO_sRGB,
        vecmul(MATRIX_2_LAB_TO_LMS, tstack([L, a, b])) ** 3,
    )


def _maximum_saturation(a: NDArrayFloat, b: NDArrayFloat) -> NDArrayFloat:
    """
    Return the maximum saturation :math:`S = C / L` fitting in the *sRGB*
    colourspace gamut for the given hue.
    """

    xp = array_namespace(a)

    # The maximum is reached when one of the *RGB* components goes below zero,
    # the coefficients depend on which one does first.
    is_red = -1.88170328 * a - 0.80936493 * b > 1
    is_green = 1.81444104 * a - 1.19445276 * b > 1

    def select(red: float, green: float, blue: float) -> NDArrayFloat:
        """Select the coefficient for the limiting component."""

        return xp.where(
            is_red,
            xp.full_like(a, red),
            xp.where(is_green, xp.full_like(a, green), xp.full_like(a, blue)),
        )

    S = (
        select(1.19086277, 0.73956515, 1.35733652)
        + select(1.76576728, -0.45954404, -0.00915799) * a
        + select(0.59662641, 0.08285427, -1.15130210) * b
        + select(0.75515197, 0.12541070, -0.50559606) * a * a
        + select(0.56771245, 0.14503204, 0.00692167) * a * b
    )

    w = tstack([select(*MATRIX_OKLAB_LMS_TO_sRGB[..., i].tolist()) for i in range(3)])

    # The polynomial approximation is refined with one step of Halley's method.
    k = _cone_response_slopes(a, b)
    LMS_p = 1 + S[..., None] * k

    f = xp.sum(w * LMS_p**3, axis=-1)
    f_1 = xp.sum(w * 3 * k * LMS_p**2, axis=-1)
    f_2 = xp.sum(w * 6 * k**2 * LMS_p, axis=-1)

    return S - f * f_1 / (f_1 * f_1 - 0.5 * f * f_2)


def _cusp(a: NDArrayFloat, b: NDArrayFloat) -> Tuple[NDArrayFloat, NDArrayFloat]:
    """
    Return the lightness and chroma of the *sRGB* colourspace gamut cusp for
    the given hue.
    """

    xp = array_namespace(a)

    S = _maximum_saturation(a, b)
    RGB = _Oklab_to_linear_sRGB(xp.ones_like(a), S * a, S * b)
    L = spow(1 / xp.max(RGB, axis=-1), 1 / 3)

    return L, L * S


def _maximum_chroma(
    L: NDArrayFloat,
    a: NDArrayFloat,
    b: NDArrayFloat,
    L_cusp: NDArrayFloat,
    C_cusp: NDArrayFloat,
) -> NDArrayFloat:
    """
    Return the maximum chroma fitting in the *sRGB* colourspace gamut for the
    given lightness and hue.
    """

    xp = array_namespace(L)

    C_lower = C_cusp * L / L_cusp

    # The upper half of the gamut is concave: The intersection with the
    # triangle is refined with one step of Halley's method.
    C_upper = C_cusp * (L - 1) / (L_cusp - 1)

    k = _cone_response_slopes(a, b)
    LMS_p = L[..., None] + C_upper[..., None] * k

    f = vecmul(MATRIX_OKLAB_LMS_TO_sRGB, LMS_p**3) - 1
    f_1 = vecmul(MATRIX_OKLAB_LMS_TO_sRGB, 3 * k * LMS_p**2)
    f_2 = vecmul(MATRIX_OKLAB_LMS_TO_sRGB, 6 * k**2 * LMS_p)

    u = f_1 / (f_1 * f_1 - 0.5 * f * f_2)
    # Components for which the step is negative are not limiting.
    t = xp.where(u >= 0, -f * u, xp.full_like(u, np.finfo(np.float32).max))

    return xp.where(L_cusp >= L, C_lower, C_upper + xp.min(t, axis=-1))


def _chroma_anchors(
    L: NDArrayFloat, a: NDArrayFloat, b: NDArrayFloat
) -> Tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat]:
    """
    Return the :math:`C_0`, :math:`C_{mid}` and :math:`C_{max}` chroma values
    that the *Okhsl* colourspace saturation is interpolated with.
    """

    xp = array_namespace(L)

    L_cusp, C_cusp = _cusp(a, b)

    C_max = _maximum_chroma(L, a, b, L_cusp, C_cusp)

    # Compensation for the curved part of the gamut.
    k = C_max / xp.minimum(L * C_cusp / L_cusp, (1 - L) * C_cusp / (1 - L_cusp))

    # Smooth approximation of the location of the cusp.
    S_mid = 0.11516993 + 1 / (
        7.44778970
        + 4.15901240 * b
        + a
        * (
            -2.19557347
            + 1.75198401 * b
            + a
            * (
                -2.13704948
                - 10.02301043 * b
                + a * (-4.24894561 + 5.38770819 * b + 4.69891013 * a)
            )
        )
    )
    T_mid = 0.11239642 + 1 / (
        1.61320320
        - 0.68124379 * b
        + a
        * (
            0.40370612
            + 0.90148123 * b
            + a
            * (
                -0.27087943
                + 0.61223990 * b
                + a * (0.00299215 - 0.45399568 * b - 0.14661872 * a)
            )
        )
    )

    # Soft minimum of the triangle sides.
    C_a = L * S_mid
    C_b = (1 - L) * T_mid
    C_mid = 0.9 * k * xp.sqrt(xp.sqrt(1 / (1 / C_a**4 + 1 / C_b**4)))

    C_a = L * 0.4
    C_b = (1 - L) * 0.8
    C_0 = xp.sqrt(1 / (1 / C_a**2 + 1 / C_b**2))

    return C_0, C_mid, C_max


def _okhsv_triangle(
    a: NDArrayFloat, b: NDArrayFloat
) -> Tuple[NDArrayFloat, NDArrayFloat]:
    """
    Return the :math:`T_{max}` and :math:`k` parameters of the *Okhsv*
    colourspace triangle for the given hue.
    """

    L_cusp, C_cusp = _cusp(a, b)

    return C_cusp / (1 - L_cusp), 1 - _S_0 * L_cusp / C_cusp


def _okhsv_scale(
    L_v: NDArrayFloat, C_v: NDArrayFloat, a: NDArrayFloat, b: NDArrayFloat
) -> NDArrayFloat:
    """
    Return the scale compensating for the toe and the curved upper part of the
    gamut in the *Okhsv* colourspace.
    """

    xp = array_namespace(L_v)

    L_vt = _toe_inverse(L_v)

    with sdiv_mode():
        C_vt = C_v * sdiv(L_vt, L_v)
        RGB = _Oklab_to_linear_sRGB(L_vt, a * C_vt, b * C_vt)
        maximum = xp.max(RGB, axis=-1)

        return spow(sdiv(1, xp.where(maximum > 0, maximum, 0.0)), 1 / 3)


def Oklab_to_Okhsl(Lab: Domain1) -> Range1:
    """
    Convert from *Oklab* colourspace to *Okhsl* colourspace.

    Parameters
    ----------
    Lab
        *Oklab* colourspace array.

    Returns
    -------
    :class:`numpy.ndarray`
        *Okhsl* colourspace array.

    Notes
    -----
    +------------+-----------------------+-----------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``Lab``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    +------------+-----------------------+-----------------+
    | **Range**  | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``HSL``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    -   The *Okhsl* colourspace is defined relatively to the *sRGB*
        colourspace gamut: The saturation :math:`S` of colours outside of that
        gamut is not meaningful.
    -   The saturation :math:`S` is set to 0 when the lightness :math:`L` is
        not in range ]0, 1[, i.e., for black and white, as the gamut has no
        chroma extent there.

    References
    ----------
    :cite:`Ottosson2021`

    Examples
    --------
    >>> Lab = np.array([0.51634019, 0.15469500, 0.06289579])
    >>> Oklab_to_Okhsl(Lab)  # doctest: +ELLIPSIS
    array([0.0614601..., 0.8308454..., 0.4398078...])
    """

    L, a, b = tsplit(to_domain_1(Lab))

    xp = array_namespace(L)

    C, a, b, H = _hue_components(a, b)

    has_chroma = (L > 0) & (L < 1)
    L_c = xp.where(has_chroma, L, 0.5)

    C_0, C_mid, C_max = _chroma_anchors(L_c, a, b)

    k_1 = _MIDDLE * C_0
    k_2 = 1 - k_1 / C_mid
    S_lower = _MIDDLE * C / (k_1 + k_2 * C)

    k_1 = (1 - _MIDDLE) * (C_mid / _MIDDLE) ** 2 / C_0
    k_2 = 1 - k_1 / (C_max - C_mid)
    S_upper = _MIDDLE + (1 - _MIDDLE) * (C - C_mid) / (k_1 + k_2 * (C - C_mid))

    S = xp.where(C_mid > C, S_lower, S_upper)
    S = xp.where(has_chroma, S, 0.0)

    return from_range_1(tstack([H, S, _toe(L)]))


def Okhsl_to_Oklab(HSL: Domain1) -> Range1:
    """
    Convert from *Okhsl* colourspace to *Oklab* colourspace.

    Parameters
    ----------
    HSL
        *Okhsl* colourspace array.

    Returns
    -------
    :class:`numpy.ndarray`
        *Oklab* colourspace array.

    Notes
    -----
    +------------+-----------------------+-----------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``HSL``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    +------------+-----------------------+-----------------+
    | **Range**  | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``Lab``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    References
    ----------
    :cite:`Ottosson2021`

    Examples
    --------
    >>> HSL = np.array([0.06146012, 0.83084546, 0.43980783])
    >>> Okhsl_to_Oklab(HSL)  # doctest: +ELLIPSIS
    array([0.5163401..., 0.154695..., 0.0628957...])
    """

    H, S, L_r = tsplit(to_domain_1(HSL))

    xp = array_namespace(H)

    a = xp.cos(2 * np.pi * H)
    b = xp.sin(2 * np.pi * H)
    L = _toe_inverse(L_r)

    has_chroma = (L_r > 0) & (L_r < 1)
    L_c = xp.where(has_chroma, L, 0.5)

    C_0, C_mid, C_max = _chroma_anchors(L_c, a, b)

    t = S / _MIDDLE
    k_1 = _MIDDLE * C_0
    k_2 = 1 - k_1 / C_mid
    C_lower = t * k_1 / (1 - k_2 * t)

    t = (S - _MIDDLE) / (1 - _MIDDLE)
    k_1 = (1 - _MIDDLE) * (C_mid / _MIDDLE) ** 2 / C_0
    k_2 = 1 - k_1 / (C_max - C_mid)
    C_upper = C_mid + t * k_1 / (1 - k_2 * t)

    C = xp.where(S < _MIDDLE, C_lower, C_upper)
    C = xp.where(has_chroma, C, 0.0)

    return from_range_1(tstack([L, C * a, C * b]))


def Oklab_to_Okhsv(Lab: Domain1) -> Range1:
    """
    Convert from *Oklab* colourspace to *Okhsv* colourspace.

    Parameters
    ----------
    Lab
        *Oklab* colourspace array.

    Returns
    -------
    :class:`numpy.ndarray`
        *Okhsv* colourspace array.

    Notes
    -----
    +------------+-----------------------+-----------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``Lab``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    +------------+-----------------------+-----------------+
    | **Range**  | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``HSV``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    -   The *Okhsv* colourspace is defined relatively to the *sRGB*
        colourspace gamut: The saturation :math:`S` and value :math:`V` of
        colours outside of that gamut are not in range [0, 1].

    References
    ----------
    :cite:`Ottosson2021`

    Examples
    --------
    >>> Lab = np.array([0.51634019, 0.15469500, 0.06289579])
    >>> Oklab_to_Okhsv(Lab)  # doctest: +ELLIPSIS
    array([0.0614601..., 0.8495011..., 0.7168651...])
    """

    L, a, b = tsplit(to_domain_1(Lab))

    C, a, b, H = _hue_components(a, b)

    T_max, k = _okhsv_triangle(a, b)

    with sdiv_mode():
        t = sdiv(T_max, C + L * T_max)
        L_v = t * L
        C_v = t * C

        L_r = _toe(sdiv(L, _okhsv_scale(L_v, C_v, a, b)))

        V = sdiv(L_r, L_v)

    S = (_S_0 + T_max) * C_v / (T_max * _S_0 + T_max * k * C_v)

    return from_range_1(tstack([H, S, V]))


def Okhsv_to_Oklab(HSV: Domain1) -> Range1:
    """
    Convert from *Okhsv* colourspace to *Oklab* colourspace.

    Parameters
    ----------
    HSV
        *Okhsv* colourspace array.

    Returns
    -------
    :class:`numpy.ndarray`
        *Oklab* colourspace array.

    Notes
    -----
    +------------+-----------------------+-----------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``HSV``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    +------------+-----------------------+-----------------+
    | **Range**  | **Scale - Reference** | **Scale - 1**   |
    +============+=======================+=================+
    | ``Lab``    | 1                     | 1               |
    +------------+-----------------------+-----------------+

    References
    ----------
    :cite:`Ottosson2021`

    Examples
    --------
    >>> HSV = np.array([0.06146012, 0.84950111, 0.71686519])
    >>> Okhsv_to_Oklab(HSV)  # doctest: +ELLIPSIS
    array([0.5163401..., 0.154695..., 0.0628957...])
    """

    H, S, V = tsplit(to_domain_1(HSV))

    xp = array_namespace(H)

    a = xp.cos(2 * np.pi * H)
    b = xp.sin(2 * np.pi * H)

    T_max, k = _okhsv_triangle(a, b)

    # Lightness and chroma as if the gamut was a perfect triangle.
    d = _S_0 + T_max - T_max * k * S
    L_v = 1 - S * _S_0 / d
    C_v = S * T_max * _S_0 / d

    L = _toe_inverse(V * L_v) * _okhsv_scale(L_v, C_v, a, b)

    with sdiv_mode():
        C = L * sdiv(C_v, L_v)

    return from_range_1(tstack([L, C * a, C * b]))
