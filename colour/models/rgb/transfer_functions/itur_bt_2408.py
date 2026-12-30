"""
ITU-R BT.2408
=============

Define the *ITU-R BT.2408* electrical-electrical transfer function (EETF) and
its inverse:

-   :func:`colour.models.eetf_BT2408`
-   :func:`colour.models.eetf_inverse_BT2408`

References
----------
-   :cite:`InternationalTelecommunicationUnion2026` : International
    Telecommunication Union. (2026). Report ITU-R BT.2408-9 - Guidelines for
    operational practices in high dynamic range television production.
    https://www.itu.int/dms_pub/itu-r/opb/rep/\
R-REP-BT.2408-9-2026-PDF-E.pdf
"""

from __future__ import annotations

import typing

import numpy as np

from colour.algebra import Extrapolator, LinearInterpolator, spow
from colour.models.rgb.transfer_functions import eotf_inverse_ST2084

if typing.TYPE_CHECKING:
    from colour.hints import ArrayLike, NDArrayFloat

from colour.utilities import (
    array_namespace,
    as_float,
    as_float_array,
    xp_as_float_array,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "eetf_BT2408",
    "eetf_inverse_BT2408",
]


def eetf_BT2408(
    E_p: ArrayLike,
    L_B: float = 0,
    L_W: float = 10000,
    L_min: float = 0,
    L_max: float = 1000,
) -> NDArrayFloat:
    """
    Apply the *ITU-R BT.2408* electrical-electrical transfer function (EETF)
    that maps a *PQ* signal to a display with a lower dynamic range.

    The signal is unchanged up to a knee, above which a *Hermite* spline
    compresses it to the peak luminance of the target display. The black level
    is lifted to that of the target display.

    Parameters
    ----------
    E_p
        *PQ* signal :math:`E'` to map, i.e., :math:`I`, :math:`Y'`,
        :math:`R'`, :math:`G'` or :math:`B'` component.
    L_B
        Mastering display black luminance :math:`L_B` in :math:`cd/m^2`.
    L_W
        Mastering display peak white luminance :math:`L_W` in
        :math:`cd/m^2`.
    L_min
        Target display minimum luminance :math:`L_{min}` in :math:`cd/m^2`,
        including ambient.
    L_max
        Target display maximum luminance :math:`L_{max}` in :math:`cd/m^2`,
        including ambient.

    Returns
    -------
    :class:`numpy.ndarray`
        Target display *PQ* signal :math:`E_4`.

    Notes
    -----
    -   The defaults for ``L_B`` and ``L_W`` are those given by
        *ITU-R BT.2408* for a mastering display with unknown luminances.
    -   *ITU-R BT.2408* only defines the function for a signal between the
        mastering display black and peak white luminances, i.e., ``L_B`` and
        ``L_W``. The signal is not clipped to that range.
    -   The signal is not compressed if the peak luminance of the target
        display is greater than or equal to that of the mastering display.
    -   When the black level is lifted, the lift that remains at the peak makes
        the maximum of the signal marginally greater than ``L_max``.
    -   The function was previously defined in *Report ITU-R BT.2390*, up to
        *BT.2390-8*.

    +------------+-----------------------+---------------+
    | **Domain** | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``E_p``    | ``UN``                | ``UN``        |
    +------------+-----------------------+---------------+

    +------------+-----------------------+---------------+
    | **Range**  | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``E_4``    | ``UN``                | ``UN``        |
    +------------+-----------------------+---------------+

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2026`

    Examples
    --------
    >>> eetf_BT2408(0.75)  # doctest: +ELLIPSIS
    np.float64(0.7142427...)
    """

    E_p = as_float_array(E_p)

    xp = array_namespace(E_p)

    PQ_B, PQ_W, PQ_min, PQ_max = (
        float(eotf_inverse_ST2084(L)) for L in (L_B, L_W, L_min, L_max)
    )

    # Normalisation to the mastering display range.
    E_1 = (E_p - PQ_B) / (PQ_W - PQ_B)
    min_lum = (PQ_min - PQ_B) / (PQ_W - PQ_B)
    max_lum = (PQ_max - PQ_B) / (PQ_W - PQ_B)

    E_2 = E_1
    if max_lum < 1:
        # Knee start.
        KS = 1.5 * max_lum - 0.5

        T = (E_1 - KS) / (1 - KS)
        T_2 = T**2
        T_3 = T**3
        P = (
            (2 * T_3 - 3 * T_2 + 1) * KS
            + (T_3 - 2 * T_2 + T) * (1 - KS)
            + (-2 * T_3 + 3 * T_2) * max_lum
        )
        E_2 = xp.where(E_1 < KS, E_1, P)

    E_3 = E_2 + min_lum * (1 - E_2) ** 4

    E_4 = E_3 * (PQ_W - PQ_B) + PQ_B

    return as_float(E_4)


def eetf_inverse_BT2408(
    E_4: ArrayLike,
    L_B: float = 0,
    L_W: float = 10000,
    L_min: float = 0,
    L_max: float = 1000,
) -> NDArrayFloat:
    """
    Apply the *ITU-R BT.2408* inverse electrical-electrical transfer function
    (EETF).

    Parameters
    ----------
    E_4
        Target display *PQ* signal :math:`E_4`.
    L_B
        Mastering display black luminance :math:`L_B` in :math:`cd/m^2`.
    L_W
        Mastering display peak white luminance :math:`L_W` in
        :math:`cd/m^2`.
    L_min
        Target display minimum luminance :math:`L_{min}` in :math:`cd/m^2`,
        including ambient.
    L_max
        Target display maximum luminance :math:`L_{max}` in :math:`cd/m^2`,
        including ambient.

    Returns
    -------
    :class:`numpy.ndarray`
        *PQ* signal :math:`E'`, i.e., :math:`I`, :math:`Y'`, :math:`R'`,
        :math:`G'` or :math:`B'` component.

    Raises
    ------
    ValueError
        If the black level lift is too large for the function to be one-to-one
        between the mastering display black and peak white luminances.

    Notes
    -----
    -   *ITU-R BT.2408* does not define the inverse function.
    -   The black level lift is inverted with a *LUT* and linear interpolation
        and is thus an approximation. It is linearly extrapolated outside the
        range of the function. The *Hermite* spline is inverted analytically.
    -   The slope of the function is almost zero near the mastering display
        peak white luminance, thus small changes of the signal, e.g.,
        rounding, are greatly amplified there.

    +------------+-----------------------+---------------+
    | **Domain** | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``E_4``    | ``UN``                | ``UN``        |
    +------------+-----------------------+---------------+

    +------------+-----------------------+---------------+
    | **Range**  | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``E_p``    | ``UN``                | ``UN``        |
    +------------+-----------------------+---------------+

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2026`

    Examples
    --------
    >>> eetf_inverse_BT2408(0.7142427042738346)  # doctest: +ELLIPSIS
    np.float64(0.75...)
    """

    E_4 = as_float_array(E_4)

    xp = array_namespace(E_4)

    PQ_B, PQ_W, PQ_min, PQ_max = (
        float(eotf_inverse_ST2084(L)) for L in (L_B, L_W, L_min, L_max)
    )

    min_lum = (PQ_min - PQ_B) / (PQ_W - PQ_B)
    max_lum = (PQ_max - PQ_B) / (PQ_W - PQ_B)
    KS = 1.5 * max_lum - 0.5

    E_3 = (E_4 - PQ_B) / (PQ_W - PQ_B)

    E_2 = E_3
    if min_lum != 0:
        # Range of the signal before the black level lift. The mastering
        # display black is itself compressed if the knee start is negative.
        E_2_min, E_2_max = 0.0, 1.0
        if max_lum < 1:
            E_2_max = max_lum
            if KS < 0:
                E_2_min = max_lum - (max_lum - KS) / (1 - KS) ** 3

        # The derivative of the black level lift is smallest at the minimum.
        if 4 * min_lum * (1 - E_2_min) ** 3 > 1:
            error = (
                f'"ITU-R BT.2408" EETF is not one-to-one, and thus has no inverse, '
                f'for the given luminances: "L_B={L_B}", "L_W={L_W}", '
                f'"L_min={L_min}", "L_max={L_max}"!'
            )

            raise ValueError(error)

        E_2_s = np.linspace(E_2_min, E_2_max, 10001)
        E_3_s = E_2_s + min_lum * (1 - E_2_s) ** 4
        E_2 = Extrapolator(
            LinearInterpolator(
                xp_as_float_array(E_3_s, xp=xp, like=E_4),
                xp_as_float_array(E_2_s, xp=xp, like=E_4),
            )
        )(E_3)

    E_1 = E_2
    if max_lum < 1:
        # The *Hermite* spline is equal to
        # :math:`max_{lum} - (max_{lum} - KS)(1 - T)^3`.
        T = 1 - spow((max_lum - E_2) / (max_lum - KS), 1 / 3)
        E_1 = xp.where(E_2 < KS, E_2, KS + (1 - KS) * T)

    E_p = E_1 * (PQ_W - PQ_B) + PQ_B

    return as_float(E_p)
