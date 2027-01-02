"""
Blackmagic Design Transfer Functions
====================================

Define the *Blackmagic Design* colour component transfer functions.

-   :func:`colour.models.oetf_BlackmagicFilm`
-   :func:`colour.models.oetf_inverse_BlackmagicFilm`
-   :func:`colour.models.oetf_BlackmagicFilmGeneration5`
-   :func:`colour.models.oetf_inverse_BlackmagicFilmGeneration5`

References
----------
-   :cite:`BlackmagicDesign2021` : Blackmagic Design. (2021). Blackmagic
    Generation 5 Color Science. https://drive.google.com/file/d/\
1FF5WO2nvI9GEWb4_EntrBoV9ZIuFToZd/view
-   :cite:`Vegdahl2022` : Vegdahl, N. (2022). Blackmagic Design's Color Spaces.
    https://psychopath.io/post/2022_04_23_blackmagic_design_color_spaces
"""

from __future__ import annotations

from colour.hints import (  # noqa: TC001
    Domain1,
    Range1,
)
from colour.utilities import (
    CanonicalMapping,
    Structure,
    array_namespace,
    as_float,
    from_range_1,
    optional,
    to_domain_1,
    validate_method,
    xp_log,
)

from .log import logarithmic_function_camera

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "CONSTANTS_BLACKMAGIC_FILM",
    "oetf_BlackmagicFilm",
    "oetf_inverse_BlackmagicFilm",
    "CONSTANTS_BLACKMAGIC_FILM_GENERATION_5",
    "oetf_BlackmagicFilmGeneration5",
    "oetf_inverse_BlackmagicFilmGeneration5",
]

CONSTANTS_BLACKMAGIC_FILM: CanonicalMapping = CanonicalMapping(
    {
        "Blackmagic Film Generation 1": Structure(
            log_side_slope=0.129231033281,
            log_side_offset=0.672306703027,
            lin_side_offset=0.0325184996261,
            lin_side_break=0.00500004089391,
            linear_slope=4.96930251881,
        ),
        "Blackmagic 4K Film": Structure(
            log_side_slope=0.204683816093,
            log_side_offset=0.781636856985,
            lin_side_offset=0.0797445719847,
            lin_side_break=0.00504917139535,
            linear_slope=3.48454629781,
        ),
        "Blackmagic 4.6K Film Generation 1": Structure(
            log_side_slope=0.109198155347,
            log_side_offset=0.661400843601,
            lin_side_offset=0.0235938977282,
            lin_side_break=0.00410636704184,
            linear_slope=5.68729728201,
        ),
        "Blackmagic 4.6K Film Generation 3": Structure(
            log_side_slope=0.10919874187,
            log_side_offset=0.630383859213,
            lin_side_offset=0.0287283737401,
            lin_side_break=0.00500003626989,
            linear_slope=4.67085408393,
        ),
        "Blackmagic Pocket 4K Film Generation 4": Structure(
            log_side_slope=0.118092477871,
            log_side_offset=0.645436812304,
            lin_side_offset=0.0344282080749,
            lin_side_break=0.00504035894514,
            linear_slope=4.31663593,
        ),
        "Blackmagic Pocket 6K Film Generation 4": Structure(
            log_side_slope=0.107758574781,
            log_side_offset=0.627271864107,
            lin_side_offset=0.0279225939609,
            lin_side_break=0.00503254002908,
            linear_slope=4.71740657762,
        ),
    }
)
"""
*Blackmagic Film* camera logarithm parameters fitted to *DaVinci Resolve*
linearisation LUTs.

*Blackmagic Film Generation 1*, *Blackmagic 4K Film* and *Blackmagic 4.6K Film
Generation 1* were fitted to the 1D LUTs in the *VFX IO* folder of *DaVinci
Resolve*. *Blackmagic 4.6K Film Generation 3* and the two *Blackmagic Pocket
Film Generation 4* curves were fitted to the corresponding *DaVinci Resolve*
exports in :cite:`Vegdahl2022`. The fits minimise weighted scene-linear
residuals on alternate LUT samples, using the inverse of the absolute
reference value with a floor of 0.015 on that magnitude. The maximum error
on the remaining samples is 0.1 of a 10-bit code step.
"""

CONSTANTS_BLACKMAGIC_FILM_GENERATION_5: Structure = Structure(
    A=0.08692876065491224,
    B=0.005494072432257808,
    C=0.5300133392291939,
    D=8.283605932402494,
    E=0.09246575342465753,
    LIN_CUT=0.005,
)
"""*Blackmagic Film Generation 5* colour component transfer functions constants."""


def oetf_BlackmagicFilm(
    x: Domain1,
    method: str = "Blackmagic Film Generation 1",
) -> Range1:
    """
    Apply the specified legacy *Blackmagic Film* opto-electronic transfer
    function (OETF).

    Parameters
    ----------
    x
        Linear light value :math:`x`.
    method
        *Blackmagic Film* encoding.
        {"Blackmagic Film Generation 1", "Blackmagic 4K Film",
        "Blackmagic 4.6K Film Generation 1", "Blackmagic 4.6K Film Generation 3",
        "Blackmagic Pocket 4K Film Generation 4",
        "Blackmagic Pocket 6K Film Generation 4"}.

    Returns
    -------
    :class:`numpy.ndarray`
        Encoded value :math:`y`.

    Notes
    -----
    -   The curves are continuous linear-to-log fits to *DaVinci Resolve*
        LUTs. For the two *Blackmagic Pocket Film Generation 4* curves, the
        fit approximates the transition between the segments near black.
    -   The reference domain and range are on scale 1. The fitted segments
        extend below black and above code value 1.

    References
    ----------
    :cite:`Vegdahl2022`

    Examples
    --------
    >>> oetf_BlackmagicFilm(0.18)  # doctest: +ELLIPSIS
    np.float64(0.3835606...)
    """

    method = validate_method(method, tuple(CONSTANTS_BLACKMAGIC_FILM))
    y = logarithmic_function_camera(
        to_domain_1(x),
        "cameraLinToLog",
        **CONSTANTS_BLACKMAGIC_FILM[method],
    )

    return as_float(from_range_1(y))


def oetf_inverse_BlackmagicFilm(
    y: Domain1,
    method: str = "Blackmagic Film Generation 1",
) -> Range1:
    """
    Apply the specified legacy *Blackmagic Film* inverse opto-electronic
    transfer function (OETF).

    Parameters
    ----------
    y
        Encoded value :math:`y`.
    method
        *Blackmagic Film* encoding.
        {"Blackmagic Film Generation 1", "Blackmagic 4K Film",
        "Blackmagic 4.6K Film Generation 1", "Blackmagic 4.6K Film Generation 3",
        "Blackmagic Pocket 4K Film Generation 4",
        "Blackmagic Pocket 6K Film Generation 4"}.

    Returns
    -------
    :class:`numpy.ndarray`
        Linear light value :math:`x`.

    Notes
    -----
    The reference domain and range are on scale 1. This function analytically
    inverts the fitted curve returned by :func:`oetf_BlackmagicFilm`.

    References
    ----------
    :cite:`Vegdahl2022`

    Examples
    --------
    >>> oetf_inverse_BlackmagicFilm(0.38356065)  # doctest: +ELLIPSIS
    np.float64(0.1799999...)
    """

    method = validate_method(method, tuple(CONSTANTS_BLACKMAGIC_FILM))
    x = logarithmic_function_camera(
        to_domain_1(y),
        "cameraLogToLin",
        **CONSTANTS_BLACKMAGIC_FILM[method],
    )

    return as_float(from_range_1(x))


def oetf_BlackmagicFilmGeneration5(
    x: Domain1,
    constants: Structure | None = None,
) -> Range1:
    """
    Apply the *Blackmagic Film Generation 5* opto-electronic transfer function
    (OETF).

    Parameters
    ----------
    x
        Linear light value :math:`x`.
    constants
        *Blackmagic Film Generation 5* constants.

    Returns
    -------
    :class:`numpy.ndarray`
        Encoded value :math:`y`.

    Notes
    -----
    +------------+-----------------------+---------------+
    | **Domain** | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``x``      | 1                     | 1             |
    +------------+-----------------------+---------------+

    +------------+-----------------------+---------------+
    | **Range**  | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``y``      | 1                     | 1             |
    +------------+-----------------------+---------------+

    References
    ----------
    :cite:`BlackmagicDesign2021`

    Examples
    --------
    >>> oetf_BlackmagicFilmGeneration5(0.18)  # doctest: +ELLIPSIS
    np.float64(0.3835616...)
    """

    x = to_domain_1(x)

    xp = array_namespace(x)

    constants = optional(constants, CONSTANTS_BLACKMAGIC_FILM_GENERATION_5)

    A = constants.A
    B = constants.B
    C = constants.C
    D = constants.D
    E = constants.E
    LIN_CUT = constants.LIN_CUT

    V_out = xp.where(
        x < LIN_CUT,
        D * x + E,
        A * xp_log(x + B, where=~(x < LIN_CUT), xp=xp) + C,
    )

    return as_float(from_range_1(V_out))


def oetf_inverse_BlackmagicFilmGeneration5(
    y: Domain1,
    constants: Structure | None = None,
) -> Range1:
    """
    Apply the *Blackmagic Film Generation 5* inverse opto-electronic
    transfer function (OETF).

    Parameters
    ----------
    y
        Encoded value :math:`y`.
    constants
        *Blackmagic Film Generation 5* constants.

    Returns
    -------
    :class:`numpy.ndarray`
        Linear light value :math:`x`.

    Notes
    -----
    +------------+-----------------------+---------------+
    | **Domain** | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``y``      | 1                     | 1             |
    +------------+-----------------------+---------------+

    +------------+-----------------------+---------------+
    | **Range**  | **Scale - Reference** | **Scale - 1** |
    +============+=======================+===============+
    | ``x``      | 1                     | 1             |
    +------------+-----------------------+---------------+

    References
    ----------
    :cite:`BlackmagicDesign2021`

    Examples
    --------
    >>> oetf_inverse_BlackmagicFilmGeneration5(0.38356164383561653)
    ... # doctest: +ELLIPSIS
    np.float64(0.1799999...)
    """

    y = to_domain_1(y)

    xp = array_namespace(y)

    constants = optional(constants, CONSTANTS_BLACKMAGIC_FILM_GENERATION_5)

    A = constants.A
    B = constants.B
    C = constants.C
    D = constants.D
    E = constants.E
    LIN_CUT = constants.LIN_CUT

    LOG_CUT = D * LIN_CUT + E

    x = xp.where(
        y < LOG_CUT,
        (y - E) / D,
        xp.exp((y - C) / A) - B,
    )
    return as_float(from_range_1(x))
