"""
:math:`\\Delta E^*_{ab}` - Delta E Colour Difference
====================================================

Define the :math:`\\Delta E^*_{ab}` colour difference computation objects.

-   :attr:`colour.difference.JND_CIE1976`
-   :func:`colour.difference.delta_E_CIE1976`
-   :func:`colour.difference.delta_E_CIE1994`
-   :func:`colour.difference.delta_E_CIE2000`
-   :func:`colour.difference.delta_E_CMC`
-   :func:`colour.difference.delta_E_ITP`
-   :func:`colour.difference.delta_E_HyAB`
-   :func:`colour.difference.delta_E_HyCH`

References
----------
-   :cite:`Abasi2020a` : Abasi, S., Amani Tehran, M., & Fairchild, M. D. (2020).
    Distance metrics for very large color differences. Color Research &
    Application, 45(2), 208-223. doi:10.1002/col.22451
-   :cite:`InternationalTelecommunicationUnion2019` : International
    Telecommunication Union. (2019). Recommendation ITU-R BT.2124-0 -
    Objective metric for the assessment of the potential visibility of colour
    differences in television (pp. 1-36).
    https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2124-0-201901-I!!PDF-E.pdf
-   :cite:`Lindbloom2003c` : Lindbloom, B. (2003). Delta E (CIE 1976).
    Retrieved February 24, 2014, from
    http://brucelindbloom.com/Eqn_DeltaE_CIE76.html
-   :cite:`Lindbloom2009f` : Lindbloom, B. (2009). Delta E (CMC). Retrieved
    February 24, 2014, from http://brucelindbloom.com/Eqn_DeltaE_CMC.html
-   :cite:`Lindbloom2011a` : Lindbloom, B. (2011). Delta E (CIE 1994).
    Retrieved February 24, 2014, from
    http://brucelindbloom.com/Eqn_DeltaE_CIE94.html
-   :cite:`Melgosa2013b` : Melgosa, M. (2013). CIE / ISO new standard:
    CIEDE2000. http://www.color.org/events/colorimetry/\
Melgosa_CIEDE2000_Workshop-July4.pdf
-   :cite:`Sharma2004` : Sharma, G., Wu, W., Dalal, E. N., & Celik, M. U.
    (2004). Mathematical discontinuities in CIEDE2000 color difference
    computations. Proceedings of the IS&T/SID Twelfth Color Imaging Conference,
    334-339. https://hajim.rochester.edu/ece/sites/gsharma/papers/cic04ciede2000.pdf
-   :cite:`Sharma2005b` : Sharma, G., Wu, W., & Dalal, E. N. (2005). The
    CIEDE2000 color-difference formula: Implementation notes, supplementary
    test data, and mathematical observations. Color Research & Application,
    30(1), 21-30. doi:10.1002/col.20070
-   :cite:`Mokrzycki2011` : Mokrzycki, W., & Tatol, M. (2011). Color difference
    Delta E - A survey. Machine Graphics and Vision, 20, 383-411.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, field
from functools import partial
from operator import truediv
from typing import NamedTuple

import numpy as np

if typing.TYPE_CHECKING:
    from types import EllipsisType

    from colour.difference._delta_e_evaluation import (
        DistanceValues,
        IntermediateValues,
        Values,
    )
    from colour.hints import (
        Domain1,
        Domain100,
        Literal,
        NDArrayBoolean,
        NDArrayFloat,
        NDArrayInt,
        ProtocolArrayNamespace,
    )

from colour.algebra import euclidean_distance
from colour.difference._delta_e_evaluation import (
    EvaluationMode,
    all_eager,
    can_inspect_batch,
    constant,
    evaluate,
    mark_undefined,
    ordered,
    sparse_eager,
    with_partials,
    working_precision,
)
from colour.utilities import (
    MixinDataclassArithmetic,
    array_namespace,
    as_float,
    to_domain_100,
    tsplit,
    xp_as_array,
    xp_as_float_array,
    xp_astype,
    xp_degrees,
)
from colour.utilities.documentation import DocstringFloat, is_documentation_building

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "JND_CIE1976",
    "DeltaE_Specification_CIE1976",
    "delta_E_CIE1976",
    "DeltaE_Specification_CIE1994",
    "delta_E_CIE1994",
    "intermediate_attributes_CIE2000",
    "DeltaE_Specification_CIE2000",
    "delta_E_CIE2000",
    "DeltaE_Specification_CMC",
    "delta_E_CMC",
    "DeltaE_Specification_ITP",
    "delta_E_ITP",
    "DeltaE_Specification_HyAB",
    "delta_E_HyAB",
    "DeltaE_Specification_HyCH",
    "delta_E_HyCH",
]

JND_CIE1976 = 2.3
if is_documentation_building():  # pragma: no cover
    JND_CIE1976 = DocstringFloat(JND_CIE1976)
    JND_CIE1976.__doc__ = """
Just Noticeable Difference (JND) according to *CIE 1976* colour difference
formula, i.e., Euclidean distance in *CIE L\\*a\\*b\\** colourspace.

Notes
-----
A standard observer sees the difference in colour as follows:

-   0 < :math:`\\Delta E^*_{ab}` < 1 : Observer does not notice the difference.
-   1 < :math:`\\Delta E^*_{ab}` < 2 : Only experienced observer can notice the
    difference.
-   2 < :math:`\\Delta E^*_{ab}` < 3:5 : Unexperienced observer also notices
    the difference.
-   3:5 < :math:`\\Delta E^*_{ab}` < 5 : Clear difference in colour is noticed.
-   5 < :math:`\\Delta E^*_{ab}` : Observer notices two different colours.

References
----------
:cite:`Mokrzycki2011`
"""


@dataclass
class DeltaE_Specification_CIE1976(MixinDataclassArithmetic):
    """
    Define the *CIE 1976* colour difference specification.

    This data structure is returned by
    :func:`colour.difference.delta_E_CIE1976` when ``additional_data=True``.

    Parameters
    ----------
    dE
        Colour difference :math:`\\Delta E_{76}`.
    dL
        Raw *lightness* difference :math:`\\Delta L^*`.
    da
        Raw :math:`\\Delta a^*` difference.
    db
        Raw :math:`\\Delta b^*` difference.
    """

    dE: NDArrayFloat | None = field(default_factory=lambda: None)
    dL: NDArrayFloat | None = field(default_factory=lambda: None)
    da: NDArrayFloat | None = field(default_factory=lambda: None)
    db: NDArrayFloat | None = field(default_factory=lambda: None)


@typing.overload
def delta_E_CIE1976(
    Lab_1: Domain100,
    Lab_2: Domain100,
    *,
    additional_data: Literal[False] = False,
) -> NDArrayFloat: ...


@typing.overload
def delta_E_CIE1976(
    Lab_1: Domain100,
    Lab_2: Domain100,
    *,
    additional_data: Literal[True],
) -> DeltaE_Specification_CIE1976: ...


def delta_E_CIE1976(
    Lab_1: Domain100,
    Lab_2: Domain100,
    additional_data: bool = False,
) -> NDArrayFloat | DeltaE_Specification_CIE1976:
    """
    Compute the colour difference :math:`\\Delta E_{76}` between two
    specified *CIE L\\*a\\*b\\** colourspace arrays using the *CIE 1976*
    recommendation.

    Parameters
    ----------
    Lab_1
        *CIE L\\*a\\*b\\** colourspace array 1.
    Lab_2
        *CIE L\\*a\\*b\\** colourspace array 2.
    additional_data
        Whether to output additional data.

    Returns
    -------
    :class:`numpy.ndarray` or :class:`DeltaE_Specification_CIE1976`
        Colour difference :math:`\\Delta E_{76}`.

    Notes
    -----
    +------------+-----------------------+-------------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**     |
    +============+=======================+===================+
    | ``Lab_1``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+
    | ``Lab_2``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+

    References
    ----------
    :cite:`Lindbloom2003c`

    Examples
    --------
    >>> import numpy as np
    >>> Lab_1 = np.array([48.99183622, -0.10561667, 400.65619925])
    >>> Lab_2 = np.array([50.65907324, -0.11671910, 402.82235718])
    >>> delta_E_CIE1976(Lab_1, Lab_2)  # doctest: +ELLIPSIS
    np.float64(2.7335037...)
    >>> delta_E_CIE1976(
    ...     Lab_1,
    ...     Lab_2,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_CIE1976(dE=np.float64(2.7335037...), \
dL=np.float64(-1.6672370...), da=np.float64(0.0111024...), \
db=np.float64(-2.1661579...))
    """

    Lab_1 = to_domain_100(Lab_1)
    Lab_2 = to_domain_100(Lab_2)

    dE = euclidean_distance(Lab_1, Lab_2)

    if not additional_data:
        return dE

    xp = array_namespace(Lab_1, Lab_2)
    dLab = xp_as_float_array(Lab_1, xp=xp, like=Lab_2) - xp_as_float_array(
        Lab_2, xp=xp, like=Lab_1
    )

    return DeltaE_Specification_CIE1976(
        dE,
        as_float(dLab[..., 0]),
        as_float(dLab[..., 1]),
        as_float(dLab[..., 2]),
    )


@dataclass
class DeltaE_Specification_CIE1994(MixinDataclassArithmetic):
    """
    Define the *CIE 1994* colour difference specification.

    This data structure is returned by
    :func:`colour.difference.delta_E_CIE1994` when ``additional_data=True``.

    Parameters
    ----------
    dE
        Colour difference :math:`\\Delta E_{94}`.
    dL
        Weighted *lightness* difference :math:`\\Delta L^* / (k_L S_L)`.
    dC
        Weighted *chroma* difference :math:`\\Delta C^*_{ab} / (k_C S_C)`.
    dH
        Weighted *hue* difference :math:`\\Delta H^*_{ab} / (k_H S_H)`.

    Notes
    -----
    -   Enabling the ``textiles`` parameter modifies the parametric weighting
        factors and therefore directly affects the returned component values.
    """

    dE: NDArrayFloat | None = field(default_factory=lambda: None)
    dL: NDArrayFloat | None = field(default_factory=lambda: None)
    dC: NDArrayFloat | None = field(default_factory=lambda: None)
    dH: NDArrayFloat | None = field(default_factory=lambda: None)


@typing.overload
def delta_E_CIE1994(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool = ...,
    *,
    additional_data: Literal[False] = False,
) -> NDArrayFloat: ...


@typing.overload
def delta_E_CIE1994(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool = ...,
    *,
    additional_data: Literal[True],
) -> DeltaE_Specification_CIE1994: ...


def delta_E_CIE1994(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool = False,
    additional_data: bool = False,
) -> NDArrayFloat | DeltaE_Specification_CIE1994:
    """
    Compute the colour difference :math:`\\Delta E_{94}` between two specified
    *CIE L\\*a\\*b\\** colourspace arrays using the *CIE 1994* recommendation.

    Parameters
    ----------
    Lab_1
        *CIE L\\*a\\*b\\** colourspace array 1.
    Lab_2
        *CIE L\\*a\\*b\\** colourspace array 2.
    textiles
        Textiles application specific parametric factors,
        :math:`k_L=2,\\ k_C=k_H=1,\\ k_1=0.048,\\ k_2=0.014` weights are used
        instead of :math:`k_L=k_C=k_H=1,\\ k_1=0.045,\\ k_2=0.015`.
    additional_data
        Whether to output additional data.

    Returns
    -------
    :class:`numpy.ndarray` or :class:`DeltaE_Specification_CIE1994`
        Colour difference :math:`\\Delta E_{94}`.

    Notes
    -----
    +------------+-----------------------+-------------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**     |
    +============+=======================+===================+
    | ``Lab_1``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+
    | ``Lab_2``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+

    With the weighted differences returned as :math:`dL, dC, dH`,
    :math:`\\Delta E_{94}=\\sqrt{dL^2+dC^2+dH^2}`. The unsigned hue
    difference before weighting is
    :math:`\\Delta H=\\sqrt{\\Delta a^2+\\Delta b^2-\\Delta C^2}`.

    -   *CIE 1994* colour differences are not symmetrical: difference between
        ``Lab_1`` and ``Lab_2`` may not be the same as difference between
        ``Lab_2`` and ``Lab_1`` thus one colour must be understood to be the
        reference against which a sample colour is compared.

    -   At identical finite Lab inputs the scalar distance has a cusp. For automatic
        differentiation we choose a zero Lab gradient there. This first-order
        convention gives a zero gradient when the returned distance is squared.
        Higher derivatives at the match require separate treatment.
    -   When only one colour is neutral, derivatives of the distance and
        diagnostic hue difference with respect to that colour's chromatic
        coordinates remain undefined.

    References
    ----------
    :cite:`Lindbloom2011a`

    Examples
    --------
    >>> import numpy as np
    >>> Lab_1 = np.array([48.99183622, -0.10561667, 400.65619925])
    >>> Lab_2 = np.array([50.65907324, -0.11671910, 402.82235718])
    >>> delta_E_CIE1994(Lab_1, Lab_2)  # doctest: +ELLIPSIS
    np.float64(1.6711191...)
    >>> delta_E_CIE1994(
    ...     Lab_1,
    ...     Lab_2,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_CIE1994(dE=np.float64(1.6711191...), \
dL=np.float64(-1.6672370...), dC=np.float64(-0.1138315...), \
dH=np.float64(0.0014983...))
    >>> delta_E_CIE1994(Lab_1, Lab_2, textiles=True)  # doctest: +ELLIPSIS
    np.float64(0.8404677...)
    >>> delta_E_CIE1994(
    ...     Lab_1,
    ...     Lab_2,
    ...     textiles=True,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_CIE1994(dE=np.float64(0.8404677...), \
dL=np.float64(-0.8336185...), dC=np.float64(-0.1070687...), \
dH=np.float64(0.0015891...))
    """

    # CIE94 uses the first colour as its reference for both chromatic weights.
    k_L, K_1, K_2 = (2, 0.048, 0.014) if textiles else (1, 0.045, 0.015)
    values = evaluate(
        _weighted_LCH,
        Lab_1,
        Lab_2,
        _weights_CIE1994,
        k_L,
        K_1,
        K_2,
        mode=EvaluationMode.DISTANCE_AND_COMPONENTS
        if additional_data
        else EvaluationMode.DISTANCE,
    )
    return DeltaE_Specification_CIE1994(*values) if additional_data else values[0]


def _weights_CIE1994(
    xp: typing.Any,
    _reference: tuple,
    C_1: typing.Any,
    parameters: tuple,
    *,
    differentiate: bool,
) -> tuple:
    """Scale the chroma and hue tolerances by the reference chroma."""
    k_L, K_1, K_2 = parameters
    S_C = 1 + K_1 * C_1
    S_H = 1 + K_2 * C_1
    smooth = xp.zeros_like(C_1, dtype=xp.bool)
    scale_difference = (K_2 - K_1) * C_1 if differentiate else None
    return (k_L, S_C, S_H), (smooth, smooth), scale_difference


type _ChromaPair = tuple[NDArrayFloat, NDArrayFloat]
type _ChromaCoordinates = tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat]


def _radius(
    xp: ProtocolArrayNamespace, x: NDArrayFloat, y: NDArrayFloat
) -> NDArrayFloat:
    """Evaluate the norm and its unit-vector derivative away from the origin."""
    value = xp.hypot(x, y)
    safe = xp.where(value == 0, 1, value)
    return with_partials(xp, value, (x, y), (x / safe, y / safe))


def _quotient(
    xp: ProtocolArrayNamespace, x: NDArrayFloat, y: NDArrayFloat
) -> NDArrayFloat:
    """Differentiate the denominator without first forming its square."""
    value = x / y
    return with_partials(xp, value, (x, y), (1 / y, -ordered(xp, value) / y))


def _hue_degrees(
    xp: ProtocolArrayNamespace, a: NDArrayFloat, b: NDArrayFloat, radius: NDArrayFloat
) -> NDArrayFloat:
    """Evaluate polar hue with an inverse radius in the Cartesian partials."""
    zero = (a == 0) & (b == 0)
    x = xp.where(zero, 1, a)
    r = xp.where(zero, 1, radius)
    u, v = ordered(xp, (x / r, b / r))
    angle = with_partials(xp, xp.atan2(b, x), (x, b), (-v / r, u / r))
    return xp.where(zero, 0, angle * (180 / math.pi) % 360)


def _diagnostic_inputs(
    xp: ProtocolArrayNamespace, a: NDArrayFloat, b: NDArrayFloat
) -> _ChromaPair:
    """
    Recover the hue direction at matching nonzero subnormal chromas.

    Parameters
    ----------
    xp
        Array namespace.
    a, b
        Reference and sample arrays with Lab coordinates in reference units
        ordered L*, a*, b* on the last axis. The leading dimensions broadcast.

    Returns
    -------
    :class:`tuple`
        Reference and sample Lab arrays in the working precision and common
        broadcast shape.
    """
    first, second = working_precision(xp, a), working_precision(xp, b)
    info = xp.finfo(a.dtype)
    word = getattr(xp, f"int{info.bits}")
    mantissa_bits = 1 - math.frexp(float(info.eps))[1]
    mantissa_mask = (1 << mantissa_bits) - 1
    magnitude_mask = (1 << (info.bits - 1)) - 1

    def significand(lab: NDArrayFloat) -> NDArrayInt:
        chroma = constant(xp, lab[..., 1:])
        bits = chroma.view(word)
        magnitude = bits & magnitude_mask
        return xp.where(bits < 0, -magnitude, magnitude)

    sig_a, sig_b = significand(a), significand(b)
    # Floating comparisons can flush a stored subnormal to zero. The
    # integer significands also preserve the direction of the smallest pair.
    match = xp.all(
        (xp.abs(sig_a) <= mantissa_mask) & (sig_a == sig_b),
        axis=-1,
    ) & xp.any(sig_a != 0, axis=-1)
    # At equal hues the signed hue difference has a degree-zero gradient:
    # its two chromatic slopes depend only on direction. Lift the common
    # radius above underflow while keeping G and the hue weight at their
    # neutral limits in the working precision. Each Lab perturbation is
    # still independent and has its original units.
    scale = math.sqrt(float(info.tiny)) / (1 << mantissa_bits)
    proxy = xp_astype(sig_a, first.dtype, xp=xp) * scale

    def lift(lab: NDArrayFloat) -> NDArrayFloat:
        chroma = xp.broadcast_to(lab[..., 1:], (*match.shape, 2))
        value = xp.where(match[..., None], proxy, chroma)
        value = with_partials(xp, value, (chroma,), (xp.ones_like(chroma),))
        return xp.concat((lab[..., :1] + xp.zeros_like(value[..., :1]), value), axis=-1)

    return lift(first), lift(second)


class _DistanceFormula(typing.Protocol):
    """Describe the distance and diagnostic path of a Lab formula."""

    def __call__(
        self,
        xp: ProtocolArrayNamespace,
        first: NDArrayFloat,
        second: NDArrayFloat,
        /,
        *parameters: typing.Any,
        mode: EvaluationMode,
        differentiate: bool,
        widened_chroma: bool = False,
    ) -> DistanceValues:
        """Return the distance and any requested components."""
        ...


def _distance_values(
    formula: _DistanceFormula,
    xp: ProtocolArrayNamespace,
    first: NDArrayFloat,
    second: NDArrayFloat,
    *parameters: typing.Any,
    mode: EvaluationMode,
    differentiate: bool,
) -> DistanceValues:
    """Evaluate the distance and, when requested, its diagnostic components."""
    if not differentiate:
        return formula(xp, first, second, *parameters, mode=mode, differentiate=False)

    a, b = working_precision(xp, first), working_precision(xp, second)
    widened = first.dtype == second.dtype == xp.float32 and a.dtype == xp.float64
    # At a finite match the scalar Lab gradient is zero by convention.
    # Replace the inputs before AD so unused inverse radii cannot overflow.
    if a.shape != b.shape or not all_eager(xp, a[..., 0] != b[..., 0]):
        match = xp.all((a == b) & xp.isfinite(a), axis=-1, keepdims=True)
        a, b = xp.where(match, 0, a), xp.where(match, 0, b)
    distance = formula(
        xp,
        a,
        b,
        *parameters,
        mode=EvaluationMode.DISTANCE,
        differentiate=True,
        widened_chroma=widened,
    )
    if mode is EvaluationMode.DISTANCE:
        return distance

    # The components have their own differentiability domains at the original inputs.
    a, b = _diagnostic_inputs(xp, first, second)
    components = formula(
        xp, a, b, *parameters, mode=mode, differentiate=True, widened_chroma=widened
    )
    return typing.cast("DistanceValues", (*distance, *components[1:]))


def _weighted_LCH(
    xp: ProtocolArrayNamespace,
    first: NDArrayFloat,
    second: NDArrayFloat,
    weighting: typing.Callable,
    *parameters: typing.Any,
    mode: EvaluationMode,
    differentiate: bool,
) -> DistanceValues:
    """Evaluate CIE94 or CMC with the selected reference-colour weighting."""
    return _distance_values(
        _weighted_LCH_values,
        xp,
        first,
        second,
        weighting,
        *parameters,
        mode=mode,
        differentiate=differentiate,
    )


class _LCHOperands(NamedTuple):
    """Terms of the CIE94 and CMC chord in the common colour-pair shape."""

    coordinates: _ChromaCoordinates
    chromas: _ChromaPair
    displacement: _ChromaPair
    weighted_lightness_and_scales: tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat]
    hue_flags: tuple[NDArrayBoolean, NDArrayBoolean, NDArrayBoolean, NDArrayInt | None]


def _hue_partials(
    chroma: _ChromaPair,
    singular: NDArrayBoolean,
    boundary: NDArrayBoolean,
) -> tuple[tuple[NDArrayBoolean, tuple[NDArrayFloat]], ...]:
    """
    Select the coordinates whose partials cross a hue boundary.

    Parameters
    ----------
    chroma
        Unadjusted a* and b* in Lab units, in that order.
    singular
        Mask for pairs with both chromatic partials undefined.
    boundary
        Mask for angular discontinuities or cusps. All inputs broadcast to
        the colour-pair shape.

    Returns
    -------
    :class:`tuple`
        A mask and coordinate for each partial. On an axis, varying the
        nonzero coordinate changes only the radius and preserves the hue.
    """
    a, b = chroma
    return (singular | (boundary & (b != 0)), (a,)), (
        singular | (boundary & (a != 0)),
        (b,),
    )


def _weighted_LCH_values(
    xp: ProtocolArrayNamespace,
    first: NDArrayFloat,
    second: NDArrayFloat,
    weighting: typing.Callable,
    *parameters: typing.Any,
    differentiate: bool,
    widened_chroma: bool = False,
    mode: EvaluationMode,
) -> DistanceValues:
    """Combine the lightness, chroma and unsigned hue differences for CIE94 and CMC.

    The standard weights give L = delta_L / S_L, C = delta_C / S_C and
    H = sqrt(delta_a**2 + delta_b**2 - delta_C**2) / S_H. The distance is
    sqrt(L**2 + C**2 + H**2). The caller includes the parametric factors
    in the scales. The values are returned in distance, lightness, chroma and hue order.
    """
    only_distance = mode is EvaluationMode.DISTANCE
    L_1, a_1, b_1 = (first[..., i] for i in range(3))
    L_2, a_2, b_2 = (second[..., i] for i in range(3))
    chroma_weight = parameters[1] if weighting is _weights_CMC else 1
    polar_possible = (
        _polar_fallback_possible(xp, first, chroma_weight) if only_distance else True
    )
    balance = None
    cmc_chroma_weight = None
    if differentiate and weighting is _weights_CMC:
        # A squared distance can send a large adjoint through an equally
        # large chromatic chord. Scale its internal adjoints until they
        # reach the chromatic inputs. Lightness has its own independent units.
        magnitude = xp.maximum(
            xp.maximum(xp.abs(a_1), xp.abs(b_1)), xp.maximum(xp.abs(a_2), xp.abs(b_2))
        )
        balance = xp.where(
            (magnitude > math.sqrt(xp.finfo(first.dtype).max)) & xp.isfinite(magnitude),
            magnitude,
            1,
        )
        a_1, b_1, a_2, b_2 = (
            with_partials(xp, v, (v,), (balance,)) for v in (a_1, b_1, a_2, b_2)
        )
        # Create constant CMC weights on the input device. Promoting a
        # host scalar with asarray can interrupt CUDA Graph capture.
        lightness_weight, cmc_chroma_weight = (
            xp.full((), w, dtype=first.dtype, device=getattr(first, "device", None))
            if isinstance(w, (int, float, np.integer, np.floating))
            else xp_as_array(w, dtype=first.dtype, xp=xp, like=first)
            for w in parameters
        )
        parameters = (lightness_weight, constant(xp, cmc_chroma_weight))
    length = partial(_radius, xp) if differentiate else xp.hypot
    C_1, C_2 = length(a_1, b_1), length(a_2, b_2)
    scales, boundaries, scale_difference = weighting(
        xp, (L_1, a_1, b_1), C_1, parameters, differentiate=differentiate
    )
    S_L, S_C, S_H = scales
    lightness_boundary, hue_boundary = boundaries
    if differentiate and only_distance and weighting is _weights_CIE1994:
        neutral_1, neutral_2 = (a_1 == 0) & (b_1 == 0), (a_2 == 0) & (b_2 == 0)
        zero_hue, orientation = neutral_1 | neutral_2, None
    else:
        neutral_1, neutral_2, dot, _, _ = _directions(xp, a_1, b_1, a_2, b_2)
        orientation = _hue_cross_sign(
            xp, a_1, b_1, a_2, b_2, widened_chroma=widened_chroma
        )
        zero_hue = neutral_1 | neutral_2 | ((orientation == 0) & (dot > 0))
    delta_lightness = L_1 - L_2
    L = delta_lightness / S_L
    if balance is not None:
        # Above L*=16 the weighted difference equals
        # (L1-L2)*(1/L1 + 0.01765)/(0.040975*lightness_weight). Differentiate the
        # combined expression before the lightness-scale derivative underflows.
        high = L_1 >= 16
        safe_L = xp.where(high, L_1, 16)
        d_first = (0.01765 + (L_2 / safe_L) / safe_L) / (0.040975 * lightness_weight)
        L = with_partials(
            xp,
            L,
            (L_1, L_2, lightness_weight),
            (xp.where(high, d_first, 1 / S_L), -1 / S_L, -L / lightness_weight),
        )
    delta_a, delta_b = a_1 - a_2, b_1 - b_2
    operands = _LCHOperands(
        (a_1, b_1, a_2, b_2),
        (C_1, C_2),
        (delta_a, delta_b),
        (L, S_C, S_H),
        (neutral_1, neutral_2, zero_hue, orientation),
    )
    if not differentiate:
        return _forward_LCH(
            xp,
            first,
            second,
            operands,
            only_distance=only_distance,
            polar_possible=polar_possible,
        )
    distance, C, H = _cartesian_LCH(
        xp,
        operands,
        balance=balance,
        differentiate=True,
        polar_possible=polar_possible,
    )
    distance = _cartesian_distance(
        xp,
        distance,
        (L, C, H),
        (delta_a, delta_b),
        smaller_chroma=xp.minimum(C_1, C_2),
        scales=(S_C, S_H),
        scale_difference=scale_difference,
        chromatic_balance=balance,
    )
    if cmc_chroma_weight is not None:
        # The CMC chroma parameter occurs only in the weighted chroma
        # difference. Both formulas have a finite parameter derivative
        # even when the ratio of the two weights rounds to zero.
        safe_d = xp.where(distance == 0, 1, distance)
        distance = with_partials(
            xp,
            distance,
            (distance, cmc_chroma_weight),
            (xp.ones_like(distance), -(C / safe_d) * (C / cmc_chroma_weight)),
        )
        C = with_partials(
            xp, C, (C, cmc_chroma_weight), (xp.ones_like(C), -C / cmc_chroma_weight)
        )
    hue_boundary = hue_boundary & ~zero_hue
    reference_chroma = (first[..., 1], first[..., 2])
    sample_chroma = (second[..., 1], second[..., 2])
    distance = mark_undefined(
        xp,
        distance,
        ((neutral_1 & ~neutral_2) | hue_boundary, reference_chroma),
        (neutral_2 & ~neutral_1, sample_chroma),
        (lightness_boundary & (delta_lightness != 0), (L_1,)),
    )
    if only_distance:
        return (distance,)

    L = mark_undefined(xp, L, (lightness_boundary, (L_1,)))
    C = mark_undefined(xp, C, (neutral_1, reference_chroma), (neutral_2, sample_chroma))
    same_hue = zero_hue & ~(neutral_1 | neutral_2)
    H = mark_undefined(
        xp,
        typing.cast("NDArrayFloat", H),
        *_hue_partials(
            reference_chroma, neutral_1 & ~neutral_2, same_hue | hue_boundary
        ),
        *_hue_partials(sample_chroma, neutral_2 & ~neutral_1, same_hue),
    )
    return distance, L, C, H


def _cartesian_distance(
    xp: ProtocolArrayNamespace,
    distance: NDArrayFloat,
    components: tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat | None],
    displacement: _ChromaPair,
    *,
    smaller_chroma: NDArrayFloat,
    scales: _ChromaPair,
    scale_difference: NDArrayFloat,
    rotation_term: NDArrayFloat | None = None,
    chromatic_balance: NDArrayFloat | None = None,
) -> NDArrayFloat:
    """Differentiate the chromatic chord directly in Lab coordinates.

    If C and H are the weighted differences, the unweighted chord satisfies
    dx**2 + dy**2 = (S_C*C)**2 + (S_H*H)**2. Substitution gives
    D**2 = L**2 + (dx**2 + dy**2)/S_H**2 + B*C**2 + R_T*C*H,
    where B = 1 - (S_C/S_H)**2. Factoring B keeps the small difference
    between weights that round to the same value near neutral.

    Parameters
    ----------
    xp
        Array namespace.
    distance
        Scalar distance for each colour pair.
    components
        Weighted lightness, chroma and hue differences, in that order.
    displacement
        Chromatic displacement along a* then b*, in Lab units.
    smaller_chroma
        Smaller of the two chroma magnitudes in Lab units.
    scales
        Chroma scale then hue scale, in the same units as the scale difference.
    scale_difference
        Hue scale minus chroma scale.
    rotation_term
        Optional unitless CIEDE2000 rotation term. All arrays broadcast to
        the shape of the colour pairs.
    chromatic_balance
        Optional rescaling of the CMC chromatic partials for extreme magnitudes.

    Returns
    -------
    :class:`numpy.ndarray`
        Distance with the Cartesian derivative on the selected pairs.
    """
    L, C, H = components
    dx, dy = displacement
    S_C, S_H = scales
    similar = xp.abs(scale_difference) <= math.sqrt(xp.finfo(S_H.dtype).eps) * S_H
    # When the chord reaches past the neutral axis, the polar derivative
    # retains the cancellation of angular terms for unbalanced chromas.
    close = similar & (xp.hypot(dx, dy) <= smaller_chroma)
    if all_eager(xp, ~close):
        return distance

    D = xp.where(distance == 0, 1, distance)
    x, y = dx / S_H, dy / S_H
    nx, ny, nC = ordered(xp, (x / D, y / D, C / D))
    ratio = S_C / S_H
    gap = scale_difference / S_H
    d_C = gap * (1 + ratio) * nC
    # Use S_H and its difference from S_C as independent variables.
    # This also keeps the small scale derivative in Cartesian coordinates.
    d_gap = ratio * nC * (C / S_H)
    d_S_H = -(nx * x + ny * y) / S_H - gap * d_gap
    operands = (L, dx, dy, S_H, scale_difference)
    chromatic_partials = (nx / S_H, ny / S_H, d_S_H, d_gap)
    if chromatic_balance is not None:
        chromatic_partials = tuple(p / chromatic_balance for p in chromatic_partials)
    partials = (L / D, *chromatic_partials)
    if rotation_term is not None and H is not None:
        d_C = d_C + (rotation_term / 2) * (H / D)
        operands += (H, rotation_term)
        partials += ((rotation_term / 2) * nC, (nC / 2) * H)
    # An extreme CMC weight can overflow an unused partial. Its zero adjoint
    # would still propagate NaN, so disable those partials before backward.
    partials = tuple(xp.where(close, p, 0) for p in (*partials, d_C))
    cartesian = with_partials(xp, distance, (*operands, C), partials)
    return xp.where(close, cartesian, distance)


def _polar_fallback_possible(
    xp: typing.Any, first: typing.Any, chroma_weight: typing.Any
) -> typing.Any:
    """Check whether the chroma weight can require a separate polar norm."""
    # S_H/S_C is at least 0.014/0.048 for CIE94 and its magnitude is
    # at least 0.36/abs(c) for CMC. Leave headroom for floating-point rounding.
    cutoff = 0.25 / math.sqrt(xp.finfo(first.dtype).eps)
    if isinstance(chroma_weight, (int, float, np.integer, np.floating)):
        return bool(chroma_weight <= -cutoff or chroma_weight >= cutoff)
    return (
        xp.abs(xp_as_array(chroma_weight, dtype=first.dtype, xp=xp, like=first))
        >= cutoff
    )


def _forward_LCH(
    xp: ProtocolArrayNamespace,
    first: NDArrayFloat,
    second: NDArrayFloat,
    operands: _LCHOperands,
    *,
    only_distance: bool,
    polar_possible: typing.Any,
) -> DistanceValues:
    """
    Use the Cartesian chord where the direct polar formula loses precision.

    Parameters
    ----------
    xp
        Array namespace.
    first, second
        Reference and sample Lab values in reference units, with the three
        coordinates on the last axis and broadcastable leading dimensions.
    operands
        Chromatic coordinates (a1, b1, a2, b2), chromas (C1, C2) and
        displacements (a1 - a2, b1 - b2), all in Lab units. The next group
        contains weighted lightness difference, chroma scale and hue scale.
        The final group contains reference neutral, sample neutral, zero
        hue difference and cross-product sign. All groups broadcast to the
        colour-pair shape.
    only_distance
        Return the distance alone when true.
    polar_possible
        Whether a separate weighted polar norm can be required.

    Returns
    -------
    :class:`tuple`
        Distance followed by the weighted lightness, chroma and hue differences
        when requested.
    """
    _, (C_1, C_2), (delta_a, delta_b), (L, S_C, S_H), (_, _, zero_hue, _) = operands
    delta_C = C_1 - C_2
    limit = math.sqrt(float(xp.finfo(first.dtype).max) / 4)
    scale = xp.maximum(
        xp.abs(delta_a),
        xp.maximum(xp.abs(delta_b), xp.maximum(S_H, xp.abs(delta_C))),
    )

    def quantities(
        distance: NDArrayFloat, chroma: NDArrayFloat, hue: NDArrayFloat | None
    ) -> DistanceValues:
        if only_distance:
            return (distance,)
        return distance, L, chroma, typing.cast("NDArrayFloat", hue)

    regular = (scale < limit) & ~_close_chroma(
        xp, first, second, componentwise=only_distance
    )
    if all_eager(xp, ~regular):
        dE, dC, dH = _cartesian_LCH(
            xp,
            operands,
            balance=None,
            differentiate=False,
            polar_possible=polar_possible,
        )
        return quantities(dE, dC, dH)
    safe_a, safe_b, safe_delta_C = (
        xp.where(regular, v, 0) for v in (delta_a, delta_b, delta_C)
    )
    safe_S_H = xp.where(regular, S_H, 1)
    # Use clip for scalar bounds throughout. Binary maximum can promote
    # a scalar to a device tensor via a host copy during CUDA Graph capture.
    delta_H_squared = xp.where(
        zero_hue, 0, xp.clip(safe_a**2 + safe_b**2 - safe_delta_C**2, 0, None)
    )
    dC = safe_delta_C / S_C
    dL = xp.where(xp.abs(L) < limit, L, 0)
    dE = xp.sqrt(dL**2 + dC**2 + delta_H_squared / safe_S_H**2)
    direct = regular & (xp.abs(L) < limit) & xp.isfinite(dE)
    dH = None if only_distance else xp.sqrt(delta_H_squared) / safe_S_H
    if all_eager(xp, direct):
        return quantities(dE, dC, dH)

    fallback = ~direct
    if (
        only_distance
        and isinstance(polar_possible, bool)
        and sparse_eager(xp, fallback)
    ):

        def compact[T: tuple](group: T) -> T:
            return typing.cast(
                "T", tuple(xp.broadcast_to(v, fallback.shape)[fallback] for v in group)
            )

        compact_operands = _LCHOperands(
            compact(operands.coordinates),
            compact(operands.chromas),
            compact(operands.displacement),
            compact(operands.weighted_lightness_and_scales),
            compact(operands.hue_flags),
        )
        stable, _, _ = _cartesian_LCH(
            xp,
            compact_operands,
            balance=None,
            differentiate=False,
            polar_possible=polar_possible,
        )
        dE[fallback] = stable
        return (dE,)

    stable, stable_C, stable_H = _cartesian_LCH(
        xp, operands, balance=None, differentiate=False, polar_possible=polar_possible
    )
    dE = xp.where(direct, dE, stable)
    if only_distance:
        return (dE,)
    dC, dH = xp.where(regular, dC, stable_C), xp.where(regular, dH, stable_H)
    return dE, L, dC, dH


def _cartesian_LCH(
    xp: ProtocolArrayNamespace,
    operands: _LCHOperands,
    *,
    balance: NDArrayFloat | None,
    differentiate: bool,
    polar_possible: bool | NDArrayBoolean = True,
) -> tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat | None]:
    """Evaluate the same weighted LCH distance near cancellation or overflow.

    This form also supplies the scalar derivative through zero hue, where
    differentiating the separately returned unsigned hue would encounter a kink.
    """
    coordinates, chromas, displacement, weights, hue_flags = operands
    a_1, b_1, a_2, b_2 = coordinates
    C_1, C_2 = chromas
    delta_a, delta_b = displacement
    L, S_C, S_H = weights
    neutral_1, neutral_2, zero_hue, orientation = hue_flags
    length = partial(_radius, xp) if differentiate else xp.hypot
    # (C1 - C2)(C1 + C2) = (a_1 + a_2) delta_a + (b_1 + b_2) delta_b.
    # This projection retains small differences between nearly equal norms.
    denom = xp.where(neutral_1 & neutral_2, 1, C_1 + C_2)
    divide = partial(_quotient, xp) if differentiate else truediv
    ux, uy = divide(a_1 + a_2, denom), divide(b_1 + b_2, denom)
    delta_chroma = ux * delta_a + uy * delta_b
    r1, r2 = xp.where(neutral_1, 1, C_1), xp.where(neutral_2, 1, C_2)
    unit_vectors = (
        (a_1 / r1, b_1 / r1, a_2 / r2, b_2 / r2)
        if differentiate or polar_possible is not False
        else None
    )
    if differentiate and unit_vectors is not None:
        delta_chroma = -_radial_difference(xp, coordinates, unit_vectors, -delta_chroma)
    H = None
    if polar_possible is not False and unit_vectors is not None:
        x1, y1, x2, y2 = unit_vectors
        # The unweighted hue equals the chord between unit hue vectors times
        # sqrt(C1*C2). Separate square roots keep tiny positive products.
        chord = xp.hypot(x1 - x2, y1 - y2)
        roots = xp.sqrt(r1), xp.sqrt(r2)
        hue = roots[0] * roots[1] * chord
        # When normalization loses the angle, use cross(u1, p2 - p1).
        # Its magnitude divided by cos(theta/2) gives the half-angle chord
        # after adjusting for the two radii.
        near = ~zero_hue & (
            (chord == 0) | (xp.hypot(delta_a, delta_b) <= xp.minimum(r1, r2) / 2)
        )
        cos_half = xp.where(near, xp.hypot(x1 + x2, y1 + y2) / 2, 1)
        chord_hue = (
            xp.abs(x1 * delta_b - y1 * delta_a)
            * (xp.sqrt(xp.where(near, r1, 1)) / xp.sqrt(xp.where(near, r2, 1)))
            / cos_half
        )
        hue = xp.where(near, chord_hue, hue)
        if differentiate:
            hue = _hue_difference(
                xp,
                coordinates,
                unit_vectors,
                roots,
                hue,
                orientation=typing.cast("NDArrayInt", orientation),
                signed=False,
            )
        hue = xp.where(zero_hue, 0, hue)
        H = hue / S_H
    C = delta_chroma / S_C

    # Let v be the Cartesian difference and u the sum of the two chromatic
    # vectors divided by C1 + C2. Then u.v = delta_C and the squared
    # chromatic distance is (v.v + alpha * (u.v)**2) / S_H**2.
    # Choose beta so that 2 beta + beta**2 (u.u) = alpha. The vector
    # v + beta u delta_C then has this squared length before division by S_H.
    # For distinct chromatic colours this norm is smooth through zero hue.
    alpha = (S_H / S_C) ** 2 - 1
    polar = xp.abs(S_H / S_C) <= math.sqrt(xp.finfo(C.dtype).eps)
    if polar_possible is not True:
        polar = polar & polar_possible
    if differentiate:
        alpha = xp.where(polar, 0, alpha)
    beta = alpha / (1 + xp.sqrt(xp.clip(1 + alpha * (ux**2 + uy**2), 0, None)))
    vx, vy = (
        divide(delta_a + beta * ux * delta_chroma, S_H),
        divide(delta_b + beta * uy * delta_chroma, S_H),
    )
    if balance is not None:
        inverse_balance = 1 / balance
        vx, vy, C = (
            with_partials(xp, v, (v,), (inverse_balance,)) for v in (vx, vy, C)
        )
        if H is not None:
            H = with_partials(xp, H, (H,), (inverse_balance,))
    distance = length(length(L, vx), vy)
    # For widely separated weights alpha rounds to -1 and the Cartesian
    # chord can lose the entire radial term. Use the weighted components.
    if H is not None:
        distance = xp.where(polar, length(length(L, C), H), distance)
    return distance, C, H


def _radial_difference(
    xp: ProtocolArrayNamespace,
    coordinates: _ChromaCoordinates,
    unit_vectors: _ChromaCoordinates,
    projected: NDArrayFloat,
) -> NDArrayFloat:
    """
    Use the accurate difference of norms with its radial derivatives.

    Parameters
    ----------
    xp
        Array namespace.
    coordinates, unit_vectors
        Chromatic coordinates in Lab units and normalized hue vectors,
        respectively, ordered first a*, first b*, second a*, second b*.
        CIEDE2000 uses adjusted coordinates.
    projected
        Second minus first chroma in Lab units. All arrays broadcast to
        the colour-pair shape.

    Returns
    -------
    :class:`numpy.ndarray`
        Chroma difference with radial partials for each pair.
    """
    u1, v1, u2, v2 = unit_vectors
    return with_partials(xp, projected, coordinates, (-u1, -v1, u2, v2))


def _hue_difference(
    xp: ProtocolArrayNamespace,
    coordinates: _ChromaCoordinates,
    unit_vectors: _ChromaCoordinates,
    roots: _ChromaPair,
    value: NDArrayFloat,
    *,
    orientation: NDArrayInt,
    signed: bool,
) -> NDArrayFloat:
    """
    Differentiate the half-angle chord using the two unit hue vectors.

    Parameters
    ----------
    xp
        Array namespace.
    coordinates, unit_vectors
        Chromatic coordinates in Lab units and normalized hue vectors,
        respectively. Both groups are ordered first a*, first b*, second a*,
        second b*, using adjusted coordinates for CIEDE2000. All arrays
        broadcast to the colour-pair shape.
    roots
        Square roots of the first and second chroma magnitudes in that order.
    value
        Computed hue difference, in Lab units, in the colour-pair shape.
    orientation
        Sign of the cross product of the two chromatic vectors.
    signed
        Whether to differentiate the signed rather than unsigned chord.

    Returns
    -------
    :class:`numpy.ndarray`
        Hue difference with its Cartesian partials.
    """
    u1, v1, u2, v2 = ordered(xp, unit_vectors)
    # The Lab partials point perpendicular to the mean hue. For nearby
    # hues rotate their sum. For distant hues their difference gives
    # the same direction without cancellation near 180 degrees.
    wide = u1 * u2 + v1 * v2 < 0
    nx = xp.where(wide, u1 - u2, v1 + v2)
    ny = xp.where(wide, v1 - v2, -(u1 + u2))
    norm = xp.hypot(nx, ny)
    sign = xp.where(wide if signed else ~wide, orientation, 1)
    divisor = xp.where(norm == 0, 1, norm)
    nx, ny = ordered(xp, (sign * nx / divisor, sign * ny / divisor))
    root1, root2 = ordered(xp, roots)
    scale1, scale2 = ordered(xp, (root2 / root1, root1 / root2))
    return with_partials(
        xp, value, coordinates, (scale1 * nx, scale1 * ny, -scale2 * nx, -scale2 * ny)
    )


def _sign(xp: typing.Any, value: typing.Any) -> typing.Any:
    """Return a sign without indexed assignment on batched PyTorch tensors."""
    return xp.where(value > 0, 1, xp.where(value < 0, -1, value))


def _directions(
    xp: ProtocolArrayNamespace,
    a_1: NDArrayFloat,
    b_1: NDArrayFloat,
    a_2: NDArrayFloat,
    b_2: NDArrayFloat,
) -> tuple[NDArrayBoolean, NDArrayBoolean, NDArrayFloat, NDArrayFloat, _ChromaPair]:
    """Return neutral flags, scaled hue-angle products and the scaling magnitudes.

    Divide each vector by its largest absolute component. The products retain
    the signs of cos(h2 - h1) and sin(h1 + h2).
    """
    m1, m2 = xp.maximum(xp.abs(a_1), xp.abs(b_1)), xp.maximum(xp.abs(a_2), xp.abs(b_2))
    neutral_1, neutral_2 = m1 == 0, m2 == 0
    scale_1, scale_2 = xp.where(neutral_1, 1, m1), xp.where(neutral_2, 1, m2)
    x1, y1, x2, y2 = a_1 / scale_1, b_1 / scale_1, a_2 / scale_2, b_2 / scale_2
    dot = x1 * x2 + y1 * y2
    sine_sum = x1 * y2 + y1 * x2
    return neutral_1, neutral_2, dot, sine_sum, (m1, m2)


def _hue_cross_sign(
    xp: typing.Any,
    a_1: typing.Any,
    b_1: typing.Any,
    a_2: typing.Any,
    b_2: typing.Any,
    *,
    widened_chroma: bool,
) -> typing.Any:
    """Compare a1*b2 with b1*a2 even when their rounded products are equal."""
    if widened_chroma:
        # Products of two finite binary32 coordinates fit exactly in binary64.
        # As in the significand comparison, non-finite operands contribute zero.
        a_1, b_1, a_2, b_2 = (
            xp.where(xp.isfinite(v), v, 0) for v in (a_1, b_1, a_2, b_2)
        )
        left, right = a_1 * b_2, b_1 * a_2
        return xp.where(left > right, 1, xp.where(left < right, -1, 0))
    left, right = a_1 * b_2, b_1 * a_2
    ordered = xp.isfinite(left) & xp.isfinite(right) & (left != right)
    word = xp.int64 if a_1.dtype == xp.float64 else xp.int32
    if all_eager(xp, ordered):
        return 2 * xp.astype(left > right, word) - 1
    if (
        can_inspect_batch(xp, ordered)
        and a_1.dtype in (xp.float32, xp.float64)
        and hasattr(a_1, "view")
    ):
        equal = (a_1.view(word) == a_2.view(word)) & (b_1.view(word) == b_2.view(word))
        unresolved = ~ordered & ~equal
        if all_eager(xp, ~unresolved):
            return xp.where(ordered, 2 * xp.astype(left > right, word) - 1, 0)
        if sparse_eager(xp, unresolved):
            sign = xp.where(ordered, 2 * xp.astype(left > right, word) - 1, 0)
            axes = (a_1, b_1, a_2, b_2)
            compact = (xp.broadcast_to(v, unresolved.shape)[unresolved] for v in axes)
            exact = _exact_hue_cross_sign(xp, *compact)
            sign[unresolved] = xp.astype(exact, sign.dtype)
            return sign

    return _exact_hue_cross_sign(xp, a_1, b_1, a_2, b_2)


def _product_parts(xp: typing.Any, x: typing.Any, word: typing.Any) -> tuple:
    """Extract the signed significand and exponent without floating-point underflow."""
    if x.dtype not in (xp.float32, xp.float64) or not hasattr(x, "view"):
        info = xp.finfo(x.dtype)
        limit = math.frexp(float(info.max))[1] - 1
        x = xp.where(xp.isfinite(x), x, 0)
        exponent = xp.minimum(xp.floor(xp.log2(xp.where(x == 0, 1, xp.abs(x)))), limit)
        power = xp.exp2(exponent) if hasattr(xp, "exp2") else 2.0**exponent
        mantissa = x / power
        return mantissa, exponent, xp.astype(mantissa * (2 / float(info.eps)), word)

    info = np.finfo("float32" if x.dtype == xp.float32 else "float64")
    implicit = 1 << info.nmant
    exponent_mask = (1 << info.nexp) - 1
    bias = exponent_mask >> 1
    bits = x.view(word)
    exponent = (bits >> info.nmant) & exponent_mask
    fraction = bits & (implicit - 1)
    significand = xp.where(exponent == 0, fraction, fraction | implicit)
    significand = xp.where(exponent == exponent_mask, 0, significand)
    # The significand is a small exactly representable integer, including for
    # subnormal inputs. Its floating exponent gives the normalization shift.
    magnitude = xp.astype(significand, x.dtype).view(word)
    shift = xp.where(significand == 0, 0, bias + info.nmant - (magnitude >> info.nmant))
    significand = significand << shift
    significand = xp.where(bits < 0, -significand, significand)
    exponent = xp.maximum(exponent, xp.ones_like(exponent)) - bias - shift
    return xp.astype(significand, x.dtype) / implicit, exponent, significand


def _exact_hue_cross_sign(
    xp: typing.Any, a_1: typing.Any, b_1: typing.Any, a_2: typing.Any, b_2: typing.Any
) -> typing.Any:
    """Compare the products by exponent, leading mantissa and rounding tail."""
    word = xp.int64 if a_1.dtype == xp.float64 else xp.int32

    def product(x: typing.Any, y: typing.Any) -> tuple:
        mx, ex, ix = _product_parts(xp, x, word)
        my, ey, iy = _product_parts(xp, y, word)
        return mx * my, ex + ey, xp.multiply(ix, iy)

    left, exponent_left, bits_left = product(a_1, b_2)
    right, exponent_right, bits_right = product(b_1, a_2)
    # Each nonzero mantissa has magnitude between 1 and 2, up to rounding
    # at a binade boundary. A scale of eight suffices for widely separated products.
    shift = xp.clip(exponent_left - exponent_right, -3, 3)
    left_scale = 1 << xp.astype(xp.clip(shift, 0, None), word)
    right_scale = 1 << xp.astype(xp.clip(-shift, 0, None), word)
    left = left * xp.astype(left_scale, a_1.dtype)
    right = right * xp.astype(right_scale, a_1.dtype)
    # If the leading products tie, their exact difference fits in one word:
    # each was rounded by at most half an ulp. Modular integer subtraction
    # therefore recovers its sign, including zero for an exact 180-degree tie.
    tail = xp.subtract(
        xp.multiply(bits_left, left_scale), xp.multiply(bits_right, right_scale)
    )
    one = xp.ones_like(tail)
    return xp.where(left == right, _sign(xp, tail), xp.where(left > right, one, -one))


def _close_chroma(
    xp: typing.Any,
    first: typing.Any,
    second: typing.Any,
    *,
    componentwise: bool = False,
) -> typing.Any:
    """Identify close pairs for the cancellation-resistant chroma formulas.

    Subtracting two chromas of similar magnitude can lose half the digits
    when their separation is of order sqrt(machine epsilon) times that
    magnitude. A unit floor also covers pairs close to the neutral axis.
    """
    if componentwise:
        a1, b1 = first[..., 1], first[..., 2]
        a2, b2 = second[..., 1], second[..., 2]
        magnitudes = (
            xp.maximum(xp.abs(a1), xp.abs(b1)),
            xp.maximum(xp.abs(a2), xp.abs(b2)),
        )
        return _close_chroma_components(xp, a1 - a2, b1 - b2, magnitudes)
    a, b = first[..., 1:], second[..., 1:]
    scale = xp.clip(
        xp.maximum(xp.max(xp.abs(a), axis=-1), xp.max(xp.abs(b), axis=-1)), 1, None
    )
    return xp.max(xp.abs(a - b), axis=-1) <= math.sqrt(xp.finfo(a.dtype).eps) * scale


def _close_chroma_components(
    xp: typing.Any, delta_a: typing.Any, delta_b: typing.Any, magnitudes: tuple
) -> typing.Any:
    """Test component-wise proximity using the original chroma magnitudes."""
    scale = xp.clip(xp.maximum(*magnitudes), 1, None)
    return (
        xp.maximum(xp.abs(delta_a), xp.abs(delta_b))
        <= math.sqrt(xp.finfo(delta_a.dtype).eps) * scale
    )


@dataclass
class Attributes_Specification_CIE2000(MixinDataclassArithmetic):
    """
    Define the *CIE 2000* colour-difference formula intermediate attributes.

    Parameters
    ----------
    S_L
        *Lightness* weighting function :math:`S_L`.
    S_C
        *Chroma* weighting function :math:`S_C`.
    S_H
        *Hue* weighting function :math:`S_H`.
    delta_L_p
        Adjusted *lightness* difference :math:`\\Delta L'`.
    delta_C_p
        Adjusted *chroma* difference :math:`\\Delta C'`.
    delta_H_p
        Adjusted *hue* difference :math:`\\Delta H'`.
    R_T
        Rotation term :math:`R_T`.
    """

    S_L: float | NDArrayFloat | None = field(default_factory=lambda: None)
    S_C: float | NDArrayFloat | None = field(default_factory=lambda: None)
    S_H: float | NDArrayFloat | None = field(default_factory=lambda: None)
    delta_L_p: float | NDArrayFloat | None = field(default_factory=lambda: None)
    delta_C_p: float | NDArrayFloat | None = field(default_factory=lambda: None)
    delta_H_p: float | NDArrayFloat | None = field(default_factory=lambda: None)
    R_T: float | NDArrayFloat | None = field(default_factory=lambda: None)


def intermediate_attributes_CIE2000(
    Lab_1: Domain100, Lab_2: Domain100
) -> Attributes_Specification_CIE2000:
    """
    Compute intermediate attributes for CIE 2000 colour difference calculation
    between two specified *CIE L\\*a\\*b\\** colourspace arrays.

    The intermediate attributes include the lightness, chroma, and hue
    weighting functions (S_L, S_C, S_H), as well as the adjusted colour
    differences (delta_L_p, delta_C_p, delta_H_p) and the rotation term (R_T)
    required for computing :math:`\\Delta E_{00}`.

    Parameters
    ----------
    Lab_1
        *CIE L\\*a\\*b\\** colourspace array 1.
    Lab_2
        *CIE L\\*a\\*b\\** colourspace array 2.

    Returns
    -------
    :class:`numpy.ndarray`
        Intermediate attributes to compute the difference :math:`\\Delta E_{00}`.

    Notes
    -----
    +------------+-----------------------+-------------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**     |
    +============+=======================+===================+
    | ``Lab_1``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+
    | ``Lab_2``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+

    References
    ----------
    :cite:`Melgosa2013b`, :cite:`Sharma2004`, :cite:`Sharma2005b`

    Examples
    --------
    >>> import numpy as np
    >>> Lab_1 = np.array([48.99183622, -0.10561667, 400.65619925])
    >>> Lab_2 = np.array([50.65907324, -0.11671910, 402.82235718])
    >>> intermediate_attributes_CIE2000(Lab_1, Lab_2)  # doctest: +ELLIPSIS
    Attributes_Specification_CIE2000(S_L=np.float64(1.0001021...), \
S_C=np.float64(19.0782682...), S_H=np.float64(4.7226695...), \
delta_L_p=np.float64(1.6672370...), delta_C_p=np.float64(2.1661609...), \
delta_H_p=np.float64(0.0105030...), R_T=np.float64(-3...))
    """

    values = evaluate(_CIE2000, Lab_1, Lab_2, mode=EvaluationMode.INTERMEDIATES)
    return Attributes_Specification_CIE2000(*values)


class _CIE2000Attributes(NamedTuple):
    """Terms of the CIEDE2000 formula in public attribute order."""

    S_L: NDArrayFloat
    S_C: NDArrayFloat
    S_H: NDArrayFloat
    delta_L: NDArrayFloat
    delta_C: NDArrayFloat
    delta_H: NDArrayFloat
    rotation: NDArrayFloat


class _CIE2000Gradient(NamedTuple):
    """Cartesian chroma differences, scale difference and hue domains."""

    displacement: _ChromaPair
    smaller_chroma: NDArrayFloat
    scale_difference: NDArrayFloat
    neutral_1: NDArrayBoolean
    neutral_2: NDArrayBoolean
    opposite: NDArrayBoolean
    red_wrap: NDArrayBoolean


def _CIE2000_intermediates(
    xp: ProtocolArrayNamespace,
    first: NDArrayFloat,
    second: NDArrayFloat,
    *,
    differentiate: bool,
) -> IntermediateValues:
    """Evaluate the seven intermediate attributes and their derivatives."""
    widened = False
    if differentiate:
        dtype = first.dtype
        first, second = _diagnostic_inputs(xp, first, second)
        widened = dtype == xp.float32 and first.dtype == xp.float64
    attributes, gradient = _terms_CIE2000(
        xp, first, second, differentiate=differentiate, widened_chroma=widened
    )
    if gradient is None:
        return typing.cast("IntermediateValues", tuple(attributes))

    ref, sample = (first[..., 1], first[..., 2]), (second[..., 1], second[..., 2])
    neutral_1, neutral_2 = gradient.neutral_1, gradient.neutral_2
    opposite, red_wrap = gradient.opposite, gradient.red_wrap
    chroma = (neutral_1, ref), (neutral_2, sample)
    hue_scale = (
        *_hue_partials(ref, neutral_1, opposite),
        *_hue_partials(sample, neutral_2, opposite),
    )
    # With one colour held neutral the signed chord is identically zero.
    hue = (
        *_hue_partials(ref, neutral_1 & ~neutral_2, opposite),
        *_hue_partials(sample, neutral_2 & ~neutral_1, opposite),
    )
    rotation = (
        *_hue_partials(ref, neutral_1 & ~neutral_2, opposite | red_wrap),
        *_hue_partials(sample, neutral_2 & ~neutral_1, opposite | red_wrap),
    )
    return (
        attributes.S_L,
        mark_undefined(xp, attributes.S_C, *chroma),
        mark_undefined(xp, attributes.S_H, *hue_scale),
        attributes.delta_L,
        mark_undefined(xp, attributes.delta_C, *chroma),
        mark_undefined(xp, attributes.delta_H, *hue),
        mark_undefined(xp, attributes.rotation, *rotation),
    )


def _terms_CIE2000(
    xp: ProtocolArrayNamespace,
    first: NDArrayFloat,
    second: NDArrayFloat,
    *,
    differentiate: bool,
    widened_chroma: bool = False,
) -> tuple[_CIE2000Attributes, _CIE2000Gradient | None]:
    """Compute CIEDE2000 attributes and the Cartesian terms used for AD."""
    L_1, a_1, b_1 = (first[..., i] for i in range(3))
    L_2, a_2, b_2 = (second[..., i] for i in range(3))
    if differentiate:
        # Keep the JAX barriers separate. When one Lab input is fixed,
        # a joint barrier mixes constant and differentiable tangents.
        # Keep b* in the original expression to preserve rounding in the
        # derivative of the squared distance near a match.
        L_1, a_1 = ordered(xp, (L_1, a_1))
        L_2, a_2 = ordered(xp, (L_2, a_2))
    length = partial(_radius, xp) if differentiate else xp.hypot
    C_1, C_2 = length(a_1, b_1), length(a_2, b_2)

    # The compensation G stretches the a* axis most strongly near neutral.
    C_bar_ab = (C_1 + C_2) / 2
    G = 0.5 * (1 - _chroma_root(xp, C_bar_ab, differentiate))
    factor = 1 + G
    a_p_1, a_p_2 = factor * a_1, factor * a_2
    C_p_1, C_p_2 = length(a_p_1, b_1), length(a_p_2, b_2)

    neutral_1, neutral_2, dot, sine_sum, magnitudes = _directions(
        xp, a_1, b_1, a_2, b_2
    )
    # The sign selects the hue arc at its discontinuity. Dividing each
    # vector by its largest component can round distinct directions onto the tie.
    cross = _hue_cross_sign(xp, a_1, b_1, a_2, b_2, widened_chroma=widened_chroma)
    orientation = neutral_1, neutral_2, cross, dot, sine_sum
    neutral, both = neutral_1 | neutral_2, neutral_1 & neutral_2
    r1, r2 = xp.where(neutral_1, 1, C_p_1), xp.where(neutral_2, 1, C_p_2)
    adjusted = a_p_1, b_1, a_p_2, b_2
    unit_vectors = (
        (a_p_1 / r1, b_1 / r1, a_p_2 / r2, b_2 / r2) if differentiate else None
    )
    delta_h_p, h_bar_p = _hue_angles_CIE2000(
        xp, adjusted, (C_p_1, C_p_2), orientation, differentiate=differentiate
    )
    C_bar_p = (C_p_1 + C_p_2) / 2

    delta_L_p = L_2 - L_1
    # Delta C' = C2' - C1'. The difference-of-squares identity retains
    # its low bits when the two adjusted chromas nearly match.
    denom = xp.where(both, 1, C_p_1 + C_p_2)
    delta_a, delta_b = a_2 - a_1, b_2 - b_1
    if differentiate and delta_b.ndim and not widened_chroma:
        # Keep the b* difference shared by the proximity test and both
        # derivative terms. XLA handles scalar and widened inputs better
        # without the barrier.
        delta_b = ordered(xp, delta_b)
    close = _close_chroma_components(xp, delta_a, delta_b, magnitudes)
    delta_a = factor * delta_a
    delta_C_p = ((a_p_1 + a_p_2) / denom) * delta_a + ((b_1 + b_2) / denom) * delta_b
    delta_C_p = (
        _radial_difference(xp, adjusted, unit_vectors, delta_C_p)
        if unit_vectors is not None
        else xp.where(close, delta_C_p, C_p_2 - C_p_1)
    )
    delta_H_p = _signed_hue(
        xp,
        adjusted,
        (r1, r2),
        (delta_a, delta_b),
        delta_h_p,
        orientation=cross,
        unit_vectors=unit_vectors,
        near_parallel=close & (dot > 0) & ~neutral,
        differentiate=differentiate,
    )
    delta_H_p = xp.where(neutral, 0, delta_H_p)

    # S_L, S_C and S_H weight the lightness, chroma and hue differences.
    S_L = _lightness_weight_CIE2000(xp, L_1, L_2, differentiate=differentiate)
    T = (
        1
        - 0.17 * xp.cos((h_bar_p - 30) * (math.pi / 180))
        + 0.24 * xp.cos((2 * h_bar_p) * (math.pi / 180))
        + 0.32 * xp.cos((3 * h_bar_p + 6) * (math.pi / 180))
        - 0.20 * xp.cos((4 * h_bar_p - 63) * (math.pi / 180))
    )
    S_C, S_H = 1 + 0.045 * C_bar_p, 1 + 0.015 * C_bar_p * T

    # R_T couples chroma and hue, most strongly near blue (275 degrees).
    R_T = _rotation_CIE2000(
        xp,
        adjusted,
        unit_vectors,
        (r1, r2),
        mean_chroma=C_bar_p,
        mean_hue=h_bar_p,
        neutral=neutral,
    )
    if unit_vectors is None:
        return _CIE2000Attributes(
            S_L, S_C, S_H, delta_L_p, delta_C_p, delta_H_p, R_T
        ), None
    R_T = xp.where(both, 0, R_T)

    # The mean hue wraps at red and the shortest arc changes at opposite hues.
    red_wrap = (a_1 > 0) & (a_2 > 0) & (sine_sum == 0)
    opposite = (cross == 0) & (dot < 0)
    cartesian = _CIE2000Gradient(
        (delta_a, delta_b),
        xp.minimum(C_p_1, C_p_2),
        # Preserve the difference of the weights even if both round to one.
        C_bar_p * (0.015 * T - 0.045),
        neutral_1,
        neutral_2,
        opposite,
        red_wrap,
    )
    return _CIE2000Attributes(
        S_L, S_C, S_H, delta_L_p, delta_C_p, delta_H_p, R_T
    ), cartesian


def _lightness_weight_CIE2000(
    xp: typing.Any, L_1: typing.Any, L_2: typing.Any, *, differentiate: bool
) -> typing.Any:
    """Evaluate 1 + 0.015 x**2 / sqrt(20 + x**2) at x = L_bar - 50."""
    length = partial(_radius, xp) if differentiate else xp.hypot
    offset = (L_1 / 2 + L_2 / 2) - 50
    if differentiate:
        # A rounded mean can erase a half-step around 50 and give S_L a
        # zero slope. Centre the lightnesses first in that neighbourhood.
        # For opposite signs, add first to preserve their cancellation.
        offset = xp.where(
            (L_1 > 0) & (L_2 > 0), (L_1 - 50) / 2 + (L_2 - 50) / 2, offset
        )
    lightness_radius = length(offset, xp.full_like(offset, math.sqrt(20)))
    # With r = hypot(offset, sqrt(20)), offset**2/r = r - 20/r.
    # Use this identity when squaring the lightness would overflow.
    S_L = 1 + 0.015 * (lightness_radius - 20 / lightness_radius)
    if not differentiate:
        normal = xp.abs(offset) < math.sqrt(float(xp.finfo(offset.dtype).max))
        square = xp.where(normal, offset, 0) ** 2
        S_L = xp.where(normal, 1 + (0.015 * square) / xp.sqrt(20 + square), S_L)
    return S_L


def _hue_angles_CIE2000(
    xp: ProtocolArrayNamespace,
    coordinates: _ChromaCoordinates,
    chromas: _ChromaPair,
    orientation: tuple[
        NDArrayBoolean, NDArrayBoolean, NDArrayInt, NDArrayFloat, NDArrayFloat
    ],
    *,
    differentiate: bool,
) -> _ChromaPair:
    """
    Return the signed angle on the shorter arc and the mean adjusted hue.

    Parameters
    ----------
    xp
        Array namespace.
    coordinates
        First adjusted a*, first b*, second adjusted a*, second b* in Lab units.
    chromas
        First and second adjusted chroma in Lab units.
    orientation
        First and second neutral masks, cross-product sign, scaled dot
        product and scaled sine of the hue sum. These unitless arrays
        broadcast with the coordinates to the colour-pair shape.
    differentiate
        Whether to attach Cartesian angular derivatives.

    Returns
    -------
    :class:`tuple`
        Signed hue difference and mean hue in degrees for each pair.
    """
    a_p_1, b_1, a_p_2, b_2 = coordinates
    neutral_1, neutral_2, cross, dot, sine_sum = orientation
    neutral = neutral_1 | neutral_2
    opposite = (cross == 0) & (dot < 0)
    if differentiate:
        h_p_1, h_p_2 = (
            _hue_degrees(xp, a_p_1, b_1, chromas[0]),
            _hue_degrees(xp, a_p_2, b_2, chromas[1]),
        )
    else:
        h_p_1, h_p_2 = (
            xp_degrees(xp.atan2(b_1, a_p_1)) % 360,
            xp_degrees(xp.atan2(b_2, a_p_2)) % 360,
        )
        h_p_1, h_p_2 = xp.where(neutral_1, 0, h_p_1), xp.where(neutral_2, 0, h_p_2)
    diff, total = h_p_2 - h_p_1, h_p_1 + h_p_2
    # The sign of sin(h2-h1) distinguishes the two sides even when
    # subtracting rounded angles gives exactly 180 degrees. A positive
    # scaling of the a-axis preserves this orientation and exact collinearity.
    # At exactly 180 degrees CIEDE2000 keeps the signed difference and
    # averages the two hue angles directly (Sharma et al., Eqs. 10 and 14).
    # Subtracting two atan2 results can put an exact tie just above 180.
    sign = _sign(xp, diff)
    diff = xp.where(opposite, sign * 180, diff)
    wrap = xp.where(
        (cross != 0) & (dot < 0), (cross > 0) != (diff > 0), xp.abs(diff) > 180
    )
    delta_h_p = xp.where(neutral, 0, xp.where(wrap, diff - sign * 360, diff))
    # On a wrapped arc, sin(h1+h2) also distinguishes sums below and
    # above 360. The rotation term takes different values at 0 and 360.
    below_turn = xp.where(sine_sum != 0, sine_sum < 0, total < 360)
    h_bar_p = xp.where(
        neutral,
        total,
        xp.where(wrap, xp.where(below_turn, total + 360, total - 360), total) / 2,
    )
    return delta_h_p, h_bar_p


def _root_logs(xp: ProtocolArrayNamespace, chroma: NDArrayFloat) -> _ChromaPair:
    """Return log(f) and log(f') for f = sqrt(C**7 / (C**7 + 25**7))."""
    safe = xp.where(chroma == 0, 25, chroma)
    t = safe / 25
    small = t <= 1
    ts, tl = xp.where(small, t, 1), xp.where(small, 1, t)
    log_t = xp.log(t)
    log_denominator = xp.log1p(xp.where(small, ts**7, tl**-7))
    return (
        xp.where(small, 3.5 * log_t - 0.5 * log_denominator, -0.5 * log_denominator),
        xp.where(
            small,
            math.log(3.5 / 25) + 2.5 * log_t - 1.5 * log_denominator,
            math.log(3.5) - xp.log(safe) - 7 * log_t - 1.5 * log_denominator,
        ),
    )


def _chroma_root(
    xp: ProtocolArrayNamespace, chroma: NDArrayFloat, differentiate: bool
) -> NDArrayFloat:
    """Evaluate sqrt(C**7 / (C**7 + 25**7)) for the G and R_C terms."""
    if differentiate:
        log_value, log_slope = _root_logs(xp, chroma)
        value = xp.where(chroma == 0, 0, xp.exp(log_value))
        slope = xp.where(chroma == 0, 0, xp.exp(log_slope))
        return with_partials(xp, value, (chroma,), (slope,))
    if chroma.dtype == getattr(xp, "float16", None):
        t = chroma / 25
        ts, tl = xp.where(t <= 1, t, 1), xp.where(t <= 1, 1, t)
        return xp.where(t <= 1, ts**3.5 / xp.sqrt(1 + ts**7), 1 / xp.sqrt(1 + tl**-7))
    # In float32 and float64 the root rounds to one before C**7 overflows.
    large = chroma >= float(xp.finfo(chroma.dtype).max) ** (1 / 7)
    safe = xp.where(large, 0, chroma)
    power = safe**7
    ratio = power / (power + 25.0**7)
    if all_eager(xp, ~large & ((ratio != 0) | (safe == 0))):
        return xp.sqrt(ratio)
    # When the seventh-power ratio rounds to zero, factor its square root
    # into a cube and a square root of the original chroma.
    small_numerator = safe**3 * xp.sqrt(safe)
    return xp.where(
        large,
        1,
        xp.where(
            ratio == 0, small_numerator / xp.sqrt(power + 25.0**7), xp.sqrt(ratio)
        ),
    )


def _rotation_CIE2000(
    xp: ProtocolArrayNamespace,
    coordinates: _ChromaCoordinates,
    unit_vectors: _ChromaCoordinates | None,
    radii: _ChromaPair,
    *,
    mean_chroma: NDArrayFloat,
    mean_hue: NDArrayFloat,
    neutral: NDArrayBoolean,
) -> NDArrayFloat:
    """
    Evaluate the rotation term and, if requested, its Cartesian partials.

    Parameters
    ----------
    xp
        Array namespace.
    coordinates, unit_vectors
        Adjusted chromatic coordinates in Lab units and normalized hue
        vectors. Each group is ordered first a*, first b*, second a*, second b*.
        Pass no unit vectors for value-only evaluation.
    radii
        First and second adjusted chroma in Lab units, with zeros replaced by one.
    mean_chroma, mean_hue
        Mean adjusted chroma in Lab units and mean hue in degrees.
    neutral
        Mask for pairs with at least one neutral colour. All operands
        broadcast to the colour-pair shape.

    Returns
    -------
    :class:`numpy.ndarray`
        Unitless rotation term for each pair.
    """
    z = (mean_hue - 275) / 25
    z_squared = z**2
    delta_theta = 30 * xp.exp(-z_squared)
    rotation = -xp.sin((2 * delta_theta) * (math.pi / 180))
    if unit_vectors is None:
        return rotation * (2 * _chroma_root(xp, mean_chroma, differentiate=False))

    log_f, log_df = _root_logs(xp, mean_chroma)
    chroma_root = xp.where(mean_chroma == 0, 0, xp.exp(log_f))
    value = rotation * (2 * chroma_root)

    # Include the inverse radius before rounding the tiny angular derivative.
    u1, v1, u2, v2 = unit_vectors
    r1, r2 = radii
    log_angle = math.log(math.pi / 3) - z_squared
    angle = xp.exp(log_angle)
    safe_angle = xp.where(angle == 0, 1, angle)
    sinc = xp.where(angle == 0, 1, xp.sin(safe_angle) / safe_angle)
    radial = -xp.exp(log_df + log_angle + xp.log(sinc))
    log_z = xp.log(xp.where(z == 0, 1, xp.abs(z)))
    common = log_f + log_angle + log_z + math.log(2 * 180 / (25 * math.pi))
    angular = _sign(xp, z) * xp.cos(angle)
    # For one neutral colour the mean hue is the other hue in full.
    angular = xp.where(neutral, 2 * angular, angular)
    partials = []
    for u, v, r in ((u1, v1, r1), (u2, v2, r2)):
        slope = angular * xp.exp(common - xp.log(r))
        partials.extend((radial * u - slope * v, radial * v + slope * u))
    return with_partials(xp, value, coordinates, tuple(partials))


def _signed_hue(
    xp: ProtocolArrayNamespace,
    coordinates: _ChromaCoordinates,
    radii: _ChromaPair,
    displacement: _ChromaPair,
    delta_h_p: NDArrayFloat,
    *,
    orientation: NDArrayInt,
    near_parallel: NDArrayBoolean,
    unit_vectors: _ChromaCoordinates | None,
    differentiate: bool,
) -> NDArrayFloat:
    """
    Evaluate delta_H_prime = 2 sqrt(C1_prime C2_prime) sin(delta_h_prime/2).

    Parameters
    ----------
    xp
        Array namespace.
    coordinates
        First adjusted a*, first b*, second adjusted a*, second b* in Lab units.
    radii
        First and second adjusted chroma in Lab units, with zeros replaced by one.
    displacement
        Second minus first adjusted a* and b*, in Lab units.
    delta_h_p
        Signed angle in degrees.
    orientation
        Cross-product sign of the original chromatic vectors.
    near_parallel
        Mask selecting the cancellation-resistant chord.
    unit_vectors
        Normalized hue vectors in coordinate order. All arrays broadcast
        to the colour-pair shape.
    differentiate
        Whether to attach Cartesian partials.

    Returns
    -------
    :class:`numpy.ndarray`
        Signed hue difference in Lab units for each pair.

    Notes
    -----
    Near a match, the Cartesian cross product retains the small angle
    lost when subtracting two rounded hue angles. Using
    sin(h) = 2 sin(h/2) cos(h/2) gives the equivalent chord expression below.
    """
    a_p_1, b_1, a_p_2, b_2 = coordinates
    r1, r2 = radii
    delta_a, delta_b = displacement
    half = (delta_h_p / 2) * (math.pi / 180)
    roots = xp.sqrt(r1), xp.sqrt(r2)
    product_root = roots[0] * roots[1]
    needs_chord = not all_eager(xp, ~near_parallel)
    if not differentiate:
        # Keep the normal product's rounding. Split the roots if that
        # product is subnormal or either radius could overflow it.
        bound = math.sqrt(float(xp.finfo(r1.dtype).max))
        large = (r1 >= bound) | (r2 >= bound)
        product = xp.where(large, 0, r1) * xp.where(large, 0, r2)
        product_root = xp.where(
            (product >= float(xp.finfo(r1.dtype).smallest_normal)) & ~large,
            xp.sqrt(product),
            product_root,
        )
        delta_H_p = 2 * product_root * xp.sin(half)
        if not needs_chord:
            return delta_H_p
    if unit_vectors is None:
        unit_vectors = a_p_1 / r1, b_1 / r1, a_p_2 / r2, b_2 / r2
    x1, y1, x2, y2 = unit_vectors
    if differentiate:
        chord = xp.hypot(x1 - x2, y1 - y2)
        delta_H_p = xp.where(
            x1 * x2 + y1 * y2 > 0,
            orientation * product_root * chord,
            2 * product_root * xp.sin(half),
        )
    if needs_chord:
        # For nearly identical vectors, cross(x1, x2-x1) retains the angular
        # difference lost by subtracting two rounded polar angles.
        near_parallel = near_parallel & (r1 / 2 < r2) & (r2 / 2 < r1)
        cos_half = xp.where(near_parallel, xp.cos(half), 1)
        chord_hue = (
            (
                x1 * xp.where(near_parallel, delta_b, 0)
                - y1 * xp.where(near_parallel, delta_a, 0)
            )
            * (
                xp.sqrt(xp.where(near_parallel, r1, 1))
                / xp.sqrt(xp.where(near_parallel, r2, 1))
            )
            / cos_half
        )
        delta_H_p = xp.where(near_parallel, chord_hue, delta_H_p)
    if differentiate:
        return _hue_difference(
            xp,
            coordinates,
            unit_vectors,
            roots,
            delta_H_p,
            # At 180 degrees the cross product vanishes. The signed arc
            # still determines the derivative along either radius.
            orientation=xp.where(
                orientation == 0,
                xp.astype(_sign(xp, delta_h_p), orientation.dtype),
                orientation,
            ),
            signed=True,
        )
    return delta_H_p


@dataclass
class DeltaE_Specification_CIE2000(MixinDataclassArithmetic):
    """
    Define the *CIE 2000* colour difference specification.

    This data structure is returned by
    :func:`colour.difference.delta_E_CIE2000` when ``additional_data=True``.

    Parameters
    ----------
    dE
        Colour difference :math:`\\Delta E_{00}`.
    dL
        Weighted *lightness* difference :math:`\\Delta L' / (k_L S_L)`.
    dC
        Weighted *chroma* difference :math:`\\Delta C' / (k_C S_C)`.
    dH
        Weighted *hue* difference :math:`\\Delta H' / (k_H S_H)`.

    Notes
    -----
    -   The returned components include the selected preset or custom
        parametric factors.
    """

    dE: NDArrayFloat | None = field(default_factory=lambda: None)
    dL: NDArrayFloat | None = field(default_factory=lambda: None)
    dC: NDArrayFloat | None = field(default_factory=lambda: None)
    dH: NDArrayFloat | None = field(default_factory=lambda: None)


@typing.overload
def delta_E_CIE2000(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool = ...,
    *,
    additional_data: Literal[False] = False,
    k_L: float = ...,
    k_C: float = ...,
    k_H: float = ...,
) -> NDArrayFloat: ...


@typing.overload
def delta_E_CIE2000(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool = ...,
    *,
    additional_data: Literal[True],
    k_L: float = ...,
    k_C: float = ...,
    k_H: float = ...,
) -> DeltaE_Specification_CIE2000: ...


def delta_E_CIE2000(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool | EllipsisType = ...,
    additional_data: bool = False,
    *,
    k_L: float | None = None,
    k_C: float | None = None,
    k_H: float | None = None,
) -> NDArrayFloat | DeltaE_Specification_CIE2000:
    """
    Compute the colour difference :math:`\\Delta E_{00}` between two specified
    *CIE L\\*a\\*b\\** colourspace arrays using the *CIE 2000* recommendation.

    Parameters
    ----------
    Lab_1
        *CIE L\\*a\\*b\\** colourspace array 1.
    Lab_2
        *CIE L\\*a\\*b\\** colourspace array 2.
    textiles
        Use :math:`k_L=2,\\ k_C=k_H=1` for textiles. With ``False`` or
        no arguments beyond the two colours, all three factors are one.
    additional_data
        Whether to output additional data.
    k_L, k_C, k_H
        Positive, finite lightness, chroma and hue factors. Supply all three
        together and omit ``textiles``, even when it would be ``False``.
        The factors are fixed scalars for both Lab gradients.

    Returns
    -------
    :class:`numpy.ndarray` or :class:`DeltaE_Specification_CIE2000`
        Colour difference :math:`\\Delta E_{00}`.

    Raises
    ------
    ValueError
        If factors are missing, non-positive, non-finite or
        combined with an explicit ``textiles`` argument.

    Notes
    -----
    +------------+-----------------------+-------------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**     |
    +============+=======================+===================+
    | ``Lab_1``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+
    | ``Lab_2``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+

    The adjusted lightness, chroma and signed hue differences are divided
    by their respective weights to give :math:`dL, dC, dH`. The rotation
    term :math:`R_T` couples chroma and hue most strongly in the blue region.

    .. math::

        \\Delta E_{00} = \\sqrt{dL^2+dC^2+dH^2+R_T\\,dC\\,dH}.

    -   Parametric factors :math:`k_L=k_C=k_H=1` weights under
        *reference conditions*:

        -   Illumination: D65 source
        -   Illuminance: 1000 lx
        -   Observer: Normal colour vision
        -   Background field: Uniform, neutral gray with :math:`L^*=50`
        -   Viewing mode: Object
        -   Sample size: Greater than 4 degrees
        -   Sample separation: Direct edge contact
        -   Sample colour-difference magnitude: Lower than 5.0
            :math:`\\Delta E_{00}`
        -   Sample structure: Homogeneous (without texture)

    -   At identical finite Lab inputs the scalar distance has a cusp. For automatic
        differentiation we choose a zero Lab gradient there. This first-order
        convention gives a zero gradient when the returned distance is squared.
        Higher derivatives at the match require separate treatment.
    -   Gradients can be undefined when only one colour is neutral (see the
        example below).
    -   At opposite hues, the distance can jump and its gradient is undefined
        :cite:`Sharma2004,Sharma2005b`.

    References
    ----------
    :cite:`Melgosa2013b`, :cite:`Sharma2004`, :cite:`Sharma2005b`

    Examples
    --------
    >>> import numpy as np
    >>> Lab_1 = np.array([48.99183622, -0.10561667, 400.65619925])
    >>> Lab_2 = np.array([50.65907324, -0.11671910, 402.82235718])
    >>> delta_E_CIE2000(Lab_1, Lab_2)  # doctest: +ELLIPSIS
    np.float64(1.6709303...)
    >>> delta_E_CIE2000(
    ...     Lab_1,
    ...     Lab_2,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_CIE2000(dE=np.float64(1.6709303...), \
dL=np.float64(1.6670667...), dC=np.float64(0.1135407...), \
dH=np.float64(0.0022239...))
    >>> delta_E_CIE2000(Lab_1, Lab_2, textiles=True)  # doctest: +ELLIPSIS
    np.float64(0.8412338...)
    >>> delta_E_CIE2000(
    ...     Lab_1,
    ...     Lab_2,
    ...     textiles=True,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_CIE2000(dE=np.float64(0.8412338...), \
dL=np.float64(0.8335333...), dC=np.float64(0.1135407...), \
dH=np.float64(0.0022239...))

    >>> delta_E_CIE2000(Lab_1, Lab_2, k_L=1.5, k_C=2, k_H=0.75)  # doctest: +ELLIPSIS
    np.float64(1.1128308...)

    The one-sided slope of squared colour difference grows without bound for
    this neutral-blue pair as the perturbation approaches zero:

    >>> neutral = np.array([50.0, 0.0, 0.0])
    >>> blue = np.array([51.0, 0.0, -40.0])
    >>> direction = np.array([0.0, -0.5, -np.sqrt(3) / 2])
    >>> steps = np.array([1e-4, 1e-8, 1e-12])
    >>> baseline = delta_E_CIE2000(neutral, blue) ** 2
    >>> perturbed = neutral + steps[:, None] * direction
    >>> slopes = (delta_E_CIE2000(perturbed, blue) ** 2 - baseline) / steps
    >>> [f"{slope:.2e}" for slope in slopes]
    ['-2.23e+03', '-2.20e+05', '-2.20e+07']

    At a hue separation of 180 degrees, a tiny Cartesian perturbation can cross
    a jump in the distance:

    >>> Lab_1 = np.array([50.0, 0.0, 10.0])
    >>> Lab_2 = np.array([55.0, 0.0, -20.0])
    >>> offsets = np.array([-1e-6, 0.0, 1e-6])
    >>> pairs = Lab_1 + offsets[:, None] * np.array([0.0, 1.0, 0.0])
    >>> [f"{value:.6f}" for value in delta_E_CIE2000(pairs, Lab_2)]
    ['24.436911', '24.436911', '23.136137']
    """

    if k_L is None and k_C is None and k_H is None:
        factors = (2 if textiles is not ... and textiles else 1, 1, 1)
    else:
        if textiles is not ...:
            message = 'Omit "textiles" when specifying custom CIEDE2000 factors.'
            raise ValueError(message)
        factors = (
            _CIE2000_factor("k_L", k_L),
            _CIE2000_factor("k_C", k_C),
            _CIE2000_factor("k_H", k_H),
        )

    values = evaluate(
        _CIE2000,
        Lab_1,
        Lab_2,
        *factors,
        mode=EvaluationMode.DISTANCE_AND_COMPONENTS
        if additional_data
        else EvaluationMode.DISTANCE,
    )
    return DeltaE_Specification_CIE2000(*values) if additional_data else values[0]


def _CIE2000_factor(name: str, value: float | None) -> float:
    """Validate a fixed CIEDE2000 parametric factor."""
    if value is None:
        message = 'Specify all three CIEDE2000 factors "k_L", "k_C" and "k_H".'
        raise ValueError(message)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
        or value <= 0
    ):
        message = f'"{name}" must be a positive, finite scalar.'
        raise ValueError(message)
    return float(value)


def _CIE2000(
    xp: ProtocolArrayNamespace,
    first: NDArrayFloat,
    second: NDArrayFloat,
    *factors: float,
    mode: EvaluationMode,
    differentiate: bool,
) -> Values:
    """Evaluate CIEDE2000 with the specified parametric factors."""
    if mode is EvaluationMode.INTERMEDIATES:
        return _CIE2000_intermediates(xp, first, second, differentiate=differentiate)
    return _distance_values(
        _CIE2000_values,
        xp,
        first,
        second,
        *factors,
        mode=mode,
        differentiate=differentiate,
    )


def _CIE2000_values(
    xp: ProtocolArrayNamespace,
    first: NDArrayFloat,
    second: NDArrayFloat,
    *factors: float,
    mode: EvaluationMode,
    differentiate: bool,
    widened_chroma: bool = False,
) -> DistanceValues:
    """Combine the weighted CIEDE2000 differences with the rotation term."""
    k_L, k_C, k_H = factors
    attributes, gradient = _terms_CIE2000(
        xp, first, second, differentiate=differentiate, widened_chroma=widened_chroma
    )
    S_L, S_C, S_H, delta_L_p, delta_C_p, delta_H_p, R_T = attributes
    dL = delta_L_p / (k_L * S_L)
    chroma_scale = S_C if k_C == 1 else k_C * S_C
    hue_scale = S_H if k_H == 1 else k_H * S_H
    dC = delta_C_p / chroma_scale
    dH = delta_H_p / hue_scale
    length = partial(_radius, xp) if differentiate else xp.hypot
    # Delta E squared = dL**2 + dC**2 + dH**2 + R_T*dC*dH.
    # Completing the square gives (dC + R_T*dH/2)**2 + dH**2*(1 - R_T**2/4)
    # for the chromatic terms. Nested hypot can then evaluate the distance
    # even when the ordinary sum of squares would overflow or underflow.
    bound = math.sqrt(float(xp.finfo(dL.dtype).max) / 4)
    large = (xp.abs(dL) >= bound) | (xp.abs(dC) >= bound) | (xp.abs(dH) >= bound)
    safe_dL, safe_dC, safe_dH = (xp.where(large, 0, v) for v in (dL, dC, dH))
    dE_squared = safe_dL**2 + safe_dC**2 + safe_dH**2 + R_T * safe_dC * safe_dH
    fallback = large | (dE_squared < float(xp.finfo(dL.dtype).smallest_normal))
    if all_eager(xp, ~fallback):
        distance = xp.sqrt(dE_squared)
    else:
        direct = xp.sqrt(xp.where(fallback, 1, dE_squared))
        scaled = length(length(dL, dC + R_T * dH / 2), dH * xp.sqrt(1 - R_T**2 / 4))
        distance = xp.where(fallback, scaled, direct)
    if gradient is not None:
        scale_difference = gradient.scale_difference
        if k_C != 1 or k_H != 1:
            # Factor k_H*S_H - k_C*S_C to retain the small difference
            # near neutral even when both unscaled weights round to one.
            scale_difference = k_H * scale_difference + (k_H - k_C) * S_C
        distance = _cartesian_distance(
            xp,
            distance,
            (dL, dC, dH),
            gradient.displacement,
            smaller_chroma=gradient.smaller_chroma,
            scales=(chroma_scale, hue_scale),
            scale_difference=scale_difference,
            rotation_term=R_T,
        )
        neutral_1, neutral_2 = gradient.neutral_1, gradient.neutral_2
        opposite, red_wrap = gradient.opposite, gradient.red_wrap
        wrap = red_wrap & ((delta_C_p != 0) | (delta_H_p != 0))
        ref = (first[..., 1], first[..., 2])
        sample = (second[..., 1], second[..., 2])
        distance = mark_undefined(
            xp,
            distance,
            *_hue_partials(ref, neutral_1 & ~neutral_2, opposite | wrap),
            *_hue_partials(sample, neutral_2 & ~neutral_1, opposite | wrap),
        )
        if mode is EvaluationMode.DISTANCE_AND_COMPONENTS:
            dC = mark_undefined(xp, dC, (neutral_1, ref), (neutral_2, sample))
            dH = mark_undefined(
                xp,
                dH,
                *_hue_partials(ref, neutral_1 & ~neutral_2, opposite),
                *_hue_partials(sample, neutral_2 & ~neutral_1, opposite),
            )
    return (distance,) if mode is EvaluationMode.DISTANCE else (distance, dL, dC, dH)


@dataclass
class DeltaE_Specification_CMC(MixinDataclassArithmetic):
    """
    Define the *CMC* colour difference specification.

    This data structure is returned by
    :func:`colour.difference.delta_E_CMC` when ``additional_data=True``.

    Parameters
    ----------
    dE
        Colour difference :math:`\\Delta E_{CMC}`.
    dL
        Weighted *lightness* difference :math:`\\Delta L^* / (l S_L)`.
    dC
        Weighted *chroma* difference :math:`\\Delta C^*_{ab} / (c S_C)`.
    dH
        Weighted *hue* difference :math:`\\Delta H^*_{ab} / S_H`.
    """

    dE: NDArrayFloat | None = field(default_factory=lambda: None)
    dL: NDArrayFloat | None = field(default_factory=lambda: None)
    dC: NDArrayFloat | None = field(default_factory=lambda: None)
    dH: NDArrayFloat | None = field(default_factory=lambda: None)


@typing.overload
def delta_E_CMC(
    Lab_1: Domain100,
    Lab_2: Domain100,
    l: float = ...,  # noqa: E741
    c: float = ...,
    *,
    additional_data: Literal[False] = False,
) -> NDArrayFloat: ...


@typing.overload
def delta_E_CMC(
    Lab_1: Domain100,
    Lab_2: Domain100,
    l: float = ...,  # noqa: E741
    c: float = ...,
    *,
    additional_data: Literal[True],
) -> DeltaE_Specification_CMC: ...


def delta_E_CMC(
    Lab_1: Domain100,
    Lab_2: Domain100,
    l: float = 2,  # noqa: E741
    c: float = 1,
    additional_data: bool = False,
) -> NDArrayFloat | DeltaE_Specification_CMC:
    """
    Compute the colour difference :math:`\\Delta E_{CMC}` between two
    specified *CIE L\\*a\\*b\\** colourspace arrays using the *Colour
    Measurement Committee* recommendation.

    The quasimetric has two parameters: *lightness* (l) and *chroma* (c),
    allowing users to weight the difference based on the ratio of l:c.
    Commonly used values are 2:1 for acceptability and 1:1 for the
    threshold of imperceptibility.

    Parameters
    ----------
    Lab_1
        *CIE L\\*a\\*b\\** colourspace array 1.
    Lab_2
        *CIE L\\*a\\*b\\** colourspace array 2.
    l
        *Lightness* weighting factor.
    c
        *Chroma* weighting factor.
    additional_data
        Whether to output additional data.

    Returns
    -------
    :class:`numpy.ndarray` or :class:`DeltaE_Specification_CMC`
        Colour difference :math:`\\Delta E_{CMC}`.

    Notes
    -----
    +------------+-----------------------+-------------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**     |
    +============+=======================+===================+
    | ``Lab_1``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+
    | ``Lab_2``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+

    The reference colour sets the lightness, chroma and hue tolerances.
    With the user's lightness and chroma factors :math:`l` and :math:`c`,

    .. math::

        \\Delta E_{CMC} = \\sqrt{
        (\\Delta L/(l S_L))^2 + (\\Delta C/(c S_C))^2 + (\\Delta H/S_H)^2}.

    -   At identical finite Lab inputs the scalar distance has a cusp. For automatic
        differentiation we choose a zero Lab gradient there. This first-order
        convention gives a zero gradient when the returned distance is squared.
        Higher derivatives at the match require separate treatment.
    -   When only one colour is neutral, derivatives of the distance and
        diagnostic hue difference with respect to that colour's chromatic
        coordinates remain undefined.

    References
    ----------
    :cite:`Lindbloom2009f`

    Examples
    --------
    >>> import numpy as np
    >>> Lab_1 = np.array([48.99183622, -0.10561667, 400.65619925])
    >>> Lab_2 = np.array([50.65907324, -0.11671910, 402.82235718])
    >>> delta_E_CMC(Lab_1, Lab_2)  # doctest: +ELLIPSIS
    np.float64(0.8996999...)
    >>> delta_E_CMC(
    ...     Lab_1,
    ...     Lab_2,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_CMC(dE=np.float64(0.8996999...), \
dL=np.float64(-0.7743459...), dC=np.float64(-0.4580766...), \
dH=np.float64(0.0037676...))
    """

    values = evaluate(
        _weighted_LCH,
        Lab_1,
        Lab_2,
        _weights_CMC,
        variable_parameters=(l, c),
        mode=EvaluationMode.DISTANCE_AND_COMPONENTS
        if additional_data
        else EvaluationMode.DISTANCE,
    )
    return DeltaE_Specification_CMC(*values) if additional_data else values[0]


def _weights_CMC(
    xp: typing.Any,
    reference: tuple,
    C_1: typing.Any,
    weights: tuple,
    *,
    differentiate: bool,
) -> tuple:
    """Compute the lightness, chroma and hue tolerances for the reference colour."""
    L_1, a_1, b_1 = reference
    lightness_weight, chroma_weight = weights
    # The lightness scale is constant below L*=16. Protect the unused
    # rational expression there, including its pole at negative lightness.
    safe_L = xp.where(L_1 < 16, 16, L_1)
    S_L = lightness_weight * xp.where(
        L_1 < 16, 0.511, 0.040975 * safe_L / (1 + 0.01765 * safe_L)
    )
    denominator = 1 + 0.0131 * C_1
    chroma_scale = 0.0638 * C_1 / denominator + 0.638
    if differentiate:
        chroma_scale = with_partials(
            xp, chroma_scale, (C_1,), (0.0638 / denominator / denominator,)
        )
        angle = _hue_degrees(xp, a_1, b_1, C_1)
    else:
        angle = xp_degrees(xp.atan2(b_1, a_1)) % 360
    S_C = chroma_weight * chroma_scale
    # T sets the hue tolerance in two hue sectors of the reference colour.
    T = xp.where(
        (angle >= 164) & (angle <= 345),
        0.56 + xp.abs(0.2 * xp.cos((angle + 168) * (math.pi / 180))),
        0.36 + xp.abs(0.4 * xp.cos((angle + 35) * (math.pi / 180))),
    )
    # F = sqrt(C1**4 / (C1**4 + 1900)) blends the low-chroma limit
    # S_H = chroma_scale with the hue-dependent tolerance. Bound the
    # fourth power for large C1 and keep the derivative at small C1.
    if differentiate:
        q = C_1 / 1900**0.25
        qs, ql = xp.where(q <= 1, q, 1), xp.where(q <= 1, 1, q)
        F = xp.where(q <= 1, qs**2 / xp.sqrt(1 + qs**4), 1 / xp.sqrt(1 + ql**-4))
    else:
        large = float(xp.finfo(C_1.dtype).max) ** 0.25 <= C_1
        small_c = xp.where(large, 0, C_1)
        c4 = small_c * small_c * small_c * small_c
        inverse = 1900**0.25 / xp.where(large, C_1, 1)
        F = xp.where(large, 1 / xp.sqrt(1 + inverse**4), xp.sqrt(c4 / (c4 + 1900)))
        # Some backends return NaN from atan2 on subnormal inputs. When F
        # rounds to zero, the hue angle contributes nothing to the tolerance.
        T = xp.where(F == 0, 0, T)
    S_H = chroma_scale * (F * T + 1 - F)
    hue_boundary = (angle == 164) | (angle == 345) | (angle == 55) | (angle == 282)
    scale_difference = (
        chroma_scale * ((1 - chroma_weight) + F * (T - 1)) if differentiate else None
    )
    return (S_L, S_C, S_H), (L_1 == 16, hue_boundary), scale_difference


@dataclass
class DeltaE_Specification_ITP(MixinDataclassArithmetic):
    """
    Define the *ITP* colour difference specification.

    This data structure is returned by
    :func:`colour.difference.delta_E_ITP` when ``additional_data=True``.

    Parameters
    ----------
    dE
        Colour difference :math:`\\Delta E_{ITP}`.
    dI
        *Intensity* difference :math:`\\Delta I`.
    dT
        Half-scaled *Tritan* difference :math:`\\Delta T / 2`.
    dP
        *Protan* difference :math:`\\Delta P`.

    Notes
    -----
    -   :math:`\\Delta E_{ITP} = 720 \\sqrt{dI^2 + dT^2 + dP^2}`.
    -   ``dT`` is **half-scaled prior to differencing** as specified by
        *Recommendation ITU-R BT.2124*.
    """

    dE: NDArrayFloat | None = field(default_factory=lambda: None)
    dI: NDArrayFloat | None = field(default_factory=lambda: None)
    dT: NDArrayFloat | None = field(default_factory=lambda: None)
    dP: NDArrayFloat | None = field(default_factory=lambda: None)


@typing.overload
def delta_E_ITP(
    ICtCp_1: Domain1,
    ICtCp_2: Domain1,
    *,
    additional_data: Literal[False] = False,
) -> NDArrayFloat: ...


@typing.overload
def delta_E_ITP(
    ICtCp_1: Domain1,
    ICtCp_2: Domain1,
    *,
    additional_data: Literal[True],
) -> DeltaE_Specification_ITP: ...


def delta_E_ITP(
    ICtCp_1: Domain1,
    ICtCp_2: Domain1,
    additional_data: bool = False,
) -> NDArrayFloat | DeltaE_Specification_ITP:
    """
    Compute the colour difference :math:`\\Delta E_{ITP}` between two specified
    :math:`IC_TC_P` colour encoding arrays using the
    *Recommendation ITU-R BT.2124*.

    Parameters
    ----------
    ICtCp_1
        :math:`IC_TC_P` colour encoding array 1.
    ICtCp_2
        :math:`IC_TC_P` colour encoding array 2.
    additional_data
        Whether to output additional data.

    Returns
    -------
    :class:`numpy.ndarray` or :class:`DeltaE_Specification_ITP`
        Colour difference :math:`\\Delta E_{ITP}`.

    Notes
    -----
    -   A value of 1 is equivalent to a just noticeable difference when viewed
        in the most critical adaptation state.

    +--------------+-----------------------+--------------------+
    | **Domain**   | **Scale - Reference** | **Scale - 1**      |
    +==============+=======================+====================+
    | ``ICtCp_1``  | 1                     | 1                  |
    +--------------+-----------------------+--------------------+
    | ``ICtCp_2``  | 1                     | 1                  |
    +--------------+-----------------------+--------------------+

    References
    ----------
    :cite:`InternationalTelecommunicationUnion2019`

    Examples
    --------
    >>> import numpy as np
    >>> ICtCp_1 = np.array([0.4885468072, -0.04739350675, 0.07475401302])
    >>> ICtCp_2 = np.array([0.4899203231, -0.04567508203, 0.07361341775])
    >>> delta_E_ITP(ICtCp_1, ICtCp_2)  # doctest: +ELLIPSIS
    np.float64(1.4265722...)
    >>> delta_E_ITP(
    ...     ICtCp_1,
    ...     ICtCp_2,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_ITP(dE=np.float64(1.4265722...), \
dI=np.float64(0.0013735...), dT=np.float64(0.0008592...), \
dP=np.float64(-0.0011405...))
    """

    xp = array_namespace(ICtCp_1, ICtCp_2)
    ICtCp_1 = xp_as_float_array(ICtCp_1, xp=xp, like=ICtCp_2)
    ICtCp_2 = xp_as_float_array(ICtCp_2, xp=xp, like=ICtCp_1)

    I_1, T_1, P_1 = tsplit(ICtCp_1)
    T_1 = T_1 * 0.5

    I_2, T_2, P_2 = tsplit(ICtCp_2)
    T_2 = T_2 * 0.5

    I = I_2 - I_1  # noqa: E741
    T = T_2 - T_1
    P = P_2 - P_1

    d_E_ITP = as_float(720 * xp.sqrt(I**2 + T**2 + P**2))

    if not additional_data:
        return d_E_ITP

    return DeltaE_Specification_ITP(
        d_E_ITP,
        I,
        T,
        P,
    )


@dataclass
class DeltaE_Specification_HyAB(MixinDataclassArithmetic):
    """
    Define the *HyAB* colour difference specification.

    This data structure is returned by
    :func:`colour.difference.delta_E_HyAB` when ``additional_data=True``.

    Parameters
    ----------
    dE
        Colour difference :math:`\\Delta E_{HyAB}`.
    dL
        Raw *lightness* difference :math:`\\Delta L^*`.
    da
        Raw :math:`\\Delta a^*` difference.
    db
        Raw :math:`\\Delta b^*` difference.
    """

    dE: NDArrayFloat | None = field(default_factory=lambda: None)
    dL: NDArrayFloat | None = field(default_factory=lambda: None)
    da: NDArrayFloat | None = field(default_factory=lambda: None)
    db: NDArrayFloat | None = field(default_factory=lambda: None)


@typing.overload
def delta_E_HyAB(
    Lab_1: Domain100,
    Lab_2: Domain100,
    *,
    additional_data: Literal[False] = False,
) -> NDArrayFloat: ...


@typing.overload
def delta_E_HyAB(
    Lab_1: Domain100,
    Lab_2: Domain100,
    *,
    additional_data: Literal[True],
) -> DeltaE_Specification_HyAB: ...


def delta_E_HyAB(
    Lab_1: Domain100,
    Lab_2: Domain100,
    additional_data: bool = False,
) -> NDArrayFloat | DeltaE_Specification_HyAB:
    """
    Compute the colour difference between two *CIE L\\*a\\*b\\** colourspace arrays
    using a combination of a Euclidean metric in hue and chroma with a
    city-block metric to incorporate lightness differences.

    This metric is intended for large colour differences, on the order of 10
    *CIE L\\*a\\*b\\** units or greater.

    Parameters
    ----------
    Lab_1
        *CIE L\\*a\\*b\\** colourspace array 1.
    Lab_2
        *CIE L\\*a\\*b\\** colourspace array 2.
    additional_data
        Whether to output additional data.

    Returns
    -------
    :class:`numpy.ndarray` or :class:`DeltaE_Specification_HyAB`
        Colour difference :math:`\\Delta E_{HyAB}`.

    Notes
    -----
    +------------+-----------------------+-------------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**     |
    +============+=======================+===================+
    | ``Lab_1``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+
    | ``Lab_2``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+

    References
    ----------
    :cite:`Abasi2020a`

    Examples
    --------
    >>> import numpy as np
    >>> Lab_1 = np.array([39.91531343, 51.16658481, 146.12933781])
    >>> Lab_2 = np.array([53.12207516, -39.92365056, 249.54831278])
    >>> delta_E_HyAB(Lab_1, Lab_2)  # doctest: +ELLIPSIS
    np.float64(151.0215481...)
    >>> delta_E_HyAB(
    ...     Lab_1,
    ...     Lab_2,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_HyAB(dE=np.float64(151.0215481...), \
dL=np.float64(-13.2067617...), da=np.float64(91.0902353...), \
db=np.float64(-103.4189749...))
    """

    Lab_1 = to_domain_100(Lab_1)
    Lab_2 = to_domain_100(Lab_2)

    xp = array_namespace(Lab_1, Lab_2)
    dLab = xp_as_float_array(Lab_1, xp=xp, like=Lab_2) - xp_as_float_array(
        Lab_2, xp=xp, like=Lab_1
    )

    dL, da, db = tsplit(dLab)

    HyAB = as_float(xp.abs(dL) + xp.hypot(da, db))

    if not additional_data:
        return HyAB

    return DeltaE_Specification_HyAB(
        HyAB,
        dL,
        da,
        db,
    )


@dataclass
class DeltaE_Specification_HyCH(MixinDataclassArithmetic):
    """
    Define the *HyCH* colour difference specification.

    This data structure is returned by
    :func:`colour.difference.delta_E_HyCH` when ``additional_data=True``.

    Parameters
    ----------
    dE
        Colour difference :math:`\\Delta E_{HyCH}`.
    dL
        Weighted *lightness* difference :math:`\\Delta L' / (k_L S_L)`.
    dC
        Weighted *chroma* difference :math:`\\Delta C' / (k_C S_C)`.
    dH
        Weighted *hue* difference :math:`\\Delta H' / (k_H S_H)`.

    Notes
    -----
    -   Components are weighted based on *CIE 2000* intermediate attributes.
    -   Enabling the ``textiles`` parameter modifies the parametric weighting
        factors and therefore directly affects the returned component values.
    """

    dE: NDArrayFloat | None = field(default_factory=lambda: None)
    dL: NDArrayFloat | None = field(default_factory=lambda: None)
    dC: NDArrayFloat | None = field(default_factory=lambda: None)
    dH: NDArrayFloat | None = field(default_factory=lambda: None)


@typing.overload
def delta_E_HyCH(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool = ...,
    *,
    additional_data: Literal[False] = False,
) -> NDArrayFloat: ...


@typing.overload
def delta_E_HyCH(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool = ...,
    *,
    additional_data: Literal[True],
) -> DeltaE_Specification_HyCH: ...


def delta_E_HyCH(
    Lab_1: Domain100,
    Lab_2: Domain100,
    textiles: bool = False,
    additional_data: bool = False,
) -> NDArrayFloat | DeltaE_Specification_HyCH:
    """
    Compute the colour difference between two *CIE L\\*a\\*b\\** colourspace
    arrays using a combination of Euclidean metric in hue and chroma with a
    city-block metric to incorporate lightness differences based on
    *CIE 2000* recommendation attributes.

    This metric is intended for large colour differences, on the order of 10
    *CIE L\\*a\\*b\\** units or greater.

    Parameters
    ----------
    Lab_1
        *CIE L\\*a\\*b\\** colourspace array 1.
    Lab_2
        *CIE L\\*a\\*b\\** colourspace array 2.
    textiles
        Whether to use the textile-specific parametrization.
    additional_data
        Whether to output additional data.

    Returns
    -------
    :class:`numpy.ndarray` or :class:`DeltaE_Specification_HyCH`
        Colour difference :math:`\\Delta E_{HyCH}`.

    Notes
    -----
    +------------+-----------------------+-------------------+
    | **Domain** | **Scale - Reference** | **Scale - 1**     |
    +============+=======================+===================+
    | ``Lab_1``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+
    | ``Lab_2``  | 100                   | 1                 |
    +------------+-----------------------+-------------------+

    References
    ----------
    :cite:`Abasi2020a`

    Examples
    --------
    >>> import numpy as np
    >>> Lab_1 = np.array([39.91531343, 51.16658481, 146.12933781])
    >>> Lab_2 = np.array([53.12207516, -39.92365056, 249.54831278])
    >>> delta_E_HyCH(Lab_1, Lab_2)  # doctest: +ELLIPSIS
    np.float64(48.6642794...)
    >>> delta_E_HyCH(
    ...     Lab_1,
    ...     Lab_2,
    ...     additional_data=True,
    ... )  # doctest: +ELLIPSIS
    DeltaE_Specification_HyCH(dE=np.float64(48.6642794...), \
dL=np.float64(12.7962972...), dC=np.float64(9.6258211...), \
dH=np.float64(34.5522171...))
    """

    S_L, S_C, S_H, delta_L_p, delta_C_p, delta_H_p, _R_T = (
        intermediate_attributes_CIE2000(Lab_1, Lab_2).values
    )

    k_L = 2 if textiles else 1
    k_C = 1
    k_H = 1

    L = delta_L_p / (k_L * S_L)
    C = delta_C_p / (k_C * S_C)
    H = delta_H_p / (k_H * S_H)

    xp = array_namespace(L)

    HyCH = as_float(xp.abs(L) + xp.sqrt(C**2 + H**2))

    if not additional_data:
        return HyCH

    return DeltaE_Specification_HyCH(
        HyCH,
        L,
        C,
        H,
    )
