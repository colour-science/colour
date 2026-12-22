"""First-order rules for the polar terms in the colour-difference formulas."""

# Copyright 2013 Colour Developers
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, Any, cast

from colour.difference._delta_e_evaluation import ordered, with_partials
from colour.utilities import (
    is_jax_namespace,
    is_torch_namespace,
    xp_astype,
)

if TYPE_CHECKING:
    from colour.hints import (
        NDArrayBoolean,
        NDArrayFloat,
        NDArrayInt,
        ProtocolArrayNamespace,
    )


__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "cartesian_distance",
    "chroma_root",
    "diagnostic_inputs",
    "hue_degrees",
    "hue_difference",
    "quotient",
    "radial_difference",
    "radius",
    "rotation",
    "working_precision",
]


type _Pair = tuple[NDArrayFloat, NDArrayFloat]
type _Cartesian = tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat]


def quotient(
    xp: ProtocolArrayNamespace, x: NDArrayFloat, y: NDArrayFloat
) -> NDArrayFloat:
    """Differentiate the denominator without first forming its square."""
    value = x / y
    return with_partials(xp, value, (x, y), (1 / y, -ordered(xp, value) / y))


def radius(
    xp: ProtocolArrayNamespace, x: NDArrayFloat, y: NDArrayFloat
) -> NDArrayFloat:
    """Evaluate the norm and its unit-vector derivative away from the origin."""
    value = xp.hypot(x, y)
    safe = xp.where(value == 0, 1, value)
    return with_partials(xp, value, (x, y), (x / safe, y / safe))


def hue_degrees(
    xp: ProtocolArrayNamespace, a: NDArrayFloat, b: NDArrayFloat, radius: NDArrayFloat
) -> NDArrayFloat:
    """Evaluate polar hue with an inverse radius in the Cartesian partials."""
    zero = (a == 0) & (b == 0)
    x = xp.where(zero, 1, a)
    r = xp.where(zero, 1, radius)
    u, v = ordered(xp, (x / r, b / r))
    angle = with_partials(xp, xp.atan2(b, x), (x, b), (-v / r, u / r))
    return xp.where(zero, 0, angle * (180 / math.pi) % 360)


def _root_logs(xp: ProtocolArrayNamespace, chroma: NDArrayFloat) -> _Pair:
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


def chroma_root(xp: ProtocolArrayNamespace, chroma: NDArrayFloat) -> NDArrayFloat:
    """Evaluate the seventh-power root and its representable derivative."""
    log_value, log_slope = _root_logs(xp, chroma)
    value = xp.where(chroma == 0, 0, xp.exp(log_value))
    slope = xp.where(chroma == 0, 0, xp.exp(log_slope))
    return with_partials(xp, value, (chroma,), (slope,))


def hue_difference(
    xp: ProtocolArrayNamespace,
    coordinates: _Cartesian,
    unit_vectors: _Cartesian,
    roots: _Pair,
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


def rotation(
    xp: ProtocolArrayNamespace,
    coordinates: _Cartesian,
    unit_vectors: _Cartesian,
    radii: _Pair,
    *,
    mean_chroma: NDArrayFloat,
    mean_hue: NDArrayFloat,
    neutral: NDArrayBoolean,
) -> NDArrayFloat:
    """
    Include the inverse radius before rounding the tiny angular derivative.

    Parameters
    ----------
    xp
        Array namespace.
    coordinates, unit_vectors
        Adjusted chromatic coordinates in Lab units and normalized hue
        vectors. Each group is ordered first a*, first b*, second a*, second b*.
    radii
        First and second adjusted chroma in Lab units.
    mean_chroma, mean_hue
        Mean adjusted chroma in Lab units and mean hue in degrees.
    neutral
        Mask for pairs with at least one neutral colour. All operands
        broadcast to the colour-pair shape.

    Returns
    -------
    :class:`numpy.ndarray`
        Unitless rotation term with its Cartesian partials.
    """
    u1, v1, u2, v2 = unit_vectors
    r1, r2 = radii
    log_f, log_df = _root_logs(xp, mean_chroma)
    chroma_root = xp.where(mean_chroma == 0, 0, xp.exp(log_f))
    z = (mean_hue - 275) / 25
    z_squared = z**2
    delta_theta = 30 * xp.exp(-z_squared)
    value = -xp.sin((2 * delta_theta) * (math.pi / 180)) * (2 * chroma_root)
    log_angle = math.log(math.pi / 3) - z_squared
    angle = xp.exp(log_angle)
    safe_angle = xp.where(angle == 0, 1, angle)
    sinc = xp.where(angle == 0, 1, xp.sin(safe_angle) / safe_angle)
    radial = -xp.exp(log_df + log_angle + xp.log(sinc))
    log_z = xp.log(xp.where(z == 0, 1, xp.abs(z)))
    common = log_f + log_angle + log_z + math.log(2 * 180 / (25 * math.pi))
    angular = xp.where(z > 0, 1, xp.where(z < 0, -1, z)) * xp.cos(angle)
    # For one neutral colour the mean hue is the other hue in full.
    angular = xp.where(neutral, 2 * angular, angular)
    partials = []
    for u, v, r in ((u1, v1, r1), (u2, v2, r2)):
        slope = angular * xp.exp(common - xp.log(r))
        partials.extend((radial * u - slope * v, radial * v + slope * u))
    return with_partials(xp, value, coordinates, tuple(partials))


def radial_difference(
    xp: ProtocolArrayNamespace,
    coordinates: _Cartesian,
    unit_vectors: _Cartesian,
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


def cartesian_distance(
    xp: ProtocolArrayNamespace,
    distance: NDArrayFloat,
    components: tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat | None],
    displacement: _Pair,
    *,
    close: NDArrayBoolean,
    scales: _Pair,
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
    close
        Mask selecting the pairs that require the Cartesian derivative.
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


def working_precision(xp: ProtocolArrayNamespace, value: NDArrayFloat) -> NDArrayFloat:
    """Widen first-order intermediates when the backend supports float64."""
    if value.dtype == xp.float32 and (
        (is_torch_namespace(xp) and getattr(value.device, "type", None) != "mps")
        or (is_jax_namespace(xp) and sys.modules["jax"].config.jax_enable_x64)
    ):
        return xp_astype(value, xp.float64, xp=xp)
    return value


def diagnostic_inputs(
    xp: ProtocolArrayNamespace, a: NDArrayFloat, b: NDArrayFloat
) -> _Pair:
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
        chroma = lab[..., 1:]
        if is_torch_namespace(xp):
            chroma = cast("Any", chroma).detach()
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
