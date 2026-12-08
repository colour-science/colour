"""First-order rules for the polar terms in the colour-difference formulas."""

# Copyright 2013 Colour Developers
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import importlib
import math
from functools import cache
from typing import TYPE_CHECKING, Any

from colour.utilities import (
    array_namespace,
    as_float,
    is_jax_namespace,
    is_torch_namespace,
    to_domain_100,
    xp_as_float_arrays,
    xp_astype,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _ordered(xp: Any, values: Any) -> Any:
    """Keep XLA from reassociating scaled ratios into underflowing products."""
    if is_jax_namespace(xp):
        return importlib.import_module("jax").lax.optimization_barrier(values)
    return values


@cache
def _jax_partials() -> Callable:
    jax = importlib.import_module("jax")

    @jax.custom_jvp
    def with_partials(value: Any, _operands: tuple, _partials: tuple) -> Any:
        return value

    @with_partials.defjvp
    def jvp(primals: tuple, tangents: tuple) -> tuple:
        value, _, partials = primals
        _, directions, _ = tangents
        return value, sum(p * d for p, d in zip(partials, directions, strict=True))

    return with_partials


@cache
def _torch_partials() -> Callable:
    torch = importlib.import_module("torch")

    class WithPartials(torch.autograd.Function):
        generate_vmap_rule = True

        @staticmethod
        def forward(value: Any, *_args: Any) -> Any:
            return value.clone()

        @staticmethod
        def setup_context(ctx: Any, inputs: tuple, output: Any) -> None:
            ctx.output_dtype = output.dtype
            count = (len(inputs) - 1) // 2
            partials = inputs[count + 1 :]
            ctx.save_for_forward(*partials)
            ctx.save_for_backward(*partials)

        @staticmethod
        def backward(ctx: Any, gradient: Any) -> tuple:
            partials = ctx.saved_tensors
            return (None, *(gradient * p for p in partials), *(None for _ in partials))

        @staticmethod
        def jvp(ctx: Any, _: Any, *directions: Any) -> Any:
            tangent: Any = sum(
                p * d for p, d in zip(ctx.saved_tensors, directions, strict=False)
            )
            return tangent.to(ctx.output_dtype)

    return WithPartials.apply


def constant(xp: Any, value: Any) -> Any:
    """Hold an operand constant when providing its derivative separately."""
    if is_jax_namespace(xp):
        return importlib.import_module("jax").lax.stop_gradient(value)
    return value.detach()


def with_partials(xp: Any, value: Any, operands: tuple, partials: tuple) -> Any:
    """Supply local Cartesian partials of a value to the active AD backend."""
    if is_jax_namespace(xp):
        jax = importlib.import_module("jax")
        return _jax_partials()(
            jax.lax.stop_gradient(value), operands, _ordered(xp, partials)
        )
    if is_torch_namespace(xp):
        return _torch_partials()(value.detach(), *operands, *partials)
    return value


def quotient(xp: Any, x: Any, y: Any) -> Any:
    """Differentiate the denominator without first forming its square."""
    value = x / y
    return with_partials(xp, value, (x, y), (1 / y, -_ordered(xp, value) / y))


def radius(xp: Any, x: Any, y: Any) -> Any:
    """Evaluate the norm and its unit-vector derivative away from the origin."""
    value = xp.hypot(x, y)
    safe = xp.where(value == 0, 1, value)
    return with_partials(xp, value, (x, y), (x / safe, y / safe))


def hue_degrees(xp: Any, a: Any, b: Any) -> Any:
    """Evaluate polar hue with an inverse radius in the Cartesian partials."""
    zero = (a == 0) & (b == 0)
    x = xp.where(zero, 1, a)
    r = xp.hypot(x, b)
    u, v = _ordered(xp, (x / r, b / r))
    angle = with_partials(xp, xp.atan2(b, x), (x, b), (-v / r, u / r))
    return xp.where(zero, 0, angle * (180 / math.pi) % 360)


def root_logs(xp: Any, chroma: Any) -> tuple:
    """Return log(f) and log(f') for f = sqrt(C**7 / (C**7 + 25**7))."""
    safe = xp.where(chroma == 0, 25, chroma)
    t = safe / 25
    small = t <= 1
    ts, tl = xp.where(small, t, 1), xp.where(small, 1, t)
    ls, ll = xp.log(ts), xp.log(tl)
    ds, dl = xp.log1p(ts**7), xp.log1p(tl**-7)
    return (
        xp.where(small, 3.5 * ls - 0.5 * ds, -0.5 * dl),
        xp.where(
            small,
            math.log(3.5 / 25) + 2.5 * ls - 1.5 * ds,
            math.log(3.5) - xp.log(safe) - 7 * ll - 1.5 * dl,
        ),
    )


def chroma_root(xp: Any, chroma: Any) -> Any:
    """Evaluate the seventh-power root and its representable derivative."""
    log_value, log_slope = root_logs(xp, chroma)
    value = xp.where(chroma == 0, 0, xp.exp(log_value))
    slope = xp.where(chroma == 0, 0, xp.exp(log_slope))
    return with_partials(xp, value, (chroma,), (slope,))


def hue_difference(
    xp: Any,
    coordinates: tuple,
    radii: tuple,
    value: Any,
    orientation: Any,
    *,
    signed: bool,
) -> Any:
    """Differentiate the half-angle chord using the two unit hue vectors."""
    a1, b1, a2, b2 = coordinates
    r1, r2 = radii
    u1, v1, u2, v2 = _ordered(xp, (a1 / r1, b1 / r1, a2 / r2, b2 / r2))
    # The Lab partials point perpendicular to the mean hue. For nearby
    # hues rotate their sum. For distant hues their difference gives
    # the same direction without cancellation near 180 degrees.
    wide = u1 * u2 + v1 * v2 < 0
    nx = xp.where(wide, u1 - u2, v1 + v2)
    ny = xp.where(wide, v1 - v2, -(u1 + u2))
    norm = xp.hypot(nx, ny)
    sign = xp.where(wide if signed else ~wide, orientation, 1)
    divisor = xp.where(norm == 0, 1, norm)
    nx, ny = _ordered(xp, (sign * nx / divisor, sign * ny / divisor))
    root1, root2 = _ordered(xp, (xp.sqrt(r1), xp.sqrt(r2)))
    scale1, scale2 = _ordered(xp, (root2 / root1, root1 / root2))
    return with_partials(
        xp, value, coordinates, (scale1 * nx, scale1 * ny, -scale2 * nx, -scale2 * ny)
    )


def rotation(
    xp: Any, coordinates: tuple, radii: tuple, mean_hue: Any, value: Any
) -> Any:
    """Include the inverse radius before rounding the tiny angular derivative."""
    a1, b1, a2, b2 = coordinates
    r1, r2 = radii
    mean_chroma = (r1 + r2) / 2
    log_f, log_df = root_logs(xp, mean_chroma)
    z = (mean_hue - 275) / 25
    log_angle = math.log(math.pi / 3) - z**2
    angle = xp.exp(log_angle)
    safe_angle = xp.where(angle == 0, 1, angle)
    sinc = xp.where(angle == 0, 1, xp.sin(safe_angle) / safe_angle)
    radial = -xp.exp(log_df + log_angle + xp.log(sinc))
    log_z = xp.log(xp.where(z == 0, 1, xp.abs(z)))
    common = log_f + log_angle + log_z + math.log(2 * 180 / (25 * math.pi))
    angular = xp.where(z > 0, 1, xp.where(z < 0, -1, z)) * xp.cos(angle)
    partials = []
    for a, b, r in ((a1, b1, r1), (a2, b2, r2)):
        u, v = a / r, b / r
        slope = angular * xp.exp(common - xp.log(r))
        partials.extend((radial * u - slope * v, radial * v + slope * u))
    return with_partials(xp, value, coordinates, tuple(partials))


def radial_difference(xp: Any, coordinates: tuple, radii: tuple, projected: Any) -> Any:
    """Use the accurate difference of norms with its radial derivatives."""
    a1, b1, a2, b2 = coordinates
    r1, r2 = radii
    return with_partials(
        xp, projected, coordinates, (-a1 / r1, -b1 / r1, a2 / r2, b2 / r2)
    )


def cartesian_distance(
    xp: Any,
    distance: Any,
    components: tuple,
    displacement: tuple,
    smaller_chroma: Any,
    scales: tuple,
    scale_difference: Any,
    rotation_term: Any = None,
    *,
    chromatic_balance: Any = None,
) -> Any:
    """Differentiate the chromatic chord directly in Lab coordinates.

    If C and H are the weighted differences, the unweighted chord satisfies
    dx**2 + dy**2 = (S_C*C)**2 + (S_H*H)**2. Substitution gives
    D**2 = L**2 + (dx**2 + dy**2)/S_H**2 + B*C**2 + R_T*C*H,
    where B = 1 - (S_C/S_H)**2. Factoring B keeps the small difference
    between weights that round to the same value near neutral.
    """
    L, C, H = components
    dx, dy = displacement
    S_C, S_H = scales
    D = xp.where(distance == 0, 1, distance)
    x, y = dx / S_H, dy / S_H
    nx, ny, nC = _ordered(xp, (x / D, y / D, C / D))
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
    if rotation_term is not None:
        d_C = d_C + (rotation_term / 2) * (H / D)
        operands += (H, rotation_term)
        partials += ((rotation_term / 2) * nC, (nC / 2) * H)
    # Subtracting nearly equal weights loses at least half the working digits
    # here. Use the existing weighted-distance rule for larger separations.
    similar_weights = (
        xp.abs(scale_difference) <= math.sqrt(xp.finfo(distance.dtype).eps) * S_H
    )
    # When the chord reaches past the neutral axis from the smaller radius,
    # angular derivatives of the scale factors can dominate. The polar rule
    # retains their cancellation for such unbalanced pairs.
    close = similar_weights & (xp.hypot(dx, dy) <= smaller_chroma)
    # An extreme CMC weight can overflow an unused partial. Its zero adjoint
    # would still propagate NaN, so disable those partials before backward.
    partials = tuple(xp.where(close, p, 0) for p in (*partials, d_C))
    cartesian = with_partials(xp, distance, (*operands, C), partials)
    return xp.where(close, cartesian, distance)


def _working_precision(xp: Any, value: Any) -> Any:
    if value.dtype == xp.float32 and (
        (is_torch_namespace(xp) and value.device.type != "mps")
        or (
            is_jax_namespace(xp)
            and importlib.import_module("jax").config.jax_enable_x64
        )
    ):
        return xp_astype(value, xp.float64, xp=xp)
    return value


def _diagnostic_inputs(xp: Any, a: Any, b: Any) -> tuple:
    """Recover the hue direction at matching nonzero subnormal chromas."""
    first, second = _working_precision(xp, a), _working_precision(xp, b)
    info = xp.finfo(a.dtype)
    word = getattr(xp, f"int{info.bits}")
    mantissa_bits = 1 - math.frexp(float(info.eps))[1]
    mantissa_mask = (1 << mantissa_bits) - 1
    magnitude_mask = (1 << (info.bits - 1)) - 1

    def significand(lab: Any) -> Any:
        chroma = lab[..., 1:]
        if is_torch_namespace(xp):
            chroma = chroma.detach()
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

    def lift(lab: Any) -> Any:
        chroma = lab[..., 1:]
        value = xp.where(match[..., None], proxy, chroma)
        value = with_partials(xp, value, (chroma,), (xp.ones_like(chroma),))
        return xp.concat((lab[..., :1] + xp.zeros_like(value[..., :1]), value), axis=-1)

    return lift(first), lift(second)


def _forward(
    formula: Callable,
    xp: Any,
    a: Any,
    b: Any,
    parameters: tuple,
    *,
    distance_only: bool | None,
) -> tuple:
    quantities = formula(xp, a, b, *parameters, differentiate=False)
    if distance_only:
        quantities = quantities[:1]
    return tuple(value for value, _ in quantities)


def _differentiable_values(
    formula: Callable,
    xp: Any,
    a: Any,
    b: Any,
    parameters: tuple,
    *,
    distance_only: bool | None,
) -> tuple:
    first, second = _working_precision(xp, a), _working_precision(xp, b)

    def diagnostics() -> tuple:
        inputs = _diagnostic_inputs(xp, a, b)
        return formula(xp, *inputs, *parameters, differentiate=True)

    if distance_only is None:
        quantities = diagnostics()
    else:
        # At a finite match the scalar Lab gradient is zero by convention. Use
        # constant inputs on that AD path: a tiny nonzero chroma can otherwise
        # multiply a zero adjoint by an overflowing inverse radius.
        match = xp.all((first == second) & xp.isfinite(first), axis=-1, keepdims=True)
        safe_a = xp.where(match, 0, first)
        safe_b = xp.where(match, 0, second)
        quantities = formula(xp, safe_a, safe_b, *parameters, differentiate=True)[:1]
        if not distance_only:
            # Each diagnostic has its own derivative at the original inputs.
            quantities += diagnostics()[1:]
    # The marker has derivative one in each Lab coordinate. Its coefficient
    # makes the derivative undefined only where this quantity has a singularity.
    marker = xp.sum(first, axis=-1) + xp.sum(second, axis=-1)
    return tuple(
        with_partials(
            xp,
            value,
            (value, marker),
            (xp.where(undefined, 0.0, 1.0), xp.where(undefined, xp.nan, 0.0)),
        )
        for value, undefined in quantities
    )


@cache
def _jax_metric(
    formula: Callable, parameters: tuple, distance_only: bool | None
) -> Callable:
    jax = importlib.import_module("jax")
    xp = importlib.import_module("jax.numpy")

    @jax.custom_jvp
    def distance(a: Any, b: Any, *variable_parameters: Any) -> tuple:
        return _forward(
            formula,
            xp,
            a,
            b,
            parameters + variable_parameters,
            distance_only=distance_only,
        )

    @distance.defjvp
    def jvp(primals: tuple, tangents: tuple) -> tuple:
        values = distance(*primals)

        def smooth(a: Any, b: Any, *variable_parameters: Any) -> tuple:
            return _differentiable_values(
                formula,
                xp,
                a,
                b,
                parameters + variable_parameters,
                distance_only=distance_only,
            )

        _, slopes = jax.jvp(smooth, primals, tangents)
        return values, tuple(
            s.astype(v.dtype) for s, v in zip(slopes, values, strict=True)
        )

    return distance


def evaluate(
    formula: Callable,
    first: Any,
    second: Any,
    *parameters: Any,
    variable_parameters: tuple = (),
    distance_only: bool | None = None,
) -> tuple:
    """Evaluate a Lab formula and use its per-quantity first-order rules during AD.

    The formula returns (value, undefined) pairs. Fixed parameters describe
    a choice of standard weights. Variable parameters are operands so their
    derivatives remain available to JAX transformations. Set distance_only to
    True for a scalar distance or False to include its diagnostics. Leave it
    unset for a formula that returns only intermediates.
    """
    first, second = xp_as_float_arrays(to_domain_100(first), to_domain_100(second))
    if first.shape[-1:] != (3,) or second.shape[-1:] != (3,):
        message = "Lab inputs must have three coordinates on the last axis."
        raise ValueError(message)
    xp = array_namespace(first, second)
    if is_jax_namespace(xp):
        return _jax_metric(formula, parameters, distance_only)(
            first, second, *variable_parameters
        )
    weights = parameters + variable_parameters
    values = _forward(formula, xp, first, second, weights, distance_only=distance_only)
    if is_torch_namespace(xp):
        torch = importlib.import_module("torch")
        # Forward AD can be active even when neither input requires reverse AD.
        operands = (first, second, *variable_parameters)
        if any(
            isinstance(operand, torch.Tensor)
            and (
                operand.requires_grad
                or torch.autograd.forward_ad.unpack_dual(operand).tangent is not None
            )
            for operand in operands
        ):
            precise = _differentiable_values(
                formula, xp, first, second, weights, distance_only=distance_only
            )
            return tuple(
                with_partials(xp, v, (p,), (xp.ones_like(p),))
                for v, p in zip(values, precise, strict=True)
            )
    return tuple(as_float(v) if v.ndim == 0 else v for v in values)
