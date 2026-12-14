"""Select the execution path for a pair of Lab arrays and a delta E formula."""

# Copyright 2013 Colour Developers
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import importlib
import math
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from colour.difference import _delta_e_derivatives as ad
from colour.utilities import (
    array_namespace,
    as_float,
    is_jax_namespace,
    is_numpy_namespace,
    is_torch_namespace,
    to_domain_100,
    xp_as_float_arrays,
)

if TYPE_CHECKING:
    from collections.abc import Callable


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


# Bound the temporary arrays for eager image comparisons. Each colour pair
# needs several dozen intermediate values across the three formulas.
_NUMPY_BLOCK_SIZE = 65536


def _numpy_forward_blocks(
    formula: Callable,
    xp: Any,
    a: Any,
    b: Any,
    parameters: tuple,
    *,
    distance_only: bool | None,
) -> tuple:
    """Evaluate broadcast Lab pairs in cache-sized blocks in logical pixel order."""
    shape = np.broadcast_shapes(a.shape, b.shape)[:-1]
    count = math.prod(shape)
    if count <= _NUMPY_BLOCK_SIZE:
        return _forward(formula, xp, a, b, parameters, distance_only=distance_only)

    # Buffer strided or broadcast views without flattening a copy of the
    # whole image. Each external loop covers a multiple of three coordinates.
    blocks = np.nditer(
        (a, b),
        flags=["external_loop", "buffered"],
        order="C",
        buffersize=3 * _NUMPY_BLOCK_SIZE,
    )
    outputs = ()
    offset = 0
    for first, second in blocks:
        values = _forward(
            formula,
            xp,
            first.reshape(-1, 3),
            second.reshape(-1, 3),
            parameters,
            distance_only=distance_only,
        )
        if not outputs:
            outputs = tuple(np.empty(count, dtype=v.dtype) for v in values)
        size = values[0].size
        for output, value in zip(outputs, values, strict=True):
            output[offset : offset + size] = value
        offset += size
    return tuple(output.reshape(shape) for output in outputs)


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
            return ad.differentiable_values(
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
    forward = _forward
    if is_numpy_namespace(xp) and all(np.ndim(v) == 0 for v in variable_parameters):
        forward = _numpy_forward_blocks
    values = forward(formula, xp, first, second, weights, distance_only=distance_only)
    if is_torch_namespace(xp):
        torch = importlib.import_module("torch")
        # no_grad disables reverse AD but still propagates forward tangents.
        reverse_enabled = torch.is_grad_enabled()
        operands = (first, second, *variable_parameters)
        if any(
            isinstance(operand, torch.Tensor)
            and (
                (reverse_enabled and operand.requires_grad)
                or torch.autograd.forward_ad.unpack_dual(operand).tangent is not None
            )
            for operand in operands
        ):
            precise = ad.differentiable_values(
                formula, xp, first, second, weights, distance_only=distance_only
            )
            return tuple(
                ad.with_partials(xp, v, (p,), (xp.ones_like(p),))
                for v, p in zip(values, precise, strict=True)
            )
    return tuple(as_float(v) if v.ndim == 0 else v for v in values)
