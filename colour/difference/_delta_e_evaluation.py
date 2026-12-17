"""Select the execution path for a pair of Lab arrays and a delta E formula."""

# Copyright 2013 Colour Developers
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import importlib
import math
from functools import cache, partial
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np

from colour.difference import _delta_e_derivatives as ad
from colour.utilities import (
    array_namespace,
    as_float,
    is_gradient_tracked,
    is_jax_namespace,
    is_numpy_namespace,
    is_torch_namespace,
    to_domain_100,
    xp_as_float_arrays,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _torch_can_read_scalar(mask: Any) -> bool:
    """Check that reading a tensor scalar will not interrupt a transform or capture."""
    torch = importlib.import_module("torch")
    compiler = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if (
        compiler is None
        or compiler()
        or torch.jit.is_tracing()
        or type(mask) is not torch.Tensor
        or mask.device.type not in {"cpu", "cuda", "mps"}
        # vmap wraps native tensors and disallows data-dependent Python control flow.
        or torch._C._are_functorch_transforms_active()  # noqa: SLF001
    ):
        return False
    if mask.is_cuda:
        with torch.cuda.device(mask.device):
            return not torch.cuda.is_current_stream_capturing()
    return True


def _can_read_mask(xp: Any, mask: Any) -> bool:
    """Check whether eager indexing and data-dependent control flow are available."""
    if is_numpy_namespace(xp):
        return True
    if is_jax_namespace(xp):
        return not is_gradient_tracked(mask)
    if is_torch_namespace(xp):
        return _torch_can_read_scalar(mask)
    if xp.__name__.rsplit(".", 1)[-1] == "cupy":
        with mask.device:
            return (
                not xp.cuda.runtime.is_hip
                and not xp.cuda.get_current_stream().is_capturing()
            )
    return False


def all_eager(xp: Any, mask: Any) -> bool:
    """Return whether every entry passes a test that can be read eagerly."""
    return _can_read_mask(xp, mask) and bool(xp.all(mask))


# Index construction and scalar reads cost more than dense arithmetic on
# small arrays. Compact larger masks only if at most one eighth need repair.
_MIN_COMPACT_PAIRS = 256
_COMPACT_DENSITY_DIVISOR = 8


def can_inspect_batch(xp: Any, mask: Any) -> bool:
    """Check that a large batch can be inspected eagerly."""
    return _can_read_mask(xp, mask) and math.prod(mask.shape) >= _MIN_COMPACT_PAIRS


def sparse_eager(xp: Any, mask: Any) -> bool:
    """Use compact indexing when few elements need the fallback."""
    # JAX boolean gathers create data-dependent shapes and functional scatters.
    # Its fixed-shape elementwise fallback avoids both costs.
    return (
        not is_jax_namespace(xp)
        and can_inspect_batch(xp, mask)
        and int(xp.count_nonzero(mask))
        <= math.prod(mask.shape) // _COMPACT_DENSITY_DIVISOR
    )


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
_CPU_BLOCK_SIZE = 65536


def _cpu_forward_blocks(
    formula: Callable,
    xp: Any,
    a: Any,
    b: Any,
    parameters: tuple,
    *,
    distance_only: bool | None,
    block_size: int,
) -> tuple:
    """Evaluate broadcast Lab pairs in cache-sized blocks in logical pixel order."""
    shape = np.broadcast_shapes(a.shape, b.shape)[:-1]
    count = math.prod(shape)
    if count <= block_size:
        return _forward(formula, xp, a, b, parameters, distance_only=distance_only)

    # Keep trailing dimensions together and slice the broadcast views. This
    # bounds temporary storage even for transposed and zero-stride inputs.
    axis = len(shape) - 1
    inner_size = 1
    while axis > 0 and inner_size * shape[axis] <= block_size:
        inner_size *= shape[axis]
        axis -= 1
    step = max(1, block_size // inner_size)
    a, b = xp.broadcast_to(a, (*shape, 3)), xp.broadcast_to(b, (*shape, 3))
    outputs = ()
    for prefix in product(*(range(n) for n in shape[:axis])):
        for start in range(0, shape[axis], step):
            index = (*prefix, slice(start, start + step))
            values = _forward(
                formula, xp, a[index], b[index], parameters, distance_only=distance_only
            )
            if not outputs:
                outputs = tuple(
                    xp.empty(shape, dtype=v.dtype, device=v.device) for v in values
                )
            for output, value in zip(outputs, values, strict=True):
                output[index] = value
    return outputs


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
                all_eager=all_eager,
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
    use_blocks = is_numpy_namespace(xp)
    workers = 1
    if is_torch_namespace(xp):
        torch = importlib.import_module("torch")
        # no_grad disables reverse AD but still propagates forward tangents.
        reverse_enabled = torch.is_grad_enabled()
        operands = (first, second, *variable_parameters)
        differentiate = any(
            isinstance(operand, torch.Tensor)
            and (
                (reverse_enabled and operand.requires_grad)
                or torch.autograd.forward_ad.unpack_dual(operand).tangent is not None
            )
            for operand in operands
        )
        if differentiate:
            # The derivative rules below supply the gradient of every returned
            # value. Recording the value-only calculation retains a second graph.
            with torch.no_grad():
                values = _forward(
                    formula, xp, first, second, weights, distance_only=distance_only
                )
            precise = ad.differentiable_values(
                formula,
                xp,
                first,
                second,
                weights,
                distance_only=distance_only,
                all_eager=all_eager,
            )
            return tuple(
                ad.with_partials(xp, v, (p,), (xp.ones_like(p),))
                for v, p in zip(values, precise, strict=True)
            )
        use_blocks = (
            first.device.type == "cpu"
            and max(first.ndim, second.ndim) > 1
            and _torch_can_read_scalar(first)
        )
        if use_blocks:
            # Give each native worker a cache-sized share of the block.
            workers = torch.get_num_threads()
    forward = _forward
    if use_blocks and all(np.ndim(v) == 0 for v in variable_parameters):
        forward = partial(_cpu_forward_blocks, block_size=workers * _CPU_BLOCK_SIZE)
    values = forward(formula, xp, first, second, weights, distance_only=distance_only)
    return tuple(as_float(v) if v.ndim == 0 else v for v in values)
