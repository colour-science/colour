"""
Dispatch delta E formulas and attach their partial derivatives.

The formula supplies values in the requested evaluation mode and defines
the local partials. This module handles batching, precision and the JAX
and PyTorch differentiation protocols.
"""

# Copyright 2013 Colour Developers
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import importlib
import math
import sys
from enum import Enum, auto
from functools import cache, partial
from itertools import product
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from colour.utilities import (
    array_namespace,
    as_float,
    is_gradient_tracked,
    is_jax_namespace,
    is_numpy_namespace,
    is_torch_namespace,
    to_domain_100,
    xp_as_float_arrays,
    xp_astype,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from colour.hints import (
        ArrayLike,
        NDArrayBoolean,
        NDArrayFloat,
        ProtocolArrayNamespace,
    )


__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "EvaluationMode",
    "DistanceValues",
    "IntermediateValues",
    "Values",
    "all_eager",
    "can_inspect_batch",
    "constant",
    "evaluate",
    "mark_undefined",
    "ordered",
    "sparse_eager",
    "with_partials",
    "working_precision",
]


class EvaluationMode(Enum):
    """Select the quantities returned by the formula."""

    DISTANCE = auto()
    DISTANCE_AND_COMPONENTS = auto()
    INTERMEDIATES = auto()


type DistanceValues = (
    tuple[NDArrayFloat] | tuple[NDArrayFloat, NDArrayFloat, NDArrayFloat, NDArrayFloat]
)
type IntermediateValues = tuple[
    NDArrayFloat,
    NDArrayFloat,
    NDArrayFloat,
    NDArrayFloat,
    NDArrayFloat,
    NDArrayFloat,
    NDArrayFloat,
]
type Values = DistanceValues | IntermediateValues


class _Formula(Protocol):
    """Describe a Lab formula evaluated by the backend dispatcher."""

    def __call__(
        self,
        xp: ProtocolArrayNamespace,
        first: NDArrayFloat,
        second: NDArrayFloat,
        /,
        *parameters: Any,
        mode: EvaluationMode,
        differentiate: bool,
    ) -> Values:
        """Return distance, distance and components, or seven intermediates."""
        ...


def _torch_can_read_scalar(mask: Any) -> bool:
    """Check that reading a tensor scalar will not interrupt a transform or capture."""
    torch = sys.modules["torch"]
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


def _can_read_mask(xp: ProtocolArrayNamespace, mask: NDArrayBoolean) -> bool:
    """Check whether eager indexing and data-dependent control flow are available."""
    if is_numpy_namespace(xp):
        return True
    if is_jax_namespace(xp):
        return not is_gradient_tracked(mask)
    if is_torch_namespace(xp):
        return _torch_can_read_scalar(mask)
    if xp.__name__.rsplit(".", 1)[-1] == "cupy":
        cuda = cast("ModuleType", xp).cuda
        with cast("Any", mask).device:
            return (
                not cuda.runtime.is_hip and not cuda.get_current_stream().is_capturing()
            )
    return False


def all_eager(xp: ProtocolArrayNamespace, mask: NDArrayBoolean) -> bool:
    """Return whether every entry passes a test that can be read eagerly."""
    return _can_read_mask(xp, mask) and bool(xp.all(mask))


# Index construction and scalar reads cost more than dense arithmetic on
# small arrays. Compact larger masks only if at most one eighth need repair.
_MIN_COMPACT_PAIRS = 256
_COMPACT_DENSITY_DIVISOR = 8


def can_inspect_batch(xp: ProtocolArrayNamespace, mask: NDArrayBoolean) -> bool:
    """Check that a large batch can be inspected eagerly."""
    return _can_read_mask(xp, mask) and math.prod(mask.shape) >= _MIN_COMPACT_PAIRS


def sparse_eager(xp: ProtocolArrayNamespace, mask: NDArrayBoolean) -> bool:
    """Use compact indexing when few elements need the fallback."""
    # JAX boolean gathers create data-dependent shapes and functional scatters.
    # Its fixed-shape elementwise fallback avoids both costs.
    return (
        not is_jax_namespace(xp)
        and can_inspect_batch(xp, mask)
        and int(cast("ModuleType", xp).count_nonzero(mask))
        <= math.prod(mask.shape) // _COMPACT_DENSITY_DIVISOR
    )


def _forward(
    formula: _Formula,
    xp: ProtocolArrayNamespace,
    a: NDArrayFloat,
    b: NDArrayFloat,
    parameters: tuple,
    *,
    mode: EvaluationMode,
) -> Values:
    """Evaluate the requested outputs without recording derivative work."""
    return formula(xp, a, b, *parameters, mode=mode, differentiate=False)


# Bound the temporary arrays for eager image comparisons. Each colour pair
# needs several dozen intermediate values across the three formulas.
_CPU_BLOCK_SIZE = 65536


def _cpu_forward_blocks(
    formula: _Formula,
    xp: ProtocolArrayNamespace,
    a: NDArrayFloat,
    b: NDArrayFloat,
    parameters: tuple,
    *,
    mode: EvaluationMode,
    block_size: int,
) -> Values:
    """Evaluate broadcast Lab pairs in cache-sized blocks in logical pixel order."""
    shape = np.broadcast_shapes(a.shape, b.shape)[:-1]
    count = math.prod(shape)
    if count <= block_size:
        return _forward(formula, xp, a, b, parameters, mode=mode)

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
            values = _forward(formula, xp, a[index], b[index], parameters, mode=mode)
            if not outputs:
                outputs = tuple(
                    cast("ModuleType", xp).empty(shape, dtype=v.dtype, device=v.device)
                    for v in values
                )
            for output, value in zip(outputs, values, strict=True):
                output[index] = value
    return cast("Values", outputs)


@cache
def _jax_metric(formula: _Formula, parameters: tuple, mode: EvaluationMode) -> Callable:
    jax = importlib.import_module("jax")
    xp = cast("ProtocolArrayNamespace", importlib.import_module("jax.numpy"))

    @jax.custom_jvp
    def distance(a: NDArrayFloat, b: NDArrayFloat, *variable_parameters: Any) -> tuple:
        return _forward(
            formula,
            xp,
            a,
            b,
            parameters + variable_parameters,
            mode=mode,
        )

    @distance.defjvp
    def jvp(primals: tuple, tangents: tuple) -> tuple:
        values = distance(*primals)

        def smooth(
            a: NDArrayFloat, b: NDArrayFloat, *variable_parameters: Any
        ) -> tuple:
            return formula(
                xp,
                a,
                b,
                *parameters,
                *variable_parameters,
                mode=mode,
                differentiate=True,
            )

        _, slopes = jax.jvp(smooth, primals, tangents)
        return values, tuple(
            s.astype(v.dtype) for s, v in zip(slopes, values, strict=True)
        )

    return distance


def evaluate(
    formula: _Formula,
    first: ArrayLike,
    second: ArrayLike,
    *parameters: Any,
    variable_parameters: tuple = (),
    mode: EvaluationMode,
) -> Values:
    """
    Evaluate the requested quantities of a Lab formula.

    Parameters
    ----------
    formula
        Receives the normalized Lab operands, fixed parameters followed by
        variable parameters, and the evaluation and differentiation modes.
    first, second
        Reference and sample Lab values in the active domain scale. Their
        shapes are broadcastable and end in three coordinates ordered L*, a*, b*.
    parameters
        Fixed formula parameters, such as a standard's parametric factors.
    variable_parameters
        Formula parameters that may themselves be differentiable arrays.
    mode
        Requested formula outputs.

    Returns
    -------
    :class:`tuple`
        Arrays in the order defined by the formula for the requested mode.
    """
    first, second = xp_as_float_arrays(to_domain_100(first), to_domain_100(second))
    if first.shape[-1:] != (3,) or second.shape[-1:] != (3,):
        message = "Lab inputs must have three coordinates on the last axis."
        raise ValueError(message)
    xp = array_namespace(first, second)
    if is_jax_namespace(xp):
        return _jax_metric(formula, parameters, mode)(
            first, second, *variable_parameters
        )
    weights = parameters + variable_parameters
    use_blocks = is_numpy_namespace(xp)
    workers = 1
    if is_torch_namespace(xp):
        torch = sys.modules["torch"]
        # no_grad disables reverse AD but still propagates forward tangents.
        reverse_enabled = torch.is_grad_enabled()
        tensor_first, tensor_second = cast("Any", first), cast("Any", second)
        operands = (tensor_first, tensor_second, *variable_parameters)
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
                values = _forward(formula, xp, first, second, weights, mode=mode)
            precise = formula(
                xp,
                first,
                second,
                *weights,
                mode=mode,
                differentiate=True,
            )
            return cast(
                "Values",
                tuple(
                    with_partials(xp, v, (p,), (xp.ones_like(p),))
                    for v, p in zip(values, precise, strict=True)
                ),
            )
        use_blocks = (
            tensor_first.device.type == "cpu"
            and max(first.ndim, second.ndim) > 1
            and _torch_can_read_scalar(first)
        )
        if use_blocks:
            # Give each native worker a cache-sized share of the block.
            workers = torch.get_num_threads()
    forward = _forward
    if use_blocks and all(np.ndim(v) == 0 for v in variable_parameters):
        forward = partial(_cpu_forward_blocks, block_size=workers * _CPU_BLOCK_SIZE)
    values = forward(formula, xp, first, second, weights, mode=mode)
    return cast("Values", tuple(as_float(v) if v.ndim == 0 else v for v in values))


def working_precision(xp: ProtocolArrayNamespace, value: NDArrayFloat) -> NDArrayFloat:
    """Widen first-order intermediates when the backend supports float64."""
    if value.dtype == xp.float32 and (
        (is_torch_namespace(xp) and getattr(value.device, "type", None) != "mps")
        or (is_jax_namespace(xp) and sys.modules["jax"].config.jax_enable_x64)
    ):
        return xp_astype(value, xp.float64, xp=xp)
    return value


def ordered[T](xp: ProtocolArrayNamespace, values: T) -> T:
    """Keep XLA from recomputing shared terms or reassociating scaled ratios."""
    if is_jax_namespace(xp):
        return _jax_barrier()(values)
    return values


@cache
def _jax_barrier() -> Callable:
    jax = importlib.import_module("jax")
    barrier = jax.lax.optimization_barrier
    try:
        jax.grad(barrier)(1.0)
    except NotImplementedError:
        # Older JAX releases can lower the barrier, but lack its AD rules.
        return _jax_linear_barrier(jax, barrier)
    return barrier


def _jax_linear_barrier(jax: ModuleType, barrier: Callable) -> Callable:
    """Keep scaled arithmetic ordered through AD on older JAX releases."""
    core = importlib.import_module("jax.extend.core")
    ad = importlib.import_module("jax.interpreters.ad")
    batching = importlib.import_module("jax.interpreters.batching")
    mlir = importlib.import_module("jax.interpreters.mlir")
    primitive = core.Primitive("colour_delta_e_linear_barrier")
    primitive.multiple_results = True

    def apply(*values: Any) -> tuple:
        return barrier(values)

    def pass_nonzero(values: tuple) -> tuple:
        active = [value for value in values if not isinstance(value, ad.Zero)]
        ordered_values = iter(primitive.bind(*active) if active else ())
        return tuple(
            value if isinstance(value, ad.Zero) else next(ordered_values)
            for value in values
        )

    primitive.def_impl(apply)
    primitive.def_abstract_eval(lambda *values: values)
    mlir.register_lowering(primitive, mlir.lower_fun(apply))
    batching.primitive_batchers[primitive] = lambda values, axes: (
        primitive.bind(*values),
        axes,
    )
    ad.primitive_jvps[primitive] = lambda values, tangents: (
        primitive.bind(*values),
        pass_nonzero(tangents),
    )
    ad.primitive_transposes[primitive] = lambda cotangents, *_values: pass_nonzero(
        cotangents
    )

    def ordered[T](values: T) -> T:
        leaves, structure = jax.tree_util.tree_flatten(values)
        return structure.unflatten(primitive.bind(*leaves))

    return ordered


@cache
def _jax_undefined_product() -> Callable:
    """Multiply a tangent by a partial, with zero absorbing an undefined slope."""
    xp = importlib.import_module("jax.numpy")
    core = importlib.import_module("jax.extend.core")
    ad = importlib.import_module("jax.interpreters.ad")
    batching = importlib.import_module("jax.interpreters.batching")
    mlir = importlib.import_module("jax.interpreters.mlir")

    def product(partial: Any, tangent: Any) -> Any:
        partial = xp.where(tangent == 0, 0, partial)
        return partial * tangent

    primitive = core.Primitive("colour_delta_e_undefined_product")
    primitive.def_impl(product)
    primitive.def_abstract_eval(lambda _partial, tangent: tangent)
    mlir.register_lowering(primitive, mlir.lower_fun(product, multiple_results=False))
    batching.defbroadcasting(primitive)
    ad.defjvp(primitive, None, lambda t, partial, _: primitive.bind(partial, t))
    ad.primitive_transposes[primitive] = lambda cotangent, partial, _: (
        None,
        product(partial, cotangent),
    )
    return primitive.bind


@cache
def _jax_partials(undefined: bool) -> Callable:
    jax = importlib.import_module("jax")

    @jax.custom_jvp
    def with_partials(value: Any, _operands: tuple, _partials: tuple) -> Any:
        return value

    @with_partials.defjvp
    def jvp(primals: tuple, tangents: tuple) -> tuple:
        _, _, partials = primals
        _, directions, _ = tangents
        # Calling the decorated function keeps the primal available to nested AD.
        value = with_partials(*primals)
        if undefined:
            multiply = _jax_undefined_product()
            return value, sum(
                multiply(p, d) for p, d in zip(partials, directions, strict=True)
            )
        return value, sum(p * d for p, d in zip(partials, directions, strict=True))

    return with_partials


@cache
def _torch_partials(undefined: bool) -> Callable:
    torch = sys.modules["torch"]

    def product(partial: Any, tangent: Any) -> Any:
        if undefined:
            partial = torch.where(tangent == 0, torch.zeros_like(partial), partial)
        return partial * tangent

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
            return (
                None,
                *(product(p, gradient) for p in partials),
                *(None for _ in partials),
            )

        @staticmethod
        def jvp(ctx: Any, _: Any, *directions: Any) -> Any:
            tangent: Any = sum(
                product(p, d)
                for p, d in zip(ctx.saved_tensors, directions, strict=False)
            )
            return tangent.to(ctx.output_dtype)

    return WithPartials.apply


def constant(xp: ProtocolArrayNamespace, value: NDArrayFloat) -> NDArrayFloat:
    """Hold an operand constant when providing its derivative separately."""
    if is_jax_namespace(xp):
        return importlib.import_module("jax").lax.stop_gradient(value)
    return cast("Any", value).detach()


def with_partials(
    xp: ProtocolArrayNamespace,
    value: NDArrayFloat,
    operands: tuple[NDArrayFloat, ...],
    partials: tuple[NDArrayFloat, ...],
    *,
    undefined: bool = False,
) -> NDArrayFloat:
    """
    Attach local partial derivatives to the given value.

    Parameters
    ----------
    xp
        Array namespace.
    value
        Result in the broadcast shape of the operands.
    operands, partials
        Input arrays and their corresponding partial derivatives in the
        same order. Each partial has units of the result per unit of its
        operand and broadcasts with that operand to the result shape.
    undefined
        Whether a zero tangent or cotangent should suppress an undefined
        partial before summation.

    Returns
    -------
    :class:`numpy.ndarray`
        Unchanged value with its derivatives supplied by the formula.
    """
    if is_jax_namespace(xp):
        jax = importlib.import_module("jax")
        return _jax_partials(undefined)(
            jax.lax.stop_gradient(value), operands, ordered(xp, partials)
        )
    if is_torch_namespace(xp):
        return _torch_partials(undefined)(constant(xp, value), *operands, *partials)
    return value


def mark_undefined(
    xp: ProtocolArrayNamespace,
    value: NDArrayFloat,
    *groups: tuple[NDArrayBoolean, tuple[NDArrayFloat, ...]],
) -> NDArrayFloat:
    """
    Attach undefined partials to the affected coordinates of a result.

    Each group gives a mask over colour pairs and the coordinates it affects.
    The coordinates and masks broadcast to the result shape. A zero cotangent
    contributes zero before any reduction into shared operands.
    """
    affected = groups[0][0]
    for mask, _ in groups[1:]:
        affected = affected | mask
    if all_eager(xp, ~affected):
        return value

    operands = []
    partials = []
    for mask, coordinates in groups:
        slope = xp.where(mask, xp.full_like(value, math.nan), xp.zeros_like(value))
        for coordinate in coordinates:
            coord = xp.broadcast_to(coordinate, value.shape)
            # The JAX primitive requires a common shape and dtype.
            operands.append(xp_astype(coord, value.dtype, xp=xp))
            partials.append(slope)
    return with_partials(
        xp, value, (value, *operands), (xp.ones_like(value), *partials), undefined=True
    )
