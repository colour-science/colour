"""
Define the unit tests for the :mod:`colour.difference.delta_e` module.

References
----------
-   :cite:`Sharma2005b` : Sharma, G., Wu, W., & Dalal, E. N. (2005). The
    CIEDE2000 color-difference formula: Implementation notes, supplementary
    test data, and mathematical observations. Color Research & Application,
    30(1), 21-30. doi:10.1002/col.20070
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from colour.hints import Callable, ModuleType

from functools import partial
from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

from colour.algebra import euclidean_distance
from colour.constants import DTYPE_FLOAT_DEFAULT, TOLERANCE_ABSOLUTE_TESTS
from colour.difference import _delta_e_evaluation as evaluation
from colour.difference import (
    delta_E,
    delta_e,
    delta_E_CIE1976,
    delta_E_CIE1994,
    delta_E_CIE2000,
    delta_E_CMC,
    delta_E_HyAB,
    delta_E_HyCH,
    delta_E_ITP,
)
from colour.difference.delta_e import intermediate_attributes_CIE2000
from colour.utilities import (
    ColourUsageWarning,
    array_api_enable,
    array_namespace,
    as_ndarray,
    caching_enable,
    domain_range_scale,
    ignore_numpy_errors,
    set_default_float_dtype,
    xp_as_array,
    xp_assert_close,
    xp_reshape,
)

__author__ = "Colour Developers"
__copyright__ = "Copyright 2013 Colour Developers"
__license__ = "BSD-3-Clause - https://opensource.org/licenses/BSD-3-Clause"
__maintainer__ = "Colour Developers"
__email__ = "colour-developers@colour-science.org"
__status__ = "Production"

__all__ = [
    "TestDelta_E_CIE1976",
    "TestDelta_E_CIE1994",
    "TestDelta_E_CIE2000",
    "TestDelta_E_CMC",
    "TestDelta_E_ITP",
    "TestDelta_E_HyAB",
    "TestDelta_E_HyCH",
]


def test_delta_E_array_api_strict() -> None:
    """Evaluate scalar distances and diagnostics without optional namespace dtypes."""
    pytest.importorskip("array_api_compat")
    xp = pytest.importorskip("array_api_strict")
    first = xp.asarray([50, 5, 10], dtype=xp.float64)
    second = xp.asarray([55, 3, 4], dtype=xp.float64)
    metrics = delta_E_CIE1994, delta_E_CIE2000, delta_E_CMC
    for metric in metrics:
        expected = metric(np.array([50.0, 5.0, 10.0]), np.array([55.0, 3.0, 4.0]))
        with array_api_enable(True):
            result = metric(first, second)
            assert result.dtype == xp.float64
            np.testing.assert_allclose(as_ndarray(result), expected)
            np.testing.assert_allclose(
                as_ndarray(metric(first, second, additional_data=True).dE), expected
            )


def test_delta_E_torch_fullgraph(xp: ModuleType) -> None:
    """Compile the ordinary CPU forward path with no graph breaks."""
    if xp.__name__ != "torch" or xp.get_default_device().type != "cpu":
        pytest.skip("Requires PyTorch on CPU.")

    first = xp.tensor([50, 5, 10], dtype=xp.float64)
    second = xp.tensor([55, 3, 4], dtype=xp.float64)
    # Keep namespace cache population outside the graph, even in isolation.
    with caching_enable(False):
        for metric in (delta_E_CIE1994, delta_E_CIE2000, delta_E_CMC):
            compiled = xp.compile(metric, backend="eager", fullgraph=True)
            xp.testing.assert_close(compiled(first, second), metric(first, second))


def test_delta_E_broadcast_diagnostic_jvp(xp: ModuleType) -> None:
    """Match pairwise diagnostic tangents when either Lab operand broadcasts."""
    if xp.__name__ == "jax.numpy":
        jvp = pytest.importorskip("jax").jvp
    elif xp.__name__ == "torch":
        jvp = xp.func.jvp
    else:
        pytest.skip("Requires forward-mode differentiation.")

    reference = xp_as_array([50.0, 5.0, 10.0], xp=xp)
    samples = xp_as_array([[55.0, 3.0, 4.0], [52.0, 4.0, 9.0]], xp=xp)
    for metric in (delta_E_CIE1994, delta_E_CIE2000, delta_E_CMC):

        def diagnostics(
            a: typing.Any, b: typing.Any, metric: Callable = metric
        ) -> tuple:
            return tuple(metric(a, b, additional_data=True).values)

        for sample_first in (False, True):
            inputs = (samples, reference) if sample_first else (reference, samples)
            tangents = tuple(xp.ones_like(v) for v in inputs)
            _, actual = jvp(diagnostics, inputs, tangents)
            rows = []
            for sample in samples:
                pair = (sample, reference) if sample_first else (reference, sample)
                _, result = jvp(diagnostics, pair, tuple(xp.ones_like(v) for v in pair))
                rows.append(result)
            for value, expected in zip(actual, zip(*rows, strict=True), strict=True):
                xp_assert_close(
                    value, xp.stack(expected), atol=TOLERANCE_ABSOLUTE_TESTS
                )


def test_delta_E_selected_batch_gradient(xp: ModuleType, autodiff: Callable) -> None:
    """An unused singular row contributes zero to a broadcast Lab gradient."""
    for metric, singular in (
        (delta_E_CIE1994, [55, 0, 0]),
        (delta_E_CIE2000, [55, -5, -10]),
        (delta_E_CMC, [55, 0, 0]),
    ):
        for additional_data in (False, True):

            def distances(
                a: typing.Any,
                b: typing.Any,
                metric: Callable = metric,
                additional_data: bool = additional_data,
            ) -> typing.Any:
                if additional_data:
                    return metric(a, b, additional_data=True).dE
                return metric(a, b)

            def select(a: typing.Any, b: typing.Any) -> typing.Any:
                return distances(a, b)[0]

            reference, sample = [50.0, 5.0, 10.0], [55.0, 3.0, 4.0]
            value, actual, _ = autodiff(
                select, reference, [sample, singular], check=False
            )
            expected_value, expected, _ = autodiff(
                distances, reference, sample, check=False
            )
            xp_assert_close(value, expected_value, atol=TOLERANCE_ABSOLUTE_TESTS)
            xp_assert_close(actual[0], expected[0], atol=TOLERANCE_ABSOLUTE_TESTS)
            xp_assert_close(actual[1][0], expected[1], atol=TOLERANCE_ABSOLUTE_TESTS)
            xp_assert_close(actual[1][1], xp.zeros_like(expected[1]), atol=0, rtol=0)


def test_delta_E_neutral_pair_smooth_derivatives(
    autodiff: Callable,
) -> None:
    """Retain the smooth Lab operand and CMC weight derivatives at a neutral pair."""
    chromatic, neutral = [50.0, 5.0, 10.0], [55.0, 0.0, 0.0]
    for metric in (delta_E_CIE1994, delta_E_CIE2000, delta_E_CMC):

        def distance(chroma: typing.Any, metric: Callable = metric) -> typing.Any:
            fixed = xp_as_array(neutral, dtype=chroma.dtype, xp=array_namespace(chroma))
            return metric(chroma, fixed)

        autodiff(distance, chromatic)

    def cmc(lightness: typing.Any, chroma: typing.Any) -> typing.Any:
        namespace = array_namespace(lightness, chroma)
        first = xp_as_array(chromatic, dtype=lightness.dtype, xp=namespace)
        second = xp_as_array(neutral, dtype=lightness.dtype, xp=namespace)
        return delta_E_CMC(first, second, l=lightness, c=chroma)

    _value, gradients, _ = autodiff(cmc, 2.0, 1.0)
    xp_assert_close(gradients[0], -0.28789, atol=max(TOLERANCE_ABSOLUTE_TESTS, 5e-6))


def test_delta_E_CIE2000_axis_partials(xp: ModuleType, autodiff: Callable) -> None:
    """Preserve radial derivatives at opposite hues and the red wrap."""
    first = [[50, 0, 10], [50, 10, 0], [50, 10, 0]]
    second = [[55, 0, -20], [55, -20, 0], [55, 20, 0]]
    # Probe the boundary along its smooth coordinate for either operand.
    for a, b in ((first, second), (second, first)):

        def distance(u: typing.Any, v: typing.Any) -> typing.Any:
            return delta_E_CIE2000(u, v, additional_data=True).dE

        for metric in (delta_E_CIE2000, distance):
            _, gradients, inputs = autodiff(metric, a, b, check=False)
            for index, gradient in enumerate(gradients):
                step = 0.02 if gradient.dtype == xp.float32 else 1e-4
                delta = step * xp_as_array([[0, 0, 1], [0, 1, 0], [0, 1, 0]], xp=xp)
                plus, minus = list(inputs), list(inputs)
                plus[index] = inputs[index] + delta
                minus[index] = inputs[index] - delta
                expected = (metric(*plus) - metric(*minus)) / (2 * step)
                radial = xp.stack((gradient[0, 2], gradient[1, 1], gradient[2, 1]))
                xp_assert_close(
                    radial, expected, atol=max(TOLERANCE_ABSOLUTE_TESTS, 1e-8)
                )
                assert xp.isnan(gradient[0, 1])
                assert xp.all(xp.isnan(gradient[1:, 2]))


def test_delta_E_hue_axis_partials(xp: ModuleType, autodiff: Callable) -> None:
    """Retain zero hue partials when varying a radius or holding a neutral fixed."""
    for metric in (delta_E_CIE1994, delta_E_CMC, delta_E_CIE2000):

        def hue(a: typing.Any, b: typing.Any, metric: Callable = metric) -> typing.Any:
            return metric(a, b, additional_data=True).dH

        _, gradients, _ = autodiff(
            hue, [[50, 0, 0], [50, 0, 10]], [[55, 0, 0], [55, 0, 20]], check=False
        )
        for gradient in gradients:
            assert xp.all(gradient[0] == 0)
            assert gradient[1, 2] == 0
            if metric is not delta_E_CIE2000:
                assert xp.isnan(gradient[1, 1])


def test_CIE2000_rotation_with_fixed_neutral(autodiff: Callable) -> None:
    """Differentiate the full hue of the chromatic operand at a neutral pair."""

    def rotation(lab: typing.Any) -> typing.Any:
        neutral = xp_as_array([50, 0, 0], dtype=lab.dtype, xp=array_namespace(lab))
        return intermediate_attributes_CIE2000(lab, neutral).R_T

    autodiff(rotation, [55.0, 10.0, -40.0])


def test_delta_E_jax_hessian(xp: ModuleType) -> None:
    """Retain differentiable partials and a symmetric Hessian at smooth Lab pairs."""
    if xp.__name__ != "jax.numpy":
        pytest.skip("Requires JAX.")
    jax = pytest.importorskip("jax")
    first = xp.asarray([50, 5, 10], dtype=xp.float64)
    second = xp.asarray([55, 3, 4], dtype=xp.float64)
    step = 1e-4
    for metric in (delta_E_CIE1994, delta_E_CIE2000, delta_E_CMC):

        def distance(a: typing.Any, metric: Callable = metric) -> typing.Any:
            return metric(a, second)

        gradient = jax.grad(distance)
        hessian = jax.hessian(distance)(first)
        expected = xp.stack(
            [
                (gradient(first + d) - gradient(first - d)) / (2 * step)
                for d in xp.eye(3, dtype=first.dtype) * step
            ],
            axis=1,
        )
        xp_assert_close(jax.jit(gradient)(first), gradient(first), atol=1e-10)
        xp_assert_close(hessian, hessian.T, atol=1e-10)
        xp_assert_close(hessian, expected, atol=1e-8)


def test_delta_E_torch_no_grad(xp: ModuleType, float_dtype: type) -> None:
    """Skip derivative evaluation during inference and preserve forward tangents."""

    if xp.__name__ != "torch":
        pytest.skip("Requires PyTorch gradient modes.")

    # CMC weights reach the evaluator directly, so a trainable weight keeps
    # requires_grad=True even when Lab inputs are copied inside no_grad.
    lightness = xp.tensor(
        2.0, dtype=getattr(xp, float_dtype.__name__), requires_grad=True
    )
    first, second = lightness.new_tensor([10, 7, 12]), lightness.new_tensor([0, 7, 12])
    expected = 10 / (2 * 0.511)
    forward_ad = xp.autograd.forward_ad

    with (
        xp.no_grad(),
        patch.object(
            delta_e,
            "_distance_values",
            wraps=delta_e._distance_values,  # noqa: SLF001
        ) as derivatives,
    ):
        xp_assert_close(delta_E_CMC(first, second, l=lightness), expected)
        assert not any(
            call.kwargs["differentiate"] for call in derivatives.call_args_list
        )

        with forward_ad.dual_level():
            dual = forward_ad.make_dual(lightness, xp.ones_like(lightness))
            value, tangent = forward_ad.unpack_dual(delta_E_CMC(first, second, l=dual))
            xp_assert_close(value, expected)
            xp_assert_close(tangent, -expected / 2)
            assert (
                sum(call.kwargs["differentiate"] for call in derivatives.call_args_list)
                == 1
            )


def test_delta_E_value_only_graph(xp: ModuleType, float_dtype: type) -> None:
    """Only the gradient calculation should record a reverse-mode graph."""
    if xp.__name__ != "torch":
        pytest.skip("Requires PyTorch reverse-mode gradients.")

    first = xp.tensor(
        [50, 20, -10], dtype=getattr(xp, float_dtype.__name__), requires_grad=True
    )
    second = first.new_tensor([53, 12, 4], requires_grad=True)
    forward = evaluation._forward  # noqa: SLF001

    def check_forward(*args: typing.Any, **kwargs: typing.Any) -> tuple:
        values = forward(*args, **kwargs)
        assert all(typing.cast("typing.Any", value).grad_fn is None for value in values)
        return values

    with patch.object(evaluation, "_forward", side_effect=check_forward) as call:
        value = delta_E_CIE2000(first, second)
    call.assert_called_once()
    for gradient in xp.autograd.grad(value, (first, second)):
        assert xp.all(xp.isfinite(gradient)) and xp.any(gradient != 0)


def test_delta_E_cuda_graph(xp: ModuleType, float_dtype: type) -> None:
    """Replay distances and both Lab gradients on ordinary and matching pairs."""
    if xp.__name__ != "torch" or xp.get_default_device().type != "cuda":
        pytest.skip("Requires PyTorch CUDA Graphs.")

    dtype = getattr(xp, float_dtype.__name__)
    first = xp.tensor([[50, 7, 12], [60, 2, 4]], dtype=dtype, requires_grad=True)
    second = xp.tensor([[45, 3, 5], [53, 12, 4]], dtype=dtype, requires_grad=True)

    def evaluate() -> tuple:
        outputs = []
        for metric in (delta_E_CIE1994, delta_E_CIE2000, delta_E_CMC):
            distance = metric(first, second)
            outputs.extend(
                (distance, *xp.autograd.grad(distance.sum(), (first, second)))
            )
        return tuple(outputs)

    # A cached device scalar from warmup could hide an illegal host copy.
    with caching_enable(False):
        stream = xp.cuda.Stream()
        stream.wait_stream(xp.cuda.current_stream())
        with xp.cuda.stream(stream):
            for _ in range(3):
                evaluate()
        xp.cuda.current_stream().wait_stream(stream)
        graph = xp.cuda.CUDAGraph()
        with xp.cuda.graph(graph):
            captured = evaluate()

        # The second replay crosses a hue boundary and contains an exact match.
        for batch in (
            second.detach().clone(),
            first.new_tensor([[55, -14, -24], [60, 2, 4]]),
        ):
            with xp.no_grad():
                second.copy_(batch)
            graph.replay()
            for actual, expected in zip(captured, evaluate(), strict=True):
                xp.testing.assert_close(
                    actual, expected, rtol=0, atol=0, equal_nan=True
                )


def test_delta_E_forward_fallbacks(xp: ModuleType, float_dtype: type) -> None:
    """Skip both fallbacks for ordinary pairs and retain them in a mixed batch."""
    if xp.__name__ == "torch" and not hasattr(
        getattr(xp, "compiler", None), "is_compiling"
    ):
        pytest.skip("This PyTorch version uses the transform-safe fallback.")
    first = np.array([[30, 7, 12], [50, 7, 12], [60, 2, 4]], dtype=float_dtype)
    second = np.array([[35, 3, 5], [55, -14, -24], [60, 2, 4]], dtype=float_dtype)
    expected = delta_E_CIE1994(first, second, additional_data=True)
    a, b = xp.asarray(first), xp.asarray(second)

    with (
        patch.object(
            delta_e,
            "_exact_hue_cross_sign",
            wraps=delta_e._exact_hue_cross_sign,  # noqa: SLF001
        ) as exact,
        patch.object(
            delta_e,
            "_cartesian_LCH",
            wraps=delta_e._cartesian_LCH,  # noqa: SLF001
        ) as cartesian,
    ):
        delta_E_CIE1994(a[:1], b[:1])
        exact.assert_not_called()
        cartesian.assert_not_called()
        actual = delta_E_CIE1994(a, b, additional_data=True)
        exact.assert_called_once()
        cartesian.assert_called_once()

    for value, reference in zip(actual.values, expected.values, strict=True):
        xp_assert_close(value, reference, rtol=8 * float(np.finfo(float_dtype).eps))


def test_delta_E_hue_product_bits(xp: ModuleType, float_dtype: type) -> None:
    """Compare exact products through zero, exponent limits and rounding ties."""
    info = np.finfo(float_dtype)
    tiny, largest = info.smallest_subnormal, info.max
    step = np.nextafter(float_dtype(1), float_dtype(2))
    # (1 + eps)**2 exceeds 1 + 2*eps even when their rounded values tie.
    operands = np.array(
        [
            [tiny, 0, 0, 1],
            [-tiny, 0, 0, 1],
            [tiny, tiny, largest, largest],
            [largest, largest, largest, -largest],
            [step, 1, 2 * step - 1, step],
        ],
        dtype=float_dtype,
    )

    def cross_sign(
        a: typing.Any, b: typing.Any, c: typing.Any, d: typing.Any
    ) -> typing.Any:
        return delta_e._exact_hue_cross_sign(array_namespace(a, b, c, d), a, b, c, d)  # noqa: SLF001

    sign = (
        pytest.importorskip("jax").jit(cross_sign)
        if xp.__name__.startswith("jax")
        else cross_sign
    )
    np.testing.assert_array_equal(
        as_ndarray(sign(*map(xp.asarray, operands.T))), [1, -1, 0, -1, 1]
    )


def test_delta_E_sparse_fallbacks(xp: ModuleType, float_dtype: type) -> None:
    """Preserve dense results for sparse chroma differences and rounded hue ties."""
    first = np.tile(np.array([50, 7, 12], dtype=float_dtype), (512, 1))
    second = np.tile(np.array([45, 3, 5], dtype=float_dtype), (512, 1))
    second[1] = first[1]
    second[-1] = np.nextafter(first[-1], second[-1])
    spacing = float_dtype(1) + np.finfo(float_dtype).eps
    first[250, 1:] = [spacing, 1]
    second[250, 1:] = [2 * spacing - 1, spacing]
    a, b = xp.asarray(first), xp.asarray(second)

    for function in (delta_E_CIE1994, delta_E_CIE2000, delta_E_CMC):
        with (
            patch.object(delta_e, "sparse_eager", return_value=False),
            patch.object(delta_e, "can_inspect_batch", return_value=False),
        ):
            dense = function(a, b)
        actual = function(a, b)
        np.testing.assert_array_equal(
            as_ndarray(actual), as_ndarray(dense), strict=True
        )


def test_delta_E_cpu_blocks(xp: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve broadcast order and exceptional pairs across block boundaries."""

    if xp.__name__ == "torch" and xp.empty(()).device.type == "cpu":
        monkeypatch.setattr(xp, "get_num_threads", lambda: 1)
    elif xp.__name__ != "numpy":
        pytest.skip("Requires eager NumPy or PyTorch CPU execution.")

    first = np.array([[30, 7, 12], [50, 0, 0], [60, 1, -3]], dtype=float)
    second = np.array(
        [[30, 7, 12], [50, 0, 0], [55, -14, -24], [60, 1, -3], [40, 4, 9]],
        dtype=float,
    )[::-1]
    second[1, 1] = np.nextafter(second[1, 1], np.inf)
    if xp.__name__ == "torch":
        second = second.copy()  # PyTorch does not accept negative NumPy strides.
    first, second = xp.asarray(first)[:, None, :], xp.asarray(second)[None, :, :]

    for function in (
        partial(delta_E_CIE1994, additional_data=True),
        partial(delta_E_CIE2000, additional_data=True),
        partial(delta_E_CMC, additional_data=True, l=1.3, c=0.7),
        intermediate_attributes_CIE2000,
    ):
        expected = function(first, second).values
        with monkeypatch.context() as context:
            context.setattr(evaluation, "_CPU_BLOCK_SIZE", 4)
            actual = function(first, second).values
            for value, reference in zip(actual, expected, strict=True):
                reference_array = as_ndarray(reference)
                np.testing.assert_allclose(
                    as_ndarray(value),
                    reference_array,
                    rtol=8 * float(np.finfo(reference_array.dtype).eps),
                    atol=0,
                    strict=True,
                )


class TestDelta_E_CIE1976:
    """
    Define :func:`colour.difference.delta_e.delta_E_CIE1976` definition unit
    tests methods.

    Notes
    -----
    -   :func:`colour.difference.delta_e.delta_E_CIE1976` definition is a
        wrapper around :func:`colour.algebra.geometry.euclidean_distance`
        definition, thus unit tests are not entirely implemented.
    """

    def test_delta_E_CIE1976(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_CIE1976` definition."""

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)

        additional_data = delta_E_CIE1976(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp_reshape(xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1)), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1)), (2, 3, 3), xp=xp)

        xp_assert_close(
            delta_E_CIE1976(Lab_1, Lab_2),
            as_ndarray(euclidean_distance(Lab_1, Lab_2)),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        tmp = delta_E_CIE1976(Lab_1, Lab_2, additional_data=True)
        xp_assert_close(
            xp.stack([*tmp.values]),
            xp.stack(
                [
                    xp.full((2, 3), float(as_ndarray(val)))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_CIE1976(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1976` definition
        n-dimensional arrays support.
        """

    def test_domain_range_scale_delta_E_CIE1976(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1976` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CIE1976(Lab_1 * factor, Lab_2 * factor),
                    as_ndarray(euclidean_distance(Lab_1, Lab_2)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_CIE1976(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1976` definition nan
        support.
        """

    def test_delta_E_CIE1976_gradients(
        self, xp: ModuleType, autodiff: Callable
    ) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_CIE1976,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)


class TestDelta_E_CIE1994:
    """
    Define :func:`colour.difference.delta_e.delta_E_CIE1994` definition unit
    tests methods.
    """

    def test_delta_E_CIE1994(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_CIE1994` definition."""

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            1.671119130541200,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
            ),
            83.779225500887094,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
            ),
            10.053931954553839,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing textiles boolean
        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
                textiles=True,
            ),
            88.335553057506502,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
                textiles=True,
            ),
            10.612657890048272,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE1994(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 8.32281957, -73.58297716], xp=xp),
                textiles=True,
            ),
            60.368687261063329,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        # The tiny hue diagnostic subtracts nearly equal squared differences.
        components = as_ndarray(
            xp.stack(
                list(
                    delta_E_CIE1994(
                        xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                        xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
                        additional_data=True,
                    ).values
                )
            )
        )
        xp_assert_close(
            components[:3],
            [1.6711191305411999, -1.6672370199999946, -0.11383155366801864],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        hue_tolerance = 0.002 if components.dtype.itemsize == 4 else 0
        xp_assert_close(
            components[3],
            0.0014983296827213444,
            atol=max(TOLERANCE_ABSOLUTE_TESTS, hue_tolerance),
        )

        first = xp_as_array([50.0, 0.0, 0.0], xp=xp)
        second = xp_as_array([50.0, 2.0, 3.0], xp=xp)
        for a, b in ((first, second), (second, first)):
            hue = delta_E_CIE1994(a, b, additional_data=True).dH
            assert hue is not None
            xp_assert_close(hue, 0, rtol=0, atol=0)

    def test_n_dimensional_delta_E_CIE1994(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1994` definition
        n-dimensional arrays support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = as_ndarray(delta_E_CIE1994(Lab_1, Lab_2))
        additional_data = delta_E_CIE1994(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_CIE1994(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp.stack(list(delta_E_CIE1994(Lab_1, Lab_2, additional_data=True).values)),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_CIE1994(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp.stack(list(delta_E_CIE1994(Lab_1, Lab_2, additional_data=True).values)),
            xp.stack(
                [
                    xp.full((2, 3), float(as_ndarray(val)))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_CIE1994(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1994` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CIE1994(Lab_1, Lab_2)
        additional_data = delta_E_CIE1994(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CIE1994(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_CIE1994(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_CIE1994(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE1994` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_CIE1994(cases, cases)
        delta_E_CIE1994(cases, cases, additional_data=True)

    def test_delta_E_CIE1994_unsigned_hue_gradient(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Distinguish a one-step angular change from the unsigned hue kink."""
        a = float_dtype(-8)
        neighbour = np.nextafter(a, float_dtype(0))
        value, (first, second), _ = autodiff(
            lambda x, y: delta_E_CIE1994(x, y, additional_data=True).dH,
            np.array([50, a, 24], dtype=float_dtype),
            np.array([50, neighbour, 24], dtype=float_dtype),
            check=False,
        )
        assert float(as_ndarray(value)) > 0
        xp_assert_close(first[1], -0.68771413, rtol=2e-6, atol=0)
        xp_assert_close(second[1], 0.68771413, rtol=2e-6, atol=0)

    def test_delta_E_CIE1994_transverse_gradient(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Test the b* slopes at nearly neutral colours."""
        a = np.float32(1e-20)
        b = 2 * a
        neighbour = np.nextafter(a, np.float32(np.inf))
        _, (first, second), _ = autodiff(
            delta_E_CIE1994,
            np.array([50, a, b], dtype=float_dtype),
            np.array([50, neighbour, b], dtype=float_dtype),
            check=False,
        )
        # Independent high-precision slopes at the represented coordinates.
        xp_assert_close(first[2], 5.366562997369788e-22, rtol=5e-5, atol=0)
        xp_assert_close(second[2], -5.366563062395915e-22, rtol=5e-5, atol=0)

    def test_delta_E_CIE1994_gradients(
        self, xp: ModuleType, autodiff: Callable, float_dtype: type
    ) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_CIE1994,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert gradient_1.dtype == getattr(xp, np.dtype(float_dtype).name)
        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)

        for additional_data in (False, True):

            def neutral_distance(
                first: typing.Any,
                second: typing.Any,
                additional_data: bool = additional_data,
            ) -> typing.Any:
                if additional_data:
                    return delta_E_CIE1994(first, second, additional_data=True).dE
                return delta_E_CIE1994(first, second)

            with caching_enable(False):
                _value, gradients, inputs = autodiff(
                    neutral_distance,
                    [[50.0, 0.0, 0.0], [48.0, -0.1, 12.0]],
                    [[60.0, 0.0, 0.0], [50.6, -0.11, 14.8]],
                )
                for gradient in gradients:
                    xp_assert_close(
                        gradient[0, 1:],
                        [0.0, 0.0],
                        atol=TOLERANCE_ABSOLUTE_TESTS,
                    )
                if xp.__name__.startswith("jax"):
                    jax = pytest.importorskip("jax")
                    forward = jax.jacfwd(neutral_distance, argnums=(0, 1))(*inputs)
                    reverse = jax.jacrev(neutral_distance, argnums=(0, 1))(*inputs)
                    for actual, expected in zip(forward, reverse, strict=True):
                        xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)

        with caching_enable(False):
            _value, gradients, inputs = autodiff(
                delta_E_CIE1994, [50.0, 10.0, 20.0], [60.0, 10.0, 20.0]
            )
            if xp.__name__.startswith("jax"):
                jax = pytest.importorskip("jax")
                forward = jax.jacfwd(delta_E_CIE1994, argnums=(0, 1))(*inputs)
                reverse = jax.jacrev(delta_E_CIE1994, argnums=(0, 1))(*inputs)
                for actual, expected, gradient in zip(
                    forward, reverse, gradients, strict=True
                ):
                    xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
                    xp_assert_close(actual, gradient, atol=TOLERANCE_ABSOLUTE_TESTS)

        # Only matching rows use the zero first-order gradient convention.
        for additional_data in (False, True):
            for squared in (False, True):

                def match_distance(
                    a: typing.Any,
                    b: typing.Any,
                    additional_data: bool = additional_data,
                    squared: bool = squared,
                ) -> typing.Any:
                    if additional_data:
                        value = delta_E_CIE1994(a, b, additional_data=True).dE
                    else:
                        value = delta_E_CIE1994(a, b)
                    assert value is not None
                    return value**2 if squared else value

                first = [
                    [55.0, 12.0, -24.0],
                    [50.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [100.0, 0.0, 0.0],
                    [50.0, 1e-20, 2e-20],
                    [50.0, 1e-40, 2e-40],
                    [50.0, 1e-310, 2e-310],
                    [np.inf, 0.0, 0.0],
                    [48.0, -0.1, 12.0],
                ]
                second = [*first[:-1], [50.6, -0.11, 14.8]]
                value, gradients, inputs = autodiff(
                    match_distance, first, second, check=False
                )
                assert xp.all(value[:-2] == 0)
                assert xp.isnan(value[-2])
                for gradient, variable in zip(gradients, inputs, strict=True):
                    assert gradient.dtype == variable.dtype
                    assert gradient.device == variable.device
                    assert xp.all(gradient[:-2] == 0)
                    assert xp.all(xp.isnan(gradient[-2]))
                    assert xp.all(xp.isfinite(gradient[-1]))
                    assert xp.any(gradient[-1] != 0)

        def squared_distance(a: typing.Any, b: typing.Any) -> typing.Any:
            return delta_E_CIE1994(a, b) ** 2

        autodiff(
            squared_distance,
            [[50.0, 1e-3, -2e-3], [55.0, 12.0, -24.0]],
            [[51.0, 1.0, 1.0], [56.0, 13.0, -23.0]],
        )

        # A single neutral colour has no selected symmetric-gradient convention.
        for component in ("dE", "dH"):

            def component_value(
                a: typing.Any, b: typing.Any, component: str = component
            ) -> typing.Any:
                return getattr(delta_E_CIE1994(a, b, additional_data=True), component)

            value, gradients, _inputs = autodiff(
                component_value,
                [[50.0, 0.0, 0.0], [51.0, 1.0, 1.0]],
                [[51.0, 1.0, 1.0], [50.0, 0.0, 0.0]],
                check=False,
            )
            assert xp.all(xp.isfinite(value))
            if component == "dH":
                xp_assert_close(value, [0.0, 0.0], rtol=0, atol=0)
            assert not xp.all(xp.isfinite(gradients[0][0, 1:]))
            assert not xp.all(xp.isfinite(gradients[1][1, 1:]))

        def hue(a: typing.Any, b: typing.Any) -> typing.Any:
            return delta_E_CIE1994(a, b, additional_data=True).dH

        value, gradients, _inputs = autodiff(
            hue, [50.0, 11.0, 20.0], [60.0, 22.0, 40.0], check=False
        )
        xp_assert_close(value, 0.0)
        for gradient in gradients:
            assert gradient[0] == 0
            assert xp.all(xp.isnan(gradient[1:]))

    def test_delta_E_CIE1994_large_chroma(
        self, xp: ModuleType, float_dtype: type
    ) -> None:
        """Keep the weighted hue finite when its unweighted square overflows."""
        scale = 1e30 if float_dtype is np.float32 else 1e250
        first = xp_as_array([30, scale, -2 * scale], dtype=float_dtype, xp=xp)
        second = xp_as_array([80, -3 * scale, 1.5 * scale], dtype=float_dtype, xp=xp)
        result = delta_E_CIE1994(first, second, additional_data=True)
        assert result.dH is not None and result.dE is not None
        xp_assert_close(result.dH, 154.91933384829668, rtol=2e-6)
        xp_assert_close(result.dE, 163.16695986051667, rtol=2e-6)

    def test_float32_delta_E_CIE1994(self, float64_bindings: Callable) -> None:
        """
        Test that :func:`colour.difference.delta_e.delta_E_CIE1994`
        definition computes no float64 intermediates in float32 sessions.
        """

        assert (
            float64_bindings(delta_E_CIE1994, [60.25, 2.68, 7.92], [59.17, 2.82, 6.73])
            == 0
        )


class TestIntermediateAttributes_CIE2000:
    """
    Define :func:`colour.difference.delta_e.intermediate_attributes_CIE2000`
    definition unit tests methods.
    """

    def test_intermediate_attributes_CIE2000(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.intermediate_attributes_CIE2000`
        definition.
        """

        xp_assert_close(
            intermediate_attributes_CIE2000(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            xp_as_array(
                [
                    1.00010211,
                    19.07826821,
                    4.72266955,
                    1.66723702,
                    2.16616092,
                    0.01050306,
                    -0.00000000,
                ],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )


class TestDelta_E_CIE2000:
    """
    Define :func:`colour.difference.delta_e.delta_E_CIE2000` definition unit
    tests methods.
    """

    def test_delta_E_CIE2000(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition."""

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            1.670930327213592,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
            ),
            94.03564903,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
            ),
            14.87906419,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing textiles boolean
        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([50.00000000, 426.67945353, 72.39590835], xp=xp),
                textiles=True,
            ),
            95.79205352,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([50.00000000, 74.05216981, 276.45318193], xp=xp),
                textiles=True,
            ),
            23.55420943,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CIE2000(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([50.00000000, 8.32281957, -73.58297716], xp=xp),
                textiles=True,
            ),
            70.63213819,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        xp_assert_close(
            xp.stack(
                list(
                    delta_E_CIE2000(
                        xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                        xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
                        additional_data=True,
                    ).values
                )
            ),
            [
                1.6709303272135918,
                1.6670667983081124,
                0.11354075196350125,
                0.0022239659222892624,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        for perturb_first in (False, True):
            first = xp_as_array([50.0, 0.0, 10.0], xp=xp)
            second = xp_as_array([55.0, 0.0, -20.0], xp=xp)
            steps = xp_as_array([1e-2, 1e-3, 1e-4], xp=xp)
            direction = xp_as_array([0.0, 1.0, 0.0], xp=xp)
            offsets = steps[:, None] * direction

            if perturb_first:
                lower = delta_E_CIE2000(first - offsets, second)
                upper = delta_E_CIE2000(first + offsets, second)
                upper_limit = 23.136136834010145
            else:
                lower = delta_E_CIE2000(first, second - offsets)
                upper = delta_E_CIE2000(first, second + offsets)
                upper_limit = 23.136127557147917

            # Independent 80-decimal limits: mean hue 180 below, 360 or 0 above.
            lower_limit = 24.43691076157017
            xp_assert_close(lower[-1], lower_limit, atol=5e-5, rtol=0)
            xp_assert_close(upper[-1], upper_limit, atol=5e-5, rtol=0)
            xp_assert_close(
                delta_E_CIE2000(first, second), lower_limit, atol=5e-5, rtol=0
            )
            jumps = lower - upper
            xp_assert_close(jumps / jumps[-1], xp.ones_like(jumps), rtol=0.005)
            assert bool(xp.all(jumps > 1))

    def test_delta_E_CIE2000_neutral_limit(self, xp: ModuleType) -> None:  # noqa: ARG002
        """Measure the neutral-limit slope in NumPy float64 on every backend."""
        neutral = np.array([50.0, 0.0, 0.0])
        blue = np.array([51.0, 0.0, -40.0])
        direction = np.array([0.0, -0.5, -np.sqrt(3) / 2])
        steps = np.array([1e-4, 1e-8, 1e-12])
        original_dtype = DTYPE_FLOAT_DEFAULT
        set_default_float_dtype(np.float64)
        try:
            baseline = delta_E_CIE2000(neutral, blue) ** 2
            changes = np.array(
                [
                    delta_E_CIE2000(neutral + step * direction, blue) ** 2 - baseline
                    for step in steps
                ]
            )
        finally:
            set_default_float_dtype(original_dtype)
        slopes = changes / steps
        assert np.all(np.diff(np.abs(slopes)) > 0)
        # Changes scale as sqrt(step), giving slopes proportional to 1/sqrt(step).
        # Independent 80-decimal evaluation of this pair/direction gives the
        # limiting coefficient of sqrt(step), not a finite ordinary derivative.
        expected_sqrt_coefficient = -22.02204005385642
        np.testing.assert_allclose(
            changes / np.sqrt(steps),
            expected_sqrt_coefficient,
            rtol=0.02,
        )

    def test_delta_E_CIE2000_factors(self, xp: ModuleType, float_dtype: type) -> None:
        """Weight all components, including the chroma-hue rotation term."""

        first = xp_as_array([50, 2.6772, -79.7751], dtype=float_dtype, xp=xp)
        second = xp_as_array([53, 0, -82.7485], dtype=float_dtype, xp=xp)
        terms = intermediate_attributes_CIE2000(first, second)
        S_L, S_C, S_H, dL, dC, dH, R_T = terms.values
        L, C, H = dL / S_L / 1.5, dC / S_C / 2, dH / S_H / 0.75
        expected = xp.sqrt(L**2 + C**2 + H**2 + R_T * C * H)
        result = delta_E_CIE2000(
            first, second, k_L=1.5, k_C=2, k_H=0.75, additional_data=True
        )
        for actual, target in zip(result.values, (expected, L, C, H), strict=True):
            assert actual.dtype == first.dtype
            xp_assert_close(actual, target, rtol=2e-6)

        factors = {"k_L": 1.5, "k_C": 2, "k_H": 0.75}
        xp_assert_close(
            delta_E(first, second, method="CIE 2000", **factors), expected, rtol=2e-6
        )
        xp_assert_close(
            delta_E(first, second, method="cie2000", delta_E_CIE2000=factors),
            expected,
            rtol=2e-6,
        )

    def test_delta_E_CIE2000_presets(self) -> None:
        """Require complete factors and keep the textile preset exclusive."""

        a = np.array([45.0, 8.0, 3.0])
        b = np.array([47.0, 9.0, 5.0])
        textiles = delta_E_CIE2000(a, b, textiles=True)
        xp_assert_close(delta_E_CIE2000(a, b, k_L=2, k_C=1, k_H=1), textiles)
        xp_assert_close(delta_E(a, b, k_L=2, k_C=1, k_H=1), textiles)
        xp_assert_close(delta_E_CIE2000(a, b, False), delta_E_CIE2000(a, b))
        for preset in (False, True):
            with pytest.raises(ValueError, match="textiles"):
                delta_E_CIE2000(a, b, preset, k_L=1, k_C=1, k_H=1)
            with pytest.raises(ValueError, match="textiles"):
                delta_E(a, b, textiles=preset, k_L=2, k_C=1, k_H=1)
        with pytest.raises(ValueError, match="all three"):
            delta_E(a, b, k_L=2, k_C=1)
        with pytest.raises(ValueError, match="all three"):
            delta_E_CIE2000(a, b, k_H=2)
        for invalid in (0, -1, np.inf, np.nan):
            with pytest.raises(ValueError, match="k_H"):
                delta_E_CIE2000(a, b, k_L=1, k_C=1, k_H=invalid)

        with pytest.warns(
            ColourUsageWarning,
            match=(
                'delta_E_CIE2000.*"kL", "kC", "kH".*'
                '"textiles", "additional_data", "k_L", "k_C", "k_H" by keyword'
            ),
        ):
            result = delta_E(a, b, kL=2, kC=3, kH=4)
        xp_assert_close(result, delta_E_CIE2000(a, b))

    def test_delta_E_CIE2000_factor_gradients(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Check both Lab gradients with unequal factors and near neutral."""

        autodiff(
            partial(delta_E_CIE2000, k_L=1.5, k_C=2, k_H=0.75),
            [52.0, 4.0, -31.0],
            [56.0, -2.0, -27.0],
        )

        # Near neutral, G rounds to 0.5 and both scales round to one.
        # Equal factors halve the distance and slopes. For a purely
        # radial displacement only k_C matters, even when k_H differs.
        step = 1e-20 if float_dtype is np.float32 else 1e-100
        for a, b, k_H in (
            ([50.0, step, 2 * step], [50.0, 2 * step, 2 * step], 2),
            ([50.0, -3 * step, 0.0], [50.0, -2 * step, 0.0], 3),
        ):
            value, (first, second), _ = autodiff(
                partial(delta_E_CIE2000, k_L=1, k_C=2, k_H=k_H), a, b, check=False
            )
            xp_assert_close(value, 0.75 * step, rtol=2e-6, atol=0)
            xp_assert_close(first[1], -0.75, rtol=2e-6)
            xp_assert_close(second[1], 0.75, rtol=2e-6)

    def test_n_dimensional_delta_E_CIE2000(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition
        n-dimensional arrays support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CIE2000(Lab_1, Lab_2)
        additional_data = delta_E_CIE2000(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_CIE2000(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_CIE2000(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_CIE2000(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_CIE2000(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_CIE2000(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CIE2000(Lab_1, Lab_2)
        additional_data = delta_E_CIE2000(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CIE2000(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_CIE2000(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_CIE2000(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_CIE2000(cases, cases)
        delta_E_CIE2000(cases, cases, additional_data=True)

    def test_delta_E_CIE2000_Sharma2004(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CIE2000` definition
        using Sharma (2004) dataset.

        References
        ----------
        :cite:`Sharma2005b`
        """

        Lab_1 = xp_as_array(
            [
                [50.0000, 2.6772, -79.7751],
                [50.0000, 3.1571, -77.2803],
                [50.0000, 2.8361, -74.0200],
                [50.0000, -1.3802, -84.2814],
                [50.0000, -1.1848, -84.8006],
                [50.0000, -0.9009, -85.5211],
                [50.0000, 0.0000, 0.0000],
                [50.0000, -1.0000, 2.0000],
                [50.0000, 2.4900, -0.0010],
                [50.0000, 2.4900, -0.0010],
                [50.0000, 2.4900, -0.0010],
                [50.0000, 2.4900, -0.0010],
                [50.0000, -0.0010, 2.4900],
                [50.0000, -0.0010, 2.4900],
                [50.0000, -0.0010, 2.4900],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [50.0000, 2.5000, 0.0000],
                [60.2574, -34.0099, 36.2677],
                [63.0109, -31.0961, -5.8663],
                [61.2901, 3.7196, -5.3901],
                [35.0831, -44.1164, 3.7933],
                [22.7233, 20.0904, -46.6940],
                [36.4612, 47.8580, 18.3852],
                [90.8027, -2.0831, 1.4410],
                [90.9257, -0.5406, -0.9208],
                [6.7747, -0.2908, -2.4247],
                [2.0776, 0.0795, -1.1350],
            ],
            xp=xp,
        )

        Lab_2 = xp_as_array(
            [
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, 0.0000, -82.7485],
                [50.0000, -1.0000, 2.0000],
                [50.0000, 0.0000, 0.0000],
                [50.0000, -2.4900, 0.0009],
                [50.0000, -2.4900, 0.0010],
                [50.0000, -2.4900, 0.0011],
                [50.0000, -2.4900, 0.0012],
                [50.0000, 0.0009, -2.4900],
                [50.0000, 0.0010, -2.4900],
                [50.0000, 0.0011, -2.4900],
                [50.0000, 0.0000, -2.5000],
                [73.0000, 25.0000, -18.0000],
                [61.0000, -5.0000, 29.0000],
                [56.0000, -27.0000, -3.0000],
                [58.0000, 24.0000, 15.0000],
                [50.0000, 3.1736, 0.5854],
                [50.0000, 3.2972, 0.0000],
                [50.0000, 1.8634, 0.5757],
                [50.0000, 3.2592, 0.3350],
                [60.4626, -34.1751, 39.4387],
                [62.8187, -29.7946, -4.0864],
                [61.4292, 2.2480, -4.9620],
                [35.0232, -40.0716, 1.5901],
                [23.0331, 14.9730, -42.5619],
                [36.2715, 50.5065, 21.2231],
                [91.1528, -1.6435, 0.0447],
                [88.6381, -0.8985, -0.7239],
                [5.8714, -0.0985, -2.2286],
                [0.9033, -0.0636, -0.5514],
            ],
            xp=xp,
        )

        d_E = np.array(
            [
                2.0425,
                2.8615,
                3.4412,
                1.0000,
                1.0000,
                1.0000,
                2.3669,
                2.3669,
                7.1792,
                7.1792,
                7.2195,
                7.2195,
                4.8045,
                4.8045,
                4.7461,
                4.3065,
                27.1492,
                22.8977,
                31.9030,
                19.4535,
                1.0000,
                1.0000,
                1.0000,
                1.0000,
                1.2644,
                1.2630,
                1.8731,
                1.8645,
                2.0373,
                1.4146,
                1.4441,
                1.5381,
                0.6377,
                0.9082,
            ]
        )

        xp_assert_close(
            delta_E_CIE2000(Lab_1, Lab_2),
            d_E,
            atol=max(TOLERANCE_ABSOLUTE_TESTS, 0.0001),
        )

    def test_delta_E_CIE2000_lightness_weight_gradient(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Check both lightness slopes when their mean rounds to 50."""

        def weight(first: typing.Any, second: typing.Any) -> typing.Any:
            return intermediate_attributes_CIE2000(first, second).S_L

        for target in (0, 100):
            neighbour = np.nextafter(float_dtype(50), float_dtype(target))
            value, gradients, _ = autodiff(
                weight, [50, 10, 20], [neighbour, 10, 20], check=False
            )
            # x is the exact offset of the mean. Differentiate S_L with
            # respect to either L*, which contributes a factor of one half.
            x = (float(neighbour) - 50) / 2
            slope = 0.0075 * x * (40 + x**2) / (20 + x**2) ** 1.5
            xp_assert_close(value, 1, atol=0)
            for gradient in gradients:
                xp_assert_close(gradient, [slope, 0, 0], rtol=2e-6, atol=0)

    def test_delta_E_CIE2000_subnormal_hue_gradient(
        self, xp: ModuleType, autodiff: Callable, float_dtype: type
    ) -> None:
        """Retain the Cartesian tangent of signed hue at a chromatic match."""

        def hue(x: typing.Any, y: typing.Any) -> typing.Any:
            return delta_E_CIE2000(x, y, additional_data=True).dH

        s = float_dtype(1e-40 if float_dtype is np.float32 else 1e-310)
        lab = np.array([50, s, 2 * s], dtype=float_dtype)
        value, (first, second), inputs = autodiff(hue, lab, lab, check=False)
        xp_assert_close(value, 0, atol=0)
        # Adjusted unit direction (0.6, 0.8), with a* stretched by 1.5.
        xp_assert_close(first, [0, 1.2, -0.6], rtol=2e-6, atol=0)
        xp_assert_close(second, [0, -1.2, 0.6], rtol=2e-6, atol=0)

        transforms = xp.func if xp.__name__ == "torch" else pytest.importorskip("jax")
        batched = transforms.vmap(transforms.grad(hue, argnums=(0, 1)))
        for result, expected in zip(
            batched(inputs[0][None], inputs[1][None]), (first, second), strict=True
        ):
            xp_assert_close(result[0], expected, rtol=2e-6, atol=0)

    def test_delta_E_CIE2000_transverse_gradient(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Test the b* slopes at nearly neutral colours."""
        a = np.float32(1e-20)
        b = 2 * a
        neighbour = np.nextafter(a, np.float32(np.inf))
        _, (first, second), _ = autodiff(
            delta_E_CIE2000,
            np.array([50, a, b], dtype=float_dtype),
            np.array([50, neighbour, b], dtype=float_dtype),
            check=False,
        )
        # Independent high-precision slopes at the represented coordinates.
        xp_assert_close(first[2], 8.498973182979793e-22, rtol=5e-5, atol=0)
        xp_assert_close(second[2], -8.498973136261096e-22, rtol=5e-5, atol=0)

        # Both colours are near neutral, but their chromas differ by 22
        # orders of magnitude. The hue weight is sensitive to the first hue.
        _, (first, _second), _ = autodiff(
            delta_E_CIE2000,
            np.array([50, 1e-30, 2e-30], dtype=float_dtype),
            np.array([51, 3e-8, 4e-8], dtype=float_dtype),
            check=False,
        )
        xp_assert_close(first[2], -4.0033333e-8, rtol=1e-5, atol=0)

    def test_delta_E_CIE2000_gradients(
        self, xp: ModuleType, autodiff: Callable, float_dtype: type
    ) -> None:
        """Test gradient propagation to both colour inputs."""

        # Deep-copying intermediate tensors used to detach the graph.
        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_CIE2000,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)

        # These float32 inputs differ by only a few representable steps.
        # The reference differentiates the formula at the quantised inputs.
        if float_dtype is np.float32:
            _, near_gradients, _ = autodiff(
                delta_E_CIE2000,
                [55.0, 12.0, -24.0],
                [55.00001, 12.00002, -24.00003],
                check=False,
            )
            xp_assert_close(
                near_gradients[0][1], -0.12410696814459222, rtol=5e-5, atol=0
            )

            def rotation(a: typing.Any, b: typing.Any) -> typing.Any:
                return intermediate_attributes_CIE2000(a, b).R_T

            _, rotation_gradients, _ = autodiff(
                rotation,
                [50.0, 1e-30, 2e-30],
                [51.0, 3e-8, 4e-8],
                check=False,
            )
            xp_assert_close(
                rotation_gradients[0][1], 1.2671950986917224e-36, rtol=5e-5, atol=0
            )

        for additional_data in (False, True):

            def neutral_distance(
                first: typing.Any,
                second: typing.Any,
                additional_data: bool = additional_data,
            ) -> typing.Any:
                if additional_data:
                    return delta_E_CIE2000(first, second, additional_data=True).dE
                return delta_E_CIE2000(first, second)

            with caching_enable(False):
                _value, gradients, inputs = autodiff(
                    neutral_distance,
                    [[50.0, 0.0, 0.0], [48.0, -0.1, 12.0]],
                    [[60.0, 0.0, 0.0], [50.6, -0.11, 14.8]],
                )
                for gradient in gradients:
                    xp_assert_close(
                        gradient[0, 1:],
                        [0.0, 0.0],
                        atol=TOLERANCE_ABSOLUTE_TESTS,
                    )
                if xp.__name__.startswith("jax"):
                    jax = pytest.importorskip("jax")
                    forward = jax.jacfwd(neutral_distance, argnums=(0, 1))(*inputs)
                    reverse = jax.jacrev(neutral_distance, argnums=(0, 1))(*inputs)
                    for actual, expected in zip(forward, reverse, strict=True):
                        xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)

        # Only matching rows use the zero first-order gradient convention.
        for additional_data in (False, True):
            for squared in (False, True):

                def match_distance(
                    a: typing.Any,
                    b: typing.Any,
                    additional_data: bool = additional_data,
                    squared: bool = squared,
                ) -> typing.Any:
                    if additional_data:
                        value = delta_E_CIE2000(a, b, additional_data=True).dE
                    else:
                        value = delta_E_CIE2000(a, b)
                    assert value is not None
                    return value**2 if squared else value

                first = [
                    [55.0, 12.0, -24.0],
                    [50.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [100.0, 0.0, 0.0],
                    [50.0, 1e-20, 2e-20],
                    [50.0, 1e-40, 2e-40],
                    [50.0, 1e-310, 2e-310],
                    [np.inf, 0.0, 0.0],
                    [48.0, -0.1, 12.0],
                ]
                second = [*first[:-1], [50.6, -0.11, 14.8]]
                value, gradients, inputs = autodiff(
                    match_distance, first, second, check=False
                )
                assert xp.all(value[:-2] == 0)
                assert xp.isnan(value[-2])
                for gradient, variable in zip(gradients, inputs, strict=True):
                    assert gradient.dtype == variable.dtype
                    assert gradient.device == variable.device
                    assert xp.all(gradient[:-2] == 0)
                    assert xp.all(xp.isnan(gradient[-2]))
                    assert xp.all(xp.isfinite(gradient[-1]))
                    assert xp.any(gradient[-1] != 0)

        def squared_distance(a: typing.Any, b: typing.Any) -> typing.Any:
            return delta_E_CIE2000(a, b) ** 2

        autodiff(
            squared_distance,
            [[50.0, 1e-3, -2e-3], [55.0, 12.0, -24.0]],
            [[51.0, 1.0, 1.0], [56.0, 13.0, -23.0]],
        )

        # The fixture skips float64 on MPS; assert precision and device explicitly.
        scale = 1e-13 if float_dtype is np.float32 else 1e-90
        first = xp_as_array([50.0, scale, 2 * scale], dtype=float_dtype, xp=xp)
        second = xp_as_array([51.0, 3 * scale, 4 * scale], dtype=float_dtype, xp=xp)
        assert first.dtype == getattr(xp, np.dtype(float_dtype).name)
        assert second.dtype == first.dtype
        assert xp.all(first[1:] != 0)
        assert first.device == xp_as_array([0.0], xp=xp).device
        value, gradients, inputs = autodiff(delta_E_CIE2000, first, second, check=False)
        assert value.dtype == first.dtype
        assert value.device == first.device
        weights = xp_as_array([2.25, 1.0], dtype=float_dtype, xp=xp)
        expected = 2 * weights / value
        xp_assert_close(gradients[0][1:] / scale, -expected, rtol=1e-5, atol=0)
        xp_assert_close(gradients[1][1:] / scale, expected, rtol=1e-5, atol=0)
        for gradient, variable in zip(gradients, inputs, strict=True):
            assert gradient.dtype == variable.dtype
            assert gradient.device == variable.device
            assert xp.all(xp.isfinite(gradient))

        # Compare rescaled chromatic derivatives with the near-neutral metric.
        # Equal-lightness pairs also require a representable nonzero distance.
        scales = (
            (1e-13, 1e-20, 1e-30)
            if float_dtype is np.float32
            else (1e-90, 1e-160, 1e-250)
        )
        for scale in scales:
            for lightness in (50.0, 51.0):
                first = xp_as_array([50.0, scale, 2 * scale], dtype=float_dtype, xp=xp)
                second = xp_as_array(
                    [lightness, 3 * scale, 4 * scale], dtype=float_dtype, xp=xp
                )
                for additional_data in (False, True):

                    def small_chroma_distance(
                        a: typing.Any,
                        b: typing.Any,
                        additional_data: bool = additional_data,
                    ) -> typing.Any:
                        if additional_data:
                            return delta_E_CIE2000(a, b, additional_data=True).dE
                        return delta_E_CIE2000(a, b)

                    value, gradients, inputs = autodiff(
                        small_chroma_distance, first, second, check=False
                    )
                    # At these scales G rounds to 0.5 and chromatic weights
                    # round to 1; the leading metric is diag(2.25, 1).
                    expected_distance = (
                        np.sqrt(13) * scale
                        if lightness == 50
                        else 1 / (1 + 0.015 * 0.5**2 / np.sqrt(20 + 0.5**2))
                    )
                    assert value > 0
                    assert value.dtype == first.dtype
                    assert value.device == first.device
                    xp_assert_close(value, expected_distance, rtol=2e-6, atol=0)
                    expected = (2 * scale / value) * weights
                    for index, (gradient, variable) in enumerate(
                        zip(gradients, inputs, strict=True)
                    ):
                        assert gradient.dtype == variable.dtype
                        assert gradient.device == variable.device
                        assert xp.all(xp.isfinite(gradient))
                        xp_assert_close(
                            gradient[1:],
                            (-expected if index == 0 else expected),
                            rtol=1e-5,
                            atol=0,
                        )

        # Small-chroma, matching and ordinary rows share the same masked graph.
        mixed_scale = 1e-20 if float_dtype is np.float32 else 1e-160
        mixed_first = xp_as_array(
            [
                [50.0, mixed_scale, 2 * mixed_scale],
                [50.0, mixed_scale, 2 * mixed_scale],
                [48.0, -0.1, 12.0],
            ],
            dtype=float_dtype,
            xp=xp,
        )
        mixed_second = xp_as_array(
            [
                [51.0, 3 * mixed_scale, 4 * mixed_scale],
                [50.0, mixed_scale, 2 * mixed_scale],
                [50.6, -0.11, 14.8],
            ],
            dtype=float_dtype,
            xp=xp,
        )
        mixed_value, mixed_gradients, _inputs = autodiff(
            delta_E_CIE2000, mixed_first, mixed_second, check=False
        )
        for index, gradient in enumerate(mixed_gradients):
            assert xp.all(xp.isfinite(gradient[0]))
            assert xp.all(xp.isfinite(gradient[2]))
            expected = (2 * mixed_scale / mixed_value[0]) * weights
            xp_assert_close(
                gradient[0, 1:],
                -expected if index == 0 else expected,
                rtol=1e-5,
                atol=0,
            )
            assert xp.all(gradient[1] == 0)
            assert xp.any(gradient[2] != 0)

        if xp.__name__.startswith("jax"):
            jax = pytest.importorskip("jax")

            def mixed_objective(a: typing.Any, b: typing.Any) -> typing.Any:
                return xp.sum(delta_E_CIE2000(a, b))

            compiled_gradients = jax.jit(jax.grad(mixed_objective, argnums=(0, 1)))(
                mixed_first, mixed_second
            )
            for actual, expected in zip(
                compiled_gradients, mixed_gradients, strict=True
            ):
                xp_assert_close(actual, expected, rtol=1e-5, atol=0)

            # Holding either Lab input fixed must leave the other gradient unchanged.
            for index, expected in enumerate(mixed_gradients):
                gradient = jax.grad(mixed_objective, argnums=index)
                for call in (gradient, jax.jit(gradient)):
                    actual = call(mixed_first, mixed_second)
                    xp_assert_close(actual, expected, rtol=1e-5, atol=0)

        # Tiny positive chroma uses the same convention at an exact match.
        scale = 1e-20 if float_dtype is np.float32 else 1e-160
        first = xp_as_array([50.0, scale, 2 * scale], dtype=float_dtype, xp=xp)
        assert first.dtype == getattr(xp, np.dtype(float_dtype).name)
        assert xp.all(first[1:] != 0)
        for additional_data in (False, True):
            for squared in (False, True):

                def tiny_match(
                    a: typing.Any,
                    b: typing.Any,
                    additional_data: bool = additional_data,
                    squared: bool = squared,
                ) -> typing.Any:
                    if additional_data:
                        value = delta_E_CIE2000(a, b, additional_data=True).dE
                    else:
                        value = delta_E_CIE2000(a, b)
                    assert value is not None
                    return value**2 if squared else value

                value, gradients, inputs = autodiff(
                    tiny_match, first, first, check=False
                )
                xp_assert_close(value, 0.0, rtol=0, atol=0)
                assert value.dtype == first.dtype
                assert value.device == first.device
                for gradient, variable in zip(gradients, inputs, strict=True):
                    assert gradient.dtype == variable.dtype
                    assert gradient.device == variable.device
                    assert xp.all(gradient == 0)

        for additional_data in (False, True):
            for squared in (False, True):

                def branch_distance(
                    a: typing.Any,
                    b: typing.Any,
                    additional_data: bool = additional_data,
                    squared: bool = squared,
                ) -> typing.Any:
                    result: typing.Any = delta_E_CIE2000(
                        a, b, additional_data=additional_data
                    )
                    value = result.dE if additional_data else result
                    assert value is not None
                    return value**2 if squared else value

                first = xp_as_array([[50.0, 0.0, 10.0], [55.0, 0.0, -20.0]], xp=xp)
                second = xp_as_array([[55.0, 0.0, -20.0], [50.0, 0.0, 10.0]], xp=xp)
                direction = xp_as_array([0.0, 1.0, 0.0], xp=xp)
                with caching_enable(False):
                    value, gradients, _inputs = autodiff(
                        branch_distance, first, second, check=False
                    )
                    assert bool(xp.all(xp.isfinite(value)))
                    for gradient in gradients:
                        assert bool(xp.all(xp.isfinite(gradient[..., 0])))
                        assert bool(xp.all(xp.isnan(gradient[..., 1])))
                        assert bool(xp.all(xp.isfinite(gradient[..., 2])))

                    crossing_slopes = xp.stack(
                        [
                            (
                                branch_distance(first + step * direction, second)
                                - branch_distance(first - step * direction, second)
                            )
                            / (2 * step)
                            for step in (1e-2, 1e-3, 1e-4)
                        ]
                    )

                # Across the jump, central differences diverge as 1 / step.
                xp_assert_close(
                    crossing_slopes[1:] / crossing_slopes[:-1],
                    xp.full_like(crossing_slopes[1:], 10),
                    rtol=0.005,
                )

        for additional_data in (False, True):
            for squared in (False, True):

                def near_branch_distance(
                    a: typing.Any,
                    b: typing.Any,
                    additional_data: bool = additional_data,
                    squared: bool = squared,
                ) -> typing.Any:
                    result: typing.Any = delta_E_CIE2000(
                        a, b, additional_data=additional_data
                    )
                    value = result.dE if additional_data else result
                    assert value is not None
                    return value**2 if squared else value

                with caching_enable(False):
                    autodiff(
                        near_branch_distance,
                        [
                            [50.0, -0.25, 10.0],
                            [50.0, 0.25, 10.0],
                            [55.0, -0.25, -20.0],
                            [55.0, 0.25, -20.0],
                        ],
                        [
                            [55.0, 0.0, -20.0],
                            [55.0, 0.0, -20.0],
                            [50.0, 0.0, 10.0],
                            [50.0, 0.0, 10.0],
                        ],
                    )

        for additional_data in (False, True):

            def single_neutral_distance(
                a: typing.Any, b: typing.Any, additional_data: bool = additional_data
            ) -> typing.Any:
                if additional_data:
                    return delta_E_CIE2000(a, b, additional_data=True).dE

                return delta_E_CIE2000(a, b)

            with caching_enable(False):
                value, gradients, _inputs = autodiff(
                    single_neutral_distance,
                    [[50.0, 0.0, 0.0], [50.0, -1.0, 2.0]],
                    [[50.0, -1.0, 2.0], [50.0, 0.0, 0.0]],
                    check=False,
                )

            # The forward values remain the published Sharma neutral-colour pair.
            xp_assert_close(
                value,
                [2.3669, 2.3669],
                atol=5e-4 if float_dtype is np.float32 else 5e-5,
            )
            assert not bool(xp.all(xp.isfinite(gradients[0][0, 1:])))
            assert not bool(xp.all(xp.isfinite(gradients[1][1, 1:])))

    def test_delta_E_CIE2000_opposite_hues(
        self, xp: ModuleType, float_dtype: type
    ) -> None:
        """Use the 180-degree tie rule in both orders of each Lab pair."""
        first = xp_as_array([[50, 7, 12], [50, 2, 34]], dtype=float_dtype, xp=xp)
        second = xp_as_array([[55, -14, -24], [55, -4, -68]], dtype=float_dtype, xp=xp)
        expected = [30.134551853680136, 55.392597755462194]
        xp_assert_close(delta_E_CIE2000(first, second), expected, rtol=1e-6)
        xp_assert_close(delta_E_CIE2000(second, first), expected, rtol=1e-6)

    def test_delta_E_CIE2000_near_opposite_hues(
        self, xp: ModuleType, float_dtype: type
    ) -> None:
        """Resolve both sides when float32 angles round to 180 degrees apart."""
        first = xp_as_array(
            [[50, -1e-6, 10], [50, 0, 10], [50, 1e-6, 10]], dtype=float_dtype, xp=xp
        )
        second = xp_as_array([55, 0, -20], dtype=float_dtype, xp=xp)
        xp_assert_close(
            delta_E_CIE2000(first, second),
            [24.436911, 24.436911, 23.1361366071],
            rtol=1e-6,
        )
        # The positive offset places the mean hue just below 360 degrees.
        # Rounding it onto the zero-degree branch would erase the rotation.
        rotation = intermediate_attributes_CIE2000(first[2], second).R_T
        assert rotation is not None
        xp_assert_close(rotation, -3.29722856352078e-6, rtol=2e-5, atol=0)

        # Normalizing (3, b) and its almost-opposite can erase one input ULP.
        # The independently evaluated distances on the two sides differ.
        b, expected = (
            (19, [38.1353417547, 35.0159713074])
            if float_dtype is np.float32
            else (11, [26.1753480497, 25.5163983836])
        )
        neighbor = np.nextafter(float_dtype(-6), float_dtype(0))
        first = xp_as_array([50, 3, b], dtype=float_dtype, xp=xp)
        second = xp_as_array(
            [[55, -6, -2 * b], [55, neighbor, -2 * b]], dtype=float_dtype, xp=xp
        )
        xp_assert_close(delta_E_CIE2000(first, second), expected, rtol=1e-6)

    def test_float32_delta_E_CIE2000(self, float64_bindings: Callable) -> None:
        """
        Test that :func:`colour.difference.delta_e.delta_E_CIE2000`
        definition computes no float64 intermediates in float32 sessions.
        """

        assert (
            float64_bindings(delta_E_CIE2000, [60.25, 2.68, 7.92], [59.17, 2.82, 6.73])
            == 0
        )


class TestDelta_E_CMC:
    """
    Define :func:`colour.difference.delta_e.delta_E_CMC` definition unit tests
    methods.
    """

    def test_delta_E_CMC(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_CMC` definition."""

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            0.899699975683419,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
            ),
            172.70477129,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
            ),
            20.59732717,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing l float
        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 426.67945353, 72.39590835], xp=xp),
                l=1,
            ),
            172.70477129,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 74.05216981, 276.45318193], xp=xp),
                l=1,
            ),
            20.59732717,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_CMC(
                xp_as_array([100.00000000, 21.57210357, 272.22819350], xp=xp),
                xp_as_array([100.00000000, 8.32281957, -73.58297716], xp=xp),
                l=1,
            ),
            121.71841479,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        # The tiny hue diagnostic subtracts nearly equal squared differences.
        components = as_ndarray(
            xp.stack(
                list(
                    delta_E_CMC(
                        xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                        xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
                        additional_data=True,
                    ).values
                )
            )
        )
        xp_assert_close(
            components[:3],
            [0.8996999756834185, -0.7743459246308059, -0.4580766751407644],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        hue_tolerance = 0.005 if components.dtype.itemsize == 4 else 0
        xp_assert_close(
            components[3],
            0.003767617866617381,
            atol=max(TOLERANCE_ABSOLUTE_TESTS, hue_tolerance),
        )

        first = xp_as_array([50.0, 0.0, 0.0], xp=xp)
        second = xp_as_array([50.0, 2.0, 3.0], xp=xp)
        for a, b in ((first, second), (second, first)):
            hue = delta_E_CMC(a, b, additional_data=True).dH
            assert hue is not None
            xp_assert_close(hue, 0, rtol=0, atol=0)

        for chroma_factor in (1e-12, 1.0, 1e12):
            xp_assert_close(
                delta_E_CMC(first, second, c=chroma_factor),
                np.sqrt(13) / (chroma_factor * 0.638),
                rtol=5e-6,
                atol=0,
            )

    def test_n_dimensional_delta_E_CMC(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CMC` definition
        n-dimensional arrays support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CMC(Lab_1, Lab_2)
        additional_data = delta_E_CMC(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_CMC(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_CMC(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_CMC(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_CMC(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_CMC(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CMC` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp)
        Lab_2 = xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp)
        delta_E = delta_E_CMC(Lab_1, Lab_2)
        additional_data = delta_E_CMC(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_CMC(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_CMC(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_CMC(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_CMC` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_CMC(cases, cases)
        delta_E_CMC(cases, cases, additional_data=True)

    def test_delta_E_CMC_unsigned_hue_gradient(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Distinguish a one-step angular change from the unsigned hue kink."""
        a = float_dtype(-8)
        neighbour = np.nextafter(a, float_dtype(0))
        value, (first, second), _ = autodiff(
            lambda x, y: delta_E_CMC(x, y, additional_data=True).dH,
            np.array([50, a, 24], dtype=float_dtype),
            np.array([50, neighbour, 24], dtype=float_dtype),
            check=False,
        )
        assert float(as_ndarray(value)) > 0
        xp_assert_close(first[1], -0.7517884, rtol=2e-6, atol=0)
        xp_assert_close(second[1], 0.7517884, rtol=2e-6, atol=0)

    def test_delta_E_CMC_transverse_gradient(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Test the b* slopes when only a* changes by one float32 step."""
        a = np.float32(-1e-8)
        b = np.float32(3e-8)
        neighbour = np.nextafter(a, np.float32(np.inf))
        _, (first, second), _ = autodiff(
            delta_E_CMC,
            np.array([50, a, b], dtype=float_dtype),
            np.array([50, neighbour, b], dtype=float_dtype),
            check=False,
        )
        # Independent high-precision slopes at the represented coordinates.
        xp_assert_close(first[2], -1.3894556291292456e-16, rtol=5e-5, atol=0)
        xp_assert_close(second[2], 6.876594323119128e-18, rtol=5e-5, atol=0)

    def test_delta_E_CMC_squared_overflow_gradients(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Compare finite Lab derivatives even when the squared CMC value overflows."""
        s = float_dtype(1e25 if float_dtype is np.float32 else 1e200)
        a = np.array([[s, 10, 20], [30, s, -2 * s]], dtype=float_dtype)
        b = np.array([[-s, 12, 18], [80, -3 * s, 1.5 * s]], dtype=float_dtype)
        with np.errstate(over="ignore"):
            value, (first, second), _ = autodiff(
                lambda x, y: delta_E_CMC(x, y) ** 2, a, b, check=False
            )
        assert np.all(np.isinf(as_ndarray(value)))
        # Scale the high-precision reference slopes into comparable units.
        units = np.array([[s, 1, 1], [1, s, s]], dtype=float_dtype)
        xp_assert_close(
            as_ndarray(first) / units,
            [
                [0.1855459567, -7.66577353, 4.40336062],
                [-80.87950301, 0.1572019005, -1.0336190764],
            ],
            rtol=2e-5,
            atol=0,
        )
        xp_assert_close(
            as_ndarray(second) / units,
            [
                [-0.1855459567, 8.68290379, -5.59246338],
                [38.70423941, -0.5968595946, 0.56390044299],
            ],
            rtol=2e-5,
            atol=0,
        )

    def test_delta_E_CMC_chroma_weight_derivative(
        self, xp: ModuleType, autodiff: Callable, float_dtype: type
    ) -> None:
        """Differentiate the chroma weight with both Lab inputs held constant."""
        # Lift the float32 neighbour to float64 so both precisions exercise
        # the same geometry; c=1e15 gives dE = abs(dC) for a radial step.
        a = np.float32(1)
        neighbour = np.nextafter(a, np.float32(2))
        first = xp_as_array([50, float(a), 0], dtype=float_dtype, xp=xp)
        second = xp_as_array([50, float(neighbour), 0], dtype=float_dtype, xp=xp)
        c = float_dtype(1e15)
        value, (gradient,), _ = autodiff(
            lambda weight: delta_E_CMC(first, second, c=weight), c, check=False
        )
        scale = 0.638 + 0.0638 / 1.0131
        expected = float(neighbour - a) / (float(c) * scale)
        xp_assert_close(value, expected, rtol=2e-6, atol=0)
        xp_assert_close(gradient, -expected / float(c), rtol=2e-6, atol=0)

    def test_delta_E_CMC_large_chroma_weight(
        self, autodiff: Callable, float_dtype: type
    ) -> None:
        """Test the Lab gradients when the chroma weight dwarfs the hue weight."""
        c = 1e20 if float_dtype == np.float32 else 1e200
        _, (first, second), _ = autodiff(
            lambda a, b: delta_E_CMC(a, b, c=c),
            np.array([52, 19, 23], dtype=float_dtype),
            np.array([57, -8, 36], dtype=float_dtype),
            check=False,
        )
        # Independent derivatives of sqrt(dL**2 + (dC/c)**2 + dH**2).
        xp_assert_close(
            first, [-0.028703539, 0.021567768, 0.009498748], rtol=5e-5, atol=0
        )
        xp_assert_close(
            second, [0.027333122, -1.108288960, 0.266392331], rtol=5e-5, atol=0
        )

    def test_delta_E_CMC_gradients(
        self, xp: ModuleType, autodiff: Callable, float_dtype: type
    ) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_CMC,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)

        for additional_data in (False, True):

            def neutral_distance(
                first: typing.Any,
                second: typing.Any,
                additional_data: bool = additional_data,
            ) -> typing.Any:
                if additional_data:
                    return delta_E_CMC(first, second, additional_data=True).dE
                return delta_E_CMC(first, second)

            with caching_enable(False):
                _value, gradients, inputs = autodiff(
                    neutral_distance,
                    [[50.0, 0.0, 0.0], [48.0, -0.1, 12.0]],
                    [[60.0, 0.0, 0.0], [50.6, -0.11, 14.8]],
                )
                for gradient in gradients:
                    xp_assert_close(
                        gradient[0, 1:],
                        [0.0, 0.0],
                        atol=TOLERANCE_ABSOLUTE_TESTS,
                    )
                if xp.__name__.startswith("jax"):
                    jax = pytest.importorskip("jax")
                    forward = jax.jacfwd(neutral_distance, argnums=(0, 1))(*inputs)
                    reverse = jax.jacrev(neutral_distance, argnums=(0, 1))(*inputs)
                    for actual, expected in zip(forward, reverse, strict=True):
                        xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)

        with caching_enable(False):
            _value, gradients, inputs = autodiff(
                delta_E_CMC, [50.0, 10.0, 20.0], [60.0, 10.0, 20.0]
            )
            if xp.__name__.startswith("jax"):
                jax = pytest.importorskip("jax")
                forward = jax.jacfwd(delta_E_CMC, argnums=(0, 1))(*inputs)
                reverse = jax.jacrev(delta_E_CMC, argnums=(0, 1))(*inputs)
                for actual, expected, gradient in zip(
                    forward, reverse, gradients, strict=True
                ):
                    xp_assert_close(actual, expected, atol=TOLERANCE_ABSOLUTE_TESTS)
                    xp_assert_close(actual, gradient, atol=TOLERANCE_ABSOLUTE_TESTS)

        # Only matching rows use the zero first-order gradient convention.
        for additional_data in (False, True):
            for squared in (False, True):

                def match_distance(
                    a: typing.Any,
                    b: typing.Any,
                    additional_data: bool = additional_data,
                    squared: bool = squared,
                ) -> typing.Any:
                    if additional_data:
                        value = delta_E_CMC(a, b, additional_data=True).dE
                    else:
                        value = delta_E_CMC(a, b)
                    assert value is not None
                    return value**2 if squared else value

                first = [
                    [55.0, 12.0, -24.0],
                    [50.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [100.0, 0.0, 0.0],
                    [50.0, 1e-20, 2e-20],
                    [50.0, 1e-40, 2e-40],
                    [50.0, 1e-310, 2e-310],
                    [np.inf, 0.0, 0.0],
                    [48.0, -0.1, 12.0],
                ]
                second = [*first[:-1], [50.6, -0.11, 14.8]]
                value, gradients, inputs = autodiff(
                    match_distance, first, second, check=False
                )
                assert xp.all(value[:-2] == 0)
                assert xp.isnan(value[-2])
                for gradient, variable in zip(gradients, inputs, strict=True):
                    assert gradient.dtype == variable.dtype
                    assert gradient.device == variable.device
                    assert xp.all(gradient[:-2] == 0)
                    assert xp.all(xp.isnan(gradient[-2]))
                    assert xp.all(xp.isfinite(gradient[-1]))
                    assert xp.any(gradient[-1] != 0)

        def squared_distance(a: typing.Any, b: typing.Any) -> typing.Any:
            return delta_E_CMC(a, b) ** 2

        autodiff(
            squared_distance,
            [[50.0, 1e-3, -2e-3], [55.0, 12.0, -24.0]],
            [[51.0, 1.0, 1.0], [56.0, 13.0, -23.0]],
        )

        # A single neutral colour has no selected symmetric-gradient convention.
        for component in ("dE", "dH"):

            def component_value(
                a: typing.Any, b: typing.Any, component: str = component
            ) -> typing.Any:
                return getattr(delta_E_CMC(a, b, additional_data=True), component)

            value, gradients, _inputs = autodiff(
                component_value,
                [[50.0, 0.0, 0.0], [51.0, 1.0, 1.0]],
                [[51.0, 1.0, 1.0], [50.0, 0.0, 0.0]],
                check=False,
            )
            assert xp.all(xp.isfinite(value))
            if component == "dH":
                xp_assert_close(value, [0.0, 0.0], rtol=0, atol=0)
            assert not xp.all(xp.isfinite(gradients[0][0, 1:]))
            assert not xp.all(xp.isfinite(gradients[1][1, 1:]))

        def hue(a: typing.Any, b: typing.Any) -> typing.Any:
            return delta_E_CMC(a, b, additional_data=True).dH

        value, gradients, _inputs = autodiff(
            hue, [50.0, 11.0, 20.0], [60.0, 22.0, 40.0], check=False
        )
        xp_assert_close(value, 0.0)
        for gradient in gradients:
            assert gradient[0] == 0
            assert xp.all(xp.isnan(gradient[1:]))

        # The fixture skips float64 on MPS; assert precision and device explicitly.
        scale = 1e-13 if float_dtype is np.float32 else 1e-90
        first = xp_as_array([50.0, scale, 2 * scale], dtype=float_dtype, xp=xp)
        second = xp_as_array([51.0, 3 * scale, 4 * scale], dtype=float_dtype, xp=xp)
        assert first.dtype == getattr(xp, np.dtype(float_dtype).name)
        assert second.dtype == first.dtype
        assert xp.all(first[1:] != 0)
        assert first.device == xp_as_array([0.0], xp=xp).device
        value, gradients, inputs = autodiff(delta_E_CMC, first, second, check=False)
        assert value.dtype == first.dtype
        assert value.device == first.device
        weights = xp_as_array([1 / 0.638**2] * 2, dtype=float_dtype, xp=xp)
        expected = 2 * weights / value
        xp_assert_close(gradients[0][1:] / scale, -expected, rtol=1e-5, atol=0)
        xp_assert_close(gradients[1][1:] / scale, expected, rtol=1e-5, atol=0)
        for gradient, variable in zip(gradients, inputs, strict=True):
            assert gradient.dtype == variable.dtype
            assert gradient.device == variable.device
            assert xp.all(xp.isfinite(gradient))

    def test_float32_delta_E_CMC(self, float64_bindings: Callable) -> None:
        """
        Test that :func:`colour.difference.delta_e.delta_E_CMC`
        definition computes no float64 intermediates in float32 sessions.
        """

        assert (
            float64_bindings(delta_E_CMC, [60.25, 2.68, 7.92], [59.17, 2.82, 6.73]) == 0
        )


class TestDelta_E_ITP:
    """
    Define :func:`colour.difference.delta_e.delta_E_ITP` definition unit tests
    methods.
    """

    def test_delta_E_ITP(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_ITP` definition."""

        xp_assert_close(
            delta_E_ITP(
                # RGB: (110, 82, 69), Dark Skin
                xp_as_array([0.4885468072, -0.04739350675, 0.07475401302], xp=xp),
                xp_as_array([0.4899203231, -0.04567508203, 0.07361341775], xp=xp),
            ),
            1.426572247,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (110, 82, 69), 100% White
                xp_as_array([0.7538438727, 0, -6.25e-16], xp=xp),
                xp_as_array([0.7538912244, 0.001930922514, -0.0003599955951], xp=xp),
            ),
            0.7426668055,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (0, 0, 0), 100% Black
                xp_as_array([0.1596179061, 0, -1.21e-16], xp=xp),
                xp_as_array([0.1603575152, 0.02881444889, -0.009908665843], xp=xp),
            ),
            12.60096264,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (255, 0, 0), 100% Red
                xp_as_array([0.5965650331, -0.2083210482, 0.3699729716], xp=xp),
                xp_as_array([0.596263079, -0.1629742033, 0.3617767026], xp=xp),
            ),
            17.36012552,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (0, 255, 0), 100% Green
                xp_as_array([0.7055787513, -0.4063731514, -0.07278767382], xp=xp),
                xp_as_array([0.7046946082, -0.3771037586, -0.07141626753], xp=xp),
            ),
            10.60227327,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (255, 0, 0), 100% Blue
                xp_as_array([0.5180652611, 0.2932420978, -0.1873112695], xp=xp),
                xp_as_array([0.5167090868, 0.298191609, -0.1824609953], xp=xp),
            ),
            4.040270489,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (0, 255, 255), 100% Cyan
                xp_as_array([0.7223275939, -0.01290632441, -0.1139004748], xp=xp),
                xp_as_array([0.7215329274, -0.007863821961, -0.1106683944], xp=xp),
            ),
            3.00633812,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (255, 0, 255), 100% Magenta
                xp_as_array([0.6401125212, 0.280225698, 0.1665590804], xp=xp),
                xp_as_array([0.640473651, 0.2819981563, 0.1654050172], xp=xp),
            ),
            1.07944277,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_ITP(
                # RGB: (255, 255, 0), 100% Yellow
                xp_as_array([0.7413041405, -0.3638807621, 0.04959414794], xp=xp),
                xp_as_array([0.7412815181, -0.3299076141, 0.04545287368], xp=xp),
            ),
            12.5885645,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            xp.stack(
                list(
                    delta_E_ITP(
                        # RGB: (255, 255, 0), 100% Yellow
                        xp_as_array(
                            [0.7413041405, -0.3638807621, 0.04959414794], xp=xp
                        ),
                        xp_as_array(
                            [0.7412815181, -0.3299076141, 0.04545287368], xp=xp
                        ),
                        additional_data=True,
                    ).values
                )
            ),
            [
                12.58856451296948,
                -2.262240000006077e-05,
                0.016986573999999977,
                -0.004141274260000001,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_ITP(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_ITP` definition
        n-dimensional arrays support.
        """

        ICtCp_1 = xp_as_array([0.4885468072, -0.04739350675, 0.07475401302], xp=xp)
        ICtCp_2 = xp_as_array([0.4899203231, -0.04567508203, 0.07361341775], xp=xp)
        delta_E = delta_E_ITP(ICtCp_1, ICtCp_2)
        additional_data = delta_E_ITP(ICtCp_1, ICtCp_2, additional_data=True)

        ICtCp_1 = xp.tile(xp_as_array(ICtCp_1, xp=xp), (6, 1))
        ICtCp_2 = xp.tile(xp_as_array(ICtCp_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_ITP(ICtCp_1, ICtCp_2), delta_E, atol=TOLERANCE_ABSOLUTE_TESTS
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_ITP(ICtCp_1, ICtCp_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        ICtCp_1 = xp_reshape(xp_as_array(ICtCp_1, xp=xp), (2, 3, 3), xp=xp)
        ICtCp_2 = xp_reshape(xp_as_array(ICtCp_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_ITP(ICtCp_1, ICtCp_2), delta_E, atol=TOLERANCE_ABSOLUTE_TESTS
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_ITP(ICtCp_1, ICtCp_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_ITP(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_ITP` definition domain
        and range scale support.
        """

        ICtCp_1 = xp_as_array([0.4885468072, -0.04739350675, 0.07475401302], xp=xp)
        ICtCp_2 = xp_as_array([0.4899203231, -0.04567508203, 0.07361341775], xp=xp)
        delta_E = delta_E_ITP(ICtCp_1, ICtCp_2)
        additional_data = delta_E_ITP(ICtCp_1, ICtCp_2, additional_data=True)

        d_r = (("reference", 1), ("1", 1), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_ITP(ICtCp_1 * factor, ICtCp_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp_as_array(
                        delta_E_ITP(
                            ICtCp_1 * factor, ICtCp_2 * factor, additional_data=True
                        ).values,
                        xp=xp,
                    ),
                    xp_as_array(additional_data.values, xp=xp),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_ITP(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_ITP` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_ITP(cases, cases)
        delta_E_ITP(cases, cases, additional_data=True)

    def test_delta_E_ITP_gradients(self, xp: ModuleType, autodiff: Callable) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_ITP,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)


class TestDelta_E_HyAB:
    """
    Define :func:`colour.difference.delta_e.delta_E_HyAB` definition unit
    tests methods.
    """

    def test_delta_E_HyAB(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_HyAB` definition."""

        xp_assert_close(
            delta_E_HyAB(
                xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp),
            ),
            151.021548177635900,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_HyAB(
                xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                xp_as_array([28.52234779, 19.46628874, 472.06042624], xp=xp),
            ),
            338.862022462305200,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_HyAB(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            3.833423402021121,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        xp_assert_close(
            xp.stack(
                list(
                    delta_E_HyAB(
                        xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                        xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp),
                        additional_data=True,
                    ).values
                )
            ),
            [151.0215481776359, -13.206761730000004, 91.09023537, -103.41897497],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_HyAB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyAB` definition
        n-dimensional arrays support.
        """

        Lab_1 = (np.array([39.91531343, 51.16658481, 146.12933781]),)
        Lab_2 = (np.array([53.12207516, -39.92365056, 249.54831278]),)
        delta_E = delta_E_HyAB(Lab_1, Lab_2)
        additional_data = delta_E_HyAB(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_HyAB(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_HyAB(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_HyAB(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_HyAB(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_HyAB(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyAB` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp)
        Lab_2 = xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp)
        delta_E = delta_E_HyAB(Lab_1, Lab_2)
        additional_data = delta_E_HyAB(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_HyAB(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_HyAB(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_HyAB(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyAB` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_HyAB(cases, cases)
        delta_E_HyAB(cases, cases, additional_data=True)

    def test_delta_E_HyAB_gradients(self, xp: ModuleType, autodiff: Callable) -> None:
        """Test gradient propagation to both colour inputs."""

        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_HyAB,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)


class TestDelta_E_HyCH:
    """
    Define :func:`colour.difference.delta_e.delta_E_HyCH` definition unit
    tests methods.
    """

    def test_delta_E_HyCH(self, xp: ModuleType) -> None:
        """Test :func:`colour.difference.delta_e.delta_E_HyCH` definition."""

        xp_assert_close(
            delta_E_HyCH(
                xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp),
            ),
            48.664279419760369,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_HyCH(
                xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                xp_as_array([28.52234779, 19.46628874, 472.06042624], xp=xp),
            ),
            39.260928157999118,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        xp_assert_close(
            delta_E_HyCH(
                xp_as_array([48.99183622, -0.10561667, 400.65619925], xp=xp),
                xp_as_array([50.65907324, -0.11671910, 402.82235718], xp=xp),
            ),
            1.7806293290163562,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        # testing additional data boolean
        xp_assert_close(
            xp.stack(
                list(
                    delta_E_HyCH(
                        xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp),
                        xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp),
                        additional_data=True,
                    ).values
                )
            ),
            [
                48.66427941976037,
                12.796297245237563,
                9.62582118396321,
                34.5522171764165,
            ],
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_n_dimensional_delta_E_HyCH(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyCH` definition
        n-dimensional arrays support.
        """

        Lab_1 = (np.array([39.91531343, 51.16658481, 146.12933781]),)
        Lab_2 = (np.array([53.12207516, -39.92365056, 249.54831278]),)
        delta_E = delta_E_HyCH(Lab_1, Lab_2)
        additional_data = delta_E_HyCH(Lab_1, Lab_2, additional_data=True)

        Lab_1 = xp.tile(xp_as_array(Lab_1, xp=xp), (6, 1))
        Lab_2 = xp.tile(xp_as_array(Lab_2, xp=xp), (6, 1))
        delta_E = xp.tile(xp_as_array(delta_E, xp=xp), (6,))
        xp_assert_close(
            delta_E_HyCH(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_HyCH(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp.stack(
                [
                    xp.tile(xp_as_array(val, xp=xp), (6,))
                    for val in additional_data.values
                ]
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

        Lab_1 = xp_reshape(xp_as_array(Lab_1, xp=xp), (2, 3, 3), xp=xp)
        Lab_2 = xp_reshape(xp_as_array(Lab_2, xp=xp), (2, 3, 3), xp=xp)
        delta_E = xp_reshape(xp_as_array(delta_E, xp=xp), (2, 3), xp=xp)
        xp_assert_close(
            delta_E_HyCH(Lab_1, Lab_2),
            delta_E,
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )
        xp_assert_close(
            xp_as_array(
                [
                    as_ndarray(v)
                    for v in delta_E_HyCH(Lab_1, Lab_2, additional_data=True).values
                ],
                xp=xp,
            ),
            xp_as_array(
                [np.full((2, 3), as_ndarray(val)) for val in additional_data.values],
                xp=xp,
            ),
            atol=TOLERANCE_ABSOLUTE_TESTS,
        )

    def test_domain_range_scale_delta_E_HyCH(self, xp: ModuleType) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyCH` definition
        domain and range scale support.
        """

        Lab_1 = xp_as_array([39.91531343, 51.16658481, 146.12933781], xp=xp)
        Lab_2 = xp_as_array([53.12207516, -39.92365056, 249.54831278], xp=xp)
        delta_E = delta_E_HyCH(Lab_1, Lab_2)
        additional_data = delta_E_HyCH(Lab_1, Lab_2, additional_data=True)

        d_r = (("reference", 1), ("1", 0.01), ("100", 1))
        for scale, factor in d_r:
            with domain_range_scale(scale):
                xp_assert_close(
                    delta_E_HyCH(Lab_1 * factor, Lab_2 * factor),
                    delta_E,
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )
                xp_assert_close(
                    xp.stack(
                        list(
                            delta_E_HyCH(
                                Lab_1 * factor, Lab_2 * factor, additional_data=True
                            ).values
                        )
                    ),
                    xp.stack(list(additional_data.values)),
                    atol=TOLERANCE_ABSOLUTE_TESTS,
                )

    @ignore_numpy_errors
    def test_nan_delta_E_HyCH(self) -> None:
        """
        Test :func:`colour.difference.delta_e.delta_E_HyCH` definition nan
        support.
        """

        cases = [-1.0, 0.0, 1.0, -np.inf, np.inf, np.nan]
        cases = np.array(list(set(product(cases, repeat=3))))
        delta_E_HyCH(cases, cases)
        delta_E_HyCH(cases, cases, additional_data=True)

    def test_delta_E_HyCH_gradients(self, xp: ModuleType, autodiff: Callable) -> None:
        """Test gradient propagation to both colour inputs."""

        # Deep-copying intermediate tensors used to detach the graph.
        with caching_enable(False):
            _delta_E, (gradient_1, gradient_2), _inputs = autodiff(
                delta_E_HyCH,
                [48.0, -0.1, 12.0],
                [50.6, -0.11, 14.8],
            )

        assert xp.isfinite(gradient_1).all()
        assert xp.isfinite(gradient_2).all()
        assert xp.any(gradient_1 != 0)
        assert xp.any(gradient_2 != 0)
