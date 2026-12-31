"""Verify PyTorch compilation and CUDA Graph replay on changing colour data."""

from __future__ import annotations

import typing

import pytest

from colour.algebra import sdiv
from colour.colorimetry import planck_law, sd_to_XYZ, wavelength_to_XYZ
from colour.models import XYZ_to_CAM02UCS, XYZ_to_CAM16UCS, XYZ_to_xy
from colour.recovery import MSDS_GAUSSIAN_BASIS, RGB_to_msds_Gaussian
from colour.temperature import CCT_to_xy_CIE_D, CCT_to_xy_Kang2002
from colour.utilities import ColourUsageWarning, caching_enable

if typing.TYPE_CHECKING:
    from colour.hints import Any, Callable, ModuleType


def _evaluate(torch: ModuleType, function: Callable, data: Any) -> tuple:
    """Return the conversion and, when requested, its input gradient."""

    result = function(data)
    if not data.requires_grad:
        return (result,)

    return result, *torch.autograd.grad(result.square().sum(), data)


def _require_torch_cpu(xp: ModuleType, *, nonstrict: bool = False) -> None:
    """Skip backends without the requested CPU compiler entry point."""

    if xp.__name__ != "torch" or xp.get_default_device().type != "cpu":
        pytest.skip("Requires PyTorch CPU.")
    if nonstrict and not hasattr(getattr(xp, "compiler", None), "nonstrict_trace"):
        pytest.skip("Requires torch.compiler.nonstrict_trace.")


def _assert_compiled(
    xp: ModuleType, compiled: Callable, eager: Callable, data: Any
) -> None:
    """Compare CPU values and input gradients on two batches."""

    for batch in (data, data * 1.1):
        batch.requires_grad_()
        xp.testing.assert_close(
            _evaluate(xp, compiled, batch), _evaluate(xp, eager, batch)
        )


def test_spectral_cam16_compile_cpu(xp: ModuleType) -> None:
    """Trace Gaussian recovery, integration and CAM16-UCS on the CPU."""

    _require_torch_cpu(xp, nonstrict=True)

    def convert(rgb: Any) -> Any:
        spectra = RGB_to_msds_Gaussian(rgb, as_array=True)
        XYZ = sd_to_XYZ(spectra, shape=MSDS_GAUSSIAN_BASIS.shape, method="Integration")
        return XYZ_to_CAM16UCS(XYZ / 100)

    # Keep a distinct wrapper per conversion. Dynamo can reuse a shared
    # lambda's first trace for a different callable with the same input shape.
    with caching_enable(False):
        traced = xp.compiler.nonstrict_trace(convert)
        compiled = xp.compile(
            lambda rgb: traced(rgb), fullgraph=True, backend="aot_eager"
        )
        rgb = xp.tensor([[0.2, 0.7, 0.5], [0.6, 0.2, 0.3]])
        _assert_compiled(xp, compiled, convert, rgb)


def test_blackbody_compile_cpu(xp: ModuleType) -> None:
    """Trace blackbody chromaticity and sample the observer eagerly."""

    _require_torch_cpu(xp, nonstrict=True)

    def convert(nm: Any, observer: Any) -> Any:
        power = planck_law(nm * 1e-9, 6500)
        return XYZ_to_xy((observer * power[:, None]).sum(0))

    with caching_enable(False):
        traced = xp.compiler.nonstrict_trace(convert)
        compiled = xp.compile(
            lambda nm, observer: traced(nm, observer),
            fullgraph=True,
            backend="aot_eager",
        )
        _assert_compiled(
            xp,
            lambda nm: compiled(nm, wavelength_to_XYZ(nm)),
            lambda nm: convert(nm, wavelength_to_XYZ(nm)),
            xp.tensor([410.0, 560.5, 632.0]),
        )


@pytest.mark.parametrize(
    ("convert", "samples"),
    [
        (CCT_to_xy_CIE_D, [4500.0, 6600.0]),
        (CCT_to_xy_Kang2002, [2100.0, 3900.0]),
    ],
)
def test_temperature_compile_cpu(
    xp: ModuleType, convert: Callable, samples: list
) -> None:
    """Compile the public functions directly and cross polynomial boundaries."""

    _require_torch_cpu(xp)

    with caching_enable(False):
        compiled = xp.compile(convert, fullgraph=True, backend="aot_eager")
        _assert_compiled(xp, compiled, convert, xp.tensor(samples, dtype=xp.float64))


@pytest.fixture
def cuda(xp: ModuleType) -> ModuleType:
    """Select the PyTorch CUDA variant of the Array API fixture."""

    if xp.__name__ != "torch" or xp.get_default_device().type != "cuda":
        pytest.skip("Requires PyTorch CUDA Graphs.")

    return xp


def _assert_replay(
    torch: ModuleType, function: Callable, first: Any, second: Any
) -> None:
    """Compare replay with eager values and gradients on two different inputs."""

    for gradients in (False, True):
        data = first.clone().requires_grad_(gradients)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _evaluate(torch, function, data)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _evaluate(torch, function, data)

        for batch in (second, first):
            with torch.no_grad():
                data.copy_(batch)
            graph.replay()
            reference = batch.detach().requires_grad_(gradients)
            torch.testing.assert_close(captured, _evaluate(torch, function, reference))


def test_sdiv_cuda_graph(cuda: ModuleType) -> None:
    """Change which denominators need safe division between replays."""

    _assert_replay(
        cuda,
        lambda pair: sdiv(pair[0], pair[1]),
        cuda.tensor([[1.0, 0.0], [0.5, 0.0]]),
        cuda.tensor([[3.0, 4.0], [0.0, 2.0]]),
    )


@pytest.mark.parametrize("convert", [XYZ_to_CAM02UCS, XYZ_to_CAM16UCS])
def test_colour_appearance_cuda_graph(cuda: ModuleType, convert: Callable) -> None:
    """Replay the signed response compression in both appearance models."""

    _assert_replay(
        cuda,
        convert,
        cuda.tensor([[0.21, 0.12, 0.05]]),
        cuda.tensor([[0.08, 0.34, 0.79]]),
    )


@pytest.mark.parametrize("convert", [CCT_to_xy_CIE_D, CCT_to_xy_Kang2002])
def test_temperature_cuda_graph(cuda: ModuleType, convert: Callable) -> None:
    """Retain eager warnings and select the correct polynomial on replay."""

    with pytest.warns(ColourUsageWarning):
        convert(cuda.tensor([1000.0]))

    cold = 4500.0 if convert is CCT_to_xy_CIE_D else 1900.0
    _assert_replay(cuda, convert, cuda.tensor([cold]), cuda.tensor([8000.0]))


def test_planck_law_cuda_graph(cuda: ModuleType) -> None:
    """Validate eager wavelengths and isolate invalid radiances during replay."""

    query = cuda.tensor([413.25, 551.0, 700.0])
    updated = cuda.tensor([470.0, 612.5, 725.5])
    invalid = cuda.tensor([-1.0, 612.5, 0.0])

    def radiance(nm: Any) -> Any:
        return planck_law(nm * 1e-9, 6500)

    with pytest.raises(AssertionError, match="positive"):
        radiance(invalid)

    _assert_replay(cuda, radiance, query, updated)

    graph = cuda.cuda.CUDAGraph()
    with cuda.cuda.graph(graph):
        power = radiance(query)
    query.copy_(invalid)
    graph.replay()
    assert cuda.isnan(power[[0, 2]]).all()
    cuda.testing.assert_close(power[1], radiance(updated)[1])
