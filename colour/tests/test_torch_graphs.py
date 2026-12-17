"""Verify PyTorch compilation and CUDA Graph replay on changing colour data."""

from __future__ import annotations

import typing

import pytest

from colour.algebra import sdiv
from colour.colorimetry import planck_law, sd_to_XYZ, wavelength_to_XYZ
from colour.models import XYZ_to_CAM02UCS, XYZ_to_CAM16UCS, XYZ_to_Lab, XYZ_to_xy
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


def _spectral_xyz(rgb: Any) -> Any:
    """Recover reflectances with the Gaussian basis and integrate them."""

    spectra = RGB_to_msds_Gaussian(rgb, as_array=True)
    return (
        sd_to_XYZ(spectra, shape=MSDS_GAUSSIAN_BASIS.shape, method="Integration") / 100
    )


def _blackbody_xy(nm: Any) -> Any:
    """Compute chromaticity from samples of a blackbody spectrum."""

    power = planck_law(nm * 1e-9, 6500)
    return XYZ_to_xy((wavelength_to_XYZ(nm) * power[:, None]).sum(0))


@pytest.mark.parametrize(
    ("convert", "samples"),
    [
        (
            lambda rgb: XYZ_to_CAM16UCS(_spectral_xyz(rgb)),
            [[0.2, 0.7, 0.5], [0.6, 0.2, 0.3]],
        ),
        (_blackbody_xy, [410.0, 560.5, 632.0]),
    ],
    ids=["spectral-cam16", "blackbody"],
)
def test_compile_cpu(xp: ModuleType, convert: Callable, samples: list) -> None:
    """Compare compiled forward and backward graphs with eager PyTorch."""

    if (
        xp.__name__ != "torch"
        or not hasattr(getattr(xp, "compiler", None), "nonstrict_trace")
        or xp.get_default_device().type != "cpu"
    ):
        pytest.skip("Requires PyTorch CPU with nonstrict_trace.")

    # Trace through the Array API dispatch without generating native code in CI.
    with caching_enable(False):
        traced = xp.compiler.nonstrict_trace(convert)
        compiled = xp.compile(lambda x: traced(x), fullgraph=True, backend="aot_eager")
        data = xp.tensor(samples)
        for batch in (data, data * 1.1):
            batch.requires_grad_()
            xp.testing.assert_close(
                _evaluate(xp, compiled, batch), _evaluate(xp, convert, batch)
            )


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


def test_spectral_lab_cuda_graph(cuda: ModuleType, float32: None) -> None:  # noqa: ARG001
    """Reuse the recovery basis, integration weights and float32 white point."""

    rgb = cuda.tensor([[0.1, 0.6, 0.3], [0.8, 0.2, 0.5]], dtype=cuda.float32)
    _assert_replay(cuda, lambda x: XYZ_to_Lab(_spectral_xyz(x)), rgb, rgb.flip(-1))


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


def test_wavelength_cuda_graph(cuda: ModuleType) -> None:
    """Validate eager queries and isolate invalid wavelengths during replay."""

    query = cuda.tensor([413.25, 551.0, 700.0])
    updated = cuda.tensor([470.0, 612.5, 725.5])
    invalid = cuda.tensor([-1.0, 612.5, 1000.0])

    def radiance(nm: Any) -> Any:
        return planck_law(nm * 1e-9, 6500)

    with pytest.raises(ValueError, match="domain"):
        wavelength_to_XYZ(invalid)
    with pytest.raises(AssertionError, match="positive"):
        radiance(invalid)

    _assert_replay(cuda, wavelength_to_XYZ, query, updated)
    _assert_replay(cuda, radiance, query, updated)

    graph = cuda.cuda.CUDAGraph()
    with cuda.cuda.graph(graph):
        xyz = wavelength_to_XYZ(query)
        power = radiance(query)
    query.copy_(invalid)
    graph.replay()
    assert cuda.isnan(xyz[[0, 2]]).all()
    assert cuda.isnan(power[0])
    cuda.testing.assert_close(xyz[1], wavelength_to_XYZ(updated)[1])
    cuda.testing.assert_close(power[1:], radiance(invalid[1:]))
