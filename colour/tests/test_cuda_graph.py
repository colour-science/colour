"""Verify PyTorch CUDA Graph replay on changing colour data."""

from __future__ import annotations

import typing

import pytest

from colour.algebra import sdiv
from colour.colorimetry import (
    SpectralShape,
    msds_to_XYZ,
    planck_law,
    sd_to_XYZ,
    wavelength_to_XYZ,
)
from colour.models import XYZ_to_CAM02UCS, XYZ_to_CAM16UCS, XYZ_to_Lab
from colour.recovery import RGB_to_msds_Gaussian, RGB_to_msds_Smits1999
from colour.temperature import CCT_to_xy_CIE_D, CCT_to_xy_Kang2002
from colour.utilities import ColourUsageWarning

if typing.TYPE_CHECKING:
    from colour.hints import Any, Callable, ModuleType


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

    def evaluate(data: Any) -> tuple:
        result = function(data)
        if not data.requires_grad:
            return (result,)

        return result, *torch.autograd.grad(result.square().sum(), data)

    for gradients in (False, True):
        data = first.clone().requires_grad_(gradients)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                evaluate(data)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = evaluate(data)

        for batch in (second, first):
            with torch.no_grad():
                data.copy_(batch)
            graph.replay()
            torch.testing.assert_close(captured, evaluate(data), equal_nan=True)


def test_sdiv_cuda_graph(cuda: ModuleType) -> None:
    """Change which denominators need safe division between replays."""

    _assert_replay(
        cuda,
        lambda pair: sdiv(pair[0], pair[1]),
        cuda.tensor([[1.0, 0.0], [0.5, 0.0]]),
        cuda.tensor([[3.0, 4.0], [0.0, 2.0]]),
    )


def test_spectral_integration_cuda_graph(cuda: ModuleType) -> None:
    """Reuse fixed weights while changing the reflectances in a CUDA Graph."""

    shape = SpectralShape(360, 780, 10)
    spectra = cuda.linspace(0.1, 0.9, 2 * len(shape.wavelengths)).reshape(2, -1)
    _assert_replay(
        cuda,
        lambda sd: sd_to_XYZ(sd, method="Integration", shape=shape),
        spectra[0],
        spectra[1],
    )
    _assert_replay(
        cuda,
        lambda data: msds_to_XYZ(data, method="Integration", shape=shape),
        spectra,
        1 - spectra,
    )


@pytest.mark.usefixtures("float32")
def test_spectral_lab_cuda_graph(cuda: ModuleType) -> None:
    """Promote the float32 white point as well as the integration table."""

    shape = SpectralShape(360, 780, 10)
    spectra = cuda.linspace(0.1, 0.9, len(shape.wavelengths), dtype=cuda.float32)

    def convert(sd: Any) -> Any:
        return XYZ_to_Lab(sd_to_XYZ(sd, method="Integration", shape=shape) / 100)

    _assert_replay(cuda, convert, spectra, 1 - spectra)


@pytest.mark.parametrize("recover", [RGB_to_msds_Smits1999, RGB_to_msds_Gaussian])
def test_spectral_recovery_cuda_graph(cuda: ModuleType, recover: Callable) -> None:
    """Reuse the basis while switching the minimum and maximum RGB channels."""

    _assert_replay(
        cuda,
        lambda rgb: recover(rgb, as_array=True),
        cuda.tensor([[0.1, 0.6, 0.3]]),
        cuda.tensor([[0.8, 0.2, 0.5]]),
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
