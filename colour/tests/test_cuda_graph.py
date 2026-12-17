"""Verify PyTorch CUDA Graph replay on changing colour data."""

from __future__ import annotations

import typing

import pytest

from colour.algebra import sdiv
from colour.colorimetry import SpectralShape, msds_to_XYZ, sd_to_XYZ
from colour.recovery import RGB_to_msds_Gaussian, RGB_to_msds_Smits1999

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


@pytest.mark.parametrize("recover", [RGB_to_msds_Smits1999, RGB_to_msds_Gaussian])
def test_spectral_recovery_cuda_graph(cuda: ModuleType, recover: Callable) -> None:
    """Reuse the basis while switching the minimum and maximum RGB channels."""

    _assert_replay(
        cuda,
        lambda rgb: recover(rgb, as_array=True),
        cuda.tensor([[0.1, 0.6, 0.3]]),
        cuda.tensor([[0.8, 0.2, 0.5]]),
    )
