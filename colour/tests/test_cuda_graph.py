"""Verify PyTorch CUDA Graph replay on changing colour data."""

from __future__ import annotations

import typing

import pytest

from colour.algebra import sdiv
from colour.models import XYZ_to_CAM02UCS, XYZ_to_CAM16UCS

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
            reference = batch.detach().requires_grad_(gradients)
            torch.testing.assert_close(captured, evaluate(reference), equal_nan=True)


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
