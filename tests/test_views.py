"""python -m pytest tests: needs PyTorch only, the engine's sampler is replaced by its base class."""
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import views  # noqa: E402


class Sampler:
    def _inference_model(self, model, x_t, t, cond=None, **kwargs):
        return model(x_t, t, cond, **kwargs)


class Sparse:
    def __init__(self, coords, feats):
        self.coords, self.feats = coords, feats

    def replace(self, feats):
        return Sparse(self.coords, feats)


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    for name in ("trellis2_gguf", "trellis2_gguf.pipelines", "trellis2_gguf.pipelines.samplers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = types.ModuleType("trellis2_gguf.pipelines.samplers.flow_euler")
    module.FlowEulerSampler = Sampler
    monkeypatch.setitem(sys.modules, module.__name__, module)


FRONT_THEN_BACK = torch.cat([torch.zeros(1, 5, 8), torch.ones(1, 5, 8)], dim=1)


@pytest.mark.parametrize("front", [-1, 1])
def test_dense(front):
    x = torch.zeros(1, 4, 16, 16, 16)
    with views.views(2, front):
        out = Sampler()._inference_model(lambda x, t, cond: x + cond.mean(), x, 0.5, FRONT_THEN_BACK)
    assert out.shape == x.shape
    first, last = out[0, 0, :, 0, :], out[0, 0, :, -1, :]
    ahead, behind = (first, last) if front < 0 else (last, first)
    assert ahead.max() < 0.02 and behind.min() > 0.98


def test_sparse_uses_the_thickness_of_the_object():
    # A thin object in the middle of a large grid.
    depth = torch.arange(28, 37)
    coords = torch.stack([torch.zeros(9), torch.arange(9), depth, torch.arange(9)], dim=1).int()
    with views.views(2, -1):
        out = Sampler()._inference_model(lambda x, t, cond: x.replace(x.feats + cond.mean()), Sparse(coords, torch.zeros(9, 3)),
                                         0.5, FRONT_THEN_BACK).feats[:, 0]
    assert out[0] < 0.01 and abs(out[4] - 0.5) < 1e-6 and out[-1] > 0.99
    assert (out.diff() > 0).all()


def test_empty_conditioning_runs_once_and_sampler_is_restored():
    calls = []
    original = Sampler._inference_model
    with pytest.raises(ZeroDivisionError):
        with views.views(2, -1):
            Sampler()._inference_model(lambda x, t, cond: calls.append(cond) or x, torch.zeros(1, 1, 4, 4, 4), 0.5,
                                       torch.zeros(1, 10, 8))
            1 / 0
    assert len(calls) == 1 and calls[0].shape == (1, 5, 8)
    assert Sampler._inference_model is original


# A character that looks towards -Y or +Y, with Z up: where is its left hand?
@pytest.mark.parametrize("front, left", [(-1, 1), (1, -1)])
def test_four_images(front, left):
    coords = torch.tensor([[0, x, y, 5] for x in range(11) for y in range(11)])
    cond = torch.cat([torch.full((1, 5, 8), float(number)) for number in range(4)], dim=1)
    seen = []

    def model(x, t, cond):
        seen.append(cond.mean().item())
        return x.replace(torch.eye(4)[int(cond.mean())].repeat(len(coords), 1))

    with views.views(4, front):
        out = Sampler()._inference_model(model, Sparse(coords, torch.zeros(121, 4)), 0.5, cond).feats
    assert seen == [0, 1, 2, 3]
    assert torch.allclose(out.sum(dim=1), torch.ones(121))
    grid = out.reshape(11, 11, 4)
    at = lambda sign: 10 if sign > 0 else 0
    assert grid[5, at(front)].argmax() == 0 and grid[5, at(-front)].argmax() == 1
    assert grid[at(left), 5].argmax() == 2 and grid[at(-left), 5].argmax() == 3
    assert min(grid[5, at(front), 0], grid[at(left), 5, 2]) > 0.95
    assert torch.allclose(grid[5, 5], torch.full((4,), 0.25))
