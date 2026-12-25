"""python -m pytest tests: needs PyTorch only, the engine's sampler is replaced by its base class."""
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import front_back  # noqa: E402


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
    with front_back.front_and_back(front):
        out = Sampler()._inference_model(lambda x, t, cond: x + cond.mean(), x, 0.5, FRONT_THEN_BACK)
    first, last = out[0, 0, :, 0, :], out[0, 0, :, -1, :]
    ahead, behind = (first, last) if front < 0 else (last, first)
    assert ahead.max() < 0.02 and behind.min() > 0.98


def test_sparse_uses_the_thickness_of_the_object():
    # A thin object in the middle of a large grid.
    depth = torch.arange(28, 37)
    coords = torch.stack([torch.zeros(9), torch.arange(9), depth, torch.arange(9)], dim=1).int()
    with front_back.front_and_back(-1):
        out = Sampler()._inference_model(lambda x, t, cond: x.replace(x.feats + cond.mean()), Sparse(coords, torch.zeros(9, 3)),
                                         0.5, FRONT_THEN_BACK).feats[:, 0]
    assert out[0] < 0.01 and abs(out[4] - 0.5) < 1e-6 and out[-1] > 0.99
    assert (out.diff() > 0).all()


def test_empty_conditioning_runs_once_and_sampler_is_restored():
    calls = []
    original = Sampler._inference_model
    with pytest.raises(ZeroDivisionError):
        with front_back.front_and_back(-1):
            Sampler()._inference_model(lambda x, t, cond: calls.append(cond) or x, torch.zeros(1, 1, 4, 4, 4), 0.5,
                                       torch.zeros(1, 10, 8))
            1 / 0
    assert len(calls) == 1 and calls[0].shape == (1, 5, 8)
    assert Sampler._inference_model is original
