"""Front and back images for Trellis.2.

The pipeline accepts several images, but only appends their tokens: nothing tells the model which side each one shows.
Here every prediction is made once per image, then blended along the depth axis: the front image rules the front half
of the object, the back image the back half.

This is done under the samplers, so every quality preset keeps its own code path. trellis2_gguf has a run_multiview(),
which is not used: it blends along X or Z, whereas the depth axis is Y (Z is up, see _export_geometry), and its cascade
presets compute the high-resolution voxels without using them.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

DEPTH = 2         # of (batch, x, y, z) coordinates
SHARPNESS = 6.0   # 1 % of the other image is left on the outermost voxels


def back_weight(x_t, front: int) -> torch.Tensor:
    """Share of the back image for each voxel. front is the sign of the depth axis on the front of the object."""
    if hasattr(x_t, "coords"):
        depth = x_t.coords[:, DEPTH].float()
        low, high = depth.min(), depth.max()
        # Relative to the thickness of the object, which is often much smaller than the grid.
        depth = (2 * depth - low - high) / (high - low).clamp(min=1)
        shape = (-1, 1)
    else:
        size = x_t.shape[DEPTH + 1]
        # The object is not known yet: half of the grid stands for its thickness.
        depth = (torch.linspace(-1, 1, size, device=x_t.device) * 2).clamp(-1, 1)
        shape = (1, 1, 1, size, 1)
    return torch.sigmoid(-front * SHARPNESS * depth).reshape(shape)


@contextmanager
def front_and_back(front: int):
    """While active, conditionings made of two images are blended along the depth axis."""
    from trellis2_gguf.pipelines.samplers.flow_euler import FlowEulerSampler

    original = FlowEulerSampler._inference_model

    def blended(self, model, x_t, t, cond=None, **kwargs):
        first, second = cond.chunk(2, dim=1)
        ahead = original(self, model, x_t, t, first, **kwargs)
        if torch.equal(first, second):  # the empty conditioning of the guidance
            return ahead
        behind = original(self, model, x_t, t, second, **kwargs)
        if hasattr(ahead, "feats"):
            share = back_weight(x_t, front).to(ahead.feats.dtype)
            return ahead.replace(torch.lerp(ahead.feats, behind.feats, share))
        share = back_weight(x_t, front).to(ahead.dtype)
        return torch.lerp(ahead, behind, share.expand_as(ahead))

    FlowEulerSampler._inference_model = blended
    try:
        yield
    finally:
        FlowEulerSampler._inference_model = original
