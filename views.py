"""Front, back and side images for Trellis.2.

The pipeline accepts several images, but only appends their tokens: nothing tells the model which side each one shows.
Here every prediction is made once per image, then blended by position: the front image rules the front of the object,
the back image the back, the side images the sides.

This is done under the samplers, so every quality preset keeps its own code path. trellis2_gguf has a run_multiview(),
which is not used: it blends along X or Z, whereas the depth axis is Y (Z is up, see _export_geometry), and its cascade
presets compute the high-resolution voxels without using them.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

WIDTH, DEPTH = 1, 2   # of (batch, x, y, z) coordinates
SHARPNESS = 4.0


def directions(count: int, front: int) -> list[tuple[int, int]]:
    """(x, y) side of the object shown by each image: front, back, left of the character, right of the character.

    front is the sign of the depth axis on the front of the object. Up is Z: a character that looks towards -Y has its
    left hand at +X.
    """
    return [(0, front), (0, -front), (-front, 0), (front, 0)][:count]


def shares(x_t, count: int, front: int) -> list[torch.Tensor]:
    """Share of each image for each voxel. They add up to 1."""
    if hasattr(x_t, "coords"):
        # Relative to the size of the object, which is often much smaller than the grid.
        def place(axis):
            values = x_t.coords[:, axis].float()
            low, high = values.min(), values.max()
            return ((2 * values - low - high) / (high - low).clamp(min=1))[:, None]
    else:
        # The object is not known yet: half of the grid stands for its size.
        def place(axis):
            size = x_t.shape[axis + 1]
            shape = [1] * 5
            shape[axis + 1] = size
            return (torch.linspace(-1, 1, size, device=x_t.device) * 2).clamp(-1, 1).reshape(shape)
    across, depth = place(WIDTH), place(DEPTH)
    scores = [SHARPNESS * (x * across + y * depth) for x, y in directions(count, front)]
    return list(torch.stack(torch.broadcast_tensors(*scores)).softmax(dim=0))


@contextmanager
def views(count: int, front: int):
    """While active, conditionings made of count images are blended by position."""
    from trellis2_gguf.pipelines.samplers.flow_euler import FlowEulerSampler

    original = FlowEulerSampler._inference_model

    def blended(self, model, x_t, t, cond=None, **kwargs):
        parts = cond.chunk(count, dim=1)
        first = original(self, model, x_t, t, parts[0], **kwargs)
        if all(torch.equal(parts[0], part) for part in parts[1:]):  # the empty conditioning of the guidance
            return first
        weights = shares(x_t, count, front)
        sparse = hasattr(first, "feats")
        total = 0
        # One prediction at a time: more images take more time, not more memory.
        for number, weight in enumerate(weights):
            guess = first if number == 0 else original(self, model, x_t, t, parts[number], **kwargs)
            values = guess.feats if sparse else guess
            total = total + values * weight.to(values.dtype)
        return first.replace(total) if sparse else total

    FlowEulerSampler._inference_model = blended
    try:
        yield
    finally:
        FlowEulerSampler._inference_model = original
