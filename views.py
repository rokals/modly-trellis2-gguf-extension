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

import numpy as np
import torch

WIDTH, DEPTH = 1, 2   # of (batch, x, y, z) coordinates
SHARPNESS = 4.0
BINS = 128
THIN, THICK = 0.15, 0.40   # height of a column of the front image, compared with the highest one


def directions(count: int, front: int) -> list[tuple[int, int]]:
    """(x, y) side of the object shown by each image: front, back, left of the character, right of the character.

    front is the sign of the depth axis on the front of the object. Up is Z: a character that looks towards -Y has its
    left hand at +X.
    """
    return [(0, front), (0, -front), (-front, 0), (front, 0)][:count]


class Limbs:
    """Where the side images must not rule: arms that reach out are seen end-on there, hands included.

    Across the front image, from left to right, a column that crosses an arm alone is much lower than one that crosses
    the body. The end of a wide piece of furniture is as high as the rest, so its side images keep it.
    """

    def __init__(self, picture):
        mask = np.asarray(picture.convert("RGB")).min(axis=2) < 250   # _preprocess() paints the background white
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        if not len(rows):
            self.keep, self.width = torch.ones(BINS), 1.0
            return
        mask = mask[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
        self.width = mask.shape[1] / max(mask.shape)
        places = np.linspace(0, mask.shape[1] - 1, BINS)
        height = np.interp(places, np.arange(mask.shape[1]), mask.sum(axis=0))
        share = np.clip((height / height.max() - THIN) / (THICK - THIN), 0, 1)
        share = np.convolve(np.pad(share, 4, "edge"), np.ones(9) / 9, "valid")
        self.keep = torch.tensor(share * share * (3 - 2 * share), dtype=torch.float32)

    def __call__(self, right):
        """right: place in the front image, from -1 to 1 over the object."""
        spot = ((right.clamp(-1, 1) + 1) / 2 * (BINS - 1)).round().long()
        return self.keep.to(right.device)[spot]


def shares(x_t, count: int, front: int, limbs: Limbs | None = None, shape: bool = True) -> list[torch.Tensor]:
    """Share of each image for each voxel. They add up to 1.

    shape: the arms follow the front image alone, because the hands are never drawn at the very same place in the back
    image, and the average of two hands is a fist. For the colours, the back image keeps the back of the arms.
    """
    if hasattr(x_t, "coords"):
        # Relative to the size of the object, which is often much smaller than the grid.
        def place(axis):
            values = x_t.coords[:, axis].float()
            low, high = values.min(), values.max()
            return ((2 * values - low - high) / (high - low).clamp(min=1))[:, None]
        reach = place(WIDTH)
    else:
        # The object is not known yet: half of the grid stands for its size.
        def place(axis):
            size = x_t.shape[axis + 1]
            sizes = [1] * 5
            sizes[axis + 1] = size
            return torch.linspace(-1, 1, size, device=x_t.device).reshape(sizes)
        whole = place
        reach = whole(WIDTH) / (limbs.width if limbs else 1)

        def place(axis):
            return (whole(axis) * 2).clamp(-1, 1)
    across, depth = place(WIDTH), place(DEPTH)
    scores = [SHARPNESS * (x * across + y * depth) for x, y in directions(count, front)]
    parts = torch.stack(torch.broadcast_tensors(*scores)).softmax(dim=0)
    if limbs is not None and count > 1:
        keep = limbs(-front * reach)                  # the left hand of the character is on the right of the image
        parts = torch.cat([parts[:1 if shape else 2], parts[1 if shape else 2:] * keep])
        # An arm that is behind the middle of the body has nearly no share of the front image to start from.
        parts = torch.cat([parts[:1] + (1 - keep) * 1e-3, parts[1:]])
        parts = parts / parts.sum(dim=0)
    return list(parts)


@contextmanager
def views(images: list, front: int, shape: bool = True):
    """While active, conditionings made of these images are blended by position."""
    from trellis2_gguf.pipelines.samplers.flow_euler import FlowEulerSampler

    count, limbs = len(images), Limbs(images[0])
    original = FlowEulerSampler._inference_model

    def blended(self, model, x_t, t, cond=None, **kwargs):
        parts = cond.chunk(count, dim=1)
        first = original(self, model, x_t, t, parts[0], **kwargs)
        if all(torch.equal(parts[0], part) for part in parts[1:]):  # the empty conditioning of the guidance
            return first
        weights = shares(x_t, count, front, limbs, shape)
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
