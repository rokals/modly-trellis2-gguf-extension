"""Gives the texture the colours of the images.

Trellis.2 paints everything a little darker and redder than the images. The object is seen from the side of each image,
then the change of colour that brings one picture closest to the other is applied to the whole texture. Shapes do not
match exactly, so only blurred pictures are compared, and what disagrees with the rest hardly counts.
"""
import numpy as np
from PIL import Image

SIZE = 320                 # of the pictures that are compared
BLUR = 3
LIMIT = 25.0               # largest change of a colour, in CIE Lab units
FORWARD = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) / [[0.9505], [1], [1.089]]


def to_lab(colour):
    colour = np.asarray(colour, np.float32) / 255
    linear = np.where(colour > 0.04045, ((colour + 0.055) / 1.055) ** 2.4, colour / 12.92)
    xyz = linear @ FORWARD.T.astype(np.float32)
    curve = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * curve[..., 1] - 16, 500 * (curve[..., 0] - curve[..., 1]),
                     200 * (curve[..., 1] - curve[..., 2])], axis=-1)


def to_rgb(lab):
    y = (lab[..., 0] + 16) / 116
    curve = np.stack([y + lab[..., 1] / 500, y, y - lab[..., 2] / 200], axis=-1)
    xyz = np.where(curve > 0.206893, curve ** 3, (curve - 16 / 116) / 7.787)
    linear = np.clip(xyz @ np.linalg.inv(FORWARD).T.astype(np.float32), 0, 1)
    colour = np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, 12.92 * linear)
    return np.clip(np.round(colour * 255), 0, 255).astype(np.uint8)


def turn(points, view, front):
    """The object as seen in an image: X to the right, Y up, Z towards the eye. front is the sign of Z on its front."""
    x, y, z = points.T
    x, z = x * front, z * front                       # now the front is +Z, and the left of the character +X
    return np.column_stack([(x, y, z), (-x, y, -z), (-z, y, x), (z, y, -x)][view])


def sample(mesh, texture, count=1_500_000):
    """Points spread on the surface, with their colours."""
    corners = np.asarray(mesh.triangles)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    random = np.random.default_rng(0)
    chosen = np.searchsorted(np.cumsum(area) / area.sum(), random.random(count)).clip(max=len(area) - 1)
    a, b = random.random((2, count))
    over = a + b > 1
    a[over], b[over] = 1 - a[over], 1 - b[over]
    share = np.column_stack([1 - a - b, a, b])
    points = np.einsum("nk,nkj->nj", share, corners[chosen])
    uv = np.einsum("nk,nkj->nj", share, np.asarray(mesh.visual.uv)[np.asarray(mesh.faces)[chosen]]) % 1
    height, width = texture.shape[:2]
    return points, texture[((1 - uv[:, 1]) * (height - 1)).astype(int), (uv[:, 0] * (width - 1)).astype(int), :3]


def blurred(colour, mask):
    """Average colour around each pixel, without the background."""
    def soften(values):
        for axis in (0, 1):
            padded = np.pad(values, [(BLUR, BLUR) if number == axis else (0, 0) for number in range(values.ndim)])
            values = sum(np.roll(padded, step, axis) for step in range(-BLUR, BLUR + 1))
            values = np.take(values, np.arange(BLUR, values.shape[axis] - BLUR), axis)
        return values

    share = soften(mask.astype(np.float32))
    total = soften(colour.astype(np.float32) * mask[..., None])
    return total / np.maximum(share, 1)[..., None], mask & (share > 0.9 * (2 * BLUR + 1) ** 2)


def pairs(points, colours, view, image, front):
    """(colours of the texture, colours of the image) at the same places."""
    seen = turn(points, view, front)
    low, high = seen[:, :2].min(axis=0), seen[:, :2].max(axis=0)
    wide = max(8, round(SIZE * (high[0] - low[0]) / max(high[1] - low[1], 1e-9)))
    if wide > 4 * SIZE:
        return None
    column = ((seen[:, 0] - low[0]) / (high[0] - low[0]) * (wide - 1)).round().astype(int)
    row = ((high[1] - seen[:, 1]) / (high[1] - low[1]) * (SIZE - 1)).round().astype(int)
    order = np.argsort(seen[:, 2])                    # the closest point is written last
    drawn, there = np.zeros((SIZE, wide, 3), np.uint8), np.zeros((SIZE, wide), bool)
    drawn[row[order], column[order]] = colours[order]
    there[row, column] = True
    picture = np.asarray(image.convert("RGBA"))
    mask = picture[..., 3] > 200
    if mask.all():                                    # _preprocess() paints the background white
        mask = picture[..., :3].min(axis=2) < 250
    if mask.mean() < 0.01:
        return None
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    box = (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)
    small = np.asarray(Image.fromarray(picture[..., :3]).crop(box).resize((wide, SIZE), Image.BOX))
    inside = np.asarray(Image.fromarray(mask).convert("L").crop(box).resize((wide, SIZE), Image.BOX)) > 250
    first, sure = blurred(drawn, there)
    second, also = blurred(small, inside)
    sure &= also
    return to_lab(first[sure]), to_lab(second[sure])


def terms(lab):
    light, a, b = (np.asarray(lab, np.float64) / 100).T
    return np.column_stack([np.ones_like(light), light, a, b, light * light, light * a, light * b])


def find_change(before, after):
    """(coefficients of the change of colour, distance before, distance after)."""
    known, wanted, trust = terms(before), after - before, np.ones(len(before))
    keep = 0.004 * len(before) * np.diag([0.2, 1, 1, 1, 1, 1, 1])  # rare colours change little
    for _ in range(25):
        weighted = known * trust[:, None]
        change = np.linalg.solve(weighted.T @ known + keep, weighted.T @ wanted)
        gap = np.linalg.norm(known @ change - wanted, axis=1)
        trust = 1 / (1 + (gap / 6) ** 2)
    return change, float(np.median(np.linalg.norm(wanted, axis=1))), float(np.median(gap))


def apply_change(texture, change):
    result = texture.copy()
    for start in range(0, len(texture), 256):
        lab = to_lab(texture[start:start + 256, :, :3])
        move = (terms(lab.reshape(-1, 3)) @ change).reshape(lab.shape)
        size = np.linalg.norm(move, axis=-1, keepdims=True)
        move *= LIMIT / np.maximum(size, LIMIT)
        lab = lab + move
        lab[..., 0] = np.clip(lab[..., 0], 0, 100)
        result[start:start + 256, :, :3] = to_rgb(lab)
    return result


def match_colours(mesh, images, front=-1):
    """Corrects the texture of a mesh (Y up). images: front, then back, left side and right side if any.

    Returns (distance before, distance after), or None when there is nothing to compare or to gain.
    """
    material = mesh.visual.material
    texture = np.asarray(material.baseColorTexture)
    if texture.ndim != 3:
        return None
    points, colours = sample(mesh, texture)
    found = [pair for view, image in enumerate(images) if (pair := pairs(points, colours, view, image, front)) and len(pair[0]) > 500]
    if not found:
        return None
    before, after = (np.concatenate(side) for side in zip(*found))
    change, first, last = find_change(before, after)
    if last > 0.95 * first:
        return None
    material.baseColorTexture = Image.fromarray(apply_change(texture, change))
    return first, last
