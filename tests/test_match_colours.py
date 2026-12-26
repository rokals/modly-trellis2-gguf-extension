"""python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import match_colours as colours  # noqa: E402

SKIN, SHIRT, VEST, SHOES = (225, 170, 135), (215, 195, 160), (80, 85, 45), (110, 65, 45)
STRIPES = (SKIN, SHIRT, VEST, SHOES)


def figure(tint=lambda colour: colour):
    """A block with a stripe of each colour from top to bottom, and a blue back when seen from -Z."""
    mesh = trimesh.creation.box((1, 2, 0.6)).subdivide().subdivide().subdivide()
    mesh.unmerge_vertices()
    picture = np.zeros((256, 256, 3), np.uint8)
    for number, colour in enumerate(STRIPES):
        picture[64 * number:64 * number + 64] = tint(np.array(colour, float)).clip(0, 255)
    x, y, _ = mesh.vertices.T
    uv = np.column_stack([x + 0.5, y / 2 + 0.5])
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(picture))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return mesh


def image(white):
    picture = np.full((300, 300, 4), (255, 255, 255, 255 if white else 0), np.uint8)
    for number, colour in enumerate(STRIPES):
        picture[50 + 50 * number:100 + 50 * number, 100:200] = (*colour, 255)
    return Image.fromarray(picture).convert("RGB" if white else "RGBA")


def middle(mesh, number):
    return np.asarray(mesh.visual.material.baseColorTexture)[64 * number + 32, 128, :3].astype(int)


@pytest.mark.parametrize("white", [True, False])
@pytest.mark.parametrize("count", [1, 4])
def test_brings_the_colours_back(white, count):
    mesh = figure(lambda colour: colour * (0.9, 0.72, 0.68))
    views = [image(white)] + [image(white)] * (count - 1)
    before, after = colours.match_colours(mesh, views)
    assert after < 0.35 * before
    for number, colour in enumerate(STRIPES):
        assert np.abs(middle(mesh, number) - colour).max() < 22, (middle(mesh, number), colour)


def test_leaves_good_colours_alone():
    mesh = figure()
    colours.match_colours(mesh, [image(True)])
    for number, colour in enumerate(STRIPES):
        assert np.abs(middle(mesh, number) - colour).max() <= 3


def test_colour_space_there_and_back():
    values = np.random.default_rng(0).integers(0, 256, (500, 3)).astype(np.uint8)
    assert np.abs(colours.to_rgb(colours.to_lab(values)).astype(int) - values).max() <= 1


@pytest.mark.parametrize("front", [-1, 1])
def test_sides(front):
    """The nose is at the front, the left hand on the left of the character. Images show them where they should be."""
    nose, left = np.array([[0, 0, front * 1.0]]), np.array([[front * 1.0, 0, 0]])
    assert colours.turn(nose, 0, front)[0, 2] > 0 > colours.turn(nose, 1, front)[0, 2]
    assert colours.turn(left, 0, front)[0, 0] > 0 > colours.turn(left, 1, front)[0, 0]
    assert colours.turn(left, 2, front)[0, 2] > 0 and colours.turn(nose, 2, front)[0, 0] < 0  # nose to the left
    assert colours.turn(left, 3, front)[0, 2] < 0 and colours.turn(nose, 3, front)[0, 0] > 0
