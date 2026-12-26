"""The background of the images: _preprocess() of generator.py, without the rest of the module."""
import ast
import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SOURCE = (Path(__file__).parent.parent / "generator.py").read_text(encoding="utf-8")
WANTED = {"_is_cut_out", "_preprocess", "_resize_foreground"}
SKIN = (235, 155, 104)


@pytest.fixture
def tool(monkeypatch):
    """(generator with these methods only, list of the images that rembg received)."""
    methods = [item for node in ast.parse(SOURCE).body if isinstance(node, ast.ClassDef)
               for item in node.body if isinstance(item, ast.FunctionDef) and item.name in WANTED]
    assert {item.name for item in methods} == WANTED
    holder = ast.ClassDef(name="Tool", bases=[], keywords=[], body=methods, decorator_list=[], type_params=[])
    space = {"io": io}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[holder], type_ignores=[])), "generator.py", "exec"), space)
    seen = []

    def remove(image, session=None):
        seen.append(image)
        result = np.array(image)
        result[..., 3] = np.where(np.abs(result[..., :3].astype(int) - SKIN).max(axis=2) < 9, 255, 0)
        return Image.fromarray(result)

    monkeypatch.setitem(sys.modules, "rembg", types.SimpleNamespace(new_session=lambda *a, **k: None, remove=remove))
    return space["Tool"](), seen


def picture(background):
    """A body with its arms out, of the colour of the skin."""
    pixels = np.full((200, 200, 4), background, np.uint8)
    pixels[20:180, 85:115] = pixels[60:70, 20:180] = (*SKIN, 255)
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, "PNG")
    return file.getvalue()


def test_transparent_background_is_kept(tool):
    generator, seen = tool
    result = np.asarray(generator._preprocess(picture((*SKIN, 0)), 1.0))
    assert not seen
    body = result.min(axis=2) < 250
    assert np.ptp(np.flatnonzero(body.any(axis=0))) > 190          # the arms are whole
    assert body.mean() < 0.35 and (result[0, 0] == 255).all()


@pytest.mark.parametrize("background", [(200, 220, 255, 255), (200, 220, 255, 254)])
def test_plain_background_is_removed(tool, background):
    generator, seen = tool
    result = np.asarray(generator._preprocess(picture(background), 1.0))
    assert len(seen) == 1 and (result[0, 0] == 255).all()
