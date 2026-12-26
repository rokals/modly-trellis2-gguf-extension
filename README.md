# Trellis.2 GGUF — Modly Extension

Convert a single image into a 3D mesh in one pass, using the [Trellis.2 GGUF](https://huggingface.co/Aero-Ex/Trellis2-GGUF) model by Aero-Ex.

---

## Basic workflow

![Default workflow — image to mesh to textured mesh](docs/default-workflow.png)

The workflow above is the recommended starting point. It chains the two nodes back-to-back:

![Example output — generated mesh with texture](docs/generated.png)

1. **Generate Mesh** — takes an image and produces a geometry-only GLB
2. **Texture Mesh** — takes the same image and the generated mesh, and bakes textures onto it

---

### Several images

Both nodes have optional **Back**, **Left side** and **Right side** inputs (Modly 0.5.0 or later). Without them, the
model makes up what the front image does not show. Wire the same images to both nodes.

- Fill the inputs in order: a side image without a Back image would be taken for the back.
- **Left side** is the side where the character looks to the left of the picture.
- With no **Right side**, the left one is mirrored.
- An image with a transparent background is used as it is. Any other goes through the automatic background removal.
- Arms that reach out (T-pose) get their shape from the front image alone, so show the hands clearly there.

All images must match: same pose, same size in the frame, same lighting, plain background, camera at the same height
without perspective. The character must be taller than wide, because each image is scaled to fill the frame. The easiest way is to generate them side by side in one picture, then to cut it. Generation takes
about as many times longer as there are images: two for a back, four with the sides. Memory use stays the same.

### Match Colours

Trellis.2 paints a little darker and redder than the images. The Texture Mesh node looks at the result from the side of
each image, and applies to the whole texture the change of colour that brings both closest. It takes a few seconds and no
VRAM.

---

## Nodes

### Generate Mesh

| Parameter | Description | Default |
|---|---|---|
| `front` | Input image (any background — it will be removed) | — |
| `back`, `left side`, `right side` | Optional images of the other sides | — |
| `pipeline` | Quality preset: `fast` (512), `balanced` (1024), `high` (1024 cascade), `ultra` (1536 cascade) | `balanced` |
| `quantization` | GGUF quant level (Q4_K_M → Q8_0). Lower = less VRAM, less quality | `Q5_K_M` |
| `ss_steps` | Sparse-structure diffusion steps | `25` |
| `slat_steps` | Shape SLaT diffusion steps | `25` |
| `foreground_ratio` | How much of the frame the subject should fill (0–1) | `0.85` |
| `remesh_resolution` | Dual-contouring grid resolution for the output mesh | `256` |
| `seed` | Reproducibility seed | `0` |

**Output:** geometry GLB (no texture)

### Texture Mesh

| Parameter | Description | Default |
|---|---|---|
| `front` | Same input image used for generation | — |
| `mesh` | GLB mesh to texture (from Generate Mesh) | — |
| `back`, `left side`, `right side` | Optional images of the other sides | — |
| `mesh_front` | Which way the mesh faces, used only with several images | Generate Mesh's |
| `texture_resolution` | Texture map size in pixels | `1024` |
| `atlas_size` | UV atlas packing resolution | `2048` |
| `texture_steps` | Texture diffusion steps | `12` |
| `guidance_strength` | CFG guidance for texture diffusion | `3.0` |
| `foreground_ratio` | Should match the value used in Generate Mesh | `0.85` |
| `seed` | Reproducibility seed | `0` |

**Output:** textured GLB

---

## Download size

Each node downloads only what it uses:

| Node | Download |
|---|---|
| Generate Mesh | ~2.3 GB shared files + one quantization: Q4_K_M 2.4 GB · **Q5_K_M 2.9 GB (default)** · Q6_K 3.4 GB · Q8_0 4.3 GB |
| Texture Mesh | ~5.2 GB |

Installing both nodes with the default quantization takes about **10.4 GB**. Other quantizations can be added or removed one by one from the extension's panel on the Extensions page (Modly 0.4.3+).

---

## Model source

Weights: [Aero-Ex/Trellis2-GGUF](https://huggingface.co/Aero-Ex/Trellis2-GGUF) on HuggingFace
