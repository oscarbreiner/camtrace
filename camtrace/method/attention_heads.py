"""The attention heads that CamTrace reads in each generator, found with `select_attention_heads.py`."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionHeads:
    heads: tuple           # the 8 stage-2 cross-attention heads, as block * heads per block + head
    steps: tuple           # the 4 flow steps, counted from 1
    patch_grid: int = 37   # image patches per side of the crop


ATTENTION_HEADS = {
    "sam3d": AttentionHeads((185, 174, 206, 158, 141, 263, 186, 245), (1, 5, 9, 13)),
    "trellis": AttentionHeads((148, 124, 116, 156, 176, 149, 127, 12), (1, 10, 16, 19)),
    "trellis2": AttentionHeads((29, 132, 92, 71, 23, 128, 27, 3), (1, 5, 8, 10), patch_grid=32),
    "amodal3r": AttentionHeads((124, 116, 148, 156, 149, 176, 48, 54), (1, 5, 8, 10)),
    "hi3dgen": AttentionHeads((124, 116, 148, 156, 149, 176, 127, 210), (1, 3, 4, 5)),
}
