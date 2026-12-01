"""Minimal readers for the two encoded fields this project uses from a trajectory-store item.

    pathology tiles : a stream holds every tile of a patient as lossless JPEG-XL (uint8 RGB) in one byte buffer
                      `blob`, with per-tile `starts`, `lengths` and `shape` (C, H, W)
    extras          : a torch.save'd list of per-landmark dicts (targets live under ["target"]["survival"])
"""

import io

import imagecodecs
import numpy as np
import torch


def decode_tiles(stream):
    """uint8 tensor [n, C, H, W] for an encoded image stream (n may be 0)."""
    blob = stream["blob"].numpy()
    out = []
    for s, n, (c, h, w) in zip(stream["starts"].tolist(), stream["lengths"].tolist(), stream["shape"].tolist()):
        arr = np.asarray(imagecodecs.jpegxl_decode(blob[s:s + n].tobytes())).reshape(h, w, c)
        out.append(torch.from_numpy(arr.copy()).permute(2, 0, 1))
    return torch.stack(out) if out else torch.zeros(0, 3, 224, 224, dtype=torch.uint8)


def load_extras(raw):
    """Per-landmark list of dicts from the item's `extras` bytes."""
    return torch.load(io.BytesIO(raw), weights_only=False)
