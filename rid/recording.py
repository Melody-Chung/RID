"""Result storage (NPZ) and GIF helpers shared by the pi0 experiments."""

import json
import os

import numpy as np


class Store:
    def __init__(self):
        self.states, self.cases, self.roundtrips = {}, {}, {}

    @staticmethod
    def _add(d, **kw):
        for k, v in kw.items():
            d.setdefault(k, []).append(v)

    def state(self, **kw):
        self._add(self.states, **kw)
        return len(self.states["t"]) - 1

    def case(self, **kw):
        self._add(self.cases, **kw)

    def roundtrip(self, **kw):
        self._add(self.roundtrips, **kw)

    def save(self, path, meta):
        arrs = {f"s_{k}": np.asarray(v) for k, v in self.states.items()}
        arrs.update({f"c_{k}": np.asarray(v) for k, v in self.cases.items()})
        arrs.update({f"r_{k}": np.asarray(v) for k, v in self.roundtrips.items()})
        arrs["meta_json"] = np.asarray(json.dumps(meta))
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, path)


def _small_image(img, size=128):
    from PIL import Image
    return np.asarray(Image.fromarray(np.asarray(img, np.uint8)).resize((size, size)), np.uint8)


def _write_video(path, panels, fps=10):
    """panels: list of frame lists (one per branch) -> side-by-side mp4/gif."""
    T = max(len(p) for p in panels)
    frames = []
    for t in range(T):
        row = [_small_image(p[min(t, len(p) - 1)]) for p in panels]
        frames.append(np.concatenate(row, axis=1))
    try:
        import imageio
        imageio.mimsave(path, frames, fps=fps)
    except Exception as e:  # noqa: BLE001
        print(f"[video] skipped {path}: {e}")
