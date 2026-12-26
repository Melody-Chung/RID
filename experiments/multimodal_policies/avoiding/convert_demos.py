"""D3IL Avoiding demonstrations (96 pickle files) -> one npz with the desired and the current hand position of every step.

    python -m experiments.multimodal_policies.avoiding.convert_demos --src .local/data/d3il/avoiding/data

The files are pickles, so they are read with an unpickler that can only build numpy arrays."""

import argparse
import pickle
from pathlib import Path

import numpy as np

from experiments.multimodal_policies.avoiding.data import RAW

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
           ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
        return super().find_class(module, name)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True, help="folder with env_*.pkl")
    p.add_argument("--out", type=Path, default=RAW)
    a = p.parse_args(argv)
    arrays = {}
    for f in sorted(a.src.glob("env_*.pkl")):
        with open(f, "rb") as h:
            robot = ArraysOnly(h).load()["robot"]
        arrays[f"{f.stem}/des"], arrays[f"{f.stem}/cur"] = np.asarray(robot["des_c_pos"]), np.asarray(robot["c_pos"])
    if not arrays:
        raise SystemExit(f"no env_*.pkl in {a.src}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **arrays)
    print(f"{len(arrays) // 2} demonstrations -> {a.out}")


if __name__ == "__main__":
    main()
