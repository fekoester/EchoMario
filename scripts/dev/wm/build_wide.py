#!/usr/bin/env python
"""Build the stitched wide terrain maps (smw_obj_train.wide_tiles, --wide-terrain) of all data files into the cache,
in parallel processes (CPU only, ~0.2 GB each).
    PYTHONPATH=scripts .venv/bin/python scripts/dev/wm/build_wide.py runs/smw/obj_f0 --procs 6
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def one(f: str) -> int:
    from smw_obj_train import wide_tiles  # noqa: PLC0415
    z = np.load(f)
    if 'obj_tgt' not in z.files:
        return 0
    root_obj = z['frame_obj'][z['ctx'][:, -1]]
    ok_b = root_obj >= 0
    uniq = np.unique(root_obj[ok_b])
    return len(wide_tiles(Path(f), z, uniq, root_obj, ok_b))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('data')
    p.add_argument('--procs', type=int, default=6)
    a = p.parse_args()
    files = sorted(str(f) for part in ('train', 'test') for f in Path(a.data, part).glob('*.npz') if f.stat().st_size)
    t0, n = time.time(), 0
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, files, chunksize=4)):
            n += r
            if i % 50 == 0 or i == len(files) - 1:
                print(f'{i + 1}/{len(files)} files, {n} maps, {time.time() - t0:.0f} s', flush=True)
    sys.exit(0)


if __name__ == '__main__':
    main()
