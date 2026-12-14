#!/usr/bin/env python
"""Export the "unknown territory" tables (2026-12-14): which sprite / extended / cluster types and tile ids are rare in
the world model's training recordings (< 2000 frames or on < 2 training levels), minus what the agent met >= 300 frames
in its own recordings. smw_wm_play.py --unk-luts / brain_record.py --unk-luts read them, so a pretrained model plays
with the hazard without the training data.

    PYTHONPATH=scripts:scripts/dev/wm .venv/bin/python scripts/dev/wm/export_unk_luts.py --out unk_base.npz
    ... --own runs/smw/attempts/own/r1,runs/smw/attempts/own/r2,... --out unk_after5.npz
"""
from __future__ import annotations

import argparse

import numpy as np
from smw_wm_play import novelty_rule


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='runs/smw/obj_misc/train')
    p.add_argument('--own', default='')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    _, rare = novelty_rule(a.train, own_dirs=tuple(x for x in a.own.split(',') if x), luts=True)
    np.savez_compressed(a.out, **{k: np.asarray(v, bool) for k, v in rare.items()})
    print(a.out, {k: int(np.asarray(v).sum()) for k, v in rare.items()})


if __name__ == '__main__':
    main()
