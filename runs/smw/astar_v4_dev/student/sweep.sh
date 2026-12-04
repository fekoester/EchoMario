#!/bin/bash
# CNN size / regularisation sweep on the dev data (pick by mean inner validation quality)
cd /home/felix/Work/EchoMario/scripts
P="env -u HSA_OVERRIDE_GFX_VERSION $HOME/venvs/rocm/bin/python smw_cnn_train.py --data ../runs/smw/astar_v4_dev/data --epochs 30"
$P --width 32 --hidden 128 --dropout 0.5 --wd 1e-3 --tag sw_small
$P --width 64 --hidden 256 --dropout 0.5 --wd 1e-2 --tag sw_reg
$P --width 16 --hidden 64 --dropout 0.3 --wd 1e-3 --tag sw_tiny
$P --width 64 --hidden 256 --dropout 0.2 --wd 1e-4 --lr 3e-4 --tag sw_slow
