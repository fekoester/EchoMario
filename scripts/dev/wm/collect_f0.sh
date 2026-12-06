#!/bin/bash
# World-model data for fold 0: branches on the training levels until $1 (HH:MM), then on the held-out levels until
# $2 (only for the transfer check, never for training).
cd "$(dirname "$0")/../../.." || exit 1
export PYTHONPATH=scripts
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part train --workers 15 --until "$1" 2>&1 | tee runs/smw/wm_collect_train.log
.venv/bin/python -W ignore scripts/smw_wm_collect.py --fold 0 --part test --workers 15 --until "$2" 2>&1 | tee runs/smw/wm_collect_test.log
echo "COLLECT DONE"
