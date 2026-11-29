#!/bin/bash
set -e

N_GPUS=${1:-"1"}

torchrun --nproc_per_node=$N_GPUS train.py
