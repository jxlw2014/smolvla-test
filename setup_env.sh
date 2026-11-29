#!/bin/bash
set -e

pip install -U "lerobot[smolvla]"
pip install -U "lerobot[dataset]"

apt install ffmpeg
