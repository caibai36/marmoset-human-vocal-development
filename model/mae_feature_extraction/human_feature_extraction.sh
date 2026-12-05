#!/bin/bash
# MAE features of human vocal units (moras and non-verbal units) from a family recording
# with forced-aligned unit boundaries (Audacity label format).
set -euo pipefail
cd "$(dirname "$0")"
python local/human_data_prep.py --gpu 0 \
    --wav data_example/human_vocal_ma025_4.wav \
    --label data_example/human_vocal_ma025_4.txt \
    --output exp/data/human_vocal_ma025_4_spec.npy

python local/riken_mae_pretrained_feature_extraction.py --gpu 0 \
    --input_file exp/data/human_vocal_ma025_4_spec.npy \
    --pretrained_path conf/model/mae_pretrained_model_best_sa.pt \
    --output_dir exp/mae_feat/human_vocal_ma025_4
