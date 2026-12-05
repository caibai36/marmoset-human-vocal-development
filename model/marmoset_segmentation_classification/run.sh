#!/bin/bash
# Marmoset call segmentation and classification from raw long-duration recordings.
set -euo pipefail
cd "$(dirname "$0")"
eval_model=conf/model/RIKEN2024pretrained_b0family3010_mae_base_48days_best_dev.ckpt
for name in jay_balanced nakanishi_balanced akiko_variant; do
    python local/riken_mae_vit_audio2seg_highres_feat_batch_padding.py \
        --wav_file test/wav/$name.wav \
        --eval_model $eval_model \
        --out_seg_file exp/predicted/$name.txt
done
