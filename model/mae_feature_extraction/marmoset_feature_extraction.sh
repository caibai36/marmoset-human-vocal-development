#!/bin/bash
# MAE features of marmoset calls. Input: a recording and the calls detected in it by
# ../marmoset_segmentation_classification (test/predicted/*.txt, Audacity label format).
set -euo pipefail
cd "$(dirname "$0")"
seg=../marmoset_segmentation_classification/test
python local/marmoset_data_prep.py --gpu 0 \
    --wav $seg/wav/jay_balanced.wav \
    --label $seg/predicted/jay_balanced.txt \
    --output exp/data/marmoset_call_jay_balanced_spec.npy

python local/riken_mae_pretrained_feature_extraction.py --gpu 0 \
    --input_file exp/data/marmoset_call_jay_balanced_spec.npy \
    --pretrained_path conf/model/mae_pretrained_model_epoch_400_base_48days.pt \
    --output_dir exp/mae_feat/marmoset_call_jay_balanced
