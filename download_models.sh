#!/usr/bin/env bash
# Download the trained models and test recordings (3.4 GB) into model/.
# Run from the repository root:  ./download_models.sh
set -euo pipefail
URL=https://huggingface.co/wubin7416850/marmoset-human-vocal-development/resolve/main
FILES=(
  model/mae_feature_extraction/conf/model/mae_pretrained_model_epoch_400_base_48days.pt
  model/mae_feature_extraction/conf/model/mae_pretrained_model_best_sa.pt
  model/marmoset_segmentation_classification/conf/model/RIKEN2024pretrained_b0family3010_mae_base_48days_best_dev.ckpt
  model/marmoset_segmentation_classification/test/wav/jay_balanced.wav
  model/marmoset_segmentation_classification/test/wav/nakanishi_balanced.wav
)
for f in "${FILES[@]}"; do
  echo "$f"
  curl -fL --create-dirs -o "$f" "$URL/$f"
done
