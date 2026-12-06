# Staged vocal development under social co-adaptation in marmosets and humans — code

Code, trained models and source data for the paper.

The trained models and two test recordings (3.4 GB) are stored on
[Hugging Face](https://huggingface.co/wubin7416850/marmoset-human-vocal-development).
Before running the model examples, download them into `model/` with `./download_models.sh`,
or click the links below and place each file in the folder shown.

| File (link) | Folder |
|---|---|
| [mae_pretrained_model_epoch_400_base_48days.pt](https://huggingface.co/wubin7416850/marmoset-human-vocal-development/resolve/main/model/mae_feature_extraction/conf/model/mae_pretrained_model_epoch_400_base_48days.pt) (1.3 GB) | `model/mae_feature_extraction/conf/model/` |
| [mae_pretrained_model_best_sa.pt](https://huggingface.co/wubin7416850/marmoset-human-vocal-development/resolve/main/model/mae_feature_extraction/conf/model/mae_pretrained_model_best_sa.pt) (1.3 GB) | `model/mae_feature_extraction/conf/model/` |
| [RIKEN2024pretrained_b0family3010_mae_base_48days_best_dev.ckpt](https://huggingface.co/wubin7416850/marmoset-human-vocal-development/resolve/main/model/marmoset_segmentation_classification/conf/model/RIKEN2024pretrained_b0family3010_mae_base_48days_best_dev.ckpt) (690 MB) | `model/marmoset_segmentation_classification/conf/model/` |
| [jay_balanced.wav](https://huggingface.co/wubin7416850/marmoset-human-vocal-development/resolve/main/model/marmoset_segmentation_classification/test/wav/jay_balanced.wav) (115 MB) | `model/marmoset_segmentation_classification/test/wav/` |
| [nakanishi_balanced.wav](https://huggingface.co/wubin7416850/marmoset-human-vocal-development/resolve/main/model/marmoset_segmentation_classification/test/wav/nakanishi_balanced.wav) (58 MB) | `model/marmoset_segmentation_classification/test/wav/` |

```
figure/   Notebooks, scripts and source data that reproduce the main results (Figs. 2d–g, 3, 4; Extended Data Fig. 8a)
model/    Trained models with runnable examples (marmoset call detection; MAE feature extraction)
code/     Processing pipeline from raw recordings and MRI scans to the source data in figure/stat
env/      Software environment (versions of all packages and tools)
```

## Environment

Python 3.12 (PyTorch 2.2.2, torchaudio 2.2.2, transformers 4.45.2, scikit-learn 1.7.2) and
R 4.5.2 (lme4 1.1.38, emmeans 2.0.4). Full versions are in `env/environment.md`;
`env/requirements.txt` lists the packages needed for `figure/`. The model examples need a GPU
(an NVIDIA A100 was used) and the Hugging Face `facebook/vit-mae-base` configuration.
External tools used by `code/`: Kaldi, FreeSurfer 8.1.0, OpenJTalk (pyopenjtalk 0.4.1).

## 1. Main results (`figure/`)

Each notebook starts from the source data in `figure/stat/`, writes panels to `figure/out/`,
and checks its results against the values reported in the paper (notebooks print `OK`,
the scripts print `OK` or `matches`). The notebooks take about 1 min in total on a CPU.

| Notebook / script | Results | Methods |
|---|---|---|
| `fig2_dev_stages.ipynb` | Fig. 2d–g: marmoset stages, CH index, MCE, stage boundaries | 6.6 |
| `fig3_stage_alignment.ipynb` | Fig. 3a: human affective, verbal and MRI stage boundaries | 6.9, 6.11, 6.12 |
| `fig3b_verbal_topk.py` | Fig. 3b: verbal stage boundaries from the MAE t-SNE features of the top-k moras (k = 1–300; acoustic features only, counts only select the moras; Section 3.3) | 6.9 |
| `fig4_coadaptation.ipynb` | Fig. 4a–c, Extended Data Fig. 8a: co-adaptation distances, effect sizes, robustness | 6.13–6.15, 6.17 |
| `stage_permutation_test.py` | Permutation tests of the marmoset, human affective and human verbal stages (p-values, median null MCE) | 6.6.5 |
| `adaptation_lmm.R` | Co-adaptation linear mixed model with infant-level cluster bootstrap (Section 4.1) | 6.16 |
| `adaptation_lmm_siblings.R` | Co-adaptation LMM with sibling / shared-parent random effects | 6.16 |

```bash
cd figure
jupyter nbconvert --to notebook --execute --inplace fig2_dev_stages.ipynb   # likewise fig3, fig4
python fig3b_verbal_topk.py        # about 3 min
python stage_permutation_test.py   # about 3 min
Rscript adaptation_lmm.R           # several hours for 500 bootstrap replicates (set N_BOOT for a quick test)
Rscript adaptation_lmm_siblings.R  # about 3 min
```

Source data (`figure/stat/`):

| File | Content |
|---|---|
| `marmoset_infant_family{A..F}.csv` | Daily behavior vectors: count ratios and mean MAE t-SNE features of the top-5 call types |
| `human_affective_infant{1..5}.csv` | Monthly behavior vectors of crying, fussing and laughter |
| `human_verbal_infant{1..5}.csv` | Monthly behavior vectors of the 12 most frequent infant moras |
| `human_verbal_all_moras_infant{1..5}.csv` | Monthly count and mean MAE t-SNE feature of every infant mora (Fig. 3b) |
| `mri_ours_t1_vocal_circuit.csv` | Monthly LMM-fitted volumes of six vocal circuits (52 participants, 117 T1 scans) |
| `mri_bethlehem2022_gamlss.csv`, `mri_turesky2025_t1_diff.csv` | Monthly brain measures from published growth models |
| `coadaptation_events.csv` | One row per contingent turn-taking event and vocal type: baseline and response distances in MAE t-SNE, PCA and UMAP spaces (Euclidean and cosine) |
| `ntt_kana2phone.yaml`, `distinctive_feature.csv` | Mora-to-phoneme dictionary and phoneme-to-distinctive-feature mapping |

## 2. Trained models (`model/`)

**Marmoset call segmentation and classification** (`model/marmoset_segmentation_classification`,
Methods 6.4). MAE-based Transformer that detects and labels calls in long recordings.
`./run.sh` processes three test recordings of 8–10 min (`test/wav`): an independent test set
recorded under the study conditions (`jay_balanced`), and two out-of-domain recordings
with different recording conditions (`nakanishi_balanced`) and heavy noise (`akiko_variant`).
Predictions are written to `exp/predicted/` in Audacity label format
(`begin_sec  end_sec  label`); `test/predicted` holds the expected output and
`test/annotated` the human annotations. Labels: tr trill, ph phee, ts tsik, pp peep, cr cry,
tw twitter, ct chatter, cp chirp, ok, ek, se see; `u-` marks uncertain calls (Methods 6.2).

**MAE feature extraction** (`model/mae_feature_extraction`, Methods 6.3, 6.6.2, 6.8).
Pretrained MAE encoders for marmoset (`conf/model/mae_pretrained_model_epoch_400_base_48days.pt`;
ImageNet + 48 days of family recordings) and human
(`conf/model/mae_pretrained_model_best_sa.pt`; ImageNet + infant 1's family recordings)
vocalizations. Each vocalization is represented by a 500-ms spectral segment centred on it
and encoded into a 768-dimensional feature.

```bash
./marmoset_feature_extraction.sh   # calls detected by the model above -> (624, 768) features
./human_feature_extraction.sh      # forced-aligned moras of a family recording -> (1742, 768) features
```

The example family recording for `human_feature_extraction.sh` (`data_example/`) will be
released after confirmation of the ethics approval for public sharing.

## 3. Processing pipeline (`code/`)

These scripts produced the source data from the raw recordings and MRI scans
(see Data availability). Shell recipes follow the Kaldi recipe layout: paths are relative
to the recipe root, with Python scripts under `local/` and configuration files under `conf/`;
`code/utils/parse_options.sh` is the Kaldi option parser used by the recipes.

| Step | Folder | Methods |
|---|---|---|
| Training and evaluation of the marmoset call detectors (model comparison on an 8/1/1-day split, `*_jay_half*`; deployed model on the 16-day set, `*_jay_family*`). `riken_*_train_v1.py` and `riken_*_test_v1.py` share the model code and run training and prediction, respectively | `0_marmoset_segmentation_classification` | 6.2, 6.4 |
| Detected calls → 500-ms spectral segments of family recordings | `1_marmoset_data_preprocessing` | 6.6.1 |
| Human recordings: kana → phoneme conversion, Kaldi forced alignment of moras and non-verbal units, spectral segments | `2_human_data_preprocessing` | 6.7, 6.8, 6.17 |
| MAE pretraining (75% masking, 400 epochs, ImageNet initialization) | `3_mae_pretraining` | 6.3 |
| MAE features → PCA (50), t-SNE (2) and UMAP (2) | `4_mae_feature_extraction` (encoder: `model/mae_feature_extraction/local`) | 6.6.2, 6.15 |
| Infant FreeSurfer segmentation, aggregation into six vocal circuits (`affective_vocalization_freesurfer_dk_atlas.csv`), spline LMMs and fitted growth curves | `5_human_mri` | 6.10, 6.11 |
| Caller identification (infant vs. adult): training data from cry neighbours and adult-only recordings, data division, MAE-Transformer training and inference | `6_marmoset_speaker_identification` | 6.5 |
