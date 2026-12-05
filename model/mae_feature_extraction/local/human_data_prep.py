#!/usr/bin/env python3
# coding: utf-8

"""
Human data preparation: WAV + Audacity label file -> spectrogram inputs for MAE.

For every annotated unit (e.g. a mora) in an Audacity label file, this script cuts a
fixed-length window (default 0.5 s) centred on the midpoint of the annotation,
computes a (257 x 256) dB linear power spectrogram at 16 kHz, and saves, for
--output <prefix>_spec.npy:

    <prefix>_spec.npy     float16 array, shape (N, 257, 256)
    <prefix>_label.npy    label strings, shape (N,)
    <prefix>_config.csv   one row per sample (file, times, label, ...)

Row i of all three files refers to the same annotation. The *_spec.npy file is the
input of the next step, local/riken_mae_pretrained_feature_extraction.py.

The settings reproduce code/2_human_data_preprocessing/3_feature_extraction/ntt_data_prep_mae_pretrained_batch_lin16k.py (used in
the paper for the NTT infant speech data). They differ from the marmoset recipe:
    audio resampled to 16 kHz (marmoset: 48 kHz)
    window = 0.5 s centred on the unit midpoint (= ext_cut_begin_sec/ext_cut_end_sec)
    start sample = floor(begin_sec * 16000)          (marmoset: round)
    n_fft = 512, hop = (8000 - 512) // 255 = 29, center=False
      -> 259 frames, of which the FIRST 256 are kept  (marmoset: exactly 256)
    power spectrogram -> AmplitudeToDB(), first channel only, float16.

Audacity label format (tab separated, one label per line, UTF-8):
    begin_sec <TAB> end_sec <TAB> label
    0.539000  1.209000  タ
    1.209000  1.734000  ロー
Lines starting with '\\' (spectral-selection lines written by Audacity) are ignored.

Usage:
    python local/human_data_prep.py \\
        --wav data_example/human_vocal_ma025_4.wav \\
        --label data_example/human_vocal_ma025_4.txt \\
        --output exp/data/human_vocal_ma025_4_spec.npy --gpu 0

    # next step: MAE feature extraction
    python local/riken_mae_pretrained_feature_extraction.py --gpu 0 \\
        --input_file exp/data/human_vocal_ma025_4_spec.npy \\
        --pretrained_path conf/model/mae_pretrained_model_best_sa.pt \\
        --output_dir exp/mae_feat
"""

import os
import math
import argparse
import logging

import numpy as np
import pandas as pd
import torch
import torchaudio

logging.basicConfig(
    level=logging.INFO,
    format="[ %(asctime)s | %(filename)s | %(levelname)s ] %(message)s",
    datefmt="%d/%m/%Y %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Device
# ----------------------------------------------------------------------------
def set_device(gpu):
    """Return a torch.device: 'auto' picks the least-used GPU, 'cpu' forces CPU,
    an integer string selects that GPU (falls back to CPU if CUDA is missing)."""
    if gpu == 'cpu' or not torch.cuda.is_available():
        return torch.device('cpu')
    if gpu == 'auto':
        try:
            import GPUtil  # optional dependency
            available = GPUtil.getAvailable(order='memory')
            return torch.device(f"cuda:{available[0]}") if available else torch.device('cpu')
        except ImportError:
            return torch.device('cuda:0')
    return torch.device(f"cuda:{gpu}")


# ----------------------------------------------------------------------------
# Annotations
# ----------------------------------------------------------------------------
def read_audacity_labels(label_path):
    """
    Read an Audacity label file into a DataFrame with columns
    begin_sec, end_sec, label, line_no.

    - Fields are tab separated; the label may contain spaces and may be empty.
    - Lines starting with '\\' are Audacity spectral-selection lines and are skipped.
    - Point labels (begin == end) are kept: the window is centred on that point.
    """
    rows = []
    with open(label_path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            line = line.rstrip('\r\n')
            if not line.strip() or line.lstrip().startswith('\\'):
                continue
            parts = line.split('\t', 2)
            if len(parts) < 2:
                parts = line.split(None, 2)  # tolerate space-separated files
            try:
                begin_sec, end_sec = float(parts[0]), float(parts[1])
            except (ValueError, IndexError):
                logger.warning(f"{label_path}:{line_no}: cannot parse line, skipped: {line!r}")
                continue
            label = parts[2].strip() if len(parts) > 2 else ''
            if end_sec < begin_sec:
                logger.warning(f"{label_path}:{line_no}: end < begin ({end_sec} < {begin_sec}), skipped")
                continue
            rows.append({'begin_sec': begin_sec, 'end_sec': end_sec,
                         'label': label, 'line_no': line_no})
    return pd.DataFrame(rows, columns=['begin_sec', 'end_sec', 'label', 'line_no'])


def add_centered_windows(df, window_sec):
    """
    Add ext_cut_begin_sec / ext_cut_end_sec: a window of length window_sec centred
    on the annotation midpoint. Times are rounded to 6 decimals, as in the
    original pipeline, to absorb floating point noise.
    """
    df = df.copy()
    df['duration'] = (df['end_sec'] - df['begin_sec']).round(6)
    center = (df['begin_sec'] + df['end_sec']) / 2.0
    df['ext_cut_begin_sec'] = (center - window_sec / 2.0).round(6)
    df['ext_cut_end_sec'] = (center + window_sec / 2.0).round(6)
    return df


# ----------------------------------------------------------------------------
# Audio
# ----------------------------------------------------------------------------
def load_audio(wav_path, target_sr, channel=0):
    """Load one channel of a WAV file as a 1-D float32 CPU tensor at target_sr."""
    data, rate = torchaudio.load(wav_path)  # (channels, samples)
    if channel >= data.shape[0]:
        raise ValueError(f"{wav_path} has {data.shape[0]} channel(s); --channel {channel} is invalid")
    signal = data[channel]
    if rate != target_sr:
        logger.info(f"Resampling {wav_path}: {rate} Hz -> {target_sr} Hz")
        signal = torchaudio.functional.resample(signal, rate, target_sr)
    return signal


def cut_segment(signal, begin_sec, sample_rate, n_samples, edge_mode):
    """
    Cut n_samples starting at floor(begin_sec * sample_rate), as int() did in
    the paper's NTT script for the (non-negative) window starts.

    Returns (segment, padded) or (None, False) if the window falls outside the
    recording and edge_mode == 'skip'. With edge_mode == 'pad', the parts of the
    window outside the recording are filled with zeros.
    """
    start = math.floor(begin_sec * sample_rate)
    end = start + n_samples
    length = signal.shape[0]

    if start >= 0 and end <= length:
        return signal[start:end], False
    if edge_mode == 'skip' or start >= length or end <= 0:
        return None, False

    segment = torch.zeros(n_samples, dtype=signal.dtype)
    src_start, src_end = max(start, 0), min(end, length)
    segment[src_start - start:src_end - start] = signal[src_start:src_end]
    return segment, True


# ----------------------------------------------------------------------------
# Spectrogram
# ----------------------------------------------------------------------------
class SpectrogramExtractor:
    """
    Power spectrogram in dB with hop = (n_samples - n_fft) // (n_frames - 1),
    the formula of the paper's pipeline. At 16 kHz this yields slightly more than
    n_frames frames (259 for 0.5 s); the first n_frames are kept, as in the paper.
    """

    def __init__(self, n_samples, n_fft=512, n_frames=256, device=torch.device('cpu')):
        self.n_fft = n_fft
        self.n_frames = n_frames
        self.hop_length = int((n_samples - n_fft) // (n_frames - 1))
        if self.hop_length < 1:
            raise ValueError(f"Window of {n_samples} samples is too short for n_fft={n_fft} "
                             f"and n_frames={n_frames}")
        self.full_frames = 1 + (n_samples - n_fft) // self.hop_length  # center=False
        if self.full_frames < n_frames:
            raise ValueError(
                f"Window of {n_samples} samples with hop {self.hop_length} gives only "
                f"{self.full_frames} frames (< {n_frames}). Choose another --window_sec.")
        self.device = device
        self.spec = torchaudio.transforms.Spectrogram(
            n_fft=n_fft, hop_length=self.hop_length, power=2, center=False).to(device)
        self.to_db = torchaudio.transforms.AmplitudeToDB().to(device)

    @torch.no_grad()
    def __call__(self, batch):
        """batch: (B, n_samples) -> np.float16 array (B, n_fft//2+1, n_frames)."""
        specs = self.to_db(self.spec(batch.to(self.device)))
        specs = specs[..., :self.n_frames]  # keep the first n_frames (paper: 259 -> 256)
        return specs.cpu().numpy().astype(np.float16)


# ----------------------------------------------------------------------------
# Main processing
# ----------------------------------------------------------------------------
def process_recording(wav_path, label_path, extractor, args, n_samples):
    """Extract features for every annotation of one recording."""
    df = read_audacity_labels(label_path)
    logger.info(f"{label_path}: {len(df)} annotations")
    if df.empty:
        return [], pd.DataFrame()

    df = add_centered_windows(df, args.window_sec)
    df.insert(0, 'audioid', os.path.splitext(os.path.basename(wav_path))[0])
    df.insert(1, 'wav_path', wav_path)

    signal = load_audio(wav_path, args.target_sr, args.channel)
    audio_dur = signal.shape[0] / args.target_sr
    logger.info(f"{wav_path}: {audio_dur:.2f} s at {args.target_sr} Hz")

    segments, keep_rows, padded_flags = [], [], []
    for idx, row in df.iterrows():
        seg, padded = cut_segment(signal, row['ext_cut_begin_sec'], args.target_sr,
                                  n_samples, args.edge_mode)
        if seg is None:
            logger.warning(f"{label_path}:{row['line_no']}: window "
                           f"[{row['ext_cut_begin_sec']}, {row['ext_cut_end_sec']}] s is outside "
                           f"the recording (0-{audio_dur:.3f} s), skipped")
            continue
        if padded:
            logger.warning(f"{label_path}:{row['line_no']}: window "
                           f"[{row['ext_cut_begin_sec']}, {row['ext_cut_end_sec']}] s crosses the "
                           f"recording boundary, zero-padded")
        segments.append(seg)
        keep_rows.append(idx)
        padded_flags.append(padded)

    features = []
    for i in range(0, len(segments), args.batch_size):
        features.append(extractor(torch.stack(segments[i:i + args.batch_size])))

    config = df.loc[keep_rows].copy()
    config['edge_padded'] = padded_flags
    logger.info(f"{wav_path}: {len(keep_rows)} / {len(df)} annotations processed "
                f"({sum(padded_flags)} zero-padded)")
    return features, config


def main():
    parser = argparse.ArgumentParser(
        description="Extract centred-window spectrograms for each Audacity annotation "
                    "(human, 16 kHz linear-spectrogram settings from the paper).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    io = parser.add_argument_group('Input/Output')
    io.add_argument('--wav', nargs='+', required=True,
                    help="WAV file(s)")
    io.add_argument('--label', nargs='+', required=True,
                    help="Audacity label file(s), same order as --wav")
    io.add_argument('--output', required=True,
                    help="Output spectrogram file, e.g. exp/data/<name>_spec.npy. "
                         "Labels and metadata are saved next to it as "
                         "<name>_label.npy and <name>_config.csv")

    feat = parser.add_argument_group('Feature settings (defaults = paper, human)')
    feat.add_argument('--window_sec', type=float, default=0.5,
                      help="Window length centred on each annotation midpoint")
    feat.add_argument('--target_sr', type=int, default=16000,
                      help="Audio is resampled to this rate if needed")
    feat.add_argument('--n_fft', type=int, default=512)
    feat.add_argument('--n_frames', type=int, default=256,
                      help="Number of spectrogram frames per window")
    feat.add_argument('--channel', type=int, default=0,
                      help="Audio channel to use")
    feat.add_argument('--edge_mode', choices=['pad', 'skip'], default='pad',
                      help="Windows crossing the recording start/end: zero-pad or skip")

    proc = parser.add_argument_group('Processing')
    proc.add_argument('--batch_size', type=int, default=32)
    proc.add_argument('--gpu', default='auto',
                      help="GPU id, 'auto' (least used) or 'cpu'")

    args = parser.parse_args()

    if len(args.wav) != len(args.label):
        parser.error(f"--wav has {len(args.wav)} file(s) but --label has {len(args.label)}")
    for path in args.wav + args.label:
        if not os.path.isfile(path):
            parser.error(f"File not found: {path}")
    if not args.output.endswith('.npy'):
        parser.error(f"--output must end with .npy: {args.output}")

    device = set_device(args.gpu)
    logger.info(f"Arguments: {vars(args)}")
    logger.info(f"Using device: {device}")

    n_samples = int(round(args.window_sec * args.target_sr))
    extractor = SpectrogramExtractor(n_samples, args.n_fft, args.n_frames, device)
    logger.info(f"Window {args.window_sec} s = {n_samples} samples, n_fft {args.n_fft}, "
                f"hop {extractor.hop_length} -> {extractor.full_frames} frames, first "
                f"{args.n_frames} kept -> spectrogram ({args.n_fft // 2 + 1}, {args.n_frames})")

    all_features, all_configs = [], []
    for wav_path, label_path in zip(args.wav, args.label):
        features, config = process_recording(wav_path, label_path, extractor, args, n_samples)
        all_features.extend(features)
        all_configs.append(config)

    if not all_features:
        logger.error("No samples were extracted; nothing to save.")
        raise SystemExit(1)

    inputs = np.concatenate(all_features, axis=0)
    config = pd.concat(all_configs, ignore_index=True)
    targets = config['label'].to_numpy(dtype=str)
    assert len(inputs) == len(config) == len(targets)

    # exp/data/x_spec.npy -> prefix exp/data/x ; exp/data/x.npy -> prefix exp/data/x
    prefix = args.output[:-len('.npy')]
    if prefix.endswith('_spec'):
        prefix = prefix[:-len('_spec')]
    label_path, config_path = f"{prefix}_label.npy", f"{prefix}_config.csv"

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    np.save(args.output, inputs)
    np.save(label_path, targets)
    config.to_csv(config_path, index=False)

    label_counts = config['label'].value_counts().to_dict()
    logger.info(f"Saved {args.output} {inputs.shape} {inputs.dtype}")
    logger.info(f"Saved {label_path}, {config_path}")
    logger.info(f"Label counts: {label_counts}")
    logger.info("Data preparation completed successfully.")


if __name__ == '__main__':
    main()
