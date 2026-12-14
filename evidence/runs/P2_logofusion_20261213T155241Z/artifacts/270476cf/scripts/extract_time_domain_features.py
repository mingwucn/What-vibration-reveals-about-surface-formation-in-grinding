#!/usr/bin/env python3
"""Extract time-domain statistical features from raw AE and Vibration signals."""

import os
import re
import sys
import numpy as np
from scipy import stats
from nptdms import TdmsFile
from tqdm import tqdm

sys.path.insert(0, "src")


def compute_time_domain_features(signal):
    """Compute RMS, kurtosis, skewness, crest factor for a 1D signal."""
    rms = np.sqrt(np.mean(signal ** 2))
    kurt = stats.kurtosis(signal)
    skew = stats.skew(signal)
    crest = np.max(np.abs(signal)) / (rms + 1e-10)
    return rms, kurt, skew, crest


def extract_ae_features(ae_path):
    """Extract features from AE text file (2 columns: narrow, broad)."""
    data = np.loadtxt(ae_path)
    features = {}
    col_names = ["narrow", "broad"]
    stat_names = ["rms", "kurtosis", "skewness", "crest_factor"]
    for i, col_name in enumerate(col_names):
        signal = data[:, i]
        stats_vals = compute_time_domain_features(signal)
        for j, stat_name in enumerate(stat_names):
            features[f"ae_{col_name}_{stat_name}"] = stats_vals[j]
    return features


def extract_vibration_features(vib_dir):
    """Extract features from Vibration TDMS file (X, Y, Z channels)."""
    tdms_path = os.path.join(vib_dir, "Test_Data.tdms")
    tdms = TdmsFile.read(tdms_path)
    group = tdms["DAQData"]
    features = {}
    ch_names = ["X轴振动", "Y轴振动", "Z轴振动"]
    axis_names = ["x", "y", "z"]
    stat_names = ["rms", "kurtosis", "skewness", "crest_factor"]
    for ch_name, axis_name in zip(ch_names, axis_names):
        signal = group[ch_name].data
        stats_vals = compute_time_domain_features(signal)
        for j, stat_name in enumerate(stat_names):
            features[f"vib_{axis_name}_{stat_name}"] = stats_vals[j]
    return features


def main():
    ae_dir = "data/AE"
    vib_dir = "data/Vibration"
    output_dir = "data/intermediate"
    os.makedirs(output_dir, exist_ok=True)

    # Discover all AE files
    ae_files = sorted([f for f in os.listdir(ae_dir) if f.endswith(".txt")])
    print(f"Found {len(ae_files)} AE files")

    for ae_file in tqdm(ae_files, desc="Extracting AE features"):
        match = re.match(r"(\d+)-(\d+)-(\d+)\.txt", ae_file)
        if not match:
            continue
        cond, sample, repeat = match.groups()
        ae_path = os.path.join(ae_dir, ae_file)
        features = extract_ae_features(ae_path)
        out_name = f"{cond}-{sample}-{repeat}_features.npz"
        out_path = os.path.join(output_dir, out_name)
        np.savez(out_path, **features)

    # Discover all Vibration directories
    vib_dirs = sorted([d for d in os.listdir(vib_dir) if os.path.isdir(os.path.join(vib_dir, d))])
    print(f"Found {len(vib_dirs)} Vibration directories")

    for vib_subdir in tqdm(vib_dirs, desc="Extracting Vibration features"):
        match = re.match(r"(\d+)-(\d+)", vib_subdir)
        if not match:
            continue
        cond, sample = match.groups()
        repeat = "0"
        vib_path = os.path.join(vib_dir, vib_subdir)
        features = extract_vibration_features(vib_path)
        out_name = f"{cond}-{sample}-{repeat}_features.npz"
        out_path = os.path.join(output_dir, out_name)
        np.savez(out_path, **features)

    print(f"Done. Features saved to {output_dir}")


if __name__ == "__main__":
    main()
