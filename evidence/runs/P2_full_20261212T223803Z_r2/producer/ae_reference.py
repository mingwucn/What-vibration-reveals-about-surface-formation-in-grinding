#!/usr/bin/env python3
"""Extract time-domain statistical features from raw AE and Vibration signals (multiprocessing)."""

import os
import re
import sys
import numpy as np
from scipy import stats
from nptdms import TdmsFile
from multiprocessing import Pool, cpu_count
from functools import partial

sys.path.insert(0, "src")


def compute_time_domain_features(signal):
    """Compute RMS, kurtosis, skewness, crest factor for a 1D signal."""
    rms = np.sqrt(np.mean(signal ** 2))
    kurt = stats.kurtosis(signal)
    skew = stats.skew(signal)
    crest = np.max(np.abs(signal)) / (rms + 1e-10)
    return rms, kurt, skew, crest


def process_ae_file(ae_file, ae_dir="data/AE", output_dir="data/intermediate"):
    """Process one AE file and save features to separate file."""
    match = re.match(r"(\d+)-(\d+)-(\d+)\.txt", ae_file)
    if not match:
        return None
    cond, sample, repeat = match.groups()
    out_name = f"{cond}-{sample}-{repeat}_ae_features.npz"
    out_path = os.path.join(output_dir, out_name)
    if os.path.exists(out_path):
        return out_name

    ae_path = os.path.join(ae_dir, ae_file)
    try:
        data = np.loadtxt(ae_path)
        features = {}
        col_names = ["narrow", "broad"]
        stat_names = ["rms", "kurtosis", "skewness", "crest_factor"]
        for i, col_name in enumerate(col_names):
            signal = data[:, i]
            stats_vals = compute_time_domain_features(signal)
            for j, stat_name in enumerate(stat_names):
                features[f"ae_{col_name}_{stat_name}"] = stats_vals[j]
        np.savez(out_path, **features)
        return out_name
    except Exception as e:
        return f"ERROR: {ae_file}: {e}"


def process_vib_dir(vib_subdir, vib_dir="data/Vibration", output_dir="data/intermediate"):
    """Process one Vibration directory and save features to separate file."""
    match = re.match(r"(\d+)-(\d+)", vib_subdir)
    if not match:
        return None
    cond, sample = match.groups()
    repeat = "0"
    out_name = f"{cond}-{sample}-{repeat}_vib_features.npz"
    out_path = os.path.join(output_dir, out_name)
    if os.path.exists(out_path):
        return out_name

    tdms_path = os.path.join(vib_dir, vib_subdir, "Test_Data.tdms")
    try:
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
        np.savez(out_path, **features)
        return out_name
    except Exception as e:
        return f"ERROR: {vib_subdir}: {e}"


def merge_features(output_dir="data/intermediate"):
    """Merge _ae_features.npz and _vib_features.npz into _features.npz."""
    ae_files = sorted([f for f in os.listdir(output_dir) if f.endswith("_ae_features.npz")])
    merged = 0
    for ae_file in ae_files:
        base = ae_file.replace("_ae_features.npz", "")
        vib_file = base + "_vib_features.npz"
        out_file = base + "_features.npz"
        out_path = os.path.join(output_dir, out_file)
        if os.path.exists(out_path):
            continue
        ae_path = os.path.join(output_dir, ae_file)
        vib_path = os.path.join(output_dir, vib_file)
        merged_dict = dict(np.load(ae_path, allow_pickle=True))
        if os.path.exists(vib_path):
            vib_dict = dict(np.load(vib_path, allow_pickle=True))
            merged_dict.update(vib_dict)
        np.savez(out_path, **merged_dict)
        merged += 1
    return merged


def main():
    ae_dir = "data/AE"
    vib_dir = "data/Vibration"
    output_dir = "data/intermediate"
    os.makedirs(output_dir, exist_ok=True)

    ae_files = sorted([f for f in os.listdir(ae_dir) if f.endswith(".txt")])
    vib_dirs = sorted([d for d in os.listdir(vib_dir) if os.path.isdir(os.path.join(vib_dir, d))])

    print(f"AE files: {len(ae_files)}, Vibration dirs: {len(vib_dirs)}")

    n_workers = min(cpu_count(), 16)
    print(f"Using {n_workers} workers")

    with Pool(n_workers) as pool:
        print("Processing AE files...")
        ae_results = pool.map(partial(process_ae_file, ae_dir=ae_dir, output_dir=output_dir), ae_files)
        ae_ok = sum(1 for r in ae_results if r and not r.startswith("ERROR"))
        ae_err = [r for r in ae_results if r and r.startswith("ERROR")]
        print(f"AE done: {ae_ok}/{len(ae_files)} OK, {len(ae_err)} errors")
        for e in ae_err[:5]:
            print(f"  {e}")

        print("Processing Vibration files...")
        vib_results = pool.map(partial(process_vib_dir, vib_dir=vib_dir, output_dir=output_dir), vib_dirs)
        vib_ok = sum(1 for r in vib_results if r and not r.startswith("ERROR"))
        vib_err = [r for r in vib_results if r and r.startswith("ERROR")]
        print(f"Vibration done: {vib_ok}/{len(vib_dirs)} OK, {len(vib_err)} errors")
        for e in vib_err[:5]:
            print(f"  {e}")

    print("Merging AE and Vibration features...")
    merged = merge_features(output_dir)
    print(f"Merged {merged} feature files")

    # Cleanup separate files
    for f in os.listdir(output_dir):
        if f.endswith("_ae_features.npz") or f.endswith("_vib_features.npz"):
            os.remove(os.path.join(output_dir, f))
    print("Cleaned up separate feature files")

    print(f"All done. Features saved to {output_dir}")


if __name__ == "__main__":
    main()
