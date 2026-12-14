"""
Data loading and preprocessing module for grinding surface roughness prediction.

This module handles:
- Loading intermediate `.npz` files (physics features, spectrograms, and time-domain features)
- Parsing filenames to extract condition and sample IDs
- Loading process parameters from Excel (Chinese column names)
- Loading surface roughness targets from CSV
- Aggregating time-series physics features into fixed-length vectors
- Computing mean spectrograms over time
- Loading or on-the-fly computing time-domain statistical features
- Providing a PyTorch Dataset with configurable input modalities
- Supporting 14 input configurations for flexible fusion models
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import scipy.stats
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

try:
    from nptdms import TdmsFile

    _HAS_NPTDMS = True
except ImportError:
    _HAS_NPTDMS = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INTERMEDIATE_DIR = Path("data/intermediate")
PARAMETERS_XLSX = Path("data/parameters.xlsx")
ROUGHNESS_CSV = Path("data/surface roughness.csv")
AE_RAW_DIR = Path("data/AE")
VIB_RAW_DIR = Path("data/Vibration")

PHYSICS_KEYS = [
    "wavelet_energy_narrow",
    "wavelet_energy_broad",
    "burst_rate_narrow",
    "burst_rate_broad",
    "ec",
    "bid",
    "st",
    "env_kurtosis_x",
    "env_kurtosis_y",
    "env_kurtosis_z",
    "mag",
]

AGG_FUNCS = ["mean", "std", "max", "min"]

NUM_CONDITIONS = 16
SAMPLES_PER_CONDITION = 20
MISSING_SAMPLE = (1, 1)  # (condition_id, sample_id) with no intermediate data

# Time-domain feature keys extracted from `_features.npz` files
AE_FEATURE_KEYS = [
    "ae_narrow_rms",
    "ae_narrow_kurtosis",
    "ae_narrow_skewness",
    "ae_narrow_crest_factor",
    "ae_broad_rms",
    "ae_broad_kurtosis",
    "ae_broad_skewness",
    "ae_broad_crest_factor",
]

VIB_FEATURE_KEYS = [
    "vib_x_rms",
    "vib_x_kurtosis",
    "vib_x_skewness",
    "vib_x_crest_factor",
    "vib_y_rms",
    "vib_y_kurtosis",
    "vib_y_skewness",
    "vib_y_crest_factor",
    "vib_z_rms",
    "vib_z_kurtosis",
    "vib_z_skewness",
    "vib_z_crest_factor",
]

VALID_CONFIGS = [
    # 1. PP only
    "pp",
    # 2. Single modality
    "ae_spec",
    "vib_spec",
    "ae_features",
    "vib_features",
    "ae_mel",
    "vib_mel",
    "ae_logspec",
    "vib_logspec",
    "ae_wst",
    "vib_wst",
    # 3. Fusion without physics
    "ae_features+vib_features",
    "ae_spec+vib_spec",
    "ae_mel+vib_mel",
    "ae_logspec+vib_logspec",
    "ae_wst+vib_wst",
    "ae_features+vib_features+pp",
    "ae_spec+vib_spec+pp",
    "ae_mel+vib_mel+pp",
    "ae_logspec+vib_logspec+pp",
    "ae_wst+vib_wst+pp",
    # 4. Fusion with physics
    "ae_features+vib_features+physics",
    "ae_spec+vib_spec+physics",
    "ae_features+vib_features+physics+pp",
    "ae_spec+vib_spec+physics+pp",
    # 5. Single + physics
    "ae_features+physics",
    "vib_features+physics",
    "ae_spec+physics",
    "vib_spec+physics",
    # 6. PP + physics
    "physics",
    "physics+pp",
    # 7. All
    "all",
]


# ---------------------------------------------------------------------------
# Config parsing
# ---------------------------------------------------------------------------


def parse_config(config: str) -> set:
    """
    Parse an input configuration string into a set of modality names.

    Parameters
    ----------
    config : str
        One of :data:`VALID_CONFIGS`.

    Returns
    -------
    set of str
        Modality names, e.g. ``{"ae_spec", "ae_features"}``.
    """
    if config == "all":
        return {"ae_spec", "ae_features", "vib_spec", "vib_features", "physics", "pp"}
    return set(config.split("+"))


def get_available_configs() -> List[str]:
    """Return the list of all 14 supported input configurations."""
    return list(VALID_CONFIGS)


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------


def parse_filename(filename: str) -> Optional[Tuple[int, int, int, str]]:
    """
    Parse intermediate filename like ``1-02-0_physics.npz``.

    Returns
    -------
    tuple or None
        (condition_id, sample_id, repeat_id, suffix) or None if parsing fails.
    """
    base = os.path.basename(filename)
    m = re.match(r"(\d+)-(\d+)-(\d+)_(\w+)\.npz$", base)
    if not m:
        return None
    condition_id = int(m.group(1))
    sample_id = int(m.group(2))
    repeat_id = int(m.group(3))
    suffix = m.group(4)
    return condition_id, sample_id, repeat_id, suffix


# ---------------------------------------------------------------------------
# Parameter helpers
# ---------------------------------------------------------------------------


def _extract_numeric(val: Union[str, float, int]) -> float:
    """Extract the first numeric value from a string like ``25 m/s``."""
    if isinstance(val, (int, float)):
        return float(val)
    val = str(val)
    nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+", val)
    if not nums:
        raise ValueError(f"Cannot extract numeric value from '{val}'")
    return float(nums[0])


def load_process_parameters(excel_path: Path = PARAMETERS_XLSX) -> np.ndarray:
    """
    Load ``parameters.xlsx`` and return a (16, 3) array of process parameters.

    Columns (Chinese -> English):
        砂轮线速度 -> wheel_speed (m/s)
        工件转速   -> workpiece_speed (r/min)
        磨削深度   -> grinding_depth (μm)

    Returns
    -------
    np.ndarray
        Shape (16, 3), row index = condition_id - 1.
    """
    df = pd.read_excel(excel_path)

    required = {"砂轮线速度", "工件转速", "磨削深度"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in parameters.xlsx: {missing}")

    params = np.zeros((NUM_CONDITIONS, 3), dtype=np.float32)
    for idx, row in df.iterrows():
        if idx >= NUM_CONDITIONS:
            break
        params[idx, 0] = _extract_numeric(row["砂轮线速度"])
        params[idx, 1] = _extract_numeric(row["工件转速"])
        params[idx, 2] = _extract_numeric(row["磨削深度"])

    return params


# ---------------------------------------------------------------------------
# Surface roughness helpers
# ---------------------------------------------------------------------------


def load_surface_roughness(csv_path: Path = ROUGHNESS_CSV) -> np.ndarray:
    """
    Load ``surface roughness.csv`` and return a (320,) array.

    Mapping:
        Condition 1 samples 1-20 -> rows 0-19
        Condition 2 samples 1-20 -> rows 20-39
        ...

    Returns
    -------
    np.ndarray
        Shape (320,), index = (condition_id - 1) * 20 + (sample_id - 1).
    """
    df = pd.read_csv(csv_path)
    col = "平均值"
    if col not in df.columns:
        raise ValueError(f"Expected column '{col}' in {csv_path}, got {df.columns.tolist()}")
    values = df[col].to_numpy(dtype=np.float32)
    expected = NUM_CONDITIONS * SAMPLES_PER_CONDITION
    if len(values) != expected:
        raise ValueError(f"Expected {expected} roughness values, got {len(values)}")
    return values


def get_roughness_for_sample(
    roughness_array: np.ndarray, condition_id: int, sample_id: int
) -> float:
    """
    Get surface roughness for a given condition and sample.

    Parameters
    ----------
    roughness_array : np.ndarray
        1-D array of length 320.
    condition_id : int
        1-based condition ID.
    sample_id : int
        1-based sample ID.

    Returns
    -------
    float
        Surface roughness value.
    """
    idx = (condition_id - 1) * SAMPLES_PER_CONDITION + (sample_id - 1)
    return float(roughness_array[idx])


# ---------------------------------------------------------------------------
# Physics feature aggregation
# ---------------------------------------------------------------------------


def aggregate_physics_features(physics_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Aggregate 1-D time-series physics features into a fixed-length vector.

    For each of the 11 physics keys, compute mean, std, max, min over time.
    Returns a vector of shape (44,).

    Parameters
    ----------
    physics_dict : dict
        Dictionary loaded from a ``*_physics.npz`` file.

    Returns
    -------
    np.ndarray
        Shape (44,), dtype float32.
    """
    feats = []
    for key in PHYSICS_KEYS:
        arr = physics_dict[key]
        if not isinstance(arr, np.ndarray):
            arr = np.array(arr)
        feats.extend(
            [
                float(np.mean(arr)),
                float(np.std(arr)),
                float(np.max(arr)),
                float(np.min(arr)),
            ]
        )
    return np.array(feats, dtype=np.float32)


# ---------------------------------------------------------------------------
# Spectrogram helpers
# ---------------------------------------------------------------------------


def compute_mean_spectrogram(spec_array: np.ndarray) -> np.ndarray:
    """
    Compute mean spectrogram over the time (first) dimension.

    Parameters
    ----------
    spec_array : np.ndarray
        Shape (T, ...).

    Returns
    -------
    np.ndarray
        Mean over axis 0.
    """
    return np.mean(spec_array, axis=0, dtype=np.float32)


# ---------------------------------------------------------------------------
# Time-domain feature helpers
# ---------------------------------------------------------------------------


def _extract_feature_vector(features_dict: Dict[str, np.ndarray], keys: List[str]) -> np.ndarray:
    """
    Extract a fixed-length feature vector from a loaded ``*_features.npz`` dict.

    Parameters
    ----------
    features_dict : dict
        Dictionary-like object from ``np.load``.
    keys : list of str
        Ordered list of keys to extract.

    Returns
    -------
    np.ndarray
        Shape (len(keys),), dtype float32.
    """
    feats = []
    for k in keys:
        if k not in features_dict:
            raise KeyError(f"Missing feature key '{k}' in features file")
        feats.append(float(features_dict[k]))
    return np.array(feats, dtype=np.float32)


def _has_raw_ae_features(condition_id: int, sample_id: int, repeat_id: int = 0) -> bool:
    return (AE_RAW_DIR / f"{condition_id}-{sample_id:02d}-{repeat_id}.txt").exists()


def _has_raw_vib_features(condition_id: int, sample_id: int, repeat_id: int = 0) -> bool:
    return (VIB_RAW_DIR / f"{condition_id}-{sample_id:02d}" / "Test_Data.tdms").exists()


def _save_features_dict(
    features_path: Path,
    feature_dict: Dict[str, np.ndarray],
) -> None:
    """Merge ``feature_dict`` into an existing ``_features.npz`` or create a new one."""
    existing: Dict[str, np.ndarray] = {}
    if features_path.exists():
        try:
            loaded = np.load(features_path, allow_pickle=True)
            existing = {k: loaded[k] for k in loaded.keys()}
            loaded.close()
        except Exception:
            existing = {}
    existing.update(feature_dict)
    np.savez(features_path, **existing)


def _compute_ae_features_from_raw(
    condition_id: int,
    sample_id: int,
    repeat_id: int = 0,
    intermediate_dir: Path = INTERMEDIATE_DIR,
) -> Optional[np.ndarray]:
    """
    Compute AE time-domain features (8-D) from raw ``.txt`` file.

    The text file is expected to have 2 columns (narrow band, broad band).
    For each column we compute RMS, kurtosis, skewness, and crest factor.
    Computed features are cached back to ``_features.npz`` for future loads.
    """
    path = AE_RAW_DIR / f"{condition_id}-{sample_id:02d}-{repeat_id}.txt"
    if not path.exists():
        return None
    try:
        data = np.loadtxt(path, dtype=np.float32)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        features = []
        for col in range(data.shape[1]):
            x = data[:, col]
            rms = float(np.sqrt(np.mean(x ** 2)))
            kurtosis = float(scipy.stats.kurtosis(x))
            skewness = float(scipy.stats.skew(x))
            crest_factor = float(np.max(np.abs(x)) / rms) if rms > 1e-12 else 0.0
            features.extend([rms, kurtosis, skewness, crest_factor])
        feat_arr = np.array(features, dtype=np.float32)

        # Cache back to disk
        features_path = intermediate_dir / f"{condition_id}-{sample_id:02d}-{repeat_id}_features.npz"
        _save_features_dict(features_path, dict(zip(AE_FEATURE_KEYS, feat_arr)))

        return feat_arr
    except Exception as exc:
        print(
            f"Warning: failed to compute AE features from raw for ({condition_id}, {sample_id}): {exc}"
        )
        return None


def _compute_vib_features_from_raw(
    condition_id: int,
    sample_id: int,
    repeat_id: int = 0,
    intermediate_dir: Path = INTERMEDIATE_DIR,
) -> Optional[np.ndarray]:
    """
    Compute vibration time-domain features (12-D) from raw TDMS file.

    Extracts X/Y/Z channels and computes RMS, kurtosis, skewness, and crest factor
    for each. Computed features are cached back to ``_features.npz`` for future loads.
    """
    if not _HAS_NPTDMS:
        return None
    path = VIB_RAW_DIR / f"{condition_id}-{sample_id:02d}" / "Test_Data.tdms"
    if not path.exists():
        return None
    try:
        tdms = TdmsFile.read(str(path))
        group = tdms["DAQData"]
        channels = ["X轴振动", "Y轴振动", "Z轴振动"]
        features = []
        for ch_name in channels:
            x = np.asarray(group[ch_name][:], dtype=np.float64)
            rms = float(np.sqrt(np.mean(x ** 2)))
            kurtosis = float(scipy.stats.kurtosis(x))
            skewness = float(scipy.stats.skew(x))
            crest_factor = float(np.max(np.abs(x)) / rms) if rms > 1e-12 else 0.0
            features.extend([rms, kurtosis, skewness, crest_factor])
        feat_arr = np.array(features, dtype=np.float32)

        # Cache back to disk
        features_path = intermediate_dir / f"{condition_id}-{sample_id:02d}-{repeat_id}_features.npz"
        _save_features_dict(features_path, dict(zip(VIB_FEATURE_KEYS, feat_arr)))

        return feat_arr
    except Exception as exc:
        print(
            f"Warning: failed to compute vibration features from raw for ({condition_id}, {sample_id}): {exc}"
        )
        return None


# ---------------------------------------------------------------------------
# Data discovery
# ---------------------------------------------------------------------------


def discover_samples(
    intermediate_dir: Path = INTERMEDIATE_DIR,
    config: Optional[str] = None,
) -> List[Tuple[int, int]]:
    """
    Discover all valid (condition_id, sample_id) pairs from intermediate files.

    A pair is valid if all modalities required by ``config`` are available.
    For time-domain features, ``_features.npz`` takes priority; raw data files
    are accepted as a fallback.

    Parameters
    ----------
    intermediate_dir : Path
        Directory containing ``.npz`` files.
    config : str or None
        Input configuration. None means old behaviour (physics + spec).

    Returns
    -------
    list of tuple
        Sorted list of (condition_id, sample_id) pairs.
    """
    if not intermediate_dir.exists():
        raise FileNotFoundError(f"Intermediate directory not found: {intermediate_dir}")

    physics_files = set()
    spec_files = set()
    features_files = set()

    for entry in intermediate_dir.iterdir():
        if not entry.is_file() or entry.suffix != ".npz":
            continue
        parsed = parse_filename(entry.name)
        if parsed is None:
            continue
        condition_id, sample_id, repeat_id, suffix = parsed
        if repeat_id != 0:
            continue
        key = (condition_id, sample_id)
        if suffix == "physics":
            physics_files.add(key)
        elif suffix == "spec":
            spec_files.add(key)
        elif suffix == "features":
            features_files.add(key)

    if config is None:
        valid = physics_files & spec_files
    elif config == "pp":
        valid = physics_files | spec_files | features_files
    else:
        parts = parse_config(config)
        file_spectrogram_tokens = {"ae_spec", "vib_spec", "ae_mel", "vib_mel", "ae_logspec", "vib_logspec"}
        wst_tokens = {"ae_wst", "vib_wst"}
        needs_spec_files = any(p in file_spectrogram_tokens for p in parts)
        needs_wst = any(p in wst_tokens for p in parts)
        needs_ae_features = "ae_features" in parts
        needs_vib_features = "vib_features" in parts
        needs_physics = "physics" in parts

        # WST features are stored in a single cache file, not per-sample files
        wst_cache_available = (
            needs_wst
            and (intermediate_dir / "cached_specs" / "wst_features.npz").exists()
        )

        valid = set()
        base = physics_files | spec_files | features_files
        for key in base:
            ok = True
            if needs_spec_files and key not in spec_files:
                ok = False
            if needs_ae_features and key not in features_files and not _has_raw_ae_features(*key):
                ok = False
            if needs_vib_features and key not in features_files and not _has_raw_vib_features(*key):
                ok = False
            if needs_physics and key not in physics_files:
                ok = False
            if ok:
                valid.add(key)

    valid.discard(MISSING_SAMPLE)
    return sorted(valid)


# ---------------------------------------------------------------------------
# Single-sample loader
# ---------------------------------------------------------------------------


def load_single_sample(
    condition_id: int,
    sample_id: int,
    process_params: np.ndarray,
    roughness_array: np.ndarray,
    intermediate_dir: Path = INTERMEDIATE_DIR,
    config: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Load and aggregate all data for a single (condition, sample) pair.

    Files are loaded on-demand based on ``config`` to avoid unnecessary I/O.
    If a required file is missing and no fallback is available, None is returned.

    Parameters
    ----------
    condition_id : int
        1-based condition ID.
    sample_id : int
        1-based sample ID.
    process_params : np.ndarray
        (16, 3) array from :func:`load_process_parameters`.
    roughness_array : np.ndarray
        (320,) array from :func:`load_surface_roughness`.
    intermediate_dir : Path
        Directory containing ``.npz`` files.
    config : str or None
        Input configuration. None means old behaviour.

    Returns
    -------
    dict or None
        Dictionary with available keys including:
        ``physics_vector``, ``ae_spec``, ``vib_spec``, ``ae_features``,
        ``vib_features``, ``params``, ``target``, ``condition_id``, ``sample_id``.
        Returns None if required files are missing.
    """
    if (condition_id, sample_id) == MISSING_SAMPLE:
        return None

    parts = parse_config(config) if config is not None else set()
    need_physics = config is None or "physics" in parts
    # Only load the heavy raw spectrograms when explicitly requested.
    # Log-mel / mel representations are loaded from the cached alternative_reps.npz.
    raw_spec_tokens = {"ae_spec", "vib_spec"}
    need_spec = config is None or (parts & raw_spec_tokens)
    need_ae_features = config is None or "ae_features" in parts
    need_vib_features = config is None or "vib_features" in parts

    physics_path = intermediate_dir / f"{condition_id}-{sample_id:02d}-0_physics.npz"
    spec_path = intermediate_dir / f"{condition_id}-{sample_id:02d}-0_spec.npz"
    features_path = intermediate_dir / f"{condition_id}-{sample_id:02d}-0_features.npz"

    result: Dict[str, Any] = {
        "target": get_roughness_for_sample(roughness_array, condition_id, sample_id),
        "condition_id": condition_id,
        "sample_id": sample_id,
    }

    # Load physics features if needed
    if need_physics and physics_path.exists():
        try:
            physics_data = np.load(physics_path, allow_pickle=True)
            physics_vector = aggregate_physics_features(physics_data)
            bdi = float(np.mean(physics_data["bid"]))
            st_val = float(np.mean(physics_data["st"]))
            physics_data.close()
            result["physics_vector"] = physics_vector
            result["bdi"] = bdi
            result["st"] = st_val
        except Exception as exc:
            print(f"Warning: failed to load physics for ({condition_id}, {sample_id}): {exc}")
            if config is None:
                return None

    # Load spectrograms if needed
    if need_spec and spec_path.exists():
        try:
            spec_data = np.load(spec_path, allow_pickle=True)
            ae_spec = compute_mean_spectrogram(spec_data["spec_ae"])
            vib_spec = compute_mean_spectrogram(spec_data["spec_vib"])
            spec_data.close()
            result["ae_spec"] = ae_spec
            result["vib_spec"] = vib_spec
        except Exception as exc:
            print(f"Warning: failed to load spec for ({condition_id}, {sample_id}): {exc}")
            if config is not None and any(p.endswith("spec") for p in parts):
                return None

    # Load time-domain features from npz if needed
    ae_features_loaded = False
    vib_features_loaded = False
    if (need_ae_features or need_vib_features) and features_path.exists():
        try:
            features_data = np.load(features_path, allow_pickle=True)
            if need_ae_features:
                try:
                    result["ae_features"] = _extract_feature_vector(features_data, AE_FEATURE_KEYS)
                    ae_features_loaded = True
                except KeyError:
                    pass
            if need_vib_features:
                try:
                    result["vib_features"] = _extract_feature_vector(features_data, VIB_FEATURE_KEYS)
                    vib_features_loaded = True
                except KeyError:
                    pass
            features_data.close()
        except Exception as exc:
            print(f"Warning: failed to load features file for ({condition_id}, {sample_id}): {exc}")

    # Fallback to raw data computation for missing features
    if config is not None:
        parts = parse_config(config)
        need_ae_features = "ae_features" in parts
        need_vib_features = "vib_features" in parts
    else:
        need_ae_features = True
        need_vib_features = True
    if need_ae_features and not ae_features_loaded:
        ae_fallback = _compute_ae_features_from_raw(condition_id, sample_id, intermediate_dir=intermediate_dir)
        if ae_fallback is not None:
            result["ae_features"] = ae_fallback
    if need_vib_features and not vib_features_loaded:
        vib_fallback = _compute_vib_features_from_raw(condition_id, sample_id, intermediate_dir=intermediate_dir)
        if vib_fallback is not None:
            result["vib_features"] = vib_fallback

    # Process parameters (always available)
    result["pp"] = process_params[condition_id - 1]

    # Validate required modalities
    if config is None:
        required_keys = ["physics_vector", "ae_spec", "vib_spec", "pp"]
        for key in required_keys:
            if key not in result:
                return None
    else:
        key_map = {
            "ae_spec": "ae_spec",
            "vib_spec": "vib_spec",
            "ae_mel": None,
            "vib_mel": None,
            "ae_logspec": None,
            "vib_logspec": None,
            "ae_wst": None,
            "vib_wst": None,
            "ae_features": "ae_features",
            "vib_features": "vib_features",
            "physics": "physics_vector",
            "pp": "pp",
        }
        for part in parts:
            mapped = key_map.get(part)
            if mapped is not None and mapped not in result:
                return None

    return result


# ---------------------------------------------------------------------------
# Full data loading
# ---------------------------------------------------------------------------


def load_all_data(
    intermediate_dir: Path = INTERMEDIATE_DIR,
    parameters_xlsx: Path = PARAMETERS_XLSX,
    roughness_csv: Path = ROUGHNESS_CSV,
    config: Optional[str] = None,
) -> Dict[str, Optional[np.ndarray]]:
    """
    Load the complete dataset and return a dictionary of modality arrays.

    Parameters
    ----------
    intermediate_dir : Path
        Directory containing ``.npz`` files.
    parameters_xlsx : Path
        Path to ``parameters.xlsx``.
    roughness_csv : Path
        Path to ``surface roughness.csv``.
    config : str or None
        Input configuration. None means old behaviour.

    Returns
    -------
    dict
        Dictionary mapping modality names to ``np.ndarray`` (or ``None`` if the
        modality is unavailable for any sample). Guaranteed keys:
        ``targets``, ``condition_ids``, ``sample_ids``. Optional keys:
        ``ae_spec``, ``vib_spec``, ``ae_features``, ``vib_features``,
        ``physics_vector``, ``params``.
    """
    process_params = load_process_parameters(parameters_xlsx)
    roughness_array = load_surface_roughness(roughness_csv)
    valid_pairs = discover_samples(intermediate_dir, config)

    collected: Dict[str, List] = {
        "ae_spec": [],
        "vib_spec": [],
        "ae_features": [],
        "vib_features": [],
        "physics_vector": [],
        "pp": [],
        "targets": [],
        "condition_ids": [],
        "sample_ids": [],
    }

    for condition_id, sample_id in valid_pairs:
        sample = load_single_sample(
            condition_id, sample_id, process_params, roughness_array, intermediate_dir, config
        )
        if sample is None:
            continue
        collected["ae_spec"].append(sample.get("ae_spec"))
        collected["vib_spec"].append(sample.get("vib_spec"))
        collected["ae_features"].append(sample.get("ae_features"))
        collected["vib_features"].append(sample.get("vib_features"))
        collected["physics_vector"].append(sample.get("physics_vector"))
        collected["pp"].append(sample.get("pp"))
        collected["targets"].append(sample["target"])
        collected["condition_ids"].append(sample["condition_id"])
        collected["sample_ids"].append(sample["sample_id"])

    result: Dict[str, Optional[np.ndarray]] = {}
    for key, values in collected.items():
        if key in ("targets", "condition_ids", "sample_ids"):
            dtype = np.int64 if key != "targets" else np.float32
            result[key] = np.array(values, dtype=dtype)
        else:
            if any(v is None for v in values):
                result[key] = None
            else:
                result[key] = np.stack(values)

    # Load alternative time-frequency representations if requested
    alt_tokens = {"ae_mel", "vib_mel", "ae_logspec", "vib_logspec"}
    wst_tokens = {"ae_wst", "vib_wst"}
    parts = parse_config(config) if config is not None else set()
    requested_alt = parts & alt_tokens
    if requested_alt:
        alt_cache = intermediate_dir / "cached_specs" / "alternative_reps.npz"
        if alt_cache.exists():
            try:
                alt_data = np.load(alt_cache, allow_pickle=True)
                for token in requested_alt:
                    if token in alt_data:
                        result[token] = alt_data[token]
                alt_data.close()
            except Exception as exc:
                print(f"Warning: failed to load alternative representations: {exc}")

    requested_wst = parts & wst_tokens
    if requested_wst:
        wst_cache = intermediate_dir / "cached_specs" / "wst_features.npz"
        if wst_cache.exists():
            try:
                wst_data = np.load(wst_cache, allow_pickle=True)
                for token in requested_wst:
                    if token in wst_data:
                        result[token] = wst_data[token]
                wst_data.close()
            except Exception as exc:
                print(f"Warning: failed to load WST features: {exc}")

    return result


# ---------------------------------------------------------------------------
# Normalization / scaling helpers
# ---------------------------------------------------------------------------


class GrindingScaler:
    """
    sklearn StandardScaler-based normalization fitted on training data only.

    Supports scaling each modality independently based on the input config.
    """

    def __init__(self, config: str, scale_target: bool = False, scale_specs: bool = False):
        """
        Parameters
        ----------
        config : str
            Input configuration defining which modalities to scale.
        scale_target : bool
            Whether to scale the target variable.
        scale_specs : bool
            Whether to scale spectrograms (per-channel standardization via
            flattening).
        """
        self.config = config
        self.scale_target = scale_target
        self.scale_specs = scale_specs
        self.scalers: Dict[str, Any] = {}
        self.target_scaler: Optional[StandardScaler] = None

    def fit(
        self,
        data_dict: Dict[str, Optional[np.ndarray]],
        train_indices: Union[List[int], np.ndarray],
    ) -> "GrindingScaler":
        """
        Fit scalers on the provided training indices.

        Parameters
        ----------
        data_dict : dict
            Output of :func:`load_all_data`.
        train_indices : list or np.ndarray
            0-based indices of training samples within ``data_dict``.

        Returns
        -------
        GrindingScaler
            Self for chaining.
        """
        train_indices = np.asarray(train_indices)
        parts = parse_config(self.config)

        for key in parts:
            data_key = key
            if key == "physics":
                data_key = "physics_vector"
            if data_key not in data_dict or data_dict[data_key] is None:
                continue
            arr = data_dict[data_key][train_indices]

            if key in ("ae_spec", "vib_spec", "ae_mel", "vib_mel", "ae_logspec", "vib_logspec"):
                if not self.scale_specs:
                    continue
                scaler = StandardScaler()
                n = arr.shape[0]
                flat = arr.reshape(n, -1)
                scaler.fit(flat)
                self.scalers[key] = (scaler, arr.shape[1:])
            else:
                scaler = StandardScaler()
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                scaler.fit(arr)
                self.scalers[key] = scaler

        if self.scale_target and "targets" in data_dict:
            self.target_scaler = StandardScaler()
            self.target_scaler.fit(data_dict["targets"][train_indices].reshape(-1, 1))

        return self

    def transform(
        self, data_dict: Dict[str, Optional[np.ndarray]]
    ) -> Dict[str, Optional[np.ndarray]]:
        """
        Apply fitted scalers to a dataset dictionary.

        Parameters
        ----------
        data_dict : dict
            Dictionary of modality arrays.

        Returns
        -------
        dict
            Transformed dictionary (copies arrays).
        """
        result = dict(data_dict)
        for key, scaler in self.scalers.items():
            data_key = key
            if key == "physics":
                data_key = "physics_vector"
            if data_key not in result or result[data_key] is None:
                continue
            arr = result[data_key]
            if isinstance(scaler, tuple):
                sc, shape = scaler
                n = arr.shape[0]
                flat = arr.reshape(n, -1)
                scaled = sc.transform(flat)
                result[key] = scaled.reshape((n,) + shape)
            else:
                if arr.ndim == 1:
                    result[key] = scaler.transform(arr.reshape(-1, 1)).reshape(-1)
                else:
                    result[key] = scaler.transform(arr)

        if self.scale_target and self.target_scaler is not None and "targets" in result:
            result["targets"] = self.target_scaler.transform(
                result["targets"].reshape(-1, 1)
            ).reshape(-1)

        return result

    def fit_transform(
        self,
        data_dict: Dict[str, Optional[np.ndarray]],
        train_indices: Union[List[int], np.ndarray],
    ) -> Dict[str, Optional[np.ndarray]]:
        """Fit on training indices and return the transformed dictionary."""
        self.fit(data_dict, train_indices)
        return self.transform(data_dict)

    def inverse_transform_target(self, scaled_target: np.ndarray) -> np.ndarray:
        """
        Convert scaled target values back to original scale.

        Parameters
        ----------
        scaled_target : np.ndarray
            Array of scaled targets.

        Returns
        -------
        np.ndarray
            Original-scale targets.
        """
        if self.target_scaler is None:
            raise RuntimeError("Scaler was not configured to scale targets.")
        arr = np.atleast_2d(scaled_target)
        if arr.shape[1] != 1:
            arr = arr.reshape(-1, 1)
        return self.target_scaler.inverse_transform(arr).reshape(-1)


# ---------------------------------------------------------------------------
# Input shape / dimension helpers
# ---------------------------------------------------------------------------


def get_input_shapes(config: str) -> Dict[str, Tuple[int, ...]]:
    """
    Return a dictionary of input tensor shapes for a given configuration.

    Parameters
    ----------
    config : str
        One of :data:`VALID_CONFIGS`.

    Returns
    -------
    dict of str -> tuple
        Maps modality names to their tensor shapes.

    Raises
    ------
    ValueError
        If ``config`` is invalid.
    """
    if config not in VALID_CONFIGS:
        raise ValueError(f"Invalid config: {config!r}. Must be one of {VALID_CONFIGS}")
    parts = parse_config(config)
    shapes: Dict[str, Tuple[int, ...]] = {}
    if "ae_spec" in parts:
        shapes["ae_spec"] = (2, 300, 47)
    if "vib_spec" in parts:
        shapes["vib_spec"] = (3, 257, 13)
    if "ae_mel" in parts:
        shapes["ae_mel"] = (2, 64, 47)
    if "vib_mel" in parts:
        shapes["vib_mel"] = (3, 64, 13)
    if "ae_logspec" in parts:
        shapes["ae_logspec"] = (2, 300, 47)
    if "vib_logspec" in parts:
        shapes["vib_logspec"] = (3, 257, 13)
    if "ae_wst" in parts:
        shapes["ae_wst"] = (2, 217)
    if "vib_wst" in parts:
        shapes["vib_wst"] = (3, 217)
    if "ae_features" in parts:
        shapes["ae_features"] = (8,)
    if "vib_features" in parts:
        shapes["vib_features"] = (12,)
    if "physics" in parts:
        shapes["physics"] = (len(PHYSICS_KEYS) * len(AGG_FUNCS),)
    if "pp" in parts:
        shapes["pp"] = (3,)
    return shapes


def get_input_dims(config: str) -> Optional[int]:
    """
    Return the expected flat input dimension for MLP-based models.

    Configs that involve spectrograms return ``None`` because they are not
    flat vector inputs.

    Parameters
    ----------
    config : str
        One of :data:`VALID_CONFIGS`.

    Returns
    -------
    int or None
        Flat vector dimension, or None if the config contains spectrograms.

    Raises
    ------
    ValueError
        If ``config`` is not a valid configuration.
    """
    if config not in VALID_CONFIGS:
        raise ValueError(f"Invalid config: {config!r}. Must be one of {VALID_CONFIGS}")
    parts = parse_config(config)
    spectrogram_tokens = {"ae_spec", "vib_spec", "ae_mel", "vib_mel", "ae_logspec", "vib_logspec", "ae_wst", "vib_wst"}
    if any(p in spectrogram_tokens for p in parts):
        return None
    dim = 0
    if "ae_features" in parts:
        dim += len(AE_FEATURE_KEYS)
    if "vib_features" in parts:
        dim += len(VIB_FEATURE_KEYS)
    if "physics" in parts:
        dim += len(PHYSICS_KEYS) * len(AGG_FUNCS)
    if "pp" in parts:
        dim += 3
    return dim if dim > 0 else None


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


class GrindingDataset(Dataset):
    """
    PyTorch Dataset for grinding surface roughness prediction.

    For ``config=None`` (backward compatibility) returns the old 6-tuple:
    ``(physics_vector, ae_spec, vib_spec, pp, target, condition_id)``.

    For any valid config string, returns:
    ``(inputs_dict, target, condition_id)`` where ``inputs_dict`` contains one
    key per requested modality (e.g. ``"ae_spec"``, ``"ae_features"``, …).
    """

    def __init__(
        self,
        data_dict: Dict[str, Optional[np.ndarray]],
        config: Optional[str] = None,
        indices: Optional[Union[List[int], np.ndarray]] = None,
    ):
        """
        Parameters
        ----------
        data_dict : dict
            Dictionary of modality arrays (output of :func:`load_all_data` or
            after scaling).
        config : str or None
            Input configuration. None means old behaviour.
        indices : list or np.ndarray or None
            Subset indices to use. If None, all samples are used.
        """
        if config is not None and config not in VALID_CONFIGS:
            raise ValueError(f"Invalid config: {config!r}. Must be one of {VALID_CONFIGS}")
        self.data = data_dict
        self.config = config
        self.parts = parse_config(config) if config is not None else set()
        if indices is not None:
            self.indices = np.asarray(indices)
        else:
            self.indices = np.arange(len(data_dict["targets"]))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, ...], Tuple[Dict[str, torch.Tensor], torch.Tensor, int]]:
        real_idx = self.indices[idx]
        target = torch.tensor([self.data["targets"][real_idx]], dtype=torch.float32)
        condition_id = int(self.data["condition_ids"][real_idx])

        # Backward compatibility
        if self.config is None:
            physics_vector = torch.from_numpy(self.data["physics_vector"][real_idx].astype(np.float32))
            ae_spec = torch.from_numpy(self.data["ae_spec"][real_idx].astype(np.float32))
            vib_spec = torch.from_numpy(self.data["vib_spec"][real_idx].astype(np.float32))
            pp = torch.from_numpy(self.data["pp"][real_idx].astype(np.float32))
            return physics_vector, ae_spec, vib_spec, pp, target, condition_id

        inputs: Dict[str, torch.Tensor] = {}
        for key in self.parts:
            data_key = key
            if key == "physics":
                data_key = "physics_vector"
            arr = self.data.get(data_key)
            if arr is not None:
                inputs[key] = torch.from_numpy(arr[real_idx].astype(np.float32))
        return inputs, target, condition_id


# ---------------------------------------------------------------------------
# Convenience builder
# ---------------------------------------------------------------------------


def build_datasets(
    input_config: str,
    train_indices: List[int],
    val_indices: List[int],
    test_indices: List[int],
    scale_target: bool = False,
    scale_specs: bool = False,
    intermediate_dir: Path = INTERMEDIATE_DIR,
    parameters_xlsx: Path = PARAMETERS_XLSX,
    roughness_csv: Path = ROUGHNESS_CSV,
) -> Tuple[GrindingDataset, GrindingDataset, GrindingDataset, GrindingScaler]:
    """
    Build train / validation / test datasets with proper scaling.

    Parameters
    ----------
    input_config : str
        Input configuration (one of :data:`VALID_CONFIGS`).
    train_indices, val_indices, test_indices : list of int
        0-based indices relative to the loaded data (after missing-sample
        filtering). The three lists must be disjoint.
    scale_target : bool
        Whether to scale the target variable.
    scale_specs : bool
        Whether to scale spectrograms.
    intermediate_dir : Path
        Directory containing ``.npz`` files.
    parameters_xlsx : Path
        Path to ``parameters.xlsx``.
    roughness_csv : Path
        Path to ``surface roughness.csv``.

    Returns
    -------
    train_dataset : GrindingDataset
    val_dataset : GrindingDataset
    test_dataset : GrindingDataset
    scaler : GrindingScaler
        Fitted scaler instance.
    """
    data_dict = load_all_data(
        intermediate_dir=intermediate_dir,
        parameters_xlsx=parameters_xlsx,
        roughness_csv=roughness_csv,
        config=input_config,
    )

    n_samples = len(data_dict["targets"])
    for name, indices in [("train", train_indices), ("val", val_indices), ("test", test_indices)]:
        if any(i < 0 or i >= n_samples for i in indices):
            raise ValueError(f"{name} indices out of range [0, {n_samples})")

    scaler = GrindingScaler(input_config, scale_target=scale_target, scale_specs=scale_specs)
    scaler.fit(data_dict, np.array(train_indices))
    scaled = scaler.transform(data_dict)

    train_ds = GrindingDataset(scaled, input_config, train_indices)
    val_ds = GrindingDataset(scaled, input_config, val_indices)
    test_ds = GrindingDataset(scaled, input_config, test_indices)
    return train_ds, val_ds, test_ds, scaler
