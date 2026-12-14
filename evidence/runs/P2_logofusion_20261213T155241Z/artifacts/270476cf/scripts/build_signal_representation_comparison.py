"""Combine canonical LOGO results across representations into one table."""
from pathlib import Path
import pandas as pd

TABLE_DIR = Path("reports/evidence/tables")

GROUP_MAP = {
    "pp": "Process params",
    "ae_features+vib_features+pp": "Time-domain features",
    "ae_features+vib_features": "Time-domain features",
    "ae_features+vib_features+physics": "Time-domain features",
    "ae_features+vib_features+physics+pp": "Time-domain features",
    "ae_spec": "Spectrogram",
    "vib_spec": "Spectrogram",
    "ae_spec+vib_spec": "Spectrogram",
    "ae_spec+vib_spec+pp": "Spectrogram",
    "ae_logspec": "dB-z spectrogram",
    "vib_logspec": "dB-z spectrogram",
    "ae_logspec+vib_logspec": "dB-z spectrogram",
    "ae_logspec+vib_logspec+pp": "dB-z spectrogram",
    "ae_mel": "Log-mel spectrogram",
    "vib_mel": "Log-mel spectrogram",
    "ae_mel+vib_mel": "Log-mel spectrogram",
    "ae_mel+vib_mel+pp": "Log-mel spectrogram",
    "ae_wst": "WST",
    "vib_wst": "WST",
    "ae_wst+vib_wst": "WST",
    "ae_wst+vib_wst+pp": "WST",
}

def fmt(m, s):
    return f"{m:.4f} ± {s:.4f}"

def main():
    cols = ["model", "config", "mae_mean", "mae_std", "mse_mean", "mse_std", "r2_mean", "r2_std"]
    overall = pd.read_csv(TABLE_DIR / "full_results_logo_only.csv", usecols=cols + ["n_folds"])
    overall = overall.rename(columns={"n_folds": "folds"})
    wst = pd.read_csv(TABLE_DIR / "wst_results.csv", usecols=cols + ["folds"])
    combined = pd.concat([overall, wst], ignore_index=True)
    combined["group"] = combined["config"].map(GROUP_MAP).fillna("Other")
    best_idx = combined.groupby("group")["mae_mean"].idxmin()
    best = combined.loc[best_idx].copy()
    best["MAE (µm)"] = best.apply(lambda r: fmt(r["mae_mean"], r["mae_std"]), axis=1)
    best["MSE"] = best.apply(lambda r: fmt(r["mse_mean"], r["mse_std"]), axis=1)
    best["R²"] = best.apply(lambda r: fmt(r["r2_mean"], r["r2_std"]), axis=1)
    # Sort by our preferred order
    order = ["dB-z spectrogram", "Log-mel spectrogram", "Spectrogram", "WST", "Time-domain features", "Process params", "Other"]
    best["group"] = pd.Categorical(best["group"], categories=order, ordered=True)
    best = best.sort_values("mae_mean")
    out = best[["group", "model", "config", "MAE (µm)", "MSE", "R²", "folds"]]
    md_path = TABLE_DIR / "signal_representation_comparison.md"
    csv_path = TABLE_DIR / "signal_representation_comparison.csv"
    out.to_csv(csv_path, index=False)
    with open(md_path, "w") as f:
        f.write("# Best LOGO-only result per signal representation\n\n")
        f.write(out.to_markdown(index=False))
        f.write("\n")
    print(f"Saved {md_path} and {csv_path}")

if __name__ == "__main__":
    main()
