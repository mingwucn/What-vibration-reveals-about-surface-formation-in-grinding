#!/usr/bin/env python3
"""Generate the small manuscript supplementary tables from archived CSVs.

This guarantees that the most scrutinised results---full-LOGO MC-dropout,
RF OOB coverage, seed-repeat comparisons, and the frequency-band
ablation---are reproducible from the exact CSVs stored in the repository.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports" / "evidence"
MANUSCRIPT_P1_MAIN = ROOT / "Manuscript_P1" / "main"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {path}")


def rf_oob_coverage() -> None:
    df = pd.read_csv(REPORTS / "tables" / "supp_rf_oob_intervals.csv")
    per = (
        df.groupby("condition_id")
        .agg(
            n=("y_true", "count"),
            coverage=("covered", "mean"),
            mean_width=("interval_width", "mean"),
            mae=("y_true", lambda x: (x - df.loc[x.index, "y_pred"]).abs().mean()),
        )
        .reset_index()
    )
    rows = []
    for _, r in per.iterrows():
        rows.append(
            f"{int(r['condition_id'])} & {int(r['n'])} & {r['coverage']*100:.1f}\\% & {r['mean_width']:.4f} & {r['mae']:.4f} \\\\"
        )
    body = "\n".join(rows)
    tex = (
        "\\begin{tabular}{@{}lcccc@{}}\n"
        "\\toprule\n"
        "Condition & Passes & Coverage (\\%) & Mean width ($\\upmu$m) & MAE ($\\upmu$m) \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_rf_oob_coverage.tex", tex)


def mcdropout_full_logo() -> None:
    path = (
        REPORTS
        / "uncertainty"
        / "mc_dropout_per_condition_ResNetVibCNN_vib_spec_logo_all.csv"
    )
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        rows.append(
            f"{int(r['condition_id'])} & {int(r['n'])} & {r['coverage']*100:.1f}\\% & {r['mean_width']:.5f} & {r['mae']:.5f} \\\\"
        )
    # summary row
    total_n = int(df["n"].sum())
    total_cov = df["covered"].sum() / total_n * 100 if "covered" in df.columns else float("nan")
    if "covered" not in df.columns:
        # coverage is already a fraction; compute weighted
        total_cov = (df["coverage"] * df["n"]).sum() / total_n * 100
    mean_width = (df["mean_width"] * df["n"]).sum() / total_n
    mean_mae = (df["mae"] * df["n"]).sum() / total_n
    rows.append(
        f"All & {total_n} & {total_cov:.1f}\\% & {mean_width:.5f} & {mean_mae:.5f} \\\\"
    )
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Full 16-fold LOGO MC-dropout coverage per condition\n"
        "(ResNetVibCNN on Vib-dB).}\\label{tab:supp-mcdropout-full-logo}\n"
        "\\begin{tabular}{@{}lcccc@{}}\n"
        "\\toprule\n"
        "Condition & Passes & Coverage (\\%) & Mean width ($\\upmu$m) & MAE ($\\upmu$m) \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_mcdropout_full_logo.tex", tex)


def seed_repeat() -> None:
    df = pd.read_csv(REPORTS / "tables" / "seed_repeat_per_condition_mae.csv")
    order = [
        "RandomForestModel",
        "ResNetVibCNN",
        "ResNetAECNN",
        "ChannelAttentionCNN",
        "ResNetFusion",
        "BilinearFusionNetwork",
        "TrajectoryCNN",
    ]

    # RF-only table
    rf = df[df["model"] == "RandomForestModel"].sort_values("condition")
    rf_rows = "\n".join(
        f"{int(r['condition'])} & {r['seed_avg_mae']:.4f} \\\\"
        for _, r in rf.iterrows()
    )
    rf_tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Per-condition seed-averaged LOGO MAE for the equal-budget current random forest (AE-dB-z + Vib-dB-z). Each outer fold uses the same 14 canonical training conditions as the repeated neural baselines; values are averaged over five random seeds.}\n"
        "\\label{tab:supp-seed-repeat-rf}\n"
        "\\begin{tabular}{@{}cc@{}}\n"
        "\\toprule\n"
        "Condition & Seed-averaged MAE ($\\upmu$m) \\\\\n"
        "\\midrule\n"
        f"{rf_rows}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_seed_repeat_rf.tex", rf_tex)

    # All models table
    pivot = df.pivot(index="condition", columns="model", values="seed_avg_mae")
    pivot = pivot[[m for m in order if m in pivot.columns]]
    compact_headers = {
        "RandomForestModel": "RF",
        "ResNetVibCNN": "Vib-CNN",
        "ResNetAECNN": "AE-CNN",
        "ChannelAttentionCNN": "CA-CNN",
        "ResNetFusion": "Fusion",
        "BilinearFusionNetwork": "Bilinear",
        "TrajectoryCNN": "Trajectory",
    }
    header = " & ".join(compact_headers[m] for m in pivot.columns)
    rows = []
    for condition, row in pivot.iterrows():
        vals = " & ".join(f"{v:.4f}" for v in row.values)
        rows.append(f"{int(condition)} & {vals} \\\\")
    body = "\n".join(rows)
    all_tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Seed-averaged per-condition LOGO MAE ($\\upmu$m) for the equal-budget 14-condition random forest and six repeated deep-learning baselines. Headers abbreviate ResNetVibCNN (Vib-CNN), ResNetAECNN (AE-CNN), ChannelAttentionCNN (CA-CNN), ResNetFusion (Fusion), BilinearFusionNetwork (Bilinear), and TrajectoryCNN (Trajectory).}\n"
        "\\label{tab:supp-seed-repeat-all}\n"
        "\\small\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}cccccccc@{}}\n"
        "\\toprule\n"
        f"Condition & {header} \\\\ \\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_seed_repeat_all.tex", all_tex)

    # Seed-level MAEs
    seed = pd.read_csv(REPORTS / "tables" / "seed_repeat_seed_level_maes.csv")
    seed_config_labels = {
        "ae-logspec+vib-logspec": "AE-dB-z + Vib-dB-z",
        "ae-spec": "AE-dB",
        "vib-spec": "Vib-dB",
        "ae-spec+vib-spec+physics": "AE-dB + Vib-dB + physics",
        "ae-spec+vib-spec+physics+pp": "AE-dB + Vib-dB + physics + PP",
        "vib-trajectory": "Vib trajectory",
    }
    rows = []
    for _, r in seed.iterrows():
        model = r["Model"]
        config = seed_config_labels.get(r["Config"], r["Config"].replace("_", "\\_"))
        vals = " & ".join(f"{r[f'Seed {42 + i}']:.4f}" for i in range(5))
        rows.append(f"{model} & \\texttt{{{config}}} & {vals} \\\\")
    body = "\n".join(rows)
    tex = (
        "\\begin{tabular}{@{}llccccc@{}}\n"
        "\\toprule\n"
        "Model & Config & Seed 42 & Seed 43 & Seed 44 & Seed 45 & Seed 46 \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\n"
        "\\medskip\n"
        "\\noindent\\emph{Note:} each per-seed value is the unweighted mean of that\n"
        "seed's 16 condition-level LOGO MAEs; for every model, the mean of the five\n"
        "per-seed values equals the condition-averaged value implied by\n"
        "Table~\\ref{tab:supp-seed-repeat-all}.\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_seed_level_maes.tex", tex)

    tests = pd.read_csv(REPORTS / "tables" / "seed_repeat_wilcoxon_tests.csv")
    test_rows = []
    for _, r in tests.sort_values("model_b").iterrows():
        test_rows.append(
            f"{_clean_model(str(r['model_b']))} & "
            f"\\texttt{{{_clean_config(str(r['config_b']))}}} & "
            f"{float(r['mean_mae_a']):.4f} & {float(r['mean_mae_b']):.4f} & "
            f"{float(r['wilcoxon_statistic']):.1f} & "
            f"{float(r['pvalue_raw']):.6e} & {float(r['pvalue_holm']):.6e} \\\\"
        )
    tex = (
        "\\begin{tabular}{@{}llccccc@{}}\n"
        "\\toprule\n"
        "Repeated baseline & Input & RF MAE & Baseline MAE & $W$ & $p$ raw & $p$ Holm "
        + r"\\"
        + "\n"
        "\\midrule\n"
        + "\n".join(test_rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
        + "\n\\medskip\n"
        + "\\noindent\\emph{Note:} tests are computed on the unrounded\n"
        + "seed-averaged per-condition MAEs in\n"
        + "\\texttt{seed\\_repeat\\_per\\_condition\\_mae.csv}; recomputing them\n"
        + "from the 4-decimal values printed above introduces ties and shifts\n"
        + "the exact $p$-values, though no significance decision changes.\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_seed_repeat_wilcoxon.tex", tex)


def calibration_per_condition() -> None:
    df = pd.read_csv(REPORTS / "tables" / "rf_calibration_strategies.csv")
    strategies = [
        "Global OOB scaled",
        "Condition-aware k-NN",
        "Split conformal (1 calib condition)",
        "Naive residual 95%",
    ]
    pivot = df.pivot(index="test_condition", columns="strategy", values="coverage")
    pivot = pivot[strategies].sort_index()
    rows = []
    for condition, row in pivot.iterrows():
        vals = " & ".join(f"{v * 100:.1f}\\%" for v in row.values)
        rows.append(f"{int(condition)} & {vals} \\\\")
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Per-condition coverage (\\%) of the four nominal 95\\%\n"
        "interval strategies for the 15-condition RF uncertainty variant under\n"
        "16-fold LOGO (source: \\texttt{rf\\_calibration\\_strategies.csv}).\n"
        "Condition~7 is the frontier outlier: three strategies give 0\\%\n"
        "coverage and split conformal reaches only 15\\%.}\n"
        "\\label{tab:supp-calibration-per-condition}\n"
        "\\small\n"
        "\\begin{tabular}{@{}ccccc@{}}\n"
        "\\toprule\n"
        "Condition & Global OOB & k-NN & Split conformal & Naive residual \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_calibration_per_condition.tex", tex)


def frequency_ablation() -> None:
    df = pd.read_csv(REPORTS / "tables" / "rf_frequency_ablation.csv")
    label_map = {
        "Full AE + Vib": "Full AE + Vib",
        "AE >1 MHz removed": "AE \\textgreater 1~MHz removed",
        "Vib 2-15 kHz removed": "Vib 2--15~kHz removed",
        "Both removed": "Both removed",
    }
    rows = []
    for _, r in df.iterrows():
        label = label_map.get(r["config"], r["config"])
        rows.append(f"{label} & {r['mae']:.4f} \\\\")
    body = "\n".join(rows)
    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Evaluation-time frequency-band masking for the 15-condition robustness RF under 16-fold LOGO. Only the test condition is excluded; this is not an exact ablation of the 14-condition current benchmark RF.}\\label{tab:frequency-ablation}\n"
        "\\begin{tabular}{@{}lc@{}}\n"
        "\\toprule\n"
        "Input & MAE ($\\upmu$m) \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_frequency_ablation.tex", tex)

def _clean_config(config: str) -> str:
    """Map raw config strings to manuscript-friendly labels."""
    mapping = {
        "ae_logspec+vib_logspec": "AE-dB-z + Vib-dB-z",
        "vib_logspec": "Vib-dB-z",
        "ae_spec+vib_spec": "AE-dB + Vib-dB",
        "ae_spec+vib_spec+physics": "AE-dB + Vib-dB + phys",
        "ae_spec": "AE-dB",
        "vib_spec": "Vib-dB",
        "vib_wst": "Vib-WST",
        "ae_features+vib_features+pp": "AE/Vib feats + PP",
        "ae_spec+vib_spec+physics+pp": "AE-dB + Vib-dB + phys + PP",
        "vib_trajectory": "Vib trajectory",
    }
    return mapping.get(config, config.replace("_", "-"))


def _clean_model(model: str) -> str:
    mapping = {
        "RandomForestModel": "RF",
        "ResNetVibCNN": "ResNetVibCNN",
        "ResNetAECNN": "ResNetAECNN",
        "ChannelAttentionCNN": "ChannelAttentionCNN",
        "LightGBMModel": "LightGBM",
        "RidgeRegressionModel": "Ridge",
        "ShallowMLPModel": "Shallow MLP",
        "BilinearFusionNetwork": "BilinearFusion",
    }
    return mapping.get(model, model)


def _format_p(p: float) -> str:
    if p < 0.001:
        return f"{p:.2e}".replace("e-0", "e-").replace("e-", "e-")
    return f"{p:.4f}"


def _holm_row(r) -> str:
    comparison = str(r["comparison"])
    # Replace any remaining underscores with hyphens for text-safe output.
    comparison = comparison.replace("_", "-")
    comparison = {
        "Best RF (transparent ML) vs Best DL": "Best RF (auditable ML) vs Best DL",
        "RF spectrogram vs Ridge spectrogram": "RF dB vs Ridge dB",
        "RF spectrogram vs Shallow MLP features": "RF dB vs Shallow MLP features",
        "RF vib-spec vs ResNetVibCNN vib-spec": "RF on Vib-dB vs ResNetVibCNN on Vib-dB",
        "RF AE+VIB logspec vs RF VIB logspec": "RF on AE-dB-z + Vib-dB-z vs RF on Vib-dB-z",
        "RF logspec vs RF spec": "RF on dB-z vs RF on dB",
        "LightGBM WST vib vs ResNetVibCNN vib-spec": "LightGBM on Vib-WST vs ResNetVibCNN on Vib-dB",
        "RF on AE-spec vs ResNetAECNN on AE-spec": "RF on AE-dB vs ResNetAECNN on AE-dB",
        "RF AE-spec vs ResNetAECNN": "RF AE-dB vs ResNetAECNN",
        "ResNetAECNN vs ChannelAttentionCNN": "ResNetAECNN vs ChannelAttentionCNN",
        "ResNetVibCNN vs ResNetAECNN": "ResNetVibCNN vs ResNetAECNN",
    }.get(comparison, comparison)
    return (
        f"{comparison} & {float(r['mean_mae_a']):.4f} & {float(r['mean_mae_b']):.4f} & "
        f"{float(r['hl_diff']):.4f} & "
        f"[{float(r['hl_ci_lower']):.4f}, {float(r['hl_ci_upper']):.4f}] & "
        f"{float(r['rank_biserial']):.2f} & "
        f"{_format_p(float(r['p_raw']))} & {_format_p(float(r['p_Holm']))}"
    )


def holm_tables() -> int:
    df = pd.read_csv(REPORTS / "tables" / "supp_holm_full_family.csv")
    # Full family supplementary table
    rows = [_holm_row(r) + " \\\\" for _, r in df.iterrows()]
    body = "\n".join(rows)
    tex = (
        "\\begin{tabular}{@{}lccccccc@{}}\n"
        "\\toprule\n"
        "Comparison & MAE A & MAE B & HL $\\Delta$ & 95\\% CI & $r_{rb}$ & $p$ raw & $p$ Holm \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
    )
    write(MANUSCRIPT_P1_MAIN / "supp_holm_table.tex", tex)

    # Selected nine comparisons for the main text Table 8
    selected_indices = [0, 1, 2, 4, 5, 7, 11, 12, 13]  # 0-based rows from the CSV
    selected = df.iloc[selected_indices].reset_index(drop=True)
    rows = [_holm_row(r) + " \\\\" for _, r in selected.iterrows()]
    body = "\n".join(rows)
    tex = (
        "\\begin{tabular}{@{}lccccccc@{}}\n"
        "\\toprule\n"
        "Comparison & MAE A & MAE B & HL $\\Delta$ & 95\\% CI & $r_{rb}$ & $p$ raw & $p$ Holm \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
    )
    write(MANUSCRIPT_P1_MAIN / "statistical_comparison_table.tex", tex)
    return 0


def main() -> int:
    rf_oob_coverage()
    mcdropout_full_logo()
    seed_repeat()
    calibration_per_condition()
    frequency_ablation()
    holm_tables()
    return 0


if __name__ == "__main__":
    sys.exit(main())
