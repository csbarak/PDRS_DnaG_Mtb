from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def _ensure_outdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def detect_value_columns(df: pd.DataFrame, base_prefix: str = "F488 Median_") -> List[str]:
    return [c for c in df.columns if c.startswith(base_prefix)]


def compute_rank_correlations(df: pd.DataFrame, value_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Spearman and Kendall correlation matrices using pairwise valid observations
    spearman = df[value_cols].corr(method="spearman", min_periods=1)
    kendall = df[value_cols].corr(method="kendall", min_periods=1)
    return spearman, kendall


def plot_correlation_heatmap(mat: pd.DataFrame, title: str, out_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def rank_scatter(df: pd.DataFrame, col_x: str, col_y: str, out_path: Path) -> None:
    # Compute ranks (1 = strongest/highest value)
    rnk_x = df[col_x].rank(ascending=False, method="average")
    rnk_y = df[col_y].rank(ascending=False, method="average")
    plt.figure(figsize=(6, 5))
    plt.scatter(rnk_x, rnk_y, s=10, alpha=0.5)
    lim = [0, max(rnk_x.max(), rnk_y.max()) * 1.02]
    plt.plot(lim, lim, color="red", linestyle="--", linewidth=1)
    plt.xlim(lim)
    plt.ylim(lim)
    plt.xlabel(f"Rank in {col_x} (1=strongest)")
    plt.ylabel(f"Rank in {col_y} (1=strongest)")
    plt.title(f"Rank concordance: {col_x} vs {col_y}")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def percentile_shift(df: pd.DataFrame, value_cols: List[str]) -> pd.DataFrame:
    # Percentile ranks per column (0..1), then pairwise deltas (y - x)
    pct = pd.DataFrame({c: df[c].rank(pct=True) for c in value_cols})
    return pct


def plot_percentile_shift_hist(pct_df: pd.DataFrame, col_x: str, col_y: str, out_path: Path) -> None:
    delta = pct_df[col_y] - pct_df[col_x]
    plt.figure(figsize=(6, 4))
    sns.histplot(delta, bins=40, kde=True)
    plt.axvline(0, color="red", linestyle="--", linewidth=1)
    plt.xlabel(f"Percentile change ({col_y} - {col_x})")
    plt.title("Distribution of percentile rank changes")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def top_k_overlap(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    ks: List[float] = [0.01, 0.05, 0.1, 0.2],
) -> pd.DataFrame:
    n = len(df)
    rows = []
    for k in ks:
        k_abs = max(1, int(round(n * k)))
        top_a = set(df[col_a].nlargest(k_abs).index)
        top_b = set(df[col_b].nlargest(k_abs).index)
        overlap = len(top_a & top_b)
        jaccard = overlap / len(top_a | top_b) if (top_a | top_b) else 0.0
        rows.append({"k_frac": k, "k_count": k_abs, "overlap": overlap, "overlap_frac": overlap / k_abs, "jaccard": jaccard})
    return pd.DataFrame(rows)


def plot_topk_overlap(df_ov: pd.DataFrame, title: str, out_path: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(df_ov["k_frac"], df_ov["overlap_frac"], marker="o")
    plt.ylim(0, 1)
    plt.xlabel("Top-k fraction")
    plt.ylabel("Overlap fraction")
    plt.title(title)
    plt.grid(False, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def run_intensity_consistency(
    input_csv: str,
    output_dir: str = "results/intensity_consistency",
    base_prefix: str = "F488 Median_",
) -> None:
    in_path = Path(input_csv)
    out_dir = Path(output_dir)
    _ensure_outdir(out_dir)

    df = pd.read_csv(in_path)
    value_cols = detect_value_columns(df, base_prefix=base_prefix)
    if len(value_cols) < 2:
        raise ValueError(f"Expected at least 2 intensity columns matching prefix '{base_prefix}', got {value_cols}")

    # Rank correlations
    spearman, kendall = compute_rank_correlations(df, value_cols)
    spearman.to_csv(out_dir / "spearman_matrix.csv")
    kendall.to_csv(out_dir / "kendall_matrix.csv")
    plot_correlation_heatmap(spearman, "Spearman rank correlation", out_dir / "corr_spearman.png")
    plot_correlation_heatmap(kendall, "Kendall tau correlation", out_dir / "corr_kendall.png")

    # Rank scatter plots for all pairs
    for i in range(len(value_cols)):
        for j in range(i + 1, len(value_cols)):
            col_x, col_y = value_cols[i], value_cols[j]
            rank_scatter(df, col_x, col_y, out_dir / f"rank_scatter_{col_x}_vs_{col_y}.png")

    # Percentile ranks + shifts (store)
    pct = percentile_shift(df, value_cols)
    pct.to_csv(out_dir / "percentile_ranks.csv", index=False)
    # Plot shifts for first and last intensity (e.g., 500 vs 700)
    first, last = value_cols[0], value_cols[-1]
    plot_percentile_shift_hist(pct, first, last, out_dir / f"percentile_shift_hist_{first}_to_{last}.png")

    # Top-k overlap curves for first vs last
    ov = top_k_overlap(df, first, last)
    ov.to_csv(out_dir / f"topk_overlap_{first}_vs_{last}.csv", index=False)
    plot_topk_overlap(ov, f"Top-k overlap: {first} vs {last}", out_dir / f"topk_overlap_{first}_vs_{last}.png")

    # Small text summary
    summary_txt = out_dir / "summary.txt"
    with summary_txt.open("w", encoding="utf-8") as f:
        f.write("Intensity consistency summary\n")
        f.write(f"Input: {in_path}\n")
        f.write(f"Columns analyzed: {value_cols}\n")
        f.write("\nSpearman rank correlation (higher is better):\n")
        f.write(str(spearman))
        f.write("\n\nKendall tau correlation:\n")
        f.write(str(kendall))


def main():
    # Run with defaults (no CLI args required)
    input_csv = r"data\Ec_NEW_DATA_combined.csv"
    output_dir = r"results\intensity_consistency\Ec"
    prefix = "F488 Median_"
    run_intensity_consistency(input_csv, output_dir, base_prefix=prefix)


if __name__ == "__main__":
    main()
