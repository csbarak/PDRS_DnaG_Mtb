"""
MTB primase binding – distribution alignment to T7@700
Author: <you>
What this script does:
1) Loads MT 500/600/700 and T7 700 CSVs.
2) Performs within-MTB monotone alignment (600→500, 700→500) via quantile→quantile mapping.
3) Calibrates globally to T7@700 by learning a monotone map (500→T7) and applying it to all three MT powers.
4) Reports quantitative metrics (Spearman, KS, Wasserstein) before/after.
5) Plots histograms, Q–Q plots, and Rank–Rank checks.
6) Saves per-file CSVs with a new column 'F488_onT7'.

Dependencies:
  pandas, numpy, matplotlib, scipy, scikit-learn
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.isotonic import IsotonicRegression
from scipy.interpolate import PchipInterpolator
from scipy.stats import ks_2samp, spearmanr, ks_2samp, wasserstein_distance


# ---------------------------
# User-configurable parameters
# ---------------------------

# File paths (update if needed)
PATH_Ft_500 = r"data\Yp_NEW_DATA_500_new.csv"
PATH_Ft_600 = r"data\Yp_NEW_DATA_600_new.csv"
PATH_Ft_700 = r"data\Yp_NEW_DATA_700_new.csv"
PATH_T7_700 = r"data\T7_NEW_DATA_700_new.csv"

# Column names (update if needed)
F488_COL = "F488 Median"   # fluorescence column
ID_COL   = None            # e.g., "OligoID" or "Sequence"; set to None if unavailable

# Output directory for figures/CSVs
OUTDIR = "aligned_outputs"
os.makedirs(OUTDIR, exist_ok=True)

# Plot settings
BINS = 100
FIG_DPI = 140


# ---------------------------
# Utility: safe column fetch
# ---------------------------
def get_col_or_raise(df: pd.DataFrame, colname: str) -> np.ndarray:
    """Return df[colname] as float np.ndarray or raise a helpful error."""
    if colname not in df.columns:
        raise KeyError(
            f"Column '{colname}' not found. Existing columns:\n{list(df.columns)}"
        )
    return pd.to_numeric(df[colname], errors="coerce").values


# -------------------------------------
# Core: learn monotone quantile→quantile
# -------------------------------------
def learn_quantile_map(x_src, x_ref, n_q=2001, method="pchip"):
    """
    Learn a monotone mapping f: x_src -> x_ref by aligning quantiles.
    - Uses a dense quantile grid q in [0, 1].
    - 'isotonic' fits IsotonicRegression over (src_q, ref_q).
    - 'pchip' fits a monotone, C1-continuous interpolator (PCHIP).
    - Returns a function f that maps any array of x_src-values to x_ref-scale.

    Notes:
    * No winsorization here: if T7 covers [0, 1] and MT does not, we still map full ranges.
    * PCHIP is smooth and preserves monotonicity; isotonic is robust to plateaus (saturation).
    """
    x_src = np.asarray(x_src, float)
    x_ref = np.asarray(x_ref, float)

    # Remove NaNs/infs independently from each array (marginal quantiles)
    x_src = x_src[np.isfinite(x_src)]
    x_ref = x_ref[np.isfinite(x_ref)]

    # Build an inclusive quantile grid (0..1) to preserve edges (0 and 1 if present)
    q = np.linspace(0.0, 1.0, n_q)
    # 'method' kw defaults changed in newer numpy; 'linear' is standard and fine here
    # Use nanquantile for robustness (though we've filtered already)
    src_q = np.nanquantile(x_src, q, method="linear")
    ref_q = np.nanquantile(x_ref, q, method="linear")

    if method == "isotonic":
        iso = IsotonicRegression(increasing=True)
        iso.fit(src_q, ref_q)
        # clamp to observed src range to avoid wild extrapolation
        lo, hi = src_q[0], src_q[-1]
        return lambda x: iso.predict(np.clip(np.asarray(x, float), lo, hi))
    elif method == "pchip":
        # PCHIP requires strictly increasing x; compress ties from src_q
        # Keep first occurrence for each unique src_q (monotone non-decreasing)
        unique_src, idx = np.unique(src_q, return_index=True)
        unique_ref = ref_q[idx]

        # If too few unique points remain (e.g., constant array), fall back to isotonic
        if unique_src.size < 2:
            iso = IsotonicRegression(increasing=True)
            iso.fit(src_q, ref_q)
            lo, hi = src_q[0], src_q[-1]
            return lambda x: iso.predict(np.clip(np.asarray(x, float), lo, hi))

        try:
            f = PchipInterpolator(unique_src, unique_ref, extrapolate=True)
            return lambda x: f(np.asarray(x, float))
        except Exception:
            # Fallback: isotonic if PCHIP still complains (e.g., numerical issues)
            iso = IsotonicRegression(increasing=True)
            iso.fit(src_q, ref_q)
            lo, hi = src_q[0], src_q[-1]
            return lambda x: iso.predict(np.clip(np.asarray(x, float), lo, hi))
    else:
        raise ValueError("method must be 'isotonic' or 'pchip'")


# ---------------------------
# Metrics & plotting helpers
# ---------------------------
def report_metrics(ref, arr, label):
    """
    Print Spearman rank correlation, KS statistic/p-value, and 1D Wasserstein distance
    comparing 'arr' against 'ref'.
    """
    ref = np.asarray(ref, float)
    arr = np.asarray(arr, float)

    # Remove NaNs if any
    mask = np.isfinite(ref) & np.isfinite(arr)
    ref, arr = ref[mask], arr[mask]

    rho, _ = spearmanr(ref, arr)
    ks_stat, ks_p = ks_2samp(ref, arr)
    wd = wasserstein_distance(ref, arr)

    print(f"{label:<20s} | Spearman={rho:7.3f} | KS={ks_stat:6.3f} (p={ks_p:.3g}) | WD={wd:.5f}")


def plot_hist_compare(ref, arr, title, fname=None, bins=BINS):
    """Overlaid histograms of ref vs arr."""
    plt.figure(figsize=(6, 4), dpi=FIG_DPI)
    plt.hist(ref, bins=bins, density=True, alpha=0.5, label="T7_700")
    plt.hist(arr, bins=bins, density=True, alpha=0.5, label=title)
    plt.title(f"Histogram: {title} vs T7_700")
    plt.xlabel("F488 (scaled)")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    if fname:
        plt.savefig(os.path.join(OUTDIR, fname))
    plt.close()


def qq_plot(ref, arr, title, fname=None, n_q=2001):
    """Simple Q–Q plot: quantiles of ref vs quantiles of arr."""
    ref = np.asarray(ref, float)
    arr = np.asarray(arr, float)
    q = np.linspace(0, 1, n_q)
    qa = np.quantile(ref, q, method="linear")
    qb = np.quantile(arr, q, method="linear")

    lo = float(min(qa.min(), qb.min()))
    hi = float(max(qa.max(), qb.max()))

    plt.figure(figsize=(5.5, 5.5), dpi=FIG_DPI)
    plt.plot(qa, qb, '.', ms=2)
    plt.plot([lo, hi], [lo, hi], 'r--', lw=1)
    plt.xlabel("Quantiles of T7_700")
    plt.ylabel(f"Quantiles of {title}")
    plt.title(f"Q–Q: {title} vs T7_700")
    plt.tight_layout()
    if fname:
        plt.savefig(os.path.join(OUTDIR, fname))
    plt.close()


def rank_rank(x_ref500, x_other, title, fname=None):
    """
    Rank–Rank plot against MT_500 (for within-MTB alignment check).
    We compare ranks in the 500-scale vs the mapped series.
    """
    x_ref500 = np.asarray(x_ref500, float)
    x_other = np.asarray(x_other, float)

    # Handle NaNs
    mask = np.isfinite(x_ref500) & np.isfinite(x_other)
    x_ref500 = x_ref500[mask]
    x_other = x_other[mask]

    # Dense rank via argsort(argsort())
    r1 = np.argsort(np.argsort(x_ref500))
    r2 = np.argsort(np.argsort(x_other))

    plt.figure(figsize=(5.5, 5.0), dpi=FIG_DPI)
    plt.scatter(r1, r2, s=2, alpha=0.5)
    n = len(r1)
    plt.plot([0, n], [0, n], 'r--', lw=1)
    plt.title(f"{title} (Rank–Rank vs 500)")
    plt.xlabel("Rank in MT_500")
    plt.ylabel(f"Rank in {title}")
    plt.tight_layout()
    if fname:
        plt.savefig(os.path.join(OUTDIR, fname))
    plt.close()


def eval_distribution_similarity(
    ref, arr, name="sample",
    ks_thr=0.12, wd_thr=0.03,
    make_plots=False, n_q=2001
):
    """
    Quick similarity test of 'arr' against a reference distribution 'ref' (e.g., T7_700).
    Computes:
      - KS statistic (lower is better)
      - Wasserstein distance (raw) and normalized by the reference range (lower is better)
      - Spearman rank correlation (for rank preservation; higher is better)
    Then returns PASS/FAIL based on thresholds for KS and normalized Wasserstein.

    Parameters
    ----------
    ref : array-like
        Reference values (e.g., T7 F488 column).
    arr : array-like
        Candidate values on the same scale (e.g., Ft_500 or Ft_500_onT7).
    name : str
        Label used in printing and plots.
    ks_thr : float
        Threshold for KS statistic. PASS if KS <= ks_thr.
    wd_thr : float
        Threshold for normalized Wasserstein (wd / (max(ref) - min(ref))). PASS if <= wd_thr.
    make_plots : bool
        If True, shows Histogram + Q–Q plot (quick visual sanity).
    n_q : int
        Number of quantile points for Q–Q plot.

    Returns
    -------
    dict
        {
          "KS": float,
          "KS_p": float,
          "WD_raw": float,
          "WD_norm": float,
          "Spearman": float,
          "PASS": bool
        }
    """
    ref = np.asarray(ref, float)
    arr = np.asarray(arr, float)

    # Filter NaNs
    m = np.isfinite(ref) & np.isfinite(arr)
    ref = ref[m]; arr = arr[m]

    # Metrics
    ks_stat, ks_p = ks_2samp(ref, arr)
    wd_raw = wasserstein_distance(ref, arr)
    ref_range = (np.nanmax(ref) - np.nanmin(ref)) or 1.0
    wd_norm = wd_raw / ref_range
    rho, _ = spearmanr(ref, arr)

    # Decision
    pass_ks = ks_stat <= ks_thr
    pass_wd = wd_norm <= wd_thr
    passed = pass_ks and pass_wd

    # Print compact summary
    print(f"{name:>15s} | KS={ks_stat:.3f} (p={ks_p:.3g}) | "
          f"WD={wd_raw:.4f} (norm={wd_norm:.4f}) | Spearman={rho:.3f} "
          f"| PASS={'YES' if passed else 'NO'}")

    # Optional quick visuals
    if make_plots:
        # Histogram
        plt.figure(figsize=(6,4), dpi=140)
        plt.hist(ref, bins=100, density=True, alpha=0.5, label="REF")
        plt.hist(arr, bins=100, density=True, alpha=0.5, label=name)
        plt.xlabel("value"); plt.ylabel("density"); plt.title(f"Histogram vs REF: {name}")
        plt.legend(); plt.tight_layout(); plt.show()

        # Q–Q plot
        q = np.linspace(0, 1, n_q)
        qa = np.quantile(ref, q)
        qb = np.quantile(arr, q)
        lo = float(min(qa.min(), qb.min())); hi = float(max(qa.max(), qb.max()))
        plt.figure(figsize=(5.5,5.5), dpi=140)
        plt.plot(qa, qb, '.', ms=2)
        plt.plot([lo, hi], [lo, hi], 'r--', lw=1)
        plt.xlabel("Quantiles of REF"); plt.ylabel(f"Quantiles of {name}")
        plt.title(f"Q–Q vs REF: {name}"); plt.tight_layout(); plt.show()

    return {
        "KS": ks_stat, "KS_p": ks_p,
        "WD_raw": wd_raw, "WD_norm": wd_norm,
        "Spearman": rho, "PASS": passed
    }

# ---------------------------
# Main workflow
# ---------------------------
def main():
    # 1) Load CSVs
    primase500_df = pd.read_csv(PATH_Ft_500)
    primase600_df = pd.read_csv(PATH_Ft_600)
    primase700_df = pd.read_csv(PATH_Ft_700)
    t7_700_df = pd.read_csv(PATH_T7_700)

    Ft_500_onT7_df = pd.read_csv(r"aligned_outputs\Ec_500_onT7.csv")
    Ft_500_onT7 = Ft_500_onT7_df["F488_onT7"].values
    Ft_600_onT7_df = pd.read_csv(r"aligned_outputs\Ec_600_onT7.csv")
    Ft_600_onT7 = Ft_600_onT7_df["F488_onT7"].values
    Ft_700_onT7_df = pd.read_csv(r"aligned_outputs\Ec_700_onT7.csv")
    Ft_700_onT7 = Ft_700_onT7_df["F488_onT7"].values
    primase_500 = primase500_df[F488_COL].values
    primase_600 = primase600_df[F488_COL].values
    primase_700 = primase700_df[F488_COL].values
    T7_700 = t7_700_df[F488_COL].values

    # --- Run the similarity test (generic over all primases) ---
    primases = {
        "primase_500": Ft_500_onT7,
        "primase_600": Ft_600_onT7,
        "primase_700": Ft_700_onT7,
    }
    results = {k: eval_distribution_similarity(T7_700, v, name=f"{k}_raw", make_plots=True)
               for k, v in primases.items()}

    # Policy: succeed if any PASS (set to False to require all)
    ANY_PASS_OK = True
    any_pass = any(r.get("PASS", False) for r in results.values())
    all_pass = all(r.get("PASS", False) for r in results.values())

    if (ANY_PASS_OK and any_pass) or (not ANY_PASS_OK and all_pass):
        print("\n✅ Similarity thresholds satisfied (policy=ANY) — using raw data as-is.")
        return
    else:
        failing = [k for k, r in results.items() if not r.get("PASS", False)]
        print("\n⚠️ The following primases did NOT pass — proceeding with mapping to T7:", ", ".join(failing))

        # Optional: keep an ID to merge back later
        if ID_COL is not None and ID_COL in primase500_df.columns:
            id_SA500 = primase500_df[ID_COL]
        else:
            id_SA500 = None

        # 2) Extract fluorescence vectors
        primase_500 = get_col_or_raise(primase500_df, F488_COL)
        primase_600 = get_col_or_raise(primase600_df, F488_COL)
        primase_700 = get_col_or_raise(primase700_df, F488_COL)
        T7_700 = get_col_or_raise(t7_700_df, F488_COL)

        # 3) Within-MTB alignment: 600→500 and 700→500 (use isotonic: robust to plateaus/saturation)
        f_600_to_500 = learn_quantile_map(primase_600, primase_500, method="isotonic")
        f_700_to_500 = learn_quantile_map(primase_700, primase_500, method="isotonic")

        primase_600_on500 = f_600_to_500(primase_600)
        primase_700_on500 = f_700_to_500(primase_700)

        # 4) Global calibration to T7@700: learn 500→T7 (use PCHIP for smooth monotone map)
        f_500_to_T7 = learn_quantile_map(primase_500, T7_700, method="pchip")

        primase_500_onT7 = f_500_to_T7(primase_500)
        primase_600_onT7 = f_500_to_T7(primase_600_on500)
        primase_700_onT7 = f_500_to_T7(primase_700_on500)

        # 5) Quantitative checks – BEFORE vs AFTER (vs T7)
        print("\n== BEFORE mapping (raw vs T7_700) ==")
        report_metrics(T7_700, primase_500, "primase_500 (raw)")
        report_metrics(T7_700, primase_600, "primase_600 (raw)")
        report_metrics(T7_700, primase_700, "primase_700 (raw)")

        print("\n== AFTER mapping to T7-scale ==")
        report_metrics(T7_700, primase_500_onT7, "primase_500_onT7")
        report_metrics(T7_700, primase_600_onT7, "primase_600_onT7")
        report_metrics(T7_700, primase_700_onT7, "primase_700_onT7")

        # 6) Plots – histograms & Q–Q (vs T7)
        plot_hist_compare(T7_700, primase_500,      "primase_500 (raw)",      "hist_primase500_raw.png")
        plot_hist_compare(T7_700, primase_600,      "primase_600 (raw)",      "hist_primase600_raw.png")
        plot_hist_compare(T7_700, primase_700,      "primase_700 (raw)",      "hist_primase700_raw.png")

        plot_hist_compare(T7_700, primase_500_onT7, "primase_500_onT7",       "hist_primase500_onT7.png")
        plot_hist_compare(T7_700, primase_600_onT7, "primase_600_onT7",       "hist_primase600_onT7.png")
        plot_hist_compare(T7_700, primase_700_onT7, "primase_700_onT7",       "hist_primase700_onT7.png")

        qq_plot(T7_700, primase_500,      "primase_500 (raw)", "qq_primase500_raw.png")
        qq_plot(T7_700, primase_600,      "primase_600 (raw)", "qq_primase600_raw.png")
        qq_plot(T7_700, primase_700,      "primase_700 (raw)", "qq_primase700_raw.png")
        qq_plot(T7_700, primase_500_onT7, "primase_500_onT7",  "qq_primase500_onT7.png")
        qq_plot(T7_700, primase_600_onT7, "primase_600_onT7",  "qq_primase600_onT7.png")
        qq_plot(T7_700, primase_700_onT7, "primase_700_onT7",  "qq_primase700_onT7.png")

        # 7) Within-MTB Rank–Rank check against 500 (stage-1 alignment sanity)
        rank_rank(primase_500, primase_600_on500, "primase_600_on500", "rankrank_600_on500.png")
        rank_rank(primase_500, primase_700_on500, "primase_700_on500", "rankrank_700_on500.png")

        # 8) Save mapped values back to CSVs (preserve original df columns + new F488_onT7)
        primase500_df["F488_onT7"] = primase_500_onT7
        primase600_df["F488_onT7"] = primase_600_onT7
        primase700_df["F488_onT7"] = primase_700_onT7

        out500 = os.path.join(OUTDIR, "Yp_500_onT7.csv")
        out600 = os.path.join(OUTDIR, "Yp_600_onT7.csv")
        out700 = os.path.join(OUTDIR, "Yp_700_onT7.csv")

        primase500_df.to_csv(out500, index=False)
        primase600_df.to_csv(out600, index=False)
        primase700_df.to_csv(out700, index=False)

        print(f"\nSaved CSVs:\n  {out500}\n  {out600}\n  {out700}")
        print(f"Figures saved in: {os.path.abspath(OUTDIR)}")


if __name__ == "__main__":
    main()
