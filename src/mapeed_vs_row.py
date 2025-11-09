# Quick proof: raw vs mapped (and optional vs T7)
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau, ks_2samp, wasserstein_distance
from sklearn.linear_model import LinearRegression

def _col(path, col):
    s = pd.read_csv(path)[col]
    return pd.to_numeric(s, errors="coerce").to_numpy()

def _percentile(x):
    r = np.argsort(np.argsort(x)); return (r+1)/(len(x)+1)

def compare_raw_mapped(raw_path, mapped_path, col="F488 Median", name="sample",
                       t7_path=None, ks_thr=0.12, wd_thr=0.03):
    raw    = _col(raw_path, col)
    mapped = _col(mapped_path, col)
    m = np.isfinite(raw) & np.isfinite(mapped)
    raw, mapped = raw[m], mapped[m]

    # --- 1) Rank preservation (raw vs mapped) ---
    rho, _ = spearmanr(raw, mapped)
    tau, _ = kendalltau(raw, mapped)
    dperc = np.abs(_percentile(raw) - _percentile(mapped))
    d_med, d_p95 = np.median(dperc), np.quantile(dperc, 0.95)

    # --- 2) Bias check (mid-range regression) ---
    lo, hi = np.quantile(raw, 0.05), np.quantile(raw, 0.95)
    mid = (raw>=lo) & (raw<=hi)
    lr = LinearRegression().fit(raw[mid].reshape(-1,1), mapped[mid])
    slope, intercept, r2 = float(lr.coef_[0]), float(lr.intercept_), float(lr.score(raw[mid].reshape(-1,1), mapped[mid]))

    print(f"[{name}] Rank: Spearman={rho:.3f}, Kendall τ={tau:.3f}, Δperc median={d_med:.3f}, p95={d_p95:.3f}")
    print(f"[{name}] Bias (5–95%): mapped ≈ {slope:.3f}*raw + {intercept:.3f} | R²={r2:.3f}")

    # --- 3) Optional: distribution similarity to T7 (mapped vs T7) ---
    if t7_path:
        ref = _col(t7_path, col)
        mm = np.isfinite(ref) & np.isfinite(mapped)
        ref, mapped2 = ref[mm], mapped[mm]
        ks, _ = ks_2samp(ref, mapped2)
        wd = wasserstein_distance(ref, mapped2)
        ref_rng = (np.nanmax(ref) - np.nanmin(ref)) or 1.0
        wd_norm = wd / ref_rng
        gate = (ks <= ks_thr) and (wd_norm <= wd_thr)
        print(f"[{name}] vs T7: KS={ks:.3f}, WD_norm={wd_norm:.4f} | PASS={'YES' if gate else 'NO'}")

    return {
        "Spearman": rho, "Kendall": tau,
        "DeltaPerc_median": d_med, "DeltaPerc_p95": d_p95,
        "Slope": slope, "Intercept": intercept, "R2": r2
    }

def compare_single_csv(path, raw_col="F488 Median", mapped_col="F488_onT7", name="sample",
                       t7_path=None, ks_thr=0.12, wd_thr=0.03):
    """Compare raw vs mapped when both columns are in the same CSV (e.g., *_onT7.csv).
    - path: CSV that contains both raw_col and mapped_col.
    - t7_path: optional reference CSV to test mapped vs T7 distribution (same column name as raw_col).
    Prints the same metrics as compare_raw_mapped and returns a dict of results.
    """
    df = pd.read_csv(path)
    if raw_col not in df.columns or mapped_col not in df.columns:
        raise KeyError(f"Columns not found in {path}: need '{raw_col}' and '{mapped_col}'. Have: {list(df.columns)}")
    raw = pd.to_numeric(df[raw_col], errors="coerce").to_numpy()
    mapped = pd.to_numeric(df[mapped_col], errors="coerce").to_numpy()

    m = np.isfinite(raw) & np.isfinite(mapped)
    raw, mapped = raw[m], mapped[m]

    # --- 1) Rank preservation ---
    rho, _ = spearmanr(raw, mapped)
    tau, _ = kendalltau(raw, mapped)
    dperc = np.abs(_percentile(raw) - _percentile(mapped))
    d_med, d_p95 = np.median(dperc), np.quantile(dperc, 0.95)

    # --- 2) Bias check (mid-range regression) ---
    lo, hi = np.quantile(raw, 0.05), np.quantile(raw, 0.95)
    mid = (raw>=lo) & (raw<=hi)
    lr = LinearRegression().fit(raw[mid].reshape(-1,1), mapped[mid])
    slope, intercept, r2 = float(lr.coef_[0]), float(lr.intercept_), float(lr.score(raw[mid].reshape(-1,1), mapped[mid]))

    print(f"[{name}] Rank: Spearman={rho:.3f}, Kendall τ={tau:.3f}, Δperc median={d_med:.3f}, p95={d_p95:.3f}")
    print(f"[{name}] Bias (5–95%): mapped ≈ {slope:.3f}*raw + {intercept:.3f} | R²={r2:.3f}")

    # --- 3) Optional: distribution similarity to T7 (mapped vs T7) ---
    if t7_path:
        ref = _col(t7_path, raw_col)
        mm = np.isfinite(ref) & np.isfinite(mapped)
        ref, mapped2 = ref[mm], mapped[mm]
        ks, _ = ks_2samp(ref, mapped2)
        wd = wasserstein_distance(ref, mapped2)
        ref_rng = (np.nanmax(ref) - np.nanmin(ref)) or 1.0
        wd_norm = wd / ref_rng
        gate = (ks <= ks_thr) and (wd_norm <= wd_thr)
        print(f"[{name}] vs T7: KS={ks:.3f}, WD_norm={wd_norm:.4f} | PASS={'YES' if gate else 'NO'}")

    return {
        "Spearman": rho, "Kendall": tau,
        "DeltaPerc_median": d_med, "DeltaPerc_p95": d_p95,
        "Slope": slope, "Intercept": intercept, "R2": r2
    }

# דוגמה: קובץ אחד שמכיל גם Raw וגם Mapped (כמו בתמונה ששלחת)
compare_single_csv(
    path=r"aligned_outputs\Yp_700_onT7.csv",
    raw_col="F488 Median",
    mapped_col="F488_onT7",
    name="Yp_700",
    t7_path=r"data\T7_NEW_DATA_700_new.csv"  # אופציונלי
)

# עוד דוגמה (600/700):
# compare_raw_mapped(r"data\primase_Ba_600.csv", r"aligned_outputs\primase_Ba_600_onT7.csv", name="Ba_600", t7_path=r"...")
# compare_raw_mapped(r"data\primase_Ba_700.csv", r"aligned_outputs\primase_Ba_700_onT7.csv", name="Ba_700", t7_path=r"...")
