
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Primase EDA → unified summary table (v2)
Adds support for additional Excel/CSV files:
- center_mean_weighted
- center_extremes_within_flen2/3
- flank_ranking_flen2/3
- stats_overall
- master_cells (light)
- flank_summary_overall
- center_flank_summaries/ (searches glob inside)
"""

import json
import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import pandas as pd
try:
    import yaml  # optional, for YAML configs
except Exception:
    yaml = None

# -------------------- CONFIG --------------------
PARENT_DIR = Path(r"results")    # search under the run-scoped results folder
PRIMASE_GLOB = "primase_*_train_data"
OUTPUT_DIR = Path("./_primase_summary_output")
TOP_KMERS = 3

# canonical filenames (without extension). We'll try both CSV and Excel.
BASENAMES = {
    "score_stats": "score_statistics",
    "sequence_stats": "sequence_statistics",
    "gt_vs_ag": "summary_GT_vs_AG",
    "kmer_stats": "middle_kmers_statistics",
    "center_mean_weighted": "center_mean_weighted",
    "center_extremes_flen2": "center_extremes_within_flen2",
    "center_extremes_flen3": "center_extremes_within_flen3",
    "flank_ranking_flen2": "flank_ranking_flen2",
    "flank_ranking_flen3": "flank_ranking_flen3",
    "stats_overall": "stats_overall",
    "master_cells": "master_cells",
    "flank_summary_overall": "flank_summary_overall",
    "gt_stratified": "stratified_middle3_tests",
}

CENTER_FLANK_SUBDIRS = ["center_flank_summaries", "flank_by_center"]
CENTER_FLANK_GLOB = "flank_summary_center_*"  # supports .csv/.xlsx

# Runtime verbosity (set via --verbose)
VERBOSE = False
AUDIT = False
COLUMNS_CFG: Dict[str, object] = {}

def _log(msg: str):
    if VERBOSE:
        print(msg)

# -------------------- IO helpers --------------------

def _find_table(folder: Path, basename: str) -> Optional[Path]:
    """Find file by basename with allowed suffixes (csv/xlsx/xls) in folder."""
    for suf in (".csv", ".xlsx", ".xls"):
        p = folder / f"{basename}{suf}"
        if p.exists():
            return p
    return None

def _read_table(path: Path) -> Optional[pd.DataFrame]:
    if not path or not path.exists():
        return None
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        elif path.suffix.lower() in (".xlsx", ".xls"):
            return pd.read_excel(path)
        else:
            return None
    except Exception as e:
        print(f"[WARN] Failed reading {path.name}: {e}")
        return None

def _load_columns_config(path: Optional[Path]) -> Dict[str, object]:
    """Load a columns configuration from JSON or YAML. Schema:
    {
      "sources": {
        "gt_vs_ag": {
          "prefix": "gt_vs_ag_",
          "filter": {"column": "level", "equals": "global"},
          "columns": [
            {"name": "N_GT_rich"},
            {"name": "p_value", "as": "p"}
          ]
        }
      }
    }
    """
    if not path:
        return {}
    if not path.exists():
        print(f"[WARN] Columns-config not found: {path}")
        return {}
    try:
        if path.suffix.lower() in (".json",):
            return json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix.lower() in (".yaml", ".yml"):
            if yaml is None:
                print("[WARN] PyYAML not installed; provide a JSON config or install PyYAML.")
                return {}
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        else:
            print(f"[WARN] Unsupported config extension: {path.suffix}")
            return {}
    except Exception as e:
        print(f"[WARN] Failed reading columns-config {path}: {e}")
        return {}

def _maybe_find_in_subfolders(folder: Path, basename: str) -> Optional[Path]:
    """Try direct, then common EDA subfolders (eda/, eda/center_flank_summaries), then one-level subfolders."""
    # direct
    p = _find_table(folder, basename)
    if p:
        _log(f"[find] {folder.name}: found '{basename}' in root")
        return p

    # common EDA layout
    eda_dir = folder / "eda"
    if eda_dir.exists():
        p = _find_table(eda_dir, basename)
        if p:
            _log(f"[find] {folder.name}: found '{basename}' in eda/")
            return p
        # Look in known EDA subfolders
        known_subdirs = [
            "flank_overall",          # for flank_summary_overall.*
            "gt_enrichment",          # for summary_GT_vs_AG.*
            "mid_kmers",              # for middle_kmers_statistics.*
        ] + CENTER_FLANK_SUBDIRS       # for per-center summaries
        for subname in known_subdirs:
            subdir = eda_dir / subname
            if subdir.exists():
                p = _find_table(subdir, basename)
                if p:
                    _log(f"[find] {folder.name}: found '{basename}' in eda/{subname}/")
                    return p
        # As a fallback, scan any one-level subfolder inside eda/
        for sub in eda_dir.iterdir():
            if sub.is_dir():
                p = _find_table(sub, basename)
                if p:
                    _log(f"[find] {folder.name}: found '{basename}' in eda/{sub.name}/ (generic)")
                    return p

    # one-level generic subfolders
    for sub in folder.iterdir():
        if sub.is_dir():
            p = _find_table(sub, basename)
            if p:
                _log(f"[find] {folder.name}: found '{basename}' in {sub.name}/")
                return p
    return None

def _glob_center_flank(folder: Path) -> List[Path]:
    """Find per-center summary files both directly and under eda/center_flank_summaries."""
    paths: List[Path] = []
    eda_dir = folder / "eda"
    cf_dirs = [(eda_dir / sub) for sub in CENTER_FLANK_SUBDIRS]
    for suf in (".csv", ".xlsx", ".xls"):
        # eda/center_flank_summaries or eda/flank_by_center
        for cf_dir in cf_dirs:
            if cf_dir.exists():
                paths += list(cf_dir.glob(f"{CENTER_FLANK_GLOB}{suf}"))
        # eda/
        if eda_dir.exists():
            paths += list(eda_dir.glob(f"{CENTER_FLANK_GLOB}{suf}"))
        # folder/
        paths += list(folder.glob(f"{CENTER_FLANK_GLOB}{suf}"))
    paths = sorted({p for p in paths})
    _log(f"[glob] {folder.name}: found {len(paths)} center files")
    return paths

# -------------------- generic utils --------------------
def _best_numeric_series(df: pd.DataFrame):
    num = df.select_dtypes('number')
    if num.empty:
        return pd.Series(dtype=float)
    pref = [c for c in num.columns if re.search(r"(score|mean|avg|value)", c, re.I)]
    return num[pref[0]] if pref else num.iloc[:, 0]

def _choose_row_score(
    df: pd.DataFrame,
    prefer_patterns: Optional[List[str]] = None,
    exclude_patterns: Optional[List[str]] = None,
    standardize: bool = False,
) -> Tuple[pd.Series, str]:
    """
    Return a per-row score series and a human-readable basis string.
    - prefer_patterns: regex patterns to prioritize a single numeric column.
    - exclude_patterns: regex patterns to drop numeric columns (e.g., counts, p-values).
    - standardize: if True and using multiple columns, z-score each column and average per row.
    """
    num = df.select_dtypes('number')
    if num.empty:
        return pd.Series(dtype=float), "no_numeric"

    # Exclude unwanted columns
    cols = num.columns.tolist()
    if exclude_patterns:
        keep = []
        for c in cols:
            if any(re.search(p, str(c), re.I) for p in exclude_patterns):
                continue
            keep.append(c)
        num = num[keep] if keep else num

    # Prefer a single column by pattern
    if prefer_patterns:
        for pat in prefer_patterns:
            matches = [c for c in num.columns if re.search(pat, str(c), re.I)]
            if matches:
                return num[matches[0]].astype(float), f"col:{matches[0]}"

    # If multiple columns, optionally standardize and average
    if num.shape[1] > 1:
        if standardize:
            z = (num - num.mean()) / (num.std(ddof=0).replace(0, 1.0))
            return z.mean(axis=1, numeric_only=True), f"z-avg:{'+'.join(map(str, num.columns))}"
        # else plain mean
        return num.mean(axis=1, numeric_only=True), f"avg:{'+'.join(map(str, num.columns))}"

    # Single numeric column fallback
    return num.iloc[:, 0].astype(float), f"col:{num.columns[0]}"

def _flatten_single_row(df: pd.DataFrame, prefix: str) -> Dict[str, object]:
    if df is None or df.empty:
        return {}
    row = df.iloc[0]
    out = {}
    for col, val in row.items():
        safe = re.sub(r"\s+", "_", str(col)).strip()
        out[f"{prefix}{safe}"] = val
    return out

def _pivot_metric_value(df: pd.DataFrame, key=("metric","value")) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    cols_lower = [c.lower() for c in df.columns]
    try:
        k = cols_lower.index(key[0])
        v = cols_lower.index(key[1])
        return df[[df.columns[k], df.columns[v]]].set_index(df.columns[k]).T
    except ValueError:
        return None

def _extract_by_config(name_key: str, df: Optional[pd.DataFrame]) -> Dict[str, object]:
    """Flatten columns per user config for a given source name_key.
    - Applies optional row filter (equals), then flattens selected columns from the first row.
    - Respects optional renaming (as) and 'optional' flag.
    """
    if df is None or df.empty:
        return {}
    spec = (COLUMNS_CFG or {}).get("sources", {}).get(name_key)
    if not spec:
        return {}

    df2 = df.copy()
    # Apply filter if specified
    filt = spec.get("filter") or {}
    fcol = filt.get("column")
    fval = filt.get("equals")
    if fcol is not None and fcol in df2.columns and fval is not None:
        df2 = df2[df2[fcol] == fval]
        _log(f"[config] {name_key}: filter {fcol}=={fval} -> {len(df2)} rows")
    if df2.empty:
        return {}

    if len(df2) > 1:
        _log(f"[config] {name_key}: multiple rows after filter; using first row")
    row = df2.iloc[0]

    prefix = spec.get("prefix", f"{name_key}_")
    out: Dict[str, object] = {}
    for item in spec.get("columns", []):
        cname = item.get("name")
        alias = item.get("as", cname)
        optional = bool(item.get("optional", False))
        if cname in df2.columns:
            out[f"{prefix}{alias}"] = row[cname]
        else:
            if not optional:
                _log(f"[config] {name_key}: MISSING required column '{cname}'")
    return out

# -------------------- feature extractors --------------------
def ex_score_stats(df: pd.DataFrame) -> Dict[str, object]:
    if df is None or df.empty:
        return {}
    if len(df) == 1:
        return _flatten_single_row(df, "score_")
    piv = _pivot_metric_value(df)
    if piv is not None:
        return _flatten_single_row(piv, "score_")
    num = df.select_dtypes('number')
    if not num.empty:
        return {
            "score_mean": float(num.stack().mean()),
            "score_std": float(num.stack().std())
        }
    return {}

def ex_seq_stats(df: pd.DataFrame) -> Dict[str, object]:
    if df is None or df.empty:
        return {}
    if len(df) == 1:
        return _flatten_single_row(df, "seq_")
    piv = _pivot_metric_value(df)
    if piv is not None:
        return _flatten_single_row(piv, "seq_")
    return {}

def ex_gt_vs_ag(df: pd.DataFrame) -> Dict[str, object]:
    if df is None or df.empty:
        return {}
    if len(df) == 1:
        return _flatten_single_row(df, "gt_vs_ag_")
    piv = _pivot_metric_value(df, key=("comparison","enrichment"))
    if piv is not None:
        return _flatten_single_row(piv, "gt_vs_ag_")
    return {}

def ex_kmer_stats(df: pd.DataFrame, top_k=3) -> Dict[str, object]:
    if df is None or df.empty:
        return {}
    # guess kmer column
    kcol = None
    for c in df.columns:
        if re.fullmatch(r"[kK]mer", str(c)) or re.search(r"(mer|seq|pattern)", str(c), re.I):
            kcol = c
            break
    if kcol is None:
        return {}
    score = _best_numeric_series(df)
    if score.empty:
        return {}
    order = score.rank(method="first", ascending=False).sort_values().index
    top = df.loc[order].head(top_k).reset_index(drop=True)
    out = {}
    # Determine numeric and preferred score columns from the DataFrame
    num_cols = top.select_dtypes('number').columns.tolist()
    score_pref_cols = [c for c in num_cols if re.search(r"(score|mean|avg|value)", str(c), re.I)]
    chosen_score_col = score_pref_cols[0] if score_pref_cols else (num_cols[0] if num_cols else None)

    for i, row in top.iterrows():
        # K-mer label
        try:
            out[f"kmer_top{i+1}"] = row[kcol]
        except Exception:
            out[f"kmer_top{i+1}"] = str(row.get(kcol, ""))

        # Score value
        if chosen_score_col is not None and chosen_score_col in top.columns:
            try:
                out[f"kmer_top{i+1}_score"] = float(row[chosen_score_col])
            except Exception:
                pass
    return out

def ex_center_strength_from_table(
    df: pd.DataFrame,
    prefix: str = "center_",
    prefer_patterns: Optional[List[str]] = None,
    standardize: bool = False,
) -> Dict[str, object]:
    """
    Generic: take any table that has a 'center' column OR treat entire table numeric means.
    Return strongest/weakest centers by mean of numeric columns.
    """
    if df is None or df.empty:
        return {}
    if "center" in [c.lower() for c in df.columns]:
        # normalize center column name
        cidx = [c.lower() for c in df.columns].index("center")
        center_col = df.columns[cidx]
        # Exclude common non-score columns (counts, p-values, ranks)
        exclude = [r"^(n|count|num|freq|pct|percent)", r"p[_-]?value", r"mannwhitney|cliffs|rank"]
        score_series, basis = _choose_row_score(
            df,
            prefer_patterns=prefer_patterns,
            exclude_patterns=exclude,
            standardize=standardize,
        )
        if score_series.empty:
            return {}
        tmp = pd.DataFrame({"center": df[center_col].astype(str), "score": score_series})
        tmp = tmp.dropna()
    else:
        # fallback: treat as a single-row summary table
        num = df.select_dtypes('number')
        if num.empty:
            return {}
        # Cannot infer center labels; only provide global stats
        return {f"{prefix}table_mean": float(num.stack().mean())}

    if tmp.empty:
        return {}

    tmp = tmp.sort_values("score", ascending=False)
    strongest = tmp.iloc[0]
    weakest = tmp.iloc[-1]
    return {
        f"{prefix}strongest": strongest["center"],
        f"{prefix}strongest_score": float(strongest["score"]),
        f"{prefix}weakest": weakest["center"],
        f"{prefix}weakest_score": float(weakest["score"]),
        f"{prefix}basis_used": basis,
    }

def ex_flank_summary_overall(df: pd.DataFrame) -> Dict[str, object]:
    if df is None or df.empty:
        return {}
    # Try to surface a few generic overall stats
    num = df.select_dtypes('number')
    if num.empty:
        return {}
    return {
        "flank_overall_mean": float(num.stack().mean()),
        "flank_overall_std": float(num.stack().std())
    }

def ex_flank_summary_overall_full(df: pd.DataFrame, prefix="flank_overall_") -> Dict[str, object]:
    """From flank_summary_overall: include ALL flanks with columns flank_id, n, mean, median.
    Produces columns like flank_overall_<flank>_n, flank_overall_<flank>_mean, flank_overall_<flank>_median.
    """
    if df is None or df.empty:
        return {}
    cols = {c.lower(): c for c in df.columns}
    c_id = next((cols[k] for k in cols if k in ("flank_id", "flank")), None)
    c_n = next((cols[k] for k in cols if k in ("n", "total_n", "n_total")), None)
    c_mean = next((cols[k] for k in cols if k == "mean" or "mean" in k), None)
    c_median = next((cols[k] for k in cols if k == "median" or "median" in k), None)
    if c_id is None:
        return {}
    out: Dict[str, object] = {}
    for _, row in df.iterrows():
        fid = str(row[c_id])
        if c_n is not None:
            out[f"{prefix}{fid}_n"] = row[c_n]
        if c_mean is not None:
            out[f"{prefix}{fid}_mean"] = row[c_mean]
        if c_median is not None:
            out[f"{prefix}{fid}_median"] = row[c_median]
    return out

def ex_gt_stratified_top(df: pd.DataFrame, top_n=5, prefix="gt_enrich_m3_") -> Dict[str, object]:
    """From stratified_middle3_tests: take the first top_n rows and flatten selected stats.
    Columns: N_GT_rich, N_AG_rich, mean_GT, mean_AG, median_GT, median_AG, diff_mean, MannWhitneyU, p_value, Cliffs_delta.
    Also include the middle3 identifier if a suitable column exists.
    """
    if df is None or df.empty:
        return {}
    cols = {c.lower(): c for c in df.columns}
    # guess middle3 column
    c_m3 = next((cols[k] for k in cols if k in ("middle3", "center", "kmer", "mid_kmer")), None)
    want_keys = [
        "N_GT_rich", "N_AG_rich", "mean_GT", "mean_AG", "median_GT", "median_AG",
        "diff_mean", "MannWhitneyU", "p_value", "Cliffs_delta"
    ]
    # map case-insensitively
    def find_col(name: str) -> Optional[str]:
        nl = name.lower()
        return next((orig for low, orig in cols.items() if low == nl), None)

    mapped = {name: find_col(name) for name in want_keys}
    out: Dict[str, object] = {}
    head = df.head(top_n)
    for i, (_, row) in enumerate(head.iterrows(), start=1):
        if c_m3 is not None:
            out[f"{prefix}{i}_middle3"] = row[c_m3]
        for name, orig in mapped.items():
            if orig is not None:
                out[f"{prefix}{i}_" + name] = row[orig]
    return out

def ex_mid_kmer_top(df: pd.DataFrame, top_n=3, prefix="midkmer_") -> Dict[str, object]:
    """From middle_kmers_statistics: take first top_n rows (or by count desc if available)
    and extract count, mean, std, min plus the kmer label.
    """
    if df is None or df.empty:
        return {}
    cols = {c.lower(): c for c in df.columns}
    c_kmer = next((cols[k] for k in cols if k in ("kmer", "middle_kmer", "mid_kmer", "pattern")), None)
    c_count = next((cols[k] for k in cols if k == "count"), None)
    c_mean = next((cols[k] for k in cols if k == "mean"), None)
    c_std = next((cols[k] for k in cols if k == "std"), None)
    c_min = next((cols[k] for k in cols if k == "min"), None)
    # As requested: take the first top_n rows by file order (no sorting)
    head = df.head(top_n)
    out: Dict[str, object] = {}
    for i, (_, row) in enumerate(head.iterrows(), start=1):
        if c_kmer is not None:
            out[f"{prefix}top{i}_kmer"] = row[c_kmer]
        if c_count is not None:
            out[f"{prefix}top{i}_count"] = row[c_count]
        if c_mean is not None:
            out[f"{prefix}top{i}_mean"] = row[c_mean]
        if c_std is not None:
            out[f"{prefix}top{i}_std"] = row[c_std]
        if c_min is not None:
            out[f"{prefix}top{i}_min"] = row[c_min]
    return out

# -------------------- specific extractors (as requested) --------------------
def ex_center_extremes(df: pd.DataFrame, prefix: str, top_n=3, bottom_n=3) -> Dict[str, object]:
    """From center_extremes_within_flen2/3: return top N and bottom N centers
    with columns: best_flank, best_mean, worst_flank, worst_mean, delta.
    Sort by 'delta' if present, else by (best_mean - worst_mean).
    """
    if df is None or df.empty:
        return {}
    cols = {c.lower(): c for c in df.columns}
    need = {
        "center": next((cols[k] for k in cols if k == "center" or "center" in k), None),
        "best_flank": next((cols[k] for k in cols if k == "best_flank"), None),
        "best_mean": next((cols[k] for k in cols if k == "best_mean"), None),
        "worst_flank": next((cols[k] for k in cols if k == "worst_flank"), None),
        "worst_mean": next((cols[k] for k in cols if k == "worst_mean"), None),
        "delta": next((cols[k] for k in cols if k == "delta"), None),
    }
    dfx = df.copy()
    if need["delta"] is not None:
        dfx = dfx.sort_values(need["delta"], ascending=False)
    else:
        # compute delta on the fly
        if need["best_mean"] is None or need["worst_mean"] is None:
            return {}
        dfx = dfx.assign(__delta__=dfx[need["best_mean"]] - dfx[need["worst_mean"]])
        need["delta"] = "__delta__"
        dfx = dfx.sort_values("__delta__", ascending=False)

    out: Dict[str, object] = {}
    # top N
    top = dfx.head(top_n)
    for i, (_, row) in enumerate(top.iterrows(), start=1):
        if need["center"] is not None:
            out[f"{prefix}top{i}_center"] = row[need["center"]]
        out[f"{prefix}top{i}_best_flank"] = row.get(need["best_flank"])
        out[f"{prefix}top{i}_best_mean"] = row.get(need["best_mean"])
        out[f"{prefix}top{i}_worst_flank"] = row.get(need["worst_flank"])
        out[f"{prefix}top{i}_worst_mean"] = row.get(need["worst_mean"])
        out[f"{prefix}top{i}_delta"] = row.get(need["delta"]) 

    # bottom N
    bot = dfx.tail(bottom_n)
    bot = bot.sort_values(need["delta"], ascending=True)
    for i, (_, row) in enumerate(bot.iterrows(), start=1):
        if need["center"] is not None:
            out[f"{prefix}bottom{i}_center"] = row[need["center"]]
        out[f"{prefix}bottom{i}_best_flank"] = row.get(need["best_flank"])
        out[f"{prefix}bottom{i}_best_mean"] = row.get(need["best_mean"])
        out[f"{prefix}bottom{i}_worst_flank"] = row.get(need["worst_flank"])
        out[f"{prefix}bottom{i}_worst_mean"] = row.get(need["worst_mean"])
        out[f"{prefix}bottom{i}_delta"] = row.get(need["delta"]) 
    return out

def ex_center_mean_weighted_top(df: pd.DataFrame, prefix: str, top_n=5) -> Dict[str, object]:
    """From center_mean_weighted: return top N rows by mean_weighted with n_total."""
    if df is None or df.empty:
        return {}
    cols = {c.lower(): c for c in df.columns}
    col_center = next((cols[k] for k in cols if k == "center" or "center" in k), None)
    col_meanw = next((cols[k] for k in cols if k in ("mean_weighted", "mean_weight", "weighted_mean")), None)
    col_ntotal = next((cols[k] for k in cols if k in ("n_total", "total_n", "n")), None)
    if col_meanw is None:
        return {}
    dfx = df.sort_values(col_meanw, ascending=False)
    out: Dict[str, object] = {}
    for i, (_, row) in enumerate(dfx.head(top_n).iterrows(), start=1):
        if col_center is not None:
            out[f"{prefix}top{i}_center"] = row[col_center]
        out[f"{prefix}top{i}_mean_weighted"] = row[col_meanw]
        if col_ntotal is not None:
            out[f"{prefix}top{i}_n_total"] = row[col_ntotal]
    return out

def ex_flank_ranking_top(df: pd.DataFrame, prefix: str, top_n=5) -> Dict[str, object]:
    """From flank_ranking_flen2/3: return top N flanks by mean_weighted and include
    flank_id, total_n, mean_weighted, std_across_centers.
    """
    if df is None or df.empty:
        return {}
    cols = {c.lower(): c for c in df.columns}
    c_flank = next((cols[k] for k in cols if k in ("flank_id", "flank")), None)
    c_totaln = next((cols[k] for k in cols if k in ("total_n", "n_total", "n")), None)
    c_meanw = next((cols[k] for k in cols if k in ("mean_weighted", "mean_weight", "weighted_mean")), None)
    c_std = next((cols[k] for k in cols if "std_across_centers" in k or k == "std"), None)
    if c_meanw is None:
        return {}
    dfx = df.sort_values(c_meanw, ascending=False)
    out: Dict[str, object] = {}
    rows_iter = dfx.iterrows() if (top_n is None or top_n == 0) else dfx.head(top_n).iterrows()
    for i, (_, row) in enumerate(rows_iter, start=1):
        if c_flank is not None:
            out[f"{prefix}top{i}_flank_id"] = row[c_flank]
        if c_totaln is not None:
            out[f"{prefix}top{i}_total_n"] = row[c_totaln]
        out[f"{prefix}top{i}_mean_weighted"] = row[c_meanw]
        if c_std is not None:
            out[f"{prefix}top{i}_std_across_centers"] = row[c_std]
    return out

# -------------------- orchestrator --------------------
def process_one_primase(folder: Path) -> Tuple[Dict[str, object], Dict[str, List[str]]]:
    row: Dict[str, object] = {"primase": folder.name}
    diag = {"found": [], "missing": []}
    audits: List[Dict[str, object]] = []

    def load(name_key: str) -> Optional[pd.DataFrame]:
        p = _maybe_find_in_subfolders(folder, BASENAMES[name_key])
        if p:
            diag["found"].append(p.name)
            _log(f"[load] {folder.name}: {BASENAMES[name_key]} -> {p.name}")
            df = _read_table(p)
            if AUDIT:
                audits.append({
                    "primase": folder.name,
                    "source": name_key,
                    "path": str(p),
                    "rows": 0 if df is None else int(len(df)),
                    "cols": 0 if df is None else int(df.shape[1]),
                    "columns": [] if df is None else list(map(str, df.columns))
                })
            return df
        else:
            diag["missing"].append(f"{BASENAMES[name_key]}.*")
            _log(f"[load] {folder.name}: missing {BASENAMES[name_key]}.*")
            return None

    # basic files
    df_score = load("score_stats");   row.update(_extract_by_config("score_stats", df_score) or ex_score_stats(df_score))
    df_seq   = load("sequence_stats"); row.update(_extract_by_config("sequence_stats", df_seq) or ex_seq_stats(df_seq))
    df_gtag  = load("gt_vs_ag");      row.update(_extract_by_config("gt_vs_ag", df_gtag) or ex_gt_vs_ag(df_gtag))
    # GT enrichment: stratified middle3 tests (top 5)
    df_gtstr = load("gt_stratified"); row.update(_extract_by_config("gt_stratified", df_gtstr) or ex_gt_stratified_top(df_gtstr, top_n=5))
    # Middle k-mers statistics: take top 3
    df_kmer  = load("kmer_stats");    row.update(_extract_by_config("kmer_stats", df_kmer) or ex_mid_kmer_top(df_kmer, top_n=TOP_KMERS))

    # centers strength and rankings
    # Prefer meaningful score columns; otherwise standardize and average
    df_cmw = load("center_mean_weighted")
    # Exactly as requested: top 5 centers with mean_weighted and n_total
    row.update(_extract_by_config("center_mean_weighted", df_cmw) or ex_center_mean_weighted_top(df_cmw, prefix="center_mean_", top_n=5))
    df_ext2 = load("center_extremes_flen2")
    row.update(ex_center_extremes(df_ext2, prefix="ext_flen2_", top_n=3, bottom_n=3))
    df_ext3 = load("center_extremes_flen3")
    row.update(ex_center_extremes(df_ext3, prefix="ext_flen3_", top_n=3, bottom_n=3))
    df_rank2 = load("flank_ranking_flen2")
    # Take ALL flanks and include requested columns
    row.update(ex_flank_ranking_top(df_rank2, prefix="rank_flen2_", top_n=None))
    df_rank3 = load("flank_ranking_flen3")
    row.update(ex_flank_ranking_top(df_rank3, prefix="rank_flen3_", top_n=None))

    # overall
    df_flank = load("flank_summary_overall")
    # Include ALL flank ids with n/mean/median and keep simple overall stats too
    extracted = _extract_by_config("flank_summary_overall", df_flank)
    if not extracted:
        extracted = ex_flank_summary_overall_full(df_flank)
        extracted.update(ex_flank_summary_overall(df_flank))
    row.update(extracted)

    # Note: user requested to omit master_cells and stats_overall and no extra derived center summary

    return row, diag, audits

def main():
    global VERBOSE
    parser = argparse.ArgumentParser(description="Build unified primase summary table (v2)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print progress and file discovery logs")
    parser.add_argument("--audit", action="store_true", help="Write primase_summary_audit.csv with per-source column/shape info")
    parser.add_argument("--grouped", action="store_true", help="Also write an Excel with grouped columns by theme")
    parser.add_argument("--columns-config", type=str, default=None, help="Path to JSON/YAML listing exact columns to extract per source")
    args = parser.parse_args()

    VERBOSE = args.verbose
    AUDIT = args.audit
    global COLUMNS_CFG
    COLUMNS_CFG = _load_columns_config(Path(args.columns_config)) if args.columns_config else {}
    if COLUMNS_CFG:
        _log("[config] Loaded columns-config for sources: " + ", ".join((COLUMNS_CFG.get("sources") or {}).keys()))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    primase_dirs = sorted([p for p in PARENT_DIR.glob(PRIMASE_GLOB) if p.is_dir()])
    if not primase_dirs:
        print(f"[WARN] No primase folders under {PARENT_DIR.resolve()}")
        sys.exit(0)
    print(f"[INFO] Found {len(primase_dirs)} primase runs under {PARENT_DIR.resolve()}")

    rows, diagnostics = [], {}
    audit_rows: List[Dict[str, object]] = []
    for i, folder in enumerate(primase_dirs, start=1):
        print(f"[INFO] ({i}/{len(primase_dirs)}) Processing {folder.name} ...")
        row, diag, audits = process_one_primase(folder)
        rows.append(row)
        diagnostics[folder.name] = diag
        if AUDIT:
            audit_rows.extend(audits)

    df = pd.DataFrame(rows).set_index("primase")
    # order columns by theme
    themed = [c for c in df.columns if c.startswith("score_")] + \
             [c for c in df.columns if c.startswith("seq_")] + \
             [c for c in df.columns if c.startswith("gt_vs_ag_")] + \
             [c for c in df.columns if c.startswith("gt_enrich_m3_")] + \
             [c for c in df.columns if c.startswith("center_")] + \
             [c for c in df.columns if c.startswith("ext_")] + \
             [c for c in df.columns if c.startswith("rank_")] + \
             [c for c in df.columns if c.startswith("stats_")] + \
             [c for c in df.columns if c.startswith("flank_")] + \
             [c for c in df.columns if c.startswith("midkmer_")] + \
             [c for c in df.columns if c.startswith("master_")]
    ordered = [c for c in themed if c in df.columns] + [c for c in df.columns if c not in themed]
    df = df[ordered]

    out_csv = OUTPUT_DIR / "primases_summary_all.csv"
    df.to_csv(out_csv)

    out_json = OUTPUT_DIR / "primase_summary_diagnostics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, ensure_ascii=False, indent=2)

    print(f"[OK] Wrote {out_csv.resolve()}")
    print(f"[OK] Wrote {out_json.resolve()}")
    with pd.option_context("display.max_columns", None):
        print(df.head())

    # Optional: grouped Excel export with a two-level header by theme
    if args.grouped:
        group_map = {
            "score": ["score_"],
            "sequence": ["seq_"],
            "GT_vs_AG": ["gt_vs_ag_"],
            "GT_enrich_middle3": ["gt_enrich_m3_"],
            "center_mean": ["center_"],
            "extreme_flen2": ["ext_flen2_"],
            "extreme_flen3": ["ext_flen3_"],
            "rank_flen2": ["rank_flen2_"],
            "rank_flen3": ["rank_flen3_"],
            "overall_stats": ["stats_", "flank_"],
            "mid_kmers": ["midkmer_"],
            "master": ["master_"],
        }
        def col_group(c: str) -> str:
            for g, prefs in group_map.items():
                if any(c.startswith(p) for p in prefs):
                    return g
            return "other"
        grouped_cols = pd.MultiIndex.from_tuples([(col_group(c), c) for c in df.columns])
        df_grouped = df.copy()
        df_grouped.columns = grouped_cols
        out_xlsx = OUTPUT_DIR / "primase_summary_all_grouped.xlsx"
        try:
            with pd.ExcelWriter(out_xlsx) as writer:
                df_grouped.to_excel(writer, sheet_name="summary")
            print(f"[OK] Wrote {out_xlsx.resolve()}")
        except Exception as e:
            print(f"[WARN] Failed writing grouped Excel: {e}")

    # Optional: write audit CSV
    if AUDIT and audit_rows:
        audit_df = pd.DataFrame(audit_rows)
        audit_csv = OUTPUT_DIR / "primase_summary_audit.csv"
        audit_df.to_csv(audit_csv, index=False)
        print(f"[OK] Wrote {audit_csv.resolve()}")

if __name__ == "__main__":
    main()
