"""Multiple-hypothesis correction for the enrichment scans.

Several stages of the pipeline run a scan: one statistical test per
nucleotide, per dinucleotide, per centre trinucleotide, per k-mer within a
cluster. A scan produces many p-values, so the smallest of them is not the
evidence it looks like on its own. This module adds a corrected value to
every table that carries a ``p_value`` column.

Two corrections are offered.

``bh`` (the default) is Benjamini-Hochberg, which controls the false
discovery rate: of the tests you call significant, the expected share of
false ones is at most alpha. This is the right tool for a scan, where the
point is to find the handful of real effects among many candidates.

``bonferroni`` controls the family-wise error rate: the probability of even
one false call anywhere in the family. It is the right tool for a small,
pre-specified set of confirmatory tests, and far too conservative for a
scan over 64 centres or several hundred features.

A family is one file. Every file written by a scan holds exactly the tests
of that scan, so the file is the natural unit, and keeping the unit visible
in the output (the family column names the file) is what lets a reader
check the choice rather than take it on trust.

Tests that were specified in advance and stand alone, such as the
experimental validation comparison of designed maximizers against
minimizers, are not part of any scan and are not corrected here.

Usage:
    python -m src.analysis.multiple_testing --results-dir RUN_DIR
    python -m src.analysis.multiple_testing --results-dir RUN_DIR --write
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

P_COLUMN = "p_value"
Q_COLUMN = "q_value"
FLAG_COLUMN = "significant_fdr"
SUMMARY_NAME = "multiple_testing_summary.csv"
DEFAULT_ALPHA = 0.05
METHODS = ("bh", "bonferroni")


def benjamini_hochberg(pvalues):
    """Return BH-adjusted p-values (q-values), in the order given.

    The adjusted value of the test ranked i of m is min over all ranks
    j >= i of (p_j * m / j), capped at 1. Taking the running minimum from
    the largest p-value down is what keeps the result monotone: a test can
    never end up with a larger q-value than a test with a larger p-value.
    """
    p = np.asarray(pvalues, dtype=float)
    if p.size == 0:
        return np.array([], dtype=float)
    if np.any(np.isnan(p)):
        raise ValueError("p-values must not be NaN; drop or fill them first")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1]")

    m = p.size
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    scaled = ranked * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)

    q = np.empty(m, dtype=float)
    q[order] = q_sorted
    return q


def bonferroni(pvalues):
    """Return Bonferroni-adjusted p-values, in the order given."""
    p = np.asarray(pvalues, dtype=float)
    if p.size == 0:
        return np.array([], dtype=float)
    if np.any(np.isnan(p)):
        raise ValueError("p-values must not be NaN; drop or fill them first")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    return np.minimum(p * p.size, 1.0)


def adjust(pvalues, method="bh"):
    """Adjust a family of p-values by `method`."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return benjamini_hochberg(pvalues) if method == "bh" else bonferroni(pvalues)


def add_adjusted_column(df, method="bh", alpha=DEFAULT_ALPHA,
                        p_col=P_COLUMN, q_col=Q_COLUMN, flag_col=FLAG_COLUMN):
    """Return a copy of `df` with the adjusted value and a decision flag.

    Rows with no p-value keep NaN and take no part in the correction, so a
    table that mixes tested and untested rows is not silently distorted.
    """
    if p_col not in df.columns:
        raise KeyError(f"no {p_col!r} column in this table")

    out = df.copy()
    p = pd.to_numeric(out[p_col], errors="coerce")
    tested = p.notna()

    out[q_col] = np.nan
    out[flag_col] = pd.NA
    if tested.any():
        out.loc[tested, q_col] = adjust(p[tested].to_numpy(), method=method)
        out.loc[tested, flag_col] = out.loc[tested, q_col] <= alpha
    return out


def find_test_tables(results_dir):
    """Every CSV under `results_dir` that carries a p-value column."""
    found = []
    for root, _dirs, files in os.walk(results_dir):
        for name in sorted(files):
            if not name.endswith(".csv") or name == SUMMARY_NAME:
                continue
            path = os.path.join(root, name)
            try:
                head = pd.read_csv(path, nrows=0)
            except Exception:
                continue
            if P_COLUMN in head.columns:
                found.append(path)
    return sorted(found)


def summarise_family(family, df, alpha, p_col=P_COLUMN, q_col=Q_COLUMN):
    p = pd.to_numeric(df[p_col], errors="coerce").dropna()
    q = pd.to_numeric(df[q_col], errors="coerce").dropna()
    return {
        "family": family,
        "n_tests": int(p.size),
        "n_p_below_alpha": int((p <= alpha).sum()),
        "n_q_below_alpha": int((q <= alpha).sum()),
        "min_p": float(p.min()) if p.size else np.nan,
        "min_q": float(q.min()) if q.size else np.nan,
    }


def run(results_dir, method="bh", alpha=DEFAULT_ALPHA, write=False):
    """Adjust every scan under `results_dir`; return the summary table."""
    if not os.path.isdir(results_dir):
        raise FileNotFoundError(f"no such results directory: {results_dir}")

    tables = find_test_tables(results_dir)
    rows = []
    for path in tables:
        family = os.path.relpath(path, results_dir).replace(os.sep, "/")
        df = pd.read_csv(path)
        adjusted = add_adjusted_column(df, method=method, alpha=alpha)
        rows.append(summarise_family(family, adjusted, alpha))
        if write:
            adjusted.to_csv(path, index=False)

    summary = pd.DataFrame(rows)
    if write and not summary.empty:
        summary.to_csv(os.path.join(results_dir, SUMMARY_NAME), index=False)
    return summary


def describe(summary, method, alpha, write):
    if summary.empty:
        return "No table with a p_value column was found."
    lines = [
        f"{len(summary)} families, method {method}, alpha {alpha}",
        f"{'written to disk' if write else 'report only, nothing written'}",
        "",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"  {r['family']}: {r['n_tests']} tests, "
            f"{r['n_p_below_alpha']} with p <= {alpha}, "
            f"{r['n_q_below_alpha']} survive the correction"
        )
    lost = int((summary["n_p_below_alpha"] - summary["n_q_below_alpha"]).sum())
    lines.append("")
    lines.append(f"Calls lost to the correction, over all families: {lost}")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Add a multiple-testing correction to the enrichment scans.")
    parser.add_argument("--results-dir", required=True,
                        help="Run directory to walk, e.g. runs/e2e_2026-12-19/primase_MT_500_train_data")
    parser.add_argument("--method", default="bh", choices=METHODS,
                        help="bh (Benjamini-Hochberg FDR, the default) or bonferroni")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help=f"Decision threshold on the adjusted value (default {DEFAULT_ALPHA})")
    parser.add_argument("--write", action="store_true",
                        help="Write the q_value column back into each table. "
                             "Without it nothing on disk is changed.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        summary = run(args.results_dir, method=args.method,
                      alpha=args.alpha, write=args.write)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}")
        return 2
    print(describe(summary, args.method, args.alpha, args.write))
    return 0


if __name__ == "__main__":
    sys.exit(main())
