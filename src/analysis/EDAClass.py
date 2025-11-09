from fileinput import filename
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logomaker
import os
from itertools import product
from scipy.stats import mannwhitneyu, ttest_ind, f_oneway, chi2
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from cliffs_delta import cliffs_delta
from sympy import re
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from pathlib import Path
import glob



class ExploratoryDataAnalysis:
    def __init__(self, data, threshold, target_column="score", sequence_column="Sequence"):
        """
        Initialize the class with data and threshold for analysis.
        
        Parameters:
        -----------
        data : pandas.DataFrame
            DataFrame containing sequence and target columns
        threshold : float
            Threshold value for separating high and low binding scores
        target_column : str, optional
            Name of the column containing target values (default: "score")
        sequence_column : str, optional
            Name of the column containing sequences (default: "Sequence")
        """
        self.data = data
        self.threshold = threshold
        self.target_column = target_column
        self.sequence_column = sequence_column
    
    def perform_eda(self):
        """Perform basic exploratory data analysis on score distribution."""
        median_score = self.data[self.target_column].median()
        mean_score = self.data[self.target_column].mean()
        percentile_25 = self.data[self.target_column].quantile(0.25)
        percentile_75 = self.data[self.target_column].quantile(0.75)

        # Histogram plot
        plt.figure(figsize=(8, 6))
        sns.histplot(data=self.data, x='score', bins=20, color='skyblue', edgecolor='black')
        plt.axvline(median_score, color='green', linestyle='--', label='Median')
        plt.axvline(percentile_25, color='orange', linestyle='--', label='25th Percentile')
        plt.axvline(percentile_75, color='red', linestyle='--', label='75th Percentile')
        plt.title('Distribution of Scores')
        plt.xlabel('Score')
        plt.ylabel('Frequency')
        plt.legend()
        plt.show()

        # KDE plot
        plt.figure(figsize=(8, 6))
        sns.kdeplot(data=self.data, x='score', cut=0, color='skyblue', fill=True)
        plt.axvline(median_score, color='green', linestyle='--', label='Median')
        plt.axvline(percentile_25, color='orange', linestyle='--', label='25th Percentile')
        plt.axvline(percentile_75, color='red', linestyle='--', label='75th Percentile')
        plt.title('Distribution of Scores (KDE)')
        plt.xlabel('Score')
        plt.ylabel('Density')
        plt.legend()
        plt.show()

        # Box plot
        plt.figure(figsize=(8, 6))
        sns.boxplot(data=self.data, y='score', color='skyblue')
        plt.axhline(mean_score, color='green', linestyle='--', label='Mean')
        plt.title('Distribution of Scores (IQR)')
        plt.ylabel('Score')
        plt.legend()
        plt.show()
    

    def plot_flank_boxplots_for_center(
        self,
        id_column: str = "ID",
        center: str = "GTC",
        showfliers: bool = False,
        dpi: int = 160,
        save: bool = True,
    ):
        """
        For rows with the requested center (from ID), plot score distributions by flank.
        - ID format assumed: <CENTER>_<FLANK>_... (flank can be 2-mer or 3-mer).
        - Produces side-by-side boxplots: left=2-mers, right=3-mers.
        - Saves a CSV summary with N/mean/median for each flank.
        """
        if id_column not in self.data.columns:
            print(f"WARNING: column '{id_column}' not found.")
            return None

        df = self.data[[id_column, self.target_column]].copy()

        # Parse center and flank from ID
        parsed = df[id_column].apply(self._parse_id_to_middle_flank)
        df["center_id"] = parsed.map(lambda t: t[0])
        df["flank_id"] = parsed.map(lambda t: t[1])

        # Filter by requested center
        center = str(center).upper()
        dfc = df[df["center_id"].str.upper() == center].copy()
        if dfc.empty:
            print(f"INFO: No rows with center='{center}'.")
            return None

        # Split by flank length
        dfc["flen"] = dfc["flank_id"].astype(str).str.len()
        two = dfc[dfc["flen"] == 2].copy()
        tri = dfc[dfc["flen"] == 3].copy()

        # Prepare output dir
        base = os.environ.get("PRIMASE_RESULTS_BASE", "results")
        out_dir = os.path.join(base, "eda", "flank_by_center")
        os.makedirs(out_dir, exist_ok=True)

        # Helper: plot one panel (2-mer or 3-mer)
        def _panel(ax, data: pd.DataFrame, title: str):
            if data.empty:
                ax.axis("off")
                ax.set_title(f"{title} (no data)")
                return

            # Order flank categories by median score (desc)
            ord_idx = (
                data.groupby("flank_id")[self.target_column]
                .median()
                .sort_values(ascending=False)
                .index
                .tolist()
            )
            sns.boxplot(
                data=data,
                x="flank_id",
                y=self.target_column,
                order=ord_idx,
                showfliers=showfliers,
                ax=ax,
            )

            ax.set_xlabel("Flank")
            ax.set_ylabel("Score")
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=45)

        # Build figure
        if not two.empty and not tri.empty:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=dpi)
            _panel(axes[0], two, "2-mer flanks")
            _panel(axes[1], tri, "3-mer flanks")
            fig.suptitle(f"Score distribution by flank | center={center}")
        else:
            fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=dpi)
            if not two.empty:
                _panel(ax, two, f"2-mer flanks | center={center}")
            else:
                _panel(ax, tri, f"3-mer flanks | center={center}")

        fig.tight_layout(rect=(0, 0, 1, 0.96))

        # Save plot and summary
        plot_path = os.path.join(out_dir, f"flank_boxplots_center_{center}.png")
        if save:
            fig.savefig(plot_path)
            plt.close(fig)
            print(f"Saved boxplots to {plot_path}")

        # Summary CSV
        def _summary(df_in: pd.DataFrame):
            if df_in.empty:
                return pd.DataFrame(columns=["flank_id", "flen", "n", "mean", "median"])
            g = df_in.groupby(["flank_id", "flen"])[self.target_column].agg(n="count", mean="mean", median="median")
            return g.reset_index().sort_values(["flen", "median", "n"], ascending=[True, False, False])

        summary = pd.concat([_summary(two), _summary(tri)], axis=0, ignore_index=True)
        summary_path = os.path.join(out_dir, f"flank_summary_center_{center}.csv")
        summary.to_csv(summary_path, index=False, float_format="%.5f")
        print(f"Saved flank summary to {summary_path}")

        return {"plot_path": plot_path, "summary_path": summary_path}


    def plot_flank_boxplots_for_all_centers(
        self,
        id_column: str = "ID",
        centers: list[str] | None = None,
        showfliers: bool = False,
        dpi: int = 160,
        save: bool = True,
        aggregate: bool = False,
        min_count_per_cell: int = 1,
        verbose: bool = True,
    ):
        """
        Generate the same flank boxplots and CSV summaries for ALL middle 3-mers (centers).

        Behavior:
        - Auto-discovers centers from the ID column (token 0), filtered to length==3.
        - Calls plot_flank_boxplots_for_center for each center and saves under
          <PRIMASE_RESULTS_BASE>/eda/flank_by_center.
        - Combines all per-center summaries into a single CSV: all_centers_flank_summary.csv.
        - Optionally runs aggregate_primase_center_flanks(min_count_per_cell).

        Returns dict with processed centers, file paths, and optional aggregation outputs.
        """
        df = self.data
        if id_column not in df.columns:
            raise ValueError(f"Column '{id_column}' not found in data")

        # Resolve output directory base
        base = os.environ.get("PRIMASE_RESULTS_BASE", "results")
        out_dir = os.path.join(base, "eda", "flank_by_center")
        os.makedirs(out_dir, exist_ok=True)

        # Determine centers to process
        if centers is None:
            parsed = df[id_column].apply(self._parse_id_to_middle_flank)
            centers_series = parsed.map(lambda t: t[0])
            centers = sorted({c for c in centers_series.astype(str).str.upper().unique() if isinstance(c, str) and len(c) == 3})

        if verbose:
            print(f"Processing {len(centers)} centers: {', '.join(centers)}")

        plot_paths: list[str] = []
        summary_paths: list[str] = []
        combined_rows: list[pd.DataFrame] = []

        for center in centers:
            try:
                res = self.plot_flank_boxplots_for_center(
                    id_column=id_column,
                    center=center,
                    showfliers=showfliers,
                    dpi=dpi,
                    save=save,
                )
                if isinstance(res, dict):
                    if res.get("plot_path"):
                        plot_paths.append(res["plot_path"])
                    if res.get("summary_path"):
                        summary_paths.append(res["summary_path"])
                        try:
                            tmp = pd.read_csv(res["summary_path"]).copy()
                            tmp["center"] = center
                            combined_rows.append(tmp)
                        except Exception as e:
                            if verbose:
                                print(f"WARNING: Failed reading summary for center {center}: {e}")
            except Exception as e:
                if verbose:
                    print(f"WARNING: Failed processing center {center}: {e}")

        combined_path = None
        if combined_rows:
            combined_df = pd.concat(combined_rows, ignore_index=True)
            # Standardize column order if present
            cols = [c for c in ["center", "flank_id", "flen", "n", "mean", "median"] if c in combined_df.columns]
            combined_df = combined_df[cols + [c for c in combined_df.columns if c not in cols]]
            combined_path = os.path.join(out_dir, "all_centers_flank_summary.csv")
            combined_df.to_csv(combined_path, index=False, float_format="%.5f")
            if verbose:
                print(f"Saved combined summary to {combined_path}")

        agg_outputs = None
        if aggregate:
            try:
                agg_outputs = self.aggregate_primase_center_flanks(
                    min_count_per_cell=min_count_per_cell,
                    verbose=verbose,
                )
            except Exception as e:
                if verbose:
                    print(f"WARNING: Aggregation failed: {e}")

        return {
            "centers": centers,
            "plot_paths": plot_paths,
            "summary_paths": summary_paths,
            "combined_summary_path": combined_path,
            "aggregated": agg_outputs,
        }


    def plot_flank_boxplots_overall(
        self,
        id_column: str = "ID",
        showfliers: bool = False,
        dpi: int = 160,
        save: bool = True,
        max_k2: int | None = None,
        max_k3: int | None = None,
    ):
        """
        Single overall figure showing score distributions per flank across the entire dataset
        (ignoring center), split into two panels: left=2-mers, right=3-mers.

        Saves under <PRIMASE_RESULTS_BASE>/eda/flank_overall:
        - flank_boxplots_overall.png
        - flank_summary_overall.csv
        """
        if id_column not in self.data.columns:
            raise ValueError(f"Column '{id_column}' not found in data")

        df = self.data[[id_column, self.target_column]].copy()
        parsed = df[id_column].apply(self._parse_id_to_middle_flank)
        df["flank_id"] = parsed.map(lambda t: t[1])
        df["flen"] = df["flank_id"].astype(str).str.len()

        two = df[df["flen"] == 2].copy()
        tri = df[df["flen"] == 3].copy()

        base = os.environ.get("PRIMASE_RESULTS_BASE", "results")
        out_dir = os.path.join(base, "eda", "flank_overall")
        os.makedirs(out_dir, exist_ok=True)

        def _panel(ax, data: pd.DataFrame, title: str, kmax: int | None):
            if data.empty:
                ax.axis("off")
                ax.set_title(f"{title} (no data)")
                return
            ord_idx = (
                data.groupby("flank_id")[self.target_column]
                .median()
                .sort_values(ascending=False)
                .index
                .tolist()
            )
            if kmax is not None:
                ord_idx = ord_idx[: int(kmax)]
                data = data[data["flank_id"].isin(ord_idx)].copy()

            sns.boxplot(
                data=data,
                x="flank_id",
                y=self.target_column,
                order=ord_idx,
                showfliers=showfliers,
                ax=ax,
            )
            ax.set_xlabel("Flank")
            ax.set_ylabel("Score")
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=45)

        if not two.empty and not tri.empty:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=dpi)
            _panel(axes[0], two, "2-mer flanks", max_k2)
            _panel(axes[1], tri, "3-mer flanks", max_k3)
            fig.suptitle("Score distribution by flank | overall")
        else:
            fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=dpi)
            if not two.empty:
                _panel(ax, two, "2-mer flanks | overall", max_k2)
            else:
                _panel(ax, tri, "3-mer flanks | overall", max_k3)

        fig.tight_layout(rect=(0, 0, 1, 0.96))

        # Summary CSV
        def _summary(df_in: pd.DataFrame, flen_val: int):
            if df_in.empty:
                return pd.DataFrame(columns=["flank_id", "flen", "n", "mean", "median"])
            g = df_in.groupby(["flank_id"])[self.target_column].agg(n="count", mean="mean", median="median")
            out = g.reset_index()
            out["flen"] = flen_val
            return out[["flank_id", "flen", "n", "mean", "median"]].sort_values(
                ["flen", "median", "n"], ascending=[True, False, False]
            )

        overall_summary = pd.concat([
            _summary(two, 2),
            _summary(tri, 3),
        ], axis=0, ignore_index=True)

        plot_path = os.path.join(out_dir, "flank_boxplots_overall.png")
        summary_path = os.path.join(out_dir, "flank_summary_overall.csv")

        if save:
            fig.savefig(plot_path)
            plt.close(fig)
            overall_summary.to_csv(summary_path, index=False, float_format="%.5f")
            print(f"Saved overall flank boxplots to {plot_path}")
            print(f"Saved overall flank summary to {summary_path}")

        return {"plot_path": plot_path if save else None, "summary_path": summary_path if save else None}


    def plot_score_by_center_GTC_flank_GT_AG(self, center: str = "GTC", flanks: tuple[str, ...] = ("GT", "AG"), id_column: str = "ID", bins: int = 30, output_dir: str | None = None, save: bool = True):
        """
        Simple histogram of score for rows where:
        - center is the first token in ID (e.g., 'GTC')
        - flank is the second token in ID (e.g., 'GT' or 'AG')
        """
        if id_column not in self.data.columns:
            print(f"WARNING: column '{id_column}' not found.")
            return

        df = self.data.copy()
        toks = df[id_column].astype(str).str.split("_", expand=True)
        if toks.shape[1] < 2:
            print("WARNING: ID does not look like '<CENTER>_<FLANK>_...'; nothing to plot.")
            return

        df["center_id"] = toks[0]
        df["flank_id"] = toks[1]

        flanks = tuple(map(str, flanks))
        matched = df[(df["center_id"] == str(center)) & (df["flank_id"].isin(flanks))]
        if matched.empty:
            print(f"INFO: No rows matched center='{center}' with flanks in {list(flanks)}.")
            return

        plt.figure(figsize=(9, 6))
        sns.kdeplot(
            data=matched,
            x=self.target_column,
            hue="flank_id",
            common_norm=False,
            fill=True,          # set True if you prefer filled areas
            bw_adjust=1.0,
            clip=(0, 1)          # scores are min-max scaled to [0,1]
        )

        levels = sorted(matched["flank_id"].unique().tolist())
        palette = sns.color_palette("Set2", n_colors=len(levels))
        color_map = dict(zip(levels, palette))
        stats = matched.groupby("flank_id")[self.target_column].agg(mean="mean", median="median")

        ax = plt.gca()
        for flank in levels:
            mean_v = float(stats.loc[flank, "mean"])
            med_v  = float(stats.loc[flank, "median"])
            color  = color_map[flank]
            ax.axvline(mean_v, color=color, linestyle="--", linewidth=1.6, alpha=0.95)
            ax.axvline(med_v,  color=color, linestyle=":",  linewidth=1.6, alpha=0.95)

        # Secondary legend explaining line styles
        style_handles = [
            Line2D([0], [0], color="k", linestyle="--", label="Mean"),
            Line2D([0], [0], color="k", linestyle=":",  label="Median"),
        ]
        first_legend = ax.get_legend()
        if first_legend is not None:
            ax.add_artist(first_legend)  # keep hue legend
        ax.legend(handles=style_handles, loc="upper left", frameon=True, title="Stats")


        plt.title(f"Score density | center={center}, flanks={','.join(flanks)}")
        plt.xlabel(self.target_column)
        plt.ylabel("Density")
        plt.tight_layout()

        if save:
            base = os.environ.get("PRIMASE_RESULTS_BASE", "results")
            out_dir = os.path.join(base, "eda")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"score_density_center_{center}_flanks_{'_'.join(flanks)}.png")
            plt.savefig(out_path)
            print(f"Saved density plot to {out_path}")
        plt.close()

    def _parse_id_to_middle_flank(self, id_str: str):
        s = str(id_str).strip().replace("-", "_").replace(" ", "_")
        parts = [p for p in s.split("_") if p]
        middle = parts[0].upper() if len(parts) >= 1 else "UNK"
        flank  = parts[1].upper() if len(parts) >= 2 else "UNK"
        return middle, flank

    def _flank_gt_frac(self, flank: str) -> float:
        f = str(flank).upper()
        gt_frac = (f.count("G") + f.count("T")) / len(f) if len(f) > 0 else np.nan
        return gt_frac

    def _flank_ag_frac(self, flank: str) -> float:
        f = str(flank).upper()
        ag_frac = (f.count("A") + f.count("G")) / len(f) if len(f) > 0 else np.nan
        return ag_frac

    def _cliffs_delta(self, x: np.ndarray, y: np.ndarray) -> float:
        x = np.asarray(x); y = np.asarray(y)
        n, m = len(x), len(y)
        if n == 0 or m == 0:
            return np.nan
        return (np.sum(x[:, None] > y) - np.sum(x[:, None] < y)) / (n * m)

    def flank_enrichment_test(
        self,
        id_column: str = "ID",
        control_middle: str | None = None,
        gt_threshold: str | float = "median",
        outdir: str = "gt_enrichment"
    ):
        """
    Compare score distributions between GT‑rich and AC‑rich flanks.
    Optionally exclude rows where the middle 3‑mer equals `control_middle`.
    Pass control_middle=None (default) to include ALL centers (no exclusion).

        Saves outputs under <PRIMASE_RESULTS_BASE>/eda/<outdir>/:
        - summary_GT_vs_AC.csv
        - stratified_middle3_tests.csv
        - box_scores_by_flank_group.png
        """
        base = os.environ.get("PRIMASE_RESULTS_BASE", "results")
        out_dir = os.path.join(base, "eda", outdir)
        os.makedirs(out_dir, exist_ok=True)

        df = self.data
        if id_column not in df.columns:
            raise ValueError(f"Column '{id_column}' not found")

        parsed = df[id_column].apply(self._parse_id_to_middle_flank)
        middle3 = parsed.map(lambda t: t[0])
        flank   = parsed.map(lambda t: t[1])

        # If a control middle is provided, exclude it; otherwise include all rows
        if control_middle is not None and str(control_middle).strip() != "":
            mask_use = (middle3.str.upper() != str(control_middle).upper())
        else:
            mask_use = pd.Series(True, index=df.index)

        middle3 = middle3[mask_use]
        flank   = flank[mask_use]
        scores  = df.loc[mask_use, self.target_column].astype(float)

        gtfrac = flank.apply(self._flank_gt_frac)
        agfrac = flank.apply(self._flank_ag_frac)
        thr = gtfrac.median() if gt_threshold == "median" else float(gt_threshold)
        flank_group = np.where(gtfrac >= agfrac, "GT_rich", "AG_rich")

        x = scores[flank_group == "GT_rich"].to_numpy()
        y = scores[flank_group == "AG_rich"].to_numpy()
        if len(x) == 0 or len(y) == 0:
            raise ValueError("One of the flank groups is empty after filtering")

        u_stat, p_val = mannwhitneyu(x, y, alternative="two-sided")
        cd = self._cliffs_delta(x, y)

        summary = pd.DataFrame([{
            "level": "global",
            "N_GT_rich": int(len(x)),
            "N_AG_rich": int(len(y)),
            "mean_GT": float(np.mean(x)),
            "mean_AG": float(np.mean(y)),
            "median_GT": float(np.median(x)),
            "median_AG": float(np.median(y)),
            "diff_mean": float(np.mean(x) - np.mean(y)),
            "MannWhitneyU": float(u_stat),
            "p_value": float(p_val),
            "Cliffs_delta": float(cd),
        }])

        rows = []
        for m in middle3.unique():
            m_mask = (middle3 == m)
            xs = scores[m_mask & (flank_group == "GT_rich")].to_numpy()
            ys = scores[m_mask & (flank_group == "AG_rich")].to_numpy()
            if len(xs) == 0 or len(ys) == 0:
                continue
            u, p = mannwhitneyu(xs, ys, alternative="two-sided")
            rows.append({
                "middle3": m,
                "N_GT_rich": int(len(xs)),
                "N_AG_rich": int(len(ys)),
                "mean_GT": float(np.mean(xs)),
                "mean_AG": float(np.mean(ys)),
                "median_GT": float(np.median(xs)),
                "median_AG": float(np.median(ys)),
                "diff_mean": float(np.mean(xs) - np.mean(ys)),
                "MannWhitneyU": float(u),
                "p_value": float(p),
                "Cliffs_delta": float(self._cliffs_delta(xs, ys)),
            })
        strat = pd.DataFrame(rows).sort_values("p_value") if rows else pd.DataFrame()

        if not strat.empty:
            pvals = np.clip(strat["p_value"].values, 1e-300, 1.0)
            stat = -2 * np.sum(np.log(pvals))
            dof = 2 * len(pvals)
            fisher_p = 1 - chi2.cdf(stat, dof)
        else:
            stat = dof = fisher_p = np.nan

        summary.loc[0, "Fisher_stat"] = stat
        summary.loc[0, "Fisher_dof"]  = dof
        summary.loc[0, "Fisher_p"]    = fisher_p

        # Save files (5 decimals as requested)
        summary_path = os.path.join(out_dir, "summary_GT_vs_AG.csv")
        strat_path   = os.path.join(out_dir, "stratified_middle3_tests.csv")
        boxplot_path = os.path.join(out_dir, "box_scores_by_flank_group.png")

        summary.to_csv(summary_path, index=False, float_format="%.5f")
        if not strat.empty:
            strat.to_csv(strat_path, index=False, float_format="%.5f")

        # Boxplot
        plt.figure(figsize=(6, 5))
        plt.boxplot([x, y], labels=["GT-rich", "AG-rich"], showfliers=False)
        plt.ylabel("Score")
        plt.title("Scores by flank group")
        plt.tight_layout()
        plt.savefig(boxplot_path, dpi=160)
        plt.close()

        print(f"Saved summary to {summary_path}")
        if not strat.empty:
            print(f"Saved stratified tests to {strat_path}")
        print(f"Saved boxplot to {boxplot_path}")

        return {
            "summary_path": summary_path,
            "stratified_path": strat_path if not strat.empty else None,
            "boxplot_path": boxplot_path,
        }

    def create_separate_dataframes(self):
        """Create and analyze separate DataFrames for high and low binding scores."""
        # Create separate DataFrames for each binding score range
        low_score_data = self.data[self.data['score'] <= self.threshold]
        high_score_data = self.data[self.data['score'] > self.threshold]
        seq_length = self.data[self.sequence_column].str.len().mode()[0]
        # Generate visualizations for each dataset
        print("Plotting PWM heatmap for low score data:")
        self.plot_pwm_heatmap(low_score_data, seq_length, "Low Score Data")

        print("Plotting PWM heatmap for high score data:")
        self.plot_pwm_heatmap(high_score_data, seq_length, "High Score Data")

        print("Plotting sequence logo for low score data:")
        self.plot_logo(low_score_data, seq_length, "Low Score Data")

        print("Plotting sequence logo for high score data:")
        self.plot_logo(high_score_data, seq_length, "High Score Data")

        return low_score_data, high_score_data

    def plot_pwm_heatmap(self, data=None, seq_length=None, title_suffix=""):
        """
        Plot a Position Weight Matrix heatmap for sequence data.
        
        Parameters:
        -----------
        data : pandas.DataFrame, optional
            Data to plot. If None, uses self.data
        title_suffix : str
            Suffix to add to the plot title
        """
        if data is None:
            data = self.data

        # Initialize a zero matrix for the PFM
        pfm = pd.DataFrame(np.zeros((4, seq_length)), index=['A', 'C', 'G', 'T'])

        # Fill the PFM with counts
        for seq in data[self.sequence_column]:
            for i, base in enumerate(seq):
                if base in pfm.index and i < pfm.shape[1]:
                    pfm.loc[base, i] += 1

        # Convert the PFM to a Position Weight Matrix (PWM)
        pwm = pfm / pfm.sum()
        pwm_transposed = pwm.transpose()

        # Create a heatmap of the PWM
        plt.figure(figsize=(10, 10))
        sns.heatmap(pwm_transposed, cmap='viridis')
        plt.title(f"PWM Heatmap for {title_suffix}")
        plt.xlabel('Base')
        plt.ylabel('Position')

        # Save to file instead of showing
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        os.makedirs(eda_dir, exist_ok=True)
        safe_suffix = title_suffix.replace(' ', '_').lower() if title_suffix else 'data'
        filename = os.path.join(eda_dir, f"pwm_heatmap_{safe_suffix}.png")
        plt.tight_layout()
        plt.savefig(filename)
        plt.close()
        print(f"Saved PWM heatmap to {filename}")

    def plot_logo(self, data=None, seq_length=None, title_suffix=""):
        """
        Plot a sequence logo for the data.
        
        Parameters:
        -----------
        data : pandas.DataFrame, optional
            Data to plot. If None, uses self.data
        title_suffix : str
            Suffix to add to the plot title
        """
        if data is None:
            data = self.data

        # Initialize a zero matrix for the PFM
        pfm = pd.DataFrame(np.zeros((4, seq_length)), index=['A', 'C', 'G', 'T'])

        # Fill the PFM with counts
        for seq in data[self.sequence_column]:
            for i, base in enumerate(seq):
                if base in pfm.index and i < pfm.shape[1]:
                    pfm.loc[base, i] += 1

        # Convert the PFM to a Position Weight Matrix (PWM)
        pwm = pfm / pfm.sum()
        pwm_transposed = pwm.transpose()

        # Create a sequence logo from the PWM
        plt.figure(figsize=(12, 6))
        logomaker.Logo(pwm_transposed, color_scheme='classic')
        plt.title(f"Sequence Logo for {title_suffix}")
        plt.xlabel('Position')
        plt.ylabel('Relative Frequency')
        plt.grid(False)
        plt.tight_layout()

        # Save to file instead of showing
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        os.makedirs(eda_dir, exist_ok=True)
        safe_suffix = title_suffix.replace(' ', '_').lower() if title_suffix else 'data'
        filename = os.path.join(eda_dir, f"sequence_logo_{safe_suffix}.png")
        plt.savefig(filename)
        plt.close()
        print(f"Saved sequence logo to {filename}")

    def generate_basic_statistics(self):
        """Generate basic statistics for the sequences and scores"""
        print("Generating basic statistics...")
        
        # Calculate statistics for scores
        score_stats = {
            'mean': self.data[self.target_column].mean(),
            'median': self.data[self.target_column].median(),
            'std': self.data[self.target_column].std(),
            'min': self.data[self.target_column].min(),
            'max': self.data[self.target_column].max(),
            'percentile_25': self.data[self.target_column].quantile(0.25),
            'percentile_75': self.data[self.target_column].quantile(0.75)
        }
        
        # Calculate sequence length statistics
        seq_lengths = self.data[self.sequence_column].str.len()
        seq_stats = {
            'mean_length': seq_lengths.mean(),
            'median_length': seq_lengths.median(),
            'min_length': seq_lengths.min(),
            'max_length': seq_lengths.max()
        }
        
        # Calculate nucleotide frequencies
        all_seqs = ''.join(self.data[self.sequence_column])
        total_bases = len(all_seqs)
        nucleotide_freqs = {
            'A': all_seqs.count('A') / total_bases,
            'C': all_seqs.count('C') / total_bases,
            'G': all_seqs.count('G') / total_bases,
            'T': all_seqs.count('T') / total_bases
        }
        
        # Print statistics
        print(f"\nScore Statistics:")
        for key, value in score_stats.items():
            print(f"  {key}: {value:.4f}")
        
        print(f"\nSequence Length Statistics:")
        for key, value in seq_stats.items():
            print(f"  {key}: {value:.2f}")
        
        print(f"\nNucleotide Frequencies:")
        for key, value in nucleotide_freqs.items():
            print(f"  {key}: {value:.4f}")
        
        # Store statistics
        self.score_stats = score_stats
        self.seq_stats = seq_stats
        self.nucleotide_freqs = nucleotide_freqs
        
        return score_stats, seq_stats, nucleotide_freqs

    def plot_score_distribution(self):
        """Plot the distribution of scores"""
        print("Plotting score distribution...")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Histogram
        sns.histplot(
            data=self.data,
            x=self.target_column,
            bins=20,
            kde=True,
            color='skyblue',
            ax=ax1,
        )
        ax1.axvline(self.threshold, color='red', linestyle='--', label=f'Threshold ({self.threshold})')
        ax1.set_title('Score Distribution')
        ax1.set_xlabel('Score')
        ax1.set_ylabel('Count')
        ax1.legend()

        # Box plot
        sns.boxplot(x=self.data[self.target_column], ax=ax2, color='skyblue')
        ax2.axvline(self.threshold, color='red', linestyle='--', label=f'Threshold ({self.threshold})')
        ax2.set_title('Score Box Plot')
        ax2.set_xlabel('Score')

        # Save and close
        plt.tight_layout()
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        os.makedirs(eda_dir, exist_ok=True)
        out_path = os.path.join(eda_dir, 'score_distribution.png')
        fig.savefig(out_path)
        plt.close(fig)
        return fig

    def plot_nucleotide_counts(self):
        """Plot nucleotide counts across all sequences"""
        print("Plotting nucleotide counts...")

        # Count nucleotides across all sequences
        all_seqs = ''.join(self.data[self.sequence_column])
        nucleotide_counts = {
            'A': all_seqs.count('A'),
            'C': all_seqs.count('C'),
            'G': all_seqs.count('G'),
            'T': all_seqs.count('T'),
        }

        # Create bar plot
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(
            x=list(nucleotide_counts.keys()),
            y=list(nucleotide_counts.values()),
            palette='viridis',
            ax=ax,
        )
        ax.set_title('Nucleotide Counts Across All Sequences')
        ax.set_xlabel('Nucleotide')
        ax.set_ylabel('Count')

        for i, count in enumerate(nucleotide_counts.values()):
            ax.text(i, count + max(nucleotide_counts.values()) * 0.01, f'{count:,}', ha='center')

        # Save and close
        plt.tight_layout()
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        os.makedirs(eda_dir, exist_ok=True)
        out_path = os.path.join(eda_dir, 'nucleotide_counts.png')
        fig.savefig(out_path)
        plt.close(fig)
        return fig

    def plot_position_specific_counts(self):
        """Plot position-specific nucleotide counts"""
        print("Plotting position-specific counts...")

        # Get sequence length
        seq_length = len(self.data[self.sequence_column].iloc[0])

        # Initialize position-specific counts
        position_counts = np.zeros((seq_length, 4))  # 4 nucleotides: A, C, G, T
        nucleotides = ['A', 'C', 'G', 'T']

        # Count nucleotides at each position
        for seq in self.data[self.sequence_column]:
            for i, base in enumerate(seq):
                if base in nucleotides:
                    position_counts[i, nucleotides.index(base)] += 1

        # Create position-specific frequency matrix
        with np.errstate(invalid='ignore'):
            position_freqs = position_counts / position_counts.sum(axis=1, keepdims=True)

        # Create stacked bar plot
        fig, ax = plt.subplots(figsize=(12, 6))
        bottom = np.zeros(seq_length)

        for i, nucleotide in enumerate(nucleotides):
            ax.bar(
                range(1, seq_length + 1),
                position_freqs[:, i],
                bottom=bottom,
                label=nucleotide,
            )
            bottom += position_freqs[:, i]

        ax.set_title('Position-Specific Nucleotide Frequencies')
        ax.set_xlabel('Position')
        ax.set_ylabel('Frequency')
        ax.set_xlim(0.5, seq_length + 0.5)
        ax.set_xticks(range(1, seq_length + 1, 5))
        ax.legend(title='Nucleotide')

        # Save and close
        plt.tight_layout()
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        os.makedirs(eda_dir, exist_ok=True)
        out_path = os.path.join(eda_dir, 'position_specific_counts.png')
        fig.savefig(out_path)
        plt.close(fig)
        return fig

    def save_results(self, output_dir):
        """Save analysis results to the specified directory"""
        print(f"Saving EDA results to {output_dir}...")
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save statistics to CSV
        if hasattr(self, 'score_stats'):
            pd.DataFrame([self.score_stats]).to_csv(f"{output_dir}/score_statistics.csv", index=False)
        
        if hasattr(self, 'seq_stats'):
            pd.DataFrame([self.seq_stats]).to_csv(f"{output_dir}/sequence_statistics.csv", index=False)
        
        if hasattr(self, 'nucleotide_freqs'):
            pd.DataFrame([self.nucleotide_freqs]).to_csv(f"{output_dir}/nucleotide_frequencies.csv", index=False)
        
        if hasattr(self, 'stratified_middle3_tests'):
            self.stratified_middle3_tests.to_csv(f"{output_dir}/stratified_middle3_tests.csv", index=False)

        if hasattr(self, 'summary_GT_vs_AG'):
            self.summary_GT_vs_AG.to_csv(f"{output_dir}/summary_GT_vs_AG.csv", index=False)

        # The plots are saved in their respective methods
        print(f"Results saved to {output_dir}")
        
    def analyze_mid_kmers(self, k=3, top_n=20, output_path=None):
        """
        Analyzes k-mers in the middle of sequences and their relationship with target scores.
        
        Parameters:
        -----------
        k : int, default=3
            Size of k-mer to analyze (default is triplets)
        top_n : int, default=20
            Number of top k-mers to display in plots
        output_path : str, optional
            Path to save the results. If None, plots will be displayed but not saved.
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with k-mer statistics sorted by average score
        """
        from src.analysis.MidSequenceKmerAnalysis import analyze_mid_sequence_kmers
        
        print(f"Analyzing middle {k}-mers in sequences...")
        
        if output_path is None:
            base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
            output_path = os.path.join(base, "eda", "mid_kmers")
        
        # Create output directory
        os.makedirs(output_path, exist_ok=True)
        
        # Run the analysis using the imported function
        kmer_stats = analyze_mid_sequence_kmers(
            data=self.data,
            k=k,
            sequence_column=self.sequence_column,
            target_column=self.target_column,
            top_n=top_n,
            output_path=output_path
        )
        
        print(f"Middle {k}-mer analysis completed. Results saved to {output_path}")
        return kmer_stats
    


    def aggregate_primase_center_flanks(
        self,
        base_dir: str | None = None,
        out_dir: str | None = None,
        min_count_per_cell: int = 1,
        verbose: bool = True,
    ):
        """
        Aggregate all per-center flank summaries into a single set of tables.

        Auto paths:
        - base_dir defaults to <PRIMASE_RESULTS_BASE>/eda/flank_by_center
        - out_dir  defaults to <PRIMASE_RESULTS_BASE>/eda/center_flank_summaries

        Outputs saved in out_dir:
        - master_cells.csv
        - stats_overall.csv
        - flank_ranking_flen2.csv
        - flank_ranking_flen3.csv
        - center_mean_weighted.csv
        - center_extremes_within_flen2.csv
        - center_extremes_within_flen3.csv
        """
        # Resolve directories based on run-scoped results base
        results_base = os.environ.get("PRIMASE_RESULTS_BASE", "results")
        if base_dir is None:
            base_dir = os.path.join(results_base, "eda", "flank_by_center")
        if out_dir is None:
            out_dir = os.path.join(results_base, "eda", "center_flank_summaries")

        base_dir = Path(base_dir)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # --- 1) Load and concatenate all per-center CSVs ---
        paths = sorted(glob.glob(str(base_dir / "flank_summary_center_*.csv")))
        if not paths:
            raise FileNotFoundError(f"No files found at {base_dir}/flank_summary_center_*.csv")

        dfs = []
        for p in paths:
            center_name = Path(p).stem.split("_")[-1]
            df = pd.read_csv(p)
            # Normalize column names
            if "mean" not in df.columns and "y" in df.columns:
                df = df.rename(columns={"y": "mean"})
            if "n" not in df.columns and "w" in df.columns:
                df = df.rename(columns={"w": "n"})
            required = {"flank_id", "flen", "n", "mean", "median"}
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"Missing columns in {p}: {missing}")
            df["center"] = center_name
            dfs.append(df)

        cells = pd.concat(dfs, ignore_index=True)
        cells = cells[cells["n"] >= min_count_per_cell].dropna(subset=["flank_id", "flen", "n", "mean"])

        # Save raw merged dataset
        cells.to_csv(out_dir / "master_cells.csv", index=False, float_format="%.5f")

        # --- 2) Global descriptive statistics ---
        def _desc(s: pd.Series) -> pd.Series:
            d = s.describe(percentiles=[0.25, 0.5, 0.75])
            iqr = float(d["75%"] - d["25%"])
            q1, q3 = float(d["25%"]), float(d["75%"])
            lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
            outlier_pct = float(((s < lower) | (s > upper)).mean() * 100.0)
            return pd.Series({
                "count": int(d["count"]),
                "mean": float(d["mean"]),
                "median": float(d["50%"]),
                "std": float(d["std"]),
                "q1": q1, "q3": q3, "iqr": iqr,
                "min": float(d["min"]), "max": float(d["max"]),
                "skew": float(s.skew(skipna=True)),
                "outlier_percent": outlier_pct
            })

        overall = _desc(cells["mean"]).to_frame(name="value").reset_index().rename(columns={"index": "metric"})
        overall.to_csv(out_dir / "stats_overall.csv", index=False, float_format="%.5f")

        # --- 3) Rank flanks within each flen (2 and 3 separately) ---
        def _rank_flanks(df_len: pd.DataFrame) -> pd.DataFrame:
            if df_len.empty:
                return pd.DataFrame(columns=["flank_id", "cells_count", "total_n", "mean_weighted",
                                            "mean_unweighted", "median_of_means", "std_across_centers"])
            return (df_len.groupby("flank_id", as_index=False)
                    .apply(lambda g: pd.Series({
                        "cells_count": len(g),
                        "total_n": int(g["n"].sum()),
                        "mean_weighted": float((g["mean"] * g["n"]).sum() / g["n"].sum()) if g["n"].sum() > 0 else np.nan,
                        "mean_unweighted": float(g["mean"].mean()),
                        "median_of_means": float(g["mean"].median()),
                        "std_across_centers": float(g["mean"].std(ddof=1)) if len(g) > 1 else 0.0
                    }))
                    .sort_values(["mean_weighted", "median_of_means"], ascending=False)
                    .reset_index(drop=True))

        rank_f2 = _rank_flanks(cells[cells["flen"] == 2])
        rank_f3 = _rank_flanks(cells[cells["flen"] == 3])
        rank_f2.to_csv(out_dir / "flank_ranking_flen2.csv", index=False, float_format="%.5f")
        rank_f3.to_csv(out_dir / "flank_ranking_flen3.csv", index=False, float_format="%.5f")

        # --- 4) Best/worst flank per center within each flen ---
        def _extremes_within_len(df_len: pd.DataFrame) -> pd.DataFrame:
            if df_len.empty:
                return pd.DataFrame(columns=["center", "best_flank", "best_mean", "worst_flank", "worst_mean", "delta"])
            best = (df_len.sort_values(["center", "mean"], ascending=[True, False])
                        .groupby("center", as_index=False).head(1)
                        .rename(columns={"flank_id": "best_flank", "mean": "best_mean"})
                        [["center", "best_flank", "best_mean"]])
            worst = (df_len.sort_values(["center", "mean"], ascending=[True, True])
                        .groupby("center", as_index=False).head(1)
                        .rename(columns={"flank_id": "worst_flank", "mean": "worst_mean"})
                        [["center", "worst_flank", "worst_mean"]])
            out = best.merge(worst, on="center", how="inner")
            out["delta"] = out["best_mean"] - out["worst_mean"]
            return out.sort_values("delta", ascending=False).reset_index(drop=True)

        ext_f2 = _extremes_within_len(cells[cells["flen"] == 2])
        ext_f3 = _extremes_within_len(cells[cells["flen"] == 3])
        ext_f2.to_csv(out_dir / "center_extremes_within_flen2.csv", index=False, float_format="%.5f")
        ext_f3.to_csv(out_dir / "center_extremes_within_flen3.csv", index=False, float_format="%.5f")

        # --- 5) Weighted mean per center across all its flanks ---
        center_weighted = (
            cells.assign(weighted_y=cells["mean"] * cells["n"])
                .groupby("center", as_index=False)
                .agg(mean_weighted=("weighted_y", "sum"), n_total=("n", "sum"))
                .assign(mean_weighted=lambda d: d["mean_weighted"] / d["n_total"])
                .sort_values("mean_weighted", ascending=False)
                .reset_index(drop=True)
        )
        center_weighted.to_csv(out_dir / "center_mean_weighted.csv", index=False, float_format="%.5f")

        # --- 6) Print summary for quick review ---
        if verbose:
            print("\n=== SUMMARY (for slides) ===")
            print(f"Centers: {cells['center'].nunique()} | Cells: {len(cells)}")
            print(f"Overall mean={overall.loc[overall['metric']=='mean','value'].values[0]:.4f}, "
                f"median={overall.loc[overall['metric']=='median','value'].values[0]:.4f}, "
                f"std={overall.loc[overall['metric']=='std','value'].values[0]:.4f}, "
                f"skew={overall.loc[overall['metric']=='skew','value'].values[0]:.2f}, "
                f"outliers%={overall.loc[overall['metric']=='outlier_percent','value'].values[0]:.1f}")
            if not rank_f2.empty:
                print("\nTop flanks (flen=2):")
                print(rank_f2.head(5)[["flank_id", "mean_weighted", "total_n"]].to_string(index=False))
            if not rank_f3.empty:
                print("\nTop flanks (flen=3):")
                print(rank_f3.head(5)[["flank_id", "mean_weighted", "total_n"]].to_string(index=False))
            if not ext_f2.empty:
                print("\nMost sensitive centers within flen=2 (top-5 by delta):")
                print(ext_f2.head(5).to_string(index=False))
            if not ext_f3.empty:
                print("\nMost sensitive centers within flen=3 (top-5 by delta):")
                print(ext_f3.head(5).to_string(index=False))

        return {
            "master_cells": str(out_dir / "master_cells.csv"),
            "stats_overall": str(out_dir / "stats_overall.csv"),
            "flank_ranking_flen2": str(out_dir / "flank_ranking_flen2.csv"),
            "flank_ranking_flen3": str(out_dir / "flank_ranking_flen3.csv"),
            "center_extremes_within_flen2": str(out_dir / "center_extremes_within_flen2.csv"),
            "center_extremes_within_flen3": str(out_dir / "center_extremes_within_flen3.csv"),
            "center_mean_weighted": str(out_dir / "center_mean_weighted.csv"),
        }


