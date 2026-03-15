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
from scipy import stats
from pathlib import Path
from scipy.stats import pearsonr, spearmanr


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
    
    def calculate_nucleotide_composition(self, save=True):
        """
        Calculate the fraction of each nucleotide (A, C, G, T) for every sequence.
        Returns a DataFrame with columns: A_fraction, C_fraction, G_fraction, T_fraction.
        
        Example:
        - Sequence "CCGC" → C_fraction=0.75, G_fraction=0.25, A_fraction=0.0, T_fraction=0.0
        
        Parameters:
        -----------
        save : bool, optional
            If True, saves the composition table to results/eda/nucleotide_composition.csv
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with nucleotide fractions for each sequence
        """
        print("Calculating per-sequence nucleotide composition...")
        
        sequences = self.data[self.sequence_column].astype(str).str.upper()
        
        def _calc_fractions(seq):
            if not seq or len(seq) == 0:
                return pd.Series({'A_fraction': 0.0, 'C_fraction': 0.0, 
                                'G_fraction': 0.0, 'T_fraction': 0.0})
            seq_len = len(seq)
            return pd.Series({
                'A_fraction': seq.count('A') / seq_len,
                'C_fraction': seq.count('C') / seq_len,
                'G_fraction': seq.count('G') / seq_len,
                'T_fraction': seq.count('T') / seq_len
            })
        
        composition_df = sequences.apply(_calc_fractions)
        
        # Optionally add the target column for correlation analysis
        if self.target_column in self.data.columns:
            composition_df[self.target_column] = self.data[self.target_column].values
        
        if save:
            base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
            eda_dir = os.path.join(base, 'eda')
            os.makedirs(eda_dir, exist_ok=True)
            out_path = os.path.join(eda_dir, 'nucleotide_composition.csv')
            composition_df.to_csv(out_path, index=False, float_format='%.4f')
            print(f"Saved nucleotide composition to {out_path}")
        
        return composition_df
    
    def plot_nucleotide_composition_distribution(self, composition_df=None):
        """
        Plot distribution of nucleotide fractions across all sequences.
        
        Parameters:
        -----------
        composition_df : pandas.DataFrame, optional
            Pre-calculated composition DataFrame. If None, will calculate it.
        """
        if composition_df is None:
            composition_df = self.calculate_nucleotide_composition(save=False)
        
        print("Plotting nucleotide composition distributions...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        nucleotides = ['A_fraction', 'C_fraction', 'G_fraction', 'T_fraction']
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
        
        for ax, nuc, color in zip(axes.flat, nucleotides, colors):
            sns.histplot(composition_df[nuc], bins=30, kde=True, 
                        color=color, ax=ax, edgecolor='black', alpha=0.7)
            ax.set_xlabel(f'{nuc.split("_")[0]} Fraction')
            ax.set_ylabel('Count')
            ax.set_title(f'Distribution of {nuc.split("_")[0]} Content')
            ax.axvline(composition_df[nuc].mean(), color='red', 
                      linestyle='--', linewidth=2, label=f'Mean: {composition_df[nuc].mean():.3f}')
            ax.legend()
        
        plt.tight_layout()
        
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        os.makedirs(eda_dir, exist_ok=True)
        out_path = os.path.join(eda_dir, 'nucleotide_composition_distribution.png')
        plt.savefig(out_path, dpi=160)
        plt.close()
        print(f"Saved composition distribution plot to {out_path}")
    
    def analyze_nucleotide_score_relationship(self, composition_df=None, binding_threshold=None):
        """
        Analyze the relationship between nucleotide composition and binding scores.
        Answers: Which nucleotides are associated with higher/lower scores?
        
        Parameters:
        -----------
        composition_df : pandas.DataFrame, optional
            Pre-calculated composition DataFrame. If None, will calculate it.
        
        Returns:
        --------
        dict
            Dictionary with correlation results and statistics
        """
        if composition_df is None:
            composition_df = self.calculate_nucleotide_composition(save=False)
        
        print("Analyzing nucleotide-score relationships...")
        
        if self.target_column not in composition_df.columns:
            print(f"WARNING: Target column '{self.target_column}' not found in composition data")
            return None
        
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        os.makedirs(eda_dir, exist_ok=True)
        
        nucleotides = ['A_fraction', 'C_fraction', 'G_fraction', 'T_fraction']
        scores = composition_df[self.target_column].values
        
        # 1. Calculate correlations
        correlations = {}
        for nuc in nucleotides:
            corr = np.corrcoef(composition_df[nuc].values, scores)[0, 1]
            correlations[nuc] = corr
        
        # Save correlation results
        corr_df = pd.DataFrame([correlations])
        corr_path = os.path.join(eda_dir, 'nucleotide_score_correlations.csv')
        corr_df.to_csv(corr_path, index=False, float_format='%.4f')
        print(f"Saved correlations to {corr_path}")
        
        # Print summary
        print("\n=== Nucleotide-Score Correlations ===")
        for nuc, corr in sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True):
            direction = "↑ POSITIVE" if corr > 0 else "↓ NEGATIVE"
            print(f"  {nuc:12s}: {corr:+.4f} {direction} {'(strong)' if abs(corr) > 0.3 else '(weak)'}")
        
        # 2. Compare high vs low score groups
        high_mask = scores > binding_threshold
        low_mask = scores <= binding_threshold
        
        comparison = []
        for nuc in nucleotides:
            high_vals = composition_df.loc[high_mask, nuc].values
            low_vals = composition_df.loc[low_mask, nuc].values
            
            high_mean = np.mean(high_vals)
            low_mean = np.mean(low_vals)
            diff = high_mean - low_mean
            
            # Statistical test
            from scipy.stats import mannwhitneyu
            u_stat, p_val = mannwhitneyu(high_vals, low_vals, alternative='two-sided')
            
            comparison.append({
                'nucleotide': nuc.replace('_fraction', ''),
                'high_score_mean': high_mean,
                'low_score_mean': low_mean,
                'difference': diff,
                'p_value': p_val,
                'significant': 'YES' if p_val < 0.05 else 'NO'
            })
        
        comp_df = pd.DataFrame(comparison)
        comp_path = os.path.join(eda_dir, 'nucleotide_high_vs_low_comparison.csv')
        comp_df.to_csv(comp_path, index=False, float_format='%.4f')
        print(f"\nSaved high vs low comparison to {comp_path}")
        
        # Print comparison summary
        print("\n=== High Score vs Low Score Sequences ===")
        print(f"Threshold: {self.threshold}")
        print(f"High score: n={high_mask.sum()}, Low score: n={low_mask.sum()}")
        for _, row in comp_df.iterrows():
            direction = "HIGHER" if row['difference'] > 0 else "LOWER"
            sig = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else ""
            print(f"  {row['nucleotide']}: {row['high_score_mean']:.3f} vs {row['low_score_mean']:.3f} "
                  f"({row['difference']:+.3f}) → {direction} in high-score {sig}")
        
        # 3. Visualizations
        self._plot_nucleotide_score_scatter(composition_df, nucleotides)
        self._plot_nucleotide_score_boxplots(composition_df, nucleotides, high_mask, low_mask, binding_threshold)
        
        return {
            'correlations': correlations,
            'comparison': comp_df.to_dict('records')
        }
    
    def _plot_nucleotide_score_scatter(self, composition_df, nucleotides):
        """Create scatter plots showing nucleotide fraction vs score"""
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
        
        for ax, nuc, color in zip(axes.flat, nucleotides, colors):
            x = composition_df[nuc].values
            y = composition_df[self.target_column].values
            
            ax.scatter(x, y, alpha=0.5, s=20, color=color, edgecolors='black', linewidth=0.5)
            
            # Add trend line
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, p(x_line), "r--", linewidth=2, label=f'Trend (slope={z[0]:.3f})')
            
            # Add correlation
            corr = np.corrcoef(x, y)[0, 1]
            ax.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax.transAxes,
                   fontsize=12, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.set_xlabel(f'{nuc.split("_")[0]} Fraction', fontsize=11)
            ax.set_ylabel('Score', fontsize=11)
            ax.set_title(f'{nuc.split("_")[0]} Content vs Score', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        out_path = os.path.join(eda_dir, 'nucleotide_score_scatter.png')
        plt.savefig(out_path, dpi=160)
        plt.close()
        print(f"Saved scatter plots to {out_path}")
    
    def _plot_nucleotide_score_boxplots(self, composition_df, nucleotides, high_mask, low_mask, binding_threshold):
        """Create boxplots comparing nucleotide fractions in high vs low score groups"""
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        colors_high = ['#2ecc71', '#3498db']  # green for high, blue for low
        
        for ax, nuc in zip(axes.flat, nucleotides):
            high_vals = composition_df.loc[high_mask, nuc].values
            low_vals = composition_df.loc[low_mask, nuc].values
            
            bp = ax.boxplot([low_vals, high_vals], 
                           labels=[f'Low\n(≤{binding_threshold})', f'High\n(>{binding_threshold})'],
                           patch_artist=True, showfliers=False, widths=0.6)
            
            # Color boxes
            bp['boxes'][0].set_facecolor('#e74c3c')  # red for low
            bp['boxes'][1].set_facecolor('#2ecc71')  # green for high
            
            for element in ['whiskers', 'fliers', 'means', 'medians', 'caps']:
                plt.setp(bp[element], color='black', linewidth=1.5)
            
            # Add mean markers
            ax.plot([1, 2], [np.mean(low_vals), np.mean(high_vals)], 
                   'D', color='darkblue', markersize=8, label='Mean', zorder=3)
            
            ax.set_ylabel(f'{nuc.split("_")[0]} Fraction', fontsize=11)
            ax.set_xlabel('Score Group', fontsize=11)
            ax.set_title(f'{nuc.split("_")[0]} Content: High vs Low Score', 
                        fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        out_path = os.path.join(eda_dir, 'nucleotide_score_boxplots.png')
        plt.savefig(out_path, dpi=160)
        plt.close()
        print(f"Saved boxplots to {out_path}")
    
    def perform_eda(self):
        """Perform basic exploratory data analysis on score distribution."""
        median_score = self.data[self.target_column].median()
        mean_score = self.data[self.target_column].mean()
        percentile_25 = self.data[self.target_column].quantile(0.25)
        percentile_75 = self.data[self.target_column].quantile(0.75)

        # Histogram plot
        plt.figure(figsize=(8, 6))
        sns.histplot(data=self.data, x='score', bins=20, color='skyblue', edgecolor='black')
        plt.axvline(mean_score, color='yellow', linestyle='--', label='Mean')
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
        plt.axvline(mean_score, color='yellow', linestyle='--', label='Mean')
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
    

    def plot_background_boxplots_for_center(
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
        out_dir = os.path.join(base, "eda", "background_by_center")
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

            ax.set_xlabel("background")
            ax.set_ylabel("Score")
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=45)

        # Build figure
        if not two.empty and not tri.empty:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=dpi)
            _panel(axes[0], two, "2-nuc backgrounds")
            _panel(axes[1], tri, "3-nuc backgrounds")
            fig.suptitle(f"Score distribution by background | center={center}")
        else:
            fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=dpi)
            if not two.empty:
                _panel(ax, two, f"2-nuc backgrounds | center={center}")
            else:
                _panel(ax, tri, f"3-nuc backgrounds | center={center}")

        fig.tight_layout(rect=(0, 0, 1, 0.96))

        # Save plot and summary
        plot_path = os.path.join(out_dir, f"background_boxplots_center_{center}.png")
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
        summary_path = os.path.join(out_dir, f"background_summary_center_{center}.csv")
        summary.to_csv(summary_path, index=False, float_format="%.5f")
        print(f"Saved background summary to {summary_path}")

        return {"plot_path": plot_path, "summary_path": summary_path}


    def plot_background_boxplots_for_all_centers(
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
        out_dir = os.path.join(base, "eda", "background_by_center")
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
            combined_path = os.path.join(out_dir, "all_centers_background_summary.csv")
            combined_df.to_csv(combined_path, index=False, float_format="%.5f")
            if verbose:
                print(f"Saved combined summary to {combined_path}")

        agg_outputs = None
        if aggregate:
            try:
                agg_outputs = self.aggregate_primase_center_backgrounds(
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


    def plot_background_boxplots_overall(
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
        out_dir = os.path.join(base, "eda", "background_overall")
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
            ax.set_xlabel("background")
            ax.set_ylabel("Score")
            ax.set_title(title)
            ax.tick_params(axis="x", rotation=45)

        if not two.empty and not tri.empty:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=dpi)
            _panel(axes[0], two, "2-nuc backgrounds", max_k2)
            _panel(axes[1], tri, "3-nuc backgrounds", max_k3)
            fig.suptitle("Score distribution by background | overall")
        else:
            fig, ax = plt.subplots(1, 1, figsize=(9, 6), dpi=dpi)
            if not two.empty:
                _panel(ax, two, "2-nuc backgrounds | overall", max_k2)
            else:
                _panel(ax, tri, "3-nuc backgrounds | overall", max_k3)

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

        plot_path = os.path.join(out_dir, "background_boxplots_overall.png")
        summary_path = os.path.join(out_dir, "background_summary_overall.csv")

        if save:
            fig.savefig(plot_path)
            plt.close(fig)
            overall_summary.to_csv(summary_path, index=False, float_format="%.5f")
            print(f"Saved overall background boxplots to {plot_path}")
            print(f"Saved overall background summary to {summary_path}")

        return {"plot_path": plot_path if save else None, "summary_path": summary_path if save else None}



    def plot_score_background_GT_AG(self, flanks: tuple[str, ...] = ("GT", "AG"), id_column: str = "ID", bins: int = 30, output_dir: str | None = None, save: bool = True, transparent_bg: bool = False):
        """
        Simple histogram of score for rows where:
        - flank is the second token in ID (e.g., 'GT' or 'AG')
        
        Parameters:
        -----------
        transparent_bg : bool, optional
            If True, saves the figure with a transparent background (default: False)
        """
        if id_column not in self.data.columns:
            print(f"WARNING: column '{id_column}' not found.")
            return

        df = self.data.copy()
        toks = df[id_column].astype(str).str.split("_", expand=True)
        if toks.shape[1] < 2:
            print("WARNING: ID does not look like '<CENTER>_<FLANK>_...'; nothing to plot.")
            return

        df["flank_id"] = toks[1]

        flanks = tuple(map(str, flanks))
        matched = df[df["flank_id"].isin(flanks)]
        if matched.empty:
            print(f"INFO: No rows matched flanks in {list(flanks)}.")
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
        ax.grid(False)  # No grid
        
        for flank in levels:
            mean_v = float(stats.loc[flank, "mean"])
            med_v  = float(stats.loc[flank, "median"])
            color  = color_map[flank]
            ax.axvline(mean_v, color=color, linestyle="--", linewidth=1.6, alpha=0.95, 
                      label=f'{flank} Mean: {mean_v:.3f}')
            ax.axvline(med_v,  color=color, linestyle=":",  linewidth=1.6, alpha=0.95,
                      label=f'{flank} Median: {med_v:.3f}')

        # Update legend to show all labels
        ax.legend(loc="upper left", frameon=True, title="Background Stats")

        plt.title(f"Score density | background={','.join(flanks)}")
        plt.xlabel(self.target_column)
        plt.ylabel("Density")
        plt.tight_layout()

        if save:
            base = os.environ.get("PRIMASE_RESULTS_BASE", "results")
            out_dir = os.path.join(base, "eda", "density_background_GT_AG")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"score_density_background_{'_'.join(flanks)}.svg")
            plt.savefig(out_path, format='svg', transparent=transparent_bg)
            print(f"Saved density plot to {out_path}")
        plt.close()



    def plot_score_by_center_background_GT_AG(self, center: str = None, flanks: tuple[str, ...] = ("GT", "AG"), id_column: str = "ID", bins: int = 30, output_dir: str | None = None, save: bool = True, transparent_bg: bool = False):
        """
        Simple histogram of score for rows where:
        - center is the first token in ID (e.g., 'GTC')
        - flank is the second token in ID (e.g., 'GT' or 'AG')
        
        Parameters:
        -----------
        transparent_bg : bool, optional
            If True, saves the figure with a transparent background (default: False)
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
        ax.grid(False)  # No grid
        
        for flank in levels:
            mean_v = float(stats.loc[flank, "mean"])
            med_v  = float(stats.loc[flank, "median"])
            color  = color_map[flank]
            ax.axvline(mean_v, color=color, linestyle="--", linewidth=1.6, alpha=0.95,
                      label=f'{flank} Mean: {mean_v:.3f}')
            ax.axvline(med_v,  color=color, linestyle=":",  linewidth=1.6, alpha=0.95,
                      label=f'{flank} Median: {med_v:.3f}')

        # Update legend to show all labels
        ax.legend(loc="upper left", frameon=True, title="Background Stats")

        plt.title(f"Score density | center={center}, background={','.join(flanks)}")
        plt.xlabel(self.target_column)
        plt.ylabel("Density")
        plt.tight_layout()

        if save:
            base = os.environ.get("PRIMASE_RESULTS_BASE", "results")
            out_dir = os.path.join(base, "eda", "density_background_GT_AG_by_center")
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"score_density_center_{center}_background_{'_'.join(flanks)}.png")
            plt.savefig(out_path, transparent=transparent_bg)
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

    def background_enrichment_test(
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
        thr = gtfrac.median() 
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
        boxplot_path = os.path.join(out_dir, "box_scores_by_background_group.png")

        summary.to_csv(summary_path, index=False, float_format="%.5f")
        if not strat.empty:
            strat.to_csv(strat_path, index=False, float_format="%.5f")

        # Boxplot
        plt.figure(figsize=(6, 5))
        plt.boxplot([x, y], labels=["GT-rich", "AG-rich"], showfliers=False)
        plt.ylabel("Score")
        plt.title("Scores by background group")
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
        percentile_75 = self.data[self.target_column].quantile(0.75)
        low_score_data = self.data[self.data['score'] < percentile_75]
        high_score_data = self.data[self.data['score'] >= percentile_75]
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

    def plot_score_distribution(self, transparent_bg=False):
        """
        Plot the distribution of scores
        
        Parameters:
        -----------
        transparent_bg : bool, optional
            If True, saves the figure with a transparent background (default: False)
        """
        print("Plotting score distribution...")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        score_median = self.data[self.target_column].median()
        score_75th_percentile = self.data[self.target_column].quantile(0.75)

        # Histogram
        sns.histplot(
            data=self.data,
            x=self.target_column,
            bins=20,
            kde=True,
            color='skyblue',
            ax=ax1,
        )
        ax1.axvline(score_median, color='red', linestyle='--', label=f'Median ({score_median:.3f})')
        ax1.axvline(score_75th_percentile, color='green', linestyle='--', label=f'75th Percentile ({score_75th_percentile:.3f})')
        ax1.set_title('Score Distribution')
        ax1.set_xlabel('Score')
        ax1.set_ylabel('Count')
        ax1.legend()
        ax1.grid(False)  # No grid

        # Box plot
        sns.boxplot(x=self.data[self.target_column], ax=ax2, color='skyblue')
        ax2.axvline(score_median, color='red', linestyle='--', label=f'Median ({score_median:.3f})')
        ax2.axvline(score_75th_percentile, color='green', linestyle='--', label=f'75th Percentile ({score_75th_percentile:.3f})')
        ax2.set_title('Score Box Plot')
        ax2.set_xlabel('Score')
        ax2.grid(False)  # No grid

        # Save and close
        plt.tight_layout()
        base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
        eda_dir = os.path.join(base, 'eda')
        os.makedirs(eda_dir, exist_ok=True)
        out_path = os.path.join(eda_dir, 'score_distribution.svg')
        fig.savefig(out_path, format='svg', transparent=transparent_bg)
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
    


    def aggregate_primase_center_backgrounds(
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
            base_dir = os.path.join(results_base, "eda", "background_by_center")
        if out_dir is None:
            out_dir = os.path.join(results_base, "eda", "center_background_summaries")

        base_dir = Path(base_dir)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # --- 1) Load and concatenate all per-center CSVs ---
        paths = sorted(glob.glob(str(base_dir / "background_summary_center_*.csv")))
        if not paths:
            raise FileNotFoundError(f"No files found at {base_dir}/background_summary_center_*.csv")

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
        rank_f2.to_csv(out_dir / "background_ranking_background2.csv", index=False, float_format="%.5f")
        rank_f3.to_csv(out_dir / "background_ranking_background3.csv", index=False, float_format="%.5f")

        # --- 4) Best/worst flank per center within each flen ---
        def _extremes_within_len(df_len: pd.DataFrame) -> pd.DataFrame:
            if df_len.empty:
                return pd.DataFrame(columns=["center", "best_background", "best_mean", "worst_background", "worst_mean", "delta"])
            best = (df_len.sort_values(["center", "mean"], ascending=[True, False])
                        .groupby("center", as_index=False).head(1)
                        .rename(columns={"flank_id": "best_background", "mean": "best_mean"})
                        [["center", "best_background", "best_mean"]])
            worst = (df_len.sort_values(["center", "mean"], ascending=[True, True])
                        .groupby("center", as_index=False).head(1)
                        .rename(columns={"flank_id": "worst_background", "mean": "worst_mean"})
                        [["center", "worst_background", "worst_mean"]])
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
                print("\nTop background (nuc=2):")
                print(rank_f2.head(5)[["flank_id", "mean_weighted", "total_n"]].to_string(index=False))
            if not rank_f3.empty:
                print("\nTop background (nuc=3):")
                print(rank_f3.head(5)[["flank_id", "mean_weighted", "total_n"]].to_string(index=False))
            if not ext_f2.empty:
                print("\nMost sensitive centers within nuc=2 (top-5 by delta):")
                print(ext_f2.head(5).to_string(index=False))
            if not ext_f3.empty:
                print("\nMost sensitive centers within nuc=3 (top-5 by delta):")
                print(ext_f3.head(5).to_string(index=False))

        return {
            "master_cells": str(out_dir / "master_cells.csv"),
            "stats_overall": str(out_dir / "stats_overall.csv"),
            "background_ranking_nuc2": str(out_dir / "background_ranking_nuc2.csv"),
            "background_ranking_nuc3": str(out_dir / "background_ranking_nuc3.csv"),
            "center_extremes_within_nuc2": str(out_dir / "center_extremes_within_nuc2.csv"),
            "center_extremes_within_nuc3": str(out_dir / "center_extremes_within_nuc3.csv"),
            "center_mean_weighted": str(out_dir / "center_mean_weighted.csv"),
        }

    def handling_outliers(self):
        """Handle outliers in the target column by removing rows above the 95th percentile."""
        upper_bound = self.data[self.target_column].quantile(0.95)
        original_count = len(self.data)
        self.data = self.data[self.data[self.target_column] <= upper_bound]
        removed_count = original_count - len(self.data)
        self.plot_score_distribution()  # Call the instance method
        print(f"Removed {removed_count} outliers (top 5%) in '{self.target_column}' above {upper_bound:.4f}")



    def compare_strong_vs_weak_kmers(
        self,
        min_occurrences=50,
        output_path=None,
        save=True,
        verbose=True,
    ):
        """
        Compare k-mer scores WITHOUT selection bias.
        
        Uses self.data, self.sequence_column, and self.target_column automatically.
        
        Parameters:
        -----------
        min_occurrences : int
            Minimum number of sequences a k-mer must appear in
        output_path : str, optional
            Output directory. If None, uses PRIMASE_RESULTS_BASE env var or 'results'
        save : bool
            Whether to save figures and CSVs
        verbose : bool
            Print progress messages
            
        Returns:
        --------
        dict with:
            - dinuc_stats: DataFrame with dinucleotide statistics
            - trinuc_stats: DataFrame with trinucleotide statistics
            - plots: dict of figure paths
        """
        
        # Set output path properly
        if output_path is None:
            base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
            output_path = os.path.join(base, "eda", "kmer_comparison")
        
        # Create output directory
        os.makedirs(output_path, exist_ok=True)
        
        if verbose:
            print("="*70)
            print("K-MER SCORE ANALYSIS (UNBIASED)")
            print("="*70)
            print(f"Output directory: {output_path}")
            print(f"Total sequences: {len(self.data)}")
            print(f"Min occurrences threshold: {min_occurrences}")
        
        # ========================================================================
        # DINUCLEOTIDES
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("ANALYZING DINUCLEOTIDES")
            print("="*70)
        
        nucleotides = ['A', 'C', 'G', 'T']
        all_dinucs = [n1 + n2 for n1 in nucleotides for n2 in nucleotides]
        
        dinuc_stats = []
        for dinuc in all_dinucs:
            # Find ALL sequences containing this dinucleotide
            mask = self.data[self.sequence_column].str.contains(dinuc, na=False)
            seqs_with_dinuc = self.data[mask]
            
            n_sequences = len(seqs_with_dinuc)
            
            if n_sequences < min_occurrences:
                continue  # Skip rare k-mers
            
            # Calculate statistics
            scores = seqs_with_dinuc[self.target_column].values
            
            dinuc_stats.append({
                'kmer': dinuc,
                'n_sequences': n_sequences,
                'median_score': np.median(scores),
                'mean_score': np.mean(scores),
                'std_score': np.std(scores),
                'min_score': np.min(scores),
                'max_score': np.max(scores),
                'q25_score': np.percentile(scores, 25),
                'q75_score': np.percentile(scores, 75),
            })
        
        dinuc_stats_df = pd.DataFrame(dinuc_stats).sort_values('median_score', ascending=False)
        
        if verbose:
            print(f"\nAnalyzed {len(dinuc_stats_df)} dinucleotides (passed filter)")
            print(f"\nTop 5 dinucleotides by median score:")
            print(dinuc_stats_df.head()[['kmer', 'median_score', 'mean_score', 'n_sequences']])
            print(f"\nBottom 5 dinucleotides by median score:")
            print(dinuc_stats_df.tail()[['kmer', 'median_score', 'mean_score', 'n_sequences']])
        
        # ========================================================================
        # TRINUCLEOTIDES
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("ANALYZING TRINUCLEOTIDES")
            print("="*70)
        
        all_trinucs = [n1 + n2 + n3 for n1 in nucleotides for n2 in nucleotides for n3 in nucleotides]
        
        trinuc_stats = []
        for trinuc in all_trinucs:
            # Find ALL sequences containing this trinucleotide
            mask = self.data[self.sequence_column].str.contains(trinuc, na=False)
            seqs_with_trinuc = self.data[mask]
            
            n_sequences = len(seqs_with_trinuc)
            
            if n_sequences < min_occurrences:
                continue  # Skip rare k-mers
            
            # Calculate statistics
            scores = seqs_with_trinuc[self.target_column].values
            
            trinuc_stats.append({
                'kmer': trinuc,
                'n_sequences': n_sequences,
                'median_score': np.median(scores),
                'mean_score': np.mean(scores),
                'std_score': np.std(scores),
                'min_score': np.min(scores),
                'max_score': np.max(scores),
                'q25_score': np.percentile(scores, 25),
                'q75_score': np.percentile(scores, 75),
            })
        
        trinuc_stats_df = pd.DataFrame(trinuc_stats).sort_values('median_score', ascending=False)
        
        if verbose:
            print(f"\nAnalyzed {len(trinuc_stats_df)} trinucleotides (passed filter)")
            print(f"\nTop 5 trinucleotides by median score:")
            print(trinuc_stats_df.head()[['kmer', 'median_score', 'mean_score', 'n_sequences']])
            print(f"\nBottom 5 trinucleotides by median score:")
            print(trinuc_stats_df.tail()[['kmer', 'median_score', 'mean_score', 'n_sequences']])
        
        # ========================================================================
        # SAVE CSVs
        # ========================================================================
        if save:
            dinuc_csv = os.path.join(output_path, "dinucleotide_comparison.csv")
            trinuc_csv = os.path.join(output_path, "trinucleotide_comparison.csv")
            
            dinuc_stats_df.to_csv(dinuc_csv, index=False, float_format='%.6f')
            trinuc_stats_df.to_csv(trinuc_csv, index=False, float_format='%.6f')
            
            if verbose:
                print(f"\n✓ Saved dinucleotide stats: {dinuc_csv}")
                print(f"✓ Saved trinucleotide stats: {trinuc_csv}")
        
        # ========================================================================
        # VISUALIZATIONS
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("GENERATING VISUALIZATIONS")
            print("="*70)
        
        plot_paths = {}
        
        # Plot 1: Dinucleotide comparison
        fig1 = self._plot_kmer_comparison(
            dinuc_stats_df,
            title='Dinucleotide Median Scores (All Sequences)',
            kmer_type='Dinucleotide'
        )
        if save:
            path1 = os.path.join(output_path, "dinucleotide_comparison.png")
            fig1.savefig(path1, dpi=150, bbox_inches='tight')
            plot_paths['dinucleotide'] = str(path1)
            if verbose:
                print(f"✓ Saved dinucleotide plot: {path1}")
            plt.close(fig1)
        
        # Plot 2: Trinucleotide comparison (top 20)
        fig2 = self._plot_kmer_comparison(
            trinuc_stats_df.head(20),
            title='Top 20 Trinucleotides by Median Score',
            kmer_type='Trinucleotide'
        )
        if save:
            path2 = os.path.join(output_path, "trinucleotide_comparison_top20.png")
            fig2.savefig(path2, dpi=150, bbox_inches='tight')
            plot_paths['trinucleotide_top'] = str(path2)
            if verbose:
                print(f"✓ Saved trinucleotide top plot: {path2}")
            plt.close(fig2)
        
        # Plot 3: Trinucleotide comparison (bottom 20)
        fig3 = self._plot_kmer_comparison(
            trinuc_stats_df.tail(20),
            title='Bottom 20 Trinucleotides by Median Score',
            kmer_type='Trinucleotide'
        )
        if save:
            path3 = os.path.join(output_path, "trinucleotide_comparison_bottom20.png")
            fig3.savefig(path3, dpi=150, bbox_inches='tight')
            plot_paths['trinucleotide_bottom'] = str(path3)
            if verbose:
                print(f"✓ Saved trinucleotide bottom plot: {path3}")
            plt.close(fig3)
        
        # Plot 4: Heatmap comparison
        fig4 = self._plot_kmer_heatmap(
            dinuc_stats_df=dinuc_stats_df,
            trinuc_stats_df=trinuc_stats_df,
        )
        if save:
            path4 = os.path.join(output_path, "kmer_heatmap_comparison.png")
            fig4.savefig(path4, dpi=150, bbox_inches='tight')
            plot_paths['heatmap'] = str(path4)
            if verbose:
                print(f"✓ Saved heatmap: {path4}")
            plt.close(fig4)
        
        if verbose:
            print("\n" + "="*70)
            print("✓ ANALYSIS COMPLETE")
            print("="*70)
        
        return {
            'dinuc_stats': dinuc_stats_df,
            'trinuc_stats': trinuc_stats_df,
            'plots': plot_paths,
        }


    @staticmethod
    def count_kmers_overlapping(sequence, k):
        """
        Count all overlapping k-mers in a DNA sequence.
        
        Parameters:
        -----------
        sequence : str
            DNA sequence (e.g., "ATGCG")
        k : int
            K-mer length (e.g., 2, 3, 4)
        
        Returns:
        --------
        dict : {kmer: count}
        
        Example:
        --------
        >>> count_kmers_overlapping("ATGATG", 3)
        {'ATG': 2, 'TGA': 1, 'GAT': 1}
        """
        kmer_counts = {}
        
        # Slide a window of size k through the sequence
        for i in range(len(sequence) - k + 1):
            kmer = sequence[i:i+k].upper()
            kmer_counts[kmer] = kmer_counts.get(kmer, 0) + 1
        
        return kmer_counts
    
    def extract_kmer_count_features(self, k_values=[2, 3, 4], verbose=True):
        """
        Extract k-mer count features from all sequences in self.data.
        
        Parameters:
        -----------
        k_values : list
            K-mer lengths to extract (default: [2, 3, 4])
        verbose : bool
            Print progress
        
        Returns:
        --------
        dict : {
            'counts': {k: DataFrame},
            'correlations': {k: DataFrame}  # empty for now
        }
        """
        if verbose:
            print("="*70)
            print("EXTRACTING K-MER COUNT FEATURES")
            print("="*70)
        
        # Get sequence column name
        if hasattr(self, 'sequence_column'):
            sequences = self.data[self.sequence_column]
        else:
            # Try common names
            if 'Sequence' in self.data.columns:
                sequences = self.data['Sequence']
            elif 'sequence' in self.data.columns:
                sequences = self.data['sequence']
            else:
                raise ValueError("Cannot find sequence column in data!")
        
        kmer_count_dfs = {}
        kmer_correlation_dfs = {}
        
        for k in k_values:
            if verbose:
                print(f"\nProcessing {k}-mers...")
            
            # Get all possible k-mers for this k
            from itertools import product
            all_possible_kmers = [''.join(p) for p in product('ATGC', repeat=k)]
            
            # Count k-mers in each sequence
            sequence_kmer_counts = []
            
            for seq in sequences:
                kmer_counts = self.count_kmers_overlapping(seq, k)
                
                # Create a vector with counts for all possible k-mers
                count_vector = [kmer_counts.get(kmer, 0) for kmer in all_possible_kmers]
                sequence_kmer_counts.append(count_vector)
            
            # Create DataFrame
            df = pd.DataFrame(
                sequence_kmer_counts,
                columns=all_possible_kmers
            )
            
            # Filter k-mers with low variance (like in the paper)
            kmer_variances = df.var()
            min_variance = 0.0001
            valid_kmers = kmer_variances[kmer_variances > min_variance].index.tolist()
            
            df_filtered = df[valid_kmers]
            
            kmer_count_dfs[k] = df_filtered
            
            # Create empty correlation df (we don't need it for PCA)
            kmer_correlation_dfs[k] = pd.DataFrame(
                [{'kmer': kmer, 'correlation': 0, 'abs_correlation': 0} for kmer in valid_kmers]
            )
            
            if verbose:
                print(f"  ✓ {k}-mers: {df_filtered.shape[1]} k-mers (after variance filter) × {df_filtered.shape[0]} sequences")
                print(f"    Original k-mers: {df.shape[1]}")
                print(f"    Filtered out: {df.shape[1] - df_filtered.shape[1]} (low variance)")
                print(f"    Total counts: {df_filtered.sum().sum():.0f}")
                print(f"    Avg counts per sequence: {df_filtered.sum(axis=1).mean():.1f}")
        
        if verbose:
            print("\n" + "="*70)
            print("✓ K-MER COUNT EXTRACTION COMPLETE")
            print("="*70)
        
        return {
            'counts': kmer_count_dfs,
            'correlations': kmer_correlation_dfs
        }



    def _plot_kmer_comparison(self, stats_df, title, kmer_type):
        """
        Plot k-mer scores with median, mean, and distribution info.
        Private helper method.
        """
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        
        # Plot 1: Median scores bar chart
        ax1 = axes[0, 0]
        colors = ['#4ECDC4' if ms > 0.5 else '#FF6B6B' for ms in stats_df['median_score']]
        ax1.barh(range(len(stats_df)), stats_df['median_score'], color=colors, alpha=0.7, edgecolor='black')
        ax1.set_yticks(range(len(stats_df)))
        ax1.set_yticklabels(stats_df['kmer'], fontsize=9, fontweight='bold')
        ax1.set_xlabel('Median Score', fontsize=11, fontweight='bold')
        ax1.set_title(f'{kmer_type} Median Scores', fontsize=12, fontweight='bold', pad=10)
        ax1.axvline(0.5, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.invert_yaxis()
        
        # Plot 2: Mean vs Median scatter
        ax2 = axes[0, 1]
        scatter = ax2.scatter(stats_df['median_score'], stats_df['mean_score'],
                            s=stats_df['n_sequences']/10, alpha=0.6, 
                            c=stats_df['median_score'], cmap='RdYlGn',
                            edgecolors='black', linewidth=1)
        
        # Diagonal line
        max_val = max(stats_df['median_score'].max(), stats_df['mean_score'].max())
        ax2.plot([0, max_val], [0, max_val], 'k--', linewidth=1, alpha=0.5)
        
        ax2.set_xlabel('Median Score', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Mean Score', fontsize=11, fontweight='bold')
        ax2.set_title('Mean vs Median (size = n_sequences)', fontsize=12, fontweight='bold', pad=10)
        ax2.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax2, label='Median Score')
        
        # Annotate extremes
        for idx, row in stats_df.head(3).iterrows():
            ax2.annotate(row['kmer'], (row['median_score'], row['mean_score']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, fontweight='bold', color='#4ECDC4')
        for idx, row in stats_df.tail(3).iterrows():
            ax2.annotate(row['kmer'], (row['median_score'], row['mean_score']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, fontweight='bold', color='#FF6B6B')
        
        # Plot 3: Number of sequences per k-mer
        ax3 = axes[1, 0]
        ax3.barh(range(len(stats_df)), stats_df['n_sequences'], 
                color='#95E1D3', alpha=0.7, edgecolor='black')
        ax3.set_yticks(range(len(stats_df)))
        ax3.set_yticklabels(stats_df['kmer'], fontsize=9, fontweight='bold')
        ax3.set_xlabel('Number of Sequences', fontsize=11, fontweight='bold')
        ax3.set_title(f'{kmer_type} Occurrence Count', fontsize=12, fontweight='bold', pad=10)
        ax3.grid(True, alpha=0.3, axis='x')
        ax3.invert_yaxis()
        
        # Plot 4: IQR visualization
        ax4 = axes[1, 1]
        for i, (idx, row) in enumerate(stats_df.head(10).iterrows()):
            # Plot median as point
            ax4.plot(row['median_score'], i, 'o', color='black', markersize=8, zorder=3)
            # Plot IQR as line
            ax4.plot([row['q25_score'], row['q75_score']], [i, i], 
                    color='#4ECDC4', linewidth=4, alpha=0.7, zorder=2)
            # Plot range as thin line
            ax4.plot([row['min_score'], row['max_score']], [i, i], 
                    color='gray', linewidth=1, alpha=0.5, zorder=1)
        
        ax4.set_yticks(range(len(stats_df.head(10))))
        ax4.set_yticklabels(stats_df.head(10)['kmer'], fontsize=9, fontweight='bold')
        ax4.set_xlabel('Score Distribution', fontsize=11, fontweight='bold')
        ax4.set_title(f'Top 10 {kmer_type}s - Score Distribution', fontsize=12, fontweight='bold', pad=10)
        ax4.grid(True, alpha=0.3, axis='x')
        ax4.invert_yaxis()
        
        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='black', markersize=8, label='Median'),
            Line2D([0], [0], color='#4ECDC4', linewidth=4, label='IQR (Q25-Q75)'),
            Line2D([0], [0], color='gray', linewidth=1, label='Min-Max Range'),
        ]
        ax4.legend(handles=legend_elements, loc='best', fontsize=9)
        
        plt.tight_layout()
        return fig


    def _plot_kmer_heatmap(self, dinuc_stats_df, trinuc_stats_df):
        """
        Create heatmap showing k-mer median scores.
        Private helper method.
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        fig.suptitle('K-mer Median Scores Heatmaps', fontsize=16, fontweight='bold', y=0.995)
        
        nucleotides = ['A', 'C', 'G', 'T']
        
        # Dinucleotides - Median scores
        ax1 = axes[0, 0]
        # Create 4x4 matrix from dinucleotide data
        dinuc_matrix = np.zeros((4, 4))
        for idx, row in dinuc_stats_df.iterrows():
            kmer = row['kmer']
            i = nucleotides.index(kmer[0])
            j = nucleotides.index(kmer[1])
            dinuc_matrix[i, j] = row['median_score']
        
        im1 = ax1.imshow(dinuc_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax1.set_xticks(range(4))
        ax1.set_yticks(range(4))
        ax1.set_xticklabels(nucleotides, fontsize=11, fontweight='bold')
        ax1.set_yticklabels(nucleotides, fontsize=11, fontweight='bold')
        ax1.set_xlabel('Second Nucleotide', fontsize=11, fontweight='bold')
        ax1.set_ylabel('First Nucleotide', fontsize=11, fontweight='bold')
        ax1.set_title('Dinucleotides - Median Score Heatmap', fontsize=12, fontweight='bold', pad=10)
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label='Median Score')
        
        for i in range(4):
            for j in range(4):
                ax1.text(j, i, f'{dinuc_matrix[i, j]:.3f}',
                        ha="center", va="center", color="black", fontsize=9, fontweight='bold')
        
        # Dinucleotides - Number of sequences
        ax2 = axes[0, 1]
        dinuc_count_matrix = np.zeros((4, 4))
        for idx, row in dinuc_stats_df.iterrows():
            kmer = row['kmer']
            i = nucleotides.index(kmer[0])
            j = nucleotides.index(kmer[1])
            dinuc_count_matrix[i, j] = row['n_sequences']
        
        im2 = ax2.imshow(dinuc_count_matrix, cmap='Blues', aspect='auto')
        ax2.set_xticks(range(4))
        ax2.set_yticks(range(4))
        ax2.set_xticklabels(nucleotides, fontsize=11, fontweight='bold')
        ax2.set_yticklabels(nucleotides, fontsize=11, fontweight='bold')
        ax2.set_xlabel('Second Nucleotide', fontsize=11, fontweight='bold')
        ax2.set_ylabel('First Nucleotide', fontsize=11, fontweight='bold')
        ax2.set_title('Dinucleotides - Sequence Count Heatmap', fontsize=12, fontweight='bold', pad=10)
        plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label='N Sequences')
        
        for i in range(4):
            for j in range(4):
                ax2.text(j, i, f'{int(dinuc_count_matrix[i, j])}',
                        ha="center", va="center", color="black", fontsize=9, fontweight='bold')
        
        # Trinucleotides - Top 20 by median score
        ax3 = axes[1, 0]
        top_trinucs = trinuc_stats_df.head(20)
        ax3.barh(range(len(top_trinucs)), top_trinucs['median_score'], 
                color='#4ECDC4', alpha=0.7, edgecolor='black')
        ax3.set_yticks(range(len(top_trinucs)))
        ax3.set_yticklabels(top_trinucs['kmer'], fontsize=9, fontweight='bold')
        ax3.set_xlabel('Median Score', fontsize=11, fontweight='bold')
        ax3.set_title('Top 20 Trinucleotides by Median Score', fontsize=12, fontweight='bold', pad=10)
        ax3.grid(True, alpha=0.3, axis='x')
        ax3.invert_yaxis()
        
        # Trinucleotides - Bottom 20 by median score
        ax4 = axes[1, 1]
        bottom_trinucs = trinuc_stats_df.tail(20)
        ax4.barh(range(len(bottom_trinucs)), bottom_trinucs['median_score'],
                color='#FF6B6B', alpha=0.7, edgecolor='black')
        ax4.set_yticks(range(len(bottom_trinucs)))
        ax4.set_yticklabels(bottom_trinucs['kmer'], fontsize=9, fontweight='bold')
        ax4.set_xlabel('Median Score', fontsize=11, fontweight='bold')
        ax4.set_title('Bottom 20 Trinucleotides by Median Score', fontsize=12, fontweight='bold', pad=10)
        ax4.grid(True, alpha=0.3, axis='x')
        ax4.invert_yaxis()
        
        plt.tight_layout()
        return fig


    def analyze_kmer_fraction_score_correlation(
        self,
        min_variance=0.0001,
        kmer_lengths=[2, 3, 4, 5, 6],
        output_path=None,
        save=True,
        verbose=True,
        transparent_bg=False,
    ):
        """
        Analyze correlation between k-mer fraction and binding score.
        Now supports k-mers of length 2-6!
        """
        
        from itertools import product
        from scipy.stats import pearsonr, spearmanr
        
        def get_adaptive_variance(k, base_variance=0.0001):
            """
            Adaptive variance thresholds for different k-mer lengths.
            Longer k-mers are rarer and need lower thresholds.
            """
            thresholds = {
                2: base_variance,
                3: base_variance,
                4: base_variance * 0.5,
                5: base_variance * 0.1,
                6: base_variance * 0.01,
            }
            return thresholds.get(k, base_variance)
        
        if output_path is None:
            base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
            output_path = os.path.join(base, "eda", "kmer_fraction_correlation")
        
        os.makedirs(output_path, exist_ok=True)
        
        if verbose:
            print("="*70)
            print("K-MER FRACTION-SCORE CORRELATION ANALYSIS")
            print("="*70)
            print(f"Output: {output_path}")
            print(f"Sequences: {len(self.data)}")
            print(f"K-mer lengths: {kmer_lengths}")
        
        sequences = self.data[self.sequence_column]
        scores = self.data[self.target_column].values
        nucleotides = ['A', 'C', 'G', 'T']
        
        all_fractions = {}
        all_correlations = {}
        
        # ========================================================================
        # CALCULATE K-MER FRACTIONS FOR ALL LENGTHS
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 1: Calculating k-mer fractions")
            print("="*70)
        
        for k in kmer_lengths:
            if verbose:
                print(f"\nProcessing {k}-mers...")
            
            all_kmers = [''.join(p) for p in product(nucleotides, repeat=k)]
            
            if verbose:
                print(f"  Total {k}-mers: {len(all_kmers)}")
            
            kmer_fractions = pd.DataFrame()
            for kmer in all_kmers:
                counts = sequences.str.count(kmer).values
                lengths = sequences.str.len().values
                fractions = counts / lengths
                kmer_fractions[kmer] = fractions
            
            all_fractions[k] = kmer_fractions
            
            if verbose:
                print(f"  ✓ Shape: {kmer_fractions.shape}")
                print(f"  ✓ Memory: ~{kmer_fractions.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        
        # ========================================================================
        # CALCULATE CORRELATIONS WITH SCORE
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 2: Calculating correlations with score")
            print("="*70)
        
        for k in kmer_lengths:
            if verbose:
                print(f"\nProcessing {k}-mer correlations...")
            
            kmer_fractions = all_fractions[k]
            correlations = []
            
            min_var = get_adaptive_variance(k, min_variance)
            
            if verbose and min_var != min_variance:
                print(f"  Using adaptive variance threshold: {min_var:.2e} (base: {min_variance:.2e})")
            
            for kmer in kmer_fractions.columns:
                fractions = kmer_fractions[kmer].values
                
                if fractions.var() < min_var:
                    continue
                
                pearson_r, pearson_p = pearsonr(fractions, scores)
                spearman_r, spearman_p = spearmanr(fractions, scores)
                
                correlations.append({
                    'kmer': kmer,
                    'pearson_r': pearson_r,
                    'pearson_p': pearson_p,
                    'spearman_r': spearman_r,
                    'spearman_p': spearman_p,
                    'mean_fraction': fractions.mean(),
                    'std_fraction': fractions.std(),
                    'median_fraction': np.median(fractions),
                    'min_fraction': fractions.min(),
                    'max_fraction': fractions.max(),
                })
            
            if len(correlations) == 0:
                if verbose:
                    print(f"  ⚠️  WARNING: No {k}-mers passed variance filter!")
                    print(f"     Threshold used: {min_var:.2e}")
                    print(f"     All {k}-mers filtered out - consider lowering threshold")
                all_correlations[k] = pd.DataFrame()
                continue
            
            corr_df = pd.DataFrame(correlations).sort_values('pearson_r', ascending=False)
            all_correlations[k] = corr_df
            
            if verbose:
                filtered_count = len(kmer_fractions.columns) - len(corr_df)
                print(f"  ✓ Analyzed: {len(corr_df)} {k}-mers (filtered: {filtered_count})")
                print(f"\n  Top 3:")
                print(corr_df.head(3)[['kmer', 'pearson_r', 'mean_fraction']].to_string(index=False))
                print(f"\n  Bottom 3:")
                print(corr_df.tail(3)[['kmer', 'pearson_r', 'mean_fraction']].to_string(index=False))
        
        # ========================================================================
        # SAVE CSVs
        # ========================================================================
        if save:
            if verbose:
                print("\n" + "="*70)
                print("STEP 3: Saving CSV files")
                print("="*70)
            
            kmer_names = {2: 'dinucleotide', 3: 'trinucleotide', 4: 'tetranucleotide', 
                        5: 'pentanucleotide', 6: 'hexanucleotide'}
            
            for k in kmer_lengths:
                name = kmer_names[k]
                
                if k not in all_correlations or len(all_correlations[k]) == 0:
                    if verbose:
                        print(f"  ⚠️  Skipped: {name}_correlations.csv (no data)")
                    continue
                
                corr_csv = os.path.join(output_path, f"{name}_correlations.csv")
                all_correlations[k].to_csv(corr_csv, index=False, float_format='%.6f')
                
                if verbose:
                    print(f"  ✓ Saved: {name}_correlations.csv")
                
                if k <= 3:
                    frac_csv = os.path.join(output_path, f"{name}_fractions.csv")
                    all_fractions[k].to_csv(frac_csv, index=False, float_format='%.6f')
                    if verbose:
                        print(f"  ✓ Saved: {name}_fractions.csv")
                else:
                    if verbose:
                        print(f"  ⚠️  Skipped: {name}_fractions.csv (too large: {all_fractions[k].shape[1]} columns)")
        
        # ========================================================================
        # VISUALIZATIONS
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 4: Creating visualizations")
            print("="*70)

        plot_paths = {}
        kmer_names = {2: 'dinucleotide', 3: 'trinucleotide', 4: 'tetranucleotide', 
                    5: 'pentanucleotide', 6: 'hexanucleotide'}

        if 2 in kmer_lengths and 3 in kmer_lengths:
            if len(all_correlations.get(2, [])) > 0 and len(all_correlations.get(3, [])) > 0:
                fig1 = self._plot_kmer_fraction_correlations(
                    all_correlations[2], all_correlations[3]
                )
                if save:
                    path1 = os.path.join(output_path, "kmer_correlations.svg")
                    fig1.savefig(path1, format='svg', transparent=transparent_bg, bbox_inches='tight')
                    plot_paths['correlations'] = path1
                    if verbose:
                        print(f"✓ Saved: {path1}")
                    plt.close(fig1)

        for k in kmer_lengths:
            name = kmer_names[k]
            
            if k not in all_correlations or len(all_correlations[k]) == 0:
                if verbose:
                    print(f"\n  ⚠️  Skipping {name} plots (no data)")
                continue
            
            if verbose:
                print(f"\n  Creating {name} scatter plots...")
            
            fig_top = self._plot_kmer_fraction_scatter_top(
                all_fractions[k], all_correlations[k], scores
            )
            if save:
                path_top = os.path.join(output_path, f"{name}_top_scatter.png")
                fig_top.savefig(path_top, dpi=150, transparent=transparent_bg, bbox_inches='tight')
                plot_paths[f'{name}_top'] = path_top
                if verbose:
                    print(f"    ✓ {name}_top_scatter.png")
                plt.close(fig_top)
            
            fig_bottom = self._plot_kmer_fraction_scatter_bottom(
                all_fractions[k], all_correlations[k], scores
            )
            if save:
                path_bottom = os.path.join(output_path, f"{name}_bottom_scatter.png")
                fig_bottom.savefig(path_bottom, dpi=150, transparent=transparent_bg, bbox_inches='tight')
                plot_paths[f'{name}_bottom'] = path_bottom
                if verbose:
                    print(f"    ✓ {name}_bottom_scatter.png")
                plt.close(fig_bottom)

        if 2 in kmer_lengths and len(all_correlations.get(2, [])) > 0:
            fig4 = self._plot_fraction_correlation_heatmap(all_correlations[2])
            if save:
                path4 = os.path.join(output_path, "correlation_heatmap.png")
                fig4.savefig(path4, dpi=150, transparent=transparent_bg, bbox_inches='tight')
                plot_paths['heatmap'] = path4
                if verbose:
                    print(f"✓ Saved: {path4}")
                plt.close(fig4)
        
        if verbose:
            print("\n" + "="*70)
            print("✓ ANALYSIS COMPLETE")
            print("="*70)
            total_analyzed = sum(len(df) for df in all_correlations.values() if len(df) > 0)
            print(f"\nTotal k-mers analyzed: {total_analyzed}")
            print(f"Plots created: {len(plot_paths)}")
        
        result = {
            'correlations': all_correlations,
            'fractions': all_fractions,
            'plots': plot_paths,
        }
        


        if 2 in kmer_lengths:
            result['dinuc_correlations'] = all_correlations[2]
            result['dinuc_fractions'] = all_fractions[2]
        if 3 in kmer_lengths:
            result['trinuc_correlations'] = all_correlations[3]
            result['trinuc_fractions'] = all_fractions[3]
        
        return result

    def _plot_kmer_fraction_correlations(self, dinuc_df, trinuc_df):
        """Plot correlation bar charts"""
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        fig.suptitle('K-mer Fraction-Score Correlations', fontsize=16, fontweight='bold')
        
        # Dinuc - all
        ax1 = axes[0, 0]
        colors = ['#4ECDC4' if r > 0 else '#FF6B6B' for r in dinuc_df['pearson_r']]
        ax1.barh(range(len(dinuc_df)), dinuc_df['pearson_r'], color=colors, alpha=0.7, edgecolor='black')
        ax1.set_yticks(range(len(dinuc_df)))
        ax1.set_yticklabels(dinuc_df['kmer'], fontsize=14, fontweight='bold')  # Increased from 9 to 14
        ax1.set_xlabel('Pearson Correlation', fontsize=12, fontweight='bold')
        ax1.set_title('Dinucleotides - All', fontsize=13, fontweight='bold')
        ax1.axvline(0, color='black', linestyle='--', linewidth=1)
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.invert_yaxis()
        
        # Dinuc - significant only (p<0.05)
        ax2 = axes[0, 1]
        dinuc_sig = dinuc_df[dinuc_df['pearson_p'] < 0.05]
        if len(dinuc_sig) > 0:
            colors2 = ['#4ECDC4' if r > 0 else '#FF6B6B' for r in dinuc_sig['pearson_r']]
            ax2.barh(range(len(dinuc_sig)), dinuc_sig['pearson_r'], color=colors2, alpha=0.7, edgecolor='black')
            ax2.set_yticks(range(len(dinuc_sig)))
            ax2.set_yticklabels(dinuc_sig['kmer'], fontsize=14, fontweight='bold')  # Increased from 9 to 14
            ax2.set_xlabel('Pearson Correlation', fontsize=12, fontweight='bold')
            ax2.set_title(f'Dinucleotides - Significant (p<0.05, n={len(dinuc_sig)})', fontsize=13, fontweight='bold')
            ax2.axvline(0, color='black', linestyle='--', linewidth=1)
            ax2.grid(True, alpha=0.3, axis='x')
            ax2.invert_yaxis()
        
        # Trinuc - top 20
        ax3 = axes[1, 0]
        trinuc_top = trinuc_df.head(20)
        ax3.barh(range(len(trinuc_top)), trinuc_top['pearson_r'], 
                color='#4ECDC4', alpha=0.7, edgecolor='black')
        ax3.set_yticks(range(len(trinuc_top)))
        ax3.set_yticklabels(trinuc_top['kmer'], fontsize=14, fontweight='bold')  # Increased from 9 to 14
        ax3.set_xlabel('Pearson Correlation', fontsize=12, fontweight='bold')
        ax3.set_title('Top 20 Trinucleotides (Positive)', fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')
        ax3.invert_yaxis()
        
        # Trinuc - bottom 20
        ax4 = axes[1, 1]
        trinuc_bottom = trinuc_df.tail(20)
        ax4.barh(range(len(trinuc_bottom)), trinuc_bottom['pearson_r'],
                color='#FF6B6B', alpha=0.7, edgecolor='black')
        ax4.set_yticks(range(len(trinuc_bottom)))
        ax4.set_yticklabels(trinuc_bottom['kmer'], fontsize=14, fontweight='bold')  # Increased from 9 to 14
        ax4.set_xlabel('Pearson Correlation', fontsize=12, fontweight='bold')
        ax4.set_title('Bottom 20 Trinucleotides (Negative)', fontsize=13, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='x')
        ax4.invert_yaxis()
        
        plt.tight_layout()
        return fig


    def _plot_kmer_fraction_scatter_top(self, fractions_df, corr_df, scores):
        """Scatter plots for top k-mers (X=fraction, Y=score)"""
        fig, axes = plt.subplots(3, 3, figsize=(18, 16))
        fig.suptitle('Top 9 Trinucleotides: Fraction vs Score', fontsize=16, fontweight='bold')
        
        top_kmers = corr_df.head(9)['kmer'].tolist()
        
        for idx, (ax, kmer) in enumerate(zip(axes.flat, top_kmers)):
            fracs = fractions_df[kmer].values
            corr = corr_df[corr_df['kmer'] == kmer]['pearson_r'].values[0]
            pval = corr_df[corr_df['kmer'] == kmer]['pearson_p'].values[0]
            
            # Scatter
            ax.scatter(fracs, scores, alpha=0.5, s=10, color='#4ECDC4', edgecolors='black', linewidth=0.5)
            
            # Regression line
            z = np.polyfit(fracs, scores, 1)
            p = np.poly1d(z)
            ax.plot(sorted(fracs), p(sorted(fracs)), "r--", linewidth=2, alpha=0.8)
            
            ax.set_xlabel(f'{kmer} Fraction', fontsize=10, fontweight='bold')
            ax.set_ylabel('Score', fontsize=10, fontweight='bold')
            ax.set_title(f'{kmer}: r={corr:.3f}, p={pval:.2e}', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


    def _plot_kmer_fraction_scatter_bottom(self, fractions_df, corr_df, scores):
        """Scatter plots for bottom k-mers (X=fraction, Y=score)"""
        fig, axes = plt.subplots(3, 3, figsize=(18, 16))
        fig.suptitle('Bottom 9 Trinucleotides: Fraction vs Score', fontsize=16, fontweight='bold')
        
        bottom_kmers = corr_df.tail(9)['kmer'].tolist()
        
        for idx, (ax, kmer) in enumerate(zip(axes.flat, bottom_kmers)):
            fracs = fractions_df[kmer].values
            corr = corr_df[corr_df['kmer'] == kmer]['pearson_r'].values[0]
            pval = corr_df[corr_df['kmer'] == kmer]['pearson_p'].values[0]
            
            # Scatter
            ax.scatter(fracs, scores, alpha=0.5, s=10, color='#FF6B6B', edgecolors='black', linewidth=0.5)
            
            # Regression line
            z = np.polyfit(fracs, scores, 1)
            p = np.poly1d(z)
            ax.plot(sorted(fracs), p(sorted(fracs)), "r--", linewidth=2, alpha=0.8)
            
            ax.set_xlabel(f'{kmer} Fraction', fontsize=10, fontweight='bold')
            ax.set_ylabel('Score', fontsize=10, fontweight='bold')
            ax.set_title(f'{kmer}: r={corr:.3f}, p={pval:.2e}', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


    def _plot_fraction_correlation_heatmap(self, dinuc_df):
        """Heatmap of dinucleotide correlations"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Create 4x4 matrix
        nucleotides = ['A', 'C', 'G', 'T']
        corr_matrix = np.zeros((4, 4))
        
        for idx, row in dinuc_df.iterrows():
            kmer = row['kmer']
            i = nucleotides.index(kmer[0])
            j = nucleotides.index(kmer[1])
            corr_matrix[i, j] = row['pearson_r']
        
        im = ax.imshow(corr_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(nucleotides, fontsize=12, fontweight='bold')
        ax.set_yticklabels(nucleotides, fontsize=12, fontweight='bold')
        ax.set_xlabel('Second Nucleotide', fontsize=13, fontweight='bold')
        ax.set_ylabel('First Nucleotide', fontsize=13, fontweight='bold')
        ax.set_title('Dinucleotide Fraction-Score Correlation Heatmap', fontsize=14, fontweight='bold', pad=15)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Pearson Correlation', fontsize=12, fontweight='bold')
        
        # Add values
        for i in range(4):
            for j in range(4):
                text_color = 'white' if abs(corr_matrix[i, j]) > 0.5 else 'black'
                ax.text(j, i, f'{corr_matrix[i, j]:.3f}',
                        ha="center", va="center", color=text_color, fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        return fig


    

    def extract_center_from_sequence(self, sequence, positions=(15, 16, 17)):
        """
        Extract center trinucleotide from sequence at specified positions.
        
        Parameters:
        -----------
        sequence : str
            DNA sequence
        positions : tuple
            Positions to extract (default: 15, 16, 17 for 0-indexed)
            
        Returns:
        --------
        str or None
            Center trinucleotide or None if sequence too short
        """
        if len(sequence) < max(positions) + 1:
            return None
        return ''.join([sequence[i] for i in positions])


    # ============================================================================
    # MAIN ANALYSIS FUNCTION
    # ============================================================================

# ============================================================================
# CENTER + K-MER ANALYSIS - UPGRADE VERSION
# ============================================================================
# Focus: "Norah shenidleket" = centers that JUMP from baseline!
# Key metric: UPGRADE (Best - Baseline) instead of Difference (Best - Worst)
# ============================================================================

    def analyze_center_kmer_fraction_combined(
        self,
        center_positions=(15, 16, 17),
        min_sequences_per_center=30,
        min_variance=0.0001,
        min_upgrade=0.05,  # ← CHANGED: was min_difference
        high_percentile=75,
        output_path=None,
        save=True,
        verbose=True,
        transparent_bg=False,
    ):
        """
        Comprehensive analysis of center + k-mer effects on score.
        
        ✨ UPGRADED VERSION: Focus on "UPGRADE from baseline" instead of "difference"
        
        Features:
        - HIGH = 75th percentile (top 25%)
        - Only centers with significant UPGRADE (best - baseline > min_upgrade)
        - One best combo per center (not all 20)
        - K-mer enrichment analysis
        - "Norah shenidleket" = centers that JUMP from baseline!
        
        Parameters:
        -----------
        center_positions : tuple
            Positions for center extraction (default: 15,16,17)
        min_sequences_per_center : int
            Minimum sequences needed for a center to be analyzed
        min_variance : float
            Minimum variance for k-mer fraction
        min_upgrade : float
            Minimum upgrade (best - baseline) for selective centers
        high_percentile : int
            Percentile threshold for HIGH (default: 75 = top 25%)
        output_path : str, optional
            Output directory
        save : bool
            Whether to save outputs
        verbose : bool
            Print progress
            
        Returns:
        --------
        dict with results
        """
        
        # Set output path
        if output_path is None:
            base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
            output_path = os.path.join(base, "eda", "center_kmer_combined")
        
        os.makedirs(output_path, exist_ok=True)
        
        if verbose:
            print("="*70)
            print("CENTER + K-MER ANALYSIS (UPGRADE VERSION)")
            print("="*70)
            print(f"Output: {output_path}")
            print(f"HIGH threshold: {high_percentile}th percentile (top {100-high_percentile}%)")
            print(f"Min upgrade: {min_upgrade} (Best - Baseline)")
        
        # ========================================================================
        # STEP 1: EXTRACT CENTERS
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 1: Extracting centers")
            print("="*70)
        
        df = self.data.copy()
        df['center'] = df[self.sequence_column].apply(
            lambda s: self.extract_center_from_sequence(s, center_positions)
        )
        df_valid = df[df['center'].notna()].copy()
        
        if verbose:
            print(f"Valid sequences: {len(df_valid)}/{len(df)}")
            print(f"Unique centers: {df_valid['center'].nunique()}")
        
        # ========================================================================
        # STEP 2: CALCULATE K-MER FRACTIONS
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 2: Calculating k-mer fractions")
            print("="*70)
        
        sequences = df_valid[self.sequence_column]
        scores = df_valid[self.target_column].values
        
        nucleotides = ['A', 'C', 'G', 'T']
        all_trinucs = [n1 + n2 + n3 for n1 in nucleotides 
                    for n2 in nucleotides for n3 in nucleotides]
        
        trinuc_fractions = pd.DataFrame()
        for trinuc in all_trinucs:
            counts = sequences.str.count(trinuc).values
            lengths = sequences.str.len().values
            fractions = counts / lengths
            trinuc_fractions[trinuc] = fractions
        
        if verbose:
            print(f"Calculated fractions for {len(all_trinucs)} trinucleotides")
        
        # ========================================================================
        # STEP 3: GLOBAL CORRELATIONS
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 3: Global k-mer correlations")
            print("="*70)
        
        global_correlations = []
        for trinuc in all_trinucs:
            fractions = trinuc_fractions[trinuc].values
            
            if fractions.var() < min_variance:
                continue
            
            pearson_r, pearson_p = pearsonr(fractions, scores)
            
            global_correlations.append({
                'kmer': trinuc,
                'global_pearson_r': pearson_r,
                'global_pearson_p': pearson_p,
                'mean_fraction': fractions.mean(),
            })
        
        global_corr_df = pd.DataFrame(global_correlations).sort_values(
            'global_pearson_r', ascending=False
        )
        
        if verbose:
            print(f"\nTop 5 k-mers globally:")
            print(global_corr_df.head()[['kmer', 'global_pearson_r']])
        
        # ========================================================================
        # STEP 4: PER-CENTER CORRELATIONS
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 4: K-mer correlations per center")
            print("="*70)
        
        center_counts = df_valid['center'].value_counts()
        common_centers = center_counts[center_counts >= min_sequences_per_center].index.tolist()
        
        if verbose:
            print(f"Analyzing {len(common_centers)} centers (min {min_sequences_per_center} seqs)")
        
        per_center_results = []
        
        for center in common_centers:
            mask = df_valid['center'] == center
            center_scores = df_valid[mask][self.target_column].values
            center_fractions = trinuc_fractions[mask]
            
            n_seqs = len(center_scores)
            
            for trinuc in all_trinucs:
                fracs = center_fractions[trinuc].values
                
                if fracs.var() < min_variance:
                    continue
                
                pearson_r, pearson_p = pearsonr(fracs, center_scores)
                
                per_center_results.append({
                    'center': center,
                    'kmer': trinuc,
                    'n_sequences': n_seqs,
                    'pearson_r': pearson_r,
                    'pearson_p': pearson_p,
                    'mean_fraction': fracs.mean(),
                    'median_score': np.median(center_scores),
                })
        
        per_center_df = pd.DataFrame(per_center_results)
        
        if verbose:
            print(f"Calculated {len(per_center_df)} (center, k-mer) correlations")
        
        # Best k-mers per center
        best_kmers_per_center = []
        for center in common_centers:
            center_data = per_center_df[per_center_df['center'] == center].copy()
            center_data = center_data.sort_values('pearson_r', ascending=False)
            
            top_kmers = center_data.head(10)
            bottom_kmers = center_data.tail(10)
            
            best_kmers_per_center.append({
                'center': center,
                'n_sequences': center_data['n_sequences'].iloc[0],
                'median_score': center_data['median_score'].iloc[0],
                'best_kmer': top_kmers.iloc[0]['kmer'],
                'best_kmer_r': top_kmers.iloc[0]['pearson_r'],
                'worst_kmer': bottom_kmers.iloc[0]['kmer'],
                'worst_kmer_r': bottom_kmers.iloc[0]['pearson_r'],
                'top_kmers': ', '.join(top_kmers.head(5)['kmer'].tolist()),
            })
        
        best_per_center_df = pd.DataFrame(best_kmers_per_center).sort_values(
            'median_score', ascending=False
        )
        
        # ========================================================================
        # STEP 5: CREATE HIGH CONDITIONS (75th percentile)
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print(f"STEP 5: Creating HIGH conditions ({high_percentile}th percentile)")
            print("="*70)
        
        combinations = []
        
        for center in common_centers:
            mask_center = df_valid['center'] == center
            df_center = df_valid[mask_center].copy()
            fractions_center = trinuc_fractions[mask_center]
            
            center_kmers = per_center_df[per_center_df['center'] == center].copy()
            center_kmers = center_kmers.sort_values('pearson_r', key=abs, ascending=False)
            top_center_kmers = center_kmers.head(20)['kmer'].tolist()
            
            for kmer in top_center_kmers:
                fracs = fractions_center[kmer].values
                
                if fracs.var() < min_variance:
                    continue
                
                # Use 75th percentile
                high_threshold = np.percentile(fracs, high_percentile)
                mask_high = fracs >= high_threshold
                
                if mask_high.sum() < 3:
                    continue
                
                scores_high = df_center[self.target_column].values[mask_high]
                
                combinations.append({
                    'center': center,
                    'kmer': kmer,
                    'condition': f'{kmer}_high',
                    'n_sequences': len(scores_high),
                    'median_score': np.median(scores_high),
                    'mean_score': np.mean(scores_high),
                    'threshold_percentile': high_percentile,
                    'threshold_value': high_threshold,
                    'mean_fraction': np.mean(fracs[mask_high]),
                })
        
        combinations_df = pd.DataFrame(combinations).sort_values('median_score', ascending=False)
        
        if verbose:
            print(f"Created {len(combinations_df)} HIGH combinations")
        
        # ========================================================================
        # STEP 6: CENTER SUMMARY (UPGRADE-BASED) ✨ NEW!
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 6: Center summary (UPGRADE-based)")
            print("="*70)
        
        center_summary = []
        
        for center in common_centers:
            # Center alone (baseline)
            mask_center = df_valid['center'] == center
            center_alone_scores = df_valid[mask_center][self.target_column].values
            center_alone_median = np.median(center_alone_scores)
            
            # All high conditions for this center
            center_combos = combinations_df[combinations_df['center'] == center]
            
            if len(center_combos) == 0:
                continue
            
            # Best k-mer
            best_combo = center_combos.nlargest(1, 'median_score').iloc[0]
            
            # Worst k-mer
            worst_combo = center_combos.nsmallest(1, 'median_score').iloc[0]
            
            # Calculate UPGRADE (Best - Baseline) ← KEY METRIC!
            upgrade = best_combo['median_score'] - center_alone_median
            
            # Also keep difference for reference
            difference = best_combo['median_score'] - worst_combo['median_score']
            
            # Skip if upgrade too small
            if upgrade < min_upgrade:
                continue
            
            center_summary.append({
                'center': center,
                'n_sequences': len(center_alone_scores),
                'baseline_median': center_alone_median,
                'best_kmer': best_combo['kmer'],
                'best_median_score': best_combo['median_score'],
                'best_mean_fraction': best_combo['mean_fraction'],
                'best_threshold': best_combo['threshold_value'],
                'worst_kmer': worst_combo['kmer'],
                'worst_median_score': worst_combo['median_score'],
                'worst_mean_fraction': worst_combo['mean_fraction'],
                'worst_threshold': worst_combo['threshold_value'],
                'upgrade': upgrade,  # ← PRIMARY METRIC!
                'difference': difference,  # ← Secondary (for reference)
            })
        
        # Sort by UPGRADE (not difference!)
        center_summary_df = pd.DataFrame(center_summary).sort_values('upgrade', ascending=False)
        
        if verbose:
            print(f"\nFound {len(center_summary_df)} centers with significant UPGRADE")
            print(f"(out of {len(common_centers)} total)")
            print(f"\n🚀 Top 5 centers by UPGRADE (Best - Baseline):")
            print(center_summary_df.head()[['center', 'baseline_median', 'best_kmer', 
                                            'best_median_score', 'upgrade']])
        
        # ========================================================================
        # STEP 7: BEST COMBO PER CENTER
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 7: Best combo per center")
            print("="*70)
        
        best_combos_per_center = []
        
        for center in center_summary_df['center']:
            # Get baseline for this center
            mask_center = df_valid['center'] == center
            baseline = np.median(df_valid[mask_center][self.target_column].values)
            
            # Get best combo
            center_combos = combinations_df[combinations_df['center'] == center]
            best_combo = center_combos.nlargest(1, 'median_score').iloc[0].to_dict()
            
            # Add baseline and upgrade
            best_combo['baseline_median'] = baseline
            best_combo['upgrade'] = best_combo['median_score'] - baseline
            
            best_combos_per_center.append(best_combo)
        
        best_combos_df = pd.DataFrame(best_combos_per_center).sort_values('upgrade', ascending=False)
        
        if verbose:
            print(f"\n🚀 Top 10 centers with biggest UPGRADE:")
            print(best_combos_df.head(10)[['center', 'baseline_median', 'condition', 
                                        'median_score', 'upgrade']])
        
        # ========================================================================
        # STEP 8: K-MER ENRICHMENT
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 8: K-mer enrichment")
            print("="*70)
        
        n_top = min(20, len(best_combos_df) // 4)
        n_bottom = min(20, len(best_combos_df) // 4)
        
        top_combos_list = best_combos_df.head(n_top)
        bottom_combos_list = best_combos_df.tail(n_bottom)
        
        kmer_top_counts = top_combos_list['kmer'].value_counts().to_dict()
        kmer_bottom_counts = bottom_combos_list['kmer'].value_counts().to_dict()
        
        all_kmers_in_combos = set(list(kmer_top_counts.keys()) + list(kmer_bottom_counts.keys()))
        
        kmer_enrichment_summary = []
        for kmer in all_kmers_in_combos:
            top_count = kmer_top_counts.get(kmer, 0)
            bottom_count = kmer_bottom_counts.get(kmer, 0)
            
            kmer_enrichment_summary.append({
                'kmer': kmer,
                'top_enrichment': top_count,
                'bottom_enrichment': bottom_count,
                'net_enrichment': top_count - bottom_count,
            })
        
        kmer_enrichment_df = pd.DataFrame(kmer_enrichment_summary)
        top_enriched = kmer_enrichment_df.sort_values('net_enrichment', ascending=False)
        bottom_enriched = kmer_enrichment_df.sort_values('net_enrichment', ascending=True)
        
        if verbose:
            print(f"\nTop 5 k-mers (maximize for UPGRADE):")
            print(top_enriched.head()[['kmer', 'top_enrichment', 'bottom_enrichment', 'net_enrichment']])
        
        # ========================================================================
        # STEP 9: SAVE CSVs
        # ========================================================================
        if save:
            csv1 = os.path.join(output_path, "global_kmer_correlations.csv")
            csv2 = os.path.join(output_path, "per_center_kmer_correlations.csv")
            csv3 = os.path.join(output_path, "best_kmers_per_center.csv")
            csv4 = os.path.join(output_path, "all_high_combinations.csv")
            csv5 = os.path.join(output_path, "center_summary_by_upgrade.csv")
            csv6 = os.path.join(output_path, "kmer_enrichment.csv")
            csv7 = os.path.join(output_path, "best_combo_per_center.csv")
            
            global_corr_df.to_csv(csv1, index=False, float_format='%.6f')
            per_center_df.to_csv(csv2, index=False, float_format='%.6f')
            best_per_center_df.to_csv(csv3, index=False, float_format='%.6f')
            combinations_df.to_csv(csv4, index=False, float_format='%.6f')
            center_summary_df.to_csv(csv5, index=False, float_format='%.6f')
            kmer_enrichment_df.to_csv(csv6, index=False)
            best_combos_df.to_csv(csv7, index=False, float_format='%.6f')
            
            if verbose:
                print(f"\n✓ Saved 7 CSV files to {output_path}")
        
        # ========================================================================
        # STEP 10: VISUALIZATIONS
        # ========================================================================
        if verbose:
            print("\n" + "="*70)
            print("STEP 10: Creating visualizations")
            print("="*70)
        
        plot_paths = {}
        
        # Plot 1: Best combos by UPGRADE
        fig1 = self._plot_best_combos_by_upgrade(best_combos_df)
        if save:
            path1 = os.path.join(output_path, "best_combo_by_upgrade.png")
            fig1.savefig(path1, dpi=150, bbox_inches='tight')
            plot_paths['best_combos'] = path1
            if verbose:
                print(f"✓ Saved: {path1}")
            plt.close(fig1)
        
        # Plot 2: Center summary with UPGRADE
        fig2 = self._plot_center_summary_upgrade(center_summary_df)
        if save:
            path2 = os.path.join(output_path, "center_summary_upgrade.png")
            fig2.savefig(path2, dpi=150, bbox_inches='tight')
            plot_paths['center_summary'] = path2
            if verbose:
                print(f"✓ Saved: {path2}")
            plt.close(fig2)
        
        # Plot 3: K-mer enrichment
        fig3 = self._plot_kmer_enrichment(kmer_enrichment_df)
        if save:
            path3 = os.path.join(output_path, "kmer_enrichment.png")
            fig3.savefig(path3, dpi=150, bbox_inches='tight')
            plot_paths['kmer_enrichment'] = path3
            if verbose:
                print(f"✓ Saved: {path3}")
            plt.close(fig3)
        
        # Plot 4: Center + K-mer heatmap
        fig4 = self._plot_center_kmer_heatmap(best_combos_df, per_center_df, global_corr_df, transparent_bg=transparent_bg)
        if save:
            path4 = os.path.join(output_path, "center_kmer_heatmap.svg")
            fig4.savefig(path4, format='svg', transparent=transparent_bg, bbox_inches='tight')
            plot_paths['center_kmer_heatmap'] = path4
            if verbose:
                print(f"✓ Saved: {path4}")
            plt.close(fig4)
        
        if verbose:
            print("\n" + "="*70)
            print("✓ ANALYSIS COMPLETE")
            print("="*70)
        
        return {
            'global_correlations': global_corr_df,
            'per_center_correlations': per_center_df,
            'best_kmers_per_center': best_per_center_df,
            'all_high_combinations': combinations_df,
            'center_summary_by_upgrade': center_summary_df,
            'best_combo_per_center': best_combos_df,
            'kmer_enrichment': kmer_enrichment_df,
            'top_enriched_kmers': top_enriched,
            'bottom_enriched_kmers': bottom_enriched,
            'common_centers': common_centers,
            'plots': plot_paths,
        }


    # ============================================================================
    # PLOT FUNCTIONS
    # ============================================================================

    def _plot_best_combos_by_upgrade(self, df):
        """
        Plot best combo per center - sorted by UPGRADE (Best - Baseline)
        
        ✨ "Norah shenidleket" = centers that JUMP from baseline!
        """
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle('Best Combo Per Center - Sorted by UPGRADE (75th percentile)', 
                    fontsize=16, fontweight='bold')
        
        top20 = df.head(20)
        
        # Plot 1: UPGRADE bar chart 🚀
        ax1 = axes[0, 0]
        labels = [f"{row['center']}+{row['kmer']}" for _, row in top20.iterrows()]
        
        # Show baseline + upgrade visually
        ax1.barh(range(len(top20)), top20['baseline_median'],
                color='#95E1D3', alpha=0.7, edgecolor='black', label='Baseline')
        ax1.barh(range(len(top20)), top20['upgrade'],
                left=top20['baseline_median'],
                color='#4ECDC4', alpha=0.9, edgecolor='black', label='UPGRADE')
        
        ax1.set_yticks(range(len(top20)))
        ax1.set_yticklabels(labels, fontsize=9, fontweight='bold')
        ax1.set_xlabel('Score', fontsize=11, fontweight='bold')
        ax1.set_title('🚀 Top 20 by UPGRADE (Baseline → Best)', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=10, loc='lower right')
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.invert_yaxis()
        
        # Add upgrade values
        for i, (_, row) in enumerate(top20.iterrows()):
            upgrade = row['upgrade']
            final_score = row['median_score']
            ax1.text(final_score, i, f' +{upgrade:.3f}', va='center', fontsize=8, 
                    fontweight='bold', color='darkgreen')
        
        # Plot 2: UPGRADE magnitude only
        ax2 = axes[0, 1]
        colors_upgrade = ['#00D9A3' if u > 0.2 else '#4ECDC4' for u in top20['upgrade']]
        ax2.barh(range(len(top20)), top20['upgrade'],
                color=colors_upgrade, alpha=0.7, edgecolor='black')
        ax2.set_yticks(range(len(top20)))
        ax2.set_yticklabels([f"{row['center']}+{row['kmer']}" for _, row in top20.iterrows()], 
                            fontsize=9, fontweight='bold')
        ax2.set_xlabel('UPGRADE (Best - Baseline)', fontsize=11, fontweight='bold')
        ax2.set_title('🔥 UPGRADE Magnitude', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        ax2.invert_yaxis()
        
        for i, val in enumerate(top20['upgrade']):
            ax2.text(val, i, f' +{val:.3f}', va='center', fontsize=8, fontweight='bold')
        
        # Plot 3: Table with details
        ax3 = axes[1, 0]
        ax3.axis('off')
        
        table_data = []
        for _, row in top20.head(15).iterrows():
            table_data.append([
                row['center'],
                row['kmer'],
                f"{row['baseline_median']:.3f}",
                f"{row['median_score']:.3f}",
                f"+{row['upgrade']:.3f}",
                f"{row['mean_fraction']:.3f}",
                str(row['n_sequences'])
            ])
        
        table = ax3.table(
            cellText=table_data,
            colLabels=['Center', 'K-mer', 'Baseline', 'Best', 'UPGRADE', 'Frac', 'N'],
            cellLoc='center',
            loc='center',
            colWidths=[0.11, 0.11, 0.13, 0.13, 0.13, 0.12, 0.10]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 2)
        
        # Color-code UPGRADE column (index 4)
        for i in range(1, len(table_data) + 1):  # Skip header
            upgrade_val = float(table_data[i-1][4].replace('+', ''))
            if upgrade_val > 0.2:
                table[(i, 4)].set_facecolor('#00D9A3')
            elif upgrade_val > 0.1:
                table[(i, 4)].set_facecolor('#4ECDC4')
            else:
                table[(i, 4)].set_facecolor('#95E1D3')
        
        ax3.set_title('Top 15 Centers - Details', fontsize=12, fontweight='bold', pad=20)
        
        # Plot 4: Baseline vs Upgrade scatter
        ax4 = axes[1, 1]
        scatter = ax4.scatter(df['baseline_median'], df['upgrade'],
                            s=100, alpha=0.6, c=df['upgrade'], cmap='YlGn',
                            edgecolors='black', linewidth=1, vmin=0, vmax=df['upgrade'].max())
        ax4.set_xlabel('Baseline Score', fontsize=11, fontweight='bold')
        ax4.set_ylabel('UPGRADE (Best - Baseline)', fontsize=11, fontweight='bold')
        ax4.set_title('Baseline vs UPGRADE ("Norah shenidleket")', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax4, label='UPGRADE')
        
        # Annotate top 5 by upgrade
        for _, row in df.nlargest(5, 'upgrade').iterrows():
            ax4.annotate(f"{row['center']}+{row['kmer']}\n+{row['upgrade']:.3f}", 
                        (row['baseline_median'], row['upgrade']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=7, fontweight='bold', color='darkgreen',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
        
        plt.tight_layout()
        return fig


    def _plot_center_summary_upgrade(self, df):
        """
        Plot center summary focusing on UPGRADE metric
        
        Shows: Baseline → Best (upgrade) and Worst (for reference)
        """
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle('Centers Ranked by UPGRADE (Best - Baseline)', 
                    fontsize=16, fontweight='bold')
        
        df_sorted = df.sort_values('upgrade', ascending=False)
        top20 = df_sorted.head(20)
        
        # Plot 1: Baseline vs Best vs Worst (3 bars)
        ax1 = axes[0, 0]
        x = range(len(top20))
        width = 0.25
        
        ax1.barh([i - width for i in x], top20['baseline_median'], 
                height=width, color='#95E1D3', alpha=0.7, edgecolor='black', label='Baseline')
        ax1.barh(x, top20['best_median_score'], 
                height=width, color='#4ECDC4', alpha=0.9, edgecolor='black', label='Best k-mer')
        ax1.barh([i + width for i in x], top20['worst_median_score'], 
                height=width, color='#FF6B6B', alpha=0.7, edgecolor='black', label='Worst k-mer')
        
        ax1.set_yticks(x)
        ax1.set_yticklabels(top20['center'], fontsize=9, fontweight='bold')
        ax1.set_xlabel('Median Score', fontsize=11, fontweight='bold')
        ax1.set_title('Top 20 Centers by UPGRADE', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9, loc='lower right')
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.invert_yaxis()
        
        # Plot 2: UPGRADE magnitude (primary metric!)
        ax2 = axes[0, 1]
        colors = ['#00D9A3' if u > 0.2 else '#4ECDC4' for u in top20['upgrade']]
        ax2.barh(x, top20['upgrade'], color=colors, alpha=0.8, edgecolor='black')
        ax2.set_yticks(x)
        ax2.set_yticklabels(top20['center'], fontsize=9, fontweight='bold')
        ax2.set_xlabel('UPGRADE (Best - Baseline)', fontsize=11, fontweight='bold')
        ax2.set_title('🚀 UPGRADE Magnitude', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        ax2.invert_yaxis()
        
        for i, (_, row) in enumerate(top20.iterrows()):
            val = row['upgrade']
            ax2.text(val, i, f' +{val:.3f}', va='center', fontsize=8, fontweight='bold')
        
        # Plot 3: Detailed table
        ax3 = axes[1, 0]
        ax3.axis('off')
        
        table_data = []
        for _, row in top20.head(15).iterrows():
            table_data.append([
                row['center'],
                f"{row['baseline_median']:.3f}",
                row['best_kmer'],
                f"{row['best_median_score']:.3f}",
                f"+{row['upgrade']:.3f}",
                row['worst_kmer'],
                f"{row['worst_median_score']:.3f}",
                f"{row['difference']:.3f}",
            ])
        
        table = ax3.table(
            cellText=table_data,
            colLabels=['Center', 'Base', 'Best', 'Score', 'UPGRADE', 'Worst', 'Score', 'Range'],
            cellLoc='center',
            loc='center',
            colWidths=[0.11, 0.11, 0.11, 0.11, 0.13, 0.11, 0.11, 0.11]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 2)
        
        # Color-code UPGRADE column (index 4)
        for i in range(1, len(table_data) + 1):
            upgrade_val = float(table_data[i-1][4].replace('+', ''))
            if upgrade_val > 0.2:
                table[(i, 4)].set_facecolor('#00D9A3')
            elif upgrade_val > 0.1:
                table[(i, 4)].set_facecolor('#4ECDC4')
            else:
                table[(i, 4)].set_facecolor('#95E1D3')
        
        ax3.set_title('Top 15 Centers - Full Details', fontsize=12, fontweight='bold', pad=20)
        
        # Plot 4: Upgrade vs Difference scatter
        ax4 = axes[1, 1]
        scatter = ax4.scatter(df['upgrade'], df['difference'],
                            s=100, alpha=0.6, c=df['upgrade'], cmap='YlGn',
                            edgecolors='black', linewidth=1)
        ax4.set_xlabel('UPGRADE (Best - Baseline)', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Range (Best - Worst)', fontsize=11, fontweight='bold')
        ax4.set_title('UPGRADE vs Range\n(High UPGRADE + High Range = Very selective)', 
                    fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax4, label='UPGRADE')
        
        # Add diagonal reference line (upgrade = difference means worst = baseline)
        max_val = max(df['upgrade'].max(), df['difference'].max())
        ax4.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1, 
                label='Upgrade = Range\n(Worst = Baseline)')
        ax4.legend(fontsize=8)
        
        # Annotate extremes
        # Top by upgrade
        for _, row in df.nlargest(3, 'upgrade').iterrows():
            ax4.annotate(row['center'], 
                        (row['upgrade'], row['difference']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, fontweight='bold', color='darkgreen')
        
        plt.tight_layout()
        return fig

    # ============================================================================
    # PLOT FUNCTION 3: K-MER ENRICHMENT
    # ============================================================================

    def _plot_kmer_enrichment(self, df):
        """Plot k-mer enrichment"""
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        fig.suptitle('K-mer Enrichment (75th percentile, Best combo per center)', 
                    fontsize=16, fontweight='bold')
        
        top_enriched = df.sort_values('net_enrichment', ascending=False).head(15)
        bottom_enriched = df.sort_values('net_enrichment', ascending=True).head(15)
        
        # Plot 1: Top enriched
        ax1 = axes[0]
        colors = ['#4ECDC4' if n > 0 else '#FF6B6B' for n in top_enriched['net_enrichment']]
        ax1.barh(range(len(top_enriched)), top_enriched['net_enrichment'],
                color=colors, alpha=0.7, edgecolor='black')
        ax1.set_yticks(range(len(top_enriched)))
        ax1.set_yticklabels(top_enriched['kmer'], fontsize=10, fontweight='bold')
        ax1.set_xlabel('Net Enrichment (Top - Bottom)', fontsize=11, fontweight='bold')
        ax1.set_title('Top 15 K-mers (Prefer HIGH amounts)', fontsize=12, fontweight='bold')
        ax1.axvline(0, color='black', linestyle='--', linewidth=1)
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.invert_yaxis()
        
        for i, (_, row) in enumerate(top_enriched.iterrows()):
            val = row['net_enrichment']
            ax1.text(val, i, f'  {int(val):+d}', va='center', fontsize=9, fontweight='bold')
        
        # Plot 2: Bottom enriched
        ax2 = axes[1]
        colors = ['#4ECDC4' if n > 0 else '#FF6B6B' for n in bottom_enriched['net_enrichment']]
        ax2.barh(range(len(bottom_enriched)), bottom_enriched['net_enrichment'],
                color=colors, alpha=0.7, edgecolor='black')
        ax2.set_yticks(range(len(bottom_enriched)))
        ax2.set_yticklabels(bottom_enriched['kmer'], fontsize=10, fontweight='bold')
        ax2.set_xlabel('Net Enrichment (Top - Bottom)', fontsize=11, fontweight='bold')
        ax2.set_title('Bottom 15 K-mers (Avoid HIGH amounts)', fontsize=12, fontweight='bold')
        ax2.axvline(0, color='black', linestyle='--', linewidth=1)
        ax2.grid(True, alpha=0.3, axis='x')
        ax2.invert_yaxis()
        
        for i, (_, row) in enumerate(bottom_enriched.iterrows()):
            val = row['net_enrichment']
            ax2.text(val, i, f'  {int(val):+d}', va='center', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        return fig


    def _plot_center_kmer_heatmap(self, best_combos_df, per_center_df, global_corr_df, transparent_bg=False):
        """
        Create a heatmap showing correlations between centers and k-mers.
        
        Shows:
        - Top 10 centers by median score
        - Top 5 k-mers by correlation + Bottom 5 k-mers by correlation
        - Correlation values in range [-1, 1]
        
        Parameters:
        -----------
        best_combos_df : DataFrame
            Best combo per center
        per_center_df : DataFrame
            Per-center k-mer correlations
        global_corr_df : DataFrame
            Global k-mer correlations
        transparent_bg : bool
            If True, saves with transparent background
        """
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Get top 10 centers by median score
        top_centers = best_combos_df.nlargest(10, 'median_score')['center'].tolist()
        
        # Get top 5 and bottom 5 k-mers by global correlation
        top_5_kmers = global_corr_df.nlargest(5, 'global_pearson_r')['kmer'].tolist()
        bottom_5_kmers = global_corr_df.nsmallest(5, 'global_pearson_r')['kmer'].tolist()
        selected_kmers = top_5_kmers + bottom_5_kmers
        
        # Create matrix: rows=centers, cols=kmers, values=correlation
        matrix = np.zeros((len(top_centers), len(selected_kmers)))
        
        for i, center in enumerate(top_centers):
            for j, kmer in enumerate(selected_kmers):
                # Find correlation for this center+kmer combination
                match = per_center_df[
                    (per_center_df['center'] == center) & 
                    (per_center_df['kmer'] == kmer)
                ]
                if not match.empty:
                    matrix[i, j] = match.iloc[0]['pearson_r']
                else:
                    matrix[i, j] = 0  # No correlation data
        
        # Create heatmap with correlation colormap (blue-white-red)
        im = ax.imshow(matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        
        # Set ticks with larger font
        ax.set_xticks(range(len(selected_kmers)))
        ax.set_yticks(range(len(top_centers)))
        ax.set_xticklabels(selected_kmers, fontsize=14, fontweight='bold', rotation=45, ha='right')
        ax.set_yticklabels(top_centers, fontsize=14, fontweight='bold')
        ax.grid(False)  # No grid
        
        # Labels
        ax.set_xlabel('K-mer', fontsize=15, fontweight='bold')
        ax.set_ylabel('Center (Trinucleotide)', fontsize=15, fontweight='bold')
        ax.set_title('Center + K-mer Correlations\n(Top 10 Centers by Median Score | Top 5 + Bottom 5 K-mers by Correlation)', 
                    fontsize=16, fontweight='bold', pad=20)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Pearson Correlation', fontsize=13, fontweight='bold')
        cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
        
        # Add text annotations for all values
        for i in range(len(top_centers)):
            for j in range(len(selected_kmers)):
                val = matrix[i, j]
                # Choose text color based on background
                if abs(val) > 0.5:
                    text_color = 'white'
                else:
                    text_color = 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       fontsize=9, fontweight='bold', color=text_color)
        
        plt.tight_layout()
        return fig


    
    def analyze_trimers_in_fixed_windows(
        self,
        df: pd.DataFrame,
        seq_length=30,
        window_size=3,
        top_n: int = 5,
        n_permutations: int = 2000,
        random_state: int = 42,
        output_dir: str = ".",
        file_prefix: str = "trimer_windows",
        save_csv: bool = True,
        save_plot: bool = True,
        show_plot: bool = False
    ):
        """
        Compute (1) top-N trinucleotides per fixed window by median signal,
        (2) a permutation test per window (max median as statistic),
        and (3) save CSV + a plot from inside this method.

        Assumes the hosting class provides:
        - self.sequence_column (str): column name of sequences
        - self.target_column (str): column name of numeric signal

        Parameters
        ----------
        df : pandas.DataFrame
            Must contain self.sequence_column and self.target_column.
        seq_length : int
            Expected sequence length (e.g., 30).
        window_size : int
            Window size (e.g., 3).
        top_n : int
            Number of top trinucleotides to return per window.
        n_permutations : int
            Number of permutations per window.
        random_state : int
            Seed for reproducibility.
        output_dir : str
            Directory to save outputs.
        file_prefix : str
            Prefix for output filenames.
        save_csv : bool
            Whether to save CSV files.
        save_plot : bool
            Whether to save a PNG plot.
        show_plot : bool
            Whether to display the plot (useful in notebooks).

        Returns
        -------
        top_df : pandas.DataFrame
            Top-N trinucleotides per window. Columns:
            - window (int)
            - start (int)
            - end (int)
            - trinucleotide (str)
            - median_value (float)
            - count (int)

        stats_df : pandas.DataFrame
            Per-window stats INCLUDING the winning trimer identity. Columns:
            - window (int)
            - start (int)
            - end (int)
            - best_trinucleotide (str)
            - best_median_value (float)
            - best_count (int)
            - observed_max_median (float)
            - p_value (float)
            - p_adj_bh (float)

        outputs : dict
            Filepaths for saved artifacts (may be None if disabled):
            - top_csv
            - stats_csv
            - plot_png
        """

        # ---------------------- helpers (kept inside one method) ----------------------
        def bh_fdr(pvals: np.ndarray) -> np.ndarray:
            """Benjamini–Hochberg FDR adjustment (no external deps)."""
            pvals = np.asarray(pvals, dtype=float)
            n = pvals.size
            order = np.argsort(pvals)
            ranked = pvals[order]
            adj = ranked * n / (np.arange(1, n + 1))
            adj = np.minimum.accumulate(adj[::-1])[::-1]
            adj = np.clip(adj, 0.0, 1.0)
            out = np.empty_like(adj)
            out[order] = adj
            return out

        def sig_stars(p_adj: float) -> str:
            """Simple significance stars for quick visualization."""
            if p_adj <= 0.001:
                return "***"
            if p_adj <= 0.01:
                return "**"
            if p_adj <= 0.05:
                return "*"
            return ""

        # ---------------------- checks ----------------------
        if seq_length % window_size != 0:
            raise ValueError("seq_length must be divisible by window_size.")

        n_windows = seq_length // window_size

        # Validate sequence lengths (remove for speed if you trust your data)
        bad_len = df[self.sequence_column].str.len().ne(seq_length)
        if bad_len.any():
            idx = bad_len[bad_len].index[:5].tolist()
            raise ValueError(f"Found sequences not length {seq_length}. Example indices: {idx}")

        # Ensure output directory exists (if saving)
        if (save_csv or save_plot) and output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # ---------------------- vectorized extraction: wide -> long ----------------------
        tri_wide = pd.DataFrame(
            {
                w: df[self.sequence_column].str.slice(w * window_size, (w + 1) * window_size)
                for w in range(n_windows)
            },
            index=df.index
        )

        long_df = (
            tri_wide
            .join(df[self.target_column])
            .melt(
                id_vars=self.target_column,
                var_name="window",
                value_name="trinucleotide"
            )
        )

        # ---------------------- top-N by median per window ----------------------
        med = (
            long_df.groupby(["window", "trinucleotide"], as_index=False)[self.target_column]
                .agg(median_value="median", count="size")
        )

        top_df = (
            med.sort_values(["window", "median_value"], ascending=[True, False])
            .groupby("window", as_index=False)
            .head(top_n)
            .reset_index(drop=True)
        )

        # Add window coordinates
        top_df["start"] = top_df["window"].astype(int) * window_size
        top_df["end"] = top_df["start"] + window_size
        top_df = top_df[["window", "start", "end", "trinucleotide", "median_value", "count"]]

        # Winner per window (Top-1) for attaching to stats_df
        winner_df = (
            med.sort_values(["window", "median_value"], ascending=[True, False])
            .groupby("window", as_index=False)
            .head(1)
            .rename(columns={
                "trinucleotide": "best_trinucleotide",
                "median_value": "best_median_value",
                "count": "best_count"
            })[["window", "best_trinucleotide", "best_median_value", "best_count"]]
        )

        # ---------------------- permutation test per window ----------------------
        rng = np.random.default_rng(random_state)
        y = df[self.target_column].to_numpy()

        stats_rows = []
        for w in range(n_windows):
            tri = tri_wide[w].to_numpy()
            tmp = pd.DataFrame({"tri": tri, "y": y})

            # Observed statistic: max median across trinucleotides in this window
            observed = tmp.groupby("tri")["y"].median().max()

            # Permutation distribution under null
            perm_stats = np.empty(n_permutations, dtype=float)
            for b in range(n_permutations):
                shuffled_y = rng.permutation(y)
                perm_stats[b] = (
                    tmp.assign(y=shuffled_y)
                    .groupby("tri")["y"]
                    .median()
                    .max()
                )

            # One-sided p-value
            p_value = float(np.mean(perm_stats >= observed))

            stats_rows.append({
                "window": int(w),
                "observed_max_median": float(observed),
                "p_value": p_value
            })

        stats_df = pd.DataFrame(stats_rows)
        stats_df["p_adj_bh"] = bh_fdr(stats_df["p_value"].to_numpy())
        stats_df["start"] = stats_df["window"] * window_size
        stats_df["end"] = stats_df["start"] + window_size

        # Attach the identity of the winning trinucleotide per window
        stats_df = stats_df.merge(winner_df, on="window", how="left")

        stats_df = stats_df[
            ["window", "start", "end",
            "best_trinucleotide", "best_median_value", "best_count",
            "observed_max_median", "p_value", "p_adj_bh"]
        ]

        # ---------------------- save CSVs ----------------------
        outputs = {"top_csv": None, "stats_csv": None, "plot_png": None}

        if save_csv:
            top_csv_path = os.path.join(output_dir, f"{file_prefix}_top{top_n}.csv")
            stats_csv_path = os.path.join(output_dir, f"{file_prefix}_stats.csv")
            top_df.to_csv(top_csv_path, index=False)
            stats_df.to_csv(stats_csv_path, index=False)
            outputs["top_csv"] = top_csv_path
            outputs["stats_csv"] = stats_csv_path

        # ---------------------- plot ----------------------
        if save_plot or show_plot:
            # Build x-axis labels like "0:3", "3:6", ...
            x = stats_df["window"].to_numpy()
            x_labels = [f"{s}:{e}" for s, e in zip(stats_df["start"], stats_df["end"])]

            y1 = stats_df["observed_max_median"].to_numpy()
            y2 = -np.log10(np.clip(stats_df["p_adj_bh"].to_numpy(), 1e-300, 1.0))

            fig, ax1 = plt.subplots(figsize=(10, 4))

            ax1.plot(x, y1, marker="o")
            ax1.set_xlabel("Window (start:end)")
            ax1.set_ylabel("Observed max median")

            ax1.set_xticks(x)
            ax1.set_xticklabels(x_labels, rotation=45, ha="right")

            ax2 = ax1.twinx()
            ax2.plot(x, y2, marker="s")
            ax2.set_ylabel("-log10(BH-adjusted p)")

            # Annotate each window with the best trinucleotide (and significance stars)
            for wx, val, tri, p_adj in zip(
                x,
                y1,
                stats_df["best_trinucleotide"].astype(str).to_numpy(),
                stats_df["p_adj_bh"].to_numpy()
            ):
                stars = sig_stars(float(p_adj))
                label = f"{tri}{stars}"
                ax1.annotate(label, (wx, val), textcoords="offset points", xytext=(0, 10), ha="center")

            fig.tight_layout()

            if save_plot:
                plot_path = os.path.join(output_dir, f"{file_prefix}_plot.png")
                fig.savefig(plot_path, dpi=200)
                outputs["plot_png"] = plot_path

            if show_plot:
                plt.show()
            else:
                plt.close(fig)


        return top_df, stats_df, outputs








    def analyze_new_biochemical_features(
        self,
        output_path=None,
        save=True,
        verbose=True
    ):
        """
        Analyze ONLY the NEW biochemical features added in upgrades.
        
        Focuses on:
        - Purine/Pyrimidine (3 features)
        - Strong/Weak bonding (3 features)
        - Molecular properties (3 features)
        - Melting temperature (1 feature)
        - Stacking energy (2 features)
        - Flexibility (4 features)
        - Structural features (6 features)
        
        Excludes: trinucs, dinucs, centers (already analyzed)
        
        Returns:
        --------
        dict with:
            - correlations: DataFrame with Pearson & Spearman correlations
            - distributions: dict of distribution stats
            - plots: paths to saved plots
        """
        if verbose:
            print("="*80)
            print("NEW BIOCHEMICAL FEATURES - EDA")
            print("="*80)
        
        # Set output path
        if output_path is None:
            base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
            output_path = os.path.join(base, "eda", "new_biochemical_features")
        
        os.makedirs(output_path, exist_ok=True)
        
        # Ensure we have the data
        if self.data is None:
            print("ERROR: Data not loaded")
            return None
        
        score_column = self.config.get("score_column", "score")
        scores = self.data[score_column]
        
        # ========================================================================
        # STEP 1: IDENTIFY NEW BIOCHEMICAL FEATURES
        # ========================================================================
        if verbose:
            print("\n" + "="*80)
            print("STEP 1: Identifying NEW biochemical features")
            print("="*80)
        
        # Define feature groups
        biochem_feature_groups = {
            'Purine/Pyrimidine': [
                'purine_frac', 'pyrimidine_frac', 'purine_pyrimidine_ratio'
            ],
            'Strong/Weak Bonding': [
                'strong_frac', 'weak_frac', 'strong_weak_ratio'
            ],
            'Molecular Properties': [
                'molecular_weight', 'avg_mw_per_base', 'total_h_bonds', 
                'avg_h_bonds_per_base'
            ],
            'Melting Temperature': [
                'tm_wallace'
            ],
            'Stacking Energy': [
                'total_stacking_energy', 'avg_stacking_energy'
            ],
            'Flexibility': [
                'mean_flexibility', 'std_flexibility', 
                'max_flexibility', 'min_flexibility'
            ],
            'Structural': [
                'AA_count', 'TT_count', 'GG_count', 'CC_count', 
                'CG_count', 'palindrome_score'
            ]
        }
        
        # Flatten to get all feature names
        all_biochem_features = []
        for group_features in biochem_feature_groups.values():
            all_biochem_features.extend(group_features)
        
        # Check which features exist in data
        existing_features = [f for f in all_biochem_features if f in self.data.columns]
        missing_features = [f for f in all_biochem_features if f not in self.data.columns]
        
        if verbose:
            print(f"\nFound {len(existing_features)} biochemical features:")
            for group, features in biochem_feature_groups.items():
                group_existing = [f for f in features if f in existing_features]
                if group_existing:
                    print(f"  {group}: {len(group_existing)} features")
                    print(f"    {group_existing}")
        
        if missing_features:
            print(f"\n⚠ Warning: {len(missing_features)} features not found:")
            print(f"  {missing_features}")
        
        if not existing_features:
            print("ERROR: No biochemical features found!")
            return None
        
        # Extract feature data
        biochem_data = self.data[existing_features].copy()
        
        # ========================================================================
        # STEP 2: CORRELATION ANALYSIS
        # ========================================================================
        if verbose:
            print("\n" + "="*80)
            print("STEP 2: Correlation with target")
            print("="*80)
        
        correlations = []
        
        for feature in existing_features:
            feature_values = biochem_data[feature].values
            
            # Skip if no variance
            if feature_values.var() < 1e-10:
                continue
            
            # Pearson correlation
            pearson_r, pearson_p = pearsonr(feature_values, scores)
            
            # Spearman correlation
            spearman_r, spearman_p = spearmanr(feature_values, scores)
            
            correlations.append({
                'feature': feature,
                'pearson_r': pearson_r,
                'pearson_p': pearson_p,
                'spearman_r': spearman_r,
                'spearman_p': spearman_p,
                'abs_pearson': abs(pearson_r),
                'abs_spearman': abs(spearman_r),
            })
        
        corr_df = pd.DataFrame(correlations).sort_values('abs_pearson', ascending=False)
        
        if verbose:
            print(f"\nTop 10 correlations (Pearson):")
            print(corr_df.head(10)[['feature', 'pearson_r', 'pearson_p']])
        
        if save:
            corr_df.to_csv(os.path.join(output_path, "biochemical_correlations.csv"), index=False)
        
        # ========================================================================
        # STEP 3: DISTRIBUTION STATISTICS
        # ========================================================================
        if verbose:
            print("\n" + "="*80)
            print("STEP 3: Distribution statistics")
            print("="*80)
        
        distribution_stats = []
        
        for feature in existing_features:
            values = biochem_data[feature].values
            
            distribution_stats.append({
                'feature': feature,
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'q25': np.percentile(values, 25),
                'median': np.median(values),
                'q75': np.percentile(values, 75),
                'max': np.max(values),
                'range': np.max(values) - np.min(values),
                'cv': np.std(values) / (np.mean(values) + 1e-10),  # Coefficient of variation
            })
        
        dist_df = pd.DataFrame(distribution_stats)
        
        if verbose:
            print(f"\nDistribution stats:")
            print(dist_df[['feature', 'mean', 'std', 'median']].to_string(index=False))
        
        if save:
            dist_df.to_csv(os.path.join(output_path, "biochemical_distributions.csv"), index=False)
        
        # ========================================================================
        # STEP 4: VISUALIZATIONS
        # ========================================================================
        if verbose:
            print("\n" + "="*80)
            print("STEP 4: Creating visualizations")
            print("="*80)
        
        plot_paths = {}
        
        # Plot 1: Correlation heatmap by group
        fig, axes = plt.subplots(4, 2, figsize=(16, 20))
        axes = axes.ravel()
        
        plot_idx = 0
        for group_name, group_features in biochem_feature_groups.items():
            group_existing = [f for f in group_features if f in existing_features]
            
            if not group_existing or plot_idx >= 8:
                continue
            
            ax = axes[plot_idx]
            
            # Get correlations for this group
            group_corr = corr_df[corr_df['feature'].isin(group_existing)].copy()
            group_corr = group_corr.sort_values('pearson_r', ascending=False)
            
            # Bar plot
            colors = ['green' if r > 0 else 'red' for r in group_corr['pearson_r']]
            bars = ax.barh(range(len(group_corr)), group_corr['pearson_r'], 
                        color=colors, alpha=0.7, edgecolor='black')
            
            ax.set_yticks(range(len(group_corr)))
            ax.set_yticklabels(group_corr['feature'], fontsize=9)
            ax.set_xlabel('Pearson Correlation with Score', fontsize=10, fontweight='bold')
            ax.set_title(f'{group_name} Features\nCorrelation with Target', 
                        fontsize=11, fontweight='bold')
            ax.axvline(0, color='black', linestyle='-', linewidth=1)
            ax.grid(axis='x', alpha=0.3)
            ax.invert_yaxis()
            
            # Add values
            for i, (_, row) in enumerate(group_corr.iterrows()):
                val = row['pearson_r']
                ax.text(val, i, f' {val:.3f}', va='center', fontsize=8, fontweight='bold')
            
            plot_idx += 1
        
        # Hide unused subplots
        for idx in range(plot_idx, 8):
            axes[idx].axis('off')
        
        plt.tight_layout()
        path1 = os.path.join(output_path, "biochemical_correlations_by_group.png")
        plt.savefig(path1, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths['correlations_by_group'] = path1
        
        if verbose:
            print(f"✓ Saved: {path1}")
        
        # Plot 2: Distribution plots (histograms + scatter with target)
        n_features = len(existing_features)
        n_cols = 4
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5*n_rows))
        axes = axes.ravel()
        
        for idx, feature in enumerate(existing_features):
            ax = axes[idx]
            
            # Scatter plot: feature vs score
            scatter = ax.scatter(biochem_data[feature], scores, 
                            alpha=0.5, s=20, c=scores, cmap='viridis')
            
            # Regression line
            z = np.polyfit(biochem_data[feature], scores, 1)
            p = np.poly1d(z)
            ax.plot(biochem_data[feature], p(biochem_data[feature]), 
                "r--", linewidth=2, alpha=0.8)
            
            # Get correlation
            corr_row = corr_df[corr_df['feature'] == feature].iloc[0]
            r = corr_row['pearson_r']
            p_val = corr_row['pearson_p']
            
            ax.set_xlabel(feature, fontsize=9, fontweight='bold')
            ax.set_ylabel('Score', fontsize=9, fontweight='bold')
            ax.set_title(f'{feature}\nr={r:.3f}, p={p_val:.2e}', 
                        fontsize=10, fontweight='bold')
            ax.grid(alpha=0.3)
            
            plt.colorbar(scatter, ax=ax, label='Score')
        
        # Hide unused subplots
        for idx in range(len(existing_features), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        path2 = os.path.join(output_path, "biochemical_scatter_plots.png")
        plt.savefig(path2, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths['scatter_plots'] = path2
        
        if verbose:
            print(f"✓ Saved: {path2}")
        
        # Plot 3: Top 15 features comparison
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        top_15 = corr_df.head(15)
        
        # 3a: Absolute correlation
        ax = axes[0, 0]
        ax.barh(range(len(top_15)), top_15['abs_pearson'], alpha=0.7, color='skyblue', edgecolor='black')
        ax.set_yticks(range(len(top_15)))
        ax.set_yticklabels(top_15['feature'], fontsize=9)
        ax.set_xlabel('|Pearson r|', fontsize=10, fontweight='bold')
        ax.set_title('Top 15 Features by Absolute Correlation', fontsize=11, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        
        # 3b: Signed correlation
        ax = axes[0, 1]
        colors = ['green' if r > 0 else 'red' for r in top_15['pearson_r']]
        ax.barh(range(len(top_15)), top_15['pearson_r'], color=colors, alpha=0.7, edgecolor='black')
        ax.set_yticks(range(len(top_15)))
        ax.set_yticklabels(top_15['feature'], fontsize=9)
        ax.set_xlabel('Pearson r', fontsize=10, fontweight='bold')
        ax.set_title('Top 15 Features (Signed Correlation)', fontsize=11, fontweight='bold')
        ax.axvline(0, color='black', linestyle='-', linewidth=1)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        
        # 3c: P-values
        ax = axes[1, 0]
        ax.barh(range(len(top_15)), -np.log10(top_15['pearson_p']), alpha=0.7, color='orange', edgecolor='black')
        ax.set_yticks(range(len(top_15)))
        ax.set_yticklabels(top_15['feature'], fontsize=9)
        ax.set_xlabel('-log10(p-value)', fontsize=10, fontweight='bold')
        ax.set_title('Statistical Significance', fontsize=11, fontweight='bold')
        ax.axvline(-np.log10(0.05), color='red', linestyle='--', label='p=0.05')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        ax.legend()
        
        # 3d: Pearson vs Spearman
        ax = axes[1, 1]
        ax.scatter(corr_df['pearson_r'], corr_df['spearman_r'], alpha=0.6, s=50)
        ax.plot([-1, 1], [-1, 1], 'r--', linewidth=2, label='Perfect agreement')
        ax.set_xlabel('Pearson r', fontsize=10, fontweight='bold')
        ax.set_ylabel('Spearman r', fontsize=10, fontweight='bold')
        ax.set_title('Pearson vs Spearman Correlation', fontsize=11, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend()
        
        # Annotate top features
        for _, row in top_15.head(5).iterrows():
            ax.annotate(row['feature'], 
                    (row['pearson_r'], row['spearman_r']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=7, alpha=0.7)
        
        plt.tight_layout()
        path3 = os.path.join(output_path, "biochemical_top15_analysis.png")
        plt.savefig(path3, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths['top15_analysis'] = path3
        
        if verbose:
            print(f"✓ Saved: {path3}")
        
        # ========================================================================
        # SUMMARY
        # ========================================================================
        if verbose:
            print("\n" + "="*80)
            print("✓ ANALYSIS COMPLETE")
            print("="*80)
            print(f"\nAnalyzed {len(existing_features)} NEW biochemical features")
            print(f"\nTop 5 positive correlations:")
            print(corr_df[corr_df['pearson_r'] > 0].head()[['feature', 'pearson_r']])
            print(f"\nTop 5 negative correlations:")
            print(corr_df[corr_df['pearson_r'] < 0].head()[['feature', 'pearson_r']])
            print(f"\nResults saved to: {output_path}")
        
        return {
            'correlations': corr_df,
            'distributions': dist_df,
            'biochem_data': biochem_data,
            'plots': plot_paths,
        }




















































































