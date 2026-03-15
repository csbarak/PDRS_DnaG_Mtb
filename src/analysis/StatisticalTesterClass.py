import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, ttest_ind, f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from cliffs_delta import cliffs_delta

class StatisticalTester:
    """Class for performing statistical hypothesis tests on DNA sequence data."""
    
    def __init__(self, verbose=True):
        """
        Initialize the statistical tester.
        
        Parameters:
        -----------
        verbose : bool, default=True
            Whether to print detailed results
        """
        self.verbose = verbose
        self.test_results = {}
        
    def enrich_features_by_score(self, df, features, score_column='score', 
                                thresholds=None, alternative='greater'):
        """
        Test for enriched features in high-scoring sequences.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing features and score
        features : list
            List of feature column names to test
        score_column : str
            Name of the score column
        thresholds : list, optional
            List of score thresholds to test (default: [0.05, 0.1, ..., 0.5])
        alternative : str
            Alternative hypothesis direction ('greater', 'less', or 'two-sided')
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with test results
        """
        if thresholds is None:
            thresholds = np.round(np.arange(0.05, 0.55, 0.05), 2)
            
        results = []
        
        for threshold in thresholds:
            if self.verbose:
                print(f"Testing at threshold {threshold}...")
                
            for feature in features:
                # Define groups
                high_score_group = df[df[score_column] >= threshold][feature]
                all_data_group = df[feature]
                
                # Calculate statistics
                mean_high = high_score_group.mean()
                mean_all = all_data_group.mean()
                std_high = high_score_group.std()
                std_all = all_data_group.std()
                
                # Perform Mann-Whitney U test
                u_stat, p_value = mannwhitneyu(high_score_group, all_data_group, 
                                              alternative=alternative)
                
                # Calculate effect size using Cliff's delta
                d_stat, _ = cliffs_delta(high_score_group, all_data_group)
                
                # Determine significance
                significance = "✅" if p_value < 0.05 else "❌"
                
                # Store results
                results.append({
                    'Feature': feature,
                    'Threshold': threshold,
                    'mean_high': mean_high,
                    'mean_all': mean_all,
                    'std_high': std_high,
                    'std_all': std_all,
                    'U-Statistic': u_stat,
                    'P-Value': p_value,
                    'Effect_Size': d_stat,
                    'Significance': significance
                })
        
        # Convert results to DataFrame
        results_df = pd.DataFrame(results)
        self.test_results['enrichment'] = results_df
        
        return results_df
    
    def plot_enrichment_heatmap(self, results_df=None, vmax=0.05):
        """
        Plot heatmap of p-values for feature enrichment.
        
        Parameters:
        -----------
        results_df : pandas.DataFrame, optional
            Results from enrich_features_by_score (if None, uses stored results)
        vmax : float, default=0.05
            Maximum value for color scale
        """
        if results_df is None:
            if 'enrichment' not in self.test_results:
                raise ValueError("No enrichment test results available")
            results_df = self.test_results['enrichment']
        
        # Create pivot table for heatmap
        heatmap_data = results_df.pivot_table(
            index='Feature', 
            columns='Threshold', 
            values='P-Value', 
            aggfunc='first'
        )
        
        # Create heatmap
        plt.figure(figsize=(12, max(8, 0.3 * len(heatmap_data))))
        
        # Use custom colormap for p-values
        cmap = sns.color_palette("flare", as_cmap=True)
        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt=".2e",
            cmap=cmap,
            cbar_kws={'label': 'P-Value'},
            vmin=0,
            vmax=vmax
        )
        
        plt.title('P-Value Heatmap for Different Thresholds')
        plt.xlabel('Score Threshold')
        plt.ylabel('Feature')
        plt.tight_layout()
        plt.show()
    
    def plot_mean_comparison(self, results_df=None, threshold=0.3):
        """
        Plot bar chart comparing means for high score vs all data.
        
        Parameters:
        -----------
        results_df : pandas.DataFrame, optional
            Results from enrich_features_by_score (if None, uses stored results)
        threshold : float, default=0.3
            Threshold to filter results by
        """
        if results_df is None:
            if 'enrichment' not in self.test_results:
                raise ValueError("No enrichment test results available")
            results_df = self.test_results['enrichment']
        
        # Filter by threshold
        df_threshold = results_df[results_df['Threshold'] == threshold]
        
        plt.figure(figsize=(16, 6))
        bar_width = 0.4
        index = np.arange(len(df_threshold)) * 2
        
        # Create bar plot
        bars1 = plt.bar(index, df_threshold['mean_high'], bar_width, 
                       label='Mean High', color='b')
        bars2 = plt.bar(index + bar_width, df_threshold['mean_all'], bar_width,
                       label='Mean All', color='g')
        
        # Add p-values above each bar
        y_offset = 0.1
        for i, (_, row) in enumerate(df_threshold.iterrows()):
            plt.text(index[i], row['mean_high'] + y_offset, f'{row["P-Value"]:.2e}', 
                     ha='center', va='bottom', fontsize=10, color='black', rotation=45)
            plt.text(index[i] + bar_width, row['mean_all'] + y_offset, f'{row["P-Value"]:.2e}', 
                     ha='center', va='bottom', fontsize=10, color='black', rotation=45)
        
        plt.xlabel('Feature')
        plt.ylabel('Mean Value')
        plt.title(f'Mean Comparison for Threshold {threshold}')
        plt.xticks(index + bar_width / 2, df_threshold['Feature'], rotation=45, ha='right')
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    def analyze_motif_trends(self, df, score_column='score', thresholds=None, filter_regex='_Count'):
        """
        Analyze how motif counts change across score thresholds.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing motif count columns and scores
        score_column : str, default='score'
            Name of the score column
        thresholds : list, optional
            List of score thresholds to test
        filter_regex : str, default='_Count'
            Regex pattern to filter feature columns
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with trend analysis results
        """
        if thresholds is None:
            thresholds = np.round(np.linspace(0, 0.95, 20), 2)
        
        # Get motif count columns
        motif_columns = df.filter(regex=filter_regex).columns
        
        # Store means at each threshold
        means_by_threshold = []
        
        for threshold in thresholds:
            # Get means for sequences above threshold
            high_group_means = df[df[score_column] >= threshold][motif_columns].mean()
            means_by_threshold.append(high_group_means)
        
        # Create DataFrame with means at each threshold
        trend_df = pd.DataFrame(means_by_threshold, index=thresholds)
        
        return trend_df
    
    def plot_motif_trends(self, trend_df, top_n=5):
        """
        Plot how motif counts change across score thresholds.
        
        Parameters:
        -----------
        trend_df : pandas.DataFrame
            DataFrame from analyze_motif_trends
        top_n : int, default=5
            Number of top increasing and decreasing motifs to display
        """
        # Calculate slope for each motif
        slopes = {}
        for column in trend_df.columns:
            # Simple linear regression to get slope
            x = np.arange(len(trend_df))
            y = trend_df[column].values
            slope = np.polyfit(x, y, 1)[0]
            slopes[column] = slope
        
        # Find top increasing and decreasing motifs
        sorted_slopes = sorted(slopes.items(), key=lambda x: x[1])
        top_decreasing = [k for k, v in sorted_slopes[:top_n]]
        top_increasing = [k for k, v in sorted_slopes[-top_n:]]
        
        # Plot top increasing motifs
        plt.figure(figsize=(10, 6))
        for motif in top_increasing:
            plt.plot(trend_df.index, trend_df[motif], marker='o', label=motif)
        
        plt.title(f'Top {top_n} Increasing Motifs Across Score Thresholds')
        plt.xlabel('Score Threshold')
        plt.ylabel('Mean Count')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Plot top decreasing motifs
        plt.figure(figsize=(10, 6))
        for motif in top_decreasing:
            plt.plot(trend_df.index, trend_df[motif], marker='o', label=motif)
        
        plt.title(f'Top {top_n} Decreasing Motifs Across Score Thresholds')
        plt.xlabel('Score Threshold')
        plt.ylabel('Mean Count')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def compare_groups(self, df, group_column, feature_column, group_values=None):
        """
        Compare feature values between groups using ANOVA and Tukey's test.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing group and feature columns
        group_column : str
            Name of the column containing group identifiers
        feature_column : str
            Name of the column containing feature values
        group_values : list, optional
            Specific group values to compare (default: all unique values)
            
        Returns:
        --------
        dict
            Dictionary containing test results
        """
        if group_values is None:
            group_values = df[group_column].unique()
        
        # Get data for each group
        groups_data = [df[df[group_column] == value][feature_column] for value in group_values]
        
        # Perform ANOVA
        f_stat, p_value = f_oneway(*groups_data)
        
        if self.verbose:
            print(f"ANOVA: F-statistic = {f_stat:.2f}, p-value = {p_value:.4e}")
        
        # Prepare data for Tukey's test
        tukey_data = pd.DataFrame({
            'Score': np.concatenate(groups_data),
            'Group': np.concatenate([[group] * len(data) for group, data in zip(group_values, groups_data)])
        })
        
        # Perform Tukey's test
        tukey = pairwise_tukeyhsd(endog=tukey_data['Score'], groups=tukey_data['Group'], alpha=0.05)
        
        if self.verbose:
            print("\nTukey's HSD Test:")
            print(tukey)
        
        # Create results dictionary
        results = {
            'anova_f': f_stat,
            'anova_p': p_value,
            'tukey': tukey,
            'tukey_data': tukey_data,
            'group_values': group_values,
            'feature_column': feature_column
        }
        
        self.test_results['compare_groups'] = results
        
        return results
    
    def plot_group_comparison(self, results=None):
        """
        Plot group comparison results from compare_groups.
        
        Parameters:
        -----------
        results : dict, optional
            Results dictionary from compare_groups (if None, uses stored results)
        """
        if results is None:
            if 'compare_groups' not in self.test_results:
                raise ValueError("No group comparison results available")
            results = self.test_results['compare_groups']
        
        # Plot boxplot
        plt.figure(figsize=(12, 6))
        sns.boxplot(x='Group', y='Score', data=results['tukey_data'])
        plt.title(f"Distribution of {results['feature_column']} by Group")
        plt.ylabel(results['feature_column'])
        plt.xlabel('Group')
        plt.tight_layout()
        plt.show()
        
        # Plot Tukey's HSD results
        plt.figure(figsize=(10, 6))
        results['tukey'].plot_simultaneous()
        plt.title("Tukey's HSD Test Results")
        plt.tight_layout()
        plt.show()
    
    def test_nucleotide_content_enrichment(self, df, sequence_column='Sequence', 
                                          score_column='score', save_path=None):
        """
        Test whether above-average nucleotide content is associated with higher/lower scores.
        
        For each nucleotide (A, C, G, T):
        1. Calculate fraction in each sequence
        2. Compute overall mean fraction across all sequences
        3. Split sequences into: above-average vs below-average for that nucleotide
        4. Compare scores between groups using Mann-Whitney U test
        5. Calculate effect size (Cliff's delta)
        
        This answers: "If a sequence has more G than average, is its score higher?"
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame with sequences and scores
        sequence_column : str, default='Sequence'
            Name of column containing sequences
        score_column : str, default='score'
            Name of column containing scores
        save_path : str, optional
            If provided, saves results CSV and plots to this directory
            
        Returns:
        --------
        dict
            Dictionary containing:
            - 'results': DataFrame with test statistics
            - 'composition': DataFrame with per-sequence nucleotide fractions
        """
        if self.verbose:
            print("=" * 60)
            print("Nucleotide Content Enrichment Test")
            print("=" * 60)
        
        # Calculate nucleotide fractions for each sequence
        sequences = df[sequence_column].astype(str).str.upper()
        scores = df[score_column].values
        
        def calc_fractions(seq):
            if not seq or len(seq) == 0:
                return pd.Series({'A': 0.0, 'C': 0.0, 'G': 0.0, 'T': 0.0})
            seq_len = len(seq)
            return pd.Series({
                'A': seq.count('A') / seq_len,
                'C': seq.count('C') / seq_len,
                'G': seq.count('G') / seq_len,
                'T': seq.count('T') / seq_len
            })
        
        composition_df = sequences.apply(calc_fractions)
        composition_df[score_column] = scores
        
        # Test each nucleotide
        nucleotides = ['A', 'C', 'G', 'T']
        results = []
        
        for nuc in nucleotides:
            # Calculate mean fraction across all sequences
            mean_frac = composition_df[nuc].mean()
            
            # Split into above-average vs below-average
            above_avg_mask = composition_df[nuc] > mean_frac
            below_avg_mask = composition_df[nuc] <= mean_frac
            
            scores_above = composition_df.loc[above_avg_mask, score_column].values
            scores_below = composition_df.loc[below_avg_mask, score_column].values
            
            # Skip if one group is empty
            if len(scores_above) == 0 or len(scores_below) == 0:
                continue
            
            # Calculate statistics
            n_above = len(scores_above)
            n_below = len(scores_below)
            mean_score_above = np.mean(scores_above)
            mean_score_below = np.mean(scores_below)
            median_above = np.median(scores_above)
            median_below = np.median(scores_below)
            diff_mean = mean_score_above - mean_score_below
            
            # Mann-Whitney U test
            u_stat, p_value = mannwhitneyu(scores_above, scores_below, alternative='two-sided')
            
            # Effect size (Cliff's delta)
            try:
                cliff_d, _ = cliffs_delta(scores_above, scores_below)
            except (ValueError, TypeError):
                cliff_d = np.nan
            
            # Determine significance and direction
            significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            direction = "HIGHER" if diff_mean > 0 else "LOWER"
            
            results.append({
                'nucleotide': nuc,
                'mean_fraction': mean_frac,
                'n_above_avg': n_above,
                'n_below_avg': n_below,
                'mean_score_above': mean_score_above,
                'mean_score_below': mean_score_below,
                'median_score_above': median_above,
                'median_score_below': median_below,
                'diff_mean': diff_mean,
                'mann_whitney_u': u_stat,
                'p_value': p_value,
                'cliffs_delta': cliff_d,
                'significance': significance,
                'direction': direction
            })
            
            # Print summary
            if self.verbose:
                print(f"\n{nuc} (mean fraction: {mean_frac:.3f}):")
                print(f"  Above average (n={n_above}): score = {mean_score_above:.3f} (median={median_above:.3f})")
                print(f"  Below average (n={n_below}): score = {mean_score_below:.3f} (median={median_below:.3f})")
                print(f"  Difference: {diff_mean:+.3f} → {direction} in above-average {significance}")
                print(f"  Mann-Whitney U = {u_stat:.1f}, p = {p_value:.3e}, Cliff's δ = {cliff_d:.3f}")
        
        results_df = pd.DataFrame(results)
        
        # Save results if path provided
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)
            
            # Save results table
            csv_path = os.path.join(save_path, 'nucleotide_enrichment_test.csv')
            results_df.to_csv(csv_path, index=False, float_format='%.5f')
            if self.verbose:
                print(f"\nSaved results to {csv_path}")
            
            # Create visualization
            self._plot_nucleotide_enrichment(composition_df, results_df, score_column, save_path)
        
        self.test_results['nucleotide_enrichment'] = results_df
        
        return {
            'results': results_df,
            'composition': composition_df
        }
    
    def _plot_nucleotide_enrichment(self, composition_df, results_df, score_column, save_path):
        """Create visualization for nucleotide enrichment test."""
        import os
        
        nucleotides = ['A', 'C', 'G', 'T']
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        for ax, nuc in zip(axes.flat, nucleotides):
            # Get mean fraction for this nucleotide
            mean_frac = results_df[results_df['nucleotide'] == nuc]['mean_fraction'].values[0]
            
            # Split data
            above_mask = composition_df[nuc] > mean_frac
            below_mask = composition_df[nuc] <= mean_frac
            
            scores_above = composition_df.loc[above_mask, score_column].values
            scores_below = composition_df.loc[below_mask, score_column].values
            
            # Create boxplot
            bp = ax.boxplot([scores_below, scores_above],
                           labels=[f'Below avg\n(≤{mean_frac:.3f})', f'Above avg\n(>{mean_frac:.3f})'],
                           patch_artist=True, showfliers=False, widths=0.6)
            
            # Color boxes
            bp['boxes'][0].set_facecolor('#e74c3c')  # red for below
            bp['boxes'][1].set_facecolor('#2ecc71')  # green for above
            
            # Add mean markers
            ax.plot([1, 2], [np.mean(scores_below), np.mean(scores_above)],
                   'D', color='darkblue', markersize=8, label='Mean', zorder=3)
            
            # Get stats for annotation
            row = results_df[results_df['nucleotide'] == nuc].iloc[0]
            p_val = row['p_value']
            sig = row['significance']
            direction = row['direction']
            
            # Add annotation
            ax.text(0.5, 0.95, f"p = {p_val:.3e} {sig}\n{direction} in above-avg",
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', horizontalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            ax.set_ylabel('Score', fontsize=11)
            ax.set_xlabel(f'{nuc} Content', fontsize=11)
            ax.set_title(f'{nuc} Enrichment Test', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plot_path = os.path.join(save_path, 'nucleotide_enrichment_boxplots.png')
        plt.savefig(plot_path, dpi=160)
        plt.close()
        
        if self.verbose:
            print(f"Saved plot to {plot_path}")
    
    def test_dinucleotide_content_enrichment(self, df, sequence_column='Sequence', 
                                            score_column='score', save_path=None):
        """
        Test whether above-average dinucleotide content is associated with higher/lower scores.
        
        Tests combinations like:
        - GT content (G% × T%) - interaction between G and T
        - AG content (A% × G%) - interaction between A and G
        - AC content (A% × C%) - interaction between A and C
        - CT content (C% × T%) - interaction between C and T
        
        Note: Uses multiplication (not addition) to ensure both nucleotides are present.
        If one nucleotide is absent (0%), the interaction score is 0.
        
        For each combination:
        1. Calculate combined fraction in each sequence
        2. Compute overall mean fraction across all sequences
        3. Split sequences into: above-average vs below-average
        4. Compare scores between groups using Mann-Whitney U test
        5. Calculate effect size (Cliff's delta)
        
        This answers: "If a sequence has more GT than average, is its score higher?"
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame with sequences and scores
        sequence_column : str, default='Sequence'
            Name of column containing sequences
        score_column : str, default='score'
            Name of column containing scores
        save_path : str, optional
            If provided, saves results CSV and plots to this directory
            
        Returns:
        --------
        dict
            Dictionary containing:
            - 'results': DataFrame with test statistics
            - 'composition': DataFrame with per-sequence dinucleotide fractions
        """
        if self.verbose:
            print("=" * 60)
            print("Dinucleotide Content Enrichment Test")
            print("=" * 60)
        
        # Calculate nucleotide fractions for each sequence
        sequences = df[sequence_column].astype(str).str.upper()
        scores = df[score_column].values
        
        def calc_fractions(seq):
            if not seq or len(seq) == 0:
                return pd.Series({'A': 0.0, 'C': 0.0, 'G': 0.0, 'T': 0.0})
            seq_len = len(seq)
            return pd.Series({
                'A': seq.count('A') / seq_len,
                'C': seq.count('C') / seq_len,
                'G': seq.count('G') / seq_len,
                'T': seq.count('T') / seq_len
            })
        
        composition_df = sequences.apply(calc_fractions)
        
        # Calculate dinucleotide combinations (using multiplication to ensure both nucleotides are present)
        composition_df['GT'] = composition_df['G'] * composition_df['T']
        composition_df['AG'] = composition_df['A'] * composition_df['G']
        composition_df['AC'] = composition_df['A'] * composition_df['C']
        composition_df['CT'] = composition_df['C'] * composition_df['T']
        composition_df[score_column] = scores
        
        # Test each dinucleotide combination
        dinucleotides = ['GT', 'AG', 'AC', 'CT']
        results = []
        
        for dinuc in dinucleotides:
            # Calculate mean fraction across all sequences
            mean_frac = composition_df[dinuc].mean()
            
            # Split into above-average vs below-average
            above_avg_mask = composition_df[dinuc] > mean_frac
            below_avg_mask = composition_df[dinuc] <= mean_frac
            
            scores_above = composition_df.loc[above_avg_mask, score_column].values
            scores_below = composition_df.loc[below_avg_mask, score_column].values
            
            # Skip if one group is empty
            if len(scores_above) == 0 or len(scores_below) == 0:
                continue
            
            # Calculate statistics
            n_above = len(scores_above)
            n_below = len(scores_below)
            mean_score_above = np.mean(scores_above)
            mean_score_below = np.mean(scores_below)
            median_above = np.median(scores_above)
            median_below = np.median(scores_below)
            diff_mean = mean_score_above - mean_score_below
            
            # Mann-Whitney U test
            u_stat, p_value = mannwhitneyu(scores_above, scores_below, alternative='two-sided')
            
            # Effect size (Cliff's delta)
            try:
                cliff_d, _ = cliffs_delta(scores_above, scores_below)
            except (ValueError, TypeError):
                cliff_d = np.nan
            
            # Determine significance and direction
            significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            direction = "HIGHER" if diff_mean > 0 else "LOWER"
            
            results.append({
                'dinucleotide': dinuc,
                'mean_fraction': mean_frac,
                'n_above_avg': n_above,
                'n_below_avg': n_below,
                'mean_score_above': mean_score_above,
                'mean_score_below': mean_score_below,
                'median_score_above': median_above,
                'median_score_below': median_below,
                'diff_mean': diff_mean,
                'mann_whitney_u': u_stat,
                'p_value': p_value,
                'cliffs_delta': cliff_d,
                'significance': significance,
                'direction': direction
            })
            
            # Print summary
            if self.verbose:
                print(f"\n{dinuc} (mean fraction: {mean_frac:.3f}):")
                print(f"  Above average (n={n_above}): score = {mean_score_above:.3f} (median={median_above:.3f})")
                print(f"  Below average (n={n_below}): score = {mean_score_below:.3f} (median={median_below:.3f})")
                print(f"  Difference: {diff_mean:+.3f} → {direction} in above-average {significance}")
                print(f"  Mann-Whitney U = {u_stat:.1f}, p = {p_value:.3e}, Cliff's δ = {cliff_d:.3f}")
        
        results_df = pd.DataFrame(results)
        
        # Save results if path provided
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)
            
            # Save results table
            csv_path = os.path.join(save_path, 'dinucleotide_enrichment_test.csv')
            results_df.to_csv(csv_path, index=False, float_format='%.5f')
            if self.verbose:
                print(f"\nSaved results to {csv_path}")
            
            # Create visualization
            self._plot_dinucleotide_enrichment(composition_df, results_df, score_column, save_path)
        
        self.test_results['dinucleotide_enrichment'] = results_df
        
        return {
            'results': results_df,
            'composition': composition_df
        }
    
    def _plot_dinucleotide_enrichment(self, composition_df, results_df, score_column, save_path):
        """Create visualization for dinucleotide enrichment test."""
        import os
        
        dinucleotides = ['GT', 'AG', 'AC', 'CT']
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        for ax, dinuc in zip(axes.flat, dinucleotides):
            # Get mean fraction for this dinucleotide
            mean_frac = results_df[results_df['dinucleotide'] == dinuc]['mean_fraction'].values[0]
            
            # Split data
            above_mask = composition_df[dinuc] > mean_frac
            below_mask = composition_df[dinuc] <= mean_frac
            
            scores_above = composition_df.loc[above_mask, score_column].values
            scores_below = composition_df.loc[below_mask, score_column].values
            
            # Create boxplot
            bp = ax.boxplot([scores_below, scores_above],
                           labels=[f'Below avg\n(≤{mean_frac:.3f})', f'Above avg\n(>{mean_frac:.3f})'],
                           patch_artist=True, showfliers=False, widths=0.6)
            
            # Color boxes
            bp['boxes'][0].set_facecolor('#e74c3c')  # red for below
            bp['boxes'][1].set_facecolor('#2ecc71')  # green for above
            
            # Add mean markers
            ax.plot([1, 2], [np.mean(scores_below), np.mean(scores_above)],
                   'D', color='darkblue', markersize=8, label='Mean', zorder=3)
            
            # Get stats for annotation
            row = results_df[results_df['dinucleotide'] == dinuc].iloc[0]
            p_val = row['p_value']
            sig = row['significance']
            direction = row['direction']
            
            # Add annotation
            ax.text(0.5, 0.95, f"p = {p_val:.3e} {sig}\n{direction} in above-avg",
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top', horizontalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            ax.set_ylabel('Score', fontsize=11)
            ax.set_xlabel(f'{dinuc} Content', fontsize=11)
            ax.set_title(f'{dinuc} Enrichment Test', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plot_path = os.path.join(save_path, 'dinucleotide_enrichment_boxplots.png')
        plt.savefig(plot_path, dpi=160)
        plt.close()
        
        if self.verbose:
            print(f"Saved plot to {plot_path}")
    
    def test_motif_presence_enrichment(self, df, motifs, sequence_column='Sequence', 
                                      score_column='score', save_path=None):
        """
        Test whether presence of specific motifs (as substrings) is associated with higher scores.
        
        For each motif (e.g., 'GGG', 'GTC', 'GGGG'):
        1. Check if motif appears anywhere in the sequence (as substring)
        2. Split sequences into: motif present vs motif absent
        3. Compare scores between groups using Mann-Whitney U test
        4. Calculate effect size (Cliff's delta)
        
        This answers: "If GGG appears anywhere in the sequence, is the score higher?"
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame with sequences and scores
        motifs : list of str
            List of motifs to test (e.g., ['GGG', 'GTC', 'GGGG', 'GTT'])
        sequence_column : str, default='Sequence'
            Name of column containing sequences
        score_column : str, default='score'
            Name of column containing scores
        save_path : str, optional
            If provided, saves results CSV and plots to this directory
            
        Returns:
        --------
        dict
            Dictionary containing:
            - 'results': DataFrame with test statistics
            - 'presence': DataFrame with presence/absence for each motif
        """
        if self.verbose:
            print("=" * 60)
            print("Motif Presence Enrichment Test")
            print("=" * 60)
        
        # Get sequences and scores
        sequences = df[sequence_column].astype(str).str.upper()
        scores = df[score_column].values
        
        # Create DataFrame for motif presence
        presence_df = pd.DataFrame({score_column: scores})
        
        # Check presence of each motif
        for motif in motifs:
            motif_upper = motif.upper()
            presence_df[motif] = sequences.str.contains(motif_upper, regex=False).astype(int)
        
        # Test each motif
        results = []
        
        for motif in motifs:
            # Split into present vs absent
            present_mask = presence_df[motif] == 1
            absent_mask = presence_df[motif] == 0
            
            scores_present = presence_df.loc[present_mask, score_column].values
            scores_absent = presence_df.loc[absent_mask, score_column].values
            
            # Skip if one group is empty
            if len(scores_present) == 0 or len(scores_absent) == 0:
                if self.verbose:
                    print(f"\n{motif}: Skipped (only present in {len(scores_present)} sequences)")
                continue
            
            # Calculate statistics
            n_present = len(scores_present)
            n_absent = len(scores_absent)
            presence_rate = n_present / (n_present + n_absent)
            mean_score_present = np.mean(scores_present)
            mean_score_absent = np.mean(scores_absent)
            median_present = np.median(scores_present)
            median_absent = np.median(scores_absent)
            diff_mean = mean_score_present - mean_score_absent
            
            # Mann-Whitney U test
            u_stat, p_value = mannwhitneyu(scores_present, scores_absent, alternative='two-sided')
            
            # Effect size (Cliff's delta)
            try:
                cliff_d, _ = cliffs_delta(scores_present, scores_absent)
            except (ValueError, TypeError):
                cliff_d = np.nan
            
            # Determine significance and direction
            significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            direction = "HIGHER" if diff_mean > 0 else "LOWER"
            
            results.append({
                'motif': motif,
                'motif_length': len(motif),
                'n_present': n_present,
                'n_absent': n_absent,
                'presence_rate': presence_rate,
                'mean_score_present': mean_score_present,
                'mean_score_absent': mean_score_absent,
                'median_score_present': median_present,
                'median_score_absent': median_absent,
                'diff_mean': diff_mean,
                'mann_whitney_u': u_stat,
                'p_value': p_value,
                'cliffs_delta': cliff_d,
                'significance': significance,
                'direction': direction
            })
            
            # Print summary
            if self.verbose:
                print(f"\n{motif} (present in {presence_rate:.1%} of sequences):")
                print(f"  Motif present (n={n_present}): score = {mean_score_present:.3f} (median={median_present:.3f})")
                print(f"  Motif absent (n={n_absent}): score = {mean_score_absent:.3f} (median={median_absent:.3f})")
                print(f"  Difference: {diff_mean:+.3f} → {direction} when present {significance}")
                print(f"  Mann-Whitney U = {u_stat:.1f}, p = {p_value:.3e}, Cliff's δ = {cliff_d:.3f}")
        
        results_df = pd.DataFrame(results)
        
        # Sort by effect size (absolute value)
        if len(results_df) > 0:
            results_df['abs_effect'] = results_df['cliffs_delta'].abs()
            results_df = results_df.sort_values('abs_effect', ascending=False).drop('abs_effect', axis=1)
        
        # Save results if path provided
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)
            
            # Save results table
            csv_path = os.path.join(save_path, 'motif_presence_enrichment_test.csv')
            results_df.to_csv(csv_path, index=False, float_format='%.5f')
            if self.verbose:
                print(f"\nSaved results to {csv_path}")
            
            # Save presence matrix
            presence_csv = os.path.join(save_path, 'motif_presence_matrix.csv')
            presence_df.to_csv(presence_csv, index=False)
            if self.verbose:
                print(f"Saved presence matrix to {presence_csv}")
            
            # Create visualization
            if len(results_df) > 0:
                self._plot_motif_presence_enrichment(presence_df, results_df, score_column, save_path)
        
        self.test_results['motif_presence'] = results_df
        
        return {
            'results': results_df,
            'presence': presence_df
        }
    
    def _plot_motif_presence_enrichment(self, presence_df, results_df, score_column, save_path):
        """Create visualization for motif presence enrichment test."""
        import os
        
        # Determine how many motifs to plot (max 12 for 3x4 grid)
        n_motifs = min(len(results_df), 12)
        motifs_to_plot = results_df['motif'].head(n_motifs).tolist()
        
        # Determine grid size
        if n_motifs <= 4:
            nrows, ncols = 2, 2
        elif n_motifs <= 6:
            nrows, ncols = 2, 3
        elif n_motifs <= 9:
            nrows, ncols = 3, 3
        else:
            nrows, ncols = 3, 4
        
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows))
        if n_motifs == 1:
            axes = [axes]
        else:
            axes = axes.flat
        
        for idx, (ax, motif) in enumerate(zip(axes, motifs_to_plot)):
            # Split data
            present_mask = presence_df[motif] == 1
            absent_mask = presence_df[motif] == 0
            
            scores_present = presence_df.loc[present_mask, score_column].values
            scores_absent = presence_df.loc[absent_mask, score_column].values
            
            # Create boxplot
            bp = ax.boxplot([scores_absent, scores_present],
                           labels=['Absent', 'Present'],
                           patch_artist=True, showfliers=False, widths=0.6)
            
            # Color boxes
            bp['boxes'][0].set_facecolor('#e74c3c')  # red for absent
            bp['boxes'][1].set_facecolor('#2ecc71')  # green for present
            
            # Add mean markers
            ax.plot([1, 2], [np.mean(scores_absent), np.mean(scores_present)],
                   'D', color='darkblue', markersize=8, label='Mean', zorder=3)
            
            # Get stats for annotation
            row = results_df[results_df['motif'] == motif].iloc[0]
            p_val = row['p_value']
            sig = row['significance']
            direction = row['direction']
            presence_rate = row['presence_rate']
            
            # Add annotation
            ax.text(0.5, 0.95, f"p = {p_val:.3e} {sig}\n{direction} when present\n(in {presence_rate:.1%} of seqs)",
                   transform=ax.transAxes, fontsize=9,
                   verticalalignment='top', horizontalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            ax.set_ylabel('Score', fontsize=11)
            ax.set_xlabel(f'{motif} Presence', fontsize=11)
            ax.set_title(f'Motif: {motif}', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
        
        # Hide extra subplots if any
        for idx in range(n_motifs, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plot_path = os.path.join(save_path, 'motif_presence_enrichment_boxplots.png')
        plt.savefig(plot_path, dpi=160)
        plt.close()
        
        if self.verbose:
            print(f"Saved plot to {plot_path}")
    
    def load_top_motifs_from_eda(self, eda_results_path, top_n=10, sort_by='mean'):
        """
        Load top motifs from EDA middle k-mers statistics.
        
        Parameters:
        -----------
        eda_results_path : str
            Path to the EDA results directory (e.g., 'results/primase_MT_500_OnT7_train_data/eda/')
        top_n : int, default=10
            Number of top motifs to return
        sort_by : str, default='mean'
            Column to sort by ('mean', 'count', 'std', etc.)
            
        Returns:
        --------
        list
            List of top motif strings
        """
        import os
        
        # Find middle_kmers_statistics.csv
        kmers_path = os.path.join(eda_results_path, 'mid_kmers', 'middle_kmers_statistics.csv')
        
        if not os.path.exists(kmers_path):
            raise FileNotFoundError(f"Could not find {kmers_path}")
        
        # Read the file
        df = pd.read_csv(kmers_path)
        
        if self.verbose:
            print(f"Loaded {len(df)} motifs from {kmers_path}")
        
        # Sort by the specified column (descending)
        if sort_by in df.columns:
            df_sorted = df.sort_values(sort_by, ascending=False)
        else:
            print(f"Warning: column '{sort_by}' not found. Available columns: {df.columns.tolist()}")
            df_sorted = df
        
        # Get top N motifs
        top_motifs = df_sorted['mid_kmer'].head(top_n).tolist()
        
        if self.verbose:
            print(f"\nTop {top_n} motifs by {sort_by}:")
            for i, (_, row) in enumerate(df_sorted.head(top_n).iterrows(), 1):
                print(f"  {i}. {row['mid_kmer']}: {sort_by}={row[sort_by]:.4f}")
        
        return top_motifs
    
    def explain_sequence_score(self, sequence, score=None, enrichment_results=None, 
                               dinuc_results=None, motif_results=None, top_motifs=None):
        """
        Explain why a sequence might have received its score based on statistical tests.
        
        This function analyzes a sequence and reports which enrichment criteria it meets,
        helping to interpret why it may have a high or low score.
        
        Parameters:
        -----------
        sequence : str
            DNA sequence to analyze
        score : float, optional
            Actual score of the sequence (for reporting)
        enrichment_results : pandas.DataFrame, optional
            Results from test_nucleotide_content_enrichment
        dinuc_results : pandas.DataFrame, optional
            Results from test_dinucleotide_content_enrichment
        motif_results : pandas.DataFrame, optional
            Results from test_motif_presence_enrichment
        top_motifs : list, optional
            List of motifs to check for presence
            
        Returns:
        --------
        dict
            Dictionary with explanation details
        """
        sequence = sequence.upper()
        seq_len = len(sequence)
        
        explanation = {
            'sequence': sequence,
            'length': seq_len,
            'score': score,
            'nucleotide_content': {},
            'dinucleotide_content': {},
            'motifs_present': [],
            'score_predictors': []  # List of features that predict high/low score
        }
        
        # Calculate nucleotide composition
        for nuc in ['A', 'C', 'G', 'T']:
            fraction = sequence.count(nuc) / seq_len if seq_len > 0 else 0
            explanation['nucleotide_content'][nuc] = {
                'fraction': fraction,
                'percentage': fraction * 100
            }
        
        # Calculate dinucleotide content (using multiplication for interaction)
        nuc_frac = explanation['nucleotide_content']
        explanation['dinucleotide_content'] = {
            'GT': nuc_frac['G']['fraction'] * nuc_frac['T']['fraction'],
            'AG': nuc_frac['A']['fraction'] * nuc_frac['G']['fraction'],
            'AC': nuc_frac['A']['fraction'] * nuc_frac['C']['fraction'],
            'CT': nuc_frac['C']['fraction'] * nuc_frac['T']['fraction']
        }
        
        # Check against enrichment results
        if enrichment_results is not None:
            for _, row in enrichment_results.iterrows():
                nuc = row['nucleotide']
                threshold = row['threshold_value']
                seq_frac = explanation['nucleotide_content'][nuc]['fraction']
                
                if seq_frac > threshold and row['direction'] == 'HIGHER':
                    explanation['score_predictors'].append({
                        'feature': f'{nuc} content',
                        'value': f'{seq_frac:.3f} ({seq_frac*100:.1f}%)',
                        'threshold': f'{threshold:.3f} ({threshold*100:.1f}%)',
                        'relation': 'above',
                        'effect': 'predicts HIGHER score',
                        'significance': row['significance'],
                        'effect_size': row['cliffs_delta']
                    })
                elif seq_frac <= threshold and row['direction'] == 'LOWER':
                    explanation['score_predictors'].append({
                        'feature': f'{nuc} content',
                        'value': f'{seq_frac:.3f} ({seq_frac*100:.1f}%)',
                        'threshold': f'{threshold:.3f} ({threshold*100:.1f}%)',
                        'relation': 'below',
                        'effect': 'predicts LOWER score',
                        'significance': row['significance'],
                        'effect_size': row['cliffs_delta']
                    })
        
        # Check against dinucleotide results
        if dinuc_results is not None:
            for _, row in dinuc_results.iterrows():
                dinuc = row['dinucleotide']
                threshold = row['threshold_value']
                seq_frac = explanation['dinucleotide_content'][dinuc]
                
                if seq_frac > threshold and row['direction'] == 'HIGHER':
                    explanation['score_predictors'].append({
                        'feature': f'{dinuc} content',
                        'value': f'{seq_frac:.3f} ({seq_frac*100:.1f}%)',
                        'threshold': f'{threshold:.3f} ({threshold*100:.1f}%)',
                        'relation': 'above',
                        'effect': 'predicts HIGHER score',
                        'significance': row['significance'],
                        'effect_size': row['cliffs_delta']
                    })
                elif seq_frac <= threshold and row['direction'] == 'LOWER':
                    explanation['score_predictors'].append({
                        'feature': f'{dinuc} content',
                        'value': f'{seq_frac:.3f} ({seq_frac*100:.1f}%)',
                        'threshold': f'{threshold:.3f} ({threshold*100:.1f}%)',
                        'relation': 'below',
                        'effect': 'predicts LOWER score',
                        'significance': row['significance'],
                        'effect_size': row['cliffs_delta']
                    })
        
        # Check for motif presence
        if top_motifs:
            for motif in top_motifs:
                if motif in sequence:
                    explanation['motifs_present'].append(motif)
                    
                    # If we have motif results, add prediction info
                    if motif_results is not None:
                        motif_row = motif_results[motif_results['motif'] == motif]
                        if not motif_row.empty:
                            row = motif_row.iloc[0]
                            if row['direction'] == 'HIGHER':
                                explanation['score_predictors'].append({
                                    'feature': f'Motif "{motif}" presence',
                                    'value': 'present',
                                    'threshold': 'N/A',
                                    'relation': 'present',
                                    'effect': 'predicts HIGHER score',
                                    'significance': row['significance'],
                                    'effect_size': row['cliffs_delta']
                                })
        
        # Print explanation if verbose
        if self.verbose:
            print("\n" + "=" * 70)
            print(f"SEQUENCE SCORE EXPLANATION")
            print("=" * 70)
            print(f"Sequence: {sequence}")
            print(f"Length: {seq_len} bp")
            if score is not None:
                print(f"Score: {score:.4f}")
            
            print(f"\nNucleotide Composition:")
            for nuc in ['A', 'C', 'G', 'T']:
                info = explanation['nucleotide_content'][nuc]
                print(f"  {nuc}: {info['percentage']:.1f}%")
            
            print(f"\nDinucleotide Content:")
            for dinuc, frac in explanation['dinucleotide_content'].items():
                print(f"  {dinuc}: {frac*100:.1f}%")
            
            if explanation['motifs_present']:
                print(f"\nMotifs Present: {', '.join(explanation['motifs_present'])}")
            else:
                print(f"\nMotifs Present: None")
            
            if explanation['score_predictors']:
                print(f"\nScore Predictors (features that explain the score):")
                for i, pred in enumerate(explanation['score_predictors'], 1):
                    print(f"\n  {i}. {pred['feature']}")
                    print(f"     Value: {pred['value']}")
                    if pred['threshold'] != 'N/A':
                        print(f"     Threshold: {pred['threshold']}")
                    print(f"     Relation: {pred['relation']}")
                    print(f"     Effect: {pred['effect']}")
                    print(f"     Significance: {pred['significance']}")
                    print(f"     Effect size (Cliff's δ): {pred['effect_size']:.3f}")
            else:
                print(f"\nNo significant score predictors found for this sequence.")
            
            print("=" * 70)
        
        return explanation
