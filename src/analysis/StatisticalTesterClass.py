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