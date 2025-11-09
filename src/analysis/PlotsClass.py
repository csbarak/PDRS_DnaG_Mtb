import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import numpy as np
import pandas as pd
import logomaker
from itertools import product


class DataVisualizer:
    """Class for visualizing DNA sequence data and model results."""
    
    def __init__(self, figsize=(10, 6), style='whitegrid'):
        """Initialize the visualizer with default settings."""
        self.figsize = figsize
        self.nucleotides = ['A', 'C', 'G', 'T']  # Added this line
        sns.set_style(style)
        
    def plot_score_distribution(self, data, score_column='score', bins=20, display = False):
        """Plot distribution of scores with statistics."""
        median_score = data[score_column].median()
        mean_score = data[score_column].mean()
        percentile_25 = data[score_column].quantile(0.25)
        percentile_75 = data[score_column].quantile(0.75)

        plt.figure(figsize=self.figsize)
        sns.histplot(data=data, x=score_column, bins=bins, color='skyblue', edgecolor='black')
        plt.axvline(median_score, color='green', linestyle='--', label=f'Median: {median_score:.2f}')
        plt.axvline(percentile_25, color='orange', linestyle='--', label=f'25th: {percentile_25:.2f}')
        plt.axvline(percentile_75, color='red', linestyle='--', label=f'75th: {percentile_75:.2f}')
        plt.title(f'Distribution of {score_column}')
        plt.xlabel(score_column)
        plt.ylabel('Frequency')
        plt.legend()
        if display:
            plt.show()
        plt.close()
    
    
    def plot_feature_importance(self, model, feature_names, top_n=25, save_path=None, display = False):
        """Plot and optionally save normalized (percent) feature importance from a trained model.

        Args:
            model: Trained XGBoost Booster (supports get_score).
            feature_names: Label for the plot (e.g., dataset or feature set name).
            top_n: Number of top features to display.
            save_path: Optional path to save the plot image.
            display: If True, display the plot window.
        Returns:
            DataFrame with columns [Feature, Importance] where Importance is percent (0-100).
        """
        # Get feature importance (weight counts per feature)
        importance = model.get_score(importance_type='weight') or {}
        if len(importance) == 0:
            # Nothing to plot
            return pd.DataFrame(columns=['Feature', 'Importance'])

        importance_df = pd.DataFrame({
            'Feature': list(importance.keys()),
            'Importance': list(importance.values())
        })
        # Normalize to percentages
        total = importance_df['Importance'].sum()
        if total == 0:
            total = 1.0
        importance_df['Importance'] = (importance_df['Importance'] / total) * 100.0
        importance_df = importance_df.sort_values(by='Importance', ascending=False).reset_index(drop=True)

        # Plot top N features
        top_df = importance_df.head(top_n)
        plt.figure(figsize=(12, 8))
        plt.barh(top_df['Feature'], top_df['Importance'], color='#4e79a7')
        ax = plt.gca()
        ax.invert_yaxis()  # Highest importance at the top
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100.0, decimals=1))
        plt.xlabel('Importance (%)')
        plt.ylabel('Feature')
        plt.title(f'Top {top_n} Feature Importance for {feature_names}')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"DEBUG: Saved feature importance plot to {save_path}")
        if display:
            plt.show()
        plt.close()
        
        return importance_df
    
    def plot_training_history(self, train_metric, val_metric, metric_name='RMSE', display = False):
        """Plot training history metrics."""
        plt.figure(figsize=self.figsize)
        plt.plot(train_metric, label=f'Train {metric_name}', color='blue')
        plt.plot(val_metric, label=f'Validation {metric_name}', color='orange')
        plt.xlabel('Boosting Round')
        plt.ylabel(metric_name)
        plt.title(f'Train vs Validation {metric_name}')
        plt.legend()
        plt.grid(True)
        if display:
            plt.show()
        plt.close()
    
    def plot_motif_counts(self, df, k, save_path=None, display = False):
        """Plot mean counts of motifs across binding groups."""
        # Ensure only numeric columns are grouped by
        df_copy = df.copy()
        

        motif_combinations = [''.join(combo) for combo in product(self.nucleotides, repeat=k)]
        
        # Count occurrences of each motif in each sequence
        for motif in motif_combinations:

            df_copy[f'{motif}_Count'] = df_copy['Sequence'].apply(lambda seq: seq.count(motif))


        numeric_columns = df_copy.filter(regex='_Count').columns

        # Group by 'Binding'
        grouped_data = df_copy.groupby('Binding')
        
        # Calculate summary statistics for each binding group
        binding_summaries = grouped_data[numeric_columns].mean()


        if k <= 4:
            ax = binding_summaries.T.plot(kind='bar', figsize=(18, 10), color=['blue', 'orange'])
        else:
            ax = binding_summaries.T.plot(kind='bar', figsize=(24, 8), color=['blue', 'orange'])
            
        ax.set_xlabel('Motif')
        ax.set_ylabel('Mean Count')
        ax.set_title(f'Mean Counts of Motifs with {k}-mer Across Binding Groups')
        ax.legend(title='Binding', labels=['Low', 'High'])
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.grid(False)
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        if display:
            plt.show()
        plt.close()
        # Save plot if path is provided
        
        df_copy = df_copy.drop(df_copy.filter(regex='_Count').columns, axis=1)

    
    def plot_logo(self, data, sequence_col='Sequence', title="", display = False):
        """Plot sequence logo visualization for the dataset."""
        # Initialize a zero matrix for the PFM
        seq_len = len(data[sequence_col].iloc[0])
        pfm = pd.DataFrame(np.zeros((4, seq_len)), index=['A', 'C', 'G', 'T'])

        # Fill the PFM with counts
        for seq in data[sequence_col]:
            for i, base in enumerate(seq):
                pfm.loc[base, i] += 1

        # Convert the PFM to a PWM
        pwm = pfm / pfm.sum()
        pwm_transposed = pwm.transpose()

        # Create a sequence logo
        plt.figure(figsize=(12, 6))
        logomaker.Logo(pwm_transposed, color_scheme='classic')
        plt.title(f"Sequence Logo {title}")
        plt.xlabel('Position')
        plt.ylabel('Information Content')
        plt.grid(False)
        plt.tight_layout()
        if display:
            plt.show()
        plt.close()
        
    def correlation_heatmap(self, df, target_col='score', threshold=0.1, display = False):
        """Plot correlation heatmap between features and target variable."""
        # Calculate correlations with target
        corr_with_target = df.corrwith(df[target_col])
        
        # Filter by threshold
        filtered_corr = corr_with_target[abs(corr_with_target) > threshold]
        filtered_corr = filtered_corr.drop(target_col)  # Remove target self-correlation
        
        # Sort by absolute correlation
        filtered_corr = filtered_corr.reindex(filtered_corr.abs().sort_values(ascending=False).index)
        
        # Plot heatmap
        plt.figure(figsize=(10, max(6, len(filtered_corr) * 0.3)))
        sns.heatmap(
            pd.DataFrame(filtered_corr),
            annot=True,
            cmap='coolwarm',
            center=0,
            cbar_kws={'label': f'Correlation with {target_col}'}
        )
        plt.title(f'Feature Correlations with {target_col} (|r| > {threshold})')
        plt.tight_layout()
        if display:
            plt.show()
        plt.close()

        return filtered_corr

    
    def subplots(self, df, save_path=None, display = False):
        # Get all features matching the "_Count" pattern
        count_features = df.filter(regex="_Count").columns
        # Define grid size (7x7 for 49 features, adjust if needed)
        nrows, ncols = 7, 7
        fig, axes = plt.subplots(nrows, ncols, figsize=(20, 20))  # Adjust figure size for readability

        # Flatten the axes array for easier iteration
        axes = axes.flatten()

        list_of_tresh = [0, 0.05, 0.1, 0.15, 0.20, 0.25, 0.30, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]

        # Iterate over features and plot in each subplot
        for i, feature in enumerate(count_features):  # תקנתי מ-features ל-count_features
            means = [df[df['score'] >= thresh][feature].mean() for thresh in list_of_tresh]
            axes[i].plot(list_of_tresh, means, marker='o')
            axes[i].set_xlabel("Score")
            axes[i].set_ylabel(f"Mean {feature}")
            axes[i].set_title(f"{feature} vs. Score")
            axes[i].grid()

        # Remove any empty subplots if there are fewer than 49 features
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        # Adjust layout for better spacing
        plt.tight_layout()
        plt.subplots_adjust(hspace=0.5, wspace=0.5)  # Adjust spacing between plots
        # Save the figure if save_path is provided
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"DEBUG: Saved feature subplots to {save_path}")
        if display:
            plt.show()
        plt.close()

       
        
        

    def heatmaps_statistics(self, statistical_df, save_path = None, display = False):
        plt.figure(figsize=(12, 8))
        heatmap_data = statistical_df.pivot_table(index='Feature', columns='threshold', values='P-Value', aggfunc='first')

        cmap = sns.color_palette("flare", as_cmap=True)
        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt=".2e",
            cmap=cmap,
            cbar_kws={'label': 'P-Value'},
            vmin=0,
            vmax=0.05  # כל מה שמעל 0.05 יקבל את הצבע העליון
        )

        plt.title('P-Value Heatmap for Different Thresholds')
        plt.xlabel('Threshold')
        plt.ylabel('Feature')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            print(f"DEBUG: Saved feature subplots to {save_path}")
        if display:
            plt.show()
        plt.close()


        