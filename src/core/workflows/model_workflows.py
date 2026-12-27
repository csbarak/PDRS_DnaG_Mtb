"""
ModelWorkflowsMixin — extracted from PrimaseDataWorkflow.py

Methods related to model training, evaluation, and clustering.
"""

import os
from src.utils import without_early_stopping
import re
import time
import json
import pickle
import traceback
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product
from sklearn.model_selection import cross_validate
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                            accuracy_score, f1_score, roc_auc_score)
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_regression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.stats import mannwhitneyu, chi2, kendalltau
from scipy import stats
from matplotlib.patches import Ellipse
from src.preprocessing.AddingFeaturesClass import addingFeaturesToData as FeatureAdder
from src.modeling.ModelEvaluationClass import ModelEvaluator
from src.analysis.PlotsClass import DataVisualizer
from src.core.ValClass import ValDataProcessor
from src.preprocessing.CorrelationFilterClass import CorrelationFilter
from src.analysis.PCAAnalayzer import PCAAnalyzer, sequences_to_ohe_matrix
from src.modeling.cluster_aware_model import (
    ClusterAwareEvaluator,
    ClusterAwareModel,
    assign_sequences_to_clusters
)

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import pickle
import json
import traceback
import re
from itertools import product
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error, accuracy_score, f1_score, roc_auc_score)
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_regression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.stats import mannwhitneyu, chi2, kendalltau
from scipy import stats
from matplotlib.patches import Ellipse
from src.preprocessing.AddingFeaturesClass import addingFeaturesToData as FeatureAdder
from src.modeling.ModelEvaluationClass import ModelEvaluator
from src.analysis.PlotsClass import DataVisualizer
from src.core.ValClass import ValDataProcessor
from src.preprocessing.CorrelationFilterClass import CorrelationFilter
from src.analysis.PCAAnalayzer import PCAAnalyzer
from src.analysis.PCAAnalayzer import sequences_to_ohe_matrix
from src.modeling.cluster_aware_model import (ClusterAwareEvaluator, ClusterAwareModel, assign_sequences_to_clusters)


class ModelWorkflowsMixin:
    """Mixin providing model workflow methods for SequenceAnalysisManager."""

    def compare_encoding_methods(self, 
                                sequences, 
                                scores, 
                                kmer_results,
                                k_range=range(2, 15),
                                kmer_k_values=[2, 3, 4],
                                verbose=True):
        """
        Compare different encoding methods - EACH WITH ITS OPTIMAL k!
        
        For each method:
        1. Test all k values in k_range
        2. Find optimal k for THIS method
        3. Compare optimal results across methods
        
        NOTE: K-means is COMPLETELY UNSUPERVISED!
        - Scores are NOT used during clustering
        - Scores are ONLY used for evaluation afterwards
        
        Parameters:
        -----------
        kmer_k_values : list, default=[2, 3, 4]
            List of k-mer sizes to use for k-mer based encodings
        
        Returns best method with its optimal k.
        """
        print("="*80)
        print("COMPARING ENCODING METHODS (WITH OPTIMAL k FOR EACH)")
        print("="*80)
        print("This may take a few minutes...")
        
        methods_to_test = {}
        
        # ===== Prepare all encoding methods =====
        
        if verbose:
            print("\nPreparing encoding methods...")
        
        # 1. OHE
        X_ohe = sequences_to_ohe_matrix(sequences, verbose=False)
        methods_to_test['OHE'] = {'X': X_ohe, 'scaler': None}
        if verbose:
            print(f"  ✓ OHE: {X_ohe.shape}")
        
        # 2. K-mer Counts + MinMax
        kmer_counts_list = []
        for k in kmer_k_values:
            if k in kmer_results['counts']:
                kmer_counts_list.append(kmer_results['counts'][k])
        X_counts = pd.concat(kmer_counts_list, axis=1).values
        
        scaler_minmax = MinMaxScaler()
        X_counts_norm = scaler_minmax.fit_transform(X_counts)
        methods_to_test['Counts_MinMax'] = {'X': X_counts_norm, 'scaler': scaler_minmax}
        if verbose:
            print(f"  ✓ Counts+MinMax: {X_counts_norm.shape}")
        
        # 3. K-mer Fractions
        total_counts = X_counts.sum(axis=1, keepdims=True)
        X_fractions = X_counts / (total_counts + 1e-10)
        methods_to_test['Fractions'] = {'X': X_fractions, 'scaler': None}
        if verbose:
            print(f"  ✓ Fractions: {X_fractions.shape}")

        # 4. MI-Filtered K-mer Counts — keep only top binding-predictive k-mers
        mi_top_n = 80
        X_counts_df = pd.concat(kmer_counts_list, axis=1)
        mi_scores = mutual_info_regression(X_counts_df.values, scores, random_state=42)
        mi_series = pd.Series(mi_scores, index=X_counts_df.columns).sort_values(ascending=False)
        top_mi_features = mi_series.head(mi_top_n).index.tolist()
        X_mi_filtered = X_counts_df[top_mi_features].values
        scaler_mi = MinMaxScaler()
        X_mi_norm = scaler_mi.fit_transform(X_mi_filtered)
        methods_to_test['MI_Filtered'] = {'X': X_mi_norm, 'scaler': scaler_mi}
        if verbose:
            print(f"  ✓ MI_Filtered: {X_mi_norm.shape} (top {mi_top_n} of {X_counts_df.shape[1]} by MI)")
            print(f"    Top 5 MI k-mers: {', '.join(mi_series.head(5).index)} "
                  f"(MI: {', '.join(f'{v:.3f}' for v in mi_series.head(5).values)})")

        # ===== For each method, find optimal k =====
        
        results = {}
        
        for method_name, method_data in methods_to_test.items():
            if verbose:
                print(f"\n{'='*70}")
                print(f"Testing {method_name}...")
                print(f"{'='*70}")
            
            X = method_data['X']
            
            # Try all k values
            k_results = []
            
            for k in k_range:
                if verbose:
                    print(f"  k={k:2d}...", end='')
                
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                
                # Calculate metrics
                silhouette = silhouette_score(X, labels)
                calinski = calinski_harabasz_score(X, labels)
                davies = davies_bouldin_score(X, labels)
                inertia = kmeans.inertia_
                
                # Score separation
                cluster_means = []
                cluster_stds = []
                for cluster_id in range(k):
                    mask = labels == cluster_id
                    if mask.sum() > 0:
                        cluster_means.append(scores[mask].mean())
                        cluster_stds.append(scores[mask].std())
                    else:
                        cluster_means.append(0)
                        cluster_stds.append(0)
                
                cluster_means = np.array(cluster_means)
                cluster_stds = np.array(cluster_stds)
                score_separation = cluster_means.max() - cluster_means.min()
                high_low_ratio = cluster_means.max() / (cluster_means.min() + 1e-10)
                
                # Cluster purity
                high_score_threshold = np.percentile(scores, 75)
                high_score_mask = scores >= high_score_threshold
                high_score_labels = labels[high_score_mask]
                cluster_counts = np.bincount(high_score_labels, minlength=k)
                cluster_purity = cluster_counts.max() / len(high_score_labels) if len(high_score_labels) > 0 else 0
                
                k_results.append({
                    'k': k,
                    'silhouette': silhouette,
                    'calinski_harabasz': calinski,
                    'davies_bouldin': davies,
                    'inertia': inertia,
                    'score_separation': score_separation,
                    'high_low_ratio': high_low_ratio,
                    'cluster_purity': cluster_purity,
                    'labels': labels,
                    'model': kmeans,
                    'cluster_means': cluster_means,
                    'cluster_stds': cluster_stds
                })
                
                if verbose:
                    print(f" sil={silhouette:.3f}, sep={score_separation:.3f}")
            
            k_results_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ['labels', 'model', 'cluster_means', 'cluster_stds']} for r in k_results])
            
            # Find optimal k using voting
            optimal_k_result = self._find_optimal_k_from_results(k_results_df, verbose=verbose)
            optimal_k = optimal_k_result['optimal_k']
            
            # Get the result for optimal k
            optimal_result = [r for r in k_results if r['k'] == optimal_k][0]
            
            # Store results
            results[method_name] = {
                'optimal_k': optimal_k,
                'all_k_results': k_results_df,
                'all_k_results_full': k_results,
                'best_result': optimal_result,
                'X': X,
                'method_data': method_data
            }
            
            if verbose:
                print(f"\n  🎯 Optimal k for {method_name}: {optimal_k}")
                print(f"     Silhouette: {optimal_result['silhouette']:.3f}")
                print(f"     Score separation: {optimal_result['score_separation']:.3f}")
                print(f"     Cluster purity: {optimal_result['cluster_purity']:.3f}")
        
        # ===== Compare optimal results =====
        
        print("\n" + "="*80)
        print("COMPARISON - RANKED BY SEPARATION")
        print("="*80)
        
        comparison = []
        for method_name, method_results in results.items():
            best = method_results['best_result']
            comparison.append({
                'Method': method_name,
                'Optimal_k': method_results['optimal_k'],
                'Score_Separation': best['score_separation'],  # ← זה הכי חשוב!
                'Max_Cluster_Mean': best['cluster_means'].max(),
                'Min_Cluster_Mean': best['cluster_means'].min(),
                'Silhouette': best['silhouette'],
                'Cluster_Purity': best['cluster_purity']
            })
        
        comparison_df = pd.DataFrame(comparison)
        
        # ✅ מיין לפי SEPARATION בלבד!
        comparison_df = comparison_df.sort_values('Score_Separation', ascending=False)
        
        # Display
        display_cols = ['Method', 'Optimal_k', 'Score_Separation', 
                    'Max_Cluster_Mean', 'Min_Cluster_Mean', 
                    'Silhouette', 'Cluster_Purity']
        print("\n" + comparison_df[display_cols].to_string(index=False))
        
        # Best method = MAX SEPARATION!
        best_method = comparison_df.iloc[0]['Method']
        best_k = int(comparison_df.iloc[0]['Optimal_k'])
        best_separation = comparison_df.iloc[0]['Score_Separation']
        
        print("\n" + "="*80)
        print(f"🏆 WINNER: {best_method} with k={best_k}")
        print("="*80)
        print(f"  🎯 Score separation: {best_separation:.3f} ← BEST!")
        print(f"  💪 Strong cluster: {comparison_df.iloc[0]['Max_Cluster_Mean']:.3f}")
        print(f"  📉 Weak cluster: {comparison_df.iloc[0]['Min_Cluster_Mean']:.3f}")
        print(f"  📊 Silhouette: {comparison_df.iloc[0]['Silhouette']:.3f}")
        
        # Plot comparisons
        output_path = self._path("cluster_analysis")
        self._plot_method_comparison_optimized(comparison_df, results, scores, output_path)
        
        # ===== VIOLIN PLOT COMPARISON =====
        print("\n" + "="*80)
        print("Creating violin plot comparison...")
        print("="*80)
        
        self._plot_all_methods_violin_comparison(comparison_df, results, scores, output_path)
        
        print("\n💡 TIP: Check the violin plots to visually compare cluster separation!")
        
        # Save comparison
        comparison_file = os.path.join(output_path, 'encoding_method_comparison_optimized.csv')
        comparison_df.to_csv(comparison_file, index=False)
        print(f"\n✓ Saved: {comparison_file}")
        
        return {
            'comparison_df': comparison_df,
            'results': results,
            'best_method': best_method,
            'best_k': best_k,
            'best_separation': best_separation,
            'best_labels': results[best_method]['best_result']['labels'],
            'best_model': results[best_method]['best_result']['model'],
            'best_X': results[best_method]['X']
        }



    def _find_optimal_k_from_results(self, k_results_df, verbose=True):
        """
        Find optimal k from results dataframe using voting.
        Includes intelligent tie-breaking.
        """
        k_values = k_results_df['k'].values
        
        votes = {}
        for k in k_values:
            votes[k] = 0
        
        # Method 1: Elbow
        inertia = k_results_df['inertia'].values
        if len(inertia) > 3:
            diff1 = np.diff(inertia)
            diff2 = np.diff(diff1)
            elbow_idx = np.argmax(np.abs(diff2))
            elbow_k = k_values[elbow_idx + 1]
            votes[elbow_k] += 2
            if verbose:
                print(f"    Elbow method: k={elbow_k}")
        
        # Method 2: Silhouette (maximize)
        silhouette_k = int(k_results_df.loc[k_results_df['silhouette'].idxmax(), 'k'])
        votes[silhouette_k] += 1
        if verbose:
            print(f"    Silhouette: k={silhouette_k}")
        
        # Method 3: Calinski-Harabasz (maximize)
        calinski_k = int(k_results_df.loc[k_results_df['calinski_harabasz'].idxmax(), 'k'])
        votes[calinski_k] += 1
        if verbose:
            print(f"    Calinski-Harabasz: k={calinski_k}")
        
        # Method 4: Davies-Bouldin (minimize)
        davies_k = int(k_results_df.loc[k_results_df['davies_bouldin'].idxmin(), 'k'])
        votes[davies_k] += 1
        if verbose:
            print(f"    Davies-Bouldin: k={davies_k}")
        
        # Handle ties intelligently
        max_votes = max(votes.values())
        candidates = [k for k, v in votes.items() if v == max_votes]
        
        if len(candidates) == 1:
            optimal_k = candidates[0]
        else:
            # Tie-breaker: best silhouette among candidates
            if verbose:
                print(f"    ⚠️  Tie: {candidates} all have {max_votes} votes")
                print(f"    Using silhouette as tie-breaker...")
            
            best_silhouette = -1
            optimal_k = candidates[0]
            for k in candidates:
                sil = k_results_df[k_results_df['k'] == k]['silhouette'].values[0]
                marker = ""
                if sil > best_silhouette:
                    best_silhouette = sil
                    optimal_k = k
                    marker = " ← SELECTED"
                if verbose:
                    print(f"      k={k}: silhouette={sil:.3f}{marker}")
        
        if verbose:
            print(f"    Voting results:")
            for k in sorted(votes.keys()):
                if votes[k] > 0:
                    marker = " ← WINNER" if k == optimal_k else ""
                    print(f"      k={k}: {votes[k]} votes{marker}")
        
        return {'optimal_k': int(optimal_k), 'votes': votes}



    def _plot_method_comparison_optimized(self, comparison_df, results, scores, output_path):
        """
        Plot comparison - FOCUS ON SEPARATION!
        """
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)
        
        methods = comparison_df['Method'].values
        n_methods = len(methods)
        colors_main = plt.cm.Set3(np.linspace(0, 1, n_methods))
        
        # 1. Score Separation (MAIN) ← זה עכשיו הראשי!
        ax1 = fig.add_subplot(gs[0, :])
        bars = ax1.barh(methods, comparison_df['Score_Separation'], 
                        color=colors_main, edgecolor='black', linewidth=2)
        ax1.set_xlabel('Score Separation', fontsize=12)
        ax1.set_title('🏆 RANKING BY SEPARATION (Higher = Better)', 
                    fontsize=14)
        
        for i, (method, sep, k) in enumerate(zip(methods, 
                                                comparison_df['Score_Separation'], 
                                                comparison_df['Optimal_k'])):
            ax1.text(sep + 0.01, i, f'{sep:.3f} (k={int(k)})', 
                    va='center', fontsize=10)
        
        bars[0].set_edgecolor('gold')
        bars[0].set_linewidth(4)
        
        # 2. Optimal k values
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.barh(methods, comparison_df['Optimal_k'], 
                color='lightblue', edgecolor='black', linewidth=1.5)
        ax2.set_xlabel('Optimal k', fontsize=11)
        ax2.set_title('Optimal Number of Clusters', fontsize=12)
        ax2.set_xlim(0, max(comparison_df['Optimal_k']) + 2)
        
        for i, (method, k) in enumerate(zip(methods, comparison_df['Optimal_k'])):
            ax2.text(k + 0.2, i, f'{int(k)}', va='center', fontsize=10)
        
        # 3. Max Cluster Mean
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.barh(methods, comparison_df['Max_Cluster_Mean'], 
                color='lightgreen', edgecolor='black', linewidth=1.5)
        ax3.set_xlabel('Max Cluster Mean', fontsize=11)
        ax3.set_title('Strong Binders\n(highest cluster)', fontsize=12)
        ax3.set_xlim(0, 1)
        
        # 4. Min Cluster Mean
        ax4 = fig.add_subplot(gs[1, 2])
        ax4.barh(methods, comparison_df['Min_Cluster_Mean'], 
                color='lightcoral', edgecolor='black', linewidth=1.5)
        ax4.set_xlabel('Min Cluster Mean', fontsize=11)
        ax4.set_title('Weak Binders\n(lowest cluster)', fontsize=12)
        ax4.set_xlim(0, 1)
        
        # 5. Silhouette vs k curves
        ax5 = fig.add_subplot(gs[2, :])
        
        for i, method in enumerate(methods):
            k_results = results[method]['all_k_results']
            optimal_k = results[method]['optimal_k']
            
            ax5.plot(k_results['k'], k_results['silhouette'], 
                    'o-', linewidth=2, markersize=6, color=colors_main[i],
                    label=f'{method} (k={optimal_k})', alpha=0.8)
            
            opt_sil = k_results[k_results['k'] == optimal_k]['silhouette'].values[0]
            ax5.scatter([optimal_k], [opt_sil], 
                    s=300, marker='*', color=colors_main[i],
                    edgecolors='black', linewidths=2.5, zorder=10)
        
        ax5.set_xlabel('Number of Clusters (k)', fontsize=12)
        ax5.set_ylabel('Silhouette Score', fontsize=12)
        ax5.set_title('Silhouette Score vs k (★ = optimal)', 
                    fontsize=13)
        ax5.legend(loc='best', fontsize=10, framealpha=0.9)
        ax5.grid(False)
        
        # 6. Score Separation vs k curves ← זה החשוב!
        ax6 = fig.add_subplot(gs[3, :])
        
        for i, method in enumerate(methods):
            k_results = results[method]['all_k_results']
            optimal_k = results[method]['optimal_k']
            
            ax6.plot(k_results['k'], k_results['score_separation'], 
                    'o-', linewidth=2, markersize=6, color=colors_main[i],
                    label=f'{method} (k={optimal_k})', alpha=0.8)
            
            opt_sep = k_results[k_results['k'] == optimal_k]['score_separation'].values[0]
            ax6.scatter([optimal_k], [opt_sep], 
                    s=300, marker='*', color=colors_main[i],
                    edgecolors='black', linewidths=2.5, zorder=10)
        
        ax6.set_xlabel('Number of Clusters (k)', fontsize=12)
        ax6.set_ylabel('Score Separation', fontsize=12)
        ax6.set_title('Score Separation vs k (★ = optimal) - MAIN CRITERION', 
                    fontsize=13)
        ax6.legend(loc='best', fontsize=10, framealpha=0.9)
        ax6.grid(False)
        
        plt.suptitle('Encoding Method Comparison (Ranked by Separation)', 
                    fontsize=16, y=0.998)
        
        path = os.path.join(output_path, 'encoding_method_comparison_optimized.png')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close(fig)


    def _plot_all_methods_violin_comparison(self, comparison_df, results, scores, output_path):
        """
        Violin plots - FOCUS ON THE GAP!
        """
        methods = comparison_df['Method'].values
        n_methods = len(methods)
        
        fig, axes = plt.subplots(1, n_methods, figsize=(5*n_methods, 9))
        if n_methods == 1:
            axes = [axes]
        
        for idx, method in enumerate(methods):
            ax = axes[idx]
            
            optimal_k = results[method]['optimal_k']
            labels = results[method]['best_result']['labels']
            
            # Prepare data
            cluster_data = []
            cluster_means = []
            cluster_sizes = []
            
            for cluster_id in range(optimal_k):
                mask = labels == cluster_id
                cluster_scores = scores[mask]
                cluster_data.append(cluster_scores)
                cluster_means.append(cluster_scores.mean())
                cluster_sizes.append(mask.sum())
            
            # Sort by mean score
            sorted_indices = np.argsort(cluster_means)[::-1]
            cluster_data_sorted = [cluster_data[i] for i in sorted_indices]
            cluster_means_sorted = [cluster_means[i] for i in sorted_indices]
            cluster_sizes_sorted = [cluster_sizes[i] for i in sorted_indices]
            
            # Calculate gap
            max_mean = cluster_means_sorted[0]
            min_mean = cluster_means_sorted[-1]
            gap = max_mean - min_mean
            
            # Create violin plot
            positions = np.arange(optimal_k)
            parts = ax.violinplot(cluster_data_sorted, 
                                positions=positions,
                                showmeans=True, 
                                showmedians=False,
                                widths=0.7)
            
            # Color - highlight strongest and weakest
            colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, optimal_k))
            for i, pc in enumerate(parts['bodies']):
                pc.set_facecolor(colors[i])
                pc.set_alpha(0.75)
                
                # Extra thick border for strongest and weakest
                if i == 0 or i == optimal_k - 1:
                    pc.set_edgecolor('black')
                    pc.set_linewidth(3)
                else:
                    pc.set_edgecolor('black')
                    pc.set_linewidth(1.5)
            
            # Mean line
            parts['cmeans'].set_color('red')
            parts['cmeans'].set_linewidth(3)
            
            # Add mean scores
            for i, mean_val in enumerate(cluster_means_sorted):
                # Highlight strongest and weakest
                if i == 0:  # Strongest
                    color = 'darkgreen'
                    bbox_color = 'lightgreen'
                    fontsize = 13
                    label = f'{mean_val:.2f}\n(STRONG)'
                elif i == optimal_k - 1:  # Weakest
                    color = 'darkred'
                    bbox_color = 'lightcoral'
                    fontsize = 13
                    label = f'{mean_val:.2f}\n(WEAK)'
                else:
                    color = 'black'
                    bbox_color = 'white'
                    fontsize = 11
                    label = f'{mean_val:.2f}'
                
                ax.text(i, mean_val + 0.05, label, 
                    ha='center', va='bottom',
                    fontsize=fontsize,
                    color=color,
                    bbox=dict(boxstyle='round,pad=0.3', 
                                facecolor=bbox_color, 
                                edgecolor=color,
                                linewidth=2))
            
            # Cluster sizes
            for i, size in enumerate(cluster_sizes_sorted):
                ax.text(i, -0.05, f'n={size}', 
                    ha='center', va='top',
                    fontsize=9, color='gray')
            
            # Draw ARROW showing the gap!
            if optimal_k >= 2:
                ax.annotate('', 
                        xy=(optimal_k-1, min_mean), 
                        xytext=(0, max_mean),
                        arrowprops=dict(
                            arrowstyle='<->', 
                            color='purple', 
                            linewidth=3,
                            linestyle='--'
                        ))
                
                # Label the gap
                mid_x = (optimal_k - 1) / 2
                mid_y = (max_mean + min_mean) / 2
                ax.text(mid_x, mid_y, f'GAP = {gap:.3f}', 
                    ha='center', va='center',
                    fontsize=14,
                    color='purple',
                    bbox=dict(boxstyle='round,pad=0.5', 
                                facecolor='yellow', 
                                edgecolor='purple',
                                linewidth=3))
            
            # Labels
            ax.set_xticks(positions)
            ax.set_xticklabels([f'C{i}' for i in range(optimal_k)], 
                            fontsize=11)
            ax.set_xlabel('Cluster (sorted: Strong→Weak)', 
                        fontsize=12)
            ax.set_ylabel('Binding Score', fontsize=12)
            
            # Title
            separation = comparison_df[comparison_df['Method'] == method]['Score_Separation'].values[0]
            is_winner = (idx == 0)
            
            title = f"{'🏆 ' if is_winner else ''}{method}\nk={optimal_k}"
            ax.set_title(title, fontsize=13,
                        color='darkgreen' if is_winner else 'black')
            
            ax.set_ylim(-0.05, 1.05)
            ax.grid(False)
            
            # Info box - ✅ רק SEPARATION!
            info_text = f'SEPARATION: {separation:.3f}'
            ax.text(0.98, 0.98, info_text,
                transform=ax.transAxes,
                ha='right', va='top',
                fontsize=12,
                bbox=dict(boxstyle='round,pad=0.6', 
                            facecolor='yellow' if is_winner else 'lightgray', 
                            alpha=0.9,
                            edgecolor='black',
                            linewidth=3 if is_winner else 1.5))
        
        plt.suptitle('METHOD COMPARISON - Focus on Separation\n(Higher gap = Better separation)', 
                    fontsize=15, y=0.98)
        
        plt.tight_layout()
        
        path = os.path.join(output_path, 'all_methods_violin_comparison.png')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close(fig)


    def _plot_cluster_violin(self, cluster_labels, scores, n_clusters, output_path):
        """
        Plot violin plots of binding scores for each cluster (like Paper Panel C).
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Prepare data for violin plot
        cluster_data = []
        cluster_ids = []
        cluster_means = []
        
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            cluster_scores = scores[mask]
            cluster_data.append(cluster_scores)
            cluster_ids.append(f'C{cluster_id}')
            cluster_means.append(cluster_scores.mean())
        
        # Sort by mean score (high to low)
        sorted_indices = np.argsort(cluster_means)[::-1]
        cluster_data_sorted = [cluster_data[i] for i in sorted_indices]
        cluster_ids_sorted = [cluster_ids[i] for i in sorted_indices]
        cluster_means_sorted = [cluster_means[i] for i in sorted_indices]
        
        # Create violin plot
        parts = ax.violinplot(cluster_data_sorted, 
                            positions=range(n_clusters),
                            showmeans=True, 
                            showmedians=True, 
                            widths=0.7)
        
        # Color violins by mean score (gradient)
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, n_clusters))
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(1.5)
        
        # Customize mean/median lines
        parts['cmeans'].set_color('red')
        parts['cmeans'].set_linewidth(2.5)
        parts['cmedians'].set_color('blue')
        parts['cmedians'].set_linewidth(2)
        
        ax.set_xlabel('Cluster (sorted by mean score)', fontsize=12)
        ax.set_ylabel('Primase Binding Score', fontsize=12)
        ax.set_title(f'K-means Clustering (k={n_clusters}) - Score Distributions', 
                    fontsize=14)
        ax.set_xticks(range(n_clusters))
        ax.set_xticklabels(cluster_ids_sorted, fontsize=11)
        ax.set_ylim(0, 1)
        ax.grid(False)
        
        # Add mean score text
        for i, mean_val in enumerate(cluster_means_sorted):
            ax.text(i, 1.02, f'{mean_val:.2f}', ha='center', va='bottom', 
                    fontsize=10)
        
        plt.tight_layout()
        
        path = os.path.join(output_path, f'cluster_violin_k{n_clusters}.png')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved cluster violin plot: {path}")
        plt.close(fig)



    def plot_clusters_on_pca_visualization(self, pca_analyzer, cluster_labels, 
                                        scores, n_clusters=5, encoding_method='', 
                                        output_path=None, transparent_bg=True):
        """
        Visualize clusters on PCA space with blue-red colormap.
        
        Creates a 3D scatter plot showing PCA components colored by binding scores,
        with cluster ellipses overlaid. Saves as SVG with transparent background.
        
        Parameters:
        -----------
        pca_analyzer : PCAAnalyzer
            Fitted PCA analyzer object with X_pca attribute
        cluster_labels : array-like
            Cluster assignments for each sample
        scores : array-like
            Binding scores for each sample
        n_clusters : int, optional
            Number of clusters (default: 5)
        encoding_method : str, optional
            Name of encoding method used (default: '')
        output_path : str, optional
            Directory to save the plot (default: None, uses cluster_analysis/)
        transparent_bg : bool, optional
            If True, saves the figure with a transparent background (default: True)
        """
        from matplotlib.colors import PowerNorm

        if pca_analyzer.X_pca is None:
            raise ValueError("PCA must be fitted first!")
        
        if output_path is None:
            output_path = self._path("cluster_analysis")
            os.makedirs(output_path, exist_ok=True)
        
        # 3D scatter plot
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.grid(False)  # No grid
        
        # Plot with PowerNorm and coolwarm colormap
        # gamma=1.3 makes most values lighter, only high scores (0.45+) are darker
        scatter = ax.scatter(pca_analyzer.X_pca[:, 0], 
                            pca_analyzer.X_pca[:, 1], 
                            pca_analyzer.X_pca[:, 2],
                            c=scores,
                            cmap='coolwarm',
                            s=30, 
                            alpha=0.7,
                            edgecolors='black', 
                            linewidth=0.3,
                            norm=PowerNorm(gamma=1.3, vmin=0, vmax=1))
        
        # Draw ellipses around each cluster
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            cluster_points = pca_analyzer.X_pca[mask, :3]
            
            if len(cluster_points) < 3:
                continue
            
            # Calculate cluster centroid
            centroid = cluster_points.mean(axis=0)
            
            # Calculate covariance matrix
            cov = np.cov(cluster_points.T)
            
            # Draw 2D ellipse projection on PC1-PC2 plane
            cov_2d = cov[:2, :2]
            eigenvalues, eigenvectors = np.linalg.eigh(cov_2d)
            
            # Confidence ellipse (95%)
            confidence = 0.95
            s = chi2.ppf(confidence, df=2)
            
            # Ellipse parameters
            angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
            width = 2 * np.sqrt(s * eigenvalues[0])
            height = 2 * np.sqrt(s * eigenvalues[1])
            
            # Draw ellipse
            theta = np.linspace(0, 2*np.pi, 100)
            ellipse_x = centroid[0] + width/2 * np.cos(theta) * np.cos(np.radians(angle)) - height/2 * np.sin(theta) * np.sin(np.radians(angle))
            ellipse_y = centroid[1] + width/2 * np.cos(theta) * np.sin(np.radians(angle)) + height/2 * np.sin(theta) * np.cos(np.radians(angle))
            ellipse_z = np.full_like(ellipse_x, centroid[2])
            
            ax.plot(ellipse_x, ellipse_y, ellipse_z, 
                color='black', linewidth=2.5, alpha=0.8)
            
            # Add cluster number
            ax.text(centroid[0], centroid[1], centroid[2], 
                f'{cluster_id}',
                fontsize=16,
                color='black',
                ha='center', 
                va='center',
                bbox=dict(boxstyle='circle,pad=0.3', 
                            facecolor='white', 
                            edgecolor='black', 
                            linewidth=2))
        
        # Axis labels WITHOUT percentages
        ax.set_xlabel('PC1', fontsize=11)
        ax.set_ylabel('PC2', fontsize=11)
        ax.set_zlabel('PC3', fontsize=11)
        
        ax.set_title(f'Principal Component Analysis\n(Clusters from {encoding_method} Encoding)', 
                    fontsize=14)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, pad=0.1)
        cbar.set_label('Primase Binding Score', 
                    fontsize=11)
        
        # Legend
        from matplotlib.lines import Line2D
        legend_elements = []
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            mean_score = scores[mask].mean()
            n_seqs = mask.sum()
            legend_elements.append(
                Line2D([0], [0], marker='o', color='w', 
                    markerfacecolor='gray', markersize=8,
                    label=f'Cluster {cluster_id} (n={n_seqs}, score={mean_score:.2f})')
            )
        
        ax.legend(handles=legend_elements, 
                loc='upper left', 
                fontsize=9,
                framealpha=0.9)
        
        plt.tight_layout()
        
        # Always save with k=5 in filename to avoid confusion with optimal k
        filename = f'clusters_on_pca_3d_k5_{encoding_method.lower().replace("+", "_")}.svg'
        path = os.path.join(output_path, filename)
        fig.savefig(path, format='svg', bbox_inches='tight', transparent=transparent_bg)
        print(f"✓ Saved PCA visualization (k=5): {path}")
        
        return fig


    def run_baseline_comparison_flow(self):
        """
        Run baseline model comparison with two feature engineering approaches:
        1. Structural features (from ID: center + background)
        2. Statistical features (from sequences and test results)
        
        Trains 4 models with proper regularization and validation:
        - Linear Regression on structural features
        - Linear Regression on statistical features
        - XGBoost on structural features (with regularization)
        - XGBoost on statistical features (with regularization)
        
        Compares all models and saves results.
        """
        print("=== Starting Baseline Comparison flow ===")
        start_time = time.time()
        filter = CorrelationFilter(verbose=True)

        # Ensure data is loaded
        if self.data is None or self.val_data is None:
            print("DEBUG: Data not loaded yet. Loading data...")
            data, val_data = self.load_data()
            if data is None or val_data is None:
                print("ERROR: Failed to load data. Cannot continue with baseline comparison.")
                return None
        
        try:
            # Create output directory
            output_path = self._path("baseline_comparison")
            os.makedirs(output_path, exist_ok=True)
            
            score_column = self.config.get("score_column", "score")
            
            # Extract target variables
            print("\nDEBUG: Extracting target variables...")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            print(f"DEBUG: Train samples: {len(y_train)}, Val samples: {len(y_val)}")
            print(f"DEBUG: Train score range: [{y_train.min():.4f}, {y_train.max():.4f}]")
            print(f"DEBUG: Val score range: [{y_val.min():.4f}, {y_val.max():.4f}]")
            
            # ===== FEATURE EXTRACTION =====
            print("\n=== Extracting Features ===")
            
            # Extract structural features (no leakage concern - deterministic from ID)
            print("\n1. Extracting structural features from ID...")
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            print(f"SUCCESS: Structural features shape - Train: {X_train_struct.shape}, Val: {X_val_struct.shape}")
            
            filter_results_struct = filter.remove_correlated_features(
                X_train_struct,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_struct_filtered = filter_results_struct['X_filtered']
            X_val_struct_filtered = X_val_struct[filter_results_struct['kept_features']]

            print(f"✓ Filtered: {X_train_struct.shape[1]} → {X_train_struct_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_results_struct['removed_features'])} correlated features")
            # Extract statistical features - CRITICAL: Prevent data leakage!
            print("\n2. Extracting statistical features (PREVENTING DATA LEAKAGE)...")
            
            # TRAIN: Calculate features and get motif list
            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, 
                is_training=True,
                motif_list=None
            )
            print(f"SUCCESS: Extracted {len(train_motifs)} motifs from training data")
            
            # VALIDATION: Use same motifs from training (NO LEAKAGE)
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, 
                is_training=False,
                motif_list=train_motifs  # Use motifs from train!
            )
            print(f"SUCCESS: Statistical features shape - Train: {X_train_stats.shape}, Val: {X_val_stats.shape}")
            
            # Verify no data leakage
            print("\nDEBUG: Verifying no data leakage...")
            print(f"  - Train and Val use same feature columns: {list(X_train_stats.columns) == list(X_val_stats.columns)}")
            print(f"  - Motifs calculated only from train data: ✓")
            
            filter_results_stats = filter.remove_correlated_features(
                X_train_stats,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_stats_filtered = filter_results_stats['X_filtered']
            X_val_stats_filtered = X_val_stats[filter_results_stats['kept_features']]

            print(f"✓ Filtered: {X_train_stats.shape[1]} → {X_train_stats_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_results_stats['removed_features'])} correlated features")

            # Save feature sets
            print("\nDEBUG: Saving feature sets...")
            X_train_struct_filtered.to_csv(os.path.join(output_path, "X_train_structural.csv"), index=False)
            X_val_struct_filtered.to_csv(os.path.join(output_path, "X_val_structural.csv"), index=False)
            X_train_stats_filtered.to_csv(os.path.join(output_path, "X_train_statistical.csv"), index=False)
            X_val_stats_filtered.to_csv(os.path.join(output_path, "X_val_statistical.csv"), index=False)
            y_train.to_csv(os.path.join(output_path, "y_train.csv"), index=False)
            y_val.to_csv(os.path.join(output_path, "y_val.csv"), index=False)
            
            # Save motif list for reproducibility
            with open(os.path.join(output_path, "train_motifs.txt"), 'w') as f:
                f.write('\n'.join(train_motifs))
            print("SUCCESS: Feature sets and motif list saved")
            
            # ===== CORRELATION ANALYSIS =====
            print("\n=== Performing Correlation Analysis ===")
            
            # Correlation for structural features
            print("\n1. Analyzing structural features correlation...")
            struct_corr = X_train_struct_filtered.corrwith(y_train).sort_values(ascending=False)
            struct_corr.to_csv(os.path.join(output_path, "structural_features_correlation.csv"))
            print(f"Top 5 structural features by correlation:\n{struct_corr.head()}")
            print(f"Bottom 5 structural features by correlation:\n{struct_corr.tail()}")
            
            # Correlation for statistical features
            print("\n2. Analyzing statistical features correlation...")
            stats_corr = X_train_stats_filtered.corrwith(y_train).sort_values(ascending=False)
            stats_corr.to_csv(os.path.join(output_path, "statistical_features_correlation.csv"))
            print(f"Top 5 statistical features by correlation:\n{stats_corr.head()}")
            print(f"Bottom 5 statistical features by correlation:\n{stats_corr.tail()}")
            
            # Plot correlation heatmaps
            print("\nDEBUG: Creating correlation heatmaps...")
            fig, axes = plt.subplots(1, 2, figsize=(20, 8))
            
            # Structural features heatmap (show only top 20)
            top_struct = struct_corr.abs().nlargest(20).index
            sns.heatmap(X_train_struct_filtered[top_struct].corr(), annot=False, cmap='coolwarm', 
                    center=0, ax=axes[0], cbar_kws={'label': 'Correlation'})
            axes[0].set_title('Top 20 Structural Features Correlation', fontsize=14)
            
            # Statistical features heatmap
            sns.heatmap(X_train_stats_filtered.corr(), annot=True, cmap='coolwarm', 
                    center=0, ax=axes[1], cbar_kws={'label': 'Correlation'}, fmt='.2f')
            axes[1].set_title('Statistical Features Correlation', fontsize=14)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "feature_correlation_heatmaps.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Correlation heatmaps saved")
            
            # ===== MODEL TRAINING =====
            print("\n=== Training Models with Regularization ===")

            results = []
            trained_models = {}

            models_config = [
                ("Linear Regression", "Structural", self._create_ridge_pipeline(),
                 X_train_struct_filtered, X_val_struct_filtered),
                ("Linear Regression", "Statistical", self._create_ridge_pipeline(),
                 X_train_stats_filtered, X_val_stats_filtered),
                ("XGBoost", "Structural", self._create_xgb_model(),
                 X_train_struct_filtered, X_val_struct_filtered),
                ("XGBoost", "Statistical", self._create_xgb_model(),
                 X_train_stats_filtered, X_val_stats_filtered),
            ]

            for model_name, feature_type, model, X_train, X_val in models_config:
                self._train_model(model, X_train, y_train, X_val, y_val, model_name)
                metrics = self._evaluate_model(
                    model, X_train, y_train, X_val, y_val,
                    model_name=model_name, feature_type=feature_type,
                    save_dir=output_path
                )
                results.append(metrics)
                trained_models[f"{model_name}_{feature_type}"] = model
            
            # ===== FEATURE IMPORTANCE (ALL MODELS) =====
            print("\n" + "="*80)
            print("=== EXTRACTING FEATURE IMPORTANCE FOR ALL MODELS ===")
            print("="*80)
            
            fig, axes = plt.subplots(2, 2, figsize=(22, 18))
            
            for idx, (model_name, feature_type, model, X_train, X_val) in enumerate(models_config):
                print(f"\nFeature Importance: {model_name} - {feature_type}")

                importance_df = self._extract_feature_importance(model, X_train.columns, model_name)
                importance_file = os.path.join(output_path, f"feature_importance_{model_name.replace(' ', '_')}_{feature_type}.csv")
                importance_df.to_csv(importance_file, index=False)
                print(f"  Saved to {importance_file}")
                print(importance_df.head(10).to_string(index=False))
                
                # Plot top 20 features
                ax = axes[idx // 2, idx % 2]
                top_features = importance_df.head(20)
                
                # Create horizontal bar plot
                bars = ax.barh(range(len(top_features)), top_features['importance'], alpha=0.85)
                
                # Color bars based on importance magnitude (viridis colormap)
                colors = plt.cm.viridis(top_features['importance'] / top_features['importance'].max())
                for bar, color in zip(bars, colors):
                    bar.set_color(color)
                
                # Set labels and title
                ax.set_yticks(range(len(top_features)))
                ax.set_yticklabels(top_features['feature'], fontsize=10)
                ax.set_xlabel('Importance', fontsize=12)
                ax.set_title(
                    f'{model_name} - {feature_type} Features\nTop 20 Most Important', 
                    fontsize=13, pad=10
                )
                ax.invert_yaxis()
                ax.grid(False)
                
                # Add importance values on bars
                for i, (feat, imp) in enumerate(zip(top_features['feature'], top_features['importance'])):
                    ax.text(imp, i, f' {imp:.4f}', va='center', fontsize=9)
            
            plt.tight_layout()
            importance_plot_file = os.path.join(output_path, "feature_importance_comparison_all_models.png")
            plt.savefig(importance_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"\n✅ SUCCESS: Feature importance comparison plot saved to:")
            print(f"   {importance_plot_file}")
            
            # ===== RESULTS COMPARISON =====
            print("\n" + "="*80)
            print("=== MODEL COMPARISON RESULTS ===")
            print("="*80)
            
            results_df = pd.DataFrame(results)
            results_df.to_csv(os.path.join(output_path, "model_comparison.csv"), index=False)
            
            # Format output for better readability
            print("\n📊 FULL RESULTS TABLE:")
            print(results_df.to_string(index=False))
            
            # Find best model
            best_idx = results_df['val_r2'].idxmax()
            best_row = results_df.loc[best_idx]
            best_key = f"{best_row['model']}_{best_row['features']}"
            best_model = trained_models[best_key]

            # Save model
            best_filename = f"BEST_model_{best_row['model'].replace(' ', '_')}_{best_row['features']}.pkl"
            with open(os.path.join(output_path, best_filename), 'wb') as f:
                pickle.dump(best_model, f)
            print(f"\n✓ Saved BEST model: {best_filename}")

            print(f"\n🏆 BEST MODEL:")
            print(f"  {best_row['model']} with {best_row['features']} features")
            print(f"  Validation R²: {best_row['val_r2']:.4f}")
            print(f"  Validation RMSE: {best_row['val_rmse']:.4f}")
            print(f"  Overfitting: {best_row['overfitting_status']}")
            
            # ===== VISUALIZATION =====
            print("\n=== Creating Visualizations ===")
            
            # 1. Enhanced metrics comparison
            fig, axes = plt.subplots(3, 3, figsize=(20, 16))
            
            metrics = ['train_rmse', 'val_rmse', 'train_r2', 'val_r2', 'train_mae', 'val_mae', 'r2_gap', 'rmse_ratio']
            metric_labels = ['Train RMSE', 'Val RMSE', 'Train R²', 'Val R²', 'Train MAE', 'Val MAE', 'R² Gap\n(Overfitting)', 'RMSE Ratio\n(Val/Train)']
            
            for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
                if idx >= 8:  # Only 8 metrics
                    break
                
                ax = axes[idx // 3, idx % 3]
                
                models = results_df['model'].unique()
                x_pos = np.arange(len(models))
                width = 0.35
                
                struct_vals = [results_df[(results_df['model'] == m) & (results_df['features'] == 'Structural')][metric].values[0] for m in models]
                stat_vals = [results_df[(results_df['model'] == m) & (results_df['features'] == 'Statistical')][metric].values[0] for m in models]
                
                bars1 = ax.bar(x_pos - width/2, struct_vals, width, label='Structural', alpha=0.8, color='#3498db')
                bars2 = ax.bar(x_pos + width/2, stat_vals, width, label='Statistical', alpha=0.8, color='#e74c3c')
                
                # Add value labels on bars
                for bars in [bars1, bars2]:
                    for bar in bars:
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.3f}',
                            ha='center', va='bottom', fontsize=9)
                
                ax.set_xlabel('Model', fontsize=10)
                ax.set_ylabel(label, fontsize=10)
                ax.set_title(label, fontsize=12)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(models, rotation=15, ha='right')
                ax.legend()
                ax.grid(False)
                
                # Add warning zone for overfitting metrics
                if metric == 'r2_gap':
                    ax.axhline(y=0.15, color='orange', linestyle='--', alpha=0.7, label='High Overfitting Threshold')
                    ax.axhline(y=0.05, color='green', linestyle='--', alpha=0.7, label='Low Overfitting Threshold')
                elif metric == 'rmse_ratio':
                    ax.axhline(y=1.15, color='orange', linestyle='--', alpha=0.7, label='Overfitting Threshold')
                    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.7, label='Perfect Fit')
            
            # Hide extra subplot
            axes[2, 2].axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "metrics_comparison.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Enhanced metrics comparison plot saved")
            
            # 2. Scatter plots: Predicted vs Actual
            fig, axes = plt.subplots(2, 2, figsize=(16, 16))
            axes = axes.ravel()
            
            for idx, (model_name, feature_type, _, X_train, X_val) in enumerate(models_config):
                ax = axes[idx]
                
                # Load predictions
                pred_file = os.path.join(output_path, f"predictions_{model_name.replace(' ', '_')}_{feature_type}.csv")
                pred_df = pd.read_csv(pred_file)
                
                # Scatter plot with color gradient
                scatter = ax.scatter(pred_df['y_true'], pred_df['y_pred'], 
                                alpha=0.5, s=30, c=pred_df['y_true'], cmap='viridis')
                
                # Perfect prediction line
                min_val = min(pred_df['y_true'].min(), pred_df['y_pred'].min())
                max_val = max(pred_df['y_true'].max(), pred_df['y_pred'].max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
                
                # Add residual zone
                ax.fill_between([min_val, max_val], 
                            [min_val - 0.1, max_val - 0.1], 
                            [min_val + 0.1, max_val + 0.1], 
                            alpha=0.1, color='green', label='±0.1 zone')
                
                # Get metrics
                result = results_df[(results_df['model'] == model_name) & (results_df['features'] == feature_type)].iloc[0]
                
                ax.set_xlabel('True Score', fontsize=12)
                ax.set_ylabel('Predicted Score', fontsize=12)
                ax.set_title(
                    f'{model_name} - {feature_type}\n' +
                    f'R²={result["val_r2"]:.4f}, RMSE={result["val_rmse"]:.4f}\n' +
                    f'Overfitting: {result["overfitting_status"]} (Gap={result["r2_gap"]:.3f})',
                    fontsize=11
                )
                ax.legend()
                ax.grid(alpha=0.3)
                plt.colorbar(scatter, ax=ax, label='True Score')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "predictions_scatter.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Predictions scatter plots saved")
            
            # 3. Residual plots
            fig, axes = plt.subplots(2, 2, figsize=(16, 16))
            axes = axes.ravel()
            
            for idx, (model_name, feature_type, _, _, _) in enumerate(models_config):
                ax = axes[idx]
                
                # Load predictions
                pred_file = os.path.join(output_path, f"predictions_{model_name.replace(' ', '_')}_{feature_type}.csv")
                pred_df = pd.read_csv(pred_file)
                
                # Calculate residuals
                residuals = pred_df['y_true'] - pred_df['y_pred']
                
                # Residual plot
                ax.scatter(pred_df['y_pred'], residuals, alpha=0.5, s=30)
                ax.axhline(y=0, color='r', linestyle='--', lw=2)
                ax.axhline(y=residuals.std(), color='orange', linestyle=':', lw=1, label=f'±1 STD ({residuals.std():.3f})')
                ax.axhline(y=-residuals.std(), color='orange', linestyle=':', lw=1)
                
                ax.set_xlabel('Predicted Score', fontsize=12)
                ax.set_ylabel('Residuals (True - Predicted)', fontsize=12)
                ax.set_title(f'{model_name} - {feature_type}\nResidual Analysis', fontsize=12)
                ax.legend()
                ax.grid(alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "residual_plots.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Residual plots saved")
            
            # 4. Feature importance for XGBoost models
            fig, axes = plt.subplots(1, 2, figsize=(20, 8))
            
            for idx, feature_type in enumerate(['Structural', 'Statistical']):
                ax = axes[idx]
                
                importance_file = os.path.join(output_path, f"feature_importance_XGBoost_{feature_type}.csv")
                if os.path.exists(importance_file):
                    importance_df = pd.read_csv(importance_file).head(20)  # Top 20
                    
                    ax.barh(range(len(importance_df)), importance_df['importance'])
                    ax.set_yticks(range(len(importance_df)))
                    ax.set_yticklabels(importance_df['feature'])
                    ax.invert_yaxis()
                    ax.set_xlabel('Importance', fontsize=12)
                    ax.set_title(f'XGBoost - {feature_type}\nTop 20 Features', fontsize=14)
                    ax.grid(False)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "feature_importance.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Feature importance plots saved")
            
            end_time = time.time()
            
            print("\n" + "="*80)
            print(f"=== Baseline Comparison completed in {end_time - start_time:.2f} seconds ===")
            print("="*80)
            print(f"\n📁 All results saved to: {output_path}")
            print("\n📊 Files created:")
            print("  - model_comparison.csv (main results)")
            print("  - X_train_*.csv, X_val_*.csv (feature sets)")
            print("  - predictions_*.csv (model predictions)")
            print("  - feature_importance_*.csv (XGBoost only)")
            print("  - train_motifs.txt (motifs used - for reproducibility)")
            print("  - *.png (visualizations)")
            
            return results_df
            
        except Exception as e:
            print(f"ERROR: Error in Baseline Comparison flow: {e}")
            traceback.print_exc()
            return None



    def run_baseline_comparison_with_cv(self):
        """
        Comprehensive baseline comparison with both CV and holdout validation.
        
        Strategy:
        1. 5-Fold CV on train set (indices 0,1,2) - estimate variance & mean performance
        2. Train on full train set, validate on holdout val (index 3) - model selection
        3. Reserve test set (index 4) for final reporting
        """
        print("=== Starting Baseline Comparison with CV + Holdout ===")
        start_time = time.time()

        filter = CorrelationFilter(verbose=True)
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                return None
        
        try:
            output_path = self._path("baseline_comparison_cv")
            os.makedirs(output_path, exist_ok=True)
            
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            # ===== FEATURE EXTRACTION =====
            print("\n=== Extracting Features ===")
            
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            
            filter_struct_results = filter.remove_correlated_features(
                X_train_struct,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_struct_filtered = filter_struct_results['X_filtered']
            X_val_struct_filtered = X_val_struct[filter_struct_results['kept_features']]

            print(f"✓ Filtered: {X_train_struct.shape[1]} → {X_train_struct_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_struct_results['removed_features'])} correlated features")

            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True, motif_list=None
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )
            
            filter_stats_results = filter.remove_correlated_features(
                X_train_stats,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_stats_filtered = filter_stats_results['X_filtered']
            X_val_stats_filtered = X_val_stats[filter_stats_results['kept_features']]

            # ===== COMBINE FEATURES =====
            print("\n3. Combining Structural + Statistical features...")
            X_train_combined = pd.concat([X_train_struct_filtered, X_train_stats_filtered], axis=1)
            X_val_combined = pd.concat([X_val_struct_filtered, X_val_stats_filtered], axis=1)
            print(f"SUCCESS: Combined features shape - Train: {X_train_combined.shape}, Val: {X_val_combined.shape}")
            print(f"  - Structural: {X_train_struct_filtered.shape[1]} features")
            print(f"  - Statistical: {X_train_stats_filtered.shape[1]} features")
            print(f"  - Total: {X_train_combined.shape[1]} features")
            
            filter_combined_results = filter.remove_correlated_features(
                X_train_combined,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_combined_filtered = filter_combined_results['X_filtered']
            X_val_combined_filtered = X_val_combined[filter_combined_results['kept_features']]

            print(f"✓ Filtered: {X_train_combined.shape[1]} → {X_train_combined_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_combined_results['removed_features'])} correlated features")
            
            # Save feature sets
            print("\nDEBUG: Saving feature sets...")
            X_train_struct_filtered.to_csv(os.path.join(output_path, "X_train_structural.csv"), index=False)
            X_val_struct_filtered.to_csv(os.path.join(output_path, "X_val_structural.csv"), index=False)
            X_train_stats_filtered.to_csv(os.path.join(output_path, "X_train_statistical.csv"), index=False)
            X_val_stats_filtered.to_csv(os.path.join(output_path, "X_val_statistical.csv"), index=False)
            X_train_combined_filtered.to_csv(os.path.join(output_path, "X_train_combined.csv"), index=False)
            X_val_combined_filtered.to_csv(os.path.join(output_path, "X_val_combined.csv"), index=False)
            y_train.to_csv(os.path.join(output_path, "y_train.csv"), index=False)
            y_val.to_csv(os.path.join(output_path, "y_val.csv"), index=False)
            
            # Save motif list for reproducibility
            with open(os.path.join(output_path, "train_motifs.txt"), 'w') as f:
                f.write('\n'.join(train_motifs))
            print("SUCCESS: Feature sets and motif list saved")
            
            # ===== CROSS-VALIDATION SETUP =====
            print("\n" + "="*80)
            print("=== STEP 1: Cross-Validation on Training Set ===")
            print("="*80)
            
            # 5-Fold CV (shuffle for better coverage)
            cv = self._cv_splitter()
            scoring = self._cv_scoring()
            
            # Model configurations
            models_config = [
                ("Linear Regression", "Structural", self._create_ridge_pipeline(),
                 X_train_struct_filtered, X_val_struct_filtered),
                ("Linear Regression", "Statistical", self._create_ridge_pipeline(),
                 X_train_stats_filtered, X_val_stats_filtered),
                ("Linear Regression", "Combined", self._create_ridge_pipeline(),
                 X_train_combined_filtered, X_val_combined_filtered),
                ("XGBoost", "Structural", self._create_xgb_model(),
                 X_train_struct_filtered, X_val_struct_filtered),
                ("XGBoost", "Statistical", self._create_xgb_model(),
                 X_train_stats_filtered, X_val_stats_filtered),
                ("XGBoost", "Combined", self._create_xgb_model(),
                 X_train_combined_filtered, X_val_combined_filtered),
            ]
            
            cv_results = []
            holdout_results = []
            trained_models = {}  # ✅ הוספה - dictionary לשמירת כל המודלים!
            
            for model_name, feature_type, model, X_train, X_val in models_config:
                print(f"\n{'='*60}")
                print(f"Model: {model_name} | Features: {feature_type}")
                print(f"{'='*60}")
                
                # ===== CROSS-VALIDATION =====
                print("\n📊 Running 5-Fold Cross-Validation...")

                # cross_validate() passes no eval_set, and xgboost >= 2 raises
                # "Must have at least 1 validation dataset for early stopping" when
                # early_stopping_rounds is set (it comes from _default_xgb_params).
                # CV folds therefore train the full n_estimators; the holdout fit
                # below keeps early stopping on the validation set as before.
                cv_estimator = model
                if isinstance(model, xgb.XGBRegressor) and \
                        model.get_params().get('early_stopping_rounds') is not None:
                    from sklearn.base import clone
                    cv_estimator = clone(model).set_params(early_stopping_rounds=None)

                cv_scores = cross_validate(
                    estimator=cv_estimator,
                    X=X_train,
                    y=y_train,
                    cv=cv,
                    scoring=scoring,
                    return_train_score=True,
                    n_jobs=-1
                )
                
                # Calculate CV statistics
                cv_train_r2_mean = cv_scores['train_r2'].mean()
                cv_train_r2_std = cv_scores['train_r2'].std()
                cv_val_r2_mean = cv_scores['test_r2'].mean()
                cv_val_r2_std = cv_scores['test_r2'].std()
                
                cv_train_rmse_mean = -cv_scores['train_rmse'].mean()
                cv_train_rmse_std = cv_scores['train_rmse'].std()
                cv_val_rmse_mean = -cv_scores['test_rmse'].mean()
                cv_val_rmse_std = cv_scores['test_rmse'].std()
                
                cv_train_mae_mean = -cv_scores['train_mae'].mean()
                cv_val_mae_mean = -cv_scores['test_mae'].mean()
                
                # Calculate overfitting metrics
                cv_r2_gap = cv_train_r2_mean - cv_val_r2_mean
                cv_stability = cv_val_r2_std  # Lower is better
                
                print(f"\n  📈 CV Results (5 folds):")
                print(f"     Train R²: {cv_train_r2_mean:.4f} ± {cv_train_r2_std:.4f}")
                print(f"     Val R²:   {cv_val_r2_mean:.4f} ± {cv_val_r2_std:.4f}")
                print(f"     Train RMSE: {cv_train_rmse_mean:.4f} ± {cv_train_rmse_std:.4f}")
                print(f"     Val RMSE:   {cv_val_rmse_mean:.4f} ± {cv_val_rmse_std:.4f}")
                print(f"     Train MAE: {cv_train_mae_mean:.4f}")
                print(f"     Val MAE:   {cv_val_mae_mean:.4f}")
                
                print(f"\n  🔍 Stability Analysis:")
                print(f"     R² Gap (Train - Val): {cv_r2_gap:.4f} ", end="")
                if cv_r2_gap > 0.15:
                    print("⚠️  HIGH OVERFITTING!")
                elif cv_r2_gap > 0.05:
                    print("⚠️  Moderate overfitting")
                else:
                    print("✓ Good")
                
                print(f"     Val R² Std Dev: {cv_stability:.4f} ", end="")
                if cv_stability > 0.1:
                    print("⚠️  HIGH VARIANCE - Model is unstable!")
                elif cv_stability > 0.05:
                    print("⚠️  Moderate variance")
                else:
                    print("✓ Stable model")
                
                # Store CV results
                cv_results.append({
                    'model': model_name,
                    'features': feature_type,
                    'cv_train_r2_mean': cv_train_r2_mean,
                    'cv_train_r2_std': cv_train_r2_std,
                    'cv_val_r2_mean': cv_val_r2_mean,
                    'cv_val_r2_std': cv_val_r2_std,
                    'cv_train_rmse_mean': cv_train_rmse_mean,
                    'cv_val_rmse_mean': cv_val_rmse_mean,
                    'cv_train_mae_mean': cv_train_mae_mean,
                    'cv_val_mae_mean': cv_val_mae_mean,
                    'cv_r2_gap': cv_r2_gap,
                    'cv_stability': cv_stability,
                    'cv_status': 'Unstable' if cv_stability > 0.1 else 'Stable'
                })
                
                # ===== HOLDOUT VALIDATION =====
                print(f"\n📊 Holdout Validation (index % 5 == 3)...")
                
                # Train on full train set
                self._train_model(model, X_train, y_train, X_val, y_val, model_name)
                
                # Predict on holdout validation
                y_train_pred = model.predict(X_train)
                y_val_pred = model.predict(X_val)
                
                # Calculate metrics
                holdout_train_r2 = r2_score(y_train, y_train_pred)
                holdout_val_r2 = r2_score(y_val, y_val_pred)
                holdout_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
                holdout_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
                holdout_train_mae = mean_absolute_error(y_train, y_train_pred)
                holdout_val_mae = mean_absolute_error(y_val, y_val_pred)
                
                holdout_r2_gap = holdout_train_r2 - holdout_val_r2
                
                print(f"     Train R²: {holdout_train_r2:.4f}")
                print(f"     Val R²:   {holdout_val_r2:.4f}")
                print(f"     Train RMSE: {holdout_train_rmse:.4f}")
                print(f"     Val RMSE:   {holdout_val_rmse:.4f}")
                print(f"     R² Gap: {holdout_r2_gap:.4f}")
                
                # ===== COMPARE CV vs HOLDOUT =====
                print(f"\n  🔄 CV vs Holdout Comparison:")
                
                r2_diff = abs(holdout_val_r2 - cv_val_r2_mean)
                is_within_2std = r2_diff <= 2 * cv_val_r2_std
                
                print(f"     CV Val R²:      {cv_val_r2_mean:.4f} ± {cv_val_r2_std:.4f}")
                print(f"     Holdout Val R²: {holdout_val_r2:.4f}")
                print(f"     Difference:     {r2_diff:.4f} ", end="")
                
                if is_within_2std:
                    print("✓ Within 2 STD - Consistent!")
                else:
                    print("⚠️  Outside 2 STD - Potential issue!")
                
                # Store holdout results
                holdout_results.append({
                    'model': model_name,
                    'features': feature_type,
                    'holdout_train_r2': holdout_train_r2,
                    'holdout_val_r2': holdout_val_r2,
                    'holdout_train_rmse': holdout_train_rmse,
                    'holdout_val_rmse': holdout_val_rmse,
                    'holdout_train_mae': holdout_train_mae,
                    'holdout_val_mae': holdout_val_mae,
                    'holdout_r2_gap': holdout_r2_gap,
                    'cv_holdout_diff': r2_diff,
                    'is_consistent': is_within_2std
                })
                
                # ✅ שמירת המודל - כל מודל!
                model_filename = f"model_{model_name.replace(' ', '_')}_{feature_type}.pkl"
                model_path = os.path.join(output_path, model_filename)
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                print(f"\n✓ Saved model: {model_filename}")
                
                # ✅ שמירה ב-dictionary
                trained_models[f"{model_name}_{feature_type}"] = model
                
                # Save predictions
                pred_df = pd.DataFrame({
                    'y_true': y_val,
                    'y_pred': y_val_pred
                })
                pred_df.to_csv(
                    os.path.join(output_path, f"predictions_{model_name.replace(' ', '_')}_{feature_type}.csv"),
                    index=False
                )
            
            # ===== FEATURE IMPORTANCE (BEST MODEL ONLY) =====
            print("\n" + "="*80)
            print("=== EXTRACTING FEATURE IMPORTANCE FOR BEST MODEL ===")
            print("="*80)
            
            # Find best model by CV R² (from already-computed results)
            best_cv_idx = max(range(len(cv_results)), key=lambda i: cv_results[i]['cv_val_r2_mean'])
            best_r2 = cv_results[best_cv_idx]['cv_val_r2_mean']
            best_model_name, best_feature_type, best_model, best_X_train, best_X_val = models_config[best_cv_idx]
            
            print(f"\n🏆 BEST MODEL BY CV R²:")
            print(f"   {best_model_name} - {best_feature_type}")
            print(f"   CV R²: {best_r2:.4f}")
            print(f"{'='*60}")
            
            importance_df = self._extract_feature_importance(best_model, best_X_train.columns, best_model_name)
            
            # Save to CSV
            importance_file = os.path.join(output_path, f"feature_importance_BEST_{best_model_name.replace(' ', '_')}_{best_feature_type}.csv")
            importance_df.to_csv(importance_file, index=False)
            print(f"SUCCESS: Saved to {importance_file}")
            
            # Print top 10 features
            print(f"\n🎯 TOP 10 IMPORTANT FEATURES:")
            print(importance_df.head(10).to_string(index=False))
            
            # Plot top 20 features - SINGLE LARGE PLOT
            fig, ax = plt.subplots(figsize=(14, 10))
            
            top_features = importance_df.head(20)
            
            bars = ax.barh(range(len(top_features)), top_features['importance'], alpha=0.85)
            
            colors = plt.cm.viridis(top_features['importance'] / top_features['importance'].max())
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'], fontsize=14)
            ax.set_xlabel('Importance', fontsize=16)
            ax.set_title(
                f'Feature Importance - Best Model\n{best_model_name} - {best_feature_type} (CV R²: {best_r2:.4f})', 
                fontsize=18, pad=15
            )
            ax.invert_yaxis()
            ax.grid(False)
            ax.tick_params(axis='both', which='major', labelsize=13)
            
            for i, (feat, imp) in enumerate(zip(top_features['feature'], top_features['importance'])):
                ax.text(imp, i, f' {imp:.4f}', va='center', fontsize=12)
            
            plt.tight_layout()
            importance_plot_file = os.path.join(output_path, "feature_importance_best_model.svg")
            plt.savefig(importance_plot_file, format='svg', transparent=True, bbox_inches='tight')
            plt.close()
            print(f"\n✅ SUCCESS: Feature importance plot saved to:")
            print(f"   {importance_plot_file}")
            
            # Save all models' importance to CSV
            print("\nSaving all models' feature importance (CSV)...")
            for model_name, feature_type, model, X_train, X_val in models_config:
                imp_df = self._extract_feature_importance(model, X_train.columns, model_name)
                imp_df.to_csv(os.path.join(output_path, f"feature_importance_{model_name.replace(' ', '_')}_{feature_type}.csv"), index=False)
                print(f"  Saved: {model_name} - {feature_type}")
            
            # ===== COMBINED RESULTS =====
            print("\n" + "="*80)
            print("=== COMBINED RESULTS ===")
            print("="*80)
            
            # Merge CV and holdout results
            cv_df = pd.DataFrame(cv_results)
            holdout_df = pd.DataFrame(holdout_results)
            
            combined_df = pd.merge(
                cv_df, holdout_df,
                on=['model', 'features'],
                how='inner'
            )
            
            # Save results
            combined_df.to_csv(os.path.join(output_path, "combined_results.csv"), index=False)
            cv_df.to_csv(os.path.join(output_path, "cv_results.csv"), index=False)
            holdout_df.to_csv(os.path.join(output_path, "holdout_results.csv"), index=False)
            
            print("\n📊 Cross-Validation Results:")
            print(cv_df[['model', 'features', 'cv_val_r2_mean', 'cv_val_r2_std', 'cv_stability', 'cv_status']].to_string(index=False))
            
            print("\n📊 Holdout Validation Results:")
            print(holdout_df[['model', 'features', 'holdout_val_r2', 'holdout_r2_gap', 'is_consistent']].to_string(index=False))
            
            # ✅ Find best models
            best_cv_idx = cv_df['cv_val_r2_mean'].idxmax()
            best_holdout_idx = holdout_df['holdout_val_r2'].idxmax()
            
            print(f"\n🏆 BEST MODEL (by CV):")
            best_cv = cv_df.loc[best_cv_idx]
            print(f"   {best_cv['model']} with {best_cv['features']} features")
            print(f"   CV Val R²: {best_cv['cv_val_r2_mean']:.4f} ± {best_cv['cv_val_r2_std']:.4f}")
            print(f"   Stability: {best_cv['cv_status']}")
            
            # ✅ שמירת המודל הטוב ביותר לפי CV
            best_cv_key = f"{best_cv['model']}_{best_cv['features']}"
            best_cv_model = trained_models[best_cv_key]
            
            best_cv_filename = f"BEST_CV_model_{best_cv['model'].replace(' ', '_')}_{best_cv['features']}.pkl"
            with open(os.path.join(output_path, best_cv_filename), 'wb') as f:
                pickle.dump(best_cv_model, f)
            print(f"   ✓ Saved as: {best_cv_filename}")
            
            print(f"\n🏆 BEST MODEL (by Holdout):")
            best_holdout = holdout_df.loc[best_holdout_idx]
            print(f"   {best_holdout['model']} with {best_holdout['features']} features")
            print(f"   Holdout Val R²: {best_holdout['holdout_val_r2']:.4f}")
            print(f"   Consistent with CV: {best_holdout['is_consistent']}")
            
            # ✅ שמירת המודל הטוב ביותר לפי Holdout
            best_holdout_key = f"{best_holdout['model']}_{best_holdout['features']}"
            best_holdout_model = trained_models[best_holdout_key]
            
            best_holdout_filename = f"BEST_HOLDOUT_model_{best_holdout['model'].replace(' ', '_')}_{best_holdout['features']}.pkl"
            with open(os.path.join(output_path, best_holdout_filename), 'wb') as f:
                pickle.dump(best_holdout_model, f)
            print(f"   ✓ Saved as: {best_holdout_filename}")
            
            # ✅ בונוס - שמירת המודל המומלץ (אם CV ו-Holdout מסכימים)
            if best_cv_key == best_holdout_key:
                print(f"\n🎉 CV and Holdout agree! The winner is:")
                print(f"   {best_cv['model']} with {best_cv['features']} features")
                
                recommended_filename = f"RECOMMENDED_model_{best_cv['model'].replace(' ', '_')}_{best_cv['features']}.pkl"
                with open(os.path.join(output_path, recommended_filename), 'wb') as f:
                    pickle.dump(best_cv_model, f)
                print(f"   ✓ Saved as: {recommended_filename}")
            else:
                print(f"\n⚠️  CV and Holdout disagree:")
                print(f"   CV suggests: {best_cv_key}")
                print(f"   Holdout suggests: {best_holdout_key}")
                print(f"   Both models saved separately")
            
            # ===== VISUALIZATIONS =====
            print("\n=== Creating Visualizations ===")
            
            # 1. CV vs Holdout comparison plot - SIMPLIFIED (only 2 plots with CV Val only)
            fig, axes = plt.subplots(1, 2, figsize=(18, 7))
            
            # R² comparison - CV Val only
            ax = axes[0]
            x = np.arange(len(combined_df))
            width = 0.6
            
            ax.bar(x, combined_df['cv_val_r2_mean'], width, label='CV Val', alpha=0.8, color='steelblue')
            ax.errorbar(x, combined_df['cv_val_r2_mean'], yerr=combined_df['cv_val_r2_std'], 
                    fmt='none', ecolor='black', capsize=5, linewidth=2)
            
            ax.set_xlabel('Model Configuration', fontsize=14)
            ax.set_ylabel('R² Score', fontsize=14)
            ax.set_title('R² Score Comparison (CV Validation)', fontsize=16)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r['model']}\n{r['features']}" 
                            for _, r in combined_df.iterrows()], fontsize=11, rotation=0)
            ax.tick_params(axis='both', which='major', labelsize=12)
            ax.set_ylim(0, max(combined_df['cv_val_r2_mean']) * 1.2)
            ax.grid(False)
            
            # Add value labels on bars
            for i, (val, std) in enumerate(zip(combined_df['cv_val_r2_mean'], combined_df['cv_val_r2_std'])):
                ax.text(i, val + std + 0.02, f'{val:.3f}±{std:.3f}', 
                       ha='center', va='bottom', fontsize=11)
            
            # RMSE comparison - CV Val only
            ax = axes[1]
            ax.bar(x, combined_df['cv_val_rmse_mean'], width, label='CV Val', alpha=0.8, color='coral')
            
            ax.set_xlabel('Model Configuration', fontsize=14)
            ax.set_ylabel('RMSE', fontsize=14)
            ax.set_title('RMSE Comparison (CV Validation)', fontsize=16)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r['model']}\n{r['features']}" 
                            for _, r in combined_df.iterrows()], fontsize=11, rotation=0)
            ax.tick_params(axis='both', which='major', labelsize=12)
            ax.set_ylim(0, max(combined_df['cv_val_rmse_mean']) * 1.2)
            ax.grid(False)
            
            # Add value labels on bars
            for i, val in enumerate(combined_df['cv_val_rmse_mean']):
                ax.text(i, val + 0.005, f'{val:.3f}', 
                       ha='center', va='bottom', fontsize=11)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "cv_vs_holdout_comparison.svg"), 
                       format='svg', transparent=True, bbox_inches='tight')
            plt.close()
            print("SUCCESS: CV comparison plot saved (simplified SVG version with transparent background)")
            
            # 2. Individual fold results (box plots)
            fig, axes = plt.subplots(3, 2, figsize=(16, 18))
            axes = axes.ravel()
            
            for idx, (model_name, feature_type, model, X_train, _) in enumerate(models_config):
                ax = axes[idx]

                # Same as above: no early stopping inside cross_validate (no eval_set).
                fold_estimator = model
                if isinstance(model, xgb.XGBRegressor) and \
                        model.get_params().get('early_stopping_rounds') is not None:
                    from sklearn.base import clone
                    fold_estimator = clone(model).set_params(early_stopping_rounds=None)

                fold_scores = cross_validate(
                    fold_estimator, X_train, y_train,
                    cv=cv,
                    scoring={'r2': 'r2'},
                    return_train_score=True
                )
                
                data_to_plot = [fold_scores['train_r2'], fold_scores['test_r2']]
                bp = ax.boxplot(data_to_plot, labels=['Train', 'Validation'],
                            patch_artist=True, showmeans=True)
                
                colors = ['lightblue', 'lightcoral']
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                
                ax.set_ylabel('R² Score')
                ax.set_title(f'{model_name} - {feature_type}\n5-Fold CV Distribution', 
                            fontsize=11)
                ax.grid(False)
                
                train_mean = fold_scores['train_r2'].mean()
                val_mean = fold_scores['test_r2'].mean()
                val_std = fold_scores['test_r2'].std()
                
                ax.text(1, train_mean, f'{train_mean:.3f}', ha='center', va='bottom')
                ax.text(2, val_mean, f'{val_mean:.3f}±{val_std:.3f}', 
                    ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "cv_fold_distributions.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: CV fold distributions plot saved")
            
            end_time = time.time()
            
            print("\n" + "="*80)
            print(f"=== Baseline Comparison with CV completed in {end_time - start_time:.2f} seconds ===")
            print("="*80)
            print(f"\n📁 Results saved to: {output_path}")
            print("\n📊 Files created:")
            print("  - combined_results.csv, cv_results.csv, holdout_results.csv (metrics)")
            print("  - X_train/X_val_[structural/statistical/combined].csv (feature sets)")
            print("  - predictions_*.csv (model predictions)")
            print("  - feature_importance_*.csv (all 6 models)")
            print("  - model_*.pkl (all 6 trained models)")  # ✅ הוספה!
            print("  - BEST_CV_model_*.pkl (best by cross-validation)")  # ✅ הוספה!
            print("  - BEST_HOLDOUT_model_*.pkl (best by holdout)")  # ✅ הוספה!
            if best_cv_key == best_holdout_key:
                print("  - RECOMMENDED_model_*.pkl (CV and Holdout agree!)")  # ✅ הוספה!
            print("  - train_motifs.txt (motifs used - for reproducibility)")
            print("  - *.png (visualizations)")
            print("\n📊 Models trained and saved (6 total):")
            print("  1. Linear Regression - Structural")
            print("  2. Linear Regression - Statistical")
            print("  3. Linear Regression - Combined")
            print("  4. XGBoost - Structural")
            print("  5. XGBoost - Statistical")
            print("  6. XGBoost - Combined")
            print("\n🏆 Best models saved separately:")
            print(f"  - BEST by CV: {best_cv_key}")
            print(f"  - BEST by Holdout: {best_holdout_key}")
            if best_cv_key == best_holdout_key:
                print(f"  - RECOMMENDED: {best_cv_key} (both agree!)")
            
            return combined_df
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_optuna_tuning(self, n_trials=100, feature_set='combined'):
        """
        Hyperparameter tuning for XGBoost using Optuna with Bayesian optimization.

        Searches over learning_rate, max_depth, n_estimators, subsample,
        colsample_bytree, min_child_weight, gamma, reg_alpha, reg_lambda.
        Uses 5-fold CV on training data, then validates on holdout.

        Parameters:
        -----------
        n_trials : int
            Number of Optuna trials (default: 100)
        feature_set : str
            Which features to use: 'structural', 'statistical', 'combined' (default)
        """
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        print("=" * 80)
        print(f"=== Optuna Hyperparameter Tuning ({n_trials} trials) ===")
        print("=" * 80)
        start_time = time.time()

        filter = CorrelationFilter(verbose=False)
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                return None

        try:
            output_path = self._path("optuna_tuning")
            os.makedirs(output_path, exist_ok=True)

            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column].values
            y_val = self.val_data[score_column].values

            # ===== FEATURE EXTRACTION =====
            print("\n--- Extracting features ---")

            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)

            filter_struct = filter.remove_correlated_features(
                X_train_struct, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_struct_f = filter_struct['X_filtered']
            X_val_struct_f = X_val_struct[filter_struct['kept_features']]

            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True, motif_list=None
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )

            filter_stats = filter.remove_correlated_features(
                X_train_stats, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_stats_f = filter_stats['X_filtered']
            X_val_stats_f = X_val_stats[filter_stats['kept_features']]

            X_train_combined = pd.concat([X_train_struct_f, X_train_stats_f], axis=1)
            X_val_combined = pd.concat([X_val_struct_f, X_val_stats_f], axis=1)

            filter_combined = filter.remove_correlated_features(
                X_train_combined, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_combined_f = filter_combined['X_filtered']
            X_val_combined_f = X_val_combined[filter_combined['kept_features']]

            # Select feature set
            feature_sets = {
                'structural': (X_train_struct_f, X_val_struct_f),
                'statistical': (X_train_stats_f, X_val_stats_f),
                'combined': (X_train_combined_f, X_val_combined_f),
            }
            X_train_sel, X_val_sel = feature_sets[feature_set]
            print(f"Using '{feature_set}' features: {X_train_sel.shape[1]} features")

            # Convert to numpy for speed
            X_tr = X_train_sel.values if hasattr(X_train_sel, 'values') else X_train_sel
            X_va = X_val_sel.values if hasattr(X_val_sel, 'values') else X_val_sel

            # ===== OPTUNA OBJECTIVE =====
            cv = self._cv_splitter()

            def objective(trial):
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                    'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                    'gamma': trial.suggest_float('gamma', 0.0, 1.0),
                    'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                    'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                    'random_state': 42,
                }

                model = xgb.XGBRegressor(**params)
                scores = cross_validate(
                    model, X_tr, y_train, cv=cv,
                    scoring='r2', return_train_score=False, n_jobs=-1
                )
                return scores['test_score'].mean()

            # ===== RUN OPTIMIZATION =====
            print(f"\n--- Running {n_trials} trials ---")
            from src.utils import make_optuna_sampler
            study = optuna.create_study(direction='maximize', sampler=make_optuna_sampler())
            study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

            best_params = study.best_params
            best_cv_r2 = study.best_value

            print(f"\n--- Best trial ---")
            print(f"  CV R²: {best_cv_r2:.6f}")
            print(f"  Parameters:")
            for k, v in best_params.items():
                print(f"    {k}: {v}")

            # ===== TRAIN FINAL MODEL WITH BEST PARAMS =====
            print("\n--- Training final model with best parameters ---")
            best_params['random_state'] = 42
            best_model = xgb.XGBRegressor(**best_params)
            best_model.fit(X_tr, y_train)

            y_train_pred = best_model.predict(X_tr)
            y_val_pred = best_model.predict(X_va)

            train_r2 = r2_score(y_train, y_train_pred)
            val_r2 = r2_score(y_val, y_val_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            val_mae = mean_absolute_error(y_val, y_val_pred)

            print(f"\n  Final model performance:")
            print(f"    Train R²:  {train_r2:.4f}")
            print(f"    Val R²:    {val_r2:.4f}")
            print(f"    Val RMSE:  {val_rmse:.4f}")
            print(f"    Val MAE:   {val_mae:.4f}")
            print(f"    R² gap:    {train_r2 - val_r2:.4f}")

            # Compare with default (no early_stopping for CV compatibility)
            default_params = self._default_xgb_params()
            default_params.pop('early_stopping_rounds', None)
            default_model = xgb.XGBRegressor(**default_params)
            default_cv = cross_validate(
                default_model, X_tr, y_train, cv=cv,
                scoring='r2', return_train_score=False, n_jobs=-1
            )
            default_cv_r2 = default_cv['test_score'].mean()
            default_model.fit(X_tr, y_train)
            default_val_r2 = r2_score(y_val, default_model.predict(X_va))

            improvement_cv = best_cv_r2 - default_cv_r2
            improvement_holdout = val_r2 - default_val_r2

            print(f"\n--- Improvement over default XGBoost ---")
            print(f"  CV R²:      {default_cv_r2:.4f} -> {best_cv_r2:.4f} ({improvement_cv:+.4f})")
            print(f"  Holdout R²: {default_val_r2:.4f} -> {val_r2:.4f} ({improvement_holdout:+.4f})")

            # ===== SAVE RESULTS =====
            # Trial history
            trials_df = study.trials_dataframe()
            trials_df.to_csv(os.path.join(output_path, "optuna_trials.csv"), index=False)

            # Best params
            results_df = pd.DataFrame([{
                'feature_set': feature_set,
                'n_features': X_train_sel.shape[1],
                'n_trials': n_trials,
                'default_cv_r2': default_cv_r2,
                'best_cv_r2': best_cv_r2,
                'best_val_r2': val_r2,
                'best_val_rmse': val_rmse,
                'best_val_mae': val_mae,
                'default_val_r2': default_val_r2,
                'improvement_cv': improvement_cv,
                'improvement_holdout': improvement_holdout,
                **best_params
            }])
            results_df.to_csv(os.path.join(output_path, "best_params.csv"), index=False)

            # Save tuned model
            model_path = os.path.join(output_path, "xgb_optuna_best.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(best_model, f)

            # Save predictions
            pred_df = pd.DataFrame({'y_true': y_val, 'y_pred': y_val_pred})
            pred_df.to_csv(os.path.join(output_path, "predictions_optuna.csv"), index=False)

            # Feature importance
            importance = self._extract_feature_importance(best_model, X_train_sel.columns)
            if importance is not None:
                importance.to_csv(os.path.join(output_path, "feature_importance_optuna.csv"), index=False)

            # Optimization history plot
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))

            # Plot 1: Trial values over time
            trial_values = [t.value for t in study.trials if t.value is not None]
            axes[0].plot(trial_values, 'b.', alpha=0.4, markersize=4)
            # Running best
            running_best = [max(trial_values[:i+1]) for i in range(len(trial_values))]
            axes[0].plot(running_best, 'r-', linewidth=2, label='Best so far')
            axes[0].axhline(default_cv_r2, color='gray', linestyle='--', label=f'Default ({default_cv_r2:.4f})')
            axes[0].set_xlabel('Trial', fontsize=12)
            axes[0].set_ylabel('CV R²', fontsize=12)
            axes[0].set_title('Optuna Optimization History', fontsize=14)
            axes[0].legend()
            axes[0].grid(alpha=0.3)

            # Plot 2: Parameter importance
            try:
                from optuna.importance import get_param_importances
                importances = get_param_importances(study)
                params_sorted = sorted(importances.items(), key=lambda x: x[1], reverse=True)
                names = [p[0] for p in params_sorted]
                values = [p[1] for p in params_sorted]
                axes[1].barh(range(len(names)), values, color='#4ECDC4', edgecolor='black')
                axes[1].set_yticks(range(len(names)))
                axes[1].set_yticklabels(names)
                axes[1].invert_yaxis()
                axes[1].set_xlabel('Importance', fontsize=12)
                axes[1].set_title('Hyperparameter Importance', fontsize=14)
                axes[1].grid(alpha=0.3, axis='x')
            except Exception:
                axes[1].text(0.5, 0.5, 'Parameter importance\nnot available',
                           ha='center', va='center', fontsize=14)

            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "optuna_history.png"), dpi=300, bbox_inches='tight')
            plt.close()

            end_time = time.time()

            print(f"\n{'='*80}")
            print(f"=== Optuna Tuning completed in {end_time - start_time:.1f} seconds ===")
            print(f"{'='*80}")
            print(f"\nResults saved to: {output_path}")
            print(f"  - best_params.csv")
            print(f"  - optuna_trials.csv ({n_trials} trials)")
            print(f"  - xgb_optuna_best.pkl (trained model)")
            print(f"  - predictions_optuna.csv")
            print(f"  - feature_importance_optuna.csv")
            print(f"  - optuna_history.png")

            return results_df

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_model_comparison(self, xgb_params=None):
        """
        Compare XGBoost vs EBM (Explainable Boosting Machine) head-to-head.

        Both models use the same combined features, same CV splits, same holdout.
        EBM is a glass-box GAM from Microsoft's InterpretML — fully interpretable
        without needing SHAP. Also tests LightGBM if available.

        Produces: comparison table, EBM shape plots, per-model predictions.
        """
        start_time = time.time()

        print("=" * 80)
        print("=== MODEL COMPARISON: XGBoost vs EBM vs LightGBM ===")
        print("=" * 80)

        filter = CorrelationFilter(verbose=False)
        if self.data is None or self.val_data is None:
            self.load_data()

        try:
            output_path = self._path("model_comparison")
            os.makedirs(output_path, exist_ok=True)

            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column].values
            y_val = self.val_data[score_column].values

            # ===== FEATURE EXTRACTION (same as optuna/feature_reduction) =====
            print("\n--- Extracting combined features ---")

            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)

            filter_struct = filter.remove_correlated_features(
                X_train_struct, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_struct_f = filter_struct['X_filtered']
            X_val_struct_f = X_val_struct[filter_struct['kept_features']]

            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True, motif_list=None
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )

            filter_stats = filter.remove_correlated_features(
                X_train_stats, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_stats_f = filter_stats['X_filtered']
            X_val_stats_f = X_val_stats[filter_stats['kept_features']]

            X_train_all = pd.concat([X_train_struct_f, X_train_stats_f], axis=1)
            X_val_all = pd.concat([X_val_struct_f, X_val_stats_f], axis=1)

            filter_combined = filter.remove_correlated_features(
                X_train_all, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_all = filter_combined['X_filtered']
            X_val_all = X_val_all[filter_combined['kept_features']]

            feature_names = list(X_train_all.columns)
            print(f"Total features: {len(feature_names)}")

            X_tr = X_train_all.values
            X_va = X_val_all.values
            cv = self._cv_splitter()

            results = []

            # ===== 1. XGBoost (default) =====
            print("\n--- 1. XGBoost (default params) ---")
            xgb_default = self._default_xgb_params()
            xgb_default.pop('early_stopping_rounds', None)
            model_xgb_def = xgb.XGBRegressor(**xgb_default)
            cv_scores = cross_validate(model_xgb_def, X_tr, y_train, cv=cv,
                                       scoring='r2', return_train_score=True, n_jobs=-1)
            model_xgb_def.fit(X_tr, y_train)
            y_pred = model_xgb_def.predict(X_va)
            val_r2 = r2_score(y_val, y_pred)
            train_r2 = r2_score(y_train, model_xgb_def.predict(X_tr))
            results.append({
                'model': 'XGBoost (default)', 'cv_r2': cv_scores['test_score'].mean(),
                'cv_r2_std': cv_scores['test_score'].std(), 'val_r2': val_r2,
                'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred)),
                'train_r2': train_r2, 'overfit_gap': train_r2 - val_r2,
                'n_params': 'default',
            })
            print(f"  CV R²={cv_scores['test_score'].mean():.4f}  Val R²={val_r2:.4f}  Gap={train_r2-val_r2:.4f}")

            # Save predictions
            pd.DataFrame({'y_true': y_val, 'y_pred': y_pred}).to_csv(
                os.path.join(output_path, "pred_xgb_default.csv"), index=False)

            # ===== 2. XGBoost (Optuna-tuned) =====
            if xgb_params is not None:
                print("\n--- 2. XGBoost (Optuna-tuned) ---")
                tuned_params = {**xgb_params, 'random_state': 42}
                model_xgb_tuned = xgb.XGBRegressor(**tuned_params)
                cv_scores = cross_validate(model_xgb_tuned, X_tr, y_train, cv=cv,
                                           scoring='r2', return_train_score=True, n_jobs=-1)
                model_xgb_tuned.fit(X_tr, y_train)
                y_pred = model_xgb_tuned.predict(X_va)
                val_r2 = r2_score(y_val, y_pred)
                train_r2 = r2_score(y_train, model_xgb_tuned.predict(X_tr))
                results.append({
                    'model': 'XGBoost (Optuna)', 'cv_r2': cv_scores['test_score'].mean(),
                    'cv_r2_std': cv_scores['test_score'].std(), 'val_r2': val_r2,
                    'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred)),
                    'train_r2': train_r2, 'overfit_gap': train_r2 - val_r2,
                    'n_params': str(tuned_params),
                })
                print(f"  CV R²={cv_scores['test_score'].mean():.4f}  Val R²={val_r2:.4f}  Gap={train_r2-val_r2:.4f}")
                pd.DataFrame({'y_true': y_val, 'y_pred': y_pred}).to_csv(
                    os.path.join(output_path, "pred_xgb_optuna.csv"), index=False)

            # ===== 3. LightGBM =====
            try:
                import lightgbm as lgb
                print("\n--- 3. LightGBM (default) ---")
                model_lgb = lgb.LGBMRegressor(
                    n_estimators=200, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, random_state=42,
                    verbose=-1, n_jobs=-1
                )
                cv_scores = cross_validate(model_lgb, X_tr, y_train, cv=cv,
                                           scoring='r2', return_train_score=True, n_jobs=-1)
                model_lgb.fit(X_tr, y_train)
                y_pred = model_lgb.predict(X_va)
                val_r2 = r2_score(y_val, y_pred)
                train_r2 = r2_score(y_train, model_lgb.predict(X_tr))
                results.append({
                    'model': 'LightGBM', 'cv_r2': cv_scores['test_score'].mean(),
                    'cv_r2_std': cv_scores['test_score'].std(), 'val_r2': val_r2,
                    'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred)),
                    'train_r2': train_r2, 'overfit_gap': train_r2 - val_r2,
                    'n_params': 'default',
                })
                print(f"  CV R²={cv_scores['test_score'].mean():.4f}  Val R²={val_r2:.4f}  Gap={train_r2-val_r2:.4f}")
                pd.DataFrame({'y_true': y_val, 'y_pred': y_pred}).to_csv(
                    os.path.join(output_path, "pred_lgb.csv"), index=False)
            except ImportError:
                print("\n--- 3. LightGBM: not installed, skipping ---")

            # ===== 4. EBM (Explainable Boosting Machine) — default =====
            print("\n--- 4. EBM (default) ---")
            from interpret.glassbox import ExplainableBoostingRegressor

            model_ebm = ExplainableBoostingRegressor(
                max_bins=256, max_interaction_bins=32,
                interactions=15, outer_bags=8, inner_bags=0,
                learning_rate=0.01, max_rounds=5000,
                min_samples_leaf=2, max_leaves=3,
                random_state=42, n_jobs=-1
            )
            cv_scores = cross_validate(model_ebm, X_train_all, y_train, cv=cv,
                                       scoring='r2', return_train_score=True, n_jobs=-1)
            cv_r2_ebm = cv_scores['test_score'].mean()

            model_ebm_default = ExplainableBoostingRegressor(
                max_bins=256, max_interaction_bins=32,
                interactions=15, outer_bags=8, inner_bags=0,
                learning_rate=0.01, max_rounds=5000,
                min_samples_leaf=2, max_leaves=3,
                random_state=42, n_jobs=-1
            )
            model_ebm_default.fit(X_train_all, y_train)
            y_pred_ebm = model_ebm_default.predict(X_val_all)
            val_r2_ebm = r2_score(y_val, y_pred_ebm)
            train_r2_ebm = r2_score(y_train, model_ebm_default.predict(X_train_all))
            results.append({
                'model': 'EBM (default)', 'cv_r2': cv_r2_ebm,
                'cv_r2_std': cv_scores['test_score'].std(), 'val_r2': val_r2_ebm,
                'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred_ebm)),
                'train_r2': train_r2_ebm, 'overfit_gap': train_r2_ebm - val_r2_ebm,
                'n_params': 'default',
            })
            print(f"  CV R²={cv_r2_ebm:.4f}  Val R²={val_r2_ebm:.4f}  Gap={train_r2_ebm-val_r2_ebm:.4f}")

            # ===== 5. EBM (Optuna-tuned) =====
            print("\n--- 5. EBM Optuna tuning (50 trials) ---")
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)

            def ebm_objective(trial):
                ebm_params = {
                    'max_bins': trial.suggest_int('max_bins', 128, 512),
                    'max_interaction_bins': trial.suggest_int('max_interaction_bins', 16, 64),
                    'interactions': trial.suggest_int('interactions', 0, 30),
                    'outer_bags': trial.suggest_int('outer_bags', 4, 16),
                    'inner_bags': trial.suggest_int('inner_bags', 0, 4),
                    'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.1, log=True),
                    'max_rounds': trial.suggest_int('max_rounds', 3000, 10000),
                    'min_samples_leaf': trial.suggest_int('min_samples_leaf', 2, 10),
                    'max_leaves': trial.suggest_int('max_leaves', 2, 5),
                    'random_state': 42,
                    'n_jobs': -1,
                }
                m = ExplainableBoostingRegressor(**ebm_params)
                scores = cross_validate(m, X_train_all, y_train, cv=cv,
                                       scoring='r2', return_train_score=False, n_jobs=1)
                trial.set_user_attr('cv_r2_std', float(scores['test_score'].std()))
                return scores['test_score'].mean()

            from src.utils import make_optuna_sampler
            study_ebm = optuna.create_study(direction='maximize', sampler=make_optuna_sampler())
            study_ebm.optimize(ebm_objective, n_trials=50, show_progress_bar=True)

            ebm_best_params = study_ebm.best_params
            ebm_best_cv = study_ebm.best_value
            print(f"  Best EBM CV R²: {ebm_best_cv:.4f}")
            print(f"  Best params: {ebm_best_params}")

            # Train final tuned EBM
            ebm_best_params['random_state'] = 42
            ebm_best_params['n_jobs'] = -1
            model_ebm_final = ExplainableBoostingRegressor(**ebm_best_params)
            model_ebm_final.fit(X_train_all, y_train)
            y_pred_ebm_tuned = model_ebm_final.predict(X_val_all)
            val_r2_ebm_tuned = r2_score(y_val, y_pred_ebm_tuned)
            train_r2_ebm_tuned = r2_score(y_train, model_ebm_final.predict(X_train_all))
            results.append({
                'model': 'EBM (Optuna)', 'cv_r2': ebm_best_cv,
                'cv_r2_std': study_ebm.best_trial.user_attrs.get('cv_r2_std', np.nan),
                'val_r2': val_r2_ebm_tuned,
                'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred_ebm_tuned)),
                'train_r2': train_r2_ebm_tuned, 'overfit_gap': train_r2_ebm_tuned - val_r2_ebm_tuned,
                'n_params': str(ebm_best_params),
            })
            print(f"  Val R²={val_r2_ebm_tuned:.4f}  Gap={train_r2_ebm_tuned-val_r2_ebm_tuned:.4f}")

            pd.DataFrame({'y_true': y_val, 'y_pred': y_pred_ebm_tuned}).to_csv(
                os.path.join(output_path, "pred_ebm_tuned.csv"), index=False)

            # Save EBM tuned model and params
            with open(os.path.join(output_path, "ebm_model_tuned.pkl"), 'wb') as f:
                pickle.dump(model_ebm_final, f)
            pd.DataFrame([ebm_best_params]).to_csv(
                os.path.join(output_path, "ebm_best_params.csv"), index=False)

            # Save Optuna trial history
            study_ebm.trials_dataframe().to_csv(
                os.path.join(output_path, "ebm_optuna_trials.csv"), index=False)

            # ===== EBM INTERPRETABILITY PLOTS =====
            print("\n--- EBM Shape Plots (top 15 features) ---")
            ebm_global = model_ebm_final.explain_global()
            term_names = ebm_global.data()['names']
            term_scores = ebm_global.data()['scores']

            # Sort by importance (sum of absolute scores)
            importance_order = sorted(range(len(term_names)),
                                     key=lambda i: np.sum(np.abs(term_scores[i])) if hasattr(term_scores[i], '__len__') else abs(term_scores[i]),
                                     reverse=True)

            # Save EBM feature importance
            ebm_importance = []
            for idx in importance_order:
                name = term_names[idx]
                scores_arr = term_scores[idx]
                imp = np.sum(np.abs(scores_arr)) if hasattr(scores_arr, '__len__') else abs(scores_arr)
                ebm_importance.append({'feature': name, 'importance': imp})
            ebm_imp_df = pd.DataFrame(ebm_importance)
            ebm_imp_df.to_csv(os.path.join(output_path, "ebm_feature_importance.csv"), index=False)

            # Plot top 15 shape functions
            n_plot = min(15, len(term_names))
            fig, axes = plt.subplots(3, 5, figsize=(25, 15))
            axes = axes.flatten()

            for plot_idx in range(n_plot):
                term_idx = importance_order[plot_idx]
                ax = axes[plot_idx]
                name = term_names[term_idx]

                term_data = ebm_global.data(term_idx)
                if 'names' in term_data and hasattr(term_data['scores'], '__len__'):
                    x_vals = term_data['names']
                    y_vals = term_data['scores']
                    if len(x_vals) == len(y_vals):
                        ax.plot(x_vals, y_vals, 'b-', linewidth=2)
                        if 'upper_bounds' in term_data and term_data['upper_bounds'] is not None:
                            ax.fill_between(x_vals, term_data['lower_bounds'],
                                          term_data['upper_bounds'], alpha=0.2, color='blue')
                        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
                    else:
                        ax.bar(range(len(y_vals)), y_vals, color='steelblue')
                else:
                    ax.text(0.5, 0.5, 'interaction', ha='center', va='center')

                ax.set_title(f"{name}", fontsize=10)
                ax.set_ylabel('Score contribution')
                ax.grid(alpha=0.3)

            for idx in range(n_plot, len(axes)):
                axes[idx].set_visible(False)

            plt.suptitle('EBM Shape Functions — How Each Feature Affects Binding Score',
                        fontsize=16, y=1.02)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"ebm_shape_plots.{ext}"),
                           dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved shape plots for top {n_plot} features")

            # ===== COMPARISON SUMMARY =====
            results_df = pd.DataFrame(results)
            results_df.to_csv(os.path.join(output_path, "model_comparison.csv"), index=False)

            print(f"\n{'='*80}")
            print("MODEL COMPARISON RESULTS")
            print(f"{'='*80}")
            print(f"\n{'Model':<25s} {'CV R²':>8s} {'Val R²':>8s} {'RMSE':>8s} {'Gap':>8s}")
            print("-" * 60)
            for _, row in results_df.iterrows():
                print(f"{row['model']:<25s} {row['cv_r2']:>8.4f} {row['val_r2']:>8.4f} {row['val_rmse']:>8.4f} {row['overfit_gap']:>8.4f}")

            best_row = results_df.loc[results_df['val_r2'].idxmax()]
            print(f"\n*** Best model: {best_row['model']} — Val R²={best_row['val_r2']:.4f} ***")

            # ===== COMPARISON PLOT =====
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))

            models = results_df['model'].values
            x_pos = range(len(models))

            # Plot 1: R² comparison
            axes[0].bar([x - 0.15 for x in x_pos], results_df['cv_r2'], width=0.3,
                       label='CV R²', color='#4ECDC4', edgecolor='black')
            axes[0].bar([x + 0.15 for x in x_pos], results_df['val_r2'], width=0.3,
                       label='Val R²', color='#FF6B6B', edgecolor='black')
            axes[0].set_xticks(x_pos)
            axes[0].set_xticklabels(models, rotation=30, ha='right')
            axes[0].set_ylabel('R²', fontsize=12)
            axes[0].set_title('Model R² Comparison', fontsize=14)
            axes[0].legend()
            axes[0].grid(alpha=0.3, axis='y')

            # Plot 2: Overfitting gap
            colors = ['#FF6B6B' if g > 0.15 else '#FFD93D' if g > 0.10 else '#4ECDC4'
                      for g in results_df['overfit_gap']]
            axes[1].bar(x_pos, results_df['overfit_gap'], color=colors, edgecolor='black')
            axes[1].set_xticks(x_pos)
            axes[1].set_xticklabels(models, rotation=30, ha='right')
            axes[1].set_ylabel('Train R² − Val R²', fontsize=12)
            axes[1].set_title('Overfitting Gap (lower = better)', fontsize=14)
            axes[1].grid(alpha=0.3, axis='y')

            # Plot 3: RMSE
            axes[2].bar(x_pos, results_df['val_rmse'], color='#96CEB4', edgecolor='black')
            axes[2].set_xticks(x_pos)
            axes[2].set_xticklabels(models, rotation=30, ha='right')
            axes[2].set_ylabel('Validation RMSE', fontsize=12)
            axes[2].set_title('RMSE Comparison (lower = better)', fontsize=14)
            axes[2].grid(alpha=0.3, axis='y')

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"model_comparison.{ext}"),
                           dpi=300, bbox_inches='tight')
            plt.close()

            end_time = time.time()
            print(f"\n{'='*80}")
            print(f"=== Model Comparison completed in {end_time - start_time:.1f}s ===")
            print(f"{'='*80}")
            print(f"\nResults saved to: {output_path}")

            return results_df

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_final_test(self, xgb_params=None, eval_test=True):
        """
        FINAL held-out TEST evaluation - run ONCE.

        Trains the XGBoost regressor with the locked/validated hyperparameters on the
        TRAIN split, then evaluates on the genuinely untouched TEST split
        (config key 'test_data_path'). The feature pipeline (structural + statistical
        features, correlation filters and motif list fit on TRAIN only, applied to val
        and test) is IDENTICAL to run_model_comparison, so Test R2 is directly
        comparable to the reported VALIDATION R2 (0.7247, the 330-feature baseline).
        That validation figure is not an independent test score: the validation split
        was used for model selection.

        If eval_test=False (--val-only), runs the identical train + feature + model
        pipeline but stops after the Val R2 - a sanity check that the locked model
        reproduces the reported validation figure - WITHOUT ever loading or touching the
        test split. run_pipeline.py ALWAYS uses this mode; eval_test=True is reachable
        only by invoking `mainClass.py --flow final_test` directly, without --val-only,
        which is the single deliberate path to the sealed data.

        Reports: Train R2, 5-fold CV R2 (train), Val R2, and (full mode) TEST
        R2 / RMSE / MAE / MAPE / SMAPE. Saves per-probe predictions + a summary.
        """
        import numpy as np

        # AUTHORIZATION GATE, checked before ANY work. Scoring the reserved split is a
        # one-time, deliberate act: doing it twice, or after seeing the result, turns it into
        # another validation set and destroys its value as an independent estimate.
        # Reproducing the manuscripts never requires it, since every published figure and
        # statistic comes from the training and validation splits. The explicit opt-in keeps
        # any ordinary run, script or pipeline invocation from reaching it by accident.
        if eval_test and os.environ.get("PRIMASE_ALLOW_TEST_EVAL") != "1":
            print("=" * 80)
            print("REFUSING to evaluate the reserved test split.")
            print("=" * 80)
            print("This is not a reproduction step. No manuscript result depends on it,")
            print("and it is valid only ONCE: running it again, or after seeing its")
            print("result, makes it a second validation set.")
            print("")
            print("For the model numbers, use the safe default instead:")
            print("    python mainClass.py --flow final_test --val-only")
            print("")
            print("If this evaluation is genuinely authorized, set the opt-in explicitly:")
            print("    PRIMASE_ALLOW_TEST_EVAL=1 python mainClass.py --flow final_test")
            return None

        start_time = time.time()
        mode = "(VAL SANITY ONLY - test untouched)" if not eval_test else "(FULL: train -> TEST, run once)"
        print("=" * 80)
        print(f"=== FINAL TEST PIPELINE {mode} ===")
        print("=" * 80)

        filter = CorrelationFilter(verbose=False)
        if self.data is None or self.val_data is None:
            self.load_data()

        test_df = None
        if eval_test:
            # AUTHORIZATION GATE. Scoring the reserved split is a one-time, deliberate act.
            # Doing it twice, or after seeing the result, turns it into another validation
            # set and destroys its value as an independent estimate. Reproducing the
            # manuscripts never requires it: every published figure and statistic comes from
            # the training and validation splits. An explicit opt-in is required so that no
            # ordinary run, script or pipeline invocation can reach it by accident.
            test_path = self.config.get("test_data_path")
            if not test_path or not os.path.exists(test_path):
                print(f"ERROR: test_data_path not found in config / on disk: {test_path}")
                return None
            print("AUTHORIZED reserved-split evaluation (PRIMASE_ALLOW_TEST_EVAL=1).")
            test_df = pd.read_csv(test_path)
            print(f"Loaded TEST set: {len(test_df)} probes from {test_path}")
        else:
            print("VAL-ONLY mode: the test split will NOT be loaded or evaluated.")

        try:
            output_path = self._path("final_test")
            os.makedirs(output_path, exist_ok=True)
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column].values
            y_val = self.val_data[score_column].values

            # ===== FEATURE EXTRACTION (identical to run_model_comparison) =====
            print("\n--- Extracting combined features (filters + motifs fit on TRAIN) ---")
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            fs = filter.remove_correlated_features(
                X_train_struct, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False)
            X_train_struct_f = fs['X_filtered']
            X_val_struct_f = X_val_struct[fs['kept_features']]

            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True, motif_list=None)
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs)
            ft = filter.remove_correlated_features(
                X_train_stats, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False)
            X_train_stats_f = ft['X_filtered']
            X_val_stats_f = X_val_stats[ft['kept_features']]

            X_train_all = pd.concat([X_train_struct_f, X_train_stats_f], axis=1)
            X_val_all = pd.concat([X_val_struct_f, X_val_stats_f], axis=1)
            fc = filter.remove_correlated_features(
                X_train_all, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False)
            X_train_all = fc['X_filtered']
            X_val_all = X_val_all[fc['kept_features']]
            feature_names = list(X_train_all.columns)

            # test features use the SAME train-fitted filters + motif list (no leakage)
            X_te = None; y_test = None
            if eval_test:
                y_test = test_df[score_column].values
                X_test_struct = self.extract_structural_features_from_id(test_df)
                X_test_struct_f = X_test_struct[fs['kept_features']]
                X_test_stats, _ = self.extract_statistical_features(
                    test_df, is_training=False, motif_list=train_motifs)
                X_test_stats_f = X_test_stats[ft['kept_features']]
                X_test_all = pd.concat([X_test_struct_f, X_test_stats_f], axis=1)
                X_test_all = X_test_all[fc['kept_features']]
                X_te = X_test_all.values
            print(f"Total features: {len(feature_names)}")

            X_tr, X_va = X_train_all.values, X_val_all.values

            # ===== Train with LOCKED hyperparameters on TRAIN =====
            if xgb_params is None:
                xgb_params = self._default_xgb_params()
                xgb_params.pop('early_stopping_rounds', None)
            tuned = {**xgb_params, 'random_state': 42}
            print("\n--- Training XGBoost (locked params) on TRAIN ---")
            print(f"    params: {tuned}")
            model = xgb.XGBRegressor(**tuned)
            cv = self._cv_splitter()
            cv_scores = cross_validate(model, X_tr, y_train, cv=cv, scoring='r2', n_jobs=-1)
            model.fit(X_tr, y_train)
            val_pred = model.predict(X_va)

            def _metrics(y, p):
                eps = 1e-8
                return (
                    float(r2_score(y, p)),
                    float(np.sqrt(mean_squared_error(y, p))),
                    float(np.mean(np.abs(y - p))),
                    float(np.mean(np.abs((y - p) / np.maximum(np.abs(y), eps))) * 100),
                    float(np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p) + eps)) * 100),
                )

            cv_r2 = float(cv_scores['test_score'].mean()); cv_std = float(cv_scores['test_score'].std())
            train_r2 = float(r2_score(y_train, model.predict(X_tr)))
            v = _metrics(y_val, val_pred)

            print("\n" + "=" * 60)
            print("RESULTS")
            print("=" * 60)
            print(f"  Train R2        : {train_r2:.4f}")
            print(f"  CV R2 (5-fold)  : {cv_r2:.4f} +/- {cv_std:.4f}")
            print(f"  Val  R2         : {v[0]:.4f}   <- should reproduce reported holdout (~0.724)")
            print(f"  Val  RMSE       : {v[1]:.4f}")
            row = {'train_r2': train_r2, 'cv_r2': cv_r2, 'cv_r2_std': cv_std,
                   'val_r2': v[0], 'val_rmse': v[1], 'n_train': len(y_train),
                   'n_val': len(y_val), 'n_features': len(feature_names), 'xgb_params': str(tuned)}
            if eval_test:
                test_pred = model.predict(X_te)
                t = _metrics(y_test, test_pred)
                print(f"  TEST R2         : {t[0]:.4f}   <- FINAL UNBIASED ESTIMATE")
                print(f"  TEST RMSE       : {t[1]:.4f}")
                print(f"  TEST MAE        : {t[2]:.4f}")
                print(f"  TEST MAPE       : {t[3]:.2f}%")
                print(f"  TEST SMAPE      : {t[4]:.2f}%")
                row.update({'test_r2': t[0], 'test_rmse': t[1], 'test_mae': t[2],
                            'test_mape': t[3], 'test_smape': t[4], 'n_test': len(y_test)})
                pd.DataFrame({'y_true': y_test, 'y_pred': test_pred}).to_csv(
                    os.path.join(output_path, "pred_test_final.csv"), index=False)
            tail = f"  n_test={len(y_test)}" if eval_test else "  (test untouched)"
            print(f"  n_train={len(y_train)}  n_val={len(y_val)}{tail}  n_features={len(feature_names)}")
            print("=" * 60)

            summ_name = "final_test_summary.csv" if eval_test else "val_sanity_summary.csv"
            pd.DataFrame([row]).to_csv(os.path.join(output_path, summ_name), index=False)
            print(f"\nSaved to: {output_path}")
            print(f"Done in {time.time() - start_time:.1f}s")
            return pd.DataFrame([row])

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def run_quality_filtered_model(self, quality_threshold=4, compare_to_best=True):
        """
        Train model using only high-quality features based on EDA quality scores.
        
        This function:
        1. Loads feature_quality.csv from 3 EDA directories
        2. Filters features with quality_score >= threshold
        3. Trains XGBoost with selected features
        4. Compares to best baseline/enhanced results
        
        Parameters:
        -----------
        quality_threshold : int or float, default=3
            Minimum quality score to keep feature (0-5 scale)
        compare_to_best : bool, default=True
            If True, load and compare to best previous results
        
        Returns:
        --------
        dict : Results including selected features, scores, and comparisons
        """
        print("=" * 80)
        print("=== Quality-Filtered Model Training ===")
        print("=" * 80)
        start_time = time.time()
        
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                print("ERROR: Failed to load data")
                return None
        
        try:
            output_path = self._path("quality_filtered_model")
            os.makedirs(output_path, exist_ok=True)
            
            # ===== STEP 1: LOAD FEATURE QUALITY SCORES =====
            print("\n" + "=" * 80)
            print("STEP 1: Loading feature quality scores from EDA...")
            print("=" * 80)
            
            eda_base_path = self._path("biological_eda")
            
            feature_quality_files = {
                'enhanced': os.path.join(eda_base_path, "eda_enhanced", "13_feature_quality.csv"),
                'statistical': os.path.join(eda_base_path, "eda_statistical", "13_feature_quality.csv"),
                'structural': os.path.join(eda_base_path, "eda_structural", "13_feature_quality.csv")
            }
            
            all_quality_scores = []
            
            for feature_type, filepath in feature_quality_files.items():
                if os.path.exists(filepath):
                    print(f"✓ Loading {feature_type} quality scores...")
                    df_quality = pd.read_csv(filepath)
                    df_quality['source'] = feature_type
                    all_quality_scores.append(df_quality)
                    print(f"  Found {len(df_quality)} features")
                else:
                    print(f"⚠️  WARNING: {filepath} not found - skipping {feature_type}")
            
            if not all_quality_scores:
                print("ERROR: No quality score files found!")
                return None
            
            # Combine all quality scores
            quality_df = pd.concat(all_quality_scores, ignore_index=True)
            
            print(f"\n📊 Total features with quality scores: {len(quality_df)}")
            print(f"   Enhanced:    {len(quality_df[quality_df['source']=='enhanced'])}")
            print(f"   Statistical: {len(quality_df[quality_df['source']=='statistical'])}")
            print(f"   Structural:  {len(quality_df[quality_df['source']=='structural'])}")
            
            # ===== STEP 2: FILTER BY QUALITY THRESHOLD =====
            print("\n" + "=" * 80)
            print(f"STEP 2: Filtering features with quality_score >= {quality_threshold}...")
            print("=" * 80)
            
            high_quality_features = quality_df[quality_df['quality_score'] >= quality_threshold].copy()
            
            print(f"\n📈 Quality Score Distribution (before filtering):")
            print(quality_df['quality_score'].value_counts().sort_index())
            
            print(f"\n✓ Selected {len(high_quality_features)} high-quality features:")
            print(f"   Threshold: >= {quality_threshold}")
            print(f"   Filtered out: {len(quality_df) - len(high_quality_features)} features")
            print(f"   Retention rate: {len(high_quality_features)/len(quality_df)*100:.1f}%")
            
            print(f"\n📊 Selected features by source:")
            print(high_quality_features['source'].value_counts())
            
            print(f"\n🏆 Top 20 features by quality score:")
            top_features = high_quality_features.nlargest(20, 'quality_score')[
                ['feature', 'quality_score', 'corr_with_score', 'source']
            ]
            print(top_features.to_string(index=False))
            
            # Save selected features
            high_quality_features.to_csv(
                os.path.join(output_path, "selected_high_quality_features.csv"),
                index=False
            )
            
            # ===== STEP 3: EXTRACT SELECTED FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 3: Extracting selected features from data...")
            print("=" * 80)
            
            feature_list = high_quality_features['feature'].tolist()
            
            # Extract all feature types
            print("Extracting structural features...")
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            
            print("Extracting statistical features...")
            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )
            
            print("Extracting enhanced features...")
            X_train_enhanced = self.extract_enhanced_statistical_features(
                self.data, is_training=True
            )
            X_val_enhanced = self.extract_enhanced_statistical_features(
                self.val_data, is_training=False
            )
            
            # Combine all features
            X_train_all = pd.concat([X_train_struct, X_train_stats, X_train_enhanced], axis=1)
            X_val_all = pd.concat([X_val_struct, X_val_stats, X_val_enhanced], axis=1)
            
            # Remove duplicate columns
            X_train_all = X_train_all.loc[:, ~X_train_all.columns.duplicated()]
            X_val_all = X_val_all.loc[:, ~X_val_all.columns.duplicated()]
            
            print(f"\n✓ All features extracted: {X_train_all.shape[1]} features")
            
            available_features = [f for f in feature_list if f in X_train_all.columns]
            missing_features = [f for f in feature_list if f not in X_train_all.columns]

            if missing_features:
                print(f"\n⚠️  WARNING: {len(missing_features)} features not found in data:")
                for feat in missing_features[:10]:
                    print(f"  - {feat}")
                if len(missing_features) > 10:
                    print(f"  ... and {len(missing_features)-10} more")

            # ✨ CRITICAL: Remove duplicates from available_features list!
            print(f"\nDEBUG: Checking for duplicates in available_features...")
            original_count = len(available_features)
            available_features = list(dict.fromkeys(available_features))  # Remove duplicates while preserving order
            duplicates_removed = original_count - len(available_features)

            if duplicates_removed > 0:
                print(f"⚠️  WARNING: Removed {duplicates_removed} duplicate features from list!")
            else:
                print(f"✓ No duplicates found in feature list")

            X_train_quality = X_train_all[available_features]
            X_val_quality = X_val_all[available_features]

            # ✨ DOUBLE CHECK: Verify no duplicate columns in final DataFrame
            print(f"\nDEBUG: Final duplicate check on X_train_quality...")
            duplicate_cols = X_train_quality.columns[X_train_quality.columns.duplicated()].tolist()

            if duplicate_cols:
                print(f"⚠️  CRITICAL: Found {len(duplicate_cols)} duplicate columns in final DataFrame:")
                print(f"  {duplicate_cols[:10]}")
                print(f"  Removing duplicates...")
                X_train_quality = X_train_quality.loc[:, ~X_train_quality.columns.duplicated()]
                X_val_quality = X_val_quality.loc[:, ~X_val_quality.columns.duplicated()]
                print(f"✓ Duplicates removed! New shape: {X_train_quality.shape}")
            else:
                print(f"✓ No duplicate columns in final DataFrame")

            print(f"\n✓ Quality-filtered dataset (VERIFIED NO DUPLICATES):")
            print(f"  Requested: {len(feature_list)} features")
            print(f"  Available (unique): {len(available_features)} features")
            print(f"  Train shape: {X_train_quality.shape}")
            print(f"  Val shape:   {X_val_quality.shape}")            
            # Get target
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            # Save feature sets
            X_train_quality.to_csv(os.path.join(output_path, "X_train_quality.csv"), index=False)
            X_val_quality.to_csv(os.path.join(output_path, "X_val_quality.csv"), index=False)
            
            # ===== STEP 4: TRAIN WITH QUALITY FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 4: Training XGBoost with quality-filtered features...")
            print("=" * 80)

            model = self._create_xgb_model()
            
            # Cross-validation
            cv = self._cv_splitter()
            scoring = self._cv_scoring()
            
            print(f"\nRunning 5-Fold CV with {len(available_features)} quality features...")
            
            cv_scores = cross_validate(
                without_early_stopping(model), X_train_quality, y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                verbose=0
            )
            
            quality_cv_train_r2 = cv_scores['train_r2'].mean()
            quality_cv_val_r2 = cv_scores['test_r2'].mean()
            quality_cv_val_r2_std = cv_scores['test_r2'].std()
            quality_cv_train_rmse = -cv_scores['train_rmse'].mean()
            quality_cv_val_rmse = -cv_scores['test_rmse'].mean()
            quality_cv_train_mae = -cv_scores['train_mae'].mean()
            quality_cv_val_mae = -cv_scores['test_mae'].mean()
            
            print(f"\n📊 Quality-Filtered Model CV Results:")
            print(f"   Train R²:   {quality_cv_train_r2:.4f}")
            print(f"   Val R²:     {quality_cv_val_r2:.4f} ± {quality_cv_val_r2_std:.4f}")
            print(f"   Train RMSE: {quality_cv_train_rmse:.4f}")
            print(f"   Val RMSE:   {quality_cv_val_rmse:.4f}")
            print(f"   Train MAE:  {quality_cv_train_mae:.4f}")
            print(f"   Val MAE:    {quality_cv_val_mae:.4f}")
            
            # ===== STEP 5: HOLDOUT VALIDATION =====
            print("\n" + "=" * 80)
            print("STEP 5: Holdout validation...")
            print("=" * 80)

            self._train_model(model, X_train_quality, y_train, X_val_quality, y_val)
            
            y_train_pred = model.predict(X_train_quality)
            y_val_pred = model.predict(X_val_quality)
            
            quality_holdout_train_r2 = r2_score(y_train, y_train_pred)
            quality_holdout_val_r2 = r2_score(y_val, y_val_pred)
            quality_holdout_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            quality_holdout_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            quality_holdout_train_mae = mean_absolute_error(y_train, y_train_pred)
            quality_holdout_val_mae = mean_absolute_error(y_val, y_val_pred)
            
            print(f"\n📊 Quality-Filtered Model Holdout Results:")
            print(f"   Train R²:   {quality_holdout_train_r2:.4f}")
            print(f"   Val R²:     {quality_holdout_val_r2:.4f}")
            print(f"   Train RMSE: {quality_holdout_train_rmse:.4f}")
            print(f"   Val RMSE:   {quality_holdout_val_rmse:.4f}")
            print(f"   Train MAE:  {quality_holdout_train_mae:.4f}")
            print(f"   Val MAE:    {quality_holdout_val_mae:.4f}")
            
            # Save predictions
            pred_df = pd.DataFrame({
                'y_true': y_val,
                'y_pred': y_val_pred
            })
            pred_df.to_csv(os.path.join(output_path, "predictions_quality.csv"), index=False)
            
            # ===== STEP 6: FEATURE IMPORTANCE =====
            print("\n" + "=" * 80)
            print("STEP 6: Feature importance...")
            print("=" * 80)
            
            importance_df = pd.DataFrame({
                'feature': X_train_quality.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # Merge with quality scores
            importance_df = importance_df.merge(
                high_quality_features[['feature', 'quality_score', 'corr_with_score', 'source']],
                on='feature',
                how='left'
            )
            
            importance_df.to_csv(
                os.path.join(output_path, "feature_importance_quality.csv"),
                index=False
            )
            
            print(f"\n🎯 TOP 20 IMPORTANT FEATURES (Quality Model):")
            print(importance_df.head(20).to_string(index=False))
            
            # ===== STEP 7: COMPARISON TO BEST RESULTS =====
            print("\n" + "=" * 80)
            print("STEP 7: Comparing to previous best results...")
            print("=" * 80)
            
            comparison_rows = []
            
            # Add quality model results
            comparison_rows.append({
                'Model': 'XGBoost - Quality Filtered',
                'Features_Count': len(available_features),
                'Quality_Threshold': f'>= {quality_threshold}',
                'CV_Val_R2': quality_cv_val_r2,
                'CV_Val_R2_Std': quality_cv_val_r2_std,
                'CV_Val_RMSE': quality_cv_val_rmse,
                'Holdout_Val_R2': quality_holdout_val_r2,
                'Holdout_Val_RMSE': quality_holdout_val_rmse
            })
            
            # Try to load previous best results
            if compare_to_best:
                # Try to load baseline comparison
                baseline_path = self._path("baseline_comparison")
                baseline_file = os.path.join(baseline_path, "baseline_comparison_results.csv")
                
                if os.path.exists(baseline_file):
                    print("✓ Loading baseline comparison results...")
                    baseline_df = pd.read_csv(baseline_file)
                    best_baseline_idx = baseline_df['cv_val_r2_mean'].idxmax()
                    best_baseline = baseline_df.loc[best_baseline_idx]
                    
                    comparison_rows.append({
                        'Model': f"{best_baseline['model']} - {best_baseline['features']}",
                        'Features_Count': int(best_baseline.get('n_features', 0)),
                        'Quality_Threshold': 'N/A',
                        'CV_Val_R2': best_baseline['cv_val_r2_mean'],
                        'CV_Val_R2_Std': best_baseline['cv_val_r2_std'],
                        'CV_Val_RMSE': best_baseline['cv_val_rmse_mean'],
                        'Holdout_Val_R2': best_baseline['holdout_val_r2'],
                        'Holdout_Val_RMSE': best_baseline['holdout_val_rmse']
                    })
                    print(f"  Best baseline: {best_baseline['model']} - {best_baseline['features']}")
                
                # Try to load enhanced results
                enhanced_path = self._path("enhanced_best_model")
                enhanced_file = os.path.join(enhanced_path, "baseline_vs_enhanced_comparison.csv")
                
                if os.path.exists(enhanced_file):
                    print("✓ Loading enhanced model results...")
                    enhanced_df = pd.read_csv(enhanced_file)
                    
                    # Add both baseline and enhanced from this file
                    for idx, row in enhanced_df.iterrows():
                        comparison_rows.append({
                            'Model': row['Model'],
                            'Features_Count': int(row['Features_Count']),
                            'Quality_Threshold': 'N/A',
                            'CV_Val_R2': row['CV_Val_R2'],
                            'CV_Val_R2_Std': row['CV_Val_R2_Std'],
                            'CV_Val_RMSE': row['CV_Val_RMSE'],
                            'Holdout_Val_R2': row['Holdout_Val_R2'],
                            'Holdout_Val_RMSE': row['Holdout_Val_RMSE']
                        })
                    print(f"  Loaded {len(enhanced_df)} enhanced results")
            
            comparison_df = pd.DataFrame(comparison_rows)
            comparison_df = comparison_df.sort_values('CV_Val_R2', ascending=False)
            
            comparison_df.to_csv(
                os.path.join(output_path, "quality_vs_all_comparison.csv"),
                index=False
            )
            
            print("\n" + "=" * 80)
            print("📊 COMPREHENSIVE COMPARISON (sorted by CV Val R²):")
            print("=" * 80)
            print(comparison_df.to_string(index=False))
            
            # Find best overall
            best_r2 = comparison_df['CV_Val_R2'].max()
            best_model = comparison_df.loc[comparison_df['CV_Val_R2'].idxmax(), 'Model']
            
            print(f"\n🏆 BEST MODEL OVERALL:")
            print(f"   {best_model}")
            print(f"   CV Val R²: {best_r2:.4f}")
            
            if 'Quality Filtered' in best_model:
                print(f"   🎉 Quality filtering WON!")
            else:
                improvement = quality_cv_val_r2 - best_r2
                print(f"   Quality model: {quality_cv_val_r2:.4f} (Δ = {improvement:+.4f})")
            
            # ===== VISUALIZATION =====
            print("\n" + "=" * 80)
            print("Creating visualizations...")
            print("=" * 80)
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. R² Comparison
            ax = axes[0, 0]
            x = np.arange(len(comparison_df))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, comparison_df['CV_Val_R2'], width, 
                        label='CV Val R²', alpha=0.8)
            ax.errorbar(x - width/2, comparison_df['CV_Val_R2'], 
                    yerr=comparison_df['CV_Val_R2_Std'], 
                    fmt='none', ecolor='black', capsize=5)
            bars2 = ax.bar(x + width/2, comparison_df['Holdout_Val_R2'], width,
                        label='Holdout Val R²', alpha=0.8)
            
            # Highlight quality model
            bars1[0].set_color('green')
            bars1[0].set_alpha(1.0)
            bars2[0].set_color('green')
            bars2[0].set_alpha(1.0)
            
            ax.set_ylabel('R² Score')
            ax.set_title('R² Comparison: Quality-Filtered vs All Models')
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right', fontsize=8)
            ax.legend()
            ax.grid(False)
            
            # 2. Feature Count vs Performance
            ax = axes[0, 1]
            colors = ['green' if 'Quality' in m else 'blue' for m in comparison_df['Model']]
            scatter = ax.scatter(comparison_df['Features_Count'], comparison_df['CV_Val_R2'],
                            s=200, c=colors, alpha=0.7, edgecolors='black', linewidths=2)
            
            for idx, row in comparison_df.iterrows():
                ax.annotate(row['Model'].split(' - ')[-1][:15], 
                        (row['Features_Count'], row['CV_Val_R2']),
                        fontsize=8, ha='center')
            
            ax.set_xlabel('Number of Features')
            ax.set_ylabel('CV Val R²')
            ax.set_title('Feature Count vs Performance\n(Green = Quality Filtered)')
            ax.grid(alpha=0.3)
            
            # 3. Feature importance (top 20)
            ax = axes[1, 0]
            top_imp = importance_df.head(20)
            bars = ax.barh(range(len(top_imp)), top_imp['importance'], alpha=0.85)
            
            # Color by quality score
            colors = plt.cm.RdYlGn(top_imp['quality_score'] / 5)
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            ax.set_yticks(range(len(top_imp)))
            ax.set_yticklabels(top_imp['feature'], fontsize=9)
            ax.set_xlabel('Importance')
            ax.set_title('Top 20 Features (colored by quality score)')
            ax.invert_yaxis()
            ax.grid(False)
            
            # 4. Quality score distribution of selected features
            ax = axes[1, 1]
            quality_counts = high_quality_features['quality_score'].value_counts().sort_index()
            bars = ax.bar(quality_counts.index, quality_counts.values, 
                        color=plt.cm.RdYlGn(quality_counts.index / 5), alpha=0.8)
            
            ax.set_xlabel('Quality Score')
            ax.set_ylabel('Number of Features')
            ax.set_title(f'Distribution of Selected Features (>= {quality_threshold})')
            ax.set_xticks(range(6))
            ax.grid(False)
            
            # Add numbers on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "quality_filtered_comparison.png"), 
                    dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Comparison plot saved")
            
            end_time = time.time()
            
            print("\n" + "=" * 80)
            print(f"=== Quality-Filtered Model completed in {end_time - start_time:.2f} seconds ===")
            print("=" * 80)
            print(f"\n📁 Results saved to: {output_path}")
            
            return {
                'comparison_df': comparison_df,
                'quality_features': high_quality_features,
                'importance_df': importance_df,
                'cv_val_r2': quality_cv_val_r2,
                'holdout_val_r2': quality_holdout_val_r2,
                'n_features': len(available_features)
            }
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None




    def assign_validation_to_clusters(self, verbose=True):
        """
        Assign validation sequences to existing clusters.
        
        Uses the encoding method and K-means model trained on training data.
        
        Returns:
        --------
        np.ndarray : Cluster labels for validation set
        """
        
        print("=" * 80)
        print("=== ASSIGNING VALIDATION TO CLUSTERS ===")
        print("=" * 80)
        
        # Check if already done
        cluster_output = self._path("cluster_analysis")
        val_cluster_file = os.path.join(cluster_output, "validation_cluster_assignments.csv")

        # A cached assignment is reusable only when the SAME fitted objects assigned the
        # SAME sequences. Modification time cannot establish either: a file can be newer
        # than the model and still come from a different fit. So the cache is validated by
        # content and provenance (k-means centres, the scaler's learned parameters, the
        # feature ordering and the sequence set), and its labels are joined to the
        # validation sequences BY SEQUENCE IDENTIFIER, never by row order.
        from src.core.cluster_assignment_cache import (
            validate_cached_assignment, write_assignment)
        from src.analysis.cluster_label_verification import kmer_feature_names

        cached_labels = None
        if os.path.exists(val_cluster_file):
            try:
                with open(os.path.join(cluster_output, 'encoding_method.pkl'), 'rb') as f:
                    _m = pickle.load(f)
                _km_path = os.path.join(cluster_output, f'kmeans_{_m}_model.pkl')
                _sc_path = os.path.join(cluster_output, f'clustering_scaler_{_m}.pkl')
                with open(_km_path, 'rb') as f:
                    _km = pickle.load(f)
                _sc = None
                if os.path.exists(_sc_path):
                    with open(_sc_path, 'rb') as f:
                        _sc = pickle.load(f)
                # Any further fitted transformation (a PCA, for Counts_PCA) must enter the
                # fingerprint too, otherwise a refit PCA would pass unnoticed.
                _transforms = {}
                _pca_path = os.path.join(cluster_output, f'clustering_pca_{_m}.pkl')
                if os.path.exists(_pca_path):
                    with open(_pca_path, 'rb') as f:
                        _transforms['pca'] = pickle.load(f)
            except Exception as exc:
                cached_labels, cache_reason = None, f"cannot load the fitted clustering ({exc})"
            else:
                if getattr(self, 'val_data', None) is None:
                    cache_reason = "validation data is not loaded, so the cache cannot be checked"
                else:
                    cached_labels, cache_reason = validate_cached_assignment(
                        val_cluster_file,
                        self.val_data['Sequence'].values,
                        _sc, _km, kmer_feature_names(),
                        transforms=_transforms,
                    )
        else:
            cache_reason = "no cached validation_cluster_assignments.csv"

        if cached_labels is not None:
            print("VALIDATION CLUSTER CACHE: REUSED "
                  "(provenance and sequence identifiers both match the current clustering)")
            print(f"  {val_cluster_file}")
            print("\n\U0001F4CA Validation cluster distribution:")
            for cluster_id in sorted(np.unique(cached_labels)):
                n = int((cached_labels == cluster_id).sum())
                print(f"  Cluster {cluster_id}: {n:4d} sequences "
                      f"({100 * n / len(cached_labels):5.1f}%)")
            return cached_labels

        print(f"VALIDATION CLUSTER CACHE: RECOMPUTED (rejected: {cache_reason})")
        
        # ===== STEP 1: Load encoding method =====
        print("\n" + "=" * 80)
        print("STEP 1: Loading encoding method...")
        print("=" * 80)
        
        method_file = os.path.join(cluster_output, 'encoding_method.pkl')
        if not os.path.exists(method_file):
            print(f"❌ ERROR: Encoding method not found at {method_file}")
            print("   Please run 'run_pca_clustering_analysis()' first!")
            return None
        
        with open(method_file, 'rb') as f:
            encoding_method = pickle.load(f)
        
        print(f"✓ Encoding method: {encoding_method}")
        
        # ===== STEP 2: Load K-means model =====
        print("\n" + "=" * 80)
        print("STEP 2: Loading K-means model...")
        print("=" * 80)
        
        kmeans_model_file = os.path.join(cluster_output, f'kmeans_{encoding_method}_model.pkl')
        if not os.path.exists(kmeans_model_file):
            print(f"❌ ERROR: K-means model not found at {kmeans_model_file}")
            return None
        
        with open(kmeans_model_file, 'rb') as f:
            kmeans_model = pickle.load(f)
        
        print(f"✓ K-means clusters: {kmeans_model.n_clusters}")
        
        # ===== STEP 3: Load scaler (if needed) =====
        print("\n" + "=" * 80)
        print("STEP 3: Loading scaler (if needed)...")
        print("=" * 80)
        
        scaler = None
        scaler_file = os.path.join(cluster_output, f'clustering_scaler_{encoding_method}.pkl')
        if os.path.exists(scaler_file):
            with open(scaler_file, 'rb') as f:
                scaler = pickle.load(f)
            print(f"✓ Loaded scaler: {type(scaler).__name__}")
        else:
            print(f"  No scaler needed for {encoding_method}")
        
        # ===== STEP 4: Load PCA (if method is Counts_PCA) =====
        pca_model = None
        if encoding_method == 'Counts_PCA':
            print("\n" + "=" * 80)
            print("STEP 4: Loading PCA model for Counts_PCA...")
            print("=" * 80)
            
            pca_file = os.path.join(cluster_output, f'clustering_pca_{encoding_method}.pkl')
            if os.path.exists(pca_file):
                with open(pca_file, 'rb') as f:
                    pca_model = pickle.load(f)
                print(f"✓ Loaded PCA: {pca_model.n_components_} components")
            else:
                print(f"❌ ERROR: PCA not found for Counts_PCA method!")
                return None
        
        # ===== STEP 5: Load k-mer results =====
        print("\n" + "=" * 80)
        print("STEP 5: Loading k-mer structure...")
        print("=" * 80)
        
        pca_output = self._path("pca_analysis")
        kmer_results_file = os.path.join(pca_output, 'kmer_results.pkl')
        
        if not os.path.exists(kmer_results_file):
            print(f"❌ ERROR: K-mer results not found at {kmer_results_file}")
            return None
        
        with open(kmer_results_file, 'rb') as f:
            kmer_results = pickle.load(f)
        
        print(f"✓ K-mer results loaded")
        
        # ===== STEP 6: Get validation sequences =====
        print("\n" + "=" * 80)
        print("STEP 6: Processing validation sequences...")
        print("=" * 80)
        
        if self.val_data is None:
            print("❌ ERROR: Validation data not loaded!")
            return None
        
        val_sequences = self.val_data['Sequence'].values
        val_scores = self.val_data['score'].values
        print(f"📊 Validation: {len(val_sequences)} sequences")
        
        # ===== STEP 7: Assign to clusters =====
        print("\n" + "=" * 80)
        print("STEP 7: Assigning to clusters...")
        print("=" * 80)
        
        cluster_labels_val = assign_sequences_to_clusters(
            sequences=val_sequences,
            kmer_results=kmer_results,
            encoding_method=encoding_method,
            kmeans_model=kmeans_model,
            scaler=scaler,
            pca_model=pca_model,
            verbose=verbose
        )
        
        if cluster_labels_val is None:
            print("❌ ERROR: Failed to assign sequences!")
            return None
        
        # ===== STEP 8: Save results =====
        print("\n" + "=" * 80)
        print("STEP 8: Saving results...")
        print("=" * 80)
        
        try:
            with open(os.path.join(cluster_output, f'clustering_scaler_{encoding_method}.pkl'), 'rb') as f:
                _save_scaler = pickle.load(f)
        except Exception:
            _save_scaler = scaler
        write_assignment(
            val_cluster_file,
            sequences=val_sequences,
            labels=cluster_labels_val,
            scaler=_save_scaler,
            kmeans=kmeans_model,
            feature_names=kmer_feature_names(),
            scores=val_scores,
            transforms=({"pca": pca_model} if pca_model is not None else {}),
            extra={"encoding_method": str(encoding_method),
                   "source": "assign_validation_to_clusters"},
        )
        print(f"✓ Saved: {val_cluster_file}")
        print(f"✓ Saved provenance: {val_cluster_file}.provenance.json")
        
        # Summary
        print("\n" + "=" * 80)
        print("Summary Statistics")
        print("=" * 80)
        
        for cluster_id in sorted(np.unique(cluster_labels_val)):
            mask = (cluster_labels_val == cluster_id)
            cluster_scores = val_scores[mask]
            
            print(f"\nCluster {cluster_id}:")
            print(f"  N sequences: {mask.sum()}")
            print(f"  Mean score:  {cluster_scores.mean():.3f}")
            print(f"  Std score:   {cluster_scores.std():.3f}")
            print(f"  Range: [{cluster_scores.min():.3f}, {cluster_scores.max():.3f}]")
        
        print("\n" + "=" * 80)
        print("✓ Validation cluster assignment complete!")
        print("=" * 80)
        
        return cluster_labels_val


    def run_cluster_aware_training(self, 
                                    use_enhanced_model=True,
                                    use_hyperparameter_tuning=True,  # ← NEW!
                                    param_grid=None,  # ← NEW!
                                    calibration_split=0.2,  # ← NEW!
                                    temperature=2.0,
                                    verbose=True):
        """
        Train cluster-specific models and compare with global model.
        
        Parameters:
        -----------
        use_enhanced_model : bool
            Whether to use enhanced model as baseline
        use_hyperparameter_tuning : bool, default=True
            Whether to tune hyperparameters for each cluster
        param_grid : dict, optional
            Hyperparameter grid for tuning
        calibration_split : float, default=0.2
            Fraction of training data for calibration (0.2 = 20%)
        temperature : float
            Temperature for soft assignments
        verbose : bool
            Print progress
        """
        
        print("=" * 80)
        print("=== CLUSTER-AWARE MODEL TRAINING ===")
        print("=" * 80)
        start_time = time.time()
                
        try:
            # ===== STEP 1: LOAD CLUSTER ASSIGNMENTS (TRAINING) =====
            print("\n" + "=" * 80)
            print("STEP 1: Loading cluster assignments (training data)...")
            print("=" * 80)
            
            cluster_file = self._path("cluster_analysis", "cluster_assignments.csv")
            
            if not os.path.exists(cluster_file):
                print(f"❌ ERROR: Cluster assignments not found at {cluster_file}")
                print("   Please run 'run_pca_clustering_analysis()' first!")
                return None
            
            cluster_df = pd.read_csv(cluster_file)
            n_clusters = cluster_df['Cluster'].nunique()
            
            print(f"✓ Loaded {len(cluster_df)} cluster assignments")
            print(f"  Number of clusters: {n_clusters}")
            
            # ===== STEP 2: ASSIGN VALIDATION TO CLUSTERS =====
            print("\n" + "=" * 80)
            print("STEP 2: Assigning validation sequences to clusters...")
            print("=" * 80)
            
            cluster_labels_val = self.assign_validation_to_clusters(verbose=verbose)
            
            if cluster_labels_val is None:
                print("❌ ERROR: Failed to assign validation to clusters!")
                return None
            
            # ===== STEP 3: LOAD TRAINING DATA =====
            print("\n" + "=" * 80)
            print("STEP 3: Loading training data...")
            print("=" * 80)
            
            if use_enhanced_model:
                model_dir = 'enhanced_best_model'
                model_name = 'enhanced'
            else:
                model_dir = 'baseline_comparison_cv'
                model_name = 'best'
            
            # Load X, y
            X_train_path = self._path(model_dir, 'X_train_combined.csv')
            X_val_path = self._path(model_dir, 'X_val_combined.csv')
            y_train_path = self._path(model_dir, 'y_train.csv')
            y_val_path = self._path(model_dir, 'y_val.csv')
            
            if not all(os.path.exists(p) for p in [X_train_path, X_val_path, y_train_path, y_val_path]):
                print(f"❌ ERROR: Training data not found in {model_dir}/")
                return None
            
            X_train = pd.read_csv(X_train_path).values
            X_val = pd.read_csv(X_val_path).values
            y_train = pd.read_csv(y_train_path).squeeze().values
            y_val = pd.read_csv(y_val_path).squeeze().values
            
            feature_names = pd.read_csv(X_train_path).columns.tolist()
            
            print(f"✓ Loaded data:")
            print(f"  Train: {X_train.shape}")
            print(f"  Val:   {X_val.shape}")
            print(f"  Features: {len(feature_names)}")
            
            # ===== STEP 4: GET TRAINING CLUSTER LABELS =====
            print("\n" + "=" * 80)
            print("STEP 4: Loading training cluster labels...")
            print("=" * 80)
            
            # ✅ cluster_df already contains all training sequences with cluster labels!
            train_sequences = cluster_df['Sequence'].values
            cluster_labels_train = cluster_df['Cluster'].values
            
            print(f"✓ Training data:")
            print(f"  Sequences: {len(train_sequences)}")
            print(f"  Clusters: {len(np.unique(cluster_labels_train))}")
            
            # Verify alignment with X_train
            if len(train_sequences) != len(X_train):
                print(f"⚠️  WARNING: Mismatch in sequence count!")
                print(f"   cluster_df: {len(train_sequences)}")
                print(f"   X_train:    {len(X_train)}")
                
                # Try to match by using self.data if available
                if hasattr(self, 'data') and self.data is not None:
                    print("   Attempting to match using self.data...")
                    
                    # Get sequences from self.data
                    all_sequences = self.data['Sequence'].values
                    
                    # Create mapping
                    seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df['Cluster']))
                    
                    # Match
                    cluster_labels_train = np.array([seq_to_cluster.get(seq, -1) for seq in all_sequences])
                    
                    matched = (cluster_labels_train != -1).sum()
                    print(f"   Matched: {matched}/{len(all_sequences)} ({100*matched/len(all_sequences):.1f}%)")
                    
                    if matched < len(all_sequences) * 0.9:
                        print("   ❌ ERROR: Less than 90% matched!")
                        return None
                else:
                    print("   ❌ ERROR: Cannot resolve mismatch!")
                    return None
            
            print(f"✓ Cluster labels ready for training")      

            # ===== STEP 5: LOAD GLOBAL MODEL =====
            print("\n" + "=" * 80)
            print("STEP 5: Loading global model for comparison...")
            print("=" * 80)

            # Try to find global model
            global_model = None
            model_files = [
                f'model_{model_name}_XGBoost_Combined.pkl',
                'RECOMMENDED_model_XGBoost_Combined.pkl',
                'BEST_CV_model_XGBoost_Combined.pkl',
                f'model_{model_name}_Linear_Regression_Combined.pkl'
            ]

            for model_file in model_files:
                model_path = self._path(model_dir, model_file)
                if os.path.exists(model_path):
                    with open(model_path, 'rb') as f:
                        global_model = pickle.load(f)
                    print(f"✓ Loaded global model: {model_file}")
                    break

            if global_model is None:
                print("❌ ERROR: Could not find global model!")
                return None

            # Get global model predictions and metrics
            y_pred_global_val = global_model.predict(X_val)

            global_r2 = r2_score(y_val, y_pred_global_val)
            global_mse = mean_squared_error(y_val, y_pred_global_val)
            global_rmse = np.sqrt(global_mse)
            global_mae = mean_absolute_error(y_val, y_pred_global_val)

            # MAPE
            y_val_nonzero = y_val != 0
            if y_val_nonzero.sum() > 0:
                global_mape = np.mean(np.abs((y_val[y_val_nonzero] - y_pred_global_val[y_val_nonzero]) / y_val[y_val_nonzero])) * 100
            else:
                global_mape = np.nan

            print(f"\n📊 Global Model Performance:")
            print(f"  R²:   {global_r2:.4f}")
            print(f"  RMSE: {global_rmse:.4f}")
            print(f"  MAE:  {global_mae:.4f}")
            if not np.isnan(global_mape):
                print(f"  MAPE: {global_mape:.2f}%")

            # ===== STEP 6: TRAIN CLUSTER-AWARE MODEL =====
            print("\n" + "=" * 80)
            print("STEP 6: Training cluster-aware models...")
            print("=" * 80)
            
            cluster_model = ClusterAwareModel(n_clusters=n_clusters)
            
            if use_hyperparameter_tuning:
                print("🔍 Using hyperparameter tuning (with inner train/calibration split)")
                print(f"   Calibration split: {calibration_split:.0%}")
                
                if param_grid is None:
                    # Default conservative grid
                    param_grid = {
                        'n_estimators': [20, 40, 60],
                        'max_depth': [2, 3],
                        'learning_rate': [0.03, 0.05],
                        'min_child_weight': [10, 15, 20],
                        'subsample': [0.6, 0.8],
                        'colsample_bytree': [0.6, 0.8],
                        'reg_alpha': [0.5, 1.0],
                        'reg_lambda': [1.0, 2.0, 3.0]
                    }
                
                training_results = cluster_model.fit_with_hyperparameter_tuning(
                    X_train, y_train, cluster_labels_train,
                    X_val, y_val, cluster_labels_val,
                    param_grid=param_grid,
                    calibration_split=calibration_split,
                    verbose=verbose
                )
            else:
                print("⚡ Using default parameters (no hyperparameter tuning)")
                training_results = cluster_model.fit(
                    X_train, y_train, cluster_labels_train,
                    X_val, y_val, cluster_labels_val,
                    verbose=verbose
                )

            # ===== STEP 7:  CENTROIDS =====
            print("\n" + "=" * 80)
            print("STEP 7.5: Evaluating overall performance (hard assignment)...")
            print("=" * 80)

            # Training
            print("\n📊 Training Set:")
            y_pred_train_hard = cluster_model.predict_hard(X_train, cluster_labels_train)
            train_overall_r2 = r2_score(y_train, y_pred_train_hard)
            train_overall_mse = mean_squared_error(y_train, y_pred_train_hard)
            train_overall_rmse = np.sqrt(train_overall_mse)
            train_overall_mae = mean_absolute_error(y_train, y_pred_train_hard)

            # MAPE
            y_train_nonzero = y_train != 0
            if y_train_nonzero.sum() > 0:
                train_overall_mape = np.mean(np.abs((y_train[y_train_nonzero] - y_pred_train_hard[y_train_nonzero]) / y_train[y_train_nonzero])) * 100
            else:
                train_overall_mape = np.nan

            # Kendall's Tau
            train_kendall_tau, train_kendall_p = kendalltau(y_train, y_pred_train_hard)

            print(f"  R²:           {train_overall_r2:.4f}")
            print(f"  RMSE:         {train_overall_rmse:.4f}")
            print(f"  MAE:          {train_overall_mae:.4f}")
            if not np.isnan(train_overall_mape):
                print(f"  MAPE:         {train_overall_mape:.2f}%")
            print(f"  Kendall's τ:  {train_kendall_tau:.4f} (p={train_kendall_p:.2e})")

            # Validation
            print("\n📊 Validation Set:")
            y_pred_val_hard = cluster_model.predict_hard(X_val, cluster_labels_val)
            val_overall_r2 = r2_score(y_val, y_pred_val_hard)
            val_overall_mse = mean_squared_error(y_val, y_pred_val_hard)
            val_overall_rmse = np.sqrt(val_overall_mse)
            val_overall_mae = mean_absolute_error(y_val, y_pred_val_hard)

            # MAPE
            y_val_nonzero = y_val != 0
            if y_val_nonzero.sum() > 0:
                val_overall_mape = np.mean(np.abs((y_val[y_val_nonzero] - y_pred_val_hard[y_val_nonzero]) / y_val[y_val_nonzero])) * 100
            else:
                val_overall_mape = np.nan

            # Kendall's Tau
            val_kendall_tau, val_kendall_p = kendalltau(y_val, y_pred_val_hard)

            print(f"  R²:           {val_overall_r2:.4f}")
            print(f"  RMSE:         {val_overall_rmse:.4f}")
            print(f"  MAE:          {val_overall_mae:.4f}")
            if not np.isnan(val_overall_mape):
                print(f"  MAPE:         {val_overall_mape:.2f}%")
            print(f"  Kendall's τ:  {val_kendall_tau:.4f} (p={val_kendall_p:.2e})")

            # Gap
            gap_overall = train_overall_r2 - val_overall_r2
            print(f"\n📉 Train-Val Gap: {gap_overall:.4f}")

            if gap_overall < 0.10:
                print("  ✅ Excellent generalization!")
            elif gap_overall < 0.20:
                print("  ⚠️  Some overfitting")
            else:
                print("  🚨 Significant overfitting!")

            # Kendall's Tau for global model
            global_kendall_tau, global_kendall_p = kendalltau(y_val, y_pred_global_val)

            # Compare to global
            print(f"\n🌐 Comparison to Global Model:")
            print(f"  Metric          Global       Cluster      Improvement")
            print(f"  {'─'*60}")
            print(f"  R²              {global_r2:.4f}       {val_overall_r2:.4f}       {val_overall_r2 - global_r2:+.4f}")
            print(f"  RMSE            {global_rmse:.4f}       {val_overall_rmse:.4f}       {global_rmse - val_overall_rmse:+.4f}")
            print(f"  MAE             {global_mae:.4f}       {val_overall_mae:.4f}       {global_mae - val_overall_mae:+.4f}")
            if not np.isnan(global_mape) and not np.isnan(val_overall_mape):
                print(f"  MAPE            {global_mape:.2f}%      {val_overall_mape:.2f}%      {global_mape - val_overall_mape:+.2f}%")
            print(f"  Kendall's τ     {global_kendall_tau:.4f}       {val_kendall_tau:.4f}       {val_kendall_tau - global_kendall_tau:+.4f}")

            if val_overall_r2 > global_r2:
                print(f"\n  ✅ Cluster-aware is better!")
            else:
                print(f"\n  ⚠️  Global model is better")

            # ===== STEP 8: SAVE MODELS =====
            print("\n" + "=" * 80)
            print("STEP 8: Saving cluster-aware models...")
            print("=" * 80)

            output_path = self._path("cluster_aware_training")
            os.makedirs(output_path, exist_ok=True)

            cluster_model.save(output_path)

            # Save predictions
            results_df = pd.DataFrame({
                'true_score': y_val,
                'pred_global': y_pred_global_val,
                'pred_cluster_hard': y_pred_val_hard,
                'cluster_id': cluster_labels_val
            })
            results_path = os.path.join(output_path, 'predictions.csv')
            results_df.to_csv(results_path, index=False)
            print(f"✓ Saved predictions to: {results_path}")

            # ===== STEP 9: PLOTS =====
            print("\n" + "=" * 80)
            print("STEP 9: Creating visualizations...")
            print("=" * 80)

            # Simple comparison plot
            ClusterAwareEvaluator.plot_predictions_comparison(
                y_val, y_pred_global_val, y_pred_val_hard,
                global_r2, val_overall_r2,
                output_path
            )

            # Per-cluster analysis (original)
            ClusterAwareEvaluator.plot_cluster_performance(
                y_val, y_pred_global_val, y_pred_val_hard,
                cluster_labels_val,
                output_path
            )

            # Per-cluster analysis (extended) - NEW!
            ClusterAwareEvaluator.plot_cluster_performance_extended(
                y_val, y_pred_global_val, y_pred_val_hard,
                cluster_labels_val,
                output_path
            )

            # Final comparison
            ClusterAwareEvaluator.plot_final_comparison(
                global_metrics={
                    'r2': global_r2,
                    'rmse': global_rmse,
                    'mae': global_mae,
                    'mape': global_mape,
                    'kendall_tau': global_kendall_tau  # NEW!
                },
                cluster_metrics={
                    'val_r2': val_overall_r2,
                    'val_rmse': val_overall_rmse,
                    'val_mae': val_overall_mae,
                    'val_mape': val_overall_mape,
                    'kendall_tau': val_kendall_tau  # NEW!
                },
                output_path=output_path,
                include_mape=False
            )

            print(f"\n✓ Saved plots to: {output_path}/")

            # ===== STEP 10: CLUSTER QUALITY ANALYSIS =====
            print("\n" + "=" * 80)
            print("STEP 10: Analyzing cluster quality...")
            print("=" * 80)

            cluster_quality_df  = ClusterAwareEvaluator.analyze_cluster_quality(
                X_train, y_train, cluster_labels_train,
                X_val, y_val, cluster_labels_val,
                cluster_model,
                feature_names=feature_names,
                output_path=output_path
            )

            # ===== STEP 11: AUTOMATIC CLUSTER IMPROVEMENT =====
            print("\n" + "=" * 80)
            print("STEP 11: Applying automatic improvements...")
            print("=" * 80)

            improvement_plan, improved_models, subclustering_info = ClusterAwareEvaluator.analyze_and_improve_clusters(
                cluster_quality_df=cluster_quality_df,
                X_train=X_train,
                y_train=y_train,
                cluster_labels_train=cluster_labels_train,
                X_val=X_val,
                y_val=y_val,
                cluster_labels_val=cluster_labels_val,
                cluster_model=cluster_model,
                feature_names=feature_names,
                output_path=output_path,
                y_pred_global_val=y_pred_global_val 
            )

            print("\n" + "=" * 80)
            print("✅ CLUSTER IMPROVEMENT COMPLETE!")
            print("=" * 80)


        except Exception as e:
            print(f"❌ ERROR: {e}")
            traceback.print_exc()
            return None


    def run_cluster_weighted_training(self,
                                      xgb_params=None,
                                      extreme_weight=2.0,
                                      n_extreme_per_side=1,
                                      verbose=True):
        """
        Train a SINGLE global XGBoost with sample weights biased toward the
        extreme clusters (highest- and lowest-binding clusters as identified by
        K-means + mean binding score).

        Hypothesis (raised by advisor 2026-05-10): putting more weight on the
        clusters that are most design-relevant (e.g., C0 = lowest binders,
        C4 = highest binders) might improve predictions specifically in those
        regions, which are the ones that matter most for downstream RL design.

        Compared against the baseline XGB_Global trained on the same features
        with uniform weights.

        Parameters
        ----------
        xgb_params : dict, optional
            XGBoost hyperparameters. Defaults to the Optuna best params (R²=0.723).
        extreme_weight : float, default=2.0
            Multiplier for sample weights of probes in extreme clusters.
            (probes in middle clusters get weight = 1.0)
        n_extreme_per_side : int, default=1
            How many clusters to count as "extreme" on each end of the
            mean-binding ranking. n_extreme_per_side=1 means top-1 and bottom-1
            clusters get the high weight; n_extreme_per_side=2 means top-2 and
            bottom-2.
        verbose : bool, default=True

        Returns
        -------
        dict with keys:
          - baseline_metrics : {R², RMSE, MAPE, SMAPE} for uniform-weight model
          - weighted_metrics : same for cluster-weighted model
          - per_cluster_baseline : metrics within each cluster
          - per_cluster_weighted : metrics within each cluster
          - delta_R2 : weighted - baseline
        """
        import time
        import traceback
        import xgboost as xgb
        from sklearn.metrics import r2_score, mean_squared_error
        import matplotlib.pyplot as plt

        start = time.time()
        print("=" * 80)
        print("=== CLUSTER-WEIGHTED XGBOOST (extreme-cluster up-weighting) ===")
        print("=" * 80)

        # Default Optuna best params (same set used throughout the paper)
        if xgb_params is None:
            xgb_params = {
                'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                'min_child_weight': 8, 'gamma': 0.001,
                'reg_alpha': 0.703, 'reg_lambda': 2.02,
                'subsample': 0.785, 'colsample_bytree': 0.758,
                'objective': 'reg:squarederror', 'tree_method': 'hist',
                'random_state': 42, 'n_jobs': -1,
            }

        try:
            output_dir = self._path("cluster_weighted_training")
            os.makedirs(output_dir, exist_ok=True)

            # ------------------------------------------------------------------
            # 1. Load training data + cluster labels
            # ------------------------------------------------------------------
            print("\n[1/5] Loading training data and cluster labels...")
            ebm = self._path('enhanced_best_model')
            X_train = pd.read_csv(os.path.join(ebm, 'X_train_combined.csv')).values
            X_val   = pd.read_csv(os.path.join(ebm, 'X_val_combined.csv')).values
            y_train = pd.read_csv(os.path.join(ebm, 'y_train.csv')).squeeze().values
            y_val   = pd.read_csv(os.path.join(ebm, 'y_val.csv')).squeeze().values
            print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}")

            cluster_csv = self._path("cluster_analysis", "cluster_assignments.csv")
            if not os.path.exists(cluster_csv):
                print(f"  ERROR: {cluster_csv} not found -- run pca_clustering first.")
                return None
            cluster_df = pd.read_csv(cluster_csv)
            print(f"  cluster_assignments: {cluster_df.shape}, {cluster_df['Cluster'].nunique()} clusters")

            # Align cluster labels to X_train via sequence map if length differs,
            # otherwise assume they line up directly.
            if hasattr(self, 'data') and self.data is not None and \
                len(self.data) == len(X_train) and len(self.data) != len(cluster_df):
                seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df['Cluster']))
                cluster_labels_train = np.array(
                    [seq_to_cluster.get(s, -1) for s in self.data['Sequence'].values]
                )
            else:
                cluster_labels_train = cluster_df['Cluster'].values
                if len(cluster_labels_train) != len(X_train):
                    print(f"  ERROR: length mismatch: clusters={len(cluster_labels_train)}, X_train={len(X_train)}")
                    return None

            assigned = (cluster_labels_train != -1).sum()
            if assigned < len(X_train):
                print(f"  WARNING: only {assigned}/{len(X_train)} probes have a cluster -- filtering")
                mask = cluster_labels_train != -1
                X_train = X_train[mask]
                y_train = y_train[mask]
                cluster_labels_train = cluster_labels_train[mask]

            # Validation cluster labels (best-effort; fall back to None if not available)
            try:
                cluster_labels_val = self.assign_validation_to_clusters(verbose=False)
                if cluster_labels_val is None or len(cluster_labels_val) != len(X_val):
                    cluster_labels_val = None
            except Exception:
                cluster_labels_val = None

            # ------------------------------------------------------------------
            # 2. Identify extreme clusters by mean training-binding score
            # ------------------------------------------------------------------
            print("\n[2/5] Ranking clusters by mean training binding score...")
            cluster_means = pd.Series(y_train).groupby(cluster_labels_train).mean().sort_values()
            if verbose:
                print("  Cluster mean binding (sorted, low -> high):")
                for c, m in cluster_means.items():
                    print(f"    C{c}: {m:.4f}  (n = {(cluster_labels_train == c).sum()})")

            low_clusters  = cluster_means.head(n_extreme_per_side).index.tolist()
            high_clusters = cluster_means.tail(n_extreme_per_side).index.tolist()
            extreme_clusters = set(low_clusters + high_clusters)
            print(f"  Extreme clusters (will get weight {extreme_weight}x): "
                  f"low {low_clusters}, high {high_clusters}")

            # ------------------------------------------------------------------
            # 3. Build sample weights
            # ------------------------------------------------------------------
            print("\n[3/5] Building sample weights...")
            sample_weights = np.ones(len(X_train), dtype=float)
            sample_weights[np.isin(cluster_labels_train, list(extreme_clusters))] = extreme_weight
            n_up = (sample_weights == extreme_weight).sum()
            print(f"  Probes upweighted: {n_up} / {len(X_train)} ({100*n_up/len(X_train):.1f}%)")

            # ------------------------------------------------------------------
            # 4. Train baseline + weighted models on identical features/hparams
            # ------------------------------------------------------------------
            print("\n[4/5] Training baseline (uniform weights) and weighted models...")
            model_base = xgb.XGBRegressor(**xgb_params)
            model_base.fit(X_train, y_train)
            pred_base = model_base.predict(X_val)

            model_wgt = xgb.XGBRegressor(**xgb_params)
            model_wgt.fit(X_train, y_train, sample_weight=sample_weights)
            pred_wgt = model_wgt.predict(X_val)

            def _metrics(y_true, y_pred):
                y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
                r2 = r2_score(y_true, y_pred)
                rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
                eps = 1e-8
                mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)
                smape = float(np.mean(2 * np.abs(y_true - y_pred) /
                                      (np.abs(y_true) + np.abs(y_pred) + eps)) * 100)
                return {"R2": r2, "RMSE": rmse, "MAPE": mape, "SMAPE": smape, "n": int(len(y_true))}

            baseline_metrics = _metrics(y_val, pred_base)
            weighted_metrics = _metrics(y_val, pred_wgt)
            delta_R2 = weighted_metrics["R2"] - baseline_metrics["R2"]

            print("\n  Overall holdout metrics:")
            print(f"    {'metric':<8} {'baseline':>10} {'weighted':>10} {'delta':>10}")
            for k in ("R2", "RMSE", "MAPE", "SMAPE"):
                b = baseline_metrics[k]; w = weighted_metrics[k]
                print(f"    {k:<8} {b:>10.4f} {w:>10.4f} {w-b:>+10.4f}")

            # Per-cluster metrics on validation if labels available
            per_cluster_base, per_cluster_wgt = {}, {}
            if cluster_labels_val is not None:
                print("\n  Per-cluster validation R2:")
                print(f"    {'cluster':<8} {'n':>5} {'baseline':>10} {'weighted':>10} {'delta':>10}")
                for c in sorted(np.unique(cluster_labels_val)):
                    mask = cluster_labels_val == c
                    if mask.sum() < 5:
                        continue
                    mb = _metrics(y_val[mask], pred_base[mask])
                    mw = _metrics(y_val[mask], pred_wgt[mask])
                    per_cluster_base[int(c)] = mb
                    per_cluster_wgt[int(c)]  = mw
                    flag = " <- extreme" if c in extreme_clusters else ""
                    print(f"    C{c:<7} {mask.sum():>5} {mb['R2']:>10.4f} "
                          f"{mw['R2']:>10.4f} {mw['R2']-mb['R2']:>+10.4f}{flag}")
            else:
                print("\n  (validation cluster labels unavailable; skipping per-cluster table)")

            # ------------------------------------------------------------------
            # 5. Save outputs and plot
            # ------------------------------------------------------------------
            print("\n[5/5] Saving outputs...")
            summary = pd.DataFrame({
                "metric": ["R2", "RMSE", "MAPE", "SMAPE"],
                "baseline": [baseline_metrics[k] for k in ("R2", "RMSE", "MAPE", "SMAPE")],
                "cluster_weighted": [weighted_metrics[k] for k in ("R2", "RMSE", "MAPE", "SMAPE")],
            })
            summary["delta"] = summary["cluster_weighted"] - summary["baseline"]
            summary.to_csv(os.path.join(output_dir, "metrics_comparison.csv"), index=False)

            if per_cluster_base:
                pc = pd.DataFrame({
                    "cluster": list(per_cluster_base.keys()),
                    "n_val": [per_cluster_base[c]["n"] for c in per_cluster_base],
                    "is_extreme": [c in extreme_clusters for c in per_cluster_base],
                    "R2_baseline": [per_cluster_base[c]["R2"] for c in per_cluster_base],
                    "R2_weighted": [per_cluster_wgt[c]["R2"]  for c in per_cluster_base],
                })
                pc["delta_R2"] = pc["R2_weighted"] - pc["R2_baseline"]
                pc.to_csv(os.path.join(output_dir, "per_cluster_R2.csv"), index=False)

                # Bar plot of per-cluster delta R^2
                fig, ax = plt.subplots(figsize=(8, 4.5))
                pc_sorted = pc.sort_values("cluster")
                colors = ["#C0392B" if x else "#888" for x in pc_sorted["is_extreme"]]
                ax.bar(pc_sorted["cluster"].astype(str), pc_sorted["delta_R2"],
                       color=colors, edgecolor="black")
                ax.axhline(0, color="black", lw=0.8)
                ax.set_xlabel("Cluster")
                ax.set_ylabel("delta R^2  (weighted - baseline)")
                ax.set_title(f"Per-cluster delta R^2 from extreme-cluster up-weighting "
                             f"(extreme_weight = {extreme_weight}x)")
                from matplotlib.patches import Patch
                ax.legend(handles=[Patch(facecolor="#C0392B", label="extreme cluster (upweighted)"),
                                   Patch(facecolor="#888", label="middle cluster")],
                          loc="best", fontsize=9)
                ax.grid(axis="y", alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, "per_cluster_delta_R2.png"), dpi=160)
                plt.close()

            # Reproducibility log
            with open(os.path.join(output_dir, "config.txt"), "w") as f:
                f.write(f"extreme_weight = {extreme_weight}\n")
                f.write(f"n_extreme_per_side = {n_extreme_per_side}\n")
                f.write(f"low_clusters = {low_clusters}\n")
                f.write(f"high_clusters = {high_clusters}\n")
                f.write(f"xgb_params = {xgb_params}\n")
                f.write(f"\nbaseline_metrics = {baseline_metrics}\n")
                f.write(f"weighted_metrics = {weighted_metrics}\n")
                f.write(f"delta_R2 = {delta_R2:+.6f}\n")

            elapsed = time.time() - start
            print(f"\nDone in {elapsed:.1f}s. Outputs in {output_dir}")
            print(f"  Headline:  R^2  baseline = {baseline_metrics['R2']:.4f}  "
                  f"->  weighted = {weighted_metrics['R2']:.4f}  (delta = {delta_R2:+.4f})")

            return {
                "baseline_metrics": baseline_metrics,
                "weighted_metrics": weighted_metrics,
                "per_cluster_baseline": per_cluster_base,
                "per_cluster_weighted": per_cluster_wgt,
                "delta_R2": delta_R2,
                "extreme_clusters": list(extreme_clusters),
            }

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_cluster_id_feature_training(self,
                                        xgb_params=None,
                                        encoding="onehot",
                                        verbose=True):
        """
        Train XGBoost with the cluster assignment injected as an explicit feature
        (one-hot or ordinal-by-mean-binding), and compare against the baseline
        XGB_Global trained on the same X without the cluster columns.

        Hypothesis (raised by advisor 2026-05-10, follow-up to cluster_weighted):
        the global model currently has to re-learn cluster structure from k-mer
        co-occurrence. Making cluster membership explicit lets the tree splits
        use it directly and may improve the hard-to-fit middle clusters
        (C3 R^2 = 0.37, C4 R^2 = 0.43).

        Parameters
        ----------
        xgb_params : dict, optional
            Defaults to the Optuna best params (R^2 = 0.723 baseline).
        encoding : str, default="onehot"
            "onehot"  -> 8 binary columns (one per cluster)
            "ordinal" -> 1 column with clusters ranked by mean training binding
        verbose : bool, default=True

        Returns
        -------
        dict with baseline_metrics, augmented_metrics, per_cluster R^2 dicts,
        and delta_R2.
        """
        import time
        import traceback
        import xgboost as xgb
        from sklearn.metrics import r2_score, mean_squared_error
        import matplotlib.pyplot as plt

        start = time.time()
        print("=" * 80)
        print(f"=== CLUSTER-ID FEATURE XGBOOST (encoding = {encoding}) ===")
        print("=" * 80)

        if xgb_params is None:
            xgb_params = {
                'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                'min_child_weight': 8, 'gamma': 0.001,
                'reg_alpha': 0.703, 'reg_lambda': 2.02,
                'subsample': 0.785, 'colsample_bytree': 0.758,
                'objective': 'reg:squarederror', 'tree_method': 'hist',
                'random_state': 42, 'n_jobs': -1,
            }

        try:
            # one sub-folder per encoding, so the onehot and ordinal runs do not overwrite each other
            output_dir = self._path("cluster_id_feature_training", str(encoding))
            os.makedirs(output_dir, exist_ok=True)

            # ------------------------------------------------------------------
            # 1. Load training data + cluster labels (mirrors cluster_weighted)
            # ------------------------------------------------------------------
            print("\n[1/5] Loading training data and cluster labels...")
            ebm = self._path('enhanced_best_model')
            X_train = pd.read_csv(os.path.join(ebm, 'X_train_combined.csv')).values
            X_val   = pd.read_csv(os.path.join(ebm, 'X_val_combined.csv')).values
            y_train = pd.read_csv(os.path.join(ebm, 'y_train.csv')).squeeze().values
            y_val   = pd.read_csv(os.path.join(ebm, 'y_val.csv')).squeeze().values
            print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}")

            cluster_csv = self._path("cluster_analysis", "cluster_assignments.csv")
            if not os.path.exists(cluster_csv):
                print(f"  ERROR: {cluster_csv} not found -- run pca_clustering first.")
                return None
            cluster_df = pd.read_csv(cluster_csv)

            if hasattr(self, 'data') and self.data is not None and \
                len(self.data) == len(X_train) and len(self.data) != len(cluster_df):
                seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df['Cluster']))
                cluster_labels_train = np.array(
                    [seq_to_cluster.get(s, -1) for s in self.data['Sequence'].values]
                )
            else:
                cluster_labels_train = cluster_df['Cluster'].values
                if len(cluster_labels_train) != len(X_train):
                    print(f"  ERROR: length mismatch: clusters={len(cluster_labels_train)}, "
                          f"X_train={len(X_train)}")
                    return None

            if (cluster_labels_train == -1).any():
                mask = cluster_labels_train != -1
                X_train = X_train[mask]
                y_train = y_train[mask]
                cluster_labels_train = cluster_labels_train[mask]
                print(f"  Filtered to {len(X_train)} probes with valid cluster labels")

            # Validation cluster labels are required for this flow
            cluster_labels_val = self.assign_validation_to_clusters(verbose=False)
            if cluster_labels_val is None or len(cluster_labels_val) != len(X_val):
                print("  ERROR: could not assign validation probes to clusters.")
                return None

            n_clusters = int(max(cluster_labels_train.max(), cluster_labels_val.max())) + 1
            print(f"  Clusters: {n_clusters} (train + val both labelled)")

            # ------------------------------------------------------------------
            # 2. Build cluster feature(s)
            # ------------------------------------------------------------------
            print(f"\n[2/5] Building cluster features (encoding = {encoding})...")
            if encoding == "onehot":
                cf_train = np.zeros((len(X_train), n_clusters), dtype=np.float32)
                cf_train[np.arange(len(X_train)), cluster_labels_train] = 1.0
                cf_val = np.zeros((len(X_val), n_clusters), dtype=np.float32)
                cf_val[np.arange(len(X_val)), cluster_labels_val] = 1.0
                added_feature_names = [f"cluster_{i}" for i in range(n_clusters)]
            elif encoding == "ordinal":
                cluster_means = (pd.Series(y_train)
                                   .groupby(cluster_labels_train).mean()
                                   .sort_values())
                rank_map = {c: r for r, c in enumerate(cluster_means.index)}
                cf_train = np.array([rank_map[c] for c in cluster_labels_train],
                                    dtype=np.float32).reshape(-1, 1)
                cf_val = np.array([rank_map.get(c, -1) for c in cluster_labels_val],
                                  dtype=np.float32).reshape(-1, 1)
                added_feature_names = ["cluster_rank_by_mean_binding"]
            else:
                print(f"  ERROR: unknown encoding '{encoding}' (use 'onehot' or 'ordinal')")
                return None

            X_train_aug = np.hstack([X_train, cf_train])
            X_val_aug = np.hstack([X_val, cf_val])
            print(f"  X_train: {X_train.shape} -> {X_train_aug.shape}  "
                  f"(added {cf_train.shape[1]} cluster features)")

            # ------------------------------------------------------------------
            # 3. Train baseline (no cluster feat) + augmented model
            # ------------------------------------------------------------------
            print("\n[3/5] Training baseline and cluster-feature-augmented models...")
            model_base = xgb.XGBRegressor(**xgb_params)
            model_base.fit(X_train, y_train)
            pred_base = model_base.predict(X_val)

            model_aug = xgb.XGBRegressor(**xgb_params)
            model_aug.fit(X_train_aug, y_train)
            pred_aug = model_aug.predict(X_val_aug)

            def _metrics(y_true, y_pred):
                y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
                r2 = r2_score(y_true, y_pred)
                rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
                eps = 1e-8
                mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)
                smape = float(np.mean(2 * np.abs(y_true - y_pred) /
                                      (np.abs(y_true) + np.abs(y_pred) + eps)) * 100)
                return {"R2": r2, "RMSE": rmse, "MAPE": mape, "SMAPE": smape,
                        "n": int(len(y_true))}

            baseline_metrics = _metrics(y_val, pred_base)
            augmented_metrics = _metrics(y_val, pred_aug)
            delta_R2 = augmented_metrics["R2"] - baseline_metrics["R2"]

            print("\n  Overall holdout metrics:")
            print(f"    {'metric':<8} {'baseline':>10} {'cluster-feat':>14} {'delta':>10}")
            for k in ("R2", "RMSE", "MAPE", "SMAPE"):
                b = baseline_metrics[k]; a = augmented_metrics[k]
                print(f"    {k:<8} {b:>10.4f} {a:>14.4f} {a-b:>+10.4f}")

            # ------------------------------------------------------------------
            # 4. Per-cluster validation R^2
            # ------------------------------------------------------------------
            print("\n[4/5] Per-cluster validation R^2:")
            per_cluster_base, per_cluster_aug = {}, {}
            print(f"    {'cluster':<8} {'n':>5} {'baseline':>10} "
                  f"{'cluster-feat':>14} {'delta':>10}")
            for c in sorted(np.unique(cluster_labels_val)):
                mask = cluster_labels_val == c
                if mask.sum() < 5:
                    continue
                mb = _metrics(y_val[mask], pred_base[mask])
                ma = _metrics(y_val[mask], pred_aug[mask])
                per_cluster_base[int(c)] = mb
                per_cluster_aug[int(c)] = ma
                print(f"    C{c:<7} {mask.sum():>5} {mb['R2']:>10.4f} "
                      f"{ma['R2']:>14.4f} {ma['R2']-mb['R2']:>+10.4f}")

            # ------------------------------------------------------------------
            # 5. Save outputs + plot + feature-importance of cluster columns
            # ------------------------------------------------------------------
            print("\n[5/5] Saving outputs...")
            summary = pd.DataFrame({
                "metric": ["R2", "RMSE", "MAPE", "SMAPE"],
                "baseline": [baseline_metrics[k] for k in ("R2", "RMSE", "MAPE", "SMAPE")],
                "cluster_feature": [augmented_metrics[k] for k in ("R2", "RMSE", "MAPE", "SMAPE")],
            })
            summary["delta"] = summary["cluster_feature"] - summary["baseline"]
            summary.to_csv(os.path.join(output_dir, "metrics_comparison.csv"), index=False)

            pc = pd.DataFrame({
                "cluster": list(per_cluster_base.keys()),
                "n_val": [per_cluster_base[c]["n"] for c in per_cluster_base],
                "R2_baseline": [per_cluster_base[c]["R2"] for c in per_cluster_base],
                "R2_cluster_feature": [per_cluster_aug[c]["R2"] for c in per_cluster_base],
            })
            pc["delta_R2"] = pc["R2_cluster_feature"] - pc["R2_baseline"]
            pc.to_csv(os.path.join(output_dir, "per_cluster_R2.csv"), index=False)

            fig, ax = plt.subplots(figsize=(8, 4.5))
            pc_sorted = pc.sort_values("cluster")
            colors = ["#27AE60" if d > 0 else "#C0392B" for d in pc_sorted["delta_R2"]]
            ax.bar(pc_sorted["cluster"].astype(str), pc_sorted["delta_R2"],
                   color=colors, edgecolor="black")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xlabel("Cluster")
            ax.set_ylabel("delta R^2  (with cluster feature - baseline)")
            ax.set_title(f"Per-cluster delta R^2 from cluster-ID feature "
                         f"(encoding = {encoding})")
            ax.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "per_cluster_delta_R2.png"), dpi=160)
            plt.close()

            # Importance of the new cluster features (gain)
            try:
                booster = model_aug.get_booster()
                n_base_feats = X_train.shape[1]
                # XGBoost names features f0..fN by default in numpy input
                gain = booster.get_score(importance_type="gain")
                rows = []
                for i, fname in enumerate(added_feature_names):
                    key = f"f{n_base_feats + i}"
                    rows.append({"feature": fname, "gain": gain.get(key, 0.0)})
                fi = pd.DataFrame(rows).sort_values("gain", ascending=False)
                fi.to_csv(os.path.join(output_dir, "cluster_feature_importance.csv"),
                          index=False)
                if verbose:
                    print("\n  Cluster-feature importance (gain):")
                    for _, r in fi.iterrows():
                        print(f"    {r['feature']:<28} {r['gain']:>10.4f}")
            except Exception as fi_err:
                print(f"  (skipped feature importance: {fi_err})")

            with open(os.path.join(output_dir, "config.txt"), "w") as f:
                f.write(f"encoding = {encoding}\n")
                f.write(f"n_clusters = {n_clusters}\n")
                f.write(f"added_feature_names = {added_feature_names}\n")
                f.write(f"xgb_params = {xgb_params}\n")
                f.write(f"\nbaseline_metrics  = {baseline_metrics}\n")
                f.write(f"augmented_metrics = {augmented_metrics}\n")
                f.write(f"delta_R2 = {delta_R2:+.6f}\n")

            elapsed = time.time() - start
            print(f"\nDone in {elapsed:.1f}s. Outputs in {output_dir}")
            print(f"  Headline:  R^2  baseline = {baseline_metrics['R2']:.4f}  "
                  f"->  cluster-feat = {augmented_metrics['R2']:.4f}  "
                  f"(delta = {delta_R2:+.4f})")

            return {
                "baseline_metrics": baseline_metrics,
                "augmented_metrics": augmented_metrics,
                "per_cluster_baseline": per_cluster_base,
                "per_cluster_augmented": per_cluster_aug,
                "delta_R2": delta_R2,
                "encoding": encoding,
            }

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_cluster_diagnostics(self, xgb_params=None, verbose=True):
        """
        Diagnose WHY some clusters have low R^2 (e.g., MT_500 C3 = 0.37, C4 = 0.43).
        Distinguishes three failure modes:
          1) Detector saturation/clipping (label ceiling) -> y_pred vs y_true flattens at top
          2) Within-cluster heterogeneity (true variance > feature signal)
          3) Systematic bias (residual mean far from zero) -> model has room to improve

        Outputs (saved to results/<dataset>/cluster_diagnostics/):
          - per_cluster_stats.csv  (y stats, residual stats, near-ceiling fraction)
          - cluster_y_distribution.png  (violin of y per cluster)
          - cluster_y_vs_pred.png       (per-cluster scatter, identity line, saturation check)
          - cluster_residuals.png       (residual KDE per cluster, zero line)
          - cluster_saturation_zoom.png (top-quantile concentration of y per cluster)
          - cluster_center_composition.png  (trinucleotide composition of the worst clusters)

        Parameters
        ----------
        xgb_params : dict, optional
            Defaults to Optuna best params (R^2 = 0.723).
        verbose : bool, default=True
        """
        import time
        import traceback
        import xgboost as xgb
        from sklearn.metrics import r2_score, mean_squared_error
        import matplotlib.pyplot as plt
        from scipy import stats as sstats

        start = time.time()
        print("=" * 80)
        print("=== CLUSTER DIAGNOSTICS (why are some clusters hard?) ===")
        print("=" * 80)

        if xgb_params is None:
            xgb_params = {
                'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                'min_child_weight': 8, 'gamma': 0.001,
                'reg_alpha': 0.703, 'reg_lambda': 2.02,
                'subsample': 0.785, 'colsample_bytree': 0.758,
                'objective': 'reg:squarederror', 'tree_method': 'hist',
                'random_state': 42, 'n_jobs': -1,
            }

        try:
            output_dir = self._path("cluster_diagnostics")
            os.makedirs(output_dir, exist_ok=True)

            # 1. Load training data, y_train/val, cluster labels
            print("\n[1/6] Loading data + cluster labels...")
            ebm = self._path('enhanced_best_model')
            X_train = pd.read_csv(os.path.join(ebm, 'X_train_combined.csv')).values
            X_val   = pd.read_csv(os.path.join(ebm, 'X_val_combined.csv')).values
            y_train = pd.read_csv(os.path.join(ebm, 'y_train.csv')).squeeze().values
            y_val   = pd.read_csv(os.path.join(ebm, 'y_val.csv')).squeeze().values

            cluster_csv = self._path("cluster_analysis", "cluster_assignments.csv")
            cluster_df = pd.read_csv(cluster_csv)
            if hasattr(self, 'data') and self.data is not None and \
                len(self.data) == len(X_train) and len(self.data) != len(cluster_df):
                seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df['Cluster']))
                cluster_train = np.array(
                    [seq_to_cluster.get(s, -1) for s in self.data['Sequence'].values]
                )
                seqs_train = self.data['Sequence'].values
            else:
                cluster_train = cluster_df['Cluster'].values
                seqs_train = cluster_df['Sequence'].values if 'Sequence' in cluster_df.columns \
                              else np.array([f"seq_{i}" for i in range(len(X_train))])
                if len(cluster_train) != len(X_train):
                    print(f"  ERROR: cluster/X_train length mismatch")
                    return None

            mask = cluster_train != -1
            X_train = X_train[mask]; y_train = y_train[mask]
            cluster_train = cluster_train[mask]; seqs_train = seqs_train[mask]

            cluster_val = self.assign_validation_to_clusters(verbose=False)
            if cluster_val is None or len(cluster_val) != len(X_val):
                print("  ERROR: could not assign validation probes to clusters")
                return None

            # Validation sequences for center composition
            val_seqs = None
            try:
                val_df_path = self._path("processed_validation_data.csv")
                if os.path.exists(val_df_path):
                    vdf = pd.read_csv(val_df_path)
                    if 'Sequence' in vdf.columns and len(vdf) == len(X_val):
                        val_seqs = vdf['Sequence'].values
            except Exception:
                pass

            n_clusters = int(max(cluster_train.max(), cluster_val.max())) + 1
            print(f"  X_train: {X_train.shape}, X_val: {X_val.shape}, n_clusters: {n_clusters}")

            # 2. Train baseline + compute per-cluster predictions
            print("\n[2/6] Training baseline XGB_Global and predicting validation...")
            model = xgb.XGBRegressor(**xgb_params)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            residuals = y_val - y_pred
            print(f"  Overall R^2 = {r2_score(y_val, y_pred):.4f}, "
                  f"residual mean = {residuals.mean():+.4f}, std = {residuals.std():.4f}")

            # 3. Per-cluster statistics: y distribution, residuals, ceiling proximity
            print("\n[3/6] Computing per-cluster statistics...")
            y_max_global = float(y_train.max())
            y_99 = float(np.quantile(y_train, 0.99))
            ceiling_threshold = float(np.quantile(y_train, 0.98))  # "near ceiling" proxy

            rows = []
            for c in range(n_clusters):
                mask_v = cluster_val == c
                if mask_v.sum() < 5:
                    continue
                mask_t = cluster_train == c
                y_c_train = y_train[mask_t]
                y_c_val = y_val[mask_v]
                r_c = residuals[mask_v]
                near_ceiling = float((y_c_val >= ceiling_threshold).mean())
                rows.append({
                    "cluster": c,
                    "n_train": int(mask_t.sum()),
                    "n_val": int(mask_v.sum()),
                    "y_mean_train": float(y_c_train.mean()),
                    "y_std_train": float(y_c_train.std()),
                    "y_iqr_train": float(np.subtract(*np.percentile(y_c_train, [75, 25]))),
                    "y_max_train": float(y_c_train.max()),
                    "y_skew_train": float(sstats.skew(y_c_train)),
                    "y_kurt_train": float(sstats.kurtosis(y_c_train)),
                    "frac_near_ceiling": near_ceiling,  # share of val probes with y >= P98 of train
                    "R2_val": float(r2_score(y_c_val, y_pred[mask_v])),
                    "residual_mean": float(r_c.mean()),
                    "residual_std": float(r_c.std()),
                    "residual_abs_mean": float(np.abs(r_c).mean()),
                    "pred_mean": float(y_pred[mask_v].mean()),
                    "y_val_mean": float(y_c_val.mean()),
                })
            stats_df = pd.DataFrame(rows).sort_values("cluster")
            stats_df.to_csv(os.path.join(output_dir, "per_cluster_stats.csv"), index=False)

            if verbose:
                print(stats_df[["cluster", "n_val", "y_mean_train", "y_std_train",
                                 "y_max_train", "frac_near_ceiling", "R2_val",
                                 "residual_mean", "residual_std"]].to_string(index=False))

            # ------------------------------------------------------------------
            # 4. Plot: per-cluster y distribution (violin) + ceiling marker
            # ------------------------------------------------------------------
            print("\n[4/6] Plotting y distribution per cluster...")
            fig, ax = plt.subplots(figsize=(10, 5))
            data_by_c = [y_train[cluster_train == c] for c in range(n_clusters)]
            parts = ax.violinplot(data_by_c, positions=range(n_clusters),
                                   showmeans=True, showmedians=True, widths=0.85)
            # Color by R^2: red if poor, green if good
            r2_lookup = dict(zip(stats_df["cluster"], stats_df["R2_val"]))
            for i, pc in enumerate(parts['bodies']):
                r2 = r2_lookup.get(i, 0.5)
                color = "#C0392B" if r2 < 0.55 else ("#F39C12" if r2 < 0.7 else "#27AE60")
                pc.set_facecolor(color); pc.set_alpha(0.7); pc.set_edgecolor("black")
            ax.axhline(ceiling_threshold, ls="--", color="#7F8C8D",
                        label=f"P98 of train y = {ceiling_threshold:.3f}  (proxy for detector ceiling)")
            ax.axhline(y_max_global, ls=":", color="black",
                        label=f"y_max = {y_max_global:.3f}")
            ax.set_xticks(range(n_clusters))
            ax.set_xticklabels([f"C{c}\nR²={r2_lookup.get(c, 0):.2f}" for c in range(n_clusters)])
            ax.set_ylabel("Binding score (y)")
            ax.set_title("Within-cluster binding distribution\n(violin color = R² band: green ≥0.7, orange 0.55–0.7, red <0.55)")
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "cluster_y_distribution.png"), dpi=160)
            plt.close()

            # ------------------------------------------------------------------
            # 5. Plot: per-cluster y_true vs y_pred + identity line (saturation check)
            # ------------------------------------------------------------------
            print("\n[5/6] Plotting y_true vs y_pred per cluster (saturation check)...")
            n_cols = 4; n_rows = (n_clusters + n_cols - 1) // n_cols
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 3.2 * n_rows),
                                      sharex=True, sharey=True)
            axes = axes.flatten()
            lo, hi = float(min(y_val.min(), y_pred.min())), float(max(y_val.max(), y_pred.max()))
            for c in range(n_clusters):
                ax = axes[c]
                m = cluster_val == c
                if m.sum() < 5:
                    ax.set_visible(False); continue
                r2 = r2_lookup.get(c, 0.0)
                ax.scatter(y_val[m], y_pred[m], s=8, alpha=0.35,
                            color="#C0392B" if r2 < 0.55 else ("#F39C12" if r2 < 0.7 else "#27AE60"))
                ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, alpha=0.7)
                ax.axvline(ceiling_threshold, ls=":", color="#7F8C8D", lw=0.8)
                ax.set_title(f"C{c}: R²={r2:.2f}, n={m.sum()}", fontsize=10)
                ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                ax.grid(alpha=0.2)
            for ax in axes[n_clusters:]:
                ax.set_visible(False)
            fig.supxlabel("True y"); fig.supylabel("Predicted y")
            fig.suptitle("Per-cluster y_true vs y_pred  (dashed = identity, dotted = train P98)",
                          fontsize=12, fontweight="bold")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "cluster_y_vs_pred.png"), dpi=160)
            plt.close()

            # Per-cluster residual KDE
            fig, ax = plt.subplots(figsize=(10, 5))
            for c in range(n_clusters):
                m = cluster_val == c
                if m.sum() < 30:
                    continue
                r2 = r2_lookup.get(c, 0.0)
                color = "#C0392B" if r2 < 0.55 else ("#F39C12" if r2 < 0.7 else "#27AE60")
                xs = np.linspace(residuals.min(), residuals.max(), 200)
                kde = sstats.gaussian_kde(residuals[m])
                ax.plot(xs, kde(xs), color=color, lw=1.6,
                         label=f"C{c} (R²={r2:.2f}, μ={residuals[m].mean():+.3f})")
            ax.axvline(0, color="black", lw=0.8)
            ax.set_xlabel("Residual  (y_true − y_pred)")
            ax.set_ylabel("Density")
            ax.set_title("Per-cluster residual distribution\n(systematic bias = peak off zero; pure variance = peak at zero but wide)")
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "cluster_residuals.png"), dpi=160)
            plt.close()

            # ------------------------------------------------------------------
            # 6. Center composition for the hard clusters (top-3 worst by R^2)
            # ------------------------------------------------------------------
            print("\n[6/6] Plotting trinucleotide center composition of hard clusters...")
            hard_clusters = stats_df.sort_values("R2_val").head(3)["cluster"].tolist()
            print(f"  Hardest 3 clusters by R^2: {hard_clusters}")

            def _centers_from(seqs_arr):
                # 30-mer probes, center trinucleotide at positions 15:18 (0-indexed)
                out = []
                for s in seqs_arr:
                    if isinstance(s, str) and len(s) >= 18:
                        out.append(s[15:18])
                return out

            comp_train = {}
            for c in hard_clusters:
                centers = _centers_from(seqs_train[cluster_train == c])
                if not centers:
                    continue
                vc = pd.Series(centers).value_counts(normalize=True).head(8)
                comp_train[c] = vc

            if comp_train:
                fig, axes = plt.subplots(1, len(comp_train), figsize=(5 * len(comp_train), 4.5),
                                          sharey=True)
                if len(comp_train) == 1:
                    axes = [axes]
                for ax, (c, vc) in zip(axes, comp_train.items()):
                    r2 = r2_lookup.get(c, 0.0)
                    ax.bar(vc.index, vc.values * 100,
                            color="#C0392B" if r2 < 0.55 else "#F39C12",
                            edgecolor="black")
                    ax.set_title(f"C{c}  (R²={r2:.2f}, n={int(stats_df.loc[stats_df.cluster==c, 'n_train'].iloc[0])})")
                    ax.set_xlabel("Center trinucleotide")
                    ax.set_ylabel("% of cluster")
                    ax.tick_params(axis='x', rotation=45)
                    ax.grid(axis="y", alpha=0.25)
                plt.suptitle("Trinucleotide center composition of the 3 hardest clusters",
                              fontsize=12, fontweight="bold")
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, "cluster_center_composition.png"), dpi=160)
                plt.close()

            elapsed = time.time() - start
            print(f"\nDone in {elapsed:.1f}s. Outputs in {output_dir}")
            print("\nHEADLINE DIAGNOSIS:")
            for _, r in stats_df.sort_values("R2_val").iterrows():
                if r["R2_val"] < 0.55:
                    tag = "  HARD"
                    diagnosis = []
                    if r["frac_near_ceiling"] > 0.10:
                        diagnosis.append(f"saturation? ({100*r['frac_near_ceiling']:.0f}% near ceiling)")
                    if abs(r["residual_mean"]) > 0.02:
                        diagnosis.append(f"bias (μ={r['residual_mean']:+.3f})")
                    if r["y_std_train"] > stats_df["y_std_train"].median() * 1.2:
                        diagnosis.append(f"high heterogeneity (σ={r['y_std_train']:.3f})")
                    diag_str = "; ".join(diagnosis) if diagnosis else "noise-bound"
                    print(f"  C{int(r['cluster'])}  R²={r['R2_val']:.2f}  {tag}  -> {diag_str}")

            return {
                "stats_df": stats_df.to_dict("records"),
                "hard_clusters": hard_clusters,
                "overall_R2": float(r2_score(y_val, y_pred)),
            }

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_cluster_visualization(self, verbose=True):
        """
        Soffer-style 3D PCA + UMAP visualization of sequence clusters.
        Uses coolwarm colormap, numbered cluster labels at centroids with bordered boxes,
        ellipse outlines in 2D, dendrogram with nucleotide composition annotations.
        """
        print("=" * 80)
        print("=== CLUSTER VISUALIZATION: Soffer-Style PCA + UMAP ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("cluster_visualization")
        os.makedirs(output_path, exist_ok=True)

        # Load cluster assignments
        cluster_path = self._path("imprtent_cluster_analasys")
        cluster_file = os.path.join(cluster_path, 'cluster_assignments.csv')
        if not os.path.exists(cluster_file):
            cluster_path = self._path("cluster_analysis")
            cluster_file = os.path.join(cluster_path, 'cluster_assignments.csv')

        if not os.path.exists(cluster_file):
            print("ERROR: No cluster_assignments.csv found")
            return None

        cluster_df = pd.read_csv(cluster_file)
        print(f"Loaded {len(cluster_df)} cluster assignments")

        # Load k-mer features for dimensionality reduction
        sequences = self.data['Sequence'].values
        scores = self.data['score'].values

        # Extract k-mer features (2-mer + 3-mer)
        from itertools import product as iter_product
        nucs = 'ACGT'
        kmers_2 = [''.join(p) for p in iter_product(nucs, repeat=2)]
        kmers_3 = [''.join(p) for p in iter_product(nucs, repeat=3)]
        all_kmers = kmers_2 + kmers_3

        print(f"Extracting {len(all_kmers)} k-mer features...")
        X = np.zeros((len(sequences), len(all_kmers)))
        for i, seq in enumerate(sequences):
            for j, kmer in enumerate(all_kmers):
                X[i, j] = seq.count(kmer)

        # Normalize
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)

        # Apply MI filter — keep top 80 most informative k-mers
        from sklearn.feature_selection import mutual_info_regression
        mi_scores = mutual_info_regression(X_scaled, scores, random_state=42)
        top_80_idx = np.argsort(mi_scores)[-80:]
        X_mi = X_scaled[:, top_80_idx]
        top_kmer_names = [all_kmers[i] for i in top_80_idx]
        print(f"MI-filtered to top 80 k-mers")

        # Get cluster labels
        cluster_col = None
        for col in cluster_df.columns:
            if col.lower() == 'cluster':
                cluster_col = col
                break
        if cluster_col is None:
            print(f"ERROR: Cannot find cluster column. Columns: {list(cluster_df.columns)}")
            return None

        if 'Sequence' in cluster_df.columns:
            seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df[cluster_col]))
            cluster_labels = np.array([seq_to_cluster.get(s, -1) for s in sequences])
        else:
            cluster_labels = cluster_df[cluster_col].values[:len(sequences)]

        valid_mask = cluster_labels >= 0
        n_clusters = len(set(cluster_labels[valid_mask]))
        print(f"Found {n_clusters} clusters, {valid_mask.sum()} sequences with assignments")

        # ===== Soffer-style color palette =====
        soffer_colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
                         '#1abc9c', '#e67e22', '#34495e']
        if n_clusters > len(soffer_colors):
            soffer_colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))

        # ===== PCA 3D =====
        print("\nComputing PCA...")
        from sklearn.decomposition import PCA
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X_mi)
        var_explained = pca.explained_variance_ratio_
        print(f"PCA variance: PC1={var_explained[0]:.1%}, PC2={var_explained[1]:.1%}, PC3={var_explained[2]:.1%}")

        # ===== UMAP =====
        print("Computing UMAP...")
        try:
            import umap
        except ImportError:
            print("Installing umap-learn...")
            import subprocess
            subprocess.check_call(['pip', 'install', 'umap-learn'], stdout=subprocess.DEVNULL)
            import umap

        reducer_3d = umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.3,
                               metric='euclidean', random_state=42)
        X_umap = reducer_3d.fit_transform(X_mi)
        print("UMAP 3D complete")

        reducer_2d = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3,
                               metric='euclidean', random_state=42)
        X_umap_2d = reducer_2d.fit_transform(X_mi)
        print("UMAP 2D complete")

        # Helper: compute centroids for cluster labels in a given space
        def _centroids(X_space, labels, n_cls):
            centroids = []
            for c in range(n_cls):
                mask = labels == c
                if mask.sum() > 0:
                    centroids.append(X_space[mask].mean(axis=0))
                else:
                    centroids.append(np.zeros(X_space.shape[1]))
            return np.array(centroids)

        # ===== PLOT 1: PCA 3D Soffer style — coolwarm binding + cluster labels =====
        print("\nPLOT 1: PCA 3D — Soffer style (binding score)")
        fig = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')
        sc = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
                       c=scores, cmap='coolwarm', s=4, alpha=0.6, edgecolors='none')
        ax.set_xlabel(f'PC1 ({var_explained[0]:.1%})', fontsize=11)
        ax.set_ylabel(f'PC2 ({var_explained[1]:.1%})', fontsize=11)
        ax.set_zlabel(f'PC3 ({var_explained[2]:.1%})', fontsize=11)
        ax.set_title('PCA 3D — Binding Score (Soffer Style)', fontsize=13)
        cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label('Binding Score', fontsize=10)
        # Add cluster labels at centroids
        centroids_pca = _centroids(X_pca, cluster_labels, n_clusters)
        for c in range(n_clusters):
            ax.text(centroids_pca[c, 0], centroids_pca[c, 1], centroids_pca[c, 2],
                   str(c), fontsize=12, color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'pca_3d_soffer_style.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: pca_3d_soffer_style")

        # ===== PLOT 2: UMAP 3D Soffer style — coolwarm binding + cluster labels =====
        print("PLOT 2: UMAP 3D — Soffer style (binding score)")
        fig = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')
        sc = ax.scatter(X_umap[:, 0], X_umap[:, 1], X_umap[:, 2],
                       c=scores, cmap='coolwarm', s=4, alpha=0.6, edgecolors='none')
        ax.set_xlabel('UMAP 1', fontsize=11)
        ax.set_ylabel('UMAP 2', fontsize=11)
        ax.set_zlabel('UMAP 3', fontsize=11)
        ax.set_title('UMAP 3D — Binding Score (Soffer Style)', fontsize=13)
        cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label('Binding Score', fontsize=10)
        centroids_umap = _centroids(X_umap, cluster_labels, n_clusters)
        for c in range(n_clusters):
            ax.text(centroids_umap[c, 0], centroids_umap[c, 1], centroids_umap[c, 2],
                   str(c), fontsize=12, color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'umap_3d_soffer_style.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: umap_3d_soffer_style")

        # ===== PLOT 3: PCA 3D clusters — Soffer style with colored clusters =====
        print("PLOT 3: PCA 3D — clusters (Soffer style)")
        fig = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')
        for c in range(n_clusters):
            mask = cluster_labels == c
            color = soffer_colors[c] if isinstance(soffer_colors[0], str) else soffer_colors[c]
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                      c=[color], s=4, alpha=0.5, label=f'C{c} (n={mask.sum()})')
        centroids_pca = _centroids(X_pca, cluster_labels, n_clusters)
        for c in range(n_clusters):
            ax.text(centroids_pca[c, 0], centroids_pca[c, 1], centroids_pca[c, 2],
                   str(c), fontsize=13, color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))
        ax.set_xlabel(f'PC1 ({var_explained[0]:.1%})', fontsize=11)
        ax.set_ylabel(f'PC2 ({var_explained[1]:.1%})', fontsize=11)
        ax.set_zlabel(f'PC3 ({var_explained[2]:.1%})', fontsize=11)
        ax.set_title('PCA 3D — Cluster Assignment', fontsize=13)
        ax.legend(fontsize=8, markerscale=3, loc='upper left', framealpha=0.9)
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'pca_3d_clusters_soffer.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: pca_3d_clusters_soffer")

        # ===== PLOT 4: UMAP 3D clusters — Soffer style =====
        print("PLOT 4: UMAP 3D — clusters (Soffer style)")
        fig = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')
        for c in range(n_clusters):
            mask = cluster_labels == c
            color = soffer_colors[c] if isinstance(soffer_colors[0], str) else soffer_colors[c]
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], X_umap[mask, 2],
                      c=[color], s=4, alpha=0.5, label=f'C{c} (n={mask.sum()})')
        centroids_umap = _centroids(X_umap, cluster_labels, n_clusters)
        for c in range(n_clusters):
            ax.text(centroids_umap[c, 0], centroids_umap[c, 1], centroids_umap[c, 2],
                   str(c), fontsize=13, color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))
        ax.set_xlabel('UMAP 1', fontsize=11)
        ax.set_ylabel('UMAP 2', fontsize=11)
        ax.set_zlabel('UMAP 3', fontsize=11)
        ax.set_title('UMAP 3D — Cluster Assignment', fontsize=13)
        ax.legend(fontsize=8, markerscale=3, loc='upper left', framealpha=0.9)
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'umap_3d_clusters_soffer.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: umap_3d_clusters_soffer")

        # ===== PLOT 5: UMAP 2D Soffer style — ellipses + cluster labels =====
        print("PLOT 5: UMAP 2D — Soffer style with ellipses")
        from matplotlib.patches import Ellipse
        fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
        ax.set_facecolor('white')

        centroids_2d = _centroids(X_umap_2d, cluster_labels, n_clusters)
        for c in range(n_clusters):
            mask = cluster_labels == c
            color = soffer_colors[c] if isinstance(soffer_colors[0], str) else soffer_colors[c]
            pts = X_umap_2d[mask]
            ax.scatter(pts[:, 0], pts[:, 1], c=[color], s=3, alpha=0.4)

            # Draw ellipse (2 std devs)
            if pts.shape[0] > 2:
                cov = np.cov(pts.T)
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
                width = 2 * 2 * np.sqrt(eigenvalues[1])
                height = 2 * 2 * np.sqrt(eigenvalues[0])
                ellipse = Ellipse(xy=(centroids_2d[c, 0], centroids_2d[c, 1]),
                                 width=width, height=height, angle=angle,
                                 fill=False, edgecolor=color, linewidth=2, linestyle='-', alpha=0.8)
                ax.add_patch(ellipse)

            # Label at edge of ellipse (top-right), not on centroid
            if pts.shape[0] > 2:
                # Place label at ~45° on the ellipse boundary
                angle_rad = np.radians(angle)
                offset_x = 0.5 * width * np.cos(np.radians(45)) * np.cos(angle_rad) - \
                           0.5 * height * np.sin(np.radians(45)) * np.sin(angle_rad)
                offset_y = 0.5 * width * np.cos(np.radians(45)) * np.sin(angle_rad) + \
                           0.5 * height * np.sin(np.radians(45)) * np.cos(angle_rad)
                label_x = centroids_2d[c, 0] + offset_x
                label_y = centroids_2d[c, 1] + offset_y
            else:
                label_x = centroids_2d[c, 0] + 0.5
                label_y = centroids_2d[c, 1] + 0.5
            ax.text(label_x, label_y, str(c),
                   fontsize=12, color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor=color, linewidth=1.5, alpha=0.9))

        ax.set_xlabel('UMAP 1', fontsize=12)
        ax.set_ylabel('UMAP 2', fontsize=12)
        ax.set_title('UMAP 2D — Cluster Assignment (Soffer Style)', fontsize=13)
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'umap_2d_soffer_style.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: umap_2d_soffer_style")

        # ===== PLOT 6: Dendrogram with nucleotide composition annotations =====
        print("PLOT 6: Dendrogram — Soffer style with composition labels")
        from scipy.cluster.hierarchy import linkage, dendrogram

        # Compute mean k-mer profile per cluster
        cluster_profiles = np.zeros((n_clusters, X_mi.shape[1]))
        for c in range(n_clusters):
            mask = cluster_labels == c
            if mask.sum() > 0:
                cluster_profiles[c] = X_mi[mask].mean(axis=0)

        Z = linkage(cluster_profiles, method='ward', metric='euclidean')

        # Per-cluster nucleotide composition for labels
        cluster_nuc_labels = []
        for c in range(n_clusters):
            mask = cluster_labels == c
            seqs_c = sequences[mask]
            counts = {'A': 0, 'C': 0, 'G': 0, 'T': 0}
            total = 0
            for s in seqs_c:
                for nuc in 'ACGT':
                    counts[nuc] += s.count(nuc)
                total += len(s)
            fracs = {nuc: counts[nuc] / total if total > 0 else 0.25 for nuc in 'ACGT'}
            # Soffer style: uppercase=dominant (>28%), lowercase=minor (<22%)
            parts = []
            for nuc in 'ACGT':
                if fracs[nuc] > 0.28:
                    parts.append(nuc.upper())
                elif fracs[nuc] < 0.22:
                    parts.append(nuc.lower())
                else:
                    parts.append(nuc)
            label = f"C{c}: {''.join(parts)} (n={mask.sum()})"
            cluster_nuc_labels.append(label)

        fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
        ax.set_facecolor('white')

        dend = dendrogram(Z, labels=cluster_nuc_labels, orientation='right',
                         leaf_font_size=11, ax=ax,
                         color_threshold=0,
                         above_threshold_color='#333333')

        ax.set_xlabel('Ward Distance', fontsize=12)
        ax.set_title('Hierarchical Clustering of k-mer Profiles (Soffer Style)',
                     fontsize=13)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(False)

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'dendrogram_soffer_style.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: dendrogram_soffer_style")

        # ===== PLOT 7: Silhouette comparison =====
        print("PLOT 7: Silhouette comparison")
        from sklearn.metrics import silhouette_score, silhouette_samples

        sil_pca = silhouette_score(X_pca[valid_mask], cluster_labels[valid_mask])
        sil_umap = silhouette_score(X_umap[valid_mask], cluster_labels[valid_mask])
        sil_umap_2d = silhouette_score(X_umap_2d[valid_mask], cluster_labels[valid_mask])

        fig, axes = plt.subplots(1, 3, figsize=(21, 6), facecolor='white')
        spaces = [('PCA 3D', X_pca, sil_pca), ('UMAP 3D', X_umap, sil_umap), ('UMAP 2D', X_umap_2d, sil_umap_2d)]

        for ax, (name, X_space, sil_avg) in zip(axes, spaces):
            ax.set_facecolor('white')
            sil_vals = silhouette_samples(X_space[valid_mask], cluster_labels[valid_mask])
            # Map back to full array
            full_sil = np.full(len(cluster_labels), np.nan)
            full_sil[valid_mask] = sil_vals

            y_lower = 0
            for c in range(n_clusters):
                c_mask = cluster_labels == c
                c_sils = sorted(full_sil[c_mask][~np.isnan(full_sil[c_mask])], reverse=True)
                if len(c_sils) == 0:
                    continue
                y_upper = y_lower + len(c_sils)
                color = soffer_colors[c] if isinstance(soffer_colors[0], str) else soffer_colors[c]
                ax.fill_betweenx(np.arange(y_lower, y_upper), 0, c_sils,
                               color=color, alpha=0.7)
                ax.text(-0.05, (y_lower + y_upper) / 2, f'C{c}', fontsize=9)
                y_lower = y_upper + 5

            ax.axvline(sil_avg, color='red', linestyle='--', linewidth=2)
            ax.set_title(f'{name}\nSilhouette = {sil_avg:.3f}', fontsize=12)
            ax.set_xlabel('Silhouette Coefficient', fontsize=10)
            ax.set_ylabel('Sequences', fontsize=10)

        plt.suptitle('Cluster Separation Quality: PCA vs UMAP', fontsize=13)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'silhouette_comparison.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: silhouette_comparison")

        elapsed = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Cluster visualization completed in {elapsed:.1f}s")
        print(f"Silhouette scores: PCA={sil_pca:.3f}, UMAP_3D={sil_umap:.3f}, UMAP_2D={sil_umap_2d:.3f}")
        print(f"7 Soffer-style plots saved to: {output_path}")
        print(f"{'='*80}")

        return {'sil_pca': sil_pca, 'sil_umap_3d': sil_umap, 'sil_umap_2d': sil_umap_2d}


    def run_shape_augmented_model(self, xgb_params=None):
        """
        Integrate 45 summary shape features into existing 330 features.
        Compare baseline (330) vs shape-augmented (330+45) with same XGBoost params.
        Analyze whether GC center residuals decrease with structural features.
        """
        from sklearn.feature_selection import mutual_info_regression
        from scipy.stats import mannwhitneyu
        import shap
        import builtins

        start_time = time.time()
        print("=" * 80)
        print("=== SHAPE-AUGMENTED MODEL: 330 + 45 Shape Features ===")
        print("=" * 80)

        if self.data is None or self.val_data is None:
            self.load_data()

        try:
            output_path = self._path("shape_augmented_model")
            os.makedirs(output_path, exist_ok=True)

            # ===== LOAD BASELINE 330 FEATURES =====
            enhanced_path = self._path("enhanced_best_model")
            X_train_file = os.path.join(enhanced_path, 'X_train_combined.csv')
            if not os.path.exists(X_train_file):
                print("ERROR: enhanced_best_model not found. Run enhanced_best flow first.")
                return None

            X_train_base = pd.read_csv(X_train_file)
            X_val_base = pd.read_csv(os.path.join(enhanced_path, 'X_val_combined.csv'))
            y_train = pd.read_csv(os.path.join(enhanced_path, 'y_train.csv')).values.ravel()
            y_val = pd.read_csv(os.path.join(enhanced_path, 'y_val.csv')).values.ravel()

            n_baseline = X_train_base.shape[1]
            print(f"Loaded baseline features: {n_baseline}")

            # ===== COMPUTE 45 SHAPE SUMMARY FEATURES =====
            print("\nComputing shape summary features for train and validation...")
            shape_train = self.extract_shape_summary_features(self.data)
            shape_val = self.extract_shape_summary_features(self.val_data)
            n_shape = shape_train.shape[1]
            print(f"Shape features computed: {n_shape}")

            # ===== CONCATENATE =====
            X_train_aug = pd.concat([X_train_base.reset_index(drop=True),
                                     shape_train.reset_index(drop=True)], axis=1)
            X_val_aug = pd.concat([X_val_base.reset_index(drop=True),
                                   shape_val.reset_index(drop=True)], axis=1)

            # Remove duplicate columns
            dup_cols = X_train_aug.columns[X_train_aug.columns.duplicated()]
            if len(dup_cols) > 0:
                print(f"Removing {len(dup_cols)} duplicate columns: {list(dup_cols)}")
                X_train_aug = X_train_aug.loc[:, ~X_train_aug.columns.duplicated()]
                X_val_aug = X_val_aug.loc[:, ~X_val_aug.columns.duplicated()]

            n_before_filter = X_train_aug.shape[1]
            print(f"Combined features before filtering: {n_before_filter}")

            # ===== FILTER CORRELATED FEATURES =====
            filter_obj = CorrelationFilter(verbose=False)
            filter_result = filter_obj.remove_correlated_features(
                X_train_aug, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_aug_f = filter_result['X_filtered']
            X_val_aug_f = X_val_aug[filter_result['kept_features']]

            n_after_filter = X_train_aug_f.shape[1]
            n_shape_kept = sum(1 for f in filter_result['kept_features']
                              if f in shape_train.columns)
            print(f"After correlation filter: {n_after_filter} features "
                  f"({n_shape_kept} shape features survived)")

            # Which shape features survived?
            shape_survived = [f for f in filter_result['kept_features']
                             if f in shape_train.columns]
            print(f"Shape features kept: {shape_survived}")

            # Save augmented features
            X_train_aug_f.to_csv(os.path.join(output_path, 'X_train_augmented.csv'), index=False)
            X_val_aug_f.to_csv(os.path.join(output_path, 'X_val_augmented.csv'), index=False)

            # ===== GET XGB PARAMS =====
            if xgb_params is not None:
                best_params = {**xgb_params, 'random_state': 42}
            else:
                optuna_path = self._path("optuna_tuning")
                params_file = os.path.join(optuna_path, "best_params.csv")
                if os.path.exists(params_file):
                    params_df = pd.read_csv(params_file)
                    param_cols = ['n_estimators', 'max_depth', 'learning_rate', 'subsample',
                                 'colsample_bytree', 'min_child_weight', 'gamma', 'reg_alpha', 'reg_lambda']
                    best_params = {}
                    for col in param_cols:
                        if col in params_df.columns:
                            val = params_df[col].iloc[0]
                            best_params[col] = int(val) if col in ['n_estimators', 'max_depth', 'min_child_weight'] else float(val)
                    best_params['random_state'] = 42
                else:
                    best_params = self._default_xgb_params()
                    best_params.pop('early_stopping_rounds', None)

            cv = self._cv_splitter()

            # ===== MODEL A: BASELINE (330 features) =====
            print("\n" + "=" * 60)
            print("MODEL A: Baseline (330 features)")
            print("=" * 60)

            model_a = xgb.XGBRegressor(**best_params)
            cv_a = cross_validate(model_a, X_train_base.values, y_train, cv=cv,
                                  scoring='r2', return_train_score=True, n_jobs=-1)
            model_a = xgb.XGBRegressor(**best_params)
            model_a.fit(X_train_base.values, y_train)
            y_pred_a = model_a.predict(X_val_base.values)
            r2_a = r2_score(y_val, y_pred_a)
            rmse_a = np.sqrt(mean_squared_error(y_val, y_pred_a))
            train_r2_a = r2_score(y_train, model_a.predict(X_train_base.values))

            mask_nz = y_val != 0
            mape_a = np.mean(np.abs((y_val[mask_nz] - y_pred_a[mask_nz]) / y_val[mask_nz])) * 100
            denom_a = np.abs(y_val) + np.abs(y_pred_a)
            mask_d = denom_a != 0
            smape_a = np.mean(2 * np.abs(y_val[mask_d] - y_pred_a[mask_d]) / denom_a[mask_d]) * 100

            print(f"  CV R²:  {cv_a['test_score'].mean():.4f} +/- {cv_a['test_score'].std():.4f}")
            print(f"  Val R²: {r2_a:.4f}  RMSE: {rmse_a:.4f}  MAPE: {mape_a:.1f}%  SMAPE: {smape_a:.1f}%")
            print(f"  Gap:    {train_r2_a - r2_a:.4f}")

            # ===== MODEL B: SHAPE-AUGMENTED =====
            print("\n" + "=" * 60)
            print(f"MODEL B: Shape-Augmented ({n_after_filter} features)")
            print("=" * 60)

            model_b = xgb.XGBRegressor(**best_params)
            cv_b = cross_validate(model_b, X_train_aug_f.values, y_train, cv=cv,
                                  scoring='r2', return_train_score=True, n_jobs=-1)
            model_b = xgb.XGBRegressor(**best_params)
            model_b.fit(X_train_aug_f.values, y_train)
            y_pred_b = model_b.predict(X_val_aug_f.values)
            r2_b = r2_score(y_val, y_pred_b)
            rmse_b = np.sqrt(mean_squared_error(y_val, y_pred_b))
            train_r2_b = r2_score(y_train, model_b.predict(X_train_aug_f.values))

            mape_b = np.mean(np.abs((y_val[mask_nz] - y_pred_b[mask_nz]) / y_val[mask_nz])) * 100
            denom_b = np.abs(y_val) + np.abs(y_pred_b)
            mask_d_b = denom_b != 0
            smape_b = np.mean(2 * np.abs(y_val[mask_d_b] - y_pred_b[mask_d_b]) / denom_b[mask_d_b]) * 100

            print(f"  CV R²:  {cv_b['test_score'].mean():.4f} +/- {cv_b['test_score'].std():.4f}")
            print(f"  Val R²: {r2_b:.4f}  RMSE: {rmse_b:.4f}  MAPE: {mape_b:.1f}%  SMAPE: {smape_b:.1f}%")
            print(f"  Gap:    {train_r2_b - r2_b:.4f}")

            delta_r2 = r2_b - r2_a
            print(f"\n  ** Delta R²: {delta_r2:+.4f} ({'+' if delta_r2 > 0 else ''}{delta_r2*100:.2f}%) **")

            # ===== GC CENTER RESIDUAL ANALYSIS =====
            print("\n" + "=" * 60)
            print("GC CENTER RESIDUAL ANALYSIS")
            print("=" * 60)

            val_sequences = self.val_data['Sequence'].values
            centers_val = np.array([s[15:18] for s in val_sequences])
            has_gc_val = np.array(['GC' in c for c in centers_val])

            residuals_a = y_val - y_pred_a
            residuals_b = y_val - y_pred_b

            # GC vs non-GC residuals
            gc_res_a = residuals_a[has_gc_val]
            nongc_res_a = residuals_a[~has_gc_val]
            gc_res_b = residuals_b[has_gc_val]
            nongc_res_b = residuals_b[~has_gc_val]

            print(f"\n  Baseline model:")
            print(f"    GC centers:     mean residual = {gc_res_a.mean():+.4f} (n={len(gc_res_a)})")
            print(f"    Non-GC centers: mean residual = {nongc_res_a.mean():+.4f} (n={len(nongc_res_a)})")
            print(f"    GC bias (systematic underestimation): {gc_res_a.mean() - nongc_res_a.mean():+.4f}")

            print(f"\n  Shape-augmented model:")
            print(f"    GC centers:     mean residual = {gc_res_b.mean():+.4f} (n={len(gc_res_b)})")
            print(f"    Non-GC centers: mean residual = {nongc_res_b.mean():+.4f} (n={len(nongc_res_b)})")
            print(f"    GC bias (systematic underestimation): {gc_res_b.mean() - nongc_res_b.mean():+.4f}")

            gc_bias_a = gc_res_a.mean() - nongc_res_a.mean()
            gc_bias_b = gc_res_b.mean() - nongc_res_b.mean()
            bias_reduction = abs(gc_bias_a) - abs(gc_bias_b)
            print(f"\n  ** GC bias reduction: {bias_reduction:+.4f} "
                  f"({'IMPROVED' if bias_reduction > 0 else 'NO IMPROVEMENT'}) **")

            # Per-center residuals
            unique_centers = sorted(set(centers_val))
            center_residuals = []
            for c in unique_centers:
                mask = centers_val == c
                if mask.sum() >= 5:
                    center_residuals.append({
                        'center': c,
                        'n': mask.sum(),
                        'has_GC': 'GC' in c,
                        'mean_res_baseline': residuals_a[mask].mean(),
                        'mean_res_augmented': residuals_b[mask].mean(),
                        'abs_change': abs(residuals_a[mask].mean()) - abs(residuals_b[mask].mean()),
                    })
            center_res_df = pd.DataFrame(center_residuals).sort_values('abs_change', ascending=False)
            center_res_df.to_csv(os.path.join(output_path, "center_residuals_comparison.csv"), index=False)
            print(f"\n  Per-center residual comparison:")
            print(f"  {'Center':<6s} {'GC?':<5s} {'N':>4s} {'Baseline':>10s} {'Augmented':>10s} {'Change':>8s}")
            print("  " + "-" * 50)
            for _, row in center_res_df.iterrows():
                print(f"  {row['center']:<6s} {'YES' if row['has_GC'] else 'no':<5s} "
                      f"{int(row['n']):>4d} {row['mean_res_baseline']:>+10.4f} "
                      f"{row['mean_res_augmented']:>+10.4f} {row['abs_change']:>+8.4f}")

            # ===== MI RANKING OF SHAPE FEATURES IN AUGMENTED SET =====
            print("\n" + "=" * 60)
            print("MI RANKING: Where do shape features rank?")
            print("=" * 60)

            mi_scores = mutual_info_regression(X_train_aug_f.values, y_train, random_state=42)
            mi_series = pd.Series(mi_scores, index=X_train_aug_f.columns).sort_values(ascending=False)

            print(f"\nTop 20 features by MI (shape features marked with *):")
            for i, (feat, score) in enumerate(mi_series.head(20).items()):
                marker = " *" if feat in shape_survived else ""
                print(f"  {i+1:2d}. {feat:<30s} MI={score:.4f}{marker}")

            shape_mi_ranks = {}
            for feat in shape_survived:
                rank = list(mi_series.index).index(feat) + 1
                shape_mi_ranks[feat] = rank
            print(f"\nShape feature ranks in {n_after_filter}-feature set:")
            for feat, rank in sorted(shape_mi_ranks.items(), key=lambda x: x[1]):
                print(f"  #{rank}: {feat} (MI={mi_series[feat]:.4f})")

            # ===== SHAP ANALYSIS ON AUGMENTED MODEL =====
            print("\n--- Computing SHAP for augmented model ---")
            _original_float = builtins.float
            def _safe_float(x):
                if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                    return _original_float(x.strip('[]'))
                return _original_float(x)

            builtins.float = _safe_float
            try:
                explainer = shap.TreeExplainer(model_b)
                shap_values = explainer.shap_values(X_val_aug_f.values, check_additivity=False)
            finally:
                builtins.float = _original_float

            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            shap_series = pd.Series(mean_abs_shap, index=X_train_aug_f.columns).sort_values(ascending=False)

            # Consensus ranking
            all_features = list(X_train_aug_f.columns)
            mi_ranks = mi_series.rank(ascending=False).astype(int)
            shap_ranks = shap_series.rank(ascending=False).astype(int)
            consensus = pd.DataFrame({
                'mi_score': mi_series,
                'mi_rank': mi_ranks,
                'shap_score': shap_series,
                'shap_rank': shap_ranks,
            }, index=all_features)
            consensus['consensus_rank'] = (consensus['mi_rank'] + consensus['shap_rank']) / 2
            consensus = consensus.sort_values('consensus_rank')
            consensus.to_csv(os.path.join(output_path, "consensus_ranking_augmented.csv"))

            print(f"\nTop 25 by consensus (shape features marked *):")
            for i, (feat, row) in enumerate(consensus.head(25).iterrows()):
                marker = " *" if feat in shape_survived else ""
                print(f"  {i+1:2d}. {feat:<30s} MI={row['mi_rank']:3.0f}  "
                      f"SHAP={row['shap_rank']:3.0f}  Consensus={row['consensus_rank']:.1f}{marker}")

            # ===== PLOTS =====
            # PLOT 1: Model Comparison Bar Chart
            print("\nGenerating plots...")
            fig, axes = plt.subplots(2, 2, figsize=(16, 14), facecolor='white')

            # Plot 1: R² comparison
            ax = axes[0, 0]
            labels = ['Baseline\n(330 feat)', f'Stacking-Augmented\n({n_after_filter} feat)']
            cv_vals = [cv_a['test_score'].mean(), cv_b['test_score'].mean()]
            val_vals = [r2_a, r2_b]
            x = np.arange(2)
            bars1 = ax.bar(x - 0.15, cv_vals, 0.3, label='CV R²', color='#4ECDC4', edgecolor='black')
            bars2 = ax.bar(x + 0.15, val_vals, 0.3, label='Val R²', color='#FF6B6B', edgecolor='black')
            for bar in bars1:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                       f'{bar.get_height():.4f}', ha='center', fontsize=10)
            for bar in bars2:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                       f'{bar.get_height():.4f}', ha='center', fontsize=10)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=11)
            ax.set_ylabel('R²', fontsize=12)
            ax.set_title(f'Model Performance (Delta R²: {delta_r2:+.4f})',
                        fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3, axis='y')
            ax.set_ylim(min(cv_vals + val_vals) - 0.03, max(cv_vals + val_vals) + 0.03)

            # Plot 2: GC bias comparison
            ax = axes[0, 1]
            gc_centers_list = [c for c in unique_centers if 'GC' in c and sum(centers_val == c) >= 5]
            nongc_centers_list = [c for c in unique_centers if 'GC' not in c and sum(centers_val == c) >= 5]

            # Group bar: baseline vs augmented for GC and non-GC
            gc_mask_all = has_gc_val
            cats = ['GC centers', 'Non-GC centers']
            baseline_means = [residuals_a[gc_mask_all].mean(), residuals_a[~gc_mask_all].mean()]
            augmented_means = [residuals_b[gc_mask_all].mean(), residuals_b[~gc_mask_all].mean()]
            x = np.arange(2)
            ax.bar(x - 0.15, baseline_means, 0.3, label='Baseline', color='#FF6B6B', edgecolor='black')
            ax.bar(x + 0.15, augmented_means, 0.3, label='Stacking-Augmented', color='#4ECDC4', edgecolor='black')
            for i in range(2):
                ax.text(x[i] - 0.15, baseline_means[i] + 0.001 * np.sign(baseline_means[i]),
                       f'{baseline_means[i]:+.4f}', ha='center', fontsize=9)
                ax.text(x[i] + 0.15, augmented_means[i] + 0.001 * np.sign(augmented_means[i]),
                       f'{augmented_means[i]:+.4f}', ha='center', fontsize=9)
            ax.axhline(0, color='black', linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=11)
            ax.set_ylabel('Mean Residual (positive = underestimation)', fontsize=10)
            ax.set_title(f'GC Center Bias (reduction: {bias_reduction:+.4f})',
                        fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3, axis='y')

            # Plot 3: Per-center residual change
            ax = axes[1, 0]
            plot_df = center_res_df.head(15)
            colors = ['#e74c3c' if gc else '#3498db' for gc in plot_df['has_GC']]
            bars = ax.barh(range(len(plot_df)), plot_df['abs_change'], color=colors, edgecolor='black')
            ax.set_yticks(range(len(plot_df)))
            ax.set_yticklabels(plot_df['center'], fontsize=10)
            ax.axvline(0, color='black', linewidth=0.8)
            ax.set_xlabel('|Baseline residual| - |Augmented residual| (positive = improved)', fontsize=10)
            ax.set_title('Per-Center Residual Improvement', fontsize=14)
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color='#e74c3c', label='Has GC step'),
                              Patch(color='#3498db', label='No GC step')],
                     fontsize=10)
            ax.grid(alpha=0.3, axis='x')
            ax.invert_yaxis()

            # Plot 4: Shape feature importance in augmented model
            ax = axes[1, 1]
            shape_in_consensus = consensus.loc[consensus.index.isin(shape_survived)]
            shape_in_consensus = shape_in_consensus.sort_values('consensus_rank')
            n_show = min(len(shape_in_consensus), 15)
            if n_show > 0:
                show_df = shape_in_consensus.head(n_show)
                y_pos = range(n_show)
                ax.barh(y_pos, show_df['consensus_rank'], color='#9b59b6', edgecolor='black')
                ax.set_yticks(y_pos)
                ax.set_yticklabels(show_df.index, fontsize=9)
                for i, (feat, row) in enumerate(show_df.iterrows()):
                    ax.text(row['consensus_rank'] + 1, i,
                           f"MI={row['mi_score']:.3f}", fontsize=8, va='center')
                ax.set_xlabel('Consensus Rank (lower = more important)', fontsize=10)
                ax.set_title(f'Stacking Feature Rankings ({n_shape_kept} survived filtering)',
                            fontsize=14)
                ax.invert_yaxis()
            else:
                ax.text(0.5, 0.5, 'No stacking features survived\ncorrelation filtering',
                       ha='center', va='center', fontsize=14, transform=ax.transAxes)
                ax.set_title('Stacking Feature Rankings', fontsize=14)
            ax.grid(alpha=0.3, axis='x')

            plt.suptitle('Stacking-Augmented Model vs Baseline',
                        fontsize=16, y=1.02)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"shape_augmented_comparison.{ext}"),
                           dpi=300, bbox_inches='tight')
            plt.close()
            print("  Saved: shape_augmented_comparison")

            # PLOT 2: Residual distributions
            fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor='white')

            for idx, (title, res, pred) in enumerate([
                ('Baseline (330)', residuals_a, y_pred_a),
                (f'Stacking-Augmented ({n_after_filter})', residuals_b, y_pred_b)
            ]):
                ax = axes[idx]
                gc_r = res[has_gc_val]
                nongc_r = res[~has_gc_val]
                parts = ax.violinplot([nongc_r, gc_r], positions=[0, 1], showmeans=False, showmedians=True)
                for i, pc in enumerate(parts['bodies']):
                    pc.set_facecolor(['#3498db', '#e74c3c'][i])
                    pc.set_alpha(0.6)
                ax.set_xticks([0, 1])
                ax.set_xticklabels(['Non-GC centers', 'GC centers'], fontsize=11)
                ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
                ax.set_ylabel('Residual (true - predicted)', fontsize=11)
                ax.set_title(f'{title}\nGC mean: {gc_r.mean():+.4f}, Non-GC mean: {nongc_r.mean():+.4f}',
                            fontsize=12)
                ax.grid(alpha=0.3, axis='y')

            plt.suptitle('Residual Distributions: GC vs Non-GC Centers',
                        fontsize=14)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"residual_distributions.{ext}"),
                           dpi=300, bbox_inches='tight')
            plt.close()
            print("  Saved: residual_distributions")

            # PLOT 3: SHAP beeswarm for shape features
            if n_shape_kept > 0:
                shape_cols_idx = [list(X_train_aug_f.columns).index(f) for f in shape_survived]
                shap_shape_only = shap_values[:, shape_cols_idx]

                fig, ax = plt.subplots(figsize=(12, max(4, n_shape_kept * 0.5)), facecolor='white')
                # Manual beeswarm-like plot for shape features
                mean_abs = np.abs(shap_shape_only).mean(axis=0)
                order = np.argsort(mean_abs)[::-1]

                for plot_i, feat_i in enumerate(order):
                    feat_name = shape_survived[feat_i]
                    vals = shap_shape_only[:, feat_i]
                    feat_vals = X_val_aug_f[feat_name].values

                    # Color by feature value
                    norm_feat = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min() + 1e-10)
                    colors = plt.cm.coolwarm(norm_feat)

                    # Jitter y (seeded so the plot is byte-identical across runs)
                    y_jitter = np.random.RandomState(42 + plot_i).normal(plot_i, 0.15, len(vals))
                    ax.scatter(vals, y_jitter, c=colors, s=3, alpha=0.5)

                ax.set_yticks(range(len(order)))
                ax.set_yticklabels([shape_survived[i] for i in order], fontsize=9)
                ax.axvline(0, color='black', linewidth=0.8)
                ax.set_xlabel('SHAP value', fontsize=12)
                ax.set_title('SHAP Values for Stacking Features (colored by feature value)',
                            fontsize=14)
                ax.invert_yaxis()
                ax.grid(alpha=0.3, axis='x')

                # Add colorbar
                sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(0, 1))
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, aspect=30, pad=0.02)
                cbar.set_label('Feature value (normalized)', fontsize=10)

                plt.tight_layout()
                for ext in ['png', 'svg']:
                    plt.savefig(os.path.join(output_path, f"shap_shape_features.{ext}"),
                               dpi=300, bbox_inches='tight')
                plt.close()
                print("  Saved: shap_shape_features")

            # ===== SAVE SUMMARY =====
            summary = {
                'baseline_features': n_baseline,
                'shape_features_computed': n_shape,
                'shape_features_kept': n_shape_kept,
                'total_augmented_features': n_after_filter,
                'baseline_cv_r2': cv_a['test_score'].mean(),
                'augmented_cv_r2': cv_b['test_score'].mean(),
                'baseline_val_r2': r2_a,
                'augmented_val_r2': r2_b,
                'delta_r2': delta_r2,
                'baseline_rmse': rmse_a,
                'augmented_rmse': rmse_b,
                'baseline_mape': mape_a,
                'augmented_mape': mape_b,
                'baseline_smape': smape_a,
                'augmented_smape': smape_b,
                'gc_bias_baseline': gc_bias_a,
                'gc_bias_augmented': gc_bias_b,
                'gc_bias_reduction': bias_reduction,
                'baseline_gap': train_r2_a - r2_a,
                'augmented_gap': train_r2_b - r2_b,
            }
            pd.DataFrame([summary]).to_csv(os.path.join(output_path, "summary.csv"), index=False)

            # Save predictions
            pd.DataFrame({
                'y_true': y_val, 'y_pred_baseline': y_pred_a,
                'y_pred_augmented': y_pred_b, 'center': centers_val,
                'has_GC': has_gc_val
            }).to_csv(os.path.join(output_path, "predictions.csv"), index=False)

            elapsed = time.time() - start_time
            print(f"\n{'='*80}")
            print(f"SHAPE-AUGMENTED MODEL RESULTS")
            print(f"{'='*80}")
            print(f"\n  {'Metric':<25s} {'Baseline':>10s} {'Augmented':>10s} {'Delta':>10s}")
            print(f"  {'-'*55}")
            print(f"  {'Val R²':<25s} {r2_a:>10.4f} {r2_b:>10.4f} {delta_r2:>+10.4f}")
            print(f"  {'CV R²':<25s} {cv_a['test_score'].mean():>10.4f} {cv_b['test_score'].mean():>10.4f} {cv_b['test_score'].mean()-cv_a['test_score'].mean():>+10.4f}")
            print(f"  {'RMSE':<25s} {rmse_a:>10.4f} {rmse_b:>10.4f} {rmse_b-rmse_a:>+10.4f}")
            print(f"  {'MAPE':<25s} {mape_a:>10.1f}% {mape_b:>10.1f}% {mape_b-mape_a:>+10.1f}%")
            print(f"  {'GC bias':<25s} {gc_bias_a:>+10.4f} {gc_bias_b:>+10.4f} {bias_reduction:>+10.4f}")
            print(f"  {'Overfit gap':<25s} {train_r2_a-r2_a:>10.4f} {train_r2_b-r2_b:>10.4f} {(train_r2_b-r2_b)-(train_r2_a-r2_a):>+10.4f}")
            print(f"  {'Features':<25s} {n_baseline:>10d} {n_after_filter:>10d} {n_after_filter-n_baseline:>+10d}")
            print(f"\n  Completed in {elapsed:.1f}s")
            print(f"  Results saved to: {output_path}")
            print(f"{'='*80}")

            return summary

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_improved_cluster_training(self, xgb_params=None, top_n_values=None, verbose=True):
        """
        MI+SHAP feature selection on ALL 330 features, then compare:
        - Global XGBoost (Optuna) with top-K features
        - Cluster-aware XGBoost (Optuna) with top-K features
        Tests multiple top-K values to find optimal feature count.
        """
        from sklearn.model_selection import cross_val_score
        from sklearn.feature_selection import mutual_info_regression

        if top_n_values is None:
            top_n_values = [50, 70, 100]

        if xgb_params is None:
            xgb_params = {
                'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                'min_child_weight': 8, 'gamma': 0.001,
                'reg_alpha': 0.703, 'reg_lambda': 2.02,
                'subsample': 0.785, 'colsample_bytree': 0.758,
            }

        print("=" * 80)
        print("=== MI+SHAP FEATURE SELECTION ON ALL 330 FEATURES ===")
        print("=== Global vs Cluster-Aware with Top-K Features ===")
        print("=" * 80)
        start_time = time.time()

        try:
            # ===== LOAD ALL 330 FEATURES =====
            model_dir = 'enhanced_best_model'
            X_train_df = pd.read_csv(self._path(model_dir, 'X_train_combined.csv'))
            X_val_df = pd.read_csv(self._path(model_dir, 'X_val_combined.csv'))
            y_train = pd.read_csv(self._path(model_dir, 'y_train.csv')).squeeze().values
            y_val = pd.read_csv(self._path(model_dir, 'y_val.csv')).squeeze().values
            all_features = list(X_train_df.columns)
            print(f"Loaded {len(all_features)} features, Train: {len(y_train)}, Val: {len(y_val)}")

            # ===== LOAD CLUSTERS =====
            cluster_file = self._path("cluster_analysis", "cluster_assignments.csv")
            if not os.path.exists(cluster_file):
                print("ERROR: Run pca_clustering first!")
                return None

            cluster_df = pd.read_csv(cluster_file)
            n_clusters = cluster_df['Cluster'].nunique()
            cluster_labels_val = self.assign_validation_to_clusters(verbose=False)

            cluster_labels_train = cluster_df['Cluster'].values
            if len(cluster_labels_train) != len(X_train_df):
                if hasattr(self, 'data') and self.data is not None:
                    seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df['Cluster']))
                    cluster_labels_train = np.array([
                        seq_to_cluster.get(seq, -1) for seq in self.data['Sequence'].values
                    ])
                else:
                    print("ERROR: Cluster label mismatch!")
                    return None

            output_path = self._path("improved_cluster_training")
            os.makedirs(output_path, exist_ok=True)

            # ===== MI RANKING ON ALL 330 FEATURES =====
            print("\n--- Computing MI ranking on all 330 features ---")
            mi_scores = mutual_info_regression(X_train_df.values, y_train, random_state=42)
            mi_series = pd.Series(mi_scores, index=all_features).sort_values(ascending=False)
            mi_ranks = mi_series.rank(ascending=False)

            # ===== SHAP RANKING ON ALL 330 FEATURES =====
            print("--- Computing SHAP ranking on all 330 features ---")
            import builtins
            _original_float = builtins.float
            def _safe_float(x):
                if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                    return _original_float(x.strip('[]'))
                return _original_float(x)

            quick_model = xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                random_state=42, n_jobs=-1
            )
            quick_model.fit(X_train_df.values, y_train)

            builtins.float = _safe_float
            try:
                import shap
                explainer = shap.TreeExplainer(quick_model)
                shap_values = explainer.shap_values(X_val_df.values, check_additivity=False)
            finally:
                builtins.float = _original_float

            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            shap_series = pd.Series(mean_abs_shap, index=all_features).sort_values(ascending=False)
            shap_ranks = shap_series.rank(ascending=False)

            # ===== CONSENSUS RANKING =====
            print("--- Building consensus ranking (330 features) ---")
            consensus = pd.DataFrame({
                'mi_score': mi_series,
                'mi_rank': mi_ranks,
                'shap_score': shap_series,
                'shap_rank': shap_ranks,
            })
            consensus['consensus_rank'] = (consensus['mi_rank'] + consensus['shap_rank']) / 2
            consensus = consensus.sort_values('consensus_rank')

            consensus.to_csv(os.path.join(output_path, 'consensus_ranking_330.csv'))
            print(f"\nTop 15 features (out of {len(all_features)}):")
            for i, (feat, row) in enumerate(consensus.head(15).iterrows()):
                print(f"  {i+1:2d}. {feat:<30s} MI_rank={int(row['mi_rank']):3d}  SHAP_rank={int(row['shap_rank']):3d}  consensus={row['consensus_rank']:.1f}")

            # ===== TEST EACH TOP-K: GLOBAL + CLUSTER =====
            all_results = []

            for top_n in top_n_values + [len(all_features)]:
                label = f"top_{top_n}" if top_n < len(all_features) else f"all_{len(all_features)}"
                top_features = consensus.head(top_n).index.tolist()
                X_tr = X_train_df[top_features].values
                X_va = X_val_df[top_features].values

                print(f"\n{'='*80}")
                print(f"--- {label}: {len(top_features)} features ---")
                print(f"{'='*80}")

                def _mape(y_true, y_pred):
                    mask = y_true != 0
                    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

                def _smape(y_true, y_pred):
                    denom = np.abs(y_true) + np.abs(y_pred)
                    mask = denom != 0
                    return np.mean(2 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100

                # --- GLOBAL XGBoost ---
                model_global = xgb.XGBRegressor(**xgb_params, random_state=42)
                model_global.fit(X_tr, y_train)
                yp_g = model_global.predict(X_va)
                yp_g_tr = model_global.predict(X_tr)
                g_train_r2 = r2_score(y_train, yp_g_tr)
                g_val_r2 = r2_score(y_val, yp_g)
                g_rmse = np.sqrt(mean_squared_error(y_val, yp_g))
                g_mape = _mape(y_val, yp_g)
                g_smape = _smape(y_val, yp_g)
                g_gap = g_train_r2 - g_val_r2
                print(f"  XGB Global:  Val R²={g_val_r2:.4f}, RMSE={g_rmse:.4f}, MAPE={g_mape:.1f}%, SMAPE={g_smape:.1f}%, Gap={g_gap:.4f}")

                # --- CLUSTER-AWARE XGBoost ---
                cluster_model = ClusterAwareModel(
                    n_clusters=n_clusters,
                    model_params={**xgb_params, 'random_state': 42},
                    model_type='xgboost'
                )
                cluster_model.fit(X_tr, y_train, cluster_labels_train, X_va, y_val, cluster_labels_val, verbose=False)
                yp_c = cluster_model.predict_hard(X_va, cluster_labels_val)
                yp_c_tr = cluster_model.predict_hard(X_tr, cluster_labels_train)
                c_train_r2 = r2_score(y_train, yp_c_tr)
                c_val_r2 = r2_score(y_val, yp_c)
                c_rmse = np.sqrt(mean_squared_error(y_val, yp_c))
                c_mape = _mape(y_val, yp_c)
                c_smape = _smape(y_val, yp_c)
                c_gap = c_train_r2 - c_val_r2
                print(f"  XGB Cluster: Val R²={c_val_r2:.4f}, RMSE={c_rmse:.4f}, MAPE={c_mape:.1f}%, SMAPE={c_smape:.1f}%, Gap={c_gap:.4f}")

                # --- EBM ---
                from interpret.glassbox import ExplainableBoostingRegressor
                ebm = ExplainableBoostingRegressor(
                    max_bins=256, interactions=10, outer_bags=8, inner_bags=0,
                    learning_rate=0.01, max_rounds=5000, min_samples_leaf=2, max_leaves=3
                )
                ebm.fit(X_train_df[top_features], y_train)
                yp_e = ebm.predict(X_val_df[top_features])
                yp_e_tr = ebm.predict(X_train_df[top_features])
                e_train_r2 = r2_score(y_train, yp_e_tr)
                e_val_r2 = r2_score(y_val, yp_e)
                e_rmse = np.sqrt(mean_squared_error(y_val, yp_e))
                e_mape = _mape(y_val, yp_e)
                e_smape = _smape(y_val, yp_e)
                e_gap = e_train_r2 - e_val_r2
                print(f"  EBM:         Val R²={e_val_r2:.4f}, RMSE={e_rmse:.4f}, MAPE={e_mape:.1f}%, SMAPE={e_smape:.1f}%, Gap={e_gap:.4f}")

                for model_name, vals in [
                    ('XGB_Global', {'val_r2': g_val_r2, 'rmse': g_rmse, 'mape': g_mape, 'smape': g_smape, 'gap': g_gap}),
                    ('XGB_Cluster', {'val_r2': c_val_r2, 'rmse': c_rmse, 'mape': c_mape, 'smape': c_smape, 'gap': c_gap}),
                    ('EBM', {'val_r2': e_val_r2, 'rmse': e_rmse, 'mape': e_mape, 'smape': e_smape, 'gap': e_gap}),
                ]:
                    all_results.append({
                        'model': model_name,
                        'features': label,
                        'n_features': len(top_features),
                        **vals,
                    })

            # ===== RESULTS TABLE =====
            print(f"\n{'='*80}")
            print("FULL COMPARISON: MI+SHAP Feature Selection (330 features)")
            print(f"{'='*80}")
            print(f"\n{'Model':<15} {'Features':<10} {'Val R²':>8} {'RMSE':>8} {'MAPE%':>8} {'SMAPE%':>8} {'Gap':>8}")
            print("-" * 70)
            for r in all_results:
                print(f"{r['model']:<15} {r['features']:<10} {r['val_r2']:>8.4f} {r['rmse']:>8.4f} {r['mape']:>8.1f} {r['smape']:>8.1f} {r['gap']:>8.4f}")

            best = max(all_results, key=lambda r: r['val_r2'])
            print(f"\n*** Best overall: {best['model']} {best['features']} — Val R²={best['val_r2']:.4f}")

            # Save results
            results_df = pd.DataFrame(all_results)
            results_df.to_csv(os.path.join(output_path, 'feature_selection_comparison.csv'), index=False)

            # ===== PLOT 1: Consensus Feature Ranking (top 30) — colored by feature type =====
            def _feature_type(name):
                if name.startswith('trinuc_'): return 'Trinucleotide'
                if name.startswith('dinuc_'): return 'Dinucleotide'
                if name.startswith('pos_'): return 'Positional'
                if any(name.endswith(s) for s in ['_start', '_middle', '_end']): return 'Positional'
                if name in ['mean_flexibility', 'std_flexibility', 'max_flexibility', 'min_flexibility']: return 'Structural'
                if name in ['entropy', 'palindrome_score', 'RY_YR_bias']: return 'Structural'
                if name in ['molecular_weight', 'gc_content', 'purine_frac', 'pyrimidine_frac',
                            'AT_skew', 'GC_skew', 'tm_wallace']: return 'Global composition'
                return 'Other'

            type_colors = {
                'Dinucleotide': '#e74c3c',       # red
                'Trinucleotide': '#3498db',      # blue
                'Positional': '#2ecc71',         # green
                'Global composition': '#f39c12', # orange
                'Structural': '#9b59b6',         # purple
                'Other': '#95a5a6',              # gray
            }

            fig, ax = plt.subplots(figsize=(12, 10))
            top30 = consensus.head(30)
            y_pos = np.arange(len(top30))
            feat_list = top30.index.tolist()[::-1]
            bar_colors = [type_colors[_feature_type(f)] for f in feat_list]
            ax.barh(y_pos, top30['consensus_rank'].values[::-1], color=bar_colors, alpha=0.85, edgecolor='white', linewidth=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feat_list, fontsize=9)
            ax.set_xlabel('Consensus Rank (MI + SHAP average, lower = better)')
            ax.set_title('Top 30 Features — MI+SHAP Consensus Ranking (330 features)')
            for i, (feat, row) in enumerate(top30.iloc[::-1].iterrows()):
                ax.text(row['consensus_rank'] + 0.3, i, f"{row['consensus_rank']:.1f}", va='center', fontsize=8)
            # Legend for feature types
            from matplotlib.patches import Patch
            present_types = sorted(set(_feature_type(f) for f in top30.index))
            legend_patches = [Patch(facecolor=type_colors[t], label=t, alpha=0.85) for t in present_types]
            ax.legend(handles=legend_patches, loc='lower right', fontsize=9, title='Feature Type')
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'consensus_ranking_top30.{ext}'), dpi=300, bbox_inches='tight')
            plt.close()

            # ===== PLOT 2: Val R² by model and feature count =====
            fig, ax = plt.subplots(figsize=(10, 6))
            feat_labels = sorted(set(r['features'] for r in all_results), key=lambda x: int(x.split('_')[1]) if x.startswith('top') else 9999)
            x = np.arange(len(feat_labels))
            w = 0.25
            colors = {'XGB_Global': '#3498db', 'XGB_Cluster': '#e67e22', 'EBM': '#2ecc71'}
            for i, model_name in enumerate(['XGB_Global', 'XGB_Cluster', 'EBM']):
                vals = [next(r['val_r2'] for r in all_results if r['model'] == model_name and r['features'] == fl) for fl in feat_labels]
                bars = ax.bar(x + (i - 1) * w, vals, w, label=model_name, color=colors[model_name], alpha=0.85)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(feat_labels, rotation=15)
            ax.set_ylabel('Validation R²')
            ax.set_title('Model Comparison — Validation R² by Feature Count')
            ax.legend()
            ax.set_ylim(0.55, 0.78)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'val_r2_comparison.{ext}'), dpi=300, bbox_inches='tight')
            plt.close()

            # ===== PLOT 3: All metrics (R², RMSE, MAPE, SMAPE) for all_330 only =====
            all330 = [r for r in all_results if 'all_' in r['features']]
            fig, axes = plt.subplots(1, 4, figsize=(20, 6))
            model_names = [r['model'] for r in all330]
            bar_colors = [colors[m] for m in model_names]
            metrics = [
                ('val_r2', 'Validation R²', True),
                ('rmse', 'RMSE', False),
                ('mape', 'MAPE (%)', False),
                ('smape', 'SMAPE (%)', False),
            ]
            for ax, (key, title, higher_better) in zip(axes, metrics):
                vals = [r[key] for r in all330]
                bars = ax.bar(model_names, vals, color=bar_colors, alpha=0.85)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(vals) - min(vals)) * 0.03,
                            f'{v:.3f}' if key in ('val_r2', 'rmse') else f'{v:.1f}',
                            ha='center', va='bottom', fontsize=10)
                ax.set_title(title, fontsize=12)
                best_idx = vals.index(max(vals) if higher_better else min(vals))
                bars[best_idx].set_edgecolor('red')
                bars[best_idx].set_linewidth(2.5)
                # Zoom in: set y-limits around the data range
                val_range = max(vals) - min(vals)
                ax.set_ylim(min(vals) - val_range * 0.5, max(vals) + val_range * 0.4)
            plt.suptitle('All Metrics — 330 Features (red border = best)', fontsize=14, y=1.02)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'all_metrics_330.{ext}'), dpi=300, bbox_inches='tight')
            plt.close()

            # ===== PLOT 4: Overfitting gap comparison =====
            fig, ax = plt.subplots(figsize=(10, 6))
            for i, model_name in enumerate(['XGB_Global', 'XGB_Cluster', 'EBM']):
                vals = [next(r['gap'] for r in all_results if r['model'] == model_name and r['features'] == fl) for fl in feat_labels]
                bars = ax.bar(x + (i - 1) * w, vals, w, label=model_name, color=colors[model_name], alpha=0.85)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(feat_labels, rotation=15)
            ax.set_ylabel('Train-Val Gap (lower = less overfitting)')
            ax.set_title('Overfitting Gap by Model and Feature Count')
            ax.legend()
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'overfitting_gap.{ext}'), dpi=300, bbox_inches='tight')
            plt.close()

            print(f"\nPlots saved: consensus_ranking_top30, val_r2_comparison, all_metrics_330, overfitting_gap")

            elapsed = time.time() - start_time
            print(f"\n{'='*80}")
            print(f"=== Completed in {elapsed:.1f}s ===")
            print(f"{'='*80}")
            print(f"Results saved to: {output_path}")

            return all_results

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_baseline_flow(self):
        """Run baseline analysis flow (classification or regression)"""
        print("=== Starting baseline flow ===")
        start_time = time.time()

        # Get column names from config
        target_column = self.config.get("target_column", "score")
        sequence_column = self.config.get("sequence_column", "Sequence")
        print(f"DEBUG: Using target column: {target_column}")
        print(f"DEBUG: Using sequence column: {sequence_column}")

        # Initialize feature adder
        print("DEBUG: Initializing feature adder")
        self.feature_adder = FeatureAdder()
        train_data, val_data = self.load_data()
        # One-hot encode sequences for training data
        print("DEBUG: One-hot encoding training sequences")
        X_train_onehot = self.feature_adder.one_hot_encode_sequences(train_data)
        print(f"DEBUG: Training features shape: {X_train_onehot.shape}")
        y_train = train_data[target_column].values

        # One-hot encode sequences for validation data
        if val_data is not None:
            print("DEBUG: One-hot encoding validation sequences")
            if self.val_data is not None:
                if self.val_processor is None:
                    self.val_processor = ValDataProcessor(feature_adder=self.feature_adder)
                X_val_onehot = self.val_processor.process_one_hot_encoding(val_data, X_train_onehot.columns)
                y_val = val_data[target_column].values
            else:
                X_val_onehot = self.feature_adder.one_hot_encode_sequences(val_data)
                y_val = val_data[target_column].values
        else:
            print("WARNING: No validation data available. Using training data for validation.")
            X_val_onehot, y_val = X_train_onehot, y_train

        # Save encoded data
        print("DEBUG: Saving encoded data")
        self.save_results(X_train_onehot, "X_train_onehot", "features")
        self.save_results(X_val_onehot, "X_val_onehot", "features")
        self.save_results(y_train, "y_train", "features")
        self.save_results(y_val, "y_val", "features")

        # Store for later use
        self.X_train_onehot = X_train_onehot
        self.X_val_onehot = X_val_onehot
        self.y_train = y_train
        self.y_val = y_val
        self.data = train_data
        self.val_data = val_data
        if 'score' in train_data.columns:
            self.score = train_data['score']

        # Determine model type
        model_type = self._determine_model_type()

        # Build model
        if model_type == "classification":
            cls_config = self.config.get("model", {}).get("classification", {})
            common_config = self.config.get("model", {}).get("common", {})
            params = {
                'objective': cls_config.get('objective', 'binary:logistic'),
                'eval_metric': cls_config.get('eval_metric', 'auc'),
                'n_estimators': cls_config.get('n_estimators', 100),
                'learning_rate': cls_config.get('learning_rate', 0.1),
                'max_depth': cls_config.get('max_depth', 4),
                'scale_pos_weight': cls_config.get('scale_pos_weight', 1),
                'subsample': common_config.get('subsample', 0.8),
                'colsample_bytree': common_config.get('colsample_bytree', 0.8),
                'random_state': common_config.get('random_state', 42)
            }
            baseline_model = xgb.XGBClassifier(**params)
            print("DEBUG: Created XGBClassifier for baseline")
        else:
            reg_config = self.config.get("model", {}).get("regression", {})
            common_config = self.config.get("model", {}).get("common", {})
            params = {
                'objective': reg_config.get('objective', 'reg:squarederror'),
                'eval_metric': reg_config.get('eval_metric', 'rmse'),
                'n_estimators': reg_config.get('n_estimators', 100),
                'learning_rate': reg_config.get('learning_rate', 0.1),
                'max_depth': reg_config.get('max_depth', 5),
                'subsample': common_config.get('subsample', 0.8),
                'colsample_bytree': common_config.get('colsample_bytree', 0.8),
                'random_state': common_config.get('random_state', 42)
            }
            baseline_model = xgb.XGBRegressor(**params)
            print("DEBUG: Created XGBRegressor for baseline")

        # Train baseline
        print("DEBUG: Fitting baseline model")
        baseline_model.fit(
            X_train_onehot,
            y_train,
            eval_set=[(X_val_onehot, y_val)],
            verbose=self.config.get("verbose", True)
        )

        # Save model
        model_path = self._path("models", "baseline_model.json")
        baseline_model.save_model(model_path)
        print(f"DEBUG: Saved baseline model to {model_path}")

        # Evaluate
        print("DEBUG: Evaluating baseline model")
        self.model_evaluator = ModelEvaluator()
        if model_type == "classification":
            baseline_metrics = self.model_evaluator.evaluate_classification_model(
                baseline_model, X_val_onehot, y_val, model_name="Baseline (One-Hot Encoding)"
            )
        else:
            baseline_metrics = self.model_evaluator.evaluate_regression_model(
                baseline_model, X_val_onehot, y_val, model_name="Baseline (One-Hot Encoding)"
            )

        # Store
        self.baseline_model = baseline_model
        self.model_type = model_type

        end_time = time.time()
        print(f"SUCCESS: Baseline flow completed in {end_time - start_time:.2f} seconds")
        return X_train_onehot, X_val_onehot, y_train, y_val, baseline_model, baseline_metrics
    

    def run_comparative_model_evaluation(self):
        """Train and compare models on full, reduced, and selected feature sets (regression or classification)."""
        print("=== Starting comparative model evaluation ===")
        start_time = time.time()

        results = {}
        learning_curves = {}
        self.preparing = ModelEvaluator()
        self.ploter = DataVisualizer()

        results_path = self._results_base()
        features_dir = os.path.join(results_path, "features")

        # Ensure targets present
        target_col_cfg = self.config.get('target_column', 'score')
        if (not hasattr(self, 'y_train') or self.y_train is None) or (not hasattr(self, 'y_val') or self.y_val is None):
            try:
                y_train_path = os.path.join(features_dir, 'y_train.csv')
                y_val_path = os.path.join(features_dir, 'y_val.csv')
                if os.path.exists(y_train_path):
                    ytr = pd.read_csv(y_train_path)
                    self.y_train = ytr[target_col_cfg] if target_col_cfg in ytr.columns else ytr.iloc[:, 0]
                    print(f"DEBUG: Loaded y_train from {y_train_path}")
                if os.path.exists(y_val_path):
                    yv = pd.read_csv(y_val_path)
                    self.y_val = yv[target_col_cfg] if target_col_cfg in yv.columns else yv.iloc[:, 0]
                    print(f"DEBUG: Loaded y_val from {y_val_path}")
            except Exception as e:
                print(f"WARNING: Could not load cached targets: {e}")

        base_params = self.config.get("model_params", {
            'max_depth': 6,
            'eta': 0.1,
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'seed': 42
        })
        if not hasattr(self, 'model_type') or self.model_type is None:
            self.model_type = self._determine_model_type()
        is_classification = (self.model_type == 'classification')
        if is_classification:
            cls_cfg = self.config.get('model', {}).get('classification', {})
            base_params.update({
                'objective': cls_cfg.get('objective', 'binary:logistic'),
                'eval_metric': cls_cfg.get('eval_metric', 'auc')
            })

        tuning_cfg = self.config.get("tuning", {})
        params = dict(base_params)
        num_rounds = 100
        early_stop_rounds = 10
        tuned_params_path = os.path.join(results_path, 'models', 'tuned_params.json')
        if tuning_cfg.get('use_tuned_params', True) and os.path.exists(tuned_params_path):
            try:
                with open(tuned_params_path, 'r') as f:
                    tuned_blob = json.load(f)
                params.update(tuned_blob.get('params', {}))
                num_rounds = int(tuned_blob.get('num_boost_round', num_rounds))
                early_stop_rounds = int(tuned_blob.get('early_stopping_rounds', early_stop_rounds))
                print(f"DEBUG: Loaded tuned params from {tuned_params_path}")
            except Exception as e:
                print(f"WARNING: Failed to load tuned params: {e}")
        print(f"DEBUG: Training meta -> rounds={num_rounds}, early_stop={early_stop_rounds}")

        def _prepare_feature_matrix(attr_base, cache_name):
            Xtr = getattr(self, attr_base, None)
            Xval = getattr(self, attr_base.replace('train', 'val'), None)
            if Xtr is None or Xval is None:
                try:
                    tr_path = os.path.join(features_dir, f'X_train_{cache_name}.csv')
                    val_path = os.path.join(features_dir, f'X_val_{cache_name}.csv')
                    if os.path.exists(tr_path) and os.path.exists(val_path):
                        Xtr = pd.read_csv(tr_path); Xval = pd.read_csv(val_path)
                        setattr(self, f'X_train_{cache_name}', Xtr)
                        setattr(self, f'X_val_{cache_name}', Xval)
                        print(f"DEBUG: Loaded cached {cache_name} features")
                except Exception as e:
                    print(f"WARNING: Failed loading {cache_name} features: {e}")
            return getattr(self, f'X_train_{cache_name}', None), getattr(self, f'X_val_{cache_name}', None)

        def _train_eval(feature_key, label):
            Xtr, Xval = _prepare_feature_matrix(f'X_train_{feature_key}', feature_key)
            if Xtr is None or Xval is None:
                print(f"WARNING: {label} feature set not available")
                return
            for drop_col in ["F488 Median (Median)", 'score']:
                if drop_col in Xtr.columns: Xtr.drop(columns=[drop_col], inplace=True)
                if drop_col in Xval.columns: Xval.drop(columns=[drop_col], inplace=True)
            dtrain, dval, _ = self.preparing.prepare_data_for_xgboost(Xtr, Xval, self.y_train, self.y_val)
            evals_result = {}
            model_obj = xgb.train(
                params,
                dtrain,
                num_boost_round=num_rounds,
                evals=[(dtrain, 'Train'), (dval, 'Validation')],
                evals_result=evals_result,
                early_stopping_rounds=early_stop_rounds
            )
            # Learning curves capture
            train_metrics = evals_result.get('Train', {})
            metric_key = None
            if is_classification:
                for cand in ['auc', 'logloss', 'error']:
                    if cand in train_metrics:
                        metric_key = cand; break
            else:
                if 'rmse' in train_metrics: metric_key = 'rmse'
            if metric_key:
                learning_curves[feature_key] = {
                    f'train_{metric_key}': evals_result['Train'][metric_key],
                    f'val_{metric_key}': evals_result['Validation'][metric_key]
                }
            # Metrics
            y_pred_raw = model_obj.predict(dval)
            if is_classification:
                y_prob = y_pred_raw
                y_pred_cls = (y_prob > 0.5).astype(int)
                metrics = {
                    'accuracy': float(accuracy_score(self.y_val, y_pred_cls)),
                    'f1': float(f1_score(self.y_val, y_pred_cls))
                }
                try:
                    if len(np.unique(self.y_val)) == 2:
                        metrics['auc'] = float(roc_auc_score(self.y_val, y_prob))
                except Exception:
                    pass
            else:
                metrics = self.preparing.calculate_metrics(self.y_val, y_pred_raw)
            # Feature importance plot
            fi_path = os.path.join(results_path, 'models', f'feature_importance_{feature_key}.png')
            self.ploter.plot_feature_importance(model_obj, label, save_path=fi_path)
            results[feature_key] = { 'model': model_obj, 'metrics': metrics, 'n_features': Xtr.shape[1] }
            print(f"DONE: {label} model trained. Metrics: {metrics}")

        print("\nEvaluating model with FULL FEATURE SET...")
        _train_eval('full', 'Full Feature Set')
        print("\nEvaluating model with K-MER SELECTED FEATURES...")
        _train_eval('reduced', 'K-mer Selected Features')
        print("\nEvaluating model with COMPREHENSIVELY SELECTED FEATURES...")
        _train_eval('selected', 'Selected Features')

        # Comparison dataframe
        print("\n=== Model Comparison Results ===")
        comparison_rows = []
        for name, res in results.items():
            row = {'model': name, 'n_features': res['n_features']}
            if is_classification:
                row.update({k: res['metrics'].get(k) for k in ['accuracy','auc','f1']})
                print(f"{name}: Acc={res['metrics'].get('accuracy'):.4f} AUC={res['metrics'].get('auc')} F1={res['metrics'].get('f1')}")
            else:
                row.update({k: res['metrics'].get(k) for k in ['rmse','r2','mae']})
                print(f"{name}: RMSE={res['metrics'].get('rmse'):.4f} R2={res['metrics'].get('r2'):.4f}")
            comparison_rows.append(row)
        comparison_df = pd.DataFrame(comparison_rows)
        os.makedirs(os.path.join(results_path, 'models'), exist_ok=True)
        comp_csv = os.path.join(results_path, 'models', 'model_comparison.csv')
        comparison_df.to_csv(comp_csv, index=False)
        print(f"Comparison results saved to: {comp_csv}")

        # Plot comparison
        try:
            if is_classification:
                plt.figure(figsize=(10,6))
                acc_vals = comparison_df['accuracy']
                names = [f"{m}\n({n})" for m,n in zip(comparison_df['model'], comparison_df['n_features'])]
                plt.bar(names, acc_vals, color=['#3498db','#2ecc71','#e74c3c'])
                plt.ylabel('Accuracy'); plt.title('Model Comparison - Accuracy')
                plt.tight_layout()
            else:
                fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,5))
                names = [f"{m}\n({n})" for m,n in zip(comparison_df['model'], comparison_df['n_features'])]
                ax1.bar(names, comparison_df['rmse'], color=['#3498db','#2ecc71','#e74c3c'])
                ax1.set_title('RMSE'); ax1.set_ylabel('RMSE (lower better)')
                ax2.bar(names, comparison_df['r2'], color=['#3498db','#2ecc71','#e74c3c'])
                ax2.set_title('R²'); ax2.set_ylabel('R² (higher better)')
                plt.tight_layout()
            plot_path = os.path.join(results_path, 'models', 'model_comparison_plot.png')
            plt.savefig(plot_path); plt.close(); print(f"Comparison plot saved to: {plot_path}")
        except Exception as e:
            print(f"WARNING: Failed comparison plot: {e}")

        # Choose best
        if len(results)==0:
            print("ERROR: No models trained")
            return None, {}, {}
        if is_classification:
            best_idx = comparison_df['accuracy'].idxmax()
            best_model_type = comparison_df.loc[best_idx,'model']
            print(f"Best model: {best_model_type} (Accuracy={comparison_df.loc[best_idx,'accuracy']:.4f})")
        else:
            best_idx = comparison_df['rmse'].idxmin()
            best_model_type = comparison_df.loc[best_idx,'model']
            print(f"Best model: {best_model_type} (RMSE={comparison_df.loc[best_idx,'rmse']:.4f})")

        # Save all + best
        models_dir = os.path.join(results_path, 'models')
        os.makedirs(models_dir, exist_ok=True)
        for m_type, entry in results.items():
            try:
                model_obj = entry['model']
                save_path = os.path.join(models_dir, f"{m_type}_features_model.json")
                model_obj.save_model(save_path)
                meta = {
                    'model_type': m_type,
                    'metrics': entry['metrics'],
                    'n_features': entry['n_features'],
                    'model_path': save_path
                }
                with open(os.path.join(models_dir, f"{m_type}_model_info.json"), 'w') as f:
                    json.dump(meta, f, indent=4)
                print(f"Saved {m_type} model to {save_path}")
            except Exception as e:
                print(f"WARNING: Failed saving {m_type}: {e}")
        self.model = results[best_model_type]['model']
        self.model_metrics = results[best_model_type]['metrics']
        self.best_features_type = best_model_type
        best_model_path = os.path.join(models_dir, 'best_model.json')
        self.model.save_model(best_model_path)
        with open(os.path.join(models_dir,'best_model_info.json'),'w') as f:
            json.dump({
                'best_model_type': best_model_type,
                'best_features_type': best_model_type,
                'metrics': self.model_metrics,
                'model_path': best_model_path
            }, f, indent=4)
        print(f"Saved best model + info ({best_model_type})")

        end_time = time.time()
        print(f"Comparative model evaluation completed in {end_time - start_time:.2f} seconds")
        return comparison_df, results, learning_curves
    
