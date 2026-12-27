"""
SequenceWorkflowsMixin — extracted from PrimaseDataWorkflow.py

Methods related to sequence generation and RL.
"""

import os
import re
import time
import pickle
import traceback
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from collections import Counter
from itertools import product
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.decomposition import PCA
from scipy.stats import mannwhitneyu, spearmanr
from scipy import stats
from src.preprocessing.CorrelationFilterClass import CorrelationFilter
from src.analysis.correlation_robustness import correlation_robustness

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import pickle
import traceback
import re
from collections import Counter
from itertools import product
from sklearn.metrics import (mean_squared_error, r2_score)
from sklearn.decomposition import PCA
from scipy.stats import mannwhitneyu, spearmanr
from scipy import stats
from src.preprocessing.CorrelationFilterClass import CorrelationFilter
from src.analysis.correlation_robustness import correlation_robustness


class SequenceWorkflowsMixin:
    """Mixin providing sequence workflow methods for SequenceAnalysisManager."""

    def validate_centers_by_rescue_mutagenesis(self, residual_results, model=None, 
                                           top_n_high=5, top_n_low=5, 
                                           verbose=True):
        """
        Validate HIGH-confidence centers using Rescue Mutagenesis.
        
        Tests if replacing LOW-scoring centers with HIGH-confidence centers
        improves predictions - a "gain of function" experiment.
        
        Args:
            residual_results: Dict returned from analyze_center_effect_via_residuals()
            model: Trained model (if None, will train a simple one)
            top_n_high: Number of HIGH-confidence centers to test (default 5)
            top_n_low: Number of LOW-confidence centers to test (default 5)
            verbose: Print detailed output
        
        Returns:
            Dict with summary and detailed results
        """        
        if verbose:
            print("="*80)
            print("🔬 RESCUE MUTAGENESIS VALIDATION")
            print("="*80)
            print("\nConcept: If HIGH-confidence centers are truly active sites,")
            print("         replacing LOW-scoring centers with them should IMPROVE predictions!")
            print("="*80)
        
        # Extract data from residual results
        center_residuals = residual_results['center_residuals']
        df = residual_results['full_data']
        
        # Get HIGH and LOW confidence centers
        high_conf_centers = center_residuals[
            center_residuals['confidence'] == 'HIGH'
        ].nlargest(top_n_high, 'mean_residual')['center'].tolist()
        
        low_conf_centers = center_residuals[
            center_residuals['confidence'].isin(['LOW', 'VERY_LOW'])
        ].nsmallest(top_n_low, 'mean_residual')['center'].tolist()
        
        if len(high_conf_centers) == 0:
            print("❌ ERROR: No HIGH-confidence centers found!")
            return None
        
        if len(low_conf_centers) == 0:
            print("❌ ERROR: No LOW-confidence centers found!")
            return None
        
        if verbose:
            print(f"\n📊 Testing strategy:")
            print(f"  HIGH-confidence (rescue donors): {high_conf_centers}")
            print(f"  LOW-confidence (rescue targets): {low_conf_centers}")
        
        # Train model if not provided
        if model is None:
            if verbose:
                print(f"\n  Training simple global model...")
            
            # Use the same feature extraction as in residuals
            def extract_features(sequences):
                """Extract simple k-mer and composition features."""
                features_list = []

                for seq in sequences:
                    features = {}
                    
                    # Composition
                    seq_len = len(seq)
                    features['A_frac'] = seq.count('A') / seq_len
                    features['C_frac'] = seq.count('C') / seq_len
                    features['G_frac'] = seq.count('G') / seq_len
                    features['T_frac'] = seq.count('T') / seq_len
                    
                    # k-mers (2, 3, 4)
                    for k in [2, 3, 4]:
                        kmers = [seq[i:i+k] for i in range(len(seq)-k+1)]
                        kmer_counts = Counter(kmers)
                        n_kmers = len(kmers)
                        
                        for kmer, count in kmer_counts.items():
                            features[f'kmer_{k}_{kmer}'] = count / n_kmers
                    
                    features_list.append(features)
                
                return pd.DataFrame(features_list).fillna(0)
            
            X_train = extract_features(df['full_sequence'].values)
            y_train = df['score'].values
            
            model = xgb.XGBRegressor(
                n_estimators=60,
                max_depth=3,
                learning_rate=0.05,
                random_state=42
            )
            model.fit(X_train, y_train, verbose=False)
            
            if verbose:
                print(f"  ✓ Model trained (R²={r2_score(y_train, model.predict(X_train)):.4f})")
        else:
            # Use provided feature extraction
            def extract_features(sequences):
                features_list = []
                
                for seq in sequences:
                    features = {}
                    seq_len = len(seq)
                    features['A_frac'] = seq.count('A') / seq_len
                    features['C_frac'] = seq.count('C') / seq_len
                    features['G_frac'] = seq.count('G') / seq_len
                    features['T_frac'] = seq.count('T') / seq_len
                    
                    for k in [2, 3, 4]:
                        kmers = [seq[i:i+k] for i in range(len(seq)-k+1)]
                        kmer_counts = Counter(kmers)
                        n_kmers = len(kmers)
                        
                        for kmer, count in kmer_counts.items():
                            features[f'kmer_{k}_{kmer}'] = count / n_kmers
                    
                    features_list.append(features)
                
                return pd.DataFrame(features_list).fillna(0)
        
        # ===== RUN RESCUE EXPERIMENTS =====
        results_summary = []
        detailed_results = {}
        
        for low_center in low_conf_centers:
            if verbose:
                print(f"\n{'='*80}")
                print(f"TARGET: {low_center} (Low-scoring center)")
                print(f"{'='*80}")
            
            # Get sequences with this LOW center
            low_center_seqs = df[df['center'] == low_center].copy()
            
            if len(low_center_seqs) == 0:
                if verbose:
                    print(f"  ⚠️  No sequences found with center {low_center}")
                continue
            
            if verbose:
                print(f"  Found {len(low_center_seqs)} sequences with {low_center}")
            
            # Original predictions
            X_original = extract_features(low_center_seqs['full_sequence'].values)
            y_true = low_center_seqs['score'].values
            y_pred_original = model.predict(X_original)
            
            original_mean_pred = y_pred_original.mean()
            original_r2 = r2_score(y_true, y_pred_original)
            original_rmse = np.sqrt(mean_squared_error(y_true, y_pred_original))
            
            if verbose:
                print(f"\n  Original performance:")
                print(f"    Mean true score:  {y_true.mean():.4f}")
                print(f"    Mean prediction:  {original_mean_pred:.4f}")
                print(f"    R²:               {original_r2:.4f}")
                print(f"    RMSE:             {original_rmse:.4f}")
            
            # Try replacing with each HIGH-confidence center
            rescue_results = []
            
            for high_center in high_conf_centers:
                if verbose:
                    print(f"\n  🧬 Rescue attempt: {low_center} → {high_center}")
                
                # Create "rescued" sequences
                rescued_seqs = []
                for seq in low_center_seqs['full_sequence'].values:
                    rescued_seq = seq[:15] + high_center + seq[18:]
                    rescued_seqs.append(rescued_seq)
                
                # Predict on rescued sequences
                X_rescued = extract_features(rescued_seqs)
                y_pred_rescued = model.predict(X_rescued)
                
                # Calculate improvement
                rescued_mean_pred = y_pred_rescued.mean()
                rescued_r2 = r2_score(y_true, y_pred_rescued)
                rescued_rmse = np.sqrt(mean_squared_error(y_true, y_pred_rescued))
                
                # Metrics
                delta_pred = rescued_mean_pred - original_mean_pred
                delta_r2 = rescued_r2 - original_r2
                delta_rmse = original_rmse - rescued_rmse
                
                # How close to actual high_center performance?
                high_center_actual_score = df[df['center'] == high_center]['score'].mean()
                closeness = 1 - abs(rescued_mean_pred - high_center_actual_score) / high_center_actual_score
                
                rescue_results.append({
                    'low_center': low_center,
                    'high_center': high_center,
                    'original_pred': original_mean_pred,
                    'rescued_pred': rescued_mean_pred,
                    'delta_pred': delta_pred,
                    'delta_r2': delta_r2,
                    'delta_rmse': delta_rmse,
                    'closeness_to_target': closeness,
                    'significant_improvement': delta_pred > 0.05 and delta_r2 > 0.02
                })
                
                if verbose:
                    print(f"    Rescued prediction: {rescued_mean_pred:.4f} ({delta_pred:+.4f})")
                    print(f"    Δ R²:               {delta_r2:+.4f}")
                    print(f"    Δ RMSE:             {delta_rmse:+.4f}")
                    
                    if delta_pred > 0.05 and delta_r2 > 0.02:
                        print(f"    ✅ SIGNIFICANT IMPROVEMENT!")
                    elif delta_pred > 0.02:
                        print(f"    ⚠️  Moderate improvement")
                    else:
                        print(f"    ❌ No significant improvement")
            
            # Find best rescue
            rescue_df = pd.DataFrame(rescue_results)
            best_rescue = rescue_df.loc[rescue_df['delta_pred'].idxmax()]
            
            if verbose:
                print(f"\n  🏆 BEST RESCUE for {low_center}:")
                print(f"    Replace with: {best_rescue['high_center']}")
                print(f"    Improvement:  {best_rescue['delta_pred']:+.4f} ({best_rescue['delta_pred']/original_mean_pred*100:+.1f}%)")
                print(f"    New R²:       {original_r2:.4f} → {original_r2 + best_rescue['delta_r2']:.4f}")
            
            detailed_results[low_center] = rescue_df
            
            # Summary for this low center
            results_summary.append({
                'low_center': low_center,
                'best_high_center': best_rescue['high_center'],
                'improvement': best_rescue['delta_pred'],
                'improvement_pct': (best_rescue['delta_pred']/original_mean_pred)*100,
                'significant': best_rescue['significant_improvement'],
                'n_sequences': len(low_center_seqs)
            })
        
        # ===== OVERALL SUMMARY =====
        print("\n" + "="*80)
        print("📊 RESCUE MUTAGENESIS SUMMARY")
        print("="*80)
        
        summary_df = pd.DataFrame(results_summary).sort_values('improvement', ascending=False)
        
        print(f"\n{'Low Center':<12} {'→ Best Rescue':<15} {'Improvement':<15} {'Significant?':<15} {'N':<6}")
        print("-"*70)
        for _, row in summary_df.iterrows():
            sig = "✅ YES" if row['significant'] else "❌ NO"
            print(f"{row['low_center']:<12} → {row['best_high_center']:<13} "
                f"{row['improvement']:+.4f} ({row['improvement_pct']:+5.1f}%)  {sig:<15} {row['n_sequences']:<6}")
        
        # Statistics
        n_significant = summary_df['significant'].sum()
        n_total = len(summary_df)
        pct_rescued = (n_significant / n_total) * 100 if n_total > 0 else 0
        
        print(f"\n📈 Statistics:")
        print(f"  Total LOW centers tested:     {n_total}")
        print(f"  Successfully rescued:         {n_significant} ({pct_rescued:.1f}%)")
        print(f"  Average improvement:          {summary_df['improvement'].mean():+.4f}")
        print(f"  Max improvement:              {summary_df['improvement'].max():+.4f}")
        
        if pct_rescued > 70:
            print(f"\n✅ STRONG EVIDENCE: {pct_rescued:.0f}% of LOW centers significantly improved!")
            print(f"   → HIGH-confidence centers are likely TRUE active sites!")
        elif pct_rescued > 50:
            print(f"\n✅ MODERATE EVIDENCE: {pct_rescued:.0f}% of LOW centers improved")
        else:
            print(f"\n⚠️  WEAK EVIDENCE: Only {pct_rescued:.0f}% of LOW centers improved")
        
        # ===== VISUALIZATION =====
        self._create_rescue_plots(summary_df, detailed_results, high_conf_centers)
        
        # ===== SAVE RESULTS =====
        output_dir = self._path("rescue_mutagenesis")
        os.makedirs(output_dir, exist_ok=True)
        
        summary_df.to_csv(os.path.join(output_dir, 'rescue_summary.csv'), index=False)
        
        for low_center, rescue_df in detailed_results.items():
            rescue_df.to_csv(os.path.join(output_dir, f'rescue_details_{low_center}.csv'), index=False)
        
        print(f"\n✓ Saved results to: {output_dir}")
        
        return {
            'summary': summary_df,
            'detailed': detailed_results,
            'pct_rescued': pct_rescued,
            'high_conf_centers': high_conf_centers,
            'low_conf_centers': low_conf_centers
        }



    def _create_rescue_plots(self, summary_df, detailed_results, high_conf_centers):
        """Create visualization of rescue mutagenesis results."""
        
        output_dir = self._path("rescue_mutagenesis")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Improvement heatmap
        ax = axes[0, 0]
        
        low_centers = summary_df['low_center'].unique()
        
        # Build matrix
        matrix = []
        for low_c in low_centers:
            row = []
            rescue_data = detailed_results[low_c]
            for high_c in high_conf_centers:
                improvement = rescue_data[rescue_data['high_center'] == high_c]['delta_pred'].values
                row.append(improvement[0] if len(improvement) > 0 else 0)
            matrix.append(row)
        
        # Heatmap
        im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=-0.05, vmax=0.15)
        ax.set_xticks(np.arange(len(high_conf_centers)))
        ax.set_yticks(np.arange(len(low_centers)))
        ax.set_xticklabels(high_conf_centers, rotation=45, ha='right')
        ax.set_yticklabels(low_centers)
        ax.set_xlabel('HIGH-confidence Center (Rescue)', fontsize=12)
        ax.set_ylabel('LOW-scoring Center (Target)', fontsize=12)
        ax.set_title('Rescue Mutagenesis: Improvement Matrix', fontsize=14)
        
        # Add values
        for i in range(len(low_centers)):
            for j in range(len(high_conf_centers)):
                ax.text(j, i, f'{matrix[i][j]:+.3f}',
                    ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im, ax=ax, label='Δ Prediction')
        
        # Plot 2: Bar chart of improvements
        ax = axes[0, 1]
        
        colors = ['green' if sig else 'red' for sig in summary_df['significant']]
        bars = ax.barh(summary_df['low_center'], summary_df['improvement'], 
                    color=colors, alpha=0.7, edgecolor='black')
        
        ax.axvline(0, color='black', linestyle='-', linewidth=1)
        ax.axvline(0.05, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Significance threshold')
        ax.set_xlabel('Improvement (Δ Prediction)', fontsize=12)
        ax.set_ylabel('LOW-scoring Center', fontsize=12)
        ax.set_title('Improvement per LOW Center', fontsize=14)
        ax.legend()
        ax.grid(False)
        
        # Add value labels
        for i, (bar, imp) in enumerate(zip(bars, summary_df['improvement'])):
            ax.text(imp + 0.002, i, f'{imp:+.3f}',
                va='center', ha='left' if imp > 0 else 'right',
                fontsize=9)
        
        # Plot 3: Best rescue per LOW center
        ax = axes[1, 0]
        
        rescue_pairs = [f"{row['low_center']}→{row['best_high_center']}" 
                    for _, row in summary_df.iterrows()]
        
        colors = ['green' if sig else 'orange' for sig in summary_df['significant']]
        bars = ax.bar(range(len(rescue_pairs)), summary_df['improvement_pct'], 
                    color=colors, alpha=0.7, edgecolor='black')
        
        ax.set_xticks(range(len(rescue_pairs)))
        ax.set_xticklabels(rescue_pairs, rotation=45, ha='right')
        ax.set_ylabel('Improvement (%)', fontsize=12)
        ax.set_title('Best Rescue per LOW Center (% improvement)', fontsize=14)
        ax.axhline(0, color='black', linestyle='-', linewidth=1)
        ax.grid(False)
        
        # Plot 4: Summary text
        ax = axes[1, 1]
        ax.axis('off')
        
        n_significant = summary_df['significant'].sum()
        n_total = len(summary_df)
        pct_rescued = (n_significant / n_total) * 100 if n_total > 0 else 0
        
        summary_text = "🔬 RESCUE MUTAGENESIS SUMMARY\n\n"
        summary_text += f"Total LOW centers:      {n_total}\n"
        summary_text += f"Successfully rescued:   {n_significant} ({pct_rescued:.1f}%)\n"
        summary_text += f"Average improvement:    {summary_df['improvement'].mean():+.4f}\n"
        summary_text += f"Max improvement:        {summary_df['improvement'].max():+.4f}\n\n"
        summary_text += f"{'─'*40}\n\n"
        
        if pct_rescued > 70:
            summary_text += "✅ STRONG EVIDENCE\n\n"
            summary_text += "HIGH-confidence centers\n"
            summary_text += "significantly improve\n"
            summary_text += "LOW-scoring centers!\n\n"
            summary_text += "→ Likely TRUE active sites!"
        elif pct_rescued > 50:
            summary_text += "✅ MODERATE EVIDENCE\n\n"
            summary_text += "Moderate improvement\n"
            summary_text += "observed.\n\n"
            summary_text += "→ Possible active sites"
        else:
            summary_text += "⚠️  WEAK EVIDENCE\n\n"
            summary_text += "Limited improvement.\n\n"
            summary_text += "→ Further validation needed"
        
        ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
            fontsize=12, verticalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', 
                        facecolor='lightgreen' if pct_rescued > 70 else 'wheat', 
                        alpha=0.3))
        
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, 'rescue_mutagenesis_results.png')
        fig.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot: {plot_path}")
        plt.close()


    def build_smart_gt_sequence(self, center, seq_length, center_positions, top_kmers, k=3):
        """
        Build 100% GT sequence using top correlated k-mers.
        
        Strategy:
        1. Place center at specified position
        2. Build left by chaining k-mers (overlap by k-1)
        3. Build right by chaining k-mers (overlap by k-1)
        4. Result: 100% GT, enriched with high-correlation k-mers
        
        Parameters:
        -----------
        center : str
            Center motif (e.g., 'GGT', 'GTC')
        seq_length : int
            Total sequence length (e.g., 30)
        center_positions : tuple
            (start, end) for center placement
        top_kmers : list
            Top correlated GT k-mers
        k : int
            K-mer size (must match len of k-mers in top_kmers)
            
        Returns:
        --------
        str
            Generated sequence (100% GT)
        """
        center_start, center_end = center_positions
        
        # Initialize with center
        seq_list = [None] * seq_length
        for i, nuc in enumerate(center):
            seq_list[center_start + i] = nuc
        
        # === BUILD LEFT (backwards from center) ===
        pos = center_start - 1
        while pos >= 0:
            # Find k-mers that can connect
            if pos + k <= seq_length:
                # Get context (what's already placed to the right)
                context = []
                for i in range(pos + 1, min(pos + k, seq_length)):
                    if seq_list[i] is not None:
                        context.append(seq_list[i])
                    else:
                        break
                
                if len(context) >= k - 1:
                    # Need k-mer that ends with this context
                    context_str = ''.join(context)
                    matching = [km for km in top_kmers if km[-(len(context)):] == context_str]
                    
                    if matching:
                        chosen = np.random.choice(matching)
                    else:
                        chosen = np.random.choice(top_kmers)
                    
                    # Place first base of chosen k-mer
                    seq_list[pos] = chosen[0]
                else:
                    # Not enough context, pick random from top k-mers
                    chosen = np.random.choice(top_kmers)
                    seq_list[pos] = chosen[0]
            else:
                # Near edge, just use G or T
                seq_list[pos] = np.random.choice(['G', 'T'])
            
            pos -= 1
        
        # === BUILD RIGHT (forwards from center) ===
        pos = center_end
        while pos < seq_length:
            # Find k-mers that can connect
            if pos >= k - 1:
                # Get context (what's already placed to the left)
                context = []
                for i in range(max(0, pos - k + 1), pos):
                    if seq_list[i] is not None:
                        context.append(seq_list[i])
                    else:
                        break
                
                if len(context) >= k - 1:
                    # Need k-mer that starts with this context
                    context_str = ''.join(context)
                    matching = [km for km in top_kmers if km[:len(context_str)] == context_str]
                    
                    if matching:
                        chosen = np.random.choice(matching)
                    else:
                        chosen = np.random.choice(top_kmers)
                    
                    # Place last base of chosen k-mer
                    seq_list[pos] = chosen[-1]
                else:
                    # Not enough context
                    chosen = np.random.choice(top_kmers)
                    seq_list[pos] = chosen[-1]
            else:
                # Near edge
                seq_list[pos] = np.random.choice(['G', 'T'])
            
            pos += 1
        
        # Fill any remaining Nones (shouldn't happen, but just in case)
        for i in range(seq_length):
            if seq_list[i] is None:
                seq_list[i] = np.random.choice(['G', 'T'])
        
        return ''.join(seq_list)





    def generate_top_binding_candidates(self,
                                    n_candidates=10,
                                    use_cluster_aware=True,
                                    sequence_length=30,
                                    center_positions=(15, 18),
                                    verbose=True,
                                    seed=42):
        """
        Generate top candidate sequences for biochemical validation.

        Uses cluster-aware model (8 specialized models) for best predictions.
        Similar structure to run_cluster_aware_training for consistency.
        """
        import numpy as np
        # Reproducibility: candidate generation must be deterministic.
        np.random.seed(seed)

        print("=" * 80)
        print("=== GENERATING TOP BINDING CANDIDATES ===")
        print("=" * 80)
        
        try:
            # ===== STEP 1: LOAD CLUSTER MODELS =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 1: Loading cluster models...")
                print("=" * 80)

            if use_cluster_aware:
                cluster_model_dir = self._path('cluster_aware_training')
                
                # Check if cluster models exist
                cluster_0_file = os.path.join(cluster_model_dir, 'cluster_0_model.pkl')
                
                if not os.path.exists(cluster_0_file):
                    print(f"❌ ERROR: Cluster models not found at {cluster_model_dir}")
                    print("   Please run 'run_cluster_aware_training()' first!")
                    use_cluster_aware = False
                else:
                    # Load all 8 cluster models
                    cluster_models = {}
                    for i in range(8):
                        model_file = os.path.join(cluster_model_dir, f'cluster_{i}_model.pkl')
                        with open(model_file, 'rb') as f:
                            cluster_models[i] = pickle.load(f)
                    
                    # ✅ Load training feature names
                    model_dir = self._path('enhanced_best_model')
                    X_train_file = os.path.join(model_dir, 'X_train_combined.csv')
                    
                    if not os.path.exists(X_train_file):
                        model_dir = self._path('baseline_comparison_cv')
                        X_train_file = os.path.join(model_dir, 'X_train_combined.csv')
                    
                    if not os.path.exists(X_train_file):
                        print(f"❌ ERROR: Training features not found!")
                        return None
                    
                    # Load just the column names (not the data)
                    training_feature_names = pd.read_csv(X_train_file, nrows=0).columns.tolist()
                    
                    if verbose:
                        print(f"✓ Loaded 8 cluster-specific models")
                        print(f"  From: {cluster_model_dir}/")
                        print(f"✓ Loaded training feature names ({len(training_feature_names)} features)")

            # ===== STEP 2: LOAD PCA & K-MEANS (for cluster assignment) =====
            if use_cluster_aware:
                if verbose:
                    print("\n" + "=" * 80)
                    print("STEP 2: Loading PCA & K-means for cluster assignment...")
                    print("=" * 80)
                
                pca_dir = self._path('pca_analysis')
                pca_model_file = os.path.join(pca_dir, 'pca_model.pkl')
                kmeans_file = os.path.join(pca_dir, 'kmeans_model.pkl')
                pca_features_file = os.path.join(pca_dir, 'pca_feature_names.pkl')
                n_pcs_file = os.path.join(pca_dir, 'clustering_n_pcs.pkl')
                
                required_files = [pca_model_file, kmeans_file, pca_features_file, n_pcs_file]
                if not all(os.path.exists(f) for f in required_files):
                    print(f"❌ ERROR: Required PCA files not found!")
                    print("   Please run 'run_pca_clustering_analysis()' first!")
                    return None
                
                with open(pca_model_file, 'rb') as f:
                    pca_model = pickle.load(f)
                with open(kmeans_file, 'rb') as f:
                    kmeans_model = pickle.load(f)
                with open(pca_features_file, 'rb') as f:
                    pca_feature_names = pickle.load(f)
                with open(n_pcs_file, 'rb') as f:
                    n_pcs = pickle.load(f)
                
                if verbose:
                    print(f"✓ Loaded PCA model")
                    print(f"✓ Loaded K-means model (k=8)")
                    print(f"✓ Loaded {len(pca_feature_names)} PCA feature names")
                    print(f"✓ Using {n_pcs} principal components")

            # ===== STEP 3: LOAD RESIDUAL ANALYSIS =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 3: Loading center candidates from residual analysis...")
                print("=" * 80)
            
            residual_file = self._path('residual_analysis', 'center_residuals.csv')
            
            if not os.path.exists(residual_file):
                print(f"❌ ERROR: Residual analysis not found!")
                return None
                        
            residuals_df = pd.read_csv(residual_file)
            top_centers = residuals_df.head(15)['center'].tolist()
            
            # Define groups
            top_5_pca = top_centers[:5]
            diverse_centers = [c for c in top_centers[5:15]] #if c not in control_centers]
            
            if verbose:
                print(f"✓ Top 5 PCA centers: {top_5_pca}")
                # print(f"✓ Control centers: {len(control_centers)} unique 3-mers")
                print(f"✓ Diverse centers: {diverse_centers}")
            
            # ===== STEP 4: GENERATE SEQUENCES =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 4: Generating candidate sequences (SMART VERSION)...")
                print("=" * 80)

            # Load top GT k-mers from correlations
            print("  Loading top correlated GT-only 3-mers...")
            top_kmers_3 = self.load_top_gt_kmers_from_correlations(k=3, top_n=20)

            center_start, center_end = center_positions
            candidates = []

            all_centers = {
                'Top_PBM': top_5_pca,
                # 'Control': control_centers,
                'Diverse': diverse_centers
            }

            n_per = {'Top_PBM': 50, # 'Control': 20,
                      'Diverse': 50}

            for group_name, centers in all_centers.items():
                if verbose:
                    print(f"  Generating {group_name} group ({len(centers)} centers)...")
                
                for center in centers:
                    for i in range(n_per[group_name]):
                        # ✅ SMART GENERATION: 100% GT, chained k-mers
                        sequence = self.build_smart_gt_sequence(
                            center=center,
                            seq_length=sequence_length,
                            center_positions=center_positions,
                            top_kmers=top_kmers_3,
                            k=3
                        )
                        
                        # Verify 100% GT
                        gt_frac = (sequence.count('G') + sequence.count('T')) / len(sequence)
                        
                        candidates.append({
                            'sequence': sequence,
                            'center': center,
                            'group': group_name,
                            'gt_frac': gt_frac
                        })

            candidates_df = pd.DataFrame(candidates)

            if verbose:
                print(f"\n✓ Generated {len(candidates_df)} candidate sequences")
                print(f"  Group breakdown:")
                for group in ['Top_PBM', 'Control', 'Diverse']:
                    count = (candidates_df['group'] == group).sum()
                    print(f"    {group}: {count}")
                
                # Verify GT content
                mean_gt = candidates_df['gt_frac'].mean()
                min_gt = candidates_df['gt_frac'].min()
                print(f"\n  GT content: mean={mean_gt*100:.1f}%, min={min_gt*100:.1f}%")
                
                # Count 100% GT sequences
                perfect_gt = (candidates_df['gt_frac'] == 1.0).sum()
                print(f"  Perfect 100% GT: {perfect_gt}/{len(candidates_df)} ({perfect_gt/len(candidates_df)*100:.1f}%)")


            # ===== STEP 5: EXTRACT K-MER FEATURES (for cluster assignment) =====
            if use_cluster_aware:
                if verbose:
                    print("\n" + "=" * 80)
                    print("STEP 5: Extracting k-mer features for cluster assignment...")
                    print("=" * 80)
                
                # Extract k-mer fractions (NO PREFIX - just the k-mer sequence!)
                def get_kmer_fractions(seq, k_values=[2,3,4,5,6]):
                    fractions = {}
                    for k in k_values:
                        kmers = [seq[i:i+k] for i in range(len(seq)-k+1)]
                        counts = Counter(kmers)
                        total = len(kmers)
                        for kmer, count in counts.items():
                            # ✅ Just the k-mer itself, no prefix!
                            fractions[kmer] = count / total
                    return fractions
                
                kmer_features_list = []
                for seq in candidates_df['sequence'].values:
                    kmer_features_list.append(get_kmer_fractions(seq))
                
                kmer_features_df = pd.DataFrame(kmer_features_list).fillna(0)
                
                # Align with PCA training features
                kmer_features_aligned = kmer_features_df.reindex(columns=pca_feature_names, fill_value=0)
                
                if verbose:
                    print(f"✓ Extracted k-mer features")
                    print(f"  Features extracted: {kmer_features_df.shape[1]}")
                    print(f"  Features aligned: {kmer_features_aligned.shape[1]}")
                    print(f"  Sample features: {list(kmer_features_df.columns[:5])}")
            # ===== STEP 6: ASSIGN TO CLUSTERS =====
            if use_cluster_aware:
                if verbose:
                    print("\n" + "=" * 80)
                    print("STEP 6: Assigning sequences to clusters...")
                    print("=" * 80)
                
                # PCA transform (returns all components)
                X_pca_full = pca_model.transform(kmer_features_aligned.values)
                
                # Take only first n_pcs components (same as clustering training)
                X_pca = X_pca_full[:, :n_pcs]
                
                if verbose:
                    print(f"  PCA shape: {X_pca_full.shape[1]} components -> using first {n_pcs}")
                
                # K-means assignment
                cluster_labels = kmeans_model.predict(X_pca)
                candidates_df['cluster'] = cluster_labels
                
                if verbose:
                    print(f"✓ Assigned to clusters")
                    unique, counts = np.unique(cluster_labels, return_counts=True)
                    for cluster_id, count in zip(unique, counts):
                        print(f"  Cluster {cluster_id}: {count} sequences")

            # ===== STEP 7: EXTRACT FEATURES FOR PREDICTION =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 7: Extracting features for prediction...")
                print("=" * 80)

            # ✅ CREATE FAKE IDs (required for structural features)
            candidates_df['ID'] = candidates_df.apply(
                lambda row: f"{row['center']}_GT_0_Rep1",
                axis=1
            )

            # ✅ FIX COLUMN NAME: 'sequence' → 'Sequence'
            candidates_df['Sequence'] = candidates_df['sequence']

            # Now extract features...
            print("Extracting structural features from ID...")
            X_candidates_struct = self.extract_structural_features_from_id(
                candidates_df,
                include_full_ohe=False
            )

            print("Extracting statistical features...")
            baseline_dir = self._path('baseline_comparison_cv')
            motif_file = os.path.join(baseline_dir, 'train_motifs.txt')

            if os.path.exists(motif_file):
                with open(motif_file, 'r') as f:
                    train_motifs = [line.strip() for line in f.readlines()]
                print(f"  ✓ Loaded {len(train_motifs)} train motifs")
            else:
                train_motifs = None
                print("  ⚠️  WARNING: train_motifs.txt not found, using None")

            X_candidates_stats, _ = self.extract_statistical_features(
                candidates_df,
                is_training=False,
                motif_list=train_motifs
            )

            print("Extracting enhanced statistical features...")
            X_candidates_enhanced = self.extract_enhanced_statistical_features(
                candidates_df,
                is_training=False
            )

            # ✅ COMBINE (same order as training!)
            print("Combining all feature types...")
            X_candidates_combined = pd.concat([
                X_candidates_struct,
                X_candidates_stats,
                X_candidates_enhanced
            ], axis=1)

            # Remove duplicate columns
            X_candidates_combined = X_candidates_combined.loc[:, ~X_candidates_combined.columns.duplicated()]

            if verbose:
                print(f"\n✓ Feature extraction complete:")
                print(f"  Structural:  {X_candidates_struct.shape[1]} features")
                print(f"  Statistical: {X_candidates_stats.shape[1]} features")
                print(f"  Enhanced:    {X_candidates_enhanced.shape[1]} features")
                print(f"  Combined:    {X_candidates_combined.shape[1]} features (unique)")

            # ✅ ALIGN WITH TRAINING FEATURES
            X_candidates = X_candidates_combined.reindex(columns=training_feature_names, fill_value=0)

            if verbose:
                print(f"\n  After alignment with training:")
                print(f"    Shape: {X_candidates.shape}")
                print(f"    Expected: {len(training_feature_names)} features")
                print(f"    Match: {X_candidates.shape[1] == len(training_feature_names)}")
                
                # Verify diversity
                print(f"\n  Sample diversity check:")
                print(f"    Row 0 sum: {X_candidates.iloc[0].sum():.2f}")
                print(f"    Row 1 sum: {X_candidates.iloc[1].sum():.2f}")
                print(f"    Row 2 sum: {X_candidates.iloc[2].sum():.2f}")
                print(f"    All different? {len(set([X_candidates.iloc[i].sum() for i in range(3)])) == 3}")


            # ===== STEP 8: MAKE PREDICTIONS =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 8: Making predictions...")
                print("=" * 80)

            if use_cluster_aware:
                # Predict using cluster-specific models (hard assignment)
                if verbose:
                    print("  Using cluster-specific models (hard assignment)...")
                
                y_pred = np.zeros(len(candidates_df))
                
                for cluster_id in range(8):
                    mask = candidates_df['cluster'] == cluster_id
                    n_in_cluster = mask.sum()
                    
                    if n_in_cluster > 0:
                        if verbose:
                            print(f"\n  Cluster {cluster_id}: {n_in_cluster} sequences")
                            print(f"    Model expects: {cluster_models[cluster_id].n_features_in_} features")
                            print(f"    We're providing: {X_candidates.shape[1]} features")
                        
                        # Predict
                        cluster_preds = cluster_models[cluster_id].predict(X_candidates.values[mask])
                        y_pred[mask] = cluster_preds
                        
                        # Check prediction diversity
                        if verbose:
                            unique_preds = np.unique(cluster_preds)
                            print(f"    Unique predictions: {len(unique_preds)}")
                            if len(unique_preds) <= 5:
                                print(f"    Prediction values: {unique_preds}")
                
                if verbose:
                    print(f"\n✓ Cluster-aware predictions complete")
                    print(f"  Total predictions: {len(y_pred)}")
                    print(f"  Prediction range: [{y_pred.min():.3f}, {y_pred.max():.3f}]")
                    print(f"  Unique predictions: {len(np.unique(y_pred))}")

            # ✅ ADD PREDICTIONS TO DATAFRAME (THIS WAS MISSING!)
            candidates_df['predicted_score'] = y_pred

            if verbose:
                print(f"\n✓ Added predictions to candidates DataFrame")

            # ===== STEP 9: SELECT TOP CANDIDATES =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 9: Selecting top candidates (balanced strategy)...")
                print("=" * 80)
            
            # Balanced: equal from each group
            n_per_group = n_candidates // 3
            remainder = n_candidates % 3
            
            top_pca = candidates_df[candidates_df['group'] == 'Top_PBM'].nlargest(
                n_per_group + (1 if remainder > 0 else 0), 'predicted_score'
            )
            # top_control = candidates_df[candidates_df['group'] == 'Control'].nlargest(
                # n_per_group + (1 if remainder > 1 else 0), 'predicted_score'
            # )
            top_diverse = candidates_df[candidates_df['group'] == 'Diverse'].nlargest(
                n_per_group, 'predicted_score'
            )
            
            final_candidates = pd.concat([top_pca, top_diverse])
            best_candidates = candidates_df.groupby('center')['predicted_score'].median()
            print("\nMedian predicted score per center:")
            print(best_candidates.sort_values(ascending=False))
            final_candidates = final_candidates.sort_values('predicted_score', ascending=False).reset_index(drop=True)
            final_candidates['rank'] = range(1, len(final_candidates) + 1)
            
            # ===== STEP 10: SAVE RESULTS =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 10: Saving results...")
                print("=" * 80)
            
            output_dir = self._path("sequence_generation")
            os.makedirs(output_dir, exist_ok=True)
            
            model_type = 'cluster_aware' if use_cluster_aware else 'global'
            output_file = os.path.join(output_dir, f'top_{n_candidates}_candidates_{model_type}.csv')
            final_candidates.to_csv(output_file, index=False)
            
            all_file = os.path.join(output_dir, f'all_candidates_{model_type}.csv')
            candidates_df.to_csv(all_file, index=False)
            
            output_dir = self._path("sequence_generation")
            median_file = os.path.join(output_dir, "center_median_scores.csv")
            best_candidates.sort_values(ascending=False).to_csv(median_file, header=['median_score'])
            
            if verbose:
                print(f"✓ Saved top candidates: {output_file}")
                print(f"✓ Saved all candidates: {all_file}")
                print(f"\n✓ Saved center medians to: {median_file}")

            # ===== DISPLAY RESULTS =====
            if verbose:
                print("\n" + "=" * 80)
                print(f"TOP {n_candidates} CANDIDATES FOR VALIDATION")
                print("=" * 80)
                
                print(f"\n{'Rank':<6} {'Center':<8} {'Group':<12} {'Score':<8} {'GT%':<6} {'Cluster':<9} {'Sequence'}")
                print("-" * 110)
                
                for _, row in final_candidates.iterrows():
                    cluster_str = f"C{int(row['cluster'])}" if 'cluster' in row else "N/A"
                    print(f"{int(row['rank']):<6} {row['center']:<8} {row['group']:<12} "
                        f"{row['predicted_score']:<8.3f} {row['gt_frac']*100:<6.1f} {cluster_str:<9} {row['sequence']}")
                
                print("\n" + "=" * 80)
                print("SUMMARY STATISTICS")
                print("=" * 80)
                print("\nBy Group:")
                print(final_candidates['group'].value_counts().to_string())
                print("\nBy Center:")
                print(final_candidates['center'].value_counts().to_string())
                
                if 'cluster' in final_candidates.columns:
                    print("\nBy Cluster:")
                    print(final_candidates['cluster'].value_counts().sort_index().to_string())
            
            print("\n" + "=" * 80)
            print("✓ SEQUENCE GENERATION COMPLETED!")
            print("=" * 80)
            print(f"\n🧬 Generated {len(final_candidates)} sequences ready for biochemical validation")
            print(f"📁 Results saved to: {output_dir}/")
            
            # ===== SELECT VALIDATION SET =====
            if verbose:
                print("\n" + "=" * 80)
                print("SELECTING BEST CENTERS FOR VALIDATION")
                print("=" * 80)

            # Top N centers by median
            top_n = 8
            best_centers_sorted = best_candidates.sort_values(ascending=False)
            top_centers = best_centers_sorted.head(top_n)

            print(f"\nTop {top_n} centers by median predicted score:")
            for i, (center, median) in enumerate(top_centers.items(), 1):
                count = (candidates_df['center'] == center).sum()
                print(f"  {i}. {center}: median={median:.4f} (n={count} sequences)")

            # Filter for validation
            validation_sequences = candidates_df[
                candidates_df['center'].isin(top_centers.index)
            ].copy()

            # Save
            validation_file = os.path.join(output_dir, "validation_sequences_top8.csv")
            validation_sequences.to_csv(validation_file, index=False)

            print(f"\n✅ Validation set: {len(validation_sequences)} sequences")
            print(f"   Saved to: {validation_file}")


            # ===== STEP 11: VISUALIZATION =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 11: Creating visualizations...")
                print("=" * 80)
            
            fig = plt.figure(figsize=(18, 5))
            gs = fig.add_gridspec(1, 3, hspace=0.3, wspace=0.3)
            
            # ===== Plot 1: Top Candidates - Sorted by Median =====
            ax1 = fig.add_subplot(gs[0, 0])
            
            # Sort final_candidates by median score per center
            final_with_median = final_candidates.copy()
            final_with_median['center_median'] = final_with_median['center'].map(best_candidates)
            final_with_median = final_with_median.sort_values('center_median', ascending=False)
            
            # Take top 7 for display
            top_display = final_with_median.head(7)
            x = np.arange(len(top_display))
            colors_map = {'Top_PBM': '#2ca02c', 'Diverse': '#ff7f0e'}
            colors = [colors_map[g] for g in top_display['group']]
            
            bars = ax1.bar(x, top_display['predicted_score'], color=colors, 
                          edgecolor='black', alpha=0.8, linewidth=1.5)
            ax1.set_xticks(x)
            # Label only with center name
            ax1.set_xticklabels([f"{row['center']}" for _, row in top_display.iterrows()],
                               rotation=45, ha='right', fontsize=11)
            ax1.set_ylabel('Predicted Score', fontsize=12)
            ax1.set_title(f'Top {len(top_display)} Candidates', fontsize=14)
            ax1.grid(False)
            
            # Add rank labels on bars
            for i, (idx, row) in enumerate(top_display.iterrows()):
                ax1.text(i, row['predicted_score'] + 0.01, f"#{i+1}", 
                        ha='center', va='bottom', fontsize=10)
            
            # ===== Plot 2: Top Centers - Median Scores =====
            ax2 = fig.add_subplot(gs[0, 1])
            top_15_centers = best_candidates.sort_values(ascending=False).head(15)
            colors = ['#d62728' if c in top_centers.index else '#1f77b4' 
                     for c in top_15_centers.index]
            y_pos = np.arange(len(top_15_centers))
            ax2.barh(y_pos, top_15_centers.values, color=colors, edgecolor='black', alpha=0.8, linewidth=1.5)
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(top_15_centers.index, fontsize=11)
            ax2.set_xlabel('Median Predicted Score', fontsize=12)
            ax2.set_title('Top 15 Centers (Red = Selected for Validation)', 
                         fontsize=14)
            ax2.grid(False)
            ax2.invert_yaxis()
            
            # ===== Plot 3: Center Statistics - Violin Plot =====
            ax3 = fig.add_subplot(gs[0, 2])
            top_10_for_violin = best_candidates.sort_values(ascending=False).head(10).index
            violin_data = [candidates_df[candidates_df['center'] == c]['predicted_score'].values 
                          for c in top_10_for_violin]
            parts = ax3.violinplot(violin_data, positions=range(len(top_10_for_violin)),
                                   showmeans=True, showmedians=True, widths=0.7)
            
            # Color the violins
            for pc in parts['bodies']:
                pc.set_facecolor('#87CEEB')
                pc.set_alpha(0.7)
            
            ax3.set_xticks(range(len(top_10_for_violin)))
            ax3.set_xticklabels(top_10_for_violin, rotation=45, ha='right', fontsize=11)
            ax3.set_ylabel('Predicted Score', fontsize=12)
            ax3.set_title('Score Distribution - Top 10 Centers', fontsize=14)
            ax3.grid(False)
            
            plt.suptitle('Sequence Generation Analysis', 
                        fontsize=16, y=1.02)
            
            # Save
            plot_file = os.path.join(output_dir, 'sequence_generation_analysis.png')
            fig.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close(fig)
            
            if verbose:
                print(f"✓ Saved visualization: {plot_file}")

            print("\n" + "=" * 80)
            print("✓ SEQUENCE GENERATION COMPLETED!")
            print("=" * 80)
            print(f"\n🧬 Generated {len(final_candidates)} sequences ready for biochemical validation")
            print(f"📁 Results saved to: {output_dir}/")            
            
            # ===== ADDITIONAL: Center Comparison Heatmap =====
            if verbose:
                print("\n  Creating center comparison heatmap...")
            
            fig2, ax = plt.subplots(figsize=(12, 8))
            
            # Prepare matrix data
            top_20_centers = best_candidates.sort_values(ascending=False).head(20).index
            stats_matrix = []
            stats_labels = []
            
            for center in top_20_centers:
                center_data = candidates_df[candidates_df['center'] == center]
                stats_matrix.append([
                    center_data['predicted_score'].mean(),
                    center_data['predicted_score'].median(),
                    center_data['predicted_score'].std(),
                    len(center_data),
                    center_data['predicted_score'].max(),
                    center_data['predicted_score'].min()
                ])
                stats_labels.append(center)
            
            stats_matrix = np.array(stats_matrix)
            
            # Normalize each column for better visualization
            stats_matrix_norm = (stats_matrix - stats_matrix.min(axis=0)) / (stats_matrix.max(axis=0) - stats_matrix.min(axis=0))
            
            im = ax.imshow(stats_matrix_norm, cmap='YlOrRd', aspect='auto')
            
            ax.set_xticks(np.arange(6))
            ax.set_xticklabels(['Mean', 'Median', 'Std', 'N', 'Max', 'Min'], 
                              fontsize=10)
            ax.set_yticks(np.arange(len(top_20_centers)))
            ax.set_yticklabels(stats_labels, fontsize=9)
            
            # Add text annotations
            for i in range(len(top_20_centers)):
                for j in range(6):
                    text = ax.text(j, i, f'{stats_matrix[i, j]:.2f}',
                                 ha="center", va="center", color="black", 
                                 fontsize=8)
            
            ax.set_title('Center Statistics Heatmap (Normalized)', 
                        fontsize=14)
            
            # Completely remove all grid lines
            ax.grid(False)
            
            plt.colorbar(im, ax=ax, label='Normalized Value')
            
            heatmap_file = os.path.join(output_dir, 'center_statistics_heatmap.png')
            fig2.savefig(heatmap_file, dpi=300, bbox_inches='tight')
            plt.close(fig2)                        
            if verbose:
                print(f"✓ Saved heatmap: {heatmap_file}")

            print("\n" + "=" * 80)
            print("✓ SEQUENCE GENERATION COMPLETED!")
            print("=" * 80)
            print(f"\n🧬 Generated {len(final_candidates)} sequences ready for biochemical validation")
            print(f"📁 Results saved to: {output_dir}/")


            return candidates_df


        except Exception as e:
            print(f"❌ ERROR: {e}")
            traceback.print_exc()
            return None




    def select_best_centers_for_validation(self,
                                        candidates_df,
                                        top_n=10,
                                        min_samples=20,
                                        w_mean=0.35,
                                        w_consistency=0.45,
                                        w_sample_size=0.20,
                                        bonus_for_large_n=True,
                                        large_n_threshold=30,
                                        verbose=True):
        """
        Automatically select best centers for validation using smart ranking.
        
        Parameters:
        -----------
        candidates_df : pd.DataFrame
            DataFrame with columns: center, predicted_score, n (number of sequences)
        top_n : int
            Number of top centers to return (default: 10)
        min_samples : int
            Minimum number of samples required per center (default: 20)
        w_mean : float
            Weight for mean score (default: 0.35)
        w_consistency : float
            Weight for consistency (1/std) (default: 0.45)
        w_sample_size : float
            Weight for sample size (default: 0.20)
        bonus_for_large_n : bool
            Give bonus to centers with n >= large_n_threshold (default: True)
        large_n_threshold : int
            Threshold for "large sample" bonus (default: 30)
        verbose : bool
            Print detailed statistics (default: True)
            
        Returns:
        --------
        pd.DataFrame
            Top centers with statistics and ranking
        """
        if verbose:
            print("="*80)
            print("AUTOMATED CENTER SELECTION FOR VALIDATION")
            print("="*80)
        
        # ===== STEP 1: CALCULATE CENTER STATISTICS =====
        if verbose:
            print("\nStep 1: Calculating center-level statistics...")
        
        center_stats = candidates_df.groupby('center')['predicted_score'].agg([
            ('n', 'count'),
            ('mean', 'mean'),
            ('median', 'median'),
            ('std', 'std'),
            ('min', 'min'),
            ('max', 'max'),
        ]).reset_index()
        
        # Calculate confidence intervals
        center_stats['ci_lower'] = center_stats.apply(
            lambda row: row['mean'] - 1.96 * row['std'] / np.sqrt(row['n']),
            axis=1
        )
        center_stats['ci_upper'] = center_stats.apply(
            lambda row: row['mean'] + 1.96 * row['std'] / np.sqrt(row['n']),
            axis=1
        )
        
        # Calculate LCB (Lower Confidence Bound)
        center_stats['lcb_1std'] = center_stats['mean'] - center_stats['std']
        
        if verbose:
            print(f"  ✓ Found {len(center_stats)} unique centers")
            print(f"  ✓ Total sequences: {center_stats['n'].sum()}")
        
        # ===== STEP 2: STATISTICAL TESTS =====
        if verbose:
            print("\nStep 2: Running statistical tests...")
        
        # ANOVA - test if centers have different means
        groups = [candidates_df[candidates_df['center'] == c]['predicted_score'].values 
                for c in center_stats['center'].tolist()]
        f_stat, p_anova = stats.f_oneway(*groups)
        
        if verbose:
            print(f"  ANOVA F-statistic: {f_stat:.4f}, p-value: {p_anova:.2e}")
            if p_anova < 0.001:
                print(f"  ✅ Centers have significantly different means (p < 0.001)")
            else:
                print(f"  ⚠️  Centers may not differ significantly (p >= 0.001)")
        
        # ===== STEP 3: SMART RANKING =====
        if verbose:
            print("\nStep 3: Computing smart ranking scores...")
        
        # Normalize features
        mean_min, mean_max = center_stats['mean'].min(), center_stats['mean'].max()
        std_min, std_max = center_stats['std'].min(), center_stats['std'].max()
        n_min, n_max = center_stats['n'].min(), center_stats['n'].max()
        
        center_stats['mean_norm'] = (center_stats['mean'] - mean_min) / (mean_max - mean_min)
        center_stats['std_norm'] = (center_stats['std'] - std_min) / (std_max - std_min)
        
        # Use log(n) to prevent large n from dominating
        center_stats['n_log'] = np.log(center_stats['n'])
        center_stats['n_norm'] = (center_stats['n_log'] - np.log(n_min)) / (np.log(n_max) - np.log(n_min))
        
        # Calculate quality score
        center_stats['quality_score'] = (
            w_mean * center_stats['mean_norm'] + 
            w_consistency * (1 - center_stats['std_norm']) +
            w_sample_size * center_stats['n_norm']
        )
        
        # Add bonus for large n
        if bonus_for_large_n:
            bonus = 0.1
            center_stats.loc[center_stats['n'] >= large_n_threshold, 'quality_score'] += bonus
            if verbose:
                n_with_bonus = (center_stats['n'] >= large_n_threshold).sum()
                print(f"  ✓ Added {bonus} bonus to {n_with_bonus} centers with n >= {large_n_threshold}")
        
        center_stats['quality_rank'] = center_stats['quality_score'].rank(ascending=False)
        
        if verbose:
            print(f"  ✓ Ranking formula: {w_mean:.0%} mean + {w_consistency:.0%} consistency + {w_sample_size:.0%} sample size")
        
        # ===== STEP 4: FILTER & RANK =====
        if verbose:
            print("\nStep 4: Filtering and ranking...")
        
        # Filter criteria
        median_mean = center_stats['mean'].median()
        
        filtered = center_stats[
            (center_stats['n'] >= min_samples) &
            (center_stats['mean'] >= median_mean)
        ].copy()
        
        # Sort by quality score
        filtered = filtered.sort_values('quality_score', ascending=False)
        
        # Take top N
        top_centers = filtered.head(top_n)
        
        if verbose:
            print(f"  ✓ Filtered: n >= {min_samples}, mean >= {median_mean:.4f} (median)")
            print(f"  ✓ Selected top {len(top_centers)} centers")
        
        # ===== STEP 5: SUMMARY =====
        if verbose:
            print("\n" + "="*80)
            print(f"TOP {len(top_centers)} CENTERS FOR VALIDATION")
            print("="*80)
            print(top_centers[['center', 'n', 'mean', 'std', 'lcb_1std', 
                            'quality_score', 'quality_rank']].to_string(index=False))
            
            print("\n" + "="*80)
            print("STATISTICAL SUMMARY")
            print("="*80)
            print(f"  Mean range: [{top_centers['mean'].min():.4f}, {top_centers['mean'].max():.4f}]")
            print(f"  Std range: [{top_centers['std'].min():.4f}, {top_centers['std'].max():.4f}]")
            print(f"  Sample size range: [{top_centers['n'].min()}, {top_centers['n'].max()}]")
            
            print(f"\n  Top center: {top_centers.iloc[0]['center']}")
            print(f"    Mean: {top_centers.iloc[0]['mean']:.4f}")
            print(f"    Std: {top_centers.iloc[0]['std']:.4f}")
            print(f"    LCB: {top_centers.iloc[0]['lcb_1std']:.4f}")
            print(f"    Quality: {top_centers.iloc[0]['quality_score']:.4f}")

        corr_file = self._path('eda', 'kmer_fraction_correlation', 'trinucleotide_correlations.csv')
        top_kmers_3 = pd.read_csv(corr_file)        # Generate focused set for validation:
        top_7 = top_kmers_3.head(7)['kmer'].tolist()
        print(f"\n🎯 Generating sequences for top {len(top_centers)} validated centers...")
        best_center_list = top_centers['center'].tolist()
        # Re-generate with only validated centers
        validated_seqs = [] 
        for center in best_center_list:
            for i in range(10):  # 10 sequences per validated center
                sequence = self.build_smart_gt_sequence(
                    center=center,
                    seq_length=30,
                    center_positions=(15, 18),
                    top_kmers=top_7,
                    k=3
                )
                validated_seqs.append({
                    'sequence': sequence,
                    'center': center,
                    'group': 'Validated'
                })
        validated_df = pd.DataFrame(validated_seqs)
        print(f"✓ Generated {len(validated_df)} sequences for validation")

        if not validated_df.empty:
            # Save validation candidates
            output_dir = self._path("candidate_generation")
            os.makedirs(output_dir, exist_ok=True)
            
            output_file = os.path.join(output_dir, "validation_candidates.csv")
            validated_df.to_csv(output_file, index=False)
            
            print(f"\n✓ Saved {len(validated_df)} validation candidates to:")
            print(f"  {output_file}")



        return top_centers






    def run_sequence_generation(self, xgb_params=None, n_episodes=50,
                                 top_centers=None, worst_centers=None,
                                 use_gpu=True, seed=None):
        """
        Generate candidate sequences using 4 complementary methods and compare.

        Methods:
        1. Greedy RL (baseline) — current hill-climbing approach
        2. Boltzmann RL — softmax exploration with temperature annealing
        3. Genetic Algorithm — population-based crossover + mutation
        4. Knowledge-Based — construct from EDA two-signal model rules

        Each method produces top 20 (maximize) + bottom 4 (minimize) candidates.
        Uses the shape-augmented model (372 features) for scoring.

        Parameters:
            xgb_params: XGBoost hyperparameters (Optuna-tuned)
            n_episodes: Episodes per center for RL methods (default 50)
            top_centers: List of 8 centers to maximize (auto-detected if None)
            worst_centers: List of 4 centers to minimize (auto-detected if None)
            use_gpu: Use GPU for XGBoost training and prediction
            seed: Random seed for reproducible RL candidate generation.
                  None (default) -> the config's `random_state` (42 if absent).
        """
        import xgboost as xgb
        from src.preprocessing.features_from_pipeline import create_features_from_sequence
        import time
        import numpy as np
        # Reproducibility: re-seed numpy at the top of the RL entry so output
        # depends only on the seed, not on which flows ran beforehand.
        if seed is None:
            seed = int(self.config.get("random_state", 42))
        np.random.seed(seed)

        print("=" * 80)
        print("SEQUENCE GENERATION — 4 Methods Comparison")
        print("=" * 80)

        output_dir = os.path.join(self._results_base(), "sequence_generation")
        os.makedirs(output_dir, exist_ok=True)

        # Default Optuna params
        if xgb_params is None:
            xgb_params = {
                'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                'min_child_weight': 8, 'gamma': 0.001,
                'reg_alpha': 0.703, 'reg_lambda': 2.02,
                'subsample': 0.785, 'colsample_bytree': 0.758,
            }

        # =====================================================================
        # STEP 1: Train shape-augmented model
        # =====================================================================
        print("\n[1/6] Training shape-augmented model...")

        # Try loading pre-computed augmented features; if not available, compute from scratch
        base_path = os.path.join(self._results_base(), "shape_augmented_model")
        aug_train_file = os.path.join(base_path, "X_train_augmented.csv")
        aug_val_file = os.path.join(base_path, "X_val_augmented.csv")

        y_train = self.data['score'].values
        y_val = self.val_data['score'].values

        if os.path.exists(aug_train_file) and os.path.exists(aug_val_file):
            print("  Loading pre-computed augmented features...")
            X_train_aug = pd.read_csv(aug_train_file)
            X_val_aug = pd.read_csv(aug_val_file)
        else:
            print("  Pre-computed features not found — computing from scratch...")
            # Compute structural features (center OHE, background, position OHE)
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            print(f"  Structural features: {X_train_struct.shape[1]}")

            # Compute statistical features (dinucs, trinucs, motifs, composition)
            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True)
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs)
            print(f"  Statistical features: {X_train_stats.shape[1]}")

            # Combine structural + statistical
            X_train_base = pd.concat([X_train_struct, X_train_stats], axis=1)
            X_val_base = pd.concat([X_val_struct, X_val_stats], axis=1)

            # Filter correlated base features
            filter_obj = CorrelationFilter(verbose=False)
            filter_base = filter_obj.remove_correlated_features(
                X_train_base, threshold=0.90, keep_strategy='variance',
                output_dir=output_dir, save_plots=False
            )
            X_train_base = filter_base['X_filtered']
            X_val_base = X_val_base[filter_base['kept_features']]

            print(f"  Base features total: {X_train_base.shape[1]}")

            # Compute shape features
            shape_train = self.extract_shape_summary_features(self.data)
            shape_val = self.extract_shape_summary_features(self.val_data)
            print(f"  Shape features: {shape_train.shape[1]}")

            # Concatenate base + shape
            X_train_aug = pd.concat([X_train_base.reset_index(drop=True),
                                     shape_train.reset_index(drop=True)], axis=1)
            X_val_aug = pd.concat([X_val_base.reset_index(drop=True),
                                   shape_val.reset_index(drop=True)], axis=1)

            # Remove duplicate columns
            dup_cols = X_train_aug.columns[X_train_aug.columns.duplicated()]
            if len(dup_cols) > 0:
                X_train_aug = X_train_aug.loc[:, ~X_train_aug.columns.duplicated()]
                X_val_aug = X_val_aug.loc[:, ~X_val_aug.columns.duplicated()]

            # Final correlation filter
            filter_result = filter_obj.remove_correlated_features(
                X_train_aug, threshold=0.90, keep_strategy='variance',
                output_dir=output_dir, save_plots=False
            )
            X_train_aug = filter_result['X_filtered']
            X_val_aug = X_val_aug[filter_result['kept_features']]
            print(f"  After correlation filter: {X_train_aug.shape[1]} features")

            # Save for future use
            os.makedirs(base_path, exist_ok=True)
            X_train_aug.to_csv(aug_train_file, index=False)
            X_val_aug.to_csv(aug_val_file, index=False)

        columns = X_train_aug.columns
        print(f"  Total features: {len(columns)}")

        # GPU check
        gpu_params = {}
        if use_gpu:
            try:
                test_model = xgb.XGBRegressor(device='cuda', n_estimators=2)
                test_model.fit(np.random.randn(10, 3), np.random.randn(10))
                gpu_params = {'device': 'cuda'}
                print("  GPU (CUDA) enabled")
            except Exception:
                print("  GPU not available, using CPU")

        # tree_method='hist' is the modern deterministic histogram algorithm
        # (works identically on CPU and GPU in XGBoost >= 2.0).
        model = xgb.XGBRegressor(**xgb_params, **gpu_params,
                                 tree_method='hist', random_state=seed)
        model.fit(X_train_aug.values, y_train)

        # Validate
        val_pred = model.predict(X_val_aug.values)
        from sklearn.metrics import r2_score, mean_squared_error
        val_r2 = r2_score(y_val, val_pred)
        print(f"  Model trained: Val R² = {val_r2:.4f}")

        # Save model
        import joblib
        model_path = os.path.join(output_dir, "shape_augmented_model.pkl")
        joblib.dump(model, model_path)
        print(f"  Model saved: {model_path}")

        # =====================================================================
        # STEP 2: Determine centers
        # =====================================================================
        print("\n[2/6] Selecting centers for generation...")

        if top_centers is None:
            # Use synthesis analysis findings — centers with GC step, ranked by enrichment
            sequences = self.data['Sequence'].values
            scores = self.data['score'].values
            high_mask = scores >= np.percentile(scores, 75)

            center_stats = {}
            for seq, score, is_high in zip(sequences, scores, high_mask):
                center = seq[15:18]
                if center not in center_stats:
                    center_stats[center] = {'scores': [], 'high_count': 0, 'total': 0}
                center_stats[center]['scores'].append(score)
                center_stats[center]['total'] += 1
                if is_high:
                    center_stats[center]['high_count'] += 1

            # Rank by enrichment ratio
            enrichment = []
            bg_rate = np.mean(high_mask)
            for center, stats in center_stats.items():
                if stats['total'] >= 20:
                    rate = stats['high_count'] / stats['total']
                    enrichment.append({
                        'center': center,
                        'enrichment': rate / bg_rate,
                        'mean_binding': np.mean(stats['scores']),
                        'n': stats['total']
                    })
            enrichment_df = pd.DataFrame(enrichment).sort_values('enrichment', ascending=False)
            top_centers = enrichment_df.head(20)['center'].tolist()
            print(f"  Top 20 centers (by enrichment): {top_centers}")

        if worst_centers is None:
            worst_df = enrichment_df.tail(10)
            worst_centers = worst_df['center'].tolist()
            print(f"  Bottom 10 centers: {worst_centers}")

        # =====================================================================
        # Helper: predict score for a sequence
        # =====================================================================
        def predict_score(sequence):
            features = create_features_from_sequence(sequence, columns)
            return model.predict(features.reshape(1, -1))[0]

        def predict_batch(sequences):
            features_list = [create_features_from_sequence(seq, columns) for seq in sequences]
            features = np.array(features_list)
            return model.predict(features)

        nucleotides = list('ACGT')
        seq_length = 30
        center_start = 15
        center_end = 18

        def get_neighbors(sequence, positions):
            neighbors = []
            for pos in positions:
                for nuc in nucleotides:
                    if nuc != sequence[pos]:
                        neighbors.append(sequence[:pos] + nuc + sequence[pos+1:])
            return neighbors

        bg_positions = list(range(center_start)) + list(range(center_end, seq_length))

        # =====================================================================
        # METHOD 1: Greedy RL (baseline)
        # =====================================================================
        print(f"\n[3/6] Method 1: Greedy RL ({n_episodes} episodes/center)...")
        t0 = time.time()

        greedy_results = []
        for ci, center in enumerate(top_centers + worst_centers):
            is_maximize = center in top_centers
            print(f"  [{ci+1}/{len(top_centers)+len(worst_centers)}] Center {center} ({'MAX' if is_maximize else 'MIN'})...", end='', flush=True)
            for ep in range(n_episodes):
                left = ''.join(np.random.choice(nucleotides, center_start))
                right = ''.join(np.random.choice(nucleotides, seq_length - center_end))
                sequence = left + center + right
                best_score = predict_score(sequence)
                initial_score = best_score

                for step in range(100):
                    neighbors = get_neighbors(sequence, bg_positions)
                    scores = predict_batch(neighbors)
                    if is_maximize:
                        best_idx = np.argmax(scores)
                        if scores[best_idx] > best_score:
                            sequence = neighbors[best_idx]
                            best_score = scores[best_idx]
                        else:
                            break
                    else:
                        worst_idx = np.argmin(scores)
                        if scores[worst_idx] < best_score:
                            sequence = neighbors[worst_idx]
                            best_score = scores[worst_idx]
                        else:
                            break

                greedy_results.append({
                    'method': 'greedy_rl',
                    'center': center,
                    'type': 'maximize' if is_maximize else 'minimize',
                    'sequence': sequence,
                    'initial_score': initial_score,
                    'final_score': best_score,
                    'episode': ep,
                    'steps': step + 1
                })

            scores_list = [r['final_score'] for r in greedy_results if r['center'] == center]
            if is_maximize:
                print(f" median={np.median(scores_list):.4f}, max={np.max(scores_list):.4f}")
            else:
                print(f" median={np.median(scores_list):.4f}, min={np.min(scores_list):.4f}")

        t_greedy = time.time() - t0
        print(f"  Greedy RL completed in {t_greedy:.1f}s")

        # =====================================================================
        # METHOD 2: Boltzmann RL (softmax exploration + temperature annealing)
        # =====================================================================
        print(f"\n[4/6] Method 2: Boltzmann RL ({n_episodes} episodes/center)...")
        t0 = time.time()

        boltzmann_results = []
        for ci, center in enumerate(top_centers + worst_centers):
            is_maximize = center in top_centers
            print(f"  [{ci+1}/{len(top_centers)+len(worst_centers)}] Center {center} ({'MAX' if is_maximize else 'MIN'})...", end='', flush=True)
            for ep in range(n_episodes):
                left = ''.join(np.random.choice(nucleotides, center_start))
                right = ''.join(np.random.choice(nucleotides, seq_length - center_end))
                sequence = left + center + right
                best_score = predict_score(sequence)
                initial_score = best_score
                best_sequence = sequence
                best_overall = best_score

                # Temperature annealing: start high (explore) → cool down (exploit)
                T_start = 0.05
                T_end = 0.001
                max_steps = 80

                for step in range(max_steps):
                    T = T_start * (T_end / T_start) ** (step / max_steps)
                    neighbors = get_neighbors(sequence, bg_positions)
                    scores = predict_batch(neighbors)

                    if is_maximize:
                        # Softmax probabilities proportional to exp(score / T)
                        logits = (scores - np.max(scores)) / T
                        probs = np.exp(logits)
                        probs = probs / probs.sum()
                        chosen_idx = np.random.choice(len(neighbors), p=probs)
                    else:
                        # For minimize: proportional to exp(-score / T)
                        logits = (-scores + np.min(scores)) / T
                        probs = np.exp(logits)
                        probs = probs / probs.sum()
                        chosen_idx = np.random.choice(len(neighbors), p=probs)

                    sequence = neighbors[chosen_idx]
                    current_score = scores[chosen_idx]

                    # Track best seen
                    if is_maximize and current_score > best_overall:
                        best_overall = current_score
                        best_sequence = sequence
                    elif not is_maximize and current_score < best_overall:
                        best_overall = current_score
                        best_sequence = sequence

                boltzmann_results.append({
                    'method': 'boltzmann_rl',
                    'center': center,
                    'type': 'maximize' if is_maximize else 'minimize',
                    'sequence': best_sequence,
                    'initial_score': initial_score,
                    'final_score': best_overall,
                    'episode': ep,
                    'steps': max_steps
                })

            scores_list = [r['final_score'] for r in boltzmann_results if r['center'] == center]
            if is_maximize:
                print(f" median={np.median(scores_list):.4f}, max={np.max(scores_list):.4f}")
            else:
                print(f" median={np.median(scores_list):.4f}, min={np.min(scores_list):.4f}")

        t_boltz = time.time() - t0
        print(f"  Boltzmann RL completed in {t_boltz:.1f}s")

        # =====================================================================
        # METHOD 3: Genetic Algorithm (population-based)
        # =====================================================================
        print(f"\n[5/6] Method 3: Genetic Algorithm...")
        t0 = time.time()

        ga_results = []
        pop_size = 40
        n_generations = 50
        mutation_rate = 0.08
        elite_frac = 0.15
        tournament_size = 4

        for ci, center in enumerate(top_centers + worst_centers):
            is_maximize = center in top_centers
            print(f"  [{ci+1}/{len(top_centers)+len(worst_centers)}] Center {center} ({'MAX' if is_maximize else 'MIN'})...", end='', flush=True)

            # Initialize population with random backgrounds
            population = []
            for _ in range(pop_size):
                left = ''.join(np.random.choice(nucleotides, center_start))
                right = ''.join(np.random.choice(nucleotides, seq_length - center_end))
                population.append(left + center + right)

            fitness = predict_batch(population)
            best_ever_seq = population[np.argmax(fitness)] if is_maximize else population[np.argmin(fitness)]
            best_ever_score = np.max(fitness) if is_maximize else np.min(fitness)

            for gen in range(n_generations):
                # Selection + crossover + mutation
                n_elite = max(2, int(pop_size * elite_frac))

                if is_maximize:
                    elite_idx = np.argsort(fitness)[-n_elite:]
                else:
                    elite_idx = np.argsort(fitness)[:n_elite]

                new_population = [population[i] for i in elite_idx]

                while len(new_population) < pop_size:
                    # Tournament selection for parents
                    def tournament():
                        candidates = np.random.choice(pop_size, tournament_size, replace=False)
                        if is_maximize:
                            return population[candidates[np.argmax(fitness[candidates])]]
                        else:
                            return population[candidates[np.argmin(fitness[candidates])]]

                    p1, p2 = tournament(), tournament()

                    # Uniform crossover on background positions only
                    child = list(p1)
                    for pos in bg_positions:
                        if np.random.random() < 0.5:
                            child[pos] = p2[pos]

                    # Mutation
                    for pos in bg_positions:
                        if np.random.random() < mutation_rate:
                            child[pos] = np.random.choice(nucleotides)

                    # Ensure center is preserved
                    child[center_start:center_end] = list(center)
                    new_population.append(''.join(child))

                population = new_population
                fitness = predict_batch(population)

                if is_maximize:
                    gen_best = np.max(fitness)
                    if gen_best > best_ever_score:
                        best_ever_score = gen_best
                        best_ever_seq = population[np.argmax(fitness)]
                else:
                    gen_worst = np.min(fitness)
                    if gen_worst < best_ever_score:
                        best_ever_score = gen_worst
                        best_ever_seq = population[np.argmin(fitness)]

            # Save top results from final population
            if is_maximize:
                sorted_idx = np.argsort(fitness)[::-1]
            else:
                sorted_idx = np.argsort(fitness)

            for rank, idx in enumerate(sorted_idx[:n_episodes]):
                ga_results.append({
                    'method': 'genetic_algorithm',
                    'center': center,
                    'type': 'maximize' if is_maximize else 'minimize',
                    'sequence': population[idx],
                    'initial_score': 0.0,
                    'final_score': fitness[idx],
                    'episode': rank,
                    'steps': n_generations
                })

            if is_maximize:
                print(f"  {center}: best={best_ever_score:.4f}, pop_median={np.median(fitness):.4f}")

        t_ga = time.time() - t0
        print(f"  Genetic Algorithm completed in {t_ga:.1f}s")

        # =====================================================================
        # METHOD 4: Knowledge-Based (EDA two-signal model)
        # =====================================================================
        print(f"\n[6/6] Method 4: Knowledge-Based Generation...")
        t0 = time.time()

        kb_results = []

        # Learn composition profiles from training data
        train_seqs = self.data['Sequence'].values
        train_scores = self.data['score'].values

        # Get positional nucleotide frequencies from top 10% binders
        top_mask = train_scores >= np.percentile(train_scores, 90)
        top_seqs = train_seqs[top_mask]
        bottom_mask = train_scores <= np.percentile(train_scores, 10)
        bottom_seqs = train_seqs[bottom_mask]

        # Compute per-position nucleotide probabilities for high binders
        nuc_to_idx = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        high_freq = np.zeros((seq_length, 4))
        for seq in top_seqs:
            for pos in range(seq_length):
                high_freq[pos, nuc_to_idx[seq[pos]]] += 1
        high_freq = high_freq / high_freq.sum(axis=1, keepdims=True)

        low_freq = np.zeros((seq_length, 4))
        for seq in bottom_seqs:
            for pos in range(seq_length):
                low_freq[pos, nuc_to_idx[seq[pos]]] += 1
        low_freq = low_freq / low_freq.sum(axis=1, keepdims=True)

        for center in top_centers + worst_centers:
            is_maximize = center in top_centers
            freq = high_freq if is_maximize else low_freq

            generated = []
            for ep in range(n_episodes * 3):  # Generate more, keep best
                bg = []
                for pos in range(seq_length):
                    if center_start <= pos < center_end:
                        bg.append(center[pos - center_start])
                    else:
                        bg.append(np.random.choice(nucleotides, p=freq[pos]))
                seq = ''.join(bg)
                generated.append(seq)

            scores_kb = predict_batch(generated)

            if is_maximize:
                sorted_idx = np.argsort(scores_kb)[::-1]
            else:
                sorted_idx = np.argsort(scores_kb)

            for rank, idx in enumerate(sorted_idx[:n_episodes]):
                kb_results.append({
                    'method': 'knowledge_based',
                    'center': center,
                    'type': 'maximize' if is_maximize else 'minimize',
                    'sequence': generated[idx],
                    'initial_score': 0.0,
                    'final_score': scores_kb[idx],
                    'episode': rank,
                    'steps': 0
                })

            if is_maximize:
                top_scores = scores_kb[sorted_idx[:n_episodes]]
                print(f"  {center}: best={np.max(top_scores):.4f}, median={np.median(top_scores):.4f}")

        t_kb = time.time() - t0
        print(f"  Knowledge-Based completed in {t_kb:.1f}s")

        # =====================================================================
        # COMPARISON: Aggregate results
        # =====================================================================
        print("\n" + "=" * 80)
        print("COMPARISON OF ALL 4 METHODS")
        print("=" * 80)

        all_results = pd.DataFrame(greedy_results + boltzmann_results + ga_results + kb_results)
        all_results.to_csv(os.path.join(output_dir, "all_generation_results.csv"), index=False)

        # Per-method summary for maximize
        max_results = all_results[all_results['type'] == 'maximize']
        min_results = all_results[all_results['type'] == 'minimize']

        method_summary = []
        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            m_data = max_results[max_results['method'] == method]
            if len(m_data) == 0:
                continue

            # Best per center, then overall
            best_per_center = m_data.groupby('center')['final_score'].max()
            method_summary.append({
                'method': method,
                'best_score': m_data['final_score'].max(),
                'median_best_per_center': best_per_center.median(),
                'mean_best_per_center': best_per_center.mean(),
                'best_center': m_data.loc[m_data['final_score'].idxmax(), 'center'],
                'best_sequence': m_data.loc[m_data['final_score'].idxmax(), 'sequence'],
            })

        summary_df = pd.DataFrame(method_summary).sort_values('best_score', ascending=False)

        print("\n--- MAXIMIZE: Best Score by Method ---")
        print(f"{'Method':<22} {'Best':>8} {'Med(best/center)':>18} {'Best Center':>12}")
        print("-" * 65)
        for _, row in summary_df.iterrows():
            print(f"{row['method']:<22} {row['best_score']:>8.4f} {row['median_best_per_center']:>18.4f} {row['best_center']:>12}")

        # Best overall
        overall_best = max_results.loc[max_results['final_score'].idxmax()]
        print(f"\nOverall best: {overall_best['sequence']}")
        print(f"  Method: {overall_best['method']}, Center: {overall_best['center']}, Score: {overall_best['final_score']:.4f}")

        # Best in actual training data for comparison
        best_train_idx = train_scores.argmax()
        print(f"\nBest in training data: {train_seqs[best_train_idx]}")
        print(f"  Score: {train_scores[best_train_idx]:.4f}")
        improvement = overall_best['final_score'] - train_scores[best_train_idx]
        print(f"  Generation improvement: {improvement:+.4f}")

        # =====================================================================
        # VALIDATION FILE: Top 20 + Bottom 4 per method
        # =====================================================================
        print("\n" + "=" * 80)
        print("VALIDATION CANDIDATES")
        print("=" * 80)

        validation_rows = []

        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            # Top 20: best sequence per center
            m_max = max_results[max_results['method'] == method]
            best_per_center = m_max.loc[m_max.groupby('center')['final_score'].idxmax()]
            best_per_center = best_per_center.sort_values('final_score', ascending=False)

            for rank, (_, row) in enumerate(best_per_center.head(20).iterrows(), 1):
                validation_rows.append({
                    'method': method,
                    'type': 'TOP',
                    'rank': rank,
                    'center': row['center'],
                    'sequence': row['sequence'],
                    'predicted_score': row['final_score'],
                })

            # Bottom 4
            m_min = min_results[min_results['method'] == method]
            if len(m_min) > 0:
                worst_per_center = m_min.loc[m_min.groupby('center')['final_score'].idxmin()]
                worst_per_center = worst_per_center.sort_values('final_score', ascending=True)
                for rank, (_, row) in enumerate(worst_per_center.head(4).iterrows(), 1):
                    validation_rows.append({
                        'method': method,
                        'type': 'BOTTOM',
                        'rank': rank,
                        'center': row['center'],
                        'sequence': row['sequence'],
                        'predicted_score': row['final_score'],
                    })

        validation_df = pd.DataFrame(validation_rows)
        val_file = os.path.join(output_dir, "validation_candidates.csv")
        validation_df.to_csv(val_file, index=False)
        print(f"Saved: {val_file}")

        # Print comparison table
        print("\n--- TOP 20 per method (best sequence per center) ---")
        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            m_rows = validation_df[(validation_df['method'] == method) & (validation_df['type'] == 'TOP')]
            if len(m_rows) > 0:
                scores = m_rows['predicted_score'].values
                print(f"  {method:<22}: max={scores[0]:.4f}, median={np.median(scores):.4f}, min={scores[-1]:.4f}")

        # =====================================================================
        # CONSENSUS: Sequences that appear across methods
        # =====================================================================
        print("\n--- CONSENSUS: Center agreement across methods ---")
        top_centers_by_method = {}
        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            m_rows = validation_df[(validation_df['method'] == method) & (validation_df['type'] == 'TOP')]
            top_centers_by_method[method] = set(m_rows.head(3)['center'].values)

        all_top3_centers = set()
        for centers in top_centers_by_method.values():
            all_top3_centers.update(centers)

        for c in sorted(all_top3_centers):
            methods_found = [m for m, centers in top_centers_by_method.items() if c in centers]
            print(f"  {c}: found in {len(methods_found)}/4 methods — {', '.join(methods_found)}")

        # =====================================================================
        # DIVERSITY ANALYSIS
        # =====================================================================
        print("\n--- SEQUENCE DIVERSITY (Hamming distance between top sequences) ---")
        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            m_rows = validation_df[(validation_df['method'] == method) & (validation_df['type'] == 'TOP')]
            seqs = m_rows['sequence'].values[:8]
            if len(seqs) < 2:
                continue
            distances = []
            for i in range(len(seqs)):
                for j in range(i + 1, len(seqs)):
                    d = sum(a != b for a, b in zip(seqs[i], seqs[j]))
                    distances.append(d)
            print(f"  {method:<22}: mean Hamming = {np.mean(distances):.1f}, min = {np.min(distances)}, max = {np.max(distances)}")

        # =====================================================================
        # PLOTS
        # =====================================================================
        print("\n--- Generating comparison plots ---")
        import matplotlib.pyplot as plt

        plot_dir = os.path.join(output_dir, "plots")
        os.makedirs(plot_dir, exist_ok=True)

        # Plot 1: Method comparison — best score per center
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Left: grouped bar chart — best score per center per method
        methods = ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']
        method_labels = ['Greedy RL', 'Boltzmann RL', 'Genetic Alg.', 'Knowledge-Based']
        colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0']

        x = np.arange(len(top_centers))
        width = 0.2
        for i, (method, label, color) in enumerate(zip(methods, method_labels, colors)):
            m_data = max_results[max_results['method'] == method]
            best_per = m_data.groupby('center')['final_score'].max()
            vals = [best_per.get(c, 0) for c in top_centers]
            axes[0].bar(x + i * width - 1.5 * width, vals, width, label=label, color=color)

        axes[0].set_xlabel('Center')
        axes[0].set_ylabel('Best Predicted Score')
        axes[0].set_title('Best Score per Center — 4 Methods')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(top_centers, rotation=45)
        axes[0].legend(fontsize=9)
        axes[0].grid(False)

        # Right: box plot of all final scores per method
        box_data = [max_results[max_results['method'] == m]['final_score'].values for m in methods]
        bp = axes[1].boxplot(box_data, labels=method_labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        axes[1].set_ylabel('Predicted Score')
        axes[1].set_title('Score Distribution — All Episodes')
        axes[1].grid(False)

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "method_comparison.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(plot_dir, "method_comparison.svg"), bbox_inches='tight')
        plt.close()

        # Plot 2: Convergence-like view — score vs episode for top center
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        best_center_name = summary_df.iloc[0]['best_center']

        for method, label, color in zip(methods[:2], method_labels[:2], colors[:2]):
            m_data = max_results[(max_results['method'] == method) & (max_results['center'] == best_center_name)]
            vals = m_data.sort_values('episode')['final_score'].values
            axes[0].plot(range(len(vals)), vals, 'o', label=label, color=color, alpha=0.6, markersize=4)
            axes[0].axhline(np.median(vals), color=color, linestyle='--', alpha=0.5)

        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Final Score')
        axes[0].set_title(f'Episode Scores — Center {best_center_name}')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Right: diversity scatter — score vs hamming from best
        for method, label, color in zip(methods, method_labels, colors):
            m_rows = validation_df[(validation_df['method'] == method) & (validation_df['type'] == 'TOP')]
            if len(m_rows) < 2:
                continue
            best_seq = m_rows.iloc[0]['sequence']
            hamming = [sum(a != b for a, b in zip(best_seq, seq)) for seq in m_rows['sequence'].values]
            axes[1].scatter(hamming, m_rows['predicted_score'].values, label=label, color=color, alpha=0.7, s=50)

        axes[1].set_xlabel('Hamming Distance from Best Sequence')
        axes[1].set_ylabel('Predicted Score')
        axes[1].set_title('Score vs Diversity (Top 8 per method)')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "convergence_diversity.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(plot_dir, "convergence_diversity.svg"), bbox_inches='tight')
        plt.close()

        # Plot 3: Two-signal analysis of generated sequences
        fig, ax = plt.subplots(figsize=(10, 7))

        for method, label, color in zip(methods, method_labels, colors):
            m_max = max_results[max_results['method'] == method]
            best_per = m_max.loc[m_max.groupby('center')['final_score'].idxmax()]
            seqs = best_per['sequence'].values
            scores = best_per['final_score'].values

            # Compute GT content in flanking for each
            gt_content = []
            gc_at_center = []
            for seq in seqs:
                flank = seq[:center_start] + seq[center_end:]
                gt = sum(1 for i in range(len(flank) - 1) if flank[i:i+2] == 'GT') / (len(flank) - 1)
                gt_content.append(gt)
                has_gc = 'GC' in seq[15:18]
                gc_at_center.append(has_gc)

            ax.scatter(gt_content, scores, c=color, label=label, alpha=0.7, s=80,
                      edgecolors='black', linewidth=0.5)

        ax.set_xlabel('Flanking GT Content')
        ax.set_ylabel('Predicted Binding Score')
        ax.set_title('Generated Sequences: Two-Signal Analysis')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "two_signal_generated.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(plot_dir, "two_signal_generated.svg"), bbox_inches='tight')
        plt.close()

        # Plot 4: Positional Nucleotide Frequency — MAX vs MIN generated sequences
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        nuc_colors = {'A': '#2ca02c', 'C': '#1f77b4', 'G': '#FFD700', 'T': '#d62728'}

        for panel_idx, (label, results_subset) in enumerate([
            ('MAX', max_results), ('MIN', min_results)
        ]):
            ax = axes[panel_idx]
            if len(results_subset) == 0:
                ax.set_title(f'{label} Sequences — No Data')
                continue
            # Get best sequence per center per method (Boltzmann RL if available)
            best_method = 'boltzmann_rl' if 'boltzmann_rl' in results_subset['method'].values else results_subset['method'].iloc[0]
            m_data = results_subset[results_subset['method'] == best_method]
            best_seqs = m_data.loc[m_data.groupby('center')['final_score'].idxmax() if label == 'MAX'
                                   else m_data.groupby('center')['final_score'].idxmin()]['sequence'].values

            # Compute per-position frequency
            freq = np.zeros((seq_length, 4))
            for seq in best_seqs:
                for pos in range(seq_length):
                    if seq[pos] in nuc_to_idx:
                        freq[pos, nuc_to_idx[seq[pos]]] += 1
            freq = freq / max(freq.sum(axis=1, keepdims=True).max(), 1) * 100  # normalize per position
            freq_pct = np.zeros((seq_length, 4))
            for pos in range(seq_length):
                total = freq[pos].sum()
                if total > 0:
                    freq_pct[pos] = freq[pos] / total * 100

            for nuc_idx, nuc in enumerate(['A', 'C', 'G', 'T']):
                ax.plot(range(1, seq_length + 1), freq_pct[:, nuc_idx], '-o',
                       color=nuc_colors[nuc], label=nuc, markersize=4, linewidth=1.5)

            ax.set_xlabel('Position')
            ax.set_ylabel('Frequency (%)')
            ax.set_title(f'{label} Sequences — Positional Nucleotide Frequency')
            ax.legend(fontsize=10)
            ax.set_ylim(0, 100)

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "positional_nucleotide_freq.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(plot_dir, "positional_nucleotide_freq.svg"), bbox_inches='tight')
        plt.close()

        # Plot 5: Composition — MAX vs MIN (nucleotide + dinucleotide counts)
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Collect best sequences for MAX and MIN
        comp_data = {}
        for label, results_subset in [('MAX', max_results), ('MIN', min_results)]:
            if len(results_subset) == 0:
                comp_data[label] = []
                continue
            best_method = 'boltzmann_rl' if 'boltzmann_rl' in results_subset['method'].values else results_subset['method'].iloc[0]
            m_data = results_subset[results_subset['method'] == best_method]
            if label == 'MAX':
                seqs = m_data.loc[m_data.groupby('center')['final_score'].idxmax()]['sequence'].values
            else:
                seqs = m_data.loc[m_data.groupby('center')['final_score'].idxmin()]['sequence'].values
            comp_data[label] = seqs

        # Left panel: single nucleotide counts
        nucs = ['A', 'C', 'G', 'T']
        x_pos = np.arange(len(nucs))
        width = 0.35

        for panel_label, color, offset in [('MAX', '#4C9BE8', -width/2), ('MIN', '#E85C5C', width/2)]:
            seqs = comp_data.get(panel_label, [])
            if len(seqs) == 0:
                continue
            counts = {n: np.mean([seq.count(n) for seq in seqs]) for n in nucs}
            axes[0].bar(x_pos + offset, [counts[n] for n in nucs], width, label=panel_label, color=color, alpha=0.8)

        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels(nucs)
        axes[0].set_ylabel('Mean Count')
        axes[0].set_title('Nucleotide Counts')
        axes[0].legend()

        # Right panel: top dinucleotide counts
        dinucs = ['GG', 'GT', 'TG', 'GC', 'CG', 'TT', 'AA', 'AT', 'AG', 'GA']
        x_pos2 = np.arange(len(dinucs))

        for panel_label, color, offset in [('MAX', '#4C9BE8', -width/2), ('MIN', '#E85C5C', width/2)]:
            seqs = comp_data.get(panel_label, [])
            if len(seqs) == 0:
                continue
            counts = {}
            for di in dinucs:
                counts[di] = np.mean([sum(1 for i in range(len(seq)-1) if seq[i:i+2] == di) for seq in seqs])
            axes[1].bar(x_pos2 + offset, [counts[di] for di in dinucs], width, label=panel_label, color=color, alpha=0.8)

        axes[1].set_xticks(x_pos2)
        axes[1].set_xticklabels(dinucs, rotation=45)
        axes[1].set_ylabel('Mean Count')
        axes[1].set_title('Dinucleotide Counts')
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "composition_max_vs_min.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(plot_dir, "composition_max_vs_min.svg"), bbox_inches='tight')
        plt.close()

        # Plot 6: Background Trinucleotide Enrichment (MAX/MIN ratio)
        if len(max_results) > 0 and len(min_results) > 0:
            fig, ax = plt.subplots(figsize=(16, 6))

            best_method = 'boltzmann_rl' if 'boltzmann_rl' in max_results['method'].values else max_results['method'].iloc[0]
            max_seqs = max_results[max_results['method'] == best_method]
            max_seqs = max_seqs.loc[max_seqs.groupby('center')['final_score'].idxmax()]['sequence'].values
            min_seqs = min_results[min_results['method'] == best_method]
            if len(min_seqs) > 0:
                min_seqs = min_seqs.loc[min_seqs.groupby('center')['final_score'].idxmin()]['sequence'].values
            else:
                min_seqs = min_results.loc[min_results.groupby('center')['final_score'].idxmin()]['sequence'].values

            # Count background trinucleotides (excluding center)
            from itertools import product as iter_product
            all_trinucs = [''.join(t) for t in iter_product('ACGT', repeat=3)]

            def count_bg_trinucs(seqs, cs=center_start, ce=center_end):
                counts = {t: 0 for t in all_trinucs}
                total = 0
                for seq in seqs:
                    flank = seq[:cs] + seq[ce:]
                    for i in range(len(flank) - 2):
                        tri = flank[i:i+3]
                        if tri in counts:
                            counts[tri] += 1
                            total += 1
                return counts, total

            max_counts, max_total = count_bg_trinucs(max_seqs)
            min_counts, min_total = count_bg_trinucs(min_seqs)

            # Compute enrichment = (max_freq) / (min_freq), filter out zeros
            enrichment = {}
            for tri in all_trinucs:
                max_f = max_counts[tri] / max(max_total, 1)
                min_f = min_counts[tri] / max(min_total, 1)
                if min_f > 0:
                    enrichment[tri] = max_f / min_f
                elif max_f > 0:
                    enrichment[tri] = max_f * 100  # placeholder for infinity
                else:
                    enrichment[tri] = 1.0

            # Sort by enrichment, take top 10 + bottom 10
            sorted_trinucs = sorted(enrichment.keys(), key=lambda t: enrichment[t], reverse=True)
            show_trinucs = sorted_trinucs[:10] + sorted_trinucs[-10:]
            show_trinucs = list(dict.fromkeys(show_trinucs))  # deduplicate

            values = [enrichment[t] for t in show_trinucs]
            bar_colors = ['#66BB6A' if v >= 1 else '#EF5350' for v in values]

            ax.bar(range(len(show_trinucs)), values, color=bar_colors, alpha=0.8)
            ax.set_xticks(range(len(show_trinucs)))
            ax.set_xticklabels(show_trinucs, rotation=45)
            ax.set_ylabel('Enrichment (MAX/MIN)')
            ax.set_title('Background Trinucleotide Enrichment')
            ax.axhline(1, color='black', linestyle='--', alpha=0.5, linewidth=1)

            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, "bg_trinuc_enrichment.png"), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(plot_dir, "bg_trinuc_enrichment.svg"), bbox_inches='tight')
            plt.close()

        print(f"  Plots saved to: {plot_dir}")

        # =====================================================================
        # TIMING SUMMARY
        # =====================================================================
        print(f"\n--- Timing ---")
        print(f"  Greedy RL:      {t_greedy:>7.1f}s")
        print(f"  Boltzmann RL:   {t_boltz:>7.1f}s")
        print(f"  Genetic Alg:    {t_ga:>7.1f}s")
        print(f"  Knowledge-Based:{t_kb:>7.1f}s")
        print(f"  Total:          {t_greedy + t_boltz + t_ga + t_kb:>7.1f}s")

        # Save summary
        summary_df.to_csv(os.path.join(output_dir, "method_summary.csv"), index=False)

        # Median A/C/G/T composition per center per method (thesis Fig 5c).
        # Pure post-processing of all_generation_results.csv written above.
        self.plot_median_center_composition(output_dir)

        print(f"\n{'=' * 80}")
        print(f"SEQUENCE GENERATION COMPLETE")
        print(f"Results: {output_dir}")
        print(f"{'=' * 80}")

        return {
            'all_results': all_results,
            'validation': validation_df,
            'summary': summary_df,
            'model': model,
            'columns': columns,
        }

    # ================================================================
    # NEW GENERAL-PURPOSE FLOWS (2026-03-25)
    # ================================================================


    def run_candidate_comparison(self, experimental_csv=None, candidates_csv=None, verbose=True):
        """
        Compare TOP vs WORST (or any two groups of) candidate sequences against
        experimental oligo data. Shared k-mer analysis, Mann-Whitney tests,
        density comparisons.

        Args:
            experimental_csv: Path to experimental oligo CSV (same format as experimental_validation).
            candidates_csv:   Path to candidate CSV with Type column (TOP/WORST or MAXIMIZE/MINIMIZE).

        Outputs to: results/<run_tag>/candidate_comparison/
        """
        from scipy.stats import spearmanr, mannwhitneyu

        print("=" * 80)
        print("=== CANDIDATE COMPARISON: TOP vs WORST in Experimental Data ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("candidate_comparison")
        os.makedirs(output_path, exist_ok=True)

        # ===== LOAD DATA =====
        if experimental_csv is None:
            experimental_csv = self.config.get("experimental_data_path")
        if experimental_csv is None or not os.path.exists(str(experimental_csv)):
            print(f"ERROR: Experimental data not found at {experimental_csv}")
            return None
        exp_df = pd.read_csv(experimental_csv)

        # Normalize columns (avoid duplicating 'sequence' if both 'sequence' and 'template' exist)
        has_sequence = any(c.lower().strip() == 'sequence' for c in exp_df.columns)
        col_map = {}
        for col in exp_df.columns:
            cl = col.lower().strip()
            if cl in ('binding', 'binding_score', 'pbm_binding'):
                col_map[col] = 'binding'
            elif cl in ('activity', 'primase_activity'):
                col_map[col] = 'activity'
            elif cl == 'sequence':
                pass
            elif cl in ('seq', 'template') and not has_sequence:
                col_map[col] = 'sequence'
            elif cl in ('oligo', 'oligo_id', 'id', 'name'):
                col_map[col] = 'oligo'
        exp_df = exp_df.rename(columns=col_map)

        if candidates_csv is None:
            candidates_csv = self._path("sequence_generation", "validation_candidates.csv")
        if not os.path.exists(str(candidates_csv)):
            print(f"ERROR: Candidates not found at {candidates_csv}")
            return None
        cand_df = pd.read_csv(candidates_csv)
        # Normalize
        for old, new in [('type', 'Type'), ('center', 'Center'), ('sequence', 'Sequence')]:
            if old in cand_df.columns and new not in cand_df.columns:
                cand_df = cand_df.rename(columns={old: new})

        # Split into TOP and WORST groups
        top_mask = cand_df['Type'].str.upper().isin(['TOP', 'MAXIMIZE'])
        worst_mask = cand_df['Type'].str.upper().isin(['WORST', 'BOTTOM', 'MINIMIZE'])

        if top_mask.sum() == 0 or worst_mask.sum() == 0:
            print("WARNING: Need both TOP and WORST/MINIMIZE candidates for comparison.")
            print(f"  Found types: {cand_df['Type'].unique()}")
            # Fall back: split by predicted score median
            if 'predicted_score' in cand_df.columns or 'Predicted_Score' in cand_df.columns:
                score_col = 'predicted_score' if 'predicted_score' in cand_df.columns else 'Predicted_Score'
                median_score = cand_df[score_col].median()
                top_mask = cand_df[score_col] >= median_score
                worst_mask = cand_df[score_col] < median_score
                print(f"  Falling back to score split: {top_mask.sum()} TOP, {worst_mask.sum()} WORST")
            else:
                return None

        top_centers = sorted(cand_df.loc[top_mask, 'Center'].unique())
        worst_centers = sorted(cand_df.loc[worst_mask, 'Center'].unique())
        print(f"TOP centers ({len(top_centers)}): {top_centers}")
        print(f"WORST centers ({len(worst_centers)}): {worst_centers}")

        primase_label = self._run_tag().replace("primase_", "").replace("_train_data", "").upper().replace("_", " ")

        # Count density for both groups
        def count_centers(seq, centers_set):
            seq = seq.upper()
            return sum(1 for i in range(len(seq) - 2) if seq[i:i+3] in centers_set)

        top_set = set(top_centers)
        worst_set = set(worst_centers)
        exp_df['top_density'] = exp_df['sequence'].apply(lambda s: count_centers(s, top_set))
        exp_df['worst_density'] = exp_df['sequence'].apply(lambda s: count_centers(s, worst_set))

        # ===== PLOT 1: SIDE-BY-SIDE DENSITY VS BINDING =====
        print("\n--- Plot 1: TOP vs WORST Density Comparison ---")
        rho_top, p_top = spearmanr(exp_df['top_density'], exp_df['binding'])
        rho_worst, p_worst = spearmanr(exp_df['worst_density'], exp_df['binding'])

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        axes[0].scatter(exp_df['top_density'], exp_df['binding'], s=60, alpha=0.6, c='#1976D2', edgecolors='white')
        z = np.polyfit(exp_df['top_density'], exp_df['binding'], 1)
        x_line = np.linspace(exp_df['top_density'].min(), exp_df['top_density'].max(), 50)
        axes[0].plot(x_line, np.polyval(z, x_line), 'r--', linewidth=2, alpha=0.7)
        axes[0].set_title(f'TOP Centers → Binding\nρ = {rho_top:+.3f}, p = {p_top:.4f}', fontsize=12)
        axes[0].set_xlabel('TOP Center Density')
        axes[0].set_ylabel('Experimental Binding')

        axes[1].scatter(exp_df['worst_density'], exp_df['binding'], s=60, alpha=0.6, c='#D32F2F', edgecolors='white')
        z2 = np.polyfit(exp_df['worst_density'], exp_df['binding'], 1)
        x_line2 = np.linspace(exp_df['worst_density'].min(), exp_df['worst_density'].max(), 50)
        axes[1].plot(x_line2, np.polyval(z2, x_line2), 'r--', linewidth=2, alpha=0.7)
        axes[1].set_title(f'WORST Centers → Binding\nρ = {rho_worst:+.3f}, p = {p_worst:.4f}', fontsize=12)
        axes[1].set_xlabel('WORST Center Density')
        axes[1].set_ylabel('Experimental Binding')

        fig.suptitle(f'{primase_label} — TOP vs WORST Center Prediction Comparison', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'top_vs_worst_density.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: top_vs_worst_density.png (TOP ρ={rho_top:+.3f}, WORST ρ={rho_worst:+.3f})")

        # ===== PLOT 2: QUARTILE COMPARISON =====
        print("\n--- Plot 2: Binding Quartile Comparison ---")
        exp_df['binding_quartile'] = pd.qcut(exp_df['binding'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, col, label, color in [(axes[0], 'top_density', 'TOP', '#1976D2'),
                                       (axes[1], 'worst_density', 'WORST', '#D32F2F')]:
            means = exp_df.groupby('binding_quartile', observed=True)[col].mean()
            bars = ax.bar(range(4), means.values, color=color, alpha=0.8, edgecolor='white')
            ax.set_xticks(range(4))
            ax.set_xticklabels(['Q1\n(Low)', 'Q2', 'Q3', 'Q4\n(High)'])
            ax.set_ylabel('Mean Center Density')
            ax.set_title(f'{label} Centers', fontsize=12)
            for i, val in enumerate(means.values):
                ax.text(i, val + 0.03, f'{val:.2f}', ha='center', fontsize=10)

        fig.suptitle(f'{primase_label} — Binding Quartile Density: TOP vs WORST', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'quartile_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: quartile_comparison.png")

        # ===== PLOT 3: SHARED K-MER ANALYSIS =====
        print("\n--- Plot 3: Shared K-mer Hits ---")
        def find_shared_kmers(candidate_seq, exp_seq, min_k=6, max_k=10):
            """Find shared k-mers between candidate and experimental sequence."""
            hits = []
            candidate_seq = candidate_seq.upper()
            exp_seq = exp_seq.upper()
            for k in range(max_k, min_k - 1, -1):
                cand_kmers = set(candidate_seq[i:i+k] for i in range(len(candidate_seq) - k + 1))
                for i in range(len(exp_seq) - k + 1):
                    kmer = exp_seq[i:i+k]
                    if kmer in cand_kmers:
                        hits.append({'k': k, 'kmer': kmer, 'position': i})
            return hits

        # Find k-mer matches for TOP candidates
        top_cands = cand_df[top_mask]
        all_hits = []
        for _, cand_row in top_cands.iterrows():
            for _, exp_row in exp_df.iterrows():
                hits = find_shared_kmers(cand_row['Sequence'], exp_row['sequence'], min_k=7)
                for hit in hits:
                    all_hits.append({
                        'candidate_center': cand_row['Center'],
                        'oligo': exp_row.get('oligo', '?'),
                        'k': hit['k'],
                        'kmer': hit['kmer'],
                        'binding': exp_row['binding'],
                        'activity': exp_row.get('activity', None)
                    })

        if len(all_hits) > 0:
            hits_df = pd.DataFrame(all_hits)
            # Deduplicate: keep longest k-mer per candidate-oligo pair
            hits_df = hits_df.sort_values('k', ascending=False).drop_duplicates(
                subset=['candidate_center', 'oligo'], keep='first')

            fig, ax = plt.subplots(figsize=(12, max(4, len(hits_df) * 0.4)))
            ax.axis('off')

            # Build table
            display_hits = hits_df.nlargest(15, 'k')
            table_data = []
            for _, row in display_hits.iterrows():
                act_str = f"{row['activity']:.0f}" if row['activity'] is not None and not pd.isna(row.get('activity')) else "N/A"
                table_data.append([
                    row['candidate_center'], f"Oligo {row['oligo']}",
                    f"{row['k']}-mer", row['kmer'],
                    f"{row['binding']:,.0f}", act_str
                ])

            table = ax.table(cellText=table_data,
                             colLabels=['Candidate', 'Oligo', 'Match', 'Shared K-mer', 'Binding', 'Activity'],
                             loc='center', cellLoc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.0, 1.6)
            for (row, col), cell in table.get_celld().items():
                if row == 0:
                    cell.set_facecolor('#1976D2')
                    cell.set_text_props(color='white')
            ax.set_title(f'{primase_label} — Shared K-mer Hits (TOP Candidates vs Experimental)',
                         fontsize=13, pad=20)

            plt.tight_layout()
            plt.savefig(os.path.join(output_path, 'shared_kmer_hits.png'), dpi=300, bbox_inches='tight')
            plt.close()
            hits_df.to_csv(os.path.join(output_path, 'shared_kmer_hits.csv'), index=False)
            print(f"  Saved: shared_kmer_hits.png ({len(hits_df)} unique matches)")
        else:
            print("  No shared 7+ mer hits found.")

        # ===== PLOT 4: SUMMARY COMPARISON TABLE =====
        print("\n--- Plot 4: Summary Comparison ---")
        # Q4 vs Q1 for each group
        q4_top = exp_df[exp_df['binding_quartile'] == 'Q4']['top_density'].mean()
        q1_top = exp_df[exp_df['binding_quartile'] == 'Q1']['top_density'].mean()
        q4_worst = exp_df[exp_df['binding_quartile'] == 'Q4']['worst_density'].mean()
        q1_worst = exp_df[exp_df['binding_quartile'] == 'Q1']['worst_density'].mean()

        summary_data = {
            'Metric': ['Spearman ρ (density vs binding)', 'p-value',
                        'Q4 mean density', 'Q1 mean density', 'Q4/Q1 ratio'],
            'TOP Centers': [f'{rho_top:+.3f}', f'{p_top:.4f}',
                            f'{q4_top:.2f}', f'{q1_top:.2f}',
                            f'{q4_top/q1_top:.2f}×' if q1_top > 0 else 'N/A'],
            'WORST Centers': [f'{rho_worst:+.3f}', f'{p_worst:.4f}',
                              f'{q4_worst:.2f}', f'{q1_worst:.2f}',
                              f'{q4_worst/q1_worst:.2f}×' if q1_worst > 0 else 'N/A'],
        }
        summary_df = pd.DataFrame(summary_data)

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.axis('off')
        table = ax.table(cellText=summary_df.values, colLabels=summary_df.columns,
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.0, 1.8)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#1976D2')
                cell.set_text_props(color='white')
            elif col == 1:
                cell.set_facecolor('#E3F2FD')
            elif col == 2:
                cell.set_facecolor('#FFEBEE')
        ax.set_title(f'{primase_label} — TOP vs WORST Candidate Validation Summary',
                     fontsize=14, pad=20)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'comparison_summary.png'), dpi=300, bbox_inches='tight')
        plt.close()
        summary_df.to_csv(os.path.join(output_path, 'comparison_summary.csv'), index=False)
        print("  Saved: comparison_summary.png")

        # ===== BENCH VALIDATION OF THE RL TEMPLATES (optional, needs gel data) =====
        # Separate from the 59-oligo analysis above: these two steps use the gel
        # densitometry of the synthesized candidate templates themselves.
        # Skipped (with a message) when the config has no `gel_densitometry_csv`.
        bench_df = self._rl_template_validation(cand_df, output_path, primase_label)
        if bench_df is not None:
            self._eda_vs_rl_rerank(bench_df, output_path, primase_label)

        elapsed = time.time() - start_time
        print(f"\n{'=' * 80}")
        print(f"CANDIDATE COMPARISON completed in {elapsed:.1f}s")
        print(f"  TOP centers ρ={rho_top:+.3f} (p={p_top:.4f})")
        print(f"  WORST centers ρ={rho_worst:+.3f} (p={p_worst:.4f})")
        print(f"Output: {output_path}")
        print(f"{'=' * 80}")
        return {
            'top_rho': rho_top, 'top_p': p_top,
            'worst_rho': rho_worst, 'worst_p': p_worst,
        }

    # ================================================================
    # POST-PROCESSING STEPS ADDED 2026-12 (thesis Fig 5c, Fig 31/Table 5, Fig 32)
    # ================================================================

    def plot_median_center_composition(self, results_folder, stat="median",
                                       centers="maximize", order="final_score"):
        """
        Median A/C/G/T composition of the generated sequences, one stacked bar
        per center per generation method (thesis Fig 5c). Ported from
        scripts/plot_median_center_composition.py.

        Reads : <results_folder>/all_generation_results.csv
                (columns used: method, center, type, sequence, and `order`)
        Writes: <results_folder>/median_center_composition.csv
                <results_folder>/median_center_composition.png

        The median of each nucleotide is taken independently across the
        sequences of a (method, center), so the four medians need not sum to
        exactly 100; they are renormalized to 100 for the stacked bars. The CSV
        keeps both the raw and the renormalized values.

        Args:
            results_folder: a `sequence_generation` output folder.
            stat:    "median" (default) or "mean".
            centers: "maximize" (default), "minimize" or "all" - which rows are drawn.
                     The CSV always contains every type.
            order:   column whose per-center median orders the bars (descending).
                     Default final_score (score after flank optimization) is the
                     order of the printed thesis panel; the stand-alone script
                     defaults to initial_score (intrinsic center strength). Only
                     the bar order differs, the bars are the same. Any other
                     value (e.g. "alpha") sorts alphabetically.
        """
        from matplotlib.patches import Patch

        csv_path = os.path.join(results_folder, "all_generation_results.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"median center composition: {csv_path} not found")
        df = pd.read_csv(csv_path)
        missing = [c for c in ("method", "center", "sequence") if c not in df.columns]
        if missing:
            raise ValueError(f"median center composition: {csv_path} lacks columns {missing}")
        if stat not in ("median", "mean"):
            raise ValueError(f"stat must be 'median' or 'mean', got {stat!r}")
        if "type" not in df.columns:
            df["type"] = "all"
        df["type"] = df["type"].astype(str).str.lower()

        nucs = ["A", "C", "G", "T"]
        seqs = df["sequence"].astype(str).str.upper()
        counts = pd.DataFrame({n: seqs.str.count(n) for n in nucs}, index=df.index)
        total = counts.sum(axis=1)
        comp = counts.div(total.where(total > 0), axis=0).fillna(0.0) * 100.0
        comp[["type", "method", "center"]] = df[["type", "method", "center"]]

        grouped = comp.groupby(["type", "method", "center"])
        raw = grouped[nucs].agg(stat)
        norm = raw.div(raw.sum(axis=1), axis=0) * 100.0
        agg = norm.join(raw.add_suffix(f"_{stat}_raw")).join(grouped.size().rename("n_sequences"))
        if order in df.columns:
            agg = agg.join(df.groupby(["type", "method", "center"])[order].median()
                           .rename(f"median_{order}"))
        agg = agg.reset_index()
        agg.insert(3, "stat", stat)
        out_csv = os.path.join(results_folder, "median_center_composition.csv")
        agg.to_csv(out_csv, index=False)

        # ---- figure ----
        shown = df if centers == "all" else df[df["type"] == centers]
        agg_shown = agg if centers == "all" else agg[agg["type"] == centers]
        if centers == "all":
            # one bar per (method, center): aggregate across types for the drawing
            g = comp.groupby(["method", "center"])[nucs].agg(stat)
            agg_shown = (g.div(g.sum(axis=1), axis=0) * 100.0).reset_index()
        if shown.empty:
            raise ValueError(f"median center composition: no rows with type={centers!r} in {csv_path}")

        if order in shown.columns:
            center_order = list(shown.groupby("center")[order].median()
                                .sort_values(ascending=False).index)
        else:
            center_order = sorted(agg_shown["center"].unique())

        method_order = ["greedy_rl", "boltzmann_rl", "genetic_algorithm", "knowledge_based"]
        method_labels = {"greedy_rl": "Greedy", "boltzmann_rl": "Boltzmann",
                         "genetic_algorithm": "Genetic", "knowledge_based": "Knowledge"}
        present_methods = list(agg_shown["method"].unique())
        methods = [m for m in method_order if m in present_methods]
        methods += sorted(m for m in present_methods if m not in method_order)
        nuc_colors = {"A": "#E53935", "C": "#1E88E5", "G": "#43A047", "T": "#FDD835"}

        # 13 in wide for up to ~40 bars (the T7 panel: 4 methods x 8 centers);
        # wider, with vertical tick labels, when there are more (MT: 4 x 20).
        n_bars = len(agg_shown)
        fig, ax = plt.subplots(figsize=(max(13, 0.22 * n_bars), 6))
        x, gap = 0.0, 1.2
        xticks, xlabels, block_spans = [], [], []
        for method in methods:
            sub = agg_shown[agg_shown["method"] == method].set_index("center")
            x_start = x
            for c in [c for c in center_order if c in sub.index]:
                bottom = 0.0
                for nuc in nucs:
                    ax.bar(x, sub.loc[c, nuc], bottom=bottom, width=0.8,
                           color=nuc_colors[nuc], edgecolor="white", linewidth=0.3)
                    bottom += sub.loc[c, nuc]
                xticks.append(x)
                xlabels.append(c)
                x += 1.0
            block_spans.append((method, x_start, x - 1.0))
            x += gap
        for mi, (method, xs, xe) in enumerate(block_spans):
            if mi > 0:
                ax.axvline(xs - gap / 2.0, color="0.6", linestyle="--", linewidth=1.0)
            ax.text((xs + xe) / 2.0, 106, method_labels.get(method, method),
                    ha="center", va="bottom", fontsize=13, fontweight="bold")
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=9, rotation=90 if n_bars > 40 else 0)
        ax.set_ylabel("Nucleotide %", fontsize=12)
        ax.set_ylim(0, 114)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlim(-1, x)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.legend(handles=[Patch(facecolor=nuc_colors[n], label=n) for n in nucs],
                  title="Nucleotide", loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        plt.tight_layout()
        out_png = os.path.join(results_folder, "median_center_composition.png")
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: median_center_composition.csv / .png "
              f"({stat} per center, {len(methods)} methods, {len(center_order)} {centers} centers)")
        return agg

    def _rl_template_validation(self, cand_df, output_path, primase_label):
        """
        Bench validation of the RL-designed templates (thesis Fig 32). Ported
        from scripts/make_validation_figure.py.

        Inputs (config keys, both optional):
            gel_densitometry_csv : per-lane densitometry, columns `label`, `long_au`
                                   (long-product intensity, arbitrary units).
            gel_panel_image      : pre-labelled gel picture, drawn as panel (a).
        plus the candidates table already loaded by run_candidate_comparison
        (Type, Rank, Center, Predicted_Score).

        Lane matching is BY LABEL, not by row position. Convention of the
        densitometry file: maximizers are labelled Top<Rank>; minimizers continue
        the numbering, Worst<n_top + Rank> (Top1..Top8, Worst9..Worst12). Every
        template must have exactly one lane and every Top*/Worst* lane must
        belong to a template, otherwise this raises.

        Predicted score per template = Predicted_Score, for all templates.

        This is deliberately uniform. RL_Median is a centre-level median across
        optimisation episodes and is NaN for every minimisation control, so a
        vector that used it where available would measure the eight maximizers
        and the four controls on two different scales, and the correlation would
        partly report the offset between those scales. Predicted_Score is the
        per-sequence model prediction, defined for all twelve templates, and is
        the quantity this comparison is about.

        ENZYME CONCENTRATION. The configured densitometry file for M. tuberculosis is
        data/lab_gel_quantification/densitometry_750nM_refined.csv, from the single
        750 nM gel (gel_750nM_18-02-2026.tiff). The separate 1.5 uM gel is NOT in this
        repository and is NOT read here. The two concentrations are different
        experimental conditions, not replicates of one condition: they must never be
        pooled, averaged, or counted as n = 2 for the same template. Any statistic from
        this function describes 750 nM alone, and n = 12 counts templates, not repeats.

        LANES. Fourteen: a negative control (-c), an M13 positive control, the eight
        maximizers (Top1..Top8) and the four minimizers (Worst9..Worst12). Only the
        twelve Top*/Worst* lanes are matched to templates; the two controls are not
        templates and carry no predicted score.

        DENSITOMETRY. `long_au` is the integrated long-product band intensity in
        arbitrary units, measured per lane from the TIFF. These are integrated areas,
        not single pixel values, so they are not bounded by the 16-bit pixel ceiling and
        a large value is not by itself evidence of clipping. This function does not
        re-measure the image and cannot detect saturated pixels in it; do not describe
        any exclusion or outlier here as detector saturation on the strength of the AU
        values alone.

        Writes rl_template_validation.csv, rl_template_validation_stats.csv and
        rl_template_validation.png. Returns the per-template table, or None when
        no densitometry file is configured.
        """
        dens_path = self.config.get("gel_densitometry_csv")
        if not dens_path:
            print("\n--- RL-template bench validation: skipped "
                  "(no `gel_densitometry_csv` in the config for this primase) ---")
            return None
        print("\n--- RL-template bench validation (gel densitometry) ---")
        if not os.path.exists(str(dens_path)):
            raise FileNotFoundError(f"gel_densitometry_csv is configured but missing: {dens_path}")
        dens = pd.read_csv(dens_path)
        au_col = "long_au"
        for col in ("label", au_col):
            if col not in dens.columns:
                raise ValueError(f"{dens_path} has no `{col}` column (found {list(dens.columns)})")
        dens["label"] = dens["label"].astype(str).str.strip()
        if dens["label"].duplicated().any():
            raise ValueError(f"{dens_path}: duplicated lane labels "
                             f"{sorted(dens.loc[dens['label'].duplicated(), 'label'])}")
        au_by_label = dens.set_index("label")[au_col].astype(float)

        cols = {c.lower(): c for c in cand_df.columns}
        for needed in ("type", "rank", "center"):
            if needed not in cols:
                raise ValueError(f"candidates table has no `{needed}` column; "
                                 f"cannot match templates to gel lanes")
        c = pd.DataFrame({
            "type": cand_df[cols["type"]].astype(str).str.upper(),
            "rank_in_group": cand_df[cols["rank"]].astype(int),
            "center": cand_df[cols["center"]].astype(str).str.upper(),
        })
        if "sequence" in cols:
            c["sequence"] = cand_df[cols["sequence"]].values
        nan = pd.Series(np.nan, index=cand_df.index)
        rl_med = pd.to_numeric(cand_df[cols["rl_median"]], errors="coerce") if "rl_median" in cols else nan
        pred = pd.to_numeric(cand_df[cols["predicted_score"]], errors="coerce") if "predicted_score" in cols else nan
        # TWO quantities, carried side by side and never blended into one vector.
        #
        #   predicted_score : per-sequence model prediction, defined for all 12 templates.
        #                     This is the ONLY score used for any statistic spanning the
        #                     maximizers and the minimization controls together.
        #   rl_median       : centre-level median across optimization restarts. Defined for
        #                     the 8 maximizers and NaN for the 4 controls, so it can never
        #                     span all 12. It is kept because the centre-level OPTIMIZATION
        #                     RANKING is defined on it (see _eda_vs_rl_rerank), and the two
        #                     orderings genuinely differ: CAG is 1st by rl_median and 3rd by
        #                     predicted_score.
        #
        # Blending them (rl_median where present, predicted_score otherwise) produced the
        # withdrawn rho = 0.573. Do not reintroduce that vector.
        if "predicted_score" not in cols:
            raise ValueError("candidates table has no `Predicted_Score` column; "
                             "it is the only score defined for every template")
        c["predicted_score"] = pred.values
        c["predicted_source"] = "Predicted_Score"
        c["rl_median"] = rl_med.values
        if c["predicted_score"].isna().any():
            missing = c.loc[c["predicted_score"].isna(), "center"].tolist()
            raise ValueError(f"candidates table: no Predicted_Score for templates at {missing}")

        c["group"] = np.where(c["type"].isin(["TOP", "MAXIMIZE"]), "top",
                     np.where(c["type"].isin(["WORST", "BOTTOM", "MINIMIZE"]), "worst", "other"))
        c = c[c["group"] != "other"].copy()
        for g in ("top", "worst"):
            if c.loc[c["group"] == g, "rank_in_group"].duplicated().any():
                raise ValueError(f"candidates table: duplicated Rank among {g.upper()} templates "
                                 f"(one row per synthesized template is required)")
        c = c.sort_values(["group", "rank_in_group"]).reset_index(drop=True)
        n_top = int((c["group"] == "top").sum())
        n_worst = int((c["group"] == "worst").sum())
        c["lane_label"] = np.where(c["group"] == "top",
                                   "Top" + c["rank_in_group"].astype(str),
                                   "Worst" + (c["rank_in_group"] + n_top).astype(str))
        absent = [l for l in c["lane_label"] if l not in au_by_label.index]
        if absent:
            raise ValueError(f"{dens_path}: no lane labelled {absent} "
                             f"(labels present: {list(au_by_label.index)})")
        template_like = [l for l in au_by_label.index if re.fullmatch(r"(Top|Worst)\d+", l)]
        unmatched = sorted(set(template_like) - set(c["lane_label"]))
        if unmatched:
            raise ValueError(f"{dens_path}: lanes {unmatched} match no template in the candidates table")
        c["measured_long_au"] = au_by_label.reindex(c["lane_label"]).values
        c["template"] = c["lane_label"]
        out_cols = ["template", "center", "group", "rank_in_group", "predicted_score",
                    "predicted_source", "rl_median",
                    "measured_long_au"] + (["sequence"] if "sequence" in c.columns else [])
        table = c[out_cols].copy()
        table.to_csv(os.path.join(output_path, "rl_template_validation.csv"), index=False)

        # ---- statistics (all computed, nothing typed in) ----
        top = table.loc[table["group"] == "top", "measured_long_au"].to_numpy(float)
        worst = table.loc[table["group"] == "worst", "measured_long_au"].to_numpy(float)
        if len(top) < 2 or len(worst) < 2:
            raise ValueError(f"need >=2 top and >=2 worst templates, got {len(top)} and {len(worst)}")
        top_mean, worst_mean = float(top.mean()), float(worst.mean())
        ratio = top_mean / worst_mean
        # One-sided: the directional hypothesis is predicted-top > predicted-worst
        # (this is the p reported in the thesis). The two-sided p is saved too.
        u_stat, p_greater = mannwhitneyu(top, worst, alternative="greater")
        _, p_two = mannwhitneyu(top, worst, alternative="two-sided")
        rho, p_rho = spearmanr(table["predicted_score"], table["measured_long_au"])
        stats_rows = [
            ("n_top", n_top, "templates in the predicted-top group"),
            ("n_worst", n_worst, "templates in the predicted-worst group"),
            ("top_mean_long_au", top_mean, "mean long-product intensity, AU"),
            ("worst_mean_long_au", worst_mean, "mean long-product intensity, AU"),
            ("top_over_worst_ratio", ratio, "top_mean / worst_mean"),
            ("mwu_U", float(u_stat), "Mann-Whitney U statistic of the top group"),
            ("mwu_p_one_sided_greater", float(p_greater), "alternative: top > worst"),
            ("mwu_p_two_sided", float(p_two), "alternative: top != worst"),
            ("spearman_rho", float(rho), "predicted score vs measured long AU, all templates"),
            ("spearman_p_two_sided", float(p_rho), ""),
            ("spearman_n", int(len(table)), ""),
        ]
        # Twelve points do not support a parametric p on their own, so the supplementary
        # robustness panel reports a bootstrap interval and a permutation null beside it.
        # They are allowed to disagree: see correlation_robustness.
        rob = correlation_robustness(
            table["predicted_score"].to_numpy(float),
            table["measured_long_au"].to_numpy(float),
        )
        stats_rows += [
            ("spearman_ci_low", rob.ci_low, "bootstrap percentile 2.5, seed %d" % rob.seed),
            ("spearman_ci_high", rob.ci_high, "bootstrap percentile 97.5"),
            ("spearman_ci_includes_zero", bool(rob.ci_includes_zero), ""),
            ("spearman_p_permutation_two_sided", rob.p_perm_two_sided, "add-one estimator"),
            ("spearman_p_permutation_one_sided", rob.p_perm_one_sided, ""),
            ("bootstrap_resamples_kept", rob.n_bootstrap_kept, "of %d" % rob.n_bootstrap_requested),
            ("permutations", rob.n_permutations, ""),
        ]
        # The association among the maximizers alone is a different, weaker quantity than the
        # overall association, and is reported separately rather than folded into it.
        _m = table["group"] == "top"
        if int(_m.sum()) >= 3:
            rho_max, p_max = spearmanr(table.loc[_m, "predicted_score"],
                                       table.loc[_m, "measured_long_au"])
            stats_rows += [
                ("spearman_rho_within_maximizers", float(rho_max),
                 "maximizers only, excludes the design-group contrast"),
                ("spearman_p_within_maximizers", float(p_max), ""),
                ("spearman_n_within_maximizers", int(_m.sum()), ""),
            ]
        # dtype=object keeps the counts as integers and the floats at full precision
        pd.DataFrame(stats_rows, columns=["metric", "value", "note"], dtype=object).to_csv(
            os.path.join(output_path, "rl_template_validation_stats.csv"), index=False)
        print(f"  Top {n_top} mean = {top_mean:,.0f} AU | Worst {n_worst} mean = {worst_mean:,.0f} AU | "
              f"ratio = {ratio:.2f}x")
        print(f"  Mann-Whitney U = {u_stat:.1f}, p = {p_greater:.4g} (one-sided, top > worst); "
              f"p = {p_two:.4g} (two-sided)")
        print(f"  Spearman rho = {rho:+.3f}, p = {p_rho:.4g} (n = {len(table)})")

        # ---- figure: (a) gel image if available, (b) AU per lane, (c) predicted vs measured ----
        from matplotlib.patches import Patch
        GRAY, TEAL, ORANGE, INK, GRID = "#888888", "#2E86AA", "#E67F22", "#162032", "#DDDDDD"
        image_path = self.config.get("gel_panel_image")
        gel = None
        if image_path and os.path.exists(str(image_path)):
            gel = plt.imread(str(image_path))
        elif image_path:
            print(f"  NOTE: gel_panel_image not found at {image_path}; drawing panels (b) and (c) only")
        if gel is not None:
            fig = plt.figure(figsize=(16, 6.05))
            gs = fig.add_gridspec(1, 3, width_ratios=[0.72, 1.1, 1.1], wspace=0.26,
                                  left=0.02, right=0.99, top=0.90, bottom=0.13)
            ax_a = fig.add_subplot(gs[0])
            ax_a.imshow(gel, aspect="auto")
            ax_a.axis("off")
            ax_b, ax_c = fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
        else:
            fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(12.5, 6.05))
            fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.13, wspace=0.24)

        # panel (b): every lane of the densitometry file, in file order
        short = {l: ("T" if g == "top" else "W") + re.sub(r"\D", "", l)
                 for l, g in zip(table["template"], table["group"])}
        group_of = dict(zip(table["template"], table["group"]))
        lane_labels = list(au_by_label.index)
        lane_k = au_by_label.to_numpy(float) / 1000.0
        colours = [TEAL if group_of.get(l) == "top" else ORANGE if group_of.get(l) == "worst" else GRAY
                   for l in lane_labels]
        xpos = np.arange(len(lane_labels))
        ax_b.bar(xpos, lane_k, color=colours, edgecolor="#1c1c1c", linewidth=0.8, width=0.72)
        ax_b.set_xticks(xpos)
        ax_b.set_xticklabels([short.get(l, l) for l in lane_labels], fontsize=10)
        ax_b.set_ylim(0, lane_k.max() * 1.32)
        ax_b.set_xlabel("Template (gel lane)", fontsize=12)
        ax_b.set_ylabel("Long-product intensity (k a.u.)", fontsize=12)
        ax_b.set_title("Per-template long-product synthesis", fontsize=13, fontweight="bold", color=INK)
        ax_b.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax_b.set_axisbelow(True)
        for g, colour, mean_au in (("top", TEAL, top_mean), ("worst", ORANGE, worst_mean)):
            idx = [i for i, l in enumerate(lane_labels) if group_of.get(l) == g]
            ax_b.hlines(mean_au / 1000.0, min(idx) - 0.5, max(idx) + 0.5, color=colour, ls="--", lw=2.2)
        ax_b.text(0.5, 0.95, f"{ratio:.1f}x higher in Top {n_top}", transform=ax_b.transAxes,
                  ha="center", va="top", fontsize=15, fontweight="bold", color=INK)
        ax_b.text(0.5, 0.875, f"Mann-Whitney U, one-sided p = {p_greater:.3f}", transform=ax_b.transAxes,
                  ha="center", va="top", fontsize=11, color=INK)
        ax_b.legend(handles=[
            Patch(fc=GRAY, ec="#1c1c1c", label="Controls"),
            Patch(fc=TEAL, ec="#1c1c1c", label=f"Top {n_top} (mean {top_mean / 1000:.0f}k)"),
            Patch(fc=ORANGE, ec="#1c1c1c", label=f"Worst {n_worst} (mean {worst_mean / 1000:.0f}k)"),
        ], loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=9.5, framealpha=0.95)

        # panel (c): predicted score vs measured intensity
        for g, colour, lab in (("top", TEAL, f"Top {n_top}"), ("worst", ORANGE, f"Worst {n_worst}")):
            sub = table[table["group"] == g]
            ax_c.scatter(sub["predicted_score"], sub["measured_long_au"] / 1000.0, s=130,
                         color=colour, edgecolor="#123", zorder=3, label=lab)
            # templates of a group sit close together: stagger the labels around the points
            offsets = [(8, 5), (-9, 5), (8, -11), (-9, -11)]
            for i, (_, r) in enumerate(sub.sort_values("measured_long_au").iterrows()):
                dx, dy = offsets[i % len(offsets)]
                ax_c.annotate(f"{short[r['template']]} {r['center']}",
                              (r["predicted_score"], r["measured_long_au"] / 1000.0),
                              textcoords="offset points", xytext=(dx, dy), fontsize=8.5,
                              color=colour, ha="left" if dx > 0 else "right")
        xs_all = table["predicted_score"].to_numpy(float)
        ys_all = table["measured_long_au"].to_numpy(float) / 1000.0
        slope, intercept = np.polyfit(xs_all, ys_all, 1)
        pad = 0.08 * (xs_all.max() - xs_all.min())
        x_line = np.linspace(xs_all.min() - pad, xs_all.max() + pad, 50)
        ax_c.plot(x_line, slope * x_line + intercept, "--", color="#999999", lw=1.6, zorder=1)
        # One scale for all 12 templates: Predicted_Score, not the centre-level RL_Median,
        # which is NaN for the 4 minimization controls. See the 3.1-3.3 correction.
        ax_c.set_xlabel("Predicted binding score", fontsize=12)
        ax_c.set_ylabel("Long-product intensity (k a.u.)", fontsize=12)
        ax_c.set_title("Model prediction vs gel quantification", fontsize=13, fontweight="bold", color=INK)
        ax_c.grid(True, color=GRID, linewidth=0.8)
        ax_c.set_axisbelow(True)
        ax_c.text(0.30, 0.62, f"Spearman rho = {rho:+.3f}\np = {p_rho:.3f}  (n = {len(table)})",
                  transform=ax_c.transAxes, fontsize=11, fontweight="bold", color=INK,
                  bbox=dict(boxstyle="round,pad=0.4", fc="#FFFDE7", ec="#D4C97A"))
        ax_c.legend(loc="upper left", fontsize=10, framealpha=0.95)
        panel_axes = [ax_b, ax_c]
        for ax, tag in zip(panel_axes, ("(B)", "(C)")):   # the gel image carries its own "(A)"
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.text(-0.07, 1.02, tag, transform=ax.transAxes, fontsize=16, fontweight="bold",
                    color=INK, ha="left", va="bottom")
        fig.savefig(os.path.join(output_path, "rl_template_validation.png"), dpi=200)
        plt.close(fig)
        print("  Saved: rl_template_validation.csv, rl_template_validation_stats.csv, "
              "rl_template_validation.png" + ("" if gel is not None else " (no gel panel)"))
        return table

    def _eda_vs_rl_rerank(self, bench_df, output_path, primase_label, center_slice=(15, 18),
                          robust_max_abs_delta=5):
        """
        EDA rank vs RL outcome for the synthesized maximizer templates
        (thesis Table 5 and Fig 31).

        Computed from data only:
            EDA rank  - rank (1 = best) of the central trinucleotide by MEAN
                        binding score over all training probes with that center,
                        among every center present in the training data.
            RL rank   - rank (1 = best) of the template's centre-level RL_MEDIAN among
                        the synthesized top templates. This analysis is DEFINED on the
                        centre-level optimization median, not on the per-sequence
                        prediction, and the two give different orders:

                            by rl_median        CAG GGA GCA CAA GCC AGC CAT GCG
                            by predicted_score  GGA GCA CAG CAT CAA GCG AGC GCC

                        The 12-template correlation in _rl_template_validation uses
                        predicted_score, because rl_median is NaN for the 4 minimization
                        controls. That is a different question about a different
                        population; do not unify the two.
            delta     - EDA rank minus RL rank (positive = moved up under RL).
            measured  - long-product AU from the gel densitometry.
            gc_step   - center contains the strict 5'-GC-3' dinucleotide.
            class     - thesis Table 5 caption rule: |delta| <= 5 -> robust,
                        |delta| >= 6 -> flanking-rescuable
                        (`robust_max_abs_delta` is that cutoff).

        `bench_df` is the table returned by _rl_template_validation.
        Writes eda_vs_rl_rerank.csv and eda_vs_rl_rerank.png.
        """
        from matplotlib.lines import Line2D

        print("\n--- EDA rank vs RL outcome for the synthesized templates ---")
        cs, ce = center_slice
        centers = self.data["Sequence"].astype(str).str.upper().str[cs:ce]
        eda = (self.data.groupby(centers.values)["score"].agg(["mean", "size"])
               .sort_values("mean", ascending=False))
        eda["eda_rank"] = np.arange(1, len(eda) + 1)

        top = bench_df[bench_df["group"] == "top"].copy()
        if top["center"].duplicated().any():
            raise ValueError("EDA-vs-RL re-rank needs one synthesized top template per center")
        unknown = [c for c in top["center"] if c not in eda.index]
        if unknown:
            raise ValueError(f"centers {unknown} of the synthesized templates do not occur at "
                             f"positions {cs}:{ce} of the training probes")
        # Centre-level optimization ranking, which is what this analysis is defined on:
        # rank by RL_Median, NOT by the per-sequence predicted_score. The two differ (CAG is
        # 1st here and 3rd by predicted_score). The 12-template correlation in
        # _rl_template_validation uses predicted_score; this does not, and must not.
        if "rl_median" not in top.columns:
            raise ValueError("the bench table carries no `rl_median`; the centre-level "
                             "optimization ranking cannot be computed without it")
        if top["rl_median"].isna().any():
            blank = top.loc[top["rl_median"].isna(), "center"].tolist()
            raise ValueError(f"maximizer centers {blank} have no RL_Median; the centre-level "
                             f"ranking is undefined for them")
        top["rl_rank"] = top["rl_median"].rank(ascending=False, method="first").astype(int)
        top["eda_rank"] = eda["eda_rank"].reindex(top["center"]).values
        top["eda_mean_binding"] = eda["mean"].reindex(top["center"]).values
        top["eda_n_probes"] = eda["size"].reindex(top["center"]).values
        top["delta_rank"] = top["eda_rank"] - top["rl_rank"]
        top["gc_step"] = top["center"].str.contains("GC")
        top["measured_kau"] = top["measured_long_au"] / 1000.0
        top["class"] = np.where(top["delta_rank"].abs() <= robust_max_abs_delta,
                                "robust", "flanking-rescuable")
        top = top.sort_values("rl_rank").reset_index(drop=True)
        table = top[["rl_rank", "template", "center", "gc_step", "eda_rank", "eda_mean_binding",
                     "eda_n_probes", "rl_median", "predicted_score", "delta_rank", "measured_long_au",
                     "measured_kau", "class"]]
        table.to_csv(os.path.join(output_path, "eda_vs_rl_rerank.csv"), index=False)
        for _, r in table.iterrows():
            print(f"  RL #{r['rl_rank']} {r['center']}: EDA #{r['eda_rank']} "
                  f"(mean {r['eda_mean_binding']:.4f}), delta {r['delta_rank']:+d}, "
                  f"{r['measured_kau']:.0f} kAU, {r['class']}")

        # ---- slopegraph ----
        NAVY, SLATE, FADE = "#162032", "#5B6B82", "#C8CFD8"
        class_colour = {"robust": "#2E86AA", "flanking-rescuable": "#27AE60"}
        FLAG = "#C0392B"
        n_show = int(table["eda_rank"].max())          # left column runs down to the lowest tested center
        eda_shown = list(eda.index[:n_show])
        tested = table.set_index("center")
        flagship = table.loc[table["measured_long_au"].idxmax(), "center"]   # highest measured AU

        fig, ax = plt.subplots(figsize=(11.0, max(5.6, 0.29 * n_show)))
        ax.set_xlim(0, 1)
        ax.set_ylim(-n_show - 1.2, 1.9)
        ax.axis("off")
        left_x, right_x = 0.055, 0.60
        y_left = {c: -(i + 1) for i, c in enumerate(eda_shown)}
        # same vertical scale on both sides, so a rising line = a rank gained under RL
        y_right = {r["center"]: -int(r["rl_rank"]) for _, r in table.iterrows()}

        ax.text(left_x, 1.0, "EDA rank", fontsize=13, fontweight="bold", color=NAVY, ha="left")
        ax.text(left_x, 0.15, "by mean PBM binding of the center", fontsize=10.5, color=SLATE, ha="left")
        ax.text(right_x, 1.0, "Lab outcome", fontsize=13, fontweight="bold", color=NAVY, ha="left")
        ax.text(right_x, 0.15, "RL median rank, measured long-product AU", fontsize=10.5,
                color=SLATE, ha="left")

        def colour_of(center):
            return FLAG if center == flagship else class_colour[tested.loc[center, "class"]]

        for center, y in y_left.items():
            chosen = center in tested.index
            ax.text(left_x + 0.075, y, f"#{eda_shown.index(center) + 1:<2d} {center}", fontsize=11.5,
                    va="center", ha="right", color=colour_of(center) if chosen else SLATE,
                    fontweight="bold" if center == flagship else "normal")
            if not chosen:
                ax.plot([left_x + 0.085, left_x + 0.155], [y, y], color=FADE, lw=0.9, ls=":", zorder=1)
        for _, r in table.iterrows():
            center = r["center"]
            is_flag = center == flagship
            ax.plot([left_x + 0.085, right_x - 0.012], [y_left[center], y_right[center]],
                    color=colour_of(center), lw=3.4 if is_flag else 1.8, zorder=3 if is_flag else 2,
                    solid_capstyle="round")
            ax.text(right_x, y_right[center],
                    f"{center}  ->  #{r['rl_rank']},  {r['measured_kau']:.0f}k AU  ({r['delta_rank']:+d})",
                    fontsize=11.5, va="center", ha="left", color=colour_of(center),
                    fontweight="bold" if is_flag else "normal")

        flag_row = tested.loc[flagship]
        handles = [
            Line2D([], [], color=FLAG, lw=3.4,
                   label=f"{flagship}: highest measured AU (EDA #{flag_row['eda_rank']}, optimizer #{flag_row['rl_rank']})"),
            Line2D([], [], color=class_colour["robust"], lw=1.8,
                   label=f"Robust (|rank change| <= {robust_max_abs_delta})"),
            Line2D([], [], color=class_colour["flanking-rescuable"], lw=1.8,
                   label=f"Flanking-rescuable (|rank change| > {robust_max_abs_delta})"),
            Line2D([], [], color=FADE, lw=0.9, ls=":",
                   label=f"{n_show - len(table)} centers not synthesized"),
        ]
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=2,
                  frameon=False, fontsize=10, handlelength=2.4, columnspacing=1.8, labelcolor=SLATE)
        fig.savefig(os.path.join(output_path, "eda_vs_rl_rerank.png"), dpi=200,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("  Saved: eda_vs_rl_rerank.csv, eda_vs_rl_rerank.png")
        return table

    # Update the run_all_flows method to include the missing flows

    def load_top_gt_kmers_from_correlations(self, k=3, top_n=20):
        """
        Load top GT-only k-mers from correlation analysis files.
        
        Parameters:
        -----------
        k : int
            K-mer size (2, 3, 4, 5, or 6)
        top_n : int
            Number of top k-mers to return
            
        Returns:
        --------
        list
            Top GT-only k-mers sorted by correlation
        """
        kmer_names = {
            2: 'dinucleotide',
            3: 'trinucleotide',
            4: 'tetranucleotide',
        }
        
        if k not in kmer_names:
            raise ValueError(f"k must be in {list(kmer_names.keys())}")
        
        # Path to correlation file
        corr_dir = self._path('kmer_fraction_correlation')
        corr_file = os.path.join(corr_dir, f'{kmer_names[k]}_correlations.csv')
        
        if not os.path.exists(corr_file):
            print(f"⚠️  WARNING: Correlation file not found: {corr_file}")
            print(f"   Falling back to all GT {k}-mers")
            # Generate all possible GT k-mers
            all_gt_kmers = [''.join(p) for p in product(['G', 'T'], repeat=k)]
            return all_gt_kmers[:top_n]
        
        # Load correlations
        df_corr = pd.read_csv(corr_file)
        
        # Filter for GT-only k-mers
        def is_gt_only(kmer):
            return all(nuc in ['G', 'T'] for nuc in str(kmer))
        
        df_gt = df_corr[df_corr['kmer'].apply(is_gt_only)].copy()
        
        # Sort by correlation (descending) and take top N
        df_gt = df_gt.sort_values('correlation', ascending=False)
        top_kmers = df_gt.head(top_n)['kmer'].tolist()
        
        print(f"  ✓ Loaded {len(df_gt)} GT-only {k}-mers from correlations")
        print(f"    Top {min(10, len(top_kmers))}: {top_kmers[:10]}")
        
        return top_kmers


