"""
Correlation-based Feature Filter

This module provides tools for removing highly correlated features
to reduce multicollinearity and improve model performance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class CorrelationFilter:
    """
    Remove features with high correlation to reduce multicollinearity.
    """
    
    def __init__(self, verbose=True):
        """
        Initialize CorrelationFilter.
        
        Parameters:
        -----------
        verbose : bool, default=True
            If True, prints detailed information during processing
        """
        self.verbose = verbose
        self.removed_features = []
        self.correlation_matrix = None
    
    def remove_correlated_features(
        self,
        X,
        threshold=0.90,
        method='pearson',
        keep_strategy='first',
        output_dir=None,
        save_plots=True
    ):
        """
        Remove features that have correlation above threshold.
        
        Strategy:
        1. Calculate correlation matrix
        2. Find pairs with |correlation| > threshold
        3. For each correlated pair, keep one based on keep_strategy
        
        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        threshold : float, default=0.90
            Correlation threshold (0-1). Features with |corr| > threshold are considered correlated
        method : str, default='pearson'
            Correlation method: 'pearson', 'spearman', or 'kendall'
        keep_strategy : str, default='first'
            Which feature to keep when pair is correlated:
            - 'first': Keep first feature, remove second
            - 'random': Randomly choose which to keep
            - 'variance': Keep feature with higher variance
        output_dir : str, optional
            Directory to save correlation matrix and plots
        save_plots : bool, default=True
            Whether to save correlation heatmaps
            
        Returns:
        --------
        dict containing:
            - 'X_filtered': DataFrame with correlated features removed
            - 'removed_features': List of removed feature names
            - 'kept_features': List of kept feature names
            - 'correlation_pairs': List of (feature1, feature2, correlation) tuples
        """
        if self.verbose:
            print("\n" + "="*70)
            print("CORRELATION-BASED FEATURE FILTERING")
            print("="*70)
            print(f"Threshold: {threshold}")
            print(f"Method: {method}")
            print(f"Keep strategy: {keep_strategy}")
        
        # Calculate correlation matrix
        if self.verbose:
            print("\nCalculating correlation matrix...")
        
        self.correlation_matrix = X.corr(method=method)
        
        if self.verbose:
            print(f"  Matrix shape: {self.correlation_matrix.shape}")
        
        # Find correlated pairs
        correlated_pairs = []
        features_to_remove = set()
        
        # Get upper triangle of correlation matrix (avoid duplicates)
        upper_triangle = np.triu(np.ones(self.correlation_matrix.shape), k=1).astype(bool)
        
        for i in range(len(self.correlation_matrix.columns)):
            for j in range(i+1, len(self.correlation_matrix.columns)):
                if upper_triangle[i, j]:
                    corr_val = self.correlation_matrix.iloc[i, j]
                    
                    if abs(corr_val) > threshold:
                        feat1 = self.correlation_matrix.columns[i]
                        feat2 = self.correlation_matrix.columns[j]
                        
                        correlated_pairs.append((feat1, feat2, corr_val))
                        
                        # Decide which feature to remove
                        if keep_strategy == 'first':
                            # Remove second feature
                            features_to_remove.add(feat2)
                        elif keep_strategy == 'variance':
                            # Remove feature with lower variance
                            if X[feat1].var() > X[feat2].var():
                                features_to_remove.add(feat2)
                            else:
                                features_to_remove.add(feat1)
                        elif keep_strategy == 'random':
                            # Randomly choose which to remove
                            import random
                            features_to_remove.add(random.choice([feat1, feat2]))
                        else:
                            raise ValueError(f"Unknown keep_strategy: {keep_strategy}")
        
        # Remove features
        features_to_keep = [col for col in X.columns if col not in features_to_remove]
        X_filtered = X[features_to_keep].copy()
        
        self.removed_features = list(features_to_remove)
        
        if self.verbose:
            print(f"\n📊 RESULTS:")
            print(f"  Original features: {X.shape[1]}")
            print(f"  Correlated pairs found: {len(correlated_pairs)}")
            print(f"  Features removed: {len(features_to_remove)}")
            print(f"  Features kept: {len(features_to_keep)}")
            print(f"  Final features: {X_filtered.shape[1]}")
        
        # Print top correlated pairs
        if self.verbose and correlated_pairs:
            print(f"\n🔗 TOP 10 CORRELATED PAIRS:")
            sorted_pairs = sorted(correlated_pairs, key=lambda x: abs(x[2]), reverse=True)[:10]
            for feat1, feat2, corr in sorted_pairs:
                status = "❌ REMOVED" if feat2 in features_to_remove else "✓ KEPT"
                print(f"  {feat1:30s} ↔ {feat2:30s}  |r| = {abs(corr):.4f}  [{status}]")
        
        # Save results if output directory provided
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save removed features list
            removed_df = pd.DataFrame({
                'removed_feature': list(features_to_remove)
            })
            removed_path = output_path / "removed_features.csv"
            removed_df.to_csv(removed_path, index=False)
            
            # Save correlated pairs
            if correlated_pairs:
                pairs_df = pd.DataFrame(correlated_pairs, columns=['feature1', 'feature2', 'correlation'])
                pairs_df['abs_correlation'] = pairs_df['correlation'].abs()
                pairs_df = pairs_df.sort_values('abs_correlation', ascending=False)
                pairs_path = output_path / "correlated_pairs.csv"
                pairs_df.to_csv(pairs_path, index=False, float_format='%.4f')
                
                if self.verbose:
                    print(f"\n💾 SAVED:")
                    print(f"  Removed features: {removed_path}")
                    print(f"  Correlated pairs: {pairs_path}")
            
            # Save correlation matrix
            corr_matrix_path = output_path / "correlation_matrix.csv"
            self.correlation_matrix.to_csv(corr_matrix_path, float_format='%.4f')
            
            # Save plots
            if save_plots:
                self._save_correlation_plots(
                    X, 
                    X_filtered, 
                    correlated_pairs, 
                    output_path, 
                    threshold
                )
        
        return {
            'X_filtered': X_filtered,
            'removed_features': list(features_to_remove),
            'kept_features': features_to_keep,
            'correlation_pairs': correlated_pairs
        }
    
    def _save_correlation_plots(self, X_original, X_filtered, correlated_pairs, output_path, threshold):
        """Save correlation heatmaps before and after filtering."""
        
        if self.verbose:
            print("\n📊 Creating correlation plots...")
        
        # Plot 1: Full correlation matrix (before filtering)
        # Only if not too large (max 50 features)
        if X_original.shape[1] <= 50:
            fig, ax = plt.subplots(figsize=(14, 12))
            sns.heatmap(
                self.correlation_matrix,
                cmap='coolwarm',
                center=0,
                vmin=-1,
                vmax=1,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8, "label": "Correlation"},
                ax=ax
            )
            ax.set_title(f'Correlation Matrix - BEFORE Filtering\n({X_original.shape[1]} features)', 
                        fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            before_path = output_path / "correlation_matrix_before.png"
            plt.savefig(before_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            if self.verbose:
                print(f"  → Before filtering: {before_path}")
        
        # Plot 2: Correlation matrix after filtering
        if X_filtered.shape[1] <= 50:
            corr_filtered = X_filtered.corr()
            
            fig, ax = plt.subplots(figsize=(14, 12))
            sns.heatmap(
                corr_filtered,
                cmap='coolwarm',
                center=0,
                vmin=-1,
                vmax=1,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8, "label": "Correlation"},
                ax=ax
            )
            ax.set_title(f'Correlation Matrix - AFTER Filtering\n({X_filtered.shape[1]} features)', 
                        fontsize=14, fontweight='bold', pad=20)
            plt.tight_layout()
            
            after_path = output_path / "correlation_matrix_after.png"
            plt.savefig(after_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            if self.verbose:
                print(f"  → After filtering: {after_path}")
        
        # Plot 3: Histogram of correlation values
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Before filtering
        upper_triangle_before = self.correlation_matrix.where(
            np.triu(np.ones(self.correlation_matrix.shape), k=1).astype(bool)
        )
        correlations_before = upper_triangle_before.stack().values
        
        ax1.hist(correlations_before, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        ax1.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold = {threshold}')
        ax1.axvline(-threshold, color='red', linestyle='--', linewidth=2)
        ax1.set_xlabel('Correlation Coefficient', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title(f'Distribution of Correlations - BEFORE\n({X_original.shape[1]} features)', 
                     fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # After filtering
        if X_filtered.shape[1] > 1:
            corr_filtered = X_filtered.corr()
            upper_triangle_after = corr_filtered.where(
                np.triu(np.ones(corr_filtered.shape), k=1).astype(bool)
            )
            correlations_after = upper_triangle_after.stack().values
            
            ax2.hist(correlations_after, bins=50, edgecolor='black', alpha=0.7, color='green')
            ax2.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold = {threshold}')
            ax2.axvline(-threshold, color='red', linestyle='--', linewidth=2)
            ax2.set_xlabel('Correlation Coefficient', fontsize=12)
            ax2.set_ylabel('Frequency', fontsize=12)
            ax2.set_title(f'Distribution of Correlations - AFTER\n({X_filtered.shape[1]} features)', 
                         fontsize=12, fontweight='bold')
            ax2.legend()
            ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        hist_path = output_path / "correlation_distribution.png"
        plt.savefig(hist_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        if self.verbose:
            print(f"  → Distribution plot: {hist_path}")
        
        # Plot 4: Top correlated pairs (if any)
        if correlated_pairs and len(correlated_pairs) > 0:
            # Sort by absolute correlation
            sorted_pairs = sorted(correlated_pairs, key=lambda x: abs(x[2]), reverse=True)[:20]
            
            fig, ax = plt.subplots(figsize=(12, 8))
            
            pairs_labels = [f"{p[0][:20]}...{p[1][:20]}" if len(p[0]) > 20 or len(p[1]) > 20 
                           else f"{p[0]} ↔ {p[1]}" for p in sorted_pairs]
            corr_values = [p[2] for p in sorted_pairs]
            colors = ['red' if abs(c) > 0.95 else 'orange' if abs(c) > threshold else 'green' 
                     for c in corr_values]
            
            bars = ax.barh(range(len(sorted_pairs)), [abs(c) for c in corr_values], color=colors, alpha=0.7)
            ax.set_yticks(range(len(sorted_pairs)))
            ax.set_yticklabels(pairs_labels, fontsize=9)
            ax.set_xlabel('Absolute Correlation', fontsize=12)
            ax.set_title('Top 20 Correlated Feature Pairs', fontsize=14, fontweight='bold')
            ax.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold = {threshold}')
            ax.legend()
            ax.grid(axis='x', alpha=0.3)
            
            # Add correlation values on bars
            for i, (bar, corr) in enumerate(zip(bars, corr_values)):
                ax.text(abs(corr), i, f' {corr:+.3f}', va='center', fontsize=9, fontweight='bold')
            
            plt.tight_layout()
            pairs_path = output_path / "top_correlated_pairs.png"
            plt.savefig(pairs_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            if self.verbose:
                print(f"  → Top pairs plot: {pairs_path}")


# Convenience function
def remove_correlated_features(
    X,
    threshold=0.90,
    method='pearson',
    keep_strategy='first',
    output_dir=None,
    save_plots=True,
    verbose=True
):
    """
    Convenience function to remove correlated features.
    
    See CorrelationFilter.remove_correlated_features for full documentation.
    """
    filter_obj = CorrelationFilter(verbose=verbose)
    return filter_obj.remove_correlated_features(
        X=X,
        threshold=threshold,
        method=method,
        keep_strategy=keep_strategy,
        output_dir=output_dir,
        save_plots=save_plots
    )
