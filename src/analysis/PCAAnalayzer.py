"""
PCA Analysis for K-mer Features (Visualization Only)
Reduces dimensionality and visualizes binding patterns using k-mer counts.
K-means clustering is performed separately on One-Hot Encoded sequences.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression


# ============================================================================
# ONE-HOT ENCODING FUNCTIONS (for K-means clustering)
# ============================================================================

def sequence_to_ohe(sequence):
    """
    Convert DNA sequence to One-Hot Encoding.
    A=[1,0,0,0], T=[0,1,0,0], G=[0,0,1,0], C=[0,0,0,1]
    
    Parameters:
    -----------
    sequence : str
        DNA sequence (e.g., "ATGC")
    
    Returns:
    --------
    np.ndarray : One-hot encoded vector (length = 4 * len(sequence))
    
    Example:
    --------
    >>> sequence_to_ohe("ATG")
    array([1,0,0,0, 0,1,0,0, 0,0,1,0])  # A=1000, T=0100, G=0010
    """
    mapping = {
        'A': [1, 0, 0, 0],
        'T': [0, 1, 0, 0],
        'G': [0, 0, 1, 0],
        'C': [0, 0, 0, 1]
    }
    
    ohe = []
    for base in sequence.upper():
        if base in mapping:
            ohe.extend(mapping[base])
        else:
            # Handle unknown bases (e.g., N) as all zeros
            ohe.extend([0, 0, 0, 0])
    
    return np.array(ohe)


def sequences_to_ohe_matrix(sequences, verbose=True):
    """
    Convert list of sequences to OHE matrix.
    
    Parameters:
    -----------
    sequences : list or pd.Series
        List of DNA sequences (all same length)
    verbose : bool
        Print progress
    
    Returns:
    --------
    np.ndarray : Matrix of shape (n_sequences, 4*sequence_length)
    
    Example:
    --------
    >>> seqs = ["ATG", "GCC"]
    >>> sequences_to_ohe_matrix(seqs)
    array([[1,0,0,0,0,1,0,0,0,0,1,0],
           [0,0,1,0,0,0,0,1,0,0,0,1]])
    """
    if verbose:
        print("="*70)
        print("CONVERTING SEQUENCES TO ONE-HOT ENCODING")
        print("="*70)
    
    # Convert to numpy array
    X_ohe = np.array([sequence_to_ohe(seq) for seq in sequences])
    
    if verbose:
        seq_length = len(sequences.iloc[0]) if len(sequences) > 0 else 0
        print(f"✓ Encoded {len(sequences)} sequences")
        print(f"  Sequence length: {seq_length}")
        print(f"  OHE vector length: {X_ohe.shape[1]} (4 × {seq_length})")
        print(f"  Output shape: {X_ohe.shape}")
    
    return X_ohe


# ============================================================================
# PCA ANALYZER (for visualization using k-mer counts)
# ============================================================================

class PCAAnalyzer:
    """
    Principal Component Analysis for K-mer count features.
    
    THIS CLASS IS FOR VISUALIZATION ONLY!
    K-means clustering should be performed separately on One-Hot Encoded sequences.
    
    Reduces high-dimensional k-mer count features to principal components
    and visualizes binding score patterns.
    """
    
    def __init__(self, kmer_results, scores, n_components=None, variance_threshold=0.90,
                 mi_top_n=None):
        """
        Initialize PCA analyzer.

        Parameters:
        -----------
        kmer_results : dict
            Output from k-mer analysis
            Must contain 'counts' and 'correlations' keys
        scores : array-like
            Binding scores for each sequence
        n_components : int or None
            Number of principal components to compute
            If None, will be determined automatically based on variance_threshold (recommended!)
        variance_threshold : float
            Minimum cumulative variance to explain (default: 0.90 = 90%)
            Only used if n_components is None
        mi_top_n : int or None
            If set, keep only the top N k-mer features ranked by mutual information
            with the binding scores BEFORE running PCA. This concentrates variance
            into fewer components and dramatically reduces the components needed
            for 90% explained variance. Recommended: 50-100.
        """
        self.kmer_results = kmer_results
        self.scores = np.array(scores)
        self.n_components = n_components  # Can be None for auto-detection
        self.variance_threshold = variance_threshold
        self.mi_top_n = mi_top_n

        self.X = None
        self.X_scaled = None
        self.X_pca = None
        self.pca = None
        self.scaler = None
        self.feature_names = None
        self.optimal_n_components = None  # Will be set after fitting
        self.mi_scores = None  # Mutual information scores per feature
        
    def prepare_features(self, kmer_lengths=[2, 3, 4], 
                        use_filtered_only=True, verbose=True):
        """
        Prepare k-mer COUNT feature matrix (following the paper methodology).
        
        Parameters:
        -----------
        kmer_lengths : list
            Which k-mer lengths to include (default: [2, 3, 4] as in paper)
        use_filtered_only : bool
            If True, use only k-mers that passed variance filter
            If False, use all k-mers
        verbose : bool
            Print progress
        """
        if verbose:
            print("="*70)
            print("PREPARING K-MER COUNT FEATURE MATRIX")
            print("="*70)
            print(f"Using k-mer lengths: {kmer_lengths}")
        
        feature_dfs = []
        
        for k in kmer_lengths:
            if k not in self.kmer_results['correlations']:
                if verbose:
                    print(f"⚠️  Skipping {k}-mers: not found in results")
                continue
            
            corr_df = self.kmer_results['correlations'][k]
            
            # ✅ CHANGE: Use 'counts' instead of 'fractions'
            if 'counts' not in self.kmer_results:
                raise KeyError("kmer_results must contain 'counts' key! "
                             "Make sure k-mer analysis returns counts, not fractions.")
            
            count_df = self.kmer_results['counts'][k]
            
            if len(corr_df) == 0:
                if verbose:
                    print(f"⚠️  Skipping {k}-mers: no data passed filter")
                continue
            
            if use_filtered_only:
                significant_kmers = corr_df['kmer'].tolist()
                selected_df = count_df[significant_kmers]
            else:
                selected_df = count_df
            
            feature_dfs.append(selected_df)
            
            if verbose:
                print(f"✓ {k}-mers: {selected_df.shape[1]} features")
        
        if len(feature_dfs) == 0:
            raise ValueError("No k-mer features were selected!")

        self.X = pd.concat(feature_dfs, axis=1)

        # MI-based feature selection: keep only the most informative k-mers
        if self.mi_top_n is not None and self.mi_top_n < self.X.shape[1]:
            if verbose:
                print(f"\n--- Mutual Information Feature Selection ---")
                print(f"  Computing MI for {self.X.shape[1]} features...")

            mi = mutual_info_regression(self.X.values, self.scores, random_state=42)
            self.mi_scores = pd.Series(mi, index=self.X.columns).sort_values(ascending=False)

            top_features = self.mi_scores.head(self.mi_top_n).index.tolist()
            n_before = self.X.shape[1]
            self.X = self.X[top_features]

            if verbose:
                print(f"  Kept top {self.mi_top_n} features by MI (from {n_before})")
                print(f"  Top 10 MI scores:")
                for kmer, score in self.mi_scores.head(10).items():
                    print(f"    {kmer}: {score:.4f}")
                print(f"  MI cutoff: {self.mi_scores.iloc[self.mi_top_n - 1]:.4f}")

        self.feature_names = self.X.columns.tolist()

        if verbose:
            print(f"\n✓ Total feature matrix: {self.X.shape}")
            print(f"  Sequences: {self.X.shape[0]}")
            print(f"  Features (k-mer counts): {self.X.shape[1]}")

        return self
    
    def normalize(self, verbose=True):
        """
        MinMax normalization (scale to [0, 1]).
        
        Formula (from paper Equation 2): 
            y'_i = (y_i - min(y)) / (max(y) - min(y))
        """
        if self.X is None:
            raise ValueError("Must call prepare_features() first!")
        
        if verbose:
            print("\n" + "="*70)
            print("NORMALIZING FEATURES (MinMax - Equation 2)")
            print("="*70)
        
        self.scaler = MinMaxScaler()
        self.X_scaled = self.scaler.fit_transform(self.X)
        
        if verbose:
            print(f"✓ Scaled data range: [{self.X_scaled.min():.3f}, {self.X_scaled.max():.3f}]")
        
        return self
    
    def fit_pca(self, verbose=True):
        """
        Fit PCA and transform data.
        
        Automatically determines optimal number of components based on:
        - If n_components is set: uses that fixed number
        - If n_components is None: finds minimum components to explain variance_threshold
        """
        if self.X_scaled is None:
            raise ValueError("Must call normalize() first!")
        
        if verbose:
            print("\n" + "="*70)
            print("FITTING PCA")
            print("="*70)
        
        # Step 1: Fit PCA with ALL components to analyze variance
        n_features = self.X_scaled.shape[1]
        pca_full = PCA(n_components=n_features)
        pca_full.fit(self.X_scaled)
        
        explained_var_full = pca_full.explained_variance_ratio_
        cumulative_var_full = np.cumsum(explained_var_full)
        
        # Step 2: Determine optimal number of components
        if self.n_components is not None:
            # User specified n_components manually
            optimal_n = self.n_components
            if verbose:
                print(f"Using user-specified n_components: {optimal_n}")
        else:
            # Automatic selection based on variance threshold
            optimal_n = np.argmax(cumulative_var_full >= self.variance_threshold) + 1
            
            # Make sure we have at least 3 components (for 3D visualization)
            optimal_n = max(optimal_n, 3)
            
            # Make sure we don't exceed total features
            optimal_n = min(optimal_n, n_features)
            
            if verbose:
                print(f"✅ Automatic selection based on variance threshold = {self.variance_threshold:.1%}")
                print(f"✅ Selected n_components: {optimal_n}")
        
        self.optimal_n_components = optimal_n
        
        # Step 3: Refit PCA with optimal number of components
        self.pca = PCA(n_components=optimal_n)
        self.X_pca = self.pca.fit_transform(self.X_scaled)
        
        explained_var_selected = self.pca.explained_variance_ratio_
        cumulative_var_selected = np.cumsum(explained_var_selected)
        
        if verbose:
            print(f"\n" + "-"*70)
            print("EXPLAINED VARIANCE BY COMPONENT:")
            print("-"*70)
            n_to_show = min(10, len(explained_var_selected))
            for i in range(n_to_show):
                print(f"  PC{i+1:2d}: {explained_var_selected[i]:6.3f} "
                      f"({cumulative_var_selected[i]:6.3f} cumulative)")
            
            if len(explained_var_selected) > n_to_show:
                print(f"  ... ({len(explained_var_selected) - n_to_show} more components)")
            
            print(f"\n✓ Total variance explained by {optimal_n} PCs: "
                  f"{cumulative_var_selected[-1]:.3f} ({cumulative_var_selected[-1]:.1%})")
            
            # Show what would happen with common thresholds
            print(f"\n" + "-"*70)
            print("VARIANCE THRESHOLDS (for reference):")
            print("-"*70)
            for threshold in [0.80, 0.85, 0.90, 0.95, 0.99]:
                n_needed = np.argmax(cumulative_var_full >= threshold) + 1
                n_needed = min(n_needed, n_features)
                marker = " ← SELECTED" if abs(threshold - self.variance_threshold) < 0.001 else ""
                print(f"  {threshold:.0%} variance: {n_needed:3d} components{marker}")
        
        return self
    
    def plot_scree(self, output_path=None, save=True):
        """
        Plot scree plot showing explained variance with threshold line.
        """
        if self.pca is None:
            raise ValueError("Must call fit_pca() first!")
        
        explained_var = self.pca.explained_variance_ratio_
        cumulative_var = np.cumsum(explained_var)
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        x = np.arange(1, len(explained_var) + 1)
        ax.bar(x, explained_var, alpha=0.7, color='#4ECDC4', 
               edgecolor='black', label='Individual Variance', zorder=2)
        ax.plot(x, cumulative_var, 'ro-', linewidth=2, markersize=8,
                label='Cumulative Variance', zorder=3)
        
        # Add threshold line if automatic selection was used
        if self.n_components is None:
            ax.axhline(self.variance_threshold, color='green', linestyle='--', 
                      linewidth=2.5, alpha=0.8, 
                      label=f'Threshold ({self.variance_threshold:.0%})', zorder=3)
            ax.axvline(self.optimal_n_components, color='red', linestyle='--',
                      linewidth=2.5, alpha=0.8,
                      label=f'Selected: {self.optimal_n_components} PCs', zorder=3)
            
            # Add annotation
            ax.annotate(f'{self.optimal_n_components} components\n'
                       f'{cumulative_var[self.optimal_n_components-1]:.1%} variance',
                       xy=(self.optimal_n_components, cumulative_var[self.optimal_n_components-1]),
                       xytext=(self.optimal_n_components + 2, cumulative_var[self.optimal_n_components-1] - 0.1),
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', lw=2),
                       fontsize=10, fontweight='bold')
        
        ax.set_xlabel('Principal Component', fontsize=12, fontweight='bold')
        ax.set_ylabel('Explained Variance Ratio', fontsize=12, fontweight='bold')
        ax.set_title('PCA Scree Plot (K-mer Counts)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='best')
        ax.grid(True, alpha=0.3, zorder=1)
        
        # Only show up to 20 components on x-axis for readability
        if len(x) <= 20:
            ax.set_xticks(x)
        else:
            step = max(1, len(x) // 20)
            ax.set_xticks(range(0, len(x)+1, step))
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'pca_scree_plot.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def plot_2d(self, output_path=None, save=True, pc_x=0, pc_y=1):
        """
        2D scatter plot of principal components.
        
        Parameters:
        -----------
        pc_x, pc_y : int
            Which PCs to plot (0-indexed)
        """
        if self.X_pca is None:
            raise ValueError("Must call fit_pca() first!")
        
        explained_var = self.pca.explained_variance_ratio_
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        scatter = ax.scatter(self.X_pca[:, pc_x], self.X_pca[:, pc_y],
                           c=self.scores, cmap='RdYlGn', s=20, alpha=0.6,
                           edgecolors='black', linewidth=0.5, vmin=0, vmax=1)
        
        ax.set_xlabel(f'PC{pc_x+1} ({explained_var[pc_x]:.1%} variance)', 
                     fontsize=12, fontweight='bold')
        ax.set_ylabel(f'PC{pc_y+1} ({explained_var[pc_y]:.1%} variance)',
                     fontsize=12, fontweight='bold')
        ax.set_title('PCA: K-mer Count Features', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Primase Binding Score', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, f'pca_2d_PC{pc_x+1}_PC{pc_y+1}.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def plot_3d(self, output_path=None, save=True):
        """
        3D scatter plot of first 3 principal components (as in paper Figure Panel A).
        """
        if self.X_pca is None:
            raise ValueError("Must call fit_pca() first!")
        
        explained_var = self.pca.explained_variance_ratio_
        
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(self.X_pca[:, 0], self.X_pca[:, 1], self.X_pca[:, 2],
                           c=self.scores, cmap='RdYlGn', s=20, alpha=0.6,
                           edgecolors='black', linewidth=0.5, vmin=0, vmax=1)
        
        ax.set_xlabel(f'PC1 ({explained_var[0]:.1%})', fontsize=11, fontweight='bold')
        ax.set_ylabel(f'PC2 ({explained_var[1]:.1%})', fontsize=11, fontweight='bold')
        ax.set_zlabel(f'PC3 ({explained_var[2]:.1%})', fontsize=11, fontweight='bold')
        ax.set_title('PCA 3D: K-mer Count Features', fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, pad=0.1)
        cbar.set_label('Primase Binding Score', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'pca_3d_plot.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def get_top_features(self, pc=0, n=20):
        """
        Get top contributing k-mer features for a principal component.
        
        Parameters:
        -----------
        pc : int
            Principal component index (0-indexed)
        n : int
            Number of top features to return
            
        Returns:
        --------
        DataFrame with feature names and loadings
        """
        if self.pca is None:
            raise ValueError("Must call fit_pca() first!")
        
        loadings = self.pca.components_[pc]
        
        df = pd.DataFrame({
            'kmer': self.feature_names,
            'loading': loadings,
            'abs_loading': np.abs(loadings)
        }).sort_values('abs_loading', ascending=False)
        
        return df.head(n)
    
    def plot_feature_importance(self, output_path=None, save=True, n_pcs=3, n_features=15):
        """
        Plot top k-mer features contributing to first N principal components.
        """
        if self.pca is None:
            raise ValueError("Must call fit_pca() first!")
        
        fig, axes = plt.subplots(1, n_pcs, figsize=(6*n_pcs, 8))
        if n_pcs == 1:
            axes = [axes]
        
        explained_var = self.pca.explained_variance_ratio_
        
        for i, ax in enumerate(axes[:n_pcs]):
            top_features = self.get_top_features(pc=i, n=n_features)
            
            colors = ['#4ECDC4' if x > 0 else '#FF6B6B' 
                     for x in top_features['loading']]
            
            ax.barh(range(len(top_features)), top_features['loading'],
                   color=colors, alpha=0.7, edgecolor='black')
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['kmer'], fontsize=10, fontweight='bold')
            ax.set_xlabel('Loading', fontsize=11, fontweight='bold')
            ax.set_title(f'PC{i+1} ({explained_var[i]:.1%} variance)',
                        fontsize=12, fontweight='bold')
            ax.axvline(0, color='black', linestyle='--', linewidth=1)
            ax.grid(True, alpha=0.3, axis='x')
            ax.invert_yaxis()
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'pca_feature_importance.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def run_full_analysis(self, output_path=None, save=True, verbose=True):
        """
        Run complete PCA visualization pipeline (NO CLUSTERING).
        
        Clustering is performed separately on One-Hot Encoded sequences!
        
        Parameters:
        -----------
        output_path : str
            Directory to save outputs
        save : bool
            Whether to save plots
        verbose : bool
            Print progress
        """
        if output_path and save:
            os.makedirs(output_path, exist_ok=True)
        
        # Pipeline: prepare → normalize → PCA
        self.prepare_features(kmer_lengths=[2, 3, 4], verbose=verbose)
        self.normalize(verbose=verbose)
        self.fit_pca(verbose=verbose)
        
        # Visualizations
        if verbose:
            print("\n" + "="*70)
            print("CREATING PCA VISUALIZATIONS")
            print("="*70)
        
        self.plot_scree(output_path, save)
        self.plot_2d(output_path, save, pc_x=0, pc_y=1)
        self.plot_2d(output_path, save, pc_x=0, pc_y=2)
        self.plot_2d(output_path, save, pc_x=1, pc_y=2)
        self.plot_3d(output_path, save)
        self.plot_feature_importance(output_path, save, n_pcs=3)
        
        if verbose:
            print("\n" + "="*70)
            print("✓ PCA VISUALIZATION COMPLETE")
            print("="*70)
            print(f"\n📊 Summary:")
            if self.mi_top_n is not None:
                print(f"  - MI pre-selection: top {self.mi_top_n} features")
            print(f"  - Features used: {len(self.feature_names)}")
            print(f"  - Components used: {self.optimal_n_components}")
            print(f"  - Variance explained: {np.sum(self.pca.explained_variance_ratio_):.1%}")
            print("\n⚠️  Note: For clustering, use K-means on One-Hot Encoded sequences separately!")
        
        return self
    
    def save_pca_model(self, output_path):
        """
        Save PCA model for future use.
        
        Parameters:
        -----------
        output_path : str
            Directory to save model
        """
        import pickle
        
        os.makedirs(output_path, exist_ok=True)
        
        # Save PCA model
        pca_path = os.path.join(output_path, 'pca_model.pkl')
        with open(pca_path, 'wb') as f:
            pickle.dump(self.pca, f)
        print(f"✓ Saved PCA model: {pca_path}")
        
        # Save scaler
        scaler_path = os.path.join(output_path, 'minmax_scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"✓ Saved MinMax scaler: {scaler_path}")
        
        # Save feature names
        features_path = os.path.join(output_path, 'pca_feature_names.pkl')
        with open(features_path, 'wb') as f:
            pickle.dump(self.feature_names, f)
        print(f"✓ Saved feature names: {features_path}")
        
        # Save optimal n_components
        n_components_path = os.path.join(output_path, 'optimal_n_components.pkl')
        with open(n_components_path, 'wb') as f:
            pickle.dump(self.optimal_n_components, f)
        print(f"✓ Saved optimal n_components ({self.optimal_n_components}): {n_components_path}")