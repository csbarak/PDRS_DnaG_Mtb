import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (MUST be before importing pyplot)
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, spearmanr, pearsonr
import warnings
import os
warnings.filterwarnings('ignore')

class BiologicalFeatureExplorer:
    """
    EDA specifically designed for biological features including:
    - One-hot encoded features (centers)
    - Multi-hot encoded features (backgrounds)
    - Continuous features (fractions, interactions, etc.)
    """
    
    def __init__(self, feature_path, score_df, feature_type_name):
        """
        Parameters:
        -----------
        feature_path : str
            Path to feature CSV file
        score_df : pd.DataFrame
            DataFrame with score column
        feature_type_name : str
            Name for this feature set (e.g., 'Structural', 'Statistical')
        """
        self.features = pd.read_csv(feature_path)
        self.scores = score_df
        self.name = feature_type_name
        
        # Merge features with scores
        self.data = self.features.copy()
        self.data['score'] = self.scores.values
        
        # Classify feature types
        self.classify_features()
        
        print(f"✓ Loaded {self.name} features: {self.features.shape}")
        print(f"  Binary features: {len(self.binary_features)}")
        print(f"  Continuous features: {len(self.continuous_features)}")
    
    def classify_features(self):
        """Classify features as binary or continuous AND by biological group"""
        self.binary_features = []
        self.continuous_features = []
        
        for col in self.features.columns:
            unique_vals = self.features[col].dropna().unique()
            
            # Binary: only 0 and 1 (or subset)
            if len(unique_vals) <= 2 and set(unique_vals).issubset({0, 1}):
                self.binary_features.append(col)
            else:
                self.continuous_features.append(col)
        
        # ===== Group features by biological category =====
        self.feature_groups = {
            'position_specific': [],
            'flanking': [],
            'purine_pyrimidine': [],
            'strong_weak': [],
            'molecular': [],
            'thermodynamic': [],
            'structural': [],
            'complexity': [],
            'other': []
        }
        
        for col in self.features.columns:
            # Position-specific dinucleotides
            if any(col.startswith(f'{d}_') for d in ['GT', 'AG', 'AC', 'CT']) and \
               any(col.endswith(suf) for suf in ['_start', '_middle', '_end']):
                self.feature_groups['position_specific'].append(col)
            
            # Flanking features
            elif 'flank' in col:
                self.feature_groups['flanking'].append(col)
            
            # Purine/pyrimidine
            elif any(x in col for x in ['purine', 'pyrimidine', 'RY', 'YR']):
                self.feature_groups['purine_pyrimidine'].append(col)
            
            # Strong/weak
            elif 'strong' in col or 'weak' in col:
                self.feature_groups['strong_weak'].append(col)
            
            # Molecular properties
            elif any(x in col for x in ['mw', 'h_bonds', 'molecular']):
                self.feature_groups['molecular'].append(col)
            
            # Thermodynamic
            elif any(x in col for x in ['stacking', 'tm_', 'melting']):
                self.feature_groups['thermodynamic'].append(col)
            
            # Structural
            elif any(x in col for x in ['flexibility', 'palindrome', '_count', 'AA_', 'TT_', 'GG_', 'CC_', 'CG_']):
                self.feature_groups['structural'].append(col)
            
            # Complexity
            elif 'entropy' in col or 'complexity' in col:
                self.feature_groups['complexity'].append(col)
            
            # Other
            else:
                self.feature_groups['other'].append(col)
        
        print(f"DEBUG: Classified features")
        print(f"  - Binary: {len(self.binary_features)} (one-hot/multi-hot)")
        print(f"  - Continuous: {len(self.continuous_features)} (fractions, counts, etc.)")
        print(f"\nDEBUG: Feature groups:")
        for group, features in self.feature_groups.items():
            if features:
                print(f"  - {group}: {len(features)} features")
    
    def generate_full_report(self, output_dir):
        """Generate comprehensive EDA report adapted for biological features"""
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"BIOLOGICAL FEATURE ANALYSIS: {self.name}")
        print(f"{'='*60}")
        
        # 1. Basic statistics (adapted)
        print("\n1. Generating basic statistics...")
        self.basic_statistics(output_dir)
        
        # 2. Binary features analysis
        if len(self.binary_features) > 0:
            print("\n2. Analyzing binary features (one-hot/multi-hot)...")
            self.analyze_binary_features(output_dir)
        
        # 5. Score relationship (MUST come before continuous features!)
        print("\n5. Analyzing relationship with score...")
        self.score_relationship_analysis(output_dir)
        
        # 3. Continuous features analysis (NOW can use correlations)
        if len(self.continuous_features) > 0:
            print("\n3. Analyzing continuous features...")
            self.analyze_continuous_features(output_dir)
        
        # 4. Correlation analysis (adapted)
        print("\n4. Analyzing correlations...")
        self.correlation_analysis(output_dir)
        
        # 6. Feature importance by type
        print("\n6. Comparing feature types...")
        self.compare_feature_types(output_dir)
        
        # 7. Feature quality report
        print("\n7. Generating feature quality report...")
        self.feature_quality_report(output_dir)
        
        # 8. Feature groups comparison
        print("\n8. Comparing feature groups...")
        self.compare_feature_groups(output_dir)
        
        print(f"\n✓ Full report saved to: {output_dir}")
        print(f"{'='*60}\n")
    
    def basic_statistics(self, output_dir):
        """Generate basic statistics adapted for feature types"""
        
        # Separate stats for binary and continuous
        stats_list = []
        
        for col in self.features.columns:
            is_binary = col in self.binary_features
            data = self.features[col].dropna()
            
            if len(data) == 0:
                continue
            
            if is_binary:
                # Binary feature stats
                n_ones = (data == 1).sum()
                n_zeros = (data == 0).sum()
                ratio = n_ones / (n_ones + n_zeros) if (n_ones + n_zeros) > 0 else 0
                
                stats_list.append({
                    'feature': col,
                    'type': 'binary',
                    'n_samples': len(data),
                    'n_ones': n_ones,
                    'n_zeros': n_zeros,
                    'ratio_ones': ratio,
                    'mean': data.mean(),
                    'std': data.std(),
                    'min': data.min(),
                    'max': data.max()
                })
            else:
                # Continuous feature stats
                stats_list.append({
                    'feature': col,
                    'type': 'continuous',
                    'n_samples': len(data),
                    'mean': data.mean(),
                    'std': data.std(),
                    'min': data.min(),
                    'q25': data.quantile(0.25),
                    'median': data.median(),
                    'q75': data.quantile(0.75),
                    'max': data.max(),
                    'skewness': data.skew(),
                    'kurtosis': data.kurtosis()
                })
        
        stats_df = pd.DataFrame(stats_list)
        stats_df.to_csv(f"{output_dir}/01_basic_statistics.csv", index=False)
        
        print(f"  ✓ Basic statistics saved")
    
    def analyze_binary_features(self, output_dir):
        """Analyze one-hot/multi-hot encoded features"""
        
        print(f"  Analyzing {len(self.binary_features)} binary features...")
        
        # Calculate frequency of each category
        binary_stats = []
        
        for col in self.binary_features:
            data = self.features[col]
            n_ones = (data == 1).sum()
            n_samples = len(data)
            frequency = n_ones / n_samples
            
            # Chi-square test with score groups
            high_score = self.data['score'] >= self.data['score'].median()
            contingency = pd.crosstab(data, high_score)
            
            if contingency.shape == (2, 2):  # Valid contingency table
                chi2, p_val, dof, expected = chi2_contingency(contingency)
            else:
                chi2, p_val = np.nan, np.nan
            
            binary_stats.append({
                'feature': col,
                'n_ones': n_ones,
                'frequency': frequency,
                'chi2_statistic': chi2,
                'chi2_pvalue': p_val,
                'significant': p_val < 0.05 if not np.isnan(p_val) else False
            })
        
        binary_df = pd.DataFrame(binary_stats)
        binary_df = binary_df.sort_values('frequency', ascending=False)
        binary_df.to_csv(f"{output_dir}/02_binary_features_analysis.csv", index=False)
        
        print(f"  ✓ Binary features analysis saved")
        print(f"    Significant associations with score: {binary_df['significant'].sum()}")
        
        # Plot: frequency of binary features
        plt.figure(figsize=(14, 8))
        top_binary = binary_df.head(30)
        plt.barh(range(len(top_binary)), top_binary['frequency'], color='steelblue', alpha=0.7)
        plt.yticks(range(len(top_binary)), top_binary['feature'], fontsize=9)
        plt.xlabel('Frequency (proportion of 1s)', fontsize=12)
        plt.title(f'{self.name} - Binary Features Frequency (Top 30)', 
                  fontsize=14, fontweight='bold')
        plt.axvline(x=0.5, color='red', linestyle='--', linewidth=1, label='50%')
        plt.legend()
        plt.grid(alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/03_binary_features_frequency.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot: chi-square p-values
        significant_binary = binary_df[binary_df['significant']].head(30)
        if len(significant_binary) > 0:
            plt.figure(figsize=(14, 8))
            plt.barh(range(len(significant_binary)), 
                     -np.log10(significant_binary['chi2_pvalue']),
                     color='coral', alpha=0.7)
            plt.yticks(range(len(significant_binary)), significant_binary['feature'], fontsize=9)
            plt.xlabel('-log10(p-value)', fontsize=12)
            plt.title(f'{self.name} - Binary Features Association with Score (Top 30)', 
                      fontsize=14, fontweight='bold')
            plt.axvline(x=-np.log10(0.05), color='red', linestyle='--', 
                       linewidth=1, label='p=0.05 threshold')
            plt.legend()
            plt.grid(alpha=0.3, axis='x')
            plt.tight_layout()
            plt.savefig(f"{output_dir}/04_binary_features_significance.png", 
                       dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ Binary features plots saved")
    
    def analyze_continuous_features(self, output_dir):
        """Analyze continuous features vs target (score)"""
        
        print(f"  Analyzing {len(self.continuous_features)} continuous features...")
        
        # Distribution tests
        continuous_stats = []
        
        for col in self.continuous_features:
            data = self.features[col].dropna()
            
            if len(data) < 3 or data.std() == 0:
                continue
            
            # Normality test
            if len(data) <= 5000:
                _, p_shapiro = stats.shapiro(data)
            else:
                _, p_shapiro = stats.shapiro(data.sample(5000, random_state=42))
            
            continuous_stats.append({
                'feature': col,
                'mean': data.mean(),
                'std': data.std(),
                'variance': data.var(),
                'skewness': data.skew(),
                'kurtosis': data.kurtosis(),
                'shapiro_p': p_shapiro,
                'is_normal': p_shapiro > 0.05,
                'cv': data.std() / (data.mean() + 1e-10)
            })
        
        cont_df = pd.DataFrame(continuous_stats)
        cont_df = cont_df.sort_values('variance', ascending=False)
        cont_df.to_csv(f"{output_dir}/05_continuous_features_analysis.csv", index=False)
        
        print(f"  ✓ Continuous features analysis saved")
        print(f"    Normal features: {cont_df['is_normal'].sum()}/{len(cont_df)}")
        print(f"    Highly skewed (|skew|>2): {(cont_df['skewness'].abs() > 2).sum()}")
        
        # ===== NEW: Plot features vs target instead of just distributions =====
        # Use top features by correlation with score
        corr_file = f"{output_dir}/10_score_correlations.csv"
        if os.path.exists(corr_file):
            corr_df = pd.read_csv(corr_file)
            cont_corr = corr_df[corr_df['type'] == 'continuous'].head(20)
            top_continuous = cont_corr['feature'].values
        else:
            # Fallback to variance
            top_continuous = cont_df.head(20)['feature'].values
        
        fig, axes = plt.subplots(5, 4, figsize=(24, 20))
        axes = axes.ravel()
        
        for idx, col in enumerate(top_continuous):
            if idx >= 20:
                break
            
            ax = axes[idx]
            
            # Get feature and score data
            plot_data = self.data[[col, 'score']].dropna()
            
            if len(plot_data) == 0:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(col, fontsize=10)
                continue
            
            # Use hexbin for large datasets, scatter for small
            if len(plot_data) > 1000:
                # Hexbin plot (density in bins)
                hb = ax.hexbin(plot_data[col], plot_data['score'], 
                              gridsize=30, cmap='YlOrRd', mincnt=1, alpha=0.8)
                fig.colorbar(hb, ax=ax, label='Count')
            else:
                # Scatter plot
                ax.scatter(plot_data[col], plot_data['score'], 
                          alpha=0.5, s=20, color='steelblue', edgecolor='none')
            
            # Add regression line
            if plot_data[col].std() > 0:
                z = np.polyfit(plot_data[col], plot_data['score'], 1)
                p = np.poly1d(z)
                x_line = np.linspace(plot_data[col].min(), plot_data[col].max(), 100)
                ax.plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8, 
                       label=f'y={z[0]:.3f}x+{z[1]:.3f}')
            
            # Get correlation from file
            if os.path.exists(corr_file):
                corr_df = pd.read_csv(corr_file)
                feature_corr = corr_df[corr_df['feature'] == col]
                if len(feature_corr) > 0:
                    if 'pearson_r' in feature_corr.columns:
                        r = feature_corr['pearson_r'].values[0]
                    else:
                        r = feature_corr['correlation'].values[0]
                    ax.set_title(f"{col}\nr={r:.3f}", fontsize=10, fontweight='bold')
                else:
                    ax.set_title(col, fontsize=10)
            else:
                ax.set_title(col, fontsize=10)
            
            ax.set_xlabel('Feature Value', fontsize=9)
            ax.set_ylabel('Score (Target)', fontsize=9)
            ax.legend(fontsize=7, loc='best')
            ax.grid(alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(top_continuous), 20):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/06_continuous_vs_target.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Continuous features vs target plots saved")
    
    def correlation_analysis(self, output_dir):
        """Correlation analysis adapted for mixed feature types"""
        
        # Only calculate correlations between continuous features
        if len(self.continuous_features) > 1:
            cont_data = self.features[self.continuous_features]
            corr_matrix = cont_data.corr()
            
            # Save correlation matrix
            corr_matrix.to_csv(f"{output_dir}/07_correlation_matrix_continuous.csv")
            
            # Find high correlations
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.8:
                        high_corr_pairs.append({
                            'feature1': corr_matrix.columns[i],
                            'feature2': corr_matrix.columns[j],
                            'correlation': corr_val
                        })
            
            if high_corr_pairs:
                high_corr_df = pd.DataFrame(high_corr_pairs)
                high_corr_df = high_corr_df.sort_values('correlation', ascending=False, key=abs)
                high_corr_df.to_csv(f"{output_dir}/08_high_correlations.csv", index=False)
                print(f"  ✓ Found {len(high_corr_pairs)} highly correlated pairs (|r|>0.8)")
            
            # Plot heatmap (top 30 by variance)
            variances = cont_data.var().sort_values(ascending=False)
            top_features = variances.head(30).index
            corr_subset = corr_matrix.loc[top_features, top_features]
            
            plt.figure(figsize=(16, 14))
            sns.heatmap(corr_subset, annot=False, cmap='coolwarm', center=0,
                       vmin=-1, vmax=1, square=True, linewidths=0.5)
            plt.title(f'{self.name} - Continuous Features Correlation (Top 30)',
                     fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(f"{output_dir}/09_correlation_heatmap.png", dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ Correlation analysis saved (continuous features only)")
    
    def score_relationship_analysis(self, output_dir):
        """Analyze relationship between features and score (adapted for feature types)"""
        
        correlations = []
        
        # Binary features: point-biserial correlation
        for col in self.binary_features:
            data = self.data[[col, 'score']].dropna()
            if len(data) > 0:
                # Point-biserial correlation
                r, p = stats.pointbiserialr(data[col], data['score'])
                correlations.append({
                    'feature': col,
                    'type': 'binary',
                    'correlation': r,
                    'p_value': p,
                    'abs_correlation': abs(r)
                })
        
        # Continuous features: Pearson & Spearman
        for col in self.continuous_features:
            data = self.data[[col, 'score']].dropna()
            if len(data) > 0 and data[col].std() > 0:
                pearson_r, pearson_p = pearsonr(data[col], data['score'])
                spearman_r, spearman_p = spearmanr(data[col], data['score'])
                
                correlations.append({
                    'feature': col,
                    'type': 'continuous',
                    'pearson_r': pearson_r,
                    'pearson_p': pearson_p,
                    'spearman_r': spearman_r,
                    'spearman_p': spearman_p,
                    'abs_correlation': abs(pearson_r)
                })
        
        corr_df = pd.DataFrame(correlations)
        corr_df = corr_df.sort_values('abs_correlation', ascending=False)
        corr_df.to_csv(f"{output_dir}/10_score_correlations.csv", index=False)
        
        print(f"  ✓ Score correlations saved")
        print(f"    Top feature: {corr_df.iloc[0]['feature']}")
        print(f"    Top correlation: {corr_df.iloc[0]['abs_correlation']:.4f}")
        
        # Plot: top correlated features
        plt.figure(figsize=(14, 8))
        top_corr = corr_df.head(30)
        
        # Use appropriate correlation column
        if 'pearson_r' in top_corr.columns:
            corr_vals = top_corr.apply(lambda row: row['pearson_r'] if row['type'] == 'continuous' 
                                       else row['correlation'], axis=1)
        else:
            corr_vals = top_corr['correlation']
        
        colors = ['green' if x > 0 else 'red' for x in corr_vals]
        plt.barh(range(len(top_corr)), corr_vals, color=colors, alpha=0.7)
        plt.yticks(range(len(top_corr)), top_corr['feature'], fontsize=9)
        plt.xlabel('Correlation with Score', fontsize=12)
        plt.title(f'{self.name} - Top 30 Features by Correlation with Score',
                 fontsize=14, fontweight='bold')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        plt.grid(alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/11_score_correlation_barplot.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Score correlation plots saved")
    
    def compare_feature_types(self, output_dir):
        """Compare binary vs continuous features"""
        
        # Load correlations
        corr_df = pd.read_csv(f"{output_dir}/10_score_correlations.csv")
        
        binary_corrs = corr_df[corr_df['type'] == 'binary']
        continuous_corrs = corr_df[corr_df['type'] == 'continuous']
        
        comparison = {
            'Feature Type': ['Binary', 'Continuous'],
            'Count': [len(binary_corrs), len(continuous_corrs)],
            'Mean |Correlation|': [
                binary_corrs['abs_correlation'].mean() if len(binary_corrs) > 0 else 0,
                continuous_corrs['abs_correlation'].mean() if len(continuous_corrs) > 0 else 0
            ],
            'Max |Correlation|': [
                binary_corrs['abs_correlation'].max() if len(binary_corrs) > 0 else 0,
                continuous_corrs['abs_correlation'].max() if len(continuous_corrs) > 0 else 0
            ],
            'Top Feature': [
                binary_corrs.iloc[0]['feature'] if len(binary_corrs) > 0 else 'N/A',
                continuous_corrs.iloc[0]['feature'] if len(continuous_corrs) > 0 else 'N/A'
            ]
        }
        
        comp_df = pd.DataFrame(comparison)
        comp_df.to_csv(f"{output_dir}/12_feature_type_comparison.csv", index=False)
        
        print(f"  ✓ Feature type comparison saved")
        print(f"\n{comp_df.to_string(index=False)}\n")
    
    def feature_quality_report(self, output_dir):
        """Generate feature quality report adapted for feature types"""
        
        quality_metrics = []
        
        for col in self.features.columns:
            is_binary = col in self.binary_features
            data = self.features[col].dropna()
            
            if len(data) == 0:
                continue
            
            # Load correlations
            corr_df = pd.read_csv(f"{output_dir}/10_score_correlations.csv")
            feature_corr = corr_df[corr_df['feature'] == col]
            
            if len(feature_corr) > 0:
                corr_with_score = feature_corr['abs_correlation'].values[0]
            else:
                corr_with_score = 0
            
            if is_binary:
                # Binary quality metrics
                frequency = (data == 1).sum() / len(data)
                is_rare = frequency < 0.05 or frequency > 0.95  # Too rare or too common
                
                quality_score = 0
                if not is_rare:
                    quality_score += 2
                if corr_with_score > 0.1:
                    quality_score += 2
                
                quality_metrics.append({
                    'feature': col,
                    'type': 'binary',
                    'frequency': frequency,
                    'corr_with_score': corr_with_score,
                    'is_rare': is_rare,
                    'quality_score': quality_score
                })
            else:
                # Continuous quality metrics
                variance = data.var()
                zero_ratio = (data == 0).sum() / len(data)
                
                quality_score = 0
                if variance > 0.001:
                    quality_score += 2
                if corr_with_score > 0.1:
                    quality_score += 2
                if zero_ratio < 0.5:
                    quality_score += 1
                
                quality_metrics.append({
                    'feature': col,
                    'type': 'continuous',
                    'variance': variance,
                    'zero_ratio': zero_ratio,
                    'corr_with_score': corr_with_score,
                    'quality_score': quality_score
                })
        
        quality_df = pd.DataFrame(quality_metrics)
        quality_df = quality_df.sort_values('quality_score', ascending=False)
        quality_df.to_csv(f"{output_dir}/13_feature_quality.csv", index=False)
        
        # Summary
        high_quality = quality_df[quality_df['quality_score'] >= 4]
        medium_quality = quality_df[(quality_df['quality_score'] >= 2) & (quality_df['quality_score'] < 4)]
        low_quality = quality_df[quality_df['quality_score'] < 2]
        
        print(f"  ✓ Feature quality report saved")
        print(f"    High quality (score≥4): {len(high_quality)}")
        print(f"    Medium quality (2≤score<4): {len(medium_quality)}")
        print(f"    Low quality (score<2): {len(low_quality)}")
        
        # Plot quality by type
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # By quality score
        ax = axes[0]
        quality_df['quality_score'].value_counts().sort_index().plot(
            kind='bar', color='steelblue', alpha=0.7, ax=ax
        )
        ax.set_xlabel('Quality Score', fontsize=12)
        ax.set_ylabel('Number of Features', fontsize=12)
        ax.set_title('Feature Quality Distribution', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3, axis='y')
        
        # By type
        ax = axes[1]
        type_quality = quality_df.groupby(['type', 'quality_score']).size().unstack(fill_value=0)
        type_quality.plot(kind='bar', stacked=True, alpha=0.7, ax=ax, 
                         colormap='viridis')
        ax.set_xlabel('Feature Type', fontsize=12)
        ax.set_ylabel('Number of Features', fontsize=12)
        ax.set_title('Quality by Feature Type', fontsize=14, fontweight='bold')
        ax.legend(title='Quality Score')
        ax.grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/14_quality_summary.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Quality summary plots saved")
    
    def compare_feature_groups(self, output_dir):
        """Compare biological feature groups"""
        
        # Load correlations
        corr_df = pd.read_csv(f"{output_dir}/10_score_correlations.csv")
        
        # Calculate stats per group
        group_stats = []
        
        for group_name, group_features in self.feature_groups.items():
            if not group_features:
                continue
            
            # Get correlations for this group
            group_corrs = corr_df[corr_df['feature'].isin(group_features)]
            
            if len(group_corrs) == 0:
                continue
            
            # Sort by correlation
            group_corrs_sorted = group_corrs.sort_values('abs_correlation', ascending=False)
            
            group_stats.append({
                'group': group_name,
                'n_features': len(group_features),
                'mean_abs_corr': group_corrs['abs_correlation'].mean(),
                'max_abs_corr': group_corrs['abs_correlation'].max(),
                'top_feature': group_corrs_sorted.iloc[0]['feature'],
                'top_corr': group_corrs_sorted.iloc[0]['abs_correlation']
            })
        
        group_df = pd.DataFrame(group_stats)
        group_df = group_df.sort_values('mean_abs_corr', ascending=False)
        group_df.to_csv(f"{output_dir}/15_feature_group_comparison.csv", index=False)
        
        print(f"  ✓ Feature group comparison saved")
        print(f"\n{group_df.to_string(index=False)}\n")
        
        # Plot: mean correlation by group
        plt.figure(figsize=(14, 8))
        plt.barh(range(len(group_df)), group_df['mean_abs_corr'], 
                color='steelblue', alpha=0.7)
        plt.yticks(range(len(group_df)), group_df['group'], fontsize=11)
        plt.xlabel('Mean |Correlation| with Score', fontsize=12, fontweight='bold')
        plt.title(f'{self.name} - Feature Groups by Mean Correlation',
                 fontsize=14, fontweight='bold')
        plt.grid(alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/16_feature_groups_barplot.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Feature groups plot saved")
        
        return group_df