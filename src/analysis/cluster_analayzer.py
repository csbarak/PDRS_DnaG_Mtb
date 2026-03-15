"""
Cluster Feature Analysis - ENHANCED VERSION
Analyzes k-mer profiles, position effects, center preferences, 
trinucleotide preferences, and specific motif analysis for each cluster.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import mannwhitneyu


class ClusterAnalyzer:
    """
    Comprehensive analysis of sequence clusters identified by K-means.
    
    Analyzes k-mer enrichment, position effects, PWMs, cluster
    characteristics, center preferences, and trinucleotide patterns
    to understand biological strategies.
    """
    
    def __init__(self, sequences, scores, cluster_labels, kmer_results):
        """
        Initialize cluster analyzer.
        
        Parameters:
        -----------
        sequences : pandas.Series or array
            DNA sequences
        scores : array
            Binding scores
        cluster_labels : array
            Cluster assignment for each sequence
        kmer_results : dict
            Output from extract_kmer_count_features()
            Must contain 'counts' and 'correlations' keys
        """
        self.sequences = np.array(sequences)
        self.scores = np.array(scores)
        self.cluster_labels = np.array(cluster_labels)
        self.kmer_results = kmer_results
        self.n_clusters = len(np.unique(cluster_labels))
        
        self.cluster_stats = None
        self.enrichment_results = {}
        
    def calculate_cluster_statistics(self, verbose=True):
        """
        Calculate basic statistics for each cluster.
        """
        if verbose:
            print("="*70)
            print("CALCULATING CLUSTER STATISTICS")
            print("="*70)
        
        stats_list = []
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_scores = self.scores[mask]
            
            stats_list.append({
                'cluster': cluster_id,
                'size': mask.sum(),
                'percent': 100 * mask.sum() / len(self.scores),
                'mean_score': cluster_scores.mean(),
                'median_score': np.median(cluster_scores),
                'std_score': cluster_scores.std(),
                'min_score': cluster_scores.min(),
                'max_score': cluster_scores.max(),
                'q25': np.percentile(cluster_scores, 25),
                'q75': np.percentile(cluster_scores, 75),
            })
        
        self.cluster_stats = pd.DataFrame(stats_list).sort_values('mean_score', ascending=False)
        
        if verbose:
            print("\nCluster Statistics:")
            print(self.cluster_stats.to_string(index=False))
        
        return self.cluster_stats
    
    def analyze_kmer_enrichment(self, kmer_length=2, top_n=10, verbose=True):
        """
        Find enriched/depleted k-mers in each cluster.
        
        Parameters:
        -----------
        kmer_length : int
            Length of k-mers to analyze (2, 3, 4, etc.)
        top_n : int
            Number of top enriched/depleted k-mers to report
        verbose : bool
            Print results
        """
        # ✅ FIXED: Use 'counts' instead of 'fractions'
        if 'counts' not in self.kmer_results:
            raise ValueError("kmer_results must contain 'counts' key!")
        
        if kmer_length not in self.kmer_results['counts']:
            raise ValueError(f"k-mer length {kmer_length} not available in results")
        
        if verbose:
            print("\n" + "="*70)
            print(f"K-MER ENRICHMENT ANALYSIS ({kmer_length}-mers)")
            print("="*70)
        
        # ✅ Get k-mer counts
        kmer_counts = self.kmer_results['counts'][kmer_length]
        
        # ✅ Convert counts to fractions for comparison
        # Normalize by total counts per sequence
        total_counts_per_seq = kmer_counts.sum(axis=1)
        kmer_fractions = kmer_counts.div(total_counts_per_seq, axis=0)
        
        # Overall means
        overall_means = kmer_fractions.mean(axis=0)
        
        enrichment_data = []
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_fractions = kmer_fractions[mask]
            cluster_means = cluster_fractions.mean(axis=0)
            
            # Calculate enrichment (fold change)
            fold_change = cluster_means / overall_means
            
            # Statistical test (Mann-Whitney U)
            p_values = []
            for kmer in kmer_fractions.columns:
                in_cluster = cluster_fractions[kmer].values
                out_cluster = kmer_fractions[~mask][kmer].values
                
                if len(in_cluster) > 0 and len(out_cluster) > 0:
                    _, p_val = mannwhitneyu(in_cluster, out_cluster, alternative='two-sided')
                    p_values.append(p_val)
                else:
                    p_values.append(1.0)
            
            # Build results dataframe
            cluster_enrichment = pd.DataFrame({
                'kmer': kmer_fractions.columns,
                'cluster_mean': cluster_means.values,
                'overall_mean': overall_means.values,
                'fold_change': fold_change.values,
                'log2_fc': np.log2(fold_change.values + 1e-10),  # Avoid log(0)
                'p_value': p_values,
                'significant': np.array(p_values) < 0.05
            }).sort_values('log2_fc', ascending=False)
            
            self.enrichment_results[cluster_id] = cluster_enrichment
            
            if verbose:
                print(f"\n{'='*70}")
                print(f"Cluster {cluster_id} (n={mask.sum()}, mean_score={self.scores[mask].mean():.3f})")
                print(f"{'='*70}")
                
                print(f"\nTop {top_n} ENRICHED {kmer_length}-mers:")
                top_enriched = cluster_enrichment.head(top_n)
                print(top_enriched[['kmer', 'cluster_mean', 'fold_change', 'p_value']].to_string(index=False))
                
                print(f"\nTop {top_n} DEPLETED {kmer_length}-mers:")
                top_depleted = cluster_enrichment.tail(top_n)
                print(top_depleted[['kmer', 'cluster_mean', 'fold_change', 'p_value']].to_string(index=False))
        
        return self.enrichment_results
    
    def plot_kmer_enrichment_heatmap(self, kmer_length=2, top_n=15, output_path=None, save=True):
        """
        Plot heatmap of k-mer enrichment across clusters.
        """
        # Run enrichment analysis if not done yet
        if not self.enrichment_results or 0 not in self.enrichment_results:
            print(f"Running enrichment analysis for {kmer_length}-mers...")
            self.analyze_kmer_enrichment(kmer_length=kmer_length, verbose=False)
        
        # Get top variable k-mers across all clusters
        all_kmers = set()
        for cluster_id in range(self.n_clusters):
            enrichment = self.enrichment_results[cluster_id]
            top_enriched = enrichment.head(top_n)['kmer'].tolist()
            top_depleted = enrichment.tail(top_n)['kmer'].tolist()
            all_kmers.update(top_enriched + top_depleted)
        
        all_kmers = list(all_kmers)
        
        # Build matrix
        matrix = np.zeros((len(all_kmers), self.n_clusters))
        
        for cluster_id in range(self.n_clusters):
            enrichment = self.enrichment_results[cluster_id]
            for i, kmer in enumerate(all_kmers):
                fc = enrichment[enrichment['kmer'] == kmer]['log2_fc'].values
                if len(fc) > 0:
                    matrix[i, cluster_id] = fc[0]
        
        # Sort clusters by mean score
        if self.cluster_stats is not None:
            cluster_order = self.cluster_stats.sort_values('mean_score', ascending=False)['cluster'].values
            matrix = matrix[:, cluster_order]
            cluster_labels = [f"C{c}\n({self.cluster_stats[self.cluster_stats['cluster']==c]['mean_score'].values[0]:.2f})" 
                            for c in cluster_order]
        else:
            cluster_labels = [f"Cluster {i}" for i in range(self.n_clusters)]
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # ✅ NO GRID - clean heatmap
        im = ax.imshow(matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        
        ax.set_xticks(range(self.n_clusters))
        ax.set_xticklabels(cluster_labels, fontsize=10, fontweight='bold')
        ax.set_yticks(range(len(all_kmers)))
        ax.set_yticklabels(all_kmers, fontsize=9, fontweight='bold')
        
        # ✅ Remove all grid lines
        ax.grid(False)
        ax.set_frame_on(True)
        
        ax.set_xlabel('Cluster (Mean Score)', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'{kmer_length}-mer', fontsize=12, fontweight='bold')
        ax.set_title(f'{kmer_length}-mer Enrichment Across Clusters (log2 fold change)', 
                    fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('log2(Fold Change)', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, f'cluster_kmer{kmer_length}_enrichment_heatmap.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
        
    def calculate_pwm(self, cluster_id=None):
        """
        Calculate Position Weight Matrix for a cluster or all sequences.
        
        Parameters:
        -----------
        cluster_id : int or None
            If None, use all sequences
            If int, use only sequences in that cluster
        
        Returns:
        --------
        DataFrame with PWM (positions × nucleotides)
        """
        if cluster_id is not None:
            mask = self.cluster_labels == cluster_id
            seqs = self.sequences[mask]
        else:
            seqs = self.sequences
        
        # Assume all sequences same length
        seq_length = len(seqs[0])
        
        # Count matrix
        counts = {
            'A': np.zeros(seq_length),
            'C': np.zeros(seq_length),
            'G': np.zeros(seq_length),
            'T': np.zeros(seq_length),
        }
        
        for seq in seqs:
            for pos, nuc in enumerate(seq):
                if nuc in counts:
                    counts[nuc][pos] += 1
        
        # Convert to frequencies
        total = len(seqs)
        pwm = pd.DataFrame({
            'A': counts['A'] / total,
            'C': counts['C'] / total,
            'G': counts['G'] / total,
            'T': counts['T'] / total,
        })
        
        return pwm
    
    def plot_pwm_comparison(self, cluster_ids=None, output_path=None, save=True):
        """
        Plot PWM comparison for multiple clusters.
        
        Parameters:
        -----------
        cluster_ids : list or None
            List of cluster IDs to compare
            If None, plot all clusters
        """
        if cluster_ids is None:
            cluster_ids = range(self.n_clusters)
        
        n_clusters = len(cluster_ids)
        fig, axes = plt.subplots(n_clusters, 1, figsize=(14, 4*n_clusters))
        
        if n_clusters == 1:
            axes = [axes]
        
        for idx, cluster_id in enumerate(cluster_ids):
            ax = axes[idx]
            
            pwm = self.calculate_pwm(cluster_id)
            
            # Plot as stacked area
            positions = range(len(pwm))
            
            ax.fill_between(positions, 0, pwm['A'], label='A', color='#00CC00', alpha=0.7)
            ax.fill_between(positions, pwm['A'], pwm['A']+pwm['C'], label='C', color='#0000CC', alpha=0.7)
            ax.fill_between(positions, pwm['A']+pwm['C'], pwm['A']+pwm['C']+pwm['G'], 
                          label='G', color='#FFB300', alpha=0.7)
            ax.fill_between(positions, pwm['A']+pwm['C']+pwm['G'], 1.0, 
                          label='T', color='#CC0000', alpha=0.7)
            
            mask = self.cluster_labels == cluster_id
            mean_score = self.scores[mask].mean()
            n_seqs = mask.sum()
            
            ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
            ax.set_title(f'Cluster {cluster_id} (n={n_seqs}, mean_score={mean_score:.3f})', 
                        fontsize=12, fontweight='bold')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3, axis='y')
            ax.legend(loc='upper right', fontsize=10)
            
            if idx == n_clusters - 1:
                ax.set_xlabel('Position', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'cluster_pwm_comparison.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def analyze_position_effects(self, motif='GT', window_size=5, verbose=True):
        """
        Analyze position-dependent effects for a specific motif.
        
        Parameters:
        -----------
        motif : str
            Motif to analyze (e.g., 'GT', 'TG')
        window_size : int
            Sliding window size for position analysis
        """
        if verbose:
            print("\n" + "="*70)
            print(f"POSITION EFFECTS ANALYSIS: {motif}")
            print("="*70)
        
        seq_length = len(self.sequences[0])
        results = []
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_seqs = self.sequences[mask]
            
            # Count motif at each position
            motif_counts = np.zeros(seq_length - len(motif) + 1)
            
            for seq in cluster_seqs:
                for pos in range(seq_length - len(motif) + 1):
                    if seq[pos:pos+len(motif)] == motif:
                        motif_counts[pos] += 1
            
            # Normalize by number of sequences
            motif_freq = motif_counts / len(cluster_seqs)
            
            # Calculate enrichment at start vs rest
            start_region = motif_freq[:window_size].mean()
            rest_region = motif_freq[window_size:].mean()
            
            results.append({
                'cluster': cluster_id,
                'n_seqs': len(cluster_seqs),
                'mean_score': self.scores[mask].mean(),
                'start_freq': start_region,
                'rest_freq': rest_region,
                'start_enrichment': start_region / rest_region if rest_region > 0 else np.nan,
            })
        
        results_df = pd.DataFrame(results).sort_values('mean_score', ascending=False)
        
        if verbose:
            print(f"\n{motif} Position Effects by Cluster:")
            print(results_df.to_string(index=False))
        
        return results_df
    
    def plot_position_effects(self, motif='GT', output_path=None, save=True):
        """
        Plot position-dependent motif frequency for all clusters.
        """
        seq_length = len(self.sequences[0])
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Sort clusters by mean score
        if self.cluster_stats is not None:
            cluster_order = self.cluster_stats.sort_values('mean_score', ascending=False)['cluster'].values
        else:
            cluster_order = range(self.n_clusters)
        
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, self.n_clusters))
        
        for idx, cluster_id in enumerate(cluster_order):
            mask = self.cluster_labels == cluster_id
            cluster_seqs = self.sequences[mask]
            mean_score = self.scores[mask].mean()
            
            # Count motif at each position
            motif_counts = np.zeros(seq_length - len(motif) + 1)
            
            for seq in cluster_seqs:
                for pos in range(seq_length - len(motif) + 1):
                    if seq[pos:pos+len(motif)] == motif:
                        motif_counts[pos] += 1
            
            motif_freq = motif_counts / len(cluster_seqs)
            
            positions = range(len(motif_freq))
            ax.plot(positions, motif_freq, 'o-', linewidth=2, markersize=4,
                   color=colors[idx], label=f'C{cluster_id} (score={mean_score:.2f})', alpha=0.8)
        
        ax.set_xlabel('Position in Sequence', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'{motif} Frequency', fontsize=12, fontweight='bold')
        ax.set_title(f'{motif} Motif Position Effects Across Clusters', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, f'cluster_{motif}_position_effects.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def plot_score_distributions(self, output_path=None, save=True):
        """
        Plot score distributions for all clusters (violin plot).
        """
        # Prepare data
        plot_data = []
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            for score in self.scores[mask]:
                plot_data.append({
                    'cluster': f'C{cluster_id}',
                    'score': score,
                    'cluster_id': cluster_id
                })
        
        plot_df = pd.DataFrame(plot_data)
        
        # Sort clusters by mean score
        if self.cluster_stats is not None:
            cluster_order = [f'C{c}' for c in 
                           self.cluster_stats.sort_values('mean_score', ascending=False)['cluster'].values]
        else:
            cluster_order = [f'C{i}' for i in range(self.n_clusters)]
        
        # Plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        parts = ax.violinplot([plot_df[plot_df['cluster']==c]['score'].values 
                               for c in cluster_order],
                              positions=range(len(cluster_order)),
                              showmeans=True, showmedians=True, widths=0.7)
        
        # Color by mean score
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(cluster_order)))
        for pc, color in zip(parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        ax.set_xticks(range(len(cluster_order)))
        ax.set_xticklabels(cluster_order, fontsize=11, fontweight='bold')
        ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')
        ax.set_ylabel('Binding Score', fontsize=12, fontweight='bold')
        ax.set_title('Score Distributions Across Clusters', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'cluster_score_distributions.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def compare_cluster_kmer_profiles(self, kmer_length=2):
        """
        Calculate correlation between cluster k-mer profiles.
        
        Returns:
        --------
        DataFrame with correlation matrix
        """
        # ✅ FIXED: Use 'counts' instead of 'fractions'
        if 'counts' not in self.kmer_results:
            raise ValueError("kmer_results must contain 'counts' key!")
        
        # Run enrichment if not done yet
        if not self.enrichment_results or kmer_length not in [2, 3, 4]:
            self.analyze_kmer_enrichment(kmer_length=kmer_length, verbose=False)
        
        # ✅ Get counts and convert to fractions
        kmer_counts = self.kmer_results['counts'][kmer_length]
        total_counts_per_seq = kmer_counts.sum(axis=1)
        kmer_fractions = kmer_counts.div(total_counts_per_seq, axis=0)
        
        kmers = kmer_fractions.columns
        
        cluster_profiles = np.zeros((self.n_clusters, len(kmers)))
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_profiles[cluster_id, :] = kmer_fractions[mask].mean(axis=0).values
        
        # Correlation matrix
        correlation = np.corrcoef(cluster_profiles)
        
        corr_df = pd.DataFrame(
            correlation,
            columns=[f'C{i}' for i in range(self.n_clusters)],
            index=[f'C{i}' for i in range(self.n_clusters)]
        )
        
        return corr_df
    
    # =========================================================================
    # NEW ENHANCED ANALYSIS METHODS
    # =========================================================================
    
    def analyze_center_preferences(self, center_positions=[15, 16, 17], 
                                   kmer_lengths=[1, 2, 3], verbose=True):
        """
        Analyze preferred nucleotides/k-mers at center positions for each cluster.
        Shows k-mers with HIGHEST OCCURRENCE COUNT at center positions.
        
        Parameters:
        -----------
        center_positions : list
            Positions to consider as "center" (0-indexed, e.g., [15, 16, 17])
        kmer_lengths : list
            Lengths of k-mers to analyze (1=nucleotide, 2=dinucleotide, 3=trinucleotide)
        verbose : bool
            Print results
        
        Returns:
        --------
        dict : Results for each k-mer length
        """
        if verbose:
            print("\n" + "="*70)
            print(f"CENTER PREFERENCES ANALYSIS (positions {center_positions})")
            print("="*70)
        
        results = {}
        
        for kmer_len in kmer_lengths:
            if verbose:
                print(f"\n{'='*70}")
                print(f"Analyzing {kmer_len}-mers at center")
                print(f"{'='*70}")
            
            cluster_results = []
            
            for cluster_id in range(self.n_clusters):
                mask = self.cluster_labels == cluster_id
                cluster_seqs = self.sequences[mask]
                mean_score = self.scores[mask].mean()
                n_seqs = len(cluster_seqs)
                
                # Count k-mers at center positions (RAW COUNTS)
                kmer_counts = {}
                
                for seq in cluster_seqs:
                    for pos in center_positions:
                        if pos + kmer_len <= len(seq):
                            kmer = seq[pos:pos+kmer_len]
                            kmer_counts[kmer] = kmer_counts.get(kmer, 0) + 1
                
                # Sort by count (highest first)
                sorted_kmers = sorted(kmer_counts.items(), key=lambda x: x[1], reverse=True)
                
                # Get top 5
                top_kmers = sorted_kmers[:5]
                
                result = {
                    'cluster': cluster_id,
                    'n_seqs': n_seqs,
                    'mean_score': mean_score,
                    'top_1_kmer': top_kmers[0][0] if len(top_kmers) > 0 else 'N/A',
                    'top_1_count': top_kmers[0][1] if len(top_kmers) > 0 else 0,
                    'top_1_percent': (top_kmers[0][1] / n_seqs * 100) if len(top_kmers) > 0 else 0,
                    'top_2_kmer': top_kmers[1][0] if len(top_kmers) > 1 else 'N/A',
                    'top_2_count': top_kmers[1][1] if len(top_kmers) > 1 else 0,
                    'top_2_percent': (top_kmers[1][1] / n_seqs * 100) if len(top_kmers) > 1 else 0,
                    'top_3_kmer': top_kmers[2][0] if len(top_kmers) > 2 else 'N/A',
                    'top_3_count': top_kmers[2][1] if len(top_kmers) > 2 else 0,
                    'top_3_percent': (top_kmers[2][1] / n_seqs * 100) if len(top_kmers) > 2 else 0,
                }
                
                cluster_results.append(result)
                
                if verbose:
                    print(f"\nCluster {cluster_id} (n={n_seqs}, score={mean_score:.3f}):")
                    print(f"  Top {kmer_len}-mers at center (positions {center_positions}):")
                    for i, (kmer, count) in enumerate(top_kmers[:5], 1):
                        percent = count / n_seqs * 100
                        print(f"    {i}. {kmer}: {count:,} occurrences ({percent:.1f}% of sequences)")
            
            results_df = pd.DataFrame(cluster_results).sort_values('mean_score', ascending=False)
            results[kmer_len] = results_df
            
            if verbose:
                print(f"\n{'-'*70}")
                print(f"Summary for {kmer_len}-mers:")
                print(results_df[['cluster', 'mean_score', 'top_1_kmer', 'top_1_count', 
                                 'top_2_kmer', 'top_2_count']].to_string(index=False))
        
        return results
    
    def analyze_preferred_trinucleotide_global(self, verbose=True):
        """
        Find the most preferred trinucleotide (anywhere in sequence) for each cluster.
        
        Returns:
        --------
        DataFrame with top trinucleotides per cluster
        """
        if verbose:
            print("\n" + "="*70)
            print("PREFERRED TRINUCLEOTIDE ANALYSIS (Global)")
            print("="*70)
        
        cluster_results = []
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_seqs = self.sequences[mask]
            mean_score = self.scores[mask].mean()
            
            # Count all trinucleotides in cluster
            trinuc_counts = {}
            total_trinucs = 0
            
            for seq in cluster_seqs:
                for i in range(len(seq) - 2):
                    trinuc = seq[i:i+3]
                    trinuc_counts[trinuc] = trinuc_counts.get(trinuc, 0) + 1
                    total_trinucs += 1
            
            # Convert to frequencies
            trinuc_freqs = {k: v/total_trinucs for k, v in trinuc_counts.items()}
            sorted_trinucs = sorted(trinuc_freqs.items(), key=lambda x: x[1], reverse=True)
            
            # Get top 10
            top_trinucs = sorted_trinucs[:10]
            
            result = {
                'cluster': cluster_id,
                'n_seqs': len(cluster_seqs),
                'mean_score': mean_score,
                'preferred_trinuc': top_trinucs[0][0],
                'preferred_freq': top_trinucs[0][1],
                'rank_2': f"{top_trinucs[1][0]} ({top_trinucs[1][1]:.4f})" if len(top_trinucs) > 1 else 'N/A',
                'rank_3': f"{top_trinucs[2][0]} ({top_trinucs[2][1]:.4f})" if len(top_trinucs) > 2 else 'N/A',
                'rank_4': f"{top_trinucs[3][0]} ({top_trinucs[3][1]:.4f})" if len(top_trinucs) > 3 else 'N/A',
                'rank_5': f"{top_trinucs[4][0]} ({top_trinucs[4][1]:.4f})" if len(top_trinucs) > 4 else 'N/A',
            }
            
            cluster_results.append(result)
            
            if verbose:
                print(f"\nCluster {cluster_id} (n={len(cluster_seqs)}, score={mean_score:.3f}):")
                print("  Top 10 trinucleotides:")
                for i, (trinuc, freq) in enumerate(top_trinucs[:10], 1):
                    print(f"    {i:2d}. {trinuc}: {freq:.5f} ({freq*100:.3f}%)")
        
        results_df = pd.DataFrame(cluster_results).sort_values('mean_score', ascending=False)
        
        if verbose:
            print(f"\n{'='*70}")
            print("Summary:")
            print(results_df[['cluster', 'mean_score', 'preferred_trinuc', 
                            'preferred_freq', 'rank_2', 'rank_3']].to_string(index=False))
        
        return results_df
    
    def analyze_center_motif(self, motif='GTC', center_start=15, verbose=True):
        """
        Count sequences where the motif appears at a specific center position.
        
        Parameters:
        -----------
        motif : str
            Motif to search for (e.g., 'GTC')
        center_start : int
            Starting position of center (0-indexed)
            For example: center_start=15 checks positions [15:18] for 3-mer like 'GTC'
        verbose : bool
            Print results
        
        Returns:
        --------
        DataFrame with motif occurrence statistics per cluster
        
        Example:
        --------
        If motif='GTC' and center_start=15:
        - Checks if sequence[15:18] == 'GTC'
        - Returns count of sequences with exact match at this position
        """
        if verbose:
            print("\n" + "="*70)
            print(f"CENTER MOTIF ANALYSIS: {motif} at position {center_start}")
            print(f"(Checking positions [{center_start}:{center_start + len(motif)}])")
            print("="*70)
        
        motif_len = len(motif)
        cluster_results = []
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_seqs = self.sequences[mask]
            mean_score = self.scores[mask].mean()
            n_seqs = len(cluster_seqs)
            
            # Count sequences with exact motif at center position
            motif_count = 0
            
            for seq in cluster_seqs:
                if center_start + motif_len <= len(seq):
                    if seq[center_start:center_start + motif_len] == motif:
                        motif_count += 1
            
            # Calculate percentage
            motif_percent = (motif_count / n_seqs * 100) if n_seqs > 0 else 0
            
            result = {
                'cluster': cluster_id,
                'n_seqs': n_seqs,
                'mean_score': mean_score,
                'motif': motif,
                'center_position': f'[{center_start}:{center_start + motif_len}]',
                'seqs_with_motif': motif_count,
                'motif_percent': motif_percent,
            }
            
            cluster_results.append(result)
            
            if verbose:
                print(f"\nCluster {cluster_id} (n={n_seqs}, score={mean_score:.3f}):")
                print(f"  Sequences with '{motif}' at position [{center_start}:{center_start + motif_len}]: "
                      f"{motif_count:,}/{n_seqs:,} ({motif_percent:.1f}%)")
        
        results_df = pd.DataFrame(cluster_results).sort_values('mean_score', ascending=False)
        
        if verbose:
            print(f"\n{'='*70}")
            print("Summary:")
            print(results_df[['cluster', 'mean_score', 'seqs_with_motif', 'motif_percent']].to_string(index=False))
        
        return results_df
        
        if verbose:
            print(f"\n{'='*70}")
            print("Summary:")
            display_cols = ['cluster', 'mean_score', 'seqs_with_motif', 'motif_percent']
            display_cols += [f'pos_{pos}' for pos in center_positions]
            print(results_df[display_cols].to_string(index=False))
        
        return results_df
    
    def plot_center_trinucleotide_heatmap(self, center_positions=[15, 16, 17], 
                                         top_n=20, output_path=None, save=True):
        """
        Plot heatmap showing trinucleotide preferences at center for each cluster.
        
        Parameters:
        -----------
        center_positions : list
            Center positions to analyze
        top_n : int
            Number of top trinucleotides to show
        """
        # Count trinucleotides at center for each cluster
        all_trinucs = set()
        cluster_freqs = {}
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_seqs = self.sequences[mask]
            
            trinuc_counts = {}
            total_count = 0
            
            for seq in cluster_seqs:
                for pos in center_positions:
                    if pos + 3 <= len(seq):
                        trinuc = seq[pos:pos+3]
                        trinuc_counts[trinuc] = trinuc_counts.get(trinuc, 0) + 1
                        total_count += 1
            
            # Convert to frequencies
            trinuc_freqs = {k: v/total_count for k, v in trinuc_counts.items()}
            cluster_freqs[cluster_id] = trinuc_freqs
            all_trinucs.update(trinuc_freqs.keys())
        
        # Find top variable trinucleotides across all clusters
        trinuc_variance = {}
        for trinuc in all_trinucs:
            freqs = [cluster_freqs[c].get(trinuc, 0) for c in range(self.n_clusters)]
            trinuc_variance[trinuc] = np.var(freqs)
        
        top_trinucs = sorted(trinuc_variance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        top_trinuc_names = [t[0] for t in top_trinucs]
        
        # Build matrix
        matrix = np.zeros((len(top_trinuc_names), self.n_clusters))
        for i, trinuc in enumerate(top_trinuc_names):
            for cluster_id in range(self.n_clusters):
                matrix[i, cluster_id] = cluster_freqs[cluster_id].get(trinuc, 0)
        
        # Sort clusters by mean score
        if self.cluster_stats is not None:
            cluster_order = self.cluster_stats.sort_values('mean_score', ascending=False)['cluster'].values
            matrix = matrix[:, cluster_order]
            cluster_labels = [f"C{c}\n({self.cluster_stats[self.cluster_stats['cluster']==c]['mean_score'].values[0]:.2f})" 
                            for c in cluster_order]
        else:
            cluster_labels = [f"Cluster {i}" for i in range(self.n_clusters)]
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=matrix.max())
        
        ax.set_xticks(range(self.n_clusters))
        ax.set_xticklabels(cluster_labels, fontsize=10, fontweight='bold')
        ax.set_yticks(range(len(top_trinuc_names)))
        ax.set_yticklabels(top_trinuc_names, fontsize=9, fontweight='bold', family='monospace')
        
        ax.set_xlabel('Cluster (Mean Score)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Trinucleotide', fontsize=12, fontweight='bold')
        ax.set_title(f'Center Trinucleotide Preferences (positions {center_positions})', 
                    fontsize=14, fontweight='bold')
        
        # Add values to cells
        for i in range(len(top_trinuc_names)):
            for j in range(self.n_clusters):
                text = ax.text(j, i, f'{matrix[i, j]:.3f}',
                             ha="center", va="center", color="black", fontsize=7)
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Frequency', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'cluster_center_trinucleotide_heatmap.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def plot_center_trinucleotide_enrichment(self, center_positions=[15, 16, 17], 
                                            top_n=50, output_path=None, save=True):
        """
        Plot enrichment heatmap of trinucleotides at CENTER positions (like the global enrichment).
        Shows log2 fold change of trinucleotide frequency at center vs overall dataset.
        
        Parameters:
        -----------
        center_positions : list
            Center positions to analyze (e.g., [15, 16, 17])
        top_n : int
            Number of top variable trinucleotides to show
        output_path : str
            Directory to save the plot
        save : bool
            Whether to save the plot
        
        Returns:
        --------
        matplotlib figure
        """
        # Calculate overall trinucleotide frequencies at center (across all sequences)
        overall_trinuc_counts = {}
        overall_total = 0
        
        for seq in self.sequences:
            for pos in center_positions:
                if pos + 3 <= len(seq):
                    trinuc = seq[pos:pos+3]
                    overall_trinuc_counts[trinuc] = overall_trinuc_counts.get(trinuc, 0) + 1
                    overall_total += 1
        
        overall_freqs = {k: v/overall_total for k, v in overall_trinuc_counts.items()}
        
        # Calculate per-cluster frequencies and fold changes
        cluster_enrichments = {}
        all_trinucs = set(overall_freqs.keys())
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_seqs = self.sequences[mask]
            
            # Count trinucleotides at center in this cluster
            cluster_trinuc_counts = {}
            cluster_total = 0
            
            for seq in cluster_seqs:
                for pos in center_positions:
                    if pos + 3 <= len(seq):
                        trinuc = seq[pos:pos+3]
                        cluster_trinuc_counts[trinuc] = cluster_trinuc_counts.get(trinuc, 0) + 1
                        cluster_total += 1
            
            # Calculate frequencies
            cluster_freqs = {k: v/cluster_total for k, v in cluster_trinuc_counts.items()}
            
            # Calculate fold change (enrichment)
            fold_changes = {}
            for trinuc in all_trinucs:
                cluster_freq = cluster_freqs.get(trinuc, 0)
                overall_freq = overall_freqs.get(trinuc, 1e-10)
                fold_change = cluster_freq / overall_freq if overall_freq > 0 else 0
                log2_fc = np.log2(fold_change + 1e-10)
                fold_changes[trinuc] = log2_fc
            
            cluster_enrichments[cluster_id] = fold_changes
        
        # Find top variable trinucleotides
        trinuc_variance = {}
        for trinuc in all_trinucs:
            fcs = [cluster_enrichments[c].get(trinuc, 0) for c in range(self.n_clusters)]
            trinuc_variance[trinuc] = np.var(fcs)
        
        top_trinucs = sorted(trinuc_variance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        top_trinuc_names = [t[0] for t in top_trinucs]
        
        # Build matrix
        matrix = np.zeros((len(top_trinuc_names), self.n_clusters))
        for i, trinuc in enumerate(top_trinuc_names):
            for cluster_id in range(self.n_clusters):
                matrix[i, cluster_id] = cluster_enrichments[cluster_id].get(trinuc, 0)
        
        # Sort clusters by mean score
        if self.cluster_stats is not None:
            cluster_order = self.cluster_stats.sort_values('mean_score', ascending=False)['cluster'].values
            matrix = matrix[:, cluster_order]
            cluster_labels = [f"C{c}\n({self.cluster_stats[self.cluster_stats['cluster']==c]['mean_score'].values[0]:.2f})" 
                            for c in cluster_order]
        else:
            cluster_labels = [f"Cluster {i}" for i in range(self.n_clusters)]
        
        # Plot (matching style of global enrichment heatmap)
        fig, ax = plt.subplots(figsize=(12, max(10, len(top_trinuc_names) * 0.2)))
        
        # ✅ NO GRID - clean heatmap
        im = ax.imshow(matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
        
        ax.set_xticks(range(self.n_clusters))
        ax.set_xticklabels(cluster_labels, fontsize=10, fontweight='bold')
        ax.set_yticks(range(len(top_trinuc_names)))
        ax.set_yticklabels(top_trinuc_names, fontsize=9, fontweight='bold', family='monospace')
        
        # ✅ Remove all grid lines
        ax.grid(False)
        ax.set_frame_on(True)  # Keep the frame but no internal lines
        
        ax.set_xlabel('Cluster (Mean Score)', fontsize=12, fontweight='bold')
        ax.set_ylabel('3-mer', fontsize=12, fontweight='bold')
        ax.set_title(f'3-mer Enrichment at Center (positions {center_positions}) - log2 fold change', 
                    fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('log2(Fold Change)', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'cluster_center_3mer_enrichment.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def plot_center_motif_comparison(self, motifs=['GTC', 'GTG', 'GTA', 'CTC', 'TTC', 'ATC'],
                                    center_start=15, 
                                    output_path=None, save=True):
        """
        Compare multiple motifs at center position across clusters.
        
        Parameters:
        -----------
        motifs : list
            List of motifs to compare
        center_start : int
            Starting position of center (0-indexed)
        """
        # Analyze each motif
        motif_data = {}
        for motif in motifs:
            results = self.analyze_center_motif(motif, center_start, verbose=False)
            motif_data[motif] = results
        
        # Build matrix
        matrix = np.zeros((len(motifs), self.n_clusters))
        
        for i, motif in enumerate(motifs):
            for cluster_id in range(self.n_clusters):
                percent = motif_data[motif][motif_data[motif]['cluster'] == cluster_id]['motif_percent'].values[0]
                matrix[i, cluster_id] = percent
        
        # Sort clusters by mean score
        if self.cluster_stats is not None:
            cluster_order = self.cluster_stats.sort_values('mean_score', ascending=False)['cluster'].values
            matrix = matrix[:, cluster_order]
            cluster_labels = [f"C{c}\n({self.cluster_stats[self.cluster_stats['cluster']==c]['mean_score'].values[0]:.2f})" 
                            for c in cluster_order]
        else:
            cluster_labels = [f"Cluster {i}" for i in range(self.n_clusters)]
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=50)
        
        ax.set_xticks(range(self.n_clusters))
        ax.set_xticklabels(cluster_labels, fontsize=11, fontweight='bold')
        ax.set_yticks(range(len(motifs)))
        ax.set_yticklabels(motifs, fontsize=11, fontweight='bold', family='monospace')
        
        ax.set_xlabel('Cluster (Mean Score)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Motif', fontsize=12, fontweight='bold')
        ax.set_title(f'Center Motif Comparison (position {center_start})', 
                    fontsize=14, fontweight='bold')
        
        # Add percentage values
        for i in range(len(motifs)):
            for j in range(self.n_clusters):
                text = ax.text(j, i, f'{matrix[i, j]:.1f}%',
                             ha="center", va="center", 
                             color="white" if matrix[i, j] > 25 else "black", 
                             fontsize=9, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Percentage of Sequences', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'cluster_center_motif_comparison.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def get_cluster_consensus(self, cluster_id):
        """
        Get consensus sequence for a cluster.
        At each position, choose the most common nucleotide.
        
        Parameters:
        -----------
        cluster_id : int
            Cluster ID
            
        Returns:
        --------
        str : Consensus sequence
        """
        mask = self.cluster_labels == cluster_id
        cluster_seqs = self.sequences[mask]
        
        seq_length = len(cluster_seqs[0])
        consensus = []
        
        for pos in range(seq_length):
            # Count nucleotides at this position
            nucs = {'A': 0, 'C': 0, 'G': 0, 'T': 0}
            for seq in cluster_seqs:
                nuc = seq[pos]
                if nuc in nucs:
                    nucs[nuc] += 1
            
            # Get most common
            most_common = max(nucs.items(), key=lambda x: x[1])
            consensus.append(most_common[0])
        
        return ''.join(consensus)
    
    def get_cluster_trinucleotide_consensus(self, cluster_id):
        """
        Get consensus sequence based on most common TRINUCLEOTIDES in windows.
        This is more biologically meaningful than position-by-position consensus.
        
        Windows:
        - 0:3, 3:6, 6:9, 9:12, 12:15, 15:18, 18:21, 21:24, 24:27, 27:30
        - Position 30 is handled separately (single nucleotide)
        
        Parameters:
        -----------
        cluster_id : int
            Cluster ID
            
        Returns:
        --------
        str : Trinucleotide-based consensus sequence
        """
        mask = self.cluster_labels == cluster_id
        cluster_seqs = self.sequences[mask]
        
        seq_length = len(cluster_seqs[0])
        consensus_parts = []
        
        # Process in windows of 3
        for start in range(0, seq_length - 2, 3):
            end = start + 3
            
            # Count trinucleotides in this window
            trinuc_counts = {}
            for seq in cluster_seqs:
                trinuc = seq[start:end]
                trinuc_counts[trinuc] = trinuc_counts.get(trinuc, 0) + 1
            
            # Get most common trinucleotide
            if trinuc_counts:
                most_common = max(trinuc_counts.items(), key=lambda x: x[1])
                consensus_parts.append(most_common[0])
        
        # Handle last position(s) if sequence length is not divisible by 3
        last_window_end = (seq_length // 3) * 3
        if last_window_end < seq_length:
            # Count remaining nucleotide(s)
            remaining = seq_length - last_window_end
            for i in range(remaining):
                pos = last_window_end + i
                nucs = {'A': 0, 'C': 0, 'G': 0, 'T': 0}
                for seq in cluster_seqs:
                    nuc = seq[pos]
                    if nuc in nucs:
                        nucs[nuc] += 1
                most_common = max(nucs.items(), key=lambda x: x[1])
                consensus_parts.append(most_common[0])
        
        return ''.join(consensus_parts)
    
    def analyze_cluster_characteristics(self, verbose=True):
        """
        Analyze and summarize the key characteristics of each cluster.
        
        Returns:
        --------
        DataFrame with cluster characteristics
        """
        if verbose:
            print("\n" + "="*70)
            print("CLUSTER CHARACTERIZATION ANALYSIS")
            print("="*70)
        
        results = []
        
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_seqs = self.sequences[mask]
            mean_score = self.scores[mask].mean()
            n_seqs = len(cluster_seqs)
            
            # Get BOTH consensus sequences
            consensus_nucleotide = self.get_cluster_consensus(cluster_id)
            consensus_trinucleotide = self.get_cluster_trinucleotide_consensus(cluster_id)
            
            # Center sequences (positions 15-17)
            center_nuc = consensus_nucleotide[15:18]
            center_trinuc = consensus_trinucleotide[15:18]
            
            # GC content (using trinucleotide consensus)
            gc_count = consensus_trinucleotide.count('G') + consensus_trinucleotide.count('C')
            gc_content = gc_count / len(consensus_trinucleotide) * 100
            
            # Count most common trinucleotide at center (positions 15:18)
            center_trinuc_counts = {}
            for seq in cluster_seqs:
                if 15 + 3 <= len(seq):
                    trinuc = seq[15:18]
                    center_trinuc_counts[trinuc] = center_trinuc_counts.get(trinuc, 0) + 1
            
            if center_trinuc_counts:
                top_center_trinuc = max(center_trinuc_counts.items(), key=lambda x: x[1])
                top_center_trinuc_name = top_center_trinuc[0]
                top_center_trinuc_freq = top_center_trinuc[1] / n_seqs * 100
            else:
                top_center_trinuc_name = 'N/A'
                top_center_trinuc_freq = 0
            
            result = {
                'cluster': cluster_id,
                'n_seqs': n_seqs,
                'mean_score': mean_score,
                'consensus_nucleotide': consensus_nucleotide,
                'consensus_trinucleotide': consensus_trinucleotide,
                'center_nuc': center_nuc,
                'center_trinuc': center_trinuc,
                'gc_content': gc_content,
                'top_center_trinuc': top_center_trinuc_name,
                'top_center_trinuc_freq': top_center_trinuc_freq,
            }
            
            results.append(result)
            
            if verbose:
                print(f"\n{'='*70}")
                print(f"Cluster {cluster_id} (n={n_seqs:,}, score={mean_score:.3f})")
                print(f"{'='*70}")
                print(f"Consensus (nucleotide-based):")
                print(f"  {consensus_nucleotide}")
                print(f"  {'               ^^^         = Center (15-17)'}")
                print(f"\nConsensus (trinucleotide-based): ⭐ RECOMMENDED")
                print(f"  {consensus_trinucleotide}")
                print(f"  {'               ^^^         = Center (15-17)'}")
                print(f"\nKey features:")
                print(f"  - Center (nucleotide): {center_nuc}")
                print(f"  - Center (trinucleotide): {center_trinuc} ⭐")
                print(f"  - GC content: {gc_content:.1f}%")
                print(f"  - Top trinucleotide at center: {top_center_trinuc_name} ({top_center_trinuc_freq:.1f}%)")
        
        results_df = pd.DataFrame(results).sort_values('mean_score', ascending=False)
        
        if verbose:
            print(f"\n{'='*70}")
            print("Summary:")
            print(results_df[['cluster', 'mean_score', 'center_trinuc', 
                            'gc_content', 'top_center_trinuc']].to_string(index=False))
        
        return results_df
    
    def plot_consensus_comparison(self, use_trinucleotide=True, output_path=None, save=True):
        """
        Plot comparison of consensus sequences for all clusters.
        Highlights differences between clusters.
        
        Parameters:
        -----------
        use_trinucleotide : bool
            If True, use trinucleotide-based consensus (RECOMMENDED)
            If False, use nucleotide-based consensus
        """
        # Get consensus for each cluster
        consensuses = []
        for cluster_id in range(self.n_clusters):
            if use_trinucleotide:
                consensus = self.get_cluster_trinucleotide_consensus(cluster_id)
            else:
                consensus = self.get_cluster_consensus(cluster_id)
            consensuses.append(consensus)
        
        seq_length = len(consensuses[0])
        
        # Sort clusters by mean score
        if self.cluster_stats is not None:
            cluster_order = self.cluster_stats.sort_values('mean_score', ascending=False)['cluster'].values
        else:
            cluster_order = range(self.n_clusters)
        
        # Create matrix (nucleotides as numbers)
        nuc_to_num = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        matrix = np.zeros((self.n_clusters, seq_length))
        
        for idx, cluster_id in enumerate(cluster_order):
            consensus = consensuses[cluster_id]
            for pos, nuc in enumerate(consensus):
                matrix[idx, pos] = nuc_to_num.get(nuc, -1)
        
        # Plot
        fig, ax = plt.subplots(figsize=(16, self.n_clusters * 0.8))
        
        # Custom colormap (A=green, C=blue, G=yellow, T=red)
        colors = ['#00CC00', '#0000CC', '#FFB300', '#CC0000']
        cmap = plt.matplotlib.colors.ListedColormap(colors)
        
        im = ax.imshow(matrix, cmap=cmap, aspect='auto', vmin=0, vmax=3)
        
        # Cluster labels
        cluster_labels = []
        for cluster_id in cluster_order:
            mean_score = self.cluster_stats[self.cluster_stats['cluster']==cluster_id]['mean_score'].values[0]
            n_seqs = self.cluster_stats[self.cluster_stats['cluster']==cluster_id]['size'].values[0]
            cluster_labels.append(f"C{cluster_id}\n(score={mean_score:.2f}\nn={n_seqs:,})")
        
        ax.set_yticks(range(self.n_clusters))
        ax.set_yticklabels(cluster_labels, fontsize=9, fontweight='bold')
        
        # Position labels
        ax.set_xticks(range(0, seq_length, 2))
        ax.set_xticklabels(range(0, seq_length, 2), fontsize=8)
        
        # Highlight center (positions 15-17)
        ax.axvline(14.5, color='red', linewidth=2, linestyle='--', alpha=0.5)
        ax.axvline(17.5, color='red', linewidth=2, linestyle='--', alpha=0.5)
        
        ax.set_xlabel('Position in Sequence', fontsize=12, fontweight='bold')
        ax.set_ylabel('Cluster', fontsize=12, fontweight='bold')
        
        title = 'Consensus Sequences by Cluster'
        if use_trinucleotide:
            title += ' (Trinucleotide-based)'
        else:
            title += ' (Nucleotide-based)'
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Add text labels for nucleotides
        for i in range(self.n_clusters):
            for j in range(seq_length):
                nuc_num = matrix[i, j]
                if nuc_num >= 0:
                    nuc = list(nuc_to_num.keys())[int(nuc_num)]
                    color = 'white' if nuc in ['C', 'T'] else 'black'
                    ax.text(j, i, nuc, ha='center', va='center', 
                           color=color, fontsize=7, fontweight='bold', family='monospace')
        
        # Legend
        legend_elements = [
            plt.matplotlib.patches.Patch(facecolor='#00CC00', label='A'),
            plt.matplotlib.patches.Patch(facecolor='#0000CC', label='C'),
            plt.matplotlib.patches.Patch(facecolor='#FFB300', label='G'),
            plt.matplotlib.patches.Patch(facecolor='#CC0000', label='T'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.05, 1), 
                 fontsize=10, title='Nucleotide')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'cluster_consensus_sequences.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def compare_clusters_pairwise(self, cluster_a, cluster_b, use_trinucleotide=True, verbose=True):
        """
        Compare two clusters to find distinguishing features.
        
        Parameters:
        -----------
        cluster_a, cluster_b : int
            Cluster IDs to compare
        use_trinucleotide : bool
            If True, use trinucleotide-based consensus (RECOMMENDED)
            If False, use nucleotide-based consensus
        verbose : bool
            Print results
            
        Returns:
        --------
        dict with comparison results
        """
        if verbose:
            print("\n" + "="*70)
            print(f"PAIRWISE CLUSTER COMPARISON: C{cluster_a} vs C{cluster_b}")
            consensus_type = "Trinucleotide-based" if use_trinucleotide else "Nucleotide-based"
            print(f"(Using {consensus_type} consensus)")
            print("="*70)
        
        # Get consensus sequences
        if use_trinucleotide:
            cons_a = self.get_cluster_trinucleotide_consensus(cluster_a)
            cons_b = self.get_cluster_trinucleotide_consensus(cluster_b)
        else:
            cons_a = self.get_cluster_consensus(cluster_a)
            cons_b = self.get_cluster_consensus(cluster_b)
        
        # Find differences
        differences = []
        for pos in range(len(cons_a)):
            if cons_a[pos] != cons_b[pos]:
                differences.append({
                    'position': pos,
                    'cluster_a_nuc': cons_a[pos],
                    'cluster_b_nuc': cons_b[pos],
                })
        
        # Get scores
        score_a = self.scores[self.cluster_labels == cluster_a].mean()
        score_b = self.scores[self.cluster_labels == cluster_b].mean()
        
        result = {
            'cluster_a': cluster_a,
            'cluster_b': cluster_b,
            'score_a': score_a,
            'score_b': score_b,
            'consensus_a': cons_a,
            'consensus_b': cons_b,
            'n_differences': len(differences),
            'differences': differences,
        }
        
        if verbose:
            print(f"\nCluster {cluster_a}: score={score_a:.3f}")
            print(f"Cluster {cluster_b}: score={score_b:.3f}")
            print(f"\nConsensus sequences:")
            print(f"  C{cluster_a}: {cons_a}")
            print(f"  C{cluster_b}: {cons_b}")
            print(f"\nDifferences at {len(differences)} positions:")
            for diff in differences[:10]:  # Show first 10
                pos = diff['position']
                marker = " ← CENTER" if 15 <= pos <= 17 else ""
                print(f"  Position {pos:2d}: {diff['cluster_a_nuc']} → {diff['cluster_b_nuc']}{marker}")
            if len(differences) > 10:
                print(f"  ... and {len(differences)-10} more")
        
        return result
    
    def run_full_analysis(self, pca_analyzer=None, output_path=None, save=True, verbose=True):
        """
        Run complete cluster analysis pipeline INCLUDING NEW ENHANCED ANALYSES.
        Saves all results (plots AND data tables) to output_path.
        
        Parameters:
        -----------
        pca_analyzer : PCAAnalyzer, optional
            Not used anymore (clustering is done on OHE, not PCA)
        output_path : str
            Directory to save outputs (plots + CSV files)
        save : bool
            Whether to save plots and CSV files
        verbose : bool
            Print progress
        """
        if output_path and save:
            os.makedirs(output_path, exist_ok=True)
        
        if verbose:
            print("\n" + "="*70)
            print("RUNNING COMPLETE ENHANCED CLUSTER ANALYSIS")
            print("="*70)
        
        # 1. Basic statistics
        self.calculate_cluster_statistics(verbose=verbose)
        if save and output_path:
            csv_path = os.path.join(output_path, 'cluster_statistics.csv')
            self.cluster_stats.to_csv(csv_path, index=False)
            if verbose:
                print(f"✓ Saved: {csv_path}")
        
        # 2. k-mer enrichment
        for k in [2, 3, 4]:
            if k in self.kmer_results['counts']:
                self.analyze_kmer_enrichment(kmer_length=k, top_n=10, verbose=verbose)
                self.plot_kmer_enrichment_heatmap(kmer_length=k, top_n=15, 
                                                output_path=output_path, save=save)
                
                # Save enrichment results for each cluster
                if save and output_path:
                    for cluster_id in range(self.n_clusters):
                        csv_path = os.path.join(output_path, f'cluster_{cluster_id}_kmer{k}_enrichment.csv')
                        self.enrichment_results[cluster_id].to_csv(csv_path, index=False)
                    if verbose:
                        print(f"✓ Saved: {k}-mer enrichment CSVs for all clusters")
        
        # 3. PWM comparison
        if verbose:
            print("\n" + "="*70)
            print("CREATING PWM COMPARISON")
            print("="*70)
        
        self.plot_pwm_comparison(output_path=output_path, save=save)
        
        # Save PWM for each cluster
        if save and output_path:
            for cluster_id in range(self.n_clusters):
                pwm = self.calculate_pwm(cluster_id)
                csv_path = os.path.join(output_path, f'cluster_{cluster_id}_pwm.csv')
                pwm.to_csv(csv_path, index=True)
            if verbose:
                print(f"✓ Saved: PWM CSVs for all clusters")
        
        # 4. Position effects
        position_effects_results = {}
        for motif in ['GT', 'TG', 'GA', 'AG', 'CG', 'GC', 'AT', 'TA']:
            pos_results = self.analyze_position_effects(motif=motif, verbose=verbose)
            self.plot_position_effects(motif=motif, output_path=output_path, save=save)
            position_effects_results[motif] = pos_results
            
            # Save position effects results
            if save and output_path:
                csv_path = os.path.join(output_path, f'position_effects_{motif}.csv')
                pos_results.to_csv(csv_path, index=False)
        
        if verbose and save and output_path:
            print(f"✓ Saved: Position effects CSVs for all motifs")
        
        # 5. Score distributions
        if verbose:
            print("\n" + "="*70)
            print("CREATING SCORE DISTRIBUTION PLOT")
            print("="*70)
        
        self.plot_score_distributions(output_path=output_path, save=save)
        
        # =====================================================================
        # NEW ENHANCED ANALYSES
        # =====================================================================
        
        # 6. Center preferences analysis
        if verbose:
            print("\n" + "="*70)
            print("ANALYZING CENTER PREFERENCES")
            print("="*70)
        
        center_results = self.analyze_center_preferences(
            center_positions=[15, 16, 17],
            kmer_lengths=[1, 2, 3],
            verbose=verbose
        )
        
        # Save center preferences results
        if save and output_path:
            for kmer_len in [1, 2, 3]:
                csv_path = os.path.join(output_path, f'center_preferences_{kmer_len}mer.csv')
                center_results[kmer_len].to_csv(csv_path, index=False)
            if verbose:
                print(f"✓ Saved: Center preferences CSVs (1-mer, 2-mer, 3-mer)")
        
        # 7. Global trinucleotide preferences
        if verbose:
            print("\n" + "="*70)
            print("ANALYZING GLOBAL TRINUCLEOTIDE PREFERENCES")
            print("="*70)
        
        trinuc_results = self.analyze_preferred_trinucleotide_global(verbose=verbose)
        
        # Save global trinucleotide results
        if save and output_path:
            csv_path = os.path.join(output_path, 'global_trinucleotide_preferences.csv')
            trinuc_results.to_csv(csv_path, index=False)
            if verbose:
                print(f"✓ Saved: {csv_path}")
        
        # 8. Center motif analysis (GTC for T7)
        if verbose:
            print("\n" + "="*70)
            print("ANALYZING CENTER MOTIF (GTC)")
            print("="*70)
        
        gtc_results = self.analyze_center_motif(
            motif='GTC',
            center_start=15,  # Checks positions [15:18]
            verbose=verbose
        )
        
        # Save GTC center motif results
        if save and output_path:
            csv_path = os.path.join(output_path, 'center_motif_GTC_analysis.csv')
            gtc_results.to_csv(csv_path, index=False)
            if verbose:
                print(f"✓ Saved: {csv_path}")
        
        # Also analyze other common T7/MTB motifs
        if verbose:
            print("\n" + "="*70)
            print("ANALYZING ADDITIONAL CENTER MOTIFS")
            print("="*70)
        
        for motif in ['GTG', 'GTA', 'GGC', 'CTC', 'TTC']:
            motif_results = self.analyze_center_motif(
                motif=motif,
                center_start=15,
                verbose=False
            )
            if save and output_path:
                csv_path = os.path.join(output_path, f'center_motif_{motif}_analysis.csv')
                motif_results.to_csv(csv_path, index=False)
        
        if verbose and save and output_path:
            print(f"✓ Saved: Center motif analysis CSVs for GTC, GTG, GTA, GGC, CTC, TTC")
        
        # 9. Visualization: Center trinucleotide heatmap
        if verbose:
            print("\n" + "="*70)
            print("CREATING CENTER TRINUCLEOTIDE HEATMAP")
            print("="*70)
        
        self.plot_center_trinucleotide_heatmap(
            center_positions=[15, 16, 17],
            top_n=20,
            output_path=output_path,
            save=save
        )
        
        # 9b. Visualization: Center trinucleotide ENRICHMENT (like global enrichment)
        if verbose:
            print("\n" + "="*70)
            print("CREATING CENTER TRINUCLEOTIDE ENRICHMENT HEATMAP")
            print("="*70)
        
        self.plot_center_trinucleotide_enrichment(
            center_positions=[15, 16, 17],
            top_n=50,
            output_path=output_path,
            save=save
        )
        
        # 10. Visualization: Center motif comparison
        if verbose:
            print("\n" + "="*70)
            print("CREATING CENTER MOTIF COMPARISON")
            print("="*70)
        
        self.plot_center_motif_comparison(
            motifs=['GTC', 'GTG', 'GTA', 'GGC', 'CTC', 'TTC'],
            center_start=15,
            output_path=output_path,
            save=save
        )
        
        # =====================================================================
        # CLUSTER CHARACTERIZATION (NEW!)
        # =====================================================================
        
        # 11. Cluster characteristics analysis
        if verbose:
            print("\n" + "="*70)
            print("ANALYZING CLUSTER CHARACTERISTICS")
            print("="*70)
        
        characteristics = self.analyze_cluster_characteristics(verbose=verbose)
        
        # Save cluster characteristics
        if save and output_path:
            csv_path = os.path.join(output_path, 'cluster_characteristics.csv')
            characteristics.to_csv(csv_path, index=False)
            if verbose:
                print(f"✓ Saved: {csv_path}")
        
        # 12. Consensus sequence comparison visualization
        if verbose:
            print("\n" + "="*70)
            print("CREATING CONSENSUS SEQUENCE COMPARISON (TRINUCLEOTIDE-BASED)")
            print("="*70)
        
        self.plot_consensus_comparison(
            use_trinucleotide=True,  # Use trinucleotide-based consensus
            output_path=output_path, 
            save=save
        )
        
        if verbose:
            print("\n" + "="*70)
            print("✓ ENHANCED CLUSTER ANALYSIS COMPLETE")
            print("="*70)
            print("\nSaved outputs:")
            print("  📊 PLOTS:")
            print("     - K-mer enrichment heatmaps (2-mer, 3-mer, 4-mer)")
            print("     - PWM comparison")
            print("     - Position effects plots (GT, TG, GA, AG, CG, GC, AT, TA)")
            print("     - Score distributions")
            print("     - Center trinucleotide heatmap (frequency)")
            print("     - Center trinucleotide enrichment heatmap (log2 FC)")
            print("     - Center motif comparison heatmap")
            print("     - Consensus sequences comparison (trinucleotide-based)")
            print("  📄 DATA (CSV):")
            print("     - Cluster statistics")
            print("     - Cluster characteristics (both consensus types, GC content, etc.)")
            print("     - K-mer enrichment (per cluster)")
            print("     - PWM matrices (per cluster)")
            print("     - Position effects (per motif)")
            print("     - Center preferences (1-mer, 2-mer, 3-mer)")
            print("     - Global trinucleotide preferences")
            print("     - Center motif analysis (GTC, GTG, GTA, GGC, CTC, TTC)")
            if output_path:
                print(f"\n📁 All results saved to: {output_path}")
        
        return self