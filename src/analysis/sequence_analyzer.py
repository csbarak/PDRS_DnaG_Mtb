import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from itertools import product
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class SequenceAnalyzer:
    """
    Analyzer for DNA primase binding sequences.
    
    Analyzes a dataset of DNA sequences to identify:
    1. Best center trinucleotides (positions 15:18)
    2. Best background patterns (left 15bp + right 12bp)
    3. Position-specific trinucleotide preferences
    
    Attributes:
        df (pd.DataFrame): Input dataframe with 'sequence' and 'score' columns
        seq_length (int): Expected sequence length (default: 30)
        center_start (int): Start position of center region (default: 15)
        center_end (int): End position of center region (default: 18, exclusive)
        results (dict): Dictionary storing all analysis results
    """
    
    def __init__(self, 
                 df: pd.DataFrame,
                 seq_length: int = 30,
                 center_start: int = 15,
                 center_end: int = 18):
        """
        Initialize the analyzer with a dataframe.
        
        Parameters:
            df: DataFrame with columns 'sequence' and 'score'
            seq_length: Expected sequence length
            center_start: Start position of center region (inclusive)
            center_end: End position of center region (exclusive)
        """
        # Validate input
        if 'Sequence' not in df.columns or 'score' not in df.columns:
            raise ValueError("DataFrame must contain 'Sequence' and 'score' columns")
        
        self.df = df.copy()
        self.seq_length = seq_length
        self.center_start = center_start
        self.center_end = center_end
        self.center_length = center_end - center_start
        
        # Validate sequence lengths
        invalid_lengths = self.df[self.df['Sequence'].str.len() != seq_length]
        if len(invalid_lengths) > 0:
            print(f"Warning: Found {len(invalid_lengths)} sequences with length != {seq_length}")
            self.df = self.df[self.df['Sequence'].str.len() == seq_length]
        
        # Storage for results
        self.results = {}
        
        print(f"SequenceAnalyzer initialized:")
        print(f"  Total sequences: {len(self.df):,}")
        print(f"  Sequence length: {self.seq_length}")
        print(f"  Center region: {self.center_start}:{self.center_end}")
        print(f"  Score range: {self.df['score'].min():.4f} - {self.df['score'].max():.4f}")
    
    def analyze_centers(self, min_sequences: int = 1) -> pd.DataFrame:
        """
        Analyze all possible center trinucleotides.
        
        For each possible trinucleotide at the center position:
        - Find all sequences with that center
        - Calculate mean, std, max scores
        - Identify best background for that center
        
        Parameters:
            min_sequences: Minimum number of sequences required for a center to be included
            
        Returns:
            DataFrame with center analysis results, sorted by mean_score
        """
        print("\n" + "="*80)
        print("ANALYZING CENTERS")
        print("="*80)
        
        results = []
        
        # Generate all 64 possible trinucleotides
        all_trinucs = [''.join(t) for t in product('ACGT', repeat=3)]
        
        for trinuc in all_trinucs:
            # Find all sequences with this center
            mask = self.df['Sequence'].str[self.center_start:self.center_end] == trinuc
            seqs_with_center = self.df[mask]
            
            if len(seqs_with_center) < min_sequences:
                results.append({
                    'center': trinuc,
                    'n_sequences': len(seqs_with_center),
                    'mean_score': np.nan,
                    'std_score': np.nan,
                    'max_score': np.nan,
                    'min_score': np.nan,
                    'best_sequence': None,
                    'best_background': None
                })
                continue
            
            # Calculate statistics
            mean_score = seqs_with_center['score'].mean()
            std_score = seqs_with_center['score'].std()
            max_score = seqs_with_center['score'].max()
            min_score = seqs_with_center['score'].min()
            
            # Find best sequence with this center
            best_idx = seqs_with_center['score'].idxmax()
            best_seq = seqs_with_center.loc[best_idx, 'Sequence']
            best_bg = best_seq[:self.center_start] + '___' + best_seq[self.center_end:]
            
            results.append({
                'center': trinuc,
                'n_sequences': len(seqs_with_center),
                'mean_score': mean_score,
                'std_score': std_score,
                'max_score': max_score,
                'min_score': min_score,
                'best_sequence': best_seq,
                'best_background': best_bg
            })
        
        results_df = pd.DataFrame(results)
        
        # Sort by mean_score (descending)
        results_df = results_df.sort_values('mean_score', ascending=False)
        
        # Store results
        self.results['centers'] = results_df
        
        print(f"\nAnalyzed {len(all_trinucs)} possible trinucleotides")
        print(f"Found data for {results_df['n_sequences'].gt(0).sum()} centers")
        
        return results_df
    
    def analyze_backgrounds(self, min_sequences: int = 1) -> pd.DataFrame:
        """
        Analyze all unique background patterns.
        
        For each unique background (left + right, excluding center):
        - Find all sequences with that background
        - Determine which center gives the highest score
        - Calculate statistics
        
        Parameters:
            min_sequences: Minimum number of sequences required for a background
            
        Returns:
            DataFrame with background analysis results, sorted by best_score
        """
        print("\n" + "="*80)
        print("ANALYZING BACKGROUNDS")
        print("="*80)
        
        # Extract background components
        self.df['left_bg'] = self.df['Sequence'].str[:self.center_start]
        self.df['right_bg'] = self.df['Sequence'].str[self.center_end:]
        self.df['background'] = self.df['left_bg'] + '___' + self.df['right_bg']
        self.df['center'] = self.df['Sequence'].str[self.center_start:self.center_end]
        
        # Find unique backgrounds
        unique_backgrounds = self.df['background'].unique()
        print(f"\nFound {len(unique_backgrounds):,} unique backgrounds")
        
        results = []
        
        for bg in unique_backgrounds:
            # Find all sequences with this background
            seqs_with_bg = self.df[self.df['background'] == bg]
            
            if len(seqs_with_bg) < min_sequences:
                continue
            
            # Find best center for this background
            best_idx = seqs_with_bg['score'].idxmax()
            best_center = seqs_with_bg.loc[best_idx, 'center']
            best_score = seqs_with_bg.loc[best_idx, 'score']
            best_seq = seqs_with_bg.loc[best_idx, 'Sequence']
            
            # Calculate statistics
            mean_score = seqs_with_bg['score'].mean()
            std_score = seqs_with_bg['score'].std()
            n_different_centers = seqs_with_bg['center'].nunique()
            
            results.append({
                'background': bg,
                'left_bg': bg[:self.center_start],
                'right_bg': bg[self.center_start+3:],
                'n_sequences': len(seqs_with_bg),
                'n_different_centers': n_different_centers,
                'mean_score': mean_score,
                'std_score': std_score,
                'best_center': best_center,
                'best_score': best_score,
                'best_sequence': best_seq
            })
        
        results_df = pd.DataFrame(results)
        
        # Sort by best_score (descending)
        results_df = results_df.sort_values('best_score', ascending=False)
        
        # Store results
        self.results['backgrounds'] = results_df
        
        print(f"Analyzed {len(results_df):,} backgrounds with >= {min_sequences} sequences")
        
        return results_df
    
    def analyze_position_specific(self) -> Dict[int, pd.DataFrame]:
        """
        Analyze trinucleotide preferences at each position.
        
        For each position where a trinucleotide can start (0 to seq_length-3):
        - Calculate mean score for each trinucleotide at that position
        - Find the best performing trinucleotides
        
        Returns:
            Dictionary mapping position -> DataFrame of trinucleotide scores
        """
        print("\n" + "="*80)
        print("ANALYZING POSITION-SPECIFIC TRINUCLEOTIDES")
        print("="*80)
        
        results_by_position = {}
        
        for pos in range(self.seq_length - 2):  # 0 to 27 for 30bp sequences
            # Extract trinucleotide at this position
            col_name = f'trinuc_at_{pos}'
            self.df[col_name] = self.df['Sequence'].str[pos:pos+3]
            
            # Calculate statistics for each trinucleotide
            trinuc_stats = self.df.groupby(col_name)['score'].agg([
                'mean', 'std', 'count', 'max', 'min'
            ]).reset_index()
            
            trinuc_stats.columns = ['trinucleotide', 'mean_score', 'std_score', 
                                   'count', 'max_score', 'min_score']
            
            # Sort by mean_score
            trinuc_stats = trinuc_stats.sort_values('mean_score', ascending=False)
            
            results_by_position[pos] = trinuc_stats
        
        # Store results
        self.results['position_specific'] = results_by_position
        
        print(f"\nAnalyzed {self.seq_length - 2} positions")
        
        return results_by_position
    
    def run_all_analyses(self, min_sequences: int = 1) -> Dict:
        """
        Run all three analysis approaches.
        
        Parameters:
            min_sequences: Minimum sequences required for inclusion
            
        Returns:
            Dictionary with all results
        """
        self.analyze_centers(min_sequences=min_sequences)
        self.analyze_backgrounds(min_sequences=min_sequences)
        self.analyze_position_specific()
        
        return self.results
    
    def get_top_centers(self, n: int = 8) -> pd.DataFrame:
        """Get top N centers by mean score."""
        if 'centers' not in self.results:
            raise ValueError("Must run analyze_centers() first")
        return self.results['centers'].head(n)

    def get_worst_centers(self, n: int = 4) -> pd.DataFrame:
        """Get worst N centers by mean score (excluding those with no data)."""
        if 'centers' not in self.results:
            raise ValueError("Must run analyze_centers() first")
        # Only get centers that actually have sequences
        valid_centers = self.results['centers'][self.results['centers']['n_sequences'] > 0]
        return valid_centers.tail(n)
    
    def get_top_backgrounds(self, n: int = 8) -> pd.DataFrame:
        """Get top N backgrounds by best score."""
        if 'backgrounds' not in self.results:
            raise ValueError("Must run analyze_backgrounds() first")
        return self.results['backgrounds'].head(n)
    
    def get_worst_backgrounds(self, n: int = 4) -> pd.DataFrame:
        """Get worst N backgrounds by best score."""
        if 'backgrounds' not in self.results:
            raise ValueError("Must run analyze_backgrounds() first")
        return self.results['backgrounds'].tail(n)
    
    def print_summary(self, n_top: int = 8, n_worst: int = 4):
        """
        Print a comprehensive summary of all analyses.
        
        Parameters:
            n_top: Number of top results to show
            n_worst: Number of worst results to show
        """
        if not self.results:
            print("No results available. Run run_all_analyses() first.")
            return
        
        print("\n" + "="*80)
        print("ANALYSIS SUMMARY")
        print("="*80)
        
        # Dataset info
        print(f"\nDataset: {len(self.df):,} sequences")
        print(f"Score range: {self.df['score'].min():.4f} - {self.df['score'].max():.4f}")
        print(f"Mean score: {self.df['score'].mean():.4f} ± {self.df['score'].std():.4f}")
        
        # Centers
        if 'centers' in self.results:
            print("\n" + "-"*80)
            print(f"TOP {n_top} CENTERS (by mean score):")
            print("-"*80)
            for i, row in self.get_top_centers(n_top).iterrows():
                print(f"{row['center']}: mean={row['mean_score']:.4f}, "
                      f"max={row['max_score']:.4f}, n={row['n_sequences']}")
            
            print("\n" + "-"*80)
            print(f"WORST {n_worst} CENTERS (by mean score):")
            print("-"*80)
            for i, row in self.get_worst_centers(n_worst).iterrows():
                print(f"{row['center']}: mean={row['mean_score']:.4f}, "
                      f"max={row['max_score']:.4f}, n={row['n_sequences']}")
        
        # Backgrounds
        if 'backgrounds' in self.results:
            print("\n" + "-"*80)
            print(f"TOP {n_top} BACKGROUNDS (by best score):")
            print("-"*80)
            for i, row in self.get_top_backgrounds(n_top).iterrows():
                print(f"Center: {row['best_center']}, Score: {row['best_score']:.4f}")
                print(f"  Sequence: {row['best_sequence']}")
            
            print("\n" + "-"*80)
            print(f"WORST {n_worst} BACKGROUNDS (by best score):")
            print("-"*80)
            for i, row in self.get_worst_backgrounds(n_worst).iterrows():
                print(f"Center: {row['best_center']}, Score: {row['best_score']:.4f}")
                print(f"  Sequence: {row['best_sequence']}")
        
        # Position-specific
        if 'position_specific' in self.results:
            print("\n" + "-"*80)
            print("BEST TRINUCLEOTIDE AT EACH POSITION:")
            print("-"*80)
            print(f"{'Position':<10} {'Trinuc':<8} {'Mean Score':<12} {'Count':<8}")
            print("-"*80)
            for pos in range(self.seq_length - 2):
                best = self.results['position_specific'][pos].iloc[0]
                marker = " ← CENTER" if pos in range(self.center_start, self.center_end-2) else ""
                print(f"{pos:2d} ({pos}-{pos+2})  {best['trinucleotide']:<8} "
                      f"{best['mean_score']:<12.4f} {best['count']:<8.0f}{marker}")
    
    def save_results(self, prefix: str = "analysis"):
        """
        Save all results to CSV files.
        
        Parameters:
            prefix: Prefix for output filenames
        """
        if not self.results:
            print("No results to save. Run run_all_analyses() first.")
            return
        
        files_saved = []
        
        # Save centers
        if 'centers' in self.results:
            filename = f"{prefix}_centers.csv"
            self.results['centers'].to_csv(filename, index=False)
            files_saved.append(filename)
        
        # Save backgrounds
        if 'backgrounds' in self.results:
            filename = f"{prefix}_backgrounds.csv"
            self.results['backgrounds'].to_csv(filename, index=False)
            files_saved.append(filename)
        
        # Save position-specific
        if 'position_specific' in self.results:
            filename = f"{prefix}_position_specific.txt"
            with open(filename, 'w') as f:
                for pos in range(self.seq_length - 2):
                    f.write(f"\n{'='*80}\n")
                    f.write(f"Position {pos} ({pos}-{pos+2})\n")
                    f.write(f"{'='*80}\n")
                    top_10 = self.results['position_specific'][pos].head(10)
                    f.write(top_10.to_string(index=False))
                    f.write("\n")
            files_saved.append(filename)
        
        print(f"\nSaved {len(files_saved)} files:")
        for f in files_saved:
            print(f"  - {f}")
        
        return files_saved
    
    def visualize(self, figsize: Tuple[int, int] = (18, 14), 
                 save_path: Optional[str] = None):
        """
        Create comprehensive visualization of all results.
        
        Parameters:
            figsize: Figure size (width, height)
            save_path: Path to save figure (optional)
            
        Returns:
            matplotlib Figure object
        """
        if not self.results:
            print("No results to visualize. Run run_all_analyses() first.")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('DNA Sequence Analysis Results', fontsize=16, y=0.995)
        
        # Plot 1: Top centers by mean score
        if 'centers' in self.results:
            ax = axes[0, 0]
            top_20 = self.results['centers'][self.results['centers']['n_sequences'] > 0].head(20)
            ax.barh(range(len(top_20)), top_20['mean_score'], color='steelblue')
            ax.set_yticks(range(len(top_20)))
            ax.set_yticklabels(top_20['center'])
            ax.set_xlabel('Mean Score')
            ax.set_title('Top 20 Center Trinucleotides')
            ax.invert_yaxis()
            ax.axvline(self.df['score'].mean(), color='red', 
                      linestyle='--', alpha=0.5, label='Overall mean')
            ax.legend()
        
        # Plot 2: Score distribution for top centers
        if 'centers' in self.results:
            ax = axes[0, 1]
            top_10_centers = self.results['centers'][
                self.results['centers']['n_sequences'] > 10
            ].head(10)['center'].values
            
            data_for_plot = []
            labels = []
            for center in top_10_centers:
                scores = self.df[
                    self.df['Sequence'].str[self.center_start:self.center_end] == center
                ]['score'].values
                if len(scores) > 0:
                    data_for_plot.append(scores)
                    labels.append(center)
            
            if data_for_plot:
                parts = ax.violinplot(data_for_plot, vert=False, 
                                     showmeans=True, showmedians=True)
                ax.set_yticks(range(1, len(labels) + 1))
                ax.set_yticklabels(labels)
                ax.set_xlabel('Score Distribution')
                ax.set_title('Score Distribution for Top 10 Centers')
        
        # Plot 3: Position-specific heatmap
        if 'position_specific' in self.results:
            ax = axes[1, 0]
            
            # Get top trinucleotides across all positions
            all_trinuc_counts = Counter()
            for pos in range(self.seq_length - 2):
                top_trinucs = self.results['position_specific'][pos]['trinucleotide'].head(5)
                all_trinuc_counts.update(top_trinucs)
            
            top_trinucs = [t[0] for t in all_trinuc_counts.most_common(15)]
            
            # Create matrix
            matrix = np.zeros((len(top_trinucs), self.seq_length - 2))
            for pos in range(self.seq_length - 2):
                pos_data = self.results['position_specific'][pos].set_index('trinucleotide')['mean_score']
                for i, trinuc in enumerate(top_trinucs):
                    if trinuc in pos_data.index:
                        matrix[i, pos] = pos_data[trinuc]
            
            im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd')
            ax.set_yticks(range(len(top_trinucs)))
            ax.set_yticklabels(top_trinucs)
            ax.set_xlabel('Position')
            ax.set_ylabel('Trinucleotide')
            ax.set_title('Mean Score by Trinucleotide and Position')
            plt.colorbar(im, ax=ax, label='Mean Score')
            
            # Mark center region
            ax.axvline(self.center_start, color='blue', linestyle='--', alpha=0.7, linewidth=2)
            ax.axvline(self.center_end-3, color='blue', linestyle='--', alpha=0.7, linewidth=2)
            ax.text(self.center_start + (self.center_end - self.center_start - 3) / 2, 
                   -1, 'CENTER', ha='center', fontweight='bold', color='blue')
        
        # Plot 4: Summary text
        ax = axes[1, 1]
        ax.axis('off')
        
        summary_lines = [
            "SUMMARY STATISTICS",
            "="*50,
            f"Total sequences: {len(self.df):,}",
            f"Score range: {self.df['score'].min():.4f} - {self.df['score'].max():.4f}",
            f"Mean score: {self.df['score'].mean():.4f}",
            "",
            "="*50,
            "BEST FINDINGS",
            "="*50,
        ]
        
        if 'centers' in self.results:
            best_center = self.results['centers'].iloc[0]
            summary_lines.extend([
                "",
                "Best Center:",
                f"  {best_center['center']} (mean: {best_center['mean_score']:.4f})",
            ])
        
        if 'backgrounds' in self.results:
            best_bg = self.results['backgrounds'].iloc[0]
            summary_lines.extend([
                "",
                "Best Overall Sequence:",
                f"  {best_bg['best_sequence']}",
                f"  Score: {best_bg['best_score']:.4f}",
            ])
        
        if 'position_specific' in self.results:
            summary_lines.extend([
                "",
                "="*50,
                f"CENTER POSITION ({self.center_start}-{self.center_end-1})",
                "="*50,
            ])
            for pos in range(self.center_start, min(self.center_end-2, self.center_start+2)):
                best_at_pos = self.results['position_specific'][pos].iloc[0]
                summary_lines.append(
                    f"Best at pos {pos}: {best_at_pos['trinucleotide']} "
                    f"({best_at_pos['mean_score']:.4f})"
                )
        
        summary_text = '\n'.join(summary_lines)
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, 
                fontsize=10, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nSaved visualization: {save_path}")
        
        return fig