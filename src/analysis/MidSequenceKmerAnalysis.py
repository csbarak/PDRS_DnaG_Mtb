import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product

def analyze_mid_sequence_kmers(data, k=3, sequence_column="Sequence", target_column="score", top_n=20, output_path=None):
    """
    Analyzes k-mers in the middle of sequences and their relationship with target scores.
    
    Parameters:
    -----------
    data : pandas.DataFrame
        DataFrame containing sequence and target columns
    k : int, default=3
        Size of k-mer to analyze (default is triplets)
    sequence_column : str, default="Sequence"
        Name of the column containing DNA sequences
    target_column : str, default="score"
        Name of the column containing target values (e.g., scores)
    top_n : int, default=20
        Number of top k-mers to display in plots
    output_path : str, optional
        Path to save the results. If None, plots will be displayed but not saved.
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame with k-mer statistics sorted by average score
    """
    # Ensure all sequences are of the same length
    seq_length = data[sequence_column].iloc[0].__len__()
    
    # Get sequences of the same length
    filtered_data = data[data[sequence_column].apply(len) == seq_length].copy()
    
    if len(filtered_data) < len(data):
        print(f"Warning: {len(data) - len(filtered_data)} sequences were filtered out due to different lengths.")
    
    # Find the middle position to extract k-mers
    mid_pos = 15
    
    # Extract middle k-mers
    filtered_data['mid_kmer'] = filtered_data[sequence_column].apply(
        lambda seq: seq[mid_pos:mid_pos + k]
    )
    
    # Analyze scores for each middle k-mer
    kmer_stats = filtered_data.groupby('mid_kmer')[target_column].agg([
        'count', 'mean', 'std', 'min', 'max'
    ]).reset_index()
    
    # Sort by mean score
    kmer_stats = kmer_stats.sort_values('mean', ascending=False)
    
    # Filter for k-mers that appear at least twice
    kmer_stats = kmer_stats[kmer_stats['count'] >= 2]
    
    # Create visualizations
    # 1. Bar plot of average scores for top N k-mers
    top_kmers = kmer_stats.head(top_n)
    bottom_kmers = kmer_stats.tail(top_n)
    
    plt.figure(figsize=(15, 8))
    sns.barplot(data=top_kmers, x='mid_kmer', y='mean', palette='viridis')
    plt.title(f'Top {top_n} Middle {k}-mers by Average Score')
    plt.xlabel(f'Middle {k}-mer')
    plt.ylabel('Average Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(f'{output_path}/top_middle_kmers_scores.png')
    plt.show()
    
    # 2. Bar plot of bottom N k-mers
    plt.figure(figsize=(15, 8))
    sns.barplot(data=bottom_kmers, x='mid_kmer', y='mean', palette='viridis')
    plt.title(f'Bottom {top_n} Middle {k}-mers by Average Score')
    plt.xlabel(f'Middle {k}-mer')
    plt.ylabel('Average Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(f'{output_path}/bottom_middle_kmers_scores.png')
    plt.show()
    
    # 3. Heatmap of top k-mers and their statistics
    plt.figure(figsize=(12, 8))
    heatmap_data = top_kmers.set_index('mid_kmer')[['mean', 'std', 'count']]
    sns.heatmap(heatmap_data, annot=True, cmap='viridis', fmt='.3f')
    plt.title(f'Statistics for Top {top_n} Middle {k}-mers')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(f'{output_path}/middle_kmers_heatmap.png')
    plt.show()
    
    # 4. Count distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data=kmer_stats, x='count', bins=20, kde=True)
    plt.title(f'Distribution of Middle {k}-mer Counts')
    plt.xlabel('Count')
    plt.ylabel('Frequency')
    
    if output_path:
        plt.savefig(f'{output_path}/middle_kmers_count_distribution.png')
    plt.show()
    
    # 5. Boxplot of scores by top and bottom k-mers
    top_bottom_data = pd.concat([
        filtered_data[filtered_data['mid_kmer'].isin(top_kmers['mid_kmer'])],
        filtered_data[filtered_data['mid_kmer'].isin(bottom_kmers['mid_kmer'])]
    ])
    
    plt.figure(figsize=(20, 10))
    sns.boxplot(data=top_bottom_data, x='mid_kmer', y=target_column, palette='viridis')
    plt.title(f'Score Distribution by Top and Bottom Middle {k}-mers')
    plt.xlabel(f'Middle {k}-mer')
    plt.ylabel('Score')
    plt.xticks(rotation=90)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(f'{output_path}/middle_kmers_boxplot.png')
    plt.show()
    
    # Save the complete stats to CSV
    if output_path:
        kmer_stats.to_csv(f'{output_path}/middle_kmers_statistics.csv', index=False)
    
    return kmer_stats
