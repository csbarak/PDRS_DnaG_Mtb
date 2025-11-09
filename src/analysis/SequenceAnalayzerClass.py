import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class SequenceAnalyzer:
    """Class for analyzing DNA sequence properties and patterns."""
    
    def __init__(self, figsize=(10, 6)):
        """Initialize the sequence analyzer."""
        self.figsize = figsize
    
    def count_nucleotides(self, sequences):
        """
        Count nucleotide frequencies in sequences.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            DNA sequences to analyze
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with nucleotide counts
        """
        # Initialize counts dictionary
        counts = {'A': [], 'C': [], 'G': [], 'T': []}
        
        # Count nucleotides in each sequence
        for seq in sequences:
            for nuc in counts.keys():
                counts[nuc].append(seq.count(nuc))
        
        # Convert to DataFrame
        counts_df = pd.DataFrame(counts)
        
        # Add total and GC content
        counts_df['Total'] = counts_df.sum(axis=1)
        counts_df['GC_Content'] = (counts_df['G'] + counts_df['C']) / counts_df['Total']
        
        return counts_df
    
    def calculate_nucleotide_ratios(self, sequences):
        """
        Calculate nucleotide ratios for sequences.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            DNA sequences to analyze
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with nucleotide ratios
        """
        # Count nucleotides
        counts = self.count_nucleotides(sequences)
        
        # Calculate ratios
        ratios = pd.DataFrame()
        
        # C/G ratio
        ratios['C_to_G_Ratio'] = counts['C'] / counts['G'].replace(0, 1)  # Avoid division by zero
        
        # T/A ratio
        ratios['T_to_A_Ratio'] = counts['T'] / counts['A'].replace(0, 1)  # Avoid division by zero
        
        # Purine/Pyrimidine ratio
        ratios['Purine_to_Pyrimidine_Ratio'] = (counts['A'] + counts['G']) / (counts['C'] + counts['T'])
        
        # GC content
        ratios['GC_Content'] = counts['GC_Content']
        
        return ratios
    
    def analyze_position_effects(self, sequences, scores):
        """
        Analyze the impact of nucleotides at each position on scores.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            DNA sequences to analyze
        scores : list or pandas.Series
            Scores associated with each sequence
            
        Returns:
        --------
        pandas.DataFrame
            Position effect analysis results
        """
        if len(sequences) != len(scores):
            raise ValueError("Sequences and scores must have the same length")
        
        # Convert series to lists if needed
        if isinstance(sequences, pd.Series):
            sequences = sequences.tolist()
        if isinstance(scores, pd.Series):
            scores = scores.tolist()
        
        # Get sequence length (assuming all sequences have the same length)
        seq_length = len(sequences[0])
        
        # Create DataFrame
        results = []
        
        # For each position
        for pos in range(seq_length):
            for nuc in ['A', 'C', 'G', 'T']:
                # Find sequences with this nucleotide at this position
                mask = [seq[pos] == nuc for seq in sequences]
                
                # Calculate statistics if any sequences match
                if any(mask):
                    matching_scores = [score for score, m in zip(scores, mask) if m]
                    
                    results.append({
                        'Position': pos,
                        'Nucleotide': nuc,
                        'Count': sum(mask),
                        'Mean_Score': np.mean(matching_scores),
                        'Median_Score': np.median(matching_scores),
                        'Std_Score': np.std(matching_scores)
                    })
        
        return pd.DataFrame(results)
    
    def plot_position_effects(self, position_analysis):
        """
        Plot position effects analysis.
        
        Parameters:
        -----------
        position_analysis : pandas.DataFrame
            Results from analyze_position_effects method
            
        Returns:
        --------
        None
        """
        plt.figure(figsize=(14, 8))
        
        # Create position-nucleotide grid for heatmap
        pivot_data = position_analysis.pivot(
            index='Position', columns='Nucleotide', values='Mean_Score'
        )
        
        # Plot heatmap
        sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='viridis')
        plt.title('Effect of Nucleotide at Each Position on Mean Score')
        plt.ylabel('Position')
        plt.xlabel('Nucleotide')
        plt.show()
    
    def find_enriched_motifs(self, high_score_seqs, all_seqs, k=3, top_n=10):
        """
        Find motifs enriched in high-scoring sequences compared to all sequences.
        
        Parameters:
        -----------
        high_score_seqs : list or pandas.Series
            Sequences with high scores
        all_seqs : list or pandas.Series
            All sequences
        k : int, default=3
            Length of motifs to analyze
        top_n : int, default=10
            Number of top enriched motifs to return
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with enriched motifs analysis
        """
        # Convert series to lists if needed
        if isinstance(high_score_seqs, pd.Series):
            high_score_seqs = high_score_seqs.tolist()
        if isinstance(all_seqs, pd.Series):
            all_seqs = all_seqs.tolist()
        
        # Count motifs in each set
        high_score_counts = {}
        all_counts = {}
        
        # For each sequence, count k-mers
        for seq in high_score_seqs:
            for i in range(len(seq) - k + 1):
                motif = seq[i:i+k]
                high_score_counts[motif] = high_score_counts.get(motif, 0) + 1
        
        for seq in all_seqs:
            for i in range(len(seq) - k + 1):
                motif = seq[i:i+k]
                all_counts[motif] = all_counts.get(motif, 0) + 1
        
        # Calculate enrichment ratios
        results = []
        for motif, high_count in high_score_counts.items():
            all_count = all_counts.get(motif, 0)
            
            # Calculate frequency in each set
            high_freq = high_count / len(high_score_seqs)
            all_freq = all_count / len(all_seqs)
            
            # Calculate enrichment
            enrichment = high_freq / all_freq if all_freq > 0 else float('inf')
            
            results.append({
                'Motif': motif,
                'High_Score_Count': high_count,
                'All_Count': all_count,
                'High_Score_Freq': high_freq,
                'All_Freq': all_freq,
                'Enrichment': enrichment
            })
        
        # Convert to DataFrame and sort by enrichment
        results_df = pd.DataFrame(results).sort_values(
            by='Enrichment', ascending=False
        ).head(top_n)
        
        return results_df
    
    def analyze_sequence_transformations(self, model, X, sequences, nucleotide_swaps):
        """
        Analyze the effect of sequence transformations on predicted scores.
        
        Parameters:
        -----------
        model : trained model
            Model to use for predictions
        X : pandas.DataFrame
            Original feature set used for predictions
        sequences : list or pandas.Series
            Original sequences
        nucleotide_swaps : dict
            Dictionary of nucleotide swaps to test, e.g., {'A': 'T', 'T': 'A'}
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with transformation analysis results
        """
        # Function to apply nucleotide swaps
        def apply_swaps(seq, swap_dict):
            return ''.join(swap_dict.get(nuc, nuc) for nuc in seq)
        
        # Convert sequences to list if needed
        if isinstance(sequences, pd.Series):
            sequences = sequences.tolist()
            
        # Make predictions on original data
        original_preds = model.predict(X)
        
        # Apply transformations and analyze
        results = []
        
        for swap_name, swap_dict in nucleotide_swaps.items():
            # Apply swaps to sequences
            transformed_seqs = [apply_swaps(seq, swap_dict) for seq in sequences]
            
            # TODO: Convert sequences to features (this would depend on your feature engineering)
            # We'll need to adapt this to your actual feature engineering pipeline
            
            # Make predictions on transformed data
            # transformed_preds = model.predict(transformed_X)
            
            # Analyze differences
            # diff = transformed_preds - original_preds
            
            # Record results
            # results.append({
            #     'Swap': swap_name,
            #     'Mean_Diff': np.mean(diff),
            #     'Median_Diff': np.median(diff),
            #     'Std_Diff': np.std(diff),
            #     'Max_Increase': np.max(diff),
            #     'Max_Decrease': np.min(diff)
            # })
        
        return pd.DataFrame(results)