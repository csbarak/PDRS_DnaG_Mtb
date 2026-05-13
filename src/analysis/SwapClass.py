import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'preprocessing'))
from AddingFeaturesClass import addingFeaturesToData

class NucleotideSwapAnalyzer:
    """Class for analyzing the effect of nucleotide swaps on sequence scores."""
    
    def __init__(self, model=None, encoder=None):
        """
        Initialize the nucleotide swap analyzer.
        
        Parameters:
        -----------
        model : trained model, optional
            Model to use for predicting scores (e.g., XGBoost model)
        encoder : function or object, optional
            Function or method to encode sequences for the model
        """
        self.model = model
        self.encoder = encoder
        self.swap_results = {}
        self.feature_adder = addingFeaturesToData()
    
    def define_individual_swaps(self):
        """Define individual nucleotide swap rules."""
        swap_rules = {
            'AT': {'A': 'T'},  # A → T
            'TA': {'T': 'A'},  # T → A
            'CG': {'C': 'G'},  # C → G
            'GC': {'G': 'C'},  # G → C
            'AG': {'A': 'G'},  # A → G
            'GA': {'G': 'A'},  # G → A
            'CT': {'C': 'T'},  # C → T
            'TC': {'T': 'C'}   # T → C
        }
        return swap_rules
    
    def define_group_swaps(self):
        """Define nucleotide group swap rules."""
        group_swap_rules = {
            "GA": {"keep": ["G", "A"], "replace": {"C": "G", "T": "A"}},
            "GT": {"keep": ["G", "T"], "replace": {"C": "G", "A": "T"}},
            "CA": {"keep": ["C", "A"], "replace": {"G": "C", "T": "A"}},
            "CT": {"keep": ["C", "T"], "replace": {"G": "C", "A": "T"}}
        }
        return group_swap_rules
    
    def define_pair_swaps(self):
        """Define nucleotide pair swap rules."""
        pair_swap_rules = {
            "AT->GC": {"A": "G", "T": "C"},
            "GC->AT": {"G": "A", "C": "T"},
            "AC->TG": {"A": "T", "C": "G"},
            "AG->TC": {"A": "T", "G": "C"}
        }
        return pair_swap_rules
    
    def define_triplet_swaps(self):
        """Define nucleotide triplet preservation rules."""
        triplet_swap_rules = {
            "A/T/C": {"keep": ["A", "T", "C"], "replace": {"G": "C"}},
            "A/T/G": {"keep": ["A", "T", "G"], "replace": {"C": "G"}},
            "G/C/T": {"keep": ["G", "C", "T"], "replace": {"A": "T"}},
            "G/C/A": {"keep": ["G", "C", "A"], "replace": {"T": "A"}}
        }
        return triplet_swap_rules
    
    def apply_individual_swap(self, sequences, swap_type):
        """
        Apply individual nucleotide swap to sequences.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            Original sequences to modify
        swap_type : str
            Swap type (e.g., 'AT' for A → T)
            
        Returns:
        --------
        list
            Modified sequences
        """
        # Get swap rules
        swap_rules = self.define_individual_swaps()
        
        if swap_type not in swap_rules:
            raise ValueError(f"Invalid swap type: {swap_type}")
        
        # Apply swaps
        return [self._modify_sequence(seq, swap_rules[swap_type]) for seq in sequences]
    
    def apply_group_swap(self, sequences, group_type):
        """
        Apply group-based nucleotide swap to sequences.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            Original sequences to modify
        group_type : str
            Group type (e.g., 'GA' for preserving G & A, replacing others)
            
        Returns:
        --------
        list
            Modified sequences
        """
        # Get group rules
        group_rules = self.define_group_swaps()
        
        if group_type not in group_rules:
            raise ValueError(f"Invalid group type: {group_type}")
        
        # Apply group rules
        rules = group_rules[group_type]
        return [self._modify_group_sequence(seq, rules["keep"], rules["replace"]) 
                for seq in sequences]
    
    def apply_pair_swap(self, sequences, pair_type):
        """
        Apply nucleotide pair swap to sequences.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            Original sequences to modify
        pair_type : str
            Pair swap type (e.g., 'AT->GC')
            
        Returns:
        --------
        list
            Modified sequences
        """
        # Get pair rules
        pair_rules = self.define_pair_swaps()
        
        if pair_type not in pair_rules:
            raise ValueError(f"Invalid pair swap type: {pair_type}")
        
        # Apply swaps
        return [self._modify_sequence(seq, pair_rules[pair_type]) for seq in sequences]
    
    def apply_triplet_swap(self, sequences, triplet_type):
        """
        Apply triplet preservation rules to sequences.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            Original sequences to modify
        triplet_type : str
            Triplet type (e.g., 'A/T/C' for preserving A,T,C)
            
        Returns:
        --------
        list
            Modified sequences
        """
        # Get triplet rules
        triplet_rules = self.define_triplet_swaps()
        
        if triplet_type not in triplet_rules:
            raise ValueError(f"Invalid triplet type: {triplet_type}")
        
        # Apply triplet rules
        rules = triplet_rules[triplet_type]
        return [self._modify_group_sequence(seq, rules["keep"], rules["replace"]) 
                for seq in sequences]
    
    def _modify_sequence(self, sequence, swap_rules):
        """Helper function to modify sequence with swap rules."""
        return ''.join([swap_rules.get(nuc, nuc) for nuc in sequence])
    
    def _modify_group_sequence(self, sequence, keep_nucleotides, replace_nucleotides):
        """Helper function for group-based sequence modification."""
        return ''.join([nuc if nuc in keep_nucleotides else replace_nucleotides.get(nuc, nuc) 
                      for nuc in sequence])
    
    def analyze_individual_swaps(self, df, seq_column, score_column):
        """
        Analyze the effect of individual nucleotide swaps on sequences.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing sequences and optionally scores
        seq_column : str, default='Sequence'
            Name of the sequence column
        score_column : str, optional
            Name of the actual score column for comparison
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with swap analysis results
        """
        if self.model is None:
            raise ValueError("Model is required for swap analysis")
        
        sequences = seq_column.tolist()
        score = score_column.tolist()
        swap_rules = self.define_individual_swaps()
        
        # Create copy of the DataFrame to store results
        df_copy = df.copy()
        
        # Apply each swap type and predict scores
        for swap_type, _ in swap_rules.items():
            # Apply swap
            modified_seqs = self.apply_individual_swap(sequences, swap_type)
            df_copy[f'Sequence_{swap_type}'] = modified_seqs
            
            # Encode for model
            if self.encoder:
                modified_encoded = self.encoder(modified_seqs)
            else:
                # Combine both one-hot encoding and k-mer features
                # 1. One-hot encoding
                modified_sequences_df_onehot = pd.DataFrame([list(seq) for seq in modified_seqs])
                onehot_encoded = pd.get_dummies(modified_sequences_df_onehot).astype(int)
                
                # 2. K-mer features
                modified_sequences_df_kmer = pd.DataFrame({'Sequence': modified_seqs})
                kmer_encoded = self.feature_adder.generate_motif_combinations(modified_sequences_df_kmer)
                # Remove the original 'Sequence' column to keep only feature columns
                kmer_encoded = kmer_encoded.drop('Sequence', axis=1)
                
                # 3. Combine both feature sets
                modified_encoded = pd.concat([onehot_encoded, kmer_encoded], axis=1)

            # Predict scores
            modified_encoded = modified_encoded.reindex(columns=df.columns, fill_value=0)
            if isinstance(self.model, xgb.Booster):
                dmatrix = xgb.DMatrix(modified_encoded)
                df_copy[f'Score_{swap_type}'] = self.model.predict(dmatrix)
            else:
                df_copy[f'Score_{swap_type}'] = self.model.predict(modified_encoded)
        
        # Calculate differences if actual scores are provided
        if score:
            for swap_type in swap_rules.keys():
                df_copy[f'Diff_{swap_type}'] = score  - df_copy[f'Score_{swap_type}']
        
        self.swap_results['individual'] = df_copy
        return df_copy
    
    def analyze_group_swaps(self, df, seq_column, score_column):
        """
        Analyze the effect of nucleotide group swaps on sequences.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing sequences and optionally scores
        seq_column : str, default='Sequence'
            Name of the sequence column
        score_column : str, optional
            Name of the actual score column for comparison
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with group swap analysis results
        """
        if self.model is None:
            raise ValueError("Model is required for swap analysis")
            
        sequences = seq_column.tolist()
        score = score_column.tolist()
        group_rules = self.define_group_swaps()
        
        # Create copy of the DataFrame to store results
        df_copy = df.copy()
        
        # Apply each group swap and predict scores
        for group_type, _ in group_rules.items():
            # Apply swap
            modified_seqs = self.apply_group_swap(sequences, group_type)
            df_copy[f'Sequence_{group_type}'] = modified_seqs
            
            # Encode for model
            if self.encoder:
                modified_encoded = self.encoder(modified_seqs)
            else:
                # Combine both one-hot encoding and k-mer features
                # 1. One-hot encoding
                modified_sequences_df_onehot = pd.DataFrame([list(seq) for seq in modified_seqs])
                onehot_encoded = pd.get_dummies(modified_sequences_df_onehot).astype(int)
                
                # 2. K-mer features
                modified_sequences_df_kmer = pd.DataFrame({'Sequence': modified_seqs})
                kmer_encoded = self.feature_adder.generate_motif_combinations(modified_sequences_df_kmer)
                # Remove the original 'Sequence' column to keep only feature columns
                kmer_encoded = kmer_encoded.drop('Sequence', axis=1)
                
                # 3. Combine both feature sets
                modified_encoded = pd.concat([onehot_encoded, kmer_encoded], axis=1)
            
            modified_encoded = modified_encoded.reindex(columns=df.columns, fill_value=0)
            # Predict scores
            if isinstance(self.model, xgb.Booster):
                dmatrix = xgb.DMatrix(modified_encoded)
                df_copy[f'Score_{group_type}'] = self.model.predict(dmatrix)
            else:
                df_copy[f'Score_{group_type}'] = self.model.predict(modified_encoded)
        
        # Calculate differences if actual scores are provided
        if score:
            for group_type in group_rules.keys():
                df_copy[f'Diff_{group_type}'] = score - df_copy[f'Score_{group_type}']
        
        self.swap_results['group'] = df_copy
        return df_copy
    
    def plot_score_distributions(self, results_df=None, swap_type='individual', score_column=None, save_path=None, show=False):
        """
        Plot distributions of scores after nucleotide swaps.
        
        Parameters:
        -----------
        results_df : pandas.DataFrame, optional
            Results from nucleotide swap analysis
        swap_type : str, default='individual'
            Type of swap ('individual', 'group', 'pair', or 'triplet')
        score_column : str, optional
            Name of the actual score column
        save_path : str, optional
            Path to save the plot. If None, will save to default location
        show : bool, default=False
            Whether to display the plot interactively
        """
        if results_df is None:
            if swap_type not in self.swap_results:
                raise ValueError(f"No results available for swap type: {swap_type}")
            results_df = self.swap_results[swap_type]
        
        # Identify score columns
        score_cols = [col for col in results_df.columns if col.startswith('Score_')]
        
        if not score_cols:
            raise ValueError("No score columns found in results dataframe")
        
        # Add original score if provided
        if score_column and score_column in results_df.columns:
            scores = {score_column: results_df[score_column]}
            for col in score_cols:
                swap_name = col.replace('Score_', '')
                scores[f"{swap_name} Swap"] = results_df[col]
        else:
            scores = {col.replace('Score_', '') + ' Swap': results_df[col] for col in score_cols}
        
        # Create KDE plot
        plt.figure(figsize=(12, 8))
        for label, data in scores.items():
            sns.kdeplot(data, label=label, fill=True, alpha=0.5)
        
        plt.axvline(0, color='black', linestyle='--', label='No Change')
        plt.title('Score Distributions Across Nucleotide Swaps')
        plt.xlabel('Score')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(False, alpha=0.3)
        
        # Save the plot
        if save_path is None:
            # Create a default path in results/plots directory
            results_dir = os.path.join(os.getcwd(), 'results', 'plots')
            os.makedirs(results_dir, exist_ok=True)
            save_path = os.path.join(results_dir, f'score_distributions_{swap_type}.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
        
        # Show the plot if requested
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_score_differences(self, results_df=None, swap_type='individual', save_path=None, show=False):
        """
        Plot distributions of score differences after nucleotide swaps.
        
        Parameters:
        -----------
        results_df : pandas.DataFrame, optional
            Results from nucleotide swap analysis
        swap_type : str, default='individual'
            Type of swap ('individual', 'group', 'pair', or 'triplet')
        save_path : str, optional
            Path to save the plot. If None, will save to default location
        show : bool, default=False
            Whether to display the plot interactively
        """
        if results_df is None:
            if swap_type not in self.swap_results:
                raise ValueError(f"No results available for swap type: {swap_type}")
            results_df = self.swap_results[swap_type]
        
        # Identify difference columns
        diff_cols = [col for col in results_df.columns if col.startswith('Diff_')]
        
        if not diff_cols:
            raise ValueError("No difference columns found in results dataframe")
        
        # Create KDE plot
        plt.figure(figsize=(12, 8))
        for col in diff_cols:
            swap_name = col.replace('Diff_', '')
            sns.kdeplot(results_df[col], label=f"{swap_name}", fill=True)
        
        plt.axvline(0, color='black', linestyle='--', label='No Change')
        plt.title('Score Differences for Each Nucleotide Swap')
        plt.xlabel('Score Difference (Modified - Original)')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(False, alpha=0.3)
        
        # Save the plot
        if save_path is None:
            # Create a default path in results/plots directory
            results_dir = os.path.join(os.getcwd(), 'results', 'plots')
            os.makedirs(results_dir, exist_ok=True)
            save_path = os.path.join(results_dir, f'score_differences_{swap_type}.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
        
        # Show the plot if requested
        if show:
            plt.show()
        else:
            plt.close()
    
    def plot_boxplot_comparison(self, results_df=None, swap_type='individual', score_column=None, save_path=None, show=False):
        """
        Plot boxplots comparing scores after nucleotide swaps.
        
        Parameters:
        -----------
        results_df : pandas.DataFrame, optional
            Results from nucleotide swap analysis
        swap_type : str, default='individual'
            Type of swap ('individual', 'group', 'pair', or 'triplet')
        score_column : str, optional
            Name of the actual score column
        save_path : str, optional
            Path to save the plot. If None, will save to default location
        show : bool, default=False
            Whether to display the plot interactively
        """
        if results_df is None:
            if swap_type not in self.swap_results:
                raise ValueError(f"No results available for swap type: {swap_type}")
            results_df = self.swap_results[swap_type]
        
        # Identify score columns
        score_cols = [col for col in results_df.columns if col.startswith('Score_')]
        
        if not score_cols:
            raise ValueError("No score columns found in results dataframe")
        
        # Prepare data for boxplot
        plot_data = []
        
        # Add original score if provided
        if score_column and score_column in results_df.columns:
            plot_data.append(pd.DataFrame({
                'Score': results_df[score_column],
                'Swap Type': 'Original'
            }))
        
        # Add swapped scores
        for col in score_cols:
            swap_name = col.replace('Score_', '')
            plot_data.append(pd.DataFrame({
                'Score': results_df[col],
                'Swap Type': swap_name
            }))
        
        # Combine all data
        combined_data = pd.concat(plot_data)
        
        # Create boxplot
        plt.figure(figsize=(14, 8))
        sns.boxplot(x='Swap Type', y='Score', data=combined_data)
        plt.title('Score Distribution Across Different Nucleotide Swaps')
        plt.xlabel('Swap Type')
        plt.ylabel('Score')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save the plot
        if save_path is None:
            # Create a default path in results/plots directory
            results_dir = os.path.join(os.getcwd(), 'results', 'plots')
            os.makedirs(results_dir, exist_ok=True)
            save_path = os.path.join(results_dir, f'boxplot_comparison_{swap_type}.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
        
        # Show the plot if requested
        if show:
            plt.show()
        else:
            plt.close()
    
    def analyze_position_specific_swaps(self, df, position, seq_column='Sequence', score_column=None):
        """
        Analyze the effect of position-specific nucleotide swaps.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing sequences and optionally scores
        position : int
            Position in the sequence to swap (0-indexed)
        seq_column : str, default='Sequence'
            Name of the sequence column
        score_column : str, optional
            Name of the actual score column for comparison
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with position-specific swap analysis results
        """
        if self.model is None:
            raise ValueError("Model is required for swap analysis")
        
        sequences = df[seq_column].tolist()
        nucleotides = ['A', 'C', 'G', 'T']
        
        # Check valid position
        if position < 0 or position >= len(sequences[0]):
            raise ValueError(f"Invalid position: {position}. Must be between 0 and {len(sequences[0])-1}")
        
        # Create copy of the DataFrame to store results
        df_copy = df.copy()
        
        # Apply each nucleotide swap at the specified position
        for nuc in nucleotides:
            # Create modified sequences
            modified_seqs = []
            for seq in sequences:
                # Replace nucleotide at position
                new_seq = seq[:position] + nuc + seq[position+1:]
                modified_seqs.append(new_seq)
            
            df_copy[f'Sequence_Pos{position}_{nuc}'] = modified_seqs
            
            # Encode for model
            if self.encoder:
                modified_encoded = self.encoder(modified_seqs)
            else:
                # Combine both one-hot encoding and k-mer features
                # 1. One-hot encoding
                modified_sequences_df_onehot = pd.DataFrame([list(seq) for seq in modified_seqs])
                onehot_encoded = pd.get_dummies(modified_sequences_df_onehot).astype(int)
                
                # 2. K-mer features
                modified_sequences_df_kmer = pd.DataFrame({'Sequence': modified_seqs})
                kmer_encoded = self.feature_adder.generate_motif_combinations(modified_sequences_df_kmer)
                # Remove the original 'Sequence' column to keep only feature columns
                kmer_encoded = kmer_encoded.drop('Sequence', axis=1)
                
                # 3. Combine both feature sets
                modified_encoded = pd.concat([onehot_encoded, kmer_encoded], axis=1)
            
            # Predict scores
            if isinstance(self.model, xgb.Booster):
                dmatrix = xgb.DMatrix(modified_encoded)
                df_copy[f'Score_Pos{position}_{nuc}'] = self.model.predict(dmatrix)
            else:
                df_copy[f'Score_Pos{position}_{nuc}'] = self.model.predict(modified_encoded)
        
        # Calculate differences if actual scores are provided
        if score_column:
            for nuc in nucleotides:
                df_copy[f'Diff_Pos{position}_{nuc}'] = (
                    df_copy[f'Score_Pos{position}_{nuc}'] - df_copy[score_column]
                )
        
        key = f'position_{position}'
        self.swap_results[key] = df_copy
        return df_copy
    
    def plot_position_effects(self, df, start_pos=0, end_pos=None, seq_column='Sequence', score_column=None, save_path=None, show=False):
        """
        Analyze and plot the effect of nucleotide identity at each position on scores.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing sequences and scores
        start_pos : int, default=0
            Starting position to analyze
        end_pos : int, optional
            Ending position to analyze (exclusive)
        seq_column : str, default='Sequence'
            Name of the sequence column
        score_column : str, default=None
            Name of the score column (if None, will analyze many positions)
        save_path : str, optional
            Path to save the plot. If None, will save to default location
        show : bool, default=False
            Whether to display the plot interactively
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with position effect analysis
        """
        sequences = df[seq_column].tolist()
        
        if end_pos is None:
            end_pos = len(sequences[0])
        
        results = []
        
        # For each position in the specified range
        for pos in range(start_pos, end_pos):
            # For each nucleotide
            for nuc in ['A', 'C', 'G', 'T']:
                # Find sequences with this nucleotide at this position
                mask = [seq[pos] == nuc for seq in sequences]
                
                # If we have sequences with this nucleotide at this position
                if any(mask):
                    if score_column:
                        # Get scores for these sequences
                        matching_scores = df.loc[mask, score_column]
                        
                        # Calculate statistics
                        results.append({
                            'Position': pos,
                            'Nucleotide': nuc,
                            'Count': sum(mask),
                            'Mean_Score': matching_scores.mean(),
                            'Median_Score': matching_scores.median(),
                            'Std_Score': matching_scores.std()
                        })
                    else:
                        # Just count occurrences
                        results.append({
                            'Position': pos,
                            'Nucleotide': nuc,
                            'Count': sum(mask)
                        })
        
        # Convert to DataFrame
        results_df = pd.DataFrame(results)
        
        # Create heatmap of position effects
        plt.figure(figsize=(14, 8))
        
        if score_column:
            # Create pivot table for heatmap
            pivot_data = results_df.pivot(
                index='Position', columns='Nucleotide', values='Mean_Score'
            )
            
            # Plot heatmap
            sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='viridis')
            plt.title('Effect of Nucleotide at Each Position on Mean Score')
            plot_type = 'position_score_effects'
        else:
            # Create pivot table for heatmap of counts
            pivot_data = results_df.pivot(
                index='Position', columns='Nucleotide', values='Count'
            )
            
            # Plot heatmap
            sns.heatmap(pivot_data, annot=True, fmt='d', cmap='viridis')
            plt.title('Count of Nucleotide at Each Position')
            plot_type = 'position_count_effects'
            
        plt.xlabel('Nucleotide')
        plt.ylabel('Position')
        plt.tight_layout()
        
        # Save the plot
        results_dir = os.path.join(os.getcwd(), 'results', 'plots')
        os.makedirs(results_dir, exist_ok=True)
        save_path = os.path.join(results_dir, f'{plot_type}_{start_pos}_to_{end_pos-1}.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
        
        # Show the plot if requested
        if show:
            plt.show()
        else:
            plt.close()
        
        return results_df