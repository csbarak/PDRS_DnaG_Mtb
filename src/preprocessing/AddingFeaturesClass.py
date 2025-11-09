import pandas as pd
import numpy as np
from itertools import product
from sklearn.preprocessing import MinMaxScaler

class addingFeaturesToData:
    """
    A class for adding engineered features to DNA sequence data.
    """
    
    def __init__(self):
        """Initialize the class for feature engineering on DNA sequence data."""
        self.nucleotides = ['A', 'C', 'G', 'T']  # Adenine, Cytosine, Guanine, Thymine
    
    def add_normalized_score(self, df, score_column='F488 Median'):
        """
        Add normalized score feature using MinMaxScaler on the specified column.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing the column to normalize
        score_column : str, default='F488 Median'
            Name of the column to normalize into a score
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with added 'score' column
        """
        
        # Copy dataframe to avoid modifying the original
        df_copy = df.copy()
        
        # Check if the column exists
        if score_column not in df_copy.columns:
            raise ValueError(f"Column '{score_column}' not found in the DataFrame")
        
        # Initialize and apply the MinMaxScaler
        scaler = MinMaxScaler()
        df_copy['score'] = scaler.fit_transform(df_copy[score_column].values.reshape(-1, 1))
        
        return df_copy

    def add_position_features(self, df):
        """
        Add features related to specific positions in sequences.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing a 'Sequence' column with DNA sequences
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with added position-based features
        """
        # Copy dataframe to avoid modifying the original
        df_copy = df.copy()
        
        # Add position-based features
        df_copy['ends_with_G'] = df_copy['Sequence'].str.endswith('G').astype(int)
        df_copy['ends_with_A'] = df_copy['Sequence'].str.endswith('A').astype(int)
        df_copy['starts_with_G'] = df_copy['Sequence'].str.startswith('G').astype(int)
        df_copy['starts_with_C'] = df_copy['Sequence'].str.startswith('C').astype(int)
        df_copy['starts_with_GCG'] = df_copy['Sequence'].str.startswith('GCG').astype(int)
        df_copy['T_in_middle'] = df_copy['Sequence'].apply(lambda x: x[18] == 'T').astype(int)
        
        return df_copy
    
    def add_ratio_features(self, df):
        """
        Add nucleotide ratio features to the DataFrame.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing a 'Sequence' column with DNA sequences
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with added ratio features
        """
        # Copy dataframe to avoid modifying the original
        df_copy = df.copy()
        
        # Calculate C to G ratio
        df_copy['C_to_G_Ratio'] = df_copy['Sequence'].apply(self._calculate_c_to_g_ratio)
        
        # Calculate T to A ratio
        df_copy['T_to_A_Ratio'] = df_copy['Sequence'].apply(self._calculate_t_to_a_ratio)
        
        return df_copy
    
    def _calculate_c_to_g_ratio(self, sequence):
        """Calculate the ratio of C to G nucleotides in a sequence."""
        count_c = sequence.count('C')
        count_g = sequence.count('G')
        if count_g == 0:  # Prevent division by zero
            count_g = 1
        return count_c / count_g
    
    def _calculate_t_to_a_ratio(self, sequence):
        """Calculate the ratio of T to A nucleotides in a sequence."""
        count_t = sequence.count('T')
        count_a = sequence.count('A')
        if count_a == 0:  # Prevent division by zero
            count_a = 1
        return count_t / count_a
    
    def generate_motif_combinations(self, df, k_range=(1, 5)):
        """
        Generate all possible motif combinations of length k and count their occurrences.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing sequences
        k_range : tuple
            Range of k values for motif generation (min, max+1)
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with added motif count columns
        """
        # Make a copy of the DataFrame to avoid modifying the original
        df_copy = df.copy()
        
        nucleotides = ['A', 'C', 'G', 'T']
        
        # Dictionary to store all motif counts
        all_motif_counts = {}
        
        # Process each k-value in the range
        for k in range(k_range[0], k_range[1]):
            # Generate all possible motif combinations for current k
            motif_combinations = [''.join(combo) for combo in product(nucleotides, repeat=k)]
            
            # For each motif, count occurrences in each sequence
            for motif in motif_combinations:
                all_motif_counts[f'{motif}_Count'] = df_copy['Sequence'].apply(lambda seq: seq.count(motif))
        
        # Create a DataFrame from all motif counts and concatenate with original data
        motif_df = pd.DataFrame(all_motif_counts, index=df_copy.index)
        result_df = pd.concat([df_copy, motif_df], axis=1)
        
        return result_df
        
    def generate_middle_kmers(self, df, k=3, sequence_column='Sequence'):
        """
        Generate features specifically for k-mers in the middle of sequences.
        This can help identify middle motifs that correlate with high scores.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing sequences
        k : int, default=3
            Size of k-mer to extract from the middle (default is triplets)
        sequence_column : str, default='Sequence'
            Name of the column containing DNA sequences
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with added middle k-mer features
        """
        # Make a copy of the DataFrame to avoid modifying the original
        df_copy = df.copy()
        
        # Check if all sequences have the same length
        seq_lengths = df_copy[sequence_column].apply(len)
        if seq_lengths.nunique() > 1:
            print(f"Warning: Sequences have different lengths ({seq_lengths.nunique()} unique lengths)")
            print(f"Middle k-mer extraction will be position-relative for each sequence")
        
        # Extract middle k-mers for each sequence
        df_copy['middle_kmer'] = df_copy[sequence_column].apply(
            lambda seq: seq[15:15 + k]
        )
        
        # Generate one-hot encoding for middle k-mers
        middle_kmers = df_copy['middle_kmer'].unique()
        for mkmer in middle_kmers:
            df_copy[f'mid_{mkmer}'] = (df_copy['middle_kmer'] == mkmer).astype(int)
            
        return df_copy


    # def generate_motif_combinations(self, df, k_range=(1, 5)):
    #     """
    #     Generate k-mer motif combinations and count their occurrences in sequences.
        
    #     Parameters:
    #     -----------
    #     df : pandas.DataFrame
    #         DataFrame containing a 'Sequence' column with DNA sequences
    #     k_range : tuple
    #         Range of k values for which to generate k-mers (min, max+1)
        
    #     Returns:
    #     --------
    #     pandas.DataFrame
    #         DataFrame with added motif count features
    #     """
    #     # Copy dataframe to avoid modifying the original
    #     df_copy = df.copy()
        
    #     for k in range(k_range[0], k_range[1]):
    #         # Generate all possible k-mer combinations
    #         motif_combinations = [''.join(combo) for combo in product(self.nucleotides, repeat=k)]
            
    #         # Count occurrences of each motif in each sequence
    #         for motif in motif_combinations:

    #             df_copy[f'{motif}_Count'] = df_copy['Sequence'].apply(lambda seq: seq.count(motif))
                
    #     return df_copy
    
    def one_hot_encode_sequences(self, df):
        """
        Perform one-hot encoding of DNA sequences.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing a 'Sequence' column with DNA sequences
        
        Returns:
        --------
        pandas.DataFrame
            One-hot encoded DataFrame
        """
        # Convert sequences to individual positional nucleotides
        sequences_df = df['Sequence'].apply(lambda x: pd.Series(list(x)))
        
        # Perform one-hot encoding
        df_encoded = pd.get_dummies(sequences_df, columns=sequences_df.columns)
        df_encoded = df_encoded.astype(int)
        
        return df_encoded
    
    def align_feature_columns(self, source_df, target_df):
        """
        Align columns of target DataFrame to match source DataFrame.
        
        Parameters:
        -----------
        source_df : pandas.DataFrame
            Reference DataFrame with the desired column structure
        target_df : pandas.DataFrame
            DataFrame to be aligned
        
        Returns:
        --------
        pandas.DataFrame
            Aligned DataFrame
        """
        # Get the list of columns from source_df
        columns_order = list(source_df.columns)
        
        # Add missing columns with zeros
        for col in columns_order:
            if col not in target_df.columns:
                target_df[col] = 0
        
        # Reorder columns to match source_df
        return target_df[columns_order]
    
    def transform_new_data(self, new_data, train_reference, sequence_column="Sequence", 
                      include_one_hot=True, include_motifs=True, include_positions=True, 
                      include_ratios=True, k_range=(1, 5)):
        """
        Apply the same feature transformation to new data as was used for training data.
        
        Parameters:
        -----------
        new_data : pandas.DataFrame
            New data to transform
        train_reference : pandas.DataFrame
            Reference training data used to determine transformation parameters
        sequence_column : str
            Name of sequence column
        include_* : bool
            Feature inclusion flags
        k_range : tuple
            Range of k values for k-mer features
            
        Returns:
        --------
        pandas.DataFrame
            Transformed new data with features matching training data
        """
        features = pd.DataFrame(index=new_data.index)
        
        # Add one-hot encoding
        if include_one_hot:
            # Extract sequences
            sequences = new_data[sequence_column].values
            one_hot = self.one_hot_encode_sequences(sequences)
            features = pd.concat([features, one_hot], axis=1)
        
        # Add k-mer counts
        if include_motifs:
            # Extract sequences
            sequences = new_data[sequence_column].values
            kmer_counts = self.add_kmer_features(sequences, k_range)
            
            # Ensure we have the same k-mers as in training
            train_kmers = set()
            for k in range(k_range[0], k_range[1]):
                col_prefix = f"{k}-mer_"
                train_cols = [c for c in train_reference.columns if c.startswith(col_prefix)]
                train_kmers.update(train_cols)
            
            # Add missing k-mers with zeros
            missing_kmers = [k for k in train_kmers if k not in kmer_counts.columns]
            for kmer in missing_kmers:
                kmer_counts[kmer] = 0
                
            # Remove extra k-mers not in training
            extra_kmers = [k for k in kmer_counts.columns if k not in train_kmers]
            kmer_counts = kmer_counts.drop(columns=extra_kmers)
            
            features = pd.concat([features, kmer_counts], axis=1)
        
        # Add position-specific features
        if include_positions:
            # Extract sequences
            sequences = new_data[sequence_column].values
            position_features = self.add_position_features(sequences)
            features = pd.concat([features, position_features], axis=1)
        
        # Add nucleotide ratios
        if include_ratios:
            # Extract sequences
            sequences = new_data[sequence_column].values
            ratio_features = self.add_nucleotide_ratio_features(sequences)
            features = pd.concat([features, ratio_features], axis=1)
        
        return features


    def process_data_for_model(self, train_df, val_df=None, include_one_hot=True, include_motifs=True, 
                            include_positions=True, include_ratios=True, include_normalized_score=False, 
                            score_column='F488 Median', k_range=(1, 5)):
        """
        Process data by adding all relevant features for model training.
        
        Parameters:
        -----------
        train_df : pandas.DataFrame
            Training DataFrame containing 'Sequence' column
        val_df : pandas.DataFrame, optional
            Validation DataFrame containing 'Sequence' column
        include_one_hot : bool
            Whether to include one-hot encoded features
        include_motifs : bool
            Whether to include motif count features
        include_positions : bool
            Whether to include position-based features
        include_ratios : bool
            Whether to include nucleotide ratio features
        include_normalized_score : bool
            Whether to include normalized score feature
        score_column : str
            Column name to use for score normalization
        k_range : tuple
            Range of k values for motif generation (min, max+1)
        
        Returns:
        --------
        tuple or pandas.DataFrame
            If val_df is provided, returns (X_train, X_val)
            Otherwise, returns X_train
        """
        # Initialize empty DataFrames for features
        X_train = pd.DataFrame(index=train_df.index)
        X_val = pd.DataFrame() if val_df is None else pd.DataFrame(index=val_df.index)
        
        # Process training data
        if include_one_hot:
            X_one_hot = self.one_hot_encode_sequences(train_df)
            X_train = pd.concat([X_train, X_one_hot], axis=1)
        
        if include_positions:
            train_with_positions = self.add_position_features(train_df)
            position_cols = ['ends_with_G', 'ends_with_A', 'starts_with_G', 
                            'starts_with_C', 'starts_with_GCG', 'T_in_middle']
            X_train[position_cols] = train_with_positions[position_cols]
        
        if include_motifs:
            train_with_motifs = self.generate_motif_combinations(train_df, k_range)
            motif_cols = [col for col in train_with_motifs.columns if '_Count' in col]
            X_train[motif_cols] = train_with_motifs[motif_cols]
        
        if include_ratios:
            train_with_ratios = self.add_ratio_features(train_df)
            ratio_cols = ['C_to_G_Ratio', 'T_to_A_Ratio']
            X_train[ratio_cols] = train_with_ratios[ratio_cols]
        
        if include_normalized_score and score_column in train_df.columns:
            train_with_score = self.add_normalized_score(train_df, score_column)
            X_train['score'] = train_with_score['score']
        
        # Process validation data if provided
        if val_df is not None:
            if include_one_hot:
                X_one_hot_val = self.one_hot_encode_sequences(val_df)
                # Align columns with training data
                X_one_hot_val = self.align_feature_columns(X_one_hot, X_one_hot_val)
                X_val = pd.concat([X_val, X_one_hot_val], axis=1)
            
            if include_positions:
                val_with_positions = self.add_position_features(val_df)
                X_val[position_cols] = val_with_positions[position_cols]
            
            if include_motifs:
                val_with_motifs = self.generate_motif_combinations(val_df, k_range)
                X_val[motif_cols] = val_with_motifs[motif_cols]
            
            if include_ratios:
                val_with_ratios = self.add_ratio_features(val_df)
                X_val[ratio_cols] = val_with_ratios[ratio_cols]
                
            if include_normalized_score and score_column in val_df.columns:
                val_with_score = self.add_normalized_score(val_df, score_column)
                X_val['score'] = val_with_score['score']
            
            # Ensure validation features match training features
            X_val = self.align_feature_columns(X_train, X_val)
            
            return X_train, X_val
        else:
            return X_train