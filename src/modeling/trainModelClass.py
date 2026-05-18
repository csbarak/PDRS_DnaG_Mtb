import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class ModelDataPreparer:
    """
    Class to prepare data for model training and validation.
    """
    
    def __init__(self, feature_adder=None, feature_selector=None):
        """
        Initialize with optional feature engineering and selection components.
        
        Parameters:
        -----------
        feature_adder : addingFeaturesToData, optional
            Object to add engineered features to the data
        feature_selector : FeatureSelector, optional
            Object for feature selection
        """
        self.feature_adder = feature_adder
        self.feature_selector = feature_selector
        self.X_train = None
        self.X_val = None
        self.y_train = None
        self.y_val = None
    
    def prepare_train_val_split(self, data, target_column, test_size=0.2, random_state=42):
        """
        Split data into training and validation sets.
        
        Parameters:
        -----------
        data : pandas.DataFrame
            The full dataset
        target_column : str
            Name of the target column
        test_size : float, default=0.2
            Proportion of data to use for validation
        random_state : int, default=42
            Random seed for reproducibility
            
        Returns:
        --------
        tuple
            (X_train, X_val, y_train, y_val)
        """
        # Extract target
        y = data[target_column]
        X = data.drop(columns=[target_column])
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        self.X_train = X_train
        self.X_val = X_val
        self.y_train = y_train
        self.y_val = y_val
        
        return X_train, X_val, y_train, y_val
    
    def prepare_with_all_features(self, train_df, val_df=None, 
                                 target_column='F488 Median (Median)', 
                                 include_one_hot=True,
                                 include_motifs=True,
                                 include_positions=True,
                                 include_ratios=True,
                                 k_range=(1, 5)):
        """
        Prepare data with all engineered features.
        
        Parameters:
        -----------
        train_df : pandas.DataFrame
            Training data
        val_df : pandas.DataFrame, optional
            Validation data (if None, will use portion of train_df)
        target_column : str, default='F488 Median (Median)'
            Name of the target column
        include_* : bool
            Flags to include different feature types
        k_range : tuple, default=(1, 5)
            Range of k values for motif generation
            
        Returns:
        --------
        tuple
            (X_train, X_val, y_train, y_val)
        """
        if self.feature_adder is None:
            raise ValueError("Feature adder not provided")
        
        # Extract targets
        y_train = train_df[target_column]
        
        if val_df is not None:
            y_val = val_df[target_column]
            
            # Generate features for train and val
            X_train, X_val = self.feature_adder.process_data_for_model(
                train_df.drop(columns=[target_column]), 
                val_df.drop(columns=[target_column]),
                include_one_hot=include_one_hot,
                include_motifs=include_motifs,
                include_positions=include_positions,
                include_ratios=include_ratios,
                k_range=k_range
            )
        else:
            # Split train data into train/val
            train_df_copy, val_df_copy = train_test_split(
                train_df, test_size=0.2, random_state=42
            )
            
            y_train = train_df_copy[target_column]
            y_val = val_df_copy[target_column]
            
            # Generate features
            X_train, X_val = self.feature_adder.process_data_for_model(
                train_df_copy.drop(columns=[target_column]), 
                val_df_copy.drop(columns=[target_column]),
                include_one_hot=include_one_hot,
                include_motifs=include_motifs,
                include_positions=include_positions,
                include_ratios=include_ratios,
                k_range=k_range
            )
        
        self.X_train = X_train
        self.X_val = X_val
        self.y_train = y_train
        self.y_val = y_val
        
        return X_train, X_val, y_train, y_val
    
    def prepare_with_top_kmers(self, train_df, val_df=None, 
                               target_column='F488 Median (Median)',
                               binding_threshold=0.3,
                               top_n=15,
                               k_range=(1, 5)):
        """
        Prepare data using only top k-mer features by binding difference.
        
        Parameters:
        -----------
        train_df : pandas.DataFrame
            Training data
        val_df : pandas.DataFrame, optional
            Validation data
        target_column : str, default='F488 Median (Median)'
            Name of the target column
        binding_threshold : float, default=0.3
            Threshold for high/low binding groups
        top_n : int, default=15
            Number of top features to select for each k
        k_range : tuple, default=(1, 5)
            Range of k values for k-mers
            
        Returns:
        --------
        tuple
            (X_train, X_val, y_train, y_val)
        """
        if self.feature_adder is None or self.feature_selector is None:
            raise ValueError("Feature adder and selector must be provided")
            
        # Process train data with all features
        train_data_processed = self.feature_adder.process_data_for_model(
            train_df,
            include_motifs=True,
            k_range=k_range
        )
        
        # Select top k-mer features by binding difference
        y_train = train_df[target_column]
        X_train, selected_features = self.feature_selector.select_kmer_features_by_group_difference(
            train_data_processed, 
            y_train, 
            binding_threshold=binding_threshold,
            k_range=k_range,
            top_n=top_n
        )
        
        # Process validation data if provided
        if val_df is not None:
            val_data_processed = self.feature_adder.process_data_for_model(
                val_df,
                include_motifs=True,
                k_range=k_range
            )
            
            y_val = val_df[target_column]
            X_val = val_data_processed[selected_features]
        else:
            # Split train data if no validation set provided (seeded permutation for reproducibility)
            indices = np.random.RandomState(42).permutation(X_train.shape[0])
            train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)
            
            X_val = X_train.iloc[val_idx]
            y_val = y_train.iloc[val_idx]
            X_train = X_train.iloc[train_idx]
            y_train = y_train.iloc[train_idx]
        
        self.X_train = X_train
        self.X_val = X_val
        self.y_train = y_train
        self.y_val = y_val
        
        return X_train, X_val, y_train, y_val
    
    def prepare_with_filtered_features(self, train_df, val_df=None, 
                                      target_column='F488 Median (Median)',
                                      collinear_threshold=0.9,
                                      variance_threshold=0.01,
                                      correlation_threshold=0.1):
        """
        Prepare data with filtered features.
        
        Parameters:
        -----------
        train_df : pandas.DataFrame
            Training data
        val_df : pandas.DataFrame, optional
            Validation data
        target_column : str, default='F488 Median (Median)'
            Name of the target column
        collinear_threshold : float, default=0.9
            Threshold for removing collinear features
        variance_threshold : float, default=0.01
            Threshold for removing low variance features
        correlation_threshold : float, default=0.1
            Threshold for selecting features by correlation
            
        Returns:
        --------
        tuple
            (X_train, X_val, y_train, y_val)
        """
        if self.feature_selector is None:
            raise ValueError("Feature selector not provided")
            
        # Extract targets
        y_train = train_df[target_column]
        X_train = train_df.drop(columns=[target_column])
        
        # Apply feature filtering
        X_train = self.feature_selector.remove_collinear_features(X_train, threshold=collinear_threshold)
        X_train = self.feature_selector.select_by_variance(X_train, threshold=variance_threshold)
        X_train = self.feature_selector.select_by_correlation(X_train, y_train, threshold=correlation_threshold)
        
        # Process validation data if provided
        if val_df is not None:
            y_val = val_df[target_column]
            X_val = val_df.drop(columns=[target_column])
            
            # Keep only features that were selected in the training data
            X_val = X_val[X_train.columns]
        else:
            # Split train data if no validation set provided
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
        
        self.X_train = X_train
        self.X_val = X_val
        self.y_train = y_train
        self.y_val = y_val
        
        return X_train, X_val, y_train, y_val
    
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
        # Add missing columns with zeros
        for col in source_df.columns:
            if col not in target_df.columns:
                target_df[col] = 0
        
        # Reorder columns to match source_df
        return target_df[source_df.columns]