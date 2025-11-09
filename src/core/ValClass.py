import pandas as pd
import numpy as np
import os
from src.preprocessing.AddingFeaturesClass import addingFeaturesToData
from src.preprocessing.FeatureSelectionClass import FeatureSelector

class ValDataProcessor:
    """
    Class for processing validation data through the same pipeline as training data.
    Ensures that validation data undergoes identical transformations as training data.
    """
    
    def __init__(self, feature_adder=None, feature_selector=None):
        """
        Initialize the validation data processor.
        
        Parameters:
        -----------
        feature_adder : addingFeaturesToData, optional
            Feature addition instance to use (will create new if None)
        feature_selector : FeatureSelector, optional
            Feature selection instance to use (will create new if None)
        """
        self.feature_adder = feature_adder if feature_adder is not None else addingFeaturesToData()
        self.feature_selector = feature_selector if feature_selector is not None else FeatureSelector()
        
    def load_val_data(self, path):
        """
        Load validation data from file.
        
        Parameters:
        -----------
        path : str
            Path to validation data file
            
        Returns:
        --------
        pandas.DataFrame
            Loaded validation data
        """
        print(f"Loading validation data from {path}...")
        try:
            val_data = pd.read_csv(path)
            print(f"Validation data loaded: {val_data.shape[0]} rows, {val_data.shape[1]} columns")
            return val_data
        except Exception as e:
            print(f"Error loading validation data: {e}")
            return None
    
    def process_val_data(self, val_data, train_data, target_column, sequence_column="Sequence", 
                        feature_config=None):
        """
        Process validation data using the same parameters as training data.
        
        Parameters:
        -----------
        val_data : pandas.DataFrame
            Validation data to process
        train_data : pandas.DataFrame
            Training data used as reference for transformation parameters
        target_column : str
            Name of the target/score column
        sequence_column : str, optional
            Name of the sequence column (default: "Sequence") 
        feature_config : dict, optional
            Configuration for feature generation
            
        Returns:
        --------
        tuple
            (X_val, y_val) processed validation features and targets
        """
        if feature_config is None:
            feature_config = {
                "include_one_hot": True,
                "include_motifs": True, 
                "include_positions": True,
                "include_ratios": True,
                "k_range": (1, 5)
            }
            
        print("Processing validation data with same pipeline as training data...")
        
        # Extract target values
        y_val = val_data[target_column].values
        
        # Generate features using same transformation as training
        X_val = self.feature_adder.transform_new_data(
            val_data,
            train_reference=train_data,
            sequence_column=sequence_column,
            include_one_hot=feature_config.get("include_one_hot", True),
            include_motifs=feature_config.get("include_motifs", True),
            include_positions=feature_config.get("include_positions", True),
            include_ratios=feature_config.get("include_ratios", True),
            k_range=feature_config.get("k_range", (1, 5))
        )
        
        print(f"Generated {X_val.shape[1]} features for validation data")
        return X_val, y_val
    
    def select_val_features(self, X_val, X_train_selected):
        """
        Select the same features from validation data that were selected from training data.
        
        Parameters:
        -----------
        X_val : pandas.DataFrame
            Full validation features
        X_train_selected : pandas.DataFrame
            Selected training features, used to determine which columns to keep
            
        Returns:
        --------
        pandas.DataFrame
            Validation features with same columns as selected training features
        """
        print("Selecting same features in validation data as in training...")
        
        # Ensure all columns in X_train_selected exist in X_val
        missing_cols = [col for col in X_train_selected.columns if col not in X_val.columns]
        if missing_cols:
            print(f"Warning: {len(missing_cols)} columns in training not found in validation. Adding with zeros.")
            for col in missing_cols:
                X_val[col] = 0
        
        # Keep only the columns from training
        X_val_selected = X_val[X_train_selected.columns]
        
        print(f"Selected {X_val_selected.shape[1]} features in validation data")
        return X_val_selected
    
    def apply_kmers_selection(self, X_val, selected_kmer_features):
        """
        Apply k-mer feature selection to validation data.
        
        Parameters:
        -----------
        X_val : pandas.DataFrame
            Validation features
        selected_kmer_features : list
            List of selected k-mer feature names
            
        Returns:
        --------
        pandas.DataFrame
            Validation data with only the selected k-mer features
        """
        # Check which features are available
        available_features = [f for f in selected_kmer_features if f in X_val.columns]
        missing_features = [f for f in selected_kmer_features if f not in X_val.columns]
        
        if missing_features:
            print(f"Warning: {len(missing_features)} k-mer features not found in validation data.")
            
        # Filter to available features
        X_val_kmers = X_val[available_features]
        
        print(f"Applied k-mer selection: {X_val_kmers.shape[1]} features")
        return X_val_kmers


    def columns_fixing(self,val_data,train_columns):

        # Check if the columns are in the same order
        same_order = list(train_columns) == list(val_data.columns)
        if not same_order:
            columns_order = list(train_columns)

            # Reorder the columns of val_encoded to match check_df
            val_data = val_data[columns_order]

            # Verify the columns are now in the same order
            same_order = list(train_columns) == list(val_data.columns)
            if not same_order:
                print("Warning: Columns in validation data do not match training data after reordering.")
                print(f"Training columns: {train_columns}")
                print(f"Validation columns: {val_data.columns.tolist()}")
        
        return val_data

    def process_one_hot_encoding(self, df, train_columns):
        """
        One-hot encode validation sequences using the same structure as training.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            Validation sequences to encode
        targets : list or pandas.Series
            Validation target values
        train_sequences : list or pandas.Series, optional
            Training sequences for reference
        
        Returns:
        --------
        tuple
            (X_val_onehot, y_val) - encoded features and target values
        """
        # Use feature adder to encode
        X_val_onehot = self.feature_adder.one_hot_encode_sequences(df)
        
        # Ensure the columns match the training data
        X_val_onehot = self.columns_fixing(X_val_onehot,train_columns)

        
        return X_val_onehot

    def add_kmer_features(self, val_data,train_columns, k_range=(1, 5)):
        """
        Add k-mer features to validation data, ensuring compatibility with training.
        
        Parameters:
        -----------
        sequences : list or pandas.Series
            Validation sequences to encode
        train_sequences : list or pandas.Series, optional
            Training sequences for reference
        k_range : tuple, optional
            Range of k values for k-mers (min, max+1)
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with k-mer features for validation data
        """
        # Add k-mer features
        X_val_kmers = self.feature_adder.generate_motif_combinations(val_data,k_range=k_range)

        X_val_kmers = self.columns_fixing(X_val_kmers,train_columns)

        return X_val_kmers