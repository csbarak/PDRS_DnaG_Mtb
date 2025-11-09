import pandas as pd
import numpy as np
import xgboost as xgb
import os
import json
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'preprocessing'))
from AddingFeaturesClass import addingFeaturesToData

class DNASequenceTester:
    """
    Class for testing new DNA sequences using a trained model.
    Takes new sequence data, applies the same feature engineering as training,
    and makes predictions using the best saved model.
    """
    
    def __init__(self, config_path=None, results_path="results"):
        """
        Initialize the DNA sequence tester.
        
        Parameters:
        -----------
        config_path : str, optional
            Path to configuration file
        results_path : str, default="results"
            Path to results directory where models are saved
        """
        self.config_path = config_path
        self.results_path = results_path
        self.model = None
        self.model_info = None
        self.feature_adder = addingFeaturesToData()
        self.training_columns = None
        # Multi-model support
        self.models = {}  # key -> xgb.Booster
        self.training_columns_map = {}  # key -> list of columns
        # Supported feature/model variants (baseline removed per user request)
        self.available_feature_types = ['full','reduced','selected']
        
    def load_trained_model(self):
        """
        Load the best trained model and its metadata.
        
        Returns:
        --------
        bool
            True if model loaded successfully, False otherwise
        """
        try:
            # Load model info
            info_path = os.path.join(self.results_path, "models", "best_model_info.json")
            if not os.path.exists(info_path):
                print(f"ERROR: Model info file not found: {info_path}")
                return False
            
            with open(info_path, 'r') as f:
                self.model_info = json.load(f)
            
            # Load the model
            model_path = self.model_info['model_path']
            if not os.path.exists(model_path):
                print(f"ERROR: Model file not found: {model_path}")
                return False
            
            self.model = xgb.Booster()
            self.model.load_model(model_path)
            
            print(f"SUCCESS: Loaded model ({self.model_info['best_model_type']}) from {model_path}")
            print(f"Model metrics: {self.model_info['metrics']}")
            
            return True
            
        except Exception as e:
            print(f"ERROR: Failed to load model: {e}")
            return False

    # -------------------- Multi-model additions --------------------
    def load_all_models(self):
        """Attempt to load all available model variants (baseline/full/reduced/selected)."""
        models_dir = os.path.join(self.results_path, 'models')
        model_files = {
            'full': 'full_features_model.json',
            'reduced': 'reduced_features_model.json',
            'selected': 'selected_features_model.json'
        }
        loaded_any = False
        for key, fname in model_files.items():
            path = os.path.join(models_dir, fname)
            if os.path.exists(path):
                try:
                    booster = xgb.Booster()
                    booster.load_model(path)
                    self.models[key] = booster
                    print(f"SUCCESS: Loaded {key} model from {path}")
                    loaded_any = True
                except Exception as e:
                    print(f"WARNING: Failed to load {key} model at {path}: {e}")
            else:
                print(f"INFO: {key} model file not found (expected {path}) - skipping")
        if not loaded_any:
            print("ERROR: No model variants loaded.")
        return loaded_any

    def load_training_feature_columns_all(self):
        """Load training feature column lists for each feature type present."""
        feature_files = {
            'full': 'X_train_full.csv',
            'reduced': 'X_train_reduced.csv',
            'selected': 'X_train_selected.csv'
        }
        features_dir = os.path.join(self.results_path, 'features')
        loaded_any = False
        for key, fname in feature_files.items():
            path = os.path.join(features_dir, fname)
            if os.path.exists(path):
                try:
                    cols = pd.read_csv(path, nrows=1).columns.tolist()
                    self.training_columns_map[key] = cols
                    loaded_any = True
                    print(f"SUCCESS: Loaded {len(cols)} columns for feature set '{key}'")
                except Exception as e:
                    print(f"WARNING: Could not read columns for {key}: {e}")
            else:
                print(f"INFO: Feature CSV for {key} not found at {path}")
        if not loaded_any:
            print("ERROR: No training feature columns loaded for any type.")
        return loaded_any

    def initialize_all_models(self):
        """Load all model variants and their corresponding training feature columns."""
        print("=== Initializing all model variants for testing ===")
        ok_models = self.load_all_models()
        ok_cols = self.load_training_feature_columns_all()
        if ok_models and ok_cols:
            print("SUCCESS: Multi-model tester ready.")
            return True
        print("ERROR: Multi-model initialization failed.")
        return False

    def _onehot_encode(self, sequences):
        df_chars = pd.DataFrame([list(seq) for seq in sequences])
        return pd.get_dummies(df_chars).astype(int)

    def _generate_kmer_features(self, sequences):
        df_seq = pd.DataFrame({'Sequence': sequences})
        kmers = self.feature_adder.generate_motif_combinations(df_seq)
        return kmers.drop(columns=['Sequence'], errors='ignore')

    def _generate_ratio_features(self, sequences):
        df_seq = pd.DataFrame({'Sequence': sequences})
        ratios = self.feature_adder.add_ratio_features(df_seq)
        ratio_cols = [c for c in ratios.columns if 'Ratio' in c]
        return ratios[ratio_cols]

    def _generate_middle_kmer_features(self, sequences, k=3):
        df_seq = pd.DataFrame({'Sequence': sequences})
        mid_df = self.feature_adder.generate_middle_kmers(df_seq, k=k, sequence_column='Sequence')
        mid_cols = [c for c in mid_df.columns if c.startswith('mid_') or c == 'middle_kmer']
        return mid_df[mid_cols]

    def prepare_features_for_type(self, sequences_df, feature_type='selected', seq_column='Sequence'):
        """Create feature matrix for a specific feature type (full/reduced/selected), aligning to training columns.

        We always build a rich superset (onehot + kmers + ratios + mid) then reindex to the specific column set.
        """
        if seq_column not in sequences_df.columns:
            raise ValueError(f"Sequence column '{seq_column}' not found in sequences_df")
        sequences = sequences_df[seq_column].tolist()
        onehot = self._onehot_encode(sequences)
        kmers = self._generate_kmer_features(sequences)
        ratios = self._generate_ratio_features(sequences)
        mid = self._generate_middle_kmer_features(sequences)
        feats = pd.concat([onehot, kmers, ratios, mid], axis=1)
        cols = self.training_columns_map.get(feature_type)
        if cols is None:
            raise ValueError(f"No training columns loaded for feature type '{feature_type}'")
        return feats.reindex(columns=cols, fill_value=0)

    def predict_with_all_models(self, sequences_df, seq_column='Sequence'):
        """Predict using all loaded model variants; returns DataFrame with per-model predictions."""
        if not self.models:
            raise ValueError("No models loaded. Call initialize_all_models().")
        # Clean sequences first (reuse existing cleaning logic)
        df = sequences_df.copy()
        if seq_column not in df.columns:
            raise ValueError(f"Sequence column '{seq_column}' missing for prediction")
        df['Sequence'] = df[seq_column].apply(self.clean_sequence)
        # Remove empties
        df = df[df['Sequence'].str.len() > 0]
        if df.empty:
            raise ValueError("All sequences empty after cleaning")
        # Predict per model
        for key, model in self.models.items():
            try:
                feats = self.prepare_features_for_type(df, feature_type=key, seq_column='Sequence')
                dmat = xgb.DMatrix(feats)
                preds = model.predict(dmat)
                df[f'Predicted_{key}'] = preds
            except Exception as e:
                print(f"WARNING: Prediction failed for model '{key}': {e}")
        return df
    
    def load_training_feature_columns(self, feature_type=None):
        """
        Load the column names from training data to ensure consistency.
        
        Parameters:
        -----------
        feature_type : str, optional
            Type of features to load ('full', 'reduced', 'selected').
            If None, uses the best feature type from model info.
        
        Returns:
        --------
        bool
            True if columns loaded successfully, False otherwise
        """
        try:
            if feature_type is None and self.model_info:
                feature_type = self.model_info.get('best_features_type', 'selected')
            
            # Try to load training features from saved files
            feature_files = {
                'full': 'X_train_full.csv',
                'reduced': 'X_train_reduced.csv', 
                'selected': 'X_train_selected.csv'
            }
            
            if feature_type in feature_files:
                features_path = os.path.join(self.results_path, "features", feature_files[feature_type])
                if os.path.exists(features_path):
                    # Read just the header to get column names
                    training_df = pd.read_csv(features_path, nrows=1)
                    self.training_columns = training_df.columns.tolist()
                    print(f"SUCCESS: Loaded {len(self.training_columns)} training feature columns ({feature_type})")
                    return True
                else:
                    print(f"WARNING: Training features file not found: {features_path}")
            
            print(f"ERROR: Could not load training feature columns for type: {feature_type}")
            return False
            
        except Exception as e:
            print(f"ERROR: Failed to load training feature columns: {e}")
            return False
    
    def clean_sequence(self, sequence):
        """
        Clean a DNA sequence by:
        1. Converting to uppercase
        2. Removing numbers
        3. Removing text between slashes (/)
        4. Keeping only ACGT characters
        5. Removing spaces
        
        Parameters:
        -----------
        sequence : str
            DNA sequence to clean
            
        Returns:
        --------
        str
            Cleaned DNA sequence or empty string if invalid
        """
        if not isinstance(sequence, str):
            return ""
        
        original = sequence
        
        # 1. Convert to uppercase
        sequence = sequence.upper()
        
        # 2. Remove numbers (0-9)
        sequence = ''.join(c for c in sequence if not c.isdigit())
        cleaned = ''.join(c for c in sequence if c in 'ACGT')

        # 3. Remove text between slashes (/)
        if '/' in cleaned:
            parts = cleaned.split('/')
            cleaned = max(parts, key=len)

        # 4. Keep only ACGT characters
        
        # 5. Remove spaces (already done by keeping only ACGT)
        
        # Debug information about what was changed
        if cleaned != original:
            removed_chars = ''.join(set(c for c in original if c not in cleaned))
            if removed_chars:
                print(f"DEBUG: Cleaned sequence from '{original}' to '{cleaned}'")
                print(f"DEBUG: Removed characters: '{removed_chars}'")
        
        # Check if resulting sequence is too short
        if len(cleaned) < 5:  # Minimum length of 5 nucleotides
            print(f"DEBUG: Sequence too short after cleaning: '{cleaned}' (original: '{original}')")
            return ""
            
        return cleaned
    
    def prepare_features(self, sequences_df, seq_column='Sequence'):
        """
        Apply the same feature engineering as training to new sequences.
        
        Parameters:
        -----------
        sequences_df : pandas.DataFrame
            DataFrame containing sequences
        seq_column : str, default='Sequence'
            Name of the sequence column
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with engineered features ready for prediction
        """
        print("DEBUG: Starting feature preparation...")
        
        # Ensure we have the sequence column
        if seq_column not in sequences_df.columns:
            raise ValueError(f"Sequence column '{seq_column}' not found in DataFrame")
        
        sequences = sequences_df[seq_column].tolist()
        
        # 1. One-hot encoding
        print("DEBUG: Creating one-hot encoding...")
        sequences_df_onehot = pd.DataFrame([list(seq) for seq in sequences])
        onehot_encoded = pd.get_dummies(sequences_df_onehot).astype(int)
        
        # 2. K-mer features
        print("DEBUG: Creating k-mer features...")
        sequences_df_kmer = pd.DataFrame({'Sequence': sequences})
        kmer_encoded = self.feature_adder.generate_motif_combinations(sequences_df_kmer)
        # Remove the original 'Sequence' column to keep only feature columns
        kmer_encoded = kmer_encoded.drop('Sequence', axis=1)
        
        # 3. Combine both feature sets
        print("DEBUG: Combining feature sets...")
        combined_features = pd.concat([onehot_encoded, kmer_encoded], axis=1)
        features_not_for_predictions = ['Experiment','Sequence', 'F488 Median (Median)', 'score']
        # 4. Align with training features using reindex
        if self.training_columns is not None:
            print(f"DEBUG: Aligning with {len(self.training_columns)} training features...")
            combined_features = combined_features.reindex(columns=self.training_columns, fill_value=0)
    # Remove columns that shouldn't be in predictions, if they exist
            columns_to_drop = [col for col in features_not_for_predictions if col in combined_features.columns]
            if columns_to_drop:
                print(f"DEBUG: Removing non-prediction features: {columns_to_drop}")
                combined_features = combined_features.drop(columns=columns_to_drop)
            print(f"DEBUG: Final feature matrix shape: {combined_features.shape}")
        else:
            print("WARNING: No training columns available - predictions may be unreliable")
        
        return combined_features
    
    def predict_sequences(self, sequences_df, seq_column='Sequence'):
        """
        Make predictions on new sequences.
        
        Parameters:
        -----------
        sequences_df : pandas.DataFrame
            DataFrame containing sequences
        seq_column : str, default='Sequence'
            Name of the sequence column
        
        Returns:
        --------
        pandas.DataFrame
            Original DataFrame with added prediction columns
        """
        if self.model is None:
            raise ValueError("No model loaded. Call load_trained_model() first.")
        
        if self.training_columns is None:
            raise ValueError("No training columns loaded. Call load_training_feature_columns() first.")
        
        print("DEBUG: Making predictions on new sequences...")
        
        # Prepare features
        features = self.prepare_features(sequences_df, seq_column)
        
        # Make predictions
        if isinstance(self.model, xgb.Booster):
            dmatrix = xgb.DMatrix(features)
            predictions = self.model.predict(dmatrix)
        else:
            predictions = self.model.predict(features)
        
        # Add predictions to original DataFrame
        result_df = sequences_df.copy()
        result_df['Predicted_Score'] = predictions
        
        # Add prediction confidence/probability if classification
        if self.model_info and 'classification' in str(self.model_info.get('best_model_type', '')):
            # For classification, predictions are probabilities
            result_df['Predicted_Probability'] = predictions
            result_df['Predicted_Class'] = (predictions > 0.5).astype(int)
        
        print(f"SUCCESS: Made predictions for {len(result_df)} sequences")
        return result_df
    
    def test_from_file(self, file_path, seq_column=None, output_path=None):
        """
        Load sequences from file, make predictions, and optionally save results.
        
        Parameters:
        -----------
        file_path : str
            Path to CSV file containing sequences
        seq_column : str, optional
            Name of the sequence column. If None, will try to auto-detect.
        output_path : str, optional
            Path to save results. If None, generates automatic path.
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with predictions
        """
        print(f"DEBUG: Loading sequences from {file_path}")
        
        # Load sequences
        sequences_df = pd.read_csv(file_path)
        print(f"DEBUG: Loaded {len(sequences_df)} sequences")
        
        # Auto-detect sequence column if not provided
        if seq_column is None:
            # Common sequence column names
            possible_names = ['Sequence', 'sequence', 'seq', 'Seq', 'DNA', 'dna']
            
            # Check each possible name
            found_columns = []
            for col in sequences_df.columns:
                # Check exact matches
                if col.lower() in [name.lower() for name in possible_names]:
                    found_columns.append(col)
                # Check partial matches
                elif any(name.lower() in col.lower() for name in possible_names):
                    found_columns.append(col)
            
            if found_columns:
                seq_column = found_columns[0]  # Use the first match
                print(f"DEBUG: Auto-detected sequence column: {seq_column}")
            else:
                # If still not found, use the first string column
                for col in sequences_df.columns:
                    if sequences_df[col].dtype == object:  # String columns have object dtype
                        # Check if it looks like DNA
                        sample = sequences_df[col].iloc[0] if not sequences_df[col].isna().all() else ""
                        if isinstance(sample, str) and set('ACGT').intersection(set(sample.upper())):
                            seq_column = col
                            print(f"DEBUG: Using first string column as sequence column: {seq_column}")
                            break
        
        if seq_column is None or seq_column not in sequences_df.columns:
            raise ValueError(f"Could not find a suitable sequence column in the file")
            
        # Clean sequences
        print("DEBUG: Cleaning sequences...")
        sequences_df['Sequence'] = sequences_df[seq_column].apply(self.clean_sequence)
        
        # Check if any sequences were empty after cleaning
        empty_sequences = sequences_df['Sequence'].apply(lambda x: len(x) == 0)
        if empty_sequences.any():
            print(f"WARNING: {empty_sequences.sum()} sequences were empty after cleaning")
            print("WARNING: This may be due to non-standard nucleotides or invalid sequences")
            # Keep track of original sequences for reference
            sequences_df['Original_Sequence'] = sequences_df[seq_column]
            
            # Remove empty sequences to prevent NaN values in feature generation
            print("DEBUG: Removing empty sequences before feature generation")
            sequences_df = sequences_df[~empty_sequences]
            print(f"DEBUG: {len(sequences_df)} sequences remaining after removing empty sequences")
        
        # Check sequence lengths - just informational
        sequence_lengths = sequences_df['Sequence'].apply(len)
        unique_lengths = sequence_lengths.unique()
        
        if len(unique_lengths) > 1:
            print(f"INFO: Sequences have different lengths ranging from {sequence_lengths.min()} to {sequence_lengths.max()}")
            print(f"INFO: Length distribution: {sequence_lengths.value_counts().sort_index()}")
            print(f"INFO: Mean length: {sequence_lengths.mean():.1f}, Median: {sequence_lengths.median()}")
            # No warning needed since the feature engineering with reindex handles different lengths
        else:
            print(f"INFO: All sequences have the same length: {unique_lengths[0]}")
        
        # If only best-model path initialized
        if self.model is not None:
            results_df = self.predict_sequences(sequences_df, 'Sequence')
        # If multi-model set loaded but no single self.model, use multi-model prediction path
        elif self.model is None and self.models:
            print("DEBUG: Using multi-model prediction path (no single best model loaded)")
            results_df = self.predict_with_all_models(sequences_df[['Sequence']], seq_column='Sequence')
        else:
            raise ValueError("No model(s) loaded. Initialize tester first.")
        
        # Add back original column name for reference
        results_df['Original_Column'] = seq_column
        
        # Save results if output path provided
        if output_path is None:
            # Generate automatic output path
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            output_path = os.path.join(self.results_path, "predictions", f"{base_name}_predictions.csv")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        results_df.to_csv(output_path, index=False)
        print(f"SUCCESS: Saved predictions to {output_path}")
        
        return results_df

    def test_from_file_multi(self, file_path, seq_column=None, output_path=None, ensemble=True):
        """Direct multi-model testing from a file (always uses all loaded models).

        Parameters:
            file_path: CSV with sequences
            seq_column: optional sequence column name
            output_path: where to save combined predictions (default auto)
            ensemble: whether to add an average ensemble column if >1 model
        Returns:
            DataFrame with sequence and per-model predictions (and optional ensemble)
        """
        if not self.models:
            raise ValueError("Multi-models not initialized. Call initialize_all_models() first.")
        # Reuse cleaning and detection logic from test_from_file but simplified
        print(f"DEBUG: (multi) Loading sequences from {file_path}")
        sequences_df = pd.read_csv(file_path)
        # Auto-detect sequence column if needed
        if seq_column is None:
            candidate = None
            for c in sequences_df.columns:
                if c.lower() in ['sequence','seq','dna']:
                    candidate = c; break
            if candidate is None:
                # pick first object column
                for c in sequences_df.columns:
                    if sequences_df[c].dtype == object:
                        candidate = c; break
            if candidate is None:
                raise ValueError("Could not auto-detect sequence column for multi-model test")
            seq_column = candidate
            print(f"DEBUG: (multi) Auto-detected sequence column: {seq_column}")
        sequences_df['Sequence'] = sequences_df[seq_column].apply(self.clean_sequence)
        sequences_df = sequences_df[sequences_df['Sequence'].str.len() > 0]
        if sequences_df.empty:
            raise ValueError("All sequences empty after cleaning in multi-model test")
        pred_df = self.predict_with_all_models(sequences_df[['Sequence']], seq_column='Sequence')
        # Optional ensemble
        model_pred_cols = [c for c in pred_df.columns if c.startswith('Predicted_')]
        if ensemble and len(model_pred_cols) > 1:
            pred_df['Predicted_ensemble_mean'] = pred_df[model_pred_cols].mean(axis=1)
        # Save
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            output_path = os.path.join(self.results_path, 'predictions', f"{base_name}_multi_model_predictions.csv")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        pred_df.to_csv(output_path, index=False)
        print(f"SUCCESS: Saved multi-model predictions to {output_path}")
        return pred_df
    
    def test_sequences_list(self, sequences, output_path=None):
        """
        Test a list of sequences directly.
        
        Parameters:
        -----------
        sequences : list
            List of DNA sequences
        output_path : str, optional
            Path to save results
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with predictions
        """
        print(f"DEBUG: Testing {len(sequences)} sequences")
        
        # Create DataFrame from sequences
        sequences_df = pd.DataFrame({'Sequence': sequences})
        
        # Make predictions
        results_df = self.predict_sequences(sequences_df)
        
        # Save results if output path provided
        if output_path:
            results_df.to_csv(output_path, index=False)
            print(f"SUCCESS: Saved predictions to {output_path}")
        
        return results_df
    
    def initialize_for_testing(self):
        """
        Complete initialization - load model and training features.
        
        Returns:
        --------
        bool
            True if initialization successful, False otherwise
        """
        print("=== Initializing DNA Sequence Tester ===")
        
        # Load trained model
        if not self.load_trained_model():
            return False
        
        # Load training feature columns
        if not self.load_training_feature_columns():
            return False
        
        print("SUCCESS: DNA Sequence Tester initialized and ready for predictions")
        return True
