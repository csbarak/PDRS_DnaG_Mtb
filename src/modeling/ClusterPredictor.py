"""
Cluster-Aware Predictor for RL Sequence Generation

This module provides a drop-in replacement for single models that uses
cluster-specific models for improved predictions.

Usage:
    # Instead of:
    model = joblib.load('model.pkl')
    
    # Use:
    model = ClusterPredictor('path/to/cluster_aware_training/')
    
    # Everything else stays the same!
    predictions = model.predict(features)
"""

import numpy as np
import pandas as pd
import pickle
import os
import joblib
from pathlib import Path


class ClusterPredictor:
    """
    Wrapper that uses cluster-specific models for predictions.
    
    Compatible with existing code - same .predict() interface!
    """
    
    def __init__(self, cluster_path, verbose=True):
        """
        Initialize cluster predictor.
        
        Parameters:
        -----------
        cluster_path : str
            Path to results folder (e.g., 'results/primase_BA_600_train_data/')
            OR path to cluster_aware_training folder
            
            Expected structure:
            results/primase_BA_600_train_data/
            ├── cluster_aware_training/
            │   ├── cluster_0_model.pkl ... cluster_7_model.pkl
            ├── cluster_analysis/
            │   ├── encoding_method.pkl
            │   ├── kmeans_*_model.pkl
            │   ├── clustering_scaler_*.pkl
            │   └── clustering_pca_*.pkl
            └── pca_analysis/
                └── kmer_results.pkl
        verbose : bool
            Print loading progress
        """
        cluster_path = Path(cluster_path)
        self.verbose = verbose
        
        if verbose:
            print("=" * 80)
            print("Loading Cluster-Aware Predictor...")
            print("=" * 80)
        
        # ===== DETERMINE PATHS =====
        # Check if we got the results folder or cluster_aware_training folder
        if (cluster_path / 'cluster_aware_training').exists():
            # Got results folder
            self.results_path = cluster_path
            self.cluster_training_path = cluster_path / 'cluster_aware_training'
            self.cluster_analysis_path = cluster_path / 'cluster_analysis'
            self.pca_analysis_path = cluster_path / 'pca_analysis'
        elif (cluster_path.parent / 'cluster_analysis').exists():
            # Got cluster_aware_training folder
            self.results_path = cluster_path.parent
            self.cluster_training_path = cluster_path
            self.cluster_analysis_path = cluster_path.parent / 'cluster_analysis'
            self.pca_analysis_path = cluster_path.parent / 'pca_analysis'
        else:
            raise FileNotFoundError(
                f"Cannot find cluster_analysis folder!\n"
                f"Expected structure:\n"
                f"  {cluster_path}/cluster_analysis/\n"
                f"  OR {cluster_path.parent}/cluster_analysis/\n"
                f"\nPlease provide the path to the results folder."
            )
        
        if verbose:
            print(f"✓ Results path: {self.results_path}")
            print(f"✓ Cluster training: {self.cluster_training_path}")
            print(f"✓ Cluster analysis: {self.cluster_analysis_path}")
            print(f"✓ PCA analysis: {self.pca_analysis_path}")
        
        # ===== LOAD ENCODING METHOD =====
        encoding_file = self.cluster_analysis_path / 'encoding_method.pkl'
        if not encoding_file.exists():
            raise FileNotFoundError(
                f"encoding_method.pkl not found!\n"
                f"Expected: {encoding_file}\n"
                f"Make sure you ran run_pca_clustering_analysis() first."
            )
        
        with open(encoding_file, 'rb') as f:
            self.encoding_method = pickle.load(f)
        
        if verbose:
            print(f"✓ Encoding method: {self.encoding_method}")
        
        # ===== LOAD KMEANS MODEL =====
        kmeans_file = self.cluster_analysis_path / f'kmeans_{self.encoding_method}_model.pkl'
        if not kmeans_file.exists():
            raise FileNotFoundError(f"KMeans model not found: {kmeans_file}")
        
        with open(kmeans_file, 'rb') as f:
            self.kmeans_model = pickle.load(f)
        
        self.n_clusters = self.kmeans_model.n_clusters
        
        if verbose:
            print(f"✓ KMeans model: {self.n_clusters} clusters")
        
        # ===== LOAD SCALER (if needed) =====
        self.scaler = None
        scaler_file = self.cluster_analysis_path / f'clustering_scaler_{self.encoding_method}.pkl'
        if scaler_file.exists():
            with open(scaler_file, 'rb') as f:
                self.scaler = pickle.load(f)
            if verbose:
                print(f"✓ Scaler: {type(self.scaler).__name__}")
        
        # ===== LOAD PCA (if Counts_PCA) =====
        self.pca_model = None
        if self.encoding_method == 'Counts_PCA':
            pca_file = self.cluster_analysis_path / f'clustering_pca_{self.encoding_method}.pkl'
            if not pca_file.exists():
                raise FileNotFoundError(f"PCA model required for Counts_PCA: {pca_file}")
            
            with open(pca_file, 'rb') as f:
                self.pca_model = pickle.load(f)
            
            if verbose:
                print(f"✓ PCA: {self.pca_model.n_components_} components")
        
        # ===== LOAD K-MER RESULTS =====
        kmer_file = self.pca_analysis_path / 'kmer_results.pkl'
        
        if not kmer_file.exists():
            raise FileNotFoundError(f"kmer_results.pkl not found in {self.pca_analysis_path}")
        
        with open(kmer_file, 'rb') as f:
            self.kmer_results = pickle.load(f)
        
        if verbose:
            print(f"✓ K-mer results loaded")
        
        # ===== LOAD CLUSTER MODELS =====
        self.cluster_models = {}
        
        for i in range(self.n_clusters):
            model_file = self.cluster_training_path / f'cluster_{i}_model.pkl'
            if not model_file.exists():
                raise FileNotFoundError(f"Cluster model not found: {model_file}")
            
            self.cluster_models[i] = joblib.load(model_file)
        
        if verbose:
            print(f"✓ Loaded {len(self.cluster_models)} cluster-specific models")
            print("=" * 80)
    
    def _assign_cluster(self, sequence):
        """
        Assign a single sequence to a cluster.
        
        Uses the same encoding method as training.
        """
        return self._assign_clusters([sequence])[0]
    
    def _assign_clusters(self, sequences):
        """
        Assign multiple sequences to clusters.
        
        Returns cluster IDs for each sequence.
        """
        # Use the assign_sequences_to_clusters logic
        sequences = np.array(sequences)
        
        # ===== METHOD 1: OHE =====
        if self.encoding_method == 'OHE':
            X = self._sequences_to_ohe_matrix(sequences)
        
        # ===== METHOD 2-5: K-mer based =====
        else:
            # Extract k-mer counts
            kmer_counts_list = []
            for k in [2, 3, 4]:
                if k in self.kmer_results['counts']:
                    training_kmers = self.kmer_results['counts'][k].columns.tolist()
                    
                    seq_kmer_counts = []
                    for seq in sequences:
                        kmer_row = []
                        for kmer in training_kmers:
                            count = sum(1 for i in range(len(seq) - len(kmer) + 1)
                                       if seq[i:i+len(kmer)] == kmer)
                            kmer_row.append(count)
                        seq_kmer_counts.append(kmer_row)
                    
                    kmer_df = pd.DataFrame(seq_kmer_counts, columns=training_kmers)
                    kmer_counts_list.append(kmer_df)
            
            X_counts = pd.concat(kmer_counts_list, axis=1).values
            
            # Apply transformations
            if self.encoding_method == 'Fractions':
                total_counts = X_counts.sum(axis=1, keepdims=True)
                X = X_counts / (total_counts + 1e-10)
            
            elif self.encoding_method in ['Counts_MinMax', 'Counts_Standard']:
                X = self.scaler.transform(X_counts)
            
            elif self.encoding_method == 'Counts_PCA':
                X_norm = self.scaler.transform(X_counts)
                X = self.pca_model.transform(X_norm)
        
        # Assign to clusters
        cluster_labels = self.kmeans_model.predict(X)
        return cluster_labels
    
    def _sequences_to_ohe_matrix(self, sequences):
        """Convert sequences to one-hot encoding matrix."""
        nucleotides = ['A', 'C', 'G', 'T']
        seq_length = len(sequences[0])
        
        ohe_matrix = []
        for seq in sequences:
            seq_ohe = []
            for pos in range(seq_length):
                nuc = seq[pos]
                for n in nucleotides:
                    seq_ohe.append(1 if nuc == n else 0)
            ohe_matrix.append(seq_ohe)
        
        return np.array(ohe_matrix)
    
    def predict_from_sequence(self, sequence, feature_function, columns):
        """
        Predict score for a single sequence.
        
        This is the convenient method for RL - just pass the sequence!
        
        Parameters:
        -----------
        sequence : str
            DNA sequence
        feature_function : callable
            Function to convert sequence to features
        columns : list
            Feature column names
        
        Returns:
        --------
        float : Predicted score
        """
        # Generate features
        features = feature_function(sequence, columns)
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Assign cluster
        cluster_id = self._assign_cluster(sequence)
        
        # Predict using cluster-specific model
        prediction = self.cluster_models[cluster_id].predict(features)[0]
        
        return prediction
    
    def predict(self, X, sequences=None):
        """
        Predict scores using cluster-specific models.
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        sequences : list of str, optional
            DNA sequences (required for cluster assignment)
            If not provided, will try to extract from context
        
        Returns:
        --------
        np.ndarray : Predictions
        """
        # Handle single sample
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
            single_sample = True
        else:
            single_sample = False
        
        n_samples = X.shape[0]
        
        # Check if we have sequences
        if sequences is None:
            raise ValueError(
                "ClusterPredictor requires sequences for cluster assignment!\n"
                "Pass sequences as second argument:\n"
                "  model.predict(features, sequences=['ATCG...', ...])"
            )
        
        if len(sequences) != n_samples:
            raise ValueError(f"Mismatch: {n_samples} samples but {len(sequences)} sequences")
        
        # Assign clusters
        cluster_labels = self._assign_clusters(sequences)
        
        # Predict using cluster-specific models
        predictions = np.zeros(n_samples)
        
        for cluster_id in range(self.n_clusters):
            mask = (cluster_labels == cluster_id)
            if mask.sum() > 0:
                predictions[mask] = self.cluster_models[cluster_id].predict(X[mask])
        
        if single_sample:
            return predictions[0]
        return predictions


def test_cluster_predictor(results_path, test_sequence="ATCGATCGATCGATCGATCGATCGATCGAT"):
    """
    Test the ClusterPredictor on a single sequence.
    """
    print("\n" + "=" * 80)
    print("TESTING CLUSTER PREDICTOR")
    print("=" * 80)
    
    # Load predictor
    predictor = ClusterPredictor(results_path, verbose=True)
    
    # Create dummy features (must match training feature count)
    # You'll need to use your actual feature function
    print(f"\nTest sequence: {test_sequence}")
    
    # Assign cluster
    cluster_id = predictor._assign_cluster(test_sequence)
    print(f"Assigned to cluster: {cluster_id}")
    
    print("\n✅ ClusterPredictor loaded successfully!")
    print("=" * 80)
    
    return predictor


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) > 1:
        results_path = sys.argv[1]
        test_cluster_predictor(results_path)
    else:
        print("Usage: python cluster_predictor.py <path_to_results_folder>")
        print("\nExample:")
        print("  python cluster_predictor.py results/primase_BA_600_train_data/")
        print("\nOR:")
        print("  python cluster_predictor.py results/primase_BA_600_train_data/cluster_aware_training/")