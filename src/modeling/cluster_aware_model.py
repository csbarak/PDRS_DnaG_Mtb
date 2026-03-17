"""
Cluster-Aware Model Training and Prediction
Trains separate models for each cluster and makes ensemble predictions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import cdist
import xgboost as xgb
import pickle
from src.analysis.PCAAnalayzer import sequences_to_ohe_matrix


# ===== UTILITY FUNCTIONS =====

def assign_sequences_to_clusters(sequences, 
                                 kmer_results,
                                 encoding_method,
                                 kmeans_model,
                                 scaler=None,
                                 pca_model=None,
                                 verbose=True):
    """
    Assign sequences to clusters using the same encoding as training.
    
    Parameters:
    -----------
    sequences : array-like
        DNA sequences
    kmer_results : dict
        K-mer structure from training
    encoding_method : str
        'OHE', 'Fractions', 'Counts_MinMax', 'Counts_Standard', 'Counts_PCA'
    kmeans_model : sklearn.cluster.KMeans
        Fitted K-means model
    scaler : sklearn scaler, optional
        Scaler for normalization (if needed)
    pca_model : sklearn.decomposition.PCA, optional
        PCA model (only for Counts_PCA method)
    verbose : bool
        Print progress
    
    Returns:
    --------
    np.ndarray : Cluster assignments
    """    
    if verbose:
        print(f"Encoding {len(sequences)} sequences using {encoding_method}...")
    
    # ===== METHOD 1: OHE =====
    if encoding_method == 'OHE':
        X = sequences_to_ohe_matrix(sequences, verbose=False)
        
        if verbose:
            print(f"  OHE shape: {X.shape}")
    
    # ===== METHOD 2-5: K-mer based =====
    else:
        # Extract k-mer counts
        kmer_counts_list = []
        for k in [2, 3, 4]:
            if k in kmer_results['counts']:
                # Get training k-mer names
                training_kmers = kmer_results['counts'][k].columns.tolist()
                
                # Build k-mer count matrix for new sequences
                seq_kmer_counts = []
                for seq in sequences:
                    kmer_row = []
                    for kmer in training_kmers:
                        # Count occurrences
                        count = sum(1 for i in range(len(seq) - len(kmer) + 1)
                                   if seq[i:i+len(kmer)] == kmer)
                        kmer_row.append(count)
                    seq_kmer_counts.append(kmer_row)
                
                kmer_df = pd.DataFrame(seq_kmer_counts, columns=training_kmers)
                kmer_counts_list.append(kmer_df)
        
        X_counts = pd.concat(kmer_counts_list, axis=1).values
        
        if verbose:
            print(f"  K-mer counts shape: {X_counts.shape}")
        
        # Apply encoding-specific transformations
        if encoding_method == 'Fractions':
            # Convert to fractions
            total_counts = X_counts.sum(axis=1, keepdims=True)
            X = X_counts / (total_counts + 1e-10)
            
            if verbose:
                print(f"  Converted to fractions")
        
        elif encoding_method == 'Counts_MinMax':
            if scaler is None:
                raise ValueError("Scaler required for Counts_MinMax!")
            X = scaler.transform(X_counts)
            
            if verbose:
                print(f"  Applied MinMax normalization")
        
        elif encoding_method == 'Counts_Standard':
            if scaler is None:
                raise ValueError("Scaler required for Counts_Standard!")
            X = scaler.transform(X_counts)
            
            if verbose:
                print(f"  Applied Standard normalization")
        
        elif encoding_method == 'MI_Filtered':
            if scaler is None:
                raise ValueError("Scaler required for MI_Filtered!")
            X_counts_df = pd.concat(kmer_counts_list, axis=1)
            mi_cols = scaler.feature_names_in_
            X = scaler.transform(X_counts_df[mi_cols].values)

            if verbose:
                print(f"  Applied MI filtering ({len(mi_cols)} features) + MinMax normalization")

        elif encoding_method == 'Counts_PCA':
            if scaler is None or pca_model is None:
                raise ValueError("Both scaler and PCA required for Counts_PCA!")

            # First normalize
            X_norm = scaler.transform(X_counts)
            # Then PCA
            X = pca_model.transform(X_norm)

            if verbose:
                print(f"  Applied MinMax + PCA: {X.shape}")

        else:
            raise ValueError(f"Unknown encoding method: {encoding_method}")
    
    # ===== ASSIGN TO CLUSTERS =====
    cluster_labels = kmeans_model.predict(X)
    
    if verbose:
        print(f"✓ Assigned to {kmeans_model.n_clusters} clusters")
        # Show distribution
        for cluster_id in range(kmeans_model.n_clusters):
            n = (cluster_labels == cluster_id).sum()
            pct = 100 * n / len(sequences)
            print(f"  Cluster {cluster_id}: {n:4d} ({pct:5.1f}%)")
    
    return cluster_labels


# ===== MAIN CLASS =====

class ClusterAwareModel:
    """
    Trains and predicts using cluster-specific models.

    Two prediction modes:
    1. Hard assignment: Assign sequence to nearest cluster, use that model
    2. Soft assignment: Weighted average of all cluster models based on distance to centroids

    Supports multiple model types:
    - 'xgboost': XGBRegressor (default)
    - 'ebm': ExplainableBoostingRegressor (InterpretML)
    """

    def __init__(self, n_clusters=8, model_params=None, model_type='xgboost'):
        """
        Initialize cluster-aware model.

        Parameters:
        -----------
        n_clusters : int
            Number of clusters
        model_params : dict
            Model parameters (if None, uses defaults for the chosen model_type)
        model_type : str
            'xgboost' or 'ebm'
        """
        self.n_clusters = n_clusters
        self.cluster_models = {}
        self.cluster_stats = {}
        self.cluster_centroids = None
        self.model_type = model_type

        if model_params is None:
            self.model_params = self._default_params()
        else:
            self.model_params = model_params

    def _default_params(self):
        """Return default parameters for the chosen model type."""
        if self.model_type == 'ebm':
            return {
                'max_bins': 256,
                'interactions': 10,
                'outer_bags': 8,
                'inner_bags': 0,
                'learning_rate': 0.01,
                'max_rounds': 5000,
                'min_samples_leaf': 2,
                'max_leaves': 3,
            }
        else:  # xgboost
            return {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }

    def _create_model(self, params=None):
        """Create a model instance of the configured type."""
        p = params or self.model_params
        if self.model_type == 'ebm':
            from interpret.glassbox import ExplainableBoostingRegressor
            return ExplainableBoostingRegressor(**p)
        else:
            return xgb.XGBRegressor(**p)

    def fit(self, X_train, y_train, cluster_labels_train, 
            X_val=None, y_val=None, cluster_labels_val=None,
            verbose=True):
        """
        Train separate models for each cluster.
        """
        if verbose:
            print("=" * 80)
            print("CLUSTER-AWARE MODEL TRAINING")
            print("=" * 80)
        
        results = {}
        
        for cluster_id in range(self.n_clusters):
            if verbose:
                print(f"\n{'='*80}")
                print(f"Training model for Cluster {cluster_id}")
                print(f"{'='*80}")
            
            # Get cluster data
            mask_train = (cluster_labels_train == cluster_id)
            X_cluster_train = X_train[mask_train]
            y_cluster_train = y_train[mask_train]
            
            n_samples = mask_train.sum()
            
            if n_samples < 10:
                print(f"⚠️  WARNING: Only {n_samples} samples in cluster {cluster_id}, skipping...")
                continue
            
            # Train model
            model = self._create_model()
            model.fit(X_cluster_train, y_cluster_train)
            
            # Evaluate on training data
            y_pred_train = model.predict(X_cluster_train)
            train_r2 = r2_score(y_cluster_train, y_pred_train)
            train_mse = mean_squared_error(y_cluster_train, y_pred_train)
            train_mae = mean_absolute_error(y_cluster_train, y_pred_train)
            train_rmse = np.sqrt(train_mse)
            
            # ✅ Calculate MAPE (handling zeros)
            y_train_nonzero = y_cluster_train != 0
            if y_train_nonzero.sum() > 0:
                train_mape = np.mean(np.abs((y_cluster_train[y_train_nonzero] - y_pred_train[y_train_nonzero]) / y_cluster_train[y_train_nonzero])) * 100
            else:
                train_mape = np.nan
            
            results[cluster_id] = {
                'model': model,
                'n_train': n_samples,
                'train_r2': train_r2,
                'train_mse': train_mse,
                'train_rmse': train_rmse,
                'train_mae': train_mae,
                'train_mape': train_mape,
                'mean_score': y_cluster_train.mean(),
                'std_score': y_cluster_train.std()
            }
            
            if verbose:
                print(f"  Samples: {n_samples}")
                print(f"  Mean score: {y_cluster_train.mean():.3f} ± {y_cluster_train.std():.3f}")
                print(f"  Train R²:   {train_r2:.4f}")
                print(f"  Train RMSE: {train_rmse:.4f}")
                print(f"  Train MAE:  {train_mae:.4f}")
                if not np.isnan(train_mape):
                    print(f"  Train MAPE: {train_mape:.2f}%")
            
            # Evaluate on validation data if provided
            if X_val is not None and y_val is not None and cluster_labels_val is not None:
                mask_val = (cluster_labels_val == cluster_id)
                
                if mask_val.sum() > 0:
                    X_cluster_val = X_val[mask_val]
                    y_cluster_val = y_val[mask_val]
                    
                    y_pred_val = model.predict(X_cluster_val)
                    val_r2 = r2_score(y_cluster_val, y_pred_val)
                    val_mse = mean_squared_error(y_cluster_val, y_pred_val)
                    val_rmse = np.sqrt(val_mse)
                    val_mae = mean_absolute_error(y_cluster_val, y_pred_val)
                    
                    # ✅ Calculate MAPE for validation
                    y_val_nonzero = y_cluster_val != 0
                    if y_val_nonzero.sum() > 0:
                        val_mape = np.mean(np.abs((y_cluster_val[y_val_nonzero] - y_pred_val[y_val_nonzero]) / y_cluster_val[y_val_nonzero])) * 100
                    else:
                        val_mape = np.nan
                    
                    results[cluster_id]['n_val'] = mask_val.sum()
                    results[cluster_id]['val_r2'] = val_r2
                    results[cluster_id]['val_mse'] = val_mse
                    results[cluster_id]['val_rmse'] = val_rmse
                    results[cluster_id]['val_mae'] = val_mae
                    results[cluster_id]['val_mape'] = val_mape
                    
                    if verbose:
                        print(f"  Val samples: {mask_val.sum()}")
                        print(f"  Val R²:   {val_r2:.4f}")
                        print(f"  Val RMSE: {val_rmse:.4f}")
                        print(f"  Val MAE:  {val_mae:.4f}")
                        if not np.isnan(val_mape):
                            print(f"  Val MAPE: {val_mape:.2f}%")
            
            # Store model
            self.cluster_models[cluster_id] = model
            self.cluster_stats[cluster_id] = {
                'n_samples': n_samples,
                'mean_score': y_cluster_train.mean(),
                'std_score': y_cluster_train.std(),
                'train_r2': train_r2
            }
        
        if verbose:
            print("\n" + "=" * 80)
            print("TRAINING SUMMARY")
            print("=" * 80)
            
            # Calculate weighted average metrics
            total_samples = sum([r['n_train'] for r in results.values()])
            
            # Weighted averages for training
            avg_train_r2 = sum([r['train_r2'] * r['n_train'] for r in results.values()]) / total_samples
            avg_train_mse = sum([r['train_mse'] * r['n_train'] for r in results.values()]) / total_samples
            avg_train_rmse = np.sqrt(avg_train_mse)
            avg_train_mae = sum([r['train_mae'] * r['n_train'] for r in results.values()]) / total_samples
            
            # MAPE (only from clusters where it's not NaN)
            mape_results = [r for r in results.values() if not np.isnan(r.get('train_mape', np.nan))]
            if mape_results:
                total_mape_samples = sum([r['n_train'] for r in mape_results])
                avg_train_mape = sum([r['train_mape'] * r['n_train'] for r in mape_results]) / total_mape_samples
            else:
                avg_train_mape = np.nan
            
            print(f"Total samples: {total_samples}")
            print(f"\nWeighted Training Metrics:")
            print(f"  R²:   {avg_train_r2:.4f}")
            print(f"  RMSE: {avg_train_rmse:.4f}")
            print(f"  MAE:  {avg_train_mae:.4f}")
            if not np.isnan(avg_train_mape):
                print(f"  MAPE: {avg_train_mape:.2f}%")
            
            # Validation metrics (if available)
            if results and 'val_r2' in list(results.values())[0]:
                total_val = sum([r.get('n_val', 0) for r in results.values()])
                if total_val > 0:
                    avg_val_r2 = sum([r.get('val_r2', 0) * r.get('n_val', 0) for r in results.values()]) / total_val
                    avg_val_mse = sum([r.get('val_mse', 0) * r.get('n_val', 0) for r in results.values()]) / total_val
                    avg_val_rmse = np.sqrt(avg_val_mse)
                    avg_val_mae = sum([r.get('val_mae', 0) * r.get('n_val', 0) for r in results.values()]) / total_val
                    
                    # MAPE for validation (only from clusters where it's not NaN)
                    val_mape_results = [r for r in results.values() if not np.isnan(r.get('val_mape', np.nan))]
                    if val_mape_results:
                        total_val_mape_samples = sum([r.get('n_val', 0) for r in val_mape_results])
                        if total_val_mape_samples > 0:
                            avg_val_mape = sum([r.get('val_mape', 0) * r.get('n_val', 0) for r in val_mape_results]) / total_val_mape_samples
                        else:
                            avg_val_mape = np.nan
                    else:
                        avg_val_mape = np.nan
                    
                    print(f"\nWeighted Validation Metrics:")
                    print(f"  R²:   {avg_val_r2:.4f}")
                    print(f"  RMSE: {avg_val_rmse:.4f}")
                    print(f"  MAE:  {avg_val_mae:.4f}")
                    if not np.isnan(avg_val_mape):
                        print(f"  MAPE: {avg_val_mape:.2f}%")
        
        return results
    
    def compute_cluster_centroids(self, X_train, cluster_labels_train):
        """
        Compute cluster centroids in encoding space for soft assignment.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training features (already encoded: OHE/Fractions/etc.)
        cluster_labels_train : np.ndarray
            Cluster assignments
        """
        # Compute centroids directly in encoding space
        self.cluster_centroids = {}
        
        for cluster_id in range(self.n_clusters):
            mask = (cluster_labels_train == cluster_id)
            if mask.sum() > 0:
                # Mean of all features in cluster
                self.cluster_centroids[cluster_id] = X_train[mask].mean(axis=0)
        
        print(f"✓ Computed centroids for {len(self.cluster_centroids)} clusters")
        print(f"  Centroid dimensionality: {X_train.shape[1]}")
    
    def assign_to_clusters(self, X_test):
        """
        Assign test sequences to clusters using nearest centroid.
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test features (same encoding as training!)
        
        Returns:
        --------
        np.ndarray : Cluster assignments (hard)
        """
        if self.cluster_centroids is None:
            raise ValueError("Must call compute_cluster_centroids() first!")
        
        # Direct distance in encoding space
        centroids_array = np.array([
            self.cluster_centroids[i] 
            for i in sorted(self.cluster_centroids.keys())
        ])
        
        # Compute distances to all centroids
        distances = cdist(X_test, centroids_array, metric='euclidean')
        
        # Assign to nearest
        cluster_assignments = np.argmin(distances, axis=1)
        
        return cluster_assignments
    
    def compute_soft_assignments(self, X_test, temperature=1.0):
        """
        Compute soft cluster assignments using distances to centroids.
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test features (same encoding as training!)
        temperature : float
            Temperature for softmax (lower = harder assignments)
        
        Returns:
        --------
        np.ndarray : Soft assignments, shape (n_samples, n_clusters)
        """
        if self.cluster_centroids is None:
            raise ValueError("Must call compute_cluster_centroids() first!")
        
        # Direct distance in encoding space
        centroids_array = np.array([
            self.cluster_centroids[i] 
            for i in sorted(self.cluster_centroids.keys())
        ])
        
        # Compute distances to all centroids
        distances = cdist(X_test, centroids_array, metric='euclidean')
        
        # Convert distances to probabilities using softmax
        # Negative distances because closer = higher probability
        similarities = -distances / temperature
        exp_sim = np.exp(similarities - np.max(similarities, axis=1, keepdims=True))  # Numerical stability
        soft_assignments = exp_sim / np.sum(exp_sim, axis=1, keepdims=True)
        
        return soft_assignments
    
    def predict_hard(self, X_test, cluster_assignments=None):
        """
        Predict using hard cluster assignments.
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test features
        cluster_assignments : np.ndarray, optional
            Pre-computed cluster assignments (if None, will compute)
        
        Returns:
        --------
        np.ndarray : Predictions
        """
        if cluster_assignments is None:
            cluster_assignments = self.assign_to_clusters(X_test)
        
        predictions = np.zeros(len(X_test))
        
        for cluster_id in range(self.n_clusters):
            mask = (cluster_assignments == cluster_id)
            
            if mask.sum() > 0:
                if cluster_id in self.cluster_models:
                    predictions[mask] = self.cluster_models[cluster_id].predict(X_test[mask])
                else:
                    # Fallback: use closest available cluster model
                    available_clusters = list(self.cluster_models.keys())
                    fallback_cluster = available_clusters[0]
                    print(f"⚠️  Warning: No model for cluster {cluster_id}, using cluster {fallback_cluster}")
                    predictions[mask] = self.cluster_models[fallback_cluster].predict(X_test[mask])
        
        return predictions
    
    def predict_soft(self, X_test, soft_assignments=None, temperature=1.0):
        """
        Predict using soft cluster assignments (weighted ensemble).
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test features
        soft_assignments : np.ndarray, optional
            Pre-computed soft assignments (if None, will compute)
        temperature : float
            Temperature for softmax
        
        Returns:
        --------
        np.ndarray : Predictions
        """
        if soft_assignments is None:
            soft_assignments = self.compute_soft_assignments(X_test, temperature=temperature)
        
        # Get predictions from all cluster models
        all_predictions = np.zeros((len(X_test), self.n_clusters))
        
        for cluster_id in range(self.n_clusters):
            if cluster_id in self.cluster_models:
                all_predictions[:, cluster_id] = self.cluster_models[cluster_id].predict(X_test)
            else:
                # If cluster model doesn't exist, use mean of available models
                available_preds = [self.cluster_models[c].predict(X_test) 
                                  for c in self.cluster_models.keys()]
                all_predictions[:, cluster_id] = np.mean(available_preds, axis=0)
        
        # Weighted average using soft assignments
        predictions = np.sum(all_predictions * soft_assignments, axis=1)
        
        return predictions

    def fit_with_hyperparameter_tuning(self, X_train, y_train, cluster_labels_train,
                                    X_val=None, y_val=None, cluster_labels_val=None,
                                    param_grid=None,
                                    calibration_split=0.2,
                                    cv_folds=3,
                                    verbose=True):
        """
        Train cluster models with hyperparameter tuning.
        
        For EACH cluster:
        1. Split training data → inner_train (80%) + inner_calibration (20%)
        2. GridSearch on inner_train with CV
        3. Evaluate candidates on inner_calibration
        4. Select best hyperparameters based on calibration performance
        5. Retrain on full training data (inner_train + inner_calibration)
        6. Final evaluation on validation set (completely untouched!)
        
        Parameters:
        -----------
        X_train, y_train, cluster_labels_train : training data for each cluster
        X_val, y_val, cluster_labels_val : validation data (ONLY for final evaluation!)
        param_grid : dict, hyperparameter grid to search
        calibration_split : float, fraction of training data for calibration (default 0.2)
        cv_folds : int, number of CV folds for GridSearch (default 3)
        verbose : bool
        
        Returns:
        --------
        dict : Training results for each cluster
        """
        from sklearn.model_selection import train_test_split, GridSearchCV
        
        if param_grid is None:
            # Default parameter grid (conservative for small clusters)
            param_grid = {
                'n_estimators': [20, 40, 60],
                'max_depth': [2, 3],
                'learning_rate': [0.03, 0.05],
                'min_child_weight': [10, 15],
                'subsample': [0.6, 0.8],
                'colsample_bytree': [0.6, 0.8],
                'reg_alpha': [0.1, 0.5],
                'reg_lambda': [1.0, 2.0]
            }
        
        if verbose:
            print("=" * 80)
            print("CLUSTER-AWARE MODEL TRAINING WITH HYPERPARAMETER TUNING")
            print("=" * 80)
            print(f"Strategy: Split each cluster → {int((1-calibration_split)*100)}% train / {int(calibration_split*100)}% calibration")
            print(f"GridSearch CV folds: {cv_folds}")
        
        results = {}
        best_params_per_cluster = {}
        
        for cluster_id in range(self.n_clusters):
            if verbose:
                print(f"\n{'='*80}")
                print(f"Cluster {cluster_id}")
                print(f"{'='*80}")
            
            # ===== STEP 1: Get cluster training data =====
            mask_train = (cluster_labels_train == cluster_id)
            X_cluster_full = X_train[mask_train]
            y_cluster_full = y_train[mask_train]
            
            n_samples = mask_train.sum()
            
            if n_samples < 30:
                print(f"⚠️  WARNING: Only {n_samples} samples, skipping hyperparameter search...")
                print(f"           Using default params instead.")

                # Use default params
                model = self._create_model()
                model.fit(X_cluster_full, y_cluster_full)
                
                # Store with default params
                self.cluster_models[cluster_id] = model
                best_params_per_cluster[cluster_id] = self.model_params
                
                # Basic results
                y_pred_train = model.predict(X_cluster_full)
                results[cluster_id] = {
                    'model': model,
                    'best_params': self.model_params,
                    'n_train': n_samples,
                    'train_r2': r2_score(y_cluster_full, y_pred_train),
                    'mean_score': y_cluster_full.mean(),
                    'std_score': y_cluster_full.std()
                }
                continue
            
            if verbose:
                print(f"Total samples: {n_samples}")
            
            # ===== STEP 2: Split → inner_train + inner_calibration =====
            X_inner_train, X_inner_calib, y_inner_train, y_inner_calib = train_test_split(
                X_cluster_full, y_cluster_full,
                test_size=calibration_split,
                random_state=42,
                stratify=None  # Can't stratify regression
            )
            
            if verbose:
                print(f"  Split:")
                print(f"    Inner train:       {len(X_inner_train)} samples ({100*(1-calibration_split):.0f}%)")
                print(f"    Inner calibration: {len(X_inner_calib)} samples ({100*calibration_split:.0f}%)")
            
            # ===== STEP 3: GridSearch on inner_train =====
            if verbose:
                print(f"\n  🔍 Searching hyperparameters...")
            
            base_model = self._create_model()

            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                scoring='r2',
                cv=cv_folds,
                n_jobs=-1,
                verbose=0,
                error_score='raise'
            )
            
            grid_search.fit(X_inner_train, y_inner_train)
            
            best_params = grid_search.best_params_
            best_params_per_cluster[cluster_id] = best_params
            
            if verbose:
                print(f"  ✓ Best params (from GridSearch CV):")
                for param, value in best_params.items():
                    print(f"      {param}: {value}")
            
            # ===== STEP 4: Evaluate on inner_calibration =====
            y_pred_calib = grid_search.predict(X_inner_calib)
            calib_r2 = r2_score(y_inner_calib, y_pred_calib)
            calib_mae = mean_absolute_error(y_inner_calib, y_pred_calib)
            calib_mse = mean_squared_error(y_inner_calib, y_pred_calib)
            calib_rmse = np.sqrt(calib_mse)
            
            # MAPE
            y_calib_nonzero = y_inner_calib != 0
            if y_calib_nonzero.sum() > 0:
                calib_mape = np.mean(np.abs((y_inner_calib[y_calib_nonzero] - y_pred_calib[y_calib_nonzero]) / y_inner_calib[y_calib_nonzero])) * 100
            else:
                calib_mape = np.nan
            
            if verbose:
                print(f"\n  📊 Calibration Performance:")
                print(f"      R²:   {calib_r2:.4f}")
                print(f"      RMSE: {calib_rmse:.4f}")
                print(f"      MAE:  {calib_mae:.4f}")
                if not np.isnan(calib_mape):
                    print(f"      MAPE: {calib_mape:.2f}%")
            
            # ===== STEP 5: Retrain on FULL cluster training data =====
            if verbose:
                print(f"\n  🔄 Retraining on full cluster data ({n_samples} samples)...")
            
            final_model = self._create_model(params=best_params)
            final_model.fit(X_cluster_full, y_cluster_full)
            
            # Evaluate on full training
            y_pred_train_full = final_model.predict(X_cluster_full)
            train_r2 = r2_score(y_cluster_full, y_pred_train_full)
            train_mse = mean_squared_error(y_cluster_full, y_pred_train_full)
            train_mae = mean_absolute_error(y_cluster_full, y_pred_train_full)
            train_rmse = np.sqrt(train_mse)
            
            # MAPE
            y_train_nonzero = y_cluster_full != 0
            if y_train_nonzero.sum() > 0:
                train_mape = np.mean(np.abs((y_cluster_full[y_train_nonzero] - y_pred_train_full[y_train_nonzero]) / y_cluster_full[y_train_nonzero])) * 100
            else:
                train_mape = np.nan
            
            results[cluster_id] = {
                'model': final_model,
                'best_params': best_params,
                'n_train': n_samples,
                'n_inner_train': len(X_inner_train),
                'n_inner_calib': len(X_inner_calib),
                'calib_r2': calib_r2,
                'calib_rmse': calib_rmse,
                'calib_mae': calib_mae,
                'calib_mape': calib_mape,
                'train_r2': train_r2,
                'train_mse': train_mse,
                'train_rmse': train_rmse,
                'train_mae': train_mae,
                'train_mape': train_mape,
                'mean_score': y_cluster_full.mean(),
                'std_score': y_cluster_full.std()
            }
            
            if verbose:
                print(f"  📈 Final Training Performance:")
                print(f"      R²:   {train_r2:.4f}")
                print(f"      RMSE: {train_rmse:.4f}")
                print(f"      MAE:  {train_mae:.4f}")
                if not np.isnan(train_mape):
                    print(f"      MAPE: {train_mape:.2f}%")
            
            # ===== STEP 6: Evaluate on VALIDATION (untouched!) =====
            if X_val is not None and y_val is not None and cluster_labels_val is not None:
                mask_val = (cluster_labels_val == cluster_id)
                
                if mask_val.sum() > 0:
                    X_cluster_val = X_val[mask_val]
                    y_cluster_val = y_val[mask_val]
                    
                    y_pred_val = final_model.predict(X_cluster_val)
                    val_r2 = r2_score(y_cluster_val, y_pred_val)
                    val_mse = mean_squared_error(y_cluster_val, y_pred_val)
                    val_rmse = np.sqrt(val_mse)
                    val_mae = mean_absolute_error(y_cluster_val, y_pred_val)
                    
                    # MAPE
                    y_val_nonzero = y_cluster_val != 0
                    if y_val_nonzero.sum() > 0:
                        val_mape = np.mean(np.abs((y_cluster_val[y_val_nonzero] - y_pred_val[y_val_nonzero]) / y_cluster_val[y_val_nonzero])) * 100
                    else:
                        val_mape = np.nan
                    
                    results[cluster_id]['n_val'] = mask_val.sum()
                    results[cluster_id]['val_r2'] = val_r2
                    results[cluster_id]['val_mse'] = val_mse
                    results[cluster_id]['val_rmse'] = val_rmse
                    results[cluster_id]['val_mae'] = val_mae
                    results[cluster_id]['val_mape'] = val_mape
                    
                    if verbose:
                        print(f"  ✅ Validation Performance (FINAL - untouched!):")
                        print(f"      Samples: {mask_val.sum()}")
                        print(f"      R²:   {val_r2:.4f}")
                        print(f"      RMSE: {val_rmse:.4f}")
                        print(f"      MAE:  {val_mae:.4f}")
                        if not np.isnan(val_mape):
                            print(f"      MAPE: {val_mape:.2f}%")
                        
                        # Show train-val gap
                        gap = train_r2 - val_r2
                        print(f"      Train-Val Gap: {gap:.4f}")
            
            # Store model
            self.cluster_models[cluster_id] = final_model
            self.cluster_stats[cluster_id] = {
                'n_samples': n_samples,
                'mean_score': y_cluster_full.mean(),
                'std_score': y_cluster_full.std(),
                'train_r2': train_r2,
                'best_params': best_params
            }
        
        # ===== SUMMARY =====


        if verbose:
            print("\n" + "=" * 80)
            print("TRAINING SUMMARY")
            print("=" * 80)
            
            total_samples = sum([r['n_train'] for r in results.values()])
            
            # Weighted averages for training
            avg_train_r2 = sum([r['train_r2'] * r['n_train'] for r in results.values()]) / total_samples
            avg_train_mse = sum([r['train_mse'] * r['n_train'] for r in results.values()]) / total_samples
            avg_train_rmse = np.sqrt(avg_train_mse)
            avg_train_mae = sum([r['train_mae'] * r['n_train'] for r in results.values()]) / total_samples
            
            print(f"Total samples: {total_samples}")
            print(f"\nWeighted Training Metrics:")
            print(f"  R²:   {avg_train_r2:.4f}")
            print(f"  RMSE: {avg_train_rmse:.4f}")
            print(f"  MAE:  {avg_train_mae:.4f}")
            
            # Validation metrics
            if results and 'val_r2' in list(results.values())[0]:
                total_val = sum([r.get('n_val', 0) for r in results.values()])
                if total_val > 0:
                    avg_val_r2 = sum([r.get('val_r2', 0) * r.get('n_val', 0) for r in results.values()]) / total_val
                    avg_val_mse = sum([r.get('val_mse', 0) * r.get('n_val', 0) for r in results.values()]) / total_val
                    avg_val_rmse = np.sqrt(avg_val_mse)
                    avg_val_mae = sum([r.get('val_mae', 0) * r.get('n_val', 0) for r in results.values()]) / total_val
                    
                    print(f"\nWeighted Validation Metrics:")
                    print(f"  R²:   {avg_val_r2:.4f}")
                    print(f"  RMSE: {avg_val_rmse:.4f}")
                    print(f"  MAE:  {avg_val_mae:.4f}")
                    
                    gap = avg_train_r2 - avg_val_r2
                    print(f"\n📊 Overall Train-Val Gap: {gap:.4f}")
                    if gap < 0.10:
                        print("   ✅ Good generalization!")
                    elif gap < 0.20:
                        print("   ⚠️  Some overfitting")
                    else:
                        print("   🚨 Significant overfitting!")
            
            print(f"\n📋 Best Parameters Summary:")
            for cid in sorted(best_params_per_cluster.keys()):
                params = best_params_per_cluster[cid]
                print(f"  Cluster {cid}: n_est={params.get('n_estimators')}, "
                    f"depth={params.get('max_depth')}, lr={params.get('learning_rate'):.3f}")
        
        return results

    def _param_grid_combinations(self, param_grid):
        """Helper to count parameter combinations."""
        from itertools import product
        keys = param_grid.keys()
        values = param_grid.values()
        return [dict(zip(keys, v)) for v in product(*values)]
    
    def fit_with_optuna(self, X_train, y_train, cluster_labels_train,
                        X_val=None, y_val=None, cluster_labels_val=None,
                        n_trials=30, verbose=True):
        """
        Train cluster models with per-cluster Optuna Bayesian optimization.
        Supports both XGBoost and EBM model types.
        """
        import optuna
        from sklearn.model_selection import cross_val_score
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        if verbose:
            print("=" * 80)
            print(f"CLUSTER-AWARE OPTUNA TUNING ({self.model_type.upper()}, {n_trials} trials/cluster)")
            print("=" * 80)

        results = {}
        best_params_per_cluster = {}

        for cluster_id in range(self.n_clusters):
            if verbose:
                print(f"\n{'='*80}")
                print(f"Cluster {cluster_id}")
                print(f"{'='*80}")

            mask_train = (cluster_labels_train == cluster_id)
            X_cluster = X_train[mask_train]
            y_cluster = y_train[mask_train]
            n_samples = mask_train.sum()

            if n_samples < 30:
                if verbose:
                    print(f"  Only {n_samples} samples, using defaults")
                model = self._create_model()
                model.fit(X_cluster, y_cluster)
                self.cluster_models[cluster_id] = model
                self.cluster_stats[cluster_id] = {
                    'n_samples': n_samples,
                    'mean_score': y_cluster.mean(),
                    'std_score': y_cluster.std(),
                    'best_params': self.model_params,
                }
                results[cluster_id] = {'model': model, 'n_train': n_samples,
                                        'best_params': self.model_params}
                continue

            # Define Optuna objective
            def objective(trial):
                if self.model_type == 'ebm':
                    from interpret.glassbox import ExplainableBoostingRegressor
                    params = {
                        'max_bins': trial.suggest_int('max_bins', 128, 512),
                        'interactions': trial.suggest_int('interactions', 5, 30),
                        'outer_bags': trial.suggest_int('outer_bags', 4, 16),
                        'inner_bags': trial.suggest_int('inner_bags', 0, 4),
                        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
                        'max_rounds': trial.suggest_int('max_rounds', 1000, 5000),
                        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 2, 10),
                        'max_leaves': trial.suggest_int('max_leaves', 2, 5),
                    }
                    model = ExplainableBoostingRegressor(**params)
                else:
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 600),
                        'max_depth': trial.suggest_int('max_depth', 3, 10),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
                        'gamma': trial.suggest_float('gamma', 1e-4, 1.0, log=True),
                        'reg_alpha': trial.suggest_float('reg_alpha', 0.01, 5.0, log=True),
                        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 5.0, log=True),
                        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                        'random_state': 42,
                    }
                    model = xgb.XGBRegressor(**params)

                cv_scores = cross_val_score(model, X_cluster, y_cluster,
                                            cv=3, scoring='r2', n_jobs=-1)
                return cv_scores.mean()

            # Run Optuna
            study = optuna.create_study(direction='maximize')
            study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)

            best_params = study.best_params
            best_cv_r2 = study.best_value
            best_params_per_cluster[cluster_id] = best_params

            if verbose:
                print(f"  Best CV R²: {best_cv_r2:.4f}")
                print(f"  Best params: { {k: round(v,4) if isinstance(v,float) else v for k,v in best_params.items()} }")

            # Retrain on full cluster data with best params
            final_model = self._create_model(params=best_params)
            final_model.fit(X_cluster, y_cluster)

            y_pred_train = final_model.predict(X_cluster)
            train_r2 = r2_score(y_cluster, y_pred_train)
            train_rmse = np.sqrt(mean_squared_error(y_cluster, y_pred_train))

            results[cluster_id] = {
                'model': final_model,
                'best_params': best_params,
                'best_cv_r2': best_cv_r2,
                'n_train': n_samples,
                'train_r2': train_r2,
                'train_rmse': train_rmse,
                'mean_score': y_cluster.mean(),
                'std_score': y_cluster.std(),
            }

            # Evaluate on validation
            if X_val is not None and y_val is not None and cluster_labels_val is not None:
                mask_val = (cluster_labels_val == cluster_id)
                if mask_val.sum() > 0:
                    y_pred_val = final_model.predict(X_val[mask_val])
                    val_r2 = r2_score(y_val[mask_val], y_pred_val)
                    val_rmse = np.sqrt(mean_squared_error(y_val[mask_val], y_pred_val))
                    results[cluster_id]['val_r2'] = val_r2
                    results[cluster_id]['val_rmse'] = val_rmse
                    results[cluster_id]['n_val'] = mask_val.sum()

                    if verbose:
                        print(f"  Train R²: {train_r2:.4f}, Val R²: {val_r2:.4f}, Gap: {train_r2-val_r2:.4f}")

            self.cluster_models[cluster_id] = final_model
            self.cluster_stats[cluster_id] = {
                'n_samples': n_samples,
                'mean_score': y_cluster.mean(),
                'std_score': y_cluster.std(),
                'train_r2': train_r2,
                'best_params': best_params,
            }

        return results

    def save(self, output_dir):
        """Save all cluster models."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save individual cluster models
        for cluster_id, model in self.cluster_models.items():
            model_path = os.path.join(output_dir, f'cluster_{cluster_id}_model.pkl')
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        
        # Save cluster stats and centroids
        stats_path = os.path.join(output_dir, 'cluster_stats.pkl')
        with open(stats_path, 'wb') as f:
            pickle.dump({
                'cluster_stats': self.cluster_stats,
                'cluster_centroids': self.cluster_centroids,
                'n_clusters': self.n_clusters
            }, f)
        
        print(f"✓ Saved {len(self.cluster_models)} cluster models to {output_dir}")
    
    def load(self, output_dir):
        """Load all cluster models."""
        # Load cluster models
        self.cluster_models = {}
        for cluster_id in range(self.n_clusters):
            model_path = os.path.join(output_dir, f'cluster_{cluster_id}_model.pkl')
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.cluster_models[cluster_id] = pickle.load(f)
        
        # Load stats and centroids
        stats_path = os.path.join(output_dir, 'cluster_stats.pkl')
        if os.path.exists(stats_path):
            with open(stats_path, 'rb') as f:
                data = pickle.load(f)
                self.cluster_stats = data['cluster_stats']
                self.cluster_centroids = data['cluster_centroids']
                self.n_clusters = data['n_clusters']
        
        print(f"✓ Loaded {len(self.cluster_models)} cluster models from {output_dir}")


# ===== EVALUATOR CLASS =====

class ClusterAwareEvaluator:
    """
    Evaluate and compare global vs cluster-aware models.
    """
    


    @staticmethod
    def plot_improvement_comparison(y_val, y_pred_before, y_pred_after, 
                                    cluster_labels_val, output_path,
                                    r2_before, r2_after):
        """
        Compare cluster-aware performance BEFORE vs AFTER improvements.
        Creates 6-panel visualization for per-cluster comparison.
        """
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        from scipy.stats import kendalltau
        
        unique_clusters = np.unique(cluster_labels_val)
        n_clusters = len(unique_clusters)
        
        # Calculate metrics per cluster
        metrics = {
            'r2_before': [],
            'r2_after': [],
            'rmse_before': [],
            'rmse_after': [],
            'mae_before': [],
            'mae_after': [],
            'mape_before': [],
            'mape_after': [],
            'kendall_before': [],
            'kendall_after': []
        }
        
        for cluster_id in unique_clusters:
            mask = cluster_labels_val == cluster_id
            
            # R²
            metrics['r2_before'].append(r2_score(y_val[mask], y_pred_before[mask]))
            metrics['r2_after'].append(r2_score(y_val[mask], y_pred_after[mask]))
            
            # RMSE
            metrics['rmse_before'].append(np.sqrt(mean_squared_error(y_val[mask], y_pred_before[mask])))
            metrics['rmse_after'].append(np.sqrt(mean_squared_error(y_val[mask], y_pred_after[mask])))
            
            # MAE
            metrics['mae_before'].append(mean_absolute_error(y_val[mask], y_pred_before[mask]))
            metrics['mae_after'].append(mean_absolute_error(y_val[mask], y_pred_after[mask]))
            
            # MAPE
            y_true_cluster = y_val[mask]
            y_pred_before_cluster = y_pred_before[mask]
            y_pred_after_cluster = y_pred_after[mask]
            
            nonzero = y_true_cluster != 0
            if nonzero.sum() > 0:
                mape_before = np.mean(np.abs((y_true_cluster[nonzero] - y_pred_before_cluster[nonzero]) / y_true_cluster[nonzero])) * 100
                mape_after = np.mean(np.abs((y_true_cluster[nonzero] - y_pred_after_cluster[nonzero]) / y_true_cluster[nonzero])) * 100
            else:
                mape_before = np.nan
                mape_after = np.nan
            
            metrics['mape_before'].append(mape_before)
            metrics['mape_after'].append(mape_after)
            
            # Kendall's Tau
            tau_before, _ = kendalltau(y_true_cluster, y_pred_before_cluster)
            tau_after, _ = kendalltau(y_true_cluster, y_pred_after_cluster)
            metrics['kendall_before'].append(tau_before)
            metrics['kendall_after'].append(tau_after)
        
        # Create figure with 2x3 subplots
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        x = np.arange(n_clusters)
        width = 0.35
        
        # Plot 1: R² per cluster
        ax = axes[0, 0]
        bars1 = ax.bar(x - width/2, metrics['r2_before'], width, 
                    label='Before Improvement', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, metrics['r2_after'], width,
                    label='After Improvement', color='limegreen', alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('R²', fontsize=12, fontweight='bold')
        ax.set_title('R² by Cluster - Before vs After', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'C{i}' for i in unique_clusters])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        # Plot 2: RMSE per cluster
        ax = axes[0, 1]
        bars1 = ax.bar(x - width/2, metrics['rmse_before'], width,
                    label='Before Improvement', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, metrics['rmse_after'], width,
                    label='After Improvement', color='limegreen', alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('RMSE', fontsize=12, fontweight='bold')
        ax.set_title('RMSE by Cluster (lower is better)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'C{i}' for i in unique_clusters])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=8)
        
        # Plot 3: MAE per cluster
        ax = axes[0, 2]
        bars1 = ax.bar(x - width/2, metrics['mae_before'], width,
                    label='Before Improvement', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, metrics['mae_after'], width,
                    label='After Improvement', color='limegreen', alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('MAE', fontsize=12, fontweight='bold')
        ax.set_title('MAE by Cluster (lower is better)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'C{i}' for i in unique_clusters])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=8)
        
        # Plot 4: MAPE per cluster
        ax = axes[1, 0]
        valid_idx = ~(np.isnan(metrics['mape_before']) | np.isnan(metrics['mape_after']))
        x_valid = x[valid_idx]
        
        if valid_idx.sum() > 0:
            bars1 = ax.bar(x_valid - width/2, np.array(metrics['mape_before'])[valid_idx], width,
                        label='Before Improvement', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
            bars2 = ax.bar(x_valid + width/2, np.array(metrics['mape_after'])[valid_idx], width,
                        label='After Improvement', color='limegreen', alpha=0.8, edgecolor='black', linewidth=1.2)
            
            ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
            ax.set_ylabel('MAPE (%)', fontsize=12, fontweight='bold')
            ax.set_title('MAPE by Cluster (lower is better)', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([f'C{i}' for i in unique_clusters])
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
            
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
        else:
            ax.text(0.5, 0.5, 'No valid MAPE data', 
                transform=ax.transAxes, ha='center', va='center', fontsize=14)
        
        # Plot 5: Kendall's Tau per cluster
        ax = axes[1, 1]
        bars1 = ax.bar(x - width/2, metrics['kendall_before'], width,
                    label='Before Improvement', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, metrics['kendall_after'], width,
                    label='After Improvement', color='limegreen', alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel("Kendall's τ", fontsize=12, fontweight='bold')
        ax.set_title("Kendall's Tau by Cluster (higher is better)", fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'C{i}' for i in unique_clusters])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        # Plot 6: Improvement delta (R²)
        ax = axes[1, 2]
        r2_delta = [after - before for before, after in zip(metrics['r2_before'], metrics['r2_after'])]
        colors = ['green' if d > 0 else 'red' for d in r2_delta]
        
        bars = ax.bar(x, r2_delta, color=colors, alpha=0.7, edgecolor='black', linewidth=1.2)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('R² Improvement', fontsize=12, fontweight='bold')
        ax.set_title('R² Change per Cluster', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'C{i}' for i in unique_clusters])
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, delta in zip(bars, r2_delta):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{delta:+.4f}', ha='center', va='bottom' if height > 0 else 'top',
                fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        
        path = os.path.join(output_path, 'improvement_comparison_per_cluster.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close()

    @staticmethod
    def plot_improvement_comparison(y_val, y_pred_before, y_pred_after, 
                                    cluster_labels_val, output_path,
                                    r2_before, r2_after,
                                    per_cluster_before, per_cluster_after):
        """
        Plot per-cluster comparison: GLOBAL vs IMPROVED.
        
        Args:
            y_val: True values
            y_pred_before: Predictions from GLOBAL model
            y_pred_after: Predictions from IMPROVED cluster-aware model
            cluster_labels_val: Cluster assignments
            output_path: Where to save
            r2_before: Overall R² for global model
            r2_after: Overall R² for improved model
            per_cluster_before: Dict of global metrics per cluster
            per_cluster_after: Dict of improved metrics per cluster
        """        
        unique_clusters = np.unique(cluster_labels_val)
        n_clusters = len(unique_clusters)
        
        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        axes = axes.flatten()
        
        # Prepare data
        cluster_ids = []
        r2_global = []
        r2_improved = []
        rmse_global = []
        rmse_improved = []
        mae_global = []
        mae_improved = []
        mape_global = []
        mape_improved = []
        tau_global = []
        tau_improved = []
        
        for cid in sorted(unique_clusters):
            cluster_ids.append(f"C{cid}")
            
            # From pre-calculated metrics
            r2_global.append(per_cluster_before[cid]['r2'])
            r2_improved.append(per_cluster_after[cid]['r2'])
            
            rmse_global.append(per_cluster_before[cid]['rmse'])
            rmse_improved.append(per_cluster_after[cid]['rmse'])
            
            mae_global.append(per_cluster_before[cid]['mae'])
            mae_improved.append(per_cluster_after[cid]['mae'])
            
            mape_global.append(per_cluster_before[cid]['mape'])
            mape_improved.append(per_cluster_after[cid]['mape'])
            
            tau_global.append(per_cluster_before[cid]['kendall_tau'])
            tau_improved.append(per_cluster_after[cid]['kendall_tau'])
        
        # Plot 1: R² by Cluster
        ax = axes[0]
        x = np.arange(len(cluster_ids))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, r2_global, width, label='Global Model', 
                    color='steelblue', alpha=0.7, edgecolor='black')
        bars2 = ax.bar(x + width/2, r2_improved, width, label='Cluster-Aware Improved', 
                    color='limegreen', alpha=0.7, edgecolor='black')
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('R²', fontsize=12, fontweight='bold')
        ax.set_title('R² by Cluster - Global vs Improved', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(cluster_ids)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Plot 2: RMSE by Cluster
        ax = axes[1]
        
        bars1 = ax.bar(x - width/2, rmse_global, width, label='Global Model', 
                    color='steelblue', alpha=0.7, edgecolor='black')
        bars2 = ax.bar(x + width/2, rmse_improved, width, label='Cluster-Aware Improved', 
                    color='limegreen', alpha=0.7, edgecolor='black')
        
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=7)
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=7)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('RMSE', fontsize=12, fontweight='bold')
        ax.set_title('RMSE by Cluster (lower is better)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(cluster_ids)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Plot 3: MAE by Cluster
        ax = axes[2]
        
        bars1 = ax.bar(x - width/2, mae_global, width, label='Global Model', 
                    color='steelblue', alpha=0.7, edgecolor='black')
        bars2 = ax.bar(x + width/2, mae_improved, width, label='Cluster-Aware Improved', 
                    color='limegreen', alpha=0.7, edgecolor='black')
        
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=7)
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=7)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('MAE', fontsize=12, fontweight='bold')
        ax.set_title('MAE by Cluster (lower is better)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(cluster_ids)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Plot 4: MAPE by Cluster
        ax = axes[3]
        
        # Filter out NaN values
        mape_g_filtered = [m for m in mape_global if not np.isnan(m)]
        mape_i_filtered = [m for m in mape_improved if not np.isnan(m)]
        cluster_ids_filtered = [cid for i, cid in enumerate(cluster_ids) if not np.isnan(mape_global[i])]
        x_filtered = np.arange(len(cluster_ids_filtered))
        
        if len(mape_g_filtered) > 0:
            bars1 = ax.bar(x_filtered - width/2, mape_g_filtered, width, label='Global Model', 
                        color='steelblue', alpha=0.7, edgecolor='black')
            bars2 = ax.bar(x_filtered + width/2, mape_i_filtered, width, label='Cluster-Aware Improved', 
                        color='limegreen', alpha=0.7, edgecolor='black')
            
            for bar in bars1:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom', fontsize=7)
            for bar in bars2:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}', ha='center', va='bottom', fontsize=7)
            
            ax.set_xticks(x_filtered)
            ax.set_xticklabels(cluster_ids_filtered)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('MAPE (%)', fontsize=12, fontweight='bold')
        ax.set_title('MAPE by Cluster (lower is better)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Plot 5: Kendall's Tau by Cluster
        ax = axes[4]
        
        bars1 = ax.bar(x - width/2, tau_global, width, label='Global Model', 
                    color='steelblue', alpha=0.7, edgecolor='black')
        bars2 = ax.bar(x + width/2, tau_improved, width, label='Cluster-Aware Improved', 
                    color='limegreen', alpha=0.7, edgecolor='black')
        
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=7)
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=7)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel("Kendall's τ", fontsize=12, fontweight='bold')
        ax.set_title("Kendall's Tau by Cluster (higher is better)", fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(cluster_ids)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Plot 6: R² Change per Cluster
        ax = axes[5]
        r2_changes = np.array(r2_improved) - np.array(r2_global)
        colors = ['green' if x > 0 else 'red' for x in r2_changes]
        
        bars = ax.bar(cluster_ids, r2_changes, color=colors, alpha=0.7, edgecolor='black')
        
        for bar, val in zip(bars, r2_changes):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:+.4f}', ha='center', 
                    va='bottom' if height > 0 else 'top', fontsize=9, fontweight='bold')
        
        ax.axhline(0, color='black', linestyle='-', linewidth=1)
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('R² Improvement', fontsize=12, fontweight='bold')
        ax.set_title('R² Change per Cluster\n(Global → Improved)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        path = os.path.join(output_path, 'improvement_comparison_per_cluster.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close()


    @staticmethod
    def compare_models(y_true, y_pred_global, y_pred_cluster_hard,
                       cluster_labels=None, output_path=None, save=True):
        """
        Compare global vs cluster-aware predictions.
        
        Parameters:
        -----------
        y_true : np.ndarray
            True values
        y_pred_global : np.ndarray
            Predictions from global model
        y_pred_cluster_hard : np.ndarray
            Predictions from hard cluster assignment
        y_pred_cluster_soft : np.ndarray
            Predictions from soft cluster assignment
        cluster_labels : np.ndarray, optional
            Cluster assignments for per-cluster analysis
        output_path : str, optional
            Directory to save plots
        save : bool
            Whether to save plots
        
        Returns:
        --------
        dict : Comparison results
        """
        print("\n" + "=" * 80)
        print("MODEL COMPARISON")
        print("=" * 80)
        
        # Calculate metrics
        metrics = {}
        
        for name, y_pred in [('Global', y_pred_global), 
                              ('Cluster (Hard)', y_pred_cluster_hard)]:
            r2 = r2_score(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            
            metrics[name] = {
                'R²': r2,
                'MSE': mse,
                'MAE': mae,
                'RMSE': np.sqrt(mse)
            }
            
            print(f"\n{name}:")
            print(f"  R²:   {r2:.4f}")
            print(f"  MSE:  {mse:.4f}")
            print(f"  RMSE: {np.sqrt(mse):.4f}")
            print(f"  MAE:  {mae:.4f}")
        
        # Calculate improvements
        print("\n" + "=" * 80)
        print("IMPROVEMENTS OVER GLOBAL MODEL")
        print("=" * 80)
        
        for name in ['Cluster (Hard)']:
            delta_r2 = metrics[name]['R²'] - metrics['Global']['R²']
            delta_mse = metrics['Global']['MSE'] - metrics[name]['MSE']
            pct_mse_reduction = (delta_mse / metrics['Global']['MSE']) * 100
            
            print(f"\n{name}:")
            print(f"  ΔR²:  {delta_r2:+.4f}")
            print(f"  ΔMSE: {delta_mse:+.4f} ({pct_mse_reduction:+.1f}% reduction)")
        
        # Plot comparison
        if save and output_path:
            ClusterAwareEvaluator._plot_comparison(
                y_true, y_pred_global, y_pred_cluster_hard,
                metrics, output_path
            )
            
            if cluster_labels is not None:
                ClusterAwareEvaluator._plot_cluster_errors(
                    y_true, y_pred_global, y_pred_cluster_hard, 
                    cluster_labels, output_path
                )
        
        return metrics
    
    @staticmethod
    def plot_predictions_comparison(y_true, y_pred_global, y_pred_cluster,
                                    global_r2, cluster_r2, output_path):
        """
        Simple scatter plot comparison.
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Global
        axes[0].scatter(y_true, y_pred_global, alpha=0.3, s=10)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
                    'r--', lw=2, label='Perfect')
        axes[0].set_xlabel('True Score', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Predicted Score', fontsize=12, fontweight='bold')
        axes[0].set_title(f'Global Model\nR² = {global_r2:.4f}', 
                        fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Cluster
        axes[1].scatter(y_true, y_pred_cluster, alpha=0.3, s=10, color='green')
        axes[1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
                    'r--', lw=2, label='Perfect')
        axes[1].set_xlabel('True Score', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Predicted Score', fontsize=12, fontweight='bold')
        axes[1].set_title(f'Cluster-Aware Model\nR² = {cluster_r2:.4f}', 
                        fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        path = os.path.join(output_path, 'predictions_comparison.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close()

    @staticmethod
    def plot_cluster_performance(y_true, y_pred_global, y_pred_cluster,
                                cluster_labels, output_path):
        """
        Per-cluster performance comparison.
        """
        n_clusters = len(np.unique(cluster_labels))
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        cluster_ids = []
        global_r2s = []
        cluster_r2s = []
        
        for cid in range(n_clusters):
            mask = (cluster_labels == cid)
            if mask.sum() > 0:
                cluster_ids.append(cid)
                global_r2s.append(r2_score(y_true[mask], y_pred_global[mask]))
                cluster_r2s.append(r2_score(y_true[mask], y_pred_cluster[mask]))
        
        x = np.arange(len(cluster_ids))
        width = 0.35
        
        # R² comparison
        axes[0].bar(x - width/2, global_r2s, width, label='Global', alpha=0.8)
        axes[0].bar(x + width/2, cluster_r2s, width, label='Cluster-Aware', alpha=0.8)
        axes[0].set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('R²', fontsize=12, fontweight='bold')
        axes[0].set_title('R² by Cluster', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f'C{i}' for i in cluster_ids])
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Improvement
        improvements = np.array(cluster_r2s) - np.array(global_r2s)
        colors = ['green' if imp > 0 else 'red' for imp in improvements]
        
        axes[1].bar(x, improvements, color=colors, alpha=0.8)
        axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        axes[1].set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('R² Improvement', fontsize=12, fontweight='bold')
        axes[1].set_title('Cluster-Aware Improvement per Cluster', fontsize=12, fontweight='bold')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f'C{i}' for i in cluster_ids])
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        path = os.path.join(output_path, 'cluster_performance.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close()

    @staticmethod
    def _plot_cluster_errors(y_true, y_pred_global, y_pred_cluster, cluster_labels, output_path):
        """Plot errors by cluster for global vs cluster-aware models."""
        n_clusters = len(np.unique(cluster_labels))
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Collect errors by cluster
        cluster_ids = []
        global_errors = []
        cluster_errors = []
        
        for cluster_id in range(n_clusters):
            mask = (cluster_labels == cluster_id)
            if mask.sum() == 0:
                continue
            
            cluster_ids.append(cluster_id)
            
            # MSE per cluster
            global_mse = mean_squared_error(y_true[mask], y_pred_global[mask])
            cluster_mse = mean_squared_error(y_true[mask], y_pred_cluster[mask])
            
            global_errors.append(global_mse)
            cluster_errors.append(cluster_mse)
        
        # Plot MSE by cluster
        x = np.arange(len(cluster_ids))
        width = 0.35
        
        axes[0].bar(x - width/2, global_errors, width, label='Global Model', alpha=0.8)
        axes[0].bar(x + width/2, cluster_errors, width, label='Cluster-Aware', alpha=0.8)
        axes[0].set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('MSE', fontsize=12, fontweight='bold')
        axes[0].set_title('MSE by Cluster', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([f'C{i}' for i in cluster_ids])
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # Plot improvement
        improvements = np.array(global_errors) - np.array(cluster_errors)
        colors = ['green' if imp > 0 else 'red' for imp in improvements]
        
        axes[1].bar(x, improvements, color=colors, alpha=0.8)
        axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        axes[1].set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('MSE Improvement (Global - Cluster)', fontsize=12, fontweight='bold')
        axes[1].set_title('Cluster-Aware Improvement per Cluster', fontsize=12, fontweight='bold')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([f'C{i}' for i in cluster_ids])
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if output_path:
            path = os.path.join(output_path, 'cluster_error_comparison.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig


    @staticmethod
    def compare_assignment_methods(cluster_model, X_train, y_train, cluster_labels_train,
                                X_val, y_val, cluster_labels_val, 
                                global_r2, n_clusters, verbose=True):
        """
        Compare K-means vs Mean centroids assignment methods.
        
        Parameters:
        -----------
        cluster_model : ClusterAwareModel
            Trained cluster model (must have centroids computed)
        X_train, y_train : training data
        cluster_labels_train : K-means cluster assignments for training
        X_val, y_val : validation data
        cluster_labels_val : K-means cluster assignments for validation
        global_r2 : float
            Global model R² for comparison
        n_clusters : int
            Number of clusters
        verbose : bool
            Print detailed output
        
        Returns:
        --------
        dict : Comparison results including predictions from both methods
        """
        if verbose:
            print("\n" + "=" * 80)
            print("COMPARING ASSIGNMENT METHODS: K-means vs Mean Centroids")
            print("=" * 80)
        
        # ========== METHOD A: K-MEANS CENTROIDS ==========
        if verbose:
            print("\n" + "🔵 " * 40)
            print("METHOD A: Using K-means centroids (original clusters)")
            print("🔵 " * 40)
        
        # Training
        y_pred_train_kmeans = cluster_model.predict_hard(X_train, cluster_labels_train)
        train_r2_kmeans = r2_score(y_train, y_pred_train_kmeans)
        train_mse_kmeans = mean_squared_error(y_train, y_pred_train_kmeans)
        train_rmse_kmeans = np.sqrt(train_mse_kmeans)
        train_mae_kmeans = mean_absolute_error(y_train, y_pred_train_kmeans)
        
        # MAPE
        y_train_nonzero = y_train != 0
        if y_train_nonzero.sum() > 0:
            train_mape_kmeans = np.mean(np.abs((y_train[y_train_nonzero] - y_pred_train_kmeans[y_train_nonzero]) / y_train[y_train_nonzero])) * 100
        else:
            train_mape_kmeans = np.nan
        
        if verbose:
            print("\n📊 Training Set:")
            print(f"  R²:   {train_r2_kmeans:.4f}")
            print(f"  RMSE: {train_rmse_kmeans:.4f}")
            print(f"  MAE:  {train_mae_kmeans:.4f}")
            if not np.isnan(train_mape_kmeans):
                print(f"  MAPE: {train_mape_kmeans:.2f}%")
        
        # Validation
        y_pred_val_kmeans = cluster_model.predict_hard(X_val, cluster_labels_val)
        val_r2_kmeans = r2_score(y_val, y_pred_val_kmeans)
        val_mse_kmeans = mean_squared_error(y_val, y_pred_val_kmeans)
        val_rmse_kmeans = np.sqrt(val_mse_kmeans)
        val_mae_kmeans = mean_absolute_error(y_val, y_pred_val_kmeans)
        
        # MAPE
        y_val_nonzero = y_val != 0
        if y_val_nonzero.sum() > 0:
            val_mape_kmeans = np.mean(np.abs((y_val[y_val_nonzero] - y_pred_val_kmeans[y_val_nonzero]) / y_val[y_val_nonzero])) * 100
        else:
            val_mape_kmeans = np.nan
        
        if verbose:
            print("\n📊 Validation Set:")
            print(f"  R²:   {val_r2_kmeans:.4f}")
            print(f"  RMSE: {val_rmse_kmeans:.4f}")
            print(f"  MAE:  {val_mae_kmeans:.4f}")
            if not np.isnan(val_mape_kmeans):
                print(f"  MAPE: {val_mape_kmeans:.2f}%")
        
        gap_kmeans = train_r2_kmeans - val_r2_kmeans
        
        if verbose:
            print(f"\n📉 Train-Val Gap: {gap_kmeans:.4f}")
            if gap_kmeans < 0.10:
                print("  ✅ Excellent generalization!")
            elif gap_kmeans < 0.20:
                print("  ⚠️  Some overfitting")
            else:
                print("  🚨 Significant overfitting!")
        
        # ========== METHOD B: MEAN CENTROIDS ==========
        if verbose:
            print("\n" + "🟢 " * 40)
            print("METHOD B: Using Mean centroids (recalculated)")
            print("🟢 " * 40)
        
        # Training
        y_pred_train_mean = cluster_model.predict_hard(X_train)
        train_r2_mean = r2_score(y_train, y_pred_train_mean)
        train_mse_mean = mean_squared_error(y_train, y_pred_train_mean)
        train_rmse_mean = np.sqrt(train_mse_mean)
        train_mae_mean = mean_absolute_error(y_train, y_pred_train_mean)
        
        if y_train_nonzero.sum() > 0:
            train_mape_mean = np.mean(np.abs((y_train[y_train_nonzero] - y_pred_train_mean[y_train_nonzero]) / y_train[y_train_nonzero])) * 100
        else:
            train_mape_mean = np.nan
        
        if verbose:
            print("\n📊 Training Set:")
            print(f"  R²:   {train_r2_mean:.4f}")
            print(f"  RMSE: {train_rmse_mean:.4f}")
            print(f"  MAE:  {train_mae_mean:.4f}")
            if not np.isnan(train_mape_mean):
                print(f"  MAPE: {train_mape_mean:.2f}%")
        
        # Validation
        y_pred_val_mean = cluster_model.predict_hard(X_val)
        val_r2_mean = r2_score(y_val, y_pred_val_mean)
        val_mse_mean = mean_squared_error(y_val, y_pred_val_mean)
        val_rmse_mean = np.sqrt(val_mse_mean)
        val_mae_mean = mean_absolute_error(y_val, y_pred_val_mean)
        
        if y_val_nonzero.sum() > 0:
            val_mape_mean = np.mean(np.abs((y_val[y_val_nonzero] - y_pred_val_mean[y_val_nonzero]) / y_val[y_val_nonzero])) * 100
        else:
            val_mape_mean = np.nan
        
        if verbose:
            print("\n📊 Validation Set:")
            print(f"  R²:   {val_r2_mean:.4f}")
            print(f"  RMSE: {val_rmse_mean:.4f}")
            print(f"  MAE:  {val_mae_mean:.4f}")
            if not np.isnan(val_mape_mean):
                print(f"  MAPE: {val_mape_mean:.2f}%")
        
        gap_mean = train_r2_mean - val_r2_mean
        
        if verbose:
            print(f"\n📉 Train-Val Gap: {gap_mean:.4f}")
            if gap_mean < 0.10:
                print("  ✅ Excellent generalization!")
            elif gap_mean < 0.20:
                print("  ⚠️  Some overfitting")
            else:
                print("  🚨 Significant overfitting!")
        
        # ========== COMPARISON TABLE ==========
        if verbose:
            print("\n" + "=" * 80)
            print("📊 DETAILED COMPARISON")
            print("=" * 80)
            
            print("\n┌─────────────────┬──────────────┬──────────────┬────────────┐")
            print("│ Metric          │ K-means      │ Mean         │ Difference │")
            print("├─────────────────┼──────────────┼──────────────┼────────────┤")
            print(f"│ Train R²        │ {train_r2_kmeans:12.4f} │ {train_r2_mean:12.4f} │ {train_r2_mean - train_r2_kmeans:+10.4f} │")
            print(f"│ Val R²          │ {val_r2_kmeans:12.4f} │ {val_r2_mean:12.4f} │ {val_r2_mean - val_r2_kmeans:+10.4f} │")
            print(f"│ Train-Val Gap   │ {gap_kmeans:12.4f} │ {gap_mean:12.4f} │ {gap_mean - gap_kmeans:+10.4f} │")
            print("├─────────────────┼──────────────┼──────────────┼────────────┤")
            print(f"│ Train RMSE      │ {train_rmse_kmeans:12.4f} │ {train_rmse_mean:12.4f} │ {train_rmse_mean - train_rmse_kmeans:+10.4f} │")
            print(f"│ Val RMSE        │ {val_rmse_kmeans:12.4f} │ {val_rmse_mean:12.4f} │ {val_rmse_mean - val_rmse_kmeans:+10.4f} │")
            print("├─────────────────┼──────────────┼──────────────┼────────────┤")
            print(f"│ Train MAE       │ {train_mae_kmeans:12.4f} │ {train_mae_mean:12.4f} │ {train_mae_mean - train_mae_kmeans:+10.4f} │")
            print(f"│ Val MAE         │ {val_mae_kmeans:12.4f} │ {val_mae_mean:12.4f} │ {val_mae_mean - val_mae_kmeans:+10.4f} │")
            
            if not np.isnan(train_mape_kmeans) and not np.isnan(train_mape_mean):
                print("├─────────────────┼──────────────┼──────────────┼────────────┤")
                print(f"│ Train MAPE (%)  │ {train_mape_kmeans:12.2f} │ {train_mape_mean:12.2f} │ {train_mape_mean - train_mape_kmeans:+10.2f} │")
                print(f"│ Val MAPE (%)    │ {val_mape_kmeans:12.2f} │ {val_mape_mean:12.2f} │ {val_mape_mean - val_mape_kmeans:+10.2f} │")
            
            print("└─────────────────┴──────────────┴──────────────┴────────────┘")
            
            print(f"\n🌐 Global Model R²: {global_r2:.4f}")
            print(f"\n📈 Improvement over Global:")
            print(f"   K-means method: {val_r2_kmeans - global_r2:+.4f}")
            print(f"   Mean method:    {val_r2_mean - global_r2:+.4f}")
        
        # ========== CLUSTER REASSIGNMENTS ==========
        if verbose:
            print("\n" + "=" * 80)
            print("🔀 CLUSTER ASSIGNMENT COMPARISON")
            print("=" * 80)
            
            # Training
            train_assignments_mean = cluster_model.assign_to_clusters(X_train)
            train_agreement = (cluster_labels_train == train_assignments_mean).mean()
            
            print(f"\nTraining Set:")
            print(f"  Agreement: {train_agreement:.1%}")
            print(f"  Disagreement: {(1 - train_agreement):.1%} ({int((1 - train_agreement) * len(X_train))} sequences)")
            
            # Validation
            val_assignments_mean = cluster_model.assign_to_clusters(X_val)
            val_agreement = (cluster_labels_val == val_assignments_mean).mean()
            
            print(f"\nValidation Set:")
            print(f"  Agreement: {val_agreement:.1%}")
            print(f"  Disagreement: {(1 - val_agreement):.1%} ({int((1 - val_agreement) * len(X_val))} sequences)")
            
            # Show significant migrations
            print("\n📋 Cluster Reassignments (Validation):")
            print("   (K-means → Mean centroids)")
            
            has_migrations = False
            for k_cluster in range(n_clusters):
                mask = (cluster_labels_val == k_cluster)
                if mask.sum() > 0:
                    new_clusters, counts = np.unique(val_assignments_mean[mask], return_counts=True)
                    
                    if len(new_clusters) > 1:
                        migrations = [(new_c, cnt) for new_c, cnt in zip(new_clusters, counts) 
                                    if new_c != k_cluster and cnt / mask.sum() > 0.05]
                        
                        if migrations:
                            has_migrations = True
                            print(f"\n   K-means Cluster {k_cluster} ({mask.sum()} sequences):")
                            main_idx = list(new_clusters).index(k_cluster) if k_cluster in new_clusters else 0
                            main_count = counts[main_idx] if k_cluster in new_clusters else counts[0]
                            main_cluster = k_cluster if k_cluster in new_clusters else new_clusters[0]
                            print(f"        Mean Cluster {main_cluster}: {main_count:3d} ({100 * main_count / mask.sum():5.1f}%)")
                            
                            for new_c, cnt in migrations:
                                pct = 100 * cnt / mask.sum()
                                print(f"      → Mean Cluster {new_c}: {cnt:3d} ({pct:5.1f}%)")
            
            if not has_migrations:
                print("   No significant reassignments (>5%)")
        
        # ========== WINNER SELECTION ==========
        if verbose:
            print("\n" + "=" * 80)
            print("🏆 WINNER SELECTION")
            print("=" * 80)
        
        if val_r2_mean > val_r2_kmeans:
            winner = "mean"
            improvement = val_r2_mean - val_r2_kmeans
            y_pred_hard = y_pred_val_mean
            method_used = "Mean centroids (recalculated)"
            if verbose:
                print(f"\n✅ Mean centroids wins!")
                print(f"   Better by {improvement:.4f} R² ({improvement/val_r2_kmeans*100:.1f}%)")
        elif val_r2_kmeans > val_r2_mean:
            winner = "kmeans"
            improvement = val_r2_kmeans - val_r2_mean
            y_pred_hard = y_pred_val_kmeans
            method_used = "K-means centroids (original)"
            if verbose:
                print(f"\n✅ K-means centroids wins!")
                print(f"   Better by {improvement:.4f} R² ({improvement/val_r2_mean*100:.1f}%)")
        else:
            winner = "tie"
            improvement = 0.0
            y_pred_hard = y_pred_val_kmeans
            method_used = "K-means centroids (original)"
            if verbose:
                print(f"\n🤝 It's a tie! Both methods perform equally.")
        
        if verbose:
            print(f"\nUsing {method_used} for final evaluation...")
        
        # Return comprehensive results
        return {
            'winner': winner,
            'method_used': method_used,
            'y_pred_hard': y_pred_hard,
            'kmeans': {
                'train_r2': train_r2_kmeans,
                'val_r2': val_r2_kmeans,
                'train_rmse': train_rmse_kmeans,
                'val_rmse': val_rmse_kmeans,
                'train_mae': train_mae_kmeans,
                'val_mae': val_mae_kmeans,
                'train_mape': train_mape_kmeans,
                'val_mape': val_mape_kmeans,
                'gap': gap_kmeans
            },
            'mean': {
                'train_r2': train_r2_mean,
                'val_r2': val_r2_mean,
                'train_rmse': train_rmse_mean,
                'val_rmse': val_rmse_mean,
                'train_mae': train_mae_mean,
                'val_mae': val_mae_mean,
                'train_mape': train_mape_mean,
                'val_mape': val_mape_mean,
                'gap': gap_mean
            }
        }
    

    @staticmethod
    def plot_final_comparison(global_metrics, cluster_metrics, output_path, include_mape=True):
        """Create final comparison plots with Kendall's Tau."""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Prepare data (including Kendall's Tau if available)
        metrics_data = {
            'R²': {
                'global': global_metrics['r2'],
                'cluster': cluster_metrics['val_r2'],
                'higher_better': True
            },
            'RMSE': {
                'global': global_metrics['rmse'],
                'cluster': cluster_metrics['val_rmse'],
                'higher_better': False
            },
            'MAE': {
                'global': global_metrics['mae'],
                'cluster': cluster_metrics['val_mae'],
                'higher_better': False
            }
        }
        
        # Add MAPE if available and requested
        if include_mape and 'mape' in global_metrics and not np.isnan(global_metrics['mape']):
            metrics_data['MAPE (%)'] = {
                'global': global_metrics['mape'],
                'cluster': cluster_metrics['val_mape'],
                'higher_better': False
            }
        
        # Add Kendall's Tau if available
        if 'kendall_tau' in global_metrics:
            metrics_data['Kendall τ'] = {
                'global': global_metrics['kendall_tau'],
                'cluster': cluster_metrics['kendall_tau'],
                'higher_better': True
            }
        
        metric_names = list(metrics_data.keys())  
              
        # Plot 1: Absolute values comparison
        ax = axes[0, 0]
        x = np.arange(len(metric_names))
        width = 0.35
        
        global_values = [metrics_data[m]['global'] for m in metric_names]
        cluster_values = [metrics_data[m]['cluster'] for m in metric_names]
        
        bars1 = ax.bar(x - width/2, global_values, width, label='Global', 
                    color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, cluster_values, width, label='Cluster-Aware', 
                    color='coral', alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
        ax.set_ylabel('Value', fontsize=12, fontweight='bold')
        ax.set_title('Model Comparison - Absolute Values', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}' if height < 1 else f'{height:.2f}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Plot 2: Improvement percentages
        ax = axes[0, 1]
        
        improvements = []
        colors = []
        for metric_name in metric_names:
            metric = metrics_data[metric_name]
            if metric['higher_better']:
                improvement = ((metric['cluster'] - metric['global']) / metric['global']) * 100
            else:
                improvement = ((metric['global'] - metric['cluster']) / metric['global']) * 100
            
            improvements.append(improvement)
            colors.append('green' if improvement > 0 else 'red')
        
        bars = ax.barh(metric_names, improvements, color=colors, alpha=0.7, edgecolor='black', linewidth=1.2)
        
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax.set_xlabel('Improvement (%)', fontsize=12, fontweight='bold')
        ax.set_title('Cluster-Aware Improvement', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (bar, imp) in enumerate(zip(bars, improvements)):
            ax.text(imp + (1 if imp > 0 else -1), i, f'{imp:+.1f}%',
                ha='left' if imp > 0 else 'right', va='center', 
                fontsize=10, fontweight='bold')
        
        # Plot 3: Improvement in absolute terms
        ax = axes[1, 0]
        
        abs_improvements = []
        for metric_name in metric_names:
            metric = metrics_data[metric_name]
            if metric['higher_better']:
                abs_imp = metric['cluster'] - metric['global']
            else:
                abs_imp = metric['global'] - metric['cluster']
            abs_improvements.append(abs_imp)
        
        colors_abs = ['green' if imp > 0 else 'red' for imp in abs_improvements]
        bars = ax.bar(metric_names, abs_improvements, color=colors_abs, alpha=0.7, 
                    edgecolor='black', linewidth=1.2)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
        ax.set_ylabel('Absolute Improvement', fontsize=12, fontweight='bold')
        ax.set_title('Absolute Improvements', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, imp in zip(bars, abs_improvements):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{imp:+.4f}' if abs(imp) < 0.1 else f'{imp:+.2f}',
                ha='center', va='bottom' if height > 0 else 'top',
                fontsize=10, fontweight='bold')
        
        # Plot 4: Summary text
        ax = axes[1, 1]
        ax.axis('off')
        
        summary_text = "📊 FINAL SUMMARY\n\n"
        summary_text += f"Global Model R²:        {global_metrics['r2']:.4f}\n"
        summary_text += f"Cluster-Aware R²:       {cluster_metrics['val_r2']:.4f}\n"
        summary_text += f"{'─'*40}\n"
        
        # Build improvement summary dynamically based on which metrics exist
        for i, metric_name in enumerate(metric_names):
            metric = metrics_data[metric_name]
            abs_imp = abs_improvements[i]
            pct_imp = improvements[i]
            
            if metric_name == 'R²':
                summary_text += f"R² Improvement:         {abs_imp:+.4f} ({pct_imp:+.1f}%)\n\n"
            elif metric_name == 'RMSE':
                summary_text += f"RMSE Improvement:       {abs_imp:+.4f} ({pct_imp:+.1f}%)\n"
            elif metric_name == 'MAE':
                summary_text += f"MAE Improvement:        {abs_imp:+.4f} ({pct_imp:+.1f}%)\n"
            elif metric_name == 'MAPE (%)':
                summary_text += f"MAPE Improvement:       {abs_imp:+.2f}% ({pct_imp:+.1f}%)\n"
            elif metric_name == 'Kendall τ':
                summary_text += f"Kendall τ Improvement:  {abs_imp:+.4f} ({pct_imp:+.1f}%)\n"
        
        summary_text += f"\n{'─'*40}\n"
        
        # Overall assessment
        r2_imp = cluster_metrics['val_r2'] - global_metrics['r2']
        if r2_imp > 0.05:
            summary_text += "\n✅ SIGNIFICANT IMPROVEMENT"
        elif r2_imp > 0.02:
            summary_text += "\n✅ GOOD IMPROVEMENT"
        elif r2_imp > 0:
            summary_text += "\n✅ MODEST IMPROVEMENT"
        else:
            summary_text += "\n⚠️  NO IMPROVEMENT"
        
        # Count improved metrics
        improved_count = sum(1 for imp in improvements if imp > 0)
        summary_text += f"\n\nImproved metrics: {improved_count}/{len(improvements)}"
        
        ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.tight_layout()
        
        # Save
        path = os.path.join(output_path, 'final_comparison.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close()

    @staticmethod
    def plot_cluster_performance_extended(y_true, y_pred_global, y_pred_cluster, 
                                        cluster_labels, output_path):
        """
        Extended per-cluster performance analysis with MAE, MAPE, and Kendall's Tau.
        
        Creates 5 subplots:
        - R² per cluster
        - RMSE per cluster  
        - MAE per cluster
        - MAPE per cluster
        - Kendall's Tau per cluster
        """
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        from scipy.stats import kendalltau
        import numpy as np
        
        unique_clusters = np.unique(cluster_labels)
        n_clusters = len(unique_clusters)
        
        # Calculate metrics per cluster
        metrics = {
            'r2_global': [],
            'r2_cluster': [],
            'rmse_global': [],
            'rmse_cluster': [],
            'mae_global': [],
            'mae_cluster': [],
            'mape_global': [],
            'mape_cluster': [],
            'kendall_global': [],
            'kendall_cluster': []
        }
        
        for cluster_id in unique_clusters:
            mask = cluster_labels == cluster_id
            
            # R²
            metrics['r2_global'].append(r2_score(y_true[mask], y_pred_global[mask]))
            metrics['r2_cluster'].append(r2_score(y_true[mask], y_pred_cluster[mask]))
            
            # RMSE
            metrics['rmse_global'].append(np.sqrt(mean_squared_error(y_true[mask], y_pred_global[mask])))
            metrics['rmse_cluster'].append(np.sqrt(mean_squared_error(y_true[mask], y_pred_cluster[mask])))
            
            # MAE
            metrics['mae_global'].append(mean_absolute_error(y_true[mask], y_pred_global[mask]))
            metrics['mae_cluster'].append(mean_absolute_error(y_true[mask], y_pred_cluster[mask]))
            
            # MAPE
            y_true_cluster = y_true[mask]
            y_pred_global_cluster = y_pred_global[mask]
            y_pred_cluster_cluster = y_pred_cluster[mask]
            
            nonzero = y_true_cluster != 0
            if nonzero.sum() > 0:
                mape_global = np.mean(np.abs((y_true_cluster[nonzero] - y_pred_global_cluster[nonzero]) / y_true_cluster[nonzero])) * 100
                mape_cluster = np.mean(np.abs((y_true_cluster[nonzero] - y_pred_cluster_cluster[nonzero]) / y_true_cluster[nonzero])) * 100
            else:
                mape_global = np.nan
                mape_cluster = np.nan
            
            metrics['mape_global'].append(mape_global)
            metrics['mape_cluster'].append(mape_cluster)
            
            # Kendall's Tau
            if len(y_true_cluster) > 1:
                kendall_global, _ = kendalltau(y_true_cluster, y_pred_global_cluster)
                kendall_cluster, _ = kendalltau(y_true_cluster, y_pred_cluster_cluster)
            else:
                kendall_global = np.nan
                kendall_cluster = np.nan
            
            metrics['kendall_global'].append(kendall_global)
            metrics['kendall_cluster'].append(kendall_cluster)
        
        # Create figure with 2x3 subplots
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        x = np.arange(n_clusters)
        width = 0.35
        
        # Plot 1: R² per cluster
        ax = axes[0, 0]
        bars1 = ax.bar(x - width/2, metrics['r2_global'], width, 
                    label='Global', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, metrics['r2_cluster'], width,
                    label='Cluster-Aware', color='coral', alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('R²', fontsize=12, fontweight='bold')
        ax.set_title('R² by Cluster', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'C{i}' for i in unique_clusters])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=8)
        
        # Plot 2: RMSE per cluster
        ax = axes[0, 1]
        bars1 = ax.bar(x - width/2, metrics['rmse_global'], width,
                    label='Global', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, metrics['rmse_cluster'], width,
                    label='Cluster-Aware', color='coral', alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('RMSE', fontsize=12, fontweight='bold')
        ax.set_title('RMSE by Cluster (lower is better)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'C{i}' for i in unique_clusters])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontsize=8)
        
        # Plot 3: MAE per cluster
        ax = axes[1, 0]
        bars1 = ax.bar(x - width/2, metrics['mae_global'], width,
                    label='Global', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, metrics['mae_cluster'], width,
                    label='Cluster-Aware', color='coral', alpha=0.8, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('MAE', fontsize=12, fontweight='bold')
        ax.set_title('MAE by Cluster (lower is better)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f'C{i}' for i in unique_clusters])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom', fontsize=8)
        
        # Plot 4: MAPE per cluster
        ax = axes[1, 1]
        
        # Filter out NaN values
        valid_idx = ~(np.isnan(metrics['mape_global']) | np.isnan(metrics['mape_cluster']))
        x_valid = x[valid_idx]
        
        if valid_idx.sum() > 0:
            bars1 = ax.bar(x_valid - width/2, np.array(metrics['mape_global'])[valid_idx], width,
                        label='Global', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
            bars2 = ax.bar(x_valid + width/2, np.array(metrics['mape_cluster'])[valid_idx], width,
                        label='Cluster-Aware', color='coral', alpha=0.8, edgecolor='black', linewidth=1.2)
            
            ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
            ax.set_ylabel('MAPE (%)', fontsize=12, fontweight='bold')
            ax.set_title('MAPE by Cluster (lower is better)', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([f'C{i}' for i in unique_clusters])
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add value labels
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.1f}%',
                        ha='center', va='bottom', fontsize=8)
        else:
            ax.text(0.5, 0.5, 'No valid MAPE data', 
                transform=ax.transAxes, ha='center', va='center', fontsize=14)
        
        # Plot 5: Kendall's Tau per cluster
        ax = axes[1, 2]
        
        # Filter out NaN values
        valid_idx_kendall = ~(np.isnan(metrics['kendall_global']) | np.isnan(metrics['kendall_cluster']))
        x_valid_kendall = x[valid_idx_kendall]
        
        if valid_idx_kendall.sum() > 0:
            bars1 = ax.bar(x_valid_kendall - width/2, np.array(metrics['kendall_global'])[valid_idx_kendall], width,
                        label='Global', color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.2)
            bars2 = ax.bar(x_valid_kendall + width/2, np.array(metrics['kendall_cluster'])[valid_idx_kendall], width,
                        label='Cluster-Aware', color='coral', alpha=0.8, edgecolor='black', linewidth=1.2)
            
            ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
            ax.set_ylabel('Kendall τ', fontsize=12, fontweight='bold')
            ax.set_title("Kendall's Tau by Cluster (higher is better)", fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([f'C{i}' for i in unique_clusters])
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            
            # Add value labels
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}',
                        ha='center', va='bottom' if height > 0 else 'top', fontsize=8)
        else:
            ax.text(0.5, 0.5, "No valid Kendall's Tau data", 
                transform=ax.transAxes, ha='center', va='center', fontsize=14)
        
        # Hide unused subplot
        axes[0, 2].axis('off')
        
        plt.tight_layout()
        
        path = os.path.join(output_path, 'cluster_performance_extended.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close()



    @staticmethod
    def analyze_cluster_quality(X_train, y_train, cluster_labels_train,
                            X_val, y_val, cluster_labels_val,
                            cluster_model, feature_names=None,
                            output_path=None):
        """
        Deep analysis of cluster quality and characteristics.
        Identifies why some clusters perform better than others.
        
        Returns detailed report with actionable insights.
        """
        from sklearn.metrics import silhouette_samples, silhouette_score
        from scipy.spatial.distance import cdist
        
        print("\n" + "=" * 80)
        print("=== CLUSTER QUALITY ANALYSIS ===")
        print("=" * 80)
        
        unique_clusters = np.unique(cluster_labels_train)
        n_clusters = len(unique_clusters)
        
        cluster_stats = []
        
        for cluster_id in unique_clusters:
            print(f"\n{'='*80}")
            print(f"CLUSTER {cluster_id} ANALYSIS")
            print(f"{'='*80}")
            
            # Get cluster data
            train_mask = cluster_labels_train == cluster_id
            val_mask = cluster_labels_val == cluster_id
            
            X_train_cluster = X_train[train_mask]
            y_train_cluster = y_train[train_mask]
            X_val_cluster = X_val[val_mask]
            y_val_cluster = y_val[val_mask]
            
            # 1. SIZE METRICS
            n_train = len(y_train_cluster)
            n_val = len(y_val_cluster)
            
            print(f"\n📊 Size Metrics:")
            print(f"  Training samples:   {n_train}")
            print(f"  Validation samples: {n_val}")
            print(f"  Total:              {n_train + n_val}")
            
            # 2. TARGET DISTRIBUTION
            print(f"\n📈 Target Distribution (scores):")
            print(f"  Training:")
            print(f"    Mean:   {y_train_cluster.mean():.4f}")
            print(f"    Std:    {y_train_cluster.std():.4f}")
            print(f"    Range:  [{y_train_cluster.min():.4f}, {y_train_cluster.max():.4f}]")
            print(f"    CV:     {y_train_cluster.std() / y_train_cluster.mean():.4f}")
            
            print(f"  Validation:")
            print(f"    Mean:   {y_val_cluster.mean():.4f}")
            print(f"    Std:    {y_val_cluster.std():.4f}")
            print(f"    Range:  [{y_val_cluster.min():.4f}, {y_val_cluster.max():.4f}]")
            print(f"    CV:     {y_val_cluster.std() / y_val_cluster.mean():.4f}")

            # 3. PERFORMANCE METRICS
            y_pred_train = cluster_model.cluster_models[cluster_id].predict(X_train_cluster)
            y_pred_val = cluster_model.cluster_models[cluster_id].predict(X_val_cluster)
            
            train_r2 = r2_score(y_train_cluster, y_pred_train)
            val_r2 = r2_score(y_val_cluster, y_pred_val)
            train_rmse = np.sqrt(mean_squared_error(y_train_cluster, y_pred_train))
            val_rmse = np.sqrt(mean_squared_error(y_val_cluster, y_pred_val))
            
            print(f"\n🎯 Model Performance:")
            print(f"  Training R²:   {train_r2:.4f}")
            print(f"  Validation R²: {val_r2:.4f}")
            print(f"  Gap:           {train_r2 - val_r2:.4f}")
            print(f"  Val RMSE:      {val_rmse:.4f}")
            
            # 4. CLUSTER COHESION (using silhouette)
            if len(X_train_cluster) > 1:
                # Calculate silhouette for this cluster's samples
                all_train_silhouette = silhouette_samples(X_train, cluster_labels_train)
                cluster_silhouette = all_train_silhouette[train_mask]
                
                print(f"\n🔗 Cluster Cohesion (Silhouette):")
                print(f"  Mean:   {cluster_silhouette.mean():.4f}")
                print(f"  Std:    {cluster_silhouette.std():.4f}")
                print(f"  Min:    {cluster_silhouette.min():.4f}")
                print(f"  Max:    {cluster_silhouette.max():.4f}")
                
                # Percentage of well-assigned samples
                well_assigned = (cluster_silhouette > 0).mean() * 100
                print(f"  Well-assigned: {well_assigned:.1f}%")
            else:
                cluster_silhouette = np.array([0])
            
            # 5. SEPARATION FROM OTHER CLUSTERS
            if len(X_train_cluster) > 0:
                # Calculate centroid
                centroid = X_train_cluster.mean(axis=0).reshape(1, -1)
                
                # Distance to other cluster centroids
                other_centroids = []
                for other_id in unique_clusters:
                    if other_id != cluster_id:
                        other_mask = cluster_labels_train == other_id
                        if other_mask.sum() > 0:
                            other_centroid = X_train[other_mask].mean(axis=0)
                            other_centroids.append(other_centroid)
                
                if other_centroids:
                    other_centroids = np.array(other_centroids)
                    distances = cdist(centroid, other_centroids, metric='euclidean')[0]
                    
                    print(f"\n📏 Separation from Other Clusters:")
                    print(f"  Min distance:  {distances.min():.4f}")
                    print(f"  Mean distance: {distances.mean():.4f}")
                    print(f"  Max distance:  {distances.max():.4f}")
            
            # 6. FEATURE IMPORTANCE (top features)
            if hasattr(cluster_model.cluster_models[cluster_id], 'feature_importances_'):
                importances = cluster_model.cluster_models[cluster_id].feature_importances_
                top_indices = np.argsort(importances)[-10:][::-1]
                
                print(f"\n⭐ Top 10 Important Features:")
                for i, idx in enumerate(top_indices, 1):
                    feat_name = feature_names[idx] if feature_names else f"Feature {idx}"
                    print(f"  {i:2d}. {feat_name:30s} {importances[idx]:.4f}")
            
            # 7. DIAGNOSIS
            print(f"\n🔍 Diagnosis:")
            
            issues = []
            recommendations = []
            
            # Check size
            if n_train < 100:
                issues.append(f"⚠️  Small training size ({n_train} samples)")
                recommendations.append("Consider merging with similar cluster or gathering more data")
            
            # Check variance
            cv = y_train_cluster.std() / (y_train_cluster.mean() + 1e-10)
            if cv < 0.1:
                issues.append(f"⚠️  Low target variance (CV={cv:.4f})")
                recommendations.append("Cluster is too homogeneous - consider splitting or re-clustering")
            elif cv > 1.0:
                issues.append(f"⚠️  High target variance (CV={cv:.4f})")
                recommendations.append("Cluster is heterogeneous - consider sub-clustering")
            
            # Check overfitting
            gap = train_r2 - val_r2
            if gap > 0.15:
                issues.append(f"🚨 Overfitting detected (gap={gap:.4f})")
                recommendations.append("Increase regularization, reduce model complexity, or add more data")
            elif gap < -0.10:
                issues.append(f"⚠️  Underfitting (gap={gap:.4f})")
                recommendations.append("Increase model complexity or tune hyperparameters")
            
            # Check performance
            if val_r2 < 0.3:
                issues.append(f"🚨 Poor validation R² ({val_r2:.4f})")
                recommendations.append("Consider feature engineering, sub-clustering, or different model")
            
            # Check cohesion
            if len(cluster_silhouette) > 0 and cluster_silhouette.mean() < 0:
                issues.append(f"🚨 Poor cluster cohesion (silhouette={cluster_silhouette.mean():.4f})")
                recommendations.append("Cluster is poorly defined - consider re-clustering with different k")
            
            if not issues:
                print("  ✅ No major issues detected - cluster is well-formed")
            else:
                for issue in issues:
                    print(f"  {issue}")
                print(f"\n💡 Recommendations:")
                for rec in recommendations:
                    print(f"  • {rec}")
            
            # Store stats
            cluster_stats.append({
                'cluster_id': cluster_id,
                'n_train': n_train,
                'n_val': n_val,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'gap': gap,
                'val_rmse': val_rmse,
                'mean_score': y_train_cluster.mean(),
                'std_score': y_train_cluster.std(),
                'cv_score': cv,
                'silhouette': cluster_silhouette.mean() if len(cluster_silhouette) > 0 else 0,
                'issues': issues,
                'recommendations': recommendations
            })
        
        # ===== COMPARATIVE ANALYSIS =====
        print(f"\n{'='*80}")
        print("COMPARATIVE ANALYSIS")
        print(f"{'='*80}")
        
        stats_df = pd.DataFrame(cluster_stats)
        
        # Identify best and worst
        best_cluster = stats_df.loc[stats_df['val_r2'].idxmax()]
        worst_cluster = stats_df.loc[stats_df['val_r2'].idxmin()]
        
        print(f"\n🏆 Best Performing Cluster: C{int(best_cluster['cluster_id'])}")
        print(f"   Validation R²: {best_cluster['val_r2']:.4f}")
        print(f"   Size: {int(best_cluster['n_train'])} train, {int(best_cluster['n_val'])} val")
        print(f"   Target CV: {best_cluster['cv_score']:.4f}")
        print(f"   Silhouette: {best_cluster['silhouette']:.4f}")
        
        print(f"\n📉 Worst Performing Cluster: C{int(worst_cluster['cluster_id'])}")
        print(f"   Validation R²: {worst_cluster['val_r2']:.4f}")
        print(f"   Size: {int(worst_cluster['n_train'])} train, {int(worst_cluster['n_val'])} val")
        print(f"   Target CV: {worst_cluster['cv_score']:.4f}")
        print(f"   Silhouette: {worst_cluster['silhouette']:.4f}")
        
        # Correlations
        print(f"\n📊 Correlation Analysis:")
        print(f"  Size vs R²:        {stats_df['n_train'].corr(stats_df['val_r2']):.4f}")
        print(f"  CV vs R²:          {stats_df['cv_score'].corr(stats_df['val_r2']):.4f}")
        print(f"  Silhouette vs R²:  {stats_df['silhouette'].corr(stats_df['val_r2']):.4f}")
        
        # VISUALIZATION
        if output_path:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            
            cluster_ids = stats_df['cluster_id'].values
            
            # Plot 1: R² vs Size
            ax = axes[0, 0]
            scatter = ax.scatter(stats_df['n_train'], stats_df['val_r2'], 
                            s=200, c=cluster_ids, cmap='tab10', 
                            edgecolor='black', linewidth=2, alpha=0.7)
            for _, row in stats_df.iterrows():
                ax.annotate(f"C{int(row['cluster_id'])}", 
                        (row['n_train'], row['val_r2']),
                        fontsize=12, fontweight='bold', ha='center')
            ax.set_xlabel('Training Size', fontsize=12, fontweight='bold')
            ax.set_ylabel('Validation R²', fontsize=12, fontweight='bold')
            ax.set_title('Performance vs Size', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Plot 2: R² vs Target CV
            ax = axes[0, 1]
            scatter = ax.scatter(stats_df['cv_score'], stats_df['val_r2'],
                            s=200, c=cluster_ids, cmap='tab10',
                            edgecolor='black', linewidth=2, alpha=0.7)
            for _, row in stats_df.iterrows():
                ax.annotate(f"C{int(row['cluster_id'])}",
                        (row['cv_score'], row['val_r2']),
                        fontsize=12, fontweight='bold', ha='center')
            ax.set_xlabel('Target CV (variability)', fontsize=12, fontweight='bold')
            ax.set_ylabel('Validation R²', fontsize=12, fontweight='bold')
            ax.set_title('Performance vs Target Variability', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Plot 3: R² vs Silhouette
            ax = axes[0, 2]
            scatter = ax.scatter(stats_df['silhouette'], stats_df['val_r2'],
                            s=200, c=cluster_ids, cmap='tab10',
                            edgecolor='black', linewidth=2, alpha=0.7)
            for _, row in stats_df.iterrows():
                ax.annotate(f"C{int(row['cluster_id'])}",
                        (row['silhouette'], row['val_r2']),
                        fontsize=12, fontweight='bold', ha='center')
            ax.set_xlabel('Silhouette Score', fontsize=12, fontweight='bold')
            ax.set_ylabel('Validation R²', fontsize=12, fontweight='bold')
            ax.set_title('Performance vs Cohesion', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Plot 4: Overfitting analysis
            ax = axes[1, 0]
            x = np.arange(len(cluster_ids))
            width = 0.35
            bars1 = ax.bar(x - width/2, stats_df['train_r2'], width, 
                        label='Train', alpha=0.8, edgecolor='black')
            bars2 = ax.bar(x + width/2, stats_df['val_r2'], width,
                        label='Validation', alpha=0.8, edgecolor='black')
            ax.set_xlabel('Cluster ID', fontsize=12, fontweight='bold')
            ax.set_ylabel('R²', fontsize=12, fontweight='bold')
            ax.set_title('Train vs Validation R²', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([f'C{int(cid)}' for cid in cluster_ids])
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
            
            # Plot 5: Summary metrics heatmap
            ax = axes[1, 1]
            # Normalize for heatmap
            heatmap_data = stats_df[['val_r2', 'n_train', 'cv_score', 'silhouette']].T
            heatmap_data_norm = (heatmap_data - heatmap_data.min(axis=1).values.reshape(-1,1)) / \
                            (heatmap_data.max(axis=1).values.reshape(-1,1) - heatmap_data.min(axis=1).values.reshape(-1,1) + 1e-10)
            
            im = ax.imshow(heatmap_data_norm, cmap='RdYlGn', aspect='auto')
            ax.set_yticks(range(4))
            ax.set_yticklabels(['Val R²', 'Size', 'CV', 'Silhouette'])
            ax.set_xticks(range(len(cluster_ids)))
            ax.set_xticklabels([f'C{int(cid)}' for cid in cluster_ids])
            ax.set_title('Cluster Characteristics (normalized)', fontsize=14, fontweight='bold')
            plt.colorbar(im, ax=ax)
            
            # Plot 6: Issue summary
            ax = axes[1, 2]
            ax.axis('off')
            
            summary_text = "🎯 KEY INSIGHTS\n\n"
            summary_text += f"Best: C{int(best_cluster['cluster_id'])} (R²={best_cluster['val_r2']:.4f})\n"
            summary_text += f"Worst: C{int(worst_cluster['cluster_id'])} (R²={worst_cluster['val_r2']:.4f})\n\n"
            
            summary_text += "📋 Clusters Needing Attention:\n"
            for _, row in stats_df[stats_df['val_r2'] < 0.5].iterrows():
                summary_text += f"  C{int(row['cluster_id'])}: R²={row['val_r2']:.4f}\n"
                if row['issues']:
                    summary_text += f"    {row['issues'][0][:50]}...\n"
            
            ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
                fontsize=11, verticalalignment='center',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
            
            plt.tight_layout()
            plot_path = os.path.join(output_path, 'cluster_quality_analysis.png')
            fig.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Saved analysis plot: {plot_path}")
            plt.close()
        
        # Save detailed report
        if output_path:
            report_path = os.path.join(output_path, 'cluster_quality_report.csv')
            stats_df.to_csv(report_path, index=False)
            print(f"✓ Saved detailed report: {report_path}")
        
        return stats_df



    @staticmethod
    def plot_improvement_final_comparison(metrics_before, metrics_after, output_path, include_mape=False):
        """
        Create overall comparison plot: Global vs Improved.
        Shows 2 panels: absolute values and improvement percentages.
        SVG format with transparent background and larger fonts.
        
        Args:
            metrics_before: Dict with global model metrics {'r2', 'rmse', 'mae', 'mape', 'kendall_tau'}
            metrics_after: Dict with improved model metrics {'val_r2', 'val_rmse', 'val_mae', 'val_mape', 'kendall_tau'}
            output_path: Where to save the plot
            include_mape: Whether to include MAPE in the comparison (default: False)
        """
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        
        # Prepare metrics data
        metrics_data = {
            'R²': {
                'before': metrics_before['r2'],
                'after': metrics_after['val_r2'],
                'higher_better': True
            },
            'RMSE': {
                'before': metrics_before['rmse'],
                'after': metrics_after['val_rmse'],
                'higher_better': False
            },
            'MAE': {
                'before': metrics_before['mae'],
                'after': metrics_after['val_mae'],
                'higher_better': False
            }
        }
        
        # Add MAPE only if requested and available
        if include_mape and 'mape' in metrics_before and not np.isnan(metrics_before['mape']):
            metrics_data['MAPE (%)'] = {
                'before': metrics_before['mape'],
                'after': metrics_after['val_mape'],
                'higher_better': False
            }
        
        # Add Kendall's Tau if available
        if 'kendall_tau' in metrics_before:
            metrics_data['Kendall τ'] = {
                'before': metrics_before['kendall_tau'],
                'after': metrics_after['kendall_tau'],
                'higher_better': True
            }
        
        metric_names = list(metrics_data.keys())
        
        # Plot 1: Absolute values comparison
        ax = axes[0]
        x = np.arange(len(metric_names))
        width = 0.35
        
        global_values = [metrics_data[m]['before'] for m in metric_names]
        cluster_values = [metrics_data[m]['after'] for m in metric_names]
        
        bars1 = ax.bar(x - width/2, global_values, width, label='Global Model', 
                    color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, cluster_values, width, label='Cluster-Aware Improved', 
                    color='limegreen', alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax.set_xlabel('Metric', fontsize=16, fontweight='bold')
        ax.set_ylabel('Value', fontsize=16, fontweight='bold')
        ax.set_title('Cluster-Aware: Before vs After Improvements', fontsize=18, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=0, ha='center', fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=13)
        ax.legend(fontsize=13)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                label_text = f'{height:.4f}' if height < 1 else f'{height:.2f}'
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        label_text,
                        ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        # Plot 2: Improvement percentages
        ax = axes[1]
        
        improvements = []
        colors = []
        for metric_name in metric_names:
            metric = metrics_data[metric_name]
            if metric['higher_better']:
                improvement = ((metric['after'] - metric['before']) / abs(metric['before'])) * 100
            else:
                improvement = ((metric['before'] - metric['after']) / abs(metric['before'])) * 100
            
            improvements.append(improvement)
            colors.append('green' if improvement > 0 else 'red')
        
        bars = ax.barh(metric_names, improvements, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
        ax.set_xlabel('Improvement (%)', fontsize=16, fontweight='bold')
        ax.set_title('Improvement After Tuning/Sub-clustering', fontsize=18, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (bar, imp) in enumerate(zip(bars, improvements)):
            ax.text(imp + (1 if imp > 0 else -1), i, f'{imp:+.1f}%',
                    ha='left' if imp > 0 else 'right', va='center', 
                    fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        
        # Save as SVG with transparent background
        path = os.path.join(output_path, 'improvement_final_comparison.svg')
        fig.savefig(path, format='svg', transparent=True, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close()

    @staticmethod
    def evaluate_overall_improvement(improved_models, subclustering_info,
                                    X_train, y_train, cluster_labels_train,
                                    X_val, y_val, cluster_labels_val,
                                    cluster_model, output_path,
                                    y_pred_global_val=None):
        """
        Evaluate overall system performance after improvements.
        Compare GLOBAL MODEL → IMPROVED MODEL (not cluster-before vs cluster-after).
        """
        from scipy.stats import kendalltau
        
        print(f"\nCalculating overall performance...")
        
        # ===== GET PREDICTIONS FOR ALL 3 STAGES =====
        
        # Stage 1: Global model (BASELINE)
        if y_pred_global_val is None:
            print("  ⚠️  Warning: Global predictions not provided, training simple model...")
            import xgboost as xgb
            global_model = xgb.XGBRegressor(
                n_estimators=60,
                max_depth=3,
                learning_rate=0.05,
                random_state=42
            )
            global_model.fit(X_train, y_train)
            y_pred_global = global_model.predict(X_val)
        else:
            y_pred_global = y_pred_global_val
        
        # Stage 2: Cluster-Aware BEFORE improvements (for reference, not used in plots)
        y_pred_cluster_before = cluster_model.predict_hard(X_val, cluster_labels_val)
        
        # Stage 3: Cluster-Aware AFTER improvements (FINAL)
        y_pred_cluster_after = np.zeros(len(y_val))
        
        unique_clusters = np.unique(cluster_labels_val)
        
        for cluster_id in unique_clusters:
            val_mask = cluster_labels_val == cluster_id
            
            # Check if this cluster has sub-clustering
            if cluster_id in subclustering_info:
                sub_info = subclustering_info[cluster_id]
                X_val_c = X_val[val_mask]
                sub_labels = sub_info['kmeans'].predict(X_val_c)
                y_pred_c = np.zeros(len(X_val_c))
                for sub_id, model in sub_info['models'].items():
                    sub_mask = sub_labels == sub_id
                    if sub_mask.sum() > 0:
                        y_pred_c[sub_mask] = model.predict(X_val_c[sub_mask])
                y_pred_cluster_after[val_mask] = y_pred_c
                
            # Check if this cluster has improved model
            elif cluster_id in improved_models:
                model = improved_models[cluster_id]
                y_pred_cluster_after[val_mask] = model.predict(X_val[val_mask])
                
            # Use original model
            else:
                y_pred_cluster_after[val_mask] = cluster_model.cluster_models[cluster_id].predict(X_val[val_mask])
        
        # ===== CALCULATE METRICS: GLOBAL (BEFORE) vs IMPROVED (AFTER) =====
        
        # BEFORE = Global Model
        r2_before = r2_score(y_val, y_pred_global)
        rmse_before = np.sqrt(mean_squared_error(y_val, y_pred_global))
        mae_before = mean_absolute_error(y_val, y_pred_global)
        
        # AFTER = Cluster-Aware Improved
        r2_after = r2_score(y_val, y_pred_cluster_after)
        rmse_after = np.sqrt(mean_squared_error(y_val, y_pred_cluster_after))
        mae_after = mean_absolute_error(y_val, y_pred_cluster_after)
        
        # MAPE
        y_val_nonzero = y_val != 0
        if y_val_nonzero.sum() > 0:
            mape_before = np.mean(np.abs((y_val[y_val_nonzero] - y_pred_global[y_val_nonzero]) / y_val[y_val_nonzero])) * 100
            mape_after = np.mean(np.abs((y_val[y_val_nonzero] - y_pred_cluster_after[y_val_nonzero]) / y_val[y_val_nonzero])) * 100
        else:
            mape_before = np.nan
            mape_after = np.nan
        
        # Kendall's Tau
        tau_before, _ = kendalltau(y_val, y_pred_global)
        tau_after, _ = kendalltau(y_val, y_pred_cluster_after)
        
        # ===== ALSO CALCULATE PER-CLUSTER METRICS =====
        
        per_cluster_before = {}
        per_cluster_after = {}
        
        for cluster_id in unique_clusters:
            val_mask = cluster_labels_val == cluster_id
            
            if val_mask.sum() > 0:
                # Global model per cluster
                per_cluster_before[cluster_id] = {
                    'r2': r2_score(y_val[val_mask], y_pred_global[val_mask]),
                    'rmse': np.sqrt(mean_squared_error(y_val[val_mask], y_pred_global[val_mask])),
                    'mae': mean_absolute_error(y_val[val_mask], y_pred_global[val_mask]),
                }
                
                # Add MAPE
                y_c = y_val[val_mask]
                y_pred_c = y_pred_global[val_mask]
                nonzero_c = y_c != 0
                if nonzero_c.sum() > 0:
                    per_cluster_before[cluster_id]['mape'] = np.mean(np.abs((y_c[nonzero_c] - y_pred_c[nonzero_c]) / y_c[nonzero_c])) * 100
                else:
                    per_cluster_before[cluster_id]['mape'] = np.nan
                
                # Add Kendall's Tau
                tau_c, _ = kendalltau(y_c, y_pred_c)
                per_cluster_before[cluster_id]['kendall_tau'] = tau_c
                
                # Improved model per cluster
                per_cluster_after[cluster_id] = {
                    'r2': r2_score(y_val[val_mask], y_pred_cluster_after[val_mask]),
                    'rmse': np.sqrt(mean_squared_error(y_val[val_mask], y_pred_cluster_after[val_mask])),
                    'mae': mean_absolute_error(y_val[val_mask], y_pred_cluster_after[val_mask]),
                }
                
                # Add MAPE
                y_pred_c_after = y_pred_cluster_after[val_mask]
                if nonzero_c.sum() > 0:
                    per_cluster_after[cluster_id]['mape'] = np.mean(np.abs((y_c[nonzero_c] - y_pred_c_after[nonzero_c]) / y_c[nonzero_c])) * 100
                else:
                    per_cluster_after[cluster_id]['mape'] = np.nan
                
                # Add Kendall's Tau
                tau_c_after, _ = kendalltau(y_c, y_pred_c_after)
                per_cluster_after[cluster_id]['kendall_tau'] = tau_c_after
        
        # ===== PRINT RESULTS =====
        print(f"\n{'='*80}")
        print(f"OVERALL SYSTEM PERFORMANCE")
        print(f"Comparison: GLOBAL MODEL → CLUSTER-AWARE IMPROVED")
        print(f"{'='*80}")
        print(f"\n  Metric          Global       Improved     Total Gain")
        print(f"  {'-'*60}")
        print(f"  R²              {r2_before:.4f}       {r2_after:.4f}       {r2_after - r2_before:+.4f}")
        print(f"  RMSE            {rmse_before:.4f}       {rmse_after:.4f}       {rmse_before - rmse_after:+.4f}")
        print(f"  MAE             {mae_before:.4f}       {mae_after:.4f}       {mae_before - mae_after:+.4f}")
        if not np.isnan(mape_before):
            print(f"  MAPE            {mape_before:.2f}%      {mape_after:.2f}%      {mape_before - mape_after:+.2f}%")
        print(f"  Kendall's τ     {tau_before:.4f}       {tau_after:.4f}       {tau_after - tau_before:+.4f}")
        
        improvement_pct = ((r2_after - r2_before) / r2_before) * 100
        print(f"\n  📈 Total R² improvement: {improvement_pct:+.2f}%")
        print(f"     (From Global baseline to Cluster-Aware Improved)")
        
        if improvement_pct > 5:
            print(f"  ✅ Excellent total improvement!")
        elif improvement_pct > 2:
            print(f"  ✅ Good total improvement!")
        elif improvement_pct > 0:
            print(f"  ✅ Modest total improvement")
        else:
            print(f"  ⚠️  No improvement achieved")
        
        print(f"{'='*80}")
        
        # ===== CREATE VISUALIZATIONS =====
        print(f"\nCreating improvement comparison plots...")
        
        # Per-cluster comparison: GLOBAL vs IMPROVED
        ClusterAwareEvaluator.plot_improvement_comparison(
            y_val, y_pred_global, y_pred_cluster_after,  # ← Changed: global instead of cluster_before
            cluster_labels_val, output_path,
            r2_before, r2_after,
            per_cluster_before, per_cluster_after  # ← Pass per-cluster metrics
        )
        
        # Overall comparison
        ClusterAwareEvaluator.plot_improvement_final_comparison(
            metrics_before={
                'r2': r2_before,
                'rmse': rmse_before,
                'mae': mae_before,
                'mape': mape_before,
                'kendall_tau': tau_before
            },
            metrics_after={
                'val_r2': r2_after,
                'val_rmse': rmse_after,
                'val_mae': mae_after,
                'val_mape': mape_after,
                'kendall_tau': tau_after
            },
            output_path=output_path,
            include_mape=False  # Don't include MAPE in comparison
        )
        
        # Three-stage comparison
        ClusterAwareEvaluator.plot_final_three_stage_comparison(
            y_val, y_pred_global, y_pred_cluster_before, y_pred_cluster_after,
            output_path
        )
        
        # ===== SAVE RESULTS =====
        results_df = pd.DataFrame({
            'metric': ['R²', 'RMSE', 'MAE', 'MAPE', "Kendall's τ"],
            'global': [r2_before, rmse_before, mae_before, mape_before, tau_before],
            'improved': [r2_after, rmse_after, mae_after, mape_after, tau_after],
            'total_improvement': [
                r2_after - r2_before, 
                rmse_before - rmse_after,
                mae_before - mae_after,
                mape_before - mape_after if not np.isnan(mape_before) else np.nan,
                tau_after - tau_before
            ]
        })
        
        results_path = os.path.join(output_path, 'improvement_results.csv')
        results_df.to_csv(results_path, index=False)
        print(f"\n✓ Saved results to: {results_path}")


    @staticmethod
    def plot_final_three_stage_comparison(y_val, y_pred_global, y_pred_cluster_before, 
                                        y_pred_cluster_after, output_path):
        """
        Create final 3-panel comparison: Global → Cluster-Aware → Improved.
        Shows the complete evolution of the model.
        """
        from sklearn.metrics import r2_score
        
        # Calculate R² for each stage
        r2_global = r2_score(y_val, y_pred_global)
        r2_cluster_before = r2_score(y_val, y_pred_cluster_before)
        r2_cluster_after = r2_score(y_val, y_pred_cluster_after)
        
        # Create figure with 3 subplots
        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
        
        # Common settings
        perfect_line = np.linspace(0, 1, 100)
        
        # Panel 1: Global Model
        ax = axes[0]
        ax.scatter(y_val, y_pred_global, alpha=0.5, s=20, color='steelblue', edgecolors='none')
        ax.plot(perfect_line, perfect_line, 'r--', linewidth=2, label='Perfect', zorder=5)
        ax.set_xlabel('True Score', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Score', fontsize=12, fontweight='bold')
        ax.set_title(f'Global Model\nR² = {r2_global:.4f}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        
        # Panel 2: Cluster-Aware (Before Improvements)
        ax = axes[1]
        ax.scatter(y_val, y_pred_cluster_before, alpha=0.5, s=20, color='green', edgecolors='none')
        ax.plot(perfect_line, perfect_line, 'r--', linewidth=2, label='Perfect', zorder=5)
        ax.set_xlabel('True Score', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Score', fontsize=12, fontweight='bold')
        ax.set_title(f'Cluster-Aware Model (Original)\nR² = {r2_cluster_before:.4f}', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        
        # Add improvement annotation
        improvement_1 = r2_cluster_before - r2_global
        ax.text(0.05, 0.95, f'Improvement: {improvement_1:+.4f} ({improvement_1/r2_global*100:+.2f}%)',
            transform=ax.transAxes, fontsize=10, fontweight='bold',
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        
        # Panel 3: Cluster-Aware (After Improvements)
        ax = axes[2]
        ax.scatter(y_val, y_pred_cluster_after, alpha=0.5, s=20, color='darkgreen', edgecolors='none')
        ax.plot(perfect_line, perfect_line, 'r--', linewidth=2, label='Perfect', zorder=5)
        ax.set_xlabel('True Score', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted Score', fontsize=12, fontweight='bold')
        ax.set_title(f'Cluster-Aware Model (Improved)\nR² = {r2_cluster_after:.4f}', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        
        # Add improvement annotation
        improvement_2 = r2_cluster_after - r2_cluster_before
        total_improvement = r2_cluster_after - r2_global
        ax.text(0.05, 0.95, 
            f'Additional: {improvement_2:+.4f} ({improvement_2/r2_cluster_before*100:+.2f}%)\n'
            f'Total: {total_improvement:+.4f} ({total_improvement/r2_global*100:+.2f}%)',
            transform=ax.transAxes, fontsize=10, fontweight='bold',
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
        
        plt.tight_layout()
        
        path = os.path.join(output_path, 'final_three_stage_comparison.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close()

    @staticmethod
    def analyze_and_improve_clusters(cluster_quality_df, 
                                X_train, y_train, cluster_labels_train,
                                X_val, y_val, cluster_labels_val,
                                cluster_model, feature_names,
                                output_path,
                                y_pred_global_val=None):
        """
        Automatically decide which improvement strategy to apply per cluster.
        
        Decision rules:
        1. Hyperparameter tuning: Poor performance OR poor cohesion
        2. Regularization: Overfitting detected  
        3. Ensemble: Small size + borderline performance
        4. No action: Good performance
        
        NOTE: Sub-clustering has been disabled as it degraded performance in testing.
        """
        
        print("\n" + "="*80)
        print("=== AUTOMATIC CLUSTER IMPROVEMENT SYSTEM ===")
        print("="*80)
        
        improvement_plan = {}
        
        for _, row in cluster_quality_df.iterrows():
            cluster_id = int(row['cluster_id'])
            
            print(f"\n{'─'*80}")
            print(f"CLUSTER {cluster_id} - Decision Analysis")
            print(f"{'─'*80}")
            
            # Extract metrics
            n_train = row['n_train']
            val_r2 = row['val_r2']
            gap = row['gap']
            cv = row['cv_score']
            silhouette = row['silhouette']
            
            print(f"Metrics:")
            print(f"  Size:       {n_train}")
            print(f"  Val R²:     {val_r2:.4f}")
            print(f"  Gap:        {gap:.4f}")
            print(f"  CV:         {cv:.4f}")
            print(f"  Silhouette: {silhouette:.4f}")
            
            # ===== DECISION LOGIC =====
            
            # Rule 1: HYPERPARAMETER TUNING (EXPANDED)
            # Conditions: Poor R² OR Poor cohesion
            if (val_r2 < 0.5 or silhouette < -0.1) and n_train > 500:
                print(f"\n✅ DECISION: HYPERPARAMETER TUNING")
                
                # Determine reason(s)
                reasons = []
                if val_r2 < 0.5:
                    reasons.append(f"Poor R² ({val_r2:.4f})")
                if silhouette < -0.1:
                    reasons.append(f"Poor cohesion (silhouette={silhouette:.4f})")
                
                print(f"   Reason: {' + '.join(reasons)}")
                print(f"   - Size > 500 ({n_train})")
                
                # Decide tuning intensity based on severity
                if val_r2 < 0.3 or silhouette < -0.5:
                    n_iter = 100  # Aggressive search
                    print(f"   → Using aggressive search (100 iterations)")
                else:
                    n_iter = 50   # Moderate search
                    print(f"   → Using moderate search (50 iterations)")
                
                improvement_plan[cluster_id] = {
                    'strategy': 'hyperparameter-tuning',
                    'n_iterations': n_iter,
                    'reason': ' + '.join(reasons)
                }
            
            # Rule 2: REGULARIZATION BOOST (for overfitting)
            # Conditions: Large gap + Good R²
            elif (gap > 0.15 and val_r2 > 0.4):
                print(f"\n✅ DECISION: REGULARIZATION BOOST")
                print(f"   Reason: Overfitting detected")
                print(f"   - Gap > 0.15 ({gap:.4f})")
                print(f"   - Val R² > 0.4 ({val_r2:.4f})")
                
                improvement_plan[cluster_id] = {
                    'strategy': 'regularization',
                    'focus': 'reduce_overfitting',
                    'reason': 'Overfitting (large train-val gap)'
                }
            
            # Rule 3: ENSEMBLE
            # Conditions: Small size + Borderline performance
            elif (n_train < 600 and 0.4 < val_r2 < 0.6):
                print(f"\n✅ DECISION: ENSEMBLE")
                print(f"   Reason: Small cluster with borderline performance")
                print(f"   - Size < 600 ({n_train})")
                print(f"   - 0.4 < R² < 0.6 ({val_r2:.4f})")
                
                improvement_plan[cluster_id] = {
                    'strategy': 'ensemble',
                    'n_models': 5,
                    'reason': 'Small size, ensemble can help stability'
                }
            
            # Rule 4: NO ACTION NEEDED
            else:
                print(f"\n✅ DECISION: NO ACTION")
                print(f"   Reason: Cluster performing adequately")
                print(f"   - Val R² = {val_r2:.4f}")
                print(f"   - Silhouette = {silhouette:.4f}")
                
                improvement_plan[cluster_id] = {
                    'strategy': 'none',
                    'reason': 'Performing adequately'
                }
        
        # ===== SUMMARY OF PLAN =====
        print(f"\n{'='*80}")
        print("IMPROVEMENT PLAN SUMMARY")
        print(f"{'='*80}")
        
        strategy_counts = {}
        for cid, plan in improvement_plan.items():
            strategy = plan['strategy']
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        
        print(f"\nStrategies to apply:")
        for strategy, count in strategy_counts.items():
            print(f"  {strategy:25s}: {count} cluster(s)")
        
        print(f"\nDetailed plan:")
        for cid, plan in improvement_plan.items():
            print(f"  Cluster {cid}: {plan['strategy']:25s} ({plan['reason']})")
        
        # ===== EXECUTE IMPROVEMENTS =====
        print(f"\n{'='*80}")
        print("EXECUTING IMPROVEMENTS")
        print(f"{'='*80}")
        
        improved_models = {}
        subclustering_info = {}  # Keep empty for compatibility
        
        for cluster_id, plan in improvement_plan.items():
            strategy = plan['strategy']
            
            # Sub-clustering has been REMOVED - it degraded performance
            # All problematic clusters now use hyperparameter tuning
            
            if strategy == 'hyperparameter-tuning':
                print(f"\n{'='*60}")
                print(f"Applying HYPERPARAMETER TUNING to Cluster {cluster_id}")
                print(f"{'='*60}")
                
                improved_model = ClusterAwareEvaluator.apply_hyperparameter_tuning(
                    cluster_id,
                    n_iterations=plan['n_iterations'],
                    X_train=X_train, y_train=y_train,
                    cluster_labels_train=cluster_labels_train,
                    X_val=X_val, y_val=y_val,
                    cluster_labels_val=cluster_labels_val,
                    cluster_model=cluster_model
                )
                
                improved_models[cluster_id] = improved_model
                
            elif strategy == 'regularization':
                print(f"\n{'='*60}")
                print(f"Applying REGULARIZATION BOOST to Cluster {cluster_id}")
                print(f"{'='*60}")
                
                improved_model = ClusterAwareEvaluator.apply_regularization_boost(
                    cluster_id,
                    X_train=X_train, y_train=y_train,
                    cluster_labels_train=cluster_labels_train,
                    X_val=X_val, y_val=y_val,
                    cluster_labels_val=cluster_labels_val,
                    cluster_model=cluster_model
                )
                
                improved_models[cluster_id] = improved_model
                
            elif strategy == 'ensemble':
                print(f"\n{'='*60}")
                print(f"Applying ENSEMBLE to Cluster {cluster_id}")
                print(f"{'='*60}")
                
                ensemble_models = ClusterAwareEvaluator.apply_ensemble(
                    cluster_id,
                    n_models=plan['n_models'],
                    X_train=X_train, y_train=y_train,
                    cluster_labels_train=cluster_labels_train,
                    X_val=X_val, y_val=y_val,
                    cluster_labels_val=cluster_labels_val,
                    cluster_model=cluster_model
                )
                
                improved_models[cluster_id] = ensemble_models
        
        # ===== FINAL EVALUATION =====
        print(f"\n{'='*80}")
        print("FINAL EVALUATION - BEFORE vs AFTER")
        print(f"{'='*80}")
        
        # Calculate overall improvement
        ClusterAwareEvaluator.evaluate_overall_improvement(
            improved_models, subclustering_info,
            X_train, y_train, cluster_labels_train,
            X_val, y_val, cluster_labels_val,
            cluster_model, output_path,
            y_pred_global_val=y_pred_global_val 
        )
        
        return improvement_plan, improved_models, subclustering_info



    @staticmethod
    def apply_subclustering(cluster_id, n_subclusters, 
                       X_train, y_train, cluster_labels_train,
                       X_val, y_val, cluster_labels_val,
                       cluster_model, output_path):
        """
        Apply K-means sub-clustering to a specific cluster.
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_samples
        
        # Get data for this cluster
        train_mask = cluster_labels_train == cluster_id
        val_mask = cluster_labels_val == cluster_id
        
        X_train_cluster = X_train[train_mask]
        y_train_cluster = y_train[train_mask]
        X_val_cluster = X_val[val_mask]
        y_val_cluster = y_val[val_mask]
        
        print(f"Original cluster size: {len(X_train_cluster)} train, {len(X_val_cluster)} val")
        
        # Current performance
        y_pred_current = cluster_model.cluster_models[cluster_id].predict(X_val_cluster)
        r2_current = r2_score(y_val_cluster, y_pred_current)
        print(f"Current R²: {r2_current:.4f}")
        
        # Apply K-means
        print(f"\nApplying K-means with k={n_subclusters}...")
        kmeans_sub = KMeans(n_clusters=n_subclusters, random_state=42, n_init=100)
        subcluster_labels_train = kmeans_sub.fit_predict(X_train_cluster)
        subcluster_labels_val = kmeans_sub.predict(X_val_cluster)
        
        # Show distribution
        print(f"\nSub-cluster distribution:")
        for sub_id in range(n_subclusters):
            n_train_sub = (subcluster_labels_train == sub_id).sum()
            n_val_sub = (subcluster_labels_val == sub_id).sum()
            
            # Calculate mean score
            mean_score_sub = y_train_cluster[subcluster_labels_train == sub_id].mean()
            
            print(f"  Sub {sub_id}: {n_train_sub:4d} train, {n_val_sub:3d} val | Mean score: {mean_score_sub:.4f}")
        
        # Calculate silhouette for sub-clusters
        if len(X_train_cluster) > n_subclusters:
            silhouette_scores = silhouette_samples(X_train_cluster, subcluster_labels_train)
            print(f"\nSub-clustering quality:")
            print(f"  Mean silhouette: {silhouette_scores.mean():.4f}")
            print(f"  Well-assigned:   {(silhouette_scores > 0).mean()*100:.1f}%")
        
        # Train models for each sub-cluster
        print(f"\nTraining {n_subclusters} sub-cluster models...")
        subcluster_models = {}
        subcluster_stats = []
        
        for sub_id in range(n_subclusters):
            sub_train_mask = subcluster_labels_train == sub_id
            sub_val_mask = subcluster_labels_val == sub_id
            
            X_train_sub = X_train_cluster[sub_train_mask]
            y_train_sub = y_train_cluster[sub_train_mask]
            X_val_sub = X_val_cluster[sub_val_mask]
            y_val_sub = y_val_cluster[sub_val_mask]
            
            if len(X_train_sub) < 20:
                print(f"  Sub {sub_id}: Too small ({len(X_train_sub)}), skipping")
                continue
            
            # Train model
            model_sub = xgb.XGBRegressor(
                n_estimators=60,
                max_depth=3,
                learning_rate=0.05,
                min_child_weight=10,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=42
            )
            
            model_sub.fit(X_train_sub, y_train_sub)
            
            # Evaluate
            y_pred_train_sub = model_sub.predict(X_train_sub)
            y_pred_val_sub = model_sub.predict(X_val_sub)
            
            train_r2_sub = r2_score(y_train_sub, y_pred_train_sub)
            val_r2_sub = r2_score(y_val_sub, y_pred_val_sub)
            val_rmse_sub = np.sqrt(mean_squared_error(y_val_sub, y_pred_val_sub))
            
            print(f"  Sub {sub_id}: Train R²={train_r2_sub:.4f}, Val R²={val_r2_sub:.4f}, RMSE={val_rmse_sub:.4f}")
            
            subcluster_models[sub_id] = model_sub
            subcluster_stats.append({
                'sub_id': sub_id,
                'n_train': len(X_train_sub),
                'n_val': len(X_val_sub),
                'val_r2': val_r2_sub,
                'val_rmse': val_rmse_sub
            })
        
        # Overall performance with sub-clustering
        y_pred_val_subclustered = np.zeros(len(y_val_cluster))
        for sub_id, model_sub in subcluster_models.items():
            sub_val_mask = subcluster_labels_val == sub_id
            if sub_val_mask.sum() > 0:
                y_pred_val_subclustered[sub_val_mask] = model_sub.predict(X_val_cluster[sub_val_mask])
        
        r2_after = r2_score(y_val_cluster, y_pred_val_subclustered)
        rmse_after = np.sqrt(mean_squared_error(y_val_cluster, y_pred_val_subclustered))
        
        print(f"\n{'='*60}")
        print(f"RESULTS:")
        print(f"  Before sub-clustering: R²={r2_current:.4f}")
        print(f"  After sub-clustering:  R²={r2_after:.4f}")
        print(f"  Improvement:           {r2_after - r2_current:+.4f}")
        print(f"{'='*60}")
        
        # Save
        result = {
            'cluster_id': cluster_id,
            'n_subclusters': n_subclusters,
            'r2_before': r2_current,
            'r2_after': r2_after,
            'improvement': r2_after - r2_current,
            'kmeans': kmeans_sub,
            'models': subcluster_models,
            'labels_train': subcluster_labels_train,
            'labels_val': subcluster_labels_val,
            'stats': subcluster_stats
        }
        
        # Save models
        subcluster_dir = os.path.join(output_path, f'subcluster_{cluster_id}')
        os.makedirs(subcluster_dir, exist_ok=True)
        
        # Save kmeans
        import pickle
        with open(os.path.join(subcluster_dir, 'kmeans.pkl'), 'wb') as f:
            pickle.dump(kmeans_sub, f)
        
        # Save models
        for sub_id, model in subcluster_models.items():
            model_path = os.path.join(subcluster_dir, f'model_sub_{sub_id}.pkl')
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
        
        print(f"✓ Saved sub-cluster models to: {subcluster_dir}")
        
        return result


    @staticmethod
    def apply_hyperparameter_tuning(cluster_id, n_iterations,
                               X_train, y_train, cluster_labels_train,
                               X_val, y_val, cluster_labels_val,
                               cluster_model):
        """
        Apply aggressive hyperparameter tuning to a specific cluster.
        """
        from sklearn.model_selection import ParameterSampler
        
        # Get cluster data
        train_mask = cluster_labels_train == cluster_id
        val_mask = cluster_labels_val == cluster_id
        
        X_train_c = X_train[train_mask]
        y_train_c = y_train[train_mask]
        X_val_c = X_val[val_mask]
        y_val_c = y_val[val_mask]
        
        print(f"Cluster size: {len(X_train_c)} train, {len(X_val_c)} val")
        
        # Current performance
        y_pred_current = cluster_model.cluster_models[cluster_id].predict(X_val_c)
        r2_current = r2_score(y_val_c, y_pred_current)
        rmse_current = np.sqrt(mean_squared_error(y_val_c, y_pred_current))
        print(f"Current: R²={r2_current:.4f}, RMSE={rmse_current:.4f}")
        
        # Expanded parameter grid
        param_distributions = {
            'n_estimators': [40, 60, 80, 100, 120],
            'max_depth': [2, 3, 4, 5],
            'learning_rate': [0.01, 0.03, 0.05, 0.1],
            'min_child_weight': [5, 10, 15, 20, 30],
            'subsample': [0.6, 0.7, 0.8, 0.9],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9],
            'reg_alpha': [0.1, 0.5, 1.0, 2.0, 3.0],
            'reg_lambda': [1.0, 2.0, 3.0, 5.0, 7.0]
        }
        
        print(f"\nSearching {n_iterations} parameter combinations...")
        
        # Random search
        param_list = list(ParameterSampler(param_distributions, n_iter=n_iterations, random_state=42))
        
        best_score = r2_current
        best_params = None
        best_model = None
        
        for i, params in enumerate(param_list):
            if (i+1) % 10 == 0:
                print(f"  Progress: {i+1}/{n_iterations} | Best so far: R²={best_score:.4f}")
            
            # Train model
            model = xgb.XGBRegressor(**params, random_state=42)
            
            try:
                model.fit(X_train_c, y_train_c, verbose=False)
                
                # Evaluate
                y_pred = model.predict(X_val_c)
                score = r2_score(y_val_c, y_pred)
                
                if score > best_score:
                    best_score = score
                    best_params = params
                    best_model = model
            except Exception as e:
                continue
        
        if best_model is None:
            print(f"\n⚠️  No improvement found, keeping original model")
            return cluster_model.cluster_models[cluster_id]
        
        # Final evaluation
        y_pred_best = best_model.predict(X_val_c)
        r2_best = r2_score(y_val_c, y_pred_best)
        rmse_best = np.sqrt(mean_squared_error(y_val_c, y_pred_best))
        
        print(f"\n{'='*60}")
        print(f"RESULTS:")
        print(f"  Before: R²={r2_current:.4f}, RMSE={rmse_current:.4f}")
        print(f"  After:  R²={r2_best:.4f}, RMSE={rmse_best:.4f}")
        print(f"  Improvement: R² {r2_best - r2_current:+.4f}, RMSE {rmse_best - rmse_current:+.4f}")
        print(f"\nBest parameters:")
        for param, value in best_params.items():
            print(f"  {param:20s}: {value}")
        print(f"{'='*60}")
        
        return best_model


    @staticmethod
    def apply_regularization_boost(cluster_id,
                            X_train, y_train, cluster_labels_train,
                            X_val, y_val, cluster_labels_val,
                            cluster_model):
        """
        Apply stronger regularization to reduce overfitting.
        """
        # Get cluster data
        train_mask = cluster_labels_train == cluster_id
        val_mask = cluster_labels_val == cluster_id
        
        X_train_c = X_train[train_mask]
        y_train_c = y_train[train_mask]
        X_val_c = X_val[val_mask]
        y_val_c = y_val[val_mask]
        
        # Current performance
        y_pred_train_current = cluster_model.cluster_models[cluster_id].predict(X_train_c)
        y_pred_val_current = cluster_model.cluster_models[cluster_id].predict(X_val_c)
        
        train_r2_current = r2_score(y_train_c, y_pred_train_current)
        val_r2_current = r2_score(y_val_c, y_pred_val_current)
        gap_current = train_r2_current - val_r2_current
        
        print(f"Current: Train R²={train_r2_current:.4f}, Val R²={val_r2_current:.4f}, Gap={gap_current:.4f}")
        
        # Try different regularization levels
        print(f"\nTrying different regularization levels...")
        
        best_gap = gap_current
        best_val_r2 = val_r2_current
        best_model = None
        
        reg_configs = [
            {'reg_alpha': 2.0, 'reg_lambda': 3.0, 'min_child_weight': 20},
            {'reg_alpha': 3.0, 'reg_lambda': 5.0, 'min_child_weight': 25},
            {'reg_alpha': 5.0, 'reg_lambda': 7.0, 'min_child_weight': 30},
            {'reg_alpha': 1.0, 'reg_lambda': 10.0, 'min_child_weight': 15},
        ]
        
        for i, reg_config in enumerate(reg_configs, 1):
            model = xgb.XGBRegressor(
                n_estimators=60,
                max_depth=2,  # Reduce complexity
                learning_rate=0.05,
                subsample=0.7,  # More aggressive subsampling
                colsample_bytree=0.7,
                **reg_config,
                random_state=42
            )
            
            model.fit(X_train_c, y_train_c, verbose=False)
            
            y_pred_train = model.predict(X_train_c)
            y_pred_val = model.predict(X_val_c)
            
            train_r2 = r2_score(y_train_c, y_pred_train)
            val_r2 = r2_score(y_val_c, y_pred_val)
            gap = train_r2 - val_r2
            
            print(f"  Config {i}: Train R²={train_r2:.4f}, Val R²={val_r2:.4f}, Gap={gap:.4f}")
            
            # Best = smallest gap while maintaining good val R²
            if gap < best_gap and val_r2 >= val_r2_current - 0.05:
                best_gap = gap
                best_val_r2 = val_r2
                best_model = model
        
        if best_model is None:
            print(f"\n⚠️  No improvement, keeping original model")
            return cluster_model.cluster_models[cluster_id]
        
        print(f"\n{'='*60}")
        print(f"RESULTS:")
        print(f"  Before: Gap={gap_current:.4f}, Val R²={val_r2_current:.4f}")
        print(f"  After:  Gap={best_gap:.4f}, Val R²={best_val_r2:.4f}")
        print(f"  Gap reduced by: {gap_current - best_gap:.4f}")
        print(f"{'='*60}")
        
        return best_model




    @staticmethod
    def apply_ensemble(cluster_id, n_models,
                X_train, y_train, cluster_labels_train,
                X_val, y_val, cluster_labels_val,
                cluster_model):
        """
        Create ensemble of models for better stability.
        """
        # Get cluster data
        train_mask = cluster_labels_train == cluster_id
        val_mask = cluster_labels_val == cluster_id
        
        X_train_c = X_train[train_mask]
        y_train_c = y_train[train_mask]
        X_val_c = X_val[val_mask]
        y_val_c = y_val[val_mask]
        
        # Current performance
        y_pred_current = cluster_model.cluster_models[cluster_id].predict(X_val_c)
        r2_current = r2_score(y_val_c, y_pred_current)
        rmse_current = np.sqrt(mean_squared_error(y_val_c, y_pred_current))
        
        print(f"Current: R²={r2_current:.4f}, RMSE={rmse_current:.4f}")
        print(f"\nTraining {n_models} models for ensemble...")
        
        # Train multiple models
        models = []
        individual_scores = []
        
        for i in range(n_models):
            print(f"  Model {i+1}/{n_models}...", end='')
            
            model = xgb.XGBRegressor(
                n_estimators=60,
                max_depth=3,
                learning_rate=0.05,
                min_child_weight=10,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=42 + i  # Different seed
            )
            
            model.fit(X_train_c, y_train_c, verbose=False)
            models.append(model)
            
            # Individual score
            y_pred_individual = model.predict(X_val_c)
            r2_individual = r2_score(y_val_c, y_pred_individual)
            individual_scores.append(r2_individual)
            
            print(f" R²={r2_individual:.4f}")
        
        # Ensemble prediction
        y_preds = np.array([m.predict(X_val_c) for m in models])
        y_pred_ensemble = y_preds.mean(axis=0)
        
        r2_ensemble = r2_score(y_val_c, y_pred_ensemble)
        rmse_ensemble = np.sqrt(mean_squared_error(y_val_c, y_pred_ensemble))
        
        print(f"\n{'='*60}")
        print(f"RESULTS:")
        print(f"  Single model:   R²={r2_current:.4f}, RMSE={rmse_current:.4f}")
        print(f"  Ensemble ({n_models}):  R²={r2_ensemble:.4f}, RMSE={rmse_ensemble:.4f}")
        print(f"  Improvement:    R² {r2_ensemble - r2_current:+.4f}, RMSE {rmse_ensemble - rmse_current:+.4f}")
        print(f"\n  Individual model R²: {np.mean(individual_scores):.4f} ± {np.std(individual_scores):.4f}")
        print(f"{'='*60}")
        
        # Return wrapped ensemble
        class EnsembleWrapper:
            def __init__(self, models):
                self.models = models
            
            def predict(self, X):
                preds = np.array([m.predict(X) for m in self.models])
                return preds.mean(axis=0)
        
        return EnsembleWrapper(models)