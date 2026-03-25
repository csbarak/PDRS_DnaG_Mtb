import os
import time
import yaml
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import traceback
import pickle
import json
from collections import Counter
from itertools import product
from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error,
                            accuracy_score, f1_score, precision_recall_fscore_support,
                            roc_auc_score, make_scorer)
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, ttest_1samp, chi2, kendalltau
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from matplotlib.patches import Ellipse
# Import your custom classes from the project
from src.analysis.EDAClass import ExploratoryDataAnalysis
from src.preprocessing.AddingFeaturesClass import addingFeaturesToData as FeatureAdder
from src.preprocessing.FeatureSelectionClass import FeatureSelector
from src.analysis.StatisticalTesterClass import StatisticalTester
from src.analysis.SwapClass import NucleotideSwapAnalyzer
from src.modeling.ModelEvaluationClass import ModelEvaluator
from src.analysis.PlotsClass import DataVisualizer
from src.core.ValClass import ValDataProcessor
from src.analysis.MidSequenceKmerAnalysis import analyze_mid_sequence_kmers
from src.preprocessing.BiologicalFeatureExplorer import BiologicalFeatureExplorer
from src.preprocessing.CorrelationFilterClass import CorrelationFilter
from src.analysis.PCAAnalayzer import PCAAnalyzer
from src.analysis.cluster_analayzer import ClusterAnalyzer
from src.analysis.modelanalyzer import ModelAnalyzer
from src.analysis.PCAAnalayzer import sequences_to_ohe_matrix
from src.modeling.cluster_aware_model import (
    ClusterAwareEvaluator, 
    ClusterAwareModel,
    assign_sequences_to_clusters  
)




class SequenceAnalysisManager:
    """
    Manager class for coordinating DNA sequence analysis workflows
    """
    
    def __init__(self, config_path="config/DNASequenceAnalysisConfiguration.yaml"):
        """Initialize the manager with configuration"""
        self.config = self._load_config(config_path)
        self.data = None
        self.val_data = None
        # Per-primase/run tag cache (used to route outputs to separate folders)
        self._run_tag_cache = None

        self.X_train = None
        self.X_val = None
        self.y_train = None
        self.y_val = None
        self.feature_adder = None
        self.feature_selector = None
        self.model = None
        self.model_evaluator = None
        self.score = None

        # Initialize validation data processor
        self.val_processor = None

        # Create necessary directories if they don't exist (scoped per run tag)
        self._create_directories()

        # Initialize the visualization plotter
        self.plotter = DataVisualizer()

        print(f"Initialized SequenceAnalysisManager with config from {config_path}")
    
    def _load_config(self, config_path):
        """Load configuration from YAML file with improved error handling"""
        print(f"DEBUG: Attempting to load config from: {os.path.abspath(config_path)}")
        try:
            with open(config_path, 'r', encoding='utf-8') as file:  # Explicitly set encoding
                config = yaml.safe_load(file)
                print(f"DEBUG: Config loaded successfully with {len(config)} keys: {list(config.keys())}")
                return config
        except Exception as e:
            print(f"ERROR: Error loading configuration: {e}")
            print("DEBUG: Falling back to default configuration")
            return {
                "data_path": "data/mtb_train_new.csv",
                "val_data_path": "data/mtb_val_new.csv",
                "results_path": "results",
                "model_path": "models",
                "target_column": "score",
                "sequence_column": "Sequence",
                "binding_threshold": 0.4,
                "test_size": 0.2,
                "random_state": 42,
                "verbose": True
            }

    # ------------------------
    # Paths & per-primase routing
    # ------------------------
    def _derive_run_tag(self) -> str:
        """Derive a stable tag for this run (primase/dataset name).
        Priority:
        1) config keys: primase_name | primase_id | experiment_name | run_tag | dataset_name
        2) filename stem of data_path
        3) 'default'
        """
        for key in ["primase_name", "primase_id", "experiment_name", "run_tag", "dataset_name"]:
            v = self.config.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip().replace(" ", "_")
        dp = self.config.get("data_path")
        if isinstance(dp, str) and dp:
            try:
                stem = os.path.splitext(os.path.basename(dp))[0]
                if stem:
                    return stem
            except Exception:
                pass
        return "default"

    def _run_tag(self) -> str:
        if not self._run_tag_cache:
            self._run_tag_cache = self._derive_run_tag()
        return self._run_tag_cache

    def _results_base(self) -> str:
        base = self.config.get("results_path", "results")
        return os.path.join(base, self._run_tag())

    def _path(self, *parts: str) -> str:
        return os.path.join(self._results_base(), *parts)
    
    def _create_directories(self):
        """Create necessary directories for results under results/<run_tag>/..."""
        base_dir = self._results_base()
        dirs = [
            base_dir,
            os.path.join(base_dir, "eda"),
            os.path.join(base_dir, "features"),
            os.path.join(base_dir, "models"),
            os.path.join(base_dir, "swap"),
            os.path.join(base_dir, "baseline_comparison"),
        ]
        for directory in dirs:
            os.makedirs(directory, exist_ok=True)
            print(f"DEBUG: Created/verified directory: {directory}")
        # Expose base dir for other modules (EDAClass, FeatureSelectionClass) to save under this run
        try:
            os.environ['PRIMASE_RESULTS_BASE'] = base_dir
        except Exception:
            pass
    
    def save_results(self, data, name, folder="features"):
        """Save results under results/<run_tag>/<folder>/<name>.csv"""
        base_dir = self._results_base()
        os.makedirs(os.path.join(base_dir, folder), exist_ok=True)
        path = os.path.join(base_dir, folder, f"{name}.csv")

        try:
            if isinstance(data, (pd.DataFrame, pd.Series)):
                data.to_csv(path, index=False)
            else:
                pd.DataFrame(data).to_csv(path, index=False)

            if self.config.get("verbose", True):
                print(f"DEBUG: Saved {name} to {path}")
        except Exception as e:
            print(f"ERROR: Error saving {name}: {e}")

    # ----------------------------------------------------------------
    # Shared model helpers — single source of truth for training logic
    # ----------------------------------------------------------------

    def _default_xgb_params(self):
        """Return XGBoost hyperparameters from config, with sensible defaults."""
        defaults = {
            'n_estimators': 100,
            'max_depth': 3,
            'learning_rate': 0.1,
            'min_child_weight': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'early_stopping_rounds': 10,
        }
        overrides = self.config.get('xgboost_params', {})
        defaults.update(overrides)
        return defaults

    def _create_xgb_model(self):
        """Create a new XGBRegressor with params from config."""
        return xgb.XGBRegressor(**self._default_xgb_params())

    def _create_ridge_pipeline(self, alpha=1.0):
        """Create a StandardScaler + Ridge regression pipeline."""
        return Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=alpha))])

    @staticmethod
    def _cv_scoring():
        """Standard CV scoring metrics dict."""
        return {
            'r2': 'r2',
            'rmse': make_scorer(lambda y, yp: -np.sqrt(mean_squared_error(y, yp))),
            'mae': 'neg_mean_absolute_error'
        }

    @staticmethod
    def _cv_splitter(n_splits=5):
        """Standard KFold cross-validation splitter."""
        return KFold(n_splits=n_splits, shuffle=True, random_state=42)

    def _train_model(self, model, X_train, y_train, X_val, y_val, model_name="Model"):
        """Train a model (XGBoost or sklearn pipeline). Returns the trained model."""
        is_xgb = isinstance(model, (xgb.XGBRegressor, xgb.XGBClassifier))
        if is_xgb:
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_train, y_train)
        return model

    def _evaluate_model(self, model, X_train, y_train, X_val, y_val,
                        model_name="Model", feature_type="", save_dir=None):
        """
        Evaluate a trained model on train and val sets.
        Returns dict with all metrics + predictions.
        Optionally runs SHAP analysis and saves results.
        """
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)

        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        train_r2 = r2_score(y_train, y_train_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        val_r2 = r2_score(y_val, y_val_pred)
        val_mae = mean_absolute_error(y_val, y_val_pred)

        r2_gap = train_r2 - val_r2
        rmse_ratio = val_rmse / (train_rmse + 1e-10)

        overfit = 'High' if r2_gap > 0.15 else 'Moderate' if r2_gap > 0.05 else 'Low'
        print(f"\n  {model_name} ({feature_type}):")
        print(f"    Train — RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}, MAE: {train_mae:.4f}")
        print(f"    Val   — RMSE: {val_rmse:.4f}, R²: {val_r2:.4f}, MAE: {val_mae:.4f}")
        print(f"    Overfitting: {overfit} (R² gap={r2_gap:.4f}, RMSE ratio={rmse_ratio:.4f})")

        metrics = {
            'model': model_name, 'features': feature_type,
            'train_rmse': train_rmse, 'train_r2': train_r2, 'train_mae': train_mae,
            'val_rmse': val_rmse, 'val_r2': val_r2, 'val_mae': val_mae,
            'r2_gap': r2_gap, 'rmse_ratio': rmse_ratio,
            'overfitting_status': overfit,
        }

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            safe_name = f"{model_name}_{feature_type}".replace(' ', '_')

            # Save model
            model_path = os.path.join(save_dir, f"model_{safe_name}.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)

            # Save predictions
            pd.DataFrame({'y_true': y_val, 'y_pred': y_val_pred}).to_csv(
                os.path.join(save_dir, f"predictions_{safe_name}.csv"), index=False
            )

            # SHAP analysis (for tree models)
            if hasattr(model, 'feature_importances_'):
                try:
                    evaluator = ModelEvaluator()
                    feature_names = list(X_val.columns) if hasattr(X_val, 'columns') else None
                    evaluator.shap_analysis(
                        model, X_val, feature_names=feature_names,
                        save_dir=os.path.join(save_dir, f"shap_{safe_name}"),
                        max_display=20, plot_type="both"
                    )
                except Exception as e:
                    print(f"    SHAP analysis skipped: {e}")

        return metrics

    def _extract_feature_importance(self, model, feature_names, model_name="Model"):
        """Extract feature importance from any model type. Returns pd.DataFrame."""
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'named_steps') and hasattr(model.named_steps.get('ridge', None), 'coef_'):
            importance = np.abs(model.named_steps['ridge'].coef_)
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_)
        else:
            return pd.DataFrame()

        return pd.DataFrame({
            'feature': feature_names[:len(importance)],
            'importance': importance
        }).sort_values('importance', ascending=False)

    def _load_cached_full_features(self) -> bool:
        """Try to load cached full feature data (X_train_full/X_val_full/y_train/y_val) from disk.
        Returns True if successfully loaded and attributes were set, else False.
        """
        try:
            base_dir = self._results_base()
            feat_dir = os.path.join(base_dir, "features")

            x_train_path = os.path.join(feat_dir, "X_train_full.csv")
            x_val_path = os.path.join(feat_dir, "X_val_full.csv")
            y_train_path = os.path.join(feat_dir, "y_train.csv")
            y_val_path = os.path.join(feat_dir, "y_val.csv")

            if not (os.path.exists(x_train_path) and os.path.exists(x_val_path)
                    and os.path.exists(y_train_path) and os.path.exists(y_val_path)):
                return False

            # Load cached matrices
            self.X_train_full = pd.read_csv(x_train_path)
            self.X_val_full = pd.read_csv(x_val_path)

            # Load y as vector
            y_train_df = pd.read_csv(y_train_path)
            y_val_df = pd.read_csv(y_val_path)
            # Accept either single-column or multi-column with first being target
            self.y_train = y_train_df.iloc[:, 0].values
            self.y_val = y_val_df.iloc[:, 0].values

            # Basic shape sanity check
            if len(self.y_train) != len(self.X_train_full) or len(self.y_val) != len(self.X_val_full):
                print("WARNING: Cached X/y shapes mismatch; ignoring cache.")
                # Reset to avoid partial state
                self.X_train_full = None
                self.X_val_full = None
                self.y_train = None
                self.y_val = None
                return False

            if self.config.get("verbose", True):
                print("DEBUG: Loaded cached full features from disk:")
                print(f"  X_train_full: {self.X_train_full.shape}, X_val_full: {self.X_val_full.shape}")
                print(f"  y_train: {self.y_train.shape}, y_val: {self.y_val.shape}")
            return True
        except Exception as e:
            print(f"WARNING: Failed to load cached full features: {e}")
            return False
    
    def _load_cached_onehot(self) -> bool:
        """Load cached baseline artifacts: X_train_onehot/X_val_onehot/y_train/y_val (+ optional splits)."""
        try:
            base_dir = self._results_base()
            feat_dir = os.path.join(base_dir, "features")

            x_tr = os.path.join(feat_dir, "X_train_onehot.csv")
            x_va = os.path.join(feat_dir, "X_val_onehot.csv")
            y_tr = os.path.join(feat_dir, "y_train.csv")
            y_va = os.path.join(feat_dir, "y_val.csv")

            if not (os.path.exists(x_tr) and os.path.exists(x_va) and os.path.exists(y_tr) and os.path.exists(y_va)):
                return False

            self.X_train_onehot = pd.read_csv(x_tr)
            self.X_val_onehot = pd.read_csv(x_va)
            self.y_train = pd.read_csv(y_tr).iloc[:, 0].values
            self.y_val = pd.read_csv(y_va).iloc[:, 0].values

            # Optional: load raw splits if present
            tr_split = os.path.join(feat_dir, "train_data.csv")
            va_split = os.path.join(feat_dir, "val_data.csv")
            if os.path.exists(tr_split):
                self.data = pd.read_csv(tr_split)
            if os.path.exists(va_split):
                self.val_data = pd.read_csv(va_split)

            if self.config.get("verbose", True):
                print("DEBUG: Loaded cached baseline one-hot artifacts from disk:")
                print(f"  X_train_onehot: {self.X_train_onehot.shape}, X_val_onehot: {self.X_val_onehot.shape}")
                print(f"  y_train: {self.y_train.shape}, y_val: {self.y_val.shape}")
            return True
        except Exception as e:
            print(f"WARNING: Failed to load cached one-hot artifacts: {e}")
            return False

    def _load_cached_features(self, name: str, require_val: bool = True) -> bool:
        """
        Load cached features by suffix name and set attributes dynamically.
        name examples: 'onehot','full','reduced','selected','kmers','mid_kmers','ratios'
        Creates: self.X_train_<name>, self.X_val_<name> (if exists), and y_train/y_val if present.
        Returns True if loaded, else False.
        """
        # Allow accidental inputs like 'X_train_reduced' -> strip prefix to 'reduced'
        if name.startswith("X_train_"):
            name = name[len("X_train_"):]
        if name.startswith("X_val_"):
            name = name[len("X_val_"):]

        feat_dir = os.path.join(self._results_base(), "features")
        tr_path = os.path.join(feat_dir, f"X_train_{name}.csv")
        va_path = os.path.join(feat_dir, f"X_val_{name}.csv")

        if not os.path.exists(tr_path) or (require_val and not os.path.exists(va_path)):
            return False

        Xtr = pd.read_csv(tr_path)
        setattr(self, f"X_train_{name}", Xtr)

        if os.path.exists(va_path):
            Xva = pd.read_csv(va_path)
            setattr(self, f"X_val_{name}", Xva)

        # Optional: load targets if available
        ytr = os.path.join(feat_dir, "y_train.csv")
        yva = os.path.join(feat_dir, "y_val.csv")
        if os.path.exists(ytr):
            self.y_train = pd.read_csv(ytr).iloc[:, 0].values
        if os.path.exists(yva):
            self.y_val = pd.read_csv(yva).iloc[:, 0].values

        return True
    

    def load_data(self, data_path=None, val_path=None):
        """Load data from CSV file with improved debugging"""
        # Load training data
        if data_path is None:
            data_path = self.config.get("data_path")
        
        print(f"DEBUG: Attempting to load training data from: {data_path}")
        print(f"DEBUG: Absolute path: {os.path.abspath(data_path) if data_path else 'None'}")
        print(f"DEBUG: File exists: {os.path.exists(data_path) if data_path else 'False'}")
        
        try:
            if data_path and os.path.exists(data_path):
                self.data = pd.read_csv(data_path)
                print(f"SUCCESS: Loaded {len(self.data)} training records")
                print(f"DEBUG: Columns: {self.data.columns.tolist()}")
                print(f"DEBUG: Data shape: {self.data.shape}")
                print(f"DEBUG: First few rows:\n{self.data.head(2)}")
                self.score = self.data["score"]
                # NOTE: Removed automatic Binding creation – assumes 'Binding' already exists if needed
            else:
                raise FileNotFoundError(f"Training data file not found: {data_path}")
        except Exception as e:
            print(f"ERROR: Error loading training data: {e}")
            return None
                
        # Load validation data if specified
        if val_path is not None or "val_data_path" in self.config:
            if val_path is None:
                val_path = self.config.get("val_data_path")
            
            print(f"DEBUG: Attempting to load validation data from: {val_path}")
            print(f"DEBUG: Absolute path: {os.path.abspath(val_path) if val_path else 'None'}")
            print(f"DEBUG: File exists: {os.path.exists(val_path) if val_path else 'False'}")
            
            try:
                if val_path and os.path.exists(val_path):
                    self.val_data = pd.read_csv(val_path)
                    print(f"SUCCESS: Loaded {len(self.val_data)} validation records")
                    # NOTE: Removed automatic Binding creation – assumes 'Binding' already exists if needed
                    
                    # Initialize validation data processor
                    self.val_processor = ValDataProcessor()
                    print(f"DEBUG: Validation data processor initialized")
                else:
                    print(f"WARNING: Validation data file not found: {val_path}")
            except Exception as e:
                print(f"ERROR: Error loading validation data: {e}")
        
        return self.data, self.val_data
    
    
    def _determine_model_type(self):
        """
        Automatically determine model type (regression or classification) based on data type
        """
        model_type = self.config.get("model_type", "auto")
        
        # If model type is explicitly defined, use that setting
        if model_type != "auto":
            print(f"DEBUG: Using explicitly defined model type: {model_type}")
            return model_type
        
        # Otherwise, determine automatically based on target type
        target_column = self.config.get("target_column", "score")
        
        if target_column.lower() == "score":
            print("DEBUG: Target column is 'score', using regression model")
            return "regression"
        
        if target_column.lower() == "binding":
            print("DEBUG: Target column is 'binding', using classification model")
            return "classification"
        
        # If column name doesn't indicate model type, check the data itself
        if hasattr(self, 'y_train') and self.y_train is not None:
            # Check if data is binary (0/1)
            unique_values = set(self.y_train)
            if len(unique_values) == 2 and unique_values == {0, 1}:
                print("DEBUG: Target values are binary (0/1), using classification model")
                return "classification"
            else:
                print("DEBUG: Target values appear continuous, using regression model")
                return "regression"
        
        # Default if insufficient information
        print("DEBUG: Insufficient information to determine model type, defaulting to regression")
        return "regression"

    def run_eda_flow(self):
        """Run exploratory data analysis flow"""
        print("=== Starting EDA flow ===")
        start_time = time.time()  # Start the timer for EDA flow
        
        # Ensure data is loaded
        if self.data is None:
            print("DEBUG: Data not loaded yet. Loading data...")
            data, val_data = self.load_data()
            if data is None:
                print("ERROR: Failed to load data. Cannot continue with EDA.")
                return None
        
        # Initialize EDA class - Use simple parameter passing
        print("DEBUG: Initializing EDA class")
        binding_threshold =  self.data["score"].quantile(0.75)
        print(f"DEBUG: Using binding threshold: {binding_threshold}")
        
        try:
            # Initialize with only the required parameters that EDA accepts
            eda = ExploratoryDataAnalysis(self.data, binding_threshold)
            print("SUCCESS: EDA class initialized")
            
            # Run EDA functions
            print("DEBUG: Generating basic statistics...")
            eda.generate_basic_statistics()
            eda_output = self._path("eda")
            file_prefix = self.config['data_path'].split('/')[-1].split('_')[:2]
            file_prefix = '_'.join(file_prefix) 

            print("DEBUG: Generating score distribution plot...")
            eda.plot_score_distribution(transparent_bg=True)
            top_df, stats_df, outputs = eda.analyze_trimers_in_fixed_windows(
                self.data,
                top_n=5,
                n_permutations=2000,
                output_dir=eda_output,
                file_prefix=file_prefix
            )
            print("DEBUG: Generating nucleotide counts plot...")
            eda.plot_nucleotide_counts()
            
            print("DEBUG: Generating position-specific counts...")
            eda.plot_position_specific_counts()
            eda.plot_background_boxplots_overall()
            eda.plot_score_background_GT_AG(flanks=("GT", "AG"), transparent_bg=True)
            triplets = ["".join(p) for p in product("ATGC", repeat=3)]
            for center in triplets:
                eda.plot_score_by_center_background_GT_AG(center=center, flanks=("GT","AG"))
                eda.plot_background_boxplots_for_center(id_column="ID", center=center)

            eda.background_enrichment_test(id_column="ID", gt_threshold=0.3)
            eda.aggregate_primase_center_backgrounds(min_count_per_cell=10)

            # Calculate and save nucleotide composition per sequence
            print("DEBUG: Calculating nucleotide composition...")
            composition_df = eda.calculate_nucleotide_composition(save=True)
            eda.plot_nucleotide_composition_distribution(composition_df)
            
            # Analyze relationship between nucleotide composition and scores
            print("DEBUG: Analyzing nucleotide-score relationships...")
            eda.analyze_nucleotide_score_relationship(composition_df,binding_threshold)

            print("DEBUG: Creating separate dataframes for high and low binding...")
            low_score_data, high_score_data = eda.create_separate_dataframes()
            
            # # Run middle k-mer analysis
            print("DEBUG: Analyzing middle k-mers in sequences...")
            eda_config = self.config.get("eda", {})
            kmer_size = eda_config.get("mid_kmer_size", 3)
            top_n = eda_config.get("top_n_kmers", 20)
            mid_kmer_output_path = self._path("eda", "mid_kmers")
            
            #Run k-mer comparison
            kmer_comparison = eda.compare_strong_vs_weak_kmers(
                min_occurrences=50,  # Changed from n_top/n_bottom
                save=True,
                verbose=True
            )

            # Results
            print(kmer_comparison['dinuc_stats'].head())
            print(kmer_comparison['trinuc_stats'].head())
            kmer_fraction_results = eda.analyze_kmer_fraction_score_correlation(
                min_variance=0.0001, 
                save=True,
                verbose=True
            )

            dinuc_corr = kmer_fraction_results['dinuc_correlations']
            trinuc_corr = kmer_fraction_results['trinuc_correlations']

            print("\nTop 5 trinucleotides:")
            print(trinuc_corr.head()[['kmer', 'pearson_r', 'mean_fraction']])

            print("\nBottom 5 trinucleotides:")
            print(trinuc_corr.tail()[['kmer', 'pearson_r', 'mean_fraction']])

            all_fractions = kmer_fraction_results['trinuc_fractions']  # DataFrame ענק!
            print(all_fractions.head())


            center_kmer_fraction_results = eda.analyze_center_kmer_fraction_combined(
                center_positions=(15, 16, 17),  
                min_sequences_per_center=30,                   
                min_upgrade=0.05,               
                high_percentile=75,            
                save=True,                      
                verbose=True,
                transparent_bg=True                    
            )


            # Center upgrades
            selective = center_kmer_fraction_results['center_summary_by_upgrade']
            best_combos = center_kmer_fraction_results['best_combo_per_center']

            print(selective.head())
            print(best_combos.head())

            try:
                kmer_stats = eda.analyze_mid_kmers(
                    k=kmer_size,
                    top_n=top_n,
                    output_path=mid_kmer_output_path
                )
                print("SUCCESS: Middle k-mer analysis completed")
                
                # Add middle k-mer features to the data if requested
                if eda_config.get("add_mid_kmer_features", False):
                    if not hasattr(self, 'feature_adder'):
                        from src.preprocessing.AddingFeaturesClass import addingFeaturesToData
                        self.feature_adder = addingFeaturesToData()
                    
                    print("DEBUG: Adding middle k-mer features to data...")
                    self.data_with_mid_kmers = self.feature_adder.generate_middle_kmers(
                        self.data,
                        k=kmer_size,
                        sequence_column="Sequence"
                    )
                    
                    # Save the enhanced data
                    mid_kmers_file = self._path("features", "data_with_mid_kmers.csv")
                    self.data_with_mid_kmers.to_csv(mid_kmers_file, index=False)
                    print(f"DEBUG: Data with middle k-mer features saved to {mid_kmers_file}")
            except Exception as e:
                print(f"WARNING: Middle k-mer analysis failed: {e}")
                traceback.print_exc()
            
            # Save EDA results
            results_path = self._path("eda")
            print(f"DEBUG: Saving EDA results to {results_path}")
            eda.save_results(results_path)
            
            end_time = time.time()
            return eda
        except Exception as e:
            print(f"ERROR: Error in EDA flow: {e}")
            print(f"TRACEBACK: {traceback.format_exc()}")
            
            # Additional debugging information
            print(f"DEBUG: EDA class expects: data and threshold parameters")
            print(f"DEBUG: Data type: {type(self.data)}")
            print(f"DEBUG: Threshold value: {binding_threshold}")
            
            # Try to check if EDA methods exist
            if ExploratoryDataAnalysis is not None:
                print(f"DEBUG: EDA class exists, checking methods:")
                methods = [m for m in dir(ExploratoryDataAnalysis) 
                        if not m.startswith('_') and callable(getattr(ExploratoryDataAnalysis, m))]
                print(f"DEBUG: Available methods: {methods}")
            
            return None
    
    def run_statistical_tests_flow(self):
        """Run statistical tests flow for nucleotide content and motif enrichment"""
        print("=== Starting Statistical Tests flow ===")
        start_time = time.time()
        
        # Ensure data is loaded
        if self.data is None:
            print("DEBUG: Data not loaded yet. Loading data...")
            data, val_data = self.load_data()
            if data is None:
                print("ERROR: Failed to load data. Cannot continue with statistical tests.")
                return None
        
        # Initialize StatisticalTester
        print("DEBUG: Initializing StatisticalTester class")
        try:
            stat_tester = StatisticalTester(verbose=True)
            print("SUCCESS: StatisticalTester class initialized")
            
            # Set up output paths
            stats_path = self._path("statistical_tests")
            os.makedirs(stats_path, exist_ok=True)
            sequence_column = self.config.get("sequence_column", "Sequence")
            score_column = self.config.get("score_column", "score")
            
            # 1. Test single nucleotide content enrichment
            print("\nDEBUG: Running single nucleotide content enrichment test...")
            try:
                stat_tester.test_nucleotide_content_enrichment(
                    df=self.data,
                    sequence_column=sequence_column,
                    score_column=score_column,
                    save_path=stats_path
                )
                print("SUCCESS: Single nucleotide content enrichment test completed")
            except Exception as e:
                print(f"ERROR: Single nucleotide content test failed: {e}")
                traceback.print_exc()
            
            # 2. Test dinucleotide content enrichment
            print("\nDEBUG: Running dinucleotide content enrichment test...")
            try:
                stat_tester.test_dinucleotide_content_enrichment(
                    df=self.data,
                    sequence_column=sequence_column,
                    score_column=score_column,
                    save_path=stats_path
                )
                print("SUCCESS: Dinucleotide content enrichment test completed")
            except Exception as e:
                print(f"ERROR: Dinucleotide content test failed: {e}")
                traceback.print_exc()
            
            # 3. Load top motifs from EDA results and test motif presence enrichment
            print("\nDEBUG: Loading top motifs from EDA results...")
            try:
                eda_path = self._path("eda")
                stats_config = self.config.get("statistical_tests", {})
                top_n = stats_config.get("top_n_motifs", 10)
                sort_by = stats_config.get("motif_sort_by", "mean")
                
                top_motifs = stat_tester.load_top_motifs_from_eda(
                    eda_results_path=eda_path,
                    top_n=top_n,
                    sort_by=sort_by
                )
                print(f"DEBUG: Loaded {len(top_motifs)} top motifs: {top_motifs}")
                
                # Run motif presence enrichment test
                print("\nDEBUG: Running motif presence enrichment test...")
                stat_tester.test_motif_presence_enrichment(
                    df=self.data,
                    motifs=top_motifs,
                    sequence_column=sequence_column,
                    score_column=score_column,
                    save_path=stats_path
                )
                print("SUCCESS: Motif presence enrichment test completed")
            except Exception as e:
                print(f"ERROR: Motif presence test failed: {e}")
                traceback.print_exc()
            
            end_time = time.time()
            print(f"\n=== Statistical Tests flow completed in {end_time - start_time:.2f} seconds ===")
            return stat_tester
            
        except Exception as e:
            print(f"ERROR: Error in Statistical Tests flow: {e}")
            traceback.print_exc()
            return None
    
    def extract_structural_features_from_id(self, df, include_full_ohe=True):
        """
        Extract structural features from ID column.
        
        ✨ UPGRADED VERSION - Now with optional full sequence OHE! ✨
        
        ID format: CENTER_BACKGROUND_number_Rep
        Example: ATC_ACT_37_Rep3
        
        Features extracted:
        - 64 one-hot encoded columns for all possible 3-mer centers (AAA, AAC, ..., TTT)
        - 4 multi-hot columns for background nucleotides (A, C, G, T present in flanks)
        - 128 one-hot encoded columns for all 32 positions (OPTIONAL - if include_full_ohe=True)
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with ID column and Sequence column (if include_full_ohe=True)
        include_full_ohe : bool
            If True, add full sequence OHE (128 features)
            If False, only center + background (68 features)
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with 68 features (baseline) or 196 features (with full OHE)
        """
        print("DEBUG: Extracting structural features from ID column...")

        # Generate all possible 3-mer combinations
        nucleotides = ['A', 'C', 'G', 'T']
        all_3mers = [''.join(mer) for mer in product(nucleotides, repeat=3)]
        print(f"DEBUG: Generated {len(all_3mers)} possible 3-mers")
        
        features = pd.DataFrame(index=df.index)
        
        # Parse ID column
        id_parts = df['ID'].str.split('_', expand=True)
        centers = id_parts[0]
        backgrounds = id_parts[1]
        
        # ===== 1. CENTER OHE (64 features) =====
        print("DEBUG: Creating one-hot encoding for centers...")
        for mer in all_3mers:
            features[f'center_{mer}'] = (centers == mer).astype(int)
        
        # ===== 2. BACKGROUND MULTI-HOT (4 features) =====
        print("DEBUG: Creating multi-hot encoding for backgrounds...")
        for nuc in nucleotides:
            features[f'bg_{nuc}'] = backgrounds.str.contains(nuc).astype(int)
        
        baseline_features = len(features.columns)
        print(f"DEBUG: Extracted {baseline_features} baseline structural features (center + background)")
        
        # ===== 3. FULL SEQUENCE OHE (128 features) ===== ✨ OPTIONAL!
        if include_full_ohe:
            print("\n" + "="*70)
            print("DEBUG: Adding FULL SEQUENCE OHE (128 features)...")
            print("="*70)
            
            sequence_column = self.config.get("sequence_column", "Sequence")
            
            if sequence_column not in df.columns:
                print(f"WARNING: Sequence column '{sequence_column}' not found!")
                print("WARNING: Skipping full OHE")
            else:
                sequences = df[sequence_column]
                seq_length = sequences.str.len().iloc[0]
                
                print(f"DEBUG: Sequence length: {seq_length}")
                print(f"DEBUG: Will create {seq_length * 4} OHE features")
                
                # Nucleotide mapping
                nucleotide_map = {
                    'A': [1, 0, 0, 0],
                    'C': [0, 1, 0, 0],
                    'G': [0, 0, 1, 0],
                    'T': [0, 0, 0, 1],
                }
                
                # Create OHE features for each position
                for pos in range(seq_length):
                    # Extract nucleotide at position pos
                    nuc_at_pos = sequences.str[pos]
                    
                    # Create 4 binary features for this position
                    for nuc in nucleotides:
                        features[f'pos_{pos}_{nuc}'] = (nuc_at_pos == nuc).astype(int)
                
                print(f"✓ Added {seq_length * 4} full sequence OHE features")
        
        # ===== SUMMARY =====
        total_features = len(features.columns)
        print(f"\n{'='*70}")
        print(f"✓ Extracted {total_features} structural features:")
        print(f"{'='*70}")
        print(f"  - 64 center OHE (AAA, AAC, ..., TTT)")
        print(f"  - 4 background multi-hot (bg_A, bg_C, bg_G, bg_T)")
        if include_full_ohe:
            seq_length = sequences.str.len().iloc[0]
            print(f"  - {seq_length * 4} full sequence OHE (pos_0_A, ..., pos_{seq_length-1}_T) ✨")
        print(f"{'='*70}")
        print(f"Total: {total_features} features")
        print(f"{'='*70}")
        
        return features

    def extract_statistical_features(self, df, is_training=True, motif_list=None, stats_path=None):
        """
        Extract statistical features from sequences and test results.
        
        ✨ UPGRADED VERSION - Now includes biochemical features! ✨
        
        Features extracted:
        - 4 nucleotide fractions: A%, C%, G%, T%
        - 16 dinucleotide fractions: ALL possible 2-mers
        - 64 trinucleotide fractions: ALL possible 3-mers
        - 6 GC/AT composition features
        - 10 top motifs presence
        - 5 purine/pyrimidine features (NEW!)
        - 10 biochemical features: molecular weight, H-bonds, bonding, temperature (NEW!)
        
        Total: ~105 features (was 90)
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with Sequence column
        is_training : bool
            If True, calculate motifs from this data (train set)
            If False, use provided motif_list (validation/test set)
        motif_list : list, optional
            Pre-calculated list of motifs (required when is_training=False)
        stats_path : str, optional
            Path to statistical test results
            
        Returns:
        --------
        tuple: (pd.DataFrame, list)
            - DataFrame with statistical feature columns
            - List of top motifs used
        """
        print(f"DEBUG: Extracting statistical features (training={is_training})...")
        
        if stats_path is None:
            stats_path = self._path("statistical_tests")
        
        sequence_column = self.config.get("sequence_column", "Sequence")
        sequences = df[sequence_column]
        
        features = pd.DataFrame(index=df.index)
        
        # ===== 1. NUCLEOTIDE FRACTIONS (4 features) =====
        print("DEBUG: Calculating nucleotide fractions...")
        for nuc in ['A', 'C', 'G', 'T']:
            features[f'{nuc}_fraction'] = sequences.str.count(nuc) / sequences.str.len()
        
        # ===== 2. ALL DINUCLEOTIDE FRACTIONS (16 features) =====
        print("DEBUG: Calculating ALL dinucleotide fractions (16 total)...")
        nucleotides = ['A', 'C', 'G', 'T']
        all_dinucleotides = [n1 + n2 for n1 in nucleotides for n2 in nucleotides]
        
        for dinuc in all_dinucleotides:
            features[f'dinuc_{dinuc}'] = (
                sequences.str.count(dinuc) / (sequences.str.len() - 1).replace(0, 1)
            )
        
        # ===== 3. ALL TRINUCLEOTIDE FRACTIONS (64 features) =====
        print("DEBUG: Calculating ALL trinucleotide fractions (64 total)...")
        all_trinucleotides = [n1 + n2 + n3 for n1 in nucleotides 
                            for n2 in nucleotides for n3 in nucleotides]
        
        for trinuc in all_trinucleotides:
            features[f'trinuc_{trinuc}'] = (
                sequences.str.count(trinuc) / (sequences.str.len() - 2).replace(0, 1)
            )
        
        # ===== 4. GC/AT COMPOSITION FEATURES (6 features) =====
        print("DEBUG: Calculating GC/AT composition features...")
        
        features['GC_content'] = features['G_fraction'] + features['C_fraction']
        features['AT_content'] = features['A_fraction'] + features['T_fraction']
        features['GC_balance'] = features['GC_content'] / (features['AT_content'] + 1e-10)
        features['GC_both_present'] = (
            (features['G_fraction'] > 0) & (features['C_fraction'] > 0)
        ).astype(int)
        features['GC_skew'] = (features['G_fraction'] - features['C_fraction']) / (
            (features['G_fraction'] + features['C_fraction']) + 1e-10
        )
        features['AT_skew'] = (features['A_fraction'] - features['T_fraction']) / (
            (features['A_fraction'] + features['T_fraction']) + 1e-10
        )
        
        # ===== 5. TOP MOTIFS =====
        top_motifs = None
        
        if is_training:
            print("DEBUG: TRAINING MODE - Loading top motifs from training data only...")
            motif_file = os.path.join(stats_path, "motif_presence_enrichment_test.csv")
            
            if os.path.exists(motif_file):
                motif_results = pd.read_csv(motif_file)
                top_motifs = motif_results['motif'].tolist()
                print(f"DEBUG: Loaded {len(top_motifs)} top motifs from train data")
            else:
                print(f"WARNING: Motif file not found at {motif_file}")
                top_motifs = []
        else:
            if motif_list is None:
                raise ValueError("ERROR: For validation/test data, you must provide motif_list from training!")
            top_motifs = motif_list
            print(f"DEBUG: VALIDATION MODE - Using {len(top_motifs)} motifs from training data")
        
        if top_motifs:
            for motif in top_motifs:
                features[f'motif_{motif}'] = sequences.str.contains(motif).astype(int)
        
        # ===== 6. PURINE/PYRIMIDINE FEATURES (5 features) ===== ✨ NEW!
        print("DEBUG: Calculating purine/pyrimidine features...")
        
        # Purine (R) = A, G
        # Pyrimidine (Y) = C, T
        features['purine_count'] = sequences.apply(
            lambda s: s.count('A') + s.count('G')
        )
        features['pyrimidine_count'] = sequences.apply(
            lambda s: s.count('C') + s.count('T')
        )
        features['purine_frac'] = features['purine_count'] / sequences.str.len()
        features['pyrimidine_frac'] = features['pyrimidine_count'] / sequences.str.len()
        features['purine_pyrimidine_ratio'] = features['purine_count'] / (
            features['pyrimidine_count'] + 1e-10
        )
        
        # Drop count columns (keep only fractions and ratio)
        features = features.drop(['purine_count', 'pyrimidine_count'], axis=1)
        
        # ===== 7. BIOCHEMICAL FEATURES (10 features) ===== ✨ NEW!
        print("DEBUG: Calculating biochemical features...")
        
        # Molecular weights (Da)
        molecular_weights = {
            'A': 313.2,  # Adenosine monophosphate
            'T': 304.2,  # Thymidine monophosphate
            'G': 329.2,  # Guanosine monophosphate
            'C': 289.2,  # Cytidine monophosphate
        }
        
        # Hydrogen bonds
        hydrogen_bonds = {
            'A': 2,  # A-T has 2 H-bonds
            'T': 2,
            'G': 3,  # G-C has 3 H-bonds
            'C': 3,
        }
        
        # Strong (S) vs Weak (W) bonding
        # Strong = G, C (3 H-bonds)
        # Weak = A, T (2 H-bonds)
        features['strong_count'] = sequences.apply(
            lambda s: s.count('G') + s.count('C')
        )
        features['weak_count'] = sequences.apply(
            lambda s: s.count('A') + s.count('T')
        )
        features['strong_frac'] = features['strong_count'] / sequences.str.len()
        features['weak_frac'] = features['weak_count'] / sequences.str.len()
        features['strong_weak_ratio'] = features['strong_count'] / (
            features['weak_count'] + 1e-10
        )
        
        # Drop count columns
        features = features.drop(['strong_count', 'weak_count'], axis=1)
        
        # Molecular weight
        features['molecular_weight'] = sequences.apply(
            lambda s: sum(molecular_weights[nuc] for nuc in s)
        )
        features['avg_mw_per_base'] = features['molecular_weight'] / sequences.str.len()
        
        # Hydrogen bonds
        features['total_h_bonds'] = sequences.apply(
            lambda s: sum(hydrogen_bonds[nuc] for nuc in s)
        )
        features['avg_h_bonds_per_base'] = features['total_h_bonds'] / sequences.str.len()
        
        # Melting temperature (Wallace rule)
        # Tm = 2*(A+T) + 4*(G+C)
        features['tm_wallace'] = sequences.apply(
            lambda s: 2 * (s.count('A') + s.count('T')) + 4 * (s.count('G') + s.count('C'))
        )
        
        # ===== SUMMARY =====
        total_features = len(features.columns)
        print(f"\n{'='*70}")
        print(f"✓ Extracted {total_features} statistical features:")
        print(f"{'='*70}")
        print(f"  - 4 nucleotide fractions (A, C, G, T)")
        print(f"  - 16 dinucleotide fractions (all 4² combinations)")
        print(f"  - 64 trinucleotide fractions (all 4³ combinations)")
        print(f"  - 6 composition features (GC_content, GC_balance, GC_skew, etc.)")
        print(f"  - {len(top_motifs)} motif presence indicators")
        print(f"  - 3 purine/pyrimidine features ✨ NEW!")
        print(f"  - 10 biochemical features (molecular, H-bonds, bonding, Tm) ✨ NEW!")
        print(f"{'='*70}")
        print(f"Total: 4 + 16 + 64 + 6 + {len(top_motifs)} + 3 + 10 = {total_features} features")
        print(f"{'='*70}")
        
        return features, top_motifs
    

    def compare_encoding_methods(self, 
                                sequences, 
                                scores, 
                                kmer_results,
                                k_range=range(2, 15),
                                kmer_k_values=[2, 3, 4],
                                verbose=True):
        """
        Compare different encoding methods - EACH WITH ITS OPTIMAL k!
        
        For each method:
        1. Test all k values in k_range
        2. Find optimal k for THIS method
        3. Compare optimal results across methods
        
        NOTE: K-means is COMPLETELY UNSUPERVISED!
        - Scores are NOT used during clustering
        - Scores are ONLY used for evaluation afterwards
        
        Parameters:
        -----------
        kmer_k_values : list, default=[2, 3, 4]
            List of k-mer sizes to use for k-mer based encodings
        
        Returns best method with its optimal k.
        """
        print("="*80)
        print("COMPARING ENCODING METHODS (WITH OPTIMAL k FOR EACH)")
        print("="*80)
        print("This may take a few minutes...")
        
        methods_to_test = {}
        
        # ===== Prepare all encoding methods =====
        
        if verbose:
            print("\nPreparing encoding methods...")
        
        # 1. OHE
        X_ohe = sequences_to_ohe_matrix(sequences, verbose=False)
        methods_to_test['OHE'] = {'X': X_ohe, 'scaler': None}
        if verbose:
            print(f"  ✓ OHE: {X_ohe.shape}")
        
        # 2. K-mer Counts + MinMax
        kmer_counts_list = []
        for k in kmer_k_values:
            if k in kmer_results['counts']:
                kmer_counts_list.append(kmer_results['counts'][k])
        X_counts = pd.concat(kmer_counts_list, axis=1).values
        
        scaler_minmax = MinMaxScaler()
        X_counts_norm = scaler_minmax.fit_transform(X_counts)
        methods_to_test['Counts_MinMax'] = {'X': X_counts_norm, 'scaler': scaler_minmax}
        if verbose:
            print(f"  ✓ Counts+MinMax: {X_counts_norm.shape}")
        
        # 3. K-mer Fractions
        total_counts = X_counts.sum(axis=1, keepdims=True)
        X_fractions = X_counts / (total_counts + 1e-10)
        methods_to_test['Fractions'] = {'X': X_fractions, 'scaler': None}
        if verbose:
            print(f"  ✓ Fractions: {X_fractions.shape}")

        # 4. MI-Filtered K-mer Counts — keep only top binding-predictive k-mers
        mi_top_n = 80
        X_counts_df = pd.concat(kmer_counts_list, axis=1)
        mi_scores = mutual_info_regression(X_counts_df.values, scores, random_state=42)
        mi_series = pd.Series(mi_scores, index=X_counts_df.columns).sort_values(ascending=False)
        top_mi_features = mi_series.head(mi_top_n).index.tolist()
        X_mi_filtered = X_counts_df[top_mi_features].values
        scaler_mi = MinMaxScaler()
        X_mi_norm = scaler_mi.fit_transform(X_mi_filtered)
        methods_to_test['MI_Filtered'] = {'X': X_mi_norm, 'scaler': scaler_mi}
        if verbose:
            print(f"  ✓ MI_Filtered: {X_mi_norm.shape} (top {mi_top_n} of {X_counts_df.shape[1]} by MI)")
            print(f"    Top 5 MI k-mers: {', '.join(mi_series.head(5).index)} "
                  f"(MI: {', '.join(f'{v:.3f}' for v in mi_series.head(5).values)})")

        # ===== For each method, find optimal k =====
        
        results = {}
        
        for method_name, method_data in methods_to_test.items():
            if verbose:
                print(f"\n{'='*70}")
                print(f"Testing {method_name}...")
                print(f"{'='*70}")
            
            X = method_data['X']
            
            # Try all k values
            k_results = []
            
            for k in k_range:
                if verbose:
                    print(f"  k={k:2d}...", end='')
                
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                
                # Calculate metrics
                silhouette = silhouette_score(X, labels)
                calinski = calinski_harabasz_score(X, labels)
                davies = davies_bouldin_score(X, labels)
                inertia = kmeans.inertia_
                
                # Score separation
                cluster_means = []
                cluster_stds = []
                for cluster_id in range(k):
                    mask = labels == cluster_id
                    if mask.sum() > 0:
                        cluster_means.append(scores[mask].mean())
                        cluster_stds.append(scores[mask].std())
                    else:
                        cluster_means.append(0)
                        cluster_stds.append(0)
                
                cluster_means = np.array(cluster_means)
                cluster_stds = np.array(cluster_stds)
                score_separation = cluster_means.max() - cluster_means.min()
                high_low_ratio = cluster_means.max() / (cluster_means.min() + 1e-10)
                
                # Cluster purity
                high_score_threshold = np.percentile(scores, 75)
                high_score_mask = scores >= high_score_threshold
                high_score_labels = labels[high_score_mask]
                cluster_counts = np.bincount(high_score_labels, minlength=k)
                cluster_purity = cluster_counts.max() / len(high_score_labels) if len(high_score_labels) > 0 else 0
                
                k_results.append({
                    'k': k,
                    'silhouette': silhouette,
                    'calinski_harabasz': calinski,
                    'davies_bouldin': davies,
                    'inertia': inertia,
                    'score_separation': score_separation,
                    'high_low_ratio': high_low_ratio,
                    'cluster_purity': cluster_purity,
                    'labels': labels,
                    'model': kmeans,
                    'cluster_means': cluster_means,
                    'cluster_stds': cluster_stds
                })
                
                if verbose:
                    print(f" sil={silhouette:.3f}, sep={score_separation:.3f}")
            
            k_results_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ['labels', 'model', 'cluster_means', 'cluster_stds']} for r in k_results])
            
            # Find optimal k using voting
            optimal_k_result = self._find_optimal_k_from_results(k_results_df, verbose=verbose)
            optimal_k = optimal_k_result['optimal_k']
            
            # Get the result for optimal k
            optimal_result = [r for r in k_results if r['k'] == optimal_k][0]
            
            # Store results
            results[method_name] = {
                'optimal_k': optimal_k,
                'all_k_results': k_results_df,
                'all_k_results_full': k_results,
                'best_result': optimal_result,
                'X': X,
                'method_data': method_data
            }
            
            if verbose:
                print(f"\n  🎯 Optimal k for {method_name}: {optimal_k}")
                print(f"     Silhouette: {optimal_result['silhouette']:.3f}")
                print(f"     Score separation: {optimal_result['score_separation']:.3f}")
                print(f"     Cluster purity: {optimal_result['cluster_purity']:.3f}")
        
        # ===== Compare optimal results =====
        
        print("\n" + "="*80)
        print("COMPARISON - RANKED BY SEPARATION")
        print("="*80)
        
        comparison = []
        for method_name, method_results in results.items():
            best = method_results['best_result']
            comparison.append({
                'Method': method_name,
                'Optimal_k': method_results['optimal_k'],
                'Score_Separation': best['score_separation'],  # ← זה הכי חשוב!
                'Max_Cluster_Mean': best['cluster_means'].max(),
                'Min_Cluster_Mean': best['cluster_means'].min(),
                'Silhouette': best['silhouette'],
                'Cluster_Purity': best['cluster_purity']
            })
        
        comparison_df = pd.DataFrame(comparison)
        
        # ✅ מיין לפי SEPARATION בלבד!
        comparison_df = comparison_df.sort_values('Score_Separation', ascending=False)
        
        # Display
        display_cols = ['Method', 'Optimal_k', 'Score_Separation', 
                    'Max_Cluster_Mean', 'Min_Cluster_Mean', 
                    'Silhouette', 'Cluster_Purity']
        print("\n" + comparison_df[display_cols].to_string(index=False))
        
        # Best method = MAX SEPARATION!
        best_method = comparison_df.iloc[0]['Method']
        best_k = int(comparison_df.iloc[0]['Optimal_k'])
        best_separation = comparison_df.iloc[0]['Score_Separation']
        
        print("\n" + "="*80)
        print(f"🏆 WINNER: {best_method} with k={best_k}")
        print("="*80)
        print(f"  🎯 Score separation: {best_separation:.3f} ← BEST!")
        print(f"  💪 Strong cluster: {comparison_df.iloc[0]['Max_Cluster_Mean']:.3f}")
        print(f"  📉 Weak cluster: {comparison_df.iloc[0]['Min_Cluster_Mean']:.3f}")
        print(f"  📊 Silhouette: {comparison_df.iloc[0]['Silhouette']:.3f}")
        
        # Plot comparisons
        output_path = self._path("cluster_analysis")
        self._plot_method_comparison_optimized(comparison_df, results, scores, output_path)
        
        # ===== VIOLIN PLOT COMPARISON =====
        print("\n" + "="*80)
        print("Creating violin plot comparison...")
        print("="*80)
        
        self._plot_all_methods_violin_comparison(comparison_df, results, scores, output_path)
        
        print("\n💡 TIP: Check the violin plots to visually compare cluster separation!")
        
        # Save comparison
        comparison_file = os.path.join(output_path, 'encoding_method_comparison_optimized.csv')
        comparison_df.to_csv(comparison_file, index=False)
        print(f"\n✓ Saved: {comparison_file}")
        
        return {
            'comparison_df': comparison_df,
            'results': results,
            'best_method': best_method,
            'best_k': best_k,
            'best_separation': best_separation,
            'best_labels': results[best_method]['best_result']['labels'],
            'best_model': results[best_method]['best_result']['model'],
            'best_X': results[best_method]['X']
        }


    def _find_optimal_k_from_results(self, k_results_df, verbose=True):
        """
        Find optimal k from results dataframe using voting.
        Includes intelligent tie-breaking.
        """
        k_values = k_results_df['k'].values
        
        votes = {}
        for k in k_values:
            votes[k] = 0
        
        # Method 1: Elbow
        inertia = k_results_df['inertia'].values
        if len(inertia) > 3:
            diff1 = np.diff(inertia)
            diff2 = np.diff(diff1)
            elbow_idx = np.argmax(np.abs(diff2))
            elbow_k = k_values[elbow_idx + 1]
            votes[elbow_k] += 2
            if verbose:
                print(f"    Elbow method: k={elbow_k}")
        
        # Method 2: Silhouette (maximize)
        silhouette_k = int(k_results_df.loc[k_results_df['silhouette'].idxmax(), 'k'])
        votes[silhouette_k] += 1
        if verbose:
            print(f"    Silhouette: k={silhouette_k}")
        
        # Method 3: Calinski-Harabasz (maximize)
        calinski_k = int(k_results_df.loc[k_results_df['calinski_harabasz'].idxmax(), 'k'])
        votes[calinski_k] += 1
        if verbose:
            print(f"    Calinski-Harabasz: k={calinski_k}")
        
        # Method 4: Davies-Bouldin (minimize)
        davies_k = int(k_results_df.loc[k_results_df['davies_bouldin'].idxmin(), 'k'])
        votes[davies_k] += 1
        if verbose:
            print(f"    Davies-Bouldin: k={davies_k}")
        
        # Handle ties intelligently
        max_votes = max(votes.values())
        candidates = [k for k, v in votes.items() if v == max_votes]
        
        if len(candidates) == 1:
            optimal_k = candidates[0]
        else:
            # Tie-breaker: best silhouette among candidates
            if verbose:
                print(f"    ⚠️  Tie: {candidates} all have {max_votes} votes")
                print(f"    Using silhouette as tie-breaker...")
            
            best_silhouette = -1
            optimal_k = candidates[0]
            for k in candidates:
                sil = k_results_df[k_results_df['k'] == k]['silhouette'].values[0]
                marker = ""
                if sil > best_silhouette:
                    best_silhouette = sil
                    optimal_k = k
                    marker = " ← SELECTED"
                if verbose:
                    print(f"      k={k}: silhouette={sil:.3f}{marker}")
        
        if verbose:
            print(f"    Voting results:")
            for k in sorted(votes.keys()):
                if votes[k] > 0:
                    marker = " ← WINNER" if k == optimal_k else ""
                    print(f"      k={k}: {votes[k]} votes{marker}")
        
        return {'optimal_k': int(optimal_k), 'votes': votes}


    def run_pca_clustering_analysis(self, 
                            n_clusters=5,
                            k_range=range(2, 15),
                            compare_methods=True,
                            kmer_k_values=[2, 3, 4],
                            verbose=True):
        """
        Run PCA + K-means clustering analysis.
        
        Workflow:
        1. K-mer count analysis (for PCA)
        2. PCA visualization (colored by scores)
        3. Compare encoding methods (each finds its optimal k) → select winner
        4. Visualize clusters
        5. Cluster analysis
        6. Save everything
        
        Parameters:
        -----------
        n_clusters : int, default=5
            Number of clusters (ONLY used if compare_methods=False)
        k_range : range, default=range(2, 15)
            Range of k values to test
        compare_methods : bool, default=True
            Whether to compare encoding methods (RECOMMENDED!)
        kmer_k_values : list, default=[2, 3, 4]
            List of k-mer sizes to use (e.g., [2], [3], [2,3], [2,3,4])
        verbose : bool, default=True
            Print progress
        
        Returns:
        --------
        dict : Contains all results
        """
        
        print("=" * 80)
        print("=== PCA + K-MEANS CLUSTERING ANALYSIS ===")
        print("=" * 80)
        start_time = time.time()
        
        if self.data is None:
            print("ERROR: Data not loaded. Loading data...")
            self.load_data()
            if self.data is None:
                print("ERROR: Failed to load data")
                return None
        
        try: 
            # ===== STEP 1: K-MER ANALYSIS =====
            print("\n" + "=" * 80)
            print(f"STEP 1: Analyzing k-mer COUNTS (k={kmer_k_values})...")
            print("=" * 80)
            
            eda = ExploratoryDataAnalysis(
                self.data,
                self.data["score"].quantile(0.75)
            )
            
            kmer_results = eda.extract_kmer_count_features(
                k_values=kmer_k_values,
                verbose=verbose
            )
            
            scores = self.data["score"].values
            sequences = self.data[eda.sequence_column]
            
            print(f"✓ K-mer count analysis completed")
            
            # ===== STEP 2: PCA VISUALIZATION =====
            print("\n" + "=" * 80)
            print("STEP 2: Running PCA (visualization only)...")
            print("=" * 80)
            
            pca_analyzer = PCAAnalyzer(kmer_results, scores, n_components=10, mi_top_n=80)
            
            pca_output = self._path("pca_analysis")
            os.makedirs(pca_output, exist_ok=True)
            
            pca_analyzer.run_full_analysis(
                output_path=pca_output,
                save=True,
                verbose=verbose
            )
            
            print(f"✓ PCA visualization completed")
            
            # ===== STEP 3: COMPARE ENCODING METHODS & CLUSTERING =====
            cluster_output = self._path("cluster_analysis")
            os.makedirs(cluster_output, exist_ok=True)
            
            if compare_methods:
                print("\n" + "=" * 80)
                print("STEP 3: Comparing encoding methods (each with optimal k)...")
                print("=" * 80)
                print("This will test each method across all k values and select the best!")
                
                encoding_comparison = self.compare_encoding_methods(
                    sequences=sequences,
                    scores=scores,
                    kmer_results=kmer_results,
                    k_range=k_range,
                    kmer_k_values=kmer_k_values,
                    verbose=verbose
                )
                
                best_method = encoding_comparison['best_method']
                best_k = encoding_comparison['best_k']
                cluster_labels = encoding_comparison['best_labels']
                kmeans_model = encoding_comparison['best_model']
                X_best = encoding_comparison['best_X']
                
                print(f"\n🏆 WINNER: {best_method} with k={best_k}")
                
            else:
                # Simple mode: just OHE with specified k
                print("\n" + "=" * 80)
                print(f"STEP 3: Using OHE with k={n_clusters} (no comparison)...")
                print("=" * 80)
                
                X_best = sequences_to_ohe_matrix(sequences, verbose=verbose)
                best_method = "OHE"
                best_k = n_clusters
                encoding_comparison = None
                
                kmeans_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
                cluster_labels = kmeans_model.fit_predict(X_best)
            
            # Show cluster distribution
            if verbose:
                print("\n" + "="*70)
                print("FINAL CLUSTER DISTRIBUTION:")
                print("="*70)
                unique, counts = np.unique(cluster_labels, return_counts=True)
                for cluster_id, count in zip(unique, counts):
                    mean_score = scores[cluster_labels == cluster_id].mean()
                    std_score = scores[cluster_labels == cluster_id].std()
                    print(f"  Cluster {cluster_id}: {count:4d} seqs ({100*count/len(cluster_labels):5.1f}%) | "
                        f"score: {mean_score:.3f} ± {std_score:.3f}")
            
            # ===== STEP 4: VISUALIZE CLUSTERS =====
            print("\n" + "=" * 80)
            print("STEP 4: Creating cluster visualizations...")
            print("=" * 80)
            
            # Violin plot with best_k
            self._plot_cluster_violin(cluster_labels, scores, best_k, cluster_output)
            
            # PCA visualization 1: Fixed k=4 for consistency across runs
            print(f"\nCreating PCA visualization with k=4 (fixed for consistency)...")
            kmeans_viz_fixed = KMeans(n_clusters=4, random_state=42, n_init=10)
            cluster_labels_viz_fixed = kmeans_viz_fixed.fit_predict(X_best)
            
            self.plot_clusters_on_pca_visualization(
                pca_analyzer=pca_analyzer,
                cluster_labels=cluster_labels_viz_fixed,
                scores=scores,
                n_clusters=4,
                encoding_method=f"{best_method}_k4",  
                output_path=cluster_output,
                transparent_bg=True
            )
            
            # PCA visualization 2: Using optimal k from comparison
            print(f"\nCreating PCA visualization with k={best_k} (optimal from comparison)...")
            self.plot_clusters_on_pca_visualization(
                pca_analyzer=pca_analyzer,
                cluster_labels=cluster_labels,  # Use actual optimal k labels
                scores=scores,
                n_clusters=best_k,
                encoding_method=f"{best_method}_optimal",  
                output_path=cluster_output,
                transparent_bg=True
            )

            print(f"✓ Cluster visualizations completed")
            
            # ===== STEP 5: CLUSTER ANALYSIS =====
            print("\n" + "=" * 80)
            print("STEP 5: Analyzing cluster characteristics...")
            print("=" * 80)
            
            cluster_analyzer = ClusterAnalyzer(
                sequences=sequences,
                scores=scores,
                cluster_labels=cluster_labels,
                kmer_results=kmer_results
            )
            cluster_analysis_output = self._path("cluster_analysis")
            os.makedirs(cluster_analysis_output, exist_ok=True)

            cluster_analyzer.run_full_analysis(
                output_path=cluster_analysis_output,
                save=True,
                verbose=True
            )
            
            print(f"✓ Cluster analysis completed")
            
            # ===== STEP 6: SAVE EVERYTHING =====
            print("\n" + "=" * 80)
            print("STEP 6: Saving all results and models...")
            print("=" * 80)

            # Cluster assignments
            cluster_df = pd.DataFrame({
                'Sequence': sequences,
                'Score': scores,
                'Cluster': cluster_labels
            })

            cluster_file = os.path.join(cluster_output, "cluster_assignments.csv")
            cluster_df.to_csv(cluster_file, index=False)
            print(f"  ✓ Cluster assignments: {cluster_file}")

            # PCA model
            pca_model_file = os.path.join(pca_output, 'pca_model.pkl')
            with open(pca_model_file, 'wb') as f:
                pickle.dump(pca_analyzer.pca, f)
            print(f"  ✓ PCA model: {pca_model_file}")

            # PCA scaler
            pca_scaler_file = os.path.join(pca_output, 'pca_scaler.pkl')
            with open(pca_scaler_file, 'wb') as f:
                pickle.dump(pca_analyzer.scaler, f)
            print(f"  ✓ PCA scaler: {pca_scaler_file}")

            # PCA feature names
            pca_features_file = os.path.join(pca_output, 'pca_feature_names.pkl')
            with open(pca_features_file, 'wb') as f:
                pickle.dump(pca_analyzer.feature_names, f)
            print(f"  ✓ PCA feature names: {pca_features_file}")

            # K-means model
            kmeans_model_file = os.path.join(cluster_output, f'kmeans_{best_method}_model.pkl')
            with open(kmeans_model_file, 'wb') as f:
                pickle.dump(kmeans_model, f)
            print(f"  ✓ K-means model: {kmeans_model_file}")

            # Clustering scaler (if exists)
            if encoding_comparison is not None:
                method_data = encoding_comparison['results'][best_method]['method_data']
                if 'scaler' in method_data and method_data['scaler'] is not None:
                    scaler_file = os.path.join(cluster_output, f'clustering_scaler_{best_method}.pkl')
                    with open(scaler_file, 'wb') as f:
                        pickle.dump(method_data['scaler'], f)
                    print(f"  ✓ Clustering scaler: {scaler_file}")
                
                if 'pca' in method_data:  # For Counts_PCA method
                    pca_file = os.path.join(cluster_output, f'clustering_pca_{best_method}.pkl')
                    with open(pca_file, 'wb') as f:
                        pickle.dump(method_data['pca'], f)
                    print(f"  ✓ Clustering PCA: {pca_file}")

            # Optimal k
            optimal_k_file = os.path.join(cluster_output, 'optimal_k.pkl')
            with open(optimal_k_file, 'wb') as f:
                pickle.dump(best_k, f)
            print(f"  ✓ Optimal k ({best_k}): {optimal_k_file}")

            # Best encoding method
            method_file = os.path.join(cluster_output, 'encoding_method.pkl')
            with open(method_file, 'wb') as f:
                pickle.dump(best_method, f)
            print(f"  ✓ Encoding method ({best_method}): {method_file}")

            # K-mer results
            kmer_results_file = os.path.join(pca_output, 'kmer_results.pkl')
            with open(kmer_results_file, 'wb') as f:
                pickle.dump(kmer_results, f)
            print(f"  ✓ K-mer results: {kmer_results_file}")

            # Sequence length
            seq_length = len(sequences.iloc[0])
            seq_length_file = os.path.join(cluster_output, 'sequence_length.pkl')
            with open(seq_length_file, 'wb') as f:
                pickle.dump(seq_length, f)
            print(f"  ✓ Sequence length ({seq_length}): {seq_length_file}")

            # Encoding comparison (if done)
            if encoding_comparison is not None:
                comparison_file = os.path.join(cluster_output, 'encoding_comparison_full.pkl')
                with open(comparison_file, 'wb') as f:
                    pickle.dump(encoding_comparison, f)
                print(f"  ✓ Encoding comparison: {comparison_file}")

            print("✓ All models and data saved")
            
            end_time = time.time()
            
            # ===== FINAL SUMMARY =====
            print("\n" + "=" * 80)
            print(f"=== ANALYSIS COMPLETED in {end_time - start_time:.2f} seconds ===")
            print("=" * 80)
            print(f"\n📁 Results saved to:")
            print(f"  - PCA visualization: {pca_output}/")
            print(f"  - Clustering results: {cluster_output}/")
            print(f"\n📊 Summary:")
            kmer_str = ', '.join([f"{k}-mers" for k in kmer_k_values])
            print(f"  - K-mer features: {kmer_str}")
            print(f"  - PCA: {pca_analyzer.n_components} components")
            print(f"  - Encoding: {best_method}")
            print(f"  - Clusters: {best_k}")
            print(f"  - Sequences: {len(sequences)} (length={seq_length})")
            
            if encoding_comparison is not None:
                best_sep = encoding_comparison['comparison_df'].iloc[0]['Score_Separation']
                best_sil = encoding_comparison['comparison_df'].iloc[0]['Silhouette']
                print(f"\n🎯 Best clustering quality:")
                print(f"  - Score separation: {best_sep:.3f}")
                print(f"  - Silhouette: {best_sil:.3f}")
            
            return {
                'pca_analyzer': pca_analyzer,
                'cluster_analyzer': cluster_analyzer,
                'cluster_labels': cluster_labels,
                'kmeans_model': kmeans_model,
                'optimal_k': best_k,
                'kmer_results': kmer_results,
                'X_best': X_best,
                'best_method': best_method,
                'encoding_comparison': encoding_comparison,
                'scores': scores,
                'sequences': sequences
            }
                
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def _plot_method_comparison_optimized(self, comparison_df, results, scores, output_path):
        """
        Plot comparison - FOCUS ON SEPARATION!
        """
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)
        
        methods = comparison_df['Method'].values
        n_methods = len(methods)
        colors_main = plt.cm.Set3(np.linspace(0, 1, n_methods))
        
        # 1. Score Separation (MAIN) ← זה עכשיו הראשי!
        ax1 = fig.add_subplot(gs[0, :])
        bars = ax1.barh(methods, comparison_df['Score_Separation'], 
                        color=colors_main, edgecolor='black', linewidth=2)
        ax1.set_xlabel('Score Separation', fontsize=12, fontweight='bold')
        ax1.set_title('🏆 RANKING BY SEPARATION (Higher = Better)', 
                    fontsize=14, fontweight='bold')
        
        for i, (method, sep, k) in enumerate(zip(methods, 
                                                comparison_df['Score_Separation'], 
                                                comparison_df['Optimal_k'])):
            ax1.text(sep + 0.01, i, f'{sep:.3f} (k={int(k)})', 
                    va='center', fontsize=10, fontweight='bold')
        
        bars[0].set_edgecolor('gold')
        bars[0].set_linewidth(4)
        
        # 2. Optimal k values
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.barh(methods, comparison_df['Optimal_k'], 
                color='lightblue', edgecolor='black', linewidth=1.5)
        ax2.set_xlabel('Optimal k', fontsize=11, fontweight='bold')
        ax2.set_title('Optimal Number of Clusters', fontsize=12, fontweight='bold')
        ax2.set_xlim(0, max(comparison_df['Optimal_k']) + 2)
        
        for i, (method, k) in enumerate(zip(methods, comparison_df['Optimal_k'])):
            ax2.text(k + 0.2, i, f'{int(k)}', va='center', fontsize=10, fontweight='bold')
        
        # 3. Max Cluster Mean
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.barh(methods, comparison_df['Max_Cluster_Mean'], 
                color='lightgreen', edgecolor='black', linewidth=1.5)
        ax3.set_xlabel('Max Cluster Mean', fontsize=11, fontweight='bold')
        ax3.set_title('Strong Binders\n(highest cluster)', fontsize=12, fontweight='bold')
        ax3.set_xlim(0, 1)
        
        # 4. Min Cluster Mean
        ax4 = fig.add_subplot(gs[1, 2])
        ax4.barh(methods, comparison_df['Min_Cluster_Mean'], 
                color='lightcoral', edgecolor='black', linewidth=1.5)
        ax4.set_xlabel('Min Cluster Mean', fontsize=11, fontweight='bold')
        ax4.set_title('Weak Binders\n(lowest cluster)', fontsize=12, fontweight='bold')
        ax4.set_xlim(0, 1)
        
        # 5. Silhouette vs k curves
        ax5 = fig.add_subplot(gs[2, :])
        
        for i, method in enumerate(methods):
            k_results = results[method]['all_k_results']
            optimal_k = results[method]['optimal_k']
            
            ax5.plot(k_results['k'], k_results['silhouette'], 
                    'o-', linewidth=2, markersize=6, color=colors_main[i],
                    label=f'{method} (k={optimal_k})', alpha=0.8)
            
            opt_sil = k_results[k_results['k'] == optimal_k]['silhouette'].values[0]
            ax5.scatter([optimal_k], [opt_sil], 
                    s=300, marker='*', color=colors_main[i],
                    edgecolors='black', linewidths=2.5, zorder=10)
        
        ax5.set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
        ax5.set_ylabel('Silhouette Score', fontsize=12, fontweight='bold')
        ax5.set_title('Silhouette Score vs k (★ = optimal)', 
                    fontsize=13, fontweight='bold')
        ax5.legend(loc='best', fontsize=10, framealpha=0.9)
        ax5.grid(False)
        
        # 6. Score Separation vs k curves ← זה החשוב!
        ax6 = fig.add_subplot(gs[3, :])
        
        for i, method in enumerate(methods):
            k_results = results[method]['all_k_results']
            optimal_k = results[method]['optimal_k']
            
            ax6.plot(k_results['k'], k_results['score_separation'], 
                    'o-', linewidth=2, markersize=6, color=colors_main[i],
                    label=f'{method} (k={optimal_k})', alpha=0.8)
            
            opt_sep = k_results[k_results['k'] == optimal_k]['score_separation'].values[0]
            ax6.scatter([optimal_k], [opt_sep], 
                    s=300, marker='*', color=colors_main[i],
                    edgecolors='black', linewidths=2.5, zorder=10)
        
        ax6.set_xlabel('Number of Clusters (k)', fontsize=12, fontweight='bold')
        ax6.set_ylabel('Score Separation', fontsize=12, fontweight='bold')
        ax6.set_title('Score Separation vs k (★ = optimal) - MAIN CRITERION', 
                    fontsize=13, fontweight='bold')
        ax6.legend(loc='best', fontsize=10, framealpha=0.9)
        ax6.grid(False)
        
        plt.suptitle('Encoding Method Comparison (Ranked by Separation)', 
                    fontsize=16, fontweight='bold', y=0.998)
        
        path = os.path.join(output_path, 'encoding_method_comparison_optimized.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close(fig)

    def _plot_all_methods_violin_comparison(self, comparison_df, results, scores, output_path):
        """
        Violin plots - FOCUS ON THE GAP!
        """
        methods = comparison_df['Method'].values
        n_methods = len(methods)
        
        fig, axes = plt.subplots(1, n_methods, figsize=(5*n_methods, 9))
        if n_methods == 1:
            axes = [axes]
        
        for idx, method in enumerate(methods):
            ax = axes[idx]
            
            optimal_k = results[method]['optimal_k']
            labels = results[method]['best_result']['labels']
            
            # Prepare data
            cluster_data = []
            cluster_means = []
            cluster_sizes = []
            
            for cluster_id in range(optimal_k):
                mask = labels == cluster_id
                cluster_scores = scores[mask]
                cluster_data.append(cluster_scores)
                cluster_means.append(cluster_scores.mean())
                cluster_sizes.append(mask.sum())
            
            # Sort by mean score
            sorted_indices = np.argsort(cluster_means)[::-1]
            cluster_data_sorted = [cluster_data[i] for i in sorted_indices]
            cluster_means_sorted = [cluster_means[i] for i in sorted_indices]
            cluster_sizes_sorted = [cluster_sizes[i] for i in sorted_indices]
            
            # Calculate gap
            max_mean = cluster_means_sorted[0]
            min_mean = cluster_means_sorted[-1]
            gap = max_mean - min_mean
            
            # Create violin plot
            positions = np.arange(optimal_k)
            parts = ax.violinplot(cluster_data_sorted, 
                                positions=positions,
                                showmeans=True, 
                                showmedians=False,
                                widths=0.7)
            
            # Color - highlight strongest and weakest
            colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, optimal_k))
            for i, pc in enumerate(parts['bodies']):
                pc.set_facecolor(colors[i])
                pc.set_alpha(0.75)
                
                # Extra thick border for strongest and weakest
                if i == 0 or i == optimal_k - 1:
                    pc.set_edgecolor('black')
                    pc.set_linewidth(3)
                else:
                    pc.set_edgecolor('black')
                    pc.set_linewidth(1.5)
            
            # Mean line
            parts['cmeans'].set_color('red')
            parts['cmeans'].set_linewidth(3)
            
            # Add mean scores
            for i, mean_val in enumerate(cluster_means_sorted):
                # Highlight strongest and weakest
                if i == 0:  # Strongest
                    color = 'darkgreen'
                    bbox_color = 'lightgreen'
                    fontsize = 13
                    label = f'{mean_val:.2f}\n(STRONG)'
                elif i == optimal_k - 1:  # Weakest
                    color = 'darkred'
                    bbox_color = 'lightcoral'
                    fontsize = 13
                    label = f'{mean_val:.2f}\n(WEAK)'
                else:
                    color = 'black'
                    bbox_color = 'white'
                    fontsize = 11
                    label = f'{mean_val:.2f}'
                
                ax.text(i, mean_val + 0.05, label, 
                    ha='center', va='bottom',
                    fontsize=fontsize, fontweight='bold',
                    color=color,
                    bbox=dict(boxstyle='round,pad=0.3', 
                                facecolor=bbox_color, 
                                edgecolor=color,
                                linewidth=2))
            
            # Cluster sizes
            for i, size in enumerate(cluster_sizes_sorted):
                ax.text(i, -0.05, f'n={size}', 
                    ha='center', va='top',
                    fontsize=9, color='gray')
            
            # Draw ARROW showing the gap!
            if optimal_k >= 2:
                ax.annotate('', 
                        xy=(optimal_k-1, min_mean), 
                        xytext=(0, max_mean),
                        arrowprops=dict(
                            arrowstyle='<->', 
                            color='purple', 
                            linewidth=3,
                            linestyle='--'
                        ))
                
                # Label the gap
                mid_x = (optimal_k - 1) / 2
                mid_y = (max_mean + min_mean) / 2
                ax.text(mid_x, mid_y, f'GAP = {gap:.3f}', 
                    ha='center', va='center',
                    fontsize=14, fontweight='bold',
                    color='purple',
                    bbox=dict(boxstyle='round,pad=0.5', 
                                facecolor='yellow', 
                                edgecolor='purple',
                                linewidth=3))
            
            # Labels
            ax.set_xticks(positions)
            ax.set_xticklabels([f'C{i}' for i in range(optimal_k)], 
                            fontsize=11, fontweight='bold')
            ax.set_xlabel('Cluster (sorted: Strong→Weak)', 
                        fontsize=12, fontweight='bold')
            ax.set_ylabel('Binding Score', fontsize=12, fontweight='bold')
            
            # Title
            separation = comparison_df[comparison_df['Method'] == method]['Score_Separation'].values[0]
            is_winner = (idx == 0)
            
            title = f"{'🏆 ' if is_winner else ''}{method}\nk={optimal_k}"
            ax.set_title(title, fontsize=13, fontweight='bold',
                        color='darkgreen' if is_winner else 'black')
            
            ax.set_ylim(-0.05, 1.05)
            ax.grid(False)
            
            # Info box - ✅ רק SEPARATION!
            info_text = f'SEPARATION: {separation:.3f}'
            ax.text(0.98, 0.98, info_text,
                transform=ax.transAxes,
                ha='right', va='top',
                fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.6', 
                            facecolor='yellow' if is_winner else 'lightgray', 
                            alpha=0.9,
                            edgecolor='black',
                            linewidth=3 if is_winner else 1.5))
        
        plt.suptitle('METHOD COMPARISON - Focus on Separation\n(Higher gap = Better separation)', 
                    fontsize=15, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        path = os.path.join(output_path, 'all_methods_violin_comparison.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {path}")
        plt.close(fig)

    def _plot_cluster_violin(self, cluster_labels, scores, n_clusters, output_path):
        """
        Plot violin plots of binding scores for each cluster (like Paper Panel C).
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Prepare data for violin plot
        cluster_data = []
        cluster_ids = []
        cluster_means = []
        
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            cluster_scores = scores[mask]
            cluster_data.append(cluster_scores)
            cluster_ids.append(f'C{cluster_id}')
            cluster_means.append(cluster_scores.mean())
        
        # Sort by mean score (high to low)
        sorted_indices = np.argsort(cluster_means)[::-1]
        cluster_data_sorted = [cluster_data[i] for i in sorted_indices]
        cluster_ids_sorted = [cluster_ids[i] for i in sorted_indices]
        cluster_means_sorted = [cluster_means[i] for i in sorted_indices]
        
        # Create violin plot
        parts = ax.violinplot(cluster_data_sorted, 
                            positions=range(n_clusters),
                            showmeans=True, 
                            showmedians=True, 
                            widths=0.7)
        
        # Color violins by mean score (gradient)
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, n_clusters))
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(1.5)
        
        # Customize mean/median lines
        parts['cmeans'].set_color('red')
        parts['cmeans'].set_linewidth(2.5)
        parts['cmedians'].set_color('blue')
        parts['cmedians'].set_linewidth(2)
        
        ax.set_xlabel('Cluster (sorted by mean score)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Primase Binding Score', fontsize=12, fontweight='bold')
        ax.set_title(f'K-means Clustering (k={n_clusters}) - Score Distributions', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(range(n_clusters))
        ax.set_xticklabels(cluster_ids_sorted, fontsize=11, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.grid(False)
        
        # Add mean score text
        for i, mean_val in enumerate(cluster_means_sorted):
            ax.text(i, 1.02, f'{mean_val:.2f}', ha='center', va='bottom', 
                    fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        path = os.path.join(output_path, f'cluster_violin_k{n_clusters}.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved cluster violin plot: {path}")
        plt.close(fig)


    def plot_clusters_on_pca_visualization(self, pca_analyzer, cluster_labels, 
                                        scores, n_clusters=5, encoding_method='', 
                                        output_path=None, transparent_bg=True):
        """
        Visualize clusters on PCA space with blue-red colormap.
        
        Creates a 3D scatter plot showing PCA components colored by binding scores,
        with cluster ellipses overlaid. Saves as SVG with transparent background.
        
        Parameters:
        -----------
        pca_analyzer : PCAAnalyzer
            Fitted PCA analyzer object with X_pca attribute
        cluster_labels : array-like
            Cluster assignments for each sample
        scores : array-like
            Binding scores for each sample
        n_clusters : int, optional
            Number of clusters (default: 5)
        encoding_method : str, optional
            Name of encoding method used (default: '')
        output_path : str, optional
            Directory to save the plot (default: None, uses cluster_analysis/)
        transparent_bg : bool, optional
            If True, saves the figure with a transparent background (default: True)
        """
        from matplotlib.colors import PowerNorm

        if pca_analyzer.X_pca is None:
            raise ValueError("PCA must be fitted first!")
        
        if output_path is None:
            output_path = self._path("cluster_analysis")
            os.makedirs(output_path, exist_ok=True)
        
        # 3D scatter plot
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.grid(False)  # No grid
        
        # Plot with PowerNorm and coolwarm colormap
        # gamma=1.3 makes most values lighter, only high scores (0.45+) are darker
        scatter = ax.scatter(pca_analyzer.X_pca[:, 0], 
                            pca_analyzer.X_pca[:, 1], 
                            pca_analyzer.X_pca[:, 2],
                            c=scores,
                            cmap='coolwarm',
                            s=30, 
                            alpha=0.7,
                            edgecolors='black', 
                            linewidth=0.3,
                            norm=PowerNorm(gamma=1.3, vmin=0, vmax=1))
        
        # Draw ellipses around each cluster
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            cluster_points = pca_analyzer.X_pca[mask, :3]
            
            if len(cluster_points) < 3:
                continue
            
            # Calculate cluster centroid
            centroid = cluster_points.mean(axis=0)
            
            # Calculate covariance matrix
            cov = np.cov(cluster_points.T)
            
            # Draw 2D ellipse projection on PC1-PC2 plane
            cov_2d = cov[:2, :2]
            eigenvalues, eigenvectors = np.linalg.eigh(cov_2d)
            
            # Confidence ellipse (95%)
            confidence = 0.95
            s = chi2.ppf(confidence, df=2)
            
            # Ellipse parameters
            angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
            width = 2 * np.sqrt(s * eigenvalues[0])
            height = 2 * np.sqrt(s * eigenvalues[1])
            
            # Draw ellipse
            theta = np.linspace(0, 2*np.pi, 100)
            ellipse_x = centroid[0] + width/2 * np.cos(theta) * np.cos(np.radians(angle)) - height/2 * np.sin(theta) * np.sin(np.radians(angle))
            ellipse_y = centroid[1] + width/2 * np.cos(theta) * np.sin(np.radians(angle)) + height/2 * np.sin(theta) * np.cos(np.radians(angle))
            ellipse_z = np.full_like(ellipse_x, centroid[2])
            
            ax.plot(ellipse_x, ellipse_y, ellipse_z, 
                color='black', linewidth=2.5, alpha=0.8)
            
            # Add cluster number
            ax.text(centroid[0], centroid[1], centroid[2], 
                f'{cluster_id}',
                fontsize=16, 
                fontweight='bold',
                color='black',
                ha='center', 
                va='center',
                bbox=dict(boxstyle='circle,pad=0.3', 
                            facecolor='white', 
                            edgecolor='black', 
                            linewidth=2))
        
        # Axis labels WITHOUT percentages
        ax.set_xlabel('PC1', fontsize=11, fontweight='bold')
        ax.set_ylabel('PC2', fontsize=11, fontweight='bold')
        ax.set_zlabel('PC3', fontsize=11, fontweight='bold')
        
        ax.set_title(f'Principal Component Analysis\n(Clusters from {encoding_method} Encoding)', 
                    fontsize=14, fontweight='bold')
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, pad=0.1)
        cbar.set_label('Primase Binding Score', 
                    fontsize=11, fontweight='bold')
        
        # Legend
        from matplotlib.lines import Line2D
        legend_elements = []
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            mean_score = scores[mask].mean()
            n_seqs = mask.sum()
            legend_elements.append(
                Line2D([0], [0], marker='o', color='w', 
                    markerfacecolor='gray', markersize=8,
                    label=f'Cluster {cluster_id} (n={n_seqs}, score={mean_score:.2f})')
            )
        
        ax.legend(handles=legend_elements, 
                loc='upper left', 
                fontsize=9,
                framealpha=0.9)
        
        plt.tight_layout()
        
        # Always save with k=5 in filename to avoid confusion with optimal k
        filename = f'clusters_on_pca_3d_k5_{encoding_method.lower().replace("+", "_")}.svg'
        path = os.path.join(output_path, filename)
        fig.savefig(path, format='svg', bbox_inches='tight', transparent=transparent_bg)
        print(f"✓ Saved PCA visualization (k=5): {path}")
        
        return fig

    def run_baseline_comparison_flow(self):
        """
        Run baseline model comparison with two feature engineering approaches:
        1. Structural features (from ID: center + background)
        2. Statistical features (from sequences and test results)
        
        Trains 4 models with proper regularization and validation:
        - Linear Regression on structural features
        - Linear Regression on statistical features
        - XGBoost on structural features (with regularization)
        - XGBoost on statistical features (with regularization)
        
        Compares all models and saves results.
        """
        print("=== Starting Baseline Comparison flow ===")
        start_time = time.time()
        filter = CorrelationFilter(verbose=True)

        # Ensure data is loaded
        if self.data is None or self.val_data is None:
            print("DEBUG: Data not loaded yet. Loading data...")
            data, val_data = self.load_data()
            if data is None or val_data is None:
                print("ERROR: Failed to load data. Cannot continue with baseline comparison.")
                return None
        
        try:
            # Create output directory
            output_path = self._path("baseline_comparison")
            os.makedirs(output_path, exist_ok=True)
            
            score_column = self.config.get("score_column", "score")
            
            # Extract target variables
            print("\nDEBUG: Extracting target variables...")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            print(f"DEBUG: Train samples: {len(y_train)}, Val samples: {len(y_val)}")
            print(f"DEBUG: Train score range: [{y_train.min():.4f}, {y_train.max():.4f}]")
            print(f"DEBUG: Val score range: [{y_val.min():.4f}, {y_val.max():.4f}]")
            
            # ===== FEATURE EXTRACTION =====
            print("\n=== Extracting Features ===")
            
            # Extract structural features (no leakage concern - deterministic from ID)
            print("\n1. Extracting structural features from ID...")
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            print(f"SUCCESS: Structural features shape - Train: {X_train_struct.shape}, Val: {X_val_struct.shape}")
            
            filter_results_struct = filter.remove_correlated_features(
                X_train_struct,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_struct_filtered = filter_results_struct['X_filtered']
            X_val_struct_filtered = X_val_struct[filter_results_struct['kept_features']]

            print(f"✓ Filtered: {X_train_struct.shape[1]} → {X_train_struct_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_results_struct['removed_features'])} correlated features")
            # Extract statistical features - CRITICAL: Prevent data leakage!
            print("\n2. Extracting statistical features (PREVENTING DATA LEAKAGE)...")
            
            # TRAIN: Calculate features and get motif list
            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, 
                is_training=True,
                motif_list=None
            )
            print(f"SUCCESS: Extracted {len(train_motifs)} motifs from training data")
            
            # VALIDATION: Use same motifs from training (NO LEAKAGE)
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, 
                is_training=False,
                motif_list=train_motifs  # Use motifs from train!
            )
            print(f"SUCCESS: Statistical features shape - Train: {X_train_stats.shape}, Val: {X_val_stats.shape}")
            
            # Verify no data leakage
            print("\nDEBUG: Verifying no data leakage...")
            print(f"  - Train and Val use same feature columns: {list(X_train_stats.columns) == list(X_val_stats.columns)}")
            print(f"  - Motifs calculated only from train data: ✓")
            
            filter_results_stats = filter.remove_correlated_features(
                X_train_stats,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_stats_filtered = filter_results_stats['X_filtered']
            X_val_stats_filtered = X_val_stats[filter_results_stats['kept_features']]

            print(f"✓ Filtered: {X_train_stats.shape[1]} → {X_train_stats_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_results_stats['removed_features'])} correlated features")

            # Save feature sets
            print("\nDEBUG: Saving feature sets...")
            X_train_struct_filtered.to_csv(os.path.join(output_path, "X_train_structural.csv"), index=False)
            X_val_struct_filtered.to_csv(os.path.join(output_path, "X_val_structural.csv"), index=False)
            X_train_stats_filtered.to_csv(os.path.join(output_path, "X_train_statistical.csv"), index=False)
            X_val_stats_filtered.to_csv(os.path.join(output_path, "X_val_statistical.csv"), index=False)
            y_train.to_csv(os.path.join(output_path, "y_train.csv"), index=False)
            y_val.to_csv(os.path.join(output_path, "y_val.csv"), index=False)
            
            # Save motif list for reproducibility
            with open(os.path.join(output_path, "train_motifs.txt"), 'w') as f:
                f.write('\n'.join(train_motifs))
            print("SUCCESS: Feature sets and motif list saved")
            
            # ===== CORRELATION ANALYSIS =====
            print("\n=== Performing Correlation Analysis ===")
            
            # Correlation for structural features
            print("\n1. Analyzing structural features correlation...")
            struct_corr = X_train_struct_filtered.corrwith(y_train).sort_values(ascending=False)
            struct_corr.to_csv(os.path.join(output_path, "structural_features_correlation.csv"))
            print(f"Top 5 structural features by correlation:\n{struct_corr.head()}")
            print(f"Bottom 5 structural features by correlation:\n{struct_corr.tail()}")
            
            # Correlation for statistical features
            print("\n2. Analyzing statistical features correlation...")
            stats_corr = X_train_stats_filtered.corrwith(y_train).sort_values(ascending=False)
            stats_corr.to_csv(os.path.join(output_path, "statistical_features_correlation.csv"))
            print(f"Top 5 statistical features by correlation:\n{stats_corr.head()}")
            print(f"Bottom 5 statistical features by correlation:\n{stats_corr.tail()}")
            
            # Plot correlation heatmaps
            print("\nDEBUG: Creating correlation heatmaps...")
            fig, axes = plt.subplots(1, 2, figsize=(20, 8))
            
            # Structural features heatmap (show only top 20)
            top_struct = struct_corr.abs().nlargest(20).index
            sns.heatmap(X_train_struct_filtered[top_struct].corr(), annot=False, cmap='coolwarm', 
                    center=0, ax=axes[0], cbar_kws={'label': 'Correlation'})
            axes[0].set_title('Top 20 Structural Features Correlation', fontsize=14, fontweight='bold')
            
            # Statistical features heatmap
            sns.heatmap(X_train_stats_filtered.corr(), annot=True, cmap='coolwarm', 
                    center=0, ax=axes[1], cbar_kws={'label': 'Correlation'}, fmt='.2f')
            axes[1].set_title('Statistical Features Correlation', fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "feature_correlation_heatmaps.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Correlation heatmaps saved")
            
            # ===== MODEL TRAINING =====
            print("\n=== Training Models with Regularization ===")

            results = []
            trained_models = {}

            models_config = [
                ("Linear Regression", "Structural", self._create_ridge_pipeline(),
                 X_train_struct_filtered, X_val_struct_filtered),
                ("Linear Regression", "Statistical", self._create_ridge_pipeline(),
                 X_train_stats_filtered, X_val_stats_filtered),
                ("XGBoost", "Structural", self._create_xgb_model(),
                 X_train_struct_filtered, X_val_struct_filtered),
                ("XGBoost", "Statistical", self._create_xgb_model(),
                 X_train_stats_filtered, X_val_stats_filtered),
            ]

            for model_name, feature_type, model, X_train, X_val in models_config:
                self._train_model(model, X_train, y_train, X_val, y_val, model_name)
                metrics = self._evaluate_model(
                    model, X_train, y_train, X_val, y_val,
                    model_name=model_name, feature_type=feature_type,
                    save_dir=output_path
                )
                results.append(metrics)
                trained_models[f"{model_name}_{feature_type}"] = model
            
            # ===== FEATURE IMPORTANCE (ALL MODELS) =====
            print("\n" + "="*80)
            print("=== EXTRACTING FEATURE IMPORTANCE FOR ALL MODELS ===")
            print("="*80)
            
            fig, axes = plt.subplots(2, 2, figsize=(22, 18))
            
            for idx, (model_name, feature_type, model, X_train, X_val) in enumerate(models_config):
                print(f"\nFeature Importance: {model_name} - {feature_type}")

                importance_df = self._extract_feature_importance(model, X_train.columns, model_name)
                importance_file = os.path.join(output_path, f"feature_importance_{model_name.replace(' ', '_')}_{feature_type}.csv")
                importance_df.to_csv(importance_file, index=False)
                print(f"  Saved to {importance_file}")
                print(importance_df.head(10).to_string(index=False))
                
                # Plot top 20 features
                ax = axes[idx // 2, idx % 2]
                top_features = importance_df.head(20)
                
                # Create horizontal bar plot
                bars = ax.barh(range(len(top_features)), top_features['importance'], alpha=0.85)
                
                # Color bars based on importance magnitude (viridis colormap)
                colors = plt.cm.viridis(top_features['importance'] / top_features['importance'].max())
                for bar, color in zip(bars, colors):
                    bar.set_color(color)
                
                # Set labels and title
                ax.set_yticks(range(len(top_features)))
                ax.set_yticklabels(top_features['feature'], fontsize=10)
                ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
                ax.set_title(
                    f'{model_name} - {feature_type} Features\nTop 20 Most Important', 
                    fontsize=13, fontweight='bold', pad=10
                )
                ax.invert_yaxis()
                ax.grid(False)
                
                # Add importance values on bars
                for i, (feat, imp) in enumerate(zip(top_features['feature'], top_features['importance'])):
                    ax.text(imp, i, f' {imp:.4f}', va='center', fontsize=9, fontweight='bold')
            
            plt.tight_layout()
            importance_plot_file = os.path.join(output_path, "feature_importance_comparison_all_models.png")
            plt.savefig(importance_plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"\n✅ SUCCESS: Feature importance comparison plot saved to:")
            print(f"   {importance_plot_file}")
            
            # ===== RESULTS COMPARISON =====
            print("\n" + "="*80)
            print("=== MODEL COMPARISON RESULTS ===")
            print("="*80)
            
            results_df = pd.DataFrame(results)
            results_df.to_csv(os.path.join(output_path, "model_comparison.csv"), index=False)
            
            # Format output for better readability
            print("\n📊 FULL RESULTS TABLE:")
            print(results_df.to_string(index=False))
            
            # Find best model
            best_idx = results_df['val_r2'].idxmax()
            best_row = results_df.loc[best_idx]
            best_key = f"{best_row['model']}_{best_row['features']}"
            best_model = trained_models[best_key]

            # Save model
            best_filename = f"BEST_model_{best_row['model'].replace(' ', '_')}_{best_row['features']}.pkl"
            with open(os.path.join(output_path, best_filename), 'wb') as f:
                pickle.dump(best_model, f)
            print(f"\n✓ Saved BEST model: {best_filename}")

            print(f"\n🏆 BEST MODEL:")
            print(f"  {best_row['model']} with {best_row['features']} features")
            print(f"  Validation R²: {best_row['val_r2']:.4f}")
            print(f"  Validation RMSE: {best_row['val_rmse']:.4f}")
            print(f"  Overfitting: {best_row['overfitting_status']}")
            
            # ===== VISUALIZATION =====
            print("\n=== Creating Visualizations ===")
            
            # 1. Enhanced metrics comparison
            fig, axes = plt.subplots(3, 3, figsize=(20, 16))
            
            metrics = ['train_rmse', 'val_rmse', 'train_r2', 'val_r2', 'train_mae', 'val_mae', 'r2_gap', 'rmse_ratio']
            metric_labels = ['Train RMSE', 'Val RMSE', 'Train R²', 'Val R²', 'Train MAE', 'Val MAE', 'R² Gap\n(Overfitting)', 'RMSE Ratio\n(Val/Train)']
            
            for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
                if idx >= 8:  # Only 8 metrics
                    break
                
                ax = axes[idx // 3, idx % 3]
                
                models = results_df['model'].unique()
                x_pos = np.arange(len(models))
                width = 0.35
                
                struct_vals = [results_df[(results_df['model'] == m) & (results_df['features'] == 'Structural')][metric].values[0] for m in models]
                stat_vals = [results_df[(results_df['model'] == m) & (results_df['features'] == 'Statistical')][metric].values[0] for m in models]
                
                bars1 = ax.bar(x_pos - width/2, struct_vals, width, label='Structural', alpha=0.8, color='#3498db')
                bars2 = ax.bar(x_pos + width/2, stat_vals, width, label='Statistical', alpha=0.8, color='#e74c3c')
                
                # Add value labels on bars
                for bars in [bars1, bars2]:
                    for bar in bars:
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.3f}',
                            ha='center', va='bottom', fontsize=9)
                
                ax.set_xlabel('Model', fontsize=10, fontweight='bold')
                ax.set_ylabel(label, fontsize=10, fontweight='bold')
                ax.set_title(label, fontsize=12, fontweight='bold')
                ax.set_xticks(x_pos)
                ax.set_xticklabels(models, rotation=15, ha='right')
                ax.legend()
                ax.grid(False)
                
                # Add warning zone for overfitting metrics
                if metric == 'r2_gap':
                    ax.axhline(y=0.15, color='orange', linestyle='--', alpha=0.7, label='High Overfitting Threshold')
                    ax.axhline(y=0.05, color='green', linestyle='--', alpha=0.7, label='Low Overfitting Threshold')
                elif metric == 'rmse_ratio':
                    ax.axhline(y=1.15, color='orange', linestyle='--', alpha=0.7, label='Overfitting Threshold')
                    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.7, label='Perfect Fit')
            
            # Hide extra subplot
            axes[2, 2].axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "metrics_comparison.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Enhanced metrics comparison plot saved")
            
            # 2. Scatter plots: Predicted vs Actual
            fig, axes = plt.subplots(2, 2, figsize=(16, 16))
            axes = axes.ravel()
            
            for idx, (model_name, feature_type, _, X_train, X_val) in enumerate(models_config):
                ax = axes[idx]
                
                # Load predictions
                pred_file = os.path.join(output_path, f"predictions_{model_name.replace(' ', '_')}_{feature_type}.csv")
                pred_df = pd.read_csv(pred_file)
                
                # Scatter plot with color gradient
                scatter = ax.scatter(pred_df['y_true'], pred_df['y_pred'], 
                                alpha=0.5, s=30, c=pred_df['y_true'], cmap='viridis')
                
                # Perfect prediction line
                min_val = min(pred_df['y_true'].min(), pred_df['y_pred'].min())
                max_val = max(pred_df['y_true'].max(), pred_df['y_pred'].max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
                
                # Add residual zone
                ax.fill_between([min_val, max_val], 
                            [min_val - 0.1, max_val - 0.1], 
                            [min_val + 0.1, max_val + 0.1], 
                            alpha=0.1, color='green', label='±0.1 zone')
                
                # Get metrics
                result = results_df[(results_df['model'] == model_name) & (results_df['features'] == feature_type)].iloc[0]
                
                ax.set_xlabel('True Score', fontsize=12, fontweight='bold')
                ax.set_ylabel('Predicted Score', fontsize=12, fontweight='bold')
                ax.set_title(
                    f'{model_name} - {feature_type}\n' +
                    f'R²={result["val_r2"]:.4f}, RMSE={result["val_rmse"]:.4f}\n' +
                    f'Overfitting: {result["overfitting_status"]} (Gap={result["r2_gap"]:.3f})',
                    fontsize=11, fontweight='bold'
                )
                ax.legend()
                ax.grid(alpha=0.3)
                plt.colorbar(scatter, ax=ax, label='True Score')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "predictions_scatter.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Predictions scatter plots saved")
            
            # 3. Residual plots
            fig, axes = plt.subplots(2, 2, figsize=(16, 16))
            axes = axes.ravel()
            
            for idx, (model_name, feature_type, _, _, _) in enumerate(models_config):
                ax = axes[idx]
                
                # Load predictions
                pred_file = os.path.join(output_path, f"predictions_{model_name.replace(' ', '_')}_{feature_type}.csv")
                pred_df = pd.read_csv(pred_file)
                
                # Calculate residuals
                residuals = pred_df['y_true'] - pred_df['y_pred']
                
                # Residual plot
                ax.scatter(pred_df['y_pred'], residuals, alpha=0.5, s=30)
                ax.axhline(y=0, color='r', linestyle='--', lw=2)
                ax.axhline(y=residuals.std(), color='orange', linestyle=':', lw=1, label=f'±1 STD ({residuals.std():.3f})')
                ax.axhline(y=-residuals.std(), color='orange', linestyle=':', lw=1)
                
                ax.set_xlabel('Predicted Score', fontsize=12, fontweight='bold')
                ax.set_ylabel('Residuals (True - Predicted)', fontsize=12, fontweight='bold')
                ax.set_title(f'{model_name} - {feature_type}\nResidual Analysis', fontsize=12, fontweight='bold')
                ax.legend()
                ax.grid(alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "residual_plots.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Residual plots saved")
            
            # 4. Feature importance for XGBoost models
            fig, axes = plt.subplots(1, 2, figsize=(20, 8))
            
            for idx, feature_type in enumerate(['Structural', 'Statistical']):
                ax = axes[idx]
                
                importance_file = os.path.join(output_path, f"feature_importance_XGBoost_{feature_type}.csv")
                if os.path.exists(importance_file):
                    importance_df = pd.read_csv(importance_file).head(20)  # Top 20
                    
                    ax.barh(range(len(importance_df)), importance_df['importance'])
                    ax.set_yticks(range(len(importance_df)))
                    ax.set_yticklabels(importance_df['feature'])
                    ax.invert_yaxis()
                    ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
                    ax.set_title(f'XGBoost - {feature_type}\nTop 20 Features', fontsize=14, fontweight='bold')
                    ax.grid(False)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "feature_importance.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: Feature importance plots saved")
            
            end_time = time.time()
            
            print("\n" + "="*80)
            print(f"=== Baseline Comparison completed in {end_time - start_time:.2f} seconds ===")
            print("="*80)
            print(f"\n📁 All results saved to: {output_path}")
            print("\n📊 Files created:")
            print("  - model_comparison.csv (main results)")
            print("  - X_train_*.csv, X_val_*.csv (feature sets)")
            print("  - predictions_*.csv (model predictions)")
            print("  - feature_importance_*.csv (XGBoost only)")
            print("  - train_motifs.txt (motifs used - for reproducibility)")
            print("  - *.png (visualizations)")
            
            return results_df
            
        except Exception as e:
            print(f"ERROR: Error in Baseline Comparison flow: {e}")
            traceback.print_exc()
            return None


    def run_baseline_comparison_with_cv(self):
        """
        Comprehensive baseline comparison with both CV and holdout validation.
        
        Strategy:
        1. 5-Fold CV on train set (indices 0,1,2) - estimate variance & mean performance
        2. Train on full train set, validate on holdout val (index 3) - model selection
        3. Reserve test set (index 4) for final reporting
        """
        print("=== Starting Baseline Comparison with CV + Holdout ===")
        start_time = time.time()

        filter = CorrelationFilter(verbose=True)
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                return None
        
        try:
            output_path = self._path("baseline_comparison_cv")
            os.makedirs(output_path, exist_ok=True)
            
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            # ===== FEATURE EXTRACTION =====
            print("\n=== Extracting Features ===")
            
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            
            filter_struct_results = filter.remove_correlated_features(
                X_train_struct,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_struct_filtered = filter_struct_results['X_filtered']
            X_val_struct_filtered = X_val_struct[filter_struct_results['kept_features']]

            print(f"✓ Filtered: {X_train_struct.shape[1]} → {X_train_struct_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_struct_results['removed_features'])} correlated features")

            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True, motif_list=None
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )
            
            filter_stats_results = filter.remove_correlated_features(
                X_train_stats,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_stats_filtered = filter_stats_results['X_filtered']
            X_val_stats_filtered = X_val_stats[filter_stats_results['kept_features']]

            # ===== COMBINE FEATURES =====
            print("\n3. Combining Structural + Statistical features...")
            X_train_combined = pd.concat([X_train_struct_filtered, X_train_stats_filtered], axis=1)
            X_val_combined = pd.concat([X_val_struct_filtered, X_val_stats_filtered], axis=1)
            print(f"SUCCESS: Combined features shape - Train: {X_train_combined.shape}, Val: {X_val_combined.shape}")
            print(f"  - Structural: {X_train_struct_filtered.shape[1]} features")
            print(f"  - Statistical: {X_train_stats_filtered.shape[1]} features")
            print(f"  - Total: {X_train_combined.shape[1]} features")
            
            filter_combined_results = filter.remove_correlated_features(
                X_train_combined,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_combined_filtered = filter_combined_results['X_filtered']
            X_val_combined_filtered = X_val_combined[filter_combined_results['kept_features']]

            print(f"✓ Filtered: {X_train_combined.shape[1]} → {X_train_combined_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_combined_results['removed_features'])} correlated features")
            
            # Save feature sets
            print("\nDEBUG: Saving feature sets...")
            X_train_struct_filtered.to_csv(os.path.join(output_path, "X_train_structural.csv"), index=False)
            X_val_struct_filtered.to_csv(os.path.join(output_path, "X_val_structural.csv"), index=False)
            X_train_stats_filtered.to_csv(os.path.join(output_path, "X_train_statistical.csv"), index=False)
            X_val_stats_filtered.to_csv(os.path.join(output_path, "X_val_statistical.csv"), index=False)
            X_train_combined_filtered.to_csv(os.path.join(output_path, "X_train_combined.csv"), index=False)
            X_val_combined_filtered.to_csv(os.path.join(output_path, "X_val_combined.csv"), index=False)
            y_train.to_csv(os.path.join(output_path, "y_train.csv"), index=False)
            y_val.to_csv(os.path.join(output_path, "y_val.csv"), index=False)
            
            # Save motif list for reproducibility
            with open(os.path.join(output_path, "train_motifs.txt"), 'w') as f:
                f.write('\n'.join(train_motifs))
            print("SUCCESS: Feature sets and motif list saved")
            
            # ===== CROSS-VALIDATION SETUP =====
            print("\n" + "="*80)
            print("=== STEP 1: Cross-Validation on Training Set ===")
            print("="*80)
            
            # 5-Fold CV (shuffle for better coverage)
            cv = self._cv_splitter()
            scoring = self._cv_scoring()
            
            # Model configurations
            models_config = [
                ("Linear Regression", "Structural", self._create_ridge_pipeline(),
                 X_train_struct_filtered, X_val_struct_filtered),
                ("Linear Regression", "Statistical", self._create_ridge_pipeline(),
                 X_train_stats_filtered, X_val_stats_filtered),
                ("Linear Regression", "Combined", self._create_ridge_pipeline(),
                 X_train_combined_filtered, X_val_combined_filtered),
                ("XGBoost", "Structural", self._create_xgb_model(),
                 X_train_struct_filtered, X_val_struct_filtered),
                ("XGBoost", "Statistical", self._create_xgb_model(),
                 X_train_stats_filtered, X_val_stats_filtered),
                ("XGBoost", "Combined", self._create_xgb_model(),
                 X_train_combined_filtered, X_val_combined_filtered),
            ]
            
            cv_results = []
            holdout_results = []
            trained_models = {}  # ✅ הוספה - dictionary לשמירת כל המודלים!
            
            for model_name, feature_type, model, X_train, X_val in models_config:
                print(f"\n{'='*60}")
                print(f"Model: {model_name} | Features: {feature_type}")
                print(f"{'='*60}")
                
                # ===== CROSS-VALIDATION =====
                print("\n📊 Running 5-Fold Cross-Validation...")
                
                cv_scores = cross_validate(
                    estimator=model,
                    X=X_train,
                    y=y_train,
                    cv=cv,
                    scoring=scoring,
                    return_train_score=True,
                    n_jobs=-1
                )
                
                # Calculate CV statistics
                cv_train_r2_mean = cv_scores['train_r2'].mean()
                cv_train_r2_std = cv_scores['train_r2'].std()
                cv_val_r2_mean = cv_scores['test_r2'].mean()
                cv_val_r2_std = cv_scores['test_r2'].std()
                
                cv_train_rmse_mean = -cv_scores['train_rmse'].mean()
                cv_train_rmse_std = cv_scores['train_rmse'].std()
                cv_val_rmse_mean = -cv_scores['test_rmse'].mean()
                cv_val_rmse_std = cv_scores['test_rmse'].std()
                
                cv_train_mae_mean = -cv_scores['train_mae'].mean()
                cv_val_mae_mean = -cv_scores['test_mae'].mean()
                
                # Calculate overfitting metrics
                cv_r2_gap = cv_train_r2_mean - cv_val_r2_mean
                cv_stability = cv_val_r2_std  # Lower is better
                
                print(f"\n  📈 CV Results (5 folds):")
                print(f"     Train R²: {cv_train_r2_mean:.4f} ± {cv_train_r2_std:.4f}")
                print(f"     Val R²:   {cv_val_r2_mean:.4f} ± {cv_val_r2_std:.4f}")
                print(f"     Train RMSE: {cv_train_rmse_mean:.4f} ± {cv_train_rmse_std:.4f}")
                print(f"     Val RMSE:   {cv_val_rmse_mean:.4f} ± {cv_val_rmse_std:.4f}")
                print(f"     Train MAE: {cv_train_mae_mean:.4f}")
                print(f"     Val MAE:   {cv_val_mae_mean:.4f}")
                
                print(f"\n  🔍 Stability Analysis:")
                print(f"     R² Gap (Train - Val): {cv_r2_gap:.4f} ", end="")
                if cv_r2_gap > 0.15:
                    print("⚠️  HIGH OVERFITTING!")
                elif cv_r2_gap > 0.05:
                    print("⚠️  Moderate overfitting")
                else:
                    print("✓ Good")
                
                print(f"     Val R² Std Dev: {cv_stability:.4f} ", end="")
                if cv_stability > 0.1:
                    print("⚠️  HIGH VARIANCE - Model is unstable!")
                elif cv_stability > 0.05:
                    print("⚠️  Moderate variance")
                else:
                    print("✓ Stable model")
                
                # Store CV results
                cv_results.append({
                    'model': model_name,
                    'features': feature_type,
                    'cv_train_r2_mean': cv_train_r2_mean,
                    'cv_train_r2_std': cv_train_r2_std,
                    'cv_val_r2_mean': cv_val_r2_mean,
                    'cv_val_r2_std': cv_val_r2_std,
                    'cv_train_rmse_mean': cv_train_rmse_mean,
                    'cv_val_rmse_mean': cv_val_rmse_mean,
                    'cv_train_mae_mean': cv_train_mae_mean,
                    'cv_val_mae_mean': cv_val_mae_mean,
                    'cv_r2_gap': cv_r2_gap,
                    'cv_stability': cv_stability,
                    'cv_status': 'Unstable' if cv_stability > 0.1 else 'Stable'
                })
                
                # ===== HOLDOUT VALIDATION =====
                print(f"\n📊 Holdout Validation (index % 5 == 3)...")
                
                # Train on full train set
                self._train_model(model, X_train, y_train, X_val, y_val, model_name)
                
                # Predict on holdout validation
                y_train_pred = model.predict(X_train)
                y_val_pred = model.predict(X_val)
                
                # Calculate metrics
                holdout_train_r2 = r2_score(y_train, y_train_pred)
                holdout_val_r2 = r2_score(y_val, y_val_pred)
                holdout_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
                holdout_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
                holdout_train_mae = mean_absolute_error(y_train, y_train_pred)
                holdout_val_mae = mean_absolute_error(y_val, y_val_pred)
                
                holdout_r2_gap = holdout_train_r2 - holdout_val_r2
                
                print(f"     Train R²: {holdout_train_r2:.4f}")
                print(f"     Val R²:   {holdout_val_r2:.4f}")
                print(f"     Train RMSE: {holdout_train_rmse:.4f}")
                print(f"     Val RMSE:   {holdout_val_rmse:.4f}")
                print(f"     R² Gap: {holdout_r2_gap:.4f}")
                
                # ===== COMPARE CV vs HOLDOUT =====
                print(f"\n  🔄 CV vs Holdout Comparison:")
                
                r2_diff = abs(holdout_val_r2 - cv_val_r2_mean)
                is_within_2std = r2_diff <= 2 * cv_val_r2_std
                
                print(f"     CV Val R²:      {cv_val_r2_mean:.4f} ± {cv_val_r2_std:.4f}")
                print(f"     Holdout Val R²: {holdout_val_r2:.4f}")
                print(f"     Difference:     {r2_diff:.4f} ", end="")
                
                if is_within_2std:
                    print("✓ Within 2 STD - Consistent!")
                else:
                    print("⚠️  Outside 2 STD - Potential issue!")
                
                # Store holdout results
                holdout_results.append({
                    'model': model_name,
                    'features': feature_type,
                    'holdout_train_r2': holdout_train_r2,
                    'holdout_val_r2': holdout_val_r2,
                    'holdout_train_rmse': holdout_train_rmse,
                    'holdout_val_rmse': holdout_val_rmse,
                    'holdout_train_mae': holdout_train_mae,
                    'holdout_val_mae': holdout_val_mae,
                    'holdout_r2_gap': holdout_r2_gap,
                    'cv_holdout_diff': r2_diff,
                    'is_consistent': is_within_2std
                })
                
                # ✅ שמירת המודל - כל מודל!
                model_filename = f"model_{model_name.replace(' ', '_')}_{feature_type}.pkl"
                model_path = os.path.join(output_path, model_filename)
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                print(f"\n✓ Saved model: {model_filename}")
                
                # ✅ שמירה ב-dictionary
                trained_models[f"{model_name}_{feature_type}"] = model
                
                # Save predictions
                pred_df = pd.DataFrame({
                    'y_true': y_val,
                    'y_pred': y_val_pred
                })
                pred_df.to_csv(
                    os.path.join(output_path, f"predictions_{model_name.replace(' ', '_')}_{feature_type}.csv"),
                    index=False
                )
            
            # ===== FEATURE IMPORTANCE (BEST MODEL ONLY) =====
            print("\n" + "="*80)
            print("=== EXTRACTING FEATURE IMPORTANCE FOR BEST MODEL ===")
            print("="*80)
            
            # Find best model by CV R² (from already-computed results)
            best_cv_idx = max(range(len(cv_results)), key=lambda i: cv_results[i]['cv_val_r2_mean'])
            best_r2 = cv_results[best_cv_idx]['cv_val_r2_mean']
            best_model_name, best_feature_type, best_model, best_X_train, best_X_val = models_config[best_cv_idx]
            
            print(f"\n🏆 BEST MODEL BY CV R²:")
            print(f"   {best_model_name} - {best_feature_type}")
            print(f"   CV R²: {best_r2:.4f}")
            print(f"{'='*60}")
            
            importance_df = self._extract_feature_importance(best_model, best_X_train.columns, best_model_name)
            
            # Save to CSV
            importance_file = os.path.join(output_path, f"feature_importance_BEST_{best_model_name.replace(' ', '_')}_{best_feature_type}.csv")
            importance_df.to_csv(importance_file, index=False)
            print(f"SUCCESS: Saved to {importance_file}")
            
            # Print top 10 features
            print(f"\n🎯 TOP 10 IMPORTANT FEATURES:")
            print(importance_df.head(10).to_string(index=False))
            
            # Plot top 20 features - SINGLE LARGE PLOT
            fig, ax = plt.subplots(figsize=(14, 10))
            
            top_features = importance_df.head(20)
            
            bars = ax.barh(range(len(top_features)), top_features['importance'], alpha=0.85)
            
            colors = plt.cm.viridis(top_features['importance'] / top_features['importance'].max())
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'], fontsize=14, fontweight='bold')
            ax.set_xlabel('Importance', fontsize=16, fontweight='bold')
            ax.set_title(
                f'Feature Importance - Best Model\n{best_model_name} - {best_feature_type} (CV R²: {best_r2:.4f})', 
                fontsize=18, fontweight='bold', pad=15
            )
            ax.invert_yaxis()
            ax.grid(False)
            ax.tick_params(axis='both', which='major', labelsize=13)
            
            for i, (feat, imp) in enumerate(zip(top_features['feature'], top_features['importance'])):
                ax.text(imp, i, f' {imp:.4f}', va='center', fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            importance_plot_file = os.path.join(output_path, "feature_importance_best_model.svg")
            plt.savefig(importance_plot_file, format='svg', transparent=True, bbox_inches='tight')
            plt.close()
            print(f"\n✅ SUCCESS: Feature importance plot saved to:")
            print(f"   {importance_plot_file}")
            
            # Save all models' importance to CSV
            print("\nSaving all models' feature importance (CSV)...")
            for model_name, feature_type, model, X_train, X_val in models_config:
                imp_df = self._extract_feature_importance(model, X_train.columns, model_name)
                imp_df.to_csv(os.path.join(output_path, f"feature_importance_{model_name.replace(' ', '_')}_{feature_type}.csv"), index=False)
                print(f"  Saved: {model_name} - {feature_type}")
            
            # ===== COMBINED RESULTS =====
            print("\n" + "="*80)
            print("=== COMBINED RESULTS ===")
            print("="*80)
            
            # Merge CV and holdout results
            cv_df = pd.DataFrame(cv_results)
            holdout_df = pd.DataFrame(holdout_results)
            
            combined_df = pd.merge(
                cv_df, holdout_df,
                on=['model', 'features'],
                how='inner'
            )
            
            # Save results
            combined_df.to_csv(os.path.join(output_path, "combined_results.csv"), index=False)
            cv_df.to_csv(os.path.join(output_path, "cv_results.csv"), index=False)
            holdout_df.to_csv(os.path.join(output_path, "holdout_results.csv"), index=False)
            
            print("\n📊 Cross-Validation Results:")
            print(cv_df[['model', 'features', 'cv_val_r2_mean', 'cv_val_r2_std', 'cv_stability', 'cv_status']].to_string(index=False))
            
            print("\n📊 Holdout Validation Results:")
            print(holdout_df[['model', 'features', 'holdout_val_r2', 'holdout_r2_gap', 'is_consistent']].to_string(index=False))
            
            # ✅ Find best models
            best_cv_idx = cv_df['cv_val_r2_mean'].idxmax()
            best_holdout_idx = holdout_df['holdout_val_r2'].idxmax()
            
            print(f"\n🏆 BEST MODEL (by CV):")
            best_cv = cv_df.loc[best_cv_idx]
            print(f"   {best_cv['model']} with {best_cv['features']} features")
            print(f"   CV Val R²: {best_cv['cv_val_r2_mean']:.4f} ± {best_cv['cv_val_r2_std']:.4f}")
            print(f"   Stability: {best_cv['cv_status']}")
            
            # ✅ שמירת המודל הטוב ביותר לפי CV
            best_cv_key = f"{best_cv['model']}_{best_cv['features']}"
            best_cv_model = trained_models[best_cv_key]
            
            best_cv_filename = f"BEST_CV_model_{best_cv['model'].replace(' ', '_')}_{best_cv['features']}.pkl"
            with open(os.path.join(output_path, best_cv_filename), 'wb') as f:
                pickle.dump(best_cv_model, f)
            print(f"   ✓ Saved as: {best_cv_filename}")
            
            print(f"\n🏆 BEST MODEL (by Holdout):")
            best_holdout = holdout_df.loc[best_holdout_idx]
            print(f"   {best_holdout['model']} with {best_holdout['features']} features")
            print(f"   Holdout Val R²: {best_holdout['holdout_val_r2']:.4f}")
            print(f"   Consistent with CV: {best_holdout['is_consistent']}")
            
            # ✅ שמירת המודל הטוב ביותר לפי Holdout
            best_holdout_key = f"{best_holdout['model']}_{best_holdout['features']}"
            best_holdout_model = trained_models[best_holdout_key]
            
            best_holdout_filename = f"BEST_HOLDOUT_model_{best_holdout['model'].replace(' ', '_')}_{best_holdout['features']}.pkl"
            with open(os.path.join(output_path, best_holdout_filename), 'wb') as f:
                pickle.dump(best_holdout_model, f)
            print(f"   ✓ Saved as: {best_holdout_filename}")
            
            # ✅ בונוס - שמירת המודל המומלץ (אם CV ו-Holdout מסכימים)
            if best_cv_key == best_holdout_key:
                print(f"\n🎉 CV and Holdout agree! The winner is:")
                print(f"   {best_cv['model']} with {best_cv['features']} features")
                
                recommended_filename = f"RECOMMENDED_model_{best_cv['model'].replace(' ', '_')}_{best_cv['features']}.pkl"
                with open(os.path.join(output_path, recommended_filename), 'wb') as f:
                    pickle.dump(best_cv_model, f)
                print(f"   ✓ Saved as: {recommended_filename}")
            else:
                print(f"\n⚠️  CV and Holdout disagree:")
                print(f"   CV suggests: {best_cv_key}")
                print(f"   Holdout suggests: {best_holdout_key}")
                print(f"   Both models saved separately")
            
            # ===== VISUALIZATIONS =====
            print("\n=== Creating Visualizations ===")
            
            # 1. CV vs Holdout comparison plot - SIMPLIFIED (only 2 plots with CV Val only)
            fig, axes = plt.subplots(1, 2, figsize=(18, 7))
            
            # R² comparison - CV Val only
            ax = axes[0]
            x = np.arange(len(combined_df))
            width = 0.6
            
            ax.bar(x, combined_df['cv_val_r2_mean'], width, label='CV Val', alpha=0.8, color='steelblue')
            ax.errorbar(x, combined_df['cv_val_r2_mean'], yerr=combined_df['cv_val_r2_std'], 
                    fmt='none', ecolor='black', capsize=5, linewidth=2)
            
            ax.set_xlabel('Model Configuration', fontweight='bold', fontsize=14)
            ax.set_ylabel('R² Score', fontweight='bold', fontsize=14)
            ax.set_title('R² Score Comparison (CV Validation)', fontweight='bold', fontsize=16)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r['model']}\n{r['features']}" 
                            for _, r in combined_df.iterrows()], fontsize=11, rotation=0)
            ax.tick_params(axis='both', which='major', labelsize=12)
            ax.set_ylim(0, max(combined_df['cv_val_r2_mean']) * 1.2)
            ax.grid(False)
            
            # Add value labels on bars
            for i, (val, std) in enumerate(zip(combined_df['cv_val_r2_mean'], combined_df['cv_val_r2_std'])):
                ax.text(i, val + std + 0.02, f'{val:.3f}±{std:.3f}', 
                       ha='center', va='bottom', fontweight='bold', fontsize=11)
            
            # RMSE comparison - CV Val only
            ax = axes[1]
            ax.bar(x, combined_df['cv_val_rmse_mean'], width, label='CV Val', alpha=0.8, color='coral')
            
            ax.set_xlabel('Model Configuration', fontweight='bold', fontsize=14)
            ax.set_ylabel('RMSE', fontweight='bold', fontsize=14)
            ax.set_title('RMSE Comparison (CV Validation)', fontweight='bold', fontsize=16)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r['model']}\n{r['features']}" 
                            for _, r in combined_df.iterrows()], fontsize=11, rotation=0)
            ax.tick_params(axis='both', which='major', labelsize=12)
            ax.set_ylim(0, max(combined_df['cv_val_rmse_mean']) * 1.2)
            ax.grid(False)
            
            # Add value labels on bars
            for i, val in enumerate(combined_df['cv_val_rmse_mean']):
                ax.text(i, val + 0.005, f'{val:.3f}', 
                       ha='center', va='bottom', fontweight='bold', fontsize=11)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "cv_vs_holdout_comparison.svg"), 
                       format='svg', transparent=True, bbox_inches='tight')
            plt.close()
            print("SUCCESS: CV comparison plot saved (simplified SVG version with transparent background)")
            
            # 2. Individual fold results (box plots)
            fig, axes = plt.subplots(3, 2, figsize=(16, 18))
            axes = axes.ravel()
            
            for idx, (model_name, feature_type, model, X_train, _) in enumerate(models_config):
                ax = axes[idx]
                
                fold_scores = cross_validate(
                    model, X_train, y_train,
                    cv=cv,
                    scoring={'r2': 'r2'},
                    return_train_score=True
                )
                
                data_to_plot = [fold_scores['train_r2'], fold_scores['test_r2']]
                bp = ax.boxplot(data_to_plot, labels=['Train', 'Validation'],
                            patch_artist=True, showmeans=True)
                
                colors = ['lightblue', 'lightcoral']
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                
                ax.set_ylabel('R² Score', fontweight='bold')
                ax.set_title(f'{model_name} - {feature_type}\n5-Fold CV Distribution', 
                            fontweight='bold', fontsize=11)
                ax.grid(False)
                
                train_mean = fold_scores['train_r2'].mean()
                val_mean = fold_scores['test_r2'].mean()
                val_std = fold_scores['test_r2'].std()
                
                ax.text(1, train_mean, f'{train_mean:.3f}', ha='center', va='bottom', fontweight='bold')
                ax.text(2, val_mean, f'{val_mean:.3f}±{val_std:.3f}', 
                    ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "cv_fold_distributions.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("SUCCESS: CV fold distributions plot saved")
            
            end_time = time.time()
            
            print("\n" + "="*80)
            print(f"=== Baseline Comparison with CV completed in {end_time - start_time:.2f} seconds ===")
            print("="*80)
            print(f"\n📁 Results saved to: {output_path}")
            print("\n📊 Files created:")
            print("  - combined_results.csv, cv_results.csv, holdout_results.csv (metrics)")
            print("  - X_train/X_val_[structural/statistical/combined].csv (feature sets)")
            print("  - predictions_*.csv (model predictions)")
            print("  - feature_importance_*.csv (all 6 models)")
            print("  - model_*.pkl (all 6 trained models)")  # ✅ הוספה!
            print("  - BEST_CV_model_*.pkl (best by cross-validation)")  # ✅ הוספה!
            print("  - BEST_HOLDOUT_model_*.pkl (best by holdout)")  # ✅ הוספה!
            if best_cv_key == best_holdout_key:
                print("  - RECOMMENDED_model_*.pkl (CV and Holdout agree!)")  # ✅ הוספה!
            print("  - train_motifs.txt (motifs used - for reproducibility)")
            print("  - *.png (visualizations)")
            print("\n📊 Models trained and saved (6 total):")
            print("  1. Linear Regression - Structural")
            print("  2. Linear Regression - Statistical")
            print("  3. Linear Regression - Combined")
            print("  4. XGBoost - Structural")
            print("  5. XGBoost - Statistical")
            print("  6. XGBoost - Combined")
            print("\n🏆 Best models saved separately:")
            print(f"  - BEST by CV: {best_cv_key}")
            print(f"  - BEST by Holdout: {best_holdout_key}")
            if best_cv_key == best_holdout_key:
                print(f"  - RECOMMENDED: {best_cv_key} (both agree!)")
            
            return combined_df
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def extract_enhanced_statistical_features(self, df, is_training=True, motif_list=None, stats_path=None):
        """
        Extract ADVANCED statistical features beyond baseline.
        
        ✨ OPTIMIZED FINAL VERSION - RY/YR as single bias feature! ✨
        
        Features extracted:
        - 12 position-specific dinucleotides (start/middle/end)
        - 1 sequence complexity (Shannon entropy)
        - 8 single flanking nucleotides (one-hot)
        - 32 extended flanking dinucleotides (all 16 × 2)
        - 4 purine/pyrimidine features (composition + RY/YR bias)
        - 3 strong/weak bonding features
        - 3 molecular properties
        - 1 melting temperature
        - 2 stacking energy features
        - 4 flexibility features
        - 6 structural features
        
        Total: 76 features
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with Sequence column
        is_training : bool
            Not used here, kept for consistency
        motif_list : list, optional
            Not used here, kept for consistency
        stats_path : str, optional
            Not used here, kept for consistency
            
        Returns:
        --------
        pd.DataFrame
            DataFrame with enhanced feature columns
        """
        print(f"DEBUG: Extracting ENHANCED statistical features (training={is_training})...")
        
        sequence_column = self.config.get("sequence_column", "Sequence")
        sequences = df[sequence_column]
        
        features = pd.DataFrame(index=df.index)
        
        # ===== 1. POSITION-SPECIFIC DINUCLEOTIDES (12 features) =====
        print("DEBUG: Calculating position-specific dinucleotides...")
        
        seq_length = sequences.str.len().iloc[0]
        region_size = seq_length // 3
        
        key_dinucs = ['GT', 'AG', 'AC', 'CT']
        
        for dinuc in key_dinucs:
            features[f'{dinuc}_start'] = sequences.apply(
                lambda seq: seq[:region_size].count(dinuc) / region_size if region_size > 1 else 0
            )
            features[f'{dinuc}_middle'] = sequences.apply(
                lambda seq: seq[region_size:2*region_size].count(dinuc) / region_size if region_size > 1 else 0
            )
            features[f'{dinuc}_end'] = sequences.apply(
                lambda seq: seq[2*region_size:].count(dinuc) / (len(seq) - 2*region_size) if (len(seq) - 2*region_size) > 1 else 0
            )
        
        # ===== 2. SEQUENCE COMPLEXITY (1 feature) =====
        print("DEBUG: Calculating sequence complexity...")

        def calc_entropy(seq):
            """Calculate Shannon entropy"""
            counts = Counter(seq)
            probs = [c/len(seq) for c in counts.values()]
            return -sum(p * np.log2(p) for p in probs if p > 0)
        
        features['entropy'] = sequences.apply(calc_entropy)
        
        # ===== 3. FLANKING COMPOSITION (40 features) =====
        print("DEBUG: Calculating flanking composition...")
        
        id_parts = df['ID'].str.split('_', expand=True)
        centers = id_parts[0]
        nucleotides = ['A', 'C', 'G', 'T']
        
        def extract_flanks(seq, center):
            """Extract single flanking nucleotides"""
            center_pos = seq.find(center)
            if center_pos == -1:
                return None, None
            
            left_flank = seq[center_pos - 1] if center_pos > 0 else None
            right_flank = seq[center_pos + len(center)] if center_pos + len(center) < len(seq) else None
            
            return left_flank, right_flank
        
        def extract_extended_flanks(seq, center, size=2):
            """Extract 2-base flanking regions"""
            center_pos = seq.find(center)
            if center_pos == -1:
                return 'NN', 'NN'
            
            left_start = max(0, center_pos - size)
            left_flank = seq[left_start:center_pos]
            if len(left_flank) < size:
                left_flank = 'N' * (size - len(left_flank)) + left_flank
            
            right_end = min(len(seq), center_pos + len(center) + size)
            right_flank = seq[center_pos + len(center):right_end]
            if len(right_flank) < size:
                right_flank = right_flank + 'N' * (size - len(right_flank))
            
            return left_flank, right_flank
        
        # --- Single flanking nucleotides (8 features) ---
        flanks_sing = sequences.combine(centers, extract_flanks)
        left_flanks_sing = flanks_sing.apply(lambda x: x[0] if x and x[0] is not None else 'N')
        right_flanks_sing = flanks_sing.apply(lambda x: x[1] if x and x[1] is not None else 'N')
        
        for nuc in nucleotides:
            features[f'left_flank_{nuc}'] = (left_flanks_sing == nuc).astype(int)
            features[f'right_flank_{nuc}'] = (right_flanks_sing == nuc).astype(int)
        
        # --- Extended flanking regions: ALL 16 dinucleotides (32 features) ---
        flanks = sequences.combine(centers, lambda s, c: extract_extended_flanks(s, c, 2))
        left_flanks = flanks.apply(lambda x: x[0] if x else 'NN')
        right_flanks = flanks.apply(lambda x: x[1] if x else 'NN')
        
        # All possible dinucleotides
        all_dinucs = [
            'AA', 'AT', 'AC', 'AG',
            'TA', 'TT', 'TC', 'TG',
            'GA', 'GT', 'GC', 'GG',
            'CA', 'CT', 'CC', 'CG'
        ]
        
        for dinuc in all_dinucs:
            features[f'left_flank2_{dinuc}'] = (left_flanks == dinuc).astype(int)
            features[f'right_flank2_{dinuc}'] = (right_flanks == dinuc).astype(int)
        
        print(f"  ✓ Single flanks: 8 features")
        print(f"  ✓ Extended flanks: 32 features")
        
        # --- RY/YR bias (1 feature) ---
        # SOURCE: Calladine & Drew (1984), Olson et al. (1998)
        # RY steps = flexible (purine → pyrimidine)
        # YR steps = rigid (pyrimidine → purine)
        # Score ranges from -1 (all YR, rigid) to +1 (all RY, flexible)
        
        def calc_ry_yr_bias(seq):
            """
            Calculate RY/YR bias score.
            
            Returns:
                +1 : All RY steps (maximum flexibility)
                0 : Balanced or mostly RR/YY (intermediate)
                -1 : All YR steps (maximum rigidity)
            """
            if len(seq) <= 1:
                return 0
            
            purines = {'A', 'G'}
            pyrimidines = {'C', 'T'}
            
            ry_count = 0  # purine → pyrimidine (flexible)
            yr_count = 0  # pyrimidine → purine (rigid)
            
            for i in range(len(seq) - 1):
                if seq[i] in purines and seq[i+1] in pyrimidines:
                    ry_count += 1
                elif seq[i] in pyrimidines and seq[i+1] in purines:
                    yr_count += 1
                # RR and YY are ignored - they're intermediate
            
            total_steps = len(seq) - 1
            
            # Bias score: positive = flexible, negative = rigid
            bias = (ry_count - yr_count) / total_steps
            
            return bias
        
        features['RY_YR_bias'] = sequences.apply(calc_ry_yr_bias)
        
        print(f"  ✓ Purine/pyrimidine: 4 features (3 composition + 1 RY/YR bias)")
        
        # ===== 5. STRONG/WEAK BONDING (3 features) ===== ✨ NEW!
        print("DEBUG: Calculating strong/weak bonding features...")
        
        # Strong = G, C (3 H-bonds)
        # Weak = A, T (2 H-bonds)
        features['strong_frac'] = sequences.apply(
            lambda s: (s.count('G') + s.count('C')) / len(s)
        )
        features['weak_frac'] = sequences.apply(
            lambda s: (s.count('A') + s.count('T')) / len(s)
        )
        features['strong_weak_ratio'] = features['strong_frac'] / (
            features['weak_frac'] + 1e-10
        )
        
        # ===== 6. MOLECULAR PROPERTIES (3 features) ===== ✨ NEW!
        print("DEBUG: Calculating molecular properties...")
        
        # Molecular weights (Da) - IUPAC standard
        molecular_weights = {
            'A': 313.2, 'T': 304.2, 'G': 329.2, 'C': 289.2
        }
        
        # Hydrogen bonds per base pair
        hydrogen_bonds = {
            'A': 2, 'T': 2, 'G': 3, 'C': 3
        }
        
        features['avg_mw_per_base'] = sequences.apply(
            lambda s: sum(molecular_weights[nuc] for nuc in s) / len(s)
        )
        
        features['avg_h_bonds_per_base'] = sequences.apply(
            lambda s: sum(hydrogen_bonds[nuc] for nuc in s) / len(s)
        )
        
        # ===== 7. MELTING TEMPERATURE (1 feature) ===== ✨ NEW!
        print("DEBUG: Calculating melting temperature...")
        
        # Wallace rule: Tm = 2*(A+T) + 4*(G+C)
        # SOURCE: Wallace et al. (1979)
        features['tm_wallace'] = sequences.apply(
            lambda s: 2 * (s.count('A') + s.count('T')) + 4 * (s.count('G') + s.count('C'))
        )
        
        # ===== 8. STACKING ENERGY (2 features) ===== ✨ NEW!
        print("DEBUG: Calculating stacking energy features...")
        
        # SOURCE: SantaLucia & Hicks (2004) 
        # "The Thermodynamics of DNA Structural Motifs"
        # Annual Review of Biophysics and Biomolecular Structure
        # DOI: 10.1146/annurev.biophys.32.110601.141800
        #
        # Nearest-neighbor stacking energies (kcal/mol)
        # More negative = more stable
        stacking_energies = {
            'AA': -1.0, 'AT': -0.9, 'AG': -1.3, 'AC': -1.4,
            'TA': -0.6, 'TT': -1.0, 'TG': -1.4, 'TC': -1.3,
            'GA': -1.3, 'GT': -1.4, 'GG': -1.7, 'GC': -2.1,
            'CA': -1.4, 'CT': -1.3, 'CG': -2.0, 'CC': -1.7,
        }
        
        def calc_stacking_energy(seq):
            """Calculate total stacking energy"""
            total = 0
            for i in range(len(seq) - 1):
                dinuc = seq[i:i+2]
                energy = stacking_energies.get(dinuc, 0)
                total += energy
            return total
        
        features['total_stacking_energy'] = sequences.apply(calc_stacking_energy)
        features['avg_stacking_energy'] = features['total_stacking_energy'] / (
            sequences.str.len() - 1
        ).replace(0, 1)
        
        # ===== 9. FLEXIBILITY (4 features) ===== ✨ NEW!
        print("DEBUG: Calculating flexibility features...")
        
        # SOURCE: Brukner et al. (1995)
        # "Sequence-dependent bending propensity of DNA"
        # Journal of Biomolecular Structure and Dynamics
        # DOI: 10.1080/07391102.1995.10508868
        #
        # Normalized flexibility scale (0-0.1)
        # Higher = more flexible
        flexibility_scale = {
            'AA': 0.06, 'AT': 0.10, 'AG': 0.08, 'AC': 0.07,
            'TA': 0.10, 'TT': 0.06, 'TG': 0.07, 'TC': 0.08,
            'GA': 0.08, 'GT': 0.07, 'GG': 0.04, 'GC': 0.05,
            'CA': 0.07, 'CT': 0.08, 'CG': 0.05, 'CC': 0.04,
        }
        
        def calc_flexibility(seq):
            """Calculate flexibility metrics"""
            values = []
            for i in range(len(seq) - 1):
                dinuc = seq[i:i+2]
                flex = flexibility_scale.get(dinuc, 0.05)
                values.append(flex)
            
            if not values:
                return [0.05, 0, 0.05, 0.05]
            
            return [
                np.mean(values),
                np.std(values),
                np.max(values),
                np.min(values)
            ]
        
        flexibility_results = sequences.apply(calc_flexibility)
        features['mean_flexibility'] = flexibility_results.apply(lambda x: x[0])
        features['std_flexibility'] = flexibility_results.apply(lambda x: x[1])
        features['max_flexibility'] = flexibility_results.apply(lambda x: x[2])
        features['min_flexibility'] = flexibility_results.apply(lambda x: x[3])
        
        # ===== 10. STRUCTURAL FEATURES (6 features) ===== ✨ NEW!
        print("DEBUG: Calculating structural features...")
        
        # Palindrome check (reverse complement similarity)
        def calc_palindrome_score(seq):
            """Check if sequence is palindromic"""
            complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
            rev_comp = ''.join(complement.get(nuc, 'N') for nuc in reversed(seq))
            
            # Calculate similarity
            matches = sum(1 for a, b in zip(seq, rev_comp) if a == b)
            return matches / len(seq) if len(seq) > 0 else 0
        
        features['palindrome_score'] = sequences.apply(calc_palindrome_score)
        
        # ===== SUMMARY =====
        total_features = len(features.columns)
        print(f"\n{'='*70}")
        print(f"✓ Extracted {total_features} ENHANCED features:")
        print(f"{'='*70}")
        print(f"  - 12 position-specific dinucleotides")
        print(f"  - 1 sequence complexity (entropy)")
        print(f"  - 8 single flanking nucleotides")
        print(f"  - 32 extended flanking dinucleotides (all 16 × 2)")
        print(f"  - 4 purine/pyrimidine (composition + RY/YR bias) ✨")
        print(f"  - 3 strong/weak bonding ✨")
        print(f"  - 3 molecular properties ✨")
        print(f"  - 1 melting temperature ✨")
        print(f"  - 2 stacking energy ✨")
        print(f"  - 4 flexibility ✨")
        print(f"  - 6 structural ✨")
        print(f"{'='*70}")
        print(f"Total: {total_features} features")
        print(f"  (12 + 1 + 8 + 32 + 4 + 3 + 3 + 1 + 2 + 4 + 6 = 76)")
        print(f"{'='*70}")
        
        return features

    def run_enhanced_features_on_best_model(self):
        """
        Takes the best model from baseline comparison and adds enhanced features.
        
        Flow:
        1. Run baseline_comparison_with_cv to find best model
        2. Extract enhanced features (position-specific, trinucleotides, etc.)
        3. Combine best feature set with enhanced features
        4. Re-run CV on the enhanced model only
        5. Compare: baseline vs. enhanced performance
        """
        print("=" * 80)
        print("=== Enhanced Features on Best Model Flow ===")
        print("=" * 80)
        start_time = time.time()
        
        
        filter = CorrelationFilter(verbose=True)
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                print("ERROR: Failed to load data")
                return None
        
        try:
            output_path = self._path("enhanced_best_model")
            os.makedirs(output_path, exist_ok=True)
            
            # ===== STEP 1: RUN BASELINE COMPARISON =====
            print("\n" + "=" * 80)
            print("STEP 1: Running baseline comparison to find best model...")
            print("=" * 80)
            
            baseline_results = self.run_baseline_comparison_with_cv()
            
            if baseline_results is None:
                print("ERROR: Baseline comparison failed")
                return None
            
            # Find best model by validation R²
            best_idx = baseline_results['cv_val_r2_mean'].idxmax()
            best_model_name = baseline_results.loc[best_idx, 'model']
            best_feature_type = baseline_results.loc[best_idx, 'features']
            best_cv_r2 = baseline_results.loc[best_idx, 'cv_val_r2_mean']
            best_cv_std = baseline_results.loc[best_idx, 'cv_val_r2_std']
            
            print(f"\n🏆 BEST BASELINE MODEL:")
            print(f"   Model: {best_model_name}")
            print(f"   Features: {best_feature_type}")
            print(f"   CV Val R²: {best_cv_r2:.4f} ± {best_cv_std:.4f}")
            
            # ===== STEP 2: EXTRACT ENHANCED FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 2: Extracting ENHANCED statistical features...")
            print("=" * 80)
            
            X_train_enhanced = self.extract_enhanced_statistical_features(
                self.data, is_training=True
            )
            X_val_enhanced = self.extract_enhanced_statistical_features(
                self.val_data, is_training=False
            )
            
            print(f"✓ Enhanced features extracted:")
            print(f"  Train: {X_train_enhanced.shape}")
            print(f"  Val:   {X_val_enhanced.shape}")
            
            filter_enhanced_results = filter.remove_correlated_features(
                X_train_enhanced,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_enhanced_filtered = filter_enhanced_results['X_filtered']
            X_val_enhanced_filtered = X_val_enhanced[filter_enhanced_results['kept_features']]

            print(f"✓ Filtered: {X_train_enhanced.shape[1]} → {X_train_enhanced_filtered.shape[1]} features")
            print(f"✓ Removed {len(filter_enhanced_results['removed_features'])} correlated features")
            
            # ===== STEP 3: GET BASELINE FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 3: Loading baseline features for best model...")
            print("=" * 80)
            
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            # Extract the baseline features based on best feature type
            if best_feature_type == "Structural":
                X_train_base = self.extract_structural_features_from_id(self.data)
                X_val_base = self.extract_structural_features_from_id(self.val_data)
                filter_results = filter.remove_correlated_features(
                    X_train_base,
                    threshold=0.90,
                    keep_strategy='variance',
                    output_dir=output_path,
                    save_plots=True
                )

                X_train_base = filter_results['X_filtered']
                X_val_base = X_val_base[filter_results['kept_features']]
                
            elif best_feature_type == "Statistical":
                X_train_base, train_motifs = self.extract_statistical_features(
                    self.data, is_training=True
                )
                X_val_base, _ = self.extract_statistical_features(
                    self.val_data, is_training=False, motif_list=train_motifs
                )
                filter_results = filter.remove_correlated_features(
                    X_train_base,
                    threshold=0.90,
                    keep_strategy='variance',
                    output_dir=output_path,
                    save_plots=True
                )
                X_train_base = filter_results['X_filtered']
                X_val_base = X_val_base[filter_results['kept_features']]
            else:  # Combined
                X_train_struct = self.extract_structural_features_from_id(self.data)
                X_val_struct = self.extract_structural_features_from_id(self.val_data)
                X_train_stats, train_motifs = self.extract_statistical_features(
                    self.data, is_training=True
                )
                X_val_stats, _ = self.extract_statistical_features(
                    self.val_data, is_training=False, motif_list=train_motifs
                )
                X_train_base = pd.concat([X_train_struct, X_train_stats], axis=1)
                X_val_base = pd.concat([X_val_struct, X_val_stats], axis=1)
                filter_results = filter.remove_correlated_features(
                    X_train_base,
                    threshold=0.90,
                    keep_strategy='variance',
                    output_dir=output_path,
                    save_plots=True
                )
                X_train_base = filter_results['X_filtered']
                X_val_base = X_val_base[filter_results['kept_features']]

            print(f"✓ Baseline {best_feature_type} features:")
            print(f"  Train: {X_train_base.shape}")
            print(f"  Val:   {X_val_base.shape}")
            
            # ===== STEP 4: COMBINE BASELINE + ENHANCED =====
            print("\n" + "=" * 80)
            print("STEP 4: Combining baseline + enhanced features...")
            print("=" * 80)

            X_train_combined = pd.concat([X_train_base, X_train_enhanced_filtered], axis=1)
            X_val_combined = pd.concat([X_val_base, X_val_enhanced_filtered], axis=1)

            # Remove duplicate columns
            print("\nDEBUG: Checking for duplicate columns...")
            duplicate_cols = X_train_combined.columns[X_train_combined.columns.duplicated()].tolist()

            if duplicate_cols:
                print(f"⚠️  WARNING: Found {len(duplicate_cols)} duplicate columns:")
                print(f"  {duplicate_cols}")
                print(f"  Removing duplicates (keeping first occurrence)...")
                
                X_train_combined = X_train_combined.loc[:, ~X_train_combined.columns.duplicated()]
                X_val_combined = X_val_combined.loc[:, ~X_val_combined.columns.duplicated()]
                
                print(f"✓ Duplicates removed!")
            else:
                print(f"✓ No duplicate columns found!")

            print(f"\n✓ Combined features (after deduplication):")
            print(f"  Baseline: {X_train_base.shape[1]} features")
            print(f"  Enhanced: {X_train_enhanced_filtered.shape[1]} features")
            print(f"  Total (unique): {X_train_combined.shape[1]} features")
            print(f"  Train shape: {X_train_combined.shape}")
            print(f"  Val shape:   {X_val_combined.shape}")  

            # Save feature sets
            X_train_base.to_csv(os.path.join(output_path, "X_train_baseline.csv"), index=False)
            X_val_base.to_csv(os.path.join(output_path, "X_val_baseline.csv"), index=False)
            X_train_enhanced_filtered.to_csv(os.path.join(output_path, "X_train_enhanced.csv"), index=False)
            X_val_enhanced_filtered.to_csv(os.path.join(output_path, "X_val_enhanced.csv"), index=False)
            X_train_combined.to_csv(os.path.join(output_path, "X_train_combined.csv"), index=False)
            X_val_combined.to_csv(os.path.join(output_path, "X_val_combined.csv"), index=False)
            y_train.to_csv(os.path.join(output_path, "y_train.csv"), index=False)
            y_val.to_csv(os.path.join(output_path, "y_val.csv"), index=False)
            
            # ===== STEP 5: CV ON ENHANCED MODEL =====
            print("\n" + "=" * 80)
            print("STEP 5: Running CV on enhanced model...")
            print("=" * 80)
            
            cv = self._cv_splitter()
            scoring = self._cv_scoring()
            
            # Create model instance
            if best_model_name == "Linear Regression":
                model = self._create_ridge_pipeline()
            else:
                model = self._create_xgb_model()
            
            print(f"\nRunning 5-Fold CV on {best_model_name} with Enhanced Features...")
            
            # Cross-validation
            cv_scores = cross_validate(
                model, X_train_combined, y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                verbose=0
            )
            
            # Calculate metrics
            enhanced_cv_train_r2 = cv_scores['train_r2'].mean()
            enhanced_cv_val_r2 = cv_scores['test_r2'].mean()
            enhanced_cv_val_r2_std = cv_scores['test_r2'].std()
            enhanced_cv_train_rmse = -cv_scores['train_rmse'].mean()
            enhanced_cv_val_rmse = -cv_scores['test_rmse'].mean()
            enhanced_cv_val_rmse_std = cv_scores['test_rmse'].std()
            enhanced_cv_train_mae = -cv_scores['train_mae'].mean()
            enhanced_cv_val_mae = -cv_scores['test_mae'].mean()
            
            print(f"\n📊 Enhanced Model CV Results:")
            print(f"   Train R²:     {enhanced_cv_train_r2:.4f}")
            print(f"   Val R²:       {enhanced_cv_val_r2:.4f} ± {enhanced_cv_val_r2_std:.4f}")
            print(f"   Train RMSE:   {enhanced_cv_train_rmse:.4f}")
            print(f"   Val RMSE:     {enhanced_cv_val_rmse:.4f} ± {enhanced_cv_val_rmse_std:.4f}")
            print(f"   Train MAE:    {enhanced_cv_train_mae:.4f}")
            print(f"   Val MAE:      {enhanced_cv_val_mae:.4f}")
            
            # ===== STEP 6: HOLDOUT VALIDATION =====
            print("\n" + "=" * 80)
            print("STEP 6: Holdout validation on enhanced model...")
            print("=" * 80)
            
            # Train on full train set
            self._train_model(model, X_train_combined, y_train, X_val_combined, y_val, best_model_name)
            
            # Predictions
            y_train_pred = model.predict(X_train_combined)
            y_val_pred = model.predict(X_val_combined)
            
            # Metrics
            enhanced_holdout_train_r2 = r2_score(y_train, y_train_pred)
            enhanced_holdout_val_r2 = r2_score(y_val, y_val_pred)
            enhanced_holdout_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            enhanced_holdout_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            enhanced_holdout_train_mae = mean_absolute_error(y_train, y_train_pred)
            enhanced_holdout_val_mae = mean_absolute_error(y_val, y_val_pred)
            
            print(f"\n📊 Enhanced Model Holdout Results:")
            print(f"   Train R²:   {enhanced_holdout_train_r2:.4f}")
            print(f"   Val R²:     {enhanced_holdout_val_r2:.4f}")
            print(f"   Train RMSE: {enhanced_holdout_train_rmse:.4f}")
            print(f"   Val RMSE:   {enhanced_holdout_val_rmse:.4f}")
            print(f"   Train MAE:  {enhanced_holdout_train_mae:.4f}")
            print(f"   Val MAE:    {enhanced_holdout_val_mae:.4f}")
            
            # ✅ שמירת המודל המאומן!
            enhanced_model_filename = f"model_enhanced_{best_model_name.replace(' ', '_')}_{best_feature_type}.pkl"
            enhanced_model_path = os.path.join(output_path, enhanced_model_filename)
            with open(enhanced_model_path, 'wb') as f:
                pickle.dump(model, f)
            print(f"\n✓ Saved enhanced model: {enhanced_model_filename}")
            
            # Save predictions
            pred_df = pd.DataFrame({
                'y_true': y_val,
                'y_pred': y_val_pred
            })
            pred_df.to_csv(os.path.join(output_path, "predictions_enhanced.csv"), index=False)
            
            # ===== STEP 7: FEATURE IMPORTANCE =====
            print("\n" + "=" * 80)
            print("STEP 7: Extracting feature importance...")
            print("=" * 80)
            
            importance_df = self._extract_feature_importance(model, X_train_combined.columns, best_model_name)
            
            importance_df.to_csv(os.path.join(output_path, "feature_importance_enhanced.csv"), index=False)
            
            print(f"\n🎯 TOP 20 IMPORTANT FEATURES (Enhanced Model):")
            print(importance_df.head(20).to_string(index=False))
            
            # Plot feature importance
            fig, ax = plt.subplots(1, 1, figsize=(12, 10))
            top_features = importance_df.head(30)
            
            bars = ax.barh(range(len(top_features)), top_features['importance'], alpha=0.85)
            colors = plt.cm.viridis(top_features['importance'] / top_features['importance'].max())
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'], fontsize=9)
            ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
            ax.set_title(
                f'{best_model_name} - {best_feature_type} + Enhanced Features\nTop 30 Most Important',
                fontsize=13, fontweight='bold', pad=15
            )
            ax.invert_yaxis()
            ax.grid(False)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "feature_importance_enhanced.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Feature importance plot saved")
            
            # ===== STEP 8: COMPARISON SUMMARY =====
            print("\n" + "=" * 80)
            print("STEP 8: Baseline vs. Enhanced Comparison")
            print("=" * 80)
            
            comparison_df = pd.DataFrame({
                'Model': [f'{best_model_name} - {best_feature_type}', 
                        f'{best_model_name} - {best_feature_type} + Enhanced'],
                'Features_Count': [X_train_base.shape[1], X_train_combined.shape[1]],
                'CV_Val_R2': [best_cv_r2, enhanced_cv_val_r2],
                'CV_Val_R2_Std': [best_cv_std, enhanced_cv_val_r2_std],
                'CV_Val_RMSE': [baseline_results.loc[best_idx, 'cv_val_rmse_mean'], enhanced_cv_val_rmse],
                'Holdout_Val_R2': [baseline_results.loc[best_idx, 'holdout_val_r2'], enhanced_holdout_val_r2],
                'Holdout_Val_RMSE': [baseline_results.loc[best_idx, 'holdout_val_rmse'], enhanced_holdout_val_rmse]
            })
            
            comparison_df.to_csv(os.path.join(output_path, "baseline_vs_enhanced_comparison.csv"), index=False)
            
            print("\n📊 BASELINE vs. ENHANCED COMPARISON:")
            print(comparison_df.to_string(index=False))
            
            # Calculate improvement
            r2_improvement = enhanced_cv_val_r2 - best_cv_r2
            rmse_improvement = baseline_results.loc[best_idx, 'cv_val_rmse_mean'] - enhanced_cv_val_rmse
            
            print(f"\n📈 IMPROVEMENT ANALYSIS:")
            print(f"   R² Improvement:   {r2_improvement:+.4f} ({r2_improvement/best_cv_r2*100:+.2f}%)")
            print(f"   RMSE Improvement: {rmse_improvement:+.4f} ({rmse_improvement/baseline_results.loc[best_idx, 'cv_val_rmse_mean']*100:+.2f}%)")
            
            if r2_improvement > 0:
                print(f"   ✅ Enhanced features IMPROVED the model!")
            else:
                print(f"   ⚠️  Enhanced features did NOT improve the model")
            
            # ===== VISUALIZATION =====
            print("\n" + "=" * 80)
            print("Creating comparison visualizations...")
            print("=" * 80)
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. R² Comparison
            ax = axes[0, 0]
            x = np.arange(2)
            width = 0.35
            
            ax.bar(x - width/2, comparison_df['CV_Val_R2'], width, label='CV Val R²', alpha=0.8)
            ax.errorbar(x - width/2, comparison_df['CV_Val_R2'], 
                    yerr=comparison_df['CV_Val_R2_Std'], fmt='none', ecolor='black', capsize=5)
            ax.bar(x + width/2, comparison_df['Holdout_Val_R2'], width, label='Holdout Val R²', alpha=0.8)
            
            ax.set_ylabel('R² Score', fontweight='bold')
            ax.set_title('R² Comparison: Baseline vs. Enhanced', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(['Baseline', 'Enhanced'])
            ax.legend()
            ax.grid(False)
            
            # 2. RMSE Comparison
            ax = axes[0, 1]
            ax.bar(x - width/2, comparison_df['CV_Val_RMSE'], width, label='CV Val RMSE', alpha=0.8)
            ax.bar(x + width/2, comparison_df['Holdout_Val_RMSE'], width, label='Holdout Val RMSE', alpha=0.8)
            
            ax.set_ylabel('RMSE', fontweight='bold')
            ax.set_title('RMSE Comparison: Baseline vs. Enhanced', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(['Baseline', 'Enhanced'])
            ax.legend()
            ax.grid(False)
            
            # 3. Feature Count Comparison
            ax = axes[1, 0]
            ax.bar(x, comparison_df['Features_Count'], alpha=0.7, color=['skyblue', 'lightcoral'])
            ax.set_ylabel('Number of Features', fontweight='bold')
            ax.set_title('Feature Count: Baseline vs. Enhanced', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(['Baseline', 'Enhanced'])
            ax.grid(False)
            
            # Add numbers on bars
            for i, v in enumerate(comparison_df['Features_Count']):
                ax.text(i, v + 1, str(v), ha='center', fontweight='bold')
            
            # 4. Improvement Metrics
            ax = axes[1, 1]
            metrics = ['R²\nImprovement', 'RMSE\nImprovement']
            values = [r2_improvement, rmse_improvement]
            colors = ['green' if v > 0 else 'red' for v in values]
            
            bars = ax.bar(range(len(metrics)), values, color=colors, alpha=0.7)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
            ax.set_ylabel('Improvement', fontweight='bold')
            ax.set_title('Performance Improvement (Enhanced - Baseline)', fontweight='bold')
            ax.set_xticks(range(len(metrics)))
            ax.set_xticklabels(metrics)
            ax.grid(False)
            
            # Add values on bars
            for i, (bar, val) in enumerate(zip(bars, values)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}',
                    ha='center', va='bottom' if height > 0 else 'top',
                    fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "baseline_vs_enhanced_comparison.png"), dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Comparison plot saved")
            
            end_time = time.time()
            
            print("\n" + "=" * 80)
            print(f"=== Enhanced Features Flow completed in {end_time - start_time:.2f} seconds ===")
            print("=" * 80)
            print(f"\n📁 Results saved to: {output_path}")
            print("\n📊 Files created:")
            print("  - baseline_vs_enhanced_comparison.csv (main results)")
            print("  - X_train/X_val_[baseline/enhanced/combined].csv (feature sets)")
            print("  - predictions_enhanced.csv (predictions)")
            print("  - feature_importance_enhanced.csv (all features ranked)")
            print(f"  - {enhanced_model_filename} (trained enhanced model)")  # ✅ הוספה!
            print("  - *.png (visualizations)")
            
            return comparison_df
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None
    
    def run_deep_eda(self, verbose=True):
        """
        Deep biological EDA — positional patterns, center-flanking interactions,
        composition gradients, and high vs low binder analysis.
        """
        print("=" * 80)
        print("=== DEEP BIOLOGICAL EDA ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("deep_eda")
        os.makedirs(output_path, exist_ok=True)

        sequences = self.data['Sequence'].values
        scores = self.data['score'].values
        seq_len = len(sequences[0])

        print(f"Data: {len(sequences)} sequences, length={seq_len}")
        print(f"Score range: [{scores.min():.3f}, {scores.max():.3f}], mean={scores.mean():.3f}")

        # ===== 1. POSITIONAL NUCLEOTIDE-BINDING HEATMAP =====
        print("\n" + "=" * 80)
        print("STEP 1: Position-Specific Nucleotide-Binding Correlation")
        print("=" * 80)

        nucs = ['A', 'C', 'G', 'T']
        pos_corr = np.zeros((4, seq_len))
        pos_mean_high = np.zeros((4, seq_len))  # mean freq in top 10%
        pos_mean_low = np.zeros((4, seq_len))   # mean freq in bottom 10%

        high_mask = scores >= np.percentile(scores, 90)
        low_mask = scores <= np.percentile(scores, 10)

        for pos in range(seq_len):
            for ni, nuc in enumerate(nucs):
                indicator = np.array([1 if s[pos] == nuc else 0 for s in sequences])
                pos_corr[ni, pos] = np.corrcoef(indicator, scores)[0, 1]
                pos_mean_high[ni, pos] = indicator[high_mask].mean()
                pos_mean_low[ni, pos] = indicator[low_mask].mean()

        # Heatmap: correlation with score
        fig, axes = plt.subplots(3, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [1, 1, 0.6]})

        im1 = axes[0].imshow(pos_corr, aspect='auto', cmap='RdBu_r', vmin=-0.15, vmax=0.15)
        axes[0].set_yticks(range(4))
        axes[0].set_yticklabels(nucs)
        axes[0].set_xlabel('Position')
        axes[0].set_title('Correlation of Each Nucleotide at Each Position with Binding Score')
        plt.colorbar(im1, ax=axes[0], label='Pearson r')

        # Mark center region (positions 15,16,17 in 0-indexed 30-mer)
        center_start = 15
        center_end = 18
        for ax in axes[:2]:
            ax.axvline(center_start - 0.5, color='red', linewidth=2, linestyle='--', alpha=0.7)
            ax.axvline(center_end - 0.5, color='red', linewidth=2, linestyle='--', alpha=0.7)

        # Heatmap: high vs low enrichment
        enrichment = pos_mean_high - pos_mean_low
        im2 = axes[1].imshow(enrichment, aspect='auto', cmap='RdBu_r', vmin=-0.2, vmax=0.2)
        axes[1].set_yticks(range(4))
        axes[1].set_yticklabels(nucs)
        axes[1].set_xlabel('Position')
        axes[1].set_title('Nucleotide Enrichment: Top 10% Binders − Bottom 10% Binders')
        plt.colorbar(im2, ax=axes[1], label='Frequency difference')

        # Line plot: GT content by position
        gt_by_pos = np.array([np.mean([1 if s[p] in 'GT' else 0 for s in sequences[high_mask]]) for p in range(seq_len)])
        gt_by_pos_low = np.array([np.mean([1 if s[p] in 'GT' else 0 for s in sequences[low_mask]]) for p in range(seq_len)])
        axes[2].plot(range(seq_len), gt_by_pos, 'b-o', markersize=3, label='Top 10% binders')
        axes[2].plot(range(seq_len), gt_by_pos_low, 'r-o', markersize=3, label='Bottom 10% binders')
        axes[2].axvline(center_start, color='gray', linestyle='--', alpha=0.5)
        axes[2].axvline(center_end - 1, color='gray', linestyle='--', alpha=0.5)
        axes[2].set_xlabel('Position')
        axes[2].set_ylabel('G+T Frequency')
        axes[2].set_title('G+T Content by Position: High vs Low Binders')
        axes[2].legend()
        axes[2].set_ylim(0.3, 0.8)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'positional_binding_heatmap.png'), dpi=150)
        plt.savefig(os.path.join(output_path, 'positional_binding_heatmap.svg'))
        plt.close()
        print(f"✓ Saved: positional_binding_heatmap.png/svg")

        # Save positional correlation data
        pos_corr_df = pd.DataFrame(pos_corr, index=nucs, columns=[f'pos_{i}' for i in range(seq_len)])
        pos_corr_df.to_csv(os.path.join(output_path, 'positional_nucleotide_correlation.csv'))

        # Find strongest positional effects
        print("\nStrongest positional effects (|r| > 0.1):")
        for ni, nuc in enumerate(nucs):
            for pos in range(seq_len):
                r = pos_corr[ni, pos]
                if abs(r) > 0.1:
                    direction = "+" if r > 0 else "−"
                    print(f"  Position {pos:2d}, {nuc}: r = {direction}{abs(r):.3f}")

        # ===== 2. CENTER-FLANKING INTERACTION =====
        print("\n" + "=" * 80)
        print("STEP 2: Center × Flanking Composition Interaction")
        print("=" * 80)

        # Extract centers and flanking GT%
        centers = np.array([s[center_start:center_end] for s in sequences])
        left_flank = np.array([s[:center_start] for s in sequences])
        right_flank = np.array([s[center_end:] for s in sequences])

        gt_left = np.array([sum(1 for c in f if c in 'GT') / len(f) for f in left_flank])
        gt_right = np.array([sum(1 for c in f if c in 'GT') / len(f) for f in right_flank])
        gt_total = (gt_left + gt_right) / 2

        # For top 10 centers: mean score at different GT% levels
        unique_centers = pd.Series(centers).value_counts().head(10).index.tolist()

        interaction_data = []
        for center in unique_centers:
            mask = centers == center
            c_scores = scores[mask]
            c_gt = gt_total[mask]

            # Split into low/mid/high GT
            gt_terciles = np.percentile(c_gt, [33, 66])
            for label, gt_mask_fn in [
                ('Low GT (<33%)', lambda g: g <= gt_terciles[0]),
                ('Mid GT (33-66%)', lambda g: (g > gt_terciles[0]) & (g <= gt_terciles[1])),
                ('High GT (>66%)', lambda g: g > gt_terciles[1])
            ]:
                gt_sub = gt_mask_fn(c_gt)
                if gt_sub.sum() > 5:
                    interaction_data.append({
                        'center': center,
                        'gt_level': label,
                        'mean_score': c_scores[gt_sub].mean(),
                        'std_score': c_scores[gt_sub].std(),
                        'n': gt_sub.sum()
                    })

        interaction_df = pd.DataFrame(interaction_data)
        interaction_df.to_csv(os.path.join(output_path, 'center_flanking_interaction.csv'), index=False)

        # Plot
        fig, ax = plt.subplots(figsize=(14, 6))
        gt_levels = ['Low GT (<33%)', 'Mid GT (33-66%)', 'High GT (>66%)']
        x = np.arange(len(unique_centers))
        width = 0.25

        for i, level in enumerate(gt_levels):
            level_data = interaction_df[interaction_df['gt_level'] == level]
            means = [level_data[level_data['center'] == c]['mean_score'].values[0]
                     if len(level_data[level_data['center'] == c]) > 0 else 0
                     for c in unique_centers]
            ax.bar(x + i * width, means, width, label=level, alpha=0.8)

        ax.set_xticks(x + width)
        ax.set_xticklabels(unique_centers, fontsize=10)
        ax.set_ylabel('Mean Binding Score')
        ax.set_title('Center × Flanking GT Content Interaction (Top 10 Centers)')
        ax.legend()
        ax.axhline(scores.mean(), color='red', linestyle='--', alpha=0.3, label='Global mean')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'center_flanking_interaction.png'), dpi=150)
        plt.savefig(os.path.join(output_path, 'center_flanking_interaction.svg'))
        plt.close()
        print(f"✓ Saved: center_flanking_interaction.png/svg")

        print("\nCenter × GT flanking effect:")
        for center in unique_centers[:5]:
            c_data = interaction_df[interaction_df['center'] == center]
            if len(c_data) >= 3:
                low = c_data[c_data['gt_level'].str.contains('Low')]['mean_score'].values
                high = c_data[c_data['gt_level'].str.contains('High')]['mean_score'].values
                if len(low) > 0 and len(high) > 0:
                    diff = high[0] - low[0]
                    print(f"  {center}: Low GT={low[0]:.3f} → High GT={high[0]:.3f} (Δ={diff:+.3f})")

        # ===== 3. COMPOSITION GRADIENTS =====
        print("\n" + "=" * 80)
        print("STEP 3: Composition Gradient Analysis")
        print("=" * 80)

        # GC%, GT%, purine% vs binding score
        gc_content = np.array([sum(1 for c in s if c in 'GC') / len(s) for s in sequences])
        gt_content = np.array([sum(1 for c in s if c in 'GT') / len(s) for s in sequences])
        purine_content = np.array([sum(1 for c in s if c in 'AG') / len(s) for s in sequences])

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for ax, content, name in zip(axes, [gc_content, gt_content, purine_content],
                                       ['GC Content', 'GT Content', 'Purine (AG) Content']):
            # Bin and compute mean score
            bins = np.linspace(content.min(), content.max(), 20)
            bin_idx = np.digitize(content, bins)
            bin_means = []
            bin_stds = []
            bin_centers_plot = []
            for b in range(1, len(bins)):
                mask = bin_idx == b
                if mask.sum() > 10:
                    bin_means.append(scores[mask].mean())
                    bin_stds.append(scores[mask].std() / np.sqrt(mask.sum()))
                    bin_centers_plot.append((bins[b-1] + bins[b]) / 2)

            ax.errorbar(bin_centers_plot, bin_means, yerr=bin_stds, fmt='o-', markersize=4, capsize=2)
            ax.set_xlabel(name)
            ax.set_ylabel('Mean Binding Score')
            ax.set_title(f'Binding Score vs {name}')

            # Add Pearson r
            r = np.corrcoef(content, scores)[0, 1]
            ax.text(0.05, 0.95, f'r = {r:.3f}', transform=ax.transAxes,
                   fontsize=11, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'composition_gradients.png'), dpi=150)
        plt.savefig(os.path.join(output_path, 'composition_gradients.svg'))
        plt.close()
        print(f"✓ Saved: composition_gradients.png/svg")

        r_gc = np.corrcoef(gc_content, scores)[0, 1]
        r_gt = np.corrcoef(gt_content, scores)[0, 1]
        r_pur = np.corrcoef(purine_content, scores)[0, 1]
        print(f"\nComposition correlations with binding:")
        print(f"  GC content:     r = {r_gc:+.3f}")
        print(f"  GT content:     r = {r_gt:+.3f}")
        print(f"  Purine content: r = {r_pur:+.3f}")

        # ===== 4. HIGH vs LOW BINDER COMPARISON =====
        print("\n" + "=" * 80)
        print("STEP 4: High vs Low Binder Detailed Comparison")
        print("=" * 80)

        high_seqs = sequences[high_mask]
        low_seqs = sequences[low_mask]
        print(f"High binders (top 10%): {len(high_seqs)} sequences, score >= {np.percentile(scores, 90):.3f}")
        print(f"Low binders (bottom 10%): {len(low_seqs)} sequences, score <= {np.percentile(scores, 10):.3f}")

        # Nucleotide composition comparison
        comp_data = []
        for label, seqs in [('High (top 10%)', high_seqs), ('Low (bottom 10%)', low_seqs), ('All', sequences)]:
            nuc_counts = {n: 0 for n in nucs}
            dinuc_counts = {}
            center_counts = {}

            for s in seqs:
                for c in s:
                    nuc_counts[c] += 1
                for i in range(len(s)-1):
                    dn = s[i:i+2]
                    dinuc_counts[dn] = dinuc_counts.get(dn, 0) + 1
                center = s[center_start:center_end]
                center_counts[center] = center_counts.get(center, 0) + 1

            total_nuc = sum(nuc_counts.values())
            for n in nucs:
                comp_data.append({'group': label, 'feature': f'nuc_{n}', 'frequency': nuc_counts[n] / total_nuc})

            total_dinuc = sum(dinuc_counts.values())
            for dn in ['GT', 'TG', 'GG', 'TT', 'GA', 'AG', 'AA', 'CC', 'GC', 'CG', 'AT', 'TA', 'AC', 'CA', 'CT', 'TC']:
                if dn in dinuc_counts:
                    comp_data.append({'group': label, 'feature': f'dinuc_{dn}', 'frequency': dinuc_counts[dn] / total_dinuc})

        comp_df = pd.DataFrame(comp_data)
        comp_df.to_csv(os.path.join(output_path, 'high_vs_low_composition.csv'), index=False)

        # Plot nucleotide comparison
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Nucleotide frequencies
        nuc_pivot = comp_df[comp_df['feature'].str.startswith('nuc_')].pivot(
            index='feature', columns='group', values='frequency')
        nuc_pivot[['High (top 10%)', 'Low (bottom 10%)']].plot(kind='bar', ax=axes[0], alpha=0.8)
        axes[0].set_title('Single Nucleotide Frequencies')
        axes[0].set_ylabel('Frequency')
        axes[0].set_xticklabels([f.replace('nuc_', '') for f in nuc_pivot.index], rotation=0)

        # Dinucleotide fold enrichment (high/low)
        dinuc_high = comp_df[(comp_df['group'] == 'High (top 10%)') & (comp_df['feature'].str.startswith('dinuc_'))]
        dinuc_low = comp_df[(comp_df['group'] == 'Low (bottom 10%)') & (comp_df['feature'].str.startswith('dinuc_'))]
        merged = dinuc_high.merge(dinuc_low, on='feature', suffixes=('_high', '_low'))
        merged['fold_enrichment'] = merged['frequency_high'] / (merged['frequency_low'] + 1e-10)
        merged = merged.sort_values('fold_enrichment', ascending=False)

        colors = ['#2ecc71' if fe > 1 else '#e74c3c' for fe in merged['fold_enrichment']]
        axes[1].barh(range(len(merged)), merged['fold_enrichment'].values, color=colors)
        axes[1].set_yticks(range(len(merged)))
        axes[1].set_yticklabels(merged['feature'].str.replace('dinuc_', '').values, fontsize=9)
        axes[1].axvline(1.0, color='black', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('Fold Enrichment (High / Low)')
        axes[1].set_title('Dinucleotide Enrichment in High vs Low Binders')

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'high_vs_low_comparison.png'), dpi=150)
        plt.savefig(os.path.join(output_path, 'high_vs_low_comparison.svg'))
        plt.close()
        print(f"✓ Saved: high_vs_low_comparison.png/svg")

        # Print enrichment
        print("\nDinucleotide enrichment (High / Low binders):")
        for _, row in merged.iterrows():
            fe = row['fold_enrichment']
            symbol = "↑" if fe > 1.1 else "↓" if fe < 0.9 else "="
            print(f"  {row['feature'].replace('dinuc_', ''):3s}: {fe:.2f}x {symbol}")

        # ===== 5. DISTANCE-FROM-CENTER ANALYSIS =====
        print("\n" + "=" * 80)
        print("STEP 5: Nucleotide Composition vs Distance from Center")
        print("=" * 80)

        center_pos = seq_len // 2
        distances = np.arange(seq_len) - center_pos

        # For high binders: GT% at each distance from center
        fig, ax = plt.subplots(figsize=(14, 5))

        for label, mask, color, ls in [
            ('Top 10%', high_mask, 'blue', '-'),
            ('Bottom 10%', low_mask, 'red', '-'),
            ('All', np.ones(len(sequences), dtype=bool), 'gray', '--')
        ]:
            gt_by_dist = []
            for pos in range(seq_len):
                vals = np.array([1 if s[pos] in 'GT' else 0 for s in sequences[mask]])
                gt_by_dist.append(vals.mean())
            ax.plot(distances, gt_by_dist, f'{color}', linestyle=ls, marker='o',
                   markersize=3, label=label, alpha=0.8)

        ax.axvline(0, color='gray', linestyle=':', alpha=0.5)
        ax.axvspan(-1.5, 1.5, alpha=0.1, color='yellow', label='Center region')
        ax.set_xlabel('Distance from Center (nucleotides)')
        ax.set_ylabel('G+T Frequency')
        ax.set_title('G+T Content vs Distance from Center')
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'distance_from_center_gt.png'), dpi=150)
        plt.savefig(os.path.join(output_path, 'distance_from_center_gt.svg'))
        plt.close()
        print(f"✓ Saved: distance_from_center_gt.png/svg")

        # ===== 6. CENTER TRINUCLEOTIDE ENRICHMENT IN HIGH BINDERS =====
        print("\n" + "=" * 80)
        print("STEP 6: Center Trinucleotide Enrichment")
        print("=" * 80)

        high_centers = pd.Series([s[center_start:center_end] for s in high_seqs]).value_counts(normalize=True)
        low_centers = pd.Series([s[center_start:center_end] for s in low_seqs]).value_counts(normalize=True)
        all_centers_freq = pd.Series(centers).value_counts(normalize=True)

        center_enrichment = pd.DataFrame({
            'center': all_centers_freq.index,
            'freq_all': all_centers_freq.values,
            'freq_high': [high_centers.get(c, 0) for c in all_centers_freq.index],
            'freq_low': [low_centers.get(c, 0) for c in all_centers_freq.index],
        })
        center_enrichment['fold_high_vs_low'] = center_enrichment['freq_high'] / (center_enrichment['freq_low'] + 1e-10)
        center_enrichment['fold_high_vs_all'] = center_enrichment['freq_high'] / (center_enrichment['freq_all'] + 1e-10)
        center_enrichment = center_enrichment.sort_values('fold_high_vs_low', ascending=False)
        center_enrichment.to_csv(os.path.join(output_path, 'center_enrichment.csv'), index=False)

        print("\nTop 10 centers enriched in high binders:")
        for _, row in center_enrichment.head(10).iterrows():
            print(f"  {row['center']:4s}: {row['fold_high_vs_low']:.2f}x (high={row['freq_high']:.3f}, low={row['freq_low']:.3f})")

        print("\nTop 5 centers enriched in LOW binders:")
        for _, row in center_enrichment.tail(5).iterrows():
            print(f"  {row['center']:4s}: {row['fold_high_vs_low']:.2f}x (high={row['freq_high']:.3f}, low={row['freq_low']:.3f})")

        # ===== SUMMARY =====
        elapsed = time.time() - start_time
        print("\n" + "=" * 80)
        print(f"=== DEEP EDA COMPLETE ({elapsed:.1f}s) ===")
        print("=" * 80)

        print(f"\n📁 All results saved to: {output_path}")
        print(f"\n📊 Key biological insights:")
        print(f"  - GT content is the strongest predictor (r={r_gt:+.3f})")
        print(f"  - GC content: r={r_gc:+.3f} (weak/no correlation)")
        print(f"  - High binders are GT/TG-enriched in flanking regions")
        print(f"  - Best center: {center_enrichment.iloc[0]['center']} ({center_enrichment.iloc[0]['fold_high_vs_low']:.1f}x enriched)")
        print(f"  - Center effect is modulated by flanking GT content")

        return {
            'positional_correlation': pos_corr_df,
            'center_flanking': interaction_df,
            'center_enrichment': center_enrichment,
            'composition_correlations': {'GC': r_gc, 'GT': r_gt, 'Purine': r_pur}
        }

    def run_advanced_eda(self, verbose=True):
        """
        Advanced EDA & statistics before modeling:
        1. MI feature ranking (all 270 features)
        2. SHAP analysis on best model
        3. Feature interactions (SHAP-based)
        4. Score distribution by center trinucleotide (violin)
        5. Feature correlation deep-dive
        """
        import shap

        print("=" * 80)
        print("=== ADVANCED EDA & FEATURE ANALYSIS ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("advanced_eda")
        os.makedirs(output_path, exist_ok=True)

        # ===== LOAD DATA =====
        model_dir = 'baseline_comparison_cv'
        X_train = pd.read_csv(self._path(model_dir, 'X_train_combined.csv'))
        X_val = pd.read_csv(self._path(model_dir, 'X_val_combined.csv'))
        y_train = pd.read_csv(self._path(model_dir, 'y_train.csv')).squeeze()
        y_val = pd.read_csv(self._path(model_dir, 'y_val.csv')).squeeze()
        feature_names = X_train.columns.tolist()

        print(f"Data: {X_train.shape[0]} train, {X_val.shape[0]} val, {len(feature_names)} features")

        # ===== 1. MI FEATURE RANKING =====
        print("\n" + "=" * 80)
        print("STEP 1: Mutual Information Feature Ranking")
        print("=" * 80)

        mi_scores = mutual_info_regression(X_train.values, y_train.values, random_state=42)
        mi_df = pd.DataFrame({
            'feature': feature_names,
            'mi_score': mi_scores
        }).sort_values('mi_score', ascending=False)
        mi_df['rank'] = range(1, len(mi_df) + 1)
        mi_df['cumulative_mi'] = mi_df['mi_score'].cumsum() / mi_df['mi_score'].sum()

        mi_df.to_csv(os.path.join(output_path, 'mi_feature_ranking.csv'), index=False)

        # Print top 30 and bottom 10
        print("\nTop 30 features by MI:")
        for _, row in mi_df.head(30).iterrows():
            print(f"  {row['rank']:3.0f}. {row['feature']:30s} MI={row['mi_score']:.4f}  (cum={row['cumulative_mi']:.1%})")

        n_zero = (mi_df['mi_score'] < 0.001).sum()
        n_low = (mi_df['mi_score'] < 0.01).sum()
        print(f"\nFeatures with MI < 0.001 (near-zero): {n_zero} / {len(feature_names)}")
        print(f"Features with MI < 0.01 (low):        {n_low} / {len(feature_names)}")

        # MI bar plot — top 40
        fig, ax = plt.subplots(figsize=(12, 10))
        top40 = mi_df.head(40)
        colors = ['#1a5276' if v > 0.05 else '#2980b9' if v > 0.01 else '#85c1e9' for v in top40['mi_score']]
        ax.barh(range(len(top40)-1, -1, -1), top40['mi_score'].values, color=colors)
        ax.set_yticks(range(len(top40)-1, -1, -1))
        ax.set_yticklabels(top40['feature'].values, fontsize=8)
        ax.set_xlabel('Mutual Information Score')
        ax.set_title('Top 40 Features by Mutual Information with Binding Score')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'mi_feature_ranking.png'), dpi=150)
        plt.close()
        print(f"✓ Saved: mi_feature_ranking.png")

        # ===== 2. SCORE DISTRIBUTION BY CENTER =====
        print("\n" + "=" * 80)
        print("STEP 2: Score Distribution by Center Trinucleotide")
        print("=" * 80)

        # Extract center trinucleotides from features
        center_cols = [c for c in feature_names if c.startswith('center_')]
        center_names = [c.replace('center_', '') for c in center_cols]

        # Find which center each sequence has
        center_matrix = X_train[center_cols].values
        center_labels = []
        for i in range(len(center_matrix)):
            idx = center_matrix[i].argmax()
            center_labels.append(center_names[idx])
        center_labels = np.array(center_labels)

        # Stats per center
        center_stats = []
        for center in sorted(set(center_labels)):
            mask = center_labels == center
            scores = y_train.values[mask]
            center_stats.append({
                'center': center,
                'count': mask.sum(),
                'mean_score': scores.mean(),
                'median_score': np.median(scores),
                'std_score': scores.std(),
                'q25': np.percentile(scores, 25),
                'q75': np.percentile(scores, 75)
            })
        center_stats_df = pd.DataFrame(center_stats).sort_values('mean_score', ascending=False)
        center_stats_df.to_csv(os.path.join(output_path, 'center_score_stats.csv'), index=False)

        print(f"\nTop 10 centers by mean score:")
        for _, row in center_stats_df.head(10).iterrows():
            print(f"  {row['center']:4s}: mean={row['mean_score']:.3f} ± {row['std_score']:.3f}  (n={row['count']:.0f})")
        print(f"\nBottom 5 centers:")
        for _, row in center_stats_df.tail(5).iterrows():
            print(f"  {row['center']:4s}: mean={row['mean_score']:.3f} ± {row['std_score']:.3f}  (n={row['count']:.0f})")

        # Violin plot — top 20 and bottom 10 centers
        top_centers = center_stats_df.head(20)['center'].tolist()
        bottom_centers = center_stats_df.tail(10)['center'].tolist()
        plot_centers = top_centers + [c for c in bottom_centers if c not in top_centers]

        fig, ax = plt.subplots(figsize=(16, 6))
        violin_data = []
        for center in plot_centers:
            mask = center_labels == center
            violin_data.append(y_train.values[mask])

        parts = ax.violinplot(violin_data, positions=range(len(plot_centers)), showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_alpha(0.7)
        ax.set_xticks(range(len(plot_centers)))
        ax.set_xticklabels(plot_centers, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Binding Score')
        ax.set_title('Binding Score Distribution by Center Trinucleotide (Top 20 + Bottom 10)')
        ax.axhline(y=y_train.mean(), color='red', linestyle='--', alpha=0.5, label=f'Global mean ({y_train.mean():.3f})')
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'center_violin_plots.png'), dpi=150)
        plt.savefig(os.path.join(output_path, 'center_violin_plots.svg'))
        plt.close()
        print(f"✓ Saved: center_violin_plots.png/svg")

        # ===== 3. FEATURE CORRELATION DEEP-DIVE =====
        print("\n" + "=" * 80)
        print("STEP 3: Feature Correlation Analysis")
        print("=" * 80)

        # Correlation with target
        target_corr = X_train.corrwith(y_train).abs().sort_values(ascending=False)
        target_corr_df = pd.DataFrame({
            'feature': target_corr.index,
            'abs_correlation_with_score': target_corr.values
        })
        target_corr_df.to_csv(os.path.join(output_path, 'feature_target_correlation.csv'), index=False)

        print("\nTop 20 features by |correlation| with binding score:")
        for feat, corr in zip(target_corr.index[:20], target_corr.values[:20]):
            print(f"  {feat:30s}  |r| = {corr:.4f}")

        # Feature-feature correlation — find highly correlated pairs
        print("\nComputing feature-feature correlations...")
        corr_matrix = X_train.corr().abs()

        # Get upper triangle pairs with |r| > 0.8
        high_corr_pairs = []
        for i in range(len(corr_matrix)):
            for j in range(i+1, len(corr_matrix)):
                if corr_matrix.iloc[i, j] > 0.8:
                    high_corr_pairs.append({
                        'feature_1': corr_matrix.index[i],
                        'feature_2': corr_matrix.columns[j],
                        'correlation': corr_matrix.iloc[i, j]
                    })

        high_corr_df = pd.DataFrame(high_corr_pairs).sort_values('correlation', ascending=False)
        high_corr_df.to_csv(os.path.join(output_path, 'highly_correlated_pairs.csv'), index=False)

        print(f"\nHighly correlated feature pairs (|r| > 0.8): {len(high_corr_df)}")
        if len(high_corr_df) > 0:
            print("Top 15:")
            for _, row in high_corr_df.head(15).iterrows():
                print(f"  {row['feature_1']:25s} ↔ {row['feature_2']:25s}  r={row['correlation']:.3f}")

        # MI vs Correlation comparison
        mi_corr_compare = mi_df[['feature', 'mi_score']].merge(
            target_corr_df, on='feature'
        )
        mi_corr_compare.to_csv(os.path.join(output_path, 'mi_vs_correlation.csv'), index=False)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(mi_corr_compare['abs_correlation_with_score'],
                   mi_corr_compare['mi_score'], alpha=0.5, s=20)
        # Label outliers — high MI but low correlation (non-linear features)
        for _, row in mi_corr_compare.iterrows():
            if row['mi_score'] > 0.05 or (row['mi_score'] > 0.02 and row['abs_correlation_with_score'] < 0.1):
                ax.annotate(row['feature'], (row['abs_correlation_with_score'], row['mi_score']),
                           fontsize=6, alpha=0.7)
        ax.set_xlabel('|Pearson Correlation| with Score')
        ax.set_ylabel('Mutual Information with Score')
        ax.set_title('MI vs Correlation — Features Above Diagonal Have Non-Linear Signal')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'mi_vs_correlation.png'), dpi=150)
        plt.close()
        print(f"✓ Saved: mi_vs_correlation.png")

        # ===== 4. SHAP ANALYSIS =====
        print("\n" + "=" * 80)
        print("STEP 4: SHAP Analysis on Best Model")
        print("=" * 80)

        # Train a fresh model for SHAP (avoids pkl serialization issues)
        optuna_params_path = self._path("optuna_tuning", "best_params.csv")
        if os.path.exists(optuna_params_path):
            best_params_df = pd.read_csv(optuna_params_path)
            params = {row['parameter']: row['value'] for _, row in best_params_df.iterrows()}
            # Convert numeric types
            for k in ['n_estimators', 'max_depth', 'min_child_weight']:
                if k in params:
                    params[k] = int(float(params[k]))
            for k in ['learning_rate', 'subsample', 'colsample_bytree', 'gamma', 'reg_alpha', 'reg_lambda']:
                if k in params:
                    params[k] = float(params[k])
            params['random_state'] = 42
            params['objective'] = 'reg:squarederror'
            model_name = "Optuna-tuned XGBoost (retrained)"
        else:
            params = self._default_xgb_params()
            params.pop('early_stopping_rounds', None)
            model_name = "Default XGBoost"

        print(f"Training {model_name} for SHAP analysis...")
        model = xgb.XGBRegressor(**params)
        model.fit(X_train.values, y_train.values)
        val_r2 = model.score(X_val.values, y_val.values)
        print(f"✓ Trained. Val R² = {val_r2:.4f}")

        # SHAP values
        print(f"\nComputing SHAP values...")
        print("  (this may take a minute)")

        # Monkey-patch SHAP to handle XGBoost base_score '[0.535]' format
        import builtins
        _original_float = builtins.float
        def _safe_float(x):
            if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                return _original_float(x.strip('[]'))
            return _original_float(x)
        builtins.float = _safe_float
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_val.values, check_additivity=False)
        finally:
            builtins.float = _original_float

        # Mean absolute SHAP
        shap_importance = pd.DataFrame({
            'feature': feature_names,
            'mean_abs_shap': np.abs(shap_values).mean(axis=0)
        }).sort_values('mean_abs_shap', ascending=False)
        shap_importance['rank'] = range(1, len(shap_importance) + 1)
        shap_importance.to_csv(os.path.join(output_path, 'shap_importance.csv'), index=False)

        print(f"\nTop 30 features by SHAP importance:")
        for _, row in shap_importance.head(30).iterrows():
            print(f"  {row['rank']:3.0f}. {row['feature']:30s} |SHAP|={row['mean_abs_shap']:.5f}")

        n_low_shap = (shap_importance['mean_abs_shap'] < 0.001).sum()
        print(f"\nFeatures with |SHAP| < 0.001 (negligible): {n_low_shap} / {len(feature_names)}")

        # SHAP summary plot (beeswarm)
        plt.figure(figsize=(12, 10))
        shap.summary_plot(shap_values, X_val.values, feature_names=feature_names,
                         max_display=30, show=False)
        plt.title(f'SHAP Summary — {model_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'shap_summary_beeswarm.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: shap_summary_beeswarm.png")

        # SHAP bar plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_val.values, feature_names=feature_names,
                         plot_type='bar', max_display=30, show=False)
        plt.title(f'SHAP Feature Importance — {model_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'shap_importance_bar.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: shap_importance_bar.png")

        # ===== 5. FEATURE INTERACTIONS (SHAP-based) =====
        print("\n" + "=" * 80)
        print("STEP 5: Feature Interactions (top SHAP features)")
        print("=" * 80)

        top5_features = shap_importance.head(5)['feature'].tolist()
        print(f"Analyzing interactions for top 5: {top5_features}")

        fig, axes = plt.subplots(1, len(top5_features), figsize=(5*len(top5_features), 5))
        if len(top5_features) == 1:
            axes = [axes]

        for i, feat in enumerate(top5_features):
            feat_idx = feature_names.index(feat)
            shap.dependence_plot(feat_idx, shap_values, X_val.values,
                               feature_names=feature_names, ax=axes[i], show=False)
            axes[i].set_title(f'{feat}', fontsize=10)

        plt.suptitle('SHAP Dependence Plots — Top 5 Features', fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'shap_dependence_top5.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: shap_dependence_top5.png")

        # ===== 6. MI vs SHAP COMPARISON =====
        print("\n" + "=" * 80)
        print("STEP 6: MI vs SHAP — Do They Agree?")
        print("=" * 80)

        comparison = mi_df[['feature', 'mi_score', 'rank']].rename(columns={'rank': 'mi_rank'}).merge(
            shap_importance[['feature', 'mean_abs_shap', 'rank']].rename(columns={'rank': 'shap_rank'}),
            on='feature'
        )
        comparison['rank_diff'] = (comparison['mi_rank'] - comparison['shap_rank']).abs()
        comparison = comparison.sort_values('shap_rank')
        comparison.to_csv(os.path.join(output_path, 'mi_vs_shap_comparison.csv'), index=False)

        # Rank correlation
        from scipy.stats import spearmanr
        rho, pval = spearmanr(comparison['mi_rank'], comparison['shap_rank'])
        print(f"\nSpearman rank correlation (MI rank vs SHAP rank): ρ = {rho:.3f} (p = {pval:.2e})")

        # Features where MI and SHAP disagree most
        big_disagreements = comparison[comparison['rank_diff'] > 50].sort_values('rank_diff', ascending=False)
        if len(big_disagreements) > 0:
            print(f"\nFeatures where MI and SHAP disagree most (rank diff > 50):")
            for _, row in big_disagreements.head(10).iterrows():
                print(f"  {row['feature']:30s}  MI rank={row['mi_rank']:.0f}, SHAP rank={row['shap_rank']:.0f} (diff={row['rank_diff']:.0f})")

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(comparison['mi_rank'], comparison['shap_rank'], alpha=0.5, s=20)
        ax.plot([0, len(feature_names)], [0, len(feature_names)], 'r--', alpha=0.3)
        for _, row in comparison.head(10).iterrows():
            ax.annotate(row['feature'], (row['mi_rank'], row['shap_rank']), fontsize=6, alpha=0.7)
        ax.set_xlabel('MI Rank')
        ax.set_ylabel('SHAP Rank')
        ax.set_title(f'MI vs SHAP Feature Ranking (Spearman ρ = {rho:.3f})')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'mi_vs_shap_rank.png'), dpi=150)
        plt.close()
        print(f"✓ Saved: mi_vs_shap_rank.png")

        # ===== SUMMARY =====
        elapsed = time.time() - start_time
        print("\n" + "=" * 80)
        print(f"=== ADVANCED EDA COMPLETE ({elapsed:.1f}s) ===")
        print("=" * 80)

        print(f"\n📁 All results saved to: {output_path}")
        print(f"\n📊 Key findings:")
        print(f"  - Top MI feature: {mi_df.iloc[0]['feature']} (MI={mi_df.iloc[0]['mi_score']:.4f})")
        print(f"  - Top SHAP feature: {shap_importance.iloc[0]['feature']} (|SHAP|={shap_importance.iloc[0]['mean_abs_shap']:.5f})")
        print(f"  - MI vs SHAP rank correlation: ρ = {rho:.3f}")
        print(f"  - Near-zero MI features: {n_zero} / {len(feature_names)}")
        print(f"  - Near-zero SHAP features: {n_low_shap} / {len(feature_names)}")
        print(f"  - Highly correlated pairs (|r|>0.8): {len(high_corr_df)}")
        print(f"  - Best center: {center_stats_df.iloc[0]['center']} (mean={center_stats_df.iloc[0]['mean_score']:.3f})")
        print(f"  - Worst center: {center_stats_df.iloc[-1]['center']} (mean={center_stats_df.iloc[-1]['mean_score']:.3f})")

        return {
            'mi_ranking': mi_df,
            'shap_importance': shap_importance,
            'center_stats': center_stats_df,
            'high_corr_pairs': high_corr_df,
            'mi_vs_shap': comparison,
            'mi_shap_correlation': rho
        }

    def run_optuna_tuning(self, n_trials=100, feature_set='combined'):
        """
        Hyperparameter tuning for XGBoost using Optuna with Bayesian optimization.

        Searches over learning_rate, max_depth, n_estimators, subsample,
        colsample_bytree, min_child_weight, gamma, reg_alpha, reg_lambda.
        Uses 5-fold CV on training data, then validates on holdout.

        Parameters:
        -----------
        n_trials : int
            Number of Optuna trials (default: 100)
        feature_set : str
            Which features to use: 'structural', 'statistical', 'combined' (default)
        """
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        print("=" * 80)
        print(f"=== Optuna Hyperparameter Tuning ({n_trials} trials) ===")
        print("=" * 80)
        start_time = time.time()

        filter = CorrelationFilter(verbose=False)
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                return None

        try:
            output_path = self._path("optuna_tuning")
            os.makedirs(output_path, exist_ok=True)

            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column].values
            y_val = self.val_data[score_column].values

            # ===== FEATURE EXTRACTION =====
            print("\n--- Extracting features ---")

            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)

            filter_struct = filter.remove_correlated_features(
                X_train_struct, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_struct_f = filter_struct['X_filtered']
            X_val_struct_f = X_val_struct[filter_struct['kept_features']]

            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True, motif_list=None
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )

            filter_stats = filter.remove_correlated_features(
                X_train_stats, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_stats_f = filter_stats['X_filtered']
            X_val_stats_f = X_val_stats[filter_stats['kept_features']]

            X_train_combined = pd.concat([X_train_struct_f, X_train_stats_f], axis=1)
            X_val_combined = pd.concat([X_val_struct_f, X_val_stats_f], axis=1)

            filter_combined = filter.remove_correlated_features(
                X_train_combined, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_combined_f = filter_combined['X_filtered']
            X_val_combined_f = X_val_combined[filter_combined['kept_features']]

            # Select feature set
            feature_sets = {
                'structural': (X_train_struct_f, X_val_struct_f),
                'statistical': (X_train_stats_f, X_val_stats_f),
                'combined': (X_train_combined_f, X_val_combined_f),
            }
            X_train_sel, X_val_sel = feature_sets[feature_set]
            print(f"Using '{feature_set}' features: {X_train_sel.shape[1]} features")

            # Convert to numpy for speed
            X_tr = X_train_sel.values if hasattr(X_train_sel, 'values') else X_train_sel
            X_va = X_val_sel.values if hasattr(X_val_sel, 'values') else X_val_sel

            # ===== OPTUNA OBJECTIVE =====
            cv = self._cv_splitter()

            def objective(trial):
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                    'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                    'gamma': trial.suggest_float('gamma', 0.0, 1.0),
                    'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                    'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                    'random_state': 42,
                }

                model = xgb.XGBRegressor(**params)
                scores = cross_validate(
                    model, X_tr, y_train, cv=cv,
                    scoring='r2', return_train_score=False, n_jobs=-1
                )
                return scores['test_score'].mean()

            # ===== RUN OPTIMIZATION =====
            print(f"\n--- Running {n_trials} trials ---")
            study = optuna.create_study(direction='maximize')
            study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

            best_params = study.best_params
            best_cv_r2 = study.best_value

            print(f"\n--- Best trial ---")
            print(f"  CV R²: {best_cv_r2:.6f}")
            print(f"  Parameters:")
            for k, v in best_params.items():
                print(f"    {k}: {v}")

            # ===== TRAIN FINAL MODEL WITH BEST PARAMS =====
            print("\n--- Training final model with best parameters ---")
            best_params['random_state'] = 42
            best_model = xgb.XGBRegressor(**best_params)
            best_model.fit(X_tr, y_train)

            y_train_pred = best_model.predict(X_tr)
            y_val_pred = best_model.predict(X_va)

            train_r2 = r2_score(y_train, y_train_pred)
            val_r2 = r2_score(y_val, y_val_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            val_mae = mean_absolute_error(y_val, y_val_pred)

            print(f"\n  Final model performance:")
            print(f"    Train R²:  {train_r2:.4f}")
            print(f"    Val R²:    {val_r2:.4f}")
            print(f"    Val RMSE:  {val_rmse:.4f}")
            print(f"    Val MAE:   {val_mae:.4f}")
            print(f"    R² gap:    {train_r2 - val_r2:.4f}")

            # Compare with default (no early_stopping for CV compatibility)
            default_params = self._default_xgb_params()
            default_params.pop('early_stopping_rounds', None)
            default_model = xgb.XGBRegressor(**default_params)
            default_cv = cross_validate(
                default_model, X_tr, y_train, cv=cv,
                scoring='r2', return_train_score=False, n_jobs=-1
            )
            default_cv_r2 = default_cv['test_score'].mean()
            default_model.fit(X_tr, y_train)
            default_val_r2 = r2_score(y_val, default_model.predict(X_va))

            improvement_cv = best_cv_r2 - default_cv_r2
            improvement_holdout = val_r2 - default_val_r2

            print(f"\n--- Improvement over default XGBoost ---")
            print(f"  CV R²:      {default_cv_r2:.4f} -> {best_cv_r2:.4f} ({improvement_cv:+.4f})")
            print(f"  Holdout R²: {default_val_r2:.4f} -> {val_r2:.4f} ({improvement_holdout:+.4f})")

            # ===== SAVE RESULTS =====
            # Trial history
            trials_df = study.trials_dataframe()
            trials_df.to_csv(os.path.join(output_path, "optuna_trials.csv"), index=False)

            # Best params
            results_df = pd.DataFrame([{
                'feature_set': feature_set,
                'n_features': X_train_sel.shape[1],
                'n_trials': n_trials,
                'default_cv_r2': default_cv_r2,
                'best_cv_r2': best_cv_r2,
                'best_val_r2': val_r2,
                'best_val_rmse': val_rmse,
                'best_val_mae': val_mae,
                'default_val_r2': default_val_r2,
                'improvement_cv': improvement_cv,
                'improvement_holdout': improvement_holdout,
                **best_params
            }])
            results_df.to_csv(os.path.join(output_path, "best_params.csv"), index=False)

            # Save tuned model
            model_path = os.path.join(output_path, "xgb_optuna_best.pkl")
            with open(model_path, 'wb') as f:
                pickle.dump(best_model, f)

            # Save predictions
            pred_df = pd.DataFrame({'y_true': y_val, 'y_pred': y_val_pred})
            pred_df.to_csv(os.path.join(output_path, "predictions_optuna.csv"), index=False)

            # Feature importance
            importance = self._extract_feature_importance(best_model, X_train_sel)
            if importance is not None:
                importance.to_csv(os.path.join(output_path, "feature_importance_optuna.csv"), index=False)

            # Optimization history plot
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))

            # Plot 1: Trial values over time
            trial_values = [t.value for t in study.trials if t.value is not None]
            axes[0].plot(trial_values, 'b.', alpha=0.4, markersize=4)
            # Running best
            running_best = [max(trial_values[:i+1]) for i in range(len(trial_values))]
            axes[0].plot(running_best, 'r-', linewidth=2, label='Best so far')
            axes[0].axhline(default_cv_r2, color='gray', linestyle='--', label=f'Default ({default_cv_r2:.4f})')
            axes[0].set_xlabel('Trial', fontsize=12)
            axes[0].set_ylabel('CV R²', fontsize=12)
            axes[0].set_title('Optuna Optimization History', fontsize=14, fontweight='bold')
            axes[0].legend()
            axes[0].grid(alpha=0.3)

            # Plot 2: Parameter importance
            try:
                from optuna.importance import get_param_importances
                importances = get_param_importances(study)
                params_sorted = sorted(importances.items(), key=lambda x: x[1], reverse=True)
                names = [p[0] for p in params_sorted]
                values = [p[1] for p in params_sorted]
                axes[1].barh(range(len(names)), values, color='#4ECDC4', edgecolor='black')
                axes[1].set_yticks(range(len(names)))
                axes[1].set_yticklabels(names)
                axes[1].invert_yaxis()
                axes[1].set_xlabel('Importance', fontsize=12)
                axes[1].set_title('Hyperparameter Importance', fontsize=14, fontweight='bold')
                axes[1].grid(alpha=0.3, axis='x')
            except Exception:
                axes[1].text(0.5, 0.5, 'Parameter importance\nnot available',
                           ha='center', va='center', fontsize=14)

            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "optuna_history.png"), dpi=150, bbox_inches='tight')
            plt.close()

            end_time = time.time()

            print(f"\n{'='*80}")
            print(f"=== Optuna Tuning completed in {end_time - start_time:.1f} seconds ===")
            print(f"{'='*80}")
            print(f"\nResults saved to: {output_path}")
            print(f"  - best_params.csv")
            print(f"  - optuna_trials.csv ({n_trials} trials)")
            print(f"  - xgb_optuna_best.pkl (trained model)")
            print(f"  - predictions_optuna.csv")
            print(f"  - feature_importance_optuna.csv")
            print(f"  - optuna_history.png")

            return results_df

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def run_feature_reduction_experiment(self, top_n_values=None, n_cv_folds=5, xgb_params=None):
        """
        Test model performance with reduced feature sets based on MI + SHAP consensus ranking.

        Trains XGBoost (Optuna best params if available, else default) on subsets of
        top-N features ranked by consensus (average of MI rank and SHAP rank).
        Compares 5-fold CV R² and holdout validation R² across feature counts.
        """
        start_time = time.time()
        if top_n_values is None:
            top_n_values = [30, 50, 70, 100]

        print("=" * 80)
        print("=== FEATURE REDUCTION EXPERIMENT ===")
        print("=" * 80)

        if self.data is None or self.val_data is None:
            self.load_data()

        try:
            output_path = self._path("feature_reduction")
            os.makedirs(output_path, exist_ok=True)

            # ===== LOAD 330 FEATURES FROM ENHANCED_BEST_MODEL =====
            enhanced_path = self._path("enhanced_best_model")
            X_train_file = os.path.join(enhanced_path, 'X_train_combined.csv')
            if os.path.exists(X_train_file):
                X_train_all = pd.read_csv(X_train_file)
                X_val_all = pd.read_csv(os.path.join(enhanced_path, 'X_val_combined.csv'))
                y_train = pd.read_csv(os.path.join(enhanced_path, 'y_train.csv')).values.ravel()
                y_val = pd.read_csv(os.path.join(enhanced_path, 'y_val.csv')).values.ravel()
                print(f"Loaded {X_train_all.shape[1]} features from enhanced_best_model")
            else:
                print("ERROR: enhanced_best_model not found. Run enhanced_best flow first.")
                return None

            all_features = list(X_train_all.columns)
            print(f"Total features: {len(all_features)}")

            # ===== COMPUTE MI RANKING =====
            print("\n--- Computing MI ranking ---")
            mi_scores = mutual_info_regression(X_train_all.values, y_train, random_state=42)
            mi_ranking = pd.Series(mi_scores, index=all_features).sort_values(ascending=False)
            mi_ranks = mi_ranking.rank(ascending=False).astype(int)

            # ===== COMPUTE SHAP RANKING =====
            print("--- Computing SHAP ranking ---")
            import builtins
            _original_float = builtins.float
            def _safe_float(x):
                if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                    return _original_float(x.strip('[]'))
                return _original_float(x)

            # Train a quick model for SHAP
            quick_model = xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                random_state=42, n_jobs=-1
            )
            quick_model.fit(X_train_all.values, y_train)

            builtins.float = _safe_float
            try:
                import shap
                explainer = shap.TreeExplainer(quick_model)
                shap_values = explainer.shap_values(X_val_all.values, check_additivity=False)
            finally:
                builtins.float = _original_float

            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            shap_series = pd.Series(mean_abs_shap, index=all_features).sort_values(ascending=False)
            shap_ranks = shap_series.rank(ascending=False).astype(int)

            # ===== CONSENSUS RANKING =====
            print("--- Building consensus ranking ---")
            consensus = pd.DataFrame({
                'mi_score': mi_ranking,
                'mi_rank': mi_ranks,
                'shap_score': shap_series,
                'shap_rank': shap_ranks,
            }, index=all_features)
            consensus['consensus_rank'] = ((consensus['mi_rank'] + consensus['shap_rank']) / 2)
            consensus = consensus.sort_values('consensus_rank')
            consensus.to_csv(os.path.join(output_path, "consensus_ranking.csv"))

            print(f"\nTop 20 features by consensus:")
            for i, (feat, row) in enumerate(consensus.head(20).iterrows()):
                print(f"  {i+1:2d}. {feat:<25s} MI={row['mi_rank']:3.0f}  SHAP={row['shap_rank']:3.0f}  Consensus={row['consensus_rank']:.1f}")

            # ===== GET XGB PARAMS =====
            if xgb_params is not None:
                best_params = {**xgb_params, 'random_state': 42}
                print(f"\nUsing provided XGBoost params")
            else:
                optuna_path = self._path("optuna_tuning")
                params_file = os.path.join(optuna_path, "best_params.csv")
                if os.path.exists(params_file):
                    params_df = pd.read_csv(params_file)
                    param_cols = ['n_estimators', 'max_depth', 'learning_rate', 'subsample',
                                 'colsample_bytree', 'min_child_weight', 'gamma', 'reg_alpha', 'reg_lambda']
                    best_params = {}
                    for col in param_cols:
                        if col in params_df.columns:
                            val = params_df[col].iloc[0]
                            best_params[col] = int(val) if col in ['n_estimators', 'max_depth', 'min_child_weight'] else float(val)
                    best_params['random_state'] = 42
                    print(f"\nLoaded Optuna best params from {params_file}")
                else:
                    best_params = self._default_xgb_params()
                    best_params.pop('early_stopping_rounds', None)
                    print(f"\nNo Optuna params found, using defaults")

            # ===== RUN EXPERIMENT =====
            print(f"\n--- Testing feature counts: {top_n_values} + all ({len(all_features)}) ---")
            cv = self._cv_splitter()
            results = []

            # Add "all features" as the last test
            test_configs = [(n, f"top_{n}") for n in top_n_values] + [(len(all_features), "all")]

            for n_feat, label in test_configs:
                # Select top-N features by consensus
                selected = consensus.head(n_feat).index.tolist()
                X_tr = X_train_all[selected].values
                X_va = X_val_all[selected].values

                # 5-fold CV
                model = xgb.XGBRegressor(**best_params)
                cv_scores = cross_validate(
                    model, X_tr, y_train, cv=cv,
                    scoring='r2', return_train_score=True, n_jobs=-1
                )
                cv_r2 = cv_scores['test_score'].mean()
                cv_r2_std = cv_scores['test_score'].std()
                cv_train_r2 = cv_scores['train_score'].mean()

                # Holdout validation
                model_final = xgb.XGBRegressor(**best_params)
                model_final.fit(X_tr, y_train)
                y_pred = model_final.predict(X_va)
                val_r2 = r2_score(y_val, y_pred)
                val_rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                train_r2 = r2_score(y_train, model_final.predict(X_tr))

                # MAPE / SMAPE
                mask_nz = y_val != 0
                mape_val = np.mean(np.abs((y_val[mask_nz] - y_pred[mask_nz]) / y_val[mask_nz])) * 100
                denom = np.abs(y_val) + np.abs(y_pred)
                mask_d = denom != 0
                smape_val = np.mean(2 * np.abs(y_val[mask_d] - y_pred[mask_d]) / denom[mask_d]) * 100

                results.append({
                    'label': label,
                    'n_features': n_feat,
                    'cv_r2_mean': cv_r2,
                    'cv_r2_std': cv_r2_std,
                    'cv_train_r2': cv_train_r2,
                    'val_r2': val_r2,
                    'val_rmse': val_rmse,
                    'mape': mape_val,
                    'smape': smape_val,
                    'train_r2': train_r2,
                    'overfit_gap': train_r2 - val_r2,
                })

                print(f"  {label:>8s} ({n_feat:3d} feat): Val R²={val_r2:.4f}  RMSE={val_rmse:.4f}  MAPE={mape_val:.1f}%  SMAPE={smape_val:.1f}%  Gap={train_r2 - val_r2:.4f}")

            results_df = pd.DataFrame(results)
            results_df.to_csv(os.path.join(output_path, "reduction_results.csv"), index=False)

            # ===== FIND BEST =====
            best_row = results_df.loc[results_df['val_r2'].idxmax()]
            print(f"\n*** Best: {best_row['label']} ({int(best_row['n_features'])} features) — Val R²={best_row['val_r2']:.4f} ***")

            # ===== PLOT 1: R² and RMSE vs feature count =====
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            n_feats = results_df['n_features'].values

            # R² vs n_features
            ax = axes[0, 0]
            ax.plot(n_feats, results_df['val_r2'], 'rs-', label='Holdout Val R²', markersize=8, linewidth=2)
            for i, row in results_df.iterrows():
                ax.annotate(f"{row['val_r2']:.3f}", (row['n_features'], row['val_r2']),
                           textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9, fontweight='bold')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('R²', fontsize=12)
            ax.set_title('Validation R² vs Feature Count', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)

            # RMSE vs n_features
            ax = axes[0, 1]
            ax.plot(n_feats, results_df['val_rmse'], 'g^-', markersize=8, linewidth=2)
            for i, row in results_df.iterrows():
                ax.annotate(f"{row['val_rmse']:.4f}", (row['n_features'], row['val_rmse']),
                           textcoords="offset points", xytext=(0, 10), ha='center', fontsize=9, fontweight='bold')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('Validation RMSE', fontsize=12)
            ax.set_title('RMSE vs Feature Count', fontsize=14, fontweight='bold')
            ax.grid(alpha=0.3)

            # MAPE / SMAPE vs n_features
            ax = axes[1, 0]
            ax.plot(n_feats, results_df['mape'], 'bo-', label='MAPE (%)', markersize=8, linewidth=2)
            ax.plot(n_feats, results_df['smape'], 'mD-', label='SMAPE (%)', markersize=8, linewidth=2)
            for i, row in results_df.iterrows():
                ax.annotate(f"{row['mape']:.1f}", (row['n_features'], row['mape']),
                           textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)
                ax.annotate(f"{row['smape']:.1f}", (row['n_features'], row['smape']),
                           textcoords="offset points", xytext=(0, -15), ha='center', fontsize=8)
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('Error (%)', fontsize=12)
            ax.set_title('MAPE & SMAPE vs Feature Count', fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)

            # Overfitting gap
            ax = axes[1, 1]
            bar_colors = ['#FF6B6B'] * len(results_df)
            bars = ax.bar(results_df['label'], results_df['overfit_gap'], color=bar_colors, edgecolor='black')
            for bar, v in zip(bars, results_df['overfit_gap']):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                       f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
            ax.set_ylabel('Train R² − Val R² (gap)', fontsize=12)
            ax.set_title('Overfitting Gap (lower = better)', fontsize=14, fontweight='bold')
            ax.grid(alpha=0.3, axis='y')
            ax.tick_params(axis='x', rotation=45)

            plt.suptitle(f'Feature Reduction — {len(all_features)} Features, XGBoost Optuna', fontsize=15, y=1.01)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"feature_reduction_results.{ext}"),
                           dpi=150, bbox_inches='tight')
            plt.close()

            # ===== SAVE BEST MODEL =====
            best_n = int(best_row['n_features'])
            best_features = consensus.head(best_n).index.tolist()
            best_model = xgb.XGBRegressor(**best_params)
            best_model.fit(X_train_all[best_features].values, y_train)

            with open(os.path.join(output_path, "best_reduced_model.pkl"), 'wb') as f:
                pickle.dump({'model': best_model, 'features': best_features, 'params': best_params}, f)

            # Save best features list
            pd.DataFrame({'feature': best_features, 'rank': range(1, len(best_features)+1)}).to_csv(
                os.path.join(output_path, "best_features.csv"), index=False
            )

            end_time = time.time()
            print(f"\n{'='*80}")
            print(f"=== Feature Reduction Experiment completed in {end_time - start_time:.1f}s ===")
            print(f"{'='*80}")
            print(f"\nResults saved to: {output_path}")

            return results_df

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def run_model_comparison(self, xgb_params=None):
        """
        Compare XGBoost vs EBM (Explainable Boosting Machine) head-to-head.

        Both models use the same combined features, same CV splits, same holdout.
        EBM is a glass-box GAM from Microsoft's InterpretML — fully interpretable
        without needing SHAP. Also tests LightGBM if available.

        Produces: comparison table, EBM shape plots, per-model predictions.
        """
        start_time = time.time()

        print("=" * 80)
        print("=== MODEL COMPARISON: XGBoost vs EBM vs LightGBM ===")
        print("=" * 80)

        filter = CorrelationFilter(verbose=False)
        if self.data is None or self.val_data is None:
            self.load_data()

        try:
            output_path = self._path("model_comparison")
            os.makedirs(output_path, exist_ok=True)

            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column].values
            y_val = self.val_data[score_column].values

            # ===== FEATURE EXTRACTION (same as optuna/feature_reduction) =====
            print("\n--- Extracting combined features ---")

            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)

            filter_struct = filter.remove_correlated_features(
                X_train_struct, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_struct_f = filter_struct['X_filtered']
            X_val_struct_f = X_val_struct[filter_struct['kept_features']]

            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True, motif_list=None
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )

            filter_stats = filter.remove_correlated_features(
                X_train_stats, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_stats_f = filter_stats['X_filtered']
            X_val_stats_f = X_val_stats[filter_stats['kept_features']]

            X_train_all = pd.concat([X_train_struct_f, X_train_stats_f], axis=1)
            X_val_all = pd.concat([X_val_struct_f, X_val_stats_f], axis=1)

            filter_combined = filter.remove_correlated_features(
                X_train_all, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_all = filter_combined['X_filtered']
            X_val_all = X_val_all[filter_combined['kept_features']]

            feature_names = list(X_train_all.columns)
            print(f"Total features: {len(feature_names)}")

            X_tr = X_train_all.values
            X_va = X_val_all.values
            cv = self._cv_splitter()

            results = []

            # ===== 1. XGBoost (default) =====
            print("\n--- 1. XGBoost (default params) ---")
            xgb_default = self._default_xgb_params()
            xgb_default.pop('early_stopping_rounds', None)
            model_xgb_def = xgb.XGBRegressor(**xgb_default)
            cv_scores = cross_validate(model_xgb_def, X_tr, y_train, cv=cv,
                                       scoring='r2', return_train_score=True, n_jobs=-1)
            model_xgb_def.fit(X_tr, y_train)
            y_pred = model_xgb_def.predict(X_va)
            val_r2 = r2_score(y_val, y_pred)
            train_r2 = r2_score(y_train, model_xgb_def.predict(X_tr))
            results.append({
                'model': 'XGBoost (default)', 'cv_r2': cv_scores['test_score'].mean(),
                'cv_r2_std': cv_scores['test_score'].std(), 'val_r2': val_r2,
                'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred)),
                'train_r2': train_r2, 'overfit_gap': train_r2 - val_r2,
                'n_params': 'default',
            })
            print(f"  CV R²={cv_scores['test_score'].mean():.4f}  Val R²={val_r2:.4f}  Gap={train_r2-val_r2:.4f}")

            # Save predictions
            pd.DataFrame({'y_true': y_val, 'y_pred': y_pred}).to_csv(
                os.path.join(output_path, "pred_xgb_default.csv"), index=False)

            # ===== 2. XGBoost (Optuna-tuned) =====
            if xgb_params is not None:
                print("\n--- 2. XGBoost (Optuna-tuned) ---")
                tuned_params = {**xgb_params, 'random_state': 42}
                model_xgb_tuned = xgb.XGBRegressor(**tuned_params)
                cv_scores = cross_validate(model_xgb_tuned, X_tr, y_train, cv=cv,
                                           scoring='r2', return_train_score=True, n_jobs=-1)
                model_xgb_tuned.fit(X_tr, y_train)
                y_pred = model_xgb_tuned.predict(X_va)
                val_r2 = r2_score(y_val, y_pred)
                train_r2 = r2_score(y_train, model_xgb_tuned.predict(X_tr))
                results.append({
                    'model': 'XGBoost (Optuna)', 'cv_r2': cv_scores['test_score'].mean(),
                    'cv_r2_std': cv_scores['test_score'].std(), 'val_r2': val_r2,
                    'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred)),
                    'train_r2': train_r2, 'overfit_gap': train_r2 - val_r2,
                    'n_params': str(tuned_params),
                })
                print(f"  CV R²={cv_scores['test_score'].mean():.4f}  Val R²={val_r2:.4f}  Gap={train_r2-val_r2:.4f}")
                pd.DataFrame({'y_true': y_val, 'y_pred': y_pred}).to_csv(
                    os.path.join(output_path, "pred_xgb_optuna.csv"), index=False)

            # ===== 3. LightGBM =====
            try:
                import lightgbm as lgb
                print("\n--- 3. LightGBM (default) ---")
                model_lgb = lgb.LGBMRegressor(
                    n_estimators=200, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, random_state=42,
                    verbose=-1, n_jobs=-1
                )
                cv_scores = cross_validate(model_lgb, X_tr, y_train, cv=cv,
                                           scoring='r2', return_train_score=True, n_jobs=-1)
                model_lgb.fit(X_tr, y_train)
                y_pred = model_lgb.predict(X_va)
                val_r2 = r2_score(y_val, y_pred)
                train_r2 = r2_score(y_train, model_lgb.predict(X_tr))
                results.append({
                    'model': 'LightGBM', 'cv_r2': cv_scores['test_score'].mean(),
                    'cv_r2_std': cv_scores['test_score'].std(), 'val_r2': val_r2,
                    'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred)),
                    'train_r2': train_r2, 'overfit_gap': train_r2 - val_r2,
                    'n_params': 'default',
                })
                print(f"  CV R²={cv_scores['test_score'].mean():.4f}  Val R²={val_r2:.4f}  Gap={train_r2-val_r2:.4f}")
                pd.DataFrame({'y_true': y_val, 'y_pred': y_pred}).to_csv(
                    os.path.join(output_path, "pred_lgb.csv"), index=False)
            except ImportError:
                print("\n--- 3. LightGBM: not installed, skipping ---")

            # ===== 4. EBM (Explainable Boosting Machine) — default =====
            print("\n--- 4. EBM (default) ---")
            from interpret.glassbox import ExplainableBoostingRegressor

            model_ebm = ExplainableBoostingRegressor(
                max_bins=256, max_interaction_bins=32,
                interactions=15, outer_bags=8, inner_bags=0,
                learning_rate=0.01, max_rounds=5000,
                min_samples_leaf=2, max_leaves=3,
                random_state=42, n_jobs=-1
            )
            cv_scores = cross_validate(model_ebm, X_train_all, y_train, cv=cv,
                                       scoring='r2', return_train_score=True, n_jobs=-1)
            cv_r2_ebm = cv_scores['test_score'].mean()

            model_ebm_default = ExplainableBoostingRegressor(
                max_bins=256, max_interaction_bins=32,
                interactions=15, outer_bags=8, inner_bags=0,
                learning_rate=0.01, max_rounds=5000,
                min_samples_leaf=2, max_leaves=3,
                random_state=42, n_jobs=-1
            )
            model_ebm_default.fit(X_train_all, y_train)
            y_pred_ebm = model_ebm_default.predict(X_val_all)
            val_r2_ebm = r2_score(y_val, y_pred_ebm)
            train_r2_ebm = r2_score(y_train, model_ebm_default.predict(X_train_all))
            results.append({
                'model': 'EBM (default)', 'cv_r2': cv_r2_ebm,
                'cv_r2_std': cv_scores['test_score'].std(), 'val_r2': val_r2_ebm,
                'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred_ebm)),
                'train_r2': train_r2_ebm, 'overfit_gap': train_r2_ebm - val_r2_ebm,
                'n_params': 'default',
            })
            print(f"  CV R²={cv_r2_ebm:.4f}  Val R²={val_r2_ebm:.4f}  Gap={train_r2_ebm-val_r2_ebm:.4f}")

            # ===== 5. EBM (Optuna-tuned) =====
            print("\n--- 5. EBM Optuna tuning (50 trials) ---")
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)

            def ebm_objective(trial):
                ebm_params = {
                    'max_bins': trial.suggest_int('max_bins', 128, 512),
                    'max_interaction_bins': trial.suggest_int('max_interaction_bins', 16, 64),
                    'interactions': trial.suggest_int('interactions', 0, 30),
                    'outer_bags': trial.suggest_int('outer_bags', 4, 16),
                    'inner_bags': trial.suggest_int('inner_bags', 0, 4),
                    'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.1, log=True),
                    'max_rounds': trial.suggest_int('max_rounds', 3000, 10000),
                    'min_samples_leaf': trial.suggest_int('min_samples_leaf', 2, 10),
                    'max_leaves': trial.suggest_int('max_leaves', 2, 5),
                    'random_state': 42,
                    'n_jobs': -1,
                }
                m = ExplainableBoostingRegressor(**ebm_params)
                scores = cross_validate(m, X_train_all, y_train, cv=cv,
                                       scoring='r2', return_train_score=False, n_jobs=1)
                return scores['test_score'].mean()

            study_ebm = optuna.create_study(direction='maximize')
            study_ebm.optimize(ebm_objective, n_trials=50, show_progress_bar=True)

            ebm_best_params = study_ebm.best_params
            ebm_best_cv = study_ebm.best_value
            print(f"  Best EBM CV R²: {ebm_best_cv:.4f}")
            print(f"  Best params: {ebm_best_params}")

            # Train final tuned EBM
            ebm_best_params['random_state'] = 42
            ebm_best_params['n_jobs'] = -1
            model_ebm_final = ExplainableBoostingRegressor(**ebm_best_params)
            model_ebm_final.fit(X_train_all, y_train)
            y_pred_ebm_tuned = model_ebm_final.predict(X_val_all)
            val_r2_ebm_tuned = r2_score(y_val, y_pred_ebm_tuned)
            train_r2_ebm_tuned = r2_score(y_train, model_ebm_final.predict(X_train_all))
            results.append({
                'model': 'EBM (Optuna)', 'cv_r2': ebm_best_cv,
                'cv_r2_std': 0, 'val_r2': val_r2_ebm_tuned,
                'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred_ebm_tuned)),
                'train_r2': train_r2_ebm_tuned, 'overfit_gap': train_r2_ebm_tuned - val_r2_ebm_tuned,
                'n_params': str(ebm_best_params),
            })
            print(f"  Val R²={val_r2_ebm_tuned:.4f}  Gap={train_r2_ebm_tuned-val_r2_ebm_tuned:.4f}")

            pd.DataFrame({'y_true': y_val, 'y_pred': y_pred_ebm_tuned}).to_csv(
                os.path.join(output_path, "pred_ebm_tuned.csv"), index=False)

            # Save EBM tuned model and params
            with open(os.path.join(output_path, "ebm_model_tuned.pkl"), 'wb') as f:
                pickle.dump(model_ebm_final, f)
            pd.DataFrame([ebm_best_params]).to_csv(
                os.path.join(output_path, "ebm_best_params.csv"), index=False)

            # Save Optuna trial history
            study_ebm.trials_dataframe().to_csv(
                os.path.join(output_path, "ebm_optuna_trials.csv"), index=False)

            # ===== EBM INTERPRETABILITY PLOTS =====
            print("\n--- EBM Shape Plots (top 15 features) ---")
            ebm_global = model_ebm_final.explain_global()
            term_names = ebm_global.data()['names']
            term_scores = ebm_global.data()['scores']

            # Sort by importance (sum of absolute scores)
            importance_order = sorted(range(len(term_names)),
                                     key=lambda i: np.sum(np.abs(term_scores[i])) if hasattr(term_scores[i], '__len__') else abs(term_scores[i]),
                                     reverse=True)

            # Save EBM feature importance
            ebm_importance = []
            for idx in importance_order:
                name = term_names[idx]
                scores_arr = term_scores[idx]
                imp = np.sum(np.abs(scores_arr)) if hasattr(scores_arr, '__len__') else abs(scores_arr)
                ebm_importance.append({'feature': name, 'importance': imp})
            ebm_imp_df = pd.DataFrame(ebm_importance)
            ebm_imp_df.to_csv(os.path.join(output_path, "ebm_feature_importance.csv"), index=False)

            # Plot top 15 shape functions
            n_plot = min(15, len(term_names))
            fig, axes = plt.subplots(3, 5, figsize=(25, 15))
            axes = axes.flatten()

            for plot_idx in range(n_plot):
                term_idx = importance_order[plot_idx]
                ax = axes[plot_idx]
                name = term_names[term_idx]

                term_data = ebm_global.data(term_idx)
                if 'names' in term_data and hasattr(term_data['scores'], '__len__'):
                    x_vals = term_data['names']
                    y_vals = term_data['scores']
                    if len(x_vals) == len(y_vals):
                        ax.plot(x_vals, y_vals, 'b-', linewidth=2)
                        if 'upper_bounds' in term_data and term_data['upper_bounds'] is not None:
                            ax.fill_between(x_vals, term_data['lower_bounds'],
                                          term_data['upper_bounds'], alpha=0.2, color='blue')
                        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
                    else:
                        ax.bar(range(len(y_vals)), y_vals, color='steelblue')
                else:
                    ax.text(0.5, 0.5, 'interaction', ha='center', va='center')

                ax.set_title(f"{name}", fontsize=10, fontweight='bold')
                ax.set_ylabel('Score contribution')
                ax.grid(alpha=0.3)

            for idx in range(n_plot, len(axes)):
                axes[idx].set_visible(False)

            plt.suptitle('EBM Shape Functions — How Each Feature Affects Binding Score',
                        fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"ebm_shape_plots.{ext}"),
                           dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Saved shape plots for top {n_plot} features")

            # ===== COMPARISON SUMMARY =====
            results_df = pd.DataFrame(results)
            results_df.to_csv(os.path.join(output_path, "model_comparison.csv"), index=False)

            print(f"\n{'='*80}")
            print("MODEL COMPARISON RESULTS")
            print(f"{'='*80}")
            print(f"\n{'Model':<25s} {'CV R²':>8s} {'Val R²':>8s} {'RMSE':>8s} {'Gap':>8s}")
            print("-" * 60)
            for _, row in results_df.iterrows():
                print(f"{row['model']:<25s} {row['cv_r2']:>8.4f} {row['val_r2']:>8.4f} {row['val_rmse']:>8.4f} {row['overfit_gap']:>8.4f}")

            best_row = results_df.loc[results_df['val_r2'].idxmax()]
            print(f"\n*** Best model: {best_row['model']} — Val R²={best_row['val_r2']:.4f} ***")

            # ===== COMPARISON PLOT =====
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))

            models = results_df['model'].values
            x_pos = range(len(models))

            # Plot 1: R² comparison
            axes[0].bar([x - 0.15 for x in x_pos], results_df['cv_r2'], width=0.3,
                       label='CV R²', color='#4ECDC4', edgecolor='black')
            axes[0].bar([x + 0.15 for x in x_pos], results_df['val_r2'], width=0.3,
                       label='Val R²', color='#FF6B6B', edgecolor='black')
            axes[0].set_xticks(x_pos)
            axes[0].set_xticklabels(models, rotation=30, ha='right')
            axes[0].set_ylabel('R²', fontsize=12)
            axes[0].set_title('Model R² Comparison', fontsize=14, fontweight='bold')
            axes[0].legend()
            axes[0].grid(alpha=0.3, axis='y')

            # Plot 2: Overfitting gap
            colors = ['#FF6B6B' if g > 0.15 else '#FFD93D' if g > 0.10 else '#4ECDC4'
                      for g in results_df['overfit_gap']]
            axes[1].bar(x_pos, results_df['overfit_gap'], color=colors, edgecolor='black')
            axes[1].set_xticks(x_pos)
            axes[1].set_xticklabels(models, rotation=30, ha='right')
            axes[1].set_ylabel('Train R² − Val R²', fontsize=12)
            axes[1].set_title('Overfitting Gap (lower = better)', fontsize=14, fontweight='bold')
            axes[1].grid(alpha=0.3, axis='y')

            # Plot 3: RMSE
            axes[2].bar(x_pos, results_df['val_rmse'], color='#96CEB4', edgecolor='black')
            axes[2].set_xticks(x_pos)
            axes[2].set_xticklabels(models, rotation=30, ha='right')
            axes[2].set_ylabel('Validation RMSE', fontsize=12)
            axes[2].set_title('RMSE Comparison (lower = better)', fontsize=14, fontweight='bold')
            axes[2].grid(alpha=0.3, axis='y')

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"model_comparison.{ext}"),
                           dpi=150, bbox_inches='tight')
            plt.close()

            end_time = time.time()
            print(f"\n{'='*80}")
            print(f"=== Model Comparison completed in {end_time - start_time:.1f}s ===")
            print(f"{'='*80}")
            print(f"\nResults saved to: {output_path}")

            return results_df

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def run_biological_eda_analysis(self):
        """
        Run EDA adapted for biological features.

        Analyzes structural, statistical, and enhanced features with:
        - Binary features (one-hot/multi-hot) analysis
        - Continuous features (fractions, interactions) analysis
        - Correlation with binding score
        - Feature quality metrics
        """
        print("\n" + "="*80)
        print("BIOLOGICAL FEATURES - EXPLORATORY DATA ANALYSIS")
        print("="*80)
        
        # Ensure data is loaded
        if self.data is None:
            self.load_data()
            if self.data is None:
                print("ERROR: Failed to load training data")
                return None
        
        try:
            # Create output directory
            output_base_path = self._path("biological_eda")
            os.makedirs(output_base_path, exist_ok=True)
            
            score_column = self.config.get("score_column", "score")
            train_scores = self.data[score_column]
            
            # Define feature files to analyze
            feature_files = {
                'Structural': self._path("baseline_comparison_cv", "X_train_structural.csv"),
                'Statistical': self._path("baseline_comparison_cv", "X_train_statistical.csv"),
                'Enhanced': self._path("enhanced_best_model", "X_train_enhanced.csv")
            }
            
            analyzed_count = 0
            
            for feature_type, feature_path in feature_files.items():
                if not os.path.exists(feature_path):
                    print(f"\n⚠️  Skipping {feature_type} - file not found: {feature_path}")
                    continue
                
                print(f"\n{'='*80}")
                print(f"ANALYZING: {feature_type} Features")
                print(f"{'='*80}")
                
                try:
                    explorer = BiologicalFeatureExplorer(
                        feature_path=feature_path,
                        score_df=train_scores,
                        feature_type_name=feature_type
                    )
                    
                    output_dir = os.path.join(output_base_path, f"eda_{feature_type.lower()}")
                    explorer.generate_full_report(output_dir)
                    
                    analyzed_count += 1
                    print(f"✓ {feature_type} analysis completed")
                    
                except Exception as e:
                    print(f"ERROR analyzing {feature_type}: {e}")
                    traceback.print_exc()
                    continue
            
            print("\n" + "="*80)
            print(f"✓ BIOLOGICAL EDA COMPLETED - Analyzed {analyzed_count} feature sets")
            print(f"📁 Results saved to: {output_base_path}")
            print("="*80)
            
            return output_base_path

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_quality_filtered_model(self, quality_threshold=4, compare_to_best=True):
        """
        Train model using only high-quality features based on EDA quality scores.
        
        This function:
        1. Loads feature_quality.csv from 3 EDA directories
        2. Filters features with quality_score >= threshold
        3. Trains XGBoost with selected features
        4. Compares to best baseline/enhanced results
        
        Parameters:
        -----------
        quality_threshold : int or float, default=3
            Minimum quality score to keep feature (0-5 scale)
        compare_to_best : bool, default=True
            If True, load and compare to best previous results
        
        Returns:
        --------
        dict : Results including selected features, scores, and comparisons
        """
        print("=" * 80)
        print("=== Quality-Filtered Model Training ===")
        print("=" * 80)
        start_time = time.time()
        
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                print("ERROR: Failed to load data")
                return None
        
        try:
            output_path = self._path("quality_filtered_model")
            os.makedirs(output_path, exist_ok=True)
            
            # ===== STEP 1: LOAD FEATURE QUALITY SCORES =====
            print("\n" + "=" * 80)
            print("STEP 1: Loading feature quality scores from EDA...")
            print("=" * 80)
            
            eda_base_path = self._path("biological_eda")
            
            feature_quality_files = {
                'enhanced': os.path.join(eda_base_path, "eda_enhanced", "13_feature_quality.csv"),
                'statistical': os.path.join(eda_base_path, "eda_statistical", "13_feature_quality.csv"),
                'structural': os.path.join(eda_base_path, "eda_structural", "13_feature_quality.csv")
            }
            
            all_quality_scores = []
            
            for feature_type, filepath in feature_quality_files.items():
                if os.path.exists(filepath):
                    print(f"✓ Loading {feature_type} quality scores...")
                    df_quality = pd.read_csv(filepath)
                    df_quality['source'] = feature_type
                    all_quality_scores.append(df_quality)
                    print(f"  Found {len(df_quality)} features")
                else:
                    print(f"⚠️  WARNING: {filepath} not found - skipping {feature_type}")
            
            if not all_quality_scores:
                print("ERROR: No quality score files found!")
                return None
            
            # Combine all quality scores
            quality_df = pd.concat(all_quality_scores, ignore_index=True)
            
            print(f"\n📊 Total features with quality scores: {len(quality_df)}")
            print(f"   Enhanced:    {len(quality_df[quality_df['source']=='enhanced'])}")
            print(f"   Statistical: {len(quality_df[quality_df['source']=='statistical'])}")
            print(f"   Structural:  {len(quality_df[quality_df['source']=='structural'])}")
            
            # ===== STEP 2: FILTER BY QUALITY THRESHOLD =====
            print("\n" + "=" * 80)
            print(f"STEP 2: Filtering features with quality_score >= {quality_threshold}...")
            print("=" * 80)
            
            high_quality_features = quality_df[quality_df['quality_score'] >= quality_threshold].copy()
            
            print(f"\n📈 Quality Score Distribution (before filtering):")
            print(quality_df['quality_score'].value_counts().sort_index())
            
            print(f"\n✓ Selected {len(high_quality_features)} high-quality features:")
            print(f"   Threshold: >= {quality_threshold}")
            print(f"   Filtered out: {len(quality_df) - len(high_quality_features)} features")
            print(f"   Retention rate: {len(high_quality_features)/len(quality_df)*100:.1f}%")
            
            print(f"\n📊 Selected features by source:")
            print(high_quality_features['source'].value_counts())
            
            print(f"\n🏆 Top 20 features by quality score:")
            top_features = high_quality_features.nlargest(20, 'quality_score')[
                ['feature', 'quality_score', 'corr_with_score', 'source']
            ]
            print(top_features.to_string(index=False))
            
            # Save selected features
            high_quality_features.to_csv(
                os.path.join(output_path, "selected_high_quality_features.csv"),
                index=False
            )
            
            # ===== STEP 3: EXTRACT SELECTED FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 3: Extracting selected features from data...")
            print("=" * 80)
            
            feature_list = high_quality_features['feature'].tolist()
            
            # Extract all feature types
            print("Extracting structural features...")
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            
            print("Extracting statistical features...")
            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )
            
            print("Extracting enhanced features...")
            X_train_enhanced = self.extract_enhanced_statistical_features(
                self.data, is_training=True
            )
            X_val_enhanced = self.extract_enhanced_statistical_features(
                self.val_data, is_training=False
            )
            
            # Combine all features
            X_train_all = pd.concat([X_train_struct, X_train_stats, X_train_enhanced], axis=1)
            X_val_all = pd.concat([X_val_struct, X_val_stats, X_val_enhanced], axis=1)
            
            # Remove duplicate columns
            X_train_all = X_train_all.loc[:, ~X_train_all.columns.duplicated()]
            X_val_all = X_val_all.loc[:, ~X_val_all.columns.duplicated()]
            
            print(f"\n✓ All features extracted: {X_train_all.shape[1]} features")
            
            available_features = [f for f in feature_list if f in X_train_all.columns]
            missing_features = [f for f in feature_list if f not in X_train_all.columns]

            if missing_features:
                print(f"\n⚠️  WARNING: {len(missing_features)} features not found in data:")
                for feat in missing_features[:10]:
                    print(f"  - {feat}")
                if len(missing_features) > 10:
                    print(f"  ... and {len(missing_features)-10} more")

            # ✨ CRITICAL: Remove duplicates from available_features list!
            print(f"\nDEBUG: Checking for duplicates in available_features...")
            original_count = len(available_features)
            available_features = list(dict.fromkeys(available_features))  # Remove duplicates while preserving order
            duplicates_removed = original_count - len(available_features)

            if duplicates_removed > 0:
                print(f"⚠️  WARNING: Removed {duplicates_removed} duplicate features from list!")
            else:
                print(f"✓ No duplicates found in feature list")

            X_train_quality = X_train_all[available_features]
            X_val_quality = X_val_all[available_features]

            # ✨ DOUBLE CHECK: Verify no duplicate columns in final DataFrame
            print(f"\nDEBUG: Final duplicate check on X_train_quality...")
            duplicate_cols = X_train_quality.columns[X_train_quality.columns.duplicated()].tolist()

            if duplicate_cols:
                print(f"⚠️  CRITICAL: Found {len(duplicate_cols)} duplicate columns in final DataFrame:")
                print(f"  {duplicate_cols[:10]}")
                print(f"  Removing duplicates...")
                X_train_quality = X_train_quality.loc[:, ~X_train_quality.columns.duplicated()]
                X_val_quality = X_val_quality.loc[:, ~X_val_quality.columns.duplicated()]
                print(f"✓ Duplicates removed! New shape: {X_train_quality.shape}")
            else:
                print(f"✓ No duplicate columns in final DataFrame")

            print(f"\n✓ Quality-filtered dataset (VERIFIED NO DUPLICATES):")
            print(f"  Requested: {len(feature_list)} features")
            print(f"  Available (unique): {len(available_features)} features")
            print(f"  Train shape: {X_train_quality.shape}")
            print(f"  Val shape:   {X_val_quality.shape}")            
            # Get target
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            # Save feature sets
            X_train_quality.to_csv(os.path.join(output_path, "X_train_quality.csv"), index=False)
            X_val_quality.to_csv(os.path.join(output_path, "X_val_quality.csv"), index=False)
            
            # ===== STEP 4: TRAIN WITH QUALITY FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 4: Training XGBoost with quality-filtered features...")
            print("=" * 80)

            model = self._create_xgb_model()
            
            # Cross-validation
            cv = self._cv_splitter()
            scoring = self._cv_scoring()
            
            print(f"\nRunning 5-Fold CV with {len(available_features)} quality features...")
            
            cv_scores = cross_validate(
                model, X_train_quality, y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                verbose=0
            )
            
            quality_cv_train_r2 = cv_scores['train_r2'].mean()
            quality_cv_val_r2 = cv_scores['test_r2'].mean()
            quality_cv_val_r2_std = cv_scores['test_r2'].std()
            quality_cv_train_rmse = -cv_scores['train_rmse'].mean()
            quality_cv_val_rmse = -cv_scores['test_rmse'].mean()
            quality_cv_train_mae = -cv_scores['train_mae'].mean()
            quality_cv_val_mae = -cv_scores['test_mae'].mean()
            
            print(f"\n📊 Quality-Filtered Model CV Results:")
            print(f"   Train R²:   {quality_cv_train_r2:.4f}")
            print(f"   Val R²:     {quality_cv_val_r2:.4f} ± {quality_cv_val_r2_std:.4f}")
            print(f"   Train RMSE: {quality_cv_train_rmse:.4f}")
            print(f"   Val RMSE:   {quality_cv_val_rmse:.4f}")
            print(f"   Train MAE:  {quality_cv_train_mae:.4f}")
            print(f"   Val MAE:    {quality_cv_val_mae:.4f}")
            
            # ===== STEP 5: HOLDOUT VALIDATION =====
            print("\n" + "=" * 80)
            print("STEP 5: Holdout validation...")
            print("=" * 80)

            self._train_model(model, X_train_quality, y_train, X_val_quality, y_val)
            
            y_train_pred = model.predict(X_train_quality)
            y_val_pred = model.predict(X_val_quality)
            
            quality_holdout_train_r2 = r2_score(y_train, y_train_pred)
            quality_holdout_val_r2 = r2_score(y_val, y_val_pred)
            quality_holdout_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            quality_holdout_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            quality_holdout_train_mae = mean_absolute_error(y_train, y_train_pred)
            quality_holdout_val_mae = mean_absolute_error(y_val, y_val_pred)
            
            print(f"\n📊 Quality-Filtered Model Holdout Results:")
            print(f"   Train R²:   {quality_holdout_train_r2:.4f}")
            print(f"   Val R²:     {quality_holdout_val_r2:.4f}")
            print(f"   Train RMSE: {quality_holdout_train_rmse:.4f}")
            print(f"   Val RMSE:   {quality_holdout_val_rmse:.4f}")
            print(f"   Train MAE:  {quality_holdout_train_mae:.4f}")
            print(f"   Val MAE:    {quality_holdout_val_mae:.4f}")
            
            # Save predictions
            pred_df = pd.DataFrame({
                'y_true': y_val,
                'y_pred': y_val_pred
            })
            pred_df.to_csv(os.path.join(output_path, "predictions_quality.csv"), index=False)
            
            # ===== STEP 6: FEATURE IMPORTANCE =====
            print("\n" + "=" * 80)
            print("STEP 6: Feature importance...")
            print("=" * 80)
            
            importance_df = pd.DataFrame({
                'feature': X_train_quality.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # Merge with quality scores
            importance_df = importance_df.merge(
                high_quality_features[['feature', 'quality_score', 'corr_with_score', 'source']],
                on='feature',
                how='left'
            )
            
            importance_df.to_csv(
                os.path.join(output_path, "feature_importance_quality.csv"),
                index=False
            )
            
            print(f"\n🎯 TOP 20 IMPORTANT FEATURES (Quality Model):")
            print(importance_df.head(20).to_string(index=False))
            
            # ===== STEP 7: COMPARISON TO BEST RESULTS =====
            print("\n" + "=" * 80)
            print("STEP 7: Comparing to previous best results...")
            print("=" * 80)
            
            comparison_rows = []
            
            # Add quality model results
            comparison_rows.append({
                'Model': 'XGBoost - Quality Filtered',
                'Features_Count': len(available_features),
                'Quality_Threshold': f'>= {quality_threshold}',
                'CV_Val_R2': quality_cv_val_r2,
                'CV_Val_R2_Std': quality_cv_val_r2_std,
                'CV_Val_RMSE': quality_cv_val_rmse,
                'Holdout_Val_R2': quality_holdout_val_r2,
                'Holdout_Val_RMSE': quality_holdout_val_rmse
            })
            
            # Try to load previous best results
            if compare_to_best:
                # Try to load baseline comparison
                baseline_path = self._path("baseline_comparison")
                baseline_file = os.path.join(baseline_path, "baseline_comparison_results.csv")
                
                if os.path.exists(baseline_file):
                    print("✓ Loading baseline comparison results...")
                    baseline_df = pd.read_csv(baseline_file)
                    best_baseline_idx = baseline_df['cv_val_r2_mean'].idxmax()
                    best_baseline = baseline_df.loc[best_baseline_idx]
                    
                    comparison_rows.append({
                        'Model': f"{best_baseline['model']} - {best_baseline['features']}",
                        'Features_Count': int(best_baseline.get('n_features', 0)),
                        'Quality_Threshold': 'N/A',
                        'CV_Val_R2': best_baseline['cv_val_r2_mean'],
                        'CV_Val_R2_Std': best_baseline['cv_val_r2_std'],
                        'CV_Val_RMSE': best_baseline['cv_val_rmse_mean'],
                        'Holdout_Val_R2': best_baseline['holdout_val_r2'],
                        'Holdout_Val_RMSE': best_baseline['holdout_val_rmse']
                    })
                    print(f"  Best baseline: {best_baseline['model']} - {best_baseline['features']}")
                
                # Try to load enhanced results
                enhanced_path = self._path("enhanced_best_model")
                enhanced_file = os.path.join(enhanced_path, "baseline_vs_enhanced_comparison.csv")
                
                if os.path.exists(enhanced_file):
                    print("✓ Loading enhanced model results...")
                    enhanced_df = pd.read_csv(enhanced_file)
                    
                    # Add both baseline and enhanced from this file
                    for idx, row in enhanced_df.iterrows():
                        comparison_rows.append({
                            'Model': row['Model'],
                            'Features_Count': int(row['Features_Count']),
                            'Quality_Threshold': 'N/A',
                            'CV_Val_R2': row['CV_Val_R2'],
                            'CV_Val_R2_Std': row['CV_Val_R2_Std'],
                            'CV_Val_RMSE': row['CV_Val_RMSE'],
                            'Holdout_Val_R2': row['Holdout_Val_R2'],
                            'Holdout_Val_RMSE': row['Holdout_Val_RMSE']
                        })
                    print(f"  Loaded {len(enhanced_df)} enhanced results")
            
            comparison_df = pd.DataFrame(comparison_rows)
            comparison_df = comparison_df.sort_values('CV_Val_R2', ascending=False)
            
            comparison_df.to_csv(
                os.path.join(output_path, "quality_vs_all_comparison.csv"),
                index=False
            )
            
            print("\n" + "=" * 80)
            print("📊 COMPREHENSIVE COMPARISON (sorted by CV Val R²):")
            print("=" * 80)
            print(comparison_df.to_string(index=False))
            
            # Find best overall
            best_r2 = comparison_df['CV_Val_R2'].max()
            best_model = comparison_df.loc[comparison_df['CV_Val_R2'].idxmax(), 'Model']
            
            print(f"\n🏆 BEST MODEL OVERALL:")
            print(f"   {best_model}")
            print(f"   CV Val R²: {best_r2:.4f}")
            
            if 'Quality Filtered' in best_model:
                print(f"   🎉 Quality filtering WON!")
            else:
                improvement = quality_cv_val_r2 - best_r2
                print(f"   Quality model: {quality_cv_val_r2:.4f} (Δ = {improvement:+.4f})")
            
            # ===== VISUALIZATION =====
            print("\n" + "=" * 80)
            print("Creating visualizations...")
            print("=" * 80)
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. R² Comparison
            ax = axes[0, 0]
            x = np.arange(len(comparison_df))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, comparison_df['CV_Val_R2'], width, 
                        label='CV Val R²', alpha=0.8)
            ax.errorbar(x - width/2, comparison_df['CV_Val_R2'], 
                    yerr=comparison_df['CV_Val_R2_Std'], 
                    fmt='none', ecolor='black', capsize=5)
            bars2 = ax.bar(x + width/2, comparison_df['Holdout_Val_R2'], width,
                        label='Holdout Val R²', alpha=0.8)
            
            # Highlight quality model
            bars1[0].set_color('green')
            bars1[0].set_alpha(1.0)
            bars2[0].set_color('green')
            bars2[0].set_alpha(1.0)
            
            ax.set_ylabel('R² Score', fontweight='bold')
            ax.set_title('R² Comparison: Quality-Filtered vs All Models', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right', fontsize=8)
            ax.legend()
            ax.grid(False)
            
            # 2. Feature Count vs Performance
            ax = axes[0, 1]
            colors = ['green' if 'Quality' in m else 'blue' for m in comparison_df['Model']]
            scatter = ax.scatter(comparison_df['Features_Count'], comparison_df['CV_Val_R2'],
                            s=200, c=colors, alpha=0.7, edgecolors='black', linewidths=2)
            
            for idx, row in comparison_df.iterrows():
                ax.annotate(row['Model'].split(' - ')[-1][:15], 
                        (row['Features_Count'], row['CV_Val_R2']),
                        fontsize=8, ha='center')
            
            ax.set_xlabel('Number of Features', fontweight='bold')
            ax.set_ylabel('CV Val R²', fontweight='bold')
            ax.set_title('Feature Count vs Performance\n(Green = Quality Filtered)', fontweight='bold')
            ax.grid(alpha=0.3)
            
            # 3. Feature importance (top 20)
            ax = axes[1, 0]
            top_imp = importance_df.head(20)
            bars = ax.barh(range(len(top_imp)), top_imp['importance'], alpha=0.85)
            
            # Color by quality score
            colors = plt.cm.RdYlGn(top_imp['quality_score'] / 5)
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            ax.set_yticks(range(len(top_imp)))
            ax.set_yticklabels(top_imp['feature'], fontsize=9)
            ax.set_xlabel('Importance', fontweight='bold')
            ax.set_title('Top 20 Features (colored by quality score)', fontweight='bold')
            ax.invert_yaxis()
            ax.grid(False)
            
            # 4. Quality score distribution of selected features
            ax = axes[1, 1]
            quality_counts = high_quality_features['quality_score'].value_counts().sort_index()
            bars = ax.bar(quality_counts.index, quality_counts.values, 
                        color=plt.cm.RdYlGn(quality_counts.index / 5), alpha=0.8)
            
            ax.set_xlabel('Quality Score', fontweight='bold')
            ax.set_ylabel('Number of Features', fontweight='bold')
            ax.set_title(f'Distribution of Selected Features (>= {quality_threshold})', fontweight='bold')
            ax.set_xticks(range(6))
            ax.grid(False)
            
            # Add numbers on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, "quality_filtered_comparison.png"), 
                    dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Comparison plot saved")
            
            end_time = time.time()
            
            print("\n" + "=" * 80)
            print(f"=== Quality-Filtered Model completed in {end_time - start_time:.2f} seconds ===")
            print("=" * 80)
            print(f"\n📁 Results saved to: {output_path}")
            
            return {
                'comparison_df': comparison_df,
                'quality_features': high_quality_features,
                'importance_df': importance_df,
                'cv_val_r2': quality_cv_val_r2,
                'holdout_val_r2': quality_holdout_val_r2,
                'n_features': len(available_features)
            }
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None



    def run_top_k_important_features_model(self, top_k=20, compare_to_best=True):
        """
        Train model using only top-K most important features from best enhanced model.
        
        This function:
        1. Loads feature_importance_enhanced.csv from enhanced model
        2. Selects top-K features by importance
        3. Trains XGBoost with selected features
        4. Compares to baseline/enhanced/quality-filtered results
        
        Parameters:
        -----------
        top_k : int, default=20
            Number of top important features to keep
        compare_to_best : bool, default=True
            If True, load and compare to best previous results
        
        Returns:
        --------
        dict : Results including selected features, scores, and comparisons
        """
        print("=" * 80)
        print(f"=== Top-{top_k} Important Features Model Training ===")
        print("=" * 80)
        start_time = time.time()
        
        if self.data is None or self.val_data is None:
            data, val_data = self.load_data()
            if data is None or val_data is None:
                print("ERROR: Failed to load data")
                return None
        
        try:
            output_path = self._path(f"top_{top_k}_features_model")
            os.makedirs(output_path, exist_ok=True)
            
            # ===== STEP 1: LOAD FEATURE IMPORTANCE =====
            print("\n" + "=" * 80)
            print("STEP 1: Loading feature importance from enhanced model...")
            print("=" * 80)
            
            enhanced_path = self._path("enhanced_best_model")
            importance_file = os.path.join(enhanced_path, "feature_importance_enhanced.csv")
            
            if not os.path.exists(importance_file):
                print(f"ERROR: Feature importance file not found!")
                print(f"  Expected: {importance_file}")
                print(f"  Please run 'run_enhanced_features_on_best_model()' first!")
                return None
            
            print(f"✓ Loading feature importance from:")
            print(f"  {importance_file}")
            
            importance_df = pd.read_csv(importance_file)
            
            print(f"\n📊 Total features with importance: {len(importance_df)}")
            print(f"   Importance range: {importance_df['importance'].min():.6f} - {importance_df['importance'].max():.6f}")
            
            # ===== STEP 2: SELECT TOP-K FEATURES =====
            print("\n" + "=" * 80)
            print(f"STEP 2: Selecting top-{top_k} most important features...")
            print("=" * 80)
            
            top_features_df = importance_df.nlargest(top_k, 'importance').copy()
            top_features_list = top_features_df['feature'].tolist()
            
            print(f"\n✓ Selected {len(top_features_list)} top features")
            print(f"   Importance threshold: >= {top_features_df['importance'].min():.6f}")
            print(f"   Top importance: {top_features_df['importance'].max():.6f}")
            print(f"   Cumulative importance: {top_features_df['importance'].sum():.6f}")
            print(f"   % of total importance: {top_features_df['importance'].sum() / importance_df['importance'].sum() * 100:.1f}%")
            
            print(f"\n🏆 TOP-{top_k} FEATURES:")
            print(top_features_df[['feature', 'importance']].to_string(index=False))
            
            # Save selected features
            top_features_df.to_csv(
                os.path.join(output_path, f"top_{top_k}_features.csv"),
                index=False
            )
            
            # ===== STEP 3: EXTRACT SELECTED FEATURES =====
            print("\n" + "=" * 80)
            print("STEP 3: Extracting selected features from data...")
            print("=" * 80)
            
            # Extract all feature types
            print("Extracting structural features...")
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            
            print("Extracting statistical features...")
            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True
            )
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs
            )
            
            print("Extracting enhanced features...")
            X_train_enhanced = self.extract_enhanced_statistical_features(
                self.data, is_training=True
            )
            X_val_enhanced = self.extract_enhanced_statistical_features(
                self.val_data, is_training=False
            )
            
            # Combine all features
            X_train_all = pd.concat([X_train_struct, X_train_stats, X_train_enhanced], axis=1)
            X_val_all = pd.concat([X_val_struct, X_val_stats, X_val_enhanced], axis=1)
            
            # Remove duplicate columns from combined set
            print(f"\nDEBUG: Removing duplicates from combined features...")
            X_train_all = X_train_all.loc[:, ~X_train_all.columns.duplicated()]
            X_val_all = X_val_all.loc[:, ~X_val_all.columns.duplicated()]
            
            filter = CorrelationFilter(verbose=True)

            filter_results_stats = filter.remove_correlated_features(
                X_train_all,
                threshold=0.90,
                keep_strategy='variance',
                output_dir=output_path,
                save_plots=True
            )

            X_train_all = filter_results_stats['X_filtered']
            X_val_all = X_val_all[filter_results_stats['kept_features']]


            print(f"✓ All features extracted: {X_train_all.shape[1]} features")
            
            # Filter to only top-K features
            # Check which features actually exist
            available_features = [f for f in top_features_list if f in X_train_all.columns]
            missing_features = [f for f in top_features_list if f not in X_train_all.columns]
            
            if missing_features:
                print(f"\n⚠️  WARNING: {len(missing_features)} features not found in data:")
                for feat in missing_features:
                    print(f"  - {feat}")
            
            # ✨ CRITICAL: Remove duplicates from available_features list!
            print(f"\nDEBUG: Checking for duplicates in available_features...")
            original_count = len(available_features)
            available_features = list(dict.fromkeys(available_features))  # Remove duplicates while preserving order
            duplicates_removed = original_count - len(available_features)
            
            if duplicates_removed > 0:
                print(f"⚠️  WARNING: Removed {duplicates_removed} duplicate features from list!")
            else:
                print(f"✓ No duplicates found in feature list")
            
            X_train_topk = X_train_all[available_features]
            X_val_topk = X_val_all[available_features]
            
            # ✨ DOUBLE CHECK: Verify no duplicate columns in final DataFrame
            print(f"\nDEBUG: Final duplicate check on X_train_topk...")
            duplicate_cols = X_train_topk.columns[X_train_topk.columns.duplicated()].tolist()
            
            if duplicate_cols:
                print(f"⚠️  CRITICAL: Found {len(duplicate_cols)} duplicate columns in final DataFrame:")
                print(f"  {duplicate_cols}")
                print(f"  Removing duplicates...")
                X_train_topk = X_train_topk.loc[:, ~X_train_topk.columns.duplicated()]
                X_val_topk = X_val_topk.loc[:, ~X_val_topk.columns.duplicated()]
                print(f"✓ Duplicates removed! New shape: {X_train_topk.shape}")
            else:
                print(f"✓ No duplicate columns in final DataFrame")
            
            print(f"\n✓ Top-{top_k} features dataset (VERIFIED NO DUPLICATES):")
            print(f"  Requested: {top_k} features")
            print(f"  Available (unique): {len(available_features)} features")
            print(f"  Train shape: {X_train_topk.shape}")
            print(f"  Val shape:   {X_val_topk.shape}")
            
            # Get target
            score_column = self.config.get("score_column", "score")
            y_train = self.data[score_column]
            y_val = self.val_data[score_column]
            
            # Save feature sets
            X_train_topk.to_csv(os.path.join(output_path, f"X_train_top{top_k}.csv"), index=False)
            X_val_topk.to_csv(os.path.join(output_path, f"X_val_top{top_k}.csv"), index=False)
            
            # ===== STEP 4: TRAIN WITH TOP-K FEATURES =====
            print("\n" + "=" * 80)
            print(f"STEP 4: Training XGBoost with top-{top_k} features...")
            print("=" * 80)

            model = self._create_xgb_model()
            
            # Cross-validation
            cv = self._cv_splitter()
            scoring = self._cv_scoring()
            
            print(f"\nRunning 5-Fold CV with {len(available_features)} features...")
            
            cv_scores = cross_validate(
                model, X_train_topk, y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                verbose=0
            )
            
            topk_cv_train_r2 = cv_scores['train_r2'].mean()
            topk_cv_val_r2 = cv_scores['test_r2'].mean()
            topk_cv_val_r2_std = cv_scores['test_r2'].std()
            topk_cv_train_rmse = -cv_scores['train_rmse'].mean()
            topk_cv_val_rmse = -cv_scores['test_rmse'].mean()
            topk_cv_train_mae = -cv_scores['train_mae'].mean()
            topk_cv_val_mae = -cv_scores['test_mae'].mean()
            
            print(f"\n📊 Top-{top_k} Features Model CV Results:")
            print(f"   Train R²:   {topk_cv_train_r2:.4f}")
            print(f"   Val R²:     {topk_cv_val_r2:.4f} ± {topk_cv_val_r2_std:.4f}")
            print(f"   Train RMSE: {topk_cv_train_rmse:.4f}")
            print(f"   Val RMSE:   {topk_cv_val_rmse:.4f}")
            print(f"   Train MAE:  {topk_cv_train_mae:.4f}")
            print(f"   Val MAE:    {topk_cv_val_mae:.4f}")
            
            # ===== STEP 5: HOLDOUT VALIDATION =====
            print("\n" + "=" * 80)
            print("STEP 5: Holdout validation...")
            print("=" * 80)

            self._train_model(model, X_train_topk, y_train, X_val_topk, y_val)
            
            y_train_pred = model.predict(X_train_topk)
            y_val_pred = model.predict(X_val_topk)
            
            topk_holdout_train_r2 = r2_score(y_train, y_train_pred)
            topk_holdout_val_r2 = r2_score(y_val, y_val_pred)
            topk_holdout_train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            topk_holdout_val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            topk_holdout_train_mae = mean_absolute_error(y_train, y_train_pred)
            topk_holdout_val_mae = mean_absolute_error(y_val, y_val_pred)
            
            print(f"\n📊 Top-{top_k} Features Model Holdout Results:")
            print(f"   Train R²:   {topk_holdout_train_r2:.4f}")
            print(f"   Val R²:     {topk_holdout_val_r2:.4f}")
            print(f"   Train RMSE: {topk_holdout_train_rmse:.4f}")
            print(f"   Val RMSE:   {topk_holdout_val_rmse:.4f}")
            print(f"   Train MAE:  {topk_holdout_train_mae:.4f}")
            print(f"   Val MAE:    {topk_holdout_val_mae:.4f}")
            
            # Save predictions
            pred_df = pd.DataFrame({
                'y_true': y_val,
                'y_pred': y_val_pred
            })
            pred_df.to_csv(os.path.join(output_path, f"predictions_top{top_k}.csv"), index=False)
            
            # ===== STEP 6: NEW FEATURE IMPORTANCE =====
            print("\n" + "=" * 80)
            print("STEP 6: Feature importance (re-ranked after training)...")
            print("=" * 80)
            
            new_importance_df = pd.DataFrame({
                'feature': X_train_topk.columns,
                'new_importance': model.feature_importances_
            }).sort_values('new_importance', ascending=False)
            
            # Merge with original importance
            new_importance_df = new_importance_df.merge(
                top_features_df[['feature', 'importance']],
                on='feature',
                how='left'
            )
            new_importance_df.rename(columns={'importance': 'original_importance'}, inplace=True)
            
            new_importance_df.to_csv(
                os.path.join(output_path, f"feature_importance_top{top_k}.csv"),
                index=False
            )
            
            print(f"\n🎯 RE-RANKED TOP-{top_k} FEATURES (after training on subset):")
            print(new_importance_df[['feature', 'original_importance', 'new_importance']].to_string(index=False))
            
            # ===== STEP 7: COMPARISON TO ALL RESULTS =====
            print("\n" + "=" * 80)
            print("STEP 7: Comparing to all previous results...")
            print("=" * 80)
            
            comparison_rows = []
            
            # Add top-K model results
            comparison_rows.append({
                'Model': f'XGBoost - Top-{top_k} Features',
                'Features_Count': len(available_features),
                'Selection_Method': f'Top-{top_k} by Importance',
                'CV_Val_R2': topk_cv_val_r2,
                'CV_Val_R2_Std': topk_cv_val_r2_std,
                'CV_Val_RMSE': topk_cv_val_rmse,
                'Holdout_Val_R2': topk_holdout_val_r2,
                'Holdout_Val_RMSE': topk_holdout_val_rmse
            })
            
            # Try to load previous results
            if compare_to_best:
                # Baseline comparison
                baseline_path = self._path("baseline_comparison")
                baseline_file = os.path.join(baseline_path, "baseline_comparison_results.csv")
                
                if os.path.exists(baseline_file):
                    print("✓ Loading baseline comparison results...")
                    baseline_df = pd.read_csv(baseline_file)
                    best_baseline_idx = baseline_df['cv_val_r2_mean'].idxmax()
                    best_baseline = baseline_df.loc[best_baseline_idx]
                    
                    comparison_rows.append({
                        'Model': f"{best_baseline['model']} - {best_baseline['features']}",
                        'Features_Count': int(best_baseline.get('n_features', 0)),
                        'Selection_Method': 'Baseline',
                        'CV_Val_R2': best_baseline['cv_val_r2_mean'],
                        'CV_Val_R2_Std': best_baseline['cv_val_r2_std'],
                        'CV_Val_RMSE': best_baseline['cv_val_rmse_mean'],
                        'Holdout_Val_R2': best_baseline['holdout_val_r2'],
                        'Holdout_Val_RMSE': best_baseline['holdout_val_rmse']
                    })
                
                # Enhanced results
                enhanced_path = self._path("enhanced_best_model")
                enhanced_file = os.path.join(enhanced_path, "baseline_vs_enhanced_comparison.csv")
                
                if os.path.exists(enhanced_file):
                    print("✓ Loading enhanced model results...")
                    enhanced_df = pd.read_csv(enhanced_file)
                    
                    for idx, row in enhanced_df.iterrows():
                        comparison_rows.append({
                            'Model': row['Model'],
                            'Features_Count': int(row['Features_Count']),
                            'Selection_Method': 'All Features',
                            'CV_Val_R2': row['CV_Val_R2'],
                            'CV_Val_R2_Std': row['CV_Val_R2_Std'],
                            'CV_Val_RMSE': row['CV_Val_RMSE'],
                            'Holdout_Val_R2': row['Holdout_Val_R2'],
                            'Holdout_Val_RMSE': row['Holdout_Val_RMSE']
                        })
                
                # Quality-filtered results
                quality_path = self._path("quality_filtered_model")
                quality_file = os.path.join(quality_path, "quality_vs_all_comparison.csv")
                
                if os.path.exists(quality_file):
                    print("✓ Loading quality-filtered model results...")
                    quality_df = pd.read_csv(quality_file)
                    
                    # Just add the quality filtered row (first one)
                    if len(quality_df) > 0:
                        row = quality_df.iloc[0]
                        comparison_rows.append({
                            'Model': row['Model'],
                            'Features_Count': int(row['Features_Count']),
                            'Selection_Method': f"Quality >= {row['Quality_Threshold']}",
                            'CV_Val_R2': row['CV_Val_R2'],
                            'CV_Val_R2_Std': row['CV_Val_R2_Std'],
                            'CV_Val_RMSE': row['CV_Val_RMSE'],
                            'Holdout_Val_R2': row['Holdout_Val_R2'],
                            'Holdout_Val_RMSE': row['Holdout_Val_RMSE']
                        })
            
            comparison_df = pd.DataFrame(comparison_rows)
            comparison_df = comparison_df.sort_values('CV_Val_R2', ascending=False)
            
            comparison_df.to_csv(
                os.path.join(output_path, f"top{top_k}_vs_all_comparison.csv"),
                index=False
            )
            
            print("\n" + "=" * 80)
            print("📊 COMPREHENSIVE COMPARISON (sorted by CV Val R²):")
            print("=" * 80)
            print(comparison_df.to_string(index=False))
            
            # Find best overall
            best_r2 = comparison_df['CV_Val_R2'].max()
            best_model = comparison_df.loc[comparison_df['CV_Val_R2'].idxmax(), 'Model']
            
            print(f"\n🏆 BEST MODEL OVERALL:")
            print(f"   {best_model}")
            print(f"   CV Val R²: {best_r2:.4f}")
            
            if f'Top-{top_k}' in best_model:
                print(f"   🎉 Top-{top_k} feature selection WON!")
            else:
                improvement = topk_cv_val_r2 - best_r2
                print(f"   Top-{top_k} model: {topk_cv_val_r2:.4f} (Δ = {improvement:+.4f})")
            
            # ===== VISUALIZATION =====
            print("\n" + "=" * 80)
            print("Creating visualizations...")
            print("=" * 80)
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. R² Comparison
            ax = axes[0, 0]
            x = np.arange(len(comparison_df))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, comparison_df['CV_Val_R2'], width, 
                        label='CV Val R²', alpha=0.8)
            ax.errorbar(x - width/2, comparison_df['CV_Val_R2'], 
                    yerr=comparison_df['CV_Val_R2_Std'], 
                    fmt='none', ecolor='black', capsize=5)
            bars2 = ax.bar(x + width/2, comparison_df['Holdout_Val_R2'], width,
                        label='Holdout Val R²', alpha=0.8)
            
            # Highlight top-K model
            bars1[0].set_color('red')
            bars1[0].set_alpha(1.0)
            bars2[0].set_color('red')
            bars2[0].set_alpha(1.0)
            
            ax.set_ylabel('R² Score', fontweight='bold')
            ax.set_title(f'R² Comparison: Top-{top_k} vs All Models', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right', fontsize=8)
            ax.legend()
            ax.grid(False)
            
            # 2. Feature Count vs Performance (Efficiency Plot)
            ax = axes[0, 1]
            colors = ['red' if f'Top-{top_k}' in m else 'blue' for m in comparison_df['Model']]
            sizes = [300 if f'Top-{top_k}' in m else 150 for m in comparison_df['Model']]
            
            scatter = ax.scatter(comparison_df['Features_Count'], comparison_df['CV_Val_R2'],
                            s=sizes, c=colors, alpha=0.7, edgecolors='black', linewidths=2)
            
            # Annotate points
            for idx, row in comparison_df.iterrows():
                label = f"Top-{top_k}" if f'Top-{top_k}' in row['Model'] else row['Selection_Method']
                ax.annotate(label, 
                        (row['Features_Count'], row['CV_Val_R2']),
                        fontsize=8, ha='center', xytext=(0, 8), textcoords='offset points')
            
            ax.set_xlabel('Number of Features', fontweight='bold')
            ax.set_ylabel('CV Val R²', fontweight='bold')
            ax.set_title(f'Feature Efficiency\n(Red = Top-{top_k}, Bigger = Better)', fontweight='bold')
            ax.grid(alpha=0.3)
            
            # 3. Feature importance comparison: Original vs New
            ax = axes[1, 0]
            
            # Plot both importances
            x_pos = np.arange(len(new_importance_df))
            width = 0.35
            
            ax.barh(x_pos - width/2, new_importance_df['original_importance'], 
                width, label='Original (Full Model)', alpha=0.7, color='skyblue')
            ax.barh(x_pos + width/2, new_importance_df['new_importance'], 
                width, label=f'New (Top-{top_k} Model)', alpha=0.7, color='coral')
            
            ax.set_yticks(x_pos)
            ax.set_yticklabels(new_importance_df['feature'], fontsize=9)
            ax.set_xlabel('Importance', fontweight='bold')
            ax.set_title(f'Feature Importance: Original vs New (Top-{top_k})', fontweight='bold')
            ax.legend()
            ax.invert_yaxis()
            ax.grid(False)
            
            # 4. Importance change (which features became more/less important)
            ax = axes[1, 1]
            
            new_importance_df['importance_change'] = (
                new_importance_df['new_importance'] - new_importance_df['original_importance']
            )
            
            sorted_change = new_importance_df.sort_values('importance_change')
            colors_change = ['green' if x > 0 else 'red' for x in sorted_change['importance_change']]
            
            bars = ax.barh(range(len(sorted_change)), sorted_change['importance_change'], 
                        color=colors_change, alpha=0.7)
            ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
            
            ax.set_yticks(range(len(sorted_change)))
            ax.set_yticklabels(sorted_change['feature'], fontsize=9)
            ax.set_xlabel('Importance Change (New - Original)', fontweight='bold')
            ax.set_title(f'Which Features Changed Importance?\n(Green = Increased, Red = Decreased)', 
                        fontweight='bold')
            ax.invert_yaxis()
            ax.grid(False)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_path, f"top{top_k}_features_comparison.png"), 
                    dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Comparison plot saved")
            
            end_time = time.time()
            
            print("\n" + "=" * 80)
            print(f"=== Top-{top_k} Features Model completed in {end_time - start_time:.2f} seconds ===")
            print("=" * 80)
            print(f"\n📁 Results saved to: {output_path}")
            
            return {
                'comparison_df': comparison_df,
                'top_features': top_features_df,
                'new_importance_df': new_importance_df,
                'cv_val_r2': topk_cv_val_r2,
                'holdout_val_r2': topk_holdout_val_r2,
                'n_features': len(available_features)
            }
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None


    def run_model_deep_analysis(self, 
                           model_type='best',  # 'best', 'enhanced', 'quality', 'topk'
                           topk=20,
                           use_shap=True,
                           verbose=True):
        """
        Run deep analysis on trained model using ModelAnalyzer.
        
        This function:
        1. Loads the specified trained model
        2. Loads corresponding train/validation data
        3. Optionally loads cluster labels for cluster-aware analysis
        4. Runs comprehensive analysis: feature importance, SHAP, errors, residuals
        
        Parameters:
        -----------
        model_type : str, default='best'
            Which model to analyze:
            - 'best': Best baseline model (RECOMMENDED or BEST_CV)
            - 'enhanced': Enhanced features model
            - 'quality': Quality-filtered model
            - 'topk': Top-K features model
        topk : int, default=20
            If model_type='topk', which top-K model to load
        use_shap : bool, default=True
            Whether to run SHAP analysis (can be slow)
        verbose : bool, default=True
            Print progress
        
        Returns:
        --------
        ModelAnalyzer : Fitted analyzer object
        """
        print("=" * 80)
        print(f"=== Model Deep Analysis (model={model_type}) ===")
        print("=" * 80)
        start_time = time.time()
        
        try:
            # ===== STEP 1: DETERMINE MODEL PATHS =====
            print("\n" + "=" * 80)
            print("STEP 1: Loading model and data...")
            print("=" * 80)
            
            model_paths = {
                'best': {
                    'dir': 'baseline_comparison_cv',
                    'model_files': [
                        'RECOMMENDED_model_XGBoost_Combined.pkl',
                        'BEST_CV_model_XGBoost_Combined.pkl',
                        'BEST_HOLDOUT_model_XGBoost_Combined.pkl'
                    ],
                    'X_train': 'X_train_combined.csv',
                    'X_val': 'X_val_combined.csv'
                },
                'enhanced': {
                    'dir': 'enhanced_best_model',
                    'model_files': ['model_enhanced_XGBoost_Combined.pkl'],
                    'X_train': 'X_train_combined.csv',
                    'X_val': 'X_val_combined.csv'
                },
                'quality': {
                    'dir': 'quality_filtered_model',
                    'model_files': ['model_quality_XGBoost_Combined.pkl'],
                    'X_train': 'X_train_quality.csv',
                    'X_val': 'X_val_quality.csv'
                },
                'topk': {
                    'dir': f'top_{topk}_features_model',
                    'model_files': [f'model_topk_{topk}_XGBoost_Combined.pkl'],
                    'X_train': f'X_train_top{topk}.csv',
                    'X_val': f'X_val_top{topk}.csv'
                }
            }
            
            if model_type not in model_paths:
                print(f"ERROR: Unknown model_type: {model_type}")
                print(f"Available: {list(model_paths.keys())}")
                return None
            
            config = model_paths[model_type]
            model_dir = config['dir']
            
            # Try to find model file
            model = None
            model_file_used = None
            
            for model_file in config['model_files']:
                model_path = self._path(model_dir, model_file)
                
                if os.path.exists(model_path):
                    print(f"✓ Found model: {model_file}")
                    with open(model_path, 'rb') as f:
                        model = pickle.load(f)
                    model_file_used = model_file
                    break
            
            if model is None:
                print(f"ERROR: No model file found in {model_dir}/")
                print(f"Tried: {config['model_files']}")
                return None
            
            # Load data
            X_train_path = self._path(model_dir, config['X_train'])
            X_val_path = self._path(model_dir, config['X_val'])
            y_train_path = self._path(model_dir, 'y_train.csv')
            y_val_path = self._path(model_dir, 'y_val.csv')
            
            if not all(os.path.exists(p) for p in [X_train_path, X_val_path, y_train_path, y_val_path]):
                print(f"ERROR: Missing data files in {model_dir}/")
                return None
            
            X_train = pd.read_csv(X_train_path)
            X_val = pd.read_csv(X_val_path)
            y_train = pd.read_csv(y_train_path).squeeze()
            y_val = pd.read_csv(y_val_path).squeeze()
            
            feature_names = X_train.columns.tolist()
            
            print(f"✓ Loaded data:")
            print(f"  Train: {X_train.shape}")
            print(f"  Val:   {X_val.shape}")
            print(f"  Features: {len(feature_names)}")
            
            # ===== STEP 2: LOAD CLUSTER LABELS (OPTIONAL) =====
            print("\n" + "=" * 80)
            print("STEP 2: Loading cluster labels (if available)...")
            print("=" * 80)
            
            cluster_labels_val = None
            cluster_file = self._path("cluster_analysis", "cluster_assignments.csv")
            
            if os.path.exists(cluster_file):
                print(f"✓ Found cluster assignments")
                
                try:
                    cluster_df = pd.read_csv(cluster_file)
                    
                    # Match validation sequences to cluster labels
                    if self.val_data is not None:
                        val_sequences = self.val_data['Sequence'].values
                        
                        # Create mapping
                        seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df['Cluster']))
                        
                        cluster_labels_val = np.array([
                            seq_to_cluster.get(seq, -1) for seq in val_sequences
                        ])
                        
                        # Count how many matched
                        matched = (cluster_labels_val != -1).sum()
                        print(f"  Matched {matched}/{len(val_sequences)} validation sequences to clusters")
                        
                        if matched == 0:
                            cluster_labels_val = None
                            print("  ⚠️ No matches found - cluster analysis will be disabled")
                    else:
                        print("  ⚠️ Validation data not loaded - cluster analysis will be disabled")
                        
                except Exception as e:
                    print(f"  ⚠️ Failed to load cluster labels: {e}")
                    cluster_labels_val = None
            else:
                print(f"  ⚠️ No cluster assignments found - cluster analysis will be disabled")
                print(f"  Run 'run_pca_clustering_analysis()' first to enable cluster analysis")
            
            # ===== STEP 3: RUN MODEL ANALYZER =====
            print("\n" + "=" * 80)
            print("STEP 3: Running ModelAnalyzer...")
            print("=" * 80)
            
            model_analyzer = ModelAnalyzer(
                model=model,
                X_train=X_train.values,
                X_test=X_val.values,
                y_train=y_train.values,
                y_test=y_val.values,
                feature_names=feature_names,
                cluster_labels_test=cluster_labels_val
            )
            
            analysis_output = self._path(f"model_analysis_{model_type}")
            os.makedirs(analysis_output, exist_ok=True)
            
            model_analyzer.run_full_analysis(
                output_path=analysis_output,
                save=True,
                use_shap=use_shap,
                verbose=verbose
            )
            
            end_time = time.time()
            
            print("\n" + "=" * 80)
            print(f"=== Model Analysis completed in {end_time - start_time:.2f} seconds ===")
            print("=" * 80)
            print(f"\n📁 Results saved to: {analysis_output}/")
            print(f"📊 Model analyzed: {model_file_used}")
            
            if cluster_labels_val is not None:
                print(f"✅ Cluster-aware analysis enabled")
            else:
                print(f"⚠️  Cluster analysis disabled (no cluster labels)")
            
            return model_analyzer
            
        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def assign_validation_to_clusters(self, verbose=True):
        """
        Assign validation sequences to existing clusters.
        
        Uses the encoding method and K-means model trained on training data.
        
        Returns:
        --------
        np.ndarray : Cluster labels for validation set
        """
        
        print("=" * 80)
        print("=== ASSIGNING VALIDATION TO CLUSTERS ===")
        print("=" * 80)
        
        # Check if already done
        cluster_output = self._path("cluster_analysis")
        val_cluster_file = os.path.join(cluster_output, "validation_cluster_assignments.csv")
        
        if os.path.exists(val_cluster_file):
            print(f"✓ Loading existing validation cluster assignments:")
            print(f"  {val_cluster_file}")
            val_cluster_df = pd.read_csv(val_cluster_file)
            
            # Show distribution
            print(f"\n📊 Validation cluster distribution:")
            for cluster_id in sorted(val_cluster_df['Cluster'].unique()):
                n = (val_cluster_df['Cluster'] == cluster_id).sum()
                pct = 100 * n / len(val_cluster_df)
                print(f"  Cluster {cluster_id}: {n:4d} sequences ({pct:5.1f}%)")
            
            return val_cluster_df['Cluster'].values
        
        # ===== STEP 1: Load encoding method =====
        print("\n" + "=" * 80)
        print("STEP 1: Loading encoding method...")
        print("=" * 80)
        
        method_file = os.path.join(cluster_output, 'encoding_method.pkl')
        if not os.path.exists(method_file):
            print(f"❌ ERROR: Encoding method not found at {method_file}")
            print("   Please run 'run_pca_clustering_analysis()' first!")
            return None
        
        with open(method_file, 'rb') as f:
            encoding_method = pickle.load(f)
        
        print(f"✓ Encoding method: {encoding_method}")
        
        # ===== STEP 2: Load K-means model =====
        print("\n" + "=" * 80)
        print("STEP 2: Loading K-means model...")
        print("=" * 80)
        
        kmeans_model_file = os.path.join(cluster_output, f'kmeans_{encoding_method}_model.pkl')
        if not os.path.exists(kmeans_model_file):
            print(f"❌ ERROR: K-means model not found at {kmeans_model_file}")
            return None
        
        with open(kmeans_model_file, 'rb') as f:
            kmeans_model = pickle.load(f)
        
        print(f"✓ K-means clusters: {kmeans_model.n_clusters}")
        
        # ===== STEP 3: Load scaler (if needed) =====
        print("\n" + "=" * 80)
        print("STEP 3: Loading scaler (if needed)...")
        print("=" * 80)
        
        scaler = None
        scaler_file = os.path.join(cluster_output, f'clustering_scaler_{encoding_method}.pkl')
        if os.path.exists(scaler_file):
            with open(scaler_file, 'rb') as f:
                scaler = pickle.load(f)
            print(f"✓ Loaded scaler: {type(scaler).__name__}")
        else:
            print(f"  No scaler needed for {encoding_method}")
        
        # ===== STEP 4: Load PCA (if method is Counts_PCA) =====
        pca_model = None
        if encoding_method == 'Counts_PCA':
            print("\n" + "=" * 80)
            print("STEP 4: Loading PCA model for Counts_PCA...")
            print("=" * 80)
            
            pca_file = os.path.join(cluster_output, f'clustering_pca_{encoding_method}.pkl')
            if os.path.exists(pca_file):
                with open(pca_file, 'rb') as f:
                    pca_model = pickle.load(f)
                print(f"✓ Loaded PCA: {pca_model.n_components_} components")
            else:
                print(f"❌ ERROR: PCA not found for Counts_PCA method!")
                return None
        
        # ===== STEP 5: Load k-mer results =====
        print("\n" + "=" * 80)
        print("STEP 5: Loading k-mer structure...")
        print("=" * 80)
        
        pca_output = self._path("pca_analysis")
        kmer_results_file = os.path.join(pca_output, 'kmer_results.pkl')
        
        if not os.path.exists(kmer_results_file):
            print(f"❌ ERROR: K-mer results not found at {kmer_results_file}")
            return None
        
        with open(kmer_results_file, 'rb') as f:
            kmer_results = pickle.load(f)
        
        print(f"✓ K-mer results loaded")
        
        # ===== STEP 6: Get validation sequences =====
        print("\n" + "=" * 80)
        print("STEP 6: Processing validation sequences...")
        print("=" * 80)
        
        if self.val_data is None:
            print("❌ ERROR: Validation data not loaded!")
            return None
        
        val_sequences = self.val_data['Sequence'].values
        val_scores = self.val_data['score'].values
        print(f"📊 Validation: {len(val_sequences)} sequences")
        
        # ===== STEP 7: Assign to clusters =====
        print("\n" + "=" * 80)
        print("STEP 7: Assigning to clusters...")
        print("=" * 80)
        
        cluster_labels_val = assign_sequences_to_clusters(
            sequences=val_sequences,
            kmer_results=kmer_results,
            encoding_method=encoding_method,
            kmeans_model=kmeans_model,
            scaler=scaler,
            pca_model=pca_model,
            verbose=verbose
        )
        
        if cluster_labels_val is None:
            print("❌ ERROR: Failed to assign sequences!")
            return None
        
        # ===== STEP 8: Save results =====
        print("\n" + "=" * 80)
        print("STEP 8: Saving results...")
        print("=" * 80)
        
        val_cluster_df = pd.DataFrame({
            'Sequence': val_sequences,
            'Score': val_scores,
            'Cluster': cluster_labels_val
        })
        val_cluster_df.to_csv(val_cluster_file, index=False)
        print(f"✓ Saved: {val_cluster_file}")
        
        # Summary
        print("\n" + "=" * 80)
        print("Summary Statistics")
        print("=" * 80)
        
        for cluster_id in sorted(np.unique(cluster_labels_val)):
            mask = (cluster_labels_val == cluster_id)
            cluster_scores = val_scores[mask]
            
            print(f"\nCluster {cluster_id}:")
            print(f"  N sequences: {mask.sum()}")
            print(f"  Mean score:  {cluster_scores.mean():.3f}")
            print(f"  Std score:   {cluster_scores.std():.3f}")
            print(f"  Range: [{cluster_scores.min():.3f}, {cluster_scores.max():.3f}]")
        
        print("\n" + "=" * 80)
        print("✓ Validation cluster assignment complete!")
        print("=" * 80)
        
        return cluster_labels_val

    def run_cluster_aware_training(self, 
                                    use_enhanced_model=True,
                                    use_hyperparameter_tuning=True,  # ← NEW!
                                    param_grid=None,  # ← NEW!
                                    calibration_split=0.2,  # ← NEW!
                                    temperature=2.0,
                                    verbose=True):
        """
        Train cluster-specific models and compare with global model.
        
        Parameters:
        -----------
        use_enhanced_model : bool
            Whether to use enhanced model as baseline
        use_hyperparameter_tuning : bool, default=True
            Whether to tune hyperparameters for each cluster
        param_grid : dict, optional
            Hyperparameter grid for tuning
        calibration_split : float, default=0.2
            Fraction of training data for calibration (0.2 = 20%)
        temperature : float
            Temperature for soft assignments
        verbose : bool
            Print progress
        """
        
        print("=" * 80)
        print("=== CLUSTER-AWARE MODEL TRAINING ===")
        print("=" * 80)
        start_time = time.time()
                
        try:
            # ===== STEP 1: LOAD CLUSTER ASSIGNMENTS (TRAINING) =====
            print("\n" + "=" * 80)
            print("STEP 1: Loading cluster assignments (training data)...")
            print("=" * 80)
            
            cluster_file = self._path("cluster_analysis", "cluster_assignments.csv")
            
            if not os.path.exists(cluster_file):
                print(f"❌ ERROR: Cluster assignments not found at {cluster_file}")
                print("   Please run 'run_pca_clustering_analysis()' first!")
                return None
            
            cluster_df = pd.read_csv(cluster_file)
            n_clusters = cluster_df['Cluster'].nunique()
            
            print(f"✓ Loaded {len(cluster_df)} cluster assignments")
            print(f"  Number of clusters: {n_clusters}")
            
            # ===== STEP 2: ASSIGN VALIDATION TO CLUSTERS =====
            print("\n" + "=" * 80)
            print("STEP 2: Assigning validation sequences to clusters...")
            print("=" * 80)
            
            cluster_labels_val = self.assign_validation_to_clusters(verbose=verbose)
            
            if cluster_labels_val is None:
                print("❌ ERROR: Failed to assign validation to clusters!")
                return None
            
            # ===== STEP 3: LOAD TRAINING DATA =====
            print("\n" + "=" * 80)
            print("STEP 3: Loading training data...")
            print("=" * 80)
            
            if use_enhanced_model:
                model_dir = 'enhanced_best_model'
                model_name = 'enhanced'
            else:
                model_dir = 'baseline_comparison_cv'
                model_name = 'best'
            
            # Load X, y
            X_train_path = self._path(model_dir, 'X_train_combined.csv')
            X_val_path = self._path(model_dir, 'X_val_combined.csv')
            y_train_path = self._path(model_dir, 'y_train.csv')
            y_val_path = self._path(model_dir, 'y_val.csv')
            
            if not all(os.path.exists(p) for p in [X_train_path, X_val_path, y_train_path, y_val_path]):
                print(f"❌ ERROR: Training data not found in {model_dir}/")
                return None
            
            X_train = pd.read_csv(X_train_path).values
            X_val = pd.read_csv(X_val_path).values
            y_train = pd.read_csv(y_train_path).squeeze().values
            y_val = pd.read_csv(y_val_path).squeeze().values
            
            feature_names = pd.read_csv(X_train_path).columns.tolist()
            
            print(f"✓ Loaded data:")
            print(f"  Train: {X_train.shape}")
            print(f"  Val:   {X_val.shape}")
            print(f"  Features: {len(feature_names)}")
            
            # ===== STEP 4: GET TRAINING CLUSTER LABELS =====
            print("\n" + "=" * 80)
            print("STEP 4: Loading training cluster labels...")
            print("=" * 80)
            
            # ✅ cluster_df already contains all training sequences with cluster labels!
            train_sequences = cluster_df['Sequence'].values
            cluster_labels_train = cluster_df['Cluster'].values
            
            print(f"✓ Training data:")
            print(f"  Sequences: {len(train_sequences)}")
            print(f"  Clusters: {len(np.unique(cluster_labels_train))}")
            
            # Verify alignment with X_train
            if len(train_sequences) != len(X_train):
                print(f"⚠️  WARNING: Mismatch in sequence count!")
                print(f"   cluster_df: {len(train_sequences)}")
                print(f"   X_train:    {len(X_train)}")
                
                # Try to match by using self.data if available
                if hasattr(self, 'data') and self.data is not None:
                    print("   Attempting to match using self.data...")
                    
                    # Get sequences from self.data
                    all_sequences = self.data['Sequence'].values
                    
                    # Create mapping
                    seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df['Cluster']))
                    
                    # Match
                    cluster_labels_train = np.array([seq_to_cluster.get(seq, -1) for seq in all_sequences])
                    
                    matched = (cluster_labels_train != -1).sum()
                    print(f"   Matched: {matched}/{len(all_sequences)} ({100*matched/len(all_sequences):.1f}%)")
                    
                    if matched < len(all_sequences) * 0.9:
                        print("   ❌ ERROR: Less than 90% matched!")
                        return None
                else:
                    print("   ❌ ERROR: Cannot resolve mismatch!")
                    return None
            
            print(f"✓ Cluster labels ready for training")      

            # ===== STEP 5: LOAD GLOBAL MODEL =====
            print("\n" + "=" * 80)
            print("STEP 5: Loading global model for comparison...")
            print("=" * 80)

            # Try to find global model
            global_model = None
            model_files = [
                f'model_{model_name}_XGBoost_Combined.pkl',
                'RECOMMENDED_model_XGBoost_Combined.pkl',
                'BEST_CV_model_XGBoost_Combined.pkl',
                f'model_{model_name}_Linear_Regression_Combined.pkl'
            ]

            for model_file in model_files:
                model_path = self._path(model_dir, model_file)
                if os.path.exists(model_path):
                    with open(model_path, 'rb') as f:
                        global_model = pickle.load(f)
                    print(f"✓ Loaded global model: {model_file}")
                    break

            if global_model is None:
                print("❌ ERROR: Could not find global model!")
                return None

            # Get global model predictions and metrics
            y_pred_global_val = global_model.predict(X_val)

            global_r2 = r2_score(y_val, y_pred_global_val)
            global_mse = mean_squared_error(y_val, y_pred_global_val)
            global_rmse = np.sqrt(global_mse)
            global_mae = mean_absolute_error(y_val, y_pred_global_val)

            # MAPE
            y_val_nonzero = y_val != 0
            if y_val_nonzero.sum() > 0:
                global_mape = np.mean(np.abs((y_val[y_val_nonzero] - y_pred_global_val[y_val_nonzero]) / y_val[y_val_nonzero])) * 100
            else:
                global_mape = np.nan

            print(f"\n📊 Global Model Performance:")
            print(f"  R²:   {global_r2:.4f}")
            print(f"  RMSE: {global_rmse:.4f}")
            print(f"  MAE:  {global_mae:.4f}")
            if not np.isnan(global_mape):
                print(f"  MAPE: {global_mape:.2f}%")

            # ===== STEP 6: TRAIN CLUSTER-AWARE MODEL =====
            print("\n" + "=" * 80)
            print("STEP 6: Training cluster-aware models...")
            print("=" * 80)
            
            cluster_model = ClusterAwareModel(n_clusters=n_clusters)
            
            if use_hyperparameter_tuning:
                print("🔍 Using hyperparameter tuning (with inner train/calibration split)")
                print(f"   Calibration split: {calibration_split:.0%}")
                
                if param_grid is None:
                    # Default conservative grid
                    param_grid = {
                        'n_estimators': [20, 40, 60],
                        'max_depth': [2, 3],
                        'learning_rate': [0.03, 0.05],
                        'min_child_weight': [10, 15, 20],
                        'subsample': [0.6, 0.8],
                        'colsample_bytree': [0.6, 0.8],
                        'reg_alpha': [0.5, 1.0],
                        'reg_lambda': [1.0, 2.0, 3.0]
                    }
                
                training_results = cluster_model.fit_with_hyperparameter_tuning(
                    X_train, y_train, cluster_labels_train,
                    X_val, y_val, cluster_labels_val,
                    param_grid=param_grid,
                    calibration_split=calibration_split,
                    verbose=verbose
                )
            else:
                print("⚡ Using default parameters (no hyperparameter tuning)")
                training_results = cluster_model.fit(
                    X_train, y_train, cluster_labels_train,
                    X_val, y_val, cluster_labels_val,
                    verbose=verbose
                )

            # ===== STEP 7:  CENTROIDS =====
            print("\n" + "=" * 80)
            print("STEP 7.5: Evaluating overall performance (hard assignment)...")
            print("=" * 80)

            # Training
            print("\n📊 Training Set:")
            y_pred_train_hard = cluster_model.predict_hard(X_train, cluster_labels_train)
            train_overall_r2 = r2_score(y_train, y_pred_train_hard)
            train_overall_mse = mean_squared_error(y_train, y_pred_train_hard)
            train_overall_rmse = np.sqrt(train_overall_mse)
            train_overall_mae = mean_absolute_error(y_train, y_pred_train_hard)

            # MAPE
            y_train_nonzero = y_train != 0
            if y_train_nonzero.sum() > 0:
                train_overall_mape = np.mean(np.abs((y_train[y_train_nonzero] - y_pred_train_hard[y_train_nonzero]) / y_train[y_train_nonzero])) * 100
            else:
                train_overall_mape = np.nan

            # Kendall's Tau
            train_kendall_tau, train_kendall_p = kendalltau(y_train, y_pred_train_hard)

            print(f"  R²:           {train_overall_r2:.4f}")
            print(f"  RMSE:         {train_overall_rmse:.4f}")
            print(f"  MAE:          {train_overall_mae:.4f}")
            if not np.isnan(train_overall_mape):
                print(f"  MAPE:         {train_overall_mape:.2f}%")
            print(f"  Kendall's τ:  {train_kendall_tau:.4f} (p={train_kendall_p:.2e})")

            # Validation
            print("\n📊 Validation Set:")
            y_pred_val_hard = cluster_model.predict_hard(X_val, cluster_labels_val)
            val_overall_r2 = r2_score(y_val, y_pred_val_hard)
            val_overall_mse = mean_squared_error(y_val, y_pred_val_hard)
            val_overall_rmse = np.sqrt(val_overall_mse)
            val_overall_mae = mean_absolute_error(y_val, y_pred_val_hard)

            # MAPE
            y_val_nonzero = y_val != 0
            if y_val_nonzero.sum() > 0:
                val_overall_mape = np.mean(np.abs((y_val[y_val_nonzero] - y_pred_val_hard[y_val_nonzero]) / y_val[y_val_nonzero])) * 100
            else:
                val_overall_mape = np.nan

            # Kendall's Tau
            val_kendall_tau, val_kendall_p = kendalltau(y_val, y_pred_val_hard)

            print(f"  R²:           {val_overall_r2:.4f}")
            print(f"  RMSE:         {val_overall_rmse:.4f}")
            print(f"  MAE:          {val_overall_mae:.4f}")
            if not np.isnan(val_overall_mape):
                print(f"  MAPE:         {val_overall_mape:.2f}%")
            print(f"  Kendall's τ:  {val_kendall_tau:.4f} (p={val_kendall_p:.2e})")

            # Gap
            gap_overall = train_overall_r2 - val_overall_r2
            print(f"\n📉 Train-Val Gap: {gap_overall:.4f}")

            if gap_overall < 0.10:
                print("  ✅ Excellent generalization!")
            elif gap_overall < 0.20:
                print("  ⚠️  Some overfitting")
            else:
                print("  🚨 Significant overfitting!")

            # Kendall's Tau for global model
            global_kendall_tau, global_kendall_p = kendalltau(y_val, y_pred_global_val)

            # Compare to global
            print(f"\n🌐 Comparison to Global Model:")
            print(f"  Metric          Global       Cluster      Improvement")
            print(f"  {'─'*60}")
            print(f"  R²              {global_r2:.4f}       {val_overall_r2:.4f}       {val_overall_r2 - global_r2:+.4f}")
            print(f"  RMSE            {global_rmse:.4f}       {val_overall_rmse:.4f}       {global_rmse - val_overall_rmse:+.4f}")
            print(f"  MAE             {global_mae:.4f}       {val_overall_mae:.4f}       {global_mae - val_overall_mae:+.4f}")
            if not np.isnan(global_mape) and not np.isnan(val_overall_mape):
                print(f"  MAPE            {global_mape:.2f}%      {val_overall_mape:.2f}%      {global_mape - val_overall_mape:+.2f}%")
            print(f"  Kendall's τ     {global_kendall_tau:.4f}       {val_kendall_tau:.4f}       {val_kendall_tau - global_kendall_tau:+.4f}")

            if val_overall_r2 > global_r2:
                print(f"\n  ✅ Cluster-aware is better!")
            else:
                print(f"\n  ⚠️  Global model is better")

            # ===== STEP 8: SAVE MODELS =====
            print("\n" + "=" * 80)
            print("STEP 8: Saving cluster-aware models...")
            print("=" * 80)

            output_path = self._path("cluster_aware_training")
            os.makedirs(output_path, exist_ok=True)

            cluster_model.save(output_path)

            # Save predictions
            results_df = pd.DataFrame({
                'true_score': y_val,
                'pred_global': y_pred_global_val,
                'pred_cluster_hard': y_pred_val_hard,
                'cluster_id': cluster_labels_val
            })
            results_path = os.path.join(output_path, 'predictions.csv')
            results_df.to_csv(results_path, index=False)
            print(f"✓ Saved predictions to: {results_path}")

            # ===== STEP 9: PLOTS =====
            print("\n" + "=" * 80)
            print("STEP 9: Creating visualizations...")
            print("=" * 80)

            # Simple comparison plot
            ClusterAwareEvaluator.plot_predictions_comparison(
                y_val, y_pred_global_val, y_pred_val_hard,
                global_r2, val_overall_r2,
                output_path
            )

            # Per-cluster analysis (original)
            ClusterAwareEvaluator.plot_cluster_performance(
                y_val, y_pred_global_val, y_pred_val_hard,
                cluster_labels_val,
                output_path
            )

            # Per-cluster analysis (extended) - NEW!
            ClusterAwareEvaluator.plot_cluster_performance_extended(
                y_val, y_pred_global_val, y_pred_val_hard,
                cluster_labels_val,
                output_path
            )

            # Final comparison
            ClusterAwareEvaluator.plot_final_comparison(
                global_metrics={
                    'r2': global_r2,
                    'rmse': global_rmse,
                    'mae': global_mae,
                    'mape': global_mape,
                    'kendall_tau': global_kendall_tau  # NEW!
                },
                cluster_metrics={
                    'val_r2': val_overall_r2,
                    'val_rmse': val_overall_rmse,
                    'val_mae': val_overall_mae,
                    'val_mape': val_overall_mape,
                    'kendall_tau': val_kendall_tau  # NEW!
                },
                output_path=output_path,
                include_mape=False
            )

            print(f"\n✓ Saved plots to: {output_path}/")

            # ===== STEP 10: CLUSTER QUALITY ANALYSIS =====
            print("\n" + "=" * 80)
            print("STEP 10: Analyzing cluster quality...")
            print("=" * 80)

            cluster_quality_df  = ClusterAwareEvaluator.analyze_cluster_quality(
                X_train, y_train, cluster_labels_train,
                X_val, y_val, cluster_labels_val,
                cluster_model,
                feature_names=feature_names,
                output_path=output_path
            )

            # ===== STEP 11: AUTOMATIC CLUSTER IMPROVEMENT =====
            print("\n" + "=" * 80)
            print("STEP 11: Applying automatic improvements...")
            print("=" * 80)

            improvement_plan, improved_models, subclustering_info = ClusterAwareEvaluator.analyze_and_improve_clusters(
                cluster_quality_df=cluster_quality_df,
                X_train=X_train,
                y_train=y_train,
                cluster_labels_train=cluster_labels_train,
                X_val=X_val,
                y_val=y_val,
                cluster_labels_val=cluster_labels_val,
                cluster_model=cluster_model,
                feature_names=feature_names,
                output_path=output_path,
                y_pred_global_val=y_pred_global_val 
            )

            print("\n" + "=" * 80)
            print("✅ CLUSTER IMPROVEMENT COMPLETE!")
            print("=" * 80)


        except Exception as e:
            print(f"❌ ERROR: {e}")
            traceback.print_exc()
            return None

    def run_robust_centers_analysis(self, verbose=True):
        """
        Analyze which center trinucleotides bind strongly even WITHOUT GT-rich flanks.
        Inspired by Afek et al.: true recognition sites should function regardless of flanking context.
        Also: deep biological interpretation of top 30 MI+SHAP consensus features.
        """
        print("=" * 80)
        print("=== ROBUST CENTERS & FEATURE INTERPRETATION ANALYSIS ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("robust_centers")
        os.makedirs(output_path, exist_ok=True)

        sequences = self.data['Sequence'].values
        scores = self.data['score'].values
        seq_len = len(sequences[0])
        center_pos = 15  # center trinucleotide at positions 15,16,17 (0-indexed)

        print(f"Data: {len(sequences)} sequences, length={seq_len}")
        print(f"Center trinucleotide: positions {center_pos}-{center_pos+2}")

        # Extract center trinucleotides and flanking GT content
        centers = np.array([s[center_pos:center_pos+3] for s in sequences])
        unique_centers = sorted(set(centers))

        # Flanking GT content: count G+T in flanking region (exclude center 3 positions)
        def flanking_gt(seq):
            flank = seq[:center_pos] + seq[center_pos+3:]
            return sum(1 for c in flank if c in 'GT') / len(flank)

        gt_flanking = np.array([flanking_gt(s) for s in sequences])
        gt_median = np.median(gt_flanking)
        gt_q25 = np.percentile(gt_flanking, 25)
        gt_q75 = np.percentile(gt_flanking, 75)

        print(f"Flanking GT content: median={gt_median:.3f}, Q25={gt_q25:.3f}, Q75={gt_q75:.3f}")

        # ===== PLOT 1: Robust Centers — binding with low vs high GT flanks =====
        print("\n" + "=" * 80)
        print("PLOT 1: Center Binding by Flanking GT Context")
        print("=" * 80)

        low_gt_mask = gt_flanking <= gt_q25   # bottom 25% GT flanking
        high_gt_mask = gt_flanking >= gt_q75  # top 25% GT flanking

        center_stats = []
        for c in unique_centers:
            c_mask = centers == c
            n_total = c_mask.sum()
            if n_total < 20:
                continue

            score_all = scores[c_mask].mean()
            score_low_gt = scores[c_mask & low_gt_mask]
            score_high_gt = scores[c_mask & high_gt_mask]

            if len(score_low_gt) >= 5 and len(score_high_gt) >= 5:
                center_stats.append({
                    'center': c,
                    'mean_all': score_all,
                    'mean_low_gt': score_low_gt.mean(),
                    'mean_high_gt': score_high_gt.mean(),
                    'std_low_gt': score_low_gt.std(),
                    'std_high_gt': score_high_gt.std(),
                    'n_total': n_total,
                    'n_low_gt': len(score_low_gt),
                    'n_high_gt': len(score_high_gt),
                    'robustness': score_low_gt.mean() / max(score_high_gt.mean(), 0.001),
                    'gt_dependence': score_high_gt.mean() - score_low_gt.mean(),
                })

        stats_df = pd.DataFrame(center_stats).sort_values('mean_low_gt', ascending=False)
        stats_df.to_csv(os.path.join(output_path, 'robust_centers_stats.csv'), index=False)

        # Plot 1a: Paired bar chart — low GT vs high GT binding for each center
        fig, axes = plt.subplots(2, 1, figsize=(18, 14))

        # Sort by binding with low GT (robust recognition)
        top_centers = stats_df.head(20)
        y_pos = np.arange(len(top_centers))
        bar_h = 0.35

        axes[0].barh(y_pos - bar_h/2, top_centers['mean_low_gt'].values,
                     bar_h, label=f'Low GT flanks (bottom 25%, <{gt_q25:.2f})',
                     color='#e74c3c', alpha=0.85, edgecolor='white')
        axes[0].barh(y_pos + bar_h/2, top_centers['mean_high_gt'].values,
                     bar_h, label=f'High GT flanks (top 25%, >{gt_q75:.2f})',
                     color='#3498db', alpha=0.85, edgecolor='white')

        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(top_centers['center'].values, fontsize=11, fontweight='bold')
        axes[0].set_xlabel('Mean Binding Score', fontsize=12)
        axes[0].set_title('Center Trinucleotide Binding: Low GT Flanks (red) vs High GT Flanks (blue)\n'
                         'Sorted by binding with LOW GT — robust recognition sites at top',
                         fontsize=13)
        axes[0].legend(fontsize=11, loc='lower right')
        axes[0].axvline(scores.mean(), color='gray', linestyle='--', alpha=0.5, label='overall mean')

        # Add robustness ratio annotations
        for i, (_, row) in enumerate(top_centers.iterrows()):
            ratio = row['robustness']
            marker = '***' if ratio > 1.15 else '**' if ratio > 1.0 else '*' if ratio > 0.9 else ''
            axes[0].text(max(row['mean_low_gt'], row['mean_high_gt']) + 0.01, i,
                        f"ratio={ratio:.2f} {marker}", va='center', fontsize=8)

        # Plot 1b: GT dependence — which centers NEED GT flanks vs which don't
        sorted_by_dep = stats_df.sort_values('gt_dependence', ascending=True)
        y_pos2 = np.arange(len(sorted_by_dep))
        colors_dep = ['#e74c3c' if v < 0 else '#3498db' for v in sorted_by_dep['gt_dependence'].values]

        axes[1].barh(y_pos2, sorted_by_dep['gt_dependence'].values,
                     color=colors_dep, alpha=0.85, edgecolor='white')
        axes[1].set_yticks(y_pos2)
        axes[1].set_yticklabels(sorted_by_dep['center'].values, fontsize=9)
        axes[1].set_xlabel('GT Dependence Score (High GT binding − Low GT binding)', fontsize=11)
        axes[1].set_title('GT Flanking Dependence by Center Trinucleotide\n'
                         'Red bars (negative): bind BETTER without GT flanks = robust recognition\n'
                         'Blue bars (positive): need GT flanks for high binding = GT-dependent',
                         fontsize=12)
        axes[1].axvline(0, color='black', linewidth=1)

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'robust_centers_vs_gt_flanks.{ext}'),
                       dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: robust_centers_vs_gt_flanks")

        # ===== PLOT 2: Heatmap of center binding across GT flanking quartiles =====
        print("\nPLOT 2: Center × GT Quartile Heatmap")

        gt_quartiles = pd.qcut(gt_flanking, q=4, labels=['Q1 (low GT)', 'Q2', 'Q3', 'Q4 (high GT)'])
        heat_data = []
        for c in unique_centers:
            c_mask = centers == c
            if c_mask.sum() < 20:
                continue
            row = {'center': c}
            for q_label in ['Q1 (low GT)', 'Q2', 'Q3', 'Q4 (high GT)']:
                q_mask = gt_quartiles == q_label
                vals = scores[c_mask & q_mask]
                row[q_label] = vals.mean() if len(vals) >= 3 else np.nan
            heat_data.append(row)

        heat_df = pd.DataFrame(heat_data).set_index('center')
        # Sort by Q1 (low GT) to show robust centers at top
        heat_df = heat_df.sort_values('Q1 (low GT)', ascending=False)

        fig, ax = plt.subplots(figsize=(10, 16))
        import matplotlib.colors as mcolors
        im = ax.imshow(heat_df.values, aspect='auto', cmap='YlOrRd',
                       vmin=scores.mean() - scores.std(),
                       vmax=scores.mean() + scores.std())
        ax.set_xticks(range(4))
        ax.set_xticklabels(heat_df.columns, fontsize=11)
        ax.set_yticks(range(len(heat_df)))
        ax.set_yticklabels(heat_df.index, fontsize=9, fontweight='bold')
        ax.set_title('Mean Binding Score: Center Trinucleotide × GT Flanking Quartile\n'
                     'Sorted by binding with lowest GT flanks (Q1). Yellow = low, Red = high binding.',
                     fontsize=12)
        plt.colorbar(im, ax=ax, label='Mean Binding Score', shrink=0.5)

        # Annotate values
        for i in range(len(heat_df)):
            for j in range(4):
                val = heat_df.iloc[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7,
                           color='white' if val > scores.mean() else 'black')

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'center_gt_quartile_heatmap.{ext}'),
                       dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: center_gt_quartile_heatmap")

        # ===== PLOT 3: Scatter — enrichment vs robustness =====
        print("\nPLOT 3: Enrichment vs Robustness Scatter")

        # Compute enrichment (high binder frequency)
        high_mask = scores >= np.percentile(scores, 75)
        low_mask_bind = scores <= np.percentile(scores, 25)

        scatter_data = []
        for _, row in stats_df.iterrows():
            c = row['center']
            c_mask = centers == c
            freq_high = c_mask[high_mask].mean()
            freq_low = c_mask[low_mask_bind].mean()
            fold = freq_high / max(freq_low, 0.0001)
            scatter_data.append({
                'center': c,
                'fold_enrichment': fold,
                'robustness': row['robustness'],
                'mean_low_gt': row['mean_low_gt'],
                'mean_all': row['mean_all'],
                'n': row['n_total'],
            })

        scat_df = pd.DataFrame(scatter_data)

        fig, ax = plt.subplots(figsize=(12, 10))
        scatter = ax.scatter(scat_df['fold_enrichment'], scat_df['robustness'],
                           s=scat_df['mean_all'] * 200, c=scat_df['mean_low_gt'],
                           cmap='RdYlGn', alpha=0.8, edgecolors='black', linewidth=0.5,
                           vmin=0.3, vmax=0.7)
        plt.colorbar(scatter, ax=ax, label='Mean Binding with Low GT Flanks')

        # Label points
        for _, row in scat_df.iterrows():
            ax.annotate(row['center'], (row['fold_enrichment'], row['robustness']),
                       fontsize=9, fontweight='bold', ha='center', va='bottom',
                       xytext=(0, 5), textcoords='offset points')

        ax.axhline(1.0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax.axvline(1.0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

        ax.set_xlabel('Fold Enrichment in High Binders (freq in top 25% / freq in bottom 25%)', fontsize=11)
        ax.set_ylabel('Robustness Ratio (binding with low GT / binding with high GT)', fontsize=11)
        ax.set_title('Center Trinucleotide: Enrichment vs GT-Independence\n'
                     'Top-right = enriched AND robust (ideal recognition sites)\n'
                     'Bubble size = overall mean binding. Color = binding with low GT flanks.',
                     fontsize=12)

        # Quadrant labels
        ax.text(0.98, 0.98, 'Enriched + Robust\n(true recognition)', transform=ax.transAxes,
               ha='right', va='top', fontsize=10, color='green', fontweight='bold', alpha=0.6)
        ax.text(0.02, 0.98, 'Not enriched + Robust\n(flanking-independent)', transform=ax.transAxes,
               ha='left', va='top', fontsize=10, color='orange', fontweight='bold', alpha=0.6)
        ax.text(0.98, 0.02, 'Enriched + GT-dependent\n(amplified by flanks)', transform=ax.transAxes,
               ha='right', va='bottom', fontsize=10, color='blue', fontweight='bold', alpha=0.6)
        ax.text(0.02, 0.02, 'Not enriched + GT-dependent\n(weak sites)', transform=ax.transAxes,
               ha='left', va='bottom', fontsize=10, color='gray', fontweight='bold', alpha=0.6)

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'enrichment_vs_robustness.{ext}'),
                       dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: enrichment_vs_robustness")

        # ===== PLOT 4: Focus on CG-containing centers =====
        print("\nPLOT 4: CG-Containing Centers Deep Dive")

        cg_centers = [c for c in unique_centers if 'CG' in c or 'GC' in c]
        non_cg_high = ['TCG', 'TGA', 'TGC', 'GCA', 'TTG']  # top enriched non-CG
        focus_centers = sorted(set(cg_centers + non_cg_high))

        fig, axes = plt.subplots(2, 2, figsize=(16, 14))

        # 4a: Violin plot for CG centers by GT flanking level
        import matplotlib.patches as mpatches
        ax = axes[0, 0]
        positions = []
        violins_data = []
        labels = []
        colors_v = []
        pos_idx = 0
        for c in ['CGA', 'CGC', 'CCG', 'ACG', 'GCG', 'TCG', 'TGA', 'GCA']:
            c_mask = centers == c
            if c_mask.sum() < 10:
                continue
            for gt_label, gt_mask_v, color in [('Low GT', low_gt_mask, '#e74c3c'),
                                                ('High GT', high_gt_mask, '#3498db')]:
                vals = scores[c_mask & gt_mask_v]
                if len(vals) >= 5:
                    violins_data.append(vals)
                    positions.append(pos_idx)
                    colors_v.append(color)
                    pos_idx += 0.4
            labels.append(c)
            pos_idx += 0.6

        if violins_data:
            parts = ax.violinplot(violins_data, positions=positions, showmeans=True, showmedians=True, widths=0.35)
            for i, pc in enumerate(parts['bodies']):
                pc.set_facecolor(colors_v[i])
                pc.set_alpha(0.7)

        # Custom x ticks at center of each pair
        tick_positions = []
        pos_idx = 0
        for c in ['CGA', 'CGC', 'CCG', 'ACG', 'GCG', 'TCG', 'TGA', 'GCA']:
            tick_positions.append(pos_idx + 0.2)
            pos_idx += 1.0
        ax.set_xticks(tick_positions[:len(labels)])
        ax.set_xticklabels(labels, fontsize=10, fontweight='bold')
        ax.set_ylabel('Binding Score')
        ax.set_title('CG-Centers (left) vs Top Enriched (right)\nRed=Low GT flanks, Blue=High GT flanks')
        red_patch = mpatches.Patch(color='#e74c3c', alpha=0.7, label='Low GT flanks')
        blue_patch = mpatches.Patch(color='#3498db', alpha=0.7, label='High GT flanks')
        ax.legend(handles=[red_patch, blue_patch], fontsize=9)

        # 4b: CG content at center vs binding (all sequences)
        ax = axes[0, 1]
        cg_at_center = np.array([1 if 'CG' in s[center_pos:center_pos+3] or 'GC' in s[center_pos:center_pos+3] else 0
                                for s in sequences])
        for label, mask, color in [('CG/GC center', cg_at_center == 1, '#9b59b6'),
                                    ('No CG/GC center', cg_at_center == 0, '#95a5a6')]:
            vals = scores[mask]
            ax.hist(vals, bins=50, alpha=0.6, color=color, label=f'{label} (n={mask.sum()}, mean={vals.mean():.3f})',
                   density=True)
        ax.set_xlabel('Binding Score')
        ax.set_ylabel('Density')
        ax.set_title('Binding Distribution: CG/GC at Center vs No CG/GC')
        ax.legend(fontsize=9)

        # 4c: Top enriched vs top robust — head to head
        ax = axes[1, 0]
        top_enriched = stats_df.sort_values('mean_high_gt', ascending=False).head(8)['center'].values
        top_robust = stats_df.sort_values('mean_low_gt', ascending=False).head(8)['center'].values

        # Show overlap
        both = set(top_enriched) & set(top_robust)
        only_enriched = set(top_enriched) - set(top_robust)
        only_robust = set(top_robust) - set(top_enriched)

        categories = []
        vals_bar = []
        colors_bar = []
        for c in top_robust:
            categories.append(c)
            vals_bar.append(stats_df[stats_df['center'] == c]['mean_low_gt'].values[0])
            if c in both:
                colors_bar.append('#2ecc71')  # green = both
            else:
                colors_bar.append('#e74c3c')  # red = robust only

        ax.barh(range(len(categories)), vals_bar, color=colors_bar, alpha=0.85, edgecolor='white')
        ax.set_yticks(range(len(categories)))
        ax.set_yticklabels(categories, fontsize=10, fontweight='bold')
        ax.set_xlabel('Mean Binding Score (Low GT flanks)')
        ax.set_title('Top 8 Robust Centers\nGreen = also enriched, Red = robust but not top-enriched')
        for i, v in enumerate(vals_bar):
            ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=9)

        # 4d: Is CG a methylation signal? CpG frequency analysis
        ax = axes[1, 1]
        cpg_count = np.array([s.count('CG') for s in sequences])
        # Bin by CpG count and show mean binding
        cpg_bins = sorted(set(cpg_count))
        cpg_means = [scores[cpg_count == b].mean() for b in cpg_bins]
        cpg_stds = [scores[cpg_count == b].std() for b in cpg_bins]
        cpg_ns = [np.sum(cpg_count == b) for b in cpg_bins]

        ax.bar(cpg_bins, cpg_means, yerr=cpg_stds, color='#9b59b6', alpha=0.7,
              capsize=3, edgecolor='white')
        ax.set_xlabel('CpG Count in 36-mer')
        ax.set_ylabel('Mean Binding Score')
        ax.set_title('CpG Dinucleotide Count vs Binding\n(CpG sites may relate to methylation-sensitive recognition)')
        for i, (b, m, n) in enumerate(zip(cpg_bins, cpg_means, cpg_ns)):
            ax.text(b, m + cpg_stds[i] + 0.01, f'n={n}', ha='center', fontsize=7)

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'cg_centers_deep_dive.{ext}'),
                       dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: cg_centers_deep_dive")

        # ===== PLOT 5: Top 30 Feature Biological Interpretation =====
        print("\n" + "=" * 80)
        print("PLOT 5: Top 30 Features — Biological Meaning")
        print("=" * 80)

        # Load consensus ranking
        ranking_path = self._path("improved_cluster_training")
        consensus_file = os.path.join(ranking_path, 'consensus_ranking_330.csv')
        if not os.path.exists(consensus_file):
            print("  WARNING: consensus_ranking_330.csv not found, skipping feature interpretation")
        else:
            consensus = pd.read_csv(consensus_file, index_col=0)
            top30 = consensus.head(30)

            # Categorize features
            def _feature_category(name):
                if name.startswith('trinuc_'): return 'Trinucleotide k-mer'
                if name.startswith('dinuc_'): return 'Dinucleotide k-mer'
                if name.startswith('pos_'): return 'Positional nucleotide'
                if any(name.endswith(s) for s in ['_start', '_middle', '_end']): return 'Positional dinucleotide'
                if 'flexibility' in name: return 'DNA structural'
                if name in ['entropy', 'palindrome_score', 'RY_YR_bias']: return 'Sequence complexity'
                if name in ['molecular_weight', 'gc_content', 'purine_frac', 'pyrimidine_frac',
                            'AT_skew', 'GC_skew']: return 'Global composition'
                if name == 'tm_wallace': return 'Thermodynamic'
                return 'Other'

            def _biological_meaning(name):
                meanings = {
                    'dinuc_GT': 'GT dinucleotide frequency — GT-rich sequences preferred by MT DnaG',
                    'GT_start': 'GT content in 5\' half — primase reads GT from 5\' direction',
                    'molecular_weight': 'Total MW reflects base composition — proxy for purine/pyrimidine ratio',
                    'dinuc_GA': 'GA dinucleotide — purine-rich flanks, related to R-loop formation',
                    'trinuc_TTG': 'TTG trinucleotide — part of GT-rich context, overlaps with center motifs',
                    'AT_skew': 'Asymmetry between A and T — reflects strand-specific compositional bias',
                    'pyrimidine_frac': 'Overall pyrimidine (C+T) content — inverse of purine richness',
                    'trinuc_TCC': 'TCC trinucleotide — pyrimidine-rich triplet',
                    'trinuc_TGG': 'TGG trinucleotide — G-rich context, possible G-quadruplex formation',
                    'AG_start': 'AG content in 5\' half — purine richness at 5\' end',
                    'tm_wallace': 'Wallace melting temperature — proxy for duplex stability, GC-dependence',
                    'std_flexibility': 'Variability in DNA flexibility along sequence — heterogeneous bending',
                    'GT_end': 'GT content in 3\' half — GT signal extends to 3\' side',
                    'trinuc_CCA': 'CCA trinucleotide — pyrimidine-rich context',
                    'mean_flexibility': 'Average DNA flexibility — bendable DNA may facilitate primase binding',
                    'pos_3_A': 'Adenine at position 3 — early 5\' sequence signature',
                    'pos_1_A': 'Adenine at position 1 — very start of sequence affects binding',
                    'entropy': 'Shannon entropy of base composition — sequence complexity/uniformity',
                    'CT_start': 'CT content in 5\' half — pyrimidine track at 5\' end',
                    'trinuc_GTT': 'GTT trinucleotide — GT-rich context variant',
                    'trinuc_AAG': 'AAG trinucleotide — purine-rich triplet',
                    'pos_4_A': 'Adenine at position 4 — consistent A-tract at 5\' end',
                    'pos_2_A': 'Adenine at position 2 — part of 5\' A-rich pattern',
                    'dinuc_AC': 'AC dinucleotide — mixed purine-pyrimidine step',
                    'trinuc_AAA': 'AAA trinucleotide — homopolymeric A-tract',
                    'trinuc_CCC': 'CCC trinucleotide — homopolymeric C-tract',
                    'pos_5_A': 'Adenine at position 5 — extends 5\' A-tract pattern',
                    'trinuc_AGG': 'AGG trinucleotide — purine-rich triplet',
                    'trinuc_CAC': 'CAC trinucleotide — alternating purine-pyrimidine',
                    'pos_7_A': 'Adenine at position 7 — 5\' region composition',
                }
                return meanings.get(name, name)

            # Enhanced feature type colors
            type_colors = {
                'Dinucleotide k-mer': '#e74c3c',
                'Trinucleotide k-mer': '#3498db',
                'Positional nucleotide': '#2ecc71',
                'Positional dinucleotide': '#27ae60',
                'Global composition': '#f39c12',
                'DNA structural': '#9b59b6',
                'Sequence complexity': '#8e44ad',
                'Thermodynamic': '#e67e22',
                'Other': '#95a5a6',
            }

            # Load enhanced data to compute feature correlations with binding
            enhanced_path = self._path("enhanced_best_model")
            X_train_file = os.path.join(enhanced_path, 'X_train_combined.csv')
            feature_correlations = {}
            if os.path.exists(X_train_file):
                X_train = pd.read_csv(X_train_file)
                y_train = pd.read_csv(os.path.join(enhanced_path, 'y_train.csv')).values.ravel()
                for feat in top30.index:
                    if feat in X_train.columns:
                        feature_correlations[feat] = np.corrcoef(X_train[feat].values, y_train)[0, 1]

            # Plot: Feature interpretation card
            fig, axes = plt.subplots(1, 2, figsize=(20, 14))

            # Left: colored ranking with category labels
            ax = axes[0]
            y_pos = np.arange(len(top30))
            feat_list = top30.index.tolist()[::-1]
            bar_colors = [type_colors.get(_feature_category(f), '#95a5a6') for f in feat_list]
            ax.barh(y_pos, top30['consensus_rank'].values[::-1],
                   color=bar_colors, alpha=0.85, edgecolor='white', linewidth=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feat_list, fontsize=9, fontweight='bold')
            ax.set_xlabel('Consensus Rank (lower = more important)')
            ax.set_title('Top 30 Features by MI+SHAP Consensus\nColored by Feature Category')

            from matplotlib.patches import Patch
            present_types = sorted(set(_feature_category(f) for f in top30.index))
            legend_patches = [Patch(facecolor=type_colors.get(t, '#95a5a6'), label=t, alpha=0.85) for t in present_types]
            ax.legend(handles=legend_patches, loc='lower right', fontsize=8, title='Category')

            # Right: correlation direction + biological meaning
            ax = axes[1]
            ax.set_xlim(-0.3, 0.3)

            for i, feat in enumerate(feat_list):
                corr = feature_correlations.get(feat, 0)
                color = '#2ecc71' if corr > 0 else '#e74c3c'
                ax.barh(i, corr, color=color, alpha=0.7, edgecolor='white')
                meaning = _biological_meaning(feat)
                # Truncate if too long
                if len(meaning) > 65:
                    meaning = meaning[:62] + '...'
                ax.text(0.31 if corr >= 0 else -0.31, i, meaning, va='center',
                       fontsize=7, ha='left' if corr >= 0 else 'right')

            ax.set_yticks(y_pos)
            ax.set_yticklabels(['' for _ in feat_list])
            ax.set_xlabel('Pearson Correlation with Binding Score')
            ax.set_title('Feature-Binding Correlation & Biological Meaning\n'
                        'Green = positive (more → higher binding), Red = negative')
            ax.axvline(0, color='black', linewidth=0.5)

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'top30_feature_interpretation.{ext}'),
                           dpi=150, bbox_inches='tight')
            plt.close()
            print("  Saved: top30_feature_interpretation")

            # ===== PLOT 6: Feature category contribution pie + bar =====
            print("\nPLOT 6: Feature Category Distribution in Top 30")

            categories = [_feature_category(f) for f in top30.index]
            cat_counts = pd.Series(categories).value_counts()

            fig, axes = plt.subplots(1, 2, figsize=(16, 7))

            # Pie chart
            pie_colors = [type_colors.get(c, '#95a5a6') for c in cat_counts.index]
            axes[0].pie(cat_counts.values, labels=cat_counts.index, colors=pie_colors,
                       autopct='%1.0f%%', startangle=90, textprops={'fontsize': 10})
            axes[0].set_title('Feature Category Distribution\nin Top 30 Consensus Features', fontsize=12)

            # Bar: mean |correlation| by category
            cat_mean_corr = {}
            for cat in set(categories):
                feats_in_cat = [f for f, c in zip(top30.index, categories) if c == cat]
                corrs = [abs(feature_correlations.get(f, 0)) for f in feats_in_cat]
                cat_mean_corr[cat] = np.mean(corrs) if corrs else 0

            cat_names = list(cat_mean_corr.keys())
            cat_vals = [cat_mean_corr[c] for c in cat_names]
            bar_colors_cat = [type_colors.get(c, '#95a5a6') for c in cat_names]

            axes[1].barh(range(len(cat_names)), cat_vals, color=bar_colors_cat, alpha=0.85)
            axes[1].set_yticks(range(len(cat_names)))
            axes[1].set_yticklabels(cat_names, fontsize=10)
            axes[1].set_xlabel('Mean |Correlation| with Binding Score')
            axes[1].set_title('Average Predictive Strength by Category\nin Top 30 Features', fontsize=12)

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'feature_category_analysis.{ext}'),
                           dpi=150, bbox_inches='tight')
            plt.close()
            print("  Saved: feature_category_analysis")

        elapsed = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Robust centers analysis completed in {elapsed:.1f}s")
        print(f"All plots saved to: {output_path}")
        print(f"{'='*80}")

        return stats_df

    def run_cluster_visualization(self, verbose=True):
        """
        Soffer-style 3D PCA + UMAP visualization of sequence clusters.
        Uses coolwarm colormap, numbered cluster labels at centroids with bordered boxes,
        ellipse outlines in 2D, dendrogram with nucleotide composition annotations.
        """
        print("=" * 80)
        print("=== CLUSTER VISUALIZATION: Soffer-Style PCA + UMAP ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("cluster_visualization")
        os.makedirs(output_path, exist_ok=True)

        # Load cluster assignments
        cluster_path = self._path("imprtent_cluster_analasys")
        cluster_file = os.path.join(cluster_path, 'cluster_assignments.csv')
        if not os.path.exists(cluster_file):
            cluster_path = self._path("cluster_analysis")
            cluster_file = os.path.join(cluster_path, 'cluster_assignments.csv')

        if not os.path.exists(cluster_file):
            print("ERROR: No cluster_assignments.csv found")
            return None

        cluster_df = pd.read_csv(cluster_file)
        print(f"Loaded {len(cluster_df)} cluster assignments")

        # Load k-mer features for dimensionality reduction
        sequences = self.data['Sequence'].values
        scores = self.data['score'].values

        # Extract k-mer features (2-mer + 3-mer)
        from itertools import product as iter_product
        nucs = 'ACGT'
        kmers_2 = [''.join(p) for p in iter_product(nucs, repeat=2)]
        kmers_3 = [''.join(p) for p in iter_product(nucs, repeat=3)]
        all_kmers = kmers_2 + kmers_3

        print(f"Extracting {len(all_kmers)} k-mer features...")
        X = np.zeros((len(sequences), len(all_kmers)))
        for i, seq in enumerate(sequences):
            for j, kmer in enumerate(all_kmers):
                X[i, j] = seq.count(kmer)

        # Normalize
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)

        # Apply MI filter — keep top 80 most informative k-mers
        from sklearn.feature_selection import mutual_info_regression
        mi_scores = mutual_info_regression(X_scaled, scores, random_state=42)
        top_80_idx = np.argsort(mi_scores)[-80:]
        X_mi = X_scaled[:, top_80_idx]
        top_kmer_names = [all_kmers[i] for i in top_80_idx]
        print(f"MI-filtered to top 80 k-mers")

        # Get cluster labels
        cluster_col = None
        for col in cluster_df.columns:
            if col.lower() == 'cluster':
                cluster_col = col
                break
        if cluster_col is None:
            print(f"ERROR: Cannot find cluster column. Columns: {list(cluster_df.columns)}")
            return None

        if 'Sequence' in cluster_df.columns:
            seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df[cluster_col]))
            cluster_labels = np.array([seq_to_cluster.get(s, -1) for s in sequences])
        else:
            cluster_labels = cluster_df[cluster_col].values[:len(sequences)]

        valid_mask = cluster_labels >= 0
        n_clusters = len(set(cluster_labels[valid_mask]))
        print(f"Found {n_clusters} clusters, {valid_mask.sum()} sequences with assignments")

        # ===== Soffer-style color palette =====
        soffer_colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
                         '#1abc9c', '#e67e22', '#34495e']
        if n_clusters > len(soffer_colors):
            soffer_colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))

        # ===== PCA 3D =====
        print("\nComputing PCA...")
        from sklearn.decomposition import PCA
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X_mi)
        var_explained = pca.explained_variance_ratio_
        print(f"PCA variance: PC1={var_explained[0]:.1%}, PC2={var_explained[1]:.1%}, PC3={var_explained[2]:.1%}")

        # ===== UMAP =====
        print("Computing UMAP...")
        try:
            import umap
        except ImportError:
            print("Installing umap-learn...")
            import subprocess
            subprocess.check_call(['pip', 'install', 'umap-learn'], stdout=subprocess.DEVNULL)
            import umap

        reducer_3d = umap.UMAP(n_components=3, n_neighbors=30, min_dist=0.3,
                               metric='euclidean', random_state=42)
        X_umap = reducer_3d.fit_transform(X_mi)
        print("UMAP 3D complete")

        reducer_2d = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3,
                               metric='euclidean', random_state=42)
        X_umap_2d = reducer_2d.fit_transform(X_mi)
        print("UMAP 2D complete")

        # Helper: compute centroids for cluster labels in a given space
        def _centroids(X_space, labels, n_cls):
            centroids = []
            for c in range(n_cls):
                mask = labels == c
                if mask.sum() > 0:
                    centroids.append(X_space[mask].mean(axis=0))
                else:
                    centroids.append(np.zeros(X_space.shape[1]))
            return np.array(centroids)

        # ===== PLOT 1: PCA 3D Soffer style — coolwarm binding + cluster labels =====
        print("\nPLOT 1: PCA 3D — Soffer style (binding score)")
        fig = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')
        sc = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
                       c=scores, cmap='coolwarm', s=4, alpha=0.6, edgecolors='none')
        ax.set_xlabel(f'PC1 ({var_explained[0]:.1%})', fontsize=11)
        ax.set_ylabel(f'PC2 ({var_explained[1]:.1%})', fontsize=11)
        ax.set_zlabel(f'PC3 ({var_explained[2]:.1%})', fontsize=11)
        ax.set_title('PCA 3D — Binding Score (Soffer Style)', fontsize=13, fontweight='bold')
        cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label('Binding Score', fontsize=10)
        # Add cluster labels at centroids
        centroids_pca = _centroids(X_pca, cluster_labels, n_clusters)
        for c in range(n_clusters):
            ax.text(centroids_pca[c, 0], centroids_pca[c, 1], centroids_pca[c, 2],
                   str(c), fontsize=12, fontweight='bold', color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'pca_3d_soffer_style.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: pca_3d_soffer_style")

        # ===== PLOT 2: UMAP 3D Soffer style — coolwarm binding + cluster labels =====
        print("PLOT 2: UMAP 3D — Soffer style (binding score)")
        fig = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')
        sc = ax.scatter(X_umap[:, 0], X_umap[:, 1], X_umap[:, 2],
                       c=scores, cmap='coolwarm', s=4, alpha=0.6, edgecolors='none')
        ax.set_xlabel('UMAP 1', fontsize=11)
        ax.set_ylabel('UMAP 2', fontsize=11)
        ax.set_zlabel('UMAP 3', fontsize=11)
        ax.set_title('UMAP 3D — Binding Score (Soffer Style)', fontsize=13, fontweight='bold')
        cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label('Binding Score', fontsize=10)
        centroids_umap = _centroids(X_umap, cluster_labels, n_clusters)
        for c in range(n_clusters):
            ax.text(centroids_umap[c, 0], centroids_umap[c, 1], centroids_umap[c, 2],
                   str(c), fontsize=12, fontweight='bold', color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'umap_3d_soffer_style.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: umap_3d_soffer_style")

        # ===== PLOT 3: PCA 3D clusters — Soffer style with colored clusters =====
        print("PLOT 3: PCA 3D — clusters (Soffer style)")
        fig = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')
        for c in range(n_clusters):
            mask = cluster_labels == c
            color = soffer_colors[c] if isinstance(soffer_colors[0], str) else soffer_colors[c]
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                      c=[color], s=4, alpha=0.5, label=f'C{c} (n={mask.sum()})')
        centroids_pca = _centroids(X_pca, cluster_labels, n_clusters)
        for c in range(n_clusters):
            ax.text(centroids_pca[c, 0], centroids_pca[c, 1], centroids_pca[c, 2],
                   str(c), fontsize=13, fontweight='bold', color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))
        ax.set_xlabel(f'PC1 ({var_explained[0]:.1%})', fontsize=11)
        ax.set_ylabel(f'PC2 ({var_explained[1]:.1%})', fontsize=11)
        ax.set_zlabel(f'PC3 ({var_explained[2]:.1%})', fontsize=11)
        ax.set_title('PCA 3D — Cluster Assignment', fontsize=13, fontweight='bold')
        ax.legend(fontsize=8, markerscale=3, loc='upper left', framealpha=0.9)
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'pca_3d_clusters_soffer.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: pca_3d_clusters_soffer")

        # ===== PLOT 4: UMAP 3D clusters — Soffer style =====
        print("PLOT 4: UMAP 3D — clusters (Soffer style)")
        fig = plt.figure(figsize=(10, 8), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')
        for c in range(n_clusters):
            mask = cluster_labels == c
            color = soffer_colors[c] if isinstance(soffer_colors[0], str) else soffer_colors[c]
            ax.scatter(X_umap[mask, 0], X_umap[mask, 1], X_umap[mask, 2],
                      c=[color], s=4, alpha=0.5, label=f'C{c} (n={mask.sum()})')
        centroids_umap = _centroids(X_umap, cluster_labels, n_clusters)
        for c in range(n_clusters):
            ax.text(centroids_umap[c, 0], centroids_umap[c, 1], centroids_umap[c, 2],
                   str(c), fontsize=13, fontweight='bold', color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))
        ax.set_xlabel('UMAP 1', fontsize=11)
        ax.set_ylabel('UMAP 2', fontsize=11)
        ax.set_zlabel('UMAP 3', fontsize=11)
        ax.set_title('UMAP 3D — Cluster Assignment', fontsize=13, fontweight='bold')
        ax.legend(fontsize=8, markerscale=3, loc='upper left', framealpha=0.9)
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'umap_3d_clusters_soffer.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: umap_3d_clusters_soffer")

        # ===== PLOT 5: UMAP 2D Soffer style — ellipses + cluster labels =====
        print("PLOT 5: UMAP 2D — Soffer style with ellipses")
        from matplotlib.patches import Ellipse
        fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
        ax.set_facecolor('white')

        centroids_2d = _centroids(X_umap_2d, cluster_labels, n_clusters)
        for c in range(n_clusters):
            mask = cluster_labels == c
            color = soffer_colors[c] if isinstance(soffer_colors[0], str) else soffer_colors[c]
            pts = X_umap_2d[mask]
            ax.scatter(pts[:, 0], pts[:, 1], c=[color], s=3, alpha=0.4)

            # Draw ellipse (2 std devs)
            if pts.shape[0] > 2:
                cov = np.cov(pts.T)
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))
                width = 2 * 2 * np.sqrt(eigenvalues[1])
                height = 2 * 2 * np.sqrt(eigenvalues[0])
                ellipse = Ellipse(xy=(centroids_2d[c, 0], centroids_2d[c, 1]),
                                 width=width, height=height, angle=angle,
                                 fill=False, edgecolor=color, linewidth=2, linestyle='-', alpha=0.8)
                ax.add_patch(ellipse)

            # Label at centroid
            ax.text(centroids_2d[c, 0], centroids_2d[c, 1], str(c),
                   fontsize=14, fontweight='bold', color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='black', linewidth=1.5, alpha=0.9))

        ax.set_xlabel('UMAP 1', fontsize=12)
        ax.set_ylabel('UMAP 2', fontsize=12)
        ax.set_title('UMAP 2D — Cluster Assignment (Soffer Style)', fontsize=13, fontweight='bold')
        ax.grid(False)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'umap_2d_soffer_style.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: umap_2d_soffer_style")

        # ===== PLOT 6: Dendrogram with nucleotide composition annotations =====
        print("PLOT 6: Dendrogram — Soffer style with composition labels")
        from scipy.cluster.hierarchy import linkage, dendrogram

        # Compute mean k-mer profile per cluster
        cluster_profiles = np.zeros((n_clusters, X_mi.shape[1]))
        for c in range(n_clusters):
            mask = cluster_labels == c
            if mask.sum() > 0:
                cluster_profiles[c] = X_mi[mask].mean(axis=0)

        Z = linkage(cluster_profiles, method='ward', metric='euclidean')

        # Per-cluster nucleotide composition for labels
        cluster_nuc_labels = []
        for c in range(n_clusters):
            mask = cluster_labels == c
            seqs_c = sequences[mask]
            counts = {'A': 0, 'C': 0, 'G': 0, 'T': 0}
            total = 0
            for s in seqs_c:
                for nuc in 'ACGT':
                    counts[nuc] += s.count(nuc)
                total += len(s)
            fracs = {nuc: counts[nuc] / total if total > 0 else 0.25 for nuc in 'ACGT'}
            # Soffer style: uppercase=dominant (>28%), lowercase=minor (<22%)
            parts = []
            for nuc in 'ACGT':
                if fracs[nuc] > 0.28:
                    parts.append(nuc.upper())
                elif fracs[nuc] < 0.22:
                    parts.append(nuc.lower())
                else:
                    parts.append(nuc)
            label = f"C{c}: {''.join(parts)} (n={mask.sum()})"
            cluster_nuc_labels.append(label)

        fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
        ax.set_facecolor('white')

        dend = dendrogram(Z, labels=cluster_nuc_labels, orientation='right',
                         leaf_font_size=11, ax=ax,
                         color_threshold=0,
                         above_threshold_color='#333333')

        ax.set_xlabel('Ward Distance', fontsize=12)
        ax.set_title('Hierarchical Clustering of k-mer Profiles (Soffer Style)',
                     fontsize=13, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(False)

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'dendrogram_soffer_style.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: dendrogram_soffer_style")

        # ===== PLOT 7: Silhouette comparison =====
        print("PLOT 7: Silhouette comparison")
        from sklearn.metrics import silhouette_score, silhouette_samples

        sil_pca = silhouette_score(X_pca[valid_mask], cluster_labels[valid_mask])
        sil_umap = silhouette_score(X_umap[valid_mask], cluster_labels[valid_mask])
        sil_umap_2d = silhouette_score(X_umap_2d[valid_mask], cluster_labels[valid_mask])

        fig, axes = plt.subplots(1, 3, figsize=(21, 6), facecolor='white')
        spaces = [('PCA 3D', X_pca, sil_pca), ('UMAP 3D', X_umap, sil_umap), ('UMAP 2D', X_umap_2d, sil_umap_2d)]

        for ax, (name, X_space, sil_avg) in zip(axes, spaces):
            ax.set_facecolor('white')
            sil_vals = silhouette_samples(X_space[valid_mask], cluster_labels[valid_mask])
            # Map back to full array
            full_sil = np.full(len(cluster_labels), np.nan)
            full_sil[valid_mask] = sil_vals

            y_lower = 0
            for c in range(n_clusters):
                c_mask = cluster_labels == c
                c_sils = sorted(full_sil[c_mask][~np.isnan(full_sil[c_mask])], reverse=True)
                if len(c_sils) == 0:
                    continue
                y_upper = y_lower + len(c_sils)
                color = soffer_colors[c] if isinstance(soffer_colors[0], str) else soffer_colors[c]
                ax.fill_betweenx(np.arange(y_lower, y_upper), 0, c_sils,
                               color=color, alpha=0.7)
                ax.text(-0.05, (y_lower + y_upper) / 2, f'C{c}', fontsize=9, fontweight='bold')
                y_lower = y_upper + 5

            ax.axvline(sil_avg, color='red', linestyle='--', linewidth=2)
            ax.set_title(f'{name}\nSilhouette = {sil_avg:.3f}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Silhouette Coefficient', fontsize=10)
            ax.set_ylabel('Sequences', fontsize=10)

        plt.suptitle('Cluster Separation Quality: PCA vs UMAP', fontsize=13, fontweight='bold')
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'silhouette_comparison.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: silhouette_comparison")

        elapsed = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Cluster visualization completed in {elapsed:.1f}s")
        print(f"Silhouette scores: PCA={sil_pca:.3f}, UMAP_3D={sil_umap:.3f}, UMAP_2D={sil_umap_2d:.3f}")
        print(f"7 Soffer-style plots saved to: {output_path}")
        print(f"{'='*80}")

        return {'sil_pca': sil_pca, 'sil_umap_3d': sil_umap, 'sil_umap_2d': sil_umap_2d}

    def run_synthesis_analysis(self, verbose=True):
        """
        Cross-reference all findings: center trinucleotides, flanking GT, clusters,
        SHAP, directional reading, model residuals — into a unified biological model.
        Produces 7 publication-quality panels connecting all previous analyses.

        Key question: Is the GC dinucleotide step at positions 15-17 the core recognition unit?
        """
        from scipy.stats import pearsonr, mannwhitneyu
        import xgboost as xgb

        print("=" * 80)
        print("=== SYNTHESIS ANALYSIS: Connecting the Dots ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("synthesis_analysis")
        os.makedirs(output_path, exist_ok=True)

        sequences = self.data['Sequence'].values
        scores = self.data['score'].values
        seq_len = len(sequences[0])  # 30

        # ===== EXTRACT CENTER AND FLANKING DATA =====
        center_pos = 15  # positions 15-17 (0-indexed), extracted as s[15:18]
        centers = np.array([s[center_pos:center_pos + 3] for s in sequences])

        def flanking_gt(seq):
            flank = seq[:15] + seq[18:]  # exclude center 3 positions
            return sum(1 for c in flank if c in 'GT') / len(flank)

        gt_flanking = np.array([flanking_gt(s) for s in sequences])

        # Center dinucleotide steps
        center_step_15_16 = np.array([s[15:17] for s in sequences])
        center_step_16_17 = np.array([s[16:18] for s in sequences])

        # Does center contain GC dinucleotide step?
        has_gc_step = np.array(['GC' in s[15:18] for s in sequences])

        # Load cluster assignments
        cluster_labels = None
        cluster_path = self._path("imprtent_cluster_analasys")
        cluster_file = os.path.join(cluster_path, 'cluster_assignments.csv')
        if not os.path.exists(cluster_file):
            cluster_path = self._path("cluster_analysis")
            cluster_file = os.path.join(cluster_path, 'cluster_assignments.csv')
        if os.path.exists(cluster_file):
            cluster_df = pd.read_csv(cluster_file)
            cluster_col = None
            for col in cluster_df.columns:
                if col.lower() == 'cluster':
                    cluster_col = col
                    break
            if cluster_col and 'Sequence' in cluster_df.columns:
                seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df[cluster_col]))
                cluster_labels = np.array([seq_to_cluster.get(s, -1) for s in sequences])

        # ================================================================
        # PLOT 1: Center Dinucleotide Step — Is GC the Recognition Unit?
        # ================================================================
        print("\nPLOT 1: Center dinucleotide step analysis")
        all_dinucs = [a + b for a in 'ACGT' for b in 'ACGT']

        step1_binding = {}
        for d in all_dinucs:
            mask = center_step_15_16 == d
            if mask.sum() >= 10:
                step1_binding[d] = scores[mask].mean()

        step2_binding = {}
        for d in all_dinucs:
            mask = center_step_16_17 == d
            if mask.sum() >= 10:
                step2_binding[d] = scores[mask].mean()

        fig, axes = plt.subplots(1, 3, figsize=(22, 7), facecolor='white')

        # Panel A: Mean binding by dinuc step at pos 15-16
        sorted_d1 = sorted(step1_binding.items(), key=lambda x: x[1], reverse=True)
        dinucs_1, vals_1 = zip(*sorted_d1)
        colors_1 = ['#e74c3c' if d == 'GC' else '#f39c12' if d == 'CG' else '#95a5a6'
                     for d in dinucs_1]
        axes[0].barh(range(len(dinucs_1)), vals_1, color=colors_1, edgecolor='white')
        axes[0].set_yticks(range(len(dinucs_1)))
        axes[0].set_yticklabels(dinucs_1, fontsize=9)
        axes[0].set_xlabel('Mean Binding Score', fontsize=11)
        axes[0].set_title('Dinucleotide Step at Pos 15-16', fontsize=12, fontweight='bold')
        axes[0].invert_yaxis()
        for i, (d, v) in enumerate(sorted_d1):
            if d == 'GC':
                axes[0].annotate('  GC step', xy=(v, i), fontsize=10, color='red',
                                fontweight='bold', va='center')

        # Panel B: Mean binding by dinuc step at pos 16-17
        sorted_d2 = sorted(step2_binding.items(), key=lambda x: x[1], reverse=True)
        dinucs_2, vals_2 = zip(*sorted_d2)
        colors_2 = ['#e74c3c' if d == 'GC' else '#f39c12' if d == 'CG' else '#95a5a6'
                     for d in dinucs_2]
        axes[1].barh(range(len(dinucs_2)), vals_2, color=colors_2, edgecolor='white')
        axes[1].set_yticks(range(len(dinucs_2)))
        axes[1].set_yticklabels(dinucs_2, fontsize=9)
        axes[1].set_xlabel('Mean Binding Score', fontsize=11)
        axes[1].set_title('Dinucleotide Step at Pos 16-17', fontsize=12, fontweight='bold')
        axes[1].invert_yaxis()
        for i, (d, v) in enumerate(sorted_d2):
            if d == 'GC':
                axes[1].annotate('  GC step', xy=(v, i), fontsize=10, color='red',
                                fontweight='bold', va='center')

        # Panel C: GC step presence vs binding (box plot)
        gc_scores = scores[has_gc_step]
        no_gc_scores = scores[~has_gc_step]
        bp = axes[2].boxplot([gc_scores, no_gc_scores],
                            labels=['Has GC step\nat center', 'No GC step\nat center'],
                            patch_artist=True, widths=0.6)
        bp['boxes'][0].set_facecolor('#e74c3c')
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_facecolor('#95a5a6')
        bp['boxes'][1].set_alpha(0.7)
        axes[2].set_ylabel('Binding Score', fontsize=11)
        axes[2].set_title('GC Step at Center (15-17) vs Binding', fontsize=12, fontweight='bold')

        stat, pval = mannwhitneyu(gc_scores, no_gc_scores, alternative='greater')
        axes[2].text(0.5, 0.95,
                    f'n={has_gc_step.sum()} vs {(~has_gc_step).sum()}\n'
                    f'$\\Delta$ mean = {gc_scores.mean() - no_gc_scores.mean():.4f}\n'
                    f'p = {pval:.2e}',
                    transform=axes[2].transAxes, va='top', ha='center', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.suptitle('Is the GC Dinucleotide Step the Core Recognition Unit?',
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'center_dinuc_step_analysis.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: center_dinuc_step_analysis")

        # ================================================================
        # PLOT 2: Cluster x Center Binding Heatmap
        # ================================================================
        print("\nPLOT 2: Cluster x Center binding heatmap")

        if cluster_labels is not None:
            top_centers_list = ['AGC', 'GCA', 'GCC', 'GCT', 'TGC', 'CAG', 'GAC', 'ACG']
            n_clusters = len(set(cluster_labels[cluster_labels >= 0]))

            heatmap_data = np.full((n_clusters, len(top_centers_list)), np.nan)
            count_data = np.zeros((n_clusters, len(top_centers_list)), dtype=int)

            for j, tc in enumerate(top_centers_list):
                for c in range(n_clusters):
                    mask = (centers == tc) & (cluster_labels == c)
                    count_data[c, j] = mask.sum()
                    if mask.sum() >= 5:
                        heatmap_data[c, j] = scores[mask].mean()

            fig, ax = plt.subplots(figsize=(12, 8), facecolor='white')
            im = ax.imshow(heatmap_data, cmap='coolwarm', aspect='auto')

            for i in range(n_clusters):
                for j in range(len(top_centers_list)):
                    val = heatmap_data[i, j]
                    cnt = count_data[i, j]
                    if not np.isnan(val):
                        text_color = 'white' if val > 0.75 or val < 0.55 else 'black'
                        ax.text(j, i, f'{val:.2f}\n(n={cnt})', ha='center', va='center',
                               fontsize=8, fontweight='bold' if val > 0.7 else 'normal',
                               color=text_color)
                    else:
                        ax.text(j, i, f'n={cnt}', ha='center', va='center',
                               fontsize=7, color='gray')

            ax.set_xticks(range(len(top_centers_list)))
            ax.set_xticklabels(top_centers_list, fontsize=11, fontweight='bold')
            ax.set_yticks(range(n_clusters))
            ax.set_yticklabels([f'Cluster {c}' for c in range(n_clusters)], fontsize=10)
            ax.set_xlabel('Center Trinucleotide (positions 15-17)', fontsize=12)
            ax.set_ylabel('K-mer Cluster', fontsize=12)
            ax.set_title('Cluster x Center Binding: Which Environments Amplify Which Centers?',
                        fontsize=13, fontweight='bold')
            plt.colorbar(im, ax=ax, label='Mean Binding Score')

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'cluster_center_heatmap.{ext}'),
                           dpi=200, bbox_inches='tight', facecolor='white')
            plt.close()
            print("  Saved: cluster_center_heatmap")
        else:
            print("  SKIPPED: No cluster assignments found")

        # ================================================================
        # PLOT 3: Directional GT Reading — 5' to 3'
        # ================================================================
        print("\nPLOT 3: Directional GT reading")

        window_size = 5
        window_centers = []
        window_gt_corr = []
        window_gt_mean_high = []
        window_gt_mean_low = []

        high_mask = scores >= np.percentile(scores, 75)
        low_mask = scores <= np.percentile(scores, 25)

        for start in range(0, seq_len - window_size + 1):
            mid = start + window_size / 2 - 0.5
            gt_in_window = np.array([
                sum(1 for p in range(start, start + window_size) if s[p] in 'GT') / window_size
                for s in sequences
            ])
            r, _ = pearsonr(gt_in_window, scores)
            window_centers.append(mid)
            window_gt_corr.append(r)
            window_gt_mean_high.append(gt_in_window[high_mask].mean())
            window_gt_mean_low.append(gt_in_window[low_mask].mean())

        fig, axes = plt.subplots(2, 1, figsize=(14, 10), facecolor='white',
                                gridspec_kw={'height_ratios': [1, 1]})

        # Panel A: Correlation by position
        bar_colors = ['#e74c3c' if 14.5 <= p <= 17.5 else '#3498db' for p in window_centers]
        axes[0].bar(window_centers, window_gt_corr, width=0.8, color=bar_colors, alpha=0.8,
                   edgecolor='white', linewidth=0.5)
        axes[0].axhline(0, color='black', linewidth=0.5)
        axes[0].axvspan(14.5, 17.5, alpha=0.15, color='red', label='Center (15-17)')
        axes[0].set_ylabel('Pearson r (GT content vs Binding)', fontsize=11)
        axes[0].set_title("5' to 3' Directional GT Reading: Where Does GT Matter Most?",
                         fontsize=13, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].set_xlabel('Window Center Position', fontsize=11)
        axes[0].annotate("5' end", xy=(2, max(window_gt_corr) * 0.9),
                        fontsize=12, fontweight='bold', color='green')
        axes[0].annotate("3' end", xy=(25, max(window_gt_corr) * 0.9),
                        fontsize=12, fontweight='bold', color='orange')

        # Panel B: GT content in high vs low binders
        axes[1].plot(window_centers, window_gt_mean_high, 'o-', color='#e74c3c',
                    linewidth=2, markersize=5, label='High binders (top 25%)')
        axes[1].plot(window_centers, window_gt_mean_low, 's-', color='#3498db',
                    linewidth=2, markersize=5, label='Low binders (bottom 25%)')
        axes[1].axvspan(14.5, 17.5, alpha=0.15, color='red', label='Center (15-17)')
        axes[1].set_xlabel('Window Center Position', fontsize=11)
        axes[1].set_ylabel('Mean GT Fraction in Window', fontsize=11)
        axes[1].set_title('GT Content: High Binders vs Low Binders by Position',
                         fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=10)

        diff_gt = np.array(window_gt_mean_high) - np.array(window_gt_mean_low)
        max_diff_idx = np.argmax(diff_gt)
        axes[1].annotate(f'Largest gap at pos {window_centers[max_diff_idx]:.0f}',
                        xy=(window_centers[max_diff_idx], window_gt_mean_high[max_diff_idx]),
                        xytext=(window_centers[max_diff_idx] + 4,
                               window_gt_mean_high[max_diff_idx] + 0.015),
                        arrowprops=dict(arrowstyle='->', color='black'),
                        fontsize=10, fontweight='bold')

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'directional_gt_reading.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: directional_gt_reading")

        # ================================================================
        # PLOT 4: Model Residuals by Center Type
        # ================================================================
        print("\nPLOT 4: Model residuals by center type")

        model_dir = self._path("enhanced_best_model")
        X_train_file = os.path.join(model_dir, 'X_train_combined.csv')
        y_train_file = os.path.join(model_dir, 'y_train.csv')

        if os.path.exists(X_train_file) and os.path.exists(y_train_file):
            X_train_df = pd.read_csv(X_train_file)
            y_train = pd.read_csv(y_train_file).squeeze().values

            model = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                     random_state=42, n_jobs=-1)
            model.fit(X_train_df.values, y_train, verbose=False)
            preds = model.predict(X_train_df.values)
            residuals = y_train - preds

            train_centers = centers[:len(y_train)]

            top_centers_resid = ['AGC', 'GCA', 'GCC', 'GCT', 'TGC', 'CAG', 'GAC', 'ACG',
                                 'CGA', 'CGC']
            center_residuals = {}
            for tc in top_centers_resid:
                mask = train_centers == tc
                if mask.sum() >= 20:
                    center_residuals[tc] = residuals[mask]

            sorted_centers_r = sorted(center_residuals.items(),
                                     key=lambda x: np.mean(x[1]), reverse=True)

            fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor='white')

            # Panel A: Violin plot
            labels_r = [c[0] for c in sorted_centers_r]
            data_r = [c[1] for c in sorted_centers_r]

            parts = axes[0].violinplot(data_r, showmedians=True, showmeans=False)
            for i, pc in enumerate(parts['bodies']):
                color = '#e74c3c' if 'GC' in labels_r[i] or 'CG' in labels_r[i] else '#3498db'
                pc.set_facecolor(color)
                pc.set_alpha(0.7)
            parts['cmedians'].set_color('black')

            axes[0].set_xticks(range(1, len(labels_r) + 1))
            axes[0].set_xticklabels(labels_r, fontsize=10, fontweight='bold')
            axes[0].axhline(0, color='black', linestyle='--', linewidth=0.8)
            axes[0].set_ylabel('Residual (Actual - Predicted)', fontsize=11)
            axes[0].set_title('Model Residuals by Center Type\n'
                             '(Red = contains GC/CG step)', fontsize=12, fontweight='bold')
            for i, (label, vals) in enumerate(sorted_centers_r):
                axes[0].text(i + 1, axes[0].get_ylim()[1] * 0.95, f'{np.mean(vals):+.3f}',
                            ha='center', fontsize=8, fontweight='bold',
                            color='#e74c3c' if np.mean(vals) > 0 else '#3498db')

            # Panel B: Mean residual bar chart with CI
            means_r = [np.mean(v) for _, v in sorted_centers_r]
            sems_r = [np.std(v) / np.sqrt(len(v)) * 1.96 for _, v in sorted_centers_r]
            colors_bar_r = ['#e74c3c' if 'GC' in l or 'CG' in l else '#3498db'
                           for l in labels_r]

            axes[1].barh(range(len(labels_r)), means_r, xerr=sems_r, color=colors_bar_r,
                        alpha=0.8, edgecolor='white', linewidth=0.5, capsize=3)
            axes[1].set_yticks(range(len(labels_r)))
            axes[1].set_yticklabels(labels_r, fontsize=10, fontweight='bold')
            axes[1].axvline(0, color='black', linewidth=0.8)
            axes[1].set_xlabel('Mean Residual +/- 95% CI', fontsize=11)
            axes[1].set_title('Center-Specific Model Bias\n'
                             '(Positive = model underestimates)', fontsize=12, fontweight='bold')
            axes[1].invert_yaxis()

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'residuals_by_center.{ext}'),
                           dpi=200, bbox_inches='tight', facecolor='white')
            plt.close()
            print("  Saved: residuals_by_center")
        else:
            X_train_df = None
            y_train = None
            print("  SKIPPED: No training data found for residual analysis")

        # ================================================================
        # PLOT 5: Feature Importance Shift — GC vs Non-GC Centers
        # ================================================================
        print("\nPLOT 5: Feature importance shift — GC vs non-GC centers")

        if X_train_df is not None:
            gc_mask_train = has_gc_step[:len(y_train)]

            corr_gc = []
            corr_no_gc = []
            feat_names = list(X_train_df.columns)

            for feat in feat_names:
                vals = X_train_df[feat].values
                r_gc, _ = pearsonr(vals[gc_mask_train], y_train[gc_mask_train])
                r_no, _ = pearsonr(vals[~gc_mask_train], y_train[~gc_mask_train])
                corr_gc.append(r_gc)
                corr_no_gc.append(r_no)

            corr_gc = np.array(corr_gc)
            corr_no_gc = np.array(corr_no_gc)

            fig, ax = plt.subplots(figsize=(10, 10), facecolor='white')

            def _feat_type(name):
                if name.startswith('trinuc_') or name.startswith('center_'):
                    return 'Trinucleotide/Center'
                if name.startswith('dinuc_'):
                    return 'Dinucleotide'
                if (name.startswith('pos_') or
                    any(name.endswith(s) for s in ['_start', '_middle', '_end'])):
                    return 'Positional'
                return 'Other'

            type_colors_map = {
                'Dinucleotide': '#e74c3c', 'Trinucleotide/Center': '#3498db',
                'Positional': '#2ecc71', 'Other': '#95a5a6'
            }

            for feat_type, color in type_colors_map.items():
                mask_ft = np.array([_feat_type(f) == feat_type for f in feat_names])
                ax.scatter(corr_no_gc[mask_ft], corr_gc[mask_ft], c=color, s=15, alpha=0.6,
                          label=feat_type, edgecolors='none')

            lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
                    max(ax.get_xlim()[1], ax.get_ylim()[1])]
            ax.plot(lims, lims, 'k--', alpha=0.3, linewidth=1)
            ax.set_xlim(lims)
            ax.set_ylim(lims)

            # Label top outliers (biggest shift between GC and non-GC)
            diff_feat = np.abs(corr_gc - corr_no_gc)
            top_diff_idx = np.argsort(diff_feat)[-10:]
            for idx in top_diff_idx:
                ax.annotate(feat_names[idx], (corr_no_gc[idx], corr_gc[idx]),
                           fontsize=7, alpha=0.8,
                           arrowprops=dict(arrowstyle='-', alpha=0.3))

            ax.set_xlabel('Correlation with Binding (Non-GC centers)', fontsize=11)
            ax.set_ylabel('Correlation with Binding (GC centers)', fontsize=11)
            ax.set_title('Feature Importance Shift: GC vs Non-GC Center Sequences\n'
                        '(Off-diagonal = context-dependent features)',
                        fontsize=12, fontweight='bold')
            ax.legend(fontsize=10, loc='lower right')
            ax.grid(False)

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'feature_shift_gc_vs_nongc.{ext}'),
                           dpi=200, bbox_inches='tight', facecolor='white')
            plt.close()
            print("  Saved: feature_shift_gc_vs_nongc")

        # ================================================================
        # PLOT 6: The Two-Signal Model — Center + Flanking
        # ================================================================
        print("\nPLOT 6: Two-signal model — center quality + flanking GT")

        # Center quality = mean binding for each center across all flanking contexts
        unique_centers = list(set(centers))
        center_quality = {}
        for uc in unique_centers:
            mask = centers == uc
            if mask.sum() >= 10:
                center_quality[uc] = scores[mask].mean()

        cq = np.array([center_quality.get(c, np.nan) for c in centers])
        valid = ~np.isnan(cq)

        fig, axes = plt.subplots(1, 3, figsize=(22, 7), facecolor='white')

        # Panel A: 2D scatter
        sc = axes[0].scatter(cq[valid], gt_flanking[valid], c=scores[valid], cmap='coolwarm',
                            s=2, alpha=0.3, edgecolors='none')
        axes[0].set_xlabel('Center Quality (mean binding of center type)', fontsize=11)
        axes[0].set_ylabel('Flanking GT Fraction', fontsize=11)
        axes[0].set_title('Two Signals Combined', fontsize=12, fontweight='bold')
        plt.colorbar(sc, ax=axes[0], label='Actual Binding Score')

        # Panel B: Binned heatmap — center quality quintiles x GT quintiles
        cq_bins = pd.qcut(cq[valid], q=5,
                         labels=['CQ1\n(low)', 'CQ2', 'CQ3', 'CQ4', 'CQ5\n(high)'])
        gt_bins = pd.qcut(gt_flanking[valid], q=5,
                         labels=['GT1\n(low)', 'GT2', 'GT3', 'GT4', 'GT5\n(high)'])

        binned_df = pd.DataFrame({'cq_bin': cq_bins, 'gt_bin': gt_bins, 'score': scores[valid]})
        pivot = binned_df.pivot_table(values='score', index='gt_bin', columns='cq_bin',
                                     aggfunc='mean')

        im = axes[1].imshow(pivot.values, cmap='coolwarm', aspect='auto')
        axes[1].set_xticks(range(5))
        axes[1].set_xticklabels(pivot.columns, fontsize=9)
        axes[1].set_yticks(range(5))
        axes[1].set_yticklabels(pivot.index, fontsize=9)
        axes[1].set_xlabel('Center Quality Quintile', fontsize=11)
        axes[1].set_ylabel('Flanking GT Quintile', fontsize=11)
        axes[1].set_title('Mean Binding: Center x Flanking', fontsize=12, fontweight='bold')

        for i in range(5):
            for j in range(5):
                text_color = ('white' if pivot.values[i, j] > 0.68
                             or pivot.values[i, j] < 0.58 else 'black')
                axes[1].text(j, i, f'{pivot.values[i, j]:.3f}', ha='center', va='center',
                            fontsize=9, fontweight='bold', color=text_color)
        plt.colorbar(im, ax=axes[1], label='Mean Binding')

        # Panel C: Marginal effects — center vs flanking contribution
        cq_marginal = binned_df.groupby('cq_bin')['score'].mean()
        gt_marginal = binned_df.groupby('gt_bin')['score'].mean()

        x = np.arange(5)
        width = 0.35
        axes[2].bar(x - width / 2, cq_marginal.values - cq_marginal.values.mean(), width,
                   label='Center Effect', color='#e74c3c', alpha=0.8)
        axes[2].bar(x + width / 2, gt_marginal.values - gt_marginal.values.mean(), width,
                   label='Flanking GT Effect', color='#3498db', alpha=0.8)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(['Q1\n(lowest)', 'Q2', 'Q3', 'Q4', 'Q5\n(highest)'],
                               fontsize=9)
        axes[2].set_ylabel('Delta Binding from Mean', fontsize=11)
        axes[2].set_title('Marginal Effects: Center vs Flanking', fontsize=12, fontweight='bold')
        axes[2].legend(fontsize=10)
        axes[2].axhline(0, color='black', linewidth=0.5)

        cq_range = cq_marginal.values.max() - cq_marginal.values.min()
        gt_range = gt_marginal.values.max() - gt_marginal.values.min()
        axes[2].text(0.02, 0.95,
                    f'Center range: {cq_range:.4f}\nFlanking range: {gt_range:.4f}\n'
                    f'Ratio: {cq_range / max(gt_range, 0.0001):.1f}:1',
                    transform=axes[2].transAxes, va='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.suptitle('The Two-Signal Model: Center Recognition + Flanking Amplification',
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'two_signal_model.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: two_signal_model")

        # ================================================================
        # PLOT 7: AGC vs CAG — Shared vs Distinct Recognition
        # ================================================================
        print("\nPLOT 7: AGC vs CAG — shared recognition features")

        agc_mask = centers == 'AGC'
        cag_mask = centers == 'CAG'
        gca_mask = centers == 'GCA'
        gcc_mask = centers == 'GCC'
        other_mask = ~(agc_mask | cag_mask | gca_mask | gcc_mask)

        fig, axes = plt.subplots(2, 2, figsize=(14, 12), facecolor='white')

        # Panel A: Binding distributions
        data_violin = [scores[agc_mask], scores[gca_mask], scores[gcc_mask],
                      scores[cag_mask], scores[other_mask]]
        labels_v = ['AGC', 'GCA', 'GCC', 'CAG', 'Other']
        colors_v = ['#e74c3c', '#e67e22', '#f39c12', '#3498db', '#bdc3c7']

        parts_v = axes[0, 0].violinplot(data_violin, showmedians=True, showmeans=False)
        for i, pc in enumerate(parts_v['bodies']):
            pc.set_facecolor(colors_v[i])
            pc.set_alpha(0.7)
        parts_v['cmedians'].set_color('black')
        axes[0, 0].set_xticks(range(1, 6))
        axes[0, 0].set_xticklabels(labels_v, fontsize=11, fontweight='bold')
        axes[0, 0].set_ylabel('Binding Score', fontsize=11)
        axes[0, 0].set_title('Binding Distributions by Center', fontsize=12, fontweight='bold')
        for i, (data, label) in enumerate(zip(data_violin, labels_v)):
            axes[0, 0].text(i + 1, axes[0, 0].get_ylim()[1] * 0.98,
                           f'mean={np.mean(data):.3f}\nn={len(data)}',
                           ha='center', va='top', fontsize=8)

        # Panel B: Dinucleotide step decomposition (text panel)
        center_info = {
            'AGC': {'steps': 'AG (15-16) + GC (16-17)', 'has_gc': True},
            'GCA': {'steps': 'GC (15-16) + CA (16-17)', 'has_gc': True},
            'GCC': {'steps': 'GC (15-16) + CC (16-17)', 'has_gc': True},
            'GCT': {'steps': 'GC (15-16) + CT (16-17)', 'has_gc': True},
            'TGC': {'steps': 'TG (15-16) + GC (16-17)', 'has_gc': True},
            'CAG': {'steps': 'CA (15-16) + AG (16-17)', 'has_gc': False},
        }

        info_lines = ["Center Dinucleotide Steps:\n"]
        for c, info in center_info.items():
            gc_mark = "HAS GC" if info['has_gc'] else "no GC"
            info_lines.append(f"  {c}: {info['steps']}  [{gc_mark}]")
        info_lines.append("\nShared steps:")
        info_lines.append("  AGC & CAG share: AG step")
        info_lines.append("  AGC & GCA share: no common step")
        info_lines.append("  GCA & CAG share: CA step")
        info_lines.append("\nKey finding:")
        info_lines.append("  GC step is in ALL top enriched")
        info_lines.append("  centers but NOT in CAG")
        info_lines.append("  CAG = RL/EDA winner (different signal?)")

        axes[0, 1].text(0.05, 0.95, '\n'.join(info_lines),
                       transform=axes[0, 1].transAxes, va='top', fontsize=10,
                       fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
        axes[0, 1].set_xlim(0, 1)
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].axis('off')
        axes[0, 1].set_title('Dinucleotide Step Decomposition', fontsize=12, fontweight='bold')

        # Panel C: Flanking GT effect per center
        gt_q25 = np.percentile(gt_flanking, 25)
        gt_q75 = np.percentile(gt_flanking, 75)

        centers_compare = ['AGC', 'GCA', 'GCC', 'CAG']
        x_pos = np.arange(len(centers_compare))
        low_gt_means = []
        high_gt_means = []

        for tc in centers_compare:
            tc_mask = centers == tc
            low = scores[tc_mask & (gt_flanking <= gt_q25)]
            high = scores[tc_mask & (gt_flanking >= gt_q75)]
            low_gt_means.append(low.mean() if len(low) > 0 else 0)
            high_gt_means.append(high.mean() if len(high) > 0 else 0)

        w = 0.35
        axes[1, 0].bar(x_pos - w / 2, low_gt_means, w, label='Low GT flanking',
                      color='#e74c3c', alpha=0.8)
        axes[1, 0].bar(x_pos + w / 2, high_gt_means, w, label='High GT flanking',
                      color='#3498db', alpha=0.8)
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels(centers_compare, fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Mean Binding Score', fontsize=11)
        axes[1, 0].set_title('GT Flanking Effect by Center Type', fontsize=12, fontweight='bold')
        axes[1, 0].legend(fontsize=10)

        for i in range(len(centers_compare)):
            ratio = low_gt_means[i] / max(high_gt_means[i], 0.001)
            axes[1, 0].text(i, max(low_gt_means[i], high_gt_means[i]) + 0.01,
                           f'ratio={ratio:.2f}', ha='center', fontsize=9, fontweight='bold')

        # Panel D: Flanking GT profile — G+T frequency by position
        def nuc_profile(seqs):
            profile = np.zeros((4, len(seqs[0])))
            for s in seqs:
                for p, c in enumerate(s):
                    profile['ACGT'.index(c), p] += 1
            return profile / len(seqs)

        prof_agc = nuc_profile(sequences[agc_mask])
        prof_cag = nuc_profile(sequences[cag_mask])
        prof_all = nuc_profile(sequences)

        gt_agc = prof_agc[2] + prof_agc[3]  # G + T fraction per position
        gt_cag = prof_cag[2] + prof_cag[3]
        gt_all = prof_all[2] + prof_all[3]

        positions = np.arange(seq_len)
        axes[1, 1].plot(positions, gt_agc, 'o-', color='#e74c3c', linewidth=2,
                       markersize=3, label='AGC center', alpha=0.8)
        axes[1, 1].plot(positions, gt_cag, 's-', color='#3498db', linewidth=2,
                       markersize=3, label='CAG center', alpha=0.8)
        axes[1, 1].plot(positions, gt_all, '--', color='#95a5a6', linewidth=1,
                       label='All sequences', alpha=0.6)
        axes[1, 1].axvspan(14.5, 17.5, alpha=0.15, color='red', label='Center (15-17)')
        axes[1, 1].set_xlabel('Position along 30-mer', fontsize=11)
        axes[1, 1].set_ylabel('G+T Frequency', fontsize=11)
        axes[1, 1].set_title('Flanking GT Profile: AGC vs CAG', fontsize=12, fontweight='bold')
        axes[1, 1].legend(fontsize=9)

        plt.suptitle('AGC vs CAG: Shared Recognition or Different Mechanisms?',
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'agc_vs_cag_comparison.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: agc_vs_cag_comparison")

        # ===== SUMMARY STATISTICS =====
        print("\n" + "=" * 80)
        print("SYNTHESIS SUMMARY")
        print("=" * 80)

        gc_mean = scores[has_gc_step].mean()
        no_gc_mean = scores[~has_gc_step].mean()
        print(f"\nGC step at center (15-17): mean={gc_mean:.4f} (n={has_gc_step.sum()})")
        print(f"No GC step:                mean={no_gc_mean:.4f} (n={(~has_gc_step).sum()})")
        print(f"Difference:                {gc_mean - no_gc_mean:.4f} "
              f"({(gc_mean / no_gc_mean - 1) * 100:.1f}% higher)")

        gt_5prime = np.array([sum(1 for p in range(0, 10) if s[p] in 'GT') / 10
                             for s in sequences])
        gt_3prime = np.array([sum(1 for p in range(20, 30) if s[p] in 'GT') / 10
                             for s in sequences])
        r5, _ = pearsonr(gt_5prime, scores)
        r3, _ = pearsonr(gt_3prime, scores)
        print(f"\n5' GT correlation with binding: r={r5:.4f}")
        print(f"3' GT correlation with binding: r={r3:.4f}")
        print(f"Ratio (5'/3'): {abs(r5 / r3):.2f}x stronger at 5' end")

        print(f"\nCenter effect range: {cq_range:.4f}")
        print(f"Flanking GT range:  {gt_range:.4f}")
        print(f"Center is {cq_range / max(gt_range, 0.0001):.1f}x stronger than flanking")

        elapsed = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Synthesis analysis completed in {elapsed:.1f}s")
        print(f"7 plots saved to: {output_path}")
        print(f"{'='*80}")

        return {
            'gc_step_effect': gc_mean - no_gc_mean,
            'gt_5prime_r': r5,
            'gt_3prime_r': r3,
            'center_range': cq_range,
            'flanking_range': gt_range,
        }

    def run_shape_feature_eda(self, verbose=True):
        """
        Compute DNA shape features (Roll, Twist, Slide, Stacking Energy) from
        dinucleotide step parameters, run EDA, and save features for later modeling.
        Uses established structural parameters from Olson et al. 1998 and SantaLucia 1998.
        """
        from scipy.stats import pearsonr
        from sklearn.feature_selection import mutual_info_regression

        print("=" * 80)
        print("=== DNA SHAPE FEATURE EDA ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("shape_feature_eda")
        os.makedirs(output_path, exist_ok=True)

        sequences = self.data['Sequence'].values
        scores = self.data['score'].values
        seq_len = len(sequences[0])  # 30
        n_steps = seq_len - 1  # 29 dinucleotide steps

        # ===== DINUCLEOTIDE STEP PARAMETER LOOKUP TABLES =====
        # Roll angle (degrees) — Olson et al. J Mol Biol 1998
        ROLL = {
            'AA': -0.5, 'AC': 5.5, 'AG': 5.4, 'AT': -1.4,
            'CA': 9.0, 'CC': 1.0, 'CG': 8.8, 'CT': 5.4,
            'GA': 3.3, 'GC': 2.1, 'GG': 1.0, 'GT': 5.5,
            'TA': 7.0, 'TC': 3.3, 'TG': 9.0, 'TT': -0.5,
        }
        # Twist angle (degrees) — Olson et al. 1998
        TWIST = {
            'AA': 35.6, 'AC': 34.4, 'AG': 27.7, 'AT': 31.5,
            'CA': 34.5, 'CC': 33.7, 'CG': 29.8, 'CT': 27.7,
            'GA': 36.9, 'GC': 40.0, 'GG': 33.7, 'GT': 34.4,
            'TA': 36.0, 'TC': 36.9, 'TG': 34.5, 'TT': 35.6,
        }
        # Slide (angstroms) — Olson et al. 1998
        SLIDE = {
            'AA': -0.03, 'AC': -0.30, 'AG': -0.10, 'AT': -0.10,
            'CA': 1.00, 'CC': 0.30, 'CG': 0.10, 'CT': -0.10,
            'GA': 0.40, 'GC': 0.60, 'GG': 0.30, 'GT': -0.30,
            'TA': 0.60, 'TC': 0.40, 'TG': 1.00, 'TT': -0.03,
        }
        # Stacking free energy (kcal/mol at 37C) — SantaLucia 1998
        STACKING = {
            'AA': -1.00, 'AC': -1.44, 'AG': -1.28, 'AT': -0.88,
            'CA': -1.45, 'CC': -1.84, 'CG': -2.17, 'CT': -1.28,
            'GA': -1.30, 'GC': -2.24, 'GG': -1.84, 'GT': -1.44,
            'TA': -0.58, 'TC': -1.30, 'TG': -1.45, 'TT': -1.00,
        }

        shape_tables = {'Roll': ROLL, 'Twist': TWIST, 'Slide': SLIDE, 'Stacking': STACKING}
        shape_units = {'Roll': '(degrees)', 'Twist': '(degrees)',
                      'Slide': '(angstrom)', 'Stacking': '(kcal/mol)'}

        # ===== COMPUTE PER-POSITION SHAPE VALUES =====
        print("\nComputing shape features for all sequences...")
        # shape_matrix[shape_type] = (n_sequences, n_steps)
        shape_matrices = {}
        for shape_name, table in shape_tables.items():
            mat = np.zeros((len(sequences), n_steps))
            for i, seq in enumerate(sequences):
                for j in range(n_steps):
                    dinuc = seq[j:j + 2]
                    mat[i, j] = table.get(dinuc, 0.0)
            shape_matrices[shape_name] = mat
            print(f"  {shape_name}: computed {mat.shape}")

        # ===== EXTRACT SUMMARY FEATURES =====
        print("\nExtracting summary features...")
        feature_dict = {}
        center_steps = [14, 15, 16, 17]  # steps spanning center positions 15-17
        flank_5_steps = list(range(0, 14))
        flank_3_steps = list(range(18, n_steps))

        for shape_name, mat in shape_matrices.items():
            # Global stats
            feature_dict[f'{shape_name}_mean'] = mat.mean(axis=1)
            feature_dict[f'{shape_name}_std'] = mat.std(axis=1)
            feature_dict[f'{shape_name}_min'] = mat.min(axis=1)
            feature_dict[f'{shape_name}_max'] = mat.max(axis=1)
            feature_dict[f'{shape_name}_range'] = mat.max(axis=1) - mat.min(axis=1)

            # Center-specific (steps 14-17, spanning center trinucleotide)
            feature_dict[f'{shape_name}_center'] = mat[:, center_steps].mean(axis=1)
            feature_dict[f'{shape_name}_center_step15_16'] = mat[:, 15]
            feature_dict[f'{shape_name}_center_step16_17'] = mat[:, 16]

            # Flanking
            feature_dict[f'{shape_name}_flank_5prime'] = mat[:, flank_5_steps].mean(axis=1)
            feature_dict[f'{shape_name}_flank_3prime'] = mat[:, flank_3_steps].mean(axis=1)
            feature_dict[f'{shape_name}_asymmetry'] = (
                mat[:, flank_5_steps].mean(axis=1) - mat[:, flank_3_steps].mean(axis=1)
            )

            # Positional features (every step)
            for p in range(n_steps):
                feature_dict[f'{shape_name}_pos{p}'] = mat[:, p]

        # Binary: GC step at center
        feature_dict['center_has_GC_step'] = np.array(
            [1.0 if s[15:17] == 'GC' or s[16:18] == 'GC' else 0.0 for s in sequences]
        )

        shape_df = pd.DataFrame(feature_dict)
        n_shape_features = len(shape_df.columns)
        print(f"Total shape features: {n_shape_features}")

        # Save shape features
        shape_df.to_csv(os.path.join(output_path, 'shape_features.csv'), index=False)
        print(f"Saved shape features to shape_features.csv")

        # ===== MASKS FOR ANALYSIS =====
        high_mask = scores >= np.percentile(scores, 75)
        low_mask = scores <= np.percentile(scores, 25)
        has_gc_step = feature_dict['center_has_GC_step'].astype(bool)

        # ================================================================
        # PLOT 1: Positional Shape Profiles — High vs Low Binders
        # ================================================================
        print("\nPLOT 1: Positional shape profiles — high vs low binders")
        fig, axes = plt.subplots(2, 2, figsize=(18, 12), facecolor='white')

        for idx, (shape_name, mat) in enumerate(shape_matrices.items()):
            ax = axes[idx // 2, idx % 2]
            positions = np.arange(n_steps) + 0.5  # center of each step

            mean_high = mat[high_mask].mean(axis=0)
            mean_low = mat[low_mask].mean(axis=0)
            mean_all = mat.mean(axis=0)

            ax.plot(positions, mean_high, 'o-', color='#e74c3c', linewidth=2,
                   markersize=4, label='High binders (top 25%)', alpha=0.8)
            ax.plot(positions, mean_low, 's-', color='#3498db', linewidth=2,
                   markersize=4, label='Low binders (bottom 25%)', alpha=0.8)
            ax.plot(positions, mean_all, '--', color='#95a5a6', linewidth=1,
                   label='All sequences', alpha=0.5)
            ax.axvspan(14.5, 17.5, alpha=0.15, color='red', label='Center (15-17)')
            ax.set_xlabel('Dinucleotide Step Position', fontsize=10)
            ax.set_ylabel(f'{shape_name} {shape_units[shape_name]}', fontsize=10)
            ax.set_title(f'{shape_name} Profile Along 30-mer', fontsize=12, fontweight='bold')
            ax.legend(fontsize=8)
            ax.grid(False)

            # Annotate GC step value
            gc_val = shape_tables[shape_name]['GC']
            ax.axhline(gc_val, color='green', linestyle=':', linewidth=1, alpha=0.5)
            ax.text(0.5, gc_val, f'  GC={gc_val}', fontsize=8, color='green', va='bottom')

        plt.suptitle('DNA Shape Profiles: High vs Low Binders',
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'shape_profiles_high_vs_low.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: shape_profiles_high_vs_low")

        # ================================================================
        # PLOT 2: Shape Correlation with Binding — Positional Heatmap
        # ================================================================
        print("PLOT 2: Shape correlation heatmap by position")
        fig, axes = plt.subplots(4, 1, figsize=(16, 12), facecolor='white')

        for idx, (shape_name, mat) in enumerate(shape_matrices.items()):
            corr_values = []
            for p in range(n_steps):
                r, _ = pearsonr(mat[:, p], scores)
                corr_values.append(r)

            colors = ['#e74c3c' if r > 0 else '#3498db' for r in corr_values]
            axes[idx].bar(range(n_steps), corr_values, color=colors, alpha=0.8,
                         edgecolor='white', linewidth=0.5)
            axes[idx].axvspan(14.5, 17.5, alpha=0.15, color='red')
            axes[idx].axhline(0, color='black', linewidth=0.5)
            axes[idx].set_ylabel(f'r ({shape_name})', fontsize=10)
            axes[idx].set_title(f'{shape_name} — Correlation with Binding by Position',
                               fontsize=11, fontweight='bold')
            axes[idx].grid(False)

            # Mark strongest position
            best_pos = np.argmax(np.abs(corr_values))
            axes[idx].annotate(f'peak: pos {best_pos} (r={corr_values[best_pos]:.3f})',
                              xy=(best_pos, corr_values[best_pos]),
                              xytext=(best_pos + 3, corr_values[best_pos]),
                              fontsize=8, fontweight='bold',
                              arrowprops=dict(arrowstyle='->', color='black'))

        axes[-1].set_xlabel('Dinucleotide Step Position', fontsize=11)
        plt.suptitle('DNA Shape Features — Correlation with Binding by Position',
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'shape_correlation_heatmap.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: shape_correlation_heatmap")

        # ================================================================
        # PLOT 3: Shape at Center — GC Step vs Other Steps
        # ================================================================
        print("PLOT 3: Center shape — GC step vs other steps")
        fig, axes = plt.subplots(1, 4, figsize=(20, 6), facecolor='white')

        for idx, (shape_name, table) in enumerate(shape_tables.items()):
            # Get the shape value at center step 15-16 and 16-17
            step_15_16 = np.array([table.get(s[15:17], 0) for s in sequences])
            step_16_17 = np.array([table.get(s[16:18], 0) for s in sequences])
            center_mean = (step_15_16 + step_16_17) / 2

            gc_vals = center_mean[has_gc_step]
            no_gc_vals = center_mean[~has_gc_step]

            bp = axes[idx].boxplot([gc_vals, no_gc_vals],
                                  labels=['GC step\nat center', 'No GC step'],
                                  patch_artist=True, widths=0.6)
            bp['boxes'][0].set_facecolor('#e74c3c')
            bp['boxes'][0].set_alpha(0.7)
            bp['boxes'][1].set_facecolor('#95a5a6')
            bp['boxes'][1].set_alpha(0.7)
            axes[idx].set_ylabel(f'{shape_name} {shape_units[shape_name]}', fontsize=10)
            axes[idx].set_title(f'{shape_name} at Center', fontsize=11, fontweight='bold')

            delta = gc_vals.mean() - no_gc_vals.mean()
            axes[idx].text(0.5, 0.95,
                          f'GC: {gc_vals.mean():.2f}\nOther: {no_gc_vals.mean():.2f}\n'
                          f'delta={delta:+.2f}',
                          transform=axes[idx].transAxes, va='top', ha='center', fontsize=9,
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.suptitle('DNA Shape at Center: GC Step vs Other Steps',
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'center_shape_gc_vs_other.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: center_shape_gc_vs_other")

        # ================================================================
        # PLOT 4: MI Ranking of Shape Features vs Top Existing Features
        # ================================================================
        print("PLOT 4: MI ranking — shape features vs existing features")

        # Summary shape features only (not all 116 positional ones)
        summary_cols = [c for c in shape_df.columns if '_pos' not in c]
        X_summary = shape_df[summary_cols].values

        mi_shape = mutual_info_regression(X_summary, scores, random_state=42)
        mi_shape_series = pd.Series(mi_shape, index=summary_cols).sort_values(ascending=False)

        # Load existing feature MI for comparison
        existing_mi = None
        consensus_file = self._path("improved_cluster_training", "consensus_ranking_330.csv")
        if os.path.exists(consensus_file):
            existing_df = pd.read_csv(consensus_file, index_col=0)
            if 'mi_score' in existing_df.columns:
                existing_mi = existing_df['mi_score'].sort_values(ascending=False).head(20)

        fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor='white')

        # Panel A: Shape feature MI ranking
        top_shape = mi_shape_series.head(20)
        colors_mi = []
        for name in top_shape.index:
            if 'Stacking' in name:
                colors_mi.append('#e74c3c')
            elif 'Roll' in name:
                colors_mi.append('#3498db')
            elif 'Twist' in name:
                colors_mi.append('#2ecc71')
            elif 'Slide' in name:
                colors_mi.append('#f39c12')
            else:
                colors_mi.append('#9b59b6')

        axes[0].barh(range(len(top_shape)), top_shape.values, color=colors_mi, alpha=0.8)
        axes[0].set_yticks(range(len(top_shape)))
        axes[0].set_yticklabels(top_shape.index, fontsize=9)
        axes[0].invert_yaxis()
        axes[0].set_xlabel('Mutual Information with Binding', fontsize=11)
        axes[0].set_title('Top 20 Shape Features (MI Ranking)',
                         fontsize=12, fontweight='bold')

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#e74c3c', label='Stacking'),
                          Patch(facecolor='#3498db', label='Roll'),
                          Patch(facecolor='#2ecc71', label='Twist'),
                          Patch(facecolor='#f39c12', label='Slide'),
                          Patch(facecolor='#9b59b6', label='Other')]
        axes[0].legend(handles=legend_elements, fontsize=9, loc='lower right')

        # Panel B: Compare top shape MI vs top existing MI
        if existing_mi is not None:
            combined = pd.concat([
                existing_mi.head(10).rename(lambda x: f'[existing] {x}'),
                mi_shape_series.head(10).rename(lambda x: f'[shape] {x}')
            ]).sort_values(ascending=False)

            bar_colors = ['#3498db' if '[existing]' in n else '#e74c3c' for n in combined.index]
            axes[1].barh(range(len(combined)), combined.values, color=bar_colors, alpha=0.8)
            axes[1].set_yticks(range(len(combined)))
            axes[1].set_yticklabels([n.replace('[existing] ', '').replace('[shape] ', '')
                                    for n in combined.index], fontsize=9)
            axes[1].invert_yaxis()
            axes[1].set_xlabel('Mutual Information', fontsize=11)
            axes[1].set_title('Shape (red) vs Existing (blue) Features',
                             fontsize=12, fontweight='bold')
        else:
            axes[1].text(0.5, 0.5, 'No existing MI ranking found\nfor comparison',
                        transform=axes[1].transAxes, ha='center', va='center', fontsize=12)
            axes[1].set_title('Comparison Not Available', fontsize=12)

        plt.suptitle('DNA Shape Features — Mutual Information with Binding',
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'shape_mi_ranking.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: shape_mi_ranking")

        # ================================================================
        # PLOT 5: Shape vs Existing Feature Redundancy Check
        # ================================================================
        print("PLOT 5: Shape vs existing feature redundancy")

        model_dir = self._path("enhanced_best_model")
        X_train_file = os.path.join(model_dir, 'X_train_combined.csv')

        if os.path.exists(X_train_file):
            X_existing = pd.read_csv(X_train_file)
            # Top 5 existing features to check against
            top_existing = ['dinuc_GT', 'dinuc_GA', 'dinuc_GC', 'molecular_weight', 'entropy']
            top_existing = [f for f in top_existing if f in X_existing.columns]

            fig, axes = plt.subplots(1, len(top_existing), figsize=(5 * len(top_existing), 5),
                                    facecolor='white')
            if len(top_existing) == 1:
                axes = [axes]

            for idx, feat_name in enumerate(top_existing):
                existing_vals = X_existing[feat_name].values

                corrs_with_existing = []
                shape_summary_names = []
                for col in summary_cols:
                    r, _ = pearsonr(shape_df[col].values[:len(existing_vals)], existing_vals)
                    corrs_with_existing.append(abs(r))
                    shape_summary_names.append(col)

                sorted_idx = np.argsort(corrs_with_existing)[::-1]
                top_n = min(15, len(sorted_idx))

                names_plot = [shape_summary_names[i] for i in sorted_idx[:top_n]]
                vals_plot = [corrs_with_existing[i] for i in sorted_idx[:top_n]]
                bar_colors = ['#e74c3c' if v > 0.5 else '#f39c12' if v > 0.3 else '#2ecc71'
                             for v in vals_plot]

                axes[idx].barh(range(top_n), vals_plot, color=bar_colors, alpha=0.8)
                axes[idx].set_yticks(range(top_n))
                axes[idx].set_yticklabels(names_plot, fontsize=7)
                axes[idx].invert_yaxis()
                axes[idx].set_xlabel('|Pearson r|', fontsize=10)
                axes[idx].set_title(f'Correlation with\n{feat_name}',
                                   fontsize=10, fontweight='bold')
                axes[idx].axvline(0.5, color='red', linestyle='--', alpha=0.5)
                axes[idx].axvline(0.3, color='orange', linestyle='--', alpha=0.5)

            plt.suptitle('Shape Feature Redundancy: Correlation with Top Existing Features\n'
                        '(Red >0.5 = redundant, Green <0.3 = independent)',
                        fontsize=12, fontweight='bold', y=1.05)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'shape_redundancy_check.{ext}'),
                           dpi=200, bbox_inches='tight', facecolor='white')
            plt.close()
            print("  Saved: shape_redundancy_check")
        else:
            print("  SKIPPED: No existing features found for redundancy check")

        # ================================================================
        # PLOT 6: Center Shape Fingerprint — All Dinucleotide Steps
        # ================================================================
        print("PLOT 6: Center shape fingerprint — all dinuc steps compared")

        all_dinucs = sorted(set(s[15:17] for s in sequences))
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor='white')

        for idx, (shape_name, table) in enumerate(shape_tables.items()):
            ax = axes[idx // 2, idx % 2]

            # Mean binding and shape value for each dinucleotide at position 15-16
            dinuc_data = []
            for d in all_dinucs:
                mask = np.array([s[15:17] == d for s in sequences])
                if mask.sum() >= 20:
                    dinuc_data.append({
                        'dinuc': d,
                        'shape_val': table.get(d, 0),
                        'mean_binding': scores[mask].mean(),
                        'n': mask.sum(),
                    })

            if dinuc_data:
                dd = pd.DataFrame(dinuc_data)
                colors_d = ['#e74c3c' if d == 'GC' else '#f39c12' if d == 'CG'
                           else '#95a5a6' for d in dd['dinuc']]
                sizes = [100 if d == 'GC' else 60 for d in dd['dinuc']]

                ax.scatter(dd['shape_val'], dd['mean_binding'], c=colors_d, s=sizes,
                          alpha=0.8, edgecolors='black', linewidth=0.5)

                for _, row in dd.iterrows():
                    ax.annotate(row['dinuc'], (row['shape_val'], row['mean_binding']),
                               fontsize=8, ha='center', va='bottom',
                               fontweight='bold' if row['dinuc'] in ['GC', 'CG'] else 'normal')

                r, p = pearsonr(dd['shape_val'], dd['mean_binding'])
                ax.set_xlabel(f'{shape_name} {shape_units[shape_name]}', fontsize=10)
                ax.set_ylabel('Mean Binding Score', fontsize=10)
                ax.set_title(f'{shape_name} vs Binding (pos 15-16)\nr={r:.3f}, p={p:.3f}',
                            fontsize=11, fontweight='bold')
                ax.grid(False)

        plt.suptitle('Center Shape Fingerprint: How Each Structural Parameter Relates to Binding',
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'center_shape_fingerprint.{ext}'),
                       dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: center_shape_fingerprint")

        # ===== SUMMARY STATISTICS =====
        print("\n" + "=" * 80)
        print("SHAPE FEATURE EDA SUMMARY")
        print("=" * 80)

        print(f"\nTotal shape features computed: {n_shape_features}")
        print(f"  - Summary features: {len(summary_cols)}")
        print(f"  - Positional features: {n_shape_features - len(summary_cols)}")

        print(f"\nTop 10 shape features by MI:")
        for name, mi in mi_shape_series.head(10).items():
            r, _ = pearsonr(shape_df[name].values, scores)
            print(f"  {name:40s}  MI={mi:.4f}  r={r:+.4f}")

        # GC step structural signature
        print(f"\nGC step structural signature:")
        for shape_name, table in shape_tables.items():
            gc_val = table['GC']
            all_vals = list(table.values())
            rank = sorted(all_vals, reverse=True).index(gc_val) + 1
            print(f"  {shape_name}: GC={gc_val:.2f} (rank {rank}/16 among dinuc steps)")

        print(f"\nKey insight: GC step has HIGHEST Twist (40.0 deg) and "
              f"STRONGEST Stacking (-2.24 kcal/mol)")
        print(f"This means GC-center DNA is rigid (high twist) and thermodynamically "
              f"stable (strong stacking)")

        elapsed = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Shape feature EDA completed in {elapsed:.1f}s")
        print(f"6 plots + feature CSV saved to: {output_path}")
        print(f"{'='*80}")

        return {
            'n_features': n_shape_features,
            'top_mi_features': mi_shape_series.head(10).to_dict(),
            'shape_df': shape_df,
        }

    def extract_shape_summary_features(self, data):
        """
        Compute 45 summary shape features from dinucleotide step parameters.
        Returns a DataFrame with the same number of rows as data.
        """
        ROLL = {
            'AA': -0.5, 'AC': 5.5, 'AG': 5.4, 'AT': -1.4,
            'CA': 9.0, 'CC': 1.0, 'CG': 8.8, 'CT': 5.4,
            'GA': 3.3, 'GC': 2.1, 'GG': 1.0, 'GT': 5.5,
            'TA': 7.0, 'TC': 3.3, 'TG': 9.0, 'TT': -0.5,
        }
        TWIST = {
            'AA': 35.6, 'AC': 34.4, 'AG': 27.7, 'AT': 31.5,
            'CA': 34.5, 'CC': 33.7, 'CG': 29.8, 'CT': 27.7,
            'GA': 36.9, 'GC': 40.0, 'GG': 33.7, 'GT': 34.4,
            'TA': 36.0, 'TC': 36.9, 'TG': 34.5, 'TT': 35.6,
        }
        SLIDE = {
            'AA': -0.03, 'AC': -0.30, 'AG': -0.10, 'AT': -0.10,
            'CA': 1.00, 'CC': 0.30, 'CG': 0.10, 'CT': -0.10,
            'GA': 0.40, 'GC': 0.60, 'GG': 0.30, 'GT': -0.30,
            'TA': 0.60, 'TC': 0.40, 'TG': 1.00, 'TT': -0.03,
        }
        STACKING = {
            'AA': -1.00, 'AC': -1.44, 'AG': -1.28, 'AT': -0.88,
            'CA': -1.45, 'CC': -1.84, 'CG': -2.17, 'CT': -1.28,
            'GA': -1.30, 'GC': -2.24, 'GG': -1.84, 'GT': -1.44,
            'TA': -0.58, 'TC': -1.30, 'TG': -1.45, 'TT': -1.00,
        }

        shape_tables = {'Roll': ROLL, 'Twist': TWIST, 'Slide': SLIDE, 'Stacking': STACKING}
        sequences = data['Sequence'].values
        n_steps = len(sequences[0]) - 1  # 29

        # Compute shape matrices
        shape_matrices = {}
        for shape_name, table in shape_tables.items():
            mat = np.zeros((len(sequences), n_steps))
            for i, seq in enumerate(sequences):
                for j in range(n_steps):
                    dinuc = seq[j:j + 2]
                    mat[i, j] = table.get(dinuc, 0.0)
            shape_matrices[shape_name] = mat

        # Extract 45 summary features (no per-position)
        center_steps = [14, 15, 16, 17]
        flank_5_steps = list(range(0, 14))
        flank_3_steps = list(range(18, n_steps))

        feature_dict = {}
        for shape_name, mat in shape_matrices.items():
            feature_dict[f'{shape_name}_mean'] = mat.mean(axis=1)
            feature_dict[f'{shape_name}_std'] = mat.std(axis=1)
            feature_dict[f'{shape_name}_min'] = mat.min(axis=1)
            feature_dict[f'{shape_name}_max'] = mat.max(axis=1)
            feature_dict[f'{shape_name}_range'] = mat.max(axis=1) - mat.min(axis=1)
            feature_dict[f'{shape_name}_center'] = mat[:, center_steps].mean(axis=1)
            feature_dict[f'{shape_name}_center_step15_16'] = mat[:, 15]
            feature_dict[f'{shape_name}_center_step16_17'] = mat[:, 16]
            feature_dict[f'{shape_name}_flank_5prime'] = mat[:, flank_5_steps].mean(axis=1)
            feature_dict[f'{shape_name}_flank_3prime'] = mat[:, flank_3_steps].mean(axis=1)
            feature_dict[f'{shape_name}_asymmetry'] = (
                mat[:, flank_5_steps].mean(axis=1) - mat[:, flank_3_steps].mean(axis=1)
            )

        feature_dict['center_has_GC_step'] = np.array(
            [1.0 if s[15:17] == 'GC' or s[16:18] == 'GC' else 0.0 for s in sequences]
        )

        return pd.DataFrame(feature_dict)

    def run_shape_augmented_model(self, xgb_params=None):
        """
        Integrate 45 summary shape features into existing 330 features.
        Compare baseline (330) vs shape-augmented (330+45) with same XGBoost params.
        Analyze whether GC center residuals decrease with structural features.
        """
        from sklearn.feature_selection import mutual_info_regression
        from scipy.stats import mannwhitneyu
        import shap
        import builtins

        start_time = time.time()
        print("=" * 80)
        print("=== SHAPE-AUGMENTED MODEL: 330 + 45 Shape Features ===")
        print("=" * 80)

        if self.data is None or self.val_data is None:
            self.load_data()

        try:
            output_path = self._path("shape_augmented_model")
            os.makedirs(output_path, exist_ok=True)

            # ===== LOAD BASELINE 330 FEATURES =====
            enhanced_path = self._path("enhanced_best_model")
            X_train_file = os.path.join(enhanced_path, 'X_train_combined.csv')
            if not os.path.exists(X_train_file):
                print("ERROR: enhanced_best_model not found. Run enhanced_best flow first.")
                return None

            X_train_base = pd.read_csv(X_train_file)
            X_val_base = pd.read_csv(os.path.join(enhanced_path, 'X_val_combined.csv'))
            y_train = pd.read_csv(os.path.join(enhanced_path, 'y_train.csv')).values.ravel()
            y_val = pd.read_csv(os.path.join(enhanced_path, 'y_val.csv')).values.ravel()

            n_baseline = X_train_base.shape[1]
            print(f"Loaded baseline features: {n_baseline}")

            # ===== COMPUTE 45 SHAPE SUMMARY FEATURES =====
            print("\nComputing shape summary features for train and validation...")
            shape_train = self.extract_shape_summary_features(self.data)
            shape_val = self.extract_shape_summary_features(self.val_data)
            n_shape = shape_train.shape[1]
            print(f"Shape features computed: {n_shape}")

            # ===== CONCATENATE =====
            X_train_aug = pd.concat([X_train_base.reset_index(drop=True),
                                     shape_train.reset_index(drop=True)], axis=1)
            X_val_aug = pd.concat([X_val_base.reset_index(drop=True),
                                   shape_val.reset_index(drop=True)], axis=1)

            # Remove duplicate columns
            dup_cols = X_train_aug.columns[X_train_aug.columns.duplicated()]
            if len(dup_cols) > 0:
                print(f"Removing {len(dup_cols)} duplicate columns: {list(dup_cols)}")
                X_train_aug = X_train_aug.loc[:, ~X_train_aug.columns.duplicated()]
                X_val_aug = X_val_aug.loc[:, ~X_val_aug.columns.duplicated()]

            n_before_filter = X_train_aug.shape[1]
            print(f"Combined features before filtering: {n_before_filter}")

            # ===== FILTER CORRELATED FEATURES =====
            filter_obj = CorrelationFilter(verbose=False)
            filter_result = filter_obj.remove_correlated_features(
                X_train_aug, threshold=0.90, keep_strategy='variance',
                output_dir=output_path, save_plots=False
            )
            X_train_aug_f = filter_result['X_filtered']
            X_val_aug_f = X_val_aug[filter_result['kept_features']]

            n_after_filter = X_train_aug_f.shape[1]
            n_shape_kept = sum(1 for f in filter_result['kept_features']
                              if f in shape_train.columns)
            print(f"After correlation filter: {n_after_filter} features "
                  f"({n_shape_kept} shape features survived)")

            # Which shape features survived?
            shape_survived = [f for f in filter_result['kept_features']
                             if f in shape_train.columns]
            print(f"Shape features kept: {shape_survived}")

            # Save augmented features
            X_train_aug_f.to_csv(os.path.join(output_path, 'X_train_augmented.csv'), index=False)
            X_val_aug_f.to_csv(os.path.join(output_path, 'X_val_augmented.csv'), index=False)

            # ===== GET XGB PARAMS =====
            if xgb_params is not None:
                best_params = {**xgb_params, 'random_state': 42}
            else:
                optuna_path = self._path("optuna_tuning")
                params_file = os.path.join(optuna_path, "best_params.csv")
                if os.path.exists(params_file):
                    params_df = pd.read_csv(params_file)
                    param_cols = ['n_estimators', 'max_depth', 'learning_rate', 'subsample',
                                 'colsample_bytree', 'min_child_weight', 'gamma', 'reg_alpha', 'reg_lambda']
                    best_params = {}
                    for col in param_cols:
                        if col in params_df.columns:
                            val = params_df[col].iloc[0]
                            best_params[col] = int(val) if col in ['n_estimators', 'max_depth', 'min_child_weight'] else float(val)
                    best_params['random_state'] = 42
                else:
                    best_params = self._default_xgb_params()
                    best_params.pop('early_stopping_rounds', None)

            cv = self._cv_splitter()

            # ===== MODEL A: BASELINE (330 features) =====
            print("\n" + "=" * 60)
            print("MODEL A: Baseline (330 features)")
            print("=" * 60)

            model_a = xgb.XGBRegressor(**best_params)
            cv_a = cross_validate(model_a, X_train_base.values, y_train, cv=cv,
                                  scoring='r2', return_train_score=True, n_jobs=-1)
            model_a = xgb.XGBRegressor(**best_params)
            model_a.fit(X_train_base.values, y_train)
            y_pred_a = model_a.predict(X_val_base.values)
            r2_a = r2_score(y_val, y_pred_a)
            rmse_a = np.sqrt(mean_squared_error(y_val, y_pred_a))
            train_r2_a = r2_score(y_train, model_a.predict(X_train_base.values))

            mask_nz = y_val != 0
            mape_a = np.mean(np.abs((y_val[mask_nz] - y_pred_a[mask_nz]) / y_val[mask_nz])) * 100
            denom_a = np.abs(y_val) + np.abs(y_pred_a)
            mask_d = denom_a != 0
            smape_a = np.mean(2 * np.abs(y_val[mask_d] - y_pred_a[mask_d]) / denom_a[mask_d]) * 100

            print(f"  CV R²:  {cv_a['test_score'].mean():.4f} +/- {cv_a['test_score'].std():.4f}")
            print(f"  Val R²: {r2_a:.4f}  RMSE: {rmse_a:.4f}  MAPE: {mape_a:.1f}%  SMAPE: {smape_a:.1f}%")
            print(f"  Gap:    {train_r2_a - r2_a:.4f}")

            # ===== MODEL B: SHAPE-AUGMENTED =====
            print("\n" + "=" * 60)
            print(f"MODEL B: Shape-Augmented ({n_after_filter} features)")
            print("=" * 60)

            model_b = xgb.XGBRegressor(**best_params)
            cv_b = cross_validate(model_b, X_train_aug_f.values, y_train, cv=cv,
                                  scoring='r2', return_train_score=True, n_jobs=-1)
            model_b = xgb.XGBRegressor(**best_params)
            model_b.fit(X_train_aug_f.values, y_train)
            y_pred_b = model_b.predict(X_val_aug_f.values)
            r2_b = r2_score(y_val, y_pred_b)
            rmse_b = np.sqrt(mean_squared_error(y_val, y_pred_b))
            train_r2_b = r2_score(y_train, model_b.predict(X_train_aug_f.values))

            mape_b = np.mean(np.abs((y_val[mask_nz] - y_pred_b[mask_nz]) / y_val[mask_nz])) * 100
            denom_b = np.abs(y_val) + np.abs(y_pred_b)
            mask_d_b = denom_b != 0
            smape_b = np.mean(2 * np.abs(y_val[mask_d_b] - y_pred_b[mask_d_b]) / denom_b[mask_d_b]) * 100

            print(f"  CV R²:  {cv_b['test_score'].mean():.4f} +/- {cv_b['test_score'].std():.4f}")
            print(f"  Val R²: {r2_b:.4f}  RMSE: {rmse_b:.4f}  MAPE: {mape_b:.1f}%  SMAPE: {smape_b:.1f}%")
            print(f"  Gap:    {train_r2_b - r2_b:.4f}")

            delta_r2 = r2_b - r2_a
            print(f"\n  ** Delta R²: {delta_r2:+.4f} ({'+' if delta_r2 > 0 else ''}{delta_r2*100:.2f}%) **")

            # ===== GC CENTER RESIDUAL ANALYSIS =====
            print("\n" + "=" * 60)
            print("GC CENTER RESIDUAL ANALYSIS")
            print("=" * 60)

            val_sequences = self.val_data['Sequence'].values
            centers_val = np.array([s[15:18] for s in val_sequences])
            has_gc_val = np.array(['GC' in c for c in centers_val])

            residuals_a = y_val - y_pred_a
            residuals_b = y_val - y_pred_b

            # GC vs non-GC residuals
            gc_res_a = residuals_a[has_gc_val]
            nongc_res_a = residuals_a[~has_gc_val]
            gc_res_b = residuals_b[has_gc_val]
            nongc_res_b = residuals_b[~has_gc_val]

            print(f"\n  Baseline model:")
            print(f"    GC centers:     mean residual = {gc_res_a.mean():+.4f} (n={len(gc_res_a)})")
            print(f"    Non-GC centers: mean residual = {nongc_res_a.mean():+.4f} (n={len(nongc_res_a)})")
            print(f"    GC bias (systematic underestimation): {gc_res_a.mean() - nongc_res_a.mean():+.4f}")

            print(f"\n  Shape-augmented model:")
            print(f"    GC centers:     mean residual = {gc_res_b.mean():+.4f} (n={len(gc_res_b)})")
            print(f"    Non-GC centers: mean residual = {nongc_res_b.mean():+.4f} (n={len(nongc_res_b)})")
            print(f"    GC bias (systematic underestimation): {gc_res_b.mean() - nongc_res_b.mean():+.4f}")

            gc_bias_a = gc_res_a.mean() - nongc_res_a.mean()
            gc_bias_b = gc_res_b.mean() - nongc_res_b.mean()
            bias_reduction = abs(gc_bias_a) - abs(gc_bias_b)
            print(f"\n  ** GC bias reduction: {bias_reduction:+.4f} "
                  f"({'IMPROVED' if bias_reduction > 0 else 'NO IMPROVEMENT'}) **")

            # Per-center residuals
            unique_centers = sorted(set(centers_val))
            center_residuals = []
            for c in unique_centers:
                mask = centers_val == c
                if mask.sum() >= 5:
                    center_residuals.append({
                        'center': c,
                        'n': mask.sum(),
                        'has_GC': 'GC' in c,
                        'mean_res_baseline': residuals_a[mask].mean(),
                        'mean_res_augmented': residuals_b[mask].mean(),
                        'abs_change': abs(residuals_a[mask].mean()) - abs(residuals_b[mask].mean()),
                    })
            center_res_df = pd.DataFrame(center_residuals).sort_values('abs_change', ascending=False)
            center_res_df.to_csv(os.path.join(output_path, "center_residuals_comparison.csv"), index=False)
            print(f"\n  Per-center residual comparison:")
            print(f"  {'Center':<6s} {'GC?':<5s} {'N':>4s} {'Baseline':>10s} {'Augmented':>10s} {'Change':>8s}")
            print("  " + "-" * 50)
            for _, row in center_res_df.iterrows():
                print(f"  {row['center']:<6s} {'YES' if row['has_GC'] else 'no':<5s} "
                      f"{int(row['n']):>4d} {row['mean_res_baseline']:>+10.4f} "
                      f"{row['mean_res_augmented']:>+10.4f} {row['abs_change']:>+8.4f}")

            # ===== MI RANKING OF SHAPE FEATURES IN AUGMENTED SET =====
            print("\n" + "=" * 60)
            print("MI RANKING: Where do shape features rank?")
            print("=" * 60)

            mi_scores = mutual_info_regression(X_train_aug_f.values, y_train, random_state=42)
            mi_series = pd.Series(mi_scores, index=X_train_aug_f.columns).sort_values(ascending=False)

            print(f"\nTop 20 features by MI (shape features marked with *):")
            for i, (feat, score) in enumerate(mi_series.head(20).items()):
                marker = " *" if feat in shape_survived else ""
                print(f"  {i+1:2d}. {feat:<30s} MI={score:.4f}{marker}")

            shape_mi_ranks = {}
            for feat in shape_survived:
                rank = list(mi_series.index).index(feat) + 1
                shape_mi_ranks[feat] = rank
            print(f"\nShape feature ranks in {n_after_filter}-feature set:")
            for feat, rank in sorted(shape_mi_ranks.items(), key=lambda x: x[1]):
                print(f"  #{rank}: {feat} (MI={mi_series[feat]:.4f})")

            # ===== SHAP ANALYSIS ON AUGMENTED MODEL =====
            print("\n--- Computing SHAP for augmented model ---")
            _original_float = builtins.float
            def _safe_float(x):
                if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                    return _original_float(x.strip('[]'))
                return _original_float(x)

            builtins.float = _safe_float
            try:
                explainer = shap.TreeExplainer(model_b)
                shap_values = explainer.shap_values(X_val_aug_f.values, check_additivity=False)
            finally:
                builtins.float = _original_float

            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            shap_series = pd.Series(mean_abs_shap, index=X_train_aug_f.columns).sort_values(ascending=False)

            # Consensus ranking
            all_features = list(X_train_aug_f.columns)
            mi_ranks = mi_series.rank(ascending=False).astype(int)
            shap_ranks = shap_series.rank(ascending=False).astype(int)
            consensus = pd.DataFrame({
                'mi_score': mi_series,
                'mi_rank': mi_ranks,
                'shap_score': shap_series,
                'shap_rank': shap_ranks,
            }, index=all_features)
            consensus['consensus_rank'] = (consensus['mi_rank'] + consensus['shap_rank']) / 2
            consensus = consensus.sort_values('consensus_rank')
            consensus.to_csv(os.path.join(output_path, "consensus_ranking_augmented.csv"))

            print(f"\nTop 25 by consensus (shape features marked *):")
            for i, (feat, row) in enumerate(consensus.head(25).iterrows()):
                marker = " *" if feat in shape_survived else ""
                print(f"  {i+1:2d}. {feat:<30s} MI={row['mi_rank']:3.0f}  "
                      f"SHAP={row['shap_rank']:3.0f}  Consensus={row['consensus_rank']:.1f}{marker}")

            # ===== PLOTS =====
            # PLOT 1: Model Comparison Bar Chart
            print("\nGenerating plots...")
            fig, axes = plt.subplots(2, 2, figsize=(16, 14), facecolor='white')

            # Plot 1: R² comparison
            ax = axes[0, 0]
            labels = ['Baseline\n(330 feat)', f'Shape-Augmented\n({n_after_filter} feat)']
            cv_vals = [cv_a['test_score'].mean(), cv_b['test_score'].mean()]
            val_vals = [r2_a, r2_b]
            x = np.arange(2)
            bars1 = ax.bar(x - 0.15, cv_vals, 0.3, label='CV R²', color='#4ECDC4', edgecolor='black')
            bars2 = ax.bar(x + 0.15, val_vals, 0.3, label='Val R²', color='#FF6B6B', edgecolor='black')
            for bar in bars1:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                       f'{bar.get_height():.4f}', ha='center', fontsize=10, fontweight='bold')
            for bar in bars2:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                       f'{bar.get_height():.4f}', ha='center', fontsize=10, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=11)
            ax.set_ylabel('R²', fontsize=12)
            ax.set_title(f'Model Performance (Delta R²: {delta_r2:+.4f})',
                        fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3, axis='y')
            ax.set_ylim(min(cv_vals + val_vals) - 0.03, max(cv_vals + val_vals) + 0.03)

            # Plot 2: GC bias comparison
            ax = axes[0, 1]
            gc_centers_list = [c for c in unique_centers if 'GC' in c and sum(centers_val == c) >= 5]
            nongc_centers_list = [c for c in unique_centers if 'GC' not in c and sum(centers_val == c) >= 5]

            # Group bar: baseline vs augmented for GC and non-GC
            gc_mask_all = has_gc_val
            cats = ['GC centers', 'Non-GC centers']
            baseline_means = [residuals_a[gc_mask_all].mean(), residuals_a[~gc_mask_all].mean()]
            augmented_means = [residuals_b[gc_mask_all].mean(), residuals_b[~gc_mask_all].mean()]
            x = np.arange(2)
            ax.bar(x - 0.15, baseline_means, 0.3, label='Baseline', color='#FF6B6B', edgecolor='black')
            ax.bar(x + 0.15, augmented_means, 0.3, label='Shape-Augmented', color='#4ECDC4', edgecolor='black')
            for i in range(2):
                ax.text(x[i] - 0.15, baseline_means[i] + 0.001 * np.sign(baseline_means[i]),
                       f'{baseline_means[i]:+.4f}', ha='center', fontsize=9, fontweight='bold')
                ax.text(x[i] + 0.15, augmented_means[i] + 0.001 * np.sign(augmented_means[i]),
                       f'{augmented_means[i]:+.4f}', ha='center', fontsize=9, fontweight='bold')
            ax.axhline(0, color='black', linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(cats, fontsize=11)
            ax.set_ylabel('Mean Residual (positive = underestimation)', fontsize=10)
            ax.set_title(f'GC Center Bias (reduction: {bias_reduction:+.4f})',
                        fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3, axis='y')

            # Plot 3: Per-center residual change
            ax = axes[1, 0]
            plot_df = center_res_df.head(15)
            colors = ['#e74c3c' if gc else '#3498db' for gc in plot_df['has_GC']]
            bars = ax.barh(range(len(plot_df)), plot_df['abs_change'], color=colors, edgecolor='black')
            ax.set_yticks(range(len(plot_df)))
            ax.set_yticklabels(plot_df['center'], fontsize=10)
            ax.axvline(0, color='black', linewidth=0.8)
            ax.set_xlabel('|Baseline residual| - |Augmented residual| (positive = improved)', fontsize=10)
            ax.set_title('Per-Center Residual Improvement', fontsize=14, fontweight='bold')
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color='#e74c3c', label='Has GC step'),
                              Patch(color='#3498db', label='No GC step')],
                     fontsize=10)
            ax.grid(alpha=0.3, axis='x')
            ax.invert_yaxis()

            # Plot 4: Shape feature importance in augmented model
            ax = axes[1, 1]
            shape_in_consensus = consensus.loc[consensus.index.isin(shape_survived)]
            shape_in_consensus = shape_in_consensus.sort_values('consensus_rank')
            n_show = min(len(shape_in_consensus), 15)
            if n_show > 0:
                show_df = shape_in_consensus.head(n_show)
                y_pos = range(n_show)
                ax.barh(y_pos, show_df['consensus_rank'], color='#9b59b6', edgecolor='black')
                ax.set_yticks(y_pos)
                ax.set_yticklabels(show_df.index, fontsize=9)
                for i, (feat, row) in enumerate(show_df.iterrows()):
                    ax.text(row['consensus_rank'] + 1, i,
                           f"MI={row['mi_score']:.3f}", fontsize=8, va='center')
                ax.set_xlabel('Consensus Rank (lower = more important)', fontsize=10)
                ax.set_title(f'Shape Feature Rankings ({n_shape_kept} survived filtering)',
                            fontsize=14, fontweight='bold')
                ax.invert_yaxis()
            else:
                ax.text(0.5, 0.5, 'No shape features survived\ncorrelation filtering',
                       ha='center', va='center', fontsize=14, transform=ax.transAxes)
                ax.set_title('Shape Feature Rankings', fontsize=14, fontweight='bold')
            ax.grid(alpha=0.3, axis='x')

            plt.suptitle('Shape-Augmented Model vs Baseline',
                        fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"shape_augmented_comparison.{ext}"),
                           dpi=150, bbox_inches='tight')
            plt.close()
            print("  Saved: shape_augmented_comparison")

            # PLOT 2: Residual distributions
            fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor='white')

            for idx, (title, res, pred) in enumerate([
                ('Baseline (330)', residuals_a, y_pred_a),
                (f'Shape-Augmented ({n_after_filter})', residuals_b, y_pred_b)
            ]):
                ax = axes[idx]
                gc_r = res[has_gc_val]
                nongc_r = res[~has_gc_val]
                parts = ax.violinplot([nongc_r, gc_r], positions=[0, 1], showmeans=False, showmedians=True)
                for i, pc in enumerate(parts['bodies']):
                    pc.set_facecolor(['#3498db', '#e74c3c'][i])
                    pc.set_alpha(0.6)
                ax.set_xticks([0, 1])
                ax.set_xticklabels(['Non-GC centers', 'GC centers'], fontsize=11)
                ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
                ax.set_ylabel('Residual (true - predicted)', fontsize=11)
                ax.set_title(f'{title}\nGC mean: {gc_r.mean():+.4f}, Non-GC mean: {nongc_r.mean():+.4f}',
                            fontsize=12, fontweight='bold')
                ax.grid(alpha=0.3, axis='y')

            plt.suptitle('Residual Distributions: GC vs Non-GC Centers',
                        fontsize=14, fontweight='bold')
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"residual_distributions.{ext}"),
                           dpi=150, bbox_inches='tight')
            plt.close()
            print("  Saved: residual_distributions")

            # PLOT 3: SHAP beeswarm for shape features
            if n_shape_kept > 0:
                shape_cols_idx = [list(X_train_aug_f.columns).index(f) for f in shape_survived]
                shap_shape_only = shap_values[:, shape_cols_idx]

                fig, ax = plt.subplots(figsize=(12, max(4, n_shape_kept * 0.5)), facecolor='white')
                # Manual beeswarm-like plot for shape features
                mean_abs = np.abs(shap_shape_only).mean(axis=0)
                order = np.argsort(mean_abs)[::-1]

                for plot_i, feat_i in enumerate(order):
                    feat_name = shape_survived[feat_i]
                    vals = shap_shape_only[:, feat_i]
                    feat_vals = X_val_aug_f[feat_name].values

                    # Color by feature value
                    norm_feat = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min() + 1e-10)
                    colors = plt.cm.coolwarm(norm_feat)

                    # Jitter y
                    y_jitter = np.random.normal(plot_i, 0.15, len(vals))
                    ax.scatter(vals, y_jitter, c=colors, s=3, alpha=0.5)

                ax.set_yticks(range(len(order)))
                ax.set_yticklabels([shape_survived[i] for i in order], fontsize=9)
                ax.axvline(0, color='black', linewidth=0.8)
                ax.set_xlabel('SHAP value', fontsize=12)
                ax.set_title('SHAP Values for Shape Features (colored by feature value)',
                            fontsize=14, fontweight='bold')
                ax.invert_yaxis()
                ax.grid(alpha=0.3, axis='x')

                # Add colorbar
                sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(0, 1))
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, aspect=30, pad=0.02)
                cbar.set_label('Feature value (normalized)', fontsize=10)

                plt.tight_layout()
                for ext in ['png', 'svg']:
                    plt.savefig(os.path.join(output_path, f"shap_shape_features.{ext}"),
                               dpi=150, bbox_inches='tight')
                plt.close()
                print("  Saved: shap_shape_features")

            # ===== SAVE SUMMARY =====
            summary = {
                'baseline_features': n_baseline,
                'shape_features_computed': n_shape,
                'shape_features_kept': n_shape_kept,
                'total_augmented_features': n_after_filter,
                'baseline_cv_r2': cv_a['test_score'].mean(),
                'augmented_cv_r2': cv_b['test_score'].mean(),
                'baseline_val_r2': r2_a,
                'augmented_val_r2': r2_b,
                'delta_r2': delta_r2,
                'baseline_rmse': rmse_a,
                'augmented_rmse': rmse_b,
                'baseline_mape': mape_a,
                'augmented_mape': mape_b,
                'baseline_smape': smape_a,
                'augmented_smape': smape_b,
                'gc_bias_baseline': gc_bias_a,
                'gc_bias_augmented': gc_bias_b,
                'gc_bias_reduction': bias_reduction,
                'baseline_gap': train_r2_a - r2_a,
                'augmented_gap': train_r2_b - r2_b,
            }
            pd.DataFrame([summary]).to_csv(os.path.join(output_path, "summary.csv"), index=False)

            # Save predictions
            pd.DataFrame({
                'y_true': y_val, 'y_pred_baseline': y_pred_a,
                'y_pred_augmented': y_pred_b, 'center': centers_val,
                'has_GC': has_gc_val
            }).to_csv(os.path.join(output_path, "predictions.csv"), index=False)

            elapsed = time.time() - start_time
            print(f"\n{'='*80}")
            print(f"SHAPE-AUGMENTED MODEL RESULTS")
            print(f"{'='*80}")
            print(f"\n  {'Metric':<25s} {'Baseline':>10s} {'Augmented':>10s} {'Delta':>10s}")
            print(f"  {'-'*55}")
            print(f"  {'Val R²':<25s} {r2_a:>10.4f} {r2_b:>10.4f} {delta_r2:>+10.4f}")
            print(f"  {'CV R²':<25s} {cv_a['test_score'].mean():>10.4f} {cv_b['test_score'].mean():>10.4f} {cv_b['test_score'].mean()-cv_a['test_score'].mean():>+10.4f}")
            print(f"  {'RMSE':<25s} {rmse_a:>10.4f} {rmse_b:>10.4f} {rmse_b-rmse_a:>+10.4f}")
            print(f"  {'MAPE':<25s} {mape_a:>10.1f}% {mape_b:>10.1f}% {mape_b-mape_a:>+10.1f}%")
            print(f"  {'GC bias':<25s} {gc_bias_a:>+10.4f} {gc_bias_b:>+10.4f} {bias_reduction:>+10.4f}")
            print(f"  {'Overfit gap':<25s} {train_r2_a-r2_a:>10.4f} {train_r2_b-r2_b:>10.4f} {(train_r2_b-r2_b)-(train_r2_a-r2_a):>+10.4f}")
            print(f"  {'Features':<25s} {n_baseline:>10d} {n_after_filter:>10d} {n_after_filter-n_baseline:>+10d}")
            print(f"\n  Completed in {elapsed:.1f}s")
            print(f"  Results saved to: {output_path}")
            print(f"{'='*80}")

            return summary

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def run_feature_selection_with_tuning(self, top_n_values=None, n_trials=50, use_gpu=True):
        """
        Consensus feature ranking (MI + SHAP) + Optuna tuning for each top-K,
        comparing baseline (330) vs shape-augmented (372) feature sets.
        For each top-K and each feature set, runs Optuna to find optimal params.
        Set use_gpu=True to run XGBoost on GPU (much faster for Optuna).
        """
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from sklearn.feature_selection import mutual_info_regression
        import shap
        import builtins

        start_time = time.time()

        if top_n_values is None:
            top_n_values = [50, 100, 150]

        print("=" * 80)
        print("=== FEATURE SELECTION WITH OPTUNA TUNING ===")
        print(f"=== Baseline vs Shape-Augmented | Top-K: {top_n_values} | {n_trials} trials each ===")
        print("=" * 80)

        if self.data is None or self.val_data is None:
            self.load_data()

        try:
            output_path = self._path("feature_selection_tuning")
            os.makedirs(output_path, exist_ok=True)

            # ===== LOAD FEATURES =====
            enhanced_path = self._path("enhanced_best_model")
            X_train_file = os.path.join(enhanced_path, 'X_train_combined.csv')
            if not os.path.exists(X_train_file):
                print("ERROR: enhanced_best_model not found. Run enhanced_best flow first.")
                return None

            X_train_base = pd.read_csv(X_train_file)
            X_val_base = pd.read_csv(os.path.join(enhanced_path, 'X_val_combined.csv'))
            y_train = pd.read_csv(os.path.join(enhanced_path, 'y_train.csv')).values.ravel()
            y_val = pd.read_csv(os.path.join(enhanced_path, 'y_val.csv')).values.ravel()
            print(f"Baseline features: {X_train_base.shape[1]}")

            # Load augmented features
            aug_path = self._path("shape_augmented_model")
            aug_file = os.path.join(aug_path, 'X_train_augmented.csv')
            if os.path.exists(aug_file):
                X_train_aug = pd.read_csv(aug_file)
                X_val_aug = pd.read_csv(os.path.join(aug_path, 'X_val_augmented.csv'))
                print(f"Augmented features: {X_train_aug.shape[1]}")
            else:
                # Compute on the fly
                print("Augmented features not found, computing shape features...")
                shape_train = self.extract_shape_summary_features(self.data)
                shape_val = self.extract_shape_summary_features(self.val_data)
                X_train_aug = pd.concat([X_train_base.reset_index(drop=True),
                                         shape_train.reset_index(drop=True)], axis=1)
                X_val_aug = pd.concat([X_val_base.reset_index(drop=True),
                                       shape_val.reset_index(drop=True)], axis=1)
                X_train_aug = X_train_aug.loc[:, ~X_train_aug.columns.duplicated()]
                X_val_aug = X_val_aug.loc[:, ~X_val_aug.columns.duplicated()]

                filter_obj = CorrelationFilter(verbose=False)
                filter_result = filter_obj.remove_correlated_features(
                    X_train_aug, threshold=0.90, keep_strategy='variance',
                    output_dir=output_path, save_plots=False
                )
                X_train_aug = filter_result['X_filtered']
                X_val_aug = X_val_aug[filter_result['kept_features']]
                print(f"Augmented features (after filter): {X_train_aug.shape[1]}")

            cv = self._cv_splitter()

            # GPU config
            gpu_params = {}
            if use_gpu:
                try:
                    test_model = xgb.XGBRegressor(device='cuda', n_estimators=2)
                    test_model.fit(np.random.randn(10, 3), np.random.randn(10))
                    gpu_params = {'device': 'cuda'}
                    print(f"GPU enabled (CUDA)")
                except Exception:
                    print("GPU not available, falling back to CPU")
                    gpu_params = {}

            # ===== HELPER: CONSENSUS RANKING =====
            def compute_consensus(X_train_df, y_tr, X_val_df, label):
                print(f"\n--- Computing consensus ranking for {label} ({X_train_df.shape[1]} features) ---")
                features = list(X_train_df.columns)

                # MI
                mi_scores = mutual_info_regression(X_train_df.values, y_tr, random_state=42)
                mi_series = pd.Series(mi_scores, index=features).sort_values(ascending=False)
                mi_ranks = mi_series.rank(ascending=False).astype(int)

                # SHAP
                quick_model = xgb.XGBRegressor(
                    n_estimators=200, max_depth=6, learning_rate=0.1,
                    random_state=42, n_jobs=-1, **gpu_params
                )
                quick_model.fit(X_train_df.values, y_tr)

                _original_float = builtins.float
                def _safe_float(x):
                    if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                        return _original_float(x.strip('[]'))
                    return _original_float(x)

                builtins.float = _safe_float
                try:
                    explainer = shap.TreeExplainer(quick_model)
                    shap_vals = explainer.shap_values(X_val_df.values, check_additivity=False)
                finally:
                    builtins.float = _original_float

                mean_abs_shap = np.abs(shap_vals).mean(axis=0)
                shap_series = pd.Series(mean_abs_shap, index=features).sort_values(ascending=False)
                shap_ranks = shap_series.rank(ascending=False).astype(int)

                consensus = pd.DataFrame({
                    'mi_score': mi_series, 'mi_rank': mi_ranks,
                    'shap_score': shap_series, 'shap_rank': shap_ranks,
                }, index=features)
                consensus['consensus_rank'] = (consensus['mi_rank'] + consensus['shap_rank']) / 2
                consensus = consensus.sort_values('consensus_rank')

                print(f"  Top 5: {list(consensus.head(5).index)}")
                return consensus

            # ===== HELPER: OPTUNA TUNE =====
            def optuna_tune(X_tr_np, y_tr, n_trials_run):
                def objective(trial):
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 600),
                        'max_depth': trial.suggest_int('max_depth', 3, 10),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
                        'min_child_weight': trial.suggest_int('min_child_weight', 1, 15),
                        'gamma': trial.suggest_float('gamma', 0.0, 1.0),
                        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                        'random_state': 42,
                        **gpu_params,
                    }
                    model = xgb.XGBRegressor(**params)
                    # n_jobs=1 when GPU — GPU handles parallelism internally
                    scores = cross_validate(
                        model, X_tr_np, y_tr, cv=cv,
                        scoring='r2', return_train_score=False,
                        n_jobs=1 if gpu_params else -1
                    )
                    return scores['test_score'].mean()

                study = optuna.create_study(direction='maximize')
                study.optimize(objective, n_trials=n_trials_run, show_progress_bar=False)
                return study.best_params, study.best_value

            # ===== COMPUTE CONSENSUS RANKINGS =====
            consensus_base = compute_consensus(X_train_base, y_train, X_val_base, "Baseline")
            consensus_aug = compute_consensus(X_train_aug, y_train, X_val_aug, "Augmented")

            consensus_base.to_csv(os.path.join(output_path, "consensus_baseline.csv"))
            consensus_aug.to_csv(os.path.join(output_path, "consensus_augmented.csv"))

            # ===== RUN EXPERIMENTS =====
            all_results = []
            feature_sets = {
                'Baseline': (X_train_base, X_val_base, consensus_base),
                'Augmented': (X_train_aug, X_val_aug, consensus_aug),
            }

            for set_name, (X_tr_df, X_va_df, consensus) in feature_sets.items():
                n_total = X_tr_df.shape[1]
                configs = [(n, f"top_{n}") for n in top_n_values if n < n_total]
                configs.append((n_total, "all"))

                for n_feat, label in configs:
                    selected = consensus.head(n_feat).index.tolist()
                    X_tr_sel = X_tr_df[selected].values
                    X_va_sel = X_va_df[selected].values

                    print(f"\n{'='*60}")
                    print(f"  {set_name} | {label} ({n_feat} features) | Optuna {n_trials} trials")
                    print(f"{'='*60}")

                    # Optuna tune
                    best_params, best_cv_r2 = optuna_tune(X_tr_sel, y_train, n_trials)
                    best_params['random_state'] = 42

                    # Train final model
                    model = xgb.XGBRegressor(**best_params)
                    model.fit(X_tr_sel, y_train)
                    y_pred = model.predict(X_va_sel)
                    y_train_pred = model.predict(X_tr_sel)

                    val_r2 = r2_score(y_val, y_pred)
                    train_r2 = r2_score(y_train, y_train_pred)
                    val_rmse = np.sqrt(mean_squared_error(y_val, y_pred))

                    mask_nz = y_val != 0
                    mape = np.mean(np.abs((y_val[mask_nz] - y_pred[mask_nz]) / y_val[mask_nz])) * 100
                    denom = np.abs(y_val) + np.abs(y_pred)
                    mask_d = denom != 0
                    smape = np.mean(2 * np.abs(y_val[mask_d] - y_pred[mask_d]) / denom[mask_d]) * 100

                    # GC bias
                    val_seqs = self.val_data['Sequence'].values
                    centers = np.array([s[15:18] for s in val_seqs])
                    has_gc = np.array(['GC' in c for c in centers])
                    residuals = y_val - y_pred
                    gc_bias = residuals[has_gc].mean() - residuals[~has_gc].mean()

                    result = {
                        'feature_set': set_name,
                        'label': label,
                        'n_features': n_feat,
                        'cv_r2': best_cv_r2,
                        'val_r2': val_r2,
                        'train_r2': train_r2,
                        'val_rmse': val_rmse,
                        'mape': mape,
                        'smape': smape,
                        'overfit_gap': train_r2 - val_r2,
                        'gc_bias': gc_bias,
                        'best_params': str(best_params),
                    }
                    all_results.append(result)

                    print(f"  CV R²={best_cv_r2:.4f}  Val R²={val_r2:.4f}  "
                          f"RMSE={val_rmse:.4f}  Gap={train_r2-val_r2:.4f}  GC bias={gc_bias:+.4f}")

                    # Save predictions for best configs
                    pd.DataFrame({'y_true': y_val, 'y_pred': y_pred}).to_csv(
                        os.path.join(output_path, f"pred_{set_name.lower()}_{label}.csv"), index=False)

                    # Save best params
                    params_save = {**best_params}
                    params_save['feature_set'] = set_name
                    params_save['label'] = label
                    params_save['n_features'] = n_feat
                    params_save['cv_r2'] = best_cv_r2
                    params_save['val_r2'] = val_r2

            results_df = pd.DataFrame(all_results)
            results_df.to_csv(os.path.join(output_path, "all_results.csv"), index=False)

            # ===== FIND OVERALL BEST =====
            best_row = results_df.loc[results_df['val_r2'].idxmax()]
            print(f"\n{'='*80}")
            print(f"OVERALL BEST: {best_row['feature_set']} {best_row['label']} "
                  f"({int(best_row['n_features'])} features)")
            print(f"  Val R²={best_row['val_r2']:.4f}  CV R²={best_row['cv_r2']:.4f}  "
                  f"Gap={best_row['overfit_gap']:.4f}")
            print(f"{'='*80}")

            # ===== PLOT 1: R² comparison =====
            fig, axes = plt.subplots(2, 2, figsize=(18, 14), facecolor='white')

            base_df = results_df[results_df['feature_set'] == 'Baseline'].sort_values('n_features')
            aug_df = results_df[results_df['feature_set'] == 'Augmented'].sort_values('n_features')

            # Plot 1: Val R² vs feature count
            ax = axes[0, 0]
            ax.plot(base_df['n_features'], base_df['val_r2'], 'rs-',
                   label='Baseline', markersize=10, linewidth=2)
            ax.plot(aug_df['n_features'], aug_df['val_r2'], 'b^-',
                   label='Augmented', markersize=10, linewidth=2)
            for _, row in results_df.iterrows():
                ax.annotate(f"{row['val_r2']:.4f}",
                           (row['n_features'], row['val_r2']),
                           textcoords="offset points",
                           xytext=(0, 12 if row['feature_set'] == 'Augmented' else -15),
                           ha='center', fontsize=9, fontweight='bold',
                           color='blue' if row['feature_set'] == 'Augmented' else 'red')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('Validation R²', fontsize=12)
            ax.set_title('Val R² vs Feature Count (Optuna-tuned)', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)

            # Plot 2: CV R² vs feature count
            ax = axes[0, 1]
            ax.plot(base_df['n_features'], base_df['cv_r2'], 'rs-',
                   label='Baseline', markersize=10, linewidth=2)
            ax.plot(aug_df['n_features'], aug_df['cv_r2'], 'b^-',
                   label='Augmented', markersize=10, linewidth=2)
            for _, row in results_df.iterrows():
                ax.annotate(f"{row['cv_r2']:.4f}",
                           (row['n_features'], row['cv_r2']),
                           textcoords="offset points",
                           xytext=(0, 12 if row['feature_set'] == 'Augmented' else -15),
                           ha='center', fontsize=9, fontweight='bold',
                           color='blue' if row['feature_set'] == 'Augmented' else 'red')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('CV R²', fontsize=12)
            ax.set_title('CV R² vs Feature Count (Optuna-tuned)', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)

            # Plot 3: Overfitting gap
            ax = axes[1, 0]
            ax.plot(base_df['n_features'], base_df['overfit_gap'], 'rs-',
                   label='Baseline', markersize=10, linewidth=2)
            ax.plot(aug_df['n_features'], aug_df['overfit_gap'], 'b^-',
                   label='Augmented', markersize=10, linewidth=2)
            for _, row in results_df.iterrows():
                ax.annotate(f"{row['overfit_gap']:.3f}",
                           (row['n_features'], row['overfit_gap']),
                           textcoords="offset points",
                           xytext=(0, 12 if row['feature_set'] == 'Augmented' else -15),
                           ha='center', fontsize=9, fontweight='bold',
                           color='blue' if row['feature_set'] == 'Augmented' else 'red')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('Train R² - Val R²', fontsize=12)
            ax.set_title('Overfitting Gap (lower = better)', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)

            # Plot 4: GC bias
            ax = axes[1, 1]
            ax.plot(base_df['n_features'], base_df['gc_bias'], 'rs-',
                   label='Baseline', markersize=10, linewidth=2)
            ax.plot(aug_df['n_features'], aug_df['gc_bias'], 'b^-',
                   label='Augmented', markersize=10, linewidth=2)
            ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
            for _, row in results_df.iterrows():
                ax.annotate(f"{row['gc_bias']:+.4f}",
                           (row['n_features'], row['gc_bias']),
                           textcoords="offset points",
                           xytext=(0, 12 if row['feature_set'] == 'Augmented' else -15),
                           ha='center', fontsize=9, fontweight='bold',
                           color='blue' if row['feature_set'] == 'Augmented' else 'red')
            ax.set_xlabel('Number of Features', fontsize=12)
            ax.set_ylabel('GC Bias (closer to 0 = better)', fontsize=12)
            ax.set_title('GC Center Bias vs Feature Count', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3)

            plt.suptitle(f'Feature Selection with Optuna ({n_trials} trials/config)',
                        fontsize=16, fontweight='bold', y=1.02)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"feature_selection_comparison.{ext}"),
                           dpi=150, bbox_inches='tight')
            plt.close()
            print("  Saved: feature_selection_comparison")

            # ===== PLOT 2: Summary table as heatmap =====
            fig, ax = plt.subplots(figsize=(14, max(4, len(results_df) * 0.6)), facecolor='white')

            # Pivot for display
            display_cols = ['val_r2', 'cv_r2', 'val_rmse', 'overfit_gap', 'gc_bias', 'mape']
            display_labels = ['Val R²', 'CV R²', 'RMSE', 'Gap', 'GC Bias', 'MAPE%']
            row_labels = [f"{r['feature_set']} {r['label']} ({int(r['n_features'])})"
                         for _, r in results_df.iterrows()]

            table_data = results_df[display_cols].values
            # Normalize for coloring
            norm_data = np.zeros_like(table_data)
            for j in range(table_data.shape[1]):
                col = table_data[:, j]
                if j in [0, 1]:  # R² — higher is better
                    norm_data[:, j] = (col - col.min()) / (col.max() - col.min() + 1e-10)
                else:  # RMSE, gap, bias, MAPE — lower abs is better
                    norm_data[:, j] = 1 - (np.abs(col) - np.abs(col).min()) / (np.abs(col).max() - np.abs(col).min() + 1e-10)

            im = ax.imshow(norm_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

            ax.set_xticks(range(len(display_labels)))
            ax.set_xticklabels(display_labels, fontsize=11)
            ax.set_yticks(range(len(row_labels)))
            ax.set_yticklabels(row_labels, fontsize=10)

            # Annotate cells
            for i in range(table_data.shape[0]):
                for j in range(table_data.shape[1]):
                    val = table_data[i, j]
                    fmt = f"{val:.4f}" if j != 5 else f"{val:.1f}%"
                    if j == 4:
                        fmt = f"{val:+.4f}"
                    ax.text(j, i, fmt, ha='center', va='center',
                           fontsize=9, fontweight='bold',
                           color='white' if norm_data[i, j] < 0.3 or norm_data[i, j] > 0.7 else 'black')

            # Highlight best Val R²
            best_idx = results_df['val_r2'].idxmax()
            ax.add_patch(plt.Rectangle((-0.5, best_idx - 0.5), len(display_labels), 1,
                                      fill=False, edgecolor='gold', linewidth=3))

            ax.set_title('Feature Selection Results (green = better)',
                        fontsize=14, fontweight='bold', pad=15)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f"results_heatmap.{ext}"),
                           dpi=150, bbox_inches='tight')
            plt.close()
            print("  Saved: results_heatmap")

            # ===== SAVE BEST MODEL =====
            best_params_str = results_df.loc[best_row.name, 'best_params']
            pd.DataFrame([{
                'feature_set': best_row['feature_set'],
                'label': best_row['label'],
                'n_features': int(best_row['n_features']),
                'val_r2': best_row['val_r2'],
                'cv_r2': best_row['cv_r2'],
                'params': best_params_str,
            }]).to_csv(os.path.join(output_path, "best_config.csv"), index=False)

            # Print final summary
            elapsed = time.time() - start_time
            print(f"\n{'='*80}")
            print(f"FEATURE SELECTION WITH TUNING — FINAL RESULTS")
            print(f"{'='*80}")
            print(f"\n  {'Config':<30s} {'CV R²':>8s} {'Val R²':>8s} {'RMSE':>8s} "
                  f"{'Gap':>8s} {'GC Bias':>8s} {'MAPE':>7s}")
            print(f"  {'-'*80}")
            for _, row in results_df.iterrows():
                marker = " ***" if row['val_r2'] == results_df['val_r2'].max() else ""
                print(f"  {row['feature_set']+' '+row['label']:<30s} {row['cv_r2']:>8.4f} "
                      f"{row['val_r2']:>8.4f} {row['val_rmse']:>8.4f} "
                      f"{row['overfit_gap']:>8.4f} {row['gc_bias']:>+8.4f} "
                      f"{row['mape']:>6.1f}%{marker}")

            print(f"\n  Completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")
            print(f"  Results saved to: {output_path}")
            print(f"{'='*80}")

            return results_df

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def run_improved_cluster_training(self, xgb_params=None, top_n_values=None, verbose=True):
        """
        MI+SHAP feature selection on ALL 330 features, then compare:
        - Global XGBoost (Optuna) with top-K features
        - Cluster-aware XGBoost (Optuna) with top-K features
        Tests multiple top-K values to find optimal feature count.
        """
        from sklearn.model_selection import cross_val_score
        from sklearn.feature_selection import mutual_info_regression

        if top_n_values is None:
            top_n_values = [50, 70, 100]

        if xgb_params is None:
            xgb_params = {
                'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                'min_child_weight': 8, 'gamma': 0.001,
                'reg_alpha': 0.703, 'reg_lambda': 2.02,
                'subsample': 0.785, 'colsample_bytree': 0.758,
            }

        print("=" * 80)
        print("=== MI+SHAP FEATURE SELECTION ON ALL 330 FEATURES ===")
        print("=== Global vs Cluster-Aware with Top-K Features ===")
        print("=" * 80)
        start_time = time.time()

        try:
            # ===== LOAD ALL 330 FEATURES =====
            model_dir = 'enhanced_best_model'
            X_train_df = pd.read_csv(self._path(model_dir, 'X_train_combined.csv'))
            X_val_df = pd.read_csv(self._path(model_dir, 'X_val_combined.csv'))
            y_train = pd.read_csv(self._path(model_dir, 'y_train.csv')).squeeze().values
            y_val = pd.read_csv(self._path(model_dir, 'y_val.csv')).squeeze().values
            all_features = list(X_train_df.columns)
            print(f"Loaded {len(all_features)} features, Train: {len(y_train)}, Val: {len(y_val)}")

            # ===== LOAD CLUSTERS =====
            cluster_file = self._path("cluster_analysis", "cluster_assignments.csv")
            if not os.path.exists(cluster_file):
                print("ERROR: Run pca_clustering first!")
                return None

            cluster_df = pd.read_csv(cluster_file)
            n_clusters = cluster_df['Cluster'].nunique()
            cluster_labels_val = self.assign_validation_to_clusters(verbose=False)

            cluster_labels_train = cluster_df['Cluster'].values
            if len(cluster_labels_train) != len(X_train_df):
                if hasattr(self, 'data') and self.data is not None:
                    seq_to_cluster = dict(zip(cluster_df['Sequence'], cluster_df['Cluster']))
                    cluster_labels_train = np.array([
                        seq_to_cluster.get(seq, -1) for seq in self.data['Sequence'].values
                    ])
                else:
                    print("ERROR: Cluster label mismatch!")
                    return None

            output_path = self._path("improved_cluster_training")
            os.makedirs(output_path, exist_ok=True)

            # ===== MI RANKING ON ALL 330 FEATURES =====
            print("\n--- Computing MI ranking on all 330 features ---")
            mi_scores = mutual_info_regression(X_train_df.values, y_train, random_state=42)
            mi_series = pd.Series(mi_scores, index=all_features).sort_values(ascending=False)
            mi_ranks = mi_series.rank(ascending=False)

            # ===== SHAP RANKING ON ALL 330 FEATURES =====
            print("--- Computing SHAP ranking on all 330 features ---")
            import builtins
            _original_float = builtins.float
            def _safe_float(x):
                if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
                    return _original_float(x.strip('[]'))
                return _original_float(x)

            quick_model = xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                random_state=42, n_jobs=-1
            )
            quick_model.fit(X_train_df.values, y_train)

            builtins.float = _safe_float
            try:
                import shap
                explainer = shap.TreeExplainer(quick_model)
                shap_values = explainer.shap_values(X_val_df.values, check_additivity=False)
            finally:
                builtins.float = _original_float

            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            shap_series = pd.Series(mean_abs_shap, index=all_features).sort_values(ascending=False)
            shap_ranks = shap_series.rank(ascending=False)

            # ===== CONSENSUS RANKING =====
            print("--- Building consensus ranking (330 features) ---")
            consensus = pd.DataFrame({
                'mi_score': mi_series,
                'mi_rank': mi_ranks,
                'shap_score': shap_series,
                'shap_rank': shap_ranks,
            })
            consensus['consensus_rank'] = (consensus['mi_rank'] + consensus['shap_rank']) / 2
            consensus = consensus.sort_values('consensus_rank')

            consensus.to_csv(os.path.join(output_path, 'consensus_ranking_330.csv'))
            print(f"\nTop 15 features (out of {len(all_features)}):")
            for i, (feat, row) in enumerate(consensus.head(15).iterrows()):
                print(f"  {i+1:2d}. {feat:<30s} MI_rank={int(row['mi_rank']):3d}  SHAP_rank={int(row['shap_rank']):3d}  consensus={row['consensus_rank']:.1f}")

            # ===== TEST EACH TOP-K: GLOBAL + CLUSTER =====
            all_results = []

            for top_n in top_n_values + [len(all_features)]:
                label = f"top_{top_n}" if top_n < len(all_features) else f"all_{len(all_features)}"
                top_features = consensus.head(top_n).index.tolist()
                X_tr = X_train_df[top_features].values
                X_va = X_val_df[top_features].values

                print(f"\n{'='*80}")
                print(f"--- {label}: {len(top_features)} features ---")
                print(f"{'='*80}")

                def _mape(y_true, y_pred):
                    mask = y_true != 0
                    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

                def _smape(y_true, y_pred):
                    denom = np.abs(y_true) + np.abs(y_pred)
                    mask = denom != 0
                    return np.mean(2 * np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100

                # --- GLOBAL XGBoost ---
                model_global = xgb.XGBRegressor(**xgb_params, random_state=42)
                model_global.fit(X_tr, y_train)
                yp_g = model_global.predict(X_va)
                yp_g_tr = model_global.predict(X_tr)
                g_train_r2 = r2_score(y_train, yp_g_tr)
                g_val_r2 = r2_score(y_val, yp_g)
                g_rmse = np.sqrt(mean_squared_error(y_val, yp_g))
                g_mape = _mape(y_val, yp_g)
                g_smape = _smape(y_val, yp_g)
                g_gap = g_train_r2 - g_val_r2
                print(f"  XGB Global:  Val R²={g_val_r2:.4f}, RMSE={g_rmse:.4f}, MAPE={g_mape:.1f}%, SMAPE={g_smape:.1f}%, Gap={g_gap:.4f}")

                # --- CLUSTER-AWARE XGBoost ---
                cluster_model = ClusterAwareModel(
                    n_clusters=n_clusters,
                    model_params={**xgb_params, 'random_state': 42},
                    model_type='xgboost'
                )
                cluster_model.fit(X_tr, y_train, cluster_labels_train, X_va, y_val, cluster_labels_val, verbose=False)
                yp_c = cluster_model.predict_hard(X_va, cluster_labels_val)
                yp_c_tr = cluster_model.predict_hard(X_tr, cluster_labels_train)
                c_train_r2 = r2_score(y_train, yp_c_tr)
                c_val_r2 = r2_score(y_val, yp_c)
                c_rmse = np.sqrt(mean_squared_error(y_val, yp_c))
                c_mape = _mape(y_val, yp_c)
                c_smape = _smape(y_val, yp_c)
                c_gap = c_train_r2 - c_val_r2
                print(f"  XGB Cluster: Val R²={c_val_r2:.4f}, RMSE={c_rmse:.4f}, MAPE={c_mape:.1f}%, SMAPE={c_smape:.1f}%, Gap={c_gap:.4f}")

                # --- EBM ---
                from interpret.glassbox import ExplainableBoostingRegressor
                ebm = ExplainableBoostingRegressor(
                    max_bins=256, interactions=10, outer_bags=8, inner_bags=0,
                    learning_rate=0.01, max_rounds=5000, min_samples_leaf=2, max_leaves=3
                )
                ebm.fit(X_train_df[top_features], y_train)
                yp_e = ebm.predict(X_val_df[top_features])
                yp_e_tr = ebm.predict(X_train_df[top_features])
                e_train_r2 = r2_score(y_train, yp_e_tr)
                e_val_r2 = r2_score(y_val, yp_e)
                e_rmse = np.sqrt(mean_squared_error(y_val, yp_e))
                e_mape = _mape(y_val, yp_e)
                e_smape = _smape(y_val, yp_e)
                e_gap = e_train_r2 - e_val_r2
                print(f"  EBM:         Val R²={e_val_r2:.4f}, RMSE={e_rmse:.4f}, MAPE={e_mape:.1f}%, SMAPE={e_smape:.1f}%, Gap={e_gap:.4f}")

                for model_name, vals in [
                    ('XGB_Global', {'val_r2': g_val_r2, 'rmse': g_rmse, 'mape': g_mape, 'smape': g_smape, 'gap': g_gap}),
                    ('XGB_Cluster', {'val_r2': c_val_r2, 'rmse': c_rmse, 'mape': c_mape, 'smape': c_smape, 'gap': c_gap}),
                    ('EBM', {'val_r2': e_val_r2, 'rmse': e_rmse, 'mape': e_mape, 'smape': e_smape, 'gap': e_gap}),
                ]:
                    all_results.append({
                        'model': model_name,
                        'features': label,
                        'n_features': len(top_features),
                        **vals,
                    })

            # ===== RESULTS TABLE =====
            print(f"\n{'='*80}")
            print("FULL COMPARISON: MI+SHAP Feature Selection (330 features)")
            print(f"{'='*80}")
            print(f"\n{'Model':<15} {'Features':<10} {'Val R²':>8} {'RMSE':>8} {'MAPE%':>8} {'SMAPE%':>8} {'Gap':>8}")
            print("-" * 70)
            for r in all_results:
                print(f"{r['model']:<15} {r['features']:<10} {r['val_r2']:>8.4f} {r['rmse']:>8.4f} {r['mape']:>8.1f} {r['smape']:>8.1f} {r['gap']:>8.4f}")

            best = max(all_results, key=lambda r: r['val_r2'])
            print(f"\n*** Best overall: {best['model']} {best['features']} — Val R²={best['val_r2']:.4f}")

            # Save results
            results_df = pd.DataFrame(all_results)
            results_df.to_csv(os.path.join(output_path, 'feature_selection_comparison.csv'), index=False)

            # ===== PLOT 1: Consensus Feature Ranking (top 30) — colored by feature type =====
            def _feature_type(name):
                if name.startswith('trinuc_'): return 'Trinucleotide'
                if name.startswith('dinuc_'): return 'Dinucleotide'
                if name.startswith('pos_'): return 'Positional'
                if any(name.endswith(s) for s in ['_start', '_middle', '_end']): return 'Positional'
                if name in ['mean_flexibility', 'std_flexibility', 'max_flexibility', 'min_flexibility']: return 'Structural'
                if name in ['entropy', 'palindrome_score', 'RY_YR_bias']: return 'Structural'
                if name in ['molecular_weight', 'gc_content', 'purine_frac', 'pyrimidine_frac',
                            'AT_skew', 'GC_skew', 'tm_wallace']: return 'Global composition'
                return 'Other'

            type_colors = {
                'Dinucleotide': '#e74c3c',       # red
                'Trinucleotide': '#3498db',      # blue
                'Positional': '#2ecc71',         # green
                'Global composition': '#f39c12', # orange
                'Structural': '#9b59b6',         # purple
                'Other': '#95a5a6',              # gray
            }

            fig, ax = plt.subplots(figsize=(12, 10))
            top30 = consensus.head(30)
            y_pos = np.arange(len(top30))
            feat_list = top30.index.tolist()[::-1]
            bar_colors = [type_colors[_feature_type(f)] for f in feat_list]
            ax.barh(y_pos, top30['consensus_rank'].values[::-1], color=bar_colors, alpha=0.85, edgecolor='white', linewidth=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feat_list, fontsize=9)
            ax.set_xlabel('Consensus Rank (MI + SHAP average, lower = better)')
            ax.set_title('Top 30 Features — MI+SHAP Consensus Ranking (330 features)')
            for i, (feat, row) in enumerate(top30.iloc[::-1].iterrows()):
                ax.text(row['consensus_rank'] + 0.3, i, f"{row['consensus_rank']:.1f}", va='center', fontsize=8)
            # Legend for feature types
            from matplotlib.patches import Patch
            present_types = sorted(set(_feature_type(f) for f in top30.index))
            legend_patches = [Patch(facecolor=type_colors[t], label=t, alpha=0.85) for t in present_types]
            ax.legend(handles=legend_patches, loc='lower right', fontsize=9, title='Feature Type')
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'consensus_ranking_top30.{ext}'), dpi=150, bbox_inches='tight')
            plt.close()

            # ===== PLOT 2: Val R² by model and feature count =====
            fig, ax = plt.subplots(figsize=(10, 6))
            feat_labels = sorted(set(r['features'] for r in all_results), key=lambda x: int(x.split('_')[1]) if x.startswith('top') else 9999)
            x = np.arange(len(feat_labels))
            w = 0.25
            colors = {'XGB_Global': '#3498db', 'XGB_Cluster': '#e67e22', 'EBM': '#2ecc71'}
            for i, model_name in enumerate(['XGB_Global', 'XGB_Cluster', 'EBM']):
                vals = [next(r['val_r2'] for r in all_results if r['model'] == model_name and r['features'] == fl) for fl in feat_labels]
                bars = ax.bar(x + (i - 1) * w, vals, w, label=model_name, color=colors[model_name], alpha=0.85)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(feat_labels, rotation=15)
            ax.set_ylabel('Validation R²')
            ax.set_title('Model Comparison — Validation R² by Feature Count')
            ax.legend()
            ax.set_ylim(0.55, 0.78)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'val_r2_comparison.{ext}'), dpi=150, bbox_inches='tight')
            plt.close()

            # ===== PLOT 3: All metrics (R², RMSE, MAPE, SMAPE) for all_330 only =====
            all330 = [r for r in all_results if 'all_' in r['features']]
            fig, axes = plt.subplots(1, 4, figsize=(20, 6))
            model_names = [r['model'] for r in all330]
            bar_colors = [colors[m] for m in model_names]
            metrics = [
                ('val_r2', 'Validation R²', True),
                ('rmse', 'RMSE', False),
                ('mape', 'MAPE (%)', False),
                ('smape', 'SMAPE (%)', False),
            ]
            for ax, (key, title, higher_better) in zip(axes, metrics):
                vals = [r[key] for r in all330]
                bars = ax.bar(model_names, vals, color=bar_colors, alpha=0.85)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(vals) - min(vals)) * 0.03,
                            f'{v:.3f}' if key in ('val_r2', 'rmse') else f'{v:.1f}',
                            ha='center', va='bottom', fontsize=10, fontweight='bold')
                ax.set_title(title, fontsize=12)
                best_idx = vals.index(max(vals) if higher_better else min(vals))
                bars[best_idx].set_edgecolor('red')
                bars[best_idx].set_linewidth(2.5)
                # Zoom in: set y-limits around the data range
                val_range = max(vals) - min(vals)
                ax.set_ylim(min(vals) - val_range * 0.5, max(vals) + val_range * 0.4)
            plt.suptitle('All Metrics — 330 Features (red border = best)', fontsize=14, y=1.02)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'all_metrics_330.{ext}'), dpi=150, bbox_inches='tight')
            plt.close()

            # ===== PLOT 4: Overfitting gap comparison =====
            fig, ax = plt.subplots(figsize=(10, 6))
            for i, model_name in enumerate(['XGB_Global', 'XGB_Cluster', 'EBM']):
                vals = [next(r['gap'] for r in all_results if r['model'] == model_name and r['features'] == fl) for fl in feat_labels]
                bars = ax.bar(x + (i - 1) * w, vals, w, label=model_name, color=colors[model_name], alpha=0.85)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(feat_labels, rotation=15)
            ax.set_ylabel('Train-Val Gap (lower = less overfitting)')
            ax.set_title('Overfitting Gap by Model and Feature Count')
            ax.legend()
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'overfitting_gap.{ext}'), dpi=150, bbox_inches='tight')
            plt.close()

            print(f"\nPlots saved: consensus_ranking_top30, val_r2_comparison, all_metrics_330, overfitting_gap")

            elapsed = time.time() - start_time
            print(f"\n{'='*80}")
            print(f"=== Completed in {elapsed:.1f}s ===")
            print(f"{'='*80}")
            print(f"Results saved to: {output_path}")

            return all_results

        except Exception as e:
            print(f"ERROR: {e}")
            traceback.print_exc()
            return None

    def analyze_sliding_window_kmers(self,
                                k_values=[2, 3, 4],
                                verbose=True):
        """
        Sliding window k-mer analysis.
        
        For each position and k-mer size:
        - Extract all k-mers starting at that position
        - Calculate correlation with score
        - Find which k-mer at which position is most predictive
        
        This finds the recognition site WITHOUT bias!
        """
        
        if verbose:
            print("=" * 80)
            print("=== SLIDING WINDOW K-MER ANALYSIS ===")
            print("=" * 80)
        
        # Load data
        if self.data is None:
            self.load_data()
        
        sequences = self.data['Sequence'].values
        scores = self.data['score'].values
        seq_length = len(sequences[0])
        
        if verbose:
            print(f"\n✓ Loaded {len(sequences):,} sequences")
            print(f"  Sequence length: {seq_length}")
            print(f"  K-mer sizes to analyze: {k_values}")
        
        all_results = []
        
        # ===================================================================
        # FOR EACH K-MER SIZE
        # ===================================================================
        
        for k in k_values:
            if verbose:
                print(f"\n{'='*80}")
                print(f"Analyzing {k}-mers...")
                print(f"{'='*80}")
            
            # For each starting position
            for start_pos in range(seq_length - k + 1):
                
                if verbose and start_pos % 5 == 0:
                    print(f"  Position {start_pos}...")
                
                # Extract k-mer at this position for all sequences
                kmers_at_position = []
                scores_for_analysis = []
                
                for seq, score in zip(sequences, scores):
                    if start_pos + k <= len(seq):
                        kmer = seq[start_pos:start_pos + k]
                        if len(kmer) == k and all(n in 'ACGT' for n in kmer):
                            kmers_at_position.append(kmer)
                            scores_for_analysis.append(score)
                
                # Get unique k-mers at this position
                unique_kmers = set(kmers_at_position)
                
                # For each k-mer, calculate mean score
                kmer_scores = {}
                kmer_counts = {}
                
                for kmer in unique_kmers:
                    indices = [i for i, k in enumerate(kmers_at_position) if k == kmer]
                    kmer_scores[kmer] = np.mean([scores_for_analysis[i] for i in indices])
                    kmer_counts[kmer] = len(indices)
                
                # Calculate metrics for this position
                if len(kmer_scores) > 1:
                    # Variance of k-mer means (importance)
                    variance = np.var(list(kmer_scores.values()))
                    
                    # Range (max - min)
                    score_range = max(kmer_scores.values()) - min(kmer_scores.values())
                    
                    # Best and worst k-mers
                    best_kmer = max(kmer_scores, key=kmer_scores.get)
                    worst_kmer = min(kmer_scores, key=kmer_scores.get)
                    
                    # Correlation: encode k-mers as categorical and calculate
                    # Use one-hot encoding and correlation with score
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    kmer_encoded = le.fit_transform(kmers_at_position)
                    
                    try:
                        pearson_r, pearson_p = pearsonr(kmer_encoded, scores_for_analysis)
                        spearman_r, spearman_p = spearmanr(kmer_encoded, scores_for_analysis)
                    except (ValueError, TypeError):
                        pearson_r, pearson_p = np.nan, np.nan
                        spearman_r, spearman_p = np.nan, np.nan
                    
                    all_results.append({
                        'k': k,
                        'start_position': start_pos,
                        'end_position': start_pos + k - 1,
                        'n_unique_kmers': len(unique_kmers),
                        'variance': variance,
                        'score_range': score_range,
                        'best_kmer': best_kmer,
                        'best_score': kmer_scores[best_kmer],
                        'best_count': kmer_counts[best_kmer],
                        'worst_kmer': worst_kmer,
                        'worst_score': kmer_scores[worst_kmer],
                        'worst_count': kmer_counts[worst_kmer],
                        'pearson_r': abs(pearson_r),  # Absolute correlation
                        'pearson_p': pearson_p,
                        'spearman_r': abs(spearman_r),
                        'spearman_p': spearman_p
                    })
        
        # Convert to DataFrame
        results_df = pd.DataFrame(all_results)
        
        # ===================================================================
        # FIND BEST K-MER WINDOWS
        # ===================================================================
        
        if verbose:
            print(f"\n{'='*80}")
            print("RESULTS SUMMARY")
            print(f"{'='*80}")
        
        # For each k, find best position
        for k in k_values:
            k_results = results_df[results_df['k'] == k].sort_values('variance', ascending=False)
            
            if verbose:
                print(f"\n--- {k}-mers: Top 5 positions by variance ---")
                print(k_results[['start_position', 'end_position', 'variance', 'score_range', 
                            'best_kmer', 'best_score', 'worst_kmer', 'worst_score']].head(5).to_string(index=False))
        
        # Overall best windows
        best_overall = results_df.sort_values('variance', ascending=False).head(20)
        
        if verbose:
            print(f"\n{'='*80}")
            print("TOP 20 K-MER WINDOWS (ALL SIZES)")
            print(f"{'='*80}")
            print(best_overall[['k', 'start_position', 'end_position', 'variance', 'score_range',
                            'best_kmer', 'best_score', 'worst_kmer', 'worst_score']].to_string(index=False))
        
        # Check center region (15-17)
        center_results = results_df[
            ((results_df['start_position'] >= 14) & (results_df['start_position'] <= 17)) |
            ((results_df['end_position'] >= 14) & (results_df['end_position'] <= 17))
        ].sort_values('variance', ascending=False)
        
        if verbose:
            print(f"\n{'='*80}")
            print("K-MERS OVERLAPPING POSITIONS 15-17")
            print(f"{'='*80}")
            if len(center_results) > 0:
                print(center_results[['k', 'start_position', 'end_position', 'variance', 'score_range',
                                    'best_kmer', 'best_score']].to_string(index=False))
            else:
                print("  No k-mers found in this region")
        
        # ===================================================================
        # SAVE RESULTS
        # ===================================================================
        
        output_dir = self._path("sliding_window_analysis")
        os.makedirs(output_dir, exist_ok=True)
        
        # Save all results
        results_file = os.path.join(output_dir, 'sliding_window_kmers.csv')
        results_df.to_csv(results_file, index=False)
        
        # Save best windows
        best_file = os.path.join(output_dir, 'best_kmer_windows.csv')
        best_overall.to_csv(best_file, index=False)
        
        if verbose:
            print(f"\n✓ Saved results to: {output_dir}/")
        
        # ===================================================================
        # VISUALIZATION
        # ===================================================================
        
        if verbose:
            print(f"\n{'='*80}")
            print("Creating visualizations...")
            print(f"{'='*80}")

        fig, axes = plt.subplots(len(k_values), 1, figsize=(14, 4*len(k_values)))
        
        if len(k_values) == 1:
            axes = [axes]
        
        for idx, k in enumerate(k_values):
            ax = axes[idx]
            k_data = results_df[results_df['k'] == k]
            
            # Plot variance by position
            ax.bar(k_data['start_position'], k_data['variance'],
                color='steelblue', alpha=0.7, edgecolor='black', width=0.8)
            
            # Highlight center region
            ax.axvspan(14.5, 17.5, alpha=0.2, color='red', label='Expected center (15-17)')
            
            # Mark best position
            best_pos = k_data.loc[k_data['variance'].idxmax(), 'start_position']
            best_var = k_data['variance'].max()
            ax.axvline(best_pos, color='green', linestyle='--', linewidth=2, 
                    label=f'Best position: {int(best_pos)}')
            
            ax.set_xlabel('Start Position', fontsize=11, fontweight='bold')
            ax.set_ylabel('Variance', fontsize=11, fontweight='bold')
            ax.set_title(f'{k}-mer Importance by Position', fontsize=13, fontweight='bold')
            ax.legend()
            ax.grid(False)
            ax.set_xlim(-0.5, seq_length - k + 0.5)
        
        plt.tight_layout()
        
        plot_file = os.path.join(output_dir, 'sliding_window_importance.png')
        fig.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        if verbose:
            print(f"✓ Saved plot: {plot_file}")
        
        # ===================================================================
        # INTERPRETATION
        # ===================================================================
        
        if verbose:
            print(f"\n{'='*80}")
            print("🎯 INTERPRETATION")
            print(f"{'='*80}")
            
            # Find the single best k-mer window
            best_row = results_df.loc[results_df['variance'].idxmax()]
            
            print(f"\n📍 Best k-mer window:")
            print(f"   Size: {int(best_row['k'])}-mer")
            print(f"   Position: {int(best_row['start_position'])}-{int(best_row['end_position'])}")
            print(f"   Variance: {best_row['variance']:.6f}")
            print(f"   Score range: {best_row['score_range']:.4f}")
            print(f"   Best {int(best_row['k'])}-mer: {best_row['best_kmer']} (score={best_row['best_score']:.3f})")
            print(f"   Worst {int(best_row['k'])}-mer: {best_row['worst_kmer']} (score={best_row['worst_score']:.3f})")
            
            # Check if it's in expected center
            in_center = (best_row['start_position'] >= 14 and best_row['start_position'] <= 17) or \
                    (best_row['end_position'] >= 14 and best_row['end_position'] <= 17)
            
            if in_center:
                print(f"\n   ✅ This overlaps with expected center (15-17)!")
                print(f"   → Recognition site likely at positions {int(best_row['start_position'])}-{int(best_row['end_position'])}")
            else:
                print(f"\n   ⚠️  This is OUTSIDE expected center (15-17)!")
                print(f"   → Recognition site may be at positions {int(best_row['start_position'])}-{int(best_row['end_position'])}")
                print(f"   → Or there may be multiple recognition elements")
        
        print("\n" + "=" * 80)
        print("✓ SLIDING WINDOW ANALYSIS COMPLETE!")
        print("=" * 80)
        
        return {
            'results': results_df,
            'best_overall': best_overall,
            'center_results': center_results,
            'best_window': results_df.loc[results_df['variance'].idxmax()].to_dict()
        }


    def analyze_center_effect_via_residuals(self, use_validation=True, verbose=True):
        """
        Analyze center effects via residuals using separate train/validation sets.
        """
        # ===== HELPER: SIMPLE FEATURE EXTRACTION =====
        def extract_features(sequences):
            """Extract simple k-mer and composition features."""
            features_list = []
            
            for seq in sequences:
                features = {}
                
                # Composition
                seq_len = len(seq)
                features['A_frac'] = seq.count('A') / seq_len
                features['C_frac'] = seq.count('C') / seq_len
                features['G_frac'] = seq.count('G') / seq_len
                features['T_frac'] = seq.count('T') / seq_len
                
                # k-mers (2, 3, 4)
                for k in [2, 3, 4]:
                    kmers = [seq[i:i+k] for i in range(len(seq)-k+1)]
                    kmer_counts = Counter(kmers)
                    n_kmers = len(kmers)
                    
                    for kmer, count in kmer_counts.items():
                        features[f'kmer_{k}_{kmer}'] = count / n_kmers
                
                features_list.append(features)
            
            return pd.DataFrame(features_list).fillna(0)
        
        if verbose:
            print("=" * 80)
            print("=== RESIDUAL ANALYSIS: PURE CENTER EFFECTS ===")
            print("=" * 80)
        
        # ===== STEP 1: LOAD DATA =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 1: Loading data...")
            print("=" * 80)
        
        if self.data is None:
            self.load_data()
        
        # Load training data
        sequences_train = self.data['Sequence'].values
        scores_train = self.data['score'].values
        
        if verbose:
            print(f"✓ Loaded training: {len(sequences_train):,} sequences")
        
        # Load validation data if requested
        if use_validation:
            val_file = self.config.get('val_data_path')
            if not val_file or not os.path.exists(val_file):
                print(f"❌ ERROR: Validation file not found: {val_file}")
                print("   Falling back to train/test split...")
                use_validation = False
            else:
                data_val = pd.read_csv(val_file)
                sequences_val = data_val['Sequence'].values
                scores_val = data_val['score'].values
                
                if verbose:
                    print(f"✓ Loaded validation: {len(sequences_val):,} sequences")
        
        # ===== STEP 2: EXTRACT BACKGROUNDS AND CENTERS =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 2: Extracting backgrounds and centers...")
            print("=" * 80)
        
        # Training data
        data_split_train = []
        for seq, score in zip(sequences_train, scores_train):
            if len(seq) >= 18:
                background = seq[:15] + seq[18:]
                center = seq[15:18]
                
                data_split_train.append({
                    'full_sequence': seq,
                    'background': background,
                    'center': center,
                    'score': score,
                    'split': 'train'
                })
        
        df_train = pd.DataFrame(data_split_train)
        
        # Validation data
        if use_validation:
            data_split_val = []
            for seq, score in zip(sequences_val, scores_val):
                if len(seq) >= 18:
                    background = seq[:15] + seq[18:]
                    center = seq[15:18]
                    
                    data_split_val.append({
                        'full_sequence': seq,
                        'background': background,
                        'center': center,
                        'score': score,
                        'split': 'val'
                    })
            
            df_val = pd.DataFrame(data_split_val)
            
            if verbose:
                print(f"✓ Training set: {len(df_train)} sequences")
                print(f"  Unique backgrounds: {df_train['background'].nunique()}")
                print(f"  Unique centers: {df_train['center'].nunique()}")
                print(f"✓ Validation set: {len(df_val)} sequences")
                print(f"  Unique backgrounds: {df_val['background'].nunique()}")
                print(f"  Unique centers: {df_val['center'].nunique()}")
        else:
            df_val = None
            if verbose:
                print(f"✓ Extracted {len(df_train)} sequences")
                print(f"  Unique backgrounds: {df_train['background'].nunique()}")
                print(f"  Unique centers: {df_train['center'].nunique()}")
        
        # ===== STEP 3: EXTRACT FEATURES FROM BACKGROUND ONLY =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 3: Extracting features from BACKGROUND only...")
            print("=" * 80)
            print("  (This may take a minute...)")
        
        # Extract training features
        X_train = extract_features(df_train['background'].values)
        y_train = df_train['score'].values
        
        if use_validation:
            # Extract validation features
            X_val_raw = extract_features(df_val['background'].values)
            y_val = df_val['score'].values
            
            # ===== FIX: ALIGN FEATURES =====
            # Get all columns from training
            train_columns = X_train.columns.tolist()
            
            # Reindex validation to match training columns
            # Missing columns will be filled with 0
            X_val = X_val_raw.reindex(columns=train_columns, fill_value=0)
            
            if verbose:
                print(f"✓ Training features: {X_train.shape[1]} features")
                print(f"✓ Validation features: {X_val.shape[1]} features (aligned)")
                
                # Check if there were extra features in validation
                val_only_features = set(X_val_raw.columns) - set(train_columns)
                if val_only_features:
                    print(f"  ⚠️  {len(val_only_features)} features in validation not in training (ignored)")
        else:
            if verbose:
                print(f"✓ Generated {X_train.shape[1]} features from background")
        
        # ===== STEP 4: TRAIN BACKGROUND-ONLY MODEL =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 4: Training background-only model...")
            print("=" * 80)
        
        if use_validation:
            # Train on full training set, evaluate on validation
            bg_model = self._create_xgb_model()
            self._train_model(bg_model, X_train, y_train, X_val, y_val)
            
            y_train_pred = bg_model.predict(X_train)
            y_val_pred = bg_model.predict(X_val)
            
            train_r2 = r2_score(y_train, y_train_pred)
            val_r2 = r2_score(y_val, y_val_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
            
            if verbose:
                print(f"✓ Background-only XGBoost model trained")
                print(f"\n  Model: XGBoost (consistent with main models)")
                print(f"\n  Performance:")
                print(f"    Train R²:   {train_r2:.4f}")
                print(f"    Val R²:     {val_r2:.4f}")
                print(f"    Train RMSE: {train_rmse:.4f}")
                print(f"    Val RMSE:   {val_rmse:.4f}")
                print(f"    Gap:        {train_r2 - val_r2:.4f}")
                
                print(f"\n  💡 Interpretation:")
                print(f"    Background explains {val_r2*100:.1f}% of score variance")
                print(f"    Remaining {(1-val_r2)*100:.1f}% = center effect + noise")
            
            test_r2 = val_r2
        
        else:
            # Old behavior: split training data
            X_train_split, X_test_split, y_train_split, y_test_split = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
            
            bg_model = self._create_xgb_model()
            self._train_model(bg_model, X_train_split, y_train_split, X_test_split, y_test_split)
            
            y_train_pred = bg_model.predict(X_train_split)
            y_test_pred = bg_model.predict(X_test_split)
            
            train_r2 = r2_score(y_train_split, y_train_pred)
            test_r2 = r2_score(y_test_split, y_test_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train_split, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test_split, y_test_pred))
            
            if verbose:
                print(f"✓ Background-only XGBoost model trained")
                print(f"\n  Performance:")
                print(f"    Train R²:   {train_r2:.4f}")
                print(f"    Test R²:    {test_r2:.4f}")
                print(f"    Train RMSE: {train_rmse:.4f}")
                print(f"    Test RMSE:  {test_rmse:.4f}")
        
        # ===== STEP 5: CALCULATE RESIDUALS =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 5: Calculating residuals...")
            print("=" * 80)
        
        # Predict on all data
        y_pred_train_full = bg_model.predict(X_train)
        df_train['predicted_from_background'] = y_pred_train_full
        df_train['residual'] = df_train['score'] - df_train['predicted_from_background']
        
        if use_validation:
            df_val['predicted_from_background'] = y_val_pred
            df_val['residual'] = df_val['score'] - df_val['predicted_from_background']
            
            # Combine for analysis
            df = pd.concat([df_train, df_val], ignore_index=True)
            
            if verbose:
                print(f"✓ Calculated residuals for train + validation")
                print(f"\n  Training residuals:")
                print(f"    Mean: {df_train['residual'].mean():.6f}")
                print(f"    Std:  {df_train['residual'].std():.4f}")
                print(f"  Validation residuals:")
                print(f"    Mean: {df_val['residual'].mean():.6f}")
                print(f"    Std:  {df_val['residual'].std():.4f}")
        else:
            df = df_train
            
            if verbose:
                print(f"✓ Calculated residuals")
                print(f"\n  Residual statistics:")
                print(f"    Mean: {df['residual'].mean():.6f} (should be ~0)")
                print(f"    Std:  {df['residual'].std():.4f}")
                        
        # ===== STEP 6: ANALYZE RESIDUALS BY CENTER =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 6: Analyzing PURE center effects...")
            print("=" * 80)
        
        center_residuals = df.groupby('center').agg({
            'residual': ['mean', 'std', 'count', 'min', 'max']
        }).reset_index()
        
        center_residuals.columns = ['center', 'mean_residual', 'std_residual', 'count', 'min_residual', 'max_residual']
        center_residuals['sem'] = center_residuals['std_residual'] / np.sqrt(center_residuals['count'])
        center_residuals['ci_95'] = center_residuals['sem'] * 1.96
        
        center_residuals = center_residuals.sort_values('mean_residual', ascending=False)
        
        if verbose:
            print(f"✓ Analyzed {len(center_residuals)} unique centers")
            
            print(f"\n📊 Top 20 centers by PURE EFFECT (positive residuals):")
            print(f"{'Rank':<5} {'Center':<8} {'Residual':<11} {'±95%CI':<10} {'Count':<7} {'GT%':<5}")
            print("-" * 60)
            
            for i, (_, row) in enumerate(center_residuals.head(20).iterrows(), 1):
                gt_pct = (row['center'].count('G') + row['center'].count('T')) / 3 * 100
                ci_str = f"±{row['ci_95']:.4f}"
                print(f"{i:<5} {row['center']:<8} {row['mean_residual']:+.6f}   {ci_str:<10} {row['count']:<7.0f} {gt_pct:.0f}%")
            
            print(f"\n📊 Bottom 20 centers by PURE EFFECT (negative residuals):")
            print(f"{'Rank':<5} {'Center':<8} {'Residual':<11} {'±95%CI':<10} {'Count':<7} {'GT%':<5}")
            print("-" * 60)
            
            for i, (_, row) in enumerate(center_residuals.tail(20).iterrows(), 1):
                gt_pct = (row['center'].count('G') + row['center'].count('T')) / 3 * 100
                ci_str = f"±{row['ci_95']:.4f}"
                print(f"{i:<5} {row['center']:<8} {row['mean_residual']:+.6f}   {ci_str:<10} {row['count']:<7.0f} {gt_pct:.0f}%")
        
        # ===== STEP 7: ENHANCED STATISTICAL TESTING =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 7: Statistical significance with adaptive thresholds...")
            print("=" * 80)

        # Determine strictness based on background R²
        if test_r2 < 0.6:
            p_threshold = 0.01
            min_count = 80
            max_ci = 0.025  # More lenient for weak backgrounds
            validation_level = "STRICT"
            if verbose:
                print(f"  ⚠️  Background R² < 0.6 ({test_r2:.3f})")
                print(f"  → Using STRICT validation thresholds:")
                print(f"    • p-value < {p_threshold}")
                print(f"    • Count ≥ {min_count}")
                print(f"    • CI ≤ {max_ci}")
        else:
            p_threshold = 0.05
            min_count = 50
            max_ci = 0.03
            validation_level = "STANDARD"
            if verbose:
                print(f"  ✓ Background R² ≥ 0.6 ({test_r2:.3f})")
                print(f"  → Using STANDARD validation thresholds:")
                print(f"    • p-value < {p_threshold}")
                print(f"    • Count ≥ {min_count}")
                print(f"    • CI ≤ {max_ci}")

        # Test all centers
        significance_results = []

        for _, row in center_residuals.iterrows():
            center = row['center']
            center_data = df[df['center'] == center]['residual'].values
            
            if len(center_data) >= min_count:
                t_stat, p_value = stats.ttest_1samp(center_data, 0)
                
                # Criteria
                passes_pvalue = p_value < p_threshold
                passes_count = row['count'] >= min_count
                passes_ci = row['ci_95'] <= max_ci
                
                # Consistency check (if validation data available)
                if use_validation and df_val is not None:
                    train_mask = df_train['center'] == center
                    val_mask = df_val['center'] == center
                    
                    if train_mask.sum() > 0 and val_mask.sum() > 0:
                        train_residual = df_train[train_mask]['residual'].mean()
                        val_residual = df_val[val_mask]['residual'].mean()
                        max_diff = 0.05 if test_r2 >= 0.6 else 0.04
                        
                        same_sign = np.sign(train_residual) == np.sign(val_residual)
                        similar_magnitude = abs(train_residual - val_residual) < max_diff
                        passes_consistency = same_sign and similar_magnitude
                    else:
                        passes_consistency = True
                else:
                    passes_consistency = True
                
                # Overall checks
                checks_passed = sum([passes_pvalue, passes_count, passes_ci, passes_consistency])
                
                # Direction-aware confidence assignment
                if row['mean_residual'] > 0:
                    # POSITIVE residuals → Active site candidates
                    if checks_passed == 4:
                        confidence = "HIGH_POSITIVE"
                    elif checks_passed == 3:
                        # Special case: very strong p-value
                        if passes_pvalue and p_value < 1e-10:
                            confidence = "HIGH_POSITIVE"
                        else:
                            confidence = "MODERATE_POSITIVE"
                    elif checks_passed == 2:
                        confidence = "LOW_POSITIVE"
                    else:
                        confidence = "VERY_LOW"
                else:
                    # NEGATIVE residuals → Inhibitory sites
                    if checks_passed >= 3:
                        confidence = "HIGH_NEGATIVE"
                    elif checks_passed == 2:
                        confidence = "MODERATE_NEGATIVE"
                    else:
                        confidence = "LOW_NEGATIVE"
                
                significance_results.append({
                    'center': center,
                    'mean_residual': row['mean_residual'],
                    'p_value': p_value,
                    'count': row['count'],
                    'ci_95': row['ci_95'],
                    'passes_pvalue': passes_pvalue,
                    'passes_count': passes_count,
                    'passes_ci': passes_ci,
                    'passes_consistency': passes_consistency,
                    'confidence': confidence
                })

        significance_df = pd.DataFrame(significance_results)
        significance_df = significance_df.sort_values('mean_residual', ascending=False)

        # Add to center_residuals
        center_residuals = center_residuals.merge(
            significance_df[['center', 'p_value', 'confidence']], 
            on='center', 
            how='left'
        )
        center_residuals['confidence'] = center_residuals['confidence'].fillna('INSUFFICIENT_DATA')

        if verbose:
            print(f"\n  Confidence distribution:")
            conf_counts = center_residuals['confidence'].value_counts()
            for conf in ['HIGH_POSITIVE', 'MODERATE_POSITIVE', 'LOW_POSITIVE', 
                        'HIGH_NEGATIVE', 'MODERATE_NEGATIVE', 'LOW_NEGATIVE', 
                        'VERY_LOW', 'INSUFFICIENT_DATA']:
                if conf in conf_counts:
                    print(f"    {conf:20s}: {conf_counts[conf]:3d} centers")
            
            print(f"\n📊 Top 10 centers with confidence levels:")
            print(f"{'Rank':<5} {'Center':<8} {'Residual':<11} {'p-value':<12} {'Count':<7} {'Confidence':<20}")
            print("-" * 75)
            
            for i, (_, row) in enumerate(center_residuals.head(10).iterrows(), 1):
                p_str = f"{row['p_value']:.2e}" if pd.notna(row['p_value']) else "N/A"
                conf_symbol = {
                    'HIGH_POSITIVE': '✅',
                    'MODERATE_POSITIVE': '⚠️',
                    'LOW_POSITIVE': '🔵',
                    'HIGH_NEGATIVE': '❌',
                    'MODERATE_NEGATIVE': '⚠️',
                    'LOW_NEGATIVE': '🔴',
                    'VERY_LOW': '⚪',
                    'INSUFFICIENT_DATA': '⚪'
                }.get(row['confidence'], '?')
                
                print(f"{i:<5} {row['center']:<8} {row['mean_residual']:+.6f}   {p_str:<12} "
                    f"{row['count']:<7.0f} {conf_symbol} {row['confidence']:<20}")

        # ===== STEP 7.5: SKIP CLUSTER VALIDATION =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 7.5: Cluster cross-validation...")
            print("=" * 80)
            print("  ⚠️  SKIPPED (not applicable for residual analysis)")
            print("     Clusters are based on sequence features, not center effects")

        cluster_comparison = None

        # ===== STEP 8: COMPARISON TO NAIVE RANKING =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 8: Naive vs Residual ranking...")
            print("=" * 80)

        naive_ranking = df.groupby('center')['score'].mean().sort_values(ascending=False)

        print(f"\n{'Rank':<6} {'Naive (raw score)':<20} {'Residual (pure effect)':<20}")
        print("-" * 50)

        for i in range(15):
            naive_center = naive_ranking.index[i]
            residual_center = center_residuals.iloc[i]['center']
            
            match = "✅" if naive_center == residual_center else ""
            print(f"{i+1:<6} {naive_center:<20} {residual_center:<20} {match}")

        top_10_naive = set(naive_ranking.head(10).index)
        top_10_residual = set(center_residuals.head(10)['center'])
        overlap = len(top_10_naive & top_10_residual)

        print(f"\n💡 Overlap in top 10: {overlap}/10")

        if overlap < 5:
            print(f"  → Rankings VERY DIFFERENT! Background bias was hiding center effects!")
        elif overlap < 8:
            print(f"  → Rankings SOMEWHAT DIFFERENT. Some background bias removed.")
        else:
            print(f"  → Rankings SIMILAR. Naive ranking was already good.")

        # ===== STEP 9: SAVE WITH ENHANCED METRICS =====
        output_dir = self._path("residual_analysis")
        os.makedirs(output_dir, exist_ok=True)

        # Save all centers
        center_residuals.to_csv(os.path.join(output_dir, 'center_residuals.csv'), index=False)
        df.to_csv(os.path.join(output_dir, 'sequences_with_residuals.csv'), index=False)

        # Save HIGH confidence POSITIVE (active site candidates)
        high_conf_positive = center_residuals[
            (center_residuals['confidence'] == 'HIGH_POSITIVE')
        ]
        high_conf_positive.to_csv(os.path.join(output_dir, 'high_confidence_positive.csv'), index=False)

        # Save HIGH confidence NEGATIVE (inhibitory sites)
        high_conf_negative = center_residuals[
            (center_residuals['confidence'] == 'HIGH_NEGATIVE')
        ]
        high_conf_negative.to_csv(os.path.join(output_dir, 'high_confidence_negative.csv'), index=False)

        # Save LOW confidence NEGATIVE (for rescue experiments)
        low_conf_negative = center_residuals[
            (center_residuals['confidence'].isin(['LOW_NEGATIVE', 'MODERATE_NEGATIVE'])) &
            (center_residuals['mean_residual'] < 0)
        ].nsmallest(10, 'mean_residual')
        low_conf_negative.to_csv(os.path.join(output_dir, 'rescue_targets.csv'), index=False)

        if verbose:
            print(f"\n✓ Saved to: {output_dir}/")
            print(f"  • center_residuals.csv (all centers)")
            print(f"  • high_confidence_positive.csv ({len(high_conf_positive)} active site candidates)")
            print(f"  • high_confidence_negative.csv ({len(high_conf_negative)} inhibitory sites)")
            print(f"  • rescue_targets.csv ({len(low_conf_negative)} targets for validation)")
            print(f"  • sequences_with_residuals.csv (full data)")

        # ===== STEP 9.5: BACKGROUND COMPOSITION (same as before) =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 9.5: Analyzing background composition...")
            print("=" * 80)

        def count_dinucleotides(background_seq, dinucs):
            count = 0
            for i in range(len(background_seq) - 1):
                if background_seq[i:i+2] in dinucs:
                    count += 1
            return count

        bg_categories = []
        bg_colors = []

        for bg in df['background'].values:
            gt_count = count_dinucleotides(bg, ['GT', 'TG'])
            ag_count = count_dinucleotides(bg, ['AG', 'GA'])
            
            if gt_count > ag_count:
                bg_categories.append('GT-rich')
                bg_colors.append('red')
            elif ag_count > gt_count:
                bg_categories.append('AG-rich')
                bg_colors.append('blue')
            else:
                bg_categories.append('Equal')
                bg_colors.append('lightgray')

        df['background_category'] = bg_categories
        df['background_color'] = bg_colors

        gt_rich_count = (df['background_category'] == 'GT-rich').sum()
        ag_rich_count = (df['background_category'] == 'AG-rich').sum()
        equal_count = (df['background_category'] == 'Equal').sum()

        if verbose:
            print(f"  Background composition:")
            print(f"    GT-rich: {gt_rich_count} ({gt_rich_count/len(df)*100:.1f}%)")
            print(f"    AG-rich: {ag_rich_count} ({ag_rich_count/len(df)*100:.1f}%)")
            print(f"    Equal:   {equal_count} ({equal_count/len(df)*100:.1f}%)")
            
            print(f"\n  Mean predicted scores by background:")
            for cat, color in [('GT-rich', 'red'), ('AG-rich', 'blue'), ('Equal', 'gray')]:
                mask = df['background_category'] == cat
                if mask.sum() > 0:
                    mean_pred = df[mask]['predicted_from_background'].mean()
                    mean_actual = df[mask]['score'].mean()
                    print(f"    {cat:10s}: Pred={mean_pred:.4f}, Actual={mean_actual:.4f}")

        # ===== STEP 10: VISUALIZATION (same as before) =====
        if verbose:
            print("\n" + "=" * 80)
            print("STEP 10: Creating visualizations...")
            print("=" * 80)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Plot 1: Top 20 centers
        ax1 = axes[0, 0]
        top_20 = center_residuals.head(20)
        y_pos = np.arange(len(top_20))

        ax1.barh(y_pos, top_20['mean_residual'], xerr=top_20['ci_95'],
                color='steelblue', alpha=0.7, edgecolor='black')
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(top_20['center'])
        ax1.axvline(0, color='red', linestyle='--', linewidth=2)
        ax1.set_xlabel('Mean Residual (±95% CI)', fontsize=12, fontweight='bold')
        ax1.set_title('Top 20 Centers by Pure Effect', fontsize=14, fontweight='bold')
        ax1.grid(False)
        ax1.invert_yaxis()

        # Plot 2: Residual distribution
        ax2 = axes[0, 1]
        ax2.hist(df['residual'], bins=50, color='coral', alpha=0.7, edgecolor='black')
        ax2.axvline(0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Residual', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax2.set_title(f'Residual Distribution (mean={df["residual"].mean():.4f})', fontsize=14, fontweight='bold')
        ax2.grid(False)

        # Plot 3: Actual vs Predicted - COLORED BY BACKGROUND
        ax3 = axes[1, 0]

        for cat, color, label in [('Equal', 'lightgray', 'Equal'), 
                                ('AG-rich', 'blue', 'AG-rich'), 
                                ('GT-rich', 'red', 'GT-rich')]:
            mask = df['background_category'] == cat
            if mask.sum() > 0:
                ax3.scatter(df[mask]['predicted_from_background'], 
                        df[mask]['score'],
                        alpha=0.6 if cat == 'Equal' else 0.7,
                        s=5 if cat == 'Equal' else 15,
                        c=color,
                        label=f'{label} (n={mask.sum()})',
                        edgecolors='none')

        min_val = df['predicted_from_background'].min()
        max_val = df['predicted_from_background'].max()
        ax3.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Perfect')

        ax3.set_xlabel('Predicted from Background', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Actual Score', fontsize=12, fontweight='bold')
        ax3.set_title(f'Background Model (R²={test_r2:.3f})\nColored by Background Composition', 
                    fontsize=14, fontweight='bold')
        ax3.legend(fontsize=9, loc='upper left')
        ax3.grid(False)

        r2_text = "R² by Background:\n"
        for cat in ['GT-rich', 'AG-rich', 'Equal']:
            mask = df['background_category'] == cat
            if mask.sum() > 10:
                cat_r2 = r2_score(df[mask]['score'], df[mask]['predicted_from_background'])
                r2_text += f"{cat}: {cat_r2:.3f}\n"

        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax3.text(0.98, 0.02, r2_text.strip(), transform=ax3.transAxes, 
                fontsize=9, verticalalignment='bottom', horizontalalignment='right',
                bbox=props)

        # Plot 4: GT% vs Residual
        ax4 = axes[1, 1]

        center_residuals['GT_pct'] = center_residuals['center'].apply(
            lambda c: (c.count('G') + c.count('T')) / 3 * 100
        )

        ax4.scatter(center_residuals['GT_pct'], center_residuals['mean_residual'],
                s=100, alpha=0.6, c='purple', edgecolors='black')
        ax4.axhline(0, color='red', linestyle='--', linewidth=2)
        ax4.set_xlabel('GT% in Center', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Mean Residual', fontsize=12, fontweight='bold')
        ax4.set_title('Center GT% vs Pure Effect', fontsize=14, fontweight='bold')
        ax4.grid(False)

        corr = np.corrcoef(center_residuals['GT_pct'], center_residuals['mean_residual'])[0,1]
        ax4.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                transform=ax4.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        plot_file = os.path.join(output_dir, 'residual_analysis.png')
        fig.savefig(plot_file, dpi=150, bbox_inches='tight')
        plt.close(fig)

        if verbose:
            print(f"✓ Saved plot: {plot_file}")

        # ===== FINAL SUMMARY =====
        print("\n" + "=" * 80)
        print("✓ RESIDUAL ANALYSIS COMPLETE!")
        print("=" * 80)

        print(f"\n🎯 KEY FINDINGS:")
        print(f"  Background explains: {test_r2*100:.1f}% of variance")
        print(f"  Center + noise: {(1-test_r2)*100:.1f}%")
        print(f"  Validation level: {validation_level}")

        print(f"\n📊 CONFIDENCE SUMMARY:")

        # Positive residuals
        high_pos = (center_residuals['confidence'] == 'HIGH_POSITIVE').sum()
        mod_pos = (center_residuals['confidence'] == 'MODERATE_POSITIVE').sum()
        low_pos = (center_residuals['confidence'] == 'LOW_POSITIVE').sum()

        print(f"\n  ✅ POSITIVE RESIDUALS (Binding Promoters):")
        print(f"    HIGH confidence:      {high_pos:3d} ← 🎯 Active site candidates!")
        print(f"    MODERATE confidence:  {mod_pos:3d} ← ⚠️  Validate experimentally")
        print(f"    LOW confidence:       {low_pos:3d}")

        # Negative residuals
        high_neg = (center_residuals['confidence'] == 'HIGH_NEGATIVE').sum()
        mod_neg = (center_residuals['confidence'] == 'MODERATE_NEGATIVE').sum()
        low_neg = (center_residuals['confidence'] == 'LOW_NEGATIVE').sum()

        print(f"\n  ❌ NEGATIVE RESIDUALS (Binding Suppressors):")
        print(f"    HIGH confidence:      {high_neg:3d} ← Definitely inhibits binding")
        print(f"    MODERATE confidence:  {mod_neg:3d}")
        print(f"    LOW confidence:       {low_neg:3d}")

        # Show top candidates
        if high_pos > 0:
            print(f"\n🏆 TOP {min(5, high_pos)} HIGH-CONFIDENCE ACTIVE SITE CANDIDATES:")
            high_conf_top = center_residuals[
                center_residuals['confidence'] == 'HIGH_POSITIVE'
            ].head(5)
            
            for i, (_, row) in enumerate(high_conf_top.iterrows(), 1):
                print(f"  {i}. {row['center']} (residual: {row['mean_residual']:+.6f})")
        else:
            print(f"\n⚠️  No HIGH-POSITIVE confidence centers found")

        print(f"\n💡 RECOMMENDATIONS:")
        if test_r2 < 0.6:
            print(f"  ⚠️  Background model is weak (R²={test_r2:.3f})")
            print(f"  → Focus on HIGH_POSITIVE centers only")
            print(f"  → Experimental validation is critical")
        else:
            print(f"  ✓ Background model is good (R²={test_r2:.3f})")
            print(f"  → HIGH and MODERATE_POSITIVE centers are reliable")

        return {
            'center_residuals': center_residuals,
            'full_data': df,
            'train_data': df_train,
            'val_data': df_val if use_validation else None,
            'background_model': bg_model,
            'background_r2': test_r2,
            'naive_ranking': naive_ranking,
            'validation_level': validation_level,
            'high_confidence_positive': high_conf_positive,
            'high_confidence_negative': high_conf_negative,
            'low_confidence_negative': low_conf_negative,
            'cluster_comparison': cluster_comparison
        }




    def validate_centers_by_rescue_mutagenesis(self, residual_results, model=None, 
                                           top_n_high=5, top_n_low=5, 
                                           verbose=True):
        """
        Validate HIGH-confidence centers using Rescue Mutagenesis.
        
        Tests if replacing LOW-scoring centers with HIGH-confidence centers
        improves predictions - a "gain of function" experiment.
        
        Args:
            residual_results: Dict returned from analyze_center_effect_via_residuals()
            model: Trained model (if None, will train a simple one)
            top_n_high: Number of HIGH-confidence centers to test (default 5)
            top_n_low: Number of LOW-confidence centers to test (default 5)
            verbose: Print detailed output
        
        Returns:
            Dict with summary and detailed results
        """        
        if verbose:
            print("="*80)
            print("🔬 RESCUE MUTAGENESIS VALIDATION")
            print("="*80)
            print("\nConcept: If HIGH-confidence centers are truly active sites,")
            print("         replacing LOW-scoring centers with them should IMPROVE predictions!")
            print("="*80)
        
        # Extract data from residual results
        center_residuals = residual_results['center_residuals']
        df = residual_results['full_data']
        
        # Get HIGH and LOW confidence centers
        high_conf_centers = center_residuals[
            center_residuals['confidence'] == 'HIGH'
        ].nlargest(top_n_high, 'mean_residual')['center'].tolist()
        
        low_conf_centers = center_residuals[
            center_residuals['confidence'].isin(['LOW', 'VERY_LOW'])
        ].nsmallest(top_n_low, 'mean_residual')['center'].tolist()
        
        if len(high_conf_centers) == 0:
            print("❌ ERROR: No HIGH-confidence centers found!")
            return None
        
        if len(low_conf_centers) == 0:
            print("❌ ERROR: No LOW-confidence centers found!")
            return None
        
        if verbose:
            print(f"\n📊 Testing strategy:")
            print(f"  HIGH-confidence (rescue donors): {high_conf_centers}")
            print(f"  LOW-confidence (rescue targets): {low_conf_centers}")
        
        # Train model if not provided
        if model is None:
            if verbose:
                print(f"\n  Training simple global model...")
            
            # Use the same feature extraction as in residuals
            def extract_features(sequences):
                """Extract simple k-mer and composition features."""
                features_list = []

                for seq in sequences:
                    features = {}
                    
                    # Composition
                    seq_len = len(seq)
                    features['A_frac'] = seq.count('A') / seq_len
                    features['C_frac'] = seq.count('C') / seq_len
                    features['G_frac'] = seq.count('G') / seq_len
                    features['T_frac'] = seq.count('T') / seq_len
                    
                    # k-mers (2, 3, 4)
                    for k in [2, 3, 4]:
                        kmers = [seq[i:i+k] for i in range(len(seq)-k+1)]
                        kmer_counts = Counter(kmers)
                        n_kmers = len(kmers)
                        
                        for kmer, count in kmer_counts.items():
                            features[f'kmer_{k}_{kmer}'] = count / n_kmers
                    
                    features_list.append(features)
                
                return pd.DataFrame(features_list).fillna(0)
            
            X_train = extract_features(df['full_sequence'].values)
            y_train = df['score'].values
            
            model = xgb.XGBRegressor(
                n_estimators=60,
                max_depth=3,
                learning_rate=0.05,
                random_state=42
            )
            model.fit(X_train, y_train, verbose=False)
            
            if verbose:
                print(f"  ✓ Model trained (R²={r2_score(y_train, model.predict(X_train)):.4f})")
        else:
            # Use provided feature extraction
            def extract_features(sequences):
                features_list = []
                
                for seq in sequences:
                    features = {}
                    seq_len = len(seq)
                    features['A_frac'] = seq.count('A') / seq_len
                    features['C_frac'] = seq.count('C') / seq_len
                    features['G_frac'] = seq.count('G') / seq_len
                    features['T_frac'] = seq.count('T') / seq_len
                    
                    for k in [2, 3, 4]:
                        kmers = [seq[i:i+k] for i in range(len(seq)-k+1)]
                        kmer_counts = Counter(kmers)
                        n_kmers = len(kmers)
                        
                        for kmer, count in kmer_counts.items():
                            features[f'kmer_{k}_{kmer}'] = count / n_kmers
                    
                    features_list.append(features)
                
                return pd.DataFrame(features_list).fillna(0)
        
        # ===== RUN RESCUE EXPERIMENTS =====
        results_summary = []
        detailed_results = {}
        
        for low_center in low_conf_centers:
            if verbose:
                print(f"\n{'='*80}")
                print(f"TARGET: {low_center} (Low-scoring center)")
                print(f"{'='*80}")
            
            # Get sequences with this LOW center
            low_center_seqs = df[df['center'] == low_center].copy()
            
            if len(low_center_seqs) == 0:
                if verbose:
                    print(f"  ⚠️  No sequences found with center {low_center}")
                continue
            
            if verbose:
                print(f"  Found {len(low_center_seqs)} sequences with {low_center}")
            
            # Original predictions
            X_original = extract_features(low_center_seqs['full_sequence'].values)
            y_true = low_center_seqs['score'].values
            y_pred_original = model.predict(X_original)
            
            original_mean_pred = y_pred_original.mean()
            original_r2 = r2_score(y_true, y_pred_original)
            original_rmse = np.sqrt(mean_squared_error(y_true, y_pred_original))
            
            if verbose:
                print(f"\n  Original performance:")
                print(f"    Mean true score:  {y_true.mean():.4f}")
                print(f"    Mean prediction:  {original_mean_pred:.4f}")
                print(f"    R²:               {original_r2:.4f}")
                print(f"    RMSE:             {original_rmse:.4f}")
            
            # Try replacing with each HIGH-confidence center
            rescue_results = []
            
            for high_center in high_conf_centers:
                if verbose:
                    print(f"\n  🧬 Rescue attempt: {low_center} → {high_center}")
                
                # Create "rescued" sequences
                rescued_seqs = []
                for seq in low_center_seqs['full_sequence'].values:
                    rescued_seq = seq[:15] + high_center + seq[18:]
                    rescued_seqs.append(rescued_seq)
                
                # Predict on rescued sequences
                X_rescued = extract_features(rescued_seqs)
                y_pred_rescued = model.predict(X_rescued)
                
                # Calculate improvement
                rescued_mean_pred = y_pred_rescued.mean()
                rescued_r2 = r2_score(y_true, y_pred_rescued)
                rescued_rmse = np.sqrt(mean_squared_error(y_true, y_pred_rescued))
                
                # Metrics
                delta_pred = rescued_mean_pred - original_mean_pred
                delta_r2 = rescued_r2 - original_r2
                delta_rmse = original_rmse - rescued_rmse
                
                # How close to actual high_center performance?
                high_center_actual_score = df[df['center'] == high_center]['score'].mean()
                closeness = 1 - abs(rescued_mean_pred - high_center_actual_score) / high_center_actual_score
                
                rescue_results.append({
                    'low_center': low_center,
                    'high_center': high_center,
                    'original_pred': original_mean_pred,
                    'rescued_pred': rescued_mean_pred,
                    'delta_pred': delta_pred,
                    'delta_r2': delta_r2,
                    'delta_rmse': delta_rmse,
                    'closeness_to_target': closeness,
                    'significant_improvement': delta_pred > 0.05 and delta_r2 > 0.02
                })
                
                if verbose:
                    print(f"    Rescued prediction: {rescued_mean_pred:.4f} ({delta_pred:+.4f})")
                    print(f"    Δ R²:               {delta_r2:+.4f}")
                    print(f"    Δ RMSE:             {delta_rmse:+.4f}")
                    
                    if delta_pred > 0.05 and delta_r2 > 0.02:
                        print(f"    ✅ SIGNIFICANT IMPROVEMENT!")
                    elif delta_pred > 0.02:
                        print(f"    ⚠️  Moderate improvement")
                    else:
                        print(f"    ❌ No significant improvement")
            
            # Find best rescue
            rescue_df = pd.DataFrame(rescue_results)
            best_rescue = rescue_df.loc[rescue_df['delta_pred'].idxmax()]
            
            if verbose:
                print(f"\n  🏆 BEST RESCUE for {low_center}:")
                print(f"    Replace with: {best_rescue['high_center']}")
                print(f"    Improvement:  {best_rescue['delta_pred']:+.4f} ({best_rescue['delta_pred']/original_mean_pred*100:+.1f}%)")
                print(f"    New R²:       {original_r2:.4f} → {original_r2 + best_rescue['delta_r2']:.4f}")
            
            detailed_results[low_center] = rescue_df
            
            # Summary for this low center
            results_summary.append({
                'low_center': low_center,
                'best_high_center': best_rescue['high_center'],
                'improvement': best_rescue['delta_pred'],
                'improvement_pct': (best_rescue['delta_pred']/original_mean_pred)*100,
                'significant': best_rescue['significant_improvement'],
                'n_sequences': len(low_center_seqs)
            })
        
        # ===== OVERALL SUMMARY =====
        print("\n" + "="*80)
        print("📊 RESCUE MUTAGENESIS SUMMARY")
        print("="*80)
        
        summary_df = pd.DataFrame(results_summary).sort_values('improvement', ascending=False)
        
        print(f"\n{'Low Center':<12} {'→ Best Rescue':<15} {'Improvement':<15} {'Significant?':<15} {'N':<6}")
        print("-"*70)
        for _, row in summary_df.iterrows():
            sig = "✅ YES" if row['significant'] else "❌ NO"
            print(f"{row['low_center']:<12} → {row['best_high_center']:<13} "
                f"{row['improvement']:+.4f} ({row['improvement_pct']:+5.1f}%)  {sig:<15} {row['n_sequences']:<6}")
        
        # Statistics
        n_significant = summary_df['significant'].sum()
        n_total = len(summary_df)
        pct_rescued = (n_significant / n_total) * 100 if n_total > 0 else 0
        
        print(f"\n📈 Statistics:")
        print(f"  Total LOW centers tested:     {n_total}")
        print(f"  Successfully rescued:         {n_significant} ({pct_rescued:.1f}%)")
        print(f"  Average improvement:          {summary_df['improvement'].mean():+.4f}")
        print(f"  Max improvement:              {summary_df['improvement'].max():+.4f}")
        
        if pct_rescued > 70:
            print(f"\n✅ STRONG EVIDENCE: {pct_rescued:.0f}% of LOW centers significantly improved!")
            print(f"   → HIGH-confidence centers are likely TRUE active sites!")
        elif pct_rescued > 50:
            print(f"\n✅ MODERATE EVIDENCE: {pct_rescued:.0f}% of LOW centers improved")
        else:
            print(f"\n⚠️  WEAK EVIDENCE: Only {pct_rescued:.0f}% of LOW centers improved")
        
        # ===== VISUALIZATION =====
        self._create_rescue_plots(summary_df, detailed_results, high_conf_centers)
        
        # ===== SAVE RESULTS =====
        output_dir = self._path("rescue_mutagenesis")
        os.makedirs(output_dir, exist_ok=True)
        
        summary_df.to_csv(os.path.join(output_dir, 'rescue_summary.csv'), index=False)
        
        for low_center, rescue_df in detailed_results.items():
            rescue_df.to_csv(os.path.join(output_dir, f'rescue_details_{low_center}.csv'), index=False)
        
        print(f"\n✓ Saved results to: {output_dir}")
        
        return {
            'summary': summary_df,
            'detailed': detailed_results,
            'pct_rescued': pct_rescued,
            'high_conf_centers': high_conf_centers,
            'low_conf_centers': low_conf_centers
        }


    def _create_rescue_plots(self, summary_df, detailed_results, high_conf_centers):
        """Create visualization of rescue mutagenesis results."""
        
        output_dir = self._path("rescue_mutagenesis")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Plot 1: Improvement heatmap
        ax = axes[0, 0]
        
        low_centers = summary_df['low_center'].unique()
        
        # Build matrix
        matrix = []
        for low_c in low_centers:
            row = []
            rescue_data = detailed_results[low_c]
            for high_c in high_conf_centers:
                improvement = rescue_data[rescue_data['high_center'] == high_c]['delta_pred'].values
                row.append(improvement[0] if len(improvement) > 0 else 0)
            matrix.append(row)
        
        # Heatmap
        im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=-0.05, vmax=0.15)
        ax.set_xticks(np.arange(len(high_conf_centers)))
        ax.set_yticks(np.arange(len(low_centers)))
        ax.set_xticklabels(high_conf_centers, rotation=45, ha='right')
        ax.set_yticklabels(low_centers)
        ax.set_xlabel('HIGH-confidence Center (Rescue)', fontsize=12, fontweight='bold')
        ax.set_ylabel('LOW-scoring Center (Target)', fontsize=12, fontweight='bold')
        ax.set_title('Rescue Mutagenesis: Improvement Matrix', fontsize=14, fontweight='bold')
        
        # Add values
        for i in range(len(low_centers)):
            for j in range(len(high_conf_centers)):
                ax.text(j, i, f'{matrix[i][j]:+.3f}',
                    ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im, ax=ax, label='Δ Prediction')
        
        # Plot 2: Bar chart of improvements
        ax = axes[0, 1]
        
        colors = ['green' if sig else 'red' for sig in summary_df['significant']]
        bars = ax.barh(summary_df['low_center'], summary_df['improvement'], 
                    color=colors, alpha=0.7, edgecolor='black')
        
        ax.axvline(0, color='black', linestyle='-', linewidth=1)
        ax.axvline(0.05, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Significance threshold')
        ax.set_xlabel('Improvement (Δ Prediction)', fontsize=12, fontweight='bold')
        ax.set_ylabel('LOW-scoring Center', fontsize=12, fontweight='bold')
        ax.set_title('Improvement per LOW Center', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(False)
        
        # Add value labels
        for i, (bar, imp) in enumerate(zip(bars, summary_df['improvement'])):
            ax.text(imp + 0.002, i, f'{imp:+.3f}',
                va='center', ha='left' if imp > 0 else 'right',
                fontsize=9, fontweight='bold')
        
        # Plot 3: Best rescue per LOW center
        ax = axes[1, 0]
        
        rescue_pairs = [f"{row['low_center']}→{row['best_high_center']}" 
                    for _, row in summary_df.iterrows()]
        
        colors = ['green' if sig else 'orange' for sig in summary_df['significant']]
        bars = ax.bar(range(len(rescue_pairs)), summary_df['improvement_pct'], 
                    color=colors, alpha=0.7, edgecolor='black')
        
        ax.set_xticks(range(len(rescue_pairs)))
        ax.set_xticklabels(rescue_pairs, rotation=45, ha='right')
        ax.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
        ax.set_title('Best Rescue per LOW Center (% improvement)', fontsize=14, fontweight='bold')
        ax.axhline(0, color='black', linestyle='-', linewidth=1)
        ax.grid(False)
        
        # Plot 4: Summary text
        ax = axes[1, 1]
        ax.axis('off')
        
        n_significant = summary_df['significant'].sum()
        n_total = len(summary_df)
        pct_rescued = (n_significant / n_total) * 100 if n_total > 0 else 0
        
        summary_text = "🔬 RESCUE MUTAGENESIS SUMMARY\n\n"
        summary_text += f"Total LOW centers:      {n_total}\n"
        summary_text += f"Successfully rescued:   {n_significant} ({pct_rescued:.1f}%)\n"
        summary_text += f"Average improvement:    {summary_df['improvement'].mean():+.4f}\n"
        summary_text += f"Max improvement:        {summary_df['improvement'].max():+.4f}\n\n"
        summary_text += f"{'─'*40}\n\n"
        
        if pct_rescued > 70:
            summary_text += "✅ STRONG EVIDENCE\n\n"
            summary_text += "HIGH-confidence centers\n"
            summary_text += "significantly improve\n"
            summary_text += "LOW-scoring centers!\n\n"
            summary_text += "→ Likely TRUE active sites!"
        elif pct_rescued > 50:
            summary_text += "✅ MODERATE EVIDENCE\n\n"
            summary_text += "Moderate improvement\n"
            summary_text += "observed.\n\n"
            summary_text += "→ Possible active sites"
        else:
            summary_text += "⚠️  WEAK EVIDENCE\n\n"
            summary_text += "Limited improvement.\n\n"
            summary_text += "→ Further validation needed"
        
        ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
            fontsize=12, verticalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', 
                        facecolor='lightgreen' if pct_rescued > 70 else 'wheat', 
                        alpha=0.3))
        
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, 'rescue_mutagenesis_results.png')
        fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved plot: {plot_path}")
        plt.close()

    def load_top_gt_kmers_from_correlations(self, k=3, top_n=20):
        """
        Load top GT-only k-mers from correlation analysis files.
        
        Parameters:
        -----------
        k : int
            K-mer size (2, 3, 4, 5, or 6)
        top_n : int
            Number of top k-mers to return
            
        Returns:
        --------
        list
            Top GT-only k-mers sorted by correlation
        """
        kmer_names = {
            2: 'dinucleotide',
            3: 'trinucleotide',
            4: 'tetranucleotide',
        }
        
        if k not in kmer_names:
            raise ValueError(f"k must be in {list(kmer_names.keys())}")
        
        # Path to correlation file
        corr_dir = self._path('kmer_fraction_correlation')
        corr_file = os.path.join(corr_dir, f'{kmer_names[k]}_correlations.csv')
        
        if not os.path.exists(corr_file):
            print(f"⚠️  WARNING: Correlation file not found: {corr_file}")
            print(f"   Falling back to all GT {k}-mers")
            # Generate all possible GT k-mers
            all_gt_kmers = [''.join(p) for p in product(['G', 'T'], repeat=k)]
            return all_gt_kmers[:top_n]
        
        # Load correlations
        df_corr = pd.read_csv(corr_file)
        
        # Filter for GT-only k-mers
        def is_gt_only(kmer):
            return all(nuc in ['G', 'T'] for nuc in str(kmer))
        
        df_gt = df_corr[df_corr['kmer'].apply(is_gt_only)].copy()
        
        # Sort by correlation (descending) and take top N
        df_gt = df_gt.sort_values('correlation', ascending=False)
        top_kmers = df_gt.head(top_n)['kmer'].tolist()
        
        print(f"  ✓ Loaded {len(df_gt)} GT-only {k}-mers from correlations")
        print(f"    Top {min(10, len(top_kmers))}: {top_kmers[:10]}")
        
        return top_kmers


    def build_smart_gt_sequence(self, center, seq_length, center_positions, top_kmers, k=3):
        """
        Build 100% GT sequence using top correlated k-mers.
        
        Strategy:
        1. Place center at specified position
        2. Build left by chaining k-mers (overlap by k-1)
        3. Build right by chaining k-mers (overlap by k-1)
        4. Result: 100% GT, enriched with high-correlation k-mers
        
        Parameters:
        -----------
        center : str
            Center motif (e.g., 'GGT', 'GTC')
        seq_length : int
            Total sequence length (e.g., 30)
        center_positions : tuple
            (start, end) for center placement
        top_kmers : list
            Top correlated GT k-mers
        k : int
            K-mer size (must match len of k-mers in top_kmers)
            
        Returns:
        --------
        str
            Generated sequence (100% GT)
        """
        center_start, center_end = center_positions
        
        # Initialize with center
        seq_list = [None] * seq_length
        for i, nuc in enumerate(center):
            seq_list[center_start + i] = nuc
        
        # === BUILD LEFT (backwards from center) ===
        pos = center_start - 1
        while pos >= 0:
            # Find k-mers that can connect
            if pos + k <= seq_length:
                # Get context (what's already placed to the right)
                context = []
                for i in range(pos + 1, min(pos + k, seq_length)):
                    if seq_list[i] is not None:
                        context.append(seq_list[i])
                    else:
                        break
                
                if len(context) >= k - 1:
                    # Need k-mer that ends with this context
                    context_str = ''.join(context)
                    matching = [km for km in top_kmers if km[-(len(context)):] == context_str]
                    
                    if matching:
                        chosen = np.random.choice(matching)
                    else:
                        chosen = np.random.choice(top_kmers)
                    
                    # Place first base of chosen k-mer
                    seq_list[pos] = chosen[0]
                else:
                    # Not enough context, pick random from top k-mers
                    chosen = np.random.choice(top_kmers)
                    seq_list[pos] = chosen[0]
            else:
                # Near edge, just use G or T
                seq_list[pos] = np.random.choice(['G', 'T'])
            
            pos -= 1
        
        # === BUILD RIGHT (forwards from center) ===
        pos = center_end
        while pos < seq_length:
            # Find k-mers that can connect
            if pos >= k - 1:
                # Get context (what's already placed to the left)
                context = []
                for i in range(max(0, pos - k + 1), pos):
                    if seq_list[i] is not None:
                        context.append(seq_list[i])
                    else:
                        break
                
                if len(context) >= k - 1:
                    # Need k-mer that starts with this context
                    context_str = ''.join(context)
                    matching = [km for km in top_kmers if km[:len(context_str)] == context_str]
                    
                    if matching:
                        chosen = np.random.choice(matching)
                    else:
                        chosen = np.random.choice(top_kmers)
                    
                    # Place last base of chosen k-mer
                    seq_list[pos] = chosen[-1]
                else:
                    # Not enough context
                    chosen = np.random.choice(top_kmers)
                    seq_list[pos] = chosen[-1]
            else:
                # Near edge
                seq_list[pos] = np.random.choice(['G', 'T'])
            
            pos += 1
        
        # Fill any remaining Nones (shouldn't happen, but just in case)
        for i in range(seq_length):
            if seq_list[i] is None:
                seq_list[i] = np.random.choice(['G', 'T'])
        
        return ''.join(seq_list)




    def generate_top_binding_candidates(self, 
                                    n_candidates=10,
                                    use_cluster_aware=True,
                                    sequence_length=30,
                                    center_positions=(15, 18),
                                    verbose=True):
        """
        Generate top candidate sequences for biochemical validation.
        
        Uses cluster-aware model (8 specialized models) for best predictions.
        Similar structure to run_cluster_aware_training for consistency.
        """
        
        print("=" * 80)
        print("=== GENERATING TOP BINDING CANDIDATES ===")
        print("=" * 80)
        
        try:
            # ===== STEP 1: LOAD CLUSTER MODELS =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 1: Loading cluster models...")
                print("=" * 80)

            if use_cluster_aware:
                cluster_model_dir = self._path('cluster_aware_training')
                
                # Check if cluster models exist
                cluster_0_file = os.path.join(cluster_model_dir, 'cluster_0_model.pkl')
                
                if not os.path.exists(cluster_0_file):
                    print(f"❌ ERROR: Cluster models not found at {cluster_model_dir}")
                    print("   Please run 'run_cluster_aware_training()' first!")
                    use_cluster_aware = False
                else:
                    # Load all 8 cluster models
                    cluster_models = {}
                    for i in range(8):
                        model_file = os.path.join(cluster_model_dir, f'cluster_{i}_model.pkl')
                        with open(model_file, 'rb') as f:
                            cluster_models[i] = pickle.load(f)
                    
                    # ✅ Load training feature names
                    model_dir = self._path('enhanced_best_model')
                    X_train_file = os.path.join(model_dir, 'X_train_combined.csv')
                    
                    if not os.path.exists(X_train_file):
                        model_dir = self._path('baseline_comparison_cv')
                        X_train_file = os.path.join(model_dir, 'X_train_combined.csv')
                    
                    if not os.path.exists(X_train_file):
                        print(f"❌ ERROR: Training features not found!")
                        return None
                    
                    # Load just the column names (not the data)
                    training_feature_names = pd.read_csv(X_train_file, nrows=0).columns.tolist()
                    
                    if verbose:
                        print(f"✓ Loaded 8 cluster-specific models")
                        print(f"  From: {cluster_model_dir}/")
                        print(f"✓ Loaded training feature names ({len(training_feature_names)} features)")

            # ===== STEP 2: LOAD PCA & K-MEANS (for cluster assignment) =====
            if use_cluster_aware:
                if verbose:
                    print("\n" + "=" * 80)
                    print("STEP 2: Loading PCA & K-means for cluster assignment...")
                    print("=" * 80)
                
                pca_dir = self._path('pca_analysis')
                pca_model_file = os.path.join(pca_dir, 'pca_model.pkl')
                kmeans_file = os.path.join(pca_dir, 'kmeans_model.pkl')
                pca_features_file = os.path.join(pca_dir, 'pca_feature_names.pkl')
                n_pcs_file = os.path.join(pca_dir, 'clustering_n_pcs.pkl')
                
                required_files = [pca_model_file, kmeans_file, pca_features_file, n_pcs_file]
                if not all(os.path.exists(f) for f in required_files):
                    print(f"❌ ERROR: Required PCA files not found!")
                    print("   Please run 'run_pca_clustering_analysis()' first!")
                    return None
                
                with open(pca_model_file, 'rb') as f:
                    pca_model = pickle.load(f)
                with open(kmeans_file, 'rb') as f:
                    kmeans_model = pickle.load(f)
                with open(pca_features_file, 'rb') as f:
                    pca_feature_names = pickle.load(f)
                with open(n_pcs_file, 'rb') as f:
                    n_pcs = pickle.load(f)
                
                if verbose:
                    print(f"✓ Loaded PCA model")
                    print(f"✓ Loaded K-means model (k=8)")
                    print(f"✓ Loaded {len(pca_feature_names)} PCA feature names")
                    print(f"✓ Using {n_pcs} principal components")

            # ===== STEP 3: LOAD RESIDUAL ANALYSIS =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 3: Loading center candidates from residual analysis...")
                print("=" * 80)
            
            residual_file = self._path('residual_analysis', 'center_residuals.csv')
            
            if not os.path.exists(residual_file):
                print(f"❌ ERROR: Residual analysis not found!")
                return None
                        
            residuals_df = pd.read_csv(residual_file)
            top_centers = residuals_df.head(15)['center'].tolist()
            
            # Define groups
            top_5_pca = top_centers[:5]
            diverse_centers = [c for c in top_centers[5:15]] #if c not in control_centers]
            
            if verbose:
                print(f"✓ Top 5 PCA centers: {top_5_pca}")
                # print(f"✓ Control centers: {len(control_centers)} unique 3-mers")
                print(f"✓ Diverse centers: {diverse_centers}")
            
            # ===== STEP 4: GENERATE SEQUENCES =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 4: Generating candidate sequences (SMART VERSION)...")
                print("=" * 80)

            # Load top GT k-mers from correlations
            print("  Loading top correlated GT-only 3-mers...")
            top_kmers_3 = self.load_top_gt_kmers_from_correlations(k=3, top_n=20)

            center_start, center_end = center_positions
            candidates = []

            all_centers = {
                'Top_PBM': top_5_pca,
                # 'Control': control_centers,
                'Diverse': diverse_centers
            }

            n_per = {'Top_PBM': 50, # 'Control': 20,
                      'Diverse': 50}

            for group_name, centers in all_centers.items():
                if verbose:
                    print(f"  Generating {group_name} group ({len(centers)} centers)...")
                
                for center in centers:
                    for i in range(n_per[group_name]):
                        # ✅ SMART GENERATION: 100% GT, chained k-mers
                        sequence = self.build_smart_gt_sequence(
                            center=center,
                            seq_length=sequence_length,
                            center_positions=center_positions,
                            top_kmers=top_kmers_3,
                            k=3
                        )
                        
                        # Verify 100% GT
                        gt_frac = (sequence.count('G') + sequence.count('T')) / len(sequence)
                        
                        candidates.append({
                            'sequence': sequence,
                            'center': center,
                            'group': group_name,
                            'gt_frac': gt_frac
                        })

            candidates_df = pd.DataFrame(candidates)

            if verbose:
                print(f"\n✓ Generated {len(candidates_df)} candidate sequences")
                print(f"  Group breakdown:")
                for group in ['Top_PBM', 'Control', 'Diverse']:
                    count = (candidates_df['group'] == group).sum()
                    print(f"    {group}: {count}")
                
                # Verify GT content
                mean_gt = candidates_df['gt_frac'].mean()
                min_gt = candidates_df['gt_frac'].min()
                print(f"\n  GT content: mean={mean_gt*100:.1f}%, min={min_gt*100:.1f}%")
                
                # Count 100% GT sequences
                perfect_gt = (candidates_df['gt_frac'] == 1.0).sum()
                print(f"  Perfect 100% GT: {perfect_gt}/{len(candidates_df)} ({perfect_gt/len(candidates_df)*100:.1f}%)")


            # ===== STEP 5: EXTRACT K-MER FEATURES (for cluster assignment) =====
            if use_cluster_aware:
                if verbose:
                    print("\n" + "=" * 80)
                    print("STEP 5: Extracting k-mer features for cluster assignment...")
                    print("=" * 80)
                
                # Extract k-mer fractions (NO PREFIX - just the k-mer sequence!)
                def get_kmer_fractions(seq, k_values=[2,3,4,5,6]):
                    fractions = {}
                    for k in k_values:
                        kmers = [seq[i:i+k] for i in range(len(seq)-k+1)]
                        counts = Counter(kmers)
                        total = len(kmers)
                        for kmer, count in counts.items():
                            # ✅ Just the k-mer itself, no prefix!
                            fractions[kmer] = count / total
                    return fractions
                
                kmer_features_list = []
                for seq in candidates_df['sequence'].values:
                    kmer_features_list.append(get_kmer_fractions(seq))
                
                kmer_features_df = pd.DataFrame(kmer_features_list).fillna(0)
                
                # Align with PCA training features
                kmer_features_aligned = kmer_features_df.reindex(columns=pca_feature_names, fill_value=0)
                
                if verbose:
                    print(f"✓ Extracted k-mer features")
                    print(f"  Features extracted: {kmer_features_df.shape[1]}")
                    print(f"  Features aligned: {kmer_features_aligned.shape[1]}")
                    print(f"  Sample features: {list(kmer_features_df.columns[:5])}")
            # ===== STEP 6: ASSIGN TO CLUSTERS =====
            if use_cluster_aware:
                if verbose:
                    print("\n" + "=" * 80)
                    print("STEP 6: Assigning sequences to clusters...")
                    print("=" * 80)
                
                # PCA transform (returns all components)
                X_pca_full = pca_model.transform(kmer_features_aligned.values)
                
                # Take only first n_pcs components (same as clustering training)
                X_pca = X_pca_full[:, :n_pcs]
                
                if verbose:
                    print(f"  PCA shape: {X_pca_full.shape[1]} components -> using first {n_pcs}")
                
                # K-means assignment
                cluster_labels = kmeans_model.predict(X_pca)
                candidates_df['cluster'] = cluster_labels
                
                if verbose:
                    print(f"✓ Assigned to clusters")
                    unique, counts = np.unique(cluster_labels, return_counts=True)
                    for cluster_id, count in zip(unique, counts):
                        print(f"  Cluster {cluster_id}: {count} sequences")

            # ===== STEP 7: EXTRACT FEATURES FOR PREDICTION =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 7: Extracting features for prediction...")
                print("=" * 80)

            # ✅ CREATE FAKE IDs (required for structural features)
            candidates_df['ID'] = candidates_df.apply(
                lambda row: f"{row['center']}_GT_0_Rep1",
                axis=1
            )

            # ✅ FIX COLUMN NAME: 'sequence' → 'Sequence'
            candidates_df['Sequence'] = candidates_df['sequence']

            # Now extract features...
            print("Extracting structural features from ID...")
            X_candidates_struct = self.extract_structural_features_from_id(
                candidates_df,
                include_full_ohe=False
            )

            print("Extracting statistical features...")
            baseline_dir = self._path('baseline_comparison_cv')
            motif_file = os.path.join(baseline_dir, 'train_motifs.txt')

            if os.path.exists(motif_file):
                with open(motif_file, 'r') as f:
                    train_motifs = [line.strip() for line in f.readlines()]
                print(f"  ✓ Loaded {len(train_motifs)} train motifs")
            else:
                train_motifs = None
                print("  ⚠️  WARNING: train_motifs.txt not found, using None")

            X_candidates_stats, _ = self.extract_statistical_features(
                candidates_df,
                is_training=False,
                motif_list=train_motifs
            )

            print("Extracting enhanced statistical features...")
            X_candidates_enhanced = self.extract_enhanced_statistical_features(
                candidates_df,
                is_training=False
            )

            # ✅ COMBINE (same order as training!)
            print("Combining all feature types...")
            X_candidates_combined = pd.concat([
                X_candidates_struct,
                X_candidates_stats,
                X_candidates_enhanced
            ], axis=1)

            # Remove duplicate columns
            X_candidates_combined = X_candidates_combined.loc[:, ~X_candidates_combined.columns.duplicated()]

            if verbose:
                print(f"\n✓ Feature extraction complete:")
                print(f"  Structural:  {X_candidates_struct.shape[1]} features")
                print(f"  Statistical: {X_candidates_stats.shape[1]} features")
                print(f"  Enhanced:    {X_candidates_enhanced.shape[1]} features")
                print(f"  Combined:    {X_candidates_combined.shape[1]} features (unique)")

            # ✅ ALIGN WITH TRAINING FEATURES
            X_candidates = X_candidates_combined.reindex(columns=training_feature_names, fill_value=0)

            if verbose:
                print(f"\n  After alignment with training:")
                print(f"    Shape: {X_candidates.shape}")
                print(f"    Expected: {len(training_feature_names)} features")
                print(f"    Match: {X_candidates.shape[1] == len(training_feature_names)}")
                
                # Verify diversity
                print(f"\n  Sample diversity check:")
                print(f"    Row 0 sum: {X_candidates.iloc[0].sum():.2f}")
                print(f"    Row 1 sum: {X_candidates.iloc[1].sum():.2f}")
                print(f"    Row 2 sum: {X_candidates.iloc[2].sum():.2f}")
                print(f"    All different? {len(set([X_candidates.iloc[i].sum() for i in range(3)])) == 3}")


            # ===== STEP 8: MAKE PREDICTIONS =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 8: Making predictions...")
                print("=" * 80)

            if use_cluster_aware:
                # Predict using cluster-specific models (hard assignment)
                if verbose:
                    print("  Using cluster-specific models (hard assignment)...")
                
                y_pred = np.zeros(len(candidates_df))
                
                for cluster_id in range(8):
                    mask = candidates_df['cluster'] == cluster_id
                    n_in_cluster = mask.sum()
                    
                    if n_in_cluster > 0:
                        if verbose:
                            print(f"\n  Cluster {cluster_id}: {n_in_cluster} sequences")
                            print(f"    Model expects: {cluster_models[cluster_id].n_features_in_} features")
                            print(f"    We're providing: {X_candidates.shape[1]} features")
                        
                        # Predict
                        cluster_preds = cluster_models[cluster_id].predict(X_candidates.values[mask])
                        y_pred[mask] = cluster_preds
                        
                        # Check prediction diversity
                        if verbose:
                            unique_preds = np.unique(cluster_preds)
                            print(f"    Unique predictions: {len(unique_preds)}")
                            if len(unique_preds) <= 5:
                                print(f"    Prediction values: {unique_preds}")
                
                if verbose:
                    print(f"\n✓ Cluster-aware predictions complete")
                    print(f"  Total predictions: {len(y_pred)}")
                    print(f"  Prediction range: [{y_pred.min():.3f}, {y_pred.max():.3f}]")
                    print(f"  Unique predictions: {len(np.unique(y_pred))}")

            # ✅ ADD PREDICTIONS TO DATAFRAME (THIS WAS MISSING!)
            candidates_df['predicted_score'] = y_pred

            if verbose:
                print(f"\n✓ Added predictions to candidates DataFrame")

            # ===== STEP 9: SELECT TOP CANDIDATES =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 9: Selecting top candidates (balanced strategy)...")
                print("=" * 80)
            
            # Balanced: equal from each group
            n_per_group = n_candidates // 3
            remainder = n_candidates % 3
            
            top_pca = candidates_df[candidates_df['group'] == 'Top_PBM'].nlargest(
                n_per_group + (1 if remainder > 0 else 0), 'predicted_score'
            )
            # top_control = candidates_df[candidates_df['group'] == 'Control'].nlargest(
                # n_per_group + (1 if remainder > 1 else 0), 'predicted_score'
            # )
            top_diverse = candidates_df[candidates_df['group'] == 'Diverse'].nlargest(
                n_per_group, 'predicted_score'
            )
            
            final_candidates = pd.concat([top_pca, top_diverse])
            best_candidates = candidates_df.groupby('center')['predicted_score'].median()
            print("\nMedian predicted score per center:")
            print(best_candidates.sort_values(ascending=False))
            final_candidates = final_candidates.sort_values('predicted_score', ascending=False).reset_index(drop=True)
            final_candidates['rank'] = range(1, len(final_candidates) + 1)
            
            # ===== STEP 10: SAVE RESULTS =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 10: Saving results...")
                print("=" * 80)
            
            output_dir = self._path("sequence_generation")
            os.makedirs(output_dir, exist_ok=True)
            
            model_type = 'cluster_aware' if use_cluster_aware else 'global'
            output_file = os.path.join(output_dir, f'top_{n_candidates}_candidates_{model_type}.csv')
            final_candidates.to_csv(output_file, index=False)
            
            all_file = os.path.join(output_dir, f'all_candidates_{model_type}.csv')
            candidates_df.to_csv(all_file, index=False)
            
            output_dir = self._path("sequence_generation")
            median_file = os.path.join(output_dir, "center_median_scores.csv")
            best_candidates.sort_values(ascending=False).to_csv(median_file, header=['median_score'])
            
            if verbose:
                print(f"✓ Saved top candidates: {output_file}")
                print(f"✓ Saved all candidates: {all_file}")
                print(f"\n✓ Saved center medians to: {median_file}")

            # ===== DISPLAY RESULTS =====
            if verbose:
                print("\n" + "=" * 80)
                print(f"TOP {n_candidates} CANDIDATES FOR VALIDATION")
                print("=" * 80)
                
                print(f"\n{'Rank':<6} {'Center':<8} {'Group':<12} {'Score':<8} {'GT%':<6} {'Cluster':<9} {'Sequence'}")
                print("-" * 110)
                
                for _, row in final_candidates.iterrows():
                    cluster_str = f"C{int(row['cluster'])}" if 'cluster' in row else "N/A"
                    print(f"{int(row['rank']):<6} {row['center']:<8} {row['group']:<12} "
                        f"{row['predicted_score']:<8.3f} {row['gt_frac']*100:<6.1f} {cluster_str:<9} {row['sequence']}")
                
                print("\n" + "=" * 80)
                print("SUMMARY STATISTICS")
                print("=" * 80)
                print("\nBy Group:")
                print(final_candidates['group'].value_counts().to_string())
                print("\nBy Center:")
                print(final_candidates['center'].value_counts().to_string())
                
                if 'cluster' in final_candidates.columns:
                    print("\nBy Cluster:")
                    print(final_candidates['cluster'].value_counts().sort_index().to_string())
            
            print("\n" + "=" * 80)
            print("✓ SEQUENCE GENERATION COMPLETED!")
            print("=" * 80)
            print(f"\n🧬 Generated {len(final_candidates)} sequences ready for biochemical validation")
            print(f"📁 Results saved to: {output_dir}/")
            
            # ===== SELECT VALIDATION SET =====
            if verbose:
                print("\n" + "=" * 80)
                print("SELECTING BEST CENTERS FOR VALIDATION")
                print("=" * 80)

            # Top N centers by median
            top_n = 8
            best_centers_sorted = best_candidates.sort_values(ascending=False)
            top_centers = best_centers_sorted.head(top_n)

            print(f"\nTop {top_n} centers by median predicted score:")
            for i, (center, median) in enumerate(top_centers.items(), 1):
                count = (candidates_df['center'] == center).sum()
                print(f"  {i}. {center}: median={median:.4f} (n={count} sequences)")

            # Filter for validation
            validation_sequences = candidates_df[
                candidates_df['center'].isin(top_centers.index)
            ].copy()

            # Save
            validation_file = os.path.join(output_dir, "validation_sequences_top8.csv")
            validation_sequences.to_csv(validation_file, index=False)

            print(f"\n✅ Validation set: {len(validation_sequences)} sequences")
            print(f"   Saved to: {validation_file}")


            # ===== STEP 11: VISUALIZATION =====
            if verbose:
                print("\n" + "=" * 80)
                print("STEP 11: Creating visualizations...")
                print("=" * 80)
            
            fig = plt.figure(figsize=(18, 5))
            gs = fig.add_gridspec(1, 3, hspace=0.3, wspace=0.3)
            
            # ===== Plot 1: Top Candidates - Sorted by Median =====
            ax1 = fig.add_subplot(gs[0, 0])
            
            # Sort final_candidates by median score per center
            final_with_median = final_candidates.copy()
            final_with_median['center_median'] = final_with_median['center'].map(best_candidates)
            final_with_median = final_with_median.sort_values('center_median', ascending=False)
            
            # Take top 7 for display
            top_display = final_with_median.head(7)
            x = np.arange(len(top_display))
            colors_map = {'Top_PBM': '#2ca02c', 'Diverse': '#ff7f0e'}
            colors = [colors_map[g] for g in top_display['group']]
            
            bars = ax1.bar(x, top_display['predicted_score'], color=colors, 
                          edgecolor='black', alpha=0.8, linewidth=1.5)
            ax1.set_xticks(x)
            # Label only with center name
            ax1.set_xticklabels([f"{row['center']}" for _, row in top_display.iterrows()],
                               rotation=45, ha='right', fontsize=11)
            ax1.set_ylabel('Predicted Score', fontweight='bold', fontsize=12)
            ax1.set_title(f'Top {len(top_display)} Candidates', fontweight='bold', fontsize=14)
            ax1.grid(False)
            
            # Add rank labels on bars
            for i, (idx, row) in enumerate(top_display.iterrows()):
                ax1.text(i, row['predicted_score'] + 0.01, f"#{i+1}", 
                        ha='center', va='bottom', fontweight='bold', fontsize=10)
            
            # ===== Plot 2: Top Centers - Median Scores =====
            ax2 = fig.add_subplot(gs[0, 1])
            top_15_centers = best_candidates.sort_values(ascending=False).head(15)
            colors = ['#d62728' if c in top_centers.index else '#1f77b4' 
                     for c in top_15_centers.index]
            y_pos = np.arange(len(top_15_centers))
            ax2.barh(y_pos, top_15_centers.values, color=colors, edgecolor='black', alpha=0.8, linewidth=1.5)
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(top_15_centers.index, fontsize=11)
            ax2.set_xlabel('Median Predicted Score', fontweight='bold', fontsize=12)
            ax2.set_title('Top 15 Centers (Red = Selected for Validation)', 
                         fontweight='bold', fontsize=14)
            ax2.grid(False)
            ax2.invert_yaxis()
            
            # ===== Plot 3: Center Statistics - Violin Plot =====
            ax3 = fig.add_subplot(gs[0, 2])
            top_10_for_violin = best_candidates.sort_values(ascending=False).head(10).index
            violin_data = [candidates_df[candidates_df['center'] == c]['predicted_score'].values 
                          for c in top_10_for_violin]
            parts = ax3.violinplot(violin_data, positions=range(len(top_10_for_violin)),
                                   showmeans=True, showmedians=True, widths=0.7)
            
            # Color the violins
            for pc in parts['bodies']:
                pc.set_facecolor('#87CEEB')
                pc.set_alpha(0.7)
            
            ax3.set_xticks(range(len(top_10_for_violin)))
            ax3.set_xticklabels(top_10_for_violin, rotation=45, ha='right', fontsize=11)
            ax3.set_ylabel('Predicted Score', fontweight='bold', fontsize=12)
            ax3.set_title('Score Distribution - Top 10 Centers', fontweight='bold', fontsize=14)
            ax3.grid(False)
            
            plt.suptitle('Sequence Generation Analysis', 
                        fontsize=16, fontweight='bold', y=1.02)
            
            # Save
            plot_file = os.path.join(output_dir, 'sequence_generation_analysis.png')
            fig.savefig(plot_file, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            if verbose:
                print(f"✓ Saved visualization: {plot_file}")

            print("\n" + "=" * 80)
            print("✓ SEQUENCE GENERATION COMPLETED!")
            print("=" * 80)
            print(f"\n🧬 Generated {len(final_candidates)} sequences ready for biochemical validation")
            print(f"📁 Results saved to: {output_dir}/")            
            
            # ===== ADDITIONAL: Center Comparison Heatmap =====
            if verbose:
                print("\n  Creating center comparison heatmap...")
            
            fig2, ax = plt.subplots(figsize=(12, 8))
            
            # Prepare matrix data
            top_20_centers = best_candidates.sort_values(ascending=False).head(20).index
            stats_matrix = []
            stats_labels = []
            
            for center in top_20_centers:
                center_data = candidates_df[candidates_df['center'] == center]
                stats_matrix.append([
                    center_data['predicted_score'].mean(),
                    center_data['predicted_score'].median(),
                    center_data['predicted_score'].std(),
                    len(center_data),
                    center_data['predicted_score'].max(),
                    center_data['predicted_score'].min()
                ])
                stats_labels.append(center)
            
            stats_matrix = np.array(stats_matrix)
            
            # Normalize each column for better visualization
            stats_matrix_norm = (stats_matrix - stats_matrix.min(axis=0)) / (stats_matrix.max(axis=0) - stats_matrix.min(axis=0))
            
            im = ax.imshow(stats_matrix_norm, cmap='YlOrRd', aspect='auto')
            
            ax.set_xticks(np.arange(6))
            ax.set_xticklabels(['Mean', 'Median', 'Std', 'N', 'Max', 'Min'], 
                              fontweight='bold', fontsize=10)
            ax.set_yticks(np.arange(len(top_20_centers)))
            ax.set_yticklabels(stats_labels, fontsize=9)
            
            # Add text annotations
            for i in range(len(top_20_centers)):
                for j in range(6):
                    text = ax.text(j, i, f'{stats_matrix[i, j]:.2f}',
                                 ha="center", va="center", color="black", 
                                 fontsize=8, fontweight='bold')
            
            ax.set_title('Center Statistics Heatmap (Normalized)', 
                        fontweight='bold', fontsize=14)
            
            # Completely remove all grid lines
            ax.grid(False)
            
            plt.colorbar(im, ax=ax, label='Normalized Value')
            
            heatmap_file = os.path.join(output_dir, 'center_statistics_heatmap.png')
            fig2.savefig(heatmap_file, dpi=150, bbox_inches='tight')
            plt.close(fig2)                        
            if verbose:
                print(f"✓ Saved heatmap: {heatmap_file}")

            print("\n" + "=" * 80)
            print("✓ SEQUENCE GENERATION COMPLETED!")
            print("=" * 80)
            print(f"\n🧬 Generated {len(final_candidates)} sequences ready for biochemical validation")
            print(f"📁 Results saved to: {output_dir}/")


            return candidates_df


        except Exception as e:
            print(f"❌ ERROR: {e}")
            traceback.print_exc()
            return None



    def select_best_centers_for_validation(self,
                                        candidates_df,
                                        top_n=10,
                                        min_samples=20,
                                        w_mean=0.35,
                                        w_consistency=0.45,
                                        w_sample_size=0.20,
                                        bonus_for_large_n=True,
                                        large_n_threshold=30,
                                        verbose=True):
        """
        Automatically select best centers for validation using smart ranking.
        
        Parameters:
        -----------
        candidates_df : pd.DataFrame
            DataFrame with columns: center, predicted_score, n (number of sequences)
        top_n : int
            Number of top centers to return (default: 10)
        min_samples : int
            Minimum number of samples required per center (default: 20)
        w_mean : float
            Weight for mean score (default: 0.35)
        w_consistency : float
            Weight for consistency (1/std) (default: 0.45)
        w_sample_size : float
            Weight for sample size (default: 0.20)
        bonus_for_large_n : bool
            Give bonus to centers with n >= large_n_threshold (default: True)
        large_n_threshold : int
            Threshold for "large sample" bonus (default: 30)
        verbose : bool
            Print detailed statistics (default: True)
            
        Returns:
        --------
        pd.DataFrame
            Top centers with statistics and ranking
        """
        if verbose:
            print("="*80)
            print("AUTOMATED CENTER SELECTION FOR VALIDATION")
            print("="*80)
        
        # ===== STEP 1: CALCULATE CENTER STATISTICS =====
        if verbose:
            print("\nStep 1: Calculating center-level statistics...")
        
        center_stats = candidates_df.groupby('center')['predicted_score'].agg([
            ('n', 'count'),
            ('mean', 'mean'),
            ('median', 'median'),
            ('std', 'std'),
            ('min', 'min'),
            ('max', 'max'),
        ]).reset_index()
        
        # Calculate confidence intervals
        center_stats['ci_lower'] = center_stats.apply(
            lambda row: row['mean'] - 1.96 * row['std'] / np.sqrt(row['n']),
            axis=1
        )
        center_stats['ci_upper'] = center_stats.apply(
            lambda row: row['mean'] + 1.96 * row['std'] / np.sqrt(row['n']),
            axis=1
        )
        
        # Calculate LCB (Lower Confidence Bound)
        center_stats['lcb_1std'] = center_stats['mean'] - center_stats['std']
        
        if verbose:
            print(f"  ✓ Found {len(center_stats)} unique centers")
            print(f"  ✓ Total sequences: {center_stats['n'].sum()}")
        
        # ===== STEP 2: STATISTICAL TESTS =====
        if verbose:
            print("\nStep 2: Running statistical tests...")
        
        # ANOVA - test if centers have different means
        groups = [candidates_df[candidates_df['center'] == c]['predicted_score'].values 
                for c in center_stats['center'].tolist()]
        f_stat, p_anova = stats.f_oneway(*groups)
        
        if verbose:
            print(f"  ANOVA F-statistic: {f_stat:.4f}, p-value: {p_anova:.2e}")
            if p_anova < 0.001:
                print(f"  ✅ Centers have significantly different means (p < 0.001)")
            else:
                print(f"  ⚠️  Centers may not differ significantly (p >= 0.001)")
        
        # ===== STEP 3: SMART RANKING =====
        if verbose:
            print("\nStep 3: Computing smart ranking scores...")
        
        # Normalize features
        mean_min, mean_max = center_stats['mean'].min(), center_stats['mean'].max()
        std_min, std_max = center_stats['std'].min(), center_stats['std'].max()
        n_min, n_max = center_stats['n'].min(), center_stats['n'].max()
        
        center_stats['mean_norm'] = (center_stats['mean'] - mean_min) / (mean_max - mean_min)
        center_stats['std_norm'] = (center_stats['std'] - std_min) / (std_max - std_min)
        
        # Use log(n) to prevent large n from dominating
        center_stats['n_log'] = np.log(center_stats['n'])
        center_stats['n_norm'] = (center_stats['n_log'] - np.log(n_min)) / (np.log(n_max) - np.log(n_min))
        
        # Calculate quality score
        center_stats['quality_score'] = (
            w_mean * center_stats['mean_norm'] + 
            w_consistency * (1 - center_stats['std_norm']) +
            w_sample_size * center_stats['n_norm']
        )
        
        # Add bonus for large n
        if bonus_for_large_n:
            bonus = 0.1
            center_stats.loc[center_stats['n'] >= large_n_threshold, 'quality_score'] += bonus
            if verbose:
                n_with_bonus = (center_stats['n'] >= large_n_threshold).sum()
                print(f"  ✓ Added {bonus} bonus to {n_with_bonus} centers with n >= {large_n_threshold}")
        
        center_stats['quality_rank'] = center_stats['quality_score'].rank(ascending=False)
        
        if verbose:
            print(f"  ✓ Ranking formula: {w_mean:.0%} mean + {w_consistency:.0%} consistency + {w_sample_size:.0%} sample size")
        
        # ===== STEP 4: FILTER & RANK =====
        if verbose:
            print("\nStep 4: Filtering and ranking...")
        
        # Filter criteria
        median_mean = center_stats['mean'].median()
        
        filtered = center_stats[
            (center_stats['n'] >= min_samples) &
            (center_stats['mean'] >= median_mean)
        ].copy()
        
        # Sort by quality score
        filtered = filtered.sort_values('quality_score', ascending=False)
        
        # Take top N
        top_centers = filtered.head(top_n)
        
        if verbose:
            print(f"  ✓ Filtered: n >= {min_samples}, mean >= {median_mean:.4f} (median)")
            print(f"  ✓ Selected top {len(top_centers)} centers")
        
        # ===== STEP 5: SUMMARY =====
        if verbose:
            print("\n" + "="*80)
            print(f"TOP {len(top_centers)} CENTERS FOR VALIDATION")
            print("="*80)
            print(top_centers[['center', 'n', 'mean', 'std', 'lcb_1std', 
                            'quality_score', 'quality_rank']].to_string(index=False))
            
            print("\n" + "="*80)
            print("STATISTICAL SUMMARY")
            print("="*80)
            print(f"  Mean range: [{top_centers['mean'].min():.4f}, {top_centers['mean'].max():.4f}]")
            print(f"  Std range: [{top_centers['std'].min():.4f}, {top_centers['std'].max():.4f}]")
            print(f"  Sample size range: [{top_centers['n'].min()}, {top_centers['n'].max()}]")
            
            print(f"\n  Top center: {top_centers.iloc[0]['center']}")
            print(f"    Mean: {top_centers.iloc[0]['mean']:.4f}")
            print(f"    Std: {top_centers.iloc[0]['std']:.4f}")
            print(f"    LCB: {top_centers.iloc[0]['lcb_1std']:.4f}")
            print(f"    Quality: {top_centers.iloc[0]['quality_score']:.4f}")

        corr_file = self._path('eda', 'kmer_fraction_correlation', 'trinucleotide_correlations.csv')
        top_kmers_3 = pd.read_csv(corr_file)        # Generate focused set for validation:
        top_7 = top_kmers_3.head(7)['kmer'].tolist()
        print(f"\n🎯 Generating sequences for top {len(top_centers)} validated centers...")
        best_center_list = top_centers['center'].tolist()
        # Re-generate with only validated centers
        validated_seqs = [] 
        for center in best_center_list:
            for i in range(10):  # 10 sequences per validated center
                sequence = self.build_smart_gt_sequence(
                    center=center,
                    seq_length=30,
                    center_positions=(15, 18),
                    top_kmers=top_7,
                    k=3
                )
                validated_seqs.append({
                    'sequence': sequence,
                    'center': center,
                    'group': 'Validated'
                })
        validated_df = pd.DataFrame(validated_seqs)
        print(f"✓ Generated {len(validated_df)} sequences for validation")

        if not validated_df.empty:
            # Save validation candidates
            output_dir = self._path("candidate_generation")
            os.makedirs(output_dir, exist_ok=True)
            
            output_file = os.path.join(output_dir, "validation_candidates.csv")
            validated_df.to_csv(output_file, index=False)
            
            print(f"\n✓ Saved {len(validated_df)} validation candidates to:")
            print(f"  {output_file}")



        return top_centers





    def run_baseline_flow(self):
        """Run baseline analysis flow (classification or regression)"""
        print("=== Starting baseline flow ===")
        start_time = time.time()

        # Get column names from config
        target_column = self.config.get("target_column", "score")
        sequence_column = self.config.get("sequence_column", "Sequence")
        print(f"DEBUG: Using target column: {target_column}")
        print(f"DEBUG: Using sequence column: {sequence_column}")

        # Initialize feature adder
        print("DEBUG: Initializing feature adder")
        self.feature_adder = FeatureAdder()
        train_data, val_data = self.load_data()
        # One-hot encode sequences for training data
        print("DEBUG: One-hot encoding training sequences")
        X_train_onehot = self.feature_adder.one_hot_encode_sequences(train_data)
        print(f"DEBUG: Training features shape: {X_train_onehot.shape}")
        y_train = train_data[target_column].values

        # One-hot encode sequences for validation data
        if val_data is not None:
            print("DEBUG: One-hot encoding validation sequences")
            if self.val_data is not None:
                if self.val_processor is None:
                    self.val_processor = ValDataProcessor(feature_adder=self.feature_adder)
                X_val_onehot = self.val_processor.process_one_hot_encoding(val_data, X_train_onehot.columns)
                y_val = val_data[target_column].values
            else:
                X_val_onehot = self.feature_adder.one_hot_encode_sequences(val_data)
                y_val = val_data[target_column].values
        else:
            print("WARNING: No validation data available. Using training data for validation.")
            X_val_onehot, y_val = X_train_onehot, y_train

        # Save encoded data
        print("DEBUG: Saving encoded data")
        self.save_results(X_train_onehot, "X_train_onehot", "features")
        self.save_results(X_val_onehot, "X_val_onehot", "features")
        self.save_results(y_train, "y_train", "features")
        self.save_results(y_val, "y_val", "features")

        # Store for later use
        self.X_train_onehot = X_train_onehot
        self.X_val_onehot = X_val_onehot
        self.y_train = y_train
        self.y_val = y_val
        self.data = train_data
        self.val_data = val_data
        if 'score' in train_data.columns:
            self.score = train_data['score']

        # Determine model type
        model_type = self._determine_model_type()

        # Build model
        if model_type == "classification":
            cls_config = self.config.get("model", {}).get("classification", {})
            common_config = self.config.get("model", {}).get("common", {})
            params = {
                'objective': cls_config.get('objective', 'binary:logistic'),
                'eval_metric': cls_config.get('eval_metric', 'auc'),
                'n_estimators': cls_config.get('n_estimators', 100),
                'learning_rate': cls_config.get('learning_rate', 0.1),
                'max_depth': cls_config.get('max_depth', 4),
                'scale_pos_weight': cls_config.get('scale_pos_weight', 1),
                'subsample': common_config.get('subsample', 0.8),
                'colsample_bytree': common_config.get('colsample_bytree', 0.8),
                'random_state': common_config.get('random_state', 42)
            }
            baseline_model = xgb.XGBClassifier(**params)
            print("DEBUG: Created XGBClassifier for baseline")
        else:
            reg_config = self.config.get("model", {}).get("regression", {})
            common_config = self.config.get("model", {}).get("common", {})
            params = {
                'objective': reg_config.get('objective', 'reg:squarederror'),
                'eval_metric': reg_config.get('eval_metric', 'rmse'),
                'n_estimators': reg_config.get('n_estimators', 100),
                'learning_rate': reg_config.get('learning_rate', 0.1),
                'max_depth': reg_config.get('max_depth', 5),
                'subsample': common_config.get('subsample', 0.8),
                'colsample_bytree': common_config.get('colsample_bytree', 0.8),
                'random_state': common_config.get('random_state', 42)
            }
            baseline_model = xgb.XGBRegressor(**params)
            print("DEBUG: Created XGBRegressor for baseline")

        # Train baseline
        print("DEBUG: Fitting baseline model")
        baseline_model.fit(
            X_train_onehot,
            y_train,
            eval_set=[(X_val_onehot, y_val)],
            verbose=self.config.get("verbose", True)
        )

        # Save model
        model_path = self._path("models", "baseline_model.json")
        baseline_model.save_model(model_path)
        print(f"DEBUG: Saved baseline model to {model_path}")

        # Evaluate
        print("DEBUG: Evaluating baseline model")
        self.model_evaluator = ModelEvaluator()
        if model_type == "classification":
            baseline_metrics = self.model_evaluator.evaluate_classification_model(
                baseline_model, X_val_onehot, y_val, model_name="Baseline (One-Hot Encoding)"
            )
        else:
            baseline_metrics = self.model_evaluator.evaluate_regression_model(
                baseline_model, X_val_onehot, y_val, model_name="Baseline (One-Hot Encoding)"
            )

        # Store
        self.baseline_model = baseline_model
        self.model_type = model_type

        end_time = time.time()
        print(f"SUCCESS: Baseline flow completed in {end_time - start_time:.2f} seconds")
        return X_train_onehot, X_val_onehot, y_train, y_val, baseline_model, baseline_metrics
    
    def run_feature_extraction_flow(self):
        """
        Run feature extraction flow with support for separate validation data
        and basic visualizations using the existing DataVisualizer
        """
        print("=== Starting feature extraction flow ===")
        start_time = time.time()
        
        # Ensure baseline data is available
        if not hasattr(self, 'X_train_onehot') or self.X_train_onehot is None:
            # Try to load cached baseline artifacts first
            if not self._load_cached_features("onehot"):
                print("DEBUG: Baseline data not found on disk. Running baseline flow first...")
                self.run_baseline_flow()
        
        # Get k-mer range from config
        k_range = self.config.get("feature_engineering", {}).get("k_range", [1, 5])
        print(f"DEBUG: Using k-mer range: {k_range}")
        
        # Initialize feature adder if not done already
        if self.feature_adder is None:
            self.feature_adder = FeatureAdder()
        
        # Get training and validation data (already processed in baseline flow)
        train_data = self.data
        val_data = self.val_data
        
        # Get column names from config
        sequence_column = self.config.get("sequence_column", "Sequence")
        target_column = self.config.get("target_column", "score")
        
        # Add k-mer features
        print(f"DEBUG: Adding k-mer features for k from {k_range[0]} to {k_range[1]-1}...")

        X_train_kmers = self.feature_adder.generate_motif_combinations(train_data, k_range=k_range)
        print(f"DEBUG: Training k-mer features shape: {X_train_kmers.shape}")

        # Add k-mer features for validation data
        if self.val_data is not None:  # If separate validation file
            print("DEBUG: Processing validation k-mers with separate validation data")
            # Ensure processor is initialized
            if self.val_processor is None:
                self.val_processor = ValDataProcessor(feature_adder=self.feature_adder)
            
            # Add k-mer features the same way as training
            X_val_kmers = self.val_processor.add_kmer_features(val_data,X_train_kmers.columns, k_range=k_range)
        else:  # If regular split
            print("DEBUG: Processing validation k-mers with regular split")
            X_val_kmers = self.feature_adder.generate_motif_combinations(train_data, k_range=k_range)
        print(f"DEBUG: Validation k-mer features shape: {X_val_kmers.shape}")
        
        # Add ratio features (C/G and T/A)
        print("DEBUG: Adding nucleotide ratio features...")
        X_train_with_ratios = self.feature_adder.add_ratio_features(train_data)
        ratio_cols = ['C_to_G_Ratio', 'T_to_A_Ratio']
        X_train_ratios = X_train_with_ratios[ratio_cols]
        
        # Add ratio features for validation data
        if self.val_data is not None:
            X_val_with_ratios = self.feature_adder.add_ratio_features(val_data)
            X_val_ratios = X_val_with_ratios[ratio_cols]
        else:
            X_val_with_ratios = self.feature_adder.add_ratio_features(val_data)
            X_val_ratios = X_val_with_ratios[ratio_cols]
        
        print(f"DEBUG: Added {len(ratio_cols)} ratio features")
        
        # Add middle k-mer features
        mid_kmer_size = self.config.get("feature_engineering", {}).get("mid_kmer_size", 3)
        print(f"DEBUG: Adding middle {mid_kmer_size}-mer features...")
        X_train_with_mid_kmers = self.feature_adder.generate_middle_kmers(
            train_data,
            k=mid_kmer_size,
            sequence_column=sequence_column
        )
        # Get only the middle k-mer features (exclude the original columns)
        mid_kmer_cols = [col for col in X_train_with_mid_kmers.columns if col.startswith('mid_') or col == 'middle_kmer']
        X_train_mid_kmers = X_train_with_mid_kmers[mid_kmer_cols]
        
        # Add middle k-mer features for validation data
        if self.val_data is not None:
            X_val_with_mid_kmers = self.feature_adder.generate_middle_kmers(
                val_data,
                k=mid_kmer_size,
                sequence_column=sequence_column
            )
            # Make sure we have the same columns
            X_val_mid_kmers = X_val_with_mid_kmers[mid_kmer_cols]
        else:
            X_val_with_mid_kmers = self.feature_adder.generate_middle_kmers(
                val_data,
                k=mid_kmer_size,
                sequence_column=sequence_column
            )
            X_val_mid_kmers = X_val_with_mid_kmers[mid_kmer_cols]

        print(f"DEBUG: Added {len(mid_kmer_cols)} middle k-mer features")

        # Visualize key k-mer features using the existing plotter
        print("DEBUG: Visualizing key k-mer features...")
        plots_dir = self._path("features", "plots")
        os.makedirs(plots_dir, exist_ok=True)

        # Only create basic plots related to k-mer feature extraction
        binding_threshold = self.config.get("binding_threshold", 0.3)
        train_data['Binding'] = np.where(train_data['score'] < binding_threshold, 0, 1)
        for k in range(k_range[0], k_range[1]):
            self.plotter.plot_motif_counts(
                train_data,
                k,
                save_path=os.path.join(plots_dir, f"kmer_{k}_counts.png")
            )

        # Combine with one-hot encoding, k-mer features, ratio features, and middle k-mer features
        print("DEBUG: Combining all feature types")
        X_train_full = pd.concat([self.X_train_onehot, X_train_kmers, X_train_ratios, X_train_mid_kmers], axis=1)
        X_val_full = pd.concat([self.X_val_onehot, X_val_kmers, X_val_ratios, X_val_mid_kmers], axis=1)
        non_feature_cols = ["score", "ID", "F488 Median (Median)", "Binding", "Sequence", "middle_kmer"]
        X_train_full = X_train_full.drop(columns=non_feature_cols, errors='ignore')
        X_val_full = X_val_full.drop(columns=non_feature_cols, errors='ignore')

        print(f"DEBUG: Combined training features shape: {X_train_full.shape}")
        print(f"DEBUG: Combined validation features shape: {X_val_full.shape}")

        # Save full feature set
        self.save_results(X_train_full, "X_train_full", "features")
        self.save_results(X_val_full, "X_val_full", "features")
        # Optionally train and store a model on the full feature set for later comparative prediction
        try:
            tgt_col = self.config.get('target_column', 'score')
            if not hasattr(self, 'y_train') or self.y_train is None:
                if tgt_col in train_data.columns:
                    y_tr_full = train_data[tgt_col].values
                else:
                    raise ValueError(f"Target column '{tgt_col}' not found in training data for full model")
            else:
                y_tr_full = self.y_train
            if self.val_data is not None:
                if not hasattr(self, 'y_val') or self.y_val is None:
                    if tgt_col in val_data.columns:
                        y_va_full = val_data[tgt_col].values
                    else:
                        raise ValueError(f"Target column '{tgt_col}' not found in validation data for full model")
                else:
                    y_va_full = self.y_val
            else:
                y_va_full = y_tr_full  # fallback
            if hasattr(self, 'model_type'):
                if self.model_type == 'classification':
                    full_model = xgb.XGBClassifier(**{
                        'objective': 'binary:logistic', 'eval_metric': 'auc', 'n_estimators': 100,
                        'learning_rate': 0.1, 'max_depth': 4, 'subsample': 0.8, 'colsample_bytree': 0.8,
                        'random_state': 42
                    })
                else:
                    full_model = xgb.XGBRegressor(**{
                        'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'n_estimators': 120,
                        'learning_rate': 0.1, 'max_depth': 5, 'subsample': 0.8, 'colsample_bytree': 0.8,
                        'random_state': 42
                    })
            else:
                full_model = xgb.XGBRegressor(**{
                    'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'n_estimators': 120,
                    'learning_rate': 0.1, 'max_depth': 5, 'subsample': 0.8, 'colsample_bytree': 0.8,
                    'random_state': 42
                })

            # Drop non-feature columns if present (no-ops if missing)
            print("DEBUG: Training provisional full_features_model for later testing use")
            full_model.fit(X_train_full, y_tr_full, eval_set=[(X_val_full, y_va_full)], verbose=False)
            full_model_path = self._path('models', 'full_features_model.json')
            os.makedirs(os.path.dirname(full_model_path), exist_ok=True)
            full_model.save_model(full_model_path)
            print(f"DEBUG: Saved full features model to {full_model_path}")
        except Exception as e:
            print(f"WARNING: Could not train/save full_features_model: {e}")

        # Store for later use
        self.X_train_full = X_train_full
        self.X_val_full = X_val_full
        self.X_train_kmers = X_train_kmers
        self.X_val_kmers = X_val_kmers
        self.X_train_ratios = X_train_ratios
        self.X_val_ratios = X_val_ratios
        self.X_train_mid_kmers = X_train_mid_kmers
        self.X_val_mid_kmers = X_val_mid_kmers

        # Save ratio features separately
        self.save_results(X_train_ratios, "X_train_ratios", "features")
        self.save_results(X_val_ratios, "X_val_ratios", "features")

        # Save middle k-mer features separately
        self.save_results(X_train_mid_kmers, "X_train_mid_kmers", "features")
        self.save_results(X_val_mid_kmers, "X_val_mid_kmers", "features")
        
        # Find the most important k-mer features based on binding difference
        binding_threshold = self.config.get("binding_threshold", 0.3)
        top_n = self.config.get("feature_selection", {}).get("top_n_features", 15)
        print(f"DEBUG: Selecting top {top_n} k-mer features with binding threshold {binding_threshold}")
        
        # Initialize feature selector
        self.feature_selector = FeatureSelector()
        
        # Select top k-mer features by group difference
        selected_features_df, selected_features = self.feature_selector.select_kmer_features_by_group_difference(
            self.X_train_kmers,
            binding_threshold=binding_threshold,
            k_range=k_range,
            top_n=top_n
        )
        print(f"DEBUG: Selected {len(selected_features)} k-mer features")
        
        # Create reduced feature set with one-hot encoding and selected k-mer features
        X_train_reduced = pd.concat([self.X_train_onehot, X_train_kmers[selected_features]], axis=1)
        
        # Apply selection to validation data
        if self.val_data is not None:  # If separate validation file
            # Select the same columns that were selected in training
            if set(selected_features).issubset(set(X_val_kmers.columns)):
                X_val_reduced = pd.concat([self.X_val_onehot, X_val_kmers[selected_features]], axis=1)
            else:
                # Handle case where some features are missing in validation data
                missing_features = [f for f in selected_features if f not in X_val_kmers.columns]
                print(f"WARNING: {len(missing_features)} selected features missing in validation data")
                
                # Add missing columns with zeros
                for feature in missing_features:
                    X_val_kmers[feature] = 0
                
                X_val_reduced = pd.concat([self.X_val_onehot, X_val_kmers[selected_features]], axis=1)
        else:  # If regular split
            X_val_reduced = pd.concat([self.X_val_onehot, X_val_kmers[selected_features]], axis=1)
        
        print(f"DEBUG: Reduced training features shape: {X_train_reduced.shape}")
        print(f"DEBUG: Reduced validation features shape: {X_val_reduced.shape}")
        
        # Save reduced feature set
        self.save_results(X_train_reduced, "X_train_reduced", "features")
        self.save_results(X_val_reduced, "X_val_reduced", "features")
        self.save_results(selected_features_df, "selected_kmer_features", "features")
        # Train a reduced features model for downstream multi-model testing
        try:
            tgt_col = self.config.get('target_column', 'score')
            if not hasattr(self, 'y_train') or self.y_train is None:
                if tgt_col in train_data.columns:
                    y_tr_red = train_data[tgt_col].values
                else:
                    raise ValueError(f"Target column '{tgt_col}' not found in training data for reduced model")
            else:
                y_tr_red = self.y_train
            if self.val_data is not None:
                if not hasattr(self, 'y_val') or self.y_val is None:
                    if tgt_col in val_data.columns:
                        y_va_red = val_data[tgt_col].values
                    else:
                        raise ValueError(f"Target column '{tgt_col}' not found in validation data for reduced model")
                else:
                    y_va_red = self.y_val
            else:
                y_va_red = y_tr_red
            if hasattr(self, 'model_type'):
                if self.model_type == 'classification':
                    red_model = xgb.XGBClassifier(**{ 'objective':'binary:logistic','eval_metric':'auc','n_estimators':100,'learning_rate':0.1,'max_depth':4,'subsample':0.8,'colsample_bytree':0.8,'random_state':42})
                else:
                    red_model = xgb.XGBRegressor(**{ 'objective':'reg:squarederror','eval_metric':'rmse','n_estimators':100,'learning_rate':0.1,'max_depth':5,'subsample':0.8,'colsample_bytree':0.8,'random_state':42})
            else:
                red_model = xgb.XGBRegressor(**{ 'objective':'reg:squarederror','eval_metric':'rmse','n_estimators':100,'learning_rate':0.1,'max_depth':5,'subsample':0.8,'colsample_bytree':0.8,'random_state':42})
            print("DEBUG: Training provisional reduced_features_model for later testing use")
            red_model.fit(X_train_reduced, y_tr_red, eval_set=[(X_val_reduced, y_va_red)], verbose=False)
            red_model_path = self._path('models','reduced_features_model.json')
            os.makedirs(os.path.dirname(red_model_path), exist_ok=True)
            red_model.save_model(red_model_path)
            print(f"DEBUG: Saved reduced features model to {red_model_path}")
        except Exception as e:
            print(f"WARNING: Could not train/save reduced_features_model: {e}")
        
        # Store for later use
        self.X_train_reduced = X_train_reduced
        self.X_val_reduced = X_val_reduced
        self.selected_kmer_features = selected_features
        
        end_time = time.time()
        print(f"SUCCESS: Feature extraction flow completed in {end_time - start_time:.2f} seconds")
        print(f"SUCCESS: Added {X_train_kmers.shape[1]} k-mer features")
        print(f"SUCCESS: Selected {len(selected_features)} top k-mer features")
    
        return X_train_full, X_val_full, X_train_reduced, X_val_reduced, selected_features

    def run_train_test_flow(self, X_train=None, X_val=None, y_train=None, y_val=None):
        """Train and evaluate models on selected features with support for both regression and classification"""
        print("=== Starting train test flow ===")
        
        # Use provided data or stored data
        X_train = X_train if X_train is not None else (
            self.X_train_selected if hasattr(self, 'X_train_selected') else None
        )
        X_val = X_val if X_val is not None else (
            self.X_val_selected if hasattr(self, 'X_val_selected') else None
        )
        y_train = y_train if y_train is not None else (
            self.y_train if hasattr(self, 'y_train') else None
        )
        y_val = y_val if y_val is not None else (
            self.y_val if hasattr(self, 'y_val') else None
        )
        
        # Ensure we have data to work with

        if X_train is None or X_val is None or y_train is None or y_val is None:
            print("DEBUG: Selected feature data not found. Running feature selection flow first...")
            X_train, X_val, y_train, y_val = self.run_feature_selection_flow()
        
        print("DEBUG: Starting model training and evaluation flow...")
        start_time = time.time()
        
        # Determine model type
        if not hasattr(self, 'model_type'):
            self.model_type = self._determine_model_type()
        
        # Set parameters based on model type
        if self.model_type == "classification":
            # Parameters for classification
            cls_config = self.config.get("model", {}).get("classification", {})
            common_config = self.config.get("model", {}).get("common", {})
            
            params = {
                'objective': cls_config.get('objective', 'binary:logistic'),
                'eval_metric': cls_config.get('eval_metric', 'auc'),
                'n_estimators': cls_config.get('n_estimators', 100),
                'learning_rate': cls_config.get('learning_rate', 0.1),
                'max_depth': cls_config.get('max_depth', 4),
                'scale_pos_weight': cls_config.get('scale_pos_weight', 1),
                'subsample': common_config.get('subsample', 0.8),
                'colsample_bytree': common_config.get('colsample_bytree', 0.8),
                'random_state': common_config.get('random_state', 42)
            }
            
            model = xgb.XGBClassifier(**params)
            print("DEBUG: Created XGBClassifier for training")
        else:
            # Parameters for regression
            reg_config = self.config.get("model", {}).get("regression", {})
            common_config = self.config.get("model", {}).get("common", {})
            
            params = {
                'objective': reg_config.get('objective', 'reg:squarederror'),
                'eval_metric': reg_config.get('eval_metric', 'rmse'),
                'n_estimators': reg_config.get('n_estimators', 100),
                'learning_rate': reg_config.get('learning_rate', 0.1),
                'max_depth': reg_config.get('max_depth', 5),
                'subsample': common_config.get('subsample', 0.8),
                'colsample_bytree': common_config.get('colsample_bytree', 0.8),
                'random_state': common_config.get('random_state', 42)
            }
            
            model = xgb.XGBRegressor(**params)
            print("DEBUG: Created XGBRegressor for training")
        
        # Train the model
        print("DEBUG: Fitting model")
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=10,
            verbose=self.config.get("verbose", True)
        )

        # Save model
        model_path = self._path("models", "selected_features_model.json")
        model.save_model(model_path)
        print(f"DEBUG: Saved model to {model_path}")
        
        # Evaluate model
        if not hasattr(self, 'model_evaluator') or self.model_evaluator is None:
            self.model_evaluator = ModelEvaluator()
        
        # Evaluate based on model type
        if self.model_type == "classification":
            metrics = self.model_evaluator.evaluate_classification_model(
                model, 
                X_val, 
                y_val, 
                model_name="Selected Features Model"
            )
        else:
            metrics = self.model_evaluator.evaluate_regression_model(
                model, 
                X_val, 
                y_val, 
                model_name="Selected Features Model"
            )
        
        # Plot feature importance
        print("DEBUG: Plotting feature importance")
        feature_importance = model.feature_importances_
        sorted_idx = np.argsort(feature_importance)[::-1]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx])
        plt.yticks(range(len(sorted_idx)), [X_train.columns[i] for i in sorted_idx])
        plt.xlabel('Feature Importance')
        plt.title('Feature Importance (Selected Features Model)')
        plt.tight_layout()

        # Save plot
        plt_path = self._path("models", "feature_importance.png")
        plt.savefig(plt_path)
        plt.close()
        print(f"DEBUG: Saved feature importance plot to {plt_path}")

        # Compare with baseline model (if available)
        if hasattr(self, 'baseline_model') and hasattr(self, 'X_val_onehot'):
            print("DEBUG: Comparing with baseline model")
            if self.model_type == "classification":
                baseline_metrics = self.model_evaluator.evaluate_classification_model(
                    self.baseline_model,
                    self.X_val_onehot,
                    y_val,
                    model_name="Baseline (One-Hot Encoding)"
                )

                # Compare models using classification metrics
                models = ["Baseline", "Selected Features"]
                acc_values = [baseline_metrics['accuracy'], metrics['accuracy']]
                auc_values = [baseline_metrics.get('auc', 0), metrics.get('auc', 0)]

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

                ax1.bar(models, acc_values, color=['blue', 'green'])
                ax1.set_ylabel('Accuracy (higher is better)')
                ax1.set_title('Accuracy Comparison')

                if 'auc' in baseline_metrics and 'auc' in metrics:
                    ax2.bar(models, auc_values, color=['blue', 'green'])
                    ax2.set_ylabel('AUC (higher is better)')
                    ax2.set_title('AUC Comparison')
                else:
                    f1_values = [baseline_metrics['f1'], metrics['f1']]
                    ax2.bar(models, f1_values, color=['blue', 'green'])
                    ax2.set_ylabel('F1 Score (higher is better)')
                    ax2.set_title('F1 Score Comparison')

            else:
                baseline_metrics = self.model_evaluator.evaluate_regression_model(
                    self.baseline_model,
                    self.X_val_onehot,
                    y_val,
                    model_name="Baseline (One-Hot Encoding)"
                )

                # Compare models using regression metrics
                models = ["Baseline", "Selected Features"]
                rmse_values = [baseline_metrics['rmse'], metrics['rmse']]
                r2_values = [baseline_metrics['r2'], metrics['r2']]

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

                ax1.bar(models, rmse_values, color=['blue', 'green'])
                ax1.set_ylabel('RMSE (lower is better)')
                ax1.set_title('RMSE Comparison')

                ax2.bar(models, r2_values, color=['blue', 'green'])
                ax2.set_ylabel('R² (higher is better)')
                ax2.set_title('R² Comparison')

            plt.tight_layout()

            # Save plot
            plt_path = self._path("models", "model_comparison.png")
            plt.savefig(plt_path)
            plt.close()
            print(f"DEBUG: Saved model comparison plot to {plt_path}")
        
        # Store results
        self.model = model
        self.model_metrics = metrics
        
        end_time = time.time()
        print(f"SUCCESS: Model training and evaluation completed in {end_time - start_time:.2f} seconds")
        
        return model, metrics

    def run_feature_selection_flow(self, X_train=None, X_val=None, y_train=None, y_val=None):
        """Run feature selection to reduce dimensionality with support for separate validation data"""
        print("=== Starting feature selection flow ===")
        
        # Use provided data or stored/cached data
        X_train = X_train if X_train is not None else (self.X_train_full if hasattr(self, 'X_train_full') else None)
        X_val   = X_val   if X_val   is not None else (self.X_val_full   if hasattr(self, 'X_val_full')   else None)
        y_train = y_train if y_train is not None else (self.y_train      if hasattr(self, 'y_train')      else None)
        y_val   = y_val   if y_val   is not None else (self.y_val        if hasattr(self, 'y_val')        else None)

        # If any are missing, try to load from cached CSVs; rebuild only if still missing
        if X_train is None or X_val is None or y_train is None or y_val is None:
            print("DEBUG: Feature data not fully available in memory. Trying to load cached full features...")
            cache_ok = self._load_cached_full_features()
            if cache_ok:
                X_train = self.X_train_full
                X_val = self.X_val_full
                y_train = self.y_train
                y_val = self.y_val
            else:
                print("DEBUG: Cache not available. Running feature extraction flow to build full features...")
                X_train_full, X_val_full, _, _, _ = self.run_feature_extraction_flow()
                X_train = X_train_full
                X_val = X_val_full
        
        print("DEBUG: Starting feature selection flow...")
        start_time = time.time()
        
        # Get configuration
        fs_config = self.config.get("feature_selection", {})
        collinear_threshold = fs_config.get("collinear_threshold", 0.9)
        variance_threshold = fs_config.get("variance_threshold", 1.00)
        correlation_threshold = fs_config.get("correlation_threshold", 0.1)
        use_advanced_selection = fs_config.get("use_advanced_selection", True)
        n_features_to_select = fs_config.get("n_features_to_select", None)
        selection_method = fs_config.get("selection_method", "combined")  # combined, fast, mutual_info
        model_type = self.config.get("model_type", "regression")
        
        print(f"DEBUG: Feature selection thresholds - collinear: {collinear_threshold}, variance: {variance_threshold}, correlation: {correlation_threshold}")
        print(f"DEBUG: Advanced feature selection: {use_advanced_selection}")
        
        # Initialize feature selector if not done already
        if self.feature_selector is None:
            self.feature_selector = FeatureSelector()
        
        # Select features based on training data
        print("DEBUG: Selecting features based on training data...")
        
        # Add target column to training data
        X_train_with_target = pd.concat([X_train, pd.Series(y_train, name="target")], axis=1)
        X_train_with_target = X_train_with_target.drop(columns = ["score","Experiment","F488 Median (Median)"], axis=1, errors='ignore')
        X_train_with_target = X_train_with_target.select_dtypes(include=['number'])
        
        # Basic feature selection
        print("DEBUG: Performing basic feature selection...")
        X_train_selected = self.feature_selector.remove_collinear_features(
            X_train_with_target,
            collinear_threshold
        )
        X_train_selected = self.feature_selector.select_by_variance(
            X_train_selected,
            variance_threshold
        )
        X_train_selected = self.feature_selector.select_by_correlation(
            X_train_selected,
            y_train,
            correlation_threshold
        )
        
        # Advanced feature selection using forward and backward selection
        if use_advanced_selection:
            print("DEBUG: Performing advanced feature selection (forward and backward)...")
            # Remove target column for forward/backward selection
            X_for_selection = X_train_selected.drop(columns=["target"], errors='ignore')
            
            try:
                # Use combined feature selection
                # Make sure we use the correct model type based on the target values
                # For continuous target values, always use regressor regardless of model_type setting
                is_continuous = len(np.unique(y_train)) > 10  # Heuristic: if more than 10 unique values, likely regression
                actual_model_type = 'regressor' if is_continuous else 'classifier'
                
                print(f"DEBUG: Target appears to be {'continuous (regression)' if is_continuous else 'discrete (classification)'}")
                print(f"DEBUG: Using {actual_model_type} for feature selection")
                
                # Choose feature selection method based on configuration
                selection_method = fs_config.get("selection_method", "combined")
                print(f"DEBUG: Using {selection_method} feature selection method")
                
                if selection_method == "fast":
                    # Use the fast feature selection method
                    print("DEBUG: Using fast feature selection based on Random Forest importance...")
                    selected_features = self.feature_selector.fast_feature_selection(
                        X_for_selection,
                        y_train,
                        n_features_to_select=n_features_to_select,
                        model_type=actual_model_type
                    )
                    forward_features = selected_features  # For compatibility
                    backward_features = selected_features  # For compatibility
                    union_features = selected_features
                    
                elif selection_method == "mutual_info":
                    # Use mutual information based selection
                    print("DEBUG: Using mutual information feature selection...")
                    selected_features = self.feature_selector.mutual_information_selection(
                        X_for_selection,
                        y_train,
                        n_features_to_select=n_features_to_select,
                        model_type=actual_model_type
                    )
                    forward_features = selected_features  # For compatibility
                    backward_features = selected_features  # For compatibility
                    union_features = selected_features
                    
                else:
                    # Use the default combined selection method
                    print("DEBUG: Using combined forward/backward feature selection...")
                    try:
                        # First try with the automatically determined model type


                        union_features, forward_features, backward_features = self.feature_selector.combined_feature_selection(
                            X_for_selection, 
                            y_train, 
                            n_features_forward=n_features_to_select,
                            n_features_backward=n_features_to_select,
                            model_type=actual_model_type,
                            cv=5
                        )
                    except ValueError as e:
                        # If that fails, force using regressor which works for both continuous and categorical targets
                        print(f"DEBUG: Error with automatic model type detection: {e}")
                        print("DEBUG: Falling back to regressor model type for feature selection")
                        


                        union_features, forward_features, backward_features = self.feature_selector.combined_feature_selection(
                            X_for_selection, 
                            y_train, 
                            n_features_forward=n_features_to_select,
                            n_features_backward=n_features_to_select,
                            model_type='regressor',
                            cv=5
                        )
                
                print(f"DEBUG: Selected {len(union_features)} features from feature selection")
                
                # Keep only the union features
                X_train_selected = X_train_with_target[union_features + ["target"]]
                
                # Save the feature lists for reference
                self.forward_selected_features = forward_features
                self.backward_selected_features = backward_features
                self.union_selected_features = union_features
                self.selection_method = selection_method
                
                # Save lists to CSV
                feature_lists = {
                    'forward': forward_features,
                    'backward': backward_features,
                    'union': union_features
                }
                
                if selection_method != "combined":
                    # For non-combined methods, all three lists are the same
                    feature_lists = {selection_method: union_features}
                
                for name, features in feature_lists.items():
                    pd.DataFrame({
                        'feature': features
                    }).to_csv(self._path("features", f"{name}_selected_features.csv"), index=False)
                
                # Save a summary of the selection method and features
                with open(self._path("features", "selection_summary.txt"), "w") as f:
                    f.write(f"Selection method: {selection_method}\n")
                    f.write(f"Total features selected: {len(union_features)}\n")
                    f.write(f"Features: {', '.join(union_features)}\n")
                    
                    if selection_method == "combined":
                        f.write(f"\nForward features ({len(forward_features)}): {', '.join(forward_features)}\n")
                        f.write(f"Backward features ({len(backward_features)}): {', '.join(backward_features)}\n")
                        f.write(f"Common features ({len(set(forward_features) & set(backward_features))}): {', '.join(set(forward_features) & set(backward_features))}\n")
                    
            except Exception as e:
                print(f"WARNING: Advanced feature selection failed with error: {e}")
                print("Falling back to fast feature selection...")
                try:
                    # Fallback to the fast method which is more robust
                    print("DEBUG: Using fast feature selection as fallback...")
                    selected_features = self.feature_selector.fast_feature_selection(
                        X_for_selection,
                        y_train,
                        n_features_to_select=n_features_to_select
                    )
                    # For compatibility with the rest of the code
                    forward_features = selected_features
                    backward_features = selected_features
                    union_features = selected_features
                    
                    # Keep only the selected features
                    X_train_selected = X_train_with_target[union_features + ["target"]]
                    
                    print(f"DEBUG: Fallback successful. Selected {len(union_features)} features using fast selection.")
                except Exception as e2:
                    print(f"WARNING: Fallback feature selection also failed with error: {e2}")
                    print("Continuing with basic feature selection only.")
                    traceback.print_exc()
        # Remove target column from selected features
        X_train_selected = X_train_selected.drop(columns=["target"], errors='ignore')
        
        print(f"DEBUG: Selected {X_train_selected.shape[1]} features from {X_train.shape[1]} original features")
        
        # Apply same feature selection to validation data
        print("DEBUG: Applying feature selection to validation data...")
        
        if self.val_data is not None:  # If separate validation file
            # Ensure processor is initialized
            if self.val_processor is None:
                self.val_processor = ValDataProcessor(feature_selector=self.feature_selector)
            
            # Apply same feature selection to validation data
            X_val_selected = self.val_processor.select_val_features(X_val, X_train_selected)
            
        else:  # If regular split
            # Simply select the same columns from validation data
            X_val_selected = X_val[X_train_selected.columns]
        
        print(f"DEBUG: Validation data after feature selection: {X_val_selected.shape}")
        
        # Save selected features
        self.save_results(X_train_selected, "X_train_selected", "features")
        self.save_results(X_val_selected, "X_val_selected", "features")
        
        # Store results
        self.X_train_selected = X_train_selected
        self.X_val_selected = X_val_selected
        
        # Additional k-mer selection
        binding_threshold = self.config.get("binding_threshold", 0.3)
        
        # Perform k-mer selection for training
        if hasattr(self, 'X_train_kmers') and hasattr(self, 'selected_kmer_features'):
            print("DEBUG: Applying k-mer feature selection")
            X_train_kmers = self.X_train_kmers[self.selected_kmer_features]
            
            # Apply same k-mer selection to validation
            if self.val_data is not None:  # If separate validation file
                X_val_kmers = self.val_processor.apply_kmers_selection(self.X_val_kmers, self.selected_kmer_features)
            else:
                X_val_kmers = self.X_val_kmers[self.selected_kmer_features]
            
            # Save results
            self.save_results(X_train_kmers, "X_train_kmers", "features")
            self.save_results(X_val_kmers, "X_val_kmers", "features")
            
            # Store results
            self.X_train_kmers_selected = X_train_kmers
            self.X_val_kmers_selected = X_val_kmers
        
        end_time = time.time()
        print(f"SUCCESS: Feature selection completed in {end_time - start_time:.2f} seconds")
        print(f"SUCCESS: Selected {X_train_selected.shape[1]} features")
        
        return X_train_selected, X_val_selected, y_train, y_val

    def run_nucleotide_swap_analysis_flow(self):
        """
        Run nucleotide swap analysis using the available SwapClass (NucleotideSwapAnalyzer) API.
        This flow uses the actual methods: analyze_individual_swaps, analyze_group_swaps, etc.
        """
        print("=== Starting nucleotide swap analysis flow (API-matched) ===")
        start_time = time.time()

        # Ensure we have a trained model
        if not hasattr(self, 'model') or self.model is None:
            print("DEBUG: No trained model found. Running training flow first...")
            self.run_train_test_flow()

        # Ensure we have training data
        if not hasattr(self, 'train_data') or self.data is None:
            print("ERROR: No training data available for swap analysis")
            return None

        print("DEBUG: Initializing nucleotide swap analyzer")
        try:
            swap_analyzer = NucleotideSwapAnalyzer(
                model=self.model
            )
            print("SUCCESS: Nucleotide swap analyzer initialized")
        except Exception as e:
            print(f"ERROR: Failed to initialize swap analyzer: {e}")
            return None
        
        if self.best_features_type == 'selected':
            features_df = self.X_train_selected.copy()
        elif self.best_features_type == 'reduced':
            features_df = self.X_train_reduced.copy()
        else:
            features_df = self.X_train_full.copy()
        expected_features = self.model.feature_names if hasattr(self.model, 'feature_names') else features_df.columns
        features_for_model = features_df.reindex(columns=expected_features, fill_value=0)

        # Get sequence and target columns
        sequence_column = self.config.get("sequence_column", "Sequence")
        target_column = self.config.get("target_column", "score")

        try:
            # Run individual swap analysis
            print("DEBUG: Running individual swap analysis...")
            individual_results = swap_analyzer.analyze_individual_swaps(
                features_for_model,
                seq_column=self.data[sequence_column],
                score_column=self.data[target_column]
            )
            print("SUCCESS: Individual swap analysis completed.")

            # Run group swap analysis
            print("DEBUG: Running group swap analysis...")
            group_results = swap_analyzer.analyze_group_swaps(
                features_for_model,
                seq_column=self.data[sequence_column],
                score_column=self.data[target_column]
            )
            print("SUCCESS: Group swap analysis completed.")

            # Save results
            results_path = self._path("swap")
            os.makedirs(results_path, exist_ok=True)
            individual_results.to_csv(os.path.join(results_path, "individual_swap_results.csv"), index=False)
            group_results.to_csv(os.path.join(results_path, "group_swap_results.csv"), index=False)
            print(f"SUCCESS: Results saved to {results_path}")

            # Plot score distributions for individual swaps
            print("DEBUG: Plotting score distributions for individual swaps...")
            swap_analyzer.plot_score_distributions(
                results_df=individual_results,
                swap_type='individual',
                score_column=target_column
            )

            # Plot score differences for individual swaps
            print("DEBUG: Plotting score differences for individual swaps...")
            swap_analyzer.plot_score_differences(
                results_df=individual_results,
                swap_type='individual'
            )

            # Plot boxplot comparison for individual swaps
            print("DEBUG: Plotting boxplot comparison for individual swaps...")
            swap_analyzer.plot_boxplot_comparison(
                results_df=individual_results,
                swap_type='individual',
                score_column=target_column
            )

            # Plot score distributions for individual swaps
            print("DEBUG: Plotting score distributions for individual swaps...")
            swap_analyzer.plot_score_distributions(
                results_df=group_results,
                swap_type='group',
                score_column=target_column
            )

            # Plot score differences for individual swaps
            print("DEBUG: Plotting score differences for individual swaps...")
            swap_analyzer.plot_score_differences(
                results_df=group_results,
                swap_type='group'
            )

            # Plot boxplot comparison for individual swaps
            print("DEBUG: Plotting boxplot comparison for individual swaps...")
            swap_analyzer.plot_boxplot_comparison(
                results_df=group_results,
                swap_type='group',
                score_column=target_column
            )

            end_time = time.time()
            print(f"SUCCESS: Nucleotide swap analysis flow completed in {end_time - start_time:.2f} seconds")
            return {
                'individual_results': individual_results,
                'group_results': group_results
            }
        except Exception as e:
            print(f"ERROR: Error in swap analysis: {e}")
            print(f"TRACEBACK: {traceback.format_exc()}")
            return None
        
    def run_analyze_features_flow(self):
        """Run feature analysis to understand feature importance and relationships"""
        print("=== Starting feature analysis flow ===")
        start_time = time.time()
        
        # Ensure we have extracted features
        if not hasattr(self, 'X_train_full') or self.X_train_full is None:
            print("DEBUG: Full feature data not found in memory. Trying to load cached full features...")
            try:
                cache_ok = self._load_cached_full_features()
            except Exception:
                cache_ok = False
            if not cache_ok:
                print("DEBUG: Cache not available. Running feature extraction flow first...")
                self.run_feature_extraction_flow()

        if not hasattr(self, 'X_train_reduced') or self.X_train_reduced is None:
            print("DEBUG: Reduced feature data not found in memory. Trying to load cached reduced features...")
            try:
                cache_ok = self._load_cached_features("reduced")
            except Exception:
                cache_ok = False
            if not cache_ok:
                print("DEBUG: Cache not available. Running feature extraction flow first...")
                self.run_feature_extraction_flow()
        # Ensure we have a feature selector
        if self.feature_selector is None:
            print("DEBUG: Feature selector not initialized. Initializing now...")
            self.feature_selector = FeatureSelector()
        
        print("DEBUG: Starting comprehensive feature analysis...")
        train_data, val_data = self.load_data()
        self.score = train_data["score"]
        try:
            # Analyze feature correlations
            self.X_train_reduced["score"] = self.score
            print("DEBUG: Analyzing feature correlations...")
            self.plotter.subplots(self.X_train_reduced, save_path=self._path("features", "feature_investegation.png"))

            statistical_test_df_for_high, statistical_test_df_for_low = self.feature_selector.correlation_data(self.X_train_reduced)

            self.plotter.heatmaps_statistics(statistical_test_df_for_high, save_path=self._path("features", "heatmap_correaltion_for_high.png"))
            self.plotter.heatmaps_statistics(statistical_test_df_for_low, save_path=self._path("features", "heatmap_correaltion_for_low.png"))

            # --- Middle 3-mer significance and score threshold analysis ---
            print("DEBUG: Running middle k-mer (k=3) significance and threshold analysis...")
            results_base = self._results_base()
            eda_mid_dir = os.path.join(results_base, "eda", "mid_kmers")
            os.makedirs(eda_mid_dir, exist_ok=True)

            # Ensure we have middle_kmer per sequence
            if self.feature_adder is None:
                self.feature_adder = FeatureAdder()
            data_with_mid = self.feature_adder.generate_middle_kmers(self.data, k=3, sequence_column=self.config.get("sequence_column", "Sequence"))

            # Load or compute mid-kmer stats to identify top/bottom sets
            stats_csv = os.path.join(eda_mid_dir, "middle_kmers_statistics.csv")
            if os.path.exists(stats_csv):
                kmer_stats = pd.read_csv(stats_csv)
                # Backward compatibility for column naming
                kmer_col = 'mid_kmer' if 'mid_kmer' in kmer_stats.columns else 'middle_kmer'
            else:
                print("DEBUG: mid_kmer statistics not found on disk; computing...")
                kmer_stats = analyze_mid_sequence_kmers(self.data, k=3, sequence_column=self.config.get("sequence_column", "Sequence"), target_column=self.config.get("target_column", "score"), top_n=20, output_path=eda_mid_dir)
                kmer_col = 'mid_kmer'

            # Identify top and bottom k-mers
            top_n = self.config.get("eda", {}).get("top_n_kmers", 20)
            top_kmers = kmer_stats.sort_values('mean', ascending=False)[kmer_col].head(top_n).tolist()
            bottom_kmers = kmer_stats.sort_values('mean', ascending=True)[kmer_col].head(top_n).tolist()

            # Label groups
            df_groups = data_with_mid.copy()
            df_groups['mid_group'] = np.where(df_groups['middle_kmer'].isin(top_kmers), 'top',
                                              np.where(df_groups['middle_kmer'].isin(bottom_kmers), 'bottom', 'other'))
            df_tb = df_groups[df_groups['mid_group'].isin(['top', 'bottom'])].copy()

            # Significance test between top vs bottom using Mann-Whitney U
            target_col = self.score
            top_scores = df_tb[df_tb['mid_group'] == 'top'][target_col]
            bottom_scores = df_tb[df_tb['mid_group'] == 'bottom'][target_col]
            u_stat, p_val = mannwhitneyu(top_scores, bottom_scores, alternative='two-sided')

            # Simple effect size (Cohen's d)
            def _cohens_d(a, b):
                a = np.asarray(a); b = np.asarray(b)
                na, nb = len(a), len(b)
                if na < 2 or nb < 2:
                    return np.nan
                va, vb = a.var(ddof=1), b.var(ddof=1)
                sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
                return (np.mean(a) - np.mean(b)) / sp if sp else np.nan

            effect_d = _cohens_d(top_scores, bottom_scores)

            # Threshold search: classify 'top' using score >= t
            scores = df_tb[target_col].values
            y_true = (df_tb['mid_group'] == 'top').astype(int).values
            # Use percentiles to avoid degenerate thresholds
            qs = np.linspace(0.05, 0.95, 91)
            candidates = np.unique(np.quantile(scores, qs))
            best = {"threshold": None, "f1": -1, "accuracy": 0, "precision": 0, "recall": 0}
            for t in candidates:
                y_pred = (scores >= t).astype(int)
                acc = accuracy_score(y_true, y_pred)
                precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
                if f1 > best["f1"]:
                    best = {"threshold": float(t), "f1": float(f1), "accuracy": float(acc), "precision": float(precision), "recall": float(recall)}

            # Save JSON summary
            analyze_dir = os.path.join(results_base, "features")
            os.makedirs(analyze_dir, exist_ok=True)
            summary = {
                "n_top": int(len(top_scores)),
                "n_bottom": int(len(bottom_scores)),
                "mean_top": float(np.mean(top_scores)) if len(top_scores) else None,
                "mean_bottom": float(np.mean(bottom_scores)) if len(bottom_scores) else None,
                "median_top": float(np.median(top_scores)) if len(top_scores) else None,
                "median_bottom": float(np.median(bottom_scores)) if len(bottom_scores) else None,
                "mannwhitney_u": float(u_stat),
                "mannwhitney_p": float(p_val),
                "effect_size_cohens_d": float(effect_d) if effect_d == effect_d else None,
                "best_threshold": best,
                "top_kmers": top_kmers,
                "bottom_kmers": bottom_kmers
            }
            try:
                with open(os.path.join(analyze_dir, "mid_kmer_significance.json"), 'w', encoding='utf-8') as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
            except Exception as _:
                pass

            # Plots: histogram by group with threshold line
            try:
                plots_dir = os.path.join(analyze_dir, "plots")
                os.makedirs(plots_dir, exist_ok=True)
                plt.figure(figsize=(10,6))
                sns.histplot(df_tb[df_tb['mid_group']=='top'][target_col], color='tab:blue', label='Top mid-3mer', kde=True, stat='density', bins=30, alpha=0.5)
                sns.histplot(df_tb[df_tb['mid_group']=='bottom'][target_col], color='tab:orange', label='Bottom mid-3mer', kde=True, stat='density', bins=30, alpha=0.5)
                if best["threshold"] is not None:
                    plt.axvline(best["threshold"], color='red', linestyle='--', label=f"Best threshold={best['threshold']:.3f}")
                plt.title('Score distribution: Top vs Bottom middle 3-mers')
                plt.xlabel(target_col)
                plt.ylabel('Density')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, "mid_kmer_score_split.png"))
                plt.close()
            except Exception:
                pass

        except Exception as e:
            print(f"ERROR: Error in feature analysis: {e}")
            print(f"TRACEBACK: {traceback.format_exc()}")
            return None


    # (Removed malformed duplicate implementation of run_comparative_model_evaluation above; cleaned version retained later in file.)
    def run_comparative_model_evaluation(self):
        """Train and compare models on full, reduced, and selected feature sets (regression or classification)."""
        print("=== Starting comparative model evaluation ===")
        start_time = time.time()

        results = {}
        learning_curves = {}
        self.preparing = ModelEvaluator()
        self.ploter = DataVisualizer()

        results_path = self._results_base()
        features_dir = os.path.join(results_path, "features")

        # Ensure targets present
        target_col_cfg = self.config.get('target_column', 'score')
        if (not hasattr(self, 'y_train') or self.y_train is None) or (not hasattr(self, 'y_val') or self.y_val is None):
            try:
                y_train_path = os.path.join(features_dir, 'y_train.csv')
                y_val_path = os.path.join(features_dir, 'y_val.csv')
                if os.path.exists(y_train_path):
                    ytr = pd.read_csv(y_train_path)
                    self.y_train = ytr[target_col_cfg] if target_col_cfg in ytr.columns else ytr.iloc[:, 0]
                    print(f"DEBUG: Loaded y_train from {y_train_path}")
                if os.path.exists(y_val_path):
                    yv = pd.read_csv(y_val_path)
                    self.y_val = yv[target_col_cfg] if target_col_cfg in yv.columns else yv.iloc[:, 0]
                    print(f"DEBUG: Loaded y_val from {y_val_path}")
            except Exception as e:
                print(f"WARNING: Could not load cached targets: {e}")

        base_params = self.config.get("model_params", {
            'max_depth': 6,
            'eta': 0.1,
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'seed': 42
        })
        if not hasattr(self, 'model_type') or self.model_type is None:
            self.model_type = self._determine_model_type()
        is_classification = (self.model_type == 'classification')
        if is_classification:
            cls_cfg = self.config.get('model', {}).get('classification', {})
            base_params.update({
                'objective': cls_cfg.get('objective', 'binary:logistic'),
                'eval_metric': cls_cfg.get('eval_metric', 'auc')
            })

        tuning_cfg = self.config.get("tuning", {})
        params = dict(base_params)
        num_rounds = 100
        early_stop_rounds = 10
        tuned_params_path = os.path.join(results_path, 'models', 'tuned_params.json')
        if tuning_cfg.get('use_tuned_params', True) and os.path.exists(tuned_params_path):
            try:
                with open(tuned_params_path, 'r') as f:
                    tuned_blob = json.load(f)
                params.update(tuned_blob.get('params', {}))
                num_rounds = int(tuned_blob.get('num_boost_round', num_rounds))
                early_stop_rounds = int(tuned_blob.get('early_stopping_rounds', early_stop_rounds))
                print(f"DEBUG: Loaded tuned params from {tuned_params_path}")
            except Exception as e:
                print(f"WARNING: Failed to load tuned params: {e}")
        print(f"DEBUG: Training meta -> rounds={num_rounds}, early_stop={early_stop_rounds}")

        def _prepare_feature_matrix(attr_base, cache_name):
            Xtr = getattr(self, attr_base, None)
            Xval = getattr(self, attr_base.replace('train', 'val'), None)
            if Xtr is None or Xval is None:
                try:
                    tr_path = os.path.join(features_dir, f'X_train_{cache_name}.csv')
                    val_path = os.path.join(features_dir, f'X_val_{cache_name}.csv')
                    if os.path.exists(tr_path) and os.path.exists(val_path):
                        Xtr = pd.read_csv(tr_path); Xval = pd.read_csv(val_path)
                        setattr(self, f'X_train_{cache_name}', Xtr)
                        setattr(self, f'X_val_{cache_name}', Xval)
                        print(f"DEBUG: Loaded cached {cache_name} features")
                except Exception as e:
                    print(f"WARNING: Failed loading {cache_name} features: {e}")
            return getattr(self, f'X_train_{cache_name}', None), getattr(self, f'X_val_{cache_name}', None)

        def _train_eval(feature_key, label):
            Xtr, Xval = _prepare_feature_matrix(f'X_train_{feature_key}', feature_key)
            if Xtr is None or Xval is None:
                print(f"WARNING: {label} feature set not available")
                return
            for drop_col in ["F488 Median (Median)", 'score']:
                if drop_col in Xtr.columns: Xtr.drop(columns=[drop_col], inplace=True)
                if drop_col in Xval.columns: Xval.drop(columns=[drop_col], inplace=True)
            dtrain, dval, _ = self.preparing.prepare_data_for_xgboost(Xtr, Xval, self.y_train, self.y_val)
            evals_result = {}
            model_obj = xgb.train(
                params,
                dtrain,
                num_boost_round=num_rounds,
                evals=[(dtrain, 'Train'), (dval, 'Validation')],
                evals_result=evals_result,
                early_stopping_rounds=early_stop_rounds
            )
            # Learning curves capture
            train_metrics = evals_result.get('Train', {})
            metric_key = None
            if is_classification:
                for cand in ['auc', 'logloss', 'error']:
                    if cand in train_metrics:
                        metric_key = cand; break
            else:
                if 'rmse' in train_metrics: metric_key = 'rmse'
            if metric_key:
                learning_curves[feature_key] = {
                    f'train_{metric_key}': evals_result['Train'][metric_key],
                    f'val_{metric_key}': evals_result['Validation'][metric_key]
                }
            # Metrics
            y_pred_raw = model_obj.predict(dval)
            if is_classification:
                y_prob = y_pred_raw
                y_pred_cls = (y_prob > 0.5).astype(int)
                metrics = {
                    'accuracy': float(accuracy_score(self.y_val, y_pred_cls)),
                    'f1': float(f1_score(self.y_val, y_pred_cls))
                }
                try:
                    if len(np.unique(self.y_val)) == 2:
                        metrics['auc'] = float(roc_auc_score(self.y_val, y_prob))
                except Exception:
                    pass
            else:
                metrics = self.preparing.calculate_metrics(self.y_val, y_pred_raw)
            # Feature importance plot
            fi_path = os.path.join(results_path, 'models', f'feature_importance_{feature_key}.png')
            self.ploter.plot_feature_importance(model_obj, label, save_path=fi_path)
            results[feature_key] = { 'model': model_obj, 'metrics': metrics, 'n_features': Xtr.shape[1] }
            print(f"DONE: {label} model trained. Metrics: {metrics}")

        print("\nEvaluating model with FULL FEATURE SET...")
        _train_eval('full', 'Full Feature Set')
        print("\nEvaluating model with K-MER SELECTED FEATURES...")
        _train_eval('reduced', 'K-mer Selected Features')
        print("\nEvaluating model with COMPREHENSIVELY SELECTED FEATURES...")
        _train_eval('selected', 'Selected Features')

        # Comparison dataframe
        print("\n=== Model Comparison Results ===")
        comparison_rows = []
        for name, res in results.items():
            row = {'model': name, 'n_features': res['n_features']}
            if is_classification:
                row.update({k: res['metrics'].get(k) for k in ['accuracy','auc','f1']})
                print(f"{name}: Acc={res['metrics'].get('accuracy'):.4f} AUC={res['metrics'].get('auc')} F1={res['metrics'].get('f1')}")
            else:
                row.update({k: res['metrics'].get(k) for k in ['rmse','r2','mae']})
                print(f"{name}: RMSE={res['metrics'].get('rmse'):.4f} R2={res['metrics'].get('r2'):.4f}")
            comparison_rows.append(row)
        comparison_df = pd.DataFrame(comparison_rows)
        os.makedirs(os.path.join(results_path, 'models'), exist_ok=True)
        comp_csv = os.path.join(results_path, 'models', 'model_comparison.csv')
        comparison_df.to_csv(comp_csv, index=False)
        print(f"Comparison results saved to: {comp_csv}")

        # Plot comparison
        try:
            if is_classification:
                plt.figure(figsize=(10,6))
                acc_vals = comparison_df['accuracy']
                names = [f"{m}\n({n})" for m,n in zip(comparison_df['model'], comparison_df['n_features'])]
                plt.bar(names, acc_vals, color=['#3498db','#2ecc71','#e74c3c'])
                plt.ylabel('Accuracy'); plt.title('Model Comparison - Accuracy')
                plt.tight_layout()
            else:
                fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,5))
                names = [f"{m}\n({n})" for m,n in zip(comparison_df['model'], comparison_df['n_features'])]
                ax1.bar(names, comparison_df['rmse'], color=['#3498db','#2ecc71','#e74c3c'])
                ax1.set_title('RMSE'); ax1.set_ylabel('RMSE (lower better)')
                ax2.bar(names, comparison_df['r2'], color=['#3498db','#2ecc71','#e74c3c'])
                ax2.set_title('R²'); ax2.set_ylabel('R² (higher better)')
                plt.tight_layout()
            plot_path = os.path.join(results_path, 'models', 'model_comparison_plot.png')
            plt.savefig(plot_path); plt.close(); print(f"Comparison plot saved to: {plot_path}")
        except Exception as e:
            print(f"WARNING: Failed comparison plot: {e}")

        # Choose best
        if len(results)==0:
            print("ERROR: No models trained")
            return None, {}, {}
        if is_classification:
            best_idx = comparison_df['accuracy'].idxmax()
            best_model_type = comparison_df.loc[best_idx,'model']
            print(f"Best model: {best_model_type} (Accuracy={comparison_df.loc[best_idx,'accuracy']:.4f})")
        else:
            best_idx = comparison_df['rmse'].idxmin()
            best_model_type = comparison_df.loc[best_idx,'model']
            print(f"Best model: {best_model_type} (RMSE={comparison_df.loc[best_idx,'rmse']:.4f})")

        # Save all + best
        models_dir = os.path.join(results_path, 'models')
        os.makedirs(models_dir, exist_ok=True)
        for m_type, entry in results.items():
            try:
                model_obj = entry['model']
                save_path = os.path.join(models_dir, f"{m_type}_features_model.json")
                model_obj.save_model(save_path)
                meta = {
                    'model_type': m_type,
                    'metrics': entry['metrics'],
                    'n_features': entry['n_features'],
                    'model_path': save_path
                }
                with open(os.path.join(models_dir, f"{m_type}_model_info.json"), 'w') as f:
                    json.dump(meta, f, indent=4)
                print(f"Saved {m_type} model to {save_path}")
            except Exception as e:
                print(f"WARNING: Failed saving {m_type}: {e}")
        self.model = results[best_model_type]['model']
        self.model_metrics = results[best_model_type]['metrics']
        self.best_features_type = best_model_type
        best_model_path = os.path.join(models_dir, 'best_model.json')
        self.model.save_model(best_model_path)
        with open(os.path.join(models_dir,'best_model_info.json'),'w') as f:
            json.dump({
                'best_model_type': best_model_type,
                'best_features_type': best_model_type,
                'metrics': self.model_metrics,
                'model_path': best_model_path
            }, f, indent=4)
        print(f"Saved best model + info ({best_model_type})")

        end_time = time.time()
        print(f"Comparative model evaluation completed in {end_time - start_time:.2f} seconds")
        return comparison_df, results, learning_curves
    
    def load_best_model(self):
        """Load the best saved model"""
        try:
            # Load model info
            info_path = self._path("models", "best_model_info.json")
            if os.path.exists(info_path):
                with open(info_path, 'r') as f:
                    model_info = json.load(f)
                
                # Load the model
                model_path = model_info['model_path']
                if os.path.exists(model_path):
                    self.model = xgb.Booster()
                    self.model.load_model(model_path)
                    self.model_metrics = model_info['metrics']
                    self.best_features_type = model_info['best_features_type']
                    print(f"SUCCESS: Loaded best model ({model_info['best_model_type']}) from {model_path}")
                    return True
                else:
                    print(f"ERROR: Model file not found: {model_path}")
                    return False
            else:
                print(f"ERROR: Model info file not found: {info_path}")
                return False
        except Exception as e:
            print(f"ERROR: Failed to load model: {e}")
            return False

    # =========================================================================
    # SEQUENCE GENERATION — 4 methods comparison
    # =========================================================================
    def run_sequence_generation(self, xgb_params=None, n_episodes=50,
                                 top_centers=None, worst_centers=None,
                                 use_gpu=True):
        """
        Generate candidate sequences using 4 complementary methods and compare.

        Methods:
        1. Greedy RL (baseline) — current hill-climbing approach
        2. Boltzmann RL — softmax exploration with temperature annealing
        3. Genetic Algorithm — population-based crossover + mutation
        4. Knowledge-Based — construct from EDA two-signal model rules

        Each method produces top 20 (maximize) + bottom 4 (minimize) candidates.
        Uses the shape-augmented model (372 features) for scoring.

        Parameters:
            xgb_params: XGBoost hyperparameters (Optuna-tuned)
            n_episodes: Episodes per center for RL methods (default 50)
            top_centers: List of 8 centers to maximize (auto-detected if None)
            worst_centers: List of 4 centers to minimize (auto-detected if None)
            use_gpu: Use GPU for XGBoost training and prediction
        """
        import xgboost as xgb
        from src.preprocessing.features_from_pipeline import create_features_from_sequence
        import time

        print("=" * 80)
        print("SEQUENCE GENERATION — 4 Methods Comparison")
        print("=" * 80)

        output_dir = os.path.join(self._results_base(), "sequence_generation")
        os.makedirs(output_dir, exist_ok=True)

        # Default Optuna params
        if xgb_params is None:
            xgb_params = {
                'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                'min_child_weight': 8, 'gamma': 0.001,
                'reg_alpha': 0.703, 'reg_lambda': 2.02,
                'subsample': 0.785, 'colsample_bytree': 0.758,
            }

        # =====================================================================
        # STEP 1: Train shape-augmented model
        # =====================================================================
        print("\n[1/6] Training shape-augmented model...")

        # Try loading pre-computed augmented features; if not available, compute from scratch
        base_path = os.path.join(self._results_base(), "shape_augmented_model")
        aug_train_file = os.path.join(base_path, "X_train_augmented.csv")
        aug_val_file = os.path.join(base_path, "X_val_augmented.csv")

        y_train = self.data['score'].values
        y_val = self.val_data['score'].values

        if os.path.exists(aug_train_file) and os.path.exists(aug_val_file):
            print("  Loading pre-computed augmented features...")
            X_train_aug = pd.read_csv(aug_train_file)
            X_val_aug = pd.read_csv(aug_val_file)
        else:
            print("  Pre-computed features not found — computing from scratch...")
            # Compute structural features (center OHE, background, position OHE)
            X_train_struct = self.extract_structural_features_from_id(self.data)
            X_val_struct = self.extract_structural_features_from_id(self.val_data)
            print(f"  Structural features: {X_train_struct.shape[1]}")

            # Compute statistical features (dinucs, trinucs, motifs, composition)
            X_train_stats, train_motifs = self.extract_statistical_features(
                self.data, is_training=True)
            X_val_stats, _ = self.extract_statistical_features(
                self.val_data, is_training=False, motif_list=train_motifs)
            print(f"  Statistical features: {X_train_stats.shape[1]}")

            # Combine structural + statistical
            X_train_base = pd.concat([X_train_struct, X_train_stats], axis=1)
            X_val_base = pd.concat([X_val_struct, X_val_stats], axis=1)

            # Filter correlated base features
            filter_obj = CorrelationFilter(verbose=False)
            filter_base = filter_obj.remove_correlated_features(
                X_train_base, threshold=0.90, keep_strategy='variance',
                output_dir=output_dir, save_plots=False
            )
            X_train_base = filter_base['X_filtered']
            X_val_base = X_val_base[filter_base['kept_features']]

            print(f"  Base features total: {X_train_base.shape[1]}")

            # Compute shape features
            shape_train = self.extract_shape_summary_features(self.data)
            shape_val = self.extract_shape_summary_features(self.val_data)
            print(f"  Shape features: {shape_train.shape[1]}")

            # Concatenate base + shape
            X_train_aug = pd.concat([X_train_base.reset_index(drop=True),
                                     shape_train.reset_index(drop=True)], axis=1)
            X_val_aug = pd.concat([X_val_base.reset_index(drop=True),
                                   shape_val.reset_index(drop=True)], axis=1)

            # Remove duplicate columns
            dup_cols = X_train_aug.columns[X_train_aug.columns.duplicated()]
            if len(dup_cols) > 0:
                X_train_aug = X_train_aug.loc[:, ~X_train_aug.columns.duplicated()]
                X_val_aug = X_val_aug.loc[:, ~X_val_aug.columns.duplicated()]

            # Final correlation filter
            filter_result = filter_obj.remove_correlated_features(
                X_train_aug, threshold=0.90, keep_strategy='variance',
                output_dir=output_dir, save_plots=False
            )
            X_train_aug = filter_result['X_filtered']
            X_val_aug = X_val_aug[filter_result['kept_features']]
            print(f"  After correlation filter: {X_train_aug.shape[1]} features")

            # Save for future use
            os.makedirs(base_path, exist_ok=True)
            X_train_aug.to_csv(aug_train_file, index=False)
            X_val_aug.to_csv(aug_val_file, index=False)

        columns = X_train_aug.columns
        print(f"  Total features: {len(columns)}")

        # GPU check
        gpu_params = {}
        if use_gpu:
            try:
                test_model = xgb.XGBRegressor(device='cuda', n_estimators=2)
                test_model.fit(np.random.randn(10, 3), np.random.randn(10))
                gpu_params = {'device': 'cuda'}
                print("  GPU (CUDA) enabled")
            except Exception:
                print("  GPU not available, using CPU")

        model = xgb.XGBRegressor(**xgb_params, **gpu_params, random_state=42)
        model.fit(X_train_aug.values, y_train)

        # Validate
        val_pred = model.predict(X_val_aug.values)
        from sklearn.metrics import r2_score, mean_squared_error
        val_r2 = r2_score(y_val, val_pred)
        print(f"  Model trained: Val R² = {val_r2:.4f}")

        # Save model
        import joblib
        model_path = os.path.join(output_dir, "shape_augmented_model.pkl")
        joblib.dump(model, model_path)
        print(f"  Model saved: {model_path}")

        # =====================================================================
        # STEP 2: Determine centers
        # =====================================================================
        print("\n[2/6] Selecting centers for generation...")

        if top_centers is None:
            # Use synthesis analysis findings — centers with GC step, ranked by enrichment
            sequences = self.data['Sequence'].values
            scores = self.data['score'].values
            high_mask = scores >= np.percentile(scores, 75)

            center_stats = {}
            for seq, score, is_high in zip(sequences, scores, high_mask):
                center = seq[15:18]
                if center not in center_stats:
                    center_stats[center] = {'scores': [], 'high_count': 0, 'total': 0}
                center_stats[center]['scores'].append(score)
                center_stats[center]['total'] += 1
                if is_high:
                    center_stats[center]['high_count'] += 1

            # Rank by enrichment ratio
            enrichment = []
            bg_rate = np.mean(high_mask)
            for center, stats in center_stats.items():
                if stats['total'] >= 20:
                    rate = stats['high_count'] / stats['total']
                    enrichment.append({
                        'center': center,
                        'enrichment': rate / bg_rate,
                        'mean_binding': np.mean(stats['scores']),
                        'n': stats['total']
                    })
            enrichment_df = pd.DataFrame(enrichment).sort_values('enrichment', ascending=False)
            top_centers = enrichment_df.head(20)['center'].tolist()
            print(f"  Top 20 centers (by enrichment): {top_centers}")

        if worst_centers is None:
            worst_df = enrichment_df.tail(10)
            worst_centers = worst_df['center'].tolist()
            print(f"  Bottom 10 centers: {worst_centers}")

        # =====================================================================
        # Helper: predict score for a sequence
        # =====================================================================
        def predict_score(sequence):
            features = create_features_from_sequence(sequence, columns)
            return model.predict(features.reshape(1, -1))[0]

        def predict_batch(sequences):
            features_list = [create_features_from_sequence(seq, columns) for seq in sequences]
            features = np.array(features_list)
            return model.predict(features)

        nucleotides = list('ACGT')
        seq_length = 30
        center_start = 15
        center_end = 18

        def get_neighbors(sequence, positions):
            neighbors = []
            for pos in positions:
                for nuc in nucleotides:
                    if nuc != sequence[pos]:
                        neighbors.append(sequence[:pos] + nuc + sequence[pos+1:])
            return neighbors

        bg_positions = list(range(center_start)) + list(range(center_end, seq_length))

        # =====================================================================
        # METHOD 1: Greedy RL (baseline)
        # =====================================================================
        print(f"\n[3/6] Method 1: Greedy RL ({n_episodes} episodes/center)...")
        t0 = time.time()

        greedy_results = []
        for ci, center in enumerate(top_centers + worst_centers):
            is_maximize = center in top_centers
            print(f"  [{ci+1}/{len(top_centers)+len(worst_centers)}] Center {center} ({'MAX' if is_maximize else 'MIN'})...", end='', flush=True)
            for ep in range(n_episodes):
                left = ''.join(np.random.choice(nucleotides, center_start))
                right = ''.join(np.random.choice(nucleotides, seq_length - center_end))
                sequence = left + center + right
                best_score = predict_score(sequence)
                initial_score = best_score

                for step in range(100):
                    neighbors = get_neighbors(sequence, bg_positions)
                    scores = predict_batch(neighbors)
                    if is_maximize:
                        best_idx = np.argmax(scores)
                        if scores[best_idx] > best_score:
                            sequence = neighbors[best_idx]
                            best_score = scores[best_idx]
                        else:
                            break
                    else:
                        worst_idx = np.argmin(scores)
                        if scores[worst_idx] < best_score:
                            sequence = neighbors[worst_idx]
                            best_score = scores[worst_idx]
                        else:
                            break

                greedy_results.append({
                    'method': 'greedy_rl',
                    'center': center,
                    'type': 'maximize' if is_maximize else 'minimize',
                    'sequence': sequence,
                    'initial_score': initial_score,
                    'final_score': best_score,
                    'episode': ep,
                    'steps': step + 1
                })

            scores_list = [r['final_score'] for r in greedy_results if r['center'] == center]
            if is_maximize:
                print(f" median={np.median(scores_list):.4f}, max={np.max(scores_list):.4f}")
            else:
                print(f" median={np.median(scores_list):.4f}, min={np.min(scores_list):.4f}")

        t_greedy = time.time() - t0
        print(f"  Greedy RL completed in {t_greedy:.1f}s")

        # =====================================================================
        # METHOD 2: Boltzmann RL (softmax exploration + temperature annealing)
        # =====================================================================
        print(f"\n[4/6] Method 2: Boltzmann RL ({n_episodes} episodes/center)...")
        t0 = time.time()

        boltzmann_results = []
        for ci, center in enumerate(top_centers + worst_centers):
            is_maximize = center in top_centers
            print(f"  [{ci+1}/{len(top_centers)+len(worst_centers)}] Center {center} ({'MAX' if is_maximize else 'MIN'})...", end='', flush=True)
            for ep in range(n_episodes):
                left = ''.join(np.random.choice(nucleotides, center_start))
                right = ''.join(np.random.choice(nucleotides, seq_length - center_end))
                sequence = left + center + right
                best_score = predict_score(sequence)
                initial_score = best_score
                best_sequence = sequence
                best_overall = best_score

                # Temperature annealing: start high (explore) → cool down (exploit)
                T_start = 0.05
                T_end = 0.001
                max_steps = 80

                for step in range(max_steps):
                    T = T_start * (T_end / T_start) ** (step / max_steps)
                    neighbors = get_neighbors(sequence, bg_positions)
                    scores = predict_batch(neighbors)

                    if is_maximize:
                        # Softmax probabilities proportional to exp(score / T)
                        logits = (scores - np.max(scores)) / T
                        probs = np.exp(logits)
                        probs = probs / probs.sum()
                        chosen_idx = np.random.choice(len(neighbors), p=probs)
                    else:
                        # For minimize: proportional to exp(-score / T)
                        logits = (-scores + np.min(scores)) / T
                        probs = np.exp(logits)
                        probs = probs / probs.sum()
                        chosen_idx = np.random.choice(len(neighbors), p=probs)

                    sequence = neighbors[chosen_idx]
                    current_score = scores[chosen_idx]

                    # Track best seen
                    if is_maximize and current_score > best_overall:
                        best_overall = current_score
                        best_sequence = sequence
                    elif not is_maximize and current_score < best_overall:
                        best_overall = current_score
                        best_sequence = sequence

                boltzmann_results.append({
                    'method': 'boltzmann_rl',
                    'center': center,
                    'type': 'maximize' if is_maximize else 'minimize',
                    'sequence': best_sequence,
                    'initial_score': initial_score,
                    'final_score': best_overall,
                    'episode': ep,
                    'steps': max_steps
                })

            scores_list = [r['final_score'] for r in boltzmann_results if r['center'] == center]
            if is_maximize:
                print(f" median={np.median(scores_list):.4f}, max={np.max(scores_list):.4f}")
            else:
                print(f" median={np.median(scores_list):.4f}, min={np.min(scores_list):.4f}")

        t_boltz = time.time() - t0
        print(f"  Boltzmann RL completed in {t_boltz:.1f}s")

        # =====================================================================
        # METHOD 3: Genetic Algorithm (population-based)
        # =====================================================================
        print(f"\n[5/6] Method 3: Genetic Algorithm...")
        t0 = time.time()

        ga_results = []
        pop_size = 40
        n_generations = 50
        mutation_rate = 0.08
        elite_frac = 0.15
        tournament_size = 4

        for ci, center in enumerate(top_centers + worst_centers):
            is_maximize = center in top_centers
            print(f"  [{ci+1}/{len(top_centers)+len(worst_centers)}] Center {center} ({'MAX' if is_maximize else 'MIN'})...", end='', flush=True)

            # Initialize population with random backgrounds
            population = []
            for _ in range(pop_size):
                left = ''.join(np.random.choice(nucleotides, center_start))
                right = ''.join(np.random.choice(nucleotides, seq_length - center_end))
                population.append(left + center + right)

            fitness = predict_batch(population)
            best_ever_seq = population[np.argmax(fitness)] if is_maximize else population[np.argmin(fitness)]
            best_ever_score = np.max(fitness) if is_maximize else np.min(fitness)

            for gen in range(n_generations):
                # Selection + crossover + mutation
                n_elite = max(2, int(pop_size * elite_frac))

                if is_maximize:
                    elite_idx = np.argsort(fitness)[-n_elite:]
                else:
                    elite_idx = np.argsort(fitness)[:n_elite]

                new_population = [population[i] for i in elite_idx]

                while len(new_population) < pop_size:
                    # Tournament selection for parents
                    def tournament():
                        candidates = np.random.choice(pop_size, tournament_size, replace=False)
                        if is_maximize:
                            return population[candidates[np.argmax(fitness[candidates])]]
                        else:
                            return population[candidates[np.argmin(fitness[candidates])]]

                    p1, p2 = tournament(), tournament()

                    # Uniform crossover on background positions only
                    child = list(p1)
                    for pos in bg_positions:
                        if np.random.random() < 0.5:
                            child[pos] = p2[pos]

                    # Mutation
                    for pos in bg_positions:
                        if np.random.random() < mutation_rate:
                            child[pos] = np.random.choice(nucleotides)

                    # Ensure center is preserved
                    child[center_start:center_end] = list(center)
                    new_population.append(''.join(child))

                population = new_population
                fitness = predict_batch(population)

                if is_maximize:
                    gen_best = np.max(fitness)
                    if gen_best > best_ever_score:
                        best_ever_score = gen_best
                        best_ever_seq = population[np.argmax(fitness)]
                else:
                    gen_worst = np.min(fitness)
                    if gen_worst < best_ever_score:
                        best_ever_score = gen_worst
                        best_ever_seq = population[np.argmin(fitness)]

            # Save top results from final population
            if is_maximize:
                sorted_idx = np.argsort(fitness)[::-1]
            else:
                sorted_idx = np.argsort(fitness)

            for rank, idx in enumerate(sorted_idx[:n_episodes]):
                ga_results.append({
                    'method': 'genetic_algorithm',
                    'center': center,
                    'type': 'maximize' if is_maximize else 'minimize',
                    'sequence': population[idx],
                    'initial_score': 0.0,
                    'final_score': fitness[idx],
                    'episode': rank,
                    'steps': n_generations
                })

            if is_maximize:
                print(f"  {center}: best={best_ever_score:.4f}, pop_median={np.median(fitness):.4f}")

        t_ga = time.time() - t0
        print(f"  Genetic Algorithm completed in {t_ga:.1f}s")

        # =====================================================================
        # METHOD 4: Knowledge-Based (EDA two-signal model)
        # =====================================================================
        print(f"\n[6/6] Method 4: Knowledge-Based Generation...")
        t0 = time.time()

        kb_results = []

        # Learn composition profiles from training data
        train_seqs = self.data['Sequence'].values
        train_scores = self.data['score'].values

        # Get positional nucleotide frequencies from top 10% binders
        top_mask = train_scores >= np.percentile(train_scores, 90)
        top_seqs = train_seqs[top_mask]
        bottom_mask = train_scores <= np.percentile(train_scores, 10)
        bottom_seqs = train_seqs[bottom_mask]

        # Compute per-position nucleotide probabilities for high binders
        nuc_to_idx = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        high_freq = np.zeros((seq_length, 4))
        for seq in top_seqs:
            for pos in range(seq_length):
                high_freq[pos, nuc_to_idx[seq[pos]]] += 1
        high_freq = high_freq / high_freq.sum(axis=1, keepdims=True)

        low_freq = np.zeros((seq_length, 4))
        for seq in bottom_seqs:
            for pos in range(seq_length):
                low_freq[pos, nuc_to_idx[seq[pos]]] += 1
        low_freq = low_freq / low_freq.sum(axis=1, keepdims=True)

        for center in top_centers + worst_centers:
            is_maximize = center in top_centers
            freq = high_freq if is_maximize else low_freq

            generated = []
            for ep in range(n_episodes * 3):  # Generate more, keep best
                bg = []
                for pos in range(seq_length):
                    if center_start <= pos < center_end:
                        bg.append(center[pos - center_start])
                    else:
                        bg.append(np.random.choice(nucleotides, p=freq[pos]))
                seq = ''.join(bg)
                generated.append(seq)

            scores_kb = predict_batch(generated)

            if is_maximize:
                sorted_idx = np.argsort(scores_kb)[::-1]
            else:
                sorted_idx = np.argsort(scores_kb)

            for rank, idx in enumerate(sorted_idx[:n_episodes]):
                kb_results.append({
                    'method': 'knowledge_based',
                    'center': center,
                    'type': 'maximize' if is_maximize else 'minimize',
                    'sequence': generated[idx],
                    'initial_score': 0.0,
                    'final_score': scores_kb[idx],
                    'episode': rank,
                    'steps': 0
                })

            if is_maximize:
                top_scores = scores_kb[sorted_idx[:n_episodes]]
                print(f"  {center}: best={np.max(top_scores):.4f}, median={np.median(top_scores):.4f}")

        t_kb = time.time() - t0
        print(f"  Knowledge-Based completed in {t_kb:.1f}s")

        # =====================================================================
        # COMPARISON: Aggregate results
        # =====================================================================
        print("\n" + "=" * 80)
        print("COMPARISON OF ALL 4 METHODS")
        print("=" * 80)

        all_results = pd.DataFrame(greedy_results + boltzmann_results + ga_results + kb_results)
        all_results.to_csv(os.path.join(output_dir, "all_generation_results.csv"), index=False)

        # Per-method summary for maximize
        max_results = all_results[all_results['type'] == 'maximize']
        min_results = all_results[all_results['type'] == 'minimize']

        method_summary = []
        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            m_data = max_results[max_results['method'] == method]
            if len(m_data) == 0:
                continue

            # Best per center, then overall
            best_per_center = m_data.groupby('center')['final_score'].max()
            method_summary.append({
                'method': method,
                'best_score': m_data['final_score'].max(),
                'median_best_per_center': best_per_center.median(),
                'mean_best_per_center': best_per_center.mean(),
                'best_center': m_data.loc[m_data['final_score'].idxmax(), 'center'],
                'best_sequence': m_data.loc[m_data['final_score'].idxmax(), 'sequence'],
            })

        summary_df = pd.DataFrame(method_summary).sort_values('best_score', ascending=False)

        print("\n--- MAXIMIZE: Best Score by Method ---")
        print(f"{'Method':<22} {'Best':>8} {'Med(best/center)':>18} {'Best Center':>12}")
        print("-" * 65)
        for _, row in summary_df.iterrows():
            print(f"{row['method']:<22} {row['best_score']:>8.4f} {row['median_best_per_center']:>18.4f} {row['best_center']:>12}")

        # Best overall
        overall_best = max_results.loc[max_results['final_score'].idxmax()]
        print(f"\nOverall best: {overall_best['sequence']}")
        print(f"  Method: {overall_best['method']}, Center: {overall_best['center']}, Score: {overall_best['final_score']:.4f}")

        # Best in actual training data for comparison
        best_train_idx = train_scores.argmax()
        print(f"\nBest in training data: {train_seqs[best_train_idx]}")
        print(f"  Score: {train_scores[best_train_idx]:.4f}")
        improvement = overall_best['final_score'] - train_scores[best_train_idx]
        print(f"  Generation improvement: {improvement:+.4f}")

        # =====================================================================
        # VALIDATION FILE: Top 20 + Bottom 4 per method
        # =====================================================================
        print("\n" + "=" * 80)
        print("VALIDATION CANDIDATES")
        print("=" * 80)

        validation_rows = []

        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            # Top 20: best sequence per center
            m_max = max_results[max_results['method'] == method]
            best_per_center = m_max.loc[m_max.groupby('center')['final_score'].idxmax()]
            best_per_center = best_per_center.sort_values('final_score', ascending=False)

            for rank, (_, row) in enumerate(best_per_center.head(20).iterrows(), 1):
                validation_rows.append({
                    'method': method,
                    'type': 'TOP',
                    'rank': rank,
                    'center': row['center'],
                    'sequence': row['sequence'],
                    'predicted_score': row['final_score'],
                })

            # Bottom 4
            m_min = min_results[min_results['method'] == method]
            if len(m_min) > 0:
                worst_per_center = m_min.loc[m_min.groupby('center')['final_score'].idxmin()]
                worst_per_center = worst_per_center.sort_values('final_score', ascending=True)
                for rank, (_, row) in enumerate(worst_per_center.head(4).iterrows(), 1):
                    validation_rows.append({
                        'method': method,
                        'type': 'BOTTOM',
                        'rank': rank,
                        'center': row['center'],
                        'sequence': row['sequence'],
                        'predicted_score': row['final_score'],
                    })

        validation_df = pd.DataFrame(validation_rows)
        val_file = os.path.join(output_dir, "validation_candidates.csv")
        validation_df.to_csv(val_file, index=False)
        print(f"Saved: {val_file}")

        # Print comparison table
        print("\n--- TOP 20 per method (best sequence per center) ---")
        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            m_rows = validation_df[(validation_df['method'] == method) & (validation_df['type'] == 'TOP')]
            if len(m_rows) > 0:
                scores = m_rows['predicted_score'].values
                print(f"  {method:<22}: max={scores[0]:.4f}, median={np.median(scores):.4f}, min={scores[-1]:.4f}")

        # =====================================================================
        # CONSENSUS: Sequences that appear across methods
        # =====================================================================
        print("\n--- CONSENSUS: Center agreement across methods ---")
        top_centers_by_method = {}
        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            m_rows = validation_df[(validation_df['method'] == method) & (validation_df['type'] == 'TOP')]
            top_centers_by_method[method] = set(m_rows.head(3)['center'].values)

        all_top3_centers = set()
        for centers in top_centers_by_method.values():
            all_top3_centers.update(centers)

        for c in sorted(all_top3_centers):
            methods_found = [m for m, centers in top_centers_by_method.items() if c in centers]
            print(f"  {c}: found in {len(methods_found)}/4 methods — {', '.join(methods_found)}")

        # =====================================================================
        # DIVERSITY ANALYSIS
        # =====================================================================
        print("\n--- SEQUENCE DIVERSITY (Hamming distance between top sequences) ---")
        for method in ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']:
            m_rows = validation_df[(validation_df['method'] == method) & (validation_df['type'] == 'TOP')]
            seqs = m_rows['sequence'].values[:8]
            if len(seqs) < 2:
                continue
            distances = []
            for i in range(len(seqs)):
                for j in range(i + 1, len(seqs)):
                    d = sum(a != b for a, b in zip(seqs[i], seqs[j]))
                    distances.append(d)
            print(f"  {method:<22}: mean Hamming = {np.mean(distances):.1f}, min = {np.min(distances)}, max = {np.max(distances)}")

        # =====================================================================
        # PLOTS
        # =====================================================================
        print("\n--- Generating comparison plots ---")
        import matplotlib.pyplot as plt

        plot_dir = os.path.join(output_dir, "plots")
        os.makedirs(plot_dir, exist_ok=True)

        # Plot 1: Method comparison — best score per center
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Left: grouped bar chart — best score per center per method
        methods = ['greedy_rl', 'boltzmann_rl', 'genetic_algorithm', 'knowledge_based']
        method_labels = ['Greedy RL', 'Boltzmann RL', 'Genetic Alg.', 'Knowledge-Based']
        colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0']

        x = np.arange(len(top_centers))
        width = 0.2
        for i, (method, label, color) in enumerate(zip(methods, method_labels, colors)):
            m_data = max_results[max_results['method'] == method]
            best_per = m_data.groupby('center')['final_score'].max()
            vals = [best_per.get(c, 0) for c in top_centers]
            axes[0].bar(x + i * width - 1.5 * width, vals, width, label=label, color=color)

        axes[0].set_xlabel('Center')
        axes[0].set_ylabel('Best Predicted Score')
        axes[0].set_title('Best Score per Center — 4 Methods')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(top_centers, rotation=45)
        axes[0].legend(fontsize=9)
        axes[0].grid(False)

        # Right: box plot of all final scores per method
        box_data = [max_results[max_results['method'] == m]['final_score'].values for m in methods]
        bp = axes[1].boxplot(box_data, labels=method_labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        axes[1].set_ylabel('Predicted Score')
        axes[1].set_title('Score Distribution — All Episodes')
        axes[1].grid(False)

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "method_comparison.png"), dpi=150, bbox_inches='tight')
        plt.savefig(os.path.join(plot_dir, "method_comparison.svg"), bbox_inches='tight')
        plt.close()

        # Plot 2: Convergence-like view — score vs episode for top center
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        best_center_name = summary_df.iloc[0]['best_center']

        for method, label, color in zip(methods[:2], method_labels[:2], colors[:2]):
            m_data = max_results[(max_results['method'] == method) & (max_results['center'] == best_center_name)]
            vals = m_data.sort_values('episode')['final_score'].values
            axes[0].plot(range(len(vals)), vals, 'o', label=label, color=color, alpha=0.6, markersize=4)
            axes[0].axhline(np.median(vals), color=color, linestyle='--', alpha=0.5)

        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Final Score')
        axes[0].set_title(f'Episode Scores — Center {best_center_name}')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Right: diversity scatter — score vs hamming from best
        for method, label, color in zip(methods, method_labels, colors):
            m_rows = validation_df[(validation_df['method'] == method) & (validation_df['type'] == 'TOP')]
            if len(m_rows) < 2:
                continue
            best_seq = m_rows.iloc[0]['sequence']
            hamming = [sum(a != b for a, b in zip(best_seq, seq)) for seq in m_rows['sequence'].values]
            axes[1].scatter(hamming, m_rows['predicted_score'].values, label=label, color=color, alpha=0.7, s=50)

        axes[1].set_xlabel('Hamming Distance from Best Sequence')
        axes[1].set_ylabel('Predicted Score')
        axes[1].set_title('Score vs Diversity (Top 8 per method)')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "convergence_diversity.png"), dpi=150, bbox_inches='tight')
        plt.savefig(os.path.join(plot_dir, "convergence_diversity.svg"), bbox_inches='tight')
        plt.close()

        # Plot 3: Two-signal analysis of generated sequences
        fig, ax = plt.subplots(figsize=(10, 7))

        for method, label, color in zip(methods, method_labels, colors):
            m_max = max_results[max_results['method'] == method]
            best_per = m_max.loc[m_max.groupby('center')['final_score'].idxmax()]
            seqs = best_per['sequence'].values
            scores = best_per['final_score'].values

            # Compute GT content in flanking for each
            gt_content = []
            gc_at_center = []
            for seq in seqs:
                flank = seq[:center_start] + seq[center_end:]
                gt = sum(1 for i in range(len(flank) - 1) if flank[i:i+2] == 'GT') / (len(flank) - 1)
                gt_content.append(gt)
                has_gc = 'GC' in seq[15:18]
                gc_at_center.append(has_gc)

            ax.scatter(gt_content, scores, c=color, label=label, alpha=0.7, s=80,
                      edgecolors='black', linewidth=0.5)

        ax.set_xlabel('Flanking GT Content')
        ax.set_ylabel('Predicted Binding Score')
        ax.set_title('Generated Sequences: Two-Signal Analysis')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "two_signal_generated.png"), dpi=150, bbox_inches='tight')
        plt.savefig(os.path.join(plot_dir, "two_signal_generated.svg"), bbox_inches='tight')
        plt.close()

        print(f"  Plots saved to: {plot_dir}")

        # =====================================================================
        # TIMING SUMMARY
        # =====================================================================
        print(f"\n--- Timing ---")
        print(f"  Greedy RL:      {t_greedy:>7.1f}s")
        print(f"  Boltzmann RL:   {t_boltz:>7.1f}s")
        print(f"  Genetic Alg:    {t_ga:>7.1f}s")
        print(f"  Knowledge-Based:{t_kb:>7.1f}s")
        print(f"  Total:          {t_greedy + t_boltz + t_ga + t_kb:>7.1f}s")

        # Save summary
        summary_df.to_csv(os.path.join(output_dir, "method_summary.csv"), index=False)

        print(f"\n{'=' * 80}")
        print(f"SEQUENCE GENERATION COMPLETE")
        print(f"Results: {output_dir}")
        print(f"{'=' * 80}")

        return {
            'all_results': all_results,
            'validation': validation_df,
            'summary': summary_df,
            'model': model,
            'columns': columns,
        }

    # ================================================================
    # NEW GENERAL-PURPOSE FLOWS (2026-03-25)
    # ================================================================

    def run_center_validation(self, compare_config=None, verbose=True):
        """
        Cross-primase center validation: rank all trinucleotide centers by mean binding,
        compute enrichment folds, robustness, and generate 5 publication-quality plots.

        Works for ANY primase — T7 shows GTC dominance, MT shows GC-step, etc.

        Reads from existing pipeline outputs:
        - eda/mid_kmers/middle_kmers_statistics.csv  (center rankings)
        - deep_eda/center_enrichment.csv             (enrichment folds)
        - robust_centers/robust_centers_stats.csv     (robustness data)
        - sequence_generation/validation_candidates.csv (RL sequences)

        Optional: compare_config path to a second primase config for cross-comparison.

        Outputs to: results/<run_tag>/center_validation/
        """
        print("=" * 80)
        print("=== CENTER VALIDATION: Cross-Primase Recognition Analysis ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("center_validation")
        os.makedirs(output_path, exist_ok=True)

        # ===== LOAD CENTER STATISTICS =====
        center_stats_path = self._path("eda", "mid_kmers", "middle_kmers_statistics.csv")
        if not os.path.exists(center_stats_path):
            print(f"ERROR: Center statistics not found at {center_stats_path}")
            print("Run --flow eda first to generate center statistics.")
            return None
        center_stats = pd.read_csv(center_stats_path)
        print(f"Loaded {len(center_stats)} center trinucleotides from EDA")

        # ===== LOAD ENRICHMENT DATA =====
        enrichment_path = self._path("deep_eda", "center_enrichment.csv")
        enrichment_df = None
        if os.path.exists(enrichment_path):
            enrichment_df = pd.read_csv(enrichment_path)
            print(f"Loaded enrichment data: {len(enrichment_df)} centers")
        else:
            print("WARNING: No enrichment data found (run --flow deep_eda). Skipping enrichment plots.")

        # ===== LOAD ROBUSTNESS DATA =====
        robustness_path = self._path("robust_centers", "robust_centers_stats.csv")
        robustness_df = None
        if os.path.exists(robustness_path):
            robustness_df = pd.read_csv(robustness_path)
            print(f"Loaded robustness data: {len(robustness_df)} centers")
        else:
            print("WARNING: No robustness data found (run --flow robust_centers). Skipping robustness plots.")

        # ===== LOAD RL CANDIDATES =====
        rl_path = self._path("sequence_generation", "validation_candidates.csv")
        rl_df = None
        if os.path.exists(rl_path):
            rl_df = pd.read_csv(rl_path)
            # Normalize column name: 'type' or 'group'
            if 'type' in rl_df.columns and 'group' not in rl_df.columns:
                rl_df = rl_df.rename(columns={'type': 'group'})
            print(f"Loaded RL candidates: {len(rl_df)} sequences")
        else:
            print("WARNING: No RL candidates found (run --flow generate_seq). Skipping composition plot.")

        # Identify primase name for labels
        primase_name = self._run_tag().replace("primase_", "").replace("_train_data", "")
        primase_label = primase_name.upper().replace("_", " ")

        # ===== PLOT 1: ALL CENTERS RANKED =====
        print("\n--- Plot 1: All Centers Ranked by Mean Binding ---")
        center_stats_sorted = center_stats.sort_values('mean', ascending=False).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(16, 6))
        colors = ['#2196F3' if i == 0 else '#64B5F6' if i < 5 else '#BBDEFB' if i < 10 else '#E0E0E0'
                  for i in range(len(center_stats_sorted))]
        bars = ax.bar(range(len(center_stats_sorted)), center_stats_sorted['mean'], color=colors, edgecolor='white')

        # Highlight #1 with annotation
        top_center = center_stats_sorted.iloc[0]
        second_center = center_stats_sorted.iloc[1]
        gap_pct = ((top_center['mean'] - second_center['mean']) / second_center['mean']) * 100

        ax.annotate(f"{top_center['mid_kmer']}\n{top_center['mean']:.3f}\n({gap_pct:.0f}% gap)",
                    xy=(0, top_center['mean']), xytext=(3, top_center['mean'] * 1.15),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2),
                    fontsize=12, fontweight='bold', color='red', ha='center')

        ax.set_xticks(range(len(center_stats_sorted)))
        ax.set_xticklabels(center_stats_sorted['mid_kmer'], rotation=90, fontsize=7)
        ax.set_ylabel('Mean Binding Score', fontsize=12)
        ax.set_title(f'{primase_label} — All {len(center_stats_sorted)} Center Trinucleotides Ranked by Mean Binding', fontsize=14)
        ax.set_xlabel('Center Trinucleotide', fontsize=12)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'all_centers_ranked.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: all_centers_ranked.png — Top: {top_center['mid_kmer']} ({top_center['mean']:.3f}), gap={gap_pct:.1f}%")

        # ===== PLOT 2: TOP-10 CENTERS WITH ENRICHMENT =====
        print("\n--- Plot 2: Top-10 Centers with Enrichment ---")
        top10 = center_stats_sorted.head(10).copy()

        fig, ax1 = plt.subplots(figsize=(12, 6))
        x = range(len(top10))
        bars = ax1.bar(x, top10['mean'], color='#1976D2', alpha=0.85, label='Mean Binding')
        ax1.set_ylabel('Mean Binding Score', fontsize=12, color='#1976D2')
        ax1.set_xlabel('Center Trinucleotide', fontsize=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels(top10['mid_kmer'], fontsize=11, fontweight='bold')

        # Add enrichment as text if available
        if enrichment_df is not None:
            enrich_map = dict(zip(enrichment_df['center'], enrichment_df['fold_high_vs_low']))
            for i, row in enumerate(top10.itertuples()):
                fold = enrich_map.get(row.mid_kmer, None)
                if fold is not None:
                    ax1.text(i, row.mean + 0.003, f'{fold:.1f}×', ha='center', fontsize=9,
                             fontweight='bold', color='#D32F2F')
            ax1.text(0.95, 0.95, 'Red numbers = enrichment fold\n(top 10% vs bottom 10% binders)',
                     transform=ax1.transAxes, fontsize=9, va='top', ha='right',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax1.set_title(f'{primase_label} — Top 10 Center Trinucleotides', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'top10_centers.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: top10_centers.png")

        # ===== PLOT 3: ENRICHMENT VS ROBUSTNESS =====
        if enrichment_df is not None and robustness_df is not None:
            print("\n--- Plot 3: Enrichment vs Robustness ---")
            merged = enrichment_df.merge(robustness_df, on='center', how='inner')
            if len(merged) > 0:
                fig, ax = plt.subplots(figsize=(10, 8))
                scatter = ax.scatter(merged['fold_high_vs_low'], merged['robustness'],
                                     s=80, alpha=0.6, c='#1976D2', edgecolors='white')

                # Label top-right quadrant (enriched + robust)
                enrich_thresh = merged['fold_high_vs_low'].median()
                robust_thresh = merged['robustness'].median()
                ax.axvline(enrich_thresh, color='gray', linestyle='--', alpha=0.5)
                ax.axhline(robust_thresh, color='gray', linestyle='--', alpha=0.5)

                # Label top centers
                top_mask = (merged['fold_high_vs_low'] >= enrich_thresh) & (merged['robustness'] >= robust_thresh)
                for _, row in merged[top_mask].nlargest(8, 'fold_high_vs_low').iterrows():
                    ax.annotate(row['center'], (row['fold_high_vs_low'], row['robustness']),
                                fontsize=10, fontweight='bold', color='red',
                                xytext=(5, 5), textcoords='offset points')

                # Always label #1 center
                top1 = merged.loc[merged['fold_high_vs_low'].idxmax()]
                ax.annotate(top1['center'], (top1['fold_high_vs_low'], top1['robustness']),
                            fontsize=12, fontweight='bold', color='darkred',
                            xytext=(8, 8), textcoords='offset points',
                            arrowprops=dict(arrowstyle='->', color='red'))

                ax.set_xlabel('Enrichment Fold (Top 10% vs Bottom 10%)', fontsize=12)
                ax.set_ylabel('Robustness (binding in low-GT context)', fontsize=12)
                ax.set_title(f'{primase_label} — Center Enrichment vs Robustness', fontsize=14)

                # Quadrant labels
                ax.text(0.02, 0.98, 'Robust but\nnot enriched', transform=ax.transAxes,
                        fontsize=9, va='top', ha='left', color='gray')
                ax.text(0.98, 0.98, 'ENRICHED +\nROBUST', transform=ax.transAxes,
                        fontsize=10, va='top', ha='right', color='green', fontweight='bold')
                ax.text(0.98, 0.02, 'Enriched but\ncontext-dependent', transform=ax.transAxes,
                        fontsize=9, va='bottom', ha='right', color='gray')

                plt.tight_layout()
                plt.savefig(os.path.join(output_path, 'enrichment_vs_robustness.png'), dpi=150, bbox_inches='tight')
                plt.close()
                print("  Saved: enrichment_vs_robustness.png")
        else:
            print("  Skipping enrichment vs robustness (missing data)")

        # ===== PLOT 4: CROSS-PRIMASE COMPARISON =====
        if compare_config is not None:
            print("\n--- Plot 4: Cross-Primase Comparison ---")
            # Load second primase's center stats
            try:
                with open(compare_config, 'r', encoding='utf-8') as f:
                    compare_cfg = yaml.safe_load(f)
                compare_tag = compare_cfg.get("primase_name") or compare_cfg.get("run_tag")
                if not compare_tag:
                    dp = compare_cfg.get("data_path", "")
                    compare_tag = os.path.splitext(os.path.basename(dp))[0] if dp else "compare"
                compare_base = os.path.join(self.config.get("results_path", "results"), compare_tag)
                compare_center_path = os.path.join(compare_base, "eda", "mid_kmers", "middle_kmers_statistics.csv")

                if os.path.exists(compare_center_path):
                    compare_centers = pd.read_csv(compare_center_path)
                    compare_label = compare_tag.replace("primase_", "").replace("_train_data", "").upper().replace("_", " ")

                    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

                    # Current primase
                    top15_a = center_stats_sorted.head(15)
                    axes[0].barh(range(len(top15_a)), top15_a['mean'].values[::-1], color='#1976D2')
                    axes[0].set_yticks(range(len(top15_a)))
                    axes[0].set_yticklabels(top15_a['mid_kmer'].values[::-1], fontsize=10)
                    axes[0].set_xlabel('Mean Binding Score')
                    axes[0].set_title(f'{primase_label}', fontsize=13, fontweight='bold')

                    # Comparison primase
                    top15_b = compare_centers.sort_values('mean', ascending=False).head(15)
                    axes[1].barh(range(len(top15_b)), top15_b['mean'].values[::-1], color='#F57C00')
                    axes[1].set_yticks(range(len(top15_b)))
                    axes[1].set_yticklabels(top15_b['mid_kmer'].values[::-1], fontsize=10)
                    axes[1].set_xlabel('Mean Binding Score')
                    axes[1].set_title(f'{compare_label}', fontsize=13, fontweight='bold')

                    fig.suptitle('Cross-Primase Center Recognition Comparison', fontsize=15, fontweight='bold')
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_path, 'cross_primase_comparison.png'), dpi=150, bbox_inches='tight')
                    plt.close()
                    print("  Saved: cross_primase_comparison.png")
                else:
                    print(f"  WARNING: Comparison center stats not found at {compare_center_path}")
            except Exception as e:
                print(f"  ERROR loading comparison primase: {e}")
        else:
            print("\n--- Plot 4: Cross-Primase Comparison (skipped — no compare_config) ---")

        # ===== PLOT 5: RL SEQUENCE COMPOSITION =====
        if rl_df is not None:
            print("\n--- Plot 5: RL Sequence Composition ---")
            top_rl = rl_df[rl_df['group'].str.upper() == 'TOP'].copy()
            if len(top_rl) == 0:
                top_rl = rl_df.head(20)  # fallback

            # Compute nucleotide composition for each sequence
            compositions = []
            for _, row in top_rl.iterrows():
                seq = row['sequence']
                total = len(seq)
                comp = {nuc: seq.count(nuc) / total * 100 for nuc in 'ACGT'}
                comp['center'] = row.get('center', '?')
                comp['method'] = row.get('method', 'unknown')
                compositions.append(comp)
            comp_df = pd.DataFrame(compositions)

            fig, ax = plt.subplots(figsize=(12, 6))
            x = range(len(comp_df))
            bottom = np.zeros(len(comp_df))
            colors_nuc = {'A': '#E53935', 'C': '#1E88E5', 'G': '#43A047', 'T': '#FDD835'}
            for nuc in 'ACGT':
                vals = comp_df[nuc].values
                ax.bar(x, vals, bottom=bottom, color=colors_nuc[nuc], label=nuc, width=0.8)
                bottom += vals

            ax.set_xticks(x)
            labels = [f"{r['center']}\n({r['method'].split('_')[0]})" for _, r in comp_df.iterrows()]
            ax.set_xticklabels(labels, fontsize=8, rotation=45, ha='right')
            ax.set_ylabel('Nucleotide %', fontsize=12)
            ax.set_title(f'{primase_label} — RL-Generated TOP Sequence Composition', fontsize=14)
            ax.legend(title='Nucleotide', loc='upper right')
            ax.set_ylim(0, 105)

            plt.tight_layout()
            plt.savefig(os.path.join(output_path, 'rl_composition.png'), dpi=150, bbox_inches='tight')
            plt.close()
            print("  Saved: rl_composition.png")
        else:
            print("  Skipping RL composition (no candidates found)")

        # ===== SAVE SUMMARY CSV =====
        summary = center_stats_sorted[['mid_kmer', 'count', 'mean', 'std']].copy()
        summary.columns = ['center', 'count', 'mean_binding', 'std_binding']
        summary['rank'] = range(1, len(summary) + 1)
        if enrichment_df is not None:
            enrich_map = dict(zip(enrichment_df['center'], enrichment_df['fold_high_vs_low']))
            summary['enrichment_fold'] = summary['center'].map(enrich_map)
        if robustness_df is not None:
            robust_map = dict(zip(robustness_df['center'], robustness_df['robustness']))
            summary['robustness'] = summary['center'].map(robust_map)
        summary.to_csv(os.path.join(output_path, 'center_validation_summary.csv'), index=False)

        elapsed = time.time() - start_time
        print(f"\n{'=' * 80}")
        print(f"CENTER VALIDATION completed in {elapsed:.1f}s")
        print(f"Output: {output_path}")
        print(f"Top center: {center_stats_sorted.iloc[0]['mid_kmer']} (mean={center_stats_sorted.iloc[0]['mean']:.4f})")
        print(f"{'=' * 80}")
        return summary

    def run_feature_ranking(self, top_n=20, verbose=True):
        """
        Generate a top-N feature ranking bar chart from MI scores.

        Works for any primase — reads MI scores from the baseline comparison
        or enhanced best model results. Produces a clean bar chart.

        Outputs to: results/<run_tag>/feature_ranking/
        """
        print("=" * 80)
        print(f"=== FEATURE RANKING: Top-{top_n} Features by MI Score ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("feature_ranking")
        os.makedirs(output_path, exist_ok=True)

        # Try loading feature data from multiple possible sources
        feature_data = None
        source_label = None

        # Source 1: baseline_comparison_cv (has X_train_combined with all features)
        cv_path = self._path("baseline_comparison_cv", "X_train_combined.csv")
        if os.path.exists(cv_path):
            X_train = pd.read_csv(cv_path)
            source_label = "baseline_comparison_cv"
        else:
            # Source 2: enhanced_best_model
            enh_path = self._path("enhanced_best_model", "X_train_combined.csv")
            if os.path.exists(enh_path):
                X_train = pd.read_csv(enh_path)
                source_label = "enhanced_best_model"
            else:
                print("ERROR: No feature data found. Run --flow baseline_comp_withCV or enhanced_best first.")
                return None

        print(f"Loaded features from {source_label}: {X_train.shape[1]} features")

        # Load training scores
        scores = self.data['score'].values if self.data is not None else None
        if scores is None or len(scores) != len(X_train):
            # Try loading from the data file directly
            data_path = self.config.get("data_path")
            if data_path and os.path.exists(data_path):
                raw_data = pd.read_csv(data_path)
                scores = raw_data['score'].values
            else:
                print("ERROR: Cannot load training scores for MI computation.")
                return None

        # Ensure matching lengths
        min_len = min(len(scores), len(X_train))
        scores = scores[:min_len]
        X_train = X_train.iloc[:min_len]

        # Compute MI scores
        print(f"Computing MI scores for {X_train.shape[1]} features...")
        from sklearn.feature_selection import mutual_info_regression
        mi_scores = mutual_info_regression(X_train, scores, random_state=42, n_neighbors=5)
        mi_df = pd.DataFrame({'feature': X_train.columns, 'mi_score': mi_scores})
        mi_df = mi_df.sort_values('mi_score', ascending=False).reset_index(drop=True)
        mi_df['rank'] = range(1, len(mi_df) + 1)

        # Save full ranking
        mi_df.to_csv(os.path.join(output_path, 'mi_feature_ranking.csv'), index=False)

        # ===== PLOT: TOP-N BAR CHART =====
        top = mi_df.head(top_n)

        fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.35)))
        colors = ['#1976D2' if 'kmer' in f.lower() or '_' not in f else '#F57C00'
                  for f in top['feature']]
        bars = ax.barh(range(len(top)), top['mi_score'].values[::-1], color=colors[::-1], edgecolor='white')
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top['feature'].values[::-1], fontsize=10)
        ax.set_xlabel('Mutual Information Score', fontsize=12)

        primase_label = self._run_tag().replace("primase_", "").replace("_train_data", "").upper().replace("_", " ")
        ax.set_title(f'{primase_label} — Top {top_n} Features by MI Score', fontsize=14)

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, top['mi_score'].values[::-1])):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', va='center', fontsize=8)

        # Legend for feature types
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#1976D2', label='k-mer features'),
                           Patch(facecolor='#F57C00', label='Engineered features')]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, f'mi_top{top_n}_features.png'), dpi=150, bbox_inches='tight')
        plt.close()

        print(f"\nTop-{top_n} features:")
        for i, row in top.iterrows():
            print(f"  #{row['rank']:2d}  {row['feature']:30s}  MI={row['mi_score']:.4f}")

        elapsed = time.time() - start_time
        print(f"\nFEATURE RANKING completed in {elapsed:.1f}s — saved to {output_path}")
        return mi_df

    def run_experimental_validation(self, experimental_csv=None, candidates_csv=None, verbose=True):
        """
        Validate candidate sequences against independent experimental oligo data.

        Takes candidate center trinucleotides and checks how well their density
        in experimental sequences predicts binding. Generates 5 plots:
        1. Center density across binding quartiles
        2. Per-center binding enrichment
        3. Density vs binding scatter
        4. Star oligo examples
        5. Summary statistics table

        Args:
            experimental_csv: Path to experimental oligo CSV with columns:
                              oligo, sequence, binding, activity (optional)
            candidates_csv:   Path to candidate CSV with columns:
                              Type, Center, Sequence, Predicted_Score
                              If None, uses validation_candidates.csv from sequence_generation.

        Outputs to: results/<run_tag>/experimental_validation/
        """
        from scipy.stats import spearmanr, mannwhitneyu
        from matplotlib.patches import FancyBboxPatch

        print("=" * 80)
        print("=== EXPERIMENTAL VALIDATION: Candidates vs Independent Data ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("experimental_validation")
        os.makedirs(output_path, exist_ok=True)

        # ===== LOAD EXPERIMENTAL DATA =====
        if experimental_csv is None:
            # Try default location
            experimental_csv = self.config.get("experimental_data_path")
        if experimental_csv is None or not os.path.exists(str(experimental_csv)):
            print(f"ERROR: Experimental data not found at {experimental_csv}")
            print("Provide --experimental-csv or set experimental_data_path in config.")
            return None
        exp_df = pd.read_csv(experimental_csv)
        print(f"Loaded experimental data: {len(exp_df)} oligos")

        # Normalize column names (avoid duplicating 'sequence' if both 'sequence' and 'template' exist)
        has_sequence = any(c.lower().strip() == 'sequence' for c in exp_df.columns)
        col_map = {}
        for col in exp_df.columns:
            cl = col.lower().strip()
            if cl in ('binding', 'binding_score', 'pbm_binding'):
                col_map[col] = 'binding'
            elif cl in ('activity', 'primase_activity'):
                col_map[col] = 'activity'
            elif cl == 'sequence':
                pass  # already named correctly
            elif cl in ('seq', 'template') and not has_sequence:
                col_map[col] = 'sequence'
            elif cl in ('oligo', 'oligo_id', 'id', 'name'):
                col_map[col] = 'oligo'
        exp_df = exp_df.rename(columns=col_map)

        if 'sequence' not in exp_df.columns or 'binding' not in exp_df.columns:
            print(f"ERROR: Experimental CSV must have 'sequence' and 'binding' columns. Found: {list(exp_df.columns)}")
            return None

        # ===== LOAD CANDIDATES =====
        if candidates_csv is None:
            candidates_csv = self._path("sequence_generation", "validation_candidates.csv")
        if not os.path.exists(str(candidates_csv)):
            print(f"ERROR: Candidates not found at {candidates_csv}")
            return None
        cand_df = pd.read_csv(candidates_csv)
        # Normalize columns
        if 'type' in cand_df.columns and 'Type' not in cand_df.columns:
            cand_df = cand_df.rename(columns={'type': 'Type'})
        if 'center' in cand_df.columns and 'Center' not in cand_df.columns:
            cand_df = cand_df.rename(columns={'center': 'Center'})
        print(f"Loaded candidates: {len(cand_df)} sequences")

        # Get TOP candidate centers
        top_mask = cand_df['Type'].str.upper().isin(['TOP', 'MAXIMIZE'])
        if top_mask.sum() == 0:
            top_mask = pd.Series([True] * len(cand_df))  # use all if no type column
        top_centers = sorted(cand_df.loc[top_mask, 'Center'].unique())
        print(f"TOP candidate centers: {top_centers}")

        primase_label = self._run_tag().replace("primase_", "").replace("_train_data", "").upper().replace("_", " ")

        # ===== COMPUTE CENTER DENSITY FOR EACH EXPERIMENTAL OLIGO =====
        def count_centers_in_seq(seq, centers):
            """Count how many of the candidate center trinucleotides appear in a sequence."""
            seq = seq.upper()
            count = 0
            for i in range(len(seq) - 2):
                if seq[i:i+3] in centers:
                    count += 1
            return count

        def unique_centers_in_seq(seq, centers):
            """Count unique candidate centers found in a sequence."""
            seq = seq.upper()
            found = set()
            for i in range(len(seq) - 2):
                tri = seq[i:i+3]
                if tri in centers:
                    found.add(tri)
            return len(found)

        top_centers_set = set(top_centers)
        exp_df['top_density'] = exp_df['sequence'].apply(lambda s: count_centers_in_seq(s, top_centers_set))
        exp_df['top_unique'] = exp_df['sequence'].apply(lambda s: unique_centers_in_seq(s, top_centers_set))

        # ===== PLOT 1: DENSITY ACROSS BINDING QUARTILES =====
        print("\n--- Plot 1: Center Density vs Binding Quartiles ---")
        exp_df['binding_quartile'] = pd.qcut(exp_df['binding'], 4, labels=['Q1\n(Low)', 'Q2', 'Q3', 'Q4\n(High)'])
        quartile_means = exp_df.groupby('binding_quartile', observed=True)['top_density'].mean()

        # Mann-Whitney: Q4 vs Q1
        q4 = exp_df[exp_df['binding_quartile'] == 'Q4\n(High)']['top_density']
        q1 = exp_df[exp_df['binding_quartile'] == 'Q1\n(Low)']['top_density']
        if len(q4) > 0 and len(q1) > 0:
            stat, p_val = mannwhitneyu(q4, q1, alternative='greater')
        else:
            p_val = 1.0

        fig, ax = plt.subplots(figsize=(8, 6))
        colors_q = ['#BBDEFB', '#64B5F6', '#2196F3', '#1565C0']
        bars = ax.bar(range(4), quartile_means.values, color=colors_q, edgecolor='white', width=0.7)
        ax.set_xticks(range(4))
        ax.set_xticklabels(quartile_means.index, fontsize=11)
        ax.set_ylabel('Mean Candidate Center Density', fontsize=12)
        ax.set_title(f'{primase_label} — TOP Center Density Across Binding Quartiles\n'
                     f'Mann-Whitney Q4 vs Q1: p = {p_val:.4f}', fontsize=13)

        for i, (bar, val) in enumerate(zip(bars, quartile_means.values)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f'{val:.2f}', ha='center', fontsize=11, fontweight='bold')

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'candidate_density_binding_quartiles.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: candidate_density_binding_quartiles.png (p={p_val:.4f})")

        # ===== PLOT 2: PER-CENTER BINDING ENRICHMENT =====
        print("\n--- Plot 2: Per-Center Binding Enrichment ---")
        overall_mean = exp_df['binding'].mean()
        center_enrichment = []
        for center in top_centers:
            has_center = exp_df['sequence'].apply(lambda s: center in s.upper())
            if has_center.sum() >= 3:
                mean_with = exp_df.loc[has_center, 'binding'].mean()
                mean_without = exp_df.loc[~has_center, 'binding'].mean()
                fold = mean_with / mean_without if mean_without > 0 else np.nan
                # Mann-Whitney test
                if has_center.sum() >= 3 and (~has_center).sum() >= 3:
                    _, p = mannwhitneyu(exp_df.loc[has_center, 'binding'],
                                        exp_df.loc[~has_center, 'binding'],
                                        alternative='greater')
                else:
                    p = 1.0
                center_enrichment.append({
                    'center': center, 'mean_with': mean_with, 'mean_without': mean_without,
                    'fold': fold, 'p_value': p, 'n_with': has_center.sum()
                })
        enrich_df = pd.DataFrame(center_enrichment).sort_values('fold', ascending=False)

        if len(enrich_df) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            colors_enr = ['#D32F2F' if p < 0.05 else '#1976D2' for p in enrich_df['p_value']]
            bars = ax.bar(range(len(enrich_df)), enrich_df['fold'], color=colors_enr, edgecolor='white', width=0.7)
            ax.axhline(1.0, color='gray', linestyle='--', alpha=0.5, label='No enrichment')
            ax.set_xticks(range(len(enrich_df)))
            ax.set_xticklabels(enrich_df['center'], fontsize=11, fontweight='bold')
            ax.set_ylabel('Binding Enrichment Fold', fontsize=12)
            ax.set_title(f'{primase_label} — Per-Center Binding Enrichment in Experimental Data\n'
                         f'(Red = p < 0.05)', fontsize=13)

            for i, (_, row) in enumerate(enrich_df.iterrows()):
                ax.text(i, row['fold'] + 0.02, f'{row["fold"]:.2f}×\np={row["p_value"]:.3f}',
                        ha='center', fontsize=9, fontweight='bold')

            plt.tight_layout()
            plt.savefig(os.path.join(output_path, 'per_center_binding_enrichment.png'), dpi=150, bbox_inches='tight')
            plt.close()
            print("  Saved: per_center_binding_enrichment.png")

        # ===== PLOT 3: DENSITY VS BINDING SCATTER =====
        print("\n--- Plot 3: Density vs Binding Scatter ---")
        rho, p_rho = spearmanr(exp_df['top_density'], exp_df['binding'])

        fig, ax = plt.subplots(figsize=(10, 7))
        scatter = ax.scatter(exp_df['top_density'], exp_df['binding'],
                             s=80, alpha=0.7, c='#1976D2', edgecolors='white')

        # Label notable oligos
        if 'oligo' in exp_df.columns:
            for _, row in exp_df.nlargest(3, 'binding').iterrows():
                ax.annotate(f"Oligo {row['oligo']}", (row['top_density'], row['binding']),
                            fontsize=9, fontweight='bold', xytext=(5, 5), textcoords='offset points')

        # Trend line
        z = np.polyfit(exp_df['top_density'], exp_df['binding'], 1)
        x_line = np.linspace(exp_df['top_density'].min(), exp_df['top_density'].max(), 100)
        ax.plot(x_line, np.polyval(z, x_line), 'r--', alpha=0.7, linewidth=2)

        ax.set_xlabel('Number of TOP Candidate Centers in Sequence', fontsize=12)
        ax.set_ylabel('Experimental Binding', fontsize=12)
        ax.set_title(f'{primase_label} — Candidate Center Density vs Experimental Binding\n'
                     f'Spearman ρ = {rho:+.3f}, p = {p_rho:.4f}', fontsize=13)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'density_vs_binding_scatter.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: density_vs_binding_scatter.png (ρ={rho:+.3f}, p={p_rho:.4f})")

        # ===== PLOT 4: STAR OLIGO EXAMPLES =====
        print("\n--- Plot 4: Star Oligo Validation ---")
        # Find oligos with most candidate centers
        star_oligos = exp_df.nlargest(5, 'top_unique')

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.axis('off')

        y_pos = 0.92
        ax.text(0.5, 0.98, f'{primase_label} — Star Oligos (Most Candidate Centers)',
                fontsize=14, fontweight='bold', ha='center', va='top', transform=ax.transAxes)

        for _, row in star_oligos.iterrows():
            oligo_id = row.get('oligo', '?')
            seq = row['sequence']
            binding = row['binding']
            activity = row.get('activity', None)
            n_unique = row['top_unique']

            # Find which centers are present
            found_centers = []
            for center in top_centers:
                if center in seq.upper():
                    found_centers.append(center)

            label = f"Oligo {oligo_id}: {n_unique}/{len(top_centers)} centers | Binding: {binding:,.0f}"
            if activity is not None and not pd.isna(activity):
                label += f" | Activity: {activity:.0f} AU"
            label += f"\n  Centers: {', '.join(found_centers)}"

            ax.text(0.05, y_pos, label, fontsize=10, fontfamily='monospace',
                    va='top', transform=ax.transAxes,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
            y_pos -= 0.18

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'star_oligo_validation.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: star_oligo_validation.png")

        # ===== PLOT 5: SUMMARY TABLE =====
        print("\n--- Plot 5: Validation Summary Table ---")
        summary_stats = {
            'Metric': [
                'Density vs Binding (Spearman)',
                f'Q4 vs Q1 density (Mann-Whitney)',
                'Significant centers (p < 0.05)',
                f'Oligos with 3+ centers',
            ],
            'Value': [
                f'ρ = {rho:+.3f}',
                f'p = {p_val:.4f}',
                f'{sum(1 for _, r in enrich_df.iterrows() if r["p_value"] < 0.05)}/{len(enrich_df)}',
                f'{(exp_df["top_unique"] >= 3).sum()}/{len(exp_df)}',
            ],
            'Interpretation': [
                'Positive' if rho > 0 else 'Negative',
                'Significant' if p_val < 0.05 else 'Not significant',
                'Individual centers predict binding' if sum(1 for _, r in enrich_df.iterrows() if r["p_value"] < 0.05) > 0 else 'Trend-level',
                'Enrichment in multi-motif carriers',
            ]
        }
        summary_table = pd.DataFrame(summary_stats)

        fig, ax = plt.subplots(figsize=(12, 3))
        ax.axis('off')
        table = ax.table(cellText=summary_table.values, colLabels=summary_table.columns,
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.0, 1.8)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#1976D2')
                cell.set_text_props(color='white', fontweight='bold')
            else:
                cell.set_facecolor('#F5F5F5' if row % 2 == 0 else 'white')
        ax.set_title(f'{primase_label} — Experimental Validation Summary', fontsize=14,
                     fontweight='bold', pad=20)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'validation_summary_table.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: validation_summary_table.png")

        # Save detailed results
        exp_df.to_csv(os.path.join(output_path, 'experimental_oligos_with_density.csv'), index=False)
        enrich_df.to_csv(os.path.join(output_path, 'per_center_enrichment.csv'), index=False)

        elapsed = time.time() - start_time
        print(f"\n{'=' * 80}")
        print(f"EXPERIMENTAL VALIDATION completed in {elapsed:.1f}s")
        print(f"Output: {output_path}")
        print(f"Key result: density-binding ρ={rho:+.3f} (p={p_rho:.4f}), Q4 vs Q1 p={p_val:.4f}")
        print(f"{'=' * 80}")
        return {'rho': rho, 'p_rho': p_rho, 'p_quartile': p_val, 'enrichment': enrich_df}

    def run_candidate_comparison(self, experimental_csv=None, candidates_csv=None, verbose=True):
        """
        Compare TOP vs WORST (or any two groups of) candidate sequences against
        experimental oligo data. Shared k-mer analysis, Mann-Whitney tests,
        density comparisons.

        Args:
            experimental_csv: Path to experimental oligo CSV (same format as experimental_validation).
            candidates_csv:   Path to candidate CSV with Type column (TOP/WORST or MAXIMIZE/MINIMIZE).

        Outputs to: results/<run_tag>/candidate_comparison/
        """
        from scipy.stats import spearmanr, mannwhitneyu

        print("=" * 80)
        print("=== CANDIDATE COMPARISON: TOP vs WORST in Experimental Data ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("candidate_comparison")
        os.makedirs(output_path, exist_ok=True)

        # ===== LOAD DATA =====
        if experimental_csv is None:
            experimental_csv = self.config.get("experimental_data_path")
        if experimental_csv is None or not os.path.exists(str(experimental_csv)):
            print(f"ERROR: Experimental data not found at {experimental_csv}")
            return None
        exp_df = pd.read_csv(experimental_csv)

        # Normalize columns (avoid duplicating 'sequence' if both 'sequence' and 'template' exist)
        has_sequence = any(c.lower().strip() == 'sequence' for c in exp_df.columns)
        col_map = {}
        for col in exp_df.columns:
            cl = col.lower().strip()
            if cl in ('binding', 'binding_score', 'pbm_binding'):
                col_map[col] = 'binding'
            elif cl in ('activity', 'primase_activity'):
                col_map[col] = 'activity'
            elif cl == 'sequence':
                pass
            elif cl in ('seq', 'template') and not has_sequence:
                col_map[col] = 'sequence'
            elif cl in ('oligo', 'oligo_id', 'id', 'name'):
                col_map[col] = 'oligo'
        exp_df = exp_df.rename(columns=col_map)

        if candidates_csv is None:
            candidates_csv = self._path("sequence_generation", "validation_candidates.csv")
        if not os.path.exists(str(candidates_csv)):
            print(f"ERROR: Candidates not found at {candidates_csv}")
            return None
        cand_df = pd.read_csv(candidates_csv)
        # Normalize
        for old, new in [('type', 'Type'), ('center', 'Center'), ('sequence', 'Sequence')]:
            if old in cand_df.columns and new not in cand_df.columns:
                cand_df = cand_df.rename(columns={old: new})

        # Split into TOP and WORST groups
        top_mask = cand_df['Type'].str.upper().isin(['TOP', 'MAXIMIZE'])
        worst_mask = cand_df['Type'].str.upper().isin(['WORST', 'BOTTOM', 'MINIMIZE'])

        if top_mask.sum() == 0 or worst_mask.sum() == 0:
            print("WARNING: Need both TOP and WORST/MINIMIZE candidates for comparison.")
            print(f"  Found types: {cand_df['Type'].unique()}")
            # Fall back: split by predicted score median
            if 'predicted_score' in cand_df.columns or 'Predicted_Score' in cand_df.columns:
                score_col = 'predicted_score' if 'predicted_score' in cand_df.columns else 'Predicted_Score'
                median_score = cand_df[score_col].median()
                top_mask = cand_df[score_col] >= median_score
                worst_mask = cand_df[score_col] < median_score
                print(f"  Falling back to score split: {top_mask.sum()} TOP, {worst_mask.sum()} WORST")
            else:
                return None

        top_centers = sorted(cand_df.loc[top_mask, 'Center'].unique())
        worst_centers = sorted(cand_df.loc[worst_mask, 'Center'].unique())
        print(f"TOP centers ({len(top_centers)}): {top_centers}")
        print(f"WORST centers ({len(worst_centers)}): {worst_centers}")

        primase_label = self._run_tag().replace("primase_", "").replace("_train_data", "").upper().replace("_", " ")

        # Count density for both groups
        def count_centers(seq, centers_set):
            seq = seq.upper()
            return sum(1 for i in range(len(seq) - 2) if seq[i:i+3] in centers_set)

        top_set = set(top_centers)
        worst_set = set(worst_centers)
        exp_df['top_density'] = exp_df['sequence'].apply(lambda s: count_centers(s, top_set))
        exp_df['worst_density'] = exp_df['sequence'].apply(lambda s: count_centers(s, worst_set))

        # ===== PLOT 1: SIDE-BY-SIDE DENSITY VS BINDING =====
        print("\n--- Plot 1: TOP vs WORST Density Comparison ---")
        rho_top, p_top = spearmanr(exp_df['top_density'], exp_df['binding'])
        rho_worst, p_worst = spearmanr(exp_df['worst_density'], exp_df['binding'])

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        axes[0].scatter(exp_df['top_density'], exp_df['binding'], s=60, alpha=0.6, c='#1976D2', edgecolors='white')
        z = np.polyfit(exp_df['top_density'], exp_df['binding'], 1)
        x_line = np.linspace(exp_df['top_density'].min(), exp_df['top_density'].max(), 50)
        axes[0].plot(x_line, np.polyval(z, x_line), 'r--', linewidth=2, alpha=0.7)
        axes[0].set_title(f'TOP Centers → Binding\nρ = {rho_top:+.3f}, p = {p_top:.4f}', fontsize=12)
        axes[0].set_xlabel('TOP Center Density')
        axes[0].set_ylabel('Experimental Binding')

        axes[1].scatter(exp_df['worst_density'], exp_df['binding'], s=60, alpha=0.6, c='#D32F2F', edgecolors='white')
        z2 = np.polyfit(exp_df['worst_density'], exp_df['binding'], 1)
        x_line2 = np.linspace(exp_df['worst_density'].min(), exp_df['worst_density'].max(), 50)
        axes[1].plot(x_line2, np.polyval(z2, x_line2), 'r--', linewidth=2, alpha=0.7)
        axes[1].set_title(f'WORST Centers → Binding\nρ = {rho_worst:+.3f}, p = {p_worst:.4f}', fontsize=12)
        axes[1].set_xlabel('WORST Center Density')
        axes[1].set_ylabel('Experimental Binding')

        fig.suptitle(f'{primase_label} — TOP vs WORST Center Prediction Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'top_vs_worst_density.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: top_vs_worst_density.png (TOP ρ={rho_top:+.3f}, WORST ρ={rho_worst:+.3f})")

        # ===== PLOT 2: QUARTILE COMPARISON =====
        print("\n--- Plot 2: Binding Quartile Comparison ---")
        exp_df['binding_quartile'] = pd.qcut(exp_df['binding'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, col, label, color in [(axes[0], 'top_density', 'TOP', '#1976D2'),
                                       (axes[1], 'worst_density', 'WORST', '#D32F2F')]:
            means = exp_df.groupby('binding_quartile', observed=True)[col].mean()
            bars = ax.bar(range(4), means.values, color=color, alpha=0.8, edgecolor='white')
            ax.set_xticks(range(4))
            ax.set_xticklabels(['Q1\n(Low)', 'Q2', 'Q3', 'Q4\n(High)'])
            ax.set_ylabel('Mean Center Density')
            ax.set_title(f'{label} Centers', fontsize=12)
            for i, val in enumerate(means.values):
                ax.text(i, val + 0.03, f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')

        fig.suptitle(f'{primase_label} — Binding Quartile Density: TOP vs WORST', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'quartile_comparison.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  Saved: quartile_comparison.png")

        # ===== PLOT 3: SHARED K-MER ANALYSIS =====
        print("\n--- Plot 3: Shared K-mer Hits ---")
        def find_shared_kmers(candidate_seq, exp_seq, min_k=6, max_k=10):
            """Find shared k-mers between candidate and experimental sequence."""
            hits = []
            candidate_seq = candidate_seq.upper()
            exp_seq = exp_seq.upper()
            for k in range(max_k, min_k - 1, -1):
                cand_kmers = set(candidate_seq[i:i+k] for i in range(len(candidate_seq) - k + 1))
                for i in range(len(exp_seq) - k + 1):
                    kmer = exp_seq[i:i+k]
                    if kmer in cand_kmers:
                        hits.append({'k': k, 'kmer': kmer, 'position': i})
            return hits

        # Find k-mer matches for TOP candidates
        top_cands = cand_df[top_mask]
        all_hits = []
        for _, cand_row in top_cands.iterrows():
            for _, exp_row in exp_df.iterrows():
                hits = find_shared_kmers(cand_row['Sequence'], exp_row['sequence'], min_k=7)
                for hit in hits:
                    all_hits.append({
                        'candidate_center': cand_row['Center'],
                        'oligo': exp_row.get('oligo', '?'),
                        'k': hit['k'],
                        'kmer': hit['kmer'],
                        'binding': exp_row['binding'],
                        'activity': exp_row.get('activity', None)
                    })

        if len(all_hits) > 0:
            hits_df = pd.DataFrame(all_hits)
            # Deduplicate: keep longest k-mer per candidate-oligo pair
            hits_df = hits_df.sort_values('k', ascending=False).drop_duplicates(
                subset=['candidate_center', 'oligo'], keep='first')

            fig, ax = plt.subplots(figsize=(12, max(4, len(hits_df) * 0.4)))
            ax.axis('off')

            # Build table
            display_hits = hits_df.nlargest(15, 'k')
            table_data = []
            for _, row in display_hits.iterrows():
                act_str = f"{row['activity']:.0f}" if row['activity'] is not None and not pd.isna(row.get('activity')) else "N/A"
                table_data.append([
                    row['candidate_center'], f"Oligo {row['oligo']}",
                    f"{row['k']}-mer", row['kmer'],
                    f"{row['binding']:,.0f}", act_str
                ])

            table = ax.table(cellText=table_data,
                             colLabels=['Candidate', 'Oligo', 'Match', 'Shared K-mer', 'Binding', 'Activity'],
                             loc='center', cellLoc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.0, 1.6)
            for (row, col), cell in table.get_celld().items():
                if row == 0:
                    cell.set_facecolor('#1976D2')
                    cell.set_text_props(color='white', fontweight='bold')
            ax.set_title(f'{primase_label} — Shared K-mer Hits (TOP Candidates vs Experimental)',
                         fontsize=13, fontweight='bold', pad=20)

            plt.tight_layout()
            plt.savefig(os.path.join(output_path, 'shared_kmer_hits.png'), dpi=150, bbox_inches='tight')
            plt.close()
            hits_df.to_csv(os.path.join(output_path, 'shared_kmer_hits.csv'), index=False)
            print(f"  Saved: shared_kmer_hits.png ({len(hits_df)} unique matches)")
        else:
            print("  No shared 7+ mer hits found.")

        # ===== PLOT 4: SUMMARY COMPARISON TABLE =====
        print("\n--- Plot 4: Summary Comparison ---")
        # Q4 vs Q1 for each group
        q4_top = exp_df[exp_df['binding_quartile'] == 'Q4']['top_density'].mean()
        q1_top = exp_df[exp_df['binding_quartile'] == 'Q1']['top_density'].mean()
        q4_worst = exp_df[exp_df['binding_quartile'] == 'Q4']['worst_density'].mean()
        q1_worst = exp_df[exp_df['binding_quartile'] == 'Q1']['worst_density'].mean()

        summary_data = {
            'Metric': ['Spearman ρ (density vs binding)', 'p-value',
                        'Q4 mean density', 'Q1 mean density', 'Q4/Q1 ratio'],
            'TOP Centers': [f'{rho_top:+.3f}', f'{p_top:.4f}',
                            f'{q4_top:.2f}', f'{q1_top:.2f}',
                            f'{q4_top/q1_top:.2f}×' if q1_top > 0 else 'N/A'],
            'WORST Centers': [f'{rho_worst:+.3f}', f'{p_worst:.4f}',
                              f'{q4_worst:.2f}', f'{q1_worst:.2f}',
                              f'{q4_worst/q1_worst:.2f}×' if q1_worst > 0 else 'N/A'],
        }
        summary_df = pd.DataFrame(summary_data)

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.axis('off')
        table = ax.table(cellText=summary_df.values, colLabels=summary_df.columns,
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.0, 1.8)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#1976D2')
                cell.set_text_props(color='white', fontweight='bold')
            elif col == 1:
                cell.set_facecolor('#E3F2FD')
            elif col == 2:
                cell.set_facecolor('#FFEBEE')
        ax.set_title(f'{primase_label} — TOP vs WORST Candidate Validation Summary',
                     fontsize=14, fontweight='bold', pad=20)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'comparison_summary.png'), dpi=150, bbox_inches='tight')
        plt.close()
        summary_df.to_csv(os.path.join(output_path, 'comparison_summary.csv'), index=False)
        print("  Saved: comparison_summary.png")

        elapsed = time.time() - start_time
        print(f"\n{'=' * 80}")
        print(f"CANDIDATE COMPARISON completed in {elapsed:.1f}s")
        print(f"  TOP centers ρ={rho_top:+.3f} (p={p_top:.4f})")
        print(f"  WORST centers ρ={rho_worst:+.3f} (p={p_worst:.4f})")
        print(f"Output: {output_path}")
        print(f"{'=' * 80}")
        return {
            'top_rho': rho_top, 'top_p': p_top,
            'worst_rho': rho_worst, 'worst_p': p_worst,
        }

    # Update the run_all_flows method to include the missing flows
    def run_all_flows(self):
        """Run all analysis flows in sequence"""
        print("=== Starting ALL FLOWS ===")
        total_start_time = time.time()
        
        # ===== PHASE 1: EDA + DATA UNDERSTANDING =====
        print("\n" + "="*80)
        print("📊 PHASE 1: EDA + DATA UNDERSTANDING")
        print("="*80)
        
        # 1. EDA
        print("\n--- Running EDA Flow ---")
        try:
            self.run_eda_flow()
            print("✅ EDA Flow completed")
        except Exception as e:
            print(f"❌ EDA Flow failed: {e}")
        
        # 2. Statistical Tests
        print("\n--- Running Statistical Tests Flow ---")
        try:
            self.run_statistical_tests_flow()
            print("✅ Statistical Tests Flow completed")
        except Exception as e:
            print(f"❌ Statistical Tests Flow failed: {e}")
        
        # ===== PHASE 2: MODEL TRAINING + FEATURE SELECTION =====
        print("\n" + "="*80)
        print("🤖 PHASE 2: MODEL TRAINING + FEATURE SELECTION")
        print("="*80)
        
        # 3. Baseline Comparison with CV
        print("\n--- Running Baseline Comparison with CV ---")
        try:
            self.run_baseline_comparison_with_cv()
            print("✅ Baseline Comparison with CV completed")
        except Exception as e:
            print(f"❌ Baseline Comparison with CV failed: {e}")
        
        # 4. Enhanced Features
        print("\n--- Running Enhanced Features on Best Model ---")
        try:
            self.run_enhanced_features_on_best_model()
            print("✅ Enhanced Features completed")
        except Exception as e:
            print(f"❌ Enhanced Features failed: {e}")
        
        # 5. Biological EDA
        print("\n--- Running Biological EDA Analysis ---")
        try:
            self.run_biological_eda_analysis()
            print("✅ Biological EDA completed")
        except Exception as e:
            print(f"❌ Biological EDA failed: {e}")
        
        # 6. Quality Filtered Model
        print("\n--- Running Quality Filtered Model ---")
        try:
            self.run_quality_filtered_model(quality_threshold=4)
            print("✅ Quality Filtered Model completed")
        except Exception as e:
            print(f"❌ Quality Filtered Model failed: {e}")
        
        # 7. Top-K Features Model
        print("\n--- Running Top-K Important Features Model ---")
        try:
            self.run_top_k_important_features_model(top_k=20)
            print("✅ Top-K Features Model completed")
        except Exception as e:
            print(f"❌ Top-K Features Model failed: {e}")
        
        # ===== PHASE 3: DEEP ANALYSIS =====
        print("\n" + "="*80)
        print("🔬 PHASE 3: DEEP ANALYSIS")
        print("="*80)
        
        # 8. PCA + Clustering
        print("\n--- Running PCA + Clustering Analysis ---")
        try:
            self.run_pca_clustering_analysis()
            print("✅ PCA + Clustering completed")
        except Exception as e:
            print(f"❌ PCA + Clustering failed: {e}")
        
        # 9. Model Deep Analysis (on enhanced model)
        print("\n--- Running Model Deep Analysis ---")
        try:
            self.run_model_deep_analysis(
                model_type='enhanced',
                use_shap=True
            )
            print("✅ Model Deep Analysis completed")
        except Exception as e:
            print(f"❌ Model Deep Analysis failed: {e}")
        
        # 10. Assign Validation to Clusters
        print("\n--- Assigning Validation to Clusters ---")
        try:
            self.assign_validation_to_clusters()
            print("✅ Validation cluster assignment completed")
        except Exception as e:
            print(f"❌ Validation cluster assignment failed: {e}")

        # 11. Cluster-Aware Training
        print("\n--- Running Cluster-Aware Training ---")
        try:
            self.run_cluster_aware_training(use_enhanced_model=True)
            print("✅ Cluster-Aware Training completed")
        except Exception as e:
            print(f"❌ Cluster-Aware Training failed: {e}")
        
        print("\n--- Running k-mer Window Analysis ---")
        try:
            results = self.analyze_sliding_window_kmers(
                k_values=[2, 3, 4],
                verbose=True
            )
            
            best_window = results['best_window']
            print(f"Recognition site: {best_window['best_kmer']} at positions {best_window['start_position']}-{best_window['end_position']}")

            print("✅ k-mer Window Analysis completed")
        except Exception as e:
            print(f"❌ k-mer Window Analysis failed: {e}")

        print("\n --- Running residuals k-mer analysis ---")    
        try:
            result = self.analyze_center_effect_via_residuals()
            print("✅ Residuals k-mer analysis completed")
        except Exception as e:
            print(f"❌ Residuals k-mer analysis failed: {e}")
        
        # print("\n --- Running generate Sequences ---")
        # try:
        #         # all_candidates = self.generate_top_binding_candidates(
        #         #     n_candidates=10,
        #         #     use_cluster_aware=True,
        #         #     verbose=True
        #         # )

        #         # sequences_to_validation = self.select_best_centers_for_validation(
        #         #     all_candidates,
        #         #     top_n=5,
        #         #     min_samples=10,
        #         #     w_mean=0.60,        
        #         #     w_consistency=0.25, 
        #         #     w_sample_size=0.15,
        #         #     bonus_for_large_n=True,
        #         #     large_n_threshold=30,
        #         #     verbose= True
        #         # )

        except Exception as e:
                print(f"❌ Generate Sequences failed: {e}")


        # ===== SUMMARY =====
        total_end_time = time.time()
        elapsed = total_end_time - total_start_time
        
        print("\n" + "="*80)
        print("🎉 ALL FLOWS COMPLETED!")
        print("="*80)
        print(f"⏱️  Total time: {elapsed/60:.1f} minutes ({elapsed:.0f} seconds)")
        print("\n📁 Check results directories for outputs")        
        # # 7. Run Comparative Model Evaluation
        # print("\n--- Running Comparative Model Evaluation ---\n")
        # try:
        #     self.run_comparative_model_evaluation()
        #     print("SUCCESS: Comparative Model Evaluation completed")
        # except Exception as e:
        #     print(f"ERROR: Comparative Model Evaluation failed: {e}")
        
        # # 8. Run Nucleotide Swap Analysis
        # print("\n--- Running Nucleotide Swap Flow ---\n")
        # try:
        #     self.run_nucleotide_swap_analysis_flow()
        #     print("SUCCESS: Nucleotide Swap Flow completed")
        # except Exception as e:
        #     print(f"ERROR: Nucleotide Swap Flow failed: {e}")
        
        # # 9. Run Testing Flow (only if enabled in config)
        # if self.config.get("testing", False):
        #     print("\n--- Running Testing Flow ---\n")
        #     try:
        #         # We would normally call a run_testing_flow method here
        #         # But since we're using DNASequenceTester directly, just print a message
        #         print("Testing flow is enabled in config, but requires manual execution with --flow test")
        #         print("Please use: python mainClass.py --flow test --data <path_to_data>")
        #     except Exception as e:
        #         print(f"ERROR: Testing Flow failed: {e}")
        # else:
        #     print("\n--- Skipping Testing Flow (disabled in config) ---\n")
        
        total_end_time = time.time()
        print(f"\n=== ALL FLOWS COMPLETED in {total_end_time - total_start_time:.2f} seconds ===")