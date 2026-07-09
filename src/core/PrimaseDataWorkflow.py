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
from src.utils import configure_journal_style

# Import workflow mixins
from src.core.workflows.eda_workflows import EdaWorkflowsMixin
from src.core.workflows.feature_workflows import FeatureWorkflowsMixin
from src.core.workflows.model_workflows import ModelWorkflowsMixin
from src.core.workflows.sequence_workflows import SequenceWorkflowsMixin
from src.core.workflows.validation_workflows import ValidationWorkflowsMixin
from src.core.workflows.genome_frequency_workflows import GenomeFrequencyWorkflowsMixin

# Apply journal-quality plot style globally (Arial, no bold, A4-fit)
configure_journal_style()


class SequenceAnalysisManager(
    EdaWorkflowsMixin,
    FeatureWorkflowsMixin,
    ModelWorkflowsMixin,
    SequenceWorkflowsMixin,
    ValidationWorkflowsMixin,
    GenomeFrequencyWorkflowsMixin,
):
    """
    Manager class for coordinating DNA sequence analysis workflows.
    
    Core utility methods live here; domain-specific workflows are in mixins:
      - EdaWorkflowsMixin: EDA, statistical tests, synthesis analysis
      - FeatureWorkflowsMixin: feature extraction, selection, ranking
      - ModelWorkflowsMixin: model training, comparison, clustering
      - SequenceWorkflowsMixin: sequence generation, rescue mutagenesis
      - ValidationWorkflowsMixin: center & experimental validation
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