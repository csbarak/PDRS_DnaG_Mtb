import os
import time
import yaml
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve, confusion_matrix
from scipy.stats import mannwhitneyu
import pandas as pd
import os
import traceback
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product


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
                self.train_data = pd.read_csv(tr_split)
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
        binding_threshold = self.config.get("binding_threshold", 0.3)
        print(f"DEBUG: Using binding threshold: {binding_threshold}")
        
        try:
            # Initialize with only the required parameters that EDA accepts
            eda = ExploratoryDataAnalysis(self.data, binding_threshold)
            print("SUCCESS: EDA class initialized")
            
            # # Run EDA functions
            # print("DEBUG: Generating basic statistics...")
            # eda.generate_basic_statistics()
            
            # print("DEBUG: Generating score distribution plot...")
            # eda.plot_score_distribution()
            
            # print("DEBUG: Generating nucleotide counts plot...")
            # eda.plot_nucleotide_counts()
            
            # print("DEBUG: Generating position-specific counts...")
            # eda.plot_position_specific_counts()
            # eda.plot_flank_boxplots_overall()
            # triplets = ["".join(p) for p in product("ATGC", repeat=3)]
            # for center in triplets:
            #     eda.plot_score_by_center_GTC_flank_GT_AG(center=center, flanks=("GT","AG"))
            #     eda.plot_flank_boxplots_for_center(id_column="ID", center=center)



            eda.flank_enrichment_test(id_column="ID", gt_threshold=0.3)
            # eda.aggregate_primase_center_flanks(min_count_per_cell=10)

            # print("DEBUG: Creating separate dataframes for high and low binding...")
            # low_score_data, high_score_data = eda.create_separate_dataframes()
            
            # # Run middle k-mer analysis
            # print("DEBUG: Analyzing middle k-mers in sequences...")
            # eda_config = self.config.get("eda", {})
            # kmer_size = eda_config.get("mid_kmer_size", 3)
            # top_n = eda_config.get("top_n_kmers", 20)
            # mid_kmer_output_path = self._path("eda", "mid_kmers")
            
            # try:
            #     kmer_stats = eda.analyze_mid_kmers(
            #         k=kmer_size,
            #         top_n=top_n,
            #         output_path=mid_kmer_output_path
            #     )
            #     print("SUCCESS: Middle k-mer analysis completed")
                
            #     # Add middle k-mer features to the data if requested
            #     if eda_config.get("add_mid_kmer_features", False):
            #         if not hasattr(self, 'feature_adder'):
            #             from src.preprocessing.AddingFeaturesClass import addingFeaturesToData
            #             self.feature_adder = addingFeaturesToData()
                    
            #         print("DEBUG: Adding middle k-mer features to data...")
            #         self.data_with_mid_kmers = self.feature_adder.generate_middle_kmers(
            #             self.data,
            #             k=kmer_size,
            #             sequence_column="Sequence"
            #         )
                    
            #         # Save the enhanced data
            #         mid_kmers_file = self._path("features", "data_with_mid_kmers.csv")
            #         self.data_with_mid_kmers.to_csv(mid_kmers_file, index=False)
            #         print(f"DEBUG: Data with middle k-mer features saved to {mid_kmers_file}")
            # except Exception as e:
            #     print(f"WARNING: Middle k-mer analysis failed: {e}")
            #     traceback.print_exc()
            
            # Save EDA results
            results_path = self._path("eda")
            print(f"DEBUG: Saving EDA results to {results_path}")
            eda.save_results(results_path)
            
            end_time = time.time()
            return eda
        except Exception as e:
            import traceback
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
    
    def run_baseline_flow(self):
        """Run baseline analysis flow (classification or regression)"""
        print("=== Starting baseline flow ===")
        start_time = time.time()

        # Get column names from config
        target_column = self.config.get("target_column", "F488 Median (Median)")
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
        self.train_data = train_data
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
        train_data = self.train_data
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
        if not hasattr(self, 'train_data') or self.train_data is None:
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

        # # Get sample sequences for analysis
        # n_samples = self.config.get("swap_analysis", {}).get("n_samples", 10)
        # print(f"DEBUG: Analyzing {n_samples} sample sequences")

        try:
            # Sample sequences from training data
            # sample_data = features_df.sample(n=min(n_samples, len(features_df)), 
            #                                 random_state=self.config.get("random_state", 42))

            # Run individual swap analysis
            print("DEBUG: Running individual swap analysis...")
            individual_results = swap_analyzer.analyze_individual_swaps(
                features_for_model,
                seq_column=self.train_data[sequence_column],
                score_column=self.train_data[target_column]
            )
            print("SUCCESS: Individual swap analysis completed.")

            # Run group swap analysis
            print("DEBUG: Running group swap analysis...")
            group_results = swap_analyzer.analyze_group_swaps(
                features_for_model,
                seq_column=self.train_data[sequence_column],
                score_column=self.train_data[target_column]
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
                import json
                with open(os.path.join(analyze_dir, "mid_kmer_significance.json"), 'w', encoding='utf-8') as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
            except Exception as _:
                pass

            # Plots: histogram by group with threshold line
            try:
                import matplotlib.pyplot as plt
                import seaborn as sns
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
            import traceback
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
                import json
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
                from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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
        import json as _json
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
                    _json.dump(meta, f, indent=4)
                print(f"Saved {m_type} model to {save_path}")
            except Exception as e:
                print(f"WARNING: Failed saving {m_type}: {e}")
        self.model = results[best_model_type]['model']
        self.model_metrics = results[best_model_type]['metrics']
        self.best_features_type = best_model_type
        best_model_path = os.path.join(models_dir, 'best_model.json')
        self.model.save_model(best_model_path)
        with open(os.path.join(models_dir,'best_model_info.json'),'w') as f:
            _json.dump({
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
                import json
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


        #     # Analyze feature correlations
        #     print("DEBUG: Analyzing feature correlations...")

        #     correlation_matrix = self.X_train_full.corr()
            
        #     # Plot correlation heatmap
        #     plt.figure(figsize=(20, 16))
        #     mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        #     sns.heatmap(correlation_matrix, mask=mask, annot=False, cmap='coolwarm', center=0)
        #     plt.title('Feature Correlation Matrix')
        #     plt.tight_layout()
            
        #     # Save correlation plot
        #     corr_path = os.path.join(self.config.get("results_path", "results"), "features", "correlation_matrix.png")
        #     plt.savefig(corr_path, dpi=300, bbox_inches='tight')
        #     plt.close()
        #     print(f"DEBUG: Saved correlation matrix to {corr_path}")
            
        #     # Analyze feature variance
        #     print("DEBUG: Analyzing feature variance...")
        #     feature_variance = self.X_train_full.var().sort_values(ascending=False)
            
        #     # Plot top variance features
        #     plt.figure(figsize=(12, 8))
        #     feature_variance.head(20).plot(kind='bar')
        #     plt.title('Top 20 Features by Variance')
        #     plt.xlabel('Features')
        #     plt.ylabel('Variance')
        #     plt.xticks(rotation=45, ha='right')
        #     plt.tight_layout()
            
        #     # Save variance plot
        #     var_path = os.path.join(self.config.get("results_path", "results"), "features", "feature_variance.png")
        #     plt.savefig(var_path, dpi=300, bbox_inches='tight')
        #     plt.close()
        #     print(f"DEBUG: Saved feature variance plot to {var_path}")
            
        #     # Analyze feature importance using trained model (if available)
        #     if hasattr(self, 'model') and self.model is not None:
        #         print("DEBUG: Analyzing feature importance from trained model...")
                
        #         # Get feature importance from the model
        #         if hasattr(self, 'X_train_selected'):
        #             feature_names = self.X_train_selected.columns
        #             feature_importance = self.model.feature_importances_
        #         else:
        #             feature_names = self.X_train_full.columns
        #             # Train a quick model if needed
        #             temp_model = xgb.XGBRegressor(n_estimators=50, random_state=42)
        #             temp_model.fit(self.X_train_full, self.y_train)
        #             feature_importance = temp_model.feature_importances_
                
        #         # Create feature importance dataframe
        #         importance_df = pd.DataFrame({
        #             'feature': feature_names,
        #             'importance': feature_importance
        #         }).sort_values('importance', ascending=False)
                
        #         # Plot feature importance
        #         plt.figure(figsize=(12, 10))
        #         importance_df.head(20).plot(x='feature', y='importance', kind='bar')
        #         plt.title('Top 20 Feature Importance (XGBoost)')
        #         plt.xlabel('Features')
        #         plt.ylabel('Importance')
        #         plt.xticks(rotation=45, ha='right')
        #         plt.tight_layout()
                
        #         # Save importance plot
        #         imp_path = os.path.join(self.config.get("results_path", "results"), "features", "model_feature_importance.png")
        #         plt.savefig(imp_path, dpi=300, bbox_inches='tight')
        #         plt.close()
        #         print(f"DEBUG: Saved feature importance plot to {imp_path}")
                
        #         # Save importance data
        #         importance_df.to_csv(os.path.join(self.config.get("results_path", "results"), "features", "feature_importance.csv"), index=False)
            
        #     # Analyze k-mer patterns (if available)
        #     if hasattr(self, 'X_train_kmers') and self.X_train_kmers is not None:
        #         print("DEBUG: Analyzing k-mer patterns...")
                
        #         # Group k-mers by length
        #         kmer_analysis = {}
        #         for col in self.X_train_kmers.columns:
        #             k_len = len(col)
        #             if k_len not in kmer_analysis:
        #                 kmer_analysis[k_len] = []
        #             kmer_analysis[k_len].append({
        #                 'kmer': col,
        #                 'mean': self.X_train_kmers[col].mean(),
        #                 'std': self.X_train_kmers[col].std(),
        #                 'max': self.X_train_kmers[col].max()
        #             })
                
        #         # Save k-mer analysis
        #         for k_len, kmers in kmer_analysis.items():
        #             kmer_df = pd.DataFrame(kmers).sort_values('mean', ascending=False)
        #             kmer_df.to_csv(
        #                 os.path.join(self.config.get("results_path", "results"), "features", f"kmer_{k_len}_analysis.csv"), 
        #                 index=False
        #             )
        #             print(f"DEBUG: Saved {k_len}-mer analysis with {len(kmers)} k-mers")
            
        #     # Statistical analysis with target
        #     print("DEBUG: Performing statistical analysis with target variable...")
        #     statistical_tester = StatisticalTester()
            
        #     # Select a subset of features for statistical testing (to avoid too many tests)
        #     feature_subset = self.X_train_full.columns[:100]  # Limit to first 100 features
            
        #     statistical_results = []
        #     for feature in feature_subset:
        #         try:
        #             # Perform correlation test
        #             correlation, p_value = statistical_tester.calculate_correlation(
        #                 self.X_train_full[feature], 
        #                 self.y_train
        #             )
                    
        #             statistical_results.append({
        #                 'feature': feature,
        #                 'correlation': correlation,
        #                 'p_value': p_value,
        #                 'significant': p_value < 0.05
        #             })
        #         except Exception as e:
        #             print(f"DEBUG: Failed statistical test for {feature}: {e}")
            
        #     # Save statistical results
        #     if statistical_results:
        #         stats_df = pd.DataFrame(statistical_results).sort_values('correlation', key=abs, ascending=False)
        #         stats_df.to_csv(
        #             os.path.join(self.config.get("results_path", "results"), "features", "statistical_analysis.csv"), 
        #             index=False
        #         )
        #         print(f"DEBUG: Saved statistical analysis for {len(statistical_results)} features")
            
        #     end_time = time.time()
        #     print(f"SUCCESS: Feature analysis flow completed in {end_time - start_time:.2f} seconds")
            
        #     return {
        #         'correlation_matrix': correlation_matrix,
        #         'feature_variance': feature_variance,
        #         'statistical_results': statistical_results if statistical_results else None,
        #         'kmer_analysis': kmer_analysis if hasattr(self, 'X_train_kmers') else None
        #     }
            
       


            
    # Update the run_all_flows method to include the missing flows
    def run_all_flows(self):
        """Run all analysis flows in sequence"""
        print("=== Starting ALL FLOWS ===")
        total_start_time = time.time()
        
        # 1. Run EDA
        print("\n--- Running EDA Flow ---\n")
        try:
            self.run_eda_flow()

            print("SUCCESS: EDA Flow completed")
        except Exception as e:
            print(f"ERROR: EDA Flow failed: {e}")
            

        
        # 2. Run Baseline
        print("\n--- Running Baseline Flow ---\n")
        try:
            self.run_baseline_flow()
            print("SUCCESS: Baseline Flow completed")
        except Exception as e:
            print(f"ERROR: Baseline Flow failed: {e}")
        
        # 3. Run Feature Extraction
        print("\n--- Running Feature Extraction Flow ---\n")
        try:
            self.run_feature_extraction_flow()
            print("SUCCESS: Feature Extraction Flow completed")
        except Exception as e:
            print(f"ERROR: Feature Extraction Flow failed: {e}")
        
        # 4. Run Feature Analysis
        print("\n--- Running Feature Analysis Flow ---\n")
        try:
            self.run_analyze_features_flow()
            print("SUCCESS: Feature Analysis Flow completed")
        except Exception as e:
            print(f"ERROR: Feature Analysis Flow failed: {e}")
        
        # 5. Run Feature Selection
        print("\n--- Running Feature Selection Flow ---\n")
        try:
            self.run_feature_selection_flow()
            print("SUCCESS: Feature Selection Flow completed")
        except Exception as e:
            print(f"ERROR: Feature Selection Flow failed: {e}")
        
        # 6. Run Comparative Model Evaluation
        print("\n--- Running Comparative Model Evaluation ---\n")
        try:
            self.run_comparative_model_evaluation()
            print("SUCCESS: Comparative Model Evaluation completed")
        except Exception as e:
            print(f"ERROR: Comparative Model Evaluation failed: {e}")
        
        # 7. Run Nucleotide Swap Analysis
        print("\n--- Running Nucleotide Swap Flow ---\n")
        try:
            self.run_nucleotide_swap_analysis_flow()
            print("SUCCESS: Nucleotide Swap Flow completed")
        except Exception as e:
            print(f"ERROR: Nucleotide Swap Flow failed: {e}")
        
        # 8. Run Testing Flow (only if enabled in config)
        if self.config.get("testing", False):
            print("\n--- Running Testing Flow ---\n")
            try:
                # We would normally call a run_testing_flow method here
                # But since we're using DNASequenceTester directly, just print a message
                print("Testing flow is enabled in config, but requires manual execution with --flow test")
                print("Please use: python mainClass.py --flow test --data <path_to_data>")
            except Exception as e:
                print(f"ERROR: Testing Flow failed: {e}")
        else:
            print("\n--- Skipping Testing Flow (disabled in config) ---\n")
        
        total_end_time = time.time()
        print(f"\n=== ALL FLOWS COMPLETED in {total_end_time - total_start_time:.2f} seconds ===")