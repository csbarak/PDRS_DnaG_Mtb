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
from collections import Counter
from itertools import product
from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.metrics import (mean_squared_error, r2_score, mean_absolute_error, 
                            accuracy_score, f1_score, precision_recall_fscore_support, 
                            roc_auc_score, roc_curve, confusion_matrix, make_scorer)
from sklearn.linear_model import LinearRegression, ridge_regression
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, ttest_1samp
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from matplotlib.patches import Ellipse
from matplotlib.colors import LogNorm
from scipy.stats import chi2
from scipy.stats import kendalltau
from sklearn.model_selection import train_test_split
from scipy import stats
from collections import Counter
import xgboost as xgb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.pipeline import Pipeline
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
        
        from itertools import product
        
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
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
        from sklearn.decomposition import PCA
        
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
            
            pca_analyzer = PCAAnalyzer(kmer_results, scores, n_components=10)
            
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
                
                from sklearn.cluster import KMeans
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
            from sklearn.cluster import KMeans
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
            import traceback
            traceback.print_exc()
            return None

    def _plot_method_comparison_optimized(self, comparison_df, results, scores, output_path):
        """
        Plot comparison - FOCUS ON SEPARATION!
        """
        import matplotlib.pyplot as plt
        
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
        ax5.grid(True, alpha=0.3)
        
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
        ax6.grid(True, alpha=0.3)
        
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
        import matplotlib.pyplot as plt
        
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
            ax.grid(True, alpha=0.3, axis='y', linestyle='--')
            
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
        import matplotlib.pyplot as plt
        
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
        ax.grid(True, alpha=0.3, axis='y')
        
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
        from matplotlib.patches import Ellipse
        from matplotlib.colors import PowerNorm
        from scipy.stats import chi2
        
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
            
            # Model configurations with proper regularization
            models_config = [
                ("Linear Regression", "Structural", Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', Ridge(alpha=1.0))
            ]), X_train_struct_filtered, X_val_struct_filtered),
                ("Linear Regression", "Statistical", Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', Ridge(alpha=1.0))
            ]), X_train_stats_filtered, X_val_stats_filtered),
                ("XGBoost", "Structural", xgb.XGBRegressor(
                    n_estimators=100,
                    max_depth=3,              # Limit tree depth to prevent overfitting
                    learning_rate=0.1,        # Moderate learning rate
                    min_child_weight=5,       # Regularization parameter,
                    subsample=0.8,            # Row sampling
                    colsample_bytree=0.8,     # Feature sampling
                    gamma=0.1,                # Min loss reduction for split
                    reg_alpha=0.1,            # L1 regularization
                    reg_lambda=1.0,           # L2 regularization
                    random_state=42,
                    early_stopping_rounds=10
                ), X_train_struct_filtered, X_val_struct_filtered),
                ("XGBoost", "Statistical", xgb.XGBRegressor(
                    n_estimators=100,
                    max_depth=3,              # Limit tree depth to prevent overfitting
                    learning_rate=0.1,        # Moderate learning rate
                    min_child_weight=5,       # Regularization parameter
                    subsample=0.8,            # Row sampling
                    colsample_bytree=0.8,     # Feature sampling
                    gamma=0.1,                # Min loss reduction for split
                    reg_alpha=0.1,            # L1 regularization
                    reg_lambda=1.0,           # L2 regularization
                    random_state=42,
                    early_stopping_rounds=10
                ), X_train_stats_filtered, X_val_stats_filtered),
            ]
            
            for model_name, feature_type, model, X_train, X_val in models_config:
                print(f"\n{'='*60}")
                print(f"Training {model_name} on {feature_type} features...")
                print(f"{'='*60}")
                
                # Train model with early stopping for XGBoost
                if model_name == "XGBoost":
                    print("DEBUG: Training with early stopping validation...")
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_val, y_val)],
                        verbose=False
                    )
                    print(f"DEBUG: Best iteration: {model.best_iteration}")
                else:
                    model.fit(X_train, y_train)
                
                # Make predictions
                y_train_pred = model.predict(X_train)
                y_val_pred = model.predict(X_val)
                
                # Calculate metrics
                train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
                train_r2 = r2_score(y_train, y_train_pred)
                train_mae = mean_absolute_error(y_train, y_train_pred)
                
                val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
                val_r2 = r2_score(y_val, y_val_pred)
                val_mae = mean_absolute_error(y_val, y_val_pred)
                
                # Calculate overfitting metrics
                r2_gap = train_r2 - val_r2
                rmse_ratio = val_rmse / train_rmse
                
                print(f"\n📊 METRICS:")
                print(f"  Train - RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}, MAE: {train_mae:.4f}")
                print(f"  Val   - RMSE: {val_rmse:.4f}, R²: {val_r2:.4f}, MAE: {val_mae:.4f}")
                print(f"\n🔍 OVERFITTING ANALYSIS:")
                print(f"  R² Gap (Train - Val): {r2_gap:.4f} {'⚠️ HIGH OVERFITTING!' if r2_gap > 0.15 else '✓ OK' if r2_gap < 0.05 else '⚠️ Moderate'}")
                print(f"  RMSE Ratio (Val/Train): {rmse_ratio:.4f} {'⚠️ OVERFITTING!' if rmse_ratio > 1.15 else '✓ OK'}")
                
                results.append({
                    'model': model_name,
                    'features': feature_type,
                    'train_rmse': train_rmse,
                    'train_r2': train_r2,
                    'train_mae': train_mae,
                    'val_rmse': val_rmse,
                    'val_r2': val_r2,
                    'val_mae': val_mae,
                    'r2_gap': r2_gap,
                    'rmse_ratio': rmse_ratio,
                    'overfitting_status': 'High' if r2_gap > 0.15 else 'Moderate' if r2_gap > 0.05 else 'Low'
                })
                
                model_filename = f"model_{model_name.replace(' ', '_')}_{feature_type}.pkl"
                model_path = os.path.join(output_path, model_filename)
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                print(f"✓ Saved model: {model_filename}")
                
                # Store trained model
                trained_models[f"{model_name}_{feature_type}"] = model
                
                # Save predictions
                pred_df = pd.DataFrame({
                    'y_true': y_val,
                    'y_pred': y_val_pred
                })
                pred_df.to_csv(os.path.join(output_path, f"predictions_{model_name.replace(' ', '_')}_{feature_type}.csv"), index=False)
            
            # ===== FEATURE IMPORTANCE (ALL MODELS) =====
            print("\n" + "="*80)
            print("=== EXTRACTING FEATURE IMPORTANCE FOR ALL MODELS ===")
            print("="*80)
            
            fig, axes = plt.subplots(2, 2, figsize=(22, 18))
            
            for idx, (model_name, feature_type, model, X_train, X_val) in enumerate(models_config):
                print(f"\n{'='*60}")
                print(f"Feature Importance: {model_name} - {feature_type}")
                print(f"{'='*60}")
                
                # Get feature importance based on model type
                if model_name == "Linear Regression":
                    if hasattr(model, 'named_steps'):
                        importance = np.abs(model.named_steps['ridge'].coef_)
                    else:
                        importance = np.abs(model.coef_)
                    print("DEBUG: Extracted importance from Linear Regression coefficients")
                else:  # XGBoost
                    # For XGBoost: use built-in feature_importances_
                    importance = model.feature_importances_
                    print("DEBUG: Extracted importance from XGBoost feature_importances_")
                
                # Create importance DataFrame
                importance_df = pd.DataFrame({
                    'feature': X_train.columns,
                    'importance': importance
                }).sort_values('importance', ascending=False)
                
                # Save to CSV
                importance_file = os.path.join(output_path, f"feature_importance_{model_name.replace(' ', '_')}_{feature_type}.csv")
                importance_df.to_csv(importance_file, index=False)
                print(f"SUCCESS: Saved to {importance_file}")
                
                # Print top 10 features
                print(f"\n🎯 TOP 10 IMPORTANT FEATURES:")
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
                ax.grid(axis='x', alpha=0.3, linestyle='--')
                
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
            print(f"  {best_model['model']} with {best_model['features']} features")
            print(f"  Validation R²: {best_model['val_r2']:.4f}")
            print(f"  Validation RMSE: {best_model['val_rmse']:.4f}")
            print(f"  Overfitting: {best_model['overfitting_status']}")
            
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
                ax.grid(axis='y', alpha=0.3)
                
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
                    ax.grid(axis='x', alpha=0.3)
            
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
        
        import pickle  # ✅ הוספה!
        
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
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
            
            # Scoring metrics
            scoring = {
                'r2': 'r2',
                'rmse': make_scorer(lambda y, yp: -np.sqrt(mean_squared_error(y, yp))),
                'mae': 'neg_mean_absolute_error'
            }
            
            # Model configurations
            models_config = [
                ("Linear Regression", "Structural", Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', Ridge(alpha=1.0))
            ]), X_train_struct_filtered, X_val_struct_filtered),
                ("Linear Regression", "Statistical", Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', Ridge(alpha=1.0))
            ]), X_train_stats_filtered, X_val_stats_filtered),
                ("Linear Regression", "Combined", Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', Ridge(alpha=1.0))
            ]), X_train_combined_filtered, X_val_combined_filtered),
                ("XGBoost", "Structural", xgb.XGBRegressor(
                    n_estimators=100, max_depth=3, learning_rate=0.1,
                    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                    gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, random_state=42
                ), X_train_struct_filtered, X_val_struct_filtered),
                ("XGBoost", "Statistical", xgb.XGBRegressor(
                    n_estimators=100, max_depth=3, learning_rate=0.1,
                    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                    gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, random_state=42
                ), X_train_stats_filtered, X_val_stats_filtered),
                ("XGBoost", "Combined", xgb.XGBRegressor(
                    n_estimators=100, max_depth=3, learning_rate=0.1,
                    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                    gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, random_state=42
                ), X_train_combined_filtered, X_val_combined_filtered),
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
                if model_name == "XGBoost":
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_val, y_val)],
                        verbose=False
                    )
                else:
                    model.fit(X_train, y_train)
                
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
            
            # Find best model by CV R²
            best_cv_idx = 0
            best_r2 = -1
            for idx, (model_name, feature_type, model, X_train, X_val) in enumerate(models_config):
                # Calculate CV R² for this model
                cv_scores = cross_validate(
                    model, X_train, y_train,
                    cv=cv,
                    scoring={'r2': 'r2'},
                    return_train_score=False
                )
                mean_r2 = cv_scores['test_r2'].mean()
                
                if mean_r2 > best_r2:
                    best_r2 = mean_r2
                    best_cv_idx = idx
            
            # Extract best model info
            best_model_name, best_feature_type, best_model, best_X_train, best_X_val = models_config[best_cv_idx]
            
            print(f"\n🏆 BEST MODEL BY CV R²:")
            print(f"   {best_model_name} - {best_feature_type}")
            print(f"   CV R²: {best_r2:.4f}")
            print(f"{'='*60}")
            
            # Get feature importance based on model type
            if best_model_name == "Linear Regression":
                if hasattr(best_model, 'named_steps'):
                    importance = np.abs(best_model.named_steps['ridge'].coef_)
                else:
                    importance = np.abs(best_model.coef_)
                print("DEBUG: Extracted importance from Linear Regression coefficients")
            else:  # XGBoost
                importance = best_model.feature_importances_
                print("DEBUG: Extracted importance from XGBoost feature_importances_")
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature': best_X_train.columns,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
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
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            ax.tick_params(axis='both', which='major', labelsize=13)
            
            for i, (feat, imp) in enumerate(zip(top_features['feature'], top_features['importance'])):
                ax.text(imp, i, f' {imp:.4f}', va='center', fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            importance_plot_file = os.path.join(output_path, "feature_importance_best_model.svg")
            plt.savefig(importance_plot_file, format='svg', transparent=True, bbox_inches='tight')
            plt.close()
            print(f"\n✅ SUCCESS: Feature importance plot saved to:")
            print(f"   {importance_plot_file}")
            
            # Also save all models' importance to CSV (but no plot)
            print("\n" + "="*80)
            print("=== SAVING ALL MODELS' FEATURE IMPORTANCE (CSV only) ===")
            print("="*80)
            for idx, (model_name, feature_type, model, X_train, X_val) in enumerate(models_config):
                if model_name == "Linear Regression":
                    if hasattr(model, 'named_steps'):
                        importance = np.abs(model.named_steps['ridge'].coef_)
                    else:
                        importance = np.abs(model.coef_)
                else:
                    importance = model.feature_importances_
                
                importance_df = pd.DataFrame({
                    'feature': X_train.columns,
                    'importance': importance
                }).sort_values('importance', ascending=False)
                
                importance_file = os.path.join(output_path, f"feature_importance_{model_name.replace(' ', '_')}_{feature_type}.csv")
                importance_df.to_csv(importance_file, index=False)
                print(f"  ✓ Saved: {model_name} - {feature_type}")
            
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
            ax.grid(axis='y', alpha=0.3)
            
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
            ax.grid(axis='y', alpha=0.3)
            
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
                ax.grid(axis='y', alpha=0.3)
                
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
        
        from collections import Counter
        import numpy as np
        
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
        
        # # ===== 4. PURINE/PYRIMIDINE FEATURES (4 features) ===== ✨ NEW!
        # print("DEBUG: Calculating purine/pyrimidine features...")
        
        # # Purine (R) = A, G (larger, double ring)
        # # Pyrimidine (Y) = C, T (smaller, single ring)
        
        # # --- Overall composition (3 features) ---
        # features['purine_frac'] = sequences.apply(
        #     lambda s: (s.count('A') + s.count('G')) / len(s)
        # )
        # features['pyrimidine_frac'] = sequences.apply(
        #     lambda s: (s.count('C') + s.count('T')) / len(s)
        # )
        # features['purine_pyrimidine_ratio'] = features['purine_frac'] / (
        #     features['pyrimidine_frac'] + 1e-10
        # )
        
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
        
        # A-tracts (AA, TT) - important for DNA bending
        # features['AA_count'] = sequences.str.count('AA')
        # features['TT_count'] = sequences.str.count('TT')
        
        # # Stacking interactions (GG, CC)
        # features['GG_count'] = sequences.str.count('GG')
        # features['CC_count'] = sequences.str.count('CC')
        
        # # CpG islands
        # features['CG_count'] = sequences.str.count('CG')
        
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
            
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
            
            scoring = {
                'r2': 'r2',
                'rmse': make_scorer(lambda y, yp: -np.sqrt(mean_squared_error(y, yp))),
                'mae': 'neg_mean_absolute_error'
            }
            
            # Create model instance
            if best_model_name == "Linear Regression":
                model = Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', Ridge(alpha=1.0))
            ])
            else:  # XGBoost
                model = xgb.XGBRegressor(
                    n_estimators=100, max_depth=3, learning_rate=0.1,
                    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                    gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, random_state=42
                )
            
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
            if best_model_name == "XGBoost":
                model.fit(
                    X_train_combined, y_train,
                    eval_set=[(X_val_combined, y_val)],
                    verbose=False
                )
            else:
                model.fit(X_train_combined, y_train)
            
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
            
            if best_model_name == "Linear Regression":
                if hasattr(model, 'named_steps'):
                    importance = np.abs(model.named_steps['ridge'].coef_)
                else:
                    importance = np.abs(model.coef_)
            else:
                importance = model.feature_importances_
            
            importance_df = pd.DataFrame({
                'feature': X_train_combined.columns,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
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
            ax.grid(axis='x', alpha=0.3, linestyle='--')
            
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
            ax.grid(axis='y', alpha=0.3)
            
            # 2. RMSE Comparison
            ax = axes[0, 1]
            ax.bar(x - width/2, comparison_df['CV_Val_RMSE'], width, label='CV Val RMSE', alpha=0.8)
            ax.bar(x + width/2, comparison_df['Holdout_Val_RMSE'], width, label='Holdout Val RMSE', alpha=0.8)
            
            ax.set_ylabel('RMSE', fontweight='bold')
            ax.set_title('RMSE Comparison: Baseline vs. Enhanced', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(['Baseline', 'Enhanced'])
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            
            # 3. Feature Count Comparison
            ax = axes[1, 0]
            ax.bar(x, comparison_df['Features_Count'], alpha=0.7, color=['skyblue', 'lightcoral'])
            ax.set_ylabel('Number of Features', fontweight='bold')
            ax.set_title('Feature Count: Baseline vs. Enhanced', fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(['Baseline', 'Enhanced'])
            ax.grid(axis='y', alpha=0.3)
            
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
            ax.grid(axis='y', alpha=0.3)
            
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
            
            # XGBoost model
            model = xgb.XGBRegressor(
                n_estimators=100, max_depth=3, learning_rate=0.1,
                min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, random_state=42
            )
            
            # Cross-validation
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
            
            scoring = {
                'r2': 'r2',
                'rmse': make_scorer(lambda y, yp: -np.sqrt(mean_squared_error(y, yp))),
                'mae': 'neg_mean_absolute_error'
            }
            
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
            
            model.fit(
                X_train_quality, y_train,
                eval_set=[(X_val_quality, y_val)],
                verbose=False
            )
            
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
            ax.grid(axis='y', alpha=0.3)
            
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
            ax.grid(axis='x', alpha=0.3)
            
            # 4. Quality score distribution of selected features
            ax = axes[1, 1]
            quality_counts = high_quality_features['quality_score'].value_counts().sort_index()
            bars = ax.bar(quality_counts.index, quality_counts.values, 
                        color=plt.cm.RdYlGn(quality_counts.index / 5), alpha=0.8)
            
            ax.set_xlabel('Quality Score', fontweight='bold')
            ax.set_ylabel('Number of Features', fontweight='bold')
            ax.set_title(f'Distribution of Selected Features (>= {quality_threshold})', fontweight='bold')
            ax.set_xticks(range(6))
            ax.grid(axis='y', alpha=0.3)
            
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
            
            # XGBoost model
            model = xgb.XGBRegressor(
                n_estimators=100, max_depth=3, learning_rate=0.1,
                min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, random_state=42
            )
            
            # Cross-validation
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
            
            scoring = {
                'r2': 'r2',
                'rmse': make_scorer(lambda y, yp: -np.sqrt(mean_squared_error(y, yp))),
                'mae': 'neg_mean_absolute_error'
            }
            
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
            
            model.fit(
                X_train_topk, y_train,
                eval_set=[(X_val_topk, y_val)],
                verbose=False
            )
            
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
            ax.grid(axis='y', alpha=0.3)
            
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
            ax.grid(axis='x', alpha=0.3)
            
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
            ax.grid(axis='x', alpha=0.3)
            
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
            import pickle            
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
            import traceback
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
            import traceback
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
                    except:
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
        
        import matplotlib.pyplot as plt
        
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
            ax.grid(True, alpha=0.3, axis='y')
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
        from sklearn.metrics import r2_score, mean_squared_error
        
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
            bg_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                early_stopping_rounds=10
            )
            
            bg_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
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
            
            bg_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                early_stopping_rounds=10
            )
            
            bg_model.fit(
                X_train_split, y_train_split,
                eval_set=[(X_test_split, y_test_split)],
                verbose=False
            )
            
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
        ax1.grid(True, alpha=0.3, axis='x')
        ax1.invert_yaxis()

        # Plot 2: Residual distribution
        ax2 = axes[0, 1]
        ax2.hist(df['residual'], bins=50, color='coral', alpha=0.7, edgecolor='black')
        ax2.axvline(0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Residual', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax2.set_title(f'Residual Distribution (mean={df["residual"].mean():.4f})', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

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
        ax3.grid(True, alpha=0.3)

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
        ax4.grid(True, alpha=0.3)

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
            from collections import Counter
            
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
            
            import xgboost as xgb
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
                from collections import Counter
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
        ax.grid(True, alpha=0.3, axis='x')
        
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
        ax.grid(True, alpha=0.3, axis='y')
        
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
        import pandas as pd
        import os
        from itertools import product
        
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
        import numpy as np
        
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
            
            # Extract ALL unique 3-mers from control sequence
            # control_seq = "CCGACCCGTCCGTAATACAGAGGTAATTGTCACGGT"
            # control_3mers = set()
            # for i in range(len(control_seq) - 2):
            #     control_3mers.add(control_seq[i:i+3])
            # control_centers = sorted(list(control_3mers))
            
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
            ax1.grid(True, alpha=0.3, axis='y')
            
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
            ax2.grid(True, alpha=0.3, axis='x')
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
            ax3.grid(True, alpha=0.3, axis='y')
            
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
            import traceback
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
        import pandas as pd
        import numpy as np
        from scipy import stats
        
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
                    center_positions=(14, 17),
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