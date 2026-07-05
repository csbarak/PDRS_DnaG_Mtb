import argparse
import os
import xgboost as xgb
from src.core.PrimaseDataWorkflow import SequenceAnalysisManager
from src.core.TestingClass import DNASequenceTester
from src.utils import set_global_seeds, DEFAULT_SEED

def main():
    parser = argparse.ArgumentParser(description="DNA Sequence Analysis Manager")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Global random seed for reproducibility (default: 42)")
    parser.add_argument("--flow", 
                      nargs='+',  
                      choices=["eda", "stats", "pca_clustering", "model_analysis", "baseline",
                               "baseline_comp", "baseline_comp_withCV", "enhanced_best", "bio_eda",
                               "quality_features_training","top_k_important_features_training",
                               "assign_val_clusters", "cluster_training", "optuna_tuning", "advanced_eda",
                               "deep_eda", "robust_centers", "cluster_viz", "synthesis", "shape_eda", "shape_model", "select_tune", "feature_reduction", "model_comparison", "final_test", "improved_cluster",
                               "cluster_weighted", "cluster_id_feature", "cluster_diagnostics",
                               "features", "extract", "analyze", "compare", "select", "train",
                               "swaps", "test",'k-mer_window', "residuals", "generate_seq",
                               "center_validation", "feature_ranking", "experimental_validation",
                               "candidate_comparison", "genome_recognition_frequency",
                               "kmer_genome_distribution", "all"],
                      default= ["eda"],  
                      help="Flow(s) to run (can specify multiple)")
    parser.add_argument("--config", default="config/DNASequenceAnalysisConfiguration.yaml", help="Path to config file")
    parser.add_argument("--data", help="Path to data file (overrides config)")
    parser.add_argument("--val", help="Path to validation data file (overrides config)")
    parser.add_argument("--filter", help="Path to filter file for overlap checking (e.g., filtered_Oligo_Data.csv)")
    parser.add_argument("--model-type", choices=["auto", "regression", "classification"], 
                       help="Type of model to use (overrides config)")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    parser.add_argument("--val-only", action="store_true",
                        help="final_test flow: run train+val sanity only; do NOT load/evaluate the test split")
    parser.add_argument("--experimental-csv", help="Path to experimental oligo CSV (for experimental_validation / candidate_comparison)")
    parser.add_argument("--candidates-csv", help="Path to candidate sequences CSV (for experimental_validation / candidate_comparison)")
    parser.add_argument("--compare-config", help="Path to second primase config YAML (for center_validation cross-comparison)")
    parser.add_argument("--top-n", type=int, default=20, help="Number of top features to show (for feature_ranking, default=20)")
    parser.add_argument("--extreme-weight", type=float, default=2.0,
                        help="Sample weight multiplier for extreme clusters (cluster_weighted flow, default=2.0)")
    parser.add_argument("--n-extreme-per-side", type=int, default=1,
                        help="Number of clusters to count as 'extreme' on each end (cluster_weighted flow, default=1)")
    parser.add_argument("--cluster-encoding", choices=["onehot", "ordinal"], default="onehot",
                        help="How to encode cluster ID for cluster_id_feature flow (default=onehot)")
    args = parser.parse_args()

    # Reproducibility: seed all RNGs before any flow runs.
    seed = set_global_seeds(args.seed)
    print(f"INFO: Global random seed set to {seed} (override with --seed N)")

    # Print working directory for debugging
    print(f"DEBUG: Current working directory: {os.getcwd()}")
    print(f"DEBUG: Files in current directory: {os.listdir('.')}")
    
    # Check if config file exists
    config_path = args.config
    print(f"DEBUG: Looking for config file: {config_path}")
    
    if not os.path.exists(config_path):
        print(f"WARNING: Config file not found at {config_path}")
        print(f"DEBUG: Absolute path: {os.path.abspath(config_path)}")
        
        # Try to find config in alternative locations
        alt_paths = [
            "DNASequenceAnalysisConfiguration.yaml",
            "../config/DNASequenceAnalysisConfiguration.yaml",
            "../../config/DNASequenceAnalysisConfiguration.yaml"
        ]
        
        for alt_path in alt_paths:
            print(f"DEBUG: Trying alternative path: {alt_path}")
            if os.path.exists(alt_path):
                config_path = alt_path
                print(f"SUCCESS: Found config at alternative path: {alt_path}")
                break
        else:
            print("WARNING: No config file found, using default configuration")
    else:
        print(f"SUCCESS: Config file found at: {config_path}")
    
    # Initialize manager
    print(f"DEBUG: Initializing SequenceAnalysisManager with config: {config_path}")
    try:
        manager = SequenceAnalysisManager(config_path=config_path)
        print("SUCCESS: SequenceAnalysisManager initialized")
    except Exception as e:
        print(f"ERROR: Failed to initialize SequenceAnalysisManager: {e}")
        return
    
    # Override model type if specified
    if args.model_type:
        manager.config["model_type"] = args.model_type
        print(f"DEBUG: Model type overridden to: {args.model_type}")
    
    # Check data paths
    if args.data:
        data_path = args.data
        val_path = args.val
        print(f"DEBUG: Using command line data paths")
    else:
        data_path = manager.config.get("data_path")
        val_path = manager.config.get("val_data_path")
        print(f"DEBUG: Using config file data paths")
    
    # Verify data paths
    print(f"DEBUG: Training data path: {data_path}")
    if data_path:
        print(f"DEBUG:   - Absolute path: {os.path.abspath(data_path)}")
        print(f"DEBUG:   - Exists: {os.path.exists(data_path)}")
    
    if val_path:
        print(f"DEBUG: Validation data path: {val_path}")
        print(f"DEBUG:   - Absolute path: {os.path.abspath(val_path)}")
        print(f"DEBUG:   - Exists: {os.path.exists(val_path)}")
    
    # Load data
    print("DEBUG: Loading data...")
    try:
        if args.data:
            manager.load_data(data_path=args.data, val_path=args.val)
        else:
            manager.load_data()
        print("SUCCESS: Data loading completed")
    except Exception as e:
        print(f"ERROR: Data loading failed: {e}")
        return
    
    # Normalize flows to list
    flows_to_run = args.flow if isinstance(args.flow, list) else [args.flow]
    
    print(f"\n{'='*80}")
    print(f"DEBUG: Will run {len(flows_to_run)} flow(s): {', '.join(flows_to_run)}")
    print(f"{'='*80}\n")
    
    # Run flows in sequence
    for idx, flow in enumerate(flows_to_run, 1):
        print(f"\n{'='*80}")
        print(f">>> Running flow {idx}/{len(flows_to_run)}: {flow}")
        print(f"{'='*80}\n")
        
        try:
            if flow == "eda":
                result = manager.run_eda_flow()
            elif flow == "stats":
                result = manager.run_statistical_tests_flow()
            elif flow == "pca_clustering":
                result = manager.run_pca_clustering_analysis()
            elif flow == "model_analysis":
                result = manager.run_model_deep_analysis(model_type='enhanced')
            elif flow == "baseline":
                result = manager.run_baseline_flow()
            elif flow == "baseline_comp":
                result = manager.run_baseline_comparison_flow()
            elif flow == "baseline_comp_withCV":
                result = manager.run_baseline_comparison_with_cv()
            elif flow == "enhanced_best":
                result = manager.run_enhanced_features_on_best_model()
            elif flow == "bio_eda":
                result = manager.run_biological_eda_analysis()
            elif flow == "quality_features_training":
                result = manager.run_quality_filtered_model()
            elif flow == "top_k_important_features_training":
                result = manager.run_top_k_important_features_model()
            elif flow == "assign_val_clusters":
                result = manager.assign_validation_to_clusters()
            elif flow == "cluster_training":
                result = manager.run_cluster_aware_training(use_enhanced_model=True, temperature=1.0)
            elif flow == "optuna_tuning":
                result = manager.run_optuna_tuning(n_trials=100, feature_set='combined')
            elif flow == "advanced_eda":
                result = manager.run_advanced_eda()
            elif flow == "deep_eda":
                result = manager.run_deep_eda()
            elif flow == "robust_centers":
                result = manager.run_robust_centers_analysis()
            elif flow == "cluster_viz":
                result = manager.run_cluster_visualization()
            elif flow == "synthesis":
                result = manager.run_synthesis_analysis()
            elif flow == "shape_eda":
                result = manager.run_shape_feature_eda()
            elif flow == "shape_model":
                # Optuna best params from MT_500 tuning (trial 25/100)
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                }
                result = manager.run_shape_augmented_model(xgb_params=optuna_params)
            elif flow == "select_tune":
                result = manager.run_feature_selection_with_tuning(
                    top_n_values=[50, 100, 150],
                    n_trials=50,
                    use_gpu=True
                )
            elif flow == "feature_reduction":
                # Optuna best params from MT_500 tuning (trial 25/100)
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                }
                result = manager.run_feature_reduction_experiment(xgb_params=optuna_params)
            elif flow == "model_comparison":
                # Optuna best params from MT_500 tuning (trial 25/100)
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                }
                result = manager.run_model_comparison(xgb_params=optuna_params)
            elif flow == "final_test":
                # FINAL held-out test evaluation (run once) with the LOCKED Optuna params
                # (same params as model_comparison; trial 25/100 from MT_500 tuning)
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                }
                result = manager.run_final_test(xgb_params=optuna_params,
                                                eval_test=not getattr(args, 'val_only', False))
            elif flow == "improved_cluster":
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                }
                result = manager.run_improved_cluster_training(
                    xgb_params=optuna_params,
                    top_n_values=[50, 70, 100]
                )
            elif flow == "cluster_weighted":
                # Optuna best params (R^2=0.723 baseline)
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                    'objective': 'reg:squarederror', 'tree_method': 'hist',
                    'random_state': 42, 'n_jobs': -1,
                }
                # Extreme-cluster up-weighting: weight=2.0 on top-1 and bottom-1
                # clusters by mean binding (i.e., C4 and C0 in the paper).
                # Override --extreme-weight / --n-extreme-per-side from args if provided.
                ew = getattr(args, "extreme_weight", None) or 2.0
                ns = getattr(args, "n_extreme_per_side", None) or 1
                result = manager.run_cluster_weighted_training(
                    xgb_params=optuna_params,
                    extreme_weight=float(ew),
                    n_extreme_per_side=int(ns),
                    verbose=True,
                )
            elif flow == "cluster_id_feature":
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                    'objective': 'reg:squarederror', 'tree_method': 'hist',
                    'random_state': 42, 'n_jobs': -1,
                }
                encoding = getattr(args, "cluster_encoding", None) or "onehot"
                result = manager.run_cluster_id_feature_training(
                    xgb_params=optuna_params,
                    encoding=str(encoding),
                    verbose=True,
                )
            elif flow == "cluster_diagnostics":
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                    'objective': 'reg:squarederror', 'tree_method': 'hist',
                    'random_state': 42, 'n_jobs': -1,
                }
                result = manager.run_cluster_diagnostics(
                    xgb_params=optuna_params,
                    verbose=True,
                )
            elif flow == 'k-mer_window':
                results = manager.analyze_sliding_window_kmers(
                    k_values=[2, 3, 4],
                    verbose=True
                )

                # Access best window
                best_window = results['best_window']
                print(f"Recognition site: {best_window['best_kmer']} at positions {best_window['start_position']}-{best_window['end_position']}")
            elif flow == "residuals":
                # Step 1: Run residual analysis
                residual_results = manager.analyze_center_effect_via_residuals(
                    use_validation=True, 
                    verbose=True
                )

                # Step 2: Run rescue mutagenesis validation
                rescue_results = manager.validate_centers_by_rescue_mutagenesis(
                    residual_results=residual_results,
                    model=None,  # Will train a simple model
                    top_n_high=5,
                    top_n_low=5,
                    verbose=True
                )

            elif flow == "generate_seq":
                optuna_params = {
                    'n_estimators': 463, 'max_depth': 8, 'learning_rate': 0.067,
                    'min_child_weight': 8, 'gamma': 0.001,
                    'reg_alpha': 0.703, 'reg_lambda': 2.02,
                    'subsample': 0.785, 'colsample_bytree': 0.758,
                }
                result = manager.run_sequence_generation(
                    xgb_params=optuna_params,
                    n_episodes=20,
                    use_gpu=True
                )

            elif flow == "center_validation":
                result = manager.run_center_validation(
                    compare_config=args.compare_config,
                    verbose=True
                )
            elif flow == "feature_ranking":
                result = manager.run_feature_ranking(
                    top_n=args.top_n,
                    verbose=True
                )
            elif flow == "experimental_validation":
                result = manager.run_experimental_validation(
                    experimental_csv=args.experimental_csv,
                    candidates_csv=args.candidates_csv,
                    verbose=True
                )
            elif flow == "candidate_comparison":
                result = manager.run_candidate_comparison(
                    experimental_csv=args.experimental_csv,
                    candidates_csv=args.candidates_csv,
                    verbose=True
                )
            elif flow == "genome_recognition_frequency":
                result = manager.run_genome_recognition_frequency(verbose=True)
            elif flow == "kmer_genome_distribution":
                result = manager.run_kmer_genome_distribution(verbose=True)
            elif flow == "all":
                print("DEBUG: Running all flows in sequence")
                result = manager.run_all_flows()
            else:
                print(f"WARNING: Unknown flow '{flow}', skipping...")
                continue
            
            print(f"\n✅ SUCCESS: Flow '{flow}' completed successfully ({idx}/{len(flows_to_run)})")
            
        except Exception as e:
            import traceback
            print(f"\n❌ ERROR: Flow '{flow}' failed: {e}")
            print(f"TRACEBACK: {traceback.format_exc()}")
            print(f"\nContinuing with remaining flows...")
    
    print(f"\n{'='*80}")
    print(f"🎉 ALL FLOWS COMPLETED: {len(flows_to_run)} flow(s) processed")
    print(f"{'='*80}")
    
if __name__ == "__main__":
    main()