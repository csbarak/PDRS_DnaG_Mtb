import argparse
import os
import xgboost as xgb
from src.core.PrimaseDataWorkflow import SequenceAnalysisManager
from src.core.TestingClass import DNASequenceTester

def main():
    parser = argparse.ArgumentParser(description="DNA Sequence Analysis Manager")
    parser.add_argument("--flow", 
                      nargs='+',  
                      choices=["eda", "stats", "pca_clustering", "model_analysis", "baseline",
                               "baseline_comp", "baseline_comp_withCV", "enhanced_best", "bio_eda",
                               "quality_features_training","top_k_important_features_training",
                               "assign_val_clusters", "cluster_training", "optuna_tuning",
                               "features", "extract", "analyze", "compare", "select", "train",
                               "swaps", "test",'k-mer_window', "residuals", "generate_seq", "all"], 
                      default= ["eda"],  
                      help="Flow(s) to run (can specify multiple)")
    parser.add_argument("--config", default="config/DNASequenceAnalysisConfiguration.yaml", help="Path to config file")
    parser.add_argument("--data", help="Path to data file (overrides config)")
    parser.add_argument("--val", help="Path to validation data file (overrides config)")
    parser.add_argument("--filter", help="Path to filter file for overlap checking (e.g., filtered_Oligo_Data.csv)")
    parser.add_argument("--model-type", choices=["auto", "regression", "classification"], 
                       help="Type of model to use (overrides config)")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    args = parser.parse_args()
    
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

            # elif flow == "generate_seq":
            #     all_candidates = manager.generate_top_binding_candidates(
            #         n_candidates=10,
            #         use_cluster_aware=True,
            #         verbose=True
            #     )

            #     # sequences_to_validation = manager.select_best_centers_for_validation(
            #     #     all_candidates,
            #     #     top_n=5,
            #     #     min_samples=10,
            #     #     w_mean=0.60,        
            #     #     w_consistency=0.25, 
            #     #     w_sample_size=0.15,
            #     #     bonus_for_large_n=True,
            #     #     large_n_threshold=30,
            #     #     verbose= True
            #     # )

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