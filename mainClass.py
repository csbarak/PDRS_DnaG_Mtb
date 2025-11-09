import argparse
import os
import xgboost as xgb
from src.core.PrimaseDataWorkflow import SequenceAnalysisManager
from src.core.TestingClass import DNASequenceTester

def main():
    parser = argparse.ArgumentParser(description="DNA Sequence Analysis Manager")
    parser.add_argument("--flow", choices=["eda", "baseline", "features", "extract", "analyze", "compare", "select", "train", "swaps", "test", "all"], 
                      default="eda", help="Flow to run")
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
    
    # Run flows based on argument
    print(f"DEBUG: Running flow: {args.flow}")
    try:
        if args.flow == "eda":
            result = manager.run_eda_flow()
        elif args.flow == "baseline":
            result = manager.run_baseline_flow()
        elif args.flow == "extract":
            result = manager.run_feature_extraction_flow()
        elif args.flow == "analyze":
            result = manager.run_analyze_features_flow()
        elif args.flow == "select":
            result = manager.run_feature_selection_flow()
        elif args.flow == "compare":
            result = manager.run_comparative_model_evaluation()
        elif args.flow == "train":
            result = manager.run_train_test_flow()
        elif args.flow == "swaps":
            result = manager.run_nucleotide_swap_analysis_flow()
        elif args.flow == "test":
            # Multi-model testing: load all available models and predict with each
            tester = DNASequenceTester(config_path=config_path)
            # Initialize all models (full/reduced/selected); fallback to single best if multi-model fails
            if tester.initialize_all_models():
                if hasattr(manager, 'config') and 'testing_data_path' in manager.config:
                    test_path = manager.config["testing_data_path"]
                    print(f"DEBUG: Multi-model testing on file: {test_path}")
                    if not os.path.exists(test_path):
                        print(f"ERROR: Testing data file not found at {test_path}")
                        return
                    result = tester.test_from_file_multi(test_path)
                else:
                    print("ERROR: testing_data_path missing in config for multi-model test")
                    return
            else:
                print("WARNING: Multi-model initialization failed; falling back to single best model")
                if tester.initialize_for_testing():
                    if hasattr(manager, 'config') and 'testing_data_path' in manager.config:
                        result = tester.test_from_file(manager.config["testing_data_path"])
                    else:
                        print("ERROR: testing_data_path missing in config")
                        return
                else:
                    print("ERROR: Failed to initialize any tester mode")
                    return
        elif args.flow == "all":
            print("DEBUG: Running all flows in sequence")
            result = manager.run_all_flows()
        
        print(f"SUCCESS: Flow {args.flow} completed successfully")
    except Exception as e:
        import traceback
        print(f"ERROR: Flow {args.flow} failed: {e}")
        print(f"TRACEBACK: {traceback.format_exc()}")
    
if __name__ == "__main__":
    main()