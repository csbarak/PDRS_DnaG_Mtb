import pandas as pd
import numpy as np
import joblib
import sys
import os

# ============================================================================
# ADD THIS IMPORT AT THE TOP
# ============================================================================

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.modeling.ClusterPredictor import ClusterPredictor
from src.analysis.sequence_analyzer import SequenceAnalyzer
from src.modeling.simple_rl import SimpleRLGenerator  # ← Changed from simple_rl_updated
from src.preprocessing.features_from_pipeline import create_features_from_sequence

# =============================================================================
# CONFIGURATION - EDIT THIS!
# =============================================================================
DATA_FILES = ["data/primase_MT_500_train_data.csv"]#,"data/primase_BA_600_train_data.csv","data/primase_Yp_700_train_data.csv","data/primase_SA_500_train_data.csv"]
X_TRAIN_FILES = ["C:/Users/Gal/Desktop/Ben Gurion/Barak/Project/project to github/results/primase_MT_500_train_data/enhanced_best_model/X_train_combined.csv"]#,
                #  "C:/Users/Gal/Desktop/Ben Gurion/Barak/Project/project to github/results/primase_BA_600_train_data/enhanced_best_model/X_train_combined.csv",
                #  "C:/Users/Gal/Desktop/Ben Gurion/Barak/Project/project to github/results/primase_Yp_700_train_data/enhanced_best_model/X_train_combined.csv",
                #  "C:/Users/Gal/Desktop/Ben Gurion/Barak/Project/project to github/results/primase_SA_500_train_data/enhanced_best_model/X_train_combined.csv"]

# ============================================================================
# NEW: CHOOSE WHICH MODEL TO USE
# ============================================================================
USE_CLUSTER_MODEL = True  # ← Set to False to use regular model

# Regular model paths (switch to optuna-tuned model after running optuna_tuning flow)
MODEL_FILES = [
    "results/primase_MT_500_train_data/enhanced_best_model/model_enhanced_XGBoost_Combined.pkl"#,
    # "results/primase_MT_500_train_data/optuna_tuning/xgb_optuna_best.pkl"  # ← Optuna-tuned alternative
    # "results/primase_BA_600_train_data/enhanced_best_model/model_enhanced_Linear_Regression_Combined.pkl",
    # "results/primase_Yp_700_train_data/enhanced_best_model/model_enhanced_Linear_Regression_Combined.pkl",
    # "results/primase_SA_500_train_data/enhanced_best_model/model_enhanced_XGBoost_Combined.pkl"
]

# Cluster model paths
CLUSTER_PATHS = [
    "results/primase_MT_500_train_data/"#,
    # "results/primase_BA_600_train_data/",
    # "results/primase_Yp_700_train_data/",
    # "results/primase_SA_500_train_data/"
]

# DATA_FILES = ["data/primase_SA_500_train_data.csv"]
# X_TRAIN_FILES = ["C:/Users/Gal/Desktop/Ben Gurion/Barak/Project/project to github/results/primase_SA_500_train_data/enhanced_best_model/X_train_combined.csv"]

# # ============================================================================
# # NEW: CHOOSE WHICH MODEL TO USE
# # ============================================================================
# USE_CLUSTER_MODEL = True  # ← Set to False to use regular model

# # Regular model paths
# MODEL_FILES = [
#     "results/primase_SA_500_train_data/enhanced_best_model/model_enhanced_XGBoost_Combined.pkl"
# ]

# # Cluster model paths
# CLUSTER_PATHS = [
#     "results/primase_SA_500_train_data/"
# ]

# DATA_FILES = ["data/primase_T7_700_new_train_data.csv"]
# X_TRAIN_FILES = ["C:/Users/Gal/Desktop/Ben Gurion/Barak/Project/project to github/results/primase_T7_700_new_train_data/enhanced_best_model/X_train_combined.csv"]

# # ============================================================================
# # NEW: CHOOSE WHICH MODEL TO USE
# # ============================================================================
# USE_CLUSTER_MODEL = True  # ← Set to False to use regular model

# # Regular model paths
# MODEL_FILES = [
#     "results/primase_T7_700_new_train_data/enhanced_best_model/model_enhanced_XGBoost_Combined.pkl"
# ]

# # Cluster model paths
# CLUSTER_PATHS = [
#     "results/primase_T7_700_new_train_data/"
# ]


# Parameters
SEQ_LENGTH = 30
CENTER_START = 15
CENTER_END = 18
N_EPISODES_PER_CENTER = 50

# =============================================================================
# MAIN WORKFLOW
# =============================================================================

def main(DATA_FILE, X_TRAIN_FILE, MODEL_FILE, CLUSTER_PATH, OUTPUT_DIR, OUTPUT_PREFIX):
    """Main workflow"""
    
    print("="*80)
    if USE_CLUSTER_MODEL:
        print("DNA SEQUENCE ANALYSIS + RL (CLUSTER-AWARE MODEL)")
    else:
        print("DNA SEQUENCE ANALYSIS + RL (REGULAR MODEL)")
    print("="*80)
    
    # =========================================================================
    # Create output directory
    # =========================================================================
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n📁 Output directory: {OUTPUT_DIR}")
    
    # =========================================================================
    # Load data and model
    # =========================================================================
    print("\n[1/4] Loading data and model...")
    
    # Load data with sequences (for EDA)
    try:
        df = pd.read_csv(DATA_FILE)
        print(f"  ✓ Loaded sequence data: {len(df)} sequences")
    except FileNotFoundError:
        print(f"  ERROR: File not found: {DATA_FILE}")
        return
    
    if 'Sequence' not in df.columns or 'score' not in df.columns:
        print("  ERROR: CSV must have 'Sequence' and 'score' columns")
        return
    
    # Load pre-computed features
    try:
        X_train = pd.read_csv(X_TRAIN_FILE)
        print(f"  ✓ Loaded pre-computed features: {X_train.shape}")
    except FileNotFoundError:
        print(f"  WARNING: Could not load {X_TRAIN_FILE}")
        print("  (Not critical - RL will compute features on the fly)")
    
    # =========================================================================
    # NEW: LOAD MODEL (CLUSTER OR REGULAR)
    # =========================================================================
    if USE_CLUSTER_MODEL:
        print("\n🎯 Loading Cluster-Aware Model...")
        print("-" * 80)
        try:
            model = ClusterPredictor(CLUSTER_PATH, verbose=True)
            print("✓ Cluster-Aware Model loaded successfully!")
        except Exception as e:
            print(f"  ERROR: Failed to load cluster model: {e}")
            print("  Falling back to regular model...")
            model = joblib.load(MODEL_FILE)
    else:
        print("\n🔧 Loading Regular Model...")
        print("-" * 80)
        try:
            model = joblib.load(MODEL_FILE)
            print(f"  ✓ Loaded model: {MODEL_FILE}")
        except FileNotFoundError:
            print(f"  ERROR: File not found: {MODEL_FILE}")
            return
    
    # Test feature function
    print("\n  Testing feature function for RL...")
    try:
        test_seq = df['Sequence'].iloc[0]
        test_features = create_features_from_sequence(test_seq, X_train.columns)
        
        # Test prediction
        if hasattr(model, 'predict_from_sequence'):
            # ClusterPredictor
            test_pred = model.predict_from_sequence(test_seq, create_features_from_sequence, X_train.columns)
        else:
            # Regular model
            test_pred = model.predict(test_features.reshape(1, -1))[0]
        
        print(f"  ✓ Feature function works: {len(test_features)} features")
        print(f"  ✓ Model prediction works: score={test_pred:.4f}")
    except Exception as e:
        print(f"  ERROR: Feature function test failed: {e}")
        return
    
    # =========================================================================
    # Step 1: EDA on sequences only
    # =========================================================================
    print("\n[2/4] Running Exploratory Data Analysis...")
    print("-"*80)
    
    analyzer = SequenceAnalyzer(df, seq_length=SEQ_LENGTH, 
                               center_start=CENTER_START, center_end=CENTER_END)
    analyzer.run_all_analyses(min_sequences=1)
    
    # Save EDA results
    analyzer.save_results(prefix=f"{OUTPUT_DIR}/{OUTPUT_PREFIX}_eda")
    analyzer.visualize(save_path=f"{OUTPUT_DIR}/{OUTPUT_PREFIX}_eda.png")
    
    # Print summary
    print("\n" + "="*80)
    print("EDA SUMMARY")
    print("="*80)
    analyzer.print_summary(n_top=8, n_worst=4)
    
    # Extract centers for RL - both GOOD and BAD
    top_centers = analyzer.get_top_centers(20)['center'].tolist()
    worst_centers = analyzer.get_top_centers(100).tail(4)['center'].tolist() 
    all_centers_to_test = top_centers + worst_centers 

    print(f"\n→ Testing {len(top_centers)} BEST centers from EDA")
    print(f"→ Testing {len(worst_centers)} WORST centers from EDA")
    print(f"→ Total: {len(all_centers_to_test)} centers for RL Strategy 1")
    
    # =========================================================================
    # Step 2: Create RL generator
    # =========================================================================
    print("\n[3/4] Creating RL Generator...")
    print("-"*80)
    
    if USE_CLUSTER_MODEL:
        print("ℹ️  RL will use Cluster-Aware Model with 8 cluster-specific models")
    else:
        print("ℹ️  RL will use Regular Model")
    
    rl = SimpleRLGenerator(
        model=model,
        columns=X_train.columns,
        feature_function=create_features_from_sequence,
        seq_length=SEQ_LENGTH,
        center_start=CENTER_START,
        center_end=CENTER_END
    )
    
    # =========================================================================
    # Step 3: Run RL - STRATEGY 1 with MAXIMIZE and MINIMIZE
    # =========================================================================
    print("\n[4/4] Running Reinforcement Learning...")
    print("-"*80)
    print(f"Running {N_EPISODES_PER_CENTER} episodes per center...\n")

    all_results = []

    # PART 1: TOP 8 - MAXIMIZE (find best backgrounds)
    print("="*80)
    print("PART 1: TOP 8 CENTERS - Finding BEST backgrounds")
    print("="*80)
    for center in top_centers:
        results = rl.strategy_1_fixed_center(
            center=center,
            n_episodes=N_EPISODES_PER_CENTER,
            verbose=True
        )
        all_results.extend(results)

    # PART 2: WORST 4 - MINIMIZE (find worst backgrounds)
    print("\n" + "="*80)
    print("PART 2: WORST 4 CENTERS - Finding WORST backgrounds")
    print("="*80)
    for center in worst_centers:
        results = rl.strategy_1_fixed_center_minimize(
            center=center,
            n_episodes=N_EPISODES_PER_CENTER,
            verbose=True
        )
        all_results.extend(results)

    all_results = pd.DataFrame(all_results)

    # =========================================================================
    # Extract backgrounds from sequences
    # =========================================================================
    print("\n" + "="*80)
    print("Extracting backgrounds from sequences...")
    print("="*80)

    all_results['left_bg'] = all_results['sequence'].str[:CENTER_START]
    all_results['right_bg'] = all_results['sequence'].str[CENTER_END:]
    all_results['background'] = all_results['left_bg'] + '___' + all_results['right_bg']

    # Save RL results with backgrounds
    rl_results_file = f'{OUTPUT_DIR}/{OUTPUT_PREFIX}_rl_results.csv'
    all_results.to_csv(rl_results_file, index=False)
    print(f"✓ Saved RL results: {rl_results_file}")

    # =========================================================================
    # Analyze best backgrounds found by RL
    # =========================================================================
    print("\n" + "="*80)
    print("Best Backgrounds Found by RL (MAXIMIZE only)")
    print("="*80)

    maximize_results = all_results[all_results['strategy'] == 'strategy_1_fixed_center']

    # For each top center, find the best background
    for center in top_centers[:3]:  # Top 3 centers
        center_results = maximize_results[maximize_results['center'] == center]
        
        if len(center_results) == 0:
            continue
        
        # Find best background for this center
        best_idx = center_results['final_score'].idxmax()
        best = center_results.loc[best_idx]
        
        print(f"\n🏆 Center: {center}")
        print(f"   Best background found:")
        print(f"   Left:  {best['left_bg']}")
        print(f"   Right: {best['right_bg']}")
        print(f"   Full sequence: {best['sequence']}")
        print(f"   Score: {best['final_score']:.4f}")
        print(f"   Found in episode: {best['episode']}")

    # =========================================================================
    # Analyze worst backgrounds found by RL
    # =========================================================================
    print("\n" + "="*80)
    print("Worst Backgrounds Found by RL (MINIMIZE only)")
    print("="*80)

    minimize_results = all_results[all_results['strategy'] == 'strategy_1_fixed_center_minimize']

    # For each worst center, find the worst background
    for center in worst_centers:  # Worst 4 centers
        center_results = minimize_results[minimize_results['center'] == center]
        
        if len(center_results) == 0:
            continue
        
        # Find worst background for this center
        worst_idx = center_results['final_score'].idxmin()
        worst = center_results.loc[worst_idx]
        
        print(f"\n💀 Center: {center}")
        print(f"   Worst background found:")
        print(f"   Left:  {worst['left_bg']}")
        print(f"   Right: {worst['right_bg']}")
        print(f"   Full sequence: {worst['sequence']}")
        print(f"   Score: {worst['final_score']:.4f}")
        print(f"   Found in episode: {worst['episode']}")

    # =========================================================================
    # Save top backgrounds to separate file
    # =========================================================================
    top_backgrounds_list = []

    for center in top_centers:
        center_results = maximize_results[maximize_results['center'] == center]
        
        if len(center_results) == 0:
            continue
        
        best_idx = center_results['final_score'].idxmax()
        best = center_results.loc[best_idx]
        
        top_backgrounds_list.append({
            'center': center,
            'left_bg': best['left_bg'],
            'right_bg': best['right_bg'],
            'full_sequence': best['sequence'],
            'score': best['final_score'],
            'episode': best['episode']
        })

    top_backgrounds_df = pd.DataFrame(top_backgrounds_list)
    backgrounds_file = f'{OUTPUT_DIR}/{OUTPUT_PREFIX}_top_backgrounds.csv'
    top_backgrounds_df.to_csv(backgrounds_file, index=False)
    print(f"\n💾 Saved top backgrounds: {backgrounds_file}")
# =========================================================================
    # Step 4: Analyze and create validation file
    # =========================================================================
    print("\n[5/5] Analyzing Results & Creating Validation File...")
    print("-"*80)

    # Separate maximize and minimize
    maximize_results = all_results[all_results['strategy'] == 'strategy_1_fixed_center']
    minimize_results = all_results[all_results['strategy'] == 'strategy_1_fixed_center_minimize']

    comparison = rl.compare_with_eda(
        rl_results_maximize=maximize_results,  
        rl_results_minimize=minimize_results,  
        eda_top_centers=analyzer.get_top_centers(8),
        output_dir=OUTPUT_DIR
    )    
    
    # =========================================================================
    # Create validation file
    # =========================================================================
    print("\n" + "="*80)
    print("Creating validation sequences file...")
    print("="*80)

    center_stats = comparison['center_stats']
    top_8_centers = center_stats.head(8).index.tolist()
    worst_4_centers = worst_centers  # Original worst from EDA

    validation_sequences = []

    # Top 8 - best sequence per center (MAX)
    print("\nTop 8 sequences (best from each top center):")
    for rank, center in enumerate(top_8_centers, 1):
        center_seqs = all_results[
            (all_results['center'] == center) & 
            (all_results['strategy'] == 'strategy_1_fixed_center')  
        ]
        if len(center_seqs) == 0:
            continue
        best_seq = center_seqs.loc[center_seqs['final_score'].idxmax()]
        
        validation_sequences.append({
            'Type': 'TOP',
            'Rank': rank,
            'Center': center,
            'Sequence': best_seq['sequence'],
            'Predicted_Score': best_seq['final_score'],
            'RL_Median': center_stats.loc[center, 'median'],
            'RL_Std': center_stats.loc[center, 'std']
        })
        print(f"  #{rank}: {center} - {best_seq['sequence']} (score={best_seq['final_score']:.4f})")

    # Worst 4 - worst sequence from MINIMIZE strategy
    print("\nWorst 4 sequences (worst from each worst center):")
    for rank, center in enumerate(worst_4_centers, 1):
        center_seqs = all_results[
            (all_results['center'] == center) & 
            (all_results['strategy'] == 'strategy_1_fixed_center_minimize') 
        ]
        if len(center_seqs) == 0:
            print(f"  ⚠️  {center} not found in minimize results, skipping")
            continue
        
        worst_seq = center_seqs.loc[center_seqs['final_score'].idxmin()]
        
        validation_sequences.append({
            'Type': 'WORST',
            'Rank': rank,
            'Center': center,
            'Sequence': worst_seq['sequence'],
            'Predicted_Score': worst_seq['final_score'],
            'RL_Median': None,  
            'RL_Std': None
        })
        print(f"  #{rank}: {center} - {worst_seq['sequence']} (score={worst_seq['final_score']:.4f})")

    # Save validation file
    validation_df = pd.DataFrame(validation_sequences)
    validation_file = f'{OUTPUT_DIR}/{OUTPUT_PREFIX}_VALIDATION.csv'
    validation_df.to_csv(validation_file, index=False)

    print("\n" + "="*80)
    print("✅ VALIDATION FILE CREATED!")
    print("="*80)
    print(f"📋 File: {validation_file}")
    print(f"📊 Contains: {len([v for v in validation_sequences if v['Type']=='TOP'])} TOP + {len([v for v in validation_sequences if v['Type']=='WORST'])} WORST sequences")
    print("\n→ Send this file for experimental validation")
    print("="*80)



    # =========================================================================
    # Final summary
    # =========================================================================
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)

    if comparison and 'best_center' in comparison:
        print("\n1. Best CENTER from RL (by MEDIAN):")
        print(f"   Center: {comparison['best_center']}")
        print(f"   Median: {comparison['best_median']:.4f}")
        print(f"   Best sequence: {comparison['best_sequence']}")
        print(f"   Score: {comparison['best_score']:.4f}")

    print("\n2. Best Sequence from Data:")
    best_data_idx = df['score'].idxmax()
    best_data_seq = df.loc[best_data_idx, 'Sequence']
    best_data_score = df.loc[best_data_idx, 'score']
    best_data_center = best_data_seq[CENTER_START:CENTER_END]
    print(f"   {best_data_seq}")
    print(f"   Score: {best_data_score:.4f}")
    print(f"   Center: {best_data_center}")

    print("\n3. Comparison:")
    if comparison['best_score'] > best_data_score:
        print(f"   ✓ RL found BETTER sequence! (+{comparison['best_score'] - best_data_score:.4f})")
    else:
        print(f"   → Best sequence still in data (-{best_data_score - comparison['best_score']:.4f})")

    print("\n" + "="*80)
    print("OUTPUT FILES:")
    print("="*80)
    print(f"  {OUTPUT_DIR}/{OUTPUT_PREFIX}_eda_centers.csv - EDA: All centers")
    print(f"  {OUTPUT_DIR}/{OUTPUT_PREFIX}_eda_backgrounds.csv - EDA: All backgrounds")
    print(f"  {OUTPUT_DIR}/{OUTPUT_PREFIX}_eda_position_specific.txt - EDA: Position analysis")
    print(f"  {OUTPUT_DIR}/{OUTPUT_PREFIX}_eda.png - EDA: Visualization")
    print(f"  {OUTPUT_DIR}/{OUTPUT_PREFIX}_rl_results.csv - RL: All sequences")
    print(f"  {OUTPUT_DIR}/{OUTPUT_PREFIX}_VALIDATION.csv - Validation sequences")
    print(f"  {OUTPUT_DIR}/rl_center_rankings.csv - RL: Center rankings")





    # =========================================================================
    # BONUS: Worst Background Rescue Test
    # =========================================================================
    print("\n" + "="*80)
    print("BONUS ANALYSIS: Worst Background Rescue Test")
    print("="*80)
    print("Testing which centers are most robust on adversarial backgrounds\n")

    # Build 10 worst backgrounds
    worst_backgrounds = rl.build_worst_backgrounds(n_backgrounds=10, n_episodes_per_bg=20)

    # Test all 64 centers on these worst backgrounds
    rescue_results = rl.test_centers_on_worst_backgrounds(worst_backgrounds)

    # Save results
    rescue_file = f'{OUTPUT_DIR}/{OUTPUT_PREFIX}_rescue_test.csv'
    rescue_results.to_csv(rescue_file, index=False)
    print(f"\n💾 Saved rescue test results: {rescue_file}")

    # Compare with normal results
    print("\n" + "="*80)
    print("COMPARISON: Normal vs Worst Background Performance")
    print("="*80)

    if 'center_stats' in comparison:
        normal_top3 = list(comparison['center_stats'].head(3).index)
        rescue_top3 = rescue_results.head(3)['center'].tolist()
        
        print(f"\nTop 3 on NORMAL backgrounds: {normal_top3}")
        print(f"Top 3 on WORST backgrounds:  {rescue_top3}")
        
        overlap = set(normal_top3) & set(rescue_top3)
        
        if len(overlap) == 3:
            print(f"\n✅✅✅ PERFECT MATCH! Same top 3 in both tests!")
            print(f"   → {overlap} are truly robust centers!")
        elif len(overlap) >= 2:
            print(f"\n✅ GOOD! {len(overlap)}/3 centers match")
            print(f"   → Consistent centers: {overlap}")
        else:
            print(f"\n→ Different winners in stress test")
            print(f"   → Normal winner: {normal_top3[0]}")
            print(f"   → Robust winner: {rescue_top3[0]}")

    print("\n" + "="*80)
    print("✅ DONE!")
    print("="*80)
    
    if USE_CLUSTER_MODEL:
        print("🎯 Used Cluster-Aware Model with improved predictions!")
    else:
        print("🔧 Used Regular Model")
    
    return {
        'analyzer': analyzer,
        'rl': rl,
        'rl_results': all_results,
        'model_type': 'cluster' if USE_CLUSTER_MODEL else 'regular'
    }

if __name__ == "__main__":
    np.random.seed(42)
    
    # Loop through all datasets
    for i in range(len(DATA_FILES)):
        DATA_FILE = DATA_FILES[i]
        X_TRAIN_FILE = X_TRAIN_FILES[i]
        MODEL_FILE = MODEL_FILES[i]
        CLUSTER_PATH = CLUSTER_PATHS[i]
        
        # Extract folder name from DATA_FILE
        file_name = DATA_FILE.split('/')[-1]
        folder_name = file_name.replace('.csv', '')
        
        # Output directory and prefix
        if USE_CLUSTER_MODEL:
            OUTPUT_DIR = f'results/{folder_name}/generate_seq_cluster'
            OUTPUT_PREFIX = f'{folder_name}_cluster_results'
        else:
            OUTPUT_DIR = f'results/{folder_name}/generate_seq'
            OUTPUT_PREFIX = f'{folder_name}_results'
        
        print(f"\n{'='*80}")
        print(f"Processing dataset {i+1}/{len(DATA_FILES)}: {file_name}")
        if USE_CLUSTER_MODEL:
            print(f"🎯 Using CLUSTER-AWARE Model")
        else:
            print(f"🔧 Using REGULAR Model")
        print(f"{'='*80}\n")
        
        # Run main workflow for this dataset
        results = main(DATA_FILE, X_TRAIN_FILE, MODEL_FILE, CLUSTER_PATH, OUTPUT_DIR, OUTPUT_PREFIX)










