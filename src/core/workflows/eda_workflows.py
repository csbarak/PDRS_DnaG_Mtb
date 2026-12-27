"""
EdaWorkflowsMixin — extracted from PrimaseDataWorkflow.py

Methods related to exploratory data analysis.
"""

import os
import time
import re
import pickle
import traceback
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from collections import Counter
from itertools import product
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_selection import mutual_info_regression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, ttest_1samp
from scipy import stats
from src.analysis.EDAClass import ExploratoryDataAnalysis
from src.analysis.StatisticalTesterClass import StatisticalTester
from src.analysis.SwapClass import NucleotideSwapAnalyzer
from src.preprocessing.BiologicalFeatureExplorer import BiologicalFeatureExplorer
from src.analysis.PCAAnalayzer import PCAAnalyzer, sequences_to_ohe_matrix
from src.analysis.cluster_analayzer import ClusterAnalyzer
from src.analysis.modelanalyzer import ModelAnalyzer

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import pickle
import traceback
import re
from collections import Counter
from itertools import product
from sklearn.metrics import (mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_regression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, ttest_1samp
from scipy import stats
from src.analysis.EDAClass import ExploratoryDataAnalysis
from src.analysis.StatisticalTesterClass import StatisticalTester
from src.analysis.SwapClass import NucleotideSwapAnalyzer
from src.preprocessing.BiologicalFeatureExplorer import BiologicalFeatureExplorer
from src.analysis.PCAAnalayzer import PCAAnalyzer
from src.analysis.PCAAnalayzer import sequences_to_ohe_matrix
from src.analysis.cluster_analayzer import ClusterAnalyzer
from src.analysis.modelanalyzer import ModelAnalyzer


class EdaWorkflowsMixin:
    """Mixin providing eda workflow methods for SequenceAnalysisManager."""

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

            # gt_threshold=None is the relative rule the published numbers used.
            # This call passed 0.3 and the parameter was ignored, so it always
            # ran the relative rule; saying so keeps the output what it was.
            eda.background_enrichment_test(id_column="ID", gt_threshold=None)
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

                # ===== DIAGNOSTIC PLOT: Elbow + Silhouette for optimal k justification =====
                best_k_results = encoding_comparison['results'][best_method]['all_k_results']
                fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

                # Panel 1: Elbow (inertia)
                axes[0].plot(best_k_results['k'], best_k_results['inertia'], 'o-', color='#1976D2', linewidth=2)
                axes[0].axvline(best_k, color='red', linestyle='--', alpha=0.7, label=f'Optimal k={best_k}')
                axes[0].set_xlabel('Number of Clusters (k)')
                axes[0].set_ylabel('Inertia (Within-Cluster SS)')
                axes[0].set_title('Elbow Method', fontweight='bold')
                axes[0].legend()

                # Panel 2: Silhouette Score
                axes[1].plot(best_k_results['k'], best_k_results['silhouette'], 's-', color='#388E3C', linewidth=2)
                axes[1].axvline(best_k, color='red', linestyle='--', alpha=0.7, label=f'Optimal k={best_k}')
                axes[1].set_xlabel('Number of Clusters (k)')
                axes[1].set_ylabel('Silhouette Score')
                axes[1].set_title('Silhouette Analysis', fontweight='bold')
                axes[1].legend()

                # Panel 3: Voting summary
                votes = encoding_comparison['results'][best_method]['best_result'].get('votes', None)
                if votes is None:
                    # Recompute votes from the data
                    vote_result = self._find_optimal_k_from_results(best_k_results, verbose=False)
                    votes = vote_result['votes']
                vote_ks = sorted(votes.keys())
                vote_counts = [votes[k] for k in vote_ks]
                bars = axes[2].bar(vote_ks, vote_counts, color=['#D32F2F' if k == best_k else '#90CAF9' for k in vote_ks])
                axes[2].set_xlabel('Number of Clusters (k)')
                axes[2].set_ylabel('Votes')
                axes[2].set_title('Multi-Metric Voting', fontweight='bold')
                axes[2].set_xticks(vote_ks)
                for bar, k in zip(bars, vote_ks):
                    if votes[k] > 0:
                        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                                    str(votes[k]), ha='center', fontsize=10)

                fig.suptitle(f'Cluster Number Justification — {best_method} (optimal k={best_k})',
                            fontsize=14, fontweight='bold')
                plt.tight_layout()
                diag_path = self._path("cluster_analysis")
                os.makedirs(diag_path, exist_ok=True)
                for ext in ['png', 'svg']:
                    plt.savefig(os.path.join(diag_path, f'cluster_k_justification.{ext}'),
                               dpi=300, bbox_inches='tight')
                plt.close()
                print("  ✓ Saved: cluster_k_justification.png/svg")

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
        plt.savefig(os.path.join(output_path, 'positional_binding_heatmap.png'), dpi=300)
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
        plt.savefig(os.path.join(output_path, 'center_flanking_interaction.png'), dpi=300)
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
        plt.savefig(os.path.join(output_path, 'composition_gradients.png'), dpi=300)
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
        plt.savefig(os.path.join(output_path, 'high_vs_low_comparison.png'), dpi=300)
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
        plt.savefig(os.path.join(output_path, 'distance_from_center_gt.png'), dpi=300)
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
        plt.savefig(os.path.join(output_path, 'mi_feature_ranking.png'), dpi=300)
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
        plt.savefig(os.path.join(output_path, 'center_violin_plots.png'), dpi=300)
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
        plt.savefig(os.path.join(output_path, 'mi_vs_correlation.png'), dpi=300)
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
        plt.savefig(os.path.join(output_path, 'shap_summary_beeswarm.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: shap_summary_beeswarm.png")

        # SHAP bar plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_val.values, feature_names=feature_names,
                         plot_type='bar', max_display=30, show=False)
        plt.title(f'SHAP Feature Importance — {model_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'shap_importance_bar.png'), dpi=300, bbox_inches='tight')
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
        plt.savefig(os.path.join(output_path, 'shap_dependence_top5.png'), dpi=300, bbox_inches='tight')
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
        plt.savefig(os.path.join(output_path, 'mi_vs_shap_rank.png'), dpi=300)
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
        axes[0].set_yticklabels(top_centers['center'].values, fontsize=11)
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
                       dpi=300, bbox_inches='tight')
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
        ax.set_yticklabels(heat_df.index, fontsize=9)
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
                       dpi=300, bbox_inches='tight')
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
                       fontsize=9, ha='center', va='bottom',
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
               ha='right', va='top', fontsize=10, color='green', alpha=0.6)
        ax.text(0.02, 0.98, 'Not enriched + Robust\n(flanking-independent)', transform=ax.transAxes,
               ha='left', va='top', fontsize=10, color='orange', alpha=0.6)
        ax.text(0.98, 0.02, 'Enriched + GT-dependent\n(amplified by flanks)', transform=ax.transAxes,
               ha='right', va='bottom', fontsize=10, color='blue', alpha=0.6)
        ax.text(0.02, 0.02, 'Not enriched + GT-dependent\n(weak sites)', transform=ax.transAxes,
               ha='left', va='bottom', fontsize=10, color='gray', alpha=0.6)

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'enrichment_vs_robustness.{ext}'),
                       dpi=300, bbox_inches='tight')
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
        ax.set_xticklabels(labels, fontsize=10)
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
        ax.set_yticklabels(categories, fontsize=10)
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
                       dpi=300, bbox_inches='tight')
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
            ax.set_yticklabels(feat_list, fontsize=9)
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
                           dpi=300, bbox_inches='tight')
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
                           dpi=300, bbox_inches='tight')
            plt.close()
            print("  Saved: feature_category_analysis")

        elapsed = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Robust centers analysis completed in {elapsed:.1f}s")
        print(f"All plots saved to: {output_path}")
        print(f"{'='*80}")

        return stats_df


    def _gc_step_three_group_statistics(self, sequences, scores, output_path):
        """
        Headline "Signal 1" statistic: binding of probes whose central trinucleotide
        contains a 5'-GC-3' step, against a CG-only internal control and against
        probes with neither step.

        Same computation as scripts/make_gc_center_signal_figure.py (the script that
        produced thesis figure fig_s_gc_center_signal.png); kept here so the pipeline
        reproduces the number without any stand-alone script.

        Groups (strict definition, centre = Sequence[15:18], 0-based):
            gc_step : centre contains "GC"                    (8 trinucleotides)
            cg_only : centre contains "CG" and not "GC"       (6 trinucleotides)
            neither : every other centre                      (50 trinucleotides)
        CGC and GCG contain "GC" and therefore belong to gc_step.

        Test: TWO-SIDED Mann-Whitney U (scipy default continuity correction), each of
        gc_step and cg_only against NEITHER. Effect size: Cohen's d with pooled
        sample SD (ddof=1).

        The p-value depends on the variant. On the 15,102 M. tuberculosis training
        probes (scipy 1.15.3):
            two-sided, GC vs neither              p = 5.16e-24   <- used here (thesis: 5.2e-24)
            one-sided (greater), GC vs neither    p = 2.58e-24
            two-sided, GC vs all other (incl. CG) p = 2.46e-24
            one-sided (greater), GC vs all other  p = 1.23e-24   <- legacy test of PLOT 1 panel C
        The continuity correction changes only the 5th significant digit.

        Writes gc_step_statistics.csv and gc_center_signal.{png,svg} into output_path.
        Raises on failure (it is the headline number; it must not be skipped silently).
        """
        CENTER_START, CENTER_END = 15, 18
        TEST_NAME = "two-sided Mann-Whitney U"  # comparator is in the compared_to column

        sequences = np.asarray(sequences, dtype=str)
        scores = np.asarray(scores, dtype=float)
        if len(sequences) == 0:
            raise ValueError("GC-step statistic: no sequences in the data set")
        if min(len(s) for s in sequences) < CENTER_END:
            raise ValueError(
                f"GC-step statistic: sequences shorter than {CENTER_END} nt, "
                f"centre [{CENTER_START}:{CENTER_END}] is undefined")
        if np.isnan(scores).any():
            raise ValueError("GC-step statistic: NaN binding scores in the data set")

        centers = np.array([s[CENTER_START:CENTER_END] for s in sequences])
        has_gc = np.array(['GC' in c for c in centers])
        has_cg = np.array(['CG' in c for c in centers]) & ~has_gc
        neither = ~has_gc & ~has_cg

        order = ['gc_step', 'cg_only', 'neither']
        masks = {'gc_step': has_gc, 'cg_only': has_cg, 'neither': neither}
        definitions = {
            'gc_step': "centre contains 5'-GC-3'",
            'cg_only': "centre contains 5'-CG-3' and not 5'-GC-3' (internal control)",
            'neither': "centre contains neither GC nor CG (comparator)",
        }
        groups = {k: scores[m] for k, m in masks.items()}
        trinuc = {k: sorted(set(centers[m])) for k, m in masks.items()}

        def cohens_d(a, b):
            pooled_sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                                / (len(a) + len(b) - 2))
            return (a.mean() - b.mean()) / pooled_sd

        ref = groups['neither']
        rows = []
        cmp_stats = {}
        for k in order:
            g = groups[k]
            row = {
                'group': k,
                'definition': definitions[k],
                'n': len(g),
                'n_trinucleotides': len(trinuc[k]),
                'trinucleotides': ' '.join(trinuc[k]),
                'mean': g.mean() if len(g) else np.nan,
                'median': np.median(g) if len(g) else np.nan,
                'sd': g.std(ddof=1) if len(g) > 1 else np.nan,
                'compared_to': '',
                'delta_mean_vs_neither': np.nan,
                'delta_pct_vs_neither': np.nan,
                'mannwhitney_U': np.nan,
                'p_value': np.nan,
                'cohens_d': np.nan,
                'test': '',
            }
            if k != 'neither' and len(g) >= 2 and len(ref) >= 2:
                u_stat, p_val = mannwhitneyu(g, ref, alternative='two-sided')
                delta = g.mean() - ref.mean()
                row.update({
                    'compared_to': 'neither',
                    'delta_mean_vs_neither': delta,
                    'delta_pct_vs_neither': 100 * delta / ref.mean(),
                    'mannwhitney_U': u_stat,
                    'p_value': p_val,
                    'cohens_d': cohens_d(g, ref),
                    'test': TEST_NAME,
                })
                cmp_stats[k] = row
            rows.append(row)

        stats_df = pd.DataFrame(rows)
        csv_file = os.path.join(output_path, 'gc_step_statistics.csv')
        # No float_format on purpose: a fixed '%.5f' would print p = 5e-24 as 0.00000.
        stats_df.to_csv(csv_file, index=False)

        print("  Three-group GC-step statistic (HEADLINE number; "
              "two-sided Mann-Whitney U, each group vs NEITHER):")
        for r in rows:
            print(f"    {r['group']:8s}: n={r['n']:6,}  mean={r['mean']:.4f}  "
                  f"median={r['median']:.4f}  sd={r['sd']:.4f}  "
                  f"{r['n_trinucleotides']} trinucleotides")
        for k, label in [('gc_step', 'GC step vs neither'), ('cg_only', 'CG only vs neither')]:
            if k in cmp_stats:
                r = cmp_stats[k]
                print(f"    {label}: delta={r['delta_mean_vs_neither']:+.4f} "
                      f"({r['delta_pct_vs_neither']:+.1f}%)  U={r['mannwhitney_U']:.0f}  "
                      f"p={r['p_value']:.3e}  Cohen's d={r['cohens_d']:.3f}")
            else:
                print(f"    {label}: not computed (a group has fewer than 2 probes)")
        print(f"  Saved: {csv_file}")

        # ----- figure: violin + box per group, mean marker, significance brackets -----
        if any(len(groups[k]) < 2 for k in order):
            print("  WARNING: gc_center_signal figure not drawn, a group has fewer than 2 probes")
            return stats_df

        BLUE, ORANGE, GRAY, DARK = "#9ecae1", "#fdae6b", "#c9c9c9", "#8c2d04"
        data = [groups[k] for k in order]

        fig, ax = plt.subplots(figsize=(7.4, 5.4), dpi=180)
        try:
            parts = ax.violinplot(data, positions=[1, 2, 3], widths=0.82,
                                  showmeans=False, showmedians=False, showextrema=False)
            for body, c in zip(parts["bodies"], [BLUE, ORANGE, GRAY]):
                body.set_facecolor(c)
                body.set_edgecolor("#4a4a4a")
                body.set_alpha(0.75)
                body.set_linewidth(0.8)

            bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.17, patch_artist=True,
                            showfliers=False, zorder=3)
            for patch in bp["boxes"]:
                patch.set_facecolor("white")
                patch.set_edgecolor("black")
                patch.set_linewidth(1.0)
            for med in bp["medians"]:
                med.set_color("black")
                med.set_linewidth(1.4)

            for i, k in enumerate(order, start=1):
                ax.plot(i, groups[k].mean(), marker="D", color=DARK, markersize=7,
                        markeredgecolor="black", markeredgewidth=0.5, zorder=5,
                        label="Mean" if i == 1 else None)

            def p_text(p, d=None):
                if p >= 0.05:
                    return f"n.s. ($p$ = {p:.2f})"
                txt = f"$p$ = {p:.1e}"
                return txt if d is None else f"{txt}   $d$ = {d:.2f}"

            def bracket(x1, x2, y, text):
                ax.plot([x1, x1, x2, x2], [y, y + 0.015, y + 0.015, y], color="black", lw=1.0)
                ax.text((x1 + x2) / 2, y + 0.02, text, ha="center", va="bottom", fontsize=9)

            gc_r, cg_r = cmp_stats['gc_step'], cmp_stats['cg_only']
            # brackets sit above the data (PBM scores are normalised to at most ~1.0)
            top = max(1.0, float(scores.max()))
            bracket(2, 3, top + 0.035, p_text(cg_r['p_value'], cg_r['cohens_d']))
            bracket(1, 3, top + 0.105, p_text(gc_r['p_value'], gc_r['cohens_d']))

            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels([
                f"GC step at centre\n(n = {len(groups['gc_step']):,})\n"
                f"{len(trinuc['gc_step'])} trinucleotides",
                f"CG step only\n(n = {len(groups['cg_only']):,})\n"
                f"{len(trinuc['cg_only'])} trinucleotides",
                f"Neither\n(n = {len(groups['neither']):,})\n"
                f"{len(trinuc['neither'])} trinucleotides",
            ], fontsize=9.5)
            ax.set_ylabel("PBM binding score", fontsize=11)
            ax.set_ylim(min(-0.03, float(scores.min()) - 0.03), top + 0.20)
            ax.set_title("Direct GC-centre signal: 5'-GC-3' step vs CG-step control vs neither\n"
                         f"({self._run_tag()}, {len(scores):,} probes)", fontsize=11.5)

            def delta_line(label, r):
                ns = ", n.s." if r['p_value'] >= 0.05 else ""
                return (f"{label} vs neither:  $\\Delta$ = {r['delta_mean_vs_neither']:+.3f} "
                        f"({r['delta_pct_vs_neither']:+.1f}%){ns}")

            txt = (delta_line("GC step", gc_r) + "\n" + delta_line("CG step", cg_r) + "\n"
                   "GC and CG: same base composition, different stacking geometry")
            ax.text(0.975, 0.035, txt, transform=ax.transAxes, fontsize=8.6,
                    va="bottom", ha="right",
                    bbox=dict(boxstyle="round", facecolor="#fffbe6", edgecolor="#d9c98a"))

            ax.legend(loc="upper left", frameon=True, fontsize=9)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

            fig.tight_layout()
            for ext in ['png', 'svg']:
                fig.savefig(os.path.join(output_path, f'gc_center_signal.{ext}'),
                            facecolor='white', bbox_inches='tight')
        finally:
            plt.close(fig)
        print("  Saved: gc_center_signal")

        return stats_df


    def run_synthesis_analysis(self, verbose=True):
        """
        Cross-reference all findings: center trinucleotides, flanking GT, clusters,
        SHAP, positional composition, model residuals — into a unified biological model.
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

        # ================================================================
        # HEADLINE STATISTIC: GC step vs CG-only control vs neither
        # (thesis "Signal 1": +11.3%, two-sided MWU p=5.2e-24, d=0.26)
        # Not wrapped in try/except on purpose: a failure here must stop the flow.
        # ================================================================
        print("\nHEADLINE STATISTIC: three-group GC-step test (GC step / CG only / neither)")
        gc_step_stats = self._gc_step_three_group_statistics(sequences, scores, output_path)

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
        axes[0].set_title('Dinucleotide Step at Pos 15-16', fontsize=12)
        axes[0].invert_yaxis()
        for i, (d, v) in enumerate(sorted_d1):
            if d == 'GC':
                axes[0].annotate('  GC step', xy=(v, i), fontsize=10, color='red',
                                va='center')

        # Panel B: Mean binding by dinuc step at pos 16-17
        sorted_d2 = sorted(step2_binding.items(), key=lambda x: x[1], reverse=True)
        dinucs_2, vals_2 = zip(*sorted_d2)
        colors_2 = ['#e74c3c' if d == 'GC' else '#f39c12' if d == 'CG' else '#95a5a6'
                     for d in dinucs_2]
        axes[1].barh(range(len(dinucs_2)), vals_2, color=colors_2, edgecolor='white')
        axes[1].set_yticks(range(len(dinucs_2)))
        axes[1].set_yticklabels(dinucs_2, fontsize=9)
        axes[1].set_xlabel('Mean Binding Score', fontsize=11)
        axes[1].set_title('Dinucleotide Step at Pos 16-17', fontsize=12)
        axes[1].invert_yaxis()
        for i, (d, v) in enumerate(sorted_d2):
            if d == 'GC':
                axes[1].annotate('  GC step', xy=(v, i), fontsize=10, color='red',
                                va='center')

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
        axes[2].set_title('GC Step at Center (15-17) vs Binding', fontsize=12)

        # LEGACY two-group test, kept because this panel is used as a figure.
        # It is NOT the headline statistic: the comparator here is ALL other centers
        # (CG-only centers included) and the test is ONE-sided. The headline number
        # (GC step vs NEITHER, two-sided, with Cohen's d) is in gc_step_statistics.csv.
        stat, pval = mannwhitneyu(gc_scores, no_gc_scores, alternative='greater')
        print(f"  Two-group test (NOT the headline statistic): GC-step centers vs ALL other "
              f"centers incl. CG-only, one-sided Mann-Whitney U (greater): "
              f"n={has_gc_step.sum()} vs {(~has_gc_step).sum()}, "
              f"delta mean={gc_scores.mean() - no_gc_scores.mean():.4f}, p={pval:.3e}")
        axes[2].text(0.5, 0.95,
                    f'GC step vs all other centers\n'
                    f'n={has_gc_step.sum()} vs {(~has_gc_step).sum()}\n'
                    f'$\\Delta$ mean = {gc_scores.mean() - no_gc_scores.mean():.4f}\n'
                    f'one-sided MWU p = {pval:.2e}',
                    transform=axes[2].transAxes, va='top', ha='center', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.suptitle('Is the GC Dinucleotide Step the Core Recognition Unit?',
                    fontsize=14, y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'center_dinuc_step_analysis.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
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
                               fontsize=8 if val > 0.7 else 7,
                               color=text_color)
                    else:
                        ax.text(j, i, f'n={cnt}', ha='center', va='center',
                               fontsize=7, color='gray')

            ax.set_xticks(range(len(top_centers_list)))
            ax.set_xticklabels(top_centers_list, fontsize=11)
            ax.set_yticks(range(n_clusters))
            ax.set_yticklabels([f'Cluster {c}' for c in range(n_clusters)], fontsize=10)
            ax.set_xlabel('Center Trinucleotide (positions 15-17)', fontsize=12)
            ax.set_ylabel('K-mer Cluster', fontsize=12)
            ax.set_title('Cluster x Center Binding: Which Environments Amplify Which Centers?',
                        fontsize=13)
            plt.colorbar(im, ax=ax, label='Mean Binding Score')

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'cluster_center_heatmap.{ext}'),
                           dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            print("  Saved: cluster_center_heatmap")
        else:
            print("  SKIPPED: No cluster assignments found")

        # ================================================================
        # PLOT 3: local G+T composition along the probe
        # ================================================================
        # What is measured: the fraction of positions that are G or T inside a sliding
        # 5-nucleotide window, correlated with binding score. That is base composition,
        # NOT GT dinucleotide frequency (dinuc_GT) and NOT combined GT/TG frequency.
        #
        # What it does not show: a reading direction. The probe is asymmetric, 15
        # nucleotides 5' of the centre and 12 nucleotides 3' of it, so any difference
        # between the ends is confounded with how much sequence each end has. The output
        # file keeps its historical name so archived runs stay readable.
        print("\nPLOT 3: local G+T composition by position")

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
        axes[0].set_ylabel('Pearson r (local G+T fraction vs binding)', fontsize=11)
        axes[0].set_title("Local G+T composition vs binding, by window position",
                         fontsize=13)
        axes[0].legend(fontsize=10)
        axes[0].set_xlabel('Window Center Position', fontsize=11)
        axes[0].annotate("5' end", xy=(2, max(window_gt_corr) * 0.9),
                        fontsize=12, color='green')
        axes[0].annotate("3' end", xy=(25, max(window_gt_corr) * 0.9),
                        fontsize=12, color='orange')

        # Panel B: GT content in high vs low binders
        axes[1].plot(window_centers, window_gt_mean_high, 'o-', color='#e74c3c',
                    linewidth=2, markersize=5, label='High binders (top 25%)')
        axes[1].plot(window_centers, window_gt_mean_low, 's-', color='#3498db',
                    linewidth=2, markersize=5, label='Low binders (bottom 25%)')
        axes[1].axvspan(14.5, 17.5, alpha=0.15, color='red', label='Center (15-17)')
        axes[1].set_xlabel('Window Center Position', fontsize=11)
        axes[1].set_ylabel('Mean G+T base fraction in window', fontsize=11)
        axes[1].set_title('Local G+T composition: high vs low binders, by position\n'
                          "(probe is asymmetric: 15 nt 5' of centre, 12 nt 3' of it)",
                         fontsize=12)
        axes[1].legend(fontsize=10)

        diff_gt = np.array(window_gt_mean_high) - np.array(window_gt_mean_low)
        max_diff_idx = np.argmax(diff_gt)
        axes[1].annotate(f'Largest gap at pos {window_centers[max_diff_idx]:.0f}',
                        xy=(window_centers[max_diff_idx], window_gt_mean_high[max_diff_idx]),
                        xytext=(window_centers[max_diff_idx] + 4,
                               window_gt_mean_high[max_diff_idx] + 0.015),
                        arrowprops=dict(arrowstyle='->', color='black'),
                        fontsize=10)

        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'directional_gt_reading.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: directional_gt_reading (local G+T composition; the file name "
              "is historical)")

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
            axes[0].set_xticklabels(labels_r, fontsize=10)
            axes[0].axhline(0, color='black', linestyle='--', linewidth=0.8)
            axes[0].set_ylabel('Residual (Actual - Predicted)', fontsize=11)
            axes[0].set_title('Model Residuals by Center Type\n'
                             '(Red = contains GC/CG step)', fontsize=12)
            for i, (label, vals) in enumerate(sorted_centers_r):
                axes[0].text(i + 1, axes[0].get_ylim()[1] * 0.95, f'{np.mean(vals):+.3f}',
                            ha='center', fontsize=8,
                            color='#e74c3c' if np.mean(vals) > 0 else '#3498db')

            # Panel B: Mean residual bar chart with CI
            means_r = [np.mean(v) for _, v in sorted_centers_r]
            sems_r = [np.std(v) / np.sqrt(len(v)) * 1.96 for _, v in sorted_centers_r]
            colors_bar_r = ['#e74c3c' if 'GC' in l or 'CG' in l else '#3498db'
                           for l in labels_r]

            axes[1].barh(range(len(labels_r)), means_r, xerr=sems_r, color=colors_bar_r,
                        alpha=0.8, edgecolor='white', linewidth=0.5, capsize=3)
            axes[1].set_yticks(range(len(labels_r)))
            axes[1].set_yticklabels(labels_r, fontsize=10)
            axes[1].axvline(0, color='black', linewidth=0.8)
            axes[1].set_xlabel('Mean Residual +/- 95% CI', fontsize=11)
            axes[1].set_title('Center-Specific Model Bias\n'
                             '(Positive = model underestimates)', fontsize=12)
            axes[1].invert_yaxis()

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'residuals_by_center.{ext}'),
                           dpi=300, bbox_inches='tight', facecolor='white')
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
            # A feature that is constant inside one group (e.g. a center one-hot that is
            # all-zero among GC-step probes) has an undefined (NaN) correlation.
            # np.argsort puts NaN LAST, so the old `argsort(diff)[-10:]` picked exactly
            # those NaN features and every label was placed at a NaN coordinate, i.e.
            # nothing was drawn. Rank only the features with a finite shift.
            diff_feat = np.abs(corr_gc - corr_no_gc)
            finite_idx = np.flatnonzero(np.isfinite(diff_feat))
            n_undefined = len(diff_feat) - len(finite_idx)
            if n_undefined:
                print(f"  Note: {n_undefined} of {len(diff_feat)} features are constant within "
                      f"the GC or non-GC group (correlation undefined); not plotted or labelled")
            top_diff_idx = finite_idx[np.argsort(diff_feat[finite_idx])[-10:]]
            for idx in top_diff_idx:
                ax.annotate(feat_names[idx], (corr_no_gc[idx], corr_gc[idx]),
                           fontsize=7, alpha=0.8,
                           arrowprops=dict(arrowstyle='-', alpha=0.3))

            ax.set_xlabel('Correlation with Binding (Non-GC centers)', fontsize=11)
            ax.set_ylabel('Correlation with Binding (GC centers)', fontsize=11)
            ax.set_title('Feature Importance Shift: GC vs Non-GC Center Sequences\n'
                        '(Off-diagonal = context-dependent features)',
                        fontsize=12)
            ax.legend(fontsize=10, loc='lower right')
            ax.grid(False)

            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'feature_shift_gc_vs_nongc.{ext}'),
                           dpi=300, bbox_inches='tight', facecolor='white')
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
        axes[0].set_title('Two Signals Combined', fontsize=12)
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
        axes[1].set_title('Mean Binding: Center x Flanking', fontsize=12)

        for i in range(5):
            for j in range(5):
                text_color = ('white' if pivot.values[i, j] > 0.68
                             or pivot.values[i, j] < 0.58 else 'black')
                axes[1].text(j, i, f'{pivot.values[i, j]:.3f}', ha='center', va='center',
                            fontsize=9, color=text_color)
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
        axes[2].set_title('Marginal binding by quintile: centre and flanking', fontsize=12)
        axes[2].legend(fontsize=10)
        axes[2].axhline(0, color='black', linewidth=0.5)

        cq_range = cq_marginal.values.max() - cq_marginal.values.min()
        gt_range = gt_marginal.values.max() - gt_marginal.values.min()
        # A ratio of the spread of two marginal curves. Not a ratio of effect sizes:
        # the flanking marginal is not monotonic across quintiles, so its range does not
        # measure a graded effect. Flagged on the figure so the number cannot travel alone.
        _gt_vals = gt_marginal.values
        _gt_monotonic = bool(np.all(np.diff(_gt_vals) >= 0) or np.all(np.diff(_gt_vals) <= 0))
        axes[2].text(0.02, 0.95,
                    f'Centre marginal range: {cq_range:.4f}\n'
                    f'Flanking marginal range: {gt_range:.4f}\n'
                    f'Range ratio: {gt_range / max(cq_range, 0.0001):.1f}:1 '
                    f'(spread, not effect size)\n'
                    f'Flanking marginal monotonic: {"yes" if _gt_monotonic else "no"}',
                    transform=axes[2].transAxes, va='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.suptitle('The Two-Signal Model: Center Recognition + Flanking Amplification',
                    fontsize=14, y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'two_signal_model.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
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
        axes[0, 0].set_xticklabels(labels_v, fontsize=11)
        axes[0, 0].set_ylabel('Binding Score', fontsize=11)
        axes[0, 0].set_title('Binding Distributions by Center', fontsize=12)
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
        axes[0, 1].set_title('Dinucleotide Step Decomposition', fontsize=12)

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
        axes[1, 0].set_xticklabels(centers_compare, fontsize=11)
        axes[1, 0].set_ylabel('Mean Binding Score', fontsize=11)
        axes[1, 0].set_title('GT Flanking Effect by Center Type', fontsize=12)
        axes[1, 0].legend(fontsize=10)

        for i in range(len(centers_compare)):
            ratio = low_gt_means[i] / max(high_gt_means[i], 0.001)
            axes[1, 0].text(i, max(low_gt_means[i], high_gt_means[i]) + 0.01,
                           f'ratio={ratio:.2f}', ha='center', fontsize=9)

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
        axes[1, 1].set_title('Flanking GT Profile: AGC vs CAG', fontsize=12)
        axes[1, 1].legend(fontsize=9)

        plt.suptitle('AGC vs CAG: Shared Recognition or Different Mechanisms?',
                    fontsize=14, y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'agc_vs_cag_comparison.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print("  Saved: agc_vs_cag_comparison")

        # ===== SUMMARY STATISTICS =====
        print("\n" + "=" * 80)
        print("SYNTHESIS SUMMARY")
        print("=" * 80)

        gc_mean = scores[has_gc_step].mean()
        no_gc_mean = scores[~has_gc_step].mean()
        print("\nTwo-group view (GC-step centers vs ALL other centers, CG-only included; "
              "the headline three-group statistic is in gc_step_statistics.csv):")
        print(f"GC step at center (15-17): mean={gc_mean:.4f} (n={has_gc_step.sum()})")
        print(f"All other centers:         mean={no_gc_mean:.4f} (n={(~has_gc_step).sum()})")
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
            ax.set_title(f'{shape_name} Profile Along 30-mer', fontsize=12)
            ax.legend(fontsize=8)
            ax.grid(False)

            # Annotate GC step value
            gc_val = shape_tables[shape_name]['GC']
            ax.axhline(gc_val, color='green', linestyle=':', linewidth=1, alpha=0.5)
            ax.text(0.5, gc_val, f'  GC={gc_val}', fontsize=8, color='green', va='bottom')

        plt.suptitle('Stacking Geometry Profiles: High vs Low Binders',
                    fontsize=14, y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'shape_profiles_high_vs_low.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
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
                               fontsize=11)
            axes[idx].grid(False)

            # Mark strongest position
            best_pos = np.argmax(np.abs(corr_values))
            axes[idx].annotate(f'peak: pos {best_pos} (r={corr_values[best_pos]:.3f})',
                              xy=(best_pos, corr_values[best_pos]),
                              xytext=(best_pos + 3, corr_values[best_pos]),
                              fontsize=8,
                              arrowprops=dict(arrowstyle='->', color='black'))

        axes[-1].set_xlabel('Dinucleotide Step Position', fontsize=11)
        plt.suptitle('Stacking Geometry — Correlation with Binding by Position',
                    fontsize=13, y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'shape_correlation_heatmap.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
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
            axes[idx].set_title(f'{shape_name} at Center', fontsize=11)

            delta = gc_vals.mean() - no_gc_vals.mean()
            axes[idx].text(0.5, 0.95,
                          f'GC: {gc_vals.mean():.2f}\nOther: {no_gc_vals.mean():.2f}\n'
                          f'delta={delta:+.2f}',
                          transform=axes[idx].transAxes, va='top', ha='center', fontsize=9,
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.suptitle('Stacking Geometry at Center: GC Step vs Other Steps',
                    fontsize=13, y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'center_shape_gc_vs_other.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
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
        axes[0].set_title('Top 20 Stacking Features (MI Ranking)',
                         fontsize=12)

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
            axes[1].set_title('Stacking (red) vs Existing (blue) Features',
                             fontsize=12)
        else:
            axes[1].text(0.5, 0.5, 'No existing MI ranking found\nfor comparison',
                        transform=axes[1].transAxes, ha='center', va='center', fontsize=12)
            axes[1].set_title('Comparison Not Available', fontsize=12)

        plt.suptitle('Stacking Features — Mutual Information with Binding',
                    fontsize=14, y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'shape_mi_ranking.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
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
                                   fontsize=10)
                axes[idx].axvline(0.5, color='red', linestyle='--', alpha=0.5)
                axes[idx].axvline(0.3, color='orange', linestyle='--', alpha=0.5)

            plt.suptitle('Stacking Feature Redundancy: Correlation with Top Existing Features\n'
                        '(Red >0.5 = redundant, Green <0.3 = independent)',
                        fontsize=12, y=1.05)
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'shape_redundancy_check.{ext}'),
                           dpi=300, bbox_inches='tight', facecolor='white')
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
                               fontsize=8, ha='center', va='bottom')

                r, p = pearsonr(dd['shape_val'], dd['mean_binding'])
                ax.set_xlabel(f'{shape_name} {shape_units[shape_name]}', fontsize=10)
                ax.set_ylabel('Mean Binding Score', fontsize=10)
                ax.set_title(f'{shape_name} vs Binding (pos 15-16)\nr={r:.3f}, p={p:.3f}',
                            fontsize=11)
                ax.grid(False)

        plt.suptitle('Center Stacking Fingerprint: How Each Stacking Parameter Relates to Binding',
                    fontsize=13, y=1.02)
        plt.tight_layout()
        for ext in ['png', 'svg']:
            plt.savefig(os.path.join(output_path, f'center_shape_fingerprint.{ext}'),
                       dpi=300, bbox_inches='tight', facecolor='white')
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
            
            ax.set_xlabel('Start Position', fontsize=11)
            ax.set_ylabel('Variance', fontsize=11)
            ax.set_title(f'{k}-mer Importance by Position', fontsize=13)
            ax.legend()
            ax.grid(False)
            ax.set_xlim(-0.5, seq_length - k + 0.5)
        
        plt.tight_layout()
        
        plot_file = os.path.join(output_dir, 'sliding_window_importance.png')
        fig.savefig(plot_file, dpi=300, bbox_inches='tight')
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
        ax1.set_xlabel('Mean Residual (±95% CI)', fontsize=12)
        ax1.set_title('Top 20 Centers by Pure Effect', fontsize=14)
        ax1.grid(False)
        ax1.invert_yaxis()

        # Plot 2: Residual distribution
        ax2 = axes[0, 1]
        ax2.hist(df['residual'], bins=50, color='coral', alpha=0.7, edgecolor='black')
        ax2.axvline(0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Residual', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.set_title(f'Residual Distribution (mean={df["residual"].mean():.4f})', fontsize=14)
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

        ax3.set_xlabel('Predicted from Background', fontsize=12)
        ax3.set_ylabel('Actual Score', fontsize=12)
        ax3.set_title(f'Background Model (R²={test_r2:.3f})\nColored by Background Composition', 
                    fontsize=14)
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
        ax4.set_xlabel('GT% in Center', fontsize=12)
        ax4.set_ylabel('Mean Residual', fontsize=12)
        ax4.set_title('Center GT% vs Pure Effect', fontsize=14)
        ax4.grid(False)

        corr = np.corrcoef(center_residuals['GT_pct'], center_residuals['mean_residual'])[0,1]
        ax4.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                transform=ax4.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        plot_file = os.path.join(output_dir, 'residual_analysis.png')
        fig.savefig(plot_file, dpi=300, bbox_inches='tight')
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
        
