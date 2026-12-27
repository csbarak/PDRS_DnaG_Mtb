"""
Reader-facing description of every stage: what it does in plain words, which
files to open afterwards, and what a healthy run looks like.

`docs/PIPELINE.md` is generated from this file together with `stages.py`
(`python -m src.pipeline.docs`). A unit test checks that every stage has an
entry here, so a new stage cannot be added without documenting it.

"expect" values are from the M. tuberculosis DnaG dataset (primase_MT_500),
full run of 2026-12-20, seed 42. Other primases give other numbers; the file
names are the same.
"""

GROUPS = [
    ("1. From the array to a dataset", ["db_export", "qc", "split"]),
    ("2. What the data looks like", ["eda", "stats", "deep_eda", "robust_centers"]),
    ("3. Features and clusters", ["baseline_comp_withCV", "enhanced_best", "pca_clustering", "cluster_viz"]),
    ("4. Models", ["model_comparison", "final_test_val", "advanced_eda", "feature_reduction",
                   "shape_eda", "shape_model"]),
    ("5. Do the clusters matter for prediction?", ["cluster_diagnostics", "improved_cluster", "cluster_weighted",
                                                    "cluster_id_onehot", "cluster_id_ordinal"]),
    ("6. The two-signal model", ["synthesis", "center_validation"]),
    ("7. Sequence design and bench experiments", ["generate_seq", "experimental_validation",
                                                 "candidate_comparison"]),
    ("8. Genome", ["kmer_genome_distribution", "genome_recognition_frequency"]),
]

GUIDE = {
    "db_export": dict(
        what="Optional, and off unless the primase profile has a `source.mongo` section. The lab keeps every "
             "scanned spot of every array in MongoDB, which is convenient for asking questions across organisms "
             "and scan gains. No stage reads that database directly, because a result that depends on the state "
             "of a live database cannot be regenerated later. This stage is the bridge: it runs one query and "
             "writes the answer as a GenePix file, which `qc` then reads like any array file copied from the "
             "scanner. The connection string comes from an environment variable the profile names, never from "
             "the profile itself.",
        look_at=["preprocessing/db_export_report.json (query, server, document count, SHA-256 of the file)",
                 "preprocessing/from_db/ (the exported array)"],
        expect="Skipped for M. tuberculosis and T7 as configured here, because neither profile has a "
               "`source.mongo` section and both read the array file from disk.",
        if_wrong="Needs `pip install pymongo`, which is not a dependency of the pipeline. If the report says "
                 "`control_spots_present: false`, the database holds only the target probes and QC cannot run "
                 "its corner, control and saturation checks on the export; re-import with "
                 "`scripts/import_data_to_db.py --with-controls`.",
    ),
    "qc": dict(
        what="Reads the raw GenePix (.gpr) file of one array at one scan gain and decides which probes can be "
             "trusted. It checks the corner and control spots, rejects the scan if too many spots are saturated, "
             "then drops probes whose replicates disagree (high standard deviation) or whose signal is an outlier.\n\n"
             "    For T7 only, it first keeps the upper half of the array (rows 1 to 170 of 340, exactly half the "
             "spots). That array had a problem in its lower half: its median signal is 90.9% higher than the upper "
             "half's and 7.8% of its spots are saturated against 4.2%. The MT slide has the same layout and its "
             "two halves agree to 1.3%, so this is a fault of that one array and not of the design.\n\n"
             "    The two halves are not replicates of each other: they share 54 of about 87,600 probe ids, so "
             "dropping one drops those probes rather than averaging them away, and the T7 dataset therefore covers "
             "half the library that MT covers. That costs statistical power. It does not cost balance: each half "
             "carries all 64 centre triplets, the largest difference in any triplet's share between the halves is "
             "0.15 percentage points, and the six replicate indices are spread evenly across both. Every run "
             "records these numbers under `half_array` in `qc_report.json`, measured on the array in hand rather "
             "than quoted from here. The rule is in `src/preprocessing/Pbm_preprocessing_pipeline.py` and fires on "
             "`qc_primase_name: T7` in the profile.",
        look_at=["preprocessing/qc_report.json (probe count, parameters, which array file was read, comparison with the reference table)",
                 "preprocessing/*_controls_check.png, *_saturation_check.png, *_filtering.png"],
        expect="25,169 probes pass. `vs_reference.identical` is true: the table equals "
               "`data/Primase_QC/MT/MT_500_processed.csv`. Defect filtering is off for this dataset, as in the thesis.",
        if_wrong="`NOT VERIFIED: QC skipped` means the raw .gpr file is not on this machine (it is not in git). "
                 "The run continues on the committed split.",
    ),
    "split": dict(
        what="Attaches the probe sequences, removes the 24-nt linker, averages replicates, scales the score to 0-1 "
             "(MinMax) and splits the probes 60/20/20 into train, validation and test by rank modulo 5, so the three "
             "sets have the same score distribution.",
        look_at=["preprocessing/split_report.json", "preprocessing/splits/ (the regenerated copy)"],
        expect="15,102 train / 5,034 validation / 5,033 test. `regenerated_matches_committed` is true. "
               "The files in `data/` are compared, never rewritten.",
        if_wrong="`NOT VERIFIED: the regenerated split DIFFERS` means QC or the sequence list changed. All later "
                 "stages still use the committed files in `data/`.",
    ),
    "eda": dict(
        what="First look at the training set: score distribution, base composition, sequence logos of strong and "
             "weak binders, correlation of every k-mer with binding, and statistics per central trinucleotide "
             "(positions 16-18 of the 30-mer).",
        look_at=["eda/score_statistics.csv", "eda/mid_kmers/middle_kmers_statistics.csv",
                 "eda/nucleotide_composition_distribution.png", "eda/kmer_fraction_correlation/"],
        expect="About 270 files. Centers with a 5'-GC-3' step (AGC, GCA, GCC, GCT, TGC) lead the per-center table "
               "with mean scores of 0.60-0.61.",
        if_wrong="Every later stage reads its outputs. If it fails, nothing after it can run.",
    ),
    "stats": dict(
        what="Statistical enrichment tests: which nucleotides, dinucleotides and central motifs are over-represented "
             "among strong binders. The motifs that pass are later used as model features.",
        look_at=["statistical_tests/motif_presence_enrichment_test.csv",
                 "statistical_tests/dinucleotide_enrichment_test.csv"],
        expect="Seven files. GT is the most enriched dinucleotide: probes with above-average GT content have a mean "
               "score of 0.69 against 0.46 for the rest.",
        if_wrong="The model stages need the motif list this stage writes.",
    ),
    "deep_eda": dict(
        what="Looks at position: how each nucleotide at each of the 30 positions correlates with binding, how the "
             "flanks differ between strong and weak binders, and whether the center and the flanks interact.",
        look_at=["deep_eda/positional_binding_heatmap.png", "deep_eda/center_enrichment.csv",
                 "deep_eda/center_flanking_interaction.png"],
        expect="G correlates positively, and A negatively, with binding at every flank position.",
        if_wrong="`center_validation` needs `center_enrichment.csv` from here.",
    ),
    "robust_centers": dict(
        what="Asks which centers bind well even when the flanks are poor in G and T, by splitting the probes into "
             "quartiles of flanking GT content.",
        look_at=["robust_centers/robust_centers_stats.csv", "robust_centers/center_gt_quartile_heatmap.png"],
        expect="One row per center with its mean binding on GT-poor and on GT-rich flanks, for example GCC: 0.68 "
               "and 0.77.",
        if_wrong="`center_validation` needs its statistics for the enrichment-versus-robustness figure.",
    ),
    "baseline_comp_withCV": dict(
        what="Builds the first feature tables (structural: one-hot and k-mer encodings; statistical: composition "
             "and motif features; combined: 270 features) and trains baseline models, linear regression and XGBoost "
             "with default settings, with 5-fold cross-validation.",
        look_at=["baseline_comparison_cv/combined_results.csv", "baseline_comparison_cv/X_train_combined.csv"],
        expect="XGBoost on the combined table: CV R2 0.604, validation R2 0.618. Linear regression: 0.565 / 0.589.",
        if_wrong="Produces the feature tables that `enhanced_best` and `advanced_eda` load.",
    ),
    "enhanced_best": dict(
        what="Adds the engineered features (flank composition, positional and thermodynamic descriptors) and writes "
             "the 330-feature table that the later model stages share.",
        look_at=["enhanced_best_model/X_train_combined.csv (15,102 x 330)",
                 "enhanced_best_model/baseline_vs_enhanced_comparison.csv"],
        expect="Train table of 15,102 rows and 330 columns, validation table of 5,034 rows.",
        if_wrong="Five later stages are blocked without this table.",
    ),
    "pca_clustering": dict(
        what="Represents each probe by its k-mer counts, reduces dimensions with PCA, chooses the number of clusters "
             "with the elbow and silhouette criteria, and groups the probes with K-means.",
        look_at=["cluster_analysis/cluster_assignments.csv", "pca_analysis/pca_scree_plot.png",
                 "cluster_analysis/all_methods_violin_comparison.png"],
        expect="k = 8 clusters of 1,647 to 2,157 probes. Mean score per cluster ranges from 0.33 (C0) to 0.83 (C4).",
        if_wrong="The slowest of the short stages (about 5 minutes).",
    ),
    "cluster_viz": dict(
        what="Pictures of the clusters: UMAP and PCA projections coloured by cluster, a dendrogram and silhouette plots.",
        look_at=["cluster_visualization/umap_2d_soffer_style.png", "cluster_visualization/silhouette_comparison.png"],
        expect="Figures only. The UMAP layout can look slightly different between runs; no number depends on it.",
        if_wrong="",
    ),
    "model_comparison": dict(
        what="The main model table. Trains XGBoost and EBM (an interpretable boosting model), each with default and "
             "with tuned hyperparameters, on the 270-feature table, with 5-fold cross-validation and the validation "
             "split. The XGBoost hyperparameters are the locked ones (`LOCKED_XGB_PARAMS` in `src/utils.py`); the "
             "EBM search (100 Optuna trials) is rerun, which is why this stage takes hours.",
        look_at=["model_comparison/model_comparison.csv", "model_comparison/model_comparison.png"],
        expect="Tuned XGBoost: CV R2 0.710, validation R2 0.724, RMSE 0.120. Tuned EBM: 0.651 / 0.675. "
               "Default XGBoost: 0.604 / 0.618.",
        if_wrong="Long: about 2.5 hours. `--skip-slow` leaves it out.",
    ),
    "final_test_val": dict(
        what="Trains the final model (locked hyperparameters, 270 features) on the training split and scores it on "
             "the validation split. It is the sanity check that the locked model still gives the reported numbers. "
             "The test split is not loaded.",
        look_at=["final_test/val_sanity_summary.csv"],
        expect="Validation R2 0.7240 on 270 features, CV R2 0.7103 +/- 0.0051, RMSE 0.1200. Reproduces to the last digit. NOT the same fit as the 330-feature 0.7247 baseline in shape_model: different feature count, so the two are separate results and not rounding variants of one.",
        if_wrong="The log must say `VAL-ONLY mode: the test split will NOT be loaded or evaluated`. Opening the test "
                 "set is a separate one-time decision and is not part of this pipeline.",
    ),
    "advanced_eda": dict(
        what="Ranks the features in two independent ways, mutual information with the score and SHAP values of the "
             "model, and compares the two rankings.",
        look_at=["advanced_eda/shap_importance.csv", "advanced_eda/shap_summary_beeswarm.png",
                 "advanced_eda/mi_vs_shap_rank.png"],
        expect="The GT dinucleotide fraction (`dinuc_GT`) is ranked first by both methods.",
        if_wrong="",
    ),
    "feature_reduction": dict(
        what="Retrains the model on only the top-N features of a consensus ranking, to see how few features carry "
             "the performance.",
        look_at=["feature_reduction/reduction_results.csv", "feature_reduction/feature_reduction_results.png"],
        expect="Validation R2 rises from 0.581 with 20 features to 0.701 with 100 and 0.722 with all 330. "
               "The feature counts come from `feature_reduction.top_n_values` in the primase profile.",
        if_wrong="",
    ),
    "shape_eda": dict(
        what="Computes DNA stacking-geometry descriptors (roll, twist, slide, stacking energy) for every dinucleotide "
             "step along the 30-mer and compares strong and weak binders.",
        look_at=["shape_feature_eda/shape_profiles_high_vs_low.png", "shape_feature_eda/center_shape_gc_vs_other.png"],
        expect="Figures and one feature table; no single headline number.",
        if_wrong="",
    ),
    "shape_model": dict(
        what="Adds the stacking features to the 330-feature table and retrains, to test whether DNA geometry adds "
             "information beyond sequence composition.",
        look_at=["shape_augmented_model/summary.csv", "shape_augmented_model/shape_augmented_comparison.png"],
        expect="330 -> 372 features. Validation R2 0.7247 -> 0.7304 (+0.006).",
        if_wrong="",
    ),
    "cluster_diagnostics": dict(
        what="Scores the 330-feature model separately inside each cluster, to find which groups of probes are hard "
             "to predict. Validation probes are assigned to clusters with the saved PCA and K-means models; the "
             "log line `VALIDATION CLUSTER CACHE: REUSED / RECOMPUTED` says whether stored labels were trusted.",
        look_at=["cluster_diagnostics/per_cluster_stats.csv", "cluster_diagnostics/cluster_y_vs_pred.png"],
        expect="Overall validation R2 0.7247. Per cluster it ranges from 0.26 (C1) to 0.81 (C2); C1, C3 (0.35) and "
               "C4 (0.47) are the hard ones. These values differ from the thesis, which used outdated validation "
               "labels.",
        if_wrong="",
    ),
    "improved_cluster": dict(
        what="Compares one global XGBoost, one XGBoost per cluster, and EBM, on several feature counts.",
        look_at=["improved_cluster_training/feature_selection_comparison.csv",
                 "improved_cluster_training/val_r2_comparison.png"],
        expect="With all 330 features: global model 0.723, per-cluster models 0.709, EBM 0.667. "
               "One model per cluster does not beat the global model.",
        if_wrong="",
    ),
    "cluster_weighted": dict(
        what="Intervention 1: give the probes of the two extreme clusters double weight during training.",
        look_at=["cluster_weighted_training/metrics_comparison.csv"],
        expect="Validation R2 changes by +0.0006: no real effect.",
        if_wrong="",
    ),
    "cluster_id_onehot": dict(
        what="Intervention 2: tell the model which cluster each probe belongs to, as eight yes/no features.",
        look_at=["cluster_id_feature_training/onehot/metrics_comparison.csv"],
        expect="Validation R2 changes by +0.0007: no real effect.",
        if_wrong="",
    ),
    "cluster_id_ordinal": dict(
        what="Intervention 3: the same, with the cluster given as a single rank feature.",
        look_at=["cluster_id_feature_training/ordinal/metrics_comparison.csv"],
        expect="Validation R2 changes by +0.0017: no real effect. Together the three interventions say the cluster "
               "label carries no information the sequence features do not already have.",
        if_wrong="",
    ),
    "synthesis": dict(
        what="Puts the two signals together. Signal 1 is the center: probes whose central trinucleotide contains a "
             "5'-GC-3' step are compared with probes containing only the reverse step 5'-CG-3' (same bases, "
             "different stacking; the internal control) and with all other probes. Signal 2 is the G+T content of "
             "the flanks. The stage tests each association separately and reports them side by side. "
               "It does not establish that the two contributions are independent or additive.",
        look_at=["synthesis_analysis/gc_step_statistics.csv", "synthesis_analysis/gc_center_signal.png",
                 "synthesis_analysis/two_signal_model.png", "synthesis_analysis/directional_gt_reading.png"],
        expect="GC step (n = 1,776, 8 centers) vs neither (n = 11,875): mean 0.588 vs 0.528, +11.3%, two-sided "
               "Mann-Whitney p = 5.2e-24, Cohen's d = 0.26. CG only (n = 1,451) vs neither: p = 0.76.",
        if_wrong="Some panels are skipped without failing when `pca_clustering` or `enhanced_best` did not run "
                 "before it.",
    ),
    "center_validation": dict(
        what="Ranks all 64 central trinucleotides by mean binding, compares the ranking with enrichment and "
             "robustness, and, when the profile names a second primase (`compare_with`), draws the two side by side.",
        look_at=["center_validation/all_centers_ranked64.csv", "center_validation/center_trinuc_all64.png",
                 "center_validation/cross_primase_comparison.png"],
        expect="Top five for M. tuberculosis: AGC 0.615, GCA 0.605, GCC 0.602, GCT 0.602, TGC 0.597. For T7 the top "
               "center is GTC, its known recognition site.",
        if_wrong="The cross-primase figure needs the `eda` stage of the second primase in the same results folder.",
    ),
    "generate_seq": dict(
        what="Designs new 30-mers predicted to bind strongly or weakly. For each central trinucleotide, four search "
             "strategies (greedy, Boltzmann, genetic, knowledge-guided) change the flanks one step at a time and "
             "keep changes that raise the model's predicted score.",
        look_at=["sequence_generation/validation_candidates.csv", "sequence_generation/method_summary.csv",
                 "sequence_generation/median_center_composition.png"],
        expect="Best predicted score per method: Boltzmann 0.93, greedy 0.91, genetic 0.90, knowledge-guided 0.79. "
               "The exact sequences can vary between runs and between GPU and CPU.",
        if_wrong="Long: about 80 minutes. The 12 templates tested at the bench (`data/lab_validation_candidates.csv`) "
                 "came from an earlier generator, `src/core/generate_sequences.py`, and are an input, not an output.",
    ),
    "experimental_validation": dict(
        what="Compares the array with the bench: 59 genomic oligos with measured primase activity are checked for "
             "how many candidate centers they contain and how that relates to binding and activity.",
        look_at=["experimental_validation/rl_top8_per_motif.csv", "experimental_validation/rl_top8_per_motif.png",
                 "experimental_validation/per_center_enrichment.csv"],
        expect="All 59 oligos: mean binding 24,955, median 17,000; mean activity 313 AU, median 300. "
               "Oligos containing AGC have the highest mean binding (32,782).",
        if_wrong="Needs `experimental_csv` and `candidates_csv` in the primase profile; skipped for T7.",
    ),
    "candidate_comparison": dict(
        what="The direct test of the designed sequences: 8 predicted-best and 4 predicted-worst templates were "
             "synthesized and run on a gel. The stage reads the gel densitometry, compares the two groups and "
             "correlates predicted score with measured product.",
        look_at=["candidate_comparison/rl_template_validation_stats.csv",
                 "candidate_comparison/rl_template_validation.png",
                 "candidate_comparison/eda_vs_rl_rerank.csv"],
        expect="Top 8 mean 113k AU vs worst 4 mean 34k AU (3.3x); Mann-Whitney two-sided p = 0.073 "
               "(one-sided 0.036, secondary). Spearman rho = +0.622, p = 0.031, n = 12, on the uniform "
               "per-sequence Predicted_Score. The best template is CAG (381k AU), which the per-center "
               "ranking alone placed 11th. Across-template statistics use the uniform per-sequence "
               "Predicted_Score, the only score defined for all 12 templates; centre-level rankings "
               "use RL_Median, which is NaN for the 4 minimization controls. The two are reported "
               "separately and are never combined into one vector.",
        if_wrong="The gel statistics are written only when the profile has `gel_densitometry_csv`.",
    ),
    "kmer_genome_distribution": dict(
        what="Counts every k-mer along the genome and asks whether k-mers that bind strongly on the array are "
             "spread evenly along the chromosome.",
        look_at=["kmer_genome_distribution/genome_uniformity_k8.png", "kmer_genome_distribution/kmer_distribution_k5.csv"],
        expect="Tables and figures for k = 5, 6 and 8, including a screen for k-mers whose spacing falls in the "
               "Okazaki-fragment range (`okazaki_candidates_k8.csv`).",
        if_wrong="Needs the genome FASTA named in the config.",
    ),
    "genome_recognition_frequency": dict(
        what="Takes the recognition word suggested by the designed sequences (center plus flanks) and measures how "
             "often, and how regularly, it occurs along the genome.",
        look_at=["genome_recognition_frequency/fixed_kmer_sweep.csv",
                 "genome_recognition_frequency/center_flank_kmer_spacing.png"],
        expect="Spacing tables and figures for a range of word definitions.",
        if_wrong="Needs the genome FASTA and the candidates file; skipped for T7.",
    ),
}


# One or two figures per stage, shown in docs/PIPELINE.md. Paths are relative to
# the results folder of a finished run (a `*` matches the dataset-specific part
# of a file name). `python -m src.pipeline.docs --figures-from <results-dir>`
# copies reduced JPEG copies into docs/img/pipeline/.
FIGURES = {
    'qc': [('preprocessing/*_processed_filtering.png', 'Probes kept and removed by the replicate-agreement and outlier filters')],
    'eda': [('eda/nucleotide_score_boxplots.png', 'Binding score against the content of each nucleotide'), ('eda/sequence_logo_high_score_data.png', 'Sequence logo of the strongest binders')],
    'stats': [('statistical_tests/dinucleotide_enrichment_boxplots.png', 'Binding score by dinucleotide content')],
    'deep_eda': [('deep_eda/positional_binding_heatmap.png', 'Correlation of each nucleotide with binding at each of the 30 positions')],
    'robust_centers': [('robust_centers/center_gt_quartile_heatmap.png', 'Mean binding per center across quartiles of flanking GT content')],
    'baseline_comp_withCV': [('baseline_comparison_cv/cv_fold_distributions.png', 'Cross-validation scores of the baseline models')],
    'enhanced_best': [('enhanced_best_model/baseline_vs_enhanced_comparison.png', 'Baseline features against the enhanced feature table')],
    'pca_clustering': [('pca_analysis/pca_scree_plot.png', 'Variance explained by the principal components'), ('cluster_analysis/all_methods_violin_comparison.png', 'Binding score per cluster')],
    'cluster_viz': [('cluster_visualization/umap_2d_soffer_style.png', 'UMAP projection coloured by cluster')],
    'model_comparison': [('model_comparison/model_comparison.png', 'XGBoost and EBM, default and tuned')],
    'advanced_eda': [('advanced_eda/shap_summary_beeswarm.png', 'SHAP values of the leading features')],
    'feature_reduction': [('feature_reduction/feature_reduction_results.png', 'Performance against the number of features kept')],
    'shape_eda': [('shape_feature_eda/shape_profiles_high_vs_low.png', 'Stacking profiles of strong and weak binders')],
    'shape_model': [('shape_augmented_model/shape_augmented_comparison.png', 'Model with and without the stacking features')],
    'cluster_diagnostics': [('cluster_diagnostics/cluster_y_vs_pred.png', 'Measured against predicted score inside each cluster')],
    'improved_cluster': [('improved_cluster_training/val_r2_comparison.png', 'Global model, per-cluster models and EBM')],
    'cluster_weighted': [('cluster_weighted_training/per_cluster_delta_R2.png', 'Change in R2 per cluster after re-weighting')],
    'synthesis': [('synthesis_analysis/gc_center_signal.png', 'GC step, CG-only control and all other centers'), ('synthesis_analysis/two_signal_model.png', 'Center signal and flanking GT signal together')],
    'center_validation': [('center_validation/top10_binding_and_enrichment.png', 'The ten leading centers'), ('center_validation/cross_primase_comparison.png', 'Leading centers of the two primases side by side')],
    'generate_seq': [('sequence_generation/median_center_composition.png', 'Median base composition of the designed sequences, per center and method')],
    'experimental_validation': [('experimental_validation/rl_top8_per_motif.png', 'Binding and activity of the 59 genomic oligos, by candidate center')],
    'candidate_comparison': [('candidate_comparison/rl_template_validation.png', 'Gel, per-template product and prediction against measurement'), ('candidate_comparison/eda_vs_rl_rerank.png', 'Rank by center alone against rank after sequence design')],
    'kmer_genome_distribution': [('kmer_genome_distribution/genome_uniformity_k8.png', 'Uniformity of 8-mers along the genome')],
    'genome_recognition_frequency': [('genome_recognition_frequency/fixed_kmer_spacing.png', 'Spacing of the recognition word along the genome')]}


# Flows that `mainClass.py --flow` accepts but that are not stages of the unified
# run: earlier experiments, helpers, and the one-time test evaluation. They were
# not exercised by the end-to-end run, so treat them as less maintained.
OTHER_FLOWS = {
    "final_test": "Evaluates the locked model on the held-out test split. A one-time, deliberate action; the "
                  "pipeline only ever runs it with `--val-only`.",
    "optuna_tuning": "The XGBoost hyperparameter search (100 Optuna trials by default; `--optuna-trials N` runs fewer, for checking that the flow works). The search is seeded, so the same trials come back every time. Its result is stored as the locked parameters in `src/utils.py`. The published numbers came from the original unseeded search, so rerunning it lands near those parameters but not exactly on them.",
    "baseline": "A single default XGBoost on the basic features.",
    "baseline_comp": "Baseline model comparison without cross-validation (the pipeline uses `baseline_comp_withCV`).",
    "bio_eda": "Extra exploratory plots of the biological features.",
    "model_analysis": "SHAP and error analysis of a trained model.",
    "quality_features_training": "Model trained on a quality-filtered feature subset.",
    "top_k_important_features_training": "Model trained on the top-k features by importance.",
    "select_tune": "Feature selection followed by hyperparameter tuning.",
    "feature_ranking": "Ranks the top N features by several importance measures (`--top-n`).",
    "assign_val_clusters": "Assigns validation probes to the clusters. The cluster stages now do this themselves.",
    "cluster_training": "First version of the per-cluster models (the pipeline uses `improved_cluster`).",
    "k-mer_window": "Sliding-window k-mer analysis along the 30-mer.",
    "residuals": "Model residuals grouped by central trinucleotide, and a rescue-mutagenesis check.",
    "all": "The older all-in-one sequence. Superseded by `run_pipeline.py`.",
}
