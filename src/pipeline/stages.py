"""
The pipeline, as data.

Every stage of the unified run is declared once here: which flow it calls, what
must have run before it, which input files it needs, and which output files
prove it actually finished. `run_pipeline.py` executes this list in order, and
`docs/PIPELINE.md` is written from it, so the documentation cannot drift from
what is run.

Why "outputs" matter: most flows catch their own exceptions and return None, so
"no exception" does not mean "it worked". A stage counts as done only when its
listed outputs exist and were written during this run.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Stage:
    name: str                       # stage id used on the command line
    title: str                      # one-line human description
    kind: str = "flow"              # "flow" (mainClass.py --flow) or "preprocess"
    flow: Optional[str] = None      # flow name when kind == "flow"
    flow_args: List[str] = field(default_factory=list)   # fixed extra CLI args
    requires: List[str] = field(default_factory=list)    # stages whose outputs must exist
    needs_inputs: List[str] = field(default_factory=list)  # profile `inputs:` keys that must point to files
    needs_files: List[str] = field(default_factory=list)   # effective-config keys (dotted) that must point to files
    needs_profile: List[str] = field(default_factory=list)  # dotted keys the primase profile must define
    outputs: List[str] = field(default_factory=list)     # relative to results/<run_tag>/
    # extra outputs expected only when the profile provides that `inputs:` key
    outputs_with_input: Dict[str, List[str]] = field(default_factory=dict)
    slow: bool = False              # skipped by --skip-slow
    est_minutes: float = 1.0        # rough runtime on the M. tuberculosis dataset
    thesis: str = ""                # thesis figures / tables this stage feeds
    randomness: str = "none"        # reproducibility note
    passes: List[str] = field(default_factory=list)      # which dynamic args to add (see runner)
    # Not part of the manuscript reproduction workflow. Optional stages are left out
    # of a default run and only execute when named explicitly (--only / --start), or
    # with --include-optional. They are preserved, documented and runnable; they are
    # simply not needed to reproduce any reported result.
    optional: bool = False
    optional_reason: str = ""


STAGES: List[Stage] = [
    # ------------------------------------------------------------------ data
    Stage(
        name="db_export", kind="preprocess",
        title="Optional: pull one array from MongoDB and write it as a GenePix file for qc",
        needs_profile=["source.mongo"],
        outputs=["preprocessing/db_export_report.json"],
        est_minutes=2, thesis="", randomness="none",
        optional=True,
        optional_reason="MongoDB was built after the validation experiment and produced no reported result; reproducing the manuscript needs no database.",
    ),
    Stage(
        name="qc", kind="preprocess",
        title="Array QC from the raw GenePix file: corners, controls, saturation, outlier filtering",
        outputs=["preprocessing/qc_report.json"],
        est_minutes=1, thesis="Fig 1-4 (QC)",
    ),
    Stage(
        name="split", kind="preprocess",
        title="Attach sequences, trim the 24-nt linker, MinMax-normalise, split 60/20/20 (rank modulo 5)",
        requires=["qc"],
        outputs=["preprocessing/split_report.json"],
        est_minutes=1, thesis="Dataset sizes 15,102 / 5,034 / 5,033",
    ),
    # ------------------------------------------------------------------- EDA
    Stage(
        name="eda", flow="eda",
        title="Exploratory analysis: score distribution, composition, logos, k-mer correlations, per-center statistics",
        outputs=["eda/score_statistics.csv", "eda/mid_kmers/middle_kmers_statistics.csv"],
        est_minutes=5, thesis="Fig 6b, 7, 8, 9, 10, 13",
    ),
    Stage(
        name="stats", flow="stats",
        title="Enrichment tests for nucleotides and center motifs (also selects motif features for the models)",
        requires=["eda"],
        outputs=["statistical_tests/motif_presence_enrichment_test.csv"],
        est_minutes=1,
    ),
    Stage(
        name="deep_eda", flow="deep_eda",
        title="Center enrichment, center x flank interaction, positional correlations",
        requires=["eda"],
        outputs=["deep_eda/center_enrichment.csv"],
        est_minutes=1,
    ),
    Stage(
        name="robust_centers", flow="robust_centers",
        title="Center robustness: mean binding of each center on GT-poor flanks",
        requires=["eda"],
        outputs=["robust_centers/robust_centers_stats.csv"],
        est_minutes=1,
    ),
    # -------------------------------------------------------------- features
    Stage(
        name="baseline_comp_withCV", flow="baseline_comp_withCV",
        title="Build structural + statistical feature matrices; baseline models with 5-fold CV",
        requires=["stats"],
        outputs=["baseline_comparison_cv/X_train_combined.csv", "baseline_comparison_cv/cv_results.csv"],
        est_minutes=2, randomness="seed 42 (hard-coded)",
    ),
    Stage(
        name="enhanced_best", flow="enhanced_best",
        title="Write the 330-feature matrix that feature_reduction, shape_model and cluster_diagnostics load",
        requires=["baseline_comp_withCV"],
        outputs=["enhanced_best_model/X_train_combined.csv", "enhanced_best_model/X_val_combined.csv",
                 "enhanced_best_model/y_train.csv", "enhanced_best_model/y_val.csv"],
        est_minutes=2, randomness="seed 42 (hard-coded)",
    ),
    # ------------------------------------------------------------ clustering
    Stage(
        name="pca_clustering", flow="pca_clustering",
        title="k-mer encoding, PCA, choice of k, K-means clusters",
        outputs=["cluster_analysis/cluster_assignments.csv"],
        est_minutes=6, thesis="Fig 14, 15a, 15c, Table 1",
        randomness="K-means and PCA seed 42",
    ),
    Stage(
        name="cluster_viz", flow="cluster_viz",
        title="UMAP and PCA views of the clusters",
        requires=["pca_clustering"],
        outputs=["cluster_visualization/umap_2d_soffer_style.png"],
        est_minutes=2, thesis="Fig 15b",
        randomness="UMAP layout can differ slightly between runs (picture only)",
    ),
    # ---------------------------------------------------------------- models
    Stage(
        name="model_comparison", flow="model_comparison",
        title="XGBoost vs EBM, default vs tuned, 5-fold CV + validation (270 features)",
        requires=["stats"],
        outputs=["model_comparison/model_comparison.csv"],
        slow=True, est_minutes=153, thesis="Table 2",
        randomness="XGBoost rows reproduce exactly; the tuned-EBM row came from an unseeded search",
    ),
    Stage(
        name="final_test_val", flow="final_test", flow_args=["--val-only"],
        title="Locked model, train + validation sanity check. The held-out test set is NOT loaded",
        requires=["stats"],
        outputs=["final_test/val_sanity_summary.csv"],
        est_minutes=1, thesis="Validation R2 0.7240, RMSE 0.1200 (locked params, 270 features)",
        randomness="reproduces to 16 digits",
    ),
    Stage(
        name="advanced_eda", flow="advanced_eda",
        title="Mutual information and SHAP feature ranking",
        requires=["baseline_comp_withCV"],
        outputs=["advanced_eda/mi_feature_ranking.png"],
        est_minutes=1, thesis="Table 3",
        randomness="SHAP plot jitter only",
    ),
    Stage(
        name="feature_reduction", flow="feature_reduction",
        title="Retrain on the top-N features by SHAP; performance vs feature count",
        requires=["enhanced_best"],
        outputs=["feature_reduction/reduction_results.csv"],
        est_minutes=2, thesis="Fig 18",
        randomness="seed 42",
    ),
    Stage(
        name="shape_eda", flow="shape_eda",
        title="Stacking-geometry features (Roll, Twist, Slide, stacking energy) along the 30-mer",
        outputs=["shape_feature_eda/shape_features.csv"],
        est_minutes=1, thesis="Fig 20",
    ),
    Stage(
        name="shape_model", flow="shape_model",
        title="Model with the 45 stacking features added (330 -> 372)",
        requires=["enhanced_best"],
        outputs=["shape_augmented_model/summary.csv"],
        est_minutes=3, thesis="Fig 16b",
        randomness="seed 42",
    ),
    Stage(
        name="cluster_diagnostics", flow="cluster_diagnostics",
        title="Per-cluster prediction quality of the global model",
        requires=["enhanced_best", "pca_clustering"],
        outputs=["cluster_diagnostics/per_cluster_stats.csv"],
        est_minutes=1, thesis="Fig 17",
    ),
    Stage(
        name="improved_cluster", flow="improved_cluster",
        title="Global XGBoost vs per-cluster XGBoost vs EBM on the 330-feature matrix",
        requires=["enhanced_best", "pca_clustering"],
        outputs=["improved_cluster_training/feature_selection_comparison.csv"],
        est_minutes=3, thesis="Fig 16a, Table 2 (XGBoost_Cluster row)",
        randomness="seed 42",
    ),
    Stage(
        name="cluster_weighted", flow="cluster_weighted",
        title="Intervention: up-weight the two extreme clusters 2x",
        requires=["enhanced_best", "pca_clustering"],
        outputs=["cluster_weighted_training/metrics_comparison.csv"],
        est_minutes=1, thesis="Cluster interventions (Delta R2)",
        randomness="seed 42",
    ),
    Stage(
        name="cluster_id_onehot", flow="cluster_id_feature", flow_args=["--cluster-encoding", "onehot"],
        title="Intervention: add the cluster id as one-hot features",
        requires=["enhanced_best", "pca_clustering"],
        outputs=["cluster_id_feature_training/onehot/metrics_comparison.csv"],
        est_minutes=1, thesis="Cluster interventions (Delta R2)",
        randomness="seed 42",
    ),
    Stage(
        name="cluster_id_ordinal", flow="cluster_id_feature", flow_args=["--cluster-encoding", "ordinal"],
        title="Intervention: add the cluster rank as one ordinal feature",
        requires=["enhanced_best", "pca_clustering"],
        outputs=["cluster_id_feature_training/ordinal/metrics_comparison.csv"],
        est_minutes=1, thesis="Cluster interventions (Delta R2)",
        randomness="seed 42",
    ),
    # ------------------------------------------------------------ two signals
    Stage(
        name="synthesis", flow="synthesis",
        title="Two-signal model: GC-step statistic, center x flank decomposition, positional G+T composition",
        requires=["eda"],
        outputs=["synthesis_analysis/two_signal_model.png", "synthesis_analysis/gc_step_statistics.csv"],
        est_minutes=1, thesis="Fig 22, 23, 24c; +11.3%, d=0.26",
    ),
    # --------------------------------------------------------------------- RL
    Stage(
        name="generate_seq", flow="generate_seq",
        title="Greedy RL sequence design per center (maximisers and minimisers)",
        requires=["eda"],
        outputs=["sequence_generation/validation_candidates.csv",
                 "sequence_generation/median_center_composition.csv"],
        slow=True, est_minutes=78, thesis="Table 4, Fig 5c, Fig 26b",
        randomness="depends on the global random stream and on GPU vs CPU prediction",
    ),
    Stage(
        name="center_validation", flow="center_validation",
        title="Top centers, enrichment vs robustness, all-64 center ranking, cross-primase comparison",
        requires=["eda", "deep_eda", "robust_centers"],
        outputs=["center_validation/center_validation_summary.csv",
                 "center_validation/top10_binding_and_enrichment.png",
                 "center_validation/all_centers_ranked64.csv",
                 "center_validation/center_trinuc_all64.png"],
        outputs_with_input={"compare_config": ["center_validation/cross_primase_comparison.png"]},
        est_minutes=1, thesis="Fig 5a, 5b, 11, 12, 24b, 33",
        passes=["compare_config"],
    ),
    # ------------------------------------------------------- bench validation
    Stage(
        name="experimental_validation", flow="experimental_validation",
        title="59 genomic oligos: candidate-center density vs measured binding and activity",
        requires=["eda"],
        needs_inputs=["experimental_csv", "candidates_csv"],
        outputs=["experimental_validation/per_center_enrichment.csv",
                 "experimental_validation/rl_top8_per_motif.csv"],
        est_minutes=1, thesis="Fig 28, 29",
        passes=["experimental_csv", "candidates_csv"],
    ),
    Stage(
        name="candidate_comparison", flow="candidate_comparison",
        title="RL top-8 vs worst-4 templates against bench activity",
        requires=["eda"],
        needs_inputs=["experimental_csv", "candidates_csv"],
        outputs=["candidate_comparison/comparison_summary.csv"],
        outputs_with_input={"gel_densitometry_csv": [
            "candidate_comparison/rl_template_validation_stats.csv",
            "candidate_comparison/eda_vs_rl_rerank.csv"]},
        est_minutes=1, thesis="Fig 31, 32, Table 5",
        passes=["experimental_csv", "candidates_csv"],
    ),
    # ----------------------------------------------------------------- genome
    Stage(
        name="kmer_genome_distribution", flow="kmer_genome_distribution",
        title="k-mer occurrences and uniformity along the genome vs PBM binding",
        needs_files=["kmer_genome_distribution.genome_fasta"],
        outputs=["kmer_genome_distribution/kmer_distribution_k5.csv"],
        est_minutes=2, thesis="defense talk only",
        randomness="explicit default_rng(0)",
        optional=True,
        optional_reason="Whole-genome scanning is exploratory and is not a reported result in the thesis, either manuscript, or the supplementary information.",
    ),
    Stage(
        name="genome_recognition_frequency", flow="genome_recognition_frequency",
        title="Spacing of the RL-derived recognition word along the genome",
        needs_files=["genome_recognition_frequency.genome_fasta",
                     "genome_recognition_frequency.candidates_csv"],
        outputs=["genome_recognition_frequency/fixed_kmer_sweep.csv"],
        est_minutes=5, thesis="defense talk only",
        optional=True,
        optional_reason="Whole-genome scanning is exploratory and is not a reported result in the thesis, either manuscript, or the supplementary information.",
    ),
]

BY_NAME = {s.name: s for s in STAGES}

# The manuscript reproduction workflow: everything a reported result depends on.
DEFAULT_STAGES = [s for s in STAGES if not s.optional]
# Preserved, documented, runnable on request, and needed by no reported result.
OPTIONAL_STAGES = [s for s in STAGES if s.optional]


def stage_names() -> List[str]:
    return [s.name for s in STAGES]
