"""
Numbers printed in the thesis, each tied to the pipeline output that should
reproduce it.

Every claim has:
  id        short name
  thesis    the value as printed in thesis.tex (already rounded by the author)
  digits    how many decimals the thesis prints (comparison is "equal after rounding")
  line      thesis.tex line, for looking it up
  kind      "corrected"  the thesis value came from a bug that is now fixed; a
                         difference is expected and is reported, not failed
            "exact"      deterministic computation, must reproduce
            "seeded"     depends on a fixed seed and library versions; should reproduce
            "stochastic" came from an unseeded or hardware-dependent step; a
                         difference is expected and is reported, not failed
  accepted  optional. The value the current code gives where it is known to
            differ from the thesis and the author accepted the difference
            (2026-12-20: third-decimal drift, and one thesis value with no
            source). The run must then reproduce `accepted`, so a new drift
            is still caught.
  get       function(base_dir) -> value, reading files written by the pipeline

Used by tests/test_thesis_numbers.py (pytest) and by
`python -m tests.thesis_report` (prints the full comparison table).
"""
import json
import os

import pandas as pd


class Missing(Exception):
    """The pipeline output a claim needs is not there (stage not run)."""


def _p(base, *parts):
    path = os.path.join(base, *parts)
    if not os.path.exists(path):
        raise Missing(os.path.join(*parts))
    return path


def _csv(base, *parts, **kw):
    return pd.read_csv(_p(base, *parts), **kw)


def _json(base, *parts):
    with open(_p(base, *parts), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _row(df, col, value):
    hit = df[df[col] == value]
    if hit.empty:
        raise Missing(f"row {col}={value}")
    return hit.iloc[0]


# ---------------------------------------------------------------- extractors
def qc(key):
    return lambda b: _json(b, "preprocessing", "qc_report.json")[key]


def split_size(part):
    return lambda b: _json(b, "preprocessing", "split_report.json")["split_sizes"][part]


def split_matches(b):
    rep = _json(b, "preprocessing", "split_report.json")
    if "regenerated_matches_committed" not in rep:
        raise Missing("split was not regenerated in this run (no raw data)")
    return rep["regenerated_matches_committed"]


def score_stat(col):
    return lambda b: _csv(b, "eda", "score_statistics.csv")[col].iloc[0]


def top_centers(n):
    def get(b):
        df = _csv(b, "eda", "mid_kmers", "middle_kmers_statistics.csv")
        return ",".join(df.sort_values("mean", ascending=False)["mid_kmer"].head(n))
    return get


def center_mean(center):
    return lambda b: _row(_csv(b, "eda", "mid_kmers", "middle_kmers_statistics.csv"), "mid_kmer", center)["mean"]


def center_enrichment(center):
    return lambda b: _row(_csv(b, "center_validation", "center_validation_summary.csv"), "center", center)["enrichment_fold"]


def final_test(col):
    return lambda b: _csv(b, "final_test", "val_sanity_summary.csv")[col].iloc[0]


def final_gap(b):
    df = _csv(b, "final_test", "val_sanity_summary.csv")
    return df["val_r2"].iloc[0] - df["cv_r2"].iloc[0]


def model_cmp(model, col):
    return lambda b: _row(_csv(b, "model_comparison", "model_comparison.csv"), "model", model)[col]


def baseline(model, features, col):
    def get(b):
        df = _csv(b, "baseline_comparison_cv", "combined_results.csv")
        hit = df[(df["model"] == model) & (df["features"] == features)]
        if hit.empty:
            raise Missing(f"{model}/{features}")
        return hit.iloc[0][col]
    return get


def improved(model, features, col):
    def get(b):
        df = _csv(b, "improved_cluster_training", "feature_selection_comparison.csv")
        hit = df[(df["model"] == model) & (df["features"] == features)]
        if hit.empty:
            raise Missing(f"{model}/{features}")
        return hit.iloc[0][col]
    return get


def reduction(label, col):
    return lambda b: _row(_csv(b, "feature_reduction", "reduction_results.csv"), "label", label)[col]


def shape(col):
    return lambda b: _csv(b, "shape_augmented_model", "summary.csv")[col].iloc[0]


def cluster_table(b):
    """Cluster sizes and mean scores, as a label-independent signature."""
    df = _csv(b, "cluster_analysis", "cluster_assignments.csv")
    g = df.groupby("Cluster")["Score"].agg(["size", "mean"]).sort_values("mean", ascending=False)
    return ";".join(f"{int(n)}:{m:.3f}" for n, m in zip(g["size"], g["mean"]))


def n_clusters(b):
    return _csv(b, "cluster_analysis", "cluster_assignments.csv")["Cluster"].nunique()


def gc_step(group, col):
    def get(b):
        df = _csv(b, "synthesis_analysis", "gc_step_statistics.csv")
        key = "group" if "group" in df.columns else df.columns[0]
        return _row(df, key, group)[col]
    return get


def exp_center(center, col):
    return lambda b: _row(_csv(b, "experimental_validation", "per_center_enrichment.csv"), "center", center)[col]


def per_motif(motif, col):
    return lambda b: _row(_csv(b, "experimental_validation", "rl_top8_per_motif.csv"), "motif", motif)[col]


def rl_stat(metric, scale=1.0):
    return lambda b: float(_row(_csv(b, "candidate_comparison", "rl_template_validation_stats.csv"),
                                "metric", metric)["value"]) * scale


def rerank(center, col):
    return lambda b: _row(_csv(b, "candidate_comparison", "eda_vs_rl_rerank.csv"), "center", center)[col]


def rerank_table(b):
    df = _csv(b, "candidate_comparison", "eda_vs_rl_rerank.csv").sort_values("rl_rank")
    return ";".join(f"{c}:{int(e)}:{round(k)}:{cls}" for c, e, k, cls in
                    zip(df["center"], df["eda_rank"], df["measured_kau"], df["class"]))


def cluster_r2(cluster):
    return lambda b: _row(_csv(b, "cluster_diagnostics", "per_cluster_stats.csv"), "cluster", cluster)["R2_val"]


def metric_delta(b, *folder):
    """R2 of the intervention minus R2 of the baseline, from metrics_comparison.csv."""
    df = _csv(b, *folder, "metrics_comparison.csv")
    return float(_row(df, "metric", "R2")["delta"])


THESIS_TABLE5 = ("CAG:11:381:flanking-rescuable;GGA:8:213:flanking-rescuable;GCA:2:41:robust;"
                 "CAA:17:36:flanking-rescuable;GCC:3:42:robust;AGC:1:43:robust;CAT:10:51:robust;"
                 "GCG:20:100:flanking-rescuable")

THESIS_CLUSTERS = "1647:0.831;1696:0.616;1654:0.608;2088:0.574;1991:0.482;1772:0.481;2157:0.447;2097:0.329"

CLAIMS = [
    # ------------------------------------------------------------ data
    dict(id="qc_probes_after_filter", thesis=25169, digits=0, line=351, kind="exact", get=qc("n_probes_after_qc")),
    dict(id="split_train", thesis=15102, digits=0, line=351, kind="exact", get=split_size("train")),
    dict(id="split_val", thesis=5034, digits=0, line=351, kind="exact", get=split_size("val")),
    dict(id="split_test", thesis=5033, digits=0, line=351, kind="exact", get=split_size("test")),
    dict(id="split_regenerates_from_raw", thesis=True, digits=None, line=351, kind="exact", get=split_matches),
    dict(id="score_mean", thesis=0.535, digits=3, line=470, kind="exact", get=score_stat("mean")),
    dict(id="score_median", thesis=0.528, digits=3, line=470, kind="exact", get=score_stat("median")),
    dict(id="score_sd", thesis=0.228, digits=3, line=470, kind="exact", get=score_stat("std")),
    dict(id="score_p75", thesis=0.712, digits=3, line=482, kind="exact", get=score_stat("percentile_75")),
    # --------------------------------------------------------- signal 1
    dict(id="top5_centers", thesis="AGC,GCA,GCC,GCT,TGC", digits=None, line=551, kind="exact", get=top_centers(5)),
    dict(id="agc_mean_binding", thesis=0.615, digits=3, line=808, kind="exact", get=center_mean("AGC")),
    dict(id="agc_enrichment", thesis=3.55, digits=2, line=808, kind="exact", get=center_enrichment("AGC")),
    dict(id="gcc_enrichment", thesis=3.15, digits=2, line=551, kind="exact", get=center_enrichment("GCC")),
    dict(id="gc_step_n", thesis=1776, digits=0, line=808, kind="exact", get=gc_step("gc_step", "n")),
    dict(id="gc_step_mean", thesis=0.5878, digits=4, line=813, kind="exact", get=gc_step("gc_step", "mean")),
    dict(id="cg_only_n", thesis=1451, digits=0, line=808, kind="exact", get=gc_step("cg_only", "n")),
    dict(id="cg_only_mean", thesis=0.5295, digits=4, line=813, kind="exact", get=gc_step("cg_only", "mean")),
    dict(id="neither_n", thesis=11875, digits=0, line=808, kind="exact", get=gc_step("neither", "n")),
    dict(id="neither_mean", thesis=0.5280, digits=4, line=813, kind="exact", get=gc_step("neither", "mean")),
    dict(id="gc_step_delta_pct", thesis=11.3, digits=1, line=551, kind="exact", get=gc_step("gc_step", "delta_pct_vs_neither")),
    dict(id="gc_step_p_x1e24", thesis=5.2, digits=1, line=551, kind="exact",
         get=lambda b: gc_step("gc_step", "p_value")(b) * 1e24),
    dict(id="gc_step_cohens_d", thesis=0.26, digits=2, line=551, kind="exact", get=gc_step("gc_step", "cohens_d")),
    dict(id="cg_only_p", thesis=0.76, digits=2, line=808, kind="exact", get=gc_step("cg_only", "p_value")),
    # ------------------------------------------------------------ models
    dict(id="tuned_xgb_holdout_r2", thesis=0.724, digits=3, line=677, kind="seeded", get=final_test("val_r2")),
    dict(id="tuned_xgb_cv_r2", thesis=0.710, digits=3, line=677, kind="seeded", get=final_test("cv_r2")),
    dict(id="tuned_xgb_cv_sd", thesis=0.005, digits=3, line=677, kind="seeded", get=final_test("cv_r2_std")),
    dict(id="tuned_xgb_rmse", thesis=0.120, digits=3, line=643, kind="seeded", get=final_test("val_rmse")),
    dict(id="tuned_xgb_cv_holdout_gap", thesis=0.014, digits=3, line=690, kind="seeded", get=final_gap),
    dict(id="table2_tuned_xgb_holdout", thesis=0.724, digits=3, line=677, kind="seeded",
         get=model_cmp("XGBoost (Optuna)", "val_r2")),
    dict(id="table2_ebm_default_cv", thesis=0.641, digits=3, line=685, kind="seeded", get=model_cmp("EBM (default)", "cv_r2")),
    dict(id="table2_ebm_default_holdout", thesis=0.663, digits=3, line=685, kind="seeded", get=model_cmp("EBM (default)", "val_r2")),
    dict(id="table2_ebm_tuned_cv", thesis=0.649, digits=3, line=679, kind="stochastic", get=model_cmp("EBM (Optuna)", "cv_r2")),
    dict(id="table2_ebm_tuned_holdout", thesis=0.674, digits=3, line=679, kind="stochastic", get=model_cmp("EBM (Optuna)", "val_r2")),
    dict(id="table2_xgb_default_cv", accepted=0.604, thesis=0.606, digits=3, line=681, kind="seeded",
         get=baseline("XGBoost", "Combined", "cv_val_r2_mean")),
    dict(id="table2_xgb_default_holdout", accepted=0.618, thesis=0.617, digits=3, line=681, kind="seeded",
         get=baseline("XGBoost", "Combined", "holdout_val_r2")),
    dict(id="table2_xgb_composition_cv", accepted=0.569, thesis=0.570, digits=3, line=682, kind="seeded",
         get=baseline("XGBoost", "Statistical", "cv_val_r2_mean")),
    dict(id="table2_xgb_composition_holdout", accepted=0.579, thesis=0.580, digits=3, line=682, kind="seeded",
         get=baseline("XGBoost", "Statistical", "holdout_val_r2")),
    dict(id="table2_xgb_encoding_cv", thesis=0.481, digits=3, line=683, kind="seeded",
         get=baseline("XGBoost", "Structural", "cv_val_r2_mean")),
    dict(id="table2_xgb_encoding_holdout", thesis=0.494, digits=3, line=683, kind="seeded",
         get=baseline("XGBoost", "Structural", "holdout_val_r2")),
    dict(id="table2_linreg_cv", thesis=0.565, digits=3, line=684, kind="exact",
         get=baseline("Linear Regression", "Combined", "cv_val_r2_mean")),
    dict(id="table2_linreg_holdout", thesis=0.589, digits=3, line=684, kind="exact",
         get=baseline("Linear Regression", "Combined", "holdout_val_r2")),
    # RESOLVED 2026-12-27, with a residual. This entry reads an ARCHIVED comparison table
    # whose value (0.045) predates the fix, so the claim is still marked "corrected"; the
    # underlying science is no longer in doubt.
    #
    # Cause: validation probes were assigned by a different k-means fit from the one the
    # cluster-specific models were trained under, and those models are keyed by cluster ID.
    # With validation assigned by the fitted training-split scaler and k-means, the models
    # reach validation R2 0.7166, against this thesis value of 0.703 and the archived
    # globally fitted XGBoost_Optuna at 0.7054. No hyperparameter was tuned to reach it.
    #
    # Two residuals are recorded rather than smoothed over: 0.7166 supports but does not
    # exactly reproduce 0.703, and the historical 0.045 was not reproduced exactly either
    # (the stale-label path gives 0.1279). See docs/CLUSTER_LABEL_VERIFICATION.md and
    # docs/internal/SCIENTIFIC_CHANGELOG.md section 2.
    dict(id="table2_xgb_cluster_holdout", thesis=0.703, digits=3, line=678, kind="corrected",
         get=improved("XGB_Cluster", "all_330", "val_r2")),
    dict(id="fig16a_xgb_global_r2", thesis=0.723, digits=3, line=655, kind="seeded",
         get=improved("XGB_Global", "all_330", "val_r2")),
    dict(id="fig16a_xgb_global_mape", thesis=22.8, digits=1, line=655, kind="seeded",
         get=improved("XGB_Global", "all_330", "mape")),
    dict(id="fig16a_xgb_global_smape", thesis=19.4, digits=1, line=655, kind="seeded",
         get=improved("XGB_Global", "all_330", "smape")),
    # -------------------------------------------------- feature reduction
    dict(id="feature_reduction_r2_k20", accepted=0.581, thesis=0.527, digits=3, line=698, kind="seeded", get=reduction("top_20", "val_r2")),
    dict(id="feature_reduction_rmse_k20", accepted=0.148, thesis=0.157, digits=3, line=698, kind="seeded", get=reduction("top_20", "val_rmse")),
    dict(id="feature_reduction_r2_all330", accepted=0.722, thesis=0.723, digits=3, line=698, kind="seeded", get=reduction("all", "val_r2")),
    # ------------------------------------------------------ stacking model
    dict(id="stacking_baseline_r2", thesis=0.7247, digits=4, line=854, kind="seeded", get=shape("baseline_val_r2")),
    dict(id="stacking_augmented_r2", thesis=0.7304, digits=4, line=854, kind="seeded", get=shape("augmented_val_r2")),
    dict(id="stacking_gc_bias_before", thesis=0.0133, digits=4, line=854, kind="seeded", get=shape("gc_bias_baseline")),
    dict(id="stacking_gc_bias_after", thesis=0.0107, digits=4, line=854, kind="seeded", get=shape("gc_bias_augmented")),
    dict(id="stacking_total_features", thesis=372, digits=0, line=398, kind="exact", get=shape("total_augmented_features")),
    dict(id="stacking_features_added", thesis=45, digits=0, line=391, kind="exact", get=shape("shape_features_computed")),
    # ---------------------------------------------------------- clustering
    dict(id="n_clusters", thesis=8, digits=0, line=586, kind="seeded", get=n_clusters),
    dict(id="cluster_sizes_and_means", thesis=THESIS_CLUSTERS, digits=None, line=605, kind="seeded", get=cluster_table),
    # Per-cluster validation R2. The thesis values were computed with a stale cache
    # of validation cluster labels (a different partition from Table 1); the pipeline
    # now recomputes the labels from the saved clustering, so these are expected to differ.
    dict(id="cluster_c3_val_r2", thesis=0.37, digits=2, line=660, kind="corrected", get=cluster_r2(3)),
    dict(id="cluster_c4_val_r2", thesis=0.43, digits=2, line=660, kind="corrected", get=cluster_r2(4)),
    dict(id="cluster_c5_val_r2", thesis=0.47, digits=2, line=660, kind="corrected", get=cluster_r2(5)),
    dict(id="cluster_c0_val_r2", thesis=0.73, digits=2, line=660, kind="corrected", get=cluster_r2(0)),
    dict(id="cluster_c6_val_r2", thesis=0.80, digits=2, line=660, kind="corrected", get=cluster_r2(6)),
    dict(id="cluster_c7_val_r2", thesis=0.81, digits=2, line=660, kind="corrected", get=cluster_r2(7)),
    dict(id="cluster_weighting_delta_r2", thesis=0.0006, digits=4, line=660, kind="corrected",
         get=lambda b: metric_delta(b, "cluster_weighted_training")),
    dict(id="cluster_onehot_delta_r2", thesis=-0.0090, digits=4, line=660, kind="corrected",
         get=lambda b: metric_delta(b, "cluster_id_feature_training", "onehot")),
    dict(id="cluster_ordinal_delta_r2", thesis=-0.0888, digits=4, line=660, kind="corrected",
         get=lambda b: metric_delta(b, "cluster_id_feature_training", "ordinal")),
    # ------------------------------------------------------- bench (59 oligos)
    dict(id="per_motif_agc_mean_pbm", thesis=32782, digits=0, line=946, kind="exact", get=per_motif("AGC", "pbm_mean")),
    # ------------------------------------------------ bench (12 RL templates)
    dict(id="rl_top8_mean_kau", thesis=113, digits=0, line=1023, kind="exact", get=rl_stat("top_mean_long_au", 1e-3)),
    dict(id="rl_worst4_mean_kau", thesis=34, digits=0, line=1023, kind="exact", get=rl_stat("worst_mean_long_au", 1e-3)),
    dict(id="rl_top_over_worst", thesis=3.3, digits=1, line=1023, kind="exact", get=rl_stat("top_over_worst_ratio")),
    dict(id="rl_mwu_p_one_sided", thesis=0.036, digits=3, line=1023, kind="exact", get=rl_stat("mwu_p_one_sided_greater")),
    dict(id="rl_spearman_rho", thesis=0.573, digits=3, line=1023, kind="exact", get=rl_stat("spearman_rho")),
    dict(id="rl_spearman_p", thesis=0.051, digits=3, line=1023, kind="exact", get=rl_stat("spearman_p_two_sided")),
    dict(id="table5_eda_vs_rl", thesis=THESIS_TABLE5, digits=None, line=991, kind="exact", get=rerank_table),
    dict(id="agc_mean_pbm_59_oligos", thesis=32782, digits=0, line=946, kind="exact", get=exp_center("AGC", "mean_with")),
]


def evaluate(claim, base):
    """Return (status, value). status is one of match / accepted / differs / missing."""
    try:
        value = claim["get"](base)
    except Missing as exc:
        return "missing", str(exc)
    except (KeyError, IndexError) as exc:
        # the file is there but the stage did not compute this value
        # (for example QC skipped because the raw array file is not in the clone)
        return "missing", f"value not in the output: {exc}"
    thesis, digits = claim["thesis"], claim["digits"]
    if digits is None:
        ok = value == thesis
    else:
        value = float(value)
        ok = abs(value - float(thesis)) <= 0.5 * 10 ** (-digits) + 1e-9
    if not ok and digits is not None and claim.get("accepted") is not None \
            and abs(value - float(claim["accepted"])) <= 0.5 * 10 ** (-digits) + 1e-9:
        return "accepted", value
    return ("match" if ok else "differs"), value
