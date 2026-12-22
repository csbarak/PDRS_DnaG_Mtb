"""
Preprocessing stages of the unified pipeline: `qc` and `split`.

Both write only inside results/<run_tag>/preprocessing/. They wrap the existing
code (Pbm_preprocessing_pipeline.run_pipeline and FlowPreprocessor.process_csv)
without changing what it computes; what is new is that every input is explicit:

  * the GPR file, gain and sequence map come from the primase profile;
  * slide-defect filtering is an explicit on/off switch (the old code applied
    any *.json it found next to the GPR files);
  * a committed split is never overwritten. When one exists, the regenerated
    split is compared with it and the comparison is written to a report.

Run by run_pipeline.py as:
    python -m src.pipeline.preprocess --primase MT --step qc --results-dir results
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")

import pandas as pd

from src.pipeline.profiles import load_profile, run_tag, split_paths


def _work_dir(profile, results_dir):
    path = os.path.join(results_dir, run_tag(profile), "preprocessing")
    os.makedirs(path, exist_ok=True)
    return path


def _qc_csv(profile, work):
    pre = profile["preprocessing"]
    return os.path.join(work, f"{pre.get('qc_primase_name', profile['primase'])}_{pre.get('gain', 'NA')}_processed.csv")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_report(path, report):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"Report written: {path}")


def _load_defects(pre):
    defects = pre.get("defects") or {}
    if not defects.get("enabled"):
        print("Defect filtering: OFF (profile preprocessing.defects.enabled is false)")
        return None, {"enabled": False}
    path = defects.get("file")
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Defect filtering is enabled but the file was not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        coords = set((d["column"], d["row"]) for d in json.load(fh))
    print(f"Defect filtering: ON, {len(coords)} array positions from {path}")
    return coords, {"enabled": True, "file": path, "n_positions": len(coords)}


def run_qc(profile, results_dir):
    """Raw GPR -> QC'd per-probe table. Returns a process exit code."""
    from src.preprocessing.Pbm_preprocessing_pipeline import run_pipeline

    pre = profile["preprocessing"]
    work = _work_dir(profile, results_dir)
    report_path = os.path.join(work, "qc_report.json")
    # A `db_export` stage in this same run takes precedence: it pulled the array
    # from MongoDB and wrote it here, and that is the array QC should read.
    from src.pipeline.db_export import exported_gpr
    from_db = exported_gpr(profile, work)
    gpr = from_db or pre.get("gpr_file")
    report = {"step": "qc", "primase": profile["primase"], "gpr_file": gpr,
              "gpr_source": "mongodb export" if from_db else "raw file on disk"}
    if from_db:
        print(f"Array source: exported from MongoDB by the db_export stage ({gpr})")

    if not gpr or not os.path.exists(gpr):
        # Raw arrays are not in git. A clone can still run everything downstream
        # from the committed split, so this is a documented skip, not a failure.
        ref = pre.get("reference_qc_csv")
        have_split = all(os.path.exists(p) for p in split_paths(profile).values())
        report.update({"status": "skipped_no_raw_data",
                       "reason": f"raw GPR file not found: {gpr}",
                       "committed_split_present": have_split,
                       "reference_qc_csv_present": bool(ref and os.path.exists(ref))})
        _write_report(report_path, report)
        if not have_split:
            print("ERROR: no raw GPR file and no committed split: nothing to run on")
            return 1
        print("NOT VERIFIED: QC skipped, the raw GPR file is not available; the committed split will be used.")
        return 0

    # This dataset keeps only half the array: record what that half looks like
    # next to the half being dropped, so the cost of the decision is on the
    # record of every run and not only in a one-off analysis.
    if pre.get("qc_primase_name") == "T7":
        from src.preprocessing.Pbm_preprocessing_pipeline import half_array_comparison
        try:
            report["half_array"] = half_array_comparison(gpr)
            h = report["half_array"]
            print(f"Half-array check: medians differ by {h['median_difference_percent']}% between halves; "
                  f"the halves share {h['shared_ids']} of {h['unique_ids_upper']:,} probe ids; "
                  f"triplet composition differs by at most {h['max_triplet_share_difference_points']} "
                  f"percentage points (balanced: {h['halves_are_compositionally_balanced']})")
        except (ValueError, KeyError, OSError) as exc:
            report["half_array"] = {"error": str(exc)}
            print(f"NOT VERIFIED: the half-array check did not run: {exc}")

    defect_coords, defect_info = _load_defects(pre)
    out_csv = _qc_csv(profile, work)
    df = run_pipeline(
        gpr_file=gpr,
        output_file=out_csv,
        median_percentile=pre.get("median_percentile", 95),
        std_percentile=pre.get("std_percentile", 90),
        max_saturation_percent=pre.get("max_saturation_percent", 30),
        primase_name=pre.get("qc_primase_name", profile["primase"]),
        defect_coords=defect_coords,
    )
    if df is None or not os.path.exists(out_csv):
        report.update({"status": "rejected", "reason": "array failed a QC gate (corners or saturation); see the log"})
        _write_report(report_path, report)
        print("ERROR: QC rejected this array / gain")
        return 1

    qc = pd.read_csv(out_csv)
    report.update({
        "status": "ok", "output_csv": out_csv, "n_probes_after_qc": int(len(qc)),
        "defects": defect_info,
        "parameters": {k: pre.get(k) for k in ("median_percentile", "std_percentile", "max_saturation_percent", "gain")},
    })

    ref = pre.get("reference_qc_csv")
    if ref and os.path.exists(ref):
        ref_df = pd.read_csv(ref)
        merged = qc.merge(ref_df, on="ID", how="outer", suffixes=("", "_ref"), indicator=True)
        both = merged[merged["_merge"] == "both"]
        value_diff = int((both["median_of_medians"] - both["median_of_medians_ref"]).abs().gt(1e-6).sum())
        report["vs_reference"] = {
            "reference_csv": ref, "n_reference": int(len(ref_df)),
            "only_in_this_run": int((merged["_merge"] == "left_only").sum()),
            "only_in_reference": int((merged["_merge"] == "right_only").sum()),
            "shared_probes_with_different_value": value_diff,
            "identical": bool(len(qc) == len(ref_df) and (merged["_merge"] == "both").all() and value_diff == 0),
        }
        print(f"QC vs reference {ref}: identical={report['vs_reference']['identical']}")
    _write_report(report_path, report)
    return 0


def _compare_split(new_path, ref_path):
    """Compare a regenerated split file with the committed one, by probe ID order and score."""
    new, ref = pd.read_csv(new_path), pd.read_csv(ref_path)
    out = {"n_new": int(len(new)), "n_reference": int(len(ref)),
           "sha256_new": _sha256(new_path), "sha256_reference": _sha256(ref_path)}
    out["byte_identical"] = out["sha256_new"] == out["sha256_reference"]
    same_ids = len(new) == len(ref) and bool((new["ID"].values == ref["ID"].values).all())
    out["same_probes_same_order"] = same_ids
    out["n_probes_not_in_reference"] = int((~new["ID"].isin(set(ref["ID"]))).sum())
    if same_ids and "score" in new.columns and "score" in ref.columns:
        out["max_abs_score_difference"] = float((new["score"] - ref["score"]).abs().max())
    return out


def run_split(profile, results_dir):
    """QC table -> sequences attached, normalised, 60/20/20 split. Returns an exit code."""
    from src.preprocessing.preprocessing_for_flow import FlowPreprocessor

    pre = profile["preprocessing"]
    work = _work_dir(profile, results_dir)
    report_path = os.path.join(work, "split_report.json")
    committed = split_paths(profile)
    have_committed = all(os.path.exists(p) for p in committed.values())
    frozen = bool(pre.get("frozen_split", False))
    report = {"step": "split", "primase": profile["primase"], "dataset": profile["dataset"],
              "frozen_split": frozen, "committed_split_present": have_committed}

    qc_csv = _qc_csv(profile, work)
    if not os.path.exists(qc_csv):
        if have_committed:
            report.update({"status": "skipped_no_qc_output",
                           "reason": "no QC output from this run (raw data unavailable); using the committed split",
                           "split_sizes": {k: int(len(pd.read_csv(v))) for k, v in committed.items()}})
            _write_report(report_path, report)
            print("NOT VERIFIED: split not regenerated (no QC output from this run); using the committed split files.")
            return 0
        print(f"ERROR: QC output not found ({qc_csv}) and no committed split exists")
        return 1

    seq_map = pre.get("sequence_map")
    if not seq_map or not os.path.exists(seq_map):
        if have_committed:
            report.update({"status": "skipped_no_sequence_map",
                           "reason": f"sequence map not found: {seq_map}; using the committed split"})
            _write_report(report_path, report)
            print("NOT VERIFIED: split not regenerated (sequence map is not available); using the committed split files.")
            return 0
        print(f"ERROR: sequence map not found: {seq_map}")
        return 1

    split_dir = os.path.join(work, "splits")
    if os.path.isdir(split_dir):
        shutil.rmtree(split_dir)          # only ever our own scratch copy
    os.makedirs(split_dir)
    FlowPreprocessor().process_csv(
        input_csv=qc_csv,
        seq_csv_path=seq_map,
        output_csv=os.path.join(work, f"{profile['dataset']}_aggregated_with_seq.csv"),
        dataset_name=profile["dataset"],
        split_out_dir=split_dir,
        overwrite_splits=True,
    )
    new = split_paths(profile, data_dir=split_dir)
    report["split_sizes"] = {k: int(len(pd.read_csv(v))) for k, v in new.items()}
    report["regenerated_split_dir"] = split_dir

    if have_committed:
        comparison = {part: _compare_split(new[part], committed[part]) for part in ("train", "val", "test")}
        report["vs_committed"] = comparison
        identical = all(c["same_probes_same_order"] and c.get("max_abs_score_difference", 1) < 1e-4
                        for c in comparison.values())
        report["regenerated_matches_committed"] = identical
        report["status"] = "ok_matches_committed" if identical else "differs_from_committed"
        _write_report(report_path, report)
        if identical:
            print("Regenerated split matches the committed split. Committed files left untouched.")
            return 0
        print("NOT VERIFIED: the regenerated split DIFFERS from the committed split.")
        print("         The committed files were NOT changed; all flows keep using them.")
        print(f"         See {report_path} for the differences.")
        # A frozen split that no longer regenerates is a reproducibility finding,
        # not a reason to stop the analysis that is defined on the committed files.
        return 0 if frozen else 3

    # New primase: no committed split yet, so install the one just generated.
    # If only some of the three files exist, something was deleted by hand:
    # refuse rather than write over the files that are still there.
    existing = [p for p in committed.values() if os.path.exists(p)]
    if existing:
        report["status"] = "error_partial_committed_split"
        _write_report(report_path, report)
        print(f"ERROR: an incomplete committed split exists ({', '.join(existing)}); "
              "not overwriting it. Restore the missing file(s) or remove all three.")
        return 1
    for part in ("train", "val", "test"):
        shutil.copyfile(new[part], committed[part])
    report["status"] = "ok_installed_new_split"
    report["installed"] = committed
    _write_report(report_path, report)
    print(f"Installed new split files: {', '.join(committed.values())}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Preprocessing stages of the unified primase pipeline")
    parser.add_argument("--primase", required=True)
    parser.add_argument("--step", required=True, choices=["db_export", "qc", "split"])
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args(argv)
    profile = load_profile(args.primase)
    os.environ["PRIMASE_RESULTS_BASE"] = os.path.join(args.results_dir, run_tag(profile))
    if args.step == "db_export":
        from src.pipeline.db_export import run_db_export
        return run_db_export(profile, _work_dir(profile, args.results_dir))
    return run_qc(profile, args.results_dir) if args.step == "qc" else run_split(profile, args.results_dir)


if __name__ == "__main__":
    sys.exit(main())
