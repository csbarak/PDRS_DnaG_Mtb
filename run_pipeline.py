#!/usr/bin/env python3
"""
One command for the whole analysis of one primase.

    python run_pipeline.py --primase MT

runs the manuscript workflow in order, from the raw array file to the bench
validation: QC, split, EDA, statistics, features, clustering, models, stacking
descriptors, two-signal analysis, sequence design, bench validation.

Whole-genome scanning and the MongoDB export are optional. They reproduce no
reported result and do not run here; name one with --stages, or pass
--include-optional. See docs/OPTIONAL_INFRASTRUCTURE.md.

    python run_pipeline.py --list                       # stages and primases
    python run_pipeline.py --primase MT --dry-run       # show the commands only
    python run_pipeline.py --primase MT --skip-slow     # leave out the two long stages (model comparison, sequence design)
    python run_pipeline.py --primase MT --stages eda stats synthesis
    python run_pipeline.py --primase MT --from model_comparison
    python run_pipeline.py --primase T7 --results-dir runs/check

Adding a primase: copy config/primases/MT.yaml, edit the paths, run with its name.

The held-out test set is never evaluated by this command. The stage
`final_test_val` runs the locked model on train + validation only.

Exit code is 0 only if no stage failed. The per-stage report is written to
<results-dir>/<dataset>_train_data/_pipeline/RUN_REPORT.md.
"""
import argparse
import os
import sys


def main(argv=None):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))     # all paths in the repo are relative to its root
    from src.pipeline import profiles, runner
    from src.pipeline.stages import STAGES

    parser = argparse.ArgumentParser(description="Run the full primase analysis pipeline for one primase",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--primase", help="profile name under config/primases/ (e.g. MT, T7)")
    parser.add_argument("--results-dir", default="results", help="where results are written (default: results)")
    parser.add_argument("--stages", nargs="+", help="run only these stages")
    parser.add_argument("--from", dest="start", help="start at this stage")
    parser.add_argument("--until", help="stop after this stage")
    parser.add_argument("--skip", nargs="+", default=[], help="stages to leave out")
    parser.add_argument("--skip-slow", action="store_true", help="leave out the long stages (model_comparison, generate_seq)")
    parser.add_argument("--include-optional", action="store_true",
                        help="also run the optional stages (whole-genome scanning, MongoDB export). "
                             "They are not needed to reproduce any reported result.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--stop-on-fail", action="store_true", help="stop at the first failed stage")
    parser.add_argument("--list", action="store_true", help="list primases and stages, then exit")
    parser.add_argument("--status", action="store_true",
                        help="print what the results folder already holds and exit, without running anything")
    parser.add_argument("--resume", action="store_true",
                        help="run only what this results folder is still missing")
    parser.add_argument("--redo", nargs="+", default=[], metavar="STAGE",
                        help="with --resume: run these stages again even though they are done")
    parser.add_argument("--redo-downstream", action="store_true",
                        help="with --resume: also run again every stage that finished against a different split")
    args = parser.parse_args(argv)

    if args.list:
        print("Primases:", ", ".join(profiles.available_profiles()) or "(none)")
        print("\nStages, in run order:")
        for i, s in enumerate(STAGES, 1):
            marks = ("  [slow]" if s.slow else "") + ("  [optional]" if s.optional else "")
            print(f"  {i:>2}. {s.name:<28} ~{s.est_minutes:>4.0f} min{marks}  {s.title}")
        default = [s for s in STAGES if not s.optional]
        optional = [s for s in STAGES if s.optional]
        total = sum(s.est_minutes for s in default)
        print(f"\nThe default workflow is the {len(default)} stages not marked [optional]: "
              f"about {total / 60:.1f} h for M. tuberculosis "
              f"({sum(s.est_minutes for s in default if not s.slow):.0f} min with --skip-slow).")
        if optional:
            print(f"[optional] reproduces no reported result and is left out unless named with "
                  f"--stages or requested with --include-optional: "
                  f"{', '.join(s.name for s in optional)}.")
        return 0
    if not args.primase:
        parser.error("--primase is required (or use --list)")
    try:
        return runner.run(primase=args.primase, results_dir=args.results_dir, stage_names=args.stages,
                          start=args.start, until=args.until, skip=args.skip, skip_slow=args.skip_slow,
                          include_optional=args.include_optional,
                          seed=args.seed, dry_run=args.dry_run, stop_on_fail=args.stop_on_fail,
                          resume=args.resume, redo=args.redo, redo_downstream=args.redo_downstream,
                          status_only=args.status)
    except profiles.ProfileError as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
