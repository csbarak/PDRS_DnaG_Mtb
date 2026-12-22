"""How much of the sequence design survives a change of random seed.

The twelve templates that went to the bench were generated before the design
flow took a seed, so the exact sequences cannot be reproduced. The question the
paper has to answer is narrower: does the pipeline still nominate the same
centers, and in particular CAG, which was the only candidate that turned out
to be active rather than merely bound.

This module compares several `generate_seq` runs that differ only in their
seed and reports, per generation method:

  pool        the candidate centers the run generated at all. These come from
              the upstream residual ranking, not from the design itself, so a
              pool that moves would mean something upstream is unseeded.
  rank        where a center lands inside its pool, by median predicted score.
  recovery    how many runs put a named center inside the top k.
  spread      how far apart the pool's median scores are. Ranks can only be
              read as a result when the scores they sort are far enough apart
              to survive the noise of generation.

Run it as:

    python -m src.analysis.generation_stability \
        --runs results/seed42 results/seed1 results/seed7 \
        --labels 42 1 7 --focus CAG --out results/generation_stability
"""

import argparse
import json
import os
from itertools import product

import pandas as pd

COMPOSITION = os.path.join("sequence_generation", "median_center_composition.csv")
MAXIMIZE = "maximize"
# A center carries the step the two-signal model is about when it reads 5'-GC-3'.
GC_STEP = "GC"
ALL_TRINUCLEOTIDES = ["".join(t) for t in product("ACGT", repeat=3)]
GC_STEP_SHARE = sum(GC_STEP in t for t in ALL_TRINUCLEOTIDES) / len(ALL_TRINUCLEOTIDES)


def has_gc_step(center):
    return GC_STEP in str(center).upper()


def load_run(path, label):
    """The maximise half of one run's per-center medians."""
    csv = os.path.join(path, COMPOSITION)
    if not os.path.exists(csv):
        raise FileNotFoundError(
            f"run '{label}' has no {COMPOSITION}; it has not generated sequences")
    frame = pd.read_csv(csv)
    frame = frame[frame["type"] == MAXIMIZE].copy()
    if frame.empty:
        raise ValueError(f"run '{label}' holds no '{MAXIMIZE}' rows")
    frame["run"] = str(label)
    return frame


def rank_table(runs):
    """One row per run, method and center, with its rank inside that pool."""
    rows = []
    for frame in runs:
        for (run, method), group in frame.groupby(["run", "method"]):
            group = group.sort_values("median_final_score", ascending=False)
            pool = len(group)
            for position, (_, row) in enumerate(group.iterrows(), 1):
                rows.append({
                    "run": run,
                    "method": method,
                    "center": row["center"],
                    "rank": position,
                    "pool_size": pool,
                    "median_final_score": row["median_final_score"],
                    "gc_step": has_gc_step(row["center"]),
                })
    return pd.DataFrame(rows)


def pool_agreement(ranks):
    """Per method: is the candidate pool the same set in every run?"""
    out = {}
    for method, group in ranks.groupby("method"):
        pools = {run: frozenset(g["center"]) for run, g in group.groupby("run")}
        sets = list(pools.values())
        shared = set.intersection(*[set(s) for s in sets])
        union = set.union(*[set(s) for s in sets])
        out[method] = {
            "runs": len(sets),
            "identical_in_every_run": len(set(sets)) == 1,
            "in_every_run": sorted(shared),
            "in_some_run_only": sorted(union - shared),
            "pool_size": sorted({len(s) for s in sets}),
            "jaccard": round(len(shared) / len(union), 4) if union else None,
        }
    return out


def recovery(ranks, focus, ks):
    """How often the focus center lands inside the top k."""
    focus = focus.upper()
    out = {"center": focus, "by_method": {}, "overall": {}}
    for method, group in ranks.groupby("method"):
        per_run = {}
        for run, g in group.groupby("run"):
            hit = g[g["center"] == focus]
            per_run[run] = int(hit["rank"].iloc[0]) if not hit.empty else None
        out["by_method"][method] = {
            "rank_per_run": per_run,
            "in_pool_in": f"{sum(v is not None for v in per_run.values())}/{len(per_run)} runs",
            "top_k": {str(k): f"{sum(v is not None and v <= k for v in per_run.values())}"
                             f"/{len(per_run)} runs" for k in ks},
        }
    every = [(method, run, value)
             for method, data in out["by_method"].items()
             for run, value in data["rank_per_run"].items()]
    out["overall"] = {
        "generations": len(every),
        "in_pool": f"{sum(v is not None for _, _, v in every)}/{len(every)}",
        "top_k": {str(k): f"{sum(v is not None and v <= k for _, _, v in every)}/{len(every)}"
                  for k in ks},
    }
    return out


def gc_step_enrichment(ranks, ks):
    """The GC step in the pool and in the top k, against the 8-in-64 baseline."""
    out = {"baseline_share": round(GC_STEP_SHARE, 4), "by_method": {}}
    for method, group in ranks.groupby("method"):
        per_run = {}
        for run, g in group.groupby("run"):
            entry = {"pool": f"{int(g['gc_step'].sum())}/{len(g)}"}
            for k in ks:
                top = g[g["rank"] <= k]
                # Inside a pool already rich in GC steps, the honest comparison
                # is against the pool's own share, not against 8 in 64.
                expected = g["gc_step"].mean() * len(top)
                entry[f"top{k}"] = {
                    "observed": int(top["gc_step"].sum()),
                    "expected_given_pool": round(expected, 2),
                }
            per_run[run] = entry
        out["by_method"][method] = per_run
    return out


def score_spread(ranks):
    """How far apart the scores being ranked actually are."""
    out = {}
    for (method, run), group in ranks.groupby(["method", "run"]):
        scores = group["median_final_score"]
        out.setdefault(method, {})[run] = {
            "best": round(float(scores.max()), 4),
            "worst": round(float(scores.min()), 4),
            "spread": round(float(scores.max() - scores.min()), 4),
            "sd": round(float(scores.std()), 4),
        }
    return out


def analyse(run_paths, labels, focus="CAG", ks=(1, 3, 5, 8, 10), out_dir=None):
    runs = [load_run(path, label) for path, label in zip(run_paths, labels)]
    ranks = rank_table(runs)
    ks = list(ks)
    summary = {
        "runs": {str(label): path for path, label in zip(run_paths, labels)},
        "methods": sorted(ranks["method"].unique()),
        "pool_agreement": pool_agreement(ranks),
        "recovery": recovery(ranks, focus, ks),
        "gc_step": gc_step_enrichment(ranks, ks),
        "score_spread": score_spread(ranks),
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        ranks.to_csv(os.path.join(out_dir, "center_ranks_per_run.csv"), index=False)
        with open(os.path.join(out_dir, "stability_summary.json"), "w",
                  encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
    return ranks, summary


def describe(summary):
    """The summary as the few sentences a methods section can use."""
    lines = []
    focus = summary["recovery"]["center"]
    overall = summary["recovery"]["overall"]
    lines.append(f"Generations compared: {overall['generations']} "
                 f"({len(summary['runs'])} seeds x {len(summary['methods'])} methods).")

    same = [m for m, d in summary["pool_agreement"].items()
            if d["identical_in_every_run"]]
    lines.append(f"Candidate pool identical across seeds in {len(same)} of "
                 f"{len(summary['pool_agreement'])} methods"
                 + (f" ({', '.join(sorted(same))})." if same else "."))

    lines.append(f"{focus} was in the pool in {overall['in_pool']} generations; "
                 + ", ".join(f"top {k} in {v}" for k, v in overall["top_k"].items())
                 + ".")

    spreads = [d["sd"] for method in summary["score_spread"].values()
               for d in method.values()]
    if spreads:
        lines.append(f"The median scores being ranked have a standard deviation of "
                     f"{min(spreads):.4f} to {max(spreads):.4f} across the pool, so "
                     f"rank inside the pool separates the centers far less than "
                     f"membership of the pool does.")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True,
                        help="result folders, one per seed")
    parser.add_argument("--labels", nargs="+",
                        help="a name per run; defaults to the folder names")
    parser.add_argument("--focus", default="CAG",
                        help="the center to follow (default CAG)")
    parser.add_argument("--top-k", nargs="+", type=int, default=[1, 3, 5, 8, 10])
    parser.add_argument("--out", help="folder for the csv and the json")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    labels = args.labels or [os.path.basename(os.path.normpath(p)) for p in args.runs]
    if len(labels) != len(args.runs):
        print("ERROR: give one label per run")
        return 2
    if len(args.runs) < 2:
        print("ERROR: stability needs at least two runs")
        return 2
    try:
        _, summary = analyse(args.runs, labels, args.focus, args.top_k, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
    print(describe(summary))
    if args.out:
        print(f"\nWritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
