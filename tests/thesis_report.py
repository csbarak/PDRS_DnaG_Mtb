"""Print (and optionally save) the thesis-vs-run comparison table.

    python -m tests.thesis_report --results results
    python -m tests.thesis_report --results runs/e2e --out runs/e2e/THESIS_CHECK.md
"""
import argparse
import os

from tests.thesis_claims import CLAIMS, evaluate

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(results_dir, tag="primase_MT_500_train_data"):
    base = os.path.join(REPO, results_dir, tag)
    rows, counts = [], {"match": 0, "accepted": 0, "differs": 0, "missing": 0}
    for c in CLAIMS:
        status, value = evaluate(c, base)
        counts[status] += 1
        if isinstance(value, float):
            value = f"{value:.6g}"
        rows.append((c["id"], str(c["thesis"]), str(value), c["kind"], status, c["line"]))
    return rows, counts


def to_markdown(rows, counts, results_dir):
    out = [f"# Thesis numbers vs pipeline run ({results_dir})", "",
           f"{counts['match']} match, {counts['accepted']} accepted differences, {counts['differs']} differ, "
           f"{counts['missing']} not available", "",
           "| Claim | Thesis | This run | Kind | Result | thesis.tex line |", "|---|---|---|---|---|---|"]
    for r in rows:
        mark = {"match": "match", "accepted": "accepted difference", "differs": "**DIFFERS**", "missing": "not run"}[r[4]]
        out.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {mark} | {r[5]} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows, counts = build(args.results)
    text = to_markdown(rows, counts, args.results)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
