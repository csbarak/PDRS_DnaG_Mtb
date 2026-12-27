"""Generate the feature catalog table for the MT DnaG primase paper.

The catalog documents every engineered feature produced by the sequence
feature pipeline (src/preprocessing/features_from_pipeline.py:
create_features_from_sequence and the shape-summary features). It is the
machine-readable companion to the feature description in the paper Methods
(Supplementary "Feature Catalog").

Counts: 336 base features (188 Encoding + 148 Composition) + 45
dinucleotide stacking-geometry features = 381 total; ~330 are retained for
modelling after |r| > 0.85 correlation filtering, as reported in the paper.

Run:  python scripts/generate_feature_catalog.py
Output: docs/feature_catalog.csv
"""

import csv
import os

# One row per feature block: (category, block, n_features, region, description)
CATALOG = [
    # ---- PART 1: Encoding (structural) -- 188 ----
    ("Encoding", "center_trinucleotide_one_hot", 64, "center (positions 16-18)",
     "One-hot indicator for each of the 64 possible central trinucleotides."),
    ("Encoding", "background_nucleotide_multi_hot", 4, "flanks (outside center)",
     "Presence (0/1) of each nucleotide A/C/G/T anywhere outside the central trinucleotide."),
    ("Encoding", "position_nucleotide_one_hot", 120, "full 30-mer",
     "One-hot of the nucleotide at each of the 30 positions (30 positions x 4 nucleotides)."),
    # ---- PART 2: Composition (statistical) -- 88 ----
    ("Composition", "mononucleotide_A_fraction", 1, "full 30-mer",
     "Fraction of adenine in the 30-mer."),
    ("Composition", "dinucleotide_fractions", 8, "full 30-mer",
     "Fraction of each of 8 dinucleotides (AG, AT, CA, CG, GC, TA, TC, TG)."),
    ("Composition", "trinucleotide_fractions", 62, "full 30-mer",
     "Fraction of each trinucleotide (all 64 except ACT and GTC)."),
    ("Composition", "gc_both_present", 1, "full 30-mer",
     "1 if both G and C occur in the sequence, else 0."),
    ("Composition", "at_skew", 1, "full 30-mer",
     "AT skew = (count_A - count_T) / (count_A + count_T)."),
    ("Composition", "top_motif_counts", 10, "full 30-mer",
     "Counts of 10 enriched motifs (GGT, GTG, AGA, GTC, AAA, TCG, ACT, TAA, ATG, TAG)."),
    ("Composition", "pyrimidine_frac_and_ratio", 2, "full 30-mer",
     "Pyrimidine (C+T) fraction and purine/pyrimidine ratio."),
    ("Composition", "strong_weak_ratio", 1, "full 30-mer",
     "Strong/weak bonding ratio = (G+C) / (A+T)."),
    ("Composition", "molecular_weight", 1, "full 30-mer",
     "Sum of single-strand nucleotide molecular weights."),
    ("Composition", "tm_wallace", 1, "full 30-mer",
     "Wallace-rule melting temperature: 2*(A+T) + 4*(G+C)."),
    # ---- PART 3: Composition (enhanced / positional) -- 60 ----
    ("Composition", "positional_dinucleotide_counts", 12, "start / middle / end thirds",
     "Counts of GT, AG, AC, CT in each of the start/middle/end thirds of the 30-mer."),
    ("Composition", "shannon_entropy", 1, "full 30-mer",
     "Shannon entropy of the single-nucleotide composition."),
    ("Encoding", "flanking_nucleotide_one_hot", 8, "immediate flanks of center",
     "One-hot of the single nucleotide immediately 5' and 3' of the center (2 x 4)."),
    ("Encoding", "flanking_dinucleotide_one_hot", 32, "immediate flanks of center",
     "One-hot of the dinucleotide immediately 5' and 3' of the center (2 x 16)."),
    ("Composition", "ry_yr_bias", 1, "full 30-mer",
     "Purine-pyrimidine step bias = (RY steps - YR steps) / (L-1)."),
    ("Composition", "avg_molecular_weight_per_base", 1, "full 30-mer",
     "Total molecular weight divided by sequence length."),
    ("Composition", "flexibility_stats", 4, "full 30-mer",
     "Mean, std, max and min of the per-step dinucleotide flexibility index."),
    ("Composition", "palindrome_score", 1, "full 30-mer",
     "Fraction of positions matching the reverse complement of the sequence."),
    # ---- PART 4: The shape-augmented block -- 45 ----
    # 44 of these are dinucleotide stacking geometry; the 45th, center_has_GC_step, is a
    # binary SEQUENCE indicator, not a geometric descriptor. It is grouped here because it
    # enters the model in the same augmentation step, so the gain the augmented model shows
    # over the 330-feature baseline cannot be attributed to geometry alone.
    ("Stacking", "Roll_summaries", 11, "full / center / 5'-3' flanks",
     "Roll-angle summaries: mean, std, min, max, range, center, center steps 15-16 and 16-17, "
     "5' flank, 3' flank, and 5'-vs-3' asymmetry (Olson-1998 dinucleotide values)."),
    ("Stacking", "Twist_summaries", 11, "full / center / 5'-3' flanks",
     "Twist-angle summaries (same 11 statistics as Roll)."),
    ("Stacking", "Slide_summaries", 11, "full / center / 5'-3' flanks",
     "Slide-displacement summaries (same 11 statistics as Roll)."),
    ("Stacking", "Stacking_energy_summaries", 11, "full / center / 5'-3' flanks",
     "Base-stacking free-energy summaries (same 11 statistics as Roll)."),
    ("Stacking", "center_has_GC_step", 1, "center",
     "Binary SEQUENCE indicator, not a geometric descriptor: 1 if a GC dinucleotide step "
     "occurs at the center (positions 15-17 or 16-18), else 0. Counted in this block because "
     "it is added in the same augmentation step as the 44 stacking summaries."),
]


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "feature_catalog.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "feature_block", "n_features", "region", "description"])
        for row in CATALOG:
            w.writerow(row)

    totals = {}
    for cat, _, n, _, _ in CATALOG:
        totals[cat] = totals.get(cat, 0) + n
    grand = sum(totals.values())
    print(f"Wrote {out_path}")
    for cat, n in totals.items():
        print(f"  {cat}: {n}")
    base = totals.get("Encoding", 0) + totals.get("Composition", 0)
    print(f"  TOTAL: {grand} designed features ({base} base + "
          f"{totals.get('Stacking', 0)} in the augmented block).")
    print("  As actually fitted on M. tuberculosis 500 nM:")
    print("    baseline            330 features  (validation R2 = 0.7247)")
    print("    shape-augmented     372 features  (validation R2 = 0.7304)")
    print("    decomposition: the 45-feature block loses 2 to correlation filtering")
    print("    (Slide_max, Stacking_mean), so 43 are added; the baseline loses 1")
    print("    (avg_mw_per_base), so 329 of 330 survive; 329 + 43 = 372.")
    print("  Both figures are the 5,034-probe VALIDATION split, which was used for model\n"
          "  selection. The 5,033-probe reserved split stays unopened, so neither is an\n"
          "  independent test score.")


if __name__ == "__main__":
    main()
