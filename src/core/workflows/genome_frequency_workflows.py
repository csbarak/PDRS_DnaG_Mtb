"""
GenomeFrequencyWorkflowsMixin — genome recognition-frequency analysis.

Tests whether the two-signal recognition word (RL center set + GT-rich flank),
learned independently from PBM binding, occurs in the M. tuberculosis genome at
a spacing consistent with Okazaki-fragment size (~1-2 kb).

Honesty design (avoids the circularity that flank width / threshold are free knobs):
  - The recognition word is FIXED from the data (RL-designed candidates), never
    tuned to hit the Okazaki band.
  - The flank GT-richness threshold is ANCHORED to what the TOP sequences actually
    show, not chosen to reach 1-2 kb.
  - We report spacing across the full threshold sweep (a curve), mark the data
    anchored operating point and the Okazaki band, and compare TOP vs WORST sites
    at matched stringency so any difference is knob-independent.

A 30-mer never recurs in a 4.4 Mb genome, so the designed sequences are compressed
to their shared, recurring signature: the center trinucleotide (a discrete set) plus
the GT-richness of the surrounding flank window.
"""

import os
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# Center occupies 3 nt; in the RL design the center sits at 1-indexed positions
# 16-18 of each 30-mer (0-indexed slice 15:18).
DEFAULT_CENTER_SLICE = (15, 18)
_COMPLEMENT = str.maketrans("ACGTacgt", "TGCATGCA")


def _read_fasta(path):
    """Return the concatenated uppercase sequence of a single-record FASTA."""
    seq = []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                continue
            seq.append(line.strip())
    return "".join(seq).upper()


def _revcomp(seq):
    return seq.translate(_COMPLEMENT)[::-1]


def _gt_prefix(seq):
    """Cumulative count of G/T bases: gt[i] = #(G or T) in seq[:i]. len = N+1."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    is_gt = ((arr == ord("G")) | (arr == ord("T"))).astype(np.int64)
    out = np.zeros(len(seq) + 1, dtype=np.int64)
    np.cumsum(is_gt, out=out[1:])
    return out


def _base_prefix(seq):
    """Dict base -> cumulative count array (len N+1): pre[base][i] = #base in seq[:i]."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    pre = {}
    for b in "ACGT":
        c = np.zeros(len(seq) + 1, dtype=np.int64)
        np.cumsum((arr == ord(b)).astype(np.int64), out=c[1:])
        pre[b] = c
    return pre


def _flank_base_counts(centers, base_pre, n, window):
    """Per-center base counts over the ±window flank (center = i..i+2). Returns
    (counts dict base->array, mask) with off-genome-edge centers dropped."""
    i = centers
    mask = ((i - window) >= 0) & ((i + 3 + window) <= n)
    i = i[mask]
    counts = {}
    for b, pre in base_pre.items():
        left = pre[i] - pre[i - window]
        right = pre[i + 3 + window] - pre[i + 3]
        counts[b] = (left + right).astype(np.float64)
    return counts, mask


def _find_centers(seq, center_set):
    """All start indices where seq[i:i+3] is in center_set (overlapping)."""
    if not center_set:
        return np.empty(0, dtype=np.int64)
    pattern = "(?=(" + "|".join(sorted(center_set)) + "))"
    return np.fromiter((m.start() for m in re.finditer(pattern, seq)),
                       dtype=np.int64)


def _flank_gt_fraction(centers, gt_prefix, n, window):
    """
    For each center start i (center = i..i+2), GT-fraction over the W flanking
    bases on each side: left [i-W, i-1], right [i+3, i+2+W]. Returns (frac, mask)
    where mask drops centers whose flanks fall off the genome ends.
    """
    i = centers
    left_ok = (i - window) >= 0
    right_ok = (i + 3 + window) <= n
    mask = left_ok & right_ok
    i = i[mask]
    left_gt = gt_prefix[i] - gt_prefix[i - window]
    right_gt = gt_prefix[i + 3 + window] - gt_prefix[i + 3]
    frac = (left_gt + right_gt) / float(2 * window)
    return frac, mask


def _spacing_from_count(genome_len, n_sites):
    """Mean inter-site spacing (bp) given site count over a genome length."""
    return float(genome_len) / n_sites if n_sites > 0 else np.inf


class GenomeFrequencyWorkflowsMixin:
    """Mixin: genome recognition-frequency vs Okazaki-fragment spacing."""

    def run_genome_recognition_frequency(self, verbose=True):
        """
        Scan a genome for the data-derived recognition word and compare its
        spacing to the Okazaki-fragment reference band.

        Config (section `genome_recognition_frequency`):
          genome_fasta   : path to genome FASTA (default data/genomes/MT_H37Rv.fna)
          candidates_csv : RL candidates with Type/Center/Sequence
                           (default data/lab_validation_candidates.csv)
          flank_windows  : list of half-window sizes to report (default [3, 6, 9])
          okazaki_band   : [low, high] bp reference (default [1000, 2000])
          both_strands   : scan forward + reverse-complement (default True)

        Outputs to results/<run_tag>/genome_recognition_frequency/.
        """
        print("=" * 80)
        print("=== GENOME RECOGNITION FREQUENCY (two-signal word vs Okazaki spacing) ===")
        print("=" * 80)
        start_time = time.time()

        cfg = self.config.get("genome_recognition_frequency", {}) or {}
        genome_fasta = cfg.get("genome_fasta", "data/genomes/MT_H37Rv.fna")
        candidates_csv = cfg.get("candidates_csv", "data/lab_validation_candidates.csv")
        flank_windows = cfg.get("flank_windows", [3, 6, 9])
        okazaki_band = cfg.get("okazaki_band", [1000, 2000])
        both_strands = cfg.get("both_strands", True)

        for p in (genome_fasta, candidates_csv):
            if not os.path.exists(p):
                print(f"ERROR: required input not found: {p}")
                return None

        output_path = self._path("genome_recognition_frequency")
        os.makedirs(output_path, exist_ok=True)

        # --- Load genome -----------------------------------------------------
        genome = _read_fasta(genome_fasta)
        n = len(genome)
        gc = sum(genome.count(b) for b in "GC") / n * 100.0
        # Each strand contributes genome_len of template; both strands => 2N.
        scan_len = 2 * n if both_strands else n
        print(f"Genome: {genome_fasta}")
        print(f"  length={n:,} bp, GC={gc:.2f}%, scanning {'both strands' if both_strands else 'forward only'}")

        gt_fwd = _gt_prefix(genome)
        strands = [("+", genome, gt_fwd)]
        if both_strands:
            rc = _revcomp(genome)
            strands.append(("-", rc, _gt_prefix(rc)))

        # --- Load recognition word from RL candidates ------------------------
        cand = pd.read_csv(candidates_csv)
        cs0, cs1 = DEFAULT_CENTER_SLICE
        cand["center_from_seq"] = cand["Sequence"].str[cs0:cs1]
        top = cand[cand["Type"].str.upper() == "TOP"]
        worst = cand[cand["Type"].str.upper() == "WORST"]
        top_centers = set(top["Center"].str.upper())
        worst_centers = set(worst["Center"].str.upper())
        # GC-step centers among the TOP set (the EDA "robust" class) for context.
        gcstep_centers = {c for c in top_centers if "GC" in c}
        print(f"TOP centers ({len(top_centers)}): {sorted(top_centers)}")
        print(f"WORST centers ({len(worst_centers)}): {sorted(worst_centers)}")
        print(f"GC-step subset: {sorted(gcstep_centers)}")

        # --- 1) Center-only spacing (shows the over-prediction problem) ------
        def center_only(center_set):
            total = sum(len(_find_centers(s, center_set)) for _, s, _ in strands)
            return total, _spacing_from_count(scan_len, total)

        center_rows = []
        for name, cset in [("TOP_centers", top_centers),
                           ("GCstep_centers", gcstep_centers),
                           ("WORST_centers", worst_centers)]:
            cnt, sp = center_only(cset)
            center_rows.append({"center_set": name, "n_centers": len(cset),
                                "occurrences": cnt, "mean_spacing_bp": round(sp, 1)})
            print(f"  [center-only] {name:16s} sites={cnt:>8,}  spacing~{sp:7.1f} bp")
        center_df = pd.DataFrame(center_rows)
        center_df.to_csv(os.path.join(output_path, "center_only_spacing.csv"), index=False)

        # --- Data-anchored flank threshold (per window) ----------------------
        # The threshold is the mean flank GT-fraction of the TOP sequences at the
        # SAME window — fixed by the binding-designed sequences, not by Okazaki.
        def top_anchor(window):
            fracs = []
            for s in top["Sequence"]:
                gp = _gt_prefix(s)
                f, _ = _flank_gt_fraction(np.array([cs0]), gp, len(s), window)
                if f.size:
                    fracs.append(f[0])
            return float(np.mean(fracs)) if fracs else np.nan

        # --- 2) Flank-filtered spacing: sweep threshold, per window ----------
        sweep_rows = []
        anchor_rows = []
        thresholds = np.round(np.arange(0.0, 1.0001, 0.05), 3)
        for window in flank_windows:
            anchor = top_anchor(window)
            # collect flank GT-fractions for TOP- and WORST-center sites genome-wide
            def collect(center_set):
                vals = []
                for _, s, gp in strands:
                    c = _find_centers(s, center_set)
                    frac, _ = _flank_gt_fraction(c, gp, len(s), window)
                    vals.append(frac)
                return np.concatenate(vals) if vals else np.empty(0)

            top_fracs = collect(top_centers)
            worst_fracs = collect(worst_centers)

            for thr in thresholds:
                n_top = int((top_fracs >= thr).sum())
                n_worst = int((worst_fracs >= thr).sum())
                sweep_rows.append({
                    "flank_window": window, "gt_threshold": thr,
                    "top_sites": n_top, "top_spacing_bp": round(_spacing_from_count(scan_len, n_top), 1),
                    "worst_sites": n_worst, "worst_spacing_bp": round(_spacing_from_count(scan_len, n_worst), 1),
                })

            # spacing at the data-anchored operating point
            n_top_anchor = int((top_fracs >= anchor).sum())
            n_worst_anchor = int((worst_fracs >= anchor).sum())
            sp_top = _spacing_from_count(scan_len, n_top_anchor)
            sp_worst = _spacing_from_count(scan_len, n_worst_anchor)
            in_band = okazaki_band[0] <= sp_top <= okazaki_band[1]
            anchor_rows.append({
                "flank_window": window,
                "top_anchor_gt_fraction": round(anchor, 3),
                "top_sites_at_anchor": n_top_anchor,
                "top_spacing_at_anchor_bp": round(sp_top, 1),
                "worst_sites_at_anchor": n_worst_anchor,
                "worst_spacing_at_anchor_bp": round(sp_worst, 1),
                "top_in_okazaki_band": bool(in_band),
            })
            print(f"  [W=±{window}] TOP anchor GT-frac={anchor:.3f} -> "
                  f"TOP spacing~{sp_top:.0f} bp (Okazaki {okazaki_band[0]}-{okazaki_band[1]}: "
                  f"{'YES' if in_band else 'no'}); WORST spacing~{sp_worst:.0f} bp")

        sweep_df = pd.DataFrame(sweep_rows)
        sweep_df.to_csv(os.path.join(output_path, "flank_threshold_sweep.csv"), index=False)
        anchor_df = pd.DataFrame(anchor_rows)
        anchor_df.to_csv(os.path.join(output_path, "anchored_operating_point.csv"), index=False)

        # --- 2b) Background-corrected, T-aware flank scoring (log-odds) -------
        # GT-fraction lumps G and T; in a GC-rich genome G is abundant, so
        # "GT-rich" is not selective. Here the flank is scored as a composition
        # log-odds against the genome's own double-stranded base background, so
        # bases the TOP flanks prefer AND the genome lacks (T, A) are rewarded,
        # while abundant G/C are not. Threshold is still anchored to the TOP
        # sequences' own flank scores, never tuned to Okazaki.
        base_pre_strands = [(lab, s, _base_prefix(s)) for lab, s, _ in strands]
        cnt = {b: genome.count(b) for b in "ACGT"}
        bg_at = (cnt["A"] + cnt["T"]) / (2.0 * n)
        bg_cg = (cnt["C"] + cnt["G"]) / (2.0 * n)
        bg = {"A": bg_at, "T": bg_at, "C": bg_cg, "G": bg_cg}

        lo_sweep_rows, lo_anchor_rows, weight_rows = [], [], []
        for window in flank_windows:
            # pooled TOP-flank composition at this window -> log-odds weights
            pooled = {b: 0.0 for b in "ACGT"}
            for s in top["Sequence"]:
                bp = _base_prefix(s)
                counts, _ = _flank_base_counts(np.array([cs0]), bp, len(s), window)
                for b in "ACGT":
                    pooled[b] += float(counts[b][0]) if counts[b].size else 0.0
            tot = sum(pooled.values()) + 4 * 0.5  # Laplace pseudocount
            p_top = {b: (pooled[b] + 0.5) / tot for b in "ACGT"}
            w = {b: float(np.log2(p_top[b] / bg[b])) for b in "ACGT"}
            for b in "ACGT":
                weight_rows.append({"flank_window": window, "base": b,
                                    "top_flank_freq": round(p_top[b], 3),
                                    "genome_freq": round(bg[b], 3),
                                    "log2_odds_weight": round(w[b], 3)})

            # anchor = mean log-odds score of the TOP sequences' own flanks
            self_scores = []
            for s in top["Sequence"]:
                bp = _base_prefix(s)
                counts, _ = _flank_base_counts(np.array([cs0]), bp, len(s), window)
                if counts["A"].size:
                    self_scores.append(sum(counts[b][0] * w[b] for b in "ACGT"))
            anchor = float(np.mean(self_scores)) if self_scores else np.nan

            def collect_lo(center_set):
                vals = []
                for _, s, bp in base_pre_strands:
                    c = _find_centers(s, center_set)
                    counts, _ = _flank_base_counts(c, bp, len(s), window)
                    if counts["A"].size:
                        vals.append(sum(counts[b] * w[b] for b in "ACGT"))
                return np.concatenate(vals) if vals else np.empty(0)

            top_scores = collect_lo(top_centers)
            worst_scores = collect_lo(worst_centers)

            lo = np.floor(min(top_scores.min() if top_scores.size else 0.0,
                              worst_scores.min() if worst_scores.size else 0.0))
            hi = np.ceil(max(top_scores.max() if top_scores.size else 1.0,
                             worst_scores.max() if worst_scores.size else 1.0))
            for thr in np.round(np.linspace(lo, hi, 25), 3):
                n_top = int((top_scores >= thr).sum())
                n_worst = int((worst_scores >= thr).sum())
                lo_sweep_rows.append({
                    "flank_window": window, "logodds_threshold": float(thr),
                    "top_sites": n_top, "top_spacing_bp": round(_spacing_from_count(scan_len, n_top), 1),
                    "worst_sites": n_worst, "worst_spacing_bp": round(_spacing_from_count(scan_len, n_worst), 1),
                })

            n_top_anchor = int((top_scores >= anchor).sum())
            n_worst_anchor = int((worst_scores >= anchor).sum())
            sp_top = _spacing_from_count(scan_len, n_top_anchor)
            sp_worst = _spacing_from_count(scan_len, n_worst_anchor)
            in_band = okazaki_band[0] <= sp_top <= okazaki_band[1]
            lo_anchor_rows.append({
                "flank_window": window,
                "top_anchor_logodds": round(anchor, 3),
                "top_sites_at_anchor": n_top_anchor,
                "top_spacing_at_anchor_bp": round(sp_top, 1),
                "worst_sites_at_anchor": n_worst_anchor,
                "worst_spacing_at_anchor_bp": round(sp_worst, 1),
                "top_in_okazaki_band": bool(in_band),
            })
            print(f"  [W=±{window}] (log-odds) weights T={w['T']:+.2f} A={w['A']:+.2f} "
                  f"G={w['G']:+.2f} C={w['C']:+.2f}; TOP anchor={anchor:.2f} -> "
                  f"TOP spacing~{sp_top:.0f} bp (Okazaki: {'YES' if in_band else 'no'}); "
                  f"WORST spacing~{sp_worst:.0f} bp")

        lo_sweep_df = pd.DataFrame(lo_sweep_rows)
        lo_sweep_df.to_csv(os.path.join(output_path, "flank_logodds_sweep.csv"), index=False)
        lo_anchor_df = pd.DataFrame(lo_anchor_rows)
        lo_anchor_df.to_csv(os.path.join(output_path, "anchored_operating_point_logodds.csv"), index=False)
        pd.DataFrame(weight_rows).to_csv(
            os.path.join(output_path, "flank_composition_vs_genome.csv"), index=False)

        # --- 3) Figures: spacing vs threshold (GT-fraction and log-odds) -----
        self._plot_genome_frequency(sweep_df, anchor_df, flank_windows,
                                    okazaki_band, output_path)
        self._plot_logodds(lo_sweep_df, lo_anchor_df, flank_windows,
                           okazaki_band, output_path)

        # --- 4) fixed_kmer mode: fixed words from PBM, real k-mer search ------
        fk_sweep_df, fk_anchor_df = (None, None)
        strand_seqs = [s for _, s, _ in strands]
        if cfg.get("run_fixed_kmer", True):
            fk_sweep_df, fk_anchor_df = self._fixed_kmer_analysis(
                strand_seqs, scan_len, okazaki_band, output_path)

        # --- 5) center_plus_flank_kmer: representative center + best flank k-mer
        cf_df = None
        if cfg.get("run_center_flank_kmer", True):
            cf_df = self._center_flank_kmer_analysis(
                strand_seqs, scan_len, okazaki_band, output_path)

        elapsed = time.time() - start_time
        print(f"GENOME RECOGNITION FREQUENCY completed in {elapsed:.1f}s")
        print(f"Output: {output_path}")
        return {"center_spacing": center_df, "anchored": anchor_df, "sweep": sweep_df,
                "logodds_anchored": lo_anchor_df, "logodds_sweep": lo_sweep_df,
                "fixed_kmer_anchor": fk_anchor_df, "fixed_kmer_sweep": fk_sweep_df,
                "center_flank_kmer": cf_df,
                "genome_len": n, "gc_percent": gc}

    def _plot_genome_frequency(self, sweep_df, anchor_df, flank_windows,
                               okazaki_band, output_path):
        """One panel per flank window: spacing-vs-threshold for TOP and WORST,
        with the Okazaki band shaded and the data-anchored point marked."""
        nW = len(flank_windows)
        fig, axes = plt.subplots(1, nW, figsize=(5.2 * nW, 4.6), squeeze=False)
        for ax, window in zip(axes[0], flank_windows):
            sub = sweep_df[sweep_df["flank_window"] == window]
            ax.axhspan(okazaki_band[0], okazaki_band[1], color="0.85",
                       label=f"Okazaki ~{okazaki_band[0]}-{okazaki_band[1]} bp")
            ax.plot(sub["gt_threshold"], sub["top_spacing_bp"], "-o", ms=3,
                    color="#1f77b4", label="TOP centers + flank")
            ax.plot(sub["gt_threshold"], sub["worst_spacing_bp"], "-s", ms=3,
                    color="#d62728", label="WORST centers + flank")
            arow = anchor_df[anchor_df["flank_window"] == window].iloc[0]
            ax.axvline(arow["top_anchor_gt_fraction"], color="green", ls="--", lw=1.2,
                       label=f"TOP data anchor ({arow['top_anchor_gt_fraction']:.2f})")
            ax.scatter([arow["top_anchor_gt_fraction"]], [arow["top_spacing_at_anchor_bp"]],
                       color="green", zorder=5, s=40)
            ax.set_yscale("log")
            ax.set_xlabel("flank GT-fraction threshold")
            ax.set_ylabel("mean inter-site spacing (bp, log)")
            ax.set_title(f"flank window = ±{window} nt")
            ax.legend(fontsize=7, loc="upper left")
        fig.suptitle("Recognition-word spacing in the M. tuberculosis genome vs Okazaki size",
                     fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(os.path.join(output_path, "spacing_vs_threshold.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _plot_logodds(self, sweep_df, anchor_df, flank_windows,
                      okazaki_band, output_path):
        """Same as the GT-fraction panel but x is the background-corrected flank
        log-odds score (T/A rewarded against the GC-rich genome)."""
        nW = len(flank_windows)
        fig, axes = plt.subplots(1, nW, figsize=(5.2 * nW, 4.6), squeeze=False)
        for ax, window in zip(axes[0], flank_windows):
            sub = sweep_df[sweep_df["flank_window"] == window]
            ax.axhspan(okazaki_band[0], okazaki_band[1], color="0.85",
                       label=f"Okazaki ~{okazaki_band[0]}-{okazaki_band[1]} bp")
            ax.plot(sub["logodds_threshold"], sub["top_spacing_bp"], "-o", ms=3,
                    color="#1f77b4", label="TOP centers + flank")
            ax.plot(sub["logodds_threshold"], sub["worst_spacing_bp"], "-s", ms=3,
                    color="#d62728", label="WORST centers + flank")
            arow = anchor_df[anchor_df["flank_window"] == window].iloc[0]
            ax.axvline(arow["top_anchor_logodds"], color="green", ls="--", lw=1.2,
                       label=f"TOP data anchor ({arow['top_anchor_logodds']:.2f})")
            ax.scatter([arow["top_anchor_logodds"]], [arow["top_spacing_at_anchor_bp"]],
                       color="green", zorder=5, s=40)
            ax.set_yscale("log")
            ax.set_xlabel("flank composition log-odds vs genome (bits)")
            ax.set_ylabel("mean inter-site spacing (bp, log)")
            ax.set_title(f"flank window = ±{window} nt")
            ax.legend(fontsize=7, loc="upper left")
        fig.suptitle("Background-corrected (T-aware) recognition-word spacing vs Okazaki size",
                     fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(os.path.join(output_path, "spacing_vs_threshold_logodds.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _fixed_kmer_analysis(self, strand_seqs, scan_len, okazaki_band, output_path):
        """
        fixed_kmer mode: instead of a loose compositional filter, use FIXED words
        taken from the data. Rank every k-mer (L in k_values) by its mean binding
        in the PBM training set, keep those above a binding cutoff (a fixed set),
        search the genome for that set, and report spacing. The cutoff is anchored
        to the PBM strong-binder level, never tuned to Okazaki.
        """
        fk = (self.config.get("genome_recognition_frequency", {}) or {}).get("fixed_kmer", {}) or {}
        k_values = fk.get("k_values", [5, 6, 7, 8])
        min_count = fk.get("min_kmer_count", 10)
        sb_pct = fk.get("strong_binder_percentile", 90)

        seq_col = self.config.get("sequence_column", "Sequence")
        tgt_col = self.config.get("target_column", "score")
        if getattr(self, "data", None) is not None and seq_col in getattr(self, "data", {}):
            seqs = self.data[seq_col].astype(str).values
            scores = self.data[tgt_col].astype(float).values
        else:
            df = pd.read_csv(self.config.get("data_path"))
            seqs = df[seq_col].astype(str).values
            scores = df[tgt_col].astype(float).values

        anchor_T = float(np.percentile(scores, sb_pct))
        print(f"  [fixed_kmer] {len(seqs):,} probes; strong-binder anchor "
              f"(p{sb_pct} probe score) = {anchor_T:.3f}")

        sweep_rows, example_rows, anchor_rows = [], [], []
        for k in k_values:
            # mean binding per k-mer (presence-based across probes)
            sums, counts = {}, {}
            for s, sc in zip(seqs, scores):
                for kmer in {s[i:i + k] for i in range(len(s) - k + 1)}:
                    sums[kmer] = sums.get(kmer, 0.0) + sc
                    counts[kmer] = counts.get(kmer, 0) + 1
            rows = [(km, sums[km] / counts[km], counts[km])
                    for km in sums if counts[km] >= min_count]
            if not rows:
                continue
            kdf = pd.DataFrame(rows, columns=["kmer", "mean_binding", "probe_count"])
            # only words that could ever be selected (cutoff grid starts at 0.5)
            kdf = kdf[kdf["mean_binding"] >= 0.5].sort_values("mean_binding", ascending=False)
            if kdf.empty:
                continue
            # genome occurrences per candidate (both strands), cached
            gcount = {km: sum(s.count(km) for s in strand_seqs) for km in kdf["kmer"]}
            kdf["genome_occurrences"] = kdf["kmer"].map(gcount)

            for _, r in kdf.head(15).iterrows():
                example_rows.append({"k": k, "kmer": r["kmer"],
                                     "mean_binding": round(r["mean_binding"], 3),
                                     "probe_count": int(r["probe_count"]),
                                     "genome_occurrences": int(r["genome_occurrences"])})

            grid = np.round(np.arange(0.5, min(0.901, kdf["mean_binding"].max() + 1e-9), 0.05), 3)
            for T in grid:
                sel = kdf[kdf["mean_binding"] >= T]
                n_sites = int(sel["genome_occurrences"].sum())
                sweep_rows.append({"k": k, "mean_binding_cutoff": float(T),
                                   "n_kmers": int(len(sel)), "genome_sites": n_sites,
                                   "spacing_bp": round(_spacing_from_count(scan_len, n_sites), 1)})

            sel = kdf[kdf["mean_binding"] >= anchor_T]
            n_sites = int(sel["genome_occurrences"].sum())
            sp = _spacing_from_count(scan_len, n_sites)
            in_band = okazaki_band[0] <= sp <= okazaki_band[1]
            anchor_rows.append({"k": k, "anchor_cutoff": round(anchor_T, 3),
                                "n_kmers": int(len(sel)), "genome_sites": n_sites,
                                "spacing_at_anchor_bp": round(sp, 1),
                                "in_okazaki_band": bool(in_band)})
            print(f"    k={k}: {len(kdf):>5} candidate k-mers (>= {min_count} probes, mean>=0.5); "
                  f"at anchor T={anchor_T:.2f} -> {len(sel)} k-mers, spacing~{sp:.0f} bp "
                  f"(Okazaki: {'YES' if in_band else 'no'})")

        sweep_df = pd.DataFrame(sweep_rows)
        sweep_df.to_csv(os.path.join(output_path, "fixed_kmer_sweep.csv"), index=False)
        pd.DataFrame(example_rows).to_csv(
            os.path.join(output_path, "fixed_kmer_top_examples.csv"), index=False)
        anchor_df = pd.DataFrame(anchor_rows)
        anchor_df.to_csv(os.path.join(output_path, "fixed_kmer_anchor.csv"), index=False)
        self._plot_fixed_kmer(sweep_df, anchor_df, okazaki_band, output_path)
        return sweep_df, anchor_df

    def _plot_fixed_kmer(self, sweep_df, anchor_df, okazaki_band, output_path):
        """Spacing vs binding-cutoff, one line per k, Okazaki band + anchor marked."""
        if sweep_df.empty:
            return
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        ax.axhspan(okazaki_band[0], okazaki_band[1], color="0.85",
                   label=f"Okazaki ~{okazaki_band[0]}-{okazaki_band[1]} bp")
        for k in sorted(sweep_df["k"].unique()):
            sub = sweep_df[sweep_df["k"] == k]
            ax.plot(sub["mean_binding_cutoff"], sub["spacing_bp"], "-o", ms=3, label=f"k = {k}")
        if not anchor_df.empty:
            ax.axvline(anchor_df["anchor_cutoff"].iloc[0], color="green", ls="--", lw=1.2,
                       label=f"strong-binder anchor ({anchor_df['anchor_cutoff'].iloc[0]:.2f})")
        ax.set_yscale("log")
        ax.set_xlabel("k-mer mean-binding cutoff (PBM)")
        ax.set_ylabel("mean inter-site spacing (bp, log)")
        ax.set_title("Fixed binding-defined k-mers: genome spacing vs Okazaki size")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(output_path, "fixed_kmer_spacing.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------ #
    #  k-mer genome-distribution map (3-axis RadViz, Barak's figure)      #
    # ------------------------------------------------------------------ #
    def run_kmer_genome_distribution(self, verbose=True):
        """
        Reproduce Barak's 3-axis k-mer distribution figure.

        For every k-mer (default k=4 and k=5) three quantities are computed and
        shown on a 3-anchor RadViz projection (three arrows at 120 deg):
          1. number of occurrences  in the M. tuberculosis genome (both strands),
          2. variance of occurrences across genome windows (how unevenly the
             k-mer is spread along the 4.4 Mb chromosome),
          3. PBM mean binding of the k-mer -- the data-derived replacement for the
             original "attention score" axis (how strongly the primase prefers it).

        Each k-mer is placed by the balance of its three (normalised) values, so a
        k-mer dominated by high binding is pulled toward the binding anchor exactly
        as the GT/TG-rich words sit near "attention" in Barak's figure. The
        strongest binders are highlighted and labelled.

        Config (section `kmer_genome_distribution`):
          genome_fasta    : genome FASTA (default: genome_recognition_frequency's, else data/genomes/MT_H37Rv.fna)
          k_values        : k-mer lengths to render (default [4, 5])
          window_bp       : genome window size for the variance axis (default 10000)
          n_highlight     : how many top-binding k-mers to label (default 8)
          min_probe_count : min PBM probes containing a k-mer for a stable binding mean (default 10)

        One PNG + one CSV per k under results/<run_tag>/kmer_genome_distribution/.
        """
        print("=" * 80)
        print("=== K-MER GENOME DISTRIBUTION (occurrences x variance x PBM binding) ===")
        print("=" * 80)
        start_time = time.time()

        cfg = self.config.get("kmer_genome_distribution", {}) or {}
        grf = self.config.get("genome_recognition_frequency", {}) or {}
        genome_fasta = cfg.get("genome_fasta") or grf.get("genome_fasta", "data/genomes/MT_H37Rv.fna")
        k_values = cfg.get("k_values", [4, 5])
        window_bp = int(cfg.get("window_bp", 10000))
        n_highlight = int(cfg.get("n_highlight", 8))
        min_probe_count = int(cfg.get("min_probe_count", 10))
        organism = cfg.get("organism_label", "M. tuberculosis")
        render_3d = bool(cfg.get("render_3d", True))
        okazaki_band = cfg.get("okazaki_band", [1000, 2000])
        # what to call the shaded band; defaults to the bacterial Okazaki reference,
        # but e.g. T7 (a 40 kb phage) sets its own primase-site-spacing band instead.
        band_label = cfg.get("band_label", "Okazaki band")
        # recognition-ideal core motif + flanks (organism-specific): GC step for
        # M. tuberculosis, the GTC recognition triplet for T7. The red "ideal" series
        # is built from this, so the figure fits each organism's own biology.
        ideal_center = str(cfg.get("ideal_center", "GC")).upper()
        ideal_flanks = str(cfg.get("ideal_flanks", "GT")).upper()
        flank_pretty = "/".join(sorted(set(ideal_flanks)))
        self._ideal_label = f"{ideal_center} centre + {flank_pretty} flanks"
        # circular genome map (one ring per word). Words are named explicitly in
        # config because the ring set is an argument, not a ranking: it pairs the
        # CAG winner against the comparators it must beat on evenness.
        circos_kmers = cfg.get("circos_rings") or cfg.get("circos_kmers") or []
        circos_k = int(cfg.get("circos_k", 5))
        circos_window_bp = int(cfg.get("circos_window_bp", 1000))
        # centres to run the occurrence-matched uniformity control on
        uniformity_control_centers = [str(c).upper() for c in
                                      (cfg.get("uniformity_control_centers") or [])]
        # PBM-blind genome-first screen: rank every word on genome structure alone
        circos_null_word = str(cfg.get("circos_null_word", "") or "").upper()
        blind_screen = bool(cfg.get("blind_screen", False))
        blind_screen_window = int(cfg.get("blind_screen_window_bp", 1500))
        extra_center = cfg.get("extra_center")  # e.g. "CAG": mark words with this centred triplet
        self._extra_center_label = str(extra_center).upper() if extra_center else "extra-centre"
        candidates_csv = cfg.get("candidates_csv",
                                 (self.config.get("genome_recognition_frequency", {}) or {})
                                 .get("candidates_csv", "data/lab_validation_candidates.csv"))

        if not os.path.exists(genome_fasta):
            print(f"ERROR: genome FASTA not found: {genome_fasta}")
            return None

        output_path = self._path("kmer_genome_distribution")
        os.makedirs(output_path, exist_ok=True)

        # --- genome -> integer codes (A,C,G,T -> 0..3; other -> -1) ----------
        genome = _read_fasta(genome_fasta)
        n = len(genome)
        gc = sum(genome.count(b) for b in "GC") / n * 100.0
        print(f"Genome: {genome_fasta}  length={n:,} bp  GC={gc:.2f}%  window={window_bp:,} bp")
        lut = np.full(256, -1, dtype=np.int64)
        for i, b in enumerate("ACGT"):
            lut[ord(b)] = i
        codes = lut[np.frombuffer(genome.encode("ascii"), dtype=np.uint8)]

        # --- PBM probes (for the binding axis) -------------------------------
        seq_col = self.config.get("sequence_column", "Sequence")
        tgt_col = self.config.get("target_column", "score")
        if getattr(self, "data", None) is not None and seq_col in getattr(self, "data", {}):
            seqs = self.data[seq_col].astype(str).values
            scores = self.data[tgt_col].astype(float).values
        else:
            df = pd.read_csv(self.config.get("data_path"))
            seqs = df[seq_col].astype(str).values
            scores = df[tgt_col].astype(float).values
        print(f"PBM probes for binding axis: {len(seqs):,}")

        results = {}
        for k in k_values:
            print(f"\n--- k = {k} ({4 ** k} possible words) ---")
            K = 4 ** k
            pow4 = (4 ** np.arange(k - 1, -1, -1)).astype(np.int64)

            # rolling k-mer id + window index along the forward strand
            L = n - k + 1
            ids = np.zeros(L, dtype=np.int64)
            ok = np.ones(L, dtype=bool)
            for j in range(k):
                cj = codes[j:j + L]
                ids += np.where(cj >= 0, cj, 0) * pow4[j]
                ok &= cj >= 0
            win = (np.arange(L) // window_bp)
            n_windows = int(win.max()) + 1
            mat = np.zeros((K, n_windows), dtype=np.float64)
            np.add.at(mat, (ids[ok], win[ok]), 1.0)

            # double-stranded per-window counts (k-mer + its reverse complement)
            rc = np.array([self._revcomp_id(i, k) for i in range(K)], dtype=np.int64)
            ds = mat + mat[rc]
            occ = ds.sum(axis=1)                    # total occurrences (both strands)
            var = ds.var(axis=1)                    # variance across genome windows
            mean_per_win = occ / n_windows
            fano = np.divide(var, mean_per_win, out=np.zeros_like(var),
                             where=mean_per_win > 0)

            # PBM mean binding per k-mer (presence-based across probes)
            sums = np.zeros(K)
            cnts = np.zeros(K)
            for s, sc in zip(seqs, scores):
                present = set()
                for i in range(len(s) - k + 1):
                    idx = self._kmer_to_id(s[i:i + k])
                    if idx >= 0:
                        present.add(idx)
                for idx in present:
                    sums[idx] += sc
                    cnts[idx] += 1
            mean_bind = np.divide(sums, cnts, out=np.full(K, np.nan), where=cnts > 0)

            kmers = np.array([self._id_to_kmer(i, k) for i in range(K)])
            df = pd.DataFrame({
                "kmer": kmers, "k": k,
                "genome_occurrences": occ.astype(int),
                "occurrence_variance": np.round(var, 3),
                "fano_factor": np.round(fano, 3),
                "mean_pbm_binding": np.round(mean_bind, 4),
                "probe_count": cnts.astype(int),
            })
            # keep words with a stable binding estimate and a genome presence
            df = df[(df["probe_count"] >= min_probe_count) & (df["genome_occurrences"] > 0)].copy()
            df = df.reset_index(drop=True)

            # 3-anchor RadViz coordinates (occ, var -> log1p; binding -> linear)
            def _nrm(x):
                x = np.asarray(x, dtype=float)
                lo, hi = np.nanmin(x), np.nanmax(x)
                return (x - lo) / (hi - lo + 1e-12)
            f_occ = _nrm(np.log1p(df["genome_occurrences"].values))
            f_var = _nrm(np.log1p(df["occurrence_variance"].values))
            f_bind = _nrm(df["mean_pbm_binding"].values)
            angles = np.deg2rad([120.0, 240.0, 0.0])          # occ(up-left) / var(down-left) / binding(right)
            anchors = np.column_stack([np.cos(angles), np.sin(angles)])
            W = np.vstack([f_occ, f_var, f_bind])              # 3 x N
            denom = W.sum(axis=0) + 1e-12
            xy = (anchors.T @ W) / denom                       # 2 x N
            df["radviz_x"], df["radviz_y"] = xy[0], xy[1]

            order = df["mean_pbm_binding"].values.argsort()[::-1]
            hi_idx = order[:n_highlight]
            df["is_highlight"] = False
            df.loc[hi_idx, "is_highlight"] = True

            # recognition-ideal words: a centred core motif + flanks (our model's
            # target word). Shown alongside the empirical top binders so the figure
            # contrasts the flank-only signal with the full two-signal word. The core
            # is organism-specific: GC step for M. tuberculosis, GTC for T7.
            ideal_set = self._two_signal_ideal_kmers(k, ideal_center, ideal_flanks)
            df["two_signal_ideal"] = df["kmer"].isin(ideal_set)

            # optional comparison series: words carrying a given centred triplet
            # (e.g. CAG, the wet-lab activation winner) to see where it lands.
            if extra_center:
                s = (k - 3) // 2
                df["extra_center_word"] = (
                    df["kmer"].str[s:s + 3].str.upper() == extra_center.upper())
            else:
                df["extra_center_word"] = False

            csv_path = os.path.join(output_path, f"kmer_distribution_k{k}.csv")
            df.sort_values("mean_pbm_binding", ascending=False).to_csv(csv_path, index=False)
            self._plot_kmer_distribution(df, k, anchors, output_path, organism)
            self._plot_okazaki_candidates(df, k, output_path, organism, 2 * n,
                                          okazaki_band, extra_center, band_label)
            self._plot_genome_uniformity(df, k, output_path, organism, 2 * n,
                                         okazaki_band, extra_center, band_label)
            if candidates_csv and os.path.exists(candidates_csv):
                self._rl_candidate_okazaki_check(df, k, candidates_csv, output_path,
                                                 organism, 2 * n, okazaki_band, band_label)
                self._rl_okazaki_gc_control(df, k, candidates_csv, output_path,
                                            2 * n, okazaki_band)
            if circos_null_word and k == circos_k:
                self._plot_circos_null_comparison(ids, ok, n, k, output_path,
                                                  circos_null_word, circos_window_bp)
            if blind_screen:
                self._okazaki_blind_screen(ids, ok, n, k, output_path, df,
                                           okazaki_band, blind_screen_window,
                                           candidates_csv)
            if uniformity_control_centers:
                self._uniformity_frequency_control(df, k, output_path,
                                                   uniformity_control_centers)
            if circos_kmers and k == circos_k:
                self._plot_circos_rings(ids, ok, n, k, output_path, organism,
                                        circos_kmers, circos_window_bp, df)
            if render_3d:
                self._plot_kmer_distribution_3d(df, k, output_path, organism, n_highlight)
            top_lbl = ", ".join(df.loc[hi_idx, "kmer"].tolist())
            print(f"  {len(df)} k-mers plotted; top binders: {top_lbl}")
            print(f"  -> {csv_path}")
            results[k] = df

        print(f"\nDONE in {time.time() - start_time:.1f}s -> {output_path}")
        return results

    @staticmethod
    def _revcomp_id(idx, k):
        """Reverse-complement of a base-4 k-mer id (A0 C1 G2 T3)."""
        r = 0
        for _ in range(k):
            r = (r << 2) | (3 - (idx & 3))
            idx >>= 2
        return r

    @staticmethod
    def _kmer_to_id(km):
        """Base-4 id of a k-mer string, or -1 if it holds a non-ACGT base."""
        code = {"A": 0, "C": 1, "G": 2, "T": 3}
        idx = 0
        for ch in km:
            c = code.get(ch, -1)
            if c < 0:
                return -1
            idx = (idx << 2) | c
        return idx

    @staticmethod
    def _id_to_kmer(idx, k):
        bases = "ACGT"
        out = []
        for _ in range(k):
            out.append(bases[idx & 3])
            idx >>= 2
        return "".join(reversed(out))

    @staticmethod
    def _two_signal_ideal_kmers(k, centre="GC", flanks="GT"):
        """
        Recognition-ideal words: a centred core motif with every flanking position
        drawn from `flanks`. The core is placed centrally via start=(k-m+1)//2, which
        for the default GC step reproduces the original M. tuberculosis behaviour
        (k=4 -> [GT]GC[GT]; k=5 -> [GT][GT]GC[GT]). Set a different core per organism,
        e.g. T7's recognition triplet centre="GTC" gives k=5 -> [GT]GTC[GT].
        """
        from itertools import product
        m = len(centre)
        if k < m:
            return set()
        start = (k - m + 1) // 2
        left, right = start, k - m - start
        if left < 0 or right < 0:
            return set()
        return {"".join(lf) + centre + "".join(rf)
                for lf in product(flanks, repeat=left)
                for rf in product(flanks, repeat=right)}

    def _plot_kmer_distribution(self, df, k, anchors, output_path, organism="M. tuberculosis"):
        """RadViz-style 3-axis scatter reproducing Barak's k-mer figure."""
        labels = [
            "Mers distribution on the genome\n(number of occurrences)",  # anchor 0
            "Mers distribution on the genome\n(variance of occurrences)",  # anchor 1
            "PBM mean binding",                                            # anchor 2 (was attention)
        ]
        ha = ["right", "right", "left"]
        va = ["bottom", "top", "center"]

        fig, ax = plt.subplots(figsize=(13.0, 7.5))
        x, y = df["radviz_x"].values, df["radviz_y"].values
        c = df["mean_pbm_binding"].values
        hl = df["is_highlight"].values

        # background cloud, coloured by binding (blue low -> green high)
        crange = np.ptp(c) + 1e-12
        ax.scatter(x[~hl], y[~hl], s=42, facecolors="none",
                   edgecolors=plt.cm.winter((c[~hl] - c.min()) / crange),
                   linewidths=1.1, zorder=2)
        # PBM binding is now the right (X-like) anchor, so both highlight groups sit
        # on the right. Labels go in two right-hand columns (top PBM lower, two-signal
        # upper) with leader lines; CAG-centred words are shown as blue triangles.
        RCOL = 1.55
        hx, hy = x[hl], y[hl]
        hk = df.loc[hl, "kmer"].tolist()
        ax.scatter(hx, hy, s=55, c="olive", edgecolors="k", linewidths=0.6, zorder=4)
        order_y = np.argsort(hy)
        lab_y = np.linspace(-1.15, -0.10, len(hk))
        for rank, idx in enumerate(order_y):
            ax.annotate(hk[idx], xy=(hx[idx], hy[idx]), xytext=(RCOL, lab_y[rank]),
                        fontsize=9, fontweight="bold", ha="left", va="center",
                        bbox=dict(boxstyle="round,pad=0.16", fc="yellow",
                                  ec="none", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6,
                                        shrinkA=2, shrinkB=2), zorder=5)

        # CAG-centred words: blue triangles, labelled with leader lines into a LEFT
        # column (both right-hand columns are already taken by the other two series).
        # Only the strongest binders are named, since the class has 16 words at k=5
        # and 56 at k=6; each label carries the word's G+C composition, so the
        # centre's identity can be read against the GC-rich background directly.
        ec = ((df["extra_center_word"].values if "extra_center_word" in df.columns
               else np.zeros(len(df), dtype=bool)) & (~hl))
        if ec.any():
            ax.scatter(x[ec], y[ec], s=48, marker="^", facecolors="none",
                       edgecolors="blue", linewidths=1.0, zorder=3)
            LCOL = -1.62
            ex, ey = x[ec], y[ec]
            eb = df.loc[ec, "mean_pbm_binding"].values
            ek = df.loc[ec, "kmer"].tolist()
            ecap = min(6, len(ek))
            esel = np.argsort(eb)[::-1][:ecap]     # strongest binders of the class
            sx_e, sy_e = ex[esel], ey[esel]
            sk_e = [ek[i] for i in esel]
            sb_e = eb[esel]
            by_y_e = np.argsort(sy_e)
            lab_y3 = np.linspace(-1.05, 1.05, ecap)
            for rank, idx in enumerate(by_y_e):
                w = sk_e[idx]
                gc_pct = 100.0 * sum(ch in "GC" for ch in w) / len(w)
                ax.annotate(f"{w}  {gc_pct:.0f}% GC  bind {sb_e[idx]:.2f}",
                            xy=(sx_e[idx], sy_e[idx]), xytext=(LCOL, lab_y3[rank]),
                            fontsize=8.5, fontweight="bold", ha="right", va="center",
                            color="white",
                            bbox=dict(boxstyle="round,pad=0.16", fc="blue",
                                      ec="none", alpha=0.85),
                            arrowprops=dict(arrowstyle="-", color="blue", lw=0.6,
                                            shrinkA=2, shrinkB=2), zorder=5)

        # two-signal ideal words: red diamonds, labels in the upper right column
        ts = df["two_signal_ideal"].values & (~hl) & (~ec)
        if ts.any():
            tx, ty = x[ts], y[ts]
            tb = df.loc[ts, "mean_pbm_binding"].values
            tk = df.loc[ts, "kmer"].tolist()
            ax.scatter(tx, ty, s=80, marker="D", c="red", edgecolors="k",
                       linewidths=0.6, zorder=6)
            lbl_cap = min(8, len(tk))
            sel = np.argsort(tb)[::-1][:lbl_cap]
            sx, sy = tx[sel], ty[sel]
            sk = [tk[i] for i in sel]
            by_y = np.argsort(sy)
            lab_y2 = np.linspace(0.10, 1.15, lbl_cap)
            for rank, idx in enumerate(by_y):
                ax.annotate(sk[idx], xy=(sx[idx], sy[idx]), xytext=(RCOL, lab_y2[rank]),
                            fontsize=9, fontweight="bold", ha="left", va="center",
                            color="white",
                            bbox=dict(boxstyle="round,pad=0.16", fc="red",
                                      ec="none", alpha=0.9),
                            arrowprops=dict(arrowstyle="-", color="red", lw=0.6,
                                            shrinkA=2, shrinkB=2), zorder=6)

        # legend explaining the highlight series
        from matplotlib.lines import Line2D
        legend_items = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor="olive",
                   markeredgecolor="k", markersize=9,
                   label="Top PBM binders (flank signal only)"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor="red",
                   markeredgecolor="k", markersize=9,
                   label=f"Two-signal ideal ({getattr(self, '_ideal_label', 'GC centre + GT/TG flanks')})"),
        ]
        # only advertise the extra-centre series when it actually has points
        if ec.any():
            ec_lab = getattr(self, "_extra_center_label", "extra-centre")
            legend_items.append(
                Line2D([0], [0], marker="^", color="w", markerfacecolor="none",
                       markeredgecolor="blue", markersize=9, label=f"{ec_lab}-centred"))
        ax.legend(handles=legend_items, loc="lower center", fontsize=9,
                  frameon=True, framealpha=0.9, bbox_to_anchor=(0.5, -0.02))

        # three anchor arrows from the origin
        for (ax_, ay_), lab, h, v in zip(anchors, labels, ha, va):
            ax.annotate("", xy=(ax_ * 1.15, ay_ * 1.15), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.4),
                        zorder=1)
            ax.text(ax_ * 1.22, ay_ * 1.22, lab, ha=h, va=v, fontsize=10,
                    color="0.2")

        ax.set_aspect("equal")
        ax.set_xlim(-2.55, 2.05)
        ax.set_ylim(-1.35, 1.35)
        ax.axis("off")
        ax.set_title(f"{organism} genome: {k}-mer distribution "
                     f"(n={len(df)} words)", fontsize=12)
        fig.tight_layout()
        out = os.path.join(output_path, f"kmer_distribution_k{k}.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def _plot_kmer_distribution_3d(self, df, k, output_path, organism, n_highlight):
        """
        True 3D scatter of the same three quantities (the RadViz 2D squashes them
        onto a diagonal because occurrences and variance are correlated). Writes a
        static PNG and, if plotly is available, a self-contained rotatable HTML.
        Axes: X = variance (log), Y = occurrences (log), Z = PBM mean binding.
        """
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (enables 3d projection)

        # normalise every axis to 0-1 so the cube is symmetric and comparable
        # across organisms. occ/var are log1p'd first (heavy-tailed counts), then
        # min-max; binding is min-max directly. Raw values are kept for hover.
        def _norm01(v, log=False):
            v = np.log1p(np.asarray(v, float)) if log else np.asarray(v, float)
            lo, hi = np.nanmin(v), np.nanmax(v)
            return (v - lo) / (hi - lo + 1e-12)

        x = _norm01(df["mean_pbm_binding"].values)                  # X = PBM binding
        y = _norm01(df["occurrence_variance"].values, log=True)     # Y = variance
        z = _norm01(df["genome_occurrences"].values, log=True)      # Z = occurrences
        cbind = df["mean_pbm_binding"].values          # raw binding for colour
        hl = df["is_highlight"].values
        ts = df["two_signal_ideal"].values & (~hl)
        ec = ((df["extra_center_word"].values if "extra_center_word" in df.columns
               else np.zeros(len(df), dtype=bool)) & (~hl) & (~ts))
        base = ~(hl | ts | ec)

        # label only the strongest binders of each series (keeps large k readable)
        def strongest(mask, n):
            idx = np.where(mask)[0]
            return idx[np.argsort(z[idx])[::-1][:n]] if idx.size else idx

        # --- static matplotlib 3D ---
        fig = plt.figure(figsize=(11, 8.5))
        ax = fig.add_subplot(111, projection="3d")
        p = ax.scatter(x[base], y[base], z[base], c=cbind[base], cmap="viridis",
                       s=12, alpha=0.45, depthshade=True)
        ax.scatter(x[hl], y[hl], z[hl], c="olive", edgecolors="k", s=60,
                   marker="o", label="Top PBM binders (flank only)")
        ax.scatter(x[ts], y[ts], z[ts], c="red", edgecolors="k", s=70,
                   marker="D", label=f"Two-signal ideal ({getattr(self, '_ideal_label', 'GC + GT/TG flanks')})")
        if ec.any():
            ax.scatter(x[ec], y[ec], z[ec], c="blue", edgecolors="k", s=42,
                       marker="^", alpha=0.85, label="CAG-centred")
        kmers = df["kmer"].values
        for i in strongest(hl, n_highlight):
            ax.text(x[i], y[i], z[i], kmers[i], fontsize=7, color="black")
        for i in strongest(ts, n_highlight):
            ax.text(x[i], y[i], z[i], kmers[i], fontsize=7, color="darkred")
        ax.set_xlabel("PBM mean binding (norm 0-1)")
        ax.set_ylabel("variance of occurrences (norm 0-1)")
        ax.set_zlabel("number of occurrences (norm 0-1)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
        ax.set_title(f"{organism}: {k}-mer distribution (3D, n={len(df)})", fontsize=12)
        ax.view_init(elev=18, azim=-60)
        ax.legend(loc="upper left", fontsize=8)
        fig.colorbar(p, ax=ax, shrink=0.5, pad=0.1, label="PBM binding")
        fig.tight_layout()
        fig.savefig(os.path.join(output_path, f"kmer_distribution_k{k}_3d.png"),
                    dpi=200, bbox_inches="tight")
        plt.close(fig)

        # --- interactive rotatable HTML (plotly, self-contained) ---
        try:
            import plotly.graph_objects as go
        except ImportError:
            return

        # normalised coords (0-1, same transform as the static plot) live on dd;
        # raw values ride along in customdata so hover still shows real numbers
        dd = df.copy()
        dd["_nx"], dd["_ny"], dd["_nz"] = x, y, z
        HT = ("<b>%{text}</b><br>occurrences=%{customdata[0]}"
              "<br>variance=%{customdata[1]:.1f}"
              "<br>PBM binding=%{customdata[2]:.3f}<extra></extra>")

        def cdata(sub):
            return np.column_stack([sub["genome_occurrences"],
                                    sub["occurrence_variance"],
                                    sub["mean_pbm_binding"]])

        def trace(mask, name, color, symbol, size):
            sub = dd[mask]
            return go.Scatter3d(
                x=sub["_nx"], y=sub["_ny"], z=sub["_nz"], mode="markers", name=name,
                marker=dict(size=size, color=color, symbol=symbol,
                            line=dict(width=0.5, color="black")),
                text=sub["kmer"], customdata=cdata(sub), hovertemplate=HT)

        b = dd[base]
        base_tr = go.Scatter3d(
            x=b["_nx"], y=b["_ny"], z=b["_nz"], mode="markers", name="all k-mers",
            marker=dict(size=3, color=b["mean_pbm_binding"], colorscale="Viridis",
                        opacity=0.5, colorbar=dict(title="PBM binding", len=0.6)),
            text=b["kmer"], customdata=cdata(b), hovertemplate=HT)
        traces = [base_tr,
                  trace(hl, "Top PBM binders (flank only)", "olive", "circle", 5),
                  trace(ts, f"Two-signal ideal ({getattr(self, '_ideal_label', 'GC + GT/TG flanks')})", "red", "diamond", 6)]
        if ec.any():
            traces.append(trace(ec, "CAG-centred", "blue", "square", 5))
        figp = go.Figure(traces)
        figp.update_layout(
            title=f"{organism}: {k}-mer genome distribution (drag to rotate)",
            scene=dict(xaxis_title="PBM mean binding (norm 0-1)",
                       yaxis_title="variance of occurrences (norm 0-1)",
                       zaxis_title="number of occurrences (norm 0-1)",
                       xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
                       zaxis=dict(range=[0, 1])),
            legend=dict(x=0, y=1))
        figp.write_html(os.path.join(output_path, f"kmer_distribution_k{k}_3d.html"),
                        include_plotlyjs="inline")

    def _plot_okazaki_candidates(self, df, k, output_path, organism, scan_len,
                                 okazaki_band, extra_center=None,
                                 band_label="Okazaki band"):
        """
        The question-driven plot: which k-mers have a genome spacing consistent
        with Okazaki fragments AND are bound by the primase?

          X = mean genome spacing (bp, log)  = scan_len / occurrences
          Y = PBM mean binding
          colour = Fano factor (variance/mean; ~1 uniform-random, >1 clustered)

        The Okazaki band is shaded. A recognition-site candidate sits INSIDE the
        band (right spacing) and HIGH on Y (primase binds it). Writes the plot plus
        a CSV of the in-band words ranked by binding.
        """
        d = df.copy()
        d["spacing_bp"] = scan_len / d["genome_occurrences"].replace(0, np.nan)
        d = d.dropna(subset=["spacing_bp"])
        lo, hi = okazaki_band
        in_band = d[(d["spacing_bp"] >= lo) & (d["spacing_bp"] <= hi)]
        # CSV of candidates: in the Okazaki band, ranked by binding
        cand = in_band.sort_values("mean_pbm_binding", ascending=False)
        cand.to_csv(os.path.join(output_path,
                    f"okazaki_candidates_k{k}.csv"), index=False)

        genome_bind = d["mean_pbm_binding"].mean()
        fano = np.log10(np.clip(d["fano_factor"].values, 1e-3, None))
        ts = d["two_signal_ideal"].values

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.axvspan(lo, hi, color="#c8e6c9", alpha=0.7, zorder=0,
                   label=f"{band_label} ({lo}-{hi} bp)")
        ax.axhline(genome_bind, color="0.6", ls=":", lw=1,
                   label=f"genome-wide mean binding ({genome_bind:.2f})")
        sc = ax.scatter(d["spacing_bp"], d["mean_pbm_binding"], c=fano,
                        cmap="magma_r", s=16, alpha=0.7, zorder=2)
        # two-signal ideal words on top, with labels for the in-band ones
        ax.scatter(d.loc[ts, "spacing_bp"], d.loc[ts, "mean_pbm_binding"],
                   facecolors="none", edgecolors="red", s=90, linewidths=1.4,
                   zorder=3, label=f"two-signal ideal ({getattr(self, '_ideal_label', 'GC + GT/TG flanks')})")
        lab = in_band[in_band["two_signal_ideal"]].sort_values(
            "mean_pbm_binding", ascending=False).head(6)
        for _, r in lab.iterrows():
            ax.annotate(r["kmer"], (r["spacing_bp"], r["mean_pbm_binding"]),
                        textcoords="offset points", xytext=(5, 4),
                        fontsize=9, fontweight="bold", color="darkred", zorder=4)

        # optional extra-center series (e.g. CAG): blue triangles + in-band labels
        if extra_center and d.get("extra_center_word", pd.Series(dtype=bool)).any():
            ex = d[d["extra_center_word"]]
            ax.scatter(ex["spacing_bp"], ex["mean_pbm_binding"], marker="^",
                       facecolors="none", edgecolors="blue", s=75, linewidths=1.3,
                       zorder=3, label=f"{extra_center}-centred (activation winner)")
            exb = ex[(ex["spacing_bp"] >= lo) & (ex["spacing_bp"] <= hi)].sort_values(
                "mean_pbm_binding", ascending=False).head(4)
            for _, r in exb.iterrows():
                ax.annotate(r["kmer"], (r["spacing_bp"], r["mean_pbm_binding"]),
                            textcoords="offset points", xytext=(5, -10),
                            fontsize=9, fontweight="bold", color="blue", zorder=4)

        ax.set_xscale("log")
        ax.set_xlabel("mean genome spacing (bp, log)  =  scan length / occurrences")
        ax.set_ylabel("PBM mean binding")
        ax.set_title(f"{organism}: {k}-mer spacing candidates ({band_label})\n"
                     f"(sweet spot = inside green band AND high binding)", fontsize=12)
        ax.invert_xaxis()   # dense (frequent) on the right, rare on the left
        fig.colorbar(sc, ax=ax, label="log10 Fano (clustering; >0 = clustered)")
        ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(os.path.join(output_path, f"okazaki_candidates_k{k}.png"),
                    dpi=250, bbox_inches="tight")
        plt.close(fig)

    def _rl_candidate_okazaki_check(self, df, k, candidates_csv, output_path,
                                    organism, scan_len, okazaki_band,
                                    band_label="Okazaki band"):
        """
        Systematic test of the RL story: for every RL-designed candidate, take the
        k-mer centred on its recognition triplet (position 15-17 of the 30-mer) and
        read off its genome behaviour (spacing, Okazaki membership, Fano) and PBM
        binding. If the TOP candidates land in the Okazaki band with above-average,
        uniform genomic distribution while the WORST do not, the RL arrangement is
        picking words that are both bound AND genomically Okazaki-compatible.

        Writes rl_candidate_okazaki_k{k}.csv and a TOP-vs-WORST summary plot.
        """
        cs0, cs1 = DEFAULT_CENTER_SLICE                    # (15, 18)
        start = cs0 - (k - 3) // 2                         # so the triplet is centred
        cand = pd.read_csv(candidates_csv)
        lookup = df.set_index("kmer")
        gbind = df["mean_pbm_binding"].mean()
        bind_rank = df.set_index("kmer")["mean_pbm_binding"].rank(pct=True) * 100
        lo, hi = okazaki_band

        rows = []
        for _, c in cand.iterrows():
            seq = str(c["Sequence"]).upper()
            kmer = seq[start:start + k]
            r = {"Type": c["Type"], "Rank": c.get("Rank"), "Center": c.get("Center"),
                 "Predicted_Score": c.get("Predicted_Score"),
                 "RL_Median": c.get("RL_Median"), "centred_kmer": kmer}
            if kmer in lookup.index and len(kmer) == k:
                g = lookup.loc[kmer]
                occ = float(g["genome_occurrences"])
                sp = scan_len / occ if occ else np.nan
                r.update({"genome_occurrences": int(occ),
                          "spacing_bp": round(sp, 1),
                          "in_okazaki": bool(lo <= sp <= hi),
                          "mean_pbm_binding": round(float(g["mean_pbm_binding"]), 3),
                          "binding_pctl": round(float(bind_rank.get(kmer, np.nan)), 0),
                          "fano_factor": round(float(g["fano_factor"]), 2)})
            else:
                r.update({"genome_occurrences": np.nan, "spacing_bp": np.nan,
                          "in_okazaki": np.nan, "mean_pbm_binding": np.nan,
                          "binding_pctl": np.nan, "fano_factor": np.nan})
            rows.append(r)
        out = pd.DataFrame(rows)
        out.to_csv(os.path.join(output_path,
                   f"rl_candidate_okazaki_k{k}.csv"), index=False)

        top = out[out["Type"].str.upper() == "TOP"].dropna(subset=["spacing_bp"])
        worst = out[out["Type"].str.upper() == "WORST"].dropna(subset=["spacing_bp"])
        n_top_band = int(top["in_okazaki"].sum())
        print(f"  [k={k}] RL TOP in {band_label}: {n_top_band}/{len(top)} "
              f"(mean binding {top['mean_pbm_binding'].mean():.3f}); "
              f"WORST in band: {int(worst['in_okazaki'].sum())}/{len(worst)} "
              f"(mean binding {worst['mean_pbm_binding'].mean():.3f})")

        fig, ax = plt.subplots(figsize=(9.5, 6.5))
        ax.axvspan(lo, hi, color="#c8e6c9", alpha=0.7, zorder=0,
                   label=f"{band_label} ({lo}-{hi} bp)")
        ax.axhline(gbind, color="0.6", ls=":", lw=1,
                   label=f"genome-wide mean binding ({gbind:.2f})")
        for sub, mk, col, lab in [(top, "o", "tab:green", "RL TOP"),
                                  (worst, "X", "tab:red", "RL WORST")]:
            if len(sub):
                ax.scatter(sub["spacing_bp"], sub["mean_pbm_binding"], marker=mk,
                           c=col, s=90, edgecolors="k", linewidths=0.6, zorder=3,
                           label=lab)
                # stagger labels vertically so near-coincident points stay readable
                for j, (_, r) in enumerate(sub.sort_values("spacing_bp").iterrows()):
                    dy = 6 if j % 2 == 0 else -13
                    ax.annotate(f'{r["Center"]}:{r["centred_kmer"]}',
                                (r["spacing_bp"], r["mean_pbm_binding"]),
                                textcoords="offset points", xytext=(6, dy), fontsize=8)
        ax.set_xscale("log"); ax.invert_xaxis()
        ax.set_xlabel("mean genome spacing (bp, log)  =  scan length / occurrences")
        ax.set_ylabel("PBM mean binding of the centred k-mer")
        ax.set_title(f"{organism}: optimized candidates vs genome ({k}-mer centred on each "
                     f"recognition triplet)", fontsize=11)
        ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(os.path.join(output_path, f"rl_candidate_okazaki_k{k}.png"),
                    dpi=250, bbox_inches="tight")
        plt.close(fig)

    def _rl_okazaki_gc_control(self, df, k, candidates_csv, output_path,
                               scan_len, okazaki_band, n_perm=20000):
        """
        GC-matched permutation control for the RL-TOP Okazaki/binding effect.

        The confounder: WORST centres are A/T-rich and so intrinsically rare in a
        GC-rich genome, which by itself pushes their spacing up. To test whether
        the RL-TOP words are Okazaki-compatible / high-binding BEYOND their base
        composition, each TOP centred k-mer is compared to random k-mers drawn from
        the SAME GC-count stratum. Reports permutation p-values for (i) # in the
        Okazaki band and (ii) mean PBM binding. Writes rl_okazaki_gc_control_k{k}.txt.
        """
        cs0, _ = DEFAULT_CENTER_SLICE
        start = cs0 - (k - 3) // 2
        cand = pd.read_csv(candidates_csv)
        top = cand[cand["Type"].str.upper() == "TOP"]
        lo, hi = okazaki_band

        d = df.dropna(subset=["mean_pbm_binding"]).copy()
        d["spacing_bp"] = scan_len / d["genome_occurrences"]
        d["in_band"] = (d["spacing_bp"] >= lo) & (d["spacing_bp"] <= hi)
        d["gc"] = d["kmer"].apply(lambda s: sum(c in "GC" for c in s))
        by_gc = {g: sub for g, sub in d.groupby("gc")}
        lookup = d.set_index("kmer")

        top_words = [str(c["Sequence"]).upper()[start:start + k] for _, c in top.iterrows()]
        top_words = [w for w in top_words if w in lookup.index]
        if not top_words:
            print(f"  [k={k}] GC-matched control: skipped (no TOP centred words survive the probe filter)")
            return
        obs_band = int(lookup.loc[top_words, "in_band"].sum())
        obs_bind = float(lookup.loc[top_words, "mean_pbm_binding"].mean())
        gcs = [int(lookup.loc[w, "gc"]) for w in top_words]

        rng = np.random.default_rng(0)
        null_band = np.zeros(n_perm, dtype=int)
        null_bind = np.zeros(n_perm)
        for i in range(n_perm):
            band = 0
            bsum = 0.0
            for g in gcs:
                pool = by_gc[g]
                j = rng.integers(len(pool))
                band += int(pool["in_band"].iloc[j])
                bsum += float(pool["mean_pbm_binding"].iloc[j])
            null_band[i] = band
            null_bind[i] = bsum / len(gcs)
        p_band = (np.sum(null_band >= obs_band) + 1) / (n_perm + 1)
        p_bind = (np.sum(null_bind >= obs_bind) + 1) / (n_perm + 1)

        lines = [
            f"GC-matched permutation control (k={k}, n_perm={n_perm})",
            f"TOP centred words (GC counts): " + ", ".join(f"{w}({g})" for w, g in zip(top_words, gcs)),
            "",
            f"Okazaki band membership:  observed TOP = {obs_band}/{len(top_words)}   "
            f"GC-matched null mean = {null_band.mean():.2f}   p = {p_band:.4f}",
            f"Mean PBM binding:         observed TOP = {obs_bind:.3f}          "
            f"GC-matched null mean = {null_bind.mean():.3f}   p = {p_bind:.4f}",
            "",
            "Interpretation: p_binding tests whether TOP words bind higher than random",
            "words of the SAME GC composition (arrangement effect, not composition).",
            "p_band tests whether TOP words fall in the Okazaki band more than GC-matched",
            "random words (spacing beyond what composition predicts).",
        ]
        txt = "\n".join(lines)
        with open(os.path.join(output_path, f"rl_okazaki_gc_control_k{k}.txt"), "w") as fh:
            fh.write(txt + "\n")
        print(f"  [k={k}] GC-matched control: band p={p_band:.4f} (obs {obs_band} vs "
              f"null {null_band.mean():.2f}); binding p={p_bind:.4f} "
              f"(obs {obs_bind:.3f} vs null {null_bind.mean():.3f})")

    def _plot_genome_uniformity(self, df, k, output_path, organism, scan_len,
                                okazaki_band, extra_center=None,
                                band_label="Okazaki band"):
        """
        Genome-only view (no PBM): does a word sit at Okazaki spacing AND spread
        evenly? X = mean spacing (bp, log, inverted) with the Okazaki band shaded,
        Y = Fano factor (variance/mean; =1 random-uniform, >1 clustered, log).
        The genomic sweet spot = inside the band AND low Fano (regular spacing).
        """
        d = df.copy()
        d["spacing_bp"] = scan_len / d["genome_occurrences"].replace(0, np.nan)
        d = d.dropna(subset=["spacing_bp"])
        d = d[d["fano_factor"] > 0]
        lo, hi = okazaki_band

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.axvspan(lo, hi, color="#c8e6c9", alpha=0.7, zorder=0,
                   label=f"{band_label} ({lo}-{hi} bp)")
        ax.axhline(1.0, color="0.5", ls="--", lw=1,
                   label="Fano = 1 (random-uniform)")
        ax.scatter(d["spacing_bp"], d["fano_factor"], s=10, color="0.7",
                   alpha=0.5, zorder=1)
        gc = d[d["two_signal_ideal"]]
        ax.scatter(gc["spacing_bp"], gc["fano_factor"], facecolors="none",
                   edgecolors="red", s=80, linewidths=1.3, zorder=3,
                   label=f"two-signal ideal ({getattr(self, '_ideal_label', 'GC + GT/TG')})")
        if extra_center and d.get("extra_center_word", pd.Series(dtype=bool)).any():
            ex = d[d["extra_center_word"]]
            ax.scatter(ex["spacing_bp"], ex["fano_factor"], marker="^",
                       facecolors="none", edgecolors="blue", s=80, linewidths=1.3,
                       zorder=3, label=f"{extra_center}-centred (activation winner)")
            exb = ex[(ex["spacing_bp"] >= lo) & (ex["spacing_bp"] <= hi)].sort_values(
                "fano_factor").head(4)   # most uniform in-band
            # pull the labels out into a stacked column with leader lines so the
            # k-mer names are readable instead of sitting on top of the points
            if len(exb):
                fano_top = d["fano_factor"].max()
                lab_y = np.geomspace(fano_top * 1.15, fano_top * 3.0, len(exb))
                lab_x = hi * 0.80   # just left of the band (axis is inverted)
                for (_, r), ly in zip(exb.iterrows(), lab_y):
                    ax.annotate(r["kmer"], xy=(r["spacing_bp"], r["fano_factor"]),
                                xytext=(lab_x, ly), fontsize=9, fontweight="bold",
                                color="blue", ha="center", va="bottom",
                                bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                          ec="blue", lw=0.8, alpha=0.9),
                                arrowprops=dict(arrowstyle="-", color="blue",
                                                lw=0.7, shrinkA=2, shrinkB=3),
                                zorder=5)

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("mean genome spacing (bp, log)  =  scan length / occurrences")
        ax.set_ylabel("Fano factor (variance/mean, log)  -  lower = more uniform")
        ax.set_title(f"{organism}: {k}-mer genome uniformity vs spacing\n"
                     f"(genomic sweet spot = inside green band AND low Fano)",
                     fontsize=12)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(os.path.join(output_path, f"genome_uniformity_k{k}.png"),
                    dpi=250, bbox_inches="tight")
        plt.close(fig)

    def _plot_circos_null_comparison(self, ids, ok, genome_len, k, output_path,
                                     word, window_bp=1000):
        """
        Why a circular genome map cannot answer the Okazaki question.

        Three rings, same site count, same rendering:
          1. REGULAR   - sites placed exactly every (genome/n) bp, a ruler. Fano ~ 0.
                         This is what "uniformly distributed" actually looks like.
          2. RANDOM    - the same number of sites at uniformly random positions. Fano ~ 1.
          3. REAL word - the observed k-mer.

        Ring 3 is indistinguishable from ring 2 and unlike ring 1. That is the whole
        finding: the eye reads random scatter as "uniform", so a ring of positions
        cannot separate regular spacing from randomness -- and every word in this
        genome is in the random class (0/512 5-mers are sub-Poisson).
        """
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.patches import Patch

        wid = self._kmer_to_id(word)
        m = ok & ((ids == wid) | (ids == self._revcomp_id(wid, k)))
        pos_real = np.flatnonzero(m)
        n_sites = len(pos_real)
        if n_sites < 10:
            print(f"  circos null: {word} too rare ({n_sites} sites)")
            return
        rng = np.random.default_rng(0)
        pos_reg = np.round(np.arange(n_sites) * (genome_len / n_sites)).astype(np.int64)
        pos_rnd = np.sort(rng.integers(0, genome_len, n_sites))

        n_win = int(np.ceil(genome_len / window_bp))
        series = []
        for label, pos, hue in [
                (f"REGULAR: a site exactly every {genome_len // n_sites:,} bp (what "
                 f"'uniform' looks like)", pos_reg, "#2E8B57"),
                ("RANDOM: same number of sites, placed at random", pos_rnd, "#888888"),
                (f"REAL: {word} in the genome", pos_real, "#4C6FE7")]:
            c = np.bincount(np.asarray(pos) // window_bp, minlength=n_win).astype(float)
            mu = c.mean()
            series.append({"label": label, "counts": c, "hue": hue,
                           "fano": float(c.var() / mu) if mu > 0 else np.nan,
                           "empty": float((c == 0).mean() * 100)})

        fig = plt.figure(figsize=(15.5, 10.5))
        ax = fig.add_axes([0.02, 0.02, 0.62, 0.86], projection="polar")
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        r_outer, r_inner, gap = 1.0, 0.30, 0.02
        thick = ((r_outer - r_inner) - gap * 2) / 3
        dtheta = 2 * np.pi / n_win
        theta = np.arange(n_win) * dtheta
        handles = []
        for j, s in enumerate(series):
            base = r_outer - j * (thick + gap) - thick
            cmap = LinearSegmentedColormap.from_list(f"n{j}", ["#FFFFFF", s["hue"]])
            c = s["counts"]; nz = c > 0
            vmax = max(np.percentile(c[nz], 97), 1.0) if nz.any() else 1.0
            shade = cmap(0.35 + 0.65 * np.clip(Normalize(0, vmax)(c[nz]), 0, 1))
            ax.bar(theta[nz], height=thick, width=dtheta, bottom=base, color=shade,
                   linewidth=0, align="edge")
            handles.append(Patch(facecolor=s["hue"], edgecolor="none",
                                 label=f"{s['label']}\n     Fano = {s['fano']:.2f}, "
                                       f"{s['empty']:.0f}% of windows empty"))
        ax.set_ylim(0, 1.06); ax.set_rorigin(0); ax.grid(False)
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines["polar"].set_visible(False)
        ax.plot(np.linspace(0, 2 * np.pi, 400), np.full(400, 1.04), color="black", lw=1.4)
        ax.legend(handles=handles, loc="center left", fontsize=11.5, frameon=True,
                  framealpha=0.96, edgecolor="#BBBBBB", labelspacing=1.6,
                  handlelength=1.6, handleheight=1.4, borderpad=1.0,
                  bbox_to_anchor=(1.06, 0.5), bbox_transform=ax.transAxes)
        fig.suptitle("Why a ring cannot answer the Okazaki question\n"
                     "same site count, same rendering: the real word is "
                     "indistinguishable from random,\nand nothing like genuine "
                     "regular spacing", fontsize=12.5, y=0.965)
        out = os.path.join(output_path, f"circos_null_comparison_{word}.png")
        fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
        print(f"  circos null comparison ({word}: real Fano {series[2]['fano']:.2f} vs "
              f"random {series[1]['fano']:.2f} vs regular {series[0]['fano']:.2f}) -> {out}")

    def _okazaki_blind_screen(self, ids, ok, genome_len, k, output_path, df,
                              okazaki_band, window_bp, candidates_csv=None):
        """
        Genome-first, PBM-blind screen: which k-mers actually behave like Okazaki
        markers, ranked WITHOUT reference to our binding data or our hypotheses?

        Motivation: every other analysis in this flow starts from words we already
        believe in (GC step, CAG, RL winners) and asks how they look. That is the
        wrong direction and it cannot fail to find them. Here the genome ranks every
        word on its own, and only then do we unblind and ask where our experimental
        words landed.

        Criterion (genome only, no PBM anywhere in the ranking):
          1. spacing inside the Okazaki band, and
          2. evenness BEYOND what the word's rarity buys it. Fano is confounded with
             frequency (rarer -> Fano drifts to 1), so each word is z-scored against
             words of comparable abundance. z < 0 = more even than equally-common words.
        Fano is measured at Okazaki-scale windows, not the 10 kb variance windows,
        because the question is about fragment-scale structure.

        Words are strand-merged to canonical form first: a word and its reverse
        complement are the same genomic site and must not vote twice.
        """
        import itertools
        from scipy.stats import mannwhitneyu

        lo, hi = okazaki_band
        n_win = int(np.ceil(genome_len / window_bp))
        win = np.arange(len(ids)) // window_bp
        K = 4 ** k
        mat = np.zeros((K, n_win))
        np.add.at(mat, (ids[ok], win[ok]), 1.0)
        rc = np.array([self._revcomp_id(i, k) for i in range(K)])
        ds = mat + mat[rc]
        occ = ds.sum(1)
        mu = occ / n_win
        fano = np.divide(ds.var(1), mu, out=np.zeros(K), where=mu > 0)

        kmers = np.array(["".join(p) for p in itertools.product("ACGT", repeat=k)])
        s = (k - 3) // 2
        scr = pd.DataFrame({
            "kmer": kmers, "occurrences": occ.astype(int),
            "fano_okazaki_window": np.round(fano, 4),
        })
        scr["canonical"] = [min(w, _revcomp(w)) for w in kmers]
        scr = scr[scr["occurrences"] > 0].copy()
        # one row per genomic site, not per string
        scr = scr.sort_values("kmer").drop_duplicates("canonical").reset_index(drop=True)
        scr["spacing_bp"] = 2 * genome_len / scr["occurrences"]
        scr["in_band"] = scr["spacing_bp"].between(lo, hi)

        # evenness relative to equally-common words
        scr["abundance_bin"] = pd.qcut(scr["occurrences"], 20, labels=False,
                                       duplicates="drop")
        g = scr.groupby("abundance_bin")["fano_okazaki_window"]
        scr["fano_z_vs_equally_common"] = ((scr["fano_okazaki_window"] - g.transform("mean"))
                                           / g.transform("std").replace(0, np.nan))
        scr["center"] = scr["kmer"].str[s:s + 3]
        scr["gt_fraction"] = scr["kmer"].apply(lambda w: sum(c in "GT" for c in w) / k)
        # strand-merged: an all-G/T word reads all-A/C on the other strand, same site
        scr["gt_or_ac_pure"] = scr["kmer"].apply(
            lambda w: set(w) <= set("GT") or set(w) <= set("AC"))
        scr["gc_fraction"] = scr["kmer"].apply(lambda w: sum(c in "GC" for c in w) / k)

        ranked = scr[scr["in_band"]].sort_values("fano_z_vs_equally_common")
        L = [f"PBM-BLIND OKAZAKI SCREEN (k={k}, window={window_bp} bp, "
             f"band={lo}-{hi} bp)",
             f"Ranking uses genome structure only. PBM binding is not consulted until "
             f"the unblinding section.",
             f"Strand-merged canonical words: {len(scr)} (from {K} strings)",
             f"Words with Okazaki-band spacing: {int(scr['in_band'].sum())} "
             f"({scr['in_band'].mean() * 100:.1f}%)",
             "",
             "--- TOP 20 by evenness relative to equally-common words (in-band only) ---",
             f"{'kmer':8} {'occ':>7} {'spacing':>8} {'Fano':>7} {'z':>7} {'GT frac':>8} {'centre':>7}"]
        for _, r in ranked.head(20).iterrows():
            L.append(f"{r.kmer:8} {int(r.occurrences):7d} {r.spacing_bp:7.0f}b "
                     f"{r.fano_okazaki_window:7.3f} {r.fano_z_vs_equally_common:+7.2f} "
                     f"{r.gt_fraction:8.2f} {r.center:>7}")

        # is ANY word actually regular (sub-Poisson) rather than merely random?
        sd_poisson = np.sqrt(2.0 / (n_win - 1))
        scr["poisson_z"] = (scr["fano_okazaki_window"] - 1.0) / sd_poisson
        n_reg = int((scr["poisson_z"] < -3).sum())
        L += ["", f"--- Is any word genuinely REGULAR (sub-Poisson, z < -3)? ---",
              f"{n_reg} of {len(scr)} words. (Fano=1 is random scatter; a ruler-like "
              f"site every ~{window_bp} bp would give Fano~0.)"]

        # class comparison, blind: which composition classes are most even?
        L += ["", "--- Which classes are more even than equally-common words? "
                  "(MWU on z, in-band words) ---"]
        band = scr[scr["in_band"]].dropna(subset=["fano_z_vs_equally_common"])
        classes = {
            "GT/AC-pure (flank signal)": band["gt_or_ac_pure"],
            "GT-rich (>=80%)": band["gt_fraction"] >= 0.8,
            "CAG-centred": band["center"] == "CAG",
            "AGC-centred": band["center"] == "AGC",
            "GC-step centred": band["center"].str.contains("GC"),
            "CG-step centred": band["center"].str.contains("CG"),
            "GC-rich (>=80%)": band["gc_fraction"] >= 0.8,
        }
        for nm, m in classes.items():
            a = band.loc[m, "fano_z_vs_equally_common"]
            b = band.loc[~m, "fano_z_vs_equally_common"]
            if len(a) < 3 or len(b) < 3:
                L.append(f"  {nm:28s} n={len(a):4d}  (too few to test)")
                continue
            p = mannwhitneyu(a, b, alternative="less")[1]
            L.append(f"  {nm:28s} n={len(a):4d}  median z={a.median():+.3f}  "
                     f"MWU p={p:.4f}{'  <-- more even' if p < 0.05 else ''}")

        # ---- UNBLINDING: only now is PBM allowed in ----
        L += ["", "=" * 66, "UNBLINDING: comparing the genome ranking to the experiment",
              "=" * 66]
        look = df.set_index("kmer")["mean_pbm_binding"].to_dict()
        band = band.copy()
        band["pbm"] = band["kmer"].map(look)
        sub = band.dropna(subset=["pbm"])
        if len(sub) > 10:
            rho, p = spearmanr(sub["fano_z_vs_equally_common"], sub["pbm"])
            L.append(f"Spearman(genome evenness z, PBM binding) = {rho:+.3f}  p={p:.2e}  "
                     f"(n={len(sub)})")
            L.append("  Negative rho would mean the more evenly-written words also bind "
                     "better, i.e. the")
            L.append("  genome screen and the experiment agree. ~0 means they are "
                     "independent axes.")
            top20 = sub.nsmallest(20, "fano_z_vs_equally_common")
            L.append(f"Median PBM binding of the 20 most-even in-band words: "
                     f"{top20['pbm'].median():.3f}   (all in-band words: "
                     f"{sub['pbm'].median():.3f})")
        if candidates_csv and os.path.exists(candidates_csv):
            cs0, _ = DEFAULT_CENTER_SLICE
            start = cs0 - (k - 3) // 2
            cand = pd.read_csv(candidates_csv)
            zmap = scr.set_index("kmer")["fano_z_vs_equally_common"].to_dict()
            cmap = {w: c for w, c in zip(scr["kmer"], scr["canonical"])}
            zcanon = scr.set_index("canonical")["fano_z_vs_equally_common"].to_dict()
            L.append("")
            L.append("Where do the RL candidates rank in the blind genome screen?")
            for _, c in cand.iterrows():
                w = str(c["Sequence"]).upper()[start:start + k]
                z = zmap.get(w, zcanon.get(min(w, _revcomp(w)), np.nan))
                sp = 2 * genome_len / max(int(scr.loc[scr.kmer == w, "occurrences"].iloc[0])
                                          if (scr.kmer == w).any() else 1, 1)
                L.append(f"  {str(c['Type']).upper():6} {w:8} z={z:+.2f}"
                         if np.isfinite(z) else
                         f"  {str(c['Type']).upper():6} {w:8} z=n/a")
        out = os.path.join(output_path, f"okazaki_blind_screen_k{k}.txt")
        with open(out, "w") as fh:
            fh.write("\n".join(L) + "\n")
        scr.to_csv(os.path.join(output_path, f"okazaki_blind_screen_k{k}.csv"),
                   index=False)
        print("\n".join(L))
        return scr

    def _uniformity_frequency_control(self, df, k, output_path, centers,
                                      n_perm=20000):
        """
        Occurrence-matched permutation control for the "centre X is uniformly
        distributed" claim.

        The confounder: the Fano factor is not independent of how common a word is.
        Rare words drift toward Fano 1.0 by Poisson alone, with no biology, and in
        this genome Spearman(occurrences, Fano) ~ 0.35-0.40 (p ~ 1e-31 and below).
        CAG-centred words are individually rarer than GC-step-centred ones (median
        8,364 vs 12,744 occurrences at k=5), so part of their lower Fano is
        arithmetic rather than evenness.

        This is the uniformity analogue of _rl_okazaki_gc_control: each class word
        is compared to random words drawn from the SAME occurrence stratum, and we
        ask whether the class median Fano is lower than the matched null. Same
        standard the binding claim already meets.
        """
        d = df.dropna(subset=["fano_factor", "genome_occurrences"]).copy()
        if len(d) < 50:
            print(f"  [k={k}] uniformity control: skipped (too few words)")
            return
        s = (k - 3) // 2
        d["cen"] = d["kmer"].str[s:s + 3]
        # occurrence strata; deciles keep the null matched on how common a word is
        try:
            d["stratum"] = pd.qcut(d["genome_occurrences"], 10,
                                   labels=False, duplicates="drop")
        except ValueError:
            print(f"  [k={k}] uniformity control: skipped (cannot stratify)")
            return
        by_str = {g: sub["fano_factor"].values for g, sub in d.groupby("stratum")}
        rng = np.random.default_rng(0)
        lines = [f"Occurrence-matched permutation control for uniformity "
                 f"(k={k}, n_perm={n_perm})",
                 f"Statistic = median Fano of the class (lower = more uniform).",
                 f"Null = words drawn from the same occurrence decile, so the test is "
                 f"blind to how common the class is.",
                 f"Spearman(occurrences, Fano) over all words = "
                 f"{spearmanr(d['genome_occurrences'], d['fano_factor'])[0]:.3f}",
                 ""]
        results = {}
        for cen in centers:
            cls = d[d["cen"] == cen.upper()]
            if len(cls) < 4:
                lines.append(f"{cen}: skipped (only {len(cls)} words)")
                continue
            obs = float(cls["fano_factor"].median())
            strata = cls["stratum"].values
            null = np.empty(n_perm)
            for i in range(n_perm):
                draw = [rng.choice(by_str[st]) for st in strata]
                null[i] = np.median(draw)
            # one-sided: is the class MORE uniform (lower Fano) than matched words?
            p = (np.sum(null <= obs) + 1) / (n_perm + 1)
            results[cen] = (obs, float(null.mean()), p)
            lines.append(
                f"{cen}-centred: n={len(cls):3d}  observed median Fano = {obs:.3f}   "
                f"occurrence-matched null = {null.mean():.3f}   p = {p:.4f}"
                f"{'   <-- survives' if p < 0.05 else '   <-- does NOT survive'}")
            print(f"  [k={k}] uniformity control {cen}: obs {obs:.3f} vs matched null "
                  f"{null.mean():.3f}, p={p:.4f}")
        lines += ["",
                  "Reading: a class that only looks uniform because its words are rare",
                  "will match its null (p ~ 0.5). A class that is uniform beyond its",
                  "frequency will sit below it.",
                  ""]
        out = os.path.join(output_path, f"uniformity_frequency_control_k{k}.txt")
        with open(out, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        return results

    def _plot_circos_rings(self, ids, ok, genome_len, k, output_path, organism,
                           ring_words, window_bp, df):
        """
        Circular genome map: one ring per entry, shaded by sites per window.

        What this figure does NOT claim: regular, Okazaki-tuned spacing. It cannot,
        and neither can our data. Fano ~ 1 is the Poisson (random-scatter) baseline,
        not uniformity -- a ruler-like site every ~1 kb would give Fano ~ 0. At
        Okazaki-scale windows 0/1024 5-mers in this genome are significantly
        sub-Poisson; CCAGT sits at z=+2.7, i.e. mildly CLUMPIER than random.

        What it does claim, which is true and is the point: recognition sites are
        abundant and randomly scattered, so SUPPLY IS NOT THE CONSTRAINT. T7 makes
        this concrete -- 504 GTC sites on the lagging strand, only ~6-37 of them
        ever fire, fragments ~3 kb (doi:10.3390/biom16010078). Site density is ~40x
        finer than fragment length, so density cannot be what sets fragment length;
        site SELECTION is. Fragment length is set at the fork by the DnaG-DnaB
        interaction, which no sequence figure can show.

        Ring entries are either a single word ({"kmer": "CCAGT"}) or a pooled centre
        class ({"center": "CAG"} = every k-mer carrying that centred triplet), because
        a class is the level at which the primase's choice actually lives.
        """
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.patches import Patch

        import itertools

        n_win = int(np.ceil(genome_len / window_bp))
        win = (np.arange(len(ids)) // window_bp)

        rings = []
        for spec in ring_words:
            if isinstance(spec, str):
                spec = {"kmer": spec}
            if spec.get("center"):
                cen = str(spec["center"]).upper()
                s = (k - 3) // 2
                words = [w[:s] + cen + w[s:] for w in
                         ("".join(p) for p in itertools.product("ACGT", repeat=k - 3))]
                label = spec.get("label") or f"{cen} class ({len(words)} words)"
            else:
                words = [str(spec["kmer"]).upper()]
                label = spec.get("label") or words[0]

            wanted = set()
            for w in words:
                wid = self._kmer_to_id(w)
                if wid < 0:
                    continue
                wanted.add(wid)
                wanted.add(self._revcomp_id(wid, k))
            if not wanted:
                print(f"  circos: skipping unusable entry {label}")
                continue

            m = ok & np.isin(ids, np.fromiter(wanted, dtype=np.int64))
            counts = np.bincount(win[m], minlength=n_win).astype(float)
            occ = int(counts.sum())
            # gap to the next site: the quantity that decides whether a fork can
            # always find a site, which is the honest Okazaki-relevant statistic
            pos = np.flatnonzero(m)
            gaps = np.diff(pos) if len(pos) > 1 else np.array([np.nan])
            rings.append({
                "label": label, "counts": counts, "occ": occ,
                "n_words": len(words),
                "spacing": genome_len * 2 / max(occ, 1),
                "max_gap": float(np.nanmax(gaps)) if len(pos) > 1 else np.nan,
                "p95_gap": float(np.nanpercentile(gaps, 95)) if len(pos) > 1 else np.nan,
                "empty_pct": float((counts == 0).mean() * 100),
            })

        if not rings:
            print("  circos: no usable entries, skipping")
            return

        # outside-in by supply: densest (never-starved) class first, deserts last
        rings.sort(key=lambda r: -r["occ"])

        hues = ["#4C6FE7", "#8E63D8", "#D8478F", "#F2743B", "#F5B93B"]
        # legend sits beside the rings, not on top of them, so no ink is hidden
        fig = plt.figure(figsize=(15.5, 10.5))
        ax = fig.add_axes([0.02, 0.02, 0.62, 0.86], projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        r_outer, r_inner, gap = 1.0, 0.30, 0.018
        thick = ((r_outer - r_inner) - gap * (len(rings) - 1)) / len(rings)
        dtheta = 2 * np.pi / n_win
        theta = np.arange(n_win) * dtheta
        handles = []

        for j, ring in enumerate(rings):
            base = r_outer - j * (thick + gap) - thick
            hue = hues[j % len(hues)]
            cmap = LinearSegmentedColormap.from_list(f"c{j}", ["#FFFFFF", hue])
            c = ring["counts"]
            nz = c > 0
            # clip at the 97th percentile of occupied windows so one hot window
            # does not flatten the rest of the ring to pale
            vmax = max(np.percentile(c[nz], 97), 1.0) if nz.any() else 1.0
            norm = Normalize(vmin=0.0, vmax=vmax)
            # floor the shading so a single-hit window is still visible
            shade = cmap(0.35 + 0.65 * np.clip(norm(c[nz]), 0, 1))
            ax.bar(theta[nz], height=thick, width=dtheta, bottom=base,
                   color=shade, linewidth=0, align="edge")
            gap_txt = ("no gap > {:,.0f} bp".format(ring["max_gap"])
                       if np.isfinite(ring["max_gap"]) else "n/a")
            handles.append(Patch(facecolor=hue, edgecolor="none",
                                 label=f"{ring['label']}\n{ring['occ']:,} sites  ·  "
                                       f"1 per {ring['spacing']:,.0f} bp  ·  {gap_txt}"))

        ax.set_ylim(0, 1.06)
        ax.set_rorigin(0)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["polar"].set_visible(False)
        ax.plot(np.linspace(0, 2 * np.pi, 400), np.full(400, 1.04), color="black", lw=1.4)

        ax.legend(handles=handles, loc="center left", fontsize=11.5, frameon=True,
                  framealpha=0.95, edgecolor="#BBBBBB", labelspacing=1.5,
                  handlelength=1.6, handleheight=1.4, borderpad=1.0,
                  bbox_to_anchor=(1.06, 0.5), bbox_transform=ax.transAxes)
        fig.suptitle(f"{organism}: recognition-site supply along the genome\n"
                     f"{k}-mer sites, {window_bp:,} bp windows, both strands; "
                     f"shade = sites per window\n"
                     f"sites are abundant and randomly scattered - supply is not what "
                     f"limits where priming happens",
                     fontsize=12.5, y=0.965)
        out = os.path.join(output_path, f"circos_rings_k{k}.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)

        csv = os.path.join(output_path, f"circos_rings_k{k}.csv")
        pd.DataFrame([{"ring": i + 1, "label": r["label"], "n_words": r["n_words"],
                       "occurrences": r["occ"],
                       "mean_spacing_bp": round(r["spacing"], 1),
                       "max_gap_bp": r["max_gap"], "p95_gap_bp": r["p95_gap"],
                       "empty_window_pct": round(r["empty_pct"], 1)}
                      for i, r in enumerate(rings)]).to_csv(csv, index=False)
        print(f"  circos rings ({', '.join(r['label'] for r in rings)}) -> {out}")

    def _center_flank_kmer_analysis(self, strand_seqs, scan_len, okazaki_band, output_path):
        """
        Structured fixed word = representative center triplet + a matching flank
        k-mer. Center set = the top PBM centers by mean binding (the recognition
        triplets the experiment was built on). Flank k-mers = the flank-region
        k-mers most associated with high PBM binding (the best-fitting flanks).
        A genome site qualifies if a center occurs AND a top-M flank k-mer sits
        within ±window of it. Selection is anchored to PBM score, not to Okazaki.
        """
        cf = (self.config.get("genome_recognition_frequency", {}) or {}).get("center_flank_kmer", {}) or {}
        n_centers = cf.get("n_centers", 8)
        flank_k = cf.get("flank_k", [3, 4])
        top_m_grid = cf.get("top_m_grid", [5, 10, 20, 50, 100])
        window = cf.get("flank_window", 10)
        min_count = cf.get("min_kmer_count", 10)

        seq_col = self.config.get("sequence_column", "Sequence")
        tgt_col = self.config.get("target_column", "score")
        if getattr(self, "data", None) is not None and seq_col in getattr(self, "data", {}):
            seqs = self.data[seq_col].astype(str).values
            scores = self.data[tgt_col].astype(float).values
        else:
            df = pd.read_csv(self.config.get("data_path"))
            seqs = df[seq_col].astype(str).values
            scores = df[tgt_col].astype(float).values

        cs0, cs1 = DEFAULT_CENTER_SLICE
        # --- center set: top centers by mean PBM binding ---------------------
        cen = np.array([s[cs0:cs1] for s in seqs])
        cmb = pd.DataFrame({"c": cen, "s": scores}).groupby("c")["s"].agg(["mean", "count"])
        cmb = cmb[cmb["count"] >= 50].sort_values("mean", ascending=False)
        center_set = set(cmb.head(n_centers).index)
        print(f"  [center_flank_kmer] center set (top {n_centers} by PBM binding): {sorted(center_set)}")

        rows, example_rows = [], []
        n = len(strand_seqs[0]) if strand_seqs else 0
        for k in flank_k:
            # rank flank-region k-mers by mean PBM binding
            sums, counts = {}, {}
            for s, sc in zip(seqs, scores):
                flank = s[:cs0] + s[cs1:]
                for kmer in {flank[i:i + k] for i in range(len(flank) - k + 1)}:
                    sums[kmer] = sums.get(kmer, 0.0) + sc
                    counts[kmer] = counts.get(kmer, 0) + 1
            fk = [(km, sums[km] / counts[km]) for km in sums if counts[km] >= min_count]
            fk = sorted(fk, key=lambda t: t[1], reverse=True)
            ranked = [t[0] for t in fk]
            mb_map = {km: mb for km, mb in fk}
            for km, mb in fk[:15]:
                gtf = sum(b in "GT" for b in km) / k
                example_rows.append({"flank_k": k, "kmer": km,
                                     "mean_binding": round(mb, 3), "gt_fraction": round(gtf, 2)})

            # per-strand: mean-binding value of the flank k-mer starting at each pos
            mb_at_pos, center_idx = [], []
            for s in strand_seqs:
                arr = np.full(len(s), -np.inf)
                for i in range(len(s) - k + 1):
                    v = mb_map.get(s[i:i + k])
                    if v is not None:
                        arr[i] = v
                mb_at_pos.append(arr)
                center_idx.append(_find_centers(s, center_set))

            for M in top_m_grid:
                if M > len(ranked):
                    continue
                thr = mb_map[ranked[M - 1]]  # mean binding of the M-th flank k-mer
                gt_sel = np.mean([sum(b in "GT" for b in ranked[j]) / k for j in range(M)])
                n_either = n_both = 0
                for s, arr, idx in zip(strand_seqs, mb_at_pos, center_idx):
                    Ls = len(s)
                    present = (arr >= thr).astype(np.int64)
                    P = np.concatenate([[0], np.cumsum(present)])
                    i = idx[(idx - window >= 0) & (idx + 3 + window <= Ls)]
                    left = (P[i] - P[i - window]) > 0           # flank k-mer start in [i-W, i-1]
                    right = (P[i + 3 + window] - P[i + 3]) > 0  # start in [i+3, i+2+W]
                    n_either += int((left | right).sum())
                    n_both += int((left & right).sum())
                rows.append({
                    "flank_k": k, "top_m_flank_kmers": M,
                    "flank_threshold_meanbind": round(float(thr), 3),
                    "selected_flank_gt_fraction": round(float(gt_sel), 2),
                    "sites_either_side": n_either,
                    "spacing_either_bp": round(_spacing_from_count(scan_len, n_either), 1),
                    "sites_both_sides": n_both,
                    "spacing_both_bp": round(_spacing_from_count(scan_len, n_both), 1),
                })
                print(f"    k={k}, top-{M} flank k-mers (GT~{gt_sel:.2f}): "
                      f"either-side spacing~{_spacing_from_count(scan_len, n_either):.0f} bp, "
                      f"both-sides spacing~{_spacing_from_count(scan_len, n_both):.0f} bp")

        cf_df = pd.DataFrame(rows)
        cf_df.to_csv(os.path.join(output_path, "center_flank_kmer_spacing.csv"), index=False)
        pd.DataFrame(example_rows).to_csv(
            os.path.join(output_path, "center_flank_kmer_top_flanks.csv"), index=False)
        pd.DataFrame({"center": sorted(center_set)}).to_csv(
            os.path.join(output_path, "center_flank_kmer_center_set.csv"), index=False)
        self._plot_center_flank(cf_df, okazaki_band, output_path)
        return cf_df

    def _plot_center_flank(self, cf_df, okazaki_band, output_path):
        """Spacing vs number of flank k-mers, for each flank-k and either/both-side."""
        if cf_df.empty:
            return
        ks = sorted(cf_df["flank_k"].unique())
        fig, axes = plt.subplots(1, len(ks), figsize=(5.6 * len(ks), 4.8), squeeze=False)
        for ax, k in zip(axes[0], ks):
            sub = cf_df[cf_df["flank_k"] == k]
            ax.axhspan(okazaki_band[0], okazaki_band[1], color="0.85",
                       label=f"Okazaki ~{okazaki_band[0]}-{okazaki_band[1]} bp")
            ax.plot(sub["top_m_flank_kmers"], sub["spacing_either_bp"], "-o", ms=4,
                    color="#1f77b4", label="flank k-mer on either side")
            ax.plot(sub["top_m_flank_kmers"], sub["spacing_both_bp"], "-s", ms=4,
                    color="#ff7f0e", label="flank k-mer on both sides")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("number of top flank k-mers included")
            ax.set_ylabel("mean inter-site spacing (bp, log)")
            ax.set_title(f"center triplet + {k}-mer flank")
            ax.legend(fontsize=8)
        fig.suptitle("Structured word (representative center + matching flank k-mer) vs Okazaki size",
                     fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(output_path, "center_flank_kmer_spacing.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)
