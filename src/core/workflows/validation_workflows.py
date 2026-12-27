"""
ValidationWorkflowsMixin — extracted from PrimaseDataWorkflow.py

Methods related to center and experimental validation.
"""

import os
import re
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from scipy.stats import mannwhitneyu, spearmanr
from scipy import stats

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
import yaml
from sklearn.pipeline import Pipeline
from scipy.stats import mannwhitneyu, spearmanr
from scipy import stats


class ValidationWorkflowsMixin:
    """Mixin providing validation workflow methods for SequenceAnalysisManager."""

    # Position of the central k-mer inside a probe. Must stay identical to
    # `mid_pos` in src/analysis/MidSequenceKmerAnalysis.py (the `eda` flow).
    _CENTER_START = 15

    def _plot_all_centers_heatmap(self, output_path, primase_label):
        """
        Thesis SI figure "all 64 central trinucleotides ranked by mean binding".

        Computes the per-center table (mean, sd, n) directly from the loaded
        training data and writes:
          - all_centers_ranked64.csv
          - center_trinuc_all64.png

        "GC step" uses the STRICT definition: the center contains a 5'-GC-3'
        dinucleotide (8 of the 64 trinucleotides). CG-containing centers are
        NOT starred.

        Returns the table (DataFrame) or None if it could not be built.
        """
        data = getattr(self, "data", None)
        seq_col = self.config.get("sequence_column", "Sequence")
        score_col = "score"
        if data is None or seq_col not in data.columns or score_col not in data.columns:
            cols = None if data is None else list(data.columns)
            print(f"ERROR: all-centers heatmap needs training data with '{seq_col}' and "
                  f"'{score_col}' columns (found: {cols}). Skipping center_trinuc_all64.png.")
            return None

        k = int((self.config.get("eda") or {}).get("mid_kmer_size", 3))
        start = self._CENTER_START
        seqs = data[seq_col].astype(str).str.upper()
        long_enough = seqs.str.len() >= start + k
        if not long_enough.any():
            print(f"ERROR: all-centers heatmap: no sequence is long enough for a center at "
                  f"[{start}:{start + k}]. Skipping center_trinuc_all64.png.")
            return None
        if not long_enough.all():
            print(f"  WARNING: {int((~long_enough).sum())} sequences shorter than {start + k} nt "
                  f"were left out of the all-centers table")

        work = pd.DataFrame({
            'center': seqs[long_enough].str[start:start + k],
            'score': pd.to_numeric(data.loc[long_enough, score_col], errors='coerce'),
        }).dropna(subset=['score'])
        table = (work.groupby('center')['score']
                 .agg(mean='mean', sd='std', n='count')
                 .sort_values('mean', ascending=False, kind='mergesort')
                 .reset_index())
        if len(table) == 0:
            print("ERROR: all-centers heatmap: no usable rows. Skipping center_trinuc_all64.png.")
            return None
        table.insert(0, 'rank', range(1, len(table) + 1))
        table['gc_step'] = table['center'].str.contains('GC')
        table.to_csv(os.path.join(output_path, 'all_centers_ranked64.csv'), index=False)

        n_rows = len(table)
        vals = table['mean'].values.reshape(-1, 1)
        fig, ax = plt.subplots(figsize=(6.2, 0.22 * n_rows + 0.8))
        im = ax.imshow(vals, cmap='RdBu_r', aspect='auto', vmin=vals.min(), vmax=vals.max())
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([f"{c}{'*' if g else ''}" for c, g in zip(table['center'], table['gc_step'])],
                           fontsize=7, fontfamily='monospace')
        ax.set_xticks([])
        ax.grid(False)
        # White text on the saturated ends of the colormap, black in the pale middle.
        mid = (vals.min() + vals.max()) / 2.0
        half = max((vals.max() - vals.min()) / 2.0, 1e-12)
        for i, row in enumerate(table.itertuples(index=False)):
            sd_txt = 'nan' if pd.isna(row.sd) else f"{row.sd:.2f}"
            ax.text(0.0, i, f"{row.mean:.3f}   sd {sd_txt}   n {int(row.n)}",
                    ha='center', va='center', fontsize=6,
                    color='white' if abs(row.mean - mid) / half > 0.6 else 'black')
        n_gc = int(table['gc_step'].sum())
        ax.set_title(f"{primase_label}: all {n_rows} central trinucleotides ranked by mean binding\n"
                     f"(* = center contains a 5'-GC-3' step, {n_gc} centers)", fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Mean binding score', fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(output_path, 'center_trinuc_all64.png'), dpi=200, bbox_inches='tight')
        plt.close(fig)

        gc_ranks = table.loc[table['gc_step'], 'rank'].tolist()
        print(f"  Saved: all_centers_ranked64.csv, center_trinuc_all64.png "
              f"({n_rows} centers; top 5: {', '.join(table['center'].head(5))}; "
              f"ranks of the {n_gc} GC-step centers: {gc_ranks})")
        return table

    def _plot_rl_centers_per_motif(self, exp_df, centers, output_path, primase_label):
        """
        Thesis SI figure "per-motif PBM and activity for the RL top centers".

        For every candidate center (given in candidate-rank order) take the
        experimental oligos that contain it as a substring ANYWHERE in the
        sequence, and show their binding (left) and activity (right, if the
        experimental file has an activity column) as box + strip plots.
        Reference lines are the mean and median over ALL experimental oligos.

        Centers are shown in two groups: those containing a strict 5'-GC-3'
        step first, the rest after, each group in candidate-rank order.

        Writes rl_top8_per_motif.csv (one row per motif plus an "ALL" row) and
        rl_top8_per_motif.png. Returns the summary DataFrame, or None.
        """
        from matplotlib.patches import Patch

        if not centers:
            print("  WARNING: no candidate centers; per-motif figure not produced")
            return None

        seqs = exp_df['sequence'].astype(str).str.upper()
        has_activity = 'activity' in exp_df.columns
        binding = exp_df['binding']
        activity = pd.to_numeric(exp_df['activity'], errors='coerce') if has_activity else None

        def n_occurrences(seq, motif):
            return sum(1 for i in range(len(seq) - len(motif) + 1) if seq[i:i + len(motif)] == motif)

        ordered = [c for c in centers if 'GC' in c] + [c for c in centers if 'GC' not in c]
        n_total = len(exp_df)
        rows, masks = [], {}
        for motif in ordered:
            mask = seqs.apply(lambda s: motif in s)
            masks[motif] = mask
            row = {
                'motif': motif,
                'group': 'GC-step' if 'GC' in motif else 'no GC step',
                'n_oligos': int(mask.sum()),
                'k_occurrences': int(seqs.apply(lambda s: n_occurrences(s, motif)).sum()),
                'fraction_of_oligos': mask.sum() / n_total,
                'pbm_mean': binding[mask].mean(),
                'pbm_median': binding[mask].median(),
            }
            if has_activity:
                row['au_mean'] = activity[mask].mean()
                row['au_median'] = activity[mask].median()
            rows.append(row)
        all_row = {
            'motif': 'ALL', 'group': 'all oligos', 'n_oligos': n_total,
            'k_occurrences': np.nan, 'fraction_of_oligos': 1.0,
            'pbm_mean': binding.mean(), 'pbm_median': binding.median(),
        }
        if has_activity:
            all_row['au_mean'] = activity.mean()
            all_row['au_median'] = activity.median()
        summary = pd.DataFrame(rows + [all_row])
        summary.to_csv(os.path.join(output_path, 'rl_top8_per_motif.csv'), index=False)

        panels = [('PBM binding score', binding, 'PBM binding distribution (per candidate center motif)')]
        if has_activity:
            panels.append(('Activity (AU)', activity, 'Activity distribution (per candidate center motif)'))

        color_gc, color_other = '#6FA8C7', '#F0A868'
        dot_gc, dot_other = '#2E86AB', '#E67E22'
        rng = np.random.default_rng(0)  # local generator: jitter only, global RNG untouched

        fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 6.2), squeeze=False)
        for ax, (ylabel, values, title) in zip(axes[0], panels):
            for pos, motif in enumerate(ordered):
                vals = values[masks[motif]].dropna().values
                is_gc = 'GC' in motif
                if len(vals) > 0:
                    bp = ax.boxplot([vals], positions=[pos], widths=0.55, patch_artist=True,
                                    showfliers=False, medianprops=dict(color='black', linewidth=1.6))
                    for box in bp['boxes']:
                        box.set_facecolor(color_gc if is_gc else color_other)
                        box.set_alpha(0.65)
                    ax.scatter(pos + rng.uniform(-0.16, 0.16, size=len(vals)), vals, s=22, zorder=3,
                               color=dot_gc if is_gc else dot_other, edgecolors='black', linewidths=0.4)
            ax.axhline(values.median(), color='gray', linestyle='--', linewidth=1.2,
                       label=f'All-{n_total} median = {values.median():.0f}')
            ax.axhline(values.mean(), color='#C0392B', linestyle='-', linewidth=1.4,
                       label=f'All-{n_total} mean = {values.mean():.0f}')
            ax.set_xticks(range(len(ordered)))
            ax.set_xticklabels([f"{m}\nn={int(masks[m].sum())}\nk={int(r['k_occurrences'])}"
                                for m, r in zip(ordered, rows)], fontsize=9)
            ax.set_xlim(-0.6, len(ordered) - 0.4)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_title(title, fontsize=12)
            ax.grid(axis='y', alpha=0.3)
            ax.grid(axis='x', visible=False)
            ax.legend(fontsize=9, framealpha=0.9)

        gc_list = [m for m in ordered if 'GC' in m]
        other_list = [m for m in ordered if 'GC' not in m]
        handles = []
        if gc_list:
            handles.append(Patch(facecolor=color_gc, alpha=0.65,
                                 label=f"Center with a 5'-GC-3' step ({', '.join(gc_list)})"))
        if other_list:
            handles.append(Patch(facecolor=color_other, alpha=0.65,
                                 label=f"Center without a GC step ({', '.join(other_list)})"))
        fig.suptitle(f"{primase_label}: top-{len(ordered)} candidate centers in the {n_total} "
                     f"experimental oligos, binding and activity per motif", fontsize=13)
        fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False, fontsize=10,
                   bbox_to_anchor=(0.5, 0.95))
        fig.text(0.5, 0.005, f"n = oligos containing the motif (anywhere); k = total occurrences "
                             f"across the {n_total}-oligo set.",
                 ha='center', fontsize=9, style='italic', color='dimgray')
        fig.tight_layout(rect=(0, 0.03, 1, 0.90))
        fig.savefig(os.path.join(output_path, 'rl_top8_per_motif.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)

        best = summary.iloc[:-1].sort_values('pbm_mean', ascending=False).iloc[0]
        msg = (f"  Saved: rl_top8_per_motif.csv, rl_top8_per_motif.png | all-{n_total} PBM "
               f"mean={binding.mean():,.1f} median={binding.median():,.1f}")
        if has_activity:
            msg += f" | AU mean={activity.mean():.1f} median={activity.median():.1f}"
        msg += (f" | highest mean PBM: {best['motif']} ({best['pbm_mean']:,.1f}, n={int(best['n_oligos'])})"
                f" | min share of oligos per motif: {summary['fraction_of_oligos'].iloc[:-1].min():.1%}")
        print(msg)
        return summary

    def run_center_validation(self, compare_config=None, verbose=True):
        """
        Cross-primase center validation: rank all trinucleotide centers by mean binding,
        compute enrichment folds, robustness, and generate 5 publication-quality plots.

        Works for ANY primase — T7 shows GTC dominance, MT shows GC-step, etc.

        Reads from existing pipeline outputs:
        - eda/mid_kmers/middle_kmers_statistics.csv  (center rankings)
        - deep_eda/center_enrichment.csv             (enrichment folds)
        - robust_centers/robust_centers_stats.csv     (robustness data)
        - sequence_generation/validation_candidates.csv (RL sequences)

        Optional: compare_config path to a second primase config for cross-comparison.

        Outputs to: results/<run_tag>/center_validation/
        """
        print("=" * 80)
        print("=== CENTER VALIDATION: Cross-Primase Recognition Analysis ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("center_validation")
        os.makedirs(output_path, exist_ok=True)

        # ===== LOAD CENTER STATISTICS =====
        center_stats_path = self._path("eda", "mid_kmers", "middle_kmers_statistics.csv")
        if not os.path.exists(center_stats_path):
            print(f"ERROR: Center statistics not found at {center_stats_path}")
            print("Run --flow eda first to generate center statistics.")
            return None
        center_stats = pd.read_csv(center_stats_path)
        print(f"Loaded {len(center_stats)} center trinucleotides from EDA")

        # ===== LOAD ENRICHMENT DATA =====
        enrichment_path = self._path("deep_eda", "center_enrichment.csv")
        enrichment_df = None
        if os.path.exists(enrichment_path):
            enrichment_df = pd.read_csv(enrichment_path)
            print(f"Loaded enrichment data: {len(enrichment_df)} centers")
        else:
            print("WARNING: No enrichment data found (run --flow deep_eda). Skipping enrichment plots.")

        # ===== LOAD ROBUSTNESS DATA =====
        robustness_path = self._path("robust_centers", "robust_centers_stats.csv")
        robustness_df = None
        if os.path.exists(robustness_path):
            robustness_df = pd.read_csv(robustness_path)
            print(f"Loaded robustness data: {len(robustness_df)} centers")
        else:
            print("WARNING: No robustness data found (run --flow robust_centers). Skipping robustness plots.")

        # ===== LOAD RL CANDIDATES =====
        rl_path = self._path("sequence_generation", "validation_candidates.csv")
        rl_df = None
        if os.path.exists(rl_path):
            rl_df = pd.read_csv(rl_path)
            # Normalize column name: 'type' or 'group'
            if 'type' in rl_df.columns and 'group' not in rl_df.columns:
                rl_df = rl_df.rename(columns={'type': 'group'})
            print(f"Loaded RL candidates: {len(rl_df)} sequences")
        else:
            print("WARNING: No RL candidates found (run --flow generate_seq). Skipping composition plot.")

        # Identify primase name for labels
        primase_name = self._run_tag().replace("primase_", "").replace("_train_data", "")
        primase_label = primase_name.upper().replace("_", " ")

        # ===== PLOT 1: ALL CENTERS RANKED =====
        print("\n--- Plot 1: All Centers Ranked by Mean Binding ---")
        center_stats_sorted = center_stats.sort_values('mean', ascending=False).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(16, 6))
        colors = ['#2196F3' if i == 0 else '#64B5F6' if i < 5 else '#BBDEFB' if i < 10 else '#E0E0E0'
                  for i in range(len(center_stats_sorted))]
        bars = ax.bar(range(len(center_stats_sorted)), center_stats_sorted['mean'], color=colors, edgecolor='white')

        # Highlight #1 with annotation
        top_center = center_stats_sorted.iloc[0]
        second_center = center_stats_sorted.iloc[1]
        gap_pct = ((top_center['mean'] - second_center['mean']) / second_center['mean']) * 100

        ax.annotate(f"{top_center['mid_kmer']}\n{top_center['mean']:.3f}\n({gap_pct:.0f}% gap)",
                    xy=(0, top_center['mean']), xytext=(3, top_center['mean'] * 1.15),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2),
                    fontsize=12, color='red', ha='center')

        ax.set_xticks(range(len(center_stats_sorted)))
        ax.set_xticklabels(center_stats_sorted['mid_kmer'], rotation=90, fontsize=7)
        ax.set_ylabel('Mean Binding Score', fontsize=12)
        ax.set_title(f'{primase_label} — All {len(center_stats_sorted)} Center Trinucleotides Ranked by Mean Binding', fontsize=14)
        ax.set_xlabel('Center Trinucleotide', fontsize=12)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'all_centers_ranked.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: all_centers_ranked.png — Top: {top_center['mid_kmer']} ({top_center['mean']:.3f}), gap={gap_pct:.1f}%")

        # ===== PLOT 1B: ALL CENTERS HEATMAP WITH MEAN / SD / N (from training data) =====
        # Plot 1 above is a bar chart of the means only; this one is the annotated
        # ranked heatmap (mean, sd, n per row, GC-step rows starred).
        print("\n--- Plot 1B: All Centers Ranked Heatmap (mean, sd, n) ---")
        try:
            self._plot_all_centers_heatmap(output_path, primase_label)
        except Exception as e:
            plt.close('all')
            print(f"ERROR: all-centers heatmap failed: {type(e).__name__}: {e}")

        # ===== PLOT 2: TOP-10 CENTERS WITH ENRICHMENT =====
        print("\n--- Plot 2: Top-10 Centers with Enrichment ---")
        top10 = center_stats_sorted.head(10).copy()

        fig, ax1 = plt.subplots(figsize=(12, 6))
        x = range(len(top10))
        bars = ax1.bar(x, top10['mean'], color='#1976D2', alpha=0.85, label='Mean Binding')
        ax1.set_ylabel('Mean Binding Score', fontsize=12, color='#1976D2')
        ax1.set_xlabel('Center Trinucleotide', fontsize=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels(top10['mid_kmer'], fontsize=11)

        # Add enrichment as text if available
        if enrichment_df is not None:
            enrich_map = dict(zip(enrichment_df['center'], enrichment_df['fold_high_vs_low']))
            for i, row in enumerate(top10.itertuples()):
                fold = enrich_map.get(row.mid_kmer, None)
                if fold is not None:
                    ax1.text(i, row.mean + 0.003, f'{fold:.1f}×', ha='center', fontsize=9,
                             color='#D32F2F')
            ax1.text(0.95, 0.95, 'Red numbers = enrichment fold\n(top 10% vs bottom 10% binders)',
                     transform=ax1.transAxes, fontsize=9, va='top', ha='right',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax1.set_title(f'{primase_label} — Top 10 Center Trinucleotides', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'top10_centers.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: top10_centers.png")

        # ===== PLOT 2B: TWO-PANEL — MEAN BINDING + ENRICHMENT (journal style) =====
        if enrichment_df is not None:
            print("\n--- Plot 2B: Two-Panel Mean Binding + Enrichment ---")
            top10_enrich = top10.copy()
            enrich_map = dict(zip(enrichment_df['center'], enrichment_df['fold_high_vs_low']))
            top10_enrich['enrichment'] = top10_enrich['mid_kmer'].map(enrich_map).fillna(1.0)

            fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5.5))

            # Left panel: Mean Binding with error bars
            x = range(len(top10_enrich))
            colors_left = ['#E65100' if i == 0 else '#FB8C00' if i < 3 else '#1976D2'
                           for i in range(len(top10_enrich))]
            ax_left.bar(x, top10_enrich['mean'], yerr=top10_enrich['std'],
                        color=colors_left, edgecolor='white', capsize=3, alpha=0.85)
            ax_left.set_xticks(x)
            ax_left.set_xticklabels(top10_enrich['mid_kmer'], fontsize=10)
            ax_left.set_ylabel('Mean Binding Score')
            ax_left.set_xlabel('Center Trinucleotide')
            ax_left.set_title('Top 10 Centers — Mean Binding')

            # Right panel: Enrichment fold
            colors_right = ['#E65100' if fold > 3 else '#FB8C00' if fold > 2 else '#1976D2'
                            for fold in top10_enrich['enrichment']]
            bars_r = ax_right.bar(x, top10_enrich['enrichment'],
                                  color=colors_right, edgecolor='white', alpha=0.85)
            # Add fold labels inside bars
            for i, (bar, fold) in enumerate(zip(bars_r, top10_enrich['enrichment'])):
                if fold > 0.5:
                    ax_right.text(bar.get_x() + bar.get_width()/2, fold + 0.05,
                                  f'{fold:.1f}x', ha='center', va='bottom', fontsize=9)
            ax_right.axhline(1.0, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
            ax_right.set_xticks(x)
            ax_right.set_xticklabels(top10_enrich['mid_kmer'], fontsize=10)
            ax_right.set_ylabel('Fold Enrichment (Top 10% / Bottom 10%)')
            ax_right.set_xlabel('Center Trinucleotide')
            ax_right.set_title('Enrichment in High Binders')

            fig.suptitle(f'{primase_label}: Top Centers — Mean Binding AND Enrichment',
                         fontsize=14, fontweight='bold')
            plt.tight_layout()
            for ext in ['png', 'svg']:
                plt.savefig(os.path.join(output_path, f'top10_binding_and_enrichment.{ext}'),
                            dpi=300, bbox_inches='tight')
            plt.close()
            print("  Saved: top10_binding_and_enrichment.png/svg")

        # ===== PLOT 3: ENRICHMENT VS ROBUSTNESS =====
        if enrichment_df is not None and robustness_df is not None:
            print("\n--- Plot 3: Enrichment vs Robustness ---")
            merged = enrichment_df.merge(robustness_df, on='center', how='inner')
            if len(merged) > 0:
                fig, ax = plt.subplots(figsize=(10, 8))
                scatter = ax.scatter(merged['fold_high_vs_low'], merged['robustness'],
                                     s=80, alpha=0.6, c='#1976D2', edgecolors='white')

                # Label top-right quadrant (enriched + robust)
                enrich_thresh = merged['fold_high_vs_low'].median()
                robust_thresh = merged['robustness'].median()
                ax.axvline(enrich_thresh, color='gray', linestyle='--', alpha=0.5)
                ax.axhline(robust_thresh, color='gray', linestyle='--', alpha=0.5)

                # Label top centers
                top_mask = (merged['fold_high_vs_low'] >= enrich_thresh) & (merged['robustness'] >= robust_thresh)
                for _, row in merged[top_mask].nlargest(8, 'fold_high_vs_low').iterrows():
                    ax.annotate(row['center'], (row['fold_high_vs_low'], row['robustness']),
                                fontsize=10, color='red',
                                xytext=(5, 5), textcoords='offset points')

                # Always label #1 center
                top1 = merged.loc[merged['fold_high_vs_low'].idxmax()]
                ax.annotate(top1['center'], (top1['fold_high_vs_low'], top1['robustness']),
                            fontsize=12, color='darkred',
                            xytext=(8, 8), textcoords='offset points',
                            arrowprops=dict(arrowstyle='->', color='red'))

                ax.set_xlabel('Enrichment Fold (Top 10% vs Bottom 10%)', fontsize=12)
                ax.set_ylabel('Robustness (binding in low-GT context)', fontsize=12)
                ax.set_title(f'{primase_label} — Center Enrichment vs Robustness', fontsize=14)

                # Quadrant labels
                ax.text(0.02, 0.98, 'Robust but\nnot enriched', transform=ax.transAxes,
                        fontsize=9, va='top', ha='left', color='gray')
                ax.text(0.98, 0.98, 'ENRICHED +\nROBUST', transform=ax.transAxes,
                        fontsize=10, va='top', ha='right', color='green')
                ax.text(0.98, 0.02, 'Enriched but\ncontext-dependent', transform=ax.transAxes,
                        fontsize=9, va='bottom', ha='right', color='gray')

                plt.tight_layout()
                plt.savefig(os.path.join(output_path, 'enrichment_vs_robustness.png'), dpi=300, bbox_inches='tight')
                plt.close()
                print("  Saved: enrichment_vs_robustness.png")
        else:
            print("  Skipping enrichment vs robustness (missing data)")

        # ===== PLOT 4: CROSS-PRIMASE COMPARISON =====
        if compare_config is not None:
            print("\n--- Plot 4: Cross-Primase Comparison ---")
            # Load second primase's center stats
            try:
                with open(compare_config, 'r', encoding='utf-8') as f:
                    compare_cfg = yaml.safe_load(f)
                compare_tag = compare_cfg.get("primase_name") or compare_cfg.get("run_tag")
                if not compare_tag:
                    dp = compare_cfg.get("data_path", "")
                    compare_tag = os.path.splitext(os.path.basename(dp))[0] if dp else "compare"
                compare_base = os.path.join(self.config.get("results_path", "results"), compare_tag)
                compare_center_path = os.path.join(compare_base, "eda", "mid_kmers", "middle_kmers_statistics.csv")

                if os.path.exists(compare_center_path):
                    compare_centers = pd.read_csv(compare_center_path)
                    compare_label = compare_tag.replace("primase_", "").replace("_train_data", "").upper().replace("_", " ")

                    n_show = 5
                    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

                    # Current primase (left panel)
                    top_a = center_stats_sorted.head(n_show)
                    colors_a = ['#66BB6A'] * n_show  # green for MT
                    axes[0].barh(range(n_show), top_a['mean'].values[::-1], color=colors_a[::-1])
                    axes[0].set_yticks(range(n_show))
                    axes[0].set_yticklabels(top_a['mid_kmer'].values[::-1], fontsize=12)
                    for i, val in enumerate(top_a['mean'].values[::-1]):
                        axes[0].text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=10)
                    axes[0].set_xlabel('Mean Binding Score')
                    axes[0].set_title(f'{primase_label} — Top {n_show}', fontsize=13, color='#2E7D32')

                    # Comparison primase (right panel)
                    compare_sorted = compare_centers.sort_values('mean', ascending=False)
                    top_b = compare_sorted.head(n_show)
                    # Highlight #1 center differently
                    colors_b = ['#EF5350'] + ['#FFA726'] * (n_show - 1)  # red for #1, orange for rest
                    axes[1].barh(range(n_show), top_b['mean'].values[::-1], color=colors_b[::-1])
                    axes[1].set_yticks(range(n_show))
                    axes[1].set_yticklabels(top_b['mid_kmer'].values[::-1], fontsize=12)
                    for i, val in enumerate(top_b['mean'].values[::-1]):
                        axes[1].text(val + 0.002, i, f'{val:.3f}', va='center', fontsize=10)
                    axes[1].set_xlabel('Mean Binding Score')
                    axes[1].set_title(f'{compare_label} — Top {n_show}', fontsize=13, color='#E65100')

                    fig.suptitle('Same Pipeline → Different Organisms → Different Mechanisms Discovered',
                                fontsize=14)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_path, 'cross_primase_comparison.png'), dpi=300, bbox_inches='tight')
                    plt.savefig(os.path.join(output_path, 'cross_primase_comparison.svg'), bbox_inches='tight')
                    plt.close()
                    print("  Saved: cross_primase_comparison.png/svg")
                else:
                    print(f"ERROR: cross-primase comparison not produced: comparison center stats "
                          f"not found at {compare_center_path} (run --flow eda for that primase first)")
            except Exception as e:
                plt.close('all')
                print(f"ERROR: cross-primase comparison not produced: {type(e).__name__}: {e}")
        else:
            print("\n--- Plot 4: Cross-Primase Comparison (skipped — no compare_config) ---")

        # ===== PLOT 5: RL SEQUENCE COMPOSITION =====
        if rl_df is not None:
            missing_rl_cols = [c for c in ('group', 'sequence') if c not in rl_df.columns]
            if missing_rl_cols:
                print(f"ERROR: RL composition plot not produced: {rl_path} lacks column(s) "
                      f"{missing_rl_cols} ('group' may also be named 'type'). "
                      f"Found: {list(rl_df.columns)}")
                rl_df = None
            elif len(rl_df) == 0:
                print(f"  WARNING: {rl_path} has no rows. Skipping composition plot.")
                rl_df = None
        if rl_df is not None:
            print("\n--- Plot 5: RL Sequence Composition ---")
            top_rl = rl_df[rl_df['group'].str.upper() == 'TOP'].copy()
            if len(top_rl) == 0:
                top_rl = rl_df.head(20)  # fallback

            # Compute nucleotide composition for each sequence
            compositions = []
            for _, row in top_rl.iterrows():
                seq = row['sequence']
                total = len(seq)
                comp = {nuc: seq.count(nuc) / total * 100 for nuc in 'ACGT'}
                comp['center'] = row.get('center', '?')
                comp['method'] = row.get('method', 'unknown')
                compositions.append(comp)
            comp_df = pd.DataFrame(compositions)

            fig, ax = plt.subplots(figsize=(12, 6))
            x = range(len(comp_df))
            bottom = np.zeros(len(comp_df))
            colors_nuc = {'A': '#E53935', 'C': '#1E88E5', 'G': '#43A047', 'T': '#FDD835'}
            for nuc in 'ACGT':
                vals = comp_df[nuc].values
                ax.bar(x, vals, bottom=bottom, color=colors_nuc[nuc], label=nuc, width=0.8)
                bottom += vals

            ax.set_xticks(x)
            labels = [f"{r['center']}\n({r['method'].split('_')[0]})" for _, r in comp_df.iterrows()]
            ax.set_xticklabels(labels, fontsize=8, rotation=45, ha='right')
            ax.set_ylabel('Nucleotide %', fontsize=12)
            ax.set_title(f'{primase_label} — RL-Generated TOP Sequence Composition', fontsize=14)
            ax.legend(title='Nucleotide', loc='upper right')
            ax.set_ylim(0, 105)

            plt.tight_layout()
            plt.savefig(os.path.join(output_path, 'rl_composition.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print("  Saved: rl_composition.png")
        else:
            print("  Skipping RL composition (no candidates found)")

        # ===== SAVE SUMMARY CSV =====
        summary = center_stats_sorted[['mid_kmer', 'count', 'mean', 'std']].copy()
        summary.columns = ['center', 'count', 'mean_binding', 'std_binding']
        summary['rank'] = range(1, len(summary) + 1)
        if enrichment_df is not None:
            enrich_map = dict(zip(enrichment_df['center'], enrichment_df['fold_high_vs_low']))
            summary['enrichment_fold'] = summary['center'].map(enrich_map)
        if robustness_df is not None:
            robust_map = dict(zip(robustness_df['center'], robustness_df['robustness']))
            summary['robustness'] = summary['center'].map(robust_map)
        summary.to_csv(os.path.join(output_path, 'center_validation_summary.csv'), index=False)

        elapsed = time.time() - start_time
        print(f"\n{'=' * 80}")
        print(f"CENTER VALIDATION completed in {elapsed:.1f}s")
        print(f"Output: {output_path}")
        print(f"Top center: {center_stats_sorted.iloc[0]['mid_kmer']} (mean={center_stats_sorted.iloc[0]['mean']:.4f})")
        print(f"{'=' * 80}")
        return summary


    # Strict 5'-GC-3' step: eight trinucleotides. The superseded five-member set
    # (AGC, GCT, TGC, GCC, GCA) is kept only to reproduce archived numbers.
    GC_STEP_STRICT_8 = ("GCA", "GCC", "GCG", "GCT", "AGC", "CGC", "GGC", "TGC")
    GC_STEP_LEGACY_5 = ("AGC", "GCT", "TGC", "GCC", "GCA")
    # The 36-mers are read as 14 nt flank | 8 nt centre window | 14 nt flank.
    OLIGO_CENTRE_WINDOW = (14, 22)

    def _retrospective_gc_step_comparison(self, exp_df, output_path,
                                          motifs=None, verbose=True):
        """
        Retrospective test of the centre GC step against PBM binding, on the 59 genomic
        oligonucleotides.

        This compares BINDING, not primer synthesis activity. The two are different
        measurements and the distinction is the reason an earlier activity-based claim was
        withdrawn: see the notes below.

        Definitions, all fixed here rather than left to the caller:
          * a GC step is the strict 5'-GC-3', eight trinucleotides. The archived
            five-member set is a superseded definition and is available through
            `motifs` for reproducing old numbers, never as the default.
          * the centre window of each 36-mer is positions 14 to 22, zero-based, which
            leaves 14 nucleotides of flank on each side.
          * occurrences are counted overlapping.

        Reproduces, on data/experimental_59_oligos.csv:
            n with a centre GC step      28
            n without                    31
            median binding            22,392 AU  vs  15,736 AU
            Mann-Whitney, two-sided    p = 0.0096
            rank-biserial                 +0.394
            Spearman, counts vs binding rho = +0.344, p = 0.0077

        Deliberately NOT reported, because they could not be reproduced from the archived
        data and procedure: an activity p of 0.001, and the 78.5 / 5 / 16.5 per-cent
        activity classes, which depended on an activity threshold that is not documented
        anywhere in the project. They are not restored by adding an alternative test.

        Writes retrospective_gc_step_59oligos.csv. Returns the statistics as a dict, or
        None when the experimental table has no usable binding column.
        """
        motifs = tuple(motifs) if motifs else self.GC_STEP_STRICT_8
        lo, hi = self.OLIGO_CENTRE_WINDOW

        cols = {c.lower(): c for c in exp_df.columns}
        if "sequence" not in cols or "binding" not in cols:
            if verbose:
                print("  retrospective GC-step comparison: skipped "
                      "(need `sequence` and `binding` columns)")
            return None

        seqs = exp_df[cols["sequence"]].astype(str)
        binding = pd.to_numeric(exp_df[cols["binding"]], errors="coerce")
        keep = seqs.str.len().ge(hi) & binding.notna()
        if int(keep.sum()) < 4:
            if verbose:
                print("  retrospective GC-step comparison: skipped (too few usable rows)")
            return None
        seqs, binding = seqs[keep], binding[keep]

        counts = np.array([
            sum(len(re.findall("(?=%s)" % m, s[lo:hi])) for m in motifs) for s in seqs
        ])
        b = binding.to_numpy(float)
        has = counts > 0
        n_has, n_without = int(has.sum()), int((~has).sum())
        if n_has < 2 or n_without < 2:
            if verbose:
                print("  retrospective GC-step comparison: skipped (a group is empty)")
            return None

        u, p_two = mannwhitneyu(b[has], b[~has], alternative="two-sided")
        rank_biserial = 2.0 * u / (n_has * n_without) - 1.0
        rho, p_rho = spearmanr(counts, b)

        stats_d = {
            "motif_set": "strict_8" if tuple(motifs) == self.GC_STEP_STRICT_8 else "custom",
            "n_motifs": len(motifs),
            "centre_window": "%d:%d" % (lo, hi),
            "n_with_gc_step": n_has,
            "n_without_gc_step": n_without,
            "median_binding_with": float(np.median(b[has])),
            "median_binding_without": float(np.median(b[~has])),
            "mwu_U": float(u),
            "mwu_p_two_sided": float(p_two),
            "rank_biserial": float(rank_biserial),
            "spearman_rho_counts_vs_binding": float(rho),
            "spearman_p": float(p_rho),
            "measurement": "PBM binding (not primer synthesis activity)",
        }
        pd.DataFrame([stats_d]).to_csv(
            os.path.join(output_path, "retrospective_gc_step_59oligos.csv"), index=False)
        if verbose:
            print(f"  Retrospective GC step vs binding on {len(b)} oligos: "
                  f"n={n_has} vs {n_without}, medians "
                  f"{np.median(b[has]):,.0f} vs {np.median(b[~has]):,.0f} AU, "
                  f"two-sided MWU p={p_two:.4f}, rank-biserial={rank_biserial:+.3f}")
        return stats_d

    def run_experimental_validation(self, experimental_csv=None, candidates_csv=None, verbose=True):
        """
        Validate candidate sequences against independent experimental oligo data.

        Takes candidate center trinucleotides and checks how well their density
        in experimental sequences predicts binding. Generates 5 plots:
        1. Center density across binding quartiles
        2. Per-center binding enrichment
        3. Density vs binding scatter
        4. Star oligo examples
        5. Summary statistics table

        Args:
            experimental_csv: Path to experimental oligo CSV with columns:
                              oligo, sequence, binding, activity (optional)
            candidates_csv:   Path to candidate CSV with columns:
                              Type, Center, Sequence, Predicted_Score
                              If None, uses validation_candidates.csv from sequence_generation.

        Outputs to: results/<run_tag>/experimental_validation/
        """
        from scipy.stats import spearmanr, mannwhitneyu
        from matplotlib.patches import FancyBboxPatch

        print("=" * 80)
        print("=== EXPERIMENTAL VALIDATION: Candidates vs Independent Data ===")
        print("=" * 80)
        start_time = time.time()

        output_path = self._path("experimental_validation")
        os.makedirs(output_path, exist_ok=True)

        # ===== LOAD EXPERIMENTAL DATA =====
        if experimental_csv is None:
            # Try default location
            experimental_csv = self.config.get("experimental_data_path")
        if experimental_csv is None or not os.path.exists(str(experimental_csv)):
            print(f"ERROR: Experimental data not found at {experimental_csv}")
            print("Provide --experimental-csv or set experimental_data_path in config.")
            return None
        exp_df = pd.read_csv(experimental_csv)
        print(f"Loaded experimental data: {len(exp_df)} oligos")

        # Normalize column names (avoid duplicating 'sequence' if both 'sequence' and 'template' exist)
        has_sequence = any(c.lower().strip() == 'sequence' for c in exp_df.columns)
        col_map = {}
        for col in exp_df.columns:
            cl = col.lower().strip()
            if cl in ('binding', 'binding_score', 'pbm_binding'):
                col_map[col] = 'binding'
            elif cl in ('activity', 'primase_activity'):
                col_map[col] = 'activity'
            elif cl == 'sequence':
                pass  # already named correctly
            elif cl in ('seq', 'template') and not has_sequence:
                col_map[col] = 'sequence'
            elif cl in ('oligo', 'oligo_id', 'id', 'name'):
                col_map[col] = 'oligo'
        exp_df = exp_df.rename(columns=col_map)

        if 'sequence' not in exp_df.columns or 'binding' not in exp_df.columns:
            print(f"ERROR: Experimental CSV must have 'sequence' and 'binding' columns. Found: {list(exp_df.columns)}")
            return None

        # Retrospective test of the centre GC step against binding on this oligo set.
        # Independent of the candidate comparison below, so it runs before it.
        self._retrospective_gc_step_comparison(exp_df, output_path, verbose=verbose)

        # ===== LOAD CANDIDATES =====
        if candidates_csv is None:
            candidates_csv = self._path("sequence_generation", "validation_candidates.csv")
        if not os.path.exists(str(candidates_csv)):
            print(f"ERROR: Candidates not found at {candidates_csv}")
            return None
        cand_df = pd.read_csv(candidates_csv)
        # Normalize columns
        if 'type' in cand_df.columns and 'Type' not in cand_df.columns:
            cand_df = cand_df.rename(columns={'type': 'Type'})
        if 'center' in cand_df.columns and 'Center' not in cand_df.columns:
            cand_df = cand_df.rename(columns={'center': 'Center'})
        # Also accept 'group'/'Group' as the type column (as run_center_validation does)
        if 'Type' not in cand_df.columns:
            for alt in ('group', 'Group', 'TYPE'):
                if alt in cand_df.columns:
                    cand_df = cand_df.rename(columns={alt: 'Type'})
                    break
        print(f"Loaded candidates: {len(cand_df)} sequences")

        if 'Center' not in cand_df.columns:
            print(f"ERROR: Candidates CSV must have a 'Center' (or 'center') column. "
                  f"Found: {list(cand_df.columns)}")
            return None
        if len(cand_df) == 0:
            print(f"ERROR: Candidates CSV has no rows: {candidates_csv}")
            return None

        # Experimental rows must have a sequence and a numeric binding value
        exp_df['binding'] = pd.to_numeric(exp_df['binding'], errors='coerce')
        usable = exp_df['sequence'].notna() & exp_df['binding'].notna()
        if not usable.all():
            print(f"  WARNING: dropping {int((~usable).sum())} experimental rows with missing "
                  f"sequence or non-numeric binding")
            exp_df = exp_df[usable].reset_index(drop=True)
        if len(exp_df) == 0:
            print(f"ERROR: Experimental CSV has no usable rows (sequence + numeric binding): {experimental_csv}")
            return None

        # Get TOP candidate centers
        if 'Type' in cand_df.columns:
            top_mask = cand_df['Type'].astype(str).str.upper().isin(['TOP', 'MAXIMIZE'])
        else:
            print("  WARNING: candidates file has no 'Type'/'group' column; using ALL candidates as TOP")
            top_mask = pd.Series(True, index=cand_df.index)
        if top_mask.sum() == 0:
            top_mask = pd.Series(True, index=cand_df.index)  # use all if no TOP/MAXIMIZE rows
        top_centers = sorted(cand_df.loc[top_mask, 'Center'].unique())
        print(f"TOP candidate centers: {top_centers}")
        # Same centers in candidate-file (rank) order, for the per-motif figure
        top_centers_ranked = list(dict.fromkeys(
            str(c).strip().upper() for c in cand_df.loc[top_mask, 'Center'] if pd.notna(c)))

        primase_label = self._run_tag().replace("primase_", "").replace("_train_data", "").upper().replace("_", " ")

        # ===== COMPUTE CENTER DENSITY FOR EACH EXPERIMENTAL OLIGO =====
        def count_centers_in_seq(seq, centers):
            """Count how many of the candidate center trinucleotides appear in a sequence."""
            seq = seq.upper()
            count = 0
            for i in range(len(seq) - 2):
                if seq[i:i+3] in centers:
                    count += 1
            return count

        def unique_centers_in_seq(seq, centers):
            """Count unique candidate centers found in a sequence."""
            seq = seq.upper()
            found = set()
            for i in range(len(seq) - 2):
                tri = seq[i:i+3]
                if tri in centers:
                    found.add(tri)
            return len(found)

        top_centers_set = set(top_centers)
        exp_df['top_density'] = exp_df['sequence'].apply(lambda s: count_centers_in_seq(s, top_centers_set))
        exp_df['top_unique'] = exp_df['sequence'].apply(lambda s: unique_centers_in_seq(s, top_centers_set))

        # ===== PLOT 1: DENSITY ACROSS BINDING QUARTILES =====
        print("\n--- Plot 1: Center Density vs Binding Quartiles ---")
        quartile_labels = ['Q1\n(Low)', 'Q2', 'Q3', 'Q4\n(High)']
        try:
            exp_df['binding_quartile'] = pd.qcut(exp_df['binding'], 4, labels=quartile_labels)
        except ValueError as e:
            # Tied binding values can make the quartile edges non-unique; rank first to break ties.
            print(f"  WARNING: binding quartiles not unique ({e}); falling back to rank-based quartiles")
            try:
                exp_df['binding_quartile'] = pd.qcut(exp_df['binding'].rank(method='first'), 4,
                                                     labels=quartile_labels)
            except ValueError as e2:
                print(f"ERROR: cannot split {len(exp_df)} experimental oligos into binding quartiles: {e2}")
                return None
        quartile_means = exp_df.groupby('binding_quartile', observed=True)['top_density'].mean()
        if len(quartile_means) != 4:
            # Too few oligos to fill every quartile: keep 4 bars, empty ones as NaN
            quartile_means = quartile_means.reindex(quartile_labels)

        # Mann-Whitney: Q4 vs Q1
        q4 = exp_df[exp_df['binding_quartile'] == 'Q4\n(High)']['top_density']
        q1 = exp_df[exp_df['binding_quartile'] == 'Q1\n(Low)']['top_density']
        if len(q4) > 0 and len(q1) > 0:
            stat, p_val = mannwhitneyu(q4, q1, alternative='greater')
        else:
            p_val = 1.0

        fig, ax = plt.subplots(figsize=(8, 6))
        colors_q = ['#BBDEFB', '#64B5F6', '#2196F3', '#1565C0']
        bars = ax.bar(range(4), quartile_means.values, color=colors_q, edgecolor='white', width=0.7)
        ax.set_xticks(range(4))
        ax.set_xticklabels(quartile_means.index, fontsize=11)
        ax.set_ylabel('Mean Candidate Center Density', fontsize=12)
        ax.set_title(f'{primase_label} — TOP Center Density Across Binding Quartiles\n'
                     f'Mann-Whitney Q4 vs Q1: p = {p_val:.4f}', fontsize=13)

        for i, (bar, val) in enumerate(zip(bars, quartile_means.values)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                    f'{val:.2f}', ha='center', fontsize=11)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'candidate_density_binding_quartiles.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: candidate_density_binding_quartiles.png (p={p_val:.4f})")

        # ===== PLOT 2: PER-CENTER BINDING ENRICHMENT =====
        print("\n--- Plot 2: Per-Center Binding Enrichment ---")
        overall_mean = exp_df['binding'].mean()
        center_enrichment = []
        for center in top_centers:
            has_center = exp_df['sequence'].apply(lambda s: center in s.upper())
            if has_center.sum() >= 3:
                mean_with = exp_df.loc[has_center, 'binding'].mean()
                mean_without = exp_df.loc[~has_center, 'binding'].mean()
                fold = mean_with / mean_without if mean_without > 0 else np.nan
                # Mann-Whitney test
                if has_center.sum() >= 3 and (~has_center).sum() >= 3:
                    _, p = mannwhitneyu(exp_df.loc[has_center, 'binding'],
                                        exp_df.loc[~has_center, 'binding'],
                                        alternative='greater')
                else:
                    p = 1.0
                center_enrichment.append({
                    'center': center, 'mean_with': mean_with, 'mean_without': mean_without,
                    'fold': fold, 'p_value': p, 'n_with': has_center.sum()
                })
        enrich_df = pd.DataFrame(
            center_enrichment,
            columns=['center', 'mean_with', 'mean_without', 'fold', 'p_value', 'n_with'],
        ).sort_values('fold', ascending=False)

        if len(enrich_df) == 0:
            print("  WARNING: no TOP candidate center occurs in >= 3 experimental oligos; "
                  "per_center_binding_enrichment.png not produced")
        if len(enrich_df) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            colors_enr = ['#D32F2F' if p < 0.05 else '#1976D2' for p in enrich_df['p_value']]
            bars = ax.bar(range(len(enrich_df)), enrich_df['fold'], color=colors_enr, edgecolor='white', width=0.7)
            ax.axhline(1.0, color='gray', linestyle='--', alpha=0.5, label='No enrichment')
            ax.set_xticks(range(len(enrich_df)))
            ax.set_xticklabels(enrich_df['center'], fontsize=11)
            ax.set_ylabel('Binding Enrichment Fold', fontsize=12)
            ax.set_title(f'{primase_label} — Per-Center Binding Enrichment in Experimental Data\n'
                         f'(Red = p < 0.05)', fontsize=13)

            for i, (_, row) in enumerate(enrich_df.iterrows()):
                ax.text(i, row['fold'] + 0.02, f'{row["fold"]:.2f}×\np={row["p_value"]:.3f}',
                        ha='center', fontsize=9)

            plt.tight_layout()
            plt.savefig(os.path.join(output_path, 'per_center_binding_enrichment.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print("  Saved: per_center_binding_enrichment.png")

        # ===== PLOT 3: DENSITY VS BINDING SCATTER =====
        print("\n--- Plot 3: Density vs Binding Scatter ---")
        rho, p_rho = spearmanr(exp_df['top_density'], exp_df['binding'])

        fig, ax = plt.subplots(figsize=(10, 7))
        scatter = ax.scatter(exp_df['top_density'], exp_df['binding'],
                             s=80, alpha=0.7, c='#1976D2', edgecolors='white')

        # Label notable oligos
        if 'oligo' in exp_df.columns:
            for _, row in exp_df.nlargest(3, 'binding').iterrows():
                ax.annotate(f"Oligo {row['oligo']}", (row['top_density'], row['binding']),
                            fontsize=9, xytext=(5, 5), textcoords='offset points')

        # Trend line
        if exp_df['top_density'].nunique() > 1:
            z = np.polyfit(exp_df['top_density'], exp_df['binding'], 1)
            x_line = np.linspace(exp_df['top_density'].min(), exp_df['top_density'].max(), 100)
            ax.plot(x_line, np.polyval(z, x_line), 'r--', alpha=0.7, linewidth=2)
        else:
            print("  WARNING: candidate-center density is the same for every oligo; no trend line drawn")

        ax.set_xlabel('Number of TOP Candidate Centers in Sequence', fontsize=12)
        ax.set_ylabel('Experimental Binding', fontsize=12)
        ax.set_title(f'{primase_label} — Candidate Center Density vs Experimental Binding\n'
                     f'Spearman ρ = {rho:+.3f}, p = {p_rho:.4f}', fontsize=13)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'density_vs_binding_scatter.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: density_vs_binding_scatter.png (ρ={rho:+.3f}, p={p_rho:.4f})")

        # ===== PLOT 4: STAR OLIGO EXAMPLES =====
        print("\n--- Plot 4: Star Oligo Validation ---")
        # Find oligos with most candidate centers
        star_oligos = exp_df.nlargest(5, 'top_unique')

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.axis('off')

        y_pos = 0.92
        ax.text(0.5, 0.98, f'{primase_label} — Star Oligos (Most Candidate Centers)',
                fontsize=14, ha='center', va='top', transform=ax.transAxes)

        for _, row in star_oligos.iterrows():
            oligo_id = row.get('oligo', '?')
            seq = row['sequence']
            binding = row['binding']
            activity = row.get('activity', None)
            n_unique = row['top_unique']

            # Find which centers are present
            found_centers = []
            for center in top_centers:
                if center in seq.upper():
                    found_centers.append(center)

            label = f"Oligo {oligo_id}: {n_unique}/{len(top_centers)} centers | Binding: {binding:,.0f}"
            if activity is not None and not pd.isna(activity):
                label += f" | Activity: {activity:.0f} AU"
            label += f"\n  Centers: {', '.join(found_centers)}"

            ax.text(0.05, y_pos, label, fontsize=10, fontfamily='monospace',
                    va='top', transform=ax.transAxes,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
            y_pos -= 0.18

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'star_oligo_validation.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: star_oligo_validation.png")

        # ===== PLOT 5: SUMMARY TABLE =====
        print("\n--- Plot 5: Validation Summary Table ---")
        summary_stats = {
            'Metric': [
                'Density vs Binding (Spearman)',
                f'Q4 vs Q1 density (Mann-Whitney)',
                'Significant centers (p < 0.05)',
                f'Oligos with 3+ centers',
            ],
            'Value': [
                f'ρ = {rho:+.3f}',
                f'p = {p_val:.4f}',
                f'{sum(1 for _, r in enrich_df.iterrows() if r["p_value"] < 0.05)}/{len(enrich_df)}',
                f'{(exp_df["top_unique"] >= 3).sum()}/{len(exp_df)}',
            ],
            'Interpretation': [
                'Positive' if rho > 0 else 'Negative',
                'Significant' if p_val < 0.05 else 'Not significant',
                'Individual centers predict binding' if sum(1 for _, r in enrich_df.iterrows() if r["p_value"] < 0.05) > 0 else 'Trend-level',
                'Enrichment in multi-motif carriers',
            ]
        }
        summary_table = pd.DataFrame(summary_stats)

        fig, ax = plt.subplots(figsize=(12, 3))
        ax.axis('off')
        table = ax.table(cellText=summary_table.values, colLabels=summary_table.columns,
                         loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.0, 1.8)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#1976D2')
                cell.set_text_props(color='white')
            else:
                cell.set_facecolor('#F5F5F5' if row % 2 == 0 else 'white')
        ax.set_title(f'{primase_label} — Experimental Validation Summary', fontsize=14,
                     pad=20)

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'validation_summary_table.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved: validation_summary_table.png")

        # ===== PLOT 6: PER-MOTIF BINDING AND ACTIVITY FOR THE TOP CANDIDATE CENTERS =====
        print("\n--- Plot 6: Per-Motif Binding and Activity (TOP candidate centers) ---")
        try:
            self._plot_rl_centers_per_motif(exp_df, top_centers_ranked, output_path, primase_label)
        except Exception as e:
            plt.close('all')
            print(f"ERROR: per-motif figure (rl_top8_per_motif) failed: {type(e).__name__}: {e}")

        # Save detailed results
        exp_df.to_csv(os.path.join(output_path, 'experimental_oligos_with_density.csv'), index=False)
        enrich_df.to_csv(os.path.join(output_path, 'per_center_enrichment.csv'), index=False)

        elapsed = time.time() - start_time
        print(f"\n{'=' * 80}")
        print(f"EXPERIMENTAL VALIDATION completed in {elapsed:.1f}s")
        print(f"Output: {output_path}")
        print(f"Key result: density-binding ρ={rho:+.3f} (p={p_rho:.4f}), Q4 vs Q1 p={p_val:.4f}")
        print(f"{'=' * 80}")
        return {'rho': rho, 'p_rho': p_rho, 'p_quartile': p_val, 'enrichment': enrich_df}

