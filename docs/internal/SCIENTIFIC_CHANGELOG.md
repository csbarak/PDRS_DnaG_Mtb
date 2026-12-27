# Internal scientific changelog

Audit trail for the 2026-12 reproducibility work. **Internal record, not reviewer-facing.**
Values here were corrected or withdrawn during manuscript preparation and are not part of the
current scientific claims; they are kept so the trail is auditable, not because they are open
questions. The reviewer-facing documents describe the current implementation and do not
rehearse this history.

Primary sources: this repository's Git history, `docs/CLUSTER_LABEL_VERIFICATION.md`, and the
verified bundles under `repo_backups/`.

---

## 1. Withdrawn values. Do not restore.

| Value | Where it came from | Why it is withdrawn | Current value |
|---|---|---|---|
| ρ = 0.573, p = 0.051 | Figure 7c on a mixed `RL_Median` / `Predicted_Score` vector | Two scales in one vector; `RL_Median` is NaN for the 4 minimization controls, so the vector could never span all 12 templates | ρ = +0.622, p = 0.031 |
| p = 0.001 (59 oligonucleotides) | an older 5-trinucleotide centre set, and attributed to activity | Wrong group definition, and wrongly attributed | p = 0.0096 (strict 8-trinucleotide comparison) |
| 78.5%, 5%, 16.5% | activity percentages in an early draft | No calculation in this repository produces them | none; the claim is dropped |
| "detector saturation" as an exclusion reason | an early methods description | Saturation is measured as a rate and used as a pass/fail QC check; it is not why any probe was dropped | saturation reported as a QC rate |
| validation R² described as "holdout" or test performance | stage label "Holdout R2 0.724" | The stage runs `--val-only` and never loads the reserved split | "Validation R2"; the reserved split stays sealed |
| "directional GT reading" | an early interpretation of the flanking signal | The library is asymmetric (15/3/12), which confounds position with local composition; asymmetry does not establish directional recognition | "positional G+T composition" |
| "reinforcement learning" for the optimizer | naming throughout the early code | It is steepest-ascent hill climbing: enumerate neighbours, take the argmax, move only on strict improvement. No reward signal, value function or policy | "greedy local search"; the `rl_` names are kept for archival compatibility and documented as such |
| 4.9 marginal-range ratio presented as a biological effect size | an early synthesis analysis | It is a ratio of marginal ranges, and was printed inverted ("0.2:1") | 4.84, described as a marginal-range ratio |

## 2. The cluster-aware model (thesis Table 2)

Resolved by the authorized verification of 2026-12-27. Full analysis:
`docs/CLUSTER_LABEL_VERIFICATION.md`.

| Quantity | Value |
|---|---|
| thesis Table 2 claim | 0.703 |
| historical collapsed result | **0.045** |
| stale-label verification | **0.1279** |
| corrected validation assignment | **0.7166** |
| archived globally fitted `XGBoost_Optuna` | 0.7054 |

The corrected result **supports but does not exactly reproduce** the thesis value: 0.7166 is
+0.0136 from 0.703, with no hyperparameter tuned to reach it.

**The historical 0.045 was not reproduced exactly.** Reproducing the stale-label path gives
0.1279. The stale labels account for most of the collapse but not all of it; the remaining
gap belongs to some further difference in that historical run which the verification did not
identify. Recorded rather than smoothed over, and pinned by a test.

Cause: `validation_cluster_assignments.csv` came from a different clustering fit (ARI 0.748
against the correct assignment, with splits and a merge rather than a bijection, so **not**
the same partition renamed). Cluster-specific models are keyed by cluster ID, so models met
clusters they were never trained on.

An earlier diagnosis in this repository claimed a *pure label permutation*, inferred by
matching clusters on mean binding score. That claim was **withdrawn**: score-based matching
cannot distinguish a renamed partition from a similar but different one, and it reasons from
the quantity the models predict. The feature-space check (centroid distances and membership
overlap, neither using a binding score) replaced it.

Fixed 2026-12-27: the active assignment was regenerated from the archived fitted objects and
verified at ARI = 1.0; cache validation moved from modification time to content and
provenance; labels are joined by sequence identifier. The superseded file is preserved under
`cluster_analysis/historical_superseded/` with its checksum and provenance.

## 3. Counts corrected

| Item | Before | After |
|---|---|---|
| designed library spots | 175,824 described as the library | 175,104 library (29,184 x 6) + 720 ERCC spike-in controls; both figures correct, different populations |
| baseline validation R² | 0.7240 and 0.7247 treated as one value | separate fits: 0.7240 on 270 features, 0.7247 on 330 |
| augmented feature block | "45 geometric descriptors" | 42 stacking descriptors + a binary central GC-step indicator; the gain is not attributable to geometry alone |
| PBM enzyme concentration | briefly shown as 750 nM in a workflow diagram | 5 µM (the source records are named `..._5uMprotein_...`); 750 nM is the gel concentration |

## 4. Defects found in this codebase and fixed

| Defect | Consequence | Fix |
|---|---|---|
| mixed score vector in `_rl_template_validation` | ρ = 0.573 | the two quantities carried side by side, never blended |
| ranking regression introduced while fixing the above | centre-level ranking silently became a per-sequence ranking | `rl_median` carried as its own column; both orders documented |
| mtime-only cache validation | a wrong assignment file could be reused | content and provenance validation |
| positional reads of assignment files | labels could be silently misaligned | joins on sequence identifier, failing loudly |
| k-mer base order `ACGT` instead of `ATGC` (in a reconstruction, not in the pipeline) | reproduced archived labels at ARI 0.69, reading as a near-miss | order pinned by a test |
| `annotate_figures.py` clobbering regenerated figures | a stale figure silently won | `figures_REGENERATED_BASE/` takes precedence |
