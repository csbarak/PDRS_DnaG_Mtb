---
name: junior_guide_flows
description: Junior-friendly explanation of every pipeline flow — what it does, why, methodology, and results for M. tuberculosis DnaG primase
type: project
---

# Pipeline Flows — A Junior's Guide

This guide explains every flow in our DNA primase binding prediction pipeline. Each flow is a step in understanding how primase proteins recognize DNA sequences and predicting binding strength.

**Context:** We have ~15,000 DNA sequences (30 nucleotides each) with experimentally measured binding scores (0–1) from Protein Binding Microarray (PBM) experiments. Our goal is to predict how strongly DnaG primase binds to any given sequence.

---

## Flow 1: `eda` — Exploratory Data Analysis

**What it does:** Takes the raw binding data and generates summary statistics, distributions, and k-mer frequency plots.

**Why:** Before building any model, you need to understand your data. What does the score distribution look like? Are there obvious patterns? Which short DNA motifs (k-mers) appear most in high-binding vs low-binding sequences?

**How it works:**
- Plots score distributions (histogram, box plot)
- Counts k-mer frequencies (2-mers, 3-mers, 4-mers) across all sequences
- Identifies which k-mers correlate with high/low binding
- Analyzes position-specific effects (does nucleotide at position 15 matter more than position 1?)

**Result (M. tuberculosis DnaG):** Showed that GT/TG-rich motifs are enriched in high-binding sequences. Score distribution is roughly normal, centered around 0.5.

---

## Flow 2: `stats` — Statistical Tests

**What it does:** Runs rigorous statistical tests on the motifs identified in EDA to confirm they're not just noise.

**Why:** EDA shows correlations, but correlations can be random. Statistical tests tell you "this pattern is real with 95% confidence" vs "this could be chance."

**How it works:**
- Mann-Whitney U test: Are scores significantly different for sequences WITH vs WITHOUT a motif?
- Cliff's delta: How big is the effect? (A p-value says "real", effect size says "how much")
- Multiple testing correction: When you test 100 motifs, some will look significant by chance. Bonferroni correction adjusts for this.

**Result (M. tuberculosis DnaG):** GT, TG, TTG, GTT confirmed as statistically significant with large effect sizes. CAG identified as the preferred center trinucleotide.

---

## Flow 3: `pca_clustering` — PCA Visualization + K-means Clustering

**What it does:** Two things in one flow:
1. **PCA** — reduces the 336 k-mer features down to a few principal components for visualization
2. **Clustering** — groups sequences into clusters based on their k-mer composition

**Why:** With 336 features, you can't visualize the data. PCA finds the "main axes of variation" — directions that capture the most differences between sequences. Clustering groups similar sequences together, which we later use to build specialized per-cluster models.

**The PCA problem we solved:**
- **Before:** PCA needed 167 components to capture 90% of variance — meaning the 336 k-mer features were all similarly informative (no clear structure)
- **Fix:** We added Mutual Information (MI) filtering — rank k-mers by how well they predict binding score, keep only the top 80
- **After:** Only 19 components needed for 90% variance. PC1 alone captures 28% (was 12.5%). The PCA plot now clearly shows high vs low binders separating.

**The clustering improvement:**
- We test 4 encoding methods (OHE, Counts_MinMax, Fractions, MI_Filtered) across k=2 to k=14
- Each method gets its optimal k via voting (elbow, silhouette, Calinski-Harabasz, Davies-Bouldin)
- **MI_Filtered encoding** was added as a new method — it clusters in a space defined only by binding-predictive k-mers
- Result: MI_Filtered k=8 gives all positive per-cluster silhouettes (geometrically coherent clusters), while the old Counts_MinMax k=8 had clusters with silhouette as low as -0.86

**What MI (Mutual Information) means:** MI measures how much knowing one variable tells you about another. MI(k-mer, score) = 0 means the k-mer frequency tells you nothing about binding. MI = 0.19 (for GT) means GT frequency is highly informative about binding. We keep k-mers with MI > 0.023 (top 80 of 336).

**Result (M. tuberculosis DnaG):** Top MI k-mers are GT (0.188), TG (0.184), TTG (0.145) — all GT/TG-rich, consistent with known DnaG primase flanking preference. 8 clusters with clear high-binder (mean 0.83) and low-binder (mean 0.29) groups.

---

## Flow 4: `baseline` — Baseline Model Training

**What it does:** Trains a basic XGBoost model using only k-mer count features (no fancy engineering).

**Why:** You need a baseline to compare against. If your fancy features don't beat the baseline, they're not worth the complexity.

**How it works:**
- Features: k-mer counts (1-mer through 4-mer) = 336 features
- Model: XGBoost with default parameters
- Evaluation: Train/test split, R², RMSE

---

## Flow 5: `baseline_comp` — Baseline Comparison

**What it does:** Compares multiple model types (XGBoost, Ridge, etc.) on the same features.

**Why:** Maybe XGBoost isn't the best model for this data. Let's check.

**Result (M. tuberculosis DnaG):** XGBoost consistently wins. Ridge regression is a distant second.

---

## Flow 6: `baseline_comp_withCV` — Baseline Comparison with Cross-Validation

**What it does:** Same as `baseline_comp` but uses 5-fold cross-validation instead of a single train/test split.

**Why:** A single split can be lucky or unlucky. CV averages over 5 different splits, giving a more reliable estimate. This is the "gold standard" for model comparison.

**Result (M. tuberculosis DnaG):** XGBoost Combined (structural + statistical features) gives CV R²=0.606.

---

## Flow 7: `enhanced_best` — Enhanced Features on Best Model

**What it does:** Takes the best model from baseline_comp and adds engineered features (GC content, positional features, motif scores, etc.) on top of the k-mer counts.

**Why:** Raw k-mer counts might miss patterns. For example, "GC content in the center" is biologically meaningful but isn't a single k-mer.

**Result (M. tuberculosis DnaG):** Only improved from R²=0.606 to 0.609 (+0.003). This told us the bottleneck wasn't features — it was the model parameters.

---

## Flow 8: `bio_eda` — Biological EDA

**What it does:** Specifically analyzes biological patterns: center trinucleotides, flanking composition, positional nucleotide preferences.

**Why:** DnaG primase has a specific recognition site (the center 3 nucleotides). This flow focuses on that biology.

**Result (M. tuberculosis DnaG):** CAG identified as the preferred recognition site. Background flanking regions are GT/TG-rich.

---

## Flow 9: `quality_features_training` — Quality-Filtered Model

**What it does:** Trains a model only on high-quality data points (quality score >= 4 from PBM).

**Why:** PBM data has quality flags. Maybe removing noisy data points improves the model.

**Result (M. tuberculosis DnaG):** R²=0.550 — actually WORSE than using all data (0.606). Filtering removed too many sequences (15K → ~6K), losing information. Lesson: more data beats cleaner data here.

---

## Flow 10: `top_k_important_features_training` — Top-K Feature Model

**What it does:** Uses feature importance from a preliminary model to select only the top K most important features, then retrains.

**Why:** Feature selection can reduce overfitting and improve interpretability.

---

## Flow 11: `cluster_training` — Cluster-Aware Model Training

**What it does:** Instead of one global model, trains a separate XGBoost model for each cluster (from the `pca_clustering` flow). At prediction time, first assigns the sequence to its nearest cluster, then uses that cluster's specialized model.

**Why:** Different clusters may have different binding mechanisms. A model specialized for GT-rich sequences will outperform a global model on those sequences.

**How it works:**
1. Load cluster assignments from `pca_clustering`
2. Assign validation sequences to clusters using the same encoding
3. For each cluster: train XGBoost on that cluster's sequences only
4. Evaluate each cluster's model
5. Flag weak clusters for hyperparameter tuning
6. Re-tune weak clusters with randomized search
7. Combine all cluster predictions for overall R²

**Results (M. tuberculosis DnaG):**
- Counts_MinMax k=8: Cluster-aware R²=0.700 (but silhouettes negative)
- MI_Filtered k=8: Cluster-aware R²=0.696 (all silhouettes positive)
- Both beat the default global model (0.621), but the Optuna-tuned global model (0.725) beats both

---

## Flow 12: `optuna_tuning` — Bayesian Hyperparameter Optimization

**What it does:** Uses Optuna (a Bayesian optimization library) to find the best XGBoost hyperparameters.

**Why:** Default XGBoost parameters (100 trees, depth 5, learning rate 0.1) are rarely optimal. The model had been training with defaults since day one — this was the biggest untapped improvement.

**How it works:**
- Defines 9 hyperparameters to search: n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight, gamma, reg_alpha, reg_lambda
- Runs 100 trials, each testing a different combination
- Uses Bayesian optimization (not random search) — learns from previous trials to focus on promising regions
- Evaluates each trial with 5-fold CV
- Saves the best model

**Result (M. tuberculosis DnaG):** R² jumped from 0.606 to 0.710 (CV) / 0.621 to 0.725 (holdout). The biggest single improvement. Best params: 463 trees, depth 8, learning rate 0.067, min_child_weight 8, L1/L2 regularization.

**Why it worked so well:** The default model was underfitting (too few trees, too shallow) AND overfitting simultaneously (no regularization). Optuna found the sweet spot: more trees + deeper trees (more capacity) but with regularization (prevents overfitting).

---

## Flow 13: `k-mer_window` — Sliding Window K-mer Analysis

**What it does:** Slides a window across the 30-nucleotide sequence to find which POSITION is most important for binding.

**Why:** A k-mer might matter only at specific positions. "CAG at position 14-16" is more informative than "CAG somewhere in the sequence."

**Result (M. tuberculosis DnaG):** TGT and GTGT at central positions are the strongest positional features. Confirms the center region (positions 13-17) is where the recognition site sits.

---

## Flow 14: `residuals` — Residual Analysis

**What it does:** Trains a model, makes predictions, then analyzes WHERE the model is wrong (residuals = actual - predicted).

**Why:** If the model consistently underpredicts GC-rich centers and overpredicts AT-rich centers, that tells us the model is missing something about GC/AT composition.

**How it works:**
1. Train model, get predictions on validation set
2. Compute residuals per center trinucleotide
3. Identify systematic biases (e.g., always underpredicting GGC centers)
4. Run "rescue mutagenesis" — simulate what happens if you swap the center trinucleotide

**Result (M. tuberculosis DnaG):** GC-rich centers (GGC, GCG) are systematically underpredicted. AT-rich centers (AAT, TAA) are overpredicted. This suggests the model handles GT/TG-rich backgrounds well but struggles with extreme GC/AT compositions.

---

## Flow 15: `generate_seq` — RL Sequence Generation

**What it does:** Uses Reinforcement Learning to generate new DNA sequences that should have high binding scores.

**Why:** Instead of just predicting binding for existing sequences, we want to DESIGN new sequences with maximum binding. This is the ultimate goal — going from prediction to design.

**How it works:**
- For each center trinucleotide (e.g., CAG), an RL agent learns to build the optimal flanking sequence
- The agent places nucleotides one at a time, using the trained XGBoost model as a reward function
- 50 episodes per center (was 10, increased for better exploration)
- Top candidates are ranked by predicted binding score

**Result (M. tuberculosis DnaG):** RL-designed sequences achieve predicted scores of ~0.55, outperforming the EDA-based approach (which just uses the most common motifs). CAG and GAC centers consistently produce the highest-scoring sequences.

---

## Flow 16: `model_comparison` — Full Architecture Comparison

**What it does:** Trains and compares the three model architectures (Linear Regression, Explainable Boosting Machine / EBM, XGBoost) across three feature subsets (Composition only, Encoding only, Combined) using both default and Optuna-tuned hyperparameters.

**Why:** This is the headline comparison reported as Table 2 in the paper. It establishes that Optuna-tuned XGBoost on the Combined feature set (CV R² = 0.710, Holdout R² = 0.724) wins across every metric.

**How it works:**
- Loads pre-split train/val/test CSVs
- Trains each (model, feature-subset) combination with 5-fold CV
- Evaluates on the held-out validation set
- Writes `model_comparison.csv` and a comparison bar chart

**Output:** `results/{primase}/model_comparison/model_comparison.{csv,png,svg}`

---

## Flow 17: `shape_model` — Stacking-Augmented Model

**What it does:** Trains the stacking-augmented model that adds 45 position-aware dinucleotide stacking-geometry features (Roll, Twist, Slide, stacking energy) on top of the 330-feature baseline, yielding 372 features after correlation filtering.

**Why:** Tests whether local stacking geometry at each dinucleotide step provides information beyond k-mer composition. Result: holdout R² improves from 0.7247 → 0.7304 (+0.006), and GC-centre under-prediction bias drops by 20%. Slide_std (positional standard deviation of Slide) becomes the #2 consensus feature.

**Output:** `results/{primase}/shape_augmented/` (model PKL, feature importances, residual-bias comparison)

---

## Flow 18: `cluster_diagnostics` — Per-Cluster Residual Analysis

**What it does:** Investigates why per-cluster validation R² varies from 0.37 to 0.81 across the 8 K-means clusters. Computes per-cluster prediction residuals, within-cluster label spread, and the fraction of probes within 4% of the PBM saturation ceiling.

**Why:** Two earlier interventions (cluster-weighted XGBoost, cluster-ID one-hot feature) both failed to recover the weaker clusters. This flow's diagnostic showed why: the gap is a **PBM dynamic-range ceiling**, not a model failure. The model is unbiased per cluster (|μ_residual| < 0.01), but C3 has the largest within-cluster spread, C4 sits at the upper ceiling with residual std exceeding label spread, and C5 has 10% of probes near saturation.

**Output:** `results/{primase}/cluster_diagnostics/{per_cluster_stats.csv, cluster_y_vs_pred.png, cluster_residuals.png}`

---

## Flow 19: `generate_seq` (variants) — RL Candidate Generation

**What it does:** Several RL-based generation flows produce candidate 30-mer sequences predicted to maximise (or minimise) binding. The default `generate_seq` uses greedy RL on the stacking-augmented model. Variants explore Boltzmann RL, genetic algorithms, and knowledge-based construction.

**Why:** Going from binding prediction to sequence **design**. Lab-tested templates produced 113 kAU (Top-8) vs 34 kAU (Worst-4) long-product intensity, a 3.3× separation (Mann-Whitney U, p = 0.036).

**How it works:**
- Top 20 centre trinucleotides (by XGBoost-predicted binding) used as starting centres
- For each centre, 20 independent RL episodes optimise the flanking positions
- Centres ranked by median predicted score across the 20 episodes
- Top 8 maximisers and 4 minimisers retained for synthesis
- All RL stochasticity is now seeded (`--seed 42`), so candidates are reproducible

**Output:** `results/{primase}/sequence_generation/` (CSV of candidates, prediction plots, per-method comparison)

---

## Flow 20: `experimental_validation` — Genomic 59-Oligo Activity Analysis

**What it does:** Analyses the 59-oligonucleotide genomic activity panel: cross-references each template's PBM binding score with its measured in-vitro primer-synthesis activity (AU from $^{32}$P autoradiography), per-motif PBM/AU distributions, and density-by-quartile statistics.

**Why:** Tests whether predicted high-binding motifs (GC-step trinucleotides) are enriched in experimentally high-binding genomic templates. Result: GC-step count predicts activity (p = 0.001), and candidate density rises monotonically across binding quartiles (Q1 = 4.13 → Q4 = 5.60, Mann-Whitney p = 0.083).

**Output:** `results/{primase}/experimental_validation/` (per-oligo CSV, density-by-quartile plot, per-motif distributions)

---

## Flow 21: `candidate_comparison` — RL Top-8 vs Worst-4 Quantification

**What it does:** Directly compares the 12 RL-designed templates assayed in vitro: 8 maximisers vs 4 minimisers, with long-product densitometry over the $y \in [200, 700]$ px band window (separates processive extension from initiation).

**Why:** Most rigorous validation of the RL approach. Result: Top-8 mean = 113 kAU vs Worst-4 mean = 34 kAU (3.3× ratio, MWU p = 0.036); Spearman ρ = +0.58 (p = 0.049, n = 12).

**Output:** `results/{primase}/candidate_comparison/` (per-template AU table, bracket plot, predicted-vs-measured scatter)

---

## Auxiliary Flows (Not Headline Paper Flows)

| Flow | One-line purpose |
|---|---|
| `feature_ranking` | Standalone MI + SHAP consensus ranking (also runs inside other flows) |
| `feature_reduction` | Top-k feature subset comparison (justifies keeping all 330 features) |
| `center_validation` | Rescue-mutagenesis test for each candidate centre trinucleotide |
| `cluster_weighted` | Tried: sample-weight extreme clusters 2× (ΔR² = +0.0006, negligible) |
| `cluster_id_feature` | Tried: inject cluster identity as one-hot or ordinal feature (ΔR² < 0) |
| `improved_cluster` | Cluster-aware training with smaller feature subsets (50/70/100) |
| `cluster_viz` | UMAP + PCA cluster-overlay visualisations |
| `synthesis` | Synthesizes EDA + clustering + feature importance into the two-signal model |
| `swaps` | Centre-swap analysis (controls for centre vs flanking contributions) |

For the full list, see `FLOW_GUIDE.md` at the repo root.

---

## Summary Table — *M. tuberculosis* DnaG Optimization Journey

| What we did | Before | After | Improvement |
|------------|--------|-------|-------------|
| MI filtering for PCA | 167 components for 90% | 19 components | 9x reduction |
| MI_Filtered clustering | Silhouettes as low as -0.86 | All positive (0.09-0.32) | Geometrically valid clusters |
| Optuna tuning | R²=0.621 | R²=0.725 | +17% |
| Cluster-aware (MI_Filtered) | R²=0.621 (global) | R²=0.696 | +12% |
| RL episodes | 10 per center | 20 per center | More exploration, reproducible (seeded) |
| Stacking-augmented features | 330 features (R²=0.7247) | 372 features (R²=0.7304) | +0.006 R², GC-bias -20% |
| Random seeds across pipeline | 27 unseeded ops | All seeded (--seed 42) | Byte-identical reruns |

**Key lesson:** The biggest gain came from Optuna tuning (+17%), not from feature engineering (+0.5%) or clustering (+12%). Always tune your model before adding complexity.
