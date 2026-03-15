# Statistical Tests Integration - Summary

## Overview
Integrated comprehensive statistical testing framework into the workflow, prioritizing data analysis over model prediction.

## Changes Made

### 1. Created `run_statistical_tests_flow()` Method
**Location**: `src/core/PrimaseDataWorkflow.py` (after `run_eda_flow()`)

**Purpose**: Orchestrate all statistical hypothesis testing on nucleotide content and motif enrichment.

**Workflow**:
1. **Single Nucleotide Content Test**
   - Tests A%, C%, G%, T% enrichment in high vs low scoring sequences
   - Uses Mann-Whitney U test and Cliff's delta effect size
   - Output: `results/statistical_tests/nucleotide_enrichment_test.csv`
   - Visualization: `results/statistical_tests/nucleotide_enrichment_boxplots.png`

2. **Dinucleotide Content Test**
   - Tests combined nucleotide content: GT, AG, GC, CT
   - GT = G% + T%, AG = A% + G%, GC = G% + C%, CT = C% + T%
   - Compares sequences with above-average vs below-average content
   - Output: `results/statistical_tests/dinucleotide_enrichment_test.csv`
   - Visualization: `results/statistical_tests/dinucleotide_enrichment_boxplots.png`

3. **Motif Presence Test**
   - Loads top N motifs from EDA results (`results/eda/mid_kmers/middle_kmers_statistics.csv`)
   - Tests if motif presence (substring match) affects scores
   - For each motif: compares sequences with motif vs without
   - Output: `results/statistical_tests/motif_presence_enrichment_test.csv`
   - Visualization: `results/statistical_tests/motif_presence_enrichment_boxplots.png`

### 2. Reordered `run_all_flows()` - Analysis-First Approach
**New Execution Order**:
1. **EDA Flow** - Exploratory data analysis and visualization
2. **Statistical Tests Flow** ← NEW - Hypothesis testing
3. **Feature Extraction Flow** - Generate ML features
4. **Feature Analysis Flow** - Analyze feature importance
5. **Baseline Flow** - Simple baseline models
6. **Feature Selection Flow** - Select best features
7. **Comparative Model Evaluation** - Compare different models
8. **Nucleotide Swap Analysis** - Test nucleotide swapping effects
9. **Testing Flow** - Final testing on new data

**Rationale**: Prioritizes understanding biological patterns (EDA + Stats) before building predictive models.

### 3. Updated Configuration File
**Location**: `config/DNASequenceAnalysisConfiguration.yaml`

**Added Sections**:

```yaml
# EDA settings
eda:
  mid_kmer_size: 3  # Size of k-mers to analyze in middle of sequence
  top_n_kmers: 20  # Number of top k-mers to report
  add_mid_kmer_features: False  # Whether to add k-mer features to data

# Statistical tests settings
statistical_tests:
  top_n_motifs: 10  # Number of top motifs to test from EDA results
  motif_sort_by: "mean"  # Sort motifs by: "mean", "count", or "std"
  alpha: 0.05  # Significance level for statistical tests
  effect_size_threshold: 0.2  # Minimum Cliff's delta for meaningful effect
```

## Usage

### Run All Flows (Analysis-First)
```bash
python mainClass.py --flow all --data data/mtb_train_new.csv
```

### Run Only Statistical Tests
```bash
python mainClass.py --flow statistical_tests --data data/mtb_train_new.csv
```
*(Note: May need to add this option to mainClass.py command-line interface)*

### Run EDA Then Statistical Tests
```bash
python mainClass.py --flow eda --data data/mtb_train_new.csv
python mainClass.py --flow statistical_tests --data data/mtb_train_new.csv
```

## Expected Outputs

### Statistical Tests Results Directory
```
results/statistical_tests/
├── nucleotide_enrichment_test.csv
├── nucleotide_enrichment_boxplots.png
├── dinucleotide_enrichment_test.csv
├── dinucleotide_enrichment_boxplots.png
├── motif_presence_enrichment_test.csv
└── motif_presence_enrichment_boxplots.png
```

### CSV Output Format Examples

**nucleotide_enrichment_test.csv**:
```
nucleotide,mean_fraction,N_above,N_below,mean_above,mean_below,...,p_value,Cliffs_delta,direction,significance
G,0.25,1234,2345,0.456,0.234,...,0.001,0.45,HIGHER,***
T,0.25,1456,2123,0.445,0.245,...,0.002,0.42,HIGHER,**
```

**dinucleotide_enrichment_test.csv**:
```
dinuc,mean_fraction,N_above,N_below,mean_above,mean_below,...,p_value,Cliffs_delta,direction,significance
GT,0.50,1789,1790,0.478,0.223,...,0.0001,0.58,HIGHER,***
AG,0.50,1823,1756,0.445,0.256,...,0.001,0.48,HIGHER,***
GC,0.50,1901,1678,0.412,0.289,...,0.005,0.35,HIGHER,**
CT,0.50,1756,1823,0.389,0.312,...,0.02,0.25,HIGHER,*
```

**motif_presence_enrichment_test.csv**:
```
motif,N_present,N_absent,percent_present,mean_present,mean_absent,...,p_value,Cliffs_delta,direction,significance
GCA,1234,2345,34.5,0.489,0.234,...,0.0001,0.62,HIGHER,***
GCT,1189,2390,33.2,0.478,0.245,...,0.0002,0.58,HIGHER,***
GCC,1045,2534,29.2,0.456,0.256,...,0.001,0.51,HIGHER,***
```

### Significance Levels
- `***` : p < 0.001 (highly significant)
- `**`  : p < 0.01 (significant)
- `*`   : p < 0.05 (marginally significant)
- `NS`  : p ≥ 0.05 (not significant)

### Effect Size Interpretation (Cliff's Delta)
- |δ| < 0.15: negligible
- 0.15 ≤ |δ| < 0.33: small
- 0.33 ≤ |δ| < 0.47: medium
- |δ| ≥ 0.47: large

## Implementation Details

### StatisticalTester Methods Used
1. `test_nucleotide_content_enrichment(df, sequence_column, score_column, save_path)`
2. `test_dinucleotide_content_enrichment(df, sequence_column, score_column, save_path)`
3. `load_top_motifs_from_eda(eda_results_path, top_n, sort_by)`
4. `test_motif_presence_enrichment(df, motifs, sequence_column, score_column, save_path)`

### Data Requirements
- Must have completed EDA flow first (for motif loading)
- Requires `middle_kmers_statistics.csv` in `results/eda/mid_kmers/`
- Data must have sequence and score columns

### Configuration Parameters
- `top_n_motifs`: Number of top motifs to test (default: 10)
- `motif_sort_by`: Which column to sort by - "mean" (default), "count", or "std"
- `sequence_column`: Column name for sequences (default: "Sequence")
- `score_column`: Column name for scores (default: "Score")

## Research Questions Answered

### 1. Single Nucleotide Enrichment
**Question**: Are sequences with higher G/T content associated with higher scores?
**Method**: Compare scores for sequences with above-average G% or T% vs below-average
**Example Finding**: "Sequences with above-average G content (>25%) have 45% higher scores (p<0.001, δ=0.45)"

### 2. Dinucleotide Enrichment
**Question**: Are combined nucleotide contents (GT, AG, GC, CT) predictive of scores?
**Method**: Calculate combined percentages (e.g., GT = G% + T%), split by mean, test score differences
**Example Finding**: "Sequences with above-average GT content (>50%) have 58% higher scores (p<0.0001, δ=0.58)"

### 3. Motif Presence
**Question**: Do strong motifs discovered in MTB data appear in guide sequences and affect scores?
**Method**: Load top motifs by mean score, check if motif appears anywhere in sequence, test score differences
**Example Finding**: "Sequences containing 'GCA' motif (34.5% of sequences) have 62% higher scores (p<0.0001, δ=0.62)"

## Next Steps

### Immediate
- [ ] Test workflow on actual data (`python mainClass.py --flow all --data data/mtb_train_new.csv`)
- [ ] Verify all outputs are generated correctly
- [ ] Interpret biological significance of findings

### Optional Enhancements
- [ ] Add command-line option for running statistical tests flow independently
- [ ] Add ability to test custom motifs (not just from EDA)
- [ ] Add positional analysis (e.g., does motif position matter?)
- [ ] Add trinucleotide content tests
- [ ] Generate summary report combining all statistical test results

## Technical Notes
- Uses Mann-Whitney U test (non-parametric, suitable for non-normal distributions)
- Two-sided testing (detects both enrichment and depletion)
- Cliff's delta provides standardized effect size (independent of sample size)
- Substring matching for motifs (not regex patterns)
- All tests handle missing data gracefully
- Visualization uses consistent color scheme (red=below average, green=above average)
