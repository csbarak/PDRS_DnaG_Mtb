# Exploratory and superseded code

Nothing in this directory is needed to reproduce the thesis, either manuscript, or the
supplementary information. It is kept because it is useful for future research, and
because deleting work is not the same as finishing it.

Nothing here is imported by the pipeline. Moving a file here changed no scientific
result; the moves are recorded as renames, so `git log --follow` still shows each
file's full history.

## `legacy/` — superseded implementations

Earlier versions of code that still runs today under another name. They are kept so
that archived outputs and older commands remain interpretable.

| File | Superseded by | Note |
|---|---|---|
| `SequenceAnalayzerClass.py` | [`src/analysis/sequence_analyzer.py`](../src/analysis/sequence_analyzer.py) | Same class name, 282 lines vs 561. The live module is the one `src/core/generate_sequences.py` imports. |
| `trainModelClass.py` | [`src/modeling/`](../src/modeling/) | `ModelDataPreparer` is referenced only from inside itself. |
| `IntensityConsistencyClass.py` | QC in [`src/preprocessing/Pbm_preprocessing_pipeline.py`](../src/preprocessing/Pbm_preprocessing_pipeline.py) | Rank-correlation checks across PMT gains, written before the QC stage covered them. |
| `build_primase_summary_v2.py` | [`src/pipeline/`](../src/pipeline/) stage reports | A table-scraping summariser from before the pipeline wrote its own reports. |
| `generate_VS_actual.py` | [`scripts/make_validation_figure.py`](../scripts/make_validation_figure.py) | `MotifValidator`, 1,971 lines, unreferenced. Predicted-vs-actual exploration that predates the validation figure script. |

## `alignment/` — cross-gain distribution alignment

An exploratory attempt to map the 600 nm and 700 nm scans onto the 500 nm scale by
quantile-to-quantile alignment, and to compare the result against T7 at 700.

**This was not used for any reported result, and the reported analyses deliberately do
not pool scan gains.** The published work treats the three PMT gains as separate
measurement conditions, not as replicates. Anyone picking this up again should start
from that constraint.

- `fine_tuning.py` — the alignment itself.
- `mapped_vs_raw.py` — a quick raw-vs-mapped comparison (was `src/mapeed_vs_row.py`).

## `mongodb/` — database scratch

`playground-1.mongodb.js` is an aggregation scratch file from the MongoDB work. The
database is post-research infrastructure and reproduces no reported result; see
[`docs/OPTIONAL_INFRASTRUCTURE.md`](../docs/OPTIONAL_INFRASTRUCTURE.md).

## Removed rather than moved

Two files were deleted because keeping a copy would add nothing. Both remain in Git
history and in the verified pre-cleanup bundle:

- `src/core/preprocessing_fromAgilent.py` — byte-identical duplicate (same SHA-256) of
  [`src/preprocessing/preprocessing_fromAgilent.py`](../src/preprocessing/preprocessing_fromAgilent.py),
  which is retained.
- `src/analysis/MiddleKmerAnalyzer.py` — a 0-byte file. The live implementation is
  [`src/analysis/MidSequenceKmerAnalysis.py`](../src/analysis/MidSequenceKmerAnalysis.py).
