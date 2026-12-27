# Proposed manuscript corrections

Wording corrections proposed against the manuscripts and supplementary information, each
verified against the implementation. **No manuscript file has been edited from this
repository.** This is a record for the authors to act on, so that a correction can be
traced back to the evidence that motivated it.

Status values: `proposed` (verified here, not yet applied by the authors),
`applied` (the authors have made the change), `rejected` (the authors considered it and
kept the original).

---

## 1. Supplementary Information, Section F.4 — scope of the nucleotide frequency analysis

**Status:** proposed
**Raised:** 27 December 2026, during the independent review
**Document:** corrected long supplementary information, Section F.4
**Type:** wording only. No number, figure, table or claim changes.

**Current text**

> Nucleotide frequencies were computed genome-wide and correlated with binding scores.

**Proposed text**

> Nucleotide frequencies were computed across the PBM probe sequences and correlated with
> binding scores.

**Why**

The sentence describes a genome-wide computation. The implementation computes nothing of
the kind, and the surrounding methods describe PBM probe sequences.

**Evidence, from the code rather than from the draft**

- [`calculate_nucleotide_composition`](../../src/analysis/EDAClass.py#L36) computes per-base
  fractions over `self.data[self.sequence_column]` — the probe sequences of the loaded PBM
  dataset. There is no genome input, and its docstring says "for every sequence".
- [`analyze_nucleotide_score_relationship`](../../src/analysis/EDAClass.py#L124) is what
  correlates those fractions with binding score. It takes the same composition table and
  the same dataset.
- No module under `src/analysis/` or `src/preprocessing/` reads a FASTA file, a genome
  path, or `genome_fasta` at all. A repository-wide search for `genome_fasta`, `SeqIO`,
  `.fna` and `.fasta` across those directories returns nothing.
- The only code that reads a genome is
  [`genome_frequency_workflows.py`](../../src/core/workflows/genome_frequency_workflows.py),
  which is exploratory, supports no reported claim, and is excluded from the default
  workflow. Its outputs are not the ones Section F.4 describes.

So the reported analysis is over probe sequences, and the current wording overstates its
scope. The correction narrows the sentence to what was done; it does not change any
reported value.

**Related, and deliberately left alone:** the retrospective panel of 59 genomic
oligonucleotides is a bench experiment on genome-derived 36-mers. It is correctly
described elsewhere in the supplement and must not be rewritten to match this correction;
genome-derived oligonucleotides and a whole-genome scan are different things.
