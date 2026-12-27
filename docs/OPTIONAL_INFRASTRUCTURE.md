# Optional infrastructure and exploratory analyses

Everything described here is **preserved, documented and runnable, and reproduces no
reported scientific result.** None of it runs in a default pipeline run, and none of it
is needed to reproduce the thesis, either manuscript, or the supplementary information.

It is kept separate for two reasons: a reviewer should be able to reproduce the paper
without a genome FASTA or a database, and the exploratory work is worth continuing.

| Stage | Why it is separated | Needs |
|---|---|---|
| `kmer_genome_distribution` | Whole-genome scanning is exploratory; reported in no manuscript | nothing extra |
| `genome_recognition_frequency` | Same | a candidates CSV from `generate_seq` |
| `db_export` | MongoDB was built after the validation experiment | `pymongo`, a reachable database |

A regression test enforces the separation:
[`tests/test_default_workflow_scope.py`](../tests/test_default_workflow_scope.py). If one
of these stages is ever added back into the default workflow, that test fails.

## What is *not* in this document

Two things are easy to confuse with whole-genome scanning, and both are **published
results that stay in the default workflow**:

- **The retrospective panel of 59 genomic oligonucleotides.** These are 36-mers taken
  from the *M. tuberculosis* genome and tested on the bench. That is an experimental
  validation of predicted binding, not a scan of the genome. It runs in the default
  workflow and must stay there.
- **T7 primase.** T7 is the published positive control for the pipeline, not an
  exploratory comparison. It stays.

What is separated here is only the *computational scanning of whole genomes* and the
unpublished comparative analyses of additional primases.

## Running the genome analyses

The reference genomes are in the repository and already wired by relative path, so these
stages run without any further setup:

| File | Accession | Size |
|---|---|---|
| [`data/genomes/MT_H37Rv.fna`](../data/genomes/MT_H37Rv.fna) | NC_000962.3, *M. tuberculosis* H37Rv | 4.5 MB |
| [`data/genomes/T7.fna`](../data/genomes/T7.fna) | NC_001604.1, phage T7 | 40 KB |

Both are public reference sequences, not unpublished laboratory data. The paths live in
`config/DNASequenceAnalysisConfiguration.yaml` and `config/T7_700_new_config.yaml` as
relative paths; no absolute path is committed. To scan a different genome, point those
keys at your own file rather than editing code.

```bash
python run_pipeline.py --primase MT --stages kmer_genome_distribution
python run_pipeline.py --primase MT --stages genome_recognition_frequency
python run_pipeline.py --primase MT --include-optional        # all optional stages
```

`genome_recognition_frequency` also needs a candidates CSV, which `generate_seq` produces,
so run that stage first or point the key at an existing run's output.

Implementation: [`src/core/workflows/genome_frequency_workflows.py`](../src/core/workflows/genome_frequency_workflows.py).

**What the exploratory scan found.** A full-genome 30-mer sweep was uniformly moderate
with no periodicity: no enrichment structure worth reporting. The k-mer distribution work
produced one observation of interest for future research, that the ideal spacing at k = 8
falls near the Okazaki fragment band. Neither is a claim in any manuscript, and neither has
been subjected to the statistical controls the reported results carry. Treat both as a
starting point, not a finding.

## Running the MongoDB export

MongoDB was developed after the biological validation experiment, as infrastructure for
future work. It produced none of the reported results, and reproducing the manuscript
requires no database, credentials, or live connection.

`pymongo` is deliberately **not** installed by `requirements.txt`; it is listed there,
commented out, under "Optional". `src/pipeline/db_export.py` imports it lazily inside the
function that uses it, so the rest of the pipeline imports and runs without it.

```bash
pip install pymongo==4.10.1 tqdm==4.67.1
export PRIMASE_MONGO_URI='mongodb://user:password@host:27017'   # never commit a URI

python run_pipeline.py --primase MT --stages db_export
python scripts/import_data_to_db.py --help
```

The profile's `source.mongo` block names the database, collection and query; the URI is
read from the environment variable it names, never stored in the repository.

Implementations: [`src/pipeline/db_export.py`](../src/pipeline/db_export.py),
[`scripts/import_data_to_db.py`](../scripts/import_data_to_db.py).
