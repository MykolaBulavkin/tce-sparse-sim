# Frozen benchmark reproduction

This directory contains a self-contained benchmark snapshot, separate
from the installed tce-sparse-sim runtime package. The measured simulator
and comparator kernels are preserved byte-for-byte. The portable driver
adapts source identity, command-line arguments and input loading; the
timing, numerical acceptance and worker logic are retained.

Original measured revision: `8b03cc40c22c2a952c5752f2e4f277be55590f76`.
The archived corpus contains 70 main cases and seven preflight fixtures.
It includes 12 holdout circuits whose design was fixed before measurement.
The original run completed all 112 main cells, with 110 accepted and two
rejected under the original numerical contract. The two rejected cells
remain excluded from timing comparisons. Auto8 uses threshold 8.

## Offline evidence verification

From the repository root, using Python's standard library:

```bash
python reproduction/check_evidence.py --public-evidence evidence/final_v1
```

This checks the snapshot and archived input identities, validates the
projected report hashes, and recomputes the original timing tables from
the retained samples. Both the original host CRLF and the archived LF
CSV hashes are checked. No simulator execution or timing is involved.

See [evidence/final_v1/README.md](../evidence/final_v1/README.md) for the
measurement conditions, accepted and rejected results, provenance and
the scope of the evidence projection.

## Optional full benchmark reproduction

From the repository root, on Linux with Python 3.12 and uv installed:

```bash
uv run --no-project --python 3.12 --with-requirements reproduction/requirements.txt \
  python reproduction/benchmarks/reproduce.py --output results/reproduced
```

Use a new output directory. The command uses the archived input corpus
instead of regenerating it, records the portable snapshot identity and
preserves the original protocol. The original driver is included in
provenance/ for comparison. The benchmark uses its own snapshot of the
measured implementations, not the installed package API.

The portable full benchmark rerun has not been executed end to end in
this packaging. CLI imports, measured-kernel correctness fixtures,
installed-package acceptance and offline evidence verification have
passed. A different environment can produce different timings, numerical
support and acceptance outcomes. A complete-with-findings receipt has
a nonzero exit code by design; inspect the receipt and recorded findings.
The original run's timings are not measurements of the packaged API.

## Snapshot integrity

SOURCE_MANIFEST.json records the exact Git blob and size of each
snapshot file. Its SHA-256 identifies the portable snapshot; it is
not an authenticity signature. The report retains the snapshot identity
at the time of evidence export. The release corrected this documentation
without changing the executable snapshot or numerical evidence.
The export-time and release manifest identities and the documentation
delta are recorded in evidence/final_v1/provenance.json.
