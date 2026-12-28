# Final V1 evidence

The measured implementation is from revision
`8b03cc40c22c2a952c5752f2e4f277be55590f76` of the original research code.
Its exact executable snapshot and frozen inputs are in [reproduction](../../reproduction/README.md).
The measured result is not a measurement of the subsequently packaged API.

- [report.json.gz](report.json.gz): projected report with all numerical
  state payloads, reference states, timing rows, setup metadata, summaries,
  original acceptance status, and findings retained.
- [tables.csv](tables.csv): all 1088 engine-cell records, including rejected
  and cap-limited records with blank timing fields. This is the LF-normalized
  CSV; original host CRLF and Git LF hashes are both recorded.
- [provenance.json](provenance.json): original and projected hashes and
  declared field removals. The `publication_approved` flag records the
  export-time draft state; it is not a statement about the current repository.
- [package_acceptance.json](package_acceptance.json): independent installed
  package acceptance receipt, 254 tests and 75 archived states plus two
  expected cap outcomes, not a new performance measurement.
- [pytest.log](pytest.log): installed package test output.

The original report remains archived privately. The public projection
removes only the full original repository source map, stdout/stderr,
traceback fields, environment file paths and executable paths. Exact token
comparison against the original verified all retained numeric representations
and string values (5,905,374 value/structure comparisons, including integer
labels beyond 64 bits); no numeric fields were rewritten or reclassified.
The projection has its own hashes.

## Conditions and outcome

Intel Core i7-13700, Linux, Python 3.12.0, NumPy 2.3.5, Qiskit 2.6.3,
QDK 1.35.0, Aer 0.18.4. One-thread controls requested; all recorded detected
native pools before/after each cell report one thread. No independent
OS-level thread measurement. Five warmups and 25 measured calls per
engine-cell; separate prepared and fresh preparation-inclusive scopes.
Single-machine synthetic study, not a statistical sample of arbitrary
quantum circuits. QDK public-interface comparison only.

70 main cases, 112 cells, 27,200 measured rows, all 14 preflight cells
passed. 110 main cells accepted; original status complete_with_findings.
One mixed 256-qubit holdout circuit invalid in both scopes. The dictionary
and QDK paths fail the original relative-error rule at near-zero
cancellation residues despite absolute errors below 5e-16. Auto8 passes its
numerical checks, but no engine in those cells receives timing credit.
Do not loosen the original rule or treat the findings as a speed win.
11 accepted holdout circuits per scope. The README includes both losses
and gains, rather than selected maxima.

## Offline verification

From the repository root:

```bash
python reproduction/check_evidence.py --public-evidence evidence/final_v1
```

This checks snapshot and evidence hashes and regenerates the timing
tables from the stored samples. No simulator execution or timing.
For an optional full independent reproduction, see the root README.
The portable full benchmark replay has not been executed in the release
checkout; the installed library and offline evidence checks have passed
on the owner host. CI checks are correctness checks, not timing evidence.

## Documentation revision and snapshot identity

The evidence projection was exported and verified against snapshot manifest
SHA-256 `5e18b6dc7c4b1a2ae80d19e32349de7f559c22270964cabf0e132c405fbf0546`.
The corrected release reproduction/SOURCE_MANIFEST.json has SHA-256
`f2c7fbcaa03b0156b2630c09566753ddf79717d4fc15d4dd538425547d5cde1d`.
Only the snapshot README.md record changed (its Git blob and byte count).
All executable snapshot files, input archives and the projected report
remain byte-identical to the verified export. The report deliberately
retains its export-time snapshot identity; provenance.json records the
exact one-record delta, allowing the export manifest to be reconstructed.
The two manifest identities are not interchangeable.
