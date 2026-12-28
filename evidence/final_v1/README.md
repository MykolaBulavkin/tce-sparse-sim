# Benchmark evidence

This folder holds the data behind the "Results" section of the main README:
one benchmark, run once, on one machine. Nothing here is needed to use the
package.

## In short

- 70 circuits were timed in up to two ways each ("prepared": compile once and
  time the run; "one-shot": time compilation plus run), 112 combinations in all.
- Each engine was called 30 times per combination: 5 warm-up calls and 25
  measured ones. That gives 27,200 measured calls.
- Every result of every call was compared with an independently computed
  reference state.
- 110 of the 112 combinations passed all checks. Two did not; see below.
- The code that was timed is the research version of the simulator, revision
  `8b03cc40c22c2a952c5752f2e4f277be55590f76` of the original repository. The package in
  `src/` is a repackaging of that code and was not timed again.

## The two rejected combinations

Both belong to one 256-qubit circuit. In it, two branches cancel exactly, and
floating-point arithmetic leaves amplitudes of about 1e-18 where the true
value is zero. The comparison rule fixed before the run checks the relative
error of every nonzero reference amplitude, and a relative error is
meaningless at 1e-18. Under that rule the plain dictionary simulator and QDK
fail on this circuit, although every engine agrees with the reference to
5e-16 in absolute terms. The rule was not changed afterwards, so this circuit
has no accepted timing for any engine, and the holdout results cover 11
circuits per timing mode instead of 12.

## Conditions

Intel Core i7-13700, Linux, Python 3.12.0, NumPy 2.3.5, Qiskit 2.6.3,
QDK 1.35.0, Qiskit Aer 0.18.4. Numerical libraries were limited to one thread,
and the recorded thread pools show one thread before and after every
combination; thread use was not measured at the operating-system level.
QDK was driven through its public Python interface only. The circuits are
synthetic; this is not a sample of quantum circuits in general.

## Files

- [report.json.gz](report.json.gz): every measured call, the states returned,
  the reference states, the checks and their outcomes.
- [tables.csv](tables.csv): one line per engine and combination (1088 lines),
  including the rejected and support-limited ones, which have no timing.
- [provenance.json](provenance.json): checksums, and the list of fields removed
  from the original report before publication.
- [package_acceptance.json](package_acceptance.json) and [pytest.log](pytest.log):
  the test run of the installed package (254 tests, no timing).

## Checking it yourself

From the repository root, with nothing but Python's standard library:

```bash
python reproduction/check_evidence.py --public-evidence evidence/final_v1
```

This verifies the checksums and recomputes the tables from the stored
samples. It runs no simulation. A full rerun of the benchmark is described in
the main README; nobody has run it end to end from this repository yet.

## Details for auditors

What was removed. The published report is a copy of the original with these
fields taken out: the file list of the private research repository, captured
standard output and error, tracebacks, and file and executable paths. All
numbers, states and outcomes are unchanged; the copy was compared with the
original value by value (5,905,374 comparisons, including basis labels wider
than 64 bits). Because fields were removed, the copy has its own checksums;
`provenance.json` lists both sets. The original stays in the private archive.

The `publication_approved` flag in `provenance.json` records the state at the
time the copy was made, not the state of this repository.

Two checksums for `tables.csv`. The benchmark wrote the file with Windows-style
line ends; Git stores it with Unix line ends. `provenance.json` records the
checksum of each form, and the checker verifies both.

Two identities for the benchmark snapshot. The report was produced when the
manifest `reproduction/SOURCE_MANIFEST.json` had SHA-256
`5e18b6dc7c4b1a2ae80d19e32349de7f559c22270964cabf0e132c405fbf0546`. Afterwards one documentation file in
`reproduction/` was corrected, which changed that file's entry and gave the
manifest the SHA-256 `f2c7fbcaa03b0156b2630c09566753ddf79717d4fc15d4dd538425547d5cde1d`. No executable
file, input or result changed. The report keeps the earlier value on purpose;
`provenance.json` records the one-entry difference so that the earlier manifest
can be reconstructed.
