# Changelog

## Unreleased

- Example and test: a 100-bit ripple-carry adder on 202 qubits checked against
  integer addition (`examples/adder_check.py`).
- README: CI badge, the adder example, a short map of the repository.
- Example and test: Qiskit's library ripple-carry adders checked at 200-240
  qubits (`examples/qiskit_adders_check.py`); it reproduces the known defect of
  the fixed-width VBE adder in Qiskit 2.6.3.
- `evidence/final_v1/README.md` rewritten in plainer language; no data changed.
- README: documented that circuits compiled to one- and two-qubit gates fail at
  large width because of rounding residue, and that circuits with a layout are
  rejected. No code changed.
- Example and test: a 64 x 64 phase block on 129 qubits built as a direct and as
  a cyclic CX/phase circuit and checked to agree on sampled inputs
  (`examples/cyclic_phase_block.py`), with a link to the note that describes
  the cyclic schedule (doi:10.5281/zenodo.25721325). No package code changed.
- Example and test: MQT Bench 2.4.0's algorithm-level arithmetic benchmarks
  checked against integer arithmetic on sampled inputs
  (`examples/mqt_bench_arithmetic_check.py`): with this package to 254-256
  qubits for the CDKM, VBE, full and modular adders and to 21-29 qubits for the
  half adder, the Fourier-based circuits and the HRS multiplier; the half adder
  from there to 255 qubits by a classical simulation of basis labels only.
  Qiskit's dense simulator cross-checks every input of the smallest sizes. No
  discrepancy among the 88 circuits checked; the HRS multiplier at 41 qubits
  could not be checked. No package code changed.

## 0.1.0 — initial release candidate

- Sparse unitary circuit simulation up to 256 qubits, with scalar and
  multiword NumPy array paths, fixed default dispatch threshold 8 and a
  workspace admission guard.
- Prepared program reuse, basis-index and sparse mapping initial states,
  explicit support-limit errors.
- Frozen reproduction snapshot and full numerical evidence projection.
- Documented negative cases: one-shot preparation cost, dense states,
  width-dependent crossover, and cancellation residues.
- Owner installed-package acceptance: 254 tests, 75 complete archived
  states and two expected cap outcomes. No timing of the packaged API.
