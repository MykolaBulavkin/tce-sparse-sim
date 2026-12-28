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
