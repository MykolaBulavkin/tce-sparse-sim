# Changelog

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
