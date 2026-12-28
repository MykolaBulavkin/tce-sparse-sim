# tce-sparse-sim

[![Correctness and reproducibility](https://github.com/MykolaBulavkin/tce-sparse-sim/actions/workflows/checks.yml/badge.svg)](https://github.com/MykolaBulavkin/tce-sparse-sim/actions/workflows/checks.yml)

Exact sparse simulation of quantum circuits that are dominated by permutation
and phase gates, on up to 256 qubits. Pure Python with NumPy; circuits are
given as Qiskit `QuantumCircuit` objects.

> Status: experimental research software, provided as is. No support or stability promise.

## What it is

The simulator keeps only the nonzero amplitudes of the state. Runs of CX,
SWAP, X and phase gates (RZ, RZZ, P, Z, S, T and inverses) are merged into one
block of the form "invertible GF(2) linear map, plus offset, plus a phase
polynomial", and that block is applied to every stored basis label at once.
Other gates of up to three qubits (H, RY, CCX, ...) are applied one by one.

This representation of CNOT+phase circuits is standard. The package is an
engineering tool built on it, not a new simulation method.

"Exact" means that no amplitude is truncated or sampled. Ordinary
floating-point rounding still applies.

## When it fits, and when it does not

Fits: long circuits made mostly of CX, CCX, SWAP, X and phase gates, with few
gates that create superposition, so that the number of nonzero amplitudes
stays small (reversible arithmetic, oracles, CNOT+phase layers, checks of such
circuits on hundreds of qubits), and where the same compiled circuit is run
more than once or is long enough to repay compilation.

Does not fit:
- One-shot runs of short circuits. Compiling a circuit costs more than
  simulating a few hundred gates one by one; a plain dictionary simulator was
  1.3 to 12 times faster in that setting (see Results).
- Dense states. Every H or RY can double the number of stored amplitudes; with
  many of them a state-vector simulator is the right tool. On a 12-qubit
  circuit with 4096 amplitudes the measured Auto8 path was 8 times slower than QDK and
  16 times slower than Qiskit Aer.
- Circuits already compiled down to one- and two-qubit gates. Checked on
  Qiskit's ripple-carry adders at 200-240 qubits: as CX/CCX/X they run, but
  compiled to rz/sx/cx or to H/T/CX they stop with `SupportLimitExceeded`. The
  true state still has one amplitude; branches that should cancel leave
  rounding residue near 1e-16, only exact zeros are dropped, and the residue
  fills the table. Small sizes still give the right answer. Keep CCX gates
  undecomposed.
- Circuits with a physical qubit layout (transpiled with a coupling map) are
  rejected.
- More than `max_support` nonzero amplitudes (default 4096): the run stops
  with `SupportLimitExceeded`.
- Widths outside 1–256 are rejected by the simulation API.
- Noise, measurement, classical bits, unbound parameters and custom gates wider
  than three qubits are not supported.

Numerical note: only amplitudes that are exactly zero are dropped. When two
branches cancel, a residue of about 1e-18 can remain, so `amplitudes` and
`peak_support` may count a few entries that are zero mathematically. Near zero, use an absolute tolerance together with any relative criterion;
the retained benchmark's original relative rule is not changed.

## Install

```
pip install git+https://github.com/MykolaBulavkin/tce-sparse-sim
```

Requires Python 3.11–3.13, NumPy 2.3.5–2.x and Qiskit 2.6.3–2.x.
The measured environment used Python 3.12, NumPy 2.3.5 and Qiskit 2.6.3;
compatibility across the declared ranges is not exhaustively established.

## Use

```python
from qiskit import QuantumCircuit
from tce_sparse_sim import simulate, prepare

q = QuantumCircuit(200)
q.h(0)
for i in range(1, 200):
    q.cx(0, i)
q.rz(0.3, 199)

result = simulate(q)              # start state |0...0>
result.amplitudes                 # {basis index (int): complex amplitude}
result.peak_support               # largest number of nonzero amplitudes seen

program = prepare(q)              # compile once
program.run(0)                    # run many times, any basis state
program.run({0: 0.6, 1: 0.8})     # or a sparse superposition
```

Bit `i` of a basis index is Qiskit qubit `i`.

## Example: checking a 100-bit adder

A ripple-carry adder for two 100-bit numbers needs 202 qubits. A dense
state-vector simulator would have to store 2^202 amplitudes, so it cannot run
this circuit at all. The adder consists of CX and CCX gates only, so a sparse
simulator keeps a basis input as one basis state and a superposition of 64
inputs as 64 amplitudes. Other sparse simulators can run this circuit too;
the example shows a kind of job, not a capability unique to this package.

[examples/adder_check.py](examples/adder_check.py) builds the adder (601 gates),
compiles it once and then:

1. runs it on 200 random pairs of 100-bit numbers and compares every output
   with ordinary integer addition;
2. runs it once on an equal superposition of 64 values of `a` and checks that
   every branch holds the right sum with the right amplitude.

```
python examples/adder_check.py
```

```
202 qubits, 601 gates
compile once: 48 ms
200 random sums checked: 144 ms
superposition of 64 inputs checked: 3.4 ms
```

The times are from one run on a small shared cloud machine and will differ on
yours; they are not part of the benchmark below. The point is the kind of job
the package is for: checking that a reversible circuit on hundreds of qubits
computes what it should, on many inputs, after compiling it once.

## Example: checking Qiskit's library adders

[examples/qiskit_adders_check.py](examples/qiskit_adders_check.py) applies the
same idea to circuits this project did not write: the two ripple-carry adders
of Qiskit's circuit library, in all three variants, at 200 to 240 qubits. Each
is compiled once and run on 200 random inputs; the sum, the carry-out, the
untouched operand and the helper qubits are compared with integer arithmetic.

Output with Qiskit 2.6.3, the newest release when this was written:

```
CDKMRippleCarryAdder(100, kind='full'): 202 qubits, compile 87 ms, 200 sums in 160 ms: all correct
CDKMRippleCarryAdder(100, kind='half'): 202 qubits, compile 53 ms, 200 sums in 140 ms: all correct
CDKMRippleCarryAdder(100, kind='fixed'): 201 qubits, compile 53 ms, 200 sums in 144 ms: all correct
VBERippleCarryAdder(80, kind='full'): 241 qubits, compile 64 ms, 200 sums in 170 ms: all correct
VBERippleCarryAdder(80, kind='half'): 240 qubits, compile 62 ms, 200 sums in 162 ms: all correct
VBERippleCarryAdder(80, kind='fixed'): 239 qubits, compile 62 ms, 200 sums in 166 ms: 42 of 200 WRONG
    cross-check with Qiskit Statevector, 2-bit adder, all 16 inputs: 8 wrong, e.g. a, b, result = [(1, 1, 0), (1, 3, 2), (2, 0, 0)]
```

Five variants add correctly. The fixed-width VBE adder returns a wrong top bit
of the sum on part of the inputs; the smallest case is 1 + 1 = 0 on a 2-bit
adder, confirmed with Qiskit's own dense simulator and independent of this
package. This is a known Qiskit defect, not a discovery of this project: it was
reported upstream with a fix in
[Qiskit pull request #17340](https://github.com/Qiskit/qiskit/pull/17340)
(October 2026), which also notes that the existing library test used an equal
superposition and could not see it. The example shows that a basis-state check
at full width finds such an error in a fraction of a second.

What did not work: Qiskit's `HRSCumulativeMultiplier` from 8-bit operands up,
and `adder_ripple_r25`. Reduced to gates of at most three qubits they contain
H and T gates, the number of nonzero amplitudes passes the default cap of 4096
and the run stops with `SupportLimitExceeded`. Those circuits are outside what
this package is for.

## Example: one phase block built two ways, on 129 qubits

[examples/cyclic_phase_block.py](examples/cyclic_phase_block.py) takes a
diagonal operator on two 64-bit registers, with an independent phase for every
pair parity `a_i XOR b_j` (4096 angles), and builds it as two circuits of CX
and phase gates:

| | Direct | Cyclic |
| --- | --- | --- |
| CX gates | 8192 | 4404 |
| CX depth | 128 | 87 |
| Clean ancillas | 0 | 1 |

"Direct" spends two CX on every pair. "Cyclic" is the schedule described in the
note *Cyclic parity schedules and depth bounds for restored bipartite phase
layers* ([doi:10.5281/zenodo.25721325](https://doi.org/10.5281/zenodo.25721325)).
The example compiles both once, runs them on 200 random basis inputs and on one
superposition of 64 basis states, and checks that both return the data and the
ancilla unchanged with the phase the formula gives.

```
python examples/cyclic_phase_block.py
```

```
129 qubits, 64 x 64 phase block
direct: 8192 CX, CX depth 128
cyclic: 4404 CX, CX depth 87
compile both once: 224 ms
200 random basis inputs, both circuits: 234 ms
superposition of 64 basis states, both circuits: 53.6 ms
largest deviation from the expected amplitude: 0.0e+00
```

What this does and does not show. It is a test on sampled inputs, not a proof
that the two circuits are equal. The numbers count CX gates with all-to-all
connectivity; the second circuit pays for its lower count with one extra
qubit. Nothing here is a statement about speed on hardware or about this
simulator's speed, and the times are from one run on a small shared cloud
machine. The deviation is exactly zero at this width because the simulator
and the reference add the same phases with correctly rounded summation. The
note itself says that the low CX count alone is not a novelty claim, that
priority is not established and that it has had no independent human review.

## How a run is executed

`prepare` returns an `AutoProgram`. At each step it uses NumPy arrays when the
state has at least `threshold` nonzero amplitudes (default 8) and the step is
an affine block or a permutation/phase gate; otherwise it uses plain Python
code. The fixed threshold is an empirical compromise; either path can lose on
particular widths or circuits. Above 64
qubits basis labels are stored as rows of 64-bit words. If one block could need
more than about 128 MiB of temporary arrays at the chosen `max_support`, the
whole run uses the plain Python path. The array path agrees
with the scalar path to rounding error, not bit for bit; with a threshold
larger than the state it is the scalar path exactly.

## Tests

```
pip install -e ".[dev]"
pytest
```

The tests compare against Qiskit's `Statevector` on small circuits, against
the scalar path on widths 1 to 256, against frozen reference states in
`tests/data/frozen_cases.json.gz`, and run the three examples above: the adder
against integer addition for several sizes, the Qiskit library check against
Qiskit's dense simulator on every input of small adders, and the phase block on
every basis input of small sizes, against Qiskit's dense simulator and with
deliberately broken circuits that must be rejected.

## What is in this repository

- `src/tce_sparse_sim/`: the package, about 900 lines.
- `tests/`: its tests.
- `examples/`: the three checks above.
- `reproduction/` and `evidence/final_v1/`: the record of one benchmark, kept so
  that the numbers below can be checked. They are much larger than the package
  and written as an audit record; you do not need them to use the simulator.

## Results

The final completed owner-host run used a comparison fixed before execution.
An earlier interrupted launch is not pooled into it. Twelve holdout circuits
were generated from frozen seeds; the interrupted launch did not reach their
worker cells according to the retained directory listing. The completed retry
ran 70 cases, 112 main cells and 27,200 measured rows. 110 cells are accepted;
two remain invalid under the original rule. All 14 preflight cells passed.
These numbers describe the measured research revision, not general simulator
performance or a new timing of this packaged API. The release evidence
projection preserves all numerical rows, states and invalid cells.

"Prepared" means the circuit is compiled once and only the repeated run is
timed. "One-shot" means compilation is timed with every call. QDK was driven
through its public Python interface, which interprets a gate list on every
call; this is not a comparison with QDK's native kernel.

Holdout circuits: 457 to 661 gates, blocks of 20 to 50 CX/SWAP/X/phase gates
separated by CCX, H or RY, at most 256 nonzero amplitudes. Median time of the alternative divided by the measured Auto8 time
(above 1: Auto8 is faster; below 1: it is slower). One 256-qubit circuit is excluded, see below.

| Scope | Qubits | Circuits | vs public QDK path | vs plain dictionary simulator |
| --- | --- | --- | --- | --- |
| Prepared | 64 | 4 | 2.6 to 4.6 | 7.6 to 9.4 |
| Prepared | 128 | 4 | 1.4 to 1.5 | 2.8 to 4.7 |
| Prepared | 256 | 3 | 0.93 to 0.98 | 1.6 to 3.5 |
| One-shot | 64 | 4 | 3.9 to 4.1 | 0.39 to 0.79 |
| One-shot | 128 | 4 | 1.8 to 2.4 | 0.22 to 0.49 |
| One-shot | 256 | 3 | 0.65 to 0.71 | 0.08 to 0.23 |

Absolute medians in the prepared scope were 0.35 to 0.83 ms at 64 qubits,
1.3 to 1.8 ms at 128 and 2.6 to 3.4 ms at 256.

What the run showed:
- Prepared, 64 and 128 qubits: faster than both alternatives on each of the eight accepted holdout circuits.
- Prepared, 256 qubits: near the public QDK path, up to about 8% slower.
- One-shot: the plain dictionary simulator was faster than Auto8 on all eleven
  accepted holdout circuits; its preparation is much cheaper than affine compilation.
- On 29 older circuits used during development (so not independent evidence),
  the prepared Auto8 path won by more than 5% on 26, was within 5%
  on 2 and 8 times slower on 1 (the dense 12-qubit case).
- Excluded circuit: on one 256-qubit holdout circuit the dictionary simulator
  and QDK failed the run's relative-error rule on amplitudes of about 1e-18,
  which are rounding residue of an exact cancellation. All engines agree with
  the reference to 5e-16 in absolute terms. By the rules fixed before the run
  the circuit has no accepted timing for any engine.

## Reproducing

The curated benchmark snapshot is in [reproduction/](reproduction/README.md).
It preserves the measured simulator and comparator implementations, original
frozen inputs, thread controls and acceptance rules. It is intentionally
separate from the installed runtime package. To verify the retained evidence
and reconstruct the tables without measuring again:

```bash
python reproduction/check_evidence.py --public-evidence evidence/final_v1
```

For a full independent rerun on Linux with uv and Python 3.12:

```bash
uv run --no-project --python 3.12 --with-requirements reproduction/requirements.txt \
  python reproduction/benchmarks/reproduce.py --output results/reproduced
```

The portable full benchmark rerun has not been executed end to end in this
packaging. Its imports and correctness fixtures, the installed-package
acceptance, and offline reproduction of the archived tables have passed.

The archived measurement is attributed to the original measured code, not
to this refactored packaging. The portable rerun has its own provenance
identity. The two invalid cells are preserved; a complete-with-findings
receipt has a nonzero process exit code by design. The [evidence directory](evidence/final_v1/README.md)
contains a privacy-reviewed projection of the original
report, with the private full source map and host logs removed. The
projection's hashes differ from the original report; its numerical rows,
states and tables do not.

## Origin and authorship

The ideas and decisions are Mykola Bulavkin's. The code, tests and this text
were written by AI language models (GPT and Claude) under his direction, and
checked by automated tests and by each model reviewing the other's work.
There has been no independent human code review.

## Licence

MIT, see [LICENSE](LICENSE). External dependencies retain their own
licenses; see [third-party notices](THIRD_PARTY.md).
