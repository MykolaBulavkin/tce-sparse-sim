"""Harness adapter for the array-state candidates (any width).

Mirrors the contract of GPT's `_batch_comparison_adapters.vector_path`:
returns (invoke, info, program), where invoke() gives
(canonical values, run seconds, extract seconds, peak support).
Construction cost is paid by the caller's timer around array_path().
No scalar fallback: width > 64 uses the multi-word program.
"""
from __future__ import annotations

import random
from time import perf_counter

import numpy as np

from benchmarks._claude_array_state import ArrayMonomial, ArrayProgram
from benchmarks._claude_array_state_wide import (WideAffine, WideArrayProgram, WideMonomial,
                                                 array_program, to_labels, to_words)
from benchmarks._claude_vectorized_affine import VectorAffine
from benchmarks._simulator_sparse_backends import _canonical_sparse
from tce.algebraic_ir import AffinePhase
from tce.sparse_simulator import LocalStep

ARRAY = "tce_array"
SUPPORT = 4096
WORKSPACE_GUARD = 128 * 1024 ** 2


def array_path(original, *, support=SUPPORT):
    blocks = [s for s in original.steps if isinstance(s, AffinePhase)]
    # Largest temporaries of one affine block: (terms x support) uint64 and
    # float64, or (width x support) uint64 for the single-word row map.
    workspace = 32 * support * max([max(b.width, len(b.terms)) for b in blocks] or [0])
    if workspace > WORKSPACE_GUARD:
        raise ValueError("array workspace guard exceeded")
    program = array_program(original)

    def invoke():
        start = perf_counter()
        state, peak = program.run(max_support=support)
        after_run = perf_counter()
        values = _canonical_sparse(state.items(), original.width)
        after_extract = perf_counter()
        return values, after_run - start, after_extract - after_run, peak

    monomial = sum(isinstance(s, LocalStep) and s.monomial for s in original.steps)
    return invoke, {
        "array_path": "single_word" if original.width <= 64 else "multi_word",
        "words": (original.width + 63) // 64,
        "array_affine_blocks": len(blocks), "array_monomial_steps": monomial,
        "dictionary_steps": len(original.steps) - len(blocks) - monomial,
        "workspace_guard_bytes": workspace}, program


def check_array_structure(original, candidate):
    """Every step is the expected class in the original order; mixing steps are the same objects."""
    wide = original.width > 64
    if (type(candidate) is not (WideArrayProgram if wide else ArrayProgram)
            or candidate.width != original.width or candidate.global_phase != original.global_phase
            or len(candidate.steps) != len(original.steps)):
        raise AssertionError("array program metadata differs")
    for a, b in zip(original.steps, candidate.steps):
        if isinstance(a, AffinePhase):
            if wide:
                if not isinstance(b, WideAffine) or b.thetas.tolist() != [v for _, v in a.terms] or b.phase != a.phase:
                    raise AssertionError("wide affine data differs")
            elif (not isinstance(b, VectorAffine) or b.rows.tolist() != list(a.rows)
                  or int(b.offset) != a.offset or b.phase != a.phase
                  or b.masks.tolist() != [m for m, _ in a.terms]
                  or b.thetas.tolist() != [v for _, v in a.terms]):
                raise AssertionError("array affine data differs")
        elif a.monomial:
            if not isinstance(b, WideMonomial if wide else ArrayMonomial):
                raise AssertionError("monomial step class differs")
        elif a is not b:
            raise AssertionError("mixing step differs")


def array_selfcheck():
    """Block-level checks against AffinePhase.basis and LocalStep.apply, widths 1-256."""
    from qiskit import QuantumCircuit
    from tce.sparse_simulator import prepare_sparse
    rng = random.Random(95119)
    fixtures = labels = gates = 0
    maximum = 0.0
    for width in (65, 100, 127, 128, 129, 192, 255, 256):
        words = (width + 63) // 64
        for sample in range(8):
            rows = [1 << i for i in range(width)]
            for _ in range(3 * width):
                a, b = rng.sample(range(width), 2)
                rows[a] ^= rows[b]
            masks = sorted({rng.getrandbits(width) for _ in range(96)} - {0}) if sample else []
            ir = AffinePhase(width, tuple(rows), rng.getrandbits(width),
                             tuple((m, rng.uniform(-2, 2)) for m in masks), rng.uniform(-3, 3))
            xs = list(dict.fromkeys([0, (1 << width) - 1, 1 << (width - 1)]
                                    + [rng.getrandbits(width) for _ in range(96)]))
            amps = np.array([complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in xs],
                            dtype=np.complex128)
            out, values = WideAffine(ir).apply(to_words(xs, words), amps)
            for x, y, v, amp in zip(xs, to_labels(out), values.tolist(), amps.tolist()):
                expected, factor = ir.basis(x)
                error = abs(v - amp * factor)
                if y != expected or error > 1e-10:
                    raise AssertionError(("affine", width, sample, x, error))
                maximum = max(maximum, error)
                labels += 1
            fixtures += 1
    for width in (1, 3, 64, 65, 128, 256):
        words = (width + 63) // 64
        q = QuantumCircuit(width)
        top = width - 1
        q.x(top); q.rz(0.3, top); q.p(-0.7, 0); q.t(top); q.sdg(0)
        if width >= 2:
            q.cx(0, top); q.cx(top, 0); q.swap(0, top); q.rzz(0.9, 0, top)
        if width >= 3:
            mid = width // 2
            q.ccx(0, mid, top); q.ccx(top, 0, mid); q.ccx(mid, top, 0)
        xs = list(dict.fromkeys([0, (1 << width) - 1] + [rng.getrandbits(width) for _ in range(64)]))
        for step in prepare_sparse(q, mode="direct").steps:
            amps = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in xs]
            expected = step.apply(dict(zip(xs, amps)))
            cls = WideMonomial(step, words) if width > 64 else ArrayMonomial(step)
            keys = to_words(xs, words) if width > 64 else np.array(xs, dtype=np.uint64)
            out, values = cls.apply(keys, np.array(amps, dtype=np.complex128))
            got = dict(zip(to_labels(out) if width > 64 else out.tolist(), values.tolist()))
            if got.keys() != expected.keys():
                raise AssertionError(("monomial labels", width))
            error = max(abs(got[x] - expected[x]) for x in got)
            if error > 1e-12:
                raise AssertionError(("monomial", width, error))
            maximum = max(maximum, error)
            gates += 1
    return {"affine_fixtures": fixtures, "affine_labels": labels, "monomial_gates": gates,
            "max_abs_error": maximum}
