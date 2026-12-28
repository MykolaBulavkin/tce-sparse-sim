"""Mandatory non-holdout correctness checks; not timing measurements."""
from __future__ import annotations

import cmath
import math

import numpy as np
from qiskit.quantum_info import Statevector
from benchmarks._affine_basis_candidate import selfcheck
from benchmarks._affine_basis_adapters import integration_check
from benchmarks._batch_comparison_adapters import vector_selfcheck
from benchmarks._claude_array_adapters import array_selfcheck
from benchmarks._claude_array_state_wide import WideAffine, to_words, to_labels, array_program
from benchmarks._claude_vectorized_affine import VectorAffine
from benchmarks._claude_auto_program import AutoProgram, DEFAULT_THRESHOLD
from benchmarks._joint_sparse_kernels import check_local_index
from benchmarks._simulator_sparse_backends import _canonical_sparse
from benchmarks._simulator_sparse_cases import circuit_from_record
from benchmarks.simulator_sparse import accuracy_metrics
from tce.algebraic_ir import AffinePhase
from tce.sparse_simulator import LocalStep, prepare_sparse, SupportLimitExceeded


def validate_all_widths():
    labels = 0
    maximum = 0.0
    for width in range(1, 257):
        high = 1 << (width - 1)
        rows = [1 << i for i in range(width)]
        if width > 1:
            rows[-1] ^= 1
        offset = high | 1
        terms = tuple((m, (i + 1) / 16) for i, m in enumerate(sorted({1, high, high | 1})))
        phase = -0.125
        block = AffinePhase(width, tuple(rows), offset, terms, phase)
        xs = sorted({0, 1, high, (1 << width) - 1, ((1 << width) - 1) ^ 1})
        amps = np.ones(len(xs), dtype=np.complex128)
        if width <= 64:
            out, values = VectorAffine(block).apply(np.array(xs, dtype=np.uint64), amps)
            got = out.tolist()
        else:
            out, values = WideAffine(block).apply(to_words(xs, (width + 63) // 64), amps)
            got = to_labels(out)
        for x, y, v in zip(xs, got, values.tolist()):
            expected = sum(((row & x).bit_count() & 1) << i for i, row in enumerate(rows)) ^ offset
            factor = cmath.exp(1j * math.fsum([phase] + [a for m, a in terms if (m & x).bit_count() & 1]))
            error = abs(v - factor)
            if y != expected or block.basis(x) != (expected, factor) or error > 1e-12:
                raise AssertionError(("all-width block", width, x, error))
            labels += 1
            maximum = max(maximum, error)
    return {"widths": 256, "labels": labels, "max_abs_error": maximum}


def run_checks():
    pure, integration = selfcheck(), integration_check()
    vector, array = vector_selfcheck(), array_selfcheck()
    local = check_local_index(LocalStep.apply, LocalStep)
    if pure["row_and_phase_checks"] != 15008 or integration != 2808 or local != 720:
        raise ValueError("scalar checks incomplete")
    if vector["fixtures"] != 84 or vector["labels"] != 8378 or array["affine_fixtures"] != 64:
        raise ValueError("array checks incomplete")
    if DEFAULT_THRESHOLD != 8:
        raise ValueError("threshold changed")
    from qiskit import QuantumCircuit
    q = QuantumCircuit(3)
    for i in range(3):
        q.h(i)
    original = prepare_sparse(q, mode="hybrid")
    for program in (array_program(original), AutoProgram(original, threshold=8)):
        try:
            program.run(max_support=1)
        except SupportLimitExceeded:
            pass
        else:
            raise AssertionError("support limit not enforced")
    for bad in (0, -1, True, 1.5):
        try:
            AutoProgram(original, threshold=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid threshold accepted")
    q = QuantumCircuit(3)
    q.h(0); q.h(0); q.x(2); q.x(2)
    program = prepare_sparse(q, mode="hybrid")
    expected = _canonical_sparse(program.run(0).amplitudes.items(), 3)
    auto = AutoProgram(program, threshold=8)
    for _ in range(3):
        state, peak = auto.run()
        if _canonical_sparse(state.items(), 3) != expected or auto.last_array_steps != 0 or peak != 2:
            raise AssertionError("small-support scalar fallback differs")
    return {"pure": pure, "integration": integration, "local": local,
            "vector": vector, "array": array, "all_widths": validate_all_widths(),
            "cap_and_invalid_threshold_checks": "pass", "scalar_reuse_checks": "pass"}


def dense_preflight(cases):
    checked = []
    for case in cases:
        if case["width"] > 6:
            continue
        dense = Statevector.from_instruction(circuit_from_record(case)).data
        actual = [[i, float(v.real), float(v.imag)] for i, v in enumerate(dense) if v != 0j]
        metrics = accuracy_metrics(actual, case["expected_sparse_state"], case["width"])
        if not metrics["pass"]:
            raise AssertionError("dense preflight differs: " + case["case_id"])
        checked.append({"case_id": case["case_id"], "accuracy": metrics})
    return checked
