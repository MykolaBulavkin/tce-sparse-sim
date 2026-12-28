import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks._claude_array_state import ArrayProgram
from benchmarks._claude_array_state_wide import (WideAffine, WideArrayProgram, array_program,
                                                 to_labels, to_words)
from benchmarks._simulator_sparse_cases import circuit_from_record, fresh_program
from tce.algebraic_ir import AffinePhase
from tce.sparse_simulator import prepare_sparse

CASES = {c["case_id"]: c for c in json.load(gzip.open(
    ROOT / "research/simulator_sparse_v1/inputs.json.gz"))["cases"]}


def compare(circuit, min_affine_run=4):
    program = prepare_sparse(circuit, mode="hybrid", min_affine_run=min_affine_run)
    original = program.run(0)
    state, peak = WideArrayProgram(program).run()
    assert peak == original.peak_support
    assert state.keys() == original.amplitudes.keys()
    assert max(abs(state[x] - original.amplitudes[x]) for x in state) < 1e-12


@pytest.mark.parametrize("width", [1, 63, 64, 65, 127, 128, 129, 200, 256])
def test_label_round_trip(width):
    rng = random.Random(width)
    labels = [0, (1 << width) - 1, 1 << (width - 1)] + [rng.randrange(1 << width) for _ in range(20)]
    assert to_labels(to_words(labels, (width + 63) // 64)) == labels


def random_affine(width, rng):
    rows = [1 << i for i in range(width)]
    for _ in range(3 * width):
        a, b = rng.sample(range(width), 2)
        rows[b] ^= rows[a]
    masks = sorted({rng.randrange(1, 1 << width) for _ in range(30)})
    return AffinePhase(width, tuple(rows), rng.randrange(1 << width),
                       tuple((m, rng.uniform(-3, 3)) for m in masks), rng.uniform(-3, 3))


@pytest.mark.parametrize("width", [5, 64, 65, 128, 129, 256])
def test_block_matches_basis(width):
    rng = random.Random(7000 + width)
    words = (width + 63) // 64
    for _ in range(3):
        ir = random_affine(width, rng)
        labels = list(dict.fromkeys(
            [0, (1 << width) - 1, 1 << (width - 1)] + [rng.randrange(1 << width) for _ in range(30)]))
        out, values = WideAffine(ir).apply(to_words(labels, words), np.ones(len(labels), dtype=np.complex128))
        for x, y, v in zip(labels, to_labels(out), values.tolist()):
            expected_y, expected_phase = ir.basis(x)
            assert y == expected_y and abs(v - expected_phase) < 1e-12


@pytest.mark.parametrize("family", ["nonrepeated_monomial", "fragmented_monomial", "bounded_interference"])
@pytest.mark.parametrize("width", [17, 64, 65, 130, 256])
@pytest.mark.parametrize("min_run", [1, 4])
def test_families_match_original(family, width, min_run):
    operations, phase, _ = fresh_program(family, width, 4321 + width,
                                         preparation_qubits=3, block_length=40, blocks=3)
    compare(circuit_from_record({"width": width, "global_phase": phase, "operations": operations}), min_run)


def test_gates_across_word_boundaries():
    q = QuantumCircuit(200)
    q.h(0); q.h(64); q.h(199); q.ry(0.7, 130)
    q.x(199); q.cx(0, 199); q.cx(199, 63); q.ccx(0, 64, 128); q.ccx(63, 128, 199)
    q.swap(5, 199); q.swap(64, 127); q.rz(0.3, 199); q.p(-0.4, 64); q.rzz(0.9, 63, 64)
    q.t(128); q.sdg(127); q.rx(0.2, 191); q.ccx(130, 0, 65); q.swap(0, 192)
    compare(q, 1)
    compare(q, 100)


@pytest.mark.parametrize("case_id", sorted(c for c, v in CASES.items() if v["width"] > 64))
def test_frozen_wide_cases_match_reference(case_id):
    case = CASES[case_id]
    program = prepare_sparse(circuit_from_record(case), mode="hybrid", min_affine_run=4)
    state, _ = array_program(program).run()
    expected = {x: complex(r, i) for x, r, i in case["expected_sparse_state"]}
    assert state.keys() == expected.keys()
    assert max(abs(state[x] - expected[x]) for x in state) < 1e-9


def test_factory_selects_by_width():
    assert isinstance(array_program(prepare_sparse(QuantumCircuit(64), mode="hybrid")), ArrayProgram)
    assert isinstance(array_program(prepare_sparse(QuantumCircuit(65), mode="hybrid")), WideArrayProgram)
