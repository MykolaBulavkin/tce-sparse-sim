"""Package acceptance checks for the public API."""
import math
import random

import pytest
from qiskit import QuantumCircuit

from tce_sparse_sim import (AutoProgram, SupportLimitExceeded, prepare, prepare_sparse,
                            simulate)
from tce_sparse_sim.auto import WORKSPACE_LIMIT
from tests._circuits import circuit_from_record, fresh_program


def family(width, name="bounded_interference", seed=31, k=4):
    operations, phase, _ = fresh_program(name, width, seed + width, preparation_qubits=k,
                                         block_length=40, blocks=3)
    return circuit_from_record({"width": width, "global_phase": phase, "operations": operations})


def close(a, b, tol=1e-12):
    return a.keys() == b.keys() and max(abs(a[x] - b[x]) for x in a) < tol


@pytest.mark.parametrize("width", [1, 2, 63, 64, 65, 127, 128, 129, 255, 256])
def test_zero_input_matches_scalar_program(width):
    if width >= 8:
        q = family(width)
    else:
        q = QuantumCircuit(width)
        q.h(0); q.rz(0.4, 0)
    scalar = prepare_sparse(q, mode="hybrid").run(0)
    result = simulate(q)
    assert result.peak_support == scalar.peak_support
    assert close(result.amplitudes, scalar.amplitudes)
    assert math.isclose(result.norm_squared, 1.0, abs_tol=1e-10)


@pytest.mark.parametrize("width", [8, 64, 65, 128, 256])
def test_nonzero_basis_and_mapping_inputs(width):
    q = family(width, "fragmented_monomial", k=3)
    rng = random.Random(width)
    top = (1 << width) - 1
    for initial in (1, 1 << (width - 1), top,
                    {0: 0.6, top: 0.8j},
                    {rng.getrandbits(width): complex(rng.uniform(-1, 1), rng.uniform(-1, 1))
                     for _ in range(12)}):
        scalar = prepare_sparse(q, mode="hybrid").run(initial)
        result = simulate(q, initial)
        assert result.peak_support == scalar.peak_support
        assert close(result.amplitudes, scalar.amplitudes)


def test_initial_mapping_validation():
    q = QuantumCircuit(4)
    q.cx(0, 1)
    for bad in ({16: 1.0}, {-1: 1.0}, {0: float("nan")}, {0: complex(0, float("inf"))},
                {0: 0.0}, {}, {1.5: 1.0}, {True: 1.0}, "0", None, 1.0):
        with pytest.raises((ValueError, TypeError)):
            simulate(q, bad)
    # zeros are dropped; the input is not normalised
    assert simulate(q, {2: 2.0, 4: 0.0}).amplitudes == {2: 2.0 + 0j}


@pytest.mark.parametrize("bad", [0, -3, True, 2.5, None])
def test_invalid_limits_and_threshold(bad):
    q = QuantumCircuit(3)
    q.h(0)
    with pytest.raises((ValueError, TypeError)):
        simulate(q, max_support=bad)
    with pytest.raises((ValueError, TypeError)):
        simulate(q, threshold=bad)


def test_initial_support_overflow_and_run_overflow():
    q = QuantumCircuit(5)
    q.cx(0, 1)
    with pytest.raises(SupportLimitExceeded):
        simulate(q, {i: 1.0 for i in range(9)}, max_support=8)
    assert len(simulate(q, {i: 1.0 for i in range(8)}, max_support=8).amplitudes) == 8
    for i in range(5):
        q.h(i)
    with pytest.raises(SupportLimitExceeded):
        simulate(q, max_support=31)
    assert len(simulate(q, max_support=32).amplitudes) == 32


def test_program_reuse_is_stateless():
    q = family(130, "nonrepeated_monomial", k=5)
    program = prepare(q)
    first = program.run(0).amplitudes
    other = program.run(5).amplitudes
    again = program.run(0).amplitudes
    assert list(first.items()) == list(again.items())
    assert other != first


def test_multiword_label_boundaries():
    q = QuantumCircuit(256)
    for wire in (0, 63, 64, 127, 128, 191, 192, 255):
        q.x(wire)
    q.h(63); q.cx(63, 64); q.cx(64, 255); q.swap(0, 192); q.ccx(127, 128, 1); q.rz(0.3, 255)
    q.h(10); q.h(11); q.h(12)
    scalar = prepare_sparse(q, mode="hybrid").run(0)
    for threshold in (1, 8):
        assert close(simulate(q, threshold=threshold).amplitudes, scalar.amplitudes)


def test_workspace_guard_falls_back_to_scalar_exactly():
    q = family(64, "nonrepeated_monomial", k=5)
    program = prepare(q)
    assert program.workspace_unit > 0
    normal = program.run(0)
    assert program.last_path == "auto" and program.last_array_steps > 0
    cap = WORKSPACE_LIMIT // program.workspace_unit + 1
    guarded = program.run(0, max_support=cap)
    assert program.last_path == "scalar_workspace_fallback" and program.last_array_steps == 0
    scalar = prepare_sparse(q, mode="hybrid").run(0, max_support=cap)
    assert list(guarded.amplitudes.items()) == list(scalar.amplitudes.items())
    assert close(normal.amplitudes, guarded.amplitudes)


def test_width_256_program_is_accepted():
    assert isinstance(prepare(QuantumCircuit(256)), AutoProgram)
