"""One-shot complete sparse-state adapters for the independent sparse study.

Every measurement builds its own program/context.  QDK uses a fixed Q# gate
dispatcher, compiled in preparation, and passes the circuit as data to one
public ``Context.code`` invocation.  Execution includes ``dump_machine``:
QDK's pending native gate queues must be flushed before execution is complete.
Extraction reverses QDK's width-bit index order and canonicalizes all nonzero
entries.  No expected state, amplitude threshold or output query enters here.

QDK 1.35.0, source 45be30b8b5f23d1fad0850a39faef6c9d09e31be, contains its
own Rust SparseStateSim.  Its fixed componentwise NearlyZero threshold is
1e-10 and its normal native gate queues remain enabled.  These defaults are
disclosed rather than represented as exact or unpruned arithmetic.  Imports
are outside core time and inside the fresh worker's cold wall/RSS measurement.
"""

from __future__ import annotations

from collections.abc import Iterable
from importlib.metadata import version
import math
from numbers import Integral
import os
from time import perf_counter
import traceback
from typing import Any, Literal

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier
from qiskit.circuit.library import (
    CCXGate, CXGate, HGate, IGate, PhaseGate, RXGate, RYGate, RZGate,
    RZZGate, SwapGate, XGate,
)

if __package__:
    from . import _simulator_backends as _legacy
else:
    import _simulator_backends as _legacy


Engine = Literal["tce_hybrid", "tce_direct", "qdk_sparse", "aer_statevector"]
QDK_VERSION = "1.35.0"
QDK_SOURCE_REVISION = "45be30b8b5f23d1fad0850a39faef6c9d09e31be"
MAX_SPARSE_WIDTH = 256
MAX_STATEVECTOR_WIDTH = 16
_SAVE_LABEL = "sparse_comparison_output"
_TCE_ENGINES = ("tce_hybrid", "tce_direct")

# Numeric opcodes are an input transport, not an optimized circuit plan.
# The same rows are dispatched once, in their original order.
_GATES = {
    "id": (0, IGate, 1, 0),
    "x": (1, XGate, 1, 0),
    "h": (2, HGate, 1, 0),
    "rx": (3, RXGate, 1, 1),
    "ry": (4, RYGate, 1, 1),
    "rz": (5, RZGate, 1, 1),
    "p": (6, PhaseGate, 1, 1),
    "cx": (7, CXGate, 2, 0),
    "ccx": (8, CCXGate, 3, 0),
    "swap": (9, SwapGate, 2, 0),
    "rzz": (10, RZZGate, 2, 1),
}

QDK_WRAPPER_SOURCE = """
operation InvokeSparse(
    action : (((Int, Int, Int, Int, Double)[], Double) => Unit),
    gates : (Int, Int, Int, Int, Double)[],
    phase : Double
) : Unit {
    action(gates, phase);
}
"""

QDK_ACTION_SOURCE = """
let action : (((Int, Int, Int, Int, Double)[], Double) => Unit) = (gates, phase) => {
    for (kind, a, b, c, angle) in gates {
        if kind == 0 { I(qs[a]); }
        elif kind == 1 { X(qs[a]); }
        elif kind == 2 { H(qs[a]); }
        elif kind == 3 { Rx(angle, qs[a]); }
        elif kind == 4 { Ry(angle, qs[a]); }
        elif kind == 5 { Rz(angle, qs[a]); }
        elif kind == 6 { R1(angle, qs[a]); }
        elif kind == 7 { CNOT(qs[a], qs[b]); }
        elif kind == 8 { CCNOT(qs[a], qs[b], qs[c]); }
        elif kind == 9 { SWAP(qs[a], qs[b]); }
        elif kind == 10 { Rzz(angle, qs[a], qs[b]); }
        else { fail "Unknown sparse benchmark opcode"; }
    }
    R(PauliI, -2.0 * phase, qs[0]);
};
action
"""


def _gate_rows(circuit: QuantumCircuit) -> list[tuple[int, int, int, int, float]]:
    """Validate the common native logical gate set without a reference run."""
    rows = []
    for instruction in circuit.data:
        gate = instruction.operation
        if isinstance(gate, Barrier):
            continue
        spec = _GATES.get(gate.name)
        if spec is None:
            raise ValueError(f"unsupported sparse-study gate: {gate.name}")
        code, gate_class, arity, parameter_count = spec
        if (gate.base_class is not gate_class or len(instruction.qubits) != arity
                or len(gate.params) != parameter_count):
            raise ValueError(f"unsupported custom gate or signature: {gate.name}")
        if gate.name in ("cx", "ccx") and gate.ctrl_state != (1 << gate.num_ctrl_qubits) - 1:
            raise ValueError("open-control gates are not in the sparse-study gate set")
        wires = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        if len(set(wires)) != len(wires):
            raise ValueError("duplicate gate wires")
        angle = float(gate.params[0]) if parameter_count else 0.0
        if not math.isfinite(angle):
            raise ValueError("nonfinite gate angle")
        wires.extend([0] * (3 - len(wires)))
        rows.append((code, *wires, angle))
    return rows


def _canonical_sparse(items: Iterable[tuple[int, complex]], width: int, *,
                      reverse_bits: bool = False) -> list[list[int | float]]:
    """Keep every finite nonzero amplitude; omit only exact complex zero."""
    output = []
    seen = set()
    for index, amplitude in items:
        if (isinstance(index, bool) or not isinstance(index, Integral)
                or not 0 <= index < (1 << width)):
            raise ValueError("invalid sparse-state basis index")
        index = int(index)
        if index in seen:
            raise ValueError("duplicate sparse-state basis index")
        seen.add(index)
        value = complex(amplitude)
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("nonfinite sparse-state amplitude")
        if reverse_bits:
            index = int(format(index, f"0{width}b")[::-1], 2)
        if value != 0j:
            output.append([index, float(value.real), float(value.imag)])
    output.sort(key=lambda row: row[0])
    return output


def measure_backend(circuit: QuantumCircuit, engine: Engine, *,
                    max_support: int = 4096, seed: int = 221) -> dict[str, Any]:
    """Return a complete sparse output and separately timed one-shot stages.

    The core metric includes validation, copying, conversion, per-measurement
    program construction, execution, state export and canonicalization.
    A support-limited TCE response has no output and is not a speed win.
    QDK receives no adapter-imposed support cap; process limits are enforced
    by the common parent harness.  Aer statevector is limited to 16 wires.
    """
    report: dict[str, Any] = {
        "engine": engine, "output_kind": "full_sparse_state", "status": "error",
        "sparse_values": None,
        "timings": {name: 0.0 for name in
                    ("prepare_seconds", "execute_seconds", "extract_seconds", "total_seconds")},
        "diagnostics": {}, "backend_options": {}, "backend_metadata": {}, "error": None,
    }
    imported = perf_counter()
    support_error = None
    try:
        if engine in _TCE_ENGINES:
            from tce.sparse_simulator import SupportLimitExceeded, prepare_sparse
            support_error = SupportLimitExceeded
        elif engine == "qdk_sparse":
            os.environ["QDK_PYTHON_TELEMETRY"] = "none"
            from qdk import Context, qsharp
            actual_version = version("qdk")
            if actual_version != QDK_VERSION:
                raise RuntimeError(f"QDK {QDK_VERSION} required, got {actual_version}")
        elif engine == "aer_statevector":
            from qiskit_aer import AerSimulator
            from qiskit_aer.library import SaveStatevector
        else:
            raise ValueError("unknown sparse-study simulation engine")
    except Exception as exc:
        report["diagnostics"]["engine_import_seconds"] = perf_counter() - imported
        report["error"] = {"type": type(exc).__name__, "message": str(exc),
                           "stage": "import", "traceback": traceback.format_exc()}
        return report
    report["diagnostics"]["engine_import_seconds"] = perf_counter() - imported

    started = stage_started = perf_counter()
    stage = "prepare"
    try:
        _legacy._validate_inputs(circuit, [], "full_state", max_support, seed)
        width = circuit.num_qubits
        if width > MAX_SPARSE_WIDTH:
            raise ValueError("sparse-study adapter is limited to 256 wires")
        if engine == "aer_statevector" and width > MAX_STATEVECTOR_WIDTH:
            raise ValueError("statevector comparison is limited to 16 wires")
        working = circuit.copy()
        rows = _gate_rows(working)
        diagnostics = report["diagnostics"]
        diagnostics.update(
            width=width, initial_state="all_zero", output_order="ascending_basis",
            input_gate_counts=_legacy._gate_counts(circuit),
            executed_gate_counts=_legacy._gate_counts(working),
            instruction_identity_preserved=working == circuit, transpiled=False,
            adapter_amplitude_pruning=False,
        )
        if engine in _TCE_ENGINES:
            mode = "hybrid" if engine == "tce_hybrid" else "direct"
            report["backend_options"] = {
                "mode": mode, "max_support": int(max_support),
                "min_affine_run": 4, "amplitude_pruning": False,
            }
            program = prepare_sparse(working, mode=mode, min_affine_run=4)
            diagnostics.update(
                steps=len(program.steps), gate_count=program.gate_count,
                affine_blocks=program.affine_blocks, affine_gates=program.affine_gates,
                phase_terms=program.phase_terms,
            )
        elif engine == "qdk_sparse":
            report["backend_options"] = {
                "package": "qdk", "version": QDK_VERSION,
                "source_revision": QDK_SOURCE_REVISION,
                "target_profile": "Unrestricted", "device": "CPU", "precision": "double",
                "noise": False, "shot_sampling": False,
                "near_zero_component_threshold": 1e-10, "near_zero_configurable": False,
                "native_gate_queues": True, "native_queue_limit": 10000,
                "adapter_amplitude_pruning": False, "adapter_support_cap": None,
                "telemetry": "none", "trace_circuit": False,
            }
            context = Context(target_profile=qsharp.TargetProfile.Unrestricted)
            context.set_quantum_seed(int(seed))
            context.eval(QDK_WRAPPER_SOURCE)
            context.eval(f"use qs = Qubit[{width}];")
            action = context.eval(QDK_ACTION_SOURCE)
            phase = float(working.global_phase)
            diagnostics.update(
                qdk_dispatch="fixed_data_loop_closure_one_invoke",
                qdk_dispatch_rows=len(rows), qdk_program_compiled_per_measurement=True,
                qdk_state_index_conversion="reverse_width_bits",
                global_phase_source="qsharp_R_PauliI_minus_two_phase",
                qdk_execution_includes=["argument_marshaling", "qsharp_loop_dispatch",
                                        "native_queued_gate_flush", "sparse_dump_export"],
            )
        else:
            backend = AerSimulator(method="statevector")
            options = _legacy._aer_options("aer_statevector", seed)
            option_names = sorted(set(options) | {"method", "fusion_max_qubit", "fusion_threshold"})
            diagnostics["backend_option_defaults"] = _legacy._json_value(
                {name: getattr(backend.options, name) for name in option_names})
            backend.set_options(**options)
            report["backend_options"] = _legacy._json_value(
                {name: getattr(backend.options, name) for name in option_names})
            if any(getattr(backend.options, name) != value for name, value in options.items()):
                raise RuntimeError("Aer did not retain requested options")
            native = set(backend.configuration().basis_gates) | {"barrier"}
            unsupported = sorted(set(working.count_ops()) - native)
            diagnostics["unsupported_input_gates"] = unsupported
            if unsupported:
                raise ValueError(f"non-native sparse-study statevector gates: {unsupported}")
            working.append(SaveStatevector(width, label=_SAVE_LABEL), range(width))
            diagnostics["save_instruction"] = "save_statevector"

        now = perf_counter()
        report["timings"]["prepare_seconds"] = now - stage_started
        stage, stage_started = "execute", now
        if engine in _TCE_ENGINES:
            result = program.run(initial=0, max_support=int(max_support))
        elif engine == "qdk_sparse":
            context.code.InvokeSparse(action, rows, phase)
            # QDK can leave operations buffered after InvokeSparse returns.
            # Materialization is therefore inside execution for this adapter.
            result = context.dump_machine()
            if result.qubit_count != width:
                raise RuntimeError("QDK dump width differs from input width")
        else:
            result = backend.run(working).result()

        now = perf_counter()
        report["timings"]["execute_seconds"] = now - stage_started
        stage, stage_started = "extract", now
        if engine in _TCE_ENGINES:
            diagnostics["peak_support"] = result.peak_support
            values = _canonical_sparse(result.amplitudes.items(), width)
        elif engine == "qdk_sparse":
            raw_count = len(result)
            values = _canonical_sparse(((index, result[index]) for index in result),
                                       width, reverse_bits=True)
            diagnostics["qdk_output_entries_before_exact_zero_omission"] = raw_count
            report["backend_metadata"] = {
                "package_version": actual_version, "source_revision": QDK_SOURCE_REVISION,
                "output": "full_sparse_state", "native_basis_indices": "arbitrary_precision_integer",
                "native_index_order": "big_endian_wire_order",
                "returned_qubits": result.qubit_count, "returned_entries": raw_count,
                "native_thread_usage_independently_measured": False,
            }
        else:
            report["backend_metadata"] = _legacy._json_value({
                "result": result.metadata,
                "experiment": result.results[0].metadata if result.results else {},
            })
            if not result.success or len(result.results) != 1 or not result.results[0].success:
                raise RuntimeError(f"Aer execution failed: {result.status}")
            checks = _legacy._check_aer_metadata(report["backend_metadata"], "statevector")
            diagnostics["metadata_checks"] = checks
            diagnostics["os_thread_counts_measured"] = False
            if not all(checks.values()):
                raise RuntimeError(f"Aer metadata differs from requested configuration: {checks}")
            dense = np.asarray(result.data(0)[_SAVE_LABEL], dtype=np.complex128)
            if dense.shape != (1 << width,):
                raise ValueError("invalid full statevector shape")
            values = _canonical_sparse(enumerate(dense), width)
        report["sparse_values"] = values
        diagnostics.update(final_support=len(values), output_count=len(values))
        report["status"] = "ok"
    except Exception as exc:
        expected = support_error is not None and isinstance(exc, support_error)
        report["status"] = "support_limit" if expected else "error"
        report["sparse_values"] = None
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "stage": stage,
                           "traceback": None if expected else traceback.format_exc()}
    finally:
        finished = perf_counter()
        report["timings"][stage + "_seconds"] = finished - stage_started
        report["timings"]["total_seconds"] = finished - started
    return report
