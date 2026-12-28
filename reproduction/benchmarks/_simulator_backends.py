"""One-shot adapters for the frozen external simulator comparison.

Engine-specific imports happen before the core timer and only for the selected
engine.  The caller's fresh-process wall time and RSS include those imports.
Core time includes validation, backend construction, circuit copying, optional
level-zero translation, save instructions, completed execution and extraction
of the requested complex values.  It does not include JSON encoding by callers.

``full_state`` always returns all 2**width amplitudes in ascending basis order;
``amplitudes`` returns only the supplied indices, preserving order and repeats.
Neither path receives an expected state or performs a reference simulation.
Diagnostic gate counts describe the Python circuits before save instructions
and before Aer performs its own internal optimizations.

Aer retains its irrelevant-qubit elimination and fusion defaults.  User-facing
amplitude/snapshot thresholds and the MPS truncation threshold are zero, with
no explicit MPS bond cap.  This does not eliminate numerical SVD cleanup or
make floating-point MPS simulation mathematically exact.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Integral
from time import perf_counter
import traceback
from typing import Any, Literal

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Barrier, Gate


Engine = Literal["tce_hybrid", "tce_direct", "aer_mps", "aer_statevector"]
OutputKind = Literal["full_state", "amplitudes"]
_SAVE_LABEL = "comparison_output"
_TCE_ENGINES = ("tce_hybrid", "tce_direct")
_AER_ENGINES = ("aer_mps", "aer_statevector")


def _json_value(value: Any) -> Any:
    """Keep backend metadata JSON-compatible without including result data."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("nonfinite backend metadata")
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    raise TypeError(f"unsupported backend metadata type: {type(value).__name__}")


def _validate_inputs(circuit: QuantumCircuit, queries: list[int],
                     output_kind: OutputKind, max_support: int, seed: int) -> None:
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit")
    if (circuit.num_qubits < 1 or circuit.num_clbits or circuit.parameters
            or circuit.layout is not None):
        raise ValueError("requires a bound logical circuit without classical bits or layout")
    if not math.isfinite(float(circuit.global_phase)):
        raise ValueError("nonfinite global phase")
    for instruction in circuit.data:
        if instruction.clbits or not isinstance(instruction.operation, (Gate, Barrier)):
            raise ValueError("only unitary gates and barriers are supported")
    if output_kind not in ("full_state", "amplitudes"):
        raise ValueError("unknown output kind")
    if not isinstance(queries, list):
        raise TypeError("queries must be a list of basis indices")
    if output_kind == "amplitudes" and not queries:
        raise ValueError("amplitude queries must be nonempty")
    if any(isinstance(index, bool) or not isinstance(index, Integral)
           or not 0 <= index < (1 << circuit.num_qubits) for index in queries):
        raise ValueError("query index outside circuit width or not an integer")
    if isinstance(max_support, bool) or not isinstance(max_support, Integral) or max_support < 1:
        raise ValueError("max_support must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < (1 << 32):
        raise ValueError("seed must be an integer in [0, 2**32)")


def _gate_counts(circuit: QuantumCircuit) -> dict[str, int]:
    return {str(name): int(count) for name, count in sorted(circuit.count_ops().items())}


def _aer_options(engine: Engine, seed: int) -> dict[str, Any]:
    options = {
        "device": "CPU", "precision": "double", "shots": 1,
        "seed_simulator": int(seed), "max_parallel_threads": 1,
        "max_parallel_experiments": 1, "max_parallel_shots": 1,
        "enable_truncation": True, "fusion_enable": True,
        "zero_threshold": 0.0, "chop_threshold": 0.0,
        "mps_omp_threads": 1, "mps_log_data": False,
    }
    if engine == "aer_mps":
        options.update(matrix_product_state_truncation_threshold=0.0,
                       matrix_product_state_max_bond_dimension=None)
    else:
        options["max_memory_mb"] = 1024
    return options


def _check_aer_metadata(metadata: dict[str, Any], method: str) -> dict[str, bool]:
    """Check reported configuration; this is not an OS thread measurement."""
    experiment, result = metadata["experiment"], metadata["result"]
    checks = {
        "method": experiment.get("method") == method,
        "device": experiment.get("device") == "CPU",
        "ideal_noise": experiment.get("noise") == "ideal",
        "parallel_state_update": experiment.get("parallel_state_update") == 1,
        "parallel_shots": experiment.get("parallel_shots") == 1,
        "parallel_experiments": result.get("parallel_experiments") == 1,
    }
    if method == "matrix_product_state":
        checks["mps_user_truncation_threshold"] = (
            experiment.get("matrix_product_state_truncation_threshold") == 0.0)
        # Aer 0.18.4 reports its uint64 sentinel for the Python option None.
        checks["mps_unbounded_bond_option"] = (
            experiment.get("matrix_product_state_max_bond_dimension") == (1 << 64) - 1)
    return checks


def measure_backend(circuit: QuantumCircuit, queries: list[int],
                    output_kind: OutputKind, engine: Engine, *,
                    max_support: int = 4096, seed: int = 221) -> dict[str, Any]:
    """Measure one preparation/execution/extraction with no warm-program reuse.

    Status is ``ok``, expected ``support_limit``, or ``error``.  Failures have
    ``amplitude_values=None`` and an error type/message/stage; unexpected errors
    also retain a traceback.  A support-limit result is not a speed measurement
    for successfully computing the requested state.
    """
    report: dict[str, Any] = {
        "engine": engine, "output_kind": output_kind, "status": "error",
        "amplitude_values": None,
        "timings": {name: 0.0 for name in
                    ("prepare_seconds", "execute_seconds", "extract_seconds", "total_seconds")},
        "diagnostics": {}, "backend_options": {}, "backend_metadata": {},
        "error": None,
    }
    import_started = perf_counter()
    support_error = None
    try:
        if engine in _TCE_ENGINES:
            from tce.sparse_simulator import SupportLimitExceeded, prepare_sparse
            support_error = SupportLimitExceeded
        elif engine in _AER_ENGINES:
            from qiskit_aer import AerSimulator
            from qiskit_aer.library import SaveAmplitudes, SaveStatevector
        else:
            raise ValueError("unknown simulation engine")
    except Exception as exc:
        report["diagnostics"]["engine_import_seconds"] = perf_counter() - import_started
        report["error"] = {"type": type(exc).__name__, "message": str(exc),
                           "stage": "import", "traceback": traceback.format_exc()}
        return report
    report["diagnostics"]["engine_import_seconds"] = perf_counter() - import_started

    started = stage_started = perf_counter()
    stage = "prepare"
    try:
        _validate_inputs(circuit, queries, output_kind, max_support, seed)
        width = circuit.num_qubits
        indices = [int(index) for index in queries]
        working = circuit.copy()
        diagnostics = report["diagnostics"]
        diagnostics.update(width=width, requested_query_count=len(indices),
                           input_gate_counts=_gate_counts(circuit), transpiled=False,
                           initial_state="all_zero", output_order=("ascending_basis" if
                           output_kind == "full_state" else "requested_indices"))
        if engine in _TCE_ENGINES:
            mode = "hybrid" if engine == "tce_hybrid" else "direct"
            report["backend_options"] = {"mode": mode, "max_support": int(max_support),
                                         "min_affine_run": 4, "amplitude_pruning": False}
            program = prepare_sparse(working, mode=mode, min_affine_run=4)
            diagnostics.update(executed_gate_counts=_gate_counts(working),
                               instruction_identity_preserved=working == circuit,
                               steps=len(program.steps), gate_count=program.gate_count,
                               affine_blocks=program.affine_blocks,
                               affine_gates=program.affine_gates, phase_terms=program.phase_terms)
        else:
            method = "matrix_product_state" if engine == "aer_mps" else "statevector"
            backend = AerSimulator(method=method)
            options = _aer_options(engine, seed)
            option_names = sorted(set(options) | {"method", "fusion_max_qubit", "fusion_threshold"})
            diagnostics["backend_option_defaults"] = _json_value(
                {name: getattr(backend.options, name) for name in option_names})
            backend.set_options(**options)
            report["backend_options"] = _json_value(
                {name: getattr(backend.options, name) for name in option_names})
            if any(getattr(backend.options, name) != value for name, value in options.items()):
                raise RuntimeError("Aer did not retain requested options")
            basis = set(backend.configuration().basis_gates) | {"barrier"}
            unsupported = sorted(set(working.count_ops()) - basis)
            diagnostics["unsupported_input_gates"] = unsupported
            if unsupported:
                working = transpile(working, backend=backend, optimization_level=0,
                                    seed_transpiler=int(seed))
                diagnostics["transpiled"] = True
                if working.num_qubits != width or (working.layout is not None and
                        working.layout.final_index_layout() != list(range(width))):
                    raise ValueError("translation changed output wire ordering or width")
            diagnostics["executed_gate_counts"] = _gate_counts(working)
            diagnostics["instruction_identity_preserved"] = working == circuit
            if output_kind == "full_state":
                working.append(SaveStatevector(width, label=_SAVE_LABEL), range(width))
            else:
                working.append(SaveAmplitudes(width, indices, label=_SAVE_LABEL), range(width))
            diagnostics["save_instruction"] = working.data[-1].operation.name

        now = perf_counter()
        report["timings"]["prepare_seconds"] = now - stage_started
        stage, stage_started = "execute", now
        if engine in _TCE_ENGINES:
            result = program.run(initial=0, max_support=int(max_support))
        else:
            result = backend.run(working).result()

        now = perf_counter()
        report["timings"]["execute_seconds"] = now - stage_started
        stage, stage_started = "extract", now
        if engine in _TCE_ENGINES:
            diagnostics.update(peak_support=result.peak_support,
                               final_support=len(result.amplitudes))
            if output_kind == "full_state":
                values = np.zeros(1 << width, dtype=np.complex128)
                for index, amplitude in result.amplitudes.items():
                    values[index] = amplitude
            else:
                values = np.array([result.amplitudes.get(index, 0j) for index in indices],
                                  dtype=np.complex128)
        else:
            report["backend_metadata"] = _json_value({
                "result": result.metadata,
                "experiment": result.results[0].metadata if result.results else {},
            })
            if not result.success or len(result.results) != 1 or not result.results[0].success:
                raise RuntimeError(f"Aer execution failed: {result.status}")
            checks = _check_aer_metadata(report["backend_metadata"], method)
            diagnostics["metadata_checks"] = checks
            diagnostics["os_thread_counts_measured"] = False
            if not all(checks.values()):
                raise RuntimeError(f"Aer metadata differs from requested configuration: {checks}")
            values = np.asarray(result.data(0)[_SAVE_LABEL], dtype=np.complex128)

        expected_length = (1 << width) if output_kind == "full_state" else len(indices)
        if values.shape != (expected_length,) or not np.isfinite(values).all():
            raise ValueError("backend returned invalid amplitude output")
        report["amplitude_values"] = [[float(value.real), float(value.imag)] for value in values]
        diagnostics["output_count"] = len(values)
        report["status"] = "ok"
    except Exception as exc:
        expected = support_error is not None and isinstance(exc, support_error)
        report["status"] = "support_limit" if expected else "error"
        report["amplitude_values"] = None
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "stage": stage,
                           "traceback": None if expected else traceback.format_exc()}
    finally:
        finished = perf_counter()
        report["timings"][stage + "_seconds"] = finished - stage_started
        report["timings"]["total_seconds"] = finished - started
    return report
