"""Isolated final cell, with exact candidate identities and shared timing scopes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from benchmarks._simulator_final_protocol import (AUTO_THRESHOLD, THREAD_ENV, TCE_CAP,
                                                   WORKSPACE_LIMIT)
for name, value in THREAD_ENV.items():
    if os.environ.get(name) != value:
        raise RuntimeError("thread environment mismatch: " + name)
os.environ["QDK_PYTHON_TELEMETRY"] = "none"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
from qdk import Context
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveStatevector
from benchmarks import _affine_basis_adapters as affine
from benchmarks import _simulator_joint_grid_worker as local
from benchmarks import _simulator_sparse_backends as adapter
from benchmarks._simulator_affine_basis_worker import base_program, qdk_path
from benchmarks._simulator_preparation_worker import write_row
from benchmarks._batch_comparison_adapters import vector_path, check_vector_structure
from benchmarks._claude_array_adapters import array_path, check_array_structure
from benchmarks._claude_auto_program import AutoProgram, DEFAULT_THRESHOLD
from benchmarks._joint_sparse_kernels import prepare_dictionary
from benchmarks._simulator_sparse_cases import circuit_from_record
from tce.algebraic_ir import AffinePhase
from tce.sparse_simulator import prepare_sparse, SupportLimitExceeded

STANDALONE = ("dictionary", "qdk_sparse", "aer_statevector")
ARRAY_ENGINES = ("tce_vectorized", "tce_array", "tce_auto")


class WorkspaceLimit(ValueError):
    pass


def workspace(program):
    return 32 * TCE_CAP * max([max(s.width, len(s.terms))
                               for s in program.steps if isinstance(s, AffinePhase)] or [0])


def original_for(circuit, seed, mode):
    if mode == "hybrid":
        return base_program(circuit, seed)
    adapter._legacy._validate_inputs(circuit, [], "full_state", TCE_CAP, seed)
    working = circuit.copy()
    adapter._gate_rows(working)
    return prepare_sparse(working, mode="direct", min_affine_run=4)


def invoke_mapping(program, width):
    def invoke():
        start = perf_counter()
        state, peak = program.run(max_support=TCE_CAP)
        after = perf_counter()
        values = adapter._canonical_sparse(state.items(), width)
        return values, after - start, perf_counter() - after, peak
    return invoke


def variant(program, engine):
    guard = workspace(program)
    info = dict(local.metadata(program), workspace_guard_bytes=guard, execution_path=engine)
    if engine in affine.VARIANTS:
        candidate = affine.adapt_program(program, engine)
        return local.tce_invoke(candidate), info, candidate
    if engine.endswith("_unrolled"):
        candidate = local.adapt_program(program)
        return local.tce_invoke(candidate), info, candidate
    if engine == "tce_direct":
        return local.tce_invoke(program), info, program
    if engine == "tce_auto" and guard > WORKSPACE_LIMIT:
        info.update(execution_path="scalar_workspace_fallback", threshold=AUTO_THRESHOLD)
        return local.tce_invoke(program), info, program
    if engine in ARRAY_ENGINES and guard > WORKSPACE_LIMIT:
        raise WorkspaceLimit(str(guard))
    if engine == "tce_vectorized":
        if program.width > 64:
            raise ValueError("ineligible uint64 vector path")
        invoke, extra, candidate = vector_path(program)
    elif engine == "tce_array":
        invoke, extra, candidate = array_path(program, support=TCE_CAP)
    elif engine == "tce_auto":
        if DEFAULT_THRESHOLD != AUTO_THRESHOLD:
            raise ValueError("frozen threshold changed")
        candidate = AutoProgram(program, threshold=AUTO_THRESHOLD)
        invoke = invoke_mapping(candidate, program.width)
        extra = {"threshold": AUTO_THRESHOLD, "words": (program.width + 63) // 64}
    else:
        raise ValueError("unknown engine")
    info.update(extra)
    return invoke, info, candidate


def verify_structure(original, engine, path):
    _, info, candidate = path
    if engine in affine.VARIANTS:
        affine.check_structure(original, candidate, engine)
    elif engine.endswith("_unrolled"):
        local.check_structure(original, candidate)
    elif engine == "tce_vectorized":
        check_vector_structure(original, candidate)
    elif engine == "tce_array":
        check_array_structure(original, candidate)
    elif engine == "tce_auto" and info["execution_path"] != "scalar_workspace_fallback":
        if (candidate.threshold != AUTO_THRESHOLD or candidate.width != original.width
                or candidate.global_phase != original.global_phase
                or candidate.scalar_steps is not original.steps
                or len(candidate.array_steps) != len(original.steps)):
            raise AssertionError("auto program structure differs")
    info["structure_checked"] = True


def scalar_pair(original, candidate):
    """Untimed setup comparison preserves order and peak, also expected cap errors."""
    def run(program):
        try:
            result = program.run(initial=0, max_support=TCE_CAP)
        except SupportLimitExceeded:
            return None
        return list(result.amplitudes.items()), result.peak_support
    a, b = run(original), run(candidate)
    if a != b:
        raise AssertionError("ordered scalar setup pair differs")
    return "support_limit" if a is None else "exact"


def standalone(circuit, record, seed, engine):
    if engine == "dictionary":
        program = prepare_dictionary(record)
        return invoke_mapping(program, program.width), {"execution_path": engine}, program
    if engine == "qdk_sparse":
        invoke, info = qdk_path(circuit, seed)
        return invoke, dict(info, execution_path=engine), None
    if engine != "aer_statevector" or circuit.num_qubits > 12:
        raise ValueError("ineligible dense control")
    width = circuit.num_qubits
    working = circuit.copy()
    backend = AerSimulator(method="statevector")
    options = adapter._legacy._aer_options("aer_statevector", seed)
    backend.set_options(**options)
    if any(getattr(backend.options, k) != v for k, v in options.items()):
        raise ValueError("Aer options differ")
    working.append(SaveStatevector(width, label="final_state"), range(width))

    def invoke():
        started = perf_counter()
        result = backend.run(working).result()
        after = perf_counter()
        if not result.success or not result.results[0].success:
            raise RuntimeError("Aer execution failed")
        checks = adapter._legacy._check_aer_metadata(
            adapter._legacy._json_value({"result": result.metadata,
                                         "experiment": result.results[0].metadata}), "statevector")
        if not all(checks.values()):
            raise ValueError("Aer result metadata differs")
        dense = np.asarray(result.data(0)["final_state"], dtype=np.complex128)
        if dense.shape != (1 << width,):
            raise ValueError("dense state shape differs")
        values = adapter._canonical_sparse(enumerate(dense), width)
        return values, after - started, perf_counter() - after, None
    return invoke, {"execution_path": engine,
                    "requested_options": adapter._legacy._json_value(options)}, None


def describe_error(exc, engine):
    status = ("workspace_limit" if isinstance(exc, WorkspaceLimit)
              else "support_limit" if isinstance(exc, SupportLimitExceeded)
              or (engine == "dictionary" and type(exc) is ValueError
                  and str(exc) == "dictionary support limit exceeded") else "error")
    return {"status": status, "type": type(exc).__name__, "message": str(exc),
            "traceback": traceback.format_exc() if status == "error" else None}


def prepare_all(circuit, record, seed, engines):
    originals, paths, setup, errors = {}, {}, {}, {}
    for engine in engines:
        try:
            if engine in STANDALONE:
                t = perf_counter()
                path = standalone(circuit, record, seed, engine)
                seconds = perf_counter() - t
            else:
                mode = "direct" if engine.startswith("tce_direct") else "hybrid"
                if mode not in originals:
                    t = perf_counter()
                    p = original_for(circuit, seed, mode)
                    originals[mode] = p, perf_counter() - t
                original, common = originals[mode]
                t = perf_counter()
                path = variant(original, engine)
                seconds = common + perf_counter() - t
                verify_structure(original, engine, path)
                if engine not in ARRAY_ENGINES:
                    path[1]["ordered_pair_check"] = scalar_pair(original, path[2])
            paths[engine] = path
            setup[engine] = {"seconds": seconds, "metadata": path[1]}
        except Exception as exc:
            errors[engine] = describe_error(exc, engine)
    return paths, {"setup": setup, "errors": errors}


def fresh_path(circuit, record, seed, engine):
    if engine in STANDALONE:
        return standalone(circuit, record, seed, engine)
    mode = "direct" if engine.startswith("tce_direct") else "hybrid"
    return variant(original_for(circuit, seed, mode), engine)


def measure(circuit, record, seed, engine, path):
    start = perf_counter()
    if path is None:
        path = fresh_path(circuit, record, seed, engine)
        prepare = perf_counter() - start
    else:
        prepare = 0.0
    invoke, info, program = path
    values, execute, extract, peak = invoke()
    wall = perf_counter() - start
    return {"status": "ok", "error": None, "sparse_values": values, "peak_support": peak,
            "execution_path": info["execution_path"],
            "array_steps_used": (getattr(program, "last_array_steps", 0) if engine == "tce_auto" else None),
            "call_seconds": wall, "timings": {"prepare_seconds": prepare,
                "execute_seconds": execute, "extract_seconds": extract,
                "total_seconds": prepare + execute + extract}}


def pools():
    result = threadpool_info()
    if not result or any(p.get("num_threads") != 1 for p in result):
        raise RuntimeError("detected BLAS/OpenMP pool is not single-threaded")
    return result


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    directory = Path(sys.argv[2])
    engines, mode, seed = request["engines"], request["mode"], request["seed"]
    record = request["circuit"]
    circuit = circuit_from_record(record)
    if mode not in ("prepared_public", "fresh_public"):
        raise ValueError("invalid timing scope")
    with threadpool_limits(limits=1):
        before = pools()
        paths, setup = prepare_all(circuit, record, seed, engines)
        (directory / "setup.json").write_text(json.dumps(setup, sort_keys=True, allow_nan=False) + "\n")
        if mode == "fresh_public":
            paths.clear()
        with (directory / "rows.jsonl").open("x") as stream:
            for i in range(request["warmups"] + request["repeats"]):
                shift = (request["rotation"] + i) % len(engines)
                for slot, engine in enumerate(engines[shift:] + engines[:shift]):
                    try:
                        error = setup["errors"].get(engine)
                        if error:
                            row = {"status": error["status"], "error": error}
                        else:
                            row = measure(circuit, record, seed, engine, paths.get(engine))
                    except Exception as exc:
                        error = describe_error(exc, engine)
                        row = {"status": error["status"], "error": error}
                    row.update(case_id=request["case_id"], mode=mode, engine=engine,
                               index=i, order=slot, measured=i >= request["warmups"])
                    write_row(stream, row)
        after = pools()
        (directory / "threads.json").write_text(json.dumps(
            {"before": before, "after": after, "environment": {k: os.environ[k] for k in THREAD_ENV}},
            sort_keys=True, allow_nan=False) + "\n")
    (directory / "done.json").write_text(json.dumps(
        {"status": "complete", "rows": len(engines) * (request["warmups"] + request["repeats"])}) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: _simulator_final_worker.py REQUEST_JSON DIRECTORY")
    main()
