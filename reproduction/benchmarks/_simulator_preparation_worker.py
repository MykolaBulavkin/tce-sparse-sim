"""Isolated warm and prepared full-sparse-state diagnostic worker.

References are deliberately absent from worker requests. No engine is changed.
All three methods share the warmed process; RSS is therefore not per engine.
"""
from __future__ import annotations

import cProfile
import json
import math
import os
from pathlib import Path
import pstats
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ["QDK_PYTHON_TELEMETRY"] = "none"

ENGINES = ("tce_hybrid", "tce_direct", "qdk_sparse")
SUPPORT = 4096


def prepare_reusable(circuit, engine, seed):
    """Return a reusable public-path invocation and its one-time setup time.

    QDK Context.run creates an independent simulator for each shot. A
    compiled callable allocates its own register, dumps the full state before
    reset, and releases the register. The timed call includes all of that.
    The gate data are fixed, but public argument marshaling remains timed.
    This is not a native-kernel-only comparison.
    """
    from benchmarks import _simulator_sparse_backends as adapter
    from tce.sparse_simulator import prepare_sparse
    from qdk import Context, qsharp

    started = perf_counter()
    adapter._legacy._validate_inputs(circuit, [], "full_state", SUPPORT, seed)
    working = circuit.copy()
    rows = adapter._gate_rows(working)
    width = working.num_qubits
    phase = float(working.global_phase)
    metadata = {"width": width, "gate_count": len(rows)}
    if engine in ("tce_hybrid", "tce_direct"):
        program = prepare_sparse(working, mode=engine.removeprefix("tce_"), min_affine_run=4)
        metadata.update(steps=len(program.steps), affine_blocks=program.affine_blocks,
                        affine_gates=program.affine_gates, phase_terms=program.phase_terms,
                        prepared_path="immutable_sparse_program_new_zero_state")
        def invoke():
            start = perf_counter()
            result = program.run(initial=0, max_support=SUPPORT)
            after_run = perf_counter()
            values = adapter._canonical_sparse(result.amplitudes.items(), width)
            after_extract = perf_counter()
            return values, after_run - start, after_extract - after_run
    elif engine == "qdk_sparse":
        # Reuse the exact gate-dispatch body from the measured V1 adapter.
        action = adapter.QDK_ACTION_SOURCE.strip()
        if not action.endswith("\naction"):
            raise ValueError("unexpected pinned QDK dispatcher source")
        body = action.removesuffix("\naction")
        source = (
            "operation DiagnosticPrepared(gateRows : (Int, Int, Int, Int, Double)[], "
            "globalAngle : Double, width : Int) : Unit {\n"
            "use qs = Qubit[width];\n" + body +
            "\naction(gateRows, globalAngle);\n"
            "Std.Diagnostics.DumpMachine();\n"
            "ResetAll(qs);\n}\n"
        )
        context = Context(target_profile=qsharp.TargetProfile.Unrestricted)
        context.eval(source)
        callable_ = context.code.DiagnosticPrepared
        metadata.update(
            prepared_path="qdk_context_run_compiled_callable_fresh_simulator",
            independent_simulator_per_call=True,
            reset_after_dump_included=True,
            dispatcher_source=source,
            native_kernel_only=False,
        )
        def invoke():
            start = perf_counter()
            shots = context.run(callable_, 1, rows, phase, width,
                                save_events=True, seed=int(seed), type="sparse")
            if len(shots) != 1 or not isinstance(shots[0], dict):
                raise RuntimeError("unexpected QDK shot result")
            shot = shots[0]
            if shot.get("result") is not None or len(shot.get("dumps", [])) != 1:
                raise RuntimeError("QDK run must return Unit and one state dump")
            dump = shot["dumps"][0]
            if dump.qubit_count != width:
                raise RuntimeError("prepared QDK output width differs")
            after_run = perf_counter()
            values = adapter._canonical_sparse(
                ((index, dump[index]) for index in dump), width, reverse_bits=True)
            after_extract = perf_counter()
            return values, after_run - start, after_extract - after_run
    else:
        raise ValueError("unknown prepared engine")
    return invoke, perf_counter() - started, metadata


def warm_call(circuit, engine, seed):
    from benchmarks._simulator_sparse_backends import measure_backend
    started = perf_counter()
    result = measure_backend(circuit, engine, max_support=SUPPORT, seed=seed)
    wall = perf_counter() - started
    return {"status": result["status"], "error": result["error"],
            "sparse_values": result["sparse_values"], "timings": result["timings"],
            "call_seconds": wall, "diagnostics": result["diagnostics"],
            "backend_options": result["backend_options"],
            "backend_metadata": result["backend_metadata"]}


def prepared_call(invoke):
    start = perf_counter()
    values, execute, extract = invoke()
    wall = perf_counter() - start
    return {"status": "ok", "error": None, "sparse_values": values,
            "timings": {"prepare_seconds": 0.0, "execute_seconds": execute,
                        "extract_seconds": extract, "total_seconds": execute + extract},
            "call_seconds": wall}


def write_row(stream, row):
    stream.write(json.dumps(row, sort_keys=True, allow_nan=False,
                            separators=(",", ":")) + "\n")
    stream.flush()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: _simulator_preparation_worker.py REQUEST_JSON DIRECTORY")
    request = json.loads(Path(sys.argv[1]).read_text())
    directory = Path(sys.argv[2])
    from benchmarks._simulator_sparse_cases import circuit_from_record
    # Load all competitors before any warm-up. Do not compare RSS by engine
    # because this process intentionally loads both TCE and QDK.
    from benchmarks import _simulator_sparse_backends
    from tce.sparse_simulator import prepare_sparse
    from qdk import Context
    circuit = circuit_from_record(request["circuit"])
    mode = request["mode"]
    seed = request["seed"]
    engines = tuple(request["engines"])
    if not engines or any(e not in ENGINES for e in engines):
        raise ValueError("invalid engine sequence")
    if len(set(engines)) != len(engines):
        raise ValueError("duplicate engine")
    setup = {}
    prepared = {}
    setup_errors = {}
    if mode == "prepared_public":
        for engine in engines:
            try:
                invoke, seconds, metadata = prepare_reusable(circuit, engine, seed)
                prepared[engine] = invoke
                setup[engine] = {"seconds": seconds, "metadata": metadata}
            except Exception as exc:
                setup_errors[engine] = {"type": type(exc).__name__,
                                        "message": str(exc),
                                        "traceback": traceback.format_exc()}
    elif mode not in ("warm_one_shot", "profile"):
        raise ValueError("invalid diagnostic mode")
    (directory / "setup.json").write_text(json.dumps(
        {"setup": setup, "errors": setup_errors}, sort_keys=True, allow_nan=False) + "\n")
    profiler = {engine: cProfile.Profile() for engine in engines} if mode == "profile" else {}
    with (directory / "rows.jsonl").open("x") as stream:
        for index in range(request["warmups"] + request["repeats"]):
            measured = index >= request["warmups"]
            shift = (request["rotation"] + index) % len(engines)
            order = engines[shift:] + engines[:shift]
            for slot, engine in enumerate(order):
                # Garbage collection is never forced inside timed sections.
                # Collection behavior is left at normal Python defaults.
                try:
                    if engine in setup_errors:
                        row = {"status": "setup_error", "error": setup_errors[engine]}
                    elif mode == "prepared_public":
                        row = prepared_call(prepared[engine])
                    else:
                        if mode == "profile" and measured:
                            profiler[engine].enable()
                        try:
                            row = warm_call(circuit, engine, seed)
                        finally:
                            if mode == "profile" and measured:
                                profiler[engine].disable()
                except Exception as exc:
                    row = {"status": "error", "error": {"type": type(exc).__name__,
                           "message": str(exc), "traceback": traceback.format_exc()}}
                row.update(engine=engine, index=index, order=slot, measured=measured,
                           mode=mode, case_id=request["case_id"])
                write_row(stream, row)
    if profiler:
        for engine, profile in profiler.items():
            stats = pstats.Stats(profile)
            records = [{"file": key[0], "line": key[1], "function": key[2],
                        "primitive_calls": value[0], "calls": value[1],
                        "self_seconds": value[2], "cumulative_seconds": value[3]}
                       for key, value in stats.stats.items()]
            (directory / (engine + ".profile.json")).write_text(json.dumps(
                {"engine": engine, "case_id": request["case_id"],
                 "profiled_calls": request["repeats"], "functions": records},
                sort_keys=True, allow_nan=False) + "\n")
    (directory / "done.json").write_text(json.dumps(
        {"status": "complete", "rows": len(engines) *
         (request["warmups"] + request["repeats"])}, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
