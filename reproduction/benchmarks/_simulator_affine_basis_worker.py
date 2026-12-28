"""Isolated affine-basis experiment; prepared and fresh public paths."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ["QDK_PYTHON_TELEMETRY"] = "none"

from benchmarks._affine_basis_adapters import VARIANTS, adapt_program, check_structure
from benchmarks._simulator_joint_grid_worker import tce_invoke, metadata
from benchmarks._simulator_preparation_worker import prepare_reusable, write_row
from benchmarks._simulator_sparse_cases import circuit_from_record
from benchmarks import _simulator_sparse_backends as adapter
from tce.sparse_simulator import prepare_sparse

ENGINES = VARIANTS + ("qdk_sparse",)
SUPPORT = 4096


def error_record(exc):
    return {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}


def base_program(circuit, seed):
    adapter._legacy._validate_inputs(circuit, [], "full_state", SUPPORT, seed)
    working = circuit.copy()
    adapter._gate_rows(working)
    return prepare_sparse(working, mode="hybrid", min_affine_run=4)


def qdk_path(circuit, seed):
    invoke, _, info = prepare_reusable(circuit, "qdk_sparse", seed)
    def wrapped():
        values, execute, extract = invoke()
        return values, execute, extract, None
    return wrapped, info


def prepare_paths(circuit, seed):
    invokes, setup, errors = {}, {}, {}
    try:
        started = perf_counter()
        original = base_program(circuit, seed)
        base_seconds = perf_counter() - started
        baseline = original.run(initial=0, max_support=SUPPORT)
        for name in VARIANTS:
            try:
                if name == VARIANTS[0]:
                    program, extra = original, 0.0
                else:
                    started = perf_counter()
                    program = adapt_program(original, name)
                    extra = perf_counter() - started
                info = check_structure(original, program, name)
                actual = program.run(initial=0, max_support=SUPPORT)
                if (actual.peak_support != baseline.peak_support
                        or list(actual.amplitudes.items()) != list(baseline.amplitudes.items())):
                    raise AssertionError("ordered state or peak support differs")
                invokes[name] = tce_invoke(program)
                setup[name] = {"seconds": base_seconds + extra,
                               "metadata": dict(metadata(original), **info,
                                                base_seconds=base_seconds,
                                                adaptation_seconds=extra,
                                                exact_pair_check=True)}
            except Exception as exc:
                errors[name] = error_record(exc)
    except Exception as exc:
        for name in VARIANTS:
            errors[name] = error_record(exc)
    try:
        started = perf_counter()
        invokes["qdk_sparse"], info = qdk_path(circuit, seed)
        setup["qdk_sparse"] = {"seconds": perf_counter() - started, "metadata": info}
    except Exception as exc:
        errors["qdk_sparse"] = error_record(exc)
    return invokes, setup, errors


def fresh_path(circuit, seed, engine):
    if engine == "qdk_sparse":
        return qdk_path(circuit, seed)
    original = base_program(circuit, seed)
    program = adapt_program(original, engine)
    return tce_invoke(program), None


def measure(circuit, seed, engine, invoke=None):
    started = perf_counter()
    if invoke is None:
        invoke, _ = fresh_path(circuit, seed, engine)
        prepare_seconds = perf_counter() - started
    else:
        prepare_seconds = 0.0
    values, execute, extract, peak = invoke()
    wall = perf_counter() - started
    return {"status": "ok", "error": None, "sparse_values": values,
            "peak_support": peak, "call_seconds": wall,
            "timings": {"prepare_seconds": prepare_seconds, "execute_seconds": execute,
                        "extract_seconds": extract, "total_seconds": prepare_seconds + execute + extract}}


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: _simulator_affine_basis_worker.py REQUEST_JSON DIRECTORY")
    request = json.loads(Path(sys.argv[1]).read_text())
    directory = Path(sys.argv[2])
    engines, mode, seed = tuple(request["engines"]), request["mode"], request["seed"]
    if engines != ENGINES or mode not in ("prepared_public", "fresh_public"):
        raise ValueError("invalid affine study scope")
    # Import both libraries before any timing; setup costs are charged explicitly.
    from qdk import Context
    circuit = circuit_from_record(request["circuit"])
    # Pre-timing exact full-state and structural check, in both scopes.
    invokes, setup, errors = prepare_paths(circuit, seed)
    (directory / "setup.json").write_text(json.dumps(
        {"setup": setup, "errors": errors}, sort_keys=True, allow_nan=False) + "\n")
    if mode == "fresh_public":
        # Do not keep previously prepared programs/contexts alive in fresh mode.
        invokes.clear()
    with (directory / "rows.jsonl").open("x") as stream:
        for index in range(request["warmups"] + request["repeats"]):
            shift = (request["rotation"] + index) % len(engines)
            order = engines[shift:] + engines[:shift]
            for slot, engine in enumerate(order):
                try:
                    if engine in errors:
                        row = {"status": "setup_error", "error": errors[engine]}
                    else:
                        row = measure(circuit, seed, engine, invokes.get(engine))
                except Exception as exc:
                    row = {"status": "error", "error": error_record(exc)}
                row.update(case_id=request["case_id"], mode=mode, engine=engine, index=index,
                           order=slot, measured=index >= request["warmups"])
                write_row(stream, row)
    (directory / "done.json").write_text(json.dumps(
        {"status": "complete", "rows": len(engines) * (request["warmups"] + request["repeats"])}) + "\n")


if __name__ == "__main__":
    main()
