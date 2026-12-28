"""Prepared joint-grid worker; no reference answers in requests."""
from __future__ import annotations

import cProfile
from dataclasses import replace
import json
import os
from pathlib import Path
import pstats
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ["QDK_PYTHON_TELEMETRY"] = "none"

from benchmarks._joint_sparse_kernels import apply_unrolled, prepare_dictionary
from benchmarks._simulator_preparation_worker import prepare_reusable, write_row
from benchmarks._simulator_sparse_cases import circuit_from_record
from benchmarks._simulator_sparse_backends import _canonical_sparse
from tce.sparse_simulator import LocalStep, prepare_sparse

ENGINES = ("tce_hybrid", "tce_hybrid_unrolled", "tce_direct",
           "tce_direct_unrolled", "dictionary", "qdk_sparse")
SUPPORT = 4096


class UnrolledStep(LocalStep):
    __slots__ = ()
    apply = apply_unrolled


def adapt_program(program):
    steps = tuple(UnrolledStep(s.bits, s.mask, s.transitions, s.monomial)
                  if isinstance(s, LocalStep) and s.monomial else s
                  for s in program.steps)
    return replace(program, steps=steps)


def check_structure(original, candidate):
    if replace(candidate, steps=original.steps) != original or len(original.steps) != len(candidate.steps):
        raise AssertionError("program structure changed")
    count = 0
    for a, b in zip(original.steps, candidate.steps):
        if isinstance(a, LocalStep) and a.monomial:
            if (type(b) is not UnrolledStep or b.bits is not a.bits or b.mask != a.mask
                    or b.transitions is not a.transitions or not b.monomial):
                raise AssertionError("local transition changed")
            count += 1
        elif a is not b:
            raise AssertionError("affine or mixing step changed")
    return count


def check_program_pair(original, candidate):
    changed = check_structure(original, candidate)
    a = original.run(initial=0, max_support=SUPPORT)
    b = candidate.run(initial=0, max_support=SUPPORT)
    if a.peak_support != b.peak_support or list(a.amplitudes.items()) != list(b.amplitudes.items()):
        raise AssertionError("different complex state, order or peak support")
    return changed


def metadata(p):
    return {"width": p.width, "gate_count": p.gate_count, "steps": len(p.steps),
            "affine_blocks": p.affine_blocks, "affine_gates": p.affine_gates,
            "phase_terms": p.phase_terms,
            "monomial_local_steps": sum(isinstance(s, LocalStep) and s.monomial for s in p.steps)}


def tce_invoke(program):
    def invoke():
        start = perf_counter()
        result = program.run(initial=0, max_support=SUPPORT)
        after_run = perf_counter()
        values = _canonical_sparse(result.amplitudes.items(), program.width)
        after_extract = perf_counter()
        return values, after_run - start, after_extract - after_run, result.peak_support
    return invoke


def dictionary_invoke(program):
    def invoke():
        start = perf_counter()
        state, peak = program.run(max_support=SUPPORT)
        after_run = perf_counter()
        values = _canonical_sparse(state.items(), program.width)
        after_extract = perf_counter()
        return values, after_run - start, after_extract - after_run, peak
    return invoke


def prepare(request):
    circuit = circuit_from_record(request["circuit"])
    engines = request["engines"]
    invokes, setup, errors = {}, {}, {}
    for mode in ("hybrid", "direct"):
        name = "tce_" + mode
        variant = name + "_unrolled"
        selected = [e for e in (name, variant) if e in engines]
        if not selected:
            continue
        try:
            started = perf_counter()
            original = prepare_sparse(circuit, mode=mode, min_affine_run=4)
            common = perf_counter() - started
            info = metadata(original)
            if name in selected:
                invokes[name] = tce_invoke(original)
                setup[name] = {"seconds": common, "metadata": info}
            if variant in selected:
                started = perf_counter()
                candidate = adapt_program(original)
                extra = perf_counter() - started
                changed = check_program_pair(original, candidate)
                invokes[variant] = tce_invoke(candidate)
                setup[variant] = {"seconds": common + extra,
                                  "metadata": dict(info, adaptation_seconds=extra,
                                                   exact_pair_check=True, replaced_steps=changed)}
        except Exception as exc:
            for e in selected:
                errors[e] = {"type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc()}
    for engine in ("dictionary", "qdk_sparse"):
        if engine not in engines:
            continue
        try:
            if engine == "dictionary":
                started = perf_counter()
                program = prepare_dictionary(request["circuit"])
                seconds = perf_counter() - started
                invokes[engine] = dictionary_invoke(program)
                info = {"width": program.width, "gate_count": len(program.gates),
                        "prepared_path": "explicit_dictionary_gate_masks_and_coefficients"}
            else:
                qdk_invoke, seconds, info = prepare_reusable(circuit, engine, request["seed"])
                def invoke():
                    values, execute, extract = qdk_invoke()
                    return values, execute, extract, None
                invokes[engine] = invoke
            setup[engine] = {"seconds": seconds, "metadata": info}
        except Exception as exc:
            errors[engine] = {"type": type(exc).__name__, "message": str(exc),
                              "traceback": traceback.format_exc()}
    return invokes, setup, errors


def measure(invoke):
    started = perf_counter()
    values, execute, extract, peak = invoke()
    wall = perf_counter() - started
    return {"status": "ok", "error": None, "sparse_values": values,
            "peak_support": peak, "call_seconds": wall,
            "timings": {"prepare_seconds": 0.0, "execute_seconds": execute,
                        "extract_seconds": extract, "total_seconds": execute + extract}}


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    directory = Path(sys.argv[2])
    engines = tuple(request["engines"])
    mode = request["mode"]
    if ((mode == "prepared_public" and engines != ENGINES)
            or (mode == "profile" and engines != ("tce_hybrid",))
            or mode not in ("prepared_public", "profile")):
        raise ValueError("invalid worker scope")
    invokes, setup, errors = prepare(request)
    (directory / "setup.json").write_text(json.dumps(
        {"setup": setup, "errors": errors}, sort_keys=True, allow_nan=False) + "\n")
    profiles = {e: cProfile.Profile() for e in engines} if mode == "profile" else {}
    with (directory / "rows.jsonl").open("x") as stream:
        for i in range(request["warmups"] + request["repeats"]):
            shift = (request["rotation"] + i) % len(engines)
            order = engines[shift:] + engines[:shift]
            measured = i >= request["warmups"]
            for slot, engine in enumerate(order):
                try:
                    if engine in errors:
                        row = {"status": "setup_error", "error": errors[engine]}
                    else:
                        profile = profiles.get(engine) if measured else None
                        if profile is not None:
                            profile.enable()
                        try:
                            row = measure(invokes[engine])
                        finally:
                            if profile is not None:
                                profile.disable()
                except Exception as exc:
                    row = {"status": "error", "error": {"type": type(exc).__name__,
                           "message": str(exc), "traceback": traceback.format_exc()}}
                row.update(case_id=request["case_id"], mode=mode, engine=engine,
                           index=i, order=slot, measured=measured)
                write_row(stream, row)
    for engine, profile in profiles.items():
        records = [{"file": key[0], "line": key[1], "function": key[2],
                    "primitive_calls": val[0], "calls": val[1],
                    "self_seconds": val[2], "cumulative_seconds": val[3]}
                   for key, val in pstats.Stats(profile).stats.items()]
        (directory / (engine + ".profile.json")).write_text(json.dumps(
            {"engine": engine, "case_id": request["case_id"],
             "profiled_calls": request["repeats"], "functions": records},
            sort_keys=True, allow_nan=False) + "\n")
    (directory / "done.json").write_text(json.dumps(
        {"status": "complete", "rows": len(engines) * (request["warmups"] + request["repeats"])}) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: _simulator_joint_grid_worker.py REQUEST_JSON DIRECTORY")
    main()
