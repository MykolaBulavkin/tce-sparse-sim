"""Bounded diagnostic of warm one-shot and prepared public API costs.

Retained sparse V1 fresh inputs are now diagnostic (not fresh holdout) cases.
No optimization, new speed gate, or production change. Numerical preflight
is mandatory because the prepared QDK path differs from sparse V1.
"""
from __future__ import annotations

import argparse
import cmath
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from benchmarks.simulator_external import THREAD_ENV, collect_source, _sample_rss
from benchmarks.simulator_sparse import environment_info, accuracy_metrics

INPUT_PATH = "research/simulator_sparse_v1/inputs.json.gz"
INPUT_HASH = "b216f57822d28ef50ea75dd60fff975c6a14a00ca6f10de563de7b77e3711e67"
STUDY = "tce-simulator-preparation-diagnostic-v1"
ENGINES = ("tce_hybrid", "tce_direct", "qdk_sparse")
MODES = ("warm_one_shot", "prepared_public")
WARMUPS = 5
REPEATS = 25
PROFILE_REPEATS = 3
CHILD_SECONDS = 120.0
STUDY_SECONDS = 1800.0
RSS_LIMIT = 1024 ** 3
FRESH_IDS = (
    "nonrepeated_monomial_n64_seed104729",
    "nonrepeated_monomial_n64_seed130363",
    "fragmented_monomial_n64_seed155921",
    "fragmented_monomial_n64_seed181081",
    "bounded_interference_n64_seed207073",
    "bounded_interference_n64_seed233021",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open("xb") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2,
                                allow_nan=False).encode() + b"\n")


def load_cases(root=ROOT):
    """No fresh seed search or performance-dependent input selection."""
    data = (root / INPUT_PATH).read_bytes()
    if digest(data) != INPUT_HASH:
        raise ValueError("frozen sparse V1 input SHA-256 differs")
    doc = json.loads(gzip.decompress(data))
    if doc["study"] != "tce-simulator-sparse-v1":
        raise ValueError("wrong retained study")
    by_id = {case["case_id"]: case for case in doc["cases"]}
    cases = [by_id[key] for key in FRESH_IDS]
    if any(c["role"] != "fresh" or c["width"] != 64 for c in cases):
        raise ValueError("unexpected retained diagnostic inputs")
    anchor = cases[0]
    prefix = anchor["operations"][:6]
    if any(op["name"] != "ry" or op["wires"] != [wire] or len(op["params"]) != 1
           for wire, op in enumerate(prefix)) or len(prefix) != 6:
        raise ValueError("unexpected preparation prefix")
    phase = anchor["global_phase"]
    reference = []
    for index in range(64):
        amplitude = cmath.exp(1j * phase)
        for wire, op in enumerate(prefix):
            theta = op["params"][0] / 2
            amplitude *= math.sin(theta) if index >> wire & 1 else math.cos(theta)
        reference.append([index, amplitude.real, amplitude.imag])
    controls = [
        {"case_id": "empty_n64", "width": 64, "seed": anchor["seed"],
         "initial_basis": 0, "operations": [], "global_phase": 0.0,
         "expected_sparse_state": [[0, 1.0, 0.0]], "family": "empty_control"},
        {"case_id": "prep_only_n64_seed104729", "width": 64, "seed": anchor["seed"],
         "initial_basis": 0, "operations": prefix, "global_phase": phase,
         "expected_sparse_state": reference, "family": "preparation_control"},
    ]
    return controls + cases


def preflight_cases():
    # Analytic nonuniform amplitudes, phase and arbitrary-width label ordering.
    # A second application to the previous output is NOT the desired result.
    # The long affine run is followed by CCX and a second mixing gate.
    # Expected labels and phases follow from the gates, independently of TCE.
    a = math.cos(0.7 / 2) / math.sqrt(2)
    b = math.sin(0.7 / 2) / math.sqrt(2)
    z0, z1 = a * cmath.exp(-0.01j), b * cmath.exp(0.59j)
    return [
        {"case_id": "preflight_empty_n64", "width": 64, "seed": 721,
         "initial_basis": 0, "global_phase": 0.0, "operations": [],
         "expected_sparse_state": [[0, 1.0, 0.0]]},
        {"case_id": "preflight_phase_n65", "width": 65, "seed": 721,
         "initial_basis": 0, "global_phase": 0.3,
         "operations": [
             {"name": "ry", "wires": [0], "params": [0.7]},
             {"name": "x", "wires": [1], "params": []},
             {"name": "cx", "wires": [0, 64], "params": []},
             {"name": "p", "wires": [64], "params": [0.2]},
             {"name": "rz", "wires": [0], "params": [0.4]},
             {"name": "rzz", "wires": [0, 64], "params": [0.22]},
             {"name": "swap", "wires": [1, 2], "params": []},
             {"name": "x", "wires": [3], "params": []},
             {"name": "ccx", "wires": [0, 2, 3], "params": []},
             {"name": "h", "wires": [0], "params": []}],
         "expected_sparse_state": [[12, z0.real, z0.imag], [13, z0.real, z0.imag],
                                   [(1 << 64) | 4, z1.real, z1.imag],
                                   [(1 << 64) | 5, -z1.real, -z1.imag]]},
    ]


def request_for(case, mode, rotation, *, preflight=False):
    profile = mode == "profile"
    return {
        "case_id": case["case_id"],
        "circuit": {k: case[k] for k in ("width", "initial_basis", "operations", "global_phase")},
        "seed": case["seed"], "mode": mode, "rotation": rotation,
        "engines": list(ENGINES[:2] if profile else ENGINES),
        "warmups": 1 if preflight else WARMUPS,
        "repeats": 2 if preflight else PROFILE_REPEATS if profile else REPEATS,
    }


def expected_rows(request):
    engines = request["engines"]
    rows = []
    for index in range(request["warmups"] + request["repeats"]):
        shift = (request["rotation"] + index) % len(engines)
        for slot, engine in enumerate(engines[shift:] + engines[:shift]):
            rows.append({"case_id": request["case_id"], "mode": request["mode"],
                         "engine": engine, "index": index, "order": slot,
                         "measured": index >= request["warmups"]})
    return rows


def stats(values):
    if not values or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0
                         for x in values):
        raise ValueError("invalid samples")
    ordered = sorted(values)
    # Inclusive empirical quantiles: fixed estimator, not confidence intervals.
    q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive") if len(ordered) > 1 else (ordered[0],) * 3
    return {"n": len(values), "min": ordered[0], "q1": q1,
            "median": statistics.median(ordered), "q3": q3, "iqr": q3 - q1,
            "max": ordered[-1]}


def run_worker(directory, request, seconds):
    directory.mkdir()
    write_json(directory / "request.json", request)
    env = os.environ.copy()
    env.update(THREAD_ENV)
    env.update(PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT),
               PYTHONNOUSERSITE="1", QDK_PYTHON_TELEMETRY="none")
    start = perf_counter()
    sampled = 0
    killed = None
    with (directory / "stdout.txt").open("xb") as stdout, (directory / "stderr.txt").open("xb") as stderr:
        child = subprocess.Popen(
            [sys.executable, str(ROOT / "benchmarks/_simulator_preparation_worker.py"),
             str(directory / "request.json"), str(directory)],
            env=env, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            while True:
                pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                if pid == child.pid:
                    child.returncode = os.waitstatus_to_exitcode(status)
                    break
                sampled = max(sampled, _sample_rss(child.pid))
                if sampled > RSS_LIMIT:
                    killed = "memory_limit"
                elif perf_counter() - start >= seconds:
                    killed = "timeout"
                if killed:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    _, status, usage = os.wait4(child.pid, 0)
                    child.returncode = os.waitstatus_to_exitcode(status)
                    break
                sleep(0.05)
        except BaseException:
            if child.returncode is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(status)
            raise
    rss = int(usage.ru_maxrss) * 1024
    if rss > RSS_LIMIT:
        killed = killed or "memory_limit"
    raw_rows, parse_errors = [], []
    path = directory / "rows.jsonl"
    if path.exists():
        for line_no, line in enumerate(path.read_bytes().splitlines(), 1):
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("worker row must be an object")
                raw_rows.append(item)
            except (ValueError, UnicodeError) as exc:
                parse_errors.append({"line": line_no, "error": str(exc)})
    def optional_json(name):
        path = directory / name
        if not path.exists():
            return None
        try:
            return json.loads(path.read_bytes())
        except (ValueError, UnicodeError) as exc:
            parse_errors.append({"file": name, "error": str(exc)})
            return None
    done = optional_json("done.json")
    setup = optional_json("setup.json")
    profiles = {}
    for engine in request["engines"]:
        profile = optional_json(engine + ".profile.json")
        if profile is not None:
            profiles[engine] = profile
    return {"worker_status": killed or ("complete" if child.returncode == 0
              and done == {"status": "complete", "rows": len(expected_rows(request))}
              and not parse_errors else "worker_error"),
            "exit_code": child.returncode, "wall_seconds": perf_counter() - start,
            "timeout_seconds": seconds, "whole_process_peak_rss_bytes": rss,
            "sampled_peak_rss_bytes": sampled, "rows": raw_rows,
            "rows_file_sha256": digest(path.read_bytes()) if path.exists() else None,
            "parse_errors": parse_errors, "setup": setup, "profiles": profiles,
            "stdout": (directory / "stdout.txt").read_text(errors="replace"),
            "stderr": (directory / "stderr.txt").read_text(errors="replace")}


def reconcile(case, request, record, payloads):
    """Validate every returned state, including warm-ups; never drop losses."""
    planned = expected_rows(request)
    raw = record["rows"]
    order_ok = len(raw) == len(planned) and all(
        all(row.get(k) == v for k, v in item.items())
        for row, item in zip(raw, planned))
    record["coverage_complete"] = order_ok
    for row in raw:
        values = row.pop("sparse_values", None)
        row["state_sha256"] = None
        row["accuracy"] = None
        if values is not None:
            key = digest(canonical(values))
            payloads.setdefault(key, values)
            row["state_sha256"] = key
        if row.get("status") != "ok":
            continue
        try:
            row["accuracy"] = accuracy_metrics(values, case["expected_sparse_state"], case["width"])
            t = row["timings"]
            vals = [t[k] for k in ("prepare_seconds", "execute_seconds", "extract_seconds", "total_seconds")]
            wall = row["call_seconds"]
            if (any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                    for x in vals + [wall]) or t["total_seconds"] <= 0
                    or not math.isclose(sum(vals[:3]), vals[3], rel_tol=1e-8, abs_tol=1e-8)
                    or vals[3] > wall + 1e-8):
                raise ValueError("invalid timing record")
            if not row["accuracy"]["pass"]:
                row["status"] = "accuracy_failure"
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            row["status"] = "invalid_response"
            row["validation_error"] = str(exc)
    record["valid"] = (record["worker_status"] == "complete" and order_ok
                       and all(row.get("status") == "ok" and row.get("accuracy", {}).get("pass")
                               for row in raw))
    if request["mode"] == "prepared_public":
        setup = record.get("setup") or {}
        setup_items = setup.get("setup", {})
        record["valid"] = (record["valid"] and not setup.get("errors")
                           and set(setup_items) == set(request["engines"])
                           and all(type(v.get("seconds")) in (int, float)
                                   and math.isfinite(v["seconds"]) and v["seconds"] > 0
                                   for v in setup_items.values()))
    if request["mode"] == "profile":
        record["valid"] = record["valid"] and set(record["profiles"]) == set(request["engines"])
    return record


def summarize(record, request):
    summary = {}
    for engine in request["engines"]:
        rows = [r for r in record["rows"] if r.get("engine") == engine and r.get("measured")]
        valid = record["valid"] and len(rows) == request["repeats"]
        result = {"observations": len(rows), "complete_and_accurate": bool(valid),
                  "status_counts": dict(Counter(r.get("status", "missing") for r in rows))}
        if valid and request["mode"] != "profile":
            for field in ("prepare_seconds", "execute_seconds", "extract_seconds", "total_seconds"):
                result[field] = stats([r["timings"][field] for r in rows])
            result["call_seconds"] = stats([r["call_seconds"] for r in rows])
        if request["mode"] == "prepared_public":
            result["one_time_setup"] = (record.get("setup") or {}).get("setup", {}).get(engine)
        summary[engine] = result
    return summary


def run_study(output):
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise ValueError("requires Linux and Python 3.12")
    cases = load_cases()
    controls = preflight_cases()
    source = collect_source(ROOT)
    environment = environment_info()
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    payloads, cells, preflight = {}, [], []
    policy = {"warmups": WARMUPS, "repeats": REPEATS,
              "profile_repeats": PROFILE_REPEATS, "child_seconds": CHILD_SECONDS,
              "study_seconds": STUDY_SECONDS, "rss_limit": RSS_LIMIT,
              "quantiles": "inclusive", "scope": "diagnostic_no_promotion",
              "prepared_qdk": "Context.run compiled callable, fresh simulator, dump then ResetAll",
              "rss_scope": "shared_worker_process_not_per_engine"}
    plan = []
    for index, case in enumerate(cases):
        modes = MODES if index % 2 == 0 else MODES[::-1]
        for mode in modes:
            plan.append(request_for(case, mode, index))
    for index, case in enumerate(cases):
        if case["case_id"].startswith("fragmented_monomial_"):
            plan.append(request_for(case, "profile", index))
    write_json(output / "started.json", {"study": STUDY, "source": source,
               "environment": environment, "input_sha256": INPUT_HASH,
               "policy": policy, "plan": plan})
    preflight_pass = True
    for index, case in enumerate(controls):
        for mode in MODES:
            request = request_for(case, mode, index, preflight=True)
            record = run_worker(output / ("preflight_" + case["case_id"] + "_" + mode),
                                request, CHILD_SECONDS)
            reconcile(case, request, record, payloads)
            preflight.append({"request": request, "record": record})
            print("PREFLIGHT", case["case_id"], mode, "pass" if record["valid"] else "fail", flush=True)
            if not record["valid"]:
                preflight_pass = False
                break
        if not preflight_pass:
            break
    by_id = {c["case_id"]: c for c in cases}
    if preflight_pass:
        for index, request in enumerate(plan):
            remaining = STUDY_SECONDS - (perf_counter() - start)
            if remaining <= 0:
                break
            record = run_worker(output / f"cell_{index:02d}_{request['case_id']}_{request['mode']}",
                                request, min(CHILD_SECONDS, remaining))
            reconcile(by_id[request["case_id"]], request, record, payloads)
            cells.append({"request": request, "record": record,
                          "summary": summarize(record, request)})
            print("DIAGNOSTIC", index + 1, "/", len(plan), request["case_id"],
                  request["mode"], record["worker_status"], "valid", record["valid"], flush=True)
    source_error = None
    try:
        unchanged = collect_source(ROOT) == source
    except Exception as exc:
        unchanged = False
        source_error = str(exc)
    all_valid = preflight_pass and len(cells) == len(plan) and all(c["record"]["valid"] for c in cells)
    counts = Counter(r.get("status", "missing") for c in cells for r in c["record"]["rows"])
    measured_timing = sum(r.get("measured") is True for c in cells
                          if c["request"]["mode"] != "profile" for r in c["record"]["rows"])
    report = {"study": STUDY, "schema_version": 1, "source": source,
              "source_unchanged": unchanged, "source_after_error": source_error,
              "environment": environment, "input_sha256": INPUT_HASH, "policy": policy,
              "cases": cases, "preflight_cases": controls, "preflight": preflight,
              "preflight_pass": preflight_pass, "plan": plan, "cells": cells,
              "unexecuted_cells": plan[len(cells):], "sparse_payloads": payloads,
              "status_counts": dict(counts), "all_valid": all_valid,
              "elapsed_seconds": perf_counter() - start,
              "status": "complete" if all_valid and unchanged else "incomplete_or_failed"}
    raw = json.dumps(report, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    compressed = gzip.compress(raw, mtime=0)
    if gzip.decompress(compressed) != raw:
        raise RuntimeError("gzip roundtrip failed")
    (output / "report.json").write_bytes(raw)
    (output / "report.json.gz").write_bytes(compressed)
    receipt = {"status": report["status"], "cases": len(cases),
               "preflight_pass": preflight_pass, "planned_cells": len(plan),
               "completed_cells": len(cells), "measured_timing_rows": measured_timing,
               "status_counts": dict(counts), "source_unchanged": unchanged,
               "source_revision": source["source_revision"],
               "elapsed_seconds": report["elapsed_seconds"],
               "report": str(output / "report.json"),
               "sha256": digest(raw), "gzip_sha256": digest(compressed)}
    write_json(output / "receipt.json", receipt)
    print("SIMULATOR_PREPARATION_COMPLETE " + json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if report["status"] == "complete" else 1


def selftest():
    # Pure arithmetic and plan checks run before the real-host numerical preflight.
    assert stats([1, 2, 3, 4, 5]) == {
        "n": 5, "min": 1, "q1": 2.0, "median": 3, "q3": 4.0, "iqr": 2.0, "max": 5}
    cases = load_cases()
    assert len(cases) == len({c["case_id"] for c in cases}) == 8
    assert len(cases[0]["operations"]) == 0 and len(cases[1]["operations"]) == 6
    assert all(accuracy_metrics(c["expected_sparse_state"], c["expected_sparse_state"],
                                c["width"])["pass"] for c in cases + preflight_cases())
    req = request_for(cases[0], "warm_one_shot", 0)
    plan = expected_rows(req)
    assert len(plan) == 90 and sum(row["measured"] for row in plan) == 75
    assert len({(r["engine"], r["index"]) for r in plan}) == 90
    req = request_for(cases[0], "profile", 0)
    assert len(expected_rows(req)) == 16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    selftest()
    return run_study(args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
