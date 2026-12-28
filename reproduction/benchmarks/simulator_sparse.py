"""Frozen one-shot comparison with Microsoft's independent sparse simulator.

The output is the complete sparse complex state for every contender.  This
study is separate from the earlier MPS/query experiment and does not change
its inputs, implementation or results.  Run the study only on the owner host.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import gzip
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
from time import perf_counter, sleep
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.simulator_external import (
    THREAD_ENV, EXPECTED_PACKAGES, canonical_bytes, sha256_bytes, _sample_rss,
    collect_source as _base_source, environment_info as _base_environment,
    valid_timings,
)


STUDY = "tce-simulator-sparse-v1"
ENGINES = ("tce_hybrid", "tce_direct", "qdk_sparse", "aer_statevector")
PRIMARY_ENGINES = ENGINES[:3]
FRESH_FAMILIES = ("nonrepeated_monomial", "fragmented_monomial", "bounded_interference")
REPEATS = 3
TOLERANCE = 1e-8
RELATIVE_NONZERO_TOLERANCE = 1e-6
MAX_SUPPORT = 4096
STATEVECTOR_MAX_WIDTH = 16
CHILD_TIMEOUT_SECONDS = 60.0
RSS_LIMIT_BYTES = 1024 ** 3
STUDY_TIMEOUT_SECONDS = 1800.0
MIN_SPEEDUP = 1.25
MIN_SECONDS_SAVED = 0.001
QDK_PACKAGES = {"qdk": "1.35.0", "pyqir": "0.12.9"}
INPUT_PATH = "research/simulator_sparse_v1/inputs.json.gz"
REQUIRED_PATHS = {
    INPUT_PATH, "research/SIMULATOR_SPARSE_V1.md",
    "research/simulator_sparse_v1/requirements.txt",
    "research/simulator_sparse_v1/external_baseline.json",
    "benchmarks/simulator_sparse.py", "benchmarks/_simulator_sparse_worker.py",
    "benchmarks/_simulator_sparse_cases.py", "benchmarks/_simulator_sparse_backends.py",
    "benchmarks/audit_simulator_sparse.py",
}


def decode_sparse(values: Any, width: int) -> dict[int, complex]:
    """Read canonical complete sparse output without truncating integer labels."""
    if not isinstance(width, int) or isinstance(width, bool) or not 1 <= width <= 256:
        raise ValueError("invalid sparse-state width")
    if not isinstance(values, list) or not values:
        raise ValueError("sparse state must be a nonempty list")
    state, previous = {}, -1
    for entry in values:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("sparse entry must contain index, real and imaginary parts")
        index, real, imag = entry
        if (not isinstance(index, int) or isinstance(index, bool)
                or not previous < index < (1 << width)):
            raise ValueError("sparse indices must be sorted, unique and inside the register")
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) for v in (real, imag)):
            raise ValueError("nonfinite or nonnumeric sparse amplitude")
        value = complex(real, imag)
        if value == 0j:
            raise ValueError("canonical sparse states omit exact zero entries")
        state[index], previous = value, index
    return state


def accuracy_metrics(values: Any, expected: Any, width: int) -> dict:
    actual, reference = decode_sparse(values, width), decode_sparse(expected, width)
    labels = sorted(actual.keys() | reference.keys())
    errors = [abs(actual.get(i, 0j) - reference.get(i, 0j)) for i in labels]
    l2 = math.sqrt(math.fsum(value * value for value in errors))
    norm = abs(math.fsum(abs(value) ** 2 for value in actual.values()) - 1.0)
    ref_norm = abs(math.fsum(abs(value) ** 2 for value in reference.values()) - 1.0)
    relative = max(abs(actual.get(i, 0j) - value) / abs(value)
                   for i, value in reference.items())
    maximum = max(errors)
    return {
        "pass": (l2 <= TOLERANCE and norm <= TOLERANCE and ref_norm <= TOLERANCE and maximum <= TOLERANCE
                 and relative <= RELATIVE_NONZERO_TOLERANCE),
        "max_abs_error": maximum, "l2_error": l2, "norm_error": norm,
        "reference_norm_error": ref_norm, "max_relative_nonzero_error": relative,
        "relative_nonzero_tolerance": RELATIVE_NONZERO_TOLERANCE,
        "comparison_scope": "complete_sparse_state_union",
        "reference_support": len(reference), "actual_support": len(actual),
        "union_support": len(labels),
    }


def validate_manifest(document: dict) -> list[dict]:
    from benchmarks._simulator_sparse_cases import case_specs
    if document.get("study") != STUDY or document.get("schema_version") != 1:
        raise ValueError("wrong sparse-study manifest identity")
    cases, specs = document.get("cases", []), case_specs()
    if len(cases) != len(specs):
        raise ValueError("frozen sparse-study matrix differs")
    arities = {"x": (1, 0), "h": (1, 0), "ry": (1, 1), "rz": (1, 1),
               "p": (1, 1), "cx": (2, 0), "swap": (2, 0), "rzz": (2, 1), "ccx": (3, 0)}
    for case, spec in zip(cases, specs):
        if any(case.get(key) != value for key, value in spec.items()):
            raise ValueError(f"frozen sparse-study specification differs: {spec['case_id']}")
        width = case["width"]
        state = decode_sparse(case["expected_sparse_state"], width)
        if case["initial_basis"] != 0 or case["output_kind"] != "full_sparse_state":
            raise ValueError("wrong initial state or output contract")
        if (case["target_support"] != len(state) or
                not len(state) <= case["reference_peak_support"] <= 8192):
            raise ValueError("invalid reference support")
        expected_status = "support_limit" if case["reference_peak_support"] > MAX_SUPPORT else "ok"
        if case["expected_tce_status"] != expected_status:
            raise ValueError("expected TCE outcome does not match the frozen support cap")
        if abs(math.fsum(abs(v) ** 2 for v in state.values()) - 1) > TOLERANCE:
            raise ValueError("reference state is not normalized")
        if not math.isfinite(float(case["global_phase"])):
            raise ValueError("invalid circuit global phase")
        operations = case["operations"]
        if len(operations) != case["operation_count"]:
            raise ValueError("operation count differs")
        active = set()
        for op in operations:
            name, wires, params = op["name"], op["wires"], op["params"]
            if name not in arities or (len(wires), len(params)) != arities[name]:
                raise ValueError("invalid gate signature")
            if (len(wires) != len(set(wires)) or
                    any(not isinstance(w, int) or isinstance(w, bool) or not 0 <= w < width for w in wires)
                    or any(isinstance(p, bool) or not isinstance(p, (int, float))
                           or not math.isfinite(p) for p in params)):
                raise ValueError("invalid gate wire or parameter")
            active.update(wires)
        if active != set(range(width)):
            raise ValueError("not every declared wire is active")
    return cases


def eligible_engines(case: dict) -> tuple[str, ...]:
    return ENGINES if case["width"] <= STATEVECTOR_MAX_WIDTH else PRIMARY_ENGINES


def make_plan(cases: list[dict], repeats: int = REPEATS) -> tuple[list[dict], list[dict]]:
    exclusions = [{"case_id": case["case_id"], "engine": "aer_statevector",
                   "reason": "predeclared_width_above_16", "repeats_excluded": repeats}
                  for case in cases if case["width"] > STATEVECTOR_MAX_WIDTH]
    plan = []
    for repeat in range(repeats):
        for index, case in enumerate(cases):
            engines = eligible_engines(case)
            shift = (index + repeat) % len(engines)
            for engine in engines[shift:] + engines[:shift]:
                plan.append({"measurement_id": f"{case['case_id']}__{engine}__r{repeat}",
                             "case_id": case["case_id"], "engine": engine, "repeat": repeat,
                             "order": len(plan)})
    return plan, exclusions


def _stats(values: list) -> dict | None:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)} if values else None


def _valid(row: dict) -> bool:
    return row.get("status") == "ok" and row.get("accuracy", {}).get("pass") is True and valid_timings(row.get("timings"))


def summarize(cases: list[dict], measurements: list[dict], *,
              study_complete: bool = True, source_unchanged: bool = True) -> dict:
    summaries, controls_pass = [], True
    for case in cases:
        engines = {}
        for engine in eligible_engines(case):
            rows = [r for r in measurements if r["case_id"] == case["case_id"] and r["engine"] == engine]
            covered = sorted(r["repeat"] for r in rows) == list(range(REPEATS))
            complete = covered and all(_valid(r) for r in rows)
            statistics_rows = rows if complete else []
            engines[engine] = {
                "repeat_coverage_complete": covered, "complete_and_accurate": complete,
                "status_counts": dict(Counter(r["status"] for r in rows)),
                "core_seconds": _stats([r["timings"]["total_seconds"] for r in statistics_rows]),
                **{key: _stats([r["timings"][key] for r in statistics_rows])
                   for key in ("prepare_seconds", "execute_seconds", "extract_seconds")},
                **{key: _stats([r[key] for r in statistics_rows])
                   for key in ("cold_process_seconds", "peak_rss_bytes")},
            }
            if case["role"] == "control" or case["width"] <= STATEVECTOR_MAX_WIDTH:
                expected = case["expected_tce_status"] if engine.startswith("tce_") else "ok"
                controls_pass = controls_pass and covered and all(
                    r["status"] == expected and (expected == "support_limit" or _valid(r)) for r in rows)

        def ratio(numerator: str, denominator: str, metric: str = "core_seconds") -> float | None:
            a, b = engines[numerator], engines[denominator]
            return a[metric]["median"] / b[metric]["median"] if a["complete_and_accurate"] and b["complete_and_accurate"] else None

        def saved(comparator: str) -> float | None:
            a, b = engines[comparator], engines["tce_hybrid"]
            return a["core_seconds"]["median"] - b["core_seconds"]["median"] if a["complete_and_accurate"] and b["complete_and_accurate"] else None

        qdk_ratio, direct_ratio = ratio("qdk_sparse", "tce_hybrid"), ratio("tce_direct", "tce_hybrid")
        qdk_saved, direct_saved = saved("qdk_sparse"), saved("tce_direct")
        comparable = all(engines[e]["complete_and_accurate"] for e in PRIMARY_ENGINES)
        qualifies = (case["role"] == "fresh" and case["gate_eligible"] and comparable
                     and qdk_ratio >= MIN_SPEEDUP and direct_ratio >= MIN_SPEEDUP
                     and qdk_saved >= MIN_SECONDS_SAVED and direct_saved >= MIN_SECONDS_SAVED)
        summaries.append({
            **{key: case[key] for key in ("case_id", "family", "role", "width", "target_support", "output_kind", "gate_eligible")},
            "engines": engines, "primary_comparable": comparable,
            "all_eligible_complete_and_accurate": all(v["complete_and_accurate"] for v in engines.values()),
            "speedup_vs_qdk": qdk_ratio, "speedup_vs_direct": direct_ratio,
            "qdk_over_direct_core": ratio("qdk_sparse", "tce_direct"),
            "saved_seconds_vs_qdk": qdk_saved, "saved_seconds_vs_direct": direct_saved,
            "speedup_vs_qdk_cold": ratio("qdk_sparse", "tce_hybrid", "cold_process_seconds"),
            "speedup_vs_direct_cold": ratio("tce_direct", "tce_hybrid", "cold_process_seconds"),
            "qualifying_fresh_win": qualifies,
        })
    families = []
    for family in FRESH_FAMILIES:
        members = [s for s in summaries if s["role"] == "fresh" and s["family"] == family]
        wins = [s["case_id"] for s in members if s["qualifying_fresh_win"]]
        families.append({"family": family, "case_ids": [s["case_id"] for s in members],
                         "complete_and_accurate": len(members) == 2 and all(s["primary_comparable"] for s in members),
                         "qualifying_cases": wins, "passes_fresh_family_gate": len(members) == len(wins) == 2})
    passing = [f["family"] for f in families if f["passes_fresh_family_gate"]]
    if not (study_complete and source_unchanged and controls_pass):
        passing = []
    return {"case_summaries": summaries, "family_summaries": families,
            "status_counts": dict(Counter(r["status"] for r in measurements)),
            "control_cases_pass": controls_pass,
            "gate": {"additional_hybrid_value_in_fresh_family": bool(passing), "passing_families": passing,
                     "required_speedup": MIN_SPEEDUP, "required_seconds_saved": MIN_SECONDS_SAVED,
                     "required_seeds_per_family": 2,
                     "scope": "descriptive full-sparse-state one-shot comparison against QDK; no production promotion"}}


def collect_source(root: Path, revision: str | None, manifest: Path | None) -> dict:
    source = _base_source(root, revision, manifest)
    missing = REQUIRED_PATHS - source["tracked_files"].keys()
    if missing:
        raise ValueError(f"required sparse-study files are not tracked: {sorted(missing)}")
    return source


def environment_info() -> dict:
    result = _base_environment()
    if sys.version_info[:2] != (3, 12):
        raise ValueError("this frozen study uses Python 3.12")
    for name, expected in QDK_PACKAGES.items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError(f"sparse-study package mismatch for {name}: {actual}")
        result["packages"][name] = actual
    result["requested_child_thread_environment"] = dict(THREAD_ENV)
    result["qdk_telemetry_environment"] = {"QDK_PYTHON_TELEMETRY": "none"}
    distribution = importlib.metadata.distribution("qdk")
    fingerprints = {}
    for entry in distribution.files or []:
        name = str(entry)
        if name in {"qdk/_context.py", "qdk/_types.py", "qdk/_native.pyi"} or (name.startswith("qdk/_native.") and name.endswith(".so")):
            data = distribution.locate_file(entry).read_bytes()
            fingerprints[name] = {"bytes": len(data), "sha256": sha256_bytes(data)}
    if not any(name.endswith(".so") for name in fingerprints):
        raise ValueError("QDK native module fingerprint was not found")
    result["qdk_installed_files"] = fingerprints
    return result


def policy() -> dict:
    return {"repeats": REPEATS, "tolerance": TOLERANCE,
            "relative_nonzero_tolerance": RELATIVE_NONZERO_TOLERANCE,
            "max_tce_support": MAX_SUPPORT, "child_timeout_seconds": CHILD_TIMEOUT_SECONDS,
            "rss_limit_bytes": RSS_LIMIT_BYTES, "study_timeout_seconds": STUDY_TIMEOUT_SECONDS,
            "concurrent_children": 1, "output_kind": "full_sparse_state",
            "primary_timing": "one_shot_prepare_plus_execute_materialize_plus_extract",
            "cold_wall_includes": "startup,imports,circuit_build,core,JSON_output,exit,parent_polling",
            "qdk_execution_includes": "argument_marshaling,QSharp_dispatch,native_queue_flush,sparse_dump_export",
            "qdk_nearly_zero_component_threshold": 1e-10,
            "qdk_optimizations": "native gate queues enabled; fixed published numerical defaults",
            "qdk_package": "1.35.0", "pyqir_package": "0.12.9",
            "qdk_telemetry": "none", "no_prepared_program_reuse": True,
            "fresh_family_gate": "both fixed seeds beat both QDK and direct at >=1.25x and >=1ms; accurate controls required",
            "anchor_scope": "diagnostic selection from previously measured circuits; not fresh validation",
            "response_evidence": "exact worker response bytes retained as SHA256-keyed base64 payloads"}


def run_one(root: Path, output: Path, case: dict, item: dict,
            timeout_seconds: float = CHILD_TIMEOUT_SECONDS) -> dict:
    case_dir = output / "measurements" / item["measurement_id"]
    case_dir.mkdir(parents=True, exist_ok=False)
    circuit = {key: case[key] for key in ("width", "initial_basis", "operations", "global_phase")}
    request = {"circuit": circuit, "output_kind": case["output_kind"],
               "engine": item["engine"], "max_support": MAX_SUPPORT, "seed": case["seed"]}
    request_path, response_path = case_dir / "request.json", case_dir / "response.json"
    request_path.write_bytes(canonical_bytes(request) + b"\n")
    env = os.environ.copy()
    env.update(THREAD_ENV)
    env["QDK_PYTHON_TELEMETRY"] = "none"
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root / "benchmarks")
    env["PYTHONNOUSERSITE"] = "1"
    started, sampled_peak, killed_status = perf_counter(), 0, None
    final_usage = None
    with (case_dir / "stdout.txt").open("wb") as stdout, (case_dir / "stderr.txt").open("wb") as stderr:
        child = subprocess.Popen([sys.executable, str(root / "benchmarks/_simulator_sparse_worker.py"),
                                  str(request_path), str(response_path)], cwd=root, env=env,
                                 stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            while True:
                waited_pid, wait_status, usage = os.wait4(child.pid, os.WNOHANG)
                if waited_pid == child.pid:
                    child.returncode = os.waitstatus_to_exitcode(wait_status)
                    final_usage = usage
                    break
                sampled_peak = max(sampled_peak, _sample_rss(child.pid))
                elapsed = perf_counter() - started
                if sampled_peak > RSS_LIMIT_BYTES:
                    killed_status = "memory_limit"
                elif elapsed >= timeout_seconds:
                    killed_status = "timeout"
                if killed_status:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    _, wait_status, final_usage = os.wait4(child.pid, 0)
                    child.returncode = os.waitstatus_to_exitcode(wait_status)
                    break
                sleep(0.05)
        except BaseException:
            if child.returncode is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, wait_status, final_usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(wait_status)
            raise
    cold_seconds = perf_counter() - started
    response_read_error = None
    try:
        raw_response = response_path.read_bytes()
    except FileNotFoundError:
        raw_response = None
    except OSError as exc:
        raw_response, response_read_error = None, str(exc)
    if killed_status:
        report = {"status": killed_status, "sparse_values": None,
                  "error": {"type": killed_status, "stage": "parent_watchdog",
                            "message": "common child resource budget exceeded"},
                  "peak_rss_bytes": sampled_peak, "peak_rss_method": "parent_sampled_50ms"}
    else:
        try:
            if child.returncode != 0:
                raise ValueError(f"worker exited with code {child.returncode}")
            if raw_response is None:
                raise ValueError(f"worker did not return a readable response: {response_read_error}")
            report = json.loads(raw_response)
            if not isinstance(report, dict):
                raise ValueError("worker response must be a JSON object")
            if report["status"] not in {"ok", "support_limit", "error"}:
                raise ValueError("invalid worker status")
            if report.get("engine") != item["engine"] or report.get("output_kind") != case["output_kind"]:
                raise ValueError("worker engine or output identity differs from request")
            if report["status"] != "ok" and report.get("sparse_values") is not None:
                raise ValueError("unsuccessful worker returned partial sparse output")
            if report["status"] == "ok":
                decode_sparse(report.get("sparse_values"), case["width"])
                if report.get("diagnostics", {}).get("width") != case["width"]:
                    raise ValueError("worker circuit width differs from request")
                if not valid_timings(report.get("timings")):
                    raise ValueError("worker stage times are invalid or do not sum to total")
                if report["timings"]["total_seconds"] > cold_seconds:
                    raise ValueError("worker core time exceeds whole child wall time")
            if report["status"] == "support_limit" and (not item["engine"].startswith("tce_")
                    or report.get("error", {}).get("type") != "SupportLimitExceeded"):
                raise ValueError("worker support limit has unexpected engine or error type")
            report["worker_pre_output_peak_rss_bytes"] = report["peak_rss_bytes"]
        except (ValueError, KeyError, OSError, TypeError, OverflowError, AttributeError) as exc:
            report = {"status": "worker_error", "sparse_values": None,
                      "error": {"type": type(exc).__name__, "message": str(exc), "stage": "worker_output"},
                      "peak_rss_bytes": sampled_peak, "peak_rss_method": "parent_sampled_50ms"}
    # wait4 supplies the completed child's kernel high-water RSS, including
    # final serialization and killed runs. The 50ms sampling only enforces a
    # best-effort watchdog; a post-exit budget overrun is still a failure.
    if final_usage is not None:
        report["peak_rss_bytes"] = int(final_usage.ru_maxrss) * 1024
        report["peak_rss_method"] = "linux_wait4_ru_maxrss_entire_child"
    if report["peak_rss_bytes"] > RSS_LIMIT_BYTES and report["status"] in {"ok", "support_limit"}:
        report["status"] = "memory_limit"
    report.update(item)
    report.update(cold_process_seconds=cold_seconds, parent_sampled_peak_rss_bytes=sampled_peak,
                  worker_exit_code=child.returncode, timeout_budget_seconds=timeout_seconds,
                  request_sha256=sha256_bytes(request_path.read_bytes()),
                  response_sha256=sha256_bytes(raw_response) if raw_response is not None else None,
                  _worker_response_base64=base64.b64encode(raw_response).decode("ascii") if raw_response is not None else None,
                  stdout=(case_dir / "stdout.txt").read_text(errors="replace"),
                  stderr=(case_dir / "stderr.txt").read_text(errors="replace"))
    report["accuracy"] = (accuracy_metrics(report.get("sparse_values"), case["expected_sparse_state"], case["width"]) if report["status"] == "ok"
                          else {"pass": False, "not_evaluated_reason": report["status"]})
    report["expected_status"] = (case["expected_tce_status"] if item["engine"].startswith("tce_") else "ok")
    report["expected_status_observed"] = report["status"] == report["expected_status"]
    if report["status"] == "ok" and not report["accuracy"]["pass"]:
        report["status"] = "accuracy_failure"
        report["expected_status_observed"] = False
    return report


def run_study(args: argparse.Namespace) -> dict:
    root = Path(__file__).resolve().parents[1]
    input_bytes = (root / INPUT_PATH).read_bytes()
    cases = validate_manifest(json.loads(gzip.decompress(input_bytes)))
    environment = environment_info()
    source_before = collect_source(root, args.verified_snapshot_revision, args.snapshot_tree_manifest)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan, exclusions = make_plan(cases)
    started = perf_counter()
    measurements, payloads, responses = [], {}, {}
    report = {"schema_version": 1, "study": STUDY,
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "environment": environment,
              "source": source_before, "input_sha256": sha256_bytes(input_bytes),
              "cases": [{key: value for key, value in case.items()
                         if key not in {"operations", "expected_sparse_state"}} | {
                             "frozen_case_sha256": sha256_bytes(canonical_bytes(case)),
                             "expected_sparse_state_sha256": sha256_bytes(canonical_bytes(case["expected_sparse_state"]))}
                        for case in cases],
              "plan": plan, "predeclared_exclusions": exclusions, "policy": policy()}
    (output / "started.json").write_bytes(canonical_bytes(report) + b"\n")
    by_id = {case["case_id"]: case for case in cases}
    for item in plan:
        remaining = STUDY_TIMEOUT_SECONDS - (perf_counter() - started)
        if remaining <= 0:
            break
        row = run_one(root, output, by_id[item["case_id"]], item, min(CHILD_TIMEOUT_SECONDS, remaining))
        response = row.pop("_worker_response_base64", None)
        if response is not None:
            responses.setdefault(row["response_sha256"], response)
        values = row.pop("sparse_values", None)
        if values is not None:
            payload_hash = sha256_bytes(canonical_bytes(values))
            payloads.setdefault(payload_hash, values)
            row["sparse_state_sha256"] = payload_hash
        else:
            row["sparse_state_sha256"] = None
        measurements.append(row)
        with (output / "measurements.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        print(json.dumps({"progress": len(measurements), "planned": len(plan),
                          "case": item["case_id"], "engine": item["engine"], "repeat": item["repeat"],
                          "status": row["status"], "total_seconds": row.get("timings", {}).get("total_seconds")}), flush=True)
    elapsed = perf_counter() - started
    try:
        source_after = collect_source(root, args.verified_snapshot_revision, args.snapshot_tree_manifest)
        unchanged = source_before == source_after
        source_after_error = None
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        unchanged, source_after_error = False, str(exc)
    complete = len(measurements) == len(plan)
    summary = summarize(cases, measurements, study_complete=complete, source_unchanged=unchanged)
    observations_as_expected = complete and all(row["expected_status_observed"] for row in measurements)
    report.update(status="complete" if complete and unchanged else "incomplete",
                  measurements=measurements, sparse_state_payloads=payloads, worker_response_payloads=responses, summary=summary,
                  elapsed_seconds=elapsed, source_unchanged=unchanged, source_after_error=source_after_error,
                  observations_as_expected=observations_as_expected, unexecuted_measurements=plan[len(measurements):],
                  finished_at_utc=datetime.now(timezone.utc).isoformat())
    raw = json.dumps(report, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    compressed = gzip.compress(raw, mtime=0)
    if gzip.decompress(compressed) != raw:
        raise RuntimeError("report compression roundtrip failed")
    (output / "report.json").write_bytes(raw)
    (output / "report.json.gz").write_bytes(compressed)
    receipt = {"status": report["status"], "cases": len(cases), "planned_measurements": len(plan),
               "completed_measurements": len(measurements), "observations_as_expected": observations_as_expected,
               "source_unchanged": unchanged, "source_revision": source_before["source_revision"],
               "report": str(output / "report.json"), "sha256": sha256_bytes(raw),
               "gzip_sha256": sha256_bytes(compressed), "gate": summary["gate"], "elapsed_seconds": elapsed}
    (output / "receipt.json").write_bytes(json.dumps(receipt, indent=2, sort_keys=True).encode() + b"\n")
    print("SIMULATOR_SPARSE_COMPLETE " + json.dumps(receipt, sort_keys=True), flush=True)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--verified-snapshot-revision", help="only for a separately verified non-Git snapshot")
    parser.add_argument("--snapshot-tree-manifest", type=Path, help="complete independently retrieved Git tree record")
    args = parser.parse_args()
    result = run_study(args)
    return 0 if result["status"] == "complete" and result["observations_as_expected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

