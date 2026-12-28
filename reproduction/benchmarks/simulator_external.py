"""Frozen, single-child-at-a-time external simulator comparison.

Inputs/references are generated and committed before this runner is used.
The parent never imports a simulator or passes a reference to a worker.
See research/SIMULATOR_EXTERNAL_V1.md for the predeclared decision rule.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
from time import perf_counter, sleep
from typing import Any


STUDY = "tce-simulator-external-v1"
ENGINES = ("tce_hybrid", "tce_direct", "aer_mps", "aer_statevector")
EXTERNAL_ENGINES = ("aer_mps", "aer_statevector")
CONTROL_FAMILIES = frozenset({"ghz_phase", "dense_product"})
CASE_SIZES = {
    "bounded_generic": (10, 24, 48), "bounded_repeated": (10, 24, 48),
    "short_affine_interrupted": (10, 24, 48), "dense_mixed": (8, 10, 12),
    "ghz_phase": (10, 24, 48), "dense_product": (16, 24, 48),
}
REPEATS = 3
TOLERANCE = 1e-8
MAX_SUPPORT = 4096
STATEVECTOR_MAX_WIDTH = 16
CHILD_TIMEOUT_SECONDS = 60.0
RSS_LIMIT_BYTES = 1024 ** 3
STUDY_TIMEOUT_SECONDS = 1800.0
THREAD_ENV = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE", "PYTHONHASHSEED": "0",
}
EXPECTED_PACKAGES = {"qiskit": "2.6.3", "qiskit-aer": "0.18.4", "numpy": "2.3.5",
                     "scipy": "1.17.0", "networkx": "3.7", "rustworkx": "0.18.1"}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _complex_values(values: Any) -> list[complex]:
    if not isinstance(values, list) or not values:
        raise ValueError("amplitudes must be a nonempty array")
    result = []
    for pair in values:
        if (not isinstance(pair, list) or len(pair) != 2 or any(
                isinstance(x, bool) or not isinstance(x, (float, int))
                or not math.isfinite(x) for x in pair)):
            raise ValueError("amplitude must contain two finite real numbers")
        result.append(complex(*pair))
    return result


def accuracy_metrics(output_kind: str, values: Any, expected: Any,
                     tolerance: float = TOLERANCE) -> dict[str, Any]:
    result: dict[str, Any] = {"pass": False, "max_abs_error": None,
                              "l2_error": None, "norm_error": None,
                              "max_relative_nonzero_error": None}
    try:
        if output_kind not in {"full_state", "amplitudes"}:
            raise ValueError("invalid output kind")
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("invalid tolerance")
        actual, reference = _complex_values(values), _complex_values(expected)
        if len(actual) != len(reference):
            raise ValueError("amplitude count differs from reference")
        differences = [abs(x - y) for x, y in zip(actual, reference)]
        l2_error = math.hypot(*differences)
        max_abs = max(differences)
        if not math.isfinite(l2_error) or not math.isfinite(max_abs):
            raise ValueError("nonfinite error magnitude")
        relatives = [d / abs(y) for d, y in zip(differences, reference) if y != 0j]
        relative_max = max(relatives, default=None)
        if relative_max is not None and not math.isfinite(relative_max):
            relative_max = None
            result["relative_diagnostic_overflow"] = True
        result.update(max_abs_error=max_abs, l2_error=l2_error,
                      max_relative_nonzero_error=relative_max)
        if output_kind == "full_state":
            norm_error = abs(math.fsum(abs(x) ** 2 for x in actual) - 1.0)
            reference_norm_error = abs(math.fsum(abs(x) ** 2 for x in reference) - 1.0)
            if not math.isfinite(norm_error) or not math.isfinite(reference_norm_error):
                raise ValueError("nonfinite state norm")
            result.update(norm_error=norm_error, reference_norm_error=reference_norm_error,
                          **{"pass": l2_error <= tolerance and norm_error <= tolerance
                             and reference_norm_error <= tolerance})
        else:
            result["pass"] = max_abs <= tolerance
        result["comparison_scope"] = ("complete_complex_state" if output_kind == "full_state"
                                      else "ordered_amplitude_queries_only")
        return result
    except (ValueError, TypeError, OverflowError) as exc:
        result["error"] = str(exc)
        return result


def eligible_engines(case: dict[str, Any]) -> tuple[str, ...]:
    return tuple(engine for engine in ENGINES if engine != "aer_statevector"
                 or case["width"] <= STATEVECTOR_MAX_WIDTH)


def make_plan(cases: list[dict], repeats: int = REPEATS) -> tuple[list[dict], list[dict]]:
    plan, exclusions = [], []
    for case in cases:
        if case["width"] > STATEVECTOR_MAX_WIDTH:
            exclusions.append({"case_id": case["case_id"], "engine": "aer_statevector",
                               "reason": "predeclared_width_above_16", "repeats_excluded": repeats})
    for repeat in range(repeats):
        for case_index, case in enumerate(cases):
            engines = eligible_engines(case)
            shift = (case_index + repeat) % len(engines)
            for engine in engines[shift:] + engines[:shift]:
                plan.append({"measurement_id": f"{case['case_id']}__{engine}__r{repeat}",
                             "case_id": case["case_id"], "engine": engine,
                             "repeat": repeat, "order": len(plan)})
    return plan, exclusions


def valid_timings(timings: Any) -> bool:
    if not isinstance(timings, dict):
        return False
    names = ("prepare_seconds", "execute_seconds", "extract_seconds", "total_seconds")
    values = [timings.get(name) for name in names]
    return (all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0 for value in values)
            and values[-1] > 0
            and math.isclose(math.fsum(values[:-1]), values[-1], rel_tol=1e-9, abs_tol=1e-9))


def _valid_run(row: dict) -> bool:
    return (row.get("status") == "ok" and row.get("accuracy", {}).get("pass") is True
            and valid_timings(row.get("timings")))


def _median_if_finite(rows: list[dict], key: str) -> float | None:
    values = [row.get(key) for row in rows]
    if not values or any(isinstance(x, bool) or not isinstance(x, (int, float))
                         or not math.isfinite(x) or x < 0 for x in values):
        return None
    return statistics.median(values)


def summarize(cases: list[dict], measurements: list[dict],
              repeats: int = REPEATS) -> dict[str, Any]:
    case_summaries = []
    for case in cases:
        engines = {}
        for engine in eligible_engines(case):
            rows = [row for row in measurements if row.get("case_id") == case["case_id"]
                    and row.get("engine") == engine]
            coverage_ok = (len(rows) == repeats
                           and sorted(row.get("repeat", -1) for row in rows) == list(range(repeats)))
            complete = coverage_ok and all(_valid_run(row) for row in rows)
            engines[engine] = {
                "complete_and_accurate": complete,
                "repeat_coverage_complete": coverage_ok,
                "status_counts": dict(sorted(Counter(row.get("status", "missing") for row in rows).items())),
                "median_total_seconds": (statistics.median(row["timings"]["total_seconds"]
                                                             for row in rows) if complete else None),
                "median_cold_process_seconds": _median_if_finite(rows, "cold_process_seconds") if complete else None,
                "median_peak_rss_bytes": _median_if_finite(rows, "peak_rss_bytes") if complete else None,
            }
        external = [engine for engine in EXTERNAL_ENGINES if engine in engines]
        external_complete = all(engines[engine]["complete_and_accurate"] for engine in external)
        comparable = engines["tce_hybrid"]["complete_and_accurate"] and external_complete
        fastest, speedup, saving = None, None, None
        if comparable:
            fastest = min(external, key=lambda engine: engines[engine]["median_total_seconds"])
            baseline = engines[fastest]["median_total_seconds"]
            candidate = engines["tce_hybrid"]["median_total_seconds"]
            speedup, saving = baseline / candidate, baseline - candidate
        case_summaries.append({
            "case_id": case["case_id"], "family": case["family"], "width": case["width"],
            "output_kind": case["output_kind"], "engines": engines,
            "external_methods_complete": external_complete, "comparable": comparable,
            "fastest_external": fastest, "speedup_vs_fastest_external": speedup,
            "seconds_saved": saving,
            "qualifying_win": (comparable and case["family"] not in CONTROL_FAMILIES
                               and speedup >= 1.25 and saving >= 0.001),
        })
    families = []
    for family in dict.fromkeys(case["family"] for case in cases):
        rows = [row for row in case_summaries if row["family"] == family]
        complete = all(row["engines"]["tce_hybrid"]["complete_and_accurate"] for row in rows)
        controls = [row for row in rows if row["output_kind"] == "full_state"]
        full_state_ok = bool(controls) and all(row["engines"]["tce_hybrid"]["complete_and_accurate"]
                                             for row in controls)
        winners = [row["case_id"] for row in rows if row["qualifying_win"]]
        passes = (family not in CONTROL_FAMILIES and complete and full_state_ok and len(winners) >= 2)
        families.append({"family": family, "excluded_control": family in CONTROL_FAMILIES,
                         "all_tce_cases_complete_and_accurate": complete,
                         "small_full_state_control_pass": full_state_ok,
                         "qualifying_cases": winners, "passes_niche_gate": passes})
    passing = [row["family"] for row in families if row["passes_niche_gate"]]
    return {"case_summaries": case_summaries, "family_summaries": families,
            "status_counts": dict(sorted(Counter(row.get("status", "missing") for row in measurements).items())),
            "gate": {"interesting_tested_niche": bool(passing), "passing_families": passing,
                     "scope": "descriptive fixed-input classical simulation comparison; no production promotion",
                     "required_speedup": 1.25, "required_seconds_saved": 0.001,
                     "required_wins_in_one_family": 2}}


def validate_manifest(document: dict) -> list[dict]:
    if document.get("study") != STUDY or document.get("schema_version") != 1:
        raise ValueError("wrong input manifest identity")
    cases = document.get("cases", [])
    expected_ids = [f"{family}_n{width}" for family, widths in CASE_SIZES.items() for width in widths]
    if [case.get("case_id") for case in cases] != expected_ids:
        raise ValueError("frozen case order or coverage differs")
    for case in cases:
        width, queries = case["width"], case["queries"]
        if case["case_id"] != f"{case['family']}_n{width}" or case["initial_basis"] != 0:
            raise ValueError("invalid case identity or initial basis")
        if any(isinstance(q, bool) or not isinstance(q, int) or not 0 <= q < (1 << width) for q in queries):
            raise ValueError("query outside basis")
        if queries != sorted(set(queries)):
            raise ValueError("queries are not unique ordered indices")
        if width <= 12:
            if case["output_kind"] != "full_state" or queries != list(range(1 << width)):
                raise ValueError("small case must request entire state")
        elif case["output_kind"] != "amplitudes" or not 1 <= len(queries) <= 96:
            raise ValueError("wide case must have bounded amplitude queries")
        expected = _complex_values(case["expected_amplitudes"])
        if len(expected) != len(queries):
            raise ValueError("query/reference count mismatch")
        nonzero = sum(value != 0j for value in expected)
        if not nonzero or nonzero != case["query_nonzero_count"] or len(expected) - nonzero != case["query_zero_count"]:
            raise ValueError("invalid informative-query coverage")
        if width > 12 and case["family"] != "dense_product" and not case["query_zero_count"]:
            raise ValueError("wide sparse control must include known zeros")
        expected_status = "support_limit" if case["family"] == "dense_product" else "ok"
        if case["expected_tce_status"] != expected_status:
            raise ValueError("support-limit expectation differs")
        if abs(case["reference"]["norm_squared"] - 1) > TOLERANCE:
            raise ValueError("reference normalization failed")
        if case["output_kind"] == "full_state" and not accuracy_metrics("full_state", case["expected_amplitudes"], case["expected_amplitudes"])["pass"]:
            raise ValueError("full-state reference normalization failed")
    return cases


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def collect_source(root: Path, snapshot_revision: str | None = None,
                   snapshot_manifest: Path | None = None) -> dict:
    if (root / ".git").exists():
        if snapshot_revision or snapshot_manifest:
            raise ValueError("use actual Git provenance for a Git checkout")
        dirty = _git(root, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            raise ValueError("tracked checkout is dirty; commit changes before measuring")
        revision = _git(root, "rev-parse", "HEAD")
        tree_sha = _git(root, "rev-parse", "HEAD^{tree}")
        entries = []
        raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-s", "-z"]).decode()
        for item in raw.split("\0"):
            if item:
                metadata, path = item.split("\t", 1)
                mode, blob, stage = metadata.split()
                if stage != "0":
                    raise ValueError("unmerged index")
                entries.append({"path": path, "sha": blob, "mode": mode})
        kind, git_head = "clean_git_checkout", revision
    else:
        if snapshot_revision is None or snapshot_manifest is None:
            raise ValueError("non-Git snapshot needs verified revision and complete Git-tree manifest")
        record = json.loads(snapshot_manifest.read_text())
        if record["source_revision"] != snapshot_revision:
            raise ValueError("snapshot revision differs from supplied tree record")
        revision, tree_sha, entries = snapshot_revision, record["tree_sha"], record["files"]
        kind, git_head = "externally_verified_git_snapshot", None
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("source revision is not a full Git object id")
    files = {}
    for entry in entries:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or entry["path"] in files:
            raise ValueError("invalid or duplicate tracked path")
        path = root / relative
        if entry["mode"] == "120000":
            if not path.is_symlink():
                raise ValueError(f"expected symlink: {relative}")
            data = os.readlink(path).encode()
        else:
            if entry["mode"] not in {"100644", "100755"} or path.is_symlink():
                raise ValueError(f"unsupported Git mode: {relative}")
            data = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != entry["sha"]:
            raise ValueError(f"tracked bytes differ from Git: {relative}")
        files[str(relative)] = {"git_blob": blob, "sha256": sha256_bytes(data), "bytes": len(data), "mode": entry["mode"]}
    required = {"benchmarks/simulator_external.py", "benchmarks/_simulator_worker.py",
                "benchmarks/_simulator_cases.py", "benchmarks/_simulator_backends.py",
                "research/simulator_external_v1/inputs.json", "research/SIMULATOR_EXTERNAL_V1.md"}
    if not required <= files.keys():
        raise ValueError("source tree does not cover all study inputs/implementation")
    lock = root / "uv.lock"
    return {"kind": kind, "source_revision": revision, "tree_sha": tree_sha,
            "git_head": git_head, "tracked_dirty": False if git_head else None,
            "verified_snapshot_revision": revision if not git_head else None,
            "tracked_files": files,
            "optional_local_uv_lock_sha256": sha256_bytes(lock.read_bytes()) if lock.exists() else None}


def environment_info() -> dict:
    packages = {}
    for name in EXPECTED_PACKAGES:
        packages[name] = importlib.metadata.version(name)
    if packages != EXPECTED_PACKAGES:
        raise ValueError("installed primary versions differ from simulator_external_v1/requirements.txt")
    if sys.platform != "linux":
        raise ValueError("this V1 RSS protocol requires Linux")
    cpu_model = None
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
    cgroup_limits = {}
    for name in ("cpu.max", "memory.max", "cpuset.cpus.effective"):
        path = Path("/sys/fs/cgroup") / name
        cgroup_limits[name] = path.read_text().strip() if path.is_file() else None
    auxiliary_packages = {}
    for name in ("dill", "python-dateutil", "stevedore", "typing-extensions", "sympy", "symengine", "psutil"):
        try:
            auxiliary_packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            auxiliary_packages[name] = None
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "machine": platform.machine(), "cpu_model": cpu_model, "cpu_count": os.cpu_count(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "cgroup_limits": cgroup_limits,
            "packages": packages, "auxiliary_packages": auxiliary_packages,
            "requested_child_thread_environment": THREAD_ENV,
            "actual_native_thread_usage_independently_measured": False}


def _sample_rss(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0


def run_one(root: Path, output: Path, case: dict, item: dict,
            timeout_seconds: float = CHILD_TIMEOUT_SECONDS) -> dict:
    case_dir = output / "measurements" / item["measurement_id"]
    case_dir.mkdir(parents=True, exist_ok=False)
    circuit = {key: case[key] for key in ("width", "initial_basis", "operations", "global_phase")}
    request = {"circuit": circuit, "queries": case["queries"], "output_kind": case["output_kind"],
               "engine": item["engine"], "max_support": MAX_SUPPORT, "seed": case["seed"]}
    request_path, response_path = case_dir / "request.json", case_dir / "response.json"
    request_path.write_bytes(canonical_bytes(request) + b"\n")
    env = os.environ.copy()
    env.update(THREAD_ENV)
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + str(root / "benchmarks")
    env["PYTHONNOUSERSITE"] = "1"
    started, sampled_peak, killed_status = perf_counter(), 0, None
    final_usage = None
    with (case_dir / "stdout.txt").open("wb") as stdout, (case_dir / "stderr.txt").open("wb") as stderr:
        child = subprocess.Popen([sys.executable, str(root / "benchmarks/_simulator_worker.py"),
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
    if killed_status:
        report = {"status": killed_status, "amplitude_values": None,
                  "error": {"type": killed_status, "stage": "parent_watchdog",
                            "message": "common child resource budget exceeded"},
                  "peak_rss_bytes": sampled_peak, "peak_rss_method": "parent_sampled_50ms"}
    else:
        try:
            if child.returncode != 0:
                raise ValueError(f"worker exited with code {child.returncode}")
            report = json.loads(response_path.read_text())
            if report["status"] not in {"ok", "support_limit", "error"}:
                raise ValueError("invalid worker status")
            if report.get("engine") != item["engine"] or report.get("output_kind") != case["output_kind"]:
                raise ValueError("worker engine or output identity differs from request")
            if report["status"] == "ok":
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
        except (ValueError, KeyError, OSError) as exc:
            report = {"status": "worker_error", "amplitude_values": None,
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
                  response_sha256=sha256_bytes(response_path.read_bytes()) if response_path.exists() else None,
                  stdout=(case_dir / "stdout.txt").read_text(errors="replace"),
                  stderr=(case_dir / "stderr.txt").read_text(errors="replace"))
    report["accuracy"] = (accuracy_metrics(case["output_kind"], report.get("amplitude_values"),
                                           case["expected_amplitudes"]) if report["status"] == "ok"
                          else {"pass": False, "not_evaluated_reason": report["status"]})
    report["expected_status"] = (case["expected_tce_status"] if item["engine"].startswith("tce_") else "ok")
    report["expected_status_observed"] = report["status"] == report["expected_status"]
    if report["status"] == "ok" and not report["accuracy"]["pass"]:
        report["status"] = "accuracy_failure"
        report["expected_status_observed"] = False
    return report


def run_study(args: argparse.Namespace) -> dict:
    root = Path(__file__).resolve().parents[1]
    input_path = root / "research/simulator_external_v1/inputs.json"
    input_bytes = input_path.read_bytes()
    cases = validate_manifest(json.loads(input_bytes))
    environment = environment_info()
    source_before = collect_source(root, args.verified_snapshot_revision, args.snapshot_tree_manifest)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan, exclusions = make_plan(cases)
    started = perf_counter()
    measurements, payloads = [], {}
    report = {"schema_version": 1, "study": STUDY,
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "environment": environment,
              "source": source_before, "input_sha256": sha256_bytes(input_bytes),
              "cases": [{key: value for key, value in case.items()
                         if key not in {"operations", "expected_amplitudes"}} | {
                            "frozen_case_sha256": sha256_bytes(canonical_bytes(case)),
                            "expected_amplitudes_sha256": sha256_bytes(canonical_bytes(case["expected_amplitudes"]))}
                        for case in cases],
              "plan": plan, "predeclared_exclusions": exclusions,
              "policy": {"repeats": REPEATS, "tolerance": TOLERANCE, "max_tce_support": MAX_SUPPORT,
                         "child_timeout_seconds": CHILD_TIMEOUT_SECONDS, "rss_limit_bytes": RSS_LIMIT_BYTES,
                         "study_timeout_seconds": STUDY_TIMEOUT_SECONDS, "concurrent_children": 1,
                         "primary_timing": "one_shot_prepare_plus_execute_plus_extract",
                         "cold_wall_includes": "startup,imports,circuit_build,core,JSON_output,exit,parent_polling",
                         "mps_qualification": "zero configured truncation/no bond cap; fixed numerical SVD cleanup remains"}}
    (output / "started.json").write_bytes(canonical_bytes(report) + b"\n")
    by_id = {case["case_id"]: case for case in cases}
    for item in plan:
        remaining = STUDY_TIMEOUT_SECONDS - (perf_counter() - started)
        if remaining <= 0:
            break
        row = run_one(root, output, by_id[item["case_id"]], item, min(CHILD_TIMEOUT_SECONDS, remaining))
        values = row.pop("amplitude_values", None)
        if values is not None:
            payload_hash = sha256_bytes(canonical_bytes(values))
            payloads.setdefault(payload_hash, values)
            row["amplitudes_sha256"] = payload_hash
        else:
            row["amplitudes_sha256"] = None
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
    summary = summarize(cases, measurements)
    complete = len(measurements) == len(plan)
    observations_as_expected = complete and all(row["expected_status_observed"] for row in measurements)
    report.update(status="complete" if complete and unchanged else "incomplete",
                  measurements=measurements, amplitude_payloads=payloads, summary=summary,
                  elapsed_seconds=elapsed, source_unchanged=unchanged, source_after_error=source_after_error,
                  observations_as_expected=observations_as_expected,
                  unexecuted_measurements=plan[len(measurements):],
                  finished_at_utc=datetime.now(timezone.utc).isoformat())
    # A performance gate cannot survive an incomplete experiment or provenance failure.
    if not complete or not unchanged:
        summary["gate"]["interesting_tested_niche"] = False
        summary["gate"]["blocked_by_incomplete_or_changed_source"] = True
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
    print("SIMULATOR_EXTERNAL_COMPLETE " + json.dumps(receipt, sort_keys=True), flush=True)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--verified-snapshot-revision", help="only for a non-Git snapshot independently checked against Git")
    parser.add_argument("--snapshot-tree-manifest", type=Path, help="complete independently retrieved Git tree record")
    args = parser.parse_args()
    result = run_study(args)
    return 0 if result["status"] == "complete" and result["observations_as_expected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
