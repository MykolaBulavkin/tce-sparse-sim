"""Final common benchmark; execution requires an explicitly reviewed revision."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter, sleep
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from benchmarks._simulator_final_protocol import (
    STUDY, THREAD_ENV, RSS_LIMIT, CHILD_SECONDS, STUDY_SECONDS, TCE_CAP,
    AUTO_THRESHOLD, WORKSPACE_LIMIT, PINNED_BLOBS, CLAUDE_REVISION,
    HOLDOUT_HASH, plan_for, exclusions, expected_rows)
for name, value in THREAD_ENV.items():
    os.environ[name] = value
os.environ["QDK_PYTHON_TELEMETRY"] = "none"

from threadpoolctl import threadpool_limits, threadpool_info
from benchmarks import simulator_preparation as prev
from benchmarks._simulator_final_inputs import build_inputs
from benchmarks._simulator_final_checks import run_checks, dense_preflight

write_json, digest, _sample_rss = prev.write_json, prev.digest, prev._sample_rss
FIELDS = ("prepare_seconds", "execute_seconds", "extract_seconds", "total_seconds")
EXACT_PAIRS = (("tce_hybrid", "tce_phase_inline"), ("tce_hybrid", "tce_row_table"),
               ("tce_hybrid", "tce_affine_combined"), ("tce_hybrid", "tce_hybrid_unrolled"),
               ("tce_direct", "tce_direct_unrolled"))
ARRAY_PAIRS = ("tce_vectorized", "tce_array", "tce_auto")
EXTERNAL = ("qdk_sparse", "aer_statevector")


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
            [sys.executable, str(ROOT / "benchmarks/_simulator_final_worker.py"),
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
    threads = optional_json("threads.json")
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
            "parse_errors": parse_errors, "setup": setup, "profiles": profiles, "threads": threads,
            "stdout": (directory / "stdout.txt").read_text(errors="replace"),
            "stderr": (directory / "stderr.txt").read_text(errors="replace")}


def valid_threads(threads):
    return bool(threads and threads.get("environment") == THREAD_ENV
                and all(threads.get(when) and all(p.get("num_threads") == 1
                        for p in threads[when]) for when in ("before", "after")))


def reconcile(case, request, record, payloads):
    planned, rows = expected_rows(request), record["rows"]
    coverage = len(rows) == len(planned) and all(
        all(r.get(k) == v for k, v in item.items()) for r, item in zip(rows, planned))
    setup = record.get("setup") or {}
    items, errors = setup.get("setup", {}), setup.get("errors", {})
    base = items.get("tce_hybrid", {}).get("metadata", {})
    guard = base.get("workspace_guard_bytes")
    findings = []
    if not coverage or record["worker_status"] != "complete":
        findings.append("worker or row coverage")
    if not valid_threads(record.get("threads")):
        findings.append("thread pool evidence")
    if set(items) | set(errors) != set(request["engines"]) or set(items) & set(errors):
        findings.append("setup coverage")
    if type(guard) is not int or guard < 0:
        findings.append("missing workspace metadata")
    for engine, item in items.items():
        seconds, meta = item.get("seconds"), item.get("metadata", {})
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            findings.append("setup time " + engine)
        if engine.startswith("tce_"):
            if meta.get("structure_checked") is not True:
                findings.append("missing structure check " + engine)
            if engine not in ARRAY_PAIRS and meta.get("ordered_pair_check") not in ("exact", "support_limit"):
                findings.append("missing ordered scalar pair " + engine)
        if engine == "tce_auto" and meta.get("threshold") != AUTO_THRESHOLD:
            findings.append("auto threshold mismatch")
    for row in rows:
        e = row.get("engine")
        value = row.pop("sparse_values", None)
        row.update(state_sha256=None, accuracy=None, outcome_valid=False)
        try:
            if value is not None:
                key = digest(prev.canonical(value))
                payloads.setdefault(key, value)
                row["state_sha256"] = key
            expect_guard = (e in ("tce_vectorized", "tce_array")
                            and type(guard) is int and guard > WORKSPACE_LIMIT)
            expect_cap = case["reference_peak_support"] > TCE_CAP and e not in EXTERNAL
            expected = "workspace_limit" if expect_guard else "support_limit" if expect_cap else "ok"
            row["expected_status"] = expected
            if row.get("status") != expected:
                raise ValueError("unexpected outcome: " + str(row.get("status")) + " expected " + expected)
            if expected != "ok":
                if value is not None or not row.get("error"):
                    raise ValueError("invalid expected rejection")
                if expected == "workspace_limit" and row["error"].get("message") != str(guard):
                    raise ValueError("workspace limit identity")
                row["outcome_valid"] = True
                continue
            row["accuracy"] = prev.accuracy_metrics(value, case["expected_sparse_state"], case["width"])
            if not row["accuracy"]["pass"]:
                raise ValueError("independent reference mismatch")
            t, wall = row["timings"], row["call_seconds"]
            vals = [t[k] for k in FIELDS]
            if (any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in vals + [wall])
                    or vals[3] <= 0 or not math.isclose(sum(vals[:3]), vals[3], rel_tol=1e-8, abs_tol=1e-8)
                    or vals[3] > wall + 1e-8
                    or (vals[0] != 0 if request["mode"] == "prepared_public" else vals[0] <= 0)):
                raise ValueError("timing arithmetic")
            peak = row["peak_support"]
            if e not in EXTERNAL:
                if type(peak) is not int or not len(value) <= peak <= TCE_CAP:
                    raise ValueError("invalid peak support")
            elif peak is not None:
                raise ValueError("external peak not measured")
            meta = items[e]["metadata"]
            if row["execution_path"] != meta["execution_path"]:
                raise ValueError("execution path mismatch")
            if e == "tce_auto":
                fallback = guard > WORKSPACE_LIMIT
                steps = row.get("array_steps_used")
                if (row["execution_path"] != ("scalar_workspace_fallback" if fallback else "tce_auto")
                        or type(steps) is not int or not 0 <= steps <= base["steps"]
                        or (fallback and steps != 0)):
                    raise ValueError("auto path/step count")
            row["outcome_valid"] = True
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            row["validation_error"] = str(exc)
            findings.append(f"{row.get('index')} {e}: {exc}")
    by = {(r.get("index"), r.get("engine")): r for r in rows}
    pairs = 0
    for i in range(request["warmups"] + request["repeats"]):
        for left, right in EXACT_PAIRS + tuple(("tce_hybrid", e) for e in ARRAY_PAIRS):
            a, b = by.get((i, left)), by.get((i, right))
            if not a or not b or not a.get("outcome_valid") or not b.get("outcome_valid"):
                continue
            if a["status"] != "ok" or b["status"] != "ok":
                continue
            try:
                if a["peak_support"] != b["peak_support"]:
                    raise ValueError("pair peak differs")
                exact = ((left, right) in EXACT_PAIRS
                         or (right == "tce_auto" and b.get("array_steps_used") == 0))
                if exact:
                    if a["state_sha256"] != b["state_sha256"]:
                        raise ValueError("exact pair differs")
                    b["pair_kind"] = "exact"
                else:
                    av, bv = payloads[a["state_sha256"]], payloads[b["state_sha256"]]
                    if [v[0] for v in av] != [v[0] for v in bv]:
                        raise ValueError("pair support differs")
                    pair = prev.accuracy_metrics(bv, av, case["width"])
                    b["pair_accuracy"], b["pair_kind"] = pair, "tolerance"
                    if not pair["pass"]:
                        raise ValueError("pair tolerance")
                pairs += 1
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                b["outcome_valid"] = False
                findings.append(f"{i} {right}: {exc}")
    record.update(coverage_complete=coverage, pair_checks=pairs, findings=findings,
                  valid=not findings and all(r["outcome_valid"] for r in rows))


def summarize(record, request):
    result = {}
    for engine in request["engines"]:
        rows = [r for r in record["rows"] if r.get("engine") == engine]
        measured = [r for r in rows if r.get("measured")]
        valid = (record["valid"] and len(measured) == request["repeats"]
                 and len(rows) == request["warmups"] + request["repeats"]
                 and all(r.get("outcome_valid") and r.get("status") == "ok" for r in rows))
        item = {"observations": len(measured), "complete_and_accurate": valid,
                "status_counts": dict(Counter(r.get("status", "missing") for r in rows)),
                "one_time_setup": (record.get("setup") or {}).get("setup", {}).get(engine)}
        if valid:
            for field in FIELDS:
                item[field] = prev.stats([r["timings"][field] for r in measured])
            item["call_seconds"] = prev.stats([r["call_seconds"] for r in measured])
        result[engine] = item
    return result


def write_tables(output, report):
    by_id = {c["case_id"]: c for c in report["cases"]}
    fields = ["case_id", "role", "width", "gates", "support", "mode", "engine",
              "cell_valid", "complete_and_accurate", "observations", "status_counts",
              "core_median_ms", "core_iqr_ms", "core_q1_ms", "core_q3_ms",
              "core_min_ms", "core_max_ms", "prepare_median_ms", "execute_median_ms",
              "extract_median_ms", "call_median_ms", "setup_ms"]
    with (output / "tables.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for cell in report["cells"]:
            req = cell["request"]
            c = by_id[req["case_id"]]
            for engine, s in cell["summary"].items():
                core = s.get("total_seconds", {})
                row = {"case_id": c["case_id"], "role": c["evaluation_role"], "width": c["width"],
                       "gates": len(c["operations"]), "support": len(c["expected_sparse_state"]),
                       "mode": req["mode"], "engine": engine, "cell_valid": cell["record"]["valid"],
                       "complete_and_accurate": s["complete_and_accurate"],
                       "observations": s["observations"], "status_counts": json.dumps(s["status_counts"], sort_keys=True)}
                for k in ("median", "iqr", "q1", "q3", "min", "max"):
                    row[f"core_{k}_ms"] = core[k] * 1000 if k in core else None
                for field in ("prepare", "execute", "extract", "call"):
                    t = s.get(field + "_seconds", {})
                    row[field + "_median_ms"] = t["median"] * 1000 if "median" in t else None
                setup = s.get("one_time_setup") or {}
                row["setup_ms"] = setup["seconds"] * 1000 if "seconds" in setup else None
                writer.writerow(row)


def run(output, reviewed_revision):
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise ValueError("requires Linux and Python 3.12")
    source = prev.collect_source(ROOT)
    if source["source_revision"] != reviewed_revision:
        raise ValueError("HEAD differs from explicitly reviewed revision")
    for path, sha in PINNED_BLOBS.items():
        if source["tracked_files"][path]["git_blob"] != sha:
            raise ValueError("frozen source blob differs: " + path)
    environment = prev.environment_info()
    from importlib.metadata import version
    if version("threadpoolctl") != "3.6.0":
        raise ValueError("threadpoolctl version differs")
    environment["packages"]["threadpoolctl"] = version("threadpoolctl")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "preparation_started.json", {"source": source,
        "reviewed_revision": reviewed_revision, "auto_threshold": AUTO_THRESHOLD,
        "holdout_design_sha256": HOLDOUT_HASH})
    try:
        with threadpool_limits(limits=1):
            pools = threadpool_info()
            if not pools or any(p.get("num_threads") != 1 for p in pools):
                raise ValueError("parent detected pools not single-threaded")
            checks = run_checks()
            cases, preflight = build_inputs(ROOT)
            checks["dense_preflight"] = dense_preflight(preflight)
            checks["parent_threadpools"] = threadpool_info()
        plan, preplan = plan_for(cases), plan_for(preflight, preflight=True)
        if len(plan) != 112 or len(preplan) != 14:
            raise ValueError("frozen plan cell count differs")
        manifest = {"study": STUDY, "schema_version": 1, "holdout_design_sha256": HOLDOUT_HASH,
                    "auto_threshold": AUTO_THRESHOLD, "claude_revision": CLAUDE_REVISION,
                    "cases": cases, "preflight_cases": preflight}
        raw_input = prev.canonical(manifest) + b"\n"
        packed_input = gzip.compress(raw_input, mtime=0)
        (output / "inputs.json.gz").write_bytes(packed_input)
    except Exception:
        write_json(output / "preparation_error.json", {"traceback": traceback.format_exc()})
        raise
    policy = {"auto_threshold": AUTO_THRESHOLD, "threshold_selection": "fixed prior tuning, no refit",
              "thread_environment": THREAD_ENV, "warmups": 5, "repeats": 25,
              "child_seconds": CHILD_SECONDS, "study_seconds": STUDY_SECONDS,
              "rss_limit": RSS_LIMIT, "workspace_limit": WORKSPACE_LIMIT, "support_cap": TCE_CAP,
              "quantiles": "inclusive", "scope": "final descriptive common public comparison"}
    write_json(output / "started.json", {"source": source, "environment": environment,
        "checks": checks, "policy": policy, "input_sha256": digest(packed_input),
        "plan": plan, "preflight_plan": preplan})
    started = perf_counter()
    payloads, cells, preflight_cells = {}, [], []
    by_id = {c["case_id"]: c for c in cases}
    pre_by_id = {c["case_id"]: c for c in preflight}

    def execute(req, directory, c, seconds):
        record = run_worker(directory, req, seconds)
        reconcile(c, req, record, payloads)
        return {"request": req, "record": record, "summary": summarize(record, req)}

    for i, req in enumerate(preplan):
        remaining = STUDY_SECONDS - (perf_counter() - started)
        if remaining <= 0:
            break
        cell = execute(req, output / f"preflight_{i:02d}", pre_by_id[req["case_id"]],
                       min(remaining, CHILD_SECONDS))
        preflight_cells.append(cell)
        print("PREFLIGHT", req["case_id"], req["mode"], cell["record"]["valid"], flush=True)
        if not cell["record"]["valid"]:
            break
    preflight_pass = len(preflight_cells) == len(preplan) and all(c["record"]["valid"] for c in preflight_cells)
    if preflight_pass:
        for i, req in enumerate(plan):
            remaining = STUDY_SECONDS - (perf_counter() - started)
            if remaining <= 0:
                break
            cell = execute(req, output / f"cell_{i:03d}", by_id[req["case_id"]], min(remaining, CHILD_SECONDS))
            cells.append(cell)
            print("FINAL", i + 1, "/", len(plan), req["case_id"], req["mode"],
                  cell["record"]["worker_status"], cell["record"]["valid"], flush=True)
    try:
        unchanged = prev.collect_source(ROOT) == source
        source_error = None
    except Exception as exc:
        unchanged, source_error = False, str(exc)
    input_unchanged = digest((output / "inputs.json.gz").read_bytes()) == digest(packed_input)
    complete = preflight_pass and len(cells) == len(plan)
    expected = complete and all(c["record"]["valid"] for c in cells)
    status = ("complete" if expected and unchanged and input_unchanged else
              "complete_with_findings" if complete else "incomplete_or_failed")
    counts = Counter(r.get("status", "missing") for c in cells for r in c["record"]["rows"])
    measured = sum(r.get("measured") is True for c in cells for r in c["record"]["rows"])
    report = {"study": STUDY, "schema_version": 1, "source": source,
              "reviewed_revision": reviewed_revision, "source_unchanged": unchanged,
              "source_after_error": source_error, "environment": environment, "checks": checks,
              "policy": policy, "input_sha256": digest(packed_input),
              "input_json_sha256": digest(raw_input), "input_unchanged": input_unchanged,
              "holdout_design_sha256": HOLDOUT_HASH, "claude_revision": CLAUDE_REVISION,
              "cases": cases, "preflight_cases": preflight, "preflight": preflight_cells,
              "preflight_plan": preplan, "preflight_pass": preflight_pass,
              "plan": plan, "exclusions": exclusions(cases), "cells": cells,
              "unexecuted_cells": plan[len(cells):], "sparse_payloads": payloads,
              "status_counts": dict(counts), "all_outcomes_expected": expected,
              "elapsed_seconds": perf_counter() - started, "status": status}
    raw = prev.canonical(report) + b"\n"
    packed = gzip.compress(raw, mtime=0)
    (output / "report.json").write_bytes(raw)
    (output / "report.json.gz").write_bytes(packed)
    write_tables(output, report)
    receipt = {"status": status, "cases": len(cases), "planned_cells": len(plan),
               "completed_cells": len(cells), "planned_measured_rows": sum(r["repeats"] * len(r["engines"]) for r in plan),
               "measured_timing_rows": measured, "preflight_pass": preflight_pass,
               "status_counts": dict(counts), "auto_threshold": AUTO_THRESHOLD,
               "holdout_design_sha256": HOLDOUT_HASH, "source_revision": source["source_revision"],
               "source_unchanged": unchanged, "input_unchanged": input_unchanged,
               "input_sha256": digest(packed_input), "sha256": digest(raw), "gzip_sha256": digest(packed),
               "tables_sha256": digest((output / "tables.csv").read_bytes()),
               "elapsed_seconds": report["elapsed_seconds"], "report": str(output / "report.json")}
    write_json(output / "receipt.json", receipt)
    print("SIMULATOR_FINAL_V1_COMPLETE " + json.dumps(receipt, sort_keys=True), flush=True)
    return 0 if status == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed-revision", required=True,
                        help="Full HEAD SHA accepted by owner after Claude review")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    return run(args.output.resolve(), args.reviewed_revision)


if __name__ == "__main__":
    raise SystemExit(main())
