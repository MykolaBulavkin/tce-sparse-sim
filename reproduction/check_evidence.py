"""Offline release checks; standard library only, no simulation or timing."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import io
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from benchmarks._portable_snapshot import build_inputs, collect_snapshot, sha256, INPUT_GZIP_SHA

REPORT_SHA = "2df12f227b5b09583893766401909884bd9070fa72aa4aea05e71a3e25c2a55d"
REPORT_GZIP_SHA = "fe809e2cb841163aa99872958f463f4b4f5aa78f764a43b12e3414cc8659a74d"
TABLES_HOST_SHA = "00f7c9d54749fd94bf97a9e5ff7dd0d5c9224f0442faac735c14780b121a1a7d"
TABLES_GIT_SHA = "b541f27a011d9010771a69641c061f3189c77e404e850b185e4262afd0e74ca3"
FIELDS = ("prepare_seconds", "execute_seconds", "extract_seconds", "total_seconds")
HEADER = ["case_id", "role", "width", "gates", "support", "mode", "engine",
          "cell_valid", "complete_and_accurate", "observations", "status_counts",
          "core_median_ms", "core_iqr_ms", "core_q1_ms", "core_q3_ms",
          "core_min_ms", "core_max_ms", "prepare_median_ms", "execute_median_ms",
          "extract_median_ms", "call_median_ms", "setup_ms"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stats(values):
    a = sorted(values)
    q1, _, q3 = statistics.quantiles(a, n=4, method="inclusive") if len(a) > 1 else (a[0],) * 3
    return {"n": len(a), "min": a[0], "q1": q1, "median": statistics.median(a),
            "q3": q3, "iqr": q3 - q1, "max": a[-1]}


def recompute_summary(cell):
    req, record = cell["request"], cell["record"]
    result = {}
    for engine in req["engines"]:
        rows = [r for r in record["rows"] if r["engine"] == engine]
        measured = [r for r in rows if r["measured"]]
        valid = (record["valid"] and len(measured) == req["repeats"]
                 and len(rows) == req["warmups"] + req["repeats"]
                 and all(r["outcome_valid"] and r["status"] == "ok" for r in rows))
        s = {"observations": len(measured), "complete_and_accurate": valid,
             "status_counts": dict(Counter(r["status"] for r in rows)),
             "one_time_setup": record["setup"]["setup"].get(engine)}
        if valid:
            for field in FIELDS:
                s[field] = stats([r["timings"][field] for r in measured])
            s["call_seconds"] = stats([r["call_seconds"] for r in measured])
        result[engine] = s
    require(result == cell["summary"], "stored summary differs: " + req["case_id"])
    return result


def table_bytes(report, line_end):
    by_id = {c["case_id"]: c for c in report["cases"]}
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=HEADER, lineterminator=line_end)
    writer.writeheader()
    for cell in report["cells"]:
        req = cell["request"]
        c = by_id[req["case_id"]]
        for engine, s in recompute_summary(cell).items():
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
    return stream.getvalue().encode("utf-8")


def verify_report(path, expected_gzip, expected_raw):
    packed = path.read_bytes()
    require(sha256(packed) == expected_gzip, "report gzip hash differs")
    raw = gzip.decompress(packed)
    require(sha256(raw) == expected_raw, "report JSON hash differs")
    doc = json.loads(raw)
    cases, preflight = build_inputs(ROOT)
    require(doc["cases"] == cases and doc["preflight_cases"] == preflight, "report input mismatch")
    require(doc["input_sha256"] == INPUT_GZIP_SHA and doc["status"] == "complete_with_findings"
            and len(doc["cells"]) == 112 and len(doc["preflight"]) == 14
            and sum(c["record"]["valid"] for c in doc["cells"]) == 110, "study identity mismatch")
    require(sum(len(c["record"]["rows"]) for c in doc["cells"]) == 32640, "main row count differs")
    require(sum(r["measured"] for c in doc["cells"] for r in c["record"]["rows"]) == 27200,
            "measured row count differs")
    require(sum(len(c["record"]["findings"]) for c in doc["cells"]) == 120, "findings count differs")
    return doc


# No reclassification, renormalization, tolerance adjustment, or timing edits.
# Remove only private provenance/host log fields. A separate human privacy
# review of the resulting draft is still mandatory before publication.
def redact(value):
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()
                if k not in {"stdout", "stderr", "traceback", "filepath", "executable", "report"}}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def export_draft(output, doc, source, crlf, lf):
    output.mkdir(parents=True, exist_ok=False)
    original_source = doc["source"]
    projected = redact({k: v for k, v in doc.items() if k != "source"})
    projected["source"] = {
        "kind": "public_evidence_projection",
        "original_measured_revision": original_source["source_revision"],
        "original_tree_sha": original_source["tree_sha"],
        "original_tracked_file_count": len(original_source["tracked_files"]),
        "source_manifest_sha256": source["snapshot_manifest_sha256"],
    }
    data = json.dumps(projected, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    packed = gzip.compress(data, mtime=0)
    # Confirm numeric tables are still exactly reproducible after projection.
    require(table_bytes(projected, "\n") == lf, "projection changed timing table")
    require(table_bytes(projected, "\r\n") == crlf, "projection changed host table")
    (output / "report.json.gz").write_bytes(packed)
    (output / "tables.csv").write_bytes(lf)
    manifest = {"schema_version": 1, "kind": "reviewable_release_evidence_draft",
                "publication_approved": False, "original_report_gzip_sha256": REPORT_GZIP_SHA,
                "original_report_json_sha256": REPORT_SHA, "original_tables_crlf_sha256": TABLES_HOST_SHA,
                "tables_lf_sha256": TABLES_GIT_SHA, "input_sha256": INPUT_GZIP_SHA,
                "projected_report_gzip_sha256": sha256(packed), "projected_report_json_sha256": sha256(data),
                "removed_fields": ["source full private tree", "stdout", "stderr", "traceback",
                                   "filepath", "executable", "report"],
                "statement": "Numerical rows, states, sample summaries and invalid cells preserved; private provenance and log fields removed. Not the original raw-byte artifact."}
    (output / "provenance.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner-report", type=Path)
    p.add_argument("--export-draft", type=Path)
    p.add_argument("--public-evidence", type=Path, help="Recheck a previously exported projection")
    args = p.parse_args()
    source = collect_snapshot(ROOT)
    cases, preflight = build_inputs(ROOT)
    result = {"snapshot_files": len(source["tracked_files"]), "snapshot_sha256": source["source_revision"],
              "cases": len(cases), "preflight_cases": len(preflight), "simulations": 0}
    require(not (args.owner_report and args.public_evidence), "select one report source")
    if args.public_evidence:
        provenance = json.loads((args.public_evidence / "provenance.json").read_bytes())
        require(provenance["original_report_gzip_sha256"] == REPORT_GZIP_SHA
                and provenance["original_report_json_sha256"] == REPORT_SHA, "projection provenance differs")
        doc = verify_report(args.public_evidence / "report.json.gz",
                            provenance["projected_report_gzip_sha256"], provenance["projected_report_json_sha256"])
    elif args.owner_report:
        doc = verify_report(args.owner_report, REPORT_GZIP_SHA, REPORT_SHA)
    else:
        require(not args.export_draft, "owner report required for export")
        doc = None
    if doc is not None:
        crlf, lf = table_bytes(doc, "\r\n"), table_bytes(doc, "\n")
        require(sha256(crlf) == TABLES_HOST_SHA and sha256(lf) == TABLES_GIT_SHA, "table hashes differ")
        result.update(cells=112, accepted_cells=110, measured_rows=27200,
                      tables_host_sha256=sha256(crlf), tables_lf_sha256=sha256(lf))
        if args.export_draft:
            require(args.owner_report is not None, "only original report can be projected")
            manifest = export_draft(args.export_draft, doc, source, crlf, lf)
            result["draft_report_sha256"] = manifest["projected_report_gzip_sha256"]
        if args.public_evidence:
            require((args.public_evidence / "tables.csv").read_bytes() == lf, "projection CSV bytes differ")
    print("TCE_RELEASE_REPRODUCTION_CHECK " + json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
