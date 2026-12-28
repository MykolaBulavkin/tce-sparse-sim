"""Verify a curated snapshot; do not require access to the original repository."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

MEASURED_REVISION = "8b03cc40c22c2a952c5752f2e4f277be55590f76"
INPUT_GZIP_SHA = "fe1be8f7eddcc662ba8705cb355d9f071d96cbaf9028c2a380e7f7f1ec723e27"
INPUT_JSON_SHA = "0c52a384fddbec71b37641cbdf13e961bf996591db6d200aaf7a64f09b5694f1"
HOLDOUT_SHA = "f372191cfb42eed49dbd4f036165e8eb062448b0e14ac6ae593cd9d57cf7ce38"


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def git_blob(value):
    return hashlib.sha1(b"blob " + str(len(value)).encode("ascii") + b"\0" + value).hexdigest()


def collect_snapshot(root):
    root = Path(root).resolve()
    manifest_path = root / "SOURCE_MANIFEST.json"
    if manifest_path.is_symlink():
        raise ValueError("manifest symlink")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest["measured_revision"] != MEASURED_REVISION:
        raise ValueError("unexpected original measured revision")
    records = {}
    for entry in manifest["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) in records:
            raise ValueError("unsafe/duplicate snapshot path")
        path = root / relative
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError("invalid snapshot file: " + str(relative))
        data = path.read_bytes()
        if git_blob(data) != entry["git_blob"] or len(data) != entry["bytes"]:
            raise ValueError("snapshot byte identity differs: " + str(relative))
        records[str(relative)] = {"git_blob": entry["git_blob"], "sha256": sha256(data),
                                  "bytes": len(data), "mode": entry["mode"]}
    # Detect extra Python source in the import roots; do not scan results or venvs.
    for name in ("src", "benchmarks", "tests"):
        for path in (root / name).rglob("*.py"):
            if str(path.relative_to(root)) not in records:
                raise ValueError("unexpected source in snapshot import roots")
    return {"kind": "curated_portable_snapshot",
            "source_revision": sha256(raw),
            "original_measured_revision": MEASURED_REVISION,
            "tree_sha": None, "git_head": None, "tracked_dirty": None,
            "tracked_files": records, "snapshot_manifest_sha256": sha256(raw)}


def build_inputs(root):
    data = (Path(root) / "inputs.json.gz").read_bytes()
    if sha256(data) != INPUT_GZIP_SHA:
        raise ValueError("archived compressed input differs")
    raw = gzip.decompress(data)
    if sha256(raw) != INPUT_JSON_SHA:
        raise ValueError("archived input JSON differs")
    doc = json.loads(raw)
    if (doc["study"] != "tce-simulator-final-v1"
            or doc["schema_version"] != 1 or doc["auto_threshold"] != 8
            or doc["holdout_design_sha256"] != HOLDOUT_SHA
            or len(doc["cases"]) != 70 or len(doc["preflight_cases"]) != 7):
        raise ValueError("archived corpus identity differs")
    return doc["cases"], doc["preflight_cases"]
