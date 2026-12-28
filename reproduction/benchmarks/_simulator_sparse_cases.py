"""Frozen complete-sparse-state inputs for the independent sparse comparison.

Historical anchors copy exact circuits and complete references from the frozen
scaling manifest. Fresh cases have no measured performance history. Their
references use independent basis trajectories or literal complex gates, never
TCE or the external contender. Creating inputs is not a contender benchmark.

Basis labels are arbitrary-precision Python integers. Canonical sparse states
are sorted triples [basis, real, imaginary], with exact zeros omitted. Do not
round-trip these labels through JavaScript Number or fixed-width integers.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import cmath
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._simulator_scaling_cases import (
    AFFINE_GATES,
    _literal_reference,
    _longest_affine_run,
    _monomial_reference,
    circuit_from_record,
)


STUDY = "tce-simulator-sparse-v1"
SCHEMA_VERSION = 1
OUTPUT_KIND = "full_sparse_state"
MAX_TCE_SUPPORT = 4096
REFERENCE_SUPPORT_CAP = 8192
ANCHOR_INPUT_PATH = "research/simulator_scaling_v1/inputs.json.gz"
ANCHOR_INPUT_SHA256 = "26651489651b76c8351fe1dda4e88f7b41bcc3a05134fb429bd0717e9de52643"
INPUT_PATH = "research/simulator_sparse_v1/inputs.json.gz"
FRESH_FAMILIES = (
    "nonrepeated_monomial",
    "fragmented_monomial",
    "bounded_interference",
)
FRESH_SEEDS = {
    "nonrepeated_monomial": (104729, 130363),
    "fragmented_monomial": (155921, 181081),
    "bounded_interference": (207073, 233021),
}
_HISTORICAL_SPECS = (
    ("generic_n10_s64", "generic", "anchor", 10, 64, 2026123177),
    ("generic_n128_s64", "generic", "anchor", 128, 64, 2026127543),
    ("generic_n256_s64", "generic", "anchor", 256, 64, 2026132279),
    ("generic_n64_s4096", "generic", "anchor", 64, 4096, 2026125175),
    ("repeated_n10_s64", "repeated", "anchor", 10, 64, 2026133177),
    ("repeated_n128_s64", "repeated", "anchor", 128, 64, 2026137543),
    ("repeated_n256_s64", "repeated", "anchor", 256, 64, 2026142279),
    ("repeated_n64_s4096", "repeated", "anchor", 64, 4096, 2026135175),
    ("short_interrupted_n64", "short_interrupted", "control", 64, 64, 2026145175),
    ("dense_mixed_n12", "dense_mixed", "control", 12, 4096, 2026153251),
    ("ghz_phase_n256", "ghz_phase", "control", 256, 2, 2026172279),
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _spec(case_id: str, family: str, role: str, width: int,
          target_support: int, seed: int) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "family": family,
        "role": role,
        "gate_eligible": role == "fresh",
        "width": width,
        "initial_basis": 0,
        "target_support": target_support,
        "seed": seed,
        "expected_tce_status": "support_limit" if target_support > MAX_TCE_SUPPORT else "ok",
        "output_kind": OUTPUT_KIND,
    }


def case_specs() -> list[dict[str, Any]]:
    """The exact 18-cell matrix; no backend outcome determines case selection."""
    result = [_spec(*entry) for entry in _HISTORICAL_SPECS]
    result.append(_spec("dense_product_n13", "dense_product", "control", 13, 8192, 259033))
    for family in FRESH_FAMILIES:
        for seed in FRESH_SEEDS[family]:
            result.append(_spec(
                f"{family}_n64_seed{seed}", family, "fresh", 64,
                1024 if family == "bounded_interference" else 64, seed,
            ))
    return result


def _op(name: str, *wires: int, angle: float | None = None) -> dict[str, Any]:
    return {"name": name, "wires": list(wires),
            "params": [] if angle is None else [float(angle)]}


def _signed_angle(rng: random.Random) -> float:
    return rng.choice((-1.0, 1.0)) * rng.uniform(0.19, 1.31)


def _affine_stream(width: int, count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Independent operations/angles; no fixed repeated motif is replayed."""
    names = ("x", "cx", "cx", "swap", "rz", "rzz", "rzz", "p")
    result = []
    for _ in range(count):
        name = rng.choice(names)
        wires = rng.sample(range(width), 2) if name in {"cx", "swap", "rzz"} else [rng.randrange(width)]
        result.append(_op(name, *wires,
                          angle=_signed_angle(rng) if name in {"rz", "rzz", "p"} else None))
    return result


def fresh_program(family: str, width: int, seed: int, *,
                  preparation_qubits: int = 6, block_length: int = 512,
                  blocks: int = 4) -> tuple[list[dict[str, Any]], float, int]:
    """Build a fresh circuit; small alternate dimensions are correctness fixtures.

    Interference blocks act on already active physical wires. Each RY/RZ/RY
    triple is one two-by-two transform for each pair x/x^mask, so its peak and
    final support can at most double. Starting at 64, four triples give a
    structural upper bound of 1024, including intermediate single-gate states.
    The frozen seeds are independently checked to attain that final support.
    """
    if (family not in FRESH_FAMILIES or not 3 <= width <= 256
            or not 1 <= preparation_qubits <= width or block_length < 1 or blocks < 1):
        raise ValueError("invalid fresh circuit dimensions or family")
    rng = random.Random(seed)
    phase = _signed_angle(rng)
    operations = [_op("ry", wire, angle=rng.uniform(0.75, 1.25))
                  for wire in range(preparation_qubits)]
    fanout = [_op("cx", wire % preparation_qubits, wire)
              for wire in range(preparation_qubits, width)]
    if family == "fragmented_monomial":
        body = fanout + _affine_stream(width, block_length * blocks, rng)
        for start in range(0, len(body), 3):
            operations.extend(body[start:start + 3])
            operations.append(_op("ccx", *rng.sample(range(width), 3)))
    else:
        operations.extend(fanout)
        for _ in range(blocks):
            operations.extend(_affine_stream(width, block_length, rng))
            operations.append(_op("ccx", *rng.sample(range(width), 3)))
            if family == "bounded_interference":
                wire = rng.randrange(width)
                operations.extend((
                    _op("ry", wire, angle=rng.uniform(0.40, 0.90)),
                    _op("rz", wire, angle=_signed_angle(rng)),
                    _op("ry", wire, angle=rng.uniform(0.30, 0.80)),
                ))
    return operations, phase, preparation_qubits


def _state_triples(state: dict[int, complex], width: int) -> list[list[int | float]]:
    result = []
    for label, value in sorted(state.items()):
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < 1 << width:
            raise ValueError("invalid complete sparse-state label")
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("nonfinite reference amplitude")
        if value != 0j:
            result.append([label, float(value.real), float(value.imag)])
    return result


def _record(spec: dict[str, Any], operations: list[dict[str, Any]], phase: float,
            preparation_qubits: int, state: dict[int, complex], peak: int,
            method: str) -> dict[str, Any]:
    values = _state_triples(state, spec["width"])
    norm = math.fsum(real * real + imag * imag for _, real, imag in values)
    if len(values) != spec["target_support"] or abs(norm - 1.0) > 1e-8:
        raise ValueError(f"reference support/norm differs for {spec['case_id']}")
    if not len(values) <= peak <= REFERENCE_SUPPORT_CAP:
        raise ValueError("invalid complete reference peak support")
    active_wires = sorted({wire for op in operations for wire in op["wires"]})
    if active_wires != list(range(spec["width"])):
        raise ValueError("every declared wire must participate")
    reference = {
        "method": method,
        "peak_support": peak,
        "final_support": len(values),
        "norm_squared": norm,
        "minimum_nonzero_abs": min(math.hypot(real, imag) for _, real, imag in values),
        "global_phase_included": True,
        "pruning": "exact_zero_only",
        "support_cap": REFERENCE_SUPPORT_CAP,
        "state_encoding": "sorted_basis_real_imag_triples",
    }
    return dict(
        spec,
        schema_version=SCHEMA_VERSION,
        operations=operations,
        global_phase=phase,
        operation_count=len(operations),
        state_preparation_gates=preparation_qubits,
        initial_support=1 << preparation_qubits,
        reference_peak_support=peak,
        expected_sparse_state=values,
        expected_sparse_state_sha256=hashlib.sha256(canonical_bytes(values)).hexdigest(),
        reference=reference,
        active_wires=active_wires,
        max_affine_run=_longest_affine_run(operations),
        non_affine_gate_count=sum(op["name"] not in AFFINE_GATES for op in operations),
        monomial_after_preparation=all(op["name"] in AFFINE_GATES | {"ccx"}
                                       for op in operations[preparation_qubits:]),
    )


def _historical_records(root: Path) -> dict[str, dict[str, Any]]:
    raw = (root / ANCHOR_INPUT_PATH).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ANCHOR_INPUT_SHA256:
        raise ValueError("historical scaling manifest does not match its frozen hash")
    document = json.loads(gzip.decompress(raw))
    if document.get("study") != "tce-simulator-scaling-v1" or document.get("schema_version") != 1:
        raise ValueError("unexpected historical manifest identity")
    return {case["case_id"]: case for case in document["cases"]}


def build_cases(root: Path | None = None) -> list[dict[str, Any]]:
    root = root or Path(__file__).resolve().parents[1]
    historical = _historical_records(root)
    result = []
    for spec in case_specs():
        case_id, family = spec["case_id"], spec["family"]
        if case_id in historical:
            source = historical[case_id]
            if any(source[key] != spec[key] for key in ("family", "width", "seed", "target_support")):
                raise ValueError("historical anchor metadata differs")
            triples = source["reference"]["full_sparse_state"]
            if triples is None:
                raise ValueError("selected historical case has no complete sparse reference")
            state = {label: complex(real, imag) for label, real, imag in triples}
            record = _record(
                spec, deepcopy(source["operations"]), source["global_phase"],
                source["state_preparation_gates"], state, source["reference"]["peak_support"],
                "copied_frozen_scaling_reference:" + source["reference"]["method"],
            )
            # These outputs change to full sparse states, while the actual
            # logical circuit, initial basis, angles and global phase do not.
            if record["expected_sparse_state"] != triples:
                raise ValueError("copying changed the historical sparse reference")
            record.update(
                anchor_input_path=ANCHOR_INPUT_PATH,
                anchor_input_hash=ANCHOR_INPUT_SHA256,
                anchor_case_id=case_id,
                anchor_case_sha256=hashlib.sha256(canonical_bytes(source)).hexdigest(),
                anchor_reference_method=source["reference"]["method"],
            )
        elif family == "dense_product":
            rng = random.Random(spec["seed"])
            width = spec["width"]
            phase = _signed_angle(rng)
            angles = [_signed_angle(rng) for _ in range(width)]
            operations = ([_op("h", wire) for wire in range(width)]
                          + [_op("rz", wire, angle=angle) for wire, angle in enumerate(angles)])
            scale = 2.0 ** (-width / 2)
            state = {
                label: scale * cmath.exp(1j * (phase + math.fsum(
                    angle * (((label >> wire) & 1) - 0.5)
                    for wire, angle in enumerate(angles))))
                for label in range(1 << width)
            }
            record = _record(spec, operations, phase, width, state, 1 << width,
                             "analytic_dense_product_complete_sparse_state")
            record["reference"]["pruning"] = "none_analytic"
        else:
            operations, phase, preparation_qubits = fresh_program(family, spec["width"], spec["seed"])
            if family == "bounded_interference":
                state, peak = _literal_reference(operations, phase, cap=REFERENCE_SUPPORT_CAP)
                if peak > (1 << preparation_qubits) * (1 << 4):
                    raise ValueError("bounded-interference support exceeds its structural bound")
                method = "independent_literal_complex_gate_interpreter"
            else:
                state = _monomial_reference(spec["width"], operations, phase,
                                            1 << preparation_qubits)
                peak = len(state)
                method = "independent_monomial_trajectories_with_compensated_phase"
            record = _record(spec, operations, phase, preparation_qubits, state, peak, method)
            record["fresh_design"] = {
                "independent_affine_block_length": 512,
                "block_count": 4,
                "identical_motif_replay": False,
                "maximum_affine_run_target": 3 if family == "fragmented_monomial" else None,
                "post_preparation_mixing_triples": 4 if family == "bounded_interference" else 0,
                "mixing_targets": "already_active_physical_wires" if family == "bounded_interference" else None,
                "structural_support_upper_bound": 1024 if family == "bounded_interference" else 64,
                "seed_selection": "fixed_before_any_contender_execution",
            }
        result.append(record)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(INPUT_PATH))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    document = {"study": STUDY, "schema_version": SCHEMA_VERSION, "cases": build_cases()}
    raw = canonical_bytes(document) + b"\n"
    packed = gzip.compress(raw, mtime=0)
    if gzip.decompress(packed) != raw:
        raise ValueError("input compression roundtrip failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(packed)
    print(json.dumps({
        "cases": len(document["cases"]), "bytes": len(packed),
        "sha256": hashlib.sha256(packed).hexdigest(), "json_bytes": len(raw),
        "json_sha256": hashlib.sha256(raw).hexdigest(),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
