"""Frozen exact-support inputs for the separate simulator scaling study.

The generic/repeated families are NEW inputs: generic RY product preparation,
then monomial gates only.  X/CX/SWAP/CCX permute occupied basis labels and
RZ/RZZ/P change phases.  Thus support is exactly 2**k with no later branching
or cancellation.  These are not the earlier amplitude-branching families.

References do not import TCE.  Every occupied label is propagated independently
with its product weight and a compensated phase sum.  Complete sparse tables,
including the 8192-entry overflow cases, are retained before any backend run.
JSON basis indices are arbitrary-precision integers; parse them in Python,
never through a JavaScript Number.  Integer bit i denotes Qiskit wire i.
"""

from __future__ import annotations

import argparse
import cmath
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from qiskit import QuantumCircuit


STUDY = "tce-simulator-scaling-v1"
BASE_SEED = 2026122807
MAX_REFERENCE_SUPPORT = 8192
WIDTHS = (32, 64, 128, 256)
SUPPORTS = (16, 64, 256, 1024, 4096, 8192)
AFFINE_GATES = frozenset({"x", "cx", "swap", "rz", "rzz", "p"})
MONOMIAL_GATES = AFFINE_GATES | {"ccx"}
_ARITIES = {"h": (1, 0), "ry": (1, 1), "x": (1, 0), "cx": (2, 0),
            "swap": (2, 0), "rz": (1, 1), "rzz": (2, 1), "p": (1, 1),
            "ccx": (3, 0)}
_FAMILY_OFFSETS = {"generic": 0, "repeated": 10000, "short_interrupted": 20000,
                   "dense_mixed": 30000, "ghz_phase": 40000, "dense_product": 50000}


def _op(name: str, *wires: int, angle: float | None = None) -> dict:
    return {"name": name, "wires": list(wires),
            "params": [] if angle is None else [float(angle)]}


def _angle(rng: random.Random) -> float:
    return rng.choice((-1.0, 1.0)) * rng.uniform(0.19, 1.31)


def case_specs() -> list[dict]:
    result = []
    for family in ("generic", "repeated"):
        cells = [(10, 64, ["small_control"], False)]
        cells.extend((n, 64, ["width", "support"] if n == 64 else ["width"], True)
                     for n in WIDTHS)
        cells.extend((64, support, ["support"], support <= 4096)
                     for support in SUPPORTS if support != 64)
        for width, support, axes, eligible in cells:
            result.append({"case_id": f"{family}_n{width}_s{support}", "family": family,
                           "width": width, "target_support": support,
                           "axes": axes, "gate_eligible": eligible})
    for family, width, support in (("short_interrupted", 64, 64),
                                    ("dense_mixed", 12, 4096),
                                    ("ghz_phase", 256, 2),
                                    ("dense_product", 256, 1 << 256)):
        result.append({"case_id": f"{family}_n{width}", "family": family,
                       "width": width, "target_support": support,
                       "axes": ["control"], "gate_eligible": False})
    return result


def _random_affine(width: int, count: int, rng: random.Random) -> list[dict]:
    names = ("cx", "rz", "rzz", "swap", "p", "x", "cx", "rzz")
    result = []
    for index in range(count):
        a, b = rng.sample(range(width), 2)
        name = names[index % len(names)]
        wires = (a, b) if name in {"cx", "rzz", "swap"} else (a,)
        result.append(_op(name, *wires, angle=_angle(rng) if name in {"rz", "rzz", "p"} else None))
    return result


def _program(family: str, width: int, support: int, seed: int) -> tuple[list[dict], float, int]:
    rng = random.Random(seed)
    phase = rng.uniform(0.13, 0.83)
    operations: list[dict] = []
    if family in {"generic", "repeated", "short_interrupted"}:
        k = support.bit_length() - 1
        if support != 1 << k or not 4 <= k <= min(width, 13):
            raise ValueError("Monomial families require power-of-two support from 16 to 8192")
        # Separate RNG streams make the entire suffix and angle prefix exactly
        # identical across the fixed-width support ladder, despite changing k.
        preparation_rng = random.Random(seed + 800003)
        angles = [preparation_rng.uniform(1.35, 1.79) for _ in range(13)]
        operations.extend(_op("ry", wire, angle=angles[wire]) for wire in range(k))
        fanout = [_op("cx", wire % 4, wire) for wire in range(4, width)]
        if family == "generic":
            operations.extend(fanout)
            operations.append(_op("ccx", 0, 1, 2))
            body = _random_affine(width, 8 * width, rng)
            operations.extend(body[:4 * width])
            operations.append(_op("ccx", 1, 2, 3))
            operations.extend(body[4 * width:])
        elif family == "repeated":
            operations.extend(fanout)
            operations.append(_op("ccx", 0, 1, 2))
            motif = []
            for a in range(width):
                b, angle = (a + 1) % width, _angle(rng)
                motif.extend((_op("cx", a, b), _op("rz", b, angle=angle),
                              _op("cx", a, b), _op("p", a, angle=-0.47 * angle)))
            for repeat in range(32):
                if repeat == 16:
                    operations.append(_op("ccx", 1, 2, 3))
                operations.extend({"name": op["name"], "wires": op["wires"][:],
                                   "params": op["params"][:]} for op in motif)
        else:
            # Interrupt the preparation fanout too, so no affine run exceeds
            # three gates.  CCX is a permutation and cannot enlarge support.
            body = fanout + _random_affine(width, 2 * width, rng)
            for index in range(0, len(body), 3):
                operations.extend(body[index:index + 3])
                operations.append(_op("ccx", 0, 1, 2) if (index // 3) % 2 == 0
                                  else _op("ccx", 1, 2, 3))
        return operations, phase, k
    if family == "dense_mixed":
        operations.extend(_op("h", wire) for wire in range(width))
        for layer in range(3):
            for wire in range(width):
                operations.extend((_op("ry", wire, angle=_angle(rng)),
                                   _op("rz", wire, angle=_angle(rng))))
            for a in range(width):
                operations.extend((_op("cx", a, (a + 1) % width),
                                   _op("rzz", a, (a + 1) % width, angle=_angle(rng))))
            operations.append(_op("h", (3 * layer + 1) % width))
        return operations, phase, width
    if family == "ghz_phase":
        operations.append(_op("h", 0))
        operations.extend(_op("cx", 0, wire) for wire in range(1, width))
        operations.extend(_op("rz", wire, angle=_angle(rng)) for wire in range(width))
        operations.append(_op("p", width // 2, angle=_angle(rng)))
        return operations, phase, 1
    if family == "dense_product":
        operations.extend(_op("h", wire) for wire in range(width))
        operations.extend(_op("rz", wire, angle=_angle(rng)) for wire in range(width))
        return operations, phase, width
    raise ValueError(f"Unknown family: {family}")


def circuit_from_record(record: dict[str, Any]) -> QuantumCircuit:
    """Build the frozen circuit without consuming any reference fields."""
    width = record["width"]
    if not isinstance(width, int) or isinstance(width, bool) or not 1 <= width <= 256:
        raise ValueError("Width must be an integer from 1 to 256")
    if record.get("initial_basis", 0) != 0:
        raise ValueError("Scaling inputs start in the all-zero basis state")
    phase = float(record["global_phase"])
    if not math.isfinite(phase):
        raise ValueError("Non-finite global phase")
    circuit = QuantumCircuit(width)
    circuit.global_phase = phase
    for operation in record["operations"]:
        name, wires, params = (operation[key] for key in ("name", "wires", "params"))
        if name not in _ARITIES or (len(wires), len(params)) != _ARITIES[name]:
            raise ValueError("Invalid frozen operation")
        if (any(not isinstance(w, int) or isinstance(w, bool) or not 0 <= w < width for w in wires)
                or len(set(wires)) != len(wires)
                or any(not math.isfinite(float(p)) for p in params)):
            raise ValueError("Invalid frozen wires or parameters")
        getattr(circuit, name)(*params, *wires)
    return circuit


def _monomial_reference(width: int, operations: list[dict], phase: float,
                        support: int) -> dict[int, complex]:
    """Propagate every occupied label, with no IR or backend dependency."""
    if support < 1 or support > MAX_REFERENCE_SUPPORT or support & (support - 1):
        raise ValueError("Reference support exceeds the frozen 8192-entry budget")
    k = support.bit_length() - 1
    initial = np.arange(support, dtype=np.uint64)
    weights = np.ones(support, dtype=np.float64)
    for wire, operation in enumerate(operations[:k]):
        if operation["name"] != "ry" or operation["wires"] != [wire]:
            raise ValueError("Expected independent RY preparation on the first k wires")
        angle = operation["params"][0]
        bit = ((initial >> np.uint64(wire)) & np.uint64(1)).astype(bool)
        weights *= np.where(bit, math.sin(angle / 2), math.cos(angle / 2))
    if len(operations) < k or not np.all(weights != 0):
        raise ValueError("Preparation does not have the requested exact support")
    labels: np.ndarray | list[int] = initial.copy() if width <= 64 else list(range(support))
    phases = np.full(support, phase, dtype=np.float64)
    correction = np.zeros(support, dtype=np.float64)
    for operation in operations[k:]:
        name, wires, params = (operation[key] for key in ("name", "wires", "params"))
        if name not in MONOMIAL_GATES:
            raise ValueError("Post-preparation gate is not a supported monomial gate")
        a = wires[0]
        delta = None
        if width <= 64:
            bit = (labels >> np.uint64(a)) & np.uint64(1)
            if name == "x":
                labels ^= np.uint64(1 << a)
            elif name == "cx":
                labels ^= bit << np.uint64(wires[1])
            elif name == "swap":
                change = bit ^ ((labels >> np.uint64(wires[1])) & np.uint64(1))
                labels ^= (change << np.uint64(a)) | (change << np.uint64(wires[1]))
            elif name == "ccx":
                enabled = bit & ((labels >> np.uint64(wires[1])) & np.uint64(1))
                labels ^= enabled << np.uint64(wires[2])
            else:
                if name == "rzz":
                    bit ^= (labels >> np.uint64(wires[1])) & np.uint64(1)
                delta = params[0] * (bit.astype(np.float64) - (0.0 if name == "p" else 0.5))
        else:
            if name == "x":
                labels = [label ^ (1 << a) for label in labels]
            elif name == "cx":
                labels = [label ^ (((label >> a) & 1) << wires[1]) for label in labels]
            elif name == "swap":
                mask = (1 << a) | (1 << wires[1])
                labels = [label ^ (mask if ((label >> a) ^ (label >> wires[1])) & 1 else 0)
                          for label in labels]
            elif name == "ccx":
                labels = [label ^ ((((label >> a) & 1) & ((label >> wires[1]) & 1)) << wires[2])
                          for label in labels]
            else:
                bits = (((label >> a) ^ (label >> wires[1])) & 1 for label in labels) if name == "rzz" else (
                    (label >> a) & 1 for label in labels)
                delta = params[0] * (np.fromiter(bits, dtype=np.float64, count=support)
                                     - (0.0 if name == "p" else 0.5))
        if delta is not None:
            increment = delta - correction
            total = phases + increment
            correction = (total - phases) - increment
            phases = total
    amplitudes = weights * (np.cos(phases) + 1j * np.sin(phases))
    state = {int(label): complex(value) for label, value in zip(labels, amplitudes)}
    if len(state) != support or any(value == 0j for value in state.values()):
        raise ValueError("Monomial reference did not preserve exact support")
    return state


def _literal_reference(operations: list[dict], phase: float,
                       cap: int = MAX_REFERENCE_SUPPORT) -> tuple[dict[int, complex], int]:
    """Independent literal complex gate evolution for small controls/tests."""
    state = {0: 1.0 + 0.0j}
    peak = 1
    for operation in operations:
        name, wires, params = (operation[key] for key in ("name", "wires", "params"))
        a, mask = wires[0], 1 << wires[0]
        out = {}
        for label, value in state.items():
            bit, target = (label >> a) & 1, label
            if name in {"h", "ry"}:
                cosine = 1 / math.sqrt(2) if name == "h" else math.cos(params[0] / 2)
                sine = cosine if name == "h" else math.sin(params[0] / 2)
                same = (-cosine if bit else cosine) if name == "h" else cosine
                flipped = cosine if name == "h" else (-sine if bit else sine)
                out[label] = out.get(label, 0j) + value * same
                out[label ^ mask] = out.get(label ^ mask, 0j) + value * flipped
                continue
            if name == "x":
                target ^= mask
            elif name == "cx":
                target ^= bit << wires[1]
            elif name == "swap":
                if bit != ((label >> wires[1]) & 1):
                    target ^= mask | (1 << wires[1])
            elif name == "ccx":
                target ^= (bit & ((label >> wires[1]) & 1)) << wires[2]
            elif name in {"rz", "rzz", "p"}:
                if name == "rzz":
                    bit ^= (label >> wires[1]) & 1
                value *= cmath.exp(1j * params[0] * (bit - (0 if name == "p" else 0.5)))
            else:
                raise ValueError(f"Unknown literal reference gate: {name}")
            out[target] = value
        state = {label: value for label, value in out.items() if value != 0j}
        if len(state) > cap:
            raise ValueError(f"Reference support {len(state)} exceeds {cap}")
        peak = max(peak, len(state))
    factor = cmath.exp(1j * phase)
    return {label: value * factor for label, value in state.items()}, peak


def _ghz_reference(width: int, operations: list[dict], phase: float) -> dict[int, complex]:
    rz_sum = math.fsum(op["params"][0] for op in operations if op["name"] == "rz")
    p_sum = math.fsum(op["params"][0] for op in operations if op["name"] == "p")
    return {0: cmath.exp(1j * (phase - rz_sum / 2)) / math.sqrt(2),
            (1 << width) - 1: cmath.exp(1j * (phase + rz_sum / 2 + p_sum)) / math.sqrt(2)}


def _product_amplitude(width: int, operations: list[dict], phase: float, label: int) -> complex:
    exponent = phase + math.fsum(op["params"][0] * (((label >> op["wires"][0]) & 1) - 0.5)
                                 for op in operations if op["name"] == "rz")
    return 2.0 ** (-width / 2) * cmath.exp(1j * exponent)


def _queries(width: int, seed: int, state: dict[int, complex] | None) -> list[int]:
    if width <= 12:
        return list(range(1 << width))
    rng = random.Random(seed + 700001)
    if state is None:
        chosen = {0, (1 << width) - 1, 1, 1 << (width - 1),
                  sum(1 << wire for wire in range(0, width, 2))}
        while len(chosen) < 32:
            chosen.add(rng.getrandbits(width))
        return sorted(chosen)
    occupied = sorted(state)
    count = min(16, len(occupied))
    positives = ([occupied[index * (len(occupied) - 1) // (count - 1)] for index in range(count)]
                 if count > 1 else occupied)
    zeros = set()
    for candidate in (0, (1 << width) - 1, *((1 << wire) for wire in range(width - 1, -1, -1))):
        if len(zeros) < count and candidate not in state:
            zeros.add(candidate)
    while len(zeros) < count:
        candidate = rng.getrandbits(width)
        if candidate not in state:
            zeros.add(candidate)
    return sorted(set(positives) | zeros)


def _longest_affine_run(operations: list[dict]) -> int:
    longest = current = 0
    for operation in operations:
        current = current + 1 if operation["name"] in AFFINE_GATES else 0
        longest = max(longest, current)
    return longest


def build_cases() -> list[dict[str, Any]]:
    records = []
    for specification in case_specs():
        family, width, support = (specification[key] for key in ("family", "width", "target_support"))
        seed = BASE_SEED + _FAMILY_OFFSETS[family] + 37 * width
        operations, phase, preparation_gates = _program(family, width, support, seed)
        analytic_product = family == "dense_product"
        if family in {"generic", "repeated", "short_interrupted"}:
            state = _monomial_reference(width, operations, phase, support)
            peak, method = support, "independent_monomial_trajectories_with_compensated_phase"
        elif family == "ghz_phase":
            state = _ghz_reference(width, operations, phase)
            literal, peak = _literal_reference(operations, phase)
            if set(state) != set(literal) or max(abs(state[q] - literal[q]) for q in state) > 1e-12:
                raise ValueError("Analytic GHZ reference disagrees with literal reference")
            method = "analytic_ghz_crosschecked_by_literal_gates"
        elif analytic_product:
            state, peak, method = None, support, "analytic_product"
        else:
            state, peak = _literal_reference(operations, phase)
            method = "independent_literal_complex_gate_interpreter"
        if state is not None and len(state) != support:
            raise ValueError(f"Target support differs for {specification['case_id']}")
        queries = _queries(width, seed, state)
        expected = [(_product_amplitude(width, operations, phase, label) if analytic_product
                     else state.get(label, 0j)) for label in queries]
        nonzero = sum(value != 0j for value in expected)
        reference = {
            "method": method, "peak_support": peak, "final_support": support,
            "norm_squared": 1.0 if analytic_product else math.fsum(abs(v) ** 2 for v in state.values()),
            "support_cap": None if analytic_product else MAX_REFERENCE_SUPPORT,
            "global_phase_included": True,
            "pruning": "none_analytic" if analytic_product or family == "ghz_phase" else "exact_zero_only",
            "full_sparse_state": (None if analytic_product else
                                  [[label, float(state[label].real), float(state[label].imag)]
                                   for label in sorted(state)]),
            "minimum_nonzero_abs": (2.0 ** (-width / 2) if analytic_product else
                                    min(abs(value) for value in state.values())),
        }
        record = dict(specification, schema_version=1, seed=seed, initial_basis=0,
                      operations=operations, global_phase=phase,
                      operation_count=len(operations), state_preparation_gates=preparation_gates,
                      monomial_after_preparation=family != "dense_mixed",
                      non_affine_gate_count=sum(op["name"] not in AFFINE_GATES for op in operations),
                      max_affine_run=_longest_affine_run(operations),
                      active_wires=sorted({wire for op in operations for wire in op["wires"]}),
                      output_kind="full_state" if width <= 12 else "amplitudes",
                      queries=queries,
                      expected_amplitudes=[[float(v.real), float(v.imag)] for v in expected],
                      query_nonzero_count=nonzero, query_zero_count=len(queries) - nonzero,
                      queried_probability_mass=math.fsum(abs(v) ** 2 for v in expected),
                      expected_tce_status="support_limit" if support > 4096 else "ok",
                      reference=reference)
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("research/simulator_scaling_v1/inputs.json.gz"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    document = {"study": STUDY, "schema_version": 1, "cases": build_cases()}
    raw = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    compressed = gzip.compress(raw, mtime=0)
    if gzip.decompress(compressed) != raw:
        raise ValueError("Input compression roundtrip failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(compressed)
    print(json.dumps({"cases": len(document["cases"]), "bytes": len(compressed),
                      "sha256": hashlib.sha256(compressed).hexdigest(),
                      "json_bytes": len(raw), "json_sha256": hashlib.sha256(raw).hexdigest(),
                      "output": str(args.output),
                      "study_measurements_executed": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
