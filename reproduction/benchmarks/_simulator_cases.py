"""Deterministic inputs and independent references for the external study.

This module does not import TCE or run a timed backend.  The caller freezes
its JSON-serializable output before measuring any implementation.  All
circuits start in |0...0>; bit i in an integer label denotes Qiskit wire i.
The references retain complex amplitudes, including the global phase.

Wide sparse cases query up to 64 nonzero amplitudes and 32 known zeros.
Dense product states have no zero amplitudes, so all their queries are
nonzero.  Queried amplitudes do not certify an entire wide state/operator.
"""

from __future__ import annotations

import cmath
import math
import random
from typing import Any

from qiskit import QuantumCircuit


BASE_SEED = 2026122719
MAX_REFERENCE_SUPPORT = 4096
MAX_WIDE_QUERIES = 96
CASE_SIZES = (
    ("bounded_generic", (10, 24, 48)),
    ("bounded_repeated", (10, 24, 48)),
    ("short_affine_interrupted", (10, 24, 48)),
    ("dense_mixed", (8, 10, 12)),
    ("ghz_phase", (10, 24, 48)),
    ("dense_product", (16, 24, 48)),
)
AFFINE_GATES = frozenset({"x", "cx", "swap", "rz", "rzz", "p"})
_ARITIES = {"h": (1, 0), "ry": (1, 1), "x": (1, 0),
            "cx": (2, 0), "swap": (2, 0), "rz": (1, 1),
            "rzz": (2, 1), "p": (1, 1)}


def _op(name: str, *wires: int, angle: float | None = None) -> dict[str, Any]:
    return {"name": name, "wires": list(wires),
            "params": [] if angle is None else [float(angle)]}


def _angle(rng: random.Random) -> float:
    """Non-Clifford, nonzero generic angles, without outcome-based selection."""
    return rng.choice((-1.0, 1.0)) * rng.uniform(0.19, 1.31)


def _program(family: str, width: int, seed: int) -> tuple[list[dict], float]:
    rng = random.Random(seed)
    phase = rng.uniform(0.13, 0.83)
    operations: list[dict] = []
    if family in {"bounded_generic", "bounded_repeated"}:
        operations.extend(_op("h", w) for w in (0, width // 3,
                                                2 * width // 3, width - 1))
        if family == "bounded_generic":
            names = ("cx", "rz", "rzz", "swap", "p", "x", "cx", "rzz")
            for index in range(8 * width):
                if index == 3 * width:
                    operations.append(_op("ry", width // 2, angle=_angle(rng)))
                if index == 6 * width:
                    operations.append(_op("h", width - 2))
                a, b = rng.sample(range(width), 2)
                name = names[index % len(names)]
                wires = (a, b) if name in {"cx", "rzz", "swap"} else (a,)
                operations.append(_op(name, *wires,
                                      angle=_angle(rng) if name in {"rz", "rzz", "p"}
                                      else None))
        else:
            # Spread the four initial free bits before a repeated parity-phase
            # motif.  This is an explicitly structured positive control.
            for _ in range(2 * width):
                operations.append(_op("cx", *rng.sample(range(width), 2)))
            motif: list[dict] = []
            for a in range(width):
                b, theta = (a + 1) % width, _angle(rng)
                motif.extend((_op("cx", a, b), _op("rz", b, angle=theta),
                              _op("cx", a, b), _op("p", a, angle=-0.47 * theta)))
            for repeat in range(32):
                if repeat == 16:
                    operations.append(_op("ry", width // 2, angle=_angle(rng)))
                operations.extend(dict(name=o["name"], wires=o["wires"][:],
                                       params=o["params"][:]) for o in motif)
            operations.extend((_op("h", width - 2), _op("cx", 0, width - 1),
                               _op("rz", width - 1, angle=_angle(rng))))
    elif family == "short_affine_interrupted":
        initial = (0, width // 2, width - 1)
        operations.extend(_op("h", w) for w in initial)
        transition_wires = rng.sample([w for w in range(width) if w not in initial], 7)
        # Every affine run has exactly three instructions, below the frozen
        # hybrid engine's default threshold of four.  Seven additional RY
        # transitions bound support by 2**(3+7), independently of the width.
        for block in range(8):
            a, b, c, d, e, f = ((6 * block + j) % width for j in range(6))
            operations.extend((_op("cx", a, b), _op("rzz", c, d, angle=_angle(rng)),
                               _op("swap", e, f)))
            if block < 7:
                operations.append(_op("ry", transition_wires[block], angle=_angle(rng)))
    elif family == "dense_mixed":
        operations.extend(_op("h", w) for w in range(width))
        for layer in range(3):
            for w in range(width):
                operations.extend((_op("ry", w, angle=_angle(rng)),
                                   _op("rz", w, angle=_angle(rng))))
            for a in range(width):
                b = (a + 1) % width
                operations.extend((_op("cx", a, b),
                                   _op("rzz", a, b, angle=_angle(rng))))
            operations.append(_op("h", (3 * layer + 1) % width))
    elif family == "ghz_phase":
        operations.append(_op("h", 0))
        operations.extend(_op("cx", 0, w) for w in range(1, width))
        operations.extend(_op("rz", w, angle=_angle(rng)) for w in range(width))
        operations.append(_op("p", width // 2, angle=_angle(rng)))
    elif family == "dense_product":
        operations.extend(_op("h", w) for w in range(width))
        operations.extend(_op("rz", w, angle=_angle(rng)) for w in range(width))
    else:
        raise ValueError(f"Unknown family: {family}")
    return operations, phase


def circuit_from_record(record: dict[str, Any]) -> QuantumCircuit:
    """Build only the frozen circuit; reference amplitudes are not consumed."""
    width = record["width"]
    if not isinstance(width, int) or isinstance(width, bool) or not 1 <= width <= 48:
        raise ValueError("The frozen study permits widths from 1 to 48")
    if record.get("initial_basis", 0) != 0:
        raise ValueError("The frozen study starts in the all-zero basis state")
    circuit = QuantumCircuit(width)
    phase = float(record["global_phase"])
    if not math.isfinite(phase):
        raise ValueError("Non-finite global phase")
    circuit.global_phase = phase
    for operation in record["operations"]:
        name, wires, params = (operation[k] for k in ("name", "wires", "params"))
        if name not in _ARITIES or (len(wires), len(params)) != _ARITIES[name]:
            raise ValueError(f"Invalid operation: {name}")
        if (any(not isinstance(w, int) or isinstance(w, bool) or not 0 <= w < width
                for w in wires) or len(set(wires)) != len(wires)):
            raise ValueError("Invalid operation wires")
        if any(not math.isfinite(float(p)) for p in params):
            raise ValueError("Non-finite operation parameter")
        getattr(circuit, name)(*params, *wires)
    return circuit


def _sparse_reference(operations: list[dict], global_phase: float,
                      max_support: int = MAX_REFERENCE_SUPPORT) -> tuple[dict[int, complex], int]:
    """Literal gate-by-gate reference, independent of TCE/Qiskit matrices.

    Only exactly zero sums are removed.  This is bounded input/reference
    construction, not a benchmark contender or a full wide-state claim.
    """
    state: dict[int, complex] = {0: 1.0 + 0.0j}
    peak = 1
    for operation in operations:
        name, wires, params = (operation[k] for k in ("name", "wires", "params"))
        a, mask = wires[0], 1 << wires[0]
        updated: dict[int, complex] = {}
        if name in {"h", "ry"}:
            cosine = 1 / math.sqrt(2) if name == "h" else math.cos(params[0] / 2)
            sine = cosine if name == "h" else math.sin(params[0] / 2)
            for label, value in state.items():
                bit = (label >> a) & 1
                if name == "h":
                    same, flipped = (-cosine if bit else cosine), cosine
                else:
                    same, flipped = cosine, (-sine if bit else sine)
                updated[label] = updated.get(label, 0j) + value * same
                other = label ^ mask
                updated[other] = updated.get(other, 0j) + value * flipped
        else:
            for label, value in state.items():
                bit = (label >> a) & 1
                target = label
                if name == "x":
                    target ^= mask
                elif name == "cx":
                    if bit:
                        target ^= 1 << wires[1]
                elif name == "swap":
                    if bit != ((label >> wires[1]) & 1):
                        target ^= mask | (1 << wires[1])
                elif name == "rz":
                    value *= cmath.exp(1j * params[0] * (bit - 0.5))
                elif name == "rzz":
                    parity = bit ^ ((label >> wires[1]) & 1)
                    value *= cmath.exp(1j * params[0] * (parity - 0.5))
                elif name == "p":
                    value *= cmath.exp(1j * params[0] * bit)
                else:
                    raise ValueError(f"Unsupported reference operation: {name}")
                updated[target] = value
        state = {label: value for label, value in updated.items() if value != 0j}
        if len(state) > max_support:
            raise ValueError(f"Reference support {len(state)} exceeds {max_support}")
        peak = max(peak, len(state))
    factor = cmath.exp(1j * global_phase)
    return {label: value * factor for label, value in state.items()}, peak


def _product_amplitude(width: int, operations: list[dict], phase: float,
                       label: int) -> complex:
    exponent = phase + math.fsum(operation["params"][0] *
                                 (((label >> operation["wires"][0]) & 1) - 0.5)
                                 for operation in operations if operation["name"] == "rz")
    return (2.0 ** (-width / 2)) * cmath.exp(1j * exponent)


def _ghz_reference(width: int, operations: list[dict], phase: float) -> dict[int, complex]:
    """Analytic output of the fixed GHZ preparation followed by RZ and P.

    Every RZ contributes opposite half-angles to the all-zero/all-one
    amplitudes; P contributes only to the all-one amplitude.
    """
    rz_sum = math.fsum(o["params"][0] for o in operations if o["name"] == "rz")
    p_sum = math.fsum(o["params"][0] for o in operations if o["name"] == "p")
    return {0: cmath.exp(1j * (phase - rz_sum / 2)) / math.sqrt(2),
            (1 << width) - 1:
                cmath.exp(1j * (phase + rz_sum / 2 + p_sum)) / math.sqrt(2)}


def _wide_queries(width: int, seed: int, state: dict[int, complex] | None) -> list[int]:
    rng = random.Random(seed + 700001)
    if state is None:
        # The analytic product state has full support; zeros do not exist.
        queries = {0, (1 << width) - 1, 1, 1 << (width - 1),
                   sum(1 << w for w in range(0, width, 2)),
                   sum(1 << w for w in range(1, width, 2))}
        while len(queries) < MAX_WIDE_QUERIES:
            queries.add(rng.getrandbits(width))
        return sorted(queries)
    nonzero = sorted(state, key=lambda label: (abs(state[label]), label))
    if len(nonzero) > 64:
        # Fixed quantiles cover both smaller and larger nonzero amplitudes.
        nonzero = [nonzero[i * (len(nonzero) - 1) // 63] for i in range(64)]
    zeros: set[int] = set()
    zero_count = min(32, len(nonzero))
    for candidate in (0, (1 << width) - 1, *(1 << w for w in range(width))):
        if candidate not in state and len(zeros) < zero_count:
            zeros.add(candidate)
    while len(zeros) < zero_count:
        candidate = rng.getrandbits(width)
        if candidate not in state:
            zeros.add(candidate)
    return sorted(set(nonzero) | zeros)


def _longest_affine_run(operations: list[dict]) -> int:
    best = run = 0
    for operation in operations:
        run = run + 1 if operation["name"] in AFFINE_GATES else 0
        best = max(best, run)
    return best


def build_cases() -> list[dict[str, Any]]:
    """Generate all 18 records without backend timings or reference pruning."""
    records: list[dict[str, Any]] = []
    for family_index, (family, widths) in enumerate(CASE_SIZES):
        for width in widths:
            seed = BASE_SEED + 1000 * family_index + width
            operations, phase = _program(family, width, seed)
            product = family == "dense_product"
            ghz = family == "ghz_phase"
            cross_check = None
            if product:
                state = None
                peak = final_support = 1 << width
                norm_squared = 1.0
            elif ghz:
                state = _ghz_reference(width, operations, phase)
                peak = final_support = 2
                norm_squared = math.fsum(abs(value) ** 2 for value in state.values())
                sparse, sparse_peak = _sparse_reference(operations, phase)
                if set(sparse) != set(state) or sparse_peak != 2:
                    raise ValueError("GHZ analytic/sparse support mismatch")
                error = max(abs(state[label] - sparse[label]) for label in state)
                if error > 1e-12:
                    raise ValueError(f"GHZ analytic/sparse amplitude mismatch: {error}")
                cross_check = {"method": "independent_sparse_gate_interpreter",
                               "max_absolute_error": error,
                               "absolute_tolerance": 1e-12, "passed": True}
            else:
                state, peak = _sparse_reference(operations, phase)
                final_support = len(state)
                norm_squared = math.fsum(abs(value) ** 2 for value in state.values())
            queries = list(range(1 << width)) if width <= 12 else _wide_queries(width, seed, state)
            expected = [(_product_amplitude(width, operations, phase, label) if product
                         else state.get(label, 0j)) for label in queries]
            nonzero_count = sum(value != 0j for value in expected)
            record = {
                "schema_version": 1,
                "case_id": f"{family}_n{width}",
                "family": family,
                "width": width,
                "seed": seed,
                "initial_basis": 0,
                "global_phase": phase,
                "operations": operations,
                "operation_count": len(operations),
                "non_affine_gate_count": sum(o["name"] not in AFFINE_GATES for o in operations),
                "max_affine_run": _longest_affine_run(operations),
                "active_wires": sorted({w for operation in operations for w in operation["wires"]}),
                "output_kind": "full_state" if width <= 12 else "amplitudes",
                "queries": queries,
                "expected_amplitudes": [[float(value.real), float(value.imag)] for value in expected],
                "query_nonzero_count": nonzero_count,
                "query_zero_count": len(queries) - nonzero_count,
                "queried_probability_mass": math.fsum(abs(value) ** 2 for value in expected),
                "expected_tce_status": "support_limit" if product else "ok",
                "reference": {
                    "method": ("analytic_product" if product else "analytic_ghz" if ghz
                               else "independent_sparse_gate_interpreter"),
                    "peak_support": peak,
                    "final_support": final_support,
                    "norm_squared": norm_squared,
                    "support_cap": None if product or ghz else MAX_REFERENCE_SUPPORT,
                    "pruning": "none_analytic" if product or ghz else "exact_zero_only",
                    "global_phase_included": True,
                },
            }
            if cross_check is not None:
                record["reference"]["cross_check"] = cross_check
            records.append(record)
    return records
