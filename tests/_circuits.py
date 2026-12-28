"""Deterministic circuit generators and frozen reference cases for the tests."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import random
from typing import Any

from qiskit import QuantumCircuit

FRESH_FAMILIES = ("nonrepeated_monomial", "fragmented_monomial", "bounded_interference")
_ARITIES = {"h": (1, 0), "ry": (1, 1), "x": (1, 0), "cx": (2, 0),
            "swap": (2, 0), "rz": (1, 1), "rzz": (2, 1), "p": (1, 1),
            "ccx": (3, 0)}


def frozen_cases():
    """Frozen circuits with independently computed reference states."""
    path = Path(__file__).parent / "data" / "frozen_cases.json.gz"
    return {c["case_id"]: c for c in json.load(gzip.open(path))["cases"]}


def circuit_from_record(record: dict[str, Any]) -> QuantumCircuit:
    width = record["width"]
    circuit = QuantumCircuit(width)
    circuit.global_phase = float(record["global_phase"])
    for operation in record["operations"]:
        name, wires, params = (operation[key] for key in ("name", "wires", "params"))
        if name not in _ARITIES or (len(wires), len(params)) != _ARITIES[name]:
            raise ValueError("invalid operation")
        getattr(circuit, name)(*params, *wires)
    return circuit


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
