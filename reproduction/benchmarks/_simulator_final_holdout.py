"""Frozen final-v1 holdout design. Standard library; no simulator imports."""
from __future__ import annotations

import hashlib
import json

SCALAR_REVISION = "f0e797102c50273d87a8af383ab58f6891752ee9"
ARRAY_REVISION = "4bc79269c7769ea9b8c4de6b41a6162dcb424327"
SEEDS = (3764195678, 4200982048)
WIDTHS = (64, 128, 256)
FAMILIES = ("interrupted_monomial", "interrupted_mixed")
MIXING_BLOCKS = (1, 3, 5, 7)
BODY_GATES = 384


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def derived_seeds():
    return tuple(int.from_bytes(hashlib.sha256(
        f"TCE-final-holdout-v1|{SCALAR_REVISION}|{ARRAY_REVISION}|{i}".encode("ascii")
    ).digest()[:4], "big") for i in range(2))


class Draw:
    def __init__(self, seed, width, stream):
        self.prefix = f"TCE-final-v1|{seed}|{width}|{stream}|".encode("ascii")
        self.counter = 0

    def pick(self, n):
        if n < 1:
            raise ValueError("empty draw range")
        raw = hashlib.sha256(self.prefix + str(self.counter).encode("ascii")).digest()
        self.counter += 1
        return int.from_bytes(raw[:8], "big") % n

    def wires(self, width, count):
        available = list(range(width))
        return [available.pop(self.pick(len(available))) for _ in range(count)]

    def angle(self):
        return (1 if self.pick(2) else -1) * (195 + self.pick(1147)) / 1024


def op(name, wires, angle=None):
    return {"name": name, "wires": list(wires), "params": [] if angle is None else [angle]}


def circuit(family, seed, width):
    if family not in FAMILIES or seed not in SEEDS or width not in (*WIDTHS, 6):
        raise ValueError("outside frozen holdout design")
    k = 6 if family == FAMILIES[0] else 4
    prep = Draw(seed, width, "prepare")
    phase = prep.angle()
    operations = [op("ry", [w], (768 + prep.pick(513)) / 1024) for w in range(k)]
    body = [op("cx", [w % 4, w]) for w in range(4, width)]
    draw = Draw(seed, width, "body")
    names = ("x", "cx", "cx", "swap", "rz", "rzz", "rzz", "p")
    for _ in range(BODY_GATES):
        name = names[draw.pick(len(names))]
        wires = draw.wires(width, 2 if name in ("cx", "swap", "rzz") else 1)
        operations_angle = draw.angle() if name in ("rz", "rzz", "p") else None
        body.append(op(name, wires, operations_angle))
    lengths = []
    lengths_draw = Draw(seed, width, "lengths")
    pos = 0
    while pos < len(body):
        remaining = len(body) - pos
        upper = min(50, remaining - 20)
        length = remaining if remaining <= 50 else 20 + lengths_draw.pick(upper - 19)
        block = len(lengths)
        lengths.append(length)
        operations.extend(body[pos:pos + length])
        interrupt = Draw(seed, width, f"interrupt:{block}")
        if family == FAMILIES[1] and block in MIXING_BLOCKS:
            mixing = MIXING_BLOCKS.index(block)
            wire = interrupt.pick(width)
            operations.append(op("h", [wire]) if mixing % 2 == 0 else op("ry", [wire], 713 / 1024))
        else:
            operations.append(op("ccx", interrupt.wires(width, 3)))
        pos += length
    if (len(lengths) <= max(MIXING_BLOCKS) or not all(20 <= x <= 50 for x in lengths)
            or sum(lengths) != width - 4 + BODY_GATES
            or {w for g in operations for w in g["wires"]} != set(range(width))):
        raise ValueError("invalid frozen design; never replace a seed")
    mix = len(MIXING_BLOCKS) if family == FAMILIES[1] else 0
    return {"case_id": f"final_holdout_{family}_n{width}_seed{seed}",
            "evaluation_role": "holdout" if width in WIDTHS else "preflight",
            "family": family, "seed": seed, "width": width, "initial_basis": 0,
            "global_phase": phase, "operations": operations, "operation_count": len(operations),
            "preparation_qubits": k, "block_lengths": lengths,
            "mixing_interruptions": mix, "structural_support_bound": 1 << min(width, k + mix)}


def design():
    if derived_seeds() != SEEDS:
        raise ValueError("seed identity mismatch")
    return [circuit(family, seed, width) for width in WIDTHS for seed in SEEDS for family in FAMILIES]


def design_hash():
    return hashlib.sha256(canonical(design())).hexdigest()


if __name__ == "__main__":
    print(json.dumps({"seeds": derived_seeds(), "design_sha256": design_hash(),
                      "cases": [{k: c[k] for k in ("case_id", "operation_count", "block_lengths", "structural_support_bound")}
                                for c in design()]}, sort_keys=True, indent=2))
