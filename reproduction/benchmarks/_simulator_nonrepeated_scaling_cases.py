"""Frozen, deterministic nonrepeated monomial sweeps; standard library only."""
from __future__ import annotations

import cmath
import hashlib
import json
import math

WIDTH = 64
SEEDS = (271828, 314159)
LENGTHS = (64, 128, 256, 512, 1024)
PREPARATIONS = (4, 5, 6, 8, 10)
CENTER_LENGTH = 512
CENTER_K = 6


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class Draw:
    """Deterministic SHA256 counter draws, no timing-dependent choices."""
    def __init__(self, seed, stream):
        self.prefix = f"{seed}:{stream}:".encode()
        self.index = 0

    def pick(self, n):
        value = int.from_bytes(hashlib.sha256(self.prefix + str(self.index).encode()).digest()[:8], "big")
        self.index += 1
        return value % n

    def wires(self, width, count):
        available = list(range(width))
        return [available.pop(self.pick(len(available))) for _ in range(count)]

    def angle(self):
        return (1 if self.pick(2) else -1) * (195 + self.pick(1147)) / 1024


def op(name, wires, angle=None):
    return {"name": name, "wires": list(wires), "params": [] if angle is None else [angle]}


def circuit(seed, k, length, width=WIDTH):
    if not 4 <= k <= width or width < 4 or length < 1:
        raise ValueError("invalid dimensions")
    draw = Draw(seed, "preparation")
    phase = draw.angle()
    prefix = [op("ry", [w], (768 + draw.pick(513)) / 1024) for w in range(k)]
    suffix = [op("cx", [w % 4, w]) for w in range(4, width)]
    names = ("x", "cx", "cx", "swap", "rz", "rzz", "rzz", "p")
    for block in range(4):
        rng = Draw(seed, f"block:{block}")
        for _ in range(length):
            name = names[rng.pick(len(names))]
            wires = rng.wires(width, 2 if name in {"cx", "swap", "rzz"} else 1)
            suffix.append(op(name, wires, rng.angle() if name in {"rz", "rzz", "p"} else None))
        interrupt = Draw(seed, f"interrupt:{block}")
        suffix.append(op("ccx", interrupt.wires(width, 3)))
    return {"case_id": f"nonrepeat_scale_n{width}_seed{seed}_l{length}_s{1 << k}",
            "family": "nonrepeated_monomial", "width": width, "seed": seed,
            "initial_basis": 0, "global_phase": phase, "operations": prefix + suffix,
            "preparation_qubits": k, "target_support": 1 << k,
            "block_length": length, "operation_count": len(prefix + suffix)}


def design():
    cases = []
    for seed in SEEDS:
        for length in LENGTHS:
            case = circuit(seed, CENTER_K, length)
            case["axes"] = ["gates", "support"] if length == CENTER_LENGTH else ["gates"]
            cases.append(case)
        for k in PREPARATIONS:
            if k != CENTER_K:
                case = circuit(seed, k, CENTER_LENGTH)
                case["axes"] = ["support"]
                cases.append(case)
    anchor = next(c for c in cases if c["seed"] == SEEDS[0] and c["block_length"] == CENTER_LENGTH)
    empty = dict(anchor, case_id="empty_n64", family="empty_control", axes=["control"],
                 operations=[], operation_count=0, preparation_qubits=0, target_support=1,
                 global_phase=0.0, block_length=0)
    prep = dict(anchor, case_id="prep_only_n64_seed271828", family="preparation_control",
                axes=["control"], operations=anchor["operations"][:CENTER_K],
                operation_count=CENTER_K, block_length=0)
    return [empty, prep] + cases


def reference(case):
    """Independent basis trajectories, with fsum of scalar phase terms."""
    width, k = case["width"], case["preparation_qubits"]
    prefix, suffix = case["operations"][:k], case["operations"][k:]
    if any(g["name"] != "ry" or g["wires"] != [i] for i, g in enumerate(prefix)):
        raise ValueError("bad preparation")
    rotations = [(math.cos(g["params"][0] / 2), math.sin(g["params"][0] / 2)) for g in prefix]
    gates = [(g["name"], tuple(1 << w for w in g["wires"]), g["params"][0] if g["params"] else 0.0) for g in suffix]
    state = {}
    for label in range(1 << k):
        amplitude = math.prod(cs[(label >> i) & 1] for i, cs in enumerate(rotations))
        x = label
        phases = [case["global_phase"]]
        for name, masks, angle in gates:
            a = bool(x & masks[0])
            if name == "x":
                x ^= masks[0]
            elif name == "cx":
                if a:
                    x ^= masks[1]
            elif name == "ccx":
                if a and x & masks[1]:
                    x ^= masks[2]
            elif name == "swap":
                if a != bool(x & masks[1]):
                    x ^= masks[0] | masks[1]
            elif name == "p":
                phases.append(angle if a else 0.0)
            elif name == "rz":
                phases.append(angle / 2 if a else -angle / 2)
            elif name == "rzz":
                phases.append(angle / 2 if a != bool(x & masks[1]) else -angle / 2)
            else:
                raise ValueError(f"unsupported gate {name}")
        if x in state or not 0 <= x < 1 << width or not amplitude:
            raise ValueError("invalid monomial trajectory")
        state[x] = amplitude * cmath.exp(1j * math.fsum(phases))
    if len(state) != case["target_support"] or abs(math.fsum(abs(v) ** 2 for v in state.values()) - 1) > 1e-8:
        raise ValueError("reference support/norm mismatch")
    return [[x, v.real, v.imag] for x, v in sorted(state.items())]


def verify_design(cases):
    if len(cases) != 20 or len({c["case_id"] for c in cases}) != 20:
        raise ValueError("wrong case coverage")
    for seed in SEEDS:
        subset = [c for c in cases if c["seed"] == seed and c["family"] == "nonrepeated_monomial"]
        center = next(c for c in subset if len(c["axes"]) == 2)
        maxcase = max((c for c in subset if "gates" in c["axes"]), key=lambda c: c["block_length"])
        for c in subset:
            k, length = c["preparation_qubits"], c["block_length"]
            if c["operation_count"] != k + WIDTH - 4 + 4 * (length + 1):
                raise ValueError("gate count mismatch")
            if {w for g in c["operations"] for w in g["wires"]} != set(range(WIDTH)):
                raise ValueError("inactive wire")
            if "support" in c["axes"] and c["operations"][k:] != center["operations"][CENTER_K:]:
                raise ValueError("support sweep suffix differs")
            if "gates" in c["axes"]:
                head = CENTER_K + WIDTH - 4
                if c["operations"][:head] != maxcase["operations"][:head]:
                    raise ValueError("gate sweep prefix differs")
                for i in range(4):
                    a, b = head + i * (length + 1), head + i * (LENGTHS[-1] + 1)
                    if c["operations"][a:a+length] != maxcase["operations"][b:b+length] or c["operations"][a+length] != maxcase["operations"][b+LENGTHS[-1]]:
                        raise ValueError("gate sweep nested block mismatch")
