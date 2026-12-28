"""Experimental bit-index path and independent gate-by-gate dictionary baseline."""
from __future__ import annotations

import cmath
from dataclasses import dataclass
import math
import random
from types import SimpleNamespace


def apply_unrolled(step, state):
    """For validated monomial LocalSteps; only the column index is changed."""
    if not step.monomial:
        raise ValueError("requires monomial step")
    out = {}
    bits, transitions, clear = step.bits, step.transitions, ~step.mask
    if len(bits) == 1:
        b0, = bits
        for x, amp in state.items():
            col = 1 if x & b0 else 0
            offset, value = transitions[col][0]
            y = (x & clear) | offset
            v = amp * value
            if v:
                out[y] = v
    elif len(bits) == 2:
        b0, b1 = bits
        for x, amp in state.items():
            col = (1 if x & b0 else 0) | (2 if x & b1 else 0)
            offset, value = transitions[col][0]
            y = (x & clear) | offset
            v = amp * value
            if v:
                out[y] = v
    elif len(bits) == 3:
        b0, b1, b2 = bits
        for x, amp in state.items():
            col = ((1 if x & b0 else 0) | (2 if x & b1 else 0)
                   | (4 if x & b2 else 0))
            offset, value = transitions[col][0]
            y = (x & clear) | offset
            v = amp * value
            if v:
                out[y] = v
    else:
        raise ValueError("unsupported arity")
    return out


def generator_reference(step, state):
    out = {}
    for x, amp in state.items():
        col = sum((1 << j) for j, b in enumerate(step.bits) if x & b)
        offset, value = step.transitions[col][0]
        v = amp * value
        if v:
            out[(x & ~step.mask) | offset] = v
    return out


def check_local_index(original=generator_reference, factory=SimpleNamespace):
    """720 fixtures; all columns, random spectators, wire orders and phases."""
    rng = random.Random(20261227)
    count = 0
    for width in (3, 8, 64, 65, 128, 256):
        for arity in (1, 2, 3):
            for sample in range(40):
                wires = rng.sample(range(width), arity)
                if sample % 2 == 0:
                    wires = [width - 1] + rng.sample(range(width - 1), arity - 1)
                bits = tuple(1 << w for w in wires)
                mask = sum(bits)
                dim = 1 << arity
                offsets = [sum(b for j, b in enumerate(bits) if i >> j & 1)
                           for i in range(dim)]
                perm = list(range(dim))
                rng.shuffle(perm)
                phases = (1, -1, 1j, -1j, complex(.6, .8))
                step = factory(bits=bits, mask=mask, monomial=True,
                               transitions=tuple(((offsets[p], complex(rng.choice(phases))),)
                                                 for p in perm))
                state = {}
                for spectator in (0, rng.getrandbits(width) & ~mask):
                    cols = list(range(dim))
                    rng.shuffle(cols)
                    for col in cols:
                        state[spectator | offsets[col]] = complex(rng.randint(-9, 9), rng.randint(-9, 9)) / 16
                if sample % 4 == 0:
                    state[next(iter(state))] = 0j
                before = list(state.items())
                if list(original(step, state).items()) != list(apply_unrolled(step, state).items()):
                    raise AssertionError((width, arity, sample, wires))
                if list(state.items()) != before:
                    raise AssertionError("input mutated")
                count += 1
    return count


SIGNATURES = {"x": (1, 0), "cx": (2, 0), "ccx": (3, 0), "swap": (2, 0),
              "p": (1, 1), "rz": (1, 1), "rzz": (2, 1), "ry": (1, 1), "h": (1, 0)}


@dataclass(frozen=True, slots=True)
class DictionaryProgram:
    width: int
    # Each tuple is one gate; no affine fusion or trajectory accumulation.
    gates: tuple
    phase: complex

    def run(self, max_support=4096):
        if type(max_support) is not int or max_support < 1:
            raise ValueError("invalid support cap")
        state = {0: 1 + 0j}
        peak = 1
        for name, bits, values in self.gates:
            a = bits[0]
            if name == "x":
                state = {x ^ a: v for x, v in state.items()}
            elif name == "cx":
                b = bits[1]
                state = {x ^ (b if x & a else 0): v for x, v in state.items()}
            elif name == "ccx":
                b, c = bits[1:]
                state = {x ^ (c if x & a and x & b else 0): v for x, v in state.items()}
            elif name == "swap":
                b = bits[1]
                mask = a | b
                state = {x ^ (mask if bool(x & a) != bool(x & b) else 0): v for x, v in state.items()}
            elif name in ("p", "rz"):
                z0, z1 = values
                state = {x: v * (z1 if x & a else z0) for x, v in state.items()}
                state = {x: v for x, v in state.items() if v != 0j}
            elif name == "rzz":
                b = bits[1]
                z0, z1 = values
                state = {x: v * (z1 if bool(x & a) != bool(x & b) else z0) for x, v in state.items()}
                state = {x: v for x, v in state.items() if v != 0j}
            else:
                # Two-by-two mixing. Accumulate both incoming contributions.
                co, si = values
                out = {}
                for x, v in state.items():
                    diag = -co if name == "h" and x & a else co
                    off = -si if name == "ry" and x & a else si
                    out[x] = out.get(x, 0j) + diag * v
                    y = x ^ a
                    out[y] = out.get(y, 0j) + off * v
                state = {x: v for x, v in out.items() if v != 0j}
            if len(state) > max_support:
                raise ValueError("dictionary support limit exceeded")
            peak = max(peak, len(state))
        if self.phase != 1:
            state = {x: v * self.phase for x, v in state.items()}
        return state, peak


def prepare_dictionary(record):
    """Compile explicit gate records to masks and coefficients, not an IR."""
    width = record["width"]
    if type(width) is not int or not 1 <= width <= 256 or record["initial_basis"] != 0:
        raise ValueError("dictionary requires a valid width and zero input")
    phase = float(record["global_phase"])
    if not math.isfinite(phase):
        raise ValueError("nonfinite phase")
    gates = []
    for g in record["operations"]:
        name, wires, params = g["name"], g["wires"], g["params"]
        if (name not in SIGNATURES or (len(wires), len(params)) != SIGNATURES[name]
                or any(type(w) is not int or not 0 <= w < width for w in wires)
                or len(set(wires)) != len(wires)
                or any(type(p) not in (int, float) or not math.isfinite(p) for p in params)):
            raise ValueError("unsupported dictionary gate or signature")
        angle = float(params[0]) if params else 0.0
        if name in ("rz", "rzz"):
            values = (cmath.exp(-.5j * angle), cmath.exp(.5j * angle))
        elif name == "p":
            values = (1 + 0j, cmath.exp(1j * angle))
        elif name == "ry":
            values = (math.cos(angle / 2), math.sin(angle / 2))
        elif name == "h":
            values = (math.sqrt(.5), math.sqrt(.5))
        else:
            values = ()
        gates.append((name, tuple(1 << w for w in wires), values))
    return DictionaryProgram(width, tuple(gates), cmath.exp(1j * phase))
