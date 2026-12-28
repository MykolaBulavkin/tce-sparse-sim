"""Array execution of a prepared SparseProgram.

The sparse state is kept as NumPy arrays (labels as uint64, or as rows of
64-bit words above 64 qubits; amplitudes as complex128) across affine blocks
and monomial local gates. Non-monomial local gates use the dictionary
LocalStep. Step order, support checks and exact-zero pruning follow
SparseProgram.run; results agree with it to rounding error, not bit for bit.
"""
from __future__ import annotations

import cmath

import numpy as np

from .affine import AffinePhase
from .program import LocalStep, SparseProgram, SupportLimitExceeded

MAX_WIDTH = 64
ONE = np.uint64(1)
WORD = (1 << 64) - 1


class VectorAffine:
    __slots__ = ("rows", "shifts", "offset", "masks", "thetas", "phase")

    def __init__(self, ir: AffinePhase):
        if ir.width > MAX_WIDTH:
            raise ValueError("vector affine candidate supports width <= 64")
        self.rows = np.array(ir.rows, dtype=np.uint64)
        self.shifts = np.arange(ir.width, dtype=np.uint64)[:, None]
        self.offset = np.uint64(ir.offset)
        self.masks = np.array([m for m, _ in ir.terms], dtype=np.uint64)
        self.thetas = np.array([t for _, t in ir.terms], dtype=np.float64)
        self.phase = float(ir.phase)

    def apply(self, keys, amps):
        if len(self.masks):
            parity = (np.bitwise_count(self.masks[:, None] & keys[None, :]) & 1)
            angles = self.phase + self.thetas @ parity.astype(np.float64)
        else:
            angles = np.full(len(keys), self.phase)
        bits = (np.bitwise_count(self.rows[:, None] & keys[None, :]) & 1).astype(np.uint64)
        out = np.bitwise_or.reduce(bits << self.shifts, axis=0) ^ self.offset
        return out, amps * np.exp(1j * angles)


class ArrayMonomial:
    """A monomial local gate applied to all labels at once."""
    __slots__ = ("shifts", "clear", "offsets", "values", "unit", "diagonal", "controlled_x")

    def __init__(self, step: LocalStep):
        if not step.monomial:
            raise ValueError("array monomial step requires a monomial gate")
        bits = step.bits
        self.shifts = [np.uint64(b.bit_length() - 1) for b in bits]
        self.clear = np.uint64(~step.mask & ((1 << 64) - 1))
        offsets = [col[0][0] for col in step.transitions]
        self.offsets = np.array(offsets, dtype=np.uint64)
        self.values = np.array([col[0][1] for col in step.transitions], dtype=np.complex128)
        self.unit = bool(np.all(self.values == 1))
        n = len(bits)
        identity = [sum(b for j, b in enumerate(bits) if col >> j & 1) for col in range(1 << n)]
        self.diagonal = offsets == identity
        self.controlled_x = None
        if self.unit and not self.diagonal:
            for target in range(n):
                controls = [j for j in range(n) if j != target]
                if all(offsets[col] == identity[col] ^ (
                        bits[target] if all(col >> j & 1 for j in controls) else 0)
                       for col in range(1 << n)):
                    self.controlled_x = ([self.shifts[j] for j in controls], self.shifts[target])
                    break

    def apply(self, keys, amps):
        if self.controlled_x is not None:
            controls, target = self.controlled_x
            if not controls:
                return keys ^ (ONE << target), amps
            selected = keys >> controls[0]
            for shift in controls[1:]:
                selected = selected & (keys >> shift)
            return keys ^ ((selected & ONE) << target), amps
        col = (keys >> self.shifts[0]) & ONE
        for j in range(1, len(self.shifts)):
            col |= ((keys >> self.shifts[j]) & ONE) << np.uint64(j)
        col = col.astype(np.intp)
        if not self.diagonal:
            keys = (keys & self.clear) | self.offsets[col]
        if not self.unit:
            amps = amps * self.values[col]
        return keys, amps


class ArrayProgram:
    def __init__(self, program: SparseProgram):
        if program.width > MAX_WIDTH:
            raise ValueError("array-state candidate supports width <= 64")
        self.width = program.width
        self.global_phase = program.global_phase
        steps = []
        for step in program.steps:
            if isinstance(step, AffinePhase):
                steps.append(VectorAffine(step))
            elif step.monomial:
                steps.append(ArrayMonomial(step))
            else:
                steps.append(step)
        self.steps = tuple(steps)

    def run(self, *, max_support=4096):
        keys = np.zeros(1, dtype=np.uint64)
        amps = np.ones(1, dtype=np.complex128)
        peak = 1
        for i, step in enumerate(self.steps):
            if isinstance(step, LocalStep):
                state = step.apply(dict(zip(keys.tolist(), amps.tolist())))
                count = len(state)
                keys = np.fromiter(state.keys(), dtype=np.uint64, count=count)
                amps = np.fromiter(state.values(), dtype=np.complex128, count=count)
            else:
                keys, amps = step.apply(keys, amps)
                if not amps.all():
                    keep = amps != 0
                    keys, amps = keys[keep], amps[keep]
            if len(keys) > max_support:
                raise SupportLimitExceeded(f"step {i}: support {len(keys)} exceeds {max_support}")
            peak = max(peak, len(keys))
        if self.global_phase:
            amps = amps * cmath.exp(1j * self.global_phase)
        return {x: v for x, v in zip(keys.tolist(), amps.tolist()) if v}, peak


def split(value, words):
    return [(value >> (64 * j)) & WORD for j in range(words)]


def to_words(labels, words):
    count = len(labels)
    return np.stack([np.fromiter(((x >> (64 * j)) & WORD for x in labels), dtype=np.uint64, count=count)
                     for j in range(words)])


def to_labels(keys):
    columns = [row.tolist() for row in keys]
    labels = columns[0]
    for j in range(1, len(columns)):
        shift = 64 * j
        labels = [a | (b << shift) for a, b in zip(labels, columns[j])]
    return labels


class WideAffine:
    __slots__ = ("words", "width", "rows", "offset", "masks", "thetas", "phase", "identity_rows")

    def __init__(self, ir: AffinePhase):
        self.width = ir.width
        self.words = w = (ir.width + 63) // 64
        self.identity_rows = [i for i, row in enumerate(ir.rows) if row == 1 << i]
        changed = [i for i, row in enumerate(ir.rows) if row != 1 << i]
        # Only non-identity rows are evaluated; the rest are copied.
        self.rows = [(i // 64, np.uint64(i % 64), [np.uint64(x) for x in split(ir.rows[i], w)])
                     for i in changed]
        self.offset = np.array(split(ir.offset, w), dtype=np.uint64)[:, None]
        self.masks = np.array([split(m, w) for m, _ in ir.terms], dtype=np.uint64).reshape(-1, w)
        self.thetas = np.array([t for _, t in ir.terms], dtype=np.float64)
        self.phase = float(ir.phase)

    def apply(self, keys, amps):
        w = self.words
        if len(self.thetas):
            counts = np.bitwise_count(self.masks[:, 0, None] & keys[0][None, :])
            for j in range(1, w):
                counts = counts ^ np.bitwise_count(self.masks[:, j, None] & keys[j][None, :])
            angles = self.phase + self.thetas @ (counts & 1).astype(np.float64)
        else:
            angles = np.full(keys.shape[1], self.phase)
        out = keys.copy()
        for word, shift, row in self.rows:
            out[word] &= ~(ONE << shift)
        for word, shift, row in self.rows:
            count = np.bitwise_count(row[0] & keys[0])
            for j in range(1, w):
                count = count ^ np.bitwise_count(row[j] & keys[j])
            out[word] |= (count.astype(np.uint64) & ONE) << shift
        out ^= self.offset
        return out, amps * np.exp(1j * angles)


class WideMonomial:
    __slots__ = ("wires", "clear", "offsets", "values", "unit", "diagonal", "controlled_x", "touched")

    def __init__(self, step: LocalStep, words: int):
        if not step.monomial:
            raise ValueError("array monomial step requires a monomial gate")
        bits = step.bits
        positions = [b.bit_length() - 1 for b in bits]
        self.wires = [(p // 64, np.uint64(p % 64)) for p in positions]
        offsets = [col[0][0] for col in step.transitions]
        self.touched = sorted({p // 64 for p in positions})
        self.clear = {j: np.uint64(~((step.mask >> (64 * j)) & WORD) & WORD) for j in self.touched}
        self.offsets = {j: np.array([(o >> (64 * j)) & WORD for o in offsets], dtype=np.uint64)
                        for j in self.touched}
        self.values = np.array([col[0][1] for col in step.transitions], dtype=np.complex128)
        self.unit = bool(np.all(self.values == 1))
        n = len(bits)
        identity = [sum(b for j, b in enumerate(bits) if col >> j & 1) for col in range(1 << n)]
        self.diagonal = offsets == identity
        self.controlled_x = None
        if self.unit and not self.diagonal:
            for target in range(n):
                controls = [j for j in range(n) if j != target]
                if all(offsets[col] == identity[col] ^ (
                        bits[target] if all(col >> j & 1 for j in controls) else 0)
                       for col in range(1 << n)):
                    self.controlled_x = ([self.wires[j] for j in controls], self.wires[target])
                    break

    def apply(self, keys, amps):
        """Mutates and returns keys; the caller owns the array."""
        if self.controlled_x is not None:
            controls, (word, shift) = self.controlled_x
            if not controls:
                keys[word] ^= ONE << shift
                return keys, amps
            selected = keys[controls[0][0]] >> controls[0][1]
            for cw, cs in controls[1:]:
                selected = selected & (keys[cw] >> cs)
            keys[word] ^= (selected & ONE) << shift
            return keys, amps
        word, shift = self.wires[0]
        col = (keys[word] >> shift) & ONE
        for j in range(1, len(self.wires)):
            word, shift = self.wires[j]
            col |= ((keys[word] >> shift) & ONE) << np.uint64(j)
        col = col.astype(np.intp)
        if not self.diagonal:
            for j in self.touched:
                keys[j] = (keys[j] & self.clear[j]) | self.offsets[j][col]
        if not self.unit:
            amps = amps * self.values[col]
        return keys, amps


class WideArrayProgram:
    def __init__(self, program: SparseProgram):
        self.width = program.width
        self.words = (program.width + 63) // 64
        self.global_phase = program.global_phase
        steps = []
        for step in program.steps:
            if isinstance(step, AffinePhase):
                steps.append(WideAffine(step))
            elif step.monomial:
                steps.append(WideMonomial(step, self.words))
            else:
                steps.append(step)
        self.steps = tuple(steps)

    def run(self, *, max_support=4096):
        keys = np.zeros((self.words, 1), dtype=np.uint64)
        amps = np.ones(1, dtype=np.complex128)
        peak = 1
        for i, step in enumerate(self.steps):
            if isinstance(step, LocalStep):
                state = step.apply(dict(zip(to_labels(keys), amps.tolist())))
                keys = to_words(list(state.keys()), self.words)
                amps = np.fromiter(state.values(), dtype=np.complex128, count=len(state))
            else:
                keys, amps = step.apply(keys, amps)
                if not amps.all():
                    keep = amps != 0
                    keys, amps = keys[:, keep], amps[keep]
            if len(amps) > max_support:
                raise SupportLimitExceeded(f"step {i}: support {len(amps)} exceeds {max_support}")
            peak = max(peak, len(amps))
        if self.global_phase:
            amps = amps * cmath.exp(1j * self.global_phase)
        return {x: v for x, v in zip(to_labels(keys), amps.tolist()) if v}, peak


def array_program(program: SparseProgram):
    """Single-word program for width <= 64, multi-word above."""
    return ArrayProgram(program) if program.width <= 64 else WideArrayProgram(program)
