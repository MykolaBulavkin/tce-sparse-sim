"""Opt-in array-state execution of a prepared SparseProgram (width <= 64).

Research candidate only: production tce.sparse_simulator is not changed.
The sparse state is kept as two NumPy arrays (uint64 labels, complex128
amplitudes) across affine blocks and monomial local gates; only
non-monomial local gates go through the original dictionary LocalStep.
Step order, support checks and exact-zero pruning follow SparseProgram.run.
Results agree with it to rounding error, not bit for bit.
"""
from __future__ import annotations

import cmath

import numpy as np

from benchmarks._claude_vectorized_affine import MAX_WIDTH, VectorAffine
from tce.algebraic_ir import AffinePhase
from tce.sparse_simulator import LocalStep, SparseProgram, SupportLimitExceeded

ONE = np.uint64(1)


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
