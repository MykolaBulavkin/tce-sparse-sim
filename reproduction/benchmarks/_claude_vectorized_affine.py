"""Opt-in array evaluation of AffinePhase blocks (width <= 64).

Research candidate only: production tce.sparse_simulator is not changed.
One affine block is applied to every amplitude at once with NumPy
(uint64 AND + popcount) in place of a Python-level call per amplitude.
Phase sums use a float64 dot product, not math.fsum, so results agree
with SparseProgram.run to rounding error, not bit for bit.
"""
from __future__ import annotations

import cmath

import numpy as np

from tce.algebraic_ir import AffinePhase
from tce.sparse_simulator import SparseProgram, SupportLimitExceeded

MAX_WIDTH = 64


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


class VectorProgram:
    """Same step sequence as a SparseProgram, affine blocks vectorized."""

    def __init__(self, program: SparseProgram):
        self.width = program.width
        self.global_phase = program.global_phase
        self.steps = tuple(VectorAffine(s) if isinstance(s, AffinePhase) else s
                           for s in program.steps)

    def run(self, *, max_support=4096):
        state = {0: 1. + 0j}
        peak = 1
        for i, step in enumerate(self.steps):
            if isinstance(step, VectorAffine):
                count = len(state)
                keys = np.fromiter(state.keys(), dtype=np.uint64, count=count)
                amps = np.fromiter(state.values(), dtype=np.complex128, count=count)
                out, values = step.apply(keys, amps)
                state = {x: v for x, v in zip(out.tolist(), values.tolist()) if v}
            else:
                state = step.apply(state)
            if len(state) > max_support:
                raise SupportLimitExceeded(f"step {i}: support {len(state)} exceeds {max_support}")
            peak = max(peak, len(state))
        if self.global_phase:
            phase = cmath.exp(1j * self.global_phase)
            state = {x: v * phase for x, v in state.items()}
        return state, peak
