"""One entry point that picks scalar or array execution per step by support.

Research candidate only: production tce.sparse_simulator is not changed.
Rule: a step runs on arrays when the current support is at least `threshold`
and the step is an affine block or a monomial local gate; otherwise it runs
through the original scalar code (AffinePhase.basis / LocalStep.apply).
Non-monomial gates always use the original dictionary LocalStep.
The threshold is a constructor argument. Default 8: the value with the smallest
worst-case and mean regret on the owner-host tuning study
(results/claude_dispatch_threshold_v1_owner_host, 28 cases, widths 64 and 256).
"""
from __future__ import annotations

import cmath

import numpy as np

from benchmarks._claude_array_state_wide import array_program, to_labels, to_words
from tce.algebraic_ir import AffinePhase
from tce.sparse_simulator import LocalStep, SparseProgram, SupportLimitExceeded

DEFAULT_THRESHOLD = 8


class AutoProgram:
    def __init__(self, program: SparseProgram, *, threshold: int = DEFAULT_THRESHOLD):
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
            raise ValueError("threshold must be a positive integer")
        self.width = program.width
        self.words = (program.width + 63) // 64
        self.global_phase = program.global_phase
        self.threshold = threshold
        self.scalar_steps = program.steps
        self.array_steps = array_program(program).steps

    def _to_arrays(self, state):
        count = len(state)
        amps = np.fromiter(state.values(), dtype=np.complex128, count=count)
        if self.words == 1:
            return np.fromiter(state.keys(), dtype=np.uint64, count=count), amps
        return to_words(list(state.keys()), self.words), amps

    def _to_dict(self, keys, amps):
        labels = keys.tolist() if self.words == 1 else to_labels(keys)
        return {x: v for x, v in zip(labels, amps.tolist()) if v}

    def run(self, *, max_support=4096):
        state = {0: 1. + 0j}       # dictionary form, valid when arrays is None
        arrays = None              # (keys, amps) form
        peak = 1
        array_steps_used = 0
        for i, (scalar, vector) in enumerate(zip(self.scalar_steps, self.array_steps)):
            support = len(state) if arrays is None else len(arrays[1])
            use_arrays = support >= self.threshold and not isinstance(vector, LocalStep)
            if use_arrays:
                if arrays is None:
                    arrays = self._to_arrays(state)
                keys, amps = vector.apply(*arrays)
                if not amps.all():
                    keep = amps != 0
                    keys, amps = (keys[keep] if self.words == 1 else keys[:, keep]), amps[keep]
                arrays = (keys, amps)
                support = len(amps)
                array_steps_used += 1
            else:
                if arrays is not None:
                    state = self._to_dict(*arrays)
                    arrays = None
                if isinstance(scalar, AffinePhase):
                    updated = {}
                    for x, amp in state.items():
                        y, phase = scalar.basis(x)
                        v = amp * phase
                        if v:
                            updated[y] = v
                    state = updated
                else:
                    state = scalar.apply(state)
                support = len(state)
            if support > max_support:
                raise SupportLimitExceeded(f"step {i}: support {support} exceeds {max_support}")
            peak = max(peak, support)
        if arrays is not None:
            state = self._to_dict(*arrays)
        if self.global_phase:
            phase = cmath.exp(1j * self.global_phase)
            state = {x: v * phase for x, v in state.items()}
        self.last_array_steps = array_steps_used
        return state, peak
