"""One entry point that picks scalar or array execution per step by support.

Rule: a step runs on arrays when the current support is at least `threshold`
and the step is an affine block or a monomial local gate; otherwise it runs
through the scalar code (AffinePhase.basis / LocalStep.apply). Non-monomial
gates always use the dictionary LocalStep. Default threshold 8: the value with
the smallest worst-case and mean regret in the tuning study (widths 64 and 256).
"""
from __future__ import annotations

import cmath
from collections.abc import Mapping
import math

import numpy as np

from .affine import AffinePhase
from .arrays import array_program, to_labels, to_words
from .program import LocalStep, SparseProgram, SparseResult, SupportLimitExceeded, _integer


DEFAULT_THRESHOLD = 8
# Admission guard used in the final study: the largest temporaries of one
# affine block are about 32 bytes x support x max(width, phase terms).
WORKSPACE_LIMIT = 128 * 1024 ** 2


class AutoProgram:
    def __init__(self, program: SparseProgram, *, threshold: int = DEFAULT_THRESHOLD):
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
            raise ValueError("threshold must be a positive integer")
        if not _integer(program.width) or not 1 <= program.width <= 256:
            raise ValueError("simulation width must be in 1..256")
        self.width = program.width
        self.words = (program.width + 63) // 64
        self.global_phase = program.global_phase
        self.threshold = threshold
        self.scalar_steps = program.steps
        self.array_steps = array_program(program).steps
        self.workspace_unit = 32 * max([max(s.width, len(s.terms)) for s in program.steps
                                        if isinstance(s, AffinePhase)] or [0])
        self.last_array_steps = 0
        self.last_path = None

    def _to_arrays(self, state):
        count = len(state)
        amps = np.fromiter(state.values(), dtype=np.complex128, count=count)
        if self.words == 1:
            return np.fromiter(state.keys(), dtype=np.uint64, count=count), amps
        return to_words(list(state.keys()), self.words), amps

    def _to_dict(self, keys, amps):
        labels = keys.tolist() if self.words == 1 else to_labels(keys)
        return {x: v for x, v in zip(labels, amps.tolist()) if v}

    def run(self, initial=0, *, max_support=4096):
        """Evolve a basis state or an explicit sparse amplitude mapping."""
        if not _integer(max_support) or max_support < 1:
            raise ValueError("max_support must be positive")
        if _integer(initial):
            initial = {int(initial): 1. + 0j}
        if not isinstance(initial, Mapping):
            raise ValueError("initial must be an integer or amplitude mapping")
        state = {}                 # dictionary form, valid when arrays is None
        for x, amp in initial.items():
            if not _integer(x) or not 0 <= x < 1 << self.width:
                raise ValueError("initial basis index outside width")
            v = complex(amp)
            if not math.isfinite(v.real) or not math.isfinite(v.imag):
                raise ValueError("nonfinite initial amplitude")
            if v:
                state[int(x)] = v
            if len(state) > max_support:
                raise SupportLimitExceeded("initial support exceeds budget")
        if not state:
            raise ValueError("initial state has no nonzero amplitudes")
        arrays = None              # (keys, amps) form
        peak = len(state)
        array_steps_used = 0
        # Arrays are not used at all when one block could need more workspace
        # than the limit at this support cap; the scalar path is exact.
        arrays_allowed = self.workspace_unit * max_support <= WORKSPACE_LIMIT
        for i, (scalar, vector) in enumerate(zip(self.scalar_steps, self.array_steps)):
            support = len(state) if arrays is None else len(arrays[1])
            use_arrays = (arrays_allowed and support >= self.threshold
                          and not isinstance(vector, LocalStep))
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
        self.last_path = "auto" if arrays_allowed else "scalar_workspace_fallback"
        return SparseResult(state, peak)
