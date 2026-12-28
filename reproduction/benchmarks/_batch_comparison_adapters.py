"""Research-only integration of Claude's unchanged vectorized candidate."""
from __future__ import annotations

import random
from time import perf_counter

import numpy as np

from benchmarks._claude_vectorized_affine import VectorAffine, VectorProgram
from benchmarks._simulator_joint_grid_worker import tce_invoke
from benchmarks._simulator_sparse_backends import _canonical_sparse
from tce.algebraic_ir import AffinePhase

VECTOR = "tce_vectorized"
SUPPORT = 4096
WORKSPACE_GUARD = 128 * 1024 ** 2


def vector_path(original):
    """Charge construction and conversion; never truncate high labels.

    The workspace estimate is a conservative admission guard for the
    tested array expression, not an independent measurement or a proof
    of the native allocator's peak. The parent worker also limits RSS.
    """
    if original.width > 64:
        return tce_invoke(original), {
            "vector_path": "original_scalar_width_fallback",
            "vectorized_blocks": 0, "workspace_guard_bytes": 0}, None
    blocks = [s for s in original.steps if isinstance(s, AffinePhase)]
    workspace = 32 * SUPPORT * max(
        [max(b.width, len(b.terms)) for b in blocks] or [0])
    if workspace > WORKSPACE_GUARD:
        raise ValueError("vector workspace guard exceeded")
    program = VectorProgram(original)

    def invoke():
        start = perf_counter()
        state, peak = program.run(max_support=SUPPORT)
        after_run = perf_counter()
        values = _canonical_sparse(state.items(), original.width)
        after_extract = perf_counter()
        return values, after_run - start, after_extract - after_run, peak

    return invoke, {
        "vector_path": "vectorized_affine" if blocks else "local_only_no_affine",
        "vectorized_blocks": len(blocks), "workspace_guard_bytes": workspace}, program


def check_vector_structure(original, candidate):
    if candidate is None:
        if original.width <= 64:
            raise AssertionError("unexpected width fallback")
        return
    if (candidate.width != original.width or candidate.global_phase != original.global_phase
            or len(candidate.steps) != len(original.steps)):
        raise AssertionError("vector program metadata differs")
    for a, b in zip(original.steps, candidate.steps):
        if isinstance(a, AffinePhase):
            if (not isinstance(b, VectorAffine) or b.rows.tolist() != list(a.rows)
                    or int(b.offset) != a.offset or b.phase != a.phase
                    or b.shifts[:, 0].tolist() != list(range(a.width))
                    or b.masks.tolist() != [m for m, _ in a.terms]
                    or b.thetas.tolist() != [v for _, v in a.terms]):
                raise AssertionError("vector affine data differs")
        elif a is not b:
            raise AssertionError("local step differs")


def vector_selfcheck():
    """Actual AffinePhase block comparisons with the pinned Claude file."""
    rng = random.Random(95117)
    fixtures = labels = 0
    maximum = 0.0
    for width in (1, 7, 8, 9, 32, 63, 64):
        for sample in range(12):
            rows = [1 << i for i in range(width)]
            if width > 1:
                for _ in range(4 * width):
                    a, b = rng.sample(range(width), 2)
                    rows[a] ^= rows[b]
            masks = sorted({rng.getrandbits(width) for _ in range(128)} - {0}) if sample else []
            offset = rng.getrandbits(width)
            terms = tuple((m, rng.uniform(-2, 2)) for m in masks)
            ir = AffinePhase(width, tuple(rows), offset, terms, rng.uniform(-3, 3))
            xs = list(dict.fromkeys([0, (1 << width) - 1, 1 << (width - 1)]
                                   + [rng.getrandbits(width) for _ in range(128)]))
            amps = np.array([complex(rng.uniform(-1, 1), rng.uniform(-1, 1))
                             for _ in xs], dtype=np.complex128)
            out, values = VectorAffine(ir).apply(np.array(xs, dtype=np.uint64), amps)
            for x, y, v, amp in zip(xs, out.tolist(), values.tolist(), amps.tolist()):
                expected, factor = ir.basis(x)
                error = abs(v - amp * factor)
                if y != expected or error > 1e-10:
                    raise AssertionError((width, sample, x, error))
                maximum = max(maximum, error)
                labels += 1
            fixtures += 1
    try:
        VectorAffine(AffinePhase.identity(65))
    except ValueError:
        pass
    else:
        raise AssertionError("wide block did not reject")
    return {"fixtures": fixtures, "labels": labels, "max_abs_error": maximum,
            "width65_rejected": True}
