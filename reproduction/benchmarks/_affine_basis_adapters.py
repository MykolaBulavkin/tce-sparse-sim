"""Opt-in adapters for validated AffinePhase objects; no production edits."""
from __future__ import annotations

import cmath
from dataclasses import dataclass, replace
import math
from numbers import Integral
import random

from benchmarks._affine_basis_candidate import apply_tables, phase_inline, row_tables
from tce.algebraic_ir import AffinePhase, _apply, _parity

VARIANTS = ("tce_hybrid", "tce_phase_inline", "tce_row_table", "tce_affine_combined")


@dataclass(frozen=True, slots=True)
class AffineCandidate(AffinePhase):
    tables: tuple[tuple[int, ...], ...] | None = None
    inline: bool = False

    def basis(self, x):
        if isinstance(x, bool) or not isinstance(x, Integral) or not 0 <= x < 1 << self.width:
            raise ValueError("basis index outside width")
        x = int(x)
        if self.inline:
            factor = phase_inline(self.phase, self.terms, x)
        else:
            angle = math.fsum([self.phase] + [theta for mask, theta in self.terms if _parity(mask & x)])
            factor = cmath.exp(1j * angle)
        mapped = _apply(self.rows, x) if self.tables is None else apply_tables(self.tables, x)
        return mapped ^ self.offset, factor


def adapt_block(block, variant):
    if variant not in VARIANTS[1:]:
        raise ValueError("unknown affine variant")
    tables = row_tables(block.rows) if variant in ("tce_row_table", "tce_affine_combined") else None
    # Construction runs the inherited AffinePhase validation. Charge this cost.
    return AffineCandidate(block.width, block.rows, block.offset, block.terms,
                           block.phase, tables, variant in ("tce_phase_inline", "tce_affine_combined"))


def adapt_program(original, variant):
    if variant == VARIANTS[0]:
        return original
    if variant not in VARIANTS[1:]:
        raise ValueError("unknown affine variant")
    steps = tuple(adapt_block(s, variant) if isinstance(s, AffinePhase) else s for s in original.steps)
    return replace(original, steps=steps)


def check_structure(original, candidate, variant):
    if replace(candidate, steps=original.steps) != original or len(candidate.steps) != len(original.steps):
        raise AssertionError("program metadata changed")
    blocks = entries = 0
    for a, b in zip(original.steps, candidate.steps):
        if variant != VARIANTS[0] and isinstance(a, AffinePhase):
            if (type(b) is not AffineCandidate
                    or (a.width, a.rows, a.offset, a.terms, a.phase) !=
                       (b.width, b.rows, b.offset, b.terms, b.phase)):
                raise AssertionError("affine map or phase changed")
            if b.inline != (variant in ("tce_phase_inline", "tce_affine_combined")):
                raise AssertionError("phase selection differs from variant")
            has_tables = variant in ("tce_row_table", "tce_affine_combined")
            if (b.tables is not None) != has_tables:
                raise AssertionError("table selection differs from variant")
            blocks += 1
            entries += sum(len(t) for t in b.tables or ())
        elif a is not b:
            raise AssertionError("non-affine step or baseline changed")
    return {"replaced_blocks": blocks, "table_entries": entries}


def integration_check():
    """Exercise actual subclass behavior, including invalid basis arguments."""
    rng = random.Random(418401)
    checks = 0
    for width in (1, 7, 8, 9, 64, 65, 128, 256):
        for _ in range(3):
            rows = [1 << i for i in range(width)]
            if width > 1:
                for _ in range(3 * width):
                    a, b = rng.sample(range(width), 2)
                    rows[a] ^= rows[b]
            masks = sorted({rng.getrandbits(width) for _ in range(80)} - {0})
            terms = tuple((m, rng.choice((-1, 1)) * rng.uniform(.1, 1.0)) for m in masks)
            original = AffinePhase(width, tuple(rows), rng.getrandbits(width), terms,
                                   rng.uniform(-1.0, 1.0))
            for variant in VARIANTS[1:]:
                candidate = adapt_block(original, variant)
                for x in [0, (1 << width) - 1, 1 << (width - 1)] + [rng.getrandbits(width) for _ in range(32)]:
                    if original.basis(x) != candidate.basis(x):
                        raise AssertionError((width, variant, x))
                    checks += 1
                for x in (True, -1, 1 << width, 0.5):
                    try:
                        candidate.basis(x)
                    except ValueError:
                        checks += 1
                    else:
                        raise AssertionError("invalid basis argument accepted")
    return checks
