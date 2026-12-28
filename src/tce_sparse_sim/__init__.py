"""Exact sparse simulation of circuits dominated by permutation and phase gates.

"Exact" means no approximate truncation of amplitudes; ordinary floating-point
rounding applies. Not a general-purpose simulator: dense states are slow and
the support (number of nonzero amplitudes) is capped.

    from tce_sparse_sim import simulate
    result = simulate(circuit)            # circuit: qiskit.QuantumCircuit
    result.amplitudes                     # {basis index: complex amplitude}
"""
from .affine import AffinePhase, UnsupportedAffineGate
from .auto import DEFAULT_THRESHOLD, AutoProgram
from .program import (SparseProgram, SparseResult, SupportLimitExceeded,
                      prepare_sparse)

__version__ = "0.1.0"
__all__ = ["simulate", "prepare", "AutoProgram", "SparseProgram", "SparseResult",
           "SupportLimitExceeded", "AffinePhase", "UnsupportedAffineGate",
           "prepare_sparse", "DEFAULT_THRESHOLD"]


def prepare(circuit, *, threshold=DEFAULT_THRESHOLD, min_affine_run=4):
    """Compile a bound logical circuit once; call .run() on the result repeatedly."""
    return AutoProgram(prepare_sparse(circuit, mode="hybrid", min_affine_run=min_affine_run),
                       threshold=threshold)


def simulate(circuit, initial=0, *, max_support=4096, threshold=DEFAULT_THRESHOLD,
             min_affine_run=4):
    """Return the final sparse state of `circuit` applied to `initial`.

    initial: a basis index or a {basis index: amplitude} mapping.
    Raises SupportLimitExceeded when more than max_support amplitudes are nonzero
    after any step.
    """
    return prepare(circuit, threshold=threshold, min_affine_run=min_affine_run).run(
        initial, max_support=max_support)
