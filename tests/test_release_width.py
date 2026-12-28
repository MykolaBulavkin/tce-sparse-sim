"""Release admission regression: width limits do not change the measured paths."""
import pytest
from qiskit import QuantumCircuit
from tce_sparse_sim import prepare, prepare_sparse, AutoProgram, SparseProgram, simulate


@pytest.mark.parametrize("width", [0, 257])
def test_simulation_width_rejected(width):
    q = QuantumCircuit(width)
    for call in (prepare, prepare_sparse, simulate):
        with pytest.raises(ValueError, match="width"):
            call(q)
    program = SparseProgram(width, (), 0.0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="width"):
        AutoProgram(program)
