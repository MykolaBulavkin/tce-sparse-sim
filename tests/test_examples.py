"""The README example must keep working: a ripple-carry adder checked against integer addition."""
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "adder_check", Path(__file__).resolve().parents[1] / "examples" / "adder_check.py")
adder_check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adder_check)


@pytest.mark.parametrize("n,bits", [(1, 1), (2, 2), (5, 3), (31, 4), (32, 5), (63, 6), (100, 6), (127, 3)])
def test_adder_matches_integer_addition(n, bits):
    report = adder_check.check(n=n, pairs=12, superposed_bits=bits, seed=n)
    assert report["qubits"] == 2 * n + 2 and report["gates"] == 6 * n + 1


def test_adder_exhaustive_small():
    n = 3
    program = adder_check.prepare(adder_check.adder(n))
    for a in range(8):
        for b in range(8):
            (index, amplitude), = program.run(adder_check.encode(n, a, b)).amplitudes.items()
            assert adder_check.decode(n, index) == (a, a + b, 0) and amplitude == 1
