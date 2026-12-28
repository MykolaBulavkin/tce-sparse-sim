import math
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator

from tce_sparse_sim.affine import AffinePhase, UnsupportedAffineGate


def circuit(n,seed):
    rng=random.Random(seed)
    q=QuantumCircuit(n)
    q.global_phase=.731
    for _ in range(3*n):
        a,b=rng.sample(range(n),2)
        theta=rng.uniform(-2,2)
        q.x(a);q.cx(a,b);q.rz(theta,b);q.swap(b,a)
        q.rzz(-theta,b,a);q.p(theta/3,a);q.t(b);q.sdg(a)
        q.z(a);q.s(b);q.tdg(a);q.id(b)
    return q


@pytest.mark.parametrize("seed",[7,31,89])
def test_basis_queries_and_lowering(seed):
    q=circuit(5,seed)
    ir=AffinePhase.from_circuit(q)
    expected=Operator(q).data
    actual=np.zeros_like(expected)
    for x in range(32):
        y,p=ir.basis(x)
        actual[y,x]=p
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-11)
    np.testing.assert_allclose(Operator(ir.to_circuit()).data,expected,rtol=0,atol=1e-11)


@pytest.mark.parametrize("seed",[17,61,109])
def test_composition_inverse_and_associativity(seed):
    a,b,c=(AffinePhase.from_circuit(circuit(4,seed+i)) for i in range(3))
    u=a.then(b)
    np.testing.assert_allclose(Operator(u.to_circuit()).data,
        Operator(b.to_circuit()).data@Operator(a.to_circuit()).data,rtol=0,atol=1e-11)
    inv=u.inverse()
    identity=np.eye(16)
    for expr in (u.then(inv),inv.then(u)):
        assert expr.rows==AffinePhase.identity(4).rows
        assert expr.offset==0
        np.testing.assert_allclose(Operator(expr.to_circuit()).data,identity,rtol=0,atol=1e-11)
    np.testing.assert_allclose(Operator(a.then(b).then(c).to_circuit()).data,
        Operator(a.then(b.then(c)).to_circuit()).data,rtol=0,atol=1e-11)


def test_repeated_parity_and_inverse_cancellation():
    q=QuantumCircuit(3)
    q.cx(0,1);q.p(.317,1);q.cx(0,1)
    q.rz(-.13,2);q.rz(.13,2)
    ir=AffinePhase.from_circuit(q)
    assert ir.terms==((3,.317),)
    cancel=ir.then(ir.inverse())
    assert cancel==AffinePhase.identity(3)


def test_offset_and_global_phase_are_not_ignored():
    q=QuantumCircuit(2)
    q.global_phase=.37
    q.x(0);q.rzz(.713,0,1);q.x(0)
    ir=AffinePhase.from_circuit(q)
    assert ir.offset==0
    assert ir.terms==((3,-.713),)
    assert ir.phase==pytest.approx(.37+.713/2)
    np.testing.assert_allclose(Operator(ir.to_circuit()).data,Operator(q).data,rtol=0,atol=1e-12)


@pytest.mark.parametrize("gate",["h","rx","ccx","barrier","open_cx"])
def test_unsupported_gates_rejected(gate):
    q=QuantumCircuit(3)
    if gate=="h":q.h(0)
    elif gate=="rx":q.rx(.317,1)
    elif gate=="ccx":q.ccx(0,1,2)
    elif gate=="barrier":q.barrier()
    else:q.append(CXGate(ctrl_state=0),[0,1])
    with pytest.raises(UnsupportedAffineGate):
        AffinePhase.from_circuit(q)


def test_invalid_inputs():
    with pytest.raises(ValueError,match="singular"):
        AffinePhase(2,(1,1),0,())
    with pytest.raises(ValueError):
        AffinePhase.identity(0)
    with pytest.raises(ValueError):
        AffinePhase.identity(2).then(AffinePhase.identity(3))
    with pytest.raises(ValueError):
        AffinePhase.identity(2).basis(4)
    q=QuantumCircuit(2)
    q.rz(Parameter("theta"),0)
    with pytest.raises(ValueError):
        AffinePhase.from_circuit(q)


def test_wide_basis_query_and_inverse_without_matrix():
    n=256
    q=QuantumCircuit(n)
    q.cx(0,255);q.x(5);q.rzz(.71,255,5);q.swap(1,255)
    ir=AffinePhase.from_circuit(q)
    x=(1<<255)|(1<<0)
    y,phase=ir.basis(x)
    assert y==((1<<5)|1)
    assert phase==pytest.approx(np.exp(1j*.71/2))
    z,undo=ir.inverse().basis(y)
    assert z==x
    assert phase*undo==pytest.approx(1.+0j)
