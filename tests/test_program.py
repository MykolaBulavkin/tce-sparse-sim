import math
import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Statevector, random_unitary

from tce_sparse_sim.program import prepare_sparse, SupportLimitExceeded


def dense(result,n):
    out=np.zeros(1<<n,dtype=complex)
    for x,a in result.amplitudes.items():
        out[x]=a
    return out


@pytest.mark.parametrize("mode",["direct","hybrid"])
def test_entangled_superposition(mode):
    q=QuantumCircuit(5)
    q.h(0)
    for i in range(4):
        q.cx(i,i+1)
    q.rz(.731,4)
    q.global_phase=.213
    p=prepare_sparse(q,mode=mode)
    result=p.run(max_support=2)
    assert set(result.amplitudes)=={0,31}
    assert result.peak_support==2
    assert result.norm_squared==pytest.approx(1.)
    np.testing.assert_allclose(dense(result,5),Statevector.from_instruction(q).data,
                               atol=1e-12,rtol=0)


@pytest.mark.parametrize("mode",["direct","hybrid"])
def test_interference_is_not_probability_only(mode):
    q=QuantumCircuit(2)
    q.h(0);q.z(0);q.h(0)
    q.h(1);q.h(1)
    result=prepare_sparse(q,mode=mode).run(max_support=4)
    np.testing.assert_allclose(dense(result,2),np.array([0.,1.,0.,0.]),
                               atol=1e-12,rtol=0)


@pytest.mark.parametrize("mode",["direct","hybrid"])
@pytest.mark.parametrize("seed",[37,91])
def test_arbitrary_sparse_input_and_mixed_local_matrices(mode,seed):
    q=QuantumCircuit(6)
    rng=np.random.default_rng(seed)
    q.global_phase=.317
    for _ in range(5):
        a,b=rng.choice(6,2,replace=False).tolist()
        q.x(a);q.cx(a,b);q.rz(float(rng.normal()),b);q.swap(a,b)
        q.rzz(float(rng.normal()),a,b);q.p(.517,b)
        q.h(b);q.ry(.417,a)
    q.append(UnitaryGate(random_unitary(8,seed=seed)),[5,0,3])
    q.append(CXGate(ctrl_state=0),[1,2])
    q.ccx(4,1,5);q.barrier()
    initial={0:.5,13:.5j,63:math.sqrt(.5)}
    data=np.zeros(64,dtype=complex)
    for x,a in initial.items():
        data[x]=a
    ref=Statevector(data).evolve(q).data
    result=prepare_sparse(q,mode=mode).run(initial,max_support=64)
    np.testing.assert_allclose(dense(result,6),ref,atol=1e-11,rtol=0)
    assert result.norm_squared==pytest.approx(1.,abs=1e-11)


def test_256_wire_ghz_without_dense_allocation():
    q=QuantumCircuit(256)
    q.h(0)
    for i in range(255):
        q.cx(i,i+1)
    q.rz(.71,255)
    p=prepare_sparse(q)
    assert p.affine_blocks==1
    assert p.affine_gates==256
    result=p.run(max_support=2)
    assert result.peak_support==2
    assert set(result.amplitudes)=={0,(1<<256)-1}
    assert result.amplitudes[0]==pytest.approx(np.exp(-.355j)/math.sqrt(2))
    assert result.amplitudes[(1<<256)-1]==pytest.approx(np.exp(.355j)/math.sqrt(2))


@pytest.mark.parametrize("mode",["direct","hybrid"])
def test_dense_state_support_limit_is_explicit(mode):
    q=QuantumCircuit(20)
    q.h(range(20))
    with pytest.raises(SupportLimitExceeded,match="support 128 exceeds 64"):
        prepare_sparse(q,mode=mode).run(max_support=64)


def test_affine_runs_do_not_cross_noncommuting_gates():
    q=QuantumCircuit(2)
    for _ in range(4):q.rz(.137,0)
    q.h(0)
    for _ in range(4):q.rz(.219,0)
    p=prepare_sparse(q)
    assert p.affine_blocks==2
    assert p.affine_gates==8
    assert len(p.steps)==3
    np.testing.assert_allclose(dense(p.run(),2),Statevector.from_instruction(q).data,
                               atol=1e-12,rtol=0)


def test_invalid_inputs_and_unsupported_gates():
    p=prepare_sparse(QuantumCircuit(3))
    for bad in (-1,8,{}, {0:complex(float("nan"),0)}, True):
        with pytest.raises(ValueError):
            p.run(bad)
    with pytest.raises(SupportLimitExceeded):
        p.run({0:.5,1:.5},max_support=1)
    q=QuantumCircuit(4)
    q.mcx([0,1,2],3)
    with pytest.raises(ValueError,match="unsupported local gate"):
        prepare_sparse(q)
    q=QuantumCircuit(2)
    q.rz(Parameter("a"),0)
    with pytest.raises(ValueError):
        prepare_sparse(q)
