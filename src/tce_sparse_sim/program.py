"""Bounded sparse-superposition evolution with affine-phase IR blocks.

No amplitude threshold, sampling or approximate truncation is used.
Numeric cancellation is subject to floating-point error. The support limit
is checked after each step; a local gate can temporarily generate at most
8 times the previous support. This is a restricted sparse simulator, not
an efficient representation of arbitrary quantum states.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import cmath
import math
from numbers import Integral

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, Gate
from qiskit.circuit.library import (CXGate, XGate, SwapGate, RZGate, PhaseGate,
                                    RZZGate, ZGate, SGate, SdgGate, TGate,
                                    TdgGate, IGate)
from qiskit.quantum_info import Operator

from .affine import AffinePhase


AFFINE_GATES=(CXGate,XGate,SwapGate,RZGate,PhaseGate,RZZGate,ZGate,
              SGate,SdgGate,TGate,TdgGate,IGate)
MAX_LOCAL_WIDTH=3


class SupportLimitExceeded(ValueError):
    """A sparse state exceeded the configured support budget."""


def _integer(x):
    return isinstance(x,Integral) and not isinstance(x,bool)


def _is_affine(op):
    return isinstance(op,AFFINE_GATES) and (
        not isinstance(op,CXGate) or op.ctrl_state==1)


@dataclass(frozen=True,slots=True)
class LocalStep:
    bits: tuple[int,...]
    mask: int
    transitions: tuple[tuple[tuple[int,complex],...],...]
    monomial: bool

    def apply(self,state):
        out={}
        bits=self.bits
        transitions=self.transitions
        clear=~self.mask
        if self.monomial:
            # A monomial unitary maps distinct input labels to distinct outputs.
            for x,amp in state.items():
                col=sum((1<<j) for j,b in enumerate(bits) if x&b)
                offset,value=transitions[col][0]
                y=(x&clear)|offset
                v=amp*value
                if v:
                    out[y]=v
        else:
            for x,amp in state.items():
                col=sum((1<<j) for j,b in enumerate(bits) if x&b)
                base=x&clear
                for offset,value in transitions[col]:
                    y=base|offset
                    out[y]=out.get(y,0j)+value*amp
            out={x:amp for x,amp in out.items() if amp!=0}
        return out


def _local_step(op,wires):
    if not isinstance(op,Gate) or not 1<=len(wires)<=MAX_LOCAL_WIDTH:
        raise ValueError("unsupported local gate: "+op.name)
    bits=tuple(1<<i for i in wires)
    if len(set(bits))!=len(bits):
        raise ValueError("duplicate gate wires")
    dim=1<<len(bits)
    matrix=np.asarray(Operator(op).data,dtype=np.complex128)
    if matrix.shape!=(dim,dim) or not np.isfinite(matrix).all():
        raise ValueError("invalid local matrix")
    # Reject nonunitary custom instructions rather than silently simulating them.
    if not np.allclose(matrix.conj().T@matrix,np.eye(dim),atol=1e-12,rtol=0):
        raise ValueError("nonunitary local matrix")
    offsets=tuple(sum(b for j,b in enumerate(bits) if row>>j&1)
                  for row in range(dim))
    transitions=tuple(tuple((offsets[row],complex(matrix[row,col]))
                            for row in range(dim) if matrix[row,col]!=0)
                      for col in range(dim))
    monomial=all(len(col)==1 for col in transitions) and (
        len({col[0][0] for col in transitions})==dim)
    return LocalStep(bits,sum(bits),transitions,monomial)


@dataclass(frozen=True,slots=True)
class SparseResult:
    amplitudes: dict[int,complex]
    peak_support: int

    @property
    def norm_squared(self):
        return math.fsum(abs(a)**2 for a in self.amplitudes.values())


@dataclass(frozen=True,slots=True)
class SparseProgram:
    width: int
    steps: tuple[AffinePhase|LocalStep,...]
    global_phase: float
    gate_count: int
    affine_blocks: int
    affine_gates: int
    phase_terms: int

    def run(self,initial=0,*,max_support=4096):
        """Evolve a basis state or explicit sparse amplitude mapping."""
        if not _integer(max_support) or max_support<1:
            raise ValueError("max_support must be positive")
        if _integer(initial):
            initial={int(initial):1.+0j}
        if not isinstance(initial,Mapping):
            raise ValueError("initial must be an integer or amplitude mapping")
        state={}
        for x,amp in initial.items():
            if not _integer(x) or not 0<=x<1<<self.width:
                raise ValueError("initial basis index outside width")
            v=complex(amp)
            if not math.isfinite(v.real) or not math.isfinite(v.imag):
                raise ValueError("nonfinite initial amplitude")
            if v:
                state[int(x)]=v
            if len(state)>max_support:
                raise SupportLimitExceeded("initial support exceeds budget")
        if not state:
            raise ValueError("initial state has no nonzero amplitudes")
        peak=len(state)
        for i,step in enumerate(self.steps):
            if isinstance(step,AffinePhase):
                updated={}
                for x,amp in state.items():
                    y,phase=step.basis(x)
                    v=amp*phase
                    if v:
                        updated[y]=v
                state=updated
            else:
                state=step.apply(state)
            if len(state)>max_support:
                raise SupportLimitExceeded(
                    f"step {i}: support {len(state)} exceeds {max_support}")
            peak=max(peak,len(state))
        if self.global_phase:
            phase=cmath.exp(1j*self.global_phase)
            state={x:v*phase for x,v in state.items()}
        return SparseResult(state,peak)


def prepare_sparse(circuit,*,mode="hybrid",min_affine_run=4):
    """Build local sparse steps, optionally replacing long affine runs.

    Direct mode is a gate-by-gate sparse reference. Hybrid mode uses the
    same local transitions for non-affine gates, and no additional wires.
    Barriers are identity for simulation (not scheduling constraints).
    """
    if mode not in ("direct","hybrid"):
        raise ValueError("unknown sparse mode")
    if not _integer(min_affine_run) or min_affine_run<1:
        raise ValueError("min_affine_run must be positive")
    if not 1 <= circuit.num_qubits <= 256:
        raise ValueError("simulation width must be in 1..256")
    if (circuit.num_qubits<1 or circuit.layout is not None
            or circuit.num_clbits or circuit.parameters):
        raise ValueError("requires a bound logical circuit without classical bits or layout")
    n=circuit.num_qubits
    phase=float(circuit.global_phase)
    if not math.isfinite(phase):
        raise ValueError("nonfinite global phase")
    steps=[];run=[]
    gate_count=affine_blocks=affine_gates=phase_terms=0
    local_cache={}
    def local(op,wires):
        # Reuse only known standard affine gate matrices, not custom gates.
        if _is_affine(op):
            key=(op.base_class,tuple(float(p) for p in op.params),wires)
            if key not in local_cache:
                local_cache[key]=_local_step(op,wires)
            return local_cache[key]
        return _local_step(op,wires)
    def flush():
        nonlocal affine_blocks,affine_gates,phase_terms
        if len(run)>=min_affine_run:
            q=QuantumCircuit(n)
            for op,wires in run:
                q.append(op,wires)
            ir=AffinePhase.from_circuit(q)
            steps.append(ir)
            affine_blocks+=1
            affine_gates+=len(run)
            phase_terms+=len(ir.terms)
        else:
            steps.extend(local(op,wires) for op,wires in run)
        run.clear()
    for inst in circuit.data:
        op=inst.operation
        if isinstance(op,Barrier):
            continue
        if inst.clbits:
            raise ValueError("classical instruction not supported")
        wires=tuple(circuit.find_bit(q).index for q in inst.qubits)
        gate_count+=1
        if mode=="hybrid" and _is_affine(op):
            run.append((op,wires))
        else:
            flush()
            steps.append(local(op,wires))
    flush()
    return SparseProgram(n,tuple(steps),phase,gate_count,affine_blocks,
                         affine_gates,phase_terms)
