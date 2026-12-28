"""Affine/phase intermediate representation of a restricted unitary class.

For computational basis x, U|x> = exp(i*(phase + sum(theta*parity(mask&x))))
|A*x xor offset>, with A invertible over GF(2). Bit i denotes Qiskit wire i.
Composition and inverse operate on this representation, without a dense
matrix. Floating point angles retain numerical (not formal exact) semantics.
Non-affine or non-monomial gates are explicitly unsupported.
"""
from collections import defaultdict
from dataclasses import dataclass
import cmath
import math
from numbers import Integral

from qiskit import QuantumCircuit
from qiskit.circuit.library import (CXGate, XGate, SwapGate, RZGate, PhaseGate,
                                    RZZGate, ZGate, SGate, SdgGate, TGate,
                                    TdgGate, IGate)


class UnsupportedAffineGate(ValueError):
    """The circuit is outside the supported affine/phase gate set."""


def _parity(x):
    return x.bit_count()&1


def _pull(mask,rows):
    result=0
    while mask:
        bit=mask&-mask
        result^=rows[bit.bit_length()-1]
        mask^=bit
    return result


def _apply(rows,x):
    return sum(_parity(row&x)<<i for i,row in enumerate(rows))


def _eliminate(rows):
    """Return inverse rows and the elementary operations reducing A to I."""
    n=len(rows)
    a=list(rows)
    inv=[1<<i for i in range(n)]
    steps=[]
    for i in range(n):
        pivot=next((j for j in range(i,n) if a[j]>>i&1),None)
        if pivot is None:
            raise ValueError("singular affine map")
        if pivot!=i:
            a[i],a[pivot]=a[pivot],a[i]
            inv[i],inv[pivot]=inv[pivot],inv[i]
            steps.append(("swap",i,pivot))
        for j in range(n):
            if j!=i and a[j]>>i&1:
                a[j]^=a[i]
                inv[j]^=inv[i]
                steps.append(("cx",i,j))
    return tuple(inv),steps


def _add_phase(terms,constants,mask,offset,theta):
    if offset:
        constants.append(theta)
        theta=-theta
    if mask and theta:
        terms[mask].append(theta)


def _canonical(terms):
    out=[]
    for mask,values in sorted(terms.items()):
        theta=math.fsum(values)
        if theta:
            out.append((mask,theta))
    return tuple(out)


@dataclass(frozen=True,slots=True)
class AffinePhase:
    """Immutable canonical-by-mask representation; not a minimal normal form."""
    width: int
    rows: tuple[int,...]
    offset: int
    terms: tuple[tuple[int,float],...]
    phase: float=0.

    def __post_init__(self):
        n=self.width
        if isinstance(n,bool) or not isinstance(n,int) or n<1:
            raise ValueError("invalid width")
        limit=1<<n
        if (not isinstance(self.rows,tuple) or len(self.rows)!=n or
                any(type(r) is not int or not 0<r<limit for r in self.rows)):
            raise ValueError("invalid affine rows")
        if type(self.offset) is not int or not 0<=self.offset<limit:
            raise ValueError("invalid offset")
        if not isinstance(self.terms,tuple) or not math.isfinite(self.phase):
            raise ValueError("invalid phase")
        previous=0
        for mask,theta in self.terms:
            if type(mask) is not int or not previous<mask<limit or not math.isfinite(theta) or theta==0:
                raise ValueError("invalid phase term or order")
            previous=mask
        _eliminate(self.rows)

    @classmethod
    def identity(cls,width):
        if isinstance(width,bool) or not isinstance(width,int) or width<1:
            raise ValueError("invalid width")
        return cls(width,tuple(1<<i for i in range(width)),0,())

    @classmethod
    def from_circuit(cls,circuit):
        """Extract a bound logical circuit; never cross an unsupported gate."""
        if circuit.layout is not None or circuit.num_clbits or circuit.parameters:
            raise ValueError("requires a bound logical circuit without classical bits or layout")
        n=circuit.num_qubits
        rows=[1<<i for i in range(n)]
        offset=0
        constants=[float(circuit.global_phase)]
        terms=defaultdict(list)
        for inst in circuit.data:
            op=inst.operation
            wires=tuple(circuit.find_bit(q).index for q in inst.qubits)
            if isinstance(op,XGate):
                offset^=1<<wires[0]
            elif isinstance(op,CXGate):
                if op.ctrl_state!=1:
                    raise UnsupportedAffineGate(op.name)
                a,b=wires
                rows[b]^=rows[a]
                if offset>>a&1:
                    offset^=1<<b
            elif isinstance(op,SwapGate):
                a,b=wires
                rows[a],rows[b]=rows[b],rows[a]
                if ((offset>>a)^(offset>>b))&1:
                    offset^=(1<<a)|(1<<b)
            elif isinstance(op,IGate):
                continue
            else:
                if isinstance(op,(RZGate,RZZGate,PhaseGate)):
                    theta=float(op.params[0])
                    if not math.isfinite(theta):
                        raise ValueError("nonfinite rotation")
                    if isinstance(op,(RZGate,RZZGate)):
                        constants.append(-theta/2)
                else:
                    theta=next((v for t,v in ((ZGate,math.pi),(SGate,math.pi/2),
                        (SdgGate,-math.pi/2),(TGate,math.pi/4),(TdgGate,-math.pi/4))
                        if isinstance(op,t)),None)
                    if theta is None:
                        raise UnsupportedAffineGate(op.name)
                mask=0
                for q in wires:
                    mask^=rows[q]
                bit=_parity(offset&sum(1<<q for q in wires))
                _add_phase(terms,constants,mask,bit,theta)
        return cls(n,tuple(rows),offset,_canonical(terms),math.fsum(constants))

    def then(self,other):
        """Apply self first, then other (operator product other @ self)."""
        if not isinstance(other,AffinePhase) or self.width!=other.width:
            raise ValueError("incompatible affine widths")
        terms=defaultdict(list)
        for mask,theta in self.terms:
            terms[mask].append(theta)
        constants=[self.phase,other.phase]
        for mask,theta in other.terms:
            _add_phase(terms,constants,_pull(mask,self.rows),
                       _parity(mask&self.offset),theta)
        rows=tuple(_pull(mask,self.rows) for mask in other.rows)
        offset=_apply(other.rows,self.offset)^other.offset
        return AffinePhase(self.width,rows,offset,_canonical(terms),math.fsum(constants))

    def inverse(self):
        rows,_=_eliminate(self.rows)
        offset=_apply(rows,self.offset)
        terms=defaultdict(list)
        constants=[-self.phase]
        for mask,theta in self.terms:
            _add_phase(terms,constants,_pull(mask,rows),_parity(mask&offset),-theta)
        return AffinePhase(self.width,rows,offset,_canonical(terms),math.fsum(constants))

    def basis(self,x):
        """Return (output basis integer, complex phase) without a statevector."""
        if isinstance(x,bool) or not isinstance(x,Integral) or not 0<=x<1<<self.width:
            raise ValueError("basis index outside width")
        x=int(x)
        phase=math.fsum([self.phase]+[theta for mask,theta in self.terms if _parity(mask&x)])
        return _apply(self.rows,x)^self.offset,cmath.exp(1j*phase)

    def to_circuit(self):
        """Reference lowering: independent parity gadgets, then affine map.

        This is a correctness baseline, not an optimized parity synthesizer.
        """
        q=QuantumCircuit(self.width)
        q.global_phase=self.phase
        for mask,theta in self.terms:
            wires=[i for i in range(self.width) if mask>>i&1]
            anchor=wires[-1]
            for i in wires[:-1]:
                q.cx(i,anchor)
            q.p(theta,anchor)
            for i in reversed(wires[:-1]):
                q.cx(i,anchor)
        _,steps=_eliminate(self.rows)
        for name,a,b in reversed(steps):
            if name=="cx":
                q.cx(a,b)
            else:
                q.swap(a,b)
        for i in range(self.width):
            if self.offset>>i&1:
                q.x(i)
        return q
