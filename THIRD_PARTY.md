# Third-party dependencies and attribution

The project source is offered under the MIT license (see LICENSE).
No dependency wheels, shared libraries, or third-party SDK source trees
are redistributed in this repository. Dependencies are installed separately
and keep their own copyright notices and licenses. This notice is an
upstream-project license overview, not an exhaustive wheel/transitive
dependency compliance audit.

| Upstream project | Project license | Use |
| --- | --- | --- |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | BSD-3-Clause | Runtime arrays |
| [Qiskit](https://github.com/Qiskit/qiskit/blob/main/LICENSE.txt) | Apache-2.0 | Circuit input and local operators |
| [Qiskit Aer](https://github.com/Qiskit/qiskit-aer/blob/main/LICENSE.txt) | Apache-2.0 | Independent benchmark comparison |
| [Microsoft QDK](https://github.com/microsoft/qdk) | MIT | Independent public-API benchmark comparison |
| [PyQIR](https://github.com/qir-alliance/pyqir) | MIT | QDK dependency |
| [threadpoolctl](https://github.com/joblib/threadpoolctl) | BSD-3-Clause | Benchmark thread control |
| [MQT Bench](https://github.com/munich-quantum-toolkit/bench) | MIT | Optional: source of the circuits checked by one example; not installed with this package |

NumPy and other binary distributions may contain separately licensed
components; consult the notices in the exact installed distributions.
Other pinned benchmark dependencies are listed in
[reproduction/requirements.txt](reproduction/requirements.txt).
No endorsement by those projects is claimed. The affine map and phase
polynomial representation is established mathematics; this release
claims an engineering implementation, not invention of that representation.
