"""Frozen final protocol, independent of simulator imports."""
from __future__ import annotations

STUDY = "tce-simulator-final-v1"
SCALAR = ("tce_hybrid", "tce_phase_inline", "tce_row_table",
          "tce_affine_combined", "tce_hybrid_unrolled",
          "tce_direct", "tce_direct_unrolled")
ENGINES = SCALAR + ("dictionary", "tce_vectorized", "tce_array", "tce_auto", "qdk_sparse")
CALIBRATION_ENGINES = ("tce_hybrid", "tce_affine_combined", "tce_array", "tce_auto")
TCE_CAP = 4096
AUTO_THRESHOLD = 8
WORKSPACE_LIMIT = 128 * 1024 ** 2
RSS_LIMIT = 1024 ** 3
CHILD_SECONDS = 360.0
STUDY_SECONDS = 9000.0
MODES = ("prepared_public", "fresh_public")
WARMUPS, REPEATS = 5, 25
# Bound gate-by-gate Python comparators on the predeclared large-support anchors.
DIRECT_EXCLUSIONS = ("generic_n64_s4096", "repeated_n64_s4096")
THREAD_ENV = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE", "OMP_THREAD_LIMIT": "1",
    "RAYON_NUM_THREADS": "1", "PYTHONHASHSEED": "0",
}
HOLDOUT_HASH = "f372191cfb42eed49dbd4f036165e8eb062448b0e14ac6ae593cd9d57cf7ce38"
CLAUDE_REVISION = "d385dcf1eceee5493822b67c29e7d116a7419b05"
PINNED_BLOBS = {
    "benchmarks/_simulator_final_holdout.py": "8f7b2b97279fd84837500ec1d4e0e49638c02dfe",
    "benchmarks/_claude_array_adapters.py": "df0560fdb1cc7397fd93bf21a0d125ab138a33d2",
    "benchmarks/_claude_array_state.py": "a9dd86dae65f2b8330431ebbd57d08afe893a80c",
    "benchmarks/_claude_array_state_wide.py": "80accb9633a734f5688d460df1d69b540627cf45",
    "benchmarks/_claude_auto_program.py": "94ea2b7a21b173185842348bc72ef7dccffaad05",
    "benchmarks/_claude_vectorized_affine.py": "178caf47ecdaf8d4be3f4f7e443c0ba77941ed3e",
    "tests/test_claude_array_adapters.py": "dcbd518ed8ccfaa9d1baebaf9345caff6f59556e",
    "tests/test_claude_array_state.py": "70aac06132d2858c2113a6f9d64921e1c62a985c",
    "tests/test_claude_array_state_wide.py": "c47c28b74d7c6022aac32129b79901b40644356c",
    "tests/test_claude_auto_program.py": "61c5f14d37fa13c24f769aec72667fd5846bff77",
    "tests/test_claude_vectorized_affine.py": "2f9df07cbe53dc9f929d397483305d7f31acb807"
}


def exclusion_reason(case, engine):
    if case["evaluation_role"] == "calibration":
        return None if engine in CALIBRATION_ENGINES else "calibration_recheck_only"
    if engine == "tce_vectorized" and case["width"] > 64:
        return "uint64_width_limit"
    if engine == "aer_statevector" and case["width"] > 12:
        return "dense_control_width_above_12"
    if case["case_id"] in DIRECT_EXCLUSIONS and engine in (
            "tce_direct", "tce_direct_unrolled", "dictionary"):
        return "predeclared_large_support_gate_by_gate_budget"
    return None


def eligible(case):
    return tuple(e for e in ENGINES + ("aer_statevector",) if exclusion_reason(case, e) is None)


def request_for(case, mode, rotation, preflight=False):
    return {"case_id": case["case_id"], "mode": mode,
            "circuit": {k: case[k] for k in ("width", "initial_basis", "operations", "global_phase")},
            "seed": case["seed"], "rotation": rotation, "engines": list(eligible(case)),
            "warmups": 1 if preflight else WARMUPS, "repeats": 2 if preflight else REPEATS}


def plan_for(cases, preflight=False):
    result = []
    for i, case in enumerate(cases):
        modes = ("prepared_public",) if case["evaluation_role"] == "calibration" else (
            MODES if i % 2 == 0 else MODES[::-1])
        for mode in modes:
            result.append(request_for(case, mode, i, preflight))
    return result


def exclusions(cases):
    return [{"case_id": c["case_id"], "engine": e, "reason": exclusion_reason(c, e)}
            for c in cases for e in ENGINES + ("aer_statevector",)
            if exclusion_reason(c, e) is not None]


def expected_rows(request):
    engines = request["engines"]
    result = []
    for i in range(request["warmups"] + request["repeats"]):
        shift = (request["rotation"] + i) % len(engines)
        for slot, engine in enumerate(engines[shift:] + engines[:shift]):
            result.append({"case_id": request["case_id"], "mode": request["mode"], "engine": engine,
                           "index": i, "order": slot, "measured": i >= request["warmups"]})
    return result
