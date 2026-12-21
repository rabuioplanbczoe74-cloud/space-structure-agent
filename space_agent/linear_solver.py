"""Local linear algebra only; no elements, assembly or boundary processing.

The generated analyze(model) receives solve_linear_system as a host callback.
SciPy's splu always selects its bundled SuperLU implementation, not a service
or an optional UMFPACK backend. There is deliberately no fallback.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg


def solver_metadata() -> dict:
    """Identify the installed distribution; never guess a native library version."""
    # SciPy does not normally expose the native SuperLU version. Retain the
    # binary digest as build evidence instead of inferring it from a release.
    backend = sys.modules.get("scipy.sparse.linalg._dsolve._superlu")
    filename = getattr(backend, "__file__", None)
    return {
        "name": "SuperLU", "interface": "scipy.sparse.linalg.splu",
        "scipy_version": scipy.__version__, "numpy_version": np.__version__,
        "superlu_version": None, "version_status": "not_exposed_by_scipy",
        "backend_binary_sha256": hashlib.sha256(Path(filename).read_bytes()).hexdigest()
        if filename and Path(filename).is_file() else None,
        "location": "local_process", "fallback": False,
    }


def solve_linear_system(K_ff, F_f) -> np.ndarray:
    """Return a finite float64 vector from one local SuperLU factorization.

    Accept a real dense or SciPy sparse square matrix and a real 1D RHS.
    Singular matrices, nonfinite data/answers and missing dependencies fail;
    no pseudoinverse, regularization, alternate solver or zero-RHS shortcut.
    """
    try:
        if sparse.issparse(K_ff):
            if K_ff.dtype.kind not in "iuf":
                raise ValueError("K_ff must contain real numeric values")
            matrix = sparse.csc_matrix(K_ff, dtype=np.float64, copy=True)
        else:
            values = np.asarray(K_ff)
            if values.ndim != 2 or values.dtype.kind not in "iuf":
                raise ValueError("K_ff must be a real numeric 2D matrix")
            matrix = sparse.csc_matrix(values, dtype=np.float64, copy=True)
        rhs = np.asarray(F_f)
        if rhs.ndim != 1 or rhs.dtype.kind not in "iuf":
            raise ValueError("F_f must be a real numeric 1D vector")
        rhs = np.array(rhs, dtype=np.float64, copy=True)
        n, m = matrix.shape
        if n == 0 or n != m or rhs.shape != (n,):
            raise ValueError("K_ff must be nonempty and square; F_f length must match")
        matrix.sum_duplicates()
        matrix.sort_indices()
        if not np.isfinite(matrix.data).all() or not np.isfinite(rhs).all():
            raise ValueError("K_ff and F_f must be finite; NaN/Infinity is invalid")
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid local linear-system input: {exc}") from exc
    try:
        factor = sparse_linalg.splu(matrix)
        solution = np.asarray(factor.solve(rhs), dtype=np.float64)
    except Exception as exc:
        raise RuntimeError(f"Local SuperLU factorization/solve failed (possibly singular): {exc}") from exc
    if solution.shape != (n,) or not np.isfinite(solution).all():
        raise RuntimeError("Local SuperLU returned an invalid shape or nonfinite displacement")
    return solution
