"""Private subprocess entry point. Contains no structural-analysis algorithms."""

from __future__ import annotations

import builtins
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import traceback
from typing import Any

import numpy as np


MAX_RESULT_BYTES = 16 * 1024 * 1024


def _host_linear_solver():
    """Load our sibling in -I mode without exposing project imports to code."""
    spec = importlib.util.spec_from_file_location(
        "space_agent_host_linear_solver", Path(__file__).with_name("linear_solver.py"))
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the local SuperLU interface")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bind_linear_result(model, result, records, metadata):
    """Audit the interface against returned FE data; do not assemble or solve.

    Boundary handling remains generated code. This independently checks which
    original rows/columns its callback actually used, like existing DOF checks.
    Generic executor utility tests have no structural contract to bind.
    """
    kind = model.get("structure_type")
    if kind not in ("space_truss", "space_frame"):
        metadata.update(binding_status="not_applicable", verified_against_result=False)
        return
    labels = ["ux", "uy", "uz"] + (["rx", "ry", "rz"] if kind == "space_frame" else [])
    ids = [node["id"] for node in model["nodes"]]
    if result.get("node_ids") != ids or result.get("dof_labels") != labels:
        raise ValueError("Local solver binding failed: result node_ids/dof_labels differ from model")
    width, size = len(labels), len(ids) * len(labels)
    offsets = {mid: i * width for i, mid in enumerate(ids)}
    constrained = {offsets[s["node_id"]] + labels.index(d)
                   for s in model["supports"] for d in s["constraints"]}
    free = np.array([i for i in range(size) if i not in constrained], dtype=int)
    if not free.size:
        if records:
            raise ValueError("Fully constrained model must not call the linear solver")
        metadata.update(status="not_required", binding_status="verified",
                        verified_against_result=True, free_dof_count=0)
        return
    if len(records) != 1 or records[0].get("status") != "solved":
        raise ValueError("Free DOFs require exactly one successful solve_linear_system(K_ff, F_f) call")
    arrays = {}
    for key, shape in (("K", (size, size)), ("F", (size,)), ("u", (size,))):
        values = np.asarray(result.get(key))
        if values.shape != shape or values.dtype.kind not in "iuf":
            raise ValueError(f"Local solver binding failed: result.{key} shape/type")
        arrays[key] = values.astype(float)
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"Local solver binding failed: result.{key} is nonfinite")
    record = records[0]
    for label, actual, expected in (
        ("K_ff", record["matrix"], arrays["K"][np.ix_(free, free)]),
        ("F_f", record["rhs"], arrays["F"][free]),
        ("u_f", record["solution"], arrays["u"][free]),
    ):
        if not np.array_equal(actual, expected):
            raise ValueError(f"Local SuperLU {label} does not match the original returned free subsystem/displacements")
    metadata.update(status="used", binding_status="verified",
                    verified_against_result=True, free_dof_count=int(free.size))


def _numerical_import(name: str, globals: Any = None, locals: Any = None,
                      fromlist: Any = (), level: int = 0) -> Any:
    if level or name not in {"numpy", "numpy.linalg", "math"}:
        raise ImportError("Only numpy, numpy.linalg and math are allowed.")
    if any(item.startswith("_") or item == "*" for item in (fromlist or ())):
        raise ImportError("Private and wildcard imports are not allowed.")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _numerical_builtins() -> dict[str, Any]:
    names = (
        "abs", "all", "any", "bool", "bytes", "dict", "enumerate", "filter", "float",
        "format", "frozenset", "int", "isinstance", "issubclass", "iter", "len", "list",
        "map", "max", "min", "next", "pow", "print", "range", "repr", "reversed",
        "round", "set", "slice", "sorted", "str", "sum", "tuple", "type", "zip",
        "Exception", "ArithmeticError", "AssertionError", "FloatingPointError",
        "IndexError", "KeyError", "NotImplementedError", "OverflowError", "RuntimeError",
        "StopIteration", "TypeError", "ValueError", "ZeroDivisionError",
    )
    allowed = {name: getattr(builtins, name) for name in names}
    allowed["__import__"] = _numerical_import
    return allowed


def _jsonable(value: Any, depth: int = 0, path: str = "result") -> Any:
    if depth > 100:
        raise ValueError("Result nesting exceeds the limit (or contains a cycle).")
    # Most FE payload entries are ordinary JSON floats from dense matrices.
    # Keep their validation in Python's scalar fast path instead of dispatching
    # through NumPy for each value during every input-mutation audit.
    value_type = type(value)
    if value_type is float:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite numerical value at {path}: {value!r}")
        return value
    if value is None or value_type in (str, bool, int):
        return value
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist(), depth + 1, path)
    if isinstance(value, np.generic):
        return _jsonable(value.item(), depth + 1, path)
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError(f"Non-finite numerical value at {path}: {value!r}")
        return value
    if isinstance(value, dict):
        converted: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, np.generic):
                key = key.item()
            if not isinstance(key, (str, int)):
                raise TypeError("Result dictionary keys must be strings or integers.")
            label = str(key)
            if label in converted:
                raise ValueError("Result dictionary keys collide after JSON conversion.")
            converted[label] = _jsonable(item, depth + 1, f"{path}.{label}")
        return converted
    if isinstance(value, (list, tuple)):
        return [_jsonable(item, depth + 1, f"{path}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"Unsupported result value: {type(value).__name__}")


def execute_analysis(code, model, host, metadata, save_metadata=lambda: None):
    """Run compiled FE code with the same solver and mutation checks in every worker."""
    records = []
    original_model = _jsonable(model)

    def solve_linear_system(K_ff, F_f):
        if records:
            metadata["interface_error"] = "Only one local linear solve is allowed; no retry or fallback"
            raise RuntimeError(metadata["interface_error"])
        record = {"status": "started"}
        records.append(record)
        public = {"status": "started"}
        metadata["calls"].append(public)
        metadata["call_count"] = len(records)
        save_metadata()
        try:
            solution = host.solve_linear_system(K_ff, F_f)
            matrix = K_ff.toarray() if host.sparse.issparse(K_ff) else np.asarray(K_ff)
            record.update(status="solved", matrix=np.array(matrix, dtype=float, copy=True),
                          rhs=np.array(F_f, dtype=float, copy=True), solution=solution.copy())
            public.update(status="solved", shape=list(record["matrix"].shape),
                          nnz=int(np.count_nonzero(record["matrix"])))
            save_metadata()
            return solution
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            public.update(status="failed", error=str(exc))
            save_metadata()
            raise

    namespace = {"__builtins__": _numerical_builtins(), "__name__": "generated_solver",
                 "solve_linear_system": solve_linear_system}
    exec(code, namespace)
    analyze = namespace.get("analyze")
    if not callable(analyze):
        raise TypeError("Generated code must define analyze(model).")
    result = analyze(model)
    if not isinstance(result, dict):
        raise TypeError("analyze(model) must return a dictionary.")
    if any(record.get("status") == "failed" for record in records):
        raise RuntimeError("Generated code swallowed a local SuperLU failure; analysis is invalid")
    if metadata.get("interface_error"):
        raise RuntimeError(metadata["interface_error"])
    if _jsonable(model) != original_model:
        raise ValueError("Generated code changed model; linear solver binding uses the original input only")
    converted = _jsonable(result)
    _bind_linear_result(original_model, converted, records, metadata)
    if metadata["binding_status"] == "not_applicable":
        metadata["status"] = "used" if records else "not_executed"
    return converted




def _run_optimization_tool(code_path: Path, payload_path: Path, result_path: Path, entry: str) -> int:
    """Execute one generated tool; adjoint solves are bound to the supplied primal K."""
    if entry == "mma_step":
        from mmapy import mmasub
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        arguments = {k: (np.asarray(v, dtype=float) if isinstance(v, list) else v)
                     for k, v in payload.items()}
        values = mmasub(**arguments)
        result_path.write_text(json.dumps(_jsonable(dict(zip(
            ("x", "y", "z", "lam", "xsi", "eta", "mu", "zet", "s", "low", "upp"), values))),
            allow_nan=False), encoding="utf-8")
        return 0
    if entry not in {"build_model", "evaluate_response", "sensitivities", "verify_optimization"}:
        raise ValueError(f"Unknown optimization tool entry {entry}")
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    references = payload.pop("__host_payload_files__", {})
    allowed_fields = {"baseline_model", "baseline_result", "request", "model", "result", "baseline_assessment", "claimed_assessment"}
    for field, reference in references.items():
        if field not in allowed_fields or field in payload:
            raise ValueError("Invalid host payload reference")
        data = Path(reference["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != reference["sha256"]:
            raise ValueError(f"Payload reference {field} changed after submission")
        value = json.loads(data.decode("utf-8"))
        payload[field] = value[reference["key"]] if reference.get("key") else value
    original = json.loads(json.dumps(payload, allow_nan=False))
    host = None
    metadata = {"name": "SuperLU", "interface": "scipy.sparse.linalg.splu",
                "status": "not_required", "calls": [], "call_count": 0,
                "role": "adjoint", "entry": entry,
                "scipy_version": None, "numpy_version": np.__version__,
                "superlu_version": None, "version_status": "not_loaded",
                "backend_binary_sha256": None, "location": "local_process", "fallback": False}
    metadata_path = result_path.with_name("linear_solver.json")

    def solve_adjoint_system(matrix, rhs):
        nonlocal host
        if entry != "sensitivities":
            raise ValueError("Only sensitivities may request an adjoint solve")
        record = {"status": "started"}
        metadata["calls"].append(record)
        metadata["call_count"] += 1
        try:
            model, result = original["model"], original["result"]
            labels, ids = result["dof_labels"], result["node_ids"]
            offsets = {mid: i * len(labels) for i, mid in enumerate(ids)}
            fixed = {offsets[s["node_id"]] + labels.index(d)
                     for s in model["supports"] for d in s["constraints"]}
            free = [i for i in range(len(ids) * len(labels)) if i not in fixed]
            expected = np.asarray(result["K"], dtype=float)[np.ix_(free, free)].T
            if not free or not np.array_equal(np.asarray(matrix), expected):
                raise ValueError("Adjoint matrix must equal the actual primal K_ff transpose")
            if host is None:
                host = _host_linear_solver()
                metadata.update(host.solver_metadata())
            solution = host.solve_linear_system(matrix, rhs)
            residual = np.linalg.norm(expected @ solution - rhs)
            scale = max(np.linalg.norm(rhs), np.finfo(float).tiny)
            if residual / scale > 1e-7:
                raise ValueError("Adjoint residual check failed")
            record.update(status="solved", relative_residual=float(residual / scale))
            return solution
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            raise

    try:
        namespace = {"__builtins__": _numerical_builtins(), "__name__": "generated_tool",
                     "solve_adjoint_system": solve_adjoint_system}
        exec(compile(code_path.read_text(encoding="utf-8"), str(code_path), "exec"), namespace)
        value = namespace[entry](payload)
        if _jsonable(payload) != original:
            raise ValueError(f"{entry} mutated its input payload")
        if any(call["status"] != "solved" for call in metadata["calls"]):
            raise ValueError("Generated tool swallowed a SuperLU error")
        if not isinstance(value, dict):
            raise TypeError(f"{entry} must return a dictionary")
        encoded = json.dumps(_jsonable(value), ensure_ascii=False, allow_nan=False)
        if len(encoded.encode("utf-8")) > MAX_RESULT_BYTES:
            raise ValueError("Generated tool result exceeds the size limit")
        result_path.write_text(encoded, encoding="utf-8")
        metadata["status"] = "used" if metadata["calls"] else "not_required"
        return 0
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def main() -> int:
    if len(sys.argv) == 5:
        return _run_optimization_tool(*map(Path, sys.argv[1:4]), sys.argv[4])
    if len(sys.argv) != 4:
        raise ValueError("runner.py expects code_path model_path result_path")
    code_path, model_path, result_path = map(Path, sys.argv[1:])
    metadata_path = result_path.with_name("linear_solver.json")
    metadata = {"name": "SuperLU", "interface": "scipy.sparse.linalg.splu",
                "status": "started", "scipy_version": None, "calls": [], "call_count": 0,
                "verified_against_result": False}

    def save_metadata():
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, allow_nan=False,
                                            indent=2), encoding="utf-8")

    try:
        host = _host_linear_solver()
        metadata.update(host.solver_metadata())
        save_metadata()
        model = json.loads(model_path.read_text(encoding="utf-8"))
        code = compile(code_path.read_text(encoding="utf-8"), str(code_path), "exec")
        converted = execute_analysis(code, model, host, metadata, save_metadata)
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        count = 0
        with result_path.open("wb") as handle:
            for part in encoder.iterencode(converted):
                encoded = part.encode("utf-8")
                count += len(encoded)
                if count > MAX_RESULT_BYTES:
                    raise ValueError("Generated result exceeds the size limit.")
                handle.write(encoded)
        return 0
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_metadata()


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
