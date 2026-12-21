"""Inspect and run model-generated numerical code in a separate process.

AST checks and process separation reduce accidental damage. They are not a
security sandbox and must not be used to run untrusted public submissions.
There is deliberately no finite-element implementation in this module.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


MAX_SOURCE_BYTES = 256 * 1024
MAX_LOG_BYTES = 2 * 1024 * 1024
MAX_RESULT_BYTES = 16 * 1024 * 1024
RETURN_LOG_CHARS = 32_000

SOLVER_INTERFACES = {
    "solve_linear_system": {
        "location": "global", "call": "solve_linear_system(K_ff, F_f)",
        "available_in": ["analyze"], "payload_field": False,
    },
    "solve_adjoint_system": {
        "location": "global", "call": "solve_adjoint_system(K_ff.T, rhs)",
        "available_in": ["sensitivities"], "payload_field": False,
    },
}

_FORBIDDEN_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "globals", "locals",
    "getattr", "setattr", "delattr", "vars", "dir", "input", "help",
    "breakpoint", "exit", "quit", "memoryview",
}
_FORBIDDEN_ATTRIBUTES = {
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt",
    "genfromtxt", "recfromtxt", "recfromcsv", "fromfile", "tofile",
    "fromregex", "memmap", "open_memmap", "DataSource", "ctypes",
    "ctypeslib", "f2py", "distutils", "testing", "lib", "core",
    "get_include", "get_printoptions", "set_printoptions", "setbufsize",
    "show_config", "show_runtime", "test", "source", "info",
    # Linear solution is exclusively the injected local SuperLU callback.
    "solve", "inv", "pinv", "lstsq", "tensorinv", "tensorsolve", "matrix_power",
}


def clean_code(text: str) -> str:
    """Remove a Markdown code fence without silently accepting surrounding prose."""
    if not isinstance(text, str):
        raise TypeError("Generated code must be a string.")
    text = text.lstrip("\ufeff").strip()
    fenced = re.fullmatch(r"```(?:python|py)?[ \t]*\r?\n([\s\S]*?)\r?\n?```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    if "```" in text:
        raise ValueError("Only pure Python or exactly one Python fence enclosing the entire reply is accepted.")
    return text + "\n" if text else ""


def _input_mapping(node: ast.AST, aliases: set[str]) -> bool:
    """Recognize input dictionaries, nested fields and simple input aliases."""
    while isinstance(node, (ast.Subscript, ast.Attribute, ast.Call)):
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Attribute) or node.func.attr not in {"get", "copy"}:
                return False
            node = node.func.value
        else:
            node = node.value
    return isinstance(node, ast.Name) and node.id in aliases


def check_code(source: str, entry: str = "analyze", parameter: str = "model") -> dict[str, Any]:
    """Check a small numerical Python surface, without executing the source."""
    errors: list[str] = []
    if not isinstance(source, str):
        return {"passed": False, "errors": ["Generated code must be a string."]}
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        return {"passed": False, "errors": ["Generated code exceeds the size limit."]}
    try:
        tree = ast.parse(source, filename="generated_solver.py")
    except (SyntaxError, ValueError, RecursionError) as exc:
        return {"passed": False, "errors": [f"Invalid Python syntax: {exc}"]}

    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry]
    if len(functions) != 1:
        errors.append(f"Define exactly one top-level function {entry}({parameter}).")
    else:
        function = functions[0]
        positional = function.args.posonlyargs + function.args.args
        if (len(positional) != 1 or positional[0].arg != parameter
                or function.args.vararg or function.args.kwarg or function.args.kwonlyargs
                or function.args.defaults):
            errors.append(f"The entry point must have the signature {entry}({parameter}).")
        if function.decorator_list:
            errors.append("Decorators on analyze are not allowed.")

    nodes = list(ast.walk(tree))
    input_aliases = {parameter}
    assignments = [node for node in nodes if isinstance(node, ast.Assign)]
    while True:
        previous_count = len(input_aliases)
        for assignment in assignments:
            if _input_mapping(assignment.value, input_aliases):
                input_aliases.update(target.id for target in assignment.targets if isinstance(target, ast.Name))
        if len(input_aliases) == previous_count:
            break

    for node in nodes:
        line = getattr(node, "lineno", 0)
        if entry != "analyze" and isinstance(node, ast.Name) and node.id == "solve_linear_system":
            errors.append(f"Line {line}: tools reuse FE responses; only sensitivities may solve adjoints.")
        lookup_key = None
        if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                and _input_mapping(node.value, input_aliases)):
            lookup_key = node.slice
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in {"get", "pop", "setdefault"} and node.args
              and _input_mapping(node.func.value, input_aliases)):
            lookup_key = node.args[0]
        if (isinstance(lookup_key, ast.Constant) and isinstance(lookup_key.value, str)
                and lookup_key.value in SOLVER_INTERFACES):
            name = lookup_key.value
            call = {"analyze": SOLVER_INTERFACES["solve_linear_system"]["call"],
                    "sensitivities": SOLVER_INTERFACES["solve_adjoint_system"]["call"]}.get(entry)
            guidance = f"call {call} directly." if call else f"{entry} must reuse supplied FE results."
            errors.append(
                f"Line {line}: {name} is a host-injected global callable. "
                f"{guidance} "
                "payload/model contain JSON data."
            )
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            errors.append(f"Line {line}: decorators are not allowed.")
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in vars(builtins)):
            from .runner import _numerical_builtins
            if node.func.id not in _numerical_builtins():
                errors.append(f"Line {line}: builtin {node.func.id!r} is unavailable in the executor.")
        if ((isinstance(node, ast.Name) and node.id in SOLVER_INTERFACES
             and isinstance(node.ctx, (ast.Store, ast.Del)))
                or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and node.name in SOLVER_INTERFACES)
                or (isinstance(node, ast.arg) and node.arg in SOLVER_INTERFACES)
                or (isinstance(node, ast.ExceptHandler) and node.name in SOLVER_INTERFACES)
                or (isinstance(node, ast.alias) and (node.asname or node.name) in SOLVER_INTERFACES)):
            errors.append(f"Line {line}: host-injected solver interfaces must not be shadowed or rebound.")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in {"numpy", "numpy.linalg", "math"}:
                    errors.append(f"Line {line}: import {alias.name!r} is not allowed; use numpy/math.")
                if alias.asname and alias.asname.startswith("_"):
                    errors.append(f"Line {line}: private import aliases are not allowed.")
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in {"numpy", "numpy.linalg", "math"}:
                errors.append(f"Line {line}: only numpy, numpy.linalg and math imports are allowed.")
            for alias in node.names:
                if (alias.name == "*" or alias.name.startswith("_")
                        or alias.name in _FORBIDDEN_ATTRIBUTES
                        or (alias.asname and alias.asname.startswith("_"))):
                    errors.append(f"Line {line}: imported symbol {alias.name!r} is not allowed.")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or "__" in node.id:
                errors.append(f"Line {line}: name {node.id!r} is not allowed.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRIBUTES:
                errors.append(f"Line {line}: attribute {node.attr!r} is not allowed.")
                if node.attr == "solve" and entry in {"analyze", "sensitivities"}:
                    name = "solve_linear_system" if entry == "analyze" else "solve_adjoint_system"
                    errors.append(f"Line {line}: call the host-injected global {SOLVER_INTERFACES[name]['call']} directly.")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)):
            errors.append(f"Line {line}: {type(node).__name__} is not allowed in numerical solver code.")
    return {"passed": not errors, "errors": list(dict.fromkeys(errors))}


def _child_environment() -> dict[str, str]:
    """Keep runtime essentials; never inherit the parent's credentials/config."""
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP"}
    environment = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    environment.update({
        "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
    })
    return environment


def _read_log(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            data = handle.read(RETURN_LOG_CHARS * 4)
        output = data.decode("utf-8", errors="replace")
        if len(output) > RETURN_LOG_CHARS or path.stat().st_size > len(data):
            return output[:RETURN_LOG_CHARS] + "\n[output truncated]"
        return output
    except OSError:
        return ""


def execute_generated(
    source: str, model: dict[str, Any], attempt_dir: Path, timeout: float = 30,
    *, entry: str = "analyze", source_path: Path | None = None,
    payload_files: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Save an attempt and run its generated analyze(model), with bounded I/O."""
    started = time.monotonic()
    outcome: dict[str, Any] = {
        "success": False, "result": None, "error": None, "stdout": "", "stderr": "",
        "code_path": "", "result_path": None, "elapsed": 0.0,
        "linear_solver": {"name": "SuperLU", "interface": "scipy.sparse.linalg.splu",
                          "status": "not_executed", "calls": [], "scipy_version": None},
    }
    process: subprocess.Popen[bytes] | None = None
    stdout_path: Path | None = None
    stderr_path: Path | None = None
    solver_path: Path | None = None
    try:
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number of seconds.")
        folder = Path(attempt_dir).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        code_path = Path(source_path).resolve() if source_path else folder / "generated_solver.py"
        model_path = folder / "model.json"
        result_path = folder / "result.json"
        solver_path = folder / "linear_solver.json"
        stdout_path, stderr_path = folder / "stdout.log", folder / "stderr.log"
        outcome["code_path"] = str(code_path)
        # A previous result can never be accepted as this attempt's output.
        result_path.unlink(missing_ok=True)
        solver_path.unlink(missing_ok=True)
        stdout_path.write_bytes(b"")
        stderr_path.write_bytes(b"")
        source = clean_code(source)
        if source_path:
            if code_path.read_text(encoding="utf-8") != source:
                raise ValueError("Frozen source digest/content changed before execution")
        elif entry != "mma_step":
            code_path.write_text(source, encoding="utf-8")
        saved_input = dict(model)
        if payload_files:
            if entry in {"analyze", "mma_step"}:
                raise ValueError("Payload references apply only to generated optimization tools")
            references = {}
            for field, reference in payload_files.items():
                if field not in saved_input:
                    continue
                path = Path(reference["path"]).resolve()
                actual = json.loads(path.read_text(encoding="utf-8"))
                actual = actual[reference["key"]] if reference.get("key") else actual
                expected = json.loads(json.dumps(saved_input[field], allow_nan=False))
                if actual != expected:
                    raise ValueError(f"Payload reference {field} differs from the checked in-memory input")
                references[field] = dict(reference, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                del saved_input[field]
            saved_input["__host_payload_files__"] = references
        model_path.write_text(json.dumps(saved_input, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        inspection = ({"passed": True, "errors": []} if entry == "mma_step"
                      else check_code(source, entry, "model" if entry == "analyze" else "payload"))
        if not inspection["passed"]:
            outcome["error"] = "Generated code rejected: " + "; ".join(inspection["errors"])
            return outcome

        runner = Path(__file__).with_name("runner.py").resolve()
        outcome["linear_solver"]["status"] = "not_recorded"
        command = [sys.executable, "-I", "-B", "-X", "utf8", str(runner),
                   str(code_path), str(model_path), str(result_path)]
        if entry != "analyze":
            command.append(entry)
        with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
            process = subprocess.Popen(
                command, cwd=str(folder), env=_child_environment(),
                stdin=subprocess.DEVNULL, stdout=stdout_file, stderr=stderr_file,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            deadline = time.monotonic() + float(timeout)
            while True:
                returncode = process.poll()
                if any(path.stat().st_size > MAX_LOG_BYTES for path in (stdout_path, stderr_path)):
                    outcome["error"] = "Generated code exceeded the output size limit."
                    break
                if result_path.exists() and result_path.stat().st_size > MAX_RESULT_BYTES:
                    outcome["error"] = "Generated result exceeded the size limit."
                    break
                if returncode is not None:
                    break
                if time.monotonic() >= deadline:
                    outcome["error"] = f"Generated code timed out after {timeout:g} seconds."
                    break
                time.sleep(0.025)
            if process.poll() is None:
                process.kill()
            process.wait()

        outcome["stdout"] = _read_log(stdout_path)
        outcome["stderr"] = _read_log(stderr_path)
        if outcome["error"]:
            return outcome
        if process.returncode != 0:
            outcome["error"] = f"Generated code failed (exit {process.returncode}). " + outcome["stderr"][-8000:]
            return outcome
        if not result_path.is_file():
            outcome["error"] = "Generated code produced no result.json."
            return outcome
        if result_path.stat().st_size > MAX_RESULT_BYTES:
            outcome["error"] = "Generated result exceeded the size limit."
            return outcome

        def reject_constant(value: str) -> None:
            raise ValueError(f"Non-finite JSON number: {value}")

        result = json.loads(result_path.read_text(encoding="utf-8"), parse_constant=reject_constant)
        if not isinstance(result, dict):
            raise TypeError("analyze(model) must return a dictionary.")
        outcome.update(success=True, result=result, result_path=str(result_path))
        return outcome
    except Exception as exc:
        outcome["error"] = f"Execution error: {type(exc).__name__}: {exc}"
        return outcome
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if stdout_path is not None and not outcome["stdout"]:
            outcome["stdout"] = _read_log(stdout_path)
        if stderr_path is not None and not outcome["stderr"]:
            outcome["stderr"] = _read_log(stderr_path)
        if solver_path is not None and solver_path.is_file():
            try:
                if solver_path.stat().st_size > 64 * 1024:
                    raise ValueError("Linear solver metadata exceeds the size limit")
                metadata = json.loads(solver_path.read_text(encoding="utf-8"))
                if not isinstance(metadata, dict):
                    raise ValueError("Linear solver metadata must be an object")
                if not outcome["success"]:
                    metadata.update(status="failed", execution_error=outcome["error"])
                outcome["linear_solver"] = metadata
                outcome["linear_solver_path"] = str(solver_path)
            except Exception as exc:
                outcome.update(success=False, result=None, result_path=None,
                               error=f"Invalid local solver record: {exc}")
        outcome["elapsed"] = time.monotonic() - started
