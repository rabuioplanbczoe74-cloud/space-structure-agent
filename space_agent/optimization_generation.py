"""Current-run generated artifacts, shared repair budget and immutable evidence."""
from __future__ import annotations

from pathlib import Path
import json
import time

from .executor import SOLVER_INTERFACES, check_code, clean_code
from .llm import parse_json
from .optimization_validation import INTERFACE_VERSION, MASS_CONSTRAINT_CONTRACT, RESPONSE_CONTRACT, digest
from .reporting import save_json


ENTRIES = {"tools": ("build_model", "evaluate_response"),
           "sensitivity": ("sensitivities",), "verifier": ("verify_optimization",)}


class ArtifactError(RuntimeError):
    def __init__(self, artifact: str, phase: str, message: str):
        super().__init__(message)
        self.artifact, self.phase = artifact, phase


class GeneratedArtifacts:
    def __init__(self, llm, directory: Path, binding: dict, max_repairs: int, budget=None):
        self.llm, self.directory, self.binding = llm, directory, binding
        self.max_repairs, self.repairs, self.llm_seconds = max_repairs, 0, 0.0
        self.products, self.errors = {}, []
        self._calls = 0
        self.budget = budget

    def call(self, stage: str, payload: dict, directory: Path) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        self._calls += 1
        path = directory / f"{stage}_{self._calls:03d}_response.txt"
        self.last_response_path = str(path)
        started = time.monotonic()
        try:
            response = self.llm.complete(stage, payload)
            path.write_text(response, encoding="utf-8")
            return response
        except Exception as exc:
            text = getattr(exc, "response_text", None)
            if text:
                path.write_text(text, encoding="utf-8")
            save_json(path.with_suffix(".error.json"), {"stage": stage, "error": str(exc),
                      "raw_response_path": str(path) if path.exists() else None})
            raise
        finally:
            self.llm_seconds += time.monotonic() - started

    def error(self, kind: str, phase: str, exc) -> dict:
        product = self.products.get(kind, {})
        record = {"stage": phase, "target": kind, "category": type(exc).__name__,
                  "error": str(exc), "repair_count": self.repairs,
                  "source_version": product.get("version"), "source_sha256": product.get("sha256"),
                  "source_path": product.get("path"),
                  "raw_response_paths": product.get("raw_response_paths", [getattr(self, "last_response_path", "")]),
                  "budget": self.budget.snapshot() if self.budget else None}
        self.errors.append(record)
        save_json(self.directory / "errors.json", self.errors)
        return record

    def generate(self, kind: str, context: dict, error: dict | None = None) -> dict:
        old = self.products.get(kind)
        if error is not None:
            if self.repairs >= self.max_repairs:
                raise RuntimeError(f"共享源码修复预算耗尽，直接错误 {error['error']}")
            self.repairs += 1
        version = 1 if old is None else old["version"] + 1
        folder = self.directory / kind / f"version_{version:03d}"
        folder.mkdir(parents=True, exist_ok=False)
        record = {"kind": kind, "version": version, "binding": dict(self.binding),
                  "interface_version": INTERFACE_VERSION, "origin": "current_run_llm",
                  "passed": False, "path": str(folder / f"generated_{kind}.py"),
                  "dependencies": {k: v["sha256"] for k, v in self.products.items()
                                   if k == "tools" and kind != "tools" and v.get("passed")}}
        self.products[kind] = record
        excluded_context = set() if kind == "sensitivity" else {"fe_source", "evaluation_source"}
        if kind in {"tools", "verifier"}:
            excluded_context.update({"optimization_plan", "derivation", "constraint_controls"})
        stage_context = {k: v for k, v in context.items() if k not in excluded_context}
        solver_interfaces = ({"solve_adjoint_system": SOLVER_INTERFACES["solve_adjoint_system"]}
                             if kind == "sensitivity" else {})
        payload = dict(stage_context, repair=error, entry_points=list(ENTRIES[kind]),
                       binding=record["binding"], previous_code=old.get("code", "") if old else "",
                       solver_interfaces=solver_interfaces,
                       mass_constraint_contract=MASS_CONSTRAINT_CONTRACT,
                       response_contract=RESPONSE_CONTRACT)
        try:
            response = self.call("optimization_" + kind, payload, folder)
            code = clean_code(response)
            record.update(code=code, sha256=digest(code))
            Path(record["path"]).write_text(code, encoding="utf-8")
            checks = {entry: check_code(code, entry, "payload") for entry in ENTRIES[kind]}
            record["inspection"] = checks
            if any(not c["passed"] for c in checks.values()):
                raise ValueError("执行前检查失败 " + str(checks))
            if old and error and old.get("sha256") == record["sha256"]:
                raise ValueError("修复未生效，新旧源码摘要相同，禁止重复执行已知失败入口")
            record["passed"] = True
            return record
        finally:
            record["raw_response_paths"] = [str(p) for p in folder.glob("*_response.txt")]
            save_json(folder / "artifact.json", {k: v for k, v in record.items() if k != "code"})

    def ensure(self, kind: str, context: dict, test, initial_error: dict | None = None):
        error = initial_error
        while True:
            try:
                product = self.generate(kind, context, error)
                return test(product)
            except Exception as exc:
                if getattr(exc, "budget_exhausted", False):
                    raise
                if isinstance(exc, ArtifactError) and exc.artifact != kind:
                    raise
                phase = exc.phase if isinstance(exc, ArtifactError) else "generation_or_self_check"
                error = self.error(kind, phase, exc)
                if self.repairs >= self.max_repairs:
                    raise

    def json(self, stage: str, payload: dict, check=None) -> dict:
        payload = dict(payload, response_contract=RESPONSE_CONTRACT)
        while True:
            try:
                response = self.call(stage, payload, self.directory.parent)
                value = parse_json(response)
                json.loads(response)  # Require one complete object, without surrounding prose.
                if check is not None:
                    check(value)
                return value
            except Exception as exc:
                error = self.error(stage, "structured_output", exc)
                if self.repairs >= self.max_repairs:
                    raise
                self.repairs += 1
                payload = dict(payload, repair=error)
