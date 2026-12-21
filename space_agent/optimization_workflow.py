"""Ground-structure orchestration. Engineering comes from this run's LLM artifacts."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import version
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from .executor import execute_generated
from .models import normalize_model
from .optimization_generation import ArtifactError, GeneratedArtifacts
from .optimization_validation import (
    RESPONSE_CONTRACT, bind_constraint_metadata, check_assessment, check_gradients, check_model_invariants,
    check_response_assessment, check_sensitivity_finite_difference, compare_verification,
    design_from_vector, digest, evaluate_support_values, prepare_request, select_mma_constraints,
    sensitivity_fd_directions,
)
from .reporting import generate_fem_viewer, save_json
from .validation import validate_result


class BudgetExhausted(RuntimeError):
    budget_exhausted = True


class OptimizationBudget:
    """One cumulative numerical clock; LLM waits are accounted separately."""
    def __init__(self, config):
        self.config = config
        self.seconds, self.evaluations, self.iterations, self.completed_iterations = 0.0, 0, 0, 0
        self.timings = {}
        self._depth, self._started = 0, 0.0

    def remaining(self, final=False):
        active = time.monotonic() - self._started if self._depth else 0
        return self.config.optimization_seconds - self.seconds - active - (0 if final else self.config.optimization_final_reserve)

    def timeout(self, label, final=False):
        needed = max(1.0, self.timings.get(label, 0) * 1.2)
        left = self.remaining(final)
        if left < needed:
            raise BudgetExhausted(f"budget_exhausted，{label}剩余{left:.3f}秒，预计至少{needed:.3f}秒")
        return min(self.config.execution_timeout, left)

    @contextmanager
    def measure(self, label):
        outer = self._depth == 0
        started = time.monotonic()
        if outer:
            self._started = started
        self._depth += 1
        try:
            yield
        finally:
            elapsed = time.monotonic() - started
            self._depth -= 1
            if outer:
                # Nested FD work must not replace the timings used to forecast MMA rounds.
                self.timings[label] = elapsed
                self.seconds += elapsed

    def request(self, final=False):
        limit = self.config.optimization_evaluations - (0 if final else 1)
        if self.evaluations >= limit:
            raise BudgetExhausted("budget_exhausted，评价请求预算不足，搜索保留一次最终复算")
        self.timeout("evaluation", final)
        self.evaluations += 1

    def forecast_iteration(self):
        """Forecast one outer candidate, its adjoint gradient and verification."""
        required_evaluations = 1
        evaluation_seconds = sum(self.timings.get(label, 0.) for label in (
            "build_model", "fem", "evaluate_response", "fe_verification", "response_audit"))
        components = {
            "evaluations": evaluation_seconds,
            "sensitivity": self.timings.get("sensitivities", 0.) + self.timings.get("sensitivity_controls", 0.),
            "verification": self.timings.get("verify_optimization", 0.),
            "mma": self.timings.get("mma", 0.),
            "convergence_check": self.timings.get("kkt_check", 0.),
        }
        return {"required_evaluations": required_evaluations,
                "estimated_seconds": max(2., sum(components.values())) * 1.2,
                "available_seconds": self.remaining(), "safety_factor": 1.2, "components": components}

    def snapshot(self):
        active = time.monotonic() - self._started if self._depth else 0.
        return {"numerical_seconds": self.seconds + active, "evaluation_requests": self.evaluations,
                "iterations_requested": self.iterations, "iterations_completed": self.completed_iterations,
                "limits": {"iterations": self.config.optimization_iterations,
                           "evaluations": self.config.optimization_evaluations,
                           "seconds": self.config.optimization_seconds,
                           "final_reserve_seconds": self.config.optimization_final_reserve}}


def mma_step(arguments: dict, folder: Path, budget: OptimizationBudget) -> dict:
    """Bound the installed library call in a child process; no generated algorithm."""
    from mmapy import mmasub
    import inspect
    json_arguments = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in arguments.items()}
    with budget.measure("mma"):
        outcome = execute_generated("", json_arguments, folder, timeout=budget.timeout("mma"), entry="mma_step")
    save_json(folder / "library.json", {"package": "mmapy", "version": version("mmapy"),
              "entry": "mmapy.mmasub", "source_path": inspect.getfile(mmasub),
              "source_sha256": digest(Path(inspect.getfile(mmasub)).read_bytes()),
              "success": outcome["success"], "error": outcome["error"]})
    if not outcome["success"]:
        if budget.remaining() <= 1:
            raise BudgetExhausted("budget_exhausted，MMA执行达到共享搜索时间预算")
        raise RuntimeError(outcome["error"])
    result = {k: np.asarray(v, dtype=float) for k, v in outcome["result"].items()}
    return result


def check_mma_state(state: dict, expansion: np.ndarray):
    for name, value in state.items():
        if not np.isfinite(value).all():
            positions = np.argwhere(~np.isfinite(value)).tolist()
            raise ValueError(f"MMA状态{name}包含NaN/Inf，位置{positions}")
    if any(np.shape(state[name]) != expansion.shape for name in ("x", "low", "upp")):
        raise ValueError("MMA设计及渐近线维度不符")
    if (np.any(state["low"] >= expansion) or np.any(state["upp"] <= expansion)
            or np.any(state["x"] < 0) or np.any(state["x"] > 1)):
        raise ValueError("MMA渐近线或候选物理区间非法")


def kkt_residual(x, assessment, df, dg, state, reference):
    """Use the library residual with actual current functions and sensitivities."""
    from mmapy import kktcheck
    m, n = dg.shape
    _, norm, maximum = kktcheck(m, n, x[:, None], state["y"], state["z"],
        state["lam"], state["xsi"], state["eta"], state["mu"], state["zet"],
        state["s"], np.zeros((n, 1)), np.ones((n, 1)), df[:, None] / reference,
        np.asarray(assessment["constraints"])[:, None], dg, 1., np.zeros((m, 1)),
        np.full((m, 1), 1000.), np.ones((m, 1)))
    if not np.isfinite([norm, maximum]).all():
        raise ValueError("原问题KKT残差非有限")
    return {"norm": float(norm), "max": float(maximum),
            "slack_max": float(max(np.max(state["y"]), state["z"].item()))}


def run_optimization(analysis: dict, llm, config, progress=print) -> dict:
    """Optimize one verified current analysis, preserving every attempt and final fact."""
    root = Path(analysis["run_dir"]) / "optimizations" / ("optimization_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    root.mkdir(parents=True, exist_ok=False)
    baseline = copy.deepcopy(analysis["model"])
    request, errors = prepare_request(analysis["optimization_request"], baseline)
    if errors or not analysis.get("verification", {}).get("passed") or not analysis.get("execution", {}).get("success"):
        raise ValueError(f"优化输入或原有限元校核未通过 {errors}")
    fe_source = analysis["code"]
    source_path = root / "baseline_solver.py"
    source_path.write_text(fe_source, encoding="utf-8")
    binding = {"model_sha256": digest(baseline), "request_sha256": digest(request), "fe_sha256": digest(fe_source),
               "response_contract_sha256": digest(RESPONSE_CONTRACT),
               "baseline_result_sha256": digest(analysis["execution"]["result"]),
               "baseline_result_path": analysis["execution"].get("result_path")}
    save_json(root / "baseline_model.json", baseline)
    save_json(root / "request.json", request)
    save_json(root / "binding.json", binding)
    (root / "input.txt").write_text(analysis.get("user_input", "离线测试输入，详见测试记录"), encoding="utf-8")
    budget = OptimizationBudget(config)
    artifacts = GeneratedArtifacts(llm, root / "artifacts", binding, config.max_retries, budget)
    baseline_result = copy.deepcopy(analysis["execution"]["result"])
    save_json(root / "baseline_result.json", baseline_result)
    context = {"baseline_model": baseline, "request": request, "fe_source": fe_source,
               "fe_response_schema": {
                   "result_fields": sorted(baseline_result),
                   "element_fields": sorted({key for element in baseline_result["elements"] for key in element}),
                   "node_ids": baseline_result["node_ids"], "dof_labels": baseline_result["dof_labels"],
               }}
    history, trace, evaluation_records = [], [], []
    result = {"run_dir": str(root), "status": "incomplete", "search_state": "not_started",
              "sensitivity_fd_verification": None,
              "search_stop_reason": "未启动", "final_fe_status": "not_executed",
              "engineering_status": "not_executed", "engineering_called": False,
              "constraints_status": "undetermined", "weight_status": "undetermined",
              "binding": binding, "algorithm": {"package": "mmapy", "version": version("mmapy"),
              "entry": "mmapy.mmasub", "license": "GPL-3.0-or-later"}, "history": history}
    result["convergence_tolerances"] = {"design_change": config.design_tolerance,
                                      "objective_change": config.optimization_tolerance,
                                      "stable_iterations": 3}
    current_phase = "preparation"
    baseline_assessment = None
    serial = 0

    def persist():
        result["budget"] = budget.snapshot()
        result["llm_wait_seconds"] = artifacts.llm_seconds
        result["errors"] = artifacts.errors
        result["evaluation_statistics"] = {
            "finite_element_checks_passed": sum(r.get("fe_passed", False) for r in evaluation_records),
            "valid_assessments": sum(r["valid"] for r in evaluation_records),
            "independent_checks_completed": sum(r.get("engineering_completed", False) for r in evaluation_records),
            "different_designs": len({digest(r["design"]) for r in evaluation_records}),
        }
        save_json(root / "summary.json", result)
        save_json(root / "mma_trace.json", trace)
        save_json(root / "history.json", history)
        save_json(root / "evaluations" / "index.json", [{"id": r["id"], "purpose": r["purpose"],
                  "valid": r["valid"], "path": str(Path(r["folder"]) / "candidate.json")} for r in evaluation_records])

    def payload(design, model=None, response=None, assessment=None):
        value = {"baseline_model": baseline, "request": request, "design": design,
                 "baseline_assessment": baseline_assessment}
        if model is not None:
            value.update(model=model, result=response, baseline_result=baseline_result)
        if assessment is not None:
            value["claimed_assessment"] = assessment
        return value

    def tool(kind, entry, data, folder, final=False, files=None):
        product = artifacts.products[kind]
        if digest(Path(product["path"]).read_text(encoding="utf-8")) != product["sha256"]:
            raise ArtifactError(kind, entry, f"{kind}源码摘要不一致")
        timeout = budget.timeout(entry, final)
        if entry == "verify_optimization" and data.get("phase") == "final_verification":
            result["engineering_called"] = True
        references = {key: {"path": str(root / filename)} for key, filename in (
            ("baseline_model", "baseline_model.json"), ("baseline_result", "baseline_result.json"),
            ("request", "request.json"))}
        if baseline_assessment is not None:
            references["baseline_assessment"] = {"path": str(root / "baseline_metrics.json"), "key": "assessment"}
        if entry == "sensitivities" and data["request"] is not request:
            del references["request"]
        references.update(files or {})
        with budget.measure(entry):
            outcome = execute_generated(product["code"], data, folder, timeout=timeout,
                                        entry=entry, source_path=Path(product["path"]), payload_files=references)
        save_json(folder / "execution.json", {k: v for k, v in outcome.items() if k != "result"})
        if not outcome["success"]:
            if budget.remaining(final) <= 1:
                raise BudgetExhausted(f"budget_exhausted，{entry}达到共享时间预算")
            raise ArtifactError(kind, entry, f"{entry}执行异常 {outcome['error']}")
        value = outcome["result"]
        if entry == "sensitivities" and data["request"] is not request:
            response_ids = [spec["id"] for spec in data["request"]["constraint_specs"] if spec["name"] != "mass"]
            solver_calls = (outcome.get("linear_solver") or {}).get("call_count", 0)
            diagnostics = value.get("diagnostics")
            if (solver_calls < len(response_ids) or not isinstance(diagnostics, dict)
                    or diagnostics.get("adjoint_constraint_ids") != response_ids):
                raise ArtifactError(kind, entry, "多控制点要求每条响应约束各自求解伴随方程，"
                                    f"按约束顺序记录 diagnostics.adjoint_constraint_ids；期望 {response_ids}，"
                                    f"宿主实际记录 {solver_calls} 次求解")
        if entry in {"evaluate_response", "verify_optimization"}:
            value, corrections = bind_constraint_metadata(value, request)
            if corrections:
                save_json(folder / "constraint_metadata_binding.json", {
                    "source": "request.constraint_specs", "corrections": corrections,
                    "raw_result_path": outcome.get("result_path", str(folder / "result.json")),
                })
        return value

    def build_checked_model(design, folder, final=False):
        built = tool("tools", "build_model", payload(design), folder / "build", final)
        model, model_errors = normalize_model(built.get("model"))
        if model_errors:
            raise ArtifactError("tools", "build_model", f"模型变换失败 {model_errors}")
        try:
            check_model_invariants(model, baseline, design)
        except ValueError as exc:
            raise ArtifactError("tools", "build_model", str(exc)) from exc
        if digest(source_path.read_text(encoding="utf-8")) != binding["fe_sha256"]:
            raise ArtifactError("fem", "source_check", "原有限元源码摘要不一致")
        return model

    def execute_fem(model, folder, final=False):
        timeout = budget.timeout("fem", final)
        with budget.measure("fem"):
            return execute_generated(fe_source, model, folder / "fem", timeout=timeout, source_path=source_path)

    def evaluate(x, purpose, reuse=None, baseline_metrics=None):
        nonlocal serial
        final = purpose == "final"
        budget.request(final)
        serial += 1
        folder = root / "evaluations" / f"candidate_{serial:05d}"
        folder.mkdir(parents=True)
        design = design_from_vector(x, baseline, request)
        record = {"id": serial, "purpose": purpose, "design": design, "folder": str(folder),
                  "tools_sha256": artifacts.products["tools"].get("sha256"), "binding": binding,
                  "fe_status": "not_executed", "valid": False}
        evaluation_records.append(record)
        try:
            model = build_checked_model(design, folder, final)
            save_json(folder / "model.json", model)
            if reuse is not None:
                # Reuse is valid only for an unchanged physical baseline model.
                for member, original in zip(model["members"], baseline["members"]):
                    if model["sections"][member["section"]] != baseline["sections"][original["section"]]:
                        raise ValueError("全1比例实际截面与基准不同，不能复用原FE结果")
                response = reuse
                record["fe_status"] = "baseline_reused"
                save_json(folder / "fem" / "result.json", response)
            else:
                execution = execute_fem(model, folder, final)
                save_json(folder / "fem" / "execution.json", {k: v for k, v in execution.items() if k != "result"})
                if not execution["success"]:
                    if final:
                        result["final_fe_status"] = "failed"
                    raise RuntimeError(f"候选有限元执行失败 {execution['error']}")
                response = execution["result"]
                record["fe_status"] = "executed"
            with budget.measure("fe_verification"):
                verification = validate_result(model, response)
            save_json(folder / "fem" / "verification.json", verification)
            if not verification["passed"]:
                record["fe_status"] = "failed"
                if final:
                    result["final_fe_status"] = "failed"
                raise ValueError(f"候选有限元校核失败 {verification['errors']}")
            record["fe_passed"] = True
            if final:
                result.update(final_fe_status="passed", final_candidate_path=str(folder))
            files = {"model": {"path": str(folder / "model.json")},
                     "result": {"path": str(folder / "fem" / "result.json")}}
            value = tool("tools", "evaluate_response", payload(design, model, response), folder / "metrics", final, files)
            save_json(folder / "assessment.json", value)
            try:
                with budget.measure("response_audit"):
                    fixed_baseline_metrics = baseline_metrics
                    if fixed_baseline_metrics is None:
                        fixed_baseline_metrics = baseline_assessment["metrics"] if baseline_assessment is not None else value.get("metrics", {})
                    assessment = check_assessment(value, request, baseline_metrics=fixed_baseline_metrics)
                    check_response_assessment(assessment, baseline, model, response, request, design)
            except ValueError as exc:
                raise ArtifactError("tools", "evaluate_response", str(exc)) from exc
            record.update(valid=True, metrics=assessment["metrics"], constraints=assessment["constraints"],
                          constraint_details=assessment["constraint_details"], fe_passed=True)
            candidate = {"record": record, "model": model, "response": response,
                         "assessment": assessment, "x": np.array(x, copy=True), "files": files}
            if purpose == "outer_iteration":
                independent_checked(candidate, folder / "independent")
            return candidate
        except Exception as exc:
            record.update(error=str(exc), error_type=type(exc).__name__)
            raise
        finally:
            record["budget"] = budget.snapshot()
            save_json(folder / "candidate.json", record)

    def select_rows(candidate, previous_controls=()):
        with budget.measure("sensitivity_controls"):
            return select_mma_constraints(baseline, candidate["model"], candidate["response"], request,
                                          candidate["record"]["design"], previous_controls)

    def sensitivity(candidate, label, rows):
        specs, controls = rows
        sensitivity_request = request if specs == request["constraint_specs"] else dict(request, constraint_specs=specs)
        save_json(root / "sensitivities" / label / "constraint_controls.json", {
            "source": "host_verified_fe_response", "constraint_controls": controls,
        })
        data = dict(payload(candidate["record"]["design"], candidate["model"],
                            candidate["response"], candidate["assessment"]),
                    request=sensitivity_request, constraint_controls=controls)
        value = tool("sensitivity", "sensitivities", data, root / "sensitivities" / label,
                     files=dict(candidate["files"], claimed_assessment={"path": str(Path(candidate["record"]["folder"]) / "assessment.json")}))
        validation = {"method": "adjoint", "variable_count": len(request["variable_ids"]),
                      "constraint_count": len(specs)}
        try:
            gradients = check_gradients(value, sensitivity_request)
        except Exception as exc:
            save_json(root / "sensitivities" / label / "validation.json",
                      dict(validation, passed=False, error=str(exc)))
            if sensitivity_request is not request:
                raise ArtifactError("sensitivity", "sensitivities", str(exc)) from exc
            raise
        save_json(root / "sensitivities" / label / "validation.json", dict(validation, passed=True,
                  checks=["variable_ids", "constraint_ids", "gradient_dimensions", "finite_gradients"]))
        return gradients

    try:
        progress("[优化准备] 建立问题、生成指标工具、伴随推导和独立核验器")
        x = np.ones(len(request["variable_ids"]))
        current_phase = "optimization_plan"

        def check_plan(value):
            if (value.get("method") != "mmapy.mmasub" or value.get("gradient_method") != "adjoint"
                    or value.get("variable_ids") != request["variable_ids"]
                    or value.get("constraint_ids") != [s["id"] for s in request["constraint_specs"]]):
                raise ArtifactError("plan", "optimization_plan", "优化规划的方法、变量或约束身份不符")

        plan = artifacts.json("optimization_plan", {"baseline_model": baseline, "request": request,
                              "binding": binding, "budget": budget.snapshot()}, check=check_plan)
        save_json(root / "optimization_plan.json", plan)
        context["optimization_plan"] = plan
        current_phase = "preparation"

        def test_tools(product):
            candidate = evaluate(x, "baseline_self_check", baseline_result)
            probe = evaluate(x * .8, "tools_self_check", baseline_metrics=candidate["assessment"]["metrics"])
            return candidate, probe

        base, tools_probe = artifacts.ensure("tools", context, test_tools)
        baseline_assessment = base["assessment"]
        result["baseline_metrics"] = baseline_assessment["metrics"]
        save_json(root / "baseline_metrics.json", {"assessment": baseline_assessment,
                  "source_sha256": artifacts.products["tools"]["sha256"], "independently_verified": False})
        context["evaluation_source"] = artifacts.products["tools"]["code"]
        baseline_rows = select_rows(base)
        sensitivity_context = dict(context, constraint_controls=baseline_rows[1])
        if baseline_rows[0] != request["constraint_specs"]:
            sensitivity_context["sensitivity_constraint_specs"] = baseline_rows[0]
        derivation = artifacts.json("optimization_derive", dict(sensitivity_context, baseline_metrics=baseline_assessment["metrics"]))
        save_json(root / "derivation.json", derivation)
        sensitivity_context["derivation"] = derivation
        reference = baseline_assessment["metrics"]["compliance_nm"]
        if reference <= 0:
            raise ValueError("初始柔度为零，本次最小柔度目标退化，需要明确有效荷载与优化目标")

        def probe_values(point, rows, folder):
            # Only the paired support values survive. No evaluation request or candidate record.
            design = design_from_vector(point, baseline, request)
            with TemporaryDirectory(dir=folder) as temporary:
                work = Path(temporary)
                model = build_checked_model(design, work)
                execution = execute_fem(model, work)
                if not execution["success"]:
                    if budget.remaining() <= 1:
                        raise BudgetExhausted("budget_exhausted，差分试算达到共享时间预算")
                    raise ArtifactError("fem", "sensitivity_fd_check", f"差分有限元试算失败 {execution['error']}")
                compliance, values = evaluate_support_values(baseline, model, execution["result"], request, design, *rows)
            return [compliance, *values.tolist()]

        def save_fd_report(path, report):
            report["elapsed_seconds"] = budget.timings["sensitivity_fd_check"]
            save_json(path, report)
            result["sensitivity_fd_verification"] = {
                "passed": report["passed"], "step_h": report["step_h"], "probe_x": report["probe_point"][0],
                "max_rel_error": report["max_rel_error"], "report_path": str(path),
            }

        def test_sensitivity(product):
            version = product["version"]
            initial = sensitivity(base, f"baseline_v{version:03d}", baseline_rows)
            label = f"fd_probe_v{version:03d}"
            folder = root / "sensitivities" / label
            path = folder / "fd_check.json"
            point, h = tools_probe["x"], 1e-6
            checks = {"step_h": h, "probe_point": point.tolist(), "variable_ids": request["variable_ids"],
                      "reference": float(np.dot(baseline_result["F"], baseline_result["u"])),
                      "source_sha256": product["sha256"], "probes": []}
            try:
                with budget.measure("sensitivity_fd_check"):
                    budget.timeout("sensitivity_fd_check")
                    rows = select_rows(tools_probe)
                    df, dg = sensitivity(tools_probe, label, rows)
                    for name, direction in sensitivity_fd_directions(df, dg, *rows, request["variable_ids"]):
                        checks["probes"].append({
                            "label": name, "direction": direction.tolist(),
                            "plus": probe_values(point + h * direction, rows, folder),
                            "minus": probe_values(point - h * direction, rows, folder),
                        })
                    report = check_sensitivity_finite_difference(df, dg, rows[0], checks)
                    if budget.remaining() <= 0:
                        raise BudgetExhausted("budget_exhausted，灵敏度差分核验达到共享时间预算")
            except Exception as exc:
                save_fd_report(path, dict(checks, passed=False, rows=[], max_rel_error=None, max_abs_error=None,
                                          failures=[{"error": str(exc)}]))
                raise
            save_fd_report(path, report)
            if not report["passed"]:
                details = [
                    f"{row['response']} {row['direction']} 解析值 AD={row['ad']:.9g}，差分值 FD={row['fd']:.9g}，"
                    f"绝对误差={row['abs_error']:.6g}，允许误差={row['tolerance']:.6g}"
                    for row in report["failures"][:5]
                ]
                raise ArtifactError("sensitivity", "sensitivity_fd_check",
                                    f"固定控制点中心差分核验失败 (x={point[0]:g}, h={h:g})，" + "。".join(details))
            return initial

        current_phase = "sensitivity_self_check"
        initial_gradients = artifacts.ensure("sensitivity", sensitivity_context, test_sensitivity)
        current_phase = "verifier_self_check"
        baseline_payload = payload(base["record"]["design"], base["model"], base["response"], base["assessment"])

        def test_verifier(product, final=False):
            value = tool("verifier", "verify_optimization", dict(baseline_payload, phase="baseline_self_check"),
                         root / "verifier_self_check" / f"v{product['version']:03d}", final, base["files"])
            checked = compare_verification(value, base["assessment"], baseline_assessment, request, base["model"])
            base["record"].update(engineering_completed=True, verifier_sha256=product["sha256"])
            save_json(Path(base["record"]["folder"]) / "candidate.json", base["record"])
            return checked

        def independent_checked(candidate, folder, final=False):
            data = payload(candidate["record"]["design"], candidate["model"], candidate["response"], candidate["assessment"])
            data["phase"] = "final_verification" if final else "candidate_verification"

            def check(product):
                files = dict(candidate["files"], claimed_assessment={"path": str(Path(candidate["record"]["folder"]) / "assessment.json")})
                value = tool("verifier", "verify_optimization", data, folder / f"v{product['version']:03d}", final, files)
                checked = compare_verification(value, candidate["assessment"], baseline_assessment, request, candidate["model"])
                candidate["record"].update(engineering_completed=True, verifier_sha256=product["sha256"])
                save_json(Path(candidate["record"]["folder"]) / "candidate.json", candidate["record"])
                return checked

            try:
                return check(artifacts.products["verifier"])
            except BudgetExhausted:
                raise
            except Exception as exc:
                error = artifacts.error("verifier", data["phase"], exc)

                def repaired(product):
                    test_verifier(product, final)
                    return check(product)

                actual = candidate["model"]
                members = actual["members"][:3]
                repair_context = dict(context, actual_model_excerpt={"members": members,
                    "sections": {m["section"]: actual["sections"][m["section"]] for m in members}},
                    claimed_metrics=candidate["assessment"]["metrics"],
                    expected_constraint_specs=request["constraint_specs"])
                return artifacts.ensure("verifier", repair_context, repaired, initial_error=error)

        artifacts.ensure("verifier", context, test_verifier)
        independent_checked(tools_probe, Path(tools_probe["record"]["folder"]) / "independent")
        save_json(root / "baseline_metrics.json", {"assessment": baseline_assessment,
                  "source_sha256": artifacts.products["tools"]["sha256"], "independently_verified": True,
                  "verifier_sha256": artifacts.products["verifier"]["sha256"]})
        current_phase = "search"
        current = base
        old1, old2 = x.copy(), x.copy()
        low, upp = x[:, None] - .5, x[:, None] + .5
        previous_state, previous_c = None, None
        previous_ids, previous_controls = [], ()
        stable_steps = 0
        n = len(x)
        user_constraint_ids = [spec["id"] for spec in request["constraint_specs"]]
        while True:
            if history:
                rows = select_rows(current, previous_controls)
                label = f"iteration_{budget.completed_iterations:04d}"
                try:
                    df, dg = sensitivity(current, label, rows)
                except ArtifactError as exc:
                    if rows[0] == request["constraint_specs"] or exc.artifact != "sensitivity":
                        raise
                    error = artifacts.error("sensitivity", "search", exc)
                    repair_context = dict(sensitivity_context, sensitivity_constraint_specs=rows[0],
                                          constraint_controls=rows[1])
                    df, dg = artifacts.ensure("sensitivity", repair_context,
                        lambda product: sensitivity(current, f"{label}_v{product['version']:03d}", rows),
                        initial_error=error)
            else:
                rows, (df, dg) = baseline_rows, initial_gradients
            specs, controls = rows
            assessment = current["assessment"]
            user_values = dict(zip(user_constraint_ids, assessment["constraints"]))
            mma_ids = [spec["id"] for spec in specs]
            mma_values = [control["value"] if "parent_constraint_id" in spec else user_values[spec["id"]]
                          for spec, control in zip(specs, controls)]
            m = len(mma_ids)
            c = assessment["metrics"]["compliance_nm"]
            with budget.measure("kkt_check"):
                kkt = None
                if previous_state is not None and mma_ids == previous_ids:
                    kkt = kkt_residual(x, {"constraints": mma_values}, df, dg, previous_state, reference)
                    kkt["gradient_model"] = "host_selected_response_subgradients"
            dx = float(np.max(np.abs(x - old1))) if previous_state else None
            dc = abs(c - previous_c) / reference if previous_c is not None else None
            feasible = all(g <= 0 for g in assessment["constraints"])
            small = dx is not None and dx <= config.design_tolerance and dc <= config.optimization_tolerance
            stable_steps = stable_steps + 1 if small else 0
            forecast = budget.forecast_iteration()
            item = {"iteration": budget.completed_iterations, "candidate_id": current["record"]["id"],
                    "candidate_path": str(Path(current["record"]["folder"]) / "candidate.json"),
                    "metrics": assessment["metrics"], "constraints": assessment["constraints"],
                    "design_change": dx, "objective_change": dc, "kkt": kkt,
                    "next_iteration_budget": forecast}
            history.append(item)
            trace.append(dict(item, mma_constraint_ids=mma_ids, mma_constraints=mma_values,
                              approx_consistency="library_internal_coefficients_not_exposed",
                              subproblem_residual="not_exposed_by_mmapy_public_interface"))
            persist()
            if stable_steps >= 3 and feasible:
                result.update(search_state="converged", search_stop_reason="设计变量与归一化柔度变化连续达标，且满足全部用户约束")
                break
            if stable_steps >= 5:
                result.update(search_stop_reason="搜索停滞，未确认收敛")
                break
            if budget.iterations >= config.optimization_iterations:
                result.update(search_stop_reason="达到MMA外层迭代上限，未确认收敛")
                break
            needed = forecast["estimated_seconds"]
            required_evaluations = forecast["required_evaluations"]
            if budget.evaluations + required_evaluations >= config.optimization_evaluations:
                result.update(search_stop_reason="budget_exhausted，剩余评价请求不足以完成下一轮及最终复算")
                break
            if budget.remaining() < needed:
                result.update(search_stop_reason="budget_exhausted，剩余搜索时间不足以完成下一轮")
                break
            # Tighten only the approximate subproblem, leaving the measured constraints intact.
            fval = np.asarray([value if spec["name"] == "mass" else value + 5e-4
                               for spec, value in zip(specs, mma_values)])[:, None]
            arguments = dict(m=m, n=n, iter=budget.iterations + 1, xval=x[:, None],
                xmin=np.zeros((n, 1)), xmax=np.ones((n, 1)), xold1=old1[:, None], xold2=old2[:, None],
                f0val=c/reference, df0dx=df[:, None]/reference,
                fval=fval, dfdx=dg, low=low, upp=upp,
                a0=1., a=np.zeros((m, 1)), c=np.full((m, 1), 1000.), d=np.ones((m, 1)))
            budget.iterations += 1
            result["search_state"] = "started_unconfirmed"
            progress(f"[MMA {budget.iterations}] C={c:.6g}，最大g={max(assessment['constraints']):.6g}，剩余{budget.remaining():.1f}秒")
            trace[-1]["mma_fval"] = fval.ravel().tolist()
            state = mma_step(arguments, root / "mma" / f"iteration_{budget.iterations:04d}", budget)
            check_mma_state(state, x[:, None])
            old2, old1, previous_c = old1.copy(), x.copy(), c
            low, upp, x, previous_state = state["low"], state["upp"], state["x"].ravel(), state
            previous_ids, previous_controls = mma_ids, controls
            save_json(root / "mma" / f"iteration_{budget.iterations:04d}" / "checkpoint.json",
                      {"x": x.tolist(), "xold1": old1.tolist(), "xold2": old2.tolist(),
                       "mma_constraint_ids": mma_ids,
                       "state": {k: v.tolist() for k, v in state.items()}, "budget": budget.snapshot()})
            current = evaluate(x, "outer_iteration")
            budget.completed_iterations += 1
    except Exception as exc:
        if not isinstance(exc, BudgetExhausted):
            artifacts.error(getattr(exc, "artifact", None) or ("sensitivity" if current_phase == "sensitivity_self_check" else "tools" if current_phase == "preparation" else "verifier" if current_phase == "verifier_self_check" else "search"),
                            current_phase, exc)
        result["search_stop_reason"] = f"{current_phase} {type(exc).__name__} {exc}"
        if not any((root / "mma").glob("*/library.json")):
            result["search_state"] = "not_started"
    finally:
        persist()

    # The current candidate advances only after an outer iteration completes evaluation.
    if budget.completed_iterations == 0:
        result["termination_reason"] = result["search_stop_reason"]
    else:
        try:
            record = current["record"]
            result.update(final_iteration=budget.completed_iterations, selected_candidate=record["id"])
            save_json(root / "selection.json", {
                "candidate_id": record["id"], "iteration": budget.completed_iterations,
                "method": "last_completed_iteration", "reason": "采用最后一轮完成评价的MMA方案",
                "candidate_path": str(Path(record["folder"]) / "candidate.json"),
            })
            final = evaluate(current["x"], "final")
            result.update(final_fe_status="passed", final_metrics=final["assessment"]["metrics"],
                          final_candidate_path=final["record"]["folder"],
                          candidate_label="待工程核验候选")
            independent = independent_checked(final, root / "final_verification", final=True)
            save_json(root / "final_verification.json", independent)
            satisfied = all(g <= 0 for g in independent["constraints"])
            mass_met = independent["constraints"][0] <= 0
            result.update(engineering_status="completed", constraints_status="satisfied" if satisfied else "exceeded",
                          weight_status="achieved" if mass_met else "not_achieved",
                          status="qualified" if satisfied else "diagnostic",
                          candidate_label="合格优化候选" if satisfied else "未达标诊断候选",
                          termination_reason=result["search_stop_reason"], current_error=None)
        except Exception as exc:
            if not isinstance(exc, BudgetExhausted):
                artifacts.error("verifier" if result["engineering_called"] else "finalization", "finalization", exc)
            result["current_error"] = str(exc)
            result["termination_reason"] = result["search_stop_reason"] + "；最终阶段 " + str(exc)
            if result["engineering_called"]:
                result["engineering_status"] = "incomplete"
            elif result["final_fe_status"] not in {"passed", "failed"}:
                result["final_fe_status"] = "incomplete"
    from .optimization_reporting import generate_structure_comparison, write_optimization_report

    def generate_viewer(payload: dict) -> str:
        progress("[优化报告] 生成交互三维对比页面")
        return artifacts.call("optimization_viewer", payload, root / "artifacts" / "viewer")

    def generate_final_viewer(payload: dict) -> str:
        progress("[优化报告] 生成末轮有限元三维页面")
        return artifacts.call("fem_viewer", payload, root / "artifacts" / "final_fem_viewer")

    result["structure_comparison"] = generate_structure_comparison(result, root, generate_viewer)
    result["final_fem_viewer"] = {"status": "skipped"}
    if result["final_fe_status"] == "passed" and result.get("final_candidate_path"):
        folder = Path(result["final_candidate_path"])
        viewer_dir = root / "final_fem"
        try:
            state = {
                "run_dir": str(viewer_dir),
                "model": json.loads((folder / "model.json").read_text(encoding="utf-8")),
                "execution": {"result": json.loads((folder / "fem" / "result.json").read_text(encoding="utf-8"))},
                "verification": json.loads((folder / "fem" / "verification.json").read_text(encoding="utf-8")),
            }
            viewer_dir.mkdir(exist_ok=True)
            viewer = generate_fem_viewer(state, generate_final_viewer)
            if viewer["status"] == "completed":
                viewer["html"] = (viewer_dir / viewer["html"]).relative_to(root).as_posix()
            result["final_fem_viewer"] = viewer
        except (OSError, ValueError) as exc:
            result["final_fem_viewer"] = {"status": "failed", "error": str(exc)}
    persist()
    result["report_path"] = write_optimization_report(result, root)
    persist()
    return result
