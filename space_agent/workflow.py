"""LangGraph orchestration with model-generated elements and local SuperLU solving."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Config
from .executor import clean_code, execute_generated
from .llm import parse_json
from .models import (
    ORIENTATION_SOURCE_ERROR, STRUCTURE_TYPE_SOURCE_ERROR, apply_parse_repair,
    audit_explicit_modeling_inputs, inspect_parse_result, normalize_model, normalize_parse_literals,
)
from .reporting import generate_fem_viewer, save_json, write_report
from .validation import validate_result


class AnalysisState(TypedDict, total=False):
    user_input: str
    run_dir: str
    clarification_turns: list[dict]
    previous_payload: dict
    parsed_payload: dict
    model: dict
    questions: list[str]
    completeness_diagnostic: dict
    notes: list[str]
    clarification_needed: bool
    fatal_error: str | None
    attempt: int
    attempt_dir: str
    attempt_error: str | None
    plan: dict
    derivation: dict
    code: str
    execution: dict
    verification: dict
    feedback: dict
    history: list[dict]
    report_path: str
    fem_viewer: dict
    status: str
    optimization_request: dict | None
    optimization_result: dict
    parse_consistency: dict


_SOURCE_QUESTIONS = {
    STRUCTURE_TYPE_SOURCE_ERROR: "请明确结构类型是空间桁架还是空间刚架？",
    ORIENTATION_SOURCE_ERROR: "请给出各刚架构件用于确定局部 y 轴的全局参考向量 orientation。",
}


def _completeness_update_allowed(path, errors):
    """Match a repair path to a field named by the local validation errors."""
    if (not isinstance(path, list) or len(path) < 2 or path[0] not in ("model", "optimization_request")
            or type(path[1]) is not str or any(type(key) not in (str, int) for key in path)):
        return False
    if path == ["model", "unsupported_features"]:
        return False
    if path[0] == "model" and any(error in _SOURCE_QUESTIONS for error in errors):
        # Lock the member list and whole-member replacements as well as the vector itself.
        if path[1] == "structure_type" or (path[1] == "members" and (len(path) <= 3 or path[3] == "orientation")):
            return False
    if (path[0] == "optimization_request" and len(path) == 2
            and path[1] in ("reduction_percent", "reduction_kg", "max_mass_kg")
            and "请提供减重百分比、至少减重多少千克或最终质量上限" in errors):
        return True
    keys = path[1:] if path[0] == "model" else path
    label = "".join(f"[{key}]" if type(key) is int else "." + key for key in keys).removeprefix(".")
    return any(re.match(re.escape(label) + r"(?=[\s=:：。；]|$)", error) for error in errors)


def _questions_for_remaining_errors(questions, reviewed_errors, remaining_errors):
    if not isinstance(questions, list):
        raise ValueError("完整性复核的 questions 必须为列表")
    result = []
    covered = set()
    for question in questions:
        if not isinstance(question, dict):
            continue
        numbers, text = question.get("error_numbers"), question.get("text")
        if not isinstance(numbers, list) or not isinstance(text, str) or not text.strip():
            continue
        matched = {reviewed_errors[number - 1] for number in numbers
                   if type(number) is int and 1 <= number <= len(reviewed_errors)
                   and reviewed_errors[number - 1] in remaining_errors}
        if matched:
            result.append(text.strip())
            covered.update(matched)
    result.extend(_SOURCE_QUESTIONS[error] for error in remaining_errors
                  if error in _SOURCE_QUESTIONS and error not in covered)
    return list(dict.fromkeys(result))


def initial_state(user_input: str, run_dir: Path) -> AnalysisState:
    directory = Path(run_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return {
        "user_input": user_input, "run_dir": str(directory),
        "attempt": 0, "history": [], "feedback": {}, "questions": [], "notes": [],
        "completeness_diagnostic": {"raw_errors": [], "can_build_final_json": False},
        "clarification_needed": False, "fatal_error": None, "status": "starting",
    }


def create_workflow(llm: Any, config: Config, progress: Callable[[str], None] = print):
    """Build eight processing stages, plus a feedback stage after failed checks."""

    def call_json(stage: str, payload: dict, directory: Path) -> dict:
        try:
            response = llm.complete(stage, payload)
        except Exception as exc:
            truncated = getattr(exc, "response_text", None)
            if truncated:
                (directory / f"{stage}_response.txt").write_text(truncated, encoding="utf-8")
            raise
        (directory / f"{stage}_response.txt").write_text(response, encoding="utf-8")
        return parse_json(response)

    def parse(state: AnalysisState) -> dict:
        progress("[1/8] 解析空间结构描述并检查完整性")
        directory = Path(state["run_dir"])
        parse_audit = []
        literal_history = []
        turns = state.get("clarification_turns", [])
        source_text = "\n\n".join([state["user_input"], *(turn["answer"] for turn in turns)])
        inputs = {"user_input": state["user_input"]}
        if turns:
            inputs["clarification_turns"] = turns

        def check_literals(value, attempt, folder):
            original_check = inspect_parse_result(value, source_text)
            revised, corrections = normalize_parse_literals(value, source_text)
            checked = inspect_parse_result(revised, source_text)
            event = {"attempt": attempt, "corrections": corrections}
            literal_history.append(event)
            save_json(folder / "literal_normalization.json", event)
            save_json(directory / "parse_literal_normalization.json", literal_history)
            if corrections:
                progress(f"[原文数字] 已按完整字面值规范化 {len(corrections)} 项；原始回复已保留")
            audit = {"attempt": attempt, **checked,
                     "llm_validation_passed": original_check["passed"],
                     "literal_normalizations": corrections}
            return revised, checked, audit

        def check_completeness(value):
            model, errors = normalize_model(value.get("model", {}))
            errors.extend(audit_explicit_modeling_inputs(model, source_text))
            request = value.get("optimization_request")
            if isinstance(request, dict):
                from .optimization_validation import prepare_request
                request, optimization_errors = prepare_request(request, model)
                errors.extend(optimization_errors)
            elif request is not None:
                errors.append("optimization_request 必须为优化条件对象或 null")
            width = 6 if model.get("structure_type") == "space_frame" else 3
            if len(model.get("nodes", [])) * width > config.max_dofs:
                errors.append(f"当前模型超过 {config.max_dofs} 个自由度，请缩小模型，或调整 MAX_MODEL_DOFS 后重试。")
            return model, request, list(dict.fromkeys(error.strip() for error in errors if error.strip()))

        try:
            parse_folder = directory / "parsing" / ("parse_" + str(time.time_ns()))
            parse_folder.mkdir(parents=True, exist_ok=False)
            parse_inputs = dict(inputs, previous_payload=state["previous_payload"]) if turns else inputs
            payload = call_json("parse", parse_inputs, directory)
            (parse_folder / "parse_response.txt").write_text((directory / "parse_response.txt").read_text(encoding="utf-8"), encoding="utf-8")
            save_json(directory / "parse_draft.json", payload)
            save_json(parse_folder / "parse_draft.json", payload)
            payload, diagnostic, audit = check_literals(payload, 0, parse_folder)
            parse_audit.append(audit)
            repair_error = None
            for repair in range(1, config.max_retries + 1):
                if diagnostic["passed"]:
                    break
                folder = parse_folder / f"repair_{repair:02d}"
                folder.mkdir(parents=True, exist_ok=False)
                progress(f"[解析修复 {repair}/{config.max_retries}] 核对需求分类及原文数字，保持其他字段锁定")
                try:
                    correction = call_json("parse_repair", dict(inputs, current_payload=payload,
                        diagnostic=diagnostic, previous_repair_error=repair_error), folder)
                    save_json(folder / "correction.json", correction)
                    payload = apply_parse_repair(payload, correction, diagnostic)
                    payload, diagnostic, audit = check_literals(payload, repair, folder)
                    repair_error = None
                except Exception as exc:
                    repair_error = f"{type(exc).__name__}: {exc}"
                    save_json(folder / "repair_error.json", {"error": repair_error})
                    audit = {"attempt": repair, **diagnostic, "literal_normalizations": []}
                parse_audit.append({**audit, "repair_error": repair_error})
                save_json(folder / "payload.json", payload)
                save_json(folder / "inspection.json", parse_audit[-1])
            save_json(directory / "parse_consistency.json", parse_audit)
            save_json(directory / "parsed_payload.json", payload)
            save_json(parse_folder / "parse_consistency.json", parse_audit)
            save_json(parse_folder / "parsed_payload.json", payload)
            save_json(parse_folder / "parse_literal_normalization.json", literal_history)
            if not diagnostic["passed"]:
                raise ValueError("解析一致性修复未完成，禁止进入有限元或优化。"
                                 + json.dumps({"issues": diagnostic["issues"], "repair_error": repair_error}, ensure_ascii=False))
            model, optimization_request, errors = check_completeness(payload)
            questions = []
            review_error = None
            for review in range(1, config.max_retries + 2):
                if not errors:
                    break
                folder = parse_folder / f"completeness_{review:02d}"
                folder.mkdir()
                progress("[输入复核] 由大模型对照原文修正解析结果或提出澄清问题")
                try:
                    reply = call_json("parse_repair", dict(inputs, current_payload=payload,
                        diagnostic={"raw_errors": errors}, previous_repair_error=review_error), folder)
                    update = {key: value for key, value in reply.items() if key != "questions"}
                    if set(update) - {"updates", "numeric_evidence"}:
                        raise ValueError("完整性复核只接受 updates、questions 和 numeric_evidence")
                    updates = update.get("updates", [])
                    if not isinstance(updates, list):
                        raise ValueError("完整性复核的 updates 必须为路径更新列表")
                    revised = payload
                    if updates or "numeric_evidence" in update:
                        paths = [entry.get("path") for entry in updates if isinstance(entry, dict)]
                        if len(paths) != len(updates) or any(not _completeness_update_allowed(path, errors) for path in paths):
                            raise ValueError("完整性复核仅可修改当前诊断指出的字段")
                        revised = apply_parse_repair(payload, update, {"allowed_update_paths": paths})
                        revised, revised_check, audit = check_literals(revised, parse_audit[-1]["attempt"] + review, folder)
                        save_json(folder / "inspection.json", audit)
                        if not revised_check["passed"]:
                            raise ValueError("完整性修正未通过原文一致性检查："
                                             + json.dumps(revised_check["issues"], ensure_ascii=False))
                    revised_model, revised_request, remaining = check_completeness(revised)
                    questions = _questions_for_remaining_errors(reply.get("questions", []), errors, remaining)
                    payload, model, optimization_request, errors = revised, revised_model, revised_request, remaining
                    review_error = None if questions or not errors else "仍有校验问题，缺少与剩余诊断相符的澄清问题"
                    save_json(folder / "payload.json", payload)
                    save_json(directory / "parsed_payload.json", payload)
                    save_json(parse_folder / "parsed_payload.json", payload)
                except Exception as exc:
                    review_error = f"{type(exc).__name__}: {exc}"
                    save_json(folder / "review_error.json", {"error": review_error, "raw_errors": errors})
                if questions:
                    break
            if errors and not questions:
                # An invalid review must never suppress a required user declaration.
                questions = _questions_for_remaining_errors([], errors, errors)
            diagnostic = {"raw_errors": errors, "can_build_final_json": not errors}
            notes = payload.get("notes", [])
            if not isinstance(notes, list):
                notes = [str(notes)]
            save_json(directory / "model.json", model)
            save_json(directory / "clarification.json", {"questions": questions, "notes": notes, "completeness_diagnostic": diagnostic})
            if errors and not questions:
                message = "输入复核未能生成可用的澄清问题或修正结果：" + (review_error or "输入不完整")
                return {"user_input": source_text, "model": model, "fatal_error": message, "status": "failed",
                        "parse_consistency": {"passed": True, "attempts": parse_audit},
                        "completeness_diagnostic": diagnostic, "verification": {"passed": False,
                        "errors": [message, *errors], "checks": {"parse": False}, "metrics": {}}}
            return {
                "user_input": source_text, "parsed_payload": payload, "model": model,
                "questions": questions, "notes": [str(x) for x in notes],
                "optimization_request": optimization_request,
                "parse_consistency": {"passed": True, "attempts": parse_audit},
                "completeness_diagnostic": diagnostic,
                "clarification_needed": bool(questions), "status": "clarification" if questions else "ready",
            }
        except Exception as exc:
            message = f"解析失败：{type(exc).__name__}: {exc}"
            return {"fatal_error": message, "status": "failed", "parse_consistency": {"passed": False, "attempts": parse_audit}, "completeness_diagnostic": {"raw_errors": [message], "can_build_final_json": False}, "verification": {"passed": False, "errors": [message], "checks": {"parse": False}, "metrics": {}}}

    def clarify(state: AnalysisState) -> dict:
        progress("还需要补充以下信息")
        for index, question in enumerate(state["questions"], 1):
            progress(f"  {index}. {question}")
        save_json(Path(state["run_dir"]) / "summary.json", {
            "status": "clarification", "attempts": 0,
            "questions": state["questions"], "history": [],
            "completeness_diagnostic": state["completeness_diagnostic"],
        })
        return {"status": "clarification"}

    def plan(state: AnalysisState) -> dict:
        attempt = state.get("attempt", 0) + 1
        base = Path(state["run_dir"]) / f"attempt_{attempt:02d}"
        directory = base
        suffix = 1
        while True:
            try:
                directory.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                suffix += 1
                directory = base.with_name(f"{base.name}_{suffix:02d}")
        progress(f"[2/8] 求解规划（第 {attempt}/{1 + config.max_retries} 次尝试）")
        update = {"attempt": attempt, "attempt_dir": str(directory), "attempt_error": None, "execution": {}, "plan": {}, "derivation": {}, "status": "running"}
        try:
            # Preserve the input even if the API fails before generating code.
            save_json(directory / "model.json", state["model"])
            update["plan"] = call_json("plan", {"model": state["model"], "feedback": state.get("feedback", {})}, directory)
            save_json(directory / "plan.json", update["plan"])
        except Exception as exc:
            update["attempt_error"] = f"规划失败：{type(exc).__name__}: {exc}"
        return update

    def derive(state: AnalysisState) -> dict:
        if state.get("attempt_error"):
            return {}
        progress("[3/8] 推导单元刚度、坐标变换与内力恢复公式")
        try:
            value = call_json("derive", {"model": state["model"], "plan": state["plan"], "feedback": state.get("feedback", {})}, Path(state["attempt_dir"]))
            save_json(Path(state["attempt_dir"]) / "derivation.json", value)
            return {"derivation": value}
        except Exception as exc:
            return {"attempt_error": f"推导失败：{type(exc).__name__}: {exc}"}

    def generate(state: AnalysisState) -> dict:
        if state.get("attempt_error"):
            return {}
        progress("[4/8] 由大模型生成完整有限元 Python 代码")
        try:
            response = llm.complete("generate", {
                "model": state["model"], "plan": state["plan"], "derivation": state["derivation"],
                "feedback": state.get("feedback", {}), "previous_code": state.get("code", ""),
            })
            (Path(state["attempt_dir"]) / "generate_response.txt").write_text(response, encoding="utf-8")
            code = clean_code(response)
            (Path(state["attempt_dir"]) / "generated_solver.py").write_text(code, encoding="utf-8")
            return {"code": code}
        except Exception as exc:
            return {"attempt_error": f"代码生成失败：{type(exc).__name__}: {exc}"}

    def execute(state: AnalysisState) -> dict:
        if state.get("attempt_error"):
            return {}
        progress(f"[5/8] 独立 Python 子进程执行（超时 {config.execution_timeout:g} 秒）")
        try:
            execution = execute_generated(state["code"], state["model"], Path(state["attempt_dir"]), timeout=config.execution_timeout)
            save_json(Path(state["attempt_dir"]) / "execution.json", {k: v for k, v in execution.items() if k != "result"})
            return {"execution": execution}
        except Exception as exc:
            return {"attempt_error": f"执行器失败：{type(exc).__name__}: {exc}"}

    def verify(state: AnalysisState) -> dict:
        progress("[6/8] 校核约束、矩阵、方程残差、杆端力和空间平衡")
        execution = state.get("execution") or {}
        if state.get("attempt_error") or not execution.get("success"):
            verification = {"passed": False, "errors": [state.get("attempt_error") or execution.get("error") or "未获得有效计算结果"], "checks": {"execution": False}, "metrics": {}}
        else:
            try:
                verification = validate_result(state["model"], execution.get("result"))
            except Exception as exc:
                # An unexpected checker failure cannot silently accept a result
                # or discard this attempt's record and retry budget.
                message = f"校核器异常：{type(exc).__name__}: {exc}"
                verification = {"passed": False, "errors": [message], "checks": {"validator": False}, "metrics": {}}
        save_json(Path(state["attempt_dir"]) / "verification.json", verification)
        history = [*state.get("history", []), {
            "attempt": state["attempt"], "directory": Path(state["attempt_dir"]).name,
            "passed": verification["passed"], "errors": verification.get("errors", []),
        }]
        progress("  校核通过" if verification["passed"] else "  校核失败：" + "；".join(verification.get("errors", [])[:3]))
        return {"verification": verification, "history": history}

    def feedback(state: AnalysisState) -> dict:
        progress("[7/8] 将确定性校核错误反馈给大模型")
        value = {"errors": state["verification"].get("errors", []), "checks": state["verification"].get("checks", {}), "metrics": state["verification"].get("metrics", {}), "stderr": (state.get("execution") or {}).get("stderr", "")[-6000:]}
        try:
            value["model_advice"] = llm.complete("feedback", {"model": state["model"], "verification": state["verification"], "code": state.get("code", ""), "execution_error": (state.get("execution") or {}).get("error")})
        except Exception as exc:
            value["model_advice_error"] = f"{type(exc).__name__}: {exc}"
        save_json(Path(state["attempt_dir"]) / "feedback.json", value)
        return {"feedback": value}

    def report(state: AnalysisState) -> dict:
        progress("[8/8] 生成 Word 报告与有限元三维结果")
        narrative = ""
        if state.get("verification", {}).get("passed") is True:
            try:
                execution_result = (state.get("execution") or {}).get("result", {})
                # Keep dense matrices out of the report request. Tables are built locally.
                summary = {"node_ids": execution_result.get("node_ids"), "dof_labels": execution_result.get("dof_labels"), "u": execution_result.get("u"), "reactions": execution_result.get("reactions"), "elements": [{k: v for k, v in e.items() if k in {"member_id", "axial_force", "end_forces_local"}} for e in execution_result.get("elements", [])]}
                narrative = llm.complete("report", {"model": state["model"], "result": summary,
                    "verification": state["verification"],
                    "linear_solver": (state.get("execution") or {}).get("linear_solver", {})})
            except Exception as exc:
                narrative = f"模型未生成补充说明：{type(exc).__name__}: {exc}。数值表与程序校核已保留。"
        def generate_viewer(payload: dict) -> str:
            progress("[有限元报告] 生成交互三维页面")
            return llm.complete("fem_viewer", payload)

        viewer = generate_fem_viewer(state, generate_viewer)
        path = write_report({**state, "fem_viewer": viewer}, narrative)
        status = "passed" if state.get("verification", {}).get("passed") is True else "failed"
        save_json(Path(state["run_dir"]) / "summary.json", {"status": status, "attempts": state.get("attempt", 0),
                  "report_path": path, "markdown_path": str(Path(state["run_dir"]) / "report.md"),
                  "history": state.get("history", []), "completeness_diagnostic": state.get("completeness_diagnostic", {}),
                  "fem_viewer": viewer})
        return {"report_path": path, "status": status, "fem_viewer": viewer}

    def optimize(state: AnalysisState) -> dict:
        from .optimization_workflow import run_optimization
        try:
            value = run_optimization(state, llm, config, progress)
        except Exception as exc:
            value = {"status": "incomplete", "error": f"{type(exc).__name__}: {exc}"}
        summary_path = Path(state["run_dir"]) / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["optimization"] = {k: value.get(k) for k in ("status", "run_dir", "report_path", "error")}
        save_json(summary_path, summary)
        return {"optimization_result": value}

    graph = StateGraph(AnalysisState)
    for name, node in [("parse", parse), ("clarify", clarify), ("plan", plan), ("derive", derive), ("generate", generate), ("execute", execute), ("verify", verify), ("feedback", feedback), ("report", report)]:
        graph.add_node(name, node)
    graph.add_node("optimize", optimize)
    graph.add_edge(START, "parse")
    graph.add_conditional_edges("parse", lambda s: "report" if s.get("fatal_error") else "clarify" if s.get("clarification_needed") else "plan", {"report": "report", "clarify": "clarify", "plan": "plan"})
    graph.add_edge("clarify", END)
    for source, target in [("plan", "derive"), ("derive", "generate"), ("generate", "execute"), ("execute", "verify")]:
        graph.add_edge(source, target)
    graph.add_conditional_edges("verify", lambda s: "report" if s["verification"]["passed"] or s["attempt"] >= 1 + config.max_retries else "feedback", {"report": "report", "feedback": "feedback"})
    graph.add_edge("feedback", "plan")
    graph.add_conditional_edges("report", lambda s: "optimize" if s.get("status") == "passed" and s.get("optimization_request") else "end", {"optimize": "optimize", "end": END})
    graph.add_edge("optimize", END)
    return graph.compile()


def run_graph(workflow: Any, state: AnalysisState, config: Config) -> dict:
    return workflow.invoke(state, config={"recursion_limit": max(30, 12 * (config.max_retries + 1) + 10)})
