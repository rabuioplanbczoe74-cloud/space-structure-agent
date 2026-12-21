"""Canonical SI model validation; no finite-element formulation lives here."""

from __future__ import annotations

import math
import copy
import re
from decimal import Decimal
from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

DOF_LABELS = {
    "space_truss": ["ux", "uy", "uz"],
    "space_frame": ["ux", "uy", "uz", "rx", "ry", "rz"],
}

STRUCTURE_TYPE_SOURCE_ERROR = (
    "structure_type 未在用户输入中明确指定为空间桁架或空间刚架，禁止依据参数特征隐式推断。"
    "请明确结构类型是空间桁架还是空间刚架。"
)
ORIENTATION_SOURCE_ERROR = (
    "members.orientation 未在用户输入中明确给出，禁止隐式假定局部坐标参考向量。"
    "请明确各刚架构件的全局参考向量 orientation。"
)
_STRUCTURE_TERMS = {
    "space_frame": re.compile(
        r"刚架|框架|梁柱|梁单元|悬臂梁|空间梁|刚接|刚性连接|(?<![a-z0-9_])(?:space_frame|frame|beam|euler(?:bernoulli)?)(?![a-z0-9_])",
        re.IGNORECASE,
    ),
    "space_truss": re.compile(
        r"桁架|铰接|二力杆|纯轴力|轴力杆|[仅只]承?受轴力|(?<![a-z0-9_])(?:space_truss|truss)(?![a-z0-9_])",
        re.IGNORECASE,
    ),
}
_ORIENTATION_TERMS = re.compile(
    r"(?<![a-z0-9_])orientation(?![a-z0-9_])|参考向量|参考轴|参考方向|局部\s*[yz]|局部坐标|主轴方向|截面主轴",
    re.IGNORECASE,
)


def audit_explicit_modeling_inputs(model: dict, source_text: str) -> list[str]:
    """Check declarations in user-authored text independently of numerical validity."""
    kind = model.get("structure_type")
    errors = []
    if kind in _STRUCTURE_TERMS and not _STRUCTURE_TERMS[kind].search(source_text):
        errors.append(STRUCTURE_TYPE_SOURCE_ERROR)
    if (kind == "space_frame" and any(member.get("orientation") for member in model.get("members", []))
            and not _ORIENTATION_TERMS.search(source_text)):
        errors.append(ORIENTATION_SOURCE_ERROR)
    return errors


# These are application capabilities, not additional mechanical element types.
WORKFLOW_TERMS = ("mma", "基结构", "截面优化", "减重优化", "word", "报告输出", "输出报告", "过程文件", "记录保存", "保存记录", "文件保存", "伴随法", "灵敏度分析")
UNSUPPORTED_PHYSICS = ("板壳", "板单元", "壳单元", "平板", "薄壳", "屈曲", "动力", "模态", "塑性", "非线性", "温度", "自重", "沉降", "释放", "弹簧", "索单元", "拉索", "面载", "体载", "分布力矩")


def inspect_parse_result(payload: dict, user_input: str) -> dict:
    """Audit workflow classification and explicit SI numbers, without engineering formulas.

    Unique source values need no model-written provenance. Different values for
    the same symbol/owners require a continuous source excerpt binding its path.
    Non-SI literals remain the existing parser's conversion responsibility.
    """
    issues, allowed = [], []
    raw = payload.get("model", {})
    if not isinstance(raw, dict):
        return {"passed": True, "issues": [], "allowed_update_paths": [], "workflow_misclassifications": []}
    unsupported = raw.get("unsupported_features", [])
    misplaced = [text for text in unsupported if isinstance(text, str)
                 and any(term in text.casefold() for term in WORKFLOW_TERMS)
                 and not any(term in text for term in UNSUPPORTED_PHYSICS)] if isinstance(unsupported, list) else []
    if misplaced:
        path = ["model", "unsupported_features"]
        issues.append({"kind": "workflow_classification", "path": path, "misclassified": misplaced,
                       "reason": "这些是已支持的优化或输出任务，应归入优化请求/工作流说明"})
        allowed.append(path)
    request = payload.get("optimization_request")

    def lookup(path):
        value = payload
        try:
            for key in path:
                value = value[key]
            return value
        except (KeyError, TypeError, IndexError):
            return None

    mass_target_labels = {
        "reduction_kg": r"(?:减重|减轻(?:质量|重量)?|减少(?:质量|重量)?)(?:\s*(?:目标|要求)?\s*(?:至少|不少于|不低于|为|≥|[:：=]))?",
        "max_mass_kg": r"(?:(?:最终|优化后|减重后)?\s*(?:总)?(?:质量|重量)\s*(?:上限\s*(?:为|是|[:：=])?|不得超过|不超过|不高于|至多|≤)|减(?:重)?[到至])",
    }

    def targets(symbol):
        if symbol in {"E", "G", "nu"}:
            group, fields = raw.get("materials", {}), {"E"}
            if raw.get("structure_type") == "space_frame":
                fields.add("G")
            return [["model", "materials", name, symbol] for name, material in group.items()
                    if isinstance(material, dict) and (symbol in material or symbol in fields
                        or (symbol == "nu" and len(group) == 1))] if isinstance(group, dict) else []
        if symbol in {"A", "Iy", "Iz", "J"}:
            group = raw.get("sections", {})
            fields = {"A", "Iy", "Iz", "J"} if raw.get("structure_type") == "space_frame" else {"A"}
            return [["model", "sections", name, symbol] for name, section in group.items()
                    if isinstance(section, dict) and (symbol in section or symbol in fields)] if isinstance(group, dict) else []
        if not isinstance(request, dict):
            return []
        if symbol in {"Wy", "Wz"}:
            group = raw.get("sections", {})
            return [["optimization_request", "section_moduli", name, symbol] for name in group] if isinstance(group, dict) else []
        if symbol == "density":
            group = raw.get("materials", {})
            return [["optimization_request", "density_by_material", name] for name in group] if isinstance(group, dict) else []
        if symbol in {"displacement", "normal_stress"}:
            limits = request.get("limits", [])
            return [["optimization_request", "limits", i, "limit"] for i, spec in enumerate(limits)
                    if isinstance(spec, dict) and spec.get("name") == symbol] if isinstance(limits, list) else []
        if symbol in mass_target_labels:
            return [["optimization_request", symbol]]
        return [["optimization_request", "reduction_percent"]]

    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    pattern = re.compile(r"(?<![A-Za-z0-9_])(?P<symbol>Iy|Iz|Wy|Wz|nu|A|E|G|J)[ \t]*[:=：][ \t]*(?P<number>" + number + r")[ \t]*(?P<unit>[A-Za-z][A-Za-z0-9^/²³⁴*·-]*)?", re.I)
    si_units = {"E": {"Pa"}, "G": {"Pa"}, "nu": {""}, "A": {"m²", "m^2", "m2"},
                "Iy": {"m⁴", "m^4", "m4"}, "Iz": {"m⁴", "m^4", "m4"}, "J": {"m⁴", "m^4", "m4"},
                "Wy": {"m³", "m^3", "m3"}, "Wz": {"m³", "m^3", "m3"},
                "density": {"kg/m³", "kg/m^3", "kg/m3"}, "reduction": {"%"},
                "displacement": {"m"}, "normal_stress": {"Pa"}}
    si_units.update({symbol: {"kg"} for symbol in mass_target_labels})
    canonical = {key.casefold(): key for key in si_units}
    sources, skipped = {}, []
    matches = [(canonical[m["symbol"].casefold()], m["number"], m["unit"] or "", m.group(0)) for m in pattern.finditer(user_input)]
    for m in re.finditer(r"密度\s*(?:为|是|[:=：])\s*(" + number + r")\s*(kg/m[³3]|kg/m\^3)", user_input):
        matches.append(("density", m[1], m[2], m.group(0)))
    for m in re.finditer(r"减重\s*(" + number + r")\s*[%％]", user_input):
        matches.append(("reduction", m[1], "%", m.group(0)))
    mass_value = r"\s*(" + number + r")\s*(?:千克|公斤|kg)(?![a-z0-9]|[ \t]*/)"
    for symbol, label in mass_target_labels.items():
        for m in re.finditer(label + mass_value, user_input, re.I):
            matches.append((symbol, m[1], "kg", m.group(0)))
    for symbol, label in (("displacement", r"最大(?:节点)?(?:平移合位移|位移)|位移限值"),
                          ("normal_stress", r"最大组合正应力|正应力限值")):
        for m in re.finditer(r"(?:" + label + r")[^\n\d]{0,16}(" + number + r")[ \t]*(m|Pa|mm|MPa)\b", user_input):
            matches.append((symbol, m[1], m[2], m.group(0)))
    if request is None and (
            any(symbol in mass_target_labels for symbol, _, _, _ in matches)
            or any(any(term in text.casefold() for term in ("mma", "基结构", "截面优化", "减重优化"))
                   for text in misplaced)):
        path = ["optimization_request"]
        issues.append({"kind": "optimization_request_missing", "path": path,
                       "reason": "已识别优化任务却未返回 optimization_request，应从原文提取，不能要求用户重复输入"})
        allowed.append(path)
    has_non_si = bool(re.search(r"\b(?:mm|cm|GPa|MPa)\b|毫米|厘米|兆帕|吉帕", user_input))
    for symbol, literal, unit, excerpt in matches:
        if (unit and unit.casefold() not in {u.casefold() for u in si_units[symbol]}) or (not unit and has_non_si):
            skipped.append({"symbol": symbol, "literal": literal, "unit": unit})
            continue
        value = _number(float(literal))
        if value is None or (value == 0 and Decimal(literal) != 0):
            issues.append({"kind": "numeric_literal_range", "number_text": literal,
                           "source_text": excerpt,
                           "reason": "原文数字超出有限浮点可表示范围，不能截断指数或补零"})
        else:
            sources.setdefault(symbol, []).append({"value": value, "number_text": literal, "source_text": excerpt})

    evidence = payload.get("numeric_evidence", [])
    if not isinstance(evidence, list):
        issues.append({"kind": "evidence_format", "reason": "numeric_evidence 必须为列表"})
        evidence = []
    for entry in evidence:
        if (not isinstance(entry, dict) or not isinstance(entry.get("path"), list)
                or not isinstance(entry.get("source_text"), str) or not entry["source_text"]
                or entry["source_text"] not in user_input
                or not isinstance(entry.get("number_text"), str)
                or re.fullmatch(number, entry["number_text"]) is None
                or not any(m.group(0) == entry["number_text"]
                           for m in re.finditer(number, entry["source_text"]))):
            issues.append({"kind": "evidence_format", "reason": "证据必须包含字段路径、真实连续原文和原始数字文本", "entry": entry})

    def mentioned_owners(text, names):
        # Parameter names, mantissas/exponents and units are not ownership
        # evidence (section A vs A=..., or section 1 vs 1.2e-6).
        for _, _, _, assignment in matches:
            text = text.replace(assignment.strip(), " ")
        # Match known identifiers only. A shorter owner embedded in a longer
        # known name is not a separate mention (beam vs beam_2, 甲 vs 甲号).
        spans = [(name, m.start(), m.end()) for name in names
                 for m in re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(str(name))
                                      + r"(?![A-Za-z0-9_])", text)]
        return {name for name, start, end in spans if not any(
            other != name and a <= start and end <= b and b-a > end-start
            for other, a, b in spans)}

    for symbol, records in sources.items():
        if any(s["symbol"] == symbol for s in skipped):
            continue  # Mixed-unit ownership needs the parser's explicit conversion.
        values = {r["value"] for r in records}
        paths = targets(symbol)
        owners = [p[2] if len(p) > 3 else p[-1] for p in paths]
        for path in paths:
            current = _number(lookup(path))
            bound = [e for e in evidence if isinstance(e, dict) and e.get("path") == path
                     and isinstance(e.get("source_text"), str) and e["source_text"] in user_input
                     and any(r["number_text"] == e.get("number_text") and r["source_text"].strip() in e["source_text"] for r in records)]
            source, binding = None, None
            if len(paths) == 1 and len(values) == 1:
                source, binding = records[-1], "single_target"
            else:
                owner = path[2] if len(path) > 3 else path[-1]
                # A limits-list index is not a member/node identity. Never
                # mistake digits in a numeric value for that constraint's owner.
                if not isinstance(owner, str):
                    bound = []
                bound = [e for e in bound
                         if (symbol in mass_target_labels or mentioned_owners(e["source_text"], owners) == {owner})
                         and len({r["value"] for r in records
                                  if r["source_text"].strip() in e["source_text"]}) == 1]
                if bound:
                    chosen = {float(Decimal(e["number_text"])) for e in bound}
                    if len(chosen) == 1:
                        source = next(r for r in records if r["number_text"] == bound[-1]["number_text"])
                        binding = "verified_owner_evidence"
                # An already equal unique value need not acquire evidence,
                # but it cannot authorize copying that value to another owner.
                if source is None and len(values) == 1 and current is not None and math.isclose(
                        current, records[-1]["value"], rel_tol=2e-15, abs_tol=0):
                    continue
                if source is None:
                    issues.append({"kind": "evidence_ownership", "path": path,
                                   "reason": "原值归属不明确，需要仅含对应材料或截面的连续原文，不能跨多个名称绑定"})
                    continue
            if current is None or not math.isclose(current, source["value"], rel_tol=2e-15, abs_tol=0):
                issues.append(dict(source, kind="numeric_mismatch", path=path,
                                   actual=lookup(path), source_binding=binding))
                allowed.append(path)
    return {"passed": not issues, "issues": issues, "allowed_update_paths": allowed,
            "workflow_misclassifications": misplaced, "unchecked_non_si_assignments": skipped}


def normalize_parse_literals(payload: dict, user_input: str) -> tuple[dict, list[dict]]:
    """Copy verified original SI literals; never infer units or engineering data.

    Natural-language ownership still comes from the parsed model/evidence. Only
    an unambiguous original token bound by the existing input audit is copied.
    A model-written number or an unverified evidence entry is not authority.
    """
    diagnostic = inspect_parse_result(payload, user_input)
    corrections = []
    for issue in diagnostic["issues"]:
        if (issue.get("kind") != "numeric_mismatch" or issue.get("source_binding")
                not in {"single_target", "verified_owner_evidence"}):
            continue
        value = float(Decimal(issue["number_text"]))
        corrections.append({"path": issue["path"], "old_value": issue["actual"],
                            "new_value": value, "number_text": issue["number_text"],
                            "source_text": issue["source_text"], "source_binding": issue["source_binding"]})
    revised = apply_parse_repair(payload, {"updates": [
        {"path": row["path"], "value": row["new_value"]} for row in corrections]}, diagnostic)
    return revised, corrections


def apply_parse_repair(payload: dict, correction: dict, diagnostic: dict) -> dict:
    """Apply only diagnosed fields, keeping unrelated model/request data locked."""
    if not isinstance(correction, dict) or set(correction) - {"updates", "numeric_evidence"}:
        raise ValueError("解析修复只接受 updates 和 numeric_evidence，不能重写整份模型")
    revised = copy.deepcopy(payload)
    seen = []
    updates = correction.get("updates", [])
    if not isinstance(updates, list):
        raise ValueError("updates 必须为路径更新列表")
    for update in updates:
        path = update.get("path") if isinstance(update, dict) else None
        if path not in diagnostic["allowed_update_paths"] or path in seen or "value" not in update:
            raise ValueError(f"修复修改了未授权或重复字段 {path!r}")
        seen.append(path)
        if path == ["model", "unsupported_features"]:
            value = update["value"]
            original = payload["model"]["unsupported_features"]
            flagged = diagnostic["workflow_misclassifications"]
            if (not isinstance(value, list) or any(v not in original for v in value)
                    or [v for v in original if v not in flagged] != [v for v in value if v not in flagged]):
                raise ValueError("解析修复改变了真实不支持的物理建模要求")
        target = revised
        for key in path[:-1]:
            if isinstance(target, dict):
                if key not in target or target[key] is None:
                    target[key] = {}
            elif not isinstance(target, list) or type(key) is not int or not 0 <= key < len(target):
                raise ValueError(f"修复字段路径不存在 {path!r}")
            target = target[key]
        target[path[-1]] = copy.deepcopy(update["value"])
    if "numeric_evidence" in correction:
        revised["numeric_evidence"] = copy.deepcopy(correction["numeric_evidence"])
    return revised


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _identifier(value: Any) -> int | None:
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    number = _number(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def normalize_model(raw: Any) -> tuple[dict[str, Any], list[str]]:
    """Return a canonical model and all detected input errors.

    Missing engineering data is never guessed. The sole material derivation is
    G = E / (2 (1 + nu)) when an explicitly supplied Poisson ratio permits it.
    Empty, explicitly provided loads are permitted for a zero-load analysis.
    """
    errors: list[str] = []
    model: dict[str, Any] = {
        "structure_type": None, "nodes": [], "members": [],
        "materials": {}, "sections": {}, "supports": [], "loads": [],
        "distributed_loads": [],
    }
    if not isinstance(raw, Mapping):
        return model, ["模型必须是 JSON 对象。"]

    kind = raw.get("structure_type")
    if not isinstance(kind, str) or kind not in DOF_LABELS:
        errors.append("structure_type 必须明确为 space_truss（空间桁架）或 space_frame（空间刚架）；不支持平面结构、板壳或空间梁-平板壳结构。")
    else:
        model["structure_type"] = kind
    frame = kind == "space_frame"
    dofs = DOF_LABELS.get(kind, []) if isinstance(kind, str) else []

    # The parser must retain unsupported requests rather than silently convert
    # them into an apparently valid frame. Questions still come from these
    # deterministic validation errors, never a second LLM-generated prompt.
    if "unsupported_features" in raw:
        unsupported = raw["unsupported_features"]
        model["unsupported_features"] = []
        if not isinstance(unsupported, list):
            errors.append("unsupported_features 必须为字符串列表；没有不支持的建模请求时使用 []。")
        else:
            for index, feature in enumerate(unsupported):
                if not isinstance(feature, str) or not feature.strip():
                    errors.append(f"unsupported_features[{index}] 必须为非空字符串。")
                    continue
                feature = feature.strip()
                if feature not in model["unsupported_features"]:
                    model["unsupported_features"].append(feature)
                    errors.append(f"不支持的建模请求：{feature}；本程序仅支持空间桁架和空间刚架的线弹性小变形杆件分析。")

    def reject_features(data: Mapping, fields: tuple[str, ...], location: str) -> None:
        # An empty feature list or explicit false flag adds no engineering data.
        for key in fields:
            if key in data and data[key]:
                errors.append(f"暂不支持 {location}{key}；仅支持线弹性小变形杆件、节点荷载、梁单元分布荷载和零位移支座。")

    # Silently dropping these fields would change the engineering problem.
    reject_features(raw, (
        "member_loads", "surface_loads", "pressure_loads",
        "line_loads", "body_loads", "point_loads", "self_weight", "selfweight",
        "gravity", "gravity_loads", "thermal_loads", "temperature_loads",
        "prescribed_displacements", "imposed_displacements", "settlements",
        "load_cases", "load_combinations", "releases", "springs", "spring",
        "elements", "shells", "plates", "shell_elements", "plate_elements",
        "beam_plate_elements", "masses", "initial_strains", "prestress",
        "nonlinear", "geometric_nonlinearity", "material_nonlinearity",
        "second_order", "p_delta", "large_displacement", "dynamic_analysis",
        "modal_analysis", "buckling_analysis",
    ), "")
    if "analysis_type" in raw and raw["analysis_type"] not in ("linear_static", "static", "linear"):
        errors.append("analysis_type 仅支持 linear_static 线弹性小变形静力分析。")

    if "units" in raw:
        units = raw["units"]
        accepted_strings = {"si", "n-m-pa", "m-n-pa", "n,m,pa", "m,n,pa"}
        units_ok = isinstance(units, str) and units.lower().replace(" ", "") in accepted_strings
        if isinstance(units, Mapping):
            expected_units = {
                "system": {"si"}, "length": {"m"}, "force": {"n"},
                "stress": {"pa", "n/m^2", "n/m2"}, "modulus": {"pa", "n/m^2", "n/m2"},
                "moment": {"n*m", "nm"}, "area": {"m^2", "m2"},
                "inertia": {"m^4", "m4"}, "second_moment": {"m^4", "m4"},
                "torsion_constant": {"m^4", "m4"}, "angle": {"rad"},
                "rotation": {"rad"}, "energy": {"j", "n*m", "nm"},
                "distributed_load": {"n/m"}, "line_load": {"n/m"},
                "mass": {"kg"}, "time": {"s"}, "density": {"kg/m^3", "kg/m3"},
            }
            units_ok = True
            for dimension, unit in units.items():
                key = dimension.lower().removesuffix("_unit") if isinstance(dimension, str) else ""
                label = (unit.lower().replace(" ", "").replace("·", "*")
                         .replace("²", "2").replace("³", "3").replace("⁴", "4")) if isinstance(unit, str) else ""
                if key not in expected_units or label not in expected_units[key]:
                    units_ok = False
        if not units_ok:
            errors.append("units 必须采用 SI：m、N、Pa、N*m、m^2、m^4、rad；请先显式换算数值。")

    def member_type(data: Mapping, location: str) -> None:
        allowed = ({"frame", "spaceframe", "frame3d", "3dframe", "beam", "beam3d", "3dbeam", "eulerbernoulli"}
                   if frame else {"truss", "spacetruss", "truss3d", "3dtruss", "bar", "bar3d", "3dbar"})
        for field in ("type", "member_type", "element_type"):
            if field in data:
                value = data[field]
                label = value.lower().replace("_", "").replace("-", "").replace(" ", "") if isinstance(value, str) else ""
                if label not in allowed:
                    errors.append(f"{location}{field}={value!r} 与 {kind!r} 契约不符；仅支持对应的三维杆件，不支持板壳、梁板壳混合单元、弹簧、索或仅受拉压杆。")

    for field in ("member_type", "element_type"):
        if field in raw:
            member_type({field: raw[field]}, "")

    def entries(key: str, *, allow_empty: bool = False) -> list[Any]:
        value = raw.get(key)
        if not isinstance(value, list):
            errors.append(f"{key} 必须显式提供为列表。")
            return []
        if not value and not allow_empty:
            errors.append(f"{key} 不能为空。")
        return value

    def numeric(data: Mapping, key: str, location: str,
                *, positive: bool = False) -> float | None:
        value = _number(data.get(key))
        if value is None or (positive and value <= 0):
            requirement = "有限正数" if positive else "有限数值（SI 单位）"
            errors.append(f"{location}.{key} 必须为{requirement}。")
            return None
        return value

    nodes_by_id: dict[int, dict[str, Any]] = {}
    for index, entry in enumerate(entries("nodes")):
        location = f"nodes[{index}]"
        if not isinstance(entry, Mapping):
            errors.append(f"{location} 必须为对象。")
            continue
        node_id = _identifier(entry.get("id"))
        if node_id is None or node_id <= 0:
            errors.append(f"{location}.id 必须为正整数。")
        elif node_id in nodes_by_id:
            errors.append(f"节点 id={node_id} 重复。")
        node = {"id": node_id}
        node.update({axis: numeric(entry, axis, location) for axis in ("x", "y", "z")})
        reject_features(entry, ("spring", "springs", "stiffness", "loads", "forces", "moments",
                                "constraints", "supports", "mass", "inertia"), location + ".")
        model["nodes"].append(node)
        if node_id is not None and node_id not in nodes_by_id:
            nodes_by_id[node_id] = node
    if len(nodes_by_id) < 2:
        errors.append("模型至少需要两个具有不同 id 的节点。")

    for group in ("materials", "sections"):
        data = raw.get(group)
        if not isinstance(data, Mapping) or not data:
            errors.append(f"{group} 必须显式提供为非空对象。")
            continue
        for name, entry in data.items():
            location = f"{group}.{name}"
            if not isinstance(name, str) or not name.strip():
                errors.append(f"{group} 的名称必须是非空字符串。")
                continue
            if not isinstance(entry, Mapping):
                errors.append(f"{location} 必须为对象。")
                continue
            if group == "materials":
                normalized = {"E": numeric(entry, "E", location, positive=True)}
                if "nu" in entry:
                    nu = _number(entry["nu"])
                    if nu is None or not -1 < nu < 0.5:
                        errors.append(f"{location}.nu 必须满足 -1 < nu < 0.5。")
                        nu = None
                    normalized["nu"] = nu
                if "G" in entry:
                    normalized["G"] = numeric(entry, "G", location, positive=True)
                elif frame:
                    e, nu = normalized["E"], normalized.get("nu")
                    if e is not None and nu is not None:
                        derived_g = e / (2.0 * (1.0 + nu))
                        normalized["G"] = derived_g if math.isfinite(derived_g) else None
                        if normalized["G"] is None:
                            errors.append(f"{location} 从 E、nu 推导 G 时数值溢出。")
                    else:
                        errors.append(f"{location} 空间刚架必须提供 G，或同时提供有效的 E 与 nu。")
                if (normalized.get("G") is not None and normalized.get("nu") is not None
                        and normalized["E"] is not None):
                    expected_g = normalized["E"] / (2.0 * (1.0 + normalized["nu"]))
                    if not math.isclose(normalized["G"], expected_g, rel_tol=1e-5):
                        errors.append(f"{location} 的 E、G、nu 不满足各向同性材料关系。")
            else:
                keys = ("A", "Iy", "Iz", "J") if frame else ("A",)
                normalized = {key: numeric(entry, key, location, positive=True) for key in keys}
            model[group][name] = normalized

    member_ids: set[int] = set()
    used_nodes: set[int] = set()
    for index, entry in enumerate(entries("members")):
        location = f"members[{index}]"
        if not isinstance(entry, Mapping):
            errors.append(f"{location} 必须为对象。")
            continue
        member_id = _identifier(entry.get("id"))
        if member_id is None or member_id <= 0:
            errors.append(f"{location}.id 必须为正整数。")
        elif member_id in member_ids:
            errors.append(f"杆件 id={member_id} 重复。")
        else:
            member_ids.add(member_id)
        member: dict[str, Any] = {"id": member_id}
        for end in ("node_i", "node_j"):
            node_id = _identifier(entry.get(end))
            member[end] = node_id
            if node_id is None or node_id not in nodes_by_id:
                errors.append(f"{location}.{end} 引用了不存在的节点 {entry.get(end)!r}。")
            else:
                used_nodes.add(node_id)
        for field, group in (("material", "materials"), ("section", "sections")):
            name = entry.get(field)
            member[field] = name if isinstance(name, str) else None
            if not isinstance(name, str) or name not in model[group]:
                errors.append(f"{location}.{field} 引用了不存在的 {group} 名称 {name!r}。")
        delta: list[float] | None = None
        if all(member[end] in nodes_by_id for end in ("node_i", "node_j")):
            start, finish = (nodes_by_id[member[end]] for end in ("node_i", "node_j"))
            if all(start[a] is not None and finish[a] is not None for a in ("x", "y", "z")):
                delta = [finish[a] - start[a] for a in ("x", "y", "z")]
                length = math.hypot(*delta)
                if not math.isfinite(length) or length <= 0:
                    errors.append(f"{location} 为零长度杆件或坐标差溢出。")
                    delta = None
        if frame:
            orientation = entry.get("orientation")
            if (not isinstance(orientation, (list, tuple)) or len(orientation) != 3
                    or any(_number(v) is None for v in orientation)):
                errors.append(f"{location}.orientation 必须为三个有限数值组成的全局参考向量。")
                member["orientation"] = None
            else:
                vector = [float(v) for v in orientation]
                member["orientation"] = vector
                norm = math.hypot(*vector)
                if not math.isfinite(norm) or norm <= 0:
                    errors.append(f"{location}.orientation 不能为零向量或溢出向量。")
                elif delta is not None:
                    length = math.hypot(*delta)
                    unit = [v / length for v in delta]
                    reference = [v / norm for v in vector]
                    dot = sum(a * b for a, b in zip(reference, unit))
                    projection = math.hypot(*(a - dot * b for a, b in zip(reference, unit)))
                    if projection <= 1e-10:
                        errors.append(f"{location}.orientation 不能与杆轴平行。")
        member_type(entry, location + ".")
        reject_features(entry, (
            "releases", "release_i", "release_j", "loads", "distributed_load", "distributed_loads",
            "point_loads", "self_weight", "offsets", "offset_i", "offset_j", "eccentricity",
            "hinges", "hinge_i", "hinge_j", "spring", "springs", "stiffness", "kx", "ky", "kz",
            "tension_only", "compression_only", "initial_strain", "prestress", "nonlinear",
        ), location + ".")
        model["members"].append(member)
    for node_id in sorted(nodes_by_id.keys() - used_nodes):
        errors.append(f"节点 id={node_id} 是未连接任何杆件的孤立节点。")

    seen_supports: set[int] = set()
    for index, entry in enumerate(entries("supports")):
        location = f"supports[{index}]"
        if not isinstance(entry, Mapping):
            errors.append(f"{location} 必须为对象。")
            continue
        node_id = _identifier(entry.get("node_id"))
        if node_id is None or node_id not in nodes_by_id:
            errors.append(f"{location}.node_id 引用了不存在的节点。")
        if node_id in seen_supports:
            errors.append(f"节点 id={node_id} 的支座重复；请合并 constraints。")
        seen_supports.add(node_id)
        constraints = entry.get("constraints")
        valid: list[str] = []
        if not isinstance(constraints, list) or not constraints:
            errors.append(f"{location}.constraints 必须为非空自由度名称列表。")
        else:
            for dof in constraints:
                if not isinstance(dof, str) or dof not in dofs:
                    errors.append(f"{location} 包含无效约束自由度 {dof!r}。")
                elif dof in valid:
                    errors.append(f"{location} 重复约束自由度 {dof}。")
                else:
                    valid.append(dof)
        reject_features(entry, ("values", "displacements", "settlement", "stiffness", "spring", "springs",
                               "kx", "ky", "kz", "krx", "kry", "krz"), location + ".")
        if "type" in entry and entry["type"] not in ("fixed", "pinned", "pin", "roller", "zero_displacement"):
            errors.append(f"{location}.type 暂不支持；请仅用 constraints 指定零位移支座。")
        model["supports"].append({"node_id": node_id, "constraints": valid})

    load_components = ("fx", "fy", "fz", "mx", "my", "mz") if frame else ("fx", "fy", "fz")
    for index, entry in enumerate(entries("loads", allow_empty=True)):
        location = f"loads[{index}]"
        if not isinstance(entry, Mapping):
            errors.append(f"{location} 必须为对象。")
            continue
        node_id = _identifier(entry.get("node_id"))
        if node_id is None or node_id not in nodes_by_id:
            errors.append(f"{location}.node_id 引用了不存在的节点。")
        load: dict[str, Any] = {"node_id": node_id}
        reject_features(entry, ("distributed_load", "pressure", "self_weight", "temperature", "qx", "qy", "qz"), location + ".")
        if "type" in entry and entry["type"] not in ("node", "nodal", "nodal_load", "nodal_force"):
            errors.append(f"{location}.type 仅支持全局坐标下的节点荷载。")
        for coordinate_key in ("coordinate_system", "coordinates", "axes"):
            if coordinate_key in entry and entry[coordinate_key] != "global":
                errors.append(f"{location}.{coordinate_key} 仅支持 global。")
        # A load entry must explicitly specify every component, including zeros.
        for component in load_components:
            load[component] = numeric(entry, component, location)
        if not frame:
            for component in ("mx", "my", "mz"):
                if component in entry and _number(entry[component]) != 0:
                    errors.append(f"{location}.{component}：空间桁架不支持节点力矩。")
        model["loads"].append(load)

    distributed_loads = raw.get("distributed_loads", [])
    if not isinstance(distributed_loads, list):
        errors.append("distributed_loads 必须为列表；没有分布荷载时使用 []。")
        distributed_loads = []
    if distributed_loads and not frame:
        errors.append("分布荷载必须使用 space_frame 空间刚架梁单元；space_truss 空间桁架杆单元不支持分布荷载。")
    for index, entry in enumerate(distributed_loads):
        location = f"distributed_loads[{index}]"
        if not isinstance(entry, Mapping):
            errors.append(f"{location} 必须为对象。")
            continue
        member_id = _identifier(entry.get("member_id"))
        if member_id is None or member_id not in member_ids:
            errors.append(f"{location}.member_id 引用了不存在的杆件。")
        coordinate_system = entry.get("coordinate_system")
        if coordinate_system not in ("local", "global"):
            errors.append(f"{location}.coordinate_system 必须明确为 local 或 global。")
        start = numeric(entry, "start", location)
        end = numeric(entry, "end", location)
        if start is not None and end is not None and not 0 <= start < end <= 1:
            errors.append(f"{location} 的相对作用区间必须满足 0 <= start < end <= 1。")
        load = {"member_id": member_id, "coordinate_system": coordinate_system,
                "start": start, "end": end}
        for field in ("q_start", "q_end"):
            vector = entry.get(field)
            if (not isinstance(vector, (list, tuple)) or len(vector) != 3
                    or any(_number(component) is None for component in vector)):
                errors.append(f"{location}.{field} 必须明确给出三个有限数值 [qx, qy, qz]（N/m，零分量也须提供）。")
                load[field] = None
            else:
                load[field] = [float(component) for component in vector]
        model["distributed_loads"].append(load)

    # A deterministic ordering makes the generated result contract unambiguous.
    model["nodes"].sort(key=lambda item: (item["id"] is None, item["id"] or 0))
    model["members"].sort(key=lambda item: (item["id"] is None, item["id"] or 0))
    return model, errors
