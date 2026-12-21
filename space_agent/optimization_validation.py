"""Optimization contracts and independent audits of supplied FE responses."""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np


INTERFACE_VERSION = "ground-structure-2"
METRIC_FIELDS = ("mass_kg", "compliance_nm", "max_displacement_m", "target_mass_kg")
MASS_CONSTRAINT_CONTRACT = {
    "constraint_id": "mass|all",
    "spec_limit_required": False,
    "baseline_mass": "M0=sum(rho*A0*L) from baseline_model",
    "target_mass": "Mlimit=(1-request.reduction_percent/100)*M0",
    "constraint_details": {
        "value": "metrics.mass_kg",
        "limit": "metrics.target_mass_kg = Mlimit",
        "g": "(value-limit)/M0",
        "unit": "kg",
        "applicable": True,
    },
    "baseline_g": "request.reduction_percent/100",
}
RESPONSE_CONTRACT = {
    "displacement": {
        "value": "norm([ux, uy, uz])",
        "scope": "specified node_id, or maximum over the applicable current nodes",
        "adjoint_rhs": "[ux, uy, uz]/(norm([ux, uy, uz])*limit) on active translations",
        "fixed_load_gradient": "-lambda_f.T@(dK_ff/dr)@u_f",
        "zero_or_tied_maximum": "report the selected valid subgradient and nondifferentiability",
    },
    "normal_stress": {
        "value": "abs(N)/A + abs(My)/Wy + abs(Mz)/Wz",
        "Wy": "Wy0*r**1.5",
        "Wz": "Wz0*r**1.5",
        "force_recovery_derivative": "dq_local/dr=T@((dke_global/dr)@u_e+ke_global@du_e/dr-dfe_global/dr)",
        "fixed_displacement_force_derivative": "partial_q_local/partial_r=T@((dke_global/dr)@u_e-dfe_global/dr)",
        "adjoint_rhs": "partial(sigma/limit)/partial_u_f",
        "total_gradient": "partial_sigma/partial_r_at_fixed_u/limit-lambda_f.T@(dK_ff/dr)@u_f for fixed F",
    },
    "current_section": "find current member by member_id, then model.sections[current_member.section]",
    "physical_ratio": "design.area_ratios[str(member_id)] = current_A/original_A",
    "element_length": "norm(coordinates[node_j]-coordinates[node_i]) from current model.nodes and member endpoints",
    "array_inputs": "JSON arrays are lists; use np.asarray(..., dtype=float) before multidimensional indexing",
    "section_invariants": {
        "required_checks": {"space_truss": ["A"], "space_frame": ["A", "Iy", "Iz", "J"]},
        "optional_checks": {"space_truss": ["Iy", "Iz", "J"], "space_frame": []},
        "coverage": "exactly one row for each retained member, with an integer member_id",
        "check_values": "every supplied check and each row's passed flag must be boolean true",
    },
    "sensitivity_controls": {
        "location": "payload.constraint_controls, ordered exactly as request.constraint_specs",
        "mass": None,
        "displacement": "host-selected node_id and fixed direction u/norm(u), or [0,0,0] for zero norm",
        "normal_stress": "host-selected member_id/sample_index/x and fixed signs of N/My/Mz",
        "value": "normalized supporting response g at the current design, equal to the actual maximum",
        "maxima": "actual global maximum values and constraints remain independently audited at every design",
    },
}


def digest(value) -> str:
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_response_number(actual, expected: float, path: str, definition: str) -> None:
    if not finite_number(actual) or not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-12):
        raise ValueError(f"{path} 实际 {actual!r}，期望 {expected!r}。{definition}")


def _initial_mass_kg(model: dict, densities: dict) -> float:
    points = {node["id"]: (node["x"], node["y"], node["z"]) for node in model["nodes"]}
    return math.fsum(
        densities[member["material"]] * model["sections"][member["section"]]["A"]
        * math.dist(points[member["node_i"]], points[member["node_j"]])
        for member in model["members"]
    )


def prepare_request(raw: dict, model: dict) -> tuple[dict, list[str]]:
    """Validate stated conditions and assign one variable per member."""
    request, errors = copy.deepcopy(raw), []
    request.pop("groups", None)
    percent = raw.get("reduction_percent")
    reduction_kg = request.pop("reduction_kg", None)
    max_mass_kg = request.pop("max_mass_kg", None)
    has_kg_target = reduction_kg is not None or max_mass_kg is not None
    if percent is not None and (not finite_number(percent) or not 0 <= percent <= 100):
        errors.append("optimization_request.reduction_percent 必须为 0 至 100 的减重百分比")
    elif percent is None and not has_kg_target:
        errors.append("请提供减重百分比、至少减重多少千克或最终质量上限")
    for field, value in (("reduction_kg", reduction_kg), ("max_mass_kg", max_mass_kg)):
        if value is not None and (not finite_number(value) or value < 0):
            errors.append(f"optimization_request.{field} 必须为有限非负质量（kg）")
    densities = raw.get("density_by_material") or {}
    if not isinstance(densities, dict):
        densities = {}
    for name in model["materials"]:
        if not finite_number(densities.get(name)) or densities[name] <= 0:
            errors.append(f"optimization_request.density_by_material.{name} 需要材料密度 kg/m³")
    members = [m["id"] for m in model["members"]]
    if not members:
        errors.append("截面优化至少需要一根杆件")
    if has_kg_target and not errors:
        try:
            initial_mass = _initial_mass_kg(model, densities)
        except (KeyError, TypeError, OverflowError, ValueError):
            initial_mass = math.nan
        if not math.isfinite(initial_mass) or initial_mass <= 0:
            errors.append("换算千克目标需要有限正初始质量，请核对模型的杆件长度、截面积和材料密度")
        elif reduction_kg is not None and reduction_kg > initial_mass:
            errors.append(f"optimization_request.reduction_kg={reduction_kg:g} kg 超过初始质量 {initial_mass:g} kg")
        else:
            # All stated mass goals must hold. A cap above the initial mass adds no restriction.
            loss_from_cap = initial_mass - max_mass_kg if max_mass_kg is not None else 0.0
            required_loss = max(reduction_kg or 0.0, loss_from_cap)
            request["reduction_percent"] = max(percent or 0.0, 100.0 * (required_loss / initial_mass))
    request["variable_ids"] = [str(mid) for mid in members]
    specs = [{"id": "mass|all", "name": "mass", "unit": "kg", "normalization": "(value-limit)/baseline_mass"}]
    limits = raw.get("limits", [])
    if not isinstance(limits, list):
        errors.append("optimization_request.limits 必须是用户限值列表")
        limits = []
    for limit in limits:
        if not isinstance(limit, dict):
            errors.append("每项设计限值必须为对象")
            continue
        name = limit.get("name")
        if name not in {"displacement", "normal_stress"}:
            errors.append(f"尚未支持用户约束 {name!r}，需要明确适用模型和核验方法")
            continue
        if not finite_number(limit.get("limit")) or limit["limit"] <= 0:
            errors.append(f"{name} 必须提供有限正限值")
        mid, nid = limit.get("member_id"), limit.get("node_id")
        if mid is not None and (type(mid) is not int or mid not in members):
            errors.append(f"限值引用不存在的构件 {mid!r}")
        if nid is not None and (type(nid) is not int or nid not in [n["id"] for n in model["nodes"]]):
            errors.append(f"限值引用不存在的节点 {nid!r}")
        spec = dict(limit, id=f"{name}|member={mid}|node={nid}",
                    unit="m" if name == "displacement" else "Pa", normalization="value/limit-1")
        specs.append(spec)
    if len({s["id"] for s in specs}) != len(specs):
        errors.append("用户约束身份重复")
    if any(s["name"] == "normal_stress" for s in specs) and model["structure_type"] == "space_frame":
        moduli = raw.get("section_moduli") or {}
        if not isinstance(moduli, dict):
            moduli = {}
        for name in {m["section"] for m in model["members"]}:
            for field in ("Wy", "Wz"):
                value = (moduli.get(name) or {}).get(field)
                if not finite_number(value) or value <= 0:
                    errors.append(f"optimization_request.section_moduli.{name}.{field} 需要用户给定截面模量 m³")
    request.update(constraint_specs=specs, interface_version=INTERFACE_VERSION)
    return request, list(dict.fromkeys(errors))


def design_from_vector(x, model: dict, request: dict) -> dict:
    ratios = {mid: float(value) for mid, value in zip(request["variable_ids"], x)}
    return {"area_ratios": ratios, "deleted_member_ids": [m["id"] for m in model["members"] if ratios[str(m["id"])] == 0]}


def check_design(design: dict, baseline: dict) -> None:
    if set(design) != {"area_ratios", "deleted_member_ids"}:
        raise ValueError(f"design 顶层字段错误，实际 {list(design)}，期望 area_ratios/deleted_member_ids")
    ratios = design["area_ratios"]
    if not isinstance(ratios, dict) or set(ratios) != {str(m["id"]) for m in baseline["members"]}:
        raise ValueError("area_ratios 字符串键必须恰好覆盖初始全部杆件")
    if any(not finite_number(r) or not 0 <= r <= 1 for r in ratios.values()):
        raise ValueError("面积比例必须是 0 至 1 有限数值")
    expected = sorted(int(mid) for mid, r in ratios.items() if r == 0)
    if (not isinstance(design["deleted_member_ids"], list)
            or any(type(mid) is not int for mid in design["deleted_member_ids"])
            or sorted(design["deleted_member_ids"]) != expected):
        raise ValueError("deleted_member_ids 必须与实际零比例构件完全一致")


def check_model_invariants(model: dict, baseline: dict, design: dict) -> None:
    """Audit references/unchanged input, not the engineering section formulas."""
    check_design(design, baseline)
    expected_members = {m["id"]: m for m in baseline["members"] if m["id"] not in design["deleted_member_ids"]}
    actual = {m["id"]: m for m in model["members"]}
    if set(actual) != set(expected_members):
        raise ValueError("实际保留构件与设计删除声明不一致")
    for mid, member in actual.items():
        for field in ("node_i", "node_j", "material", "orientation"):
            if member.get(field) != expected_members[mid].get(field):
                raise ValueError(f"构件 {mid} 的 {field} 被改变")
    nodes = {n["id"]: n for n in baseline["nodes"]}
    retained = {n["id"] for n in model["nodes"]}
    if any(n != nodes.get(n["id"]) for n in model["nodes"]):
        raise ValueError("节点坐标或编号被改变")
    used = {m[end] for m in actual.values() for end in ("node_i", "node_j")}
    if retained != used:
        raise ValueError("当前模型必须准确保留连接节点，未连接节点在基准中追溯")
    for load in baseline["loads"]:
        if load["node_id"] not in retained and any(v != 0 for k, v in load.items() if k != "node_id"):
            raise ValueError(f"删除使受载节点 {load['node_id']} 消失")
    for field in ("loads", "supports"):
        if model[field] != [item for item in baseline[field] if item["node_id"] in retained]:
            raise ValueError(f"{field} 被改变")
    if model.get("distributed_loads", []) != baseline.get("distributed_loads", []):
        raise ValueError("分布荷载被改变；本流程保留承受既有分布荷载的构件")
    if (model["materials"] != baseline["materials"] or model["structure_type"] != baseline["structure_type"]):
        raise ValueError("材料或结构类型被改变")


def bind_constraint_metadata(value: dict, request: dict) -> tuple[dict, list[dict]]:
    """Bind fixed identity metadata after exact ordered constraint-ID matching.

    The generated numeric values retain their original values and still pass
    through the independent response audits. Inputs remain unchanged.
    """
    details, specs = value.get("constraint_details"), request.get("constraint_specs")
    if not isinstance(details, list) or not isinstance(specs, list) or len(details) != len(specs):
        return value, []
    if any(not isinstance(detail, dict) or not isinstance(spec, dict)
           or detail.get("id") != spec.get("id") for detail, spec in zip(details, specs)):
        return value, []

    corrections, bound_details = [], []
    fields = ("name", "unit", "normalization", "node_id", "member_id")
    for index, (detail, spec) in enumerate(zip(details, specs)):
        bound_detail = dict(detail)
        for field in fields:
            actual, expected = detail.get(field), spec.get(field)
            if actual != expected:
                bound_detail[field] = copy.deepcopy(expected)
                corrections.append({"path": f"constraint_details[{index}].{field}",
                                    "actual": copy.deepcopy(actual), "expected": copy.deepcopy(expected),
                                    "source": "request.constraint_specs"})
        bound_details.append(bound_detail)
    if not corrections:
        return value, []
    return dict(value, constraint_details=bound_details), corrections


def check_assessment(value: dict, request: dict, baseline_metrics: dict | None = None) -> dict:
    """Audit generated metrics and constraints against their shared JSON contract.

    A fixed baseline mass permits checking candidates at every reduction level.
    Older two-argument callers can recover it from a positive target below 100%.
    A zero target at 100% contains no information about that denominator.
    """
    if value.get("ok") is not True:
        details = {k: value.get(k) for k in ("ok", "error", "errors", "metrics", "constraints", "constraint_details", "violations")}
        numerical = value.get("metrics", {})
        semantic = (isinstance(numerical, dict) and all(finite_number(numerical.get(k)) for k in METRIC_FIELDS)
                    and isinstance(value.get("constraints"), list)
                    and any(finite_number(g) and g > 0 for g in value["constraints"]))
        label = "评价器ok语义错误，超限与计算有效性混淆" if semantic else "评价计算无效"
        raise ValueError(label + "，保留直接证据 " + json.dumps(details, ensure_ascii=False, allow_nan=False))
    required = list(METRIC_FIELDS)
    if any(s["name"] == "normal_stress" for s in request["constraint_specs"]):
        required.append("max_normal_stress_pa")
    metrics = value.get("metrics", {})
    if value.get("errors") != [] or value.get("error"):
        raise ValueError("评价器声明ok=true但仍包含计算错误 " + str(value.get("errors") or value.get("error")))
    for field in required:
        if not finite_number(metrics.get(field)) or metrics[field] < 0:
            raise ValueError(f"metrics.{field} 必须为有限非负数，实际 {metrics.get(field)!r}")
    if "max_normal_stress_pa" in required:
        control = value.get("stress_control")
        if not isinstance(control, dict):
            raise ValueError(f"stress_control 必须为含 member_id/x/stress_pa/contributions_pa 顶层字段的对象，实际 {control!r}")
        terms = control.get("contributions_pa")
        if (type(control.get("member_id")) is not int or not finite_number(control.get("x"))
                or not isinstance(terms, (list, tuple, np.ndarray)) or np.ndim(terms) != 1
                or len(terms) != 3 or any(not finite_number(t) or t < 0 for t in terms)
                or not finite_number(control.get("stress_pa"))
                or not math.isclose(sum(terms), metrics["max_normal_stress_pa"], rel_tol=1e-9, abs_tol=0)
                or control["stress_pa"] != metrics["max_normal_stress_pa"]):
            actual = {field: control.get(field) for field in ("member_id", "x", "stress_pa", "contributions_pa")}
            raise ValueError(
                "stress_control 缺少真实控制位置及三个一致的应力贡献。"
                "直接在 stress_control.member_id/x/stress_pa/contributions_pa 填写全结构最大应力对应的单个控制点，"
                "member_id 为整数，x 为有限位置，contributions_pa 为三个有限非负应力贡献组成的列表，"
                f"stress_pa 及三项之和均应等于 metrics.max_normal_stress_pa={metrics['max_normal_stress_pa']!r}。"
                f"实际顶层字段 {list(control)}，实际控制字段 {actual!r}"
            )
    constraints, details = value.get("constraints"), value.get("constraint_details")
    expected = [s["id"] for s in request["constraint_specs"]]
    actual = [d.get("id") for d in details] if isinstance(details, list) and all(isinstance(d, dict) for d in details) else []
    if actual != expected or not isinstance(constraints, list) or len(constraints) != len(expected):
        raise ValueError(f"约束身份/顺序错误，期望 {expected}，实际 {actual}，缺失 {set(expected)-set(actual)}")
    for index, (g, detail, spec) in enumerate(zip(constraints, details, request["constraint_specs"])):
        path = f"constraint_details[{index}]"
        for field in ("name", "member_id", "node_id", "normalization", "unit"):
            if detail.get(field) != spec.get(field):
                raise ValueError(
                    f"{path}.{field} 实际 {detail.get(field)!r}，期望 {spec.get(field)!r}，约束 {spec['id']}"
                )
        if spec["name"] == "mass":
            limit = metrics["target_mass_kg"]
            if (not finite_number(detail.get("limit"))
                    or not math.isclose(detail["limit"], limit, rel_tol=1e-9, abs_tol=0)):
                raise ValueError(
                    f"{path}.limit 实际 {detail.get('limit')!r}，期望 metrics.target_mass_kg={limit!r}，"
                    "质量限值 Mlimit=(1-request.reduction_percent/100)*M0。"
                    "mass|all 的 constraint_spec 无需提供 limit，生成的明细必须填写计算得到的 Mlimit。"
                )
        elif "limit" in spec and detail.get("limit") != spec["limit"]:
            raise ValueError(
                f"{path}.limit 实际 {detail.get('limit')!r}，期望用户限值 {spec['limit']!r}，"
                f"约束 {spec['id']} 改变了用户限值"
            )
        for field in ("g", "value", "limit"):
            if not finite_number(detail.get(field)):
                raise ValueError(f"{path}.{field} 必须为有限数值，实际 {detail.get(field)!r}，约束 {spec['id']}")
        if not finite_number(g) or g != detail["g"]:
            raise ValueError(
                f"constraints[{index}] 实际 {g!r}，期望 {path}.g={detail['g']!r} 的有限数值，约束 {spec['id']}"
            )
        if spec["name"] == "mass":
            if not math.isclose(detail["value"], metrics["mass_kg"], rel_tol=1e-9, abs_tol=0):
                raise ValueError(f"{path}.value 实际 {detail['value']!r}，期望 metrics.mass_kg={metrics['mass_kg']!r}")
            reduction = request["reduction_percent"]
            baseline_mass = None
            if baseline_metrics is not None:
                baseline_mass = baseline_metrics.get("mass_kg")
            elif reduction < 100:
                baseline_mass = metrics["target_mass_kg"] / (1 - reduction / 100)
            if baseline_metrics is not None or reduction < 100:
                if not finite_number(baseline_mass) or baseline_mass <= 0:
                    raise ValueError(
                        f"baseline_metrics.mass_kg 必须为有限正基准质量 M0，实际 {baseline_mass!r}，"
                        "质量约束 g=(value-limit)/M0"
                    )
                expected_target = (1 - reduction / 100) * baseline_mass
                if not math.isclose(metrics["target_mass_kg"], expected_target, rel_tol=1e-9, abs_tol=0):
                    raise ValueError(
                        f"metrics.target_mass_kg 实际 {metrics['target_mass_kg']!r}，期望 {expected_target!r}，"
                        f"Mlimit=(1-request.reduction_percent/100)*M0，固定 M0={baseline_mass!r}"
                    )
                expected_g = (detail["value"] - detail["limit"]) / baseline_mass
                if not math.isclose(detail["g"], expected_g, rel_tol=1e-9, abs_tol=1e-10):
                    raise ValueError(
                        f"{path}.g 实际 {detail['g']!r}，期望 {expected_g!r}，"
                        f"g=(value-limit)/M0，value={detail['value']!r}，limit={detail['limit']!r}，固定 M0={baseline_mass!r}"
                    )
    return value


def _response_values(baseline_model, model, result, request, design, include_stress):
    """Recover signed supplied FE responses shared by audits and fixed supports."""
    labels, node_ids = result["dof_labels"], result["node_ids"]
    width = len(labels)
    u = np.asarray(result["u"], dtype=float)
    if u.shape != (len(node_ids) * width,) or not np.isfinite(u).all():
        raise ValueError("result.u 必须为按 node_ids/dof_labels 排列的有限一维位移向量")
    translations = [labels.index(label) for label in ("ux", "uy", "uz")]
    displacement = u.reshape(len(node_ids), width)[:, translations]
    magnitudes = np.hypot(np.hypot(displacement[:, 0], displacement[:, 1]), displacement[:, 2])
    node_vectors = dict(zip(node_ids, displacement))
    node_values = dict(zip(node_ids, magnitudes.tolist()))
    originals = {member["id"]: member for member in baseline_model["members"]}
    members = {member["id"]: member for member in model["members"]}
    sections = {}
    ratios = design["area_ratios"]
    for mid, member in members.items():
        original = originals[mid]
        section = model["sections"][member["section"]]
        area0 = baseline_model["sections"][original["section"]]["A"]
        ratio = ratios[str(mid)]
        actual_ratio = section["A"] / area0
        _check_response_number(actual_ratio, ratio, f"model.sections[{member['section']!r}].A/A0 (member_id={mid})",
                               "当前截面按当前构件 id 对应的 section 读取，面积比使用 design.area_ratios[str(member_id)]。")
        sections[mid] = {"A": section["A"]}

    stress_rows = {}
    if not include_stress:
        return node_vectors, node_values, members, sections, stress_rows
    elements = {element["member_id"]: element for element in result["elements"]}
    for mid, member in members.items():
        original = originals[mid]
        section = sections[mid]
        element = elements.get(mid)
        if element is None:
            raise ValueError(f"result.elements 缺少当前构件 {mid} 的真实有限元响应")
        if model["structure_type"] == "space_truss":
            normal = element.get("axial_force")
            if not finite_number(normal):
                raise ValueError(f"result.elements[member_id={mid}].axial_force 必须为有限数值，实际 {normal!r}")
            signed_terms = np.array([[normal / section["A"], 0., 0.]])
            positions = np.array([0.])
        else:
            moduli = (request.get("section_moduli") or {}).get(original["section"], {})
            for field in ("Wy", "Wz"):
                modulus = moduli.get(field)
                if not finite_number(modulus) or modulus <= 0:
                    raise ValueError(f"request.section_moduli[{original['section']!r}].{field} 必须为有限正原截面模量，构件 {mid}")
                section[field] = modulus * ratios[str(mid)] ** 1.5
            forces = element.get("section_forces", {})
            try:
                samples = {key: np.asarray(forces.get(key, []), dtype=float) for key in ("x", "N", "My", "Mz")}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"result.elements[member_id={mid}].section_forces 必须包含有限等长一维 x/N/My/Mz 数组") from exc
            size = samples["x"].size
            if not size or any(array.shape != (size,) or not np.isfinite(array).all() for array in samples.values()):
                raise ValueError(f"result.elements[member_id={mid}].section_forces 必须包含有限等长一维 x/N/My/Mz 数组")
            positions = samples["x"]
            signed_terms = np.column_stack((samples["N"] / section["A"],
                                            samples["My"] / section["Wy"],
                                            samples["Mz"] / section["Wz"]))
        terms = np.abs(signed_terms)
        stresses = np.sum(terms, axis=1)
        stress_rows[mid] = {"x": positions, "terms": terms, "signed_terms": signed_terms,
                            "stress": stresses, "maximum": float(np.max(stresses))}
    return node_vectors, node_values, members, sections, stress_rows


def _displacement_nodes(spec, node_values, members):
    node_id, member_id = spec.get("node_id"), spec.get("member_id")
    if node_id is not None:
        return [node_id] if node_id in node_values else []
    if member_id is not None:
        member = members.get(member_id)
        return [member["node_i"], member["node_j"]] if member is not None else []
    return list(node_values)


def _stress_points(spec, stress_rows):
    selected = sorted(stress_rows)
    member_id = spec.get("member_id")
    if member_id is not None:
        selected = [member_id] if member_id in stress_rows else []
    return [(mid, index) for mid in selected for index in range(len(stress_rows[mid]["x"]))]


def check_response_assessment(
    value: dict, baseline_model: dict, model: dict, result: dict, request: dict, design: dict,
) -> dict:
    """Audit supplied FE measures at baseline and current physical designs."""
    metrics = value["metrics"]
    stress_required = any(spec["name"] == "normal_stress" for spec in request["constraint_specs"])
    stress_reported = metrics.get("max_normal_stress_pa") is not None
    _, node_values, members, sections, stress_rows = _response_values(
        baseline_model, model, result, request, design, stress_required or stress_reported)
    maximum_displacement = max(node_values.values(), default=0.)
    norm_definition = "位移指标为 norm([ux,uy,uz])，按 result.node_ids/dof_labels 取全局平移分量。"
    _check_response_number(metrics["max_displacement_m"], maximum_displacement,
                           "metrics.max_displacement_m", norm_definition)

    for index, (detail, spec) in enumerate(zip(value["constraint_details"], request["constraint_specs"])):
        if spec["name"] != "displacement":
            continue
        selected = _displacement_nodes(spec, node_values, members)
        if not selected:
            if detail.get("applicable") is False:
                continue
            raise ValueError(f"constraint_details[{index}].applicable 的位移约束对象已从当前模型移除，应明确不适用并保留固定维度")
        expected = max(node_values[node] for node in selected)
        _check_response_number(detail["value"], expected, f"constraint_details[{index}].value", norm_definition)
        _check_response_number(detail["g"], expected / spec["limit"] - 1,
                               f"constraint_details[{index}].g", "位移约束 g=平移合位移/limit-1。")

    if not stress_required and not stress_reported:
        return value

    baseline_nodes = {node["id"]: np.array([node["x"], node["y"], node["z"]], dtype=float)
                      for node in baseline_model["nodes"]}
    definition = "应力按 abs(N)/A+abs(My)/Wy+abs(Mz)/Wz 计算，Wy=Wy0*r**1.5，Wz=Wz0*r**1.5，r=实际A/A0。"
    maximum_stress = max((row["maximum"] for row in stress_rows.values()), default=0.)
    _check_response_number(metrics.get("max_normal_stress_pa"), maximum_stress,
                           "metrics.max_normal_stress_pa", definition)
    for index, (detail, spec) in enumerate(zip(value["constraint_details"], request["constraint_specs"])):
        if spec["name"] != "normal_stress":
            continue
        mid = spec.get("member_id")
        if mid is not None and mid not in stress_rows:
            if detail.get("applicable") is False:
                continue
            raise ValueError(f"constraint_details[{index}].applicable 的构件 {mid} 已移除，应明确不适用并保留固定维度")
        expected = stress_rows[mid]["maximum"] if mid is not None else maximum_stress
        _check_response_number(detail["value"], expected, f"constraint_details[{index}].value", definition)
        _check_response_number(detail["g"], expected / spec["limit"] - 1,
                               f"constraint_details[{index}].g", definition)

    control = value.get("stress_control")
    if control:
        mid, position = control.get("member_id"), control.get("x")
        if mid not in stress_rows or not finite_number(position):
            raise ValueError(f"stress_control.member_id/x 必须指向当前构件的真实控制位置，实际 {control!r}")
        row = stress_rows[mid]
        if model["structure_type"] == "space_truss":
            member = members[mid]
            length = float(np.linalg.norm(baseline_nodes[member["node_j"]] - baseline_nodes[member["node_i"]]))
            if position < 0 or position > length:
                raise ValueError(f"stress_control.x 实际 {position!r}，期望构件 {mid} 的 [0,{length!r}] 沿程位置")
            selected = 0
        else:
            matching = np.flatnonzero(np.isclose(row["x"], position, rtol=1e-9, atol=1e-12))
            if not matching.size:
                raise ValueError(f"stress_control.x 实际 {position!r}，期望构件 {mid} 的真实 section_forces.x 采样位置")
            selected = int(matching[0])
        _check_response_number(float(row["stress"][selected]), maximum_stress,
                               "stress_control.x/member_id", "控制位置应对应全结构最大组合正应力，允许真实并列控制点。")
        _check_response_number(control.get("stress_pa"), float(row["stress"][selected]), "stress_control.stress_pa", definition)
        actual_terms = control.get("contributions_pa")
        if not isinstance(actual_terms, (list, tuple, np.ndarray)) or len(actual_terms) != 3:
            raise ValueError("stress_control.contributions_pa 必须含当前控制点的三项真实应力贡献")
        for index, expected in enumerate(row["terms"][selected]):
            _check_response_number(actual_terms[index], float(expected), f"stress_control.contributions_pa[{index}]", definition)

    for index, member_row in enumerate(value.get("member_metrics") or []):
        mid = member_row.get("member_id")
        if mid not in sections:
            continue
        for field, aliases in (("A", ("A", "A_m2", "area_m2", "actual_area_m2")),
                               ("Wy", ("Wy", "Wy_m3")), ("Wz", ("Wz", "Wz_m3"))):
            for alias in aliases:
                if alias in member_row and field in sections[mid]:
                    _check_response_number(member_row[alias], sections[mid][field],
                                           f"member_metrics[{index}].{alias}", definition)
        for alias in ("max_stress_pa", "max_normal_stress_pa"):
            if alias in member_row:
                _check_response_number(member_row[alias], stress_rows[mid]["maximum"],
                                       f"member_metrics[{index}].{alias}", definition)
    return value


def _stress_control(spec, row, point, active_points):
    member_id, sample = point
    signed_terms = row["signed_terms"][sample]
    signs = np.sign(signed_terms)
    return {"constraint_id": spec["id"], "kind": "normal_stress", "member_id": member_id,
            "sample_index": sample, "x": float(row["x"][sample]), "signs": signs.tolist(),
            "value": float(np.dot(signs, signed_terms) / spec["limit"] - 1),
            "active_points": [{"member_id": mid, "sample_index": index} for mid, index in active_points]}


def _mma_stress_points(stress_rows, maximum_point, limit, retained_members):
    """Keep up to five member peaks, with distinct entry and exit thresholds."""
    def priority(mid):
        stress = stress_rows[mid]["maximum"]
        group = 0 if stress > limit else 1 if mid in retained_members else 2
        return group, -stress, mid

    candidates = [mid for mid, row in stress_rows.items() if mid != maximum_point[0]
                  and row["maximum"] >= limit * (.90 if mid in retained_members else .95)]
    selected = [maximum_point]
    selected.extend((mid, int(np.argmax(stress_rows[mid]["stress"])))
                    for mid in sorted(candidates, key=priority)[:4])
    return sorted(selected)


def _select_constraint_rows(baseline_model, model, result, request, design, previous_controls):
    specs = request["constraint_specs"]
    if all(spec["name"] == "mass" for spec in specs):
        return specs, [None for spec in specs]
    node_vectors, node_values, members, _, stress_rows = _response_values(
        baseline_model, model, result, request, design,
        any(spec["name"] == "normal_stress" for spec in specs))
    selected_specs, controls = [], []
    for index, spec in enumerate(specs):
        if spec["name"] == "mass":
            selected_specs.append(spec)
            controls.append(None)
            continue
        path = f"constraint_controls[{index}] ({spec['id']})"
        limit = spec["limit"]
        if spec["name"] == "displacement":
            selected = sorted(_displacement_nodes(spec, node_values, members))
            if not selected:
                raise ValueError(f"{path} 没有当前保留的位移约束对象")
            node_id = max(selected, key=lambda nid: node_values[nid])
            maximum = node_values[node_id]
            direction = node_vectors[node_id] / maximum if maximum > 0 else np.zeros(3)
            support = float(np.dot(direction, node_vectors[node_id]) / limit - 1)
            control = {"constraint_id": spec["id"], "kind": "displacement", "node_id": node_id,
                       "direction": direction.tolist(), "value": support,
                       "active_nodes": [nid for nid in selected
                                        if math.isclose(node_values[nid], maximum, rel_tol=1e-9, abs_tol=1e-12)]}
        elif spec["name"] == "normal_stress":
            points = _stress_points(spec, stress_rows)
            if not points:
                raise ValueError(f"{path} 没有当前保留的应力约束对象")
            maximum_point = max(points, key=lambda point: stress_rows[point[0]]["stress"][point[1]])
            if previous_controls is not None and spec.get("member_id") is None and spec.get("node_id") is None:
                retained_members = {
                    control["member_id"] for control in previous_controls
                    if control and control["kind"] == "normal_stress"
                    and control.get("parent_constraint_id", control["constraint_id"]) == spec["id"]
                }
                selected_points = _mma_stress_points(stress_rows, maximum_point, limit, retained_members)
                if len(selected_points) > 1:
                    for mid, sample in selected_points:
                        point_spec = dict(spec, id=f"{spec['id']}|point={mid}:{sample}",
                                          member_id=mid, sample_index=sample, parent_constraint_id=spec["id"])
                        control = _stress_control(point_spec, stress_rows[mid], (mid, sample), [(mid, sample)])
                        control["parent_constraint_id"] = spec["id"]
                        selected_specs.append(point_spec)
                        controls.append(control)
                    continue
            mid, sample = maximum_point
            maximum = float(stress_rows[mid]["stress"][sample])
            active_points = [point for point in points
                             if math.isclose(float(stress_rows[point[0]]["stress"][point[1]]),
                                             maximum, rel_tol=1e-9, abs_tol=1e-12)]
            control = _stress_control(spec, stress_rows[mid], maximum_point, active_points)
        else:
            raise ValueError(f"{path} 不支持约束类型 {spec['name']!r}")
        expected = maximum / limit - 1
        if not math.isclose(control["value"], expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{path}.value 必须与当前真实最大约束值一致，actual={control['value']!r}, expected={expected!r}")
        selected_specs.append(spec)
        controls.append(control)
    return selected_specs, controls


def select_constraint_controls(baseline_model, model, result, request, design) -> list:
    """Select touching supports for the actual user-constraint maxima."""
    return _select_constraint_rows(baseline_model, model, result, request, design, None)[1]


def select_mma_constraints(baseline_model, model, result, request, design, previous_controls=()) -> tuple[list, list]:
    """Expand global stress into local search rows when multiple member peaks qualify."""
    return _select_constraint_rows(baseline_model, model, result, request, design, previous_controls)


def evaluate_support_values(baseline_model, model, result, request, design, specs, controls) -> tuple[float, np.ndarray]:
    """Evaluate the probe's fixed supports, even when another peak wins at x ± hv."""
    include_stress = any(spec["name"] == "normal_stress" for spec in specs)
    vectors, _, _, _, stresses = _response_values(baseline_model, model, result, request, design, include_stress)
    compliance = float(np.dot(result["F"], result["u"]))
    values = []
    for spec, control in zip(specs, controls, strict=True):
        if spec["name"] == "mass":
            densities = request["density_by_material"]
            initial = _initial_mass_kg(baseline_model, densities)
            limit = initial * (1 - request["reduction_percent"] / 100)
            value = (_initial_mass_kg(model, densities) - limit) / initial
        elif spec["name"] == "displacement":
            projected = np.dot(control["direction"], vectors[control["node_id"]])
            value = projected / spec["limit"] - 1
        elif spec["name"] == "normal_stress":
            row = stresses[control["member_id"]]
            terms = row["signed_terms"][control["sample_index"]]
            value = np.dot(control["signs"], terms) / spec["limit"] - 1
        else:
            raise ValueError(f"不支持的差分约束 {spec['name']}")
        values.append(value)
    if not math.isfinite(compliance) or not np.isfinite(values).all():
        raise ValueError("差分试算的柔度或约束支撑函数值非有限")
    return compliance, np.asarray(values, dtype=float)


def sensitivity_fd_directions(df, dg, specs, controls, variable_ids):
    """Yield deterministic unit probes in the same variable order as the adjoint."""
    n = len(variable_ids)
    if n <= 6:
        indices = range(n)
    else:
        gradients = [("compliance_nm", df)]
        gradients.extend((spec["id"], row) for spec, row in zip(specs, dg) if spec["name"] != "mass")
        for name, gradient in gradients:
            norm = np.linalg.norm(gradient)
            if norm > 0:
                yield f"gradient:{name}", gradient / norm
        rng = np.random.default_rng(2026)
        for index in range(3):
            direction = rng.standard_normal(n)
            yield f"random:{index + 1}", direction / np.linalg.norm(direction)
        critical = {variable_ids[int(np.argmax(np.abs(df)))]}
        for control in controls:
            if control and control["kind"] == "normal_stress":
                critical.add(str(control["member_id"]))
                critical.update(str(point["member_id"]) for point in control["active_points"])
        indices = [index for index, mid in enumerate(variable_ids) if mid in critical]
    for index in indices:
        direction = np.zeros(n)
        direction[index] = 1.
        yield f"member_id={variable_ids[index]}", direction


def check_sensitivity_finite_difference(df_ad, dg_ad, specs, fd_checks, rtol=1e-4, atol=1e-6) -> dict:
    """Compare physical directional derivatives with paired support values in row order."""
    h, reference = fd_checks["step_h"], fd_checks["reference"]
    if not (finite_number(h) and h > 0 and finite_number(reference) and reference > 0 and fd_checks["probes"]):
        raise ValueError("差分核验需要正步长、正基准柔度和至少一个探测方向")
    names = ["compliance_nm"] + [spec["id"] for spec in specs]
    gradients = np.vstack((df_ad, dg_ad))
    n = len(df_ad)
    if gradients.shape != (len(names), n) or not np.isfinite(gradients).all():
        raise ValueError("差分核验的解析梯度维度或数值无效")
    rms = np.linalg.norm(gradients, axis=1) / math.sqrt(n)
    # Compare C / C0 with the same absolute tolerance as g, but report C in N·m.
    absolute = np.full(len(names), atol, dtype=float)
    absolute[0] *= reference
    rows = []
    for probe in fd_checks["probes"]:
        direction = np.asarray(probe["direction"], dtype=float)
        plus, minus = np.asarray(probe["plus"], dtype=float), np.asarray(probe["minus"], dtype=float)
        if (direction.shape != (n,) or not math.isclose(np.linalg.norm(direction), 1.)
                or plus.shape != (len(names),) or minus.shape != plus.shape):
            raise ValueError(f"差分探测 {probe['label']} 的方向或响应维度错误")
        ad = gradients @ direction
        fd = (plus - minus) / (2 * h)
        error = np.abs(ad - fd)
        scale = np.maximum(np.maximum(np.abs(ad), np.abs(fd)), rms)
        if not np.isfinite([error, scale]).all():
            raise ValueError(f"差分探测 {probe['label']} 的导数或误差非有限")
        tolerance = absolute + rtol * scale
        relative = np.divide(error, scale, out=np.zeros_like(error), where=scale > 0)
        for i, name in enumerate(names):
            rows.append({"response": name, "direction": probe["label"], "ad": float(ad[i]), "fd": float(fd[i]),
                         "abs_error": float(error[i]), "rel_error": float(relative[i]),
                         "tolerance": float(tolerance[i]), "passed": bool(error[i] <= tolerance[i])})
    failures = [row for row in rows if not row["passed"]]
    return {**fd_checks, "rtol": rtol, "atol": atol, "response_ids": names, "passed": not failures,
            "rows": rows, "max_rel_error": max(row["rel_error"] for row in rows),
            "max_abs_error": max(row["abs_error"] for row in rows), "failures": failures}


def check_gradients(value: dict, request: dict) -> tuple[np.ndarray, np.ndarray]:
    ids = request["variable_ids"]
    cids = [s["id"] for s in request["constraint_specs"]]
    if value.get("variable_ids") != ids or value.get("constraint_ids") != cids:
        raise ValueError("灵敏度变量/约束顺序与契约不同")
    df, dg = np.asarray(value["objective_gradient"], dtype=float), np.asarray(value["constraint_gradients"], dtype=float)
    if df.shape != (len(ids),) or dg.shape != (len(cids), len(ids)):
        raise ValueError("灵敏度梯度维度不符")
    if not np.isfinite(df).all() or not np.isfinite(dg).all():
        raise ValueError("灵敏度包含 NaN/Inf")
    return df, dg


def compare_verification(value: dict, assessment: dict, baseline: dict, request: dict, model: dict) -> dict:
    if value.get("ok") is not True or value.get("completed") is not True or value.get("errors") != []:
        raise ValueError("独立核验未完成 " + json.dumps(value, ensure_ascii=False, allow_nan=False))
    required = list(METRIC_FIELDS)
    if any(s["name"] == "normal_stress" for s in request["constraint_specs"]):
        required.append("max_normal_stress_pa")
    differences = []
    for field in required:
        for label, recomputed, claimed in (
                ("baseline", value.get("baseline_metrics", {}).get(field), baseline["metrics"].get(field)),
                ("candidate", value.get("candidate_metrics", {}).get(field), assessment["metrics"].get(field))):
            if not finite_number(recomputed) or not math.isclose(recomputed, claimed, rel_tol=1e-6, abs_tol=0):
                differences.append({"metric": field, "source": label, "independent": recomputed, "claimed": claimed})
    if differences:
        raise ValueError("独立指标差异 " + json.dumps(differences, ensure_ascii=False))
    checked = check_assessment(dict(value, metrics=value["candidate_metrics"]), request,
                               baseline_metrics=value["baseline_metrics"])
    if not np.allclose(checked["constraints"], assessment["constraints"], rtol=1e-6, atol=1e-10):
        raise ValueError("独立约束与评价器不一致")
    invariants = value.get("invariants")
    error_prefix = "独立截面相似性检查不完整或失败"
    if not isinstance(invariants, list) or not invariants:
        raise ValueError(f"{error_prefix}，invariants 必须为每根保留构件各一条的非空列表")
    contract = RESPONSE_CONTRACT["section_invariants"]
    required = set(contract["required_checks"][model["structure_type"]])
    allowed = required | set(contract["optional_checks"][model["structure_type"]])
    for index, invariant in enumerate(invariants):
        path = f"invariants[{index}]"
        if not isinstance(invariant, dict) or type(invariant.get("member_id")) is not int:
            raise ValueError(f"{error_prefix}，{path} 必须为包含整数 member_id 的对象")
        checks = invariant.get("checks")
        if not isinstance(checks, dict):
            raise ValueError(f"{error_prefix}，{path}.checks 必须为对象，member_id={invariant['member_id']}")
        missing = sorted(required - checks.keys())
        unexpected = sorted(checks.keys() - allowed, key=str)
        failed = [field for field, passed in checks.items() if passed is not True]
        if missing or unexpected or failed:
            diagnostic = {"member_id": invariant["member_id"], "required": sorted(required),
                          "actual": sorted(checks, key=str), "missing": missing,
                          "unexpected": unexpected, "failed": failed}
            raise ValueError(f"{error_prefix}，{path}.checks " + json.dumps(diagnostic, ensure_ascii=False))
        if invariant.get("passed") is not True:
            raise ValueError(f"{error_prefix}，{path}.passed 必须为 true，member_id={invariant['member_id']}")
    actual_ids = sorted(invariant["member_id"] for invariant in invariants)
    expected_ids = sorted(member["id"] for member in model["members"])
    if actual_ids != expected_ids:
        raise ValueError(f"{error_prefix}，invariants.member_id 必须恰好覆盖全部保留构件一次，"
                         f"expected={expected_ids}，actual={actual_ids}")
    return value
