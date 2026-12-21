"""Independent consistency checks for LLM-generated FEM artifacts.

This module never constructs a finite-element stiffness matrix and never solves
the structural equations. Element formulations remain entirely generated code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .models import DOF_LABELS, _identifier, _number, normalize_model


def _load_integrals(loads: list[dict[str, Any]], length: float, x: float,
                    rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate physical line forces and their lever arms for statics only.

    Returns integral(p ds) and integral((x-s) p ds) over [0, x]. This contains
    no beam shape function, equivalent-load formulation, stiffness, or solve.
    """
    force = np.zeros(3)
    lever = np.zeros(3)
    for load in loads:
        start, end = load["start"] * length, load["end"] * length
        covered = np.float64(min(x, end) - start)
        if covered <= 0:
            continue
        q0, q1 = np.array(load["q_start"]), np.array(load["q_end"])
        if load["coordinate_system"] == "global":
            q0, q1 = rotation @ q0, rotation @ q1
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            slope = (q1 - q0) / (end - start)
            subtotal = covered * q0 + 0.5 * covered ** 2 * slope
            first_moment = (start * subtotal + 0.5 * covered ** 2 * q0
                            + covered ** 3 / 3.0 * slope)
            force += subtotal
            lever += x * subtotal - first_moment
    return force, lever


def _physical_virtual_work(loads: list[dict[str, Any]], length: float,
                           rotation: np.ndarray, component: int,
                           degree: int) -> tuple[float, float]:
    """Integrate p(s) * (s/L)**degree, independently of beam interpolation.

    Three-point Gauss integrates this degree <= 4 physical-work polynomial
    exactly. No equivalent nodal force or element formulation is built here.
    The second value is an absolute-work scale for cancellation tolerance.
    """
    value = 0.0
    absolute_work = 0.0
    points = (-math.sqrt(3. / 5.), 0., math.sqrt(3. / 5.))
    weights = (5. / 9., 8. / 9., 5. / 9.)
    for load in loads:
        start, end = load["start"] * length, load["end"] * length
        first, last = np.asarray(load["q_start"]), np.asarray(load["q_end"])
        if load["coordinate_system"] == "global":
            first, last = rotation @ first, rotation @ last
        for point, weight in zip(points, weights):
            fraction = (1. + point) / 2.
            position_ratio = load["start"] + fraction * (load["end"] - load["start"])
            intensity = first[component] + fraction * (last[component] - first[component])
            contribution = intensity * position_ratio ** degree * (end - start) * weight / 2.
            value += contribution
            absolute_work += abs(contribution)
    return float(value), float(absolute_work)


def validate_result(model: Any, result: Any, rtol: float = 1e-6,
                    atol: float = 1e-7) -> dict[str, Any]:
    """Check schema, assembly, kinematics, equilibrium, and matrix consistency.

    Passing these checks establishes internal consistency, not an independent
    proof of the generated element's constitutive or stiffness formulation.
    The returned boolean is a deterministic tool verdict, never an LLM opinion.
    """
    errors: list[str] = []
    checks: dict[str, bool] = {}
    metrics: dict[str, Any] = {}

    def finish() -> dict[str, Any]:
        # Verification reports must remain writable with allow_nan=False even
        # when deliberately extreme, invalid model data causes arithmetic overflow.
        def serializable(value: Any) -> Any:
            if isinstance(value, float):
                return value if np.isfinite(value) else None
            if isinstance(value, list):
                return [serializable(item) for item in value]
            if isinstance(value, dict):
                return {key: serializable(item) for key, item in value.items()}
            return value
        return {"passed": not errors, "errors": errors,
                "checks": checks, "metrics": serializable(metrics)}

    def check(name: str, condition: bool, message: str) -> bool:
        condition = bool(condition)
        checks[name] = checks.get(name, True) and condition
        if not condition:
            errors.append(message)
        return condition

    if (_number(rtol) is None or _number(atol) is None or rtol < 0 or atol < 0):
        check("tolerances", False, "校核容差必须是有限非负数。")
        return finish()
    canonical, model_errors = normalize_model(model)
    if not check("model", not model_errors, "输入模型不完整或无效，不能校核结果。"):
        errors.extend(model_errors)
        return finish()
    if not check("result_schema", isinstance(result, Mapping), "求解结果必须为 JSON 对象。"):
        return finish()

    kind = canonical["structure_type"]
    labels = DOF_LABELS[kind]
    node_ids = [node["id"] for node in canonical["nodes"]]
    node_positions = {node["id"]: np.array([node[a] for a in ("x", "y", "z")])
                      for node in canonical["nodes"]}
    width = len(labels)
    size = len(node_ids) * width
    offsets = {node_id: index * width for index, node_id in enumerate(node_ids)}
    returned_node_ids = result.get("node_ids")
    valid_node_ids = (isinstance(returned_node_ids, list)
                      and all(_identifier(value) is not None for value in returned_node_ids)
                      and returned_node_ids == node_ids)
    check("dof_order", valid_node_ids,
          "node_ids 必须严格等于按 id 排序的全部模型节点。")
    returned_labels = result.get("dof_labels")
    check("dof_order", isinstance(returned_labels, list) and returned_labels == labels,
          f"dof_labels 必须严格等于 {labels}。")

    def array(value: Any, shape: tuple[int, ...], location: str) -> np.ndarray | None:
        try:
            data = np.asarray(value)
            if data.shape != shape or data.dtype.kind not in "iuf":
                raise ValueError("shape or dtype")
            data = data.astype(float)
            if not np.isfinite(data).all():
                raise ValueError("nonfinite")
        except (TypeError, ValueError, OverflowError):
            check("result_schema", False, f"{location} 必须是形状为 {shape} 的有限数值数组。")
            return None
        return data

    global_arrays = {key: array(result.get(key), (size, size) if key == "K" else (size,), key)
                     for key in ("K", "F", "u", "reactions")}
    if any(value is None for value in global_arrays.values()):
        return finish()
    K, F, u, reactions = (global_arrays[key] for key in ("K", "F", "u", "reactions"))

    def close(a: Any, b: Any) -> bool:
        return bool(np.allclose(a, b, rtol=rtol, atol=atol))

    nodal_f = np.zeros(size)
    load_components = ("fx", "fy", "fz", "mx", "my", "mz")[:width]
    for load in canonical["loads"]:
        start = offsets[load["node_id"]]
        nodal_f[start:start + width] += [load[key] for key in load_components]
    constrained = sorted({offsets[support["node_id"]] + labels.index(dof)
                          for support in canonical["supports"] for dof in support["constraints"]})
    free = np.array(sorted(set(range(size)) - set(constrained)), dtype=int)
    constrained_array = np.array(constrained, dtype=int)
    metrics["dof_count"] = size
    metrics["free_dof_count"] = int(free.size)
    check("stiffness_symmetry", close(K, K.T), "全局刚度矩阵 K 不对称。")
    check("constraints", close(u[constrained_array], np.zeros(len(constrained))),
          "零位移支座的约束自由度位移不为零。")
    with np.errstate(over="ignore", invalid="ignore"):
        ku = K @ u
    if not check("finite_calculations", np.isfinite(ku).all(), "矩阵运算出现非有限数值或溢出。"):
        return finish()

    if free.size:
        kff = K[np.ix_(free, free)]
        diagonal = np.diag(kff)
        if check("stable_stiffness", np.all(diagonal > 0), "自由刚度矩阵存在非正对角项，结构可能为机构。"):
            # Congruence scaling avoids comparing translational and rotational
            # stiffness magnitudes directly; this is a matrix check, not a solve.
            scale = np.sqrt(diagonal)
            scaled = kff / scale[:, None] / scale[None, :]
            try:
                eigenvalues = np.linalg.eigvalsh((scaled + scaled.T) / 2.0)
                minimum, maximum = float(eigenvalues[0]), float(eigenvalues[-1])
                threshold = max(1e-12, np.finfo(float).eps * free.size * 100) * max(1.0, maximum)
                stable = np.isfinite(eigenvalues).all() and minimum > threshold
                metrics["scaled_min_eigenvalue"] = minimum
                metrics["scaled_condition_number"] = maximum / minimum if minimum > 0 else None
                check("stable_stiffness", stable, "约束后的刚度矩阵不正定或数值秩不足，结构可能不稳定。")
            except np.linalg.LinAlgError:
                check("stable_stiffness", False, "自由刚度矩阵特征值计算失败。")
    else:
        checks["stable_stiffness"] = True

    elements = result.get("elements")
    if not isinstance(elements, list):
        check("element_coverage", False, "elements 必须为列表，且每根杆件恰好一个结果。")
        return finish()
    by_member = {member["id"]: member for member in canonical["members"]}
    seen: set[int] = set()
    assembled = np.zeros((size, size))
    assembled_q = np.zeros(size)
    assembled_fe = np.zeros(size)
    by_load: dict[int, list[dict[str, Any]]] = {member_id: [] for member_id in by_member}
    for load in canonical["distributed_loads"]:
        by_load[load["member_id"]].append(load)
    element_energy = 0.0
    all_elements_valid = True
    for index, element in enumerate(elements):
        location = f"elements[{index}]"
        if not isinstance(element, Mapping):
            check("element_coverage", False, f"{location} 必须为对象。")
            all_elements_valid = False
            continue
        member_id = _identifier(element.get("member_id"))
        if member_id not in by_member or member_id in seen:
            check("element_coverage", False, f"{location}.member_id 不存在或重复。")
            all_elements_valid = False
            continue
        seen.add(member_id)
        member = by_member[member_id]
        indices = [offsets[node_id] + dof for node_id in (member["node_i"], member["node_j"])
                   for dof in range(width)]
        returned_indices = element.get("dof_indices")
        valid_indices = (isinstance(returned_indices, list)
                         and all(_identifier(value) is not None for value in returned_indices)
                         and returned_indices == indices)
        if not check("element_dof_order", valid_indices,
                     f"杆件 {member_id} 的 dof_indices 与 i、j 端自由度顺序不符。"):
            all_elements_valid = False
            continue
        element_size = width * 2
        ke = array(element.get("stiffness_global"), (element_size, element_size), f"{location}.stiffness_global")
        q = array(element.get("end_forces_global"), (element_size,), f"{location}.end_forces_global")
        if ke is None or q is None:
            all_elements_valid = False
            continue
        member_loads = by_load[member_id]
        fe_global = np.zeros(element_size)
        fe_local = np.zeros(element_size)
        if kind == "space_frame":
            for field in ("equivalent_nodal_load_global", "equivalent_nodal_load_local"):
                supplied = element.get(field)
                if field not in element and not member_loads:
                    supplied = [0.] * 12
                values = array(supplied, (12,), f"{location}.{field}")
                if values is None:
                    all_elements_valid = False
                elif field.endswith("_global"):
                    fe_global = values
                else:
                    fe_local = values
            if not member_loads:
                check("equivalent_loads", close(fe_global, np.zeros(12)) and close(fe_local, np.zeros(12)),
                      f"杆件 {member_id} 没有分布荷载，等效节点荷载必须为零。")
        ue = u[indices]
        check("element_symmetry", close(ke, ke.T), f"杆件 {member_id} 的全局刚度矩阵不对称。")
        # Rigid motions follow directly from nodal coordinates, independently
        # of any beam/bar element stiffness formulation or material constants.
        delta = node_positions[member["node_j"]] - node_positions[member["node_i"]]
        rigid_modes = np.zeros((element_size, 6))
        rigid_modes[:3, :3] = rigid_modes[width:width + 3, :3] = np.eye(3)
        for axis in range(3):
            rotation_axis = np.eye(3)[axis]
            rigid_modes[width:width + 3, axis + 3] = np.cross(rotation_axis, delta)
            if width == 6:
                rigid_modes[3:6, axis + 3] = rotation_axis
                rigid_modes[9:12, axis + 3] = rotation_axis
        rigid_modes /= np.maximum(1., np.max(np.abs(rigid_modes), axis=0))
        with np.errstate(over="ignore", invalid="ignore"):
            rigid_residual = ke @ rigid_modes
            rigid_scale = np.abs(ke) @ np.abs(rigid_modes)
        check("element_rigid_motion", np.isfinite(rigid_residual).all() and np.isfinite(rigid_scale).all()
              and np.all(np.abs(rigid_residual) <= atol + rtol * rigid_scale),
              f"杆件 {member_id} 的刚度错误地抵抗刚体平移或刚体转动。")
        check("element_forces", close(q, ke @ ue - fe_global),
              f"杆件 {member_id} 的全局端力不满足 q = ke ue - equivalent_nodal_load_global。")
        assembled[np.ix_(indices, indices)] += ke
        assembled_q[indices] += q
        assembled_fe[indices] += fe_global
        element_energy += float(0.5 * ue @ ke @ ue)
        if kind == "space_truss":
            axial = _number(element.get("axial_force"))
            if not check("axial_force", axial is not None, f"杆件 {member_id} 缺少有限轴力 axial_force。"):
                continue
            direction = node_positions[member["node_j"]] - node_positions[member["node_i"]]
            direction /= math.hypot(*direction)
            check("axial_force", close(q, np.concatenate((-axial * direction, axial * direction))),
                  f"杆件 {member_id} 端力与轴力方向或拉正压负约定不一致。")
        else:
            transform = array(element.get("transformation"), (12, 12), f"{location}.transformation")
            kl = array(element.get("stiffness_local"), (12, 12), f"{location}.stiffness_local")
            ql = array(element.get("end_forces_local"), (12,), f"{location}.end_forces_local")
            if transform is None or kl is None or ql is None:
                all_elements_valid = False
                continue
            check("transformation", close(transform @ transform.T, np.eye(12)),
                  f"杆件 {member_id} 的 transformation 不正交。")
            axis_x = node_positions[member["node_j"]] - node_positions[member["node_i"]]
            length = math.hypot(*axis_x)
            axis_x /= length
            reference = np.array(member["orientation"], dtype=float)
            reference /= math.hypot(*reference)
            axis_y = reference - np.dot(reference, axis_x) * axis_x
            axis_y /= math.hypot(*axis_y)
            rotation = np.vstack((axis_x, axis_y, np.cross(axis_x, axis_y)))
            expected_transform = np.kron(np.eye(4), rotation)
            check("transformation_orientation", close(transform, expected_transform),
                  f"杆件 {member_id} 的局部坐标变换不符合节点方向与 orientation。")
            check("local_stiffness", close(kl, kl.T), f"杆件 {member_id} 的局部刚度矩阵不对称。")
            check("local_stiffness", close(ke, transform.T @ kl @ transform),
                  f"杆件 {member_id} 不满足 ke = T.T kl T。")
            check("local_forces", close(ql, kl @ (transform @ ue) - fe_local),
                  f"杆件 {member_id} 的局部端力不满足 ql = kl T ue - equivalent_nodal_load_local。")
            check("local_forces", close(q, transform.T @ ql),
                  f"杆件 {member_id} 的全局与局部端力转换不一致。")
            check("equivalent_load_transformation", close(fe_global, expected_transform.T @ fe_local),
                  f"杆件 {member_id} 的等效节点荷载不满足 fe_global = T.T fe_local。")
            physical_force, physical_lever = _load_integrals(member_loads, length, length, rotation)
            physical_moment = np.cross([1., 0., 0.], length * physical_force - physical_lever)
            equivalent_force = fe_local[:3] + fe_local[6:9]
            equivalent_moment = fe_local[3:6] + fe_local[9:12] + np.cross([length, 0., 0.], fe_local[6:9])
            check("distributed_load_resultant", close(equivalent_force, physical_force),
                  f"杆件 {member_id} 的等效节点荷载合力与实际分布荷载积分不一致。")
            check("distributed_load_moment", close(equivalent_moment, physical_moment),
                  f"杆件 {member_id} 的等效节点荷载合矩与实际分布荷载积分不一致。")

            # Resultants alone allow incorrect equal nodal splitting that
            # omits fixed-end moments. Independently test external virtual
            # work for axial linear and transverse cubic polynomial fields.
            # Virtual nodal rotations follow rz=dv/dx and ry=-dw/dx.
            # This checks supplied results; it never constructs equivalent
            # forces, a stiffness matrix, or a structural solution.
            for component, degrees in ((0, range(2)), (1, range(4)), (2, range(4)), (3, range(2))):
                for degree in degrees:
                    virtual_dofs = np.zeros(12)
                    virtual_dofs[component] = 1. if degree == 0 else 0.
                    virtual_dofs[component + 6] = 1.
                    if component in (1, 2):
                        rotation_index = 5 if component == 1 else 4
                        sign = 1. if component == 1 else -1.
                        virtual_dofs[rotation_index] = sign / length if degree == 1 else 0.
                        virtual_dofs[rotation_index + 6] = sign * degree / length
                    if component == 3:
                        physical_work, absolute_work = 0., 0.  # No distributed couples are supported.
                    else:
                        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                            physical_work, absolute_work = _physical_virtual_work(
                                member_loads, length, rotation, component, degree)
                    with np.errstate(over="ignore", invalid="ignore"):
                        nodal_work = float(fe_local @ virtual_dofs)
                        work_scale = absolute_work + float(np.sum(np.abs(fe_local * virtual_dofs)))
                    check("distributed_load_virtual_work",
                          np.isfinite([physical_work, nodal_work, work_scale]).all()
                          and abs(nodal_work - physical_work) <= atol + rtol * work_scale,
                          f"杆件 {member_id} 的等效节点荷载不满足实际分布荷载的虚功一致性"
                          f"（局部分量 {component}，{degree} 次虚位移）；不能均分节点力或漏掉固端矩。")

            sections = element.get("section_forces")
            if sections is None and not member_loads:
                continue  # Older, purely nodal-load artifacts remain readable.
            if not check("section_forces", isinstance(sections, Mapping),
                         f"杆件 {member_id} 必须提供 section_forces 截面内力采样对象。"):
                continue
            xs = sections.get("x")
            count = len(xs) if isinstance(xs, list) else 0
            if not check("section_forces", count >= 21,
                         f"杆件 {member_id} 的 section_forces.x 至少需要 21 个沿杆长采样位置。"):
                continue
            samples = {key: array(sections.get(key), (count,), f"{location}.section_forces.{key}")
                       for key in ("x", "N", "Vy", "Vz", "T", "My", "Mz")}
            if any(value is None for value in samples.values()):
                check("section_forces", False, f"杆件 {member_id} 截面内力数组缺失或长度不一致。")
                continue
            xs = samples["x"]
            valid_x = (np.all(np.diff(xs) > 0) and close(xs[0], 0.) and close(xs[-1], length)
                       and np.all(xs >= -atol) and np.all(xs <= length + atol))
            boundaries = [length * load[bound] for load in member_loads for bound in ("start", "end")]
            valid_x = valid_x and all(any(close(sample, boundary) for sample in xs) for boundary in boundaries)
            if not check("section_sampling", valid_x,
                         f"杆件 {member_id} 的截面采样位置须严格递增、覆盖 0 与 L 端点及全部分布荷载分界。"):
                continue
            expected_sections = []
            for x in xs:
                integral, lever = _load_integrals(member_loads, length, float(x), rotation)
                expected_sections.append([
                    -ql[0] - integral[0], -ql[1] - integral[1], -ql[2] - integral[2],
                    -ql[3], -ql[4] - x * ql[2] - lever[2],
                    -ql[5] + x * ql[1] + lever[1],
                ])
            expected_sections = np.asarray(expected_sections)
            returned_sections = np.column_stack([samples[key] for key in ("N", "Vy", "Vz", "T", "My", "Mz")])
            check("section_equilibrium", close(returned_sections, expected_sections),
                  f"杆件 {member_id} 的截面内力不满足实际分布荷载下的截面力与力矩平衡。")
            check("section_end_forces", close(returned_sections[0], -ql[:6]) and close(returned_sections[-1], ql[6:]),
                  f"杆件 {member_id} 的截面端点内力与局部杆端力不一致。")
    check("element_coverage", seen == set(by_member), "elements 未恰好覆盖全部模型杆件。")
    check("element_assembly", all_elements_valid and close(assembled, K), "逐杆件组装的刚度矩阵与 K 不一致。")
    check("element_force_assembly", all_elements_valid and close(assembled_q, ku - assembled_fe),
          "逐杆件端力组装与 K u - 分布荷载等效节点荷载不一致。")

    expected_f = nodal_f + assembled_fe
    check("load_vector", all_elements_valid and close(F, expected_f),
          "返回的 F 与模型节点荷载及逐杆件分布荷载等效节点荷载的组装不一致。")
    with np.errstate(over="ignore", invalid="ignore"):
        residual = ku - expected_f
    if not check("finite_calculations", np.isfinite(residual).all(), "荷载组装或平衡运算出现非有限数值或溢出。"):
        return finish()
    metrics["max_free_residual"] = float(np.max(np.abs(residual[free]))) if free.size else 0.0
    check("free_equilibrium", close(ku[free], expected_f[free]), "自由自由度不满足 K u = F_total。")
    reaction_scale = np.maximum(np.abs(ku), np.abs(expected_f))
    reaction_tolerance = atol + rtol * np.maximum(reaction_scale, np.maximum(np.abs(reactions), np.abs(residual)))
    check("reactions", np.all(np.abs(reactions - residual) <= reaction_tolerance),
          "返回的支反力不满足 reactions = K u - F_total。")
    check("free_reactions", np.all(np.abs(reactions[free]) <= atol + rtol * reaction_scale[free]),
          "自由自由度出现非零支反力。")

    # Overall equilibrium includes couples and each nodal force's moment arm.
    applied = expected_f.reshape(-1, width)
    reaction_nodes = reactions.reshape(-1, width)
    coordinates = np.array([node_positions[node_id] for node_id in node_ids])
    lever_arms = coordinates - np.sum(coordinates / len(coordinates), axis=0)
    external_forces = applied[:, :3] + reaction_nodes[:, :3]
    force_balance = np.sum(external_forces, axis=0)
    force_scale = np.sum(np.abs(applied[:, :3]) + np.abs(reaction_nodes[:, :3]), axis=0)
    applied_moments = np.cross(lever_arms, applied[:, :3])
    reaction_moments = np.cross(lever_arms, reaction_nodes[:, :3])
    if width == 6:
        applied_moments += applied[:, 3:]
        reaction_moments += reaction_nodes[:, 3:]
    moment_balance = np.sum(applied_moments + reaction_moments, axis=0)
    moment_scale = np.sum(np.abs(applied_moments) + np.abs(reaction_moments), axis=0)
    metrics["force_balance"] = force_balance.tolist()
    metrics["moment_balance"] = moment_balance.tolist()
    check("global_force_balance", np.isfinite(force_balance).all() and np.isfinite(force_scale).all()
          and np.all(np.abs(force_balance) <= atol + rtol * force_scale),
          "整体三向力不平衡。")
    check("global_moment_balance", np.isfinite(moment_balance).all() and np.isfinite(moment_scale).all()
          and np.all(np.abs(moment_balance) <= atol + rtol * moment_scale),
          "整体三向力矩不平衡（已包含节点力的力臂）。")
    strain_energy = float(0.5 * u @ ku)
    load_work = float(0.5 * u @ expected_f)
    metrics.update(strain_energy=strain_energy, half_load_work=load_work,
                   element_strain_energy=element_energy)
    check("energy", np.isfinite([strain_energy, load_work, element_energy]).all()
          and close(strain_energy, load_work) and close(strain_energy, element_energy)
          and strain_energy >= -atol,
          "应变能、荷载功或杆件能量之和不一致，或能量为负。")
    return finish()
