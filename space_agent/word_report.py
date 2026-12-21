"""Readable Word reports built from supplied models and verified solver output.

This module formats existing values only. It does not assemble, solve, recover,
or interpolate finite-element results; all numerical response data comes from
the LLM-generated finite-element code, local linear interface and deterministic verification record.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
from typing import Any


_CHECK_NAMES = {
    "model": "输入模型", "result_schema": "结果字段与数值格式",
    "dof_order": "自由度顺序", "stiffness_symmetry": "整体刚度对称性",
    "stable_stiffness": "约束后刚度与结构稳定性", "constraints": "支座约束",
    "finite_calculations": "运算有限性", "element_coverage": "构件结果完整性",
    "element_dof_order": "单元自由度顺序", "element_symmetry": "单元刚度对称性",
    "element_rigid_motion": "单元刚体运动", "element_forces": "单元端力一致性",
    "element_assembly": "整体刚度组装", "local_stiffness": "局部刚度转换",
    "local_forces": "局部杆端力", "axial_force": "桁架轴力符号与方向",
    "transformation": "坐标变换正交性", "transformation_orientation": "局部轴方向",
    "equivalent_loads": "无分布荷载时等效荷载", "equivalent_load_transformation": "等效荷载坐标转换",
    "distributed_load_resultant": "分布荷载合力", "distributed_load_moment": "分布荷载合矩",
    "distributed_load_virtual_work": "分布荷载虚功一致性",
    "section_forces": "截面内力字段", "section_sampling": "截面采样位置",
    "section_equilibrium": "截面内力沿程平衡", "section_end_forces": "截面端点与杆端力",
    "load_assembly": "外荷载组装", "nodal_equilibrium": "节点平衡",
    "element_force_assembly": "单元端力组装", "load_vector": "总荷载向量",
    "free_equilibrium": "自由自由度方程", "reactions": "反力一致性",
    "free_reactions": "自由自由度反力残差",
    "global_force_balance": "整体力平衡", "global_moment_balance": "整体力矩平衡",
    "strain_energy": "应变能一致性", "energy": "能量一致性",
    "execution": "计算执行", "parse": "输入解析", "validator": "校核器执行",
}
_METRIC_NAMES = {
    "dof_count": "自由度总数", "free_dof_count": "自由自由度数",
    "scaled_min_eigenvalue": "缩放自由刚度最小特征值",
    "scaled_condition_number": "缩放自由刚度条件数",
    "max_free_residual": "自由自由度最大残差",
    "force_balance": "整体力平衡残差 N", "moment_balance": "整体力矩平衡残差 N m",
    "strain_energy": "整体应变能 N m", "half_load_work": "荷载功的一半 N m",
    "element_strain_energy": "单元应变能之和 N m",
}


def _number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "通过" if value else "未通过"
    if isinstance(value, (int, float)):
        if value == 0:
            return "0"
        return f"{value:.6g}" if math.isfinite(value) else "无效数值"
    return str(value)


def _vector(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_number(x) for x in value) + "]"
    return _number(value)


def _items(value: Any) -> list:
    return value if isinstance(value, list) else []


def _font(run: Any, size: float = 11, *, bold: bool = False, heading: bool = False) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    run.font.name = "Arial"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    fonts.set(qn("w:ascii"), "Arial")
    fonts.set(qn("w:hAnsi"), "Arial")
    fonts.set(qn("w:eastAsia"), "微软雅黑" if heading else "宋体")


def _configure(document: Any) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2)
    section.left_margin = section.right_margin = Cm(2)
    for name, size in (("Normal", 11), ("Title", 22), ("Heading 1", 14), ("Heading 2", 12), ("Caption", 10)):
        style = document.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        rpr = style.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.insert(0, fonts)
        for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn("w:" + attr), None)
        fonts.set(qn("w:ascii"), "Arial")
        fonts.set(qn("w:hAnsi"), "Arial")
        fonts.set(qn("w:eastAsia"), "宋体" if name in ("Normal", "Caption") else "微软雅黑")
        # Word's built-in title/heading themes must not introduce decorative rules.
        ppr = style.element.find(qn("w:pPr"))
        if ppr is not None:
            for border in list(ppr.findall(qn("w:pBdr"))):
                ppr.remove(border)
        fmt = style.paragraph_format
        fmt.line_spacing = 1.2
        fmt.space_after = Pt(6)
        if name.startswith("Heading"):
            fmt.space_before = Pt(12)
            fmt.keep_with_next = True
    document.styles["Title"].paragraph_format.space_after = Pt(14)
    document.core_properties.title = "空间结构有限元分析报告"
    document.core_properties.subject = "空间桁架和空间刚架梁单元静力分析"
    document.core_properties.author = "Space Structure Agent"


def _paragraph(document: Any, text: Any, *, bold: bool = False) -> Any:
    p = document.add_paragraph()
    _font(p.add_run(str(text)), bold=bold)
    return p


def add_report_link(paragraph: Any, target: str, label: str) -> None:
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import RGBColor

    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(target, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = paragraph.add_run(label)
    _font(run)
    run.font.color.rgb = RGBColor.from_string("245580")
    run.font.underline = True
    link.append(run._r)
    paragraph._p.append(link)


def _heading(document: Any, text: str, level: int = 1) -> Any:
    p = document.add_heading(text, level)
    for run in p.runs:
        _font(run, 14 if level == 1 else 12, bold=True, heading=True)
    return p


def _table(document: Any, headers: list[str], rows: list[list[Any]], widths: list[float] | None = None) -> None:
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    if not rows:
        _paragraph(document, "无。")
        return
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = widths or [17 / len(headers)] * len(headers)
    for col, width in zip(table.columns, widths):
        col.width = Cm(width)
    properties = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement("w:" + edge)
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:color"), "D9D9D9")
        borders.append(border)
    properties.append(borders)
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(repeat)
    for row_index, values in enumerate([headers, *rows]):
        row = table.rows[0] if row_index == 0 else table.add_row()
        # Keep an ordinary data record on a single page without fixing its height.
        no_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(no_split)
        for column, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for side in ("top", "left", "bottom", "right"):
                margin = OxmlElement("w:" + side)
                margin.set(qn("w:w"), "70" if side in ("top", "bottom") else "85")
                margin.set(qn("w:type"), "dxa")
                margins.append(margin)
            tcpr.append(margins)
            if row_index == 0:
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "DCEAF7")
                tcpr.append(shade)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            if row_index == 0 or (len(rows) <= 4 and row_index < len(rows)):
                p.paragraph_format.keep_with_next = True
            text = _vector(value) if isinstance(value, (list, tuple)) else _number(value)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if len(text) > 24 else WD_ALIGN_PARAGRAPH.CENTER
            _font(p.add_run(text), 9.5 if len(headers) >= 7 else 10, bold=row_index == 0)
    # A small, explicit gap prevents the following paragraph hugging the table.
    gap = document.add_paragraph()
    gap.paragraph_format.space_after = Pt(1)
    gap.paragraph_format.space_before = Pt(0)
    gap.paragraph_format.line_spacing = 0.2
    _font(gap.add_run(""), 2)


def _describe_model(document: Any, model: dict, state: dict) -> None:
    frame = model.get("structure_type") == "space_frame"
    _heading(document, "模型与分析方法")
    if frame:
        _paragraph(document, "空间刚架采用三维 Euler–Bernoulli 梁单元。每节点有三个平移和三个转角自由度，考虑轴向变形、扭转及绕两个局部轴的弯曲，不计剪切变形。")
    elif model.get("structure_type") == "space_truss":
        _paragraph(document, "空间桁架采用三维杆单元。每节点有三个平移自由度，杆件只承受轴向力，节点为理想铰接。")
    else:
        _paragraph(document, "结构类型尚未确定，未建立可供校核的空间桁架或空间刚架梁单元模型。")
    _paragraph(document, "分析采用线弹性、小位移、静力假设及零位移支座约束。单位为 m、N、Pa、rad；线荷载为 N/m，弯矩与扭矩为 N·m。未进行承载力、屈曲或设计规范验算。")
    if frame:
        _paragraph(document, "分布荷载在指定杆段内线性变化，支持均布、三角形、梯形及局部分布。生成的梁单元代码按形函数积分形成一致节点荷载，再恢复真实分布荷载下的沿程截面内力。局部 x 轴沿 i 端指向 j 端；局部 y 轴由 orientation 投影确定，局部 z 轴按右手规则确定。")
    _paragraph(document, f"节点数 {len(_items(model.get('nodes')))}，构件数 {len(_items(model.get('members')))}。单元刚度、坐标变换、荷载等效、整体组装、边界处理和内力恢复由本次大模型生成的 Python 源码完成；自由线性方程调用宿主本机 SciPy/SuperLU 接口，执行状态另列。")
    if state.get("user_input"):
        _heading(document, "原始分析描述", 2)
        _paragraph(document, state["user_input"])
    _heading(document, "节点坐标", 2)
    _table(document, ["节点", "x / m", "y / m", "z / m"],
           [[n.get(k) for k in ("id", "x", "y", "z")] for n in _items(model.get("nodes")) if isinstance(n, Mapping)], [2, 5, 5, 5])
    _heading(document, "杆件连接与局部轴", 2)
    rows = [[m.get("id"), f"{m.get('node_i')} → {m.get('node_j')}", m.get("material"), m.get("section"), _vector(m.get("orientation")) if frame else "不适用"]
            for m in _items(model.get("members")) if isinstance(m, Mapping)]
    _table(document, ["构件", "i → j", "材料", "截面", "局部 y 参考向量"], rows, [1.5, 2, 3.2, 3.2, 7.1])
    _heading(document, "材料参数", 2)
    materials = model.get("materials") or {}
    if isinstance(materials, Mapping):
        _table(document, ["材料", "E / Pa", "G / Pa", "ν"], [[name, m.get("E"), m.get("G"), m.get("nu")] for name, m in materials.items() if isinstance(m, Mapping)], [5, 4, 4, 4])
    _heading(document, "截面参数", 2)
    sections = model.get("sections") or {}
    if isinstance(sections, Mapping):
        headers = ["截面", "A / m²", "Iy / m⁴", "Iz / m⁴", "J / m⁴"] if frame else ["截面", "A / m²"]
        fields = ("A", "Iy", "Iz", "J") if frame else ("A",)
        _table(document, headers, [[name, *[s.get(k) for k in fields]] for name, s in sections.items() if isinstance(s, Mapping)], [4.2, 3.2, 3.2, 3.2, 3.2] if frame else [7, 10])
    _heading(document, "支座约束", 2)
    _table(document, ["节点", "零位移约束自由度"], [[s.get("node_id"), ", ".join(str(x) for x in _items(s.get("constraints")))] for s in _items(model.get("supports")) if isinstance(s, Mapping)], [2, 15])
    for note in _items(state.get("notes")):
        _paragraph(document, f"解析说明：{note}")


def _describe_loads(document: Any, model: dict) -> None:
    frame = model.get("structure_type") == "space_frame"
    _heading(document, "荷载定义")
    _heading(document, "节点集中荷载", 2)
    fields = ("fx", "fy", "fz", "mx", "my", "mz") if frame else ("fx", "fy", "fz")
    headers = ["节点", "Fx / N", "Fy / N", "Fz / N"] + (["Mx / N·m", "My / N·m", "Mz / N·m"] if frame else [])
    _table(document, headers, [[load.get("node_id"), *[load.get(k) for k in fields]] for load in _items(model.get("loads")) if isinstance(load, Mapping)], [1.4] + [2.6] * 6 if frame else [2, 5, 5, 5])
    _heading(document, "梁单元分布荷载", 2)
    _paragraph(document, "位置为从构件 i 端量起的杆长比例 s/L。q 起点和 q 终点分别为受载区间两端的 [qx, qy, qz] 分量，单位 N/m；分量随区间位置线性变化。global 为全局轴，local 为构件局部轴。")
    rows = [[load.get("member_id"), load.get("coordinate_system"), f"{_number(load.get('start'))} ～ {_number(load.get('end'))}", _vector(load.get("q_start")), _vector(load.get("q_end"))]
            for load in _items(model.get("distributed_loads")) if isinstance(load, Mapping)]
    _table(document, ["构件", "坐标系", "s/L 区间", "q 起点 / N/m", "q 终点 / N/m"], rows, [1.4, 2, 2.5, 5.55, 5.55])


def _nodal_records(result: dict, key: str) -> list[list[Any]]:
    ids, labels, values = result.get("node_ids"), result.get("dof_labels"), result.get(key)
    if not all(isinstance(x, list) for x in (ids, labels, values)) or not labels or len(values) != len(ids) * len(labels):
        return []
    width = len(labels)
    return [[node_id, *values[i * width:(i + 1) * width]] for i, node_id in enumerate(ids)]


def _describe_results(document: Any, model: dict, result: dict) -> None:
    _heading(document, "已通过校核的计算结果")
    _paragraph(document, "以下结果采用全局节点自由度顺序。平移单位 m，转角单位 rad；反力方向与对应全局自由度正向一致。表中数值为显示精度舍入，完整数值保留在 result.json。")
    _heading(document, "节点位移", 2)
    displacements = _nodal_records(result, "u")
    _table(document, ["节点", "ux / m", "uy / m", "uz / m"], [row[:4] for row in displacements], [2, 5, 5, 5])
    frame = model.get("structure_type") == "space_frame"
    if frame:
        _table(document, ["节点", "rx / rad", "ry / rad", "rz / rad"], [[row[0], *row[4:7]] for row in displacements if len(row) == 7], [2, 5, 5, 5])
    _heading(document, "支座反力", 2)
    support_ids = {s.get("node_id") for s in _items(model.get("supports")) if isinstance(s, Mapping)}
    reactions = [row for row in _nodal_records(result, "reactions") if row[0] in support_ids]
    _table(document, ["节点", "Rx / N", "Ry / N", "Rz / N"], [row[:4] for row in reactions], [2, 5, 5, 5])
    if frame:
        _table(document, ["节点", "RMx / N·m", "RMy / N·m", "RMz / N·m"], [[row[0], *row[4:7]] for row in reactions if len(row) == 7], [2, 5, 5, 5])
    _heading(document, "构件内力", 2)
    elements = [e for e in _items(result.get("elements")) if isinstance(e, Mapping)]
    if not frame:
        _paragraph(document, "轴力正号表示受拉，负号表示受压。")
        _table(document, ["构件", "轴力 N / N"], [[e.get("member_id"), e.get("axial_force")] for e in elements], [4, 13])
        return
    _paragraph(document, "杆端力按局部自由度顺序列出，表示节点对单元的广义端力。其 i 端正号与左段截面内力相反，j 端与截面内力同号。截面正号约定为 +local x 切面对左段的作用。T 为绕局部 x 轴的扭矩。")
    rows = []
    for e in elements:
        q = e.get("end_forces_local")
        if isinstance(q, list) and len(q) == 12:
            rows.extend([[e.get("member_id"), "i", *q[:6]], [e.get("member_id"), "j", *q[6:]]])
    _table(document, ["构件", "端", "N / N", "Vy / N", "Vz / N", "T / N·m", "My / N·m", "Mz / N·m"], rows, [1.1, .7, 2.5, 2.5, 2.5, 2.5, 2.6, 2.6])
    _heading(document, "弯矩与剪力采样极值", 2)
    _paragraph(document, "极值在生成代码返回的截面采样点中选取。x 从 i 端沿局部 x 轴量起，单位 m；采样极值可能与采样点之间的精确极值存在差异。表中保留符号及其位置，未作插值或新增内力计算。")
    extremes = []
    for e in elements:
        samples = e.get("section_forces")
        if not isinstance(samples, Mapping):
            continue
        xs = samples.get("x")
        if not isinstance(xs, list) or not xs:
            continue
        for component in ("My", "Mz", "Vy", "Vz"):
            values = samples.get(component)
            if not isinstance(values, list) or len(values) != len(xs) or not values or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                continue
            low, high = min(range(len(values)), key=values.__getitem__), max(range(len(values)), key=values.__getitem__)
            unit = "N·m" if component.startswith("M") else "N"
            extremes.append([e.get("member_id"), f"{component} / {unit}", values[low], xs[low], values[high], xs[high]])
    if extremes:
        _table(document, ["构件", "分量及单位", "采样最小值", "x / m", "采样最大值", "x / m"], extremes, [1.3, 3.5, 3.2, 2.9, 3.2, 2.9])
    else:
        _paragraph(document, "本次结果未提供截面内力采样数组，未生成沿程极值；杆端力见上表。")


def _describe_verification(document: Any, verification: dict, state: dict) -> None:
    _heading(document, "程序校核与诊断")
    _paragraph(document, "校核结论由确定性程序给出。通过表示本次返回数据的边界条件、方程、内力及平衡等检查满足要求；内部一致性不等于单元理论已获独立证明，也不代表结构承载力满足规范。")
    errors = _items(verification.get("errors"))
    if not errors and state.get("fatal_error"):
        errors = [state["fatal_error"]]
    for error in errors:
        _paragraph(document, f"诊断：{error}")
    checks = verification.get("checks")
    if isinstance(checks, Mapping) and checks:
        _table(document, ["检查项目", "结果"], [[_CHECK_NAMES.get(key, key), value] for key, value in checks.items()], [13, 4])
    metrics = verification.get("metrics")
    if isinstance(metrics, Mapping) and metrics:
        rows = []
        for key, value in metrics.items():
            if value is None or isinstance(value, (int, float, str)):
                rows.append([_METRIC_NAMES.get(key, key), value])
            elif isinstance(value, list) and len(value) <= 6 and all(isinstance(v, (int, float)) or v is None for v in value):
                rows.append([_METRIC_NAMES.get(key, key), _vector(value)])
        _table(document, ["校核指标", "数值"], rows, [10, 7])


def _describe_method(document: Any, state: dict) -> None:
    entries = [("求解规划", "plan", {
        "summary": "规划概述", "steps": "计算步骤", "dof_order": "自由度顺序",
        "checks": "计划检查", "assumptions": "分析假设", "description": "说明"}),
        ("理论与符号说明", "derivation", {
        "element_formulation": "单元形式", "coordinate_transform": "坐标变换",
        "assembly": "组装", "boundary_and_solution": "边界与求解",
        "force_recovery": "内力恢复", "sign_conventions": "符号约定", "description": "说明"})]
    for title, key, names in entries:
        content = state.get(key)
        if not isinstance(content, Mapping) or not content:
            continue
        _heading(document, title)
        for name, label in names.items():
            value = content.get(name)
            if isinstance(value, str) and value.strip():
                _paragraph(document, f"{label}：{value.strip()}")
            elif isinstance(value, list):
                texts = [str(v).strip() for v in value if isinstance(v, (str, int, float)) and str(v).strip()]
                if texts:
                    _paragraph(document, f"{label}：" + "；".join(texts))


def _add_figures(document: Any, figures: dict, directory: Path, passed: bool) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.image.image import Image
    from docx.shared import Cm

    specs = [
        ("force_diagram", "受力示意图", "箭头表示输入的节点力和真实分布力的方向。节点力矩及各荷载数值以荷载表为准。"),
        ("deformation", "放大节点位移图", "图中连线为放大节点位移后的网格，仅表示节点位移连线；不代表梁内连续挠曲线。"),
        ("moment_diagram", "弯矩图", "弯矩图采用生成代码返回的 My 和 Mz 沿程截面采样值，单位 N·m。构件及分量见各子图标识。"),
        ("shear_diagram", "剪力图", "剪力图采用生成代码返回的 Vy 和 Vz 沿程截面采样值，单位 N。"),
        ("axial_diagram", "轴力图", "轴力来自生成代码返回的截面采样值或桁架轴力，单位 N；正值表示受拉。"),
        ("torsion_diagram", "扭矩图", "扭矩图采用生成代码返回的 T 沿程截面采样值，单位 N·m。"),
    ]
    count = 0
    for key, title, note in specs:
        if key != "force_diagram" and not passed:
            continue
        values = figures.get(key)
        paths = values if isinstance(values, (list, tuple)) else [values]
        existing = []
        for value in paths:
            if isinstance(value, (str, Path)):
                path = Path(value)
                if not path.is_absolute():
                    path = directory / path
                if path.is_file():
                    existing.append(path)
        if not existing:
            continue
        _heading(document, title)
        _paragraph(document, note).paragraph_format.keep_with_next = True
        for index, path in enumerate(existing, 1):
            count += 1
            caption = f"图 {count} {title}" + (f" 第 {index} 张 共 {len(existing)} 张" if len(existing) > 1 else "")
            p = document.add_paragraph(style="Caption")
            p.paragraph_format.keep_with_next = True
            _font(p.add_run(caption), 10)
            image = Image.from_file(str(path))
            ratio = min(Cm(17) / image.width, Cm(16) / image.height)
            p = document.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            picture = p.add_run().add_picture(str(path), width=int(image.width * ratio), height=int(image.height * ratio))
            picture._inline.docPr.set("descr", caption + "。" + note)


def write_word_report(state: dict, narrative: str = "", figures: dict | None = None) -> str:
    """Write ``run_dir/report.docx`` and return its absolute path.

    Figure values may be a path or a list of paths. Result plots and numeric
    response tables are included only when verification explicitly passed.
    Failure reports remain writable even if the solver returned malformed data.
    """
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("输出 Word 报告需要 python-docx，请先运行 pip install -r requirements.txt。") from exc
    from .reporting import _linear_solver_rows

    directory = Path(state["run_dir"]).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    model = state.get("model")
    model = dict(model) if isinstance(model, Mapping) else {}
    verification = state.get("verification")
    verification = dict(verification) if isinstance(verification, Mapping) else {"passed": False, "errors": [state.get("fatal_error") or "尚未完成校核"]}
    execution = state.get("execution") or {}
    result = execution.get("result") if isinstance(execution, Mapping) else None
    passed = verification.get("passed") is True and isinstance(result, Mapping) and bool(result)
    document = Document()
    _configure(document)
    subject = "空间刚架梁单元" if model.get("structure_type") == "space_frame" else "空间桁架" if model.get("structure_type") == "space_truss" else "空间结构"
    title = document.add_paragraph(f"{subject}有限元分析报告", style="Title")
    for run in title.runs:
        _font(run, 22, heading=True)
    _paragraph(document, "本报告记录模型、荷载、生成代码的计算结果与程序校核结论，供复查本次空间结构静力分析。")
    _heading(document, "分析结论")
    _paragraph(document, "最终状态：校核通过。本次数值结果通过已执行的程序一致性检查。" if passed else
               "最终状态：未通过校核或分析未完成。本报告仅记录模型与失败诊断，不发布已验证的位移、反力或构件内力数值。", bold=True)
    _paragraph(document, f"计算尝试次数：{state.get('attempt', 0)}。有限元建模与恢复来源：本次大模型生成的 Python 代码；线性方程由宿主本机接口处理。")
    viewer = state.get("fem_viewer")
    if passed and isinstance(viewer, Mapping):
        _heading(document, "有限元三维结果")
        target = viewer.get("html")
        if viewer.get("status") == "completed" and target == "fem_viewer.html" and (directory / target).is_file():
            add_report_link(document.add_paragraph(), target, "打开有限元三维结果")
            _paragraph(document, "在桌面 Word 中按住 Ctrl 并单击链接，也可以用浏览器打开报告同目录的 fem_viewer.html。"
                       "点选节点可查看位移和支座反力，点选杆件可查看内力沿程曲线。分享时将 Word 和 HTML 放在同一个文件夹里。")
        else:
            reason = " ".join(str(viewer.get("error") or "网页文件未生成。").split())[:350]
            _paragraph(document, f"有限元三维网页生成失败。{reason}")
    _heading(document, "本机线性求解记录")
    _table(document, ["项目", "宿主记录"], _linear_solver_rows(execution), [5, 12])
    _describe_model(document, model, state)
    _describe_loads(document, model)
    if passed:
        _describe_results(document, model, dict(result))
    if figures:
        _add_figures(document, figures, directory, passed)
    _describe_method(document, state)
    # A failed execution must not promote model-generated narrative into a
    # numerical conclusion, even if the caller supplied an optimistic narrative.
    if passed and narrative.strip():
        _heading(document, "模型生成的补充说明")
        for line in narrative.splitlines():
            text = line.strip().lstrip("#").strip()
            if text and not text.startswith(("```", "|")):
                _paragraph(document, text)
    _describe_verification(document, verification, state)
    _heading(document, "计算记录与源码")
    if state.get("attempt_dir"):
        source = Path(state["attempt_dir"]).name + "/generated_solver.py"
        _paragraph(document, f"本次有限元源码：{source}")
    _paragraph(document, "完整计算资料与本报告位于同一文件夹。各轮 attempt 目录保留模型、生成源码、执行输出、完整结果与校核记录。")
    rows = [[a.get("attempt"), "通过" if a.get("passed") is True else "失败", a.get("directory")]
            for a in _items(state.get("history")) if isinstance(a, Mapping)]
    if rows:
        if len(rows) <= 3:
            _paragraph(document, "计算尝试：" + "；".join(f"第 {row[0]} 次{row[1]}，记录 {row[2]}" for row in rows) + "。")
        else:
            _table(document, ["尝试", "校核", "记录目录"], rows, [1.5, 2.5, 13])
    path = directory / "report.docx"
    document.save(str(path))
    return str(path)


__all__ = ["add_report_link", "write_word_report"]
