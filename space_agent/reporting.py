"""Deterministic artifacts and tables; this module contains no FEM solver."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
from typing import Any, Callable

import numpy as np


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def create_run_dir(output_dir: Path) -> Path:
    base = Path(output_dir).expanduser().resolve() / ("analysis_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    path = base
    suffix = 1
    while True:
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            suffix += 1
            path = base.with_name(f"{base.name}_{suffix:02d}")


def _cell(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.8g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(_cell(x) for x in row) + " |" for row in rows),
    ])


def _linear_solver_rows(execution: Any) -> list[list[Any]]:
    """Format host-recorded solver facts, without inferring that a solve ran."""
    supplied = execution.get("linear_solver") if isinstance(execution, Mapping) else None
    metadata = supplied if isinstance(supplied, Mapping) else {}
    status = {"used": "已调用本机 SuperLU", "not_required": "全约束，无需调用", "failed": "失败，未获得有效求解结论"}
    binding = {"verified": "已核对原自由子系统及返回解", "not_applicable": "不适用（非结构输入）"}
    version = metadata.get("superlu_version")
    if version is None:
        version = "SciPy 未暴露原生版本，不作推断" if metadata.get("version_status") == "not_exposed_by_scipy" else "未记录"
    return [
        ["本机方程求解状态", status.get(metadata.get("status"), "未记录，不能确认已调用")],
        ["求解器", metadata.get("name") or "未记录"],
        ["调用接口", metadata.get("interface") or "未记录"],
        ["SciPy 发行版版本", metadata.get("scipy_version") or "未记录"],
        ["SuperLU 原生版本", version],
        ["实际接口调用次数", metadata.get("call_count", "未记录")],
        ["调用与结果绑定", "已确认全约束，无自由子系统" if metadata.get("status") == "not_required"
         else binding.get(metadata.get("binding_status"), "未完成或未记录")],
    ]


def plot_structure(model: dict, result: dict, output: Path) -> str | None:
    """Draw given coordinates/displacements without calculating a structural response."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator

        nodes = sorted(model["nodes"], key=lambda n: n["id"])
        xyz = np.array([[n["x"], n["y"], n["z"]] for n in nodes], dtype=float)
        index = {n["id"]: i for i, n in enumerate(nodes)}
        width = len(result["dof_labels"])
        displacement = np.asarray(result["u"], dtype=float).reshape(len(nodes), width)[:, :3]
        extent = max(float(np.linalg.norm(np.ptp(xyz, axis=0))), 1e-12)
        max_u = float(np.max(np.linalg.norm(displacement, axis=1)))
        scale = min(1000.0, 0.12 * extent / max_u) if max_u > 0 else 1.0
        deformed = xyz + scale * displacement
        fig = plt.figure(figsize=(9, 7))
        try:
            ax = fig.add_subplot(111, projection="3d")
            for member in model["members"]:
                ids = [index[member["node_i"]], index[member["node_j"]]]
                ax.plot(*xyz[ids].T, color="#929BA5", linestyle="--", linewidth=1)
                ax.plot(*deformed[ids].T, color="#145DA0", linewidth=1.6)
            for node, p in zip(nodes, xyz):
                ax.text(*p, str(node["id"]), fontsize=8)
            ax.scatter(*xyz.T, color="#263238", s=14)
            supported = [index[s["node_id"]] for s in model["supports"]]
            if supported:
                ax.scatter(*xyz[supported].T, marker="^", color="#B45309", s=45)
            force_loads = [load for load in model["loads"] if any(load.get(k, 0) for k in ("fx", "fy", "fz"))]
            max_force = max((np.linalg.norm([load.get(k, 0) for k in ("fx", "fy", "fz")]) for load in force_loads), default=0)
            for load in force_loads:
                force = np.array([load.get(k, 0) for k in ("fx", "fy", "fz")])
                arrow = force * (0.15 * extent / max_force)
                ax.quiver(*xyz[index[load["node_id"]]], *arrow, color="#C0392B", arrow_length_ratio=0.2)
            ax.set(xlabel="X / m", ylabel="Y / m", zlabel="Z / m", title=f"Original / displaced nodes (scale {scale:.3g}x)")
            combined = np.vstack([xyz, deformed])
            center = (np.max(combined, axis=0) + np.min(combined, axis=0)) / 2
            half_range = max(float(np.max(np.ptp(combined, axis=0))) * 0.62, extent * 0.15)
            for axis_index, set_limit in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
                set_limit(center[axis_index] - half_range, center[axis_index] + half_range)
            ax.set_box_aspect((1, 1, 1))
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_major_locator(MaxNLocator(nbins=4))
            ax.legend(handles=[
                Line2D([0], [0], color="#929BA5", linestyle="--", label="Original members"),
                Line2D([0], [0], color="#145DA0", label="Displaced node chords"),
                Line2D([0], [0], color="#C0392B", label="Applied nodal forces"),
                Line2D([0], [0], marker="^", linestyle="", color="#B45309", label="Supports"),
            ], loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
            fig.tight_layout()
            fig.savefig(output, dpi=180)
        finally:
            plt.close(fig)
        return output.name
    except Exception:
        return None


def _write_markdown_report(state: dict, narrative: str = "") -> str:
    directory = Path(state["run_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    model = state.get("model") or {}
    verification = state.get("verification") or {"passed": False, "errors": [state.get("fatal_error", "尚未完成校核")]}
    passed = verification.get("passed") is True
    result = (state.get("execution") or {}).get("result") or {}
    lines = [
        "# 空间结构有限元分析报告", "",
        f"**最终状态：{'校核通过' if passed else '未通过校核，结果不可作为已验证结论'}**", "",
        f"计算尝试次数：{state.get('attempt', 0)}；有限元建模与恢复来源：本次大模型生成的 Python 代码；线性方程由宿主本机接口处理，实际执行状态见下表。", "",
        "## 本机线性求解记录", "", _table(["项目", "宿主记录"], _linear_solver_rows(state.get("execution"))), "",
        "## 原始问题", "", state.get("user_input", ""), "",
        "## 模型与分析范围", "",
        f"结构类型：{model.get('structure_type', '未确定')}。单位采用 m、N、Pa、rad。", "",
        "线弹性、小位移；空间桁架仅承受轴向变形；空间刚架采用 Euler–Bernoulli 梁单元，考虑轴向、扭转及双向弯曲。支座为零位移约束，支持节点荷载与梁上的均布、线性变化区段分布荷载。", "",
    ]
    if model.get("nodes"):
        lines += [_table(["节点", "x / m", "y / m", "z / m"], [[n["id"], n["x"], n["y"], n["z"]] for n in model["nodes"]]), ""]
    if model.get("members"):
        lines += [_table(["构件", "i → j", "材料", "截面", "局部 y 参考向量"], [[m["id"], f"{m['node_i']} → {m['node_j']}", m["material"], m["section"], m.get("orientation", "—")] for m in model["members"]]), ""]
    for title, key in [("材料", "materials"), ("截面", "sections"), ("支座", "supports"), ("节点荷载", "loads"), ("梁分布荷载", "distributed_loads")]:
        lines += [f"### {title}", "", "```json", json.dumps(model.get(key, {}), ensure_ascii=False, indent=2), "```", ""]
    if state.get("notes"):
        lines += ["### 解析说明", "", *[f"- {note}" for note in state["notes"]], ""]
    for title, key in [("求解规划", "plan"), ("理论推导", "derivation")]:
        lines += [f"## {title}", "", "```json", json.dumps(state.get(key, {}), ensure_ascii=False, indent=2), "```", ""]
    lines += ["## 程序校核", "", "校核结论由程序确定，大模型的解释不会修改该结论。", ""]
    if verification.get("errors"):
        lines += [*[f"- {error}" for error in verification["errors"]], ""]
    lines += [_table(["检查", "结果"], [[k, v] for k, v in verification.get("checks", {}).items()]), ""]
    if verification.get("metrics"):
        lines += ["```json", json.dumps(verification["metrics"], ensure_ascii=False, indent=2), "```", ""]
    # Invalid result dictionaries must never prevent producing a failure report.
    if passed and result:
        labels = result["dof_labels"]
        ids = result["node_ids"]
        u = np.asarray(result["u"]).reshape(len(ids), len(labels))
        reactions = np.asarray(result["reactions"]).reshape(len(ids), len(labels))
        lines += ["## 位移结果", "", _table(["节点", *labels[:3]], [[node_id, *row[:3]] for node_id, row in zip(ids, u)]), ""]
        if len(labels) == 6:
            lines += [_table(["节点", *labels[3:]], [[node_id, *row[3:]] for node_id, row in zip(ids, u)]), ""]
        support_ids = {s["node_id"] for s in model["supports"]}
        lines += ["## 支座反力", "", _table(["节点", "Fx / N", "Fy / N", "Fz / N"], [[node_id, *row[:3]] for node_id, row in zip(ids, reactions) if node_id in support_ids]), ""]
        if len(labels) == 6:
            lines += [_table(["节点", "Mx / N·m", "My / N·m", "Mz / N·m"], [[node_id, *row[3:]] for node_id, row in zip(ids, reactions) if node_id in support_ids]), ""]
        lines += ["## 构件内力", ""]
        if model["structure_type"] == "space_truss":
            lines += [_table(["构件", "轴力 / N（正拉负压）"], [[e["member_id"], e["axial_force"]] for e in result["elements"]]), ""]
        else:
            for element in result["elements"]:
                q = element["end_forces_local"]
                lines += [f"### 构件 {element['member_id']} 局部杆端力", "", _table(["端", "N", "Vy", "Vz"], [["i", *q[:3]], ["j", *q[6:9]]]), "", _table(["端", "Mx", "My", "Mz"], [["i", *q[3:6]], ["j", *q[9:12]]]), ""]
        image_name = plot_structure(model, result, directory / "structure.png")
        if image_name:
            lines += ["## 结构与放大节点位移图", "", f"![结构与放大节点位移图]({image_name})", "", "蓝线按放大后的节点坐标连线；它表示节点位移后的网格，不代表梁内连续挠曲线。红色箭头仅表示节点力，节点力矩见荷载表。", ""]
    if narrative:
        lines += ["## 模型生成的分析说明", "", narrative, ""]
    if state.get("code") and state.get("attempt_dir"):
        source_folder = Path(state["attempt_dir"]).name
        source_path = directory / source_folder / "generated_solver.py"
        if source_path.is_file():
            lines += ["## 本次生成的有限元源码", "", f"[查看完整 Python 源码]({source_folder}/generated_solver.py)", ""]
    lines += ["## 计算记录", "", "每次尝试的模型、生成源码、执行输出与校核记录均保存在对应 attempt 目录；失败记录会保留。", ""]
    for attempt in state.get("history", []):
        lines.append(f"- 第 {attempt['attempt']} 次：{'通过' if attempt['passed'] else '失败'}；目录 `{attempt['directory']}`。")
    lines += ["", "校核能发现矩阵、边界、平衡和结果一致性问题；所有单元刚度来自同一次模型生成，内部一致性并不等于单元理论已获独立证明。", ""]
    path = directory / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    save_json(directory / "verification.json", verification)
    return str(path)


def write_offline_viewer(directory: Path, *, filename: str, title: str, data_global: str,
                         data: dict, source: str) -> str:
    """Package generated markup, style and script with local data and Three.js."""
    page = json.loads(source)
    fields = {"html", "css", "javascript"}
    if not isinstance(page, dict) or set(page) != fields or any(
            not isinstance(page[key], str) or not page[key].strip() for key in fields):
        raise ValueError("交互网页回复必须包含有效的 html、css 和 javascript 文本")
    if (re.search(r"<\s*/?\s*(?:html|head|body|script|style|iframe|frame|object|embed|link|meta|base|form)\b",
                  page["html"], re.IGNORECASE)
            or re.search(r"</style\b", page["css"], re.IGNORECASE)
            or re.search(r"</script\b", page["javascript"], re.IGNORECASE)):
        raise ValueError("交互网页回复含独立文档标签或非法嵌入标签")

    assets = Path(__file__).parent / "assets"
    bundle = (assets / "three-viewer.bundle.js").read_text(encoding="utf-8")
    license_text = (assets / "three.LICENSE.txt").read_text(encoding="utf-8")
    data_json = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    policy = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
              "img-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'")
    viewer = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
              f'<meta name="viewport" content="width=device-width, initial-scale=1">'
              f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
              f'<style>{page["css"]}</style></head><body>{page["html"]}'
              f'<script>window.{data_global}={data_json};</script>'
              f'<script>{bundle}</script><script>{page["javascript"]}</script></body></html>')
    safe_title = escape(title, quote=True)
    document = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width, initial-scale=1">'
                f'<meta http-equiv="Content-Security-Policy" content="{policy}; frame-src about:">'
                f'<title>{safe_title}</title>'
                '<style>html,body{margin:0;height:100%}iframe{display:block;width:100%;height:100%;border:0}</style>'
                f'</head><body><iframe title="{safe_title}" sandbox="allow-scripts" '
                f'srcdoc="{escape(viewer, quote=True)}"></iframe>'
                f'<script type="text/plain" id="three-license">{license_text}</script></body></html>')
    (directory / filename).write_text(document, encoding="utf-8")
    return filename


def build_fem_viewer_data(model: dict, result: dict) -> dict:
    """Join verified results to physical node and member IDs for display."""
    labels = result["dof_labels"]
    node_ids = result["node_ids"]
    shape = len(node_ids), len(labels)
    displacements = np.asarray(result["u"]).reshape(shape).tolist()
    reactions = np.asarray(result["reactions"]).reshape(shape).tolist()
    nodal_results = dict(zip(node_ids, zip(displacements, reactions)))
    reaction_labels = ("fx", "fy", "fz", "mx", "my", "mz")[:len(labels)]
    nodes = []
    for node in model["nodes"]:
        displacement, reaction = nodal_results[node["id"]]
        nodes.append({**node, "displacement": dict(zip(labels, displacement)),
                      "reaction": dict(zip(reaction_labels, reaction))})

    positions = {node["id"]: (node["x"], node["y"], node["z"]) for node in nodes}
    elements = {element["member_id"]: element for element in result["elements"]}
    structure_type = model["structure_type"]
    members = []
    for member in model["members"]:
        element = elements[member["id"]]
        entry = {key: member[key] for key in ("id", "node_i", "node_j")}
        if structure_type == "space_truss":
            length = float(np.linalg.norm(np.subtract(positions[member["node_j"]], positions[member["node_i"]])))
            axial_force = element["axial_force"]
            entry["section_forces"] = {"x": [0.0, length], "N": [axial_force, axial_force]}
        else:
            entry["section_forces"] = element["section_forces"]
            entry["local_axes"] = [row[:3] for row in element["transformation"][:3]]
        members.append(entry)
    return {"structure_type": structure_type, "nodes": nodes, "members": members,
            "supports": model["supports"], "loads": model["loads"],
            "distributed_loads": model.get("distributed_loads", [])}


def generate_fem_viewer(state: dict, generate: Callable[[dict], str]) -> dict:
    """Generate the viewer after validation, independently of the analysis status."""
    if not state.get("verification", {}).get("passed"):
        return {"status": "skipped"}
    directory = Path(state["run_dir"])
    response_path = directory / "fem_viewer_response.txt"
    try:
        data = build_fem_viewer_data(state["model"], state["execution"]["result"])
        source = generate({"structure_type": data["structure_type"], "node_count": len(data["nodes"]),
                           "member_count": len(data["members"])})
        response_path.write_text(source, encoding="utf-8")
        filename = write_offline_viewer(directory, filename="fem_viewer.html", title="有限元三维结果",
                                        data_global="FEM_VIEWER_DATA", data=data, source=source)
        return {"status": "completed", "html": filename}
    except Exception as exc:
        partial = getattr(exc, "response_text", None)
        if partial:
            try:
                response_path.write_text(partial, encoding="utf-8")
            except OSError:
                pass
        return {"status": "failed", "error": str(exc)}


def write_report(state: dict, narrative: str = "") -> str:
    """Publish Word as the primary report; keep Markdown as a readable log."""
    from .figures import plot_force_diagram
    from .word_report import write_word_report

    markdown = Path(_write_markdown_report(state, narrative))
    figures = {}
    if state.get("verification", {}).get("passed") is True:
        model = state.get("model") or {}
        figures["force_diagram"] = plot_force_diagram(model, markdown.parent / "force_diagram.png")
        deformation = markdown.parent / "structure.png"
        if deformation.is_file():
            figures["deformation"] = deformation
        additions = ["## 受力示意图", "", f"![受力示意图]({figures['force_diagram'].name})", ""]
        viewer = state.get("fem_viewer") or {}
        if viewer.get("status") == "completed":
            additions += ["## 有限元三维结果", "", f"[打开有限元三维结果]({viewer['html']})", ""]
        elif viewer.get("status") == "failed":
            additions += ["## 有限元三维结果", "", f"网页生成失败。{viewer['error']}", ""]
        with markdown.open("a", encoding="utf-8") as handle:
            handle.write("\n" + "\n".join(additions))
    return write_word_report(state, narrative, figures)
