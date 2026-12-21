"""One factual report dataset for Word/Markdown, with per-iteration evidence links."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

from .reporting import plot_structure, write_offline_viewer
from .word_report import _configure, _describe_results, _font, _heading, _nodal_records, _paragraph, _table, add_report_link


def _final_reanalysis_iteration(result: dict) -> int | None:
    iteration = result.get("final_iteration")
    if iteration is not None:
        return iteration
    selected = result.get("selected_candidate")
    if selected is None:
        return None
    return next((row["iteration"] for row in result.get("history", []) if row["candidate_id"] == selected), None)


def report_rows(result: dict) -> list[list]:
    states = {"not_executed": "未执行", "not_started": "未启动", "passed": "通过", "failed": "失败",
              "incomplete": "未完成", "completed": "执行完成", "converged": "已收敛",
              "started_unconfirmed": "已启动但未确认收敛", "undetermined": "未判定",
              "satisfied": "满足", "exceeded": "超限", "achieved": "达到", "not_achieved": "未达到"}
    rows = [[label, states.get(result.get(key), result.get(key, "未记录"))] for label, key in (
        ("搜索状态", "search_state"), ("最终数值复算", "final_fe_status"),
        ("工程核验实质完成状态", "engineering_status"), ("用户设计约束", "constraints_status"),
        ("减重目标", "weight_status"))] + [["工程核验已调用", "是" if result.get("engineering_called") else "否"],
        ["方案性质", result.get("candidate_label", "尚未形成最终方案")]]
    budget = result.get("budget", {})
    requested = budget.get("iterations_requested", 0)
    completed = budget.get("iterations_completed", 0)
    iteration = _final_reanalysis_iteration(result)
    if iteration is not None:
        source = f"第 {iteration} 轮" if iteration > 0 else "第 0 轮基准结构"
    elif completed == 0:
        source = "无已完成的 MMA 外层迭代"
    else:
        source = "未记录"
    rows.append(["最终复算来源", source])
    if requested > completed:
        last_completed = f"最近完成的是第 {completed} 轮" if completed else "未完成任何一轮 MMA 外层迭代"
        rows.append(["外层迭代进度", f"第 {requested} 轮未完成，{last_completed}"])
    return rows


def write_structure_comparison_preview(data: dict, directory: Path) -> str:
    """Draw the baseline and chosen comparison using the same camera and scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    import numpy as np

    coordinates = {node["id"]: (node["x"], node["y"], node["z"]) for node in data["nodes"]}
    points = np.asarray(list(coordinates.values()), dtype=float)
    low, high = points.min(axis=0), points.max(axis=0)
    center = (high + low) / 2
    spans = high - low
    extent = float(spans.max())
    half_widths = np.maximum(spans * .56, extent * .05)
    segments = {member["id"]: [coordinates[member["node_i"]], coordinates[member["node_j"]]]
                for member in data["members"]}
    cmap = LinearSegmentedColormap.from_list("retained_area", ["#b4532d", "#e6b362", "#225885"])
    norm = Normalize(0., 1., clip=True)
    comparison = data["snapshots"][-1]
    final = comparison["label"].startswith("最终")
    iteration = comparison["iteration"]
    right_title = f"Iteration {iteration}" if iteration is not None else ""
    if final:
        right_title = f"Final reanalysis · {right_title}" if right_title else "Final reanalysis"
    plane = int(np.argmin(spans)) if spans.min() <= extent * 1e-8 else None
    view = {0: (0, 0), 1: (0, -90), 2: (90, -90)}.get(plane, (24, -52))
    baseline = data["snapshots"][0]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), layout="constrained",
                                subplot_kw={"projection": "3d", "proj_type": "ortho"})
    try:
        for ax, snapshot, title in zip(axes, (baseline, comparison), ("Baseline · iteration 0", right_title)):
            retained = [item for item in snapshot["members"] if not item["removed"]]
            ratios = np.asarray([item["area_ratio"] for item in retained])
            removed = [segments[item["id"]] for item in snapshot["members"] if item["removed"]]
            if removed:
                ax.add_collection3d(Line3DCollection(removed, colors="#88939c", linestyles="dashed", linewidths=.65))
            if retained:
                ax.add_collection3d(Line3DCollection([segments[item["id"]] for item in retained],
                                                      colors=cmap(norm(ratios)), linewidths=.45 + .85 * np.sqrt(ratios)))
            ax.view_init(elev=view[0], azim=view[1])
            ax.set_box_aspect(half_widths)
            ax.set(xlim=(center[0] - half_widths[0], center[0] + half_widths[0]),
                   ylim=(center[1] - half_widths[1], center[1] + half_widths[1]),
                   zlim=(center[2] - half_widths[2], center[2] + half_widths[2]),
                   title=title)
            ax.set_axis_off()
        colorbar = figure.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                                   orientation="horizontal", fraction=.05, aspect=32, pad=.02,
                                   ticks=[0, .25, .5, .75, 1])
        colorbar.ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        colorbar.set_label("Retained cross-sectional area")
        if any(item["removed"] for item in comparison["members"]):
            axes[-1].legend(handles=[Line2D([], [], color="#88939c", ls="--", label="Removed member")],
                            loc="lower right", frameon=False, fontsize=9)
        path = directory / "structure_comparison.png"
        figure.savefig(path, dpi=190)
    finally:
        plt.close(figure)
    return path.name


def write_optimization_report(result: dict, directory: Path) -> str:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm
    from docx.oxml import OxmlElement

    rows = report_rows(result)
    budget = result["budget"]
    document = Document()
    _configure(document)
    document.core_properties.title = "杆系结构截面优化报告"
    title = document.add_paragraph("杆系结构截面优化报告", style="Title")
    for run in title.runs:
        _font(run, 22, heading=True)
    _paragraph(document, "本报告汇总基结构法与 MMA 截面优化的最终结构、指标、过程及核验状态。逐轮完整数据保存在计算目录，供按迭代编号复查。")
    _heading(document, "本次结果")
    _table(document, ["项目", "实际状态"], rows, [6, 11])
    _paragraph(document, result.get("termination_reason", result["search_stop_reason"]))
    _paragraph(document, "搜索停止原因与最终核验结果分别记录。预算内未找到合格结果时，本次记录不能作为问题无解的证明。")
    _heading(document, "方法与公式")
    _paragraph(document, "候选杆件集合由初始模型确定，节点位置固定。截面变换、工程指标及伴随灵敏度使用本次 LLM 生成源码；MMA 子问题调用 mmapy；有限元各轮复用同一份已校核源码，线性方程使用本机 SuperLU。")
    for text in ("rₑ = Aₑ / Aₑ₀", "C = Fᵀu = uᵀKu", "U = ½uᵀKu", "dC/drₑ = −uᵀ(∂K/∂rₑ)u"):
        paragraph = document.add_paragraph()
        equation = OxmlElement("m:oMath")
        run, value = OxmlElement("m:r"), OxmlElement("m:t")
        value.text = text
        run.append(value)
        equation.append(run)
        paragraph._p.append(equation)
    _paragraph(document, "上述柔度简式适用于对称刚度、固定荷载和零约束位移。伴随公式及实现的完整推导保存在 derivation.json。")
    _paragraph(document, "本次未进行剪切、扭转强度、屈曲及完整规范验算。有限元一致性和用户限值检查的覆盖范围在各项记录中说明。")
    request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    initial_model = json.loads((directory / "baseline_model.json").read_text(encoding="utf-8"))
    _heading(document, "初始结构与用户条件")
    intro = _paragraph(document, f"用户要求至少减重 {request['reduction_percent']}%，相对于本次初始结构。初始节点 {len(initial_model['nodes'])} 个，候选杆件 {len(initial_model['members'])} 根。")
    intro.paragraph_format.keep_with_next = True
    from .figures import plot_force_diagram
    image = plot_force_diagram(initial_model, directory / "initial_structure.png")
    document.add_picture(str(image), width=Cm(12))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    _paragraph(document, "原始自然语言及完整优化条件分别保存在 input.txt 与 request.json。")
    _heading(document, "初始与候选指标")
    baseline, final = result.get("baseline_metrics", {}), result.get("final_metrics", {})
    labels = {"mass_kg": "质量 kg", "target_mass_kg": "目标质量 kg", "compliance_nm": "柔度 N m",
              "max_displacement_m": "最大节点平移 m", "max_normal_stress_pa": "最大组合正应力 Pa"}
    metric_rows = [[label, baseline.get(key) if baseline.get(key) is not None else "未计算",
                   final.get(key) if final.get(key) is not None else "未计算或未形成最终结果"]
                   for key, label in labels.items()]
    _table(document, ["指标", "初始结构", "最终复算候选"], metric_rows, [7, 5, 5])
    if result.get("engineering_status") != "completed":
        _paragraph(document, "候选或搜索中的指标尚未完成最终独立工程核验。")

    _heading(document, "优化过程")
    if result["history"]:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(3, 1, figsize=(9, 5.5), sharex=True, layout="constrained")
        indices = [r["iteration"] for r in result["history"]]
        for ax, key, label in zip(axes[:2], ("mass_kg", "compliance_nm"), ("Mass (kg)", "Compliance (N m)")):
            ax.plot(indices, [r["metrics"][key] for r in result["history"]], marker=".")
            ax.set_ylabel(label)
            ax.grid(alpha=.25)
        axes[0].axhline(baseline["target_mass_kg"], color="red", linestyle="--")
        axes[2].plot(indices, [max(r["constraints"]) for r in result["history"]], marker=".")
        axes[2].axhline(0, color="red", linestyle="--")
        axes[2].set_ylabel("Maximum g")
        axes[2].set_xlabel("Completed outer iterations")
        image = directory / "convergence.png"
        figure.savefig(image, dpi=150)
        plt.close(figure)
        document.add_picture(str(image), width=Cm(16))
        document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _paragraph(document, "曲线为搜索记录，最终验收状态见本报告结果表。初始点编号为 0。")
    elif budget["iterations_requested"]:
        _paragraph(document, "暂无可绘制的收敛曲线数据。实际迭代进度和停止原因见本报告结果表。")
    else:
        _paragraph(document, "MMA 搜索未启动。具体失败阶段与直接原因记录如下，尚未判断减重目标和设计限值是否可满足。")
    _table(document, ["预算项目", "累计值"], [
        ["已申请外层迭代", budget["iterations_requested"]], ["已完成外层迭代", budget["iterations_completed"]],
        ["评价请求", budget["evaluation_requests"]], ["数值执行时间 s", budget["numerical_seconds"]],
        ["LLM 请求等待时间 s", result["llm_wait_seconds"]],
        ["数值总预算 s", budget["limits"]["seconds"]], ["最终复算核验预留 s", budget["limits"]["final_reserve_seconds"]]], [9, 8])

    comparison_markdown = ""
    comparison = result.get("structure_comparison")
    if comparison and comparison.get("status") != "skipped":
        _heading(document, "截面变化对比")
        preview = comparison.get("preview")
        if preview and (directory / preview).is_file():
            picture = document.add_picture(str(directory / preview), width=Cm(16))
            picture._inline.docPr.set("descr", "初始结构与对比结构使用相同视角和范围，颜色表示各杆保留的截面积比例。")
            paragraph = document.paragraphs[-1]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            caption = document.add_paragraph("两图视角和范围相同。颜色表示各杆相对于第 0 轮保留的截面积比例。", style="Caption")
            caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        html = comparison.get("html")
        if html and (directory / html).is_file():
            paragraph = document.add_paragraph()
            add_report_link(paragraph, html, "打开交互三维对比")
            _paragraph(document, "在浏览器中查看每 10 轮与第 0 轮的对比，按杆号查询截面积。分享时将 Word 和 HTML 放在同一个文件夹里。")
            comparison_markdown = f"\n\n[打开交互三维对比]({html})"
        else:
            reason = " ".join(str(comparison.get("error") or "网页文件未生成。").split())[:350]
            note = f"交互三维对比生成失败。{reason}"
            _paragraph(document, note)
            comparison_markdown = f"\n\n{note}"

    final_fem_markdown = ""
    final_folder = result.get("final_candidate_path")
    if final_folder:
        folder = Path(final_folder)
        model_path = folder / "model.json"
        if model_path.is_file():
            model = json.loads(model_path.read_text(encoding="utf-8"))
        else:
            model = json.loads((folder / "build" / "result.json").read_text(encoding="utf-8"))["model"]
        response = json.loads((folder / "fem" / "result.json").read_text(encoding="utf-8"))
        _heading(document, "最终候选结构")
        image = plot_structure(model, response, directory / "final_structure.png")
        if image:
            document.add_picture(str(directory / image), width=Cm(12))
            document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _paragraph(document, result.get("candidate_label", "待完成指标与工程核验的候选"))
        _table(document, ["节点", "x m", "y m", "z m"], [[n["id"], n["x"], n["y"], n["z"]] for n in model["nodes"]])
        _table(document, ["构件", "i 端", "j 端", "实际截面", "A m²"],
               [[m["id"], m["node_i"], m["node_j"], m["section"], model["sections"][m["section"]]["A"]] for m in model["members"]], [2, 2, 2, 7, 4])
        design = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))["design"]
        _table(document, ["原构件", "面积比", "保留状态"],
               [[mid, value, "删除" if int(mid) in design["deleted_member_ids"] else "保留"]
                for mid, value in design["area_ratios"].items()], [4, 6, 7])
        if model["structure_type"] == "space_frame":
            _table(document, ["实际截面", "Iy m⁴", "Iz m⁴", "J m⁴"],
                   [[name, section["Iy"], section["Iz"], section["J"]] for name, section in model["sections"].items()])
        if result.get("final_fe_status") == "passed":
            iteration = _final_reanalysis_iteration(result)
            source = f"第 {iteration} 轮候选结构的最终复算" if iteration is not None else "最终候选结构的复算"
            note = f"下列有限元结果来自{source}，已通过数值校核。"
            _heading(document, "末轮有限元结果", 2)
            _paragraph(document, note)
            final_fem_markdown = f"\n\n## 末轮有限元结果\n\n{note}"
            displacements = _nodal_records(response, "u")
            if displacements:
                magnitude, node_id = max((math.hypot(*row[1:4]), row[0]) for row in displacements)
                peak = f"最大节点平移位移为 {magnitude:.6g} m，位于节点 {node_id}。"
                _paragraph(document, peak)
                final_fem_markdown += f"\n\n{peak}"
            viewer = result.get("final_fem_viewer") or {}
            html = viewer.get("html")
            if viewer.get("status") == "completed" and html and (directory / html).is_file():
                add_report_link(document.add_paragraph(), html, "打开末轮有限元三维结果")
                final_fem_markdown += f"\n\n[打开末轮有限元三维结果]({html})"
            elif viewer.get("status") in {"completed", "failed"}:
                reason = " ".join(str(viewer.get("error") or "网页文件未生成。").split())[:350]
                note = f"末轮有限元三维网页生成失败。{reason}"
                _paragraph(document, note)
                final_fem_markdown += f"\n\n{note}"
            data_path = (Path("evaluations") / folder.name / "fem" / "result.json").as_posix()
            add_report_link(document.add_paragraph(), data_path, "查看末轮复算原始数据")
            final_fem_markdown += f"\n\n[查看末轮复算原始数据]({data_path})"
            _describe_results(document, model, response)

    _heading(document, "检查与追溯")
    statistics = result.get("evaluation_statistics", {})
    sensitivity_rows = []
    validations = sorted((directory / "sensitivities").glob("*/validation.json"))
    passed_validations = 0
    for path in validations:
        validation = json.loads(path.read_text(encoding="utf-8"))
        passed_validations += int(validation["passed"])
        solver_path = path.with_name("linear_solver.json")
        solver = json.loads(solver_path.read_text(encoding="utf-8")) if solver_path.is_file() else {}
        calls = solver.get("calls", [])
        residuals = [call["relative_residual"] for call in calls if "relative_residual" in call]
        residual = f"{max(residuals):.3e}" if residuals else "—"
        sensitivity_rows.append([path.parent.name, "通过" if validation["passed"] else "失败",
                                 validation["variable_count"], len(calls), residual])
    _table(document, ["检查", "实际证据"], [
        ["模型与指标", f"有效评价 {statistics.get('valid_assessments', 0)} 次，{statistics.get('independent_checks_completed', 0)} 个候选记录完成独立核验"],
        ["有限元数值一致性", f"通过 {statistics.get('finite_element_checks_passed', 0)} 次，覆盖模型工具自检、外层候选及最终复算"],
        ["灵敏度", f"伴随梯度接口检查通过 {passed_validations}/{len(validations)} 组，检查身份、顺序、维度和有限性；实际方程记录见 sensitivities"],
        ["MMA 接口与检查点", f"保存 {len(list((directory/'mma').glob('*/checkpoint.json')))} 份有限检查点；库内部子问题残差未公开"],
        ["收敛与最终复算", "按本报告实际状态分别判定，完整迭代与KKT诊断记录见 mma_trace.json"]], [5, 12])
    if sensitivity_rows:
        _table(document, ["伴随灵敏度", "接口检查", "变量数", "伴随求解次数", "最大相对残差"], sensitivity_rows)
    _paragraph(document, "灵敏度按伴随公式计算。宿主检查梯度身份、顺序、维度和有限性，实际调用伴随求解器时核对原自由刚度矩阵绑定和方程残差。残差衡量给定伴随方程的求解准确度。")
    _paragraph(document, "检查内容包括模型与变量映射、指标一致性、伴随求解及梯度接口、MMA 接口和有限性、收敛判断及最终实际复算。实际完成范围见各阶段 JSON。")
    _paragraph(document, "mmapy " + result["algorithm"]["version"] + "，GPL-3.0-or-later。来源 https://github.com/arjendeetman/GCMMA-MMA-Python。发布和分发应遵守该许可证并保留来源。")
    _paragraph(document, "逐轮查询使用 history.json 的 candidate_path，完整响应位于 evaluations/candidate_编号。源码、摘要和生成来源位于 artifacts，原有限元来源位于 binding.json。")
    if result["errors"]:
        def direct_error(record):
            lines = record["error"].strip().splitlines()
            first = lines[0].split("，保留直接证据", 1)[0]
            return (first + (" … " + lines[-1] if len(lines) > 1 else ""))[:650]
        _table(document, ["阶段", "目标", "历史直接错误"],
               [[r["stage"], r["target"], direct_error(r)] for r in result["errors"]], [3, 3, 11])
        _paragraph(document, "完整错误及源码版本、摘要和发生时预算保存在 artifacts/errors.json。已经修复的历史错误作为证据归档。")
    _paragraph(document, "本次数值预算和 LLM 等待时间分别统计，嵌套执行时间累计一次。")
    document.save(directory / "report.docx")
    from .reporting import _table as markdown_table
    (directory / "report.md").write_text("# 杆系结构截面优化报告\n\n" + markdown_table(["项目", "实际状态"], rows)
        + "\n\n" + result.get("termination_reason", result["search_stop_reason"]) + "\n\n"
        + markdown_table(["指标", "初始", "最终复算候选"], metric_rows)
        + comparison_markdown + final_fem_markdown
        + "\n\n" + markdown_table(["伴随灵敏度", "接口检查", "变量数", "伴随求解次数", "最大相对残差"], sensitivity_rows)
        + "\n\n灵敏度按伴随公式计算，宿主检查梯度接口及实际伴随方程的矩阵绑定和残差。", encoding="utf-8")
    return str(directory / "report.docx")


def build_structure_comparison_data(result: dict, directory: Path) -> dict:
    """Sample actual evaluated sections, indexed by the original member IDs."""
    baseline = json.loads((directory / "baseline_model.json").read_text(encoding="utf-8"))

    def areas(model):
        return {member["id"]: model["sections"][member["section"]]["A"] for member in model["members"]}

    original_areas = areas(baseline)

    def snapshot(label, iteration, current_areas):
        members = []
        for member_id, original_area in original_areas.items():
            area = current_areas.get(member_id, 0.0)
            ratio = area / original_area
            members.append({"id": member_id, "area_mm2": area * 1e6, "area_ratio": ratio,
                            "change_percent": (ratio - 1) * 100, "removed": member_id not in current_areas})
        return {"label": label, "iteration": iteration, "members": members}

    def evaluated_areas(folder_name):
        # Candidate names are stable when an entire report directory is moved.
        path = directory / "evaluations" / folder_name / "model.json"
        return areas(json.loads(path.read_text(encoding="utf-8")))

    history = result["history"]
    final_iteration = result.get("final_iteration")
    last_iteration = final_iteration if final_iteration is not None else (history[-1]["iteration"] if history else 0)
    snapshots = [snapshot("第 0 轮", 0, original_areas)]
    for entry in history:
        iteration = entry["iteration"]
        if iteration > 0 and (iteration % 10 == 0 or iteration == last_iteration):
            folder_name = Path(entry["candidate_path"]).parent.name
            label = f"第 {iteration} 轮" + ("（搜索末轮）" if iteration == last_iteration else "")
            snapshots.append(snapshot(label, iteration, evaluated_areas(folder_name)))

    selected = result.get("selected_candidate")
    if final_iteration and selected is not None and snapshots[-1]["iteration"] != last_iteration:
        folder_name = f"candidate_{selected:05d}"
        if (directory / "evaluations" / folder_name / "model.json").is_file():
            snapshots.append(snapshot(f"第 {last_iteration} 轮（搜索末轮）", last_iteration, evaluated_areas(folder_name)))

    if result.get("final_candidate_path"):
        iteration = _final_reanalysis_iteration(result)
        label = "最终采用方案" if result.get("status") == "qualified" else "最终复算候选"
        if iteration is not None:
            label += f"（来自第 {iteration} 轮）"
        snapshots.append(snapshot(label, iteration, evaluated_areas(Path(result["final_candidate_path"]).name)))

    return {"nodes": [{field: node[field] for field in ("id", "x", "y", "z")} for node in baseline["nodes"]],
            "members": [{field: member[field] for field in ("id", "node_i", "node_j")} for member in baseline["members"]],
            "snapshots": snapshots}


def generate_structure_comparison(result: dict, directory: Path, generate: Callable[[dict], str]) -> dict:
    """Keep report-viewer success separate from the engineering result."""
    comparison = {"status": "skipped"}
    if not (result.get("final_iteration") or result.get("final_candidate_path")
            or any(row["iteration"] > 0 for row in result["history"])):
        return comparison

    try:
        data = build_structure_comparison_data(result, directory)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        return {"status": "failed", "error": str(exc)}
    if len(data["snapshots"]) == 1:
        return comparison

    try:
        comparison["preview"] = write_structure_comparison_preview(data, directory)
    except Exception as exc:
        comparison["preview_error"] = str(exc)

    try:
        source = generate({"node_count": len(data["nodes"]), "member_count": len(data["members"]),
                           "snapshot_count": len(data["snapshots"])})
        comparison["html"] = write_offline_viewer(directory, filename="structure_comparison.html",
                                                  title="优化构型三维对比", data_global="STRUCTURE_COMPARISON_DATA",
                                                  data=data, source=source)
        comparison["status"] = "completed"
    except Exception as exc:
        comparison.update(status="failed", error=str(exc))
    return comparison
