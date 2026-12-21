"""Plot supplied geometry, supports and loads."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _rotation(member: dict, positions: dict) -> np.ndarray:
    axis_x = positions[member["node_j"]] - positions[member["node_i"]]
    axis_x /= np.linalg.norm(axis_x)
    reference = np.asarray(member["orientation"], dtype=float)
    axis_y = reference - np.dot(reference, axis_x) * axis_x
    axis_y /= np.linalg.norm(axis_y)
    return np.vstack([axis_x, axis_y, np.cross(axis_x, axis_y)])


def _view(ax: Any, points: np.ndarray):
    from matplotlib.ticker import MaxNLocator
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    center, radius = (high + low) / 2, max(float(np.max(high - low)) * .68, 0.1)
    for index, setter in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        setter(center[index] - radius, center[index] + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlabel="X / m", ylabel="Y / m", zlabel="Z / m")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(labelsize=8)


def plot_force_diagram(model: dict, path: Path) -> Path:
    """Show physical nodal forces/couples and distributed line loads."""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    positions = {node["id"]: np.array([node[key] for key in ("x", "y", "z")], dtype=float) for node in model["nodes"]}
    xyz = np.vstack(list(positions.values()))
    extent = max(float(np.linalg.norm(np.ptp(xyz, axis=0))), 0.1)
    fig = plt.figure(figsize=(8.5, 6.8))
    try:
        ax = fig.add_subplot(111, projection="3d")
        members = {member["id"]: member for member in model["members"]}
        for member in members.values():
            line = np.vstack([positions[member["node_i"]], positions[member["node_j"]]])
            ax.plot(*line.T, color="#34495E", lw=1.8)
            ax.text(*np.mean(line, axis=0), f"m{member['id']}", color="#34495E", fontsize=8)
        for node_id, point in positions.items():
            ax.text(*point, f"  {node_id}", fontsize=8)
        ax.scatter(*xyz.T, color="#34495E", s=14)
        for support in model["supports"]:
            ax.scatter(*positions[support["node_id"]], marker="^", color="#B45309", s=42)
        maximum = max((np.linalg.norm([load.get(k, 0.) for k in ("fx", "fy", "fz")]) for load in model["loads"]), default=0.)
        for load in model["loads"]:
            point = positions[load["node_id"]]
            force = np.array([load.get(k, 0.) for k in ("fx", "fy", "fz")])
            if np.linalg.norm(force) > 0:
                arrow = force * (.16 * extent / maximum)
                ax.quiver(*point, *arrow, color="#C0392B", arrow_length_ratio=.22, linewidth=1.8)
            for index, label in enumerate(("mx", "my", "mz")):
                value = load.get(label, 0.)
                if value == 0:
                    continue
                first, second = np.eye(3)[(index + 1) % 3], np.eye(3)[(index + 2) % 3]
                angle = np.linspace(0, np.sign(value) * 1.55 * np.pi, 36)
                curve = point + .045 * extent * (np.cos(angle)[:, None] * first + np.sin(angle)[:, None] * second)
                ax.plot(*curve.T, color="#7D3C98", lw=1.4)
                tangent = curve[-1] - curve[-3]
                ax.quiver(*curve[-1], *tangent, color="#7D3C98", arrow_length_ratio=.55)
        distributed = model.get("distributed_loads", [])
        largest_q = max((np.linalg.norm(q) for load in distributed for q in (load["q_start"], load["q_end"])), default=1.)
        for number, load in enumerate(distributed, 1):
            member = members[load["member_id"]]
            p0, p1 = positions[member["node_i"]], positions[member["node_j"]]
            rotation = _rotation(member, positions)
            arrows = []
            for fraction in np.linspace(0., 1., 9):
                point = p0 + (p1 - p0) * (load["start"] + fraction * (load["end"] - load["start"]))
                q = (1 - fraction) * np.array(load["q_start"]) + fraction * np.array(load["q_end"])
                if load["coordinate_system"] == "local":
                    q = rotation.T @ q
                arrow = q * (.13 * extent / max(largest_q, 1e-15))
                # Arrows point into the member, their tails show the load envelope.
                if np.linalg.norm(arrow) > 0:
                    ax.quiver(*(point - arrow), *arrow, color="#145DA0", arrow_length_ratio=.22, linewidth=1.2)
                arrows.append(point - arrow)
            envelope = np.vstack(arrows)
            ax.plot(*envelope.T, color="#145DA0", lw=.8)
            ax.text(*envelope[len(envelope) // 2], f"  w{number}", color="#145DA0", fontsize=8)
        _view(ax, xyz)
        ax.set_title("Structural model and applied loads", fontsize=12, pad=18)
        ax.legend(handles=[
            Line2D([0], [0], color="#34495E", label="Members / node IDs"),
            Line2D([0], [0], color="#C0392B", label="Nodal force"),
            Line2D([0], [0], color="#145DA0", label="Distributed force w"),
            Line2D([0], [0], color="#7D3C98", label="Nodal moment"),
            Line2D([0], [0], marker="^", color="#B45309", linestyle="", label="Zero-displacement support"),
        ], loc="lower center", bbox_to_anchor=(.5, -.14), ncol=3, fontsize=7)
        fig.tight_layout()
        fig.savefig(path, dpi=170, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path
