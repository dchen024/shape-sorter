"""Build the shape sorter's piece meshes and machine config from layout.py.

    uv run --with trimesh --with manifold3d --with scipy python tools/build_scene.py \
        --mesh-base-url https://raw.githubusercontent.com/<owner>/<repo>/main/meshes \
        --module hackathons:shape-sorter

Writes meshes/<piece>.stl (meters, centered on the body) and
machine-configs/mujoco.json.
"""

import argparse
import json
import sys
import math
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "models"))
import layout as L  # noqa: E402  (src/models/layout.py, shared with run_task)

ROOT = Path(__file__).resolve().parent.parent


def body(piece: str) -> trimesh.Trimesh:
    h = L.BODY_H
    if piece == "cylinder":
        return trimesh.creation.cylinder(radius=L.CYL_D / 2, height=h, sections=48)
    if piece == "rectangle":
        return trimesh.creation.box([L.RECT[0], L.RECT[1], h])
    if piece == "triangle":
        R = L.TRI_SIDE / math.sqrt(3)  # circumradius; a vertex at +x
        pts = [(R * math.cos(a), R * math.sin(a), z) for a in (0, 2 * math.pi / 3, 4 * math.pi / 3) for z in (-h / 2, h / 2)]
        return trimesh.convex.convex_hull(np.array(pts))
    if piece == "plus":
        return trimesh.boolean.union(
            [trimesh.creation.box([L.PLUS_L, L.PLUS_W, h]), trimesh.creation.box([L.PLUS_W, L.PLUS_L, h])],
            engine="manifold",
        )
    raise ValueError(piece)


def piece_mesh(piece: str) -> trimesh.Trimesh:
    parts = [body(piece)]
    for s in (-1, 1):
        knob = trimesh.creation.box([L.KNOB_W, L.KNOB_W, L.KNOB_H])
        knob.apply_translation([0, 0, s * (L.BODY_H / 2 + L.KNOB_H / 2)])
        parts.append(knob)
    mesh = trimesh.boolean.union(parts, engine="manifold")
    assert mesh.is_watertight, piece
    return mesh


def quat_z(deg: float) -> list[float]:
    h = math.radians(deg) / 2
    return [round(math.cos(h), 6), 0, 0, round(math.sin(h), 6)]


def config(mesh_base_url: str, module: str) -> dict:
    namespace, name = module.split(":")
    props = [
        {
            "name": p,
            "type": "mesh",
            "mesh": f"{mesh_base_url.rstrip('/')}/{p}.stl",
            "position": [L.SPAWNS[p][0], L.SPAWNS[p][1], round(L.STAND_Z, 4)],
            "orientation_wxyz": quat_z(0),
            "mass": L.MASS,
            "color": L.COLORS[p],
            "static_friction": L.FRICTION,
            "threshold": 0.05,
        }
        for p in L.PIECES
    ]
    components = [
        {"name": "sim-world", "api": "rdk:component:generic", "model": "viam-labs:mujoco-sim:world", "attributes": {"props": props}},
        {
            "name": "table",
            "api": "rdk:component:generic",
            "model": "viam-labs:mujoco-sim:obstacle",
            "frame": {"parent": "world", "translation": {"x": 500, "y": 0, "z": -5}, "geometry": {"type": "box", "x": 900, "y": 1300, "z": 20}},
            "attributes": {"world": "sim-world", "color": [0.6, 0.6, 0.62]},
        },
    ]
    wall_z_mm = round((L.TABLE_TOP + L.WALL_H / 2) * 1000, 1)
    for p in L.PIECES:
        cx, cy = L.POCKETS[p]
        for i, w in enumerate(L.walls(p)):
            components.append({
                "name": f"pocket-{p}-{i}",
                "api": "rdk:component:generic",
                "model": "viam-labs:mujoco-sim:obstacle",
                "frame": {
                    "parent": "world",
                    "translation": {"x": round((cx + w["x"]) * 1000, 2), "y": round((cy + w["y"]) * 1000, 2), "z": wall_z_mm},
                    "orientation": {"type": "ov_degrees", "value": {"x": 0, "y": 0, "z": 1, "th": round(w["yaw_deg"], 3)}},
                    "geometry": {"type": "box", "x": round(w["lx"] * 1000, 2), "y": round(w["ly"] * 1000, 2), "z": L.WALL_H * 1000},
                },
                "attributes": {"world": "sim-world", "color": [0.78, 0.66, 0.48]},  # wood
            })
    components += [
        {
            "name": "pick-arm",
            "api": "rdk:component:arm",
            "model": "viam-labs:mujoco-sim:arm",
            "frame": {"parent": "world"},
            "attributes": {"world": "sim-world", "asset": "ur5e", "max_joint_deg_s": 60, "max_joint_deg_s2": 120},
        },
        {
            "name": "pick-gripper",
            "api": "rdk:component:gripper",
            "model": "viam-labs:mujoco-sim:gripper",
            "frame": {"parent": "pick-arm", "translation": {"x": 0, "y": 0, "z": 155.8}},
            "attributes": {"world": "sim-world", "mount": "pick-arm", "asset": "robotiq_2f85"},
        },
        {
            "name": "wrist-cam",
            "api": "rdk:component:camera",
            "model": "viam-labs:mujoco-sim:camera",
            "frame": {"parent": "pick-arm", "translation": {"x": 0, "y": 100, "z": 30}},
            "attributes": {"world": "sim-world", "width": 640, "height": 480},
        },
        {
            "name": "scene-cam",
            "api": "rdk:component:camera",
            "model": "viam-labs:mujoco-sim:camera",
            "frame": {"parent": "world", "translation": {"x": 1500, "y": -900, "z": 1000}},
            "attributes": {"world": "sim-world", "target": [0.5, 0.0, 0.03], "width": 1280, "height": 720},
        },
    ]
    return {
        "modules": [
            {"type": "registry", "name": "viam-labs_mujoco-sim", "module_id": "viam-labs:mujoco-sim", "version": "latest"},
            {"type": "registry", "name": f"{namespace}_{name}", "module_id": module, "version": "latest"},
        ],
        "components": components,
        "services": [
            {"name": "world-state", "api": "rdk:service:world_state_store", "model": "viam-labs:mujoco-sim:world_state", "attributes": {"world": "sim-world"}},
            {
                "name": "simjam-test",
                "api": "rdk:service:generic",
                "model": f"{module}:simjam-test",
                "attributes": {"world": "sim-world", "arm": "pick-arm", "gripper": "pick-gripper"},
            },
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-base-url", default="https://raw.githubusercontent.com/dchen024/shape-sorter/main/meshes")
    ap.add_argument("--module", default="hackathons:shape-sorter")
    args = ap.parse_args()

    (ROOT / "meshes").mkdir(exist_ok=True)
    for p in L.PIECES:
        m = piece_mesh(p)
        m.export(ROOT / "meshes" / f"{p}.stl")
        print(f"{p:10s} {len(m.faces):4d} faces  extents mm {np.round(m.extents * 1000, 1)}  volume cm3 {m.volume * 1e6:.1f}")

    (ROOT / "machine-configs").mkdir(exist_ok=True)
    cfg = config(args.mesh_base_url, args.module)
    (ROOT / "machine-configs" / "mujoco.json").write_text(json.dumps(cfg, indent=2) + "\n")
    walls = sum(1 for c in cfg["components"] if c["name"].startswith("pocket-"))
    print(f"config: {len(cfg['components'])} components ({walls} pocket walls)")


if __name__ == "__main__":
    main()
