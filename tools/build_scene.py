"""Build the shape sorter's meshes and machine config from src/models/layout.py.

    uv run --with trimesh --with manifold3d --with scipy python tools/build_scene.py \
        --mesh-base-url https://raw.githubusercontent.com/<owner>/<repo>/main/meshes

Writes meshes/<piece>.stl (meters, centered on the body), meshes/board-<piece>.stl
(each pocket's board tile, meters, origin at the tile's bottom center) and
machine-configs/mujoco.json.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "models"))
import layout as L  # noqa: E402  (src/models/layout.py, shared with run_task)

ROOT = Path(__file__).resolve().parent.parent


def union(parts: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    return trimesh.boolean.union(parts, engine="manifold")


def outline(piece: str, grow: float, h: float, pocket: bool = False) -> trimesh.Trimesh:
    """The piece's cross-section, grown by `grow` per side, as a prism of height h centered on z=0.
    pocket: the cylinder's pocket is the octagon round it (straight edges split cleanly)."""
    if piece == "cylinder":
        r = L.CYL_D / 2 + grow
        if pocket:
            return trimesh.creation.cylinder(radius=r / math.cos(math.pi / 8), height=h, sections=8)
        return trimesh.creation.cylinder(radius=r, height=h, sections=64)
    if piece == "rectangle":
        return trimesh.creation.box([L.RECT[0] + 2 * grow, L.RECT[1] + 2 * grow, h])
    if piece == "triangle":
        R = L.TRI_SIDE / math.sqrt(3) + 2 * grow  # circumradius grows twice the inradius
        pts = [(R * math.cos(a), R * math.sin(a), z) for a in (0, 2 * math.pi / 3, 4 * math.pi / 3) for z in (-h / 2, h / 2)]
        return trimesh.convex.convex_hull(np.array(pts))
    if piece == "plus":
        long_, wide = L.PLUS_L + 2 * grow, L.PLUS_W + 2 * grow
        return union([trimesh.creation.box([long_, wide, h]), trimesh.creation.box([wide, long_, h])])
    raise ValueError(piece)


def piece_mesh(piece: str) -> trimesh.Trimesh:
    """A plain prism of the piece's outline, BODY_H tall, centered on its body."""
    mesh = outline(piece, 0.0, L.BODY_H)
    assert mesh.is_watertight, piece
    return mesh


def tile_mesh(piece: str) -> trimesh.Trimesh:
    """One board tile: a TILE square, BOARD_H thick, with the piece's pocket cut
    through it. Origin: bottom center."""
    slab = trimesh.creation.box([L.TILE, L.TILE, L.BOARD_H])
    pocket = outline(piece, L.clearance(piece), L.BOARD_H + 0.002, pocket=True)
    mesh = trimesh.boolean.difference([slab, pocket], engine="manifold")
    mesh.apply_translation([0, 0, L.BOARD_H / 2])
    assert mesh.is_watertight, piece
    return mesh


def quat_z(deg: float) -> list[float]:
    h = math.radians(deg) / 2
    return [round(math.cos(h), 6), 0, 0, round(math.sin(h), 6)]


def config(mesh_base_url: str, module: str, mesh_version: str) -> dict:
    namespace, name = module.split(":")
    base = mesh_base_url.rstrip("/")
    v = f"?v={mesh_version}"  # the module caches each mesh URL: bump it when a mesh changes
    props = [
        {
            "name": p,
            "type": "mesh",
            "mesh": f"{base}/{p}.stl{v}",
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
    for p in L.PIECES:
        cx, cy = L.POCKETS[p]
        components.append({
            "name": f"board-{p}",
            "api": "rdk:component:generic",
            "model": "viam-labs:mujoco-sim:obstacle",
            "frame": {"parent": "world", "translation": {"x": round(cx * 1000, 2), "y": round(cy * 1000, 2), "z": round(L.TABLE_TOP * 1000, 2)}},
            "attributes": {"world": "sim-world", "mesh": f"{base}/board-{p}.stl{v}", "threshold": L.BOARD_THRESHOLD, "color": L.BOARD_COLOR},
        })
    components += [
        {
            "name": "pick-arm",
            "api": "rdk:component:arm",
            "model": "viam-labs:mujoco-sim:arm",
            "frame": {"parent": "world"},
            "attributes": {"world": "sim-world", "asset": "ur5e", "max_joint_deg_s": 120, "max_joint_deg_s2": 240},
        },
        {
            "name": "pick-gripper",
            "api": "rdk:component:gripper",
            "model": "viam-labs:mujoco-sim:gripper",
            "frame": {"parent": "pick-arm", "translation": {"x": 0, "y": 0, "z": 155.8}},  # the 2F-85's fingertips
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
    ap.add_argument("--mesh-version", default="3", help="bump whenever a mesh changes; the sim caches mesh URLs")
    args = ap.parse_args()

    (ROOT / "meshes").mkdir(exist_ok=True)
    for p in L.PIECES:
        m = piece_mesh(p)
        m.export(ROOT / "meshes" / f"{p}.stl")
        tile_mesh(p).export(ROOT / "meshes" / f"board-{p}.stl")
        print(f"{p:10s} piece {len(m.faces):4d} faces, extents mm {np.round(m.extents * 1000, 1)}")

    (ROOT / "machine-configs").mkdir(exist_ok=True)
    cfg = config(args.mesh_base_url, args.module, args.mesh_version)
    (ROOT / "machine-configs" / "mujoco.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"config: {len(cfg['components'])} components")


if __name__ == "__main__":
    main()
