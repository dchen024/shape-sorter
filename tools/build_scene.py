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


def slab(x0: float, x1: float, top_at, depth: float) -> trimesh.Trimesh:
    """A convex slab over x0..x1 that follows the ramp from RAMP_LOW_Y to RAMP_HIGH_Y:
    its top at top_at(y), `depth` thick. In world coordinates, so its frame needs no rotation."""
    pts = [(x, y, z) for x in (x0, x1) for y in (L.RAMP_LOW_Y, L.RAMP_HIGH_Y) for z in (top_at(y), top_at(y) - depth)]
    return trimesh.convex.convex_hull(np.array(pts))


def endless_meshes() -> dict[str, trimesh.Trimesh]:
    x0, x1 = L.RAMP_X
    rail = lambda y: L.ramp_z(y) + L.RAIL_H  # noqa: E731
    return {
        "ramp": slab(x0, x1, L.ramp_z, L.RAMP_T),
        "rail-left": slab(x0 - L.GUARD_T, x0, rail, L.RAIL_H + L.RAMP_T),
        "rail-right": slab(x1, x1 + L.GUARD_T, rail, L.RAIL_H + L.RAMP_T),
    }


def box_obstacle(name: str, center_m, size_m, color, friction=None) -> dict:
    attrs = {"world": "sim-world", "color": color}
    if friction is not None:
        attrs["static_friction"] = friction
    return {
        "name": name,
        "api": "rdk:component:generic",
        "model": "viam-labs:mujoco-sim:obstacle",
        "frame": {"parent": "world", "translation": {k: round(v * 1000, 2) for k, v in zip("xyz", center_m)},
                  "geometry": {"type": "box", **{k: round(v * 1000, 2) for k, v in zip("xyz", size_m)}}},
        "attributes": attrs,
    }


def config_endless(mesh_base_url: str, module: str, mesh_version: str) -> dict:
    """The shape-sorter-endless machine: the normal cell's arm and cameras, the board raised
    on legs over a ramp, a guarded tray, two of each piece, and the endless model."""
    cfg = config(mesh_base_url, module, mesh_version)
    base, v = mesh_base_url.rstrip("/"), f"?v={mesh_version}"
    rng = __import__("random").Random(0)
    props = []
    for name, (x, y) in zip(L.ENDLESS_PIECES, L.ENDLESS_SPAWNS):
        kind = L.kind_of(name)
        props.append({
            "name": name, "type": "mesh", "mesh": f"{base}/{kind}.stl{v}",
            "position": [x, y, round(L.STAND_Z, 4)], "orientation_wxyz": quat_z(rng.uniform(-180, 180)),
            "mass": L.MASS, "color": L.COLORS[kind], "static_friction": L.PIECE_FRICTION_ENDLESS, "threshold": 0.05,
        })
    for name in L.TALLY:  # scoreboard tiles, waiting off the table
        kind, i = name.split("-")[1], int(name.split("-")[2])
        props.append({
            "name": name, "type": "cube", "size": 1, "scale": list(L.SCORE_TILE),
            "position": [round(v, 4) for v in L.tally_bank(kind, i)], "orientation_wxyz": [1, 0, 0, 0],
            "mass": 0.01, "color": L.COLORS[kind], "static_friction": 1.0,
        })
    for kind in L.PIECES:  # a small model of each shape at the head of its row
        props.append({
            "name": f"label-{kind}", "type": "mesh", "mesh": f"{base}/{kind}.stl{v}", "scale": L.SCORE_LABEL_SCALE,
            "position": [L.SCORE_LABEL_X, L.SCORE_ROWS[kind], round(L.TABLE_TOP + L.BODY_H * L.SCORE_LABEL_SCALE / 2 + 0.001, 4)],
            "orientation_wxyz": [1, 0, 0, 0], "mass": 0.02, "color": L.COLORS[kind], "fixed": True,
        })
    keep = [c for c in cfg["components"] if not c["name"].startswith("board-") and c["name"] != "sim-world"]
    comps = [{"name": "sim-world", "api": "rdk:component:generic", "model": "viam-labs:mujoco-sim:world", "attributes": {"props": props}}]
    comps += [c for c in keep if c["name"] == "table"]
    for p in L.PIECES:
        cx, cy = L.POCKETS[p]
        comps.append({
            "name": f"board-{p}", "api": "rdk:component:generic", "model": "viam-labs:mujoco-sim:obstacle",
            "frame": {"parent": "world", "translation": {"x": round(cx * 1000, 2), "y": round(cy * 1000, 2), "z": round(L.ENDLESS_BOARD_BOTTOM * 1000, 2)}},
            "attributes": {"world": "sim-world", "mesh": f"{base}/board-{p}.stl{v}", "threshold": L.BOARD_THRESHOLD, "color": L.BOARD_COLOR},
        })
    leg_h = L.ENDLESS_BOARD_BOTTOM - L.TABLE_TOP
    for i, (x, y) in enumerate(L.LEGS):
        comps.append(box_obstacle(f"leg-{i}", (x, y, L.TABLE_TOP + leg_h / 2), (L.LEG_W, L.LEG_W, leg_h), L.BOARD_COLOR))
    for name in endless_meshes():
        comps.append({
            "name": name, "api": "rdk:component:generic", "model": "viam-labs:mujoco-sim:obstacle",
            "frame": {"parent": "world", "translation": {"x": 0, "y": 0, "z": 0}},  # the mesh is in world coordinates
            "attributes": {"world": "sim-world", "mesh": f"{base}/endless-{name}.stl{v}", "color": [0.55, 0.62, 0.75], "static_friction": L.RAMP_FRICTION},
        })
    x0, x1, y0, y1 = L.TRAY
    gz = L.TABLE_TOP + L.GUARD_H / 2
    comps.append(box_obstacle("guard-left", (x0 - L.GUARD_T / 2, (y0 + y1) / 2, gz), (L.GUARD_T, y1 - y0, L.GUARD_H), [0.55, 0.62, 0.75]))
    comps.append(box_obstacle("guard-right", (x1 + L.GUARD_T / 2, (y0 + y1) / 2, gz), (L.GUARD_T, y1 - y0, L.GUARD_H), [0.55, 0.62, 0.75]))
    comps.append(box_obstacle("guard-front", ((x0 + x1) / 2, y0 - L.GUARD_T / 2, gz), (x1 - x0 + 2 * L.GUARD_T, L.GUARD_T, L.GUARD_H), [0.55, 0.62, 0.75]))
    comps += [c for c in keep if c["name"] != "table"]
    cam = next(c for c in comps if c["name"] == "scene-cam")
    cam["attributes"]["target"] = [0.5, -0.1, 0.12]  # take in the scoreboard in front of the tray too
    cfg["components"] = comps
    for svc in cfg["services"]:
        if svc["name"] == "simjam-test":
            svc["model"] = f"{module}:endless"
    return cfg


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

    for name, m in endless_meshes().items():
        m.export(ROOT / "meshes" / f"endless-{name}.stl")

    (ROOT / "machine-configs").mkdir(exist_ok=True)
    cfg = config(args.mesh_base_url, args.module, args.mesh_version)
    (ROOT / "machine-configs" / "mujoco.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"config: {len(cfg['components'])} components")
    cfg = config_endless(args.mesh_base_url, args.module, args.mesh_version)
    (ROOT / "machine-configs" / "mujoco-endless.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"endless config: {len(cfg['components'])} components")


if __name__ == "__main__":
    main()
