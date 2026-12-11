"""Check the endless scene in plain MuJoCo: where do pieces land after their hole?

    uv run --with trimesh --with scipy --with coacd --with mujoco python tools/endless_proto.py [drops]

Builds the shape-sorter-endless scene from the generated meshes (split into convex parts
with the module's CoACD settings): the board raised on legs, the ramp and its rails, the
tray guards, and all eight pieces at their spawn spots. Then, like the robot, it takes
pieces one at a time, releases each 5 mm into its own pocket, and reports where it ends
up: in the tray or lost, and whether it can be picked again from above.
"""

import math
import sys
from pathlib import Path

import coacd
import mujoco
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "models"))
import layout as L  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
coacd.set_log_level("error")


def convex_parts(path: Path, threshold: float) -> list[np.ndarray]:
    mesh = trimesh.load_mesh(path)
    res = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)),
                          threshold=threshold, max_convex_hull=16, decimate=True, max_ch_vertex=256)
    return [np.asarray(v, float) for v, _ in res]


def mesh_xml(name, v):
    return f'<mesh name="{name}" vertex="{" ".join(f"{x:.6f}" for x in v.ravel())}"/>'


def fr(mu):
    return f'friction="{mu} 0.005 0.0001"'


def build() -> mujoco.MjModel:
    assets, geoms, bodies = "", "", ""
    for p in L.PIECES:  # board tiles
        cx, cy = L.POCKETS[p]
        parts = convex_parts(ROOT / "meshes" / f"board-{p}.stl", L.BOARD_THRESHOLD)
        assets += "".join(mesh_xml(f"b_{p}_{i}", v) for i, v in enumerate(parts))
        geoms += "".join(f'<geom type="mesh" mesh="b_{p}_{i}" pos="{cx} {cy} {L.ENDLESS_BOARD_BOTTOM}"/>' for i in range(len(parts)))
    for name in ("ramp", "rail-left", "rail-right"):  # world-coordinate meshes
        parts = convex_parts(ROOT / "meshes" / f"endless-{name}.stl", 0.05)
        assets += "".join(mesh_xml(f"{name}_{i}", v) for i, v in enumerate(parts))
        geoms += "".join(f'<geom type="mesh" mesh="{name}_{i}" {fr(L.RAMP_FRICTION)}/>' for i in range(len(parts)))
    leg_h = L.ENDLESS_BOARD_BOTTOM - L.TABLE_TOP
    for x, y in L.LEGS:
        geoms += f'<geom type="box" pos="{x} {y} {L.TABLE_TOP + leg_h / 2}" size="{L.LEG_W / 2} {L.LEG_W / 2} {leg_h / 2}"/>'
    x0, x1, y0, y1 = L.TRAY
    gz = L.TABLE_TOP + L.GUARD_H / 2
    geoms += f'<geom type="box" pos="{x0 - L.GUARD_T / 2} {(y0 + y1) / 2} {gz}" size="{L.GUARD_T / 2} {(y1 - y0) / 2} {L.GUARD_H / 2}"/>'
    geoms += f'<geom type="box" pos="{x1 + L.GUARD_T / 2} {(y0 + y1) / 2} {gz}" size="{L.GUARD_T / 2} {(y1 - y0) / 2} {L.GUARD_H / 2}"/>'
    geoms += f'<geom type="box" pos="{(x0 + x1) / 2} {y0 - L.GUARD_T / 2} {gz}" size="{(x1 - x0) / 2 + L.GUARD_T} {L.GUARD_T / 2} {L.GUARD_H / 2}"/>'
    piece_parts = {k: convex_parts(ROOT / "meshes" / f"{k}.stl", 0.05) for k in L.PIECES}
    rng = np.random.default_rng(0)
    for name, (x, y) in zip(L.ENDLESS_PIECES, L.ENDLESS_SPAWNS):
        k = L.kind_of(name)
        vols = [trimesh.convex.convex_hull(v).volume for v in piece_parts[k]]
        assets += "".join(mesh_xml(f"{name}_{i}", v) for i, v in enumerate(piece_parts[k]))
        g = "".join(f'<geom type="mesh" mesh="{name}_{i}" mass="{L.MASS * vol / sum(vols):.6f}" {fr(L.PIECE_FRICTION_ENDLESS)}/>' for i, vol in enumerate(vols))
        bodies += f'<body name="{name}" pos="{x} {y} {L.STAND_Z + 0.001}" euler="0 0 {rng.uniform(-180, 180)}"><freejoint/>{g}</body>'
    xml = f"""
<mujoco>
  <compiler angle="degree"/>
  <option timestep="0.002" cone="elliptic" impratio="10"/>
  <asset>{assets}</asset>
  <worldbody>
    <geom type="plane" size="3 3 0.1"/>
    <geom type="box" pos="0.5 0 {L.TABLE_TOP - 0.01}" size="0.45 0.65 0.01" {fr(1.0)}/>
    {geoms}
    {bodies}
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def state(m, d, name):
    j = m.body(name).jntadr[0]
    a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    return a, v, d.qpos[a:a + 3].copy(), d.qpos[a + 3:a + 7].copy()


def classify(kind, q) -> str:
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    up = np.abs(R[2])
    c = math.cos(math.radians(10))
    if up[2] > c or (kind == "rectangle" and up[1] > c):
        return "upright"
    return "on end" if kind == "rectangle" and up[0] > c else "on side"


def main() -> None:
    drops = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    m = build()
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, nstep=500)  # settle at the spawns
    x0, x1, y0, y1 = L.TRAY
    pts, lost = 0, 0
    order = list(L.ENDLESS_PIECES)
    for n in range(drops):
        name = order[n % len(order)]
        kind = L.kind_of(name)
        a, v, pos, q = state(m, d, name)
        st = classify(kind, q)
        if st != "upright" or pos[2] > 0.06:
            print(f"drop {n + 1:2d} {name:12s} skipped: {st} at ({pos[0] * 1000:.0f}, {pos[1] * 1000:.0f}, {pos[2] * 1000:.0f}) mm")
            continue
        px, py = L.POCKETS[kind]  # the robot's release: 5 mm into the pocket, lined up
        d.qpos[a:a + 3] = [px, py, L.ENDLESS_BOARD_TOP - 0.005 + L.BODY_H / 2]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        d.qvel[v:v + 6] = 0
        mujoco.mj_step(m, d, nstep=int(3.0 / m.opt.timestep))
        _, _, pos, q = state(m, d, name)
        st = classify(kind, q)
        through = pos[2] < L.ENDLESS_BOARD_BOTTOM
        in_tray = x0 < pos[0] < x1 and y0 < pos[1] < y1 and pos[2] < 0.08
        pts += L.ENDLESS_POINTS[kind] if through else 0
        lost += not (in_tray or pos[2] > L.ENDLESS_BOARD_BOTTOM)
        print(f"drop {n + 1:2d} {name:12s} {'through' if through else 'STUCK ON BOARD'}, lands ({pos[0] * 1000:4.0f}, {pos[1] * 1000:5.0f}, {pos[2] * 1000:3.0f}) mm "
              f"{st:8s} {'in tray' if in_tray else 'OUT OF TRAY'}")
    print(f"points {pts}, lost {lost}")
    for name in L.ENDLESS_PIECES:
        _, _, pos, q = state(m, d, name)
        print(f"  end {name:12s} ({pos[0] * 1000:4.0f}, {pos[1] * 1000:5.0f}, {pos[2] * 1000:3.0f}) {classify(L.kind_of(name), q)}")


if __name__ == "__main__":
    main()
