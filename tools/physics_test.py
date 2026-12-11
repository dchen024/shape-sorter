"""Check the pieces and the board in plain MuJoCo before touching a Viam machine.

    uv run --with trimesh --with scipy --with coacd --with mujoco python tools/physics_test.py

The pieces and the board tiles are split into convex parts with the same CoACD
settings the viam-labs:mujoco-sim module uses, then each piece is dropped and
checked:
  stand     - it stands upright on the table
  seat      - dropped over its own pocket, lined up, it seats on the table inside it
  tolerance - it still seats 3 mm and 3 deg off (a realistic placement)
  wrong yaw - turned half its symmetry, it does NOT seat
  cross     - over any other pocket, at any yaw, it does NOT seat
"""

import math
import sys
from pathlib import Path

import coacd
import mujoco
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "models"))
import layout as L  # noqa: E402  (src/models/layout.py, shared with run_task)

ROOT = Path(__file__).resolve().parent.parent
coacd.set_log_level("error")
SIM_S = 1.5
MAX_PIECES = 16  # the module's cap per mesh (meshes.py)


def convex_parts(path: Path, threshold: float) -> list[np.ndarray]:
    mesh = trimesh.load_mesh(path)
    result = coacd.run_coacd(  # the module's settings (meshes.py)
        coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)),
        threshold=threshold, max_convex_hull=MAX_PIECES, decimate=True, max_ch_vertex=256,
    )
    return [np.asarray(v, float) for v, _ in result]


def mesh_xml(name: str, v: np.ndarray) -> str:
    return f'<mesh name="{name}" vertex="{" ".join(f"{x:.6f}" for x in v.ravel())}"/>'


def scene_xml(parts: list[np.ndarray], board: dict[str, list[np.ndarray]], pos, yaw_deg: float) -> str:
    vols = [trimesh.convex.convex_hull(v).volume for v in parts]
    assets = "".join(mesh_xml(f"p{i}", v) for i, v in enumerate(parts))
    geoms = "".join(
        f'<geom type="mesh" mesh="p{i}" mass="{L.MASS * vol / sum(vols):.6f}" friction="{L.FRICTION} 0.005 0.0001"/>'
        for i, vol in enumerate(vols)
    )
    tiles = ""
    for p, pieces in board.items():
        cx, cy = L.POCKETS[p]
        assets += "".join(mesh_xml(f"b_{p}_{i}", v) for i, v in enumerate(pieces))
        tiles += "".join(f'<geom type="mesh" mesh="b_{p}_{i}" pos="{cx} {cy} {L.TABLE_TOP}"/>' for i in range(len(pieces)))
    return f"""
<mujoco>
  <compiler angle="degree"/>
  <option timestep="0.002"/>
  <asset>{assets}</asset>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <geom type="box" pos="0.5 0 {L.TABLE_TOP - 0.01}" size="0.45 0.65 0.01"/>
    {tiles}
    <body name="piece" pos="{pos[0]} {pos[1]} {pos[2]}" euler="0 0 {yaw_deg}">
      <freejoint/>
      {geoms}
    </body>
  </worldbody>
</mujoco>"""


def drop(parts, board, pos, yaw_deg):
    model = mujoco.MjModel.from_xml_string(scene_xml(parts, board, pos, yaw_deg))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=int(SIM_S / model.opt.timestep))
    x, y, z = data.qpos[:3]
    w, qx, qy, qz = data.qpos[3:7]
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))
    yaw = math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
    return x, y, z, tilt, yaw


def seated(result, pocket) -> bool:
    x, y, z, tilt, _ = result
    return math.dist((x, y), L.POCKETS[pocket]) < 0.012 and z < L.SEAT_Z + 0.004 and tilt < 6


def main() -> int:
    over_board_z = L.BOARD_TOP + 0.005 + L.BODY_H / 2  # body bottom 5 mm over the board's top
    failures = 0

    def check(ok: bool, label: str, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {label}{'  ' + detail if detail else ''}")

    board = {}
    for p in L.PIECES:
        board[p] = convex_parts(ROOT / "meshes" / f"board-{p}.stl", L.BOARD_THRESHOLD)
        check(len(board[p]) < MAX_PIECES, f"board-{p}: {len(board[p])} convex parts, under the module's cap of {MAX_PIECES}")

    for piece in L.PIECES:
        parts = convex_parts(ROOT / "meshes" / f"{piece}.stl", 0.05)
        print(f"{piece}: {len(parts)} convex parts")

        sx, sy = L.SPAWNS[piece]
        r = drop(parts, board, (sx, sy, L.STAND_Z + 0.001), 0)
        check(r[3] < 3 and abs(r[2] - L.STAND_Z) < 0.003, "stand", f"z {r[2] * 1000:.1f} mm, tilt {r[3]:.1f} deg")

        px, py = L.POCKETS[piece]
        r = drop(parts, board, (px, py, over_board_z), 0)
        check(seated(r, piece), "seat", f"z {r[2] * 1000:.1f} mm (seated {L.SEAT_Z * 1000:.0f}), tilt {r[3]:.1f} deg")

        r = drop(parts, board, (px + 0.003, py, over_board_z), 3)
        check(seated(r, piece), "tolerance 3 mm / 3 deg", f"z {r[2] * 1000:.1f} mm, tilt {r[3]:.1f} deg")

        envelope = 0  # how far off a release can be and still seat (worst of 8 directions)
        for mm in (1, 2, 3, 4, 5, 6):
            if all(
                seated(drop(parts, board, (px + mm / 1000 * math.cos(a), py + mm / 1000 * math.sin(a), over_board_z), 0), piece)
                for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)
            ):
                envelope = mm
            else:
                break
        print(f"  info  seats from any direction up to {envelope} mm off center")

        sym = L.SYMMETRY[piece]
        if sym:
            r = drop(parts, board, (px, py, over_board_z), sym / 2)
            check(not seated(r, piece), f"wrong yaw {sym / 2:.0f} deg rejected", f"z {r[2] * 1000:.1f} mm")

        seats = []
        for other in L.PIECES:
            if other == piece:
                continue
            ox, oy = L.POCKETS[other]
            for yaw in range(0, 180, 15):
                if seated(drop(parts, board, (ox, oy, over_board_z), yaw), other):
                    seats.append(f"{other}@{yaw}")
        check(not seats, "cross: rejected by every other pocket at every yaw", ", ".join(seats))

    print(f"\n{'ALL PASS' if not failures else f'{failures} FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
