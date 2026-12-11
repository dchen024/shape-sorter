"""Shape sorter layout: one source of truth for piece sizes, pockets and spawns.

All lengths in meters, world frame (x away from the arm base, z up).
build_scene.py turns this into meshes and the machine config; run_task reads
the same numbers, so the config and the pass check never drift apart.
"""

import math

TABLE_TOP = 0.005  # the table's top face, 5 mm over the floor (as in vision-pick)

# Every piece: a 30 mm tall body with a square knob on each end.
BODY_H = 0.030
KNOB_W = 0.026  # square, so the piece can't spin in the fingers
KNOB_H = 0.012
PIECE_H = BODY_H + 2 * KNOB_H  # 54 mm tip to tip
MASS = 0.1  # kg
FRICTION = 1.5

# A piece standing on its bottom knob has its center here.
STAND_Z = TABLE_TOP + KNOB_H + BODY_H / 2  # 0.032

# Pockets: walls on the table, CLEAR of slack per side around the body.
CLEAR = 0.004
CLEAR_PLUS = 0.005  # the plus's long arms turn a small yaw error into sideways error
WALL_T = 0.006  # >= 5 mm, so the planner can't step past a wall
WALL_H = 0.030

# Body cross-sections. Chosen so no piece fits any other piece's pocket.
CYL_D = 0.050
RECT = (0.080, 0.040)  # long side along x at yaw 0
TRI_SIDE = 0.070  # equilateral, a vertex pointing +x at yaw 0
PLUS_L, PLUS_W = 0.080, 0.025  # arm tip to tip, arm width

# Yaw symmetry in degrees: the piece fits its pocket every this many degrees.
# None: any yaw fits.
SYMMETRY = {"cylinder": None, "rectangle": 180.0, "triangle": 120.0, "plus": 90.0}

COLORS = {
    "cylinder": [0.85, 0.10, 0.10],  # red
    "rectangle": [0.10, 0.60, 0.20],  # green
    "triangle": [0.10, 0.35, 0.85],  # blue
    "plus": [0.95, 0.75, 0.05],  # yellow
}

PIECES = list(SYMMETRY)

# Pocket centers (the board) and spawn points, 160 mm apart so the open
# 2F-85 clears a neighbour.
POCKETS = {
    "cylinder": (0.42, 0.18),
    "rectangle": (0.58, 0.18),
    "triangle": (0.42, 0.34),
    "plus": (0.58, 0.34),
}
SPAWNS = {
    "plus": (0.42, -0.18),
    "triangle": (0.58, -0.18),
    "rectangle": (0.42, -0.34),
    "cylinder": (0.58, -0.34),
}


def yaw_error_deg(yaw_deg: float, target_deg: float, symmetry: float | None) -> float:
    """Smallest yaw difference, counting the piece's symmetry."""
    if symmetry is None:
        return 0.0
    d = (yaw_deg - target_deg) % symmetry
    return min(d, symmetry - d)


def walls(piece: str) -> list[dict]:
    """The pocket's walls as boxes in the pocket's frame:
    {"x", "y" (center), "lx", "ly" (size along the box's own axes), "yaw_deg"}."""
    t = WALL_T
    out = []
    if piece == "cylinder":
        # an octagon round the cylinder; its inner apothem is radius + CLEAR
        a = CYL_D / 2 + CLEAR + t / 2
        side = 2 * (a + t / 2) * math.tan(math.pi / 8)  # outer side, so corners close
        for k in range(8):
            th = k * math.pi / 4
            out.append({"x": a * math.cos(th), "y": a * math.sin(th), "lx": t, "ly": side, "yaw_deg": math.degrees(th)})
    elif piece == "rectangle":
        hx, hy = RECT[0] / 2 + CLEAR, RECT[1] / 2 + CLEAR
        for s in (-1, 1):
            out.append({"x": s * (hx + t / 2), "y": 0, "lx": t, "ly": 2 * (hy + t), "yaw_deg": 0})
            out.append({"x": 0, "y": s * (hy + t / 2), "lx": 2 * hx, "ly": t, "yaw_deg": 0})
    elif piece == "triangle":
        # inradius grows by CLEAR; outward edge normals at 60, 180, 300 deg (vertex at +x)
        r = TRI_SIDE / (2 * math.sqrt(3)) + CLEAR + t / 2
        side = 2 * math.sqrt(3) * (r + t / 2)  # outer edge length
        for th_deg in (60, 180, 300):
            th = math.radians(th_deg)
            out.append({"x": r * math.cos(th), "y": r * math.sin(th), "lx": t, "ly": side, "yaw_deg": th_deg})
    elif piece == "plus":
        L, w = PLUS_L / 2 + CLEAR_PLUS, PLUS_W / 2 + CLEAR_PLUS
        for k in range(4):  # each arm: an end cap, then its two sides
            th = k * math.pi / 2
            c, s = math.cos(th), math.sin(th)

            def put(x, y, lx, ly):
                out.append({"x": c * x - s * y, "y": s * x + c * y, "lx": lx, "ly": ly, "yaw_deg": math.degrees(th)})

            put(L + t / 2, 0, t, 2 * (w + t))
            for side in (-1, 1):
                put((w + L) / 2, side * (w + t / 2), L - w, t)
    else:
        raise ValueError(piece)
    return out
