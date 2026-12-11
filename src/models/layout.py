"""Shape sorter layout: one source of truth for piece sizes, the board and spawns.

All lengths in meters, world frame (x away from the arm base, z up).
tools/build_scene.py turns this into meshes and the machine config; run_task
reads the same numbers, so the config and the pass check never drift apart.
"""

TABLE_TOP = 0.005  # the table's top face, 5 mm over the floor (as in vision-pick)

# Every piece is a plain 40 mm tall prism. The 2F-85 grips its top 15 mm, so the
# fingertips stay above the board while the piece goes into its pocket.
BODY_H = 0.040
PIECE_H = BODY_H
MASS = 0.1  # kg
FRICTION = 1.5

# On the table a piece's center is here, both at its spawn and seated in its
# pocket (the pockets are cut through the board down to the table).
STAND_Z = TABLE_TOP + BODY_H / 2  # 0.025
SEAT_Z = STAND_Z

# The board: one square plate of four 160 mm tiles, one pocket per tile, each
# pocket the piece's outline cut through. The module splits every mesh into at
# most 16 convex parts, so each tile is its own mesh and every cut has straight
# edges (the round pocket is an octagon round the cylinder).
TILE = 0.160
BOARD_H = 0.020  # pocket depth; 20 mm of a seated piece stands proud
BOARD_TOP = TABLE_TOP + BOARD_H  # 0.025: a rejected piece rests here
BOARD_THRESHOLD = 0.02  # CoACD concavity for the tiles: tight, so pockets stay open

# Slack per side between a body and its pocket.
CLEAR = 0.004
CLEAR_PLUS = 0.005  # the plus's long arms turn a small yaw error into sideways error

# Body cross-sections. Chosen so no piece fits any other piece's pocket.
CYL_D = 0.050
RECT = (0.080, 0.040)  # long side along x at yaw 0
TRI_SIDE = 0.070  # equilateral, a vertex pointing +x at yaw 0
PLUS_L, PLUS_W = 0.070, 0.025  # arm tip to tip (inside the 2F-85's 85 mm opening), arm width

# Yaw symmetry in degrees: the piece fits its pocket every this many degrees.
# None: any yaw fits.
SYMMETRY = {"cylinder": None, "rectangle": 180.0, "triangle": 120.0, "plus": 90.0}

COLORS = {
    "cylinder": [0.85, 0.10, 0.10],  # red
    "rectangle": [0.10, 0.60, 0.20],  # green
    "triangle": [0.10, 0.35, 0.85],  # blue
    "plus": [0.95, 0.75, 0.05],  # yellow
}
BOARD_COLOR = [0.78, 0.66, 0.48]  # wood

PIECES = list(SYMMETRY)

# Pocket centers: the tile centers of a 320 mm board centered at (0.50, 0.26).
POCKETS = {
    "cylinder": (0.42, 0.18),
    "rectangle": (0.58, 0.18),
    "triangle": (0.42, 0.34),
    "plus": (0.58, 0.34),
}
# Spawns on the table in front of the board, 160 mm apart so the open 2F-85 clears a neighbour.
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


def clearance(piece: str) -> float:
    return CLEAR_PLUS if piece == "plus" else CLEAR


# ---- Endless mode (the shape-sorter-endless machine) ----
# The same board raised on legs with its pockets cut through: a piece dropped in its
# pocket falls onto a 30 degree, low-friction ramp under the board and slides into a
# guarded tray in front, where the robot picks it again. Two of each shape share the
# ramp's two lanes (one per column of pockets), so pieces can collide, tip and jam.
ENDLESS_COPIES = 2
ENDLESS_PIECES = [f"{kind}-{i}" for i in range(1, ENDLESS_COPIES + 1) for kind in PIECES]
ENDLESS_POINTS = {"cylinder": 10, "rectangle": 15, "plus": 20, "triangle": 25}

PIECE_FRICTION_ENDLESS = 0.3  # MuJoCo uses the larger of two frictions, so pieces must be slippery too
RAMP_FRICTION = 0.05
RAMP_DEG = 30.0  # steep enough that pieces slide down on their base instead of tumbling
RAMP_X = (0.28, 0.72)
RAMP_LOW_Y = 0.04  # the ramp meets the table here
RAMP_HIGH_Y = 0.46  # past the back row of pockets
RAMP_T = 0.010
TRAY = (0.20, 0.80, -0.42, RAMP_LOW_Y)  # x0, x1, y0, y1 inside the guards: wider than the ramp, so the open gripper clears them
GUARD_H = 0.060
GUARD_T = 0.010
RAIL_H = 0.060  # side rails along the ramp, this tall over its surface


def ramp_z(y: float) -> float:
    """The ramp's top surface height at y."""
    import math
    return TABLE_TOP + max(0.0, y - RAMP_LOW_Y) * math.tan(math.radians(RAMP_DEG))


# A piece's top clears the board as it slides out from under the back row.
ENDLESS_BOARD_BOTTOM = ramp_z(max(c[1] for c in POCKETS.values()) + 0.06) + BODY_H + 0.010
ENDLESS_BOARD_TOP = ENDLESS_BOARD_BOTTOM + BOARD_H
LEG_W = 0.020
LEGS = [(x, y) for x in (0.34, 0.66) for y in (0.10, 0.42)]  # the board's corners, outside the lanes

# Starting spots in the tray, clear of where the lanes deliver pieces (y ~ -0.05) and
# 100 mm from the side guards.
ENDLESS_SPAWNS = [(x, y) for y in (-0.20, -0.33) for x in (0.30, 0.43, 0.57, 0.70)]

# Each piece's footprint (x, y at yaw 0) and the radius it sweeps, for the planner and nudging.
FOOTPRINT = {"cylinder": (CYL_D, CYL_D), "rectangle": RECT, "triangle": (TRI_SIDE * 3 ** 0.5 / 2, TRI_SIDE), "plus": (PLUS_L, PLUS_L)}
RADIUS = {"cylinder": CYL_D / 2, "rectangle": (RECT[0] ** 2 + RECT[1] ** 2) ** 0.5 / 2, "triangle": TRI_SIDE / 3 ** 0.5, "plus": PLUS_L / 2}

# The scoreboard: one row of tally tiles per shape on the table in front of the tray (nearest
# the scene camera), each row led by a small fixed model of its shape. A scored drop slides the
# next tile into its row; until then the tiles wait off the table.
SCORE_MAX = 10  # tiles per row
SCORE_TILE = (0.018, 0.018, 0.008)
SCORE_PITCH = 0.024
SCORE_X0 = 0.31  # the first tile; the shape model sits before it
SCORE_LABEL_X = 0.265
SCORE_LABEL_SCALE = 0.4
SCORE_ROWS = {"cylinder": -0.475, "rectangle": -0.515, "triangle": -0.555, "plus": -0.595}
TALLY = [f"tally-{kind}-{i}" for kind in PIECES for i in range(SCORE_MAX)]


def tally_bank(kind: str, i: int) -> tuple[float, float, float]:
    """Where an unscored tile waits: on the floor, off the table and out of the camera's view."""
    return (-0.40 - 0.03 * i, 1.0 + 0.05 * PIECES.index(kind), SCORE_TILE[2] / 2 + 0.001)


def tally_slot(kind: str, i: int) -> tuple[float, float, float]:
    return (SCORE_X0 + SCORE_PITCH * i, SCORE_ROWS[kind], TABLE_TOP + SCORE_TILE[2] / 2 + 0.001)


def kind_of(piece: str) -> str:
    """'triangle-2' -> 'triangle'; a plain kind maps to itself."""
    return piece.split("-")[0]
