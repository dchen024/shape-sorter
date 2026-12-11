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
