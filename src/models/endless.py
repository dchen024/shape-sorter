"""The endless shape sorter: the same robot and grasps, on the shape-sorter-endless machine.

The board stands on legs with its pockets cut through. A piece dropped in its pocket
falls onto a 30 degree ramp under the board and slides into a guarded tray, where the
robot can pick it again. Two of each shape share the ramp's two lanes, with no rules
about who goes when: pieces collide, tip over and pile up, and sooner or later nothing
left in the tray can be picked from above. That's a jam.

    {"command": "reset"}                 -> the 8 pieces scattered in the tray (seedable, as in the normal model)
    {"command": "run"}                   -> a timed trial (default 180 s): sorts until it jams, loses a piece or runs
                                            out of time. Passes when every piece went through its hole at least once
                                            (a full lap) and none left the table.
    {"command": "run", "seconds": 120}   -> the same with another time limit
    {"command": "start"}                 -> sorts forever in the background (until stop, a jam or a lost piece)
    {"command": "stop"}                  -> stops it
    {"command": "status"}                -> the live scoreboard while it runs, else the last result
    {"command": "tip", "piece": "cylinder-1"}    -> knock a piece over (to test or show off righting)
    {"command": "right", "piece": "cylinder-1"}  -> stand a tipped piece back up

Points per drop: cylinder 10, rectangle 15, plus 20, triangle 25.
"""

import asyncio
import math
import random
import time
from typing import ClassVar, Mapping, Optional, Sequence

from viam.logging import getLogger
from viam.proto.common import Geometry, Pose, RectangularPrism, Vector3
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes

from models import layout as L
from models.simjam_test import SimJamTest, quat_z

LOGGER = getLogger(__name__)

ENDLESS_CARRY_MM = 380  # over the raised board (top at ~283 mm) with a piece hanging under the fingers
DROP_SETTLE_S = 1.5  # after letting go, wait this long for the piece to fall and slide
CLEAR_MM = 25  # edge-to-edge gap to a neighbour the open gripper needs (its pads are ~22 mm wide, 8 mm thick)
WALL_CLEAR_MM = 55  # a piece's centre this close to a tray guard leaves no room for the open fingers
NUDGE_MM = (30, 60)  # push a crowded piece this far (at least, at most)
NUDGE_Z_MM = 30  # gripper frame height while pushing: the closed fingertips ~12 mm over the table
MAX_NUDGES_IN_A_ROW = 6  # this many nudges or rightings without a drop is a jam too
# Righting a piece that lies on its side (cylinder, plus): grip it across its middle at its
# centre height, offset RIGHT_OFFSET_M toward one end, lift, turn the gripper to point sideways
# along the piece's axis (that end swings up), and let go RIGHT_DROP_M over the table.
RIGHT_OFFSET_M = 0.010
RIGHT_LIFT_MM = 200
RIGHT_DROP_M = 0.025
RIGHT_SPOT_CLEAR_M = 0.10  # another spot to stand it up needs this much room round it
RIGHT_BODY_REACH_M = 0.20  # pointing sideways, the gripper body reaches this far behind the piece
FIXABLE = {"cylinder": "lying", "plus": "lying", "rectangle": "on end"}  # the triangle lying down can't be gripped
JAM_CHECKS = 3  # this many looks in a row with nothing pickable is a jam
JAM_WAIT_S = 1.0  # between those looks, in case pieces are still sliding
MAX_GAP_S = 60  # or this long without a drop
DEFAULT_SECONDS = 180


def rot(q: Sequence[float]) -> list[list[float]]:
    w, x, y, z = q
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def upright(kind: str, q: Sequence[float]) -> bool:
    """Can it be gripped from above and dropped through its hole? Its prism axis must be
    vertical (either way up). The rectangle may also lie on a long side: its 40 x 40 section
    makes that the same box."""
    up = [abs(v) for v in rot(q)[2]]
    c = math.cos(math.radians(10))
    return up[2] > c or (kind == "rectangle" and up[1] > c)


def tip_state(kind: str, q: Sequence[float]) -> tuple[str, tuple[float, float]]:
    """("upright" | "lying" | "on end" | "tilted", the piece's axis projected on the table).
    lying: its prism axis is level. on end: the rectangle standing on a 40 x 40 face."""
    if upright(kind, q):
        return "upright", (0.0, 0.0)
    r = rot(q)
    ax, ay, az = r[0][2], r[1][2], r[2][2]  # the piece's own z axis (its prism axis) in the world
    n = math.hypot(ax, ay) or 1.0
    if kind == "rectangle" and abs(r[2][0]) > math.cos(math.radians(10)):  # its 80 mm side is vertical
        return "on end", (0.0, 0.0)
    if abs(az) < math.sin(math.radians(15)):
        return "lying", (ax / n, ay / n)
    return "tilted", (ax / n, ay / n)


class Endless(SimJamTest):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "shape-sorter"), "endless")

    carry_mm = ENDLESS_CARRY_MM
    loop_task: Optional[asyncio.Task] = None
    failed: set = set()
    board: Optional[dict] = None  # the live scoreboard

    # ---- hooks ----

    def kind(self, piece: str) -> str:
        return L.kind_of(piece)

    def release_bottom_mm(self) -> float:
        return L.ENDLESS_BOARD_TOP * 1000 - 5  # 5 mm into the raised pocket

    # ---- where things are ----

    async def raw(self, piece: str) -> dict:
        p = (await self.world.do_command({"command": "get_prop_pose", "prop": piece}))["pose"]
        return {"pos": p["position"], "q": p["orientation_wxyz"]}

    def where(self, piece: str, r: dict) -> str:
        x, y, z = r["pos"]
        x0, x1, y0, y1 = L.TRAY
        if z < L.TABLE_TOP - 0.02 or not (0.05 < x < 0.95 and -0.65 < y < 0.65):
            return "lost"  # off the table
        if z > L.ENDLESS_BOARD_BOTTOM:
            return "board"  # stuck on top of the board
        if x0 < x < x1 and y0 < y < y1 and z < 0.06:
            return "tray"
        return "ramp"  # on the ramp or piled up on it

    async def survey(self) -> dict[str, dict]:
        out = {}
        for n in L.ENDLESS_PIECES:
            r = await self.raw(n)
            r["where"] = self.where(n, r)
            r["upright"] = upright(self.kind(n), r["q"])
            r["tip"], r["axis"] = tip_state(self.kind(n), r["q"])
            out[n] = r
        return out

    def gap_mm(self, n: str, s: dict[str, dict]) -> tuple[float, Optional[tuple[float, float]]]:
        """The tightest clearance around piece n and the direction to push it for more room:
        edge to edge to its nearest neighbour, or from its centre to the nearest tray guard."""
        x, y = s[n]["pos"][:2]
        r = L.RADIUS[self.kind(n)]
        best, away = 1e9, None
        for m, o in s.items():
            if m == n or o["where"] == "lost":
                continue
            ox, oy = o["pos"][:2]
            d = math.dist((x, y), (ox, oy))
            gap = (d - r - L.RADIUS[self.kind(m)]) * 1000
            if gap < best:
                best, away = gap, ((x - ox) / (d or 1), (y - oy) / (d or 1))
        x0, x1, y0, _ = L.TRAY
        for wall, normal in ((x - x0, (1, 0)), (x1 - x, (-1, 0)), (y - y0, (0, 1))):
            gap = (wall * 1000 - WALL_CLEAR_MM) + CLEAR_MM  # on the same scale as the neighbour gap
            if gap < best:
                best, away = gap, normal
        return best, away

    def classify(self, s: dict[str, dict]) -> tuple[list[str], list[str], list[str]]:
        """(pickable, fixable, crowded): upright pieces the gripper can take now (in the tray, or
        stuck on the board); tipped pieces it can right now; and tray pieces, upright or tipped,
        that need a nudge for room first. Pieces whose last pick or righting failed count as crowded."""
        ok, fixable, crowded = [], [], []
        for n, r in s.items():
            if r["where"] == "board" and r["upright"]:
                ok.append(n)
                continue
            if r["where"] != "tray":
                continue
            roomy = n not in self.failed and self.gap_mm(n, s)[0] >= CLEAR_MM
            if r["upright"]:
                (ok if roomy else crowded).append(n)
            elif FIXABLE.get(self.kind(n)) == r["tip"]:
                (fixable if roomy else crowded).append(n)
            elif not roomy:
                crowded.append(n)  # an unfixable tipped piece still gets pushed aside to make room
        return ok, fixable, crowded

    def fairest(self, names: list[str], rng: random.Random) -> str:
        """Even picking: the shape with the fewest drops so far, then its copy with the fewest."""
        b = self.board
        return min(names, key=lambda n: (b["by_shape"][self.kind(n)], b["lap"][n], rng.random()))

    def obstacles(self, poses: dict[str, dict], skip: str) -> list[Geometry]:
        """The other pieces as their own footprint (turned with them), not a big box, so a close
        neighbour doesn't block a grasp that really fits."""
        out = []
        for name, p in poses.items():
            if name == skip:
                continue
            fx, fy = L.FOOTPRINT[self.kind(name)]
            out.append(Geometry(
                center=Pose(x=p["x"] * 1000, y=p["y"] * 1000, z=p["z"] * 1000, o_z=1, theta=p["yaw"]),
                box=RectangularPrism(dims_mm=Vector3(x=fx * 1000 + 6, y=fy * 1000 + 6, z=L.BODY_H * 1000 + 6)),
                label=f"piece-{name}",
            ))
        return out

    async def nudge(self, n: str, s: dict[str, dict], z_mm: float = NUDGE_Z_MM,
                    direction: Optional[tuple[float, float]] = None, push_m: Optional[float] = None) -> None:
        """Push piece n with the fingers closed, away from what crowds it and a little toward the
        middle of the tray, so the open gripper fits round it next time. If the way in is blocked,
        try turning the push 45, 90 and 180 degrees."""
        x, y = s[n]["pos"][:2]
        gap, away = self.gap_mm(n, s)
        x0, x1, y0, y1 = L.TRAY
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.05
        tx, ty = cx - x, cy - y
        tn = math.hypot(tx, ty) or 1
        if direction is None:
            ax, ay = away or (tx / tn, ty / tn)
            direction = (0.7 * ax + 0.3 * tx / tn, 0.7 * ay + 0.3 * ty / tn)
        base = math.atan2(direction[1], direction[0])
        push = push_m if push_m is not None else min(NUDGE_MM[1], max(NUDGE_MM[0], CLEAR_MM - gap + 15)) / 1000
        back = L.RADIUS[self.kind(n)] + 0.025  # start this far behind the piece's centre
        poses = {m: await self.pose(m) for m in L.ENDLESS_PIECES}
        others = self.obstacles(poses, skip=n)
        await self.gripper.grab()  # closed: a flat paddle
        error = None
        for turn in (0, 45, -45, 90, -90, 180):
            a = base + math.radians(turn)
            dx, dy = math.cos(a), math.sin(a)
            sx, sy = x - dx * back, y - dy * back
            if not (x0 + 0.02 < sx < x1 - 0.02 and y0 + 0.02 < sy):  # the start must be inside the tray
                continue
            theta = math.degrees(a)  # fingers across the push, so they push flat
            try:
                await self.move(sx, sy, z_mm + 80, theta, others)
                await self.move(sx, sy, z_mm, theta, others)
            except Exception as e:
                error = e
                continue
            ex, ey = sx + dx * (back + push - L.RADIUS[self.kind(n)]), sy + dy * (back + push - L.RADIUS[self.kind(n)])
            await self.move(ex, ey, z_mm, theta, [])  # straight through where the piece is
            await self.move(ex, ey, z_mm + 80, theta, [])
            await self.gripper.open()
            return
        await self.gripper.open()
        raise error or RuntimeError("no way in to push it")

    def free_spot(self, s: dict[str, dict], skip: str) -> Optional[tuple[float, float]]:
        """The tray spot farthest from every other piece and the guards, if it's roomy enough."""
        x0, x1, y0, _ = L.TRAY
        best, spot = 0.0, None
        for i in range(7):
            for j in range(4):
                px, py = x0 + 0.08 + i * (x1 - x0 - 0.16) / 6, y0 + 0.08 + j * 0.07
                room = min([math.dist((px, py), o["pos"][:2]) for m, o in s.items() if m != skip and o["where"] != "lost"]
                           + [px - x0 + 0.05, x1 - px + 0.05, py - y0 + 0.05])
                if room > best:
                    best, spot = room, (px, py)
        return spot if best >= RIGHT_SPOT_CLEAR_M else None

    async def right(self, n: str, s: dict[str, dict]) -> bool:
        """Stand a tipped piece back up. A rectangle on its end gets pushed over onto a long side.
        A cylinder or plus lying down gets gripped across its middle, lifted, turned upright by
        pointing the gripper sideways, and set down on its end. Returns whether it's upright now."""
        kind, r = self.kind(n), s[n]
        x, y, z = r["pos"]
        if r["tip"] == "on end":
            x0, x1, y0, y1 = L.TRAY
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.05
            d = math.hypot(cx - x, cy - y) or 1
            top_mm = (z + L.RECT[0] / 2) * 1000
            await self.nudge(n, s, z_mm=top_mm - 20 + 17.7, direction=((cx - x) / d, (cy - y) / d), push_m=0.06)
        else:
            ax, ay = r["axis"]
            # Which end goes up decides where the sideways gripper body ends up: behind the piece,
            # along -sign*axis. Pick the side with fewer pieces in that strip.
            def blockers(sign: float) -> int:
                count = 0
                for m, o in s.items():
                    if m == n or o["where"] == "lost":
                        continue
                    dx, dy = o["pos"][0] - x, o["pos"][1] - y
                    along = -(dx * ax + dy * ay) * sign
                    across = abs(-dx * ay + dy * ax)
                    count += 0.0 < along < RIGHT_BODY_REACH_M and across < 0.07
                return count
            sign = 1.0 if blockers(1.0) <= blockers(-1.0) else -1.0
            cxv, cyv = -ay, ax  # close the fingers across the piece, square to its axis
            theta = 180 - math.degrees(math.atan2(cyv, cxv))  # pointing down, the finger axis sits at 180 - theta
            gx, gy = x + sign * ax * RIGHT_OFFSET_M, y + sign * ay * RIGHT_OFFSET_M  # toward the end that swings up
            grip_mm = z * 1000  # its centre height: the parallel pads meet it at its widest
            poses = {m: await self.pose(m) for m in L.ENDLESS_PIECES}
            others = self.obstacles(poses, skip=n)
            await self.gripper.open()
            await self.move(gx, gy, grip_mm + 80, theta, others)
            await self.move(gx, gy, grip_mm, theta, others)
            await self.gripper.grab()
            await asyncio.sleep(0.3)
            await self.move(gx, gy, RIGHT_LIFT_MM, theta, others)
            if (await self.raw(n))["pos"][2] < z + 0.05:
                await self.gripper.open()
                return False
            # Point the gripper along sign*axis (theta sign*90 keeps the fingers across the piece):
            # the gripped end swings up and the piece hangs upright. Stand it where it lay, else in
            # the roomiest free spot; if neither plans, put it back down where it was.
            ov = (sign * ax, sign * ay, 0.0)
            th = 90.0 * sign
            place_mm = (L.TABLE_TOP + RIGHT_DROP_M + L.BODY_H / 2 + RIGHT_OFFSET_M) * 1000
            spots = [(x, y)]
            free = self.free_spot(s, skip=n)
            if free:
                spots.append(free)
            placed = None
            for sx, sy in spots:
                try:
                    await self.move(sx, sy, RIGHT_LIFT_MM, th, others, ov=ov)
                    await self.move(sx, sy, place_mm, th, others, ov=ov)
                    placed = (sx, sy)
                    break
                except Exception as e:
                    LOGGER.info("right %s: can't stand it at (%.0f, %.0f): %s", n, sx * 1000, sy * 1000, str(e)[:160])
            if placed is None:
                await self.move(gx, gy, grip_mm + 5, theta, others)  # back down where it lay
                await self.gripper.open()
                await self.move(gx, gy, grip_mm + 80, theta, [])
                return False
            await self.gripper.open()
            await asyncio.sleep(0.5)
            bx, by = placed[0] - sign * ax * 0.06, placed[1] - sign * ay * 0.06
            await self.move(bx, by, place_mm, th, [], ov=ov)  # back the fingers out
            await self.move(bx, by, place_mm + 150, th, [], ov=ov)
        await asyncio.sleep(0.5)
        return upright(kind, (await self.raw(n))["q"])

    async def hide_tiles(self) -> None:
        """Park the unscored scoreboard tiles far off the table, out of the camera's view."""
        for name in L.TALLY:
            kind, i = name.split("-")[1], int(name.split("-")[2])
            await self.world.do_command({
                "command": "set_prop_pose", "prop": name,
                "position": [-3.0 - 0.03 * i, 3.0 + 0.05 * L.PIECES.index(kind), L.SCORE_TILE[2] / 2 + 0.001],
                "orientation_wxyz": [1, 0, 0, 0],
            })

    async def tally(self, kind: str) -> None:
        """Slide the next scoreboard tile into this shape's row."""
        i = self.board["by_shape"][kind] - 1
        if i < L.SCORE_MAX:
            await self.world.do_command({
                "command": "set_prop_pose", "prop": f"tally-{kind}-{i}",
                "position": list(L.tally_slot(kind, i)), "orientation_wxyz": [1, 0, 0, 0],
            })

    # ---- the loop ----

    def new_board(self, seconds: Optional[float]) -> dict:
        return {
            "running": True, "state": "sorting", "seconds": seconds, "elapsed_s": 0.0,
            "drops": 0, "points": 0, "by_shape": {k: 0 for k in L.PIECES},
            "lap": {n: 0 for n in L.ENDLESS_PIECES}, "misses": 0, "nudges": 0, "righted": 0, "right_fails": 0, "lost": [],
            "longest_gap_s": 0.0, "last": "",
        }

    async def sort_loop(self, seconds: Optional[float], seed: int) -> dict:
        b = self.board = self.new_board(seconds)
        rng = random.Random(seed)
        start = last_drop = time.monotonic()
        empty_looks = nudges_in_a_row = 0
        self.failed = set()
        while True:
            now = time.monotonic()
            b["elapsed_s"] = round(now - start, 1)
            if seconds is not None and now - start > seconds:
                b["state"] = "time up"
                break
            if now - last_drop > MAX_GAP_S:
                b["state"] = f"jammed: no drop for {MAX_GAP_S} s"
                break
            s = await self.survey()
            lost = [n for n, r in s.items() if r["where"] == "lost"]
            if lost:
                b["lost"] = lost
                b["state"] = f"lost: {', '.join(lost)} left the table"
                break
            cands, fixable, crowded = self.classify(s)
            if not cands and fixable and nudges_in_a_row < MAX_NUDGES_IN_A_ROW:
                n = self.fairest(fixable, rng)  # stand a tipped piece back up
                try:
                    ok = await self.right(n, s)
                except Exception as e:
                    LOGGER.warning("right %s: %s", n, e)
                    await self.gripper.open()
                    ok = False
                if ok:
                    b["righted"] += 1
                    b["last"] = f"stood {n} back up"
                else:
                    b["right_fails"] += 1
                    b["last"] = f"couldn't stand {n} up"
                    self.failed.add(n)  # nudge it next, in case it was boxed in
                nudges_in_a_row += 1
                continue
            if not cands and crowded and nudges_in_a_row < MAX_NUDGES_IN_A_ROW:
                n = self.fairest(crowded, rng)  # make room, then look again
                try:
                    await self.nudge(n, s)
                    b["nudges"] += 1
                    b["last"] = f"nudged {n} for room"
                except Exception as e:
                    LOGGER.warning("nudge %s: %s", n, e)
                    await self.gripper.open()
                    b["last"] = f"couldn't nudge {n}: {type(e).__name__}"
                nudges_in_a_row += 1
                self.failed.discard(n)
                continue
            if not cands:
                empty_looks += 1
                if empty_looks >= JAM_CHECKS:
                    tipped = sum(1 for r in s.values() if not r["upright"])
                    stuck = sum(1 for r in s.values() if r["where"] == "ramp")
                    b["state"] = f"jammed: nothing pickable ({tipped} tipped over, {len(crowded)} too crowded, {stuck} stuck on the ramp)"
                    break
                await asyncio.sleep(JAM_WAIT_S)
                continue
            empty_looks = 0
            on_board = [n for n in cands if s[n]["where"] == "board"]
            piece = on_board[0] if on_board else self.fairest(cands, rng)  # a piece stuck on the board blocks a hole: clear it first
            kind = self.kind(piece)
            poses = {n: await self.pose(n) for n in L.ENDLESS_PIECES}
            try:
                r = await self.pick_and_place(piece, kind, poses)
            except Exception as e:
                LOGGER.warning("%s: %s", piece, e)
                await self.gripper.open()
                b["misses"] += 1
                b["last"] = f"{piece}: {type(e).__name__}"
                self.failed.add(piece)  # nudge it before trying again
                continue
            if not r["held"]:
                b["misses"] += 1
                b["last"] = f"{piece}: couldn't grip it"
                self.failed.add(piece)
                continue
            await asyncio.sleep(DROP_SETTLE_S)
            if (await self.raw(piece))["pos"][2] < L.ENDLESS_BOARD_BOTTOM:  # it fell through its hole
                now = time.monotonic()
                b["longest_gap_s"] = round(max(b["longest_gap_s"], now - last_drop), 1)
                last_drop = now
                b["drops"] += 1
                b["points"] += L.ENDLESS_POINTS[kind]
                b["by_shape"][kind] += 1
                b["lap"][piece] += 1
                b["last"] = f"{piece} +{L.ENDLESS_POINTS[kind]}"
                nudges_in_a_row = 0
                await self.tally(kind)
            else:
                b["misses"] += 1
                b["last"] = f"{piece}: didn't go through"
        b["running"] = False
        b["elapsed_s"] = round(time.monotonic() - start, 1)
        return b

    def result(self, b: dict) -> dict:
        lap_done = all(v > 0 for v in b["lap"].values())
        passed = lap_done and not b["lost"]
        rate = b["drops"] / b["elapsed_s"] * 60 if b["elapsed_s"] else 0.0
        summary = (
            f"{'lap complete' if lap_done else 'lap incomplete'}: {sum(v > 0 for v in b['lap'].values())}/{len(b['lap'])} pieces sorted; "
            f"{b['drops']} drops, {b['points']} pts in {b['elapsed_s']:.0f} s ({rate:.1f}/min); stopped: {b['state']}"
        )
        metrics = {k: b[k] for k in ("drops", "points", "by_shape", "lap", "misses", "nudges", "righted", "right_fails", "lost", "longest_gap_s", "state")}
        metrics["drops_per_min"] = round(rate, 2)
        return {"passed": passed, "summary": summary, "metrics": metrics}

    # ---- commands ----

    async def reset(self, command: Mapping[str, ValueTypes]) -> dict:
        if self.loop_task and not self.loop_task.done():
            return {"reset": False, "error": "running: send stop first"}
        await self.gripper.open()
        await self.world.do_command({"command": "reset"})
        await self.hide_tiles()
        self.last_result, self.board = None, None
        if command.get("random") is False:
            return {"reset": True, "seed": None}
        seed = int(command.get("seed", random.randrange(10_000)))
        rng = random.Random(seed)
        for piece, (sx, sy) in zip(L.ENDLESS_PIECES, L.ENDLESS_SPAWNS):
            await self.world.do_command({
                "command": "set_prop_pose", "prop": piece,
                "position": [sx + rng.uniform(-0.01, 0.01), sy + rng.uniform(-0.01, 0.01), L.STAND_Z + 0.001],
                "orientation_wxyz": quat_z(rng.uniform(-180, 180)),
            })
        self.seed = seed
        return {"reset": True, "seed": seed}

    async def run_task(self, command: Mapping[str, ValueTypes]) -> dict:
        if self.loop_task and not self.loop_task.done():
            return {"passed": False, "summary": "running in the background: send stop first", "metrics": {}}
        seconds = float(command.get("seconds", DEFAULT_SECONDS))
        b = await self.sort_loop(seconds, getattr(self, "seed", None) or 0)
        return self.result(b)

    async def start(self) -> dict:
        if self.loop_task and not self.loop_task.done():
            return {"started": False, "error": "already running"}

        async def forever():
            try:
                b = await self.sort_loop(None, getattr(self, "seed", None) or 0)
                self.last_result = self.result(b)
            except asyncio.CancelledError:
                if self.board:
                    self.board["running"], self.board["state"] = False, "stopped"
                    self.last_result = self.result(self.board)
                await self.gripper.open()
                raise

        self.loop_task = asyncio.create_task(forever())
        return {"started": True}

    async def stop(self) -> dict:
        if not (self.loop_task and not self.loop_task.done()):
            return {"stopped": False, "error": "not running"}
        self.loop_task.cancel()
        try:
            await self.loop_task
        except asyncio.CancelledError:
            pass
        return {"stopped": True, **(self.last_result or {})}

    async def status(self) -> dict:
        if self.board and self.board["running"]:
            return {"running": True, **self.result(self.board)}
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "start":
            return await self.start()
        if cmd == "stop":
            return await self.stop()
        if cmd in ("tip", "right"):  # demo and test: knock a piece over, or stand it back up
            if self.loop_task and not self.loop_task.done():
                return {"error": "running: send stop first"}
            n = str(command.get("piece", "cylinder-1"))
            if n not in L.ENDLESS_PIECES:
                return {"error": f"unknown piece {n!r}; one of {L.ENDLESS_PIECES}"}
            if cmd == "tip":
                r = await self.raw(n)
                x, y = r["pos"][:2]
                kind = self.kind(n)
                h = math.sqrt(0.5)
                q, z = ([h, 0.0, h, 0.0], L.TABLE_TOP + L.RECT[0] / 2) if kind == "rectangle" else (
                    [h, h, 0.0, 0.0], L.TABLE_TOP + {"cylinder": L.CYL_D / 2, "plus": L.PLUS_L / 2, "triangle": L.TRI_SIDE / 2}[kind])
                await self.world.do_command({"command": "set_prop_pose", "prop": n, "position": [x, y, z + 0.005], "orientation_wxyz": q})
                await asyncio.sleep(1.0)
                r = await self.raw(n)
                return {"tipped": n, "state": tip_state(kind, r["q"])[0]}
            s = await self.survey()
            if s[n]["tip"] == "upright":
                return {"righted": False, "error": f"{n} is already upright"}
            if FIXABLE.get(self.kind(n)) != s[n]["tip"]:
                return {"righted": False, "error": f"{n} is {s[n]['tip']}: this gripper can't stand that up"}
            if not hasattr(self, "failed"):
                self.failed = set()
            try:
                ok = await self.right(n, s)
            except Exception as e:
                await self.gripper.open()
                return {"righted": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            return {"righted": ok, "state": tip_state(self.kind(n), (await self.raw(n))["q"])[0]}
        if cmd in ("reset", "run", "status"):
            return await super().do_command(command, timeout=timeout, **kwargs)
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run, start, stop, status, tip or right.")
