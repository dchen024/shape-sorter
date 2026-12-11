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

Points per drop: cylinder 10, rectangle 15, plus 20, triangle 25.
"""

import asyncio
import math
import random
import time
from typing import ClassVar, Mapping, Optional, Sequence

from viam.logging import getLogger
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes

from models import layout as L
from models.simjam_test import SimJamTest, quat_z

LOGGER = getLogger(__name__)

ENDLESS_CARRY_MM = 380  # over the raised board (top at ~283 mm) with a piece hanging under the fingers
DROP_SETTLE_S = 1.5  # after letting go, wait this long for the piece to fall and slide
CLEAR_MM = 90  # a piece closer than this to another is too crowded for the open gripper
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


class Endless(SimJamTest):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "shape-sorter"), "endless")

    carry_mm = ENDLESS_CARRY_MM
    loop_task: Optional[asyncio.Task] = None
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
            out[n] = r
        return out

    def pickable(self, s: dict[str, dict]) -> list[str]:
        """Pieces the gripper can take from above: upright, in the tray or stuck on the board,
        and not crowded by a neighbour."""
        out = []
        for n, r in s.items():
            if not r["upright"] or r["where"] not in ("tray", "board"):
                continue
            gap = min(math.dist(r["pos"][:2], o["pos"][:2]) for m, o in s.items() if m != n)
            if gap * 1000 >= CLEAR_MM or r["where"] == "board":
                out.append(n)
        return out

    # ---- the loop ----

    def new_board(self, seconds: Optional[float]) -> dict:
        return {
            "running": True, "state": "sorting", "seconds": seconds, "elapsed_s": 0.0,
            "drops": 0, "points": 0, "by_shape": {k: 0 for k in L.PIECES},
            "lap": {n: 0 for n in L.ENDLESS_PIECES}, "misses": 0, "lost": [],
            "longest_gap_s": 0.0, "last": "",
        }

    async def sort_loop(self, seconds: Optional[float], seed: int) -> dict:
        b = self.board = self.new_board(seconds)
        rng = random.Random(seed)
        start = last_drop = time.monotonic()
        empty_looks = 0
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
            cands = self.pickable(s)
            if not cands:
                empty_looks += 1
                if empty_looks >= JAM_CHECKS:
                    tipped = sum(1 for r in s.values() if not r["upright"])
                    b["state"] = f"jammed: nothing pickable ({tipped} pieces tipped over, the rest crowded)"
                    break
                await asyncio.sleep(JAM_WAIT_S)
                continue
            empty_looks = 0
            on_board = [n for n in cands if s[n]["where"] == "board"]
            piece = on_board[0] if on_board else rng.choice(cands)  # a piece stuck on the board blocks a hole: clear it first
            kind = self.kind(piece)
            poses = {n: await self.pose(n) for n in L.ENDLESS_PIECES}
            try:
                r = await self.pick_and_place(piece, kind, poses)
            except Exception as e:
                LOGGER.warning("%s: %s", piece, e)
                await self.gripper.open()
                b["misses"] += 1
                b["last"] = f"{piece}: {type(e).__name__}"
                continue
            if not r["held"]:
                b["misses"] += 1
                b["last"] = f"{piece}: couldn't grip it"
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
        metrics = {k: b[k] for k in ("drops", "points", "by_shape", "lap", "misses", "lost", "longest_gap_s", "state")}
        metrics["drops_per_min"] = round(rate, 2)
        return {"passed": passed, "summary": summary, "metrics": metrics}

    # ---- commands ----

    async def reset(self, command: Mapping[str, ValueTypes]) -> dict:
        if self.loop_task and not self.loop_task.done():
            return {"reset": False, "error": "running: send stop first"}
        await self.gripper.open()
        await self.world.do_command({"command": "reset"})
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
        if cmd in ("reset", "run", "status"):
            return await super().do_command(command, timeout=timeout, **kwargs)
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run, start, stop or status.")
