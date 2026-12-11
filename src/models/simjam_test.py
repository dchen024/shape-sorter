"""The simjam-test service for the shape sorter.

A UR5e with a Robotiq 2F-85 puts four knobbed pieces (cylinder, rectangle,
triangle, plus) into their matching pockets on a board. Each piece only fits
its own pocket, and only at the right yaw, so a wrong pocket or a wrong turn
leaves it sitting on the walls: the test can fail for real.

    {"command": "reset"}                   -> scatter the pieces (random yaw and position), {"reset": true, "seed": n}
    {"command": "reset", "seed": 7}        -> the same scatter as any other reset with seed 7
    {"command": "reset", "random": false}  -> pieces at their tidy spawn poses
    {"command": "run"}                     -> {"passed", "summary", "metrics"}
    {"command": "run", "toddler": true}    -> first jams the rectangle into the round pocket, sees it fail, then sorts
    {"command": "status"}                  -> the last run's result

Positions come from the world's get_prop_pose (the sim's ground truth).
"""

import asyncio
import math
import random
import time
from typing import ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.arm import Arm
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import GeometriesInFrame, Geometry, Pose, PoseInFrame, RectangularPrism, ResourceName, Vector3, WorldState
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.services.motion import Motion
from viam.utils import ValueTypes, struct_to_dict

from models import layout as L

LOGGER = getLogger(__name__)

MOTION = "rdk:service:motion/builtin"
CARRY_MM = 250  # gripper height between pick and place
APPROACH_MM = 100  # hover this far over a grasp before going straight down
# Gripper height over the knob's center when grasping. The 2F-85's frame is its
# fingertip point; +2 mm keeps the pads off the body's top face. Tune on the machine.
GRASP_DZ_MM = 2
RELEASE_DROP_MM = 3  # let go this far over the seated height
JITTER_M = 0.02  # reset moves each spawn up to this far
YAW_TOL_DEG = 8


def yaw_of(q: Sequence[float]) -> float:
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def tilt_of(q: Sequence[float]) -> float:
    _, x, y, _ = q
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


def quat_z(deg: float) -> list[float]:
    h = math.radians(deg) / 2
    return [math.cos(h), 0.0, 0.0, math.sin(h)]


def wrap180(deg: float) -> float:
    return (deg + 180) % 360 - 180


def turn_needed(piece: str, yaw: float) -> float:
    """The smallest turn (deg) that lines the piece up with its pocket (pockets sit at yaw 0)."""
    sym = L.SYMMETRY[piece]
    if sym is None:
        return 0.0
    d = (-yaw) % sym
    return d - sym if d > sym / 2 else d


class SimJamTest(Generic, EasyResource):
    # scripts/rename.py rewrites the middle part to your module's name.
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "shape-sorter"), "simjam-test")

    world: GenericComponent
    arm: Arm
    gripper: Gripper
    gripper_name: str
    motion: Motion
    last_result: Optional[dict] = None
    turn_sign: int = -1  # gripper theta vs piece yaw; learned on the first turn

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        a = struct_to_dict(config.attributes)
        return [str(a.get("world", "sim-world")), str(a.get("arm", "pick-arm")), str(a.get("gripper", "pick-gripper")), MOTION], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        a = struct_to_dict(config.attributes)
        self.world = dependencies[GenericComponent.get_resource_name(str(a.get("world", "sim-world")))]
        self.arm = dependencies[Arm.get_resource_name(str(a.get("arm", "pick-arm")))]
        self.gripper_name = str(a.get("gripper", "pick-gripper"))
        self.gripper = dependencies[Gripper.get_resource_name(self.gripper_name)]
        self.motion = dependencies[Motion.get_resource_name("builtin")]

    # ---- sim helpers ----

    async def pose(self, piece: str) -> dict:
        p = (await self.world.do_command({"command": "get_prop_pose", "prop": piece}))["pose"]
        q = p["orientation_wxyz"]
        return {"x": p["position"][0], "y": p["position"][1], "z": p["position"][2], "yaw": yaw_of(q), "tilt": tilt_of(q)}

    def seated(self, piece: str, p: dict) -> bool:
        px, py = L.POCKETS[piece]
        return (
            math.dist((p["x"], p["y"]), (px, py)) < 0.012
            and p["z"] < L.STAND_Z + 0.004
            and p["tilt"] < 6
            and L.yaw_error_deg(p["yaw"], 0.0, L.SYMMETRY[piece]) < YAW_TOL_DEG
        )

    def obstacles(self, poses: dict[str, dict], skip: str) -> list[Geometry]:
        """The other pieces as boxes: props are invisible to the motion planner."""
        out = []
        for name, p in poses.items():
            if name == skip:
                continue
            out.append(Geometry(
                center=Pose(x=p["x"] * 1000, y=p["y"] * 1000, z=p["z"] * 1000, o_z=1, theta=p["yaw"]),
                box=RectangularPrism(dims_mm=Vector3(x=90, y=90, z=L.PIECE_H * 1000 + 6)),
                label=f"piece-{name}",
            ))
        return out

    async def move(self, x_m: float, y_m: float, z_mm: float, theta: float, obstacles: list[Geometry]) -> None:
        dest = PoseInFrame(reference_frame="world", pose=Pose(x=x_m * 1000, y=y_m * 1000, z=z_mm, o_x=0, o_y=0, o_z=-1, theta=theta))
        state = WorldState(obstacles=[GeometriesInFrame(reference_frame="world", geometries=obstacles)])
        await self.motion.move(component_name=self.gripper_name, destination=dest, world_state=state)

    # ---- the task ----

    async def pick_and_place(self, piece: str, target: str, poses: dict[str, dict]) -> dict:
        """Pick `piece` by its top knob and put it over `target`'s pocket, turned to fit."""
        p = poses[piece]
        others = self.obstacles(poses, skip=piece)
        knob_z_mm = (p["z"] + L.BODY_H / 2 + L.KNOB_H / 2) * 1000
        theta = p["yaw"]  # square knob: line the fingers up with its faces

        await self.gripper.open()
        await self.move(p["x"], p["y"], knob_z_mm + APPROACH_MM, theta, others)
        await self.move(p["x"], p["y"], knob_z_mm + GRASP_DZ_MM, theta, others)
        held = await self.gripper.grab()
        await asyncio.sleep(0.3)
        await self.move(p["x"], p["y"], CARRY_MM, theta, others)
        if not held:
            return {"held": False}

        tx, ty = L.POCKETS[target]
        await self.move(tx, ty, CARRY_MM, theta, others)

        # Turn the wrist until the piece lines up. The sign between gripper theta and
        # world yaw depends on the orientation convention, so check it after the first turn.
        yaw = (await self.pose(piece))["yaw"]
        for _ in range(3):
            turn = turn_needed(target, yaw) if target == piece else 0.0
            if abs(turn) < 1:
                break
            theta += self.turn_sign * turn
            await self.move(tx, ty, CARRY_MM, theta, others)
            new_yaw = (await self.pose(piece))["yaw"]
            if abs(turn_needed(target, new_yaw)) > abs(turn):  # turned the wrong way
                self.turn_sign = -self.turn_sign
                LOGGER.info("learned turn_sign=%d", self.turn_sign)
            yaw = new_yaw

        seated_knob_mm = (L.STAND_Z + L.BODY_H / 2 + L.KNOB_H / 2) * 1000
        await self.move(tx, ty, seated_knob_mm + GRASP_DZ_MM + RELEASE_DROP_MM, theta, others)
        await self.gripper.open()
        await asyncio.sleep(0.5)  # let it settle
        await self.move(tx, ty, CARRY_MM, theta, others)
        return {"held": True}

    async def reset(self, command: Mapping[str, ValueTypes]) -> dict:
        await self.gripper.open()
        await self.world.do_command({"command": "reset"})  # arm home, pieces to their spawns
        self.last_result = None
        if command.get("random") is False:
            return {"reset": True, "seed": None}
        seed = int(command.get("seed", random.randrange(10_000)))
        rng = random.Random(seed)
        for piece in L.PIECES:
            sx, sy = L.SPAWNS[piece]
            await self.world.do_command({
                "command": "set_prop_pose",
                "prop": piece,
                "position": [sx + rng.uniform(-JITTER_M, JITTER_M), sy + rng.uniform(-JITTER_M, JITTER_M), L.STAND_Z + 0.001],
                "orientation_wxyz": quat_z(rng.uniform(-180, 180)),
            })
        return {"reset": True, "seed": seed}

    async def run_task(self, command: Mapping[str, ValueTypes]) -> dict:
        notes = []
        if command.get("toddler"):
            poses = {n: await self.pose(n) for n in L.PIECES}
            await self.pick_and_place("rectangle", "cylinder", poses)
            jammed = not self.seated("cylinder", await self.pose("rectangle"))
            notes.append("toddler: rectangle didn't fit the round hole" if jammed else "toddler: rectangle fit the round hole?!")

        failed_moves = []
        for piece in L.PIECES:
            poses = {n: await self.pose(n) for n in L.PIECES}
            if self.seated(piece, poses[piece]):
                continue
            try:
                r = await self.pick_and_place(piece, piece, poses)
                if not r["held"]:
                    failed_moves.append(f"{piece}: grab missed")
            except Exception as e:  # a plan that fails: note it, open up, go on
                LOGGER.warning("%s: %s", piece, e)
                failed_moves.append(f"{piece}: {type(e).__name__}")
                await self.gripper.open()

        final = {n: await self.pose(n) for n in L.PIECES}
        in_place = [n for n in L.PIECES if self.seated(n, final[n])]
        passed = len(in_place) == len(L.PIECES)
        missing = [n for n in L.PIECES if n not in in_place]
        summary = (
            f"all {len(L.PIECES)} pieces seated in their pockets"
            if passed
            else f"{len(in_place)}/{len(L.PIECES)} seated; not seated: {', '.join(missing)}"
        )
        if notes:
            summary = f"{summary} ({'; '.join(notes)})"
        metrics = {
            "seated": len(in_place),
            "failed_moves": failed_moves,
            "pieces": {
                n: {
                    "seated": n in in_place,
                    "off_center_mm": round(math.dist((final[n]["x"], final[n]["y"]), L.POCKETS[n]) * 1000, 1),
                    "yaw_error_deg": round(L.yaw_error_deg(final[n]["yaw"], 0.0, L.SYMMETRY[n]), 1),
                    "height_mm": round(final[n]["z"] * 1000, 1),
                }
                for n in L.PIECES
            },
        }
        return {"passed": passed, "summary": summary, "metrics": metrics}

    async def run(self, command: Mapping[str, ValueTypes]) -> dict:
        start = time.monotonic()
        try:
            result = await self.run_task(command)
        except Exception as e:
            LOGGER.exception("run_task failed")
            result = {"passed": False, "summary": f"run_task raised {type(e).__name__}: {e}", "metrics": {}}
        result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
        self.last_result = result
        return result

    async def status(self) -> dict:
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "reset":
            return await self.reset(command)
        if cmd == "run":
            return await self.run(command)
        if cmd == "status":
            return await self.status()
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run or status.")
