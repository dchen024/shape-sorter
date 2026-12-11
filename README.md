# Shape Sorter

A UR5e arm with a Robotiq 2F-85 gripper plays the classic toddler shape sorter.
Four colored prisms (cylinder, rectangle, triangle, plus) start scattered on the
table at random angles; the robot picks each one up, turns it to fit, and drops
it into its matching pocket on a wooden board. Each piece fits only its own
pocket, and only at the right angle, so a passing run means every piece is
sitting flat in the right hole.

- Simulator: MuJoCo in the cloud (also runs on a laptop)
- Module: `hackathons:shape-sorter`
- Team: TODO
- Video: [30-second demo (1.9x speed): all four shapes seated on the first try, score 100](https://github.com/dchen024/shape-sorter/blob/main/media/demo.mp4)

## Run it

You need a Viam account and a browser. Nothing installs on your computer.

1. In the [Viam app](https://app.viam.com), create a machine, then click **Simulate** on its page. Wait for **ONLINE** (about a minute).
2. **CONFIGURE** tab → **JSON** view. Simulate added a `"fragments"` entry (a fake arm that keeps the cloud sim awake): keep it, and paste everything else from [`machine-configs/mujoco.json`](machine-configs/mujoco.json) next to it, so the JSON has `fragments`, `modules`, `components` and `services`. **Save**.
3. **LOGS** tab: the first start downloads the MuJoCo module and this one (about a minute), then loads the scene. It's ready when you see `board-plus: decomposed …` and `"reconfigure", "event": "complete"`, about 20 seconds later.
4. To watch: **CONFIGURE** → `scene-cam` → **Test** panel → **Add to quick test**, so the camera shows on every tab.

On a laptop instead: an Apple Silicon Mac or Linux x86_64 with viam-server installed, the same config, no Simulate step and no fragment.

## Run the task

Send these to the `simjam-test` service (CONTROL or CONFIGURE tab, the service's **DoCommand** box):

| Command | Does | Returns |
| --- | --- | --- |
| `{"command": "reset"}` | Arm home; pieces scattered with a random angle and ±20 mm of jitter | `{"reset": true, "seed": n}` |
| `{"command": "reset", "seed": 7}` | The same scatter as every other reset with seed 7 | `{"reset": true, "seed": 7}` |
| `{"command": "reset", "random": false}` | Pieces at tidy spawn points, angle 0 | `{"reset": true, "seed": null}` |
| `{"command": "run"}` | Sorts all four pieces (40–60 s) | `{"passed", "summary", "metrics"}` |
| `{"command": "run", "toddler": true}` | First jams the rectangle into the round hole, sees it not fit (noted in the summary), takes it back out, then sorts | as `run` |
| `{"command": "status"}` | | The last `run` result |

A passing run returns, for example:

```
"passed": true, "summary": "all 4 pieces seated (4 first try, 0 re-seated), score 100/100"
```

**What `run` does** ([`run_task`](src/models/simjam_test.py)), for each piece:

1. Reads its exact position and angle from the sim (`get_prop_pose`).
2. Grips its top at an angle chosen for its shape: across the rectangle's short side, along a plus arm, and for the triangle one finger flat on an edge and the other on the opposite corner. It checks the piece actually rose, and tries a second angle if not.
3. Carries it over its pocket along a straight line (a linear motion constraint, so the arm doesn't swing the long way round), turning the wrist on the way so the piece lines up.
4. Lines up the **held piece**, not the gripper: it reads the piece's real position and angle and nudges until it's within 1.5 mm and 1.5°. The triangle hangs about 10 mm off-center in the fingers, so this matters.
5. Lowers it 10 mm into the pocket, lets go, and checks it seated. If not (tilted, wedged, on the board), it picks it up again from wherever it is: up to 3 tries.

**Pass or fail.** After all four, it reads every piece's final pose. A piece is seated when it's within 12 mm of its pocket's center, sitting on the table (not resting on the board 20 mm up), tilted under 6°, and turned within 8° of a fitting angle (the cylinder fits at any angle, the rectangle every 180°, the triangle every 120°, the plus every 90°). `passed` is true only if all four are seated.

**Score.** 25 points per piece seated on the first try, 15 on the second, 10 on the third, 0 if never: 100 means all four, first try.

**Metrics** include, per piece, how far off center and off angle it ended, its height and tilt, how many tries it took, and a log of each try (where the piece hung in the fingers, the release height, whether the descent stalled).

**Pass rate.** Seeds 1 to 11 on a Viam cloud sim (module 0.0.5): 11 of 11 passed, every piece seated on the first try, score 100, 40–44 s a run. To see the board reject a piece, run `{"command": "run", "toddler": true}`: the rectangle is dropped on the round hole, stays on top of the board, and the summary says so before the robot fixes it. [`tools/physics_test.py`](tools/physics_test.py) shows every piece rejected by every other pocket and by a wrong angle.

## The pieces and the board

| Piece | Color | Size | Fits its pocket every |
| --- | --- | --- | --- |
| Cylinder | red | Ø 50 mm | any angle |
| Rectangle | green | 80 × 40 mm | 180° |
| Triangle | blue | 70 mm sides | 120° |
| Plus | yellow | 70 mm arms, 25 mm wide | 90° |

All are 40 mm tall. The board is a 320 mm square of four tiles, each with its pocket cut 20 mm deep through to the table, 4 mm wider than the piece per side (5 mm for the plus). The sizes are chosen so no piece fits any other piece's pocket at any angle; [`tools/physics_test.py`](tools/physics_test.py) checks that in plain MuJoCo.

## What can go wrong

- **Pieces look sideways in the 3D SCENE tab.** That viewer draws mesh props in a different orientation. The `scene-cam` camera shows what MuJoCo simulates.
- **Changed a mesh and nothing changed in the sim.** The MuJoCo module downloads each mesh URL once and caches it. Bump `--mesh-version` in [`tools/build_scene.py`](tools/build_scene.py) (it adds `?v=N` to every URL) and paste the new config.
- **After removing components from the config, the planner still avoids them** (logs mention a component that's gone). Stop and start the sim from the machine page. Don't use `viam machines part restart` on a cloud sim: it shuts the sim down and it stays down until you click Simulate again.
- **The cloud sim stopped by itself.** A cloud sim with nothing moving shuts down after a while; the `keep-sim-running` fragment from Simulate prevents that, so keep it in the config.
- **A run pauses about 30 s.** A move the arm couldn't finish (it waits 30 s before giving up). The run carries on; the attempt log shows `release_stalled` or an error for that try.

## Assets

The eight meshes in [`meshes/`](meshes) (four pieces, four board tiles) are generated by [`tools/build_scene.py`](tools/build_scene.py) from [`src/models/layout.py`](src/models/layout.py), are under this repo's Apache-2.0 license, and are about 30 KB in all. The arm, gripper and cameras come from the [`viam-labs:mujoco-sim`](https://github.com/viam-labs/viam-mujoco-sim) module.

## Develop

| Do | Command, from this directory |
| --- | --- |
| Change sizes or layout | Edit [`src/models/layout.py`](src/models/layout.py); `run_task` and the generator both read it |
| Regenerate meshes and config | `uv run --with trimesh --with manifold3d --with scipy python tools/build_scene.py --mesh-version <n>` |
| Check fit and rejection in plain MuJoCo | `uv run --with trimesh --with scipy --with coacd --with mujoco python tools/physics_test.py` |
| Publish a version | `viam module build start --version <x.y.z> --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Build locally | `./setup.sh && ./build.sh` |

A machine set to `"version": "latest"` picks up each new release on its own. Config changes (sizes, meshes, arm speed) need the new `mujoco.json` pasted in.

## License

Apache-2.0. See [LICENSE](LICENSE).
