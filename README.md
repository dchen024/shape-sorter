# TODO: your simulation's name

<!-- Sim Jam entry. Replace every TODO. Judges score "can a developer who has
     never seen this run it?" from this file alone. -->

TODO: two or three sentences. What is the scene, what does the robot do, and
what does a passing run look like?

- Simulator: TODO MuJoCo on a laptop | MuJoCo in the cloud | Isaac Sim in the cloud
- Module: `hackathons:shape-sorter`
- Team: TODO
- Video: TODO

## Run it

<!-- For a stranger with a Viam account and nothing else. -->

1. Create a machine in the Viam app.
2. CONFIGURE tab, JSON view, paste [`machine-configs/mujoco.json`](machine-configs/mujoco.json) or [`machine-configs/isaac.json`](machine-configs/isaac.json), whichever simulator this entry uses. Save.
3. TODO: start the simulator (laptop viam-server, or Start simulation in the app).
4. TODO: what to wait for in LOGS, and how long the first start takes.

## Run the task

Send these to the `simjam-test` service (CONFIGURE tab, the service's DoCommand box):

| Command | Returns |
| --- | --- |
| `{"command": "reset"}` | `{"reset": true}` |
| `{"command": "run"}` | `{"passed": true or false, "summary": "...", "metrics": {...}}` |
| `{"command": "status"}` | The last `run` result |

TODO: what `run` does and how it decides pass or fail. The task itself is `run_task` in [`src/models/simjam_test.py`](src/models/simjam_test.py).

## What can go wrong

TODO

## Assets

<!-- Meshes, USD files, textures: source and license for each. Large files
     stay out of Git; link them. -->

TODO

## Develop

| Do | Command, from this directory |
| --- | --- |
| Rename the module (once, first) | `python3 scripts/rename.py <your-module>` |
| Register the module (once) | `viam module create --name <your-module> --public-namespace hackathons`, then `viam module update` |
| Publish a version | `viam module build start --version 0.0.1 --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part id>` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).
