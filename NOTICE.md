# Third-party material and licenses

| Material | License |
|---|---|
| Own code, unless listed below | MIT, see `LICENSE` |
| `third_party/ego_swarm/` and `realmap/real_map/launch/` (modified from EGO-Swarm, https://github.com/ZJU-FAST-Lab/ego-planner-swarm) | GPL-3.0, see `third_party/ego_swarm/LICENSE` |
| `results/`, `data_archives/` (except `experiment2_scenes.zip`), all `docs/` folders, `realmap/registration/`, `pilot_code/*.md`, `README.md`, `REPRODUCE.md` | CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ |
| `realmap/raw/`, `realmap/scenes/`, `data_archives/experiment2_scenes.zip` and other data derived from OpenStreetMap | ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/, © OpenStreetMap contributors |

## Changes made to EGO-Swarm

Base: branch `ros2_version`, commit 23a8d5a191711dd65633df689bd00f55d4dea8f9. The changes are given as patches in
`third_party/ego_swarm/patches/`.

- `experiment1.patch`: a planner crash caused by a nested executor call was fixed, the obstacle map is generated from a
  seed, and launch files were added in which each drone waits for a goal from outside.
- `experiment2.patch`: the parameter `fsm/use_goal_z` lets a drone fly to the height of the goal message instead of a
  fixed 1.0 m. Its default keeps the original behavior. It was used in Experiment 2.
