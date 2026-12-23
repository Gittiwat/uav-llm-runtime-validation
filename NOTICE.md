# Third-party material and licenses

| Material | License |
|---|---|
| Own code, unless listed below | MIT, see `LICENSE` |
| `third_party/ego_swarm/` and `realmap/real_map/launch/` (modified from EGO-Swarm, https://github.com/ZJU-FAST-Lab/ego-planner-swarm) | GPL-3.0, see `third_party/ego_swarm/LICENSE` |
| `results/`, `data_archives/` (except `experiment2_scenes.zip`), `*/docs/`, `realmap/registration/`, `pilot_code/*.md` | CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ |
| `realmap/scenes/`, `data_archives/experiment2_scenes.zip` and other data derived from OpenStreetMap | ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/, © OpenStreetMap contributors |

Change made to EGO-Swarm: the parameter `fsm/use_goal_z` lets a drone fly to the height of the goal message
instead of a fixed 1.0 m. Its default keeps the original behavior. It was used in Experiment 2.
