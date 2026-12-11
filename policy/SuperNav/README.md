# SuperNav (agentic, Codex)

This adapter uses [SuperNav](https://github.com/zju3dv/SuperNav) at revision
`c73678b4e9d974888ecde0df109c743f781f45f9`. See the upstream `LICENSE`
and `THIRD_PARTY_NOTICES.md` for its Project Registration License and notices.

## Official navigation workflow with Livin geometry

`native_geometry: true` calls the pinned upstream `navigate_visual_point` function
unchanged. The native MCP schema, tool argument processing, anchor/depth sampling,
candidate generation, validation, scoring, self-checks and result shaping are reused.
Livin implements the camera/coordinate, collision-depth, pathfinder and physical
motion interfaces; the native NavMesh and Habitat simulator are not loaded.
Legacy depth, fixed-retreat and primitive adapters have been removed. Missing or disabled
native flags fail startup; historical code remains available through Git history.

Native MCP defaults are read from the upstream schema: `standoff_m=0.7`,
`goal_radius=0.5`, `search_radius=0.1`, `max_steps=200`, `horizon_m=10000`.
Explicit model arguments override these through the original tool implementation.
The 0.3 goal radius in direct `Tool.execute` is not the MCP effective default.
Native turns default to 10 degrees and use the original atomic-step decomposition.
`native_turn_tolerance_degrees: 1.0` is an explicit physical tracking setting,
not a SuperNav parameter. Native `max_steps` counts local path executions here;
physical control ticks are recorded separately. One tool call can execute several
1.5 m path segments. These backend units are not equivalent to Habitat actions.

The v3 contract is `supernav-upstream-geometry-livin-v3`. Interface tests pass;
real-scene validation is recorded separately in the adaptation report. This is not
a claim of identical Habitat dynamics or benchmark performance.

Set `native_skills: true` to use the official `geo-based-executor` recipe's
`global-navigation-geo-based-executor` and `localnav-pointnav-geo-based-executor`
Skills, including all four reference documents. The upstream snapshot is validated
and hashed with SuperNav's own skill runtime, then installed by native `CodexAgent`.
The complete files are served verbatim by `read_navigation_skill`; required global
and local reads are checked before initialization and visual movement respectively.
This replaces native shell-based skill reading while retaining the benchmark's
no-task-files boundary. Shell, arbitrary filesystem reads and web tools stay disabled.
`agent/skill_reads.jsonl` records actual reads, and `agent/skill_snapshot/manifest.json`
records every asset hash. `agent_summary.json` records the sole adapter contract
`supernav-upstream-geometry-livin-v3`.

The official geo recipe disables its separate spatial-memory ledger and close-audit
MCP tool. Its global Skill instead directs conversational room/frontier memory,
surround censuses, exploration, recovery and pre-close audits. This adapter preserves
that recipe; it does not combine Skills from incompatible executor recipes.

The model receives native status/diagnostic semantics and fresh four-view images.
For example, `distance_to_visual_target` retains upstream candidate-to-hint distance;
it is not renamed to mean actual robot-to-surface distance. Native candidate debug
coordinates are archived locally and stripped before model consumption. Task success
remains withheld. `reached_visual_point` refers to backend arrival within the model's
resolved `goal_radius`, followed by the original upstream self-checks.

Physical execution bounds are opt-in with the native workflow:

```yaml
native_skills: true
native_geometry: true
native_turn_tolerance_degrees: 1.0
action_limits:
  max_control_steps: 1000
  progress_window_steps: 100
  min_translation_m: 0.03
  min_rotation_rad: 0.05
```

At 50 Hz these mean at most 20 simulated seconds per action and a 2-second
no-progress window. These are physical adaptation parameters, **not** conversions
of the official 200 Habitat follower actions. Low displacement and low rotation
together return `action_no_progress`; a moving action may return `action_horizon`.
Both are nonterminal and return control to the model with new views. Global budget,
fall and completion checks retain precedence. No policy reset, extra escape motion,
or budget reset is introduced. Rotation alone counts as progress.

Initialize once per stage; close with `outcome: achieved` or `blocked` and a reason.
`closed: true` confirms the stage STOP was executed, not that scoring passed. A
nonterminal stage boundary retains conversation and episode budgets and requires
initializing the next stage. Only final-stage STOP ends the benchmark episode.
If the native single-task agent ends its answer at an intermediate close, the
harness invokes native Codex `exec resume` with the **same session ID**, starts a new
MCP connection, and supplies only the next public instruction. It resumes only after
an explicit intermediate STOP, never after arbitrary model errors. Room/frontier
history, robot state and global budgets persist. Each native turn is archived under
`agent/turns/`; `continuation_<generation>.json` records the session and next prompt.
New workflow results must be reported separately from simplified-prompt runs.

## Current default: local collision geometry

`geometry_backend: collision` uses live PhysX collision shapes within a **3 m
horizontal radius**, rasterized at 0.03 m over the 0.15–1.5 m obstacle height band.
The robot asset is excluded. Occupied cell areas are inflated by a disk with a **0.135 m radius**
(no extra safety margin), then an eight-connected A* forbids diagonal corner cuts.
Queries refresh after motion; routes remain inside the local disk. This is privileged
simulator geometry, not an official NavMesh/teleport implementation or a real-robot
sensor-only method. The benchmark labels collision-assisted episodes with `privileged_geometry` and includes eligible episodes in scoring. Ground support/drop-off checking is not implemented.

Path sparsification is experimental and is **not enabled by default**.
`CollisionGrid.plan(..., simplify=True)` retains the farthest visible vertices,
checking every closed cell touched by each shortcut on the same inflated grid.
`merge_collinear=True` instead removes only redundant XY/yaw interpolation knots,
preserving the polyline and heading as functions of arc length. Neither changes
the 0.03 m grid, footprint, hop endpoint, or follower tolerances. Plan diagnostics
retain the original A* `hop_path_m` and separately report `execution_path_m` and
point counts. The physical replay script `tests/integration/check_supernav_path_replay.py`
in the parent benchmark accepts `--replan dense|sparse|collinear` for controlled
comparisons; these are scripted local motion checks, not model task scores.
For a complete native-geometry episode, set the top-level deployment option
`merge_collinear_path: true` to enable only redundant XY/yaw knot removal in
physical path execution. It defaults to false and does not enable shortcuts.

Default camera inputs are RGB, intrinsics and camera-to-base transforms; no depth
annotator is requested. SuperNav resolves selected pixels using local collision
raycasts; no hit is an explicit rejection. No task targets or GT routes
are used. Normal A* rejects blocked starts and targets, including in-place turns.
The executor does not insert a clearance-recovery movement during an episode.


SuperNav uses the start selected by the benchmark.

## Installation and launch

Requirements: Linux, git, uv, and a logged-in Codex CLI (`codex login`). The default
`provider_mode: user` uses the current Codex login and provider configuration.

```bash
bash policy/SuperNav/install.sh      # pinned source in .model-sources/, .venv-supernav
```

From the benchmark root, with the simulator Python:

```bash
bash LivinPolicyLab/policy/SuperNav/eval.sh -- \
  python "$PWD/scripts/eval_navigation.py" --task /abs/task \
  --server-env POLICY_SERVER_URL --output /abs/new-run
```

`eval.sh` serves the stub on a free port and exports `SUPERNAV_RESULT_DIR`, where
each episode writes:

- `tool_trace.jsonl`: each bridge call with arguments, status, timing and the result
  without images.
- `agent/`: Codex project, native `raw.jsonl`, `codex_session.jsonl`, `canonical.jsonl`
  and `agent_summary.json`.
- `episode.json`: action and tool counts, STOP and the agent return code.

Override with `SUPERNAV_TRACE_DIR` (exact directory), `SUPERNAV_ENV`, `SUPERNAV_CONFIG`
or `SUPERNAV_PORT`. Results of proprietary-API models are not deterministic; disclose
the model, reasoning effort, prompt, tools and budgets with any result.

## Validation

Run `.venv-supernav/bin/python -m unittest discover -s tests -p 'test_supernav*.py'`.
Tests cover upstream skills verbatim, read gates, native MCP schemas and HTTP forwarding,
original visual-point execution, physical turns, staged continuation, simulator error
propagation, and rejection of legacy settings/endpoints. They are integration evidence,
not navigation success scores.
