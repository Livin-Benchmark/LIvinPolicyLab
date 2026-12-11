# Contributing a Navigation Policy to LivinPolicyLab

Adapted for LivinPolicyLab navigation integration.

This is the LivinPolicyLab adapter workflow applied to navigation inference. Keep
policies self-contained under `policy/<POLICY>/`, reuse the shared model service,
and keep English/Chinese root READMEs synchronized. Training and dataset
conversion are outside this fork's inference-only scope.

## Required files

```text
policy/<POLICY>/
├── README.md
├── __init__.py
├── install.sh
├── model.py
├── deploy.py
├── deploy.yml
├── eval.sh
├── setup_eval_policy_server.sh
└── setup_eval_env_client.sh
```

As in the original workflow, `install.sh` may be omitted only when the policy
uses the upstream installation recipe directly and its README documents complete
manual steps. `deploy.py` is required; a shared implementation may be imported
behind `eval_one_episode(TASK_ENV, model_client)`. Synthetic smoke does not replace
this entrypoint. Existing VLN deployments demonstrate the current file layout;
`utils/navigation_deploy.py` provides the shared navigation loop.

## Integration workflow

1. Read the upstream model's inference API, dependencies, checkpoint layout and
   execution logic. Document the source, model variant, attribution and any
   adaptation in the policy README. Use available project/user context for paths
   and environment choices; resolve missing facts before implementing.
2. Prepare the model environment and checkpoint download/setup instructions.
   Keep model-specific dependencies out of the shared transport environment.
3. Implement `model.py` and put runtime defaults in `deploy.yml`. Keep native
   preprocessing, history and action selection in the model adapter.
4. Implement `deploy.py` and the install/start/eval/client scripts. The benchmark
   creates its environment and model client; deploy organizes their interaction.
5. Run static checks, local interface tests and model smoke where dependencies
   and weights are available. Run benchmark evaluation when its navigation
   environment is available. Report unrun checks explicitly.
6. Update the policy README with installation, checkpoint paths, input/output,
   launch/eval commands, supported behavior and limitations. Update both root
   READMEs when changing the public model catalogue or usage.

## Model and navigation contract

The server imports `LivinPolicyLab.policy.<POLICY>.model.Model(config)`.
`ModelTemplate` describes the interface; compatible duck-typed classes work too.

| Method | Responsibility |
| --- | --- |
| `__init__(model_cfg)` | Load the checkpoint and processors from configuration. |
| `update_obs(obs)` | Accept decoded observations and maintain native episode state. |
| `get_action()` | Return a selected navigation segment or explicit STOP. |
| `reset()` | Clear episode history/queues/caches while retaining model resources. |

Camera color is H×W×3 RGB (`uint8`). Depth is H×W (`float32`), in metres unless
the adapter requests normalization. Request intrinsics and camera-to-base transforms
per view as needed. See [image encoding](README.md#image-encoding) for the shared codec,
which accepts both legacy JPEGs and standard JPEGs carrying the `XPL-RGB1` marker.

A PointNav goal is `[forward_m, left_m]` in the current robot frame. Each trajectory
pose is a cumulative `[x, y, yaw]` relative to `base_link` at observation time:
+x forward and +y left in metres, yaw counterclockwise in radians. Return a segment
as `{"trajectory": [[0.25, 0.0, 0.0]], "stop": false}` or request STOP with
`{"trajectory": [], "stop": true}`.

Use `utils/navigation.py` for field selection and response validation. Inputs
must be owned when retained: decoded arrays may be read-only or externally reused.
The shared layer does not apply model-specific image resizing/normalization.

Preserve the original algorithm's input, history, caches, execution selection,
replanning and STOP behavior. Prefer available native continuous control; use the
native discrete evaluation route when no continuous route is available. Document
missing robot components and explicitly accepted execution adaptations. Do not
silently quantize, truncate, resample or invent STOP conditions to fit the schema.
Derived heading must be identified as geometric, not learned, when the native
output contains only XY. Keep STOP latched until `reset` or
`advance_stage`. On a stage transition, accept the next instruction and preserve
the model's episode history.

Each service holds state for one active episode.

## Deployment

`deploy.yml` must contain matching `policy_name`, `protocol: ws`, `host`, `port`,
model asset settings, `observations.cameras` and `observation_fields`. Each camera
declares its `fields` and optional `depth` settings (bounds in meters, clipping
mode and normalization), including any additional views used during replanning.
The service validates and advertises this contract at handshake before simulator
construction; field mappings must refer to declared views and fields. Legacy
`cameras` / `camera_fields` remain supported but cannot be combined with
`observations`. Document any additional keys in the
policy README. Optional `observations.state: [odometry]` requests episode-relative
planar odometry; adapters must use that public observation rather than simulator internals.
Optional `observations.task: [pointgoal]` declares a PointNav policy; consume the
benchmark-provided relative goal from `obs.task` rather than reading task files.
The opt-in `observations.state: [g1]` contract supports interactive G1 trials;
it adds robot proprioception and `{joint_targets, steps}` actions through the
benchmark executor. It requires the articulated-hand robot and compatible WBC
configuration documented in [OpenRUA](policy/OpenRUA/README.md). Other policies
continue to use the trajectory/STOP contract.
Navigation uses the common trajectory contract instead of the
original arm `action_type`/dimension/robot registry fields. Current eval scripts
use `--smoke` or `-- <benchmark command>` instead of the original manipulation
positional arguments; document the exact commands for each policy.

Run commands from the repository root. The model-side wrapper selects the Python
environment/GPU and starts `setup_policy_server.py`. `eval.sh` selects a port,
waits for readiness, runs its client, propagates failures and cleans up its owned
service. The benchmark command receives `POLICY_SERVER_URL`. The service handshake
also advertises `policy_name` from `deploy.yml`, so the benchmark can select that
policy's `deploy.eval_one_episode` without importing its model implementation.

The required deploy entrypoint receives existing environment/client objects and
resets the model, then loops over observation, inference and synchronous execution.
The environment provides `get_obs()`, `take_action(result)` and `is_episode_end()`.
Agent adapters can expose these operations as tools. Forward STOP to the environment.
See [Livin Benchmark evaluation](https://github.com/Livin-Benchmark/LivinNavigationBenchmark#evaluation-and-metrics) for episode limits and scoring.

## Testing

```bash
bash -n policy/<POLICY>/*.sh
python -m py_compile policy/<POLICY>/model.py policy/<POLICY>/deploy.py
.venv/bin/python -m unittest discover -s tests -v
bash policy/<POLICY>/eval.sh --smoke
```

Use each model's environment for native runtime checks. Check both raw and
shared-codec encoded images, state reset, queued observations, complete segment
preservation, STOP and error propagation. Deploy must import in the lightweight
benchmark environment without model/simulator packages. A successful smoke is
not a navigation result. Include commands/results and relevant limitations in
the change description; do not claim checks that were not run.

A fresh installation check is useful when changing installation behavior, but
it is not an additional mandatory gate for every adapter change. Asset manifests
and checksum tools are supported installation mechanisms, not a new universal
submission requirement. Existing installers retain their documented verification;
normal model startup does not require a full weight-file hash scan.

## Documentation and repository content

Keep public usage and interface documentation in the root and policy READMEs and
this contribution guide. Keep model attribution/licenses and required dependency
or asset manifests with the implementation. Preserve the upstream LICENSE/history.
Local deployment diaries, task records, investigation notes and machine-specific
validation artifacts are not public deliverables. `docs/` and `.scratch/` are
local ignored directories; public files must not depend on them. No architecture
page, local ticket or per-run validation document is required for a submission.
