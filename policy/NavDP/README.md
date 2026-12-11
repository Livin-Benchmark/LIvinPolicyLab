# NavDP PointNav

Standalone pretrained [InternRobotics/NavDP](https://github.com/InternRobotics/NavDP),
source `bff5eb8857f50e082243fb455d312409daabc3aa`, inference directory
`baselines/navdp`. This adapter uses `NavDP_Agent.step_pointgoal`, with no language
model or System 2. It is separate from `InternVLAN1NavDP`.
The checkpoint is [InternRobotics/X-NavDP](https://huggingface.co/InternRobotics/X-NavDP),
`navdp_pretrain.ckpt`, revision `7cee38a8d8308874d2b8488783c612f42060ac41`.
Retain the upstream source license and model card with downloaded assets.

## Install and run

Python 3.10, CUDA and a compatible GPU are required. From the LivinPolicyLab root:

```bash
bash policy/NavDP/install.sh
CUDA_VISIBLE_DEVICES=0 bash policy/NavDP/setup_eval_policy_server.sh
# Or own the service for the duration of a benchmark command:
bash policy/NavDP/eval.sh -- /path/to/sim/python /path/to/Livin_benchmark/scripts/eval_navigation.py \
  --task /path/to/pointnav/task.json --output /path/to/run --server-env POLICY_SERVER_URL
```

`NAVDP_ENV` selects the Python environment (default `.venv-navdp`).
`NAVDP_REPO` selects the source checkout (default `.model-sources/NavDP`);
launch uses its `baselines/navdp` directory unless `NAVDP_SOURCE` overrides it.
`NAVDP_ASSETS` selects the installation and runtime checkpoint **file** (default
`checkpoints/NavDP/navdp_pretrain.ckpt`). The installer downloads and verifies this
checkpoint's SHA-256; startup does not hash weights again. `NAVDP_PORT`,
`NAVDP_LOG_DIR` and `NAVDP_START_TIMEOUT` configure the eval wrapper.
`eval.sh` accepts `-- <benchmark command>`; it does not implement `--smoke`.
For separate machines, start the service on the model host with
`host=0.0.0.0 port=19016` and pass `--server ws://MODEL_HOST:19016` to the benchmark.

## Input and execution

`deploy.yml` requests front RGB, aligned metric depth, `camera_to_base`, and
`observations.task: [pointgoal]`. The benchmark provides
`obs.task = {type: pointnav, pointgoal: [forward_m, left_m]}` at the camera's pose.
The goal is the final task coordinate, not a GT route waypoint. RGB is already
decoded by the shared service. Depth uses zero outside 0–10 m, without normalization;
native NavDP owns subsequent preprocessing. `observation_fields` maps these inputs.

Native image memory (eight frames), diffusion sampling, critic selection and
low-score recovery are preserved. The native goal is `[forward, left, 0]`;
its own goal clipping is preserved. Native camera-FLU XY trajectories are
transformed into observation-time base_link using camera extrinsics. Moving
segment headings are geometric tangents, not learned headings. An all-zero XY
turn/hold does not acquire translation from the camera offset.
The explicit execution adaptation selects the shortest native prefix reaching
`prefix_distance_m` (default 0.3 m) or `prefix_yaw_degrees` (15°). Short outputs
are preserved. These are replanning thresholds, not arrival or success thresholds.

`critic_threshold` (default −3) is upstream's low-score recovery threshold.
`step_pointgoal` does **not** return a STOP signal; this adapter does not turn a
short goal or low critic value into STOP. Benchmark budgets and runtime guards
remain active. Metrics and arrival scoring are not implemented here.
`reset` clears native history while retaining loaded weights. Only one episode
can be active per service. `deploy.py` uses the shared reset/observe/act loop.

## Checks

```bash
PYTHONPATH=.. .venv-navdp/bin/python -m unittest discover -s tests -p test_pointnav_adapters.py -v
bash -n policy/NavDP/install.sh policy/NavDP/eval.sh policy/NavDP/setup_eval_policy_server.sh policy/NavDP/setup_eval_env_client.sh
```

The WS fixture tests cover point goals, RGB decoding, action conversion, reset
and absence of invented STOP. Real-checkpoint WS smoke with synthetic images
has also run; it establishes inference wiring, not navigation performance.
