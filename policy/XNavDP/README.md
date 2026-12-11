# XNavDP PointNav

Post-trained [X-NavDP](https://github.com/InternRobotics/NavDP/tree/bff5eb8857f50e082243fb455d312409daabc3aa/baselines/x-navdp),
separate from the pretrained [NavDP adapter](../NavDP/README.md).
The default embodiment is **humanoid (Unitree G1, index 1)**.

## Install and run

Requires Python 3.10 and a CUDA GPU. From the LivinPolicyLab root:

```bash
bash policy/XNavDP/install.sh
CUDA_VISIBLE_DEVICES=0 bash policy/XNavDP/setup_eval_policy_server.sh
# Or start a temporary service and execute a benchmark command:
bash policy/XNavDP/eval.sh -- /path/to/sim/python /path/to/Livin_benchmark/scripts/eval_navigation.py \
  --task /path/to/pointnav/task.json --output /path/to/new-run \
  --server-env POLICY_SERVER_URL --follower pure_p \
  --locomotion-policy g1_groot_wbc --control-budget 3000
```

`eval.sh` accepts `-- <benchmark command>`, not `--smoke`. It chooses a free port,
waits for the listening port, propagates client failures and closes its service.
For separate hosts, start with `host=0.0.0.0 port=19018` and supply
`--server ws://MODEL_HOST:19018` to the benchmark.

Environment overrides:

| Variable | Default / purpose |
| --- | --- |
| `XNAVDP_ENV` | `.venv-xnavdp`, Python environment |
| `XNAVDP_REPO` | `.model-sources/XNavDP`, installer checkout |
| `XNAVDP_SOURCE` | `.model-sources/XNavDP/baselines/x-navdp/eval/src`, runtime inference source |
| `XNAVDP_ASSETS` | `checkpoints/XNavDP/x-navdp_posttrain.ckpt`, checkpoint **file** |
| `XNAVDP_PORT` | Free port for `eval.sh` (standalone server defaults to 19018) |
| `XNAVDP_LOG_DIR` | `runs/xnavdp/<timestamp>-<pid>` |
| `XNAVDP_START_TIMEOUT` | 900 seconds |
| `PYTHON310` | Python 3.10 executable when `uv` is unavailable |

Launch uses `baselines/x-navdp/eval/src` inside `XNAVDP_REPO` unless
`XNAVDP_SOURCE` overrides it.
`deploy.yml` also exposes `device`, `embodiment` (`humanoid`, `wheeled`, `quadruped`),
`prefix_distance_m` and `prefix_yaw_degrees`. Non-G1 embodiments are upstream
options, not validated robot integrations here.

## Assets and attribution

Source: `InternRobotics/NavDP`, revision
`bff5eb8857f50e082243fb455d312409daabc3aa`, directory `baselines/x-navdp`.
Checkpoint: [InternRobotics/X-NavDP](https://huggingface.co/InternRobotics/X-NavDP/blob/7cee38a8d8308874d2b8488783c612f42060ac41/x-navdp_posttrain.ckpt),
revision `7cee38a8d8308874d2b8488783c612f42060ac41`, file `x-navdp_posttrain.ckpt`.
SHA-256: `267089a81bbbe7a913debda6603f3f1b66a79520370ce953b2d888d793b89f24`.
The installer checks this digest; runtime uses strict inference state-dict loading.
The released checkpoint also contains `pixel_encoder.*`, `image_encoder.*`,
`critic_head.weight/bias` and `log_alpha`, which the upstream PointNav evaluation
network does not define. Only these unused heads are explicitly excluded; missing
inference weights, shape mismatches and other unexpected keys are errors.
Keep the upstream MIT license and third-party notices with the checkout. Model
files and upstream sources remain outside Git. This adapter calls upstream code;
it does not vendor the network or inference algorithm.

## Inputs and native behavior

The shared service decodes RGB. Input is front RGB, aligned metric depth,
the final planar point goal in current **base_link**, and episode-relative planar
odometry (`xy`, `yaw`). No GT route, scene geometry or task file reaches the model.
The camera transport uses metric depth over 0–10 m, with out-of-range values
zeroed and no normalization, matching the existing NavDP sensor contract. Native
resizing and padding run before its 0.1–5 m depth filter. Native RGB normalization
remains upstream. The original HTTP depth quantization is not reproduced.

Unlike the older NavDP camera-frame interface, X-NavDP's evaluation uses robot
base-frame goals and output paths. No camera-to-base translation is applied.
Its guidance consumes a consistent reference-frame pose: we supply
`[odom_x, odom_y, 0]` and an XYZW yaw quaternion. Relative planar odometry is
sufficient for planar inter-observation transforms; this intentionally omits
the upstream simulator's absolute height and roll/pitch. It is not full 6-DoF
state guidance.

Native `NavDP_Agent.step_pointgoal_with_guidance` preserves eight sampled RGB
frames from the 40-frame G1 simulation history window, eight diffusion candidates,
embodiment conditioning, dual-Q ranking, trajectory smoothing, prior-trajectory
guidance, five-observation stuck detection and random candidate recovery.
It also preserves the upstream 1.5 s wall-clock pause following a direction flip.
Physics pauses during inference in this benchmark, so this wall-clock pause is
not a physical waiting action.

Gradient computation with respect to sampled diffusion actions is required by
guidance; model parameters are frozen but action gradients remain enabled.
Reset clears all history, previous trajectories, stuck detection and
pending pauses while retaining weights. Only one episode per service is supported.
Debug plotting is disabled. Native 25 m goal clipping has an explicit zero-goal
case to prevent the upstream division by zero; it does not synthesize STOP.

## Execution adaptation

The upstream asynchronous MPC is replaced by synchronous trajectory execution
through the benchmark's pure P follower and GR00T-WBC. Keep the native XY samples
up to the first endpoint reaching **0.3 m displacement or 15 degrees heading**;
if neither is reached, keep the complete short path. These configurable values
are replanning thresholds, not success thresholds.

The native third channel is not a commanded yaw. As upstream MPC uses XY, we
derive geometric tangent headings for the benchmark. A tangent's forward/reverse
orientation is chosen nearest the previous heading, initially zero: a path
straight behind the robot remains a backward command rather than a half turn.
Stationary points retain the previous heading. This is an explicit follower
adaptation, not a learned orientation prediction or native MPC reproduction.

The native API returns no STOP. Zero/short trajectories stay non-STOP; the
benchmark owns arrival and small-action guards. This checkout adds `XNavDP` to
Livin's shared arrival rule: final-goal planar distance <= 0.3 m and measured
XYZ speed < 0.3 m/s. Other benchmark budgets and guards retain priority. Arrival
termination is separate from offline success scoring. `deploy.py` reuses the
shared reset/observe/infer/execute loop without constructing the simulator.

## Validation

```bash
PYTHONPATH=.. .venv-xnavdp/bin/python -m unittest discover -s tests -p test_xnavdp.py -v
bash -n policy/XNavDP/install.sh policy/XNavDP/eval.sh policy/XNavDP/setup_eval_policy_server.sh policy/XNavDP/setup_eval_env_client.sh
```

Fixture checks cover the real shared image codec and WS path, odometry ownership,
reset, error propagation, prefix selection, backward motion, zero goals and the
absence of invented STOP. Fixtures establish interface behavior; native-checkpoint
inference and physical navigation must be checked separately.

Real-checkpoint validation also exercised ten WS inference calls, including active
guidance, stuck recovery, zero-goal input and an episode reset. One native G1
+ GR00T-WBC episode completed with benchmark `pointnav_arrival`; this is an
integration pretest, not a batch benchmark or an offline success score. Fresh
independent installation and other embodiments have not been evaluated.
