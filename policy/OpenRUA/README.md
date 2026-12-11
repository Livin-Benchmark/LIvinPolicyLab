# OpenRUA on G1

This adapter runs Open-RUA's native Direct agent with `gpt-6-astra` for interactive
navigation trials. The lower body uses the released GR00T Decoupled WBC Balance/Walk
policies; the arms use GR00T's existing `BodyIKSolver`; articulated hands use a scalar
opening/closing synergy. There is no GR00T VLA, fine-tuning, object attachment,
scripted task solution, or success guarantee.

## Installation

From LivinPolicyLab:

```bash
bash policy/OpenRUA/install.sh
```

The installer uses `.venv-openrua` (Python 3.12) and a clean upstream source at
`.model-sources/uni-robot-agent`, pinned to
[`d5e8085cebc05e59aaf9e237e24c7a59b1a59708`](https://github.com/Open-RUA/uni-robot-agent/tree/d5e8085cebc05e59aaf9e237e24c7a59b1a59708).
The upstream checkout is not patched. Its license and attribution remain in that
checkout. The extension is discovered through an added integration search path.
`OPENRUA_ENV` and `OPENRUA_CONFIG` can override the environment and deploy config.
Keep sources, weights, environments, and runs out of Git.

In the parent benchmark, prepare `third_party/groot_wbc`, the robot meshes, and the
Balance/Walk checkpoints using the [GR00T guide](../../../env/trajectory_executor/policies/groot_wbc/README.md).
Supported GR00T revision: `b042411fae38ee4d1af9aac82a37a1f8d14d6dd0`.
The simulator keeps its own Python environment; only the RUA worker needs Pink and
Pinocchio. The pinned `cmeel` dependencies avoid an incompatible urdfdom ABI.
The agent uses the existing Codex credentials and upstream permission settings.
The dependency override retains upstream's `openai-codex==0.147.0` Python SDK
(required by its event adapter) but installs `openai-codex-cli-bin==0.168.0`.
Astra rejects the old bundled 0.147.0 CLI with a request to upgrade Codex.
No upstream Python source or event-version check is patched.

## Run

Start the policy stub from LivinPolicyLab:

```bash
bash policy/OpenRUA/setup_eval_policy_server.sh
```

The following commands target the interaction-enabled benchmark checkout that provides the
`g1_interaction` robot, `g1_groot_ik` policy, and `g1_d435` camera. Run them in that
checkout’s Isaac Sim environment:

```bash
python -m src.eval_client.navigation.runner \
  --task /absolute/path/to/task_bundle \
  --server ws://127.0.0.1:19041 \
  --robot g1_interaction --locomotion-policy g1_groot_ik --follower pure_p \
  --camera-config g1_d435 \
  --output runtime/openrua_trial
```

Alternatively, `bash policy/OpenRUA/eval.sh -- <benchmark command>` owns the stub
lifecycle and supplies `POLICY_SERVER_URL`; use the benchmark's
`--server-env POLICY_SERVER_URL`. The client must be launched with the parent
benchmark on `PYTHONPATH`. The default fixed-finger `g1` asset cannot grasp; select
`g1_interaction`, which converts the native 43-joint URDF once with the running
Isaac Sim importer, caches it under the benchmark's ignored
`Assets/robots/g1/interaction_v2/`, and loads it as USD with hand actuators.
The converted angular drives use force semantics to match the WBC gains.
`g1_groot_ik` keeps GR00T's native arm defaults (shoulder rolls +0.2/-0.2 rad,
elbows 0). The old navigation configuration's 1.47-rad elbow hold causes
hand/hip interpenetration on this URDF. Robot self-collision remains enabled.
Run with the benchmark's normal Isaac launcher, including its Python import,
native-library and Vulkan configuration; invoking the interpreter alone may
omit these settings. No simulator packages or upstream RUA files are patched.
Tasks need physically movable chairs/doors with suitable collisions/joints.
This adapter accepts one full instruction per episode, not `stage_by_stage` delivery.

## Native behavior and execution adaptations

The runner hosts RUA's native `EnvironmentService` and invokes its CLI. Upstream
prompts, Codex backend, scheduling, background tool returns, and scratch workspace
behavior remain in use. The outer deploy process owns the wall timeout. No new
filesystem isolation is introduced. Agent runs are a separate evaluation category;
external LLM responses are not deterministic.

The existing `move`, `grasp`, `release`, `hold`, scene observation and `finish` tools
are reused. One additional `navigate(trajectory)` tool sends cumulative current-base
`[x, y, yaw]` waypoints through the benchmark's existing trajectory executor. It
shares RUA's exclusive episode resource with arm actions. Navigation runs until the
segment completes or the benchmark interrupts it; arm targets persist while walking.

At the native boundary, each pose/joint command advances five 50 Hz controller ticks
by default (0.1 s, 20 physics steps at 200 Hz). WBC still updates every controller
tick. RUA's existing move convergence/stall logic decides how many commands to send;
`hold(steps=2)` therefore advances ten controller ticks. IK locks the measured legs,
waist, and finger joints, solves the 14 arm joints, and bounds target increments to
2 rad/s. `steps_per_command` is explicit in `deploy.yml`.

All motion uses `TASK_ENV.take_action` and the same episode control budget. Observation
and LLM waits do not advance physics. The completion tool keeps upstream's default
`success`-only status; G1 does not enable the ARX One hardware integration's
optional `failure`/`give_up` statuses. Only explicit `finish(status="success")` submits
benchmark STOP; shutdown, timeout and an early agent exit do not manufacture STOP or
success. The backend returns `task_success: null`; scoring stays in the benchmark.
This is a completion claim, not a verified score. It does not prevent the agent
from exiting early without a completion call; such an exit remains an error.

The initial one-chair trial on 2026-11-13 incorrectly exposed all three statuses
and ended with `finish(status="failure")` after unsuccessful arm approaches.
That trial used a different termination contract from upstream's default
simulation integrations and must not be presented as an unmodified RUA baseline.
The override has been removed; the recorded trial is retained without alteration.

`observations.state: [g1]` requests robot joint positions/velocities/limits, root and
wrist poses, timing/budget, and the current base transform in a fixed episode frame.
Its origin is the initial base XY at floor height; +X is the initial heading, +Y left,
+Z up. RUA wrist poses and camera calibration use this frame. The control site is
`*_wrist_yaw_link`, not the fingertips. This is ideal simulator proprioception, not
estimated localization. No scene/object poses, routes, targets, or scores are exposed.

The documented launch selects `g1_d435`: front RGB-D at the native URDF's
`d435_joint` pose relative to `torso_link`, position [0.0576235, 0.01753, 0.41987] m
and downward pitch 47.6 degrees. Fixed sensor links are merged during robot import,
so the camera is attached to the torso with this same local transform. Intrinsics
come from the benchmark's existing D435 pinhole template, not measured hardware
calibration. The shared `navigation` camera profile is unchanged; the original
one-chair trials used its horizontal front camera.
RGB-D calibration and metric depth follow the selected camera. The bridge uses
LivinPolicyLab's shared image encoder/decoder and stays RGB. Upstream RUA retains its
native PNG snapshot artifacts. Scene understanding runs without SAM3 (`--no-sam3`).
No collision planner or joint collision preview is advertised. Gripper opening is a
normalized joint projection, not a calibrated gap or proof of object attachment.
Hand gains and closure synergy are initial testing settings, not tuned grasp control.

Default limits: 100 agent turns, 4,000 bridge requests and 3,600 s wall time, plus the
benchmark control/wall budgets. Bridge requests count native actions and initial
observation reads, not every cached RUA tool call. Upstream traces record tool calls;
`runs/openrua/<run>/actions.jsonl` records executed benchmark commands and
`runner.log` records the worker. Upstream agent artifacts are under `agent/`.

## Validation

```bash
PYTHONPATH=.. .venv-openrua/bin/python -m unittest discover -s tests -p test_openrua_backend.py -v
bash policy/OpenRUA/eval.sh -- /bin/true  # service lifecycle only
```

Native RUA HTTP service/tool tests and native 43-DOF IK checks pass with a deterministic
transport fixture. Parent tests cover upper-body ownership/reset, control-budget
accounting, coordinate transforms and unchanged GR00T history/action parity.
These tests do not establish physical task success.

The real Isaac Sim smoke command is, from the parent benchmark:

```bash
python tests/integration/smoke_trajectory_executor.py \
  --robot g1_interaction --locomotion-policy g1_groot_ik \
  --output runtime/openrua_g1_smoke
```

With the normal benchmark launch configuration, the real Isaac Sim smoke passes
two episodes in the same environment using ordinary reset, with articulated hand
motion, navigation, turning and STOP. The test checks for falls during both reset
initialization and execution. Native WBC parity, interaction budget/reset tests,
RUA HTTP tools and IK fixtures also pass. Closed-loop IK tracking in physics,
object interactions and a live Astra episode remain unverified. Earlier
missing-import/Vulkan errors came from an incomplete test launch configuration.

The initial integration copied the navigation configuration's arm hold, producing
about 3.2 cm of hand/wrist interpenetration with the hips and large collision
impulses on the first physics step. The second reset fell even without preceding
hand/navigation actions. PhysX received the requested joint targets on every
initialization substep, and native forward kinematics matched the simulated pose.
Restoring GR00T's native arm defaults removed these initial hand/hip contacts and
passed both the standing-only reproduction and the full two-episode smoke with
self-collision enabled. A diagnostic hard physics restart also avoided the fall,
but is not the fix; the benchmark reset API is unchanged. The standard navigation
runner creates an environment for one episode; the second reset here is an
explicit reuse regression check, not an extra reset requested by RUA.

### Native height command (development)

The `set_body_height(metres)` tool forwards GR00T's existing teleoperation
`base_height_command`; it does not set the robot root pose. Native command values
of length one encode this height, while 3*N values retain the existing base-frame
waypoint contract. The bridge declares a conservative 0.55–0.74 m range and keeps
its existing posture guard; one call advances five controller ticks at zero
navigation velocity, preserving arm targets. Repeated calls and measured-state
checks are needed for convergence. Upstream Pico/Joycon streamers allow
0.2–0.74 m, but the wider range is not enabled here. Native inference parity at
0.64/0.70 m passes; a local physical .70/.64/.60/.74 m test (one second per command) returned to
standing without a fall. Crouched walking and the full allowed range remain
unvalidated; see `outputs/authored/action-functional-v11-lowpush-run02/height_validation.json`
in the parent workspace.

### Interactive navigation observation boundaries

The interactive simulator used by this adapter returns after at most 100 controller ticks
(2 simulated seconds), or after a 10-second wall-time boundary checked between
ticks. A single slow controller tick/render may exceed that wall bound. A partial
route is a valid executed request, not successful arrival and not a fatal episode
error. `state.metadata.navigation` and the navigate tool's `navigation` field
report `status`, completed waypoint count, executed ticks and remaining position/
yaw error. The state and camera snapshot are refreshed after execution. Unfinished
waypoints are discarded: observe and choose a new route in the *current* base
frame. No automatic replay or obstacle-specific instruction is injected. Physical
faults and episode budget exhaustion remain terminal. Other benchmark backends
retain their own execution limits; missing navigation feedback uses their legacy
completion behavior.

If an action loses its transport receipt, cached pre-action state/images are
marked historical and cannot be returned as current by read_state/capture.
This guard does not recover a terminated simulator or certify an unknown action.
