# LightNav-0 inference adapter

`policy_name: LightNav` serves the official **LightNav-0** model; the shorter
adapter directory predates the deployment work. This is the Qwen3-VL-4B based
model published as `LightOriginsHQ/LightNav-0`, not a separate model inferred
from a similar name. The adapter imports the public Python API and reuses the
LivinPolicyLab RPC service and [navigation contract](../../README.md#observation-and-result).

## Sources and assets

- [Official source](https://github.com/lightorigins/LightNav-0), pinned to
  `3015508b70fb6e30bbd66701e94c9b916dcb8df8` (Apache-2.0).
- [Official checkpoint](https://huggingface.co/LightOriginsHQ/LightNav-0), pinned
  to `826dc5fbfa37afa8293d2e336d329b6ffc0bfb64` (Apache-2.0).
- [assets.json](assets.json) records all 20 checkpoint files, their sizes and
  SHA-256. The complete RVQ action decoder and `eval_config.json` are required.

Both asset selection and prediction use the VLN task (`vlnce`, `vlnce_traj`).
Native code owns RGB preprocessing, SlowFast history, caches and token decoding.

## Installation

Run from this checkout on Linux with git, uv, NVIDIA GPU and a driver supporting
CUDA 12.8. Python 3.11 is provisioned by uv. This deployment uses the native HF
backend with torch 2.10 / torchvision 0.25 / transformers 5.8 and a complete
[dependency lock](requirements.txt). Optional vLLM and Habitat are not required.

```bash
bash policy/LightNav/install.sh
```

Defaults are `.venv-lightnav0`, `.model-sources/LightNav-0` and
`checkpoints/LightNav` inside this checkout. Configure `LIGHTNAV_ENV`,
`LIGHTNAV_SOURCE`, `LIGHTNAV_ASSETS` and `UV_BIN` when needed. For a complete
prepared wheelhouse, set `LIGHTNAV_WHEELS=/absolute/path/to/wheels` to install
packages with `--no-index`; source and model assets must already be present for
a fully offline run. Source, environments,
weights and runtime logs are local ignored resources. Existing complete transferred
weights are verified and reused; only missing files are downloaded at the pinned
revision. A checksum mismatch fails explicitly. Reruns reject modified native
source or incompatible installed versions rather than replacing a working stack.

The installer uses the caller's proxy/index configuration. On this host, enable
the configured proxy for GitHub and configure the domestic pip index with both
`no_proxy` and `NO_PROXY` covering its domain. For asset downloads only,
`HF_ENDPOINT=https://hf-mirror.com` can be set with proxy variables unset; the
already complete transferred snapshot needs no network access.

## Service and evaluation

```bash
bash policy/LightNav/setup_eval_policy_server.sh
bash policy/LightNav/eval.sh --smoke
bash policy/LightNav/eval.sh -- /path/to/benchmark-client
```

Supply the parent navigation runner as the benchmark command; it selects this
policy's deploy entrypoint from the service handshake.
A benchmark command receives `POLICY_SERVER_URL` in its environment; use its own
argument conventions or read that environment variable in the client. The eval
wrapper chooses a free local port, starts the service, waits for readiness,
propagates the client's exit code and cleans up its own server. `--smoke` runs
two synthetic episodes over encoded-image RPC using real weights; it reports no
navigation metric. Supply `LIGHTNAV_PORT`, `LIGHTNAV_LOG_DIR` or
`LIGHTNAV_START_TIMEOUT` to override orchestration defaults.

The service binds loopback port 19001 by default and runs offline with
`CUDA_VISIBLE_DEVICES=0`. Extra service arguments are shared overrides, for example:

```bash
LIGHTNAV_ASSETS=/absolute/path/to/LightNav-0 \
  bash policy/LightNav/setup_eval_policy_server.sh host=0.0.0.0 port=19001
```

The adapter forwards `backend`, `device`, `action_tokenizer_bundle`,
`traj_vocab_path`, `K`, `horizon`, `num_history_frames`, `max_new_tokens`,
`gpu_memory_utilization` and `aspect_mode` when explicitly configured. Otherwise
upstream defaults apply. Input selection uses `observation_fields`; transmitted
encoded RGB must be under `vision.<camera>.color`. One process owns one active
episode. Reset clears history and native caches while retaining loaded weights.

## Execution semantics

Each observation appends history, and each get-action makes one native prediction.
The adapter returns the first nonzero cumulative `[forward, left, yaw]` pose,
including lateral displacement. Execute that single pose and re-infer. Native
all-zero trajectories become explicit STOP. Decoder errors stay errors and reset
adapter state. This geometric cadence was accepted by the user; exact Habitat
velocity limiting and lateral dropping are not required. The trajectory has no
time base, and actual benchmark navigation remains unvalidated.

## Checks

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv-lightnav0/bin/python -m scripts.verify_model_assets \
  --manifest policy/LightNav/assets.json --root checkpoints/LightNav
OMP_NUM_THREADS=4 flock /tmp/livinpolicylab-gpu-validation.lock \
  .venv-lightnav0/bin/python -m policy.LightNav.check_history \
  --config-path policy/LightNav/deploy.yml
```

The history probe retains 66 observed frames, checks native SlowFast buffer growth,
runs real generation and verifies STOP/error decoding plus consecutive resets.
It deliberately continues controlled synthetic input after STOP and is not a
robot rollout or navigation score.

## Control route

Route: **continuous**. Native waypoint decoding; keep the adapter-selected first nonzero cumulative pose, including lateral displacement, then re-infer. Native decoder-normalized STOP is terminal until reset. Original Habitat velocity limiting remains outside this geometry boundary.

Follow the navigation integration rules in [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Benchmark deployment entrypoint

[`deploy.py`](deploy.py) exposes `eval_one_episode(TASK_ENV, model_client)` in the
benchmark process. It resets the model, requests inference through the existing
WS client and passes each complete trajectory/STOP result to synchronous
`TASK_ENV.take_action(result)`. It imports no model or simulator dependencies.
The benchmark owns environment construction/reset, connection lifecycle and
scoring. See the [benchmark evaluation guide](https://github.com/Livin-Benchmark/LivinNavigationBenchmark#evaluation-and-metrics).
The parent navigation runner selects this deploy entrypoint from the service
handshake. Controlled loop/RPC tests alone do not establish navigation performance.

Camera declaration: `observations.cameras` in `deploy.yml` declares front,
with `fields: [color]` for each view. The service
advertises these required views during the connection handshake so the benchmark
can create them before starting an episode; camera specifications belong to the
benchmark.

### Staged benchmark execution

[Continuous navigation stages](../../CONTRIBUTING.md#model-and-navigation-contract) are
supported: intermediate STOP advances the benchmark stage in the same model/agent
episode, preserving native history and global budgets. No model reset occurs
between stages, and no online success feedback is supplied. Final STOP ends the
episode. This adaptation is covered by interface tests, not a claim of staged
navigation performance with the checkpoint.
