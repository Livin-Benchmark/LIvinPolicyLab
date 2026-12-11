# JanusVLN

Single-front-RGB JanusVLN Base and Extra on the shared navigation RPC boundary.
Both checkpoints use the same pinned native Qwen2.5-VL + streaming VGGT backend;
select a variant when launching. See [source manifest](assets.json).

## Installation

From the repository root, with Linux x86_64, NVIDIA CUDA-capable GPU, git, curl,
and uv available:

```bash
UV_BIN=.venv/bin/uv bash policy/JanusVLN/install.sh
```

The installer creates `.venv-janusvln` with Python 3.10, installs locked inference
dependencies and the official Torch-2.5-compatible FlashAttention2 wheel, and
verifies both checkpoints. Base is stored in `checkpoints/JanusVLN/checkpoint`,
Extra in `checkpoints/JanusVLN/extra`, about 18.6 GB each. The source is pinned to
`8cfe3129f7af4ca276bd5e38f1fae7e5367a09ec`; manifests pin all ModelScope files by
revision and SHA-256. Downloads resume verified ranges. Run only one installer
or asset-preparation process per destination at a time.

Environment overrides: `JANUSVLN_ENV`, `JANUSVLN_SOURCE`, `JANUSVLN_ASSETS`,
`JANUSVLN_PYTHON` (3.10), `JANUSVLN_DOWNLOAD_WORKERS`, `UV_BIN`.
For predownloaded artifacts, set `JANUSVLN_WHEELS` and `JANUSVLN_FLASH_WHEEL`.
Normal proxy/index environment variables apply; use direct access for domestic
mirrors where faster. Existing conflicting package pins are rejected rather
than silently replacing a working environment. No Habitat or training datasets
are installed. Consult the upstream source and checkpoint terms for licensing limits.

## Service and evaluation

```bash
JANUSVLN_VARIANT=base bash policy/JanusVLN/setup_eval_policy_server.sh
JANUSVLN_VARIANT=extra bash policy/JanusVLN/setup_eval_policy_server.sh

JANUSVLN_VARIANT=base bash policy/JanusVLN/eval.sh --smoke
JANUSVLN_VARIANT=extra bash policy/JanusVLN/eval.sh --smoke

JANUSVLN_VARIANT=base bash policy/JanusVLN/eval.sh -- python /path/to/benchmark_client.py
```

Load one variant per model process. Base defaults to port 19008 and
Extra to 19009. Override host/port with trailing shared CLI arguments such as
`host=0.0.0.0 port=19010`. `eval.sh` chooses a free port, waits for readiness,
propagates client failure and cleans up its own server. The benchmark client
reads `POLICY_SERVER_URL`. Missing benchmark commands are explicit errors;
`--smoke` is synthetic inference, not measured navigation performance.

## Input, output and history

Input paths default to `vision.front.color` and `instruction`; use
`observation_fields` in the YAML to remap. The shared transport decodes images
into RGB. Native default RGB is 640×480, HFOV 79°. No depth or extra camera is
required. Preserve the original native processor and prompt.

Every fresh inference appends one frame, samples at most eight historical frames
plus current, and advances native VGGT memory. Passive observations before an
inference replace the pending image. VGGT retains its first eight and recent 48
frames. Model reset clears both image history and spatial cache, retaining weights.
One active episode per process; instruction changes require reset.

Native actions map to 0.25 m forward or ±15° rotation. Output is
`{"trajectory": [[x, y, yaw]], "stop": false}`, with base_link x forward, y left,
yaw CCW in metres/radians. Only native `STOP` returns
`{"trajectory": [], "stop": true}`. Malformed generation is an error and resets
state. There is no invalid-output or max-step fallback pretending to be STOP.

## Testing

Run the repository CPU tests and this policy's `eval.sh --smoke` using its model
environment. Smoke uses synthetic observations; actual benchmark navigation
requires the navigation execution interface described in the root README.

## Control route

Route: **native discrete evaluation, Base and Extra**. Both variants use the native MOVE_FORWARD / TURN_LEFT / TURN_RIGHT / STOP evaluator. No separate continuous controller was found in the inspected pinned release; STOP is terminal until reset.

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

## Attribution

Native source: [MIV-XJTU/JanusVLN](https://github.com/MIV-XJTU/JanusVLN).
The pinned revision has no repository-root LICENSE. Retain its per-file
Qwen/Meta/VGGT notices; bundled component notices do not establish a repository-wide
license. This adapter executes separately installed source rather than vendoring it.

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
