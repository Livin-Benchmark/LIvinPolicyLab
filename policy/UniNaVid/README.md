# Uni-NaVid inference adapter

This adapter preserves the native VLN-CE two-action queue and per-action image
collection. It returns the [navigation contract](../../README.md#observation-and-result).
It is inference-only and does not import Habitat.

## Sources and assets

- Model: [jzhzhang/Uni-NaVid](https://github.com/jzhzhang/Uni-NaVid/tree/79ef5ea3fea14c205342d1ab070563d84c7a966a),
  revision `79ef5ea3fea14c205342d1ab070563d84c7a966a`.
- Full checkpoint/tokenizer: `Jzzhang/Uni-NaVid`, revision
  `0437222534b2a19abeb20710bfd53c44c5bf3dd4`.
  [assets.json](assets.json) records 14 file sizes/SHA-256, including EVA-ViT-G
  and the two pinned upstream image processor files.
- Generation/cadence: `jzhzhang/NaVid-VLN-CE`, revision
  `ce2f804a43fb23f1d52431ec24be1acf74c3f4f4`.
- `backend.py` adapts native full-checkpoint loading and generation, removing
  simulator/visualization dependencies and adding asset paths. See
  [MIT attribution](LICENSE-UniNaVid.txt) and
  [source manifest](assets.json).

## Installation

Host prerequisites: Linux x86-64, Git, `uv`, `flock` (util-linux), network access,
and an NVIDIA driver
supporting the pinned Torch 2.0.1 CUDA 11.7 runtime. Python 3.10 is provisioned by
`uv`. Run from this checkout:

```bash
bash policy/UniNaVid/install.sh
```

Set `UV_BIN=/absolute/path/to/uv` if `uv` is outside PATH. Defaults are
`.venv-uninavid`, `.model-sources/UniNaVid`, and `checkpoints/UniNaVid`; override with
`UNINAVID_ENV`, `UNINAVID_SOURCE`, and `UNINAVID_ASSETS`.
`requirements.in` records direct runtime constraints and `requirements.txt` pins
all resolved dependencies. For an existing verified offline wheel directory, set
`UNINAVID_WHEELS=/absolute/path/to/wheels`; the installer then uses that directory
with `--no-index` for dependencies and editable-build requirements. The installer rejects incompatible installed versions
and changed native source rather than replacing them silently. Native source is
imported through the launcher's `PYTHONPATH`; its package metadata declares unused
training/UI dependencies and is deliberately not installed.

The full checkpoint path uses native PyTorch attention. FlashAttention,
DeepSpeed, PEFT, bitsandbytes, training packages, UI packages, and Habitat are not
needed by this inference import path. This model-only recipe preserves upstream
Torch/Transformers/processor computation; it does not install the entire training
recipe. No Vicuna base checkpoint is required for full-checkpoint loading.

Asset preparation downloads missing checkpoint files at the pinned revision and
missing EVA weights from the recorded source, copies the pinned image processor,
and verifies every file. Existing assets are reused and checksum failures remain
errors. A rerun never silently overwrites an existing invalid asset. When using
an HF mirror, set `HF_ENDPOINT` externally before installing.

## Launch and evaluation

Expose one GPU and launch the shared service:

```bash
CUDA_VISIBLE_DEVICES=0 bash policy/UniNaVid/setup_eval_policy_server.sh
# Optional shared config overrides:
bash policy/UniNaVid/setup_eval_policy_server.sh host=0.0.0.0 port=19000
```

The wrapper sets offline model loading and resolves all three asset paths. Its
remaining arguments are shared `--overrides` entries. The default binds loopback
port 19000. Direct Python callers may instead set `model_path`,
`vision_checkpoint`, and `image_processor`; `asset_root` resolves embedded
relative paths without modifying the checkpoint.

```bash
# Synthetic encoded-RGB RPC, three steps in each of two reset episodes:
bash policy/UniNaVid/eval.sh --smoke
# Maintainer-supplied benchmark client; receives POLICY_SERVER_URL:
bash policy/UniNaVid/eval.sh -- python /path/to/benchmark_client.py
```

`eval.sh` owns its server, waits for readiness, propagates client failure and
cleans up that process. `UNINAVID_PORT`, `UNINAVID_START_TIMEOUT` (seconds), and
`UNINAVID_LOG_DIR` configure orchestration. Logs default to `runs/uninavid/`.
The actual benchmark API is unavailable; the client wrapper runs the supplied
command and rejects a missing command. `--smoke` is synthetic validation and
provides no navigation metrics.

## Observation and execution

`observation_fields` maps `vision.front.color` and `instruction`. Transport decodes
RGB; native processing performs resize and normalization. Encoded RGB must remain
under `vision.<camera>.color`; arbitrary mapped paths accept decoded arrays only.

`forward_step_m=0.25` and `turn_angle_deg=30` reproduce native VLN-CE magnitudes.
Left has positive yaw and right negative yaw in the fixed `base_link` convention.
Each response contains one action endpoint or explicit STOP. Native generation
keeps the first two actions and collects an RGB observation before serving each
queued action. Each process supports one active episode.

Do not change instruction mid-episode. Reset clears image history, pending actions
and both native feature caches while retaining weights. Generation/parse errors
clear possibly partial state; restart the trial. Ground-truth-distance and
step-budget overrides belong to the evaluator. Long-episode feature-cache memory
and navigation quality remain unmeasured.

## Testing

Run the repository CPU tests and this policy's `eval.sh --smoke` using its model
environment. Smoke uses synthetic observations; actual benchmark navigation
requires the navigation execution interface described in the root README.

## Control route

Route: **native discrete evaluation**. Keep the native two-action cutoff, 0.25 m / 30 degree primitives and queued-step observations. Explicit STOP clears remaining motion and blocks further inference until reset.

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
