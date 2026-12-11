# OmniNav PointNav

This adapter uses the coordinate-conditioned **fast branch** of
[amap-cvlab/OmniNav](https://github.com/amap-cvlab/OmniNav), source revision
`e8b485953c6555e841a3283c3e3a4f7d8d0f24c3`, and
[chongchongjj/OmniNav_Slowfast](https://modelscope.cn/models/chongchongjj/OmniNav_Slowfast),
revision `3159d6893927e7043b837b27eddca090ba47c143`.
It uses `infer_ovon_slowfast/qwen_utils.py:get_result_fast` semantics, with the
benchmark's final goal as the coordinate target. It does not run the slow
language/object-goal planner. Existing `policy/OmniNav` remains the language
R2R/RxR adapter. Retain the upstream license and model card with downloaded assets.

## Install and run

Python 3.10, CUDA and a FlashAttention-2 compatible GPU are required. Use a
separate environment: the native source patches Transformers with Action Former.
From the LivinPolicyLab root:

```bash
bash policy/OmniNavPointNav/install.sh
CUDA_VISIBLE_DEVICES=0 bash policy/OmniNavPointNav/setup_eval_policy_server.sh
bash policy/OmniNavPointNav/eval.sh -- /path/to/sim/python /path/to/Livin_benchmark/scripts/eval_navigation.py \
  --task /path/to/pointnav/task.json --output /path/to/run --server-env POLICY_SERVER_URL
```

`OMNINAV_POINTNAV_ENV` selects the environment (default `.venv-omninav-pointnav`),
`OMNINAV_POINTNAV_SOURCE` the source checkout (default `.model-sources/OmniNavPointNav`),
and `OMNINAV_POINTNAV_ASSETS` the checkpoint directory (default
`checkpoints/OmniNavPointNav`). The installer pins source and model revisions.
`OMNINAV_POINTNAV_PORT`, `OMNINAV_POINTNAV_LOG_DIR` and
`OMNINAV_POINTNAV_START_TIMEOUT` configure the eval wrapper. It accepts
`-- <benchmark command>`, not `--smoke`. To separate model and simulator hosts,
start the service with `host=0.0.0.0 port=19017` and give the benchmark
`--server ws://MODEL_HOST:19017`.

## Input and execution

`deploy.yml` requests front/left/right RGB, episode-relative odometry, and
`observations.task: [pointgoal]`. The benchmark supplies the final goal as
`obs.task = {type: pointnav, pointgoal: [forward_m, left_m]}` in the observation-time
base frame. It supplies no GT route. `observation_fields` maps these inputs.
The shared server decodes RGB; the adapter preserves upstream image preprocessing.

The fast prompt receives four historical front views, current left/front/right
views and six coordinate tokens: four historical positions, current origin,
and target. History selection follows native sampling over the last twelve
observations; startup repeats the first view. Odometry is rotated into current
right/forward coordinates; the final target is `[-left, forward]`. Native
centimetre rounding and division by 0.3 are retained. The complete multimodal
forward call clears rotary offsets as in the native inference setup.

The first of five predicted actions is executed using native polar semantics:
radius is `norm(waypoint[0]) * 0.3`, heading is `atan2(sine[0], cosine[0])`,
then converted to cumulative base_link XY/yaw. The native fast function predicts
arrival heads but does not use them to issue STOP. The adapter therefore does
not synthesize STOP from those heads or goal distance. Benchmark budgets and
guards still terminate episodes. Metrics and success scoring are out of scope.

`reset` clears history/rotary state while retaining model weights. One episode
per service is supported; `deploy.py` reuses the shared reset/observe/act loop.
The helper loader imports only the pinned native preprocessing functions and
prompt, avoiding unrelated Habitat runtime dependencies.

## Checks

```bash
PYTHONPATH=.. .venv-omninav-pointnav/bin/python -m unittest discover -s tests -p test_pointnav_adapters.py -v
bash -n policy/OmniNavPointNav/install.sh policy/OmniNavPointNav/eval.sh policy/OmniNavPointNav/setup_eval_policy_server.sh policy/OmniNavPointNav/setup_eval_env_client.sh
```

The WS fixture checks coordinate/odometry transport, first-action execution,
reset and absence of invented STOP. Real-weight synthetic-image WS inference
has also run; this does not establish physical navigation performance.
