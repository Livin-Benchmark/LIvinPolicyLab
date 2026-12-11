# OmniNav Action Former language navigation

Upstream: https://github.com/amap-cvlab/OmniNav, commit e8b485953c6555e841a3283c3e3a4f7d8d0f24c3. Checkpoint: chongchongjj/OmniNav, revision 279cd700e0c959f9c5826afac10a28de85b80ca8. Upstream attribution and license remain with the source checkout. The Slowfast coordinate-goal checkpoint is a different variant and is not used here.

The adapter extracts the upstream R2R/RxR QwenModel and Waypoint_Agent classes without importing Habitat. It preserves the original prompt, processor, 640x569 current images, historical front images, 20-frame history management, Action Former scaling (0.3 m), all five waypoint/heading/arrival heads, first polar action selection and STOP iff all five arrival logits are nonnegative. Current views have native left/right/front order. It receives three decoded RGB views, a language instruction and episode-relative measured XY/yaw odometry. It receives no goal coordinates, maps, semantic labels or reference routes. Encoded images use the shared LivinPolicyLab RGB codec. Reset clears history, pending observations, STOP and model rope cache.

The public result is a single cumulative base_link endpoint: radius is the first predicted waypoint norm, bearing and yaw are the first predicted heading. All five raw predictions are retained in the optional RUN_LOG_DIR. Native Habitat teleport/navmesh snap/recovery and ground-truth stagnation termination are not imported. Physics execution belongs to the benchmark. LivinBenchmark executes the endpoint with its configured trajectory follower and locomotion policy, then captures a fresh observation. The robot, camera height, body clearance and contact dynamics differ from official Habitat evaluation. This is a physical simulation adaptation, not an official Habitat score. Episode budgets are configured by the benchmark. See the [evaluation guide](https://github.com/Livin-Benchmark/LivinNavigationBenchmark#evaluation-and-metrics).

## Install and run

Run `bash policy/OmniNav/install.sh` from the repository root. Requires Python 3.10, compatible CUDA/PyTorch and FlashAttention. The script pins the upstream source, overlays its custom Transformers model code and downloads the checkpoint. A reused compatible native environment can be selected with OMNINAV_ENV; model/source overrides are OMNINAV_ASSETS and OMNINAV_SOURCE, and an isolated custom Transformers source tree can be selected with OMNINAV_TRANSFORMERS. Installation is provided; a fresh installation is not part of the reported runtime validation.

```bash
CUDA_VISIBLE_DEVICES=0 bash policy/OmniNav/setup_eval_policy_server.sh
bash policy/OmniNav/eval.sh -- python /path/to/benchmark_client.py
```

The benchmark supplies the environment/client to deploy.eval_one_episode. One episode owns each service; reset between episodes. No multi-episode batching or training is implemented. The eval wrapper propagates client failures and stops its owned server. Actual native inference, RGB RPC, history/reset tests and benchmark results are recorded separately from installation readiness.
