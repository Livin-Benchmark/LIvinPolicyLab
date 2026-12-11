# LivinPolicyLab · Navigation

[English](README.md) · [简体中文](README_zh.md)

Built on [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), LivinPolicyLab adapts the upstream toolkit to run navigation policies for [Livin Benchmark](https://github.com/Livin-Benchmark/LivinNavigationBenchmark). The benchmark supplies camera observations, executes robot motion and scores each episode. LivinPolicyLab supplies the policy, including its preprocessing, memory and action selection. A WebSocket connection lets the simulator and the model run on separate machines and in separate Python environments.

## Integrated policies

Select a model for its installation and evaluation guide.

| Policy | Policy | Policy | Policy | Policy |
| --- | --- | --- | --- | --- |
| [Uni-NaVid](policy/UniNaVid/README.md) | [LightNav-0](policy/LightNav/README.md) | [JanusVLN](policy/JanusVLN/README.md) | [SuperNav](policy/SuperNav/README.md) | [OmniNav](policy/OmniNav/README.md) |
| [OmniNav Fast](policy/OmniNavPointNav/README.md) | [OpenRUA](policy/OpenRUA/README.md) | [InternVLA-N1 with NavDP](policy/InternVLAN1NavDP/README.md) | [NavDP](policy/NavDP/README.md) | [X-NavDP](policy/XNavDP/README.md) |

## Quick start

For LightNav-0, run the following from the LivinPolicyLab root on a Linux machine with an NVIDIA GPU, Git and `uv`. The installer prepares the model environment, upstream source and checkpoint. The server listens on `127.0.0.1:19001`.

```bash
bash policy/LightNav/install.sh
CUDA_VISIBLE_DEVICES=0 bash policy/LightNav/setup_eval_policy_server.sh seed=0
```

Connect Livin Benchmark to the running policy at `ws://127.0.0.1:19001`. For task selection, episode limits and scoring, see the [Livin Benchmark evaluation guide](https://github.com/Livin-Benchmark/LivinNavigationBenchmark#evaluation-and-metrics).

## Observation and result

Language-navigation policies receive camera observations and an instruction. PointNav policies receive a goal relative to the robot. A navigation policy returns a local trajectory or STOP. The [adapter contract](CONTRIBUTING.md#model-and-navigation-contract) specifies the fields, frames and units.

### Image encoding

Use `encode_image_bit` and `decode_image_bit` for RGB image bytes. The policy server decodes camera images before passing them to the model.

## Add your own policy

To add an adapter, follow the [submission guide](CONTRIBUTING.md).

## License

The shared policy service, WebSocket transport and RGB image codec come from [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) and retain its [Apache-2.0 license](LICENSE). See each model’s guide for its source and checkpoint terms.
