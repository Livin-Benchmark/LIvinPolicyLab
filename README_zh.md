# LivinPolicyLab · 导航

[English](README.md) · [简体中文](README_zh.md)

LivinPolicyLab 基于 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)，为 [Livin Benchmark](https://github.com/Livin-Benchmark/LivinNavigationBenchmark) 提供导航策略。Benchmark 提供相机观测、执行机器人动作并评估每个 episode。LivinPolicyLab 负责模型推理，包括观测预处理、历史状态维护和动作选择。两端通过 WebSocket 通信，可以分别部署在不同机器上，使用各自的 Python 环境。

## 已集成策略

点击模型名称可查看对应的安装和评测指南。

| 模型 | 模型 | 模型 | 模型 | 模型 |
| --- | --- | --- | --- | --- |
| [Uni-NaVid](policy/UniNaVid/README.md) | [LightNav-0](policy/LightNav/README.md) | [JanusVLN](policy/JanusVLN/README.md) | [SuperNav](policy/SuperNav/README.md) | [OmniNav](policy/OmniNav/README.md) |
| [OmniNav Fast](policy/OmniNavPointNav/README.md) | [OpenRUA](policy/OpenRUA/README.md) | [InternVLA-N1 with NavDP](policy/InternVLAN1NavDP/README.md) | [NavDP](policy/NavDP/README.md) | [X-NavDP](policy/XNavDP/README.md) |

## 快速开始

以 LightNav-0 为例，在配备 NVIDIA GPU、Git 和 `uv` 的 Linux 机器上，从 LivinPolicyLab 根目录运行以下命令。安装脚本准备模型环境、上游源码和权重，服务默认监听 `127.0.0.1:19001`。

```bash
bash policy/LightNav/install.sh
CUDA_VISIBLE_DEVICES=0 bash policy/LightNav/setup_eval_policy_server.sh seed=0
```

服务启动后，Livin Benchmark 可通过 `ws://127.0.0.1:19001` 连接策略。任务选择、运行时限和评分规则见 [Livin Benchmark 评测指南](https://github.com/Livin-Benchmark/LivinNavigationBenchmark#evaluation-and-metrics)。

## 观测与输出

语言导航策略接收相机观测和指令，点目标导航策略接收相对于机器人的目标位置。导航策略输出局部轨迹或 STOP。字段、坐标系和单位见[适配器接口说明](CONTRIBUTING.md#model-and-navigation-contract)。

### 图像编码

RGB 图像字节使用 `encode_image_bit` 和 `decode_image_bit` 编解码。策略服务将相机图像解码后传给模型。

## 接入新策略

新增适配器请参阅[提交指南](CONTRIBUTING.md)。

## 许可证

共享策略服务、WebSocket 通信和 RGB 图像编解码器来自 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)，沿用其 [Apache-2.0 许可证](LICENSE)。各模型的源码和权重许可条款见对应模型指南。
