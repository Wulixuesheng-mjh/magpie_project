# Magpie · UltraBERT 难度路由研究

本项目研究小型决策模型如何根据用户请求的实际交付难度，选择合适的生成后端。当前主要任务是 **fast / standard / strong 三档路由分类**，以 UltraBERT-380M 为学生模型，在单张 RTX 4090 上进行蒸馏、长文本微调与 Semantic Router 网关回放。

## 当前结果

2026-12-28，固定 1024 token、60% 头部与 40% 尾部截断，在新的 60 条真实长请求上完成补样重训对照。

| 模型 | 三档准确率 | Macro-F1 | strong 漏判 | 32 并发 RPS |
|---|---:|---:|---:|---:|
| 原 A2 | 21/60（35.0%） | 0.284 | 18/20 | 86.32 |
| 平等预算旧数据续训 | 23/60（38.3%） | 0.334 | 17/20 | 85.72 |
| 交付难度补样重训 | **33/60（55.0%）** | **0.536** | **10/20** | **85.55** |

新增 156 条训练样本（144 条同背景分档构造请求、12 条原始真实请求），两组从同一 A2 检查点训练 72 步。补样组两个跨两档错误率均为 10%，相对原 A2 各增加 5 个百分点。本轮参考档位由单人独立复核，采用一个训练种子，尚需新盲测确认稳定性。

完整实验、混淆矩阵、吞吐、延迟以及历史失败实验见 [研究结果](docs/ultrabert-routing-results.md)。

## 模型版本与部署

| 版本 | 用途 | 上限与策略 | SHA-256 前缀 |
|---|---|---|---|
| 12 月 14 日边界重训版 | 既有工作台默认部署配置 | 1024，`head_tail` | `a4d7feed` |
| A2 | 冻结研究基线 | 1024，`head_tail` | `4de63799` |
| A2 交付难度补样版 | 最新候选检查点 | 1024，`head_tail` | `e2bebfb8` |

`task_priority` 是可选的动态截断。真实长请求上的两轮对照只净增 1 条正确判定，吞吐和 P95 未满足验收门槛。默认仍为 `head_tail`。完整 SHA-256 及证据包校验值见结果页。

## 目录

- [`src/intent_study/dynamic_truncation.py`](src/intent_study/dynamic_truncation.py) — 基于实际 token ID 的截断与动态选择。
- [`scripts/serve_ultrabert_route.py`](scripts/serve_ultrabert_route.py) — 含合批、固定分类头、模型版本校验的 System One 推理服务。
- [`semantic_router/`](semantic_router/README.md) — 三模型工作台、实时判别、历史归档的可选回放和部署模板。
- [`experiments/router_distillation/`](docs/ultrabert-routing-reproduction.md#1-教师标注与100000条蒸馏) — D3-ultra、Qwen 教师标注、数据冻结、三档 KL 蒸馏。
- [`experiments/long_context/`](docs/ultrabert-routing-reproduction.md#2-a2长背景交付难度补样) — 同背景训练数据构建、匹配对照、续训、真实网关评测和归档复核。
- [`docs/results/`](docs/results) — 逐项汇总指标、教师与学生校验值及数据来源清单。

## 快速运行

在 Python 3.11+ 的 CUDA 环境中安装路由依赖。训练与推理使用 BF16 支持的 RTX 4090，原实验记录为 PyTorch 2.10.0+cu128、Transformers 5.21.0。历史意图分类的可选依赖组与路由环境各自安装。

```bash
python -m pip install -e '.[routing]'
export ULTRABERT_CHECKPOINT=/path/to/authorized/checkpoint
export ULTRABERT_WEIGHTS_SHA256=YOUR_CHECKPOINT_SHA256
export ULTRABERT_MAX_LENGTH=1024
export ULTRABERT_TRUNCATION_STRATEGY=head_tail
python scripts/serve_ultrabert_route.py
```

模型目录须包含固定的三档分类头、配置、tokenizer 和 `model.safetensors`。服务默认监听 `127.0.0.1:8100`，模型 ID 为 `magpie-mixed-window-pilot`。容器部署可以通过 `ULTRABERT_HOST`、`ULTRABERT_PORT` 与 `ULTRABERT_MODEL_ID` 配置。模型卡与健康检查用于验证实际版本。

Windows 工作台双击 `semantic_router/start.cmd`，或执行 `python semantic_router/server.py` 后访问 [本机工作台](http://127.0.0.1:18792/)。本机模型连接、SSH 环境变量及可选私有归档见[工作台文档](semantic_router/README.md)。公开演示样例没有历史模型预测。

## 复现与数据

详细流程见 [蒸馏、长文本重训与网关评测复现](docs/ultrabert-routing-reproduction.md)。公开仓库包含代码、配置模板和聚合指标。模型权重、真实请求原文、逐条标签及预测、老师的归档、凭据和机器地址应放入私有存储。数据来源与上游源码注明于 [第三方来源](THIRD_PARTY_NOTICES.md)。

执行离线检查：

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
cd semantic_router
python -m unittest -v test_platform
```

历史意图识别基线保留在 [原生分类流程](docs/magpie-intent-flow.md)、[标注规范](docs/annotation-guide.md)与 [工作记录](docs/work-log.md)。当前三档难度头已有单独的训练及部署入口。
