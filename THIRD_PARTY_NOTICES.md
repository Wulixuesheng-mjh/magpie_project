# Third-party notices

The files under `research/sources/` are unmodified research snapshots from
[yetone/magpie](https://github.com/yetone/magpie), commit
`6a6e4fefac9261db4e1eeb769665a21ebaefbd12`.

Copyright (c) 2026 yetone. Distributed under the MIT License; the complete
upstream notice is preserved at `research/sources/LICENSE`.

`src/intent_study/native.py` contains Python translations of selected behavior
from that project. The same upstream copyright and MIT permission notice apply
to those derived portions. These translations are research extracts, not a full
gateway implementation.

The public issue index contains source identifiers, URLs and collection/triage
metadata only. Issue bodies and API snapshots are not distributed in this
repository. Public accessibility is not a statement that issue content is
licensed for redistribution or approved for formal evaluation.

This notice does not assign a license to the independently authored parts of
this research project.

## 难度路由研究材料来源

- 基座模型：[dmis-lab/UltraBERT-380M](https://huggingface.co/dmis-lab/UltraBERT-380M)。
- 教师模型：vllm-sr/d3-ultra，及 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)。服务条款及权重许可适用于各自模型和生成输出。
- 真实请求数据源：[WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) 与 [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M)，早期蒸馏还使用 COIG、中文代码翻译数据、Infinity Instruct 和 Open Code 数据。数据版本与筛选统计见 [来源清单](docs/results/source-pool-manifest.json)。

本仓库新增公布的是作者的训练、推理和评测代码、人工构造的公开演示例句、聚合统计与冻结校验值。权重、完整数据、逐请求预测和第三方归档保留在其授权存储中。
