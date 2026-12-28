# 蒸馏与长文本难度路由复现

以下命令在仓库根目录运行。研究用私有文件可放到 `data/private/`，输出可写到 `outputs/`，二者均被 Git 忽略。使用合法获得的固定模型与数据版本，并在生成标签前完成数据范围和服务权限确认。GPU 实验与离线本地单元测试是不同的运行条件。

## 1. 教师标注与100000条蒸馏

`experiments/router_distillation/run_router_pilot.py` 保留了 D3 的最小研究流程和三档题目，`run_curve.py` 支持 5K、20K、100K 级别嵌套抽样，按固定的数据、标识和教师版本冻结。API key 通过环境变量或用户自己的私有文件传入。数据池来源和固定 hash 可查看 [source-pool-manifest.json](results/source-pool-manifest.json)。早期学习曲线脚本本身使用 mmBERT；实际 UltraBERT 全量训练使用独立脚本。

```bash
# 小规模教师连通与分类标签生成
python experiments/router_distillation/run_router_pilot.py outputs/d3-pilot prepare
python experiments/router_distillation/run_router_pilot.py outputs/d3-pilot label --limit 36

# 已冻结的100K/1K教师数据放在 data/private/d3-100k
python experiments/router_distillation/train_ultrabert_router.py \
  --base "$ULTRABERT_BASE" --data data/private/d3-100k --out outputs/d3-ultrabert
```

`ULTRABERT_BASE` 指向固定 revision 的本地 UltraBERT snapshot。教师训练数据需要 `inputs.jsonl`、`teacher-labels.jsonl`、`freeze.json`、`artifact.json`，两份数据逐条 ID 对应、概率列按 fast/standard/strong 校验、split 为 train / validation。训练器核对文件哈希、教师元数据及训练100K/验证1K条数。更正后的 12 条训练边界标签使用 `rebuild_data.py` 生成，原始与修正版数据均为私有材料。

Qwen 对照使用固定 `Qwen/Qwen3-4B-Instruct-2507` revision `cdbee75f17c01a7cc42f958dc650907174af0554`。从三个选项的条件下一 token 概率构造软标签，按请求 ID 轮转选项顺序，并保留相同人工修正。先验证输入、题目和修正文件，再启动本地标签生成。

```bash
python experiments/router_distillation/label_qwen.py \
  --source data/private/d3-corrected --question configs/route-question.json \
  --base "$QWEN_BASE" --out outputs/qwen-labels --verify
# 校验通过且目标目录已按说明准备后，去掉 --verify 执行标注
# 对输出的 labels 目录复用上述 UltraBERT 训练器
```

`audit_teacher_targets.py --old <旧标签目录> --new <新标签目录> --output <输出文件>` 比较同一冻结输入的老师原始及训练目标分布。保存每轮模型训练指标并分别使用教师一致率和独立任务标签准确率。

如需复现更早的数据池抽样，请在 `MAGPIE_CURVE_DIR` 设置自己的本地工作目录，按 `run_curve.py` 中指定的相对文件结构准备固定数据源及独立 benchmark，执行 `python experiments/router_distillation/run_curve.py --help`。公开代码不会自动发起全量调用。

## 2. A2长背景交付难度补样

形成新独立验收集和同背景三档任务设计后，先审计来源隔离。候选及 corpus 是 JSONL，包含 `id`、`text`，有会话 ID 时同时核查 `conversation_id`。

```bash
python experiments/long_context/audit_sources.py \
  --candidates data/private/candidate-pool.jsonl \
  --corpus initial=data/private/initial-inputs.jsonl \
  --corpus a2=data/private/A2-train.jsonl \
  --corpus historical=data/private/historical-holdout.jsonl \
  --out outputs/pool-audit.json
```

真实实验需列出全部相关训练、开发、历史验收语料。构建脚本的私有 `design.json` 包含 `holdout`、`holdout_notes`、`real`、`real_notes` 和 `groups`；前两类映射是按原候选池行序号的参考档位与任务复核，`groups` 每条依次包含源行序号、领域及三档本次交付要求。冻结后检查所有源会话互斥，任务跨度在真实 tokenizer 下完全进入头尾窗口。原始设计及标注数据由项目组私下提供。

```bash
RUN=outputs/a2-deliverable
python experiments/long_context/build.py \
  --pool data/private/candidate-pool.jsonl --audit outputs/pool-audit.json \
  --design data/private/design.json --tokenizer "$A2/tokenizer.json" --run-dir "$RUN"
# 再次对实际使用的120份源原文运行 audit_sources.py：
# --candidates "$RUN/source-audit-input.jsonl" ... --require-disjoint
# 将审计输出保存在 "$RUN/source-audit-input-audit.json"
# 将首次完整池审计复制至 "$RUN/pool-audit.json"
python experiments/long_context/prepare_train.py \
  --run-dir "$RUN" --a2-train data/private/A2-train.jsonl \
  --prior-boundary-train data/private/boundary-train.jsonl --checkpoint "$A2"
python experiments/long_context/train_a.py --base "$A2" --data "$RUN/Replay" \
  --output "$RUN/runs/Replay" --length 1024 --seed 5281024
python experiments/long_context/train_a.py --base "$A2" --data "$RUN/Supplement" \
  --output "$RUN/runs/Supplement" --length 1024 --seed 5281024
```

`A2` 为经 [结果页](ultrabert-routing-results.md#4-检查点登记) 校验的起始检查点。构建器、续训器核对冻结和输入 SHA-256，保证同档位、共享位置、72步及1024 token。两个新模型的权重 SHA-256 在训练报告 `metrics.json` 中登记。用权重实际哈希构建 `checkpoint-hashes.json` 的 `A2`、`Replay`、`Supplement` 三键映射。

## 3. Semantic Router 网关实验

先启动待测权重的 System One 服务，再通过独立配置接入实际 Semantic Router 网关。参考 [配置模板](../configs/semantic-router-comparison.example.yaml) 建立同一网络内的适配器和网关。该模板保留实验的双部署及三档规则结构，后端供应商和本地密钥文件位置需填写实际授权配置。实验的分类回放只调用 `/v1/systemone`。

```bash
export ULTRABERT_CHECKPOINT="$RUN/runs/Supplement/checkpoint"
export ULTRABERT_WEIGHTS_SHA256="$SUPPLEMENT_SHA"
export ULTRABERT_MAX_LENGTH=1024
export ULTRABERT_TRUNCATION_STRATEGY=head_tail
export ULTRABERT_MODEL_ID=magpie-mixed-window-pilot
python scripts/serve_ultrabert_route.py
# 另一终端，在网关准备好之后
python experiments/long_context/replay_systemone.py \
  --run-dir "$RUN" --arm Supplement --sha "$SUPPLEMENT_SHA" \
  --gateway http://127.0.0.1:18915 --adapter http://127.0.0.1:8100
```

逐模型启动并回放同一冻结文件。每条请求校验模型 ID、SHA-256、实际截断、预测状态、三档概率。先单并发全量回放，后在1、4、8、16、32并发各完整回放3轮（8秒超时）。P95/P99为最近秩分位数，RPS为有效判定数/真实墙钟时间。各轮日志存入 `eval-<arm>/`，适用于补样归档的复核器。动态截断对照使用同一权重，分别设置 head_tail/task_priority，传入 `--strategy` 校验，必要时 `--output` 指向对应归档目录。

证据保留统计使用 `measure_retention.py --tokenizer <tokenizer.json> --input <marked-holdout.jsonl> --output <retention.jsonl>`。输入证据跨度用原始文本字符 offset 记录，实际 token ID 选择由服务中相同函数实现。

如已获得相应私有证据压缩包，`verify_deliverable.py <归档目录> <压缩包SHA256> <tokenizer.json>` 和 `verify_dynamic.py <归档目录> <v1SHA256> <v2SHA256> <tokenizer.json>` 执行独立哈希核验与聚合指标重算。压缩包不在此仓库，已验证的聚合结果及其校验值在[结果页](ultrabert-routing-results.md)公开。
