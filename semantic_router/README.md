# Semantic Router 对比工作台

Python 3.11+ 即可启动本地页面。Windows 双击 `start.cmd`，或进入本目录执行 `python -B -X utf8 server.py`，访问 [工作台](http://127.0.0.1:18792/)。本机服务只监听回环地址。无私有评测数据时提供作者构造的公开演示请求和参考档位，历史结果统计等待私有归档。

## 连接模型

工作台支持并行调用三路难度模型。历史六分类界面也可以连接已有意图服务。

| 模型 | 本机端口 | 协议 |
|---|---:|---|
| 自训练 UltraBERT | 28120 | /v1/systemone |
| Vela 3.1 Pico | 28114 | /v1/systemone |
| 老师的 UltraBERT v3 | 28117 | / |
| 历史意图头（可选） | 28118 | /v1/systemone |

使用自己的 SSH 配置文件设置目标别名、跳板及认证。运行 `tunnel.cmd` 前设置以下环境变量，按实际部署填写远端端口，或自行建立回环转发。

```powershell
$env:MAGPIE_SSH_TARGET = "my-gpu-host"
$env:MAGPIE_REMOTE_DEPLOYED_PORT = "8100"
# 可选其他服务
# $env:MAGPIE_REMOTE_VELA_PORT = "<实际端口>"
# $env:MAGPIE_REMOTE_V3_PORT = "<实际端口>"
# $env:MAGPIE_REMOTE_INTENT_PORT = "<实际端口>"
.\tunnel.cmd
```

自训练默认绑定既有 1024 token 边界重训版，模型 ID 为 `magpie-ultrabert-380m-router-1024`。若切换独立候选，启动工作台前明确设置 `MAGPIE_DEPLOYED_MODEL_ID`、`MAGPIE_DEPLOYED_MODEL_SHA256` 与 `MAGPIE_DEPLOYED_DISPLAY_NAME`。适配器将核验模型卡、权重校验值、实际截断长度及响应概率。单次往返耗时包含连通后网络和推理时间；模型间分词数可能不同。

如果本地保留原归档，可以设置 `MAGPIE_ARCHIVE_DIR` 指向包含 `batch_route_36.json` 和 `batch_intent_18.json` 的目录。扩展复测包用 `MAGPIE_SUPPLEMENT_ARCHIVE` 配置。默认也会查找原项目的归档位置。原始文本、参考标签与预测只保存在用户授权的私有数据位置。

输入检查、实时判别、JSON与历史回放均在工作台提供。命中本地敏感词规则时，发送前需要确认。规则可能误报或漏报，避免提交真实密钥。

## 离线测试

```powershell
python -B -X utf8 -m unittest -v test_platform
```

未配置私有归档时，归档专用测试跳过，公开演示、概率校验、本地脱敏和请求验证测试仍会执行。
