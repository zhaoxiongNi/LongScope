# LongScope · 长视频多模态表征与时序定位引擎

[English](README.md) · [训练与推理](docs/USAGE.md) · [实验结果](docs/RESULTS.md) · [参与开发](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

给定一句描述，LongScope 从视频库中找出对应事件，返回原视频、起止时间和可播放的 MP4 片段。双塔先定位候选窗口，只有前两名得分接近时，级联策略才让 7B 模型重新查看画面。

| 模块 | 默认模型或组件 | 工作方式 |
| --- | --- | --- |
| [视频召回](longscope/gallery.py) | Qwen3-VL-Embedding-2B | 每段视频划分为 24 个时间单元，按 6 个尺度聚合成 58 个窗口。 |
| [跨模态精排](longscope/reranker.py) | Qwen-VL（7B） | 联合编码查询与候选画面，对前 5 个窗口分别采样至多 16 帧。 |
| [在线服务](longscope/service.py) | FastAPI、FFmpeg | 支持候选合批、按需精排和原片切片。 |

## 快速开始

在仓库根目录运行以下命令。Python 3.11 及以上版本即可在 CPU 上校准[示例分数](examples/development.json)，无需下载权重。

```bash
python -m pip install -e .
longscope calibrate examples/development.json --budget 0.5
```

示例得到融合权重 **0.025** 和分差阈值 **0.06**。按来源交叉验证时，6 个示例中有 4 个触发精排。预算指定分位数，实际调用比例会随数据变化。示例分数为人工构造，仅供检查接口。

### 搜索自己的视频

按[运行指南](docs/USAGE.md)配置 GPU、建立索引、完成开发集校准并启动服务。随后在第二个终端查询片段。

```bash
python examples/search.py "A boat leaves the dock." --mode cascade --output clip.mp4
```

省略 `--output` 可仅查看命中区间和分段耗时。将 `--mode` 切换为 `coarse`、`serial`、`batch` 或 `cascade`，即可对比同一查询在不同推理策略下的结果。

## 训练与检索

- **[交叉编码器](longscope/train_reranker.py)**　在视频内时序难例和跨视频语义难例上通过 LoRA 联合优化成对排序与单片段匹配。
- **[双塔训练](longscope/tower/train.py)**　独立实验结合 2048/512 维 MRL、可微跨卡负例和梯度缓存。
- **[混合检索](longscope/hybrid.py)**　支持 HNSW、BM25 和倒数排名融合。自然视频主评测的召回端为基座双塔与精确内积检索。

## 实验结果

| 内部评测 | 基线 | 对照 |
| --- | ---: | ---: |
| 首位命中率，时间交并比 ≥ 0.5，共 367 条查询 | 纯召回 25.61% | **融合精排 32.15%** |
| 单并发 HTTP 中位延迟 | 逐候选串行 3.45 秒 | **合批与级联 2.61 秒** |

首行衡量完整精排阶段的收益。服务测试在单张 RTX 3090 上对比 325 条开发查询，吞吐提升 35.4%，首位命中减少 5 条。[查看基线、消融和适用范围](docs/RESULTS.md)。

```bash
python results/verify.py
python -m unittest discover -s tests -v
```

复算脚本读取[历史汇总](results/summary.json)。复现实机实验需自备视频、标注与权重。当前版本按时间戳解码，历史实验读取预计算帧缓存。缺少可选依赖时，对应测试会明确跳过。

## 许可协议

本仓库的代码与文档采用 [Apache License 2.0](LICENSE)。第三方依赖、模型权重和数据集遵循各自的许可条款。
