# LongScope

**长视频多模态表征与时序定位引擎**

[English](README.md) · [建立视频库](docs/USAGE.md#natural-video-gallery) · [训练精排模型](docs/USAGE.md#train-the-7b-reranker) · [启动检索服务](docs/USAGE.md#serve-and-retrieve-a-clip)

> **“骑车的人停下来和别人交谈。”**<br>
> 自行车可能一直在画面里。要找到这段对话，关键在于判断骑车人何时停下。

LongScope 接收一句自然语言描述，返回源视频、起止时间和可播放的 MP4。双塔模型先检索可能匹配的时间窗。当排名靠前的片段得分接近时，视觉语言模型再结合问题和多帧画面判断哪个动作更符合描述。

```mermaid
flowchart LR
    V[源视频] --> I[多尺度时间窗]
    I --> R[向量召回]
    Q[自然语言查询] --> R
    R --> D{候选得分差距}
    D -->|接近| X[图文联合精排]
    D -->|领先明显| T[起止时间]
    X --> T
    T --> C[MP4 片段]
```

## 先试试精排策略

在仓库根目录用 Python 3.11 或更高版本运行。示例使用合成分数，CPU 即可运行，无需模型权重。

```bash
python -m longscope demo
python -m longscope calibrate examples/development.json
```

观察哪些查询触发了精排，以及精排是否改变了首选片段。要搜索自己的视频，请先按[使用指南](docs/USAGE.md)建库、校准策略并启动服务，再在另一个终端运行客户端。

```bash
python examples/search.py "The cyclist stops to talk to someone." --mode cascade --output clip.mp4
```

去掉 `--output` 可以只看命中信息。用 `coarse` 查看召回结果，或在相同候选上比较 `serial` 串行精排和 `batch` 合批精排。

## 如何区分相似场景中的不同动作

| 问题 | 方法 | 源码 |
| --- | --- | --- |
| 哪些时段值得看？ | 在多个时间尺度上聚合画面表征，比较归一化后的文本与视频向量。 | [视频库](longscope/gallery.py) · [可选的转写文本融合](longscope/hybrid.py) |
| 哪个动作更符合描述？ | 将同视频中容易混淆的片段作为难负例，用 LoRA 微调交叉编码器，同时学习片段间的相对顺序与单片段相关性。 | [训练](longscope/train_reranker.py) · [精排](longscope/reranker.py) |
| 哪些请求需要调用大模型？ | 在开发查询上校准召回分差阈值。触发精排后，将模型对 Yes 和 No 的打分差与召回分融合。 | [排序策略](longscope/ranking.py) |
| 如何拿到原片？ | 按视频显示时间戳抽帧，用 FFmpeg 从源文件裁出选中的时段。 | [视频处理](longscope/video.py) · [本地服务](longscope/service.py) |

[双塔训练](longscope/tower/train.py)支持多维嵌套表征学习、跨卡负例和梯度缓存。检索示例直接使用基座嵌入模型，可以独立运行。

## 开发与测试

```bash
python -m unittest discover -s tests -v
```

[可选依赖与测试范围](docs/USAGE.md#first-run-on-cpu) · [参与开发](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

请自备视频和模型权重。第三方模型与媒体沿用各自的许可协议。
