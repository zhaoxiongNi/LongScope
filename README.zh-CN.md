<h1 align="center">LongScope</h1>
<p align="center"><strong>长视频多模态表征与时序定位引擎</strong></p>
<p align="center">
  <a href="https://github.com/zhaoxiongNi/LongScope/actions/workflows/test.yml"><img alt="CPU checks" src="https://github.com/zhaoxiongNi/LongScope/actions/workflows/test.yml/badge.svg?branch=main"></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-357769"></a>
</p>
<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#natural-video-gallery">视频建库</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#serve-and-retrieve-a-clip">检索接口</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#train-the-7b-reranker">模型训练</a> &nbsp;·&nbsp; <a href="CONTRIBUTING.md">参与开发</a>
</p>

LongScope 接收一句自然语言描述，从视频库中找出对应的动作，返回源视频、起止时间和 MP4 片段。

## 搜索一个动作

同一段视频里，骑车人先经过路口，再停下交谈。检索“自行车”容易找到这两个片段。要找到交谈开始的时刻，精排模型还需要结合查询比较各片段中的连续画面。

按[使用指南](docs/USAGE.md)建立本地索引、启动服务后，在仓库根目录运行以下示例。

```python
from pathlib import Path
from examples.search import search

result = search("The cyclist stops to talk to someone.", output=Path("clip.mp4"))
match = result["match"]
print(match["video_id"], match["start"], match["end"])
```

省略 `output` 即可只取时间戳。给出文件路径时，客户端将选中时段保存为可播放的片段，已有文件会保留。

## 快速体验

只想看看精排什么时候能改变结果？使用 Python 3.11 或更高版本，在 CPU 上运行以下命令。示例使用合成分数，无需模型权重或视频。

```bash
python -m longscope demo
python -m longscope calibrate examples/development.json
```

第一条查询的两个候选得分接近，精排把原来的第二名选为结果。第二条查询中，第一名领先明显，系统直接返回该窗口。校准命令演示如何从开发查询中选择融合权重和分差阈值。

## 选择检索模式

| 模式 | 适合检查的问题 |
| --- | --- |
| `coarse` | 双塔模型首先找到了哪个时间窗？ |
| `serial` | 逐个查看候选时，视觉语言模型更倾向哪个片段？ |
| `batch` | 把相同的候选合批打分，排序是否一致？ |
| `cascade` | 只在召回分差较小时精排，哪些查询会触发模型调用？ |

## 训练与实现

- **[视频表征](longscope/tower/train.py)**　双塔训练支持多维嵌套表征、跨卡负例与梯度缓存。[检索示例](longscope/gallery.py)使用冻结的基座模型，可直接建库。
- **[片段排序](longscope/train_reranker.py)**　选取同一视频中的相似动作和跨视频难负例，同时训练片段间的相对顺序和单片段匹配程度。
- **[候选融合](longscope/ranking.py)**　用模型对 Yes 和 No 的打分差修正召回排序。需要检索语音内容时，可以试用[转写文本混合检索](longscope/hybrid.py)。
- **[视频切片](longscope/video.py)**　根据显示时间戳选帧，按命中区间从原片裁出 MP4。[媒体测试](tests/test_media.py)覆盖实际切片请求和解码。

[依赖与测试](docs/USAGE.md#first-run-on-cpu) · [Apache-2.0](LICENSE) · 视频和模型权重需自行准备。
