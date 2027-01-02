# LongScope

长视频多模态表征与时序定位引擎。

[English](README.md) · 简体中文 · [使用指南](docs/USAGE.md)

## 核心特性

- **视频表征学习**　以嵌套表征对比学习训练双塔，使用跨卡负样本与表征梯度缓存。
- **混合检索**　以倒数排名融合整合 Faiss HNSW 视觉召回与 BM25 文本召回。
- **时序定位**　以帧间变化与查询相关性为特征，通过时序卷积筛选多尺度候选窗口。
- **跨模态精排**　利用同视频时序难例和跨视频语义难例，联合优化成对排序与片段匹配。
- **视频片段服务**　按召回置信度调度合批精排，返回时间戳并流式传输目标片段。

## 代码目录结构

```text
LongScope/
├── longscope/
│   ├── tower/                       # Contrastive training
│   ├── gallery.py, hybrid.py        # Indexing and retrieval
│   ├── temporal.py, ranking.py      # Window selection and calibration
│   ├── reranker.py, train_reranker.py
│   └── service.py, clip_response.py # HTTP search and video clips
├── examples/search.py
└── docs/USAGE.md
```

## 安装与快速开始

```bash
python -m pip install -e .
python -m longscope calibrate examples/development.json --budget 0.5
```

安装模型依赖，按[使用指南](docs/USAGE.md)准备模型及训练、开发查询。将视频相对路径、时长（秒）与文件哈希写入 `data/catalog.json`。

```json
[{"id":"lake","path":"media/lake.mp4","duration":48.2,"sha256":"<sha256>"}]
```

```bash
python -m pip install -e ".[media,http,models,hybrid]"
python -m longscope build --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B
python -m longscope train-timing --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B --queries data/train.json --output timing.pt
python -m longscope score-dev --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B --reranker models/reranker \
  --timing timing.pt --queries data/dev.json --output scores.timing.local.json
python -m longscope calibrate scores.timing.local.json --budget 0.5 > policy.json
python -m longscope serve --catalog data/catalog.json --index gallery.npz \
  --embedding models/Qwen3-VL-Embedding-2B --reranker models/reranker \
  --timing timing.pt --policy policy.json
```

在另一个终端中检索并下载目标片段。

```bash
python examples/search.py "A boat leaves the dock." --mode cascade --output answer.mp4
```

[使用指南](docs/USAGE.md) · 双塔与精排训练、混合检索和服务校准。
