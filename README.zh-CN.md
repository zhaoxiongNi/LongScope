<h1 align="center">LongScope</h1>
<p align="center"><strong>长视频多模态表征与时序定位引擎</strong></p>
<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#natural-video-gallery">视频建库</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#serve-and-retrieve-a-clip">检索接口</a> &nbsp;·&nbsp; <a href="docs/USAGE.md#train-the-7b-reranker">模型训练</a> &nbsp;·&nbsp; <a href="CONTRIBUTING.md">参与开发</a>
</p>

LongScope 接收一句自然语言描述，从视频库中找出对应的动作，返回源视频、起止时间和 MP4 片段。

## 检索视频片段

按[数据格式](docs/USAGE.md#natural-video-gallery)准备视频目录和开发集查询，在 Bash 中运行。

```bash
python -m pip install -e ".[media,http,models]"
gallery=(--catalog data/catalog.json --index gallery.npz --embedding models/Qwen3-VL-Embedding-2B)
python -m longscope build "${gallery[@]}"
python -m longscope score-dev "${gallery[@]}" --reranker models/reranker --queries data/dev.json --output scores.json
python -m longscope calibrate scores.json --budget 0.5 > policy.json
python -m longscope serve "${gallery[@]}" --reranker models/reranker --policy policy.json
```

在另一个终端搜索并导出片段。

```bash
python examples/search.py "The cyclist stops to talk to someone." --mode cascade --output clip.mp4
```

## 时序选窗

根据[标注格式](docs/USAGE.md#temporal-candidate-selection)准备事件起止时间，在建库后训练时序卷积网络。

```bash
python -m longscope train-timing "${gallery[@]}" --queries data/train.json --output timing.pt
```

给 `score-dev` 和 `serve` 加上 `--timing timing.pt`，使用新文件名保存分数，重新校准并载入检索策略。

[双塔训练](longscope/tower/train.py) · [时序网络](longscope/temporal.py) · [跨模态精排](longscope/train_reranker.py) · [混合检索](longscope/hybrid.py) · [视频切片](longscope/video.py) · [Apache-2.0](LICENSE)
