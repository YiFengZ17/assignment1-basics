# 书面题证据快照

来源：`/home/yifeng/experiments/CS336/server-download/a1/suites/required_20261118`，服务器原路径 `/home/zyf/experiments/CS336/a1/suites/required_20261118`。

- `experiments.json`：配置、outcome、生成文本、全部验证点；训练曲线按计划步数/500等距抽样，保留首末值。各运行包含原始 config/outcome/metrics 的 SHA-256，可回查完整数据；不包含权重。
- `tokenizers/*preparation.json`：服务器原始 BPE/编码记录、输入与输出 SHA-256。
- `tokenizers/bpe_profile.txt`：TinyStories 原始 cProfile 输出。
- `tokenizers/measurements.json`：各验证集前十个完整非空文档的测量；不是随机抽样或总体估计。吞吐微基准未使用预分词片段缓存；正式数据编码使用缓存，两者分开说明。
- `figures/`：执行 notebook 后保存的图；相同图同时嵌入 notebook 输出。

训练种子为0；验证使用固定随机起点（eval_seed=12345），20批×32序列×256词元，共163840个验证词元，不是完整验证集评估。生成使用种子1。不要将失败运行最后一次有限验证值标作最终损失。

此次回填不启动训练，不提交排行榜，不生成正式提交PDF或ZIP。
