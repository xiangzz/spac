# SPAC: Session-Bound Path Authentication for Distributed Inference Service Chains

**简体中文** | [English](README.en.md) · [技术展示](https://xiangzz.github.io/spac/) · [复现指南](REPRODUCIBILITY.md) · [固定版本 tnsm-p1-20261225](https://github.com/xiangzz/spac/tree/tnsm-p1-20261225)

[审稿修订与复算](REPRODUCIBILITY.md#review-corrections)涵盖表 13 单行复测、注入接受率、表 12 局部诊断和式（3）固定网格参考值。

SPAC 让服务编排器根据一次请求的记录核对设备身份、注册分片声明、参与顺序和相邻激活摘要。验证者无需重跑推理。声明绑定只能核对登记信息。被控节点的计算正确性、运行时模型完整性、密钥侧信道和验证者失陷需要另行处理。

## 先看实验用了哪套协议

[主实现](src/protocol/)绑定递归状态。独立的[验证实现](spac/protocol/)可选择递归状态 S（`--scheme s`）或前一跳标签 F2（`--scheme f2`）。C5、C7、C8 的正常输入复跑覆盖两者。C6 的历史观测来自 F2。

| 契约 | 转发对象 | 接收端在计算前认证的内容 |
| --- | --- | --- |
| W0 | FP32 字节 | 收到的原始浮点字节 |
| W1 | INT8 码 | 收到的整数码字节，随后才解码 |
| W2 | FP32 字节 | 浮点值的有损编码，编码前保持原精度 |

- **图 4** 的主代理网格和 MLP 拓扑记录保留早期离线比较器的判定，依赖参考执行。ViT 补充扫描与五跳拓扑抽检使用当前的证明验证。
- **C6** 的 F2 浮点实验在首边界观测到 69/96 张通过验证但误分类。输入均为原本预测正确的图像。单独的 W1 干净检查逐边启用整数码，其他边界用 W0，各边界 96/96 张通过且正确。两者测量不同事件。
- **C5** 的全链 W1 复跑中，S 和 F2 各通过 10,000 次，逐条预测相同。相对 Plain，84 张预测发生变化，准确率由 84.17% 变为 84.16%。定制 CIFAR ResNet 有 6 个 BasicBlock。选模和步长检查使用过测试图像，因此这是一组描述性配对结果。[模型卡](spac/assets/model_card.json) · [逐张预测](results/rq3_encoding_contract/replication_20261225/w1_paired.csv)
- **独立验证集选模的 ViT** 用 45,000 张拟合、5,000 张选模，固定检查点和步长后再评估 10,000 张测试图像。W1 将中间载荷减少 75%，三跳和五跳分别改变 100 和 150 张预测，准确率由 79.66% 变为 79.63% 和 79.58%。[选模、权重和 80,000 条记录](results/rq3_encoding_contract/vit_validation_20261225/)
- **C7** 对照两个独立前向的编码，原始与复跑计数不同。实际混合栈转发时，S 和 F2 的 W1、W2 各接受 300/300。**C8** 另测接收端精度转换，不把码值变化算作真实转发拒绝。
- **时间与传输**　[主表](results/rq4_overhead_ops/generation_20261225/)在单机无 TCP 条件下测得证明生成增量 0.23–1.26 ms，最终验证另计 0.076–0.179 ms。三主机实验转发 FP32，INT8、FP16 指摘要编码。[独立配对计时](results/rq4_overhead_ops/paired_contracts_20261225/)另外给出含验收的本机用时和张量字节数。

## 快速检查

在仓库根目录使用 Python 3.10 或以上版本。测试和从历史记录重绘图 4–8 无需下载 CIFAR-10。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce_all_figures.py --sync-site
```

[绘图脚本](scripts/reproduce_all_figures.py)读取 `results/rq1_*` 至 `results/rq4_*`。五张图输出到 `results/figures/`，`--sync-site` 同步 GitHub Pages 的四张 SVG 和一张 PNG。论文图 8 沿用历史文件名 `figure9_m5_real_chain`。

## 复跑正常输入

先按[数据说明](data/README.md)准备训练集和测试集。以下命令使用 S。按相同顺序把 `s` 替换为 `f2` 即可运行对照。

```bash
python spac/tests/b3_c5_numeric.py --device cpu --scheme s
python spac/tests/b3_c5_w1gate.py --full --scheme s
python spac/tests/b3_c7_mixedstack.py --device cuda:0 --scheme s
python spac/tests/b3_c8_nearfrr.py --device cuda:0 --scheme s
```

前两步可用 CPU，后两步需要支持 CUDA 的 PyTorch。第二步使用第一步产生的完整校准记录，省略 `--full` 仅测 1,000 张。输出按方案保存在 `refine-logs/`。当前五种子计时可用 `python scripts/measure_generation.py --out refine-logs/generation` 复跑，无需数据集。也可独立运行 `python scripts/benchmark_contracts.py --out refine-logs/paired-cpu`，使用归档校准值。参见[逐图来源、统计口径与运行环境](REPRODUCIBILITY.md)。

## 仓库导航

| 目录 | 内容 |
| --- | --- |
| [src](src/) | 主协议、模型、传输与基线 |
| [spac](spac/) | 第二套实现、训练模型加载、数值检查与模型卡 |
| [assets/checkpoints](assets/checkpoints/) | CIFAR-10 检查点。主代理和延迟网格使用种子初始化模型，ViT 补充扫描也没有载入训练权重 |
| [experiments](experiments/) | 历史实验及补充脚本。部分脚本会写入归档目录，重跑前请使用独立工作副本 |
| [results](results/) | 按研究问题整理的归档、复跑记录和图表 |
| [site-assets](site-assets/) | 技术展示页资源。浏览器演示使用简化三跳模型 |

## 许可证

本仓库采用 **MIT + No Capture License（`MITNC-1.1`）** 授权——完整条款见 [`LICENSE`](LICENSE) 及协议上游项目 <https://github.com/the-shop/mitnc>（SPDX 标识符：`LicenseRef-MITNC-1.1`）。
