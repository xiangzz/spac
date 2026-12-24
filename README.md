# SPAC: Session-Bound Path Authentication for Distributed Inference Service Chains

**简体中文** | [English](README.en.md)

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

> 中文标题：SPAC——面向分布式推理服务链的会话绑定路径认证

本仓库提供论文 **"SPAC: Session-Bound Path Authentication for Distributed Inference Service Chains"**（投稿至 *IEEE Transactions on Network and Service Management*）的参考实现、冻结验证套件、模型检查点（checkpoints）以及归档的评估实验产物。

## 概述

SPAC 将设备身份、已注册的分片声明（$\mu_i$）、逐跳 HMAC-SHA256 标签（$t_i$）、递归链状态（$z_i$）以及跨跳编码激活摘要（$u_i, v_i$）绑定为单个会话绑定的证明（session-bound proof），验证者无需重放推理过程即可对其进行审计。协议明确区分两种线路级（wire-level）激活传输契约：

- **浮点转发（Float forwarding）：** 接收方对收到的浮点张量进行编码并计算哈希。
- **传输编码值（Transmitted codes）：** 接收方在解码之前直接对线路上的精确整数编码计算哈希，从而消除中间环节在量化单元内部（within-cell）替换浮点值的自由度。

### 安全边界（Scope Boundaries）

SPAC 保证的是**路径参与认证（Path-Participation Authentication, PPA）**与**跨跳编码摘要一致性（cross-hop encoded-digest consistency）**。它本身*并不*提供以下保障：

- 对被攻陷跳的计算正确性验证（CCV；需配合零知识证明 / 可验证计算等互补机制）；
- 在无硬件信任根条件下的运行时代码/模型完整性（需依赖 TA-4 TEE / 度量启动）；
- 软件密钥的侧信道抗性与被攻陷模型输出内容的语义安全性；
- 验证者（verifier）自身被攻陷时的安全性。

## 仓库结构

```text
.
├── src/                               # SPAC 主协议库
│   ├── protocol/                      # 会话、编码、测量、链状态、传输
│   ├── models/                        # MLP、Split ResNet-18、ViT、Small-CNN、SNN-MLP 分片模型
│   ├── attacks/                       # 代理（Proxy）、拓扑、重放、乱序拼接、AIA 等攻击
│   ├── baselines/                     # 基线 A/B/E、消融实验、Ed25519 签名模式
│   └── config.py                      # 共享常量与默认配置
├── spac/                              # 冻结验证实现（b5_r2、b3_c5–c8）
│   ├── protocol/                      # 链、密码学、编码、独立裁决器（judge）
│   ├── models/                        # SplitResNet 加载器
│   ├── schemes/                       # 基线配置方案
│   ├── assets/model_card.json         # 检查点 SHA-256 与经验步长（stride）记录
│   └── tests/                         # 条款网格、混合栈、量化单元内、W1 门禁测试脚本
├── experiments/                       # 实验运行脚本（RQ1–RQ4 及 SNN 原型）
│   ├── common/                        # 固定量化单元 / 近边界量化辅助工具
│   └── supplementary/                 # 自包含的基线 B/C/E 与 CIFAR-10 ViT 扫描实验
├── assets/checkpoints/                # 训练好的 CIFAR-10 检查点（共 9.1 MB）
│   ├── resnet/cifar10_resnet.pt       # Split ResNet-18（top-1 准确率 84.17%）
│   └── vit/cifar10_vit.pt             # ViT（CIFAR-10）
├── tests/                             # 单元测试与回归测试
├── scripts/
│   ├── reproduce_all_figures.py       # 重新生成论文全部 4 张定量图
│   └── gen_exp12_figure.py            # 仅重新生成 ASR–delta 图
├── data/
│   └── README.md                      # CIFAR-10 数据集下载说明
├── results/                           # 按研究问题（RQ）整理的归档 CSV/JSON/MD 结果
│   ├── rq1_path_compliance/
│   ├── rq2_binding_collusion/
│   ├── rq3_encoding_contract/
│   ├── rq4_overhead_ops/
│   └── figures/
├── README.md                          # 中文说明（本文件）
├── README.en.md                       # 英文说明（English README）
├── REPRODUCIBILITY.md                 # 论文图表 → 对应产物与复现命令的映射
├── LICENSE                            # MIT + No Capture License（MITNC-1.1）
├── pyproject.toml
└── requirements.txt
```

## 快速开始

### 环境要求

- Python `>= 3.10`
- PyTorch `>= 2.0`（ResNet-18 / ViT 扫描实验建议使用 CUDA；单元测试与小规模实验可在 CPU 上运行）

```bash
pip install -r requirements.txt
```

### 1. 运行单元测试

```bash
pytest
```

### 2. 从归档结果重新生成所有定量图表

```bash
python scripts/reproduce_all_figures.py
```

脚本会将 `figure_exp12_asr_delta`、`figure_continuity`、`figure_encoding` 和 `figure_overhead`（PDF + PNG 格式）写入 `results/figures/` 目录。

### 3. 重新运行关键实验

```bash
# 基线 B / C-1 / C-2 / E / SPAC 对比（MLP，N=5，5 个种子 × 64 = 320；无需数据集）
python experiments/supplementary/run_baseline_c_eval.py

# 三跳 SNN-MLP 原型验证（无需数据集）
python experiments/m0_snn_method_c_smoke.py

# 对应注记 1（Remark 1）的有界量化压力测试（无需数据集）
python experiments/exp3_stress_v2.py

# 真实 CIFAR-10 ViT 4 种攻击 × 7 个 delta 的代理扫描（需要 data/cifar10/）
python experiments/supplementary/run_exp1_vit_full.py

# 冻结验证套件（需要 data/cifar10/ 和 assets/checkpoints/）
python spac/tests/b5_r2_factor.py
python spac/tests/b3_c7_mixedstack.py
python spac/tests/b3_c6_same_encoding.py
python spac/tests/b3_c5_w1gate.py
```

跨多种子实验的官方五种子集合为 `{42, 52, 62, 72, 82}`。对于零事件（zero-event）的实验格，报告单侧 95% Clopper–Pearson 置信上界 $1 - 0.05^{1/n}$。

## 可复现性说明与已知局限

- **CIFAR-10 数据集：** 为保持仓库轻量未包含在仓库内（约 178 MB）；请按 `data/README.md` 中的说明一次性下载。
- **输出目录说明：** `experiments/` 下的主实验脚本默认写入扁平的 `results/` 目录（例如 `results/exp4_overhead.csv`），而归档产物已按 `results/rq1_...` 至 `results/rq4_...` 分类存放，因此新运行的实验不会覆盖归档汇总结果。`spac/tests/` 下的脚本则写入 `refine-logs/` 目录。
- **跨主机计时：** 多主机脚本（`experiments/m5_remote_batch.py`）已将实验室特定的 IP 与路径替换为占位符（`<user@gpu-worker-host>`、`<REMOTE_REPO_DIR>`）。绝对毫秒级延迟取决于具体硬件；归档的跨主机结果验证了 `4070TiS -> 4090D -> DaVinci Mini（CPU 模式）` 软件栈的兼容性（原生昇腾 NPU / CANN 执行属于未来工作）。
- **检查点来源披露：** 详见 `spac/assets/model_card.json`——仓库附带的 ResNet-18 检查点是按 CIFAR-10 测试集最佳准确率（`84.17%`）挑选的，因此报告绝对准确率仅用于对比成对的传输契约（`84.17%` 对比 `84.16%`）。

## 许可证

本仓库采用 **MIT + No Capture License（`MITNC-1.1`）** 授权——完整条款见 [`LICENSE`](LICENSE) 及协议上游项目 <https://github.com/the-shop/mitnc>（SPDX 标识符：`LicenseRef-MITNC-1.1`）。

- **`NC` 指 No Capture（禁止攫取），而非 NonCommercial（非商业）：** 对于不属于协议第 2 条所定义“排除主体（Excluded Party）”的任何个人或组织，商业使用、分叉（fork）和转售均完全自由。
- **源码可用（Source-Available），而非 OSI 定义的开源协议：** `MITNC-1.1` 限制符合第 2(a) 条行为标准的“排除主体”（在公开第三方作品上训练通用/基础模型，同时对公众实施不对称研究限制或前沿模型 VIP 排他门槛的实体），并明确保留全部文本与数据挖掘（TDM）权利（包括欧盟指令 2019/790 第 4(3) 条下的权利）。因此 GitHub 等平台会将其显示为 `Other`。
- **第三方材料：** 外部依赖库、数据集（如 CIFAR-10）及其他第三方组件仍遵循其各自原始的许可证条款。

## 引用

论文正式发表后将在此更新引用格式（BibTeX）。
