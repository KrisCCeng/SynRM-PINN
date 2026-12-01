# SynRM-PINN

[English README](README.md)

本仓库是以下论文的 PyTorch 实现与复现资料包：

> **High-Precision Standstill Flux Linkage Identification for Synchronous
> Reluctance Motors Based on Gradient Projection and Implicit Inductance
> Modeling**

仓库包含隐式割线电感网络、多物理损失、成对 PCGrad、处理后的静止滞回电压
注入数据、仿真误差数据、外部磁链基准缓存、代表性模型以及主要实验脚本。

该论文已被 **CES Transactions on Electrical Machines and Systems** 录用。

**DOI：**[10.30941/CESTEMS.2026.00029](https://doi.org/10.30941/CESTEMS.2026.00029)

## 方法与统一设置

所提方法包含以下部分：

- 通过网络结构保证零磁链条件和电流奇偶对称性的隐式割线电感模型；
- MSE、Maxwell 互易损失和 d/q 轴离散电压方程残差；
- 对所有非零加权目标执行成对投影的 PCGrad；
- 按完整滞回周期选取数据，并使用学习率阈值早停。

论文统一训练设置如下：

| 项目 | 数值 |
|---|---:|
| 隐藏层 | `[6, 4]` |
| batch size | `128` |
| 最大 epoch | `1000` |
| 初始学习率 | `1e-2` |
| 早停学习率 | `1e-5` |
| MSE 权重 | `1.0` |
| 互易损失权重 | `0.5` |
| PDE 损失权重 | `0.1` |
| PCGrad 模式 | `pairwise` |

## 公开范围

仓库公开：

- 论文训练实际使用的处理后实验 CSV；
- 仅用于评价的恒转速外部基准 `filtered_gt_cache.npz`；
- 处理后的仿真误差数据及 `simulation_gt_cache.npz`；
- 正文及代表性图片所需的 seed-21 checkpoint；
- 最终数值表格、部分 SVG 图片和主要实验复现脚本。

仓库不公开：

- 硬件原始采集记录；
- 单独采集的转矩和转子角诊断记录；
- DSP 控制代码、工程文件和编译产物；
- Simulink 模型及其生成文件；
- 论文修订稿、审稿意见回复和内部实验报告；
- 全部重复训练 checkpoint 和逐 epoch 日志。

详细边界见 [docs/DATA.md](docs/DATA.md)。

## 安装

参考环境为 Python 3.11，同时支持 CPU 和 CUDA。

```bash
git clone https://github.com/KrisCCeng/SynRM-PINN.git
cd SynRM-PINN
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 完整性检查

```bash
python scripts/validate_release.py
python -m unittest discover -s tests
```

检查内容包括基准缓存尺寸、处理后 CSV 的字段和有限值、代表性 checkpoint 元数据，
以及是否误放入不公开的硬件代码或 Simulink 文件。

## 快速运行

### 评价已公开模型

```bash
python evaluate.py --config configs/evaluate_pretrained.yaml
```

该命令在统一的 `40 x 40` 外部基准上评价 ANN、SCN、所提 PINN、解析磁链-电流
模型和直接三阶多项式模型，输出位于：

```text
outputs/pretrained/D130-Q100-D110Q200-2C/evaluation_results/
```

### 重新训练所提模型

```bash
python train.py --config configs/pinn.yaml
python evaluate.py --config configs/pinn.yaml
```

### 三 epoch 冒烟测试

```bash
python train.py --config configs/smoke.yaml
python evaluate.py --config configs/smoke.yaml --no-generate_plots --no-include_baselines
```

冒烟测试仅用于验证程序可以运行，不是论文结果。

## 复现主要实验

批处理脚本生成的 YAML 位于 `outputs/generated_configs/`，训练模型和日志位于
`outputs/runs/`，重新计算的汇总结果位于 `results/generated/`。这些运行时目录不会
提交到 Git。

```bash
# 主要实验、初始扫描、消融和 seed-21 检查
python scripts/run_experimental_studies.py --phase all

# 三随机种子独立权重敏感性
python scripts/run_independent_weight_multiseed.py

# 三随机种子 3 x 3 权重交互实验
python scripts/run_local_weight_robustness.py

# 三随机种子周期、注入电压和多窗口数据集比较
python scripts/run_dataset_multiseed.py

# 仿真误差传播
python scripts/run_simulation_error_propagation.py

# C2_medium 与实验数据下五种网络、五个配对随机种子比较
python scripts/run_practical_network_size_multiseed.py

# 使用代表性 checkpoint 生成误差热力图
python scripts/generate_representative_error_heatmaps.py
```

完整实验矩阵包含较多训练任务。读者查看论文结果时无需全部重跑，最终表格和代表性
SVG 已放在 `results/` 中。实验与文件的对应关系见
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)。

## 主要结果

在不参与训练的恒转速外部基准上，`[6,4]` 所提 PINN 的三随机种子平均 MAE 为
`0.01248 +/- 0.00254 Wb`。详细结果文件见
[results/README.md](results/README.md)。

## 引用和许可

论文尚未正式发表，临时 BibTeX 模板见英文 README。正式发表后需要补充期刊、卷期、
页码和 DOI。

- 源代码采用 [MIT License](LICENSE)。
- 公开处理数据和结果表采用 [CC BY 4.0](DATA_LICENSE.md)。

使用数据时请同时引用论文和本仓库。
