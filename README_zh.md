# SynRM-PINN

[English](README.md)

本仓库提供同步磁阻电机静止状态磁链辨识方法的官方 PyTorch 实现。读者可以用实验采集的静止滞环电压注入数据训练模型，也可以直接加载预训练权重，在恒转速磁链基准上比较不同模型。

**论文**  
[**High-Precision Standstill Flux Linkage Identification for Synchronous Reluctance Motors Based on Gradient Projection and Implicit Inductance Modeling**](https://doi.org/10.30941/CESTEMS.2026.00029)  
*CES Transactions on Electrical Machines and Systems*，2026 年，第 10 卷第 3 期，257–271 页。

**主要结果**　在仅用于评估的 40 × 40 恒转速磁链基准上，所提模型在三个随机种子下的平均绝对误差（MAE）为 **0.01248 ± 0.00254 Wb**（均值 ± 样本标准差）。[查看各模型的对比结果](results/experimental/baseline_comparison.csv)

## 安装

参考环境为 Python 3.11。代码支持 CPU，也支持在配备兼容 GPU 且安装 CUDA 版 PyTorch 的环境中运行。

```bash
git clone https://github.com/KrisCCeng/SynRM-PINN.git
cd SynRM-PINN
python -m venv .venv
```

在 Windows PowerShell 中激活虚拟环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

在 Linux 或 macOS 中：

```bash
source .venv/bin/activate
```

激活后安装依赖：

```bash
python -m pip install -r requirements.txt
```

## 评估预训练模型

```bash
python evaluate.py --config configs/evaluate_pretrained.yaml
```

此命令使用种子 21 的代表性模型，在同一磁链基准上对比 ANN、SCN、所提物理信息神经网络（PINN）、解析磁链–电流模型和三阶多项式模型。评估指标和图表保存在 `outputs/pretrained/D130-Q100-D110Q200-2C/evaluation_results/`。论文中的三个种子汇总结果见[结果索引](results/README.md)。

## 训练与评估

```bash
python train.py --config configs/pinn.yaml
python evaluate.py --config configs/pinn.yaml
```

如需快速检查训练和评估流程，可使用三轮训练配置：

```bash
python train.py --config configs/smoke.yaml
python evaluate.py --config configs/smoke.yaml --no-generate_plots --no-include_baselines
```

如需检查基准数据维度、CSV 字段和数值有效性、模型元数据，以及 PCGrad 的实现，可运行：

```bash
python scripts/validate_release.py
python -m unittest discover -s tests
```

## 方法与训练参数

隐式割线电感网络根据 d、q 轴电流预测磁链。网络结构保证电流为零时磁链为零，并满足磁链对两轴电流的奇偶对称性。训练数据按完整滞环周期取窗。训练目标包括磁链拟合均方误差、麦克斯韦互易性约束，以及 d 轴和 q 轴各自的离散电压方程残差。每次更新参数前，PCGrad 对权重非零的各项目标梯度进行两两比较，并对冲突梯度作投影。

下表列出[所提模型的训练配置](configs/pinn.yaml)。

| 参数 | 配置字段 | 值 |
|---|---|---|
| 各隐藏层宽度 | `hidden_dim` | `[6, 4]` |
| 批大小 | `batch_size` | `128` |
| 最大训练轮数 | `epochs` | `1000` |
| 初始学习率 | `lr` | `1e-2` |
| 早停学习率阈值 | `early_stop_lr` | `1e-5` |
| 磁链拟合损失权重 | `w_mse` | `1.0` |
| 互易性损失权重 | `w_sym` | `0.5` |
| 电压方程残差权重 | `w_pde` | `0.1` |
| 梯度投影模式 | `pcgrad_mode` | `pairwise` |

## 数据与模型

| 路径 | 内容与用途 |
|---|---|
| [data/processed/](data/processed/) | 处理后的实验训练数据（CSV），以及用于评估的恒转速磁链基准 `filtered_gt_cache.npz`。 |
| [data/simulation/](data/simulation/) | 仿真误差数据集及对应的基准文件 `simulation_gt_cache.npz`。 |
| [outputs/pretrained/](outputs/pretrained/) | 种子 21 的代表性模型权重，可用于基准评估和误差绘图。 |
| [results/](results/) | 论文报告的数值表格和部分 SVG 图。 |

[数据说明](docs/DATA.md)介绍了数据来源和各文件的覆盖范围。

## 复现论文实验

完整复现时，请按以下顺序运行脚本。各实验对应的结果文件和计算环境说明见[复现指南](docs/REPRODUCIBILITY.md)。

```bash
# 基准模型对比、参数初筛、消融实验及种子 21 的复核
python scripts/run_experimental_studies.py --phase all

# 分别检验两项物理约束权重的敏感性（三个种子）
python scripts/run_independent_weight_multiseed.py

# 两项权重的交互影响（3 × 3 网格，三个种子）
python scripts/run_local_weight_robustness.py

# 完整周期窗口、电压替换和多窗口对比（三个种子）
python scripts/run_dataset_multiseed.py

# 仿真误差传播，以及无附加误差仿真数据上的网络结构对比
python scripts/run_simulation_error_propagation.py

# 在 C2_medium 和实验数据上对比五种网络结构（五个配对种子）
python scripts/run_practical_network_size_multiseed.py

# 用预训练模型绘制基准误差分布图
python scripts/generate_representative_error_heatmaps.py
```

生成的 YAML 配置保存在 `outputs/generated_configs/`，训练模型和日志保存在 `outputs/runs/`，重新计算的汇总表保存在 `results/generated/`。

## 引用

使用本仓库的方法时，请引用以下论文。复用处理后的数据集时，请同时注明[代码与数据仓库](https://github.com/KrisCCeng/SynRM-PINN)。

```bibtex
@article{Ye2026SynRMPINN,
  author  = {Ye, Cheng and Jia, Yankai and Song, Yusheng and Guo, Changxing and Shen, Chuanwen},
  title   = {High-Precision Standstill Flux Linkage Identification for Synchronous Reluctance Motors Based on Gradient Projection and Implicit Inductance Modeling},
  journal = {CES Transactions on Electrical Machines and Systems},
  year    = {2026},
  volume  = {10},
  number  = {3},
  pages   = {257--271},
  doi     = {10.30941/CESTEMS.2026.00029}
}
```

## 许可协议

源代码采用 [MIT 许可证](LICENSE)。公开数据和数值结果表采用 [CC BY 4.0 许可证](DATA_LICENSE.md)。
