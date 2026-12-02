<div align="center">

# AlphaDiffract-OpenEns10

**基于公开晶体数据库的粉末 X 射线衍射（PXRD）对称性与晶胞参数预测模型（10 模型深度集成）**

[![Project Report](https://img.shields.io/badge/技术报告-数据与评测结果-0d9488?style=flat-square)](https://shanelogic.github.io/AlphaDiffract-OpenEns10/project_overview.html)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0f4c81?style=flat-square&logo=github)](https://github.com/ShaneLogic/AlphaDiffract-OpenEns10/releases/tag/v1.0.0)
[![Dataset](https://img.shields.io/badge/Dataset-187%2C054%20CIFs-2563eb?style=flat-square)](./data/DATA_README.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA%20%7C%20MPS-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](./requirements.txt)

<p>
  <a href="https://shanelogic.github.io/AlphaDiffract-OpenEns10/project_overview.html">技术报告</a> ·
  <a href="#基准评测结果">基准评测</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#输入规范与适用范围">输入规范</a> ·
  <a href="#仓库结构与数据下载">数据与结构</a> ·
  <a href="#训练微调与评测复现">训练与复现</a>
</p>

</div>

> [!NOTE]
> 完整的数据集分布统计、训练收敛过程与跨基准对比图表见 [**技术报告（Project Overview）**](https://shanelogic.github.io/AlphaDiffract-OpenEns10/project_overview.html)。

---

## 概览

本仓库提供一套基于公开无机晶体数据库 **Materials Project（147,538 个理论计算结构）** 与 **COD（39,516 个经无机质控筛选的实验结构，含 7,391 条 AMCSD 天然矿物）** 训练的 **10 模型同构深度集成（10-Model Deep Ensemble）** 模型。全量训练集经物理衍射模拟生成 18,705,400 条一维 PXRD 谱图，独立训练 10 个 1D ConvNeXt 网络以实现端到端晶体对称性与晶胞参数预测。

- **输入**：常见 X 射线源（Cu / Mo / Co / Fe / Cr / Ag $`K\alpha`$ 或 20 keV 同步辐射）测得并扣除背底的一维 PXRD 谱图。
- **推理**：依据布拉格定律将输入谱图重采样至 20 keV $`[5^\circ, 20^\circ]`$（8,192 个采样点），由 10 个独立成员模型并行推理并聚合预测分布。
- **输出**：① **7 大晶系**概率分布与置信度；② **230 种空间群** Top-K 候选排序；③ **对称性约束精修后的 Niggli 约化晶胞** $`[a, b, c, \alpha, \beta, \gamma]`$ 及 10 模型集成标准差。

---

## 基准评测结果

在 **RRUFF 天然矿物实验基准集（1,309 条实验谱图）** 上，在统一预处理与评估协议下与 Hugging Face 公开单模型权重（`linked-liszt/OpenAlphaDiffract`，仅基于 MP 训练）对比结果如下：

| 模型 | 训练数据源 | RRUFF 全量<br>(N = 1,309)<br>CS / SG | 纯实测单相<br>(N = 1,110)<br>CS / SG | 严格未见 Unique<br>(N = 231)<br>CS / SG | 空间群 Top-5<br>(全量 / 单相) | 精修晶胞 MAE<br>(长度 / 角度) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HF 公开单模型** | 仅 MP | 53.78% / 34.99% | 55.23% / 35.77% | 36.80% / 16.02% | 63.79% / 64.14% | 2.50 Å / 3.66° |
| **本项目 10 模型集成** | **MP + COD** | **72.65% / 60.12%** | **74.14% / 60.63%** | **45.45% / 23.38%** | **77.46% / 78.02%** | **2.22 Å / 2.87°** |
| **相对变化（Δ）** | — | **+18.87% / +25.13%** | **+18.92% / +24.86%** | **+8.66% / +7.36%** | **+13.67% / +13.87%** | **-0.28 Å / -0.79°** |

- **统计显著性（配对 McNemar 检验）**：在 RRUFF 全量集上空间群预测提升达到 $`p = 1.1 \times 10^{-63}`$（354 条仅本模型正确，25 条仅 HF 模型正确）；按同空间群与晶胞容差（边长 ±3%、夹角 ±2°，不限化学式）剥离训练集重叠样本后的严格未见子集（N = 231）上，晶系与空间群分别达到 $`p = 0.0158`$ 与 $`p = 0.0015`$。
- **含噪模拟验证集**：MP 验证集（N = 50,000）准确率为 **77.49% CS / 60.12% SG**（文献闭源 MP + ICSD 10 模型集成报告值为 79.00% / 59.54%）；COD 实验相验证集（N = 50,000）准确率为 **86.56% CS / 73.70% SG**（较 HF 单模型分别提升 +9.89% CS 与 +16.63% SG）。
- 完整多子集评测数据与可视化分析见 [技术报告](https://shanelogic.github.io/AlphaDiffract-OpenEns10/project_overview.html) 与 [evaluation/ensemble_eval_report_rruff.md](./evaluation/ensemble_eval_report_rruff.md)。

---

## 快速开始

推理模块仅依赖 **PyTorch** 与 **NumPy**，支持 **CPU / NVIDIA CUDA / Apple Silicon (MPS)**。

### 1. 安装依赖与下载预训练权重

```bash
git clone https://github.com/ShaneLogic/AlphaDiffract-OpenEns10.git
cd AlphaDiffract-OpenEns10
pip install -r requirements.txt

# 下载 10 个成员模型权重（压缩包约 309 MB，解压后约 352 MB，自动校验 SHA-256）
bash scripts/download_assets.sh --models

# 如需同时下载全量 CIF、模拟谱图样例与 RRUFF 实验基准（总下载包约 684 MB）：
# bash scripts/download_assets.sh --all
```

### 2. 命令行推理（CLI）

支持 `.xy`、`.txt`、`.csv`、`.dat`、`.npy` 单文件或目录批量输入：

```bash
# 1) 单条 Cu Kα 实验谱图推理（自动解析文件头波长，或通过 --wavelength 手动指定）
python -m alphadiffract.cli examples/sample_spectra/Quartz_R040031.txt --wavelength CuKa

# 2) 目录批量推理并导出 JSON / CSV 结果
python -m alphadiffract.cli examples/sample_spectra/ --output predictions.json
python -m alphadiffract.cli examples/sample_spectra/ --output predictions.csv

# 3) 指定其他 X 射线波长（Å）与推理设备
python -m alphadiffract.cli your_MoKa.xy --wavelength 0.71073 --top-k 5 --device cuda
```

> [!NOTE]
> 默认加载全部 10 个成员模型以获得集成精度与不确定度估计；如需缩短推理耗时，可通过 `--n-models 5` 或 `--n-models 1` 调整成员数。运行 `python examples/quickstart_inference.py` 可测试内置的 5 条矿物实验谱示例。

### 3. Python API 调用

#### 方式 A：直接读取实验谱图文件（自动波长换算）

```python
from alphadiffract import AlphaDiffractEnsemble

# 加载 models/ 下全部 10 个模型（自动选择 cuda / mps / cpu）
ens = AlphaDiffractEnsemble.from_dir("models", device="auto")

# 对 Cu Kα 加权平均波长 (1.541838 Å) 的两列 (2θ, Intensity) 文件推理
res = ens.predict_file(
    "examples/sample_spectra/Calcite_R040070.txt",
    wavelength_a=1.541838,
    top_k=5,
)

print("晶系     :", res["crystal_system"], f"({res['crystal_system_confidence']:.1%})")
print("空间群   :", f"#{res['space_group_number']} {res['space_group_symbol']}",
      f"({res['space_group_confidence']:.1%})")
print("Top-3    :", res["space_group_topk"][:3])
print("精修晶胞 :", res["lattice_refined_niggli"])
print("集成标准差:", res["lattice_ensemble_std"])
```

#### 方式 B：批量推理 NumPy 数组（高通量筛选）

```python
import numpy as np
from alphadiffract import AlphaDiffractEnsemble, convert_to_model_grid

ens = AlphaDiffractEnsemble.from_dir("models", device="cuda")

# 将多条实验谱 (two_theta_deg, intensity) 统一重采样至 20 keV 8,192 点网格
patterns = np.stack([
    convert_to_model_grid(tt, inten, wavelength_a=1.5406)
    for tt, inten in your_spectra_list
], axis=0)  # shape: (N, 8192)

out = ens.predict_batch(patterns, batch_size=128, top_k=5, already_normalized=True)
# out["cs_idx"]          -> (N,)   晶系编号 0..6
# out["sg_number"]       -> (N,)   空间群编号 1..230
# out["sg_topk_numbers"] -> (N, 5) Top-5 空间群编号
# out["lp_refined"]      -> (N, 6) 对称性约束精修 Niggli 晶胞 [a, b, c, α, β, γ]
# out["lp_std"]          -> (N, 6) 10 模型集成预测标准差（不确定度估计）
```

---

## 输入规范与适用范围

### 1. 背底扣除

模型在无背底的物理模拟谱与背底扣除后的实验谱上训练和验证。若原始 XRD 存在明显的非晶散射宽峰或仪器背底斜坡，**应先完成基线/背底扣除**后再输入模型。

### 2. X 射线波长与等效扫描范围

模型统一在 20 keV（$`\lambda = 0.61992\ \text{Å}`$）、$`2\theta \in [5^\circ, 20^\circ]`$ 的 8,192 点网格上进行推理。`preprocess.py` 依据布拉格定律将不同 X 射线源的 $`2\theta`$ 坐标换算至 20 keV 网格：

$$
2\theta_{\text{20 keV}} = 2 \arcsin\left(\frac{0.61992}{\lambda_{\text{exp}}}\sin\theta_{\text{exp}}\right)
$$

常见 X 射线源对应的 CLI 参数别名、波长及建议覆盖扫描范围：

| 射线源 | `--wavelength` 别名 | 波长 $`\lambda`$ (Å) | 等效 20 keV 扫描范围 ($`2\theta`$) |
| :--- | :---: | :---: | :---: |
| 20 keV 同步辐射 | `20keV` | 0.61992 | $`[5.0^\circ, 20.0^\circ]`$ |
| Ag $`K\alpha`$ | `AgKa` | 0.55941 | $`[4.5^\circ, 18.0^\circ]`$ |
| Mo $`K\alpha`$ | `MoKa` | 0.71073 | $`[5.7^\circ, 23.0^\circ]`$ |
| Cu $`K\alpha_1`$ / 加权平均 | `CuKa` / `CuKa_avg` | 1.54060 / 1.54184 | $`[12.4^\circ, 51.1^\circ]`$ |
| Co $`K\alpha`$ | `CoKa` | 1.78897 | $`[14.5^\circ, 60.1^\circ]`$ |
| Fe $`K\alpha`$ | `FeKa` | 1.93604 | $`[15.7^\circ, 65.7^\circ]`$ |

### 3. Niggli 约化晶胞约定

模型输出的 6 个晶胞参数 $`[a, b, c, \alpha, \beta, \gamma]`$ 采用 **规范 Niggli 约化原胞（Primitive Niggli Cell）** 表示。对于非简单格子（面心 $`F`$、体心 $`I`$、底心 $`C`$），约化原胞与惯用单胞（Conventional Cell）之间存在标准基矢变换关系。

### 4. 适用范围与限制

- **适用场景**：单相无机多晶粉末 PXRD 的晶系/空间群初筛及 Top-5 候选排序（RRUFF 全量与单相集 Top-5 空间群准确率分别为 **77.46%** 与 **78.02%**）。
- **物理限制**：当前模型未显式建模多相混合物与强择优取向（织构）；预测晶胞参数适用于指标化初筛与候选排序，高精度晶胞常数测定建议结合 Top-K 候选空间群执行 Pawley / Le Bail / Rietveld 精修。

---

## 仓库结构与数据下载

### 预训练权重与数据集归档（Release `v1.0.0`）

模型权重与数据归档发布于 [GitHub Release v1.0.0](https://github.com/ShaneLogic/AlphaDiffract-OpenEns10/releases/tag/v1.0.0)，可通过 `scripts/download_assets.sh` 按需下载并自动校验 `SHA256SUMS.txt`：

| 下载参数 | 压缩体积 | 归档文件与解压内容 |
| :--- | :---: | :--- |
| `--models` | 309 MB | `alphadiffract-openens10-models.tar.gz` — `models/member_00..09.pt`（10 模型权重） |
| `--structures` | 141 MB | `mp_cifs_clean.tar.gz` + `cod_cifs_clean.tar.gz` — `data/structures/`（187,056 个 CIF） |
| `--simulated` | 137 MB | `pxrd_simulated_sample_20k.tar.gz` — `data/pxrd_simulated/`（20,000 条模拟谱样例） |
| `--rruff` | 97 MB | `rruff_experimental_benchmark.tar.gz` — `data/pxrd_experimental_rruff/`（1,309 条实验基准） |
| `--all` | 684 MB | 下载并校验上述全部 5 个归档，还原全部权重与数据集文件 |

### 目录结构

```text
AlphaDiffract-OpenEns10/
├── README.md                          # 使用说明文档
├── project_overview.html              # 数据集分布、训练收敛与基准对比报告
├── requirements.txt                   # 运行依赖清单
├── scripts/
│   └── download_assets.sh             # 从 Release v1.0.0 按需下载权重与数据（含 SHA-256 校验）
├── models/                            # 模型配置、最大子群图与预训练权重目录（.pt 见 Release）
│   ├── ensemble_config.json           # 网络架构、输入网格规范与成员清单
│   └── maxsub.json                    # 230 空间群最大子群图距离矩阵（GEMD）
├── alphadiffract/                     # 纯 PyTorch 推理模块
│   ├── model.py                       # 1D ConvNeXt 三头网络（晶系 / 空间群 / 晶胞）
│   ├── preprocess.py                  # 实验谱图读取、布拉格波长换算与归一化
│   ├── ensemble.py                    # AlphaDiffractEnsemble 推理接口（含对称精修与不确定度）
│   └── cli.py                         # 命令行批量推理入口
├── examples/
│   ├── quickstart_inference.py        # 最小可运行 Python 推理示例
│   └── sample_spectra/                # 5 条矿物实验 PXRD 示例（石英/方解石/刚玉/赤铁矿/黄铁矿）
├── data/                              # 数据集文件与配置（详见 data/DATA_README.md）
│   ├── structures/                    # 187,056 个标准 CIF 归档目录（见 Release）
│   ├── pxrd_simulated/                # 20,000 条模拟样例（见 Release）+ 188 分片元数据索引
│   ├── pxrd_experimental_rruff/       # RRUFF 实验基准（见 Release）与训练集重叠去重掩码
│   └── manifests_and_configs/         # 90/10 结构级划分清单、GSAS-II 仪器参数与模拟记录
├── training_pipeline/                 # 数据筛选、GSAS-II 模拟、训练与基准评测源码
└── evaluation/                        # 10 模型训练历史曲线与基准评测 JSON / Markdown 记录
```

---

## 训练微调与评测复现

数据集结构说明及全量 285.4 GB（188 分片）模拟谱图离线重建步骤见 [data/DATA_README.md](./data/DATA_README.md)。

### 1. 使用 20,000 条模拟样例运行本地训练验证

```bash
bash scripts/download_assets.sh --simulated --rruff

python training_pipeline/train_fast.py \
  --shard-dir data/pxrd_simulated \
  --manifest data/pxrd_simulated/sample_split_manifest.json \
  --maxsub models/maxsub.json \
  --rruff-npz data/pxrd_experimental_rruff/rruff_eval.npz \
  --out-dir ./runs/local_demo \
  --member-id 0 --seed 100 --epochs 2 --batch-size 64
```

### 2. 基于预训练权重在特定材料体系上微调

在上述命令中增加 `--init-weights models/member_00.pt --lr 5e-5`，可从预训练权重初始化并在第 0 轮启动定向微调（建议对 10 个成员分别独立微调以保持集成多样性）。若需从包含优化器状态的完整训练检查点 `last.pt` 中断续训，请使用 `--resume`。

### 3. 复现 RRUFF（Full 与 Unique 子集）基准评测

```bash
bash scripts/download_assets.sh --models --rruff

python training_pipeline/eval_rruff_benchmark.py \
  --ckpts models/member_*.pt \
  --maxsub models/maxsub.json \
  --rruff-npz data/pxrd_experimental_rruff/rruff_eval.npz \
  --rruff-masks data/pxrd_experimental_rruff/rruff_overlap_masks.npz \
  --output-json ./my_eval.json \
  --output-md ./my_eval.md
```

---

## 参考文献与数据源

- **方法与基线参考**：Prince et al., *AlphaDiffract*, *npj Computational Materials* (2026); 开源参考实现 [AdvancedPhotonSource/OpenAlphaDiffract](https://github.com/AdvancedPhotonSource/OpenAlphaDiffract)。
- **公开晶体数据库**：[Materials Project](https://materialsproject.org/)（CC BY 4.0）、[Crystallography Open Database (COD)](https://www.crystallography.net/cod/)（CC0，含 AMCSD 矿物子集）及 [RRUFF Project](https://rruff.info/)。
