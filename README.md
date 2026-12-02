<div align="center">

# AlphaDiffract-OpenEns10

**基于公开晶体数据的 10 模型深度集成粉末 X 射线衍射（PXRD）结构解析包**

[![Interactive Report](https://img.shields.io/badge/交互式评估报告-在线查看-0d9488?style=flat-square&logo=plotly&logoColor=white)](https://shanelogic.github.io/AlphaDiffract-OpenEns10/project_overview.html)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-0f4c81?style=flat-square&logo=github)](https://github.com/ShaneLogic/AlphaDiffract-OpenEns10/releases/tag/v1.0.0)
[![Dataset](https://img.shields.io/badge/Open%20Dataset-187%2C054%20CIFs-2563eb?style=flat-square)](./data/DATA_README.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA%20%7C%20MPS-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](./requirements.txt)

<p>
  <a href="https://shanelogic.github.io/AlphaDiffract-OpenEns10/project_overview.html">在线评估报告</a> ·
  <a href="#核心性能基准">核心性能</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#输入数据规范与适用边界">输入规范</a> ·
  <a href="#仓库结构与数据资产">仓库与资产</a> ·
  <a href="#微调与基准评测">微调与评测</a>
</p>

</div>

> [!TIP]
> **在线交互式评估报告**：直接点击打开 [**project_overview.html（浏览器在线渲染版）**](https://shanelogic.github.io/AlphaDiffract-OpenEns10/project_overview.html)，交互查看数据集分布、10 模型训练误差收敛曲线、集成验证增益以及与 Hugging Face 开源单模型、文献闭源集成模型的对比图表。（克隆仓库后亦可直接双击本地 `project_overview.html` 离线浏览。）

---

## 概览

本项目基于公开晶体数据库 **Materials Project（147,538 个理论无机结构）** 与清洗后的 **COD（39,516 个公开实验无机结构，含 7,391 条 AMCSD 矿物）**，通过物理衍射模拟生成 1,870.5 万条 PXRD 谱图，独立训练 10 个同构 1D ConvNeXt 构成深度集成模型（Deep Ensemble）。

| 阶段 | 说明 |
| :--- | :--- |
| **输入** | 任意常见靶材（Cu / Mo / Co / Fe / Cr / Ag $`K\alpha`$ 或 20 keV 同步辐射）的一维背景扣除 PXRD 谱图 |
| **推理** | 自动按布拉格定律重采样至 20 keV $`[5^\circ, 20^\circ]`$（8,192 点），10 个独立模型并行预测并取概率/参数均值 |
| **输出** | ① **7 大晶系**概率与置信度；② **230 种空间群** Top-K 候选清单；③ **对称性精修 Niggli 晶胞** $`[a, b, c, \alpha, \beta, \gamma]`$ 及 10 模型集成标准差 |

---

## 核心性能基准

在完全相同的 **RRUFF 天然矿物实验基准集（1,309 条实测谱图）** 上，与 Hugging Face 公开单模型权重（`linked-liszt/OpenAlphaDiffract`，仅 MP 训练）进行同场对比：

| 模型版本 | 训练数据源 | RRUFF 全量<br>(N = 1,309)<br>CS / SG | 纯实测单相<br>(N = 1,110)<br>CS / SG | 严格未见 Unique<br>(N = 231)<br>CS / SG | 空间群 Top-5<br>(全量 / 单相) | 精修晶胞 MAE<br>(长度 / 角度) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HF 开源单模型** | 仅 MP | 53.78% / 34.99% | 55.23% / 35.77% | 36.80% / 16.02% | 63.79% / 64.14% | 2.50 Å / 3.66° |
| **本项目 10 模型集成** | **MP + COD** | **72.65% / 60.12%** | **74.14% / 60.63%** | **45.45% / 23.38%** | **77.46% / 78.02%** | **2.22 Å / 2.87°** |
| **同场净提升（Δ）** | — | **+18.87% / +25.13%** | **+18.92% / +24.86%** | **+8.66% / +7.36%** | **+13.67% / +13.87%** | **-0.28 Å / -0.79°** |

- **统计显著性（配对 McNemar 检验）**：RRUFF 全量空间群提升 $`p = 1.1 \times 10^{-63}`$（354 条仅本项目正确 vs 25 条仅 HF 正确）；严格未见去重子集（±3% 边长 / ±2° 夹角，不限化学式）晶系与空间群分别达 $`p = 0.0158`$ 与 $`p = 0.0015`$。
- **带噪模拟验证集**：MP 验证集 **77.49% CS / 60.12% SG**（文献闭源 10 集成报告值为 79.00% / 59.54%）；COD 实验相验证集 **86.56% CS / 73.70% SG**（同场高于 HF 开源单模型 +9.89% CS / +16.63% SG）。
- 完整多口径评测表与图表见 [**在线交互式评估报告**](https://shanelogic.github.io/AlphaDiffract-OpenEns10/project_overview.html) 与 [evaluation/ensemble_eval_report_rruff.md](./evaluation/ensemble_eval_report_rruff.md)。

---

## 快速开始

推理模块仅依赖 **PyTorch** 与 **NumPy**（无需 PyTorch Lightning 或 pymatgen），原生支持 **CPU / NVIDIA CUDA / Apple Silicon MPS**。

### 1. 克隆仓库并下载模型权重

```bash
git clone https://github.com/ShaneLogic/AlphaDiffract-OpenEns10.git
cd AlphaDiffract-OpenEns10
pip install -r requirements.txt

# 从 GitHub Release (v1.0.0) 下载 10 模型权重（压缩包 ~309 MB，解压后 ~352 MB，自动校验 SHA-256）
bash scripts/download_assets.sh --models

# 如需同时下载全量 CIF、模拟样例谱与 RRUFF 基准集（总下载包 ~684 MB）：
# bash scripts/download_assets.sh --all
```

### 2. 命令行推理（CLI）

支持 `.xy`、`.txt`、`.csv`、`.dat`、`.npy` 单文件或目录批量输入：

```bash
# 1) 单条 Cu Kα 实验谱图推理（自动识别文件头波长，或通过 --wavelength 手动指定）
python -m alphadiffract.cli examples/sample_spectra/Quartz_R040031.txt --wavelength CuKa

# 2) 批量推理目录并导出 JSON / CSV
python -m alphadiffract.cli examples/sample_spectra/ --output predictions.json
python -m alphadiffract.cli examples/sample_spectra/ --output predictions.csv

# 3) 指定其他 X 射线靶材或数值波长（Å）与推理设备
python -m alphadiffract.cli your_MoKa.xy --wavelength 0.71073 --top-k 5 --device cuda
```

> [!NOTE]
> 默认加载全部 10 个成员模型以获得最佳精度与不确定度估计；若需加快初筛速度，可指定 `--n-models 5` 或 `--n-models 1`。内置 5 条矿物样例也可通过 `python examples/quickstart_inference.py` 一键测试。

### 3. Python API 调用

#### 方式 A：直接推理实验文本文件（自动波长换算）

```python
from alphadiffract import AlphaDiffractEnsemble

# 自动加载 models/ 下全部 10 个模型（自动选择 cuda / mps / cpu）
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

# 将多条实验谱 (two_theta_deg, intensity) 统一转换至 20 keV 8,192 点网格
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

## 输入数据规范与适用边界

### 1. 背景扣除

模型在无背景的物理模拟谱与背景扣除后的实验谱上训练与验证。若原始 XRD 存在明显的非晶馒头峰或仪器底噪斜坡，**请先进行基线/背景扣除**后再输入。

### 2. X 射线波长与等效扫描范围

模型内部统一在 20 keV（$`\lambda = 0.61992\ \text{Å}`$）、$`2\theta \in [5^\circ, 20^\circ]`$ 的 8,192 点网格上推理。`preprocess.py` 会按布拉格定律将不同靶材的 $`2\theta`$ 坐标自动换算至 20 keV 网格：

$$
2\theta_{\text{20 keV}} = 2 \arcsin\left(\frac{0.61992}{\lambda_{\text{exp}}}\sin\theta_{\text{exp}}\right)
$$

常见 X 射线源对应的 CLI 别名、波长及建议覆盖扫描区间：

| 射线源 | `--wavelength` 别名 | 波长 $`\lambda`$ (Å) | 等效 20 keV 扫描范围 ($`2\theta`$) |
| :--- | :---: | :---: | :---: |
| 20 keV 同步辐射 | `20keV` | 0.61992 | $`[5.0^\circ, 20.0^\circ]`$ |
| Ag $`K\alpha`$ | `AgKa` | 0.55941 | $`[4.5^\circ, 18.0^\circ]`$ |
| Mo $`K\alpha`$ | `MoKa` | 0.71073 | $`[5.7^\circ, 23.0^\circ]`$ |
| Cu $`K\alpha_1`$ / 加权平均 | `CuKa` / `CuKa_avg` | 1.54060 / 1.54184 | $`[12.4^\circ, 51.1^\circ]`$ |
| Co $`K\alpha`$ | `CoKa` | 1.78897 | $`[14.5^\circ, 60.1^\circ]`$ |
| Fe $`K\alpha`$ | `FeKa` | 1.93604 | $`[15.7^\circ, 65.7^\circ]`$ |

### 3. Niggli 约化晶胞约定

模型输出的 6 个晶胞参数 $`[a, b, c, \alpha, \beta, \gamma]`$ 为 **规范 Niggli 约化原胞（Primitive Niggli Cell）**。对于非简单格子（如面心 $`F`$、体心 $`I`$、底心 $`C`$），约化原胞边长与惯用单胞（Conventional Cell）之间存在标准基矢变换关系。

### 4. 适用边界

- **适用场景**：单相无机多晶粉末 PXRD 的对称性初筛与 Top-5 空间群候选排序（RRUFF 全量与单相集 Top-5 空间群准确率分别为 **77.46%** 与 **78.02%**）。
- **物理限制**：当前未显式建模多相混合物与强择优取向（织构）；预测晶胞参数适用于指标化初筛与排序，高精度晶胞精修仍建议结合 Top-K 候选空间群执行 Pawley / Le Bail / Rietveld 精修。

---

## 仓库结构与数据资产

### GitHub Release `v1.0.0` 二进制资产清单

大体积权重与数据归档托管于 [Release v1.0.0](https://github.com/ShaneLogic/AlphaDiffract-OpenEns10/releases/tag/v1.0.0)，可通过 `scripts/download_assets.sh` 按需拉取并自动校验 `SHA256SUMS.txt`：

| 下载参数 | Release 归档文件 | 压缩体积 | 解压路径与内容 |
| :--- | :--- | :---: | :--- |
| `--models` | `alphadiffract-openens10-models.tar.gz` | 309 MB | `models/member_00.pt` – `member_09.pt`（10 模型权重） |
| `--structures` | `mp_cifs_clean.tar.gz` + `cod_cifs_clean.tar.gz` | 112 + 29 MB | `data/structures/`（187,056 个清洗后标准 CIF） |
| `--simulated` | `pxrd_simulated_sample_20k.tar.gz` | 137 MB | `data/pxrd_simulated/sample_{mp,cod}_100.bin`（20,000 条模拟谱） |
| `--rruff` | `rruff_experimental_benchmark.tar.gz` | 97 MB | `data/pxrd_experimental_rruff/`（1,309 条实测基准与原始压缩包） |
| `--all` | 全部 5 个归档 | 684 MB | 完整还原推理权重与数据集资产 |

### 目录结构

```text
AlphaDiffract-OpenEns10/
├── README.md                          # 使用说明文档
├── project_overview.html              # 交互式评估报告（在线渲染版由 GitHub Pages 托管）
├── requirements.txt                   # 推理与训练依赖
├── scripts/
│   └── download_assets.sh             # 从 Release v1.0.0 按需下载权重与数据（含 SHA-256 校验）
├── models/                            # 模型配置、最大子群图与 10 模型权重目录（.pt 由 Release 托管）
│   ├── ensemble_config.json           # 网络结构、输入网格规范与成员清单
│   └── maxsub.json                    # 230 空间群最大子群图距离矩阵（GEMD）
├── alphadiffract/                     # 零额外框架依赖的纯 PyTorch 推理包
│   ├── model.py                       # 1D ConvNeXt 三头网络（晶系 / 空间群 / 晶胞）
│   ├── preprocess.py                  # 实验谱读取、布拉格波长换算与归一化
│   ├── ensemble.py                    # AlphaDiffractEnsemble 推理 API（含对称精修与不确定度）
│   └── cli.py                         # 命令行批量推理入口
├── examples/
│   ├── quickstart_inference.py        # 最小可运行 Python 推理示例
│   └── sample_spectra/                # 5 条真实矿物实验 PXRD 样例（石英/方解石/刚玉/赤铁矿/黄铁矿）
├── data/                              # 数据集资产与配置（详见 data/DATA_README.md）
│   ├── structures/                    # 187,056 个标准 CIF 归档目录（Release 托管）
│   ├── pxrd_simulated/                # 20,000 条模拟样例（Release 托管）+ 188 分片元数据索引
│   ├── pxrd_experimental_rruff/       # RRUFF 实测基准（Release 托管）与严苛去重掩码
│   └── manifests_and_configs/         # 锁定 90/10 划分清单、GSAS-II 仪器参数与模拟账本
├── training_pipeline/                 # 清洗、GSAS-II 模拟、训练与同场基准评测完整源码
└── evaluation/                        # 10 模型训练历史曲线与最终评测 JSON / Markdown 报告
```

---

## 微调与基准评测

数据规范与全量 285.4 GB（188 分片）模拟重建指南见 [data/DATA_README.md](./data/DATA_README.md)。

### 1. 使用 20,000 条模拟样例验证本地训练流程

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

### 2. 基于预训练权重在自定义体系上定向微调

在上述命令中增加 `--init-weights models/member_00.pt --lr 5e-5` 即可加载预训练权重并从第 0 轮开始微调（建议对 10 个成员分别独立微调以保留集成多样性）。若需从包含优化器状态的训练检查点 `last.pt` 中断续训，则使用 `--resume`。

### 3. 复现 RRUFF 全口径（Full + Unique）同场评测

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

## 参考与数据许可

- **方法论参考**：Prince et al., *AlphaDiffract*, *npj Computational Materials* (2026) 及开源参考实现 [AdvancedPhotonSource/OpenAlphaDiffract](https://github.com/AdvancedPhotonSource/OpenAlphaDiffract)。
- **公开数据源**：[Materials Project](https://materialsproject.org/)（CC BY 4.0）、[Crystallography Open Database (COD)](https://www.crystallography.net/cod/)（CC0，含 AMCSD 矿物子集）及 [RRUFF Project](https://rruff.info/)。
