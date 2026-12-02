# AlphaDiffract-OpenEns10：全开源 10 模型深度集成粉末 X 射线衍射（PXRD）结构解析包

本项目提供一套基于 **完全开源晶体数据库（Materials Project + 清洗后无机 COD）** 训练并完成验收的 **10 模型同构深度集成（10-Model Deep Ensemble）AlphaDiffract 模型**。输入一条一维粉末 X 射线衍射（PXRD）谱图，模型可端到端预测未知晶体的：

1. **晶系（Crystal System）**：7 大晶系概率分布与置信度；
2. **空间群（Space Group）**：230 种空间群概率分布与 Top-K 候选清单；
3. **晶胞参数（Lattice Parameters）**：规范 Niggli 约化晶胞的 $[a, b, c, \alpha, \beta, \gamma]$（含晶系对称性约束精修值与 10 模型集成不确定度）。

> 📊 **交互式评估报告**：克隆或下载本仓库后，在本地浏览器双击打开 [project_overview.html](./project_overview.html)（离线单文件，无需联网；GitHub 网页预览仅显示 HTML 源码），可交互查看数据集分布、训练误差收敛曲线、模型验证指标以及与 Hugging Face 开源单模型、文献闭源集成模型的详细对比。

---

## 一、快速成果摘要

在完全相同的 **RRUFF 真实天然矿物实验基准集（1,309 条）** 上进行同场对比：

| 模型 | 数据来源 | RRUFF 全量 CS / SG | 纯实测单相 (1,110) CS / SG | 严格未见去重 Unique (231) CS / SG | RRUFF 晶胞精修误差 (长度 / 角度) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HF 官方开源权重**（单模型） | 仅 MP | 53.78% / 34.99% | 55.23% / 35.77% | 36.80% / 16.02% | 2.50 Å / 3.66° |
| **本项目 10 模型集成** | **MP + 无机 COD** | **72.65% / 60.12%** | **74.14% / 60.63%** | **45.45% / 23.38%** | **2.22 Å / 2.87°** |
| **同场净提升（Δ）** | — | **+18.87% / +25.13%** | **+18.92% / +24.86%** | **+8.66% / +7.36%** | **-0.28 Å / -0.79°** |

- 带动态噪声模拟验证集：MP 验证集 **77.49% CS / 60.12% SG**（空间群超过论文闭源 10 集成的 59.54%），COD 实验相验证集 **86.56% CS / 73.70% SG**（较 HF 开源权重提升 `+9.89% CS / +16.63% SG`）。

---

## 二、目录结构

```text
AlphaDiffract-OpenEns10/
├── README.md                          # 本使用说明文档
├── project_overview.html              # 交互式数据集、训练收敛与基准对比报告（离线单文件）
├── requirements.txt                   # 推理与训练依赖
├── models/                            # 10 模型集成权重目录（通过 Release v1.0.0 下载，压缩包 ~309 MB / 解压后 ~352 MB）
│   ├── member_00.pt ~ member_09.pt    # 10 个独立训练成员的最优权重（Release 托管）
│   ├── ensemble_config.json           # 架构、输入规范与成员清单
│   └── maxsub.json                    # 230 空间群最大子群图距离矩阵
├── scripts/
│   └── download_assets.sh             # 从 GitHub Release v1.0.0 一键下载权重与数据包（含 SHA-256 校验）
├── alphadiffract/                     # 零额外框架依赖的纯 PyTorch 推理包
│   ├── model.py                       # 1D ConvNeXt 三头网络结构
│   ├── preprocess.py                  # 实验谱读取、任意 X 射线波长→20 keV 布拉格换算与归一化
│   ├── ensemble.py                    # AlphaDiffractEnsemble 高级推理 API（含对称性精修与不确定度）
│   └── cli.py                         # 命令行一键推理入口
├── examples/
│   ├── quickstart_inference.py        # 极简 Python 推理示例
│   └── sample_spectra/                # 5 条真实矿物实验 PXRD 样例（石英/方解石/刚玉/赤铁矿/黄铁矿）
├── data/                              # 数据集（结构文件 + PXRD 谱图 + 清单与配置，详见 data/DATA_README.md）
│   ├── structures/                    # 全量 187,056 个清洗后标准 CIF 归档（Release 托管）
│   ├── pxrd_simulated/                # 20,000 条模拟谱图样例（Release 托管）+ 全量 188 分片元数据索引
│   ├── pxrd_experimental_rruff/       # 全量 RRUFF 实验基准集（Release 托管）与去重掩码
│   └── manifests_and_configs/         # 锁定 90/10 划分清单、GSAS-II 仪器参数与模拟配置
├── training_pipeline/                 # 完整清洗、模拟、训练与同场基准评测源码
└── evaluation/                        # 10 模型训练历史曲线与最终评测 JSON/Markdown 报告
```

---

## 三、快速上手：使用 10 模型集成进行 PXRD 推理

### 1. 环境准备与权重下载（仅需 PyTorch 与 NumPy）

推理模块不依赖 PyTorch Lightning 或 pymatgen，支持 **CPU / NVIDIA CUDA / Apple Silicon MPS**：

```bash
pip install -r requirements.txt
# 或手动安装：pip install torch numpy

# 若通过 git clone 获取代码仓库，先从 GitHub Release (v1.0.0) 下载 10 个模型权重（下载包 ~309 MB，解压后 ~352 MB）
bash scripts/download_assets.sh --models

# 如需同时下载全量 187,056 个 CIF、20,000 条模拟谱样例与 RRUFF 实验基准集（总下载包 ~684 MB）：
bash scripts/download_assets.sh --all
```

### 2. 命令行一键推理（推荐日常使用）

进入本项目根目录后，可直接对单个文件或整个文件夹下的实验谱图（支持 `.xy`、`.txt`、`.csv`、`.dat`、`.npy`）进行推理：

```bash
# 1) 对单条 Cu Kα 实验谱图进行推理（自动读取文件头波长，或手动用 --wavelength 指定）
python -m alphadiffract.cli examples/sample_spectra/Quartz_R040031.txt --wavelength CuKa

# 2) 对整个文件夹批量推理，并导出 JSON 或 CSV 结果表
python -m alphadiffract.cli examples/sample_spectra/ --output predictions.json
python -m alphadiffract.cli examples/sample_spectra/ --output predictions.csv

# 3) 指定其他 X 射线源波长（支持直接填埃 Å 数值，或别名 CuKa / MoKa / CoKa / FeKa / CrKa / AgKa / 20keV）
python -m alphadiffract.cli your_MoKa_pattern.xy --wavelength 0.71073 --top-k 5 --device cuda
```

> **推理速度选项**：默认加载全部 10 个模型以获得最高精度与不确定度估计；若需加快初筛速度，可加 `--n-models 5` 或 `--n-models 1`。

### 3. Python API 调用（推荐集成到科研工作流）

#### 方式 A：直接推理原始实验文件（自动完成布拉格波长换算）

```python
from alphadiffract import AlphaDiffractEnsemble

# 自动加载 models/ 下全部 10 个模型（自动选择 cuda / mps / cpu）
ens = AlphaDiffractEnsemble.from_dir("models", device="auto")

# 对 Cu Kα 加权平均波长 (1.541838 Å) 的两列 (2θ, Intensity) 文本文件推理
result = ens.predict_file("examples/sample_spectra/Calcite_R040070.txt", wavelength_a=1.541838, top_k=5)

print("预测晶系 :", result["crystal_system"], f"({result['crystal_system_confidence']:.1%})")
print("预测空间群:", f"#{result['space_group_number']} {result['space_group_symbol']}", f"({result['space_group_confidence']:.1%})")
print("Top-3 空间群:", result["space_group_topk"][:3])
print("精修晶胞 (Niggli):", result["lattice_refined_niggli"])
print("10模型晶胞标准差 :", result["lattice_ensemble_std"])
```

#### 方式 B：批量推理 NumPy 数组（适用于高通量筛选）

```python
import numpy as np
from alphadiffract import AlphaDiffractEnsemble, convert_to_model_grid

ens = AlphaDiffractEnsemble.from_dir("models", device="cuda")

# 假设已有多个实验谱 (two_theta_deg, intensity)，波长为 Cu Kα (1.5406 Å)
patterns_8192 = np.stack([
    convert_to_model_grid(tt, inten, wavelength_a=1.5406)
    for tt, inten in your_spectra_list
], axis=0)  # shape: (N, 8192)

out = ens.predict_batch(patterns_8192, batch_size=128, top_k=5, already_normalized=True)
# out["cs_idx"]          -> (N,) 晶系编号 0..6
# out["sg_number"]       -> (N,) 空间群编号 1..230
# out["sg_topk_numbers"] -> (N, 5) Top-5 空间群编号
# out["lp_refined"]      -> (N, 6) 对称性约束精修后的 Niggli 晶胞 [a, b, c, alpha, beta, gamma]
# out["lp_std"]          -> (N, 6) 10 模型集成预测标准差（不确定度指标）
```

也可直接运行内置一键示例脚本测试 5 条真实矿物实验谱：

```bash
python examples/quickstart_inference.py
```

---

## 四、输入数据规范与注意事项

为确保预测精度达到基准水平，请核对以下 4 条实验谱预处理要求：

1. **背景扣除**：模型在无背景的模拟谱与背景扣除后的实验谱上训练与验证。若原始 XRD 数据存在明显的非晶馒头峰或仪器底噪斜坡，**请先做基线/背景扣除**后再输入。
2. **准确填写 X 射线波长**：模型内部统一在 20 keV（ $`\lambda = 0.61992\ \text{Å}`$ ）、 $`2\theta \in [5^\circ, 20^\circ]`$ 的 8,192 点网格上推理。`preprocess.py` 会按布拉格定律将不同靶材的 $`2\theta`$ 坐标换算至 20 keV 网格：

   ```math
   2\theta_{\text{20 keV}} = 2 \arcsin\left(\frac{0.61992}{\lambda_{\text{exp}}}\sin\theta_{\text{exp}}\right)
   ```

   对应常见实验室 Cu $`K\alpha`$（1.5406 Å）的等效扫描范围约为 $`2\theta_{\text{Cu}} \in [12.4^\circ, 51.3^\circ]`$，建议实测谱尽量完整覆盖该角度区间（至少覆盖 12°–52°）。
3. **Niggli 约化晶胞约定**：模型输出的 6 个晶胞参数 $`[a, b, c, \alpha, \beta, \gamma]`$ 为 **规范 Niggli 约化原胞（Primitive Niggli Cell）**，对于非简单格子（如面心 $`F`$、体心 $`I`$、底心 $`C`$），其约化胞边长与惯用单胞（Conventional Cell）存在标准基矢变换关系。
4. **适用物理边界**：
   - 本模型适用于 **单相无机多晶粉末** 的对称性初筛与晶系/空间群候选排序（RRUFF 全量与单相集 Top-5 空间群准确率分别为 **77.46%** 与 **78.02%**）。
   - 当前训练未显式建模 **多相混合物** 与 **强择优取向（织构）**；预测的晶胞参数适合作为初筛参考与不确定度排序，若需高精度晶胞常数仍建议结合 Top-K 候选空间群进行 Pawley / Le Bail / Rietveld 精修。

---

## 五、基于本数据集继续微调或复现训练

数据集的详细结构、全量 187,056 个 CIF 文件以及全量 285.4 GB 模拟分片的拉取/重建说明见 [data/DATA_README.md](./data/DATA_README.md)。运行以下命令前请先通过 `download_assets.sh` 下载所需数据资产。

### 1. 使用 20,000 条分层模拟谱图样例运行本地微调流程

```bash
# 下载模拟谱图样例与 RRUFF 验证集
bash scripts/download_assets.sh --simulated --rruff

python training_pipeline/train_fast.py \
  --shard-dir data/pxrd_simulated \
  --manifest data/pxrd_simulated/sample_split_manifest.json \
  --maxsub models/maxsub.json \
  --rruff-npz data/pxrd_experimental_rruff/rruff_eval.npz \
  --out-dir ./runs/local_demo \
  --member-id 0 --seed 100 --epochs 2 --batch-size 64
```

### 2. 在自定义体系上从预训练权重继续微调

可在上述命令中增加 `--init-weights models/member_00.pt --lr 5e-5` 从预训练权重初始化并从第 0 轮开始在特定材料家族（如钙钛矿、电池正极、合金等）上微调；建议同时对 10 个成员独立微调以保留深度集成的多样性增益。（若需中断续训包含优化器状态的完整训练检查点 `last.pt`，可使用 `--resume`。）

### 3. 运行 RRUFF 全口径（Full + Unique）评测

```bash
# 确保已下载模型权重与 RRUFF 基准集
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

## 六、参考与致谢

- 原始方法论与架构参考：Prince et al., *AlphaDiffract*, *npj Computational Materials* (2026) 及开源实现 `AdvancedPhotonSource/OpenAlphaDiffract`。
- 训练与评估数据均来源于公开科研数据库：**Materials Project**（CC BY 4.0）、**Crystallography Open Database (COD)**（CC0，含 AMCSD 矿物数据）及 **RRUFF** 矿物数据库。
