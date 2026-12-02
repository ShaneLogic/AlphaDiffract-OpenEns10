# 数据集说明（`data/`）

本目录包含复现、验证及进一步微调 **AlphaDiffract 10 模型集成** 所需的全套结构文件、实验衍射基准、模拟衍射谱图样例与完整训练配置。体积较大的二进制数据与结构归档托管于 [GitHub Release v1.0.0](https://github.com/ShaneLogic/AlphaDiffract-OpenEns10/releases/tag/v1.0.0)，可在仓库根目录运行 `bash scripts/download_assets.sh --data` 一键下载并校验 SHA-256。

## 目录结构与文件清单

### 1. `structures/` —— 全量清洗后的晶体结构文件（187,056 个标准 CIF，Release 托管）
- `mp_cifs_clean.tar.gz`（~112 MB）：**147,539** 个清洗并完成 Niggli 约化的 Materials Project（MP）无机晶体结构。
- `cod_cifs_clean.tar.gz`（~29 MB）：**39,517** 个经四级无机质控清洗并完成 Niggli 约化的 COD 实验晶体结构（含 7,391 条天然矿物 AMCSD 子集）。
- **标准化规范**：所有 CIF 均满足单胞原子数 $`\le 500`$、单胞体积 $`\lt 100{,}000\ \text{Å}^3`$、完全有序无部分占位、多容差空间群稳定及 Niggli 约化一致性；每个文件第 2 行保留 `# _original_symmetry_space_group_name_H-M` 空间群标注注释，可直接输入 GSAS-II 模拟。

### 2. `pxrd_simulated/` —— 合成 PXRD 衍射谱图（20 keV，$`2\theta \in [5^\circ, 20^\circ]`$，8,192 点）
- **分层抽样模拟分片（200 结构 × 100 展宽变体 = 20,000 条谱图，`.bin` 文件由 Release 托管）**：
  - `sample_mp_100.bin` + `sample_mp_100_meta.npz`：覆盖 7 大晶系的 100 个 MP 结构（10,000 条 `uint16` 谱图，映射到 `[0, 65535]`）。
  - `sample_cod_100.bin` + `sample_cod_100_meta.npz`：覆盖 7 大晶系的 100 个 COD 实验结构（10,000 条 `uint16` 谱图）。
  - `sample_split_manifest.json`：对应 200 结构的 90/10 划分清单，可直接传入 `training_pipeline/train_fast.py` 在本地跑通端到端训练与验证。
- **全量元数据索引**：
  - `all_188_shards_meta.tar.gz`（~3.3 MB）：覆盖全部 **188 个分片（187,054 个成功模拟结构 / 18,705,400 条模拟谱图）** 的完整标签、晶胞参数与结构编号索引。
- **获取全量 285.4 GB 模拟分片**：
  - 完整 188 个二进制分片总计 **285.4 GB**，未直接托管于 Git 仓库或单次 Release 包；
  - 可通过 `bash scripts/download_assets.sh --structures` 下载本仓库 Release 中的全部 187,056 个标准化 CIF 文件，并结合 `training_pipeline/simulate_to_shards.py` 与 `manifests_and_configs/11_id.prm.instprm` 通过 GSAS-II 离线重建全部分片；
  - 如在自建 HDFS 集群中归档了分片，也可通过环境变量 `HDFS_ROOT` 配合 `bash training_pipeline/fetch_full_pxrd_shards.sh hdfs ./full_pxrd_shards` 拉取。

### 3. `pxrd_experimental_rruff/` —— 真实天然矿物实验 PXRD 基准集（不参与训练，二进制文件由 Release 托管）
- `rruff_eval.npz`（~23.4 MB）：已按布拉格定律换算至 20 keV `[5°, 20°]` 8,192 点的 **1,309 条** RRUFF 实验衍射谱图（跨 113 种空间群与 7 大晶系，含 528 条带完整原子坐标的晶胞回归真值）。
- `rruff_overlap_masks.npz` & `rruff_overlap_audit.json`：与 168,348 条训练结构逐条比对生成的严格去重掩码（含 Full 全量 `1,309`、纯实测单相 `1,110`、严格未见去重 Unique `231`、COD 独占覆盖 `90` 等全部口径）。
- `XY_Processed.zip` & `DIF.zip`：RRUFF 官方原始背景扣除实验谱与晶体结构原始压缩包。

### 4. `manifests_and_configs/` —— 锁定划分与物理模拟配置
- `split_manifest.json`：全量 90/10 分库分层锁定划分清单（训练集 **168,348** 结构：MP 132,784 + COD 35,564；验证集 **18,706** 结构：MP 14,754 + COD 3,952；同一结构的 100 条谱图严格隔离在同一分区，零跨集泄漏）。
- `maxsub.json`：230 空间群最大子群图结构（用于计算群论编辑距离 GEMD 损失）。
- `11_id.prm.instprm`、`simulator.yaml`、`download.yaml`、`sim_ledger.jsonl.gz`：20 keV 同步辐射仪器参数、展宽模拟范围及清洗/模拟全量账本。

## 读取 `uint16` 模拟谱图分片的最小代码示例

```python
import numpy as np

meta = np.load("data/pxrd_simulated/sample_mp_100_meta.npz", allow_pickle=False)
n_patterns = int(meta["n_patterns"])  # 10,000
spectra_u16 = np.memmap("data/pxrd_simulated/sample_mp_100.bin", dtype=np.uint16, mode="r", shape=(n_patterns, 8192))

# 还原为 [0, 100] 归一化强度（对应 20 keV 下 2theta = linspace(5, 20, 8192)）
pattern_0 = spectra_u16[0].astype(np.float32) * (100.0 / 65535.0)
struct_idx = int(meta["pattern_to_struct"][0])
print("Material ID:", meta["material_ids"][struct_idx])
print("Space Group #:", int(meta["sg"][struct_idx]) + 1)
print("Niggli Lattice [a,b,c,alpha,beta,gamma]:", meta["lp"][struct_idx])
```
