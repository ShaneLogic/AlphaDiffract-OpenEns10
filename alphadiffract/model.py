"""
Pure-PyTorch 1D ConvNeXt Multi-Task Architecture for AlphaDiffract.

Zero PyTorch Lightning dependency — requires only `torch` and `numpy`.
Exact layer-for-layer parity with `training_pipeline/model.py` and the official
Hugging Face `linked-liszt/OpenAlphaDiffract` checkpoints (`strict=True`).
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

CRYSTAL_SYSTEMS: Tuple[str, ...] = (
    "Triclinic",
    "Monoclinic",
    "Orthorhombic",
    "Tetragonal",
    "Trigonal",
    "Hexagonal",
    "Cubic",
)

CRYSTAL_SYSTEMS_ZH: Tuple[str, ...] = (
    "三斜 (Triclinic)",
    "单斜 (Monoclinic)",
    "正交 (Orthorhombic)",
    "四方 (Tetragonal)",
    "三方 (Trigonal)",
    "六方 (Hexagonal)",
    "立方 (Cubic)",
)

# Standard Hermann-Mauguin symbols for all 230 space groups (1-indexed: SPACE_GROUP_SYMBOLS[sg_num - 1])
SPACE_GROUP_SYMBOLS: Tuple[str, ...] = (
    "P1", "P-1", "P2", "P2_1", "C2", "Pm", "Pc", "Cm", "Cc", "P2/m",
    "P2_1/m", "C2/m", "P2/c", "P2_1/c", "C2/c", "P222", "P222_1", "P2_12_12", "P2_12_12_1", "C222_1",
    "C222", "F222", "I222", "I2_12_12_1", "Pmm2", "Pmc2_1", "Pcc2", "Pma2", "Pca2_1", "Pnc2",
    "Pmn2_1", "Pba2", "Pna2_1", "Pnn2", "Cmm2", "Cmc2_1", "Ccc2", "Amm2", "Aem2", "Ama2",
    "Aea2", "Fmm2", "Fdd2", "Imm2", "Iba2", "Ima2", "Pmmm", "Pnnn", "Pccm", "Pban",
    "Pmma", "Pnna", "Pmna", "Pcca", "Pbam", "Pccn", "Pbcm", "Pnnm", "Pmmn", "Pbcn",
    "Pbca", "Pnma", "Cmcm", "Cmce", "Cmmm", "Cccm", "Cmme", "Ccce", "Fmmm", "Fddd",
    "Immm", "Ibam", "Ibca", "Imma", "P4", "P4_1", "P4_2", "P4_3", "I4", "I4_1",
    "P-4", "I-4", "P4/m", "P4_2/m", "P4/n", "P4_2/n", "I4/m", "I4_1/a", "P422", "P42_12",
    "P4_122", "P4_12_12", "P4_222", "P4_22_12", "P4_322", "P4_32_12", "I422", "I4_122", "P4mm", "P4bm",
    "P4_2cm", "P4_2nm", "P4cc", "P4nc", "P4_2mc", "P4_2bc", "I4mm", "I4cm", "I4_1md", "I4_1cd",
    "P-42m", "P-42c", "P-42_1m", "P-42_1c", "P-4m2", "P-4c2", "P-4b2", "P-4n2", "I-4m2", "I-4c2",
    "I-42m", "I-42d", "P4/mmm", "P4/mcc", "P4/nbm", "P4/nnc", "P4/mbm", "P4/mnc", "P4/nmm", "P4/ncc",
    "P4_2/mmc", "P4_2/mcm", "P4_2/nbc", "P4_2/nnm", "P4_2/mbc", "P4_2/mnm", "P4_2/nmc", "P4_2/ncm", "I4/mmm", "I4/mcm",
    "I4_1/amd", "I4_1/acd", "P3", "P3_1", "P3_2", "R3", "P-3", "R-3", "P312", "P321",
    "P3_112", "P3_121", "P3_212", "P3_221", "R32", "P3m1", "P31m", "P3c1", "P31c", "R3m",
    "R3c", "P-31m", "P-31c", "P-3m1", "P-3c1", "R-3m", "R-3c", "P6", "P6_1", "P6_5",
    "P6_2", "P6_4", "P6_3", "P-6", "P6/m", "P6_3/m", "P622", "P6_122", "P6_522", "P6_222",
    "P6_422", "P6_322", "P6mm", "P6cc", "P6_3cm", "P6_3mc", "P-6m2", "P-6c2", "P-62m", "P-62c",
    "P6/mmm", "P6/mcc", "P6_3/mcm", "P6_3/mmc", "P23", "F23", "I23", "P2_13", "I2_13", "Pm-3",
    "Pn-3", "Fm-3", "Fd-3", "Im-3", "Pa-3", "Ia-3", "P432", "P4_232", "F432", "F4_132",
    "I432", "P4_332", "P4_132", "I4_132", "P-43m", "F-43m", "I-43m", "P-43n", "F-43c", "I-43d",
    "Pm-3m", "Pn-3n", "Pm-3n", "Pn-3m", "Fm-3m", "Fm-3c", "Fd-3m", "Fd-3c", "Im-3m", "Ia-3d",
)


def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = (keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)).floor()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class ConvNeXtBlock1D(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int,
        drop_path_prob: float,
        layer_scale_init_value: float,
        activation: type[nn.Module],
    ):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding="same", groups=dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = activation() if isinstance(activation, type) else activation
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim))
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_path_prob) if drop_path_prob > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = x * self.gamma
        x = x.permute(0, 2, 1)
        return shortcut + self.drop_path(x)


class ConvNextBlock1DAdaptor(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        activation: type[nn.Module],
        layer_scale_init_value: float,
        drop_path_rate: float,
    ):
        super().__init__()
        if in_channels != out_channels:
            act = activation() if isinstance(activation, type) else activation
            self.pwconv = nn.Sequential(nn.Linear(in_channels, out_channels), act)
        else:
            self.pwconv = None
        self.block = ConvNeXtBlock1D(
            dim=out_channels,
            kernel_size=kernel_size,
            drop_path_prob=drop_path_rate,
            layer_scale_init_value=layer_scale_init_value,
            activation=activation,
        )
        self.reduction_pool = nn.AvgPool1d(kernel_size=stride, stride=stride) if stride > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pwconv is not None:
            x = x.permute(0, 2, 1)
            x = self.pwconv(x)
            x = x.permute(0, 2, 1)
        x = self.block(x)
        if self.reduction_pool is not None:
            x = self.reduction_pool(x)
        return x


class MultiscaleCNNBackbone1D(nn.Module):
    def __init__(
        self,
        dim_in: int = 8192,
        channels: Sequence[int] = (80, 80, 80),
        kernel_sizes: Sequence[int] = (100, 50, 25),
        strides: Sequence[int] = (5, 5, 5),
        pooling_type: str = "average",
        final_pool: bool = True,
        activation: type[nn.Module] = nn.GELU,
        output_type: str = "flatten",
        layer_scale_init_value: float = 0.0,
        drop_path_rate: float = 0.3,
    ):
        super().__init__()
        self.dim_in = dim_in
        self.output_type = output_type
        if pooling_type == "average":
            pool_cls, pool_kwargs = nn.AvgPool1d, {"kernel_size": 3, "stride": 2}
        else:
            pool_cls, pool_kwargs = nn.MaxPool1d, {"kernel_size": 2, "stride": 2}

        layers: List[nn.Module] = []
        in_ch = 1
        for i, (out_ch, ks, st) in enumerate(zip(channels, kernel_sizes, strides)):
            layers.append(
                ConvNextBlock1DAdaptor(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=ks,
                    stride=st,
                    activation=activation,
                    layer_scale_init_value=layer_scale_init_value,
                    drop_path_rate=drop_path_rate,
                )
            )
            if i < len(channels) - 1 or final_pool:
                layers.append(pool_cls(**pool_kwargs))
            in_ch = out_ch

        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.dim_in)
            out = self.net(dummy)
            self.dim_output = int(out.shape[1] * out.shape[2]) if output_type == "flatten" else int(channels[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, None, :]
        x = self.net(x)
        if self.output_type == "gap":
            return x.mean(dim=-1)
        return x.reshape(x.shape[0], -1)


def make_mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int, dropout: float = 0.5) -> nn.Sequential:
    layers: List[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.extend([nn.Linear(cur, h), nn.ReLU()])
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


def load_gemd_distance_matrix(maxsub_path: str | Path) -> torch.Tensor:
    with open(maxsub_path, "r") as f:
        maxsub = json.load(f)
    adj: List[set[int]] = [set() for _ in range(230)]
    for k, v in maxsub.items():
        u = int(k) - 1
        for nb in v:
            w = int(nb) - 1
            if 0 <= u < 230 and 0 <= w < 230 and u != w:
                adj[u].add(w)
                adj[w].add(u)
    dist = torch.full((230, 230), 230.0, dtype=torch.float32)
    for src in range(230):
        dist[src, src] = 0.0
        q = deque([src])
        while q:
            u = q.popleft()
            d_u = dist[src, u].item()
            for w in adj[u]:
                if dist[src, w].item() > d_u + 1.0:
                    dist[src, w] = d_u + 1.0
                    q.append(w)
    return dist


class AlphaDiffractModel(nn.Module):
    """Single AlphaDiffract 1D ConvNeXt multi-task predictor."""

    def __init__(self, maxsub_path: Optional[str | Path] = None):
        super().__init__()
        self.backbone = MultiscaleCNNBackbone1D(
            dim_in=8192,
            channels=(80, 80, 80),
            kernel_sizes=(100, 50, 25),
            strides=(5, 5, 5),
            pooling_type="average",
            final_pool=True,
            activation=nn.GELU,
            output_type="flatten",
            layer_scale_init_value=0.0,
            drop_path_rate=0.3,
        )
        feat_dim = self.backbone.dim_output
        self.cs_head = make_mlp(feat_dim, (2300, 1150), 7, dropout=0.5)
        self.sg_head = make_mlp(feat_dim, (2300, 1150), 230, dropout=0.5)
        self.lp_head = make_mlp(feat_dim, (512, 256), 6, dropout=0.5)

        self.register_buffer("lp_min", torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32))
        self.register_buffer("lp_max", torch.tensor([500.0, 500.0, 500.0, 180.0, 180.0, 180.0], dtype=torch.float32))
        if maxsub_path is not None and Path(maxsub_path).is_file():
            self.register_buffer("gemd_distance_matrix", load_gemd_distance_matrix(maxsub_path))
        else:
            self.register_buffer("gemd_distance_matrix", torch.zeros(230, 230, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        cs_logits = self.cs_head(feats)
        sg_logits = self.sg_head(feats)
        lp = torch.sigmoid(self.lp_head(feats)) * (self.lp_max - self.lp_min) + self.lp_min
        return {"cs_logits": cs_logits, "sg_logits": sg_logits, "lp": lp}
