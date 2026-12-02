# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/OpenAlphaDiffract/blob/main/LICENSE

import json
from collections import deque
from pathlib import Path
from typing import Any, Dict, Tuple, Optional, List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

import pytorch_lightning as pl


# -----------------------------
# Utility: DropPath (Stochastic Depth)
# -----------------------------
def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    # work with broadcastable noise shape
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor = random_tensor.floor()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


# -----------------------------
# ConvNeXt 1D Block 
# Follows ConvNeXt design adapted to 1D:
# depthwise conv -> LN (channels-last) -> PW-MLP (expand 4x) -> GELU -> PW-MLP (project) -> layer-scale gamma -> residual (+ DropPath)
# -----------------------------
class ConvNeXtBlock1D(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int,
        drop_path: float,
        layer_scale_init_value: float,
        activation: nn.Module,
    ):
        super().__init__()
        # depthwise 1D conv
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding='same', groups=dim)
        # pointwise MLP implemented by Linear on channels-last
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = activation() if isinstance(activation, type) else activation
        self.pwconv2 = nn.Linear(4 * dim, dim)
        # layer-scale
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) if layer_scale_init_value > 0 else None
        # stochastic depth
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, L)
        shortcut = x
        x = self.dwconv(x)  # (N, C, L)
        x = x.permute(0, 2, 1)  # (N, L, C)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = x * self.gamma
        x = x.permute(0, 2, 1)  # (N, C, L)
        x = shortcut + self.drop_path(x)
        return x


class ConvNextBlock1DAdaptor(nn.Module):
    """
    Adaptor that wraps ConvNeXtBlock1D to match OG MultiscaleCNNBackbone behavior.
    Handles channel adjustment, stride-based downsampling, and block application.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dropout: float,
        use_batchnorm: bool,
        activation: nn.Module,
        layer_scale_init_value: float,
        drop_path_rate: float,
        block_type: str,
    ):
        super().__init__()
        
        # Optional pointwise conv for channel adjustment (if in_channels != out_channels)
        if in_channels != out_channels:
            act = activation() if isinstance(activation, type) else activation
            self.pwconv = nn.Sequential(nn.Linear(in_channels, out_channels), act)
        else:
            self.pwconv = None
        
        # ConvNeXt block (only if block_type == "convnext")
        if block_type == "convnext":
            self.block = ConvNeXtBlock1D(
                dim=out_channels,
                kernel_size=kernel_size,
                drop_path=drop_path_rate,
                layer_scale_init_value=layer_scale_init_value,
                activation=activation,
            )
        else:
            self.block = None
        
        # Optional stride-based pooling for downsampling
        if stride > 1:
            self.reduction_pool = nn.AvgPool1d(kernel_size=stride, stride=stride)
        else:
            self.reduction_pool = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C_in, L)
        
        # Channel adjustment via pointwise conv (operates on channels-last)
        if self.pwconv is not None:
            x = x.permute(0, 2, 1)  # (N, L, C_in)
            x = self.pwconv(x)       # (N, L, C_out)
            x = x.permute(0, 2, 1)  # (N, C_out, L)
        
        # Apply ConvNeXt block
        if self.block is not None:
            x = self.block(x)
        
        # Apply stride-based downsampling
        if self.reduction_pool is not None:
            x = self.reduction_pool(x)
        
        return x


# -----------------------------
# Downsample: LN (channels-last) -> Conv1d (stride, channel increase)
# -----------------------------


# -----------------------------
# Backbone: ConvNeXt1D (generalized to N stages)
# -----------------------------


# -----------------------------
# Heads: simple MLP builders
# -----------------------------
def make_mlp(
    input_dim: int,
    hidden_dims: Optional[Tuple[int, ...]],
    output_dim: int,
    dropout: float = 0.2,
    output_activation: Optional[nn.Module] = None,
) -> nn.Module:
    layers: List[nn.Module] = []
    last = input_dim
    if hidden_dims is not None and len(hidden_dims) > 0:
        for hd in hidden_dims:
            layers.extend([nn.Linear(last, hd), nn.ReLU()])
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            last = hd
    layers.append(nn.Linear(last, output_dim))
    if output_activation is not None:
        layers.append(output_activation)
    return nn.Sequential(*layers)


# -----------------------------
# Lightning Module: AlphaDiffractLightning
# -----------------------------
BatchType = Union[
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Dict[str, torch.Tensor],
]


def _build_distance_matrix_from_maxsub_lut(
    maxsub_lut: Dict[str, List[int]],
    num_sg_classes: int,
) -> torch.Tensor:
    adjacency: List[set[int]] = [set() for _ in range(num_sg_classes)]
    for key, neighbors in maxsub_lut.items():
        try:
            src = int(key) - 1
        except Exception as exc:
            raise ValueError(f"Invalid node key in GEMD LUT: {key!r}") from exc
        if src < 0 or src >= num_sg_classes:
            raise ValueError(f"GEMD LUT key out of range: {key!r}")
        if not isinstance(neighbors, list):
            raise ValueError(f"GEMD LUT neighbors must be a list for key {key!r}.")
        for raw_dst in neighbors:
            dst = int(raw_dst) - 1
            if dst < 0 or dst >= num_sg_classes:
                raise ValueError(f"GEMD LUT neighbor out of range: {raw_dst!r} for key {key!r}")
            adjacency[src].add(dst)
            adjacency[dst].add(src)

    distance_matrix = torch.zeros((num_sg_classes, num_sg_classes), dtype=torch.float32)
    for src in range(num_sg_classes):
        dists = [-1] * num_sg_classes
        dists[src] = 0
        queue = deque([src])
        while queue:
            cur = queue.popleft()
            for nxt in adjacency[cur]:
                if dists[nxt] == -1:
                    dists[nxt] = dists[cur] + 1
                    queue.append(nxt)
        if any(d < 0 for d in dists):
            raise ValueError("GEMD LUT graph must connect all space-group nodes.")
        distance_matrix[src] = torch.tensor(dists, dtype=torch.float32)
    return distance_matrix


def load_gemd_distance_matrix(distance_matrix_path: str, num_sg_classes: int) -> torch.Tensor:
    path = Path(distance_matrix_path)
    if not path.is_file():
        raise FileNotFoundError(f"GEMD distance matrix file not found: {path}")
    if path.suffix.lower() != ".json":
        raise ValueError(
            f"Unsupported GEMD distance matrix file type '{path.suffix}'. "
            "Only JSON files are supported."
        )

    with path.open("r", encoding="utf-8") as f:
        payload: Any = json.load(f)

    matrix: Optional[torch.Tensor] = None
    if isinstance(payload, dict):
        # Case 1: adjacency LUT keyed by SG number strings.
        if payload and all(str(k).isdigit() for k in payload.keys()):
            matrix = _build_distance_matrix_from_maxsub_lut(
                payload, num_sg_classes=num_sg_classes
            )
        # Case 2: object wrapper with explicit matrix field.
        elif "distance_matrix" in payload:
            matrix = torch.as_tensor(payload["distance_matrix"], dtype=torch.float32)
    elif isinstance(payload, list):
        # Case 3: raw nested list matrix.
        matrix = torch.as_tensor(payload, dtype=torch.float32)

    if matrix is None:
        raise ValueError(
            f"Could not parse GEMD data from {path}. "
            "Expected either adjacency LUT or distance matrix."
        )
    if matrix.shape != (num_sg_classes, num_sg_classes):
        raise ValueError(
            f"GEMD matrix shape mismatch: got {tuple(matrix.shape)}, "
            f"expected {(num_sg_classes, num_sg_classes)}."
        )
    if not torch.allclose(matrix, matrix.T):
        raise ValueError("GEMD distance matrix must be symmetric.")
    return matrix




# -----------------------------
# Mirrors alphadiffract.model.MultiscaleCNNBackbone behavior:
# - sequential conv stages with specified kernel_sizes and strides
# - optional average/max pooling between stages and at the end
# - output_type: 'gap' or 'flatten'
# -----------------------------
class MultiscaleCNNBackbone1D(nn.Module):
    def __init__(
        self,
        dim_in: int,
        channels: Tuple[int, ...],
        kernel_sizes: Tuple[int, ...],
        strides: Tuple[int, ...],
        dropout_rate: float,
        ramped_dropout_rate: bool,
        block_type: str,
        pooling_type: str,
        final_pool: bool,
        use_batchnorm: bool,
        activation: nn.Module,
        output_type: str,
        layer_scale_init_value: float,
        drop_path_rate: float,
    ):
        super().__init__()
        assert len(channels) == len(kernel_sizes) == len(strides), "channels, kernel_sizes, strides must match lengths"
        self.dim_in = dim_in
        self.output_type = output_type

        if ramped_dropout_rate:
            dropout_per_stage = torch.linspace(0.0, dropout_rate, steps=len(channels)).tolist()
        else:
            dropout_per_stage = [dropout_rate] * len(channels)

        if pooling_type == "average":
            pool_cls = nn.AvgPool1d
            pool_kwargs = {"kernel_size": 3, "stride": 2}
        elif pooling_type == "max":
            pool_cls = nn.MaxPool1d
            pool_kwargs = {"kernel_size": 2, "stride": 2}
        else:
            raise ValueError(f"Invalid pooling_type '{pooling_type}'")

        layers: List[nn.Module] = []
        in_ch = 1
        for i, (out_ch, k, s) in enumerate(zip(channels, kernel_sizes, strides)):
            stage_block = ConvNextBlock1DAdaptor(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=k,
                stride=s,
                dropout=dropout_per_stage[i],
                use_batchnorm=use_batchnorm,
                activation=activation,
                layer_scale_init_value=layer_scale_init_value,
                drop_path_rate=drop_path_rate,
                block_type=block_type,
            )
            layers.append(stage_block)

            # Inter-stage pooling
            if i < len(channels) - 1 or final_pool:
                layers.append(pool_cls(**pool_kwargs))

            in_ch = out_ch

        self.net = nn.Sequential(*layers)

        # Determine output feature dimension
        if self.output_type == "gap":
            self.dim_output = channels[-1]
        elif self.output_type == "flatten":
            with torch.no_grad():
                dummy = torch.zeros(1, 1, self.dim_in)
                out = self.net(dummy)
                self.dim_output = int(out.shape[1] * out.shape[2])
        else:
            raise ValueError(f"Invalid output_type '{self.output_type}'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (N, L) or (N, 1, L)
        if x.ndim == 2:
            x = x[:, None, :]
        x = self.net(x)
        if self.output_type == "gap":
            x = x.mean(dim=-1)
        else:  # flatten
            x = x.reshape(x.shape[0], -1)
        return x


# -----------------------------
# Lightning Module using MultiscaleCNNBackbone1D
# Same heads, losses, and metrics behavior as AlphaDiffractLightning
# -----------------------------
class AlphaDiffractMultiscaleLightning(pl.LightningModule):
    def __init__(
        self,
        dim_in: int,
        channels: Tuple[int, ...],
        kernel_sizes: Tuple[int, ...],
        strides: Tuple[int, ...],
        dropout_rate: float,
        ramped_dropout_rate: bool,
        block_type: str,
        pooling_type: str,
        final_pool: bool,
        use_batchnorm: bool,
        activation: nn.Module,
        output_type: str,
        layer_scale_init_value: float,
        drop_path_rate: float,

        head_dropout: float,
        cs_hidden: Optional[Tuple[int, ...]],
        sg_hidden: Optional[Tuple[int, ...]],
        lp_hidden: Optional[Tuple[int, ...]],

        num_cs_classes: int,
        num_sg_classes: int,
        num_lp_outputs: int,

        lp_bounds_min: Tuple[float, float, float, float, float, float],
        lp_bounds_max: Tuple[float, float, float, float, float, float],
        bound_lp_with_sigmoid: bool,

        lambda_cs: float,
        lambda_sg: float,
        lambda_lp: float,

        lr: float,
        weight_decay: float,
        use_adamw: bool,
        steps_per_epoch: int,
        gemd_mu: float = 0.0,
        gemd_distance_matrix_path: Optional[str] = None,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.backbone = MultiscaleCNNBackbone1D(
            dim_in=dim_in,
            channels=channels,
            kernel_sizes=kernel_sizes,
            strides=strides,
            dropout_rate=dropout_rate,
            ramped_dropout_rate=ramped_dropout_rate,
            block_type=block_type,
            pooling_type=pooling_type,
            final_pool=final_pool,
            use_batchnorm=use_batchnorm,
            activation=activation,
            output_type=output_type,
            layer_scale_init_value=layer_scale_init_value,
            drop_path_rate=drop_path_rate,
        )
        feat_dim = self.backbone.dim_output

        self.cs_head = make_mlp(
            input_dim=feat_dim,
            hidden_dims=cs_hidden,
            output_dim=num_cs_classes,
            dropout=head_dropout,
            output_activation=None,
        )
        self.sg_head = make_mlp(
            input_dim=feat_dim,
            hidden_dims=sg_hidden,
            output_dim=num_sg_classes,
            dropout=head_dropout,
            output_activation=None,
        )
        self.lp_head = make_mlp(
            input_dim=feat_dim,
            hidden_dims=lp_hidden,
            output_dim=num_lp_outputs,
            dropout=head_dropout,
            output_activation=None,
        )

        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()
        self.register_buffer("lp_min", torch.tensor(lp_bounds_min, dtype=torch.float32))
        self.register_buffer("lp_max", torch.tensor(lp_bounds_max, dtype=torch.float32))
        self.bound_lp_with_sigmoid = bound_lp_with_sigmoid

        self.lambda_cs = lambda_cs
        self.lambda_sg = lambda_sg
        self.lambda_lp = lambda_lp
        self.lr = lr
        self.weight_decay = weight_decay
        self.use_adamw = use_adamw
        self.steps_per_epoch = steps_per_epoch

        self.num_cs_classes = num_cs_classes
        self.num_sg_classes = num_sg_classes
        self.num_lp_outputs = num_lp_outputs
        self.gemd_mu = float(gemd_mu)
        if self.gemd_mu < 0:
            raise ValueError(f"gemd_mu must be >= 0, got {self.gemd_mu}")

        if gemd_distance_matrix_path:
            gemd_matrix = load_gemd_distance_matrix(
                gemd_distance_matrix_path,
                num_sg_classes=num_sg_classes,
            )
            self.register_buffer("gemd_distance_matrix", gemd_matrix)
        else:
            self.gemd_distance_matrix = None

        if self.gemd_mu > 0.0 and self.gemd_distance_matrix is None:
            raise ValueError(
                "gemd_mu > 0 requires model.loss.gemd_distance_matrix_path to be set."
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        cs_logits = self.cs_head(feats)
        sg_logits = self.sg_head(feats)
        lp = self.lp_head(feats)
        if self.bound_lp_with_sigmoid:
            lp = torch.sigmoid(lp) * (self.lp_max - self.lp_min) + self.lp_min
        return {"features": feats, "cs_logits": cs_logits, "sg_logits": sg_logits, "lp": lp}

    @staticmethod
    def _to_index(y: torch.Tensor, num_classes: int) -> torch.Tensor:
        if y.dim() > 1 and y.size(-1) > 1:
            idx = y.argmax(dim=-1)
        else:
            idx = y.long()
        with torch.no_grad():
            if idx.numel() > 0:
                idx = idx.clamp(min=0, max=num_classes - 1)
        return idx

    def _extract_batch(self, batch: BatchType) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if isinstance(batch, (list, tuple)):
            assert len(batch) >= 3, "Expected at least (x, cs, sg) in the batch tuple."
            if len(batch) >= 4:
                x, y_cs, y_sg, y_lp = batch[:4]
            else:
                x, y_cs, y_sg = batch[:3]
                y_lp = None
        elif isinstance(batch, dict):
            x = batch.get("x", batch.get("xrd", batch.get("signal")))
            if x is None:
                raise KeyError("Batch dict must contain 'x' or 'xrd' or 'signal'.")
            y_cs = batch.get("cs")
            y_sg = batch.get("sg")
            y_lp = batch.get("lattice_params", batch.get("lp"))
            if y_cs is None or y_sg is None:
                raise KeyError("Batch dict must contain 'cs' and 'sg'. 'lattice_params' (or 'lp') is optional.")
        else:
            raise TypeError("Unsupported batch type. Use Tuple or Dict.")
        return x, y_cs, y_sg, y_lp

    def _compute_losses_and_metrics(
        self, preds: Dict[str, torch.Tensor], y_cs: torch.Tensor, y_sg: torch.Tensor, y_lp: Optional[torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        cs_logits = preds["cs_logits"]
        sg_logits = preds["sg_logits"]
        lp_pred = preds["lp"]
        y_cs_idx = self._to_index(y_cs, self.num_cs_classes)
        y_sg_idx = self._to_index(y_sg, self.num_sg_classes)
        if y_lp is not None:
            y_lp = y_lp.float()

        loss_cs = self.ce(cs_logits, y_cs_idx)
        loss_sg = self.ce(sg_logits, y_sg_idx)
        loss_lp = self.mse(lp_pred, y_lp) if y_lp is not None else torch.tensor(0.0, device=cs_logits.device)
        loss_gemd = torch.tensor(0.0, device=cs_logits.device)
        if self.gemd_mu > 0.0:
            if self.gemd_distance_matrix is None:
                raise RuntimeError("gemd_mu > 0 but no GEMD distance matrix is loaded.")
            y_sg_one_hot = F.one_hot(y_sg_idx, num_classes=self.num_sg_classes).float()
            sg_probs = torch.softmax(sg_logits, dim=-1)
            y_dist = torch.einsum("bi,ij->bj", y_sg_one_hot, self.gemd_distance_matrix)
            loss_gemd = torch.einsum("bj,bj->b", y_dist, sg_probs).mean()

        loss_sg_total = loss_sg + self.gemd_mu * loss_gemd
        total_loss = (
            self.lambda_cs * loss_cs
            + self.lambda_sg * loss_sg_total
            + self.lambda_lp * loss_lp
        )

        with torch.no_grad():
            cs_acc = (cs_logits.argmax(dim=1) == y_cs_idx).float().mean()
            sg_acc = (sg_logits.argmax(dim=1) == y_sg_idx).float().mean()
            if y_lp is not None:
                lp_mae = (lp_pred - y_lp).abs().mean()
                lp_mse = F.mse_loss(lp_pred, y_lp)
            else:
                lp_mae = None
                lp_mse = None

        return {
            "loss_total": total_loss,
            "loss_cs": loss_cs,
            "loss_sg": loss_sg,
            "loss_sg_total": loss_sg_total,
            "loss_gemd": loss_gemd,
            "loss_lp": loss_lp,
            "cs_acc": cs_acc,
            "sg_acc": sg_acc,
            "lp_mae": lp_mae,
            "lp_mse": lp_mse,
        }

    def training_step(self, batch: BatchType, batch_idx: int) -> torch.Tensor:
        x, y_cs, y_sg, y_lp = self._extract_batch(batch)
        preds = self(x)
        out = self._compute_losses_and_metrics(preds, y_cs, y_sg, y_lp)
        self.log("train/loss", out["loss_total"], prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/loss_cs", out["loss_cs"], on_step=True, on_epoch=True)
        self.log("train/loss_sg", out["loss_sg"], on_step=True, on_epoch=True)
        self.log("train/loss_sg_total", out["loss_sg_total"], on_step=True, on_epoch=True)
        self.log("train/loss_gemd", out["loss_gemd"], on_step=True, on_epoch=True)
        self.log("train/loss_lp", out["loss_lp"], on_step=True, on_epoch=True)
        self.log("train/cs_acc", out["cs_acc"], prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/sg_acc", out["sg_acc"], on_step=True, on_epoch=True)
        if out.get("lp_mae") is not None:
            self.log("train/lp_mae", out["lp_mae"], on_step=True, on_epoch=True)
        if out.get("lp_mse") is not None:
            self.log("train/lp_mse", out["lp_mse"], on_step=True, on_epoch=True)
        return out["loss_total"]

    def validation_step(self, batch: BatchType, batch_idx: int, dataloader_idx: Optional[int] = None) -> None:
        x, y_cs, y_sg, y_lp = self._extract_batch(batch)
        preds = self(x)
        out = self._compute_losses_and_metrics(preds, y_cs, y_sg, y_lp)
        prefix = "val" if (dataloader_idx is None or dataloader_idx == 0) else "val_rruff"
        self.log(f"{prefix}/loss", out["loss_total"], prog_bar=True, on_epoch=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_cs", out["loss_cs"], on_epoch=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_sg", out["loss_sg"], on_epoch=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_sg_total", out["loss_sg_total"], on_epoch=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_gemd", out["loss_gemd"], on_epoch=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_lp", out["loss_lp"], on_epoch=True, add_dataloader_idx=False)
        self.log(f"{prefix}/cs_acc", out["cs_acc"], prog_bar=True, on_epoch=True, add_dataloader_idx=False)
        self.log(f"{prefix}/sg_acc", out["sg_acc"], on_epoch=True, add_dataloader_idx=False)
        if out.get("lp_mae") is not None:
            self.log(f"{prefix}/lp_mae", out["lp_mae"], on_epoch=True, add_dataloader_idx=False)
        if out.get("lp_mse") is not None:
            self.log(f"{prefix}/lp_mse", out["lp_mse"], on_epoch=True, add_dataloader_idx=False)

    def test_step(self, batch: BatchType, batch_idx: int) -> None:
        x, y_cs, y_sg, y_lp = self._extract_batch(batch)
        preds = self(x)
        out = self._compute_losses_and_metrics(preds, y_cs, y_sg, y_lp)
        self.log("test/loss", out["loss_total"], prog_bar=True, on_epoch=True)
        self.log("test/loss_cs", out["loss_cs"], on_epoch=True)
        self.log("test/loss_sg", out["loss_sg"], on_epoch=True)
        self.log("test/loss_sg_total", out["loss_sg_total"], on_epoch=True)
        self.log("test/loss_gemd", out["loss_gemd"], on_epoch=True)
        self.log("test/loss_lp", out["loss_lp"], on_epoch=True)
        self.log("test/cs_acc", out["cs_acc"], prog_bar=True, on_epoch=True)
        self.log("test/sg_acc", out["sg_acc"], on_epoch=True)
        if out.get("lp_mae") is not None:
            self.log("test/lp_mae", out["lp_mae"], on_epoch=True)
        if out.get("lp_mse") is not None:
            self.log("test/lp_mse", out["lp_mse"], on_epoch=True)

    def configure_optimizers(self):
        params = self.parameters()
        if self.use_adamw:
            optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        else:
            optimizer = torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)

        step_size_up = int(6 * self.steps_per_epoch)

        scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=self.lr * 0.1,
            max_lr=self.lr,
            step_size_up=step_size_up,
            cycle_momentum=False,
            mode="triangular2",
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # per-batch stepping, identical to OG
                "name": "cyclic_lr",
            },
        }
