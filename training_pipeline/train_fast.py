#!/usr/bin/env python3
"""
High-throughput AlphaDiffract training script optimized for A800-80GB + /dev/shm shards.

Faithfully reproduces the paper's exact architecture, loss (CE + CE + GEMD mu=1 + MSE),
optimizer (AdamW lr=2e-4, wd=0.01), scheduler (CyclicLR triangular2, 6-epoch half-cycles),
batch_size=64, 15 epochs, and dynamic Poisson+Gaussian noise augmentation — while moving
noise augmentation to GPU and reading uint16 memmap shards directly from /dev/shm so a
single A800 runs with only 1 CPU worker and zero disk I/O bottleneck.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import AlphaDiffractMultiscaleLightning


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def gpu_noise_and_standardize(x_u16: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
    """Exact GPU-vectorized version of paper Eq. 4-6 + [0, 100] standardization."""
    x = x_u16.float().mul_(1.0 / 65535.0)
    if add_noise:
        bsz = x.shape[0]
        dev = x.device
        dp_max = x.amax(dim=1, keepdim=True)
        valid = dp_max > 0
        safe_max = dp_max.clamp(min=1e-12)

        # 1. Poisson step: lambda ~ U(1, 100)
        lam = torch.empty((bsz, 1), device=dev).uniform_(1.0, 100.0)
        rate = (x.clamp(min=0.0) / safe_max) * lam
        x_pois = torch.poisson(rate) * (safe_max / lam)

        # 2. Gaussian step on [0, 1] normalized intensity: sigma ~ U(0.001, 0.1)
        p_min = x_pois.amin(dim=1, keepdim=True)
        p_max = x_pois.amax(dim=1, keepdim=True)
        denom = p_max - p_min
        safe_denom = denom.clamp(min=1e-12)
        norm = torch.where(denom > 0, (x_pois - p_min) / safe_denom, torch.zeros_like(x_pois))

        sigma = torch.empty((bsz, 1), device=dev).uniform_(0.001, 0.1)
        x_gauss = norm + torch.randn_like(norm) * sigma

        # 3. Renormalize back to Poisson range & clamp >= 0
        g_min = x_gauss.amin(dim=1, keepdim=True)
        g_max = x_gauss.amax(dim=1, keepdim=True)
        g_denom = g_max - g_min
        safe_g_denom = g_denom.clamp(min=1e-12)
        norm2 = torch.where(g_denom > 0, (x_gauss - g_min) / safe_g_denom, torch.zeros_like(x_gauss))
        x_noisy = (norm2 * denom + p_min).clamp(min=0.0)
        x = torch.where(valid, x_noisy, x.clamp(min=0.0))

    # Standardize per-sample to [0, 100]
    xmin = x.amin(dim=1, keepdim=True)
    xmax = x.amax(dim=1, keepdim=True)
    xdenom = xmax - xmin
    x = torch.where(xdenom > 0, (x - xmin) / xdenom.clamp(min=1e-12) * 100.0, torch.zeros_like(x))
    return x


class ShardedMemmapStore:
    """Loads read-only uint16 memmaps for all shards and builds compact train/val tables."""

    def __init__(self, shard_dir: Path, manifest_path: Path):
        with open(manifest_path, "r") as f:
            man = json.load(f)
        train_set = set(man["train_ids"])
        val_set = set(man["val_ids"])

        self.mmaps = []
        tr_s, tr_r, tr_cs, tr_sg, tr_lp, tr_src = [], [], [], [], [], []
        va_s, va_r, va_cs, va_sg, va_lp, va_src = [], [], [], [], [], []

        for s_idx, s_info in enumerate(man["shards"]):
            name = s_info["name"]
            bin_path = shard_dir / f"{name}.bin"
            meta_path = shard_dir / f"{name}_meta.npz"
            if not bin_path.is_file() or not meta_path.is_file():
                raise FileNotFoundError(f"Missing shard files: {bin_path} / {meta_path}")
            meta = np.load(meta_path, allow_pickle=False)
            n_pat = int(meta["n_patterns"])
            mm = np.memmap(bin_path, dtype=np.uint16, mode="r", shape=(n_pat, 8192))
            self.mmaps.append(mm)

            mids = meta["material_ids"]
            srcs = meta["source"]
            cs_arr = meta["cs"]
            sg_arr = meta["sg"]
            lp_arr = meta["lp"]
            p2s = meta["pattern_to_struct"]

            # Vectorized split mask at structure level -> pattern level
            is_tr_struct = np.array([m in train_set for m in mids], dtype=bool)
            is_va_struct = np.array([m in val_set for m in mids], dtype=bool)

            tr_mask = is_tr_struct[p2s]
            va_mask = is_va_struct[p2s]

            if tr_mask.any():
                rows = np.nonzero(tr_mask)[0].astype(np.int32)
                st = p2s[rows]
                tr_s.append(np.full(len(rows), s_idx, dtype=np.int16))
                tr_r.append(rows)
                tr_cs.append(cs_arr[st])
                tr_sg.append(sg_arr[st])
                tr_lp.append(lp_arr[st])
                tr_src.append(srcs[st])

            if va_mask.any():
                rows = np.nonzero(va_mask)[0].astype(np.int32)
                st = p2s[rows]
                va_s.append(np.full(len(rows), s_idx, dtype=np.int16))
                va_r.append(rows)
                va_cs.append(cs_arr[st])
                va_sg.append(sg_arr[st])
                va_lp.append(lp_arr[st])
                va_src.append(srcs[st])

        self.train = {
            "shard": np.concatenate(tr_s),
            "row": np.concatenate(tr_r),
            "cs": np.concatenate(tr_cs),
            "sg": np.concatenate(tr_sg),
            "lp": np.concatenate(tr_lp, axis=0),
            "src": np.concatenate(tr_src),
        }
        self.val = {
            "shard": np.concatenate(va_s),
            "row": np.concatenate(va_r),
            "cs": np.concatenate(va_cs),
            "sg": np.concatenate(va_sg),
            "lp": np.concatenate(va_lp, axis=0),
            "src": np.concatenate(va_src),
        }

    def fetch_batch(self, split_dict, indices: np.ndarray):
        s_ids = split_dict["shard"][indices]
        r_ids = split_dict["row"][indices]
        bsz = len(indices)
        x_np = np.empty((bsz, 8192), dtype=np.uint16)
        # Group by shard for contiguous fast fancy indexing
        for s_id in np.unique(s_ids):
            pos = np.nonzero(s_ids == s_id)[0]
            x_np[pos] = self.mmaps[int(s_id)][r_ids[pos]]
        return (
            torch.from_numpy(x_np),
            torch.from_numpy(split_dict["cs"][indices].astype(np.int64)),
            torch.from_numpy(split_dict["sg"][indices].astype(np.int64)),
            torch.from_numpy(split_dict["lp"][indices].astype(np.float32)),
            torch.from_numpy(split_dict["src"][indices].astype(np.int64)),
        )


class PrebuiltBatchStream(IterableDataset):
    """Yields pre-collated batches from an ordered index array with minimal CPU overhead."""

    def __init__(self, store: ShardedMemmapStore, split: str, order: np.ndarray, batch_size: int):
        self.store = store
        self.split_dict = store.train if split == "train" else store.val
        self.order = order
        self.batch_size = batch_size

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        n = len(self.order)
        bs = self.batch_size
        n_batches = (n + bs - 1) // bs
        if wi is None:
            b_start, b_step = 0, 1
        else:
            b_start, b_step = wi.id, wi.num_workers
        for b in range(b_start, n_batches, b_step):
            idx = self.order[b * bs : min((b + 1) * bs, n)]
            yield self.store.fetch_batch(self.split_dict, idx)


def make_epoch_order(train_dict, seed: int, epoch: int, cod_weight: float) -> np.ndarray:
    """Build shuffled training indices for one epoch, optionally upsampling COD (src==1)."""
    rng = np.random.default_rng(seed * 1000 + epoch)
    mp_idx = np.nonzero(train_dict["src"] == 0)[0]
    cod_idx = np.nonzero(train_dict["src"] == 1)[0]

    parts = [mp_idx]
    if len(cod_idx) > 0 and cod_weight > 0:
        n_cod_target = int(round(len(cod_idx) * cod_weight))
        full_reps = n_cod_target // len(cod_idx)
        rem = n_cod_target % len(cod_idx)
        for _ in range(full_reps):
            parts.append(cod_idx)
        if rem > 0:
            parts.append(rng.choice(cod_idx, size=rem, replace=False))
    order = np.concatenate(parts)
    rng.shuffle(order)
    return order


@torch.no_grad()
def evaluate_sim(model, store: ShardedMemmapStore, batch_size: int, device, add_noise: bool, eval_seed: int, max_val_batches: int = 0):
    model.eval()
    n_val = len(store.val["cs"])
    order = np.arange(n_val, dtype=np.int64)
    if max_val_batches > 0 and n_val > max_val_batches * batch_size:
        rng = np.random.default_rng(eval_seed)
        order = rng.choice(n_val, size=max_val_batches * batch_size, replace=False)

    ds = PrebuiltBatchStream(store, "val", order, batch_size)
    loader = DataLoader(ds, batch_size=None, num_workers=1, pin_memory=True)

    # Save/restore RNG for deterministic validation noise
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(eval_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(eval_seed)

    tot_loss = tot_cs_loss = tot_sg_loss = tot_gemd = tot_lp_loss = 0.0
    cs_ok = sg_ok = 0
    lp_len_ae = lp_ang_ae = 0.0
    n_tot = 0
    # Per-source counters: 0=MP, 1=COD
    src_cs_ok = [0, 0]
    src_sg_ok = [0, 0]
    src_n = [0, 0]

    for x_u16, y_cs, y_sg, y_lp, src in loader:
        x_u16 = x_u16.to(device, non_blocking=True)
        y_cs = y_cs.to(device, non_blocking=True)
        y_sg = y_sg.to(device, non_blocking=True)
        y_lp = y_lp.to(device, non_blocking=True)
        src = src.to(device, non_blocking=True)

        x = gpu_noise_and_standardize(x_u16, add_noise=add_noise)
        preds = model(x)
        out = model._compute_losses_and_metrics(preds, y_cs, y_sg, y_lp)

        bs = x.shape[0]
        n_tot += bs
        tot_loss += out["loss_total"].item() * bs
        tot_cs_loss += out["loss_cs"].item() * bs
        tot_sg_loss += out["loss_sg"].item() * bs
        tot_gemd += out["loss_gemd"].item() * bs
        tot_lp_loss += out["loss_lp"].item() * bs

        cs_match = preds["cs_logits"].argmax(dim=1) == y_cs
        sg_match = preds["sg_logits"].argmax(dim=1) == y_sg
        cs_ok += int(cs_match.sum().item())
        sg_ok += int(sg_match.sum().item())

        ae = (preds["lp"] - y_lp).abs()
        lp_len_ae += float(ae[:, :3].mean(dim=1).sum().item())
        lp_ang_ae += float(ae[:, 3:].mean(dim=1).sum().item())

        for s in (0, 1):
            m = src == s
            cnt = int(m.sum().item())
            if cnt > 0:
                src_n[s] += cnt
                src_cs_ok[s] += int(cs_match[m].sum().item())
                src_sg_ok[s] += int(sg_match[m].sum().item())

    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)

    res = {
        "loss": tot_loss / n_tot,
        "loss_cs": tot_cs_loss / n_tot,
        "loss_sg": tot_sg_loss / n_tot,
        "loss_gemd": tot_gemd / n_tot,
        "loss_lp": tot_lp_loss / n_tot,
        "cs_acc": cs_ok / n_tot,
        "sg_acc": sg_ok / n_tot,
        "lp_len_mae": lp_len_ae / n_tot,
        "lp_ang_mae": lp_ang_ae / n_tot,
        "lp_mae": 0.5 * (lp_len_ae + lp_ang_ae) / n_tot,
        "n": n_tot,
    }
    if src_n[0] > 0:
        res["mp_cs_acc"] = src_cs_ok[0] / src_n[0]
        res["mp_sg_acc"] = src_sg_ok[0] / src_n[0]
    if src_n[1] > 0:
        res["cod_cs_acc"] = src_cs_ok[1] / src_n[1]
        res["cod_sg_acc"] = src_sg_ok[1] / src_n[1]
    return res


@torch.no_grad()
def evaluate_rruff(model, rruff_path: Path, device):
    if not rruff_path or not rruff_path.is_file():
        return None
    model.eval()
    d = np.load(rruff_path, allow_pickle=False)
    x = torch.from_numpy(d["x"].astype(np.float32)).to(device)
    y_cs = torch.from_numpy(d["cs"].astype(np.int64)).to(device)
    y_sg = torch.from_numpy(d["sg"].astype(np.int64)).to(device)
    # Standardize [0, 100] (no synthetic noise on experimental data)
    x = x.clamp(min=0.0)
    xmin = x.amin(dim=1, keepdim=True)
    xmax = x.amax(dim=1, keepdim=True)
    denom = xmax - xmin
    x = torch.where(denom > 0, (x - xmin) / denom.clamp(min=1e-12) * 100.0, torch.zeros_like(x))

    cs_preds, sg_preds, lp_preds = [], [], []
    for i in range(0, len(x), 128):
        out = model(x[i : i + 128])
        cs_preds.append(out["cs_logits"].argmax(dim=1))
        sg_preds.append(out["sg_logits"].argmax(dim=1))
        lp_preds.append(out["lp"])
    cs_pred = torch.cat(cs_preds)
    sg_pred = torch.cat(sg_preds)
    lp_pred = torch.cat(lp_preds)

    res = {
        "rruff_cs_acc": float((cs_pred == y_cs).float().mean().item()),
        "rruff_sg_acc": float((sg_pred == y_sg).float().mean().item()),
        "rruff_n": int(len(x)),
    }
    if "lp_mask" in d and "lp" in d:
        mask = torch.from_numpy(d["lp_mask"].astype(bool)).to(device)
        if mask.any():
            y_lp = torch.from_numpy(d["lp"].astype(np.float32)).to(device)
            ae = (lp_pred[mask] - y_lp[mask]).abs()
            res["rruff_lp_len_mae"] = float(ae[:, :3].mean().item())
            res["rruff_lp_ang_mae"] = float(ae[:, 3:].mean().item())
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard-dir", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--maxsub", required=True)
    p.add_argument("--rruff-npz", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--hdfs-ckpt-dir", default="")
    p.add_argument("--member-id", type=int, default=0)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--cod-weight", type=float, default=2.0, help="Upsampling factor for COD structures")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--val-noise", action="store_true", default=True)
    p.add_argument("--no-val-noise", dest="val_noise", action="store_false")
    p.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile")
    p.add_argument("--max-val-batches", type=int, default=0, help="0=full val set")
    p.add_argument("--init-weights", default="", help="Optional pretrained checkpoint .pt to initialize model weights for fine-tuning (starts from epoch 0)")
    p.add_argument("--resume", default="", help="Optional training checkpoint .pt to resume full optimizer/scheduler state from")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[TRAIN member={args.member_id} seed={args.seed}] Loading memmap shards from {args.shard_dir}...", flush=True)
    store = ShardedMemmapStore(Path(args.shard_dir), Path(args.manifest))
    n_mp_tr = int((store.train["src"] == 0).sum())
    n_cod_tr = int((store.train["src"] == 1).sum())
    n_tr_eff = len(make_epoch_order(store.train, args.seed, 0, args.cod_weight))
    steps_per_epoch = math.ceil(n_tr_eff / args.batch_size)
    print(
        f"[TRAIN] Train patterns: MP={n_mp_tr:,} COD={n_cod_tr:,} | effective/epoch={n_tr_eff:,} "
        f"(cod_weight={args.cod_weight}) | steps/epoch={steps_per_epoch:,} | Val patterns={len(store.val['cs']):,}",
        flush=True,
    )

    model = AlphaDiffractMultiscaleLightning(
        dim_in=8192,
        channels=(80, 80, 80),
        kernel_sizes=(100, 50, 25),
        strides=(5, 5, 5),
        dropout_rate=0.3,
        ramped_dropout_rate=False,
        block_type="convnext",
        pooling_type="average",
        final_pool=True,
        use_batchnorm=False,
        activation=nn.GELU,
        output_type="flatten",
        layer_scale_init_value=0.0,
        drop_path_rate=0.3,
        head_dropout=0.5,
        cs_hidden=(2300, 1150),
        sg_hidden=(2300, 1150),
        lp_hidden=(512, 256),
        num_cs_classes=7,
        num_sg_classes=230,
        num_lp_outputs=6,
        lp_bounds_min=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        lp_bounds_max=(500.0, 500.0, 500.0, 180.0, 180.0, 180.0),
        bound_lp_with_sigmoid=True,
        lambda_cs=1.0,
        lambda_sg=1.0,
        lambda_lp=1.0,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_adamw=True,
        steps_per_epoch=steps_per_epoch,
        gemd_mu=1.0,
        gemd_distance_matrix_path=args.maxsub,
    ).to(device)

    raw_model = model
    if args.compile:
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        optimizer,
        base_lr=args.lr * 0.1,
        max_lr=args.lr,
        step_size_up=int(6 * steps_per_epoch),
        cycle_momentum=False,
        mode="triangular2",
    )

    start_epoch = 0
    best_val_loss = float("inf")
    global_step = 0

    if args.init_weights and Path(args.init_weights).is_file():
        ck = torch.load(args.init_weights, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
        print(f"[TRAIN] Initialized model weights from {args.init_weights} for fine-tuning (epoch=0)", flush=True)
    elif args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck and "scheduler_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
            scheduler.load_state_dict(ck["scheduler_state_dict"])
            start_epoch = int(ck["epoch"]) + 1
            best_val_loss = float(ck.get("best_val_loss", float("inf")))
            global_step = int(ck.get("global_step", 0))
            print(f"[TRAIN] Resumed from {args.resume} at epoch={start_epoch}, best_val_loss={best_val_loss:.4f}", flush=True)
        else:
            print(f"[TRAIN] Loaded weights-only checkpoint {args.resume} (no optimizer state; starting from epoch=0)", flush=True)

    rruff_path = Path(args.rruff_npz) if args.rruff_npz else None
    metrics_log = out_dir / "metrics.jsonl"
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        t_ep = time.time()
        order = make_epoch_order(store.train, args.seed, epoch, args.cod_weight)
        ds = PrebuiltBatchStream(store, "train", order, args.batch_size)
        loader = DataLoader(ds, batch_size=None, num_workers=args.num_workers, pin_memory=True)

        model.train()
        run_loss = 0.0
        run_samples = 0
        half_step = steps_per_epoch // 2
        did_half_val = False

        for step_in_ep, (x_u16, y_cs, y_sg, y_lp, _src) in enumerate(loader, start=1):
            x_u16 = x_u16.to(device, non_blocking=True)
            y_cs = y_cs.to(device, non_blocking=True)
            y_sg = y_sg.to(device, non_blocking=True)
            y_lp = y_lp.to(device, non_blocking=True)

            x = gpu_noise_and_standardize(x_u16, add_noise=True)
            optimizer.zero_grad(set_to_none=True)

            if args.bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    preds = model(x)
                    out = raw_model._compute_losses_and_metrics(preds, y_cs, y_sg, y_lp)
                    loss = out["loss_total"]
            else:
                preds = model(x)
                out = raw_model._compute_losses_and_metrics(preds, y_cs, y_sg, y_lp)
                loss = out["loss_total"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            bs = x.shape[0]
            run_loss += float(loss.item()) * bs
            run_samples += bs
            global_step += 1

            if step_in_ep % 2000 == 0 or step_in_ep == steps_per_epoch:
                dt = time.time() - t_ep
                sps = run_samples / max(dt, 1e-6)
                lr_cur = scheduler.get_last_lr()[0]
                print(
                    f"[m{args.member_id:02d} ep {epoch:02d} {step_in_ep:6d}/{steps_per_epoch}] "
                    f"loss={run_loss/run_samples:.4f} lr={lr_cur:.2e} sps={sps:.0f}",
                    flush=True,
                )

            if (not did_half_val) and step_in_ep >= half_step and half_step > 500:
                did_half_val = True
                val_m = evaluate_sim(
                    raw_model, store, max(args.batch_size * 4, 256), device, args.val_noise, eval_seed=42, max_val_batches=args.max_val_batches
                )
                rr_m = evaluate_rruff(raw_model, rruff_path, device)
                rec = {"epoch": epoch + 0.5, "global_step": global_step, "val": val_m, "rruff": rr_m}
                with open(metrics_log, "a") as mf:
                    mf.write(json.dumps(rec) + "\n")
                print(
                    f"[m{args.member_id:02d} VAL ep {epoch+0.5:.1f}] loss={val_m['loss']:.4f} "
                    f"cs={val_m['cs_acc']*100:.2f}% sg={val_m['sg_acc']*100:.2f}% "
                    f"lp_len={val_m['lp_len_mae']:.2f} lp_ang={val_m['lp_ang_mae']:.2f} "
                    f"rruff={rr_m}",
                    flush=True,
                )
                if val_m["loss"] < best_val_loss:
                    best_val_loss = val_m["loss"]
                    torch.save(
                        {
                            "member_id": args.member_id,
                            "seed": args.seed,
                            "epoch": epoch + 0.5,
                            "global_step": global_step,
                            "best_val_loss": best_val_loss,
                            "val_metrics": val_m,
                            "rruff_metrics": rr_m,
                            "model_state_dict": raw_model.state_dict(),
                        },
                        best_path,
                    )
                model.train()

        # End-of-epoch full validation + checkpoint
        val_m = evaluate_sim(
            raw_model, store, max(args.batch_size * 4, 256), device, args.val_noise, eval_seed=42, max_val_batches=args.max_val_batches
        )
        rr_m = evaluate_rruff(raw_model, rruff_path, device)
        ep_time = time.time() - t_ep
        rec = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": run_loss / max(run_samples, 1),
            "epoch_sec": ep_time,
            "sps": run_samples / max(ep_time, 1e-6),
            "val": val_m,
            "rruff": rr_m,
        }
        with open(metrics_log, "a") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(
            f"[m{args.member_id:02d} END ep {epoch+1:02d}/{args.epochs}] "
            f"tr_loss={rec['train_loss']:.4f} val_loss={val_m['loss']:.4f} "
            f"val_cs={val_m['cs_acc']*100:.2f}% val_sg={val_m['sg_acc']*100:.2f}% "
            f"mp_sg={val_m.get('mp_sg_acc',0)*100:.2f}% cod_sg={val_m.get('cod_sg_acc',0)*100:.2f}% "
            f"sps={rec['sps']:.0f} ep_min={ep_time/60:.1f} rruff={rr_m}",
            flush=True,
        )

        ckpt_obj = {
            "member_id": args.member_id,
            "seed": args.seed,
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": min(best_val_loss, val_m["loss"]),
            "val_metrics": val_m,
            "rruff_metrics": rr_m,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        torch.save(ckpt_obj, last_path)
        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            torch.save(
                {
                    "member_id": args.member_id,
                    "seed": args.seed,
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_val_loss": best_val_loss,
                    "val_metrics": val_m,
                    "rruff_metrics": rr_m,
                    "model_state_dict": raw_model.state_dict(),
                },
                best_path,
            )

    # Backup final checkpoints to HDFS if configured
    if args.hdfs_ckpt_dir:
        hdfs_bin = os.environ.get("HDFS_BIN", "hdfs")
        dst = args.hdfs_ckpt_dir.rstrip("/") + f"/member_{args.member_id:02d}"
        subprocess.run([hdfs_bin, "dfs", "-mkdir", "-p", dst], check=False)
        subprocess.run([hdfs_bin, "dfs", "-put", "-f", str(best_path), str(last_path), str(metrics_log), dst + "/"], check=False)

    print(f"[m{args.member_id:02d}] DONE in {(time.time()-t_start)/3600:.2f}h | best_val_loss={best_val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
