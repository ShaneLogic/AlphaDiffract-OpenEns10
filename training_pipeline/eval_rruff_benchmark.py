#!/usr/bin/env python3
"""
Head-to-Head RRUFF Full + Unique Benchmark Evaluator:
  Our AlphaDiffract Ensemble (M members) vs Official HuggingFace OpenAlphaDiffract (Single Model).

Features:
  - Pure-Python .safetensors reader (zero external pip dependencies beyond numpy + torch).
  - Isolated import of official HF model.py (avoids module clash with src/model.py).
  - Identical [0, 100] preprocessing & Paper Table 6 symmetry-constrained lattice refinement.
  - Multi-cohort evaluation: Full (1,309), Unique vs Train MP+COD, In-Train Overlap,
    COD-Only Added Overlap, Unique vs Train MP, Unique vs Full Pool, Tight Unique (2%/1.5deg),
    True Experimental Single-Phase (Full & Unique).
  - Reports CS/SG Top-1, SG Top-3/Top-5, 95% bootstrap CIs, per-crystal-system breakdown,
    k=1..M ensemble scaling curve, Raw & Symmetry-Refined LP Length/Angle MAE, and paired
    McNemar exact/chi2 significance tests vs HF OpenAlphaDiffract.
"""
import argparse
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import AlphaDiffractMultiscaleLightning

CS_NAMES = ["Triclinic", "Monoclinic", "Orthorhombic", "Tetragonal", "Trigonal", "Hexagonal", "Cubic"]

DEFAULT_COHORTS = [
    ("full", "RRUFF Full (All)"),
    ("unique_vs_train_all", "RRUFF Unique (vs Train MP+COD, 3%/2°)"),
    ("in_train_any", "RRUFF In-Train Overlap (MP or COD)"),
    ("in_train_cod_only", "RRUFF COD-Only Overlap (Not in MP Train)"),
    ("unique_vs_train_mp", "RRUFF Unique (vs Train MP-Only)"),
    ("unique_vs_pool_all", "RRUFF Unique (vs Full MP+COD Pool)"),
    ("unique_tight_vs_train_all", "RRUFF Unique Tight (vs Train, 2%/1.5°)"),
    ("exp_single_phase", "RRUFF Measured Single-Phase (No Calc/Mix)"),
    ("exp_single_phase_unique_vs_train", "RRUFF Measured Single-Phase Unique"),
]


def load_safetensors_pure(path: Path) -> dict:
    """Read a .safetensors checkpoint into a PyTorch state_dict without requiring safetensors pkg."""
    dtype_map = {
        "F32": np.float32,
        "F64": np.float64,
        "F16": np.float16,
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "I8": np.int8,
        "U8": np.uint8,
        "BOOL": np.bool_,
    }
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        raw = f.read()
    sd = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dt = meta["dtype"]
        shape = tuple(meta["shape"])
        s, e = meta["data_offsets"]
        buf = memoryview(raw)[s:e]
        if dt == "BF16":
            arr_u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape).copy()
            sd[k] = torch.from_numpy(arr_u16).view(torch.bfloat16)
        else:
            arr = np.frombuffer(buf, dtype=dtype_map[dt]).reshape(shape).copy()
            sd[k] = torch.from_numpy(arr)
    return sd


def load_hf_openalphadiffract(hf_dir: Path, device: torch.device):
    """Load official HF linked-liszt/OpenAlphaDiffract model using its own model.py + safetensors."""
    model_py = hf_dir / "model.py"
    cfg_path = hf_dir / "config.json"
    maxsub_path = hf_dir / "maxsub.json"
    st_path = hf_dir / "model.safetensors"
    pt_path = hf_dir / "model.pt"

    spec = importlib.util.spec_from_file_location("hf_openalphadiffract_model", str(model_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = json.load(open(cfg_path))
    model = mod.AlphaDiffract(cfg, maxsub_path=str(maxsub_path) if maxsub_path.is_file() else None)
    if st_path.is_file():
        sd = load_safetensors_pure(st_path)
    elif pt_path.is_file():
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No model.safetensors or model.pt in {hf_dir}")
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    return model


def build_our_model(maxsub_path: str, ckpt_path: Path, device: torch.device):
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
        lr=2e-4,
        weight_decay=0.01,
        use_adamw=True,
        steps_per_epoch=1,
        gemd_mu=1.0,
        gemd_distance_matrix_path=maxsub_path,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    meta = {
        "ckpt": str(ckpt_path),
        "member_id": ck.get("member_id", None) if isinstance(ck, dict) else None,
        "seed": ck.get("seed", None) if isinstance(ck, dict) else None,
        "epoch": ck.get("epoch", None) if isinstance(ck, dict) else None,
        "best_val_loss": ck.get("best_val_loss", None) if isinstance(ck, dict) else None,
    }
    return model, meta


def symmetry_refine_lp(lp: np.ndarray, cs_pred: np.ndarray) -> np.ndarray:
    """Apply paper Table 6 symmetry-constrained refinement based on predicted CS (0..6)."""
    ref = lp.copy()
    for i, cs in enumerate(cs_pred):
        if cs == 6:  # Cubic
            m = ref[i, :3].mean()
            ref[i, :3] = m
            ref[i, 3:] = 90.0
        elif cs == 3:  # Tetragonal
            ref[i, 3:] = 90.0
            a, b, c = ref[i, 0], ref[i, 1], ref[i, 2]
            if abs(a - b) <= abs(b - c):
                m = 0.5 * (a + b)
                ref[i, 0] = ref[i, 1] = m
            else:
                m = 0.5 * (b + c)
                ref[i, 1] = ref[i, 2] = m
        elif cs == 2:  # Orthorhombic
            ref[i, 3:] = 90.0
        elif cs in (4, 5):  # Trigonal / Hexagonal
            ref[i, 4] = 90.0
            if abs(ref[i, 3] - 120.0) < abs(ref[i, 5] - 120.0):
                ref[i, 3] = 120.0
                ref[i, 5] = 90.0
                m = 0.5 * (ref[i, 1] + ref[i, 2])
                ref[i, 1] = ref[i, 2] = m
            else:
                ref[i, 3] = 90.0
                ref[i, 5] = 120.0
                m = 0.5 * (ref[i, 0] + ref[i, 1])
                ref[i, 0] = ref[i, 1] = m
        elif cs == 1:  # Monoclinic
            ang = ref[i, 3:]
            farthest = int(np.argmax(np.abs(ang - 90.0)))
            for j in range(3):
                if j != farthest:
                    ref[i, 3 + j] = 90.0
    return ref


@torch.no_grad()
def predict_models(models, x_tensor: torch.Tensor, device: torch.device, batch_size: int = 128):
    M = len(models)
    N = len(x_tensor)
    all_cs = np.zeros((M, N, 7), dtype=np.float32)
    all_sg = np.zeros((M, N, 230), dtype=np.float32)
    all_lp = np.zeros((M, N, 6), dtype=np.float32)
    for m_idx, m in enumerate(models):
        for i in range(0, N, batch_size):
            xb = x_tensor[i : i + batch_size].to(device)
            out = m(xb)
            all_cs[m_idx, i : i + len(xb)] = torch.softmax(out["cs_logits"], dim=-1).cpu().numpy()
            all_sg[m_idx, i : i + len(xb)] = torch.softmax(out["sg_logits"], dim=-1).cpu().numpy()
            all_lp[m_idx, i : i + len(xb)] = out["lp"].cpu().numpy()
    return all_cs, all_sg, all_lp


def bootstrap_ci(correct_bool: np.ndarray, n_boot: int = 1000, seed: int = 42):
    n = len(correct_bool)
    if n == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = correct_bool[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def mcnemar_test(ours_ok: np.ndarray, hf_ok: np.ndarray):
    """Exact binomial (for b+c<=50) or continuity-corrected chi2 two-sided McNemar test."""
    both_right = int((ours_ok & hf_ok).sum())
    only_ours = int((ours_ok & (~hf_ok)).sum())
    only_hf = int(((~ours_ok) & hf_ok).sum())
    both_wrong = int(((~ours_ok) & (~hf_ok)).sum())
    n_disc = only_ours + only_hf
    if n_disc == 0:
        pval = 1.0
    elif n_disc <= 50:
        k = min(only_ours, only_hf)
        # Two-sided exact binomial p-value: 2 * sum_{i=0..k} C(n, i) * 0.5^n
        s = sum(math.comb(n_disc, i) for i in range(k + 1))
        pval = min(1.0, 2.0 * s * (0.5 ** n_disc))
    else:
        chi2 = ((abs(only_ours - only_hf) - 1.0) ** 2) / n_disc
        pval = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "both_right": both_right,
        "only_ours_right": only_ours,
        "only_hf_right": only_hf,
        "both_wrong": both_wrong,
        "p_value": float(pval),
    }


def topk_acc(probs: np.ndarray, y_true: np.ndarray, k: int) -> float:
    if len(y_true) == 0:
        return 0.0
    topk_idx = np.argpartition(-probs, kth=k - 1, axis=1)[:, :k]
    hits = np.any(topk_idx == y_true[:, None], axis=1)
    return float(hits.mean())


def eval_probs_subset(cs_probs: np.ndarray, sg_probs: np.ndarray, lp_pred: np.ndarray,
                      y_cs: np.ndarray, y_sg: np.ndarray, y_lp: np.ndarray, lp_mask: np.ndarray,
                      n_boot: int = 1000):
    """Compute full metrics for a single prediction set (either HF single or averaged ensemble)."""
    N = len(y_cs)
    if N == 0:
        return {"n": 0}
    cs_pred = cs_probs.argmax(axis=-1)
    sg_pred = sg_probs.argmax(axis=-1)
    cs_ok = cs_pred == y_cs
    sg_ok = sg_pred == y_sg

    per_cs = {}
    for c_idx, cname in enumerate(CS_NAMES):
        cm = y_cs == c_idx
        cnt = int(cm.sum())
        if cnt > 0:
            per_cs[cname] = {
                "n": cnt,
                "cs_acc": float(cs_ok[cm].mean()),
                "sg_acc": float(sg_ok[cm].mean()),
            }

    out = {
        "n": int(N),
        "cs_acc": float(cs_ok.mean()),
        "cs_ci95": bootstrap_ci(cs_ok, n_boot=n_boot),
        "sg_acc": float(sg_ok.mean()),
        "sg_ci95": bootstrap_ci(sg_ok, n_boot=n_boot),
        "sg_top3_acc": topk_acc(sg_probs, y_sg, 3),
        "sg_top5_acc": topk_acc(sg_probs, y_sg, 5),
        "per_cs": per_cs,
    }
    if y_lp is not None and lp_mask is not None and lp_mask.any():
        ae = np.abs(lp_pred[lp_mask] - y_lp[lp_mask])
        ref_lp = symmetry_refine_lp(lp_pred[lp_mask], cs_pred[lp_mask])
        ae_ref = np.abs(ref_lp - y_lp[lp_mask])
        out["n_lp"] = int(lp_mask.sum())
        out["lp_len_mae"] = float(ae[:, :3].mean())
        out["lp_ang_mae"] = float(ae[:, 3:].mean())
        out["lp_combined_mae"] = float(ae.mean())
        out["refined_lp_len_mae"] = float(ae_ref[:, :3].mean())
        out["refined_lp_ang_mae"] = float(ae_ref[:, 3:].mean())
        out["refined_lp_combined_mae"] = float(ae_ref.mean())
    else:
        out["n_lp"] = 0
    return out, cs_ok, sg_ok


def evaluate_cohort(all_cs_ours, all_sg_ours, all_lp_ours,
                    hf_cs, hf_sg, hf_lp,
                    y_cs, y_sg, y_lp, lp_mask, mask: np.ndarray, n_boot: int = 1000):
    idx = np.nonzero(mask)[0]
    N = len(idx)
    if N == 0:
        return {"n": 0}

    y_cs_s = y_cs[idx]
    y_sg_s = y_sg[idx]
    y_lp_s = y_lp[idx] if y_lp is not None else None
    lp_m_s = lp_mask[idx] if lp_mask is not None else None

    M = all_cs_ours.shape[0]
    cs_m = all_cs_ours[:, idx, :]
    sg_m = all_sg_ours[:, idx, :]
    lp_m = all_lp_ours[:, idx, :]

    # Individual member stats
    ind_cs = [float((cs_m[m].argmax(-1) == y_cs_s).mean()) for m in range(M)]
    ind_sg = [float((sg_m[m].argmax(-1) == y_sg_s).mean()) for m in range(M)]
    ind_sg3 = [topk_acc(sg_m[m], y_sg_s, 3) for m in range(M)]
    ind_sg5 = [topk_acc(sg_m[m], y_sg_s, 5) for m in range(M)]

    # Scaling curve k=1..M
    curve = []
    for k in range(1, M + 1):
        c_p = cs_m[:k].mean(axis=0).argmax(-1)
        s_p = sg_m[:k].mean(axis=0).argmax(-1)
        curve.append({
            "k": k,
            "cs_acc": float((c_p == y_cs_s).mean()),
            "sg_acc": float((s_p == y_sg_s).mean()),
        })

    # Full M-model ensemble
    ens_res, ens_cs_ok, ens_sg_ok = eval_probs_subset(
        cs_m.mean(axis=0), sg_m.mean(axis=0), lp_m.mean(axis=0),
        y_cs_s, y_sg_s, y_lp_s, lp_m_s, n_boot=n_boot,
    )

    cohort_out = {
        "n": int(N),
        "n_lp": int(lp_m_s.sum()) if lp_m_s is not None else 0,
        "ours_n_models": int(M),
        "ours_single_avg": {
            "cs_acc_mean": float(np.mean(ind_cs)),
            "cs_acc_std": float(np.std(ind_cs)),
            "cs_acc_min": float(np.min(ind_cs)),
            "cs_acc_max": float(np.max(ind_cs)),
            "sg_acc_mean": float(np.mean(ind_sg)),
            "sg_acc_std": float(np.std(ind_sg)),
            "sg_acc_min": float(np.min(ind_sg)),
            "sg_acc_max": float(np.max(ind_sg)),
            "sg_top3_acc_mean": float(np.mean(ind_sg3)),
            "sg_top5_acc_mean": float(np.mean(ind_sg5)),
            "per_member_cs_acc": ind_cs,
            "per_member_sg_acc": ind_sg,
        },
        "ours_ensemble": ens_res,
        "scaling_curve": curve,
    }

    if hf_cs is not None:
        hf_res, hf_cs_ok, hf_sg_ok = eval_probs_subset(
            hf_cs[0, idx, :], hf_sg[0, idx, :], hf_lp[0, idx, :],
            y_cs_s, y_sg_s, y_lp_s, lp_m_s, n_boot=n_boot,
        )
        cohort_out["hf_open"] = hf_res
        delta = {
            "ens_minus_hf_cs": float(ens_res["cs_acc"] - hf_res["cs_acc"]),
            "ens_minus_hf_sg": float(ens_res["sg_acc"] - hf_res["sg_acc"]),
            "ens_minus_hf_sg_top3": float(ens_res["sg_top3_acc"] - hf_res["sg_top3_acc"]),
            "ens_minus_hf_sg_top5": float(ens_res["sg_top5_acc"] - hf_res["sg_top5_acc"]),
            "single_avg_minus_hf_cs": float(np.mean(ind_cs) - hf_res["cs_acc"]),
            "single_avg_minus_hf_sg": float(np.mean(ind_sg) - hf_res["sg_acc"]),
            "mcnemar_cs": mcnemar_test(ens_cs_ok, hf_cs_ok),
            "mcnemar_sg": mcnemar_test(ens_sg_ok, hf_sg_ok),
        }
        if ens_res.get("n_lp", 0) > 0 and hf_res.get("n_lp", 0) > 0:
            delta["ens_minus_hf_refined_lp_len"] = float(ens_res["refined_lp_len_mae"] - hf_res["refined_lp_len_mae"])
            delta["ens_minus_hf_refined_lp_ang"] = float(ens_res["refined_lp_ang_mae"] - hf_res["refined_lp_ang_mae"])
        cohort_out["head_to_head_vs_hf"] = delta

    return cohort_out


def format_markdown_report(report: dict) -> str:
    M = report["n_our_models"]
    has_hf = report.get("hf_dir") is not None
    lines = [
        f"# RRUFF Full + Unique & HF OpenAlphaDiffract Head-to-Head Benchmark ({M}-Model Ensemble)",
        "",
        f"- **RRUFF dataset**: `{report['rruff_npz']}` (N={report['rruff_n']})",
        f"- **Overlap masks**: `{report['rruff_masks']}`",
        f"- **Our models ({M})**: " + ", ".join(f"m{m['member_id']:02d}@ep{m['epoch']}" if m.get("member_id") is not None else Path(m["ckpt"]).parent.name for m in report["our_models_meta"]),
    ]
    if has_hf:
        lines.append(f"- **HF Baseline**: `linked-liszt/OpenAlphaDiffract` (`{report['hf_dir']}`)")
    lines.append("")

    if has_hf:
        lines.append("| Cohort | N | HF CS | HF SG | Ours Single Avg CS / SG | Ours {M}-Ens CS / SG | Δ vs HF (CS / SG) | McNemar p (CS / SG) | Refined LP MAE (HF vs Ours) |".format(M=M))
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        lines.append(f"| Cohort | N | Ours Single Avg CS / SG | Ours {M}-Ens CS / SG | Ours Refined LP MAE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")

    for key, label in DEFAULT_COHORTS:
        c = report["cohorts"].get(key)
        if not c or c.get("n", 0) == 0:
            continue
        oe = c["ours_ensemble"]
        os_ = c["ours_single_avg"]
        lp_ours = f"{oe['refined_lp_len_mae']:.2f}Å / {oe['refined_lp_ang_mae']:.2f}°" if oe.get("n_lp", 0) > 0 else "—"
        if has_hf and "hf_open" in c:
            hf = c["hf_open"]
            d = c["head_to_head_vs_hf"]
            lp_hf = f"{hf['refined_lp_len_mae']:.2f}Å / {hf['refined_lp_ang_mae']:.2f}°" if hf.get("n_lp", 0) > 0 else "—"
            p_cs = f"{d['mcnemar_cs']['p_value']:.2e}"
            p_sg = f"{d['mcnemar_sg']['p_value']:.2e}"
            lines.append(
                f"| **{label}** | {c['n']} | {hf['cs_acc']*100:.2f}% | {hf['sg_acc']*100:.2f}% | "
                f"{os_['cs_acc_mean']*100:.2f}% / {os_['sg_acc_mean']*100:.2f}% | "
                f"**{oe['cs_acc']*100:.2f}% / {oe['sg_acc']*100:.2f}%** | "
                f"**{d['ens_minus_hf_cs']*100:+.2f}% / {d['ens_minus_hf_sg']*100:+.2f}%** | "
                f"{p_cs} / {p_sg} | {lp_hf} vs **{lp_ours}** |"
            )
        else:
            lines.append(
                f"| **{label}** | {c['n']} | {os_['cs_acc_mean']*100:.2f}% / {os_['sg_acc_mean']*100:.2f}% | "
                f"**{oe['cs_acc']*100:.2f}% / {oe['sg_acc']*100:.2f}%** | {lp_ours} |"
            )

    # Scaling curve for full and unique_vs_train_all
    lines.append("")
    lines.append(f"## Ensemble Scaling Curve (k = 1..{M})")
    lines.append("")
    lines.append("| k | Full CS | Full SG | Unique (vs Train) CS | Unique (vs Train) SG |")
    lines.append("| :---: | :---: | :---: | :---: | :---: |")
    cf = report["cohorts"].get("full", {}).get("scaling_curve", [])
    cu = report["cohorts"].get("unique_vs_train_all", {}).get("scaling_curve", [])
    for idx in range(len(cf)):
        k = cf[idx]["k"]
        u_cs = f"{cu[idx]['cs_acc']*100:.2f}%" if idx < len(cu) else "—"
        u_sg = f"{cu[idx]['sg_acc']*100:.2f}%" if idx < len(cu) else "—"
        lines.append(f"| {k} | {cf[idx]['cs_acc']*100:.2f}% | {cf[idx]['sg_acc']*100:.2f}% | {u_cs} | {u_sg} |")

    return "\n".join(lines) + "\n"


def run_rruff_benchmark(ckpts, maxsub_path: str, rruff_npz: Path, masks_npz: Path = None,
                        hf_dir: Path = None, device: torch.device = None,
                        batch_size: int = 128, n_boot: int = 1000) -> dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(rruff_npz, allow_pickle=False)
    x = torch.from_numpy(d["x"].astype(np.float32)).clamp(min=0.0)
    xmin, xmax = x.amin(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)
    denom = xmax - xmin
    x = torch.where(denom > 0, (x - xmin) / denom.clamp(min=1e-12) * 100.0, torch.zeros_like(x))
    y_cs = d["cs"].astype(np.int64)
    y_sg = d["sg"].astype(np.int64)
    y_lp = d["lp"].astype(np.float32) if "lp" in d else None
    lp_mask = d["lp_mask"].astype(bool) if "lp_mask" in d else None
    N = len(y_cs)

    # Load overlap masks
    mask_dict = {"full": np.ones(N, dtype=bool)}
    if masks_npz and masks_npz.is_file():
        md = np.load(masks_npz, allow_pickle=False)
        if "rruff_ids" in md and "rruff_ids" in d:
            if not np.array_equal(md["rruff_ids"], d["rruff_ids"]):
                raise ValueError("rruff_ids mismatch between rruff_eval.npz and rruff_overlap_masks.npz!")
        for k in md.files:
            if k != "rruff_ids":
                mask_dict[k] = md[k].astype(bool)

    our_models, our_meta = [], []
    for c in ckpts:
        m, meta = build_our_model(maxsub_path, Path(c), device)
        our_models.append(m)
        our_meta.append(meta)

    all_cs_ours, all_sg_ours, all_lp_ours = predict_models(our_models, x, device, batch_size=batch_size)

    hf_cs = hf_sg = hf_lp = None
    hf_dir_used = None
    if hf_dir and hf_dir.is_dir() and (hf_dir / "model.safetensors").is_file():
        hf_model = load_hf_openalphadiffract(hf_dir, device)
        hf_cs, hf_sg, hf_lp = predict_models([hf_model], x, device, batch_size=batch_size)
        hf_dir_used = str(hf_dir)

    cohorts = {}
    for key, _label in DEFAULT_COHORTS:
        if key in mask_dict:
            cohorts[key] = evaluate_cohort(
                all_cs_ours, all_sg_ours, all_lp_ours,
                hf_cs, hf_sg, hf_lp,
                y_cs, y_sg, y_lp, lp_mask, mask_dict[key], n_boot=n_boot,
            )

    return {
        "rruff_npz": str(rruff_npz),
        "rruff_masks": str(masks_npz) if (masks_npz and masks_npz.is_file()) else None,
        "hf_dir": hf_dir_used,
        "device": str(device),
        "rruff_n": int(N),
        "n_our_models": len(our_models),
        "our_models_meta": our_meta,
        "cohorts": cohorts,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--maxsub", required=True)
    p.add_argument("--rruff-npz", required=True)
    p.add_argument("--rruff-masks", default="")
    p.add_argument("--hf-dir", default="")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--output-json", required=True)
    p.add_argument("--output-md", default="")
    args = p.parse_args()

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    rruff_npz = Path(args.rruff_npz)
    masks_npz = Path(args.rruff_masks) if args.rruff_masks else (rruff_npz.parent / "rruff_overlap_masks.npz")
    hf_dir = Path(args.hf_dir) if args.hf_dir else None

    report = run_rruff_benchmark(
        args.ckpts, args.maxsub, rruff_npz,
        masks_npz=masks_npz, hf_dir=hf_dir,
        device=dev, batch_size=args.batch_size, n_boot=args.n_boot,
    )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    md = format_markdown_report(report)
    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md)

    print(md)


if __name__ == "__main__":
    main()
