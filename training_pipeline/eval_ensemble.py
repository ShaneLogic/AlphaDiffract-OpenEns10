#!/usr/bin/env python3
"""
AlphaDiffract Deep Ensemble Evaluation Script (v2 — Full + Unique RRUFF & HF Baseline).

Implements exact paper aggregation:
  - CS & SG: average softmax probabilities across ensemble members, then argmax.
  - LP: arithmetic mean across ensemble members + Table 6 symmetry-constrained refinement.
  - Scaling curve for k = 1..M models + per-member Average vs Ensemble comparison.
  - Automatic RRUFF Full + Unique multi-cohort audit & head-to-head HF OpenAlphaDiffract baseline
    comparison (backward-compatible with existing Slurm sbatch CLI invocations).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_rruff_benchmark import (
    build_our_model,
    format_markdown_report,
    load_hf_openalphadiffract,
    run_rruff_benchmark,
    symmetry_refine_lp,
)
from train_fast import ShardedMemmapStore, gpu_noise_and_standardize


def build_model(maxsub_path: str, ckpt_path: Path, device):
    model, _ = build_our_model(maxsub_path, ckpt_path, device)
    return model


@torch.no_grad()
def eval_array(models, x_tensor: torch.Tensor, y_cs: np.ndarray, y_sg: np.ndarray, y_lp=None, lp_mask=None, device="cuda"):
    M = len(models)
    N = len(x_tensor)
    all_cs = np.zeros((M, N, 7), dtype=np.float32)
    all_sg = np.zeros((M, N, 230), dtype=np.float32)
    all_lp = np.zeros((M, N, 6), dtype=np.float32)

    for m_idx, m in enumerate(models):
        for i in range(0, N, 256):
            xb = x_tensor[i : i + 256].to(device)
            out = m(xb)
            all_cs[m_idx, i : i + len(xb)] = torch.softmax(out["cs_logits"], dim=-1).cpu().numpy()
            all_sg[m_idx, i : i + len(xb)] = torch.softmax(out["sg_logits"], dim=-1).cpu().numpy()
            all_lp[m_idx, i : i + len(xb)] = out["lp"].cpu().numpy()

    ind_cs = [float((all_cs[m].argmax(-1) == y_cs).mean()) for m in range(M)]
    ind_sg = [float((all_sg[m].argmax(-1) == y_sg).mean()) for m in range(M)]

    curve = []
    for k in range(1, M + 1):
        cs_p = all_cs[:k].mean(axis=0).argmax(-1)
        sg_p = all_sg[:k].mean(axis=0).argmax(-1)
        curve.append({"k": k, "cs_acc": float((cs_p == y_cs).mean()), "sg_acc": float((sg_p == y_sg).mean())})

    ens_cs_pred = all_cs.mean(axis=0).argmax(-1)
    ens_sg_pred = all_sg.mean(axis=0).argmax(-1)
    ens_lp = all_lp.mean(axis=0)

    res = {
        "n_samples": int(N),
        "n_models": int(M),
        "avg_member_cs_acc": float(np.mean(ind_cs)),
        "avg_member_sg_acc": float(np.mean(ind_sg)),
        "ensemble_cs_acc": float((ens_cs_pred == y_cs).mean()),
        "ensemble_sg_acc": float((ens_sg_pred == y_sg).mean()),
        "scaling_curve": curve,
    }
    if y_lp is not None:
        mask = np.ones(N, dtype=bool) if lp_mask is None else lp_mask.astype(bool)
        if mask.any():
            ae = np.abs(ens_lp[mask] - y_lp[mask])
            res["lp_len_mae"] = float(ae[:, :3].mean())
            res["lp_ang_mae"] = float(ae[:, 3:].mean())
            ref_lp = symmetry_refine_lp(ens_lp[mask], ens_cs_pred[mask])
            ae_ref = np.abs(ref_lp - y_lp[mask])
            res["refined_lp_len_mae"] = float(ae_ref[:, :3].mean())
            res["refined_lp_ang_mae"] = float(ae_ref[:, 3:].mean())
    return res


def _resolve_optional_paths(rruff_npz: Path, rruff_masks_arg: str, hf_dir_arg: str, no_hf: bool):
    masks_path = None
    if rruff_masks_arg:
        masks_path = Path(rruff_masks_arg)
    elif rruff_npz and rruff_npz.is_file():
        cand = rruff_npz.parent / "rruff_overlap_masks.npz"
        if cand.is_file():
            masks_path = cand

    hf_path = None
    if not no_hf:
        if hf_dir_arg:
            hf_path = Path(hf_dir_arg)
        else:
            # Auto-detect <NAS_ROOT>/baselines/hf_openalphadiffract
            nas_root = Path(__file__).resolve().parent.parent
            cand = nas_root / "baselines" / "hf_openalphadiffract"
            if (cand / "model.safetensors").is_file():
                hf_path = cand
    return masks_path, hf_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--maxsub", required=True)
    p.add_argument("--rruff-npz", default="")
    p.add_argument("--rruff-masks", default="", help="Optional rruff_overlap_masks.npz (auto-detected if next to rruff-npz)")
    p.add_argument("--hf-dir", default="", help="Optional HF OpenAlphaDiffract dir (auto-detected under baselines/)")
    p.add_argument("--no-hf", action="store_true", help="Disable automatic HF baseline comparison")
    p.add_argument("--shard-dir", default="")
    p.add_argument("--manifest", default="")
    p.add_argument("--sim-eval-samples", type=int, default=50000)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output-json", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    models = [build_model(args.maxsub, Path(c), device) for c in args.ckpts]
    report = {"ckpts": args.ckpts, "device": str(device)}

    rruff_path = Path(args.rruff_npz) if args.rruff_npz else None
    masks_path, hf_path = _resolve_optional_paths(rruff_path, args.rruff_masks, args.hf_dir, args.no_hf)

    hf_model = None
    if hf_path and (hf_path / "model.safetensors").is_file():
        hf_model = load_hf_openalphadiffract(hf_path, device)

    if rruff_path and rruff_path.is_file():
        d = np.load(rruff_path, allow_pickle=False)
        x = torch.from_numpy(d["x"].astype(np.float32)).clamp(min=0.0)
        xmin, xmax = x.amin(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)
        denom = xmax - xmin
        x = torch.where(denom > 0, (x - xmin) / denom.clamp(min=1e-12) * 100.0, torch.zeros_like(x))
        # Backward-compatible Full RRUFF summary block
        report["rruff"] = eval_array(
            models, x, d["cs"], d["sg"],
            y_lp=d["lp"] if "lp" in d else None,
            lp_mask=d["lp_mask"] if "lp_mask" in d else None,
            device=device,
        )
        # Comprehensive Full + Unique + HF head-to-head benchmark
        rr_bench = run_rruff_benchmark(
            args.ckpts, args.maxsub, rruff_path,
            masks_npz=masks_path, hf_dir=hf_path, device=device,
        )
        report["rruff_benchmark"] = rr_bench

    if args.shard_dir and args.manifest:
        store = ShardedMemmapStore(Path(args.shard_dir), Path(args.manifest))
        rng = np.random.default_rng(42)
        report["sim_eval_protocol"] = {
            "max_samples_per_source": int(args.sim_eval_samples),
            "val_noise": True,
            "sampling_seed": 42,
        }
        if hf_model is not None:
            report["hf_sim_baseline"] = {}
        for src_id, label in [(0, "mp_val"), (1, "cod_val")]:
            idx_all = np.nonzero(store.val["src"] == src_id)[0]
            if len(idx_all) == 0:
                continue
            sel = rng.choice(idx_all, size=min(len(idx_all), args.sim_eval_samples), replace=False)
            x_u16, y_cs, y_sg, y_lp, _ = store.fetch_batch(store.val, sel)
            torch.manual_seed(42)
            x_noisy = gpu_noise_and_standardize(x_u16.to(device), add_noise=True).cpu()
            report[label] = eval_array(models, x_noisy, y_cs.numpy(), y_sg.numpy(), y_lp.numpy(), device=device)
            if hf_model is not None:
                report["hf_sim_baseline"][label] = eval_array([hf_model], x_noisy, y_cs.numpy(), y_sg.numpy(), y_lp.numpy(), device=device)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    if "rruff_benchmark" in report:
        md = format_markdown_report(report["rruff_benchmark"])
        md_path = out_path.with_name(out_path.stem + "_rruff.md")
        md_path.write_text(md)
        print(md)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
