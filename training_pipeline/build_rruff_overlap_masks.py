#!/usr/bin/env python3
"""
Build reproducible RRUFF Full vs Unique overlap masks against the locked training split
(split_manifest.json) and full MP+COD pool across all 188 simulated shard metadata files.

Matching criterion (conservative crystallographic equivalence, matching dataset_quality_report.html):
  - Same space group (1..230)
  - Sorted Niggli reduced cell lengths within rtol (default 3.0%)
  - Sorted Niggli reduced cell angles within atol_deg (default 2.0 deg)

Also computes:
  - Tight sensitivity tolerance (rtol=2.0%, atol_deg=1.5 deg)
  - Separate overlap attribution: Train MP, Train COD (AMCSD 9xxxxxx vs non-AMCSD), Full Pool
  - Experimental single-phase filter (excluding RRUFF calculated profiles & multi-phase mixtures)
  - XY-header vs DIF crystal-system consistency audit
"""
import argparse
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

CS_NAMES = ["Triclinic", "Monoclinic", "Orthorhombic", "Tetragonal", "Trigonal", "Hexagonal", "Cubic"]


def is_amcsd_cod_id(mid: str) -> bool:
    if not mid.startswith("cod_"):
        return False
    m = re.search(r"(\d+)", mid)
    return bool(m and int(m.group(1)) >= 9000000)


def load_shard_metadata(shard_dir: Path, hdfs_shards_dir: str = "", hdfs_bin: str = ""):
    """Load structure-level (mid, src, sg1, lp) from all *_meta.npz files."""
    if not hdfs_bin:
        hdfs_bin = os.environ.get("HDFS_BIN", "hdfs")
    tmp_ctx = None
    if shard_dir and shard_dir.is_dir() and list(shard_dir.glob("*_meta.npz")):
        meta_files = sorted(shard_dir.glob("*_meta.npz"))
    elif hdfs_shards_dir:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="rruff_overlap_meta_")
        tmp_dir = Path(tmp_ctx.name)
        print(f"[META] Fetching *_meta.npz from {hdfs_shards_dir} ...", flush=True)
        subprocess.run(
            [hdfs_bin, "dfs", "-get", f"{hdfs_shards_dir.rstrip('/')}/*_meta.npz", str(tmp_dir) + "/"],
            check=True,
        )
        meta_files = sorted(tmp_dir.glob("*_meta.npz"))
    else:
        raise FileNotFoundError(f"No *_meta.npz found in {shard_dir} and no --hdfs-shards-dir provided")

    structs = []
    for mf in meta_files:
        d = np.load(mf, allow_pickle=False)
        mids = d["material_ids"].tolist()
        srcs = d["source"].astype(np.int32).tolist()
        sgs = (d["sg"].astype(np.int32) + 1).tolist()  # 1..230
        lps = d["lp"].astype(np.float64)
        for mid, src, sg1, lp in zip(mids, srcs, sgs, lps):
            structs.append((mid, src, sg1, lp))

    if tmp_ctx is not None:
        tmp_ctx.cleanup()
    print(f"[META] Loaded {len(structs):,} structures from {len(meta_files)} shard meta files.", flush=True)
    return structs


def build_sg_index(struct_list):
    """Group structures by 1-based space group into vectorized sorted-length / sorted-angle arrays."""
    by_sg = defaultdict(list)
    for mid, src, sg1, lp in struct_list:
        by_sg[sg1].append((mid, lp, is_amcsd_cod_id(mid)))

    idx = {}
    for sg1, items in by_sg.items():
        mids = [x[0] for x in items]
        amcsd = np.array([x[2] for x in items], dtype=bool)
        lps = np.asarray([x[1] for x in items], dtype=np.float64)
        L = np.sort(lps[:, :3], axis=1)
        A = np.sort(lps[:, 3:], axis=1)
        idx[sg1] = (mids, L, A, amcsd)
    return idx


def query_sg_index(sg_idx, sg1: int, rL: np.ndarray, rA: np.ndarray, rtol: float, atol_deg: float):
    """Return (matched, matched_amcsd, matched_non_amcsd, min_rel_within_ang, best_mid)."""
    if sg1 not in sg_idx:
        return False, False, False, float("inf"), ""
    mids, mL, mA, amcsd = sg_idx[sg1]
    rel = np.max(np.abs(mL - rL) / np.maximum(rL, 1e-6), axis=1)
    ang = np.max(np.abs(mA - rA), axis=1)
    ang_ok = ang <= atol_deg
    if not np.any(ang_ok):
        return False, False, False, float("inf"), ""
    rel_masked = np.where(ang_ok, rel, np.inf)
    best_i = int(np.argmin(rel_masked))
    best_rel = float(rel_masked[best_i])
    best_mid = mids[best_i] if np.isfinite(best_rel) else ""

    hits = np.nonzero((rel <= rtol) & ang_ok)[0]
    if len(hits) == 0:
        return False, False, False, best_rel, best_mid
    hit_amcsd = bool(np.any(amcsd[hits]))
    hit_non_amcsd = bool(np.any(~amcsd[hits]))
    return True, hit_amcsd, hit_non_amcsd, best_rel, best_mid


def check_xy_cs_match(xy_cs: str, dif_cs_idx: int) -> bool:
    """RRUFF XY headers label both trigonal and hexagonal minerals as 'hexagonal'."""
    if not xy_cs:
        return True  # unspecified in header
    c = xy_cs.strip().lower()
    dif_name = CS_NAMES[dif_cs_idx].lower()
    if c == dif_name:
        return True
    if c == "hexagonal" and dif_name in ("trigonal", "hexagonal"):
        return True
    if c == "rhombohedral" and dif_name == "trigonal":
        return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rruff-npz", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--shard-dir", default="")
    p.add_argument("--hdfs-shards-dir", default="")
    p.add_argument("--xy-meta", default="", help="Optional JSON with RRUFF XY/DIF descriptions & metadata")
    p.add_argument("--rtol", type=float, default=0.03, help="Conservative relative length tolerance (default 0.03)")
    p.add_argument("--atol-deg", type=float, default=2.0, help="Conservative angle tolerance in degrees (default 2.0)")
    p.add_argument("--tight-rtol", type=float, default=0.02, help="Tight sensitivity length tolerance (default 0.02)")
    p.add_argument("--tight-atol-deg", type=float, default=1.5, help="Tight sensitivity angle tolerance (default 1.5)")
    p.add_argument("--output-npz", required=True)
    p.add_argument("--output-json", required=True)
    args = p.parse_args()

    rruff = np.load(args.rruff_npz, allow_pickle=False)
    rr_ids = rruff["rruff_ids"].tolist()
    rr_minerals = rruff["minerals"].tolist() if "minerals" in rruff else [""] * len(rr_ids)
    rr_cs = rruff["cs"].astype(np.int32)
    rr_sg1 = rruff["sg"].astype(np.int32) + 1
    rr_lp = rruff["lp"].astype(np.float64)
    rr_lp_mask = rruff["lp_mask"].astype(bool) if "lp_mask" in rruff else np.zeros(len(rr_ids), dtype=bool)
    N = len(rr_ids)

    xy_meta = {}
    if args.xy_meta and Path(args.xy_meta).is_file():
        xy_meta = json.load(open(args.xy_meta))
        print(f"[XY] Loaded XY/DIF metadata for {len(xy_meta)} RRUFF entries.", flush=True)

    man = json.load(open(args.manifest))
    train_set = set(man["train_ids"])
    val_set = set(man["val_ids"])

    structs = load_shard_metadata(Path(args.shard_dir) if args.shard_dir else None, args.hdfs_shards_dir)

    train_mp = [s for s in structs if s[1] == 0 and s[0] in train_set]
    train_cod = [s for s in structs if s[1] == 1 and s[0] in train_set]
    pool_mp = [s for s in structs if s[1] == 0]
    pool_cod = [s for s in structs if s[1] == 1]

    print(
        f"[SPLIT] Train MP={len(train_mp):,} Train COD={len(train_cod):,} "
        f"| Pool MP={len(pool_mp):,} Pool COD={len(pool_cod):,}",
        flush=True,
    )

    idx_tr_mp = build_sg_index(train_mp)
    idx_tr_cod = build_sg_index(train_cod)
    idx_pool_mp = build_sg_index(pool_mp)
    idx_pool_cod = build_sg_index(pool_cod)

    in_tr_mp = np.zeros(N, dtype=bool)
    in_tr_cod = np.zeros(N, dtype=bool)
    in_tr_amcsd = np.zeros(N, dtype=bool)
    in_tr_cod_non = np.zeros(N, dtype=bool)
    in_pool_mp = np.zeros(N, dtype=bool)
    in_pool_cod = np.zeros(N, dtype=bool)

    in_tr_mp_tight = np.zeros(N, dtype=bool)
    in_tr_cod_tight = np.zeros(N, dtype=bool)

    is_calc = np.zeros(N, dtype=bool)
    is_mix = np.zeros(N, dtype=bool)
    xy_cs_ok = np.ones(N, dtype=bool)

    records = []
    for i in range(N):
        rid = rr_ids[i]
        sg1 = int(rr_sg1[i])
        rL = np.sort(rr_lp[i, :3])
        rA = np.sort(rr_lp[i, 3:])

        hm, _, _, rel_mp, mid_mp = query_sg_index(idx_tr_mp, sg1, rL, rA, args.rtol, args.atol_deg)
        hc, ha, hna, rel_cod, mid_cod = query_sg_index(idx_tr_cod, sg1, rL, rA, args.rtol, args.atol_deg)
        hpm, _, _, _, _ = query_sg_index(idx_pool_mp, sg1, rL, rA, args.rtol, args.atol_deg)
        hpc, _, _, _, _ = query_sg_index(idx_pool_cod, sg1, rL, rA, args.rtol, args.atol_deg)

        hmt, _, _, _, _ = query_sg_index(idx_tr_mp, sg1, rL, rA, args.tight_rtol, args.tight_atol_deg)
        hct, _, _, _, _ = query_sg_index(idx_tr_cod, sg1, rL, rA, args.tight_rtol, args.tight_atol_deg)

        in_tr_mp[i] = hm
        in_tr_cod[i] = hc
        in_tr_amcsd[i] = ha
        in_tr_cod_non[i] = hna
        in_pool_mp[i] = hpm
        in_pool_cod[i] = hpc
        in_tr_mp_tight[i] = hmt
        in_tr_cod_tight[i] = hct

        xm = xy_meta.get(rid, {})
        is_calc[i] = bool(xm.get("is_calculated_profile", False))
        is_mix[i] = bool(xm.get("is_mixture_desc", False))
        xy_cs_ok[i] = check_xy_cs_match(xm.get("xy_cs", ""), int(rr_cs[i]))

        records.append({
            "idx": i,
            "rruff_id": rid,
            "mineral": rr_minerals[i],
            "cs": int(rr_cs[i]),
            "sg": sg1,
            "has_lp": bool(rr_lp_mask[i]),
            "in_train_mp": hm,
            "in_train_cod": hc,
            "in_train_cod_amcsd": ha,
            "in_train_cod_non_amcsd": hna,
            "in_train_any": hm or hc,
            "in_pool_any": hpm or hpc,
            "in_train_any_tight": hmt or hct,
            "is_calculated_profile": bool(is_calc[i]),
            "is_mixture_desc": bool(is_mix[i]),
            "xy_dif_cs_consistent": bool(xy_cs_ok[i]),
            "best_train_mp_id": mid_mp,
            "min_rel_train_mp": round(rel_mp, 5) if np.isfinite(rel_mp) else None,
            "best_train_cod_id": mid_cod,
            "min_rel_train_cod": round(rel_cod, 5) if np.isfinite(rel_cod) else None,
        })

    in_tr_any = in_tr_mp | in_tr_cod
    in_pool_any = in_pool_mp | in_pool_cod
    in_tr_any_tight = in_tr_mp_tight | in_tr_cod_tight

    unique_vs_train_all = ~in_tr_any
    unique_vs_train_mp = ~in_tr_mp
    in_train_cod_only = (~in_tr_mp) & in_tr_cod
    unique_vs_pool_all = ~in_pool_any
    unique_tight_vs_train_all = ~in_tr_any_tight
    exp_single_phase = (~is_calc) & (~is_mix)
    exp_single_phase_unique_vs_train = exp_single_phase & unique_vs_train_all

    masks = {
        "rruff_ids": rruff["rruff_ids"],
        "full": np.ones(N, dtype=bool),
        "in_train_mp": in_tr_mp,
        "in_train_cod": in_tr_cod,
        "in_train_cod_amcsd": in_tr_amcsd,
        "in_train_cod_non_amcsd": in_tr_cod_non,
        "in_train_any": in_tr_any,
        "in_train_cod_only": in_train_cod_only,
        "unique_vs_train_all": unique_vs_train_all,
        "unique_vs_train_mp": unique_vs_train_mp,
        "in_pool_any": in_pool_any,
        "unique_vs_pool_all": unique_vs_pool_all,
        "unique_tight_vs_train_all": unique_tight_vs_train_all,
        "is_calculated_profile": is_calc,
        "is_mixture_desc": is_mix,
        "exp_single_phase": exp_single_phase,
        "exp_single_phase_unique_vs_train": exp_single_phase_unique_vs_train,
        "xy_dif_cs_consistent": xy_cs_ok,
    }

    out_npz = Path(args.output_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **masks)

    summary = {
        "rruff_total": N,
        "rruff_with_lp": int(rr_lp_mask.sum()),
        "criteria": {
            "conservative_rtol": args.rtol,
            "conservative_atol_deg": args.atol_deg,
            "tight_rtol": args.tight_rtol,
            "tight_atol_deg": args.tight_atol_deg,
            "matching_keys": "exact space_group (1..230) + sorted Niggli lengths (rtol) + sorted Niggli angles (atol_deg)",
        },
        "train_counts": {
            "train_mp": len(train_mp),
            "train_cod": len(train_cod),
            "train_total": len(train_mp) + len(train_cod),
            "pool_total": len(structs),
        },
        "cohort_counts": {
            k: {
                "n": int(v.sum()),
                "pct": round(float(v.mean()) * 100.0, 2),
                "n_lp": int((v & rr_lp_mask).sum()),
            }
            for k, v in masks.items()
            if k != "rruff_ids"
        },
        "records": records,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[SAVED] {out_npz} and {out_json}", flush=True)
    print(json.dumps(summary["cohort_counts"], indent=2))


if __name__ == "__main__":
    main()
