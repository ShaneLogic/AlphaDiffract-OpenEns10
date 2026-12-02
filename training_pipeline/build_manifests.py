#!/usr/bin/env python3
"""
Build a single locked stratified 90/10 train/val manifest across MP and COD shards.
Splits strictly by material_id (so all 100 simulated patterns of a structure stay in
the same partition), separately stratified by database source (MP vs COD).
All 10 ensemble members MUST read this exact same immutable split_manifest.json.
"""
import argparse
import json
import random
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard-dir", required=True, help="Directory containing shard_*_meta.npz")
    p.add_argument("--output", required=True, help="Output path for split_manifest.json")
    p.add_argument("--train-ratio", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    shard_dir = Path(args.shard_dir)
    meta_files = sorted(shard_dir.glob("*_meta.npz"))
    if not meta_files:
        raise FileNotFoundError(f"No *_meta.npz found in {shard_dir}")

    mp_ids = set()
    cod_ids = set()
    shards = []
    for mf in meta_files:
        prefix = mf.name[: -len("_meta.npz")]
        d = np.load(mf, allow_pickle=False)
        mids = d["material_ids"].tolist()
        srcs = d["source"].tolist()
        n_pats = int(d["n_patterns"])
        for mid, src in zip(mids, srcs):
            if int(src) == 0:
                mp_ids.add(mid)
            else:
                cod_ids.add(mid)
        shards.append({"name": prefix, "n_struct": len(mids), "n_patterns": n_pats})

    rng = random.Random(args.seed)

    def split_list(id_set):
        lst = sorted(id_set)
        rng.shuffle(lst)
        n_tr = int(round(len(lst) * args.train_ratio))
        return sorted(lst[:n_tr]), sorted(lst[n_tr:])

    mp_train, mp_val = split_list(mp_ids)
    cod_train, cod_val = split_list(cod_ids)

    manifest = {
        "version": 1,
        "split_seed": args.seed,
        "train_ratio": args.train_ratio,
        "shards": shards,
        "counts": {
            "mp_train": len(mp_train),
            "mp_val": len(mp_val),
            "cod_train": len(cod_train),
            "cod_val": len(cod_val),
            "total_train": len(mp_train) + len(cod_train),
            "total_val": len(mp_val) + len(cod_val),
        },
        "train_ids": sorted(mp_train + cod_train),
        "val_ids": sorted(mp_val + cod_val),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(manifest, f)

    print(f"[MANIFEST] Saved {out_path}")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
